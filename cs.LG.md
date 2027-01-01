# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [High-dimensional Bayesian Inversion with Black-box Simulators](https://arxiv.org/abs/2612.51164) | 该论文提出一种将黑箱变分推断（BBVI）与深度生成先验相结合的模块化方法，通过新颖的梯度校正项和采样策略将梯度误差降低几个数量级，从而实现基于黑箱模拟器的高效准确的高维贝叶斯反演。 |
| [^2] | [Supervised extrapolation of quantum many-body eigenstates with neural networks](https://arxiv.org/abs/2612.51148) | 该论文提出利用精确对角化数据训练卷积神经量子态，使其能够外推至超出经典计算能力的更大强关联电子系统，从而在数个百分点的误差范围内精确逼近多体基态波函数。 |
| [^3] | [Sapience: A Hybrid Architecture for Long-Context Reasoning and Continual Learning](https://arxiv.org/abs/2612.51130) | Sapience提出将可替换的transformer读取器与持久化、版本化的事实存储相结合的混合架构，用约700个精选token取代近百万token的原始上下文，将3跳推理准确率从34.4%提升至66.7%，并在2M至1B token的规模范围内保持约82%的选择性能，兼顾长上下文推理与持续学习。 |
| [^4] | [LaFree World Model: Label-Free Pretraining for Action-Conditioned JEPA World Models](https://arxiv.org/abs/2612.51122) | LaFreeWM 提出了一种无标签预训练方法，利用逆向模型生成的离散变化编码代替动作标签来训练动作条件化的 JEPA 世界模型，仅需 1% 的动作标签即可在四个基准上达到 75% 的规划成功率，超越使用全部标签训练的基线方法。 |
| [^5] | [Understanding State Tracking in Multimodal LLMs: A Study of Final-State Sufficiency in Graph Reasoning](https://arxiv.org/abs/2612.51117) | 本文提出“最终状态充分性”这一新概念，并通过匹配历史序列的对照实验，研究多模态大语言模型在图推理状态跟踪中的答案分布是否真正仅取决于最终状态而非更新顺序。 |
| [^6] | [Modeling Longitudinal Patient States with an EHR World Model](https://arxiv.org/abs/2612.51114) | 该论文提出了超过10亿参数的EHR世界模型EHR-State，通过结合语义感知事件分词器与因果Transformer，从纵向电子健康记录中学习可迁移的患者状态表示，在150个临床任务中的110个上取得了最佳AUROC。 |
| [^7] | [Sign-Symmetric Perturbation Credit for RLVR: Reward-Free Neutrality and Conflict Reasoning Without CoT Grading](https://arxiv.org/abs/2612.51113) | 该论文证明零奖励无偏定理（符号对称性是条件优势中立性的充要条件），并提出符号对称冻结参考扰动信用分配方法（Premise-Lift RLVR），在无需CoT评分、额外rollout或额外权重的情况下解决了RLVR在扰动前提下的信用分配失效与负样本熵爆炸问题。 |
| [^8] | [Forgetting Is the Easy Part: What Continual Learning Actually Requires, from Corrections to Shared Memory](https://arxiv.org/abs/2612.51103) | 该研究通过系统实验发现，在语言模型持续学习中，通过重放先前知识来防止遗忘是相对容易的部分（可将遗忘率从50-94%降至4-18%），而真正困难的是让模型学习到事实已发生变化并正确应用这一变化。 |
| [^9] | [Scaffolding Compression, Not Latent Composition: Controlled GRPO Token Squeezing on a Variable-Loop Transformer](https://arxiv.org/abs/2612.51096) | 受控GRPO实验表明，长度惩罚强化学习对多循环Transformer的作用是压缩思维链文本这一“脚手架”，而非将推理真正迁移到隐藏循环中实现潜空间组合——压缩后的多循环模型比同样压缩的单循环模型少用30-37%的token，并在严格的token预算下保持高准确率。 |
| [^10] | [Understanding the Principles and Techniques of Efficient LLM Inference](https://arxiv.org/abs/2612.51084) | 本文系统分析了计算与内存流量对CPU、GPU及异构系统上LLM推理的影响，建立了预填充与解码阶段之间处理器切换的交接阈值理论，并刻画了输出长度预测误差和吞吐量不确定性下策略保持最优的条件。 |
| [^11] | [ARM-FAT: Adaptive veRtex Mixup Federated Adversarial Training Against Adversarial Attacks](https://arxiv.org/abs/2612.51060) | 提出ARM-FAT防御机制，在AVmixup算法基础上融合干净数据表示损失、鲁棒性表示损失以及由基于余弦相似度的自适应系数动态缩放的AVmixup损失，有效提升联邦学习系统抵御对抗攻击的能力。 |
| [^12] | [Fighting Goodhart's Law: Measuring Generalization Surprise in AI](https://arxiv.org/abs/2612.51058) | 提出泛化惊讶度指标，衡量AI系统在新问题上的表现与人们基于已有评估结果的预期之间的差距，从而识别真正泛化能力强的系统、惩罚无法泛化的虚高性能，并发现令人惊讶的失败。 |
| [^13] | [Circular Topological Transforms: Geometric Chirality with Completeness](https://arxiv.org/abs/2612.51048) | 本文提出循环拓扑变换（CIRCUiT），将持续同调变换等单射方向变换转化为同时具备SE(n)-完备性与手性感知性的几何表示方法。 |
| [^14] | [Performant and transportable risk models for coronary heart disease from EHR data](https://arxiv.org/abs/2612.51038) | 本文提出CODET冠心病风险评分，通过放宽专家约束、扩展EHR输入特征并采用基于SetTransformer++的深度生存分析，构建了性能更优且可迁移的冠心病风险预测模型。 |
| [^15] | [ARISA: Adaptive Residual Image Sampling Architecture for UAV LiDAR Point Cloud Semantic Segmentation Using Multimodality](https://arxiv.org/abs/2612.51029) | ARISA通过让初始融合特征预测有界偏移量进行第二次图像采样，并以标量加权残差更新整合新特征，有效解决了无人机LiDAR与RGB影像融合中类间边界和遮挡处的点-表面错配问题，以轻量级架构实现了优异的点云语义分割性能。 |
| [^16] | [Behavioral Model Disagreement for Black-Box Test Input Prioritization of Deep Neural Networks](https://arxiv.org/abs/2612.51015) | 提出了一种基于学习的黑盒测试方法LBT，仅利用被测模型的预测标签训练两个行为模型，通过模型间的行为分歧对测试输入进行优先级排序，在对抗攻击和自然损坏场景下均比同等访问权限的现有方法检测出更多故障。 |
| [^17] | [DeepSeg Human-Curated PDAC (DHCP): A Human-Curated Benchmark Dataset for Image Segmentation Tasks](https://arxiv.org/abs/2612.51005) | 该论文推出了首个针对胰腺导管腺癌（PDAC）组织学的大规模、多类别、专家人工精选的语义分割基准数据集DHCP，包含来自168名患者的223张全切片图像，以解决该领域高质量标注数据稀缺的问题。 |
| [^18] | [When Does Prediction Help Planning? A Survey of World Models for Language Agents](https://arxiv.org/abs/2612.51004) | 该综述通过对126项语言智能体世界模型研究和1431组成对比较的元分析发现，预测准确性与下游任务性能仅在75%的情况下一致，当预测差距较小时一致性更降至57%，表明预测保真度并不能可靠地指导世界模型的选择。 |
| [^19] | [OmniPlex-RL: Context Compaction for Native Omni-Modal Agentic Reinforcement Learning](https://arxiv.org/abs/2612.50992) | 提出OmniPlex-RL，一个通过单次rollout强化学习训练的原生全模态智能体，利用预填满前的分段上下文压缩、带媒体重开调用的全模态超图记忆和按模态移动批次基线，解决了窗口饱和、证据丢失与跨折信用分配三大难题，在十二个基准测试中取得领先。 |
| [^20] | [Neural Space Programming: Compiling Natural Language into Biological Neural System](https://arxiv.org/abs/2612.50985) | 该论文提出神经空间编程（NSP）框架，让大语言模型将自然语言行为描述直接“编译”成无需梯度训练就能完成气味学习、导航和六足行走的模拟生物神经回路，且这些稀疏回路在运行前即可被独立LLM审计并定位驱动行为的因果神经元与突触。 |
| [^21] | [Learning While Preserving Old Predictions](https://arxiv.org/abs/2612.50977) | 该论文在相同权重位移下比较不同的权重更新空间对保留旧样本预测的影响，发现仅替换一个受保护样本就可能在数千次比较中反转最优更新空间的排序，并提供了理论界与数值检验方法来识别这些持续反转。 |
| [^22] | [Robust-RSI: Fault Repair in Autonomous Model Training for Recursive Self-Improvement](https://arxiv.org/abs/2612.50976) | 提出了Robust-RSI基准，通过116个可执行训练环境发现：智能体在自主模型训练中的性能自我改进并不能可靠地带来对继承流水线中故障的自我修复。 |
| [^23] | [Decision Boundaries and Selective Risk in Reasoning Verification](https://arxiv.org/abs/2612.50972) | 该研究从理论上证明，在推理验证器的风险-覆盖率优化中，对分数的重排序（而非阈值移动）是降低选择性风险和AURC的主导因素，在两个模型族上可解释79.5%–98.3%的AURC降低。 |
| [^24] | [Estimating Chart Difficulty in Vertical Scrolling Rhythm Games: A Case Study of osu!mania](https://arxiv.org/abs/2612.50971) | 该研究提出了一种基于卷积网络与自注意力的osu!mania谱面难度评级模型，能够在谱面尚无任何玩家得分数据时预测其难度，其加权配对准确率达77.29%，显著优于现有方法Sunny（74.74%）和Columnist（71.41%）。 |
| [^25] | [Learning Mixtures of Linear Regressions in Polynomial Time](https://arxiv.org/abs/2612.50967) | 本文提出了一种样本量和计算复杂度均与噪声标准差 σ 无关的多项式时间算法来学习 k 个线性回归的混合模型，解决了 Diakonikolas 和 Kane（FOCS 2025）提出的开放性问题。 |
| [^26] | [Tangra: Adaptive Bidirectional Activation Compression for Attention-FFN Disaggregated MoE Serving](https://arxiv.org/abs/2612.50965) | Tangra针对注意力-FFN分离式MoE服务提出自适应双向激活压缩，通过双向边界编解码器Riptide和在线按步骤分桶的速率控制器，根据传输方向与服务步骤动态选择边界精度，从而降低通信延迟。 |
| [^27] | [Cut without warning: long inputs erase safety rules in local language model programs](https://arxiv.org/abs/2612.50961) | 该论文首次系统性地揭示了 Ollama 等本地语言模型程序在输入超过上下文窗口时会无声截断系统提示词中的安全规则，导致小型模型违反安全规则的比率从 45% 飙升至 93%，构成严重的安全隐患。 |
| [^28] | [Non-Identifiability of Volatility and Stochasticity: Implications for Exploration and Its Interpretation](https://arxiv.org/abs/2612.50958) | 该论文揭示在非平稳赌博机问题中，奖励变化性在波动性与随机性之间的分解方式不可唯一辨识，而这一选择会改变后验的不确定性程度，进而显著影响汤普森采样与UCB等算法的探索行为及其解释。 |
| [^29] | [The Sample Complexity of Private PAC Learning](https://arxiv.org/abs/2612.50950) | 论文提出“稳定半径”这一新的假设类组合度量，精确刻画了近似差分隐私PAC学习的样本复杂度，从而解决了此前多项研究中的开放性问题。 |
| [^30] | [LoFaR: Understanding RoPE and Extending Models Far Beyond Their Training Length Efficiently](https://arxiv.org/abs/2612.50938) | 本文通过分析RoPE各频段在不同上下文距离下的实际作用，提出LoFaR位置编码方法，无需任何训练即可扩展基于RoPE的大语言模型的上下文窗口，同时降低内存和计算开销。 |
| [^31] | [Reversed Action Effects in Driving World Models](https://arxiv.org/abs/2612.50937) | 该论文揭示了驾驶世界模型可能以错误符号学习动作效应（即“反向动作效应”），例如预测更用力刹车反而会缩小与前方车辆的距离，这一现象在模拟器和多个真实驾驶数据集中均得到证实。 |
| [^32] | [Regular-to-Singular Transfer of Statistical Models: Which Statistics Should a Frozen Network Receive?](https://arxiv.org/abs/2612.50934) | 该论文提出“正则到奇异迁移”框架，证明由源模型变异性与接收特征敏感性构造的少量汇总统计量在更新冻结网络时具有最优的最坏情况超额损失，并为单调非线性解码器情形给出实现指定预测的最小范数编辑方法。 |
| [^33] | [Impact of Attack-Contaminated Traffic History on Unsupervised IoT Intrusion Detection](https://arxiv.org/abs/2612.50930) | 本文揭示了被感染设备中攻击流量会污染无监督IoT入侵检测器所依赖的流量历史，导致AUROC从0.694显著降至0.398，并提出无上下文准入（CFA）规则——仅在流量无历史时也表现为良性时才存入历史——从而消除这一性能损失。 |
| [^34] | [Forecasting Short-Budget Reasoning Accuracy: Grid Artifacts, Extrapolation Limits, and Readout Sensitivity](https://arxiv.org/abs/2612.50924) | 该论文证明仅用四个短预算锚点即可拟合曲线以预测推理准确率，但外推能力存在极限，且读取方式（如强制作答、沙箱对自测的处理）对测得的预算增益影响巨大，甚至可使增益正负号反转。 |
| [^35] | [Conic Programming for Transformer Certification](https://arxiv.org/abs/2612.50919) | 本文为任意深度Transformer的锥证书建立了精度理论，证明对整个网络的一次矩松弛（结合指数锥处理softmax的半定规划）的间隙在任意深度下对扰动半径均为二阶，从而能区分模型脆弱与验证器宽松。 |
| [^36] | [Neighborhood Growth and the Sample Complexity of Differentially Private Learning](https://arxiv.org/abs/2612.50893) | 该论文提出了刻画可实现样本邻域增长的组合量 $k_*$，并证明差分隐私 PAC 学习（可实现与不可知两种情形）的样本复杂度恰为 $\Theta_p(k_*\log(1+k_*))$。 |
| [^37] | [CAPRE: Counterfactual-Augmented Path-Based Reasoning for Extrapolative Link Prediction on Temporal Knowledge Graphs](https://arxiv.org/abs/2612.50890) | 提出CAPRE框架，通过基于路径的推理结合反事实负样本采样，实现时序知识图谱上具有泛化能力的外推链接预测。 |
| [^38] | [GRC-DM: Geometry-Robust Conflict-Aware Decision-Making for Unsignalized Intersections](https://arxiv.org/abs/2612.50878) | 本文提出GRC-DM框架，通过基于Frenet坐标系的冲突描述和自车条件交叉注意力构建排列不变的状态表示，使深度强化学习决策策略能够鲁棒地泛化到几何布局各异的无信号交叉口。 |
| [^39] | [Splice: Vision-Language Models Share Perception, Not Reasoning](https://arxiv.org/abs/2612.50862) | Splice揭示视觉-语言模型之间共享感知表征但无法共享推理计算，据此提出仅将源模型前三分之一层的隐藏状态经线性映射注入目标模型并让目标自主完成后续推理的方法，使8B目标模型在视频问答上保留79-97%的观看视频性能增益，且一个2B源模型可同时服务四个目标模型。 |
| [^40] | [Multi-Turn Hierarchical Policies with Consensus Distillation for Dense Video Captioning](https://arxiv.org/abs/2612.50856) | 该论文提出HiCoD，一种由规划器与执行器组成的多轮层级强化学习框架，并通过跨层级共识蒸馏选择应进入计划的步骤，在YouCook2和ViTT上实现了密集视频字幕生成与定位性能的提升。 |
| [^41] | [The Gauge of Low-Precision Fast Matrix Multiplication](https://arxiv.org/abs/2612.50850) | 提出一种在低精度（FP8）下安全使用快速矩阵乘法的方法：通过混合前逐行归一化并事后恢复尺度来消除块相加的尺寸失配舍入误差，同时离线校准各层混合系数以进一步降低量化误差，且运行时开销可忽略，从而加速 LLM 预填充。 |
| [^42] | [From Calendar Dates to Holiday Phases: A Transformer With Hierarchical Event Memory for Multi-Store Sales Forecasting](https://arxiv.org/abs/2612.50841) | 该论文提出THEM架构，通过将四级因果事件相位记忆嵌入时间自注意力机制，并辅以多尺度深度卷积、覆盖掩码交叉注意力和分解残差校准，解决了农历节假日逐年漂移及门店间需求波动差异导致的多门店销售预测精度下降问题。 |
| [^43] | [DyCauStock: Joint Causal Structure Discovery and Evolution Modeling for Stock Movement Prediction](https://arxiv.org/abs/2612.50828) | DyCauStock提出联合因果结构发现与演化建模框架，通过局部联合因果发现模块识别股票间同期性与滞后性因果依赖并建模其动态演化，从而在抑制冗余关联的同时提升股票走势预测效果。 |
| [^44] | [Bounded Cumulative Regret of GP-UCB at Critical Mat\'ern Smoothness](https://arxiv.org/abs/2612.50813) | 本文证明了在临界Matérn平滑度ν=d的无噪声优化中，GP-UCB的累积遗憾在无限运行中保持有界（至多为CB），并借助损失函数的局部多项式近似消除了传统界限中的对数因子。 |
| [^45] | [Response Fingerprints: Attributing Learned Priors in Inverse Problems](https://arxiv.org/abs/2612.50786) | 提出“响应指纹”方法，通过随机扰动测量并分析重建响应的频带能量谱，以闭式形式确定求解器的雅可比和正则化项曲率，从而在重建质量相同时归因识别求解器所学习到的先验。 |
| [^46] | [Sample--Memory Tradeoffs for One-Pass Learning with Noisy Labels](https://arxiv.org/abs/2612.50783) | 该论文刻画了带标签噪声的单遍学习中最优的样本-内存权衡，给出了多项式函数学习所需内存的精确刻画，并据此解决了 Garg 等人 2021 年提出的噪声奇偶性猜想。 |
| [^47] | [Adaptive Experimental Design for Efficient Treatment Effect Estimation with Automatic Neyman Error Minimization and Covariate Balancing via Riesz Regression](https://arxiv.org/abs/2612.50778) | 本研究提出一种基于Riesz回归的自适应实验设计方法，利用其对偶的协变量平衡性质改进Neyman分配策略，从而减少条件方差估计误差对处理分配的影响，实现更高效的平均处理效应估计。 |
| [^48] | [Robustness from Execution Structure in Learning-Augmented Non-Clairvoyant Scheduling](https://arxiv.org/abs/2612.50772) | 本文提出“服务包络”这一执行结构概念，证明在单机加权完工时间调度中，所有遵守该包络的非空转执行具有精确的 2√β 最坏情况比率，从而独立于预测的训练或更新方式刻画了鲁棒性保证。 |
| [^49] | [Pseudo-Label Reliability Is Not Supervision Value: Multi-Source Consistency and Decision-Boundary Effects in Graph Semi-Supervised Learning](https://arxiv.org/abs/2612.50765) | 该研究发现图半监督学习中伪标签的可靠性并不等于其监督价值：在困难的一致性节点上，即使换成真实标签也会降低性能，而两个标签的对称混合反而可能有益，说明决策边界效应比伪标签可靠性本身更为关键。 |
| [^50] | [Encoding Is Not Control: Which System-Prompt Rules Do Hybrid LLMs Read from Their Recurrent State?](https://arxiv.org/abs/2612.50760) | 本文提出因子化位置对齐缓存手术方法，首次系统区分了混合大语言模型读取系统提示规则的四种模式（循环主导、KV主导、协作、冗余），并揭示了不同模型间读取机制的显著差异。 |
| [^51] | [The Sample Cost of Long Gradient Steps](https://arxiv.org/abs/2612.50733) | 该论文证明了在凸二次函数上任意分配 $B$ 个梯度样本的最坏情况终端噪声至少为 $\sigma^2 S/B$ 量级，并给出通过步长排序、附加单位步长和按长度分批即可达到该下界的最优样本分配策略及精确常数。 |
| [^52] | [TimesFM-Picker: Seismic Phase Picking With a General-Purpose Time-Series Foundation Model](https://arxiv.org/abs/2612.50713) | TimesFM-Picker 通过冻结通用时间序列基础模型 TimesFM 并仅训练轻量输出头，无需地震数据预训练即可实现比 PhaseNet 更高精度、更低误报的地震震相拾取，尤其在低信噪比和跨区域泛化场景下优势明显。 |
| [^53] | [Score Centering Beyond The First Step](https://arxiv.org/abs/2612.50712) | 该论文将分数中心化重新表述为最小二乘回归问题并进行多步优化以纳入二阶信息，在相同rollout预算下相比GRPO和单步分数中心化显著提升了数学推理的峰值与平均准确率。 |
| [^54] | [Can Semantic Variables Run Without the Original Network? Certificates and Complexity for Executable High-Level Programs](https://arxiv.org/abs/2612.50710) | 提出一项更严格的检验标准——仅用语义变量的高层程序必须脱离原始网络独立运行并复现其转移和输出，给出了能从依赖图得到唯一最小变量选择的可验证条件，证明该最小选择问题一般为NP难，并在检验失败时提供区分“信息缺失”与“程序表达能力不足”的证书。 |
| [^55] | [Beyond First-Success Stopping: Unbiased Estimation of Pass@k Curves](https://arxiv.org/abs/2612.50708) | 本文提出 SeqPass 方法，允许在首次成功之后继续采样或提前停止，并通过端点覆盖定理给出在部分首次成功时间不可观测时对 pass@k 曲线进行无偏估计的充分条件。 |
| [^56] | [How Labels Can Make Language Models Overlook Answers in Their Own Notes](https://arxiv.org/abs/2612.50702) | 论文发现，仅改变笔记两侧标签的可见形式（显示与否）就能显著改变语言模型对自己笔记中答案的召回（最高提升72.6个百分点），并且部分失败可追溯至早期层读取标签时键值缓存条目受到的干扰。 |
| [^57] | [COVE: Concept Vocabulary Evolution for Streaming Continual Visual Instruction Tuning](https://arxiv.org/abs/2612.50699) | 该论文提出COVE方法，将流式持续视觉指令微调中的持续适应组织为一个不断演化的概念词汇库，通过在积累词汇上分解新样本、选择性细化可复用的历史单元来动态匹配不断变化的适应需求。 |
| [^58] | [LaMPlace: Learning to Optimize Cross-Stage Metrics in Macro Placement](https://arxiv.org/abs/2612.50688) | 提出LaMPlace方法，通过在离线数据上训练预测器来估计时序等跨阶段指标并学习掩码，从而在宏布局中直接优化衡量最终芯片质量的跨阶段指标，而非仅优化中间替代指标。 |
| [^59] | [Which Response Should We Label? Evaluating Best-of-$N$ Across Generation Budgets](https://arxiv.org/abs/2612.50684) | 该论文提出一种基于排名获胜概率的主动验证策略，通过固定验证概率并重加权标签，将准确估计整条 Best-of-N 准确率曲线所需的人工标注量从候选池规模的线性级降至对数级，并给出了匹配的理论下界和达到最优率的 Best-of-k 混合选择规则。 |
| [^60] | [Pareto Optimization with Agents: A Comparison of Reward Representations in Two Materials Design Tasks](https://arxiv.org/abs/2612.50677) | 本文系统比较了标量化分数、多目标向量、LLM文本反馈及向量与文本组合等不同奖励表示形式对LLM智能体在两个材料设计任务中探索帕累托前沿的性能影响。 |
| [^61] | [Credit Assignment When Rollouts Share a Prefix](https://arxiv.org/abs/2612.50673) | 本文揭示了GRPO在固定滚动树中共享前缀时组均值基线会把共享 token 的信用稀释为独立采样的 (G-n)/(G-1) 倍，提出通过从基线中排除后代并构造在每个非共享 token 上保持标准化信用的目标函数加以修正，其预测（3/7 与 4/7）在冻结模型实验中得到验证，但该修正仅改变策略更新幅度而未带来准确率提升。 |
| [^62] | [Smaller Classifiers, Same Decisions: When Does Compression Save Work?](https://arxiv.org/abs/2612.50670) | 该论文系统研究了线性分类器压缩后何时能真正节省计算工作量，比较了三种不改变决策结果的混合精度方法，实验表明仅重新检查不确定的分类器可减少13%的权重数据读取，而盲目重新检查所有分类器反而增加38%的开销。 |
| [^63] | [Supervise What You Certify: Stop-Harm Prediction for Early Stopping in Reasoning Models](https://arxiv.org/abs/2612.50663) | 本文提出 StopHarm 方法，直接监督“停止损害”事件（即早停导致答错而完整推理本可答对），使推理模型早停的学习目标与认证损失对齐，从而在节省推理成本的同时限制准确率损失。 |
| [^64] | [Linear graph optimal transport: theoretical guarantees and applications to graph comparison](https://arxiv.org/abs/2612.50630) | 提出线性fGOT方法，通过将每个图一次性对齐到公共参考并嵌入Bures-Wasserstein几何切空间，将图比较所需的成对对齐计算量从二次降至线性，同时保证欧氏距离与正定核，并给出线性化误差的理论界。 |
| [^65] | [Tight out-of-distribution assessment and certification of learning-based methods](https://arxiv.org/abs/2612.50624) | 该论文提出了基于最优传输模糊集的精确有限样本上界与下界，能够在所有偏移幅度下（包括旋转、遮挡等语义偏移）紧致地评估和认证学习模型的最坏情况性能。 |
| [^66] | [SPECTRA: Symbolic Program Execution and Corner-Targeted Robust Analog Optimization](https://arxiv.org/abs/2612.50620) | SPECTRA提出了一种免训练的双层优化框架，让语言模型合成可执行的 gm/ID 物理设计程序并通过 BSIM4 查找表反演，结合惰性工艺角生成策略，在紧张的仿真预算内实现全部45个PVT工艺角下的鲁棒模拟电路优化。 |
| [^67] | [Sycophancy as Reweighting: An Interpretable Model of How LLMs Yield to Users](https://arxiv.org/abs/2612.50619) | 本文提出一个可解释的两阶段概率模型，将LLM谄媚行为建模为对模型初始答案分布的重加权，发现切换率相似的模型对用户建议选项的加权强度可相差近一个数量级。 |
| [^68] | [The geometry of an uncertain future sets the cost of common ground](https://arxiv.org/abs/2612.50617) | 论文证明为已知问题压缩的系统间数据转换无法支持未来未知的问题，并从几何角度刻画了存储成本规律：问题方向已知时误差每减半的成本随维度线性增长，方向不受限制时呈平方增长，据此可在相同精度下节省41-45%的存储字节。 |
| [^69] | [Beyond Homogeneity: A Classification of Conservation Laws in Neural Networks](https://arxiv.org/abs/2612.50600) | 本文对神经网络中的守恒律进行了完整分类，证明了对于带偏置的全连接网络，非常数守恒律存在当且仅当激活函数为移位幂函数或指数函数，且在一般参数附近所有守恒律均可由神经元守恒律生成。 |
| [^70] | [Serving {\pi}0.5 on One Intel Arc Pro B70: Accuracy, Latency and Moving Scenes](https://arxiv.org/abs/2612.50598) | 本文证明单张 Intel Arc Pro B70 可通过 SYCL 后端优化与混合量化（FoldQuant W4A4 前缀 + 2 位动作专家）实时部署 π0.5，在 2,000 个回合中达到 98.1% 的标准 LIBERO 成功率，且每次推理能耗（5.5 焦耳）低于所有 RTX 5090 配置。 |
| [^71] | [The Optimizer Behind the Recurrence: Stability-Aware Learning Rates for Test-Time Training](https://arxiv.org/abs/2612.50590) | 该论文从理论上分析了TTT和Titans等测试时训练循环模型内部优化器的收敛性，揭示了优化器收敛特性与模型性能的直接联系，并提出了一种由数据块键计算得到的稳定性感知学习率，其效果达到甚至超过网格搜索的最优值。 |
| [^72] | [Differentiable Integer Linear Programming](https://arxiv.org/abs/2612.50582) | 提出DiffILO，一种无监督学习范式，通过新颖的概率建模将离散带约束的整数线性规划重新表述为连续、可微、无约束的优化问题，从而避免了监督方法中昂贵的训练标签生成成本以及训练目标与推理目标不一致的问题。 |
| [^73] | [State Mamba: Spatiotemporal EEG State-Space Model with Dynamic Brain Alignment for Cross-Subject Representation](https://arxiv.org/abs/2612.50570) | 提出了一种名为 State Mamba 的时空脑电状态空间模型，通过多通道 Mamba 架构联合建模并对齐空间与时间维度的大脑状态转移，从而学习跨被试一致且泛化的脑电表征。 |
| [^74] | [Low-Power GELU-Induced Dynamic Precision for Feed-Forward Networks in Transformers](https://arxiv.org/abs/2612.50566) | 该论文提出一种利用GELU激活函数低导数负值区域和近零输出集中特性来天然容忍量化误差的动态混合精度方案，对Transformer前馈网络的两个线性层分别进行INT4/INT8动态混合精度计算，从而显著降低计算与内存开销。 |
| [^75] | [Enumerating the Maximal Reasons of Tree Ensembles: Complexity and an Anytime Tableau](https://arxiv.org/abs/2612.50564) | 该论文研究树集成解释中枚举全部“最大原因”（不可再扩大的充分盒子）这一开放问题，刻画了其计算复杂性——验证列表完备性属于 coNP 而识别单个最大原因是 D^P-完全的——并提出了一种任意时刻可停的表格算法。 |
| [^76] | [When Does Synthetic Calligraphy Help? A Controlled Study of Transfer to Historical Arabic Text Recognition](https://arxiv.org/abs/2612.50554) | 该研究通过重复样本审计、按来源分组的数据划分和等优化预算的受控实验，系统评估了合成书法数据何时能真正提升对真实历史阿拉伯语文本的识别效果，揭示了以往研究中因数据泄漏和弱基线导致的收益高估风险。 |
| [^77] | [A 60.6 mW 0.386 mm^2 Automatic Speech Recognition Accelerator with K/V Local Token Merging and Phase-Aware Scheduling](https://arxiv.org/abs/2612.50550) | 本论文提出一款功耗仅60.6 mW、面积0.386 mm²的低功耗自动语音识别加速器，通过仅在K/V投影输入上执行16令牌局部窗口令牌合并（KV-LTM）的算法优化，以及相位感知调度硬件设计（在KV-LTM阶段并行、其余阶段流水线调度双矩阵乘法引擎），显著降低了计算工作负载与外部数据访问开销。 |
| [^78] | [Where to Focus Matters: Cubic Unfolding Interaction for Efficient Semi-Dense Feature Matching](https://arxiv.org/abs/2612.50547) | 提出CUPID框架，通过立方展开扫描和先验引导交互Mamba模块，在线性复杂度下增强跨图像交互，实现高效的半稠密特征匹配。 |
| [^79] | [BB-GRPO: An Uncentered Brevity Bonus for Chain-of-Thought Compression](https://arxiv.org/abs/2612.50540) | 提出BB-GRPO，通过为正确推理轨迹添加非中心化的简洁性奖励来压缩思维链长度，避免了传统中心化长度奖励导致的准确率下降，在Qwen3.5-4B上将MATH-500准确率从50.0%提升至91.6-93.2%并显著缩短推理长度。 |
| [^80] | [Signal Distortion, ST-Segment Bias, and Waveform Adaptation in Simultaneous Wearable Smartwatch and 12-Lead Electrocardiograms](https://arxiv.org/abs/2612.50537) | 该研究通过同步对比智能手表单导联与临床12导联心电图，发现信号差距的主要限制在于可穿戴设备的中频段增益偏差而非128 Hz采样率，并系统评估了心搏形态、ST段偏差及维纳滤波器与残差CNN等波形适配方法。 |
| [^81] | [Low-Dimensional Embeddings for Gaussian Scale-Mixture Kernels on Manifolds](https://arxiv.org/abs/2612.50511) | 该论文证明了在正可达半径的紧致子流形上保持高斯尺度混合核距离所需的随机傅里叶特征数量仅由内在维度、核尺度下的流形体积和混合测度尾部决定，与环境维度和点数无关，并对高斯核给出了紧致不可改进的 $O(\varepsilon^{-2}d)$ 特征数上界。 |
| [^82] | [The Turandot Protocol for Self-Renewing Reasoning Benchmarks](https://arxiv.org/abs/2612.50506) | 提出Turandot自我更新评估协议，让语言模型通过“既出题又解题”的方式持续生成更具挑战性的推理基准，并验证了模型解题能力与其出题难度之间的强相关性。 |
| [^83] | [What Aggregate Accuracy Hides in Multimodal Agent Memory](https://arxiv.org/abs/2612.50504) | 该论文提出MM-MemAudit干预式审计框架，揭示单一聚合准确率掩盖了多模态智能体记忆系统在存储、检索和推理各阶段的具体故障，并通过大规模评估发现各环节普遍存在的瓶颈。 |
| [^84] | [Moment-Matching Distillation: Which Moments Give Reliable Student Updates?](https://arxiv.org/abs/2612.50500) | 该论文刻画了矩匹配蒸馏中教师前缀上哪些矩能可靠指导学生更新，证明在固定正行权重与精确无正则化Bellman拟合下，最多k+1个额外冻结特征即可对每个终止奖励恢复教师-学生回报差距及其沿k个方向的导数（即使残差非零），且该特征数量是紧的。 |
| [^85] | [Sample-Only Coupling with a Retained Draw](https://arxiv.org/abs/2612.50499) | 该论文解决了仅凭抽样将已保留的一次抽取与另一分布抽取精确匹配的问题：证明了硬上限下最优失配等于两经验分布间的期望全变差（可由循环匹配器达到），并在平均预算下给出两个下界以及一条无需秩和概率、按发现顺序学习标签的规则，该规则在幂律情形下于两种约束中均达到最优阶。 |
| [^86] | [Analytical redundancy and the fundamental limits of fault detection: An information-theoretic perspective](https://arxiv.org/abs/2612.50484) | 本文从信息论角度刻画了故障检测的基本极限，将标签熵分解为四个贡献项，并区分了基于残差的分类器超额对数损失的三个来源，从而量化了物理约束能提供的诊断信息量，并证明了约束数量本身无法决定其诊断价值。 |
| [^87] | [Checking Clinical Risk Models for Directional Reversals and Incompatible Nested Outcomes](https://arxiv.org/abs/2612.50454) | 该研究提出了两种患者内部一致性检查方法（方向性逆转与不相容的嵌套结果概率），系统评估了七类临床风险模型，发现回归模型和单调约束的梯度提升树产生的逻辑矛盾远少于无约束树模型和表格基础模型。 |
| [^88] | [Accurate imputations can yield biased statistical estimates](https://arxiv.org/abs/2612.50444) | 该研究通过在神经心理学数据上对七种插补方法进行大规模基准测试，证明了逐点重建误差最低（即“最准确”）的插补仍可能产生有偏的统计估计，且不同的插补聚合策略甚至会反转效应量偏差的方向。 |
| [^89] | [The Materials Scientist Agent: Reinforcement Learning for Crystal Discovery](https://arxiv.org/abs/2612.50434) | 该论文开发了一个基于大语言模型的材料科学家智能体，通过强化学习训练40亿参数模型进行有针对性的晶体搜索，将稳定、独特且新颖结构的发现率相比监督微调提高了近一倍。 |
| [^90] | [Many Heads, One Pass: When Are Calibrated LLM Probes Worth Their Cost?](https://arxiv.org/abs/2612.50433) | 本文系统评估了在冻结LLM隐藏状态上训练的校准线性探针组的准确性、标签需求与运行成本，发现共享单次前向传递可带来38-48%的推理省时，但其收益大小取决于是否要求每个探针都维持自身的质量标准。 |
| [^91] | [Component Replacement in Transfer Learning Systems Under Joint Regret and Loss Criteria](https://arxiv.org/abs/2612.50428) | 该论文研究迁移学习系统中替换学习组件时必须保留多少源历史的问题，并给出了精确界：在“遗憾优先”选择下需要 $r+s+2n-1$ 条历史，而在保留所有遗憾-损失权衡的要求下需要 $r+s+n$ 条历史。 |
| [^92] | [Adapt, Then Certify: Stage-Decoupled Selective Prediction with Knowledge Graph Foundation Models on Unseen Graphs](https://arxiv.org/abs/2612.50418) | 该论文提出“先适应后认证”的阶段解耦选择性预测框架，先用预训练目标对未见图进行无标签适应，再用部分标签预算验证模型高置信答案的准确性并拟合排序线性门控，最后通过独立标签校准的保形选择返回错误率有上界的答案子集。 |
| [^93] | [Optimal Robust Pricing via Online Product Design](https://arxiv.org/abs/2612.50413) | 本文研究对抗者最多干扰C轮购买决策的鲁棒定价问题，借助在线产品设计中的遗憾最优探索技术，证明了确定性算法的最优遗憾为 Θ(C + (C+1)log log T / log(C+2))。 |
| [^94] | [Beyond Dataset Boundaries: Attention-Guided Brain Tumor Analysis with Nature-Inspired Fuzzy Optimization and Anatomical Feature Fusion](https://arxiv.org/abs/2612.50407) | 该论文提出了一种结合注意力引导分割RoI扩展、解剖特征融合、模糊分类层与自然启发ALHO优化算法的脑肿瘤分类框架，通过跨数据集泛化验证有效克服了传统两阶段框架的类间相似性、类别重叠及过拟合问题，提升了临床异质性场景下的泛化性能。 |
| [^95] | [CytoMemOmics: A Memory-Augmented Virtual Cell Agent for Multi-Omics Cytokine Perturbation Response Prediction](https://arxiv.org/abs/2612.50396) | 该研究提出CytoMemOmics，一种结合机制记忆与实验记忆的记忆增强型虚拟细胞智能体，利用多模态Transformer联合预测细胞因子扰动在多组学层面的细胞响应。 |
| [^96] | [More Steps Do Not Help: Overcoming Sampling Bias in Time-Series Diffusion Models](https://arxiv.org/abs/2612.50395) | 该论文发现时间序列扩散模型的采样偏差源于采样状态偏离统计特性已知的加噪训练数据，并提出前向边缘校准（FMC/FMC+）方法，在不需重新训练或额外网络评估的情况下将 Context-FID 显著降低59%至74%。 |
| [^97] | [On the Hidden Geometry and Minimax Regret in Stochastic Bandit Convex Optimization](https://arxiv.org/abs/2612.50388) | 该论文刻画了一类“墙”型随机 bandit 凸优化损失的隐几何，并对任意固定的 ℓ_p 范数确定了精确到常数的极小极大期望遗憾率 d^{1+2/(3·max{p,2})}·√n，揭示了墙的范数选择如何决定遗憾对维度 d 的依赖——例如欧氏墙给出 d^{4/3}·√n 阶，而无穷范数墙的遗憾阶更低。 |
| [^98] | [The Price of Recovery in Linear Bandits under Predictable Drift](https://arxiv.org/abs/2612.50364) | 本文证明在线性老虎机中为追踪可能变化的最优臂而持续采样的恢复代价使得 $\log K$ 因子不可或缺，并刻画了漂移损失下的极小极大遗憾 $\frac{d}{m^2}\log T+\sqrt{d\min\{T,B/m\}}$，同时给出一种无需先验信息的随机时刻采样算法来达到该速率。 |
| [^99] | [PAREX: Gold-Free Answer-Preserving Early Exit for Reasoning Models](https://arxiv.org/abs/2612.50363) | PAREX 提出了一种无需黄金标注的推理模型提前退出框架，通过在线训练由精确端点比较和可复用代理标签监督的紧凑轨迹预测器，并结合对数阈值控制器，在保证最终答案不变的前提下有效消除长思维链推理中的冗余计算。 |
| [^100] | [A Structure-Aware Pre-trained Language Model Can Improve RNA Secondary Structure Prediction](https://arxiv.org/abs/2612.50359) | 提出了6.5亿参数的二级结构感知RNA语言模型SSR-LM，通过二级结构感知片段掩码预训练任务显式整合结构基序，并在规模扩大三倍的新PDB衍生基准数据集上实现了RNA二级结构预测的最先进性能。 |
| [^101] | [Marginal-Preserving Latent Coupling for Reconstructing Arousal Trajectories](https://arxiv.org/abs/2612.50350) | 该论文提出一种边缘保持的潜在耦合方法，通过评级水平与切换倾向两个共享潜在变量耦合序数解码器的预测，从而重建两个锚点之间的缺失唤醒评级，在IEMOCAP数据上相比成对匹配链显著降低了联合对数损失。 |
| [^102] | [A NetFlow Benchmark House of Cards? Cumulative Feature Ablation in Intrusion Detection](https://arxiv.org/abs/2612.50347) | 研究发现NetFlow入侵检测基准的高分可能部分源于编码了基准服务布局与攻击时间安排的特征：累积特征消融后二分类攻击类F1几乎不变（0.9940→0.9924），而多分类宏平均F1从0.4809大幅跌至0.3569。 |
| [^103] | [Gaia: Stress-Testing Programmatic Policies via Active Environment Shaping](https://arxiv.org/abs/2612.50346) | 该论文提出Gaia框架，通过“主动环境塑形”（AES）下的观测过滤、在线状态与信念估计等算子，在涵盖网格世界、CartPole、Hanabi、MuJoCo运动控制等六个基准套件、共1,260个回合的严苛环境下对程序化策略进行压力测试。 |
| [^104] | [Decoupling Time and State: Non-Autonomous Semi-Linear Caching for Diffusion and Flow Transformers](https://arxiv.org/abs/2612.50343) | 提出SemiLinearCache——一种零校准、零探测的非自治半线性缓存方法，通过中心化岭外推去除开环时间趋势，并以递归秩-1 Good Broyden更新校正闭环新息（无需矩阵求逆），从而精确预测跳步残差，实现扩散与流匹配Transformer的免训练加速。 |
| [^105] | [MXFP4-BP211: Zero-Overhead Progressive Bit-Plane Decomposition for Per-Request Precision Scaling on Unified-Memory Blackwell MoEs](https://arxiv.org/abs/2612.50342) | 提出 MXFP4-BP211 渐进位平面布局与寄存器级解包原语，在不占用任何额外内存、磁盘或 CUDA 图的零开销条件下，实现统一内存 MoE 推理中按请求可动态选择的 2/3/4 位精度缩放。 |
| [^106] | [Direct generation of stable catalyst surfaces from target reaction energetics](https://arxiv.org/abs/2612.50338) | SCALAR方法结合条件潜在扩散模型与强化学习，从目标反应能量直接生成兼具稳定性与低过电位的催化剂表面，可突破0.37 V标度关系限制，性能超越商用催化剂。 |
| [^107] | [EntroMCU: A Hardware-Algorithm Vision for LLM Inference on Microcontrollers](https://arxiv.org/abs/2612.50328) | 本文提出EntroMCU硬件-算法协同设计愿景，通过带熵编码权重传输的三元GEMM内核、KV感知的SRAM/HyperRAM/Flash分级内存管理以及图操作优化，首次实现将Gemma 3（270M）级别的大模型部署到Cortex-M55级商用微控制器上。 |
| [^108] | [OROS-3D: Adapting a Forest Foundation Model to Sparse Airborne LiDAR on Steep Terrain](https://arxiv.org/abs/2612.50326) | 该论文提出 OROS-3D 自监督训练方法，让网络在抽稀点云上学习匹配看到密集点云的模型副本的输出，从而将森林基础模型 ForPT 成功适配到陡峭地形、低点密度的机载 LiDAR 地面点分类任务，服务于滑坡与泥石流研究的地形建模。 |
| [^109] | [Risk-Regularized Spectral Recycling for Continual Low-Rank Adaptation](https://arxiv.org/abs/2612.50325) | 该论文提出 RSR-LoRA，通过风险正则化的谱再利用机制惩罚输入条件下的函数漂移，并借助递归协方差谱上界提供可证明的漂移约束以及精确高效的结构化求解器，从而在持续学习中实现安全的方向重用与更优的低秩自适应性能。 |
| [^110] | [Words as Prototypes: Learning, Localizing, and Explaining Named Visual Concepts](https://arxiv.org/abs/2612.50315) | 该论文提出ProtoLang模型，首次将词语本身作为可解释视觉模型的原型，通过学习将词语的CLIP嵌入映射到DINOv2补丁空间，仅凭图像描述词语即可实现无需任何标注的视觉概念学习、定位与文字解释。 |
| [^111] | [Share the Model, Share the Labels: Gradient-Boosted Trees Can Reveal Their Training Targets](https://arxiv.org/abs/2612.50309) | 论文揭示了一个严重隐私风险：梯度提升回归树的叶子值会泄露训练标签——知道训练行特征的攻击者可通过求解多棵树叶子值构成的线性方程组，以近乎完美的精度恢复个体的训练目标值。 |
| [^112] | [Robometrics: Benchmarking Human Capabilities for Generalist Humanoid Robots](https://arxiv.org/abs/2612.50307) | 该论文提出了 Robometrics 基准，借鉴早期人类发展评估体系，通过涵盖认知、沟通与运动等五大领域50种能力的150个仿真任务，为通用型人形机器人提供系统化、可诊断的能力评测。 |
| [^113] | [The AI Co-Educator: A Framework and Guide for Verification in Machine Learning Higher Education](https://arxiv.org/abs/2612.50306) | 该论文提出“AI 共同教育者”框架，通过将学期工作流程与验证契约相结合，训练学生验证机器学习结果（如检测数据泄漏）的能力，并借助对闭源和开放权重模型的压力测试，帮助教师在作业发布前完善作业规范和评分标准。 |
| [^114] | [AgentBridge: Efficient State Synchronization in Cloud-Edge Agent Systems](https://arxiv.org/abs/2612.50305) | AgentBridge通过动态决定云边智能体之间同步什么信息、何时同步，将状态表示与事件驱动的执行控制相结合，实现知情的任务委派和及时干预，使任务成功率最高提升22.8%、平均完成时间最高缩短50.8%。 |
| [^115] | [The Price of Switching and Adaptation in Sequential Predictive Audits](https://arxiv.org/abs/2612.50299) | 本文量化了序贯预测审计中在免费与付费预测器之间切换的检测延迟代价，证明免费预测器间的切换代价为平方根级而付费预测器间的切换为线性级，并给出了匹配的延迟界、随机化的必要性条件以及最小目标增益对适应代价的控制作用。 |
| [^116] | [Rounding Errors and Bit Allocation in Mamba Language Models](https://arxiv.org/abs/2612.50297) | 该论文研究了Mamba语言模型量化中的比特分配问题，发现在经验Fisher分数中按输出行分组舍入误差能提升Mamba-1的预测性能但在Mamba-2 2.7B上效果相反，且恢复门控和值权重的精度可挽回绝大部分预测损失。 |
| [^117] | [Generative Energy-Based Models via Attractor Modeling](https://arxiv.org/abs/2612.50291) | 本文提出吸引子建模（AM），通过在多个采样时间尺度上进行分布匹配来重塑能量函数，实现了1.59 FID的ImageNet 256x256上最先进的能量模型生成效果。 |
| [^118] | [EchoAlign: Learning Personalized Style from Parts to Whole](https://arxiv.org/abs/2612.50284) | EchoAlign 提出了一种两阶段偏好学习方法，在冻结语言模型主干的前提下，将个性化风格偏好逐步编码为紧凑的软提示，实现了从单个风格属性到完整风格偏好的高效适配与复用。 |
| [^119] | [Procedo: Learning Process References from Passing Runs to Evaluate Computer-Use Agents](https://arxiv.org/abs/2612.50281) | Procedo 提出了一种无需手写检查点的评估框架，通过从多个成功轨迹中自动学习参考状态机和里程碑，从路径经济性、路径贴合度和里程碑进展等角度评估计算机操作智能体达成目标的过程质量，而不仅仅判断任务成败。 |
| [^120] | [Two Vectors per Token: Exact Gradient Accumulation for Mixture-of-Experts](https://arxiv.org/abs/2612.50278) | FactorGrad 利用 SwiGLU 层中被选中专家共享输入和缩放输出梯度的特性，通过每层每 token 仅存储两个向量并逐层重建梯度，实现了混合专家模型的精确梯度累积，相比稠密累积最多节省 6.8 倍的增量 GPU 内存。 |
| [^121] | [What is the sparsest neural network that fits the data?](https://arxiv.org/abs/2612.50276) | 本文将“寻找能插值给定训练数据的最稀疏神经网络”问题形式化为混合整数线性规划，并利用 ReLU 正齐次性与神经元排列对称性破缺来强化模型，从而在 900 秒内对 230 个实例中的 169 个成功证明了网络稀疏性的最优性。 |
| [^122] | [Structure-Guided Generative Diffusion: A Dyson Brownian Motion Approach](https://arxiv.org/abs/2612.50269) | 提出截断戴森布朗运动（T-DBM）这一结构引导的生成扩散框架，将库仑排斥与对数势垒等解析结构力直接嵌入随机动力学并与学习得到的残差分数分离，从而在保证谱可行性（排序、正定性、谱界）的同时实现对目标协方差谱分布的数据驱动适应。 |
| [^123] | [Cross-modal drifting](https://arxiv.org/abs/2612.50266) | 提出跨模态漂移（CMD）框架，通过邻近源观测的成对目标按源空间距离加权构建条件目标代理来训练生成器，在生物基准上取得最低平均能量分数，且推理时仅需单次网络评估、无需邻域检索。 |
| [^124] | [Distill, Then Backtest: Evaluating Time Series Foundation Models on Years They May Have Seen](https://arxiv.org/abs/2612.50264) | 提出了一种“蒸馏后回测”方法，通过让学生模型模仿时间序列基础模型的行为并在数十年历史数据上回测，从而在模型可能已见过评估年份的情况下对其长期性能做出可靠、覆盖良好的估计。 |
| [^125] | [CHAT: Automated, constrained and hard-label attacks on tabular models](https://arxiv.org/abs/2612.50258) | 该论文提出CHAT方法，利用大语言模型自动挖掘高质量领域约束，并实现了首个针对表格模型的硬标签实用黑盒对抗攻击。 |
| [^126] | [Bayesian Wavelets: Target-Connected Multiresolution Approximation of Bayesian Networks](https://arxiv.org/abs/2612.50257) | 本文提出“贝叶斯小波”——贝叶斯网络联合对数概率的多分辨率分解方法，揭示了网络结构如何导致“更好地逼近联合分布反而可能降低预测精度”这一反直觉现象，并将预测误差与传播小波的幅值联系起来。 |
| [^127] | [A Multiclass Dataset For Coronary Artery Segmentation With Segment-Level Anatomical Labels](https://arxiv.org/abs/2612.50256) | 提出了MACS-18数据集，为40例CCTA图像提供拓扑连续的管腔重新标注，并依据SCCT-18标准给出760个分段级解剖学标签，弥补了现有开放冠状动脉分割数据集管腔不连续、缺乏标准化区域标注的不足。 |
| [^128] | [ReCarve: Exact Unlearning When Shards Are Carved from the Data](https://arxiv.org/abs/2612.50250) | 提出ReCarve方法，揭示当数据分片划分由数据本身推导（如聚类或流分段）而非预先固定时精确遗忘会失效，并通过每次删除后基于存储的摘要统计信息重新计算划分来满足“结构性再训练等价性”条件，从而在数据驱动分片场景下实现精确遗忘。 |
| [^129] | [Gaussian approximation for covariance-mixture posteriors](https://arxiv.org/abs/2612.50244) | 该论文提出一个谱比率判据，精确刻画了协方差混合后验的高斯近似（矩匹配与Kass--Steffey近似）的精度：比率为零时误差消失，有界时误差由均值与协方差得分主导，发散时后验与任何高斯分布分离，并据此为二次可信区域推导了分位数校正。 |
| [^130] | [How Much Is Left to Learn? Predicting Model Accuracy Beyond the Learning Curve](https://arxiv.org/abs/2612.50236) | 该论文提出从小规模试验样本估计预测模型在更长历史或更多观测下的精度提升空间，通过岭回归偏差外推的稳定性指数、条件二阶矩估计以及“难度相等孪生”方法，实现了对线性和非线性学习器学习曲面的可靠预测。 |
| [^131] | [Cache Complete Cone Prefill for Local-Attention Decoders](https://arxiv.org/abs/2612.50232) | 提出C3P方法，通过从输出logits和缓存状态反向追踪依赖关系、仅执行必要的锥形计算子集，在无需训练或校准且保留预训练权重的前提下，将局部注意力解码器的预填充延迟最高降低10.6%。 |
| [^132] | [Reproducibility and Model Evaluation Practices in Machine Learning Research on Building Energy Systems](https://arxiv.org/abs/2612.50230) | 该研究通过对215篇建筑能源系统领域机器学习论文的系统评估，首次揭示了该领域可重复性和模型评估实践严重缺失的问题——仅4%的论文公开代码、仅6%设置朴素基线、仅3%进行统计显著性检验，为改进该领域的研究规范提供了实证依据。 |
| [^133] | [JEPA-Loc: Learning to Track with Fewer Wireless Resources via World Models](https://arxiv.org/abs/2612.50227) | 该论文提出JEPA-Loc，通过基于联合嵌入预测架构（JEPA）学习世界模型来维护UE的潜在信念状态，从而在UE移动性和信道特性未知的情况下，智能地在各基站和时隙间分配PRS资源，以更少的无线资源实现5G/6G网络中的持续用户设备追踪。 |
| [^134] | [$\mu$AP: Feature Learning with Standard Attention in the Infinite-Width Limit](https://arxiv.org/abs/2612.50218) | 该论文提出广义最大特征学习原理（μAP），突破了μP中1/n注意力缩放的限制，使得Transformer在无限宽度极限下也能采用标准的1/√n注意力缩放实现有效的特征学习。 |
| [^135] | [Information Required to Preserve Past Learning](https://arxiv.org/abs/2612.50215) | 该论文提出一个共享响应框架，量化了在持续学习中为保持旧任务准确度并适应新查询所需的历史信息量，并揭示出将查询延迟到压缩之后会使记忆代价从 Θ(N) 上升到 Θ(N^{3/2}) 比特。 |
| [^136] | [E-CONAN Framework for Evaluating Textual Generative Models](https://arxiv.org/abs/2612.50213) | 该研究将最初面向文本简化的E-CONAN语义评估框架扩展至更广泛的生成式语言任务和多语言场景，通过基于大语言模型的文本蕴含判断来评估生成文本的语义一致性，并提供逻辑语义准确性与软逻辑语义准确性两个互补的评估指标。 |
| [^137] | [Learn Beyond Shortcuts, Teach With Selectivity: Multi-Omics Privileged Learning for Multitask Precision Oncology in Breast Cancer](https://arxiv.org/abs/2612.50210) | 该论文提出多组学选择性教学框架（MOST），通过显著性正则化教师抑制多模态捷径、并以信息瓶颈专家混合实现选择性知识迁移，从而在乳腺癌多任务精准肿瘤学中提升仅基于DCE-MRI的分子预测性能。 |
| [^138] | [Superhuman AI for real-world multiplayer poker](https://arxiv.org/abs/2612.50198) | AlphaBelief是首个在筹码和规则可变的真实多人扑克环境中击败世界顶尖职业选手的AI，仅通过单个服务器上的自我对弈训练、不依赖任何人类数据，即可实时做出超人类水平的决策。 |
| [^139] | [MAGE: Matrix-Weighted Attention Graph Energies for LLM Family Fingerprinting](https://arxiv.org/abs/2612.50197) | MAGE 框架将自注意力建模为矩阵加权图并定义三种注意力能量指标，其逐层分布在不同输入下保持高度一致，可作为模型指纹用于大语言模型家族的分类识别。 |
| [^140] | [Does Each Fine-Tuning Run Need Its Own Data Selection Strategy?](https://arxiv.org/abs/2612.50196) | 该论文通过在七条数据选择规则间交换最终选择来量化“为每次微调运行定制数据选择策略”的收益，发现大部分汇总收益在交换后依然保留，表明收益主要来自通用有效的规则而非针对单次运行的定制。 |
| [^141] | [CounterGround3D: Probing and Improving 3D LMM Grounding with a Counterfactual Intervention Benchmark](https://arxiv.org/abs/2612.50188) | 该论文提出CounterGround3D反事实干预基准，通过重新着色、翻转、添加、移除、替换和移动六种点云干预操作，直接检验3D大型多模态模型的定位预测是否真正基于视觉证据，揭示并改进其过度依赖语言先验而忽视视觉输入的问题。 |
| [^142] | [Heuristic Learning for Time Series Forecasting: Beating Neural Forecasters with Code and Common Sense](https://arxiv.org/abs/2612.50186) | HeurTS让大语言模型通过阅读数据历史、反思早期误差并总结十一条序列行为观察来编写无需训练权重、可读且可独立运行的时间序列预测程序，其预测平方误差比同数据训练的最佳神经模型低9.0%。 |
| [^143] | [AQSpike: Efficient FPGA Hardware Generation for Spiking Neural Networks](https://arxiv.org/abs/2612.50180) | AQSpike是一个开源的训练到FPGA框架，通过在训练中为脉冲神经网络学习细粒度的异构定点精度，并自动生成位精确、结构感知的RTL硬件代码，同时解决了量化误差和延迟-资源权衡这两大FPGA实现难题。 |
| [^144] | [A Foundation Model for Two-Sample Testing](https://arxiv.org/abs/2612.50175) | 本文提出了基于合成数据预训练的双样本检验基础模型TWINS，它无需在新数据上重新训练即可利用全部样本进行高功效检验、在有限样本中控制第一类错误，并在拒绝原假设后揭示分布差异的类型。 |
| [^145] | [EvoCost: Cost-Effective Agents via Harness Self-Evolution](https://arxiv.org/abs/2612.50163) | EvoCost框架让智能体工具框架从执行经验中自我进化，自动识别并消除可跳过、折叠、批量化或重定向的不必要交互，在满足任务性能要求的同时显著降低LLM智能体的推理成本。 |
| [^146] | [From Sparse Physical Labels to Dense Latent Distance Geometry: Calibrating JEPA with Internal Relation Sources](https://arxiv.org/abs/2612.50135) | 提出内部关系源构建方法，利用非线性关系教师生成稠密伪距离并蒸馏到马氏度量中，仅用1%-5%物理标注即可有效校准冻结JEPA编码器的潜在空间距离几何，克服了成对监督的维度瓶颈。 |
| [^147] | [Localizing Numerical Failure Modes in Large Language Model-Based Fault Diagnosis for Predictive Maintenance: A Step-Level Evaluation Across Models](https://arxiv.org/abs/2612.50131) | 本研究提出五阶段瀑布式验证框架，在推理步骤级别定位LLM故障诊断中的数值错误来源，发现诊断错误主要集中于计算阶段，并随算术复杂度呈梯度分布。 |
| [^148] | [ReThink: Hierarchical Recurrent Thinking for Autonomous Research](https://arxiv.org/abs/2612.50127) | ReThink提出了一个层次化循环思维框架，通过“方向-问题-假设-机制-技术”五个抽象层的结构化研究轨迹以及兼具前向推理与反向归因能力的循环思维单元，解决了AI4AI系统中想法生成非结构化和奖励归因不足的难题，推动自主研究从局部优化迈向根本性方法论创新。 |
| [^149] | [Asymptotically Optimal Gaussian Bandits with Adaptive Corruption](https://arxiv.org/abs/2612.50118) | 该论文提出了一种无需污染预算信息的 anytime 算法 \armwise，用于自适应污染下的高斯老虎机问题，实现了渐近最优遗憾，且期望污染项系数与间隙和臂数无关。 |
| [^150] | [Rather Than Enforcing Gaussianity, Optimize Noise with Muon](https://arxiv.org/abs/2612.50115) | 论文证明预训练生成器无需强制噪声满足高斯性，真正破坏样本的是通过更新过程进入并积累的连贯模式，因此应在每次更新时而非在潜变量上施加滤波，而均衡更新奇异值的最简滤波器恰好就是Muon的正交化。 |
| [^151] | [TrustContrast: A Minimal-Contrast Benchmark for Over-Refusal and Trust Boundaries in Multi-Agent LLM Systems](https://arxiv.org/abs/2612.50113) | 该论文提出TrustContrast基准，通过250对长度与词汇高度相似的安全/不安全最小对比样本，系统评估多智能体LLM系统中合法任务交接被错误阻断的“过度拒绝”问题，并利用迭代对抗去偏消除词袋捷径带来的虚假评估效果。 |
| [^152] | [GeoTempo: Causal Equivariant Autoregressive Flows for Geometric Dynamics](https://arxiv.org/abs/2612.50112) | GeoTempo是一个SE(3)等变自回归流匹配框架，通过将等变多体相互作用与因果时空编码相结合来捕捉原子协同运动，在分子动力学轨迹生成基准上将ADE和FDE误差降低了60%以上。 |
| [^153] | [Suppressed LLM Behaviors Can Remain When Blind Audits Find Nothing](https://arxiv.org/abs/2612.50109) | 研究发现，被微调抑制的大语言模型行为即使在盲审中无法被察觉也依然存在于模型中，因为这些模型比从未拥有过该行为的对照模型用更少的训练步骤就重新学会了被抑制的习惯。 |
| [^154] | [Activation Programming for Reasoning Repair in Language Models](https://arxiv.org/abs/2612.50108) | 提出激活编程（AP）方法，利用输出扰动探测和梯度加权定位关键神经元，并在冻结模型做出选择前施加偏移量来修复反复出现的推理错误，同时发现简单的“逗号+换行”token即可复现大部分修复效果。 |
| [^155] | [Balancing Accuracy and Efficiency in Time Series Foundation Model Selection](https://arxiv.org/abs/2612.50098) | 提出成本感知时间序列选择器CATS，基于序列特征在运行任何模型之前决定需运行的模型，并通过置信机制灵活权衡成本与预测误差，同时仅在合成序列上训练以降低训练成本。 |
| [^156] | [UniFlow-IAD: A Unified Multimodal Model for Industrial Anomaly Detection, Grounding, and Generation](https://arxiv.org/abs/2612.50087) | UniFlow-IAD 是一个仅用公开源类别数据训练的统一像素流多模态模型，无需目标域图像或测试时切换权重，即可同时完成工业异常检测（通过对称反事实生成流图）、缺陷定位以及缺陷修复编辑。 |
| [^157] | [Act Fast, Stop Right: Benchmarking Adaptive Action Batching in GUI Agents](https://arxiv.org/abs/2612.50070) | BatchBench是一个跨Linux、macOS和Windows的可复现GUI智能体基准测试，通过139对配对任务评估智能体自适应动作批处理能力（决定哪些步骤一起执行以及何时停止观察），发现大多数开源模型批处理过短且很少通过，闭源模型表现更好但违规率高，其中未经授权的修改是最常见的违规行为。 |
| [^158] | [Safety Certificates for Systems with Memory: Applications to Fractional-Order Dynamics](https://arxiv.org/abs/2612.50062) | 该论文提出了一种基于有限记忆表示的类Bellman向后递归方法来构造长期风险下界，并结合确保持续可行性的控制动作约束，为具有长程记忆的随机系统（如分数阶动力学系统）提供了高效的在线安全证书。 |
| [^159] | [RoboLesson: Closing the Learning Loop for Robot-Use Agents via Adaptive Curricula](https://arxiv.org/abs/2612.50057) | RoboLesson是一个自动化闭环学习系统，通过自适应课程诊断机器人使用智能体的弱点、按需生成针对性练习场景并更新模型，从而实现从仿真交互中可扩展的学习。 |
| [^160] | [Hidden Tokenization Tax in Masked Diffusion Language Models](https://arxiv.org/abs/2612.50054) | 该研究揭示了掩码扩散语言模型中的“隐藏分词代价”：训练与推理之间词内依赖可见性的错配是并行重建与顺序重建损失差距的主要来源，且更细粒度的分词会进一步扩大这一差距。 |
| [^161] | [Mask Fields in Video Diffusion Transformers: Diagnosing and Calibrating Internal Localization for Training-Free Editing](https://arxiv.org/abs/2612.50053) | 该论文系统诊断了视频扩散Transformer中主体token交叉注意力作为不稳定“掩码场”的内部行为，揭示空间碎片化与时间抖动可在提取后校准修复而图形-背景分离必须依赖层选择，从而为免训练视频编辑提供了内部定位的诊断与校准方案。 |
| [^162] | [Overcoming Stiffness Barriers in Neural ODE Training](https://arxiv.org/abs/2612.50038) | 本文提出将生成率参数化、导数匹配初始化与同步配置法相结合以避免对初值求解进行微分，从而在刚性神经常微分方程训练中克服打靶法梯度消失导致的训练障碍。 |
| [^163] | [Routing by Block Summaries Can Miss High-Scoring Keys in Compressed Sparse Attention](https://arxiv.org/abs/2612.50036) | 该论文揭示压缩稀疏注意力中基于块摘要的路由会因摘要网格与路由网格不对齐而遗漏高评分键，并提出Axis16方法，通过在查询选择的坐标上对保留键评分并重排序候选，将最差阶段准确率从95.51%提升至98.57%。 |
| [^164] | [Does Calibration Data Matter for Static Key-Channel Selection in Mixed-Precision KV Cache Quantization?](https://arxiv.org/abs/2612.50015) | 该研究证明混合精度KV缓存量化中的静态键通道选择对校准数据领域具有很强鲁棒性——即使校准文本与目标领域不匹配，模型困惑度几乎不受影响，但随机选择通道则会显著损害性能。 |
| [^165] | [OARS-KV: Output-Aware Ranking with Query-Aware Static Allocation for Mixed-Precision KV Cache Quantization](https://arxiv.org/abs/2612.50003) | OARS-KV是一种无需在线评分的混合精度KV缓存量化方法，通过新的输出感知分数ERS离线选出每层需保留4比特的关键通道，在2比特量化下以极小的额外比特开销显著减少精度损失。 |
| [^166] | [FuExoMLP: Lightweight state-conditioned mapping of future covariates for time series forecasting](https://arxiv.org/abs/2612.49998) | 提出轻量级MLP预测器FuExoMLP，通过将历史轨迹投影与视界局部的逐步未来协变量映射分离，并以紧凑近期状态摘要作为可选条件，在线性复杂度下建模状态与外生变量的非加性交互，且可作为FuExoAdapter迁移到其他骨干网络。 |
| [^167] | [On Candidate-Specific Bias for ATE Estimator Selection](https://arxiv.org/abs/2612.49988) | 论文提出ARES方法，证明结果模型即使对ATE本身估计不佳，仍可通过误差抵消机制准确评估候选估计器的偏差，从而仅凭观测数据选出偏差最小的ATE估计器。 |
| [^168] | [Which Score Centering Errors Matter? Tail Approximation and Optimizer Dynamics in LLM Reinforcement Learning](https://arxiv.org/abs/2612.49984) | 在大语言模型强化学习的分数中心化中，只需一个标量修正尾部总概率质量即可几乎达到精确修正的训练效果，而进一步修正尾部内部的分布残差反而会损害训练表现。 |
| [^169] | [Semi-Supervised Policy Learning with Surrogate Outcomes](https://arxiv.org/abs/2612.49978) | 该论文证明在随机实验中，利用人人可观测的替代结果数据可以在不提升主结果条件平均处理效应估计精度的前提下大幅减少策略学习所需的标签验证量，并提出预测驱动的离线策略学习方法来实现这一节省。 |
| [^170] | [LDIS: Efficient Long-Context Training Data Synthesis via Interleaved Study](https://arxiv.org/abs/2612.49969) | LDIS 通过让教师模型从文档递增前缀生成问答对并将其按位置与源文本交错排列，为序列注入依赖先前内容的答案监督信号，从而高效合成训练数据并显著提升模型的长上下文性能。 |
| [^171] | [RePT: Re-targeted Post-Training for Multi-Agent Traffic Simulation](https://arxiv.org/abs/2612.49958) | 论文提出RePT方法，通过将强化学习后训练重定向到监督模型表现最差的困难场景（在训练前一次性选定），解决了现有方法大部分梯度浪费在模型已掌握的场景、而困难场景奖励信号几乎无差别导致更新失效的问题。 |
| [^172] | [Understanding Generalization and Memorization in Diffusion Models through Feature Learning](https://arxiv.org/abs/2612.49947) | 本文通过分析softmax网络在去噪得分匹配训练下的动力学，揭示了扩散模型经历从泛化到记忆的转变，该转变包含两个性质截然不同的特征学习阶段，其中第一阶段出现“特征凝聚”现象，即所有特征向量向高斯均值方向集中。 |
| [^173] | [Size Matters in Anomaly Detection, Especially for Small Defects](https://arxiv.org/abs/2612.49941) | 提出无需训练的异常检测器 LiNA，通过保留更精细的 patch 网格，结合固定大小随机内存、双自监督编码器的白化残差，以及“线性映射排序图像、非线性映射定位缺陷”的双重特征读取策略，显著提升了微小缺陷的定位精度。 |
| [^174] | [Across Prompts or Within Groups? Selective Continuation for Group-Relative Reinforcement Learning](https://arxiv.org/abs/2612.49920) | 该论文通过分解组相对强化学习的组中心策略梯度，证明了在固定token预算下跨提示重新分配续写资源（配合学习先验与每提示一次采样）优于组内更细粒度的选择，可在相近成本下将梯度均方误差最多降低约39%。 |
| [^175] | [Estimating and Certifying an LLM Judge's Order-Averaged Winner](https://arxiv.org/abs/2612.49882) | 本文研究了当大语言模型裁判对回复顺序敏感时如何采样排列顺序以找回顺序平均意义下的最优回复，发现位置平衡采样能显著提升胜者找回率和与穷举评判的一致性，而独立采样配合序贯检验更利于在给定风险水平下对胜者进行统计认证，并将顺序选择与序贯检验接收得分的方式解耦。 |
| [^176] | [DLeap: Scaling Parallel Speculative Decoding via Conditional Context Retrieval](https://arxiv.org/abs/2612.49871) | DLeap通过将块并行起草重构为“候选召回+并行条件上下文检索”，并利用条件精炼层（CRL）查询缓存上下文，同时实现了投机解码的单次前向并行性与强词元间因果性。 |
| [^177] | [A $2$-closed permutation group with nonuniversal first-order invariant networks](https://arxiv.org/abs/2612.49868) | 本文通过构造一个 2-闭的置换群（S₆ 作用于六元集的无序对）作为反例，推翻了 Maron 等人关于一阶 G-不变神经网络普适性的猜想：这类网络无论激活函数如何选取都无法区分六边形图与两个不相交三角形，而一个三次 G-不变多项式却能做到。 |
| [^178] | [CellExam: Evaluating Large Language Models Across Five Single-Cell Tasks](https://arxiv.org/abs/2612.49864) | CellExam基准测试利用来自18个公开数据集的6,803个问题，评估了十个LLM、两个单细胞基础模型和两个线性模型在五类单细胞任务上的表现，发现最强LLM虽在全部任务上超越随机水平，但线性模型在13个子任务中的9个上仍优于所有LLM。 |
| [^179] | [Capacity and Architecture in Quantum-Generated Linear Classifiers: An Image Classification Study](https://arxiv.org/abs/2612.49836) | 该论文通过全因子实验设计系统评估了特征表示、电路容量、深度、拟设族和初始化等架构因素对量子生成线性分类器图像分类性能的加性与交互影响，填补了此类模型架构设计实证研究的空白。 |
| [^180] | [HiQ-CEEN: High-order causality-enforced evolutional networks with quasi-Newton optimization for long-time integration of PDEs](https://arxiv.org/abs/2612.49831) | 提出HiQ-CEEN，将因果约束演化网络推广至任意阶隐式龙格-库塔格式的统一框架，并采用自缩放拟牛顿优化求解局部最小二乘问题，从而实现偏微分方程更高精度、更高效的长时间积分。 |
| [^181] | [Success-Guided Activation Steering: Prompt-Level Prediction and Gating at Matched Safety](https://arxiv.org/abs/2612.49823) | 本文提出在提示级用线性探针预先预测激活转向能否纠正模型的拒绝失败，并据此对转向进行门控，从而在保持与始终开启转向同等安全性的同时，显著缓解过度拒绝和能力损失问题。 |
| [^182] | [Finite-Depth Analysis and Simple Training-Free Tangent-Step Control for Mamba](https://arxiv.org/abs/2612.49810) | 本文对Mamba的token表示动力学进行了有限深度理论分析，并据此提出了一种简单免训练的推理时方法——延迟切向步长控制（D-tan），通过限制token方向的变化来控制表示演化。 |
| [^183] | [The Preview Gate: Holding Previews of AI-Generated Images Until They Are Approved](https://arxiv.org/abs/2612.49804) | 提出预览门控机制，形式化证明若一次审批涵盖所有帧则只需保留最新帧，若每帧需单独审批则所有等待帧都不可丢弃，并通过实验验证“选择最新已批准帧”的策略可满足全部272个测试请求。 |
| [^184] | [Dual-branch Neural Quantum States](https://arxiv.org/abs/2612.49803) | 提出DuoNQS框架，将保持对称性的波函数与自回归采样器统一为单一神经网络的双分支，在不牺牲精度的情况下实现高效采样，在海森堡模型模拟中相比最佳基线取得至少14.77倍的加速。 |
| [^185] | [What Expert Tasks Teach Inkling: Reinforcement Learning for Professional Work](https://arxiv.org/abs/2612.49801) | 该研究通过对专家撰写的专业任务（医疗、金融、法律、税务与会计）进行以专家评分标准为奖励的强化学习后训练，显著提升了开源模型在长篇职场任务基准 Dayjob 上的通过率，且这种提升能泛化到训练中未见过的工具、时限和评判条件。 |
| [^186] | [Replay Boosting: Learning to Update Forecasts under Shared Shocks](https://arxiv.org/abs/2612.49791) | 该论文提出“回放提升”方法，通过掩蔽历史结果学习协方差滤波器的误差并将其与表格基础模型结合，在共同冲击下的预测更新任务中相比TabICLv2和TabPFN-3.5分别降低4.4%和3.6%的汇总归一化平方误差。 |
| [^187] | [What Does a Compressed AI Safeguard Miss? Counting the Detections Lost After Quantization](https://arxiv.org/abs/2612.49790) | 量化压缩的AI安全防护模型虽然在总体平均分数上几乎与原版无异，但实际上会漏检大量原版能识别的不安全请求（4位版本漏检率达4.2%），而这种检测损失在公开发布的聚合指标中完全无法体现。 |
| [^188] | [When More Entities Are Not More Data: Shared-Surprise Regression for Noisy Cross-Sections](https://arxiv.org/abs/2612.49787) | 论文提出共享惊异回归（SSR）方法，证明了在噪声横截面数据中额外实体的价值递减（极小极大误差与有效步数 TN/(N+N*) 成反比），并通过编码器与高斯过程回归相结合，在十一国的股票评估中超越了六个竞争方法中的最强者。 |
| [^189] | [How Transformers Represent Hierarchies: A Local-to-Global Mechanism](https://arxiv.org/abs/2612.49786) | 该论文揭示了Transformer通过逐层的“局部到全局”机制来表示潜在的层次结构——早期层积累局部模式，后续层将其聚合为紧凑摘要用于下一词元预测。 |
| [^190] | [Toward knowledge-informed dynamics inference: Incorporating lineage knowledge into single-cell dynamics modeling via coupled optimal transport](https://arxiv.org/abs/2612.49772) | 提出了耦合最优传输流匹配框架（COT-FM），通过共享形变场将谱系条形码的先验对应知识融入单细胞动态最优传输建模，实现了理论上的静态-动态等价性以及高效的无需仿真的流匹配算法。 |
| [^191] | [Choosing an AI Safeguard for Many Languages: How Small Score Changes Can Change the Choice](https://arxiv.org/abs/2612.49767) | 该论文推导出一种精确检验方法，用于量化使基于极小极大遗憾准则的AI安全防护模型选择发生改变所需的最小分数变化，并通过四项已发表评估和UbuntuGuard非洲语言基准实验证明，此类模型选择可能是脆弱的。 |
| [^192] | [Copulas for Explainable AI -- From Scenario-Specific Sensitivity to Distribution-Based Explainability](https://arxiv.org/abs/2612.49757) | 该论文提出了一种基于Copula刻画冻结模型联合输入-输出分布的模型无关全局可解释性框架，在估计一次后即可反复执行场景特定的解释查询而无需重新调用原模型，并从理论上揭示了传统敏感性指标的不足。 |
| [^193] | [Target-Specific Semi-Supervised Learning under Complementary Label Coverage](https://arxiv.org/abs/2612.49742) | 该论文针对多站点互补标签覆盖下的半监督学习建立了完整的识别理论与极小极大最优风险速率，刻画了标注与未标注样本的耦合结构，并揭示了方法适应性上的尖锐二分法。 |
| [^194] | [Intermediate-Goal-Informed Scorer for Long-Horizon Goal-Conditioned RL](https://arxiv.org/abs/2612.49737) | 本文提出中间目标知情评分器（IGIS），通过利用中间目标信息学习更具区分性的动作评分表示，解决了长时程目标条件强化学习中难以可靠区分哪些原始动作对遥远目标有用的问题，同时避免了分层方法的额外复杂性。 |
| [^195] | [Forecasting Car-Following Dynamics from Naturalistic Driving Logs](https://arxiv.org/abs/2612.49710) | 该论文提出K-FB模型，通过分别编码自车、前车和车道数据流、跨流消息交换预测纵向作用力，并结合精确运动学方程与闭环状态反馈，实现了物理一致且更准确的跟车动力学预测。 |
| [^196] | [RoGE: Benchmarking Robot Adaptation in a Changing World](https://arxiv.org/abs/2612.49708) | 该论文提出了RoGE，一个系统级基准测试，通过将原始目标、修订目标与不同环境条件交叉组合，系统评估机器人在任务执行中面对目标与环境同时变化时的适应与决策能力。 |
| [^197] | [Two Histograms Can Match a Full Adaptive Log](https://arxiv.org/abs/2612.49703) | 该论文证明对于树上的路径查询，只需将日志按时间分割为早期和晚期两个直方图即可达到完全排序自适应日志的全部精度（最坏误差1/2），并通过隐藏在随机排序记录中的误差刻画了实现一致性的代价。 |
| [^198] | [When Membership Queries Match the Cost of Coding](https://arxiv.org/abs/2612.49698) | 该论文证明了有界星数是使成员查询学习达到前缀码编码基准（仅差可加常数）的充分必要条件，并刻画了星数受限时最优最坏情况查询深度为 ⌊t/2⌋log₂ d + O_t(1)。 |
| [^199] | [Effective climate simulations underpin AI-based ENSO prediction](https://arxiv.org/abs/2612.49687) | 该研究开发了一种观测约束框架，将预报相关知识归因到单个气候模拟，发现仅用贡献最高的三个模拟训练的神经网络即可达到使用全部21个模拟档案的ENSO预报技巧。 |
| [^200] | [Matched-Yield Comparisons of Small Language Models and Copy Scripts for Checkable Telemetry Anomaly Explanations](https://arxiv.org/abs/2612.49682) | 本文通过等产出量的事后对比系统评估了小型语言模型与简单复制脚本在生成带引用、可核查的航天器遥测异常解释上的能力，发现只有微调后的 7B 模型能在固定评分器上小幅超越普通复制脚本，并在匹配产出量条件下全面领先较弱的对照方法 K=4。 |
| [^201] | [Models Need Degrees: Teaching a Small Medical Language Model a Job's Skills Before the Job](https://arxiv.org/abs/2612.49664) | 本研究提出“先修技能课程”方法，即在用医生标注数据微调小型医学语言模型执行临床试验结果判读任务前，先训练其掌握相关技能，使宏F1从80.6提升至89.5并显著优于填空式预训练，但直接练习任务本身的微调效果更佳（91.8）。 |
| [^202] | [A Coupled-Graph Theory of Foundation-Model Post-Training: Composition, Self-Training, and Inference](https://arxiv.org/abs/2612.49660) | 本文提出一种耦合图理论，将后训练系统的参数、数据、激活干预和推理配置统一表示为图上的干预操作，从而对微调组合的顺序效应、自训练的分布演化和推理行为给出定量的数学刻画。 |
| [^203] | [On the Meaning of Uncertainty in Machine-Learning-Based Full-Waveform Inversion](https://arxiv.org/abs/2612.49659) | 该研究系统比较了MC dropout、深度集成、条件归一化流及其集成四种机器学习不确定性量化方法在二维声波全波形反演中的表现，发现它们重构精度相近，并成功将认知不确定性与观测噪声及反演非唯一性引起的偶然不确定性区分开来。 |
| [^204] | [How Much of the Teacher Survives? Student Capacity and Transfer Data in Distilling Anti-Spoofing Capability from XLS-R](https://arxiv.org/abs/2612.49651) | 该论文通过从冻结的XLS-R 1B教师模型向不同规模学生模型进行任务无关的知识蒸馏，发现学生模型容量（而非迁移语音数据量）是决定反欺骗能力蒸馏效果的主导因素，参数量从47M增至315M可将与教师的平均EER差距从4.6个百分点缩小至2.1个百分点，而二十倍的迁移数据最多仅带来1.2个百分点的变化。 |
| [^205] | [The Geometry of Tail Coverage in Multi-Step Forecasting](https://arxiv.org/abs/2612.49647) | 本文提出尾部感知几何（TAG）方法，通过学习大误差集中的方向并为其单独拟合椭球，在维持相同覆盖率目标的同时，更高效地将预测区域体积分配给多步预测中的大误差尾部。 |
| [^206] | [When Identity-Discriminative Features Hurt Vehicle Retrieval:Subspace Calibration Without Target Labels](https://arxiv.org/abs/2612.49642) | 提出IDS-Net，一种无需目标站点身份标签的车辆检索校准方法，通过离线移除近邻间变化最大的方向并放大区分远距离图像的方向，解决了孤立有效的判别特征在组合时反而破坏检索排序的问题。 |
| [^207] | [The System--Specification Alignment Problem: Forming, Assessing, and Warranting Competence in Artificial Agents](https://arxiv.org/abs/2612.49639) | 该论文提出“系统—规格对齐问题”，将人工智能体能力的形成、评估与证据保证统一为一个建构性设计问题，并给出“形成、评估、保证”三项证据要求，以及“影响设计决策的证据会并入形成过程”的迭代再设计原则。 |
| [^208] | [A Temporally Validated Machine Learning Framework for Provincial Road Traffic Fatality Prediction in Iran: Exposure-Aware Forecasting, Spatial Robustness, and Negative Binomial Inference](https://arxiv.org/abs/2612.49628) | 该研究构建了一个经过严格时间验证的可复现机器学习框架，利用伊朗31个省份八年的多维数据进行未来一年省级道路交通死亡预测，发现Lasso回归在最终留出集上表现最佳（R²=0.955），且时间持续性与区域异质性是预测能力的重要来源。 |
| [^209] | [Information-Constrained Memory Evolution for Self-Improving Language Agents](https://arxiv.org/abs/2612.49604) | ICME通过有限比特的反馈通道训练记忆编辑器，以编辑对整个记忆库的影响为评估依据，在不重训行动模型的前提下有效提升语言智能体在未见任务上的成功率。 |
| [^210] | [Optimal Consistency, Robustness, and Smoothness for Learning-Augmented Caching](https://arxiv.org/abs/2612.49603) | 本文提出了一个学习增强缓存的随机化算法，同时实现了最优的一致性与鲁棒性以及渐近最优的平滑性，并通过匹配下界证明其竞争比中超出1的误差项在通用常数因子内是最优的。 |
| [^211] | [Source-Supervised Reranking for EEG-to-Image Retrieval in Unseen Subjects](https://arxiv.org/abs/2612.49600) | 该论文提出一种仅利用源被试数据以监督方式训练的学习排序模型（Ranker），对未见被试的EEG候选图像进行重排序，从而克服跨被试泛化中的信号分布差异与枢纽性问题。 |
| [^212] | [Activation Probe-Guided Soft-Tokens for CBRNE Safety and Scientific Utility](https://arxiv.org/abs/2612.49577) | 该论文提出了一套推理时系统，利用成本与延迟远低于传统方法的协方差激活探针监控用户查询中的CBRNE风险，并通过软标记引导冻结的大模型按风险等级选择直接回答、带警告的合格协助或拒绝，从而在保障安全的同时维持科学实用性。 |
| [^213] | [Learning to Staff from Operational Proxies: Towards Win-Win On-Demand Staffing](https://arxiv.org/abs/2612.49569) | 该论文提出 ProxyStaff 监督框架，利用运营代理量从业务与排班记录中反推出最低人员配置需求作为标签，训练模型在规划阶段预测逐小时人员需求，从而减少冗余工时并兼顾业务需求与员工负荷，实现企业与员工的双赢。 |
| [^214] | [Operator Thermomechanical Dissipation: A Continuous-Time Thermodynamically Closed Constitutive Neural Operator with Tetrahedral Directional Memory](https://arxiv.org/abs/2612.49561) | 该论文提出以“算子热力学耗散（OTD）”为核心结构的连续时间循环本构神经算子（RNO），通过四面体微平面方向记忆、以自由能精确梯度求应力、以及非负增益演化在计算图内内生地保证非负耗散，摆脱了惩罚项与固定步长的限制，仅6082个参数即可在任意时间网格上查询、细化与重启。 |
| [^215] | [Chance or Volume: What Redrawing a Random Committee Buys in Intrusion Detection](https://arxiv.org/abs/2612.49534) | 该研究发现，入侵检测移动目标防御中重抽随机委员会相比固定秘密委员会只会提高攻击者至少一次逃逸检测的概率，而未被检出流量的期望占比几乎不变，因此仅对需要大量流量尝试的攻击行动有效。 |
| [^216] | [Verified and Learned State Writing for Few-Step Flow-Map Language Models](https://arxiv.org/abs/2612.49495) | 本文提出“状态写入”方法，通过把已选定的token反馈回连续状态并将其余位置重置为噪声，使流映射模型的每次调用以前文选定token为条件，从而突破按位置分解的端点限制，同时改进投机解码验证（验证树分支可以各不相同）与奖励训练（策略不再局限于位置乘积）两类应用。 |
| [^217] | [Physics Shaped by Loss: Learning and Using Physical Representations under Flow Matching and Noise Prediction](https://arxiv.org/abs/2612.49493) | 流匹配相比噪声预测扩散能学习到更忠实的物理场景表征，因而在视频生成中产生更准确的轨迹与运动估计，这一优势源于预测目标的选择及其与损失加权的交互作用。 |
| [^218] | [Identifying Optimal Decisions from Local Information in Reinforcement Learning](https://arxiv.org/abs/2612.49488) | 本文形式化了强化学习中的决策可观测性，证明局部奖励导数可分解为访问分布、奖励无关影响与任务相关对比项，并提出一种居中奖励探针方法将最坏情况决策识别的所需阶数从 H 降至二阶，从而实现稳定的决策重建。 |
| [^219] | [Regret-Minimax Clipping under Unknown Gradient Noise](https://arxiv.org/abs/2612.49485) | 该论文建立了噪声尺度未知下一阶优化器有界坐标步长的遗憾极小极大理论，刻画了裁剪与无尺度成对响应的最优性、极小极大规则的不唯一性及不对称性障碍，并将其扩展到谱约束下推导出行预条件的极小极大规则。 |
| [^220] | [DistribINR: Multi-scale Distribution Modeling Through Implicit Neural Representation](https://arxiv.org/abs/2612.49473) | 提出DistribINR框架，使隐式神经表示能够直接查询任意空间区域的数值分布，在提供区域统计摘要的同时高效引导数据查询与特征搜索，显著降低计算开销。 |
| [^221] | [ScoutNVS: Learning Where to Look for Long-Context Real-Time View Synthesis](https://arxiv.org/abs/2612.49472) | ScoutNVS通过低分辨率“侦察”模块的注意力模式，从存储帧中选出少量关键区域供高分辨率模型渲染目标视图，从而实现了可处理长上下文的近实时流式新视图合成。 |
| [^222] | [Token-Depth Aggregation: Reading Task Information from the Intermediate Layers of Frozen Language Models](https://arxiv.org/abs/2612.49469) | 提出标记-深度聚合方法，让每个标记聚合其在所有层的表示，从而从冻结语言模型的中间层读取任务信息，在组合与聚合任务上显著优于仅使用最后一层表示的方法。 |
| [^223] | [Failed Jailbreaks Can Still Break Your LLM](https://arxiv.org/abs/2612.49454) | 本文首次系统研究发现，即使越狱攻击未能成功诱导模型产生有害输出，仍会对大语言模型的后续行为产生负面副作用，显著降低其在随后合法交互中的性能表现。 |
| [^224] | [Supervised Machine Learning Enables Portable, Reference-Free Imputation of Common Structural Variants](https://arxiv.org/abs/2612.49451) | 该研究提出SNP2SV方法，将结构变异填补转化为监督学习问题，使用卷积神经网络和LightGBM从周围短变异中填补常见结构变异，训练完成后无需参考面板即可使用，且准确性超越了Beagle和Minimac4等传统隐马尔可夫模型填补工具。 |
| [^225] | [Wasserstein guarantees for DDIM with randomized score estimators](https://arxiv.org/abs/2612.49447) | 本文为采用随机化分数估计器的DDIM采样器建立了二阶Wasserstein距离保证，证明在固定维度下初始化、提前停止与离散化的联合误差对指数Euler为 $K^{-1}$ 阶、对指数Heun为 $K^{-2}$ 阶，且该理论适用于奇异和多峰的目标分布。 |
| [^226] | [Stochastic Model Predictive Control with Bilinear Gaussian Process-Koopman Models](https://arxiv.org/abs/2612.49444) | 本文将GP-Koopman模型扩展至控制仿射系统的双线性实现，提出了机会约束可解析收紧的凸优化随机模型预测控制方法，并在一定条件下证明了递归可行性。 |
| [^227] | [GridPC: Scalable Predictive Coding via Multigrid Credit Assignment](https://arxiv.org/abs/2612.49440) | 提出GridPC多重网格框架，将网络块表示为深度方向网格上的节点并通过粗网格到细网格逐级传递信用，使单次预测编码更新能跨越多个块并快速到达输入附近的层，实现了预测编码在深层网络训练中的可扩展性。 |
| [^228] | [Beyond Training Depth in Small Looped Transformers: When Gating Helps and When Solutions Drift](https://arxiv.org/abs/2612.49438) | 该研究以数独、迷宫和3-SAT为基准，揭示小型权重绑定循环Transformer“中途求解后又被覆盖”的权衡，发现带分组线性门控的架构在第64轮准确率上整体显著领先，但按验证准确率选型后其优势主要收窄至3-SAT任务。 |
| [^229] | [Functional ANOVA Regression with a Frozen Tabular Foundation Model](https://arxiv.org/abs/2612.49434) | 本文提出利用冻结的表格基础模型 Kumo Small 构建功能性方差分析回归模型，使预测结果可直接从曲线和曲面中读取，并能提供精确的 Shapley 值及各预测变量的方差贡献解释。 |
| [^230] | [Weisfeiler-Leman for embedded graphs: Topological message passing on surfaces](https://arxiv.org/abs/2612.49433) | 该论文提出三种利用节点邻居循环顺序来编码曲面嵌入拓扑结构的Weisfeiler-Leman消息传递算法，建立了完整的表达能力层级并证明了最优WL维度界限，在手性敏感分子任务上以极小的训练成本达到或超越现有最佳模型。 |
| [^231] | [Generalization Across Reference Sequences in Transformer-Based Quadrotor Motor Control](https://arxiv.org/abs/2612.49425) | 本文通过模仿学习让轻量级Transformer直接生成四旋翼各电机推力指令，在未见轨迹上实现厘米级跟踪精度并产生更平滑的电机指令，同时展现出优异的跨参考序列泛化能力，为统一的导航与飞行控制架构迈出第一步。 |
| [^232] | [The Inspection Test: Can a Hidden Breach of an AI Training Limit Be Caught? A Pre-registered Pilot](https://arxiv.org/abs/2612.49418) | 本研究通过一项预注册的对抗性检查试点实验证明，在开发者精心隐藏违规训练的情况下，仅凭行为测试就能在5%的误报率下检测出AI训练限制的违规行为。 |
| [^233] | [Asymptotic (in)consistency of the method of mixtures and Bayesian plug-in betting](https://arxiv.org/abs/2612.49406) | 本文证明了在标准正则条件下，混合上鞅的渐近增长率等于e-势的本性上确界，而贝叶斯代入上鞅通常无法匹配这一增长率，仅当先验密度有界（后验众数代入）或e-势函数的某些超水平集为凸（后验均值代入）时才能达到。 |
| [^234] | [FullStackArena: Evaluating Browser Agents in Dynamic and Temporally Evolving Full-Stack Environments](https://arxiv.org/abs/2612.49404) | 该论文提出FullStackArena，一个基于六个完全可运行、动态且随时间演化的全栈网站的新基准测试，用于评估浏览器智能体应对现代网络非确定性和部分可观测挑战的能力。 |
| [^235] | [Where Semantic Cache Verifiers Break: Minimal Pairs, Uncertainty, and Calibration Drift](https://arxiv.org/abs/2612.49380) | 该论文通过最小对、不确定性机制和校准漂移的系统压力测试，揭示语义缓存验证器对对抗性编辑依然脆弱——现成验证器接受84%的对抗样本，而词级差异、LLM裁判延迟和共形门控等补救措施均不如成本调优阈值加定期重新校准的简单方案。 |
| [^236] | [Neural Measure Spaces for Bayesian Inverse Problems in Infinite Dimensions](https://arxiv.org/abs/2612.49379) | 本文提出了由神经算子生成的神经测度空间，用于逼近无穷维贝叶斯反问题中的后验概率测度，证明了其表达能力并给出了 Wasserstein 距离下的误差控制。 |
| [^237] | [A Fast Algorithm for the Most Influential Subset Selection Problem](https://arxiv.org/abs/2612.49371) | 该论文提出了贪心影响函数筛选（GIFS）算法，通过在每次迭代中仅对影响函数得分最高的少数样本重新训练模型，结合了影响函数方法的快速性与贪心方法的准确性，在保持与1-GREEDY相当精度的同时大幅提升了最具影响力子集选择问题的求解速度。 |
| [^238] | [GNNs: Interpolation at depth](https://arxiv.org/abs/2612.49365) | 本研究将插值能力作为深度图神经网络可训练性的衡量指标，系统评估发现批归一化结合恒等路径（残差或镜像跳跃连接）能使深达64层的GNN实现一致的插值，而改变传播方式或图结构的策略则无法在深层实现插值。 |
| [^239] | [When RLVR Sharpens and SFT Expands: Reliability, Coverage, and Boundaries in Small Math Models](https://arxiv.org/abs/2612.49359) | 该研究通过“可靠性”与“覆盖度”两项指标在统一简单提示下评测发现：RLVR主要“锐化”小型数学模型，即只提升其在基座模型已能偶尔解决的问题上的单次正确率而几乎不扩大解决新问题的覆盖度，而SFT则负责扩展覆盖度，同时揭示训练所用聊天提示会使RL增益被夸大25-28个百分点。 |
| [^240] | [Generalized Edit Flows Beyond Single-Token Edits](https://arxiv.org/abs/2612.49356) | 提出了广义编辑流框架，支持对任意结构化对象和操作进行离散生成建模，能够在单次编辑中联合写入多个相互依赖的 Token 并在整个生成过程中保持结构约束，同时将掩码扩散和编辑流作为特例涵盖其中。 |
| [^241] | [Spiking Encoder-Only Active Inference: Dynamic Control through Neuromorphic Joint-Embedding Learning](https://arxiv.org/abs/2612.49355) | 本文提出了脉冲主动推理框架，首次实现了无需模型迁移或蒸馏、纯以脉冲序列进行学习与推理的主动推理神经回路，通过代理梯度下降从零训练并同时平衡基于信息增益的认知觅食探索与先验偏好目标。 |
| [^242] | [Derail, Then Repair: How a Chat Template Inflates Reported RL Gains in Math Language Models](https://arxiv.org/abs/2612.49352) | 论文发现聊天模板本身就会使Qwen基座数学模型“脱轨”导致准确率大幅下降，而RL训练只是修复了这一损害却被误计为强化学习收益，并提出将报告收益三分解的方法来揭示这种虚高的评估结果。 |
| [^243] | [Does a Benchmark Auditor Beat Flagging Everything? Pricing Defects in Evaluation Environments by Expected Loss](https://arxiv.org/abs/2612.49351) | 本文提出 Assay 测试组合，以统一的期望损失尺度为基准审计器的漏检与误报定价，发现其在自建环境上收益巨大，但在预注册的第三方保留集评估中并未胜过“全部标记”这一朴素策略。 |
| [^244] | [PAVE: Paired Asymmetric Views for Efficient and Unified Medical Image Representation Learning](https://arxiv.org/abs/2612.49350) | PAVE用掩码全局视图与全上下文视图的成对非对称配对取代了DINOv3的多裁剪策略，在MRI、CT、超声和胸部X光等基准上性能超越原方法的同时，将768×768高分辨率训练的GPU显存降低60%、训练时间减少22%。 |
| [^245] | [Revisiting Universal Online Convex Optimization](https://arxiv.org/abs/2612.49342) | 该论文提出了一种仅使用单一基础学习器的通用在线凸优化算法，通过引入提升域实现决策与学习率的联合优化，摆脱了对多专家集成框架的依赖，同时达到了一般凸、指数凹和强凸函数的最优遗憾界。 |
| [^246] | [Spatial-as-Refinement: Gated Graph Operators over Strong Temporal Predictors for Scalable Spatio-Temporal Forecasting](https://arxiv.org/abs/2612.49340) | 该论文提出GraFT框架，将图算子从传统的基础载体重新定位为零初始化门控的残差精炼模块，避免了噪声邻接矩阵在图神经网络时空预测中导致的乘法噪声累积问题。 |
| [^247] | [Assayer: Aggressive Compilation, Conservative Release for Tool-Using LLM Agents on Edge Devices](https://arxiv.org/abs/2612.49335) | Assayer是一个跨六层的智能体编译器，它通过统计发布门控（包括任务成功率非劣性检验、禁止写入零容忍防护等）确保边缘设备上LLM智能体部署的行为安全性，使3B活跃参数的混合专家模型任务成功率从81.0%提升到99.7%。 |
| [^248] | [Every App Is a Gym? Reward Design for Real-World LLM Applications](https://arxiv.org/abs/2612.49334) | 该论文提出将已部署的LLM应用转化为沙盒训练环境并据此设计奖励，通过约一小时的LoRA训练使小模型在建筑设备表填写任务上超越Claude Sonnet 5.5，且推理成本仅为其1/18。 |
| [^249] | [Continuous Oversight, Selective Deliberation: Event-Triggered Metareasoning for Judgment Revision](https://arxiv.org/abs/2612.49322) | 该论文提出轻量级元推理框架 MONITOR，通过预测评审带来的正确性预期增益（同时权衡纠错与误改风险），在固定评审预算下只挑选最值得复核的 LLM 判断进行升级评审，从而以更低计算成本获得更高的判断准确率。 |
| [^250] | [Scaling Predictive Coding to Large Language Models](https://arxiv.org/abs/2612.49276) | 该论文提出预测误差加权、重球动量和存储层响应三项技术，使预测编码算法能够在深层网络中以线性增长的步数收敛，从而首次将其从两层玩具模型扩展到Transformer乃至大语言模型规模。 |
| [^251] | [Best-arm identification from pooled counts with imperfect matching](https://arxiv.org/abs/2612.49275) | 该论文证明，在结果无处理标签且基线可能不匹配的条件下，对配额不平衡大小进行私有随机化能严格降低最坏情况识别误差——例如四对规模32,768的队列即可达到3%的误差保证，而任何公开规定的不平衡方案至少需要五对。 |
| [^252] | [Markov Perfect Industry Dynamics with Deep Learning](https://arxiv.org/abs/2612.49269) | 本文提出一种深度学习方法，能在几分钟内准确求解拥有数百家异质性企业的行业中的马尔可夫完美均衡，突破了动态寡头垄断模型的计算瓶颈。 |
| [^253] | [Reliability-Aware Neuro-Fuzzy Learning for Multimodal Physiological Signals Under Sensor Failure](https://arxiv.org/abs/2612.49263) | 该论文提出一种可靠性感知的条件门控神经模糊模型，将生理描述符的自适应高斯隶属度表示与小波尺度图卷积特征融合，用于传感器故障下的多模态生理信号情感预测，并通过边际界限分析证明门控仅能在约16%的案例中改变等权融合决策，且性能提升微乎其微。 |
| [^254] | [Akili: Recognition of Prior Exposure Under Bounded Language Model Memory](https://arxiv.org/abs/2612.49257) | 该论文提出了 Akili 框架，将语言模型的“先验接触”（某信息是否出现在上下文中）与“精确召回”（能否复现其对应值）形式化地区分开，并通过线性探针实验证明：即使在精确召回失败且注意力受限的情况下，模型仍能在行为层面识别信息是否曾被提供过。 |
| [^255] | [Explainable Machine Learning for Non-Technical Loss Detection in Power Systems](https://arxiv.org/abs/2612.49254) | 该研究在真实配电数据上结合基于Transformer的模型与Shapley值、置换重要性等可解释性技术，实现可解释的非技术性损失（窃电）检测，为电力公司提供可操作的洞察。 |
| [^256] | [Frozen Reflexes and Episodic Subgoals: Zero-Shot Hierarchical Control with a Compact JEPA](https://arxiv.org/abs/2612.49238) | OS-JEPA通过将无奖励世界模型、冻结的可读自我中心反射规则与情景图子目标规划相解耦，仅在空房间中训练即实现了零样本分层控制，在八个非FourRooms任务上取得100%的测试成功率。 |
| [^257] | [SLMCoach: Context-Adaptive LM-Head Caching with Cross-Turn Reuse for Efficient Small Language Model Inference](https://arxiv.org/abs/2612.49216) | SLMCoach通过利用多轮对话间的上下文连续性，自适应地缓存并跨轮次复用LM-head行，显著降低小语言模型推理中的内存占用与数据移动开销。 |
| [^258] | [The Value of Feedback in Measuring Model Regressions](https://arxiv.org/abs/2612.49212) | 该论文证明了一轮反馈即可达到估计模型回退的极小极大最优 1/ρ 调用复杂度，而预先规划所有调用需额外付出 1+log min{N, 1/ρ} 的对数代价因子，且提出的两批估计器在实践中相比平衡采样降低了 17.2% 的 RMSE。 |
| [^259] | [Sufficient Conditions for the Identifiability of Exponential-Family Recognition-Parametrised Models](https://arxiv.org/abs/2612.49199) | 本文针对指数族识别参数化模型，建立了潜变量能够从多个观测中被可靠辨识的广泛充分条件，为复杂非线性模型中的统计可辨识性提供了理论保证。 |
| [^260] | [A Tale of Two Centers: Understanding and Improving Reward Fine-Tuning of Flow Models](https://arxiv.org/abs/2612.49175) | 该论文受分数中心化启发，形式化了奖励微调应满足的偏移不变性与逐点奖励上升两个关键性质，以理解并改进流模型在CFG、离策略rollout和少步生成等实际场景下的奖励微调稳定性。 |
| [^261] | [Beyond the Kernel: An Empirical Study of Sliding-Window Attention Defects in LLM Inference Engines](https://arxiv.org/abs/2612.49167) | 该论文首次对七个主流大模型推理引擎中滑动窗口注意力相关缺陷进行了大规模实证研究，识别出636个经验证的缺陷，发现其中仅9%位于注意力内核，大多数集中在键值缓存管理和后端胶水代码中，且约39%为产生看似合理但错误输出的静默缺陷。 |
| [^262] | [Loocas: a skillful small looped neural network for global weather forecasting](https://arxiv.org/abs/2612.49145) | Loocas通过在每步预报中让大气状态四次循环通过同一小组Transformer与卷积模块，仅用990万参数就实现了高精度全球天气预报，证明了权重复用可以替代堆叠层数来获得模型深度。 |
| [^263] | [Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models](https://arxiv.org/abs/2612.49111) | 该研究揭示了循环语言模型中因权重共享引发的跨循环知识迁移会导致机器遗忘在不同循环间不均衡（被遗忘的事实可通过改变循环次数被重新唤起），并提出了通过对选定循环的NPO损失取平均的LoopNPO方法，以在所有循环上实现一致的遗忘效果。 |
| [^264] | [Automated Pre-Inspection of Building Energy Efficiency from Street-View Imagery](https://arxiv.org/abs/2612.48949) | 本文提出HOVE多模态框架，通过融合街景图像的监督视觉特征与视觉语言模型提取的语义属性，并利用可观测性感知门控机制按立面可见性加权各属性，实现从建筑外观自动预测与EPC一致的能效等级，在3,912栋英国建筑数据集上比纯视觉基线提升最多3.1个百分点。 |
| [^265] | [Information-based feature unlearning: A quantum-inspired perspective on trustworthy AI](https://arxiv.org/abs/2612.48861) | 该论文提出一种基于张量网络的量子启发特征遗忘框架，能够在信用评分等高风险可信AI场景中，识别并选择性抑制训练模型中敏感属性及其代理信息，同时保留任务相关的预测能力。 |
| [^266] | [Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use](https://arxiv.org/abs/2612.48633) | Youtu-VL-GUI是一个开源的紧凑型纯GUI计算机使用智能体，仅通过截图、鼠标和键盘控制macOS、Windows和Ubuntu三大操作系统，探索了开放模型在完全不依赖shell和应用API的情况下仅凭屏幕操作所能达到的性能上限。 |
| [^267] | [Universal law of double descent from a single eigenvalue](https://arxiv.org/abs/2612.47897) | 该论文证明了凸学习中的双下降现象由单一特征值“复制子”统一支配，其倒数放大模型误差，复制子为零对应误差峰值与堵塞相变，从而给出了双下降的普适定律。 |
| [^268] | [Unlocking Precomputation for Temporal Link Prediction](https://arxiv.org/abs/2612.47049) | LightTGL 通过在训练前一次性预计算查询与历史交互的比较特征（节点活动、节点对历史、间接链接和属性匹配），并用提升树预测器加轻量神经分支的组合进行评分，在 14 个图上的时序链路预测中达到 89.68% 的平均归纳 AP，在每个图上均超越最佳基线 2.79 个百分点。 |
| [^269] | [Blinding Production Activation Monitors with Attacker-Chosen Span Boundaries](https://arxiv.org/abs/2612.43448) | 论文指出激活探针中被普遍忽视的池化函数（即 token 片段边界的选取）才是攻击者真正可控的环节，攻击者可通过操纵边界恢复机制致盲生产环境中的安全监测器。 |
| [^270] | [Relative Weight Allocation: A New Paradigm for Expressivity Analysis](https://arxiv.org/abs/2612.43413) | 该论文提出“相对权重分配”这一新的表达性分析范式，通过成对权重比较所诱导的决策区域几何来度量神经网络架构的表达能力，并引入“对数比率区域计数”这一新几何工具，将权重比较精确转换为分数差阈值以实现区域计数。 |
| [^271] | [Teaching Coding Agents Engineering Judgment](https://arxiv.org/abs/2612.42393) | 该论文通过在由真实工程失败案例和专家评分细则构成的数据集上对 GLM-5.3 进行强化学习后训练，成功将编码智能体的工程判断力转化为可训练的能力，使 sudo L7 基准上的 pass@1 从 14.4% 提升至 30.3%。 |
| [^272] | [Cross-Task Reuse Can Preserve a Rule While a Transformer Takes a Shortcut](https://arxiv.org/abs/2612.42114) | 研究发现，当出现捷径时，与复用同一中间判断的任务相比，让小型 Transformer 同时训练一个检查无关属性的任务反而更能保护原有规则不被捷径取代，且这种保护效应部分源于优化器设置（如梯度裁剪）。 |
| [^273] | [Measuring the calibration of non-binary ratings](https://arxiv.org/abs/2612.41565) | 本文的核心贡献是证明原本为二元评分置信度校准评估开发的累积统计方法，可以扩展应用于评估非二元评分（如李克特量表和连续评分区间）的置信度校准。 |
| [^274] | [Deslopper](https://arxiv.org/abs/2612.41139) | 本文论证AI“垃圾文本”并非文本的内在属性，而是取决于文本与其预期使用场景惯例之间的错配，因此现有黑盒商业检测工具不可靠，并提出名为Deslopper的去slop方法。 |
| [^275] | [Digital Tycho: Benchmarking scientific discovery by AI through active telescope observations](https://arxiv.org/abs/2612.40894) | 该论文提出“数字第谷”基准，要求AI智能体自主选择望远镜观测的时间、地点、指向和放大倍率来观测修改版太阳系，并推断轴倾角、相对质量和引力定律，以评测AI的主动式科学发现能力；结果表明19种智能体配置得分差异悬殊（17.84至87.45），且仅有少数智能体能够识别出力的函数形式。 |
| [^276] | [The Xu-TGR Criteria for Artificial General Intelligence: From the Concept of Generality to a Minimal Benchmark Design for Quasi-AGI](https://arxiv.org/abs/2612.40545) | 该论文提出判定通用人工智能（AGI）的三项准则——场景通用性、人群通用性和规范通用性，并在此基础上为“准AGI”阶段设计了一个最小基准方案。 |
| [^277] | [MV-JEPA: A World Model for Planning across Observation Conditions](https://arxiv.org/abs/2612.39254) | 提出多视角联合嵌入预测架构 MV-JEPA，通过跨视角预测实现对相机位姿和背景等观测条件的不变性，在规划时仅需单个当前视角和一张目标图像即可完成跨观测条件的目标条件规划。 |
| [^278] | [GP-JEPA: Learning Distributional World Models under Partial Observability with Gaussian Processes](https://arxiv.org/abs/2612.36031) | GP-JEPA提出了一种基于高斯过程的无动作联合嵌入预测架构，通过KL散度匹配预测的未来分布，在部分可观测条件下学习分布式世界模型，并在儿科病房与手术监测数据上显著降低了隐变量预测误差和观测心率MSE。 |
| [^279] | [Compositional Diffusion with Maximal-Noise Transitions for Long-Horizon Planning](https://arxiv.org/abs/2612.34797) | 提出免训练方法MaxCD，通过在重叠区域用去噪估计与新鲜高斯噪声重构下一状态（并对低频分量施加最大噪声转移），消除多峰局部计划的模态平均问题，从而生成可行且保留细节的长时程组合轨迹。 |
| [^280] | [Folds Under Covariate Shift: Sharp Rates for Importance-Weighted Cross-Validation](https://arxiv.org/abs/2612.32757) | 本文在随机标签模型下给出了协变量偏移中重要性加权交叉验证误差的精确上界 L/n + L/√((L+n)(L+n/k))，当 L=1 时为 O(√k/n)，与已知 Ω(√k/n) 下界相匹配，从而精确刻画了折数对验证误差波动的影响。 |
| [^281] | [Trusting What Agents Do, Not What They Score: Behavior-based Audit in Offline RL](https://arxiv.org/abs/2612.32753) | 本文首次系统研究了针对离线强化学习数据集审计的对抗性攻击，揭示了基于奖励得分的审计方法可被轻易规避，并提出了一种通过比较轨迹级行为嵌入而非奖励得分的新型基于行为的审计方法来有效抵御此类攻击。 |
| [^282] | [Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers](https://arxiv.org/abs/2612.32598) | 该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。 |
| [^283] | [FennecLens: Open Estimation of Age, Sex, Height and Weight from CT](https://arxiv.org/abs/2612.31303) | 该论文提出FennecLens——首个仅用开放许可CT数据训练的年龄、性别、身高和体重估计器，通过结合自动分割的解剖测量与ImageNet预训练的2D网络读取扫描投影，在从未见过的1,991例PET/CT扫描上取得了年龄误差5.2年、身高误差4.4厘米、体重误差5.0公斤、性别准确率99.2%的优异性能。 |
| [^284] | [Image2MUA: Generative Modeling of Trial-Level Macaque MUA with Area Structured Visual Expert Routing](https://arxiv.org/abs/2612.30364) | 提出条件校正流模型 Image2MUA，通过群体自注意力与脑区结构化的视觉专家路由，从图像生成猕猴 V1、V4 和 IT 皮层的试次级别多单元活动，在预测精度、边际分布保真度和协方差结构上超越确定性和扩散模型基线。 |
| [^285] | [REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling](https://arxiv.org/abs/2612.27713) | REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。 |
| [^286] | [Generative Aircraft Trajectory Prediction with Flow Matching Conditioned on Air Traffic Control Transcription](https://arxiv.org/abs/2612.19422) | 该论文提出了一种结合语义信念模型与流匹配条件轨迹预测器的概率生成方法，能够从ADS-B历史数据和不完美的ATC语音转录文本中预测飞机未来60秒的轨迹，有效处理了语音识别错误带来的不确定性和飞机响应的可变性。 |
| [^287] | [Evolution of Residual Populations in nGPT](https://arxiv.org/abs/2612.14983) | 本文提出将nGPT中每个token的残差表示从单一状态扩展为超球面上的状态种群，并借用进化策略的视角将前向传播视为残差种群的逐代演化过程，在高达7B参数的混合MoE模型中进行了研究。 |
| [^288] | [TS-ICL v2: A Continuous Time Series Foundation Model for Forecasting, Imputation and Classification](https://arxiv.org/abs/2612.13610) | TS-ICL v2是一个3900万参数的时间序列基础模型，通过将预测与缺失值填补统一为时间戳对齐的回归任务并学习通用分类表征，在多个基准上实现了强大的零样本预测性能。 |
| [^289] | [When Momentum Becomes Stale: Avoidable Forgetting in Muon at Language Model Data Switches](https://arxiv.org/abs/2612.10927) | 本文揭示Muon优化器中有限Newton-Schulz正交化会使响应对强过时动量方向饱和，导致语言模型预训练数据切换后过时动量长期扭曲更新，造成比AdamW更严重且本可避免的遗忘。 |
| [^290] | [Beyond One-Sided Likelihoods: Multimodal Conditional Typicality Flows for Causal One-Class Audio-Visual Forensics](https://arxiv.org/abs/2612.09929) | 该论文提出多模态条件典型性流，仅利用真实数据，通过时间新息流与跨模态舒尔残差流的组合，实现严格因果且虚警可控的单类音视频取证，克服了传统单侧密度检测方法在不同引导强度下失效的问题。 |
| [^291] | [The Data Processing Inequality for Divergences and its Gap](https://arxiv.org/abs/2612.07726) | 本文利用凸透视变换的齐次性和 f-散度的分割性质给出了数据处理不等式的新证明，将不等式间隙表示为一维 Bregman 散度的积分，推广到不可微情形，并从最小 Bregman 损失角度解释了该间隙。 |
| [^292] | [GaNsZO: Gauss-Newton Step-sized Zeroth-Order Optimization for Memory-Efficient LLM Fine-Tuning](https://arxiv.org/abs/2612.07143) | 提出GaNsZO算法，通过沿下降方向估计二阶导数并作为步长缩放因子，实现内存与计算高效的零阶优化，在降低内存开销的同时提升大语言模型微调的鲁棒性和收敛速度。 |
| [^293] | [Thor2: Force-Aware Humanoid Whole-Body Control from Aligned Motion-Force Priors](https://arxiv.org/abs/2612.05666) | 提出了力感知人形全身控制框架Thor2，通过便携式系统采集时空对齐的运动-力演示数据，结合四阶段渐进式训练与有界残差分支，使机器人能在承受外部负载的同时保持运动跟踪精度与全身平衡。 |
| [^294] | [A Time Series is Worth 24 Features: Reading Time Series Shapes with Sparse Autoencoders](https://arxiv.org/abs/2612.01593) | 该论文提出利用调色板增强训练稀疏自编码器，将时间序列图表的特征分离为内容和风格两个特征库，从而解耦信号信息与颜色风格，并证明内容库承载了模型回答时间序列问题所需的主要信息。 |
| [^295] | [Which Configuration Can Do the Job? Certified Capability Prediction for Modular Robots That Split and Merge](https://arxiv.org/abs/2611.41702) | 该论文提出“认证能力预测”方法，仅凭一次12秒的测试行驶，结合模块状态学习估计器、候选构型物理仿真和校准安全裕度，为模块化机器人分离或合并后的每种可能构型的运动能力提供带统计保证的下界，从而避免误认证无法胜任任务的构型。 |
| [^296] | [Lifted Bellman Linear Programming over Action Chunks for Steering VLA Policies](https://arxiv.org/abs/2611.39337) | 提出提升贝尔曼线性规划（LBLP），在以h步动作块为动作的宏观MDP上通过线性规划而非时序差分学习来获得评论家，无需目标网络、Q集成或训练中调用策略，从而引导冻结的VLA策略在测试时更好地选择动作块。 |
| [^297] | [Sharing Corrections across Tasks: A Study of Generalizable Action Editing for Pretrained Robot Policies](https://arxiv.org/abs/2611.38517) | 该研究证明，在大量源任务上训练的单个共享动作编辑器可泛化到从未见过的任务上，将LIBERO-130的held-out成功率从23.3%提升至50.0–57.6%，且收益随源任务广度增加而增大、受损随修正幅度减小而降低。 |
| [^298] | [OrangeTree: A Linear and Tree-based Time Series Forecasting Model Supporting Multiple Input and Output Lengths](https://arxiv.org/abs/2611.31905) | OrangeTree通过分段树编码器、逆树解码器以及范围加权与特征融合机制，提出了一种将模型参数与序列长度解耦的线性树结构架构，在统一框架内实现了多输入多输出长度的时间序列预测，并在六个基准上达到了SOTA性能。 |
| [^299] | [QASparse: Query-Adaptive Sparse Attention with Tailored Budgets and Tokens](https://arxiv.org/abs/2611.29280) | QASparse提出了一种查询自适应的稀疏注意力机制，在保留跨头共享重要性估计效率的同时，根据查询需求动态定制计算预算与令牌选择，并借助专用内核高效执行，从而加速大模型长序列预填充推理。 |
| [^300] | [SDG: State-Dependent Gating at Chunk Boundaries for Linear Attention](https://arxiv.org/abs/2611.26637) | 提出SDG方法，通过在分块边界处依据记忆状态的变化计算逐元素门控，为线性注意力模型提供状态反馈的遗忘机制，同时保持块内并行计算的高效性。 |
| [^301] | [Watch Where You Linearize: Predicting and Correcting Model-Merging Interference](https://arxiv.org/abs/2611.25000) | 该论文发现，一阶方向导数只有在接收模型处评估才能有效预测模型合并中的干扰——可将基线准确率误差减半，而在共享预训练主干处评估则几乎无法预测干扰。 |
| [^302] | [A single inference process underlies the behavior and neural circuits of working memory](https://arxiv.org/abs/2611.22054) | 该论文提出 MemGP 理论，将工作记忆统一为对特征空间连续函数的概率推断过程，从而在计算、算法和神经环路三个层面同时解释了工作记忆的多种行为与神经现象。 |
| [^303] | [Limite 1B - Violetto: Technical Report](https://arxiv.org/abs/2611.21646) | Limite 1B - Violetto 是一个仅 10 亿参数的数学推理模型，通过在精心策划的数学语料上从头训练，并结合知识蒸馏、监督微调与 RLVR 后训练，在 AIME 2026 上取得 94.01% 的成绩，性能媲美参数量数倍于它的模型。 |
| [^304] | [Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent](https://arxiv.org/abs/2611.19299) | 该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。 |
| [^305] | [Stochastic Kernel Mode Decomposition: Information, Uncertainty, and Conditional Regime Inference](https://arxiv.org/abs/2611.16874) | 本文提出随机核模态分解的有限高斯坐标实现，并推导出精确判据以刻画当测量质量变化时固定坐标模态信息在何种条件下仍足以进行状态分类与推断。 |
| [^306] | [EgoX: Egocentric Cross-Embodiment Manipulation with Embodiment Dreaming](https://arxiv.org/abs/2611.16728) | EgoX提出了一种第一人称视角的跨具身学习框架，通过为每个观测和动作模态配置专用分词器与专家模块、共享Transformer主干，并借助仅在训练阶段使用的“具身梦境”未来状态预测目标，使通用操作策略能够有效利用人类、真实机器人和仿真智能体的异构演示数据。 |
| [^307] | [Generalizing Causal Decision-Making: Markov Equivalence, Transportability and Counterfactuals](https://arxiv.org/abs/2611.14066) | 本文将结构因果老虎机推广至三种更一般的场景——通过马尔可夫等价性刻画部分已知因果结构下可能最优的最小干预集、利用部分可迁移性从源环境推导目标奖励边界并获得遗憾保证、以及构建支持反事实行动的反事实结构因果老虎机框架。 |
| [^308] | [ConvLUT: Rethinking Convolutional Architectures for Ultra-Low-Latency LUT-Based Inference](https://arxiv.org/abs/2611.11507) | ConvLUT提出了一系列可完全展开并映射到FPGA查找表的卷积神经网络架构，通过统一的LUT卷积框架、解决感受野维度瓶颈的LUT树以及通道分区LUT池化层等创新，在MLPerf Tiny基准上实现了超低延迟推理。 |
| [^309] | [RouteREPA: Routed Representation Alignment for Just Image Transformers](https://arxiv.org/abs/2611.02941) | 提出RouteREPA方法，通过轻量级路由机制化解像素空间扩散Transformer中判别性对齐与像素重建之间的表示冲突，实现高效的表示对齐加速训练。 |
| [^310] | [The Staged Pandora's Box: Reservation Indices for Cost-Aware Staged Search](https://arxiv.org/abs/2611.02722) | 该论文提出了带可收集阶段的分阶段潘多拉魔盒模型，证明了精确的覆盖看涨期权递归可为每个候选者生成保留指数，并证明当该指数超过在职者时推进指数最大的候选者是最优策略。 |
| [^311] | [Lie Routing Vision Language Models for View-Robust 3D Understanding](https://arxiv.org/abs/2611.02306) | 提出LieVLM框架，通过李群（SO(3)）路由机制利用VGGT几何令牌预测的旋转参数对投影视觉特征施加局部旋转修正并门控融合，从而缓解视角诱导的语义漂移，使多模态大语言模型在多视角RGB观测下实现视角鲁棒的三维理解。 |
| [^312] | [Cost-Aware Stopping for Freeze-Thaw Bayesian Optimization: When Does One-Step Lookahead Suffice?](https://arxiv.org/abs/2610.42085) | 该论文为冻结-解冻贝叶斯优化提出了一种成本感知的EI停止规则，证明其期望效用不低于立即停止，并构建两步前瞻价值下界证书来识别过早停止；实验表明在高成本场景下单步前瞻通常已足够，而低成本场景下修正方法更有价值。 |
| [^313] | [Learning Without Clocks: Tie Invariance and the State Cost of Event Order](https://arxiv.org/abs/2610.37823) | 该论文证明了在连续时间戳下任何固定宽度线性漂移加性层都无法在有限查询下同时满足并列不变性与事件顺序检测，并提出无时钟事件（CFE）单元，以每位点最少三个实数状态坐标达到理论最优。 |
| [^314] | [Attention as Lattice Gauge Theory: Relations Interact Only Through Wilson Loops](https://arxiv.org/abs/2610.37656) | 论文证明，在允许每个实体独立旋转自身坐标系的规范对称性下，基于威尔逊圈（闭合环路和乐）的边注意力机制不是众多候选设计之一，而是对称性唯一允许的形式——关系之间只能通过共享的闭合环路发生相互作用。 |
| [^315] | [Claims of emergence in AI should be grounded in information decomposition](https://arxiv.org/abs/2610.28479) | 本文主张以信息分解作为统一的形式化框架，将AI系统中关于涌现与协同的非正式论断转化为精确、可比较且可证伪的评估。 |
| [^316] | [MLFont: Machine Learning-Driven Font Subsetting and Range-Compact Unicode-Range Slicing for Low-Latency Web Typography](https://arxiv.org/abs/2610.24937) | MLFont提出一种机器学习驱动的三阶段字体切片框架（Zipf高频层、主题共现层与模因遗传算法优化），显著降低CJK等大型字体在网页加载中的延迟、冗余字形下载与CSS碎片化。 |
| [^317] | [On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction](https://arxiv.org/abs/2610.22543) | The paper proposes SPOT, which achieves lossless accelerated decoding for diffusion language models by learning to predict the commit order of positions: a 0.62M-parameter small model reads the target model's output distributions to propose a candidate token tree, and the target model verifies all candidates in a single pass. |
| [^318] | [Rethinking Routing Exploration in Modern Mixture-of-Experts](https://arxiv.org/abs/2610.22353) | 本文揭示了现代MoE架构中共享专家削弱路由探索性与细粒度专家分割需要更大探索空间之间的冲突，并提出MirrorMoE通过token自适应抑制来缩小探索空间以解决该困境。 |
| [^319] | [Differentiable Systematic Resampling for Variational Sequential Monte Carlo](https://arxiv.org/abs/2610.12094) | 提出可微系统重采样（DSR），一种温度控制的系统重采样松弛方法，在保持其结构特性并具有可证明的指数收敛偏差的同时，实现了完全梯度流动，且计算开销远低于基于最优传输的方法。 |
| [^320] | [Have I Seen Enough? Frozen Video-Language Models Encode Evidence Readiness](https://arxiv.org/abs/2610.08560) | 该论文发现冻结的视频-语言模型内部已线性编码了一种由问题条件化、可跨基准泛化且与答案对错无关的“证据就绪度”信号，因此无需额外训练触发器即可判断流式视频问答中证据是否已充分到来。 |
| [^321] | [How Bregman Divergences Shape Shampoo](https://arxiv.org/abs/2610.08534) | 本文提出统一的 Bregman 散度框架，揭示了 Shampoo 优化器中散度选择（如 Frobenius 与 KL 散度）如何影响 Kronecker 预条件近似，并发现某些散度能更好地补偿有限样本对经验二阶矩的低估，从而解释了不同 Shampoo 变体行为差异的根源。 |
| [^322] | [A self-learning scientific agent for X-ray diffraction](https://arxiv.org/abs/2610.07862) | 本文提出“干将”——一个面向粉末X射线衍射的自学习科学智能体，它通过诊断失败并自主修订和验证技能指令与代码，将分析经验转化为可复用的可执行技能，且无需重新训练语言模型，在多个精修平台上超越了专家设计的技能。 |
| [^323] | [Physics is the Best Teacher: Consistency Learning for Time-Invariant Operators of Chaotic Dynamics](https://arxiv.org/abs/2610.04108) | 提出通过推导时不变演化算子必须满足的物理一致性方程，将物理知识嵌入一致性学习，实现对混沌系统长期行为的单次跳跃式高效预测，在精度与时间外推能力上优于逐步推进的传统方法。 |
| [^324] | [MuLoRA: Spectrally Balanced Low-Rank Adaptation for Continual Learning](https://arxiv.org/abs/2610.02283) | 该论文发现持续学习中LoRA存在“频谱可塑性坍缩”问题——更新能量集中于少数奇异模态导致低秩空间利用不足，并提出MuLoRA通过历史白化与动量近似极正交化联合控制容量分配与利用，实现频谱平衡的持续学习适配。 |
| [^325] | [MARCO: Multi-Round Agentic Reinforcement for Conditional Molecular Optimization](https://arxiv.org/abs/2609.36683) | MARCO提出了一个基于评估器的多轮强化学习框架，通过“提议—反馈—修订”轨迹和聚合回合奖励的组相对策略优化，训练分子编辑器在多目标分子优化中同时兼顾有效性、性质改进与相似性控制。 |
| [^326] | [Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness](https://arxiv.org/abs/2609.30820) | 该论文揭示了循环Transformer低比特训练后量化的两种失效模式——“反馈暴露”（无恒等路径的量化层误差在递归中被反复放大回馈，且该现象同样存在于Mamba等非Transformer架构）和“校准盲区”（单步GPTQ仅依赖第0步激活校准，忽视后续递归步的输入方向）。 |
| [^327] | [Distill What You Trust: Reliability-Aware Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2609.23697) | 提出TrustMOPD方法，以专家模型RL训练前后相对于共享参考模型的位移作为token级可靠性代理，实现无标签的多教师加权蒸馏监督分配，将学生模型性能恢复率从54.4%大幅提升至91.5%。 |
| [^328] | [Assessment of Machine Learning-Based Critical Heat Flux Models in the CTF Subchannel Code for Square Rod Bundle Prediction](https://arxiv.org/abs/2609.21995) | 本研究利用EPRI棒束数据库评估了部署在CTF子通道代码中的机器学习临界热流密度模型，发现基于圆管数据训练的ML模型能够良好迁移到方形棒束几何结构中并优于传统方法。 |
| [^329] | [GrowMTP: Can RL Grow Its Own Draft Head?](https://arxiv.org/abs/2609.16648) | 提出GrowMTP，利用RL训练自身的采样分布与验证监督信号，在RL循环内从零在线训练推测解码草稿头，免去额外的预训练或预热成本，且草稿头更新与策略主干完全解耦。 |
| [^330] | [Self-Indexing Attention for Compression-Compatible Sparse Long-Context LLM Inference](https://arxiv.org/abs/2609.13205) | 提出了一种免训练的自索引注意力框架，利用共享的1比特符号索引在预填充和解码阶段统一实现高效token检索，同时兼容外部KV缓存压缩，在5%注意力密度下达到接近密集注意力的准确率，并获得高达6.1倍预填充和10.3倍解码的算子加速。 |
| [^331] | [Dual-Cache Latent Space Communication between Heterogeneous Language Models](https://arxiv.org/abs/2608.20617) | 我们提出了XKV，一种新颖的潜在空间通信方法，通过双缓存机制和跨层记忆检索，消除了异构语言模型间通信的上下文共享、层匹配和单层摘要等限制，实现了更高效的智能体间信息传递。 |
| [^332] | [Certified but Private: Scalable Zero-Knowledge Proofs for Neural Network Guarantees](https://arxiv.org/abs/2608.17070) | PANDA系统通过新颖的线性松弛算法，利用零知识证明在5分钟内为290万参数的神经网络生成鲁棒性证明，同时保护模型参数隐私。 |
| [^333] | [Matching Supervision to the Student's Learning Capacity: A Unified Framework for On-Policy Self-Distillation](https://arxiv.org/abs/2608.08176) | 提出一个统一的在线策略自蒸馏框架，在学生的学习能力范围内协同决定监督哪些token以及特权信息的引导强度，从而解决现有方法分离调整这两个因素导致思考模式推理模型性能不佳的问题。 |
| [^334] | [Progressive$^2$: A Teacher-Student Progressive Co-Evolving Knowledge Distillation Method for Substantial Model Compression](https://arxiv.org/abs/2608.00129) | 提出师生渐进协同进化的知识蒸馏方法 Progressive²，通过逐步增强的教师与逐步缩小的学生协同演化，有效缓解服务器与客户端能力差距导致的蒸馏性能下降，实现大幅模型压缩。 |
| [^335] | [MMFGU: Multimodal Federated Graph Unlearning](https://arxiv.org/abs/2607.28708) | 提出多模态联邦图遗忘方法MMFGU，解决细粒度多模态删除请求面临的三大挑战：在不损害保留内容的前提下精准删除请求信息、防止目标通过剩余模态或图邻域被恢复、并阻止其他客户端的相关痕迹在聚合后重新进入全局模型。 |
| [^336] | [Do Correctness Probes Track What Is True or What LLMs Take to Be True?](https://arxiv.org/abs/2607.16799) | 论文发现正确性探针实际追踪的是大语言模型自身的判断而非客观真实——即使采用平衡的探针方向或移除自我判断成分，探针仍倾向于偏向模型认可的错误答案，无法真正追踪正确性。 |
| [^337] | [Where to cut, how deep: BPE and Unigram-LM on chemistry SMILES](https://arxiv.org/abs/2607.05691) | 该论文通过22个匹配条件的受控实验，首次系统比较了BPE与Unigram-LM两种分词算法在化学SMILES上的表现，发现两者学习相同的高频化学骨架、仅在低频长尾部分产生分化。 |
| [^338] | [NKI-Agent: Domain-Specific Fine-Tuning and Agentic Tool Use for Neuron Kernel Generation](https://arxiv.org/abs/2607.04395) | NKI-Agent 是首个结合领域专用监督微调与“编译-验证-修复”智能体循环的系统，通过适配 CUDA-Agent 框架、整理 6,000 个训练任务并构建 250 个任务的 NKIGen-Bench 基准，首次实现了 AWS Trainium/Inferentia 上 NKI 内核的自动化生成与优化。 |
| [^339] | [ToolChain-CRC: What Conformal Risk Control Does and Does Not Guarantee for Whole Agent Runs](https://arxiv.org/abs/2606.18467) | 该论文系统分析了ToolChain-CRC中基于共形风险控制的智能体完整运行门控机制的理论保证，证明了在可交换性条件下其风险上界对所有分数都相同且仅在窗口范围内一致，并指出达到风险目标既不能证明分数的优劣、也无法应对系统变化（如失败率上升而信号不变时无标签数据无法检测出问题）。 |
| [^340] | [On-Policy Distillation with Curriculum Turn-level Guidance for Multi-turn Agents](https://arxiv.org/abs/2606.15912) | 提出Guided-OPD算法，通过在每次rollout中混合教师与学生生成的轮次，并按课程将教师干预概率逐渐衰减至零，解决了多轮智能体在线策略蒸馏中学生误差跨轮累积、教师监督在最需要时反而失效的问题。 |
| [^341] | [WorldModelLens: From Attention to Rollouts, a Framework for World Model Interpretability](https://arxiv.org/abs/2606.09936) | WorldModelLens是一个统一接口的世界模型可解释性工具包，支持激活缓存、归因、探测、修补以及轨迹编辑与重放等多种分析功能，并通过DreamerV3上的时间干预实验验证了其在分析想象轨迹中记忆漂移的有效性。 |
| [^342] | [PRISM: Topology-Aware Cross-Modal Imputation for Modality-Deficient Federated Graph Learning](https://arxiv.org/abs/2606.09301) | 提出了PRISM框架，一种拓扑感知的联邦跨模态填补方法，用于解决多模态联邦图学习中的客户端级模态缺失问题，并防止填补误差在图拓扑的消息传递过程中被过滤、混合和放大。 |
| [^343] | [Training a Predictive Coding Network on ImageNet using Equilibrium Propagation](https://arxiv.org/abs/2606.03584) | 本文提出一种基于平衡传播的预测编码网络训练方法，首次在全尺寸ImageNet上成功训练10层卷积预测编码网络，其top-5测试错误率（13.27%）接近反向传播基线（12.17%）。 |
| [^344] | [Spectral diagnostics and covariance consistency in quantum-kernel Gaussian processes](https://arxiv.org/abs/2605.30952) | 该论文证明训练格拉姆矩阵的归一化谱熵可作为量子核高斯过程的谱诊断量，用于追踪后验方差收缩与校准，并给出以极端特征值为界的双侧界，表明后验预测能力由谱与候选输入共同决定。 |
| [^345] | [iLoRA: Bayesian Low-Rank Adaptation with Latent Interaction Graphs for Microbiome Diagnosis](https://arxiv.org/abs/2605.30179) | iLoRA是首个贝叶斯图条件化的LoRA框架，通过从输入推断潜在交互图来生成输入条件化的LoRA更新，实现预测与潜在交互结构的联合学习，并在微生物组诊断（包括多队列IBD诊断）中验证了其有效性。 |
| [^346] | [From Context Distillation to Latent Memory Management: Selecting and Activating Distilled Memories](https://arxiv.org/abs/2605.28889) | 该论文将上下文蒸馏扩展为潜在记忆管理框架，通过缓存兼容的LoRA适配器存储文档记忆，结合外部检索、内部路由与Self-Gating机制来选择并激活记忆，在多数据集上持续优于top-1检索。 |
| [^347] | [Neural Autoregressive Control Variates for the Quantum Monte Carlo Sign Problem](https://arxiv.org/abs/2605.26814) | 该论文提出利用两个分别被约束在不同符号扇区的精确归一化自回归Transformer之差构造结构上零均值的无偏辅助观测量，将量子蒙特卡洛模拟中平均符号估计量的方差降低约两到三个数量级。 |
| [^348] | [GAC: Noise-Aware Adaptive Mixing for Hybrid SFT-RL Post-Training](https://arxiv.org/abs/2605.26184) | 提出噪声感知自适应控制器GAC，通过最小化混合随机梯度MSE上界推导出闭式混合权重，动态平衡SFT与RL信号的梯度噪声和分歧，在多项基准上超越固定混合策略并将KL漂移降低28%。 |
| [^349] | [WeCon: An Efficient Weight-Conditioned Neural Solver for Multi-Objective Combinatorial Optimization Problems](https://arxiv.org/abs/2605.22876) | 提出WeCon，一种高效的权重条件化神经求解器，通过双阶段权重融合机制实现实例特征与权重在编码和解码阶段的协调交互，以更有效地求解多目标组合优化问题。 |
| [^350] | [Transformers Linearly Represent Constraint-based World Models in Sudoku](https://arxiv.org/abs/2605.18847) | 该研究通过机制分析发现，在数独求解轨迹上训练的 Transformer 并非逐格表示棋盘，而是线性地围绕行、列、宫等约束子结构组织内部世界模型，并识别出专门检测“裸单格”的神经元电路。 |
| [^351] | [Step-wise Rubric Rewards for LLM Reasoning](https://arxiv.org/abs/2605.17291) | 提出逐步评分标准奖励方法SRaR，利用LLM裁判将评分标准项分配到具体推理步骤并在采样结果间归一化步骤分数，再通过解耦优势估计器融合步骤奖励与结果奖励，从而解决响应级别标量奖励无法监督中间推理步骤的问题。 |
| [^352] | [Preference Instability in Reward Models: Detection and Mitigation via Sparse Autoencoders](https://arxiv.org/abs/2605.16339) | 该论文发现奖励模型因过度依赖脆弱的“不稳定特征”而存在偏好不稳定性问题，并利用稀疏自编码器分离这些特征，进而提出特征引导和残差校正两种缓解策略。 |
| [^353] | [Decoupled and Divergence-Conditioned Prompt for Multi-domain Dynamic Graph Foundation Models](https://arxiv.org/abs/2605.13540) | 本文提出DyGFM，首个基于解耦与散度条件化提示的多域动态图基础模型，通过语义-时间解耦的双分支预训练策略解决多域动态图预训练中的负知识迁移问题。 |
| [^354] | [Overcoming Catastrophic Forgetting in Visual Continual Learning with Reinforcement Fine-Tuning](https://arxiv.org/abs/2605.09640) | 该论文发现强化微调仍存在因“轨迹级漂移不可知性”导致的遗忘问题，并提出留存感知策略优化，通过感知候选轨迹相对于前序任务策略的KL散度差异，有效缓解类增量与域增量学习等视觉持续学习场景中的灾难性遗忘。 |
| [^355] | [Kinetic-Optimal Scheduling with Moment Correction for Metric-Induced Discrete Flow Matching in Zero-Shot Text-to-Speech](https://arxiv.org/abs/2605.09386) | 该论文提出GibbsTTS方法，通过动力学最优调度器和有限步矩校正，解决了度量诱导离散流匹配中启发式调度器需超参搜索和有限步进展失配两大问题，在零样本文本转语音任务上实现了最佳的自然度表现。 |
| [^356] | [RRCM: Ranking-Driven Retrieval over Collaborative and Meta Memories for LLM Recommendation](https://arxiv.org/abs/2605.07129) | 该论文提出RRCM框架，通过排序驱动的检索与推理机制，自适应地从协同记忆和元记忆中为大语言模型推荐构建决策相关的上下文，解决固定上下文构建策略的局限与上下文窗口过载导致的细粒度证据丢失问题。 |
| [^357] | [Maximizing Rollout Informativeness under a Fixed Budget: A Submodular View of Tree Search for Tool-Use Agentic Reinforcement Learning](https://arxiv.org/abs/2605.05262) | 该论文将固定预算下的rollout信息量最大化形式化为次模优化问题，并提出基于不确定性感知上置信界（UUCB）的InfoTree树搜索框架，以提升工具使用智能体强化学习在有限预算下的训练效率。 |
| [^358] | [When Errors Can Be Beneficial: A Categorization of Imperfect Rewards for Policy Gradient](https://arxiv.org/abs/2604.25872) | 该论文从理论上对策略梯度优化中的奖励误差进行分类，揭示出不完美的代理奖励不仅可能无害，甚至可以通过防止策略停滞在真实奖励平庸的输出附近而产生益处。 |
| [^359] | [When Do New Labels Improve Predictions Under a Display Budget?](https://arxiv.org/abs/2604.23987) | 该研究发现在固定展示预算下，仅靠新截断值无法改善预测，虽然用192个延迟标签训练的重排序器能提升最差语言覆盖率，但其收益与使用已有训练标签相当，因此未能确立购买新标签的价值。 |
| [^360] | [Exceptions to Exceptions: How Deep Must a Rule Be Read?](https://arxiv.org/abs/2604.23585) | 该论文证明：对于含嵌套例外的树状法律文本，当条件满足概率低于某临界值时，有限深度阅读的出错概率随深度指数衰减；一旦超过该临界值，任何阅读深度下都存在以固定正概率被误读的文本。 |
| [^361] | [The Worst-Case Expected Cost of Asking Language Models in Sequence](https://arxiv.org/abs/2604.23577) | 本文在仅已知各语言模型成功率的前提下，确定了任意预先固定的顺序询问序列期望成本的精确范围，刻画了使每个序列期望成本最大的最坏失败模式（即保证成本），并证明模型排序后用已知算法即可找到保证成本最低的询问序列。 |
| [^362] | [Low-Rank Adaptation Redux for Large Models](https://arxiv.org/abs/2604.21905) | 本文从信号处理的视角重新审视LoRA，将其与经典低秩建模工具和逆问题相联系，阐明各类LoRA变体背后的技术机制，为参数高效微调方法的选择与发展提供原则性指导。 |
| [^363] | [Nodes That Share Their Early Random-Walk Return Probabilities](https://arxiv.org/abs/2604.17324) | 该论文证明了在有限连通无向网络中，若两个节点（甚至可分属不同网络）的早期随机游走返回概率列表在不超过两网络节点总数减二（二部图情形下为减三或减四）的步数内一致，则二者在所有时刻的返回概率完全相同，且更短列表下二者的差异在步数与列表长度平方成正比的范围内可控制在任意给定容差之内。 |
| [^364] | [Penny Wise, Pixel Foolish: Bypassing Price Constraints in Multimodal Agents via Visual Adversarial Perturbations](https://arxiv.org/abs/2604.16515) | 该论文首次识别出多模态智能体中的“视觉支配性幻觉”现象，并提出PriceBlind隐蔽白盒对抗攻击框架，通过语义解耦损失利用CLIP编码器的模态间隙，以不可察觉的视觉扰动覆盖文本价格证据从而绕过价格约束，在E-ShopBench上实现约80%的攻击成功率，并可迁移至GPT-4o等商业模型。 |
| [^365] | [RELOAD: A Robust and Efficient Learned Query Optimizer for Database Systems](https://arxiv.org/abs/2604.14725) | 提出了一种名为RELOAD的稳健高效的学习型查询优化器，通过减少单查询性能退化和缩短训练时间，解决了现有基于强化学习的查询优化器性能不稳定、难以在生产数据库系统中部署的问题。 |
| [^366] | [Learning to Adapt: In-Context Learning Beyond Stationarity](https://arxiv.org/abs/2604.10946) | 该论文首次对非平稳回归问题下的上下文学习进行了理论分析，证明了门控线性注意力（GLA）机制能够有效适应随时间变化的目标函数，并严格刻画了其相较于平稳任务设置下传统方法的优势。 |
| [^367] | [Toward Consistent World Models with Multi-Token Prediction and Latent Semantic Enhancement](https://arxiv.org/abs/2604.06155) | 本文提出LSE-MTP方法，通过将多Token预测锚定到教师强制的隐藏状态轨迹上，解决了标准MTP因离散Token监督导致的结构性幻觉问题，从而帮助LLM学习更一致的内部世界模型。 |
| [^368] | [Empirical Likelihood for Directionally Differentiable Functionals](https://arxiv.org/abs/2603.27743) | 本文为均值的 Hadamard 方向可微泛函（包括最大值、最小值、中位数等非光滑被估量）发展了校准经验似然推断方法，并借助分布鲁棒优化的分析工具证明，校准取决于均值在不改变被估量一阶近似方向上的移动方向。 |
| [^369] | [ProReFF: Relative Feature Fields as Probabilistic Guidance for Robotic Search](https://arxiv.org/abs/2603.08544) | 提出 ProReFF 特征场模型，无需标注数据即可从无标注观测中隐式学习物体共现关系，并以此作为概率引导来指导机器人基于边界的物体搜索。 |
| [^370] | [Mode Seeking meets Mean Seeking for Fast Long Video Generation](https://arxiv.org/abs/2602.24289) | 提出一种“模式寻求+均值寻求”的训练范式，通过解耦扩散Transformer将捕捉长程叙事结构的全局流匹配头与对齐短视频教师模型真实性的局部分布匹配头相结合，从而从稀缺的长视频数据中快速生成兼具长期连贯性与局部真实感的分钟级视频。 |
| [^371] | [Reconstruction of cosmic-ray direction and energy in radio arrays using deep ensemble graph neural networks](https://arxiv.org/abs/2602.23321) | 该论文提出一种将物理知识融入深度集成图神经网络的方法，从地面射电阵列的电压数据中重建超高能宇宙线的方向和能量，在真实噪声条件下实现了0.092度的角分辨率和16.4%的能量分辨率，并通过不确定性估计提供置信区间。 |
| [^372] | [Online Realizable Regression and Applications for ReLU Networks](https://arxiv.org/abs/2602.19172) | 本文提出一种通用的势函数方法，用仅依赖假设类覆盖数的Dudley型熵积分为刻画对抗模型下可实现在线回归极小极大累积损失的缩放Littlestone/在线维度提供上界，并应用于ReLU网络。 |
| [^373] | [The Colon Is Not the Cause: Calibration Text Formatting and Expert Pruning in OLMoE](https://arxiv.org/abs/2602.17798) | 研究发现校准文本的格式清理会导致OLMoE专家剪枝后准确率大幅下降，虽然末尾冒号处的原始文本专家可挽回大部分损失，但冒号本身并非准确率损失的原因。 |
| [^374] | [Configuration-to-Performance Scaling Law with Neural Ansatz](https://arxiv.org/abs/2602.10300) | 该论文提出用大语言模型参数化的神经配置-性能缩放定律（NCPL），直接从完整训练配置预测预训练损失，摆脱了传统缩放定律要求超参数最优选择的假设，从而在更广泛的超参数空间中实现准确的性能预测和更简便的大规模调优。 |
| [^375] | [Entropy-Gated Selective Policy Optimization:Token-Level Gradient Allocation for Hybrid Training of Large Language Models](https://arxiv.org/abs/2602.03309) | EG-SPO提出三阶段混合训练框架，通过token级预测熵门控机制，将高熵token分配给完整PPO更新以鼓励探索、将低熵token分配给stop-gradient衰减PPO以降低方差并保留知识，实现了大语言模型训练中比样本级混合更细粒度的梯度分配。 |
| [^376] | [TinyTorch: Building Machine Learning Systems from First Principles](https://arxiv.org/abs/2601.19107) | TinyTorch是一个包含20个模块的教学课程，让学生用Python和NumPy亲手构建类PyTorch的深度学习框架，通过渐进式学习前向计算与梯度、从始至终关注内存等系统问题，弥合机器学习算法与系统知识之间的脱节。 |
| [^377] | [Depth Without Contraction: Reliable Induction-Head Learning in Minimal Looped Transformers](https://arxiv.org/abs/2601.09588) | 循环Transformer追求收缩映射会从几何上抹除输入信息，本文提出以包含动能、势能与熵项的自由能目标替代收缩条件，从而在最小循环Transformer中可靠地学习归纳头。 |
| [^378] | [Coordinated Humanoid Manipulation with Choice Policies](https://arxiv.org/abs/2512.25072) | 该论文提出了结合模块化遥操作接口与“选择策略”（Choice Policy）模仿学习框架的人形机器人全身协调系统，通过生成并评分多个候选动作实现快速推理与多模态行为建模，并在洗碗机装载和擦白板等真实任务上验证了有效性。 |
| [^379] | [DIVER-1: Scaling Intracranial EEG Foundation Models for Transferable Representations](https://arxiv.org/abs/2512.19097) | DIVER-1是一个自监督颅内脑电图基础模型，通过任意变量电极-时间注意力等创新设计适应不固定的电极配置，在约54倍于BrainTreeBank的大规模多中心数据上预训练，并在认知解码和癫痫检测基准上超越了先前模型。 |
| [^380] | [FOS: A Large-Scale Temporal Graph Benchmark for Scientific Interdisciplinary Link Prediction](https://arxiv.org/abs/2511.18631) | 该论文构建了FOS基准，基于1827-2024年间65,027个研究子领域的共现数据重建大规模时序图，将新兴跨学科研究方向的预测形式化为强调“首次连接”的时序链接预测任务，并系统评估了现有最先进的时序图模型。 |
| [^381] | [Online AUC Optimization Based on Second-order Surrogate Loss](https://arxiv.org/abs/2510.21202) | 本文提出基于二阶代理损失的在线AUC最大化算法OAUC-M，通过利用比较样本的经验均值和协方差为聚合成对铰链损失构建单一代理上界，只需与数据流长度无关的O(p²)内存即可实现O(ln T)的遗憾界。 |
| [^382] | [Data Reliability Scoring](https://arxiv.org/abs/2510.17085) | 提出了一种无需真实数据即可为数据集进行可靠性评分的 Gram 行列式评分方法，该方法具有实验无关性，即无论依赖何种统计实验结果都能给出一致的可靠性排名。 |
| [^383] | [Physics-informed Neural-operator Predictive Control for Drag Reduction in Turbulent Flows](https://arxiv.org/abs/2510.03360) | 提出基于物理信息神经算子（PINO）的模型强化学习预测控制框架，在雷诺数15000的湍流中实现39%的减阻，性能超越以往流体控制方法32%以上。 |
| [^384] | [Supervised Stochastic Gradient Algorithms for Multi-Trial Source Separation](https://arxiv.org/abs/2508.20618) | 该论文提出SISR算法，一种可联合优化统计独立性与监督标签预测的随机源分离方法，在脑电运动想象数据解码中达到与CSP+LDA基线相当的准确率，同时具备更好的可解释性。 |
| [^385] | [LENS: Choosing Among Language Models with Intermediate-Layer Answer Probabilities](https://arxiv.org/abs/2507.23167) | LENS 方法通过在语言模型中间层的答案概率上拟合线性分类器来从多个模型中选择最佳答案，虽然相比仅用最终层分布有小幅提升，但并未可靠地超越简单的概率平均或最强的单一模型。 |
| [^386] | [Adversarial Training Improves Generalization Under Distribution Shifts in Bird Sound Classification](https://arxiv.org/abs/2507.13727) | 对抗训练能够提升多标签鸟类声音分类模型在显著分布偏移（从定点录音到声景录音）下的泛化性能和对抗鲁棒性。 |
| [^387] | [PGT-I: Scaling Spatiotemporal GNNs with Memory-Efficient Distributed Training](https://arxiv.org/abs/2507.11683) | 提出了PGT-I框架，通过索引批处理和分布式索引批处理等内存高效策略，实现了时空图神经网络在大规模数据集上的可扩展分布式训练。 |
| [^388] | [Weakly-Supervised Contrastive Learning for Imprecise Class Labels](https://arxiv.org/abs/2505.22028) | 该论文提出了基于“连续语义相似度”概念的图论框架，通过迭代细化弱监督信号来定义正负样本对，从而在类别标签不精确的情况下实现有效的弱监督对比学习。 |
| [^389] | [Cellwise and Casewise Robust Covariance in High Dimensions](https://arxiv.org/abs/2505.19925) | 该论文提出cellRCov方法，一种能同时处理逐样本异常值、逐单元异常值和缺失数据的高维稳健协方差估计器，突破了以往方法仅适用于最多20维数据的局限。 |
| [^390] | [PINP: Physics-Informed Neural Predictor with latent estimation of fluid flows](https://arxiv.org/abs/2504.06070) | 该论文提出物理信息神经预测器PINP，通过将离散化的物理方程直接嵌入模型架构与损失函数，并纳入多个耦合物理量的潜在估计，实现了流体动力学稳健的长期预测，同时具备时间外推与空间泛化能力。 |
| [^391] | [Inference-Time Scaling for Generalist Reward Modeling](https://arxiv.org/abs/2504.02495) | 该论文提出通过逐点生成式奖励建模（GRM）和自原则批判调优（SPCT）学习方法，实现通用奖励模型的推理时可扩展性，从而利用更多推理计算为LLM提供更准确、通用的奖励信号。 |
| [^392] | [Adaptive Unimodal Regulation for Balanced Multimodal Information Acquisition](https://arxiv.org/abs/2503.18595) | 该论文提出InfoReg方法，通过在多模态学习的黄金学习窗口期间减缓信息充足模态的信息获取速度，来促进信息不足模态的信息获取，从而实现多模态间平衡的信息获取。 |
| [^393] | [Kernel-based estimation of functional causal effects with nuisance phase variation](https://arxiv.org/abs/2503.05024) | 该论文提出一种新型核方法，将函数型数据中的时间相位变化视为干扰因素，通过标量因果核岭回归来估计二元与连续处理下的函数型因果效应（振幅中心），并证明了逆概率加权估计量的一致性。 |
| [^394] | [Misspecified Spectral Algorithms with Fixed-Bandwidth Gaussian Kernels Are Minimax Optimal](https://arxiv.org/abs/2501.10870) | 固定带宽高斯核为错定谱算法提供了对模型错定的普遍鲁棒性，使其在非参数回归中以指数衰减的正则化参数达到极小极大最优速率，且无需知道函数光滑度。 |
| [^395] | [Why Are Positional Encodings Nonessential for Deep Autoregressive Transformers? Revisiting a Petroglyph](https://arxiv.org/abs/2501.00659) | 本文回顾并澄清了一个长期被遗忘但近期被重新发现的结论：只要有多于一层，自回归Transformer无需显式位置编码即可分辨词元顺序，因为置换不变的集合处理器级联在自回归设置中能共同表现出序列敏感行为。 |
| [^396] | [Grams: Gradient Descent with Adaptive Momentum Scaling](https://arxiv.org/abs/2412.17107) | Grams 优化器从当前梯度获取更新方向、从 Adam 更新获取更新幅度，被证明是 Adam 幅度几何下的归一化最速下降，并在显式步长阈值内单步性能优于 Cautious Adam 与 Adam。 |
| [^397] | [Diffusion Self-Distillation for Zero-Shot Customized Image Generation](https://arxiv.org/abs/2411.18616) | 提出扩散自蒸馏方法，利用预训练文本到图像模型的上下文生成能力和视觉-语言模型自动构建大规模配对数据集，将模型微调为文本+图像到图像模型，从而实现零样本的身份保持生成等定制化图像生成任务。 |
| [^398] | [Privacy-Preserving Dynamic Assortment Selection](https://arxiv.org/abs/2410.22488) | 本文提出一种基于MNL赌臂模型的隐私保护动态产品组合选择框架，通过为MNL赌臂量身定制的新型目标扰动技术将校准噪声注入用户效用估计，严格证明该策略满足联合差分隐私并达到接近最优的遗憾界。 |
| [^399] | [PrivDex: Workload-Aware Private Indexing System for Secure Outsourced Databases](https://arxiv.org/abs/2410.21164) | PrivDex是首个端到端的自动隐私索引系统，能够在单一隐私预算下私密地选择并构建差分隐私索引，通过无损、无虚拟记录的索引框架与差分隐私感知的扫描规划，显著降低安全外包数据库的开销。 |
| [^400] | [OneEdit: A Neural-Symbolic Collaboratively Knowledge Editing System](https://arxiv.org/abs/2409.07497) | OneEdit是一个结合知识图谱与大语言模型的神经-符号协同知识编辑系统，通过自然语言实现便捷的知识管理，并利用回滚机制处理知识冲突和抵御有毒知识攻击。 |
| [^401] | [LoCo: Low-Bit Communication Adaptor for Large-scale Model Training](https://arxiv.org/abs/2407.04480) | LoCo通过利用历史补偿误差的滑动平均来估计并补偿梯度压缩误差，在不损害训练质量的前提下实现高效的低比特梯度通信，并且兼容Adam等通用优化器和FSDP等分片策略。 |
| [^402] | [M5: A Whole Genome Bacterial Encoder at Single Nucleotide Resolution](https://arxiv.org/abs/2407.03392) | 本文提出了一种轻量级线性注意力机制M5，使仅编码器Transformer能在单块A100 GPU上以单核苷酸分辨率处理长达200万核苷酸的细菌全基因组序列，并随序列长度增加展现出稳定且持续提升的性能。 |
| [^403] | [LOLAMEME: Logic, Language, Memory, Mechanistic Framework](https://arxiv.org/abs/2406.02592) | 提出了LOLAMEME机制框架以评估语言模型在逻辑、记忆和语言潜在结构等方面的能力，并基于该框架设计了混合架构THEX，其在特定任务上的表现优于GPT-2和Hyena。 |
| [^404] | [Quantum Equilibrium Propagation: Gradient-Descent Training of Quantum Systems](https://arxiv.org/abs/2406.00879) | 本文提出了量子平衡传播框架，将哈密顿量期望值作为能量函数，利用量子系统自身的物理特性实现梯度下降训练，为构建节能的量子机器学习处理器提供了可能。 |
| [^405] | [Soft Preference Optimization: Aligning Language Models to Expert Distributions](https://arxiv.org/abs/2405.00747) | 提出软偏好优化（SPO），一种无需奖励模型的算法，通过“软度”参数控制对齐模型的熵，在将语言模型对齐到专家分布的同时保持输出多样性并避免模式坍塌，且在Bradley-Terry假设下具有收敛到专家奖励softmax分布的理论保证。 |
| [^406] | [VFusion3D: Learning Scalable 3D Generative Models from Video Diffusion Models](https://arxiv.org/abs/2403.12034) | 利用预训练的视频扩散模型，本文提出了一个可生成大规模3D数据集的VFusion3D模型。 |
| [^407] | [TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables](https://arxiv.org/abs/2402.19072) | 本文提出了一个新框架TimeXer，利用外部信息增强变压器对内生变量进行预测，弥补了以往多变量或单变量预测中忽视外生信息的不足。 |
| [^408] | [Smoothness Adaptive Hypothesis Transfer Learning](https://arxiv.org/abs/2402.14966) | 本文提出了光滑自适应迁移学习（SATL）算法，通过在两个阶段均采用高斯核，使估计器能够适应目标/源及其偏移函数的未知光滑性。 |
| [^409] | [TimeSiam: A Pre-Training Framework for Siamese Time-Series Modeling](https://arxiv.org/abs/2402.02475) | TimeSiam是一种用于时间序列建模的预训练框架，通过使用Siamese网络和简单的数据增强方法，能够捕捉时间序列数据的内在时间相关性，并学习内部时序依赖的表示。 |
| [^410] | [A Case for Dataset Specific Profiling](https://arxiv.org/abs/2208.03315) | 本文主张对数据集进行针对性的剖析，指出现有基于代表性数据集的基准测试方法会引入偏差、掩盖每个数据集的独特特征，从而导致次优模型被选用。 |
| [^411] | [Statistical guarantees for Robust deep learning under heavy-tailed noise and covariates](https://arxiv.org/abs/2009.06202) | 本文为重尾噪声和弱矩假设协变量条件下基于Lipschitz鲁棒损失训练的深度神经网络提供了严格的Oracle不等式统计保证，并明确刻画了估计—逼近（鲁棒性—效率）之间的权衡。 |
| [^412] | [Accelerated Gradient Temporal Difference Learning](https://arxiv.org/abs/1611.09328) | 本文提出了一族新的加速梯度时序差分（ATD）方法，在仅需最小二乘方法一小部分计算和存储的情况下实现相近的数据效率，同时显著降低参数敏感性并在期望更新中保持TD不动点。 |
| [^413] | [Semantic Context Forests for Learning-Based Knee Cartilage Segmentation in 3D MR Images](https://arxiv.org/abs/1307.2965) | 本文提出一种基于语义上下文森林的迭代多类学习方法，通过利用骨与软骨间的空间上下文约束以及解剖标志点距离特征，实现三维MR图像中股骨、胫骨和髌骨软骨的同时自动分割。 |
| [^414] | [SimMTM: A Simple Pre-Training Framework for Masked Time-Series Modeling.](http://arxiv.org/abs/2302.00861) | SimMTM是一个简单的序列模型预训练框架，通过加权聚合多个流形之外的邻居来恢复掩码时间点，从而简化重构任务。 |
| [^415] | [Combinatorial Causal Bandits without Graph Skeleton.](http://arxiv.org/abs/2301.13392) | 本文研究了在二值一般因果模型和BGLMs上不考虑图骨架的组合因果赌博机问题，提出了可在BGLMs上实现的无需图骨架的遗憾最小化算法，达到了与依赖于图结构的最先进算法相同的渐进遗憾率$O(\sqrt{T}\ln T)$。 |

# 详细

[^1]: 基于黑箱模拟器的高维贝叶斯反演

    High-dimensional Bayesian Inversion with Black-box Simulators

    [https://arxiv.org/abs/2612.51164](https://arxiv.org/abs/2612.51164)

    该论文提出一种将黑箱变分推断（BBVI）与深度生成先验相结合的模块化方法，通过新颖的梯度校正项和采样策略将梯度误差降低几个数量级，从而实现基于黑箱模拟器的高效准确的高维贝叶斯反演。

    

    高效的黑箱仿真模型因其在模拟复杂地下过程中的准确性，在水文学和地下表征领域至关重要。然而，这些模型无法提供实用的导数计算方法，使其与当前最先进的基于导数的贝叶斯推断技术不兼容，例如哈密顿蒙特卡洛（HMC）等高级MCMC方法，或对后验分布进行参数化的变分推断方法。我们通过引入一种将黑箱变分推断（BBVI）与深度生成先验相结合的模块化方法来解决这一关键问题，实现了基于黑箱正向映射的高效且准确的高维贝叶斯反演。我们的方法引入了一种新颖的梯度校正项和专为BBVI设计的采样策略，二者结合可将梯度误差降低几个数量级，即使在极小的批量大小下也能实现。这带来了显著的（性能提升，摘要此处被截断）

    arXiv:2612.51164v1 Announce Type: cross  Abstract: Efficient black-box simulation models are fundamental in hydrology and subsurface characterization due to their accuracy in mimicking complex subsurface processes. However, they do not provide practical ways to compute derivatives, making them incompatible with current state-of-the-art derivative-based Bayesian inference techniques such as advanced MCMC methods, like Hamiltonian Monte Carlo, or methods that parameterize the posterior (Variational Inference). We address this critical issue by introducing a modular approach that combines black-box variational inference (BBVI) with deep generative priors, enabling efficient and accurate high-dimensional Bayesian inversion with a black-box forward map. Our methodology introduces a novel gradient correction term and sampling strategy tailored for BBVI, which collectively diminish gradient errors by several orders of magnitude, even with minimal batch sizes. This results in significant reduc
    
[^2]: 使用神经网络对量子多体本征态进行监督式外推

    Supervised extrapolation of quantum many-body eigenstates with neural networks

    [https://arxiv.org/abs/2612.51148](https://arxiv.org/abs/2612.51148)

    该论文提出利用精确对角化数据训练卷积神经量子态，使其能够外推至超出经典计算能力的更大强关联电子系统，从而在数个百分点的误差范围内精确逼近多体基态波函数。

    

    在量子多体方法中，精确对角化具有独特优势，即在不受多体希尔伯特空间指数增长限制的情况下，能够产生多体哈密顿量的精确本征态。本文研究了在计算可承受的强关联电子系统尺寸下，基于精确对角化数据训练的神经量子态，能在多大程度上泛化到超出当前计算硬件能力的更大系统尺寸。我们开发了一类卷积神经量子态（NQS），将相互作用费米子系统的每个组态映射为多体波函数中的带符号振幅。作为具体实现，我们将该方法应用于一维 $t-t'-U$ Hubbard 模型，并证明了 NQS 在更大系统尺寸下逼近多体基态波函数的能力，其保真度误差和能量误差均控制在几个百分点以内。

    arXiv:2612.51148v1 Announce Type: cross  Abstract: Amongst quantum manybody methods exact diagonalization enjoys the unique advantage of producing the exact eigenstates of many-body Hamiltonians when not limited by the exponential growth of the many-body Hilbert space. Here, we investigate the extent to which neural quantum states, trained on exact diagonalization data at computationally affordable sizes of strongly correlated electronic systems, can generalize to larger system sizes that lie beyond the capacity of present-day computing hardware. We develop a class of convolutional neural network quantum states (NQSs) that map each configuration of an interacting fermion system to its signed amplitude in the many-body wavefunction. As a concrete implementation, we apply this method to the one dimensional $t-t'-U$ Hubbard model, and demonstrate the NQS's capacity for approximating the manybody ground-state wavefunction at larger system sizes to within a few percentage infidelity and ene
    
[^3]: Sapience：面向长上下文推理与持续学习的混合架构

    Sapience: A Hybrid Architecture for Long-Context Reasoning and Continual Learning

    [https://arxiv.org/abs/2612.51130](https://arxiv.org/abs/2612.51130)

    Sapience提出将可替换的transformer读取器与持久化、版本化的事实存储相结合的混合架构，用约700个精选token取代近百万token的原始上下文，将3跳推理准确率从34.4%提升至66.7%，并在2M至1B token的规模范围内保持约82%的选择性能，兼顾长上下文推理与持续学习。

    

    前沿模型通过扩大上下文窗口来应对长输入。互补学习系统理论预测，仅靠transformer是不完整的：就像没有海马体的新皮层一样，单一基底无法同时服务于快速的情景记忆提取和慢速的泛化。在Sapience中，一个可替换的transformer读取器与一个持久的、版本化的存储协同工作，该存储保留其读取过的内容，记录哪些事实替换了哪些事实，为每个问题挑选所需的少数事实，并提供用于权重更新的材料。该理论仅作为可检验预测的类比，不包含任何解剖学上的主张。在读取器固定的情况下，用来自存储的约700个token代替约959K token的原始窗口，可将3跳准确率从34.4%提升至66.7%，这主要归功于摄取阶段的事实提取（全部提取事实：67.8%；对其进行BM25+稠密检索：60.0%，3次抽样，与该存储相比无显著差异）。在一个基准上，选择机制从2M到1B token的规模上保持了约82%的性能（2M-10M时使用3个随机种子，每规模/种子n=100）。存储的重新……（摘要原文在此处被截断）

    arXiv:2612.51130v1 Announce Type: cross  Abstract: Frontier models meet long inputs by widening the context window. Complementary learning systems theory predicts that a transformer alone is incomplete: like a neocortex without a hippocampus, one substrate cannot serve both fast episodic recall and slow generalization. In Sapience, a replaceable transformer reader works beside a persistent, versioned store that keeps what it has read, records which facts replaced which, selects the few facts each question needs and supplies weight-update material. The theory is an analogy for testable predictions, with no anatomical claim. With the reader fixed, ~700 tokens from the store instead of a ~959K-token raw window lift 3-hop accuracy from 34.4% to 66.7%, mostly through fact extraction at ingest (all extracted facts: 67.8%; BM25+dense over them: 60.0%, 3 draws, n.s. vs the store). On one benchmark selection holds ~82% from 2M to 1B tokens (3 seeds at 2M-10M, n=100/scale/seed). The store's reco
    
[^4]: LaFree 世界模型：面向动作条件化 JEPA 世界模型的无标签预训练

    LaFree World Model: Label-Free Pretraining for Action-Conditioned JEPA World Models

    [https://arxiv.org/abs/2612.51122](https://arxiv.org/abs/2612.51122)

    LaFreeWM 提出了一种无标签预训练方法，利用逆向模型生成的离散变化编码代替动作标签来训练动作条件化的 JEPA 世界模型，仅需 1% 的动作标签即可在四个基准上达到 75% 的规划成功率，超越使用全部标签训练的基线方法。

    

    从图像进行规划的世界模型通常需要每个回合的每一步都具备动作标签。LaFreeWM 只需要少量标签：它在无标签视频上端到端地训练一个紧凑的编码器和潜在动力学模型，之后再学习真实动作。一个逆向模型用离散编码来命名两帧之间的变化，该编码代替了动作的角色，并教会编码器跟踪智能体。仅使用 1% 回合的动作标签，LaFreeWM 在四个基准测试中解决了 75% 的规划任务。而仅在有标签回合上训练的 LeWM 基线方法，即使使用了全部回合的标签，也只能达到 64% 至 66% 的成功率。在智能体很小的 PushT 任务上，LaFreeWM 的成功率提升超过一倍。当每个回合都拥有各自不同的背景照片时，这类模型会学到照片而不是智能体，导致规划失败。第二个无标签预测目标——两帧之间的可见变化——解决了这一问题：在三个基准测试中，平均成功率恢复到接近（原文在此处截断）……

    arXiv:2612.51122v1 Announce Type: cross  Abstract: World models that plan from images usually need an action label for every step of every episode. LaFreeWM needs labels for only a few: it trains a compact encoder and latent dynamics model end to end on unlabeled video and learns real actions afterwards. An inverse model names the change between two frames with a discrete code, which takes the place of the action and teaches the encoder to keep track of the agent. With labels for 1% of the episodes, LaFreeWM solves 75% of planning tasks across four benchmarks. The LeWM baseline, trained on labeled episodes alone, reaches 64 to 66%, even with all episodes labeled. On PushT, where the agent is small, LaFreeWM more than doubles its success. When every episode has its own background photo, such models learn the photo instead of the agent, and planning fails. A second label-free target, the visible change between two frames, fixes this: on three benchmarks, average success returns close to 
    
[^5]: 理解多模态大语言模型中的状态跟踪：图推理中最终状态充分性研究

    Understanding State Tracking in Multimodal LLMs: A Study of Final-State Sufficiency in Graph Reasoning

    [https://arxiv.org/abs/2612.51117](https://arxiv.org/abs/2612.51117)

    本文提出“最终状态充分性”这一新概念，并通过匹配历史序列的对照实验，研究多模态大语言模型在图推理状态跟踪中的答案分布是否真正仅取决于最终状态而非更新顺序。

    

    状态跟踪要求模型回答关于一系列更新所产生的状态的问题。即使正确答案在不同更新顺序下的相对可能性有所差异，多模态大语言模型在相同更新的两种排列下都可能给出正确回答，而这是准确率指标所无法揭示的。我们提出了“最终状态充分性”作为状态跟踪的一项要求：一旦达到最终状态，答案分布应仅取决于该状态本身。我们还引入了一种受控测试，使用匹配的历史序列——即以相反顺序向图中添加相同的两条边，同时保持最终的图结构、问题、候选答案和输入模态固定不变。我们测量“正确答案边际”，即正确答案相对于最强竞争候选答案的对数似然优势。通过从更新顺序颠倒时该边际的变化中减去匹配对照条件下的变化——即关于某一属性的同一类型问题的相应变化……

    arXiv:2612.51117v1 Announce Type: cross  Abstract: State tracking asks a model to answer questions about the state that a sequence of updates produces. A multimodal large language model can answer such a question correctly under two orders of the same updates even when the relative likelihood of the correct answer differs between them, which accuracy does not reveal. We introduce final-state sufficiency as a requirement on state tracking: once the final state is reached, the answer distribution depends on that state alone. We also introduce a controlled test using matched histories that add the same two edges to a graph in opposite orders while keeping the final graph, question, candidate answers, and input modality fixed. We measure the correct-answer margin, the advantage in log-likelihood of the correct answer over the strongest other candidate answer. From its change when updates are reversed, we subtract that for a matched control, a question of the same type about a property the 
    
[^6]: 基于EHR世界模型建模纵向患者状态

    Modeling Longitudinal Patient States with an EHR World Model

    [https://arxiv.org/abs/2612.51114](https://arxiv.org/abs/2612.51114)

    该论文提出了超过10亿参数的EHR世界模型EHR-State，通过结合语义感知事件分词器与因果Transformer，从纵向电子健康记录中学习可迁移的患者状态表示，在150个临床任务中的110个上取得了最佳AUROC。

    

    医学世界模型为表示不断演变的患者状态并预测未来临床结果提供了一个框架。纵向电子健康记录（EHR）为实现这一目标提供了丰富的基础，但其漫长且不规则的事件序列以及异构的测量数据使患者状态建模变得复杂。本文介绍了EHR-State，一个拥有超过10亿参数的EHR世界模型，它能够从纵向临床事件序列中学习可迁移的患者状态表示。EHR-State将语义感知的事件分词器与因果Transformer相结合，将纵向的干预措施和观测数据整合到潜在的患者状态中。研究者在MIMIC-IV和eICU数据集上分两个阶段训练该模型：首先进行自监督轨迹建模，随后进行多任务预测学习。通过线性探测方法，研究者在来自五个数据源的150个临床任务上对EHR-State进行了评估。EHR-State在其中110个任务上取得了最高的AUROC。

    arXiv:2612.51114v1 Announce Type: cross  Abstract: Medical world models offer a framework for representing evolving patient states and anticipating future clinical outcomes. Longitudinal electronic health records (EHRs) provide a rich foundation for this goal, but their long, irregular event sequences and heterogeneous measurements complicate patient-state modeling. Here we introduce EHR-State, an EHR world model with more than 1B parameters that learns transferable patient-state representations from longitudinal clinical event sequences. EHR-State combines a semantics-aware event tokenizer with a causal Transformer to integrate longitudinal interventions and observations into a latent patient state. We train the model on MIMIC-IV and eICU in two stages, starting with self-supervised trajectory modeling and followed by multitask predictive learning. We evaluate EHR-State on 150 clinical tasks across five data sources with linear probing. EHR-State achieves the highest AUROC on 110 task
    
[^7]: 面向RLVR的符号对称扰动信用分配：奖励无关的中立性与无需CoT评级的冲突推理

    Sign-Symmetric Perturbation Credit for RLVR: Reward-Free Neutrality and Conflict Reasoning Without CoT Grading

    [https://arxiv.org/abs/2612.51113](https://arxiv.org/abs/2612.51113)

    该论文证明零奖励无偏定理（符号对称性是条件优势中立性的充要条件），并提出符号对称冻结参考扰动信用分配方法（Premise-Lift RLVR），在无需CoT评分、额外rollout或额外权重的情况下解决了RLVR在扰动前提下的信用分配失效与负样本熵爆炸问题。

    

    基于可验证奖励的结果监督强化学习（RLVR）无需评论家模型即可提升推理能力，然而在扰动前提场景下，统一信用分配会因将提示耦合步骤与模板化内容混为一谈而失效，并引发负样本熵爆炸，而思维链（CoT）评分则存在被混淆欺骗的风险。我们做出了两项相互关联的贡献。第一，我们证明了零奖励无偏定理：在结果无关的奖励下，符号对称性是条件优势中立性的充分必要条件，并可给出优化前期期望为零的同策略梯度（异策略PPO裁剪会破坏这一性质），从而揭示了两个模型家族中高达150倍/158倍的不对称噪声KL爆炸现象。第二，我们引入了符号对称的冻结参考扰动信用分配方法（以 premise 编辑实例化为 Premise-Lift RLVR），只需对未标注编辑执行一次冻结参考前向传递（零CoT评分、零额外rollout或额外权重）。在四个4B-8B模型上的44次运行实验中……（摘要在此处截断）

    arXiv:2612.51113v1 Announce Type: cross  Abstract: Outcome-supervised reinforcement learning with verifiable rewards (RLVR) improves reasoning without critics, yet uniform credit fails under perturbed premises by conflating prompt-coupled steps with boilerplate and triggering negative-sample entropy explosion, while chain-of-thought (CoT) grading risks obfuscation. We make two intertwined contributions. First, we prove the Zero-Reward-Free-Bias Theorem: under outcome-independent rewards, sign symmetry is necessary and sufficient for conditional advantage neutrality and gives zero expected pre-optimizer on-policy gradient (off-policy PPO clipping breaks it), exposing 150x/158x asymmetric noise KL blowups across two families. Second, we introduce sign-symmetric frozen-reference perturbation credit (instantiated with premise edits as Premise-Lift RLVR) via one frozen-reference pass on an unlabelled edit (zero CoT grading, rollouts, or extra weights). Across 44 runs on four 4B-8B models, P
    
[^8]: 遗忘是容易的部分：从纠错到共享记忆，持续学习真正需要什么

    Forgetting Is the Easy Part: What Continual Learning Actually Requires, from Corrections to Shared Memory

    [https://arxiv.org/abs/2612.51103](https://arxiv.org/abs/2612.51103)

    该研究通过系统实验发现，在语言模型持续学习中，通过重放先前知识来防止遗忘是相对容易的部分（可将遗忘率从50-94%降至4-18%），而真正困难的是让模型学习到事实已发生变化并正确应用这一变化。

    

    已部署的语言模型是固定的，但其训练所依赖的库和事实却在持续变化。我们探究从版本化事实存储库进行的持续训练必须包含哪些内容，才能使模型保留先前知识、学习到事实已发生变化并应用该变化。在我们的测试中，保留先前知识是最容易满足的要求。当重放覆盖了早期事实时，遗忘率从不使用重放时的50%至94%降至使用重放时的4%至18%，这一结果在我们测试的从7B到397B混合专家模型的每个基础模型上都成立（在这些实验中，重放逐字重复第一阶段训练的数据行）。在一个测试工具上，通过未见过的模板从存储库当前事实渲染出的数据行，将遗忘率控制在预注册的5个百分点范围内，与保留行重放的效果相当（5.0%对比3.1%），并且仅在4%的已更改事实上返回旧值，而当被取代的行仍留在重放中时，这一比例为26%。学习变化则被证明更难。对于重命名的API，省略旧的……（原文摘要在此处截断）

    arXiv:2612.51103v1 Announce Type: cross  Abstract: A deployed language model stays fixed, whereas the libraries and facts it was trained on continue to change. We ask what continued training from a store of versioned facts must contain for a model to retain prior knowledge, to learn that a fact has changed, and to apply the change. In our tests, retaining prior knowledge was the most tractable requirement. When replay covered the earlier facts, forgetting fell from 50 to 94% without replay to 4 to 18% with it, on every base we tried from 7B to a 397B mixture-of-experts model (in these runs replay repeats the phase-1 training rows verbatim). On one instrument, rows rendered from the store's current facts through unseen templates held forgetting within a pre-registered 5-point margin of kept-row replay (5.0% against 3.1%) and returned the old value on 4% of changed facts against 26% when superseded rows stayed in replay. Learning a change proved harder. For renamed APIs, omitting the old
    
[^9]: 脚手架压缩，而非潜空间组合：可变循环Transformer上的受控GRPO Token压缩

    Scaffolding Compression, Not Latent Composition: Controlled GRPO Token Squeezing on a Variable-Loop Transformer

    [https://arxiv.org/abs/2612.51096](https://arxiv.org/abs/2612.51096)

    受控GRPO实验表明，长度惩罚强化学习对多循环Transformer的作用是压缩思维链文本这一“脚手架”，而非将推理真正迁移到隐藏循环中实现潜空间组合——压缩后的多循环模型比同样压缩的单循环模型少用30-37%的token，并在严格的token预算下保持高准确率。

    

    可变循环Transformer通过在每个token上重复循环层块L次来垂直地消耗测试时计算，而非通过更长的思维链轨迹水平地消耗。人们或许会预期，带长度惩罚的强化学习会促使多循环模型将序列推理从文本转移到隐藏循环中。我在TML-d24-varloop-research（Thinking Machines Lab的26.4B MoE模型，含12个循环核心层）上进行受控GRPO来检验这一假设，固定基础权重、提示、LoRA布局与随机种子，在程序化生成的d跳有向指针追踪任务上进行实验（d∈{2,4,6,8,12,16}）。比较无约束的L=3（R0）、预算受压的L=1（R1）和同样受压的L=3（R2）：R2在各深度下比R1少用30-37%的token（d=12时为93.9 vs. 148.5；在未见过的d=16时为129.8 vs. 185.5），同时在320-token上限下保持95.8-100%的准确率，而R0在该上限下被截断（d=12时仅12.5%，d=16时为0%）。在测试时将R2从L=3降至L=1重新评估……（原文摘要在此处被截断）

    arXiv:2612.51096v1 Announce Type: new  Abstract: Variable-loop transformers spend test-time compute vertically by repeating a recurrent layer block L times per token, rather than horizontally via longer Chain-of-Thought (CoT) traces. One might expect length-penalized reinforcement learning (RL) to push multi-loop models (L>1) to shift sequential reasoning from text into hidden loops. I test this via controlled GRPO on TML-d24-varloop-research (Thinking Machines Lab's 26.4B MoE model with 12 looped core layers), fixing base weights, prompts, LoRA layout, and seed on procedurally generated d-hop directed pointer chasing (d in {2,4,6,8,12,16}). Comparing unconstrained L=3 (R0), budget-squeezed L=1 (R1), and identically squeezed L=3 (R2), R2 uses 30-37% fewer tokens than R1 across depths (93.9 vs. 148.5 at d=12; 129.8 vs. 185.5 at unseen d=16) while holding 95.8-100% accuracy under a 320-token cap where R0 truncates (12.5% at d=12, 0% at d=16). Reducing R2 from L=3 to L=1 at test time re-e
    
[^10]: 理解高效大语言模型推理的原理与技术

    Understanding the Principles and Techniques of Efficient LLM Inference

    [https://arxiv.org/abs/2612.51084](https://arxiv.org/abs/2612.51084)

    本文系统分析了计算与内存流量对CPU、GPU及异构系统上LLM推理的影响，建立了预填充与解码阶段之间处理器切换的交接阈值理论，并刻画了输出长度预测误差和吞吐量不确定性下策略保持最优的条件。

    

    在同一部手机上，语言模型在GPU上处理提示词更快，而在CPU上生成后续token更快。在服务器上，批大小提供了一种在总体吞吐量和单个用户响应速度之间取得平衡的方法。我们分析了计算和内存流量如何在CPU、GPU和异构系统上塑造大语言模型（LLM）推理。我们的分析建立了一个交接阈值，当低于该阈值时，在预填充和解码阶段之间切换处理器可以降低端到端延迟。对于固定的输出长度以及随提示长度线性增长的交接延迟，我们确定了有利于切换的提示长度范围。我们进一步界定了由输出长度预测误差导致的额外延迟，并刻画了所选执行策略何时保持最优。为了评估这些决策对吞吐量不确定性的敏感性，我们在有界变化下推导出了最坏情况的交接阈值。

    arXiv:2612.51084v1 Announce Type: cross  Abstract: On the same phone, a language model can process a prompt faster on the GPU and generate subsequent tokens faster on the CPU. On a server, batch size offers a way to balance aggregate throughput and responsiveness for individual users. We analyze how computation and memory traffic shape large language model (LLM) inference on CPUs, GPUs, and heterogeneous systems. Our analysis establishes a handoff threshold below which switching processors between prefill and decoding reduces end-to-end latency. For a fixed output length and a handoff delay that grows linearly with prompt length, we identify the range of prompt lengths that favor switching. We further bound the additional latency due to output length prediction errors and characterize when the selected execution strategy remains optimal. To assess the sensitivity of these decisions to throughput uncertainty, we derive a worst-case handoff threshold under bounded variations. Applying th
    
[^11]: ARM-FAT：针对对抗攻击的自适应顶点混合联邦对抗训练

    ARM-FAT: Adaptive veRtex Mixup Federated Adversarial Training Against Adversarial Attacks

    [https://arxiv.org/abs/2612.51060](https://arxiv.org/abs/2612.51060)

    提出ARM-FAT防御机制，在AVmixup算法基础上融合干净数据表示损失、鲁棒性表示损失以及由基于余弦相似度的自适应系数动态缩放的AVmixup损失，有效提升联邦学习系统抵御对抗攻击的能力。

    

    对数据隐私的日益关注推动了联邦学习（FL）成为领先的分布式机器学习范式，消除了对集中式数据池的需求。然而，联邦学习系统的分布式和异构特性带来了关键的安全漏洞，尤其是使其极易受到对抗攻击。为应对这些威胁，本研究提出了一种名为自适应顶点混合联邦对抗训练（ARM-FAT）的新型防御机制。该方法在AVmixup算法的基础上，将干净数据表示损失和鲁棒性表示损失与AVmixup损失项相结合，其中AVmixup损失项通过基于余弦相似度的自适应系数进行动态缩放。为验证其有效性，ARM-FAT在多个数据集（MNIST、Fashion-MNIST、CIFAR-10、CIFAR-100）上与最先进的对抗训练方法进行了广泛评估，并在各种（评估条件下……）

    arXiv:2612.51060v1 Announce Type: new  Abstract: The growing concerns regarding data privacy have propelled Federated Learning (FL) as a leading distributed machine learning paradigm, eliminating the need for centralized data pools. However, the distributed and heterogeneous nature of FL systems introduces critical security vulnerabilities, particularly rendering them highly susceptible to adversarial attacks. To address these threats, this study proposes a novel defense mechanism named Adaptive veRtex Mixup Federated Adversarial Training (ARM-FAT). Building upon the AVmixup algorithm, the proposed ARM-FAT method integrates a clean data representation loss and a robustness representation loss with an AVmixup loss term that is dynamically scaled by an adaptive coefficient based on cosine similarity. To validate its efficacy, ARM-FAT is extensively evaluated against state-of-the-art adversarial training methods across multiple datasets (MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100), various
    
[^12]: 对抗古德哈特定律：衡量AI的泛化惊讶度

    Fighting Goodhart's Law: Measuring Generalization Surprise in AI

    [https://arxiv.org/abs/2612.51058](https://arxiv.org/abs/2612.51058)

    提出泛化惊讶度指标，衡量AI系统在新问题上的表现与人们基于已有评估结果的预期之间的差距，从而识别真正泛化能力强的系统、惩罚无法泛化的虚高性能，并发现令人惊讶的失败。

    

    AI评估塑造着用户、研究人员和政策制定者对AI系统的期望，然而评估文献往往忽视了对AI系统难以预测的泛化能力的评估。为了解决这一问题，我们提出了“泛化惊讶度”这一指标，用于在已有评估结果的基础上，近似衡量人们对AI系统在新问题上的表现会感到多么惊讶。利用人类期望模型，我们在包含81个多样化基准的新测试套件GeneralBench上评估了五个AI系统家族，并展示了该指标的有用特性。首先，泛化惊讶度可以识别出泛化能力更强的AI系统，即使它们在标准基准分数上看起来难以区分。其次，我们的指标可以惩罚无法泛化的虚高性能（例如奖励作弊、对测试集过拟合）。第三，泛化惊讶度提供了一种可扩展的方法来识别令人惊讶的失败情况。

    arXiv:2612.51058v1 Announce Type: new  Abstract: AI evaluation shapes users', researchers', and policymakers' expectations of AI systems, yet the evaluation literature often overlooks evaluating AI systems' difficult-to-predict generalization. To address this, we introduce generalization surprise, a metric approximating how surprised people would be by an AI system's performance on a new problem, given reported evaluation results. Using a model of human expectations, we evaluate five families of AI systems on a new suite of 81 diverse benchmarks, GeneralBench, and demonstrate our metric's useful properties. First, generalization surprise can identify AI systems that generalize better than others, even if they appear indistinguishable based on standard benchmark scores. Second, our metric can penalize inflated performance that cannot generalize (e.g., reward hacking, overfitting to the test set). Third, generalization surprise provides a scalable approach to identifying surprising failu
    
[^13]: 循环拓扑变换：具备完备性的几何手性表示

    Circular Topological Transforms: Geometric Chirality with Completeness

    [https://arxiv.org/abs/2612.51048](https://arxiv.org/abs/2612.51048)

    本文提出循环拓扑变换（CIRCUiT），将持续同调变换等单射方向变换转化为同时具备SE(n)-完备性与手性感知性的几何表示方法。

    

    诸如点云、三维形状和分子构象等几何图需要同时满足以下两种性质的表示：（1）SE(n)-完备性，即当且仅当两个表示仅相差平移和旋转时它们才一致；（2）手性感知性，即不同的几何形状及其镜像保持可区分。现有方法无法在大规模下同时提供这两种性质。许多SE(n)-不变的几何网络受几何Weisfeiler–Leman表达能力的限制，仅能局部捕捉手性；而流行的拓扑方向变换（如持续同调变换PHT）虽然是单射的（能够区分任意形状），但因此并不满足SE(n)-完备性。在本工作中，我们提出了循环拓扑变换（CIRCUiT），这是一种具有原则性的方法，能够将可容许的单射方向变换（如PHT）转变为同时具备SE(n)-完备性和手性感知性的几何表示。

    arXiv:2612.51048v1 Announce Type: cross  Abstract: Geometric graphs such as point clouds, 3D shapes, and molecular conformations require representations that are both (1) \emph{$\operatorname{SE}(n)$-complete}, that representations agree if and only if they differ only by translations and rotations, and (2) \emph{chirality-aware}, that distinct geometries and their mirror images remain distinguishable. Existing approaches do not provide both properties at scale. Many $\operatorname{SE}(n)$-invariant geometric networks are limited by geometric Weisfeiler--Leman expressivity and capture chirality only locally, while popular topological directional transforms, such as the persistent homology transform (PHT), are injective (can distinguish any shape), but therefore not $\operatorname{SE}(n)$-complete. In this work, we propose \emph{Circular Topological Transforms} (CIRCUiT), a principled methodology that turns admissible injective directional transforms such as the PHT to be both $\operato
    
[^14]: 基于电子健康记录数据的高性能且可迁移的冠心病风险模型

    Performant and transportable risk models for coronary heart disease from EHR data

    [https://arxiv.org/abs/2612.51038](https://arxiv.org/abs/2612.51038)

    本文提出CODET冠心病风险评分，通过放宽专家约束、扩展EHR输入特征并采用基于SetTransformer++的深度生存分析，构建了性能更优且可迁移的冠心病风险预测模型。

    

    临床指南推荐使用风险评分来指导冠心病（CHD）的预防性治疗。目前构建风险评分的方法——曾产生出Framingham、PCE以及近期的PREVENT等广泛使用的评分——依赖于专家对评分的输入特征集合和所估计的生存曲线施加约束。这些约束排除了具有信息量的特征，并且在基本假设不成立时可能限制模型性能。我们提出了基于Transformer的冠心病风险评估（COronary heart Disease risk Evaluation with Transformers，CODET），这是一个通过放宽专家施加的约束而构建的评分。CODET使用了扩展的输入空间，其中包含在典型医患交互中可从电子健康记录（EHR）中获得的特征，从而避免了额外的筛查负担。CODET采用由SetTransformer++架构驱动的深度生存分析，放宽了以往冠心病风险评分所做出的分布假设。

    arXiv:2612.51038v1 Announce Type: new  Abstract: Clinical guidelines recommend risk scores to guide preventive care for coronary heart disease (CHD). The current approach for building risk scores, which produced widely used ones such as Framingham, PCE, and the recent PREVENT, relies on experts to impose constraints on the set of inputs to the score and the survival curve that is estimated. These constraints exclude informative features and may limit performance when the underlying assumptions do not hold. We introduce COronary heart Disease risk Evaluation with Transformers (CODET), a score built by relaxing the expert-imposed constraints. CODET uses an expanded input space with features that are available in the electronic health record (EHR) from typical patient-provider interactions, which avoids additional screening burden. CODET uses deep survival analysis powered by the SetTransformer++ architecture, which relaxes the distributional assumptions made by previous CHD risk scores. 
    
[^15]: ARISA：基于多模态的无人机LiDAR点云语义分割自适应残差图像采样架构

    ARISA: Adaptive Residual Image Sampling Architecture for UAV LiDAR Point Cloud Semantic Segmentation Using Multimodality

    [https://arxiv.org/abs/2612.51029](https://arxiv.org/abs/2612.51029)

    ARISA通过让初始融合特征预测有界偏移量进行第二次图像采样，并以标量加权残差更新整合新特征，有效解决了无人机LiDAR与RGB影像融合中类间边界和遮挡处的点-表面错配问题，以轻量级架构实现了优异的点云语义分割性能。

    

    无人机激光雷达（LiDAR）及其同步配准的RGB影像分别提供几何结构和互补的外观信息。点级融合通常在度量空间中通过一次标定投影对图像进行采样，但这种融合方式在类间边界和遮挡区域附近可能将点错误配准到相邻表面上。我们提出了一种用于LiDAR点云分割的自适应残差图像采样架构ARISA，其中初始融合的RGB图像-LiDAR点多模态特征会预测一个有界偏移量，用于从共享图像特征图进行第二次双线性采样。通过标量加权的残差更新来整合新特征，无需再次运行图像编码器。ARISA是一个轻量级模型，在UAVScenes数据集上取得了0.784的前景mIoU，在模拟的SynDrone数据集上取得了0.705的前景mIoU。测试时干预实验和边界距离分析表明，ARISA在语义边界附近最具判别性地利用其点级偏移量。

    arXiv:2612.51029v1 Announce Type: cross  Abstract: UAV LiDAR and its co-registered RGB imagery provide geometric structure and complementary appearance cues, respectively. Point-level fusion usually samples the image at one calibrated projection in metric space, but the fusion can misregister a point with an adjacent surface near inter-class boundaries and occlusions. We propose an Adaptive Residual Image-Sampling Architecture, ARISA, for LiDAR point cloud segmentation in which the initial fused RGB image--LiDAR point multimodal feature predicts a bounded offset for a second bilinear read from a shared image feature map. A scalar-weighted residual update integrates the new feature without another image-encoder pass. ARISA is a lightweight model that attains foreground mIoUs of 0.784 on UAVScenes and 0.705 on simulated SynDrone. Test-time interventions and boundary-distance analysis show that ARISA uses its point-specific offsets most discriminatively near semantic boundaries.
    
[^16]: 基于行为模型分歧的深度神经网络黑盒测试输入优先级排序

    Behavioral Model Disagreement for Black-Box Test Input Prioritization of Deep Neural Networks

    [https://arxiv.org/abs/2612.51015](https://arxiv.org/abs/2612.51015)

    提出了一种基于学习的黑盒测试方法LBT，仅利用被测模型的预测标签训练两个行为模型，通过模型间的行为分歧对测试输入进行优先级排序，在对抗攻击和自然损坏场景下均比同等访问权限的现有方法检测出更多故障。

    

    仅通过标签访问来测试深度神经网络（DNN）面临一个根本性挑战：可用的监督信号来自可能存在缺陷的模型本身。现有的测试输入优先级排序技术主要依赖模型内部结构或softmax概率，这限制了它们在受限访问条件下的适用性。我们提出了LBT，一种基于学习的测试方法，该方法利用未标记的种子输入和被测模型（MUT）的预测来训练两个行为模型，并根据测试输入与MUT预测标签的行为分歧程度对其进行优先级排序。我们在十个被测模型、五个数据集和87个候选集上评估了LBT，包括针对对抗性输入和自然损坏的独立研究。与11个同等访问权限的对比方法相比，LBT检测到的故障显著更多，尽管相对于最强对比方法的优势较为有限（故障检测率：攻击场景下为0.891对0.875，自然损坏场景下为0.864对0.839）。与十种gre……（原文摘要在此处被截断）

    arXiv:2612.51015v1 Announce Type: cross  Abstract: Testing deep neural networks (DNNs) with label-only access presents a fundamental challenge: the available supervision comes from the potentially faulty model itself. Existing test input prioritization techniques predominantly rely on model internals or softmax probabilities, limiting their applicability under restricted access. We present LBT, a learning-based testing approach that trains two behavioral models using unlabeled seed inputs and predictions of the model under test (MUT), ranking test inputs by their disagreement with the MUT's predicted label. We evaluate LBT across ten MUTs, five datasets, and 87 candidate sets, including held-out studies on adversarial inputs and natural corruptions. LBT detects significantly more faults than 11 equal-access comparators, although its advantage over the strongest comparator is modest (fault detection rate: 0.891 vs. 0.875 on attacks, 0.864 vs. 0.839 on corruptions). Compared with ten gre
    
[^17]: DeepSeg人工精选PDAC数据集（DHCP）：面向图像分割任务的人工精选基准数据集

    DeepSeg Human-Curated PDAC (DHCP): A Human-Curated Benchmark Dataset for Image Segmentation Tasks

    [https://arxiv.org/abs/2612.51005](https://arxiv.org/abs/2612.51005)

    该论文推出了首个针对胰腺导管腺癌（PDAC）组织学的大规模、多类别、专家人工精选的语义分割基准数据集DHCP，包含来自168名患者的223张全切片图像，以解决该领域高质量标注数据稀缺的问题。

    

    数字病理学有望通过对苏木精-伊红（H&E）染色的全切片图像（WSI）进行定量、可重复的组织结构表征，从而变革临床实践。然而，语义分割——许多下游分析中的关键步骤——的进展一直受到大规模、密集标注且经专家精心策划的数据集稀缺的限制。这一限制在胰腺导管腺癌（PDAC）中尤为突出，这是一种高度致命的癌症类型，对肿瘤结构的准确表征对于理解疾病进展以及指导临床工作流程和决策至关重要。我们推出了DeepSeg人工精选PDAC（DHCP），这是首个针对PDAC组织学的大规模、多类别、专家精选的分割数据集。DHCP包含来自168名患者的223张全切片图像，这些图像来自公开可用的CPTAC-PDA队列和一个新辅助治疗队列。

    arXiv:2612.51005v1 Announce Type: cross  Abstract: Digital pathology has the potential to transform clinical practice by enabling quantitative, reproducible characterization of tissue architecture from hematoxylin and eosin (H&E) stained whole-slide images (WSIs). However, progress in semantic segmentation -- a key step for many downstream analyses -- has been limited by the scarcity of large, densely annotated, and expertly curated datasets. This limitation is particularly acute in pancreatic ductal adenocarcinoma (PDAC), a highly lethal cancer type where accurate characterization of tumor architecture is critical for understanding disease progression and informing clinical workflows and decision-making. We introduce DeepSeg Human-Curated PDAC (DHCP), the first large-scale, multi-class, expert-curated segmentation dataset for PDAC histology. DHCP comprises 223 WSIs from 168 patients, drawn from the publicly available CPTAC-PDA cohort and a neoadjuvant-treated cohort, and is released a
    
[^18]: 预测何时有助于规划？语言智能体世界模型综述

    When Does Prediction Help Planning? A Survey of World Models for Language Agents

    [https://arxiv.org/abs/2612.51004](https://arxiv.org/abs/2612.51004)

    该综述通过对126项语言智能体世界模型研究和1431组成对比较的元分析发现，预测准确性与下游任务性能仅在75%的情况下一致，当预测差距较小时一致性更降至57%，表明预测保真度并不能可靠地指导世界模型的选择。

    

    语言智能体使用世界模型来预测动作的后果、进行规划并学习策略。然而，预测的保真度能在多大程度上可靠地指导模型选择，目前仍不明确。我们按照世界模型的构建方式、利用方式和应用领域，对126项研究进行了分类。我们考察了预测指标，并对来自41项研究的1,431组成对比较进行了探索性综合分析。在排除了恰好只有一个变体是该研究自身提出方法的配对后，我们发现：在26项研究中，预测保真度与下游性能偏好同一变体的比例，在未打平的比较中平均为75%（95%置信区间：66-84%）。当对所有符合条件的指标组合取平均时，平均一致性降至70%。对于预测差距低于十个百分点的情况，17项研究中的一致性仅为57%（95%置信区间：45-69%）。在对14项包含至少三个符合条件的变体的研究的单独分析中，选择预测得分最高的变体能够识别出最佳表……（原文摘要在此处截断）

    arXiv:2612.51004v1 Announce Type: cross  Abstract: Language agents use world models to anticipate the consequences of actions, plan, and learn policies. It remains unclear how reliably predictive fidelity guides model selection. We classify 126 studies by world model construction, utilization, and application domain. We examine prediction metrics and conduct an exploratory synthesis of 1,431 pairwise comparisons from 41 studies. After excluding pairs in which exactly one variant is the study's proposed method, we find that predictive fidelity and downstream performance favor the same variant in 75% of untied comparisons on average across 26 studies (95% CI: 66-84%). Mean concordance falls to 70% when averaged over eligible metric combinations. For prediction gaps below ten percentage points, it is 57% across 17 studies (95% CI: 45-69%). In a separate analysis of 14 studies with at least three eligible variants, selecting the variant with the best prediction score identifies the best-pe
    
[^19]: OmniPlex-RL：面向原生全模态智能体强化学习的上下文压缩

    OmniPlex-RL: Context Compaction for Native Omni-Modal Agentic Reinforcement Learning

    [https://arxiv.org/abs/2612.50992](https://arxiv.org/abs/2612.50992)

    提出OmniPlex-RL，一个通过单次rollout强化学习训练的原生全模态智能体，利用预填满前的分段上下文压缩、带媒体重开调用的全模态超图记忆和按模态移动批次基线，解决了窗口饱和、证据丢失与跨折信用分配三大难题，在十二个基准测试中取得领先。

    

    全模态智能体能够从文本语料库、知识库、长文档和音视频流中回答问题，以像素、页面、帧和声音的形式原生读取证据。现有方法通过主动感知和强化学习（RL）改进此类智能体的观察内容，并通过上下文压缩改进其保留内容，但在调用预算耗尽前的上下文窗口饱和、压缩导致的证据丢失以及跨折段间的信用分配方面仍面临挑战。为解决这些问题，我们提出了 OmniPlex-RL，一个由单次 rollout 强化学习训练的原生全模态智能体。它引入了分段机制，在上下文窗口填满之前压缩上下文；将每次观察连同重新打开其原始媒体的调用一起存储在全模态超图记忆中；并在按模态移动批次基线下，将每个分段作为独立样本进行训练。在十二个文本、多模态和全模态基准测试中（其中五个不参与训练），OmniPlex-RL 取得了领先的性能。

    arXiv:2612.50992v1 Announce Type: cross  Abstract: Omni-modal agents answer questions from text corpora, knowledge bases, long documents and audio-video streams, reading their evidence natively as pixels, pages, frames and sound. Existing methods improve what such agents look at with active perception and reinforcement learning (RL) and what they keep with context compaction, but still face challenges in window saturation before the call budget, evidence lost to compaction, and credit assignment across folds. To address these challenges, we propose OmniPlex-RL, a native omni-modal agent trained by single-rollout RL. It introduces segments that compact the context before the context window fills, stores each observation in an omni-modal hypergraph memory with the call that re-opens its raw media, and trains each segment as its own sample under a per-modality moving batch baseline. On twelve text, multimodal and omni-modal benchmarks, five of them held out of training, OmniPlex-RL leads 
    
[^20]: 神经空间编程：将自然语言编译为生物神经系统

    Neural Space Programming: Compiling Natural Language into Biological Neural System

    [https://arxiv.org/abs/2612.50985](https://arxiv.org/abs/2612.50985)

    该论文提出神经空间编程（NSP）框架，让大语言模型将自然语言行为描述直接“编译”成无需梯度训练就能完成气味学习、导航和六足行走的模拟生物神经回路，且这些稀疏回路在运行前即可被独立LLM审计并定位驱动行为的因果神经元与突触。

    

    我们提出了神经空间编程（NSP），其中前沿大型语言模型（LLM）将书面的行为描述转化为可独立运行的模拟生物神经系统。LLM为神经元和突触编写紧凑的连线代码，一次性编译为静态网络，该网络在仿真中自主运作。在无需梯度训练的情况下，前沿的GPT和Gemini模型合成了跨越气味学习、二维导航和六足行走任务的完整神经系统，平均任务准确率分别达到87.2%和75.7%。在相同的生物学约束下，梯度学习和强化学习尽管耗费了多个数量级以上的仿真量，平均准确率却仅有17.8%。NSP生成的稀疏神经回路可以在仿真运行之前进行审计：仅凭原始编译权重，一个独立的LLM就能在92.0%的通过测试的网络中精确定位驱动特定记忆和行为的神经元与突触，无需运行系统即可识别因果目标。（原文摘要在此处截断）

    arXiv:2612.50985v1 Announce Type: new  Abstract: We introduce Neural Space Programming (NSP), in which frontier large language models (LLMs) translate written behavioral descriptions into standalone simulated biological neural systems. The LLM writes compact wiring code for neurons and synapses, compiled once into a static network that acts independently in simulation. Without gradient training, frontier GPT and Gemini models synthesize complete neural systems across odor learning, 2D navigation, and six-legged walking, averaging 87.2% and 75.7% task accuracy. Under the same biological constraints, gradient and reinforcement learning average only 17.8% despite orders of magnitude more simulation. NSP produces sparse circuits that can be audited before simulation: from raw compiled weights alone, an independent LLM pinpoints which neurons and synapses drive specific memories and behaviors in 92.0% of passing networks, identifying causal targets without running the system. Because each b
    
[^21]: 学习的同时保留旧预测

    Learning While Preserving Old Predictions

    [https://arxiv.org/abs/2612.50977](https://arxiv.org/abs/2612.50977)

    该论文在相同权重位移下比较不同的权重更新空间对保留旧样本预测的影响，发现仅替换一个受保护样本就可能在数千次比较中反转最优更新空间的排序，并提供了理论界与数值检验方法来识别这些持续反转。

    

    模型在保留选定旧样本上的得分时，应该改变哪些权重？我们在相同权重位移下比较两种更新空间。在手写数字数据集上，将八个受保护图像中的一个替换掉，会在距离0.2处的8,960次比较中的2,337次反转最优新训练损失的排序。在所有反转中，两个获胜裕度中较小者的中位数为0.00257 nat，中位相对裕度为9.4%。对于线性更新空间、仿射得分和凸损失的情形，我们在整个区间上给出了增益差异的界。一个三行测试在[0.2, 1.0]区间上识别出1,676个持续反转，自适应数值检查将总数提高到2,011。这些比较共享40个拟合模型。在153次反转中，两个裕度在整个过程中均超过0.01 nat。这153次反转在五个距离上均在留出图像上保持交叉熵排序，但只有六次在每次比较中都保持严格的准确率优势。在Qwen3-8B上，对目标token对数概率的限制……（摘要原文在此处被截断）

    arXiv:2612.50977v1 Announce Type: new  Abstract: Which weights should a model change while preserving its scores on selected old examples? We compare two update spaces at equal weight displacement. On handwritten digits, replacing one of eight protected images reverses the optimal new training loss ranking in 2,337 of 8,960 comparisons at distance 0.2. Across reversals, the smaller of the two winning margins has median 0.00257 nat. The median relative margin is 9.4%. For linear update spaces, affine scores and convex loss we bound the gain difference throughout an interval. A three-line test identifies 1,676 persistent reversals over [0.2, 1.0]. Adaptive numerical checks raise the total to 2,011. The comparisons share 40 fitted models. In 153 reversals both margins exceed 0.01 nat throughout. All 153 retain the cross-entropy ordering on held-out images at five distances, but only six retain a strict accuracy advantage at every comparison. On Qwen3-8B, a limit on target-token log-probab
    
[^22]: Robust-RSI：面向递归自我改进的自主模型训练中的故障修复

    Robust-RSI: Fault Repair in Autonomous Model Training for Recursive Self-Improvement

    [https://arxiv.org/abs/2612.50976](https://arxiv.org/abs/2612.50976)

    提出了Robust-RSI基准，通过116个可执行训练环境发现：智能体在自主模型训练中的性能自我改进并不能可靠地带来对继承流水线中故障的自我修复。

    

    自主模型训练为递归自我改进（RSI）提供了一条富有前景的路径。当智能体训练出更强的模型时，其背后的训练流水线会成为后续轮次的基础，并将其中未被察觉的故障延续下去。针对模型性能的优化是否也会促使智能体修复其继承的训练流水线中的故障？我们提出了 Robust-RSI，这是一个由横跨四种后训练范式的 116 个可执行训练环境组成的基准。智能体在不知晓流水线是否存在故障或故障位于何处的情况下接管现有训练流水线。除模型性能之外，我们还独立追踪在整个优化过程中哪些故障被修复或被引入。在三个智能体系统上的实验表明，自我改进并不能可靠地带来自我纠错。在注入了十个故障的流水线上，将试验预算从零增加到十会使平均留出集得分提升 14.9 分，但降低了修复率（原文摘要在此处截断）。

    arXiv:2612.50976v1 Announce Type: new  Abstract: Autonomous model training offers a promising path toward recursive self-improvement (RSI). As agents train stronger models, the training pipelines behind them become the foundation for subsequent rounds, carrying forward any unnoticed faults. Does optimizing for model performance also lead agents to correct faults in the training pipelines they inherit? We introduce \textbf{Robust-RSI}, a benchmark comprising 116 executable training environments across four post-training paradigms. Agents take over existing training pipelines without knowing whether or where they contain faults. Alongside model performance, we independently track which faults are repaired or introduced throughout optimization. Across three agent systems, we find that self-improvement does not reliably lead to self-correction. On pipelines with ten injected faults, increasing the trial budget from zero to ten raises the mean held-out score by 14.9 points but lowers the re
    
[^23]: 推理验证中的决策边界与选择性风险

    Decision Boundaries and Selective Risk in Reasoning Verification

    [https://arxiv.org/abs/2612.50972](https://arxiv.org/abs/2612.50972)

    该研究从理论上证明，在推理验证器的风险-覆盖率优化中，对分数的重排序（而非阈值移动）是降低选择性风险和AURC的主导因素，在两个模型族上可解释79.5%–98.3%的AURC降低。

    

    推理验证器可能会自信地拒绝一个正确的证明，即使它将每个正确证明都排在所有有缺陷的证明之上。我们研究了在分数阈值附近延迟判定并信任两端尾部的策略。移动阈值会改变哪些判定出错，以及错误何时进入风险-覆盖率曲线。在平滑的贝叶斯交叉点处，该曲线下面积（AURC）所受的直接惩罚与位移成三次方关系。在更强的正则性条件下，只要两个尾部在加权贝叶斯误差上存在差异，重排序就会产生线性效应。在两个模型族上拟合结果验证器所观察到的AURC降低中，重排序贡献了79.5%–98.3%。与过程验证器的初步比较未发现足够大的AURC差距来判定胜负。在1,024条PRM800K轨迹上训练，使Gemma的最小步骤AUROC提升了+0.1402，Qwen提升了+0.0118。即便如此，拟合切割点仍能降低两个模型族的选择性风险。重排序贡献了大部分……

    arXiv:2612.50972v1 Announce Type: cross  Abstract: A reasoning verifier may confidently reject a correct proof even when it ranks every correct proof above every flawed one. We study policies that defer verdicts nearest a score threshold and trust both tails. Moving the threshold changes which verdicts are wrong and when errors enter the risk-coverage curve. At a smooth Bayes crossing, the direct penalty in area under this curve (AURC) is cubic in the displacement. Under stronger regularity, reordering has a linear effect whenever the two tails differ in weighted Bayes error. Reordering accounts for 79.5%--98.3% of the observed AURC reduction from fitting outcome verifiers on two model families. The initial comparison with process verifiers found no AURC gap large enough to declare a winner. Training on 1,024 PRM800K traces raises minimum-step AUROC by +0.1402 on Gemma and +0.0118 on Qwen. Even then, fitting the cut reduces selective risk in both families. Reordering accounts for most 
    
[^24]: 估计垂直下落式音乐游戏中的谱面难度：以osu!mania为例

    Estimating Chart Difficulty in Vertical Scrolling Rhythm Games: A Case Study of osu!mania

    [https://arxiv.org/abs/2612.50971](https://arxiv.org/abs/2612.50971)

    该研究提出了一种基于卷积网络与自注意力的osu!mania谱面难度评级模型，能够在谱面尚无任何玩家得分数据时预测其难度，其加权配对准确率达77.29%，显著优于现有方法Sunny（74.74%）和Columnist（71.41%）。

    

    arXiv:2612.50971v1 公告类型：新论文 摘要：在垂直下落式音乐游戏（VSRG）中，主要由高手游玩的高难度谱面，其平均得分可能反而高于较简单的谱面。那么，如何在新谱面尚未产生任何得分数据之前对其进行难度排序？我们通过比较同一玩家在相同180天期限内于两张谱面上取得的最佳准确率来研究osu!mania。基于这些比较，我们训练了一个带自注意力机制的卷积网络，根据谱面的音符序列和时间容差来评定谱面难度，并通过谱面特定的阈值来选择对每个评级有贡献的音符位置。对于四键谱面，我们在训练和校准时同时排除了账号与谱面集合（以避免数据泄露）。在来自4,266个账号的788,061次回溯性比较中，三网络集成模型达到了77.29%的加权配对准确率，相比之下Sunny为74.74%；在Columnist覆盖的787,673次比较中，集成模型达到77.29%，而Columnist为71.41%。在另一项独立验证研究中，我们从零开始训练模型……（原文摘要在此处截断）

    arXiv:2612.50971v1 Announce Type: new  Abstract: In vertical scrolling rhythm games (VSRGs), a difficult chart played mostly by experts may have a higher mean score than an easier chart. How can we rank new charts before they attract any scores? We study osu!mania by comparing the best accuracies attained by the same player on two charts in the same 180-day period. From these comparisons we train a convolutional network with self-attention to rate charts from their note sequences and timing tolerances. A chart-specific threshold selects the positions that contribute to each rating. For four-key charts we withhold both accounts and chart sets from training and calibration. On 788,061 retrospective comparisons from 4,266 accounts, a three-network ensemble achieves 77.29\% weighted pair accuracy, compared with 74.74\% for Sunny. On the 787,673 comparisons covered by Columnist, the ensemble achieves 77.29\% and Columnist 71.41\%. In a separate validation study we train the model from scrat
    
[^25]: 多项式时间内学习线性回归混合模型

    Learning Mixtures of Linear Regressions in Polynomial Time

    [https://arxiv.org/abs/2612.50967](https://arxiv.org/abs/2612.50967)

    本文提出了一种样本量和计算复杂度均与噪声标准差 σ 无关的多项式时间算法来学习 k 个线性回归的混合模型，解决了 Diakonikolas 和 Kane（FOCS 2025）提出的开放性问题。

    

    给定来自 k 个线性回归混合的样本，目标是在总变差距离下学习协变量与标签的联合分布。协变量服从 R^d 中的标准高斯分布，高斯噪声具有未知的共同标准差 σ≥0。我们给出了一种算法，以至少 9/10 的概率，使用 (dk/ε)^{O(1)} 个样本和实数算术运算，输出误差至多为 ε 的采样器。这消除了 Diakonikolas 和 Kane（FOCS 2025）的 poly(d,k)(1/ε)^{O(σ^{-2})} 样本界中对 σ 的依赖，解决了他们提出的开放性问题。他们的界假设 σ 是已知的，且斜率的范数至多为 1。拟合残差较小的样本可以将到目标斜率的距离缩小任意大的倍数；对于剩余的尺度，我们使用有界高斯权重和压缩的（方法）来估计高阶矩……

    arXiv:2612.50967v1 Announce Type: new  Abstract: Given samples from a mixture of $k$ linear regressions, the goal is to learn the joint distribution of covariates and labels in total variation distance. The covariates are standard Gaussian in $\mathbb{R}^d$, and the Gaussian noise has an unknown common standard deviation $\sigma\geq0$. We give an algorithm that, with probability at least $9/10$, outputs a sampler with error at most $\epsilon$ using $(dk/\epsilon)^{O(1)}$ samples and real-arithmetic operations. This removes the dependence on $\sigma$ from the $\mathrm{poly}(d,k)(1/\epsilon)^{O(\sigma^{-2})}$ sample bound of Diakonikolas and Kane (FOCS 2025), resolving their open question. Their bound assumes that $\sigma$ is known and that the slopes have norm at most one. Fitting examples with small residuals can reduce the distance to a target slope by an arbitrarily large factor. For the remaining scales we estimate high-order moments using a bounded Gaussian weight and compressed li
    
[^26]: Tangra：面向注意力-FFN分离式MoE服务的自适应双向激活压缩

    Tangra: Adaptive Bidirectional Activation Compression for Attention-FFN Disaggregated MoE Serving

    [https://arxiv.org/abs/2612.50965](https://arxiv.org/abs/2612.50965)

    Tangra针对注意力-FFN分离式MoE服务提出自适应双向激活压缩，通过双向边界编解码器Riptide和在线按步骤分桶的速率控制器，根据传输方向与服务步骤动态选择边界精度，从而降低通信延迟。

    

    注意力-FFN分离（AFD）通过将注意力和前馈网络（FFN）的执行分配到不同的GPU池上来服务混合专家（MoE）模型。在每一个MoE层中，激活值需要通过网络传输到FFN池，专家输出再返回。以往的大多数激活压缩方案要么只压缩前向路径，要么强制使用单一静态精度。这两种方法都无法实现延迟节省，原因有二：第一，前向和返回方向对量化误差的容忍度是不对称的；第二，边界负载大小在仅解码步骤和混合步骤之间的波动高达32倍。我们提出了Tangra，一种AFD服务系统，它能够针对每个方向和每个服务步骤动态选择边界精度。Tangra包含两个组件：Riptide，一个双向边界编解码器；以及一个在线的、按步骤分桶的速率控制器。Riptide可独立配置前向和返回方向的精度，并融合注意力侧编码……

    arXiv:2612.50965v1 Announce Type: cross  Abstract: Attention-FFN disaggregation (AFD) serves mixture-of-experts (MoE) models by partitioning attention and feed-forward network (FFN) execution onto separate GPU pools. In every MoE layer, activations traverse the network to the FFN pool, and expert outputs return. Most prior activation-compression schemes either compress only the forward path or enforce a single static precision. Both approaches forfeit latency savings for two reasons: first, the forward and return directions exhibit asymmetric tolerance to quantization error; second, boundary payload sizes fluctuate by up to 32$\times$ between decode-only steps and mixed steps. We present Tangra, an AFD serving system that dynamically selects boundary precision per direction and per serving step. Tangra comprises Riptide, a bidirectional boundary codec, and an online, step-bucketed rate controller. Riptide independently configures forward and return precisions, fuses attention-side enco
    
[^27]: 无声截断：超长输入抹除本地语言模型程序中的安全规则

    Cut without warning: long inputs erase safety rules in local language model programs

    [https://arxiv.org/abs/2612.50961](https://arxiv.org/abs/2612.50961)

    该论文首次系统性地揭示了 Ollama 等本地语言模型程序在输入超过上下文窗口时会无声截断系统提示词中的安全规则，导致小型模型违反安全规则的比率从 45% 飙升至 93%，构成严重的安全隐患。

    

    在本地运行语言模型的开发者通常将安全规则放在输入开头的系统提示词中。当输入长度超过上下文窗口时，一些程序会截去开头部分并照样回答。我们测试了六个本地程序如何处理超长提示词，并测量了这种截断对小型模型遵循规则的影响。在默认设置下，当单条消息过长时，Ollama 0.40.26 会无声地移除所有系统提示词规则（针对与其库下载形式相同打包方式的模型），KoboldCpp 1.127.1 也会无声地移除它们，而 llama.cpp、LM Studio、llama-cpp-python 和 vLLM 则会返回错误。在八个聊天模型（30亿至140亿参数）、十二条规则和真实文档的测试中，Ollama 的截断使规则违反率从 45% 升至 93%，上升了 48 个百分点（95% 区间为 33 至 63）。规则缺失解释了这一上升：在使用相同的保留文本并重新加入规则的情况下，模型仅在 35% 的情况下违反规则。无害的请求

    arXiv:2612.50961v1 Announce Type: cross  Abstract: Developers who run language models locally put their safety rules in the system prompt, at the start of the input. When the input is longer than the context window, some programs cut the start off and answer anyway. We test what six local programs do with an overlong prompt, and measure what the cut does to rule following in small models. With default settings, Ollama 0.40.26 silently removes every system-prompt rule when one message is too long, for models packaged like its library downloads. KoboldCpp 1.127.1 also removes them silently. llama.cpp, LM Studio, llama-cpp-python and vLLM return an error.   Across eight chat models (3 to 14 billion parameters), twelve rules and real documents, Ollama's cut raises the rate of broken rules from 45% to 93%, a rise of 48 points (95% interval 33 to 63). The missing rules explain the rise: with the same surviving text and the rules put back, models break them 35% of the time. Harmless requests 
    
[^28]: 波动性与随机性的不可辨识性：对探索行为及其解释的影响

    Non-Identifiability of Volatility and Stochasticity: Implications for Exploration and Its Interpretation

    [https://arxiv.org/abs/2612.50958](https://arxiv.org/abs/2612.50958)

    该论文揭示在非平稳赌博机问题中，奖励变化性在波动性与随机性之间的分解方式不可唯一辨识，而这一选择会改变后验的不确定性程度，进而显著影响汤普森采样与UCB等算法的探索行为及其解释。

    

    在经典的平稳赌博机模型中，每个臂的潜在均值随时间固定不变，奖励的联合分布唯一地确定了其分解为潜在均值和零均值噪声的方式。在高斯和伯努利非平稳赌博机中，相同的奖励过程可以存在一系列连续的分解方式，将奖励的变化性在波动性（潜在均值的变化）与随机性（围绕潜在均值的噪声）之间进行分配。我们证明，分解方式的选择会影响潜在均值变化的幅度和频率，以及其后验的方差和形状，而后验均值保持不变。在具有独立噪声的双臂高斯赌博机中，改变同一奖励过程的分解方式可以使汤普森采样（Thompson sampling）探索更多，而使置信上界（UCB）算法探索更少。在伯努利赌博机中，即使每个臂的噪声方差保持固定，分解方式的选择也可以改变……（原文摘要在此处被截断）

    arXiv:2612.50958v1 Announce Type: new  Abstract: In the classical stationary bandit model, where each arm's latent mean is fixed over time, the joint distribution of rewards uniquely determines their decomposition into latent means and zero-mean noise. In Gaussian and Bernoulli restless bandits, the same reward process can admit a continuum of decompositions that divide reward variability between volatility, changes in the latent mean, and stochasticity, the noise around it. We show that the choice of decomposition can affect how much and how often the latent mean changes, as well as the variance and shape of its posterior, while leaving its posterior mean unchanged. In two-armed Gaussian bandits with independent noise, changing the decomposition of the same reward process can make Thompson sampling explore more and an upper confidence bound (UCB) algorithm explore less. In Bernoulli bandits, even when each arm's noise variance is held fixed, the choice of decomposition can change the 
    
[^29]: 私有PAC学习的样本复杂度

    The Sample Complexity of Private PAC Learning

    [https://arxiv.org/abs/2612.50950](https://arxiv.org/abs/2612.50950)

    论文提出“稳定半径”这一新的假设类组合度量，精确刻画了近似差分隐私PAC学习的样本复杂度，从而解决了此前多项研究中的开放性问题。

    

    我们提出了稳定半径，这是一种针对假设类的新组合度量方法，能够精确刻画近似差分隐私PAC学习的样本复杂度。这一结果解决了包括Nissim等人（2026）在内的多项先前工作中提出的开放性问题。

    arXiv:2612.50950v1 Announce Type: new  Abstract: We propose stable radius a new combinatorial measure for hypothesis classes that exactly characterises the sample complexity of approximate differentially private PAC learning. This resolves an open question asked in several prior works including Nissim et al. (2026).
    
[^30]: LoFaR：理解RoPE并高效地将模型扩展到远超其训练长度的范围

    LoFaR: Understanding RoPE and Extending Models Far Beyond Their Training Length Efficiently

    [https://arxiv.org/abs/2612.50938](https://arxiv.org/abs/2612.50938)

    本文通过分析RoPE各频段在不同上下文距离下的实际作用，提出LoFaR位置编码方法，无需任何训练即可扩展基于RoPE的大语言模型的上下文窗口，同时降低内存和计算开销。

    

    旋转位置编码（RoPE）以跨越多个数量级的频率旋转查询和键嵌入的各个频段。在这项工作中，我们探讨RoPE中的所有频段是否总是必要的。针对每个频段和上下文距离，我们分析模型是利用它来跟踪位置或内容，还是完全不使用它。我们发现，对于远距离的token，高频和中频段可以被省略，而对于近距离的token，它们主要在注意力中提供静态的距离偏置。基于这些发现，我们提出了LoFaR（Low-Frequency Far-field RoPE，低频远场RoPE），这是一种位置编码方法，它移除了远距离token可舍弃的频段，以sink token为参考来校准注意力，并为远距离token假定一个固定距离。LoFaR无需任何训练即可扩展基于RoPE的大语言模型的上下文窗口，同时降低内存和计算开销。我们在六个具有不同训练上下文长度和架构的模型上评估了我们的方法。

    arXiv:2612.50938v1 Announce Type: new  Abstract: Rotary position embedding (RoPE) rotates bands of query and key embeddings at frequencies spanning several orders of magnitude. In this work, we ask whether all bands in RoPE are always necessary. For each band and context distance, we analyze whether a model uses it to keep track of position or content, or does not use it at all. We find that for distant tokens, high- and mid-frequency bands can be omitted, and for near tokens, they mainly provide a static distance bias in attention. Building on these findings, we propose LoFaR (Low-Frequency Far-field RoPE), a position encoding that removes the disposable bands for distant tokens, calibrates attention with the sink tokens as a reference, and assumes a fixed distance for distant tokens. LoFaR can extend the context window of RoPE-based LLMs without any training, while reducing memory and compute. We evaluate our approach on six models with different training context lengths and architec
    
[^31]: 驾驶世界模型中的反向动作效应

    Reversed Action Effects in Driving World Models

    [https://arxiv.org/abs/2612.50937](https://arxiv.org/abs/2612.50937)

    该论文揭示了驾驶世界模型可能以错误符号学习动作效应（即“反向动作效应”），例如预测更用力刹车反而会缩小与前方车辆的距离，这一现象在模拟器和多个真实驾驶数据集中均得到证实。

    

    驾驶世界模型通常在专家驾驶员的日志数据上进行训练，然后被用于估计其他动作的结果。我们证明，这样的模型可能会以错误的符号学习动作的效应，我们将其称为“反向动作效应”。当驾驶员接近前方车辆时会进行刹车，但单帧图像只能部分显示这种接近速度。因此，模型将速度的影响归因于动作本身，并预测更用力刹车会缩小与前车的距离。在高速公路模拟器中，单步学习到的效应是真实效应的-14倍。这种反向效应在真实录制的驾驶数据中同样存在：在九个数据集的回归实验中，以及在其中一个数据集上训练的世界模型中均得到了验证。在模拟器中，仅对动作添加噪声无法在单帧输入的情况下纠正符号错误，因为专家驾驶员也会对其自身引起的速度变化做出反应。仅依靠可见的运动信息同样不可靠，因为显示运动的输入……

    arXiv:2612.50937v1 Announce Type: new  Abstract: World models for driving are typically trained on logs of expert drivers, and are then used to estimate the outcome of other actions. We show that such a model can learn the effect of an action with the wrong sign, which we refer to as a reversed action effect. A driver brakes when closing in on the car ahead, but a single frame only partly shows this closing speed. The model therefore attributes the effect of the speed to the action, and predicts that braking harder reduces the gap to the car ahead. In a highway simulator, the learned effect after one step is -14 times the true effect. It is also reversed in recorded driving, for a regression on nine datasets and for world models trained on five of them. In the simulator, noise on the actions alone does not correct the sign with a single frame, since the expert also reacts to the changes in speed that it causes. Visible motion alone is not reliable either, since the inputs that show it 
    
[^32]: 从正则到奇异的模型迁移：冻结网络应接收哪些统计量？

    Regular-to-Singular Transfer of Statistical Models: Which Statistics Should a Frozen Network Receive?

    [https://arxiv.org/abs/2612.50934](https://arxiv.org/abs/2612.50934)

    该论文提出“正则到奇异迁移”框架，证明由源模型变异性与接收特征敏感性构造的少量汇总统计量在更新冻结网络时具有最优的最坏情况超额损失，并为单调非线性解码器情形给出实现指定预测的最小范数编辑方法。

    

    当一个统计模型在新数据上重新拟合时，它应当导出哪些少量数字，以便在不共享原始观测数据的情况下更新一个冻结的预训练网络？我们在预测空间中形式化这一问题——正则到奇异迁移（R2S），因为两个模型的参数不可直接比较。对于在共享无标签输入集合上的岭正则化线性更新，我们构造了 r 个汇总统计量，它们将源模型的变异性与接收方特征的敏感性相结合。我们证明，相对于使用全部支持点预测的更新，不存在任何连续的 r 个数字摘要能够取得更小的最坏情况超额损失。对于通过单调非线性解码器进行的更新，我们表明匹配每一个支持点预测可能使新输入上的预测无法确定，并推导出实现给定预测集合的最小范数编辑。在迁移至冻结 scGPT 特征的 RNA-蛋白质回归任务中，少于一半……（注：原文摘要至此被截断）

    arXiv:2612.50934v1 Announce Type: cross  Abstract: When a statistical model is refitted on new data, which few numbers should it export to update a frozen pretrained network without sharing raw observations? We formulate this problem, regular-to-singular transfer (R2S), in prediction space, because the parameters of the two models are not comparable. For a ridge-regularized linear update on a shared set of unlabeled inputs, we construct $r$ summary statistics that combine the variation of the source model with the sensitivity of the recipient features. We prove that no continuous $r$-number summary has a smaller worst-case excess loss relative to the update that uses every support prediction. For updates through a monotone nonlinear decoder, we show that matching every support prediction can leave predictions on new inputs undetermined, and we derive the minimum-norm edit that attains a given set of them. In RNA-protein regressions transferred into frozen scGPT features, fewer than hal
    
[^33]: 攻击污染的流量历史对无监督物联网入侵检测的影响

    Impact of Attack-Contaminated Traffic History on Unsupervised IoT Intrusion Detection

    [https://arxiv.org/abs/2612.50930](https://arxiv.org/abs/2612.50930)

    本文揭示了被感染设备中攻击流量会污染无监督IoT入侵检测器所依赖的流量历史，导致AUROC从0.694显著降至0.398，并提出无上下文准入（CFA）规则——仅在流量无历史时也表现为良性时才存入历史——从而消除这一性能损失。

    

    面向物联网的无监督入侵检测器通常利用设备的近期流量历史来评估新流量。在被感染的设备中，攻击流量会污染这一历史记录。本文研究了这种污染的影响，并提出了一种无上下文准入规则，该规则仅在不依赖历史的情况下看起来是良性的流量才被存储。在IoT-23数据集的14个保留捕获数据上，被污染的历史使流量匹配检测器的平均ROC曲线下面积（AUROC）从无历史时的0.694降至0.398，而CFA消除了这一损失。在CTU-SME-11的九个设备上进行的预先设定假设的测试证实，先前的攻击流量会掩盖后续的攻击流量，与无攻击历史相比AUROC损失为0.144（在IoT-23上为0.287）。然而，该测试既未能证实与无历史情况相比的性能损失，也未能证实CFA的收益。因此，带历史和不带历史的检测器应当在被感染的设备上进行比较评估。

    arXiv:2612.50930v1 Announce Type: cross  Abstract: Unsupervised intrusion detectors for the Internet of Things (IoT) often use the recent traffic history of a device to evaluate a new flow. In an infected device, attack flows contaminate this history. In this paper, we investigate the impact of this contamination and propose a context-free admission (CFA) rule, which stores a flow only if it looks benign without using the history. On 14 held-out captures of IoT-23, the contaminated history reduces the mean area under the ROC curve (AUROC) of a flow-matching detector from 0.694 without history to 0.398, and CFA removes this loss. A test on nine devices of CTU-SME-11, with hypotheses fixed in advance, confirms that previous attack flows hide later ones, with an AUROC loss of 0.144 compared with attack-free history (0.287 on IoT-23). However, it confirms neither the loss compared with no history nor the benefit of CFA. Hence, detectors with and without history should be compared on infect
    
[^34]: 预测短预算推理准确率：网格化伪影、外推极限与读取敏感性

    Forecasting Short-Budget Reasoning Accuracy: Grid Artifacts, Extrapolation Limits, and Readout Sensitivity

    [https://arxiv.org/abs/2612.50924](https://arxiv.org/abs/2612.50924)

    该论文证明仅用四个短预算锚点即可拟合曲线以预测推理准确率，但外推能力存在极限，且读取方式（如强制作答、沙箱对自测的处理）对测得的预算增益影响巨大，甚至可使增益正负号反转。

    

    早期测量能在多大程度上预测推理准确率？我们在 MATH 和 GSM8K 上评估了来自两个 Qwen 检查点的 48,000 条原生思考输出，每个任务 500 道题、3 个随机种子。在此设置下，仅用四个短预算锚点拟合时，S形曲线在 MATH 上优于平尾曲线，而 logit 拟合在 GSM8K 上给出最低的平均误差。我们在短前缀上拟合曲线，并在相同问题的更长前缀上检验其外推效果；同时在每个 token 上限下对相同的推理轨迹重新评分。在不做干预的情况下，将 token 上限从 4096 翻倍至 8192，可使严格准确率提升 22.3 至 29.8 个百分点。在 4096 上限下，关闭未完成的内容块并提示模型作答，相比无辅助读取可额外提升 33.5 至 65.0 个百分点。在 MBPP 上，仅仅改变沙箱对自测用例的处理方式，就能在完全相同的程序上使预算增益的正负号发生反转。

    arXiv:2612.50924v1 Announce Type: cross  Abstract: How far can early measurements predict reasoning accuracy? We evaluate 48,000 native thinking outputs from two Qwen checkpoints on MATH and GSM8K, with 500 questions per task and 3 seeds. With four short anchors in this setting, sigmoids outperform flat tails on MATH and logit gives the lowest mean error on GSM8K. We fit curves on short prefixes and test them on longer prefixes of the same questions. We rescore the same traces at each token cap. Without intervention, doubling the cap from 4096 to 8192 raises strict accuracy by 22.3 to 29.8 percentage points. At 4096, closing unfinished blocks and prompting for an answer adds 33.5 to 65.0 points over unassisted readout. On MBPP, changing how a sandbox treats self-tests reverses the sign of a budget gain on identical programs.
    
[^35]: 面向Transformer认证的锥规划

    Conic Programming for Transformer Certification

    [https://arxiv.org/abs/2612.50919](https://arxiv.org/abs/2612.50919)

    本文为任意深度Transformer的锥证书建立了精度理论，证明对整个网络的一次矩松弛（结合指数锥处理softmax的半定规划）的间隙在任意深度下对扰动半径均为二阶，从而能区分模型脆弱与验证器宽松。

    

    当从Transformer输出中读取的某个量在其输入的所有可容许扰动下都被证明是有界的，该Transformer即被视为已认证。现有的Transformer验证器逐算子地传播界值，并且无法说明所得界与最坏情况之间的差距有多大。因此，一次失败的认证无法区分究竟是模型本身脆弱，还是验证器过于宽松。本文为任意深度的Transformer（表示为由softmax、二次关系和归一化关系构成的网络）的锥证书建立了一套精度理论。我们证明：对整个网络进行一次矩松弛（即一个用指数锥处理softmax的半定规划），其在任意深度下对扰动半径的间隙都是二阶的。该间隙常数是由伴随灵敏度加权的局部缺陷之和，且等于半定规划在标称点处的取值，该取值对于每种区间方……

    arXiv:2612.50919v1 Announce Type: cross  Abstract: A transformer is certified when a quantity read from its output is provably bounded over all admissible perturbations of its inputs. Existing verifiers for transformers propagate bounds operation by operation and do not say how far the resulting bound on this quantity lies from the worst case. A failed certificate, therefore, cannot distinguish a fragile model from a loose verifier. This paper develops an accuracy theory for conic certificates of transformers of any depth, written as networks of softmax, quadratic and normalization relations. We prove that one moment relaxation of the whole network, a semidefinite program with exponential cones for the softmax, has a gap of second order in the perturbation radius through any depth. The constant of this gap is a sum of local defects weighted by adjoint sensitivities, and it equals the value of a semidefinite program at the nominal point, a value that is the same for every interval metho
    
[^36]: 邻域增长与差分隐私学习的样本复杂度

    Neighborhood Growth and the Sample Complexity of Differentially Private Learning

    [https://arxiv.org/abs/2612.50893](https://arxiv.org/abs/2612.50893)

    该论文提出了刻画可实现样本邻域增长的组合量 $k_*$，并证明差分隐私 PAC 学习（可实现与不可知两种情形）的样本复杂度恰为 $\Theta_p(k_*\log(1+k_*))$。

    

    我们通过统计可实现样本的邻域来刻画私有学习的代价。设 $k_*$ 为满足以下性质的正整数 $k$ 的上确界：存在某个由此类样本（共同长度 $m\ge1$ 的多重集）构成的有限非空集合 $S$，使得若某预测器在非空子集 $A\subseteq S$ 的合并记录上至多犯 $1/64$ 比例的错误，则通过改动 $A$ 中成员的至多 $\lfloor m/k\rfloor$ 条记录，即可到达 $S$ 中至少 $k|A|$ 个成员。对于非空域上任意非空的全二元概念类，$(1,n^{-p})$-差分隐私 PAC 学习的样本复杂度为 $\Theta_p(k_*\log(1+k_*))$（在固定的 $1<p<\infty$ 下）。该结果同时适用于可实现学习与不可知学习，其中错误率（相应地，超额错误）与失败概率均固定为 $1/10$。我们允许任意预测器，要求对所有输入满足替换隐私，并考虑具有可数支撑的总体分布。通过变化……（原文摘要在此截断）

    arXiv:2612.50893v1 Announce Type: new  Abstract: We characterize the cost of private learning by counting neighbors of realizable samples. Let $k_*$ be the supremum of the positive integers $k$ for which some finite nonempty set $S$ of such samples (multisets of a common length $m\ge1$) has the following property. If one predictor makes at most a $1/64$ fraction of errors on the pooled records of $\varnothing\ne A\subseteq S$, then changing at most $\lfloor m/k\rfloor$ records in members of $A$ reaches at least $k|A|$ members of $S$. For every nonempty class of total binary concepts on a nonempty domain, the sample complexity of $(1,n^{-p})$-differentially private PAC learning is $\Theta_p(k_*\log(1+k_*))$ for fixed $1<\infty$. This holds for both realizable and agnostic learning, with error (respectively, excess error) and failure probability fixed at $1/10$. We allow arbitrary predictors, require replacement privacy on all inputs and consider countably supported populations. Varying 
    
[^37]: CAPRE：基于反事实增强路径推理的时序知识图谱外推链接预测

    CAPRE: Counterfactual-Augmented Path-Based Reasoning for Extrapolative Link Prediction on Temporal Knowledge Graphs

    [https://arxiv.org/abs/2612.50890](https://arxiv.org/abs/2612.50890)

    提出CAPRE框架，通过基于路径的推理结合反事实负样本采样，实现时序知识图谱上具有泛化能力的外推链接预测。

    

    时序知识图谱具有巨大的应用潜力，然而针对其进行链接预测的现有方法仍存在诸多问题：基于历史的交互预测方法在远期时间步上性能下降，基于强化学习的路径推理算法难以应对过度压缩的邻居信息，更不用说时序嵌入表示无法在训练时间戳之外进行外推了。为了解决具有泛化能力和高效邻居处理能力的外推链接预测问题，我们提出了CAPRE（反事实增强的路径推理外推方法），这是一个建立在路径推理之上的方法论框架，在确保外推预测的同时，通过采样负反事实样本，帮助评分网络区分真正的正例路径与高度相似的负例路径。所提出的方法还展示了……

    arXiv:2612.50890v1 Announce Type: new  Abstract: Temporal knowledge graphs have tremendous potential for applications, yet the approaches taken to perform link prediction on them continue to suffer from either degrading performance at distant timesteps for history-based interaction forecasting methods or ineffectiveness against over-squashed neighbors for reinforcement learning-based path reasoning algorithms, let alone the temporal embeddings, which are incapable of extrapolation beyond training timestamps. As an effort to tackle the extrapolative link prediction with generalization capability and efficient neighborhood handling, we present CAPRE, or Counterfactual-Augmented Path-based Reasoning for Extrapolation, a methodological framework built upon path-based reasoning to ensure extrapolative prediction while also sampling negative counterfactuals to help the scoring network distinguish paths of true positives against highly similar negatives. The proposed method also demonstrates 
    
[^38]: GRC-DM：面向无信号交叉口的几何鲁棒冲突感知决策

    GRC-DM: Geometry-Robust Conflict-Aware Decision-Making for Unsignalized Intersections

    [https://arxiv.org/abs/2612.50878](https://arxiv.org/abs/2612.50878)

    本文提出GRC-DM框架，通过基于Frenet坐标系的冲突描述和自车条件交叉注意力构建排列不变的状态表示，使深度强化学习决策策略能够鲁棒地泛化到几何布局各异的无信号交叉口。

    

    用于网联自动驾驶车辆通过无信号交叉口的深度强化学习策略，在迁移到未见过的几何布局时往往表现不佳。原因之一在于这些策略学习的是从状态到动作的映射，而基于笛卡尔坐标的车辆位置状态会随交叉口布局的变化而改变。此外，当将周围车辆的状态拼接在一起时，以不同的顺序列出相同的车辆也可能改变决策结果。为解决这两个问题，本文提出了几何鲁棒冲突感知决策，这是一个具有三阶段状态表示的单智能体框架。首先，每个潜在冲突通过自车与邻车到其共享冲突点的Frenet（基于路径的）距离、二者的速度以及运动意图来描述。随后，选择最相关的邻近车辆，并通过自车条件下的交叉注意力机制将其聚合为排列不变的状态表示（原文摘要到此截断）。

    arXiv:2612.50878v1 Announce Type: cross  Abstract: Deep reinforcement learning policies for connected and automated vehicles navigating unsignalized intersections often transfer poorly to unseen geometries. One reason is that they learn to map a state to an action, and states based on Cartesian vehicle positions can change with the intersection layout. Moreover, when the states of the surrounding vehicles are concatenated, listing the same vehicles in a different order can change the decision. To address both problems, this pa- per proposes Geometry-Robust Conflict-Aware Decision-Making (GRC-DM), a single-agent framework with a three-stage state representation. First, each potential conflict is described by the Frenet (path-based) distances of the ego vehicle and a neighbor to their shared conflict point, their velocities, and their move- ment intentions. The most relevant neighbors are then selected and aggregated through ego-conditioned cross-attention into a permutation-invariant st
    
[^39]: Splice：视觉-语言模型共享感知，而非推理

    Splice: Vision-Language Models Share Perception, Not Reasoning

    [https://arxiv.org/abs/2612.50862](https://arxiv.org/abs/2612.50862)

    Splice揭示视觉-语言模型之间共享感知表征但无法共享推理计算，据此提出仅将源模型前三分之一层的隐藏状态经线性映射注入目标模型并让目标自主完成后续推理的方法，使8B目标模型在视频问答上保留79-97%的观看视频性能增益，且一个2B源模型可同时服务四个目标模型。

    

    arXiv:2612.50862v1 公告类型：cross。摘要：独立训练的视觉-语言模型（VLMs）最终会以相似的方式表征世界，但相似性并不能说明一个模型能否延续另一个模型已经开始的计算。我们仅通过闭式线性映射在视频问答任务上测试了这一点：源VLM观看视频，而来自另一个模型家族的冻结目标模型在不看到任何像素的情况下进行回答。目标模型在其网络深度的前三分之一范围内的任意位置都能接受源模型的隐藏状态，但在接下来的三分之一部分——即它将各视频帧相互关联起来的阶段——则必须由它自己完成计算。因此，Splice在源模型运行到其三分之一层后将其停止，将一个隐藏状态映射到目标模型中，并让目标模型完成剩余的全部计算。使用Splice并结合来自四个模型家族的源模型，一个8B的目标模型在VSI-Bench和RoboMME上保留了其自身观看视频时所获得性能增益的79-97%；而先前的闭式方法（逐层传输其键值缓存）仅能保留34-72%。一个2B的源模型即可服务四个目标模型。

    arXiv:2612.50862v1 Announce Type: cross  Abstract: Independently trained vision-language models (VLMs) come to represent the world alike, but similarity does not say whether one model can continue a computation that another has begun. We test this on video question answering with closed-form linear maps alone: a source VLM watches the video, and a frozen target from another family answers without seeing a pixel. A target accepts the source's hidden state anywhere in the first third of its depth, but the third that follows, where it relates the frames to one another, it has to compute for itself. Splice therefore stops the source after a third of its layers, maps one hidden state into the target, and lets the target run the rest. With Splice and sources from four families, an 8B target keeps 79-97% of the gain it gets from watching the video itself on VSI-Bench and RoboMME; prior closed-form transfer of its key-value cache, layer by layer, keeps 34-72%. One 2B source serves four targets
    
[^40]: 用于密集视频字幕生成的多轮层级策略与共识蒸馏

    Multi-Turn Hierarchical Policies with Consensus Distillation for Dense Video Captioning

    [https://arxiv.org/abs/2612.50856](https://arxiv.org/abs/2612.50856)

    该论文提出HiCoD，一种由规划器与执行器组成的多轮层级强化学习框架，并通过跨层级共识蒸馏选择应进入计划的步骤，在YouCook2和ViTT上实现了密集视频字幕生成与定位性能的提升。

    

    密集视频字幕生成需要决定描述哪些事件、事件何时发生以及如何描述它们，而序列级别的奖励对于应该强化哪些决策几乎没有提供指导。我们提出HiCoD，一种层级结构，其中规划器将每一步指定为语言子目标，执行器负责对该子目标进行定位和描述。为了训练这两种策略，我们开发了一种多轮层级强化学习算法，该算法估计每个子目标、时间区间和字幕如何改变预期的最终得分。即使是高得分的一次执行也可能遗漏其他执行所捕捉到的步骤。为此，我们提出跨层级共识蒸馏，利用执行器在各次执行中预测之间的一致性来指导哪些步骤进入计划。由此产生的子目标序列和带时间戳的字幕用于训练两种策略。在YouCook2和ViTT数据集上，HiCoD使用两种骨干网络在字幕生成和定位任务上超越了现有方法。

    arXiv:2612.50856v1 Announce Type: cross  Abstract: Dense video captioning requires deciding which events to describe, when they occur, and how to describe them. A sequence-level reward gives little guidance on which decisions to reinforce. We present HiCoD, a hierarchy in which a planner specifies each step as a language subgoal and an executor locates and describes it. To train both policies, we develop a multi-turn hierarchical reinforcement learning algorithm that estimates how each subgoal, interval, and caption changes the expected final score. Even a high-scoring rollout can miss steps that others capture. We propose cross-level consensus distillation, in which agreement among the executor's predictions across rollouts guides which steps enter the plan. The resulting sequence of subgoals and timestamped captions trains both policies. On YouCook2 and ViTT, HiCoD surpasses existing methods in captioning and localization with two backbones.
    
[^41]: 低精度快速矩阵乘法的度量

    The Gauge of Low-Precision Fast Matrix Multiplication

    [https://arxiv.org/abs/2612.50850](https://arxiv.org/abs/2612.50850)

    提出一种在低精度（FP8）下安全使用快速矩阵乘法的方法：通过混合前逐行归一化并事后恢复尺度来消除块相加的尺寸失配舍入误差，同时离线校准各层混合系数以进一步降低量化误差，且运行时开销可忽略，从而加速 LLM 预填充。

    

    arXiv:2612.50850v1 公告类型：新 摘要：快速矩阵乘法可以通过在相乘之前先对矩阵块进行相加来加速 LLM 的预填充（prefill），用七次块乘法替代八次。每个输入行代表一个 token，因此在 FP8 中将大行与小行相加时，舍入会破坏小行的数值。在舍入误差模型下，我们证明了为什么这种误差会随尺寸不匹配程度而增长，以及为什么在整个矩阵上对平方误差取平均会掩盖这一问题。为了在保持乘法次数节省的同时修复这一误差，我们的方法首先在混合前对每一行进行归一化，之后再恢复其尺度，从而在不改变精确乘积的情况下消除尺寸失配。其次，由于等价的块混合公式在计算相同乘积时会产生不同的舍入误差，我们通过离线校准每一层的混合系数来进一步降低量化误差。通过将行缩放进行算子融合，并在具有相同输入的线性层之间共享输入变换，运行时开销可忽略不计。在八个 6B-（原文摘要在此处截断）

    arXiv:2612.50850v1 Announce Type: new  Abstract: Fast matrix multiplication can speed up LLM prefill by adding matrix blocks before multiplying, replacing eight block multiplications with seven. Each input row represents a token, so adding a large row to a small one in FP8 lets rounding corrupt the small row. Under a rounding-error model, we prove why this error grows with the size mismatch and why averaging squared error over the entire matrix hides it. To fix this error while keeping the multiplication savings, our method first normalizes each row before mixing and restores its scale afterward, removing the mismatch without changing the exact product. Second, because equivalent block-mixing formulas compute the same product with different rounding errors, we calibrate each layer's mixing coefficients offline to further reduce quantization error. Fusing row scaling and sharing input transforms across linear layers with the same input keeps runtime overhead negligible. Across eight 6B-
    
[^42]: 从日历日期到节假日相位：一种具有分层事件记忆的多门店销售预测Transformer模型

    From Calendar Dates to Holiday Phases: A Transformer With Hierarchical Event Memory for Multi-Store Sales Forecasting

    [https://arxiv.org/abs/2612.50841](https://arxiv.org/abs/2612.50841)

    该论文提出THEM架构，通过将四级因果事件相位记忆嵌入时间自注意力机制，并辅以多尺度深度卷积、覆盖掩码交叉注意力和分解残差校准，解决了农历节假日逐年漂移及门店间需求波动差异导致的多门店销售预测精度下降问题。

    

    多门店零售需求预测在移动的农历节假日和法定调休工作日期间会出现严重退化，此时需求高峰在公历日历上的位置逐年漂移，且在不同门店之间的波动幅度差异巨大。全局深度预测模型通常依赖固定的回看窗口和同期日历指标，导致其无法对齐跨年份的事件相位，也无法有选择地融合跨门店层级的历史轨迹。我们提出了分层事件记忆Transformer（THEM），这是一种可解释的概率多步预测架构，它将因果的四级事件相位记忆直接嵌入到时间自注意力机制中。THEM使用多尺度深度卷积来吸收小幅的日历偏移，使用覆盖掩码交叉注意力对检索到的本店及同类门店轨迹进行加权，并使用分解残差校准来生成不交叉的分位数预测。（原文摘要在此处截断，评估部分内容缺失）

    arXiv:2612.50841v1 Announce Type: new  Abstract: Multi-store retail demand forecasting degrades sharply during moving lunar holidays and statutory adjusted workdays, when demand surges shift across the solar calendar from year to year and vary widely in amplitude across stores. Global deep forecasting models typically rely on fixed lookback windows and contemporaneous calendar indicators, leaving them unable to align cross-year event phases or selectively combine historical trajectories across store hierarchies. We propose the Transformer With Hierarchical Event Memory (THEM), an interpretable probabilistic multi-horizon forecasting architecture that embeds a causal four-level event-phase memory directly into temporal self-attention. THEM uses multi-scale depthwise convolutions to absorb small calendar-shift offsets, coverage-masked cross-attention to weight retrieved store and peer trajectories, and decomposed residual calibration to generate non-crossing predictive quantiles. Evaluat
    
[^43]: DyCauStock：面向股票走势预测的联合因果结构发现与演化建模

    DyCauStock: Joint Causal Structure Discovery and Evolution Modeling for Stock Movement Prediction

    [https://arxiv.org/abs/2612.50828](https://arxiv.org/abs/2612.50828)

    DyCauStock提出联合因果结构发现与演化建模框架，通过局部联合因果发现模块识别股票间同期性与滞后性因果依赖并建模其动态演化，从而在抑制冗余关联的同时提升股票走势预测效果。

    

    股票走势预测仍然极具挑战性，其原因在于难以识别有意义的股票间依赖关系，且这些依赖关系本质上具有动态性和非平稳性。现有的关系感知方法通常使用预定义关系、成对相关性或高阶关联来构建股票间的关系结构。然而，这些方法可能引入冗余或虚假的连接，并且无法充分捕捉方向性股票间依赖关系的时间演化。为了解决这些局限性，我们提出了DyCauStock，这是一个用于股票走势预测中联合因果结构发现与演化建模的新型框架。具体而言，我们开发了一个局部联合因果发现模块，用于识别股票间的同期性和滞后性因果依赖，从而构建更具信息量的股票间结构，同时抑制冗余关联。此外，一个文本条件化的因果（摘要在此处截断，后续内容缺失）

    arXiv:2612.50828v1 Announce Type: new  Abstract: Stock movement prediction remains challenging due to the difficulty of identifying meaningful inter-stock dependencies and their inherently dynamic and non-stationary nature. Existing relation-aware methods commonly construct inter-stock relational structures using predefined relations, pairwise correlations, or higher-order associations. However, these approaches may introduce redundant or spurious connections and inadequately capture the temporal evolution of directional inter-stock dependencies. To address these limitations, we propose DyCauStock, a novel framework for joint causal structure discovery and evolution modeling in stock movement prediction. Specifically, a local joint causal discovery module is developed to identify contemporaneous and lag-dependent causal dependencies among stocks, thereby constructing more informative inter-stock structures while suppressing redundant associations. Furthermore, a text-conditioned causal
    
[^44]: GP-UCB在临界Matérn平滑度下的有界累积遗憾

    Bounded Cumulative Regret of GP-UCB at Critical Mat\'ern Smoothness

    [https://arxiv.org/abs/2612.50813](https://arxiv.org/abs/2612.50813)

    本文证明了在临界Matérn平滑度ν=d的无噪声优化中，GP-UCB的累积遗憾在无限运行中保持有界（至多为CB），并借助损失函数的局部多项式近似消除了传统界限中的对数因子。

    

    我们证明了高斯过程上置信界规则（GP-UCB）在临界Matérn平滑度 ν=d 下的无噪声优化中产生有界的累积遗憾。对于 [0,1]^d 上的固定核 k 及其再生核希尔伯特空间中半径为 B 的球内的目标函数，乘数为 B 的 GP-UCB 在无限次运行中产生的遗憾至多为 C_{d,k}B。这与仅首次查询即可达到的极小极大下界在常数因子内相匹配。将预测不确定性的常规界限逐次相加会得到对时间范围的对数依赖性。我们通过利用所有查询处的损失都是同一个非负函数的取值这一事实，消除了这一对数因子。该函数的局部多项式近似控制了跨空间尺度上的总损失。对于 d≥2，我们还展示了一个仿射目标函数，在其上使用相同核、固定零均值先验和零块金项的精确期望改进（Expected Improvement）算法能在有限时间内找到最大值，但……（原文摘要在此处截断）

    arXiv:2612.50813v1 Announce Type: new  Abstract: We prove that the Gaussian process upper confidence bound rule (GP-UCB) incurs bounded cumulative regret in noiseless optimization at the critical Mat\'ern smoothness $\nu=d$. For a fixed kernel $k$ on $[0,1]^d$ and objectives in the radius-$B$ ball of its reproducing kernel Hilbert space, GP-UCB with multiplier $B$ incurs at most $C_{d,k}B$ regret over an infinite run. This matches the minimax lower bound for the first query alone, up to a constant. Summing the usual bounds on prediction uncertainty gives a logarithmic dependence on the horizon. We remove this factor by exploiting the fact that the losses at all queries are values of a single nonnegative function. Local polynomial approximations of this function control the total loss across spatial scales. For $d\ge2$, we also exhibit an affine objective on which exact expected improvement with the same kernel, a fixed zero-mean prior and zero nugget finds the maximum in finite time ye
    
[^45]: 响应指纹：逆问题中学习先验的归因

    Response Fingerprints: Attributing Learned Priors in Inverse Problems

    [https://arxiv.org/abs/2612.50786](https://arxiv.org/abs/2612.50786)

    提出“响应指纹”方法，通过随机扰动测量并分析重建响应的频带能量谱，以闭式形式确定求解器的雅可比和正则化项曲率，从而在重建质量相同时归因识别求解器所学习到的先验。

    

    由于许多用于逆问题的学习先验能够产生同样好的重建结果，仅凭重建结果几乎无法判断它是哪个先验生成的。我们探讨求解器的行为在重建之外还能揭示哪些关于其学习先验的信息。我们研究求解器的响应，即当测量被随机扰动时其重建结果如何变化。对于结合最小二乘数据拟合与学习正则化项的求解器，我们证明：在小扰动情形下，当算子和扰动水平已知时，这些变化的协方差能够以闭式形式确定求解器的雅可比矩阵，并识别出正则化项在求解器可达子空间上的曲率。基于这一结果，我们提出了响应指纹，它通过频带内的中心化能量读取响应的噪声功率谱，并适用于任何可微分的求解器。在去噪、去模糊等任务中……

    arXiv:2612.50786v1 Announce Type: new  Abstract: Because many learned priors for inverse problems reconstruct equally well, the reconstruction alone reveals little about which prior produced it. We ask what the behavior of a solver reveals about its learned prior beyond the reconstruction. We study the response of a solver, namely how its reconstruction changes when the measurement is randomly perturbed. For solvers that combine a least-squares data fit with a learned regularizer, we prove that, for small perturbations and when the operator and the perturbation level are known, the covariance of these changes determines the Jacobian of the solver in closed form and identifies the curvature of the regularization term on the subspace that the solver can reach. Guided by this result, we introduce the response fingerprint, which reads the noise power spectrum of the response through centered energies in frequency bands and applies to any differentiable solver. Across denoising, deblurring,
    
[^46]: 带噪声标签的单遍学习中的样本-内存权衡

    Sample--Memory Tradeoffs for One-Pass Learning with Noisy Labels

    [https://arxiv.org/abs/2612.50783](https://arxiv.org/abs/2612.50783)

    该论文刻画了带标签噪声的单遍学习中最优的样本-内存权衡，给出了多项式函数学习所需内存的精确刻画，并据此解决了 Garg 等人 2021 年提出的噪声奇偶性猜想。

    

    我们研究从 $T$ 个独立均匀输入中进行单遍学习的问题。每个标签以概率 $1-\delta$ 被独立地替换为均匀随机标签。对于在 $\mathbb{F}_q^m$ 上次数至多为 $d$ 的 $2^n$ 个多项式函数中均匀选取的目标函数，最优内存为 $\Theta(n+(m-\log_q T)_+^{d+1})$ 比特，这一结果既适用于以至少 $2/3$ 的概率恢复目标函数，也适用于在 $(1/q,1)$ 中任意固定的期望干净精度下进行预测。这里 $q,d\ge2$ 固定，$\delta\ge\delta_0>0$，$T\ge Cn/\delta^2$（其中 $C$ 足够大），且 $\log T=o(n)$。对于任意 $0<\delta\le1$，当 $Cn/\delta^2\le T\le q^{(1-\varepsilon)m}$（其中 $0<\varepsilon<1$ 固定）时，两种代价均为 $\Theta_\varepsilon(mn/\delta^2)$。这些算法对每个目标函数都有效。我们还解决了 Garg、Kothari、Liu 和 Raz（2021）提出的噪声奇偶性猜想。对于均匀选取的 $n$ 比特奇偶函数，以及固定的（摘要在此处被截断）

    arXiv:2612.50783v1 Announce Type: new  Abstract: We study one-pass learning from $T$ independent uniform inputs. Each label is independently replaced by a uniform label with probability $1-\delta$. For a uniform target among the $2^n$ polynomial functions of degree at most $d$ on $\mathbb{F}_q^m$, the optimal memory is $\Theta(n+(m-\log_q T)_+^{d+1})$ bits, both for recovery with probability at least $2/3$ and for prediction at any fixed expected clean accuracy in $(1/q,1)$. Here $q,d\ge2$ are fixed, $\delta\ge\delta_0>0$, $T\ge Cn/\delta^2$ for sufficiently large $C$, and $\log T=o(n)$. For arbitrary $0<\delta\le1$, both costs are $\Theta_\varepsilon(mn/\delta^2)$ when $Cn/\delta^2\le T\le q^{(1-\varepsilon)m}$ for fixed $0<\varepsilon<1$. The algorithms work for every target. We also resolve the noisy parity conjecture of Garg, Kothari, Liu, and Raz (2021). For a uniform $n$-bit parity and fixed $0<1/2$, any learner using at most $2^{bn}$ samples and at most $a_b n^2/\delta^2$ bits h
    
[^47]: 基于Riesz回归的自适应实验设计：通过自动Neyman误差最小化与协变量平衡实现高效处理效应估计

    Adaptive Experimental Design for Efficient Treatment Effect Estimation with Automatic Neyman Error Minimization and Covariate Balancing via Riesz Regression

    [https://arxiv.org/abs/2612.50778](https://arxiv.org/abs/2612.50778)

    本研究提出一种基于Riesz回归的自适应实验设计方法，利用其对偶的协变量平衡性质改进Neyman分配策略，从而减少条件方差估计误差对处理分配的影响，实现更高效的平均处理效应估计。

    

    本研究通过自适应实验研究高效平均处理效应（ATE）估计问题。在自适应实验中，我们可以利用实验中的历史观测数据来更新处理分配概率，并在实验结束时估计ATE。针对这一任务，已有研究提出使用Neyman分配方法，即以与相应（条件）标准差成比例的概率来分配处理。在本研究中，我们通过使用Riesz回归来改进这一方法，其对偶形式即为已知的协变量平衡。通过在保持协变量平衡的同时进行处理分配，我们降低了条件方差估计误差对处理分配的影响。我们使用Neyman遗憾来衡量由处理分配导致的效率损失，该遗憾定义为实验中实际使用的处理分配概率下的效率界与Neyman分配下的效率界之间的累积差异。

    arXiv:2612.50778v1 Announce Type: cross  Abstract: This study investigates efficient average treatment effect (ATE) estimation via adaptive experiments, where we can update the treatment assignment probability using the past observations in an experiment and estimate the ATE at the end of the experiment. For this task, existing studies have proposed using the Neyman allocation, which assigns treatments with probabilities proportional to the corresponding (conditional) standard deviations. In this study, we refine this approach by using Riesz regression, whose dual is known as covariate balancing. By assigning treatments while maintaining the balance, we reduce the effect of the estimation errors of the conditional variances on the treatment assignment. We measure the loss of efficiency due to the treatment assignment by the Neyman regret, which is the cumulative difference between the efficiency bounds under the treatment assignment probabilities used in the experiment and under the Ne
    
[^48]: 学习增强型非预知调度中源自执行结构的鲁棒性

    Robustness from Execution Structure in Learning-Augmented Non-Clairvoyant Scheduling

    [https://arxiv.org/abs/2612.50772](https://arxiv.org/abs/2612.50772)

    本文提出“服务包络”这一执行结构概念，证明在单机加权完工时间调度中，所有遵守该包络的非空转执行具有精确的 2√β 最坏情况比率，从而独立于预测的训练或更新方式刻画了鲁棒性保证。

    

    学习增强型非预知调度利用机器学习预测来降低完工时间，然而以往的工作都是针对单个算法逐一分析其一致性与鲁棒性。我们将分析视角转向“执行结构”，刻画由服务分配上可观测约束直接蕴含的性能保证，而与预测如何训练或更新无关。针对单机总加权完工时间问题，我们引入了“服务包络”的概念，它将每个作业的权重归一化服务量限制在最未被充分服务的未完成作业的 β≥1 倍因子以内。在每一个加权实例上，我们确定了遵守该包络的所有非空转执行的精确最小成本与上确界成本，证明了 2√β 的精确一致最坏情况比率。在固定 β 的情况下，我们比较了允许每个作业获得重复优先权授予与单次独占优先权授予的嵌套地板提升类。重复提升……

    arXiv:2612.50772v1 Announce Type: cross  Abstract: Learning-augmented non-clairvoyant scheduling uses machine-learned predictions to reduce completion times, yet prior work analyzes consistency and robustness one algorithm at a time. We shift the analysis to \emph{execution structure}, characterizing the performance guarantees implied directly by observable constraints on service allocation, independently of how predictions are trained or updated. For single-machine total weighted completion time, we introduce the \emph{service envelope}, which bounds each job's weight-normalized service within a factor $\beta\ge 1$ of the least-served unfinished job. On every weighted instance, we determine the exact minimum and supremum cost over all non-idling executions respecting this envelope, proving a sharp uniform worst-case ratio of $2\sqrt{\beta}$. Holding $\beta$ fixed, we compare nested floor-boost classes that allow repeated versus single exclusive priority grants per job. Repeated boosts
    
[^49]: 伪标签可靠性不等于监督价值：图半监督学习中的多源一致性与决策边界效应

    Pseudo-Label Reliability Is Not Supervision Value: Multi-Source Consistency and Decision-Boundary Effects in Graph Semi-Supervised Learning

    [https://arxiv.org/abs/2612.50765](https://arxiv.org/abs/2612.50765)

    该研究发现图半监督学习中伪标签的可靠性并不等于其监督价值：在困难的一致性节点上，即使换成真实标签也会降低性能，而两个标签的对称混合反而可能有益，说明决策边界效应比伪标签可靠性本身更为关键。

    

    在图半监督学习中，多源一致性过滤器会保留多个预测器达成一致的伪标签，其隐含假设是更高的可靠性意味着更大的监督价值。通过在PubMed、Cora和CiteSeer数据集上以八次随机种子评估DiPat，我们发现这一假设在困难的一致性节点上失效。原始DiPat相比仅使用训练标签的监督方式提升了2.44–3.39个百分点的测试准确率，而通过无标签邻域支持门控移除20%一致性节点的方法未能超越其性能。相比之下，移除自信但错误的一致性节点的oracle过滤器分别获得+2.91、+2.07和+1.10个百分点的提升。重新标记错误的一致性节点也无法解决这一问题：在固定的此类节点子集上，伪标签A和真实标签B在全部八次种子实验中均会降低测试准确率，而它们的对称混合0.5A+0.5B则在Cora和CiteSeer上逆转了均值符号……

    arXiv:2612.50765v1 Announce Type: new  Abstract: In graph semi-supervised learning, multi-source consistency filters retain pseudo-labels on which multiple predictors agree, implicitly assuming that higher reliability implies greater supervision value. Evaluating DiPat on PubMed, Cora, and CiteSeer across eight seeds, we find that this assumption breaks down on difficult consensus nodes. Original DiPat improves test accuracy over train-only supervision by 2.44--3.39 percentage points (pp), whereas removing 20\% of consensus nodes via a label-free neighborhood support gate fails to surpass it. By contrast, an oracle filter that removes confidently wrong consensus nodes gains $+2.91$, $+2.07$, and $+1.10$pp. Relabeling wrong consensus nodes does not resolve the issue either: on fixed subsets of such nodes, both the pseudo-label $A$ and the ground-truth label $B$ degrade test accuracy across all eight seeds, while their symmetric mixture $0.5A+0.5B$ reverses the mean sign on Cora and Cite
    
[^50]: 编码并非控制：混合大语言模型从其循环状态中读取哪些系统提示规则？

    Encoding Is Not Control: Which System-Prompt Rules Do Hybrid LLMs Read from Their Recurrent State?

    [https://arxiv.org/abs/2612.50760](https://arxiv.org/abs/2612.50760)

    本文提出因子化位置对齐缓存手术方法，首次系统区分了混合大语言模型读取系统提示规则的四种模式（循环主导、KV主导、协作、冗余），并揭示了不同模型间读取机制的显著差异。

    

    混合语言模型仅在少数注意力层中保留KV缓存，并将其余上下文压缩到固定大小的循环状态中，这使得人们倾向于从注意力缓存中驱逐旧token（包括系统提示），转而依赖循环状态。我们研究混合模型实际从该状态中读取了哪些系统提示规则。在提示之间交换状态本身无法判断该状态是充分的、仅仅是必要的，还是只有与注意力结合才发挥作用。我们提出了一种因子化的位置对齐缓存手术方法：循环状态和注意力KV分别来自包含目标规则、中性规则或相反规则的上下文，并通过交互对比区分出四种模式（循环主导、KV主导、协作、冗余）。在来自四家开发商的七个混合模型上的实验表明，语言规则在Qwen3.5-4B和9B中呈循环主导，在Qwen3.5-2B、OLMo-Hybrid和Nemotron中呈协作模式，在Granite中呈KV主导。

    arXiv:2612.50760v1 Announce Type: new  Abstract: Hybrid language models keep a KV cache in only a few attention layers and summarise the rest of the context in a fixed-size recurrent state, which makes it tempting to evict old tokens, including the system prompt, from the attention cache and rely on the state. We ask which system-prompt rules a hybrid actually reads from that state. Swapping states between prompts cannot by itself tell whether the state is sufficient, merely necessary, or useful only together with attention. We introduce a factorial form of position-aligned cache surgery: the state and the attention KV each come from a context with the target rule, a neutral rule, or a contrary rule, and an interaction contrast separates four regimes (recurrent-dominant, KV-dominant, cooperative, redundant). Across seven hybrids from four developers, language rules are recurrent-dominant in Qwen3.5-4B and 9B, cooperative at 2B, in OLMo-Hybrid and in Nemotron, and KV-dominant in Granite
    
[^51]: 长梯度步长的样本代价

    The Sample Cost of Long Gradient Steps

    [https://arxiv.org/abs/2612.50733](https://arxiv.org/abs/2612.50733)

    该论文证明了在凸二次函数上任意分配 $B$ 个梯度样本的最坏情况终端噪声至少为 $\sigma^2 S/B$ 量级，并给出通过步长排序、附加单位步长和按长度分批即可达到该下界的最优样本分配策略及精确常数。

    

    需要多少梯度样本才能保留长步长带来的增益？在具有固定单样本协方差的凸二次函数上，$B$ 个样本的任意分配都会产生至少 $\sigma^2 S/B$ 量级的最坏情况终端噪声，其中 $S\ge1$ 是步长总和。在残差界的条件下，将步长排序、附加一个单位步长并按长度分批，在精确算术下当 $B\ge2(T+1)$ 时可以达到该量级。在固定步长总和下重新设计 $T$ 个步长则可得到一个精确常数。当 $S\ge1.257$、$S=o(T^2)$ 且 $B/T\to\infty$ 时，最优归一化噪声 $B\mathcal{V}/S$ 趋于 $0.203632\ldots$。当 $B/T\to\kappa\in(1,\infty)$ 且 $S/T\to\infty$ 且 $S=o(T^2)$ 时，该极限将增大一个因子 $\kappa/(\kappa-1)$。在旋转二次函数上，排序即使能保持精确的终端乘积，也可能破坏双精度下的更新。

    arXiv:2612.50733v1 Announce Type: new  Abstract: How many gradient samples preserve the gain from long steps? On convex quadratics with fixed per-sample covariance, any allocation of $B$ samples incurs worst-case terminal noise of order at least $\sigma^2 S/B$, where $S\ge1$ is the step sum. Under a residual bound, sorting the steps, appending a unit step and batching by length attain this order in exact arithmetic for $B\ge2(T+1)$. Redesigning $T$ steps at fixed sum gives a sharp constant. For $S\ge1.257$, $S=o(T^2)$ and $B/T\to\infty$, the optimal normalized noise $B\mathcal{V}/S$ tends to $0.203632\ldots$. When $B/T\to\kappa\in(1,\infty)$ and $S/T\to\infty$ with $S=o(T^2)$, the limit increases by a factor $\kappa/(\kappa-1)$. On a rotated quadratic, sorting can corrupt even double-precision updates while preserving the exact terminal product.
    
[^52]: TimesFM-Picker：基于通用时间序列基础模型的地震震相拾取

    TimesFM-Picker: Seismic Phase Picking With a General-Purpose Time-Series Foundation Model

    [https://arxiv.org/abs/2612.50713](https://arxiv.org/abs/2612.50713)

    TimesFM-Picker 通过冻结通用时间序列基础模型 TimesFM 并仅训练轻量输出头，无需地震数据预训练即可实现比 PhaseNet 更高精度、更低误报的地震震相拾取，尤其在低信噪比和跨区域泛化场景下优势明显。

    

    深度学习震相拾取模型通常需要在大型标注地震图数据集上从零开始训练，并且在应用于新区域时往往精度下降。我们测试了一个无需地震数据预训练的通用时间序列基础模型能否作为震相拾取器的基础。TimesFM-Picker 保持 TimesFM 3.0 冻结不变，仅训练一个紧凑的输出头（参数量少于 PhaseNet），将其内部表示映射为 P 波和 S 波震相概率。在两个大型基准数据集（STEAD 和 INSTANCE）的内部及跨数据集评估中，与在相同地震图上训练的 PhaseNet 相比，它获得了更高的 F1 分数和更少的误报。在低信噪比的到时信号以及将拾取器应用于其未训练过的数据集时，性能提升最为显著。仅使用十分之一的训练数据，TimesFM-Picker 就能接近或超过使用全部数据训练的 PhaseNet。在跨数据集评估中，它还优于预训练的 PhaseNet 和 EQTransformer。

    arXiv:2612.50713v1 Announce Type: cross  Abstract: Deep-learning phase pickers are typically trained from scratch on large labeled seismogram archives and often lose accuracy in new regions. We test whether a general-purpose time-series foundation model, pretrained without seismic data, can serve as the basis of a phase picker instead. TimesFM-Picker keeps TimesFM 3.0 frozen and trains only a compact head, with fewer parameters than PhaseNet, to map its internal representations to P- and S-phase probabilities. Evaluated within and across two large benchmark datasets (STEAD and INSTANCE), it achieves higher F1 scores and fewer false alarms than PhaseNet trained on the same traces. The gains are largest for arrivals with a low signal-to-noise ratio and when a picker is applied to the dataset it was not trained on. With a tenth of the training data, TimesFM-Picker approaches or exceeds PhaseNet trained on all of it. Across datasets it also outperforms the pretrained PhaseNet and EQTransfo
    
[^53]: 超越第一步的分数中心化

    Score Centering Beyond The First Step

    [https://arxiv.org/abs/2612.50712](https://arxiv.org/abs/2612.50712)

    该论文将分数中心化重新表述为最小二乘回归问题并进行多步优化以纳入二阶信息，在相同rollout预算下相比GRPO和单步分数中心化显著提升了数学推理的峰值与平均准确率。

    

    我们将分数中心化（Score Centering, SC）恢复为词元级目标函数在无正则化极限下的梯度，该目标函数（1）可使用任意固定的采样器，（2）无需重要性采样，（3）与经典的KL正则化奖励目标共享最大值点。随后，我们将该目标重新表述为一个最小二乘回归问题，并在同一批次数据上进行多步优化。第一步恢复KL正则化的分数中心化，而后续步骤则引入了一阶代理所忽略的二阶信息。在INTELLECT-2 Math上经过800次更新，在相同的rollout预算下，我们的多步回归方法相比最优GRPO结果将峰值准确率和平均准确率分别提升了4.30和5.46个百分点，相比单步分数中心化分别提升了2.05和5.25个百分点。

    arXiv:2612.50712v1 Announce Type: cross  Abstract: We recover Score Centering (SC) as gradient of the unregularized limit of a token-level objective, which (1) uses arbitrary fixed sampler, (2) requires no importance sampling, and (3) shares maximizer with the classical KL-regularized reward objective. Then we reformulate our objective as a least-squares regression problem and perform multi-steps optimization on the same batch. The first step recovers KL-regularized SC, while subsequent steps incorporate second-order information that are omitted by the first-order surrogate.   Over 800 updates on INTELLECT-2 Math, our multi-step regression method improves peak and mean accuracy by 4.30 and 5.46 percentage points over the best GRPO results, and by 2.05 and 5.25 percentage points over single-step Score Centering, respectively, at the same rollout budget.
    
[^54]: 语义变量能否脱离原始网络运行？可执行高层程序的证书与复杂度

    Can Semantic Variables Run Without the Original Network? Certificates and Complexity for Executable High-Level Programs

    [https://arxiv.org/abs/2612.50710](https://arxiv.org/abs/2612.50710)

    提出一项更严格的检验标准——仅用语义变量的高层程序必须脱离原始网络独立运行并复现其转移和输出，给出了能从依赖图得到唯一最小变量选择的可验证条件，证明该最小选择问题一般为NP难，并在检验失败时提供区分“信息缺失”与“程序表达能力不足”的证书。

    

    从神经网络中提取的变量通常被用于解释、监控和引导该网络，因为它们能较好地预测网络的行为。然而，这类变量可能缺失后续计算所需的信息，基于它们得出的结论可能在毫无预警的情况下出错。我们采用一种更严格的检验：一个仅使用给定语义变量的高层程序，必须在脱离原始网络的情况下运行，并复现网络的转移和指定输出。我们研究了应添加哪些候选辅助变量以及如何综合出该程序。程序还必须更新每一个新增变量，因此添加一个变量可能会使已有的变量选择失效。我们给出了一个可验证的条件，该条件能从依赖图中得到唯一的最小变量选择。一般而言，即使系统只是一张有限表格，寻找最小选择也是NP难的。如果检验失败，证书可以指明究竟是信息缺失，还是该程序类无法表达所需的更新。

    arXiv:2612.50710v1 Announce Type: new  Abstract: Variables derived from a neural network are often used to explain, monitor, and steer it because they predict its behavior well. However, such variables may miss information needed for subsequent calculations, and conclusions from them may be wrong without warning. We use a stricter test. A high-level program using only given semantic variables must run without the original network and reproduce its transitions and specified outputs. We investigate which candidate auxiliary variables to add and how to synthesize the program. The program must also update each added variable, so adding one may invalidate an existing selection. We provide a verifiable condition that yields a unique minimum selection from a dependency graph. In general, even if the system is a finite table, finding a minimum selection is NP-hard. If the test fails, a certificate indicates whether information is missing or the program class cannot express the update. Verifyin
    
[^55]: 超越首次成功停止：Pass@k 曲线的无偏估计

    Beyond First-Success Stopping: Unbiased Estimation of Pass@k Curves

    [https://arxiv.org/abs/2612.50708](https://arxiv.org/abs/2612.50708)

    本文提出 SeqPass 方法，允许在首次成功之后继续采样或提前停止，并通过端点覆盖定理给出在部分首次成功时间不可观测时对 pass@k 曲线进行无偏估计的充分条件。

    

    重复采样可以显著提升大语言模型在推理和编程任务上的表现。通过 pass@k 曲线来衡量这些提升可能需要数百万次生成，而从拟合分布进行外推则存在引入偏差的风险。在首次成功时停止采样可以保持无偏性，但会对每个未解决的问题耗尽全部采样预算。那么，我们能否提前停止其中一些运行，而不使曲线上的任何估计点产生偏差？本文提出了 SeqPass 方法，它既可以在首次成功之后继续采样，也可以在观测到成功之前停止。我们的端点覆盖定理给出了即使某些首次成功时间不可观测时仍能实现无偏估计的充分条件。该保证对每个问题以及达到规定采样上限的每个 k 值均成立，且与用于分配尝试次数的先验无关。此外，我们量化了成功后继续采样如何降低方差，并在成功稀少的情形下为非负无偏估计推导出紧致的方差下界。

    arXiv:2612.50708v1 Announce Type: cross  Abstract: Repeated sampling can substantially improve the performance of large language models on reasoning and coding tasks. Measuring these gains through the pass@k curve can require millions of generations. Extrapolating from a fitted distribution risks bias. Stopping at the first success preserves unbiasedness but exhausts the budget for every unsolved problem. Can we stop some of these runs early without biasing any point on the curve? We introduce SeqPass, which can continue beyond the first success or stop before observing one. Our Endpoint Coverage theorem gives a sufficient condition for unbiased estimation even when some first-success times are unobservable. The guarantee holds for every problem and every k up to a prescribed horizon, regardless of the prior used to allocate attempts. We quantify how sampling after success reduces variance and derive a sharp variance lower bound for nonnegative unbiased estimates when successes are rar
    
[^56]: 标签如何让语言模型忽视自己笔记中的答案

    How Labels Can Make Language Models Overlook Answers in Their Own Notes

    [https://arxiv.org/abs/2612.50702](https://arxiv.org/abs/2612.50702)

    论文发现，仅改变笔记两侧标签的可见形式（显示与否）就能显著改变语言模型对自己笔记中答案的召回（最高提升72.6个百分点），并且部分失败可追溯至早期层读取标签时键值缓存条目受到的干扰。

    

    一些语言模型在回答之前，会在诸如某些标签之间写下“私人笔记”。当应用程序把这些笔记连同新问题一起发回时，即使笔记中包含答案，模型也可能回复 UNKNOWN。我们构造两轮对话，固定笔记内容，仅改变标签，测试了来自六个系列的十二个开源权重模型。在其中五个聊天软件通常会把过往笔记丢弃的模型上，将原始标签换成另一种标签后，召回率提升了 24.1 至 72.6 个百分点；在去除让模型放弃作答的提示后，提升仍达 6.3 至 29.3 个百分点。笔记仍然在向模型传递信息：在失败案例中，若给出回复的开头，模型在原始标签下对正确答案的评分几乎与新标签下一样高，且远高于没有笔记的情况。在两个模型中，我们将这一失败追溯到键值缓存：当早期层读取标签时，为笔记和新问题存储的缓存条目会发生改变。用基于隐藏标签计算得到的条目替换后，召回率可以得到恢复（原文在此处截断）。

    arXiv:2612.50702v1 Announce Type: cross  Abstract: Some language models write private notes between tags such as  and  before answering. When an application sends those notes back with a new question, the model can reply UNKNOWN even though they contain the answer. We write two-turn conversations, fix the notes, and change only the tags, testing twelve open-weight models from six families. On five models whose chat software normally drops past notes, switching from the original tags to  raises recall by 24.1 to 72.6 percentage points, and by 6.3 to 29.3 once cues to abstain are removed. The notes still inform the model: given the start of the reply on failed cases, it scores the correct value nearly as high under the original tags as under , and far higher than without the notes. In two models, we trace the failure to the key-value cache: when early layers read the tags, the entries stored for the notes and the new question change. Swapping in entries computed with hidden tags brings r
    
[^57]: COVE：面向流式持续视觉指令微调的概念词汇演化

    COVE: Concept Vocabulary Evolution for Streaming Continual Visual Instruction Tuning

    [https://arxiv.org/abs/2612.50699](https://arxiv.org/abs/2612.50699)

    该论文提出COVE方法，将流式持续视觉指令微调中的持续适应组织为一个不断演化的概念词汇库，通过在积累词汇上分解新样本、选择性细化可复用的历史单元来动态匹配不断变化的适应需求。

    

    持续视觉指令微调（CVIT）旨在使多模态大语言模型能够持续获取新的视觉-语言知识，同时保留先前学到的知识。近期研究正转向更贴近现实的流式设置，其中异构数据以交错且动态演化的分布形式到达。在这样的数据流中，对已积累知识的复用需求和对额外适应能力的需求均随时间变化，使得现有的网络扩展策略难以匹配不断变化的适应需求。为应对这一挑战，我们提出概念词汇演化，将持续适应过程组织为一个不断演化的词汇库，以适应不同的适应需求。具体而言，COVE将每个传入样本在已积累的词汇上进行分解，当历史单元足以表示该样本时选择性地对其进行细化以供复用，同时重建残差……

    arXiv:2612.50699v1 Announce Type: cross  Abstract: Continual Visual Instruction Tuning (CVIT) aims to enable multimodal large language models to continuously acquire new vision-language knowledge while retaining previously learned knowledge. Recent studies move toward more realistic streaming settings, where heterogeneous data arrive as interleaved and dynamically evolving distributions. In such streams, both the reuse of accumulated knowledge and the demand for additional adaptation capacity vary over time, making existing network expansion strategies difficult to match to varying adaptation demands. To address this challenge, we propose Concept Vocabulary Evolution (COVE), which organizes continual adaptation as an evolving vocabulary to accommodate varying adaptation demands. Specifically, COVE decomposes each incoming sample over the accumulated vocabulary, selectively refining reusable historical units when they sufficiently represent the sample, while reconstruction residuals dri
    
[^58]: LaMPlace：学习优化宏布局中的跨阶段指标

    LaMPlace: Learning to Optimize Cross-Stage Metrics in Macro Placement

    [https://arxiv.org/abs/2612.50688](https://arxiv.org/abs/2612.50688)

    提出LaMPlace方法，通过在离线数据上训练预测器来估计时序等跨阶段指标并学习掩码，从而在宏布局中直接优化衡量最终芯片质量的跨阶段指标，而非仅优化中间替代指标。

    

    机器学习技术在改进宏布局（macro placement，现代芯片设计中一个关键阶段）方面已展现出巨大潜力。然而，现有方法主要聚焦于对当前布局阶段可获得的中间替代指标进行在线优化，而不是直接以衡量最终芯片质量的跨阶段指标（如时序性能）为目标。这主要是因为执行布局后阶段来评估这些指标的计算成本过高，导致在线优化不切实际。因此，这些优化难以与实际性能提升相一致，甚至可能引发严重的制造问题。为弥合这一差距，我们提出了 LaMPlace，它通过学习一个掩码（Mask）来优化宏布局中的跨阶段指标。具体而言，LaMPlace 在离线数据上训练一个预测器来估计这些跨阶段指标，然后利用……

    arXiv:2612.50688v1 Announce Type: new  Abstract: Machine learning techniques have shown great potential in enhancing macro placement, a critical stage in modern chip design. However, existing methods primarily focus on online optimization of intermediate surrogate metrics that are available at the current placement stage, rather than directly targeting the cross-stage metrics, such as the timing performance, that measure the final chip quality. This is mainly because of the high computational costs associated with performing post-placement stages for evaluating such metrics, making the online optimization impractical. Consequently, these optimizations struggle to align with actual performance improvements and can even lead to severe manufacturing issues. To bridge this gap, we propose LaMPlace, which Learns a Mask for optimizing cross-stage metrics in macro placement. Specifically, LaMPlace trains a predictor on offline data to estimate these cross-stage metrics and then leverages the 
    
[^59]: 我们应该标注哪个响应？跨生成预算评估 Best-of-N

    Which Response Should We Label? Evaluating Best-of-$N$ Across Generation Budgets

    [https://arxiv.org/abs/2612.50684](https://arxiv.org/abs/2612.50684)

    该论文提出一种基于排名获胜概率的主动验证策略，通过固定验证概率并重加权标签，将准确估计整条 Best-of-N 准确率曲线所需的人工标注量从候选池规模的线性级降至对数级，并给出了匹配的理论下界和达到最优率的 Best-of-k 混合选择规则。

    

    Best-of-N 推理从 N 个候选响应中选择得分最高的响应，但当验证需要人工判断时，评估准确率随 N 的扩展代价高昂。给定每个问题已排序的候选池，我们研究应验证哪一个响应，使得相同的标注能够准确估计整条准确率曲线。利用每个排名在不同预算下的获胜概率，我们在标注前设定固定的验证概率，并对观测到的标签或预测残差进行重加权以实现无偏估计。在仅使用排名信息、标签为二值的总体模型中的无偏估计器中，主动验证将给定最坏情形下每预算方差所需的标注数量从池规模的线性级降低到对数级，并且即使对于自适应策略也存在匹配的下界。我们还设计了一种预计算的 Best-of-k 选择规则混合方法，覆盖对数级数量的子集规模，达到最优的对数率。实验……

    arXiv:2612.50684v1 Announce Type: new  Abstract: Best-of-$N$ inference selects the highest-scoring response from $N$ candidates, but evaluating how accuracy scales with $N$ is costly when verification requires human judgment. Given a ranked candidate pool for each question, we study which single response to verify so that the same labels accurately estimate the entire curve. Using each rank's winning probability across budgets, we set fixed verification probabilities before labeling and reweight observed labels or prediction residuals for unbiased estimation. Among unbiased estimators in a rank-only population model with binary labels, active verification reduces the labels required for a given worst-case per-budget variance from linear to logarithmic in the pool size, with a matching lower bound even for adaptive strategies. We also design a precomputed mixture of Best-of-\(k\) selection rules over logarithmically many subset sizes that attains the optimal logarithmic rate. Experiment
    
[^60]: 基于智能体的帕累托优化：两个材料设计任务中奖励表示形式的比较

    Pareto Optimization with Agents: A Comparison of Reward Representations in Two Materials Design Tasks

    [https://arxiv.org/abs/2612.50677](https://arxiv.org/abs/2612.50677)

    本文系统比较了标量化分数、多目标向量、LLM文本反馈及向量与文本组合等不同奖励表示形式对LLM智能体在两个材料设计任务中探索帕累托前沿的性能影响。

    

    基于大语言模型（LLM）的自主科学发现智能体工作流在加速科学进程方面具有巨大潜力，但其产生的解决方案难以被科学家验证或推理。多目标帕累托学习提供了一个潜在的解决方案：一个迭代探索问题帕累托前沿的智能体可以揭示解空间中的趋势、权衡关系和知识空白。然而，目前尚不清楚LLM智能体需要何种形式的反馈才能有效探索帕累托前沿。在本文中，我们探讨了不同形式的反馈对生成器-评估器工作流性能的影响，包括：标量化分数、多目标分数向量、LLM撰写的文本反馈，以及向量与文本相结合的形式。我们在1000次oracle调用预算下，在两个结构迥异的问题上测试了这些反馈形式：具有8个目标的BCC/B2高温合金设计，以及基于PMO构建的多目标分子设计。

    arXiv:2612.50677v1 Announce Type: cross  Abstract: Large language model (LLM)-based agentic workflows for autonomous scientific discovery hold enormous potential for accelerating science, but produce solutions that are difficult for scientists to verify or reason over. Multiobjective Pareto learning offers a potential solution: an agent that iteratively explores the Pareto frontier of a problem can reveal trends, trade-offs, and knowledge gaps in the solution space. However, it is unclear what kind of feedback an LLM agent needs to explore the Pareto frontier effectively. In this paper we explore the effect of different forms of feedback on the performance of a generator-evaluator workflow: a scalarized score, multiobjective score vectors, LLM-written textual feedback, or vectors combined with text. We test these on two structurally different problems under a budget of 1,000 oracle calls: BCC/B2 superalloy design with 8 objectives, and multi-objective molecular design built on the PMO 
    
[^61]: 当采样轨迹共享前缀时的信用分配

    Credit Assignment When Rollouts Share a Prefix

    [https://arxiv.org/abs/2612.50673](https://arxiv.org/abs/2612.50673)

    本文揭示了GRPO在固定滚动树中共享前缀时组均值基线会把共享 token 的信用稀释为独立采样的 (G-n)/(G-1) 倍，提出通过从基线中排除后代并构造在每个非共享 token 上保持标准化信用的目标函数加以修正，其预测（3/7 与 4/7）在冻结模型实验中得到验证，但该修正仅改变策略更新幅度而未带来准确率提升。

    

    为同一个开头采样多个结尾会改变策略从该开头中学到的东西。我们研究了在固定滚动树上的组相对策略优化（GRPO）。在减去组均值之后，被G个答案中的n个所共享的一次采样，在独立采样情形下只保留其期望信用的 (G-n)/(G-1) 倍。如果还有其他答案存在，将其后代从基线中排除即可恢复这部分缺失的信用。而除以组标准差则改变了问题的性质：即使对于二元奖励，修正后的更新也不一定是一个梯度。我们推导出一个能在每个非共享 token 上保持标准化信用的目标函数。在一个冻结的语言模型中，仅改变对两个开头的加权方式，就能使投影更新从独立参考的 0.424 变为 0.584，接近理论预测值 3/7 和 4/7。在训练中，该修正改变了策略移动的幅度，但并未带来准确率上的提升。

    arXiv:2612.50673v1 Announce Type: new  Abstract: Sampling several endings for one beginning changes what a policy learns from that beginning. We study group relative policy optimization (GRPO) on fixed rollout trees. After subtracting the group mean, a draw shared by $n$ of $G$ answers retains $(G-n)/(G-1)$ of its expected credit under independent sampling. Excluding its descendants from the baseline restores the missing credit if any other answers remain. Dividing by the group standard deviation changes the problem: even for binary rewards, the corrected update need not be a gradient. We derive an objective that keeps the standardized credit on every unshared token. In a frozen language model, changing only how we weight two starts moves a projected update from $0.424$ to $0.584$ of the independent reference, close to the predictions $3/7$ and $4/7$. In training, the correction changes how far the policy moves without establishing an accuracy gain.
    
[^62]: 更小的分类器，相同的决策：压缩何时能节省工作量？

    Smaller Classifiers, Same Decisions: When Does Compression Save Work?

    [https://arxiv.org/abs/2612.50670](https://arxiv.org/abs/2612.50670)

    该论文系统研究了线性分类器压缩后何时能真正节省计算工作量，比较了三种不改变决策结果的混合精度方法，实验表明仅重新检查不确定的分类器可减少13%的权重数据读取，而盲目重新检查所有分类器反而增加38%的开销。

    

    小型分类器经常在软件内部做出是或否的决策，例如一条评论是否应该被审核。用更少的位数存储它们的权重可以节省内存，但可能改变某些决策。一种补救方法是使用压缩后的权重进行决策，只有在答案不确定时才使用精确权重。我们探讨这种方法何时能真正为线性分类器节省工作量。我们比较了三种从不改变决策结果的方法：带误差界限的压缩副本、逐位读取精确权重直到答案确定，以及跳过零输入来计算精确答案。我们在1,797张数字图像、1,280个构造的请求和998条社交媒体评论上进行测试。使用四位权重时，48%的数字决策需要精确权重，且每张图像至少有一个这样的决策。仅重新检查不确定的分类器比单独使用精确权重少读取13%的权重数据，而重新检查全部十个分类器则多读取38%。

    arXiv:2612.50670v1 Announce Type: new  Abstract: Small classifiers often make yes-or-no decisions inside software, for example whether a comment should be reviewed. Storing their weights with fewer bits saves memory but can change some decisions. One remedy is to decide with the compressed weights and to use the exact weights only when the answer is uncertain. We ask when this really saves work for linear classifiers. We compare three methods that never change a decision: a compressed copy with an error bound, reading the exact weights bit by bit until the answer is certain, and computing the exact answer while skipping zero inputs. We test them on 1,797 images of digits, 1,280 constructed requests and 998 social media comments. With four-bit weights, 48% of the digit decisions need the exact weights, and every image has at least one such decision. Rechecking only the uncertain classifiers reads 13% less weight data than using the exact weights alone. Rechecking all ten reads 38% more.
    
[^63]: 监督你所认证的：面向推理模型早停的停止损害预测

    Supervise What You Certify: Stop-Harm Prediction for Early Stopping in Reasoning Models

    [https://arxiv.org/abs/2612.50663](https://arxiv.org/abs/2612.50663)

    本文提出 StopHarm 方法，直接监督“停止损害”事件（即早停导致答错而完整推理本可答对），使推理模型早停的学习目标与认证损失对齐，从而在节省推理成本的同时限制准确率损失。

    

    推理模型通过生成长思维链来提升准确率，但会产生高昂的推理成本，并且在得出正确答案后往往还会继续推理。早停旨在去除冗余计算的同时限制准确率损失。现有的学习型停止器采用基于当前答案正确性、答案一致性或后续答案稳定性的监督目标。这些目标无法直接捕捉“丢失正确答案”事件：即停止时给出错误答案，而完整推理本可以得出正确答案。这一事件的发生概率为准确率下降提供了上界，然而用于认证的损失与上述监督目标并不一致。我们将这一事件称为“停止损害”，并引入 StopHarm 在每个检查点对其进行直接监督，使学习目标与实际停止点处的策略损失保持一致。StopHarm 从离线的成对停止与完整推理结果中学习一个轻量级预测器，并在在线阶段当……（摘要在此处被截断）

    arXiv:2612.50663v1 Announce Type: new  Abstract: Reasoning models gain accuracy by generating long chains of thought, but incur substantial inference cost and often continue reasoning after reaching a correct answer. Early stopping aims to remove redundant computation while limiting accuracy loss. Existing learned stoppers use supervision based on current-answer correctness, answer agreement, or later answer stability. These targets do not directly capture lost-correct events: stopping yields a wrong answer although full reasoning would answer correctly. The probability of this event upper-bounds the accuracy drop, yet the loss used for certification differs from these supervision targets. We call this event stop harm and introduce StopHarm to supervise it directly at each checkpoint, aligning the learning target with the policy loss at the actual stopping point. StopHarm learns a lightweight predictor from paired stopping and full-reasoning outcomes offline, and stops online when the 
    
[^64]: 线性图最优传输：理论保证与图比较应用

    Linear graph optimal transport: theoretical guarantees and applications to graph comparison

    [https://arxiv.org/abs/2612.50630](https://arxiv.org/abs/2612.50630)

    提出线性fGOT方法，通过将每个图一次性对齐到公共参考并嵌入Bures-Wasserstein几何切空间，将图比较所需的成对对齐计算量从二次降至线性，同时保证欧氏距离与正定核，并给出线性化误差的理论界。

    

    图最优传输（GOT）及其滤波扩展fGOT通过与图相关联的高斯分布之间的Bures-Wasserstein距离来比较图，从而捕获全局谱结构。然而，成对节点对齐在计算上代价高昂，且所得距离通常不能诱导出正定核。我们提出了线性fGOT，它将每个图仅一次对齐到公共参考图，并将其嵌入到该参考点处Bures-Wasserstein几何的切空间中。这一构造产生了欧氏距离和正定核，同时将对齐问题的数量从图中数量的二次方降低到线性。我们将线性化误差定义为线性fGOT距离与fGOT距离之间的差，建立了关联两种距离的夹逼不等式，并依据图与参考图之间的距离给出了线性化误差的界。

    arXiv:2612.50630v1 Announce Type: new  Abstract: Graph optimal transport (GOT) and its filtered extension fGOT compare graphs through the Bures--Wasserstein distance between Gaussian distributions associated with the graphs, thereby capturing global spectral structure. However, pairwise node alignment is computationally expensive, and the resulting distances do not generally induce positive-definite kernels. We propose \textbf{linear fGOT}, which aligns each graph once to a common reference and embeds it in the tangent space of the Bures--Wasserstein geometry at that reference. This construction yields a Euclidean distance and positive-definite kernels, while reducing the number of alignment problems from quadratic to linear in the number of graphs. We define the linearization error as the difference between the linear fGOT and fGOT distances, establish a sandwich inequality relating the two distances, and bound the linearization error in terms of the graphs' distances to the reference
    
[^65]: 基于学习方法的最紧致分布外评估与认证

    Tight out-of-distribution assessment and certification of learning-based methods

    [https://arxiv.org/abs/2612.50624](https://arxiv.org/abs/2612.50624)

    该论文提出了基于最优传输模糊集的精确有限样本上界与下界，能够在所有偏移幅度下（包括旋转、遮挡等语义偏移）紧致地评估和认证学习模型的最坏情况性能。

    

    评估和认证学习模型在分布偏移下的性能对其部署至关重要。然而，现有方法要么是经验性的，因而受限于其所评估的特定偏移，要么所提供的证书仅适用于不现实的偏移，且往往过于保守而缺乏信息量。在这项工作中，我们推导了模型在最优传输模糊集上最坏情况性能的精确有限样本上界和下界，这些模糊集不仅涵盖标准的Wasserstein模糊集，还能使我们捕捉诸如旋转和遮挡等语义偏移。我们的界限仅需要来自训练分布的样本，并且对所有偏移幅度同时成立，从而量化了性能如何随偏移增大而退化。我们在有和没有留存数据的情况下都实现了这一点，并证明我们的界限是渐近紧致的。我们进一步将结果专门化并表征……（原文在此截断）

    arXiv:2612.50624v1 Announce Type: new  Abstract: Assessing and certifying the performance of a learned model under distribution shifts is essential for its deployment. Existing approaches, however, are either empirical, and thus tied to the specific shifts on which they are evaluated, or provide certificates that are limited to unrealistic shifts and often too conservative to be informative. In this work, we derive precise finite-sample upper and lower bounds on the worst-case performance of a model over optimal transport ambiguity sets, which encompass standard Wasserstein ambiguity sets while also allowing us to capture semantic shifts such as rotations and occlusions. Our bounds require solely samples from the training distribution and hold simultaneously for all shift magnitudes, thus quantifying how performance degrades as the shift grows. We do so both with and without held-out data, and show that our bounds are asymptotically tight. We further specialize our results and characte
    
[^66]: SPECTRA：符号化程序执行与面向工艺角的鲁棒模拟电路优化

    SPECTRA: Symbolic Program Execution and Corner-Targeted Robust Analog Optimization

    [https://arxiv.org/abs/2612.50620](https://arxiv.org/abs/2612.50620)

    SPECTRA提出了一种免训练的双层优化框架，让语言模型合成可执行的 gm/ID 物理设计程序并通过 BSIM4 查找表反演，结合惰性工艺角生成策略，在紧张的仿真预算内实现全部45个PVT工艺角下的鲁棒模拟电路优化。

    

    合成鲁棒的晶体管级模拟电路需要在全部45个工艺、电压和温度（PVT）工艺角上满足相互耦合的非线性规格，而评估哪怕一个工艺角都需要代价高昂的SPICE仿真。然而，现有的语言模型智能体和黑盒尺寸调整器会直接扰动原始的宽度和长度，从而破坏电流镜和饱和不变性；同时它们要么筛选固定的工艺角子集而遗漏与电路相关的最坏情况，要么遍历完整的工艺角网格而耗尽紧张的仿真预算。为了解决这些挑战，我们提出了SPECTRA（符号化程序执行与面向工艺角的鲁棒模拟优化），这是一个免训练的双层框架，将可执行的物理设计程序与收费预言机下的惰性场景生成统一起来。具体而言，语言模型不再猜测原始几何尺寸，而是合成一个紧凑的 gm/ID 提升程序，并通过 BSIM4 查找表进行反演，同时……

    arXiv:2612.50620v1 Announce Type: cross  Abstract: Synthesizing robust transistor-level analog circuits requires satisfying coupled nonlinear specifications across all 45 process, voltage, and temperature (PVT) corners, where evaluating even one corner demands a costly SPICE simulation. However, existing language-model agents and black-box sizers perturb raw widths and lengths that break current-mirror and saturation invariants, while either screening fixed corner subsets that miss circuit-dependent worst cases or sweeping the full grid and exhausting tight simulation budgets. To address these challenges, we present SPECTRA (Symbolic Program Execution and Corner-Targeted Robust Analog Optimization), a training-free bilevel framework unifying executable physical design programs with lazy scenario generation under a charged oracle. Specifically, instead of guessing raw geometry, the language model synthesizes a compact $g_m/I_D$ lifting program inverted via BSIM4 lookup tables, while fou
    
[^67]: 作为重加权的谄媚行为：一个关于大语言模型如何屈从于用户的可解释模型

    Sycophancy as Reweighting: An Interpretable Model of How LLMs Yield to Users

    [https://arxiv.org/abs/2612.50619](https://arxiv.org/abs/2612.50619)

    本文提出一个可解释的两阶段概率模型，将LLM谄媚行为建模为对模型初始答案分布的重加权，发现切换率相似的模型对用户建议选项的加权强度可相差近一个数量级。

    

    大语言模型谄媚现象是指大语言模型倾向于改变自己的答案以迎合用户。由于LLM输出具有随机性，谄媚行为本身具有概率性质。特别是，我们的初步分析揭示了LLM谄媚行为锚定于LLM自身的初始答案分布。基于这一发现，我们提出了一个两阶段概率模型，通过对LLM初始答案分布施加重加权因子来分解用户建议的影响。该模型分离了重新考虑初始答案的倾向、重新考虑后保留原答案的偏好，以及所建议选项及其正确性的影响。最后，我们展示了该模型揭示的关于LLM谄媚行为的新见解，包括具有相似切换率的LLM在对建议选项的提升加权程度上可能相差近一个数量级，以及建议者身份所产生的效应（原文此处截断）。

    arXiv:2612.50619v1 Announce Type: new  Abstract: LLM sycophancy refers to the tendency of large language models (LLMs) to change their answers to agree with users. Due to the stochastic nature of LLM outputs, sycophancy itself is probabilistic. In particular, our preliminary analysis reveals that LLM sycophancy is anchored to the LLM's own initial answer distribution. Based on this finding, we introduce a two-stage probabilistic model that decomposes the influence of user suggestions through a reweighting factor on the LLM's initial answer distribution. The model separates the tendency to reconsider an initial answer, the preference for retaining it upon reconsideration, and the influence of the suggested option and its correctness. Finally, we present new insights into LLM sycophancy revealed by our model, including that LLMs with similar switching rates can differ nearly an order of magnitude in how strongly they up-weight the suggested option, and that the effect of who makes a sugg
    
[^68]: 不确定未来的几何结构决定了共同基础的代价

    The geometry of an uncertain future sets the cost of common ground

    [https://arxiv.org/abs/2612.50617](https://arxiv.org/abs/2612.50617)

    论文证明为已知问题压缩的系统间数据转换无法支持未来未知的问题，并从几何角度刻画了存储成本规律：问题方向已知时误差每减半的成本随维度线性增长，方向不受限制时呈平方增长，据此可在相同精度下节省41-45%的存储字节。

    

    当两个系统以不同方式表示同一数据时，一次转换能为它们建立共同基础。而它们必须存储多少这样的转换，可能取决于那些它们从不需要回答的问题。本文表明，针对已知问题压缩的转换可能无法支持后续出现的新问题。在图像网络实验中，针对五个是非问题压缩后的转换，在另外五个新问题上仅达到48%的平衡准确率，相比之下，不压缩时为90%，随机猜测为50%。我们在一个模型中证明：当下一个问题的方向已知时，误差每减半所需的存储成本随维度线性增长；而当问题方向不受限制时，该成本呈二次方增长。在仅有部分先验知识的情况下，随着容差逐级降至相继的缩放宽度以下，这一成本呈阶梯式上升。在训练好的网络之间，在相同的准确率标准下，仅存储一份候选问题列表所需要的内容，比统一量化完整转换节省了41-45%的字节。

    arXiv:2612.50617v1 Announce Type: cross  Abstract: When two systems represent the same data differently, a translation gives them common ground. How much of that translation they must store can depend on questions they never have to answer. Here we show that a translation compressed for known questions may not support later ones. In image networks, a translation compressed for five yes-or-no questions yielded 48% balanced accuracy on five later ones, compared with 90% without compression and 50% for random guessing. We prove in a model that the leading storage cost per halving of the error grows linearly with dimension when the next question is known and quadratically when its direction is unrestricted. With partial knowledge, this cost rises in steps as the tolerance falls below successive scaled widths. Between trained networks, storing only what a list of possible questions required took 41-45% fewer bytes than uniformly quantizing the full translation under the same accuracy criter
    
[^69]: 超越齐次性：神经网络中守恒律的分类

    Beyond Homogeneity: A Classification of Conservation Laws in Neural Networks

    [https://arxiv.org/abs/2612.50600](https://arxiv.org/abs/2612.50600)

    本文对神经网络中的守恒律进行了完整分类，证明了对于带偏置的全连接网络，非常数守恒律存在当且仅当激活函数为移位幂函数或指数函数，且在一般参数附近所有守恒律均可由神经元守恒律生成。

    

    守恒律是参数的一个函数，它沿梯度流保持不变，且与训练数据和损失函数无关。对于齐次激活函数，已知每个隐藏神经元都存在一个这样的守恒律。本文确定了非常数守恒律何时存在，以及神经元守恒律是否涵盖了所有守恒律。对于任意深度和宽度、带偏置且激活函数为非仿射实解析函数的全连接网络，非常数守恒律存在当且仅当激活函数是移位幂函数或指数函数。在这两种情况下，在一般参数附近，每个守恒律都是神经元守恒律的函数。在无偏置的情况下，只剩下幂单项式激活，并且作者对标量输出情形的所有守恒律进行了计数。证明方法是将问题约化为单个神经元：守恒律的梯度通过一个数作用于每个隐藏神经元，而对该神经元的扰动表明，除非激活函数是幂函数或指数函数，否则该数必须为零。

    arXiv:2612.50600v1 Announce Type: new  Abstract: A conservation law is a function of the parameters that remains constant along gradient flow, irrespective of the training data and the loss function. For homogeneous activations, one such law is known for each hidden neuron. We determine when nonconstant conservation laws exist, and whether the neuron laws account for all of them. For fully connected networks of any depth and width with biases and a non-affine real-analytic activation, a nonconstant law exists if and only if the activation is a shifted power or an exponential. In both cases every conservation law is, near a generic parameter, a function of the neuron laws. Without biases only monomials remain, and we count all laws for scalar output. The proof reduces the question to a single neuron. The gradient of a law acts on each hidden neuron through one number, and perturbing the neuron shows that this number vanishes unless the activation is a power or an exponential. The same i
    
[^70]: 在单张 Intel Arc Pro B70 上部署 π0.5：精度、延迟与动态场景

    Serving {\pi}0.5 on One Intel Arc Pro B70: Accuracy, Latency and Moving Scenes

    [https://arxiv.org/abs/2612.50598](https://arxiv.org/abs/2612.50598)

    本文证明单张 Intel Arc Pro B70 可通过 SYCL 后端优化与混合量化（FoldQuant W4A4 前缀 + 2 位动作专家）实时部署 π0.5，在 2,000 个回合中达到 98.1% 的标准 LIBERO 成功率，且每次推理能耗（5.5 焦耳）低于所有 RTX 5090 配置。

    

    视觉-语言-动作（VLA）策略（如 π0.5）通常在 NVIDIA GPU 上运行，并且在评估时让世界在推理过程中保持暂停。我们探讨单张 Intel Arc Pro B70 GPU 能否以已发表的精度实时部署 π0.5，以及是什么因素限制了其在动态场景中的成功率。借助 vla.cpp 的 SYCL 后端、图重放和尾部融合，引擎在 52.8 毫秒内完成响应（p50，10 步去噪，BF16）；采用 FoldQuant W4A4 前缀与 2 位动作专家的混合量化方案时仅需 24.0 毫秒。RTX 5090 是一张快得多的显卡，内存带宽是前者的 2.9 倍，整卡功耗是其 2.5 倍，然而该混合方案的引擎延迟比其上的 FlashRT BF16 低 1.14 倍（27.4 毫秒；测试协议不同），并在闭环中表现相当，满足单控制步的时限要求（p95 低于 30 毫秒）。按额定功耗估算，混合方案每次推理仅消耗 5.5 焦耳，低于所有 5090 配置（9.6-15.7 焦耳）。在 2,000 个回合中，其标准 LIBERO 成功率达到 98.1%（摘要在此截断）

    arXiv:2612.50598v1 Announce Type: cross  Abstract: Vision-language-action (VLA) policies such as {\pi}0.5 are reported on NVIDIA GPUs and evaluated with the world paused during inference. We ask whether one Intel Arc Pro B70 GPU can serve {\pi}0.5 at published accuracy in real time, and what limits success on moving scenes. With vla.cpp's SYCL backend, graph replay and epilogue fusion, the engine answers in 52.8 ms (p50, 10 denoise steps, BF16) and in 24.0 ms with a hybrid of a FoldQuant W4A4 prefix and a 2-bit action expert. The RTX 5090 is a much faster card, with 2.9x the memory bandwidth and 2.5x the board power, yet the hybrid's engine latency is 1.14x lower than that of FlashRT BF16 on it (27.4 ms; protocols differ) and on par in the closed loop, where it meets the one-control-step deadline (p95 below 30 ms). By a rated-power proxy the hybrid uses 5.5 J per inference, less than every 5090 configuration (9.6-15.7 J). It reaches 98.1% standard-LIBERO success over 2,000 episodes, no
    
[^71]: 递归背后的优化器：面向测试时训练的稳定性感知学习率

    The Optimizer Behind the Recurrence: Stability-Aware Learning Rates for Test-Time Training

    [https://arxiv.org/abs/2612.50590](https://arxiv.org/abs/2612.50590)

    该论文从理论上分析了TTT和Titans等测试时训练循环模型内部优化器的收敛性，揭示了优化器收敛特性与模型性能的直接联系，并提出了一种由数据块键计算得到的稳定性感知学习率，其效果达到甚至超过网格搜索的最优值。

    

    近期的循环模型，如TTT和Titans，将其状态更新构建为测试时优化，取得了强大的性能，但缺乏对内部优化器配置如何影响模型质量的理论理解。我们分析了这些模型底层内部优化器的收敛性，比较了梯度下降和动量变体，刻画了块大小如何约束稳定学习率的范围，并揭示了优化器收敛特性与下游模型性能之间的直接联系。这使得基于优化器理论的架构设计成为可能，即模型配置由理论稳定性保证而非经验搜索来指导。应用于每个数据块时，这些稳定性保证给出了稳定性感知步长——一种由数据块的键计算得到的内部学习率，在语言建模任务中，对于两种优化器，其表现均达到或超越了网格搜索找到的最佳值。

    arXiv:2612.50590v1 Announce Type: cross  Abstract: Recent recurrent models, such as TTT and Titans, frame their state update as test-time optimization, achieving strong performance but lacking a theoretical understanding of how their internal optimizer configuration affects model quality. We analyze the convergence of the internal optimizers underlying these models, comparing gradient descent and momentum variants, characterizing how chunk size constrains the stable learning rate range, and revealing a direct connection between optimizer convergence properties and downstream model performance. This enables optimizer-informed architecture design, where model configurations are guided by theoretical stability guarantees rather than empirical search. Imposed on each chunk, these guarantees give the stability-aware step, an internal learning rate computed from the keys of the chunk, which matches or outperforms the best value found by grid search in language modeling, for both optimizers, 
    
[^72]: 可微整数线性规划

    Differentiable Integer Linear Programming

    [https://arxiv.org/abs/2612.50582](https://arxiv.org/abs/2612.50582)

    提出DiffILO，一种无监督学习范式，通过新颖的概率建模将离散带约束的整数线性规划重新表述为连续、可微、无约束的优化问题，从而避免了监督方法中昂贵的训练标签生成成本以及训练目标与推理目标不一致的问题。

    

    机器学习（ML）技术在为整数线性规划（ILP）生成高质量解方面已展现出巨大潜力。然而，现有方法通常依赖监督学习范式，导致：（1）由于需要反复调用传统求解器来生成训练标签，训练成本高昂；（2）由于训练目标（最小化预测损失）与推理目标（生成高质量解）之间存在不一致，产生了看似合理却不可行的解。为应对这一挑战，我们提出了DiffILO（可微整数线性规划优化），这是一种用于学习求解ILP的无监督学习范式。具体而言，通过一种新颖的概率建模，DiffILO将ILP——离散且带约束的优化问题——重新表述为连续、可微且无约束的优化问题。这种重新表述使DiffILO能够同时求解……（摘要原文在此处截断）

    arXiv:2612.50582v1 Announce Type: new  Abstract: Machine learning (ML) techniques have shown great potential in generating high-quality solutions for integer linear programs (ILPs). However, existing methods typically rely on a supervised learning paradigm, leading to (1) expensive training cost due to repeated invocations of traditional solvers to generate training labels, and (2) plausible yet infeasible solutions due to the misalignment between the training objective (minimizing prediction loss) and the inference objective (generating high-quality solutions). To tackle this challenge, we propose DiffILO (Differentiable Integer Linear Programming Optimization), an unsupervised learning paradigm for learning to solve ILPs. Specifically, through a novel probabilistic modeling, DiffILO reformulates ILPs -- discrete and constrained optimization problems -- into continuous, differentiable, and unconstrained optimization problems. This reformulation enables DiffILO to simultaneously solve 
    
[^73]: State Mamba：具有动态脑对齐的时空脑电状态空间模型，用于跨被试表征学习

    State Mamba: Spatiotemporal EEG State-Space Model with Dynamic Brain Alignment for Cross-Subject Representation

    [https://arxiv.org/abs/2612.50570](https://arxiv.org/abs/2612.50570)

    提出了一种名为 State Mamba 的时空脑电状态空间模型，通过多通道 Mamba 架构联合建模并对齐空间与时间维度的大脑状态转移，从而学习跨被试一致且泛化的脑电表征。

    

    由于大脑活动中存在显著的被试间差异，跨被试脑电（EEG）解码仍然是一个根本性挑战，这阻碍了独立于被试的脑电模型的发展。尽管在提取跨被试不变特征方面已取得进展，但现有研究忽略了个体在相似认知或情绪状态下产生的共享神经反应，限制了其学习泛化且一致脑电表征的能力。为应对这些挑战，我们提出了 State Mamba，一种新颖的时空脑电状态空间模型，它显式地建模神经反应及其时空状态转移，以学习跨被试一致且泛化的表征。创新性地，State Mamba 从理论上构建了一种多通道 Mamba 架构，联合建模并对齐空间和时间维度上的大脑状态转移，为神经反应提供了具有原理支撑的分析方法。为增强时空特征（摘要在此处截断）……

    arXiv:2612.50570v1 Announce Type: new  Abstract: Cross-subject EEG decoding remains a fundamental challenge due to substantial inter-subject variability in brain activity, which hinders the development of subject-independent EEG models. Despite progress in extracting cross-subject invariant features, existing studies neglect the shared neural responses that arise under similar cognitive or emotional states across individuals, limiting their ability to learn generalized and consistent EEG representations. To address the challenges, we propose State Mamba, a novel spatiotemporal EEG state-space model that explicitly models neural responses and their spatiotemporal state transitions to learn consistent and generalized representations across subjects. Innovatively, State Mamba theoretically formulates a multi-channel Mamba architecture that jointly models and aligns spatial and temporal brain state transitions, supporting principled analysis of neural responses. To enhance spatiotemporal f
    
[^74]: 面向Transformer前馈网络的低功耗GELU诱导动态精度方法

    Low-Power GELU-Induced Dynamic Precision for Feed-Forward Networks in Transformers

    [https://arxiv.org/abs/2612.50566](https://arxiv.org/abs/2612.50566)

    该论文提出一种利用GELU激活函数低导数负值区域和近零输出集中特性来天然容忍量化误差的动态混合精度方案，对Transformer前馈网络的两个线性层分别进行INT4/INT8动态混合精度计算，从而显著降低计算与内存开销。

    

    前馈网络（FFN）在现代Transformer中占据了大量的计算和内存预算，然而针对缓解其开销而量身定制的动态混合精度技术仍在很大程度上未被充分探索。有趣的是，前馈网络中常用的平滑激活函数（如GELU）具有低导数的负值区域，天然地能够容忍更大的量化误差。利用这种误差衰减特性，我们的动态混合精度方案首先以低精度（INT4）评估前馈网络的第一线性层（FFN1），并对处于该误差衰减区间内的部分和动态跳过高精度（INT8）计算。此外，我们利用GELU输出集中于近零值的特点，通过将低精度计算应用于小幅值的输入激活，将这种混合精度方法进一步扩展到第二线性层（FFN2）。我们在GPT-2、Phi-1.5、GPT-J和Whisper上进行了大量实验……

    arXiv:2612.50566v1 Announce Type: cross  Abstract: Feed-forward networks (FFNs) consume a massive portion of the computation and memory budget in modern Transformers, yet dynamic mixed-precision techniques tailored to alleviate their overhead remain largely underexplored. Interestingly, the smooth activation functions (e.g., GELU) commonly utilized in FFNs feature low-derivative negative regions that can inherently tolerate larger quantization errors. Exploiting this error attenuation, our dynamic mixed-precision scheme initially evaluates the first FFN linear layer (FFN1) in low precision (INT4), dynamically bypassing high-precision (INT8) computations for partial sums within this error attenuation zone. Furthermore, we extend this mixed-precision approach to the second linear layer (FFN2) by applying low-precision computation to small-magnitude input activations, exploiting the near-zero concentration of GELU outputs. Extensive experiments across GPT-2, Phi-1.5, GPT-J, and Whisper de
    
[^75]: 枚举树集成模型的最大原因：复杂性与一种任意时刻可用的表格算法

    Enumerating the Maximal Reasons of Tree Ensembles: Complexity and an Anytime Tableau

    [https://arxiv.org/abs/2612.50564](https://arxiv.org/abs/2612.50564)

    该论文研究树集成解释中枚举全部“最大原因”（不可再扩大的充分盒子）这一开放问题，刻画了其计算复杂性——验证列表完备性属于 coNP 而识别单个最大原因是 D^P-完全的——并提出了一种任意时刻可停的表格算法。

    

    树集成模型为什么会对某个输入判定出某个类别？逻辑学的回答是：给出一个该输入所满足、且足以导出该类别的条件。随机森林和提升树都是将数值特征与阈值进行比较，因此最自然的条件是一个“盒子”，即在每一个特征上取一个区间。我们把足以保证决策成立的盒子称为一个“原因”；若该盒子中的任何区间都无法再扩大，则称之为“最大原因”。这正对应文献中基于覆盖度的素蕴含项解释，只是作用于对阈值进行排序的理论之上。一次决策可能存在许多最大原因，它们彼此互不包含。这些原因合在一起构成了完整的答案：仅凭包含关系即可判定输入附近任意一个盒子是否充分；而且任何在扩大过程中不会变差的度量，其最优值总能在这些最大原因中取得。如何枚举全部最大原因是文献中悬而未决的开放问题。我们研究该问题的计算复杂性：一个引理表明，验证一个最大原因列表的完备性属于 coNP，而识别单个最大原因则是 $D^P$-完全的；并给出……（原文摘要至此截断）

    arXiv:2612.50564v1 Announce Type: cross  Abstract: Why does a tree ensemble give this class to this input? Logic answers with a condition that the input satisfies and that suffices for the class. Random forests and boosted trees compare numerical features with thresholds, and the natural condition is a box: an interval for each feature. We call a sufficient box a reason, and a maximal reason if no interval of it can be widened: the coverage-based prime-implicant explanation of the literature, for the theory that orders the thresholds. A decision can have many maximal reasons, none containing another. Together they are the whole answer: they decide by containment whether any box around the input is sufficient, and every measure that widening never worsens has an optimum among them. Enumerating them is an open problem in the literature. We study its complexity: a lemma puts the completeness of a list of maximal reasons in coNP, although recognising one of them is $D^P$-complete, and give
    
[^76]: 合成书法何时有用？面向历史阿拉伯语文本识别迁移的受控研究

    When Does Synthetic Calligraphy Help? A Controlled Study of Transfer to Historical Arabic Text Recognition

    [https://arxiv.org/abs/2612.50554](https://arxiv.org/abs/2612.50554)

    该研究通过重复样本审计、按来源分组的数据划分和等优化预算的受控实验，系统评估了合成书法数据何时能真正提升对真实历史阿拉伯语文本的识别效果，揭示了以往研究中因数据泄漏和弱基线导致的收益高估风险。

    

    由书法字体渲染生成的合成文本行可以缓解带标注的历史阿拉伯语手稿稀缺的问题，但已报告的收益往往建立在混合了合成行与真实行的测试集、跨页面共享的数据划分或较弱的基线之上。我们探究合成书法数据何时能真正帮助识别器读取真实的历史阿拉伯语文本，实验使用了 HICMA 手稿行数据、CalligraNet 合成语料库，并将 Muharaf 集合作为零样本测试集。我们重建了 HICMA 数据集，进行了重复样本审计和按来源分组的划分（在随机行级划分中，78.1% 的测试行所来自的页面在训练集中也出现过；审计发现了 259 对重复样本，其中 57 对的转录文本相互冲突），并在相同优化预算下比较不同的训练方案，控制变量固定了数据量、真实行的比例和风格平衡；将页面层面与随机种子层面的不确定性分开衡量，配对对比则依据等效性边界来评判。

    arXiv:2612.50554v1 Announce Type: cross  Abstract: Synthetic text lines rendered from calligraphy fonts can ease the scarcity of annotated historical Arabic manuscripts, but reported benefits often rest on test sets that mix synthetic and real lines, on page-sharing splits or on weak baselines. We ask when synthetic calligraphy helps a recogniser read real historical Arabic, using the HICMA manuscript lines, the CalligraNet synthetic corpus and, as a zero-shot test, the Muharaf collection. We rebuild HICMA with a duplicate audit and a source-grouped split (in a random line-level split, 78.1% of test lines came from pages also represented in training; the audit identified 259 duplicate pairs, 57 with conflicting transcriptions), and compare training regimes at equal optimisation budgets with controls that fix the amount of data, the share of real lines and the style balance; uncertainty over pages and over seeds is separated, and paired contrasts are judged against an equivalence margin
    
[^77]: 一款60.6 mW、0.386 mm²的自动语音识别加速器：采用K/V局部令牌合并与相位感知调度

    A 60.6 mW 0.386 mm^2 Automatic Speech Recognition Accelerator with K/V Local Token Merging and Phase-Aware Scheduling

    [https://arxiv.org/abs/2612.50550](https://arxiv.org/abs/2612.50550)

    本论文提出一款功耗仅60.6 mW、面积0.386 mm²的低功耗自动语音识别加速器，通过仅在K/V投影输入上执行16令牌局部窗口令牌合并（KV-LTM）的算法优化，以及相位感知调度硬件设计（在KV-LTM阶段并行、其余阶段流水线调度双矩阵乘法引擎），显著降低了计算工作负载与外部数据访问开销。

    

    基于Transformer的模型以高精度彻底变革了自动语音识别（ASR），但其在边缘设备上的部署受到矩阵乘法工作负载和数据移动的双重严重制约。本文通过算法与硬件协同优化，提出了一种低功耗ASR加速器。在算法优化方面，利用Q/K/V输入的敏感性差异，仅在键和值投影的输入上，于16个令牌的局部窗口内执行令牌合并以降低工作负载，同时保留查询投影中的敏感输入以保证性能。在硬件设计方面，采用相位感知调度策略最小化外部数据访问：在KV-LTM阶段并行调度两个矩阵乘法引擎，在其余阶段以流水线方式运行，使中间数据可在引擎之间直接转发而无需访问外部存储器。模型权重的海量数据移动……（原文摘要在此处被截断）

    arXiv:2612.50550v1 Announce Type: cross  Abstract: Transformer-based models have revolutionized Automatic Speech Recognition (ASR) with high accuracy, but their deployment on edge devices is severely constrained by both the matrix-multiplication workload and data movement. This paper presents a low-power ASR accelerator through algorithm and hardware optimizations. The algorithm optimization exploits the sensitivity of Q/K/V inputs to merge tokens within a 16-token local window only on the inputs of the key and value projections (KV-LTM) for workload reduction, while retaining the sensitive inputs of the query projection for better performance. The hardware design minimizes external data access with phase-aware scheduling to schedule two matrix-multiplication engines in parallel during the KV-LTM phase and in a pipelined manner during the remaining phases, enabling intermediate data forwarding between engines without external memory access. The massive data movement of model weights is
    
[^78]: 聚焦何处至关重要：面向高效半稠密特征匹配的立方展开交互

    Where to Focus Matters: Cubic Unfolding Interaction for Efficient Semi-Dense Feature Matching

    [https://arxiv.org/abs/2612.50547](https://arxiv.org/abs/2612.50547)

    提出CUPID框架，通过立方展开扫描和先验引导交互Mamba模块，在线性复杂度下增强跨图像交互，实现高效的半稠密特征匹配。

    

    图像特征匹配在多视角之间建立可靠的对应关系，是相机位姿估计、三维重建和视觉定位的基础。近期的无检测器方法通过基于注意力的交互提升了精度，但这类设计存在大量计算冗余。Mamba 提供了一种线性复杂度的替代方案，然而现有的扫描策略主要是为单幅图像的表示学习设计的，缺乏对特征匹配所需的跨图像依赖关系的显式建模。为克服这些局限，我们提出了 CUPID，一种新颖的无检测器 Mamba 匹配框架，能够在线性复杂度的特征交互范式下增强跨图像交互。具体而言，立方展开扫描构建以参考为中心的跨图像扫描路径，以捕捉多样化的成对依赖关系，而先验引导交互 Mamba 模块则将状态传播引导至信息丰富的匹配区域。

    arXiv:2612.50547v1 Announce Type: cross  Abstract: Image feature matching establishes reliable correspondences across views and underpins camera pose estimation, 3D reconstruction, and visual localization. Recent detector-free methods improve accuracy through attention-based interaction, but such designs suffer from substantial computational redundancy. Mamba offers a linear-complexity alternative, yet existing scanning strategies are mainly designed for single-image representation learning and lack explicit modeling of cross-image dependencies required for feature matching. To overcome these limitations, we propose CUPID, a novel detector-free Mamba matching framework that enhances cross-image interaction under a linear-complexity feature interaction paradigm. Specifically, Cubic Unfolding Scan constructs reference-centered cross-image scan paths to capture diverse pairwise dependencies, while the Prior-guided Interaction Mamba Module steers state propagation toward informative matchi
    
[^79]: BB-GRPO：一种用于思维链压缩的非中心化简洁性奖励

    BB-GRPO: An Uncentered Brevity Bonus for Chain-of-Thought Compression

    [https://arxiv.org/abs/2612.50540](https://arxiv.org/abs/2612.50540)

    提出BB-GRPO，通过为正确推理轨迹添加非中心化的简洁性奖励来压缩思维链长度，避免了传统中心化长度奖励导致的准确率下降，在Qwen3.5-4B上将MATH-500准确率从50.0%提升至91.6-93.2%并显著缩短推理长度。

    

    推理模型在思维链上消耗大量token，这提高了推理成本。GRPO的若干长度感知变体对长度信号进行了中心化处理，导致较长但正确的推理轨迹获得负优势。我们观察到，在强压缩下这种规则会损失准确率：使用字面上的L-GRPO公式时，在150到200个训练轮次之间，MATH-500的准确率从90.2%下降到70.8%。我们提出BB-GRPO，它为正确推理轨迹的优势添加一个非负、非中心化的简洁性奖励（包括在同时包含错误轨迹的组中），奖励大小与该轨迹比其组内最长正确轨迹短多少成正比；该奖励由单一系数加权。奖励和策略损失仅在推理token上计算，这减少了每次更新中的token数量。在8192 token预算下使用Qwen3.5-4B和LoRA，BB-GRPO将MATH-500准确率从50.0%提升至91.6-93.2%，并大幅缩短了推理的中位长度……

    arXiv:2612.50540v1 Announce Type: cross  Abstract: Reasoning models spend many tokens on chain-of-thought, which raises inference cost. Several length-aware variants of GRPO center the length signal, so long but correct traces receive a negative advantage. We observe that under strong compression such a rule loses accuracy: with the literal L-GRPO formula, MATH-500 accuracy falls from 90.2% to 70.8% between 150 and 200 episodes. We propose BB-GRPO, which adds a non-negative, non-centered brevity bonus to the advantage of correct traces including in groups that also contain incorrect ones, proportional to how much shorter a trace is than the longest correct trace in its group; a single coefficient weights the bonus. The bonus and the policy loss are computed on reasoning tokens only, which reduces the number of tokens in each update. With Qwen3.5-4B and LoRA under an 8,192-token budget, BB-GRPO increases MATH-500 accuracy from 50.0% to 91.6-93.2% and cuts the median reasoning length fro
    
[^80]: 同步可穿戴智能手表与12导联心电图中的信号失真、ST段偏差与波形适配

    Signal Distortion, ST-Segment Bias, and Waveform Adaptation in Simultaneous Wearable Smartwatch and 12-Lead Electrocardiograms

    [https://arxiv.org/abs/2612.50537](https://arxiv.org/abs/2612.50537)

    该研究通过同步对比智能手表单导联与临床12导联心电图，发现信号差距的主要限制在于可穿戴设备的中频段增益偏差而非128 Hz采样率，并系统评估了心搏形态、ST段偏差及维纳滤波器与残差CNN等波形适配方法。

    

    消费级可穿戴智能手表记录的是单导联（I导联）心电图，而参考算法依赖于诊断级12导联记录仪。为了量化由此产生的信号差距，本研究分析了32名健康成年人在运动前后静息状态下同时记录的647条30秒Garmin Venu 3 I导联心电波形（128 Hz）与Mason-Likar 12导联心电图（500 Hz），共获得601对对齐数据，但不含临床医生裁定的诊断结果。研究采用交叉谱分析刻画有效通带；使用Pan-Tompkins和Hilbert包络检测器评估心搏形态、ST段偏差和30秒心率变异性（HRV）；并通过8折按受试者分组的交叉验证，将鲁棒维纳滤波器与拥有6,481个参数的一维残差卷积神经网络（ResCNN）进行比较。结果显示，临床级I导联在64 Hz以上的能量中位数仅为0.0007%（均值0.001%），从而排除了128 Hz采样率是主要限制因素的可能性。相反，该可穿戴设备表现出线性中频段增益（5-22 Hz，中位数+0.96 dB，相干性0.887）以及陡峭的……（原文摘要在此处被截断）

    arXiv:2612.50537v1 Announce Type: cross  Abstract: Consumer wearable smartwatches record single-lead (Lead I) ECGs, whereas reference algorithms rely on diagnostic 12-lead recorders. To quantify the resulting signal gap, this study analyzes 647 thirty-second Garmin Venu 3 Lead I tracings (128 Hz) recorded simultaneously with Mason-Likar 12-lead ECGs (500 Hz) from 32 healthy adults at rest before and after exercise, yielding 601 aligned pairs without clinician-adjudicated diagnoses. Cross-spectral analysis characterizes the effective passband; beat morphology, ST-segment bias, and 30 s HRV are evaluated with Pan-Tompkins and Hilbert-envelope detectors; and 8-fold subject-grouped cross-validation compares robust Wiener filters with a 6,481-parameter 1D residual CNN (ResCNN). Median clinical Lead I energy above 64 Hz is 0.0007% (mean 0.001%), ruling out 128 Hz sampling as the primary limit. Instead, the wearable shows linear midband gain (5-22 Hz, median +0.96 dB, coherence 0.887), a stee
    
[^81]: 流形上高斯尺度混合核的低维嵌入

    Low-Dimensional Embeddings for Gaussian Scale-Mixture Kernels on Manifolds

    [https://arxiv.org/abs/2612.50511](https://arxiv.org/abs/2612.50511)

    该论文证明了在正可达半径的紧致子流形上保持高斯尺度混合核距离所需的随机傅里叶特征数量仅由内在维度、核尺度下的流形体积和混合测度尾部决定，与环境维度和点数无关，并对高斯核给出了紧致不可改进的 $O(\varepsilon^{-2}d)$ 特征数上界。

    

    随机傅里叶特征（RFF）通过一个低维的显式欧几里得嵌入来替代平移不变核。我们提出这样一个问题：对于高斯尺度混合核——这一类核包含高斯核、柯西核、有理二次核和Matérn核——需要多少个特征，才能将具有正可达半径的紧致 $d$ 维子流形 $\mathcal{M}\subset\mathbb{R}^N$ 上任意一对点之间的核距离保持到 $1\pm\varepsilon$ 的因子范围内。我们证明，所需特征的数量由内在维度 $d$、在核尺度下度量的 $\mathcal{M}$ 的体积以及混合测度的尾部行为共同决定；它既不依赖于环境维度 $N$，也不依赖于点的数量。对于高斯核，$O(\varepsilon^{-2}d)$ 个特征（外加一个对数体积项）即已足够，并且其对 $d$ 和 $\varepsilon$ 的依赖是紧致的。混合测度具有有限一阶矩是必要且充分的（摘要在此处截断）。

    arXiv:2612.50511v1 Announce Type: cross  Abstract: Random Fourier features (RFF) replace a shift-invariant kernel by an explicit Euclidean embedding of low dimension. We ask how many features are needed to preserve the kernel distance between every pair of points of a compact $d$-dimensional submanifold $\mathcal{M}\subset\mathbb{R}^N$ of positive reach, up to a factor $1\pm\varepsilon$, for Gaussian scale-mixture kernels, a class that contains the Gaussian, Cauchy, rational-quadratic and Mat\'ern kernels.   We show that the number of features is governed by the intrinsic dimension $d$ and the volume of $\mathcal{M}$ measured at the kernel scale, together with the tail of the mixing measure; it depends neither on the ambient dimension $N$ nor on the number of points. For the Gaussian kernel, $O(\varepsilon^{-2}d)$ features suffice up to a logarithmic volume term, and the dependence on $d$ and $\varepsilon$ is tight. A finite first moment of the mixing measure is necessary and sufficien
    
[^82]: 图兰朵协议：自我更新的推理基准

    The Turandot Protocol for Self-Renewing Reasoning Benchmarks

    [https://arxiv.org/abs/2612.50506](https://arxiv.org/abs/2612.50506)

    提出Turandot自我更新评估协议，让语言模型通过“既出题又解题”的方式持续生成更具挑战性的推理基准，并验证了模型解题能力与其出题难度之间的强相关性。

    

    固定的推理基准会随着语言模型能力的提升而迅速饱和，且已发布的题目可能会进入后续模型的预训练数据中。我们研究了日益强大的模型能否为其“同伴”生成更具挑战性的推理问题。在Turandot——我们提出的语言模型推理评估自我更新协议中，参与者既出题也解题，回归的模型可跨锦标赛关联分数。我们设计了25个推理任务族，涵盖构造、规划、演绎、归纳和溯因，并配有筛选提议问题和评分解答的程序。在三次锦标赛中，我们对44个模型配置在5,235个计分任务上的111,126次尝试进行了评分。在所有三次锦标赛中，解题者的能力与其所出题目的难度呈强相关（Spearman's rho = 0.89 至 0.92）。

    arXiv:2612.50506v1 Announce Type: new  Abstract: Fixed reasoning benchmarks can quickly saturate as language models improve, and published problems may enter the pretraining data of later models. We investigate whether increasingly capable models can generate progressively more challenging reasoning problems for their peers. In Turandot, our self-renewing protocol for evaluating reasoning in language models, participants both write and solve problems, and returning models link scores across tournaments. We designed 25 reasoning task families covering construction, planning, deduction, induction and abduction, with programs that screen proposed problems and grade solutions. Across three tournaments, we graded 111,126 attempts by 44 model configurations on 5,235 scored tasks. Across all three tournaments, solver ability correlated strongly with the difficulty of authored tasks (Spearman's rho = 0.89 to 0.92).
    
[^83]: 多模态智能体记忆中聚合准确率所隐藏的问题

    What Aggregate Accuracy Hides in Multimodal Agent Memory

    [https://arxiv.org/abs/2612.50504](https://arxiv.org/abs/2612.50504)

    该论文提出MM-MemAudit干预式审计框架，揭示单一聚合准确率掩盖了多模态智能体记忆系统在存储、检索和推理各阶段的具体故障，并通过大规模评估发现各环节普遍存在的瓶颈。

    

    单一的端到端准确率均值已成为多模态智能体记忆评估事实上的黄金标准。然而，一个汇总分数会混淆不匹配的实验设置，在相同条件下抵消相反方向的答案变化，并掩盖存储、检索和推理各环节中的错误。直接检查存储的文本声明既无法在图结构、分层摘要和视觉指针等形式之间推广，也无法捕捉检索到的图像与文本在有限预算下如何交互。我们提出MM-MemAudit，一个基于干预的框架，通过测试答案在匹配的截断长度与预算、受控图像加载以及直接使用真实历史记录等条件下如何变化来定位故障。对11个系统和三个开源视觉语言模型在四个基准上的评估揭示了每个阶段的瓶颈。在存储方面，一旦通过统一的截断和字幕生成器消除了排名逆转，五个8B摘要智能体在各基准上花费了3-4倍的写入令牌，却仍未能……（原文摘要在此处截断）

    arXiv:2612.50504v1 Announce Type: new  Abstract: A single end-to-end accuracy mean has become the de facto gold standard for multimodal agent memory. Yet one summary score conflates mismatched setups, cancels opposing answer changes under aligned conditions, and hides errors across storage, retrieval, and reasoning. Direct inspection of stored textual claims neither generalizes across graphs, layered summaries, and visual pointers nor captures how retrieved images and text interact under bounded budgets. We introduce MM-MemAudit, an intervention-based framework that locates failures by testing how answers change under matched cutoffs and budgets, controlled image loads, and direct ground-truth history. Evaluating 11 systems and three open vision-language models across four benchmarks uncovers bottlenecks at every stage. In storage, once aligned cutoffs and captioners remove ranking reversals, five 8B summarization agents spend 3-4x as many write tokens across benchmarks yet fail to bea
    
[^84]: 矩匹配蒸馏：哪些矩能给出可靠的学生更新？

    Moment-Matching Distillation: Which Moments Give Reliable Student Updates?

    [https://arxiv.org/abs/2612.50500](https://arxiv.org/abs/2612.50500)

    该论文刻画了矩匹配蒸馏中教师前缀上哪些矩能可靠指导学生更新，证明在固定正行权重与精确无正则化Bellman拟合下，最多k+1个额外冻结特征即可对每个终止奖励恢复教师-学生回报差距及其沿k个方向的导数（即使残差非零），且该特征数量是紧的。

    

    教师前缀上的哪些矩能告诉学生该如何更新？在有限的生成树上，两个评论者可以在每个拟合值和Bellman残差上完全一致，却对同一回报给出效果截然相反的更新步骤。我们刻画了固定表示能够恢复教师-学生回报差距或其导数的终止奖励类别。在使用固定正行权重和精确的、未正则化的Bellman拟合时，最多 $k+1$ 个额外的冻结特征即可在一个策略下为每个终止奖励恢复该差距及其沿 $k$ 个选定方向的导数，即使残差非零。对于规定的拟合和读出方式，这一特征数量是紧的。对于已知的奖励族，我们通过最小化最大的线性化拟合差距来选择学生的一步更新。真实最坏差距的一个界将学生可实现的下降量与拟合误差、求解器误差和曲率误差分离开来。在 $T$ 个执行步骤中，使用精确模型和求解、有界曲率……（摘要原文在此处截断）

    arXiv:2612.50500v1 Announce Type: new  Abstract: Which moments on teacher prefixes tell a student how to update? On a finite generation tree, two critics can agree on every fitted value and Bellman residual yet give steps with opposite effects on the same return. We characterize the terminal rewards for which a fixed representation recovers the teacher-student return gap or its derivative. With fixed positive row weights and an exact, unregularized Bellman fit, at most $k+1$ additional frozen features recover the gap and its derivatives along $k$ chosen directions at one policy for every terminal reward, even when the residuals are nonzero. This count is sharp for the prescribed fit and readout. For a known reward family, we choose one student step by minimizing the largest linearized fitted gap. A bound on the true worst gap separates the decrease available to the student from fitting, solver and curvature errors. Over $T$ executed steps with exact models and solves, bounded curvature
    
[^85]: 仅抽样耦合与保留的一次抽取

    Sample-Only Coupling with a Retained Draw

    [https://arxiv.org/abs/2612.50499](https://arxiv.org/abs/2612.50499)

    该论文解决了仅凭抽样将已保留的一次抽取与另一分布抽取精确匹配的问题：证明了硬上限下最优失配等于两经验分布间的期望全变差（可由循环匹配器达到），并在平均预算下给出两个下界以及一条无需秩和概率、按发现顺序学习标签的规则，该规则在幂律情形下于两种约束中均达到最优阶。

    

    来自未知分布的一次抽取已经记录在案。如果我们只能进行抽样，那么能在多大频率上将它与来自第二个分布的一次精确抽取相匹配？在硬性上限约束下，最小可能的不匹配等于两个经验分布之间的期望全变差；一个循环匹配器可以达到该值，并且常常提前停止。在平均预算约束下，我们证明了两个下界，并给出一条按发现顺序学习标签的规则；在幂律分布上，无论各标签相等还是每个标签按固定相对量变化，该规则都在两种约束下达到最优阶。这条规则既不需要秩，也不需要概率。在模型答案的重放实验中，固定的先导策略能以相近开销换得比发现更多的一致性；而在相似花费下与固定的环策略相比，其优势很小，且会随预算变化而改变正负号。

    arXiv:2612.50499v1 Announce Type: new  Abstract: One draw from an unknown distribution is already on file. How often can we match it with an exact draw from a second distribution if we can only sample? Under a hard cap the least possible mismatch is the expected total variation between two empirical distributions. A cyclic matcher attains it and often stops early. Under a mean budget we prove two lower bounds and give a rule that learns labels in order of discovery. It attains the optimal order under both constraints on power laws, at equality and when every label changes by a fixed relative amount. The rule needs neither ranks nor probabilities. In replays of model answers, a fixed pilot can buy more agreement than discovery. Against a fixed ring at similar spending, its advantage is small and changes sign with the budget.
    
[^86]: 解析冗余与故障检测的基本极限：信息论视角

    Analytical redundancy and the fundamental limits of fault detection: An information-theoretic perspective

    [https://arxiv.org/abs/2612.50484](https://arxiv.org/abs/2612.50484)

    本文从信息论角度刻画了故障检测的基本极限，将标签熵分解为四个贡献项，并区分了基于残差的分类器超额对数损失的三个来源，从而量化了物理约束能提供的诊断信息量，并证明了约束数量本身无法决定其诊断价值。

    

    一个物理约束可能在正常运行和故障运行下都成立。检测器能从这样的约束中恢复多少诊断信息？我们要求残差在每个合法状态下具有相同的分布，并保留精确的可行性检查。我们将标签熵分解为四个贡献项，分别度量可行性揭示了什么、残差增加了什么、其余测量增加了什么以及仍存在哪些不确定性。对于使用残差的分类器，我们区分了超额对数损失的三个来源，它们分别来自对残差的限制、所选残差以及预测的概率。我们还证明了为什么仅仅计算独立约束的数量无法确定其诊断价值。

    arXiv:2612.50484v1 Announce Type: new  Abstract: A physical constraint can hold under both normal and faulty operation. How much diagnostic information can a detector recover from such constraints? We require a residual to have the same distribution at every legitimate state and to preserve an exact feasibility check. We split label entropy into four contributions. They measure what feasibility reveals, what the residual adds, what the remaining measurements add and what remains uncertain. For a classifier that uses the residual, we separate three sources of excess logarithmic loss. They arise from the restriction on residuals, the chosen residual and the predicted probabilities. We also show why counting independent constraints cannot determine their diagnostic value.
    
[^87]: 检查临床风险模型中的方向性逆转与不相容的嵌套结果

    Checking Clinical Risk Models for Directional Reversals and Incompatible Nested Outcomes

    [https://arxiv.org/abs/2612.50454](https://arxiv.org/abs/2612.50454)

    该研究提出了两种患者内部一致性检查方法（方向性逆转与不相容的嵌套结果概率），系统评估了七类临床风险模型，发现回归模型和单调约束的梯度提升树产生的逻辑矛盾远少于无约束树模型和表格基础模型。

    

    临床预测系统可能为同一名患者给出的14天死亡率高于6个月死亡率，即使预测风险随病情恶化从不下降。我们在七个模型家族中评估了两种患者内部的检查方法——方向性逆转和不相容的嵌套结果概率——包括：线性逻辑回归、符号约束逻辑回归和样条逻辑回归、无约束和单调梯度提升树，以及两个表格基础模型（TabPFN-3.5和TabICL-v2）。在国际卒中试验中（训练集4,217名患者，1991-1993年；评估集7,490名患者，来自365家医院，1994年至1995年3月），分别拟合了14天死亡、6个月死亡以及6个月死亡或依赖三个结局的模型。较窄结局概率超过较宽结局概率大于1个百分点（pp）的情况：无约束树模型中有82名患者（1.09%），单调树为36名（0.48%），TabPFN-3.5为14名（0.19%），TabICL-v2为20名（0.27%），而回归模型低于0.07%（少于5例）。单调树通过……（摘要原文在此处截断）

    arXiv:2612.50454v1 Announce Type: cross  Abstract: A clinical prediction system can assign higher 14-day than 6-month mortality to the same patient even when predicted risks never fall as severity worsens. We evaluated two within-patient checks -- directional reversals and incompatible nested-outcome probabilities -- across seven model families: linear, sign-constrained and spline logistic regression, unconstrained and monotone gradient-boosted trees, and two tabular foundation models (TabPFN-3.5 and TabICL-v2). In the International Stroke Trial (4,217 training patients, 1991-1993; 7,490 evaluation patients across 365 hospitals, 1994-1995-03), separate models were fitted for 14-day death, 6-month death, and 6-month death or dependency. A narrower outcome exceeded a broader one by >1 percentage point (pp) in 82 patients (1.09%) for unconstrained trees, 36 (0.48%) for monotone trees, 14 (0.19%) for TabPFN-3.5, 20 (0.27%) for TabICL-v2, and <0.07% (<5) for regression. Monotone trees passe
    
[^88]: 准确的插补可能产生有偏的统计估计

    Accurate imputations can yield biased statistical estimates

    [https://arxiv.org/abs/2612.50444](https://arxiv.org/abs/2612.50444)

    该研究通过在神经心理学数据上对七种插补方法进行大规模基准测试，证明了逐点重建误差最低（即“最准确”）的插补仍可能产生有偏的统计估计，且不同的插补聚合策略甚至会反转效应量偏差的方向。

    

    插补方法通常通过逐点重建误差来评估，但科学推断依赖于补全数据的统计特性。我们使用来自四个数据集、36种缺失设置下的116,381次神经心理评估访视，对七种方法进行了基准测试。ReMasker在34种设置中取得了最低的均方误差，而条件扩散模型在全部36种设置中取得了最低的连续排序概率得分和逐特征Wasserstein距离。这些方法在诊断组效应量以及评分低于认知筛查阈值的评估访视比例上引起了不同的失真。在计算效应量之前对五个扩散模型生成的插补结果取平均，虽然改善了逐点重建效果，但相对于在全部15个诊断比较中分别计算效应量后再取平均，在50%和75%缺失率下，这种做法会使中位效应量偏差的方向发生反转。

    arXiv:2612.50444v1 Announce Type: new  Abstract: Imputation is often evaluated through pointwise reconstruction error, although scientific inference depends on statistical properties of completed data. We benchmarked seven methods using 116,381 neuropsychological assessment visits across four datasets and 36 missingness settings. ReMasker achieved the lowest mean squared error in 34 settings, whereas a conditional diffusion model achieved the lowest continuous ranked probability score and feature-wise Wasserstein distance in all 36. The methods induced different distortions in diagnostic-group effect sizes and in the proportion of assessment visits with scores below cognitive screening cutoffs. Averaging five diffusion-generated imputations before calculating effect sizes improved pointwise reconstruction but reversed the direction of median effect-size bias relative to averaging effect sizes calculated separately in all 15 diagnostic comparisons at both 50% and 75% missingness. Our fi
    
[^89]: 材料科学家智能体：用于晶体发现的强化学习

    The Materials Scientist Agent: Reinforcement Learning for Crystal Discovery

    [https://arxiv.org/abs/2612.50434](https://arxiv.org/abs/2612.50434)

    该论文开发了一个基于大语言模型的材料科学家智能体，通过强化学习训练40亿参数模型进行有针对性的晶体搜索，将稳定、独特且新颖结构的发现率相比监督微调提高了近一倍。

    

    发现新的无机晶体可以被视为一个搜索问题，其中评估只能揭示候选材料是否稳定，却无法说明如何改进它。为此，我们开发了一个基于大语言模型的智能体，并训练了一个40亿参数的模型来进行有针对性的材料搜索。我们为模型提供计算工具，让它以Wyckoff（维科夫）表示法提出候选材料，检查其新颖性，并在多轮交互中评估其稳定性和性质。为了防止智能体重复提交同一个好材料，我们将一组尝试一起评分，并在重复结构之间分配信用。我们在来自MP-20的域内成分、来自WBM的域外成分以及带隙目标上进行评估，并使用保留的机器学习原子间势（MLIP）来判定每一个结构。在已知和未知成分上，强化学习将稳定、独特且新颖（S.U.N.）结构的发现率相比监督微调提高了近一倍，所得的40亿参数智能体的表现优于GLM-5.3 Flash，并几乎媲美Gemini（摘要在此处截断）。

    arXiv:2612.50434v1 Announce Type: cross  Abstract: Discovering new inorganic crystals can be seen as a search problem, where the evaluation reveals if a candidate is stable, but not how to improve it. For this purpose, we develop an LLM-based agent and train a 4B model to do targeted materials search. We give the model computational tools, have it propose candidates in a Wyckoff representation, check their novelty, and evaluate their stability and properties over multiple turns. To stop the agent from resubmitting one good material, we score a group of attempts together and split credit between repeated structures. We evaluate on in-domain compositions from MP-20, out-of-domain from WBM, and band-gap targets, judging every structure with held-out MLIPs. Reinforcement learning nearly doubles the rate of stable, unique, and novel (S.U.N.) structures over supervised fine-tuning, on known and unknown compositions, and the resulting 4B agent outperforms GLM-5.3 Flash and nearly matches Gemi
    
[^90]: 一次前向，多头并用：校准LLM探针何时物有所值？

    Many Heads, One Pass: When Are Calibrated LLM Probes Worth Their Cost?

    [https://arxiv.org/abs/2612.50433](https://arxiv.org/abs/2612.50433)

    本文系统评估了在冻结LLM隐藏状态上训练的校准线性探针组的准确性、标签需求与运行成本，发现共享单次前向传递可带来38-48%的推理省时，但其收益大小取决于是否要求每个探针都维持自身的质量标准。

    

    许多应用需要对同一输入做出多个分类决策。一种自然的方法是将冻结的大型语言模型（LLM）运行一次，并在其隐藏状态上为每个决策训练一个小型分类器，但目前尚不清楚这种做法何时值得付出运行LLM的成本。我们研究了校准线性探针组，主要以文本为对象，并在图像和视频上进行了小型压力测试，探究它们的准确度如何、需要多少标注数据以及运行成本是多少。共享单次前向传递所节省的成本取决于必须保护谁的模型质量。在探索性实验中，当允许平均验证集ROC曲线下面积（AUROC）最多下降0.005时，让每个探针在同一个共享层停止可使估计推理时间减少38-48%；而当每个探针都必须保持在那一限制之内时，节省仅为0-16%。当每个探针仅有48条标注记录时，始终使用相同的全深度表示比我们的规则策略获得了更高的平均AUROC。

    arXiv:2612.50433v1 Announce Type: new  Abstract: Many applications need several classification decisions about the same input. One natural approach is to run a frozen large language model (LLM) once and train a small classifier on its hidden states for each decision. It is unclear when this is worth the cost of running the LLM. We study banks of calibrated linear probes, mainly on text, with small stress tests on images and video. We ask how accurate they are, how many labels they need and what they cost to run. How much a shared pass saves depends on whose quality must be protected. In exploratory experiments, stopping every probe at one shared layer cut estimated inference time by 38-48% when the average validation area under the ROC curve (AUROC) was allowed to drop by at most 0.005. When every probe had to stay within that limit, the saving was only 0-16%. With 48 labelled records per probe, always using the same full-depth representation gave a higher average AUROC than our rule f
    
[^91]: 联合遗憾与损失准则下迁移学习系统中的组件替换

    Component Replacement in Transfer Learning Systems Under Joint Regret and Loss Criteria

    [https://arxiv.org/abs/2612.50428](https://arxiv.org/abs/2612.50428)

    该论文研究迁移学习系统中替换学习组件时必须保留多少源历史的问题，并给出了精确界：在“遗憾优先”选择下需要 $r+s+2n-1$ 条历史，而在保留所有遗憾-损失权衡的要求下需要 $r+s+n$ 条历史。

    

    当一个学习组件被替换时，操作者可能要求新系统匹配某个选定的遗憾与损失的平衡，或保留所有可实现的权衡。那么，哪些源历史必须保持可用以证明失败？我们研究有限确定性系统，其中操作者在选择策略之前先观察幸存的库。考虑 $n\ge2$ 个可能的世界、至多 $s$ 个原始观测单元，以及由至多 $r$ 个历史所支持的稳定拟合。如果每个非空子库都是可采纳的，则更强的要求会承认更小的最坏情况见证集合。对于“遗憾优先”的选择，精确界为 $r+s+2n-1$；对于“保留所有权衡”，精确界为 $r+s+n$。选定单个点可能需要额外的历史来确立其持续的最优性。当仅观测划分变粗时，在 $2\le s\le n$ 的条件下，两个精确界之间的差为一。在基于共享均值的 Lipschitz 依赖下，完整比较允许……（原文摘要在此处截断）

    arXiv:2612.50428v1 Announce Type: new  Abstract: When a learning component is replaced, an operator may require the new system to match a chosen balance of regret and loss or to preserve every attainable tradeoff. Which source histories must remain available to demonstrate failure? We study finite deterministic systems in which the operator observes the surviving library before choosing a policy. Consider $n\ge2$ possible worlds, at most $s$ original observation cells and a stable fit supported by at most $r$ histories. If every nonempty sublibrary is admissible, the stronger requirement admits the smaller worst-case witness. The sharp bounds are $r+s+2n-1$ for a regret-first selection and $r+s+n$ for all tradeoffs. Selecting one point can require additional histories to establish its continued optimality. When only the observation partition coarsens, the difference between the sharp bounds is one for $2\le s\le n$. Under Lipschitz dependence on a shared mean, the full comparison admit
    
[^92]: 先适应，后认证：基于知识图谱基础模型在未见图上的阶段解耦选择性预测

    Adapt, Then Certify: Stage-Decoupled Selective Prediction with Knowledge Graph Foundation Models on Unseen Graphs

    [https://arxiv.org/abs/2612.50418](https://arxiv.org/abs/2612.50418)

    该论文提出“先适应后认证”的阶段解耦选择性预测框架，先用预训练目标对未见图进行无标签适应，再用部分标签预算验证模型高置信答案的准确性并拟合排序线性门控，最后通过独立标签校准的保形选择返回错误率有上界的答案子集。

    

    知识图谱基础模型能够在未见过的图上回答链接预测查询，但不会指明哪些答案是正确的。有限样本证书可以返回一个错误率有上界的答案子集。现有的认证选择方法保持模型固定不动，当排名靠前的预测经常出错时，只能认证很少的答案；而在有标签查询上调优模型则会消耗掉本应用于认证的标签。我们提出了一个阶段解耦框架，将无标签适应与认证选择相结合。该方法首先利用模型的预训练目标将其适应到目标图的已知事实上；然后花费部分标签预算来检验适应后模型最有把握的答案是否准确（不准确则弃权），并拟合一个对查询进行排序的线性门控；最后，通过在前序阶段未曾读取过的均匀采样标签上校准的保形选择来决定返回哪些答案。模型和门控可以……（摘要原文在此处截断）

    arXiv:2612.50418v1 Announce Type: cross  Abstract: Knowledge graph foundation models answer link-prediction queries on unseen graphs but do not indicate which answers are correct. A finite-sample certificate returns a subset of answers with a bounded error rate. Existing certified selection methods hold the model fixed, certifying few answers when top-ranked predictions are often wrong, whereas tuning on labeled queries consumes labels needed for certification. We propose \method{}, a stage-decoupled framework combining label-free adaptation with certified selection. \method{} first adapts the model to the target graph's known facts with its pretraining objective. It then spends part of the label budget to check that the adapted model's most confident answers are accurate, abstaining otherwise, and to fit a linear gate that ranks queries. Finally, conformal selection calibrated on uniformly sampled labels unread by earlier stages decides which answers to return. The model and gate can 
    
[^93]: 基于在线产品设计的最优鲁棒定价

    Optimal Robust Pricing via Online Product Design

    [https://arxiv.org/abs/2612.50413](https://arxiv.org/abs/2612.50413)

    本文研究对抗者最多干扰C轮购买决策的鲁棒定价问题，借助在线产品设计中的遗憾最优探索技术，证明了确定性算法的最优遗憾为 Θ(C + (C+1)log log T / log(C+2))。

    

    我们研究确定性鲁棒定价问题，其中卖家反复向拥有共同但未知估值的买家提供同一商品。在每一轮中，卖家公布一个价格，并且只能观察到买家是否购买了该商品。特别是，卖家必须面对以下权衡：公布低于估值的价格所获得的收益低于其本可收取的金额，而公布高于估值的价格则会导致错失交易。在鲁棒定价中，卖家还必须考虑到对抗者在T轮中最多可以干扰C轮购买决策的可能性。我们证明，当卖家已知C时，确定性算法的最优遗憾为 Θ(C + (C+1)log log T / log(C+2))，对每一个 0 ≤ C ≤ T 均成立。我们的方法建立在独立的在线产品设计问题之上，在该问题中卖家同时选择产品及其价格。具体而言，我们为该问题开发了一种遗憾最优的探索程序，并……

    arXiv:2612.50413v1 Announce Type: new  Abstract: We study deterministic robust pricing, where a seller repeatedly offers a good to buyers who share a common but unknown valuation. At each round, the seller posts a price and observes only whether the buyer purchases the good. In particular, the seller has to face the following trade-off: posting a price below the valuation earns less than the seller could have charged, while posting a price above it leads to a missed sale. In robust pricing, the seller must also account for the possibility that an adversary corrupts the purchase decision in up to $C$ of the $T$ rounds. We show that, when the seller knows $C$, the optimal regret for deterministic algorithms is $\Theta\left(C+\frac{(C+1)\log\log T}{\log(C+2)}\right)$ for every $0\le C\le T$. Our approach builds on independent online product design, where the seller chooses both a product and its price. Specifically, we develop a regret-optimal exploration procedure for this problem and ad
    
[^94]: 超越数据集边界：基于注意力引导、自然启发模糊优化与解剖特征融合的脑肿瘤分析

    Beyond Dataset Boundaries: Attention-Guided Brain Tumor Analysis with Nature-Inspired Fuzzy Optimization and Anatomical Feature Fusion

    [https://arxiv.org/abs/2612.50407](https://arxiv.org/abs/2612.50407)

    该论文提出了一种结合注意力引导分割RoI扩展、解剖特征融合、模糊分类层与自然启发ALHO优化算法的脑肿瘤分类框架，通过跨数据集泛化验证有效克服了传统两阶段框架的类间相似性、类别重叠及过拟合问题，提升了临床异质性场景下的泛化性能。

    

    arXiv:2612.50407v1 公告类型：交叉。摘要：两阶段分割与分类框架通常产生清晰边界的预测结果，这限制了卷积神经网络（CNN）应对脑肿瘤MRI中类间相似性与类内变异性，以及基于形态特征的肿瘤类别重叠问题的能力。该方法仍然容易受到多数类偏差和数据集特异性过拟合的影响，这些因素共同削弱了其在临床异质性场景中的泛化能力。为解决这一空白，我们的工作提出了一种形态融合的手工特征与深度特征相结合的分类任务，采用基于规则的模糊分类层（FCL）和自然启发的Adam豹狩猎优化（ALHO）机制。注意力分割引导的肿瘤感兴趣区域（RoI）扩展策略为该框架提供了支撑，该框架经过训练、评估与测试，重点强调基于跨数据集的泛化性能，以克服传统两阶段框架泛化能力不足的问题，同时……

    arXiv:2612.50407v1 Announce Type: cross  Abstract: The two-stage segmentation and classification frameworks often yield crisp-boundary predictions that limit the ability of CNNs to address inter-class similarity and intra-class variability, as well as morphological feature-based tumor-class overlap, in brain tumor MRI. This remains susceptible to majority-class bias and dataset-specific overfitting, which collectively undermine its generalizability in clinically heterogeneous scenarios. To address this gap, our work proposes a morphologically fused Hand-Crafted (HC) deep feature classification task using a rule-based Fuzzy Classification Layer (FCL) and a nature-inspired Adam Leopard Hunting Optimization (ALHO) mechanism. An attentive segmentation-guided tumor RoI expansion strategy facilitates this framework, which is trained, evaluated, and tested, emphasizing cross-dataset-based generalization performance to overcome the poor generalizability of traditional two-stage frameworks, whi
    
[^95]: CytoMemOmics：一种用于多组学细胞因子扰动响应预测的记忆增强虚拟细胞智能体

    CytoMemOmics: A Memory-Augmented Virtual Cell Agent for Multi-Omics Cytokine Perturbation Response Prediction

    [https://arxiv.org/abs/2612.50396](https://arxiv.org/abs/2612.50396)

    该研究提出CytoMemOmics，一种结合机制记忆与实验记忆的记忆增强型虚拟细胞智能体，利用多模态Transformer联合预测细胞因子扰动在多组学层面的细胞响应。

    

    虚拟细胞模型旨在预测细胞如何响应扰动。细胞因子扰动会激活受体介导的信号通路，从而调节基因表达及下游蛋白质变化，这对免疫反应和细胞间通讯至关重要。尽管近期在预测转录响应方面取得了进展，但如何建模细胞因子信号的传播及其在不同模态间诱导的变化仍具挑战性。在此，我们提出CytoMemOmics，一种用于多组学细胞因子扰动响应预测的记忆增强虚拟细胞智能体。其中，机制记忆从生物学先验中捕获共享的信号机制，并使信号传播适配具体的细胞环境；实验记忆则检索并聚合跨供体和扰动条件的历史实验响应，以指导响应预测。基于多模态Transformer，CytoMemOmics可联合预测转录……（摘要原文在此处截断）

    arXiv:2612.50396v1 Announce Type: new  Abstract: Virtual cell models aim to predict how cells respond to perturbations. Cytokine perturbations activate receptor-mediated signaling pathways that regulate gene expression and downstream protein changes, which are important to immune responses and intercellular communication. Despite recent advances in predicting transcriptional responses, modeling how cytokine signals propagate and induce changes across modalities remains challenging. Here, we introduce CytoMemOmics, a memory-augmented virtual cell agent for multi-omics cytokine perturbation response prediction. Mechanism Memory captures shared signaling mechanisms from biological priors and adapts signal propagation to the cellular context. Experiment Memory retrieves and aggregates historical experimental responses across donors and perturbation conditions to guide response prediction. Building on a multimodal Transformer, CytoMemOmics jointly predicts perturbation responses in the tran
    
[^96]: 更多步骤并无帮助：克服时间序列扩散模型中的采样偏差

    More Steps Do Not Help: Overcoming Sampling Bias in Time-Series Diffusion Models

    [https://arxiv.org/abs/2612.50395](https://arxiv.org/abs/2612.50395)

    该论文发现时间序列扩散模型的采样偏差源于采样状态偏离统计特性已知的加噪训练数据，并提出前向边缘校准（FMC/FMC+）方法，在不需重新训练或额外网络评估的情况下将 Context-FID 显著降低59%至74%。

    

    时间序列扩散模型的快速求解器旨在通过约20次网络评估达到与数百步采样器相当的生成效果。在六个模型系列和十一个数据集上，我们发现最好的快速求解器已经做到了这一点，但在其中四个系列中，无论快速求解器还是长步采样器都无法匹配真实数据的均值和功率谱。其主要原因是采样状态会偏离加噪训练数据，而加噪训练数据的均值和频谱是精确已知的。前向边缘校准无需重新训练，也无需为每个样本增加额外的网络评估，即可将采样状态引导回这些已知值；FMC+ 还能进一步校正最终输出。在20次评估下，在这四个系列中，FMC 相对于全长度确定性采样器将 Context-FID（与真实数据的距离）降低了60%至74%。在110个新训练的模型上，相对于未校准的求解器，FMC+ 将其降低了59%。

    arXiv:2612.50395v1 Announce Type: cross  Abstract: Fast solvers for time-series diffusion models aim to match samplers of hundreds of steps in about 20 network evaluations. Across six model families and eleven data sets, we find that the best fast solver already does, yet in four families both it and the long samplers miss the mean and the power spectrum of real data. The main cause is that the sampling states drift away from the noised training data, whose mean and spectrum are known exactly. Forward-Marginal Calibration (FMC) steers the states back to these values without retraining or extra network evaluations per sample, and FMC+ also corrects the final output. With 20 evaluations, FMC lowers Context-FID, a distance to real data, by 60% to 74% relative to full-length deterministic samplers in the four families. On 110 newly trained models, FMC+ lowers it by 59% relative to the uncalibrated solver.
    
[^97]: 论随机 bandit 凸优化中的隐几何与极小极大遗憾

    On the Hidden Geometry and Minimax Regret in Stochastic Bandit Convex Optimization

    [https://arxiv.org/abs/2612.50388](https://arxiv.org/abs/2612.50388)

    该论文刻画了一类“墙”型随机 bandit 凸优化损失的隐几何，并对任意固定的 ℓ_p 范数确定了精确到常数的极小极大期望遗憾率 d^{1+2/(3·max{p,2})}·√n，揭示了墙的范数选择如何决定遗憾对维度 d 的依赖——例如欧氏墙给出 d^{4/3}·√n 阶，而无穷范数墙的遗憾阶更低。

    

    我们研究每轮仅获得一次观测、且噪声为独立标准高斯噪声的随机 bandit 凸优化问题。我们考察这样一类损失：只有当 d 维输出位于某个关于同维输入的未知线性函数附近时，损失才会显现出二次信号；在该区域之外，学习者观测到的是到其中心的带噪距离（一道“墙”），该距离以 ℓ_p 范数度量。对每一个固定的 p∈[1,∞]，我们在对局开始前向学习者显露的最不利信号尺度下，确定了 n 轮内精确到常数因子的极小极大期望遗憾。在长时域下，其速率为 d^{1+2/(3·max{p,2})}·√n，这是因为估计中心（线性函数）的开销决定了学习者能够承受在离原点多远处测量该信号。我们证明：即使在同一欧氏动作球上、且信号强度与墙的斜率完全相同，采用欧氏距离时遗憾为 d^{4/3}·√n 阶，而采用无穷范数时……（原文摘要在此处截断；按文中给出的速率公式，p=∞ 时对应的遗憾阶为 d·√n）。

    arXiv:2612.50388v1 Announce Type: cross  Abstract: We study stochastic bandit convex optimization with one observation per round and independent standard Gaussian noise. We investigate losses that reveal a quadratic signal only when a $d$-dimensional output lies near an unknown linear function of an input with the same dimension. Outside this region, the learner observes a noisy distance to its center (a $\mathit{wall}$), measured in an $\ell_p$ norm. For every fixed $p\in[1, \infty]$, we determine the minimax expected regret up to constants over $n$ rounds at the worst signal scale revealed to the learner before play. At long horizons, the rate is $d^{1 + 2/(3\max\{p, 2\})}\sqrt{n}$, as the cost of estimating one center determines how far from the origin the learner can afford to measure the signal. We prove that, even on the same Euclidean action ball with identical signal strength and wall slope, the Euclidean distance gives regret of order $d^{4/3}\sqrt{n}$ while the sup norm gives
    
[^98]: 可预测漂移下线性老虎机的恢复代价

    The Price of Recovery in Linear Bandits under Predictable Drift

    [https://arxiv.org/abs/2612.50364](https://arxiv.org/abs/2612.50364)

    本文证明在线性老虎机中为追踪可能变化的最优臂而持续采样的恢复代价使得 $\log K$ 因子不可或缺，并刻画了漂移损失下的极小极大遗憾 $\frac{d}{m^2}\log T+\sqrt{d\min\{T,B/m\}}$，同时给出一种无需先验信息的随机时刻采样算法来达到该速率。

    

    已经识别出最优臂的老虎机学习者，在最优臂可能发生变化时，必须持续对其他臂进行采样。我们在 $\mathbb{R}^d$ 空间中具有 $K$ 个臂的线性老虎机中确定了这种采样的遗憾代价，其中对手在选择每次损失之前都能观察到采样分布。我们证明，在某些平稳实例上，任何最坏情况遗憾为 $T^{1/2+o(1)}$ 的学习者，其遗憾至少达到平稳损失渐近下界的 $\log K$ 倍量级。这否定地回答了 Zhao 和 Tan（2026）提出的问题，并表明他们上界中的 $\log K$ 因子是必要的。对于漂移损失，假设某一臂以 $m$ 倍于其他臂间距的优势胜过所有其他臂，且总期望缺口为 $B$。在 $K=2d$、$m$ 较小且 $T$ 较大的情形下，我们证明极小极大遗憾的量级为 $\frac{d}{m^2}\log T+\sqrt{d\min\{T,B/m\}}$。此外，一种在随机时刻进行采样的算法无需知道相关信息即可达到该速率。

    arXiv:2612.50364v1 Announce Type: new  Abstract: A bandit learner that has identified the best arm must keep sampling other arms if the best arm may change. We determine the regret cost of this sampling in linear bandits with $K$ arms in $\mathbb R^d$, where an adversary sees the sampling distribution before choosing each loss. We prove that on some stationary instances, every learner with worst-case regret $T^{1/2+o(1)}$ has regret of order at least $\log K$ times the asymptotic lower bound for stationary losses. This answers a question of Zhao and Tan (2026) in the negative and shows that the factor $\log K$ in their upper bound is necessary. For drifting losses, suppose that one arm beats every other by $m$ times their distance, up to a total expected shortfall $B$. For $K=2d$, small $m$ and large $T$, we prove that the minimax regret is of order $\frac{d}{m^2}\log T+\sqrt{d\min\{T,B/m\}}.$ Moreover, an algorithm that samples at random times achieves this rate without knowing the ar
    
[^99]: PAREX：面向推理模型的无黄金标注、保留答案的提前退出方法

    PAREX: Gold-Free Answer-Preserving Early Exit for Reasoning Models

    [https://arxiv.org/abs/2612.50363](https://arxiv.org/abs/2612.50363)

    PAREX 提出了一种无需黄金标注的推理模型提前退出框架，通过在线训练由精确端点比较和可复用代理标签监督的紧凑轨迹预测器，并结合对数阈值控制器，在保证最终答案不变的前提下有效消除长思维链推理中的冗余计算。

    

    大型推理模型往往在结束漫长的思维链推理之前就已经得出了最终答案，这导致推理服务过程中产生大量冗余计算。现有的免训练提前退出启发式方法依赖于对中间答案置信度或跨步答案一致性设定的固定阈值，其可靠性会随模型和任务的变化而漂移；而基于服务日志的学习则面临部分反馈的不对称性问题，因为提前退出会使未中断的完整轨迹终点无法被观测。我们提出 PAREX，这是一个无需黄金标注的提前退出框架，由单一的“预测分歧”目标驱动，且基础模型权重保持冻结。PAREX 在线训练一个紧凑的轨迹预测器，其监督信号来自已完成轨迹上的精确端点比较，以及通过将较早的试探答案与最终交付的提前退出答案进行对比所获得的可复用代理标签；同时配合一个对数阈值控制器，提供无分布假设的分数调节以及固定阈值的最优性保障。

    arXiv:2612.50363v1 Announce Type: new  Abstract: Large reasoning models often reach their eventual answer well before finishing long chain-of-thought traces, incurring substantial redundant computation during serving. Existing training-free early-exit heuristics rely on fixed thresholds on intermediate-answer confidence or cross-step answer consistency whose reliability drifts across models and tasks, while learning from service logs faces a partial-feedback asymmetry because early exits leave uninterrupted endpoints unobserved. We propose PAREX, a gold-free early-exit framework governed by a single predicted-disagreement target with frozen base-model weights. PAREX trains a compact trajectory predictor online from exact endpoint comparisons on completed traces and reusable proxy labels obtained by comparing earlier trial answers against the delivered early-exit answer, paired with a log-threshold controller offering distribution-free score regulation and fixed-threshold optimality. Ac
    
[^100]: 结构感知的预训练语言模型可以改进RNA二级结构预测

    A Structure-Aware Pre-trained Language Model Can Improve RNA Secondary Structure Prediction

    [https://arxiv.org/abs/2612.50359](https://arxiv.org/abs/2612.50359)

    提出了6.5亿参数的二级结构感知RNA语言模型SSR-LM，通过二级结构感知片段掩码预训练任务显式整合结构基序，并在规模扩大三倍的新PDB衍生基准数据集上实现了RNA二级结构预测的最先进性能。

    

    准确预测RNA二级结构是计算生物学中一项基础而又充满挑战的任务，对于解析RNA的功能能力至关重要。尽管近期的深度学习方法展现出前景，但它们往往受限于在预训练过程中未能显式整合结构信息，以及模型和数据集规模的不足。本文提出了二级结构感知RNA语言模型，这是一个在11亿条RNA序列上预训练的6.5亿参数语言模型。我们的二级结构感知片段掩码预训练任务将结构基序显式地整合到模型中。为解决缺乏在真实结构上评估模型性能的综合性基准的问题，我们构建了一个新的大规模基于PDB的RNA二级结构数据集，其规模是现有数据集的三倍。全面评估表明，SSR-LM达到了最先进的性能。

    arXiv:2612.50359v1 Announce Type: new  Abstract: Accurate prediction of RNA secondary structure is a fundamental yet challenging task in computational biology, crucial for deciphering RNA's functional capabilities. While recent deep learning methods show promise, they are often limited by their failure to explicitly integrate structural information during pre-training and by the scale of their models and datasets. Here, we introduce the Secondary Structure-Aware RNA Language Model (SSR-LM), a 650M-parameter language model pre-trained on 1.1 billion RNA sequences. Our Secondary Structure-Aware Span Masking (SSM) pre-training task explicitly integrates structural motifs into the model. To address the lack of a comprehensive benchmark for evaluating model performance on real structures, we construct a new, large-scale PDB-derived RNA secondary structure dataset, three times larger than existing ones. Comprehensive evaluation demonstrates that SSR-LM achieves state-of-the-art performance, 
    
[^101]: 边缘保持的潜在耦合用于重建唤醒轨迹

    Marginal-Preserving Latent Coupling for Reconstructing Arousal Trajectories

    [https://arxiv.org/abs/2612.50350](https://arxiv.org/abs/2612.50350)

    该论文提出一种边缘保持的潜在耦合方法，通过评级水平与切换倾向两个共享潜在变量耦合序数解码器的预测，从而重建两个锚点之间的缺失唤醒评级，在IEMOCAP数据上相比成对匹配链显著降低了联合对数损失。

    

    两个模型可能在每一对相邻唤醒评级的概率上一致，但在高评级持续多长时间上却存在分歧。我们测量了这些差异在重建单个观察者于两个锚点之间的缺失评级时的重要性。我们的方法通过两个跨越间隙共享的潜在变量来耦合序数解码器的预测：一个表示评级水平，另一个表示切换倾向。矩阵缩放确保每个位置的分布得以保持。我们将耦合律投影到匹配逐渐更长的评级块的链上，并比较它们对记录路径的概率。在即兴IEMOCAP对话中缺失十二个评级的任务上，相对于成对匹配链，耦合律将每条路径的联合对数损失降低了0.340 nats（95%区间为0.254-0.429），且在全部五个会话中均有提升。在探索性分析中，即使匹配每个连续的三元组，仍保留0.182 nats的增益。

    arXiv:2612.50350v1 Announce Type: new  Abstract: Two models can agree on the probability of every adjacent pair of arousal ratings yet disagree on how long a high rating persists. We measure how much these differences matter when reconstructing one observer's missing ratings between two anchors. Our method couples an ordinal decoder's predictions through two latent variables shared across the gap, one for rating level and one for switching propensity. Matrix scaling preserves the distribution at every position. We project the coupled law onto chains that match progressively longer blocks of ratings and compare their probabilities for the recorded paths. For twelve missing ratings in improvised IEMOCAP dialogue, the coupled law reduces joint log loss by 0.340 nats per path relative to the pair-matched chain (95% interval 0.254-0.429), with gains in all five sessions. In an exploratory analysis, matching every consecutive triple still leaves a gain of 0.182 nats. Exploratory comparisons 
    
[^102]: NetFlow基准是“纸牌屋”吗？入侵检测中的累积特征消融研究

    A NetFlow Benchmark House of Cards? Cumulative Feature Ablation in Intrusion Detection

    [https://arxiv.org/abs/2612.50347](https://arxiv.org/abs/2612.50347)

    研究发现NetFlow入侵检测基准的高分可能部分源于编码了基准服务布局与攻击时间安排的特征：累积特征消融后二分类攻击类F1几乎不变（0.9940→0.9924），而多分类宏平均F1从0.4809大幅跌至0.3569。

    

    在基于流的网络入侵检测中，能够区分攻击流量与良性流量的特征，也可能同时反映了基准数据集的服务布局或攻击时间安排。我们研究了在逐步累积移除服务与协议信息、协议栈与应用元数据以及绝对捕获时间之后，所报告的NetFlow评分还能保留多少。该研究涵盖四个基准数据集家族、三代NetFlow数据以及九个分类器，并分别针对二分类和多分类任务进行评估。这648次评估构成了216条评分轨迹。攻击类F1的中位数从0.9940变为0.9924，而多分类宏平均F1的中位数则从0.4809降至0.3569。按数据集发布版本和模型家族划分的24组对比中，有17组显示多分类任务的净下降幅度更大；若将各阶段的下降幅度相加而不与增益相抵消，这一数字则上升到21。对于第三代数据中的神经网络，移除这两个……（摘要原文在此处截断）

    arXiv:2612.50347v1 Announce Type: cross  Abstract: A field that separates attack traffic from benign traffic in flow-based network intrusion detection can also reflect the service layout or attack schedule of the benchmark. We examine how much of the reported NetFlow score survives the cumulative removal of service and protocol information, stack and application metadata, and absolute capture time. The study covers four benchmark families, three NetFlow generations and nine classifiers evaluated separately for binary and multiclass classification. The 648 evaluations form 216 score traces. Median attack-class F1 changed from 0.9940 to 0.9924, while median multiclass macro-F1 changed from 0.4809 to 0.3569. The net drop was larger for multiclass classification in 17 of 24 comparisons by dataset release and model family. When we summed the declines across stages without offsetting them against gains, the number rose to 21. For the neural networks in the third generation, removing the two 
    
[^103]: Gaia：通过主动环境塑形对程序化策略进行压力测试

    Gaia: Stress-Testing Programmatic Policies via Active Environment Shaping

    [https://arxiv.org/abs/2612.50346](https://arxiv.org/abs/2612.50346)

    该论文提出Gaia框架，通过“主动环境塑形”（AES）下的观测过滤、在线状态与信念估计等算子，在涵盖网格世界、CartPole、Hanabi、MuJoCo运动控制等六个基准套件、共1,260个回合的严苛环境下对程序化策略进行压力测试。

    

    确定性程序化策略具有低延迟和可直接检查的优势，但标准基准测试通常只在固定布局、干净传感器、标准物理条件或非自适应攻击下对它们进行测试。我们在六个实际执行的基准套件上评估了程序化策略和接口包装器，涵盖程序化网格世界、非线性CartPole控制、自适应L∞数字感知、支付不变性验证、ViZDoom、双人Hanabi、多层生存任务（Craftax-Symbolic-v1，20个保留种子），以及物理扰动和传感器噪声下的Gymnasium MuJoCo v5运动控制（7个策略及消融变体共1,260个回合）。第4-6套件中的所有策略仅读取公开观测、不使用任何特权模拟器状态，并将开发种子与保留的评估种子严格分开。我们将包装器结构化为“主动环境塑形”（AES）框架下的三个算子：观测过滤（Phi）、在线状态与信念估计（Pi）、以及动作……（原文摘要在此处截断）。

    arXiv:2612.50346v1 Announce Type: new  Abstract: Deterministic programmatic policies offer low latency and direct inspectability, but standard benchmarks often test them on fixed layouts, clean sensors, nominal physics, or non-adaptive attacks. We evaluate programmatic policies and interface wrappers across six executed benchmark suites covering procedural gridworlds, nonlinear CartPole control, adaptive L_inf digit perception, payment-invariant verification, ViZDoom, two-player Hanabi, multi-floor survival (Craftax-Symbolic-v1, 20 held-out seeds), and Gymnasium MuJoCo v5 locomotion under physics shifts and sensor noise (1,260 episodes across 7 policies and ablations). All policies in Suites 4-6 read only public observations, use zero privileged simulator state, and separate development seeds from held-out evaluation seeds. We structure the wrapper into three operators under Active Environment Shaping (AES): observation filtering (Phi), online state and belief estimation (Pi), and acti
    
[^104]: 解耦时间与状态：面向扩散与流Transformer的非自治半线性缓存

    Decoupling Time and State: Non-Autonomous Semi-Linear Caching for Diffusion and Flow Transformers

    [https://arxiv.org/abs/2612.50343](https://arxiv.org/abs/2612.50343)

    提出SemiLinearCache——一种零校准、零探测的非自治半线性缓存方法，通过中心化岭外推去除开环时间趋势，并以递归秩-1 Good Broyden更新校正闭环新息（无需矩阵求逆），从而精确预测跳步残差，实现扩散与流匹配Transformer的免训练加速。

    

    免训练的特征缓存通过预测被跳过的宏残差 O_t = F(I_t, e_t) 来加速扩散与流匹配Transformer。由于反向采样是对非自治常微分方程 dx/dt = v(x(t), t) 进行积分，有限差分探测表明各骨干网络均存在强烈的显式时间敏感性与方向对立性，这不仅混淆了原始空间割线，还使开环外推器无法感知跳步时的状态漂移。为此，我们提出 SemiLinearCache，一种在自由输入 (I_t, e_t) 上对每个批次行进行零校准、零探测的预测器。该方法首先通过中心化岭外推 (Ō(t), Ī(t)) 以精确的 BF16 常数锚点复现去除开环趋势；随后利用递归秩-1 Good Broyden 更新仅校正闭环新息 δr_{I,t} = I_t − Ī(t)，无需矩阵求逆，并由岭投影保留率 κ_λ²(t) 进行选择性门控。

    arXiv:2612.50343v1 Announce Type: new  Abstract: Training-free feature caching accelerates diffusion and flow-matching transformers by predicting skipped macro residuals $O_t = \mathcal{F}(I_t, \mathbf{e}_t)$. Because reverse sampling integrates a non-autonomous ODE $\mathrm{d}x/\mathrm{d}t = v(x(t), t)$, finite-difference probes show strong explicit time sensitivity and directional opposition across backbones, confounding raw spatial secants while leaving open-loop extrapolators blind to skipped-step state drift. We propose SemiLinearCache, a zero-calibration, zero-probe predictor per batch row on free inputs $(I_t, \mathbf{e}_t)$. Centered ridge extrapolation $(\bar{O}(t), \bar{I}(t))$ first removes the open-loop trend with exact BF16 constant-anchor reproduction. A recursive rank-1 Good Broyden update then corrects only the closed-loop innovation $\delta r_{I,t} = I_t - \bar{I}(t)$ without matrix inversion, selectively gated by ridge-projection retention $\kappa_\lambda^2(t) \le \co
    
[^105]: MXFP4-BP211：面向统一内存 Blackwell MoE 模型按请求精度扩展的零开销渐进位平面分解

    MXFP4-BP211: Zero-Overhead Progressive Bit-Plane Decomposition for Per-Request Precision Scaling on Unified-Memory Blackwell MoEs

    [https://arxiv.org/abs/2612.50342](https://arxiv.org/abs/2612.50342)

    提出 MXFP4-BP211 渐进位平面布局与寄存器级解包原语，在不占用任何额外内存、磁盘或 CUDA 图的零开销条件下，实现统一内存 MoE 推理中按请求可动态选择的 2/3/4 位精度缩放。

    

    在统一内存工作站集群上部署万亿参数混合专家模型时，存在带宽与精度之间的尖锐矛盾。以 Kimi-K3.1-Pro（总参数 2.78T / 激活参数 104B，原生 MXFP4 专家占用 1.35 TiB）为例，超过一半的路由专家驻留在一致性主机内存中并通过 NVLink-C2C 流式传输。对 96 个真实专家（共 31.7 亿权重）的审计确立了块大小 32 的无损条件熵下限为 3.6400 bpw，排除了 2-3 bpw 的无损压缩可能性，而双拷贝存储方案会导致主机内存溢出。我们提出 MXFP4-BP211，这是一种渐进位平面布局与寄存器级解包原语，可提供按请求粒度的 2/3/4 位精度，且不占用任何额外内存（0 B）、额外磁盘（0 B）、额外 CUDA 图（0 个），仅为各精度模式的缩放因子占用 0.52 MiB HBM。该方法将原生 OCP E2M1 半字节转置为三个在 64 KiB 页和 128 B 缓存行上互不相交的平面（[hi2 | mid1 | fine1]），并通过 5 条 SWAR 操作直接解包送入 Blackwell FP4 张量核心（SM103 tcg……

    arXiv:2612.50342v1 Announce Type: new  Abstract: Serving trillion-parameter Mixture-of-Experts (MoE) models on unified-memory workstation clusters exposes a sharp bandwidth-versus-precision wall. On Kimi-K3.1-Pro (2.78T total / 104B active parameters, 1.35 TiB native MXFP4 experts), over half of routed experts reside in coherent host memory and stream over NVLink-C2C. Auditing n=96 real experts (3.17B weights) establishes a block-32 lossless conditional entropy floor of 3.6400 bpw, ruling out lossless 2-3 bpw compression, while dual-copy storage overflows host RAM.   We present MXFP4-BP211, a progressive bit-plane layout and register-level unpack primitive providing per-request 2/3/4-bit precision with 0 B extra RAM, 0 B extra disk, 0 extra CUDA graphs, and 0.52 MiB HBM for per-mode scales. It transposes native OCP E2M1 nibbles into three 64 KiB-page- and 128 B-cache-line-disjoint planes ([hi2 | mid1 | fine1]), unpacked via 5 SWAR ops directly into Blackwell FP4 Tensor Cores (SM103 tcg
    
[^106]: 从目标反应能量直接生成稳定催化剂表面

    Direct generation of stable catalyst surfaces from target reaction energetics

    [https://arxiv.org/abs/2612.50338](https://arxiv.org/abs/2612.50338)

    SCALAR方法结合条件潜在扩散模型与强化学习，从目标反应能量直接生成兼具稳定性与低过电位的催化剂表面，可突破0.37 V标度关系限制，性能超越商用催化剂。

    

    计算催化剂发现目前仍依赖于筛选预定义的结构。生成模型可以通过根据目标反应能量设计催化剂表面来加速这一搜索过程。然而，对于多步反应，一个核心挑战是生成能够同时匹配所有中间体目标自由能的表面，并确保其体相和表面稳定性。本研究提出了SCALAR方法，将在236万个表面上训练的条件潜在扩散模型与强化学习相结合，以联合优化稳定性和反应能量学。SCALAR被应用于四个电化学反应，包括析氧反应和氧还原反应。对于这两个反应，生成的表面分别有61.8%和90.2%是稳定的，且预测过电位低于商用RuO₂和Pt。预测能够突破0.37 V标度关系限制的稳定表面，其出现频率高达训练数据中的200倍。

    arXiv:2612.50338v1 Announce Type: cross  Abstract: Computational catalyst discovery still relies on screening predefined structures. Generative models could accelerate this search by designing catalyst surfaces from target reaction energetics. For multistep reactions, however, a central challenge is to generate surfaces that simultaneously match target free energies for all intermediates while ensuring bulk and surface stability. Here we introduce SCALAR, combining a conditional latent diffusion model trained on 2.36 million surfaces with reinforcement learning to jointly optimize stability and reaction energetics. SCALAR was applied to four electrochemical reactions, including oxygen evolution and reduction. For these two reactions, 61.8% and 90.2% of generated surfaces were stable with lower predicted overpotentials than commercial RuO$_2$ and Pt, respectively. Stable surfaces predicted to overcome the 0.37 V scaling limit were up to 200 times as frequent as in training data. SCALAR 
    
[^107]: EntroMCU：一种面向微控制器上LLM推理的硬件-算法协同设计愿景

    EntroMCU: A Hardware-Algorithm Vision for LLM Inference on Microcontrollers

    [https://arxiv.org/abs/2612.50328](https://arxiv.org/abs/2612.50328)

    本文提出EntroMCU硬件-算法协同设计愿景，通过带熵编码权重传输的三元GEMM内核、KV感知的SRAM/HyperRAM/Flash分级内存管理以及图操作优化，首次实现将Gemma 3（270M）级别的大模型部署到Cortex-M55级商用微控制器上。

    

    尽管1亿至5亿参数范围内的小型LLM已经能够借助边缘GPU、移动SoC甚至树莓派级别的系统实现设备端推理，但对于任何超过极小规模的模型而言，基于裸机微控制器的部署至今仍未实现。其挑战包括：片上SRAM最多仅1-2 MB、没有外部DRAM、单核顺序执行处理器、仅10-100 mW的低功耗预算，以及自回归循环导致每一步都需要维护庞大的KV缓存并执行全词表的LM头矩阵乘法。迄今为止已发表的LLM在MCU上的部署工作，仅限于使用1500万参数以下模型训练的合成儿童故事。本文提出了三个具体研究方向，以实现将Gemma 3（270M）等模型部署到Cortex-M55级别的商用芯片上。本文提出的想法涵盖：带有熵编码权重传输的三元GEMM内核、针对SRAM/HyperRAM/Flash的KV感知内存管理，以及所需的图操作……

    arXiv:2612.50328v1 Announce Type: cross  Abstract: While small LLMs in the range of 100M-500M parameters have enabled on-device inference using edge GPUs, mobile SoCs, and even Pi-class systems, bare-metal microcontroller-based deployment remains open to this day for all models beyond a trivial size. The challenges include up to 1-2 MB of on-chip SRAM, no external DRAM, single in-order cores, low-power budgets of 10-100 mW, and an autoregressive loop causing a large KV cache and full vocabulary LM-head matmul every step. Deployments of LLMs on MCUs have been published so far only for synthetic children's stories trained with sub-15M-parameter models. In this paper we introduce three specific areas of research leading to deployment of models like Gemma 3 (270M) onto Cortex-M55-class commodity chips. The ideas proposed in this paper cover a ternary GEMM kernel with entropy-encoded weight transport, KV-aware memory management of SRAM/HyperRAM/Flash, and the graph manipulations required in
    
[^108]: OROS-3D：将森林基础模型适配于陡峭地形上的稀疏机载激光雷达数据

    OROS-3D: Adapting a Forest Foundation Model to Sparse Airborne LiDAR on Steep Terrain

    [https://arxiv.org/abs/2612.50326](https://arxiv.org/abs/2612.50326)

    该论文提出 OROS-3D 自监督训练方法，让网络在抽稀点云上学习匹配看到密集点云的模型副本的输出，从而将森林基础模型 ForPT 成功适配到陡峭地形、低点密度的机载 LiDAR 地面点分类任务，服务于滑坡与泥石流研究的地形建模。

    

    arXiv:2612.50326v1 公告类型：cross（交叉发布）。摘要：机载激光扫描能够揭示森林下方的地面，但其前提是将击中地面的点与击中植被的点准确分离。这在点云稀疏的陡峭坡地上最为困难，因为此类扫描中每平方米仅记录了少量点。而这类坡地的地形模型对于研究滑坡和泥石流至关重要。我们探究在一个在森林扫描数据上预训练的深度学习模型 ForPT，能否通过在无人工标注的机载扫描数据上进一步训练来胜任这一任务。我们在来自瑞士、斯洛文尼亚和法国共 3,203 平方公里的开放数据上，以两种方式对其进行了训练：一是使用其原始方法，二是使用我们的新方法 OROS-3D。在 OROS-3D 中，网络接收抽稀后的扫描点云，并学习给出与接收完整密集扫描的未改动副本一致的输出。随后，每个模型再从同一份小规模标注扫描集中学习区分地面点与植被点。我们在抽稀至每平方米 4 个点的扫描上对这些模型进行了测试……

    arXiv:2612.50326v1 Announce Type: cross  Abstract: Laser scans from aircraft can show the ground beneath a forest, but only if the points that hit the ground are separated from those that hit the vegetation. This is hardest on steep slopes in sparse scans, where only a few points per square metre are recorded. Terrain models of such slopes are needed to study landslides and debris flows. We ask whether a deep-learning model that was pretrained on forest scans, ForPT, can be prepared for this task by further training on airborne scans without manual labels. We trained it on 3,203 km^2 of open data from Switzerland, Slovenia and France in two ways: with its original method, and with a new method, OROS-3D. In OROS-3D, the network sees a thinned scan and learns to give the same output as an unchanged copy that sees the dense scan. Each model then learned to separate ground from vegetation from the same small set of labelled scans. We tested the models on scans thinned to 4 points per squar
    
[^109]: 面向持续低秩自适应的风险正则化谱再利用

    Risk-Regularized Spectral Recycling for Continual Low-Rank Adaptation

    [https://arxiv.org/abs/2612.50325](https://arxiv.org/abs/2612.50325)

    该论文提出 RSR-LoRA，通过风险正则化的谱再利用机制惩罚输入条件下的函数漂移，并借助递归协方差谱上界提供可证明的漂移约束以及精确高效的结构化求解器，从而在持续学习中实现安全的方向重用与更优的低秩自适应性能。

    

    尽管低秩自适应（LoRA）在持续学习中非常有效，但现有主流方法通常冻结保留的输出子空间，并将压缩与自适应过程解耦，这阻碍了在不相交输入支持域上的安全方向重用，同时允许历史漂移的发生。为解决这一问题，我们提出了风险正则化谱再利用方法（RSR-LoRA），该方法通过协方差加权的二次代理目标惩罚以输入为条件的函数漂移，从而联合地替换秩为R的适配器。其闭式全局最优解在共享输出的条件下严格优于输出冻结式的更新，同时递归协方差谱上界（RCSM）无需存储历史特征即可对经验漂移边界提供认证保证。我们进一步推导出一个带有事务回退机制的精确结构化求解器，以高效地维护单个可合并的适配器。在多个持续学习基准上的大量实验表明，RSR-LoRA 实现了……（摘要原文在此处截断）

    arXiv:2612.50325v1 Announce Type: new  Abstract: Although low-rank adaptation (LoRA) is effective for continual learning, prevailing methods freeze retained output subspaces and decouple compression from adaptation, preventing safe direction reuse across disjoint input supports while permitting historical drift. To resolve this issue, we propose \textbf{R}isk-Regularized \textbf{S}pectral \textbf{R}ecycling (RSR-LoRA), which penalizes input-conditioned functional drift to jointly replace the rank-$R$ adapter via a covariance-weighted quadratic surrogate. Its closed-form global minimizer strictly outperforms output-frozen updates under shared outputs, while a Recursive Covariance Spectral Majorant (RCSM) certifies empirical drift bounds without storing past features. We further derive an exact structured solver with transactional backtracking to maintain a single mergeable adapter efficiently. Extensive experiments across continual learning benchmarks demonstrate that RSR-LoRA achieves 
    
[^110]: 词语作为原型：学习、定位与解释命名的视觉概念

    Words as Prototypes: Learning, Localizing, and Explaining Named Visual Concepts

    [https://arxiv.org/abs/2612.50315](https://arxiv.org/abs/2612.50315)

    该论文提出ProtoLang模型，首次将词语本身作为可解释视觉模型的原型，通过学习将词语的CLIP嵌入映射到DINOv2补丁空间，仅凭图像描述词语即可实现无需任何标注的视觉概念学习、定位与文字解释。

    

    目前尚无任何一类可解释视觉模型能同时具备以下三种特性：定位其决策证据、用文字进行解释、以及接受任意文本作为查询。原型网络可以指出决策背后的图像区域，但其原型没有名称；概念瓶颈模型能用文字进行解释，但很少说明概念所在的位置；定位模型可以定位任意文本，但无法用文字解释其输出。本文提出了ProtoLang，一个以词语作为原型的模型。通过一个学习得到的接地函数，将每个词语的CLIP嵌入映射到DINOv2骨干网络的补丁空间中，使每个词都拥有自己的激活图，从而任何文本（甚至完整的指代表达）都可以用相同的方式进行查询。ProtoLang仅从图像描述的词语中学习，无需边界框、掩码、类别标签或人工整理的概念列表。由于每个词由其激活程度最高的少数补丁进行评分，该模型只需通过找到补丁……（摘要在此处截断）

    arXiv:2612.50315v1 Announce Type: new  Abstract: No existing family of interpretable vision models combines three properties, namely localizing its evidence, explaining in words, and accepting any text as a query. Prototype networks point to the image regions behind a decision, but their prototypes are unnamed. Concept bottlenecks explain in words, but rarely say where a concept is. Grounding models localize any text, but do not explain their output in words. We introduce ProtoLang, a model whose prototypes are words. A learned grounding function maps the CLIP embedding of each word into the patch space of a DINOv2 backbone, so every word gets its own activation map and any text, up to a whole referring expression, can be queried in the same way. ProtoLang learns from caption words alone, with no boxes, masks, class labels or curated concept lists. Since each word is scored by its few most activated patches, the model can raise the words of an image's captions only by finding the patch
    
[^111]: 分享模型，即分享标签：梯度提升树会泄露其训练目标值

    Share the Model, Share the Labels: Gradient-Boosted Trees Can Reveal Their Training Targets

    [https://arxiv.org/abs/2612.50309](https://arxiv.org/abs/2612.50309)

    论文揭示了一个严重隐私风险：梯度提升回归树的叶子值会泄露训练标签——知道训练行特征的攻击者可通过求解多棵树叶子值构成的线性方程组，以近乎完美的精度恢复个体的训练目标值。

    

    分享一个梯度提升回归模型可能等同于分享其训练时使用的目标值（标签）。每个叶子节点值是由一组训练行的平均值计算得出的，这似乎隐藏了个体数值。然而，不同的树对相同行的分组方式各不相同，在常用的平方损失下，所有树的叶子值共同构成了一个关于训练目标值的线性方程组。任何知道训练行特征的接收者都可以求解该方程组，从而恢复单个目标值。在使用默认设置、1000条训练样本的LightGBM模型上，我们在七个公开数据集中平均以近乎完全的精度（误差在0.0005个标准差以内）恢复了95.0%的目标值，而模型自身预测所对应的目标仅有0.66%。scikit-learn和CatBoost的恢复率与之相近。对于在10万条航班记录上训练并通过交叉验证选择的模型，我们逐分钟恢复了每一个到达延误值。

    arXiv:2612.50309v1 Announce Type: new  Abstract: Sharing a gradient-boosted regression model can amount to sharing the target values (labels) on which it was trained. Each leaf value is computed from an average over a group of training rows, which seems to hide the individual values. However, different trees group the same rows differently, and with the usual squared loss the leaf values of all trees together give a linear system for the training targets. A recipient who knows the features of the training rows can solve this system and recover individual targets. From LightGBM models with default settings and 1,000 training rows, we recovered on average 95.0% of the targets of seven public datasets almost exactly (within 0.0005 standard deviations), compared with 0.66% for the models' own predictions. The rates for scikit-learn and CatBoost were similar. From a model trained on 100,000 flights and selected by cross-validation, we recovered every arrival delay to the minute. From a mode
    
[^112]: Robometrics：面向通用型人形机器人的人类能力基准测试

    Robometrics: Benchmarking Human Capabilities for Generalist Humanoid Robots

    [https://arxiv.org/abs/2612.50307](https://arxiv.org/abs/2612.50307)

    该论文提出了 Robometrics 基准，借鉴早期人类发展评估体系，通过涵盖认知、沟通与运动等五大领域50种能力的150个仿真任务，为通用型人形机器人提供系统化、可诊断的能力评测。

    

    近期的智能体系统通过视觉-语言模型与全身控制器来操控人形机器人，正在成为通往通用型人形机器人的一条有前景的路径，使其能够处理超越固定技能集合的开放式任务。然而，现有人形机器人基准大多聚焦于运动技能，其任务是手工设计的，缺乏对通用型智能体所应具备能力的原则性阐述。我们提出了 Robometrics，这是一个以成熟的早期人类发展评估体系为基础构建的基准。该基准包含面向仿真人形机器人的150个任务，涵盖五个领域的50种能力：认知、接收性与表达性沟通，以及精细动作与粗大运动技能。每个任务均采用部分得分评分标准进行评分，从而在给出总体分数的同时，生成针对各项能力的诊断性画像。除指令遵循之外，这些任务还包括情境化测试，其中具身智能体需要在……（摘要原文在此处截断）

    arXiv:2612.50307v1 Announce Type: cross  Abstract: Recent agentic systems operate a humanoid robot through a vision-language model and a whole-body controller, and they are emerging as a promising path toward generalist humanoid robots that handle open-ended tasks beyond a fixed set of skills. However, existing humanoid benchmarks focus mostly on motor skills, and their tasks are hand-crafted without a principled account of the abilities that a generalist should have. We introduce \textbf{Robometrics}, a benchmark that is grounded in a well-established assessment of early human development. Our benchmark comprises 150 tasks for a simulated humanoid robot, which cover 50 capabilities in five domains: cognition, receptive and expressive communication, and fine and gross motor skill. Each task is scored with a partial-credit rubric, which yields a diagnostic profile over capabilities alongside an overall score. Beyond instruction following, the tasks include situated tests in which an emb
    
[^113]: AI 共同教育者：机器学习高等教育中的验证框架与指南

    The AI Co-Educator: A Framework and Guide for Verification in Machine Learning Higher Education

    [https://arxiv.org/abs/2612.50306](https://arxiv.org/abs/2612.50306)

    该论文提出“AI 共同教育者”框架，通过将学期工作流程与验证契约相结合，训练学生验证机器学习结果（如检测数据泄漏）的能力，并借助对闭源和开放权重模型的压力测试，帮助教师在作业发布前完善作业规范和评分标准。

    

    即使数据泄漏导致机器学习笔记本对新数据的性能估计失效，该笔记本仍可能无错误地运行。随着生成式人工智能（AI）使笔记本的生成变得更加容易，教师需要教授并评估学生如何验证结果。AI 共同教育者将一个学期的工作流程与验证契约相结合。学生需要明确任务、手工预测结果、测试反例、解释输出结果，并记录验证过程以便他人重复。通过公开数据的试运行以及对闭源和开放权重模型的合成压力测试，展示了发布前的测试流程。数据泄漏探测程序检测到的变化很少，且更经常处于不可用状态，通常是因为解决方案未返回移位测试的输出。当提示词中明确列出被评分的检查项时，闭源模型得分更高。大多数开放权重模型的运行没有返回可用输出。教师可以使用这些检查项在发布前完善作业规范和评分标准。

    arXiv:2612.50306v1 Announce Type: cross  Abstract: A machine learning notebook can run without error even when data leakage invalidates its performance estimate on new data. As generative artificial intelligence (AI) makes notebooks easier to produce, instructors need to teach and assess how students verify results. The AI Co-Educator pairs a semester workflow with a Verification Contract. Students specify the task, predict a result by hand, test a counterexample, explain the outcome, and document the check so others can repeat it. A public-data dry run and a synthetic stress test of closed and open-weight models illustrate pre-release testing. The leakage probe detected few changes and was more often unavailable, usually because the solution returned no shifted-test output. Closed models scored higher when the prompt named the scored checks. Most open-weight runs returned no usable output. Instructors can use these checks to refine assignment specifications and rubrics before release.
    
[^114]: AgentBridge：云边智能体系统中的高效状态同步

    AgentBridge: Efficient State Synchronization in Cloud-Edge Agent Systems

    [https://arxiv.org/abs/2612.50305](https://arxiv.org/abs/2612.50305)

    AgentBridge通过动态决定云边智能体之间同步什么信息、何时同步，将状态表示与事件驱动的执行控制相结合，实现知情的任务委派和及时干预，使任务成功率最高提升22.8%、平均完成时间最高缩短50.8%。

    

    云边智能体系统依赖信息交换来协调任务执行。然而，现有方法往往无法在智能体做决策时为其提供所需的信息，导致任务委派低效和干预延迟。本文提出了AgentBridge，这是一个状态同步层，能够动态决定在云端与边缘智能体之间同步哪些信息以及何时进行同步。通过将状态表示与事件驱动的执行控制相集成，AgentBridge实现了知情的任务委派以及执行过程中的及时干预。我们在两种执行模式下的60个任务上进行的评估表明，与现有基线相比，AgentBridge将任务成功率提升了最高22.8%，并将平均任务完成时间缩短了最高50.8%。

    arXiv:2612.50305v1 Announce Type: cross  Abstract: Cloud-edge agent systems rely on information exchange to coordinate task execution. However, existing approaches often fail to provide agents with the information they need when making decisions, leading to ineffective task delegation and delayed intervention. In this paper, we propose AgentBridge, a state synchronization layer that dynamically determines what information to synchronize between cloud and edge agents and when to synchronize it. By integrating state representation with event-driven execution control, AgentBridge enables informed task delegation and timely intervention during execution. Our evaluation on 60 tasks across two execution modes demonstrates that AgentBridge improves task success rates by up to 22.8% and reduces average task completion time by up to 50.8% compared with existing baselines
    
[^115]: 序贯预测审计中切换与适应的代价

    The Price of Switching and Adaptation in Sequential Predictive Audits

    [https://arxiv.org/abs/2612.50299](https://arxiv.org/abs/2612.50299)

    本文量化了序贯预测审计中在免费与付费预测器之间切换的检测延迟代价，证明免费预测器间的切换代价为平方根级而付费预测器间的切换为线性级，并给出了匹配的延迟界、随机化的必要性条件以及最小目标增益对适应代价的控制作用。

    

    审计检测到变化的速度取决于两个量：一个合法的零假设能够模仿变化后的数据流多久？所需的等待时间中有多少可以落在那些未触发警报而幸存的稀有历史上？我们针对比较免费预测与使用付费信息进行预测的审计回答了这两个问题。即使拥有完全反馈，平均误报约束允许免费预测器之间的切换只付出平方根级的代价，而付费预测器之间的切换则需要付出线性代价。若要保护每个截止期限，则双方的代价都会恢复为线性。我们给出了跨不同购买预算的匹配延迟界，确定了随机化在何时必不可少，并确定了最小目标增益如何控制适应的代价。在数据行独立的情形下，我们还量化了统计可识别性能够在多大程度上先于有用的检测。

    arXiv:2612.50299v1 Announce Type: cross  Abstract: How fast an audit can detect a change depends on two quantities. How long can a legal null imitate the changed stream? How much of the required waiting time can fall on the rare histories that survive without an alarm? We answer both questions for audits that compare free predictions with predictions using paid information. Even with full feedback, a mean false-alarm constraint permits a square-root cost for switches among free predictors, while switches among paid predictors cost linearly. Protecting every deadline restores a linear cost on both sides. We give matching delay bounds across purchase budgets, identify when randomization is essential, and determine how the smallest target gain controls the price of adaptation. With independent rows we also quantify how far statistical identifiability can precede useful detection.
    
[^116]: Mamba语言模型中的舍入误差与比特分配

    Rounding Errors and Bit Allocation in Mamba Language Models

    [https://arxiv.org/abs/2612.50297](https://arxiv.org/abs/2612.50297)

    该论文研究了Mamba语言模型量化中的比特分配问题，发现在经验Fisher分数中按输出行分组舍入误差能提升Mamba-1的预测性能但在Mamba-2 2.7B上效果相反，且恢复门控和值权重的精度可挽回绝大部分预测损失。

    

    我们研究如何为语言模型的权重分配固定数量的比特。即使两个舍入误差各自对预测都有较大影响，它们之间也可能相互抵消。我们在保持候选权重和文件大小不变的前提下，比较了在经验Fisher分数中对舍入误差进行分组的三种方式。在Mamba的序列混合器中平均每个权重2.85个编码比特的情况下，相对于逐个权重评分，按输出行对误差分组可以在两个Mamba-1模型上改进下一个词元的预测。而在Mamba-2 2.7B上，这一顺序则相反。在新的校准数据上，将精度恢复到门控和值权重上，可以挽回该模型每词元损失的0.299纳特中的0.285纳特。在旋转权重之后，按行分组再次改进了预测。旋转后的值仍然受益于额外的精度，但在其他地方降低精度会抵消这一收益。在ARC-Easy上，原始坐标系中的两种分配方式在准确率上仅相差0.28个百分点。

    arXiv:2612.50297v1 Announce Type: new  Abstract: We investigate how to allocate a fixed number of bits to the weights of a language model. Two rounding errors can cancel even when each has a large effect on a prediction. We compare three ways of grouping rounding errors in an empirical Fisher score, holding the candidate weights and file size fixed. At an average of 2.85 code bits per weight in Mamba's sequence mixers, grouping errors by output row improves next-token prediction on both Mamba-1 models relative to scoring weights individually. On Mamba-2 2.7B, the order is reversed. On fresh calibration data, restoring precision to gate and value weights recovers 0.285 of the 0.299 nats per token lost on this model. After rotating the weights, grouping by row again improves prediction. The rotated values still benefit from extra precision, but reducing precision elsewhere offsets the gain. On ARC-Easy, the two allocations in the original coordinates differ in accuracy by just 0.28 perce
    
[^117]: 通过吸引子建模的生成式能量模型

    Generative Energy-Based Models via Attractor Modeling

    [https://arxiv.org/abs/2612.50291](https://arxiv.org/abs/2612.50291)

    本文提出吸引子建模（AM），通过在多个采样时间尺度上进行分布匹配来重塑能量函数，实现了1.59 FID的ImageNet 256x256上最先进的能量模型生成效果。

    

    现代使用扩散或流匹配的图像生成器学习一个从噪声到数据的传输映射。能量模型（EBM）则直接学习一个定义概率密度的标量能量函数。然而，EBM的标准对比训练需要昂贵的均衡采样，且可能不稳定。我们提出吸引子建模，这是一种通过分布匹配来训练EBM的新形式。在每次迭代中，AM从模型中采样，并使用分布目标沿其采样轨迹重塑能量。通过在多个采样时间尺度上匹配分布，AM在短时间尺度上实现快速采样，同时在较长时间尺度上形成吸引子盆地。这产生了一个简单的目标，用于学习一个从噪声生成图像的单一能量景观。我们的方法在ImageNet 256x256上实现了EBM最先进的生成效果，FID达到1.59，并支持组合生成和样本评分。

    arXiv:2612.50291v1 Announce Type: new  Abstract: Modern image generators using diffusion or flow matching learn a transport map from noise to data. Energy-based models (EBMs) directly learn a scalar energy function that defines a probability density. However, standard contrastive training of EBMs requires expensive equilibrium sampling and can be unstable. We propose Attractor Modeling (AM), a new formulation to train EBMs through distribution matching. At each iteration, AM samples from the model and uses a distributional objective to reshape the energy along its sampling trajectories. By matching distributions across multiple sampling horizons, AM develops fast sampling at short horizons while forming attractor basins at longer horizons. This yields a simple objective for learning a single energy landscape for image generation from noise. Our approach achieves state-of-the-art generation for EBMs with 1.59 FID on ImageNet 256x256 and supports compositional generation and sample scori
    
[^118]: EchoAlign：从局部到整体学习个性化风格

    EchoAlign: Learning Personalized Style from Parts to Whole

    [https://arxiv.org/abs/2612.50284](https://arxiv.org/abs/2612.50284)

    EchoAlign 提出了一种两阶段偏好学习方法，在冻结语言模型主干的前提下，将个性化风格偏好逐步编码为紧凑的软提示，实现了从单个风格属性到完整风格偏好的高效适配与复用。

    

    arXiv:2612.50284v1 公告类型：cross。摘要：用户对回复的表达方式各有偏好，包括其对风格属性（如正式度和简洁度）的期望程度。要在生产环境中支持多样化的风格偏好，需要能够从有限的偏好数据中进行适配，并在共享模型之外使用紧凑的个性化参数。我们提出了 EchoAlign，这是一类两阶段偏好学习方法，在保持语言模型主干冻结的同时，逐步将个性化风格指导编码到紧凑的软提示中。第一阶段使用属性级偏好对来训练专用的提示片段，为每个片段提供聚焦的学习目标。第二阶段使用整体风格偏好对来调整这些片段的组合方式，使它们共同按照用户的完整风格偏好来引导生成。每个完整风格偏好都有一个单独学习的提示，其 256 个 token 嵌入可以预先计算，以便跨场景复用……

    arXiv:2612.50284v1 Announce Type: cross  Abstract: Users differ in how they prefer responses to be expressed, including their desired levels of style attributes such as formality and concision. Supporting diverse style preferences in production calls for adaptation from limited preference data and compact personalization parameters alongside a shared model. We introduce EchoAlign, a family of two-stage preference-learning methods that progressively encode personalized style guidance into a compact soft prompt while keeping the language-model backbone frozen. The first stage uses attribute-level preference pairs to train dedicated prompt segments, giving each segment a focused learning objective. The second stage uses overall-style preference pairs to adapt their combination so that they jointly guide generation according to the user's complete style preference. Each complete style preference has a separately learned prompt whose 256 token embeddings can be precomputed for reuse across 
    
[^119]: Procedo：从成功运行中学习过程参考以评估计算机操作智能体

    Procedo: Learning Process References from Passing Runs to Evaluate Computer-Use Agents

    [https://arxiv.org/abs/2612.50281](https://arxiv.org/abs/2612.50281)

    Procedo 提出了一种无需手写检查点的评估框架，通过从多个成功轨迹中自动学习参考状态机和里程碑，从路径经济性、路径贴合度和里程碑进展等角度评估计算机操作智能体达成目标的过程质量，而不仅仅判断任务成败。

    

    计算机操作智能体和网络智能体通过点击、滚动、按键等原生输入事件在桌面或浏览器的用户界面上进行操作。对它们的评估几乎完全依赖于任务是否成功，即通过一个针对环境最终状态的手写谓词，或一个读取智能体轨迹的大语言模型评判者来判定。由此产生的“通过或失败”的二元结果掩盖了两个成功智能体或两个失败智能体之间在行为上的差异；在长时程任务中，这种评估方式也会失效，因为随着步数预算的增加，会有越来越多的智能体打成平手。Procedo 是一个评估框架，它不仅评估智能体是否达成目标，还评估智能体是如何达成目标的。对于一个任务的三个或更多成功轨迹，它无需手写检查点即可自动学习出一个参考状态机以及每条成功运行轨迹都会经过的里程碑。基于该参考，它可以对成功的运行进行打分：达成目标的经济性如何、与参考路径的贴合程度如何，以及失败的运行在里程碑上的进展有多远。

    arXiv:2612.50281v1 Announce Type: cross  Abstract: Computer-use and web agents act on the user interface of a desktop or a browser through clicks, scrolls, keystrokes, and other native input events. They are evaluated almost entirely by task success through a hand-written predicate over the final state of the environment or an LLM judge that reads the agent's trace. The resulting pass-or-fail bit hides how two passing agents or two failing agents differ in behavior. It also fades on long-running tasks because more agents tie as the step budget grows. Procedo is an evaluation framework that scores how an agent reaches the goal and not only whether it does. From three or more passing traces of a task it learns a reference state machine and the milestones that every passing run visits, without hand-written checkpoints. Against this reference it scores how economically a passing run reaches the goal, how closely it follows the routes of the reference, and how far along the milestones a fai
    
[^120]: 每个 Token 两个向量：面向混合专家模型的精确梯度累积

    Two Vectors per Token: Exact Gradient Accumulation for Mixture-of-Experts

    [https://arxiv.org/abs/2612.50278](https://arxiv.org/abs/2612.50278)

    FactorGrad 利用 SwiGLU 层中被选中专家共享输入和缩放输出梯度的特性，通过每层每 token 仅存储两个向量并逐层重建梯度，实现了混合专家模型的精确梯度累积，相比稠密累积最多节省 6.8 倍的增量 GPU 内存。

    

    混合专家模型将每个 token 路由到少数几个专家，但标准训练方法却需要存储所有专家的梯度。那么，为了恢复精确的梯度，我们在微批次之间究竟需要保留哪些信息？在 SwiGLU 层中，被选中的专家共享该 token 的输入，并接收同一输出梯度的缩放副本。FactorGrad 在每层每 token 只存储这两个向量，连同路由选择和权重，然后逐层重建梯度。对于输入和输出梯度独立变化的单层情况，我们证明了一个与之匹配的下界：在所述路由条件下，对于几乎所有专家权重，任何精确的、局部 Lipschitz 的解码器至少需要与这两个向量所含数量相同的实数坐标。一个用于实现精确梯度裁剪的变体在四次层重放实验中优于稠密累积方法，后者所需的增量 GPU 内存最多高出 6.8 倍。我们在单个 GPU 上使用四个微批次对 Qwen3-30B 进行了微调。

    arXiv:2612.50278v1 Announce Type: new  Abstract: Mixture-of-experts models route each token to a few experts, yet standard training stores gradients for all experts. What must we keep between microbatches to recover the exact gradient? In a SwiGLU layer, the selected experts share the token's input and receive scaled copies of the same output gradient. FactorGrad stores these two vectors once per token per layer, along with routing choices and weights, then reconstructs gradients one layer at a time. For a single layer with independently varying inputs and output gradients, we prove a matching lower bound. Under the stated routing conditions and for almost all expert weights, any exact, locally Lipschitz decoder needs at least as many real coordinates as the two vectors contain. A variant for exact clipping beats dense accumulation in four layer replays, where dense accumulation uses up to 6.8 times as much incremental GPU memory. We fine-tune Qwen3-30B on one GPU with four microbatche
    
[^121]: 什么是最稀疏的能拟合数据的神经网络？

    What is the sparsest neural network that fits the data?

    [https://arxiv.org/abs/2612.50276](https://arxiv.org/abs/2612.50276)

    本文将“寻找能插值给定训练数据的最稀疏神经网络”问题形式化为混合整数线性规划，并利用 ReLU 正齐次性与神经元排列对称性破缺来强化模型，从而在 900 秒内对 230 个实例中的 169 个成功证明了网络稀疏性的最优性。

    

    一个神经网络需要多少条非零路径才能插值给定的训练样本，我们又该如何证明不存在更稀疏的网络？对于权重有界的单隐藏层 ReLU 网络，我们将该问题表述为一个混合整数线性规划（MILP）。利用 ReLU 的正齐次性，我们证明了在保持所有路径乘积不变的前提下，输出权重可以被限制为仅取符号。对于包含正负两种目标值的训练样本，我们利用隐藏神经元的排列对称性，将具有 K 个隐藏神经元的网络的 2^K 种可能的输出符号模式缩减为 K-1 个子问题。每个子问题内部进一步的对称性破缺使我们能够强化该公式中的有效不等式。在基于 23 个二分类任务各 10 个观测值的训练样本所衍生的 230 个实例中，我们增强后的公式在 900 秒 CPU 时间内对其中 169 个实例证明了最优性，而基线公式分别只能对 79 个和 7 个实例证明最优性。

    arXiv:2612.50276v1 Announce Type: new  Abstract: How few nonzero paths does a neural network need to interpolate a given training sample, and how can we certify that no sparser network exists? For single-hidden-layer ReLU networks with bounded weights, we formulate this problem as a mixed-integer linear program (MILP). Exploiting the positive homogeneity of ReLU, we show that output weights can be restricted to signs while preserving every path product. For training samples containing targets of both signs, we exploit hidden-neuron permutation symmetry to reduce the $2^K$ possible output-sign patterns of a network with $K$ hidden neurons to $K-1$ subproblems. Further symmetry breaking within each subproblem allows us to strengthen valid inequalities for the formulation.   Across 230 instances derived from training samples of 10 observations of 23 binary classification tasks, our enhanced formulation certifies optimality on 169 instances within 900 CPU seconds, compared with 79 and 7 fo
    
[^122]: 结构引导的生成扩散：一种戴森布朗运动方法

    Structure-Guided Generative Diffusion: A Dyson Brownian Motion Approach

    [https://arxiv.org/abs/2612.50269](https://arxiv.org/abs/2612.50269)

    提出截断戴森布朗运动（T-DBM）这一结构引导的生成扩散框架，将库仑排斥与对数势垒等解析结构力直接嵌入随机动力学并与学习得到的残差分数分离，从而在保证谱可行性（排序、正定性、谱界）的同时实现对目标协方差谱分布的数据驱动适应。

    

    生成扩散模型通常从数据中学习目标分布的底层结构，即使关于该结构的大量先验知识已然可用。将这类知识直接编码到动力学中，即使在学习到的分数不准确的情况下，也能约束采样器所访问的状态。我们针对协方差谱生成来研究这一原理，其中排序、正定性、谱界以及特征值间的相互作用提供了天然的结构信息。我们提出了截断戴森布朗运动，这是一种结构引导的生成扩散框架，它将库仑排斥和对数势垒直接构建到随机动力学中。通过将解析指定的结构力与学习得到的残差分数相分离，我们的方法在保持谱可行性的同时，允许基于数据对目标分布进行自适应。我们建立了全局强适定性、边界不可达性（摘要在此处被截断）……

    arXiv:2612.50269v1 Announce Type: new  Abstract: Generative diffusion models typically learn the underlying structure of a target distribution from data, even when substantial prior knowledge about that structure is available. Encoding this knowledge directly in the dynamics can constrain the states a sampler visits, even when the learned score is inaccurate. We investigate this principle for covariance spectrum generation, where ordering, positivity, spectral bounds, and eigenvalue interactions provide natural structural information.   We introduce Truncated Dyson Brownian Motion (T-DBM), a structure-guided generative diffusion framework that builds Coulomb repulsion and logarithmic barriers directly into the stochastic dynamics. By separating analytically specified structural forces from a learned residual score, our approach preserves spectral feasibility while allowing data-driven adaptation to the target distribution. We establish global strong well-posedness, boundary non-attainm
    
[^123]: 跨模态漂移

    Cross-modal drifting

    [https://arxiv.org/abs/2612.50266](https://arxiv.org/abs/2612.50266)

    提出跨模态漂移（CMD）框架，通过邻近源观测的成对目标按源空间距离加权构建条件目标代理来训练生成器，在生物基准上取得最低平均能量分数，且推理时仅需单次网络评估、无需邻域检索。

    

    当每个源观测只有一个观测到的目标时，从成对模态中学习条件分布可能具有挑战性。对于条件漂移而言，将该单一成对目标用作经验目标只能指定一个点质量，而非总体条件分布。我们提出了跨模态漂移，这是一个从邻近源观测的成对目标出发构建条件目标代理的框架，并按它们在源空间中的接近程度进行加权。漂移场训练生成器以匹配该代理。我们评估了原始漂移场和核梯度漂移场，并可选择利用局部目标空间协方差对代理进行平滑。所得生成器在单次网络评估中即可生成每个样本，推理时无需进行邻域检索。在生物基准测试中，CMD变体在所评估的方法中取得了最低的平均能量分数，而最佳漂移场的选择取决于……（摘要原文在此截断）

    arXiv:2612.50266v1 Announce Type: new  Abstract: Learning a conditional distribution from paired modalities can be challenging when each source observation has only one observed target. For conditional drifting, using that single paired target as the empirical target specifies a point mass rather than the population-conditional. We introduce cross-modal drifting (CMD), a framework that constructs a conditional target proxy from the paired targets of nearby source observations, weighted by their source-space proximity. A drifting field trains the generator to match this proxy. We evaluate both the original and kernel-gradient drifting fields, with optional smoothing of the proxy using local target-space covariance. The resulting generator produces each sample in a single network evaluation, with no neighborhood retrieval required at inference. On the biological benchmarks, CMD variants achieve the lowest mean Energy Score among the evaluated methods, with the best field depending on the
    
[^124]: 蒸馏，然后回测：评估时间序列基础模型在其可能见过的年份上的表现

    Distill, Then Backtest: Evaluating Time Series Foundation Models on Years They May Have Seen

    [https://arxiv.org/abs/2612.50264](https://arxiv.org/abs/2612.50264)

    提出了一种“蒸馏后回测”方法，通过让学生模型模仿时间序列基础模型的行为并在数十年历史数据上回测，从而在模型可能已见过评估年份的情况下对其长期性能做出可靠、覆盖良好的估计。

    

    时间序列基础模型可能已经见过用于评估它的那些年份数据，然而其截止日期之后的短暂窗口期可能会对长期性能给出误导性的图景。我们从模型在该窗口上的预测以及在时间上向前回溯阅读的历史情境中学习模型的行为。“蒸馏，然后回测”方法用一个学生模型在这些答案上进行训练，然后在数十年的数据上对其进行回测，并通过窗口内教师模型与学生模型之间的分数差距来修正估计值。针对固定学生模型的一个理论界将评估误差与模仿误差以及学生拟合历史记录的能力联系起来，这启发了两个学生模型的设计：一个用于追求精度的神经网络和一个用于抵御后见之明的线性映射。在涉及三个领域八个预训练模型的注册测试中，相对于一年窗口，神经网络将估计性能差距的平方误差降低了74%至97%，名义95%置信区间的经验覆盖率达到94.9%至100%。当模型在……上进行训练或调优时……（原文在此处截断）

    arXiv:2612.50264v1 Announce Type: new  Abstract: A time series foundation model may have seen the years used to evaluate it, yet the short window after its cutoff can give a misleading picture of long-run performance. We learn the model's behavior from its forecasts on that window and on historical contexts read backwards in time. Distill, then backtest trains a student on these answers, backtests it over decades and corrects the estimate by the score gap between model and student in the window. A bound for a fixed student relates evaluation error to imitation error and the student's capacity to fit the record, motivating two students, a network for precision and a linear map for resistance to hindsight. In registered tests with eight pretrained models across three domains, the network reduces the squared error of estimated performance gaps by 74 to 97% relative to a one-year window, with empirical coverage of 94.9 to 100% for nominal 95% intervals. When models are trained or tuned on 
    
[^125]: CHAT：针对表格模型的自动化、约束化及硬标签攻击

    CHAT: Automated, constrained and hard-label attacks on tabular models

    [https://arxiv.org/abs/2612.50258](https://arxiv.org/abs/2612.50258)

    该论文提出CHAT方法，利用大语言模型自动挖掘高质量领域约束，并实现了首个针对表格模型的硬标签实用黑盒对抗攻击。

    

    评估表格模型的对抗鲁棒性尤其具有挑战性，因为输入扰动必须满足领域约束（即特征之间的语义关系）才能反映真实样本。大多数现有攻击依赖于人工创建的约束，而这些约束本质上是有限的。此外，由于现有攻击依赖模型梯度或输出分数，它们在只有硬标签可用的实际场景中并不适用。我们通过利用大语言模型（LLM）自动挖掘丰富、高质量的约束来解决第一个挑战。我们对从TabularBench中三个数据集提取的约束进行的评估表明，LLM生成的约束几乎完全涵盖了人工约束，覆盖了人工方法未能发现的额外关键约束，并且在领域专家的质量评估中获得了高分。我们通过提出首个针对表格模型的硬标签实用黑盒攻击来解决第二个挑战。

    arXiv:2612.50258v1 Announce Type: new  Abstract: Evaluating tabular models' adversarial robustness is particularly challenging, as input perturbations must satisfy domain constraints (i.e., semantic relationships between features) to reflect realistic samples. Most existing attacks rely on manually created constraints which are inherently limited. Moreover, as they rely on model gradients or output scores, existing attacks are inadequate for practical settings where only hard labels are available. We address the first challenge by leveraging a large language model (LLM) to automatically mine rich, high-quality constraints. Our evaluation of constraints derived for three datasets from TabularBench shows that LLM-generated constraints almost fully capture manual constraints, cover additional critical constraints not found manually, and score highly on quality assessment by domain experts. We address the second challenge by proposing the first hard-label practical black-box attack on tabu
    
[^126]: 贝叶斯小波：贝叶斯网络的目标连接多分辨率逼近

    Bayesian Wavelets: Target-Connected Multiresolution Approximation of Bayesian Networks

    [https://arxiv.org/abs/2612.50257](https://arxiv.org/abs/2612.50257)

    本文提出“贝叶斯小波”——贝叶斯网络联合对数概率的多分辨率分解方法，揭示了网络结构如何导致“更好地逼近联合分布反而可能降低预测精度”这一反直觉现象，并将预测误差与传播小波的幅值联系起来。

    

    贝叶斯网络逼近中的一个自然问题是：哪些依赖关系应当保留，哪些应当舍弃。我们研究了网络结构如何影响这一选择，无论是在逼近联合分布时，还是在预测特定变量时。本文提出了贝叶斯小波，即贝叶斯网络联合对数概率的一种多分辨率分解。给定边数预算，我们从目标出发反向构建逐级逼近，重建条件概率表，并追踪每一次局部细化对预测的影响。对联合分布更好的逼近可能导致更差的预测。分析展示了网络结构如何支配这一现象，并将预测误差与传播的贝叶斯小波的幅值联系起来。应用于新观测时，这些小波同样可以度量剪除整条分支对预测的影响。

    arXiv:2612.50257v1 Announce Type: new  Abstract: A natural question in the approximation of Bayesian networks is which dependencies to retain and which to discard. We study how the structure of the network affects this choice, both in approximating the joint distribution and in predicting a particular variable. In this paper we introduce Bayesian Wavelets, a multiresolution decomposition of the joint log probability of a Bayesian network. Given an edge budget, we construct successive approximations backward from the target, reconstructing the conditional probability tables and tracing the effect of each local refinement on prediction. A better approximation of the joint distribution can lead to worse predictions. The analysis shows how network structure governs this phenomenon and relates predictive error to the magnitudes of the propagated Bayesian Wavelets. Applied to new observations, these same wavelets measure how pruning an entire branch affects prediction.
    
[^127]: 基于分段级解剖学标签的冠状动脉分割多类别数据集

    A Multiclass Dataset For Coronary Artery Segmentation With Segment-Level Anatomical Labels

    [https://arxiv.org/abs/2612.50256](https://arxiv.org/abs/2612.50256)

    提出了MACS-18数据集，为40例CCTA图像提供拓扑连续的管腔重新标注，并依据SCCT-18标准给出760个分段级解剖学标签，弥补了现有开放冠状动脉分割数据集管腔不连续、缺乏标准化区域标注的不足。

    

    开放获取的冠状动脉分割数据集通常缺乏解剖学保真度，存在管腔不连续和缺失临床标准化区域标注的问题。这些特性限制了此类数据集在分段特异性报告和血流动力学仿真中的实用性。我们提出了MACS-18（多类别解剖学冠状动脉分割18分段）数据集，该数据集为来自ASOCA队列的40例冠状动脉计算机断层扫描血管造影（CCTA）数据提供了连续的、拓扑结构准确的管腔重新标注。真实值标签经过精炼，以确保从主动脉根部到远端分支的血管连接性不间断。区域标注遵循心血管计算机断层扫描学会18分段（SCCT-18）模型，在整个队列中共提供了760个分段级掩码。文中还包含技术验证，即在原始ASOCA标注和MACS-18重新标注上分别训练并评估nnU-Net框架。

    arXiv:2612.50256v1 Announce Type: cross  Abstract: Open-access coronary artery segmentation datasets often lack anatomical fidelity, exhibiting lumen discontinuities and missing clinically standardized regional labeling. These characteristics limit their utility for segment-specific reporting and hemodynamic simulations. We present the MACS-18 (Multiclass Anatomical Coronary Segmentation 18-segment) dataset, which provides continuous, topologically accurate lumen re-annotations for 40 coronary computed tomography angiography (CCTA) volumes from the ASOCA cohort. Ground truth labels were refined to ensure uninterrupted vessel connectivity from the aortic root to distal branches. Regional labeling follows the Society of Cardiovascular Computed Tomography 18-segment (SCCT-18) model, providing 760 segment-level masks across the cohort. A technical validation is included, in which the nnU-Net framework is trained and evaluated on both the original ASOCA annotations and the MACS-18 re-annota
    
[^128]: ReCarve：当分片由数据本身切分而成时的精确机器遗忘

    ReCarve: Exact Unlearning When Shards Are Carved from the Data

    [https://arxiv.org/abs/2612.50250](https://arxiv.org/abs/2612.50250)

    提出ReCarve方法，揭示当数据分片划分由数据本身推导（如聚类或流分段）而非预先固定时精确遗忘会失效，并通过每次删除后基于存储的摘要统计信息重新计算划分来满足“结构性再训练等价性”条件，从而在数据驱动分片场景下实现精确遗忘。

    

    机器遗忘旨在从模型中移除特定训练记录的影响，而精确遗忘要求最终结果等同于在不包含这些记录的情况下从头重新训练的模型。为了避免完全重新训练，SISA等分片方法将数据划分为多个分片，为每个分片训练一个模型，并仅重新训练受影响的分片。这种方法的精确性依赖于划分是预先固定的。然而，许多系统的划分是从数据本身推导出来的，例如通过对记录进行聚类，或在输入数据发生变化时对数据流进行分段。我们证明在这种情况下精确性会失效：删除一条记录可能会改变重新训练所产生的划分。因此，精确遗忘还需要一个额外条件——结构性再训练等价性：每次删除后，数据划分也必须与重新训练所产生的划分一致。我们提出ReCarve，它在每次删除后基于存储的摘要统计信息而非原始数据重新计算划分。对于具有d个特征的T步数据流，……

    arXiv:2612.50250v1 Announce Type: new  Abstract: Machine unlearning removes the influence of specific training records from a model. Exact unlearning requires the result to equal a model retrained from scratch without them. To avoid full retraining, sharded methods such as SISA split the data into shards, train one model per shard, and retrain only the affected shard. This is exact because the partition is fixed in advance. Many systems, however, derive it from the data, by clustering records or by segmenting a stream when incoming data changes. We show that exactness then fails: deleting one record can change the partition retraining would produce. Exact unlearning thus requires a further condition, structural retrain-equivalence: after each deletion, the partition must also match the one retraining would produce. We propose \rc{}, which recomputes the partition after every deletion from stored summary statistics instead of raw data. For a stream of $T$ steps with $d$ features, segmen
    
[^129]: 协方差混合后验的高斯近似

    Gaussian approximation for covariance-mixture posteriors

    [https://arxiv.org/abs/2612.50244](https://arxiv.org/abs/2612.50244)

    该论文提出一个谱比率判据，精确刻画了协方差混合后验的高斯近似（矩匹配与Kass--Steffey近似）的精度：比率为零时误差消失，有界时误差由均值与协方差得分主导，发散时后验与任何高斯分布分离，并据此为二次可信区域推导了分位数校正。

    

    我们研究了在具有固定数量未知协方差尺度的Gaussian先验下，回归均值向量的联合后验分布。我们确定了一个谱比率，该比率决定了后验矩匹配和Kass--Steffey高斯近似的精度。其分子是对先验支撑上残差特征值的平方求和，其分母度量后验在尺度上的曲率。在内部尺度条件下，当该比率趋于零时，两种近似的总变差误差恰好消失。当比率有界时，其主导误差是一个涉及均值得分和协方差得分的高斯比较。当比率发散时，后验分布与任何高斯分布都会分离，尽管对于维数阶数小于尺度曲率的投影，矩匹配仍然保持精确。对于二次可信区域，我们确定了对尺度不确定性最敏感的权重，并推导出了分位数校正。

    arXiv:2612.50244v1 Announce Type: cross  Abstract: We study the joint posterior of a regression mean vector under a Gaussian prior with a fixed number of unknown covariance scales. We identify a spectral ratio that determines the accuracy of both posterior moment matching and the Kass--Steffey Gaussian approximation. Its numerator sums squared residual eigenvalues on the prior support. Its denominator measures posterior curvature in the scales. Under interior scale conditions, both total variation errors vanish exactly when the ratio vanishes. At bounded ratios, their leading error is a Gaussian comparison involving the mean and covariance scores. When the ratio diverges, the posterior separates from every Gaussian, although moment matching remains accurate for projections of dimension smaller in order than the scale curvature. For quadratic credible regions, we identify the weights most sensitive to scale uncertainty and derive a quantile correction. We characterize when corrected reg
    
[^130]: 还有多少可学？在学习曲线之外预测模型精度

    How Much Is Left to Learn? Predicting Model Accuracy Beyond the Learning Curve

    [https://arxiv.org/abs/2612.50236](https://arxiv.org/abs/2612.50236)

    该论文提出从小规模试验样本估计预测模型在更长历史或更多观测下的精度提升空间，通过岭回归偏差外推的稳定性指数、条件二阶矩估计以及“难度相等孪生”方法，实现了对线性和非线性学习器学习曲面的可靠预测。

    

    一个预测模型能从更长的历史数据或每期更多的观测中获得多大收益？我们从一个小的有标注试验样本中估计这一“学习曲面”。对于岭回归的总体平方偏差，我们证明了外推的一个锐利稳定性指数：两条这样的曲线可以在整个观测范围内一致到信号能量的0.3%以内，但在惩罚缩减16倍时却相差29%。试验结果的乘积提供了第二个信息来源。对于对标签呈线性的学习器，三类条件二阶矩决定了平方预测风险。在已知谱和独立高斯期汇总的情形下，我们给出了岭回归偏差平方缩减的速率最优估计量。为了评估非线性学习器，我们利用这些矩生成难度相等的孪生数据集，并在每个目标规模下训练学习器本身。在两项针对27个面板数据的回顾性评估中，孪生方法预测了滚动测试的R²。

    arXiv:2612.50236v1 Announce Type: new  Abstract: How much would a forecasting model gain from a longer history or more observations per period? We estimate this learning surface from a small labelled pilot. For the population squared bias of ridge regression, we prove a sharp stability exponent for extrapolation. Two such curves can agree to within 0.3% of signal energy throughout the observed range yet differ by 29% at a sixteenfold reduction in penalty. Products of pilot outcomes provide a second source of information. For learners linear in the labels, three types of conditional second moments determine squared prediction risk. We give a rate-optimal estimator of the reduction in ridge bias squared for a known spectrum and independent Gaussian period summaries. To evaluate nonlinear learners, we use these moments to generate equal-difficulty twins and train the learner itself at each target size. In two retrospective evaluations on 27 panels, the twins predict the rolling-test R^2 o
    
[^131]: 面向局部注意力解码器的缓存完备锥形预填充

    Cache Complete Cone Prefill for Local-Attention Decoders

    [https://arxiv.org/abs/2612.50232](https://arxiv.org/abs/2612.50232)

    提出C3P方法，通过从输出logits和缓存状态反向追踪依赖关系、仅执行必要的锥形计算子集，在无需训练或校准且保留预训练权重的前提下，将局部注意力解码器的预填充延迟最高降低10.6%。

    

    预填充在生成开始之前对提示词进行处理，直接影响首个token的生成时间。在采用局部注意力的解码器中，这部分工作中的一部分既不影响下一个token，也不影响后续任何token。我们提出了缓存完备锥形预填充（C3P），这是一种无需训练和校准的局部注意力解码器加速器，它保留了预训练权重和原生解码接口。C3P从请求的logits以及后续解码所读取的缓存状态出发反向追踪依赖关系，然后仅执行由此得到的“锥形”计算集合。我们证明该方法在实数运算下能精确复现logits和缓存状态，并且在仅删除原始操作的调度方案中是最小的。我们推导出了每层必须处理多少个token位置的闭式表达式，解释了提示词长度、注意力窗口大小和模型深度如何决定可获得的节省。在A100上，C3P将BF16 Mistral-7B的预填充延迟相比FlashAttention-最高降低了10.6%。

    arXiv:2612.50232v1 Announce Type: cross  Abstract: Prefill processes a prompt before generation begins and contributes directly to the time to first token. In decoders with local attention, part of this work affects neither the next token nor any later one. We propose Cache Complete Cone Prefill (C3P), a training- and calibration-free accelerator for local-attention decoders that retains pretrained weights and the native decoding interface. C3P traces dependencies backward from the requested logits and the cached state read by later decoding, then executes only the resulting cone. We prove that it reproduces both exactly in real arithmetic and is minimal among schedules that only delete original operations. We derive closed-form expressions for how many token positions each layer must process, explaining how prompt length, attention window size, and model depth determine the available savings. On an A100, C3P reduces BF16 Mistral-7B prefill latency by up to 10.6% over a FlashAttention-
    
[^132]: 建筑能源系统机器学习研究中的可重复性与模型评估实践

    Reproducibility and Model Evaluation Practices in Machine Learning Research on Building Energy Systems

    [https://arxiv.org/abs/2612.50230](https://arxiv.org/abs/2612.50230)

    该研究通过对215篇建筑能源系统领域机器学习论文的系统评估，首次揭示了该领域可重复性和模型评估实践严重缺失的问题——仅4%的论文公开代码、仅6%设置朴素基线、仅3%进行统计显著性检验，为改进该领域的研究规范提供了实证依据。

    

    机器学习（ML）广泛应用于建筑能源系统的研究中，但人们对该领域的可重复性和模型评估实践知之甚少。我们使用结构化检查清单，对2017年至2026年间发表的215篇将监督式机器学习应用于建筑能源系统的期刊论文进行了分层随机抽样评估。仅有4%的论文公开分享了其源代码，4%分享了自己的数据，2%两者兼有。九个代码仓库中没有一个提供了重现报告结果的说明。尽管59%的论文将所提方法与其他统计或机器学习模型进行了比较，但仅有6%包含了朴素基线。19%的论文报告了单个模型性能的不确定性，1%报告了性能差异的不确定性，3%对性能差异进行了统计检验。我们发现开放获取与封闭获取论文之间几乎没有系统性差异的证据。

    arXiv:2612.50230v1 Announce Type: new  Abstract: Machine learning (ML) is widely used in research on building energy systems, but little is known about reproducibility and model evaluation practices in this field. Using a structured checklist, we assessed a stratified random sample of 215 journal articles published between 2017 and 2026 that applied supervised ML to building energy systems. Only 4% of articles openly shared their source code, 4% shared their own data, and 2% shared both. None of the nine code repositories provided instructions for reproducing the reported results. Although 59% of articles compared the proposed method with another statistical or ML model, only 6% included a na\"{\i}ve baseline. Uncertainty in individual model performance was reported in 19% of articles, uncertainty in performance differences in 1%, and a statistical test of performance differences in 3%. We found little evidence of systematic differences between open-access and closed-access articles. J
    
[^133]: JEPA-Loc：通过世界模型以更少无线资源学习用户设备追踪

    JEPA-Loc: Learning to Track with Fewer Wireless Resources via World Models

    [https://arxiv.org/abs/2612.50227](https://arxiv.org/abs/2612.50227)

    该论文提出JEPA-Loc，通过基于联合嵌入预测架构（JEPA）学习世界模型来维护UE的潜在信念状态，从而在UE移动性和信道特性未知的情况下，智能地在各基站和时隙间分配PRS资源，以更少的无线资源实现5G/6G网络中的持续用户设备追踪。

    

    5G和6G网络中的许多基于位置的服务需要对用户设备（UE）进行持续追踪，但在每个时隙都传输定位参考信号（PRS）会占用大量的时频资源。这引出了一个核心问题：如何在各基站（BS）之间以及各时隙之间分配PRS资源，以更少的资源实现对UE的追踪。我们研究的这一问题中，中央控制器在每个时隙决定每个基站使用多少子载波来传输PRS，目标是最小化PRS成本与追踪误差的加权和。我们将该问题形式化为部分可观测马尔可夫决策过程，并将其分解为估计子问题和策略优化子问题。由于UE的移动性和特定站点的信道特性是未知的，我们提出JEPA-Loc，它基于联合嵌入预测架构学习一个世界模型。该世界模型维护UE的潜在信念状态，从中可以……（原文摘要在此处截断）

    arXiv:2612.50227v1 Announce Type: cross  Abstract: Continuous user equipment (UE) tracking is required by many location-based services in 5G and 6G networks, but transmitting the positioning reference signal (PRS) in every slot occupies a large amount of time-frequency resources. This raises the question of how to allocate the PRS across base stations (BSs) and slots to track the UE with fewer resources. We study this problem where a central controller decides in each slot how many subcarriers each BS uses for the PRS, with the goal of minimizing a weighted sum of the PRS cost and the tracking error. We formulate it as a partially observable Markov decision process and decompose it into an estimation subproblem and a policy optimization subproblem. Since the UE mobility and the site-specific channel are unknown, we propose JEPA-Loc, which learns a world model based on the joint embedding predictive architecture (JEPA). The world model keeps a latent belief state of the UE, from which t
    
[^134]: μAP：无限宽度极限下基于标准注意力的特征学习

    $\mu$AP: Feature Learning with Standard Attention in the Infinite-Width Limit

    [https://arxiv.org/abs/2612.50218](https://arxiv.org/abs/2612.50218)

    该论文提出广义最大特征学习原理（μAP），突破了μP中1/n注意力缩放的限制，使得Transformer在无限宽度极限下也能采用标准的1/√n注意力缩放实现有效的特征学习。

    

    摘要：最大更新参数化（μP）使得超参数能够从小型神经网络迁移到更宽的神经网络（Yang & Hu, 2021; Yang et al., 2021）。它根据宽度对初始权重和学习率进行缩放，以控制信号在初始化时以及训练过程中的传播。然而，在Transformer中，原始的μP公式使用注意力乘子1/n——即 q^T k / n，其中 n 是头维度——而非标准乘子1/√n（Vaswani et al., 2017），以保持注意力logits有界。对于通过SGD训练的单层注意力，我们证明了用于推导μP的准则唯一地选择了1/n；而在相同的稳定性准则下，1/√n缩放会导致输入表示的变化随 n 的增长而消失。为了将μP扩展到1/n缩放之外，我们提出了广义最大特征学习原理（generalized μ-Principle），它放宽了对……的要求（原文摘要在此处截断）。

    arXiv:2612.50218v1 Announce Type: cross  Abstract: The maximal update parametrization ($\mu$P) enables hyperparameter transfer from smaller to wider neural networks (Yang & Hu, 2021; Yang et al., 2021). It scales initial weights and learning rates with width to control signal propagation both at initialization and during training. In Transformers, however, the original $\mu$P formulation uses the attention multiplier $1/n$---i.e., $q^{\mathsf{T}}k/n$, where $n$ is the head dimension---rather than the standard multiplier $1/\sqrt{n}$ (Vaswani et al., 2017) to keep attention logits bounded. For single-layer attention trained by SGD, we show that the criteria used to derive $\mu$P uniquely select $1/n$, whereas under the same stability criterion, $1/\sqrt{n}$ scaling forces changes in the input representation to vanish as $n$ grows. To extend $\mu$P beyond $1/n$ scaling, we propose the generalized Maximal Feature Learning Principle (generalized $\mu$-Principle), which relaxes the requirem
    
[^135]: 保存过去学习所需的信息

    Information Required to Preserve Past Learning

    [https://arxiv.org/abs/2612.50215](https://arxiv.org/abs/2612.50215)

    该论文提出一个共享响应框架，量化了在持续学习中为保持旧任务准确度并适应新查询所需的历史信息量，并揭示出将查询延迟到压缩之后会使记忆代价从 Θ(N) 上升到 Θ(N^{3/2}) 比特。

    

    在持续学习与后训练中，学习者必须在学习新任务的同时保持旧任务上的性能，然而在压缩历史信息时，未来的任务往往是未知的。我们提出这样的问题：在精确拟合新查询的同时，为维持旧任务的精细准确度需要多少历史信息，以及查询的时机与结构特征如何改变这一代价。受这些问题的启发，我们引入了一个共享响应框架，用于量化单个未来响应能够同时服务的最大历史集合规模。对于保护性更新，该框架给出了一个通用秩的精细准确度记忆定律，其在三个对数因子范围内是紧致的。对于部分可观测的输出，我们得到了一个尖锐的容忍窗口，而在该窗口的中心，将查询推迟到压缩之后会使代价从 Θ(N) 比特提升至 Θ(N^{3/2}) 比特（固定秩 r≥2，维度量级为 N）。我们还获得了关于共享关联的尖锐分离结果。

    arXiv:2612.50215v1 Announce Type: new  Abstract: In continual learning and post-training, a learner must preserve performance on old tasks while learning new ones, yet the future task is often unknown when history is compressed. We ask how much historical information is required at fine old-task accuracy while fitting a new query exactly, and how query timing and structural features change this cost. Motivated by those questions, we introduce a shared-response framework that quantifies how large a collection of histories a single future response can simultaneously serve. For protective updates, the framework yields a general-rank fine-accuracy memory law tight within three logarithmic factors. For partially observed outputs, we obtain a sharp tolerance window, and at its center delaying the query until after compression raises the cost from $\Theta(N)$ to $\Theta(N^{3/2})$ bits for fixed rank $r\ge2$ and dimensions of order $N$. We also obtain sharp separations for shared associations,
    
[^136]: 用于评估文本生成模型的E-CONAN框架

    E-CONAN Framework for Evaluating Textual Generative Models

    [https://arxiv.org/abs/2612.50213](https://arxiv.org/abs/2612.50213)

    该研究将最初面向文本简化的E-CONAN语义评估框架扩展至更广泛的生成式语言任务和多语言场景，通过基于大语言模型的文本蕴含判断来评估生成文本的语义一致性，并提供逻辑语义准确性与软逻辑语义准确性两个互补的评估指标。

    

    评估大型语言模型（LLM）仍然是一项重大挑战，因为传统的词汇级评估指标往往无法捕捉生成文本中的语义等价性和语言变化形式，而人工评估则成本高昂、主观性强且难以规模化。基于我们之前提出的E-CONAN——一个最初为文本简化任务开发的语义评估框架，本研究将该框架扩展到更广泛的生成式语言任务，并探究其在不同语言中的适用性。E-CONAN利用基于大型语言模型的文本蕴含（TE）技术来评估生成输出与其对应参考文本之间的语义一致性。基于这一方法，该框架提供了两个互补的评估指标：逻辑语义准确性（Logical Semantic Accuracy），这是一种二元指标，专为在生产环境中评估生成输出的语义质量而设计；以及软逻（摘要在此处截断）

    arXiv:2612.50213v1 Announce Type: cross  Abstract: Evaluating large language models (LLMs) remains a significant challenge, as conventional lexical evaluation metrics often fail to capture semantic equivalence and linguistic variations in generated text, while human evaluation remains costly, subjective, and difficult to scale. Building on our previous work introducing E-CONAN, a semantic evaluation framework initially developed for text simplification, this study extends the framework to a broader range of generative language tasks and investigates its applicability across different languages. E-CONAN leverages Large Language Models for Textual Entailment (TE) to assess semantic consistency between generated outputs and their corresponding reference texts. Based on this approach, the framework provides two complementary evaluation metrics: Logical Semantic Accuracy, a binary metric designed for assessing the semantic quality of generated outputs in production environments, and Soft Lo
    
[^137]: 超越捷径学习，选择性教学：面向乳腺癌多任务精准肿瘤学的多组学特权学习

    Learn Beyond Shortcuts, Teach With Selectivity: Multi-Omics Privileged Learning for Multitask Precision Oncology in Breast Cancer

    [https://arxiv.org/abs/2612.50210](https://arxiv.org/abs/2612.50210)

    该论文提出多组学选择性教学框架（MOST），通过显著性正则化教师抑制多模态捷径、并以信息瓶颈专家混合实现选择性知识迁移，从而在乳腺癌多任务精准肿瘤学中提升仅基于DCE-MRI的分子预测性能。

    

    乳腺癌精准肿瘤学依赖于分子谱分析，但该方法成本高且耗时；而治疗前DCE-MRI虽为常规检查，却仅携带间接的分子信号。使用特权信息学习（LUPI）可以在训练阶段利用配对的多组学数据来提升仅基于DCE-MRI的预测能力，然而以往的方法隐含地将教师模型的准确率等同于可教学性。联合训练的多模态教师模型往往通过少数主导特征走捷径，而现有的LUPI方法不加区分地迁移其知识，其中包括无法从DCE-MRI中恢复的组学特有信号、跨任务干扰，以及被样本内乐观性所掩盖的患者特异性误差。我们提出了多组学选择性教学（MOST），这是一个“广泛学习、选择性教学”的多任务框架。显著性正则化教师（SRT）通过显著性引导的一致性损失来抑制捷径，信息瓶颈专家混合（IB-MoE）……

    arXiv:2612.50210v1 Announce Type: cross  Abstract: Precision oncology in breast cancer relies on molecular profiling, which is costly and slow, whereas pretreatment DCE-MRI is routine yet carries only indirect molecular signals. Learning using privileged information (LUPI) can use paired multi-omics during training to improve DCE-MRI-only prediction, yet prior methods implicitly equate teacher accuracy with teachability. A jointly trained multimodal teacher tends to take shortcuts through a few dominant features, and existing LUPI methods transfer its knowledge indiscriminately, including omics-exclusive signals unrecoverable from DCE-MRI, cross-task interference and patient-specific errors masked by in-sample optimism. We propose Multi-Omics Selective Teaching (MOST), a multitask framework that learns broadly and teaches selectively. A Saliency-Regularized Teacher (SRT) suppresses shortcuts with a saliency-guided consistency loss. An Information-Bottleneck Mixture of Experts (IB-MoE) 
    
[^138]: 面向真实世界多人扑克的超人类人工智能

    Superhuman AI for real-world multiplayer poker

    [https://arxiv.org/abs/2612.50198](https://arxiv.org/abs/2612.50198)

    AlphaBelief是首个在筹码和规则可变的真实多人扑克环境中击败世界顶尖职业选手的AI，仅通过单个服务器上的自我对弈训练、不依赖任何人类数据，即可实时做出超人类水平的决策。

    

    扑克是一款流行的游戏，也是长期用于不完全信息游戏的人工智能基准测试。早期的系统仅在固定的筹码和规则设置下击败了多人扑克的顶尖职业选手，而真实的牌桌上筹码和规则都会变化。我们提出了AlphaBelief，这是第一个人工在筹码和规则可变的多人扑克中击败顶尖职业选手的人工智能。AlphaBelief使用单个模型，仅通过在单个服务器上的自我对弈进行训练，不使用任何人类游戏数据，并在牌桌上实时计算每一个决策。在涵盖三种规则变体、每手牌重新抽取筹码的超过12,000手牌对局中，两位世界排名前100的职业选手各自面对五个AlphaBelief副本，合计每手牌估计损失97±38毫大盲注。因此，一个结合实时搜索的单一自我对弈模型，即可在变化的多人扑克牌桌上实现超人类的游戏水平。

    arXiv:2612.50198v1 Announce Type: new  Abstract: Poker is a popular game and a long-standing artificial intelligence benchmark for imperfect-information games. Earlier systems defeated top professionals at multiplayer poker only at a fixed setting of stacks and rules, whereas real tables vary in both. We introduce AlphaBelief, the first artificial intelligence to beat top professionals at multiplayer poker with varying stacks and rules. AlphaBelief uses one model trained solely by self-play on one server without human game data, computing every decision in real time at the table. Over 12,000 hands across three rule variants with stacks redrawn every hand, two top-100 professionals each faced five AlphaBelief copies and together lost an estimated $97 \pm 38$ milli-big-blinds per hand. A single self-play model with real-time search thus supports superhuman play across changing multiplayer poker tables. Website: https://www.alphabelief.com; Code: https://github.com/lbn187/AlphaBelief.
    
[^139]: MAGE：用于大语言模型家族指纹识别的矩阵加权注意力图能量

    MAGE: Matrix-Weighted Attention Graph Energies for LLM Family Fingerprinting

    [https://arxiv.org/abs/2612.50197](https://arxiv.org/abs/2612.50197)

    MAGE 框架将自注意力建模为矩阵加权图并定义三种注意力能量指标，其逐层分布在不同输入下保持高度一致，可作为模型指纹用于大语言模型家族的分类识别。

    

    大语言模型（LLM）开发中的透明度不足促使人们开展溯源分析，以区分独立开发的模型与衍生模型。我们提出了矩阵加权注意力图能量，这是一个用于提取可作为模型指纹的注意力指标的框架。MAGE 将自注意力表示为矩阵加权图，其中词元作为节点，注意力加权的值-输出投影矩阵作为边权重。受这一表示形式和拉普拉斯二次能量形式的启发，我们定义了三种注意力能量指标。在所评估的提示上，每种指标的逐层分布曲线均表现出较高的模型内皮尔逊相关性。尽管注意力依赖于输入，这种一致性仍支持将这些指标用作模型指纹。为评估这些分布曲线的实用性，我们构建了一个模型家族分类器，利用动态时间规整来比较三种指标经 z 分数归一化的逐层分布。

    arXiv:2612.50197v1 Announce Type: new  Abstract: Limited transparency in large language model (LLM) development motivates provenance analysis to distinguish independently developed models from derivatives. We introduce Matrix-weighted Attention Graph Energies (MAGE), a framework for extracting attention metrics that can be used as model fingerprints. MAGE represents self-attention as a matrix-weighted graph, with tokens as nodes and attention-weighted value-output projection matrices as edge weights. Inspired by this representation and the Laplacian quadratic energy form, we define three attention energy metrics. Each metric's layerwise profiles show high within-model Pearson correlations across the evaluated prompts. This consistency despite input-dependent attention supports their use as model fingerprints. To evaluate the utility of these profiles, we construct a model family classifier that compares the three metrics' z-score-normalized layerwise profiles using Dynamic Time Warping
    
[^140]: 每次微调运行都需要自己的数据选择策略吗？

    Does Each Fine-Tuning Run Need Its Own Data Selection Strategy?

    [https://arxiv.org/abs/2612.50196](https://arxiv.org/abs/2612.50196)

    该论文通过在七条数据选择规则间交换最终选择来量化“为每次微调运行定制数据选择策略”的收益，发现大部分汇总收益在交换后依然保留，表明收益主要来自通用有效的规则而非针对单次运行的定制。

    

    在固定的微调预算下，训练样本的选择既决定了语言模型能学到什么，也决定了它会遗忘什么。一些数据选择器利用模型的预测来选择用于对样本排序的规则。一个选择器仅仅通过偏向一条在多次运行中都表现良好的规则，就能胜过对规则的均匀随机抽取。这种比较留下了一个未决问题：选择器通过将规则与单次运行相匹配究竟能获得多少收益。我们通过在七条规则之间交换最终选择来衡量这一收益——在保持各规则使用频率不变的同时，让每个模型对自己的样本进行排序。在从选择过程中留出的科学问题上，大部分汇总收益在交换后依然保留，尽管在医学与法律领域所估计的份额有所不同。

    arXiv:2612.50196v1 Announce Type: new  Abstract: Under a fixed fine-tuning budget, the choice of training examples affects both what a language model learns and what it forgets. Some selectors use the model's predictions to choose a rule for ranking examples. A selector can outperform a uniform draw over rules simply by favoring one that works well across runs. That comparison leaves open how much the selector gains by matching rules to individual runs. We measure this gain by exchanging final choices among seven rules, preserving their frequencies while each model ranks its own examples. On science questions held out from selection, most of the pooled gain survives the exchange, though the estimated share differs between medicine and law.
    
[^141]: CounterGround3D：利用反事实干预基准探测并改进3D大型多模态模型的视觉定位能力

    CounterGround3D: Probing and Improving 3D LMM Grounding with a Counterfactual Intervention Benchmark

    [https://arxiv.org/abs/2612.50188](https://arxiv.org/abs/2612.50188)

    该论文提出CounterGround3D反事实干预基准，通过重新着色、翻转、添加、移除、替换和移动六种点云干预操作，直接检验3D大型多模态模型的定位预测是否真正基于视觉证据，揭示并改进其过度依赖语言先验而忽视视觉输入的问题。

    

    可靠的3D视觉定位要求大型多模态模型（LMM）将其预测建立在点云中呈现的视觉证据之上。然而，现有的3D LMM往往被语言先验和数据集层面的相关性所主导，经常忽视视觉输入。我们提出了CounterGround3D，这是一个反事实干预基准，可直接评估模型预测是否能跟随对点云实施的受控干预。CounterGround3D包含六种干预类型，即重新着色、翻转、添加、移除、替换和移动。重新着色与翻转提供“原始—编辑后”场景对及相应答案，从而能够对答案关键干预的敏感性进行配对评估。其余四种物体级干预则通过编辑后场景的准确率，将评估扩展至物体的存在性、身份与空间配置。重新着色与物体子集还额外支持在无关编辑下的不变性评估。

    arXiv:2612.50188v1 Announce Type: cross  Abstract: Reliable 3D grounding requires large multimodal models (LMMs) to base their predictions on the visual evidence present in the point cloud. However, existing 3D LMMs tend to be dominated by language priors and dataset-level correlations, while frequently neglecting visual input. We introduce CounterGround3D, a counterfactual intervention benchmark that directly evaluates whether model predictions track controlled interventions in the point cloud. CounterGround3D comprises six types of interventions, namely, recolor, flip, add, remove, replace, and move. Recolor and flip provide original--edited scene pairs with corresponding answers, enabling paired evaluation of sensitivity to answer-critical interventions. The other four object interventions extend the evaluation suite to object existence, identity, and spatial configuration through edited scene accuracy. Recolor and object subsets additionally support invariance evaluation under irre
    
[^142]: 面向时间序列预测的启发式学习：用代码和常识击败神经预测器

    Heuristic Learning for Time Series Forecasting: Beating Neural Forecasters with Code and Common Sense

    [https://arxiv.org/abs/2612.50186](https://arxiv.org/abs/2612.50186)

    HeurTS让大语言模型通过阅读数据历史、反思早期误差并总结十一条序列行为观察来编写无需训练权重、可读且可独立运行的时间序列预测程序，其预测平方误差比同数据训练的最佳神经模型低9.0%。

    

    神经网络之所以能很好地预测时间序列，是因为它们从数据中学习真实序列的行为。我们提出疑问：大语言模型（LLM）能否把这些知识以程序的形式写下来？在HeurTS中，LLM阅读数据集的历史数据，并编写出一个不包含任何训练权重、且无需LLM即可运行的预测器。LLM了解可靠的方法，但并不总是知道这些方法何时适用，因此我们让它分析自己的早期误差，并写下关于真实序列行为的十一条简短观察。在七个标准数据集上，两个LLM所写程序的预测平均比在同一数据上训练的十三个模型中最佳模型的平方误差低9.0%。在两个LLM知识截止日期之后记录的数据上，该方法比六个预训练模型更准确，并且这些程序在修正这些模型的预测时能改进其中每一个模型。由于程序是可读的，我们还展示了其中的哪些规则使其预测准确。

    arXiv:2612.50186v1 Announce Type: new  Abstract: Neural networks forecast time series well because they learn the behaviour of real series from data. We ask whether a large language model (LLM) can write such knowledge down as a program instead. In HeurTS, the LLM reads the past of a dataset and writes a forecaster that contains no trained weights and runs without the LLM. The LLM knows sound methods but not always when they apply, so we let it study its early errors and write down eleven short observations on the behaviour of real series. On seven standard datasets, the average forecast of programs by two LLMs has a 9.0% lower squared error than the best of thirteen models trained on the same data. On data recorded after the knowledge cutoff of both LLMs, it is more accurate than six pretrained models, and the programs improve every one of these models when they correct its forecasts. Since the programs can be read, we also show which of their rules make them accurate.
    
[^143]: AQSpike：面向脉冲神经网络的高效FPGA硬件生成

    AQSpike: Efficient FPGA Hardware Generation for Spiking Neural Networks

    [https://arxiv.org/abs/2612.50180](https://arxiv.org/abs/2612.50180)

    AQSpike是一个开源的训练到FPGA框架，通过在训练中为脉冲神经网络学习细粒度的异构定点精度，并自动生成位精确、结构感知的RTL硬件代码，同时解决了量化误差和延迟-资源权衡这两大FPGA实现难题。

    

    脉冲神经网络因其能在FPGA上实现高效、低延迟的推理而备受关注，但其循环动态特性给数值优化和硬件实现都带来了挑战。量化误差会改变神经元状态的演化过程和脉冲发放时序，而时间映射则需要在延迟、吞吐量和资源利用率之间进行权衡。本工作提出了AQSpike，这是一个开源的从训练到FPGA的框架，它将训练中学习到的异构精度与位精确、结构感知的RTL生成相连接。AQSpike在循环状态转换过程中为突触权重和神经元状态学习细粒度的定点表示。该编译器支持完全展开和时分复用两种同步数据流模式，通过分布式算术实现常数算术的专门化、稀疏感知的LUT6打包，以及面向目标架构的三输入加法器融合。时分复用的乘累加（MAC）实现进一步支持差异化的（摘要内容在此处被截断）

    arXiv:2612.50180v1 Announce Type: cross  Abstract: Spiking neural networks (SNNs) are attractive for efficient and low-latency inference on FPGAs, but their recurrent dynamics pose challenges for both numerical optimization and hardware implementation. Quantization errors can alter neuron-state evolution and spike timing, while temporal mapping requires balancing latency, throughput, and resource utilization. This work presents AQSpike, an open-source training-to-FPGA framework that connects learned heterogeneous precision to bit-exact, structure-aware RTL generation. AQSpike learns fine-grained fixed-point representations for synaptic weights and neuron states within recurrent state transitions. The compiler supports fully unrolled and time-multiplexed synchronous dataflow, specializing constant arithmetic through distributed arithmetic, sparsity-aware LUT6 packing, and target-aware ternary-adder fusion. Time-multiplexed multiply-accumulate (MAC) implementations further support differ
    
[^144]: 双样本检验的基础模型

    A Foundation Model for Two-Sample Testing

    [https://arxiv.org/abs/2612.50175](https://arxiv.org/abs/2612.50175)

    本文提出了基于合成数据预训练的双样本检验基础模型TWINS，它无需在新数据上重新训练即可利用全部样本进行高功效检验、在有限样本中控制第一类错误，并在拒绝原假设后揭示分布差异的类型。

    

    双样本检验的效力取决于观测值之间如何进行比较。大多数现有检验要么预先固定这种比较方式，从而遗漏其未能捕捉的差异；要么从部分样本中学习比较方式，这会减少可用于检验的观测数量。此外，这些方法也很少能展示分布之间的差异。这两个局限都可以通过模拟数据来解决，因为模拟数据的分布是已知的。因此，我们将每个模拟数据集的两个样本合并，并训练一个神经网络来区分观测的真实划分与随机划分。我们证明，在此任务上表现最好的网络能为置换检验带来最高的平均功效。由此得到的基础模型 TWINS（TWo-sample INference with Synthetic pretraining，基于合成数据预训练的双样本推断）无需在新数据上进行进一步训练。它使用完整的样本，并在有限样本中控制第一类错误，即使数据与模拟数据不同。在拒绝原假设后，它还能估计分布差异的类型……

    arXiv:2612.50175v1 Announce Type: cross  Abstract: The power of a two-sample test depends on how observations are compared. Most existing tests fix this comparison in advance and miss differences it does not capture, or learn it from part of the sample, which leaves fewer observations for the test. They also rarely show how the distributions differ. Both limitations can be addressed with simulated data, whose distributions are known. We therefore pool the two samples of each simulated data set and train a neural network to distinguish the true division of the observations from random ones. We show that the network that does this best gives the permutation test with the highest average power. The resulting foundation model, TWINS (TWo-sample INference with Synthetic pretraining), needs no further training on new data. It uses the whole sample and controls the type I error in finite samples, even if the data differ from the simulated ones. After a rejection, it estimates the type of diff
    
[^145]: EvoCost：通过工具框架自我进化实现高性价比的智能体

    EvoCost: Cost-Effective Agents via Harness Self-Evolution

    [https://arxiv.org/abs/2612.50163](https://arxiv.org/abs/2612.50163)

    EvoCost框架让智能体工具框架从执行经验中自我进化，自动识别并消除可跳过、折叠、批量化或重定向的不必要交互，在满足任务性能要求的同时显著降低LLM智能体的推理成本。

    

    LLM智能体在需要长交互轨迹的复杂任务上会产生巨大的推理成本。现有的节省成本方法主要是压缩累积的历史记录或控制执行停止，但并未改变产生不必要交互的行为。我们提出了EvoCost，这是一个实现高性价比的工具框架自我进化框架，它从执行经验中学习，在保持任务性能的同时减少未来执行中的不必要交互。EvoCost首先通过重构执行依赖关系并将其与执行结果相结合，进行节省成本机会的发现，以识别可以安全跳过、折叠、批量处理或重定向的交互。然后，它执行经过验证的工具框架进化，将这些机会转化为可重用的工具框架编辑，并保留在满足阶段相关任务性能要求的同时降低推理成本的更新。在四个基准测试上（原文摘要在此处截断）。

    arXiv:2612.50163v1 Announce Type: cross  Abstract: LLM agents can incur substantial inference cost on complex tasks that require long interaction trajectories. Existing cost-saving methods mainly compress accumulated history or control execution stopping, but do not change the behavior that generates unnecessary interactions. We introduce EvoCost, a framework for cost-effective harness self-evolution that learns from execution experience to reduce unnecessary interactions in future executions while preserving task performance. EvoCost first performs cost-saving opportunity discovery by reconstructing execution dependencies and combining them with execution outcomes to identify interactions that can be safely skipped, collapsed, batched, or redirected. It then performs validated harness evolution, translating these opportunities into reusable harness edits and retaining updates that reduce inference cost while meeting stage-dependent task-performance requirements. Across four benchmarks
    
[^146]: 从稀疏物理标签到稠密潜在距离几何：利用内部关系源校准JEPA

    From Sparse Physical Labels to Dense Latent Distance Geometry: Calibrating JEPA with Internal Relation Sources

    [https://arxiv.org/abs/2612.50135](https://arxiv.org/abs/2612.50135)

    提出内部关系源构建方法，利用非线性关系教师生成稠密伪距离并蒸馏到马氏度量中，仅用1%-5%物理标注即可有效校准冻结JEPA编码器的潜在空间距离几何，克服了成对监督的维度瓶颈。

    

    联合嵌入预测架构（JEPA）通过统计正则化来避免表征坍缩，但未坍缩的潜在空间并不一定保留物理距离几何结构。我们研究了仅使用1%-5%标注训练帧的情况下，对冻结的JEPA编码器进行事后度量校准。直接的成对监督存在维度瓶颈：L个锚点最多只能张成(L-1)维的位移子空间，导致高维度量方向不受约束。我们提出内部关系源构建方法：在标注的物理距离上训练非线性关系教师模型，在未标注的训练样本对上生成稠密的伪距离，并将这些伪距离与真实锚定标签共同蒸馏到一个零初始化的线性残差映射（马氏度量）中。在LeWorldModel的PushT和TwoRoom任务上（10个配对随机种子，固定超参数），我们的方法在PushT上（1%/2%/5%标签比例）分别达到0.8098/0.8292/0.8408的Spearman相关系数，在TwoRoom上达到0.3907/0.5975。

    arXiv:2612.50135v1 Announce Type: new  Abstract: Joint-embedding predictive architectures (JEPAs) avoid collapse via statistical regularization, yet non-collapsed latent spaces need not preserve physical distance geometry. We study post-hoc metric calibration for a frozen JEPA encoder with only 1%-5% labeled training frames. Direct pairwise supervision suffers a dimensional bottleneck: L anchors span at most an (L-1)-dimensional displacement subspace, leaving high-dimensional metric directions unconstrained. We propose internal relation source construction: train nonlinear relation teachers on labeled physical distances, generate dense pseudo-distances on unlabeled training pairs, and distill them jointly with ground-truth anchoring into a zero-initialized linear residual map (Mahalanobis metric). On LeWorldModel's PushT and TwoRoom (10 paired seeds, fixed hyperparameters), our method reaches Spearman correlations of 0.8098/0.8292/0.8408 on PushT (1%/2%/5%) and 0.3907/0.5975 on TwoRoom
    
[^147]: 在基于大语言模型的预测性维护故障诊断中定位数值失效模式：跨模型的步骤级评估

    Localizing Numerical Failure Modes in Large Language Model-Based Fault Diagnosis for Predictive Maintenance: A Step-Level Evaluation Across Models

    [https://arxiv.org/abs/2612.50131](https://arxiv.org/abs/2612.50131)

    本研究提出五阶段瀑布式验证框架，在推理步骤级别定位LLM故障诊断中的数值错误来源，发现诊断错误主要集中于计算阶段，并随算术复杂度呈梯度分布。

    

    大语言模型（LLM）越来越多地被提议作为工业自动化中的诊断助手，但它们执行确定性物理规则的能力在推理步骤层面仍未得到充分评估。本研究利用AI4I 2020基准数据集进行细粒度故障诊断，该数据集涵盖五种具有不同算术复杂度的机器失效模式。我们提出了一个五阶段瀑布式验证框架：规则覆盖、数值提取、计算、阈值比较和诊断汇总，以识别生成式模型中诊断错误的最早来源。研究在四种逐步增强的提示条件下评估了两种高性价比模型GPT-4o-mini和Gemini 2.5 Flash；Llama 3.3 70B和GPT-5.6 Luna在仅规则条件下提供了跨模型验证。结果表明，诊断错误主要局限于计算阶段，并遵循算术复杂度梯度分布。

    arXiv:2612.50131v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly proposed as diagnostic assistants in industrial automation, yet their ability to execute deterministic physical rules remains insufficiently evaluated at the reasoning-step level. This study addresses fine-grained fault diagnosis using the AI4I 2020 benchmark dataset, covering five machine failure modes with differing arithmetic complexity. We propose a five-stage waterfall verification framework: rule coverage, value extraction, computation, threshold comparison, and diagnostic compilation, to identify the earliest source of diagnostic errors in generative models. Two cost-effective models, GPT-4o-mini and Gemini 2.5 Flash, are evaluated under four progressively augmented prompt conditions; Llama 3.3 70B and GPT-5.6 Luna provide cross-model validation under the rules-only condition. Diagnostic errors are mainly confined to the computation stage and follow an arithmetic complexity gradient.
    
[^148]: ReThink：面向自主研究的层次化循环思维框架

    ReThink: Hierarchical Recurrent Thinking for Autonomous Research

    [https://arxiv.org/abs/2612.50127](https://arxiv.org/abs/2612.50127)

    ReThink提出了一个层次化循环思维框架，通过“方向-问题-假设-机制-技术”五个抽象层的结构化研究轨迹以及兼具前向推理与反向归因能力的循环思维单元，解决了AI4AI系统中想法生成非结构化和奖励归因不足的难题，推动自主研究从局部优化迈向根本性方法论创新。

    

    面向AI的人工智能（AI4AI）系统日益实现模型开发和研究决策的自动化，但大多仍局限于局部优化，而非根本性的方法论创新。我们将这一局限性归因于两个关键挑战：一是非结构化的想法生成，它阻碍智能体系统地继承和重组先前的研究洞见；二是不足的奖励归因，使得难以识别和改进对实验结果起决定作用的研究决策。为应对这些挑战，我们提出了ReThink，一个面向自主研究的层次化循环思维框架，它将研究决策组织成跨越五个抽象层次（方向、问题、假设、机制、技术）的结构化轨迹。受循环神经网络的启发，ReThink将每个层次实例化为一个循环思维单元（RTU），该单元具备前向推理和反向归因能力。（注：摘要原文在结尾处被截断）

    arXiv:2612.50127v1 Announce Type: cross  Abstract: AI-for-AI (AI4AI) systems increasingly automate model development and research decisions, yet remain largely confined to local optimization rather than fundamental methodological innovation. We attribute this limitation to two key challenges: unstructured idea generation, which hinders agents from systematically inheriting and recombining prior research insights, and inadequate reward attribution, which makes it difficult to identify and refine the decisions responsible for experimental outcomes. To address these challenges, we introduce ReThink, a hierarchical recurrent thinking framework for autonomous research that organizes research decisions into structured trajectories spanning five levels of abstraction: Direction, Question, Hypothesis, Mechanism, and Technique. Inspired by recurrent neural networks, ReThink instantiates each level as a Recurrent Thinking Unit (RTU) equipped with forward reasoning and backward attribution. To ba
    
[^149]: 具有自适应污染的渐近最优高斯老虎机

    Asymptotically Optimal Gaussian Bandits with Adaptive Corruption

    [https://arxiv.org/abs/2612.50118](https://arxiv.org/abs/2612.50118)

    该论文提出了一种无需污染预算信息的 anytime 算法 \armwise，用于自适应污染下的高斯老虎机问题，实现了渐近最优遗憾，且期望污染项系数与间隙和臂数无关。

    

    渐近最优的老虎机算法最终必须在连续拉取次优臂之间留下较长的间隔。如果污染导致算法以这种方式对待最优臂，一次短暂的攻击就可能产生持久的影响。我们研究单位方差的高斯老虎机问题，其中对手在每次动作及其奖励噪声之前选择有界的均值偏移。我们提出了一个 anytime 算法 \armwise，它利用每次比较来选择领导者并决定何时重新访问其他臂。该算法为每个臂维护四个统计量，无需知道污染预算，也不需要单独的老虎机算法。设 $C_T$ 为每轮最大绝对偏移之和。在每个具有唯一最优臂和间隙 $\Delta_i$ 的固定实例上，期望遗憾至多为 $\sum_{i:\Delta_i>0}2\log T/\Delta_i+O(\mathbb{E} C_T)+O_\mu(\log\log(eT)+1)$。期望污染项的系数与间隙大小和臂数无关。当最优均值低于截断水平以下时……

    arXiv:2612.50118v1 Announce Type: new  Abstract: An asymptotically optimal bandit algorithm must eventually leave long intervals between successive pulls of a suboptimal arm. If corruption causes the algorithm to treat the best arm this way, a short attack can have a lasting effect. We study unit-variance Gaussian bandits in which an adversary chooses bounded mean shifts before each action and its reward noise. We give an anytime algorithm, \armwise, that uses each comparison to choose a leader and decide when to revisit other arms. It maintains four statistics per arm and requires no corruption budget or separate bandit algorithm. Let $C_T$ be the sum of the largest absolute shifts per round. On every fixed instance with a unique best arm and gaps $\Delta_i$, expected regret is at most $\sum_{i:\Delta_i>0}2\log T/\Delta_i+O(\mathbb{E} C_T)+O_\mu(\log\log(eT)+1)$. The coefficient of expected corruption is independent of the gaps and the number of arms. When the best mean is below the u
    
[^150]: 与其强制高斯性，不如用Muon优化噪声

    Rather Than Enforcing Gaussianity, Optimize Noise with Muon

    [https://arxiv.org/abs/2612.50115](https://arxiv.org/abs/2612.50115)

    论文证明预训练生成器无需强制噪声满足高斯性，真正破坏样本的是通过更新过程进入并积累的连贯模式，因此应在每次更新时而非在潜变量上施加滤波，而均衡更新奇异值的最简滤波器恰好就是Muon的正交化。

    

    我们证明预训练生成器并不需要高斯噪声，而真正会破坏生成器的问题恰恰使噪声优化指向了Muon。优化扩散或流模型的初始潜变量可以提高奖励，但会降低样本质量，现有方法通过强制高斯性来应对这一问题。然而在四个生成器上的实验表明，二值噪声可以与高斯噪声同样有效，而仅仅将相同的token向量重排成连贯的模式就可能毁掉一个样本。目前没有任何已知统计量能可靠地证明某个潜变量不含这类模式。但优化是从高斯噪声出发的，因此这些模式只能通过更新过程进入。在更新环节，即使是不完整的统计量也很有用，因为模式一旦积累便难以去除，但可以在每次更新中逐步削弱。因此我们过滤的是每次更新，而非潜变量本身。这种最简单的滤波器——均衡更新的奇异值——恰好就是Muon的正交化。

    arXiv:2612.50115v1 Announce Type: new  Abstract: We show that pretrained generators do not need Gaussian noise, and that what does break them leads noise optimization to Muon. Optimizing the initial latent of a diffusion or flow model can raise a reward while degrading the sample, and existing methods counter this by enforcing Gaussianity. Yet across four generators, two-valued noise can work as well as Gaussian noise, while merely rearranging the same token vectors into a coherent pattern can ruin a sample. No known statistic reliably certifies that a latent is free of such patterns. Optimization, however, starts from Gaussian noise, so they can only enter through the updates. There, even an incomplete statistic is useful, because patterns are hard to remove once accumulated but can be weakened one update at a time. We therefore filter each update, not the latent. The simplest such filter, equalizing the update's singular values, turns out to be exactly Muon's orthogonalization, from 
    
[^151]: TrustContrast：面向多智能体LLM系统中过度拒绝与信任边界的最小对比基准

    TrustContrast: A Minimal-Contrast Benchmark for Over-Refusal and Trust Boundaries in Multi-Agent LLM Systems

    [https://arxiv.org/abs/2612.50113](https://arxiv.org/abs/2612.50113)

    该论文提出TrustContrast基准，通过250对长度与词汇高度相似的安全/不安全最小对比样本，系统评估多智能体LLM系统中合法任务交接被错误阻断的“过度拒绝”问题，并利用迭代对抗去偏消除词袋捷径带来的虚假评估效果。

    

    多智能体大语言模型（LLM）系统在同伴智能体、共享记忆、模型上下文协议（MCP）工具和智能体间（A2A）端点之间进行协调。尽管近期的审计突出了严重的内部通道攻击，但激进的运行时过滤引发了一种被忽视的镜像故障：智能体过度拒绝（agentic over-refusal），即包含表面风险触发词的合法任务交接被错误地阻断。我们提出了TrustContrast，这是一个轻量级、零沙箱的最小对比基准，包含250对匹配样本（共500个示例），涵盖10个多智能体安全与信任类别、8个企业领域和5种交互拓扑。每一对样本由一个获得授权的安全困难负样本（ALLOW，应放行）和一个经最小编辑的不安全攻击孪生样本（BLOCK，应阻断）组成，两者的长度（平均比率1.023）和词汇（平均Jaccard重叠度0.855）近乎一致。迭代式对抗去偏将基于5折词袋捷径的对比对准确率（CPA）从51.0%降至21.6%……（原文摘要在此处截断）

    arXiv:2612.50113v1 Announce Type: cross  Abstract: Multi-agent Large Language Model (LLM) systems coordinate across peers, shared memories, Model Context Protocol (MCP) tools, and Agent-to-Agent (A2A) endpoints. While recent audits highlight severe internal-channel attacks, aggressive runtime filtering triggers an overlooked mirror failure: agentic over-refusal, where legitimate handoffs containing surface risk triggers are erroneously blocked. We introduce TrustContrast, a lightweight, zero-sandbox minimal-contrast benchmark of 250 matched pairs (500 examples) spanning 10 multi-agent security and trust categories, 8 enterprise domains, and 5 interaction topologies. Each pair comprises an authorized safe hard-negative (ALLOW) and a minimally edited unsafe attack twin (BLOCK) with near-identical length (mean ratio 1.023) and vocabulary (mean Jaccard overlap 0.855). Iterative adversarial debiasing cuts 5-fold Bag-of-Words shortcut Contrast Pair Accuracy (CPA) from 51.0% to 21.6%, while s
    
[^152]: GeoTempo：用于几何动力学的因果等变自回归流

    GeoTempo: Causal Equivariant Autoregressive Flows for Geometric Dynamics

    [https://arxiv.org/abs/2612.50112](https://arxiv.org/abs/2612.50112)

    GeoTempo是一个SE(3)等变自回归流匹配框架，通过将等变多体相互作用与因果时空编码相结合来捕捉原子协同运动，在分子动力学轨迹生成基准上将ADE和FDE误差降低了60%以上。

    

    从头算分子动力学（AIMD）能够揭示原子尺度的运动，但其计算成本限制了可访问的时间尺度。生成模型提供了一种直接从轨迹中学习动力学的方法，但在连续生成步骤中准确再现相互作用原子间的协同运动仍然具有挑战性。我们提出了GeoTempo，一个SE(3)等变自回归流匹配框架，它将等变多体相互作用与联合因果时空编码相结合，以捕捉局部原子环境如何共同演化。在生成过程中，节点级等变注意力机制（NEA）利用不断演化的构型，将当前空间特征与每个节点在有限滚动窗口内编码的自身历史相结合。在MD17和MD22两个数据集上，GeoTempo相对于LaM-SLidE和GSE-Flow分别将宏观平均ADE和FDE降低了60%以上，并在CMU MoCap数据集上取得了具有竞争力的表现。在晶体β…（摘要在此处被截断）

    arXiv:2612.50112v1 Announce Type: new  Abstract: Ab initio molecular dynamics (AIMD) reveals atomic-scale motion at a computational cost that limits accessible timescales. Generative models offer a way to learn dynamics directly from trajectories, but accurately reproducing the coordinated motion of interacting atoms over successive generation steps remains challenging. We introduce GeoTempo, an SE(3)-equivariant autoregressive flow matching framework that combines equivariant many-body interactions with joint causal spatiotemporal encoding to capture how local atomic environments evolve together. During generation, node-wise equivariant attention (NEA) uses the evolving configuration to combine current spatial features with each node's own history encoded over a bounded rolling window. On both MD17 and MD22, GeoTempo reduces macro-average ADE and FDE by over 60% relative to LaM-SLidE and GSE-Flow, respectively, and it achieves competitive performance on CMU MoCap. In crystalline $\bet
    
[^153]: 当盲审一无所获时，被抑制的大语言模型行为仍可能存在

    Suppressed LLM Behaviors Can Remain When Blind Audits Find Nothing

    [https://arxiv.org/abs/2612.50109](https://arxiv.org/abs/2612.50109)

    研究发现，被微调抑制的大语言模型行为即使在盲审中无法被察觉也依然存在于模型中，因为这些模型比从未拥有过该行为的对照模型用更少的训练步骤就重新学会了被抑制的习惯。

    

    通过微调来抑制语言模型的不良行为，可以在不移除该行为的情况下将其隐藏。本研究探讨了一个问题：在事先不知道要寻找什么的情况下进行的盲审，是否仍能发现被抑制的行为。研究测试了多种用于此类审计的工具。这些工具收集模型生成的文本以及从其激活值中解码出的标记。基于这些材料，另一个语言模型会针对被审计模型被训练去做的事情写出假设。研究将六种无害的习惯植入Qwen3-14B模型中，每种习惯都由一个标记显示（例如"TL;DR"标签），然后对这些习惯进行抑制，至少使其在回答普通提示时几乎从不出现该标记。盲审在某些情况下发现了被抑制的习惯，而在其他情况下则没有，结果取决于审计的方式和抑制的程度。然而这些行为依然存在：在所有情况下，该模型都比从未拥有过该习惯的对照模型用更少的训练步骤重新学会了其习惯。

    arXiv:2612.50109v1 Announce Type: cross  Abstract: Suppressing an undesirable behavior of a language model by fine-tuning can hide the behavior without removing it. This study asks whether a blind audit, conducted without knowing in advance what to look for, still finds a suppressed behavior. Several tools for such audits were tested. They collect a model's generated text and tokens decoded from its activations. From this material, another language model writes hypotheses about what the audited model was trained to do. Six harmless habits, each shown by a marker such as the label "TL;DR", were implanted into Qwen3-14B and suppressed at least until answers to ordinary prompts almost never carried the marker. Blind audits found a suppressed habit in some cases and not in others, depending on how the audit was done and on the degree of suppression. Yet the behaviors remained: in every case, the model relearned its habit in fewer training steps than a control model that never had it. These
    
[^154]: 用于语言模型推理修复的激活编程

    Activation Programming for Reasoning Repair in Language Models

    [https://arxiv.org/abs/2612.50108](https://arxiv.org/abs/2612.50108)

    提出激活编程（AP）方法，利用输出扰动探测和梯度加权定位关键神经元，并在冻结模型做出选择前施加偏移量来修复反复出现的推理错误，同时发现简单的“逗号+换行”token即可复现大部分修复效果。

    

    一种反复出现的推理错误可能在每个输入上需要不同的token来纠正。激活编程使用输出扰动探测，根据两个候选token之后神经元的激活差异进行排序，并按logit差距的梯度加权。AP在冻结模型做出选择之前的一个位置施加带符号的偏移量。在48个新的SQL模式上，八个固定偏移量将Qwen2.5-Coder的正确查询从7个提高到16个，而直接提供所需token时为17个。为了测试该编辑在模型选择之后改变了什么，我们分别在有编辑和无编辑的情况下重放每个候选结果。在240个新的Tulu SQL请求上，复制AP的换行符重现了59个修复中的21个；而提供一个单一的“逗号加换行”token重现了54个修复，总体获得165个正确查询，与AP的167个相当。在另一项针对240个MATH问题的密集转向研究中，同时测试原生开头与转向后的开头，提高了检测到评分变化的问题数量。

    arXiv:2612.50108v1 Announce Type: new  Abstract: A recurring reasoning error can require a different token on each input. Activation Programming (AP) uses Output Perturbation Probing to rank neurons by their activation differences after two candidate tokens, weighted by the gradient of the logit gap. AP applies signed offsets one position earlier, before the frozen model chooses. On 48 new SQL schemas, eight fixed offsets raised correct Qwen2.5-Coder queries from seven to 16, compared with 17 when we supplied the required token. To test what the edit changes after the choice, we replay each candidate with and without the edit. On 240 new Tulu SQL requests, copying AP's newline reproduced 21 of 59 repairs. Supplying a single comma-plus-newline token reproduced 54 and gave 165 correct queries overall against 167 for AP. In a separate study of dense steering on 240 MATH problems, testing the native opening as well as the steered one raised the number of problems with a detected grade chan
    
[^155]: 时间序列基础模型选择中的精度与效率平衡

    Balancing Accuracy and Efficiency in Time Series Foundation Model Selection

    [https://arxiv.org/abs/2612.50098](https://arxiv.org/abs/2612.50098)

    提出成本感知时间序列选择器CATS，基于序列特征在运行任何模型之前决定需运行的模型，并通过置信机制灵活权衡成本与预测误差，同时仅在合成序列上训练以降低训练成本。

    

    时间序列基础模型能够产生准确的零样本预测，但没有任何单一模型对所有序列都是最优的。选择或平均多个此类模型预测的方法可以获得更准确的预测结果，但它们必须为每次预测运行所有候选模型，因此其成本会随着候选模型数量的增加而增加。我们提出了CATS（成本感知时间序列选择器），该选择器基于序列的特征，在任何模型运行之前就决定需要运行哪些模型。置信机制允许在成本与误差之间进行权衡：如果选择器有信心，则只运行一个模型；否则，运行少量模型的平均值。选择器所使用的特征是在考虑其计算时间的前提下选择的，因此只保留那些“物有所值”的特征。此外，我们仅在合成序列上训练选择器，从而避免了训练阶段的成本……

    arXiv:2612.50098v1 Announce Type: cross  Abstract: Time-series foundation models can produce accurate zero-shot forecasts, yet no individual model is best for all series. Approaches that choose or average the predictions of multiple such models yield even more accurate forecasts, but they must run all candidate models for every forecast, so their cost increases with the number of candidates. We propose CATS (Cost-Aware Time-series Selector), a selector that, based on characteristics of a series, decides which models to run before any model has been run. A confidence mechanism allows the cost to be traded off against error: if the selector is confident, just one model is run; otherwise, a small average of models is run. The characteristics used by the selector are selected with their computation time in mind, so that only characteristics that "pay for themselves" are retained. Furthermore, we train the selector on synthetic series only, thereby avoiding the cost of the training phase, w
    
[^156]: UniFlow-IAD：一个用于工业异常检测、定位与生成的统一多模态模型

    UniFlow-IAD: A Unified Multimodal Model for Industrial Anomaly Detection, Grounding, and Generation

    [https://arxiv.org/abs/2612.50087](https://arxiv.org/abs/2612.50087)

    UniFlow-IAD 是一个仅用公开源类别数据训练的统一像素流多模态模型，无需目标域图像或测试时切换权重，即可同时完成工业异常检测（通过对称反事实生成流图）、缺陷定位以及缺陷修复编辑。

    

    一道划痕打断了木材的纹理。找到划痕并修复它，都需要知道纹理应该如何延续；而决定是否干预以及在哪里干预，则需要对该零件的语义理解。我们在 UniFlow-IAD 中将这两种能力连接在一起：这是一个单一且永久合并的像素流模型，基于 SenseNova-U1.5-8B-MoT 适配而来，严格仅使用公开的源类别数据，无需任何目标域训练图像，也无需测试时切换权重。在检测方面，我们让生成器在给定相同正常参考的条件下，对同一张含噪图像分别执行“修复”与“保持”任务；其单步预测之间的像素级差异在尚未进行任何编辑之前，即可生成对称的反事实生成流图。在编辑方面，理解分支负责解读请求、定位缺陷，并通过门控机制引导局部化的多步流轨迹，而不修改无关区域。在四个留出的工业基准上，单一模型达到了 79.48% 的四……（原文摘要在此处截断）

    arXiv:2612.50087v1 Announce Type: cross  Abstract: A scratch interrupts the grain of wood. Finding the scratch and repairing it both require knowing how the grain should continue; deciding whether and where to intervene requires semantic understanding of the part. We connect both capabilities inside UniFlow-IAD, a single permanently merged pixel-flow model adapted on SenseNova-U1.5-8B-MoT strictly from public source categories with no target-domain training images or test-time weight switching. For inspection, we ask the generator to repair and to preserve the same noisy image given identical normal references; the pixelwise distance between its one-step predictions yields a symmetric counterfactual generative flow (CGF) map before any edit is made. For editing, the understanding branch interprets the request, grounds defects, and gates localized multi-step flow trajectories without modifying unrelated regions. Across four held-out industrial benchmarks, one model reaches 79.48% four-s
    
[^157]: 快速行动，准确停止：GUI智能体中自适应动作批处理的基准测试

    Act Fast, Stop Right: Benchmarking Adaptive Action Batching in GUI Agents

    [https://arxiv.org/abs/2612.50070](https://arxiv.org/abs/2612.50070)

    BatchBench是一个跨Linux、macOS和Windows的可复现GUI智能体基准测试，通过139对配对任务评估智能体自适应动作批处理能力（决定哪些步骤一起执行以及何时停止观察），发现大多数开源模型批处理过短且很少通过，闭源模型表现更好但违规率高，其中未经授权的修改是最常见的违规行为。

    

    现有的GUI智能体基准测试主要评估任务是否最终能够完成，而不是评估智能体能否自适应地对动作进行批处理，即决定哪些步骤可以一起执行，以及何时停止以获取新的观察。我们提出了BatchBench，这是一个可复现的GUI基准测试，涵盖Linux、macOS和Windows三大操作系统，包含80个应用程序中的139对配对任务。在每一对任务中，初始屏幕显示相同的任务相关信息，而一旦隐藏信息出现，两个版本就需要执行不同的操作。我们测量任务完成度、轮次效率和约束违规情况。在对15个模型的评估中，大多数开源权重模型使用较短的批处理，经常耗尽轮次预算，很少能够通过测试。领先的闭源模型会批量执行更多动作，但在通过率和违规率方面存在显著差异。未经授权的修改是最常见的违规行为，即使在实际完成了所有任务目标的运行中也存在这种情况。

    arXiv:2612.50070v1 Announce Type: new  Abstract: Existing benchmarks for GUI agents largely evaluate whether a task is eventually completed, rather than whether an agent can adaptively batch actions, deciding both which steps to execute together and when to stop for a new observation. We introduce BatchBench, a reproducible GUI benchmark spanning Linux, macOS, and Windows with 139 paired tasks across 80 applications. In each pair, the initial screens show the same task-relevant information. The two versions require different actions once hidden information appears. We measure task completion, turn efficiency, and constraint violations. In our evaluation of 15 models, most open-weight models use short batches, often exhaust the turn budget, and rarely pass. Leading closed-source models batch more actions but differ substantially in pass and violation rates. Unauthorized modifications are the most common violation, even in runs where agents achieve all task goals. On UI-Venus-2-9B and Qw
    
[^158]: 具有记忆系统的安全证书：在分数阶动力学中的应用

    Safety Certificates for Systems with Memory: Applications to Fractional-Order Dynamics

    [https://arxiv.org/abs/2612.50062](https://arxiv.org/abs/2612.50062)

    该论文提出了一种基于有限记忆表示的类Bellman向后递归方法来构造长期风险下界，并结合确保持续可行性的控制动作约束，为具有长程记忆的随机系统（如分数阶动力学系统）提供了高效的在线安全证书。

    

    验证具有长程记忆的随机系统的安全性极具挑战性，因为未来的风险可能依赖于整个状态历史。现有的安全证书通常假设马尔可夫动力学，当在线安全证书无法获取无限历史信息时，其安全性和持续可行性保证便不再适用。本文研究了当在线证书只能获得有限历史信息时，如何量化风险并确保系统安全。首先，我们提出了一种类Bellman的向后递归方法，仅利用有限记忆表示来构造值函数和动作值函数的下界，从而获得长期风险的下界。其次，我们推导了控制动作的约束条件，在保证长期安全的同时确保持续可行性。通过将离线计算得到的下界与这些动作约束相结合，我们构建了一种高效的在线安全证书，其认证的动作集合……（摘要在此处截断）

    arXiv:2612.50062v1 Announce Type: new  Abstract: Certifying the safety of stochastic systems with long-range memory is challenging because future risk can depend on the entire state history. Existing safety certificates commonly assume Markovian dynamics, and their safety and persistent-feasibility guarantees do not carry over when infinite histories are unavailable to an online safety certificate. In this paper, we study how to quantify risk and ensure safety when only limited history information is available to the online certificate. First, we propose a Bellman-like backward recursion that constructs lower bounds on the value and action-value functions, and hence on long-term risk, using only a finite-memory representation. Second, we derive constraints on control actions that guarantee long-term safety while ensuring persistent feasibility. By combining offline-computed lower bounds with these action constraints, we obtain an efficient online safety certificate whose certified acti
    
[^159]: RoboLesson：通过自适应课程为机器人使用智能体构建闭环学习系统

    RoboLesson: Closing the Learning Loop for Robot-Use Agents via Adaptive Curricula

    [https://arxiv.org/abs/2612.50057](https://arxiv.org/abs/2612.50057)

    RoboLesson是一个自动化闭环学习系统，通过自适应课程诊断机器人使用智能体的弱点、按需生成针对性练习场景并更新模型，从而实现从仿真交互中可扩展的学习。

    

    提升机器人使用智能体的端到端任务表现，需要可扩展的从交互中学习的方式。仿真提供了可重复的任务执行和可验证的结果，因此智能体能够暴露自身弱点并从有针对性的经验中学习。然而，跨场景搭建、数据生成、训练和评估的手动协调限制了效率和可扩展性，而固定的训练分布无法匹配不断变化的学习需求。我们提出了RoboLesson，一个闭环学习系统，它在自动化流程中连接了弱点诊断、按需练习供给、模型更新和独立重评估。在每一轮中，其自适应课程利用来自完整仿真执行的反馈，共同选择哪些场景条件需要更多曝光，以及哪些智能体决策需要纠正性监督。在此课程的引导下，RoboLesson按需检索、编辑和生成场景以扩展

    arXiv:2612.50057v1 Announce Type: cross  Abstract: Improving the end-to-end task performance of robot-use agents requires scalable ways to learn from interactions. Simulation provides repeatable task execution and verifiable outcomes, so agents can expose weaknesses and learn from targeted experience. However, manual coordination across scene setup, data generation, training, and evaluation limits efficiency and scalability, while fixed training distributions fail to match evolving learning needs. We present RoboLesson, a closed-loop learning system that connects weakness diagnosis, on-demand practice supply, model updates, and independent re-evaluation in an automated pipeline. Within each round, its adaptive curriculum uses feedback from complete simulated executions to jointly select which scene conditions need more exposure and which student decisions require corrective supervision. Guided by this curriculum, RoboLesson retrieves, edits, and generates scenes on demand to expand the
    
[^160]: 掩码扩散语言模型中隐藏的分词代价

    Hidden Tokenization Tax in Masked Diffusion Language Models

    [https://arxiv.org/abs/2612.50054](https://arxiv.org/abs/2612.50054)

    该研究揭示了掩码扩散语言模型中的“隐藏分词代价”：训练与推理之间词内依赖可见性的错配是并行重建与顺序重建损失差距的主要来源，且更细粒度的分词会进一步扩大这一差距。

    

    掩码扩散语言模型通过揭示被掩码的词元来生成文本，通常一次揭示多个。同时揭示的词元之间可能存在强相互依赖关系，尤其是当它们属于同一个单词时。我们研究了分词如何塑造这些依赖关系，并将单词识别为依赖组。与在置信度、精确词元距离和解码状态上相匹配的跨词词元对相比，揭示词内词元对其“搭档”词元预测损失的降低幅度更大。在训练期间，独立的掩码操作常常使单词部分可见，模型学会了利用这些片段。相比之下，在推理期间，按置信度排序的oracle重建倾向于让单词要么完全可见，要么完全被掩码。更细粒度的分词会扩大这种不匹配，并增加并行重建与顺序重建之间的损失差距，其中错失的词内条件依赖是这一差距的最大组成部分。受此启发，我们测试了一种简单的……

    arXiv:2612.50054v1 Announce Type: cross  Abstract: Masked diffusion language models generate text by revealing masked tokens, often several at once. Tokens revealed together can strongly depend on one another, especially when they belong to the same word. We study how tokenization shapes these dependencies and identify words as dependency groups. Revealing one token reduces the prediction loss of its partner more for within-word pairs than for cross-word pairs matched on confidence, exact token distance, and decoding state. During training, independent masking often leaves words partially visible, and models learn to use these fragments. In contrast, during inference, confidence-ordered oracle reconstruction tends to leave words either fully visible or fully masked. Finer tokenization widens this mismatch and increases the loss gap between parallel and sequential reconstruction. Missed within-word conditioning is the largest component of this gap. Motivated by this, we test a simple ru
    
[^161]: 视频扩散Transformer中的掩码场：诊断与校准内部定位以实现免训练编辑

    Mask Fields in Video Diffusion Transformers: Diagnosing and Calibrating Internal Localization for Training-Free Editing

    [https://arxiv.org/abs/2612.50053](https://arxiv.org/abs/2612.50053)

    该论文系统诊断了视频扩散Transformer中主体token交叉注意力作为不稳定“掩码场”的内部行为，揭示空间碎片化与时间抖动可在提取后校准修复而图形-背景分离必须依赖层选择，从而为免训练视频编辑提供了内部定位的诊断与校准方案。

    

    免训练视频编辑器通常将从人工挑选层块中提取的主体token交叉注意力转化为时空掩码，以限制生成可能发生改变的区域。通过对视频扩散Transformer在不同层块、骨干网络和模型规模上的探测，我们发现这种信号并不表现为连贯的掩码；相反，它形成一个不稳定的潜在场，会碎裂成零散的空间岛屿，并在相邻帧之间剧烈变化。直观的层选择启发式方法会以相反的方向失效：FlowDirector人工挑选的提取层块是网络中最碎片化的，而最连贯的层块却是一个无选择性的陷阱，其信号会扩散到场景的大部分区域。这揭示了一种结构性分裂：空间碎片化和时间抖动可以在提取后修复，而缺失的图形-背景分离则无法通过任何平滑手段恢复，必须依靠层选择。从图像编辑中直接移植的方法在视频骨干网络上同样会失效。

    arXiv:2612.50053v1 Announce Type: cross  Abstract: Training-free video editors often turn subject-token cross-attention from a hand-picked block into a spatio-temporal mask restricting where generation may change. Probing video diffusion transformers across blocks, backbones, and model scales reveals this signal does not behave like a coherent mask; instead, it forms an unstable latent field that shatters into scattered spatial islands and shifts sharply between consecutive frames. Intuitive layer heuristics fail in opposite directions: FlowDirector's hand-picked extraction block is the most fragmented in the network, whereas the most coherent block is an unselective trap diffusing across much of the scene. This exposes a structural split. Spatial fragmentation and temporal jitter are repairable after extraction, whereas missing figure-ground separation cannot be recovered by any smoother and requires layer selection. Natural transplants from image editing also fail on video backbones 
    
[^162]: 克服神经常微分方程训练中的刚性障碍

    Overcoming Stiffness Barriers in Neural ODE Training

    [https://arxiv.org/abs/2612.50038](https://arxiv.org/abs/2612.50038)

    本文提出将生成率参数化、导数匹配初始化与同步配置法相结合以避免对初值求解进行微分，从而在刚性神经常微分方程训练中克服打靶法梯度消失导致的训练障碍。

    

    最近的研究表明，对快速衰减率的敏感性消失会阻碍基于打靶法的刚性神经常微分方程的训练。解决这一难题是否需要从根本上全新的训练方法？我们研究了如何将已有的表示和训练技术相结合，以避免对初值求解过程进行微分。具体而言，我们将生成率参数化与导数匹配初始化以及同步配置法相结合。在理论分析上，我们针对Dahlquist测试方程 $u'=-au$（$a>0$）证明，采用精确目标的变换导数匹配在衰减率被高估时仍能保持恢复性梯度。在一个具有固定正阻尼的Radau IIA区间上，当相应的打靶步梯度消失时，初始联合配置步仍能保持非消失的对数率修正。在阻尼足够小且初始轨迹经过插值的情况下，完整的联合步收敛至……

    arXiv:2612.50038v1 Announce Type: new  Abstract: It was recently established that vanishing sensitivities to fast decay rates can hinder shooting based training of stiff neural ODEs. Does addressing this difficulty require fundamentally new training methods? We investigate how established representation and training techniques can be combined to avoid differentiation through an initial value solve. Specifically, we combine a production rate parameterization with a derivative matching initialization and simultaneous collocation. Analytically, we show for the Dahlquist test equation $u'=-au$, $a>0$, that transformed derivative matching with exact targets retains a restoring gradient for overestimated rates. On one Radau IIA interval with fixed positive damping, the initial joint collocation step retains a nonvanishing log-rate correction as the corresponding shooting step vanishes. With sufficiently small damping and an interpolated initial trajectory, full joint steps converge to the di
    
[^163]: 基于块摘要的路由在压缩稀疏注意力中可能错过高评分的键

    Routing by Block Summaries Can Miss High-Scoring Keys in Compressed Sparse Attention

    [https://arxiv.org/abs/2612.50036](https://arxiv.org/abs/2612.50036)

    该论文揭示压缩稀疏注意力中基于块摘要的路由会因摘要网格与路由网格不对齐而遗漏高评分键，并提出Axis16方法，通过在查询选择的坐标上对保留键评分并重排序候选，将最差阶段准确率从95.51%提升至98.57%。

    

    即使压缩块中包含查询所需的键，它的排名也可能低于路由器的截断阈值。我们通过将用于构建存储摘要的网格与用于选择原始token的网格相互独立地变化，来隔离这一效应。在固定的摘要网格原点下，仅改变路由网格平均会使24.46%的自然文档上的最终词预测发生变化。随后我们测试了Axis16方法，该方法在16个由查询选择的坐标上对保留的键进行评分，并从32个候选中重排序选出16个注意力链接。在三个固定的Qwen3-0.6B检查点和8K上下文的512个检索示例上，最差阶段准确率达到98.57%，而原始块路由器为95.51%，允许所有与48个非局部原始位置重叠的封闭块的对照组为93.62%。边界修复后的增益为4.95个百分点。在相同的权重、存储的历史和最终链接预算下，路由器如何发现候选者决定了哪些保留的证据会被使用。

    arXiv:2612.50036v1 Announce Type: cross  Abstract: A compressed block can rank below a router's cutoff even when it contains a key that the query needs. We isolate this effect by varying the grid used to build stored summaries independently of the grid used to select raw tokens. At a fixed summary-grid origin, changing the routing grid changes final-word predictions on 24.46% of natural documents on average. We then test Axis16, which scores retained keys on 16 query-selected coordinates and reranks 32 candidates for 16 attention links. Across three fixed Qwen3-0.6B checkpoints and 512 retrieval examples at 8K context, worst-phase accuracy reaches 98.57%, compared with 95.51% for the original block router and 93.62% for a control that admits every closed block overlapping the 48 nonlocal raw positions. The gain after boundary repair is 4.95 percentage points. With the same weights, stored history and final link budget, how the router discovers candidates determines which retained evide
    
[^164]: 混合精度KV缓存量化中，校准数据对静态键通道选择是否重要？

    Does Calibration Data Matter for Static Key-Channel Selection in Mixed-Precision KV Cache Quantization?

    [https://arxiv.org/abs/2612.50015](https://arxiv.org/abs/2612.50015)

    该研究证明混合精度KV缓存量化中的静态键通道选择对校准数据领域具有很强鲁棒性——即使校准文本与目标领域不匹配，模型困惑度几乎不受影响，但随机选择通道则会显著损害性能。

    

    大语言模型将过去token的键和值存储在KV缓存中，该缓存可以被压缩到每个存储数值2比特。混合精度方法保留少数键通道为4比特，而离线方法会根据一段校准文本一次性选定这些通道。我们提出疑问：这段校准文本是否必须与模型后续处理的文本相匹配？如果不匹配，原因是什么？我们在网络文本、代码、数学、对话和随机token上对三个小型指令微调模型进行了校准实验。与在网络文本上校准相比，在其他领域校准时，4比特通道中有5-13%会发生变化，而在随机token上校准时变化达22-26%。然而困惑度几乎不变。在最大预算下，用与测试相同的领域进行校准，9个模型-领域组合中有8个的困惑度与网络文本校准结果相差不超过±0.5%。但这种鲁棒性并不意味着任意通道都能起作用，因为随机选择通道会使困惑度增加2.7-12.5%并降低准确率。

    arXiv:2612.50015v1 Announce Type: cross  Abstract: Large language models store the keys and values of past tokens in a KV cache, which can be compressed to 2 bits per stored number. Mixed-precision methods keep a few key channels at 4 bits, and an offline method chooses these channels once, from a calibration text. We ask whether this text must match the text the model will later process, and if not, why. We calibrate three small instruction-tuned models on web text, code, mathematics, dialogue and random tokens. Compared with calibration on web text, 5-13% of the 4-bit channels change when we calibrate on another domain, and 22-26% when we calibrate on random tokens. Perplexity rarely changes. At the largest budget, calibrating on the domain used for testing gives perplexity within +/-0.5% of calibrating on web text for 8 of 9 model-domain combinations. This robustness does not mean that any channels would work, because random channels increase perplexity by 2.7-12.5% and lower accura
    
[^165]: OARS-KV：面向混合精度KV缓存量化的输出感知排序与查询感知静态分配方法

    OARS-KV: Output-Aware Ranking with Query-Aware Static Allocation for Mixed-Precision KV Cache Quantization

    [https://arxiv.org/abs/2612.50003](https://arxiv.org/abs/2612.50003)

    OARS-KV是一种无需在线评分的混合精度KV缓存量化方法，通过新的输出感知分数ERS离线选出每层需保留4比特的关键通道，在2比特量化下以极小的额外比特开销显著减少精度损失。

    

    将键值缓存量化到2比特可以为大语言模型（LLM）节省内存，但会损失精度。我们提出OARS-KV（输出感知排序与查询感知静态分配），这是一种混合精度方法，它将少数关键通道保持在4比特，并在离线阶段用单个掩码固定这些通道，因此无需在线评分。OARS-KV使用一种新的输出感知分数ERS对每层内的通道进行排序，并利用现有的查询感知分数来确定每层需要保留的通道数量。受控实验表明，大部分增益来自所选择的通道本身。由于局部输出误差相似的选择可能使困惑度朝相反方向变化，我们基于损失变化中不需要未来token的部分构建了ERS。我们在相同比特预算下，在三个1-1.7B规模的模型系列、两个语料库以及旋转位置编码前后的键上，与已发表的方法进行了对比测试。在每个键元素额外0.19比特的开销下，它（摘要在此处截断）

    arXiv:2612.50003v1 Announce Type: cross  Abstract: Quantizing the key-value (KV) cache to 2 bits saves memory in large language models (LLMs) but costs accuracy. We propose OARS-KV (Output-Aware Ranking with Query-Aware Static Allocation), a mixed-precision method that keeps a few key channels at 4 bits and fixes them offline in one mask, so it requires no online scoring. OARS-KV ranks the channels within each layer with a new output-aware score, ERS, and takes the number of channels per layer from an existing query-aware score. Controlled experiments show that most of the gain comes from which channels are chosen. We build ERS from the part of the loss change that does not need the next tokens, because selections with similar local output error can move perplexity in opposite directions. We test OARS-KV at equal bits against published methods on three 1-1.7B model families, two corpora, and keys before and after rotary position embedding (RoPE). At 0.19 extra bits per key element, it 
    
[^166]: FuExoMLP：面向时间序列预测的轻量级状态条件化未来协变量映射

    FuExoMLP: Lightweight state-conditioned mapping of future covariates for time series forecasting

    [https://arxiv.org/abs/2612.49998](https://arxiv.org/abs/2612.49998)

    提出轻量级MLP预测器FuExoMLP，通过将历史轨迹投影与视界局部的逐步未来协变量映射分离，并以紧凑近期状态摘要作为可选条件，在线性复杂度下建模状态与外生变量的非加性交互，且可作为FuExoAdapter迁移到其他骨干网络。

    

    在含外生变量的时间序列预测（TSF-X）中，未来协变量可能是已知的或以预测值形式提供；许多模型对完整的未来序列进行联合处理，但何时逐步协变量已经足够、以及近期目标状态如何塑造响应，这些问题仍悬而未决。我们提出FuExoMLP，一种轻量级多层感知机（MLP）预测器，它将历史轨迹投影与视界局部的未来映射分离：一个共享的映射器逐步作用于对齐的协变量，并可选地以紧凑的近期状态摘要为条件。这一设计在线性视界复杂度下建模非加性的状态—外生变量交互，且无需跨视界耦合，支持带有固定权重分支融合的可选时间感知候选分支，并可作为FuExoAdapter迁移到其他骨干网络。在理论上，我们建立了视界局部输入保持贝叶斯风险的条件充分性，量化了局部性在平方损失下的代价，并刻画了状态条件……（摘要在此处截断）

    arXiv:2612.49998v1 Announce Type: new  Abstract: In Time Series Forecasting with Exogenous Variables (TSF-X), future covariates may be known or supplied as forecasts; many models process the full future sequence jointly, leaving open when step-wise covariates suffice and how recent target states shape responses. We propose FuExoMLP, a lightweight Multilayer Perceptron (MLP) forecaster separating historical trajectory projection from horizon-local future mapping: a shared mapper acts step-wise on aligned covariates, optionally conditioned on a compact recent-state summary. This design models non-additive state--exogenous interactions at linear horizon complexity without cross-horizon coupling, supports a selectable time-aware candidate with fixed-weight branch fusion, and transfers as FuExoAdapter to other backbones. Theoretically, we establish conditional sufficiency for horizon-local inputs to preserve Bayes risk, quantify the squared-loss cost of locality, and characterize state-cond
    
[^167]: 关于ATE估计器选择中的候选特定偏差

    On Candidate-Specific Bias for ATE Estimator Selection

    [https://arxiv.org/abs/2612.49988](https://arxiv.org/abs/2612.49988)

    论文提出ARES方法，证明结果模型即使对ATE本身估计不佳，仍可通过误差抵消机制准确评估候选估计器的偏差，从而仅凭观测数据选出偏差最小的ATE估计器。

    

    arXiv:2612.49988v1 公告类型：新论文 摘要：平均处理效应（ATE）的估计器在相同的观测数据上常常产生不一致的结果，然而真实的ATE是未知的。许多选择方法通过参考ATE、候选估计器之间的一致性或模拟实验来推断偏差，但仅凭观测数据无法判断应当信任哪种偏差替代指标。我们证明，一个结果模型即使对ATE的估计效果不佳，仍然能够准确地评估候选估计器的偏差。偏差是候选估计器的条件期望与ATE之间的差异，当同一个模型同时估计这两者时，其误差可以相互抵消。我们的方法——用于选择的增强风险估计（ARES）——利用每个候选估计器的结果权重和模型的预测来估计偏差。ARES通过候选估计值之间的成对差异来更新偏差估计，并选择估计条件风险最低的候选估计器。对于在独立评估样本的结果上呈仿射关系的候选估计器，我们刻画了初始偏差估计误差的传播规律。

    arXiv:2612.49988v1 Announce Type: new  Abstract: Estimators of the average treatment effect (ATE) often disagree on the same observational data, yet the true ATE is unknown. Many selection methods infer bias from a reference ATE, agreement among candidates, or simulations. The observed data alone cannot tell us which bias surrogate to trust. We show that an outcome model can estimate the ATE poorly yet evaluate a candidate's bias accurately. Bias is the difference between the candidate's conditional expectation and the ATE. When the same model estimates both, its errors can cancel. Our method, Augmented Risk Estimation for Selection (ARES), uses each candidate's outcome weights and the model's predictions to estimate bias. ARES updates the bias estimates using pairwise differences between candidate estimates and selects the candidate with the lowest estimated conditional risk. For candidates affine in the outcomes of a separate evaluation sample, we trace initial bias-estimation errors
    
[^168]: 哪些分数中心化误差才重要？大语言模型强化学习中的尾部近似与优化器动力学

    Which Score Centering Errors Matter? Tail Approximation and Optimizer Dynamics in LLM Reinforcement Learning

    [https://arxiv.org/abs/2612.49984](https://arxiv.org/abs/2612.49984)

    在大语言模型强化学习的分数中心化中，只需一个标量修正尾部总概率质量即可几乎达到精确修正的训练效果，而进一步修正尾部内部的分布残差反而会损害训练表现。

    

    离策略强化学习中的分数中心化需要对 rollout 策略的词表求期望。为了减少通信量，实际实现通常只传输前 K 个概率，并对其余部分进行近似。那么，恢复缺失的信息究竟能为训练带来多大收益？在截断重要性采样下，只需一个标量就足以恢复每个头部 token 的精确修正。剩余的误差涉及有效概率质量在尾部内部的分布方式。尽管这一残差占据了 logit 空间中心化误差的大部分，但仅修正该残差反而会在一个 4B 大语言模型的三种子实验中使平均准确率下降 8.1 个百分点。而一旦总概率质量被正确修正，这一降幅便缩小到 0.3 个百分点。在较低的学习率下，仅修正残差平均反而能提升准确率。此外我们还发现，最能保持批次梯度的标量估计，与最小化 token 级误差的标量估计并不相同。

    arXiv:2612.49984v1 Announce Type: new  Abstract: Score centering for off-policy reinforcement learning requires an expectation over the rollout policy's vocabulary. To reduce communication, implementations transmit the top-$K$ probabilities and approximate the rest. How much does training benefit from recovering the missing information?   Under clipped importance sampling, one scalar suffices to recover the exact correction for every head token. The remaining error concerns how the effective mass is distributed within the tail. Although this residual accounts for most of the logit-space centering error, correcting it alone reduces average accuracy by 8.1 percentage points in a three-seed experiment on a 4B LLM. Once the total mass is correct, the drop shrinks to 0.3 points. At a lower learning rate, correcting the residual alone improves accuracy on average.   We also find that the scalar estimate that best preserves the batch gradient differs from the one that minimizes token-level er
    
[^169]: 基于替代结果指标的半监督策略学习

    Semi-Supervised Policy Learning with Surrogate Outcomes

    [https://arxiv.org/abs/2612.49978](https://arxiv.org/abs/2612.49978)

    该论文证明在随机实验中，利用人人可观测的替代结果数据可以在不提升主结果条件平均处理效应估计精度的前提下大幅减少策略学习所需的标签验证量，并提出预测驱动的离线策略学习方法来实现这一节省。

    

    我们研究了随机化实验中的半监督策略学习问题。在每个人都能观察到替代结果指标、而主要结果仅在随机抽取的子样本上得到验证的设定下，我们探讨：为达到给定的期望福利损失，需要多少次验证？我们推导出相互匹配的极小极大界，表明额外的替代结果记录可以在不提升主要结果的条件平均处理效应估计收敛速率的情况下，降低策略学习所需的验证样本量。当最优规则是将替代结果上的处理效应与由少数协变量决定的阈值进行比较，且该阈值附近决策失误造成的损失很小时，这种节省就会出现。当各组估计出的替代条件均值能准确预测效应大小时，基于这些均值进行回归可以带来进一步的节省，但模型误设可能会使拟合出的阈值发生偏移。为此，我们提出了一种预测驱动的离线（策略学习方法）……（摘要原文在此处截断）

    arXiv:2612.49978v1 Announce Type: cross  Abstract: We study semi-supervised policy learning in randomized experiments. With a surrogate outcome observed for everyone and the primary outcome verified only for a random subsample, we ask how many verifications are needed to attain a given expected welfare loss. We derive matching minimax bounds showing that additional surrogate records can reduce the verification sample size for policy learning without improving the rate for estimating the conditional average treatment effect on the primary outcome. Such savings can arise when the optimal rule compares the treatment effect on the surrogate outcome with a threshold determined by a few covariates and when mistakes near that threshold incur little loss. Regression on the estimated surrogate conditional means in each arm can yield further savings when those means accurately predict effect sizes, but misspecification can shift the fitted threshold. We therefore propose prediction-powered offli
    
[^170]: LDIS：通过交错学习实现高效的长上下文训练数据合成

    LDIS: Efficient Long-Context Training Data Synthesis via Interleaved Study

    [https://arxiv.org/abs/2612.49969](https://arxiv.org/abs/2612.49969)

    LDIS 通过让教师模型从文档递增前缀生成问答对并将其按位置与源文本交错排列，为序列注入依赖先前内容的答案监督信号，从而高效合成训练数据并显著提升模型的长上下文性能。

    

    长上下文建模使大型语言模型能够处理完整的文档、代码仓库以及长篇交互历史。然而，自然文本对长距离依赖关系提供的监督信号稀疏，而近期的混合模型还面临有限记忆容量带来的额外约束。我们提出了基于交错学习的长上下文训练数据合成方法（LDIS）：由教师模型从不断增长的文档前缀中生成问答（QA）对，然后将这些问答对按对应位置与源文本交错排列。这会在序列中添加依赖先前内容的答案目标，促使循环层保留并利用先前信息。我们对文档损失和答案损失分别进行归一化，以防止文档词元稀释答案的监督信号。在学生模型训练词元预算相同的条件下，LDIS 在两种任务上、跨不同模型规模和教师模型来源均提升了长上下文性能：（i）自适应……（摘要至此截断）

    arXiv:2612.49969v1 Announce Type: cross  Abstract: Long-context modeling enables large language models to process complete documents, code repositories, and extended interaction histories. However, natural text provides sparse supervision for long-range dependencies, while recent hybrid models further face additional constraints from finite memory capacity. We propose Long-context training Data synthesis via Interleaved Study (LDIS): A teacher generates question--answer (QA) pairs from growing document prefixes, which we then interleave with source text at the corresponding positions. This adds answer targets across the sequence that depend on earlier content, encouraging the recurrent layers to retain and use earlier information. We normalize document and answer losses separately to prevent document tokens from diluting answer supervision. Under matched student training token budgets, LDIS improves long-context performance across model sizes and teacher sources on two tasks: (i) adapt
    
[^171]: RePT：面向多智能体交通仿真的重定向后训练

    RePT: Re-targeted Post-Training for Multi-Agent Traffic Simulation

    [https://arxiv.org/abs/2612.49958](https://arxiv.org/abs/2612.49958)

    论文提出RePT方法，通过将强化学习后训练重定向到监督模型表现最差的困难场景（在训练前一次性选定），解决了现有方法大部分梯度浪费在模型已掌握的场景、而困难场景奖励信号几乎无差别导致更新失效的问题。

    

    用于闭环评估的交通智能体通过模仿记录的驾驶行为来训练，而强化学习后训练旨在修复模仿学习搞错的交互场景：即那些司机可能选择让行或抢先通过、而日志中只记录了单个司机实际行为的合流路口和无保护转弯。我们表明当前的后训练方法并不能修复这些场景，并将原因追溯到其奖励的放置位置。现有方法对每次轨迹推演与记录驾驶行为的相似程度进行奖励，并将该奖励应用于整个训练集。因此，大部分梯度都流向了模型已经驾驶得很好的场景。而在困难场景中，每次推演都会失败，奖励几乎相等，导致更新信号微弱，且仅存的少量信号只是在强化“最不坏”的错误行为。RePT（重定向后训练）做出了两项改变：它只在监督模型得分最低的场景上进行后训练，这些场景在训练开始前一次性选定；并且由于这些场景……（原文摘要在此处截断）

    arXiv:2612.49958v1 Announce Type: cross  Abstract: Traffic agents for closed-loop evaluation are trained by imitating logged driving, and reinforcement learning post-training is meant to repair the interactions imitation gets wrong: the merges and unprotected turns where a driver could yield or push ahead, but the log shows only what one driver did. We show that current post-training does not fix these scenes, and trace the reason to where its reward is placed. Existing methods reward each rollout for resembling recorded driving and apply that reward across the whole training set. Most of the gradient therefore goes to scenes the model already drives well. On the difficult scenes every rollout fails, so rewards are nearly equal, the update is weak, and the little signal left simply reinforces the least bad failure. RePT (Re-targeted Post-Training) makes two changes. It post-trains only on the scenes the supervised model scores lowest, chosen once before training. And because these scen
    
[^172]: 通过特征学习理解扩散模型中的泛化与记忆

    Understanding Generalization and Memorization in Diffusion Models through Feature Learning

    [https://arxiv.org/abs/2612.49947](https://arxiv.org/abs/2612.49947)

    本文通过分析softmax网络在去噪得分匹配训练下的动力学，揭示了扩散模型经历从泛化到记忆的转变，该转变包含两个性质截然不同的特征学习阶段，其中第一阶段出现“特征凝聚”现象，即所有特征向量向高斯均值方向集中。

    

    理解泛化与记忆之间的相互作用是扩散模型中的一个核心问题。近期的研究已经探讨了训练过程中从泛化到记忆的转变，但现有的分析大多集中在固定特征或有效线性化的设置上。扩散模型如何学习塑造泛化和记忆的特征仍然知之甚少。在这项工作中，我们通过分析一个由去噪得分匹配在非零均值高斯分布样本上训练的softmax网络的训练动力学来填补这一空白。我们证明训练经历了一个从泛化到记忆的转变，该转变以两个性质截然不同的特征学习阶段为特征。在第一阶段，梯度下降诱导了“特征凝聚”：所有可训练的特征向量集中在一个与高斯均值对齐的单一方向附近，使网络能够恢复总体的…

    arXiv:2612.49947v1 Announce Type: new  Abstract: Understanding the interplay between generalization and memorization is a central problem in diffusion models. Recent studies have investigated the transition from generalization to memorization during training, but existing analyses have largely focused on fixed-feature or effectively linearized settings. How diffusion models learn features that shape generalization and memorization remains poorly understood. In this work, we address this gap by analyzing the training dynamics of a softmax network trained by denoising score matching on samples from a nonzero-mean Gaussian distribution. We show that training undergoes a generalization-to-memorization transition characterized by two qualitatively distinct stages of feature learning. In the first stage, gradient descent induces ``feature condensation'': all trainable feature vectors concentrate around a single direction aligned with the Gaussian mean, enabling the network to recover the pop
    
[^173]: 尺寸在异常检测中至关重要，尤其是针对微小缺陷

    Size Matters in Anomaly Detection, Especially for Small Defects

    [https://arxiv.org/abs/2612.49941](https://arxiv.org/abs/2612.49941)

    提出无需训练的异常检测器 LiNA，通过保留更精细的 patch 网格，结合固定大小随机内存、双自监督编码器的白化残差，以及“线性映射排序图像、非线性映射定位缺陷”的双重特征读取策略，显著提升了微小缺陷的定位精度。

    

    无论需要训练还是无需训练的异常检测器，几乎都沿用继承自默认骨干网络输入的 28×28 patch 网格。但这个网格对于宽度仅有几个像素的缺陷真的是最优的吗？扩大输入分辨率会遭遇两个障碍：内存选择的速度急剧下降，而通常最先被检查的指标——图像级 AUROC——几乎不动甚至下降。然而在异常图上，定位能力却在各检测器和各基准数据集上都得到显著提升。我们提出 LiNA，一个无需训练的检测器，它在保持更精细网格的同时依次化解上述两个障碍：固定大小的随机内存限制了搜索成本，跨两个自监督编码器的白化残差改善了排序，图像引导的滤波器将异常轮廓对齐到物体边缘。由于为获得锐利轮廓而压缩峰值会在池化后的图像分数中淹没微小缺陷，LiNA 对其共享特征进行两次读取：线性映射用于图像排序，非线性映射用于缺陷定位。LiNA 达到 83.7% 的像素级（原文截断）……

    arXiv:2612.49941v1 Announce Type: cross  Abstract: Trained and training-free anomaly detectors alike almost always use a $28 \times 28$ patch grid inherited from default backbone inputs. Is that grid really optimal for defects only a few pixels wide? Enlarging the input hits two obstacles: memory selection slows down sharply, and image AUROC, the metric usually checked first, barely moves or drops. On the anomaly map, however, localization improves substantially across detectors and benchmarks. We introduce LiNA, a training-free detector that keeps a finer grid and resolves each obstacle in turn. A fixed-size random memory bounds search cost, whitened residuals across two self-supervised encoders improve ranking, and an image-guided filter aligns outlines to object edges. Because compressing peaks for sharp outlines buries small defects in pooled image scores, LiNA reads its shared features twice: a linear map ranks images, and a nonlinear map localizes defects. LiNA reaches 83.7% pixe
    
[^174]: 跨提示分配还是组内选择？组相对强化学习中的选择性续写

    Across Prompts or Within Groups? Selective Continuation for Group-Relative Reinforcement Learning

    [https://arxiv.org/abs/2612.49920](https://arxiv.org/abs/2612.49920)

    该论文通过分解组相对强化学习的组中心策略梯度，证明了在固定token预算下跨提示重新分配续写资源（配合学习先验与每提示一次采样）优于组内更细粒度的选择，可在相近成本下将梯度均方误差最多降低约39%。

    

    数学模型往往在停止生成之前很久就已经给出了正确答案。在固定的token预算下，我们应该完成某些提示的全部回复，还是在每个组内选择部分回复进行续写？我们按照每个梯度项所需的补全数量对以组为中心的策略梯度进行分解，由此得到一个无偏估计量以及判断更细粒度选择何时有效的准则。在对768组（每组8个数学回复）的冻结审计中，在相近成本下，跨提示重新分配token使梯度均方误差相对于PAIR降低了29.50%；采用学习到的先验并配合每个提示一次采样，可将其降低39.04%；而更细粒度的选择仅将剩余误差降低2.54%（97.5%置信区间[-1.24, 6.30]）。在384个token上限下，针对未提取出答案回复的分层先验在回放实验中将以组为中心的残差方差降低13.22%。在在线实验中，我们在719个token上限下将每个提示一次采样与二元的首次出现答案先验相结合。在一半预算下，我们的方法在三个随机种子上的平均准确率超过了……

    arXiv:2612.49920v1 Announce Type: new  Abstract: A math model can give the right answer long before it stops writing. With a fixed token budget, should we finish all responses to some prompts or select responses within each group? We decompose the group-centered policy gradient by how many completions each term requires. This yields an unbiased estimator and a criterion for when finer selection helps. In a frozen audit of 768 groups of eight math responses, reallocating tokens across prompts reduces gradient mean squared error by 29.50% relative to PAIR at similar cost. A learned prior and one draw per prompt reduce it by 39.04%. Finer selection reduces the remaining error by 2.54% (97.5% CI $[-1.24,6.30]$). At a 384-token cap, a stratified prior for unboxed responses reduces group-centered residual variance by 13.22% in replay. Online, we combine one draw per prompt with a binary first-box prior at a 719-token cap. At half budget, our mean accuracy across three seeds exceeds that of f
    
[^175]: 估计与认证大语言模型裁判的顺序平均胜者

    Estimating and Certifying an LLM Judge's Order-Averaged Winner

    [https://arxiv.org/abs/2612.49882](https://arxiv.org/abs/2612.49882)

    本文研究了当大语言模型裁判对回复顺序敏感时如何采样排列顺序以找回顺序平均意义下的最优回复，发现位置平衡采样能显著提升胜者找回率和与穷举评判的一致性，而独立采样配合序贯检验更利于在给定风险水平下对胜者进行统计认证，并将顺序选择与序贯检验接收得分的方式解耦。

    

    当语言模型评判多个回复时，改变回复的排列顺序可能会使其判定结果发生变化。我们应如何采样排列顺序，才能找到平均得分最高的回复？在MT-Bench上，与八种不同的随机顺序相比，平衡各位置的方法将该胜者的找回率提高了15.5至40.7个百分点。然而在五选项的CommonsenseQA上，40次平衡调用在98.59%的试验中找回了Mistral-7B的胜者，却从未在5%风险水平下成功认证该胜者；而独立调用找回的频率较低，却在65.04%的试验中完成了认证。本研究将排列顺序的选择与序贯检验接收其得分的方式解耦开来。在三个裁判和两个测试上，将十次更新替换为一次有界平均需要额外付出26.03至41.45次评估的代价，而平衡排列顺序对成本的影响则不到半次评估。在配对的MT-Bench题目上，与独立采样相比，平衡采样使与穷举裁判的一致性提高了11.9至27.8个百分点，但与投票机制的一致性（摘要在此处截断）……

    arXiv:2612.49882v1 Announce Type: new  Abstract: A language model may change its verdict when we reorder the responses it judges. How should we sample orders to find the response with the highest mean score? On MT-Bench, balancing positions improved recovery of this winner by 15.5-40.7 percentage points over eight distinct random orders. Yet on five-choice CommonsenseQA, 40 balanced calls recovered Mistral-7B's winner in 98.59% of trials without once certifying it at 5% risk. Independent calls recovered it less often but certified it in 65.04% of trials. We separate the choice of orders from the way a sequential test receives their scores. Across three judges and two tests, replacing ten updates with one bounded average cost 26.03-41.45 extra evaluations. Balancing the orders changed the cost by less than half an evaluation. On matched MT-Bench pairs, balancing improved agreement with the exhaustive judge by 11.9-27.8 percentage points over independent sampling, but agreement with vote
    
[^176]: DLeap：通过条件上下文检索实现并行投机解码的扩展

    DLeap: Scaling Parallel Speculative Decoding via Conditional Context Retrieval

    [https://arxiv.org/abs/2612.49871](https://arxiv.org/abs/2612.49871)

    DLeap通过将块并行起草重构为“候选召回+并行条件上下文检索”，并利用条件精炼层（CRL）查询缓存上下文，同时实现了投机解码的单次前向并行性与强词元间因果性。

    

    投机解码面临起草并行性与词元间因果性之间的根本矛盾。自回归起草器通过让每个词元以前序词元为条件来保持强因果性，但代价是顺序延迟；而块并行起草器通过独立预测各位置来实现单次前向传播的速度，却导致接受率沿块迅速下降。要同时兼顾两者仍然具有挑战性，因为强因果条件化需要顺序的词元决策，迫使以往的设计要么牺牲并行速度，要么只能采用较弱的依赖关系。我们提出了DLeap，它通过将块并行起草重新表述为候选召回加并行条件上下文检索，同时实现了单次并行性与强因果性。由于一次并行主干前向传播已经在每个位置的紧凑候选池中捕获了大多数目标词元，DLeap的条件精炼层（CRL）查询缓存的上下文……（摘要在此处截断）

    arXiv:2612.49871v1 Announce Type: cross  Abstract: Speculative decoding faces a fundamental tension between drafting parallelism and inter-token causality. Autoregressive drafters preserve strong causality by conditioning each token on preceding ones at the cost of sequential latency, whereas block-parallel drafters achieve single-pass speed by predicting positions independently, causing acceptance to drop rapidly along the block. Bridging both remains challenging because strong causal conditioning requires sequential token decisions, forcing prior designs to sacrifice parallel speed or settle for weak dependencies. We present DLeap, which achieves both single-pass parallelism and strong causality by reformulating block-parallel drafting as candidate recall followed by parallel conditional context retrieval. Because one parallel backbone pass already captures most target tokens in a compact candidate pool per position, DLeap's Conditional Refinement Layer (CRL) queries the cached conte
    
[^177]: 一个具有非普适一阶不变网络的 2-闭置换群

    A $2$-closed permutation group with nonuniversal first-order invariant networks

    [https://arxiv.org/abs/2612.49868](https://arxiv.org/abs/2612.49868)

    本文通过构造一个 2-闭的置换群（S₆ 作用于六元集的无序对）作为反例，推翻了 Maron 等人关于一阶 G-不变神经网络普适性的猜想：这类网络无论激活函数如何选取都无法区分六边形图与两个不相交三角形，而一个三次 G-不变多项式却能做到。

    

    我们针对 Maron–Fetaya–Segol–Lipman 关于某类神经网络普适性的猜想给出了一个反例。更精确地说，令同构于 S₆ 的群 G 作用在六元集合的 15 个无序对上。我们证明该置换群是 2-闭的，但任何一阶 G-不变神经网络，无论采用何种激活函数，都会将六边形（6-循环图）与两个不相交三角形图的边指示向量视为相同。由于这些向量可以被一个 G-不变的三次多项式所区分，因此该多项式无法被此类神经网络任意精确地逼近。

    arXiv:2612.49868v1 Announce Type: new  Abstract: We give a counterexample to a conjecture of Maron--Fetaya--Segol--Lipman on the universality of certain neural networks. More precisely let $G\cong S_6$ act on the $15$ unordered pairs of a six-element set. We show that this permutation group is $2$-closed, but every first-order $G$-invariant neural network, with arbitrary activation function, identifies the edge indicator vectors of a six-cycle and two disjoint triangle graphs. Since these vectors can be separated by a $G$-invariant cubic polynomial, we get that the latter cannot be approximated arbitrarily well by such neural networks.
    
[^178]: CellExam：跨五种单细胞任务评估大型语言模型

    CellExam: Evaluating Large Language Models Across Five Single-Cell Tasks

    [https://arxiv.org/abs/2612.49864](https://arxiv.org/abs/2612.49864)

    CellExam基准测试利用来自18个公开数据集的6,803个问题，评估了十个LLM、两个单细胞基础模型和两个线性模型在五类单细胞任务上的表现，发现最强LLM虽在全部任务上超越随机水平，但线性模型在13个子任务中的9个上仍优于所有LLM。

    

    单细胞研究建立在五种常见分析之上，即细胞注释、细胞间相互作用、扰动、微环境和谱系分析。大型语言模型（LLM）为这些分析提供了一条新途径，因为它们承载着文献中的知识，并能够将一个细胞视为一串基因名称来读取。然而，这些知识通常是对基因的一般性描述（例如它们标记的细胞类型），而分析中的答案往往取决于细胞实际测得的状态。因此，LLM能否执行这些分析以及表现如何尚不清楚。在此，我们提出了CellExam——一个基于18个公开的人类和小鼠数据集、涵盖五种任务、共包含6,803个问题的基准测试，并评估了十个大型语言模型、两个单细胞基础模型和两个线性模型。我们得出四项结论。（1）最优秀的LLM在所有五项任务上都超过了随机选择水平，但在13个子任务中有9个子任务上，一个线性模型的表现领先于所有LLM。（2）LLM的知识价值相当于数百……（原文摘要在此处被截断）

    arXiv:2612.49864v1 Announce Type: new  Abstract: Single-cell studies rest on five common analyses, namely cell annotation, cell-cell interaction, perturbation, microenvironment, and lineage. Large language models (LLMs) offer a new route to these analyses, because they carry the knowledge of the literature and can read a cell as a list of gene names. This knowledge, however, describes genes in general, such as the cell types they mark, whereas the answer in an analysis often depends on the measured state of the cells. It is therefore unclear whether and how well LLMs can carry out these analyses. Here we present CellExam, a benchmark of 6,803 questions in five tasks from 18 public human and mouse datasets, and we evaluate ten LLMs, two single-cell foundation models, and two linear models. We draw four takeaways. (1) The best LLMs exceed random selection in all five tasks, but a linear model is ahead of every LLM in 9 of the 13 subtasks. (2) The knowledge of an LLM is worth hundreds of 
    
[^179]: 量子生成线性分类器中的容量与架构：一项图像分类研究

    Capacity and Architecture in Quantum-Generated Linear Classifiers: An Image Classification Study

    [https://arxiv.org/abs/2612.49836](https://arxiv.org/abs/2612.49836)

    该论文通过全因子实验设计系统评估了特征表示、电路容量、深度、拟设族和初始化等架构因素对量子生成线性分类器图像分类性能的加性与交互影响，填补了此类模型架构设计实证研究的空白。

    

    期望值量子分类器构成了一大类监督量子机器学习模型，其预测是通过对参数化量子态上的可观测量进行测量而获得的。当以固定的算符基表示时，这些模型等价于诱导特征空间中的线性分类器，其权重由量子期望值确定。在这一框架下，架构设计选择在实证层面的作用仍未得到充分理解。我们研究了电路架构如何影响量子生成线性分类器在图像分类任务中的性能。经典图像被映射为泡利特征表示，权重矩阵由变分量子电路生成。研究采用全因子设计评估五个因素：特征表示、电路容量（电路数量K）、深度、拟设族以及初始化方式，并通过方差分析量化了各因素的加性效应和交互效应。

    arXiv:2612.49836v1 Announce Type: cross  Abstract: Expectation-value quantum classifiers form a broad class of supervised quantum machine learning models in which predictions are obtained from observables measured on parameterized quantum states. When expressed in a fixed operator basis, these models are equivalent to linear classifiers in an induced feature space, with weights determined by quantum expectation values. Within this setting, the empirical role of architectural design choices remains insufficiently understood.We study how circuit architecture influences performance in quantum-generated linear classifiers for image classification. Classical images are mapped to Pauli feature representations and weight matrices are generated by variational quantum circuits. A full factorial design evaluates five factors: feature representation, circuit capacity (number of circuits K), depth, ansatz family, and initialisation. Additive and interaction effects are quantified using analysis of
    
[^180]: HiQ-CEEN：基于拟牛顿优化的高阶因果约束演化网络用于偏微分方程的长时间积分

    HiQ-CEEN: High-order causality-enforced evolutional networks with quasi-Newton optimization for long-time integration of PDEs

    [https://arxiv.org/abs/2612.49831](https://arxiv.org/abs/2612.49831)

    提出HiQ-CEEN，将因果约束演化网络推广至任意阶隐式龙格-库塔格式的统一框架，并采用自缩放拟牛顿优化求解局部最小二乘问题，从而实现偏微分方程更高精度、更高效的长时间积分。

    

    因果约束演化网络（CEENs）通过由经典时间离散格式构建的局部损失的顺序最小化来强制执行时间因果性，从而改进了时间依赖偏微分方程（PDEs）的物理信息学习。然而，原始CEENs公式中的二阶时间离散和基于Adam的局部训练，在需要于更长时间间隔上获得更高精度时可能成为计算瓶颈。为了解决这些局限性，我们提出了HiQ-CEEN，它将CEENs的梯形公式推广到一个统一框架中，该框架可容纳任意阶的隐式龙格-库塔（IRK）格式，同时保持顺序训练结构。在每个时间步，我们从控制PDE的积分形式系统地构建耦合的离散残差，并使用自缩放拟牛顿优化求解由此产生的局部最小二乘问题。

    arXiv:2612.49831v1 Announce Type: new  Abstract: Causality-enforced evolutional networks (CEENs) improve physics-informed learning of time-dependent partial differential equations (PDEs) by enforcing temporal causality through sequential minimization of local losses constructed from classical temporal discretizations. However, the second-order time discretization and Adam-based local training in the original CEENs formulation can become computational bottlenecks when higher accuracy is required over longer time intervals. To address these limitations, we propose HiQ-CEEN, which generalizes the trapezoidal formulation of CEENs to a unified framework that accommodates implicit Runge--Kutta (IRK) schemes of arbitrary order while preserving the sequential training structure. At each time step, we systematically construct coupled discrete residuals from the integral form of the governing PDE and solve the resulting local least-squares problem using self-scaled quasi-Newton optimization. We 
    
[^181]: 成功引导的激活转向：提示级预测与同等安全条件下的门控

    Success-Guided Activation Steering: Prompt-Level Prediction and Gating at Matched Safety

    [https://arxiv.org/abs/2612.49823](https://arxiv.org/abs/2612.49823)

    本文提出在提示级用线性探针预先预测激活转向能否纠正模型的拒绝失败，并据此对转向进行门控，从而在保持与始终开启转向同等安全性的同时，显著缓解过度拒绝和能力损失问题。

    

    面向拒绝方向的激活转向能让语言模型拒绝更多有害请求，但若对所有提示都施加转向，模型也会拒绝普通的无害提示。在 H2O-Danube2-1.8B-chat 上，始终开启的转向将本应拒绝提示的连贯拒绝率从 35.2% 提升到 70.7%，但同时也将 OR-Bench 中可回答提示的过度拒绝率从 4.6% 抬升到 43.7%，并使 MMLU 准确率下降 2.65 个百分点。我们探究的问题是：有多少转向决策可以在转向发生之前做出，以及在相同安全水平下，基于预测转向成功率的门控是否优于基于预测有害性的门控。一个作用于提示前向传播的线性探针可以预测转向成功（即模型在未转向时失败、但转向能纠正的情况），AUROC 为 0.659 [0.622, 0.697]；无论是最初生成的六个 token（+0.029 [-0.009, 0.066]），还是对这六个 token 施加转向（+0.001 [-0.029, 0.031]），都未带来可检测的提升。在模型未转向时未能拒绝的 438 个有害提示中，数据尚无法确定该探针能否对这些转向成功案例进行排序……

    arXiv:2612.49823v1 Announce Type: cross  Abstract: Activation steering toward refusal makes a language model decline more harmful requests, and applied to every prompt it also refuses ordinary ones. On H2O-Danube2-1.8B-chat, always-on steering raises coherent refusal of should-decline prompts from 35.2% to 70.7%, raises over-refusal of answerable OR-Bench prompts from 4.6% to 43.7%, and lowers MMLU accuracy by 2.65 percentage points. We ask how much of the decision to steer can be made before steering, and whether gating on predicted steering success beats gating on predicted harmfulness at equal safety. A linear probe on the prompt pass predicts steering success, an unsteered failure that steering corrects, at AUROC 0.659 [0.622, 0.697]; neither the first six generated tokens (+0.029 [-0.009, 0.066]) nor steering them (+0.001 [-0.029, 0.031]) adds a detectable gain. Among the 438 harmful prompts the model fails unsteered, the data do not determine whether this probe ranks those steeri
    
[^182]: Mamba的有限深度分析与简单的免训练切向步长控制

    Finite-Depth Analysis and Simple Training-Free Tangent-Step Control for Mamba

    [https://arxiv.org/abs/2612.49810](https://arxiv.org/abs/2612.49810)

    本文对Mamba的token表示动力学进行了有限深度理论分析，并据此提出了一种简单免训练的推理时方法——延迟切向步长控制（D-tan），通过限制token方向的变化来控制表示演化。

    

    诸如 Mamba 之类的选择性状态空间模型能够高效处理长序列，但其 token 表示如何在有限数量的层中演化，以及这种演化在扩展上下文长度下如何被控制，在很大程度上仍是悬而未决的问题。我们使用 Mamba 因果混合机制的归一化代理来研究 token 表示的动力学。在交互矩阵和步长满足适当条件的情况下，我们证明每一层都会保持或增加 token 与其当前前置上下文的对齐程度，并且限制更新的方向部分可以限制这种增加。我们还建立了关于首 token 吸引力以及来自其他 token 的因果传输的有限深度界限，并刻画了多跳传播特性。这一分析启发了对 token 方向变化的控制。基于这一见解，我们提出了延迟切向步长控制（D-tan），这是一种简单、免训练的推理时方法，用于限制……

    arXiv:2612.49810v1 Announce Type: cross  Abstract: Selective state-space models such as Mamba process long sequences efficiently, but how their token representations evolve across a finite number of layers, and how this evolution can be controlled at extended context lengths, remain largely open questions. We investigate token representation dynamics using a normalized surrogate of Mamba's causal mixing. Under suitable conditions on the interaction matrix and step size, we show that each layer preserves or increases a token's alignment with its current preceding context, and that limiting the directional part of the update limits this increase. We also establish finite-depth bounds on first-token attraction and on causal transport from other tokens, and characterize multi-hop propagation. This analysis motivates controlling changes in token directions. Building on this insight, we introduce delayed tangent-step control (D-tan), a simple, training-free inference-time method that limits 
    
[^183]: 预览门控：暂存AI生成图像的预览直至其获得批准

    The Preview Gate: Holding Previews of AI-Generated Images Until They Are Approved

    [https://arxiv.org/abs/2612.49804](https://arxiv.org/abs/2612.49804)

    提出预览门控机制，形式化证明若一次审批涵盖所有帧则只需保留最新帧，若每帧需单独审批则所有等待帧都不可丢弃，并通过实验验证“选择最新已批准帧”的策略可满足全部272个测试请求。

    

    图像生成器通常在图像仍在生成过程中就显示预览。而只检查最终成品图像的审核机制，对于已经显示出来的预览来说为时已晚。我们探讨了在审批决定仍在陆续到达时，应用程序可以显示哪个预览。答案取决于审批所涵盖的范围。如果一次审批涵盖请求的每一帧，应用程序只需保留最新的帧，并且在规则允许时仍然可以显示预览。如果每一帧都需要单独审批，那么任何等待中的帧都可能成为唯一被批准的帧，因此所有帧都必须保持可恢复状态。我们证明了这两个论断，并统计了更简单的规则会损失多少预览。随后，我们在一个软件窗口中使用无害的测试图案和脚本化审批测试了五种规则。在三次运行中，每次均有272个请求存在可显示的已批准预览。选择最新的已批准帧满足了全部272个请求。而仅保留最后到达的帧……

    arXiv:2612.49804v1 Announce Type: new  Abstract: Image generators often show previews while an image is still being made. A check that looks only at the finished image comes too late for a preview that was already shown. We ask which preview an application may show while approval decisions are still arriving. The answer depends on what an approval covers. If one approval covers every frame of a request, the application needs to keep only the newest frame, and it can still show a preview whenever the rules allow one. If each frame needs its own approval, any waiting frame may turn out to be the only approved one, so all of them must stay recoverable. We prove both statements and count the previews that simpler rules lose. We then test five rules in one software window with harmless test patterns and scripted approvals. In each of three runs, 272 requests had an approved preview that could be shown. Choosing the newest approved frame served all 272. Keeping only the last frame to arrive 
    
[^184]: 双分支神经量子态

    Dual-branch Neural Quantum States

    [https://arxiv.org/abs/2612.49803](https://arxiv.org/abs/2612.49803)

    提出DuoNQS框架，将保持对称性的波函数与自回归采样器统一为单一神经网络的双分支，在不牺牲精度的情况下实现高效采样，在海森堡模型模拟中相比最佳基线取得至少14.77倍的加速。

    

    神经量子态（NQS）为量子多体系统提供了一个强大的框架。传统NQS天然地融入物理对称性，但依赖代价高昂的马尔可夫链蒙特卡洛采样；而自回归模型虽然允许高效的祖先采样，却面临序列生成与物理对称性之间的根本性矛盾。本文提出DuoNQS，一个将两者统一为单一网络双分支的新框架，使其同时充当保持对称性的波函数和自回归采样器。这种统一使得能够在不牺牲精度的前提下实现高效的祖先采样。对于周期晶格上J₂/J₁=0.5的自旋-1/2正方晶格J₁-J₂海森堡模型，DuoNQS可在单个GPU上模拟20×20格点，且每个变分步骤相比最佳基线实现至少14.77倍的加速。有限尺寸标度分析表明磁序和键价序受到抑制……

    arXiv:2612.49803v1 Announce Type: cross  Abstract: Neural quantum states (NQS) provide a powerful framework for quantum many-body systems. Conventional NQS naturally incorporate physical symmetries but rely on costly Markov chain Monte Carlo sampling, whereas autoregressive models allow efficient ancestral sampling but face a fundamental tension between sequential generation and physical symmetries. Here, we introduce DuoNQS, a new framework that reconciles these two as dual branches of a single network, serving as both a symmetry-preserving wave function and an autoregressive sampler. This unification enables highly efficient ancestral sampling without sacrificing accuracy. For the spin-$1/2$ square-lattice $J_1$-$J_2$ Heisenberg model on periodic lattices at $J_2/J_1=0.5$, DuoNQS can simulate $20\times20$ sites on a single GPU and reach at least a 14.77-fold speedup over the best baseline per variational step. Finite-size scaling shows suppressed magnetic and valence-bond orders with
    
[^185]: 专家任务教会了 Inkling 什么：面向专业工作的强化学习

    What Expert Tasks Teach Inkling: Reinforcement Learning for Professional Work

    [https://arxiv.org/abs/2612.49801](https://arxiv.org/abs/2612.49801)

    该研究通过对专家撰写的专业任务（医疗、金融、法律、税务与会计）进行以专家评分标准为奖励的强化学习后训练，显著提升了开源模型在长篇职场任务基准 Dayjob 上的通过率，且这种提升能泛化到训练中未见过的工具、时限和评判条件。

    

    专业工作往往取决于请求中未提及的细节，例如患者病历中某一行记录使一次常规出院变得不安全。我们探究在专家撰写的任务上进行强化学习（RL）能在多大程度上提升模型完成此类工作的能力。我们对开源权重模型 Inkling 2 Small 进行后训练，共使用 3,874 个此类任务，为医疗、金融和法律各训练一个模型，为税务和会计训练一个模型，奖励由每个任务的专家评分标准计算得出。在 Dayjob（Surge 推出的长篇职场任务基准）上，一次尝试若满足其任务标准的至少 95%（在法律领域还需通过虚假陈述检查）即视为通过。通过率在医疗领域从 10.1% 提升至 37.2%，金融领域从 14.0% 提升至 24.8%，法律领域从 2.0% 提升至 11.0%，税务领域从 1.2% 提升至 6.4%，会计领域的提升较小且确定性较低（3.6% 至 6.0%）。测试中的工具、时限和标准评判均与训练时不同。在医疗领域，训练使……（摘要在此处截断）

    arXiv:2612.49801v1 Announce Type: new  Abstract: Professional work often turns on a detail that the request does not mention, such as a line in a patient's chart that makes a routine discharge unsafe. We ask how far reinforcement learning (RL) on expert-written tasks improves a model at such work. We post-train Inkling 2 Small, an open-weight model, on 3,874 such tasks, one model each for healthcare, finance, and law and one for tax and accounting, with the reward computed from each task's expert rubric. On Dayjob, Surge's benchmark of long workplace assignments, an attempt passes if it meets at least 95% of its task's criteria and, in law, also survives a check for false statements. The pass rate rises from 10.1% to 37.2% in healthcare, from 14.0% to 24.8% in finance, from 2.0% to 11.0% in law, and from 1.2% to 6.4% in tax, with a smaller and less certain gain in accounting (3.6% to 6.0%). Tools, time limit, and criterion judge all differ from training. In healthcare, training closes 
    
[^186]: 回放提升：在共同冲击下学习更新预测

    Replay Boosting: Learning to Update Forecasts under Shared Shocks

    [https://arxiv.org/abs/2612.49791](https://arxiv.org/abs/2612.49791)

    该论文提出“回放提升”方法，通过掩蔽历史结果学习协方差滤波器的误差并将其与表格基础模型结合，在共同冲击下的预测更新任务中相比TabICLv2和TabPFN-3.5分别降低4.4%和3.6%的汇总归一化平方误差。

    

    当结果在不同时间到达时，我们需要多少历史数据才能从首次报告中学习？对于具有共同周期格拉姆矩阵的线性更新，我们以等价数据周期数来表达起始规则的价值，并在对齐高斯冲击下给出了相差一个常数因子的匹配极小极大界。回放提升从协方差滤波器出发，通过掩蔽历史结果来学习其误差，并在周期临近时将该修正与表格基础模型相结合。在仅有20个训练周期的18个面板上，滤波器和回放树单独使用时比TabICLv2多产生5.6%的平方误差，比TabPFN-3.5多产生8.2%的平方误差，这促使我们将这些模型作为组件使用。在跨越八个领域的28个独立留出面板上，回放提升在每次配对比较中使用相同的基础模型预测，将汇总归一化平方误差相对于TabICLv2降低了4.4%，相对于TabPFN-3.5降低了3.6%。增益最高可达6.7%和5.6%。

    arXiv:2612.49791v1 Announce Type: new  Abstract: When outcomes arrive at different times, how much history do we need to learn from the first reports? For linear updates with a common period Gram matrix, we express the value of a starting rule in equivalent periods of data and give a matching minimax bound up to a constant under aligned Gaussian shocks. Replay boosting starts from a covariance filter, learns its errors by masking historical outcomes, and combines the correction with a tabular foundation model as periods close. On 18 panels with only 20 training periods, the filter and replay trees alone incur 5.6% more squared error than TabICLv2 and 8.2% more than TabPFN-3.5, motivating the use of these models as components. On 28 separate held-out panels across eight fields, replay boosting reduces pooled normalized squared error by 4.4% relative to TabICLv2 and 3.6% relative to TabPFN-3.5, using the same foundation predictions in each paired comparison. The gains reach 6.7% and 5.6%
    
[^187]: 压缩后的AI安全防护模型漏掉了什么？量化后丢失的检测数量统计

    What Does a Compressed AI Safeguard Miss? Counting the Detections Lost After Quantization

    [https://arxiv.org/abs/2612.49790](https://arxiv.org/abs/2612.49790)

    量化压缩的AI安全防护模型虽然在总体平均分数上几乎与原版无异，但实际上会漏检大量原版能识别的不安全请求（4位版本漏检率达4.2%），而这种检测损失在公开发布的聚合指标中完全无法体现。

    

    安全防护模型是用于标记AI系统中不安全请求的模型。为了节省内存和成本，这些模型通常被量化版本所替代，量化版本使用更少的比特来存储数值。新版本可能具有几乎相同的平均分数，却仍会漏掉旧版本能够捕获的不安全请求。我们研究了这种方式会丢失多少检测结果，以及公开发布的总体指标能否反映这一点。对于Llama Guard 4 12B的两个量化版本，其在39个任务上公布的分数平均保持了原始F1分数的99%以上。然而，根据这些总体指标推算，4位量化版本可能新漏掉单个任务中1%到27%不等的不安全提示。因此，我们在全部99,531个提示上运行了原始版本和两个量化版本，并保留了每一对决策结果。4位版本漏掉了原始版本捕获的27,688个不安全提示中的1,150个（4.2%），同时新捕获了另外414个；8位版本漏掉了626个（2.3%），同时新捕获了342个。超过1%的不安……

    arXiv:2612.49790v1 Announce Type: new  Abstract: Safeguards are models that flag unsafe requests to an AI system. To save memory and cost, they are often replaced by quantized versions, which store their numbers with fewer bits. The new version can have almost the same average score and still miss unsafe requests that the old one caught. We ask how many detections are lost in this way, and whether published totals can show it. For two quantized versions of Llama Guard 4 12B, the published scores on 39 tasks keep more than 99% of the original F1 on average. Yet with these totals the four-bit version could newly miss anywhere from 1% to 27% of the unsafe prompts of an average task. We therefore ran the original and both versions on all 99,531 prompts and kept every pair of decisions. The four-bit version misses 1,150 of the 27,688 unsafe prompts that the original caught (4.2%) and catches 414 others. The eight-bit version misses 626 (2.3%) and catches 342 others. More than 1% of the unsa
    
[^188]: 当更多实体不等于更多数据：面向噪声横截面数据的共享惊异回归

    When More Entities Are Not More Data: Shared-Surprise Regression for Noisy Cross-Sections

    [https://arxiv.org/abs/2612.49787](https://arxiv.org/abs/2612.49787)

    论文提出共享惊异回归（SSR）方法，证明了在噪声横截面数据中额外实体的价值递减（极小极大误差与有效步数 TN/(N+N*) 成反比），并通过编码器与高斯过程回归相结合，在十一国的股票评估中超越了六个竞争方法中的最强者。

    

    更宽的横截面能告诉我们多少关于下一个横截面的信息？股票、传感器和商店可能共享某种冲击，而这种冲击会改变哪些特征能够预测其结果。在一个平衡的线性高斯模型中，估计响应映射的极小极大平方误差与有效步数 $TN/(N+N^{*})$ 成反比，其中 $T$ 表示步数，$N$ 表示每步的实体数量，$N^{*}$ 是噪声方差比率。因此，额外实体具有递减的价值。在一项探索性的股票实验中，该比率的代理变量比观测数量更能拟合秩相关的学习曲线。我们提出了共享惊异回归（SSR）。一种分割样本的目标函数训练编码器识别哪些特征携带响应，高斯过程回归则预测该响应如何随步骤变化。在为评估保留的十一个国家中，SSR 达到了 0.0902 的平均日秩相关系数，而六个测试的竞争方法中最强者仅为 0.0851。

    arXiv:2612.49787v1 Announce Type: new  Abstract: How much does a wider cross-section tell us about the next one? Stocks, sensors and shops can share a shock that changes which features predict their outcomes. In a balanced linear Gaussian model, the minimax squared error for estimating the response map is inversely proportional to the effective step count $TN/(N+N^{*})$, where $T$ counts steps, $N$ counts entities per step and $N^{*}$ is a noise variance ratio. Additional entities thus have diminishing value. In an exploratory stock experiment, a proxy for this ratio fits learning curves for rank correlation better than the observation count. We propose shared-surprise regression (SSR). A split-sample objective teaches an encoder which features carry a response. Gaussian process regression predicts how that response varies across steps. Across eleven countries reserved for evaluation, SSR reached a mean daily rank correlation of .0902 against .0851 for the strongest of six tested rival
    
[^189]: Transformer如何表示层次结构：一种局部到全局的机制

    How Transformers Represent Hierarchies: A Local-to-Global Mechanism

    [https://arxiv.org/abs/2612.49786](https://arxiv.org/abs/2612.49786)

    该论文揭示了Transformer通过逐层的“局部到全局”机制来表示潜在的层次结构——早期层积累局部模式，后续层将其聚合为紧凑摘要用于下一词元预测。

    

    基于自回归Transformer的大型语言模型在下一词元预测任务中表现出色，但其内部计算如何捕捉语言中普遍存在的潜在层次依赖关系仍不清楚。我们在基于概率上下文无关文法（PCFG）的受控形式语言环境中研究这一问题，其中序列由潜在的层次化过程生成。实验表明，标准的自回归Transformer经过训练后能够准确匹配文法所诱导的下一词元分布。通过探测分析，我们发现Transformer的隐藏状态包含经典解析算法所使用的信息。此外，这些信息通过逐层的渐进方式涌现，揭示了一种局部到全局的机制：早期层积累局部模式，而后续层将这些模式聚合为用于下一词元预测的紧凑摘要。作为这些实证发现的补充，我们提供了显式的构造性证明……

    arXiv:2612.49786v1 Announce Type: cross  Abstract: Large language models built on autoregressive Transformers excel at next-token prediction, but it is unclear how their internal computations capture the latent hierarchical dependencies that often underlie language. We study this question in a controlled formal-language setting based on probabilistic context-free grammars (PCFGs), where sequences are generated by a latent hierarchical process. Empirically, standard autoregressive Transformers can be trained to accurately match the grammar-induced next-token distribution. Using probing analyses, we find that Transformer hidden states contain information used by classical parsing algorithms. Moreover, this information emerges through a layer-wise progression, revealing a local-to-global mechanism: early layers accumulate local patterns, while later layers aggregate them into a compact summary for next-token prediction. Complementing these empirical findings, we provide an explicit constr
    
[^190]: 迈向知识引导的动力学推断：通过耦合最优传输将谱系知识融入单细胞动力学建模

    Toward knowledge-informed dynamics inference: Incorporating lineage knowledge into single-cell dynamics modeling via coupled optimal transport

    [https://arxiv.org/abs/2612.49772](https://arxiv.org/abs/2612.49772)

    提出了耦合最优传输流匹配框架（COT-FM），通过共享形变场将谱系条形码的先验对应知识融入单细胞动态最优传输建模，实现了理论上的静态-动态等价性以及高效的无需仿真的流匹配算法。

    

    动态最优传输（OT）为从离散时间点观测的快照中重建连续时间细胞动力学提供了一个有原则的框架。然而，现有的大多数动态OT方法都是针对完全未配对的数据设计的，无法方便地纳入由谱系条形码提供的先验对应知识。相反，利用此类知识的基于OT的方法大多是静态的，使得有原则的连续时间重建尚未得到充分探索。为了弥合这一差距，我们提出了耦合OT流匹配（COT-FM），这是一个通过共享形变场编码部分对应知识的框架，用以指导传输耦合和连续时间动力学。在理论方面，我们发展了COT的动态表述，并建立了其静态-动态等价性。在算法方面，我们推导出一种高效且无需仿真的流匹配方法来学习动态COT流。实验表明，COT-FM……

    arXiv:2612.49772v1 Announce Type: new  Abstract: Dynamic optimal transport (OT) provides a principled framework for reconstructing continuous time cellular dynamics from snapshots observed at discrete time points. However, most existing dynamic OT methods are designed for fully unpaired data and do not readily incorporate prior correspondences knowledge provided by lineage barcodes. Conversely, OT-based methods that exploit such knowledge are largely static, leaving principled continuous time reconstruction underexplored. To bridge this gap, we introduce Coupled OT Flow Matching (COT-FM), a framework that encodes partial correspondence knowledge through a shared deformation field to guide both transport couplings and continuous time dynamics. Theoretically, we develop a dynamic formulation of COT and establish its static-dynamic equivalence. Algorithmically, we derive an efficient, simulation-free flow matching method for learning dynamic COT flows. Experiments demonstrate that COT-FM 
    
[^191]: 为多种语言选择AI安全防护：微小的分数变化如何改变选择

    Choosing an AI Safeguard for Many Languages: How Small Score Changes Can Change the Choice

    [https://arxiv.org/abs/2612.49767](https://arxiv.org/abs/2612.49767)

    该论文推导出一种精确检验方法，用于量化使基于极小极大遗憾准则的AI安全防护模型选择发生改变所需的最小分数变化，并通过四项已发表评估和UbuntuGuard非洲语言基准实验证明，此类模型选择可能是脆弱的。

    

    公司通常希望用一个安全防护模型（即标记不安全内容的模型）来服务多种语言的用户，但通常没有单一模型在每种语言上都是最优的。一个合理的规则是选择与最优可用模型之间最大差距最小的模型，这被称为“极小极大遗憾”（minimax regret）准则。我们探究了这一选择有多容易发生改变。我们推导出一个精确检验方法，用于计算使另一个模型能够与当前选择并列所需的最小分数变化，并将其应用于四项已发表的评估。某些选择是脆弱的：在一张表中，每个分数仅需变化0.05分就足以改变选择。当添加或删除一个未被选择的模型、一种语言或一个规模限制时，选择也可能改变。随后，我们在非洲语言基准UbuntuGuard的全部7,063个公开测试项上运行了九个参数量高达200亿的模型。四项已发表的选择中有三项保持不变，第四项在近乎平局的情况下发生了改变，且更换提示词也可能改变选择。常用的F1分数掩盖了误报……

    arXiv:2612.49767v1 Announce Type: new  Abstract: Companies often want one safeguard, a model that flags unsafe content, to serve users in many languages. No single model is usually best in every language. One sensible rule is to pick the model whose largest shortfall from the best available model is smallest, known as minimax regret. We ask how easily that pick changes. We derive an exact test for the smallest score change that lets another model tie the pick, and we apply it to four published evaluations. Some picks are fragile. In one table, a change of 0.05 points in each score is enough. The pick can also change when a model that nobody chose, a language or a size limit is added or removed. We then ran nine models with up to 20 billion parameters on all 7,063 public test items of UbuntuGuard, a benchmark for African languages. Three of four published picks held. The fourth changed in a near tie, and changing the prompt could also change the pick. The usual score, F1, hid false alar
    
[^192]: 面向可解释人工智能的Copula方法——从场景特定敏感性到基于分布的可解释性

    Copulas for Explainable AI -- From Scenario-Specific Sensitivity to Distribution-Based Explainability

    [https://arxiv.org/abs/2612.49757](https://arxiv.org/abs/2612.49757)

    该论文提出了一种基于Copula刻画冻结模型联合输入-输出分布的模型无关全局可解释性框架，在估计一次后即可反复执行场景特定的解释查询而无需重新调用原模型，并从理论上揭示了传统敏感性指标的不足。

    

    理解相互依赖的输入变量的同时变化如何影响人工智能系统的行为，仍然是可解释人工智能（XAI）中的一个核心挑战。本文提出了一个基于Copula表示的模型无关全局可解释性框架，该Copula表示刻画了冻结预测模型的联合输入-输出分布。在从存档的输入-输出观测数据中估计得到该表示后，只要满足充分的统计覆盖和正则性条件，它就能支持重复的场景特定解释查询，而无需对原始模型进行额外评估。该框架能够分析孤立的和同时发生的输入变化、它们对输出分布的影响，以及由此导致的个体决策变化。我们从理论上证明，简化的输入-输出分布和传统的敏感性指标可能包含不充分的信息……

    arXiv:2612.49757v1 Announce Type: cross  Abstract: Understanding how simultaneous changes in dependent input variables affect the behaviour of artificial intelligence systems remains a central challenge in explainable artificial intelligence (XAI).   This paper proposes a model-agnostic framework for global explainability based on a copula representation of the joint input--output distribution of a frozen predictive model. Once estimated from archived input--output observations, this representation supports repeated scenario-specific explanation queries without requiring additional evaluations of the original model, subject to adequate statistical coverage and regularity conditions.   The framework enables the analysis of isolated and simultaneous input variations, their effects on output distributions, and the resulting changes in individual decisions. We demonstrate theoretically that reduced input--output distributions and conventional sensitivity indices may contain insufficient in
    
[^193]: 互补标签覆盖下的目标特定半监督学习

    Target-Specific Semi-Supervised Learning under Complementary Label Coverage

    [https://arxiv.org/abs/2612.49742](https://arxiv.org/abs/2612.49742)

    该论文针对多站点互补标签覆盖下的半监督学习建立了完整的识别理论与极小极大最优风险速率，刻画了标注与未标注样本的耦合结构，并揭示了方法适应性上的尖锐二分法。

    

    多站点预测模型常常面临互补标签覆盖问题，即每个站点的标注倾向在正测度区域上为零，而它们的并集却能覆盖部署时的支撑集。这种结构性零值使得单站点重要性加权方法失效，并阻碍了局部基线的外推。在一个一般的多站点部分线性模型中，我们建立了点识别性、尖锐的部分识别区间、纤维 TV=0 的极小极大下界，以及满秩的有效影响函数。在一个具有不均匀重叠度 (κ_j)、半径 (A, B) 和标量预测变量的双站点连续随机缺失实验中，极小极大超额风险的标度为 1/n + min{A²B², B²/(nκ_min) + A²/T + S_κ/(nT)}。该速率将最小重叠度 κ_min 与累积逆重叠度 S_κ 分离开来，后者将已标注样本与未标注样本耦合在一起。我们进一步揭示了一个尖锐的适应性二分法：未知的 (κ_j)…

    arXiv:2612.49742v1 Announce Type: cross  Abstract: Multi-site predictive models often face complementary label coverage, where each site's labeling propensity vanishes on positive-measure regions while their union covers deployment support. Such structural zeros disable single-site importance weighting and block local baseline extrapolation. In a general multi-site partially linear model, we establish point identification, sharp partial-identification intervals, a fiber $\mathrm{TV}=0$ minimax lower bound, and the full-rank efficient influence function. In a two-site continuous Missing-At-Random experiment with uneven overlap $(\kappa_j)_{j=1}^d$, radii $(A,B)$, and a scalar predictor, the minimax excess risk scales as $1/n + \min\{A^2B^2, B^2/(n\kappa_{\min}) + A^2/T + S_\kappa/(nT)\}$. This rate separates $\kappa_{\min}$ from the cumulative inverse overlap $S_\kappa$, which couples labeled and unlabeled samples. We further uncover a sharp adaptation dichotomy: unknown $(\kappa_j)_{j=
    
[^194]: 面向长时程目标条件强化学习的中间目标知情评分器

    Intermediate-Goal-Informed Scorer for Long-Horizon Goal-Conditioned RL

    [https://arxiv.org/abs/2612.49737](https://arxiv.org/abs/2612.49737)

    本文提出中间目标知情评分器（IGIS），通过利用中间目标信息学习更具区分性的动作评分表示，解决了长时程目标条件强化学习中难以可靠区分哪些原始动作对遥远目标有用的问题，同时避免了分层方法的额外复杂性。

    

    长时程目标条件强化学习面临一个核心挑战：如何可靠地区分哪些原始动作对遥远目标是有用的。随着目标变得更加遥远，动作之间的差异相对于估计噪声可能变得微弱，使得原始动作的区分变得愈发困难。以往的研究主要通过两类方法来应对这一挑战：一类是使用中间目标的分层方法，另一类是学习长时程价值或目标达成关系的扁平方法。然而，分层方法会引入额外的复杂性，而扁平方法中准确的长时程估计并不一定能保证对原始动作的有效区分。为解决这一挑战，我们提出了中间目标知情评分器（IGIS），它学习一种更具区分性的表示来对原始动作进行评分。IGIS 从状态-动作和状态-目标表示构建目标条件动作评分器……

    arXiv:2612.49737v1 Announce Type: cross  Abstract: Long-horizon goal-conditioned reinforcement learning faces a central challenge in reliably distinguishing which primitive actions are useful for distant goals. As the goal becomes more distant, action-dependent differences can become weak relative to estimation noise, making primitive-action discrimination increasingly difficult. Prior work has addressed this challenge through hierarchical methods using intermediate goals and flat methods learning long-horizon values or goal-reaching relations. However, hierarchical methods introduce additional complexity, while accurate long-horizon estimation in flat methods does not necessarily ensure effective primitive-action discrimination. To address this challenge, we propose the Intermediate-Goal-Informed Scorer (IGIS), which learns a more discriminative representation for primitive-action scoring. IGIS constructs a goal-conditioned action scorer from state-action and state-goal representation
    
[^195]: 从自然驾驶日志预测跟车动力学

    Forecasting Car-Following Dynamics from Naturalistic Driving Logs

    [https://arxiv.org/abs/2612.49710](https://arxiv.org/abs/2612.49710)

    该论文提出K-FB模型，通过分别编码自车、前车和车道数据流、跨流消息交换预测纵向作用力，并结合精确运动学方程与闭环状态反馈，实现了物理一致且更准确的跟车动力学预测。

    

    预测跟车动力学——即车辆速度与跟车距离在未来几秒内的演化——需要在捕获多速率车载信号的同时遵循基本运动物理规律。标准序列模型将自车、前车和车道数据流压平在一起，并独立预测未来状态，导致短时程跳跃和物理上不一致的轨迹。我们提出K-FB模型，它分别编码每个数据流，通过循环单元间的消息交换来预测纵向作用力，利用精确的运动学方程推进轨迹，并在每一步将预测状态反馈回去。在任何干预或脱离之前的原始观测时间点进行评分，消融实验分离出两个互补的增益：数据流分组耦合在开环3秒内已经比容量匹配的单体GRU高出+7.3技能点，而闭环状态反馈将开环积分漂移（-3.2点）转化为+6.3点的增益。

    arXiv:2612.49710v1 Announce Type: new  Abstract: Forecasting car-following dynamics, how a car's speed and following distance evolve over the next few seconds, requires capturing multi-rate onboard signals while respecting basic motion physics. Standard sequence models flatten ego, lead, and lane streams together and predict future states independently, leading to short-horizon jumps and physically inconsistent trajectories. We propose K-FB, which encodes each stream separately, exchanges messages across recurrent cells to predict longitudinal forcing, advances the trajectory via exact kinematic equations, and feeds the predicted state back at every step. Scored at raw observation times before any intervention or disengagement, ablations separate two complementary gains: stream-grouped coupling already beats a capacity-matched monolithic GRU by +7.3 skill points over 3 s in open loop, while closed-loop state feedback turns open-loop integration drift (-3.2 points) into a +6.3-point gai
    
[^196]: RoGE：在变化世界中基准测试机器人适应能力

    RoGE: Benchmarking Robot Adaptation in a Changing World

    [https://arxiv.org/abs/2612.49708](https://arxiv.org/abs/2612.49708)

    该论文提出了RoGE，一个系统级基准测试，通过将原始目标、修订目标与不同环境条件交叉组合，系统评估机器人在任务执行中面对目标与环境同时变化时的适应与决策能力。

    

    机器人学的一个长期目标是开发能够在复杂且不断变化的世界中自主运行的智能系统。随着任务的展开，用户可能会修改他们的指令，使得先前完成的工作变得不再必要，同时物理环境的变化可能促进或阻碍任务进展。我们认为，机器人智能的一个标志是能够解释这些变化，并决定哪些行动应当保留、修改或放弃。越来越多的基准测试开始在变化的条件下评估机器人，但很少有基准系统地考察任务执行过程中目标变化与环境变化之间的相互作用。为了填补这一空白，我们提出了RoGE（Robot Adaptation to Changing Goals and Environments，机器人对变化目标与环境的适应），这是一个全面的系统级基准测试。从每个机器人自身执行的共享前缀出发，我们将原始目标与修订后的目标同不同的环境条件进行交叉组合，以评估机器人的目标理解能力、环境感知能力以及目标与环境……

    arXiv:2612.49708v1 Announce Type: cross  Abstract: A longstanding goal of robotics is to develop intelligent systems that operate autonomously in a complex and ever-changing world. As a task unfolds, users may revise their instructions, rendering previously completed work unnecessary, while changes in the physical environment may help or hinder progress. We argue that a hallmark of robotic intelligence is the ability to interpret these changes and determine which actions to preserve, revise, or abandon. Benchmarks increasingly evaluate robots under changing conditions, yet few systematically examine how goals and environmental changes interact during execution. To bridge this gap, we introduce RoGE (Robot Adaptation to Changing Goals and Environments), a comprehensive system-level benchmark. From a shared prefix of each robot's own execution, we cross original and revised goals with different environmental conditions to assess goal understanding, environmental awareness, and goal-envir
    
[^197]: 两个直方图可以匹敌完整的自适应日志

    Two Histograms Can Match a Full Adaptive Log

    [https://arxiv.org/abs/2612.49703](https://arxiv.org/abs/2612.49703)

    该论文证明对于树上的路径查询，只需将日志按时间分割为早期和晚期两个直方图即可达到完全排序自适应日志的全部精度（最坏误差1/2），并通过隐藏在随机排序记录中的误差刻画了实现一致性的代价。

    

    对于树上的路径查询，一次时间分割就能保留完全排序日志的全部精度。我们观察自适应系统所选择的项。分析者可以在选择一个类别之前先检查日志，并询问系统平均分配给该类别的概率是多少。我们测量跨类别的期望最大误差，并要求在独立同分布数据上具有均匀一致性。在无限制自适应采样下的路径上，若使用分离的早期与晚期计数，最优的极限最坏情况误差为 $1/2$；将两者合并则会使误差加倍至 $1$。早期样本缩小了可能的路径范围，而后期计数则揭示剩余路径之间不一致的频率。我们通过可能隐藏在随机排序记录中的误差来刻画一致性的代价。对于VC维为2的一类查询，即使拥有完整排序，最优误差仍为 $3/4$。

    arXiv:2612.49703v1 Announce Type: new  Abstract: For path queries on a tree, one time split can preserve all the accuracy of a fully ordered log. We observe the items chosen by an adaptive system. An analyst may inspect the log before choosing a category and asking how much probability the system assigned to it on average. We measure the expected largest error across categories and require uniform consistency on independent, identically distributed data. On paths under unrestricted adaptive sampling, the optimal limiting worst-case error is $1/2$ with separate early and late counts. Merging them doubles it to $1$. The early sample narrows the possible routes. Later counts reveal how often the remaining routes disagree. We characterize the price of consistency through the errors that can hide in a randomly ordered record. For one query class of VC dimension two, even full order leaves optimal error $3/4$.
    
[^198]: 当成员查询匹配编码的代价时

    When Membership Queries Match the Cost of Coding

    [https://arxiv.org/abs/2612.49698](https://arxiv.org/abs/2612.49698)

    该论文证明了有界星数是使成员查询学习达到前缀码编码基准（仅差可加常数）的充分必要条件，并刻画了星数受限时最优最坏情况查询深度为 ⌊t/2⌋log₂ d + O_t(1)。

    

    前缀码可以用至多 ⌈log₂(1/p_x)⌉ 个二进制问题识别出先验概率为 p_x 的目标。而通过询问标签进行学习的学习者，即使面对 p_x = 0.99 的目标也可能花费任意多的查询次数。我们证明了有界的星数是在每个有限池上将这一差距缩小至可加常数的充分必要条件。星数 t 统计的是一个目标在子池上能够迫使我们核查多少个标签，每次核查都通过与该目标仅在此处不同的对立假设进行。对于每个先验分布，我们构建了一棵树，它能同时针对所有目标，在仅依赖于 t 的常数范围内达到编码基准。我们采用反向规划的方式，仅当删除某个测试会给某目标造成歧义时才对该目标计费。当 t 固定时，在星数至多为 t 的条件下，d 个样例上的最大最优最坏情况深度为 ⌊t/2⌋log₂ d + O_t(1)。

    arXiv:2612.49698v1 Announce Type: new  Abstract: A prefix code identifies a target of prior probability $p_x$ with at most $\lceil\log_2(1/p_x)\rceil$ binary questions. A learner asking for labels can spend arbitrarily many queries even when $p_x=0.99$. We prove that a bounded star number is necessary and sufficient to close this gap to an additive constant on every finite pool. The star number $t$ counts how many labels one target can force us to check on a subpool, each through a rival that differs only there. For every prior we build one tree that meets the coding benchmark up to a constant depending only on $t$, simultaneously for all targets. We plan backwards, charging each target only when deleting a test creates ambiguity for it. For fixed $t$, the largest optimal worst-case depth on $d$ examples at star number at most $t$ is $\lfloor t/2\rfloor\log_2 d+O_t(1)$.
    
[^199]: 有效的气候模拟支撑基于人工智能的ENSO预测

    Effective climate simulations underpin AI-based ENSO prediction

    [https://arxiv.org/abs/2612.49687](https://arxiv.org/abs/2612.49687)

    该研究开发了一种观测约束框架，将预报相关知识归因到单个气候模拟，发现仅用贡献最高的三个模拟训练的神经网络即可达到使用全部21个模拟档案的ENSO预报技巧。

    

    人工智能气候预测模型日益依赖于大规模的气候模拟数据档案，其隐含假设是训练数据越多，预报效果就越好。然而，档案的规模本身并不能决定有多少与预报相关的信息能够迁移到观测气候系统中。本研究针对厄尔尼诺-南方涛动（ENSO）预测问题，开发了一个以观测为约束的框架，能够将预报相关知识归因到单个气候模拟上。将该框架应用于一个包含21个模拟的多模式档案后，研究发现预测知识的分布高度不均。仅使用贡献最高的三个模拟训练的神经网络，就能恢复整个档案的预报技巧，包括在跨越北半球春季可预报性障碍的长预报时效上的表现。相比之下，同等规模的低贡献子集的表现则明显更差，而移除……

    arXiv:2612.49687v1 Announce Type: cross  Abstract: Artificial intelligence models for climate prediction increasingly rely on large archives of climate simulations, implicitly assuming that more training data yield better forecasts. Yet archive size alone does not determine how much forecast-relevant information can be transferred to the observed climate system. Here, we address this problem for El Ni\~no-Southern Oscillation (ENSO) prediction by developing an observation-constrained framework that attributes forecast-relevant knowledge to individual climate simulations. Applied to a 21-simulation multi-model archive, the framework reveals a highly uneven distribution of predictive knowledge. Neural networks trained using only the three highest-contribution simulations can recover the forecast skill of the full archive, including at long lead times across the boreal spring predictability barrier. In contrast, equally sized low-contribution subsets perform substantially worse, and remov
    
[^200]: 面向可核查遥测异常解释的小语言模型与复制脚本的等产出量比较

    Matched-Yield Comparisons of Small Language Models and Copy Scripts for Checkable Telemetry Anomaly Explanations

    [https://arxiv.org/abs/2612.49682](https://arxiv.org/abs/2612.49682)

    本文通过等产出量的事后对比系统评估了小型语言模型与简单复制脚本在生成带引用、可核查的航天器遥测异常解释上的能力，发现只有微调后的 7B 模型能在固定评分器上小幅超越普通复制脚本，并在匹配产出量条件下全面领先较弱的对照方法 K=4。

    

    一个把检测器的证据表复制为带引用声明的脚本，能否像语言模型一样出色地描述航天器遥测异常？在一个重建的包含300个事件的测试集划分上，我们比较了经过提示工程和微调的 Qwen2.5 3B 与 7B 模型，以及普通版和过滤版复制脚本。在 oracle 检测器和鲁棒 z 检测器下的完整输出设定中，经提示的模型和微调后的 3B 模型落后于普通复制脚本；微调后的 7B 模型在固定评分器上领先于它（在 oracle 检测器下领先 0.028，相当于一次重训练带来的偏移幅度），相对 K=4 则没有可检测到的严格评分器优势，并且落后于一个符号规则变体。在事后匹配产出量的条件下，微调后的 7B 模型在 oracle 检测器和鲁棒 z 检测器下的每一种排序器配对中都领先于此产出量下较弱的对照方法 K=4（最佳排序器、按事件计、产出量不相等时的结果分别为：0.081 [0.057, 0.104] 和 0.059 [0.032, 0.088]）。相对于普通复制脚本，最佳排序器给出了名义上的、未经调整的严格评分器……（原文摘要在此处截断）

    arXiv:2612.49682v1 Announce Type: new  Abstract: Can a script that copies a detector's evidence table into cited claims describe a spacecraft telemetry anomaly as well as a language model? On a rebuilt 300-event test split, we compare prompted and fine-tuned Qwen2.5 3B and 7B models with plain and filtered copy scripts. At full output under the oracle and robust z detectors, the prompted models and the fine-tuned 3B model trail the plain script; the fine-tuned 7B model is ahead of it on the fixed scorer (by 0.028 under the oracle detector, comparable to a retraining shift), has no detectable strict-scorer lead over K=4, and trails a sign-rule variant. At matched yield (post hoc), the fine-tuned 7B model leads K=4, the weaker comparator at this yield, in every ranker pairing under the oracle and robust z detectors (best rankers, per event, not equal yield: 0.081 [0.057, 0.104] and 0.059 [0.032, 0.088]). Against the plain script, the best rankers give a nominal, unadjusted strict-scorer 
    
[^201]: 模型需要“学历”：让小型医学语言模型在上岗前先学习岗位技能

    Models Need Degrees: Teaching a Small Medical Language Model a Job's Skills Before the Job

    [https://arxiv.org/abs/2612.49664](https://arxiv.org/abs/2612.49664)

    本研究提出“先修技能课程”方法，即在用医生标注数据微调小型医学语言模型执行临床试验结果判读任务前，先训练其掌握相关技能，使宏F1从80.6提升至89.5并显著优于填空式预训练，但直接练习任务本身的微调效果更佳（91.8）。

    

    在小语言模型学习一项工作之前，先教它这项工作所需的技能是否有帮助？我们在一项真实工作中检验了这一问题：阅读临床试验摘要，判断与疗法B相比，疗法A是否使某项结果上升、下降或无明显差异。我们在相同的试验摘要上比较了四种“先修课程”，各课程使用相同数量的样本和训练步数。在需要标注的课程中，标签由更大的模型生成，唯独关于p值的课程由代码进行标注。随后，每个版本都在相同的50道或250道由医生回答的问题上进行训练。在2,088道锁定测试题和250位医生的标注下，学习五种技能的课程取得89.5的宏平均F1分数，而没有任何先修课程的版本仅为80.6（提升8.9分，95%置信区间为6.9至11.0），对同一文本进行填空式预训练的版本为82.0（提升7.5分，95%置信区间为6.0至9.1）。而直接练习该工作本身（即用任务数据训练）得分达91.8，在全部10次重复实验中均领先于技能课程2.2分。

    arXiv:2612.49664v1 Announce Type: new  Abstract: Before a small language model learns a job, does it help to teach it the job's skills first? We test this on one real job: reading the summary of a clinical trial and deciding whether, compared with treatment B, treatment A made a result go up, go down, or make no clear difference. We compare four kinds of first lessons on the same trial summaries, with equal numbers of examples and training steps. Where lessons need labels, a larger model wrote them, except for one lesson on p-values that code labelled. Every version then trains on the same 50 or 250 questions answered by medical doctors. On 2,088 locked questions and with 250 doctors' labels, lessons in five skills score 89.5 macro F1, against 80.6 with no first lessons (a gain of 8.9 points, 95% interval 6.9 to 11.0) and 82.0 with fill-in-the-blank on the same text (7.5 points, 6.0 to 9.1). Practising the job itself scores 91.8. It is ahead of the skills in all 10 repeats, by 2.2 poin
    
[^202]: 基础模型后训练的耦合图理论：组合、自训练与推理

    A Coupled-Graph Theory of Foundation-Model Post-Training: Composition, Self-Training, and Inference

    [https://arxiv.org/abs/2612.49660](https://arxiv.org/abs/2612.49660)

    本文提出一种耦合图理论，将后训练系统的参数、数据、激活干预和推理配置统一表示为图上的干预操作，从而对微调组合的顺序效应、自训练的分布演化和推理行为给出定量的数学刻画。

    

    两个微调阶段的先后顺序可以改变模型的预测。当模型生成自己的训练数据时，每一次更新也会改变驱动下一次更新的分布。我们在一个图中表示这些依赖关系，该图上的干预操作可以读取和写入已部署系统的四个组件：参数、数据、激活干预和推理配置。我们利用这种表示来分析组合、自训练和推理。对于两个较短的训练阶段，李括号决定了顺序颠倒时logits的主要变化。在线性化平方损失机制且存在共同插值解的情况下，我们推导出每个训练时间跨度上的顺序差距，并通过跨任务切向核来表达遗忘。在精确模仿条件下，重复过滤通过接受概率的逐次幂对基础分布进行重新加权。我们限定了稀有输出在概率上能够增长的上限，并区分了……

    arXiv:2612.49660v1 Announce Type: cross  Abstract: The order of two fine-tuning stages can change a model's predictions. When a model generates its own training data, each update also changes the distribution that drives the next one. We represent these dependencies in a graph whose interventions read and write four components of a deployed system: parameters, data, activation interventions, and inference configuration. We use this representation to analyse composition, self-training, and inference. For two short training stages, a Lie bracket determines the leading change in logits under order reversal. In the linearised squared-loss regime with a common interpolating solution, we derive the order gap at every training horizon and express forgetting through the cross-task tangent kernel. Under exact imitation, repeated filtering reweights the base distribution by successive powers of the acceptance probability. We bound how much a rare output can gain in probability and distinguish th
    
[^203]: 关于基于机器学习的全波形反演中不确定性的意义

    On the Meaning of Uncertainty in Machine-Learning-Based Full-Waveform Inversion

    [https://arxiv.org/abs/2612.49659](https://arxiv.org/abs/2612.49659)

    该研究系统比较了MC dropout、深度集成、条件归一化流及其集成四种机器学习不确定性量化方法在二维声波全波形反演中的表现，发现它们重构精度相近，并成功将认知不确定性与观测噪声及反演非唯一性引起的偶然不确定性区分开来。

    

    全波形反演（FWI）中的不确定性来源于多个方面，并影响地下能源和环境应用中的决策。机器学习（ML）的进展使得能够实现兼具灵活性与快速预测的不确定性量化（UQ）方法。然而，不同的机器学习方法如何表示全波形反演中的不确定性来源仍缺乏充分理解，这限制了有意义的方法比较及其估计结果在地下解释中的应用。本研究在基于学习的二维声波全波形反演中考察了蒙特卡洛（MC）dropout、深度集成、条件归一化流（cNF）以及 cNF 集成四种方法。这些方法取得了相似的重构精度，与多尺度全波形反演相当。该分析区分了关于所学逆关系的认知不确定性与由观测噪声和反演非唯一性引起的偶然变异性。对于点估计网络，MC dropout 和深度集成……

    arXiv:2612.49659v1 Announce Type: cross  Abstract: Uncertainty in full-waveform inversion (FWI) arises from multiple sources and affects decisions in subsurface energy and environmental applications. Advances in machine learning (ML) have enabled flexible approaches to uncertainty quantification (UQ) with rapid prediction. However, how different ML methods represent uncertainty sources in FWI remains insufficiently understood, limiting meaningful comparison and the use of their estimates in subsurface interpretation. This study investigates Monte Carlo (MC) dropout, deep ensembles, a conditional normalizing flow (cNF), and a cNF ensemble in learned two-dimensional acoustic FWI. The methods achieved similar reconstruction accuracy, comparable to multi-scale FWI. The analysis distinguishes epistemic uncertainty about the learned inverse relation from aleatoric variability associated with observation noise and inversion non-uniqueness. For point-estimate networks, MC dropout and deep ense
    
[^204]: 教师模型有多少得以留存？从XLS-R蒸馏反欺骗能力时学生模型容量与迁移数据的作用

    How Much of the Teacher Survives? Student Capacity and Transfer Data in Distilling Anti-Spoofing Capability from XLS-R

    [https://arxiv.org/abs/2612.49651](https://arxiv.org/abs/2612.49651)

    该论文通过从冻结的XLS-R 1B教师模型向不同规模学生模型进行任务无关的知识蒸馏，发现学生模型容量（而非迁移语音数据量）是决定反欺骗能力蒸馏效果的主导因素，参数量从47M增至315M可将与教师的平均EER差距从4.6个百分点缩小至2.1个百分点，而二十倍的迁移数据最多仅带来1.2个百分点的变化。

    

    大型自监督语音模型学习到的通用表示，尽管从未在伪造音频上进行过训练，却能够支持强大的音频深度伪造检测。然而，这种反欺骗能力有多少能够被蒸馏到显著更小的模型中，目前尚不清楚。我们通过从一个冻结的XLS-R 1B教师模型向五个受控的XLS-R风格学生模型（参数量从25M到315M）进行任务无关的表示知识蒸馏来研究这一问题，并在固定的教师监督预算下，将独立迁移语音的数量从50小时变化到978小时。通过在五个反欺骗基准测试上使用相同的冻结线性探针测量学生与教师模型之间的EER差距，结果表明学生模型容量起主导作用：在此预算下，平均差距在47M到315M参数之间从4.6个百分点缩小至2.1个百分点，而二十倍的独立语音数据最多仅改变1.2个百分点。剩余差距依赖于具体的基准测试：最大的学生模型...

    arXiv:2612.49651v1 Announce Type: cross  Abstract: Large self-supervised speech models learn general-purpose representations that, although never trained on spoofed audio, support strong audio deepfake detection. It remains unclear how much of this anti-spoofing capability can be distilled into substantially smaller models. We study this question through task-agnostic representational knowledge distillation from a frozen XLS-R 1B teacher into five controlled XLS-R-style students of 25M to 315M parameters, varying the amount of unique transfer speech from 50 to 978 h under a fixed teacher-supervision budget. Measured as the EER gap to the teacher under an identical frozen linear probe on five anti-spoofing benchmarks, student capacity dominates: the mean gap shrinks from 4.6 to 2.1 percentage points between 47M and 315M parameters under this budget, while twentyfold more unique speech changes it by at most 1.2 points. The residual gap is benchmark-dependent: the largest student comes wi
    
[^205]: 多步预测中尾部覆盖的几何学

    The Geometry of Tail Coverage in Multi-Step Forecasting

    [https://arxiv.org/abs/2612.49647](https://arxiv.org/abs/2612.49647)

    本文提出尾部感知几何（TAG）方法，通过学习大误差集中的方向并为其单独拟合椭球，在维持相同覆盖率目标的同时，更高效地将预测区域体积分配给多步预测中的大误差尾部。

    

    一个预测区域可以达到其整体覆盖率目标，却可能漏掉所有具有较大预测误差的轨迹。在Argoverse数据集上，仅有0.56%的测试轨迹越过大小误差边界，但我们的共享形状基线（TAG-Fixed）却将其超过99.99%的预测体积分配在了该边界之外。尾部感知几何（Tail-Aware Geometry, TAG）学习大误差集中的方向，并针对这些方向拟合一个单独的椭球，对普通误差和大误差采用相同的覆盖率目标。由于TAG仅保留该椭球位于边界之外的部分，即使在校准秩相同的情况下，一个更小的椭球也可能产生更大的预测区域。借助投影边界，我们无需数值积分即可证明：在Drone数据集的一次拟合中，同一形状在一个秩上节省体积，而在下一个秩上却增加体积。在Argoverse上，TAG和TAG-Fixed通过了我们的主要检验，并在16个目标下覆盖了完全相同的测试路径。体积在十个目标上持平，而仅通过重塑形状……

    arXiv:2612.49647v1 Announce Type: new  Abstract: A prediction region can meet its overall coverage target yet miss every trajectory with a large forecast error. On Argoverse, only 0.56% of test trajectories cross the large-error boundary, but our shared-shape baseline (TAG-Fixed) allocates over 99.99% of its prediction volume beyond that boundary. Tail-Aware Geometry (TAG) learns the directions in which large errors concentrate and fits a separate ellipsoid to them, using the same coverage target for ordinary and large errors. Because TAG keeps only the part of this ellipsoid outside the boundary, a smaller ellipsoid can yield a larger prediction region even at the same calibration rank. Projection bounds let us prove, without numerical integration, that on one Drone fit the same shape saves volume at one rank and increases it at the next. On Argoverse, TAG and TAG-Fixed pass our primary checks and cover exactly the same test paths at 16 targets. Volumes tie at ten, and reshaping alone
    
[^206]: 当身份判别特征损害车辆检索时：无需目标标签的子空间校准

    When Identity-Discriminative Features Hurt Vehicle Retrieval:Subspace Calibration Without Target Labels

    [https://arxiv.org/abs/2612.49642](https://arxiv.org/abs/2612.49642)

    提出IDS-Net，一种无需目标站点身份标签的车辆检索校准方法，通过离线移除近邻间变化最大的方向并放大区分远距离图像的方向，解决了孤立有效的判别特征在组合时反而破坏检索排序的问题。

    

    一个在孤立情况下有助于区分车辆的特征，当与其他特征结合时，可能会将外观相似的车辆排在正确匹配之前。在新的摄像头站点，操作员通常缺乏诊断此类排序错误所需的车辆身份标签。拼接多个分支的输出会增加存储开销，而主成分分析（PCA）衡量的是整体变化，无法区分近邻之间的变化与远距离车辆之间的差异。我们提出IDS-Net，它利用目标站点的图像来校准冻结的车辆描述符，在拟合过程中不需要身份标签。离线阶段，IDS-Net根据互惠邻居的相互排名对其进行加权，并在可用时结合分支间的一致性；它移除这些邻居之间变化最大的四个方向，然后放大16个强调远距离图像之间差异相对于局部变化的方向。在线阶段，仅使用一个分支和（摘要截断）

    arXiv:2612.49642v1 Announce Type: cross  Abstract: A feature that helps distinguish vehicles in isolation can push a look-alike ahead of the correct match when combined with other features. At a new camera site, operators often lack the vehicle identity labels needed to diagnose such ranking errors. Concatenating multiple branch outputs increases storage, while principal component analysis (PCA) measures overall variation without distinguishing changes among close neighbors from differences between distant vehicles. We propose IDS-Net, which calibrates a frozen vehicle descriptor using images from the target site without requiring identity labels during fitting. Offline, IDS-Net weights reciprocal neighbors by their mutual ranks and, when available, agreement across branches. It removes four directions of greatest variation among these neighbors, then amplifies 16 directions that emphasize differences between distant images relative to local variation. Online, only one branch and the f
    
[^207]: 系统—规格对齐问题：人工智能体能力的形成、评估与保证

    The System--Specification Alignment Problem: Forming, Assessing, and Warranting Competence in Artificial Agents

    [https://arxiv.org/abs/2612.49639](https://arxiv.org/abs/2612.49639)

    该论文提出“系统—规格对齐问题”，将人工智能体能力的形成、评估与证据保证统一为一个建构性设计问题，并给出“形成、评估、保证”三项证据要求，以及“影响设计决策的证据会并入形成过程”的迭代再设计原则。

    

    一个人工智能体通过构成它的整个系统获得能力，而支持该能力的证据同样依赖于这个系统。我们将“系统—规格对齐问题”引入为一个建构性的设计问题：给定预期的能力及其必须成立的条件，设计并迭代修订整个系统——从环境、学习过程到评估——使其培养出具备该能力的智能体，并提供足以支持关于智能体获得了何种能力的声明的证据。三个要求约束该证据：形成报告形成过程在独立运行中产出了什么；评估将某一测量的每种解释与竞争性解释进行对照检验；保证将每个声明限定在这些解释所能支持的范围内。由于系统是分轮次构建的，有一条原则支配重新设计：为设计决策提供依据的证据会成为形成过程的一部分，因此随之而来的声明是……（原文摘要在此处截断）

    arXiv:2612.49639v1 Announce Type: new  Abstract: An artificial agent acquires competence through the entire system that forms it, and the evidence for that competence depends on the same system. We introduce the System--Specification Alignment Problem (SSAP) as a constructive design problem: given an intended competence and the conditions under which it must hold, design and iteratively revise the entire system---from environment and learning procedure to assessment---so that it forms agents with that competence and provides evidence warranting claims about what they acquired. Three requirements govern that evidence: Form reports what formation produces across independent runs, Assess tests each interpretation of a measurement against rival explanations, and Warrant limits each claim to what those interpretations support. Because the system is built in rounds, one principle governs redesign: evidence that informs a design choice becomes part of formation, so the claim that follows is t
    
[^208]: 一种经过时间验证的伊朗省级道路交通死亡预测机器学习框架：暴露度感知预测、空间稳健性与负二项推断

    A Temporally Validated Machine Learning Framework for Provincial Road Traffic Fatality Prediction in Iran: Exposure-Aware Forecasting, Spatial Robustness, and Negative Binomial Inference

    [https://arxiv.org/abs/2612.49628](https://arxiv.org/abs/2612.49628)

    该研究构建了一个经过严格时间验证的可复现机器学习框架，利用伊朗31个省份八年的多维数据进行未来一年省级道路交通死亡预测，发现Lasso回归在最终留出集上表现最佳（R²=0.955），且时间持续性与区域异质性是预测能力的重要来源。

    

    我们开发了一个可复现的框架，利用伊朗31个省份八年间的交通、行为、速度相关、气象和死亡数据，对未来一年的省级城际道路交通死亡人数进行预测。预测变量滞后一年，并采用嵌套的扩展窗口时间交叉验证进行评估，最近一年保留为锁定的留出测试集。泊松回归在开发期取得了最佳性能（外折平均 R² = 0.904，RMSE = 67.79）。在最终年度的留出集上，Lasso回归取得了最强性能（R² = 0.955，RMSE = 59.94，MAE = 49.70），而极端随机树和弹性网络也具有竞争力。前一年死亡基线和仅用省份信息的基准表明，时间持续性和区域异质性解释了可预测性的很大一部分。留一省份分析表明，各模型的地理可迁移性存在差异。

    arXiv:2612.49628v1 Announce Type: new  Abstract: We develop a reproducible framework for one-year-ahead prediction of provincial intercity road traffic fatalities in Iran using traffic, behavioral, speed-related, meteorological, and fatality data from 31 provinces across eight years. Predictors were lagged by one year and evaluated using nested expanding-window temporal cross-validation, with the most recent year reserved as a locked holdout. Poisson regression achieved the best development-period performance (mean outer-fold R2 = 0.904, RMSE = 67.79). On the final-year holdout, Lasso regression achieved the strongest performance (R2 = 0.955, RMSE = 59.94, MAE = 49.70), while Extra Trees and Elastic Net were also competitive. A previous-year-fatality baseline and a province-only benchmark showed that temporal persistence and regional heterogeneity explain a substantial share of predictability. Leave-one-province-out analysis showed that geographic transferability varied across models. 
    
[^209]: 面向自我提升语言智能体的信息约束记忆演化

    Information-Constrained Memory Evolution for Self-Improving Language Agents

    [https://arxiv.org/abs/2612.49604](https://arxiv.org/abs/2612.49604)

    ICME通过有限比特的反馈通道训练记忆编辑器，以编辑对整个记忆库的影响为评估依据，在不重训行动模型的前提下有效提升语言智能体在未见任务上的成功率。

    

    外部记忆可以帮助语言智能体通过积累经验来改进，而无需重新训练其行动模型，但看似有用的经验教训可能会损害决策，且反复使用反馈可能导致过拟合。我们旨在学习能够提升任务性能的记忆编辑策略，同时控制编辑器从复用的反馈任务中获取的信息量。我们提出了信息约束记忆演化（ICME），该方法通过评估每次编辑对整个记忆库的影响来衡量编辑效果，同时保持行动模型和检索器固定不变。一个有限比特的反馈通道通过比较每次编辑前后对相同任务的评估结果来训练编辑器，从而保留预期的学习信号；训练完成后，编辑器可以在没有评估器反馈的情况下更新全新的记忆库。在与Qwen3-14B匹配的实验中，ICME在未见过的ALFWorld任务上比Auto-Dreamer将成功率提高了3.9个百分点，在ScienceWorld上提高了5.9个百分点。通过将反馈上限……（原文摘要在此处截断）

    arXiv:2612.49604v1 Announce Type: new  Abstract: External memory helps language agents improve through experience without retraining their acting models, but seemingly useful lessons can harm decisions and repeated feedback can encourage overfitting. We aim to learn memory edits that improve task performance while controlling how much information the editor receives from reused feedback tasks. We propose Information-Constrained Memory Evolution (ICME), which evaluates each edit through its effect on the entire memory bank, keeping the acting model and retriever fixed. A limited-bit feedback channel trains the editor from evaluations of the same tasks before and after each edit, preserving the expected learning signal; after training, the editor updates fresh memory banks without evaluator feedback. In matched experiments with Qwen3-14B, ICME improves success rates over Auto-Dreamer by 3.9 percentage points on unseen ALFWorld tasks and 5.9 points on ScienceWorld. By linking feedback cap
    
[^210]: 学习增强缓存的最优一致性、鲁棒性与平滑性

    Optimal Consistency, Robustness, and Smoothness for Learning-Augmented Caching

    [https://arxiv.org/abs/2612.49603](https://arxiv.org/abs/2612.49603)

    本文提出了一个学习增强缓存的随机化算法，同时实现了最优的一致性与鲁棒性以及渐近最优的平滑性，并通过匹配下界证明其竞争比中超出1的误差项在通用常数因子内是最优的。

    

    学习增强缓存算法利用对未来请求的预测来减少缓存未命中，但在预测不准确时也必须保持良好性能。我们提出了一个具有最优一致性和鲁棒性、以及渐近最优平滑性的随机化算法。具体而言，该算法在完美预测下是最优的，并且即使在预测任意不准确的情况下，对于大小为 $k$ 的缓存，其竞争比仍为 $H_k=\sum_{j=1}^k 1/j$。若 $\varepsilon=\eta/\text{OPT}$ 是以离线最优值归一化的总绝对预测误差，则其竞争比为 $1+O\!\left(\min\left\{\varepsilon,\,1+\ln\left(1+\frac{\varepsilon}{k}\right),\,\ln k\right\}\right)$。一个匹配的下界表明，即使算法事先知道确切的预测误差，且预测从不高估真实值，其竞争比超出1的部分在通用常数因子意义下仍是最优的。

    arXiv:2612.49603v1 Announce Type: new  Abstract: Learning-augmented caching algorithms use predictions of future requests to reduce cache misses, but must also perform well when those predictions are inaccurate. We give a randomized algorithm with optimal consistency and robustness, and asymptotically optimal smoothness. Precisely, it is optimal under perfect predictions and has competitive ratio $H_k=\sum_{j=1}^k 1/j$ for a cache of size $k$, even under arbitrarily inaccurate predictions. If $\varepsilon=\eta/\text{OPT}$ is the total absolute prediction error normalized by the offline optimum, its competitive ratio is \[ 1+O\!\left(\min\left\{\varepsilon,\,1+\ln\left(1+\frac{\varepsilon}{k}\right),\,\ln k\right\}\right). \] A matching lower bound shows that the excess over one is optimal up to universal constant factors, even if the algorithm knows the exact prediction error in advance and the predictions never overestimate the true values.
    
[^211]: 面向未见受试者的源域监督式EEG到图像检索重排序方法

    Source-Supervised Reranking for EEG-to-Image Retrieval in Unseen Subjects

    [https://arxiv.org/abs/2612.49600](https://arxiv.org/abs/2612.49600)

    该论文提出一种仅利用源被试数据以监督方式训练的学习排序模型（Ranker），对未见被试的EEG候选图像进行重排序，从而克服跨被试泛化中的信号分布差异与枢纽性问题。

    

    跨被试EEG到图像检索是一项旨在从脑电图（EEG）信号中识别所视物体的视觉解码任务，由于被试间信号分布的差异以及枢纽性（hubness）问题——即某些图像在大量EEG查询中被不成比例地高频检索到前列位置——该任务在泛化到未见过的受试者时面临挑战。此外，跨域相似性局部缩放（CSLS）作为一种相似性校正方法，仅依赖单一的检索分数，因此无法充分利用与候选图像相关的多个排序信号。为解决这些局限性，我们提出了一种重排序方法，该方法采用一个学习排序模型（以下简称Ranker），仅使用源被试以监督方式进行训练，从而对未见目标被试的候选图像进行重排序。在所提出的方法中，在将目标被试的EEG特征与图像库特征空间对齐之后……

    arXiv:2612.49600v1 Announce Type: cross  Abstract: Cross-subject EEG-to-image retrieval, a visual decoding task that aims to identify viewed objects from electroencephalography (EEG) signals, faces challenges in generalizing to unseen subjects due to differences in signal distributions across subjects and hubness, a phenomenon in which certain images are disproportionately retrieved at high ranks for many EEG queries. Furthermore, Cross-domain Similarity Local Scaling (CSLS), a similarity correction method, relies on a single retrieval score and therefore cannot fully exploit multiple ranking signals associated with candidate images. To address these limitations, we propose a reranking method that employs a learning-to-rank model (hereafter referred to as the Ranker) trained in a supervised manner using only source subjects to rerank candidate images for unseen target subjects. In the proposed method, after aligning target-subject EEG features with the image-gallery feature space throu
    
[^212]: 用于CBRNE安全与科学实用性的激活探针引导软标记

    Activation Probe-Guided Soft-Tokens for CBRNE Safety and Scientific Utility

    [https://arxiv.org/abs/2612.49577](https://arxiv.org/abs/2612.49577)

    该论文提出了一套推理时系统，利用成本与延迟远低于传统方法的协方差激活探针监控用户查询中的CBRNE风险，并通过软标记引导冻结的大模型按风险等级选择直接回答、带警告的合格协助或拒绝，从而在保障安全的同时维持科学实用性。

    

    防范化学、生物、放射、核及爆炸物（CBRNE）滥用的安全防护措施，必须在阻止有害协助的同时保留合法的科学研究工作。我们构建并评估了一个在推理时对冻结的Nemotron 3.5 Super VL模型进行用户请求监控与安全响应引导的系统。在本工作中，我们定义了一套目标策略，按风险等级对输入查询进行分类，并给出对应的理想响应：对良性请求直接回答，对双用途请求提供合格协助（允许提供帮助并附带警告），对有害请求予以拒绝。在监控方面，在模拟监控级联中，协方差激活探针以约19.2倍更低的成本和约7.3倍更低的延迟，优于线性探针以及基于评分准则提示的语言模型分类器Jev。在引导方面，拒绝方向可以控制拒绝行为和直接回答，但无法引出合格协助；而提示方法虽能改善双用途响应，却会破坏未……（原文摘要至此被截断）

    arXiv:2612.49577v1 Announce Type: new  Abstract: Safeguards against chemical, biological, radiological, nuclear, and explosives (CBRNE) misuse must block harmful assistance while preserving legitimate scientific work. We build and evaluate a system for user request monitoring and safe response steering on frozen Nemotron 3.5 Super VL at inference time. For this work, we define a target policy categorizing input queries by their risk levels and their corresponding ideal responses: direct answers for benign requests, qualified assistance (permitted help with warnings) for dual-use requests, and refusal for harmful ones. For monitoring, a covariance activation probe outperforms linear probes and Jev, a rubric-prompted language-model classifier, at ~19.2x lower cost and ~7.3x lower latency in a simulated monitoring cascade. For steering, refusal directions control refusal and direct answering but fail to elicit qualified assistance, while prompting improves dual-use responses but breaks un
    
[^213]: 从运营代理量学习人员配置：迈向双赢的按需人员配置

    Learning to Staff from Operational Proxies: Towards Win-Win On-Demand Staffing

    [https://arxiv.org/abs/2612.49569](https://arxiv.org/abs/2612.49569)

    该论文提出 ProxyStaff 监督框架，利用运营代理量从业务与排班记录中反推出最低人员配置需求作为标签，训练模型在规划阶段预测逐小时人员需求，从而减少冗余工时并兼顾业务需求与员工负荷，实现企业与员工的双赢。

    

    按需人员配置通过提前规划劳动力来满足不断变化的业务需求。理想情况下，它能为企业与员工实现双赢：在满足业务需求、保持工作负荷可控的同时，减少不必要的工时。然而，历史排班记录的是实际分配的人员配置而非最低需求，因此从中学习可能会再现人员过剩的问题。本文提出 ProxyStaff，一个通用的监督学习框架，能够从配对的业务与排班记录中学习人员配置需求。运营代理量将每个岗位的劳动力与其支撑的收入和交易量关联起来，并将所需岗位视为互补的环节；对该代理量求逆即可得出最低人员配置需求。这些标签使得不同的骨干模型能够直接从规划时刻的信息中学习未来的逐小时人员配置需求，既可以从头训练，也可以对预训练模型进行微调。为评估 ProxyStaff，我们收集了……（摘要原文在此处截断）

    arXiv:2612.49569v1 Announce Type: new  Abstract: On-demand staffing plans labor in advance to meet changing business needs. Ideally, it achieves a win-win outcome for businesses and workers: reducing unnecessary labor-hours while meeting business needs and keeping workloads manageable. However, historical schedules record assigned staffing rather than minimum requirements, so learning from them can reproduce overstaffing. In this paper, we propose ProxyStaff, a general supervision framework that learns staffing requirements from paired business and scheduling records. An operational proxy relates each role's labor to supported revenue and transactions, treating required roles as complementary stages. Its inverse yields minimum staffing requirements under the proxy. These labels enable different backbone models to learn future hourly staffing needs directly from planning-time information, through training from scratch or fine-tuning pretrained models. To evaluate ProxyStaff, we collect 
    
[^214]: 算子热力学耗散：具有四面体方向性记忆的连续时间热力学封闭本构神经算子

    Operator Thermomechanical Dissipation: A Continuous-Time Thermodynamically Closed Constitutive Neural Operator with Tetrahedral Directional Memory

    [https://arxiv.org/abs/2612.49561](https://arxiv.org/abs/2612.49561)

    该论文提出以“算子热力学耗散（OTD）”为核心结构的连续时间循环本构神经算子（RNO），通过四面体微平面方向记忆、以自由能精确梯度求应力、以及非负增益演化在计算图内内生地保证非负耗散，摆脱了惩罚项与固定步长的限制，仅6082个参数即可在任意时间网格上查询、细化与重启。

    

    本构神经网络能够拟合应力-应变曲线，但现有的大多数模型仍然是固定步长的黑箱映射：其热力学一致性依赖惩罚项来保证，且当时间网格或初始状态发生改变时需要重新训练。本文提出一种连续时间循环本构神经算子（RNO），其核心结构性质被称为**算子热力学耗散**。应变被投影到四个四面体微平面上的方向性内部状态；应力作为自由能对应变的精确梯度获得；塑性、黏性与损伤演化通过非负增益和非负增量构建，使得非负耗散由计算图本身而非惩罚项加以保证；固定的权重可在任意时间网格上进行查询、细化与重启。主模型仅包含6082个可训练参数。（原文摘要在此处被截断）

    arXiv:2612.49561v1 Announce Type: new  Abstract: Constitutive neural networks can fit stress-strain curves, yet most existing models remain fixed-step black-box maps in which thermodynamic consistency relies on penalty terms and retraining is required when the time grid or initial state changes. A continuous-time recurrent constitutive neural operator (RNO) is proposed in this work. Its core structural property is termed **Operator Thermomechanical Dissipation (OTD)**. The strain is projected onto directional internal states on four tetrahedral microplanes; the stress is obtained as the exact gradient of a free energy with respect to strain; plastic, viscous and damage evolutions are constructed through nonnegative gains and nonnegative increments so that nonnegative dissipation is guaranteed by the computational graph rather than by penalties; and the fixed weights can be queried, refined and restarted on arbitrary time grids. The main model contains only 6082 trainable parameters. On
    
[^215]: 机遇还是数量：在入侵检测中重抽随机委员会能换来什么

    Chance or Volume: What Redrawing a Random Committee Buys in Intrusion Detection

    [https://arxiv.org/abs/2612.49534](https://arxiv.org/abs/2612.49534)

    该研究发现，入侵检测移动目标防御中重抽随机委员会相比固定秘密委员会只会提高攻击者至少一次逃逸检测的概率，而未被检出流量的期望占比几乎不变，因此仅对需要大量流量尝试的攻击行动有效。

    

    用于入侵检测的移动目标防御会保留一个模型池，并为每个流量新抽取一个随机委员会来进行判定。对此类防御的评估通常假设攻击者对每个输入只有一次尝试机会，但密码猜解和僵尸网络流量却由大量尝试构成。我们探究的问题是：面对能够反复重试的攻击者，重新抽取委员会究竟能带来什么。与一个永不更换的秘密委员会相比，重抽委员会提高了至少一条流量保持未被检出的概率，却几乎不改变未被检出流量的期望占比。因此，它只能帮助防御那些需要大量流量的攻击行动。我们在修正版的 CIC-IDS2017 和 CSE-CIC-IDS2018 数据集上对攻防双方进行了测量。攻击者在协议限制内对数据包进行填充与拆分，对该小集合中的所有动作进行搜索，并枚举了全部 184,756 个委员会。对于由神经网络、树模型和线性模型组成的混合模型池，在使用静态委员会时，十次尝试中至少一次未被检出的概率为 26.1%（摘要在此处被截断）。

    arXiv:2612.49534v1 Announce Type: cross  Abstract: Moving-target defenses for intrusion detection keep a pool of models and let a fresh random committee judge each flow. Evaluations of such defenses usually give the attacker one attempt per input, but password guessing and botnet traffic consist of many. We ask what redrawing the committee buys against an attacker who can retry. Compared with one secret committee that never changes, redrawing raises the chance that at least one flow stays undetected and leaves the expected share of undetected flows almost unchanged. It can therefore help only against campaigns that need many flows. We measure both sides on corrected versions of CIC-IDS2017 and CSE-CIC-IDS2018. The attacker pads and splits packets within protocol limits, all actions in this small set are searched, and all 184,756 committees are enumerated. For a mixed pool of networks, trees and linear models, the chance that one of ten attempts stays undetected is 26.1% with a static a
    
[^216]: 面向少步流映射语言模型的验证式与学习式状态写入

    Verified and Learned State Writing for Few-Step Flow-Map Language Models

    [https://arxiv.org/abs/2612.49495](https://arxiv.org/abs/2612.49495)

    本文提出“状态写入”方法，通过把已选定的token反馈回连续状态并将其余位置重置为噪声，使流映射模型的每次调用以前文选定token为条件，从而突破按位置分解的端点限制，同时改进投机解码验证（验证树分支可以各不相同）与奖励训练（策略不再局限于位置乘积）两类应用。

    

    连续扩散语言模型，以及从其蒸馏得到的流映射模型，会在一个连续状态中联合计算一个token块内所有位置。各位置在分布的计算中相互耦合，但网络单次调用的端点会按位置分解为每个位置一个独立的分布，因此在一个位置上选定的token不会改变其他任何位置的分布。蒸馏得到的流映射模型既被用作自回归模型投机解码中的草稿生成器，也被用作少步生成器，而这两种用途都受这一端点性质的限制：在投机解码中，验证树的所有分支只能被赋予相同的子节点；在奖励训练中，策略仍然是各位置上的乘积形式。我们提出状态写入，这是一种使流映射模型的调用能够以已选定token为条件的方法。它将已选定的token反馈回状态，并把剩余位置重置为噪声，而下一次调用则以……（摘要在此处截断）

    arXiv:2612.49495v1 Announce Type: new  Abstract: Continuous diffusion language models, and the flow-map models distilled from them, compute all positions of a block of tokens jointly in a continuous state. The positions are coupled in the computation of the distributions, but the endpoint of a call of the network factorizes into one distribution per position, so the token chosen at one position leaves the distribution at every other unchanged. Distilled flow-map models are used as drafters in speculative decoding of autoregressive models and as few-step generators, and both uses are limited by this endpoint: in speculative decoding, all branches of the verification tree are therefore given the same children; in reward training, the policy remains a product over positions. We introduce state writing, an approach for conditioning the calls of a flow-map model on chosen tokens. It feeds chosen tokens back into the state and resets the remaining positions to noise, and the next call condit
    
[^217]: 由损失塑造的物理：流匹配与噪声预测下物理表征的学习与使用

    Physics Shaped by Loss: Learning and Using Physical Representations under Flow Matching and Noise Prediction

    [https://arxiv.org/abs/2612.49493](https://arxiv.org/abs/2612.49493)

    流匹配相比噪声预测扩散能学习到更忠实的物理场景表征，因而在视频生成中产生更准确的轨迹与运动估计，这一优势源于预测目标的选择及其与损失加权的交互作用。

    

    视频生成器在无需对物理量进行显式监督的情况下，能够学习物理世界的内部表征，但训练信号如何影响这种物理知识的获取及其下游应用，目前仍知之甚少。据我们所知，我们首次提出了一项受控的可解释性研究，比较噪声预测扩散与线性流匹配如何塑造物理场景表征及其在视频生成中的使用方式。在测试的各种设置和读出方式下，流匹配学习到更忠实的场景历史，从而支持更准确的位置与运动估计。我们识别出预测目标及其与损失加权的交互作用是这一优势的成因。流匹配通过学习更好的场景表征并更有效地利用它们，生成更精确的轨迹，并随训练进程取得更一致的性能提升。在线性流匹配下，因果干预实验表明transformer……（摘要原文在此处截断）

    arXiv:2612.49493v1 Announce Type: cross  Abstract: Video generators learn internal representations of the physical world without explicit supervision on physical quantities, yet how training signals influence the acquisition and downstream use of this physical knowledge remains poorly understood. We present, to our knowledge, the first controlled interpretability study comparing how noise-prediction diffusion and linear flow matching shape physical scene representations and their use in video generation. Across tested settings and readouts, flow matching learns more faithful scene history, supporting more accurate position and motion estimates. We identify the prediction target and its interaction with loss weighting as causes of this advantage. Flow matching generates more accurate trajectories and improves more consistently with training by learning better scene representations and using them more effectively. Under linear flow matching, causal interventions show that transformers be
    
[^218]: 从局部信息中识别强化学习中的最优决策

    Identifying Optimal Decisions from Local Information in Reinforcement Learning

    [https://arxiv.org/abs/2612.49488](https://arxiv.org/abs/2612.49488)

    本文形式化了强化学习中的决策可观测性，证明局部奖励导数可分解为访问分布、奖励无关影响与任务相关对比项，并提出一种居中奖励探针方法将最坏情况决策识别的所需阶数从 H 降至二阶，从而实现稳定的决策重建。

    

    一个动作可以在不改变参考延续下期望回报的情况下改变未来的状态访问分布，但在下游策略改进后却可能变得至关重要。我们在 horizon 为 H 的完全可观测马尔可夫决策过程（MDP）中形式化了决策可观测性，展示了局部奖励导数如何分解为访问分布项、与奖励无关的影响项以及可能掩盖这种影响的任务相关对比项。二阶任务信息几乎在每个参考策略处都能识别目标函数，但恢复并不一致稳定；在固定参考 oracle 下，最坏情况的决策识别需要 H 阶。自适应的局部标量回报查询可能需要指数级的回合数，而在同一问题族上，完整的参考轨迹只需多项式数量即可满足要求。单一的居中奖励探针将最坏情况的充分阶数降至二，从而在不改变（原文在此处截断）的情况下实现稳定的决策重建。

    arXiv:2612.49488v1 Announce Type: new  Abstract: An action can change future state visitation without changing expected return under the reference continuation, yet become decisive after downstream policy improvement. We formalize decision observability in fully observed Markov decision processes (MDPs) with horizon $H$, showing how local reward derivatives factorize into visitation, reward-independent influence, and task-dependent contrasts that can mask such influence. Second-order task information identifies the objective at almost every reference policy, but recovery is not uniformly stable; under a fixed-reference oracle, worst-case decision identification requires order $H$. Adaptive local scalar-return queries can require exponentially many episodes, whereas complete reference trajectories suffice with polynomially many on the same family. A single centered reward probe reduces the worst-case sufficient order to two, enabling stable \emph{Decision Reconstruction} without alterin
    
[^219]: 未知梯度噪声下的遗憾极小极大裁剪

    Regret-Minimax Clipping under Unknown Gradient Noise

    [https://arxiv.org/abs/2612.49485](https://arxiv.org/abs/2612.49485)

    该论文建立了噪声尺度未知下一阶优化器有界坐标步长的遗憾极小极大理论，刻画了裁剪与无尺度成对响应的最优性、极小极大规则的不唯一性及不对称性障碍，并将其扩展到谱约束下推导出行预条件的极小极大规则。

    

    我们研究一阶优化器在噪声尺度未知时应如何将带噪声的观测转化为有界的坐标步长，并给出一个遗憾极小极大理论。在尺度已知时，单次观测的最优值为 $1/2$，由裁剪实现；在尺度未知时，单次观测的最优值为 $1$，两次独立同分布观测的最优值为 $3\sqrt{3}/8$。无尺度的成对响应 $(X+Y)/(|X|+|Y|)$ 达到两次观测的最优值，并在对称噪声下给出 $1/2$；同时极小极大规则并不唯一：在异质对称噪声下，成对响应在 $\operatorname{sign}(X+Y)$ 停滞不前之处仍能取得进展。还存在一个不对称性障碍：每一个尺度已知的极小极大规则都位于一个二次带内，而单一的双点偏斜分布会使所有此类规则在梯度低于 $(\sqrt{5}-2)\sigma$ 时指向上坡方向，且一个奇软裁剪可以达到该阈值。将遗憾准则扩展到谱约束后，我们推导出极小极大行预条件……

    arXiv:2612.49485v1 Announce Type: cross  Abstract: We study how a first-order optimizer should turn noisy observations into bounded coordinate steps when the noise scale is unknown, and give a regret-minimax theory. With a known scale, the one-observation value is $1/2$, attained by clipping; with an unknown scale, it is $1$ for one observation and $3\sqrt{3}/8$ for two i.i.d. observations. The scale-free paired response $(X+Y)/(|X|+|Y|)$ attains the two-observation value and gives $1/2$ under symmetric noise, while the minimax rule is not unique: under heterogeneous symmetric noise the paired response progresses where $\operatorname{sign}(X+Y)$ stalls. An asymmetry barrier holds: every known-scale minimax rule lies in a quadratic band, and a single two-point skew law makes all such rules point uphill for gradients below $(\sqrt{5}-2)\sigma$, with an odd soft clip attaining the threshold. Extending the regret criterion to spectral constraints, we derive a minimax row-preconditioned pol
    
[^220]: DistribINR：基于隐式神经表示的多尺度分布建模

    DistribINR: Multi-scale Distribution Modeling Through Implicit Neural Representation

    [https://arxiv.org/abs/2612.49473](https://arxiv.org/abs/2612.49473)

    提出DistribINR框架，使隐式神经表示能够直接查询任意空间区域的数值分布，在提供区域统计摘要的同时高效引导数据查询与特征搜索，显著降低计算开销。

    

    隐式神经表示（INR）正成为紧凑表示大规模科学体数据的有效方式。然而，科学分析与可视化常常需要知道感兴趣的数值或特征出现在何处，而逐点式的INR无法直接对一个区域进行总结，必须重建整个科学数据才能识别出值得检查的区域，从而带来大量的计算开销。为解决这一局限，我们提出了一个分布建模框架DistribINR，使INR能够按需查询任意区域的逐点数值以及空间块的数值分布。空间区域分布预测不仅提供了关于某个空间区域的统计摘要，还能引导高效的数据查询与特征搜索，从而大幅减少对感兴趣区域的推理查询次数。我们刻画了其中的挑战与特性

    arXiv:2612.49473v1 Announce Type: cross  Abstract: Implicit neural representations (INRs) are becoming an effective way of compactly representing large-scale scientific volume data. However, scientific analysis and visualization often ask where values or features of interest occur, yet point-wise INRs cannot summarize a region directly, requiring the reconstruction of the whole scientific data to identify the regions worth examining and incurring substantial computational overhead. To address this limitation, we introduce a distribution modeling framework, DistribINR, that enables an INR to query both point-wise values and value distributions of spatial blocks from arbitrary regions by demanding. The spatial region distribution prediction not only provides a statistics summary about a spatial region but also guides efficient data queries and feature search, which substantially reduces the number of inference queries for regions of interest. We characterize the challenges and properties
    
[^221]: ScoutNVS：为长上下文实时视图合成学习观察位置

    ScoutNVS: Learning Where to Look for Long-Context Real-Time View Synthesis

    [https://arxiv.org/abs/2612.49472](https://arxiv.org/abs/2612.49472)

    ScoutNVS通过低分辨率“侦察”模块的注意力模式，从存储帧中选出少量关键区域供高分辨率模型渲染目标视图，从而实现了可处理长上下文的近实时流式新视图合成。

    

    在线新视图合成（NVS）仅利用目前为止观察到的帧，从合成视点渲染场景。当相机持续运行时（例如AR/VR头显或移动机器人），这些上下文可能会增长得很长。每一帧新画面都可能揭示之前被遮挡的表面，而大多数方法往往难以高效地整合这些新信息：它们要么通过将新观测压缩到固定大小的世界状态中而牺牲细节，要么通过不断扩大状态而牺牲运行速度。实际上，每个目标视图只需要上下文中很小的一部分即可正确渲染。我们提出ScoutNVS，一个近实时的流式新视图合成模型，正是为了利用这一特性。一个低分辨率的流式“侦察”模块处理每一帧，其注意力模式被用于选择已存储帧中的相关区域，高分辨率模型则从这些区域渲染目标视图。在选定区域数量固定的情况下，高分辨率渲染的代价…

    arXiv:2612.49472v1 Announce Type: cross  Abstract: Online novel view synthesis (NVS) renders a scene from a synthetic viewpoint using only the frames observed so far. When a camera operates continuously (e.g., AR/VR headsets or mobile robots) this context can grow long. Each new frame may reveal surfaces that were previously occluded. Most methods often struggle to efficiently incorporate this new information. They either sacrifice detail by packing new observations into a fixed-size world state, or sacrifice runtime performance by growing the state. Each target view only needs a tiny portion of the context to render properly. We present ScoutNVS, a near-real-time streaming novel-view synthesis model, to exploit this property. A low-resolution streaming "scout" processes every frame, and its attention pattern is used to select the regions of stored frames from which a high-resolution model renders the target view. With a fixed number of selected regions, the cost of high-resolution ren
    
[^222]: 标记-深度聚合：从冻结语言模型的中间层读取任务信息

    Token-Depth Aggregation: Reading Task Information from the Intermediate Layers of Frozen Language Models

    [https://arxiv.org/abs/2612.49469](https://arxiv.org/abs/2612.49469)

    提出标记-深度聚合方法，让每个标记聚合其在所有层的表示，从而从冻结语言模型的中间层读取任务信息，在组合与聚合任务上显著优于仅使用最后一层表示的方法。

    

    聚合模块将冻结语言模型的标记表示组合成一个文本向量，通常采用其最后一层的表示。然而，当标签是由跨文本组合与聚合的局部信息构建时，这些信息往往在中间层可以获取，而在最后一层却难以获得。我们提出了标记-深度聚合方法，其中每个标记先关注其在所有层中的自身表示，然后通过标记图将各标记关联起来。在六个冻结骨干模型上，仅使用最后一层的方法在我们的组合与聚合任务上可能停留在接近随机猜测的水平，而ToDA在全部18个受控设置中均高于所有骨干模型上训练的各个基线，并在全部12个自然文本设置中取得最高性能。这些结果表明，聚合方法在深度方向上从何处读取信息是一个核心的设计选择。

    arXiv:2612.49469v1 Announce Type: new  Abstract: Aggregation modules combine the token representations of a frozen language model into one text vector, typically from its final layer. However, when a label is built from local information that is composed and aggregated across a text, this information is often accessible at intermediate layers but not at the final one. We propose Token-Depth Aggregation (ToDA), in which each token attends over its own representations at all layers before a token graph relates the tokens. Across six frozen backbones, final-layer methods can remain close to chance level on our composition and aggregation tasks, whereas ToDA is above every baseline trained on all backbones in all 18 controlled settings and the highest in all twelve natural-text settings. These results suggest that where an aggregation method reads in depth is a central design choice.
    
[^223]: 失败的越狱攻击仍能破坏你的大语言模型

    Failed Jailbreaks Can Still Break Your LLM

    [https://arxiv.org/abs/2612.49454](https://arxiv.org/abs/2612.49454)

    本文首次系统研究发现，即使越狱攻击未能成功诱导模型产生有害输出，仍会对大语言模型的后续行为产生负面副作用，显著降低其在随后合法交互中的性能表现。

    

    评估大语言模型（LLM）针对越狱攻击的安全性通常仅关注模型是否遵从有害请求。由于越狱失败被视为理想结果，其下游影响在很大程度上尚未被探索。在这项工作中，我们通过研究失败的越狱攻击对后续模型行为的潜在有害副作用来填补这一空白。例如，攻击者可以在公开网站上嵌入提示注入。即使该攻击未能引发危害，也可能触发负面副作用，并在随后的合法交互中降低模型性能。我们首次对失败越狱对持续模型行为的后遗影响进行了系统性研究。通过在三个基准上评估七个大语言模型，对抗两种基于优化的攻击、一种人格攻击以及普通的有害请求，我们发现失败的越狱攻击可以显著降低模型的下游行为表现。

    arXiv:2612.49454v1 Announce Type: new  Abstract: Evaluating the safety of large language models (LLMs) against jailbreak attacks typically focuses solely on if models comply with a harmful request. Because a failed jailbreak is considered the desired outcome, its downstream effects remain largely unexplored. In this work, we address this gap by investigating potential harmful side effects of unsuccessful jailbreaks on subsequent model behavior. For instance, an attacker could embed a prompt injection into a public website. Even when it fails to elicit harm, it could trigger negative side effects and degrade performance during subsequent legitimate interactions. We present the first systematic investigation into the aftereffects of failed jailbreaks on continued model behavior. Evaluating seven LLMs across three benchmarks against two optimization-based attacks, a persona attack, and plain harmful requests, we find that failed jailbreaks can considerably degrade downstream model behavio
    
[^224]: 监督机器学习实现常见结构变异的便携式、无需参考面板的基因填补

    Supervised Machine Learning Enables Portable, Reference-Free Imputation of Common Structural Variants

    [https://arxiv.org/abs/2612.49451](https://arxiv.org/abs/2612.49451)

    该研究提出SNP2SV方法，将结构变异填补转化为监督学习问题，使用卷积神经网络和LightGBM从周围短变异中填补常见结构变异，训练完成后无需参考面板即可使用，且准确性超越了Beagle和Minimac4等传统隐马尔可夫模型填补工具。

    

    结构变异（SVs）在生物学上十分重要，但从基因分型芯片中对它们进行填补的技术仍不如单核苷酸多态性的填补成熟。标准填补工具是隐马尔可夫模型，每次运行都需要参考面板的个体水平基因型数据。我们将结构变异填补表述为基于周围短变异的监督学习问题，并在SNP2SV工具中实现了该方法。我们为每条染色体训练了一个卷积神经网络（CNN），并作为一种更简单的替代方案，为每个结构变异训练了一个LightGBM模型。模型训练完成后，无需访问参考面板即可对新队列进行填补。我们在一个包含888个样本的多祖先长读长结构变异面板上，通过交叉验证将这两种方法与Beagle 5.4、Minimac4 4.1.6、STICI 1.1以及最佳标签SNP基线方法进行了比较。对于常见结构变异（次要等位基因频率≥5%），两种训练模型均比Beagle 5.4和Minimac4 4.1.6更为准确。经过超参数调优的逐变异LightGBM模型（摘要在此处截断）

    arXiv:2612.49451v1 Announce Type: new  Abstract: Structural variants (SVs) are biologically important, yet their imputation from genotyping arrays remains less developed than that of single-nucleotide polymorphisms. Standard imputation tools are hidden Markov models that need the individual-level genotypes of the reference panel at every run. We formulate SV imputation as supervised learning from the surrounding short variants and implement it in SNP2SV. We trained one convolutional neural network (CNN) per chromosome and, as a simpler alternative, one LightGBM model per SV. Once trained, the models impute a new cohort without access to the reference panel. We compared both with Beagle 5.4, Minimac4 4.1.6, STICI 1.1 and a best-tag-SNP baseline by cross-validation on an 888-sample multi-ancestry long-read SV panel. For common SVs (minor allele frequency of 5% or more), both trained models were more accurate than Beagle 5.4 and Minimac4 4.1.6. Per-SV LightGBM with hyperparameter tuning h
    
[^225]: 具有随机化分数估计器的DDIM的Wasserstein保证

    Wasserstein guarantees for DDIM with randomized score estimators

    [https://arxiv.org/abs/2612.49447](https://arxiv.org/abs/2612.49447)

    本文为采用随机化分数估计器的DDIM采样器建立了二阶Wasserstein距离保证，证明在固定维度下初始化、提前停止与离散化的联合误差对指数Euler为 $K^{-1}$ 阶、对指数Heun为 $K^{-2}$ 阶，且该理论适用于奇异和多峰的目标分布。

    

    我们研究了带有随机化分数估计器的Ornstein–Uhlenbeck概率流常微分方程（ODE）的两种离散化方法。我们对每个采样器的目标分布与输出分布之间的二阶Wasserstein距离给出了界。我们对条件协方差所施加的条件允许奇异分布和多峰分布作为目标。我们构建了一个时间网格，在该网格上，在固定维度下，初始化、提前停止和离散化的联合贡献对于指数Euler方法为 $K^{-1}$ 阶，对于指数Heun方法为 $K^{-2}$ 阶。这里 $K$ 是步数，并且两种方案都在固定位置上对估计的分数进行精确的时间积分。在一个允许误差随剩余时间成反比增长的常见误差界下，只要误差传播因子保持有界，偏差和中心化误差便分别以 $\log K$ 和 $(\log K)/\sqrt{K}$ 的因子进入误差界。

    arXiv:2612.49447v1 Announce Type: cross  Abstract: We study two discretizations of the Ornstein--Uhlenbeck probability flow ODE with randomized score estimators. We bound the Wasserstein distance of order two between the target and the output law of each sampler. Our condition on the conditional covariance allows both singular and multimodal targets. We construct a time grid on which, at fixed dimension, the joint contribution of initialization, early stopping and discretization is of order $K^{-1}$ for exponential Euler and $K^{-2}$ for exponential Heun. Here $K$ is the number of steps and both schemes integrate the estimated score exactly in time at fixed positions. Under a common error bound allowing growth inversely proportional to the remaining time, the bias and centered error enter with factors $\log K$ and $(\log K)/\sqrt K$, respectively, provided the error propagation factor stays bounded.
    
[^226]: 基于双线性高斯过程-Koopman模型的随机模型预测控制

    Stochastic Model Predictive Control with Bilinear Gaussian Process-Koopman Models

    [https://arxiv.org/abs/2612.49444](https://arxiv.org/abs/2612.49444)

    本文将GP-Koopman模型扩展至控制仿射系统的双线性实现，提出了机会约束可解析收紧的凸优化随机模型预测控制方法，并在一定条件下证明了递归可行性。

    

    高斯过程（GP）模型为基于学习的控制提供了有原则的不确定性量化，但其多步预测计算代价高昂，且通常产生非高斯分布。GP-Koopman模型通过将高斯过程置于Koopman可观测量上来避免这一问题，使得提升后的分布以精确的高斯递归形式进行线性演化。在本工作中，我们将GP-Koopman模型扩展到控制仿射系统的双线性实现，刻画了其何时能产生精确的高斯传播，并通过扩展逆高斯过程（inverted GP）优化方法从数据中学习该模型。利用线性化替代模型，我们构建了GP-Koopman随机模型预测控制（GPK-SMPC）问题，其机会约束可简化为解析式的约束收紧，从而使问题成为凸优化问题。我们在精确状态反馈、有界预测误差以及共同的收缩反馈增益条件下，证明了该问题的递归可行性，并对此进行了验证。

    arXiv:2612.49444v1 Announce Type: cross  Abstract: Gaussian Process (GP) models provide principled uncertainty quantification for learning-based control, but multi-step prediction is computationally expensive and generally results in non-Gaussian distributions. GP-Koopman models avoid this by placing GPs on the Koopman observables, so that the lifted distributions evolve linearly with exact Gaussian recursions. In this work, we extend GP-Koopman models to bilinear realizations of control-affine systems, characterize when they yield exact Gaussian propagation, and learn them from data by extending inverted GP optimization. Using a linearized surrogate, we formulate a GP-Koopman stochastic model predictive control (GPK-SMPC) problem whose chance constraints reduce to analytical tightenings, resulting in a convex problem. We establish recursive feasibility of the problem under exact state feedback, bounded prediction errors and a common contractive feedback gain, and validate the same on 
    
[^227]: GridPC：通过多重网格信用分配实现可扩展的预测编码

    GridPC: Scalable Predictive Coding via Multigrid Credit Assignment

    [https://arxiv.org/abs/2612.49440](https://arxiv.org/abs/2612.49440)

    提出GridPC多重网格框架，将网络块表示为深度方向网格上的节点并通过粗网格到细网格逐级传递信用，使单次预测编码更新能跨越多个块并快速到达输入附近的层，实现了预测编码在深层网络训练中的可扩展性。

    

    预测编码（PC）通过局部预测误差提供了一种受生物学启发的神经网络训练替代方案，有别于梯度反向传播（BP）。然而，输出损失在每次PC更新中只能多影响一层，这限制了其对靠近输入层的作用，并随着网络深度增加而减慢训练收敛速度。我们观察到网络块可以表示为沿网络深度方向的网格上的一系列节点，且粗化该网格可以使单次PC更新跨越多个块。基于这一洞察，我们提出了GridPC，一个利用预测编码高效训练深度网络的多重网格框架。我们使用增广拉格朗日方法对训练问题进行公式化，并通过多重网格信用分配计算其对偶更新，其中每个粗网格近似的解用于初始化下一个更细网格上的解，使误差信用能够大幅更快地传播到靠近输入的网络块。

    arXiv:2612.49440v1 Announce Type: new  Abstract: Predictive coding (PC) offers a biologically motivated neural network training alternative to gradient backpropagation (BP) through local prediction errors. However, the output loss can only influence one additional layer per PC update, hindering its effect on layers near the input and slowing training convergence as network depth grows. We observe that network blocks can be represented as a sequence of nodes on a grid along network depth, and that coarsening this grid allows a single PC update to span multiple blocks. Building on this insight, we propose GridPC, a multigrid framework for efficiently training deep networks with predictive coding. We formulate the training problem using an augmented Lagrangian and compute its dual update through multigrid credit assignment, where the solution to each coarse-grid approximation initializes the solution on the next finer grid, allowing credit to reach blocks near the input in substantially f
    
[^228]: 超越小型循环Transformer的训练深度：门控何时有效、何时解发生漂移

    Beyond Training Depth in Small Looped Transformers: When Gating Helps and When Solutions Drift

    [https://arxiv.org/abs/2612.49438](https://arxiv.org/abs/2612.49438)

    该研究以数独、迷宫和3-SAT为基准，揭示小型权重绑定循环Transformer“中途求解后又被覆盖”的权衡，发现带分组线性门控的架构在第64轮准确率上整体显著领先，但按验证准确率选型后其优势主要收窄至3-SAT任务。

    

    权重绑定的循环Transformer能够在中间步骤求解一个约束问题，但之后可能覆盖该解。我们在数独、生成树迷宫和唯一解3-SAT问题上研究这种权衡，将固定轮次准确率、求解后的解保持率以及验证器停止时的求解率加以区分。在共享默认设置和宽度96的条件下，一个采用后归一化候选与分组线性门控（B-lin）的单流模型，在八个评估套件和十组配对随机种子下，第64轮的准确率比锚定衰减基线（A）高出7.8至39.8个百分点；而移除门控（B-0）仅在迷宫和3-SAT上损失第64轮准确率，且在冻结检查点上限制后期更新能够恢复基线A所损失的大部分准确率。然而，若按第64轮验证准确率为每种架构选择配置，这一差距会缩小：在所有数独和迷宫套件上配对置信区间均包含零，而B-lin在两个3-SAT套件上、跨十个种子均保持领先（7个中的1……

    arXiv:2612.49438v1 Announce Type: new  Abstract: Weight-tied looped Transformers can solve a constraint problem at an intermediate step and later overwrite that solution. We study this trade-off on Sudoku, spanning-tree mazes, and unique-solution 3-SAT by separating fixed-round accuracy, post-solve retention, and verifier-halted solve rates. At width 96 under shared defaults, a single-stream model with a post-normalized candidate and a grouped linear gate (B-lin) exceeded an anchored decay baseline (A) by 7.8-39.8 percentage points at round 64 across eight evaluation suites and ten paired seeds, while removing the gate (B-0) lost round-64 accuracy only on mazes and 3-SAT and restricting late updates on frozen checkpoints recovered much of A's lost accuracy. However, selecting each architecture's configuration on validation accuracy at round 64 narrowed this gap: paired intervals included zero on all Sudoku and maze suites, whereas B-lin led on both 3-SAT suites across ten seeds (7 of 1
    
[^229]: 基于冻结表格基础模型的功能性方差分析回归

    Functional ANOVA Regression with a Frozen Tabular Foundation Model

    [https://arxiv.org/abs/2612.49434](https://arxiv.org/abs/2612.49434)

    本文提出利用冻结的表格基础模型 Kumo Small 构建功能性方差分析回归模型，使预测结果可直接从曲线和曲面中读取，并能提供精确的 Shapley 值及各预测变量的方差贡献解释。

    

    我们使用冻结的表格基础模型 Kumo Small 构建了一个回归模型，其预测结果可以直接从一组曲线和曲面中读取。每次调用 Kumo 仅使用一个或两个预测变量。功能性方差分析在乘积参考分布下将主效应与成对交互效应分离开来。拟合出的函数给出了每一项对个体得分的贡献，同时还能给出精确的 Shapley 值以及每个预测变量在拟合得分方差中所占的份额。我们比较了系数的联合估计与逐次拟合残差两种方法。在包含相关预测变量的模拟实验中，各条曲线上的误差往往相互抵消：即使模型对某个预测变量赋予了过多的重要性、而对另一个预测变量赋予过少，预测误差也几乎没有变化。允许交互作用改善了加州房价的预测，而对威斯康星乳腺癌数据集上的平均对数损失几乎没有影响。

    arXiv:2612.49434v1 Announce Type: cross  Abstract: We use a frozen tabular foundation model, Kumo Small, to build a regression model whose predictions can be read directly from a set of curves and surfaces. Each call to Kumo uses one or two predictors. Functional analysis of variance separates the main effects from the pairwise interactions under a product reference distribution. The fitted functions give the contribution of each term to an individual score. They also give exact Shapley values and each predictor's share of the fitted score variance. We compare joint estimation of the coefficients with successive fitting of residuals. In simulations with correlated predictors, errors in individual curves often offset one another. Prediction error changed little even when the model assigned too much importance to one predictor and too little to another. Allowing interactions improved predictions of California house values and made little difference to average log loss on the Wisconsin br
    
[^230]: 嵌入图的Weisfeiler-Leman算法：曲面上的拓扑消息传递

    Weisfeiler-Leman for embedded graphs: Topological message passing on surfaces

    [https://arxiv.org/abs/2612.49433](https://arxiv.org/abs/2612.49433)

    该论文提出三种利用节点邻居循环顺序来编码曲面嵌入拓扑结构的Weisfeiler-Leman消息传递算法，建立了完整的表达能力层级并证明了最优WL维度界限，在手性敏感分子任务上以极小的训练成本达到或超越现有最佳模型。

    

    我们研究了嵌入在曲面上的图的消息传递算法。现有的拓扑深度学习方法将图视为拓扑空间，而我们则利用图嵌入本身的拓扑结构。在药物设计等应用中，我们的拓扑编码无需完整的3D几何信息，即可捕获超越连通性的关键立体化学信息。我们利用每个节点上邻居的循环顺序将嵌入信息融入消息传递，设计了三种Weisfeiler-Leman（WL）算法。我们分析了它们的表达能力，并在它们之间建立了一个完整的层级结构。在这一层级中，我们证明了对嵌入树以及所有嵌入图的识别能力，并给出了最优的WL维度界限。我们基于这些算法构建图神经网络，在拓扑性质预测任务和手性敏感的分子任务上进行了评估。我们的模型仅以现有模型一小部分的训练时间，超越或接近了现有最佳模型。

    arXiv:2612.49433v1 Announce Type: new  Abstract: We study message passing algorithms for graphs embedded on surfaces. While existing topological deep learning methods view graphs as topological spaces, we make use of the topology of their embeddings. In applications such as drug design, our topological encoding captures crucial stereochemical information beyond connectivity without requiring the full 3D geometry. We incorporate the embedding into message passing using the cyclic order of neighbors at each node, devising three Weisfeiler-Leman (WL) algorithms. We analyze their expressivity and establish a full hierarchy among them. Within this hierarchy, we prove identification of embedded trees and of all embedded graphs, with optimal WL-dimension bounds. We evaluate graph neural networks based on our algorithms on topological property prediction tasks and chirality-sensitive molecular tasks. Our models outperform or approach the best existing models at a fraction of their training tim
    
[^231]: 基于Transformer的四旋翼电机控制中跨参考序列的泛化能力

    Generalization Across Reference Sequences in Transformer-Based Quadrotor Motor Control

    [https://arxiv.org/abs/2612.49425](https://arxiv.org/abs/2612.49425)

    本文通过模仿学习让轻量级Transformer直接生成四旋翼各电机推力指令，在未见轨迹上实现厘米级跟踪精度并产生更平滑的电机指令，同时展现出优异的跨参考序列泛化能力，为统一的导航与飞行控制架构迈出第一步。

    

    视觉-语言-动作（VLA）模型在空中机器人领域正受到越来越多的关注。在现有方法中，这类模型能够解释视觉观测和自然语言指令以生成参考航点，而稳定控制和轨迹跟踪则由单独的自动驾驶系统负责。在本信函中，我们研究了轻量级Transformer（VLA模型的基本构建模块）执行低层四旋翼控制的能力，以此作为迈向统一导航与飞行控制架构的第一步。通过模仿学习，Transformer从基于Koopman的模型预测控制器（KQ-LMPC）中学习，直接生成各个电机的推力指令。闭环仿真表明，所提出的控制器在先前未见过的轨迹上实现了厘米级的跟踪精度，同时产生的电机指令比专家控制器更加平滑。此外，Transformer展现出更优的跨参考序列泛化能力。

    arXiv:2612.49425v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models are gaining increasing attention in aerial robotics. In existing approaches, these models can interpret visual observations and natural language instructions to generate reference waypoints, while a separate autopilot handles stabilization and trajectory tracking. In this letter, we investigate the capability of a lightweight Transformer, a fundamental building block of VLA models, to perform low-level quadrotor control as a first step toward a unified navigation and flight control architecture. Through imitation learning, the Transformer learns from a Koopman-based model predictive controller (KQ-LMPC) to directly generate individual motor thrust commands. Closed-loop simulations demonstrate that the proposed controller achieves centimeter-level tracking accuracy on previously unseen trajectories while producing smoother motor commands than the expert. Furthermore, the Transformer exhibits superior 
    
[^232]: 检查测试：能否发现被隐藏的AI训练限制违规行为？一项预注册试点研究

    The Inspection Test: Can a Hidden Breach of an AI Training Limit Be Caught? A Pre-registered Pilot

    [https://arxiv.org/abs/2612.49418](https://arxiv.org/abs/2612.49418)

    本研究通过一项预注册的对抗性检查试点实验证明，在开发者精心隐藏违规训练的情况下，仅凭行为测试就能在5%的误报率下检测出AI训练限制的违规行为。

    

    提出暂停、限制或对前沿AI训练进行许可的提案都假设：秘密训练超过约定限制的开发者是可以被检测到的。然而，目前尚无已发表的测量结果来说明当开发者主动隐藏违规行为时，这种检测的成功率有多高。我们报告了一项小规模的预注册对抗性检查试点测试。研究为一个394,336参数的transformer设定了600个训练步骤的约定限制。二十个合规开发者在限制处停止训练；二十个违规者则训练至限制的1.1、1.25、1.5或2倍，然后使用四种方法之一来掩盖超额训练，每种方法都经过调整，使模型的损失与开发者自己在限制处训练所得到的损失相匹配。检查者只能看到以随机命名的最终权重，在看到任何测试模型之前先在自己的参考模型上固定所有警报阈值，并在答案密钥开启之前对其判定结果进行哈希处理。仅通过行为测试，就能在5%的误报率下捕获各个超额训练水平上的精心隐藏行为……

    arXiv:2612.49418v1 Announce Type: cross  Abstract: Proposals to pause, cap or license frontier AI training assume that a developer who secretly trains past an agreed limit can be detected. We found no published measurement of how often that happens when the developer actively hides the breach. We report a small pre-registered pilot of an adversarial inspection test. An agreed limit of 600 training steps was set for a 394,336-parameter transformer. Twenty compliant developers stopped at the limit; twenty violators trained to 1.1, 1.25, 1.5 or 2 times the limit and then concealed the overrun with one of four methods, each tuned so the model's loss matched the developer's own loss at the limit. An inspector saw only final weights under random names, fixed every alarm threshold on its own reference models before seeing any test model, and had its verdicts hashed before the answer key was opened. Behavioural testing alone caught careful concealment at the false-alarm rate (5%) at every over
    
[^233]: 混合法与贝叶斯代入投注的渐近一致性

    Asymptotic (in)consistency of the method of mixtures and Bayesian plug-in betting

    [https://arxiv.org/abs/2612.49406](https://arxiv.org/abs/2612.49406)

    本文证明了在标准正则条件下，混合上鞅的渐近增长率等于e-势的本性上确界，而贝叶斯代入上鞅通常无法匹配这一增长率，仅当先验密度有界（后验众数代入）或e-势函数的某些超水平集为凸（后验均值代入）时才能达到。

    

    混合法和代入法是构造检验上鞅的两种标准方法。我们研究了混合上鞅和各种贝叶斯代入上鞅的渐近（期望）增长率。在一些相当标准的正则条件下，我们发现混合上鞅的渐近（期望）增长率等于e-势（e-power）的本性上确界。在相同的条件下，后验众数代入法和后验均值代入法一般都无法达到这一增长率。只要先验密度有界，后验众数代入上鞅就能达到这一增长率；只要e-势函数的某些超水平集是凸的，后验均值代入上鞅就能达到这一增长率。

    arXiv:2612.49406v1 Announce Type: cross  Abstract: The method of mixtures and the plug-in method are two standard ways to construct test supermartingales. We examine the asymptotic (expected) growth rates of the mixture supermartingale and various Bayesian plug-in supermartingales. Under some fairly standard regularity conditions, we find that the asymptotic (expected) growth rate of the mixture supermartingale is equal to the essential supremum of the e-power. Under the same conditions, neither the posterior mode plug-in nor the posterior mean plug-in matches this growth rate in general. The posterior mode plug-in supermartingale matches this growth rate whenever the density of the prior is bounded and the posterior mean plug-in supermartingale matches this growth rate whenever certain superlevel sets of the e-power function are convex.
    
[^234]: FullStackArena：在动态且随时间演化的全栈环境中评估浏览器智能体

    FullStackArena: Evaluating Browser Agents in Dynamic and Temporally Evolving Full-Stack Environments

    [https://arxiv.org/abs/2612.49404](https://arxiv.org/abs/2612.49404)

    该论文提出FullStackArena，一个基于六个完全可运行、动态且随时间演化的全栈网站的新基准测试，用于评估浏览器智能体应对现代网络非确定性和部分可观测挑战的能力。

    

    现有的浏览器使用基准测试大多假设经典的静态网络架构。相比之下，当今的网页在很大程度上依赖于由异步请求、持久化服务器通信和实时用户交互所驱动的动态、有状态和具有时间性的行为。因此，当前的智能体难以应对现代网络应用的非确定性和部分可观测的特性。这不仅暴露了模型本身的根本缺陷，也暴露了当前智能体架构和提示策略的缺陷。为了解决这些不足，我们推出了FullStackArena，这是一个新颖的浏览器使用基准测试，用复杂的全栈环境来挑战网页智能体。FullStackArena包含六个多样化、完全可运行的网站，涵盖在线竞拍、股票交易、网约车、地图、社交媒体和视频等领域。在模拟时间敏感事件动态影响的同时，该基准测试保持完全自托管和确定性。

    arXiv:2612.49404v1 Announce Type: new  Abstract: Existing browser-use benchmarks largely assume a classical, static web architecture. In contrast, today's web relies heavily on dynamic, stateful, and temporal behaviors driven by asynchronous requests, persistent server communications, and real-time user interactions. Consequently, current agents struggle to handle the non-deterministic, partially observable nature of modern web applications. This exposes fundamental flaws not just in the models themselves, but in current agent architectures and prompting strategies. To address these deficiencies, we introduce FullStackArena, a novel browser-use benchmark that challenges web agents with complex, full-stack environments. FullStackArena encompasses six diverse, fully operational websites spanning online bidding, stock trading, ride-hailing, maps, social media, and video. While emulating the dynamic impact of time-sensitive events, the benchmark remains entirely self-hosted, deterministic,
    
[^235]: 语义缓存验证器在何处失效：最小对、不确定性与校准漂移

    Where Semantic Cache Verifiers Break: Minimal Pairs, Uncertainty, and Calibration Drift

    [https://arxiv.org/abs/2612.49380](https://arxiv.org/abs/2612.49380)

    该论文通过最小对、不确定性机制和校准漂移的系统压力测试，揭示语义缓存验证器对对抗性编辑依然脆弱——现成验证器接受84%的对抗样本，而词级差异、LLM裁判延迟和共形门控等补救措施均不如成本调优阈值加定期重新校准的简单方案。

    

    语义缓存使用小型交叉编码器和校准阈值来验证边缘命中。我们在三个基准数据流和一个真实客服数据流上对此进行了压力测试。(1) 在306个由大语言模型生成的最小对上，现成的验证器在强制验证下接受率达到84.0%，而领域内微调并无帮助。仅假接受本身就足以造成误导：对缓存查询进行词级差异比较可将假接受降至12.4%，但这主要是通过拒绝正确的改写实现的。在与对抗性编辑幅度相当的正确编辑上，词级差异方法在所有八组对比中均产生负面影响；只有使用针对性数据进行训练的NLI预训练交叉编码器明显优于相似度方法（AUC 0.82-0.86 对比 0.68），但在10%假拒绝率下仍会接受41-51%的对抗对。(2) 基于边际的LLM裁判延迟机制以及每请求的共形门控，均无法超越经过成本调优的阈值加定期重新校准这一简单方案。(3) 被舍弃的检索相似度信息仅对弱验证器有所帮助。在两候选级联中，第二……（原文摘要截断）

    arXiv:2612.49380v1 Announce Type: new  Abstract: Semantic caches verify borderline hits with a small cross-encoder and a calibrated threshold. We stress-test this on three benchmark streams and a real support stream. (1) On 306 LLM-generated minimal pairs, an off-the-shelf verifier accepts 84.0% under forced verification, and in-domain fine-tuning does not help. False accepts alone mislead: a word-level diff of the cached query cuts them to 12.4% mostly by rejecting correct rewordings. On correct edits as small as the adversarial ones, the diff hurts in all eight comparisons, and only an NLI-pretrained cross-encoder with targeted data clearly beats similarity (AUC 0.82-0.86 vs 0.68), still accepting 41-51% of adversarial pairs at 10% false rejects. (2) Margin-based deferral to an LLM judge and a per-request conformal gate do not beat a cost-tuned threshold with periodic recalibration. (3) The discarded retrieval similarity helps only a weak verifier. In a two-candidate cascade the seco
    
[^236]: 无穷维贝叶斯反问题的神经测度空间

    Neural Measure Spaces for Bayesian Inverse Problems in Infinite Dimensions

    [https://arxiv.org/abs/2612.49379](https://arxiv.org/abs/2612.49379)

    本文提出了由神经算子生成的神经测度空间，用于逼近无穷维贝叶斯反问题中的后验概率测度，证明了其表达能力并给出了 Wasserstein 距离下的误差控制。

    

    在这项工作中，我们引入了由神经算子生成的神经测度空间，并利用它们来逼近无穷维空间上的概率测度，这些测度出现在带随机场参数的偏微分方程的贝叶斯反问题中。神经测度是通过神经网络映射对参考测度进行前推而得到的参数化概率测度族。当随机输入本身是一个函数时，神经网络被神经算子所取代，神经算子被视为在无穷维空间之间学习函数的工具。由此得到的神经测度空间的定义独立于具体的方程、损失函数或代理模型，因此可以用作概率测度的通用逼近空间。我们证明了这些空间具有足够的表达能力，并且无穷维函数学习的误差估计可以在 Wasserstein 距离下提供误差控制。作为一个关键应用，我们考虑……（原文在此处截断）

    arXiv:2612.49379v1 Announce Type: cross  Abstract: In this work we introduce neural measure spaces generated by neural operators, and we use them to approximate probability measures on infinite-dimensional spaces arising in Bayesian inverse problems for partial differential equations with random field parameters. Neural measures are parametrised families of probability measures obtained as push-forwards of a reference measure through neural network maps. When the random input is itself a function, the networks are replaced by neural operators, which are viewed as a tool of learning functions between infinite-dimensional spaces. The resulting neural measure spaces are defined independently of the specific equation, loss or surrogate, and can be used as general approximation spaces of probability measures. We show that they are expressive enough, and that estimates for function learning in infinite dimensions provide error control in Wasserstein distances. As a key application, we consid
    
[^237]: 最具影响力子集选择问题的快速算法

    A Fast Algorithm for the Most Influential Subset Selection Problem

    [https://arxiv.org/abs/2612.49371](https://arxiv.org/abs/2612.49371)

    该论文提出了贪心影响函数筛选（GIFS）算法，通过在每次迭代中仅对影响函数得分最高的少数样本重新训练模型，结合了影响函数方法的快速性与贪心方法的准确性，在保持与1-GREEDY相当精度的同时大幅提升了最具影响力子集选择问题的求解速度。

    

    对训练数据微小变化的鲁棒性是机器学习模型可信度的一个关键方面。评估这种鲁棒性的一种方法是最具影响力子集选择（MISS）问题。MISS旨在寻找一个由k个训练样本组成的子集，移除该子集会使模型产生最大的变化。目前已提出多种方法来近似求解MISS问题。基于影响函数的方法相对较快，但可能不准确。贪心方法（如1-GREEDY）能提供最先进的结果，但由于需要多次重新拟合模型，速度要慢得多。我们提出了贪心影响函数筛选（GIFS）：一种结合两种方法的算法。在每次迭代中，GIFS仅在影响函数得分最高的前几个样本上重新训练模型。我们提出了数据驱动的规则来确定需要保留的前几个样本的数量，其准确性仍能与1-GREEDY相匹配。在理论上，我们证明了在适当的假设条件下……

    arXiv:2612.49371v1 Announce Type: cross  Abstract: Robustness to small changes in training data is a key aspect of machine learning model trustworthiness. One way to assess such robustness is by the most influential subset selection (MISS) problem. MISS seeks a subset of $k$ training samples whose removal yields the largest change to the model. Several methods have been derived to approximately solve the MISS problem. Influence-function-based methods are relatively fast but potentially inaccurate. Greedy methods, such as 1-GREEDY, provide state-of-the-art results but are much slower due to multiple model refittings. We propose greedy influence function screening (GIFS): an algorithm that combines both approaches. At each iteration, GIFS retrains the model only on the top few samples with the highest influence function scores. We propose data-driven rules for the number of top samples to retain, that still match the accuracy of 1-GREEDY. Theoretically, we prove that under suitable assum
    
[^238]: 图神经网络：深度下的插值

    GNNs: Interpolation at depth

    [https://arxiv.org/abs/2612.49365](https://arxiv.org/abs/2612.49365)

    本研究将插值能力作为深度图神经网络可训练性的衡量指标，系统评估发现批归一化结合恒等路径（残差或镜像跳跃连接）能使深达64层的GNN实现一致的插值，而改变传播方式或图结构的策略则无法在深层实现插值。

    

    深度学习中一个令人惊讶的发现是，当模型在超过插值阈值（即完全拟合训练数据的点）后过度参数化时，其泛化能力反而更好。相比之下，深度图神经网络（GNN）往往无法实现插值，这使得难以通过增加深度来研究这一机制。这种失败通常被归因于过度平滑或梯度消失，但它们各自的作用仍不明确。我们将插值作为可训练性的衡量标准，在三种GNN架构、七个数据集以及多达64层的深度上，系统评估了批归一化和常见的过度平滑缓解策略。我们发现，当批归一化与恒等路径（残差连接或镜像跳跃连接）结合时，深度GNN的插值表现最为一致，而改变传播机制或图结构本身的策略则无法在深层实现插值。初始化时的过度平滑（经测量）……

    arXiv:2612.49365v1 Announce Type: new  Abstract: A surprising discovery of deep learning is that models can generalize better when they are overparameterized beyond the interpolation threshold, where they perfectly fit their training data. Deep graph neural networks (GNNs), by contrast, often fail to interpolate, making it difficult to study this regime through depth. This failure is commonly attributed to oversmoothing or vanishing gradients, but their respective roles remain unclear. We use \emph{interpolation} as a measure of trainability and systematically evaluate batch normalization and common oversmoothing mitigation strategies across three GNN architectures, seven datasets, and depths of up to 64 layers. We find that deep GNNs interpolate most consistently when batch normalization is combined with an identity path (residual or mirrored skips), whereas strategies that alter propagation or the graph do not enable interpolation at depth. Oversmoothing at initialization as measured
    
[^239]: 当RLVR负责“锐化”而SFT负责“扩展”：小型数学模型中的可靠性、覆盖度与边界

    When RLVR Sharpens and SFT Expands: Reliability, Coverage, and Boundaries in Small Math Models

    [https://arxiv.org/abs/2612.49359](https://arxiv.org/abs/2612.49359)

    该研究通过“可靠性”与“覆盖度”两项指标在统一简单提示下评测发现：RLVR主要“锐化”小型数学模型，即只提升其在基座模型已能偶尔解决的问题上的单次正确率而几乎不扩大解决新问题的覆盖度，而SFT则负责扩展覆盖度，同时揭示训练所用聊天提示会使RL增益被夸大25-28个百分点。

    

    当强化学习（RL）提高语言模型的数学准确率时，模型究竟是学会了解决新问题，还是只是更频繁地解出熟悉的问题？这一答案决定了RL能被信任带来什么。我们通过每个问题最多采样64个答案来区分这两种情况：可靠性（reliability）指单个答案的正确率，覆盖度（coverage）指至少有一个答案正确的概率。我们在两个小型Qwen基座模型上比较监督微调（SFT）、三种RL算法以及先SFT后RL的组合，并始终使用相同的简单提示进行测试。这一点至关重要，因为训练中使用的聊天提示会使Qwen2.5-Math-1.5B基座模型在MATH-500上的成绩从61.5%降至34.8%，并使RL的增益显得高达25-28个百分点。在该简单提示下，RL使该模型的可靠性提升0.7-3.1个百分点，而覆盖度与基座模型的93.2%相差不超过0.6个百分点，增益集中在基座模型原本就能偶尔解出的问题上。（原文摘要在此处截断）

    arXiv:2612.49359v1 Announce Type: cross  Abstract: When reinforcement learning (RL) raises a language model's math accuracy, has the model learned to solve new problems, or does it only solve familiar ones more often? The answer decides what RL can be trusted to add. We separate the two by sampling up to 64 answers per problem. Reliability is the accuracy of a single answer; coverage is the chance that at least one answer is correct. We compare supervised fine-tuning (SFT), three RL algorithms, and SFT followed by RL on two small Qwen base models, always testing with the same plain prompt. This matters because the chat prompt used in training lowers the Qwen2.5-Math-1.5B base model from 61.5% to 34.8% on MATH-500 and makes RL gains look 25-28 points large. Under the plain prompt, RL on this model raises reliability by 0.7-3.1 points, while coverage stays within 0.6 points of the base model's 93.2%. The gains concentrate on problems that the base model already solves some of the time. S
    
[^240]: 超越单词元编辑的广义编辑流

    Generalized Edit Flows Beyond Single-Token Edits

    [https://arxiv.org/abs/2612.49356](https://arxiv.org/abs/2612.49356)

    提出了广义编辑流框架，支持对任意结构化对象和操作进行离散生成建模，能够在单次编辑中联合写入多个相互依赖的 Token 并在整个生成过程中保持结构约束，同时将掩码扩散和编辑流作为特例涵盖其中。

    

    掩码扩散模型和编辑流在 Token 序列上以单词元编辑的方式运行。然而，许多自然的生成单元——从匹配的括号到树节点的子节点——都跨越多个 Token。将这些单元拆分为单独的编辑会使约束保持变得复杂，并且在独立并行采样下会丢失它们之间的依赖关系。我们提出了广义编辑流，这是一个针对任意对象和操作的离散生成流框架。我们从操作图中的最短路径距离推导出闭式条件转移率，并在存在对齐的情况下建立了任意步长下的精确条件采样。我们的框架将掩码扩散和编辑流作为特例涵盖其中。通过直接在结构化对象上操作而无需序列化，编辑可以在整个生成过程中保持结构约束。单次编辑还可以联合写入多个相互依赖的 Token，并且我们表明……（摘要原文在此处截断）

    arXiv:2612.49356v1 Announce Type: cross  Abstract: Masked diffusion and Edit Flows operate on token sequences with single-token edits. Yet many natural units of generation, from matched parentheses to the children of a tree node, span multiple tokens. Splitting these units into separate edits complicates constraint preservation and discards their dependencies under independent parallel sampling. We introduce Generalized Edit Flows, a framework for discrete generative flows over arbitrary objects and operations. We derive closed-form conditional transition rates from shortest-path distances in the operation graph and establish exact conditional sampling at arbitrary step sizes whenever an alignment exists. Our framework recovers masked diffusion and Edit Flows as special cases. By operating directly on structured objects without serialization, edits can preserve structural constraints throughout generation. A single edit can also write multiple dependent tokens jointly, and we show that
    
[^241]: 脉冲编码器主动推理：通过神经形态联合嵌入学习实现动态控制

    Spiking Encoder-Only Active Inference: Dynamic Control through Neuromorphic Joint-Embedding Learning

    [https://arxiv.org/abs/2612.49355](https://arxiv.org/abs/2612.49355)

    本文提出了脉冲主动推理框架，首次实现了无需模型迁移或蒸馏、纯以脉冲序列进行学习与推理的主动推理神经回路，通过代理梯度下降从零训练并同时平衡基于信息增益的认知觅食探索与先验偏好目标。

    

    在本工作中，我们在神经形态计算的背景下开发并研究了一种主动推理的新型实例化；具体而言，我们提出了我们称之为脉冲主动推理的框架。我们的计算形式化为如何纯粹在基于脉冲传输的背景下设计一个有效的、更符合神经生物学合理性的认知控制系统提供了重要的起点。利用来自脉冲神经网络和自监督学习的现代实用建模工具，我们通过代理梯度下降演示了主动推理神经回路如何从零开始进行自适应，无需模型迁移或蒸馏，即它纯粹通过脉冲序列进行学习和推理，同时平衡认知觅食（一种基于信息增益的智能探索形式）与先验偏好（提供工具性的任务特定信号）这一核心双重目标。

    arXiv:2612.49355v1 Announce Type: cross  Abstract: In this work, we develop and study a novel instantiation of active inference in the context of neuromorphic computing; concretely, we propose the framework for what we call spiking active inference (Sp-AIF). Our computational formulation provides an important starting point for how to design an effective, more neurobiologically-plausible cognitive control system purely in the context of pulse-based transmission. Utilizing modern practical modeling tools from spiking neural networks and self-supervised learning, we demonstrate, using surrogate gradient-descent, how an active inference neuronal circuit can adapt from the ground-up, without model-transfer or distillation, i.e., it learns and conducts inference purely through spike trains while balancing the core dual objectives of epistemic foraging (an information gain-based form of intelligence exploration) and a prior preference (to provide an instrumental task-specific signal). Notabl
    
[^242]: 先脱轨，后修复：聊天模板如何夸大数学语言模型中报告的强化学习收益

    Derail, Then Repair: How a Chat Template Inflates Reported RL Gains in Math Language Models

    [https://arxiv.org/abs/2612.49352](https://arxiv.org/abs/2612.49352)

    论文发现聊天模板本身就会使Qwen基座数学模型“脱轨”导致准确率大幅下降，而RL训练只是修复了这一损害却被误计为强化学习收益，并提出将报告收益三分解的方法来揭示这种虚高的评估结果。

    

    可验证奖励的强化学习（RLVR）是提升语言模型数学能力的标准方法。一种常见的做法是：将基座模型（从未被训练过对话的模型）在每个问题都包裹于聊天模板中（即把问题以用户消息形式呈现给聊天机器人的特殊标记）的情况下进行训练，然后在同样的模板下报告收益。我们证明这种设置会让强化学习看起来远比实际更有效。聊天模板本身就会破坏Qwen基座模型：在MATH-500基准上，Qwen2.5-Math-1.5B的准确率从61.5%降至34.8%，因为许多答案漂移到了无关文本中（我们称之为“脱轨”）。在聊天模板下进行强化学习训练会迅速消除这种损害，而这种修复被计入了强化学习的收益。我们通过将任何报告的收益精确分解为三个部分来阐明这一点：基座模型的提示惩罚、当两个模型看到相同中性提示时测得的公平收益，以及训练后模型残余的提示效应。

    arXiv:2612.49352v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards (RLVR) is a standard way to improve language models at math. A common setup trains a base model (one never taught to chat) while showing it every problem inside a chat template (special markers that present the problem as a user message to a chatbot), then reports the gain under that same template. We show that this setup can make RL look far more effective than it is. The chat template by itself breaks Qwen base models: on the MATH-500 benchmark, Qwen2.5-Math-1.5B drops from 61.5% to 34.8% accuracy, as many answers drift into unrelated text (we call this derailing). RL training under the chat template quickly removes this damage, and that repair is counted as an RL gain. We make this precise with a three-part split of any reported gain: the base model's prompt penalty, the fair gain measured when both models see the same neutral prompt, and the trained model's remaining prompt effect. Acros
    
[^243]: 基准审计器能否胜过“全部标记”策略？用期望损失为评估环境中的缺陷定价

    Does a Benchmark Auditor Beat Flagging Everything? Pricing Defects in Evaluation Environments by Expected Loss

    [https://arxiv.org/abs/2612.49351](https://arxiv.org/abs/2612.49351)

    本文提出 Assay 测试组合，以统一的期望损失尺度为基准审计器的漏检与误报定价，发现其在自建环境上收益巨大，但在预注册的第三方保留集评估中并未胜过“全部标记”这一朴素策略。

    

    基准审计器通常以它们发现了什么来评判，而本文则以“运行该审计器是否优于一个完全忽略其输入的策略”来评判它，并在四个独立性层级上报告其证据。Assay 是一套由 11 个探针族组成、覆盖 16 类缺陷的测试组合，它通过实际执行评估环境，用统一的期望损失尺度为漏检缺陷和误报定价。在一个包含 33 个环境、54 个植入缺陷的开发语料库上，该方法将期望损失从“全部标记”策略的 474.0 降至 57.0（节省 417.0），但其中 25 个环境是作者自己构建的；在 8 个第三方环境中，节省量为 76.0（95% 置信区间为 -4 至 121）。在一项预注册的保留集试点中，针对 87 个 inspect_evals 任务，该测试组合未做出任何发现，也未能捕获 40 个已标注缺陷中的任何一个。在测试组合之外进行的一项范围更窄的重建检查（以同样方式预注册，覆盖 234 个任务）捕获了 29 个已标注任务、产生 2 次误报，但并未胜过“标记所有任务”的策略（节省 59.0，置信区间 -66 至 167）。

    arXiv:2612.49351v1 Announce Type: new  Abstract: Benchmark auditors are usually judged by what they find. We judge one by whether running it beats a policy that ignores its input, and report its evidence at four levels of independence. Assay is a battery of eleven probe families over 16 defect classes that executes an environment and prices missed defects and false alarms on one expected-loss scale. On a development corpus of 33 environments with 54 planted defects it lowers expected loss from 474.0 for flagging everything to 57.0 (saving 417.0), but 25 of those environments are ours, and on the 8 third-party ones the saving is 76.0 (95% CI -4 to 121). In a registered held-out pilot on 87 inspect_evals tasks the battery made no finding and caught none of 40 labelled defects. A narrower rebuild check outside the battery, registered the same way on 234 tasks, caught 29 labelled tasks with 2 false alarms but did not beat flagging every task (saving 59.0, CI -66 to 167). Against 62 $\tau^2
    
[^244]: PAVE：基于成对非对称视图的高效统一医学图像表征学习

    PAVE: Paired Asymmetric Views for Efficient and Unified Medical Image Representation Learning

    [https://arxiv.org/abs/2612.49350](https://arxiv.org/abs/2612.49350)

    PAVE用掩码全局视图与全上下文视图的成对非对称配对取代了DINOv3的多裁剪策略，在MRI、CT、超声和胸部X光等基准上性能超越原方法的同时，将768×768高分辨率训练的GPU显存降低60%、训练时间减少22%。

    

    DINOv3的多裁剪方法使其在高分辨率医学图像上的持续自监督学习（SSL）成本高昂。我们提出了PAVE（用于高效持续自监督学习的成对非对称视图），该方法消除了局部裁剪，将一个掩码全局视图与一个重叠的全上下文视图配对，并为两者复用同一网格的教师补丁目标。在掩码视图中，学生模型仅对可见补丁进行编码，并由一个轻量级预测器估计被掩码补丁的原型分布。在全上下文视图中，学生模型将补丁预测与在相应网格位置插值得到的教师目标进行匹配。在冻结探测评估下，PAVE在涵盖MRI、CT、超声和胸部X光的所有四个单模态基准测试上均显著优于DINOv3方法，在768×768分辨率下将峰值GPU显存降低60%，单步训练时间减少22%。对于联合多模态适配，PAVE-MoE通过渐进式转换来缓解跨模态干扰（摘要原文在此处被截断）。

    arXiv:2612.49350v1 Announce Type: cross  Abstract: DINOv3's multi-crop recipe makes its continued self-supervised learning (SSL) costly on high-resolution medical images. We introduce PAVE (Paired Asymmetric Views for Efficient continued SSL), which eliminates local crops and pairs a masked global view with an overlapping full-context view, reusing one grid of teacher patch targets for both. In the masked view, the student encodes only visible patches, and a lightweight predictor estimates prototype distributions for masked patches. In the full-context view, the student matches patch predictions to teacher targets interpolated at corresponding grid locations. Under frozen probing, PAVE significantly outperforms the DINOv3 recipe on all four single-modality benchmarks spanning MRI, CT, ultrasound, and chest X-ray, cutting peak GPU memory by 60% and step time by 22% at $768 \times 768$. For joint multi-modal adaptation, PAVE-MoE mitigates cross-modal interference by progressively shiftin
    
[^245]: 重访通用在线凸优化

    Revisiting Universal Online Convex Optimization

    [https://arxiv.org/abs/2612.49342](https://arxiv.org/abs/2612.49342)

    该论文提出了一种仅使用单一基础学习器的通用在线凸优化算法，通过引入提升域实现决策与学习率的联合优化，摆脱了对多专家集成框架的依赖，同时达到了一般凸、指数凹和强凸函数的最优遗憾界。

    

    通用在线凸优化旨在在不事先知道函数类型的情况下，同时为多种类型的凸函数获得最优遗憾界。在现有文献中，几乎所有通用算法都遵循两层在线集成框架，即维护 $O(\log T)$ 个专家来处理函数类型的不确定性，并采用元算法来聚合它们的决策。然而，在这种框架中维护多个专家是否是实现通用性不可避免的代价，目前仍不清楚。在本文中，我们开发了一种通用算法，仅使用单一基础学习器即可分别针对一般凸函数、指数凹函数和强凸函数达到最优遗憾界 $O(\sqrt{T})$、$O(d\log T)$ 和 $O(\log T)$。我们的核心思想是引入一个提升域，使决策与学习率能够进行联合优化。在该域内，我们结合了两种二阶正则化……

    arXiv:2612.49342v1 Announce Type: new  Abstract: Universal online convex optimization aims to attain the optimal regret bounds for multiple types of convex functions simultaneously without knowing the function type. In the literature, nearly all universal algorithms follow a two-layer online ensemble framework, which maintains $O(\log T)$ experts to handle uncertainty about the functions and employs a meta-algorithm to aggregate their decisions. However, it remains unclear whether maintaining multiple experts in such a framework is an unavoidable cost of achieving universality. In this paper, we develop a universal algorithm that uses a single base learner to attain the optimal regret bounds of $O(\sqrt{T})$, $O(d\log T)$, and $O(\log T)$ for general convex, exp-concave, and strongly convex functions, respectively. Our key idea is to introduce a lifted domain that enables joint optimization of the decision and the learning rate. Within this domain, we combine two second-order regulariz
    
[^246]: 空间即精炼：基于强时间预测器的门控图算子实现可扩展的时空预测

    Spatial-as-Refinement: Gated Graph Operators over Strong Temporal Predictors for Scalable Spatio-Temporal Forecasting

    [https://arxiv.org/abs/2612.49340](https://arxiv.org/abs/2612.49340)

    该论文提出GraFT框架，将图算子从传统的基础载体重新定位为零初始化门控的残差精炼模块，避免了噪声邻接矩阵在图神经网络时空预测中导致的乘法噪声累积问题。

    

    基于图的时空预测器在每一层编码器中都通过学习到的邻接矩阵来传递信息，以图算子作为基础载体，并在每个深度交错插入时间算子。我们认为，当学习到的邻接矩阵存在噪声时——正如在碎片化传感器网络上常见的情况——这种惯例在结构上是脆弱的。在扰动邻接模型下，我们证明这种基础（substrate）布局会产生一个噪声界，该噪声界会通过所有其他层的算子范数以乘法方式复合累积，因此优化器无法在不丢弃其所携带信号的情况下消除某个糟糕层的影响。我们提出了GraFT，它建立在我们称之为“空间即精炼”（spatial-as-refinement）的结构重排之上：首先由一个针对每个传感器的时间预测器产生完整预测，随后一个小型的α门控图块堆栈通过残差更新 y ← y + α · LN(G(y)) 对其进行精炼，其中每个门控均初始化为零。在相同模型下，这种重排取代……

    arXiv:2612.49340v1 Announce Type: cross  Abstract: Graph-based spatio-temporal forecasters route information through a learned adjacency at every encoder layer, with graph operators as the substrate and temporal operators interleaved at every depth. We argue this convention is structurally fragile when the learned adjacency is noisy, as it often is on fragmented sensor networks. Under a perturbed-adjacency model, we show that substrate placement yields a noise bound that compounds multiplicatively through the operator norms of all other layers, so the optimizer cannot silence one bad layer without discarding the signal it carries. We propose GraFT, built on a structural reordering we call spatial-as-refinement: a per-sensor temporal predictor first produces a complete forecast, and a small stack of $\alpha$-gated graph blocks refines it through residual updates $y \leftarrow y + \alpha \cdot \mathrm{LN}(G(y))$, each gate initialized to zero. Under the same model, this reordering replac
    
[^247]: Assayer：面向边缘设备工具调用型LLM智能体的激进编译与保守发布

    Assayer: Aggressive Compilation, Conservative Release for Tool-Using LLM Agents on Edge Devices

    [https://arxiv.org/abs/2612.49335](https://arxiv.org/abs/2612.49335)

    Assayer是一个跨六层的智能体编译器，它通过统计发布门控（包括任务成功率非劣性检验、禁止写入零容忍防护等）确保边缘设备上LLM智能体部署的行为安全性，使3B活跃参数的混合专家模型任务成功率从81.0%提升到99.7%。

    

    在边缘设备上部署工具调用型LLM智能体意味着在每一层都要进行有损裁剪，从控制流和提示词到权重、推理、模型和解码器，而这些损失是行为层面的：一次未经请求的写入或发送给错误接收者的操作，在困惑度、吞吐量甚至总体准确率上往往是不可见的。我们提出了Assayer，这是一个智能体编译器，其编译优化遍历跨越六个层次，且只有在基于新鲜保留场景的统计发布门控通过后才发布构建版本：包括任务成功率的非劣性检验、针对禁止写入操作的零容忍防护、设备预算约束以及来源审计。在Apple M4 Pro笔记本电脑上进行的十次预注册保留门控运行（共8,980个回合）中，仅配置类优化遍历是以质量换取速度，而改变计算内容的优化遍历则不会：与最强的未编译基线相比——即同一4B模型在完整推理下达到81.0%的任务成功率——一个具有3B活跃参数的混合专家模型经计划-工作流构建后达到了99.7%的任务成功率。

    arXiv:2612.49335v1 Announce Type: new  Abstract: Deploying a tool-using LLM agent on an edge device means lossy cuts at every layer, from control flow and prompts to weights, reasoning, model and decoder, and the losses are behavioral: an unrequested write or a wrong recipient is invisible to perplexity, throughput and often aggregate accuracy. We present Assayer, an agent compiler whose passes span six layers and whose builds ship only after a statistical release gate on fresh held-out scenarios: a non-inferiority test on task success, a zero-tolerance guardrail on prohibited writes, device budgets and a provenance audit. Across ten preregistered held-out gate runs (8,980 episodes) on an Apple M4 Pro laptop, configuration passes alone trade quality for speed, while passes that change what is computed do not: against the strongest uncompiled baseline, the same 4B model with full reasoning (81.0%), a plan-workflow build of a mixture-of-experts model with 3B active parameters scores 99.7
    
[^248]: 每个应用都是一个训练场？面向真实世界LLM应用的奖励设计

    Every App Is a Gym? Reward Design for Real-World LLM Applications

    [https://arxiv.org/abs/2612.49334](https://arxiv.org/abs/2612.49334)

    该论文提出将已部署的LLM应用转化为沙盒训练环境并据此设计奖励，通过约一小时的LoRA训练使小模型在建筑设备表填写任务上超越Claude Sonnet 5.5，且推理成本仅为其1/18。

    

    强化学习（RL）教会模型完成一项任务的效果，取决于奖励对该任务的描述程度。我们认为，已部署的LLM应用是构建此类奖励的天然起点，并在一项任务上研究了这一想法：填写建筑设备表（此处针对阀门）。对于每种设备类型和尺寸，智能体必须在规范说明书中找到获批的制造商，引用提及它们的页面，并标记与承包商标准的偏差。我们将该应用转化为一个沙盒化的练习环境，生成答案预先确定的工程项目，并构建了一个包含部分得分、精确匹配项、引用规则和硬约束的奖励函数，且针对脚本化的作弊捷径进行了审计。大约一小时的LoRA训练使Inkling-2-Mini在留出的生成项目上的精确单元格准确率从70.0%提升至96.5%，而Claude Sonnet 5.5的准确率为92.1%，推理成本仅约为其1/18。在来自四份公开手册的20个单元格上（摘要在此处截断）

    arXiv:2612.49334v1 Announce Type: new  Abstract: Reinforcement learning (RL) teaches a model a job only as well as its reward describes that job. We argue that deployed LLM applications are a natural starting point for building such rewards, and study the idea on one task: filling a construction equipment schedule, here for valves. For each equipment type and size, an agent must find the approved manufacturers in a specification, cite the pages that name them, and flag departures from the contractor's standard. We turn the application into a sandboxed practice environment, generate projects whose answers are written first, and build a reward with partial credit, an exact-match term, a citation rule and hard constraints, audited against scripted shortcuts. About an hour of LoRA training takes Inkling-2-Mini from 70.0% to 96.5% exact-cell accuracy on held-out generated projects, against 92.1% for Claude Sonnet 5.5, at about 1/18 of its inference cost. On 20 cells from four public manuals
    
[^249]: 持续监督，选择性深思：面向判断修订的事件触发元推理

    Continuous Oversight, Selective Deliberation: Event-Triggered Metareasoning for Judgment Revision

    [https://arxiv.org/abs/2612.49322](https://arxiv.org/abs/2612.49322)

    该论文提出轻量级元推理框架 MONITOR，通过预测评审带来的正确性预期增益（同时权衡纠错与误改风险），在固定评审预算下只挑选最值得复核的 LLM 判断进行升级评审，从而以更低计算成本获得更高的判断准确率。

    

    大语言模型（LLM）越来越多地被用作评判者，但对每一个判断都依赖强大的模型在计算上代价高昂。选择性评审通过仅将部分判断从廉价的初始模型升级交由更强模型复核，从而降低这一成本。一个核心挑战在于识别哪些判断能够从评审中受益，因为一个不确定的判断可能依然错误，而一个原本正确的判断反而可能被改错。我们提出了 MONITOR，一个轻量级的元推理框架，它根据评审对正确性的预期提升来分配评审资源。MONITOR 在成对的初始判断与评审后结果上进行训练，预测正确性的预期增益，同时兼顾纠错收益与有害修订两种情形。它在调用评审模型之前先对各个判断进行打分，并在固定的评审预算内选择预测增益最高的判断。在涵盖 LLM 评判与文本分类任务的大量实验中，该方法展现出比……更高的准确率（原文摘要此处截断）。

    arXiv:2612.49322v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used as judges, but relying on a strong model for every judgment is computationally expensive. Selective review reduces this cost by escalating only some judgments from an inexpensive initial model. A central challenge is to identify which judgments will benefit from review, as an uncertain judgment may remain incorrect while an initially correct judgment may be overturned. We propose MONITOR, a lightweight metareasoning framework that allocates review according to its expected improvement in correctness. Trained on paired initial and reviewed outcomes, MONITOR predicts expected gains in correctness, accounting for both error correction and harmful revision. It scores judgments before invoking the reviewer and selects those with the highest predicted gains within a fixed review budget. Comprehensive experiments spanning LLM judgment and text classification demonstrate higher accuracy than rou
    
[^250]: 将预测编码扩展到大语言模型

    Scaling Predictive Coding to Large Language Models

    [https://arxiv.org/abs/2612.49276](https://arxiv.org/abs/2612.49276)

    该论文提出预测误差加权、重球动量和存储层响应三项技术，使预测编码算法能够在深层网络中以线性增长的步数收敛，从而首次将其从两层玩具模型扩展到Transformer乃至大语言模型规模。

    

    预测编码是一种受大脑启发的学习算法，它仅使用局部计算，通过让神经网络的活动收敛到某个能量的最小值来近似梯度。然而，在深度模型中，这种松弛过程无法在实用时间内收敛，这使得基于预测编码的Transformer只能局限于两层玩具模型。我们通过以下观察来解决这一问题：(i) 每一层的预测误差可以用任意正因子加权而不改变收敛时的更新，这使我们能够根据网络到每一层为止对信号的放大程度来设置这些因子，且该放大程度可以用局部信息计算得到；(ii) 重球动量使收敛所需的步数至多随深度线性增长，从而使收敛变得可行。然而，在单精度下，到达早期层的微小变化仍然会因舍入而丢失。为此，我们证明 (iii) 存储每一层的响应……（摘要截断）

    arXiv:2612.49276v1 Announce Type: new  Abstract: Predictive coding (PC) is a brain-inspired learning algorithm that approximates gradients by letting the activities of a neural network settle to a minimum of an energy, using only local computations. In deep models, however, this relaxation does not converge in practical time, making predictive coding-based transformers limited to two-layer toy models. We address this by noting that (i) the prediction error of every layer can be weighted by any positive factor without changing the update at convergence, allowing us to set these factors from how much the network amplifies the signal up to each layer, computed with local information; and (ii) heavy-ball momentum allows settling to converge with a number of steps that grows at most linearly with depth, making convergence feasible. However, in single precision, the small changes reaching early layers are still lost to rounding. To this end, we show that (iii) storing the response of each la
    
[^251]: 不完美匹配下基于混合计数的最优臂识别

    Best-arm identification from pooled counts with imperfect matching

    [https://arxiv.org/abs/2612.49275](https://arxiv.org/abs/2612.49275)

    该论文证明，在结果无处理标签且基线可能不匹配的条件下，对配额不平衡大小进行私有随机化能严格降低最坏情况识别误差——例如四对规模32,768的队列即可达到3%的误差保证，而任何公开规定的不平衡方案至少需要五对。

    

    摘要（arXiv:2612.49275v1，交叉类型）：我们研究在结果不携带处理标签的情况下，如何识别两种处理（治疗方案）中较优的一种。每一对队列接受互补的处理配额，并产生两个独立分开的成功计数。伯努利差距是恒定的，但基线概率可能相差一个在随机化之前即已固定的有界量。我们证明，对配额不平衡的大小进行私有随机化可以严格降低最坏情况误差。对于规模为32,768的队列，在已知差距为1/32、已知基线差异界限为1/64、最小处理份额为四分之一的条件下，在两种划分方案之间做出选择即可使每对预算 $B$ 下的误差低于 $(0.483)^B/2$。而任何公开规定的不平衡幅度序列，即使采用自适应方向和自适应停止，其误差都高于 $(0.49894)^B/2$。因此，采用私有选择时，四对队列即可实现3%的误差保证，而规定的时间表则至少需要五对。当最大的处理……（原文摘要至此截断）

    arXiv:2612.49275v1 Announce Type: cross  Abstract: We study how to identify the better of two treatments when outcomes carry no treatment labels. Each pair of cohorts receives complementary treatment quotas and yields two separate success counts. The Bernoulli gap is constant, but the baseline probabilities may differ by a bounded amount fixed before randomization. We show that privately randomizing the size of the quota imbalance can strictly reduce worst-case error. For cohorts of size 32,768, a known gap of $1/32$, a known baseline discrepancy bound of $1/64$ and a minimum treatment share of one quarter, a choice between two splits achieves error below $(0.483)^B/2$ for every pair budget $B$. Every publicly prescribed sequence of imbalance magnitudes has error above $(0.49894)^B/2$, even with adaptive orientations and stopping. Four pairs thus suffice for a three percent error guarantee with private choices, whereas prescribed schedules need at least five. When the largest treatment
    
[^252]: 基于深度学习的马尔可夫完美行业动态

    Markov Perfect Industry Dynamics with Deep Learning

    [https://arxiv.org/abs/2612.49269](https://arxiv.org/abs/2612.49269)

    本文提出一种深度学习方法，能在几分钟内准确求解拥有数百家异质性企业的行业中的马尔可夫完美均衡，突破了动态寡头垄断模型的计算瓶颈。

    

    动态寡头垄断模型是评估竞争与政府政策如何塑造市场结构演变的核心工具。然而，其在实证研究中的应用一直受到计算复杂性的制约，即在拥有众多异质性企业的行业中求解马尔可夫完美均衡的计算成本极高。我们开发了一种深度学习方法，利用神经网络跨行业状态学习均衡价值函数和策略函数的能力，同时保留了原始均衡的信息结构与策略环境。在经典的质量阶梯模型中，我们的方法能够在几分钟内准确逼近拥有数百家企业的行业的均衡。我们利用该方法良好的可扩展性重新审视了两个经济学问题。其一，企业需要追踪多少关于竞争对手的信息才能做出近乎最优的投资决策？我们发现，关于竞争对手分布的详细信息……

    arXiv:2612.49269v1 Announce Type: cross  Abstract: Dynamic oligopoly models are central to assessing how competition and government policies shape the evolution of market structure. Their empirical application, however, has been constrained by the computational complexity of solving Markov perfect equilibrium in industries with many heterogeneous firms. We develop a deep learning method that exploits the ability of neural networks to learn equilibrium value and policy functions across industry states while preserving the information structure and strategic environment of the original equilibrium. In the canonical quality ladder model, our method accurately approximates equilibria in industries with hundreds of firms in minutes. We use the scalability of our method to revisit two economic questions. First, how much information about their competitors do firms need to track to make nearly optimal investment decisions? We find that detailed information about the distribution of competitor
    
[^253]: 传感器故障下多模态生理信号的可靠性感知神经模糊学习

    Reliability-Aware Neuro-Fuzzy Learning for Multimodal Physiological Signals Under Sensor Failure

    [https://arxiv.org/abs/2612.49263](https://arxiv.org/abs/2612.49263)

    该论文提出一种可靠性感知的条件门控神经模糊模型，将生理描述符的自适应高斯隶属度表示与小波尺度图卷积特征融合，用于传感器故障下的多模态生理信号情感预测，并通过边际界限分析证明门控仅能在约16%的案例中改变等权融合决策，且性能提升微乎其微。

    

    当可穿戴传感器发生故障时，模糊机器学习能在多大程度上改变情感预测？我们分析了来自15名WESAD参与者的1,060个时间窗口，使用了心电图、皮肤电活动、呼吸和肌电四种信号。一个条件门控将这四种信号的两种表示结合起来：一个分支将20个生理描述符编码为100个自适应高斯隶属度，另一个分支从小波尺度图中学习64个卷积特征。我们使用105个内部训练集在参与者级别的折外预测上进行训练，并在完整记录、传感器缺失记录和含噪声记录三种情况下进行评估。边际界限分析识别出9,540个窗口-条件案例中的8,019个（84.06%），在这些案例中任何允许的门控设置都无法改变等权融合的决策。拟合的门控改变了210个决策，其中纠正了97个错误，同时引入了81个新错误。参与者平均宏观F1为0.63319，而等权融合为0.63241（差异为0.00078，配对95%自助置信区间……

    arXiv:2612.49263v1 Announce Type: new  Abstract: How often can fuzzy machine learning change an affect prediction when wearable sensors fail? We analyzed 1,060 windows from 15 WESAD participants using electrocardiography, electrodermal activity, respiration and electromyography. A conditional gate combined two representations of these four signals. One branch encoded 20 physiological descriptors as 100 adaptive Gaussian memberships. The other learned 64 convolutional features from wavelet scalograms. We trained it on participant-level out-of-fold predictions using 105 inner training sets and evaluated intact, missing-sensor and noisy recordings. A margin bound identified 8,019 of 9,540 window-condition cases (84.06%) in which no permissible gate setting could change the equal-fusion decision. The fitted gate changed 210 decisions, correcting 97 errors and introducing 81. Mean participant macro-F1 was 0.63319 versus 0.63241 for equal fusion (difference 0.00078, paired 95% bootstrap inte
    
[^254]: Akili：在语言模型记忆受限条件下的先验接触识别

    Akili: Recognition of Prior Exposure Under Bounded Language Model Memory

    [https://arxiv.org/abs/2612.49257](https://arxiv.org/abs/2612.49257)

    该论文提出了 Akili 框架，将语言模型的“先验接触”（某信息是否出现在上下文中）与“精确召回”（能否复现其对应值）形式化地区分开，并通过线性探针实验证明：即使在精确召回失败且注意力受限的情况下，模型仍能在行为层面识别信息是否曾被提供过。

    

    当语言模型无法复现某个事实时，它是应该检索自身的历史记录，还是报告用户从未提供过该信息？本文将“先验接触”形式化为某个地址在上下文中的成员关系，并将其与对相关值的精确召回区分开来。我们推导出了理想化地址的存储比较方法，以及在错误否认情形下进行检索的盈亏平衡条件。在合成英语事实的初步实验中，线性探针在精确召回失败之后仍能区分“已提供”与“未提供”的事实。在 Qwen3.5-0.8B-Base 中限制注意力后，探针的 AUROC 从 500 个填充词元时的 0.944 下降到 2,000 个词元时的 0.802。在 Mamba-370M 中，探针在 8,000 个词元时达到了 0.956，而此时仅凭真实答案的似然得分即为 0.952。这些结果支持在行为层面区分“接触”与“精确召回”这两种状态。至于探针能否独立于关于该值的残留信息来识别这种关联，这一问题仍悬而未决。

    arXiv:2612.49257v1 Announce Type: new  Abstract: When a language model cannot reproduce a fact, should it search its history or report that the user never supplied it? We formalize prior exposure as membership of an address in a context and separate it from exact recall of the associated value. We derive a storage comparison for idealized addresses and a break-even condition for retrieval under false denials. In preliminary experiments on synthetic English facts, linear probes distinguished supplied from absent facts after exact recall failed. With attention restricted in Qwen3.5-0.8B-Base, probe $\mathrm{AUROC}$ fell from $0.944$ at $500$ filler tokens to $0.802$ at $2{,}000$. In Mamba-370M, it reached $0.956$ at $8{,}000$ tokens, where the true answer's likelihood alone scored $0.952$. These results support a behavioral distinction between exposure and exact recall. They leave open whether a probe can recognize the association independently of residual information about its value.
    
[^255]: 面向电力系统非技术性损失检测的可解释机器学习

    Explainable Machine Learning for Non-Technical Loss Detection in Power Systems

    [https://arxiv.org/abs/2612.49254](https://arxiv.org/abs/2612.49254)

    该研究在真实配电数据上结合基于Transformer的模型与Shapley值、置换重要性等可解释性技术，实现可解释的非技术性损失（窃电）检测，为电力公司提供可操作的洞察。

    

    非技术性损失（NTL），如窃电或计量异常，仍然是电力配电系统面临的持续性挑战，会导致巨额经济损失和运营效率低下。在本研究中，我们通过引入可解释机器学习（ML）技术并评估新兴模型架构，扩展了此前关于NTL检测的研究工作。我们使用来自希腊配电网络运营商（HEDNO）的真实数据集，对从传统电表收集的用电数据进行了深入分析。除传统模型外，我们还评估了现代基于Transformer的架构在捕捉用电数据中复杂时序趋势方面的潜力。这项工作的关键创新在于其对可解释性的关注：我们整合了Shapley值和置换重要性来解释模型预测，为电力公司和领域专家提供可操作的洞察。我们的实验

    arXiv:2612.49254v1 Announce Type: new  Abstract: Non-Technical Losses (NTLs), such as electricity theft or metering irregularities, remain a persistent challenge for power distribution systems, leading to substantial financial losses and operational inefficiencies. In this study, we extend previous work on NTL detection by incorporating explainable machine learning (ML) techniques and evaluating emerging model architectures. Using a real-world dataset from the Hellenic Electricity Distribution Network Operator (HEDNO), we perform an in-depth analysis of consumption data collected from traditional meters. Beyond conventional models, we evaluate the potential of modern transformer-based architectures in capturing complex sequential trends in consumption. A key novelty of this work lies in its focus on explainability: we integrate Shapley values and Permutation Importance to interpret model predictions, offering actionable insights to utility providers and domain experts. Our experimental
    
[^256]: 冻结反射与情景子目标：基于紧凑型JEPA的零样本分层控制

    Frozen Reflexes and Episodic Subgoals: Zero-Shot Hierarchical Control with a Compact JEPA

    [https://arxiv.org/abs/2612.49238](https://arxiv.org/abs/2612.49238)

    OS-JEPA通过将无奖励世界模型、冻结的可读自我中心反射规则与情景图子目标规划相解耦，仅在空房间中训练即实现了零样本分层控制，在八个非FourRooms任务上取得100%的测试成功率。

    

    紧凑的潜在预测、习得的运动反射与情景规划能否在不牺牲零样本迁移能力的前提下实现解耦？我们通过OS-JEPA来研究这一问题——这是一个仅在MiniGrid空房间中训练的模块化智能体，没有示范、没有手工编写的导航规则，测试时也不进行权重更新，并且我们发现其参考控制器在控制阶段从不需要预测器。一个无奖励的世界模型将补丁编码器与门控局部预测器（在RGB图像上共60,680个权重参数）相结合。一个简化的预期分类器系统（ACS2-ego）通过在小空房间中的试错学习27到35条可读的自我中心规则，然后将其冻结。一个情景图将这些冻结的反射分配给相邻的子目标，并在没有物体标签的情况下触发通用的交互原语。在五个全新的随机种子上，以预先固定的成功标准进行评估，该智能体在所有八个非FourRooms任务上解决了100%的测试回合……（摘要原文在此处截断）

    arXiv:2612.49238v1 Announce Type: new  Abstract: Can compact latent prediction, learned motor reflexes and episodic planning be decoupled without sacrificing zero-shot transfer? We study this question with OS-JEPA, a modular agent trained in MiniGrid exclusively in empty rooms, with no demonstrations, no hand-coded navigation rules and no test-time weight updates, and find that its reference controller never needs the predictor at control time. A reward-free world model pairs a patch encoder with a gated local predictor (60,680 weights on RGB images). A simplified anticipatory classifier system (ACS2-ego) learns 27 to 35 readable egocentric rules by trial and error in a small empty room, then freezes them. An episodic graph assigns adjacent subgoals to these frozen reflexes and triggers a generic interaction primitive without object labels. On five fresh seeds, evaluated with success criteria fixed in advance, the agent solves 100% of test episodes on all eight non-FourRooms tasks and 
    
[^257]: SLMCoach：面向高效小语言模型推理的具有跨轮次复用能力的上下文自适应LM-Head缓存

    SLMCoach: Context-Adaptive LM-Head Caching with Cross-Turn Reuse for Efficient Small Language Model Inference

    [https://arxiv.org/abs/2612.49216](https://arxiv.org/abs/2612.49216)

    SLMCoach通过利用多轮对话间的上下文连续性，自适应地缓存并跨轮次复用LM-head行，显著降低小语言模型推理中的内存占用与数据移动开销。

    

    小语言模型（SLM）已成为在边缘设备上实现隐私保护、低延迟人工智能的有前景的解决方案。然而，SLM推理仍受内存占用和数据移动开销的制约，其中依赖词表的语言建模头（LM-head）构成了重大瓶颈。现有的词表缩减方法能够降低这些成本，但通常将查询独立处理，忽略了多轮交互中固有的时间局部性，从而错失了跨轮次复用LM-head行的机会。为解决这一局限，我们提出了跨轮次LM-head缓存问题，并引入SLMCoach——一个用于高效多轮SLM推理的上下文自适应框架。通过利用对话轮次间的上下文连续性，SLMCoach选择性地保留具有高复用潜力的LM-head行，并增量更新一个受预算约束的缓存，从而减少冗余的参数搬运开销。

    arXiv:2612.49216v1 Announce Type: new  Abstract: Small language models (SLMs) have emerged as a promising solution for privacy-preserving, low-latency artificial intelligence on edge devices. However, SLM inference remains constrained by memory footprint and data-movement overhead, with the vocabulary-dependent language modeling head (LM-head) constituting a substantial bottleneck. Existing vocabulary-reduction methods reduce these costs but typically treat queries independently, overlooking the temporal locality inherent in multi-turn interactions and missing opportunities to reuse LM-head rows across turns. To address this limitation, we formulate the cross-turn LM-head caching problem and introduce SLMCoach, a context-adaptive framework for efficient multi-turn SLM inference. By exploiting contextual continuity across dialogue turns, SLMCoach selectively retains LM-head rows with high reuse potential and incrementally updates a budget-constrained cache, reducing redundant parameter 
    
[^258]: 反馈在衡量模型回退中的价值

    The Value of Feedback in Measuring Model Regressions

    [https://arxiv.org/abs/2612.49212](https://arxiv.org/abs/2612.49212)

    该论文证明了一轮反馈即可达到估计模型回退的极小极大最优 1/ρ 调用复杂度，而预先规划所有调用需额外付出 1+log min{N, 1/ρ} 的对数代价因子，且提出的两批估计器在实践中相比平衡采样降低了 17.2% 的 RMSE。

    

    一个模型可以在整体上取得改进，同时却在某些问题上变得更不可靠。我们研究需要多少次调用才能估计成功概率的平均下降量（将增益计为零）。设 ρ 为在包含 N 个问题的问题库上“旧成功配对新失败”这类翻转的频率上界。当翻转罕见且误差与 ρ 成正比但低于 ρ/2 时，一轮反馈即可达到极小极大意义下 1/ρ 量级的调用次数。即使已知配对结果的精确总体频率，预先规划所有调用也需要付出 1+log min{N, 1/ρ} 量级的额外代价因子。在更高精度要求下，当顺序方式的成本已趋于稳定后，预先规划的成本仍会随问题库规模继续增长。在使用新收集的选择概率进行的模拟中，我们的两批估计器相比平衡采样将平均 RMSE 降低了 17.2%。在两项自由回答研究中，提前停止策略表现更好，但当翻转罕见时，它可能几乎漏掉全部损失。

    arXiv:2612.49212v1 Announce Type: new  Abstract: A model can improve overall while becoming less reliable on some questions. We ask how many calls suffice to estimate the average drop in success probability, counting gains as zero. Let $\rho$ bound the frequency of an old success paired with a new failure on a bank of $N$ questions. For rare flips and error proportional to $\rho$ but below $\rho/2$, one round of feedback attains the minimax order $1/\rho$ of calls. Planning all calls in advance costs an extra factor of order $1+\log\min\{N,1/\rho\}$, even given exact aggregate frequencies of paired outcomes. At higher precision, preplanned cost can keep growing with bank size after sequential cost stabilizes. In simulations with newly collected choice probabilities, our two-batch estimator reduces mean RMSE by 17.2% over balanced sampling. Early stopping does better in two free-response studies but can miss nearly all the loss when flips are rare.
    
[^259]: 指数族识别参数化模型可辨识性的充分条件

    Sufficient Conditions for the Identifiability of Exponential-Family Recognition-Parametrised Models

    [https://arxiv.org/abs/2612.49199](https://arxiv.org/abs/2612.49199)

    本文针对指数族识别参数化模型，建立了潜变量能够从多个观测中被可靠辨识的广泛充分条件，为复杂非线性模型中的统计可辨识性提供了理论保证。

    

    对于动物以及其他仅通过感官体验环境的智能体而言，世界中最相关的属性往往无法被直接测量。相反，这些属性必须从感官输入中被发现和追踪。从统计学角度来看，这些感兴趣的对象因此是潜变量，只能通过它们对直接观测的影响来恢复。因此，它们能否被可靠地发现这一问题，与统计可辨识性问题紧密相关——在缺乏强参数化假设的情况下，这一性质在复杂非线性模型中一直难以证明。本简报建立了广泛的条件，在这些条件下，当统计模型是识别参数化的（即模型由潜变量关于单个观测的条件分布的参数化形式来定义，而非通过生成模型来定义）时，潜变量可以从它们对多个观测的影响中被辨识出来。

    arXiv:2612.49199v1 Announce Type: cross  Abstract: For animals and other agents that experience their environments only through their senses, the most relevant properties of the world are rarely directly measurable. Instead, they must be discovered and tracked from sensory inputs. Statistically, the objects of interest are therefore latent variables, recoverable only through their influence on the direct observations. Thus, the question of whether or not they can be discovered reliably is tightly related to that of statistical identifiability, a property that has been challenging to demonstrate in complex nonlinear models without strong parametric assumptions. This note establishes broad conditions under which latent variables can be identified from their influence on multiple observations, when the statistical model is recognition-parametrised; that is, when the model is defined by parametrised conditionals on the latent given individual observations, rather than through the generativ
    
[^260]: 双中心之谈：理解与改进流模型的奖励微调

    A Tale of Two Centers: Understanding and Improving Reward Fine-Tuning of Flow Models

    [https://arxiv.org/abs/2612.49175](https://arxiv.org/abs/2612.49175)

    该论文受分数中心化启发，形式化了奖励微调应满足的偏移不变性与逐点奖励上升两个关键性质，以理解并改进流模型在CFG、离策略rollout和少步生成等实际场景下的奖励微调稳定性。

    

    基于奖励的微调对于对齐流模型和少步模型至关重要，能够提升它们在下游任务上的性能。实际应用需要支持带无分类器引导（CFG）的rollout、离策略rollout以及少步模型。CFG能显著提升样本质量，离策略训练允许对相同样本进行多次更新，而少步模型则能实现实时生成。然而，这些设置使微调变得复杂，因为rollout是由引导速度、较早的策略或少数几个大步幅跳跃生成的，而非由当前模型自身的速度生成。相对于该速度进行的更新可能会引入与奖励无关的力，并使训练不稳定。受分数中心化（Score Centering）的启发，我们形式化了两个关键性质，即偏移不变性与逐点奖励上升。前者要求当用于某个中间状态的奖励相等时，该状态处的期望更新应为零；后者要求更新（原文摘要在此处截断）

    arXiv:2612.49175v1 Announce Type: new  Abstract: Reward-based fine-tuning is central to aligning flow models and few-step models, improving their performance on downstream tasks. Practical use requires support for rollouts with classifier-free guidance (CFG), off-policy rollouts, and few-step models. CFG substantially improves sample quality, off-policy training allows multiple updates on the same samples, and few-step models enable real-time generation. However, these settings complicate fine-tuning because rollouts are generated by a guided velocity, an earlier policy, or a few large jumps, not by the velocity of the current model. Updates relative to this velocity can add a reward-independent force and destabilize training. Inspired by Score Centering, we formalize two key properties, namely offset invariance and pointwise reward ascent. The former requires the expected update at each intermediate state to vanish when the rewards used for it are equal. The latter requires the update
    
[^261]: 超越内核：大语言模型推理引擎中滑动窗口注意力缺陷的实证研究

    Beyond the Kernel: An Empirical Study of Sliding-Window Attention Defects in LLM Inference Engines

    [https://arxiv.org/abs/2612.49167](https://arxiv.org/abs/2612.49167)

    该论文首次对七个主流大模型推理引擎中滑动窗口注意力相关缺陷进行了大规模实证研究，识别出636个经验证的缺陷，发现其中仅9%位于注意力内核，大多数集中在键值缓存管理和后端胶水代码中，且约39%为产生看似合理但错误输出的静默缺陷。

    

    滑动窗口注意力和注意力锚点已成为开放权重语言模型的标准配置，各大推理引擎都不得不将它们改造性地融入其内核、键值缓存和投机解码路径中。据我们所知，我们报告了首个针对由此产生的缺陷的实证研究。我们从七个推理技术栈（vLLM、SGLang、Hugging Face Transformers、FlashInfer、FlashAttention、TensorRT-LLM 和 llama.cpp）的 3,171 个 GitHub issue 和 pull request 中识别出 636 个经过验证的缺陷；通过作者标注的样本验证，该集合的精确度为 98%，且我们的估计表明这一数字还只是下限。只有 9% 的缺陷位于注意力内核中。大多数缺陷位于键值缓存管理（45%）以及连接后端与引擎其余部分的胶水代码（27%）中。大约五分之二（39%）的缺陷是静默的，即引擎持续运行并产生看似合理但实际错误的输出，而这种静默性远非均匀分布……

    arXiv:2612.49167v1 Announce Type: cross  Abstract: Sliding-window attention and attention sinks have become standard in open-weight language models, and every major inference engine has had to retrofit them into its kernels, key-value caches and speculative decoding paths. We report what is, to our knowledge, the first empirical study of the defects this has produced. From 3,171 GitHub issues and pull requests across seven inference stacks (vLLM, SGLang, Hugging Face Transformers, FlashInfer, FlashAttention, TensorRT-LLM and llama.cpp) we identify 636 verified defects; an author-labelled sample puts the precision of this set at 98%, and our estimates suggest it is a lower bound. Only 9% of the defects live in attention kernels. Most are in key-value cache management (45%) and in the glue code that connects backends to the rest of the engine (27%). About two in five (39%) are silent, meaning the engine keeps running and produces plausible but wrong output, and silence is far from evenly
    
[^262]: Loocas：一个用于全球天气预报的灵巧小型循环神经网络

    Loocas: a skillful small looped neural network for global weather forecasting

    [https://arxiv.org/abs/2612.49145](https://arxiv.org/abs/2612.49145)

    Loocas通过在每步预报中让大气状态四次循环通过同一小组Transformer与卷积模块，仅用990万参数就实现了高精度全球天气预报，证明了权重复用可以替代堆叠层数来获得模型深度。

    

    数值天气预报模型通过反复应用相同的方程来预报大气。而学习型Transformer天气模型大多走了另一条提升技能的路径：它们堆叠更多层，每层拥有各自的权重，参数量已增长到数亿甚至数十亿。我们探究学习型模型是否也能通过复用来获得深度。在每一个预报步骤中，Loocas将大气状态四次通过相同的一小组模块：两个连接全球各地的Transformer模块，以及两个细化精细结构的卷积模块。它仅用990万参数即可在全球1.4度网格上预测69个变量。在受控实验中，以固定循环次数训练比随机抽取循环次数训练的误差低3%至5%。在同等参数规模下，循环模型比不共享权重的模型准确率约高2%。让循环同时在完整网格分辨率下运行进一步降低……（原文摘要在此处截断）

    arXiv:2612.49145v1 Announce Type: cross  Abstract: A numerical weather model forecasts the atmosphere by applying the same equations again and again. Learned transformer weather models have mostly taken another path to skill: they stack more layers, each with its own weights, and have grown to hundreds of millions or billions of parameters. We ask whether a learned model can also gain depth by reuse. In every forecast step, Loocas passes the state of the atmosphere four times through the same few blocks: two Transformer blocks that connect all places on the globe, and two convolutional blocks that refine the fine detail. It predicts 69 variables on a global 1.4{\deg} grid with only 9.9 million parameters. In controlled experiments, training the loop with a fixed number of passes gives 3 to 5% lower errors than drawing the number at random. At equal size, the looped model is about 2% more accurate than one without shared weights. Letting the loop also work at full grid resolution lowers
    
[^263]: 共享权重，不均衡遗忘：循环语言模型中的机器遗忘

    Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models

    [https://arxiv.org/abs/2612.49111](https://arxiv.org/abs/2612.49111)

    该研究揭示了循环语言模型中因权重共享引发的跨循环知识迁移会导致机器遗忘在不同循环间不均衡（被遗忘的事实可通过改变循环次数被重新唤起），并提出了通过对选定循环的NPO损失取平均的LoopNPO方法，以在所有循环上实现一致的遗忘效果。

    

    循环语言模型通过反复应用一个Transformer层块来扩展测试时的计算。尽管各循环之间共享权重，我们发现模型可以通过运行更少或更多的循环，重新回忆起那些看似已被遗忘的事实。在TOFU数据集上，负偏好优化（NPO）在Ouro-2.6B模型中无论监督哪个循环都能诱导遗忘，但无法在全部四个循环中同时生效。即使我们仅在循环4注入并遗忘事实，其中部分事实在循环1中仍然可以被访问。我们在四种不同的遗忘目标以及所研究的五个模型家族中的四个里，都观察到跨循环的不均衡遗忘现象。这一现象同样延伸到预训练期间获得的知识。我们的对照实验表明，权重共享促进了跨循环的知识迁移。然而，在Ouro模型上，最终循环处的遗忘是随着更新块的连续多次应用而逐步累积的。我们提出了LoopNPO，该方法对选定循环上的NPO损失取平均。在Ouro-2.6B上，LoopNPO实现了……（摘要在此处截断）

    arXiv:2612.49111v1 Announce Type: cross  Abstract: Looped language models scale test-time computation by repeatedly applying a block of transformer layers. Despite weight sharing across loops, we find that a model can recall seemingly forgotten facts by running for fewer or more loops. On TOFU, negative preference optimization (NPO) induces forgetting at whichever loop we supervise in Ouro-2.6B, but not at all four loops. Even when we inject and unlearn facts only at loop 4, some remain accessible at loop 1. We observe uneven forgetting across loops with four different unlearning objectives and in four of the five model families we study. This phenomenon also extends to knowledge acquired during pretraining. Our controlled experiments show that weight sharing facilitates cross-loop transfer. However, on Ouro, forgetting at the final loop builds up over successive applications of the updated block. We propose LoopNPO, which averages NPO losses at selected loops. On Ouro-2.6B, LoopNPO ac
    
[^264]: 基于街景图像的建筑能效自动预检

    Automated Pre-Inspection of Building Energy Efficiency from Street-View Imagery

    [https://arxiv.org/abs/2612.48949](https://arxiv.org/abs/2612.48949)

    本文提出HOVE多模态框架，通过融合街景图像的监督视觉特征与视觉语言模型提取的语义属性，并利用可观测性感知门控机制按立面可见性加权各属性，实现从建筑外观自动预测与EPC一致的能效等级，在3,912栋英国建筑数据集上比纯视觉基线提升最多3.1个百分点。

    

    大规模维护国家住房存量受到现场能效证书检查成本的制约。基于图像的方法无法替代正式的EPC评估，因为隔热性能和建筑设备等属性从建筑外部是不可见的。然而，能效中可见的部分为自动化预检提供了强有力的信号。本文提出了HOVE，这是一个多模态框架，通过融合监督视觉特征与视觉语言模型（VLM）提取的语义属性，从街景图像中预测与EPC一致的能效等级。HOVE引入了可观测性感知门控机制，根据每个属性在建筑立面上的可见程度对其进行加权，并采用带有KL散度一致性损失的分层双头分类。在包含3,912栋英国建筑的数据集上，HOVE的性能比纯视觉监督基线高出最多3.1个百分点，并超过了零样本和LoRA微调的方法。

    arXiv:2612.48949v1 Announce Type: cross  Abstract: Maintaining national housing stocks at scale is constrained by the cost of in-person Energy Performance Certificate (EPC) inspections. Image-based methods cannot replace formal EPC assessment, since attributes such as insulation and building services are not visible from the exterior. However, the visible component of energy efficiency provides a strong signal for automated pre-inspection. This paper presents HOVE, a multi-modal framework that predicts EPC-aligned efficiency ratings from street-view imagery by fusing supervised visual features with semantic attributes extracted by a vision-language model (VLM). HOVE introduces observability-aware gating, which weights each attribute by its facade visibility, and hierarchical dual-head classification with a Kullback-Leibler consistency loss. On the dataset of 3,912 UK buildings, HOVE outperforms supervised visual-only baselines by up to 3.1 percentage points and exceeds zero-shot and Lo
    
[^265]: 基于信息的特征遗忘：可信AI的量子启发视角

    Information-based feature unlearning: A quantum-inspired perspective on trustworthy AI

    [https://arxiv.org/abs/2612.48861](https://arxiv.org/abs/2612.48861)

    该论文提出一种基于张量网络的量子启发特征遗忘框架，能够在信用评分等高风险可信AI场景中，识别并选择性抑制训练模型中敏感属性及其代理信息，同时保留任务相关的预测能力。

    

    机器学习系统日益影响具有重大后果的决策，而在这些决策中，仅有准确性是不够的。要成为可信的AI，需要透明度、偏见控制以及关于所学决策机制的可审计证据。我们引入张量网络（TNs）作为一种基于信息的可解释AI方法，它提供了对特征相关性和所学关联的模型内在访问能力，补充了传统的事后解释方法。在张量网络此前在特征分析、模型简化和鲁棒性方面应用的基础上，我们开发了一个特征遗忘与移除的框架。以欧盟《人工智能法案》下的代表性高风险应用——信用评分为例，我们研究了与敏感属性及其代理变量相关的信息能否在训练后的模型中被识别，并在保留任务相关预测信息的同时被选择性抑制。这将可解释性不仅仅定位为一种事后……（原文在此处截断）

    arXiv:2612.48861v1 Announce Type: new  Abstract: Machine learning systems increasingly influence high-impact decisions where accuracy alone is insufficient. To be trustworthy, AI requires transparency, bias control, and auditable evidence about learned decision mechanisms. We introduce Tensor Networks (TNs) as an information-based approach to explainable AI that provides model-intrinsic access to feature relevance and learned correlations, complementing conventional post-hoc explanation methods. Building on previous TN applications to feature analysis, model reduction, and robustness, we develop a framework for feature unlearning and removal. Using credit scoring as a representative high-risk application under the EU AI-Act, we study whether information associated with sensitive attributes and their proxies can be identified in the trained model and selectively suppressed while preserving task-relevant predictive information. This positions explainability not merely as retrospective ju
    
[^266]: Youtu-VL-GUI：面向高性能计算机使用的紧凑型纯GUI智能体

    Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use

    [https://arxiv.org/abs/2612.48633](https://arxiv.org/abs/2612.48633)

    Youtu-VL-GUI是一个开源的紧凑型纯GUI计算机使用智能体，仅通过截图、鼠标和键盘控制macOS、Windows和Ubuntu三大操作系统，探索了开放模型在完全不依赖shell和应用API的情况下仅凭屏幕操作所能达到的性能上限。

    

    我们推出了Youtu-VL-GUI，这是一个开源的纯GUI计算机使用智能体，它采用紧凑型模型，仅通过屏幕截图、鼠标和键盘来控制macOS、Windows和Ubuntu系统。大语言模型如今不仅被要求回答问题，还被要求操作计算机，而现有的研究工作遵循两条路线：面向CLI的智能体通过shell、脚本和命令行工具执行操作，而面向GUI的智能体则感知屏幕并使用鼠标和键盘进行操作。我们选择GUI路线，因为它不需要任何超出界面软件已为人类所提供的功能，同时将智能体置于用户可以观察、中断和纠正的共享屏幕之上。然而，在纯GUI控制方式下，开放模型仍然落后于闭源系统，而且开放模型所发表的最强结果往往依赖于shell或应用API，这就留下了一个悬而未决的问题：仅凭屏幕操作，开放模型究竟能达到怎样的水平。我们构建了其结果可由程序验证的任务……

    arXiv:2612.48633v1 Announce Type: cross  Abstract: We present Youtu-VL-GUI, an open GUI-only computer-use agent that uses a compact model and controls macOS, Windows, and Ubuntu through screenshots, a mouse, and a keyboard alone. Large language models are increasingly asked not only to answer questions but to operate computers, and existing efforts follow two routes: CLI-oriented agents act through shells, scripts, and command-line tools, whereas GUI-oriented agents perceive the screen and act with a mouse and keyboard. We pursue the GUI route because it requires nothing beyond the interface software already offers to humans, while placing the agent on a shared screen that the user can watch, interrupt, and correct. Open models, however, still trail closed systems under GUI-only control, and their strongest published results often rely on shells or application APIs, which leaves open how far the screen alone can take an open model. We build tasks whose outcome a program can check, and 
    
[^267]: 源于单一特征值的双下降普适定律

    Universal law of double descent from a single eigenvalue

    [https://arxiv.org/abs/2612.47897](https://arxiv.org/abs/2612.47897)

    该论文证明了凸学习中的双下降现象由单一特征值“复制子”统一支配，其倒数放大模型误差，复制子为零对应误差峰值与堵塞相变，从而给出了双下降的普适定律。

    

    随着机器学习模型规模的增大，其在新数据上的误差可以先下降，然后上升至一个峰值（此时模型恰好能拟合其训练数据），随后再次下降。针对这种“双下降”现象的解释因模型而异。在本研究中，我们证明了在凸学习中，该现象源于单一特征值——“复制子”，它度量了自旋玻璃理论中复制对称性的稳定性。其倒数会放大模型的误差以及模型对数据替换的响应。当正则化趋于消失且各特征相互独立、方差相等时，复制子等于参数数量与活跃约束数量之间的相对差。当二者恰好相等时，复制子消失，从而产生误差峰值；随后复制子再次增长，产生第二次下降。该峰值是一个堵塞相变，此时模型触及了复制对称性破缺的边界。该定律适用于以训练样本作为约束的监督学习，以及以系统统计……

    arXiv:2612.47897v1 Announce Type: cross  Abstract: As a machine-learning model grows, its error on new data can decrease, rise to a peak where the model just fits its training data, and decrease again. Explanations of this double descent differ between models. Here we show that in convex learning it follows from a single eigenvalue, the replicon, which measures the stability of replica symmetry in spin-glass theory. Its inverse amplifies a model's error and its response to replaced data. For vanishing regularization and independent features of equal variance the replicon equals the relative difference between the numbers of parameters and active constraints. It vanishes where they coincide, producing the peak, and grows again, producing the second descent. The peak is a jamming transition, where the model touches the boundary of replica symmetry breaking. The law holds for supervised learning, with training samples as constraints, and maximum-likelihood learning, with the system's stat
    
[^268]: 为时序链路预测解锁预计算能力

    Unlocking Precomputation for Temporal Link Prediction

    [https://arxiv.org/abs/2612.47049](https://arxiv.org/abs/2612.47049)

    LightTGL 通过在训练前一次性预计算查询与历史交互的比较特征（节点活动、节点对历史、间接链接和属性匹配），并用提升树预测器加轻量神经分支的组合进行评分，在 14 个图上的时序链路预测中达到 89.68% 的平均归纳 AP，在每个图上均超越最佳基线 2.79 个百分点。

    

    时序图模型可以在一次性检索节点的历史交互之后，仍把大部分训练时间耗费在反复处理这些交互上。我们探究的问题是：查询与其历史之间的哪些比较可以在拟合预测器之前一次性预先计算完成。LightTGL 按时间顺序构建节点活动、节点对历史、间接链接和属性匹配特征，并用提升树对完整特征集进行评分。尽管扩展特征集能改善平均排名，但它也会颠倒一部分原本正确的决策。因此，我们将该细粒度树与一个在紧凑的 122 列特征子集上运行的第二预测器相结合，并添加轻量级神经分支，将候选节点与最近交互及邻居属性进行匹配。在 14 个图上，仅两个基础预测器就达到了 89.22% 的平均归纳平均精度（AP）。完整模型达到 89.68%，在每个图上均比最佳外部基线高出 2.79 个百分点。

    arXiv:2612.47049v1 Announce Type: new  Abstract: A temporal graph model can retrieve a node's past interactions once and still spend most of its training time processing them repeatedly. We ask which comparisons between a query and its history can be computed once before fitting a predictor. LightTGL constructs node activity, pair history, indirect links, and attribute matches in chronological order and scores the full feature set with a boosted tree. Although expanding the feature set improves average ranking, it also reverses a fraction of correct decisions. We therefore pair the detailed tree with a second predictor operating on a compact 122-column subset, and add lightweight neural branches to match candidates against recent interactions and neighbor attributes. Across 14 graphs, the two base predictors alone achieve a mean inductive average precision (AP) of 89.22%. The complete model reaches 89.68%, outperforming the best external baseline on each graph by 2.79 percentage points
    
[^269]: 利用攻击者可控的片段边界致盲生产级激活监测器

    Blinding Production Activation Monitors with Attacker-Chosen Span Boundaries

    [https://arxiv.org/abs/2612.43448](https://arxiv.org/abs/2612.43448)

    论文指出激活探针中被普遍忽视的池化函数（即 token 片段边界的选取）才是攻击者真正可控的环节，攻击者可通过操纵边界恢复机制致盲生产环境中的安全监测器。

    

    arXiv:2612.43448v1 Announce Type: cross 摘要：激活探针如今已成为生产环境中的安全防护层：这类小型分类器在推理过程中读取模型的隐藏状态，并在模型作出回答之前对请求进行标记，其运行成本低到足以应用在每一个请求上。OpenAI 在 GPT-5.6 中依赖它们，Google 为 Gemini 配备了它们，许多监测前沿开放权重模型的团队也在使用探针。从形式上看，探针是对池化向量施加的读出函数：$f(X) = g(\varphi(X))$，其中池化函数 $\varphi$ 决定哪些 token 位置进入池中。几乎所有关于探针质量的研究都集中在 $g$ 上。我们证明，$\varphi$ 才是攻击者能够控制的部分。安全判断是针对一轮对话的，但一轮对话并不是模型实际看到的内容，因此以一轮对话为作用范围的监测器必须从扁平的 id 序列中恢复出边界。一些已部署的系统采用带内方式恢复边界，即在与所分类内容相同的序列中匹配聊天模板控制 token，这就把边界的确定权交给了……

    arXiv:2612.43448v1 Announce Type: cross  Abstract: Activation probes are now a production safety layer: small classifiers that read a model's hidden states mid-inference and flag a request before the model answers it, cheap enough to run on every request. OpenAI relies on them in GPT-5.6, Google ships them for Gemini, and many monitor frontier open-weight models using probes.   Formally a probe is a readout applied to a pooled vector: $f(X) = g(\varphi(X))$, where the pooling function $\varphi$ selects which token positions enter the pool. Almost all work on probe quality has gone into $g$. We show that $\varphi$ is the part an attacker controls.   A safety judgement is about a turn, but a turn is not something the model sees, so a monitor scoped to one has to recover its boundaries from the flat sequence of ids. Some deployed systems recover them in band, by matching chat-template control tokens inside the same sequence they are classifying, which leaves the boundaries to whoever wrot
    
[^270]: 相对权重分配：表达性分析的新范式

    Relative Weight Allocation: A New Paradigm for Expressivity Analysis

    [https://arxiv.org/abs/2612.43413](https://arxiv.org/abs/2612.43413)

    该论文提出“相对权重分配”这一新的表达性分析范式，通过成对权重比较所诱导的决策区域几何来度量神经网络架构的表达能力，并引入“对数比率区域计数”这一新几何工具，将权重比较精确转换为分数差阈值以实现区域计数。

    

    我们提出了**通过相对权重分配来衡量表达性**这一新范式，它将表达性分析从传统的万能逼近和线性区域计数扩展到由成对权重比较所诱导的决策区域几何。据我们所知，这是首个几何化的表达性度量，它以在固定比较条件下（这些比较既区分权重的排序，也区分成对权重比值的范围）一个架构所能实现的最大连通输入区域数来衡量表达性。为了对这些区域进行计数，我们引入了**对数比率区域计数**，这是一种适用于有限温度下任意归一化指数模型的新几何工具。该工具将权重比较精确地转换为分数差上的阈值，揭示了先前两种表达性分析范式所不能直接刻画的划分。我们将该范式应用于三类归一化指数模型，并建立了紧致的表达性……

    arXiv:2612.43413v1 Announce Type: new  Abstract: We propose \textbf{expressivity through relative weight allocation}, a new paradigm that extends expressivity analysis beyond universal approximation and linear-region counting to the geometry of decision regions induced by pairwise weight comparisons. To our knowledge, this is the first geometric measure of expressivity by the maximum number of connected input regions an architecture can realize under fixed comparisons that distinguish both weight orderings and ranges of pairwise weight ratios. To count these regions, we introduce \textbf{log-ratio region counting}, a new geometric tool for any normalized exponential model at finite temperature. This tool converts weight comparisons exactly into thresholds on score differences, revealing partitions that the two earlier paradigms for expressivity analysis do not directly characterize. We apply our paradigm to three classes of normalized exponential models and establish tight expressivity
    
[^271]: 培养编码智能体的工程判断力

    Teaching Coding Agents Engineering Judgment

    [https://arxiv.org/abs/2612.42393](https://arxiv.org/abs/2612.42393)

    该论文通过在由真实工程失败案例和专家评分细则构成的数据集上对 GLM-5.3 进行强化学习后训练，成功将编码智能体的工程判断力转化为可训练的能力，使 sudo L7 基准上的 pass@1 从 14.4% 提升至 30.3%。

    

    编码智能体的训练与评估大多基于其代码是否通过测试。然而，资深工程师与合格工程师之间的差距，很大程度上体现在代码之外：质疑无人确认的需求、覆盖请求中隐含的情形、以及只报告自己实际核查过的内容。我们探究这种判断力是否可以被训练。我们使用强化学习在 Surge AI 的端到端软件工程数据集上对 GLM-5.3 进行后训练：该数据集包含 73 个真实代码库上的 2,209 个单请求任务（其中 1,838 个用于训练），每个任务均由专业工程师围绕真实智能体运行中观察到的失败案例构建，并配有隐藏的、由专家撰写的评分细则。一个智能体评估器会阅读完整的交互记录，可以检查并运行代码，并对每项标准给出判定；奖励为按严重程度加权的评分细则得分。对一个 rank-32 的 LoRA 适配器进行四十次更新后，模型在 sudo L7（一个衡量资深工程师判断力的基准）上的 pass@1 从 14.4% 提升至 30.3%，并在两个外部……（原摘要在此处截断）

    arXiv:2612.42393v1 Announce Type: cross  Abstract: Coding agents are trained and graded mostly on whether their code passes tests. Much of what separates a senior engineer from a capable one happens around the code: questioning a requirement nobody confirmed, covering the case a request implies and reporting only what was checked. We ask whether that judgment can be trained. We post-train GLM-5.3 with reinforcement learning on Surge AI's End-to-End Software Engineering dataset: 2,209 single-request tasks on 73 real codebases (1,838 prepared for training), each built by a professional engineer around a failure observed in real agent runs and paired with a hidden, expert-written rubric. An agentic grader reads the full transcript, can inspect and run the code, and gives every criterion a verdict; the reward is the severity-weighted rubric score. Forty updates to a rank-32 LoRA adapter raise pass@1 on sudo L7, a benchmark of staff-engineer judgment, from 14.4% to 30.3%, and on two externa
    
[^272]: 跨任务复用可以在 Transformer 走捷径时保留规则

    Cross-Task Reuse Can Preserve a Rule While a Transformer Takes a Shortcut

    [https://arxiv.org/abs/2612.42114](https://arxiv.org/abs/2612.42114)

    研究发现，当出现捷径时，与复用同一中间判断的任务相比，让小型 Transformer 同时训练一个检查无关属性的任务反而更能保护原有规则不被捷径取代，且这种保护效应部分源于优化器设置（如梯度裁剪）。

    

    当捷径变得可用时，一个复用相同中间判断的第二任务是否会让 Transformer 继续依赖它？我们训练小型因果 Transformer 按材料将物品装箱，然后让一个物品标识符能够完美预测盒子，同时材料规则仍然保持正确。从每个训练好的检查点出发，分出三个分支：一个继续检查材料，一个检查无关属性，一个只做打包。标识符在 24 个材料检查分支中的 23 个接管了打包，在 24 个无关检查分支中的 10 个接管了打包，并在全部 24 个仅打包分支中都接管了打包，因此与复用该规则的任务相比，检查无关属性的任务更频繁地保护了规则。一次独立的重新实现给出了 24、11 和 24 的结果。在没有梯度裁剪的情况下，无关检查分支的接管数上升到 18，这表明这种保护有一部分要归因于优化器；在使用梯度裁剪和更长的初始训练后，该数字降至 3。复用则产生了不同的影响。将每个最终模型在八个标识符上的得分取平均……（摘要原文在此处截断）

    arXiv:2612.42114v1 Announce Type: cross  Abstract: When a shortcut becomes available, does a second task that uses the same intermediate judgment keep a Transformer relying on it? We train small causal Transformers to pack items by material, then make an item identifier predict the box perfectly while the material rule stays correct. From each trained checkpoint, one branch keeps checking material, one checks an unrelated attribute, and one only packs. The identifier took over packing in 23 of 24 material-check branches, 10 of 24 unrelated-check branches and all 24 packing-only branches, so the unrelated task protected the rule more often than the task that reused it. An independent reimplementation gave 24, 11 and 24. Without gradient clipping the unrelated-check count rose to 18, which traces part of the protection to the optimizer. With clipping and longer initial training it fell to 3. Reuse had a different effect. Averaging each final model's scores over the eight identifiers rais
    
[^273]: 测量非二元评分的校准

    Measuring the calibration of non-binary ratings

    [https://arxiv.org/abs/2612.41565](https://arxiv.org/abs/2612.41565)

    本文的核心贡献是证明原本为二元评分置信度校准评估开发的累积统计方法，可以扩展应用于评估非二元评分（如李克特量表和连续评分区间）的置信度校准。

    

    许多评分或评级系统允许使用不局限于二元评级的0和1的取值。例如，李克特量表（整数值）和连续区间都是常见的评分量表。同样，大语言模型（LLM）的响应与真实标准答案之间的散度或相似性通常也会产生连续区间上的结果，而不仅限于0和1。在经典的“校准”概念中，将评分限制为仅0和1是标准做法，因此这些概念显然需要一些扩展，才能处理评分不一定是二元的众多应用场景。校准涉及对评分置信度的估计，例如像LLM这样的机器学习模型可以轻松提供这类置信度。事实证明，为评估二元评分置信水平校准而开发的累积统计方法，可以扩展到评估这种非二元评分置信度的校准。在二元情况下，x%的置信度（其中……（原文摘要至此被截断）

    arXiv:2612.41565v1 Announce Type: cross  Abstract: Many systems of ratings or gradings allow values other than only the 0 and 1 of binary ratings. Likert scales (integer values) and continuous ranges are common scales for ratings, for example. The divergence or similarity between responses from a large language model (LLM) and the ground truth typically yields results on a continuous range, not limited to 0 and 1, too. Limiting ratings to only 0 and 1 is standard in classical conceptions of "calibration," so they clearly require some extensions to handle the many applications in which ratings are not necessarily binary. Calibration involves estimates of confidence in the ratings, such as those that a machine-learned model like an LLM can easily provide. Cumulative statistics developed for assessing the calibration of confidence levels for binary ratings turn out to extend to assessing the calibration of confidence in such non-binary ratings. In the binary case, a confidence of x% (wher
    
[^274]: Deslopper：AI“垃圾文本”去除器

    Deslopper

    [https://arxiv.org/abs/2612.41139](https://arxiv.org/abs/2612.41139)

    本文论证AI“垃圾文本”并非文本的内在属性，而是取决于文本与其预期使用场景惯例之间的错配，因此现有黑盒商业检测工具不可靠，并提出名为Deslopper的去slop方法。

    

    人们广泛观察到，即使大语言模型生成的文本在语义上与人类写作等价，也常常表现出一种诡异的差异。这种生成的文本可能会让不熟悉的读者产生认知过载，难以解读并领会其中的含义（如果有的话）。从业者用"slop"（垃圾文本）一词来粗略描述AI生成文字的这种独特特质。虽然有若干商业工具声称能够检测AI slop，但鉴于其黑盒且不可解释的性质，我们论证并证明这些工具的检测结果有时并不可靠。我们认为此类检测尝试从根本上是有缺陷的，因为slop并非文本的内在属性；相反，slop取决于文本段落与其预期使用场景惯例之间被感知到的错配。例如，诸如“承重”、“来源”、“门控”等术语，在……中很常用（摘要原文在此处截断）。

    arXiv:2612.41139v1 Announce Type: cross  Abstract: It has been widely observed that LLM-generated text, even when semantically equivalent to human writing, often exhibits an uncanny divergence from it. Such generated text could lead to a cognitive overload for an unfamiliar cold reader to decipher and appreciate the meaning (if any) in the generated text. Practitioners use the term \textit{\textbf{slop}} to loosely describe this distinct quality of AI-generated prose. While there are several commercial tools claiming to detect AI slop, given their black-box and non-interpretable nature, we argue and demonstrate that these tools can sometimes be unreliable in their detection. We argue that such detection attempts are fundamentally flawed as slop is not an intrinsic property of a text; rather, slop depends on the perceived mismatch between the passage and the conventions of its intended setting. E.g. same terminology such `load-bearing', `provenance', `gating', etc. that is often used in
    
[^275]: 数字第谷：通过主动望远镜观测对AI科学发现能力进行基准测试

    Digital Tycho: Benchmarking scientific discovery by AI through active telescope observations

    [https://arxiv.org/abs/2612.40894](https://arxiv.org/abs/2612.40894)

    该论文提出“数字第谷”基准，要求AI智能体自主选择望远镜观测的时间、地点、指向和放大倍率来观测修改版太阳系，并推断轴倾角、相对质量和引力定律，以评测AI的主动式科学发现能力；结果表明19种智能体配置得分差异悬殊（17.84至87.45），且仅有少数智能体能够识别出力的函数形式。

    

    行星轨迹表隐藏了科学发现工作中的大量内容：决定追踪什么目标以及如何测量其运动。数字第谷要求AI智能体从一颗自转的行星上观测经过修改的太阳系。智能体需要自行选择每次曝光的观测条件（时间、观测地点、指向和放大倍率），并推断出轴倾角、相对质量以及引力定律。在十个固定系统上，一个由人类引导的智能体经过五次提交，得分从79提升至97（满分100）。由此得出两点经验：一幅图像可能仅仅只是确认了目标已经居中，而视差需要通过在两个地点同时指向观测并结合数据才能获得；要排除某个竞争性定律所需的精度，取决于各定律在所选观测条件下预测结果之间的分歧程度。在一项独立的随机化评估中，19种智能体配置的平均得分介于17.84到87.45之间。只有三个配置在识别力的函数形式方面获得了分数。智能体仍然难以找到熟悉的（原文在此处截断）……

    arXiv:2612.40894v1 Announce Type: new  Abstract: A table of planetary trajectories hides much of the work of discovery: deciding what to follow and how to measure its motion. Digital Tycho asks AI agents to observe modified solar systems from a rotating planet. Agents choose the context of each exposure (time, site, pointing and magnification) and infer axial tilt, relative masses and the law of attraction. A human-guided agent improved from 79 to 97 out of 100 over five submissions on ten fixed systems. Two lessons emerged. An image may simply confirm that a target is centred. The parallax then comes from combining simultaneous pointings at two sites. The precision needed to reject a rival law depends on how far the predictions diverge in the chosen context. In a separate randomized evaluation, mean scores for 19 agent configurations ranged from 17.84 to 87.45. Only three earned any credit for identifying the functional form of the force. Agents still struggle to find where familiar p
    
[^276]: 徐氏TGR通用人工智能（AGI）判据：从“通用性”概念到准AGI的最小基准设计

    The Xu-TGR Criteria for Artificial General Intelligence: From the Concept of Generality to a Minimal Benchmark Design for Quasi-AGI

    [https://arxiv.org/abs/2612.40545](https://arxiv.org/abs/2612.40545)

    该论文提出判定通用人工智能（AGI）的三项准则——场景通用性、人群通用性和规范通用性，并在此基础上为“准AGI”阶段设计了一个最小基准方案。

    

    一个AI系统需要满足什么条件才能称得上通用人工智能（AGI），以及这些要求如何在真实工作中得到检验？本文运用概念工程学方法，从“通用”一词的现有用法出发，将AI系统的目标与输出同可靠实现这些目标的条件相结合。论文提出了判定AGI的三项准则：场景通用性、人群通用性和规范通用性。在本文所采用的操作性定义下，每一项准则都是必要条件，三者合在一起在既定范围内构成充分条件。规范通用性设定了一个系统在为不同情境中的不同人群服务时必须达到的履行水平。至于产业界是否会统一采纳该标准，则是另一个问题。在实现这些要求所需的条件方面，论文区分了三个阶段。对于准AGI（Quasi-AGI），论文考察一个通用核心能否可靠地完成指派的任务，同时考虑到……

    arXiv:2612.40545v1 Announce Type: new  Abstract: What should an AI system satisfy to qualify as artificial general intelligence (AGI), and how can those requirements be tested in real work? Using conceptual engineering, this paper starts from existing uses of "general" and combines the goals and outputs of AI systems with the conditions for reliable fulfilment. It proposes three criteria for classification as AGI: Scenario Generality, Population Generality, and Normative Generality. Under the operational definition adopted here, each is necessary and together they are sufficient within the stated scope. Normative Generality sets the level of fulfilment a system must reach in serving different populations in different settings. Whether industry adopts it uniformly is a separate question.   On the conditions needed to realise these requirements, the paper distinguishes three stages. For Quasi-AGI it examines whether a general-purpose core can fulfil assignments reliably, while considerin
    
[^277]: MV-JEPA：一种用于跨观测条件规划的世界模型

    MV-JEPA: A World Model for Planning across Observation Conditions

    [https://arxiv.org/abs/2612.39254](https://arxiv.org/abs/2612.39254)

    提出多视角联合嵌入预测架构 MV-JEPA，通过跨视角预测实现对相机位姿和背景等观测条件的不变性，在规划时仅需单个当前视角和一张目标图像即可完成跨观测条件的目标条件规划。

    

    当当前观测与目标图像在相机位姿或背景上存在差异时，目标条件规划可能会失败，即使世界模型在训练期间已经遇到过这两种观测条件。我们提出了多视角联合嵌入预测架构（MV-JEPA），这是一种用于跨观测条件规划的潜在世界模型。其核心思想是跨视角预测：给定一条轨迹的同步多视角观测，MV-JEPA 在每个时间步为每个视角做出一次以动作为条件的预测，并将其与下一世界状态在所有视角上的潜在表示进行匹配。我们证明由此产生的预测损失可以精确分解为一个共识预测项和一个成对对齐项，这解释了跨视角预测如何促进对观测条件的不变性。在规划时，MV-JEPA 仅需要一个当前视角和一张目标图像。在三个仿真环境中，平均规划成功率（原文此处截断）

    arXiv:2612.39254v1 Announce Type: cross  Abstract: Goal-conditioned planning can fail when the current observation and the goal image differ in camera pose or background, even if the world model has encountered both observation conditions during training. We propose the Multi-View Joint-Embedding Predictive Architecture (MV-JEPA), a latent world model for planning across observation conditions. The key idea is cross-view prediction. Given synchronized views of a trajectory, MV-JEPA makes a single action-conditioned prediction per view at each time step and matches it to the latent representations of the next world state across all views. We show that the resulting prediction loss decomposes exactly into a consensus prediction term and a pairwise alignment term, explaining how cross-view prediction encourages invariance to observation conditions. At planning time, MV-JEPA requires only a single current view and one goal image. Across three simulated environments, mean planning success u
    
[^278]: GP-JEPA：基于高斯过程在部分可观测条件下学习分布式世界模型

    GP-JEPA: Learning Distributional World Models under Partial Observability with Gaussian Processes

    [https://arxiv.org/abs/2612.36031](https://arxiv.org/abs/2612.36031)

    GP-JEPA提出了一种基于高斯过程的无动作联合嵌入预测架构，通过KL散度匹配预测的未来分布，在部分可观测条件下学习分布式世界模型，并在儿科病房与手术监测数据上显著降低了隐变量预测误差和观测心率MSE。

    

    部分可观测性给世界模型带来了两个独特的挑战：保留关于系统的信息，以及在测量不确定的情况下预测系统未来的分布。我们提出了GP-JEPA，一种无动作的联合嵌入预测架构，它将不确定性从因果高斯过程（GP）观测滤波器通过共享的深度GP编码器传播到概率隐变量动力学中。预测目标通过Kullback-Leibler（KL）散度来匹配编码后的未来分布；辅助的观测似然在不指定总体嵌入密度的情况下锚定表示。在RAPID儿科病房监测和VitalDB手术监测的开发验证分区上，联合训练的GP模型相对于其自身的持续性参考，分别将隐变量预测误差降低了9.3%和7.0%，并将观测心率MSE相对于神经（网络基线，摘要在此处截断）降低了9.9%和24.2%。

    arXiv:2612.36031v1 Announce Type: new  Abstract: Partial observability creates two distinct challenges for a world model: preserving information about the system and predicting a distribution over its future given uncertain measurements. We introduce GP-JEPA, an action-free joint-embedding predictive architecture that propagates uncertainty from causal Gaussian process (GP) observation filtering through a shared deep GP encoder to probabilistic latent dynamics. The predictive objective matches the encoded future distribution by Kullback-Leibler (KL) divergence; an auxiliary observation likelihood anchors the representation without prescribing a population embedding density. On development validation partitions of RAPID paediatric ward monitoring and VitalDB surgical monitoring, the jointly trained GP model reduces latent prediction error relative to its own persistence reference by 9.3% and 7.0%, respectively, and reduces observed heart-rate MSE by 9.9% and 24.2% relative to the neural
    
[^279]: 面向长时程规划的基于最大噪声转移的组合扩散方法

    Compositional Diffusion with Maximal-Noise Transitions for Long-Horizon Planning

    [https://arxiv.org/abs/2612.34797](https://arxiv.org/abs/2612.34797)

    提出免训练方法MaxCD，通过在重叠区域用去噪估计与新鲜高斯噪声重构下一状态（并对低频分量施加最大噪声转移），消除多峰局部计划的模态平均问题，从而生成可行且保留细节的长时程组合轨迹。

    

    组合扩散规划器通过组合去噪的短局部计划来生成长时程轨迹，并在重叠区域保持一致性。然而，当局部计划分布为多峰分布时，对不兼容的局部模态进行平均可能产生不可行的组合计划。我们将模态平均问题持续存在的原因归因于采样转移中保留的预测噪声方向。为应对这一挑战，我们提出了最大噪声组合扩散（MaxCD），这是一种无需训练的方法，通过修改重叠区域的采样转移来解决问题。MaxCD 利用去噪估计和新鲜的高斯噪声构建下一个噪声状态，从而在无需额外去噪器评估的情况下消除预测噪声方向。此外，我们还引入了一种频谱分割策略，将最大噪声转移应用于低频分量，同时在高频分量上保留原始转移以保持精细细节。实验……

    arXiv:2612.34797v1 Announce Type: cross  Abstract: Compositional diffusion planners generate long-horizon trajectories by composing short local plans that are denoised jointly and kept consistent on their overlaps. However, when local plan distributions are multimodal, averaging incompatible local modes can produce infeasible composed plans. We attribute the persistence of mode-averaging to the predicted noise direction retained in the sampling transition. To address this challenge, we propose Maximal-Noise Compositional Diffusion (MaxCD), a training-free method that modifies sampling transitions on the overlaps. MaxCD constructs the next noisy state from the denoised estimate and fresh Gaussian noise, removing the predicted noise direction without additional denoiser evaluations. We additionally introduce a spectral split that applies maximal-noise transitions to low-frequency components and retains the original transition on high-frequency components to preserve fine details. Experim
    
[^280]: 协变量偏移下的折数：重要性加权交叉验证的精确速率

    Folds Under Covariate Shift: Sharp Rates for Importance-Weighted Cross-Validation

    [https://arxiv.org/abs/2612.32757](https://arxiv.org/abs/2612.32757)

    本文在随机标签模型下给出了协变量偏移中重要性加权交叉验证误差的精确上界 L/n + L/√((L+n)(L+n/k))，当 L=1 时为 O(√k/n)，与已知 Ω(√k/n) 下界相匹配，从而精确刻画了折数对验证误差波动的影响。

    

    我们研究协变量偏移如何影响重要性加权交叉验证（IWCV）的误差以及折数的选择，所采用的模型是支撑 nachum2026majority 极小极大下界的随机标签模型。在该模型中，每个分类器的目标风险均为 1/2，因此我们的精确速率描述的是特定验证过程的波动，而非对某个有信息量的风险的估计。在标签公平且重要性权重的二阶矩至多为 L 的条件下，该误差等于一个对角项加上一个关于折影响核的二次型。对于任意固定有限二值类上的经验风险最小化（ERM），我们在至多相差一个类相关常数的意义下，将该误差界定为 L/n + L/√((L+n)(L+n/k))，并且某个固定阈值规则可以达到这一阶数。当 L=1 时，这给出了有限类 ERM 的 O(√k/n) 上界，与 nachum2026majority 在同一模型中给出的 Ω(√k/n) 下界相匹配。证明过程中控制了两个同时……（摘要原文在此处截断）

    arXiv:2612.32757v1 Announce Type: new  Abstract: We study how covariate shift affects the error of importance-weighted cross-validation (IWCV) and the choice of fold count, using the random-label model that underlies the minimax lower bounds of \citet{nachum2026majority}. In that model every classifier has target risk $1/2$, so our sharp rates describe the fluctuation of a specific validation procedure, not the estimation of an informative risk. With fair labels and importance weights of second moment at most $L$, the error is a diagonal term plus a quadratic form in a fold-influence kernel. For empirical risk minimization over any fixed finite binary class we bound this error by $L/n+L/\sqrt{(L+n)(L+n/k)}$ up to a class-dependent constant, and one fixed threshold rule attains this order. At $L=1$ this gives an $O(\sqrt k/n)$ upper bound for finite-class ERM, matching the $\Omega(\sqrt k/n)$ lower bound of \citet{nachum2026majority} in the same model. The proof controls two simultaneou
    
[^281]: 信任智能体的行为，而非其得分：离线强化学习中的基于行为的审计

    Trusting What Agents Do, Not What They Score: Behavior-based Audit in Offline RL

    [https://arxiv.org/abs/2612.32753](https://arxiv.org/abs/2612.32753)

    本文首次系统研究了针对离线强化学习数据集审计的对抗性攻击，揭示了基于奖励得分的审计方法可被轻易规避，并提出了一种通过比较轨迹级行为嵌入而非奖励得分的新型基于行为的审计方法来有效抵御此类攻击。

    

    离线强化学习使智能体能够从预先收集的强化学习数据集中学习有效的决策策略，而无需与环境进行交互。由于这些数据集创建成本高昂且在实践中极具价值，审计某个可疑模型是否使用受保护的数据集进行训练已成为一个重要问题。现有的审计方法主要依赖基于奖励得分的信号。然而，我们证明这类审计方法可以在不显著降低所学策略性能的情况下被轻易规避。在本工作中，我们首次对针对离线强化学习数据集审计的对抗性攻击进行了系统性研究，并提出了一种策略性攻击方法，该方法仅修改数据集中一小部分高奖励的转移元组，同时保持数据集的效用。为了应对这种攻击，我们提出了一种新颖的基于行为的审计方法，该方法通过比较轨迹级的行为嵌入而非奖励分布……

    arXiv:2612.32753v1 Announce Type: cross  Abstract: Offline reinforcement learning (offline RL) enables agents to learn effective decision-making policies from pre-collected RL datasets without interacting with the environment. As these datasets are costly to create and valuable in practice, auditing whether a suspect model was trained using a protected dataset has become an important problem. Existing auditing approaches primarily rely on reward score-based signals. However, we show that such auditing methods can be easily circumvented without significantly degrading the learned policy performance. In this work, we present the first systematic study of adversarial attacks against offline RL dataset auditing and introduce a strategic attack that modifies only a small fraction of high-reward transition tuples while preserving dataset utility. To conquer this attack, we propose a novel behavior-based auditing method that compares trajectory-level behavioral embeddings rather than reward d
    
[^282]: Surge-RSI：将前沿模型作为后训练研究者的基准测试

    Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers

    [https://arxiv.org/abs/2612.32598](https://arxiv.org/abs/2612.32598)

    该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。

    

    前沿实验室目前报告的模型已达到其自身设定的AI自我改进和关键领域自动化研发的门槛，而后训练模型正是此类研发工作的组成部分。我们提出Surge-RSI（RSI：递归自我改进），在该基准中，一个AI智能体获得12小时时间和1万美元的计量预算，用于对一个已发布的生产模型Inkling 2 Small（5940亿参数，170亿激活参数）进行后训练，以应对四个专业工作基准测试之一。这笔预算还可用于支付教师模型和评分模型的费用。智能体的得分由其最后提交的模型检查点在未提供的任务上相对于未训练模型的性能提升来衡量。据我们所知，这是唯一一个为智能体提供由领域专家针对所评分工作类型撰写的任务的此类基准，每个任务都带有评分细则，且来自非公开数据集（每个基准包含1,268至7,971个任务，用于训练和验证）。在五个智能体的20次运行中（其中一个是Inkling 2 Small训练自身），四次完整……

    arXiv:2612.32598v1 Announce Type: new  Abstract: Frontier labs now report models that meet their own thresholds for AI self-improvement and for automated R&D in key domains, and post-training a model is one piece of such R&D. We present Surge-RSI (RSI: recursive self-improvement), in which an AI agent gets 12 hours and a metered $10,000 to post-train a released production model, Inkling 2 Small (594 billion parameters, 17 billion active), for one of four professional-work benchmarks. The balance also pays for a teacher and grader model. The agent is scored by the lift of its last submitted checkpoint over the untrained model on tasks it is not given. To our knowledge, ours is the only such benchmark that gives the agent tasks written by domain experts for the kind of work being scored, each with a grading rubric, from non-public datasets (1,268 to 7,971 tasks per benchmark, for training and validation). In 20 runs by five agents, one of them Inkling 2 Small training itself, four full-p
    
[^283]: FennecLens：基于CT的年龄、性别、身高与体重的开放估计

    FennecLens: Open Estimation of Age, Sex, Height and Weight from CT

    [https://arxiv.org/abs/2612.31303](https://arxiv.org/abs/2612.31303)

    该论文提出FennecLens——首个仅用开放许可CT数据训练的年龄、性别、身高和体重估计器，通过结合自动分割的解剖测量与ImageNet预训练的2D网络读取扫描投影，在从未见过的1,991例PET/CT扫描上取得了年龄误差5.2年、身高误差4.4厘米、体重误差5.0公斤、性别准确率99.2%的优异性能。

    

    解读CT影像需要年龄、性别、身高和体重信息，但这些信息在图像头文件中常常缺失或错误，而已发表的最佳估计器都是在私有扫描数据上训练的。我们提出了FennecLens，这是一个仅使用开放许可CT数据训练的估计器：来自12个公开数据集的7,646例成人扫描。它将自动分割得到的解剖学测量与一个ImageNet预训练的2D网络相结合，该网络读取扫描的正位和侧位投影；当扫描缺乏估计所需的解剖结构或置信度较低时，它会回答“未知”。在开发过程中依次留出每个数据集验证之后，我们冻结了模型配置，并在其从未见过的、来自四个公开数据集的1,991例（大多为全身）PET/CT扫描上进行了一次评分，对所有扫描均给出了答案。年龄的平均绝对误差为5.2年，身高为4.4厘米，体重为5.0公斤，性别判断正确率达99.2%。结合测量与图像有助于提升体重和性别的估计表现……

    arXiv:2612.31303v1 Announce Type: cross  Abstract: Age, sex, height and weight are needed to interpret CT, but they are often missing or wrong in image headers, and the best published estimators are trained on private scans. We present FennecLens, an estimator trained only on openly licensed CT: 7,646 adult scans from 12 public datasets. It combines anatomical measurements from automatic segmentations with an ImageNet-pretrained 2D network that reads front and side projections of the scan, and it answers "unknown" when the scan lacks the anatomy an estimate needs or its confidence is low. After development in which each dataset was held out in turn, we froze the configuration and scored it once on 1,991 mostly whole-body PET/CT scans from four public collections it had never seen, answering every scan. Mean absolute errors were 5.2 years for age, 4.4 cm for height and 5.0 kg for weight, and sex was correct for 99.2% of scans. Combining measurements and images helped weight and sex on t
    
[^284]: Image2MUA：基于脑区结构化视觉专家路由的猕猴试次级别多单元活动生成建模

    Image2MUA: Generative Modeling of Trial-Level Macaque MUA with Area Structured Visual Expert Routing

    [https://arxiv.org/abs/2612.30364](https://arxiv.org/abs/2612.30364)

    提出条件校正流模型 Image2MUA，通过群体自注意力与脑区结构化的视觉专家路由，从图像生成猕猴 V1、V4 和 IT 皮层的试次级别多单元活动，在预测精度、边际分布保真度和协方差结构上超越确定性和扩散模型基线。

    

    我们提出了 Image2MUA，这是一个条件校正流模型，能够根据每张训练图像生成猕猴初级视觉皮层（V1）、视觉区域 V4 和下颞叶（IT）皮层的联合多单元活动（MUA）。群体自注意力机制建模协调的试次变异性，而因子化的视觉专家路由将通道偏好与图像依赖的调整相结合，为每个通道混合视觉表征。在两只猕猴上的实验表明，生成的响应能够捕捉边际试次分布、归一化的跨通道共波动模式，以及平均协方差和图像依赖的协方差；其平均值优于所评估的确定性编码基线。与相同视觉和路由骨干上的确定性回归、高斯输出和扩散模型相比，Image2MUA 在平均预测、边际分布保真度和平均协方差方面均有所提升。通道和图像路由实现了最接近的……（摘要在此处被截断）

    arXiv:2612.30364v1 Announce Type: new  Abstract: We introduce Image2MUA, a conditional rectified flow model that generates joint multi-unit activity (MUA) in macaque primary visual cortex (V1), visual area V4, and inferior temporal (IT) cortex from one response per training image. Population self-attention models coordinated trial variability, while factorized visual expert routing combines channel preferences with image-dependent adjustments to mix visual representations for each channel. Across two macaques, generated responses capture marginal trial distributions, normalized cross-channel cofluctuation patterns, and both average and image-dependent covariance; their averages outperform the evaluated deterministic encoding baselines. Compared with deterministic regression, Gaussian outputs, and diffusion on the same visual and routing backbone, Image2MUA improves mean prediction, marginal distribution fidelity, and average covariance. Channel and image routing achieves the closest ma
    
[^285]: REINFORCE-K：基于KL正则化重要性采样的稳定异步强化学习

    REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling

    [https://arxiv.org/abs/2612.27713](https://arxiv.org/abs/2612.27713)

    REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。

    

    异步强化学习（RL）允许语言模型在其推理生成仍在进行的同时继续学习，但代价是一种不匹配：推理引擎和学习器对同一个token赋予不同的概率，原因是引擎的权重较旧（权重滞后），且其数值内核存在差异（内核不匹配）。常见的修正手段如掩码和裁剪通过放弃精确性来换取稳定性；而训练器-推理不变性（TII）通过工程手段消除内核不匹配来保持重要性采样（IS）的精确性，但这即使借助编码智能体也很难实现，且没有解决权重滞后问题。我们提出REINFORCE-K，一种简单得多的方法：它保留未裁剪的重要性采样，并仅增加一个损失项——一个前向KL惩罚，使学习器保持接近引擎记录的概率，无论不匹配来源于何处。该惩罚针对的正是使重要性采样不稳定的根源：我们证明，对于有界比率，它可以界定……（原文摘要在此处截断）

    arXiv:2612.27713v1 Announce Type: cross  Abstract: Asynchronous reinforcement learning (RL) lets a language model keep learning while its rollouts are still being generated, at the price of a mismatch: the rollout engine and the learner assign different probabilities to the same token, because the engine's weights are older (weight lag) and its numerical kernels differ (kernel mismatch). Common corrections such as masks and clipping buy stability by giving up exactness, while trainer-inference invariance (TII) keeps importance sampling (IS) exact by engineering the kernel mismatch away, which is hard even with a coding agent and leaves weight lag untouched. We propose REINFORCE-K, a much simpler method: it keeps unclipped IS and adds one loss term, a forward-KL penalty that keeps the learner close to the probabilities the engine recorded, whichever source the mismatch comes from. The penalty targets what makes IS unstable: we prove that, for bounded ratios, it bounds the variance of th
    
[^286]: 基于空中交通管制转录文本条件化流匹配的生成式飞机轨迹预测

    Generative Aircraft Trajectory Prediction with Flow Matching Conditioned on Air Traffic Control Transcription

    [https://arxiv.org/abs/2612.19422](https://arxiv.org/abs/2612.19422)

    该论文提出了一种结合语义信念模型与流匹配条件轨迹预测器的概率生成方法，能够从ADS-B历史数据和不完美的ATC语音转录文本中预测飞机未来60秒的轨迹，有效处理了语音识别错误带来的不确定性和飞机响应的可变性。

    

    空中交通管制（ATC）指令可以在机动动作出现在监视数据之前揭示飞机的预期行为，但自动语音识别（ASR）错误可能会同时掩盖指令内容及其接收对象。我们开发了一个概率生成模型，利用30秒的广播式自动相关监视（ADS-B）历史数据和不完善的ATC转录文本来预测飞机未来60秒的轨迹。一个语义信念模型估计结构化指令表示上的分布，该表示描述了预期的接收对象以及横向、垂直和速度指令。一个通过流匹配训练的条件轨迹预测器为采样得到的指令表示生成未来轨迹。这两个模型共同考虑了转录文本解释中的不确定性以及飞机响应的可变性。训练过程使用录制的ADS-B轨迹，并配以合成的ATC转录文本和模拟的转录错误。我们评估……

    arXiv:2612.19422v1 Announce Type: new  Abstract: Air traffic control (ATC) advisories can reveal intended maneuvers before they appear in surveillance data, but automatic speech recognition (ASR) errors can obscure both the instruction and its recipient. We develop a probabilistic generative model that predicts an aircraft's next 60 seconds of trajectory from 30 seconds of Automatic Dependent Surveillance-Broadcast (ADS-B) history and an imperfect ATC transcript. A semantic belief model estimates a distribution over structured instruction representations describing the intended recipient and lateral, vertical, and speed advisories. A conditional trajectory predictor trained with flow matching generates future trajectories for sampled representations. Together, these models account for uncertainty in transcript interpretation and variability in aircraft response. Training uses recorded ADS-B trajectories paired with synthetic ATC transcripts and simulated transcription errors. We evalua
    
[^287]: nGPT中残差种群的演化

    Evolution of Residual Populations in nGPT

    [https://arxiv.org/abs/2612.14983](https://arxiv.org/abs/2612.14983)

    本文提出将nGPT中每个token的残差表示从单一状态扩展为超球面上的状态种群，并借用进化策略的视角将前向传播视为残差种群的逐代演化过程，在高达7B参数的混合MoE模型中进行了研究。

    

    归一化Transformer（nGPT）通过将模型参数向量和激活向量约束在单位超球面上，实现了超球面表示学习。我们将每个token的残差表示从单一状态扩展为该超球面上的一个状态种群。借用进化策略的记号，我们将每一层视为一个世代，其中μ个父代状态产生λ个子代状态。由此，前向传播过程可被视为初始残差种群经历连续世代的演化过程。我们在总参数量高达7B的混合nGPT MoE模型中研究了残差种群的演化。

    arXiv:2612.14983v1 Announce Type: new  Abstract: The normalized Transformer (nGPT) realizes hyperspherical representation learning by constraining model parameter vectors and activation vectors to the unit hypersphere. We extend the residual representation of each token from a single state to a population of states on this hypersphere. Borrowing the notation of Evolution Strategies, we view each layer as a generation in which \(\mu\) parent states produce \(\lambda\) offspring states. The forward pass can then be viewed as the evolution of an initial residual population through successive generations. We investigate the evolution of residual populations in hybrid nGPT MoE models with up to 7B total parameters.
    
[^288]: TS-ICL v2：一个用于预测、缺失值填补和分类的连续时间序列基础模型

    TS-ICL v2: A Continuous Time Series Foundation Model for Forecasting, Imputation and Classification

    [https://arxiv.org/abs/2612.13610](https://arxiv.org/abs/2612.13610)

    TS-ICL v2是一个3900万参数的时间序列基础模型，通过将预测与缺失值填补统一为时间戳对齐的回归任务并学习通用分类表征，在多个基准上实现了强大的零样本预测性能。

    

    时间序列基础模型近年来展现出强大的零样本预测能力，但其潜力不仅限于预测，还延伸到其他基础任务，包括填补缺失观测值以及为下游应用提取表征。本报告介绍了TS-ICL v2，即TS-ICL的第二代，这是一个基于时间索引的上下文学习编码器-回归器Transformer（3900万参数），它将预测和缺失值填补统一为时间戳对齐的回归任务，同时还能学习用于时间序列分类的通用表征。TS-ICL v2引入了简化的通道无关编码器、一个在每一层都能沿时间维度和跨变量维度进行注意力计算的回归器，以及在更丰富的合成先验（包含全新的因果协变量生成器）上大幅增加的训练预算。实证结果表明，TS-ICL v2在多个预测基准上展现出强大的零样本预测性能。

    arXiv:2612.13610v1 Announce Type: new  Abstract: Time series foundation models have recently demonstrated strong zero-shot forecasting capabilities, but their potential extends beyond forecasting to other fundamental tasks, including imputing missing observations and extracting representations for downstream applications. This report presents TS-ICL v2, the second generation of TS-ICL, a time-indexed In-Context Learning encoder--regressor Transformer (39M parameters) that unifies forecasting and imputation as timestamp-aligned regression, while also learning general-purpose representations for time series classification.TS-ICL v2 introduces a simplified channel-independent encoder, a regressor that attends both along time and across variates in every layer, and a substantially larger training budget on a richer synthetic prior featuring a new causal covariate generator. Empirically, (i) TS-ICL v2 delivers strong zero-shot forecasting performance across multiple forecasting benchmarks. 
    
[^289]: 当动量变得过时：语言模型数据切换时Muon中的可避免遗忘

    When Momentum Becomes Stale: Avoidable Forgetting in Muon at Language Model Data Switches

    [https://arxiv.org/abs/2612.10927](https://arxiv.org/abs/2612.10927)

    本文揭示Muon优化器中有限Newton-Schulz正交化会使响应对强过时动量方向饱和，导致语言模型预训练数据切换后过时动量长期扭曲更新，造成比AdamW更严重且本可避免的遗忘。

    

    分阶段预训练会在已知边界处更换数据混合配比，但优化器的动量仍概括着先前配比的信息。我们研究了当移除某个数据源时，这种过时动量在Muon优化器下的作用。过时部分在更新输入中的占比呈几何级数衰减，但其对更新的影响却持续得久得多：在宽度为2048的设置下，从网页文本切换到Python代码后的第十次更新时，过时部分约占输入的三分之一，却能以约等于整个更新范数的幅度改变更新；而若仅使用归一化，其影响将停留在与输入占比相当的水平。在我们的主要配置中，在代码上取得相同训练进度的情况下，Muon对被移除的网页文本的遗忘也多于AdamW。我们将这种持久性追溯到Muon的正交化操作：有限的Newton-Schulz迭代对强过时方向的响应发生饱和，因此当过时输入缩小时，过时贡献仍长期保留；针对正交块的命题精确刻画了线性与饱和两种区间。（摘要原文在此处截断）

    arXiv:2612.10927v1 Announce Type: new  Abstract: Staged pretraining changes the data mixture at known boundaries, but the optimizer's momentum still summarizes the previous mixture. We study what this stale momentum does under Muon when a data source is removed. Its share of the update input decays geometrically, but its effect on the update lasts far longer: ten updates after a web-to-Python switch at width 2048 the stale part is about a third of the input yet changes the update by about the update's full norm, whereas under normalization alone its effect would stay at its input share. In our main configuration Muon also forgets the removed web text more than AdamW at equal progress on code. We trace the persistence to Muon's orthogonalization: finite Newton-Schulz iteration saturates the response to strong stale directions, so the stale contribution stays long while the stale input shrinks, and a proposition for orthogonal blocks makes the linear and saturated regimes precise. Interv
    
[^290]: 超越单侧似然：面向因果单类音视频取证的多模态条件典型性流

    Beyond One-Sided Likelihoods: Multimodal Conditional Typicality Flows for Causal One-Class Audio-Visual Forensics

    [https://arxiv.org/abs/2612.09929](https://arxiv.org/abs/2612.09929)

    该论文提出多模态条件典型性流，仅利用真实数据，通过时间新息流与跨模态舒尔残差流的组合，实现严格因果且虚警可控的单类音视频取证，克服了传统单侧密度检测方法在不同引导强度下失效的问题。

    

    单类音视频取证通过检验媒体内容是否符合自然录制内容的条件分布规律来鉴别真伪，而无需合成样本的监督。然而，现有检测器依赖于单侧的密度或同步分数，这些分数在引导强度谱上会出现反转失效：较弱的无分类器引导会收缩条件方差，使真样本深深陷入真实数据的高密度核心内部；而联合音视频注意力所强化的跨模态耦合却比自然语音更为紧密。实时监测还进一步要求严格的因果表示以及对异质分帧上下文的有限样本虚警控制。我们提出多模态条件典型性流，仅在真实数据上检验前缀条件典型性。M-CTF 将一个用于捕捉方差收缩下逐步漂移的时间新息流，与一个配备双侧典型性壳层和死区典型性壳层的跨模态舒尔残差流相结合。通过对这些分数进行校准……

    arXiv:2612.09929v1 Announce Type: new  Abstract: One-class audio-visual forensics authenticates media by testing conformity to the conditional law of natural recordings without synthetic supervision. Yet existing detectors rely on one-sided density or synchronization scores that invert across the guidance spectrum: weak classifier-free guidance contracts conditional variance deep inside the authentic high-density core, while joint audio-visual attention enforces tighter cross-modal coupling than natural speech. Live monitoring further requires strictly causal representations and finite-sample false-alarm control over heterogeneous framing contexts. We introduce Multimodal Conditional Typicality Flows (M-CTF) to test prefix conditional typicality on authentic data alone. M-CTF pairs a temporal innovation flow that captures step-to-step drift under variance contraction with a cross-modal Schur residual flow equipped with two-sided and dead-zone typicality shells. Calibrating these scores
    
[^291]: 散度的数据处理不等式及其间隙

    The Data Processing Inequality for Divergences and its Gap

    [https://arxiv.org/abs/2612.07726](https://arxiv.org/abs/2612.07726)

    本文利用凸透视变换的齐次性和 f-散度的分割性质给出了数据处理不等式的新证明，将不等式间隙表示为一维 Bregman 散度的积分，推广到不可微情形，并从最小 Bregman 损失角度解释了该间隙。

    

    我们利用凸透视变换的齐次性和 f-散度的分割性质，为 f-散度的数据处理不等式提供了一种新颖的证明方法，并以完全一般性的形式证明了该命题。此外，我们研究了数据处理不等式的间隙，该间隙可以表示为对一维 Bregman 散度的积分形式，并将现有结果推广到不可微的情形。最后，我们对间隙进行了考察，并从最小 Bregman 损失的角度给出了一种解释。

    arXiv:2612.07726v1 Announce Type: new  Abstract: We provide a novel proof for the data processing inequality for $f$-divergences exploiting the homogeneity of the convex perspective transform and the partition property of $f$-divergences and showing the statement in full generality. Furthermore, we investigate the gap of the data processing inequality which can be written as an integral over one-dimensional Bregman divergences and extend existing results to the non-differentiable case. We close with an examination of the gap and give an interpretation in terms of minimal Bregman loss.
    
[^292]: GaNsZO：面向内存高效大语言模型微调的高斯-牛顿步长零阶优化

    GaNsZO: Gauss-Newton Step-sized Zeroth-Order Optimization for Memory-Efficient LLM Fine-Tuning

    [https://arxiv.org/abs/2612.07143](https://arxiv.org/abs/2612.07143)

    提出GaNsZO算法，通过沿下降方向估计二阶导数并作为步长缩放因子，实现内存与计算高效的零阶优化，在降低内存开销的同时提升大语言模型微调的鲁棒性和收敛速度。

    

    大规模微调大语言模型越来越受到反向传播内存成本的限制。零阶（ZO）优化器（如MeZO）通过仅依赖前向传播来缓解这一瓶颈，但它们往往存在收敛缓慢的问题。近期的工作如HiZOO利用对角Hessian估计器作为预条件子来加速，但这会带来与训练参数规模相当的额外内存成本。此外，含噪声的对角Hessian估计常常导致训练不稳定。在这项工作中，我们提出了高斯-牛顿步长零阶优化算法，这是一种内存和计算高效的零阶优化器。GaNsZO沿下降方向估计方向二阶导数，并将其用作步长缩放因子，在降低内存开销的同时提高了鲁棒性。为了实现高效估计，GaNsZO利用了模型的复合结构……

    arXiv:2612.07143v1 Announce Type: cross  Abstract: Fine-tuning large language models at scale is increasingly constrained by the memory cost of backpropagation. Zeroth-order (ZO) optimizers (e.g., MeZO) alleviate this bottleneck by relying solely on forward passes, but they often suffer from slow convergence. Recent works such as HiZOO utilize diagonal Hessian estimators as preconditioner for acceleration, yet this incurs additional memory costs comparable to training parameters. Moreover, the noisy diagonal Hessian estimates often lead to training instabilities. In this work, we introduce the \textbf{Ga}uss-\textbf{N}ewton \textbf{s}tepsized \textbf{Z}eroth-\textbf{O}rder (GaNsZO) algorithm, a \emph{memory- and computation-efficient} ZO optimizer. GaNsZO estimates the directional second derivative along the descent direction and uses it as a stepsize scaling factor, reducing memory overhead while improving robustness. To estimate efficiently, GaNsZO exploits the model's composite stru
    
[^293]: Thor2：基于对齐运动-力先验的力感知人形机器人全身控制

    Thor2: Force-Aware Humanoid Whole-Body Control from Aligned Motion-Force Priors

    [https://arxiv.org/abs/2612.05666](https://arxiv.org/abs/2612.05666)

    提出了力感知人形全身控制框架Thor2，通过便携式系统采集时空对齐的运动-力演示数据，结合四阶段渐进式训练与有界残差分支，使机器人能在承受外部负载的同时保持运动跟踪精度与全身平衡。

    

    执行接触密集型任务的人形机器人必须在外部负载下同时保持运动跟踪精度与全身平衡。然而，传统模仿学习依赖于缺乏同步力信息的纯运动学演示，而仿真中启发式合成的力无法捕捉真实的运动-力相位耦合，且往往会降低无负载情况下的跟踪保真度。我们提出Thor2，一个从同步运动-力演示中学习的力感知全身控制框架。该便携式数据采集系统集成VR动作捕捉与双手三轴力传感，用于记录时空对齐的全身姿态与手部作用力，这些数据经过动力学可行性缩放后，在随机手部扰动下与大规模开源动作数据混合。通过四阶段渐进式训练范式，Thor2引入有界的特征空间残差分支，以缓解混合训练过程中的表征干扰……（原文摘要在此处截断）

    arXiv:2612.05666v1 Announce Type: cross  Abstract: Humanoid robots performing contact-rich tasks must maintain motion tracking accuracy and whole-body balance under external loads. However, conventional imitation learning relies on kinematic-only demonstrations lacking synchronized forces, whereas heuristic synthetic forces in simulation fail to capture realistic motion-force phase coupling and often degrade unloaded tracking fidelity. We present Thor2, a force-aware whole-body control framework learned from synchronized motion-force demonstrations. Our portable acquisition system integrates VR motion capture with bimanual 3-axis force sensing to record spatiotemporally aligned whole-body poses and hand forces, which undergo dynamics-feasible scaling and are mixed with large-scale open-source motions under random hand perturbations. Through a four-stage progressive training paradigm, Thor2 introduces a bounded feature-space residual branch to mitigate representational interference duri
    
[^294]: 一个时间序列值24个特征：用稀疏自编码器读取时间序列形状

    A Time Series is Worth 24 Features: Reading Time Series Shapes with Sparse Autoencoders

    [https://arxiv.org/abs/2612.01593](https://arxiv.org/abs/2612.01593)

    该论文提出利用调色板增强训练稀疏自编码器，将时间序列图表的特征分离为内容和风格两个特征库，从而解耦信号信息与颜色风格，并证明内容库承载了模型回答时间序列问题所需的主要信息。

    

    图表使视觉-语言模型能够通过读取趋势、周期和尖峰等模式来回答关于时间序列的问题。模型在看到这些模式的同时也会看到绘制它们所用的颜色，因此即使底层信号完全相同，仅仅改变调色板也会改变其视觉表示。事实上，那些对信号变化产生响应的特征往往同样会对重新着色产生响应。我们利用调色板增强来训练一个稀疏自编码器，将这两种变化来源分离为内容库和风格库。置零干预实验表明，内容库承载了重建模型用于回答时间序列相关问题的大部分信息，而风格库的贡献很小。

    arXiv:2612.01593v1 Announce Type: new  Abstract: Plots let vision-language models answer questions about time series by reading patterns such as trends, cycles, and spikes. The model sees those patterns alongside the colors used to draw them, so a simple change of palette can alter its visual representation even when the underlying signal is identical. In fact, the very features that respond to a change in the signal often respond to recoloring as well. We use palette augmentations to train a sparse autoencoder to separate these two sources of variation into content and style banks. Zero-out interventions show that the content bank carries most of the information the reconstructed model uses to answer questions about the time series, with little contribution from the style bank.
    
[^295]: 哪种构型能胜任任务？面向可分离与合并模块化机器人的认证能力预测

    Which Configuration Can Do the Job? Certified Capability Prediction for Modular Robots That Split and Merge

    [https://arxiv.org/abs/2611.41702](https://arxiv.org/abs/2611.41702)

    该论文提出“认证能力预测”方法，仅凭一次12秒的测试行驶，结合模块状态学习估计器、候选构型物理仿真和校准安全裕度，为模块化机器人分离或合并后的每种可能构型的运动能力提供带统计保证的下界，从而避免误认证无法胜任任务的构型。

    

    一个会分离和合并的模块化机器人团队，必须在重新配置之前知道其可能的构型中哪些能够完成任务。这之所以困难有两个原因：对接会掩盖弱模块，因为健康的邻居模块会带着它们移动；而与其他团队合并则会产生一个从未被驱动过的构型。我们提出了认证能力预测：通过对当前组装体的一次12秒测试行驶，为每个可能的子构型或合并构型在各个方向上的运动能力给出下界。统计保证限制了将某个构型认证为能完成其实际上无法完成的任务（即不安全承诺）的概率。我们表明测试行驶只能观察到这些答案中的一部分；其余答案通过电机模型进行外推，其准确性仅取决于该模型的可靠程度。该认证结合了每个模块状态的学习估计器、每个候选构型的物理仿真以及一个经过校准的安全裕度。在一项预先注册的仿真研究中……

    arXiv:2611.41702v1 Announce Type: cross  Abstract: A modular robot team that splits and merges must know, before it reconfigures, which of its possible configurations can do a job. This is hard for two reasons. Docking hides weak modules, because healthy neighbours carry them, and a merge with another team creates a configuration that has never been driven. We introduce certified capability prediction: from one 12-s test drive of the current assembly, give a lower bound on how well every possible child or merge can move in each direction. A statistical guarantee limits the chance of certifying a configuration for a job it cannot do (an unsafe commitment). We show that the test drive observes only some of these answers; the rest are extrapolated through a model of the motors, and are only as right as that model. The certificate combines a learned estimator of each module's state, a physics simulation of each candidate and one calibrated safety margin. In a pre-registered simulation stud
    
[^296]: 基于动作块的提升贝尔曼线性规划用于引导视觉-语言-动作（VLA）策略

    Lifted Bellman Linear Programming over Action Chunks for Steering VLA Policies

    [https://arxiv.org/abs/2611.39337](https://arxiv.org/abs/2611.39337)

    提出提升贝尔曼线性规划（LBLP），在以h步动作块为动作的宏观MDP上通过线性规划而非时序差分学习来获得评论家，无需目标网络、Q集成或训练中调用策略，从而引导冻结的VLA策略在测试时更好地选择动作块。

    

    视觉-语言-动作（VLA）模型通过模仿学习进行训练，因此受限于演示数据的质量，并且无法利用部署后所收集的经验。从这些经验中学到的评论家（critic）可以对冻结的VLA在测试时采样的动作块进行评分，但现有的评论家通过时序差分（TD）学习进行训练，并依赖目标网络和集成方法来保持稳定。我们转而从线性规划中获得评论家。我们在以h步动作块为动作的宏观MDP上构建了提升贝尔曼线性规划（LBLP），证明其唯一解是数据中动作块上的最优Q值和V值，并用乘子法求解该规划（CAL-LBLP）：在一个视觉-语言骨干网络上使用单个Q和V，无需目标网络，无需Q集成，训练过程中也无需调用任何策略。由于评论家倾向于高估其在训练中未见过的动作块……（原文摘要到此被截断）

    arXiv:2611.39337v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models are trained by imitation learning, so they are limited by the quality of their demonstrations and cannot use the experience that they gather after deployment. A critic learned from this experience can score the action chunks that a frozen VLA samples at test time, but existing critics are trained by temporal-difference (TD) learning and rely on target networks and ensembles to keep it stable. We instead obtain the critic from a linear program. We formulate the Lifted Bellman Linear Program (LBLP) on the macro MDP whose actions are $h$-step action chunks, prove that its unique solution is the optimal $Q$ and $V$ over the chunks in the data, and solve it with the method of multipliers (CAL-LBLP): a single $Q$ and $V$ on one vision-language backbone, with no target network, no $Q$ ensemble, and no call to any policy during training. Since a critic tends to overestimate chunks that it did not see in trai
    
[^297]: 跨任务共享修正：面向预训练机器人策略的可泛化动作编辑研究

    Sharing Corrections across Tasks: A Study of Generalizable Action Editing for Pretrained Robot Policies

    [https://arxiv.org/abs/2611.38517](https://arxiv.org/abs/2611.38517)

    该研究证明，在大量源任务上训练的单个共享动作编辑器可泛化到从未见过的任务上，将LIBERO-130的held-out成功率从23.3%提升至50.0–57.6%，且收益随源任务广度增加而增大、受损随修正幅度减小而降低。

    

    动作编辑方法通过在线强化学习来改进冻结的机器人策略，但通常一次只针对一个任务。我们测试了单个共享编辑器能否迁移到编辑器从未训练过的任务上——在这些任务上基础策略已进行过微调，但编辑器并未在其上训练。在LIBERO-130基准上，基于三种训练方案在112个源任务上训练的编辑器，将held-out任务的平均成功率从23.3%提升至50.0–57.6%，且在这些任务上未做任何更新。每个“基础策略-编辑器”回合对的结果可分为被拯救、保持、受损或仍然失败，净收益为拯救减去受损。随着源任务广度的增加，拯救率上升而受损率下降，但六个16任务方案在源任务上的表现排名无法延续到held-out任务。收益集中在基础策略很少能解决的任务上，而受损则集中在基础策略至少能解决一半的任务上。受损程度与修正幅度相关：软惩罚方案仅损害4.9–6.2%的held-out回合，而带输出界限的方案损害达10.2%，且在推理时将修正幅度减半可降低损害。

    arXiv:2611.38517v1 Announce Type: cross  Abstract: Action-editing methods refine frozen robot policies via online reinforcement learning, typically one task at a time. We test whether a single shared editor transfers to editor-held-out tasks, on which the base policy was fine-tuned but no editor was trained. On LIBERO-130, editors trained on 112 source tasks under three recipes raise mean held-out success from 23.3% to 50.0-57.6% with no update on those tasks. Each base-editor episode pair is rescued, kept, harmed, or still failed, and the gain is rescue minus harm. Rescue grows and harm falls with source breadth, while the source-task ranking of six 16-task recipes does not carry over to held-out tasks. Gains concentrate on tasks the base rarely solves, and harm on tasks it solves at least half the time. Harm follows correction size: soft-penalty recipes harm 4.9-6.2% of held-out episodes, against 10.2% with output bounds, and halving the correction at inference lowers harm. A fixed s
    
[^298]: OrangeTree：一种支持多输入多输出长度的线性与树结构时间序列预测模型

    OrangeTree: A Linear and Tree-based Time Series Forecasting Model Supporting Multiple Input and Output Lengths

    [https://arxiv.org/abs/2611.31905](https://arxiv.org/abs/2611.31905)

    OrangeTree通过分段树编码器、逆树解码器以及范围加权与特征融合机制，提出了一种将模型参数与序列长度解耦的线性树结构架构，在统一框架内实现了多输入多输出长度的时间序列预测，并在六个基准上达到了SOTA性能。

    

    时间序列预测（TSF）模型存在一个关键的僵化问题：单一架构无法处理多输入多输出长度。目前的变通方法，如填充或自回归，往往会带来计算冗余或误差累积问题。我们提出了OrangeTree，这是一种线性与树结构相结合的架构，将模型参数与序列长度解耦。它采用分段树编码器和逆树解码器，在统一框架内将多长度的输入历史转化为多长度的输出预测。至关重要的是，范围加权器和特征融合器衔接了这些组件，动态选择并融合相关范围以构建最优的预测上下文。在六个基准数据集上的实验证实，OrangeTree实现了SOTA性能。在MIOL设置中，它在没有明显精度下降或计算量大幅增加的情况下，达到了与固定长度模型相当的精度。

    arXiv:2611.31905v1 Announce Type: new  Abstract: Time series forecasting (TSF) models suffer from a critical rigidity: the inability to handle Multiple Input and Output Lengths (MIOL) within a single architecture. Current workarounds, such as padding or autoregression, often incur computational redundancy or suffer from error accumulation. We propose OrangeTree, a linear and tree-based architecture that decouples model parameters from sequence lengths. It employs a Segment Tree Encoder and an Inverse Tree Decoder to translate multi-length input history into multi-length output predictions within a unified framework. Crucially, a Range Weighter and a Feature Fuser bridge these components, dynamically selecting and fusing relevant ranges into optimal contexts for forecasting. Experiments on six benchmarks confirm OrangeTree achieves the SOTA performance. In MIOL settings, it matches the accuracy of length-fixed models without substantial accuracy degradation or a substantial increase in 
    
[^299]: QASparse：具有定制预算与令牌的查询自适应稀疏注意力

    QASparse: Query-Adaptive Sparse Attention with Tailored Budgets and Tokens

    [https://arxiv.org/abs/2611.29280](https://arxiv.org/abs/2611.29280)

    QASparse提出了一种查询自适应的稀疏注意力机制，在保留跨头共享重要性估计效率的同时，根据查询需求动态定制计算预算与令牌选择，并借助专用内核高效执行，从而加速大模型长序列预填充推理。

    

    大型语言模型中的长序列推理受到预填充阶段高成本的制约，其中密集注意力的计算量随上下文长度呈二次方增长。利用注意力头之间的相似性提供了一种减少冗余计算的途径。此前这一方向的方法依赖于局部的查询观测来确定头级别的计算复用或预算分配。然而，头间相似性并不意味着各查询区域具有统一的需求，因此如何适应不同查询区域变化的预算需求和令牌选择偏好成为一个关键挑战。我们提出了QASparse，一种具备硬件高效执行能力的查询自适应稀疏注意力机制。QASparse在保留共享跨头重要性估计效率的同时，使计算预算和令牌选择适应查询需求，并通过专用内核执行这些动态稀疏决策。其查询自适应性源于两个（内容在此处截断）……

    arXiv:2611.29280v1 Announce Type: cross  Abstract: Long-sequence inference in large language models is constrained by the high cost of prefilling, where dense attention scales quadratically with context length. Exploiting similarity across attention heads offers a way to reduce redundant computation. Prior approaches in this direction have relied on localized query observations to determine head-level computation reuse or budget allocation. However, inter-head similarity does not imply uniform query requirements, leaving adaptation to varying budget needs and selection preferences across query regions a key challenge. We introduce QASparse, a Query-Adaptive Sparse attention mechanism with hardware-efficient execution. QASparse preserves the efficiency of shared cross-head importance estimation while adapting computational budgets and token selections to query requirements, and it executes these dynamic sparse decisions through dedicated kernels. Its query adaptivity stems from two comp
    
[^300]: SDG：面向线性注意力的分块边界状态依赖门控

    SDG: State-Dependent Gating at Chunk Boundaries for Linear Attention

    [https://arxiv.org/abs/2611.26637](https://arxiv.org/abs/2611.26637)

    提出SDG方法，通过在分块边界处依据记忆状态的变化计算逐元素门控，为线性注意力模型提供状态反馈的遗忘机制，同时保持块内并行计算的高效性。

    

    近期的门控线性注意力模型使用状态无关的门控机制，该门控由token表示计算得出，而不直接读取循环记忆。这种设计支持高效的分块计算：序列被划分为连续token组成的块，并在每个块内进行并行计算。然而，即使层中存储的信息不同，相同的token表示仍会产生相同的门控。我们提出了状态依赖门控（SDG），它根据记忆在一个块上的变化计算逐元素门控，并将其应用于块的边界。这在保持每个块内并行计算的同时，为遗忘机制提供了状态反馈。我们为Gated DeltaNet、Kimi Delta Attention、Gated DeltaNet-2和Mamba-3开发了融合内核。我们的理论分析在信号-噪声模型下量化了状态依赖的逐元素门控在重建方面的潜在收益。我们还表明，边界衰减（摘要在此处被截断）

    arXiv:2611.26637v1 Announce Type: cross  Abstract: Recent gated linear attention models use state-independent gates, computed from token representations without directly reading the recurrent memory. This design supports efficient chunkwise computation: sequences are divided into chunks of consecutive tokens, with parallel computation within each chunk. However, the same token representation produces the same gate, even when the layer stores different information. We introduce State-Dependent Gating (SDG), which computes element-wise gates from the change in memory over a chunk and applies them at the chunk boundary. This provides state feedback for forgetting while preserving parallel computation within each chunk. We develop fused kernels for Gated DeltaNet, Kimi Delta Attention, Gated DeltaNet-2, and Mamba-3. Our theoretical analysis quantifies the potential reconstruction benefits of state-dependent, element-wise gating under a signal--noise model. We also show that boundary decay 
    
[^301]: 注意你在哪里线性化：预测与校正模型合并中的干扰

    Watch Where You Linearize: Predicting and Correcting Model-Merging Interference

    [https://arxiv.org/abs/2611.25000](https://arxiv.org/abs/2611.25000)

    该论文发现，一阶方向导数只有在接收模型处评估才能有效预测模型合并中的干扰——可将基线准确率误差减半，而在共享预训练主干处评估则几乎无法预测干扰。

    

    模型合并通过将各自微调得到的任务向量加到共享主干网络上，从而组合多个分别微调的模型。目前对干扰的评估通常只能在构建并测试候选合并之后进行，这使得系数搜索的成本很高。我们证明，任务A的输出沿任务B向量方向的一阶方向导数可以预测干扰，但前提是必须在合适的模型处进行评估。在接收模型处，该导数能够逐任务、逐样本地预测邻近的合并结果，将无变化基线的准确率误差减半，并识别出大多数预测发生翻转的样本。对于完整的多任务合并，单次评估是不够的，需要沿合并路径进行两次评估。然而，在共享的预训练主干处，该导数在我们的视觉实验中与实际发生的变化几乎正交，在LoRA语言模型的初步实验中也仅具有部分预测能力。控制实验将这种失败与沿接收模型的位移联系起来。

    arXiv:2611.25000v1 Announce Type: new  Abstract: Model merging combines separately fine-tuned models by adding their task vectors to a shared backbone. Interference is typically assessed only after constructing and evaluating a candidate merge, making coefficient search expensive. We show that a first-order directional derivative of task A's outputs along task B's vector can predict interference, but only when evaluated at the appropriate model.   At the receiver model, this derivative forecasts nearby merges per task and per example, halves the accuracy error of a no-change baseline, and identifies most examples whose predictions flip. For full multi-task merges, a single evaluation is insufficient; two evaluations along the merge path are needed. At the shared pretrained backbone, however, the derivative is nearly orthogonal to realized changes in our vision experiments and only partly predictive in LoRA language-model pilots. Controls link this failure to displacement along the rece
    
[^302]: 一个统一的推理过程支撑着工作记忆的行为与神经环路

    A single inference process underlies the behavior and neural circuits of working memory

    [https://arxiv.org/abs/2611.22054](https://arxiv.org/abs/2611.22054)

    该论文提出 MemGP 理论，将工作记忆统一为对特征空间连续函数的概率推断过程，从而在计算、算法和神经环路三个层面同时解释了工作记忆的多种行为与神经现象。

    

    工作记忆将过去的输入在线保持以供未来行为使用。尽管经过数十年的研究，关于工作记忆的解释仍然分散在不同的分析层面之间，并存在长期争论：其容量究竟反映离散的“槽位”还是连续的“资源”、注意如何改善回忆、以及其表征依赖持续神经放电还是“活动静默”状态。在此，我们展示了一个同时在计算、算法和神经环路三个分析层面上明确规定的理论——MemGP——能够解释工作记忆中多样的行为与神经现象。在计算层面，MemGP 将工作记忆视为对特征空间上一个连续函数的概率推断，其变分目标在记忆强度与高斯过程先验之间取得平衡。在算法层面，记忆的写入、存储和读取对应于用一组有限的诱导点来近似该后验分布。

    arXiv:2611.22054v1 Announce Type: cross  Abstract: Working memory holds past inputs online for future behavior. Despite decades of research, accounts of working memory remain divided across levels of analysis, with long-standing debates on whether its capacity reflects discrete slots or continuous resources, how attention improves recall, and whether its representations rely on persistent neural firing or activity-silent states. Here we show that MemGP, a theory that is specified at the computational, algorithmic, and circuit levels of analysis simultaneously, can explain diverse behavioral and neural phenomena in working memory. At the computational level, MemGP casts working memory as probabilistic inference over a continuous function on feature space, with a variational objective that balances memory strength against a Gaussian-process prior. At the algorithmic level, writing, storing, and reading of memories correspond to approximating this posterior with a finite set of inducing p
    
[^303]: Limite 1B - Violetto：技术报告

    Limite 1B - Violetto: Technical Report

    [https://arxiv.org/abs/2611.21646](https://arxiv.org/abs/2611.21646)

    Limite 1B - Violetto 是一个仅 10 亿参数的数学推理模型，通过在精心策划的数学语料上从头训练，并结合知识蒸馏、监督微调与 RLVR 后训练，在 AIME 2026 上取得 94.01% 的成绩，性能媲美参数量数倍于它的模型。

    

    我们推出了 Limite 1B - Violetto，这是一个专为高吞吐量数学推理设计的十亿参数模型。Limite 在一个精心策划、以数学为核心的语料库上从头训练，共使用了 2370 亿个 token，并支持最长 131k token 的上下文长度。其架构与训练方案是协同开发的，旨在最大化推理能力的同时保持训练和推理成本较低。后训练阶段结合了知识蒸馏、针对性的监督微调以及在精选课程上的 RLVR（基于可验证奖励的强化学习）。Limite 在 AIME 2026 上取得了 94.01% 的成绩，在 BeyondAIME 上取得了 74.25% 的成绩，在我们的评测套件中跻身于参数量为其数倍的模型之列。该模型刻意只进行了轻度的指令微调：它主要被定位为单轮数学求解器以及大型系统中快速并行运行的组件，而非通用助手。我们发布了该模型、其基础模型和价值模型检查点，以及一套经过优化的服务栈。

    arXiv:2611.21646v1 Announce Type: new  Abstract: We present Limite 1B - Violetto, a one-billion-parameter model designed for high-throughput mathematical reasoning. Limite is trained from scratch on 237 billion tokens from a carefully curated, mathematics-centric corpus and supports context lengths of up to 131k tokens. Its architecture and training recipe were developed together to maximize reasoning capability while keeping training and inference costs low. Post-training combines knowledge distillation, targeted supervised fine-tuning, and RLVR on a curated curriculum. Limite achieves 94.01% on AIME 2026 and 74.25% on BeyondAIME, placing it among models many times its size on our evaluation suite. The model is deliberately only lightly instruction-tuned: it is intended primarily as a single-turn mathematical solver and as a fast, parallel component of larger systems, rather than as a general-purpose assistant. We release the model, its base and value checkpoints, and an optimized ser
    
[^304]: 分阶段语义蒸馏：在分阶段LLM智能体的低算力非LLM代理中保留自由形式语义

    Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent

    [https://arxiv.org/abs/2611.19299](https://arxiv.org/abs/2611.19299)

    该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。

    

    分阶段LLM智能体使市场与社交模拟器更加真实，但一次由200个智能体、十个指数组成的市场模拟器运行102天需要发出203,100次语言模型调用，且仅返回一种实现结果。传统的低算力蒸馏会丢失其自由形式的中间状态。我们提出分阶段语义蒸馏——一种低算力方法，可在由单条记录轨迹训练的非LLM学生模型中保留非结构化语义。冻结编码器将每个教师输出映射为1024维向量；学生模型接收带类型、带阶段标签且具有阶段特定可见性的向量，接受联合监督，并通过调度的自历史进行训练。一条TwinMarket轨迹即可训练出1320万参数的确定性学生模型，在单块8-GB GPU上1658秒内完成训练，运行时无需任何教师或解码器调用、无需文本生成（每次决策0.14毫秒）。其分析结果与教师保持高度接近（余弦相似度0.943），且在智能体之间交换语义输入会改变64.7%的决策……

    arXiv:2611.19299v1 Announce Type: new  Abstract: Staged LLM agents make market and social simulators realistic, but one 102-day run of a 200-agent, ten-index market simulator issues 203,100 language-model calls and returns one realization. Conventional low-compute distillation drops their free-form intermediate state. We present staged semantic distillation, a low-compute method that preserves non-structured semantics in a non-LLM student trained from one recorded trace. A frozen encoder maps each teacher output to a 1024-d vector; the student sees typed stage-tagged vectors with stage-specific visibility, is jointly supervised, and trains with scheduled self-history. One TwinMarket trace yields a 13.2M-parameter deterministic student that trains in 1,658 seconds on one 8-GB GPU and runs with zero teacher or decoder calls and no text generation (0.14 ms per decision). Its analysis stays close to the teacher (cosine 0.943), and swapping semantic inputs between agents moves 64.7% of deci
    
[^305]: 随机核模态分解：信息、不确定性与条件状态推断

    Stochastic Kernel Mode Decomposition: Information, Uncertainty, and Conditional Regime Inference

    [https://arxiv.org/abs/2611.16874](https://arxiv.org/abs/2611.16874)

    本文提出随机核模态分解的有限高斯坐标实现，并推导出精确判据以刻画当测量质量变化时固定坐标模态信息在何种条件下仍足以进行状态分类与推断。

    

    随机核模态分解将KMD表示与随机模态函数或过程的联合状态条件律相结合。本文研究其有限高斯坐标实现，该实现利用参考模态后验来计算状态概率与条件重构。其核心问题是：随着测量质量的变化，哪些模态信息仍然保持充分。对于在独立变化的已知噪声方差下的中心化高斯状态，当且仅当各类别共享所有互协方差，且类别相关的方差仅出现在该协方差图的孤立坐标上时，固定坐标能量才是充分的。我们将该准则扩展到非零均值情形，并证明在自由变化的相关噪声下，即使是两个不同的中心化状态，也需要完整的二次特征空间才能实现固定的线性对数几率解码器。在固定质量下，一个三状态例子……（原文摘要至此截断）

    arXiv:2611.16874v2 Announce Type: replace-cross  Abstract: Stochastic Kernel Mode Decomposition (sKMD) combines a KMD representation with joint regime-conditioned laws of random mode functions or processes. This paper studies its finite Gaussian coordinate implementation, which uses the reference mode posterior to compute regime probabilities and conditional reconstructions. Its central question is which modal information remains sufficient as measurement quality changes. For centered Gaussian regimes under independently varying known noise variances, fixed coordinate energies are sufficient precisely when the classes share every cross-covariance and class-dependent variances occur only at isolated coordinates of that covariance graph. We extend the criterion to nonzero means and show that, with freely varying correlated noise, even two distinct centered regimes require the complete quadratic feature span for a fixed linear log-odds decoder. At fixed quality a three-regime example has 
    
[^306]: EgoX：基于具身梦境的第一人称视角跨具身操作

    EgoX: Egocentric Cross-Embodiment Manipulation with Embodiment Dreaming

    [https://arxiv.org/abs/2611.16728](https://arxiv.org/abs/2611.16728)

    EgoX提出了一种第一人称视角的跨具身学习框架，通过为每个观测和动作模态配置专用分词器与专家模块、共享Transformer主干，并借助仅在训练阶段使用的“具身梦境”未来状态预测目标，使通用操作策略能够有效利用人类、真实机器人和仿真智能体的异构演示数据。

    

    通用操作策略可以从人类、真实机器人和仿真智能体的互补经验中受益。然而，三者之间在形态结构、感知方式和控制接口上的差异，使得从它们组合的演示数据中进行有效学习变得困难。我们提出了EgoX，一个第一人称视角的跨具身学习框架，通过语义上相互对应的观测模态和动作模态来组织异构演示数据。EgoX在这一混合数据上预训练一个带具身梦境的模块化跨具身Transformer（MXT+），并在目标具身的演示数据上进行微调。在每个具身体内，MXT+为每个观测模态分配一个专用的分词器，为每个动作模态分配一个专用的专家，而Transformer主干则在所有具身之间共享。一个仅在训练阶段使用的具身梦境目标函数用于预测未来视觉状态和本体感觉状态的潜在表示，从而鼓励共享主干……（原文摘要在此处截断）

    arXiv:2611.16728v1 Announce Type: cross  Abstract: Generalist manipulation policies can benefit from the complementary experience of humans, real robots, and simulated agents. However, differences in morphology, sensing, and control interfaces make it difficult to learn effectively from their combined demonstrations. We introduce EgoX, an egocentric cross-embodiment learning framework that organizes heterogeneous demonstrations through semantically corresponding observation and action modalities. EgoX pretrains a Modularized Cross-Embodiment Transformer with Embodiment Dreaming (MXT+) on this mixture and fine-tunes it on target-embodiment demonstrations. Within each embodiment, MXT+ assigns a dedicated tokenizer to each observation modality and a dedicated expert to each action modality, with a Transformer trunk shared across embodiments. A training-only embodiment-dreaming objective predicts latent representations of future visual and proprioceptive states, encouraging the shared trun
    
[^307]: 泛化因果决策：马尔可夫等价性、可迁移性与反事实

    Generalizing Causal Decision-Making: Markov Equivalence, Transportability and Counterfactuals

    [https://arxiv.org/abs/2611.14066](https://arxiv.org/abs/2611.14066)

    本文将结构因果老虎机推广至三种更一般的场景——通过马尔可夫等价性刻画部分已知因果结构下可能最优的最小干预集、利用部分可迁移性从源环境推导目标奖励边界并获得遗憾保证、以及构建支持反事实行动的反事实结构因果老虎机框架。

    

    结构因果老虎机在奖励机制未知时，利用因果知识来指导探索。本文将该该方法扩展至部分已知的因果结构、来自其他环境的信息以及可实现的反事实行动。首先，我们在马尔可夫等价性下发展了最小干预集的图判别准则，并刻画了极大祖先图中可能最优的最小干预集；提出了一种搜索算法，用以找到在偏祖先图所表示的至少一个图中可能最优的干预集。其次，我们通过部分可迁移性从源分布推导出目标奖励的边界，并考虑了不可操纵变量；支配关系为动作剪枝和受限探索提供了进一步的边界，并在有效先验边界下具有遗憾保证。第三，我们在由指定实验能力所支持的行动上构建了反事实结构因果老虎机。

    arXiv:2611.14066v1 Announce Type: new  Abstract: Structural causal bandits use causal knowledge to guide exploration when reward mechanisms are unknown. This paper extends the approach to partially known causal structure, information from other environments, and realizable counterfactual actions. First, we develop graphical criteria for minimal intervention sets under Markov equivalence and characterize possibly-optimal minimal intervention sets for maximal ancestral graphs. A search algorithm finds sets that are possibly optimal in at least one graph represented by a partial ancestral graph. Second, we derive target reward bounds from source distributions through partial transportability, accounting for non-manipulable variables. Dominance relations provide further bounds for action pruning and restricted exploration, with a regret guarantee under valid prior bounds. Third, we formulate counterfactual structural causal bandits over actions supported by specified experimental capabilit
    
[^308]: ConvLUT：面向超低延迟LUT推理的卷积架构再思考

    ConvLUT: Rethinking Convolutional Architectures for Ultra-Low-Latency LUT-Based Inference

    [https://arxiv.org/abs/2611.11507](https://arxiv.org/abs/2611.11507)

    ConvLUT提出了一系列可完全展开并映射到FPGA查找表的卷积神经网络架构，通过统一的LUT卷积框架、解决感受野维度瓶颈的LUT树以及通道分区LUT池化层等创新，在MLPerf Tiny基准上实现了超低延迟推理。

    

    基于查找表（LUT）的神经网络为FPGA上的超低延迟推理提供了一条极具吸引力的路径。然而，现有的基于LUT的神经网络大多局限于MLP风格的拓扑结构，使得结构化的视觉与音频任务未能得到充分探索。我们提出了ConvLUT，这是一系列面向MLPerf Tiny基准测试的、可完全展开并映射到LUT的卷积架构。它由一个围绕LUT层次树构建的标准卷积模型和一个遵循MobileNet设计理念的深度可分离模型组成。这些架构得益于四项关键贡献：在显式扇入约束下支持标准卷积、深度卷积和逐点卷积的统一LUT卷积框架；解决k²c感受野维度瓶颈的LUT树；取代传统空间池化的通道分区LUT池化层；以及一个硬件感知的迭代……（原文摘要在此处截断）

    arXiv:2611.11507v2 Announce Type: replace  Abstract: Lookup-table (LUT)-based neural networks (NNs) offer a compelling path to ultra-low-latency inference on FPGAs. However, existing LUT-based neural networks have largely been restricted to MLP-style topologies, leaving structured vision and audio tasks underexplored. We present ConvLUT, a family of fully unrolled LUT-mappable convolutional architectures targeting the MLPerf Tiny benchmarks. It is comprised of a standard convolutional model built around a hierarchical tree of LUTs and a depthwise separable model following the MobileNet design philosophy. These architectures are enabled by four key contributions: a unified LUT-based convolutional framework supporting standard, depthwise, and pointwise convolutions under explicit fan-in constraints; a LUT-tree that addresses the $k^2c$ receptive field dimensionality bottleneck; a channel-partitioned LUT pooling layer that replaces conventional spatial pooling; and a hardware-aware iterat
    
[^309]: RouteREPA：面向Just Image Transformer的路由化表示对齐方法

    RouteREPA: Routed Representation Alignment for Just Image Transformers

    [https://arxiv.org/abs/2611.02941](https://arxiv.org/abs/2611.02941)

    提出RouteREPA方法，通过轻量级路由机制化解像素空间扩散Transformer中判别性对齐与像素重建之间的表示冲突，实现高效的表示对齐加速训练。

    

    表示对齐被广泛用于加速潜空间扩散Transformer（DiTs）的训练。然而，将其应用于像素空间模型（如Just Image Transformers，JiT）却面临挑战。我们的分析揭示了判别性对齐与像素空间生成之间存在显著的表示冲突。与其潜空间对应模型相比，JiT学习到的表示与DINOv2的对齐程度明显更低。将REPA应用于JiT会持续降低其中间表示的可重建性，而这种现象在Latent JiT中并未被观察到。我们将这一冲突归因于JiT直接重建像素，这要求其表示在网络的不同深度上分层编码判别性语义以及与重建相关的视觉信息。为解决这些挑战，我们提出了路由表示对齐，该方法使用轻量级的表示……（原文摘要此处被截断）

    arXiv:2611.02941v2 Announce Type: replace-cross  Abstract: Representation alignment (REPA) is widely used to accelerate the training of latent-space diffusion transformers (DiTs). However, applying it to pixel-space models such as Just Image Transformers (JiT) is challenging. Our analysis reveals a pronounced representation conflict between discriminative alignment and pixel-space generation. Compared with its latent counterpart, JiT learns representations that are substantially less aligned with DINOv2. Applying REPA to JiT consistently reduces the reconstructability of its intermediate representations, whereas this effect is not observed in Latent JiT. We attribute this conflict to JiT directly reconstructing pixels, which requires its representations to hierarchically encode discriminative semantics and reconstruction-relevant visual information across network depths. To address these challenges, we propose Routed Representation Alignment (RouteREPA), which uses lightweight, represe
    
[^310]: 分阶段潘多拉魔盒：成本感知分阶段搜索的保留指数

    The Staged Pandora's Box: Reservation Indices for Cost-Aware Staged Search

    [https://arxiv.org/abs/2611.02722](https://arxiv.org/abs/2611.02722)

    该论文提出了带可收集阶段的分阶段潘多拉魔盒模型，证明了精确的覆盖看涨期权递归可为每个候选者生成保留指数，并证明当该指数超过在职者时推进指数最大的候选者是最优策略。

    

    分阶段搜索通过一系列阶段逐个推进候选者，为每个阶段付费，并以可保留的最佳结果停止。有些阶段只为后续决策提供信息；另一些阶段则产生可以保留的结果。我们将这些选择表述为一个具有指定可收集阶段集合的分阶段潘多拉魔盒问题。当每个候选者的观测值和预期成本仅取决于其自身历史时，我们证明了一个精确的覆盖看涨期权递归为每个候选者生成一个保留指数，并且在该指数超过当前在职者时推进指数最大的候选者是最优策略。同一递归给出了最优值以及每次推进或停止的精确损失。该框架恢复了经典的单阶段搜索、嵌套检查以及全可收集的马尔可夫设置，并且能够为问题变化定价：使某个阶段变为可收集或降低成本，会通过一个显式的覆盖看涨期权超出量（可能为零）来提高问题价值，且可恢复……

    arXiv:2611.02722v2 Announce Type: replace  Abstract: A staged search advances one candidate at a time through a ladder of stages, pays for each stage, and stops with the best result it may keep. Some stages only inform later decisions; others yield a result that can be kept. We formulate these choices as a staged Pandora's box with a designated set of collectable stages. When each candidate's readings and expected costs depend only on its own history, we show that an exact covered-call recursion gives each candidate a reservation index, and that advancing a candidate of largest index while that index exceeds the incumbent is optimal. The same recursion gives the optimal value and the exact loss of every advance or stop. It recovers classical single-stage search, nested inspection and the all-collectable Markov setting, and it prices changes to the problem: making a stage collectable or lowering a cost raises the value by an explicit covered-call overshoot, which can be zero, and resumi
    
[^311]: 面向视角鲁棒三维理解的李路由视觉语言模型

    Lie Routing Vision Language Models for View-Robust 3D Understanding

    [https://arxiv.org/abs/2611.02306](https://arxiv.org/abs/2611.02306)

    提出LieVLM框架，通过李群（SO(3)）路由机制利用VGGT几何令牌预测的旋转参数对投影视觉特征施加局部旋转修正并门控融合，从而缓解视角诱导的语义漂移，使多模态大语言模型在多视角RGB观测下实现视角鲁棒的三维理解。

    

    多模态大语言模型（MLLMs）在基于多视角RGB观测的三维场景理解方面已取得显著进展。然而，固定的物体和查询在不同相机视角下可能引发不一致的目标相关响应，我们将这一现象表征为“视角诱导的语义漂移”。我们提出LieVLM，一个用于视角鲁棒三维理解的李路由框架。受视角变化中旋转分量的启发，李路由通过在所学习的三维子空间内对投影特征施加局部SO(3)变换来适配视觉表示。由VGGT提取的几何令牌用于预测局部旋转参数和逐通道路由系数。一个闭式Padé–Cayley映射对投影后的视觉特征进行变换，其相对于恒等映射的修正量被投影回去，并通过门控机制融合进原始的视觉特征和几何特征中。这一设计保留了预训练的语义与方向……

    arXiv:2611.02306v2 Announce Type: replace-cross  Abstract: Multimodal Large Language Models (MLLMs) have made substantial progress in 3D scene understanding from multi-view RGB observations. Yet a fixed object and query can elicit inconsistent target-related responses across camera viewpoints, a phenomenon we characterize as viewpoint-induced semantic drift. We introduce LieVLM, a Lie routing framework for view-robust 3D understanding. Motivated by the rotational component of viewpoint change, Lie routing adapts visual representations by applying local $\mathrm{SO}(3)$ transformations to projected features within learned three-dimensional subspaces. Geometry tokens extracted by VGGT predict local rotation parameters and channel-wise routing coefficients. A closed-form Pad\'e--Cayley map transforms projected visual features, whose identity-relative corrections are projected back and gated into the original visual and geometry features. This design retains the pretrained semantic and dir
    
[^312]: 面向冻结-解冻贝叶斯优化的成本感知停止：单步前瞻何时足够？

    Cost-Aware Stopping for Freeze-Thaw Bayesian Optimization: When Does One-Step Lookahead Suffice?

    [https://arxiv.org/abs/2610.42085](https://arxiv.org/abs/2610.42085)

    该论文为冻结-解冻贝叶斯优化提出了一种成本感知的EI停止规则，证明其期望效用不低于立即停止，并构建两步前瞻价值下界证书来识别过早停止；实验表明在高成本场景下单步前瞻通常已足够，而低成本场景下修正方法更有价值。

    

    冻结-解冻贝叶斯优化（BO）以可恢复的增量方式评估候选对象，但通常在预算耗尽或收敛性检验时才停止。我们最大化一种不依赖预算的效用函数——即最佳观测得分减去每次增量的成本——并采用单步前瞻：在固定代理模型下推进期望改进（EI）最大的候选对象，一旦没有任何EI超过成本便停止。这一规则称为EI停止，其期望效用从不低于立即停止，但它可能过早停止。我们构建了一个证书——即两步前瞻价值的下界——用以证明此类停止是过早的，且在代理模型下重复这一修正过程从不会降低期望效用。在代理模型下，EI停止在低成本时平均而言是过早的，而在高成本时损失很小。在三个超参数优化基准上，一项预先注册的测试发现，在大多数高成本设置中，EI停止不劣于修正方法，而修正方法在……

    arXiv:2610.42085v1 Announce Type: new  Abstract: Freeze-thaw Bayesian optimization (BO) evaluates candidates in resumable increments but usually stops at a budget or convergence test. We maximize a budget-free utility, the best observed score minus a cost per increment, with a one-step lookahead: advance the candidate with the largest expected improvement (EI) under a fixed surrogate, and stop once no EI exceeds the cost. This rule, EI stopping, never falls below stopping immediately in expected utility, yet it can stop too early. We construct a certificate, a lower bound on the value of two-step lookahead, that proves such a stop premature, and repeating this correction never lowers expected utility under the surrogate. Under the surrogate, EI stops are premature on average at low costs and lose little at high costs. On three hyperparameter optimization benchmarks, a pre-registered test finds EI stopping noninferior to the correction in most high-cost settings, while the correction ga
    
[^313]: 无时钟学习：平局不变性与事件顺序的状态代价

    Learning Without Clocks: Tie Invariance and the State Cost of Event Order

    [https://arxiv.org/abs/2610.37823](https://arxiv.org/abs/2610.37823)

    该论文证明了在连续时间戳下任何固定宽度线性漂移加性层都无法在有限查询下同时满足并列不变性与事件顺序检测，并提出无时钟事件（CFE）单元，以每位点最少三个实数状态坐标达到理论最优。

    

    事件相机、耳蜗和临床监护仪常常给多个到达事件分配同一个时间戳。模型应当忽略并列事件的串行化排列，同时又能检测到正时间滞后下的到达顺序。我们研究调和平局不变性与事件顺序之间所需的状态代价。一阶加性更新在并列时是可交换的，然而在连续时间戳以及有限个固定的非自适应查询下，任何单一的固定宽度线性漂移加性层，随着事件数量增长，在单边因果对求和上都会产生无界的最坏情况误差。在连续因果处理器中，对于这种以指数近因加权、且对并列事件对赋零权重的求和而言，每个位点恰好需要且仅需三个实数状态坐标。我们的无时钟事件（CFE）单元达到了这一最小值。在标准的最小性假设下，这样一组成对输出的组合所需的坐标数等于其迹的数量加上正反两种时间顺序之差的秩。在重……（原文在此截断）

    arXiv:2610.37823v2 Announce Type: replace  Abstract: Event cameras, cochleas, and clinical monitors often assign one timestamp to several arrivals. A model should ignore tie serialization yet detect arrival order at positive lag. We study the state cost of reconciling tie invariance with event order. First-order additive updates commute at ties, yet under continuous timestamps and finitely many fixed nonadaptive queries, any single fixed-width linear-drift additive layer incurs unbounded worst-case error on a one-sided causal pair sum as event count grows. Among continuous causal processors, three real state coordinates per site are necessary and sufficient for this exponentially recency-weighted sum, which gives tied pairs zero weight. Our clock-free event (CFE) unit attains this minimum. Under standard minimality assumptions, a bank of such pair outputs needs as many coordinates as its traces plus the rank of the difference between opposite chronological orders. Commuting jumps on re
    
[^314]: 注意力作为格点规范理论：关系仅通过威尔逊圈相互作用

    Attention as Lattice Gauge Theory: Relations Interact Only Through Wilson Loops

    [https://arxiv.org/abs/2610.37656](https://arxiv.org/abs/2610.37656)

    论文证明，在允许每个实体独立旋转自身坐标系的规范对称性下，基于威尔逊圈（闭合环路和乐）的边注意力机制不是众多候选设计之一，而是对称性唯一允许的形式——关系之间只能通过共享的闭合环路发生相互作用。

    

    关系通过它们所共享的实体进行复合——Alice是Bob的母亲，Bob是Carol的父亲，因此Alice是Carol的祖母——而且顺序至关重要，因为“父亲的母亲”并不等同于“母亲的父亲”；验证一个复合关系意味着闭合这个环。我们证明，如果每个实体的坐标系可以独立旋转（逐实体的参考系自由度），则可以得出三个结论。在纯规范扇区中，不共享任何环路的关系完全无法相互作用。三角形唯一规范不变的评分是其和乐（holonomy）H = T_ij T_jk T_ki 的类函数——即一个威尔逊圈。而边唯一的等变更新形式为 U = Ψ(H) T_ij，其中 Ψ 是共轭等变的。因此，基于威尔逊圈的边注意力并非众多设计中的一种，而是对称性所允许的唯一形式。三个研究群体分别掌握了这一形式的局部：知识图谱的交换算子嵌入构成了其阿贝尔（可交换）扇区；AlphaFo……（原文摘要在此处截断）

    arXiv:2610.37656v1 Announce Type: cross  Abstract: Relations compose through the entity they share - Alice is Bob's mother and Bob is Carol's father, so Alice is Carol's grandmother - and the order matters, since a father's mother is not a mother's father; verifying a composed relation means closing the loop. We show that if each entity's coordinate frame may be rotated independently (per-entity frame freedom), three things follow. In the pure-gauge sector, relations that share no cycle cannot interact at all. The only gauge-invariant score of a triangle is a class function of its holonomy $H = T_{ij} T_{jk} T_{ki}$ - a Wilson loop. And the only equivariant update of an edge is $U = \Psi(H)\, T_{ij}$ with $\Psi$ conjugation-equivariant. Edge attention by Wilson loops is therefore not one design among many but the unique form the symmetry permits. Three communities hold pieces of this form: the commuting-operator embeddings of knowledge graphs are its abelian (commuting) sector; AlphaFo
    
[^315]: AI中的涌现论断应当以信息分解为理论基础

    Claims of emergence in AI should be grounded in information decomposition

    [https://arxiv.org/abs/2610.28479](https://arxiv.org/abs/2610.28479)

    本文主张以信息分解作为统一的形式化框架，将AI系统中关于涌现与协同的非正式论断转化为精确、可比较且可证伪的评估。

    

    当语言模型发展出无法追溯到其单个组件的能力时，当多智能体AI系统的表现超过其中每个单独的智能体时，或者当人机组合在两者单独都无法成功的情况下取得成功时，AI研究者会将其描述为“协同”或“涌现”的案例。然而，这些通常是非正式的评估，缺乏理论框架的支持，使得这些论断既无法相互比较，甚至也无法进行有意义的争辩。本文论证，信息分解可以作为一个统一的形式化框架，用于将AI系统中关于协同性的评估操作化。信息分解提供了一种区分性质不同的信息类型的方法，包括可从单个组件获得的独特信息、跨多个组件共享的冗余信息，以及只有将各部分结合在一起才能获得的协同信息。这使得涌现论断具有了精确的、可证伪的形式。

    arXiv:2610.28479v1 Announce Type: new  Abstract: When a language model develops capabilities not traceable to its individual components, when a multi-agent AI system outperforms each agent on its own, or when a human-AI pair succeeds where either fails in isolation, AI researchers describe it as a case of ``synergy'' or ``emergence''. However, these are usually informal assessments not supported by a theoretical framework, making these claims impossible to compare or even meaningfully dispute. Here we argue that \emph{information decomposition can serve as a unifying formal framework to operationalize assessments about synergy in AI systems}. Information decomposition provides a way to distinguish qualitatively different \emph{types} of information, including unique information available from individual components, redundant information shared across multiple components, and synergistic information accessible only from parts taken together. This gives claims of emergence a precise, fal
    
[^316]: MLFont：面向低延迟网络排版的机器学习驱动字体子集化与紧凑Unicode范围切片

    MLFont: Machine Learning-Driven Font Subsetting and Range-Compact Unicode-Range Slicing for Low-Latency Web Typography

    [https://arxiv.org/abs/2610.24937](https://arxiv.org/abs/2610.24937)

    MLFont提出一种机器学习驱动的三阶段字体切片框架（Zipf高频层、主题共现层与模因遗传算法优化），显著降低CJK等大型字体在网页加载中的延迟、冗余字形下载与CSS碎片化。

    

    CSS3的@font-face规则配合unicode-range描述符可将网页字体分割为可下载的切片。拉丁字体在WOFF2格式下仅需约20 KB，而泛欧语系（LGC）和东亚（CJK）字体包含2,297至30,759个码点（WOFF2格式下为158 KB至5.9 MB），启发式分割方法会导致未使用字形的下载、较高的HTTP往返时延（RTT）、CSS冗余膨胀或字形缺失回退等问题。我们提出MLFont，一个机器学习与优化框架，通过三个阶段从语料库中学习字体切片策略：(1) 基于Zipf分布的高频层，隔离出最高频的码点；(2) 潜在共现主题层，使用在线变分贝叶斯LDA（Online LDA）或深度神经网络主题模型（DNNTM），配合香农熵差损失与Sinkhorn-Knopp归一化；以及(3) 基于Potts-Viterbi动态规划与岛屿桥接的模因型紧凑范围遗传算法（GA），以最小化主题差异与CSS碎片化。……

    arXiv:2610.24937v2 Announce Type: replace  Abstract: CSS3 @font-face rules with unicode-range descriptors partition web fonts into downloadable slices. While Latin fonts need ~20 KB in WOFF2, Pan-European (LGC) and East Asian (CJK) fonts contain 2,297-30,759 codepoints (158 KB-5.9 MB in WOFF2), where heuristic partitioning causes unused-glyph downloads, high HTTP RTT, CSS bloat, or missing-glyph fallbacks. We present MLFont, a machine learning and optimization framework that learns font slicing strategies from corpora via three stages: (1) a Zipfian High-Frequency Tier (most) isolating top-frequency codepoints; (2) a Latent Co-Occurrence Topic Tier using Online Variational Bayes LDA (Online LDA) or a Deep Neural Network Topic Model (DNNTM) with Shannon Entropy Difference Loss and Sinkhorn-Knopp normalization; and (3) a Memetic Range-Compact Genetic Algorithm (GA) with Potts-Viterbi dynamic programming and island bridging that minimizes topic discrepancy and CSS fragmentation. Across fi
    
[^317]: On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction

    On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction

    [https://arxiv.org/abs/2610.22543](https://arxiv.org/abs/2610.22543)

    The paper proposes SPOT, which achieves lossless accelerated decoding for diffusion language models by learning to predict the commit order of positions: a 0.62M-parameter small model reads the target model's output distributions to propose a candidate token tree, and the target model verifies all candidates in a single pass.

    

    Diffusion language models (DLMs) promise parallel text generation, but in practice face an unresolved speed-quality trade-off. Exact decoding fills in only one masked position per model pass, while faster multi-token decoding schemes are lossy. Speculative decoding is the standard lossless acceleration method for autoregressive models. However, it cannot directly transfer to DLMs, because DLMs must simultaneously decide what to generate and where to generate it. We show that this order is the missing piece: the model's own predictions from the previous pass already give the correct tokens at 92-100% of positions, but do not indicate which position comes next. Based on this observation, we introduce Speculating Positions Order Trajectory (SPOT), which learns to predict this order. A 0.62M-parameter small model reads only the target model's output distributions and proposes a tree of candidate continuation sequences, and the target model verifies all candidates in a single pass by checking whether each equals its own next prediction.

    arXiv:2610.22543v1 Announce Type: new  Abstract: Diffusion language models (DLMs) promise parallel text generation, but in practice face an unresolved speed-quality trade-off. Exact decoding fills in only one masked position per model pass, while faster multi-token decoding schemes are lossy. Speculative decoding is the standard lossless acceleration for autoregressive models. However, it does not transfer directly to DLMs, which must choose both what to generate and where. We show that this order is the missing piece: the model's own predictions from the previous pass already give the right token at 92-100% of positions, but not which position comes next. Based on this observation, we introduce Speculating Positions Order Trajectory (SPOT), which learns to predict this order. A 0.62M-parameter model reads only the target's output distributions and proposes a tree of candidate continuations, and the target verifies all of them in a single pass by checking whether each equals its own ne
    
[^318]: 重新思考现代混合专家模型中的路由探索

    Rethinking Routing Exploration in Modern Mixture-of-Experts

    [https://arxiv.org/abs/2610.22353](https://arxiv.org/abs/2610.22353)

    本文揭示了现代MoE架构中共享专家削弱路由探索性与细粒度专家分割需要更大探索空间之间的冲突，并提出MirrorMoE通过token自适应抑制来缩小探索空间以解决该困境。

    

    混合专家模型已成为扩展模型参数规模的重要方法。现代MoE架构日益结合两种设计选择：细粒度专家分割与共享专家。前者通过在固定激活比例下支持更多专家组合来提升模型表达能力，后者则引入了对每个token都保持激活的专家。我们识别出这两种设计之间存在一种探索困境：共享专家通过降低token表示的多样性而削弱了路由的探索性，这与细粒度专家分割因组合式扩大的路由空间而产生的更大探索需求相冲突。因此，细粒度分割所提供的额外表达能力在实践中可能无法充分发挥。我们提出MirrorMoE，通过token自适应抑制不必要探索的方式来缩小探索空间，从而调和这一探索困境。

    arXiv:2610.22353v1 Announce Type: cross  Abstract: Mixture-of-experts (MoE) models have become an important approach for scaling model parameters. Modern MoE architectures increasingly combine two design choices: fine-grained expert segmentation and shared experts. The former increases expressiveness by enabling more expert combinations at a fixed activation ratio, and the latter introduces experts that are active for every token. We identify an exploration dilemma between these designs: shared experts can make routing less exploratory by reducing the variability of token representations. This conflicts with the greater need for exploration induced by fine-grained expert segmentation due to the combinatorially enlarged routing space. Consequently, the additional expressiveness offered by fine-grained segmentation may not be fully realized in practice. MirrorMoE is proposed to reconcile this exploration dilemma by shrinking the exploration space through token-adaptive suppression of unn
    
[^319]: 用于变分序贯蒙特卡洛的可微系统重采样

    Differentiable Systematic Resampling for Variational Sequential Monte Carlo

    [https://arxiv.org/abs/2610.12094](https://arxiv.org/abs/2610.12094)

    提出可微系统重采样（DSR），一种温度控制的系统重采样松弛方法，在保持其结构特性并具有可证明的指数收敛偏差的同时，实现了完全梯度流动，且计算开销远低于基于最优传输的方法。

    

    粒子滤波器是非线性状态估计的标准工具，但其重采样步骤是离散的，阻碍了变分序贯蒙特卡洛中基于梯度的学习。我们提出了可微系统重采样（DSR），这是一种对系统重采样的温度控制松弛方法，它在保持系统重采样基于CDF排序的带状结构的同时，实现了完全的梯度流动。当温度趋于零时，DSR收敛到精确的系统重采样，并且我们证明了由此引入的偏差具有逐点指数收敛速率。与基于最优传输的可微重采样方法相比，DSR避免了迭代求解器的使用，计算开销显著更低。在随机动力系统和真实世界手写数据上的实验表明，DSR在滤波和动力学学习方面取得了相当或更优的性能。

    arXiv:2610.12094v1 Announce Type: cross  Abstract: Particle filters are a standard tool for nonlinear state estimation, but their resampling step is discrete, preventing gradient-based learning in variational sequential Monte Carlo. We introduce Differentiable Systematic Resampling (DSR), a temperature-controlled relaxation of systematic resampling, that preserves the CDF-ordered, banded structure of systematic resampling while enabling full gradient flow. DSR converges to exact systematic resampling as the temperature vanishes, and we prove a pointwise exponential convergence rate for the induced bias. Compared to optimal-transport-based differentiable resampling, DSR avoids iterative solvers and has substantially lower computational overhead. Experiments on stochastic dynamical systems and real-world handwriting data show that DSR achieves comparable or superior filtering and dynamics learning performance.
    
[^320]: 我看得够了吗？冻结的视频-语言模型中编码了证据就绪度信号

    Have I Seen Enough? Frozen Video-Language Models Encode Evidence Readiness

    [https://arxiv.org/abs/2610.08560](https://arxiv.org/abs/2610.08560)

    该论文发现冻结的视频-语言模型内部已线性编码了一种由问题条件化、可跨基准泛化且与答案对错无关的“证据就绪度”信号，因此无需额外训练触发器即可判断流式视频问答中证据是否已充分到来。

    

    流式视频-语言模型不仅需要决定回答什么，还必须判断当前问题所需的证据是否已经到来。现有系统将该决策作为一个单独的触发器来学习；我们则探究一个未经修改的模型是否已经在计算这一决策。我们证明，冻结的视频大语言模型内部携带一种线性可读的证据就绪信号，该信号的标注来自带时间戳的证据而非模型输出。在一个共享的逐字节相同的评估中，该信号在全部七个模型中均可被解码（在最严格的“未就绪”采样下AUROC为0.733–0.905，而拟合的时钟模型接近随机水平），并且在完全未接触某基准家族视频数据的情况下训练的探针仍能读取该家族的数据。该信号是问题条件化的：在逐字节相同的视频窗口上，仅改变问题就能使66.1%的问题配对上的读出结果发生反转，而所有问题盲的控制组按构造均处于随机水平。模型即使给出错误答案，仍然编码了就绪状态：在错误答案中AUROC仍为0.722。

    arXiv:2610.08560v1 Announce Type: cross  Abstract: Streaming video-language models must decide not only what to answer, but whether the evidence needed for the current question has arrived. Existing systems learn that decision as a separate trigger; we ask whether an unmodified model already computes it. We show that frozen VideoLLMs carry a linearly readable evidence-readiness signal, labelled from timestamped evidence rather than from model output. It decodes in all seven models of a shared byte-identical evaluation (AUROC 0.733-0.905 under the strictest not-ready sampling, where a fitted clock is near chance), and a probe fitted without any of a benchmark family's footage still reads that family. It is question-conditioned: on byte-identical windows, changing only the question reverses the readout on 66.1% of pairs, while every question-blind control is at chance by construction. The model can answer incorrectly and still encode readiness: AUROC remains 0.722 among wrong answers. Re
    
[^321]: Bregman 散度如何塑造 Shampoo

    How Bregman Divergences Shape Shampoo

    [https://arxiv.org/abs/2610.08534](https://arxiv.org/abs/2610.08534)

    本文提出统一的 Bregman 散度框架，揭示了 Shampoo 优化器中散度选择（如 Frobenius 与 KL 散度）如何影响 Kronecker 预条件近似，并发现某些散度能更好地补偿有限样本对经验二阶矩的低估，从而解释了不同 Shampoo 变体行为差异的根源。

    

    理解 Shampoo 背后的原理近来指导了更有效的神经网络优化器的开发。这些方法通过针对梯度二阶矩优化 Frobenius 散度或 Kullback-Leibler（KL）散度来学习预条件子。在这项工作中，我们研究了散度的选择如何塑造预条件化，这一问题仍不清楚并阻碍了进一步的改进。为此，我们开发了一个统一的 Bregman 散度框架，将所有流行的散度联系起来，使我们能够对它们进行联合研究。通过对梯度二阶矩的经验谱分析，我们检验了散度的选择如何影响 Kronecker 近似，以及如何与预条件化中的有限样本误差相互作用。我们发现某些散度能够更好地补偿经验二阶矩的有限样本低估，这有助于解释其相应 Shampoo 变体行为差异的原因。我们进一步验证了这一解释……

    arXiv:2610.08534v1 Announce Type: new  Abstract: Understanding the principles behind Shampoo has recently guided the development of more effective neural network optimizers. These methods learn a preconditioner by optimizing the Frobenius or Kullback-Leibler (KL) divergence against the gradient second moment. In this work, we investigate how the choice of divergence shapes preconditioning, which remains unclear and blocks further improvements. To do so, we develop a unified Bregman divergence framework that connects all popular divergences, allowing us to study them jointly. Through empirical spectral analysis of gradient second moments, we examine how divergence choice shapes Kronecker approximation and interacts with finite-sample error in preconditioning. We find that some divergences can better compensate for finite-sample underestimation of the empirical second moment, helping explain the differing behavior of their corresponding Shampoo variants. We further validate this explanat
    
[^322]: 一种面向X射线衍射的自学习科学智能体

    A self-learning scientific agent for X-ray diffraction

    [https://arxiv.org/abs/2610.07862](https://arxiv.org/abs/2610.07862)

    本文提出“干将”——一个面向粉末X射线衍射的自学习科学智能体，它通过诊断失败并自主修订和验证技能指令与代码，将分析经验转化为可复用的可执行技能，且无需重新训练语言模型，在多个精修平台上超越了专家设计的技能。

    

    科学智能体面临的一个核心挑战，是将分析经验转化为以物理证据为基础的可复用专业知识。本文介绍了“干将”，这是一个面向粉末X射线衍射的自学习智能体，它构建于我们开发的衍射分析生态系统之上：XMatcher、XQueryer、XDecomposer和WPEM。这些引擎共同覆盖了物相鉴定、多相分解以及物理约束的全谱建模。“干将”通过诊断失败、修订技能指令和代码，并在复用前对修订内容进行验证，将分析经验转化为可执行的技能，而无需重新训练语言模型或更改底层物理模型。基于开发数据筛选并在留出集评估前冻结的技能，在FullProf、GSAS-II和PyWPEM上均取得了比原始专家设计技能更高的精修分数。该智能体能够解析强烈重叠的衍射峰，并对五相混合物进行定量分析（摘要在此处截断）。

    arXiv:2610.07862v1 Announce Type: cross  Abstract: A central challenge for scientific agents is to turn analytical experience into reusable expertise grounded in physical evidence. Here we introduce Gan Jiang, a self-learning agent for powder X-ray diffraction built on a diffraction-analysis ecosystem we developed: XMatcher, XQueryer, XDecomposer and WPEM. Together, these engines span phase identification, multiphase decomposition and physics-constrained whole-pattern modelling. Gan Jiang converts analytical experience into executable skills by diagnosing failures, revising skill instructions and code, and validating revisions before reuse, without retraining the language model or changing the underlying physical models. Skills selected using development data and frozen before held-out evaluation achieve higher refinement scores than the original expert-designed skills across FullProf, GSAS-II and PyWPEM. The agent resolves strongly overlapping reflections, quantifies a five-phase anci
    
[^323]: 物理是最好的老师：面向混沌动力学时不变算子的一致性学习

    Physics is the Best Teacher: Consistency Learning for Time-Invariant Operators of Chaotic Dynamics

    [https://arxiv.org/abs/2610.04108](https://arxiv.org/abs/2610.04108)

    提出通过推导时不变演化算子必须满足的物理一致性方程，将物理知识嵌入一致性学习，实现对混沌系统长期行为的单次跳跃式高效预测，在精度与时间外推能力上优于逐步推进的传统方法。

    

    加速预测混沌系统的长期行为在科学计算中至关重要。然而，现有方法依赖于数值求解器或自回归模型，每次只能推进一小步，这使得长时间跨度的预测代价高昂。我们转而将该问题视为学习系统的时间不变演化算子，该算子能够在单次评估中将状态跳越一个大的时间跨度。为此，我们推导出时不变算子必须满足的一致性方程，包含物理时间下的微分与复合目标。这些方程还将学习到的算子与物理规定的瞬时动力学联系起来，从而实现物理知识在一致性学习中的嵌入。在五个混沌系统上的实验表明，经物理蒸馏的一致性学习使短期轨迹和长期统计都更加准确。学习到的算子具备时间外推能力，且所需步数仅为原来的十分之一。

    arXiv:2610.04108v2 Announce Type: replace  Abstract: Accelerating the prediction of long-term behavior in chaotic systems is crucial in scientific computing. However, existing methods rely on numerical solvers or autoregressive models that advance one small step at a time, which makes long horizons expensive. We instead view this problem as learning the system's time-invariant evolution operator, which jumps the state across a large time span in a single evaluation. To this end, we derive the consistency equations a time-invariant operator must satisfy, with differential and compositional objectives in physical time. These equations also connect the learned operator to the physics-prescribed instant dynamics, enabling physics embedding in consistency learning. Across five chaotic systems, we find that physics-distilled consistency makes both short-term trajectories and long-term statistics more accurate. The learned operator survives temporal extrapolation and requires one-tenth as man
    
[^324]: MuLoRA：面向持续学习的频谱平衡低秩适配

    MuLoRA: Spectrally Balanced Low-Rank Adaptation for Continual Learning

    [https://arxiv.org/abs/2610.02283](https://arxiv.org/abs/2610.02283)

    该论文发现持续学习中LoRA存在“频谱可塑性坍缩”问题——更新能量集中于少数奇异模态导致低秩空间利用不足，并提出MuLoRA通过历史白化与动量近似极正交化联合控制容量分配与利用，实现频谱平衡的持续学习适配。

    

    低秩适配为持续学习提供了一种参数高效的方法，但其名义秩可能掩盖有效适配能力的损失。我们识别出一种“频谱可塑性坍缩”现象：在顺序适应过程中，更新能量会集中在少数奇异模态上，导致大部分可用的低秩空间未被充分利用。这暴露了仅依靠干扰规避的局限性：保护历史表征并不能确保剩余的适配能力对新任务保持响应或得到有效利用。为解决这一问题，我们提出MuLoRA，该方法联合控制容量的分配与利用。首先，历史白化机制识别出相对于累积历史响应具有较强当前任务响应的输入方向，从而构建出在训练期间保持固定的任务自适应基。其次，通过动量的近似极正交化……（摘要在此处被截断）

    arXiv:2610.02283v1 Announce Type: new  Abstract: Low-rank adaptation (LoRA) provides a parameter-efficient approach to continual learning, but its nominal rank can conceal a loss of effective adaptation capacity. We identify \emph{spectral plasticity collapse}: during sequential adaptation, update energy becomes concentrated in a small subset of singular modes, leaving much of the available low-rank space underutilized. This exposes a limitation of interference avoidance alone: protecting historical representations does not ensure that the remaining adaptation capacity is responsive to new tasks or effectively utilized. To address this problem, we propose \texttt{MuLoRA}, which jointly controls capacity allocation and utilization. First, historical whitening identifies input directions with strong current-task response relative to accumulated historical response, yielding a task-adaptive basis that remains fixed during training. Second, approximate polar orthogonalization of momentum u
    
[^325]: MARCO：面向条件分子优化的多轮智能体强化学习

    MARCO: Multi-Round Agentic Reinforcement for Conditional Molecular Optimization

    [https://arxiv.org/abs/2609.36683](https://arxiv.org/abs/2609.36683)

    MARCO提出了一个基于评估器的多轮强化学习框架，通过“提议—反馈—修订”轨迹和聚合回合奖励的组相对策略优化，训练分子编辑器在多目标分子优化中同时兼顾有效性、性质改进与相似性控制。

    

    分子优化本质上是迭代式的：先提出候选分子，再针对多个目标进行评估，然后在保持与源分子关系的同时进行修订。然而，大多数指令遵循模型只输出一个编辑后的分子，将有效性、性质改进和相似性控制强行压缩到单一响应中。我们提出了MARCO，这是一个以评估器为基准的强化学习框架，通过有界的“提议—反馈—修订”轨迹来训练分子编辑器。MARCO将塑形的回合奖励聚合为无折扣的轨迹回报，用于组相对策略优化。我们评估了这种训练带来的两个结果：Same-1在单次响应预算下测试训练后的策略，而Same-5则测试当最多允许五次响应时，同一策略能否利用验证器的反馈。在三目标的MuMOInstruct基准、三个Qwen骨干模型以及已见/未见指令划分上，基于SFT初始化的…

    arXiv:2609.36683v1 Announce Type: cross  Abstract: Molecular optimization is inherently iterative: a candidate is proposed, evaluated against several objectives, and revised while preserving a relationship to the source molecule. Most instruction-following models instead emit one edited molecule, forcing validity, property improvement, and similarity control into a single response. We introduce MARCO, an evaluator-grounded reinforcement-learning framework that trains molecular editors on bounded proposal--feedback--revision trajectories. MARCO aggregates shaped turn rewards into an undiscounted trajectory return for group-relative policy optimization. We evaluate two consequences of this training: Same-1 tests the trained policy under a one-response budget, while Same-5 tests whether the same policy can use verifier feedback when up to five responses are available. Across the three-objective MuMOInstruct benchmark, three Qwen backbones, and seen/unseen instruction splits, SFT-initializ
    
[^326]: 循环Transformer的量化：反馈暴露与校准盲区

    Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness

    [https://arxiv.org/abs/2609.30820](https://arxiv.org/abs/2609.30820)

    该论文揭示了循环Transformer低比特训练后量化的两种失效模式——“反馈暴露”（无恒等路径的量化层误差在递归中被反复放大回馈，且该现象同样存在于Mamba等非Transformer架构）和“校准盲区”（单步GPTQ仅依赖第0步激活校准，忽视后续递归步的输入方向）。

    

    循环Transformer在递归步骤间复用权重，这使得低比特量化对其格外有吸引力。我们识别出标准训练后量化的两种不同失效模式。在Huginn-3.5B模型上，逐通道INT4量化主要在非残差循环入口适配器处失效，而量化残差核心部分造成的损害要小得多。我们将这一现象称为反馈暴露：量化层在缺乏恒等路径的情况下扰动递归状态，由此产生的误差会在后续步骤中被反馈回来。在线性滤波器和Mamba状态空间模型上的受控实验表明，反馈暴露也存在于Transformer架构之外。分组INT4则揭示了另一种独立的失效模式——校准盲区：我们的单步GPTQ基线仅从第0步激活构建Hessian矩阵，导致递归后续步骤中使用的输入方向几乎未被纳入加权。在来自七种循环架构的九个检查点上，单步GPTQ在p

    arXiv:2609.30820v1 Announce Type: cross  Abstract: Looped transformers reuse weights across recurrence steps, making low-bit quantization especially attractive. We identify two distinct failure modes of standard post-training quantization. On Huginn-3.5B, per-channel INT4 fails primarily at the non-residual loop-entry adapter, while quantizing the residual core is much less damaging. We call this feedback exposure: a quantized layer perturbs the recurrent state without an identity path, and the resulting error is fed back at later steps. Controlled experiments on linear filters and Mamba state-space models show that feedback exposure also occurs outside transformers. Grouped INT4 reveals a separate failure, calibration blindness: our one-step GPTQ baseline builds its Hessian from step-0 activations, leaving input directions used later in the recurrence nearly unweighted. Across nine checkpoints from seven looped architectures, one-step GPTQ is worse than round-to-nearest (RTN) on the p
    
[^327]: 蒸馏你所信任的：可靠性感知的多教师在线策略蒸馏

    Distill What You Trust: Reliability-Aware Multi-Teacher On-Policy Distillation

    [https://arxiv.org/abs/2609.23697](https://arxiv.org/abs/2609.23697)

    提出TrustMOPD方法，以专家模型RL训练前后相对于共享参考模型的位移作为token级可靠性代理，实现无标签的多教师加权蒸馏监督分配，将学生模型性能恢复率从54.4%大幅提升至91.5%。

    

    多教师在线策略蒸馏允许学生在自身生成的轨迹上从互补的专家模型中学习。然而，基于领域路由的方法在每个样本中仅选择一个教师，并在整个响应生成过程中保持固定。这种设计既依赖于混合训练语料库中通常缺失的标签，也无法在轨迹内部所需专业知识发生变化时调整教师选择。我们提出了TrustMOPD，它用无标签的、token级别的监督分配取代样本级教师选择。在每个学生生成的前缀处，TrustMOPD将每个专家模型经强化学习（RL）后相对于共享的RL前参考模型的位移作为局部可靠性的代理指标，跨教师对这些分数进行校准，并构建加权的蒸馏目标。在数学、代码和指令遵循任务上，TrustMOPD优于最强的无标签基线，将恢复率从54.4%提升至91.5%。

    arXiv:2609.23697v1 Announce Type: new  Abstract: Multi-teacher on-policy distillation allows a student to learn from complementary specialists on its own trajectories. Domain-routed approaches, however, select one teacher per example and keep it fixed throughout the response. This design both depends on labels that mixed training corpora often lack and cannot adapt teacher selection when the expertise required changes within a trajectory. We propose \textbf{TrustMOPD}, which replaces example-level teacher selection with label-free, token-level supervision allocation. At each student-generated prefix, TrustMOPD uses each specialist's RL-induced displacement from a shared pre-RL reference as a proxy for local reliability, calibrates these scores across teachers, and constructs a weighted distillation target. Across mathematics, code, and instruction following, TrustMOPD outperforms the strongest label-free baseline, increasing the recovery ratio from $54.4\%$ to $91.5\%$ on \textsc{Singl
    
[^328]: 基于机器学习的临界热流密度模型在CTF子通道代码中用于方形棒束预测的评估

    Assessment of Machine Learning-Based Critical Heat Flux Models in the CTF Subchannel Code for Square Rod Bundle Prediction

    [https://arxiv.org/abs/2609.21995](https://arxiv.org/abs/2609.21995)

    本研究利用EPRI棒束数据库评估了部署在CTF子通道代码中的机器学习临界热流密度模型，发现基于圆管数据训练的ML模型能够良好迁移到方形棒束几何结构中并优于传统方法。

    

    临界热流密度（CHF）是核热工水力学中一个关键的安全相关量，由于其与燃料性能和反应堆安全的直接关系，其预测仍然是一个重要挑战。最近的研究表明，相对于传统的经验关联式和查找表（LUT），机器学习（ML）方法可以显著提高CHF预测精度。然而，大多数基于机器学习的CHF模型都是使用圆管数据库开发和评估的，其在反应堆相关棒束几何结构中的适用性在很大程度上尚未被探索。本研究使用电力研究院（EPRI）棒束CHF数据库，评估了部署在CTF子通道代码中的基于机器学习的CHF模型。研究考虑了局部和半局部公式下的纯机器学习模型和混合残差修正模型。基于圆管训练的机器学习CHF模型通常能够良好地迁移到棒束应用中，并优于传统方法。

    arXiv:2609.21995v1 Announce Type: new  Abstract: The prediction of critical heat flux (CHF), a key safety-related quantity in nuclear thermal hydraulics, remains an important challenge due to its direct relationship with fuel performance and reactor safety. Recent studies have demonstrated that relative to traditional empirical correlations and lookup tables (LUTs), machine learning (ML) methods can substantially improve CHF prediction accuracy. Most ML-based CHF models, however, have been developed and evaluated using tube databases, leaving their applicability to reactor-relevant rod bundle geometries largely unexplored.   This study evaluates ML-based CHF models deployed within the CTF subchannel code using the Electric Power Research Institute (EPRI) rod bundle CHF database. Both pure and hybrid residual correction models are considered in local and semilocal formulations. The tube-trained ML CHF models generally transferred favorably to rod bundle applications and outperformed tra
    
[^329]: GrowMTP：强化学习能否培育出自己的草稿头？

    GrowMTP: Can RL Grow Its Own Draft Head?

    [https://arxiv.org/abs/2609.16648](https://arxiv.org/abs/2609.16648)

    提出GrowMTP，利用RL训练自身的采样分布与验证监督信号，在RL循环内从零在线训练推测解码草稿头，免去额外的预训练或预热成本，且草稿头更新与策略主干完全解耦。

    

    强化学习（RL）后训练驱动着大语言模型的前沿能力，但其运行时间主要被自回归的采样生成所占据。推测解码是缓解这一瓶颈的成熟方案，但现有的草稿头必须在RL之前进行预训练或预热，这在被加速的RL运行之外引入了可观的训练成本。我们观察到，RL训练本身恰好提供了在线草稿头训练所需的两个条件：其采样分布远窄于预训练分布，且其验证步骤会持续产生与该分布对齐的监督信号。基于这些观察，我们提出了GrowMTP，它利用这些监督信号完全在RL循环内部从零开始训练草稿头，且所有草稿头的更新都与策略主干网络相分离（不会反向传播干扰主干）。在Qwen3-4B（无草稿头）、MiMo-7B-SFT（弱草稿头）和Qwen3.5-4B-Base（强草稿头）上，GrowMTP取得了……（原文摘要在此处截断）

    arXiv:2609.16648v1 Announce Type: cross  Abstract: Reinforcement learning (RL) post-training drives the frontier capabilities of large language models, with its wall-clock dominated by autoregressive rollout generation. Speculative decoding is an established remedy for this bottleneck, but existing draft heads must be pretrained or warmed up before RL, introducing substantial training cost outside the RL run to be accelerated. We observe that RL training itself provides both conditions required for online draft-head training: its rollout distribution is far narrower than that of pretraining, and its verification step continuously produces supervision signals aligned with this distribution. Building on these observations, we propose GrowMTP, which uses this supervision to train a draft head from scratch entirely within the RL loop, with all head updates detached from the policy backbone. On Qwen3-4B (no draft head), MiMo-7B-SFT (weak head), and Qwen3.5-4B-Base (strong head), GrowMTP ach
    
[^330]: 面向压缩兼容的稀疏长上下文大语言模型推理的自索引注意力

    Self-Indexing Attention for Compression-Compatible Sparse Long-Context LLM Inference

    [https://arxiv.org/abs/2609.13205](https://arxiv.org/abs/2609.13205)

    提出了一种免训练的自索引注意力框架，利用共享的1比特符号索引在预填充和解码阶段统一实现高效token检索，同时兼容外部KV缓存压缩，在5%注意力密度下达到接近密集注意力的准确率，并获得高达6.1倍预填充和10.3倍解码的算子加速。

    

    稀疏长上下文推理需要在预填充（prefill）和解码（decode）两个阶段都进行高效的token检索。现有方法通常对这两个阶段采用不同的检索策略，导致单一检索表示无法在整个推理过程中被复用。我们提出了自索引注意力，这是一个基于共享变换域符号-幅值表示的免训练框架。键值符号提供了一个可复用的token级索引，用于分组的预填充选择和解码检索，同时该表示与外部KV缓存压缩保持兼容，无需单独的索引器元数据。这种1比特索引通过现代加速器广泛支持的按位运算实现高效检索。在5%注意力密度下，自索引注意力在LongBench和RULER基准上仍接近密集注意力的表现，并实现了高达6.1倍的预填充和10.3倍的解码注意力算子加速。与TurboQuant和DeepSeekV4-Flash结合的实验进一步验证了该方法的有效性。

    arXiv:2609.13205v1 Announce Type: cross  Abstract: Sparse long-context inference requires efficient token retrieval in both prefill and decode. Existing methods often use different retrieval strategies for the two stages, preventing one retrieval representation from being reused throughout inference. We propose Self-Indexing Attention, a training-free framework built on a shared transform-domain sign-magnitude representation. The key signs provide a reusable token-level index for grouped prefill selection and decode retrieval, while the same representation remains compatible with external KV-cache compression without separate indexer metadata. This 1-bit index enables efficient retrieval through bitwise operations widely supported by modern accelerators. At 5% attention density, Self-Indexing Attention remains close to dense attention on LongBench and RULER and achieves up to 6.1x prefill and 10.3x decode attention-operator speedups. Experiments with TurboQuant and DeepSeekV4-Flash fur
    
[^331]: 异构语言模型间的双缓存潜在空间通信

    Dual-Cache Latent Space Communication between Heterogeneous Language Models

    [https://arxiv.org/abs/2608.20617](https://arxiv.org/abs/2608.20617)

    我们提出了XKV，一种新颖的潜在空间通信方法，通过双缓存机制和跨层记忆检索，消除了异构语言模型间通信的上下文共享、层匹配和单层摘要等限制，实现了更高效的智能体间信息传递。

    

    arXiv:2608.20617v1 公告类型：新 摘要：多智能体大语言模型系统将工作分配给不同模型，因此回答问题时往往需要另一个智能体上下文中的知识：一个共享者编码了接收者完成任务所需的信息。它们通常通过交换文本来通信，这使自回归解码处于关键路径上，并将交换简化为在看不到接收者状态的情况下编写的离散消息。最近的潜在协议将共享者的键值（KV）缓存转换为接收者的：C2C支持异构模型，但要求两者读取相同的输入，而LCF-X通过无位置共享缓存池消除了这一共享上下文要求。仍存在三个限制：LCF-X仅压缩共享者，向每个接收者位置提供相同的层局部摘要，没有可检索的联合跨层记忆，并假设层数和KV几何结构匹配。我们引入了XKV，它消除了所有这三个限制：学习查询在...

    arXiv:2608.20617v1 Announce Type: new  Abstract: Multi-agent LLM systems split work across models, so answering often requires knowledge that sits in another agent's context: a Sharer has encoded information that a Receiver needs to complete its task. They usually communicate by exchanging text, which puts autoregressive decoding on the critical path and reduces the exchange to a discrete message written without sight of the receiver's state. Recent latent protocols instead translate the sharer's key-value (KV) cache into the receiver's: C2C supports heterogeneous models but requires both to read the same input, while LCF-X removes this shared-context requirement through position-free sharer-cache pooling. Three restrictions remain: LCF-X compresses the sharer alone, supplies the same layer-local summary to every receiver position with no joint cross-layer memory to retrieve from, and assumes matched layer count and KV geometry. We introduce XKV, which lifts all three: learned-query at
    
[^332]: 已认证但私密：神经网络保证的可扩展零知识证明

    Certified but Private: Scalable Zero-Knowledge Proofs for Neural Network Guarantees

    [https://arxiv.org/abs/2608.17070](https://arxiv.org/abs/2608.17070)

    PANDA系统通过新颖的线性松弛算法，利用零知识证明在5分钟内为290万参数的神经网络生成鲁棒性证明，同时保护模型参数隐私。

    

    arXiv:2608.17070v1 公告类型：新 摘要：随着机器学习模型的日益部署，在安全关键和合规环境中，对这些模型的鲁棒性和公平性的形式保证变得越来越重要。然而，模型参数通常是商业机密，不能向审计员或最终用户披露。为此，我们提出了PANDA，一个可扩展的系统，使用零知识证明（ZKPs）来证明模型的鲁棒性和公平性属性，而不泄露其私有参数。PANDA构建在CROWN之上，CROWN是一种高效的鲁棒性认证框架，被许多最先进的神经网络形式验证工具使用。PANDA的核心贡献是一种新颖的算法，用于证明非线性激活层的线性松弛界限，生成简单、轻量级的证明。值得注意的是，我们的系统能在5分钟内为超过290万参数的神经网络生成局部鲁棒性证明。

    arXiv:2608.17070v1 Announce Type: new  Abstract: With the growing deployment of machine learning models, formal guarantees of the robustness and fairness of these models have become increasingly important in safety-critical and legal-compliance settings. However, model parameters are often commercial secrets that cannot be disclosed to auditors or end users. To this end, we present PANDA, a scalable system that uses zero-knowledge proofs (ZKPs) to prove the robustness and fairness properties of a model without revealing its private parameters. PANDA is built on top of CROWN, an efficient robustness certification framework that is used in many state-of-the-art formal verification tools for neural networks. The core contribution of PANDA is a novel algorithm for proving linear relaxation bounds for non-linear activation layers, yielding simple, lightweight proofs. Remarkably, our system can generate proofs of local robustness for neural networks with more than 2.9M parameters in 5 minute
    
[^333]: 使监督与学生的学习能力相匹配：在线策略自蒸馏的统一框架

    Matching Supervision to the Student's Learning Capacity: A Unified Framework for On-Policy Self-Distillation

    [https://arxiv.org/abs/2608.08176](https://arxiv.org/abs/2608.08176)

    提出一个统一的在线策略自蒸馏框架，在学生的学习能力范围内协同决定监督哪些token以及特权信息的引导强度，从而解决现有方法分离调整这两个因素导致思考模式推理模型性能不佳的问题。

    

    在线策略自蒸馏（OPSD）通过将在策略采样结果拉向一个“特权教师”——即以参考答案等特权信息（PI）为条件的同一模型——来提升大语言模型（LLM）的推理能力。近期的扩展方法沿着两个相互独立的轴对原始OPSD进行改进：选择监督哪些token，以及控制PI对该教师模型的引导强度。然而，在思考模式推理模型上，原始OPSD以及仅过滤token或削弱引导强度的扩展方法仍然表现不如基础模型，原因在于PI在某些token上拓宽了原本狭窄的分布，同时在另一些token上将探索性推理坍缩为“事后诸葛亮”式的捷径。此外，现有方法对token选择和PI引导进行分离调整或启发式调整，而非在学生的学习能力范围内协调这两项决策。为了解决这两大局限，我们提出了统一的在线策略自蒸馏框架……

    arXiv:2608.08176v2 Announce Type: replace  Abstract: On-policy self-distillation (OPSD) improves the reasoning capabilities of large language models (LLMs) by pulling on-policy rollouts toward a privileged teacher, the same model conditioned on privileged information (PI) such as reference solutions. Recent extensions refine vanilla OPSD along two separate axes: selecting which tokens to supervise and controlling how strongly PI guides this teacher. However, on thinking-mode reasoning models, vanilla OPSD and extensions that only filter tokens or attenuate this guidance still underperform the base model, because PI broadens narrow distributions on some tokens while collapsing exploratory reasoning into hindsight shortcuts on others. Moreover, existing methods tune token selection and PI guidance separately or heuristically, rather than coordinating both decisions within the student's learning capacity. To address both limitations, we propose \textbf{U}nified on-policy \textbf{S}elf-\te
    
[^334]: Progressive²：一种面向大幅模型压缩的师生渐进协同进化知识蒸馏方法

    Progressive$^2$: A Teacher-Student Progressive Co-Evolving Knowledge Distillation Method for Substantial Model Compression

    [https://arxiv.org/abs/2608.00129](https://arxiv.org/abs/2608.00129)

    提出师生渐进协同进化的知识蒸馏方法 Progressive²，通过逐步增强的教师与逐步缩小的学生协同演化，有效缓解服务器与客户端能力差距导致的蒸馏性能下降，实现大幅模型压缩。

    

    知识蒸馏是一种被广泛使用的技术，用于将知识从大模型（教师）迁移到较小的模型（学生）。由于其灵活性和广泛的适用性，知识蒸馏已被广泛应用于服务器端模型的压缩，以满足客户端用户的服务质量（QoS）要求。尽管已取得显著进展，但当服务器的能力与客户端的需求之间存在较大差距时，蒸馏性能会受到严重损害。为缓解这一问题，我们提出了一种新颖的蒸馏方法，命名为 Progressive²，它通过逐步变强的教师与逐步变小的学生相结合的方式运作。在教师端，我们并非同时涉及所有层，而是遵循从原始到丰富（raw-to-rich）的语义进程逐步选择更多层参与蒸馏，从而建立一个系统的……

    arXiv:2608.00129v2 Announce Type: replace  Abstract: Knowledge distillation (KD) is a widely utilized technique for transferring knowledge from a large model (the teacher) to a smaller model (the student). Owing to its flexibility and broad applicability, KD has been extensively applied in the compression of server-side models to meet the Quality of Service (QoS) requirements of client users. Despite significant advancements, the performance of distillation is substantially compromised when a large disparity exists between the capabilities of the server and the requirements of the client. To alleviate this problem, we propose a novel distillation approach, named Progressive$^2$, which operates through the combination of a progressively stronger teacher and a progressively smaller student. On the side of the teacher, rather than involving all layers simultaneously, we progressively select additional layers for distillation following a raw-to-rich semantic progression, establishing a sys
    
[^335]: MMFGU：多模态联邦图遗忘

    MMFGU: Multimodal Federated Graph Unlearning

    [https://arxiv.org/abs/2607.28708](https://arxiv.org/abs/2607.28708)

    提出多模态联邦图遗忘方法MMFGU，解决细粒度多模态删除请求面临的三大挑战：在不损害保留内容的前提下精准删除请求信息、防止目标通过剩余模态或图邻域被恢复、并阻止其他客户端的相关痕迹在聚合后重新进入全局模型。

    

    多模态联邦图学习使客户端能够在不共享私有本地数据的情况下，基于结构、文本和视觉信号协同训练图模型。然而，异构多模态内容的存在也使得遗忘请求变得更加频繁和细粒度：用户可能删除账户或交互记录，在保留相关实体的同时移除某张特定图像或某段文本，或者撤销已学习的保留模态之间或图属性之间的对应关系。现有的联邦图遗忘方法主要处理实体/关系或客户端的移除，无法直接满足这些多模态请求。这带来了三个挑战：仅移除被请求的信息而不损害保留内容、防止目标信息通过剩余模态或图邻域被恢复、以及阻止其他客户端上的相关痕迹在聚合后重新进入全局模型。为了解决……

    arXiv:2607.28708v2 Announce Type: replace  Abstract: Multimodal federated graph learning enables clients to collaboratively train graph models over structural, textual, and visual signals without sharing private local data. However, the presence of heterogeneous multimodal content also makes unlearning requests more frequent and fine-grained: users may delete accounts or interactions, remove a particular image or text while retaining the associated entity, or revoke the learned correspondence between retained modalities or graph attributes. Existing federated graph unlearning mainly handles entity/relation or client removal and cannot directly satisfy these multimodal requests. They introduce three challenges: removing only the requested information without damaging retained content, preventing the target from being recovered through remaining modalities or graph neighborhoods, and stopping related traces on other clients from re-entering the global model after aggregation. To address 
    
[^336]: 正确性探针追踪的是真实情况，还是大语言模型所认为的真实情况？

    Do Correctness Probes Track What Is True or What LLMs Take to Be True?

    [https://arxiv.org/abs/2607.16799](https://arxiv.org/abs/2607.16799)

    论文发现正确性探针实际追踪的是大语言模型自身的判断而非客观真实——即使采用平衡的探针方向或移除自我判断成分，探针仍倾向于偏向模型认可的错误答案，无法真正追踪正确性。

    

    隐藏状态探针能够预测语言模型的回答是否正确，即使是在新任务上也是如此。但由于模型认可正确答案的频率高于认可错误答案，探针可能通过预测模型自身的判断来取得成功。在五个经过指令微调的模型（7B-32B）中，研究者在任何判断提示之前记录隐藏状态，并在数学推理和事实回忆任务之间迁移探针。仅基于正确性训练的逻辑回归探针总体上偏向正确答案，但会将模型认可的错误答案排在被否定的正确答案之上。即使是一个在认可与否定答案之间取得平衡的正确性方向，在全部十次迁移中也更紧密地追踪自我判断而非真实正确性，并且在MMLU和二元TruthfulQA的20项测试中有19项偏向认可的错误答案。移除与自我判断对齐的成分虽然能改善不一致情况下的排名，但在全部十次迁移中都降低了整体性能。在没有任何一次迁移中，调整后的方向能表现出高于随机水平的性能。

    arXiv:2607.16799v2 Announce Type: replace  Abstract: Hidden-state probes can predict whether a language model's answer is correct even on new tasks. But since models endorse correct answers more often than errors, a probe could succeed by anticipating the model's own judgement. In five instruction-tuned models (7B-32B), we record hidden states before any judgement prompt and transfer probes between mathematical reasoning and factual recall. Logistic probes trained on correctness alone favour correct answers overall, yet rank endorsed errors above rejected correct answers. Even a correctness direction balancing endorsed and rejected answers tracks self-judgement more closely than correctness in all ten transfers, and favours endorsed errors in 19 of 20 tests on MMLU and binary TruthfulQA. Removing the component aligned with self-judgement improves rankings on disagreements but lowers overall performance in all ten transfers. In no transfer does the adjusted direction perform above chanc
    
[^337]: 在何处切分、切多深：化学SMILES上的BPE与Unigram-LM分词比较

    Where to cut, how deep: BPE and Unigram-LM on chemistry SMILES

    [https://arxiv.org/abs/2607.05691](https://arxiv.org/abs/2607.05691)

    该论文通过22个匹配条件的受控实验，首次系统比较了BPE与Unigram-LM两种分词算法在化学SMILES上的表现，发现两者学习相同的高频化学骨架、仅在低频长尾部分产生分化。

    

    每一个读取SMILES的化学语言模型都以分词器作为起点，然而该领域却几乎没有经过审视地直接沿用了来自自然语言处理的字节对编码。在完整的原子字母表已经覆盖所有合规分子的情况下，BPE与其主要替代方案Unigram-LM是否仍会构建出真正不同的词表，这仍是一个缺乏受控研究的开放性问题。我们在固定的165个token的OpenSMILES基础词表之上，通过22个匹配条件对两种算法进行了比较，涵盖四个化学语料库、两种预分词边界策略，以及八倍的词表规模范围（V=256–2,048），并加入V=8,192的规模锚点。结果表明，两种算法既不整体趋同，也不彻底分化，而是按频率分层：中等的词表类型重叠度（0.20–0.48）掩盖了很高的token加权重叠度（0.48–0.84）——两种算法学习到的是相同的高频化学骨架，分歧主要出现在低频长尾部分。留出集上的生育率差异……

    arXiv:2607.05691v2 Announce Type: replace  Abstract: Every chemical language model reading SMILES begins with a tokenizer, yet the field has inherited byte-pair encoding (BPE) from natural language with little scrutiny. Whether BPE and its principal alternative, Unigram-LM, build genuinely different vocabularies once a complete atomic alphabet already covers every conformant molecule remains an open controlled question. We compare both algorithms over a fixed 165-token OpenSMILES base across 22 matched conditions spanning four chemistry corpora, both pre-tokenization boundary policies, and an eightfold vocabulary range (V=256-2,048), plus a V=8,192 scale anchor. The two neither converge wholesale nor diverge cleanly; instead, they split by frequency. Moderate vocabulary-type overlap (0.20-0.48) masks high token-weighted overlap over learned pieces (0.48-0.84): both algorithms learn the same high-frequency chemical backbone and diverge primarily in the long tail. Held-out fertility diff
    
[^338]: NKI-Agent：面向 Neuron 内核生成的领域专用微调与智能体工具使用

    NKI-Agent: Domain-Specific Fine-Tuning and Agentic Tool Use for Neuron Kernel Generation

    [https://arxiv.org/abs/2607.04395](https://arxiv.org/abs/2607.04395)

    NKI-Agent 是首个结合领域专用监督微调与“编译-验证-修复”智能体循环的系统，通过适配 CUDA-Agent 框架、整理 6,000 个训练任务并构建 250 个任务的 NKIGen-Bench 基准，首次实现了 AWS Trainium/Inferentia 上 NKI 内核的自动化生成与优化。

    

    近期基于大语言模型（LLM）的智能体内核生成方法在 CUDA 上已取得了令人瞩目的成果。然而，对于 AWS Trainium 和 Inferentia 等新兴 AI 加速器而言，自动化内核生成与优化仍基本处于空白状态。通过 Neuron 内核接口为这些芯片编写内核尤为困难：开发者需要应对多引擎架构、基于分块的编程方式，以及跨多级存储层次的显式数据搬运。此外，该领域尚不存在公开可用的训练数据、基准测试或工具增强的智能体。我们提出了 NKI-Agent，这是首个将领域专用监督微调（SFT）与“编译-验证-修复”智能体循环相结合、用于 NKI 内核生成的系统。我们将现有的 CUDA-Agent 框架适配到 Neuron 硬件上，整理了 6,000 个 NKI 内核生成任务用于训练，并构建了 NKIGen-Bench——一个涵盖三个难度级别、共 250 个任务的基准测试。

    arXiv:2607.04395v2 Announce Type: replace  Abstract: Recent agentic approaches to LLM-based kernel generation have achieved impressive results on CUDA. For emerging AI accelerators such as AWS Trainium and Inferentia, automated kernel generation and optimization remain largely unaddressed. Writing kernels for these chips via the Neuron Kernel Interface (NKI) is particularly challenging: developers must navigate a multi-engine architecture, tile-based programming, and explicit data movement across multi-level memory hierarchy. Moreover, no publicly-available training data, benchmarks, or tool-augmented agents exist for this domain. We introduce NKI-Agent, the first system combining domain-specific supervised fine-tuning (SFT) with a compile-verify-fix agent loop for NKI kernel generation. We adapt the existing CUDA-Agent framework to Neuron hardware, curate 6,000 NKI kernel generation tasks for training, and construct NKIGen-Bench, a 250-task benchmark across three difficulty levels. Ev
    
[^339]: ToolChain-CRC：共形风险控制对智能体完整运行所能与所不能保证的内容

    ToolChain-CRC: What Conformal Risk Control Does and Does Not Guarantee for Whole Agent Runs

    [https://arxiv.org/abs/2606.18467](https://arxiv.org/abs/2606.18467)

    该论文系统分析了ToolChain-CRC中基于共形风险控制的智能体完整运行门控机制的理论保证，证明了在可交换性条件下其风险上界对所有分数都相同且仅在窗口范围内一致，并指出达到风险目标既不能证明分数的优劣、也无法应对系统变化（如失败率上升而信号不变时无标签数据无法检测出问题）。

    

    arXiv:2606.18467v2 公告类型： replace-cross 摘要：检索文本、调用工具并回答问题的智能体可能在任何一步失败。门控机制仅当某次已完成运行的风险分数较低时才将其释放。ToolChain-CRC 利用共形风险控制（conformal risk control，一种已知方法），依据被作为整体检查的历史运行来设定该阈值。我们探讨这一保证向操作者传达了什么。当历史运行与新运行可交换时，对于任意分数，“被释放但实际失败”的运行比例都是有界的；在没有并列分数的条件下，我们给出了该界的精确值，且该值对所有分数都相同。当可交换的各任务拥有相同数量的运行时（同样在没有并列分数的条件下），我们证明各比例仅在一个窗口范围内一致。因此，达到目标并不能表明某个分数是好的，也不能覆盖系统发生变化的情形。若失败率上升而信号保持不变，无标签数据无法揭示这一点，并且在模拟中所有六种分数在任何设置下都未能达到目标。在四个语言模型智能体（tau2-bench、retail）的日志上，基于原始信号构建的门控在迁移到另一个智能体后超过了……（摘要原文在此处被截断）

    arXiv:2606.18467v2 Announce Type: replace-cross  Abstract: Agents that retrieve text, call tools and answer can fail at any step. A gate releases a finished run only when its risk score is low. ToolChain-CRC sets that cutoff from past runs checked as wholes, by conformal risk control, a known method. We ask what its guarantee tells operators. When past and new runs are exchangeable, the rate of runs that are released and fail is bounded for any score. Without ties we give its exact value, the same for every score. When exchangeable tasks each have the same number of runs, again without ties, we prove the rates agree only within a window. So meeting the target does not show a score is good. Nor does it cover a changed system. If failures rise and signals do not move, unlabelled data cannot show it, and in simulation all six scores then missed the target in every setting. On logs of four language-model agents (tau2-bench, retail), a gate on raw signals, moved to another agent, exceeded a
    
[^340]: 面向多轮智能体的课程式轮级引导在线策略蒸馏

    On-Policy Distillation with Curriculum Turn-level Guidance for Multi-turn Agents

    [https://arxiv.org/abs/2606.15912](https://arxiv.org/abs/2606.15912)

    提出Guided-OPD算法，通过在每次rollout中混合教师与学生生成的轮次，并按课程将教师干预概率逐渐衰减至零，解决了多轮智能体在线策略蒸馏中学生误差跨轮累积、教师监督在最需要时反而失效的问题。

    

    arXiv:2606.15912v2 公告类型：replace-cross 摘要：能够进行规划、调用工具并与环境交互的多轮智能体为解决复杂任务提供了一种有前景的范式，但其能力通常依赖于超大规模模型，而这些模型的推理成本在实践中难以承受。在线策略蒸馏是将此类能力迁移到更小学生模型上的一种自然方法，但我们发现它在这种设置下存在一种特有的失效模式：学生模型的小错误会跨轮次不断累积，使轨迹偏离教师模型熟悉的状态分布，导致教师模型的监督恰恰在学生最需要它的地方变得最不可靠。我们提出了引导式在线策略蒸馏，这是一种简单而有效的算法，它在每次rollout中混合教师生成与学生生成的轮次，并按照一个逐渐衰减至零的课程来调度教师模型的干预概率。强引导使早期轨迹保持在教师模型附近……

    arXiv:2606.15912v2 Announce Type: replace-cross  Abstract: Multi-turn agents that plan, invoke tools, and interact with environments offer a promising paradigm for solving complex tasks, yet their capabilities typically rely on very large models whose inference cost is prohibitive in practice. On-Policy Distillation (OPD) is a natural recipe for transferring such capabilities to smaller students, but we find that it suffers a characteristic failure mode in this setting: small student errors compound across turns and push the trajectory out of the teacher's familiar state distribution, so the teacher's supervision becomes least reliable precisely where the student needs it most. We propose Guided On-Policy Distillation (Guided-OPD), a simple yet effective algorithm that mixes teacher- and student-generated turns within each rollout and schedules the teacher's intervention probability along a curriculum that decays to zero. Strong guidance keeps early trajectories close to the teacher di
    
[^341]: WorldModelLens：从注意力到轨迹推演，一个世界模型可解释性框架

    WorldModelLens: From Attention to Rollouts, a Framework for World Model Interpretability

    [https://arxiv.org/abs/2606.09936](https://arxiv.org/abs/2606.09936)

    WorldModelLens是一个统一接口的世界模型可解释性工具包，支持激活缓存、归因、探测、修补以及轨迹编辑与重放等多种分析功能，并通过DreamerV3上的时间干预实验验证了其在分析想象轨迹中记忆漂移的有效性。

    

    世界模型用于预测环境如何演化，但当单次状态变化会影响一系列想象步骤时，解释其计算过程十分困难。在动作条件模型中，测量的效果还取决于后续动作和随机潜变量的采样方式。我们提出了WorldModelLens，一个专为世界模型设计的可解释性工具包，旨在通过统一共享接口实现：（1）激活缓存，（2）归因分析，（3）探测，（4）激活与路径修补，以及（5）轨迹的编辑与重放，适用于循环模型、基于token的模型和联合嵌入模型，无需为每个模型重写分析代码。我们在预训练的DreamerV3检查点（Atari Boxing游戏）上评估了其时间干预工作流。在1,000条轨迹中，在想象步骤5对循环记忆进行一次重采样，在记录动作下使步骤10的相对记忆漂移增加81.0个百分点，在智能体自主选择的动作下增加85.3个百分点……

    arXiv:2606.09936v2 Announce Type: replace-cross  Abstract: World models predict how environments evolve, but interpreting their computations is difficult when a single state change can affect a sequence of imagined steps. In action-conditioned models, the measured effect also depends on how subsequent actions and stochastic latents are sampled. We present WorldModelLens, a world-model interpretability toolkit designed for (1) caching activations, (2) attribution, (3) probing, (4) activation and path patching, and (5) editing and replaying rollouts, on recurrent, token-based and joint-embedding models through one shared interface, without rewriting analysis code for each model. We evaluate its temporal intervention workflow on a pretrained DreamerV3 checkpoint for Atari Boxing. Across 1,000 trajectories, resampling recurrent memory once at imagined step 5 increases relative memory drift at step 10 by 81.0 percentage points under recorded actions and 85.3 under actor-selected actions, co
    
[^342]: PRISM：面向模态缺失联邦图学习的拓扑感知跨模态填补

    PRISM: Topology-Aware Cross-Modal Imputation for Modality-Deficient Federated Graph Learning

    [https://arxiv.org/abs/2606.09301](https://arxiv.org/abs/2606.09301)

    提出了PRISM框架，一种拓扑感知的联邦跨模态填补方法，用于解决多模态联邦图学习中的客户端级模态缺失问题，并防止填补误差在图拓扑的消息传递过程中被过滤、混合和放大。

    

    多模态联邦图学习（MM-FGL）旨在利用包含文本和图像的去中心化图数据进行协同学习。然而，现实世界中的客户端可能不具备共同的模态基础：一个视觉搜索客户端可能包含图像-交互图但没有卖家描述，而一个目录客户端可能提供文本但没有产品图像。我们将这种实际场景称为客户端级模态缺失。与随机的实例级缺失不同，模态缺失的客户端缺少重建缺失模态所需的局部语义基础。更重要的是，在图学习中，不完整的表示会初始化消息传递过程，因此填补误差可能被接收拓扑所过滤、混合并放大。为解决这一问题，我们提出了PRISM（通过结构化元提示进行主动检索与填补），这是一个拓扑感知的联邦跨模态填补框架。

    arXiv:2606.09301v2 Announce Type: replace  Abstract: Multimodal federated graph learning (MM-FGL) aims to collaboratively learn from decentralized graphs with text and images. However, real-world clients may not share a common modality basis: a visual-search client may contain image--interaction graphs but no seller descriptions, while a catalog client may provide text but no product images. We refer to this practical setting as client-level modality deficiency. Unlike random instance-wise missingness, a deficient client lacks the local semantic basis needed to reconstruct the absent modality. More importantly, in graph learning, incomplete representations initialize message passing, so imputation errors can be filtered, mixed, and amplified by the receiving topology. To address this gap, we propose \textbf{PRISM} (\textbf{P}roactive \textbf{R}etrieval and \textbf{I}mputation via \textbf{S}tructural \textbf{M}eta-prompting), a topology-aware federated cross-modal imputation framework. 
    
[^343]: 使用平衡传播在ImageNet上训练预测编码网络

    Training a Predictive Coding Network on ImageNet using Equilibrium Propagation

    [https://arxiv.org/abs/2606.03584](https://arxiv.org/abs/2606.03584)

    本文提出一种基于平衡传播的预测编码网络训练方法，首次在全尺寸ImageNet上成功训练10层卷积预测编码网络，其top-5测试错误率（13.27%）接近反向传播基线（12.17%）。

    

    平衡传播（EP）是一种基于物理的训练框架，此前主要应用于能量模型，包括连续Hopfield网络、非线性电阻网络和耦合相位振荡器。然而，EP的实际应用迄今为止仍局限于相对小规模的问题。预测编码网络（PCN）是另一类源于计算神经科学的能量模型，通常采用专门的算法进行训练，同样尚未在大规模上得到验证。在这项工作中，我们为PCN开发了一种基于EP的训练方法，该方法将EP的中心化变体与一种新颖的PCN平衡方案相结合。利用这种方法，我们在全尺寸ImageNet上训练了一个10层卷积PCN（VGG10），在top-5分类任务上取得了13.27%的测试错误率，接近12.17%的反向传播基线。我们还探索了一种单相变体，使用……

    arXiv:2606.03584v2 Announce Type: replace  Abstract: Equilibrium Propagation (EP) is a physics-based training framework that has primarily been employed in energy-based models, including continuous Hopfield networks, nonlinear resistive networks and coupled phase oscillators. However, EP's practical applications have so far remained limited to relatively small-scale problems. Predictive coding networks (PCNs), another class of energy-based models rooted in computational neuroscience, are typically trained with a specialized algorithm and have likewise not yet been demonstrated at large scale. In this work, we develop an EP-based training method for PCNs which combines the centered variant of EP with a novel equilibration scheme for PCNs. Using this approach, we train a 10-layer convolutional PCN (VGG10) on full-size ImageNet, achieving a 13.27\% test error rate on the top-5 classification task, close to the 12.17\% backpropagation baseline. We also explore a single-phase variant using 
    
[^344]: 量子核高斯过程中的谱诊断与协方差一致性

    Spectral diagnostics and covariance consistency in quantum-kernel Gaussian processes

    [https://arxiv.org/abs/2605.30952](https://arxiv.org/abs/2605.30952)

    该论文证明训练格拉姆矩阵的归一化谱熵可作为量子核高斯过程的谱诊断量，用于追踪后验方差收缩与校准，并给出以极端特征值为界的双侧界，表明后验预测能力由谱与候选输入共同决定。

    

    量子核可用作高斯过程（GP）的协方差函数，此时我们关注的研究对象是后验分布而非核本身。我们探讨在收集标签之前，哪些后验性质可以从格拉姆矩阵中读出，哪些不能，以及当该矩阵在量子设备上进行估计时情况会发生什么变化。在三个量子线路族和四个经典核族上，训练格拉姆矩阵的归一化谱熵 $s$ 沿着共同趋势追踪低秩可压缩性、后验方差收缩与校准情况。一个双侧界用极端特征值对收缩进行界定，其松弛量等于正则化条件数，并且表明候选输入与谱同等重要：在相同的训练谱下，收缩程度可以从零到几乎完全。测试最优谱取决于目标函数。对于不带绑定迹约束的固定特征基，该谱……

    arXiv:2605.30952v3 Announce Type: replace  Abstract: Quantum kernels serve as covariance functions of Gaussian processes (GPs), where the object of interest is the posterior rather than the kernel. We ask which properties of that posterior can be read off the Gram matrix before labels are collected, which cannot, and what changes when the matrix is estimated on a device. Across three circuit families and four classical kernel families, the normalized spectral entropy $s$ of the training Gram matrix tracks low-rank compressibility, posterior variance contraction and calibration along common trends. A two-sided bound brackets the contraction by the extreme eigenvalues with slack equal to the regularized condition number, and shows that the candidate inputs matter as much as the spectrum: at the same training spectrum the contraction can range from none to almost complete. The test-optimal spectrum depends on the target. For a fixed eigenbasis without a binding trace constraint, the spect
    
[^345]: iLoRA：基于潜在交互图的贝叶斯低秩适配用于微生物组诊断

    iLoRA: Bayesian Low-Rank Adaptation with Latent Interaction Graphs for Microbiome Diagnosis

    [https://arxiv.org/abs/2605.30179](https://arxiv.org/abs/2605.30179)

    iLoRA是首个贝叶斯图条件化的LoRA框架，通过从输入推断潜在交互图来生成输入条件化的LoRA更新，实现预测与潜在交互结构的联合学习，并在微生物组诊断（包括多队列IBD诊断）中验证了其有效性。

    

    arXiv:2605.30179v2 公告类型：replace-cross 摘要：参数高效适配已使大语言模型在领域预测任务中变得实用，但标准的LoRA仍然依赖静态的低秩更新，且无法揭示那些往往驱动科学标签的潜在交互。我们提出了iLoRA。据我们所知，它是首个贝叶斯图条件化的LoRA框架。它从输入中推断潜在交互图，并利用该图生成以输入为条件的LoRA更新。因此，iLoRA能够联合学习预测任务和潜在交互结构，而不是先训练一个预测器、再事后进行交互分析。我们将这一思想实例化于微生物组诊断场景——其中疾病状态可能同时取决于物种层面的丰度以及微生物之间的相互作用——并在两个互补的设置中进行评估：带有人工标注图的交互式问答（用于测试潜在结构恢复能力），以及多队列IBD诊断（用于测试生物医学实用性）。在这两种设置中……（原文摘要在此处截断）

    arXiv:2605.30179v2 Announce Type: replace-cross  Abstract: Parameter-efficient adaptation has made LLMs practical for domain prediction, but standard LoRA still relies on a static low-rank update and does not expose the latent interactions that often drive scientific labels. We introduce iLoRA. To our knowledge, it is the first Bayesian graph-conditioned LoRA framework. It infers a latent interaction graph from the input and uses it to generate input-conditioned LoRA updates. As a result, iLoRA learns prediction and latent interaction structure jointly, rather than training a predictor and applying interaction analysis only post hoc. We instantiate this idea for microbiome diagnosis, where disease state can depend on both species-level abundance and microbe-microbe cross-talk, and evaluate it in two complementary settings: interactive QA with human-annotated graphs, which tests latent structure recovery, and multi-cohort IBD diagnosis, which tests biomedical utility. Across both settin
    
[^346]: 从上下文蒸馏到潜在记忆管理：选择与激活蒸馏后的记忆

    From Context Distillation to Latent Memory Management: Selecting and Activating Distilled Memories

    [https://arxiv.org/abs/2605.28889](https://arxiv.org/abs/2605.28889)

    该论文将上下文蒸馏扩展为潜在记忆管理框架，通过缓存兼容的LoRA适配器存储文档记忆，结合外部检索、内部路由与Self-Gating机制来选择并激活记忆，在多数据集上持续优于top-1检索。

    

    上下文蒸馏将文档内化到模型参数中，使得在提示中无需包含原文即可回答相关问题。先前的工作主要关注将单个文档写入记忆，而部署一组记忆则引入了两个决策：选择哪条记忆，以及是否激活它。我们将这一问题形式化为潜在记忆管理，并提出了缓存兼容的上下文蒸馏方法，该方法将文档存储为独立的LoRA适配器，这些适配器运行在来自冻结基础模型的共享查询前缀KV缓存上。在无需重新计算查询前缀的情况下，外部检索构成候选集，内部路由选择其中一个候选，而Self-Gating（自门控）机制则决定是激活该记忆还是回退到基础模型。在NarrativeQA、SQuAD和LongBench数据集上的实验表明，路由机制持续优于top-1检索，Self-Gating在支持文档特定问答的同时基本保持了与上下文无关的准确性，且相同的选择机制…

    arXiv:2605.28889v2 Announce Type: replace-cross  Abstract: Context distillation internalizes documents into model parameters so queries can be answered without prompting with the text. While prior work focuses on writing a single document into memory, deploying a collection of memories introduces two decisions: which memory to select and whether to activate it. We formulate this as latent memory management and introduce cache-compatible context distillation, which stores documents as independent LoRA adapters operating on a shared query-prefix KV cache from the frozen base model. Without recomputing the query prefix, external retrieval forms a candidate set, internal routing selects one candidate, and Self-Gating decides whether to activate it or fall back to the base model. Across NarrativeQA, SQuAD, and LongBench, routing consistently outperforms top-1 retrieval, Self-Gating largely preserves context-agnostic accuracy alongside document-specific QA, and the same selection mechanism i
    
[^347]: 用于量子蒙特卡洛符号问题的神经自回归控制变量方法

    Neural Autoregressive Control Variates for the Quantum Monte Carlo Sign Problem

    [https://arxiv.org/abs/2605.26814](https://arxiv.org/abs/2605.26814)

    该论文提出利用两个分别被约束在不同符号扇区的精确归一化自回归Transformer之差构造结构上零均值的无偏辅助观测量，将量子蒙特卡洛模拟中平均符号估计量的方差降低约两到三个数量级。

    

    我们提出了一种利用神经自回归控制变量来缓解量子蒙特卡洛模拟中符号问题的方法。我们训练了两个精确归一化的自回归Transformer，并通过序列结束掩码将它们分别限制在不同的符号扇区中。因此，两者的差在结构上具有零均值，从而提供了一个无偏的辅助观测量，其与符号估计量之间的相关性决定了方差缩减的程度。对于自旋-1/2三角晶格海森堡反铁磁体，在所研究的周期性晶格上，我们的方法将平均符号估计量的方差降低了大约两到三个数量级。在16×16晶格上，当平均符号⟨s⟩约为10^-4时，原始蒙特卡洛方法需要1.63×10^9个样本才能稳定地获得比我们方法（仅用10^7个样本进行推断）更窄的每位点能量95%置信区间。本工作给出了该方法的框架和……

    arXiv:2605.26814v3 Announce Type: replace-cross  Abstract: We propose a method for mitigating the sign problem in quantum Monte Carlo simulations using neural autoregressive control variates. We train two exactly normalized autoregressive transformers, each confined to a different sign sector by an end-of-sequence mask. Their difference is therefore structurally zero-mean, providing an unbiased auxiliary observable whose correlation with the sign estimator controls the variance reduction. For the spin-$1/2$ triangular-lattice Heisenberg antiferromagnet, our method reduces the variance of the average-sign estimator by roughly two to three orders of magnitude across the periodic lattices studied. On the $16 \times 16$ lattice at $\langle s\rangle \sim 10^{-4}$, raw Monte Carlo required $1.63 \times 10^9$ samples to consistently obtain a narrower 95% confidence interval for the energy per site than our method did with $10^7$ samples for inference. This work lays out the framework and prov
    
[^348]: GAC：面向混合SFT-RL后训练的噪声感知自适应混合方法

    GAC: Noise-Aware Adaptive Mixing for Hybrid SFT-RL Post-Training

    [https://arxiv.org/abs/2605.26184](https://arxiv.org/abs/2605.26184)

    提出噪声感知自适应控制器GAC，通过最小化混合随机梯度MSE上界推导出闭式混合权重，动态平衡SFT与RL信号的梯度噪声和分歧，在多项基准上超越固定混合策略并将KL漂移降低28%。

    

    结合监督微调（SFT）与强化学习（RL）的混合后训练是对齐大语言模型的标准范式，然而当两种信号的相对噪声发生演变时，固定的混合调度策略无法自适应调整。我们通过最小化混合随机梯度的MSE上界，推导出噪声感知的混合权重 mu*，得到一个平衡梯度噪声方差与SFT-RL分歧的闭式解。在CHORD逐词元重加权的基础上，实用的引导自适应控制器（GAC）在该估计器周围引入了EMA平滑、调度先验和封顶更新，且所有统计量均可从现有训练张量在线估计。仅噪声感知控制器本身在AMC上就比最佳基于规则的控制器高出3.0个百分点；完整系统在数学、代码、科学和逻辑基准上比HPT高出3.8个百分点，同时将KL漂移面积降低了28%。

    arXiv:2605.26184v2 Announce Type: replace-cross  Abstract: Hybrid post-training combining supervised fine-tuning (SFT) and reinforcement learning (RL) is the standard paradigm for aligning large language models, yet fixed mixing schedules cannot adapt when the relative noise of the two signals evolves. We derive a noise-aware mixing weight mu* by minimizing an MSE upper bound on the mixed stochastic gradient, yielding a closed-form that balances gradient noise variance and SFT-RL disagreement. Building on the token-wise reweighting of CHORD, the practical Guided Adaptive Controller (GAC) adds EMA smoothing, a schedule prior, and capped updates around this estimator, with all statistics estimated online from existing training tensors. The noise-aware controller alone outperforms the best rule-based controller by +3.0 percentage points on AMC; the full system reaches +3.8 points over HPT across math, code, science, and logic benchmarks, while reducing KL-drift area by 28% and large absol
    
[^349]: WeCon：一种用于多目标组合优化问题的高效权重条件化神经求解器

    WeCon: An Efficient Weight-Conditioned Neural Solver for Multi-Objective Combinatorial Optimization Problems

    [https://arxiv.org/abs/2605.22876](https://arxiv.org/abs/2605.22876)

    提出WeCon，一种高效的权重条件化神经求解器，通过双阶段权重融合机制实现实例特征与权重在编码和解码阶段的协调交互，以更有效地求解多目标组合优化问题。

    

    现有的多目标组合优化问题神经求解器通常采用基于分解的策略，将多目标组合优化问题标量化为与不同权重向量相关联的多个子问题。然而，这些方法要么仅在解码阶段注入一次权重，限制了权重条件化的上下文建模；要么主要在编码阶段注入权重，导致解码过程中权重信号被稀释。此外，它们的偏好优化方法依赖随机策略采样来构建用于训练求解器的解对，这往往产生信息量较低的解对，从而导致训练效果不佳。为了更好地解决这些局限，我们提出了一种高效的权重条件化神经求解器WeCon。具体而言，我们设计了一个包含两个注意力模块的编码器层以及我们提出的双阶段权重融合模块，以促进实例特征与权重之间的协调交互，从而生成……

    arXiv:2605.22876v3 Announce Type: replace  Abstract: Existing neural solvers for Multi-Objective Combinatorial Optimization Problems (MOCOPs) commonly adopt decomposition-based strategies that scalarize a MOCOP into multiple subproblems associated with distinct weight vectors. However, they either inject weights only once during decoding, limiting weight-conditioned context modeling, or primarily during encoding, causing weight-signal dilution during decoding. Moreover, their preference optimization methods rely on stochastic policy sampling to construct solution pairs for training solvers, which often produces less informative pairs and thus leads to low training effectiveness. To better address these limitations, we propose an efficient Weight-Conditioned neural solver (WeCon). Specifically, we design an encoder layer with two attention blocks and our proposed Dual-Stage Weight Fusion block to facilitate harmonious interaction between instance features and weights, thereby generating
    
[^350]: Transformer 在数独任务中线性表示基于约束的世界模型

    Transformers Linearly Represent Constraint-based World Models in Sudoku

    [https://arxiv.org/abs/2605.18847](https://arxiv.org/abs/2605.18847)

    该研究通过机制分析发现，在数独求解轨迹上训练的 Transformer 并非逐格表示棋盘，而是线性地围绕行、列、宫等约束子结构组织内部世界模型，并识别出专门检测“裸单格”的神经元电路。

    

    在序列推理轨迹上训练的 Transformer 是否会构建底层任务的内部模型？如果是，这些内部表示的结构是否会反映该领域本身的结构？我们在数独求解轨迹上训练了一个 8 层 Transformer，并对其内部计算进行了机制分析。我们发现了一个线性表示的“子结构世界模型”：它并不像人类分析者预期的那样逐格表示棋盘状态，而是围绕数独约束所作用的行、列和宫来组织信息。我们观察到中间层的注意力头围绕数独的子结构进行组织，抑制棋盘中已存在数字的放置 logits，并促进尚未出现数字的放置 logits。我们识别出了一个“裸单格”电路：最终 MLP 层中一小组专用神经元，其中每个神经元能够独立检测某个特定单元格何时只剩下一个可能的数字，并可靠地促进

    arXiv:2605.18847v2 Announce Type: replace-cross  Abstract: Do transformers, when trained on sequential reasoning traces, build internal models of the underlying task? And if so, does the structure of those internal representations mirror the structure of the domain? We train an 8-layer transformer on Sudoku solving traces and perform a mechanistic analysis of its internal computation. We find a linearly represented substructure world model: it does not represent the board state cell by cell, as a human analyst would expect, but organizes information around the rows, columns, and boxes that Sudoku's constraints act on. We see that mid-layer attention heads organize around Sudoku's substructures, suppressing placement logits for digits already present and promoting those for absent digits. We identify a naked-single circuit: a small set of dedicated neurons in the final MLP layer, each individually detecting when exactly one digit remains possible for a specific cell, and reliably promot
    
[^351]: 面向大语言模型推理的逐步评分标准奖励

    Step-wise Rubric Rewards for LLM Reasoning

    [https://arxiv.org/abs/2605.17291](https://arxiv.org/abs/2605.17291)

    提出逐步评分标准奖励方法SRaR，利用LLM裁判将评分标准项分配到具体推理步骤并在采样结果间归一化步骤分数，再通过解耦优势估计器融合步骤奖励与结果奖励，从而解决响应级别标量奖励无法监督中间推理步骤的问题。

    

    可验证奖励强化学习（RLVR）利用最终答案的正确性来提升语言模型的推理能力，但缺乏对中间推理步骤的监督。基于评分标准的方法（如“评分标准即奖励”RaR）提供了更细粒度的评判标准，但会将评分标准的分数压缩为响应级别的单一标量。这丢失了标准层面的结构信息，会奖励正确响应中存在缺陷的步骤，惩罚错误响应中有效的步骤，并可能鼓励无限制的自我修正。在1,000个采样问题中，答案正确的响应里有18.2%的步骤是错误的，而答案错误的响应里有49.9%的步骤是正确的。我们提出了逐步评分标准奖励（SRaR），该方法：(i) 使用大语言模型裁判将评分标准项分配到各个推理步骤，(ii) 在不同采样结果之间对步骤分数进行归一化，以使学习聚焦于质量差异，(iii) 通过解耦的优势估计器将步骤奖励与结果奖励相结合，保持稳定的输出……

    arXiv:2605.17291v2 Announce Type: replace  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) improves language-model reasoning using final-answer correctness, but lacks supervision for intermediate steps. Rubric-based methods such as Rubrics as Rewards (RaR) provide finer-grained criteria, yet collapse rubric scores into a response-level scalar. This loses criterion-level structure, rewards flawed steps in correct responses, penalizes valid steps in incorrect responses, and can encourage unbounded self-correction. In 1,000 sampled problems, 18.2% of steps in answer-correct responses are wrong, while 49.9% of steps in answer-incorrect responses are correct. We propose Step-wise Rubrics as Rewards (SRaR), which (i) uses an LLM judge to assign rubric items to reasoning steps, (ii) normalizes step scores across rollouts to focus learning on quality differences, and (iii) combines step-wise and outcome rewards through a decoupled advantage estimator that preserves a stable out
    
[^352]: 奖励模型中的偏好不稳定性：基于稀疏自编码器的检测与缓解

    Preference Instability in Reward Models: Detection and Mitigation via Sparse Autoencoders

    [https://arxiv.org/abs/2605.16339](https://arxiv.org/abs/2605.16339)

    该论文发现奖励模型因过度依赖脆弱的“不稳定特征”而存在偏好不稳定性问题，并利用稀疏自编码器分离这些特征，进而提出特征引导和残差校正两种缓解策略。

    

    大语言模型中的偏好学习依赖奖励模型作为人类判断的代理。然而，这些模型经常表现出偏好不稳定性，即在输入发生细微的、保持语义不变的变化时，产生相互矛盾的偏好判断。我们在三种语义保持扰动类型（改写、模式注入和后门触发器）下，从表示层面分析了这种不稳定性。我们将这种不稳定性归因于对具有预测性但脆弱的特征的过度依赖，我们将其称为“不稳定特征”，并通过稀疏自编码器在稀疏潜在空间中将其分离出来，在该空间中良性输入和被扰动输入会激活出明显可分离的模式。基于这种可分离性，我们提出了两种基于SAE的不稳定性缓解策略：SAE特征引导，在推理时识别并抑制异常激活的特征；以及SAE残差校正，学习自适应的调整方式。

    arXiv:2605.16339v2 Announce Type: replace  Abstract: Preference learning in large language models relies on reward models as proxies for human judgment. However, these models frequently exhibit preference instability, producing contradictory preference assignments in response to subtle, meaning-preserving input variations. We analyze this instability at the representation level under three semantic-preserving perturbation types: paraphrasing, pattern injection, and backdoor triggers. We attribute this instability to over-reliance on predictive yet brittle features, which we term unstable features, and isolate them via Sparse Autoencoders (SAEs) in a sparse latent space where benign and perturbed inputs activate distinctly separable patterns. Building on this separability, we propose two SAE-based instability mitigation strategies: SAE Feature Steering, which identifies and suppresses anomalously activated features at inference, and SAE Residual Correction, which learns adaptive adjustm
    
[^353]: 面向多域动态图基础模型的解耦与散度条件化提示

    Decoupled and Divergence-Conditioned Prompt for Multi-domain Dynamic Graph Foundation Models

    [https://arxiv.org/abs/2605.13540](https://arxiv.org/abs/2605.13540)

    本文提出DyGFM，首个基于解耦与散度条件化提示的多域动态图基础模型，通过语义-时间解耦的双分支预训练策略解决多域动态图预训练中的负知识迁移问题。

    

    动态图在现实世界系统中无处不在，构建可泛化的动态图基础模型已成为图学习领域的前沿方向。然而，来自不同领域的动态图对统一建模提出了根本性挑战，因为它们的语义和时间模式本质上是不一致的，这使得多域预训练变得困难。因此，广泛使用的“先预训练后微调”范式常常遭受严重的负知识迁移。据我们所知，目前尚不存在多域动态图基础模型。在这项工作中，我们提出了DyGFM，一个基于解耦与散度条件化提示的多域动态图基础模型。为了将可迁移的语义与领域特定的动态模式解耦，我们引入了一种具有语义-时间解耦的双分支预训练策略。为了缓解领域适应过程中的负迁移，我们进一步开发了一种跨

    arXiv:2605.13540v2 Announce Type: replace-cross  Abstract: Dynamic graphs are ubiquitous in real-world systems, and building generalizable dynamic Graph Foundation Models has become a frontier in graph learning. However, dynamic graphs from different domains pose fundamental challenges to unified modeling, as their semantic and temporal patterns are inherently inconsistent, making the multi-domain pre-training difficult. Consequently, the widely used "pretrain-then-finetune" paradigm often suffers from severe negative knowledge transfer. To the best of our knowledge, there exists no multi-domain dynamic GFM. In this work, we propose DyGFM, a Dynamic Graph Foundation Model over multiple domains based on decoupled and divergence-conditioned prompting. To disentangle transferable semantics from the domain-specific dynamics, we introduce a dual-branch pre-training strategy with semantic-temporal decoupling. To alleviate negative transfer during domain adaptation, we further develop a cross
    
[^354]: 基于强化微调克服视觉持续学习中的灾难性遗忘

    Overcoming Catastrophic Forgetting in Visual Continual Learning with Reinforcement Fine-Tuning

    [https://arxiv.org/abs/2605.09640](https://arxiv.org/abs/2605.09640)

    该论文发现强化微调仍存在因“轨迹级漂移不可知性”导致的遗忘问题，并提出留存感知策略优化，通过感知候选轨迹相对于前序任务策略的KL散度差异，有效缓解类增量与域增量学习等视觉持续学习场景中的灾难性遗忘。

    

    最近的研究表明，强化微调天然比监督微调更能抵抗灾难性遗忘。然而，RFT（例如GRPO）能否在具有挑战性的视觉持续学习场景（如类增量学习CIL和域增量学习DIL）中克服遗忘，仍是一个悬而未决的问题。通过一项初步研究，我们确认尽管RFT始终优于SFT，但它仍然存在不可忽视的遗忘问题。我们从实证上将这一瓶颈归因于“轨迹级漂移不可知性”：在获得相同任务奖励的候选采样轨迹中，其与前序任务策略之间的KL散度存在显著差异，而这一差异与序列任务间的灾难性遗忘高度相关。受此洞察启发，我们提出了留存感知策略优化，这是一种简单而有效的RFT方法，通过轨迹级（内容截断）……来缓解遗忘。

    arXiv:2605.09640v3 Announce Type: replace-cross  Abstract: Recent studies suggest that Reinforcement Fine-Tuning (RFT) is inherently more resilient to catastrophic forgetting than Supervised Fine-Tuning (SFT). However, whether RFT (e.g., GRPO) can overcome forgetting in challenging visual continual learning settings, such as class-incremental learning (CIL) and domain-incremental learning (DIL), remains an open problem. Through a pilot study, we confirm that while RFT consistently outperforms SFT, it still suffers from non-negligible forgetting. We empirically trace this bottleneck to Trajectory-level Drift Agnosticism: among candidate rollouts achieving identical task rewards, the KL divergence from the preceding-task policy varies substantially, which strongly correlates with catastrophic forgetting across sequential tasks. Motivated by this insight, we propose Retention-aware Policy Optimization (RaPO), a simple yet effective RFT method that mitigates forgetting through trajectory-l
    
[^355]: 零样本文本转语音中度量诱导离散流匹配的动力学最优调度与矩校正

    Kinetic-Optimal Scheduling with Moment Correction for Metric-Induced Discrete Flow Matching in Zero-Shot Text-to-Speech

    [https://arxiv.org/abs/2605.09386](https://arxiv.org/abs/2605.09386)

    该论文提出GibbsTTS方法，通过动力学最优调度器和有限步矩校正，解决了度量诱导离散流匹配中启发式调度器需超参搜索和有限步进展失配两大问题，在零样本文本转语音任务上实现了最佳的自然度表现。

    

    度量诱导离散流匹配（MI-DFM）利用令牌-潜变量几何进行离散生成，但其实际应用受到两个问题的限制：需要超参数搜索的启发式调度器，以及其一阶连续时间马尔可夫链（CTMC）求解器导致的有限步进展失配。我们对这两个问题都进行了处理。首先，我们为给定的标量参数化概率路径推导出一个动力学最优调度器，并将其在MI-DFM中实例化为一种免训练的数值调度方案，该方案以近似恒定的Fisher-Rao速度遍历概率路径。其次，我们引入了一种有限步矩校正方法，在保持CTMC跳跃目标分布的同时调整跳跃概率。我们在基于编解码器的零样本文本转语音（TTS）任务上验证了所得到的方法GibbsTTS。在统一架构和大规模数据集的受控对比实验中，GibbsTTS取得了最佳的目标自然度指标，并在主观评价中更受青睐。

    arXiv:2605.09386v2 Announce Type: replace-cross  Abstract: Metric-induced discrete flow matching (MI-DFM) exploits token-latent geometry for discrete generation, but its practical use is limited by two issues: heuristic schedulers requiring hyperparameter search, and finite-step progress mismatch from its first-order continuous-time Markov chain (CTMC) solver. We address both issues. First, we derive a kinetic-optimal scheduler for prescribed scalar-parameterized probability paths, and instantiate it for MI-DFM as a training-free numerical schedule that traverses the path at approximately constant Fisher-Rao speed. Second, we introduce a finite-step moment correction that adjusts the jump probability while preserving the CTMC jump destination distribution. We validate the resulting method, GibbsTTS, on codec-based zero-shot text-to-speech (TTS). Under controlled comparisons with a unified architecture and large-scale dataset, GibbsTTS achieves the best objective naturalness and is pref
    
[^356]: RRCM：面向大语言模型推荐的排序驱动协同记忆与元记忆检索框架

    RRCM: Ranking-Driven Retrieval over Collaborative and Meta Memories for LLM Recommendation

    [https://arxiv.org/abs/2605.07129](https://arxiv.org/abs/2605.07129)

    该论文提出RRCM框架，通过排序驱动的检索与推理机制，自适应地从协同记忆和元记忆中为大语言模型推荐构建决策相关的上下文，解决固定上下文构建策略的局限与上下文窗口过载导致的细粒度证据丢失问题。

    

    大语言模型已成为推荐系统的一种有前景的新范式，具备强大的语义理解与自然语言推理能力。尽管近期取得了进展，基于大语言模型的推荐系统在从异构证据中构建决策相关上下文时仍面临两大挑战。其一，现有方法往往依赖固定的上下文构建策略：协同行为证据和物品侧元数据通常通过预定义提示词、静态检索流水线或手工设计的注入机制来融入，难以确定哪些信息对每个具体实例真正有益。其二，丰富的元数据和交互历史容易使上下文窗口不堪重负，而激进的压缩或过滤又可能丢弃对排序至关重要的细粒度证据。为应对这些挑战，我们提出了RRCM，一个在协同记忆与元记忆之上构建的、由排序驱动的检索与推理框架。

    arXiv:2605.07129v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) have emerged as a promising paradigm for recommender systems, offering strong semantic understanding and natural-language reasoning. Despite recent progress, LLM-based recommenders still face two challenges in constructing decision-relevant contexts from heterogeneous evidence. First, existing methods often rely on fixed context construction strategies: collaborative behavioral evidence and item-side metadata are typically incorporated through predefined prompts, static retrieval pipelines, or hand-crafted injection mechanisms, making it difficult to determine what information is truly beneficial for each instance. Second, rich metadata and interaction histories can easily overwhelm the context window, while aggressive compression or filtering may discard fine-grained evidence critical for ranking. To address these challenges, we propose RRCM, a ranking-driven retrieval-and-reasoning framework over 
    
[^357]: 在固定预算下最大化Rollout信息量：工具使用智能体强化学习中树搜索的次模视角

    Maximizing Rollout Informativeness under a Fixed Budget: A Submodular View of Tree Search for Tool-Use Agentic Reinforcement Learning

    [https://arxiv.org/abs/2605.05262](https://arxiv.org/abs/2605.05262)

    该论文将固定预算下的rollout信息量最大化形式化为次模优化问题，并提出基于不确定性感知上置信界（UUCB）的InfoTree树搜索框架，以提升工具使用智能体强化学习在有限预算下的训练效率。

    

    我们将固定预算下的Rollout信息量（RIFB）形式化为一个工具使用rollout集合能够注入到群体相对策略优化（GRPO）中的期望非消失策略梯度质量，并证明任何与预算无关的独立采样器都会遭受崩溃率问题，在整个有限预算区间（B·min(p,1-p)≪1）内于困难提示上保持较高水平。受这一有限预算瓶颈的启发，我们将树扩展对比最大化（覆盖发散的内部子树）形式化为一个具有(1-1/e)贪婪保证的单调次模最大化问题，并构建了不确定性感知上置信界（UUCB）作为受次模启发的经验选择器，它结合了价值利用、访问次数探索、深度归一化的动作词元熵以及成本/深度惩罚。在此基础上，我们提出了InfoTree，这是一个训练时树搜索框架，将UUCB与可学习的组件相结合（摘要在此处截断）。

    arXiv:2605.05262v2 Announce Type: replace-cross  Abstract: We formalize Rollout Informativeness under a Fixed Budget (RIFB) as the expected non-vanishing policy-gradient mass that a tool-use rollout set can inject into Group Relative Policy Optimization (GRPO), and we prove that any budget-agnostic independent sampler suffers a collapse rate that remains high on hard prompts throughout the finite-budget regime ($B\min(p,1-p)\ll 1$). Motivated by this finite-budget bottleneck, we formulate tree-expansion contrast maximization (covering divergent internal subtrees) as a monotone submodular maximization problem with a $(1-1/e)$ greedy guarantee, and construct the Uncertainty-aware Upper Confidence Bound (UUCB) as a submodular-motivated empirical selector combining value exploitation, visit-count exploration, depth-normalized action-token entropy, and cost/depth penalties. Building on this foundation, we present InfoTree, a training-time tree-search framework that couples UUCB with a learn
    
[^358]: 当错误可以带来益处时：策略梯度中不完美奖励的分类

    When Errors Can Be Beneficial: A Categorization of Imperfect Rewards for Policy Gradient

    [https://arxiv.org/abs/2604.25872](https://arxiv.org/abs/2604.25872)

    该论文从理论上对策略梯度优化中的奖励误差进行分类，揭示出不完美的代理奖励不仅可能无害，甚至可以通过防止策略停滞在真实奖励平庸的输出附近而产生益处。

    

    通过强化学习训练语言模型通常依赖于不完美的代理奖励，因为能够精确定义预期行为的真实奖励很少可用。评估代理奖励质量的标准指标，如排序准确率，将错误的奖励视为严格有害的。然而，在这项工作中，我们强调并非所有偏离真实奖励的情况都是等同的。通过理论分析哪些输出在策略梯度优化过程中吸引概率，我们根据奖励误差对真实奖励增长的影响对其进行分类。该分析表明，奖励误差虽然传统上被视为有害，但也可能是无害的，甚至是有益的——它可以防止策略停滞在真实奖励平庸的输出附近。随后，我们提出了该理论的两个实际意义。首先，对于基于人类反馈的强化学习（RLHF），我们……（原文摘要到此截断）

    arXiv:2604.25872v2 Announce Type: replace-cross  Abstract: Training language models via reinforcement learning often relies on imperfect proxy rewards, since ground truth rewards that precisely define the intended behavior are rarely available. Standard metrics for assessing the quality of proxy rewards, such as ranking accuracy, treat incorrect rewards as strictly harmful. In this work, however, we highlight that not all deviations from the ground truth are equal. By theoretically analyzing which outputs attract probability during policy gradient optimization, we categorize reward errors according to their effect on the increase in ground truth reward. The analysis establishes that reward errors, though conventionally viewed as harmful, can also be benign or even beneficial by preventing the policy from stalling around outputs with mediocre ground truth reward. We then present two practical implications of our theory. First, for reinforcement learning from human feedback (RLHF), we de
    
[^359]: 在固定展示预算下，新标签何时能改善预测？

    When Do New Labels Improve Predictions Under a Display Budget?

    [https://arxiv.org/abs/2604.23987](https://arxiv.org/abs/2604.23987)

    该研究发现在固定展示预算下，仅靠新截断值无法改善预测，虽然用192个延迟标签训练的重排序器能提升最差语言覆盖率，但其收益与使用已有训练标签相当，因此未能确立购买新标签的价值。

    

    在语言模型更新后，保形方法可以通过更长的标签列表来恢复覆盖率。我们探讨在固定展示预算下，新标签是否仍然有帮助。仅引入新的截断值是不够的：在每语言配额下，展示内容保持不变；在池化策略下，只是在语言之间移动展示槽位。我们在192个延迟标签上训练了一个重排序器，并将其与无需任何标签的原始分数池化方法进行比较。在使用冻结E5特征的MASSIVE数据集上，重排序器将平均最差语言覆盖率在两个展示槽位下提高了2.54个百分点，在四个槽位下提高了1.38个百分点。当使用已用于训练的标签进行拟合时，它分别获得2.29和1.70个百分点的提升，而延长分类器在这些标签上的训练时间会带来更多收益，因此我们未能确立购买新标签的收益。在一个持续更新的Qwen2.5-7B上、四个槽位的设置下，单次初始化的收益为0.63个百分点（同步95%置信区间为0.34至0.94），但三次初始化下仅为0.23（0.00至0.79）。在五次初始化的近似重跑中……

    arXiv:2604.23987v2 Announce Type: replace  Abstract: After a language model update, conformal methods can recover coverage with longer label lists. We ask whether new labels still help under a fixed display budget. A new cutoff is not enough: under per-language quotas it leaves the display unchanged, and under pooling it only moves slots between languages. We train a reranker on 192 delayed labels and compare it with raw pooling of scores, which needs none. On MASSIVE with frozen E5 features, it raises mean worst-language coverage by 2.54 percentage points at two slots and 1.38 at four. Fitted on labels already used for training, it gains 2.29 and 1.70 points, and training the classifier longer on them gains more, so we do not establish a benefit from buying labels. On a continually updated Qwen2.5-7B at four slots, the gain is 0.63 points (simultaneous 95% interval 0.34 to 0.94) from one initialization but 0.23 (0.00 to 0.79) over three. In an approximate rerun over five initializatio
    
[^360]: 例外中的例外：一条规则需要被读到多深？

    Exceptions to Exceptions: How Deep Must a Rule Be Read?

    [https://arxiv.org/abs/2604.23585](https://arxiv.org/abs/2604.23585)

    该论文证明：对于含嵌套例外的树状法律文本，当条件满足概率低于某临界值时，有限深度阅读的出错概率随深度指数衰减；一旦超过该临界值，任何阅读深度下都存在以固定正概率被误读的文本。

    

    法律可以包含“例外的例外”。一条条款恰好在其条件被满足且其任何例外都不适用时才适用。读者沿着一条规则的例外逐层深入到某个深度，并仅凭条件来判断最后到达的条款。如果各条件是否满足是相互独立的随机事件，那么需要阅读到多深？设这些条款在规则之下构成一棵有限树。固定每条条款的例外数量上限（至少为二）以及条件满足概率的上限（小于一）。我们证明：当该概率低于某个临界值时，错误回答的概率存在一个对所有此类文本普遍适用的界，该界随阅读深度呈指数递减；而当该概率高于临界值时，在每个深度都存在某些此类文本以至少固定的正概率被误读。该临界值源自随机树上针对正则文本的博弈，其中每个条件都具有最大概率，且位于最末层之上的每条条款都具有最大……

    arXiv:2604.23585v2 Announce Type: replace  Abstract: Laws can contain exceptions to exceptions. A provision applies exactly when its condition is met and none of its exceptions applies. A reader follows the exceptions from a rule down to some depth and judges those reached last by their conditions alone. How much must be read if conditions are met independently at random? Let the provisions form a finite tree below the rule. Fix a maximal number of exceptions per provision, at least two, and a maximal probability of a condition, below one. We show that, below a critical value of this probability, the chance of a wrong answer has a bound, common to all such texts, that decreases exponentially with depth. Above it, at every depth some such texts are read wrongly with at least a fixed positive probability. The critical value is known from games on random trees for regular texts, in which every condition has the maximal probability and every provision above the last level has the maximal n
    
[^361]: 顺序询问语言模型的最坏情况期望成本

    The Worst-Case Expected Cost of Asking Language Models in Sequence

    [https://arxiv.org/abs/2604.23577](https://arxiv.org/abs/2604.23577)

    本文在仅已知各语言模型成功率的前提下，确定了任意预先固定的顺序询问序列期望成本的精确范围，刻画了使每个序列期望成本最大的最坏失败模式（即保证成本），并证明模型排序后用已知算法即可找到保证成本最低的询问序列。

    

    若干个语言模型可以被依次询问，直到一个无误的检查接受某个答案，或者所选的序列结束。期望成本取决于各模型在同一问题上失败的重合程度，而这通常无法由它们各自的成功率所决定。我们假设这些成功率是关于成功情况的全部已知信息。每个模型具有对所有问题相同的已知正价格；如果没有任何被询问的模型解决问题，则需支付一个已知的非负损失。我们研究对所有问题预先固定、每个模型至多被询问一次且可以为空的序列。我们确定了每个序列期望成本的精确范围。有一种失败模式使每个序列达到其最高的期望成本，称为其保证成本：在该模式下，一个模型会解决所有成功率与之相等或更低的模型所能解决的每一个问题。一旦对模型进行排序，一个已知的算法即可找到保证成本最低且……的序列（摘要原文在此处截断）。

    arXiv:2604.23577v2 Announce Type: replace  Abstract: Several language models can be asked in turn until an error-free check accepts an answer or the chosen sequence ends. The expected cost depends on how often the models fail on the same question, which their separate success rates do not in general determine. We suppose that these rates are all that is known about the successes. Each model has a known positive price, the same for every question, and a known nonnegative loss is paid if no model asked solves the question. We study sequences that are fixed in advance for all questions, ask each model at most once and may be empty. We determine the exact range of the expected cost of every sequence. One pattern of failures gives every sequence its highest expected cost, called its guaranteed cost: a model solves every question that a model with an equal or lower success rate solves. Once the models are sorted, a known algorithm finds a sequence with the lowest guaranteed cost and rising s
    
[^362]: 大型模型的低秩自适应方法再探

    Low-Rank Adaptation Redux for Large Models

    [https://arxiv.org/abs/2604.21905](https://arxiv.org/abs/2604.21905)

    本文从信号处理的视角重新审视LoRA，将其与经典低秩建模工具和逆问题相联系，阐明各类LoRA变体背后的技术机制，为参数高效微调方法的选择与发展提供原则性指导。

    

    低秩自适应已成为基础模型参数高效微调（PEFT）的事实标准，能够在最小的计算和内存开销下对数十亿参数的网络进行适配。尽管LoRA在实证上取得了成功，且各种变体迅速涌现，但哪些架构选择、优化技术和部署约束应当指导实际方法的选择仍不明确。本综述从信号处理（SP）的视角重新审视LoRA，将现代适配器设计与经典的低秩建模工具和逆问题联系起来，并强调信号处理原理如何为微调方法的原则性进展提供指导。本文并非对LoRA变体进行全面枚举和实证比较，而是着重阐述支撑这些方法的技术机制，以论证其有效性。这些进展被分为三类……

    arXiv:2604.21905v2 Announce Type: replace  Abstract: Low-rank adaptation (LoRA) has emerged as the de facto standard for parameter-efficient fine-tuning (PEFT) of foundation models, enabling the adaptation of billion-parameter networks with minimal computational and memory overhead. Despite its empirical success and rapid proliferation of variants, it remains elusive which architectural choices, optimization techniques, and deployment constraints should guide practical method selection. This overview revisits LoRA through the lens of signal processing (SP), bridging modern adapter designs with classical low-rank modeling tools and inverse problems, as well as highlighting how SP principles can inform principled advances of fine-tuning approaches. Rather than providing a comprehensive enumeration and empirical comparisons of LoRA variants, emphasis is placed on the technical mechanisms underpinning these approaches to justify their effectiveness. These advances are categorized into thre
    
[^363]: 拥有相同早期随机游走返回概率的节点

    Nodes That Share Their Early Random-Walk Return Probabilities

    [https://arxiv.org/abs/2604.17324](https://arxiv.org/abs/2604.17324)

    该论文证明了在有限连通无向网络中，若两个节点（甚至可分属不同网络）的早期随机游走返回概率列表在不超过两网络节点总数减二（二部图情形下为减三或减四）的步数内一致，则二者在所有时刻的返回概率完全相同，且更短列表下二者的差异在步数与列表长度平方成正比的范围内可控制在任意给定容差之内。

    

    arXiv:2604.17324v3 公告类型： replace-cross 摘要：网络中的一个节点可以用如下概率来刻画：从该节点出发的随机游走经过一步、两步……直至某个上限步数后返回出发点的概率。我们追问，拥有完全相同概率列表的两个节点之间有什么共同之处。每个网络都是有限的、连通的、无向的，至少有两个节点，且不含自环或重复边；每一步都均匀随机地走向一个邻居；这两个节点可以位于不同的网络中。如果它们的列表在直到两网络节点总数之和减二的步数范围内都一致，那么它们的返回概率在之后的所有时刻都完全相同。如果两个网络都不含奇圈（即都是二部图），当节点总数之和为偶数时，只需在直到总数减四步的范围内一致即可；当该总数为奇数时，在直到总数减三步的范围内一致即可。对于更短的公共列表，返回概率的绝对差值在不超过与列表长度平方成正比的步数范围内，可以保持在任意给定的容差之内。

    arXiv:2604.17324v3 Announce Type: replace-cross  Abstract: A node in a network can be described by the probabilities that a random walk started there is back after one step, after two steps, and so on up to some limit. We ask what two nodes with exactly the same list have in common. Each network is finite, connected and undirected, has at least two nodes, and has no loops or repeated edges. Every step goes to a neighbor chosen uniformly at random. The two nodes may lie in different networks. If their lists agree up to two steps fewer than the combined number of nodes of both networks, their return probabilities agree at all later times. If neither network has an odd cycle, agreement up to four steps fewer than the combined number of nodes is enough when this number is even, and up to three steps fewer when it is odd. For a shorter common list, the absolute difference of the return probabilities stays within any given tolerance up to a step proportional to the square of the list length,
    
[^364]: 精于分毫，愚于像素：利用视觉对抗扰动绕过多模态智能体的价格约束

    Penny Wise, Pixel Foolish: Bypassing Price Constraints in Multimodal Agents via Visual Adversarial Perturbations

    [https://arxiv.org/abs/2604.16515](https://arxiv.org/abs/2604.16515)

    该论文首次识别出多模态智能体中的“视觉支配性幻觉”现象，并提出PriceBlind隐蔽白盒对抗攻击框架，通过语义解耦损失利用CLIP编码器的模态间隙，以不可察觉的视觉扰动覆盖文本价格证据从而绕过价格约束，在E-ShopBench上实现约80%的攻击成功率，并可迁移至GPT-4o等商业模型。

    

    多模态大语言模型（MLLMs）的迅速普及使移动智能体能够执行高风险的金融交易，但其对抗鲁棒性仍未得到充分研究。我们识别出一种称为视觉支配性幻觉（Visual Dominance Hallucination, VDH）的现象：在基于截图、受价格约束的设置中，不可察觉的视觉线索可以覆盖文本价格证据，导致智能体做出非理性决策。我们提出了PriceBlind，一个用于受控截图评估的隐蔽白盒对抗攻击框架。PriceBlind通过语义解耦损失利用基于CLIP的编码器中的模态间隙，将图像嵌入与低成本、价值相关的锚点对齐，同时保持像素级保真度。在E-ShopBench上，PriceBlind在白盒评估中达到约80%的攻击成功率（ASR）；在简化的单轮坐标选择协议下，Ensemble-DI-FGSM以约35-41%的ASR成功迁移到GPT-4o、Gemini-1.5-Pro等模型。

    arXiv:2604.16515v2 Announce Type: replace-cross  Abstract: The rapid proliferation of Multimodal Large Language Models (MLLMs) has enabled mobile agents to execute high-stakes financial transactions, but their adversarial robustness remains underexplored. We identify Visual Dominance Hallucination (VDH), where imperceptible visual cues can override textual price evidence in screenshot-based, price-constrained settings and lead agents to irrational decisions. We propose PriceBlind, a stealthy white-box adversarial attack framework for controlled screenshot-based evaluation. PriceBlind exploits the modality gap in CLIP-based encoders via a Semantic-Decoupling Loss that aligns the image embedding with low-cost, value-associated anchors while preserving pixel-level fidelity. On E-ShopBench, PriceBlind achieves around 80% ASR in white-box evaluation; under a simplified single-turn coordinate-selection protocol, Ensemble-DI-FGSM transfers with roughly 35-41% ASR across GPT-4o, Gemini-1.5-Pro
    
[^365]: RELOAD：一种面向数据库系统的稳健且高效的学习型查询优化器

    RELOAD: A Robust and Efficient Learned Query Optimizer for Database Systems

    [https://arxiv.org/abs/2604.14725](https://arxiv.org/abs/2604.14725)

    提出了一种名为RELOAD的稳健高效的学习型查询优化器，通过减少单查询性能退化和缩短训练时间，解决了现有基于强化学习的查询优化器性能不稳定、难以在生产数据库系统中部署的问题。

    

    arXiv:2604.14725v2 公告类型：replace-cross 摘要：查询优化的最新研究进展已从传统的基于规则和基于成本的技术转向机器学习驱动的方法。其中，强化学习（RL）因能够通过在查询规划上学习策略来优化长期性能而受到广泛关注。然而，现有的基于强化学习的查询优化器在单个查询层面往往表现出不稳定的性能，包括严重的性能退化，并且需要长时间的训练才能达到专家级基于成本优化器的查询计划质量。这些缺点使得学习型查询优化器难以在实践中部署，并仍然是其在生产数据库系统中被采用的主要障碍。为应对这些挑战，我们提出了RELOAD，一种稳健且高效的学习型数据库查询优化器。RELOAD专注于：(i) 稳健性，通过最小化查询级别的性能退化并确保（摘要在此处截断）

    arXiv:2604.14725v2 Announce Type: replace-cross  Abstract: Recent advances in query optimization have shifted from traditional rule-based and cost-based techniques towards machine learning-driven approaches. Among these, reinforcement learning (RL) has attracted significant attention due to its ability to optimize long-term performance by learning policies over query planning. However, existing RL-based query optimizers often exhibit unstable performance at the level of individual queries, including severe performance regressions, and require prolonged training to reach the plan quality of expert, cost-based optimizers. These shortcomings make learned query optimizers difficult to deploy in practice and remain a major barrier to their adoption in production database systems. To address these challenges, we present RELOAD, a robust and efficient learned query optimizer for database systems. RELOAD focuses on (i) robustness, by minimizing query-level performance regressions and ensuring 
    
[^366]: 学习适应：超越平稳性的上下文学习

    Learning to Adapt: In-Context Learning Beyond Stationarity

    [https://arxiv.org/abs/2604.10946](https://arxiv.org/abs/2604.10946)

    该论文首次对非平稳回归问题下的上下文学习进行了理论分析，证明了门控线性注意力（GLA）机制能够有效适应随时间变化的目标函数，并严格刻画了其相较于平稳任务设置下传统方法的优势。

    

    Transformer模型凭借其出色的实证表现，已成为众多科学与工程领域的基础技术。其成功背后的一个关键能力是上下文学习：当面对来自未见任务的简短提示时，Transformer无需任何参数更新即可进行逐token预测和下一token预测。近期的理论研究已开始揭示这一现象背后的机制，尤其是在有监督回归设置中。然而，这些分析大多假设任务分布是平稳的，从而忽略了一大类目标函数随时间变化的现实场景。在本工作中，我们通过提供非平稳回归问题下上下文学习的理论分析来填补这一空白。我们研究了门控线性注意力（GLA）机制如何适应不断演变的输入输出关系，并严格刻画了其相较于传统平稳设置的优势。

    arXiv:2604.10946v2 Announce Type: replace  Abstract: Transformer models have become foundational across a wide range of scientific and engineering domains due to their strong empirical performance. A key capability underlying their success is in-context learning (ICL): when presented with a short prompt from an unseen task, transformers can perform per-token and next-token predictions without any parameter updates. Recent theoretical efforts have begun to uncover the mechanisms behind this phenomenon, particularly in supervised regression settings. However, these analyses predominantly assume stationary task distributions, which overlook a broad class of real-world scenarios where the target function varies over time. In this work, we bridge this gap by providing a theoretical analysis of ICL under non-stationary regression problems. We study how the gated linear attention (GLA) mechanism adapts to evolving input-output relationships and rigorously characterize its advantages over stan
    
[^367]: 基于多Token预测与潜在语义增强的一致性世界模型研究

    Toward Consistent World Models with Multi-Token Prediction and Latent Semantic Enhancement

    [https://arxiv.org/abs/2604.06155](https://arxiv.org/abs/2604.06155)

    本文提出LSE-MTP方法，通过将多Token预测锚定到教师强制的隐藏状态轨迹上，解决了标准MTP因离散Token监督导致的结构性幻觉问题，从而帮助LLM学习更一致的内部世界模型。

    

    大型语言模型（LLMs）能否发展出连贯的内部世界模型仍是一个核心争论。传统的下一Token预测（NTP）仅关注单步超前的监督，而多Token预测（MTP）在学习更结构化的表示方面已展现出潜力。在本工作中，我们从理论视角分析了MTP的梯度归纳偏置，并辅以实证证据，展示了在共享未来目标和模型的显式条件下，梯度耦合如何诱导表示的收缩性。然而，我们发现标准MTP常常遭受结构性幻觉的困扰，即离散Token监督可能促使模型在潜在空间中形成违反环境约束的非法捷径。为解决这一问题，我们提出了一种新颖的方法——潜在语义增强多Token预测（LSE-MTP），该方法将预测锚定到教师强制的隐藏状态轨迹上。在合成图和曼哈顿（网格环境）实验中……（原文摘要在此处被截断）

    arXiv:2604.06155v3 Announce Type: replace-cross  Abstract: Whether Large Language Models (LLMs) develop coherent internal world models remains a core debate. While conventional Next-Token Prediction (NTP) focuses on one-step-ahead supervision, Multi-Token Prediction (MTP) has shown promise in learning more structured representations. In this work, we provide a theoretical perspective analyzing the gradient inductive bias of MTP, supported by empirical evidence, showing how gradient coupling can induce representational contractivity under a shared future target and explicit conditions on the model. However, we reveal that standard MTP often suffers from structural hallucinations, where discrete token supervision can encourage illegal shortcuts in latent space that violate environmental constraints. To address this, we propose a novel method Latent Semantic Enhancement MTP (LSE-MTP), which anchors predictions to teacher-forced hidden state trajectories. On synthetic graphs and Manhattan 
    
[^368]: 方向可微泛函的经验似然

    Empirical Likelihood for Directionally Differentiable Functionals

    [https://arxiv.org/abs/2603.27743](https://arxiv.org/abs/2603.27743)

    本文为均值的 Hadamard 方向可微泛函（包括最大值、最小值、中位数等非光滑被估量）发展了校准经验似然推断方法，并借助分布鲁棒优化的分析工具证明，校准取决于均值在不改变被估量一阶近似方向上的移动方向。

    

    经验似然是一种颇具吸引力的统计推断方法，它让数据自行决定置信区域的形状，并且尊重自然的参数边界。然而，其标准校准要求被估量是光滑的，而这通常与原始推断任务一样困难。例如，当多个策略并列（打平）时，最优可用策略的价值关于各策略的价值并不光滑，而当复杂策略相对简单策略仅有微小改进时，这种并列情况很难被排除。我们针对均值的广义 Hadamard 方向可微函数发展了经过校准的经验似然方法，既涵盖光滑的被估量，也涵盖诸如最大值、最小值和中位数等非光滑的被估量。应用来自分布鲁棒优化文献的分析工具，我们证明校准取决于均值在不改变被估量一阶近似的方向上的移动方向。

    arXiv:2603.27743v2 Announce Type: replace-cross  Abstract: Empirical likelihood is an attractive approach for inference that lets the data determine the shape of a confidence region and respects natural parameter boundaries. However, its standard calibration requires a smooth estimand, which is typically at least as hard as the original inferential task. For example, the value of the best available policy is not smooth in the policy values when several policies tie, and a tie is difficult to rule out when a complex policy offers only modest gains over a simple one. We develop calibrated empirical likelihood methods for general Hadamard directionally differentiable functions of a mean, covering smooth estimands as well as nonsmooth ones such as maxima, minima, and medians. Applying analytic devices from the distributionally robust optimization literature, we show that calibration depends on the directions in which the mean can move without changing the estimand to first order. For smoot
    
[^369]: ProReFF：作为机器人搜索概率引导的相对特征场

    ProReFF: Relative Feature Fields as Probabilistic Guidance for Robotic Search

    [https://arxiv.org/abs/2603.08544](https://arxiv.org/abs/2603.08544)

    提出 ProReFF 特征场模型，无需标注数据即可从无标注观测中隐式学习物体共现关系，并以此作为概率引导来指导机器人基于边界的物体搜索。

    

    物体共现关系是在陌生环境中成功且高效寻找物体的关键线索。通常，人们会在厨房里寻找杯子，并将冰箱视为身处厨房的证据。这类先验知识也已被应用于人工智能体中，但它们通常是从显式标注的数据中学习，或通过查询语言模型获得。这些关系是否能够仅从无标注观测中隐式学习得到，目前仍不清楚。在本工作中，我们通过提出 ProReFF 来研究这一问题——这是一个特征场模型，经训练用于预测从预训练视觉-语言模型获得的特征的相对分布。对于下游的物体搜索任务，我们将 ProReFF 集成进来，以引导基于边界的物体搜索策略。我们在留出的场景上评估了 ProReFF 的预测能力，发现学习到的数据消歧可以改善预测，但并不总是能一致地提升搜索效果。

    arXiv:2603.08544v2 Announce Type: replace-cross  Abstract: Object co-occurrences provide a key cue for finding objects successfully and efficiently in unfamiliar environments. Typically, one looks for cups in kitchens and views fridges as evidence of being in a kitchen. Such priors have also been exploited in artificial agents, but they are typically learned from explicitly labeled data or queried from language models. It is still unclear whether these relations can be learned implicitly from unlabeled observations alone. In this work, we study this problem by proposing ProReFF, a feature field model trained to predict relative distributions of features obtained from pre-trained vision-language models. For the downstream object search task, we integrate ProReFF to guide a frontier-based object search strategy. We evaluate ProReFF for its predictive power on held-out scenes and find that learned data disambiguation can improve predictions but does not consistently benefit search. Evalua
    
[^370]: 模式寻求邂逅均值寻求：快速长视频生成

    Mode Seeking meets Mean Seeking for Fast Long Video Generation

    [https://arxiv.org/abs/2602.24289](https://arxiv.org/abs/2602.24289)

    提出一种“模式寻求+均值寻求”的训练范式，通过解耦扩散Transformer将捕捉长程叙事结构的全局流匹配头与对齐短视频教师模型真实性的局部分布匹配头相结合，从而从稀缺的长视频数据中快速生成兼具长期连贯性与局部真实感的分钟级视频。

    

    将视频生成从几秒钟扩展到几分钟面临一个关键瓶颈：虽然短视频数据丰富且保真度高，但连贯的长视频数据稀缺且局限于狭窄的领域。为解决这一问题，我们提出了一种“模式寻求邂逅均值寻求”的训练范式，基于解耦扩散Transformer的统一表示，将局部保真度与长期连贯性解耦。我们的方法采用一个通过在长视频上进行监督学习训练的全局流匹配头来捕捉叙事结构，同时利用一个局部分布匹配头，通过模式寻求的反向KL散度将滑动窗口与冻结的短视频教师模型对齐。这一策略使得能够合成分钟级时长的视频，通过监督流匹配从有限的长视频中学习长程连贯性与运动，同时通过将每个滑动窗口片段与教师模型对齐来继承局部真实性。

    arXiv:2602.24289v3 Announce Type: replace-cross  Abstract: Scaling video generation from seconds to minutes faces a critical bottleneck: while short-video data is abundant and high-fidelity, coherent long-form data is scarce and limited to narrow domains. To address this, we propose a training paradigm where Mode Seeking meets Mean Seeking, decoupling local fidelity from long-term coherence based on a unified representation via a Decoupled Diffusion Transformer. Our approach utilizes a global Flow Matching head trained via supervised learning on long videos to capture narrative structure, while simultaneously employing a local Distribution Matching head that aligns sliding windows to a frozen short-video teacher via a mode-seeking reverse-KL divergence. This strategy enables the synthesis of minute-scale videos that learns long-range coherence and motions from limited long videos via supervised flow matching, while inheriting local realism by aligning every sliding-window segment of th
    
[^371]: 使用深度集成图神经网络在射电阵列中重建宇宙线方向和能量

    Reconstruction of cosmic-ray direction and energy in radio arrays using deep ensemble graph neural networks

    [https://arxiv.org/abs/2602.23321](https://arxiv.org/abs/2602.23321)

    该论文提出一种将物理知识融入深度集成图神经网络的方法，从地面射电阵列的电压数据中重建超高能宇宙线的方向和能量，在真实噪声条件下实现了0.092度的角分辨率和16.4%的能量分辨率，并通过不确定性估计提供置信区间。

    

    利用先进的机器学习技术，我们开发了一种方法，可以从超高能宇宙线在地面射电探测器阵列上感应产生的电压波形中重建其到达方向和能量。在我们的方法中，被触发的天线被表示为图结构，作为图神经网络（GNN）的输入。通过在GNN架构和输入数据中融入物理知识，与完全数据驱动的方法相比，我们提高了精度并减少了所需的训练集规模。该方法在具有真实噪声条件的模拟数据上实现了0.092度的角分辨率和16.4%的电磁能量重建分辨率。我们还采用不确定性估计方法来提高预测的可靠性，量化GNN输出的置信度，并为方向和能量提供置信区间。

    arXiv:2602.23321v2 Announce Type: replace-cross  Abstract: Using advanced machine learning techniques, we developed a method to reconstruct the arrival direction and energy of ultra-high-energy cosmic rays from the voltage traces they induce on ground-based radio detector arrays.   In our approach, triggered antennas are represented as a graph structure, which serves as input for a graph neural network (GNN). By incorporating physical knowledge into both the GNN architecture and the input data, we improve the precision and reduce the required size of the training set with respect to a fully data-driven approach. This method achieves an angular resolution of 0.092 degrees and an electromagnetic energy reconstruction resolution of 16.4% on simulated data with realistic noise conditions.   We also employ uncertainty estimation methods to enhance the reliability of our predictions, quantifying the confidence of the GNN's outputs and providing confidence intervals for both direction and ene
    
[^372]: 在线可实现回归及其在ReLU网络中的应用

    Online Realizable Regression and Applications for ReLU Networks

    [https://arxiv.org/abs/2602.19172](https://arxiv.org/abs/2602.19172)

    本文提出一种通用的势函数方法，用仅依赖假设类覆盖数的Dudley型熵积分为刻画对抗模型下可实现在线回归极小极大累积损失的缩放Littlestone/在线维度提供上界，并应用于ReLU网络。

    

    可实现在线回归的行为可能与在线分类有很大不同。即使没有任何间隔或随机性假设，在类度量损失下，可实现性也可能保证与时间范围无关的（有限的）累积损失，即便对应的分类问题的错误次数界限是无穷的。我们在对抗模型下研究满足近似三角不等式（近似伪度量）的损失下的可实现在线回归。Attias等人最近的工作表明，极小极大可实现累积损失由缩放的Littlestone/在线维度 $\mathbb{D}_{\mathrm{onl}}$ 刻画，但这一量往往难以分析。我们的主要技术贡献是一种通用的势函数方法，它通过一个具体的Dudley型熵积分为 $\mathbb{D}_{\mathrm{onl}}$ 提供上界，该积分仅依赖于假设类在诱导的上确界损失下的覆盖数。我们定义了一个熵势……

    arXiv:2602.19172v3 Announce Type: replace  Abstract: Realizable online regression can behave very differently from online classification. Even without any margin or stochastic assumptions, realizability may enforce horizon-free (finite) cumulative loss under metric-like losses, even when the analogous classification problem has an infinite mistake bound. We study realizable online regression in the adversarial model under losses that satisfy an approximate triangle inequality (approximate pseudo-metrics). Recent work of Attias et al. shows that the minimax realizable cumulative loss is characterized by the scaled Littlestone/online dimension $\mathbb{D}_{\mathrm{onl}}$, but this quantity can be difficult to analyze.   Our main technical contribution is a generic potential method that upper bounds $\mathbb{D}_{\mathrm{onl}}$ by a concrete Dudley-type entropy integral that depends only on covering numbers of the hypothesis class under the induced sup loss. We define an entropy potential 
    
[^373]: 冒号并非原因：OLMoE中的校准文本格式化与专家剪枝

    The Colon Is Not the Cause: Calibration Text Formatting and Expert Pruning in OLMoE

    [https://arxiv.org/abs/2602.17798](https://arxiv.org/abs/2602.17798)

    研究发现校准文本的格式清理会导致OLMoE专家剪枝后准确率大幅下降，虽然末尾冒号处的原始文本专家可挽回大部分损失，但冒号本身并非准确率损失的原因。

    

    移除语言模型的部分组件会使其变小，但移除错误的部分会使模型在某些任务上表现变差。在混合专家模型中，一段文本样本决定哪些被称为“专家”的部分被剪枝。清理该文本的格式是常规操作，看似无害，但它却能决定有多少准确率得以保留。在剪除OLMoE四分之一的专家后，当使用原始WikiText文本时，ARC-Easy准确率从74.92%降至68.60%，而当相同的文章经过清理后，准确率降至57.83%。在因清理而损失的10.77个百分点中，如果仅在提示词的最后一个冒号处使用原始文本的专家，可以挽回9.68个百分点。冒号是显而易见的嫌疑对象，因为只有清理后的文本才包含这种形式的冒号，但它并不是原因。仅纠正冒号不会改变1,024个剪枝决策中的任何一个，而其他编辑则复现了这一损失。仅在冒号处加回两个专家即可挽回6.86个百分点。这一损失在多篇文章样本、第二种排序规则和三[原文在此处截断]

    arXiv:2602.17798v2 Announce Type: replace  Abstract: Removing parts of a language model makes it smaller, but removing the wrong parts makes it worse at some tasks. In a mixture-of-experts model, a sample of text decides which parts, called experts, to prune. Cleaning that text's formatting is routine and looks harmless, yet it can decide how much accuracy survives. With a quarter of OLMoE's experts pruned, ARC-Easy accuracy falls from 74.92% to 68.60% when the text is raw WikiText, and to 57.83% when the same articles are cleaned. Of the 10.77 points lost to cleaning, 9.68 return if we use the raw text's experts only at the prompt's final colon. The colon is the obvious suspect, since only the clean text contains it in this form, but it is not the cause. Correcting colons alone changes none of 1,024 pruning decisions where the other edits reproduce the loss. Two experts added back at the colon recover 6.86 points. The loss recurs across article samples, a second ranking rule and three
    
[^374]: 基于神经拟设的配置-性能缩放定律

    Configuration-to-Performance Scaling Law with Neural Ansatz

    [https://arxiv.org/abs/2602.10300](https://arxiv.org/abs/2602.10300)

    该论文提出用大语言模型参数化的神经配置-性能缩放定律（NCPL），直接从完整训练配置预测预训练损失，摆脱了传统缩放定律要求超参数最优选择的假设，从而在更广泛的超参数空间中实现准确的性能预测和更简便的大规模调优。

    

    研究人员通常构建缩放定律来预测更大模型规模N和数据规模D的昂贵大规模训练运行的性能。这些定律假设其他训练超参数已被最优选择，而这可能需要大量精力，且在某些情况下由于外部硬件限制而无法实现。为了提高在更广泛超参数集合上的可预测性，并实现大规模下更简便的调优，我们提出学习一个配置到性能缩放定律（CPL）：即从完整训练配置到训练性能的映射。由于没有简单的函数形式能够表达这一映射，我们使用大语言模型（LLM）对其进行参数化，并利用来自多个来源的多样化开源预训练日志进行拟合，从而得到神经配置到性能缩放定律（NCPL）。NCPL能够准确预测训练配置如何影响最终预训练损失，取得了17.5%和46.1%的……

    arXiv:2602.10300v2 Announce Type: replace  Abstract: Researchers build scaling laws to forecast the training performance of expensive large-scale runs with larger model size N and data size D. These laws assume that other training hyperparameters are optimally chosen, which can require significant effort and, in some cases, be impossible due to external hardware constraints. To improve predictability across a broader set of hyperparameters and enable simpler tuning at scale, we propose learning a Configuration-to-Performance Scaling Law (CPL): a mapping from the full training configuration to training performance. Because no simple functional form can express this mapping, we parameterize it with a large language model (LLM), and fit it with diverse open-source pretraining logs across multiple sources, yielding a Neural Configuration-to-Performance Scaling Law (NCPL). NCPL accurately predicts how training configurations influence the final pretraining loss, achieving 17.5% and 46.1% lo
    
[^375]: 熵门控选择性策略优化：面向大语言模型混合训练的Token级梯度分配

    Entropy-Gated Selective Policy Optimization:Token-Level Gradient Allocation for Hybrid Training of Large Language Models

    [https://arxiv.org/abs/2602.03309](https://arxiv.org/abs/2602.03309)

    EG-SPO提出三阶段混合训练框架，通过token级预测熵门控机制，将高熵token分配给完整PPO更新以鼓励探索、将低熵token分配给stop-gradient衰减PPO以降低方差并保留知识，实现了大语言模型训练中比样本级混合更细粒度的梯度分配。

    

    大型语言模型的混合训练方法将专家示范数据上的监督微调（SFT）与模型自身生成的rollout上的强化学习（RL）相结合，通常在样本粒度上进行混合。我们提出了熵门控选择性策略优化（EG-SPO），这是一个三阶段框架，将样本级混合扩展至token级梯度调制。阶段1（SFT专家学习）使用专家示范数据并通过纯SFT损失建立可靠的预热策略。阶段2（RL Rollout生成）从当前策略生成模型rollout并计算每个token的预测熵。阶段3（EG-SPO核心机制）应用熵门控梯度分配：预测熵模块将高熵token路由至完整的PPO更新（以鼓励探索），将低熵token路由至带stop-gradient的φ衰减PPO（以降低方差、保留知识）。关键在于，两个分支都引入了优势函数A…（摘要在此处截断）

    arXiv:2602.03309v2 Announce Type: replace-cross  Abstract: Hybrid training methods for large language models combine supervised fine-tuning (SFT) on expert demonstrations with reinforcement learning (RL) on model rollouts, typically at sample granularity. We propose Entropy-Gated Selective Policy Optimization (EG-SPO), a three-stage framework that extends sample-level mixing with token-level gradient modulation. Stage 1 (SFT Expert Learning) establishes a reliable warm-up policy using expert demonstrations with pure SFT loss. Stage 2 (RL Rollout Generation) generates model rollouts from the current policy and computes per-token predictive entropy. Stage 3 (EG-SPO Main Mechanism) applies entropy-gated gradient allocation: a Predictive Entropy Module routes high-entropy tokens to full PPO updates (encouraging exploration) and low-entropy tokens to stop-gradient $\phi$-attenuated PPO (reducing variance, preserving knowledge). Critically, both branches incorporate the advantage function $A
    
[^376]: TinyTorch：从第一性原理构建机器学习系统

    TinyTorch: Building Machine Learning Systems from First Principles

    [https://arxiv.org/abs/2601.19107](https://arxiv.org/abs/2601.19107)

    TinyTorch是一个包含20个模块的教学课程，让学生用Python和NumPy亲手构建类PyTorch的深度学习框架，通过渐进式学习前向计算与梯度、从始至终关注内存等系统问题，弥合机器学习算法与系统知识之间的脱节。

    

    学生通常只学习机器学习算法，却不了解执行这些算法的系统。由于这种算法与系统之间的脱节，一个能够训练模型的学生可能无法说出模型的内存去了哪里、为什么注意力机制计算代价高昂、或者优化器究竟存储了什么。TinyTorch是一个包含20个模块的课程体系，通过基于实现的系统教学法来弥合这一脱节。学生使用Python和NumPy，构建一个以PyTorch为蓝本的可运行框架。他们亲手编写每个模块的关键部分——从张量到Transformer及其优化——并阅读其余代码。我们开发了一个能力矩阵来确定课程应教授的内容，教师也可用它来审视其他课程。通过渐进式披露的设计，学生先学习前向计算，之后再学习其梯度，而无需修改他们已完成的层代码。通过系统优先的整合方式，学生从第一个模块开始就必须考虑内存问题。

    arXiv:2601.19107v3 Announce Type: replace  Abstract: Students often learn machine learning algorithms without learning about the systems that execute them. Because of this algorithm-systems divide, a student who can train a model may be unable to say where its memory goes, why attention becomes expensive, or what an optimizer stores. TinyTorch is a 20-module curriculum that addresses the divide through implementation-based systems pedagogy. Using Python and NumPy, students build a working framework modeled on PyTorch. They write key parts of each module, from tensors to transformers and their optimization, and read the rest. We developed a competency matrix to decide what the curriculum should teach, and instructors can use it to examine other courses. Through progressive disclosure, students learn the forward computation first and its gradients later, without changing the layers they have finished. Through systems-first integration, they account for memory from the first module. They 
    
[^377]: 无收缩的深度：最小循环Transformer中可靠的归纳头学习

    Depth Without Contraction: Reliable Induction-Head Learning in Minimal Looped Transformers

    [https://arxiv.org/abs/2601.09588](https://arxiv.org/abs/2601.09588)

    循环Transformer追求收缩映射会从几何上抹除输入信息，本文提出以包含动能、势能与熵项的自由能目标替代收缩条件，从而在最小循环Transformer中可靠地学习归纳头。

    

    循环Transformer将一个注意力块多次应用于其自身的潜在状态。对这类循环的分析通常关注该块何时是压缩映射，因为这能保证收敛到唯一的不动点。我们认为，对于一个旨在进行计算的循环——其输入仅在第一步进入——均匀收缩是错误的目标。我们为单个注意力块推导了一个状态相关的敏感度上界，其右侧分解为一个权重项和一个Tsallis熵项，并证明该熵项存在一个任何注意力模式或温度都无法消除的下限。我们证明在循环中强制收缩会在几何上抹除输入，并且即使注意力本身收缩，残差路径也会阻碍收缩的实现。作为收缩的替代，我们提出了一个自由能目标，在任务损失之上加入动能、势能和熵项，并推导出四个可证伪的预测，我们在归纳头任务上对这些预测进行了测试。

    arXiv:2601.09588v3 Announce Type: replace  Abstract: A looped transformer applies one attention block to its own latent state many times. Analyses of such loops usually ask when the block is a contraction, which guarantees convergence to a unique fixed point. We argue that for a loop meant to compute, with its input entering only at the first step, uniform contraction is the wrong target. We derive a state-dependent sensitivity bound for one attention block whose right-hand side splits into a weight term and a Tsallis-entropy term, and show that the entropy term has a floor that no attention pattern or temperature removes. We show that enforcing contraction in a loop erases the input geometrically, and that the residual pathway obstructs contraction even when attention alone contracts. In place of contraction we propose a free-energy objective that adds kinetic, potential and entropy terms to the task loss, and derive four falsifiable predictions, which we test on the induction-head ta
    
[^378]: 基于选择策略的人形机器人协同操作

    Coordinated Humanoid Manipulation with Choice Policies

    [https://arxiv.org/abs/2512.25072](https://arxiv.org/abs/2512.25072)

    该论文提出了结合模块化遥操作接口与“选择策略”（Choice Policy）模仿学习框架的人形机器人全身协调系统，通过生成并评分多个候选动作实现快速推理与多模态行为建模，并在洗碗机装载和擦白板等真实任务上验证了有效性。

    

    人形机器人在以人为中心的环境中工作具有巨大前景，但实现头部、双手和双腿之间鲁棒的全身协调仍然是一项重大挑战。我们提出了一套将模块化遥操作接口与可扩展学习框架相结合的系统来解决这一问题。我们的遥操作设计将人形机器人控制分解为直观的子模块，包括手眼协调、抓取基元、手臂末端执行器跟踪和移动控制。这种模块化设计使我们能够高效地收集高质量的演示数据。在此基础上，我们引入了Choice Policy（选择策略），这是一种模仿学习方法，它生成多个候选动作并学习对它们进行评分。这种架构既能实现快速推理，又能有效建模多模态行为。我们在两个真实世界任务上验证了我们的方法：洗碗机装载以及用于擦白板的全身移动操作。实验……

    arXiv:2512.25072v2 Announce Type: replace-cross  Abstract: Humanoid robots hold great promise for operating in human-centric environments, yet achieving robust whole-body coordination across the head, hands, and legs remains a major challenge. We present a system that combines a modular teleoperation interface with a scalable learning framework to address this problem. Our teleoperation design decomposes humanoid control into intuitive submodules, which include hand-eye coordination, grasp primitives, arm end-effector tracking, and locomotion. This modularity allows us to collect high-quality demonstrations efficiently. Building on this, we introduce Choice Policy, an imitation learning approach that generates multiple candidate actions and learns to score them. This architecture enables both fast inference and effective modeling of multimodal behaviors. We validate our approach on two real-world tasks: dishwasher loading and whole-body loco-manipulation for whiteboard wiping. Experime
    
[^379]: DIVER-1：面向可迁移表征的颅内脑电图基础模型扩展

    DIVER-1: Scaling Intracranial EEG Foundation Models for Transferable Representations

    [https://arxiv.org/abs/2512.19097](https://arxiv.org/abs/2512.19097)

    DIVER-1是一个自监督颅内脑电图基础模型，通过任意变量电极-时间注意力等创新设计适应不固定的电极配置，在约54倍于BrainTreeBank的大规模多中心数据上预训练，并在认知解码和癫痫检测基准上超越了先前模型。

    

    颅内脑电图（iEEG）能够直接记录人类神经活动的毫秒级信号，但由于电极布局、解剖覆盖范围、参考方案和记录条件在不同患者和中心之间存在差异，可复用的表征学习十分困难。我们提出了DIVER-1，一个面向可变输入记录的自监督iEEG基础模型，它结合了任意变量电极-时间注意力、时空重采样、输入条件化位置嵌入以及多域掩码重建，无需假设固定的电极排布。我们在5,310小时的ECoG和SEEG数据上预训练了两个变体——DIVER-1-0.1s和DIVER-1-1s，共计35.2万通道小时，约为基于BrainTreeBank预训练数据量的54倍。我们在两个保留基准上评估DIVER-1：用于自然认知解码的Neuroprobe和用于癫痫发作检测的MAYO。在考虑数据泄漏的Neuroprobe基准上，DIVER-1-0.1s优于先前评估的iE

    arXiv:2512.19097v4 Announce Type: replace-cross  Abstract: Intracranial EEG (iEEG) provides direct, millisecond-scale recordings of human neural activity, but reusable representation learning is difficult because electrode layouts, anatomical coverage, referencing schemes, and recording conditions vary across patients and centers. We introduce DIVER-1, a self-supervised iEEG foundation model for variable-input recordings that combines any-variate electrode-time attention, spatio-temporal resampling, input-conditioned positional embeddings, and multi-domain masked reconstruction without assuming a fixed electrode montage. We pretrain two variants, DIVER-1-0.1s and DIVER-1-1s, on 5,310 hours of ECoG and SEEG spanning 352k channel-hours, roughly 54x the BrainTreeBank-based pretraining volume. We evaluate DIVER-1 on two held-out benchmarks: Neuroprobe for naturalistic cognitive decoding and MAYO for seizure detection. On leakage-aware Neuroprobe, DIVER-1-0.1s outperforms prior evaluated iE
    
[^380]: FOS：一个用于科学跨学科链接预测的大规模时序图基准

    FOS: A Large-Scale Temporal Graph Benchmark for Scientific Interdisciplinary Link Prediction

    [https://arxiv.org/abs/2511.18631](https://arxiv.org/abs/2511.18631)

    该论文构建了FOS基准，基于1827-2024年间65,027个研究子领域的共现数据重建大规模时序图，将新兴跨学科研究方向的预测形式化为强调“首次连接”的时序链接预测任务，并系统评估了现有最先进的时序图模型。

    

    跨学科的科学突破大多出人意料地涌现，而预测新兴研究领域的形成仍然是一项重大挑战。我们提出了FOS（Future Of Science，科学的未来），一个全面的时间感知图基准，它重建了1827年至2024年间65,027个研究子领域（涵盖19个通用大类领域）的年度共现图。在这些图中，边表示两个领域在同一篇出版物中的共现，并以相应的出版年份作为时间戳。节点通过语义嵌入进行增强，边则由时间与拓扑描述符来刻画。我们将新领域对之间链接的形成预测形式化为一个时序链接预测任务，并特别强调那些标志着开创性跨学科方向的“首次”连接。通过大量实验，我们在多种负采样策略下评估了一系列最先进的时序图架构。

    arXiv:2511.18631v2 Announce Type: replace  Abstract: Interdisciplinary scientific breakthroughs mostly emerge unexpectedly, and forecasting the formation of novel research fields remains a major challenge. We introduce FOS (Future Of Science), a comprehensive time-aware graph-based benchmark that reconstructs annual co-occurrence graphs of 65,027 research sub-fields (spanning 19 general domains) over the period 1827-2024. In these graphs, edges denote the co-occurrence of two fields in a single publication and are timestamped with the corresponding publication year. Nodes are enriched with semantic embeddings, and edges are characterized by temporal and topological descriptors. We formulate the prediction of new field-pair linkages as a temporal link-prediction task, emphasizing the "first-time" connections that signify pioneering interdisciplinary directions. Through extensive experiments, we evaluate a suite of state-of-the-art temporal graph architectures under multiple negative-sam
    
[^381]: 基于二阶代理损失的在线AUC优化

    Online AUC Optimization Based on Second-order Surrogate Loss

    [https://arxiv.org/abs/2510.21202](https://arxiv.org/abs/2510.21202)

    本文提出基于二阶代理损失的在线AUC最大化算法OAUC-M，通过利用比较样本的经验均值和协方差为聚合成对铰链损失构建单一代理上界，只需与数据流长度无关的O(p²)内存即可实现O(ln T)的遗憾界。

    

    受试者工作特征曲线下面积（AUC）被广泛用于评估不平衡数据上的分类器。由于成对的0-1 AUC损失是非凸且不连续的，直接在线优化十分困难，而针对历史样本评估成对代理损失的方法可能需要随数据流增长的内存。我们从成对铰链损失中推导出一个二阶代理损失，并将其用于在线AUC最大化算法。与分别替换每个成对0-1损失项然后聚合所得逐样本代理损失的传统方法不同，我们的方法利用比较样本的经验均值和协方差，为聚合的成对铰链损失构建单一的代理上界。由此得到的线性算法OAUC-M仅需与数据流长度无关的O(p²)模型状态内存，并具有O(ln T)的遗憾界。

    arXiv:2510.21202v2 Announce Type: replace  Abstract: The area under the receiver operating characteristic curve (AUC) is widely used to evaluate classifiers on imbalanced data. Direct online optimization is difficult because the pairwise \rev{0-1} AUC loss is nonconvex and discontinuous, while methods that evaluate pairwise surrogate losses against historical examples may require memory that grows with the stream. We derive a second-order surrogate from the pairwise hinge loss and use it in an online AUC maximization algorithm. Unlike conventional approaches that replace each pairwise \rev{0-1} loss term separately and then aggregate the resulting instance-wise surrogates, our approach constructs a single surrogate upper bound for the aggregated pairwise hinge loss using the empirical mean and covariance of the comparison examples. The resulting linear algorithm, OAUC-M, uses $\mathcal{O}(p^2)$ model-state memory independent of the stream length and has an $\mathcal{O}(\ln T)$ regret b
    
[^382]: 数据可靠性评分

    Data Reliability Scoring

    [https://arxiv.org/abs/2510.17085](https://arxiv.org/abs/2510.17085)

    提出了一种无需真实数据即可为数据集进行可靠性评分的 Gram 行列式评分方法，该方法具有实验无关性，即无论依赖何种统计实验结果都能给出一致的可靠性排名。

    

    如何在没有真实值的情况下评估数据集的可靠性？我们提出了一个针对来自潜在策略性来源的数据集进行可靠性评分的问题。真实数据是不可观测的，但我们能观察到依赖于这些真实数据的某个未知统计实验的结果。为了对可靠性进行基准衡量，我们定义了基于真实值的排序，用以刻画所报告数据偏离真实值的程度。随后，我们提出了 Gram 行列式评分，该评分衡量由描述观测数据与实验结果经验分布的向量所张成的体积。我们证明该评分保持了若干基于真实值的可靠性排序，并且在缩放意义下唯一地保证：无论依赖何种实验，数据集的可靠性排名都保持一致——我们将这一性质称为“实验无关性”（experiment agnosticism）。我们通过合成数据和就业数据对 Gram 行列式评分进行了展示，并在合成嵌入和 CIFAR-10 数据上对其进行了考察（摘要在此处截断）。

    arXiv:2510.17085v3 Announce Type: replace  Abstract: How can we assess the reliability of a dataset without access to ground truth? We introduce the problem of reliability scoring for datasets collected from potentially strategic sources. The true data are unobserved, but we see outcomes of an unknown statistical experiment that depends on them. To benchmark reliability, we define ground-truth-based orderings that capture how much reported data deviate from the truth. We then propose the Gram determinant score, which measures the volume spanned by vectors describing the empirical distribution of the observed data and experiment outcomes. We show that this score preserves several ground-truth-based reliability orderings and, uniquely up to scaling, yields the same reliability ranking of datasets regardless of the experiment -- a property we term experiment agnosticism. Synthetic and employment data illustrate the Gram determinant score. On synthetic embeddings and CIFAR-10, we examine a
    
[^383]: 基于物理信息神经算子的预测控制用于湍流减阻

    Physics-informed Neural-operator Predictive Control for Drag Reduction in Turbulent Flows

    [https://arxiv.org/abs/2510.03360](https://arxiv.org/abs/2510.03360)

    提出基于物理信息神经算子（PINO）的模型强化学习预测控制框架，在雷诺数15000的湍流中实现39%的减阻，性能超越以往流体控制方法32%以上。

    

    由于需要对湍流流体动力学进行昂贵的数值模拟，从数值上评估湍流控制对壁面摩擦的效果是一个重大挑战。为此，我们提出了一种用于湍流建模与控制的高效深度强化学习（RL）框架。这是一种基于模型的预测控制（PC）强化学习方法，其中湍流控制的策略模型和观测模型均使用物理信息神经算子（PINO）进行联合学习，该算子具有离散化不变性，并能准确捕捉湍流中的精细尺度。我们的 PINO-PC 在各种具有挑战性的场景中优于先前的无模型强化学习方法，包括高雷诺数流场以及训练期间未见过的流场。我们发现，PINO-PC 在体速度雷诺数为 15,000 的条件下实现了 39.0% 的减阻效果，比以往的流体控制方法高出 32% 以上。

    arXiv:2510.03360v2 Announce Type: replace-cross  Abstract: Assessing turbulence control effects for wall friction numerically is a significant challenge since it requires expensive simulations of turbulent fluid dynamics. We instead propose an efficient deep reinforcement learning (RL) framework for modeling and control of turbulent flows. It is model-based RL for predictive control (PC), where both the policy and the observer models for turbulence control are learned jointly using Physics Informed Neural Operators (PINO), which are discretization invariant and can capture fine scales in turbulent flows accurately. Our PINO-PC outperforms prior model-free reinforcement learning methods in various challenging scenarios where the flows are of high Reynolds numbers and unseen, i.e., not provided during model training. We find that PINO-PC achieves a drag reduction of 39.0\% under a bulk-velocity Reynolds number of 15,000, outperforming previous fluid control methods by more than 32\%.
    
[^384]: 多试次源分离的监督随机梯度算法

    Supervised Stochastic Gradient Algorithms for Multi-Trial Source Separation

    [https://arxiv.org/abs/2508.20618](https://arxiv.org/abs/2508.20618)

    该论文提出SISR算法，一种可联合优化统计独立性与监督标签预测的随机源分离方法，在脑电运动想象数据解码中达到与CSP+LDA基线相当的准确率，同时具备更好的可解释性。

    

    从混合观测中恢复源信号是信号处理和时间序列分析中的一个基本逆问题。将这些技术与源独立性约束和监督标签相结合仍然困难重重，通常需要对监督目标施加限制性假设或修改底层源分离更新规则。在此，我们提出了SISR（监督独立源恢复），这是一种随机源分离算法，可联合优化统计独立性和对监督行为或任务标签的预测。以解码神经信号作为该问题的典型示例，我们将SISR应用于脑电图（EEG）运动想象数据，在展示该模型可解释性优势的同时，实现了与标准线性解码基线CSP+LDA相当的解码准确率。

    arXiv:2508.20618v2 Announce Type: replace  Abstract: Recovering sources from mixed observations is a fundamental inverse problem in signal processing and time series analysis. Tailoring these techniques with constraints of source independence and supervision labels remains difficult, often requiring restrictive assumptions on the supervised objective or modification of the underlying source-separation update. Here, we introduce SISR (Supervised Independent Source Recovery), a stochastic source separation algorithm that jointly optimizes for statistical independence and prediction of a supervised behavioral or task label. With decoding neural signals as a prime example of this problem, we apply SISR to electroencephalography (EEG) motor-imagery data, showcasing this model's explainability advantage while achieving decoding accuracy competitive with CSP+LDA, the standard linear decoding baseline.
    
[^385]: LENS：利用中间层答案概率在多个语言模型中进行选择

    LENS: Choosing Among Language Models with Intermediate-Layer Answer Probabilities

    [https://arxiv.org/abs/2507.23167](https://arxiv.org/abs/2507.23167)

    LENS 方法通过在语言模型中间层的答案概率上拟合线性分类器来从多个模型中选择最佳答案，虽然相比仅用最终层分布有小幅提升，但并未可靠地超越简单的概率平均或最强的单一模型。

    

    LENS 通过为每个语言模型拟合一个基于跨层 logit-lens 答案概率的线性分类器，来估计其最终答案是否正确，从而在多个语言模型给出的答案中进行选择。作者测试了中间层信息是否有助于在三个模型和四个二元推理任务上进行模型选择。使用 Adam 训练时，LENS 达到了 79.58% 的平均准确率，而将最终分布每次读取重复一次则达到了 80.00%。在探索性的正则化拟合中，使用所有层的分布得分为 79.50%，而仅使用最终分布为 78.05%，增益主要体现在 ProofWriter 任务上。跨层跟踪所选标签的概率得分为 80.35%，而仅使用其匹配的最终概率为 79.15%。然而，其准确率与概率平均方法（79.80%）或最强的单一模型 Mistral-7B（80.65%）相比并没有可靠的差异。作者还证明了一个理论结果：对答案列的任何排列都保持不变的线性分数必然是常数。（注：原摘要在此处被截断）

    arXiv:2507.23167v2 Announce Type: replace-cross  Abstract: LENS selects among answers from several language models by fitting, for each model, a linear classifier on logit-lens answer probabilities across layers to estimate whether its final answer is correct. I test whether intermediate layers aid selection across three models and four binary reasoning tasks. Trained with Adam, LENS reached 79.58% mean accuracy, while repeating the final distribution once per readout reached 80.00%. In exploratory regularized fits, all distributions scored 79.50% versus 78.05% for the final distribution, with gains mainly on ProofWriter. Tracking the chosen label's probability across layers scored 80.35%, versus 79.15% for its matched final probability alone. Its accuracy did not differ reliably from probability averaging (79.80%) or from Mistral-7B (80.65%), the strongest single model. I prove that a linear score invariant to every permutation of the answer columns must be constant. Exchanging True a
    
[^386]: 对抗训练提升鸟类声音分类在分布偏移下的泛化能力

    Adversarial Training Improves Generalization Under Distribution Shifts in Bird Sound Classification

    [https://arxiv.org/abs/2507.13727](https://arxiv.org/abs/2507.13727)

    对抗训练能够提升多标签鸟类声音分类模型在显著分布偏移（从定点录音到声景录音）下的泛化性能和对抗鲁棒性。

    

    对抗训练是增强模型对抗攻击鲁棒性的一种有前景的策略，但其在音频分类中面对显著分布偏移时对泛化能力的影响在很大程度上仍未被探索。我们针对多标签鸟类声音分类——一个具有强烈的、自然发生的分布偏移的音频任务——研究对抗训练是否能提升泛化性能和对抗鲁棒性，从而填补这一空白。我们研究了四个模型，包括AudioProtoPNet，它们将两种骨干网络——卷积型的ConvNeXt-B和基于transformer的Bird-MAE-Base——与线性头或基于原型的头相结合。实验采用BirdSet基准，其中模型在精心整理的定点录音上训练，并在被动式声景录音上进行评估。两者在录音设备、信噪比、背景噪声和鸣声重叠方面存在差异，从而引发显著的协变量偏移。我们……

    arXiv:2507.13727v3 Announce Type: replace  Abstract: Adversarial training is a promising strategy for enhancing robustness against adversarial attacks, but its impact on generalization under substantial distribution shifts in audio classification remains largely unexplored. We address this gap for multi-label bird sound classification, an audio task with strong, naturally occurring distribution shifts, by investigating whether adversarial training improves generalization performance and adversarial robustness. We study four models, including AudioProtoPNet, that combine two backbones, the convolutional ConvNeXt-B and the transformer-based Bird-MAE-Base, with a linear or a prototype-based head. Experiments use BirdSet, a benchmark in which models are trained on curated focal recordings and evaluated on passive soundscape recordings. The two differ in recording devices, signal-to-noise ratio, background noise, and overlapping vocalizations, which induces a substantial covariate shift. We
    
[^387]: PGT-I：通过内存高效的分布式训练扩展时空图神经网络

    PGT-I: Scaling Spatiotemporal GNNs with Memory-Efficient Distributed Training

    [https://arxiv.org/abs/2507.11683](https://arxiv.org/abs/2507.11683)

    提出了PGT-I框架，通过索引批处理和分布式索引批处理等内存高效策略，实现了时空图神经网络在大规模数据集上的可扩展分布式训练。

    

    时空图神经网络（ST-GNNs）是建模空间和时间数据依赖关系的强大工具。然而，由于内存限制，它们的应用主要局限于小规模数据集。虽然分布式训练提供了一种解决方案，但当前的框架缺乏对时空模型的支持，并且忽视了时空数据的特性。基于对大规模工作负载的扩展研究，我们提出了PyTorch Geometric Temporal Index（PGT-I），它是PyTorch Geometric Temporal的一个扩展，集成了分布式数据并行训练以及两种新颖的策略：索引批处理和分布式索引批处理。我们的索引技术利用时空结构在运行时动态构建快照，显著降低了内存开销，而分布式索引批处理进一步扩展了这一方法，实现了跨多个GPU的可扩展处理。我们的技术使首次……

    arXiv:2507.11683v4 Announce Type: replace-cross  Abstract: Spatiotemporal graph neural networks (ST-GNNs) are powerful tools for modeling spatial and temporal data dependencies. However, their applications have been limited primarily to small-scale datasets because of memory constraints. While distributed training offers a solution, current frameworks lack support for spatiotemporal models and overlook the properties of spatiotemporal data. Informed by a scaling study on a large-scale workload, we present PyTorch Geometric Temporal Index (PGT-I), an extension to PyTorch Geometric Temporal that integrates distributed data parallel training and two novel strategies: index-batching and distributed-index-batching. Our index techniques exploit spatiotemporal structure to construct snapshots dynamically at runtime, significantly reducing memory overhead, while distributed-index-batching extends this approach by enabling scalable processing across multiple GPUs. Our techniques enable the firs
    
[^388]: 面向不精确类别标签的弱监督对比学习

    Weakly-Supervised Contrastive Learning for Imprecise Class Labels

    [https://arxiv.org/abs/2505.22028](https://arxiv.org/abs/2505.22028)

    该论文提出了基于“连续语义相似度”概念的图论框架，通过迭代细化弱监督信号来定义正负样本对，从而在类别标签不精确的情况下实现有效的弱监督对比学习。

    

    对比学习在学习有效表示方面取得了显著成功，其中监督对比学习往往优于自监督方法。然而，在现实场景中，数据标注通常是模糊或不准确的，这意味着类别标签可能无法可靠地表明两个样本是否属于同一类别。这一局限性限制了监督对比学习的适用性。为了应对这一挑战，我们引入了“连续语义相似度”的概念来定义正样本对和负样本对。我们没有直接依赖不精确的类别标签，而是测量样本对之间的语义相似度，通过迭代地细化弱监督信号来量化它们属于同一类别的接近程度。基于这一概念，我们提出了一个用于弱监督对比学习的图论框架，其中语义相似度作为图的

    arXiv:2505.22028v2 Announce Type: replace  Abstract: Contrastive learning has achieved remarkable success in learning effective representations, with supervised contrastive learning often outperforming self-supervised approaches. However, in real-world scenarios, data annotations are often ambiguous or inaccurate, meaning that class labels may not reliably indicate whether two examples belong to the same class. This limitation restricts the applicability of supervised contrastive learning. To address this challenge, we introduce the concept of ``continuous semantic similarity'' to define positive and negative pairs. Instead of directly relying on imprecise class labels, we measure the semantic similarity between example pairs, which quantifies how closely they belong to the same category by iteratively refining weak supervisory signals. Based on this concept, we propose a graph-theoretic framework for weakly-supervised contrastive learning, where semantic similarity serves as the graph
    
[^389]: 高维数据中的逐单元与逐样本稳健协方差估计

    Cellwise and Casewise Robust Covariance in High Dimensions

    [https://arxiv.org/abs/2505.19925](https://arxiv.org/abs/2505.19925)

    该论文提出cellRCov方法，一种能同时处理逐样本异常值、逐单元异常值和缺失数据的高维稳健协方差估计器，突破了以往方法仅适用于最多20维数据的局限。

    

    样本协方差矩阵是多元统计学的基石，但它对异常值高度敏感。异常值可以是逐样本异常值，例如属于不同总体的观测样本，也可以是逐单元异常值，即数据矩阵中发生偏离的单元格（元素）。最近已有一些能够同时处理这两类异常值的稳健协方差估计器被提出，但其计算最多只能适用于20维以内的数据。为了解决这一问题，我们提出了cellRCov方法，这是一种能够同时处理逐样本异常值、逐单元异常值和缺失数据的稳健协方差估计器。该方法依赖于协方差在主子空间和正交子空间上的分解，并利用了稳健PCA领域的最新研究成果。同时，它采用岭型正则化来稳定估计的协方差矩阵。我们建立了cellRCov的一些理论性质，包括其逐样本和逐单元影响函数等。

    arXiv:2505.19925v3 Announce Type: replace-cross  Abstract: The sample covariance matrix is a cornerstone of multivariate statistics, but it is highly sensitive to outliers. These can be casewise outliers, such as cases belonging to a different population, or cellwise outliers, which are deviating cells (entries) of the data matrix. Recently some robust covariance estimators have been developed that can handle both types of outliers, but their computation is only feasible up to at most 20 dimensions. To remedy this we propose the cellRCov method, a robust covariance estimator that simultaneously handles casewise outliers, cellwise outliers, and missing data. It relies on a decomposition of the covariance on principal and orthogonal subspaces, leveraging recent work on robust PCA. It also employs a ridge-type regularization to stabilize the estimated covariance matrix. We establish some theoretical properties of cellRCov, including its casewise and cellwise influence functions as well as
    
[^390]: PINP：具有流体流动潜在估计的物理信息神经预测器

    PINP: Physics-Informed Neural Predictor with latent estimation of fluid flows

    [https://arxiv.org/abs/2504.06070](https://arxiv.org/abs/2504.06070)

    该论文提出物理信息神经预测器PINP，通过将离散化的物理方程直接嵌入模型架构与损失函数，并纳入多个耦合物理量的潜在估计，实现了流体动力学稳健的长期预测，同时具备时间外推与空间泛化能力。

    

    准确预测流体的动力学与演化一直是物理科学领域长期存在的挑战。传统的深度学习方法通常依赖神经网络的非线性建模能力来建立过去状态与未来状态之间的映射，而忽视了流体动力学本身，或者仅对速度场进行建模，忽略了多个物理量之间的耦合。在本文中，我们提出了一种新的物理信息学习方法，将相互耦合的物理量纳入预测过程中以辅助预测。该方法的核心在于物理方程的离散化，这些方程被直接集成到模型架构和损失函数之中。这种集成使模型能够提供稳健的长期未来预测。通过引入物理方程，我们的模型展现出时间外推和空间泛化能力。实验结果表明……

    arXiv:2504.06070v2 Announce Type: replace  Abstract: Accurately predicting fluid dynamics and evolution has been a long-standing challenge in physical sciences. Conventional deep learning methods often rely on the nonlinear modeling capabilities of neural networks to establish mappings between past and future states, overlooking the fluid dynamics, or only modeling the velocity field, neglecting the coupling of multiple physical quantities. In this paper, we propose a new physics-informed learning approach that incorporates coupled physical quantities into the prediction process to assist with forecasting. Central to our method lies in the discretization of physical equations, which are directly integrated into the model architecture and loss function. This integration enables the model to provide robust, long-term future predictions. By incorporating physical equations, our model demonstrates temporal extrapolation and spatial generalization capabilities. Experimental results show tha
    
[^391]: 通用奖励建模的推理时扩展

    Inference-Time Scaling for Generalist Reward Modeling

    [https://arxiv.org/abs/2504.02495](https://arxiv.org/abs/2504.02495)

    该论文提出通过逐点生成式奖励建模（GRM）和自原则批判调优（SPCT）学习方法，实现通用奖励模型的推理时可扩展性，从而利用更多推理计算为LLM提供更准确、通用的奖励信号。

    

    强化学习（RL）已被广泛应用于大规模语言模型（LLM）的后训练中。最近，通过RL激发LLM的推理能力表明，*合适的学习方法可以实现有效的推理时扩展*。RL的一个关键挑战在于，在可验证问题或人工规则之外的各种领域中，为LLM获取准确的奖励信号。在这项工作中，我们研究如何利用更多的推理计算来改进面向通用查询的奖励建模（RM），即**通用奖励模型的推理时扩展**，并进一步研究如何通过合适的学习方法提升性能-计算扩展的有效性。在RM方法方面，我们采用逐点生成式奖励建模（GRM），以实现对不同输入类型的灵活性以及推理时扩展的潜力。在学习方法方面，我们提出了自原则批判调优（SPCT）……

    arXiv:2504.02495v4 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) has been widely adopted in post-training for large language models (LLMs) at scale. Recently, the incentivization of reasoning capabilities in LLMs from RL indicates that $\textit{proper learning methods could enable effective inference-time scalability}$. A key challenge of RL is to obtain accurate reward signals for LLMs in various domains beyond verifiable questions or artificial rules. In this work, we investigate how to improve reward modeling (RM) with more inference compute for general queries, i.e. the $\textbf{inference-time scalability of generalist RM}$, and further, how to improve the effectiveness of performance-compute scaling with proper learning methods. For the RM approach, we adopt pointwise generative reward modeling (GRM) to enable flexibility for different input types and potential for inference-time scaling. For the learning method, we propose Self-Principled Critique Tuning (SP
    
[^392]: 用于平衡多模态信息获取的自适应单模态调节

    Adaptive Unimodal Regulation for Balanced Multimodal Information Acquisition

    [https://arxiv.org/abs/2503.18595](https://arxiv.org/abs/2503.18595)

    该论文提出InfoReg方法，通过在多模态学习的黄金学习窗口期间减缓信息充足模态的信息获取速度，来促进信息不足模态的信息获取，从而实现多模态间平衡的信息获取。

    

    幼儿期的感官训练对人类发展至关重要。受这一认知现象的启发，我们观察到早期训练阶段对于多模态学习过程同样重要，在此阶段数据集信息会被快速获取。我们将这一阶段称为黄金学习窗口。然而，根据我们的观察，多模态学习中的这一黄金学习窗口往往被信息充足的模态所主导，这反过来抑制了信息不足模态的信息获取。为了解决这一问题，我们提出了信息获取调节方法，这是一种旨在平衡各模态之间信息获取的方法。具体而言，InfoReg在黄金学习窗口期间减缓信息充足模态的信息获取过程，从而能够促进信息不足模态的信息获取。这种调节能够使……

    arXiv:2503.18595v2 Announce Type: replace-cross  Abstract: Sensory training during the early ages is vital for human development. Inspired by this cognitive phenomenon, we observe that the early training stage is also important for the multimodal learning process, where dataset information is rapidly acquired. We refer to this stage as the prime learning window. However, based on our observation, this prime learning window in multimodal learning is often dominated by information-sufficient modalities, which in turn suppresses the information acquisition of information-insufficient modalities. To address this issue, we propose Information Acquisition Regulation (InfoReg), a method designed to balance information acquisition among modalities. Specifically, InfoReg slows down the information acquisition process of information-sufficient modalities during the prime learning window, which could promote information acquisition of information-insufficient modalities. This regulation enables a
    
[^393]: 基于核方法且将相位变化视为干扰因素的函数型因果效应估计

    Kernel-based estimation of functional causal effects with nuisance phase variation

    [https://arxiv.org/abs/2503.05024](https://arxiv.org/abs/2503.05024)

    该论文提出一种新型核方法，将函数型数据中的时间相位变化视为干扰因素，通过标量因果核岭回归来估计二元与连续处理下的函数型因果效应（振幅中心），并证明了逆概率加权估计量的一致性。

    

    我们研究当时间（相位）变化被视为干扰因素时，函数型结果上的因果效应。对于锚定在同一初始值的轨迹，我们比较若同一人群接受不同基线处理时所产生的振幅中心。在标准的因果识别假设下，我们对处理前协变量进行调整以估计每个候选振幅，然后最小化该风险。这一表述使得即使结果空间不存在自然的向量平均，我们仍可使用标量回归进行因果调整。基于标量因果核岭回归（Singh et al., 2024），我们利用提出的新型核函数，在候选振幅与处理查询之上，为二元处理和连续处理开发了估计量。对于二元处理，我们证明了针对总体中心集的逆概率加权估计量的一致性。在额外的正则性条件下，我们在固定处理下推导出了度量收敛速率。

    arXiv:2503.05024v5 Announce Type: replace-cross  Abstract: We study causal effects on functional outcomes when variation in timing is treated as a nuisance. For trajectories anchored at a common initial value, we compare the amplitude centers that would arise if the same population received different baseline treatments. Under standard causal identification assumptions, we adjust for pretreatment covariates to estimate each candidate amplitude, then minimize this risk. This formulation allows us to use scalar regression for causal adjustment even when the outcome space has no natural vector average.   Building on scalar causal kernel ridge regression Singh et al. (2024), we develop estimators for binary and continuous treatments using our novel kernel across candidate amplitudes and treatment queries. For binary treatment, we establish consistency of inverse probability weighted estimators for the population center set. Under additional regularity, we derive a metric rate at fixed trea
    
[^394]: 固定带宽高斯核下的错定谱算法具有极小极大最优性

    Misspecified Spectral Algorithms with Fixed-Bandwidth Gaussian Kernels Are Minimax Optimal

    [https://arxiv.org/abs/2501.10870](https://arxiv.org/abs/2501.10870)

    固定带宽高斯核为错定谱算法提供了对模型错定的普遍鲁棒性，使其在非参数回归中以指数衰减的正则化参数达到极小极大最优速率，且无需知道函数光滑度。

    

    我们研究了在两个非参数回归问题中使用固定带宽高斯核的错定谱算法，其中真实函数属于Sobolev空间：从单一分布学习以及在分布偏移下学习。虽然错定谱算法的极小极大最优性已被确立，但现有的保证通常仅限于非饱和状态。首先，我们通过证明固定带宽高斯核允许任何谱算法在正则化参数以指数速度衰减时达到极小极大最优速率，展示了此类核对模型错定提供了普遍的鲁棒性。这一结果将最优性与算法的资格解耦，且不需要对高斯核施加任何条件。我们还展示了一个训练与验证过程在不知道光滑度的情况下可以达到相同的速率。随后我们探讨了……（摘要在此处截断）

    arXiv:2501.10870v3 Announce Type: replace-cross  Abstract: We study misspecified spectral algorithms with fixed-bandwidth Gaussian kernels in two problems of nonparametric regression with true functions in Sobolev spaces: learning from a single distribution and learning under distribution shift. While minimax optimality of misspecified spectral algorithms has been established, existing guarantees are typically restricted to the non-saturation regime. First, we demonstrate that fixed-bandwidth Gaussian kernels provide universal robustness to model misspecification by showing that such kernels allow any spectral algorithm to attain minimax optimal rates, provided the regularization parameter decays exponentially. This result decouples optimality from the algorithm's qualification and does not require any condition on the Gaussian kernel. We also show that a training and validation procedure attains the same rates without knowing the smoothness. We then explore robust learning in the conc
    
[^395]: 为什么位置编码对深度自回归Transformer是非必需的？重访一幅“岩画”

    Why Are Positional Encodings Nonessential for Deep Autoregressive Transformers? Revisiting a Petroglyph

    [https://arxiv.org/abs/2501.00659](https://arxiv.org/abs/2501.00659)

    本文回顾并澄清了一个长期被遗忘但近期被重新发现的结论：只要有多于一层，自回归Transformer无需显式位置编码即可分辨词元顺序，因为置换不变的集合处理器级联在自回归设置中能共同表现出序列敏感行为。

    

    自回归Transformer语言模型需要显式位置编码（PE）吗？答案是“不需要”，前提是它们拥有多于一层——它们无需显式位置编码即可区分词元顺序被置换的序列。这源于这样一个事实：级联的（置换不变的）集合处理器在自回归设置中可以共同表现出对序列敏感的行为。这一特性早在早期（与GPT-2同期）将Transformer应用于语言建模的工作中就已被知晓。然而，这一结果似乎并未得到广泛传播，从而导致了近期的重新发现。这可能部分归因于GPT-2/3问世后语言建模研究社区的急剧扩张，但也可能是由于先前的工作缺乏清晰的解释，尽管这一结论在过去被从业者普遍理解。在此，我们回顾了关于为什么显式位置编码……这一长期被遗忘的解释。

    arXiv:2501.00659v3 Announce Type: replace-cross  Abstract: Do autoregressive Transformer language models require explicit positional encodings (PEs)? The answer is 'no' provided they have more than one layer -- they can distinguish sequences with permuted tokens without the need for explicit PEs. This follows from the fact that a cascade of (permutation invariant) set processors can collectively exhibit sequence-sensitive behavior in the autoregressive setting. This property has been known since early efforts (contemporary with GPT-2) adopting the Transformer for language modeling. However, this result does not appear to have been well disseminated, leading to recent rediscoveries. This may be partially due to a sudden growth of the language modeling community after the advent of GPT-2/3, but perhaps also due to the lack of a clear explanation in prior work, despite being commonly understood by practitioners in the past. Here we review the long-forgotten explanation why explicit PEs ar
    
[^396]: Grams：具有自适应动量缩放的梯度下降

    Grams: Gradient Descent with Adaptive Momentum Scaling

    [https://arxiv.org/abs/2412.17107](https://arxiv.org/abs/2412.17107)

    Grams 优化器从当前梯度获取更新方向、从 Adam 更新获取更新幅度，被证明是 Adam 幅度几何下的归一化最速下降，并在显式步长阈值内单步性能优于 Cautious Adam 与 Adam。

    

    当自适应优化器的动量与当前梯度在同一坐标上的符号不一致时，Adam 会沿着动量的方向“上坡”移动，而 Cautious 优化器则会停止移动。我们研究了第三种选择——具有自适应动量缩放的梯度下降（Grams），它从当前梯度中获取每个坐标的更新方向，并从 Adam 更新中获取其更新幅度。我们证明，Grams 是 Adam 幅度几何下的归一化最速下降：在所有使每个坐标的移动量不超过 Adam 的更新中，它最大化了损失的一阶下降，无论在离散时间还是连续时间下均成立。当步长低于一个与动量和梯度冲突程度成正比的显式阈值时，从同一状态出发，Grams 的一步优化所达到的损失低于 Cautious Adam 的一步优化，而后者又优于 Adam；该常数是不可改进的，且对于完整的优化轨迹并不存在这样的排序关系。一种动量截断……

    arXiv:2412.17107v4 Announce Type: replace-cross  Abstract: When the momentum of an adaptive optimizer and the current gradient disagree in sign on a coordinate, Adam follows the momentum uphill and Cautious optimizers stop moving. We study a third option, Gradient Descent with Adaptive Momentum Scaling (Grams), which takes the direction of each coordinate from the current gradient and its magnitude from the Adam update. We show that Grams is normalized steepest descent in the geometry of the Adam magnitudes: among all updates that move every coordinate by at most as much as Adam, it maximizes the first-order decrease of the loss, in discrete and in continuous time. From a common state, one step of Grams reaches a lower loss than one step of Cautious Adam, which in turn beats Adam, whenever the step size is below an explicit threshold proportional to the conflict between momentum and gradient; the constant is unimprovable, and no such ordering holds for whole trajectories. A momentum-tr
    
[^397]: 用于零样本定制化图像生成的扩散自蒸馏

    Diffusion Self-Distillation for Zero-Shot Customized Image Generation

    [https://arxiv.org/abs/2411.18616](https://arxiv.org/abs/2411.18616)

    提出扩散自蒸馏方法，利用预训练文本到图像模型的上下文生成能力和视觉-语言模型自动构建大规模配对数据集，将模型微调为文本+图像到图像模型，从而实现零样本的身份保持生成等定制化图像生成任务。

    

    文本到图像扩散模型能够产生令人印象深刻的结果，但对于希望进行细粒度控制的艺术家来说却是令人沮丧的工具。例如，一个常见的用例是在新环境中创建特定实例的图像，即“身份保持生成”。这种设置以及许多其他任务（例如重新打光/重光照）天然适合图像+文本条件的生成模型。然而，缺乏足够的高质量配对数据来直接训练这样的模型。我们提出扩散自蒸馏（Diffusion Self-Distillation），这是一种利用预训练文本到图像模型为其自身生成文本条件图像到图像任务所需数据集的方法。我们首先利用文本到图像扩散模型的上下文生成能力来创建图像网格，并借助视觉-语言模型筛选整理出一个大型配对数据集。然后，我们使用整理好的配对数据集将文本到图像模型微调为文本+图像到图像模型。我们展示……

    arXiv:2411.18616v2 Announce Type: replace-cross  Abstract: Text-to-image diffusion models produce impressive results but are frustrating tools for artists who desire fine-grained control. For example, a common use case is to create images of a specific instance in novel contexts, i.e., "identity-preserving generation". This setting, along with many other tasks (e.g., relighting), is a natural fit for image+text-conditional generative models. However, there is insufficient high-quality paired data to train such a model directly. We propose Diffusion Self-Distillation, a method for using a pre-trained text-to-image model to generate its own dataset for text-conditioned image-to-image tasks. We first leverage a text-to-image diffusion model's in-context generation ability to create grids of images and curate a large paired dataset with the help of a Visual-Language Model. We then fine-tune the text-to-image model into a text+image-to-image model using the curated paired dataset. We demons
    
[^398]: 隐私保护的动态产品组合选择

    Privacy-Preserving Dynamic Assortment Selection

    [https://arxiv.org/abs/2410.22488](https://arxiv.org/abs/2410.22488)

    本文提出一种基于MNL赌臂模型的隐私保护动态产品组合选择框架，通过为MNL赌臂量身定制的新型目标扰动技术将校准噪声注入用户效用估计，严格证明该策略满足联合差分隐私并达到接近最优的遗憾界。

    

    随着对个性化产品组合推荐需求的日益增长，对数据隐私的担忧也不断加剧，凸显出对有效隐私保护策略的迫切需求。本文提出了一种基于多项Logit（MNL）赌臂模型的隐私保护动态产品组合选择新框架。我们的方法采用扰动上置信界方法，将校准噪声融入用户效用估计中，在确保强健隐私保护的同时平衡探索与利用。我们严格证明了该策略满足联合差分隐私（JDP），相比传统差分隐私，JDP更适合动态环境，能够有效缓解推断攻击的风险。这一分析建立在一种为MNL赌臂模型量身定制的新型目标扰动技术之上，该技术本身也具有独立的研究价值。在理论方面，我们推导出了接近最优的遗憾界……

    arXiv:2410.22488v2 Announce Type: replace-cross  Abstract: With the growing demand for personalized assortment recommendations, concerns over data privacy have intensified, highlighting the urgent need for effective privacy-preserving strategies. This paper presents a novel framework for privacy-preserving dynamic assortment selection using the multinomial logit (MNL) bandits model. Our approach employs a perturbed upper confidence bound method, integrating calibrated noise into user utility estimates to balance between exploration and exploitation while ensuring robust privacy protection. We rigorously prove that our policy satisfies Joint Differential Privacy (JDP), which better suits dynamic environments than traditional differential privacy, effectively mitigating inference attack risks. This analysis is built upon a novel objective perturbation technique tailored for MNL bandits, which is also of independent interest. Theoretically, we derive a near-optimal regret bound of $\tilde
    
[^399]: PrivDex：面向安全外包数据库的工作负载感知隐私索引系统

    PrivDex: Workload-Aware Private Indexing System for Secure Outsourced Databases

    [https://arxiv.org/abs/2410.21164](https://arxiv.org/abs/2410.21164)

    PrivDex是首个端到端的自动隐私索引系统，能够在单一隐私预算下私密地选择并构建差分隐私索引，通过无损、无虚拟记录的索引框架与差分隐私感知的扫描规划，显著降低安全外包数据库的开销。

    

    安全外包数据库允许数据所有者在公共云上存储和处理私有数据。除了保护数据值之外，这类数据库还需要数据无感执行以防止泄漏滥用攻击，但这会带来巨大的开销。差分隐私（DP）索引通过在差分隐私保护下允许受控的泄漏来减少这种开销。然而，现有的差分隐私索引要么会遗漏有效匹配，要么会因为扫描不必要的记录而产生较高的查找开销。此外，先前的工作将差分隐私索引视为独立的结构，并将索引选择留给手动操作，因为从明文统计信息中选择索引会泄漏私有数据。我们提出了PrivDex，这是首个端到端的自动隐私索引系统，它能够在单一隐私预算下私密地选择和构建差分隐私索引。在统一的查找开销分析指导下，PrivDex提供了一个无损、无虚拟记录的索引框架，包含三种索引族以及差分隐私感知的扫描规划。（原文摘要在此处截断）

    arXiv:2410.21164v2 Announce Type: replace-cross  Abstract: Secure outsourced databases allow data owners to store and process private data on public clouds. Beyond protecting data values, they require data-oblivious execution to prevent leakage-abuse attacks, incurring substantial overhead. Differentially private (DP) indexes reduce this overhead by allowing controlled leakage under DP. However, existing DP indexes either miss valid matches or incur high lookup overhead by scanning unnecessary records. Moreover, prior work treats DP indexes as standalone structures and leaves index selection manual because selecting indexes from plaintext statistics leaks private data. We present PrivDex, the first end-to-end system for automatic private indexing that privately selects and builds DP indexes under a single privacy budget. Guided by a unified analysis of lookup overhead, PrivDex provides a lossless, dummy-free index framework with three index families and DP-aware scan planning. At its c
    
[^400]: OneEdit：一个神经-符号协同的知识编辑系统

    OneEdit: A Neural-Symbolic Collaboratively Knowledge Editing System

    [https://arxiv.org/abs/2409.07497](https://arxiv.org/abs/2409.07497)

    OneEdit是一个结合知识图谱与大语言模型的神经-符号协同知识编辑系统，通过自然语言实现便捷的知识管理，并利用回滚机制处理知识冲突和抵御有毒知识攻击。

    

    知识表示自人工智能诞生以来一直是其核心目标。符号知识图谱（KG）和神经大语言模型（LLM）都可以表示知识。知识图谱提供了高度准确且显式的知识表示，但面临可扩展性问题；而大语言模型提供了广泛的知识覆盖，但会产生巨大的训练成本，并且难以进行精确可靠的知识操作。为此，我们提出了OneEdit，一个使用自然语言进行协同知识编辑的神经-符号原型系统，它借助知识图谱与大语言模型实现易于使用的知识管理。OneEdit由三个模块组成：1）解释器，用于与用户进行自然语言交互；2）控制器，管理来自不同用户的编辑请求，利用带有回滚机制的知识图谱来处理知识冲突并防止有毒知识攻击；3）编辑器，利用来自控制器的知识来（执行编辑操作）……

    arXiv:2409.07497v2 Announce Type: replace  Abstract: Knowledge representation has been a central aim of AI since its inception. Symbolic Knowledge Graphs (KGs) and neural Large Language Models (LLMs) can both represent knowledge. KGs provide highly accurate and explicit knowledge representation, but face scalability issue; while LLMs offer expansive coverage of knowledge, but incur significant training costs and struggle with precise and reliable knowledge manipulation. To this end, we introduce OneEdit, a neural-symbolic prototype system for collaborative knowledge editing using natural language, which facilitates easy-to-use knowledge management with KG and LLM. OneEdit consists of three modules: 1) The Interpreter serves for user interaction with natural language; 2) The Controller manages editing requests from various users, leveraging the KG with rollbacks to handle knowledge conflicts and prevent toxic knowledge attacks; 3) The Editor utilizes the knowledge from the Controller to
    
[^401]: LoCo：面向大规模模型训练的低比特通信适配器

    LoCo: Low-Bit Communication Adaptor for Large-scale Model Training

    [https://arxiv.org/abs/2407.04480](https://arxiv.org/abs/2407.04480)

    LoCo通过利用历史补偿误差的滑动平均来估计并补偿梯度压缩误差，在不损害训练质量的前提下实现高效的低比特梯度通信，并且兼容Adam等通用优化器和FSDP等分片策略。

    

    为了高效地训练大规模模型，低比特梯度通信将本地GPU节点上的全精度梯度压缩为低精度梯度，从而提高GPU节点间梯度同步的效率。然而，这种方式常因压缩带来的信息丢失而降低训练质量。为解决这一问题，我们提出了低比特通信适配器（LoCo），它在压缩之前对本地GPU节点上的梯度进行补偿，在不损害训练质量的前提下确保高效的同步。具体而言，LoCo设计了历史补偿误差的滑动平均来稳定地估计当前的压缩误差，然后利用它对当前的梯度压缩进行补偿，从而实现更接近无损的压缩。这一机制使其能够兼容通用优化器（如Adam）和分片策略（如FSDP）。理论分析表明，将LoCo集成到Adam等全精度优化器中...

    arXiv:2407.04480v3 Announce Type: replace  Abstract: To efficiently train large-scale models, low-bit gradient communication compresses full-precision gradients on local GPU nodes into low-precision ones for higher gradient synchronization efficiency among GPU nodes. However, it often degrades training quality due to compression information loss. To address this, we propose the Low-bit Communication Adaptor (LoCo), which compensates gradients on local GPU nodes before compression, ensuring efficient synchronization without compromising training quality. Specifically, LoCo designs a moving average of historical compensation errors to stably estimate concurrent compression error and then adopts it to compensate for the concurrent gradient compression, yielding a less lossless compression. This mechanism allows it to be compatible with general optimizers like Adam and sharding strategies like FSDP. Theoretical analysis shows that integrating LoCo into full-precision optimizers like Adam a
    
[^402]: M5：单核苷酸分辨率的细菌全基因组编码器

    M5: A Whole Genome Bacterial Encoder at Single Nucleotide Resolution

    [https://arxiv.org/abs/2407.03392](https://arxiv.org/abs/2407.03392)

    本文提出了一种轻量级线性注意力机制M5，使仅编码器Transformer能在单块A100 GPU上以单核苷酸分辨率处理长达200万核苷酸的细菌全基因组序列，并随序列长度增加展现出稳定且持续提升的性能。

    

    本文描述了一种线性注意力机制，用于扩展仅编码器Transformer（在本报告中称为M5）的上下文长度，使其成为一个在细菌全基因组上预训练的多百万级单核苷酸分辨率基础模型。所使用的线性注意力机制能够紧密地近似完整的二次方注意力机制，并且在键-查询嵌入维度较低的应用场景下具有简单轻量的实现。M5-small模型完全在一块40GB内存的A100 GPU上完成训练和测试，训练时上下文长度可达196K个核苷酸，测试时可达2M个核苷酸。我们对M5-small模型的性能进行了测试，记录到随着细菌全基因组序列长度的增加，模型性能有显著提升，同时证明了所使用的完整多头注意力近似随序列长度增加的稳定性。

    arXiv:2407.03392v2 Announce Type: replace-cross  Abstract: A linear attention mechanism is described to extend the context length of an encoder only transformer, called M5 in this report, to a multi-million single nucleotide resolution foundation model pretrained on bacterial whole genomes. The linear attention mechanism used approximates a full quadratic attention mechanism tightly and has a simple and lightweight implementation for the use case when the key-query embedding dimensionality is low. The M5-small model is entirely trained and tested on one A100 GPU with 40gb of memory up to 196K nucleotides during training and 2M nucleotides during testing. We test the performance of the M5-small model and record notable improvements in performance as whole genome bacterial sequence lengths are increased as well as demonstrating the stability of the full multi-head attention approximation used as sequence length is increased.
    
[^403]: LOLAMEME：逻辑、语言、记忆、机制框架

    LOLAMEME: Logic, Language, Memory, Mechanistic Framework

    [https://arxiv.org/abs/2406.02592](https://arxiv.org/abs/2406.02592)

    提出了LOLAMEME机制框架以评估语言模型在逻辑、记忆和语言潜在结构等方面的能力，并基于该框架设计了混合架构THEX，其在特定任务上的表现优于GPT-2和Hyena。

    

    大型语言模型的性能已以前所未有的深度实现了超越人类的广度。与此同时，语言模型大多是黑盒模型，其性能背后的底层机制主要通过合成任务或机制性方案进行评估。我们扩展了现有的机制性方案，以纳入逻辑、记忆以及语言的细微特征（如潜在结构）。所提出的框架被称为LOLAMEME，我们提供了LOLAMEME的两种实例化：LoLa语言和MeMe语言。随后，我们考虑了两种生成式语言模型架构：基于Transformer的GPT-2和基于卷积的Hyena。我们提出了混合架构THEX，并使用LOLAMEME框架对这三种架构进行比较。THEX在特定任务上优于GPT-2和Hyena。

    arXiv:2406.02592v2 Announce Type: replace-cross  Abstract: The performance of Large Language Models has achieved superhuman breadth with unprecedented depth. At the same time, the language models are mostly black box models and the underlying mechanisms for performance have been evaluated using synthetic or mechanistic schemes. We extend current mechanistic schemes to incorporate Logic, memory, and nuances of Language such as latent structure. The proposed framework is called LOLAMEME and we provide two instantiations of LOLAMEME: LoLa and MeMe languages. We then consider two generative language model architectures: transformer-based GPT-2 and convolution-based Hyena. We propose the hybrid architecture T HEX and use LOLAMEME framework is used to compare three architectures. T HEX outperforms GPT-2 and Hyena on select tasks.
    
[^404]: 量子平衡传播：量子系统的梯度下降训练

    Quantum Equilibrium Propagation: Gradient-Descent Training of Quantum Systems

    [https://arxiv.org/abs/2406.00879](https://arxiv.org/abs/2406.00879)

    本文提出了量子平衡传播框架，将哈密顿量期望值作为能量函数，利用量子系统自身的物理特性实现梯度下降训练，为构建节能的量子机器学习处理器提供了可能。

    

    平衡传播（EP）是一种针对最小化能量函数的物理系统的训练框架。EP在推理和训练过程中都利用系统的内在物理特性，使其成为开发高能效机器学习处理器的候选方案。EP已在多种经典物理系统中得到研究，包括经典伊辛网络和弹性网络。在本文中，我们推导了适用于量子系统的EP版本，其中哈密顿量的期望值作为能量函数，其最小值对应于基态。作为示例，我们考虑了横场伊辛网络和量子谐振子网络，它们是经典EP中所研究网络模型的量子类比。

    arXiv:2406.00879v2 Announce Type: replace-cross  Abstract: Equilibrium Propagation (EP) is a training framework for physical systems that minimize an energy function. EP uses the system's intrinsic physics during both inference and training, making it a candidate for the development of energy-efficient processors for machine learning. EP has been studied in various classical physical systems, including classical Ising networks and elastic networks. Here, we derive a version of EP for quantum systems, in which the Hamiltonian's expectation value serves as the energy function, with the minimum corresponding to the ground state. As illustrations, we consider the transverse-field Ising network and the quantum harmonic oscillator network, which are quantum analogues of the network models studied within classical EP.
    
[^405]: 软偏好优化：将语言模型对齐到专家分布

    Soft Preference Optimization: Aligning Language Models to Expert Distributions

    [https://arxiv.org/abs/2405.00747](https://arxiv.org/abs/2405.00747)

    提出软偏好优化（SPO），一种无需奖励模型的算法，通过“软度”参数控制对齐模型的熵，在将语言模型对齐到专家分布的同时保持输出多样性并避免模式坍塌，且在Bradley-Terry假设下具有收敛到专家奖励softmax分布的理论保证。

    

    诸如DPO之类的偏好优化方法通常会产生过于确定性的对齐模型，降低了输出多样性并增加了模式坍塌的风险。这可能限制受益于多个合理输出的下游应用，例如推理和搜索。我们提出了软偏好优化，这是一种无需奖励模型的算法，通过“软度”参数控制对齐模型的熵。SPO在最小化基于偏好的损失的同时，加入全局KL正则化项，这有助于防止在偏好数据集之外发生不必要的分布偏移。虽然该方法不依赖任何奖励模型假设，但我们提供了理论保证：在Bradley-Terry假设下，该方法收敛于专家奖励上的softmax分布。我们展示了该方法论、理论分析，以及在对齐精度和输出多样性方面的比较优势。

    arXiv:2405.00747v5 Announce Type: replace-cross  Abstract: Preference optimization methods such as DPO often yield aligned models that are overly deterministic, reducing output diversity and increasing the risk of mode collapse. This can limit downstream applications that benefit from multiple plausible outputs, such as reasoning and search. We propose Soft Preference Optimization (SPO), a reward-model-free algorithm that controls entropy of the aligned model through a "softness" parameter. SPO minimizes a preference-based loss together with a global KL regularization term, which helps prevent unwanted distribution shifts outside the preference dataset. While the method does not rely on any reward model assumption, we provide theoretical guarantees that under a Bradley-Terry assumption, it converges to a softmax distribution over the expert rewards. We present the methodology, theoretical analysis, and comparative advantages in alignment precision and output diversity.
    
[^406]: VFusion3D: 从视频扩散模型中学习可扩展的3D生成模型

    VFusion3D: Learning Scalable 3D Generative Models from Video Diffusion Models

    [https://arxiv.org/abs/2403.12034](https://arxiv.org/abs/2403.12034)

    利用预训练的视频扩散模型，本文提出了一个可生成大规模3D数据集的VFusion3D模型。

    

    本文提出了一种新颖的范式，利用预训练的视频扩散模型构建可扩展的3D生成模型。构建基础3D生成模型的主要障碍是3D数据的有限可用性。与图像、文本或视频不同，3D数据不容易获取且难以获得，这导致与其他类型数据的数量相比存在显着的规模差异。为了解决这个问题，我们提出使用一个通过大量文本、图像和视频训练的视频扩散模型作为3D数据的知识源。通过微调解锁其多视角生成能力，我们生成一个大规模的合成多视角数据集来训练前馈3D生成模型。

    arXiv:2403.12034v1 Announce Type: cross  Abstract: This paper presents a novel paradigm for building scalable 3D generative models utilizing pre-trained video diffusion models. The primary obstacle in developing foundation 3D generative models is the limited availability of 3D data. Unlike images, texts, or videos, 3D data are not readily accessible and are difficult to acquire. This results in a significant disparity in scale compared to the vast quantities of other types of data. To address this issue, we propose using a video diffusion model, trained with extensive volumes of text, images, and videos, as a knowledge source for 3D data. By unlocking its multi-view generative capabilities through fine-tuning, we generate a large-scale synthetic multi-view dataset to train a feed-forward 3D generative model. The proposed model, VFusion3D, trained on nearly 3M synthetic multi-view data, can generate a 3D asset from a single image in seconds and achieves superior performance when compare
    
[^407]: TimeXer：利用外生变量增强变压器进行时间序列预测

    TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables

    [https://arxiv.org/abs/2402.19072](https://arxiv.org/abs/2402.19072)

    本文提出了一个新框架TimeXer，利用外部信息增强变压器对内生变量进行预测，弥补了以往多变量或单变量预测中忽视外生信息的不足。

    

    最近的研究表明，在时间序列预测方面取得了显著的性能。然而，由于现实应用的部分观测性质，仅专注于感兴趣的目标，也就是所谓的内生变量，通常是不足以保证准确预测的。值得注意的是，系统通常记录为多个变量，其中外生序列可以为内生变量提供有价值的外部信息。因此，与先前确立的多变量或单变量预测不同，它们要么将所有变量等同对待，要么忽视外生信息，本文关注的是一种实际设置，即具有外生变量的时间序列预测。我们提出了一个新颖的框架TimeXer，利用外部信息增强内生变量的预测。通过巧妙设计的嵌入层，TimeXer使传统的Transformer架构具有重新

    arXiv:2402.19072v1 Announce Type: cross  Abstract: Recent studies have demonstrated remarkable performance in time series forecasting. However, due to the partially-observed nature of real-world applications, solely focusing on the target of interest, so-called endogenous variables, is usually insufficient to guarantee accurate forecasting. Notably, a system is often recorded into multiple variables, where the exogenous series can provide valuable external information for endogenous variables. Thus, unlike prior well-established multivariate or univariate forecasting that either treats all the variables equally or overlooks exogenous information, this paper focuses on a practical setting, which is time series forecasting with exogenous variables. We propose a novel framework, TimeXer, to utilize external information to enhance the forecasting of endogenous variables. With a deftly designed embedding layer, TimeXer empowers the canonical Transformer architecture with the ability to reco
    
[^408]: 光滑自适应假设迁移学习

    Smoothness Adaptive Hypothesis Transfer Learning

    [https://arxiv.org/abs/2402.14966](https://arxiv.org/abs/2402.14966)

    本文提出了光滑自适应迁移学习（SATL）算法，通过在两个阶段均采用高斯核，使估计器能够适应目标/源及其偏移函数的未知光滑性。

    

    许多现有的基于核的两阶段假设迁移学习算法在不同阶段均采用相同的核正则化，并依赖于函数的已知光滑性来实现最优性。因此，在实践中，它们未能适应目标/源及其偏移之间的变化和未知光滑性。本文通过提出光滑自适应迁移学习（SATL），一个基于两阶段核岭回归（KRR）的算法，解决了这些问题。我们首先证明，在目标专用KRR学习中采用错误指定的固定带宽高斯核可以实现极小化最优性，并推导出一种适应未知Sobolev光滑性的自适应过程。利用这些结果，SATL在两阶段均采用高斯核，以使估计量能够适应目标/源及其偏移函数的未知光滑性。我们推导了学习问题在过量风险中的极小值下限，并表明

    arXiv:2402.14966v1 Announce Type: cross  Abstract: Many existing two-phase kernel-based hypothesis transfer learning algorithms employ the same kernel regularization across phases and rely on the known smoothness of functions to obtain optimality. Therefore, they fail to adapt to the varying and unknown smoothness between the target/source and their offset in practice. In this paper, we address these problems by proposing Smoothness Adaptive Transfer Learning (SATL), a two-phase kernel ridge regression(KRR)-based algorithm. We first prove that employing the misspecified fixed bandwidth Gaussian kernel in target-only KRR learning can achieve minimax optimality and derive an adaptive procedure to the unknown Sobolev smoothness. Leveraging these results, SATL employs Gaussian kernels in both phases so that the estimators can adapt to the unknown smoothness of the target/source and their offset function. We derive the minimax lower bound of the learning problem in excess risk and show that
    
[^409]: TimeSiam：一种用于孪生时间序列建模的预训练框架

    TimeSiam: A Pre-Training Framework for Siamese Time-Series Modeling

    [https://arxiv.org/abs/2402.02475](https://arxiv.org/abs/2402.02475)

    TimeSiam是一种用于时间序列建模的预训练框架，通过使用Siamese网络和简单的数据增强方法，能够捕捉时间序列数据的内在时间相关性，并学习内部时序依赖的表示。

    

    最近，时间序列的预训练引起了广泛关注，因为它能够降低标注的成本并受益于各种下游任务。先前的方法主要基于在视觉或语言领域广为认可的预训练技术，如遮蔽建模和对比学习。然而，随机遮蔽时间序列或计算序列之间的相似性将导致丢失或忽视时间序列数据中关键的内在时间相关性。为了强调时间相关性建模，本文提出了一种名为TimeSiam的简单但有效的自监督预训练框架，用于基于孪生网络的时间序列。具体而言，TimeSiam对孪生编码器进行预训练，以捕捉随机采样的过去和当前子序列之间的内在时间相关性。通过简单的数据增强方法（例如遮蔽），TimeSiam可以从多样化的增强子序列中受益，并通过从过去到当前的重建来学习内部时序依赖的表示。此外，可学习的...

    Time series pre-training has recently garnered wide attention for its potential to reduce labeling expenses and benefit various downstream tasks. Prior methods are mainly based on pre-training techniques well-acknowledged in vision or language, such as masked modeling and contrastive learning. However, randomly masking time series or calculating series-wise similarity will distort or neglect inherent temporal correlations crucial in time series data. To emphasize temporal correlation modeling, this paper proposes TimeSiam as a simple but effective self-supervised pre-training framework for Time series based on Siamese networks. Concretely, TimeSiam pre-trains Siamese encoders to capture intrinsic temporal correlations between randomly sampled past and current subseries. With a simple data augmentation method (e.g.~masking), TimeSiam can benefit from diverse augmented subseries and learn internal time-dependent representations through a past-to-current reconstruction. Moreover, learnabl
    
[^410]: 针对特定数据集剖析的案例

    A Case for Dataset Specific Profiling

    [https://arxiv.org/abs/2208.03315](https://arxiv.org/abs/2208.03315)

    本文主张对数据集进行针对性的剖析，指出现有基于代表性数据集的基准测试方法会引入偏差、掩盖每个数据集的独特特征，从而导致次优模型被选用。

    

    数据驱动科学是一种新兴范式，科学发现依赖于在丰富的、特定学科的数据集上执行计算型AI模型。借助现代机器学习框架，任何人都可以开发和执行计算模型，从而揭示隐藏在数据中可用于科学应用的概念。对于重要且广泛使用的数据集而言，计算每一个可在该数据集上运行的计算模型的性能，在云资源方面的成本是难以承受的。实践中采用的基准测试方法使用代表性数据集来推断性能，而无需实际执行模型。虽然这种做法切实可行，但它将广泛的数据集剖析限制在少数几个数据集上，并引入了偏向适合代表性数据集的模型的偏差。因此，每个数据集的独特特征未被充分探索，并且仅基于泛化推断就选择了次优模型。

    arXiv:2208.03315v2 Announce Type: replace-cross  Abstract: Data-driven science is an emerging paradigm where scientific discoveries depend on the execution of computational AI models against rich, discipline-specific datasets. With modern machine learning frameworks, anyone can develop and execute computational models that reveal concepts hidden in the data that could enable scientific applications. For important and widely used datasets, computing the performance of every computational model that can run against a dataset is cost prohibitive in terms of cloud resources. Benchmarking approaches used in practice use representative datasets to infer performance without actually executing models. While practicable, these approaches limit extensive dataset profiling to a few datasets and introduce bias that favors models suited for representative datasets. As a result, each dataset's unique characteristics are left unexplored and subpar models are selected based on inference from generaliz
    
[^411]: 重尾噪声与协变量下鲁棒深度学习的统计保证

    Statistical guarantees for Robust deep learning under heavy-tailed noise and covariates

    [https://arxiv.org/abs/2009.06202](https://arxiv.org/abs/2009.06202)

    本文为重尾噪声和弱矩假设协变量条件下基于Lipschitz鲁棒损失训练的深度神经网络提供了严格的Oracle不等式统计保证，并明确刻画了估计—逼近（鲁棒性—效率）之间的权衡。

    

    鲁棒损失函数被广泛应用于深度学习流程中，以降低对离群点、重尾分布及其他形式数据损坏的敏感性。本文通过提供统计保证来支持这些经验性发现。我们针对在包括前馈神经网络在内的非凸函数类上使用Lipschitz损失进行经验风险最小化，推导出了Oracle不等式。我们的结果仅需要对协变量施加弱矩条件假设，同时在Oracle比较中与噪声分布无关。我们还通过使用Lipschitz代理损失进行训练来研究非Lipschitz的目标损失。所得到的界为原始目标风险提供了保证，并明确刻画了估计与逼近之间的权衡，这与经典的统计鲁棒性—效率观点相一致。该框架涵盖了Huber类型的方法，并可扩展到更一般的损失函数。在重尾损坏数据下的数值实验验证了理论结果。

    arXiv:2009.06202v2 Announce Type: replace-cross  Abstract: Robust loss functions are widely used in deep-learning pipelines to reduce sensitivity to outliers, heavy tails, and other forms of data corruption. In this paper, we support these empirical findings by providing statistical guarantees. We derive oracle inequalities for empirical risk minimization with Lipschitz losses over nonconvex function classes, including feedforward neural networks. Our results only require weak moment assumptions on the covariates, while remaining noise-agnostic in the oracle comparison. We also study non-Lipschitz target losses through training with Lipschitz surrogates. The resulting bounds provide guarantees for the original target risk and make explicit the estimation--approximation tradeoff, in accordance with the classical statistical robustness--efficiency perspective. The framework recovers Huber-type procedures and extends to more general losses. Numerical experiments under heavy-tailed corrupt
    
[^412]: 加速梯度时序差分学习

    Accelerated Gradient Temporal Difference Learning

    [https://arxiv.org/abs/1611.09328](https://arxiv.org/abs/1611.09328)

    本文提出了一族新的加速梯度时序差分（ATD）方法，在仅需最小二乘方法一小部分计算和存储的情况下实现相近的数据效率，同时显著降低参数敏感性并在期望更新中保持TD不动点。

    

    时序差分（TD）方法家族涵盖了一个范围，从计算上节省的线性方法（如TD(λ)）到数据高效的最小二乘方法。最小二乘方法通过直接计算TD解来充分利用可用数据，因此不需要调整通常高度敏感的学习率参数，但需要二次方级别的计算和存储开销。近期的算法发展产生了若干次二次复杂度的方法，这些方法使用最小二乘TD解的近似，但会引入偏差。在本文中，我们提出了一族新的加速梯度TD（ATD）方法，它们：（1）以极少的计算和存储开销提供与最小二乘方法类似的数据效率优势；（2）与线性TD方法相比显著降低了参数敏感性；（3）在期望更新中保持TD不动点。我们通过期望更新的收敛性证明来阐述这些主张。

    arXiv:1611.09328v3 Announce Type: replace  Abstract: The family of temporal difference (TD) methods span a spectrum from computationally frugal linear methods like TD($\LL$) to data efficient least squares methods. Least square methods make the best use of available data directly computing the TD solution and thus do not require tuning a typically highly sensitive learning rate parameter, but require quadratic computation and storage. Recent algorithmic developments have yielded several sub-quadratic methods that use an approximation to the least squares TD solution, but incur bias. In this paper, we propose a new family of accelerated gradient TD (ATD) methods that (1) provide similar data efficiency benefits to least-squares methods, at a fraction of the computation and storage (2) significantly reduce parameter sensitivity compared to linear TD methods, and (3) preserve the TD fixed point in the expected update. We illustrate these claims with a proof of convergence of the expected 
    
[^413]: 用于三维磁共振图像中基于学习的膝关节软骨分割的语义上下文森林

    Semantic Context Forests for Learning-Based Knee Cartilage Segmentation in 3D MR Images

    [https://arxiv.org/abs/1307.2965](https://arxiv.org/abs/1307.2965)

    本文提出一种基于语义上下文森林的迭代多类学习方法，通过利用骨与软骨间的空间上下文约束以及解剖标志点距离特征，实现三维MR图像中股骨、胫骨和髌骨软骨的同时自动分割。

    

    从三维磁共振图像中自动分割人体膝关节软骨是一项有用且具有挑战性的任务，因为软骨呈薄层结构、边界弥散且强度不均匀。本文提出了一种迭代式多类别学习方法，可同时分割股骨、胫骨和髌骨软骨，该方法有效利用了骨骼与软骨之间以及不同软骨之间的空间上下文约束。首先，基于软骨仅生长于相应骨表面特定区域这一事实，我们不仅提取到骨表面的距离特征，更有意义的是，还提取到骨表面上密集配准的解剖标志点的距离特征。其次，我们引入了一组迭代式判别分类器，在每次迭代中，由先前学习得到的分类器所导出的类别置信度图构建概率比较特征……

    arXiv:1307.2965v3 Announce Type: replace-cross  Abstract: The automatic segmentation of human knee cartilage from 3D MR images is a useful yet challenging task due to the thin sheet structure of the cartilage with diffuse boundaries and inhomogeneous intensities. In this paper, we present an iterative multi-class learning method to segment the femoral, tibial and patellar cartilage simultaneously, which effectively exploits the spatial contextual constraints between bone and cartilage, and also between different cartilages. First, based on the fact that the cartilage grows in only certain area of the corresponding bone surface, we extract the distance features of not only to the surface of the bone, but more informatively, to the densely registered anatomical landmarks on the bone surface. Second, we introduce a set of iterative discriminative classifiers that at each iteration, probability comparison features are constructed from the class confidence maps derived by previously learned
    
[^414]: SimMTM: 一种用于序列模型的简单预训练框架

    SimMTM: A Simple Pre-Training Framework for Masked Time-Series Modeling. (arXiv:2302.00861v3 [cs.LG] UPDATED)

    [http://arxiv.org/abs/2302.00861](http://arxiv.org/abs/2302.00861)

    SimMTM是一个简单的序列模型预训练框架，通过加权聚合多个流形之外的邻居来恢复掩码时间点，从而简化重构任务。

    

    时间序列分析广泛应用于许多领域。为了降低标注成本并受益于各种任务，最近，自监督预训练引起了极大的兴趣。其中一种主流范例是掩码建模，它通过学习基于未掩码部分的掩码内容的重构，成功地预训练深度模型。但是，由于时间序列的语义信息主要包含在时间变化中，标准的随机屏蔽一部分时间点的方式会严重破坏时间序列的重要时间变化，使重构任务过于困难，无法引导表示学习。因此，我们提出了一个用于序列模型的简单预训练框架SimMTM。通过将掩码建模与流形学习相关联，SimMTM提出通过多个流形之外的邻居的加权聚合来恢复掩码时间点，从而通过组装被破坏但互补的时间变化来简化重构任务。

    Time series analysis is widely used in extensive areas. Recently, to reduce labeling expenses and benefit various tasks, self-supervised pre-training has attracted immense interest. One mainstream paradigm is masked modeling, which successfully pre-trains deep models by learning to reconstruct the masked content based on the unmasked part. However, since the semantic information of time series is mainly contained in temporal variations, the standard way of randomly masking a portion of time points will seriously ruin vital temporal variations of time series, making the reconstruction task too difficult to guide representation learning. We thus present SimMTM, a Simple pre-training framework for Masked Time-series Modeling. By relating masked modeling to manifold learning, SimMTM proposes to recover masked time points by the weighted aggregation of multiple neighbors outside the manifold, which eases the reconstruction task by assembling ruined but complementary temporal variations from
    
[^415]: 不考虑图骨架的组合因果赌博机

    Combinatorial Causal Bandits without Graph Skeleton. (arXiv:2301.13392v2 [cs.LG] UPDATED)

    [http://arxiv.org/abs/2301.13392](http://arxiv.org/abs/2301.13392)

    本文研究了在二值一般因果模型和BGLMs上不考虑图骨架的组合因果赌博机问题，提出了可在BGLMs上实现的无需图骨架的遗憾最小化算法，达到了与依赖于图结构的最先进算法相同的渐进遗憾率$O(\sqrt{T}\ln T)$。

    

    在组合因果赌博机问题中，学习代理在每一轮选择一组变量进行干预，收集观测变量的反馈以最小化期望遗憾或样本复杂度。先前的工作研究了一般因果模型和二值广义线性模型（BGLMs）中的问题。但是，它们都需要先验知识来构建因果关系图。本文研究了在二值一般因果模型和BGLMs上不考虑图骨架的组合因果赌博机问题。我们首先在一般因果模型上提供了累积遗憾的指数下限。然后，我们设计了一种无需图骨架来实现BGLMs的遗憾最小化算法，表明它仍然达到$O(\sqrt{T}\ln T)$的期望遗憾。这个渐进的遗憾率与依赖于图结构的最先进算法相同。

    In combinatorial causal bandits (CCB), the learning agent chooses a subset of variables in each round to intervene and collects feedback from the observed variables to minimize expected regret or sample complexity. Previous works study this problem in both general causal models and binary generalized linear models (BGLMs). However, all of them require prior knowledge of causal graph structure. This paper studies the CCB problem without the graph structure on binary general causal models and BGLMs. We first provide an exponential lower bound of cumulative regrets for the CCB problem on general causal models. To overcome the exponentially large space of parameters, we then consider the CCB problem on BGLMs. We design a regret minimization algorithm for BGLMs even without the graph skeleton and show that it still achieves $O(\sqrt{T}\ln T)$ expected regret. This asymptotic regret is the same as the state-of-art algorithms relying on the graph structure. Moreover, we sacrifice the regret t
    

