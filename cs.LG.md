# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Measuring How AI Agents Persuade and Negotiate: Outcome-Grounded Process Evaluation of Strategic Dialogue](https://arxiv.org/abs/2612.13673) | 本文提出一种“结果锚定”的过程评估方法，用基于理论的评分标准让LLM评判者对AI智能体的说服与谈判对话进行回复级和轨迹级打分，并验证这些评分能在交互各阶段预测最终决策——在谈判任务中最后阶段将预测误差降低39.3%。 |
| [^2] | [Are Correct Causal Answers Decodable Even When Model Behavior Is Weak?](https://arxiv.org/abs/2612.13667) | 研究发现，即使语言模型在因果推理任务上的行为表现很差（如 Llama 对所有测试项都预测 No），其隐藏状态中仍编码了正确的答案信息，线性探针可以从隐藏状态中解码出远高于模型行为表现（91.2% 对 50%）的准确率。 |
| [^3] | [Why Does Deep Learning Generalize? Coherent Fitting](https://arxiv.org/abs/2612.13660) | 该论文提出“连贯拟合”机制，解释了深度学习为何能记住随机标签却在结构化数据上泛化——由固有Kronecker分层结构调控的抵消张力迫使模型在记忆之前先学习共享特征，而随机标签因缺乏共享特征而直接进入记忆。 |
| [^4] | [Multitask, Every Region, All at Once: Region-Conditioned Simulation-Based Inference with Signal Detection and Region Evaluation at Colliders](https://arxiv.org/abs/2612.13657) | 该论文提出了一个区域条件化的统一机器学习框架，用一个共享模型同时完成对撞机数据分析中的信号探测、参数推断和信号区评估排序，且无需针对每个候选区域重新训练。 |
| [^5] | [When Early Offline Evaluation Rejects Better Conversion Models](https://arxiv.org/abs/2612.13650) | 论文揭示了早期离线评估因转化标签尚未成熟而会系统性拒绝实际更优的转化率模型，并提出一种仅在删失逆概率加权与标签填补两种修正方法在偏差余量外达成一致时才判定胜者的保守决策规则，将误选率从直接比较的25.0%降至2.5%。 |
| [^6] | [Controlling Robot Behavior at Inference Time: Weights-based SAE Steering in Vision Language Action Models](https://arxiv.org/abs/2612.13645) | 该论文提出一种基于稀疏自编码器（SAE）的权重空间转向方法，可在推理时直接操纵视觉语言动作模型的权重向量来精确控制机器人行为，无需额外训练数据即可提升长时程任务的成功率并缩短执行时间。 |
| [^7] | [The $G$--Equivariant Gromov--Wasserstein distance](https://arxiv.org/abs/2612.13644) | 本文通过将对角群作用下不变的耦合约束引入 Gromov-Wasserstein 问题，提出了具有群作用的度量测度空间上的 $G$-等变 Gromov-Wasserstein 距离，建立了其可达性与模 $G$-同构的度量性，给出了对称性敏感的下界和有限优化形式，并通过平面曲线实验加以验证。 |
| [^8] | [Noise Schedule Tuning for Flow Matching](https://arxiv.org/abs/2612.13634) | 该论文研究了流匹配中一种新兴的“训练与调优”方法，即先在不指定特定噪声调度的情况下训练模型，再利用调优数据为训练好的模型选择合适的噪声调度，从而提升生成性能。 |
| [^9] | [Safe Deployment-Time Learning from Untrusted Users](https://arxiv.org/abs/2612.13633) | SafeDTL 让智能体依据自身的视觉证据来把关用户标签与 LLM 的同义词判定，从而抵御针对部署时学习（DTL）流水线的两类标签投毒攻击。 |
| [^10] | [Engineering Markov Blankets for Clinical Triage: Triadic Active Inference Analysis of Interactive Scheduling Artifacts](https://arxiv.org/abs/2612.13629) | 该论文提出一个基于主动推理的非对称三角交互模型（设计者—工件—用户），通过交锁马尔可夫毯以及同步指数、变分自由能和期望自由能等指标，对急诊分诊中的交互式调度界面工件进行形式化的审计与评估。 |
| [^11] | [Blaze: Portable ML Compilation From Plain Loops for Humans and Agents](https://arxiv.org/abs/2612.13627) | Blaze 提出类型化循环语言、声明式调度语言与 MLIR 编译器，将纯标量循环自动编译为可运行在 NVIDIA、AMD、Apple、Arm、x86 等六大硬件后端上的可移植高性能机器学习内核。 |
| [^12] | [SimNet++: From Real Captures to Physically Interactive Worlds](https://arxiv.org/abs/2612.13621) | 提出 SimNet++ 数据集，将全部 1006 个 ScanNet++ 真实场景重建为带实例、部件、关节、材质和物理属性标注的物理可交互数字孪生，利用多模态 LLM 智能体生成可编辑的基于部件的场景程序，并通过部件感知几何对齐实现与真实观测的精确对齐。 |
| [^13] | [TS-ICL v2: A Continuous Time Series Foundation Model for Forecasting, Imputation and Classification](https://arxiv.org/abs/2612.13610) | TS-ICL v2是一个3900万参数的时间序列基础模型，通过将预测与缺失值填补统一为时间戳对齐的回归任务并学习通用分类表征，在多个基准上实现了强大的零样本预测性能。 |
| [^14] | [A Temporal Geometric-Information Coordination Framework for Smile Authenticity Recognition: Toward Socially Aware Robotics](https://arxiv.org/abs/2612.13598) | 该论文提出T-GIC框架，通过在眉毛与面颊轨迹间引入带符号的对称短滞后相关性来增强面部几何特征，仅用12个协调特征便在PEDFE数据集上将微笑真实性识别的ROC-AUC从0.7905提升至0.8109，并揭示了不同表情条件下的跨区域时序依赖性。 |
| [^15] | [TimeH2O: A Foundation Model for Time Series Forecasting](https://arxiv.org/abs/2612.13597) | TimeH2O是一个基于时序因果模型先验生成的合成数据与真实数据混合训练的零样本概率预测基础模型，在fev-bench排行榜上排名第一并在GIFT-Eval上取得最优成绩。 |
| [^16] | [Reference-Free Skill-Based Self-Evolution for Professional Work](https://arxiv.org/abs/2612.13587) | 本文提出完全无需外部验证器的 SkillOpt-GDP 流水线，利用 LLM 自我评判轨迹、生成并验证技能，使智能体在定性且难以验证的专业任务中实现自我进化，在 GDPval 上最高提升 5.0 分并可迁移至未见任务。 |
| [^17] | [Tight Round-Trip Loss Bounds for Metric and Asymmetric TSP with Heatmap Predictions](https://arxiv.org/abs/2612.13583) | 本文为基于热图预测的对称与不对称度量旅行商问题提出一种多项式时间解码器，证明其巡回成本至多超出任意参考路线一个往返平方损失，且该损失前的常数1在 $\mathrm{NP}\neq\mathrm{RP}$ 假设下不可改进，是最优的。 |
| [^18] | [Label noise improves implicit regularization in linear networks for matrix sensing](https://arxiv.org/abs/2612.13581) | 本文证明标签噪声能增强两层线性网络在矩阵感知中的隐式正则化，使得带有标签噪声的SGD能够精确恢复低秩目标矩阵，而全批量梯度下降则无法做到。 |
| [^19] | [Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings](https://arxiv.org/abs/2612.13575) | 提出N-gram PLE——一种由局部n-gram索引、并通过逐层上下文相关门控读取的逐层嵌入方法，在同等表大小下远超Engram方案（1B模型上5.4分对0.7分），为通过卸载参数扩展LLM提供了更高效的路径。 |
| [^20] | [Training Language Models to Orchestrate Their Own Exploration](https://arxiv.org/abs/2612.13552) | 该论文揭示了LLM思维链推理中的“探索收缩”现象——计算越来越多地用于完善已有思路而非探索新方向，并提出训练语言模型作为编排器来协调多智能体并行探索，以克服现有模型（即使扩大规模）在编排探索时亲自解题、方向冗余和过早终止等缺陷。 |
| [^21] | [Recovery, Transfer and Forgetting with On-Policy Distillation](https://arxiv.org/abs/2612.13544) | 该论文系统研究了在线策略蒸馏中学生模型对教师专业能力的恢复、向未见领域的迁移以及对未覆盖技能的遗忘，发现学生模型能够恢复教师模型95%以上的专业能力。 |
| [^22] | [The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse](https://arxiv.org/abs/2612.13531) | 该论文揭示了块扩散语言模型中的“块边界诅咒”——跨块自回归使得事实跨越块边界时反转诅咒重现（反向准确率从68-82%骤降至0.8%），并提出FoldBlock微调方法来解决这一根本性问题。 |
| [^23] | [OverDrive: Fast and Fresh Serving of Vision-Language Driving Programs on Camera Streams](https://arxiv.org/abs/2612.13518) | 本文提出了OverDrive系统，针对车载相机视频流上实时服务异构视觉语言驾驶程序这一新场景，解决了传统批处理和丢帧策略不适用的问题，通过自动化分析与搜索找到良好优化以满足严格的实时延迟要求。 |
| [^24] | [Adaptive Behavioral Foundation Models: Continual Training from Reward-Free Experience](https://arxiv.org/abs/2612.13513) | 提出AdaBFM，将预训练视为学习测试时动力学的自适应先验分布，并在测试时通过无奖励在线经验的持续微调来调整该先验，使行为基础模型能够在有限交互预算内适应未见过的环境动力学。 |
| [^25] | [CISMix: Channel-Independent Encoding and Support-Aware Channel Mixing for Irregular Time Series Forecasting](https://arxiv.org/abs/2612.13503) | CISMix提出了一种不规则采样多元时间序列预测模型，通过通道独立编码与基于观测时间密度的支持感知通道混合，使变量能共享可靠的水平估计并借助其他变量细化斜率，从而更合理地决定跨变量信息共享。 |
| [^26] | [Effective Lead Time and Decomposition Leakage in Data-Driven Forecasts of Solar Activity Indices](https://arxiv.org/abs/2612.13495) | 该论文揭示了数据驱动太阳活动预测中的两大评估陷阱：中心平滑目标使名义提前期实际缩短6个月（13月平滑）或40天（81天平滑），而使用非因果的信号分解（如VMD）会因测试集信息泄漏而虚增预测精度，因果分解则对线性模型毫无收益。 |
| [^27] | [Approximate Bayesian inversion of geophysical data using flow maps](https://arxiv.org/abs/2612.13490) | 本文将修正扩散后验采样（CDPS）方法适配到流映射设置中，利用流映射学习任意生成时刻之间传输的能力，减少生成时间步数并以单步预测替代基于去噪器的预测，从而实现地球物理数据的快速近似贝叶斯反演。 |
| [^28] | [Knowing or Deferring? Decomposing Subject-Level Sycophancy in LLMs](https://arxiv.org/abs/2612.13486) | 该论文提出一种基于选项logits的阈值视角，将大语言模型的学科级谄媚行为分解为“不知道”与“顺从用户”两种机制，并发现模型自身答案的边际优势可预测知识被覆盖型谄媚行为、解释学科间约一半的差异。 |
| [^29] | [Overlapotron: Zero-Shot Molecular Transfer for Quantum State Preparation](https://arxiv.org/abs/2612.13434) | 提出了Overlapotron模型，仅凭分子结构即可零样本预测未见分子的量子初始态制备线路，测试时无需目标态或逐分子优化，并可在精确态矢量和DMRG矩阵乘积态两类目标之间实现迁移。 |
| [^30] | [When the Best Items Disappear First: Availability Bias in Recommender Systems](https://arxiv.org/abs/2612.13427) | 在需求耗竭型平台上，负采样会将被抢购下架的优质物品误认为被用户拒绝的物品，产生“可得性偏差”并扭曲排序；本文证明该偏差的存在并提出活跃集估计量，通过只与仍开放的物品对比来消除偏差。 |
| [^31] | [Sample Frequencies Are Not Probabilities: Label-Free Thresholds for Set-Valued Self-Consistency](https://arxiv.org/abs/2612.13423) | 该论文指出样本频率并非正确性的概率（所有测量的任务族都过度自信），因此集合值自一致性的 F1 最优阈值通常低于 1/2，并提出可由采样锐度直接设定、无需标签的阈值方法，同时用锐度匹配解释并消除了指令微调带来的表观校准差距。 |
| [^32] | [Order, Exposure, or Support? Disentangling Curriculum Effects on Grokking](https://arxiv.org/abs/2612.13412) | 该研究将课程学习对Grokking的延迟效应解耦为样例顺序、曝光频率和优化器支持三个独立因素，发现在固定曝光条件下，仅按难度排序样例就足以延迟泛化转变，且延迟程度随排序片段长度的增长而增加。 |
| [^33] | [Identifiability of counterfactual physical responses under partial observation](https://arxiv.org/abs/2612.13403) | 该论文为部分观测下反事实物理响应的可辨识性建立了理论基石（观测等价性、响应模糊性、极小极大误差下界与线性可辨识性判据），并提出结合可执行物理求解器与物理交换扩散Transformer的双路径框架PhysCast，证明正确处理传感器算子是反事实预测成败的决定性因素。 |
| [^34] | [Atmospheric graph for wind power forecasting](https://arxiv.org/abs/2612.13395) | 该论文提出一种由风电场共享气象传感器构建的大气图方法，无需为每台风机配备专用传感器，即可实现最长36小时的小时级风电功率预测。 |
| [^35] | [Learning Spatial Priors on Unstructured Meshes for Electrocardiographic Imaging](https://arxiv.org/abs/2612.13394) | 本文提出了一种直接定义在连续域上、结合测地线可操纵滤波器与弱凸势函数的学习型变分正则化先验，通过双层优化学习参数，无需重采样即可在不同非结构化网格上实现准确的心电图成像重构。 |
| [^36] | [A comparison of two correlation losses and different strategies for Shallow and Deep Neural Networks](https://arxiv.org/abs/2612.13378) | 该论文提出了两种用于神经网络的凸相关损失函数，引入了相关矩阵S的归一化方案和类条件误差构建策略的比较，实验表明其泛化性能不逊于标准损失函数，且在准确率上往往更优。 |
| [^37] | [Implementation aspects of Koopman models for control - A tutorial](https://arxiv.org/abs/2612.13371) | 该论文通过在真实温度控制系统上实现并公平比较四种基于Koopman的控制模型，并提供开源模块化MATLAB工具箱KoTo.M与实用实现指南，填补了Koopman控制方法从理论到实践应用之间的空白。 |
| [^38] | [Self-Attention Dynamics in Transformers: An overview from a dynamical systems perspective](https://arxiv.org/abs/2612.13356) | 本文从动力系统视角将Transformer的自注意力机制表示为多智能体动力系统，为具有控制或动力系统背景的研究者提供了一份通俗易懂的入门介绍。 |
| [^39] | [Molecules as Coulomb problems: all-particle neural quantum Monte Carlo](https://arxiv.org/abs/2612.13348) | 该研究利用神经网络波函数突破玻恩–奥本海默近似，直接求解电子与原子核的全粒子库仑问题，实现了多达27个粒子分子的光谱精度计算，并准确预测了分子的正–仲态能级分裂。 |
| [^40] | [Kru\v{z}kov-Entropy Training of Unsupervised Neural Finite-Volume Solvers for Scalar Conservation Laws](https://arxiv.org/abs/2612.13344) | 该论文提出了一种由Kružkov熵不等式导出的弱熵损失函数，用于无监督训练神经有限体积求解器，使其在激波形成后能够收敛到物理容许的熵解，而非任意弱解。 |
| [^41] | [Finite-particle bias correction for entropy-regularised mean-field optimisation](https://arxiv.org/abs/2612.13331) | 本文显式刻画了熵正则化平均场优化中有限粒子近似的首阶系统性偏差，并据此构造出两种可实现的偏差修正方法，可证明地消除首阶偏差，从而更精确地逼近平均场极小值点。 |
| [^42] | [Chemical Knowledge Distilled from Language Models Improves Environmental Biodegradability Prediction of Small Molecules](https://arxiv.org/abs/2612.13310) | 该研究将大语言模型的化学知识蒸馏到图神经网络中，仅凭分子结构即可更准确地预测小分子在密闭瓶测试中的环境快速生物可降解性。 |
| [^43] | [Structure-Aware Semi-Supervised Learning for Multiple Novel Classes](https://arxiv.org/abs/2612.13300) | 该论文提出S²MN方法，从无标签数据图结构和学习模型两个互补角度挖掘结构信息，联合优化一个基类/新类判别模型和两个类内分类器，并以预训练视觉-语言模型作为共享主干，在有限无标签数据条件下实现对多个新类的半监督学习。 |
| [^44] | [Statistical models over monads and semirings](https://arxiv.org/abs/2612.13292) | 该论文用单子理论统一刻画统计模型，证明统计模型的各类性质（如边缘化、独立性、确定性、贝叶斯推断等）均对应于底层单子的性质，并以交换半环上的规范化分布单子为例将这些性质归结为半环上的代数条件。 |
| [^45] | [What the Final Model Hides: Identifying the Stability Gap in Machine Unlearning](https://arxiv.org/abs/2612.13291) | 该论文揭示了机器遗忘过程中普遍存在的“稳定性差距”现象——本应保留的知识会在遗忘时被暂时破坏后又恢复，并提出GRIP方法通过梯度平衡来维持保留数据的性能。 |
| [^46] | [Automatic Training and Optimization of Biorealistic Spiking Neural Networks via Exact, Event-Based Gradients](https://arxiv.org/abs/2612.13289) | 本文提出了一种适用于任意复杂神经元模型（包括突触延迟等参数）的SNN精确梯度数学表述，通过集成自动微分框架免去手动梯度推导，从而实现了生物真实脉冲神经网络的自动训练与优化。 |
| [^47] | [Exemplar-Free Few-Shot Class-Incremental Learning with Frozen Statistics](https://arxiv.org/abs/2612.13285) | 论文提出FROST双记忆框架，通过在冻结编码器上累积闭式充分统计量进行解析式注册，实现了无需存储样本的2D/3D小样本类增量学习，同时解决了隐私问题、类别不平衡偏差和灾难性遗忘。 |
| [^48] | [Availability-Adaptive Scheduling for Collaborative Edge Domain Adaptation under Intermittent Participation](https://arxiv.org/abs/2612.13278) | 该论文提出可用性自适应调度（AAS）方法，通过按可用性、角色、时效性和语义效用对在线客户端排序，解决了间歇性参与环境下边缘协作域自适应所面临的三大障碍：知识仅存于本地记录、客户端贡献不稳定以及持有者冗余无法保证新知识的及时暴露。 |
| [^49] | [Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory](https://arxiv.org/abs/2612.13272) | 论文证明了 delta 规则矩阵记忆中因写入与擦除耦合而产生的容量瓶颈——编辑会导致未触及事实被抹除且可靠容量仅随键维度线性增长，并提出通过向解耦门传递旧值的方式可将可实现的存储负载恢复至随矩阵面积伸缩的量级。 |
| [^50] | [MSAF-NeXt: A Unified Multi-Scale Feature Fusion Framework for Facial Emotion Recognition Across Benchmark and Autism-Related Datasets](https://arxiv.org/abs/2612.13268) | 提出 MSAF-NeXt 统一框架，在 ConvNeXt 主干中融合空间对齐（STN）、高效通道注意力（ECA）与多尺度注意力融合（MSAF）策略，显著提升了在基准数据集及数据有限且不平衡的自闭症相关数据集上的面部表情识别鲁棒性。 |
| [^51] | [How Predictable Is Expert Routing in MoE Models?](https://arxiv.org/abs/2612.13265) | 该论文提出统一框架量化 MoE 模型专家路由的可预测性，发现下一 token 约 90% 的专家激活可预测但随解码步数迅速衰减至 18%，且训练的预测器可恢复约一半的短期可预测性。 |
| [^52] | [VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits](https://arxiv.org/abs/2612.13263) | 该论文提出仅6.31亿参数的紧凑翻译模型VoxNexus-MT-0.6B，通过结构压缩与量化感知训练实现33种语言的强大多对多翻译，性能超越参数量高达20亿的主流开源模型，其新颖的1.016比特MLP权重SPT1格式在极端压缩下仍保留大部分翻译质量。 |
| [^53] | [Weight Space Reasoning: Reading and Writing Weights of Computer Vision Models](https://arxiv.org/abs/2612.13259) | 本文提出权重空间推理（WSR），通过将逐层权重统计量和模型嵌入等紧凑网络表示与自然语言任务描述一起输入大语言模型，使其无需专用训练即可完成计算机视觉模型权重的读取（如性能预测）与写入（如权重生成）等权重空间任务。 |
| [^54] | [A Randomized Framework for Validating Benchmark Contamination Claims](https://arxiv.org/abs/2612.13256) | 提出TRACE方法：在相同训练方案下训练两个模型副本，并将基准测试题目随机分配给其中一个副本，从而直接且因果性地估计基准数据污染对模型评估得分的真实影响。 |
| [^55] | [EnMem: Experience as Intuitive Encoder Memory](https://arxiv.org/abs/2612.13219) | 提出EnMem框架，将可审计的显式经验库周期性编译为直觉交叉编码器记忆，实现20-39毫秒内的快速工具门控与候选排序，从而将规则编辑与快速执行解耦。 |
| [^56] | [Equal Layer Weights Are Not Enough: Layer Specialization in Deep kNN and Input-Adaptive Weighting under a Clean-Accuracy Budget](https://arxiv.org/abs/2612.13207) | 该论文发现DkNN中各层存在专门化分工——浅层更能保留对抗攻击下的鲁棒信号而深层承载干净准确率——因此用静态或输入自适应的不等权重替代等权重，可在极小的干净准确率代价下大幅提升DkNN的对抗鲁棒性。 |
| [^57] | [Discovering Circuits by Factorizing Weight-Activation Products](https://arxiv.org/abs/2612.13196) | 提出“反向因子追踪”（BFT）方法，通过非负矩阵分解分解权重-激活乘积，将训练好的神经网络的计算分解为从输出层回溯到输入层的可解释连接回路。 |
| [^58] | [Residual-Guided Adaptive Collocation Sampling for Solving PDEs Using the Derivative-Free Loss Method](https://arxiv.org/abs/2612.13183) | 提出了一种利用DFLM训练中已有的经验鞅残差的自适应配点采样策略SRD，通过残差控制候选移动尺度等机制，在高残差区域局部细化与全域探索之间取得平衡，从而更高效地分配有限的配点预算。 |
| [^59] | [Strength Lies in Difference: Complementary Information-Guided Anchor Multi-view Clustering](https://arxiv.org/abs/2612.13181) | 提出互补信息引导的锚点多视图聚类方法CIGA-MvC，以锚点为核心机制充分提取并整合多视图间的互补信息，通过互补独立性约束保留各视图的独特性，从而提升共识表示的表达能力与判别能力。 |
| [^60] | [GeoFedGNN: Unifying Urban Graph Federation through Ownership-Conditioned Transfer](https://arxiv.org/abs/2612.13178) | 提出了统一的联邦空间图学习框架GeoFedGNN，以“所有权决定迁移单元”为核心原则，同时支持垂直、水平和混合三种联邦模式下的城市图学习。 |
| [^61] | [From Supervision Scarcity to Scalable Practice: Structured LLM Feedback for Resistance-Aware Counselor Training](https://arxiv.org/abs/2612.13159) | 该论文提出端到端流水线，将资深督导的专家知识蒸馏为可本地部署的五模块结构化LLM反馈系统，并构建了包含10,100条真实阻抗场景回应的ResistanceFeedback数据集，微调后的开源14B模型在阻抗感知督导反馈任务上以67.4%准确率和61.7 macro-F1超越最强基线。 |
| [^62] | [Auditing the Value of Replay Preferences for Tool Routing in Language Agents](https://arxiv.org/abs/2612.13153) | 本文提出一种审计方法，仅凭每个请求的一次随机调用和最终结果即可估计重放偏好对语言智能体工具路由的价值，并刻画了摘要想精确保留全历史信息所需的充分必要条件及最优采样概率。 |
| [^63] | [HAT-GPT-S: A Structurally-Aware Foundation Model for Hierarchical Transaction Sequences](https://arxiv.org/abs/2612.13142) | 提出HAT-GPT-S基础模型，沿数据层级结构组合Transformer（因果编码器学习局部时间模式、双向编码器聚合实体级表示），通过数值化金额建模保持可加性，并借助分层分位数目标实现各层级预测的内在一致性。 |
| [^64] | [ReHedge: Replay-Enhanced Hedge for Active Learning Under Audited Annotation Budgets on Imbalanced Drifting Streams](https://arxiv.org/abs/2612.13138) | ReHedge通过在严格的预quential循环中耦合多深度Hedge预测器适应、令牌门控的预算结算、有界的类平衡重放更新以及基于逆倾向得分的标签获取策略，解决了不平衡漂移数据流在线主动学习中被选标签类别构成偏差和实际标注量偏离名义预算的双重问题。 |
| [^65] | [Execution-Constrained Action-Chunk Learning for Few-Episode Quadruped Locomotion Adaptation](https://arxiv.org/abs/2612.13137) | 提出了执行约束的动作分块学习框架（EC-Chunk接口与EC-SCAC离策略学习器），使四足机器人能在仅4-12个回合内安全适应未建模地形与负载变化，同时保持第0代行为等价、执行归因一致性与可审计性。 |
| [^66] | [Learning Which Mistakes Matter: Topology- and Repair-Aware Neural Large Neighborhood Search for Mixed-Integer Programming](https://arxiv.org/abs/2612.13129) | 该论文提出TRAIL-LNS框架，通过引入基于持续同调的可学习拓扑描述子来捕捉变量-约束图的长程结构，并结合修复感知分数衡量变量选择错误的不同修复代价，从而改进混合整数规划中的神经大邻域搜索破坏策略。 |
| [^67] | [Scaling Genomic Language Modeling with Unified Corpus and Evaluation in Bacteria](https://arxiv.org/abs/2612.13125) | 该论文构建了迄今规模最大的细菌基因组语言模型训练资源 BacCorpus（涵盖200亿条蛋白质序列、620万个基因组）和跨尺度综合评估基准 BacBench，并训练出 BacLM 模型，填补了细菌基因组学领域大规模预训练与评估资源的空白。 |
| [^68] | [Noise Features as a Regularization Mechanism in Random Forests: A Population Analysis of Tree Complexity and MDI](https://arxiv.org/abs/2612.13104) | 本文从理论上证明了向随机森林中添加噪声特征可通过降低树复杂度而起到隐式正则化作用，并分析了这种噪声特征对变量重要性度量MDI的影响。 |
| [^69] | [End-to-End Secure Aggregation for Lightweight signSGD Federated Learning](https://arxiv.org/abs/2612.13095) | 该论文提出了面向signSGD联邦学习的端到端安全聚合框架，以信息论安全的方式直接评估非线性多数投票多项式，仅暴露最终聚合符号、隐藏所有中间值，并借助基于MDS码的解码在用户掉线与份额损坏情况下精确恢复结果，同时通过分层安全乘法架构实现单轮在线执行。 |
| [^70] | [Parameter Recovery of Parallel-Residual Transformers under Finite Precision: Attack on Pythia-14M](https://arxiv.org/abs/2612.13092) | 该论文首次在标准32位精度下实现了对真实预训练Transformer模型Pythia-14M完整骨干网络的黑盒参数恢复攻击，无需真值泄漏即可通过低阶代数与多尺度精化方法恢复全部6层结构。 |
| [^71] | [False-Green-Aware AI Triage for Pedestrian Head-Protection CAE in Early Vehicle Design](https://arxiv.org/abs/2612.13080) | 该论文提出一种“假绿色”感知的AI分诊代理模型，用于在详细CAE分析之前对行人头部保护风险点进行保守的优先级排序，并揭示了一个关键方法论发现：平均HIC误差（MAE）在模型选择中可能误导决策——MAE更低的模型反而多产生了51%的假绿色（漏报）点。 |
| [^72] | [Impact of the shape parameter on the maximum likelihood estimator of the covariance matrix for the $t$- distributions](https://arxiv.org/abs/2612.13076) | 针对形状参数未知的矩阵变量t分布协方差矩阵MLE问题，提出代入策略，用Fisher信息度量距离显式刻画形状参数误设导致的渐近估计误差并给出上界，同时设计了三种估计形状参数的高效方法。 |
| [^73] | [Importance-Matrix Control and the Recovery of Unlearned Behavior in llama.cpp](https://arxiv.org/abs/2612.13071) | 研究发现llama.cpp量化所依赖的“重要性矩阵”可被第三方打包者操纵：即使从未接触过遗忘数据，攻击者也能利用公开问答对的梯度搜索出特定矩阵，从而在量化副本中恢复已被机器遗忘的行为，且没有任何常规校准文本（包括遗忘集本身）能天然产生这种矩阵。 |
| [^74] | [Temporal Causal Observability: Separating Persistent Causal State from Perceptual Access](https://arxiv.org/abs/2612.13053) | 该论文提出“时序因果可观测性”（TCO）框架，将持久的因果状态演化与随时间变化的感知访问分离开来，证明了单帧观测无法识别感知访问的可识别性边界，并提出RME方法来应对感知访问变化导致的表征学习失效问题。 |
| [^75] | [Beyond Imputation: Rethinking Matrix Multiplication under Missing Data](https://arxiv.org/abs/2612.13042) | 该论文提出缺失感知矩阵乘法（M3），无需先插补缺失数据，而是通过在每个坐标处对观测到的因子进行条件化直接估计矩阵乘积，在四种观测模式下均具有闭式解、O(rds) 计算复杂度，并在与15个基线方法的对比实验中表现优异。 |
| [^76] | [Training-free Schr\{"o}dinger bridge data generation: A convergence analysis](https://arxiv.org/abs/2612.13033) | 本文证明了一种无需训练的薛定谔–弗尔默采样器的收敛性，通过高斯混合正则化与基于Girsanov的相对熵论证，在温和条件下获得量化统计误差、正则化误差与时间离散化误差的显式Wasserstein误差界。 |
| [^77] | [Two-level preconditioning with Matrix-free NGOs](https://arxiv.org/abs/2612.13032) | 本文提出了一种计算更高效且可限制为对称或正定的神经格林算子（NGO）预条件子，用于离散线性偏微分方程，其训练过程无需求解任何偏微分方程，且性能可与标准数值方法竞争。 |
| [^78] | [Native Sparse Time Attention for High-Dimensional Multivariate Forecasting](https://arxiv.org/abs/2612.13030) | 提出原生稀疏时间注意力机制，在固定稀疏预算下随通道数线性扩展，实现高维多变量时间序列预测中的细粒度跨通道交互，并提供可调节的精度-计算权衡以支持更长上下文。 |
| [^79] | [Improving Human Traversal-Time Prediction by Learning Context-Dependent Walking Speed Dynamics](https://arxiv.org/abs/2612.13013) | 该论文在混合式人类行进框架中引入一种从近期行进上下文学习预测偏好行走速度的机制，使模型能根据累积消耗与恢复动态调整步速，在1,616条GPS徒步轨迹上显著改进了徒步行进时间的预测。 |
| [^80] | [Learning to Cooperate with Emergent Reputation and Consequence Reasoning](https://arxiv.org/abs/2612.12999) | 提出LERC框架，使智能体能够从交互经验中涌现式地学习声誉评估规则与行为策略，并通过后果感知推理捕捉行为与社会评价之间的反馈关系，从而摆脱对预设声誉规范的依赖，在更现实的场景中学习合作。 |
| [^81] | [Observation-Guided Test-Time Refinement in Singularity Space](https://arxiv.org/abs/2612.12979) | 该论文提出在奇点空间表示下，仅利用测试时可获得的观测（甚至是退化的观测），通过自适应的由粗到细算法对粘性Burgers激波的重构预测进行测试时细化，无需重新训练或额外的学习模块。 |
| [^82] | [Convergence of Gradient Descent for Wide Shallow Networks in an Inverse Wave Source Problem with Interior Observations](https://arxiv.org/abs/2612.12975) | 本文首次针对具有内部观测的反波源问题给出了理论优化保证，证明了当双神经网络足够宽且步长选择适当时，梯度下降能以高概率将正则化经验损失收敛至零。 |
| [^83] | [SP-OPD: Safety-Preserving On-Policy Distillation via Gradient-Guided Token Masking](https://arxiv.org/abs/2612.12969) | 该论文提出SP-OPD方法，通过梯度引导的词元掩码在在线策略蒸馏过程中保持大语言模型的安全性，解决了仅用良性任务数据训练也会导致模型对有害查询服从性增加的安全退化问题。 |
| [^84] | [Parallel Constraint Solvers in Practice: Non-Linear Scaling and Prediction Barriers](https://arxiv.org/abs/2612.12967) | 本研究在1,500个MiniZinc实例上评估了四个并行约束求解器，发现并行化虽常提升性能但存在大量性能回退，且机器学习对并行化收益的预测主要依赖问题族信息和简单的实例难度度量，凸显了提前预判并行收益的困难。 |
| [^85] | [Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving](https://arxiv.org/abs/2612.12957) | QScientist是首个完全自动化的智能体框架，无需人工干预即可自动发现针对特定部署环境定制的新型LLM量化方案，并与GPU内核协同设计以充分利用硬件原语，在多个下游基准上超越了现有最先进量化方法的帕累托前沿。 |
| [^86] | [SEAS: Sequential Evidence Accumulation with Anytime-Valid Stopping for Microscopic Waterfowl Down and Feather Classification](https://arxiv.org/abs/2612.12943) | 该论文提出SEAS方法，通过保留原始分辨率图像块的高频细节、按信息量排序依次读取图像块，并采用任意时有效的序贯证据累积停止准则，高效准确地解决了显微水禽羽绒羽毛分类中图像缩放丢失关键细节与诊断区域稀少的问题。 |
| [^87] | [Advancing broad learning through structured feature generation](https://arxiv.org/abs/2612.12941) | 本文提出结构化宽度学习系统（SBLS），通过引入结构化随机基为潜在特征提供归纳偏置，促进神经元专门化并减少特征冗余，从而在分类和回归任务上超越经典BLS。 |
| [^88] | [Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention](https://arxiv.org/abs/2612.12939) | 该论文提出无需训练的Corrected Fisher状态剪枝方法，利用每个头的记忆长度纠正有限校准窗口导致的Fisher重要性低估偏差，从而在线性注意力剪枝中有效保护长记忆头的检索性能。 |
| [^89] | [Sharp Minimax Regret for General Classes with Unbounded Weights](https://arxiv.org/abs/2612.12938) | 本文利用解析组合数学工具对Shtarkov和进行精确分析，从而在无界d维权重条件下，对包含probit函数在内的一般专家类的对数损失极小极大遗憾给出了精确到二阶渐近的刻画。 |
| [^90] | [Poisson-Kernel Attention Initialization for Sparse MoE Pretraining](https://arxiv.org/abs/2612.12933) | 该论文提出一种基于泊松核、无需超参数的多尺度注意力初始化方法，利用RoPE频率层级初始化query-key偏置并缩放输出投影，有效解决了稀疏MoE预训练中浅层专家过早停止更新的问题，并以显著更少的训练token达到基线验证损失。 |
| [^91] | [VALLEY: Saddle-Free Quasi-Newton Search for Gravitational-Wave Detector Design](https://arxiv.org/abs/2612.12932) | VALLEY是一种每步仅需一次梯度查询的高效无鞍点拟牛顿信赖域优化方法，能够处理刚性非凸可微目标，并在Learn2Design-2026引力波探测器设计竞赛的最终评估中夺得第一名。 |
| [^92] | [A Differentiable Polar Histogram Front End for Ultra-Lightweight Medical Image Classification](https://arxiv.org/abs/2612.12899) | 本文提出可微极坐标直方图前端PolarHist-Net，通过显式编码局部边缘与纹理结构信息，仅用约1.5万参数和0.0158 GFLOPs的超轻量网络即可在20个医学影像数据集上保持有竞争力的分类性能。 |
| [^93] | [KDBoost: Probabilistic Boosting with Domain Kernels for Interpretable Scientific Prediction](https://arxiv.org/abs/2612.12893) | KDBoost在单一似然框架下联合拟合协变量依赖的预测分布与领域核高斯过程，让提升树处理表格协变量、领域对象保留原生形式，并提供反映查询点与训练数据距离的不确定性估计。 |
| [^94] | [The Radiant Dissent of Gradient Descent Methods](https://arxiv.org/abs/2612.12891) | 该论文提出了一种针对凸光滑目标的加速优化方法，在每次迭代仅使用一次梯度的条件下，能够自适应地匹配 $k$ 个候选几何结构中最优的加速收敛率（仅相差对数因子），并借助一种只需损失与提示之差有界的比较者自适应在线线性优化算法实现这一目标。 |
| [^95] | [Depth Is Not Enough: Compositional Generalization in Looped Transformers](https://arxiv.org/abs/2612.12889) | 本文通过构建一个语法推断难度逐步递增的任务阶梯（从前缀扫描到序列化算术树），系统研究了循环Transformer的组合泛化能力，并借助提供操作数位置的方法揭示了组合失败源于语法推断而非语法执行。 |
| [^96] | [RouteNAM: Source-Attributed Additive Probabilistic Forecasting on Dynamic Graphs](https://arxiv.org/abs/2612.12883) | RouteNAM 是一种动态图概率预测模型，它通过少量学习到的“概念”以显式概率路由历史观测，并将每个概念的标量总结映射为对预测分布参数的独立可加效应，使“预测依赖了哪些历史观测、每个观测如何改变分布”的解释成为其计算本身的一部分。 |
| [^97] | [When Early Gains Mislead: Distributional Warmup, Checkpoints, and the Risk of Choosing a Training Regime](https://arxiv.org/abs/2612.12855) | 本研究考察分布预热（在前几个epoch为参数随机分配学习率）带来的早期误差降低能否在实际选择的模型检查点中保持，结果在验证集选择的检查点上未能确立相对对照组的平均优势，警示早期收益可能误导训练方案的选择。 |
| [^98] | [Which ELBO Do We Actually Use? On Posterior Factorizations in Variational Autoencoders with Gaussian Mixture Priors](https://arxiv.org/abs/2612.12847) | 该论文比较了带高斯混合先验的变分自编码器中多种后验因子分解所对应的ELBO目标，将ELBO分解推广为“共同项+单一非负间隙项”的形式，并将单样本估计器归为三种模式，从而揭示某些论文实际优化的目标与其声称的因子分解并不一致。 |
| [^99] | [TopoLearner: Topological Continual Learning for Large Language Models](https://arxiv.org/abs/2612.12846) | TopoLearner利用持续同调和Wasserstein距离度量注意力投影矩阵的结构变化，识别并选择性冻结结构敏感的组件，从而在大语言模型持续学习中缓解灾难性遗忘并降低训练成本。 |
| [^100] | [RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research](https://arxiv.org/abs/2612.12838) | 该论文提出RSI-Exam 1.0基准，通过六个领域共80项公开与私密研究任务，让智能体限时改进已可运行的方法，再用独立验证器在隐藏输入上执行提交结果，首次系统性地衡量LLM智能体递归自我改进的泛化能力。 |
| [^101] | [Interruption Is Negative Help: A Saved-Effort Currency for Proactive Personalized Assistance](https://arxiv.org/abs/2612.12824) | 该论文提出SAVE决策框架，将帮助与打断统一用“节省努力”（用户不必执行的步骤数，打断计为负值）这一货币来衡量，从用户角度决定主动式个人助理应预执行多少步骤，并可直接从日常使用日志学习、无需模拟器。 |
| [^102] | [Rethinking Masking Policies for Federated Masked Image Modeling under Data Heterogeneity](https://arxiv.org/abs/2612.12804) | 该论文通过理论分析确立掩码策略是数据异构下联邦MIM鲁棒性的关键因素，并提出结合原型引导掩码与自适应重建加权的即插即用框架FedProtoMask，以解决non-IID客户端间随机掩码不一致的问题。 |
| [^103] | [Capturing Inter-Task Reinforcement Learning Dynamics for Adaptive Task-Sampling](https://arxiv.org/abs/2612.12802) | 该论文提出 DynATS，一种通过进化策略学习、能够捕捉任务间学习动态的自适应任务采样器，在多任务强化学习中平均样本效率优于现有的采样策略。 |
| [^104] | [Time reversal of Volterra generative diffusion models](https://arxiv.org/abs/2612.12799) | 本文提出了由高斯沃尔泰拉噪声过程驱动的生成式扩散模型的精确封闭形式时间反转理论，证明其可由带时间变换和记忆积分的标准扩散模型完全描述，并以封闭形式给出条件版本，实现了沃尔泰拉路径的高效后验采样。 |
| [^105] | [Three at a Time, in Linear Time: Trimodal Attention from the Kernelizable MLSVD](https://arxiv.org/abs/2612.12796) | 基于可核化多线性SVD推导出的三模态注意力块将三模态交互的计算与内存开销从O(N³)降至线性规模，能处理24倍更长的序列，且在单层学习三线性交互上大幅超越交叉注意力。 |
| [^106] | [Learning Distance between Mathematical Expressions](https://arxiv.org/abs/2612.12785) | 本文提出使用孪生网络这一深度学习模型来学习数学表达式之间的距离，以替代传统的字符串匹配算法，从而实现相似数学表达式的检索。 |
| [^107] | [Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning](https://arxiv.org/abs/2612.12774) | 该论文提出Forget-Me-Not架构，通过基于注意力分数的记忆管理、里程计位姿标记和辅助预测头三种机制，为人形机器人的强化学习策略提供可跨越数秒乃至数分钟的长期视觉记忆，以应对真实世界高度部分可观测的挑战。 |
| [^108] | [Duet: Physics-Inspired Dual-Stream Recurrent Learning for Coupled Pressure-Velocity Fields](https://arxiv.org/abs/2612.12770) | Duet 提出了一种物理启发的双流递归神经求解器，首次将原生单元递归传播、压力与速度分离的场特定潜流及非对称跨场交换相结合，以线性时间在大型非结构化网格上高效学习压力-速度耦合场。 |
| [^109] | [Do Empathy Rewards Reflect Real Users?](https://arxiv.org/abs/2612.12758) | 该研究通过3,946段真实用户对话和29次GRPO训练实验发现，咨询奖励模型对回复的排序与真实用户反应仅处于随机一致水平，而基于用户反馈学习的奖励表现更好，且不同奖励信号会引导出截然不同的对话策略。 |
| [^110] | [Physics-Informed Learning for Degenerate Inverse Design of Surface Acoustic Wave Resonators](https://arxiv.org/abs/2612.12738) | 该论文提出一种物理信息驱动的多头神经网络方法，利用“IDT与反射器间隙半波长平移恢复相位”和“反射随反射器长度饱和”等物理规律进行监督，从而解决声表面波谐振器逆设计中多解简并问题，并生成满足目标导纳与几何约束的完整器件版图。 |
| [^111] | [Stein Transport for Generative Data Augmentation](https://arxiv.org/abs/2612.12733) | 该论文提出一种基于Stein算子与概率传输的非参数生成建模方法，借助Ornstein-Uhlenbeck概率路径将传输场学习转化为可求解的条件回归问题，并在再生核希尔伯特空间中获得闭式核岭回归解，无需评估目标密度或其梯度即可从少量样本生成额外数据。 |
| [^112] | [FedCMK: Prototype-Guided Classifier Training and Residual Correction for Label-Skewed Federated Learning in IoT](https://arxiv.org/abs/2612.12730) | FedCMK通过将熵缩放且经质量加权的原型相似度分数注入分类器logits，并结合全局与本地双教师模型的标签掩码蒸馏以及残差决策校正，有效解决物联网联邦学习中的标签偏斜问题。 |
| [^113] | [VESPER: Variable-Specific Regularization for Enhancing Predictive Performance in Tabular Deep Learning](https://arxiv.org/abs/2612.12720) | VESPER提出了一种根据输入变量特性进行自适应正则化的框架，通过融合梯度提升机、结构因果模型等外部模型的分析结果，在不移除特征的前提下抑制弱相关特征带来的噪声，从而提升表格深度学习模型的预测性能。 |
| [^114] | [BayesianAgent: Guiding Agentic Evolution with Bayesian Optimization](https://arxiv.org/abs/2612.12718) | 该论文提出BayesianAgent，利用高斯过程学习扩展收益及其不确定性，并通过联合汤普森采样在候选之间智能分配有限的实验预算，从而用贝叶斯优化指导智能体的迭代演化。 |
| [^115] | [Advances in Neural Optimal Transport](https://arxiv.org/abs/2612.12713) | 本论文提出四项神经最优传输方法创新——Monge gap、非平衡传输扩展、基于条件流匹配的 GENOT 以及 Gromov-Monge gap——并将理论分析与单细胞生物学、域转换和表示学习等应用相结合。 |
| [^116] | [Combining Sequence Alignments and Protein Embeddings Before Clustering: a Species-Aware Graph Reweighting](https://arxiv.org/abs/2612.12705) | 提出一种在聚类前将序列比对得分与蛋白质语言模型嵌入相结合的物种感知图重加权方法，使序列相似性网络也能捕捉到远缘同源蛋白，从而改进蛋白质功能注释。 |
| [^117] | [Adaptive Contextual Calibration for Demonstration Shortcuts in In-Context Learning](https://arxiv.org/abs/2612.12704) | 该论文提出自适应上下文校准（ACC）框架，利用轻量级神经网络将校准过程转化为黑盒前向计算，克服了传统固定模板和静态先验校准方法在复杂多样化提示场景下适应性差、性能下降的问题。 |
| [^118] | [Gannet: Accelerating Full-Batch GCN Training on Multi-SLR FPGAs](https://arxiv.org/abs/2612.12701) | 该论文提出了Gannet，一种基于多SLR FPGA的节能加速器，在不依赖采样近似的情况下克服内存带宽瓶颈，实现了图卷积网络（GCN）全批次训练的高效加速。 |
| [^119] | [TS-Merging:Temporal Feature-Aware Dynamic Model Merging for Time Series Forecasting](https://arxiv.org/abs/2612.12700) | 提出了TS-Merging，一种时序特征感知的动态模型合并方法，通过轻量级路由器根据输入窗口的局部时间特征动态整合多个专家模型的互补知识，并利用相邻窗口的连续性通过批次级路由提升效率，解决了现有模型合并方法在时间序列预测中难以实现窗口级适配和跨专家知识整合的问题。 |
| [^120] | [The PFAD Not Taken: Characterizing Polysemanticity via Feature Affine Decomposition](https://arxiv.org/abs/2612.12690) | 本文提出PFAD方法，通过将硬路由的仿射模型混合拟合到神经特征在采样数据上的响应来刻画多义性，并引入有效分解秩（EDR）量化组件数量，实验表明该方法能发现被最强激活样本掩盖的响应模式。 |
| [^121] | [Graph-Aware Subspace Clustering for Near-Infrared Spectrometer Analysis](https://arxiv.org/abs/2612.12687) | 本文提出图K-子空间方法，通过结合空间图正则化的子空间并集拟合来对近红外光谱数据进行聚类，克服了现有方法独立处理像素或对调参高度敏感的缺陷，为谷神星VIR光谱数据的表面单元分析提供了新方案。 |
| [^122] | [Laplacian Moment Features for Graph Neural Networks with Applications to Telecommunications Fraud Detection](https://arxiv.org/abs/2612.12686) | 该论文提出基于Hodge拉普拉斯算子的有限次幂拉普拉斯矩作为多尺度高阶结构特征来增强图神经网络表示，能够捕捉中间尺度的结构信息并连接全局拓扑不变量（贝蒂数），并应用于电信欺诈检测任务。 |
| [^123] | [Adaptive SLM-Based Guardrails via Hybrid Loss LoRA Fine-tuning for Adversarial Robustness](https://arxiv.org/abs/2612.12682) | 该论文提出一种基于小型语言模型冻结特征提取与混合损失（监督对比学习+交叉熵）LoRA微调的轻量级自适应防护栏框架，能在新攻击出现导致基线性能下降时快速恢复超过95%的原始性能。 |
| [^124] | [LatentShield: Composable Latent Multi-Agent Systems with Decision-Boundary Monitoring](https://arxiv.org/abs/2612.12681) | 该论文提出LatentShield框架，将多智能体工作流划分为内部以潜空间通信、跨边界仅传递文本消息的多智能体决策单元（MDU），并在每个决策节点生成输出前通过可训练读出模块监控潜轨迹以预测有害合规风险，兼顾潜空间通信效率与安全性。 |
| [^125] | [Nothing to Attend To: Redundancy, Not Synergy, in Multimodal Molecular Property Prediction](https://arxiv.org/abs/2612.12678) | 该论文通过大规模严格实验证明，在多模态分子性质预测中，化学语言模型与图编码器携带的是冗余而非互补信息，跨模态注意力等融合机制并不能带来可靠增益。 |
| [^126] | [Quantifying Feature Criticality in Decision Trees: Complexity and Algorithms (Extended Version)](https://arxiv.org/abs/2612.12674) | 该论文提出基于均匀采样和尺寸平衡采样的两种特征关键性概率来量化决策树中特征的重要性，证明了其精确计算是 #P-难的，并开发了实用的 CNF 编码来应对这一计算难题。 |
| [^127] | [RAEM: Retrieval-Aware Episodic Memory with Hindsight Credit Assignment for Long-Horizon Robotic Manipulation](https://arxiv.org/abs/2612.12668) | 该论文提出RAEM框架，通过轻量级语义索引按含义而非时间顺序整合与检索关键帧，并将关键帧的写入和释放决策建模为强化学习动作，利用事后奖励进行信用分配，从而提升长时程机器人操作中情景记忆的有效性。 |
| [^128] | [ProcessLID: Step-wise Internal Reward in LLM Reasoning via Local Intrinsic Dimension](https://arxiv.org/abs/2612.12665) | ProcessLID是一种免训练的表示方法，利用局部内在维度为LLM数学推理生成准确的步骤级正确性信号，无需外部评判器或过程奖励模型即可在多个基准上达到最先进的步骤级和结果级性能。 |
| [^129] | [RADI: Reasoning Anchor Guided Implicit Chain-of-Thought Distillation for Conversational Stance Detection](https://arxiv.org/abs/2612.12649) | RADI框架通过结构化思维链提示将对话立场检测分解为三个推理阶段，并从教师模型中提取各推理阶段边界处隐藏状态作为“推理锚点”进行蒸馏，使学生模型隐式内化多步推理能力，从而在避免显式理由生成开销的同时提升对话立场检测性能。 |
| [^130] | [S2B-STAR: From Counterfactual Shadows to Boundary Feedback in Safe Reinforcement Learning](https://arxiv.org/abs/2612.12642) | 提出S2B-STAR这一无模型方法，通过反事实影子审计与边界数据收集，将无法执行的高风险动作转化为可用的训练反馈，从而在安全强化学习中实现执行前的风险预判。 |
| [^131] | [Quantized Models That Think Too Long: A Think-Budget Remedy for Speedup Dilution](https://arxiv.org/abs/2612.12635) | 本文发现量化会使推理模型的“思考终止符”更难被触发，导致思考变长而稀释加速收益，并提出无需训练、无需改动的Think-Budget+No-Rep方案，将思考长度削减24-43%，实现约1.31-1.77倍解码加速且准确率不降。 |
| [^132] | [Useful Complementarity in Vehicle Re-Identification: Accuracy and Computational Cost](https://arxiv.org/abs/2612.12596) | 该论文通过解耦联合训练、特征聚合与描述符导出接口的作用，提出了一种面向部署的评估协议来权衡车辆重识别中多分支特征互补带来的精度收益与计算存储成本，并据此构建了兼顾精度与效率的双编码器模型。 |
| [^133] | [Beyond Reconstruction Error: Evaluating Missing-Channel EEG Recovery by Prediction Preservation in Brain-Computer Interfaces](https://arxiv.org/abs/2612.12584) | 该研究发现EEG缺失通道重构方法的优劣排名取决于评估标准——按信号误差与按解码器预测保持性评估会得出不同结论，因此在脑机接口中应以预测保持性而非仅凭重构误差来选择和评估通道恢复方法。 |
| [^134] | [HarnessNet: From Engineered Harnesses to Unified Neural Feedback Control](https://arxiv.org/abs/2612.12582) | HarnessNet提出了一种神经反馈控制器，在冻结LLM的同时学习智能体框架的控制逻辑，使其能在每一步动态决定调用模型、执行命令、读取环境输出或终止，并支持精确复用先前的输出，从而突破了传统手工设计框架在部署后固定不变的局限。 |
| [^135] | [Learning tilt intensity and direction in end-to-end portfolio optimization with dual-space governance](https://arxiv.org/abs/2612.12578) | 提出GovE2E双空间治理框架，使端到端投资组合优化能够直接学习倾斜强度与方向，同时缓解信号尺度漂移与风格暴露过大的问题。 |
| [^136] | [LiTe: A Linear Probe Is Enough to Stop Latent Reasoning](https://arxiv.org/abs/2612.12575) | LiTe 仅用一个含 d+1 个参数的线性探针作为即插即用的停止门控，即可在潜在思维链推理中平均减少 30%（最高 73%）的推理步骤，且准确率损失不超过 0.31 个百分点，同时降低端到端延迟。 |
| [^137] | [From Generalization to Adaptation: Rolling-Origin Subject-Specific Continual Learning for EEG Foundation Models](https://arxiv.org/abs/2612.12572) | 本文从持续学习视角提出面向EEG基础模型的滚动起点受试者内适应基准与ROSA方法，通过保留时间顺序结构实现时间漂移下固定标签解码的可复现评估。 |
| [^138] | [E-CONAN for Textual Generative Models Evaluation, SAMER as a Case Study](https://arxiv.org/abs/2612.12570) | 本文提出E-CONAN语义评估框架，利用文本蕴含任务来评估文本简化模型的语义一致性，并提供了“语义逻辑准确性”二元指标和基于置信度的指标两种评估方法，以克服传统词汇/句法重叠指标（如ROUGE、BLEU）无法衡量语义一致性的缺陷。 |
| [^139] | [Resolvent-memory learning for neural operators](https://arxiv.org/abs/2612.12568) | 该论文提出预解式记忆学习（RML），将学习到的空间生成元转化为显式响应机制以处理记忆依赖的场演化，并通过联系残差放大与记忆耗散的充分约束，在达西流和长时程流固耦合预测中将大误差案例与预测误差至少降低50%。 |
| [^140] | [Quantifying Neurophysiological Interpretations of Decoding Models for EEG-Based Brain-Computer Interfaces](https://arxiv.org/abs/2612.12559) | 本文提出NIFE框架，将EEG深度学习解码器的神经生理学验证从主观的视觉检查转变为量化和可证伪的检验，通过脑区信息检测、归因评分对照和准确率依赖性测试来确认解码器是否真正依赖预先设定的神经生理学机制。 |
| [^141] | [Match While Alive: A Survival View of On-Policy Trajectory Distillation](https://arxiv.org/abs/2612.12553) | 该论文将在线策略蒸馏重新表述为具有潜在生存时间的生存问题，提出基于Cox比例风险模型的Cox-OPD方法，通过累积风险对匹配目标进行加权，解决了教师监督在不同轨迹上相关性不一致的问题。 |
| [^142] | [Verifiable CryptoNets: Proving Neural-Network Inference on Encrypted Data](https://arxiv.org/abs/2612.12546) | 该论文提出“可验证CryptoNets”，将公开可验证FHE与神经网络推理相结合，使服务提供商在加密数据上进行模型推理的同时生成简洁证明，从而在保证客户端输入机密性的前提下确保预测结果的完整性。 |
| [^143] | [Causal Decomposition of Group Differences: Identification Regimes, Optimal Coupling, and Doubly Robust Estimation](https://arxiv.org/abs/2612.12544) | 该论文为模型无关分解（MAD）建立了三种因果识别机制，证明MSD耦合对应最小变化的协变量干预，并提出了交叉拟合的双重稳健估计方法，使群组差异分解具有明确的因果含义。 |
| [^144] | [Do Mixture-of-Experts Transformers Repair Routing Errors?](https://arxiv.org/abs/2612.12529) | 本研究通过将错误路由与相同规模的随机噪声进行对比实验，发现MoE模型并不存在真正的自我修复能力，归一化和共享专家是减轻路由错误损害的关键组件。 |
| [^145] | [Blind spots and strengths of LLMs in predicting chemical reaction conditions and incompatibilities](https://arxiv.org/abs/2612.12524) | 该论文设计了对抗性基准和往返预测两项测试来评估大语言模型预测化学反应条件的能力，发现前沿LLM在识别官能团不相容性陷阱方面优于最先进的机器学习模型QUARC，同时揭示了其在立体化学等方面的盲点。 |
| [^146] | [Fast and Physically Validated Fourier Neural Operator Surrogate for Skyrmion Breathing Dynamics](https://arxiv.org/abs/2612.12522) | 本文开发了一种基于傅里叶神经算子（FNO）的机器学习代理模型，能够快速且经物理验证地准确预测时变垂直磁各向异性下斯格明子呼吸动力学的完整磁化演化。 |
| [^147] | [FalOTS: Orthogonal Target-Aware SAM for Federated Active Learning Under Global Class Imbalance](https://arxiv.org/abs/2612.12503) | 该论文提出FalOTS，一种目标感知的SAM优化器，通过在联邦主动学习的本地训练中显式纠正全局标注类别先验与目标类别先验之间的不匹配，从而在全局类别不平衡条件下提升全局模型的性能。 |
| [^148] | [Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution](https://arxiv.org/abs/2612.12500) | Rosetta 是一个通过四阶段强化学习训练的 LLM 反编译优化模型家族，其利用沙箱内结合差分模糊测试与内存安全检查的四门验证器进行奖励评分，能将反编译伪代码重写为行为一致、可读且不掩盖安全漏洞的 C 代码。 |
| [^149] | [Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation](https://arxiv.org/abs/2612.12496) | 提出GCP-CV——一种无标签的空间GNN验证设计，通过刻画满足相同空间约束的不同折划分方案所引起的训练-测试图上下文残余差异，弥补传统仅依据留出集几何进行验证的不足。 |
| [^150] | [A False Sense of Security: How FLAME Collapses into a Biased Update-Norm Filter](https://arxiv.org/abs/2612.12487) | 本文通过几何分析与实证审计揭示联邦学习防御方法FLAME实际上结构性地坍缩为带偏见的更新范数过滤器，造成虚假的安全感，并据此提炼出一套简洁的审计协议。 |
| [^151] | [DepM$^3$: Modality-Agnostic Mixture-of-Experts with Mamba for Depression Detection](https://arxiv.org/abs/2612.12477) | 该论文提出DepM$^3$框架，将基于Mamba的长程时间建模与两阶段模态感知专家混合机制相结合，实现了在模态缺失情况下依然鲁棒的多模态抑郁症检测。 |
| [^152] | [D-Mapper: A Diffusion-based Framework for Aligning Assignment and Optimization Spaces in Integer Program Solution Generation](https://arxiv.org/abs/2612.12469) | D-Mapper提出了一种基于离散扩散模型的新型框架，通过新颖的映射器模块自适应地调节并注入优化引导，有效对齐学习到的赋值空间与目标优化空间，从而显著提升整数规划解生成的性能。 |
| [^153] | [Certunda: Certified Rounding for Bit-Identical LLM Inference Across Independent Implementations](https://arxiv.org/abs/2612.12468) | 该论文提出 Certunda，通过“正确舍入推理”规范使任何符合规范的 LLM 实现都能产生比特级完全一致的输出，从而独立于核函数、批处理、并行策略和 GPU 硬件地解决不同实现间的数值不一致问题。 |
| [^154] | [Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2612.12461) | 提出 VR-WhitenLoRA，通过方差恢复的关联右白化克服低秩压缩引发的“截断离群方差陷阱”，以约 211 MiB 的极小内存开销实现无需重放的持续 LoRA 微调，在抑制遗忘的同时保护数学推理等基础能力。 |
| [^155] | [Flexible Neurosymbolic Inference via Multiple Bayesian Network Factorizations](https://arxiv.org/abs/2612.12455) | DistFormer通过一个神经估计器参数化的多个贝叶斯网络分解来建模多元联合分布，实现精确推理与快速近似之间依赖查询的灵活权衡，使神经符号推理能够扩展到精确推理不可行的大规模场景。 |
| [^156] | [Kinex: One Self-Improving Agent for Every Robot](https://arxiv.org/abs/2612.12448) | Kinex 是一个为任意基础模型配备的通用自改进机器人控制框架，通过设备层、执行层和技能层的三层架构以及统一世界时钟实现仿真到现实的对齐，使智能体能够在仿真和真实世界中操控多种机器人形态并持续积累经验。 |
| [^157] | [Unified Neural Population Tokenization for Generalizable Decoding Across Recording Conditions](https://arxiv.org/abs/2612.12440) | 提出了不含任何会话、受试者或神经单元特定参数的统一标记器（UT），通过共享时间编码器与神经元维度池化，首次实现零样本跨会话的神经解码泛化。 |
| [^158] | [Unlocking Agentic AI for Autonomous Accelerator Tuning and Complex Task Orchestration: Experimental Demonstration of New Capabilities Across Three Facilities](https://arxiv.org/abs/2612.12438) | 该论文提出用基于大语言模型和Osprey框架构建的AI智能体来弥合加速器在线优化器的“编排差距”，由智能体自主完成任务选择、变量与算法超参数设置等决策并驱动优化器，在包括LCLS在内的三个加速器设施上通过实验验证了其新能力。 |
| [^159] | [SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents](https://arxiv.org/abs/2612.12436) | SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。 |
| [^160] | [RiboLoop: A parameter-efficient and interpretable RNA foundation Model](https://arxiv.org/abs/2612.12434) | RiboLoop是一种参数高效且可解释的RNA基础模型，通过重复应用共享Transformer层实现深层计算，以约1/260的参数量超越40B参数的Evo 2模型，在零样本突变效应预测、二级结构预测和蛋白质结合预测等任务中均表现领先。 |
| [^161] | [Expressivity Gains and Frozen-KV Bottlenecks in Looped Transformers](https://arxiv.org/abs/2612.12433) | 循环Transformer的表达能力优势来自跨循环的并行上下文更新，而冻结KV缓存虽能将注意力计算降至线性复杂度，但在需要精细跨循环上下文交互的任务上会造成推理能力损失。 |
| [^162] | [Contact as a Unified World-Model Interface for Humanoid Whole-Body Interaction](https://arxiv.org/abs/2612.12429) | ContactWM提出用成对接触token作为统一的世界模型接口来表示环境，使模型能够在碰撞前预判接触、从同一表示同时预测机器人与物体状态，从而高效实现人形机器人全身交互的运动跟踪。 |
| [^163] | [Vista: A Detect-then-Verify Framework for Zero-Shot Multivariate Time Series Anomaly Detection](https://arxiv.org/abs/2612.12423) | Vista是一个无需训练的“先检测后验证”框架，先用固定统计检测器库进行高召回率异常初筛，再由LLM基于局部与跨通道证据进行验证，从而实现零样本多元时间序列异常检测。 |
| [^164] | [Leading Constants for Random-Order Submodular Maximization over $p$-Systems](https://arxiv.org/abs/2612.12415) | 本文提出一种单遍随机顺序算法，在多项式时间与近线性内存下，将 $p$-系统约束下次模最大化的近似因子首项常数从 2 改进为 $e/(e-1)\approx 1.58$，并适用于线性、单调与非负次模目标函数。 |
| [^165] | [Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models](https://arxiv.org/abs/2612.12407) | 该研究将确证理论中的贝叶斯相关性度量引入大语言模型评估，通过对六个系列共 27 个指令微调模型的实验，证明相关性得分 R(Y,X) 在区分健全论证与不健全论证方面优于条件概率 P(Y|X)，并量化了两种度量之间的重叠与吸收关系。 |
| [^166] | [CookLab: Benchmarking Multimodal Perception of Evolving Physical and Chemical Processes](https://arxiv.org/abs/2612.12352) | CookLab以烹饪为受控实验场景，提供了26.86小时的同步视觉、热成像、声学、嗅觉、湿度和温度多模态测量数据，填补了现有基准在嗅觉感知和连续过程演化建模方面的空白，可用于评估模型对演化物理化学过程中可见与隐藏状态的感知能力。 |
| [^167] | [Route Choice as Generative Modeling: On the Equivalence and Generalization of Logit Route Choice via Generative Flow Networks](https://arxiv.org/abs/2612.12346) | 本文证明生成流网络在可加成本下与Logit路径选择分布精确等价，建立了生成建模、强化学习与交通科学之间的三方等价关系，并通过非可加奖励函数将路径选择建模推广到能捕捉路径级特征的更一般情形。 |
| [^168] | [Residual-Aware Sparsification and Pruning: Protecting Principal Subspaces During Sparsification or Pruning](https://arxiv.org/abs/2612.12340) | 提出无需训练的RASP方法，通过将权重矩阵分解为受保护的低秩主成分与残差部分、仅对残差进行稀疏化或剪枝来保护主奇异方向，在50%稀疏度下相比GRIFFIN、WANDA和TEAL显著提升生成性能。 |
| [^169] | [Inferential Theory of Learning as a Framework for Test-Time Computation in Foundation Models](https://arxiv.org/abs/2612.12325) | 本文提出将Michalski的学习推断理论（ITL）作为概念框架，用以刻画基础模型在部署时通过提示、检索、工具调用、多步推理等测试时干预所进行的超越归纳的多策略、目标导向推理。 |
| [^170] | [Synthetic-to-Real Ear Tag Detection and Reading for Swine Re-Identification and Long-Term Tracking](https://arxiv.org/abs/2612.12321) | 提出了 SwineTagNet 与 RosterID：前者利用合成图像训练耳标定位器、结合预训练读取器，无需人工标注耳标数据；后者将稀疏的耳标读取结果与任意跟踪器的匿名轨迹结合，按已知名册离线地为轨迹片段分配身份，从而实现群养猪只的重识别与长期跟踪。 |
| [^171] | [EconSecBench: Benchmarking the Economic Security of LLM Agents](https://arxiv.org/abs/2612.12320) | 该论文提出了包含48个场景的EconSecBench基准，评估发现10个大语言模型智能体在对抗性商业交互中均会遭受经济损失（损失率达5.6%至74.3%），其中9个模型即使在正常场景下也会亏损，凸显了智能体经济安全性研究的必要性。 |
| [^172] | [Calibrated uncertainty for AI agents on a re-implemented qubit system-identification benchmark: a conformal study](https://arxiv.org/abs/2612.12317) | 该论文通过自行重新实现的单量子比特系统辨识基准QLB-mini发现，AI智能体的不确定性区间实际覆盖率远低于其声称的90%（分布内仅0.569），而标准共形校准虽能恢复平均覆盖率，却掩盖了不同实验卡片族之间以及分布偏移下的严重覆盖差距。 |
| [^173] | [RaPID: A Zero-Shot Radiation Pattern Surrogate Model Using Artificial Intelligence for Phased Array Antenna Design](https://arxiv.org/abs/2612.12307) | 本文提出开源的物理信息驱动AI代理模型RaPID，仅需廉价的小型阵列数据训练即可对任意规模的二维相控阵天线辐射方向图实现零样本预测，无需针对新阵列规模重新训练，并考虑了互耦等杂散辐射效应。 |
| [^174] | [Robustness in Foundation Models](https://arxiv.org/abs/2612.12299) | 本文提出了基础模型鲁棒性的统一框架，将鲁棒性划分为先验、后验和事后三种互补范式，强调鲁棒性应贯穿从预训练到部署和人机交互的整个模型生命周期。 |
| [^175] | [Behavior-Informed Student Modeling in Programming Practice](https://arxiv.org/abs/2612.12297) | 该研究在编程实践的知识追踪中引入提交时间、编译错误等行为信息以改进DKT模型，发现尝试层级信号对下次尝试预测的提升最大且跨学期泛化良好。 |
| [^176] | [CoDyClust: Constrained Dynamic Clustering for Microblog Streams](https://arxiv.org/abs/2612.12291) | 提出了约束动态流聚类方法 CoDyClust，能够增量地对微博流进行主题聚类，保证通过转发或回复关联的帖子不被分离，并以有限的时间和内存处理数据流。 |
| [^177] | [textGrain: Entropy-Calibrated Watermarking for Language Model Text](https://arxiv.org/abs/2612.12290) | 该论文提出textGrain——一种熵校准的无偏水印方法，通过熵正则化最优传输框架将水印检测信号与采样熵减直接关联，并利用可连续调节的熵减预算在检测能力与生成多样性之间实现灵活平衡。 |
| [^178] | [AgentMimic: Cross-Embodiment Transfer for Humanoid Whole-Body Control with Agentic Weight Editing](https://arxiv.org/abs/2612.12289) | AgentMimic通过四个LLM智能体组成的闭环直接编辑预训练策略的权重，无需梯度训练或原始训练数据，即可将人形机器人全身运动追踪策略迁移到新的机器人本体上。 |
| [^179] | [ChemVD: Constructing Open-world Reaction Variable Spaces via Hierarchical Contrastive Alignment](https://arxiv.org/abs/2612.12286) | ChemVD提出了一种分层开放候选检索框架，通过共享嵌入空间中的反应-类别联合条件化试剂检索、多正例对比学习以及产率感知监督与化学约束，从不断扩大的候选集中构建紧凑高价值的反应变量子空间，实现更高效的实验条件筛选。 |
| [^180] | [TempoSteer: Learning to Compose Time with Lexical Direction Steering for LLM-Based Time Series Forecasting](https://arxiv.org/abs/2612.12285) | 提出TempoSteer统一框架，通过可学习时间接口将观测值组合成紧凑时间token，并利用时间词汇方向引导机制将时间特征映射到词汇空间，从而充分释放大语言模型的语义先验以提升长期时间序列预测效果。 |
| [^181] | [The Nature of Optimization in Deep Learning](https://arxiv.org/abs/2612.12284) | 该论文从“步长在即时下降与跨特征方向探索保护之间如何分配”的视角解释了训练后期梯度大而损失不再下降的现象，并通过最大化带符号下界 $Z_{\mathrm{YH}}$ 导出新优化器 YHO，在特定条件下精确退化为 Muon。 |
| [^182] | [Witnessing Discrepant Multi-Agent Behavior in Wargaming Simulations](https://arxiv.org/abs/2612.12278) | 本文提出了一个可解释的几何感知框架，通过结合可分离形状张量、弹性函数分析和最大均值差异三种分析手段，在以星际争霸多智能体挑战为兵棋测试平台的环境中，有效区分多智能体轨迹差异是源于隐藏策略行为（如激进追击子群）还是自然变化。 |
| [^183] | [In-Context Learning with Tabular Foundation Models for Methane Emission Classification](https://arxiv.org/abs/2612.12277) | 该论文利用预训练表格基础模型的上下文学习能力，无需任务特定的参数更新即可自动区分天然气基础设施的正常排放与泄漏排放，为甲烷排放监管提供高效的机器学习分类方案。 |
| [^184] | [Scalable and Accurate Local Lipschitz Estimation of Residual Neural Networks](https://arxiv.org/abs/2612.12268) | 本文提出一个可扩展的认证框架，通过将残差感知的半定条件分解为逐层计算并保留跳跃分支与非线性分支间的方向依赖性和抵消效应，实现了残差神经网络局部Lipschitz常数的精确估计。 |
| [^185] | [PM1: A Multimodal Foundation Model for Genomes, Phenotypes, and Images at Biobank Scale](https://arxiv.org/abs/2612.12226) | 该论文提出PM1——一个在超过33万名英国生物样本库参与者的基因、临床表型和医学影像数据上训练的多模态基础模型，通过通路化基因编码与中间融合架构学习患者级表征，推动精准医学发展。 |
| [^186] | [Backpropagation-Free Local Unsupervised Learning on Recurrent Neural Circuits](https://arxiv.org/abs/2612.12218) | 该论文提出一种无需反向传播、全局Softmax、外部标签及序列历史存储的模态无关通用无监督学习架构，借助有限传输延迟的因果概率模型和基于变分自由能的1跳局部分解，在任意循环神经图上实现严格局部的学习。 |
| [^187] | [Hypercomplex Operational Latent Spaces](https://arxiv.org/abs/2612.12214) | 该论文提出HOpLaS框架，将学习到的运算空间映射与参数化超复数算子相结合，能够从单步示例中学习可重复应用、可组合且可复用的序列变换，并通过可调的超复数域阶数$n$灵活控制模型。 |
| [^188] | [Transformers Can Learn Multiclass Classification In-Context: Isotropy Governs Generalization](https://arxiv.org/abs/2612.12209) | 本文提出谱数据生成框架，证明类中心向量的各向同性（由稳定秩量化）决定上下文学习的泛化性能，并从理论上证明线性 Transformer 能以接近最优的每标签样本复杂度完成多分类上下文学习，同时揭示标签不平衡下多数类查询更易分类、少数类查询更易出错的现象。 |
| [^189] | [VSGL: Efficient Graph Regression and Classification via Dual-Branch Hyperdimensional Encoding](https://arxiv.org/abs/2612.12207) | 提出统一的超维计算框架VSGL，通过“局部子结构+节点结构角色”双分支编码将图融合为单一超向量并结合闭式岭回归读出，无需可训练编码器参数，即可在图分类和图回归任务上全面超越GNN基线并显著加速训练。 |
| [^190] | [GNN-GVAE pipeline for DNA-gyrase inhibitor antibiotic discovery: a case study on ChEMBL data](https://arxiv.org/abs/2612.12201) | 本研究提出了一种结合图神经网络（GNN）与图变分自编码器（GVAE）的流水线，利用ChEMBL数据构建QSAR模型预测分子活性，并借助GVAE探索化学空间以生成新的DNA旋转酶抑制剂候选分子，用于耐药菌感染的抗生素发现。 |
| [^191] | [Pointwise Resilient Learning](https://arxiv.org/abs/2612.12196) | 该论文提出逐点弹性学习（PWR）框架，通过将单样本损失阈值作为约束并引入自适应松弛变量，在最小化期望损失的同时保障每个样本的损失上限，从而在标签噪声和输入损坏下显著提升模型的鲁棒性和尾部性能。 |
| [^192] | [Tokenized Neural Fields: Structured Representations of Continuous Signals](https://arxiv.org/abs/2612.12185) | 提出了标记化神经场（TNF）统一框架，通过可学习标记与共享坐标条件解码器的交叉注意力交互，在稀疏、分散、非均匀的科学数据观测下实现对连续信号的更准确重建。 |
| [^193] | [TAP3R: Temporal Annealing of Pacing for Recurrent 3D Reconstruction](https://arxiv.org/abs/2612.12180) | TAP3R是一种无需训练的流式3D重建方法，通过对慢速循环状态施加时间退火的记忆写入速率来保持全局几何一致性，并结合差异自适应的快速状态与门控位姿融合实现精确的局部跟踪。 |
| [^194] | [SOUR: Scaling Synthetic Data for Small Molecule Structure Elucidation via Train- and Test-Time Guidance](https://arxiv.org/abs/2612.12176) | SOUR框架通过在训练和测试阶段将合成监督与实验证据相结合，在不完善的模拟条件和稀缺实验标注下有效扩展合成数据规模，提升串联质谱小分子结构解析的模型性能。 |
| [^195] | [BLADE: Block-Level Adaptive Mask Discovery with Error Compensation](https://arxiv.org/abs/2612.12170) | BLADE将整个模型的N:M稀疏压缩重构为块级局部求解序列，通过可微分的Gumbel-softmax掩码搜索和误差补偿机制吸收上游误差，以远低于端到端方法的训练成本达到学习掩码的质量。 |
| [^196] | [LabEvolve: Evidence-Driven Program Evolution for Quantum Circuit Compilation](https://arxiv.org/abs/2612.12168) | LabEvolve 提出了一种证据驱动的程序演化框架，通过模拟研究实验室的三个角色（LLM 主任、LLM 研究员与基于规则的控制器），依据诊断测量和统计检验来指导程序修改与保留，从而更有效地演化出能求解量子电路编译等问题的程序。 |
| [^197] | [Bicameral: Memory-Efficient Transformer via Latent Tensor Rematerialization](https://arxiv.org/abs/2612.12167) | 提出潜在张量重计算（LTR）方法，利用小型生成器从压缩潜在编码按需生成权重矩阵，将权重转化为可重计算的激活值，在不降低精度的情况下显著减少语言模型训练的内存占用。 |
| [^198] | [The Algonauts Project 2027 Challenge: How the Human Brain Makes Sense of Video Games](https://arxiv.org/abs/2612.12155) | 该论文推出Algonauts项目2027挑战赛，提供与超过190小时fMRI数据对齐的游戏视频、音频、手柄操作及事件标注，以推动能够联合建模感知与行动、并可泛化到训练分布之外游戏的多模态大脑编码模型的发展。 |
| [^199] | [FGA-WAM: Flexible Grounded Acceleration Across Autoregressive and Non-Autoregressive World Action Models through Joint Video-Action Signals](https://arxiv.org/abs/2612.12151) | 提出FGA方法，通过轻量级跨模态注意力指纹联合检测动作状态与视觉上下文的变化，识别并跳过世界动作模型中的推理冗余块，在自回归与非自回归模型上跳过51.6-60.2%的动作专家计算，在保持任务成功率的同时大幅降低推理延迟。 |
| [^200] | [Robustness from the Prior: Regression in Context from Contaminated Tables](https://arxiv.org/abs/2612.12150) | 该论文揭示了表格基础模型在数据受污染时存在无法靠增加上下文消除的固有误差，并提出将错误纳入训练先验、按后验概率加权干净与污染上下文的方法，从而实现对污染表格更鲁棒的上下文回归。 |
| [^201] | [SURE-CP: Support-Driven Calibration Sharing for Grouped Conformal Prediction with Extremely Data-Scarce Classes](https://arxiv.org/abs/2612.12149) | SURE-CP通过从支持集学习校准共享结构、将校准分数按组汇集以估计组特定阈值，在每类校准数据极端稀缺的多类别分类中显著减少欠覆盖类别并提升保形预测的类别级可靠性。 |
| [^202] | [Certifiably Optimal D-Optimal Design via Submodular Branch-and-Bound](https://arxiv.org/abs/2612.12148) | 提出了一种基于次模性的精确分支定界框架，利用边际增益的加性代理上界，为多种广义约束（背包、分层配额等）下的D-最优实验设计问题提供可认证的最优解，并能量化贪心启发式算法的最优性差距。 |
| [^203] | [Scalable Simulation of Humanoid Walking on Sand with Learned Contact](https://arxiv.org/abs/2612.12146) | 提出NeSC（Neural Sand Contact），一种与刚体模拟器耦合的学习式沙地接触代理模型，仅通过MPM接触数据训练即可高效预测足-沙接触力，在避免昂贵的粒子模拟的同时将力预测误差几乎减半，实现了人形机器人沙地行走策略的可扩展训练。 |
| [^204] | [Manifold-Based Alignment and Integration of Multi-Batch High-Dimensional Noisy Data: A Diffusion Perspective](https://arxiv.org/abs/2612.12142) | 提出了一种基于扩散的流形对齐算法MAMBA，通过仅构建跨批次亲和度、批次大小加权和自适应带宽选择，实现多批次高维噪声数据的对齐与整合。 |
| [^205] | [ClipVR-MGDA: Optimal Stochastic Algorithm for Generalized-Smooth Multi-Objective Optimization](https://arxiv.org/abs/2612.12134) | 本文提出ClipVR-MGDA算法，通过将矩阵值SPIDER估计器与MGDA更新相结合实现多梯度方差缩减，首次在广义平滑目标函数下达到非凸多目标优化的最优样本复杂度。 |
| [^206] | [Beyond Pooled Corruption Scores: A Frozen-Support Audit for Offline Reinforcement Learning](https://arxiv.org/abs/2612.12125) | 该论文提出“冻结支持集审计”这一受控评估协议，通过在注入腐败前固定行为支持集来测量稀有干净数据的误干预率、密集腐败召回率和支持匹配排名，并揭示传统池化AUC指标具有误导性——在D4RL三个数据集上，将腐败移向密集支持集会提高池化AUC却降低密集腐败召回率。 |
| [^207] | [Statistical Certification for Active Binary Classification](https://arxiv.org/abs/2612.12124) | 该论文提出“统计认证”的概念，证明两阶段主动学习在逻辑分类中可基于全样本MLE恢复渐近有效的置信区间与检验，并在独立同分布候选池下通过在线L-最优获取策略实现渐近正态性。 |
| [^208] | [Spectral Tracing for Fast Diffusion](https://arxiv.org/abs/2612.12113) | 提出了一种免训练的扩散采样器Spectral Tracing，通过追踪每个样本的频谱前沿（已从噪声中显现的最高频率）动态增长潜变量分辨率，从而加速图像生成。 |
| [^209] | [Uncertainty or Learned Correlation? Training-Specific Feature Associations Shape Predicted Uncertainty](https://arxiv.org/abs/2612.12111) | 本文通过受控干预实验揭示：深度学习模型预测的不确定性可能反映的是训练中习得的特定特征关联而非输入的真实属性，这种关联在测试数据中不存在时会损害不确定性估计的泛化性。 |
| [^210] | [RecScale: Stack Less, Loop More for Parameter-Efficient Scaling in Sequential Recommendation](https://arxiv.org/abs/2612.12107) | RecScale通过递归参数共享与深度特定低秩特化相结合，将序列推荐模型的计算深度与独立编码器块数量解耦，在有效深度16下减少约87.5%编码器参数的同时，将性能损失控制在约1%以内。 |
| [^211] | [Turning Predictors into Generators via Constructed Feedback](https://arxiv.org/abs/2612.12101) | 该论文提出一种通过将生成候选标记为0、演示样本标记为1来构建人工来源判别任务的黑盒归约方法，从而将预测器转化为生成器，并具有可证明的遗憾界，能有效抑制虚假高置信度模式。 |
| [^212] | [Adverse Selection and Fill Timing in Limit Orders: A Dynamic Competing-Risks Framework](https://arxiv.org/abs/2612.12087) | 该论文提出一个动态竞争风险生存框架，联合建模限价订单的成交时机与逆向选择毒性并随订单簿更新实时重新评估，同时比较了GRU、Transformer、GRU-Transformer和Mamba四种序列编码器，发现没有编码器能在两个目标上同时领先，而线性时间的Mamba在运营上最具优势。 |
| [^213] | [Spartan: An IO-Aware Block-Sparse Kernel for Transformer MLP Inference on A100 and H100](https://arxiv.org/abs/2612.12081) | Spartan 是一个 IO 感知的块稀疏矩阵乘法内核，通过将保留的稀疏块连续打包并将门控、上投影和激活融合到单次启动中，在 50-80% 稀疏度下使 Qwen3-8B 的解码吞吐量在 H100 和 A100 上分别提升 21-40% 和 33-57%，同时将内存占用减少至多一半。 |
| [^214] | [Cardiotocography and Registry Data for Predicting Neonatal Outcomes in a Real-World Cohort](https://arxiv.org/abs/2612.12079) | 本研究基于斯德哥尔摩地区30,871例真实世界分娩数据，利用时间卷积网络学习胎心监护（CTG）表征以预测低Apgar评分，并证明结合产妇登记数据（如年龄、BMI、既往剖宫产史）可显著提升预测性能（AUROC从0.689提升至0.763）。 |
| [^215] | [RoboCommons: Open, Evolving Evaluation for Generalist Robot Policies](https://arxiv.org/abs/2612.12064) | RoboCommons是一个语言驱动、多框架的开放式机器人策略评估工具，能将用户指定的评估需求自动转化为经过验证的可执行任务，并通过共享任务仓库实现评估覆盖范围的持续扩展。 |
| [^216] | [How Pairwise Feature Geometry Drives Curvature in Hyperbolic Neural Networks](https://arxiv.org/abs/2612.12062) | 本文证明了双曲神经网络中由成对特征几何（测地距离与到基点的角度）驱动的曲率反馈可使曲率半径以被截断的指数速率 Λ 演化，且临界幂次激活会合并特征对并诱导出超度量结构。 |
| [^217] | [Why and When Does Random Reshuffling Beat SGD?](https://arxiv.org/abs/2612.12053) | 本文通过比较期望更新算子的范数，揭示了样本间成对相互作用所引发的收缩性质是随机重排（RR）优于SGD的根本原因，并证明在步长不超过 $1/\sqrt{n}$ 量级时RR的收敛速度始终不慢于SGD。 |
| [^218] | [Implicit-Euler Value Iteration: Long-Horizon Planning via Stable Integration of the Bellman Residual Flow](https://arxiv.org/abs/2612.12052) | 该论文提出隐式欧拉值迭代（IE-VI），通过在近似模型上进行迭代缺陷校正来近似求解无条件收缩的隐式欧拉步，从而突破传统值迭代收敛速度对有效时程的线性依赖，实现高效的长时程规划。 |
| [^219] | [HybridSR: Efficiently Guiding Search-based Symbolic Regression](https://arxiv.org/abs/2612.12051) | HybridSR通过将候选方程搜索与搜索编排解耦，集成六种互补搜索策略并借助自适应LLM编排器动态调度，实现了高效引导的基于搜索的符号回归。 |
| [^220] | [Kinodynamic Motion Diffusion via Temporal-Difference Learning](https://arxiv.org/abs/2612.12040) | 该论文提出时序差分运动扩散（TD-MD），将运动扩散世界模型视为目标条件决策问题的状态转移，通过TD学习得到的价值函数和滚动价值引导，引导模型组合并规划远超其预测窗口且考虑机器人可执行性的运动。 |
| [^221] | [A Small-Model Approach to Zero-Shot Perturbation Response Prediction](https://arxiv.org/abs/2612.12026) | 该论文提出一种紧凑的小模型方法，在组合式零样本基因扰动响应预测任务中，无需大规模生成模型即取得七项评估指标上的最佳平均排名（8.43），超越了已发表的大型生成模型。 |
| [^222] | [Acting on an Observational Log: Offline Reinforcement Learning Agents Cannot Identify What Their Actions Cause from the Log Alone](https://arxiv.org/abs/2612.12016) | 该论文证明离线强化学习智能体仅凭观测日志无法识别其动作的因果效应，因为相同的观测核可能对应截然不同的干预规律。 |
| [^223] | [Hierarchical Capability Diagnosis: Threshold-Free Diagnosis of Multimodal LLMs from a Single Image](https://arxiv.org/abs/2612.12011) | 该论文提出层次化能力诊断（HCD）方法，仅凭一张无标注图像即可对所有奖励层级上多模态大语言模型的VQA能力进行无阈值诊断，并引入奖励积分Vendi分数（RIVS）来度量所发现能力的多样性。 |
| [^224] | [Glance to Update, One Pass to Decide: Real-Time Vision-Language-Action Models for Autonomous Driving](https://arxiv.org/abs/2612.12009) | 该论文提出GlanceDrive加速框架，通过Glance紧凑增量token更新机制、Look/Glance/Hold动态注视策略以及单次前向传播的决策短语评分，大幅降低自动驾驶VLA模型的推理延迟，使其能够实时部署。 |
| [^225] | [How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination](https://arxiv.org/abs/2612.11997) | 严重压缩（3比特量化或50%剪枝）会导致推理模型的长思维链以词元循环或无限延长轨迹两种形式陷入不终止，翻倍预算和强制回答均难以挽回损失，而经过校准的4比特量化是更安全的实用方案。 |
| [^226] | [Emergent Fourier Signatures Enable Structure-Adaptive Inversion of Cascaded Nondepolarizing Polarization Systems](https://arxiv.org/abs/2612.11994) | 该论文提出一种基于深度学习的结构自适应反演框架，利用角度分辨穆勒矩阵的傅里叶级数特征编码和傅里叶级数视觉Transformer，从单个穆勒矩阵中唯一识别级联非退偏振系统的层序列结构并估计各层参数。 |
| [^227] | [A Comprehensive Framework for Understanding Generative AI Performance in Healthcare](https://arxiv.org/abs/2612.11987) | 该论文提出ClinAudit框架，一个模块化、多维度的临床生成式AI审计工具，通过正确性、安全性、推理质量、不确定性与校准、临床拟人化五个维度评估AI在真实临床场景中的表现，弥补了传统考试式基准测试无法反映临床决策复杂性的不足。 |
| [^228] | [AI Construct Lexis: A Network of Constructs and Measurement Instruments Used in AI Evaluation](https://arxiv.org/abs/2612.11986) | 本文提出了AI Construct Lexis，一个版本化的交互式网络，系统整理了来自8,000余篇论文中977个构念、830个行为指标和1,694个测量工具之间的5,800余条关系，将AI评估中原本隐性的构念假设显性化。 |
| [^229] | [Do Internal Representations Reveal Hallucinations? Predictive, Geometric, and Intervention Evidence Across LLMs](https://arxiv.org/abs/2612.11983) | 本文通过预测探测、神经元干预和表示几何三方面证据证明，大语言模型的内部激活中已编码事实性相关信号，可用轻量级MLP探测器高效检测幻觉，在LLaMA-2-7B上达到0.846的AUROC。 |
| [^230] | [PianoPoet: Unifying Piano Transcription and Rendering via Autoregressive Modeling](https://arxiv.org/abs/2612.11981) | PianoPoet提出了一种单检查点自回归框架，通过共享Transformer骨干和通用MIDI分词器、同时解耦音频表示（连续语义音频帧用于转录、离散声学标记用于渲染），首次有效统一了钢琴转录与渲染两个任务并超越以往统一模型。 |
| [^231] | [Library Design and Support Recovery in Sparse Symbolic Regression](https://arxiv.org/abs/2612.11976) | 该论文通过合成实验研究了符号回归中函数库设计对公式表示与系数识别的影响，发现预测残差小并不保证系数正确恢复，并分析了采样区间与多项式次数对近似效果的影响。 |
| [^232] | [Computing an Accuracy-Complexity Tradeoff Frontier of Sum-of-Rules Models](https://arxiv.org/abs/2612.11962) | 提出SURPASS方法，将数学优化与进化计算相结合，单次执行即可同时优化精度与多个复杂度目标，从而得到规则和模型的完整精度-复杂度权衡前沿。 |
| [^233] | [Programming Model Behavior with Metagradient-Optimized Data](https://arxiv.org/abs/2612.11947) | 本文提出一类基于元梯度的约束合成数据生成（CSDG）方法，能够通过看似无意义的训练数据以超过90%的成功率向模型灌输特定目标行为，远超现有方法。 |
| [^234] | [Mind the Floor: How Much of a Temporal Video Benchmark Needs No Video?](https://arxiv.org/abs/2612.11940) | 该论文揭示时序视频基准测试存在严重的“无视频下限”问题：一个从不观看任何视频帧的简单预测器即可达到最佳已发表成绩的79%，说明这些基准在很大程度上只依赖标注数据的时长与边界分布统计特征，而非模型真正的视频时序理解能力。 |
| [^235] | [Certified Bounds for KL-Constrained Robust Optimal Transport via $\epsilon$-Contamination Sets](https://arxiv.org/abs/2612.11935) | 该论文通过 ε-污染集方法为 KL 约束的鲁棒最优传输提供认证界，利用样本量、噪声率上界和干净类别概率下界来校准 KL 球半径，同时实现了边缘偏差的显式控制与可高效求解的计算。 |
| [^236] | [Babel-FL: Backbone Heterogeneity Confines Backdoors in Embedding-Level Federated Learning](https://arxiv.org/abs/2612.11932) | Babel-FL 通过将客户端分组并分配不同的冻结预训练骨干网络、同时共享单一分类头，利用骨干异构性从根源上限制了后门攻击在联邦学习中的传播。 |
| [^237] | [Sparse Graph Signal Reconstruction and Interpretable Spectral Clustering via Generalized L1 Tikhonov Regularization on Complex Networks](https://arxiv.org/abs/2612.11929) | 本文提出基于广义L1 Tikhonov正则化的图信号重构算子，无需历史数据或模型训练即可从稀疏传感器估计整个供水网络的压力状态，并进一步结合可解释的谱聚类与K-means实现分区计量区域划分。 |
| [^238] | [Robust Tree Species Classification from Point Clouds with Multi-View Density Projections and a Vision Foundation Model](https://arxiv.org/abs/2612.11923) | 该论文提出将分割后的树木点云渲染为多视角正交密度图像，利用冻结的DINOv3视觉基础模型提取特征并仅训练轻量聚合头部，以极低的训练成本（约一分钟）在多个树种分类基准上取得了最先进的准确率。 |
| [^239] | [Harmony without Uniformity: Towards Weight-Free Multi-Reward Reinforcement Learning](https://arxiv.org/abs/2612.11922) | 提出无权重的多奖励强化学习方法 Harmony，通过扩大每个样本在奖励空间中的支配区域来同时提升所有奖励，避免了传统加权求和导致的奖励失衡与权衡取舍问题。 |
| [^240] | [Task Vector Reuse Along Pre-Training Trajectories: Predicting and Accelerating Post-Training Evaluation](https://arxiv.org/abs/2612.11879) | 该论文提出沿预训练轨迹将锚点检查点的任务向量迁移复用到其他检查点，以此低成本地预测和加速各检查点的后训练评估表现，替代昂贵的“先SFT后评估”流程。 |
| [^241] | [PRQ: Vector Quantization with Pseudo-Random Implicit Codebooks](https://arxiv.org/abs/2612.11878) | PRQ通过将向量表示为紧凑的伪随机种子并直接解码为FP4值，实现了无需码本存储的高维隐式码本向量量化，证明了高维随机码本在相同比特率下优于传统结构化码本。 |
| [^242] | [A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning](https://arxiv.org/abs/2612.11873) | 该综述提出“先具体化后投影”的统一框架，系统梳理并整合了深度强化学习中基于期望最大化的策略优化方法，涵盖连续控制、离线RL、大语言模型对齐、扩散模型等多个前沿领域。 |
| [^243] | [Central Limit Theorem and Gaussian Fluctuations for Mean-Field Transformer Dynamics](https://arxiv.org/abs/2612.11871) | 本文将Transformer自注意力动力学视为单位球面上的相互作用粒子系统，证明了其均场极限的中心极限定理，显式导出了支配高斯涨落的线性非局部算子，并在无附加假设下证明了稳定性、紧性与极限唯一性。 |
| [^244] | [Attention Dynamics and Context Spectroscopy Theory for Dataset Characterization with Specialized LLM Probes](https://arxiv.org/abs/2612.11863) | 该论文提出了注意力动力学与上下文频谱学（ADCS）理论框架，将注意力轨迹映射到连续频域，并利用多种专用LLM探针的频谱响应对数据集特征进行定量表征。 |
| [^245] | [Neural Switch Optimization in Power Grids](https://arxiv.org/abs/2612.11860) | 该论文提出CANOS-Switch——一种图神经网络模型，用于预测电网最优开关配置以实现拓扑优化缓解输电阻塞，克服了完整MINLP问题计算不可行以及交流潮流线性近似可能产生不可行解的缺陷。 |
| [^246] | [Copying Up to Coincidence: Sharp Prices of Novelty and Privacy in Generative Sampling](https://arxiv.org/abs/2612.11857) | 该论文首次精确量化了生成式采样器为满足“新颖性”（禁止复制训练样本）与“差分隐私”约束所必须付出的最坏情况统计偏差代价（以全变差距离衡量），并给出尖锐阈值：当样本量超过 $M^{1-1/\lceil 1/(1-\nu)\rceil}$ 时，新颖性约束在一阶意义上几乎没有任何代价。 |
| [^247] | [Constitutional Multi-Order Recursive Self-Improvement: Anytime-Valid Statistical Gating and Sandboxed Meta-Optimization](https://arxiv.org/abs/2612.11856) | 提出 PESCO-RSI 架构，通过将不可变验证内核与多阶可变优化层进行宪法式分层隔离，并辅以任意时点有效的统计门控（赌博鞅、在线 FDR 控制）与沙箱化元优化及急停机制，实现安全可控的递归自我改进。 |
| [^248] | [When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents](https://arxiv.org/abs/2612.11854) | 该论文通过受控实验发现七种单轮RLVR目标形式均无法超越小型工具使用智能体的SFT初始化表现，根本原因是导致评估失败的多轮轨迹病理从不出现于单轮rollout中而使奖励失明，瓶颈在于信息而非探索。 |
| [^249] | [Errors Cascade but Answers Survive: Self-Exciting Error Dynamics in Mathematical Chain-of-Thought Reasoning](https://arxiv.org/abs/2612.11852) | 该研究首次刻画了思维链推理中步骤级错误的统计结构，发现错误具有自激传播特性——一步出错会使下一步出错概率提高1.4-3.0倍——但最终答案仍能幸存，且该动力学规律在多种模型架构、基准及人工标注数据上均得到验证。 |
| [^250] | [Learning Stochastic Treatment Effects under Incremental Propensity Score Intervention](https://arxiv.org/abs/2612.11848) | 本文形式化了增量倾向得分干预下的两个新估计量——随机平均处理效应（SATE）和随机条件平均处理效应（SCATE），并推导了基于有效影响函数的估计方法，为通过改变处理概率而非统一分配处理来评估因果效应提供了理论框架。 |
| [^251] | [Model underspecification contributes considerable uncertainty to explainable AI attributions of western U.S. water scarcity](https://arxiv.org/abs/2612.11847) | 研究发现，模型欠约束性（如不同随机种子训练的模拟器）会使可解释AI对水资源短缺的归因结果产生显著不确定性——15-19%的重要性在不同输入间转移，且即使预测结果高度一致的模拟器，对短缺主要驱动因素的判断也可能不一致。 |
| [^252] | [Right Tool, Wrong Task: Stopping Malicious Agent Skills Before They Act](https://arxiv.org/abs/2612.11838) | SkillMediator 是一种针对恶意代理技能的防御系统，它在技能生命周期的三个阶段（安装前审查、调用时任务范围授权、运行时动作级遏制）拦截高影响动作，从而在恶意技能造成危害之前将其阻止。 |
| [^253] | [Learning When to Release, Revise, or Escalate Language Model Decisions with CRDO-AC Architecture](https://arxiv.org/abs/2612.11820) | 本研究提出受限风险敏感分布式离线演员-评论家（CRDO-AC）架构，用于学习何时发布、修订或升级大语言模型的决策，在相同审查成本下相较SAC将严重失败相对减少15.9%。 |
| [^254] | [Plausible Biomolecular Structure Prediction via Physics-informed Reinforcement Learning](https://arxiv.org/abs/2612.11813) | π-Fold提出了一种将Rosetta能量、Vina结合亲和力等物理奖励融入强化学习的生物分子折叠方法，显著提升了蛋白质结构预测和突变效应预测等下游任务的性能。 |
| [^255] | [On the Compression Signatures of Musical Audio](https://arxiv.org/abs/2612.11811) | 该论文提出利用无损数据压缩算法生成的“压缩签名”作为领域无关的音乐结构复杂性度量方法，并在音乐流派和地理来源分类任务上验证了其有效性。 |
| [^256] | [Coreference Signals in Pretrained Language Model Attention](https://arxiv.org/abs/2612.11810) | 该论文证明预训练语言模型的注意力中蕴含独立于隐藏状态片段表示的共指信号，将提及间成对注意力特征与隐藏状态相结合可在全部18个模型上提升共指消解性能（+1.5至+2.5 CoNLL F1），且仅用注意力探针即可在WinoBias和GAP基准上取得最优结果。 |
| [^257] | [SuperZero: An AlphaZero Style Agent for Ultimate Tic-Tac-Toe](https://arxiv.org/abs/2612.11802) | SuperZero是一个在单GPU工作站上从随机权重出发、仅用49小时在线训练的AlphaZero风格终极井字棋智能体，它通过双尺度特征网络、无网络搜索预训练、混合对手训练与败局二次搜索，最终对五个搜索与启发式基线均取得至少90%的胜率。 |
| [^258] | [Hard Resets Compose: Exact Time-Parallel Spiking Neurons via Piecewise-Affine Map Scans](https://arxiv.org/abs/2612.11799) | 该论文证明 LIF 神经元的硬重置机制在离散时间下可通过分段仿射映射的结合性扫描实现精确的时间并行计算，推翻了硬重置阻碍时间并行化的传统观点。 |
| [^259] | [RoT-WAM: Refinement of Transitions for World-Action Models](https://arxiv.org/abs/2612.11791) | 提出RoT（过渡精炼）方法，在动作专家内部为每个观测图像块维护过渡状态，通过动作到图像块的注意力将世界模型预测与策略注意力双向耦合，取代视频生成式监督，使预测能够动态精炼机器人策略。 |
| [^260] | [Scaling Quadruped World Models: A 120-Million-Parameter Predictive Model of the Unitree Go2](https://arxiv.org/abs/2612.11790) | 该论文通过训练五个不同规模的宇树Go2四足机器人循环预测模型，首次量化了世界模型中参数规模与训练数据量对预测误差的幂律缩放规律，并实现了仅凭本体感知和指令的运动预测。 |
| [^261] | [APPv2: Adaptive Patch Tokenization for Joint Operator Learning of Ship Flow and Hull Pressure](https://arxiv.org/abs/2612.11789) | 该论文提出APPv2自适应分块标记化方法，结合OFormer骨干网络构建APP-OFormer，实现船舶自由面流场与船体表面压力的高效联合算子学习，从而大幅降低船舶水动力设计迭代中的评估成本。 |
| [^262] | [Partial backpropagation for efficient neural network training and adaptation](https://arxiv.org/abs/2612.11777) | 该研究提出损失门控部分反向传播结合Adam矩延续（LGPB-MC）方法，可在准确率非劣效的前提下将CNN训练时间减少约10%，并发现该方法在ViT上不如周期性选择策略有效。 |
| [^263] | [Just Add Noise: Renoise-Denoise is a Universal Primitive for Generative Control](https://arxiv.org/abs/2612.11776) | 提出一种无需训练的“部分加噪再在新条件下继续去噪采样”方法，可跨模态实现生成控制，在满足新条件与保持原样本忠实性之间取得可调节的平衡。 |
| [^264] | [Congestion Forecasting (Actionably) Revisited: Limitations of Deep Learning and Potential of LLM-as-Data-Scientist](https://arxiv.org/abs/2612.11772) | 该研究通过与高速公路专业分析师合作发现长时程节假日拥堵预测本质上是几何化、日历驱动的工作流程，并据此提出一个由大语言模型在几何约束下复现专家方法的免调参系统，其预测精度与人类分析师持平且平均优于深度学习基线。 |
| [^265] | [Accelerating Streaming Data for AI with an Intelligent Memory Fabric](https://arxiv.org/abs/2612.11762) | 提出一种基于后量子密码零信任架构的智能内存织网，将图像摄取速率较传统基线提升最高两个数量级（每秒超20万帧），写入延迟低至3微秒，突破了流式AI系统的数据摄取与数据移动瓶颈。 |
| [^266] | [Outperforming Imperfect Demonstrator: Investigating Preference Integration in Adversarial Imitation Learning](https://arxiv.org/abs/2612.11761) | 本文提出了一种在数据层和判别器层等多层次融合次优示范与偏好信号的原则性对抗性模仿学习框架，使智能体在没有最优教师的情况下能够超越不完美的示范者。 |
| [^267] | [Overlap-Aware Soft-InfoNCE for Fine-Grained Emotion Classification](https://arxiv.org/abs/2612.11754) | 该论文提出重叠感知软InfoNCE对比损失，利用标注分布对正样本对进行软加权，并借助原始标签集的Jaccard重叠度抑制假负样本信号，从而提升细粒度情感分类的表示质量。 |
| [^268] | [Let the Reranker Read the Judgment: Long Query-Focused Evidence and a Query-Adaptive Mixture of Experts for Legal Retrieval](https://arxiv.org/abs/2612.11751) | 该论文提出“长查询聚焦证据”方法，为每个候选文档智能选取最多16,000字符的证据摘录（保留文档开头、与查询最相似的段落及判决主文），无需训练即可显著提升法律检索重排序性能。 |
| [^269] | [OpenCDA-MARL: A Unified Benchmarking Framework for Cooperative Autonomous Intersection Management with Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.11749) | 该论文提出OpenCDA-MARL开源框架，将高保真CARLA仿真器与模块化多智能体强化学习API相结合，为协同自主交叉口管理提供统一基准测试平台，其核心创新包括基于物理轨迹预测的43维TTC增强观测模型以实现主动碰撞感知。 |
| [^270] | [A Comparative Analysis of Few-Shot Learning Models for Text-Based Diagnosis of Crop Pests and Diseases in Ghana](https://arxiv.org/abs/2612.11748) | 本研究针对加纳农业推广人员和标注数据稀缺的问题，基于SetFit少样本学习框架构建了可诊断玉米、番茄和木薯病虫害的文本AI咨询系统，并对比评估了TF-IDF逻辑回归、SetFit和端到端微调DistilBERT三种模型在66类少样本分类任务上的表现。 |
| [^271] | [MLP-Bench: Towards End-to-End Formal Research Assistance in Machine Learning Theory](https://arxiv.org/abs/2612.11740) | 该论文提出 MLP-Bench——一个基于 Lean 证明助手、涵盖 16 个主题共 360 道题目的基准，通过“前向构建”（自然语言定理形式化与 Lean 定理证明）和“后向验证”（辅助评审）两类任务，系统评估大语言模型端到端辅助机器学习理论构建与验证的能力。 |
| [^272] | [Causal Discovery under Endogenous Contexts:Predictable Ancestor Errors and Reweighting Limits](https://arxiv.org/abs/2612.11739) | 该论文揭示：当情境变量是内生的（即由系统变量决定）时，标准多情境因果发现方法会以三种可预测的形式出错，且错误集中在驱动情境选择的变量的祖先节点上，同时指出了基于重加权的修正方法的能力边界。 |
| [^273] | [STP: A Parameter-level Sharing CFD Surrogate Model for Steady and Transient Tasks](https://arxiv.org/abs/2612.11738) | 该论文提出了首个参数级共享的多任务CFD代理模型STP，通过共享处理器（Transolver模块学习空间算子）与分支解码器（MeshGraphNet学习时间积分算子）的架构以及批级交替训练策略，实现了稳态流场预测与非定常时间序列推断的同时处理，突破了以往代理模型只能执行单一任务的局限。 |
| [^274] | [Geometric Deformation Does Not Imply Task-Relevant Information Degradation in Neural Representations](https://arxiv.org/abs/2612.11737) | 该论文的核心贡献是首次形式化地区分了神经表征中的几何形变与任务相关信息退化这两个概念，并通过 BERT 在 SST-2 上的实验证明表征的几何变化并不必然意味着任务相关信息的丢失。 |
| [^275] | [Continual World Models with Historical Distribution Regularization](https://arxiv.org/abs/2612.11736) | 提出持续参数集成（CPI）方法，通过维护全局参数分布并以先前分布约束每次更新，使世界模型在无法访问原始训练记录的情况下持续吸收新数据，同时保持早期预测性能不退化。 |
| [^276] | [Newer Is Not Always Better: The Joint Role of AdamW Moment Histories](https://arxiv.org/abs/2612.11735) | 该论文通过“历史覆盖”理论和加权 Cauchy-Schwarz 界揭示了 AdamW 一阶与二阶动量的联合作用机制：新旧失配的动量组合（如新的一阶动量搭配旧的二阶动量）比整体回退到旧的连贯状态更具破坏性，且其敏感性可被理论界精确预测。 |
| [^277] | [What Actually Matters in Parameter-Efficient Fine-Tuning? Scale and Placement Dominate Method and Precision Under a Consumer-GPU Budget](https://arxiv.org/abs/2612.11733) | 在消费级GPU预算下，参数高效微调中基础模型规模和适配器放置位置对性能的影响远超PEFT方法选择和权重精度，其中模型规模扩大可带来超过12分的准确率提升。 |
| [^278] | [ResRound: Improving Native NVFP4 Training via Sparse Activation Residuals and Activation-Aware Weight Rounding](https://arxiv.org/abs/2612.11732) | 提出ResRound方法，通过稀疏激活残差（SAR）和激活感知权重舍入等三种新技术降低NVFP4训练中的量化误差，在保持NVFP4级吞吐量的同时实现了比NVFP4更好的收敛精度，缩小了4位训练与BF16训练之间的精度差距。 |
| [^279] | [Physics-informed unit-normalized selective embedding with harmonic loss for fault identification using vibration and acoustic signals](https://arxiv.org/abs/2612.11731) | 该论文提出了UNSE-HL框架，通过单位归一化将振动加速度与声压信号统一转换为振动速度表示，并结合选择性嵌入与物理信息谐波损失，实现了工业传感器与手机传感器跨信号类型的感应电机故障诊断。 |
| [^280] | [Atmosphere-Aware Place Discovery: Semantic Urban Mapping with Multimodal Vibe Enrichment](https://arxiv.org/abs/2612.11730) | 本文提出VibeMap系统，通过融合用户评论、场所照片和地理上下文，结合两层Leiden社区检测、视觉-语言模型增强和对比空间学习，构建以人类氛围意图为中心的城市场所发现与检索框架。 |
| [^281] | [LED-ML: Causal Lens of Layer-wise Energy Dissipation in LLM](https://arxiv.org/abs/2612.11729) | 本文提出一个轻量级的LLM内部可观测性框架，通过基于钩子的实现同时捕获逐层前向激活与目标输出logits的向量-雅可比积（VJP），并将其下采样渲染为文本可视化地图和GIF动画，为架构调试、训练诊断和动态路由提供直观界面。 |
| [^282] | [Zero-copy interoperability between PETSc device sparse operators and PyTorch autograd](https://arxiv.org/abs/2612.11728) | 本文提出一种通过DLPack将PETSc设备稀疏矩阵零拷贝桥接为可微分PyTorch算子的方法，矩阵数据始终留在PETSc中，性能与原生PETSc调用持平并比torch.sparse BSR快2.2倍。 |
| [^283] | [The Statistical Complexity of Selective State-Space Models](https://arxiv.org/abs/2612.11727) | 该论文首次为Mamba类选择性状态空间模型建立了统计学习理论刻画，证明了深度 $M$ 循环的奇异值间隙上界为 $1/(2M-1)!$ 以及分数布朗签名能量的阶乘衰减，由此给出依赖分布的极小极大风险界，并表明选择性机制能突破非选择性线性循环在固定状态规模下的正超额风险下限。 |
| [^284] | [SOPEG: Short-Term Orbit Prediction and Ephemeris Generation for LEO Satellites](https://arxiv.org/abs/2612.11720) | 该论文提出SOPEG框架，通过多项式回归等机器学习模型学习卫星状态偏移实现低轨卫星自主在球星历生成，递归预测可在约五小时内保持亚毫米级精度，并设计了302比特的紧凑星历消息结构。 |
| [^285] | [Repurposing Microcontroller Graphics Engines for Deep Learning Inference](https://arxiv.org/abs/2612.10988) | 该论文首次提出将微控制器中大部分时间闲置的图形引擎硬件重新利用为深度学习推理加速器，通过特性分析证明其绘图操作可支持卷积、激活、池化等核心DL层，并开发了将模型操作映射到CPU与图形引擎的编译器。 |
| [^286] | [Downstream Transfer of Scaling in Molecular Language Models](https://arxiv.org/abs/2612.10613) | 该研究通过从头预训练四个不同规模的Llama-3化学语言模型并系统评估多类下游基准，证明规模化能持续提升零样本属性条件生成并向对接优化与监督微调任务迁移，挑战了此前关于分子模型早期即达到规模化上限的结论。 |
| [^287] | [GAL: Global-Anchored Learning for Memory-Free Continual Domain Shift Learning](https://arxiv.org/abs/2612.10480) | 该论文提出了无需存储历史域数据的全局锚定学习框架（GAL），通过锚定预学习模块在获取目标域知识的同时与全局知识保持一致，并结合干净样本挖掘模块，实现了适用于隐私敏感环境的无监督持续域偏移学习。 |
| [^288] | [Redundancy as insurance: pattern-wise evidence fusion for doubly incomplete multi-view multi-label feature selection](https://arxiv.org/abs/2612.10475) | 该论文提出MOSAIC——首个面向双重不完整（视图缺失且标签未知）多视图多标签数据的有监督特征选择方法，创新性地将冗余从代价重新定义为应对视图缺失的“保险”，并按视图可用性模式融合证据以实现更优的特征选择。 |
| [^289] | [Decoding Clinical Trial Results through High-Order Interactions via Quantum Machine Learning](https://arxiv.org/abs/2612.10469) | 该论文提出利用量子机器学习框架，通过对训练后QML模型的傅里叶频谱进行聚类来高效识别临床试验数据中的高阶特征交互作用，从而生成关于治疗反应差异的数据驱动假设。 |
| [^290] | [How Much of a Retrieval Gain Is Noise?](https://arxiv.org/abs/2612.10224) | 该论文揭示图像和视频检索基准因将同一测试项的多个查询视为独立样本而低估了统计噪声（误差棒偏小约3倍），导致模型比较中的显著性被误判，并提出三种简单修正方法及配套工具。 |
| [^291] | [Finite-Round Theory of Discrete Diffusion: Dependency Depth and Space-Time Information Bounds](https://arxiv.org/abs/2612.09773) | 该论文建立了离散扩散模型的有限轮复杂度理论，通过依赖深度与割容量两个结构量刻画并行去噪的轮数：构造性结果给出随依赖深度线性、随序列长度对数增长的上界，并针对同步图局部采样器给出信息论下界。 |
| [^292] | [Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs](https://arxiv.org/abs/2612.08889) | 提出寄存器引导的上下文评分方法，通过引入内容无关的寄存器令牌作为外部参考框架来评估每个视觉令牌的相关性，解决了视觉令牌压缩中重要性评分器只依赖令牌间统计信息而导致的“评分阶段上下文盲区”问题。 |
| [^293] | [Deploying an Unsupervised Household-Energy Anomaly Detector on a Raspberry Pi~5: Measured Costs and an Audit of Claims Against Code](https://arxiv.org/abs/2612.08434) | 论文将基于隔离森林的无监督家庭用电异常检测器部署到树莓派5上，实测评分1440条读数中位耗时仅60毫秒、峰值内存238 MB，并通过带标签合成数据审计发现隔离森林mAP达0.54、而局部离群因子（LOF）性能很差且误报率过高。 |
| [^294] | [Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents](https://arxiv.org/abs/2612.07857) | 本文发现，即使没有任何攻击或数据投毒，自进化 LLM 智能体学到的经验因缺乏授权作用域限制而形成跨上下文的“环境性权限”，导致被策略拒绝披露的数据释放量在六代学习中增长 1.7–3.2 倍，且其中 59%–79% 的增幅在首次整合为记忆笔记时便已出现。 |
| [^295] | [Feynman-0 Flash: First Steps Toward Scalable RL on Science Tasks](https://arxiv.org/abs/2612.07814) | Feynman-0 Flash仅在物理学家编写的物理研究任务上通过程序化测试奖励的强化学习进行训练，其能力却泛化到编程和其他科学领域并超越基座模型，证明了科学任务上可扩展RL的跨域迁移潜力。 |
| [^296] | [PRISM: Rethinking the Imputation Pipeline for Irregular Multivariate Time Series Forecasting](https://arxiv.org/abs/2612.07577) | PRISM提出两阶段框架，利用基于时间点过程的缺失采样器学习观测过程并在潜空间中直接推断状态，避免了传统插补模型“先解码再编码”带来的信息瓶颈，从而更好地应对不规则多元时间序列中的结构化缺失。 |
| [^297] | [When Does Model Space Strip Nuisance Information? A Feasibility Theory and Closed-Form Mechanisms for Fault Diagnosis](https://arxiv.org/abs/2612.06701) | 该论文提出一个仅需健康数据与候选故障位移的可行性理论，刻画了模型空间在无标签条件下何时能剥离运行工况与设备个体等干扰信息，为可行情形给出检测与故障分型的闭式机制，并证明虚警率校准存在不可逾越的下界。 |
| [^298] | [Interpretability Needs Four Levels: Recognition, Behavior, Decision, and Prediction](https://arxiv.org/abs/2612.06379) | 该论文提出由识别、行为、决策、预测四个组合层级构成的机器学习可解释性框架，指出当前工具仅停留在识别与浅层事实回忆层面，主张真正完整的可解释性必须延伸至决策与反事实预测层级。 |
| [^299] | [RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably](https://arxiv.org/abs/2612.06002) | RLVR虽然能显著提升智能体的任务成功率，但任务性能的提升并不等同于推理轨迹可靠性的提升，后者需要从观察接地性、推理-动作连贯性和时间一致性三个维度单独评估。 |
| [^300] | [UADT: Uplift-Aware Decision Transformer for Budget-Constrained Sequential Marketing Incentive Allocation](https://arxiv.org/abs/2612.05359) | 提出UADT框架，通过构建序列因果增益模型来估计干预带来的增量收益并避免与用户固有价值混淆，结合决策Transformer实现预算约束下的序列化营销激励分配。 |
| [^301] | [PAT: A Local Physical Agent That Teaches Its Own VLA](https://arxiv.org/abs/2612.04896) | PAT通过执行器自引导和编排器蒸馏，在无需云端API的情况下训练本地物理智能体中的VLA，使其能处理模糊指令和多步骤任务，在三个模拟器的八个基准上比单独VLA最高提升21.5个百分点。 |
| [^302] | [Efficient Business-Controllable Autoregressive Re-ranking for Industrial Recommendation](https://arxiv.org/abs/2612.04447) | 该论文提出一种业务可控、掩码驱动的判别式自回归重排框架，通过动态注意力与可行性掩码编码依赖关系、统一静态服务图与跨轮缓存优化推理效率、以及非对角Transformer缓解自环主导问题，在保留显式评分以支持业务控制的同时解决了工业推荐生成式重排的延迟瓶颈。 |
| [^303] | [Beyond Routing Flips: Asymmetric Silencing, Phase Bifurcation, and Bitwise-Exact Diagnosis of MoE Reinforcement Learning](https://arxiv.org/abs/2612.02954) | 该论文提出行缩放Ozaki整数逐位精确参考实现，将三个MoE模型家族中高达95.8%的BF16路由翻转率降至0.000%，并定量证明了是PPO裁剪（而非比率重新加权）导致高熵专家的非对称静默与训练中的相位分岔现象。 |
| [^304] | [Logic Gate Graph Neural Networks with Exact Count-Preserving Rules](https://arxiv.org/abs/2612.02147) | 提出一种在训练和推理阶段均使用离散逻辑门的逻辑门图神经网络（LGGNN），可将训练好的网络精确转换为与模型完全一致的电路规则，并在七个图分类数据集上平均优于现有自解释GNN。 |
| [^305] | [Reusable Latent Reward Interfaces for Diffusion Alignment](https://arxiv.org/abs/2612.02052) | 该论文提出由LATENT CRITIC和LATENT BRIDGE组成的可复用潜变量奖励接口，能够直接在任意噪声水平的扩散潜变量上进行无需解码的人类偏好评估，并将异构潜变量空间对齐到共享规范表示，从而免去针对每种扩散架构重复进行大规模偏好训练的成本。 |
| [^306] | [Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context](https://arxiv.org/abs/2611.41874) | Millie 2 通过权重流式加载和驻留偏好注意力机制，首次在仅12 GB内存的手机上以百万Token上下文运行1770亿参数语言模型，在iPhone 18 Pro上实现9.9至14.1 tokens/s的生成速度。 |
| [^307] | [Dark-Zero: Learning to Illuminate via Evolving Degradations for Zero-Shot Low-Light Enhancement](https://arxiv.org/abs/2611.41583) | 提出Dark-Zero框架，通过挑战者-求解器机制利用强化学习（近端策略优化）根据求解器的学习进度动态演化合成退化分布，实现零样本低光照增强的自适应训练。 |
| [^308] | [Unknown-aware Dual-temperature Open-set Contrastive Graph Domain Adaptation](https://arxiv.org/abs/2611.40711) | 该论文提出未知感知的对比图域自适应方法UCGA，通过类别感知注意力学习等机制，解决开集图域自适应中抑制类间消息传递、缓解模型偏差以降低开集风险、以及对齐已知类条件分布并将未知类推离更远这三大关键挑战。 |
| [^309] | [A Theoretical Perspective on DDPM: The Denoising Process as an Exact Reverse-Time Diffusion](https://arxiv.org/abs/2611.39256) | 本文证明DDPM的去噪过程在代入真实初始数据 $x_0$ 时恰好等于其前向扩散过程的精确离散时间逆过程，并为离散时间前向扩散过程的精确可逆性建立了广义理论框架。 |
| [^310] | [VeriLoop: Deterministic Evidence Gates and Path-Isolated Cross-Model Auditing for Autonomous Research](https://arxiv.org/abs/2611.38363) | VeriLoop提出一种双层治理框架，用零成本的确定性机械门控在付费LLM审计前拦截71.4%的缺陷自主研究工作区，并结合只读跨模型审计与冻结SHA-256基准实现非循环评估。 |
| [^311] | [MERLIN-DDx: Learning Clinical Diagnostic Reasoning from Reference-Filtered Traces](https://arxiv.org/abs/2611.37309) | 提出四阶段生成器-验证器流水线，借助外部临床参考和真实患者结局自动构建并验证临床诊断推理轨迹，产出包含10,400例住院、124,510条阶段记录的MERLIN-DDx数据集，为大模型学习临床鉴别诊断推理提供了稀缺的监督数据。 |
| [^312] | [The Scratchpad Complexity of Autoregressive Multiplication with Hard Attention](https://arxiv.org/abs/2611.35367) | 本文解决了因果硬注意力Transformer进行N比特整数乘法所需的辅助token（草稿纸）复杂度问题，证明了在固定深度和头数下，即使词表增长，小草稿预算下成功生成乘积的概率仍指数级小，并给出单层单头打包FFT达到线性草稿的最优构造。 |
| [^313] | [Post-Hoc Critic Comparison and Adaptive Routing via Split-Point Analysis for Offline Reinforcement Learning](https://arxiv.org/abs/2611.35248) | 提出分割点分析（SPA）这一轻量级事后诊断方法，用于比较、排序和自适应路由多个预训练评估器，从而实现离线强化学习中有效的多评估器聚合。 |
| [^314] | [A Two-Stage Training Protocol for Indoor Wall Geometry Inference from Sparse 5G RSSI Observations](https://arxiv.org/abs/2611.35206) | 该论文提出一种两阶段训练协议，通过以RSSI热图重建作为前置任务来解决Transformer编码器在稀疏空间观测下的崩塌问题，从而实现从稀疏5G信号强度测量中推断室内墙体几何结构。 |
| [^315] | [Training decision models for simulating human respondents](https://arxiv.org/abs/2611.31613) | 在历史受访者选择数据上对KEV决策模型进行选择训练，可将LLM合成受访者在跨领域留存研究上的处理效应误差降低22%至89%，且小模型可胜过更大的现成模型。 |
| [^316] | [Blind to What They Can Fix: A Detection Gap in Self-Improving Agents](https://arxiv.org/abs/2611.29807) | 研究发现自我改进智能体能写出高分程序，但其自建的运行时检查在环境变化后对一半以上的失败视而不见，而这些失败其实可通过正常运行记录检测并由智能体自身修复。 |
| [^317] | [The Window Lever: Longer Observation Windows Outweigh the Observed Effects of Data, Capacity, and Architecture in Customer Behavior Forecasting](https://arxiv.org/abs/2611.26521) | 在长时程客户行为预测中，将观察窗口从8周延长到16周所带来的性能提升超过了增加数据量、扩大模型容量或采用新架构的效果，且匹配测试表明这一增益甚至被原始比较所低估。 |
| [^318] | [DyNA-Mixer: Decoupling Time and Topology for Scalable Dynamic Node Affinity Prediction](https://arxiv.org/abs/2611.24426) | DyNA-Mixer 通过将时间演化建模与拓扑结构建模解耦，在保证计算可扩展性的同时捕捉多尺度时间模式与全图协同模式，实现了可扩展的动态节点亲和度预测。 |
| [^319] | [MINT: Meeting-time Indicators for Truncation in Multi-Step Off-Policy RL](https://arxiv.org/abs/2611.24413) | 该论文提出 MINT 方法，用一个基于行为轨迹与目标轨迹首次相遇时间的二元停止指标来替代传统多步离策略强化学习中的逐轨迹系数乘积，从而免除了对敏感截断长度超参数、转移模型及混合时间估计的依赖，同时兼顾方差控制与长时程信号。 |
| [^320] | [Optimize the Cob, Then the Kernel: Optimizing Beam Search for Generative Recommendation Inference](https://arxiv.org/abs/2611.23339) | 该论文提出利用Tree Attention将束搜索的各条束沿序列维度拼接以消除冗余KV缓存访问，并结合静态KV缓存分配、图编译、算子融合与词表约束解码等系统优化，在不依赖自定义内核的前提下大幅提升了生成式推荐推理中束搜索的效率。 |
| [^321] | [Reversing the text is not reversing the path: a fixed-text measure without a zero, and an assembly-order comparison that vanishes identically](https://arxiv.org/abs/2611.23049) | 该论文指出单篇固定文本上的逆转比较度量（拟“熵产生”）缺乏由定理保证的零点，并利用在全部 n! 种句子排列下评分所得到的精确反对称性 Δ(π) = −Δ(π∘rev) 为其赋予零点，证明基于文本逆转的组装顺序比较恒为零，进而以作者排布的无量纲有界中位秩作为文本组织程度的替代度量。 |
| [^322] | [Outcome-Balanced PPO and Policy-Induced Flow Rectification for Flow-Based VLA Policies](https://arxiv.org/abs/2611.22878) | 提出一种结合结果平衡PPO（利用任务成功率重加权并重缩放优势）与策略诱导流整流（周期性刷新速度场表示）的强化学习框架，以解决基于流的VLA策略后训练中速度场几何变化和多任务学习信号不均衡两大难题。 |
| [^323] | [Spatially local mini-batching for implicit neural representations](https://arxiv.org/abs/2611.22236) | 本文证明低秩神经表示（LRNR）凭借其“局部更新仅通过每层少量系数作用于共享基”的结构特性，可以使用自适应网格单个单元内的点进行空间局部小批量训练，突破了传统INR必须在全域上采样训练的限制，并以Kolmogorov宽度论证提供了理论支持。 |
| [^324] | [The novelty exposed: ablation, reproducibility and transparency in 40 technical reports of open-weight large language models (LLMs)](https://arxiv.org/abs/2611.20003) | 该研究通过分析Hugging Face库代码与40份随机抽样的开放权重LLM技术报告，发现2025年新增的48种架构大多复用现有模型（以Llama为主）的核心模块，且73项新颖性声明中仅19项有消融实验支持，揭示了当前LLM技术报告在新颖性验证、可复现性和透明度方面的普遍不足。 |
| [^325] | [Pyrite: Building and Benchmarking Protein-Ligand Pose Ranking Agents](https://arxiv.org/abs/2611.14511) | 提出了包含1500个蛋白质-配体构象对的成对构象排序基准Pyrite，发现专家化学家的排序表现接近随机水平，并开发了两个基于大语言模型的智能体（PyriteReasoner和PyriteFeaturizer）来实现自动化构象排序。 |
| [^326] | [ScaleBrain: A Scale-Consistent Framework for EEG Foundation Models](https://arxiv.org/abs/2611.14035) | 提出了ScaleBrain——一个尺度一致的EEG基础模型预训练框架，通过在模型输入与优化目标两个层面显式协调多尺度表示，解决了现有方法中特征与原始信号尺度特性对应关系隐式、部分时间尺度监督不足的问题。 |
| [^327] | [Rethinking Radar 3D Perception: Representation Learning from Raw Spectra](https://arxiv.org/abs/2611.12334) | 该论文挑战了“原始雷达频谱过于嘈杂而无法直接学习”的传统假设，提出将“局部损坏下可重建的成分”定义为结构信号，并据此采用自监督掩码建模直接从密集原始雷达频谱学习表征，从而改进3D雷达感知。 |
| [^328] | [Network Contention State Aware Dynamic Optimizer for Accelerator Collective Communication Libraries](https://arxiv.org/abs/2611.10984) | 提出了一种网络争用感知的双智能体运行时优化器，利用LSTM检测器结合序列概率比检验区分持续争用与瞬时流量尖峰，并通过基于D3QN与保守Q学习的配置选择器动态调整NCCL参数，从而在背景流量环境下大幅提升大规模分布式AI训练的集合通信性能。 |
| [^329] | [QRAE: Query-Relevant Attention Entropy for Context Compression in DeepSearch Agents](https://arxiv.org/abs/2611.07976) | 提出QRAE方法，通过查询相关注意力熵对DeepSearch智能体检索到的文本块进行在线评分与筛选，将高价值证据保留在推理上下文中并缓存不确定内容，从而在多步搜索推理中有效压缩上下文、降低token消耗与延迟。 |
| [^330] | [Predictive Gains and Causal Exclusions](https://arxiv.org/abs/2611.03861) | 该论文定义了“预测增益”概念，证明预测器可从因果上无关的输入中获得精度增益、梯度训练会引入并持续保留干预响应预测误差，从而说明拟合观察性或干预性分布均无法确立或保证预测器中的因果排除。 |
| [^331] | [Subspace Representations for Synthetic-to-Real Transfer in 3-D Surface Inspection](https://arxiv.org/abs/2611.02744) | 该论文证明在三维表面检测的合成到真实迁移中，最近子空间分类器的性能变化可由仅从无标注合格扫描测得的子空间外特征偏移（泄漏）所界定，为无需目标缺陷标注的检测提供了理论基础。 |
| [^332] | [ReFrame: Silence-Aware Compute Reclamation for Full-Duplex Speech Models](https://arxiv.org/abs/2611.01835) | ReFrame 提出了一种静音感知的全双工语音推理框架，通过互静音推测（MSS）、侦听帧推测（LFS）和帧预算再投资（FBR）三种机制回收对话中静音和侦听阶段的冗余计算，并将节省的算力再分配给外部检索和语言模型任务。 |
| [^333] | [Interpretable Meta-Policies for Neural Decision Making](https://arxiv.org/abs/2610.37451) | NEXUS通过将可解释的符号推理置于高层技能层面而非低层原子动作，将神经技能与符号元策略相结合，在保持环境性能的同时大幅降低符号复杂度，使智能体策略更可解释、更符合目标对齐且不易发生奖励作弊。 |
| [^334] | [Freeze, Don't Clone: Fine-Tuning with Expressive Policies Without Retaining Offline Data](https://arxiv.org/abs/2610.36247) | 本文发现离线数据消失后持续进行行为克隆会通过行为反馈循环导致性能退化，提出冻结预训练表达性策略先验并停止在线行为拟合的方法，在七个OGBench域上显著提升了IFQL、FQL和QC等算法在无需保留离线数据场景下的微调效果。 |
| [^335] | [FOCUS: Active Critic Learning for Long-Horizon Language Model Agents](https://arxiv.org/abs/2610.35801) | FOCUS是一种强化学习方法，通过选择性分支对预计最能降低估计误差的状态进行续写采样，实现评论家网络的主动学习并获得更准确的价值估计，从而解决长程语言模型智能体中稀疏奖励导致的信用分配难题。 |
| [^336] | [ReDence: A Hybrid Agentic and Decision-Model Framework for Rapid, Evidence-Grounded Detection of Modern Social Engineering Scams](https://arxiv.org/abs/2610.30963) | 该论文提出开源混合框架ReDence，通过微调多模态智能体“调查员”与专用“决策器”模型协同工作，实现对社会工程学诈骗的快速、自适应、基于证据的自动化检测。 |
| [^337] | [When Does Training on Synthetic Data Provably Work?](https://arxiv.org/abs/2610.28036) | 该论文从理论上刻画了合成数据训练何时可证明有效：在密度比受控时给出有限样本超额误差界，但若真实分布在合成分布支撑之外且假设类足够有表达能力，则仅凭合成风险无法保证真实世界的误差。 |
| [^338] | [Internalizing Chain-of-thought into Looped Transformers](https://arxiv.org/abs/2610.25998) | 本文提出一族循环Transformer，将思维链的逐步推理内化为潜空间迭代，无需虚拟token即可在更小的上下文窗口和更少的生成token下模拟任意图灵机，从而显著降低计算开销。 |
| [^339] | [DISCERN: Identifiable Disease Evidence for Generalizable Medical Multimodal Learning](https://arxiv.org/abs/2610.23952) | 该论文提出DISCERN框架，基于潜在结构因果模型从入组选择偏倚中恢复最小选择统计量，从而识别出对选择偏移不变、可完全蕴含于跨模态交互中的疾病证据，提升医学多模态模型的跨队列泛化能力。 |
| [^340] | [GIFT-Eval-CTX: A Benchmark For Contextual Forecasting Model Evaluation](https://arxiv.org/abs/2610.17794) | 提出 GIFT-Eval-CTX 基准，包含跨 20 个数据集的 10,000 个带有从已实现未来中提取的结构化宏观与微观效应标注的实例，用于系统评估预测模型能否将经验证的未来信息转化为准确的数值预测轨迹。 |
| [^341] | [PotentialEP: Backprop-Free Training of CIFAR-Scale Generative Models via Equilibrium Propagation](https://arxiv.org/abs/2610.14409) | 该论文提出PotentialEP方法，证明加入单个线性注入项的预测编码网络在弛豫过程中其可见层可天然携带能量匹配所需的梯度，从而实现无需反向传播的CIFAR规模生成模型训练，适配模拟神经形态硬件。 |
| [^342] | [In-Ride Alcohol-Impairment Detection in E-Scooterists with False-Alarm Control](https://arxiv.org/abs/2610.11783) | 本文提出一种利用车载惯性及油门传感器在电动滑板车骑行过程中实时检测骑行者酒精损害的新方法，并提供了可证明的误报率界限。 |
| [^343] | [DeepTopoClustering: Unsupervised Derivation of Surface Process Taxonomy from 4D Point Clouds for Topographic Monitoring](https://arxiv.org/abs/2610.09860) | 提出了一种无监督深度聚类框架DeepTopoClustering，通过将变化四维对象转化为GeoMorphogram分布序列并利用卷积自编码器与分层聚类目标学习潜在嵌入，从而从永久激光扫描点云中自动推导出地表变化过程的层次分类体系，实现地形变化监测。 |
| [^344] | [What pass@k Cannot Measure: Evaluating Diversity and Capability Retention after Post-Training](https://arxiv.org/abs/2610.07405) | 论文指出 pass@k 只反映解题概率而忽略输出分布的多样性，并通过实验证明 GRPO 与 RFT 两种后训练方法虽在 pass@k 上表现相似，却使多样性指标朝相反方向变化，说明仅用 pass@k 评估后训练效果是不充分的。 |
| [^345] | [ParaGeo: Decomposing Paralinguistic Variation into a Shared Latent Geometry](https://arxiv.org/abs/2610.03125) | ParaGeo通过内容匹配分解方法证明，冻结语音语言模型内部存在跨语言内容稳定可复现的副语言属性共享低维潜在几何结构。 |
| [^346] | [Low-Budget Active Learning through Entropic Optimal Transport](https://arxiv.org/abs/2610.01199) | 本文提出以熵正则最优传输（Sinkhorn散度）作为核心集选择准则，在预训练自监督模型的特征空间中进行低预算主动学习的样本选择，兼具与维度无关的样本复杂度理论保证和计算高效性，可通过基于梯度的算法结合交换式局部搜索快速求解。 |
| [^347] | [Group-Invariant Statistics Determine Embedding Geometry: Harmonic Analysis of Representations from Bach to the Night Sky](https://arxiv.org/abs/2610.00647) | 该论文将语言模型嵌入几何的对称性理论从阿贝尔群的平移对称推广到任意群，证明只要词共现统计在群 G 下不变，学到的词嵌入就必然由 G 的不可约表示的矩阵元素构成，从而统一解释了圆形和“薯片状”等流形结构的来源。 |
| [^348] | [Learning to Explain While Planning: Rule-Aligned Diffusion Planning for Autonomous Driving](https://arxiv.org/abs/2609.39995) | 提出规则对齐扩散规划器（RADP），通过在扩散训练目标中引入可微分驾驶规则，使自动驾驶规划器在专家数据稀缺的长尾场景下也能生成安全合规的轨迹，并提供规则层面的可解释性。 |
| [^349] | [Mara Chain: Rethinking Failure as a Stepping Stone for AI System Auto-Evolution](https://arxiv.org/abs/2609.35855) | 提出Mara Chain方法，不丢弃被拒绝的候选方案，而是利用先前尝试积累的证据对其进行固定深度的迭代精炼，把失败转化为AI系统自动优化的垫脚石，避免重复相同的失败模式。 |
| [^350] | [G$^3$-LoRA: Organizing Reward-Weighted Video Data with Gradient-Guided Grouped LoRA](https://arxiv.org/abs/2609.35189) | 该论文提出G³-LoRA方法，通过探测奖励加权视频数据的类别级梯度、按残差梯度兼容性聚类并训练分组LoRA专家后经权重合并与在策略蒸馏整合，解决了异构奖励数据在文生视频后训练中更新方向不兼容的问题。 |
| [^351] | [ALDER: Discovering the Laws of a World by Acting in It](https://arxiv.org/abs/2609.33728) | ALDER通过主动设计并执行新实验来检验、区分和修订候选方程，从而在与世界的交互行动中发现显式、透明且可检验的世界规律。 |
| [^352] | [LocUS: Head Selection and Subspace Projection for Targeted Activation Steering](https://arxiv.org/abs/2609.31122) | 提出 LocUS 方法，通过在解嵌矩阵中识别属性特定的线性子空间、将引导变换限制在该子空间并局部化到稀疏的注意力头子集，实现了更精准、对无关能力副作用更小的定向激活引导。 |
| [^353] | [Retraction-Based Gradient Projection Algorithms on Manifolds](https://arxiv.org/abs/2609.30885) | 本文提出了黎曼流形上基于回缩的凸优化框架，建立了多种步长规则下基于回缩的梯度投影算法的收敛性结果，并成功应用于加权低秩逼近和图像补全问题。 |
| [^354] | [Reliability-aware Cross-sample Enhancement for Robust Multimodal Sentiment Analysis](https://arxiv.org/abs/2609.30470) | 提出可靠性感知跨样本增强（RCE）框架，通过自适应变分信息瓶颈建模模态不确定性并抑制噪声，同时利用跨样本检索高置信度语义一致的邻居样本来增强表示，统一解决了多模态情感分析中的噪声干扰与模态缺失问题。 |
| [^355] | [Well-posedness of neural turbulence closures and tangent dissipation](https://arxiv.org/abs/2609.19647) | 该文为神经湍流闭合建立了适定性理论，证明全局切向耗散——可通过强制非负切向扩散的精确积分构造或对切向反应违反施加惩罚来促进——能够保证解的存在性、唯一性以及后验误差与先验残差之间的全局逆敏感度界。 |
| [^356] | [QuanText: Protecting Dataset-Level Secrets in Textual Data Sharing](https://arxiv.org/abs/2609.17995) | QuanText提出了一种无需训练、与大语言模型无关的文本随机量化数据发布机制，能够在保护文本数据集中数据集级全局秘密（如敏感属性比例）的同时保持数据效用，弥补了差分隐私对聚合属性保护不足的缺陷。 |
| [^357] | [MoveBench: A Benchmark for Global-Scale Wildlife Movement Forecasting](https://arxiv.org/abs/2609.15780) | 该论文提出了首个大规模概率性野生动物运动预测基准MoveBench，涵盖127个国家110个物种的260万个GPS定位点及16亿环境栅格数据，并提出概率评估协议，揭示现有预测方法在野生动物轨迹预测上泛化能力不足。 |
| [^358] | [CoVeR: Coverage-Based Token Pruning for Multi-View 3D Reasoning in VLMs](https://arxiv.org/abs/2609.08345) | 提出CoVeR，一种无需训练、仅依据token坐标的空间覆盖度进行确定性视觉token剪枝的方法，解决多视角3D推理中冗余token过多及现有剪枝方法覆盖不足的问题。 |
| [^359] | [Matryoshka Hash Representations for Model-Aware Compact Semantic Retrieval](https://arxiv.org/abs/2609.07276) | 该论文提出俄罗斯套娃式哈希表示，使同一个压缩编码的各长度前缀均可直接检索，从而让检索系统无需重新编码语料库就能灵活地在不同字节预算下切换效率与质量的权衡点。 |
| [^360] | [Solution-space heterogeneity shapes federated learning dynamics across partial differential equations](https://arxiv.org/abs/2609.05012) | 该论文提出解空间 PDE-Dirichlet 协议，为偏微分方程联邦学习提供了可迁移的非独立同分布数据定义，推导出分配异质性与 Dirichlet 浓度的精确反比关系，并揭示了解空间异质性驱动梯度分歧与参数发散的动力学机制。 |
| [^361] | [The microscope is the mask: privileged views and labels from a cryo-ET forward model](https://arxiv.org/abs/2609.04325) | 该论文提出CARNIVAL模型，巧妙利用冷冻电子断层扫描前向模型模拟产生的损坏配对视图作为自监督学习信号，并将模拟中蛋白质的位置和身份等特权信息融入模型架构与损失函数，无需微调即可在真实断层图上完成蛋白质分类与检测。 |
| [^362] | [Quantum Federated Learning Based on Bures--Uhlmann Geometry for Heterogeneous Noisy Clients](https://arxiv.org/abs/2608.28379) | 该论文提出将参数空间几何从纯态扩展到噪声客户端实际制备的混合态，利用混合态几何张量的实部（Bures度量）作为局部预条件子、虚部（平均Uhlmann曲率）构建动态聚合规则，从而有效应对量子联邦学习中噪声量子设备的数据与硬件异构性问题。 |
| [^363] | [Continuous Adversarial MeanFlow Transfer](https://arxiv.org/abs/2608.19540) | 该论文提出MeanFlow-Transfer方法，通过统一速度表示和对抗训练，同时解决跨领域适应和生成器加速问题，使异构预训练模型能高效迁移到新领域。 |
| [^364] | [Cross-View Correspondence Is a Measurement Intervention: Two-Sided Validation for Agent Evaluation and Credit Assignment](https://arxiv.org/abs/2608.17713) | 本文提出跨视角对应关系应被视为测量干预，并开发了包含双向验证、全最优识别和不确定性传播的三部分审计框架，以确保智能体评估和信用分配的可靠性。 |
| [^365] | [Abra: Scaling Diffusion Image Training](https://arxiv.org/abs/2608.17286) | 本文通过 Abra 模型在跨越三个数量级的计算预算下系统研究了文本到图像扩散模型的扩展定律，发现其计算最优数据需求是语言模型的十倍，且对过度训练具有鲁棒性，并证明可预测性延伸到生成质量。 |
| [^366] | [Task-Anchored Representation Shaping for Pre-Trained Model-Based Continual Learning](https://arxiv.org/abs/2608.16345) | TAILS通过固定任务锚作为持久参考，将样本特征与累积知识进行关联，从而在不依赖任务特定路径的情况下提升跨任务预测的可靠性。 |
| [^367] | [Counterfactual Worlds, Real Diagnosis: Training Diagnostic LLMs with Data Flywheels, Causal Weakness Mining, and Stage-Localized RL](https://arxiv.org/abs/2608.03674) | 该论文提出DiagLoop框架，将一次性编写的成文化物理关系或临床指南转化为反事实世界的监督信号，并结合因果薄弱点挖掘与阶段定位强化学习，训练出可本地部署、具备可验证因果推理能力的诊断型大语言模型。 |
| [^368] | [CausalOPD: First-Wrong-Step Curriculum Online Process Distillation for Causal Chain Reasoning](https://arxiv.org/abs/2608.03673) | 提出CausalOPD框架，通过课程式在线过程蒸馏定位并纠正因果链推理中学生模型的首个错误步骤，将大语言模型蒸馏为可本地部署的小模型并防止早期过程级错误沿推理链累积放大。 |
| [^369] | [Domain-Specific Evaluation of Urdu Text-to-Speech Systems across Four Speech Domains](https://arxiv.org/abs/2608.02235) | 本文对四个公开可用的乌尔都语TTS系统在正式、会话、文学和情感四种语音领域进行了多指标领域特定评估，发现商业系统整体可懂度最佳，且各系统质量随文本领域不同而显著变化。 |
| [^370] | [Toward Plasticity-Preserving KL Regularization for Capability Retention in LLM Reinforcement Learning](https://arxiv.org/abs/2608.01743) | 提出了正确性条件KL正则化（CoKL），将能力保持约束从完整输出分布缩小到以正确性为条件的响应分布，从而在保留基座模型已有能力的同时最小化对学习新任务的干扰。 |
| [^371] | [Not the Dimension, the Norm: What Matters in Gradient-Free Weight Perturbation of Language Models](https://arxiv.org/abs/2608.01624) | 该研究发现，在语言模型的无梯度权重扰动适配中，扰动的范数才是关键因素，而非搜索维度，仅扰动12到16个标量的冻结框架即可取得接近全权重搜索的效果。 |
| [^372] | [Recall Before You Rank: Similarity-Guided Top-$K$ Reuse for Efficient Long-Context Attention](https://arxiv.org/abs/2607.27692) | ReTopK是一种无需训练的方法，通过复用历史相似查询的Top-K支持集来加速长上下文动态稀疏注意力，消除选择器随上下文长度的线性开销，同时保留大部分精确Top-K的注意力质量。 |
| [^373] | [Learned, Relied Upon, or Necessary? Separating Checkpoint Dependence from Task-Level Value in Sheaf Graph Neural Networks](https://arxiv.org/abs/2607.25387) | 该论文提出LRN-Evaluation评估框架，通过“习得、依赖、必需”三项测试，将层束图神经网络在固定检查点处对学习到的边条件映射的依赖性与该映射的实际任务级价值分离开来，从而检验学习映射是否真正必要。 |
| [^374] | [Twisted Schr\"odinger Bridge Matching](https://arxiv.org/abs/2607.16987) | 本文提出扭曲薛定谔桥匹配方法，将扩散薛定谔桥匹配（DSBM）从零势参考过程推广到由时变可微势诱导的扭曲布朗运动参考过程，从而解决了广义薛定谔桥问题。 |
| [^375] | [PsiLogic: Chaos-Aware Active Cancellation for Adam with a Fair Cross-Domain Benchmark](https://arxiv.org/abs/2607.16268) | 该论文对 PsiLogic 混沌感知信任因子检测器进行了严格的跨领域多种子评估，结果表明其并未带来优于调优 AdamW 的收益，检测器实际上退化为一个恒定的约 2% 缩放因子。 |
| [^376] | [When Do Multi-Agent Systems Help? An Information Bottleneck Perspective](https://arxiv.org/abs/2607.16133) | 本文从信息瓶颈视角揭示了多智能体系统相对单智能体系统的优势本质——在有限中继带宽下，压缩冗余上下文能提升效率但可能损失任务相关信息，这一基本权衡决定了多智能体系统何时优于单智能体系统。 |
| [^377] | [ALER-TI: Aligned Latent Embedding Retrieval for Time Series Imputation](https://arxiv.org/abs/2607.07640) | 提出检索增强框架ALER-TI，通过潜在嵌入对齐（LEA）利用历史模式补充受损的局部上下文，实现更可靠的时间序列缺失值插补。 |
| [^378] | [Black-Box Inference of LLM Architectural Properties with Restrictive API Access](https://arxiv.org/abs/2607.01313) | 本文提出NightVision攻击方法，证明即使商业API仅提供每个token的单个对数概率且禁止logit偏置，攻击者仍可推断出LLM的隐藏维度、深度和参数数量等关键架构信息。 |
| [^379] | [Optimization Dynamics Imprint Semantic Specificity in Contrastive Embedding Norms](https://arxiv.org/abs/2606.30625) | 本文通过优化动力学理论框架解析性地解释了对比嵌入模型中嵌入范数与语义特异性相关的现象，并证明这些范数可作为无需重新训练的“免费”校准信号来提升检索性能。 |
| [^380] | [When Can Conformal Risk Control Certify LLM Outputs? Bounds, Impossibility, and Adaptation for Structured Generation](https://arxiv.org/abs/2606.29054) | 该论文刻画了保形风险控制认证LLM结构化输出的可行边界，证明了当基础风险超过目标时任何无分布方法的最小弃权率下界，给出了闭式可行性测试，并通过716种配置验证了认证相图与自适应方法。 |
| [^381] | [Topological Out-of-Domain Generalization in Dynamical Systems Reconstruction](https://arxiv.org/abs/2606.22969) | 本文从数学上分析了现有动力系统重构模型在跨越临界点等域外预测中泛化能力受限的根本原因，并提出基于拓扑的方法来实现超越训练范围的域外泛化。 |
| [^382] | [Sensorimotor World Models: Perception for Action via Inverse Dynamics](https://arxiv.org/abs/2606.20104) | 该论文提出感知运动世界模型（SMWM），利用逆动力学正则化进行端到端训练，同时解决表征坍缩问题并学习与动作对齐的表征，使世界模型聚焦于环境中可控的自由度。 |
| [^383] | [WallZero: Mastering the Game of WallGo with Strategic Analysis](https://arxiv.org/abs/2606.17847) | 本文提出基于AlphaZero的WallZero智能体，通过定制的动作与特征设计在WallGo游戏中击败职业围棋棋手，并利用其对游戏公平性和关键制胜策略进行了分析。 |
| [^384] | [Exact Posterior Score Estimation for Solving Linear Inverse Problems](https://arxiv.org/abs/2606.17048) | 该论文首次在线性高斯逆问题和一般高斯插值框架下以闭式形式导出精确后验分数，证明后验采样可等价转化为一个偏移枢轴处的去噪问题，并提出EPS训练目标，其最优解即为精确的后验去噪器。 |
| [^385] | [Neural Slack Variables for Shape Constraints](https://arxiv.org/abs/2606.13803) | 本文提出“神经松弛变量”方法，通过耦合一个联合学习的辅助网络，将神经网络中的形状约束（如单调性、凸性）执行转化为回归问题，从而避免约束梯度在满足处消失、防止可行点重新违约。 |
| [^386] | [Learning Instance-Adaptive Low-Rank Orthogonal Subspaces for Clothes-Changing Person Re-Identification](https://arxiv.org/abs/2606.11661) | 提出Ortho-ReID框架，从VLM文本描述中建模实例自适应的低秩服装子空间，并通过几何正交约束提取与服装无关的身份特征，实现更稳健的换装行人重识别。 |
| [^387] | [Information-Geometric Optimization on Spheres](https://arxiv.org/abs/2606.07588) | 本文基于庞加莱球与伯格曼球的双曲信息几何设计了两种球面信息几何优化流，利用广义藏本振子系综计算自然搜索梯度并实现优化算法，同时揭示了伯格曼球中的自然梯度策略与量子决策之间的联系。 |
| [^388] | [Learning Explicit Behavioral Models with Adaptive Questions and World-Model Probes](https://arxiv.org/abs/2606.07127) | 该论文提出了显式符号行为模型（ESBM），将任务性能与基于证据的问答和可执行机制预测相结合，并在训练过程中通过自适应问题与主动世界模型探针，使智能体行为可解释、可诊断且能适应环境变化。 |
| [^389] | [Neural Networks Provably Learn Spectral Representations for Group Composition](https://arxiv.org/abs/2606.02993) | 该论文证明两层神经网络在群复合任务中的训练动力学等价于表示论能量泛函上的黎曼梯度上升，神经元几乎必然收敛到不可约表示且跨层傅里叶系数实现最小秩旋转对齐，从而为特征学习提供了表示论解释并揭示了矩阵值群表示的新颖低秩压缩现象。 |
| [^390] | [BenchEvolver: Frontier Task Synthesis via Solution-Centric Evolution](https://arxiv.org/abs/2606.01286) | 提出了以解法为中心的演化框架 BenchEvolver，通过演化参考解法自动将现有编程题目转化为更难、可验证的新基准任务，从而解决前沿大模型导致的基准饱和问题。 |
| [^391] | [Picid: A Modular Evaluation Infrastructure for Reproducible PHM Across Tasks and Domains](https://arxiv.org/abs/2605.28345) | Picid是一个模块化评估基础设施，将PHM（故障预测与健康管理）的评估流程形式化为显式、可执行且可复现的协议，解决了跨任务和跨领域结果难以复现与比较的问题，并通过统一接口支持故障检测、诊断与预测任务。 |
| [^392] | [Inference Time Context Sparsity: Illusion or Opportunity?](https://arxiv.org/abs/2605.24168) | 该论文提出大语言模型推理中注意力的计算与内存瓶颈是人为且不必要的约束，主张未来应采用沿上下文维度的极端但有原则的稀疏性，并以理论和实证证据论证密集注意力本质上是有损的。 |
| [^393] | [CAFD: Concept-Aware DNN Fault Detection using VLMs](https://arxiv.org/abs/2605.24008) | CAFD 提出了一种基于学习的 DNN 故障检测方法，通过整合模型输出信号、距离特征以及利用视觉语言模型提取的新颖“概念失败率”（CFR）语义特征，在保持计算效率的同时实现了更优的故障检测性能。 |
| [^394] | [A mathematical theory of balancing relational generalization and memorization](https://arxiv.org/abs/2605.22972) | 该论文引入了“带例外的传递推理”这一新任务范式，并通过解析刻画核岭回归模型的行为，建立了关于学习系统如何在关系泛化与例外记忆之间取得平衡的数学理论。 |
| [^395] | [Improving Reproducibility in Evaluation through Multi-Level Annotator Modeling](https://arxiv.org/abs/2605.13801) | 该论文提出了一种多层次自助法建模标注者行为的方法，以应对AI评估中因人类评分者偏见与主观差异导致的可复现性危机。 |
| [^396] | [When and Why is Optimistic Multiplicative Weights Slow? The Geometry of Energy Dissipation](https://arxiv.org/abs/2605.13242) | 本文提出了一个基于能量耗散几何的新分析框架，精确量化了解释了OMWU算法在二人零和博弈中最后迭代收敛缓慢的机理，并给出了具有唯一纳什均衡博弈上KL散度的线性收敛速率。 |
| [^397] | [Augmented Lagrangian Method for Last-Iterate Convergence for Constrained MDPs](https://arxiv.org/abs/2605.11694) | 本文提出基于经典不精确增广拉格朗日方法的通用框架，为约束马尔可夫决策过程实现了单条最后迭代策略的可证明收敛性，解决了混合策略因计算和内存开销过大而难以实际部署的问题。 |
| [^398] | [The two clocks and the innovation window: When and how generative models learn rules](https://arxiv.org/abs/2605.10019) | 该论文揭示生成模型训练中存在两个时间尺度——“规则有效时钟”与“记忆化时钟”，并定义了两者的“创新窗口”：模型只有在该窗口内才能学到真正的规则而非记忆训练数据，且这两个时钟分别受规则复杂度、模型容量和数据规模的不同规律支配。 |
| [^399] | [Kintsugi: Learning Policies by Repairing Executable Knowledge Bases](https://arxiv.org/abs/2605.09487) | Kintsugi 提出了一种白盒策略学习框架，将具身智能体的策略改进建模为对类型化可执行知识库的验证式修复与局部编辑，使策略知识可检查、可验证、可重组和可重用，而非依赖测试时的语言模型推理。 |
| [^400] | [Tessellations of Semi-Discrete Flow Matching](https://arxiv.org/abs/2605.07513) | 该论文证明了半离散流匹配中的终端分配区域同胚于开单位球，但与最优传输中的拉盖尔单元不同，这些区域可以是非凸的且具有弯曲边界。 |
| [^401] | [VQ-SAD: Vector Quantized Structure Aware Diffusion For Molecule Generation](https://arxiv.org/abs/2605.00354) | 提出VQ-SAD方法，通过冻结的VQ-VAE将原子和键编码量化为潜在变量并在潜在空间中执行扩散，同时结合结构信息实现可学习的节点和边噪声调度，用于更紧凑、更具结构感知能力的分子生成。 |
| [^402] | [Beyond Importance Sampling: Rejection Policy Optimization](https://arxiv.org/abs/2604.14895) | 提出拒绝策略优化（RPO），用有界可微的sigmoid接受门控替代重要性比率加权，通过其诱导的有效梯度权重 $w(r)=r\,g'(r)$ 平滑抑制极端比率样本的梯度贡献，从而在理论上保证梯度偏差有限且梯度估计二阶矩有界。 |
| [^403] | [Structure- and Stability-Preserving Learning of Port-Hamiltonian Systems](https://arxiv.org/abs/2604.13297) | 提出了一种放宽凸性约束、可保留哈密顿结构并支持多平衡点稳定性学习的神经网络端口哈密顿系统建模方法。 |
| [^404] | [A Diffusion-Contrastive Graph Neural Network with Virtual Nodes for Wind Nowcasting in Unmonitored Locations](https://arxiv.org/abs/2604.10328) | 该论文在扩散-对比图神经网络中引入“虚拟节点”，构建深度自监督框架，无需部署新传感器即可实现对无观测站地区的风速临近预报，并在荷兰数据上显著降低了预报误差。 |
| [^405] | [Decoupling cluster membership and label confidence for partial multi-label learning](https://arxiv.org/abs/2604.09359) | 提出DC-PML方法，将聚类隶属度与标签置信度解耦建模，避免了用归一化隶属度加权置信度修正所导致对低隶属度相关标签监督被削弱的问题。 |
| [^406] | [VertAX: a differentiable vertex model for learning epithelial tissue mechanics](https://arxiv.org/abs/2604.06896) | 提出了基于JAX的可微分顶点模型框架VertAX，将上皮组织力学的正向模拟、参数推断和逆向设计统一于双层优化中，并系统比较了三种通过力学平衡求导的策略。 |
| [^407] | [Gym-Anything: Turn Any Software into an Agent Environment](https://arxiv.org/abs/2604.06126) | Gym-Anything 提出多智能体框架，通过编码智能体自动配置软件并生成安装证据、审计智能体依据质量清单独立验证，从而将任意软件自动转化为计算机使用智能体的交互环境，并已应用于覆盖广泛职业的 200 个软件应用。 |
| [^408] | [Towards protein folding pathways by reconstructing protein residue networks with a policy-driven model](https://arxiv.org/abs/2604.04677) | 该研究改进了策略驱动的PD-ND方法，通过证明部分天然捷径网络的接触级数与两类及多态蛋白的折叠速率强相关（皮尔逊系数最高达-0.94），为PD-ND轨迹作为蛋白质折叠路径的合理性提供了量化证据。 |
| [^409] | [Unbounded Density Ratio Estimation and Its Application to Covariate Shift Adaptation](https://arxiv.org/abs/2603.29725) | 提出了一种利用源和目标分布无标签数据的三步估计框架（相对密度比估计—截断—逆变换）来估计无界密度比，并将其作为重要性权重实现稳健的协变量偏移回归适应。 |
| [^410] | [SALMUBench: A Benchmark for Sensitive Association-Level Multimodal Unlearning](https://arxiv.org/abs/2603.26316) | 该论文提出了SALMUBench，一个用于评估多模态模型中敏感关联级信息遗忘的基准测试，通过受损模型与干净模型的对比以及结构化保留集评估协议，能够精确衡量遗忘效果与附带损害。 |
| [^411] | [Model Selection and Parameter Estimation for Multidimensional Gaussian Mixture Models with a Common Covariance Matrix](https://arxiv.org/abs/2603.19657) | 该论文针对已知共同协方差矩阵的多维高斯混合模型，提出基于傅里叶协方差矩阵的谱方法进行模型阶数选择与分量均值估计，证明了区分 $k$ 分量与 $(k-1)$ 分量混合模型需要 $\Omega(\Delta^{-(4k-4)})$ 个样本的极小化极大下界，并给出了样本量为 $\Delta^{-(8k-8)}$ 阶的谱阈值oracle估计器、实用的奇异值比率估计器以及基于MUSIC型投影目标的分数初始化梯度下降均值估计方法。 |
| [^412] | [Data-driven forced response analysis with min-max representations of nonlinear restoring forces](https://arxiv.org/abs/2603.16746) | 本文提出了一种数据驱动的非线性辨识方法，将带初始间隙的分段线性弹簧（由带偏置的最小-最大函数组合实现）作为神经网络激活函数，通过线性回归逼近机械系统的非线性恢复力。 |
| [^413] | [How Do Latent Reasoning Methods Perform Under Weak and Strong Supervision?](https://arxiv.org/abs/2602.22441) | 本文对潜在推理方法进行了全面分析，揭示了其普遍存在的捷径行为（即不依赖潜在推理也能获得高准确率），并检验了潜在推理支持潜在空间中类BFS式探索的假设。 |
| [^414] | [LEVDA: Latent Ensemble Variational Data Assimilation via Differentiable Dynamics](https://arxiv.org/abs/2602.19406) | LEVDA提出了一种在预训练可微神经动力学代理模型的低维潜空间中进行四维集合变分优化的数据同化方法，无需伴随代码即可联合同化状态与未知参数。 |
| [^415] | [Accelerating Large-Scale Dataset Distillation via Exploration-Exploitation Optimization](https://arxiv.org/abs/2602.15277) | 提出探索-利用蒸馏方法E²D，通过谱初始化与两阶段定向优化消除冗余初始化和低信号区域的均匀优化，从而加速大规模数据集蒸馏并缓解效率-精度权衡。 |
| [^416] | [f-GRPO and Beyond: Divergence-Based Reinforcement Learning Algorithms for General LLM Alignment](https://arxiv.org/abs/2602.05946) | 该论文将基于散度的对齐损失设计框架从偏好监督扩展到通用大语言模型对齐（包括可验证奖励的强化学习），提出了 f-GRPO 和 f-HAL 两类算法，证明其能估计奖励对齐与未对齐分布之间的 f-散度并保证对齐后的期望奖励提升。 |
| [^417] | [Semantics-Aware Generative Latent Data Augmentation for Zero-shot Speech Emotion Recognition](https://arxiv.org/abs/2602.02841) | 提出了一种语义感知的生成式潜空间数据增强框架GeLDA，利用条件扩散模型在语音基础模型的低维潜空间中合成高质量样本，并借助捕捉情感类别与语言间语义关系的特征向量，解决低资源语言下的数据稀缺问题，实现零样本语音情感识别。 |
| [^418] | [SSNAPS: Audio-Visual Separation of Speech and Background Noise with Diffusion Inverse Sampling](https://arxiv.org/abs/2602.01394) | 该论文提出SSNAPS方法，通过对干净语音和环境噪声分别建模扩散先验并进行生成式逆采样，实现了完全无监督的视听单麦克风语音分离与增强，在多数条件下词错误率超越有监督基线，并可扩展至画面外说话人分离和声学场景检测。 |
| [^419] | [Revising the NIST Taxonomy of Defenses Against Prompt Injection and Jailbreaking: A Systematic Review](https://arxiv.org/abs/2601.22240) | 该论文对86项提示注入缓解策略研究进行了系统性文献综述，并在NIST对抗性机器学习报告的分类法基础上进行扩展与修订，纳入了此前未被记录的防御研究。 |
| [^420] | [Not All Code Is Equal: A Data-Centric Study of Code Complexity and LLM Reasoning](https://arxiv.org/abs/2601.21894) | 该论文提出并非所有代码对大语言模型推理能力的提升效果相同，并通过对代码结构复杂度（如圈复杂度）进行数据中心的受控研究，揭示了代码的控制流与组合结构等复杂度特性才是提升模型多步推理能力的关键因素。 |
| [^421] | [A new strategy for model-free valid prediction of future insurance claims in supervised learning](https://arxiv.org/abs/2601.21153) | 本文提出一种无需模型的新策略，通过分离响应变量的随机性并对随机误差应用无监督预测方法，将无监督学习中的预测方法转换为监督学习方法，从而构建有限样本有效的未来保险赔付预测区间。 |
| [^422] | [High-dimensional learning dynamics of multi-pass Stochastic Gradient Descent in multi-index models](https://arxiv.org/abs/2601.21093) | 本文在样本量与维度成比例的高维区间内，首次对非凸多指标模型上的多遍随机梯度下降动力学建立了渐近精确的刻画，证明其收敛于一种新颖的动力学平均场连续时间极限，且适用于任意次线性批量大小及相应的临界学习率缩放。 |
| [^423] | [Distributional value gradients for stochastic environments](https://arxiv.org/abs/2601.20071) | 本文提出“分布式Sobolev训练”方法，将分布式强化学习扩展至同时建模价值函数及其梯度的分布，并结合基于cVAE的单步世界模型与MSMMD度量，使价值梯度学习能够有效应对随机和噪声环境。 |
| [^424] | [Plug-and-Play Benchmarking of Reinforcement Learning Algorithms for Large-Scale Flow Control](https://arxiv.org/abs/2601.15015) | FluidGym是首个独立、完全可微、无需外部CFD求解器的大尺度主动流动控制强化学习基准测试套件，基于GPU加速的PyTorch构建，并提供标准化评估协议。 |
| [^425] | [Decentralized Autoregressive Generation](https://arxiv.org/abs/2601.03184) | 本文首次建立了去中心化与中心化自回归生成训练目标的理论等价性，通过将离散流匹配扩展到离散时间并证明全局速度可分解为独立专家速度，同时实验验证了去中心化训练在多模态任务中可与中心化架构性能相当。 |
| [^426] | [ML Compass: Navigating Capability, Cost, and Compliance Trade-offs in AI Model Deployment](https://arxiv.org/abs/2512.23487) | 提出ML Compass约束优化框架，量化了基准能力排名与实际部署价值之间的“能力-部署鸿沟”（医疗场景中基准最优模型每万次查询少产生1,459条符合医生评估标准的回复），并在成本、预算与合规约束下将模型能力映射到特定情境的部署价值。 |
| [^427] | [Symplectic Representation of Legendre Dynamics](https://arxiv.org/abs/2512.19409) | 本文提出“勒让德动力学”新框架，首次通过勒让德对偶将辛守恒律施加于学习系统的内部表示本身（而非仅施加于动力学或训练损失），并将其形式化为轨迹始终保持在勒让德图上的随机过程。 |
| [^428] | [DT-PBO: an Interpretable Tree-based Surrogate Model for Preferential Bayesian Optimization](https://arxiv.org/abs/2512.14263) | 本文提出DT-PBO，一种通过新颖分裂启发式方法从成对比较数据构建可解释浅层决策树并利用拉普拉斯近似估计偏好不确定性的代理模型，在保持可解释性的同时实现了与高斯过程方法相当的收敛性能。 |
| [^429] | [A Nonparametric Statistics Approach to Feature Selection in Deep Neural Networks with Theoretical Guarantees](https://arxiv.org/abs/2512.13565) | 本文提出一种基于非参数统计的特征选择方法，将深度神经网络重构为多指标模型并通过二阶Stein公式进行一步谱分解，从而在理论保证下实现特征选择一致性，并将神经网络所需的样本复杂度降至对数级别。 |
| [^430] | [WebOperator: Action-Aware Tree Search for Autonomous Agents in Web Environment](https://arxiv.org/abs/2512.12692) | 该论文提出WebOperator，一个面向Web环境的动作感知树搜索框架，通过经验证的回溯与策略性探索机制，解决了网页部分可观察性和动作不可逆性这两大挑战，使基于LLM的智能体能够系统性地纠正错误并探索替代路径。 |
| [^431] | [Data-driven Learning of Interaction Laws in Multispecies Particle Systems with Gaussian Processes: Convergence Theory and Applications](https://arxiv.org/abs/2511.02053) | 该论文提出了一个从轨迹数据中学习多物种相互作用粒子系统相互作用核的高斯过程非参数贝叶斯框架，并在算子理论框架下建立了可辨识性、定量的频率派误差界以及后验均值的收敛保证。 |
| [^432] | [PORTool: Importance-Aware Policy Optimization with Rewarded Tree for Multi-Tool-Integrated Reasoning](https://arxiv.org/abs/2510.26020) | PORTool通过构建轨迹在分叉前共享前缀的带奖励采样树，并利用以正确性为主导的信号在步骤级别估计重要性，从而在结果级监督下解决信用分配模糊问题，强化大语言模型智能体的多工具集成推理能力。 |
| [^433] | [Task-agnostic Agent Based Adversarial Policy Learning against Deep Reinforcement Learning in General Environments](https://arxiv.org/abs/2510.10937) | 该论文提出了一种部署级对抗交互框架，使任务无关的外部智能体无需加入受害者任务或访问其目标，仅通过环境耦合与协作式多智能体强化学习即可学习攻击策略以对抗深度强化学习系统。 |
| [^434] | [Trustworthy Retrosynthesis: Eliminating Hallucinations with a Diverse Ensemble of Reaction Scorers](https://arxiv.org/abs/2510.10645) | RetroTrim通过融合基于机器学习模型和化学数据库的多样化反应评分策略，成功过滤逆合成中的幻觉反应，是唯一能过滤幻觉的方法，同时产生最多数量的高质量合成路径。 |
| [^435] | [Reinforce-Ada: An Adaptive Sampling Framework under Non-linear RL Objectives](https://arxiv.org/abs/2510.04996) | 该论文发现大语言模型强化学习中的信号坍塌源于均匀采样不足的统计问题而非模型固有限制，并提出自适应采样框架Reinforce-Ada，基于一族非线性RL目标按提示通过率动态分配采样预算，从而恢复有效梯度信号并持续提升数学推理性能。 |
| [^436] | [Metropolis-Scale Road Network Datasets for Fine-Grained Urban Traffic Modeling](https://arxiv.org/abs/2510.02278) | 本文发布了两个大城市的高精度路网数据集，规模高达10万条路段，包含真实道路连通性、5分钟分辨率的交通速度与流量时间序列以及丰富的静态道路属性，填补了大规模公开城市交通数据集的空白。 |
| [^437] | [BiFlowGNN: Amortized Inverse Reasoning for Dissipative Fluid Dynamics](https://arxiv.org/abs/2509.22207) | BiFlowGNN 提出了一种共享参数的双向图神经网络模拟器，通过摊销式逆向推理，为耗散流体动力学的目标状态高效生成物理上合理的前驱状态，从而避免了病态的时间反演与高成本的逐状态优化。 |
| [^438] | [A Dataset-Centric Survey of Video Understanding: Benchmark Characteristics, Architectural Evolution, and Future Directions](https://arxiv.org/abs/2509.09151) | 该论文提出了一种以数据集为中心的视频理解综述视角，系统分析了基准数据集的结构特性（如运动复杂性、时间跨度、组合结构等）与学习需求、表征偏差及模型架构演化之间的关联。 |
| [^439] | [Safety-Gated Sim-to-Real: Pre-Deployment Verification of Policies](https://arxiv.org/abs/2507.06111) | 该论文提出了安全门控仿真到现实框架，通过校准的统计检验在仿真中检测并纠正策略的随机化范围错误，无需在硬件上执行策略即可验证其是否已准备好部署到真实机器人上。 |
| [^440] | [Projected Compression: Trainable Projection for Efficient Transformer Compression](https://arxiv.org/abs/2506.22255) | 提出了一种名为投影压缩（PC）的模型压缩技术，它将压缩权重参数化为冻结预训练权重矩阵的可训练投影加上可训练直接项，在保持相同可达压缩权重空间的同时诱导出更优的优化几何结构，从而在不同模型规模和压缩比下均超越了现有基线方法。 |
| [^441] | [Is your batch size the problem? Revisiting the Adam-SGD gap in language modeling](https://arxiv.org/abs/2506.12543) | 该研究通过训练1000多个Transformer语言模型发现，Adam与SGD的性能差距主要取决于批大小——在小批大小下精心调优的SGD能大幅缩小与Adam的差距，且带动量的SignSGD随批大小变化的行为与Adam相似。 |
| [^442] | [Representations for Calibrating Uncertainty](https://arxiv.org/abs/2502.20167) | 该论文证明SDM不确定性估计器的良好校准特性可扩展至循环架构的稠密型和混合专家Transformer语言模型以及对比训练的嵌入模型，从而为这些模型的部署、监控和审计提供鲁棒且可解释的不确定性估计。 |
| [^443] | [A Study in Dataset Distillation for Image Super-Resolution](https://arxiv.org/abs/2502.03656) | 本文首次系统性地研究了面向图像超分辨率的数据集蒸馏，证明仅占原始数据8.88%大小的蒸馏数据集即可训练出重建保真度几乎与完整数据集训练相同的超分辨率模型。 |
| [^444] | [A group-theoretic framework for machine learning in hyperbolic spaces](https://arxiv.org/abs/2501.06934) | 该论文提出了一种基于群论与共形几何的双曲空间机器学习框架，引入了双曲球上重心的概念及新型概率分布族，并给出计算重心与最大似然估计的高效优化算法，以夯实双曲机器学习的数学基础。 |
| [^445] | [Distill the Best, Ignore the Rest: Improving Dataset Distillation with Loss-Value-Based Pruning](https://arxiv.org/abs/2411.12115) | 该论文提出“先剪枝后蒸馏”框架，通过基于损失值的采样在蒸馏前剪除80%的数据，构建代表性核心集，使蒸馏准确率提升高达5.2个百分点，并增强了对未见架构的泛化能力。 |
| [^446] | [Just Leaf It: Accelerating Diffusion Classifiers with Hierarchical Class Pruning](https://arxiv.org/abs/2411.12073) | 提出层次化扩散分类器（HDC），通过剪除无关高层类别、仅在相关子树内细化预测，将扩散分类器推理速度提升高达60%，同时保持甚至提升分类准确率。 |
| [^447] | [When 512x512 Is Not Enough: Local Degradation-Aware Multi-Diffusion for Extreme Image Super-Resolution](https://arxiv.org/abs/2411.12072) | 该方法通过MultiDiffusion与局部退化感知提示提取，无需任何额外训练即可突破T2I扩散模型512x512的分辨率限制，生成2K、4K甚至8K的超高清图像，实现极端图像超分辨率。 |
| [^448] | [A Low-Resolution Image is Worth 1x1 Words: Enabling Fine Image Super-Resolution with Transformers and TaylorShift](https://arxiv.org/abs/2411.10231) | 提出即插即用框架TaylorIR，通过1x1图像块嵌入和基于泰勒级数的近线性复杂度注意力机制TaylorShift，在多个超分辨率基准上达到最先进性能，同时将内存消耗降低多达60%。 |
| [^449] | [PupilSense: A Novel Application for Webcam-Based Pupil Diameter Estimation](https://arxiv.org/abs/2407.11204) | 本文开发了PupilSense应用，仅利用普通网络摄像头即可实现瞳孔直径估计，摆脱了对昂贵专业设备的依赖，并发布了相应的开源数据集，极大提升了瞳孔测量在日常生活场景中的可及性。 |
| [^450] | [Generalized Decision Rules for Short- and Long-Term Storage Management in Power Systems](https://arxiv.org/abs/2405.14973) | 本文提出两阶段广义决策规则（TS-GDR）及其深度学习版本（TS-DDR），突破了SDDP对凸性和阶段独立不确定性的限制，使储能管理能够处理非凸的交流调度问题。 |
| [^451] | [Federated Learning for Blind Image Super-Resolution](https://arxiv.org/abs/2404.17670) | 本文提出将图像超分辨率与联邦学习相融合，在保护用户隐私的前提下直接从用户设备学习真实世界的图像退化并实现多设备分布式优化，同时设计了联邦超分辨率新基准用于评估相关方法。 |
| [^452] | [DeepLINK-T: deep learning inference for time series data using knockoffs and LSTM with applications to metagenomic data](https://arxiv.org/abs/2404.04317) | DeepLINK-T将LSTM深度学习模型与敲伪变量选择方法相结合，为存在序列相关和非线性关系的高维纵向数据提供了具有FDR控制保证的变量选择推断框架，并应用于宏基因组数据。 |
| [^453] | [A Study in Dataset Pruning for Image Super-Resolution](https://arxiv.org/abs/2403.17083) | 本研究针对图像超分辨率中数据集训练资源需求大的问题，提出了一种数据集修剪的解决方案，通过基于损失值的选择，将训练集缩减至原始数据集的50%，取得了令人满意的结果。 |
| [^454] | [Near-optimal Closed-loop Method via Lyapunov Damping for Convex Optimization](https://arxiv.org/abs/2311.10053) | 提出了一种通过Lyapunov函数将阻尼与收敛速度耦合的闭环阻尼自治系统，其收敛速率可任意接近凸优化的最优速率，经离散化后得到相应算法并经数值实验验证。 |
| [^455] | [DWA: Differential Wavelet Amplifier for Image Super-Resolution](https://arxiv.org/abs/2307.04593) | 差分小波放大器（DWA）为基于小波的图像超分辨率引入了新的模块，通过利用两个卷积滤波器的差异改进了特征提取，强调了局部对比度并抑制了常见噪声，从而在经典超分辨率任务中取得了明显的改进。 |
| [^456] | [Suboptimal Performance of the Bayes Optimal Algorithm in Frequentist Best Arm Identification](https://arxiv.org/abs/2202.05193) | 本文证明了在固定预算最佳臂识别问题中，最小化贝叶斯简单遗憾的贝叶斯最优算法在某些参数设置下无法实现简单遗憾的指数级下降，这与贝叶斯和频率派方法渐近等价的传统观点形成对比。 |
| [^457] | [Demystification of Few-shot and One-shot Learning](https://arxiv.org/abs/2104.12174) | 该论文为少样本学习和单样本学习建立了基于高维空间内在特性的数学理论基础，并揭示了此类学习方案可能成功的条件。 |
| [^458] | [One Objective to Rule Them All: A Maximization Objective Fusing Estimation and Planning for Exploration.](http://arxiv.org/abs/2305.18258) | 提出一种在线强化学习方法Maximize to Explore (MEX)，只需优化一个无约束的目标函数，自动平衡探索和利用，实现次线性遗憾。 |

# 详细

[^1]: 测量AI智能体如何说服与谈判：基于结果锚定的战略对话过程评估

    Measuring How AI Agents Persuade and Negotiate: Outcome-Grounded Process Evaluation of Strategic Dialogue

    [https://arxiv.org/abs/2612.13673](https://arxiv.org/abs/2612.13673)

    本文提出一种“结果锚定”的过程评估方法，用基于理论的评分标准让LLM评判者对AI智能体的说服与谈判对话进行回复级和轨迹级打分，并验证这些评分能在交互各阶段预测最终决策——在谈判任务中最后阶段将预测误差降低39.3%。

    

    AI系统越来越多地在人们的决策中扮演社会行为者的角色：它们进行说服、参与谈判，并代表个人采取行动。衡量这样一个系统对决策的影响，是研究它究竟是在支持个人能动性还是在利用个人的前提。大语言模型（LLM）评判者可以对这类行为进行评分，但作为其标准验证方式的“与人类评分者的一致性”只能说明评判者像评分者那样打分，并不能说明它所评分的内容与实际结果相对应。我们探究仅凭记录下来的结果能对这类评判者确立什么，并采用一个简单的测试：给定一个基于理论的评分标准，LLM评判者在回复层面和轨迹层面的评分能否在交互的各个阶段预测最终决策？在谈判任务中，在强推理评判者条件下，我们的评分标准在交互的最后四分之一阶段将留存集上的预测误差降低了39.3%。而一个通用的自然语言生成质量评分标准（摘要在此处截断）……

    arXiv:2612.13673v1 Announce Type: cross  Abstract: AI systems increasingly act as social actors in people's decisions: they persuade, negotiate, and take actions on a person's behalf. Measuring how such a system bears on a decision is a precondition for studying whether it supports a person's agency or exploits them. Large language model (LLM) judges can score the behavior, but agreement with human raters, their standard validation, shows that the judge scores as a rater would, not that what it scores corresponds to the actual outcome. We ask what recorded outcomes alone can establish about such a judge, using one simple test: given a theory-grounded rubric, do an LLM judge's reply-level and trajectory-level scores predict the final decision, at each stage of the interaction? In negotiation, under a strong reasoning judge, our rubric's scores cut held-out prediction error by 39.3% in the final quartile of the interaction. A generic natural-language-generation quality rubric, scored by 
    
[^2]: 即使模型行为薄弱时，正确的因果答案是否仍可被解码？

    Are Correct Causal Answers Decodable Even When Model Behavior Is Weak?

    [https://arxiv.org/abs/2612.13667](https://arxiv.org/abs/2612.13667)

    研究发现，即使语言模型在因果推理任务上的行为表现很差（如 Llama 对所有测试项都预测 No），其隐藏状态中仍编码了正确的答案信息，线性探针可以从隐藏状态中解码出远高于模型行为表现（91.2% 对 50%）的准确率。

    

    语言模型中是否包含对一个因果问题的正确答案的内部表示，即使它并没有给出该答案？已有研究表明，模型的隐藏状态中编码了模型不一定输出的信息。我们在 Corr2Cause 基准上对两个指令微调模型测试了这一差距，方法是比较线性探针能从隐藏状态中恢复的信息与模型自身的行为回答。我们从每个模型的最后一层中，在前提之后、假设之后以及提示词的最后一个词元处各提取一个隐藏状态。线性探针在 4,000 个平衡的训练样本上进行训练以预测标签。在测试集上，假设末尾隐藏状态的平衡准确率对 Llama-3.1-8B-Instruct 达到 91.2%，对 Qwen2.5-7B-Instruct 达到 88.3%。这两个结果都超过了模型自身行为回答的表现。Llama 本身对每个测试项都预测 No（平衡准确率仅 50.0%），从而展示了行为与内部表示之间的分离。

    arXiv:2612.13667v1 Announce Type: cross  Abstract: Does a language model contain a representation of the correct answer to a causal question even when it does not give that answer? Studies have shown that the hidden states of a model encode information that the model does not necessarily output. We test this gap on the Corr2Cause benchmark for two instruction-tuned models, by comparing what linear probes can recover from the hidden states against the models' own answers. From each model's final layer, we extract one hidden state after the premise, the hypothesis, and at the last token of the prompt. A linear probe is trained on 4,000 balanced training examples to predict the label. On the test set, hypothesis-end balanced accuracy is 91.2% for Llama-3.1-8B-Instruct and 88.3% for Qwen2.5-7B-Instruct. Both results exceed the performance of the models' behavioral answers. Llama itself predicts No for every test item (50.0% balanced accuracy), providing a dissociation between the behavior 
    
[^3]: 为什么深度学习能够泛化？连贯拟合

    Why Does Deep Learning Generalize? Coherent Fitting

    [https://arxiv.org/abs/2612.13660](https://arxiv.org/abs/2612.13660)

    该论文提出“连贯拟合”机制，解释了深度学习为何能记住随机标签却在结构化数据上泛化——由固有Kronecker分层结构调控的抵消张力迫使模型在记忆之前先学习共享特征，而随机标签因缺乏共享特征而直接进入记忆。

    

    为什么深度学习模型能够百分之百记忆随机标签，却在结构化数据上实现泛化？它们是如何避免过拟合的？我们发现了一种棘轮机制：抵消张力迫使模型在记忆发生之前，先从简单的共享特征推进到更精细的特征——而随机标签不提供共享特征，因此直接跳入记忆。我们将这一过程称为连贯拟合。为了确立这一机制，我们首先从一个固有的Kronecker结构出发，该结构将神经网络分层为嵌套的阶段，抵消张力沿着这些阶段对有效容量进行调控，且不受网络宽度影响。为了将这些阶段与实践中广泛成立的温和数据假设联系起来，我们在模型与数据之间引入了两个桥梁：交叉Hessian与离散和乐。二者共同表明，SGD如何在训练早期挤压抵消张力，而交叉熵损失又如何逐阶段将其释放。值得注意的是，这直接解决了重新思考泛化的难题。

    arXiv:2612.13660v1 Announce Type: new  Abstract: Why do deep learning models memorize 100% random labels yet generalize on structured data? How do they avoid overfitting? We find a ratchet mechanism in which Cancellation Tension forces models to progress from simple, shared features to finer ones ahead of memorization--whereas random labels offer no shared features and jump straight to memorization. We call this process coherent fitting. To establish it, we begin with an inherent Kronecker structure that stratifies neural networks into nested stages, along which Cancellation Tension gates effective capacity regardless of width. To connect these stages to mild data assumptions that hold broadly in practice, we introduce two bridges between model and data: the Cross-Hessian and discrete holonomy. Together, they show how SGD pinches Cancellation Tension early in training and cross-entropy loss releases it stage by stage. Remarkably, this resolves the rethinking-generalization puzzle direc
    
[^4]: 多任务、每个区域、一次完成：对撞机上区域条件化的基于仿真推断及信号探测与区域评估

    Multitask, Every Region, All at Once: Region-Conditioned Simulation-Based Inference with Signal Detection and Region Evaluation at Colliders

    [https://arxiv.org/abs/2612.13657](https://arxiv.org/abs/2612.13657)

    该论文提出了一个区域条件化的统一机器学习框架，用一个共享模型同时完成对撞机数据分析中的信号探测、参数推断和信号区评估排序，且无需针对每个候选区域重新训练。

    

    对撞机模拟同时编码了事件属于信号还是背景、支配信号事件的物理参数，以及用于定义信号区的运动学信息。基于机器学习的标准流程将这些视为相互独立的问题：训练一个分类器用于信号探测，在固定区域内执行基于仿真的推断以进行参数估计，并单独优化区域本身——尽管这三者都来自相同的模拟和统计。我们提出了一个区域感知的框架，将共享的主干网络以信号区定义为条件，使得信号探测、参数推断和区域排序均来自同一个模型。该方法在候选区域和候选参数上都实现了摊销，因此单个训练好的模型无需重新训练即可服务于任何分布内的候选区域。其主干网络还提供了一个起点，可通过微调来适配所选的区域。

    arXiv:2612.13657v1 Announce Type: cross  Abstract: Collider simulations jointly encode whether an event is signal or background, the physics parameters governing signal events, and the kinematics used to define the signal regions. Standard pipelines with machine learning treat these as separate problems: training a classifier for signal detection, performing simulation-based inference for parameter estimation within a fixed region, and separately optimizing the region itself, despite all three coming from the same simulation and statistics. We introduce a region-aware framework that conditions a shared backbone on the signal region definition, so that signal detection, parameter inference, and region ranking come from a single model. This is amortized over both candidate regions and candidate parameters, so a single trained model serves any in-distribution candidate region without retraining. Its backbone also provides a starting point that can be adapted to a chosen region by fine-tun
    
[^5]: 当早期离线评估拒绝更优的转化模型时

    When Early Offline Evaluation Rejects Better Conversion Models

    [https://arxiv.org/abs/2612.13650](https://arxiv.org/abs/2612.13650)

    论文揭示了早期离线评估因转化标签尚未成熟而会系统性拒绝实际更优的转化率模型，并提出一种仅在删失逆概率加权与标签填补两种修正方法在偏差余量外达成一致时才判定胜者的保守决策规则，将误选率从直接比较的25.0%降至2.5%。

    

    转化率模型通常在近期发生的点击上进行离线比较，而这些点击的转化仍在陆续到达。此类比较会偏向在未决转化上平均logits更低的模型。在带有30天标签的Criteo数据上，使用延迟反馈损失训练的网络在全部8个开发和留出窗口中都取得了更低的成熟对数损失，然而在每个窗口结束一天后进行的比较却每次都拒绝了它。删失逆概率加权和标签填补可以消除大部分这种偏差，但两者在真实数据中存在的条件下都会失效，且随着流量增长，其残余误差的影响愈发重要。仅使用每次决策时可获得的信息，一种只有在两种修正方法在偏差余量之外达成一致时才宣布胜者的规则，在带7天标签的Criteo比较中仅以2.5%的比例选错，且仅发生在几乎持平的模型之间，而直接比较的错误率为25.0%。在带30天标签的21周电商回放中，它从未选错……（原文摘要在此截断）

    arXiv:2612.13650v1 Announce Type: new  Abstract: Conversion-rate models are often compared offline on recent clicks whose conversions are still arriving. Such comparisons favor the model with lower average logits on the pending conversions. On Criteo data with 30-day labels, a network trained with a delayed-feedback loss had the lower mature log loss in all 8 development and holdout windows, yet a comparison one day after each window rejected it every time. Inverse probability of censoring weighting and label imputation remove most of this bias, but each fails under conditions found in real data, and their residual error matters more as traffic grows. Using only information available at each decision, a rule that declares a winner only when both corrections agree beyond a bias margin chose wrongly in 2.5% of Criteo comparisons with 7-day labels, and only between nearly tied models, against 25.0% for direct comparison. In a 21-week e-commerce replay with 30-day labels, it never chose wr
    
[^6]: 推理时控制机器人行为：视觉语言动作模型中基于权重的SAE转向方法

    Controlling Robot Behavior at Inference Time: Weights-based SAE Steering in Vision Language Action Models

    [https://arxiv.org/abs/2612.13645](https://arxiv.org/abs/2612.13645)

    该论文提出一种基于稀疏自编码器（SAE）的权重空间转向方法，可在推理时直接操纵视觉语言动作模型的权重向量来精确控制机器人行为，无需额外训练数据即可提升长时程任务的成功率并缩短执行时间。

    

    视觉语言动作模型将多模态输入映射为机器人动作，然而尽管其失败的后果会直接作用于物理世界，其可解释性却仍然严重不足（与LLM和VLM领域形成鲜明对比）。此外，机器人数据的稀缺也限制了传统可解释性方法的应用。我们通过推理时转向来解决这两个挑战。我们应用了一种基于稀疏自编码器（SAE）的转向方法，该方法直接作用于权重向量而非激活值，解耦多义特征，从而在无需额外训练数据的情况下精确放大目标概念。我们使用OpenVLA-Libero10在长时程任务上，首先对基于提示词的转向方法和已有的权重空间转向基线进行了基准测试。我们提出的基于SAE的转向方法在LIBERO-10上针对“快速”这一概念，将执行时间缩短了0.5-1.42秒，并在特定转向强度下提高了任务成功率。我们的工作确立了基于SAE的权重空间转向方法的有效性。

    arXiv:2612.13645v1 Announce Type: new  Abstract: Vision Language Action (VLA) models map multimodal inputs to robot actions, yet their interpretability remains critically underexplored (unlike in LLMs and VLMs) despite the direct physical consequences of failures. Furthermore, the scarcity of robotics data constrains conventional interpretability methods. We address both challenges via inference-time steering. We apply a Sparse Autoencoder (SAE) based steering method that operates directly on weight vectors rather than activations, disentangling polysemantic features to precisely amplify target concepts without additional training data. Using OpenVLA-Libero10 on long-horizon tasks, we first benchmark prompt based and prior weight space steering baselines. Our proposed SAE based steering reduces execution time by 0.5-1.42 seconds and improves task success at certain steering strengths on LIBERO-10 for the concept "fast". Our work establishes the effectiveness of SAE-based weight-space s
    
[^7]: $G$-等变 Gromov-Wasserstein 距离

    The $G$--Equivariant Gromov--Wasserstein distance

    [https://arxiv.org/abs/2612.13644](https://arxiv.org/abs/2612.13644)

    本文通过将对角群作用下不变的耦合约束引入 Gromov-Wasserstein 问题，提出了具有群作用的度量测度空间上的 $G$-等变 Gromov-Wasserstein 距离，建立了其可达性与模 $G$-同构的度量性，给出了对称性敏感的下界和有限优化形式，并通过平面曲线实验加以验证。

    

    对于 $p\in[1,\infty]$，我们在具有固定拓扑群 $G$ 的连续 $G$-作用以及 $G$-不变概率测度的度量测度空间上，通过将 Gromov-Wasserstein 问题限制在对角 $G$-作用下保持不变的耦合上，引入了 $G$-等变 Gromov-Wasserstein 距离。我们证明了该距离最优解的存在性及其在 $G$-同构意义下的度量性，研究了其几何与拓扑性质以及作用群变化下的行为，发展了对称性敏感的下界，并给出了有限维优化形式。在具有不同 $C_2$-作用的平面曲线上的实验说明了这些下界与有限优化形式的有效性。

    arXiv:2612.13644v1 Announce Type: cross  Abstract: For $p\in[1,\infty]$, we introduce the $G$--Equivariant Gromov--Wasserstein distance on metric measure spaces with a continuous $G$--action of a fixed topological group $G$ and a $G$--invariant probability measure, by restricting the Gromov--Wasserstein problem to couplings invariant under the diagonal $G$--action. We establish attainment and metricity up to $G$--isomorphism, study its geometric and topological properties and its behavior under changes of the acting group, develop lower bounds sensitive to symmetry, and give finite optimization formulations. Experiments on planar curves with different $C_2$--actions illustrate the lower bounds and finite optimization formulations.
    
[^8]: 流匹配的噪声调度调优

    Noise Schedule Tuning for Flow Matching

    [https://arxiv.org/abs/2612.13634](https://arxiv.org/abs/2612.13634)

    该论文研究了流匹配中一种新兴的“训练与调优”方法，即先在不指定特定噪声调度的情况下训练模型，再利用调优数据为训练好的模型选择合适的噪声调度，从而提升生成性能。

    

    流匹配是人工智能中生成建模的一个主要框架，其目标是从与训练数据相同的分布中生成新的数据样本。从高层次来看，流匹配通过常微分方程（ODE）将高斯分布变换为数据分布来生成数据。一个关键的设计选择是噪声调度，它规定了这一变换的路径，并对性能有显著影响。尽管近来关于噪声调度如何影响ODE数值求解器所产生误差的研究日益增多，但人们对其与训练之间相互作用的理解却少得多。在本文中，我们研究了一种新兴的流匹配训练方法，我们称之为“训练与调优”。在这种方法下，人们首先在不指定特定噪声调度的情况下训练模型，然后使用单独的调优数据来选择使训练后模型表现良好的调度。

    arXiv:2612.13634v1 Announce Type: cross  Abstract: Flow matching is a major framework for generative modeling in AI, where the goal is to generate new data samples from the same distribution as training data. At a high level, flow matching generates data by transforming a Gaussian distribution into the data distribution through an ordinary differential equation (ODE). A key design choice is the noise schedule, which specifies the path of this transformation, and has a significant effect on performance. While there has been a growing body of work recently on how the noise schedule affects the error incurred by the numerical solver of the ODE, much less is understood about its interaction with training.   In this paper, we study an emerging training approach for flow matching that we call train and tune. Under this approach, one first trains a model without committing to a particular noise schedule, and then uses separate tuning data to select a schedule on which the trained model perfor
    
[^9]: 从不可信用户中进行安全的部署时学习

    Safe Deployment-Time Learning from Untrusted Users

    [https://arxiv.org/abs/2612.13633](https://arxiv.org/abs/2612.13633)

    SafeDTL 让智能体依据自身的视觉证据来把关用户标签与 LLM 的同义词判定，从而抵御针对部署时学习（DTL）流水线的两类标签投毒攻击。

    

    部署后继续学习的智能体必须从用户那里获取新类别的标签。一种实用的流水线（我们称之为 DTL）会将每个标签与视觉-语言模型（VLM）以及智能体自身的分类器进行核对，并询问大型语言模型（LLM）某个新词是否为已知词的同义词。然而这些检查机制开启了两种攻击渠道：先为新类别命名并操纵 LLM 的攻击者，可以在不产生错误标签的情况下使新类别被并入某个现有类别，从而错误命名该类别高达 89.1% 的测试图像；而只展示 VLM 在错误名称下所接受图像的攻击者，则几乎能让所有错误标签都被学习。我们提出了 SafeDTL，由智能体自身的视觉证据来做出决定：在学习器“同意”之前，标签不能并入已知类别；LLM 给出的同义词判定仅作为一个提议，保持悬置，直到两个名称下的图像看起来相似为止；被反复驳斥的说法将被移除。即使完整提供多条攻击字符串中最有效的一条，真实的 LLM（GPT-5.6 Terra）也表现得与我们构造的最坏（对抗性）模型一样容易被操纵。

    arXiv:2612.13633v1 Announce Type: cross  Abstract: An agent learning after deployment must get labels for novel classes from users. A practical pipeline, which we call DTL, checks each label against a vision-language model (VLM) and the agent's classifier, and asks a large language model (LLM) whether a new word is a synonym of a known one. These checks open two attack channels. An adversary who names a new class first and steers the LLM gets it absorbed by an existing one without a wrong label, misnaming up to 89.1% of its test images. One that shows only images the VLM accepts under a wrong name gets almost all false labels learned. We propose SafeDTL, where the agent's visual evidence decides: the learner consents before a label joins a known class, an LLM synonym verdict stays a proposal until images under both names look alike, and repeatedly refuted claims are removed. Given the best of several attacker strings in full, a real LLM (GPT-5.6 Terra) proves as steerable as our worst 
    
[^10]: 面向临床分诊的马尔可夫毯工程化：交互式调度工件的三角主动推理分析

    Engineering Markov Blankets for Clinical Triage: Triadic Active Inference Analysis of Interactive Scheduling Artifacts

    [https://arxiv.org/abs/2612.13629](https://arxiv.org/abs/2612.13629)

    该论文提出一个基于主动推理的非对称三角交互模型（设计者—工件—用户），通过交锁马尔可夫毯以及同步指数、变分自由能和期望自由能等指标，对急诊分诊中的交互式调度界面工件进行形式化的审计与评估。

    

    在急诊科分诊等安全关键领域中的交互式决策支持系统，通常是通过总体吞吐量指标来评估的。本文构建了一个通用的计算交互模型，将交互式调度工件作为非对称的三角主动推理系统来进行审计。我们在DAU框架下，通过相互交锁的马尔可夫毯，将设计者（策略架构师）、工件（分诊调度界面）和用户（四种并行的临床医生原型）耦合在一起。基于主动推理，我们的框架将界面校准形式化为感觉似然精度，并通过双向同步指数（SI）、变分自由能（VFE）以及分解为认知性成分与实用性成分的期望自由能（EFE）来量化系统间的相互可预测性。我们在包含N = 29个交互式急诊调度工件的匿名语料库上实例化并评估了该模型。

    arXiv:2612.13629v1 Announce Type: cross  Abstract: Interactive decision-support systems in safety-critical domains such as Emergency Department (ED) triage are usually evaluated through aggregate throughput metrics. In this paper, we formulate a general computational interaction model for auditing interactive scheduling artifacts as an asymmetric triadic Active Inference system. We couple a Designer (policy architect), an Artifact (triage scheduling interface), and Users (four parallel clinician archetypes) under the DAU framework across interlocked Markov blankets. Grounded in active inference, our framework formalizes interface calibration as sensory likelihood precision and quantifies mutual predictability via the bidirectional Synchronization Index (SI), Variational Free Energy (VFE), and Expected Free Energy (EFE) decomposed into epistemic and pragmatic components. We instantiate and evaluate the model on an anonymized corpus of $N = 29$ interactive ED scheduling artifacts, contra
    
[^11]: Blaze：面向人类与智能体的、基于纯循环的可移植机器学习编译

    Blaze: Portable ML Compilation From Plain Loops for Humans and Agents

    [https://arxiv.org/abs/2612.13627](https://arxiv.org/abs/2612.13627)

    Blaze 提出类型化循环语言、声明式调度语言与 MLIR 编译器，将纯标量循环自动编译为可运行在 NVIDIA、AMD、Apple、Arm、x86 等六大硬件后端上的可移植高性能机器学习内核。

    

    机器学习算子本质上是简单的数学循环，然而其高速执行依赖于硬件特定的内存层级、矩阵指令和线程同步。现有的内核语言将这些硬件细节直接混入算子源代码中：改变一个分块大小就需要对指针运算、共享内存重排和同步屏障进行协同修改，导致内存安全性和反向传播无法得到验证，并且被锁定在单一硬件供应商上。我们提出了 Blaze，它包含一个类型化循环语言、一门声明式调度语言以及一个面向六个原生后端的 MLIR 编译器：NVIDIA CUDA/PTX、AMD ROCm/HSACO、Apple Metal、Arm SME、x86-64/NEON CPU 以及 Apple 神经引擎（ANE）。Blaze 将基于类型化视图和 23 种格式量化注册表的纯标量循环降低为一个硬件中立的分块程序，在融合之前对循环进行自动微分（--autodiff）并调度执行流水线。

    arXiv:2612.13627v1 Announce Type: cross  Abstract: Machine learning operators are simple mathematical loops, yet fast execution depends on hardware-specific memory hierarchies, matrix instructions, and thread synchronization. Existing kernel languages mix these hardware details directly into operator source code: changing a tile size forces coordinated edits across pointer math, shared-memory swizzles, and barriers, leaving memory safety and backward passes unverified and locked to a single vendor.   We present Blaze, a typed loop language (.blz), declarative schedule language (Lum, .lum), and MLIR compiler targeting six native backends: NVIDIA CUDA/PTX, AMD ROCm/HSACO, Apple Metal, Arm SME, x86-64/NEON CPUs, and the Apple Neural Engine (ANE). Blaze lowers plain scalar loops over typed views and a 23-format quantization registry into one hardware-neutral tile program (blaze_tile.program), differentiating loops ahead of fusion (--autodiff) and scheduling execution pipelines (blaze_tile.
    
[^12]: SimNet++：从真实捕捉到物理可交互的世界

    SimNet++: From Real Captures to Physically Interactive Worlds

    [https://arxiv.org/abs/2612.13621](https://arxiv.org/abs/2612.13621)

    提出 SimNet++ 数据集，将全部 1006 个 ScanNet++ 真实场景重建为带实例、部件、关节、材质和物理属性标注的物理可交互数字孪生，利用多模态 LLM 智能体生成可编辑的基于部件的场景程序，并通过部件感知几何对齐实现与真实观测的精确对齐。

    

    arXiv:2612.13621v1 公告类型：交叉发布 摘要：真实场景通过小物件、可移动部件和杂乱的摆放方式记录了人们如何使用空间，而这些布局正是由人们的交互行为塑造而成的。重建这些场景不仅需要恢复细致的几何结构，还需要恢复反映真实观测中复杂布局的物理结构。我们提出了 SimNet++，这是一个由全部 1006 个 ScanNet++ 场景重建而成的数据集，将其转化为物理可交互的数字孪生，并附带实例、部件、铰接、材质和物理属性标注。基于场景的多视角图像捕捉，我们将其重建为可编辑的、基于部件的场景程序。这些场景程序由多模态 LLM 智能体协同编排构建，用于创建可复用的、基于部件的对象程序，明确指定对象、部件、关节和物理属性。为了实现与真实观测的精确对齐，我们引入了部件感知的几何对齐方法，用于拟合刚性对齐、关节状态和局部非刚性修正。

    arXiv:2612.13621v1 Announce Type: cross  Abstract: Real scenes capture how people use space through small objects, movable parts, and cluttered arrangements shaped by their interactions. Reconstructing these scenes requires recovering the detailed geometry as well as physical structure reflecting these complex arrangements in these real observations. We introduce SimNet++, a dataset reconstructed from all 1006 ScanNet++ scenes as physically interactive twins, with instance, part, articulation, material, and physical property annotations. From a multi-view image capture of a scene, we reconstruct it as an editable, part-based scene program. The scene programs are constructed by multimodal LLM agents orchestrated to create reusable part-based object programs specifying objects, parts, joints, and physical properties. To achieve accurate alignment to the real observations, we introduce a part-aware geometric alignment to fit rigid alignment, joint states, and local nonrigid corrections. T
    
[^13]: TS-ICL v2：一个用于预测、缺失值填补和分类的连续时间序列基础模型

    TS-ICL v2: A Continuous Time Series Foundation Model for Forecasting, Imputation and Classification

    [https://arxiv.org/abs/2612.13610](https://arxiv.org/abs/2612.13610)

    TS-ICL v2是一个3900万参数的时间序列基础模型，通过将预测与缺失值填补统一为时间戳对齐的回归任务并学习通用分类表征，在多个基准上实现了强大的零样本预测性能。

    

    时间序列基础模型近年来展现出强大的零样本预测能力，但其潜力不仅限于预测，还延伸到其他基础任务，包括填补缺失观测值以及为下游应用提取表征。本报告介绍了TS-ICL v2，即TS-ICL的第二代，这是一个基于时间索引的上下文学习编码器-回归器Transformer（3900万参数），它将预测和缺失值填补统一为时间戳对齐的回归任务，同时还能学习用于时间序列分类的通用表征。TS-ICL v2引入了简化的通道无关编码器、一个在每一层都能沿时间维度和跨变量维度进行注意力计算的回归器，以及在更丰富的合成先验（包含全新的因果协变量生成器）上大幅增加的训练预算。实证结果表明，TS-ICL v2在多个预测基准上展现出强大的零样本预测性能。

    arXiv:2612.13610v1 Announce Type: new  Abstract: Time series foundation models have recently demonstrated strong zero-shot forecasting capabilities, but their potential extends beyond forecasting to other fundamental tasks, including imputing missing observations and extracting representations for downstream applications. This report presents TS-ICL v2, the second generation of TS-ICL, a time-indexed In-Context Learning encoder--regressor Transformer (39M parameters) that unifies forecasting and imputation as timestamp-aligned regression, while also learning general-purpose representations for time series classification.TS-ICL v2 introduces a simplified channel-independent encoder, a regressor that attends both along time and across variates in every layer, and a substantially larger training budget on a richer synthetic prior featuring a new causal covariate generator. Empirically, (i) TS-ICL v2 delivers strong zero-shot forecasting performance across multiple forecasting benchmarks. 
    
[^14]: 面向社会感知机器人的微笑真实性识别时序几何信息协调框架

    A Temporal Geometric-Information Coordination Framework for Smile Authenticity Recognition: Toward Socially Aware Robotics

    [https://arxiv.org/abs/2612.13598](https://arxiv.org/abs/2612.13598)

    该论文提出T-GIC框架，通过在眉毛与面颊轨迹间引入带符号的对称短滞后相关性来增强面部几何特征，仅用12个协调特征便在PEDFE数据集上将微笑真实性识别的ROC-AUC从0.7905提升至0.8109，并揭示了不同表情条件下的跨区域时序依赖性。

    

    区分真实微笑与假笑是社会感知机器人中面部行为识别的一个具有挑战性的方面。我们提出了时序几何信息协调，这是一个紧凑的特征提取框架，它通过引入眉毛与面颊轨迹之间带符号的对称短滞后相关性来增强传统的面部几何特征。在PEDFE数据集上，在重复的嵌套受试者不相交交叉验证下，T-GIC将平均ROC-AUC从0.7905提升至0.8109，且仅增加了12个协调特征。滞后特定的消融实验、适配的面部动态基线、时序替代对照以及受试者级别的鲁棒性分析为T-GIC在PEDFE上的补充判别价值提供了证据。在KDEF-dyn、DISFA和DISFA+数据集上的补充特征级研究刻画了不同面部表情条件下的跨区域时序依赖性。这些发现突出了紧凑、可解释的时序（特征）的潜力……

    arXiv:2612.13598v1 Announce Type: cross  Abstract: Distinguishing genuine from posed smiles is a challenging aspect of facial behavior recognition in socially aware robotics. We propose Temporal Geometric Information Coordination (T-GIC), a compact feature extraction framework that augments conventional facial geometry with signed, symmetric short-lag correlations between eyebrow and cheek trajectories. On PEDFE, T-GIC improves mean ROC-AUC from 0.7905 to 0.8109 under repeated nested subject-disjoint cross-validation, adding only 12 coordination features. Lag-specific ablations, adapted facial-dynamics baselines, temporal surrogate controls, and subject-level robustness analyses provide evidence of its complementary discriminative value on PEDFE. Supplementary feature-level investigations on KDEF-dyn, DISFA, and DISFA+ characterize cross-region temporal dependencies across different facial-expression conditions. These findings highlight the potential of compact, interpretable temporal 
    
[^15]: TimeH2O：一个用于时间序列预测的基础模型

    TimeH2O: A Foundation Model for Time Series Forecasting

    [https://arxiv.org/abs/2612.13597](https://arxiv.org/abs/2612.13597)

    TimeH2O是一个基于时序因果模型先验生成的合成数据与真实数据混合训练的零样本概率预测基础模型，在fev-bench排行榜上排名第一并在GIFT-Eval上取得最优成绩。

    

    我们提出了TimeH2O，一个用于零样本概率预测的基础模型，它在真实时间序列与从时序因果模型先验中采样生成的序列的混合数据上进行训练。该先验的每次采样都规定了诸如趋势和季节周期等模式如何在序列内部演化，以及一个序列的变化如何传播到另一个序列。作为一个先验-数据拟合网络，TimeH2O学习从每个序列的观测历史中估计未来的分位数。解码器预测被遮蔽值的连续片段，因此单个训练序列可以在多个预测起点和预测提前期上提供预测目标。一个单独训练的适配器使TimeH2O能够使用在预测范围内已知的协变量。截至2026年10月，TimeH2O-v1在官方fev-bench排行榜上排名第一，技能分数为50.83%，胜率为91.9%。仅使用合成数据训练的变体也达到了49.79%的技能分数。在GIFT-Eval上，TimeH2O-v1取得了最低的相对MASE（0.654）。

    arXiv:2612.13597v1 Announce Type: new  Abstract: We present TimeH2O, a foundation model for zero-shot probabilistic forecasting trained on a mixture of real time series and series drawn from a prior over temporal causal models. Each draw from this prior specifies how patterns such as trends and seasonal cycles evolve within a series and how changes in one series propagate to another. As a prior-data fitted network, TimeH2O learns to estimate future quantiles from the observed history of each series. A decoder predicts contiguous spans of withheld values, so a single training series supplies prediction targets at several forecast origins and lead times. A separately trained adapter lets TimeH2O use covariates known over the forecast horizon. As of October 2026, TimeH2O-v1 ranks first on the official fev-bench leaderboard, with a skill score of 50.83% and a win rate of 91.9%. A synthetic-only variant reaches 49.79% skill. On GIFT-Eval, TimeH2O-v1 achieves the lowest relative MASE (0.654)
    
[^16]: 面向专业工作的无参考基于技能的自我进化

    Reference-Free Skill-Based Self-Evolution for Professional Work

    [https://arxiv.org/abs/2612.13587](https://arxiv.org/abs/2612.13587)

    本文提出完全无需外部验证器的 SkillOpt-GDP 流水线，利用 LLM 自我评判轨迹、生成并验证技能，使智能体在定性且难以验证的专业任务中实现自我进化，在 GDPval 上最高提升 5.0 分并可迁移至未见任务。

    

    基于技能的自我进化为智能体从自身经验中学习提供了一种有前景的方法，但现有方法在很大程度上依赖外部验证器来识别成功与失败的轨迹。这一假设在许多现实世界的专业任务中并不成立，因为这些任务的成功是定性的、隐含的且难以验证。本文研究了技能进化能否在这种不可验证的设置下取得成功。我们将 SkillOpt 改造为 SkillOpt-GDP，这是一个完全无参考的流水线，利用大语言模型（LLM）来评判轨迹、生成技能并验证提出的更新，而无需真实值验证器或评分标准。在 GDPval 上，SkillOpt-GDP 将加权评分标准的分数提升了多达 5.0 个绝对点，并且学习到的技能可以迁移到未见过的 JobBench 任务上，带来多达 4.3 个点的提升。为了理解技能进化何时能够成功，我们引入了 GDPJudgeBench，这是一个用于轨迹评判与验证的诊断基准。我们的分析表明……

    arXiv:2612.13587v1 Announce Type: new  Abstract: Skill-based self-evolution offers a promising way for agents to learn from their experience, but existing methods largely rely on external verifiers to identify successful and failed trajectories. This assumption breaks down for many real-world professional tasks, where success is qualitative, implicit, and difficult to verify. In this paper, we study whether skill evolution can succeed in this non-verifiable setting. We adapt SkillOpt into SkillOpt-GDP, a fully reference-free pipeline that uses LLMs to critique trajectories, generate skills, and validate proposed updates without ground-truth verifiers or rubrics. On GDPval, SkillOpt-GDP improves weighted rubric scores by up to 5.0 absolute points, with learned skills transferring to unseen JobBench tasks for gains of up to 4.3 points. To understand when skill evolution succeeds, we introduce GDPJudgeBench, a diagnostic benchmark for trajectory critique and validation. Our analysis shows
    
[^17]: 基于热图预测的度量与不对称旅行商问题的紧致往返损失界

    Tight Round-Trip Loss Bounds for Metric and Asymmetric TSP with Heatmap Predictions

    [https://arxiv.org/abs/2612.13583](https://arxiv.org/abs/2612.13583)

    本文为基于热图预测的对称与不对称度量旅行商问题提出一种多项式时间解码器，证明其巡回成本至多超出任意参考路线一个往返平方损失，且该损失前的常数1在 $\mathrm{NP}\neq\mathrm{RP}$ 假设下不可改进，是最优的。

    

    旅行商问题（TSP）的神经求解器通常输出一个热图，即为每一对城市给出一个 $[0,1]$ 区间内的分数，随后由解码器将这些分数转换为一条巡回路线。我们研究不完美的分数会给解码器带来多少额外成本。固定任意一条巡回路线 $T$ 作为参考：若 $T$ 直接在两城市之间通行，则该城市对标记为1，否则标记为0。热图相对于 $T$ 的往返平方损失，是分数与标签之差的平方之和，每一项以两城市之间往返的旅行成本加权。我们提出了一种多项式时间解码器，对于每条参考路线 $T$，其输出的巡回成本至多为 $T$ 的成本加上该损失。该结论适用于度量成本，涵盖对称与不对称（取决于旅行方向）两种情形。除非 $\mathrm{NP}=\mathrm{RP}$，任何多项式时间解码器都无法降低损失前面的常数1，即使所有分数均为0或1、且分数为1的城市对构成开放路径上的城市对。

    arXiv:2612.13583v1 Announce Type: cross  Abstract: Neural solvers for the traveling salesperson problem (TSP) often output a heatmap, a score in $[0,1]$ for every pair of cities, and a decoder turns the scores into a tour. We ask how much extra cost imperfect scores force on a decoder. Fix any tour $T$ as a reference, and give a pair of cities the label one if $T$ travels directly between them and zero otherwise. The round-trip squared loss of the heatmap against $T$ sums the squared differences between scores and labels, each weighted by the cost of traveling between the two cities and back. We give a polynomial-time decoder whose tour costs at most the cost of $T$ plus this loss, for every tour $T$. This holds for metric costs, both symmetric and asymmetric (depending on the direction of travel). No polynomial-time decoder can lower the constant one in front of the loss unless $\mathrm{NP}=\mathrm{RP}$, even when every score is zero or one and the pairs scored one form paths on an op
    
[^18]: 标签噪声改善线性网络在矩阵感知中的隐式正则化

    Label noise improves implicit regularization in linear networks for matrix sensing

    [https://arxiv.org/abs/2612.13581](https://arxiv.org/abs/2612.13581)

    本文证明标签噪声能增强两层线性网络在矩阵感知中的隐式正则化，使得带有标签噪声的SGD能够精确恢复低秩目标矩阵，而全批量梯度下降则无法做到。

    

    我们研究了随机性如何影响两层线性网络在矩阵感知任务中的隐式正则化。在相同数据和较大初始化的条件下，我们比较了全批量梯度下降与带有额外标签噪声的随机梯度下降（SGD）。对于一个低秩目标，我们证明确定性梯度下降无法恢复真实矩阵，而带有标签噪声的SGD却能以任意小的误差实现矩阵恢复。证明的关键在于两层线性网络的过参数化特性，此外我们还提供了实证结果，研究该效应如何随网络深度的变化而变化。

    arXiv:2612.13581v1 Announce Type: new  Abstract: We study how stochasticity affects implicit regularization in two-layer linear networks for matrix sensing. We compare full-batch gradient descent with stochastic gradient descent with additional label noise, using the same data and large initialization. For a low rank target, we prove that deterministic gradient descent does not recover the true matrix, while SGD with label noise achieves recovery to arbitrarily small error. The proof relies on the over-parameterization of two-layer linear networks, and we provide empirical results studying how the effect changes with depth.
    
[^19]: 多处读取，丰富门控：利用逐层N-gram嵌入扩展大语言模型

    Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings

    [https://arxiv.org/abs/2612.13575](https://arxiv.org/abs/2612.13575)

    提出N-gram PLE——一种由局部n-gram索引、并通过逐层上下文相关门控读取的逐层嵌入方法，在同等表大小下远超Engram方案（1B模型上5.4分对0.7分），为通过卸载参数扩展LLM提供了更高效的路径。

    

    大语言模型（LLM）能够容纳的参数数量受限于其运行所在加速器的内存容量。因此，允许将参数从加速器内存中卸载的结构具有重要价值，并已得到广泛研究。其中，为现代LLM架构添加嵌入的工作已应用于生产模型。本文提出了N-gram PLE，一种逐层嵌入方法，它通过局部n-gram对嵌入表进行索引，并通过逐层的、依赖上下文的门控来读取表内容。实验证明该方法比以往解决方案更具可扩展性：在密集的1B参数基础模型上，N-gram PLE将11项下游任务的平均成绩提升了5.4分，而同等规模的Engram模块仅提升0.7分。在一个配备4B参数表的1B MoE模型上，N-gram PLE将平均成绩提升3.5分，而相同表大小的Engram仅提升1.3分。受控消融实验表明，三个设计选择至关重要：在多个层读取嵌入表、利用隐藏状态逐通道进行门控……（原文摘要在此处被截断）

    arXiv:2612.13575v1 Announce Type: new  Abstract: The number of parameters an LLM can hold is limited by the memory capacity of the accelerators it runs on. Structures that allow parameters to be off-loaded from accelerator memory are thus valuable and have been extensively studied. Among these, the work on adding embeddings to modern LLM architectures has reached production models. Here we introduce N-gram PLE, a per-layer embedding that indexes its tables by local n-grams and reads them through per-layer, context-dependent gates. We show that it is more scalable than prior solutions, raising the 11-task downstream average by 5.4 points over a dense 1B-parameter base model vs. only 0.7 points for an equally sized Engram module. On a 1B MoE model with 4B of tables, N-gram PLE raises the average by 3.5 points vs. 1.3 for Engram with the same table size. Controlled ablations show that three choices matter: reading the tables at many layers, gating them channel by channel with the hidden s
    
[^20]: 训练语言模型自主编排探索

    Training Language Models to Orchestrate Their Own Exploration

    [https://arxiv.org/abs/2612.13552](https://arxiv.org/abs/2612.13552)

    该论文揭示了LLM思维链推理中的“探索收缩”现象——计算越来越多地用于完善已有思路而非探索新方向，并提出训练语言模型作为编排器来协调多智能体并行探索，以克服现有模型（即使扩大规模）在编排探索时亲自解题、方向冗余和过早终止等缺陷。

    

    大语言模型解决难题的能力日益增强，其中很大一部分进展来自于通过思维链（CoT）推理扩展测试时计算。然而，我们发现随着生成的思维链变长，越来越多的计算被用于发展和完善同一思维链中早前已经尝试过的方法，而非探索新的方向。我们将这一现象称为“探索收缩”。多智能体编排为维持持续探索提供了一种有前景的方法：由一个编排器显式推理应探索哪些方向，同时由独立的智能体并行执行这些方向。然而，我们发现现有的LLM难以有效地编排探索：它们往往花费大量计算亲自解题、提出冗余的方向，并过早地终止探索，而且这些病态行为并不会随着模型规模的增大而减少。因此，多

    arXiv:2612.13552v1 Announce Type: cross  Abstract: LLMs have become increasingly capable of solving difficult problems, with much of this progress driven by scaling test-time compute through chain-of-thought (CoT) reasoning. However, we find that as generated CoT grows longer, an increasing fraction of computation is spent developing and refining approaches already pursued earlier in the same CoT, rather than exploring new directions. We call this phenomenon exploration contraction. Multi-agent orchestration offers a promising way to sustain further exploration: an orchestrator explicitly reasons about which directions to explore, while separate agents execute these directions in parallel. However, we find that existing LLMs struggle to orchestrate exploration effectively. They often spend substantial compute solving problems themselves, propose redundant directions, and terminate exploration prematurely, and these pathologies do not reduce as we scale model size. Consequently, multi-a
    
[^21]: 基于在线策略蒸馏的恢复、迁移与遗忘

    Recovery, Transfer and Forgetting with On-Policy Distillation

    [https://arxiv.org/abs/2612.13544](https://arxiv.org/abs/2612.13544)

    该论文系统研究了在线策略蒸馏中学生模型对教师专业能力的恢复、向未见领域的迁移以及对未覆盖技能的遗忘，发现学生模型能够恢复教师模型95%以上的专业能力。

    

    在线策略蒸馏（OPD）是现代语言模型后训练的关键组成部分，它使从业者能够将多个专家模型融合为单一模型，并通过从更大的教师模型蒸馏来训练性能优异的小模型。然而，关于学生模型通过OPD究竟从教师模型继承了什么，人们知之甚少：它获得了教师模型多少专业能力，它在未经蒸馏的领域中技能如何变化，以及这两者如何依赖于教师模型本身。我们在一个贴近现实的实验环境中对OPD进行了严谨研究，测试了教师专业能力在蒸馏领域内的恢复、教师专业能力在学生从未接触的领域中的迁移，以及教师模型和蒸馏数据均未覆盖的技能的遗忘。在两个模型家族、三个领域、RL与SFT教师以及单教师与多教师设置的广泛实验中，我们发现学生模型能够恢复教师模型95%以上的专业能力。

    arXiv:2612.13544v1 Announce Type: cross  Abstract: On-policy distillation (OPD) is a crucial part of modern language model post-training, allowing practitioners to combine multiple experts into a single model and to train performant small models by distilling from larger teachers.   Yet little is known about what a student actually inherits from its teacher with OPD: how much of the teacher's expertise it acquires, how its skills change in domains it is not distilled on, and how both depend on the teacher.   We present a rigorous study of OPD in a realistic experimental setting, that tests \emph{recovery} of the teacher's expertise in the   distilled domain, \emph{transfer} of the teacher's expertise in domains the student never sees, and   \emph{forgetting} of skills that neither the teacher nor the distillation data covers.   Across two model families, three domains, RL and SFT teachers, and single and multi-teacher setups we find that students \emph{recover} over 95\% of the teacher
    
[^22]: 块边界诅咒：块扩散语言模型如何重新引入反转诅咒

    The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse

    [https://arxiv.org/abs/2612.13531](https://arxiv.org/abs/2612.13531)

    该论文揭示了块扩散语言模型中的“块边界诅咒”——跨块自回归使得事实跨越块边界时反转诅咒重现（反向准确率从68-82%骤降至0.8%），并提出FoldBlock微调方法来解决这一根本性问题。

    

    块扩散语言模型通过用固定大小的块（块内部双向注意力，块之间自回归）替代全序列双向注意力，实现了KV缓存和可变长度生成。我们证明，当一个事实跨越两个块时，这种跨块自回归会使反转诅咒重新出现，我们将其称为块边界诅咒。在微调三个块扩散模型后，同一事实的反向准确率从块内的68-82%下降到跨块时最高仅0.8%。在块因果训练下，没有任何损失函数会根据后面的文本预测更早的块。基于重排序的修复方法虽然添加了这种损失，但模型会根据可见片段来完成部分被掩码的目标。相比之下，基于掩码的修复方法允许较早的块向前关注，但在使用干净副本和噪声副本的双流训练中，后面的干净块已经读取了该实体并将其回显出来。我们提出了FoldBlock，一种混合不变文档的微调方法……

    arXiv:2612.13531v1 Announce Type: cross  Abstract: Block diffusion language models enable KV caching and variable-length generation by replacing full-sequence bidirectional attention with fixed-size blocks that are bidirectional internally but autoregressive across them. We show that this cross-block autoregression brings the reversal curse back when a fact spans two blocks, which we call the block boundary curse. After fine-tuning three block diffusion models, reverse accuracy on the same facts drops from 68-82% within a block to at most 0.8% across blocks. Under block-causal training, no loss predicts an earlier block from later text. Reordering fixes add this loss, but models complete partly masked targets from visible fragments. By contrast, mask-based fixes let earlier blocks attend forward, but in two-stream training with clean and noisy copies, later clean blocks already read the entity and echo it back. We propose FoldBlock, a fine-tuning method that mixes unchanged documents w
    
[^23]: OverDrive：面向相机视频流的快速且实时的新型视觉语言驾驶程序服务系统

    OverDrive: Fast and Fresh Serving of Vision-Language Driving Programs on Camera Streams

    [https://arxiv.org/abs/2612.13518](https://arxiv.org/abs/2612.13518)

    本文提出了OverDrive系统，针对车载相机视频流上实时服务异构视觉语言驾驶程序这一新场景，解决了传统批处理和丢帧策略不适用的问题，通过自动化分析与搜索找到良好优化以满足严格的实时延迟要求。

    

    视觉语言模型（VLM）正在成为自动驾驶的推理核心，例如在轨迹规划程序中。然而，如何在车辆上实时高效地服务这些VLM程序是一个挑战。与传统的面向批处理的模型服务场景不同，驾驶程序处理的是连续的相机帧流，每一帧都可能影响车辆的即时动作。这带来了严格的延迟要求，使得丢帧或批处理等策略不再适用。尽管已有针对特定VLM模型的优化工作，但不同驾驶程序之间的异构性意味着针对某一个程序手工编写的优化无法适用于所有程序。此外，优化VLM的推理延迟涉及许多相互影响的技术和配置，如果不经过仔细的分析和搜索，很难找到良好的优化方案。因此，我们提出了OverDrive系统，它以……（摘要在此处截断）的方式描述每个驾驶程序。

    arXiv:2612.13518v1 Announce Type: new  Abstract: Vision-language models are becoming the reasoning core of autonomous driving, e.g., in trajectory planning programs. However, serving these VLM programs efficiently on a vehicle in real time is challenging. Unlike a traditional batch-oriented model serving scenario, a driving program handles a continuous stream of camera frames, each potentially affecting the vehicle's immediate actions. This adds strict latency requirements and makes frame dropping or batching strategies inadequate. Though there is already work on optimizing specific VLM models, the heterogeneity of different driving programs means hand-written optimizations for one program are not applicable across all. Moreover, optimizing the inference latency of VLM involves many interacting techniques and configurations, making it challenging to find good optimizations without careful analysis and search. Thus we present the OverDrive system. It describes each driving program in a 
    
[^24]: 自适应行为基础模型：基于无奖励经验的持续训练

    Adaptive Behavioral Foundation Models: Continual Training from Reward-Free Experience

    [https://arxiv.org/abs/2612.13513](https://arxiv.org/abs/2612.13513)

    提出AdaBFM，将预训练视为学习测试时动力学的自适应先验分布，并在测试时通过无奖励在线经验的持续微调来调整该先验，使行为基础模型能够在有限交互预算内适应未见过的环境动力学。

    

    行为基础模型（BFM）从无奖励的离线数据中学习通用策略和后继特征，使智能体能够针对给定的奖励函数直接检索策略，而无需额外的学习或规划。然而，当测试时的环境动力学与预训练时所见不同时，该策略可能会失效。基于记忆的方法通过上下文学习来应对这种不匹配，且无需更新模型参数。我们研究如何在有限的在线交互预算内，通过无奖励的持续训练来适应未见过的动力学。我们提出AdaBFM，将预训练视为学习测试时动力学的自适应先验分布；在测试时，它通过对无奖励在线经验的持续微调来调整该先验。零样本策略以因果记忆和对后继特征集成成员的信念为条件，使其能够随证据积累而自适应调整，同时预测的后继特征……（摘要在此处被截断）

    arXiv:2612.13513v1 Announce Type: new  Abstract: Behavioral foundation models (BFMs) learn general-purpose policies and successor features from reward-free offline data, enabling agents to retrieve a policy for a given reward function without additional learning or planning. However, this policy can fail when test-time dynamics differ from those seen during pretraining. Memory-based approaches address this mismatch through in-context learning without updating model parameters. We study reward-free continual training for adaptation to unseen dynamics within a limited online interaction budget. We introduce AdaBFM, which frames pretraining as learning an adaptive prior distribution over test-time dynamics. At test time, it adapts this prior through continual fine-tuning on reward-free online experience. The zero-shot policy is conditioned on causal memory and a belief over successor ensemble members, allowing it to adapt as evidence accumulates, while predicted reductions in successor-be
    
[^25]: CISMix：面向不规则时间序列预测的通道独立编码与支持感知通道混合

    CISMix: Channel-Independent Encoding and Support-Aware Channel Mixing for Irregular Time Series Forecasting

    [https://arxiv.org/abs/2612.13503](https://arxiv.org/abs/2612.13503)

    CISMix提出了一种不规则采样多元时间序列预测模型，通过通道独立编码与基于观测时间密度的支持感知通道混合，使变量能共享可靠的水平估计并借助其他变量细化斜率，从而更合理地决定跨变量信息共享。

    

    在不规则采样的多元时间序列中，间隔紧密的测量值能够揭示变量的当前水平，但其变化率仍可能不确定。我们提出了通道独立编码与支持感知通道混合模型CISMix，这是一种利用观测时间来决定跨变量信息共享方式的预测模型。CISMix首先对每个变量独立编码，然后利用来自其他变量的信息来细化其估计。趋势分支在多个时间尺度上拟合局部线性趋势，并根据观测值的间距和数量评估每次拟合对当前水平和斜率的确定程度。因此，一个变量可以共享可靠的水平估计，同时借助其他变量来细化其斜率。细节分支总结在学习时间点附近的局部波动，并对在这些点附近拥有更多观测值的变量的摘要赋予更高的权重。在每个请求预测的未来时刻，CISMix组合…

    arXiv:2612.13503v1 Announce Type: new  Abstract: In irregularly sampled multivariate time series, closely spaced measurements can reveal a variable's current level while leaving its rate of change uncertain. We propose Channel-Independent Encoding and Support-Aware Channel Mixing (CISMix), a forecasting model that uses observation times to decide what to share across variables. CISMix first encodes each variable independently and then refines its estimates using information from other variables. The trend branch fits local linear trends at multiple time scales. From the spacing and number of observations, it assesses how well each fit determines the current level and slope. A variable can thus share a reliable level estimate while drawing on other variables to refine its slope. The detail branch summarizes local fluctuations around learned time points and gives more weight to summaries from variables with more observations near those points. At each requested future time, CISMix combin
    
[^26]: 数据驱动太阳活动指数预测中的有效提前期与分解泄漏

    Effective Lead Time and Decomposition Leakage in Data-Driven Forecasts of Solar Activity Indices

    [https://arxiv.org/abs/2612.13495](https://arxiv.org/abs/2612.13495)

    该论文揭示了数据驱动太阳活动预测中的两大评估陷阱：中心平滑目标使名义提前期实际缩短6个月（13月平滑）或40天（81天平滑），而使用非因果的信号分解（如VMD）会因测试集信息泄漏而虚增预测精度，因果分解则对线性模型毫无收益。

    

    数据驱动的太阳活动指数预测通常以中心平滑后的目标量进行评分，且许多方法采用信号分解。我们通过在13个太阳活动周期上采用滚动起点评估，并使用在最终实验前预先写好的实验方案，展示了这两种选择如何改变所报告的误差。首先，对于13个月平滑太阳黑子数，名义预测视界h对应的有效提前期为h−6个月；对于中心81天F10.7均值，有效提前期为h−40天；因此报告中提前六个月以内的误差实际上属于零或负提前期。其次，能够“看到”测试期的变分模态分解（VMD）会产生表面的性能提升。在预先指定的设计中，对四个模态使用岭回归，月度太阳黑子数的一个月预测误差降至无分解时的0.50；而在看到结果后所选的变体中，误差进一步降至0.12。相位随机化的替代数据也显示出同样的收益。因果VMD对线性模型不带来任何收益。小波变换与……（原文摘要在此处截断）

    arXiv:2612.13495v1 Announce Type: cross  Abstract: Data-driven forecasts of solar activity indices are often scored on centred-smoothed targets, and many use a signal decomposition. Using a rolling origin over 13 solar cycles and a protocol written before the final runs, we show how both choices change the reported error. First, a nominal horizon h on the 13-month smoothed sunspot number is an effective lead time of h-6 months, and of h-40 days on the centred 81-day F10.7 mean, so errors quoted up to six months ahead belong to zero or negative lead. Second, a variational mode decomposition (VMD) that sees the test period produces an apparent gain. With ridge regression on four modes, the one-month error of the monthly sunspot number falls to 0.50 of its value without decomposition in the pre-specified design and to 0.12 in a variant chosen after the results were seen. Phase-randomised surrogates show the same gain. A causal VMD gives no gain to linear models. A wavelet transform and an
    
[^27]: 使用流映射的地球物理数据近似贝叶斯反演

    Approximate Bayesian inversion of geophysical data using flow maps

    [https://arxiv.org/abs/2612.13490](https://arxiv.org/abs/2612.13490)

    本文将修正扩散后验采样（CDPS）方法适配到流映射设置中，利用流映射学习任意生成时刻之间传输的能力，减少生成时间步数并以单步预测替代基于去噪器的预测，从而实现地球物理数据的快速近似贝叶斯反演。

    

    使用从学习到的先验概率密度函数（pdf）中采样的深度生成模型进行概率性地球物理反演已得到广泛研究。扩散模型是目前最先进的生成模型，它通过对噪声向量进行逐步去噪来生成样本。最近，修正扩散后验采样（CDPS）方法被提出，以实现快速且近似的贝叶斯后验采样。本文将CDPS方法适配并评估到流映射设置中。流映射可以学习任意生成时刻之间的传输，既能支持用于精细生成建模的连续采样更新，也能支持从任意时刻 $t$ 到最终样本（$t=1$）的单步预测。前者有望减少生成时间步的数量，后者则为原始CDPS方法中使用的基于去噪器的预测提供了一种替代方案。对于多高斯目标分布，可获得解析解用于验证。

    arXiv:2612.13490v1 Announce Type: new  Abstract: Probabilistic geophysical inversion using deep generative models that sample from a learned prior probability density function (pdf) has been investigated extensively. Diffusion models are state-of-the-art generative models that progressively denoise a noise vector. Recently, Corrected Diffusion Posterior Sampling (CDPS) was introduced to achieve fast and approximate Bayesian posterior sampling. Here, we adapt and evaluate CDPS to the flow map setting. Flow maps learn the transport between arbitrary generative times, enabling both successive sampling updates for detailed generative modeling and one-step predictions from any time $t$ to the final sample at $t=1$. The former offers the potential to reduce the number of generative time steps, while the latter provides an alternative to the denoiser-based predictions used in the original CDPS method. For multi-Gaussian target distributions, analytical solutions are available for unconditiona
    
[^28]: 是知道还是顺从？分解大语言模型中的学科级谄媚行为

    Knowing or Deferring? Decomposing Subject-Level Sycophancy in LLMs

    [https://arxiv.org/abs/2612.13486](https://arxiv.org/abs/2612.13486)

    该论文提出一种基于选项logits的阈值视角，将大语言模型的学科级谄媚行为分解为“不知道”与“顺从用户”两种机制，并发现模型自身答案的边际优势可预测知识被覆盖型谄媚行为、解释学科间约一半的差异。

    

    大语言模型（LLMs）经常在用户坚持一个错误答案后放弃原本正确的答案，而它们这样做的频率随问题所属学科的差异变化剧烈。在57个MMLU学科和8个开源权重聊天模型上，模型放弃正确答案的比例介于39.3%到92.9%之间。同时已知谄媚行为会随模型确定性降低而上升。这两种观察可以有不同的解释：模型放弃正确答案，可能是因为它对答案本身不够确定，也可能是因为它顺从了用户。我们提出一种阈值视角来区分这两者：当用户观点施加的推力超过模型偏好自身答案的边际优势时，模型会切换到用户的答案，且这两个量都可以从选项logits中测得。“知道”分支在全部8个模型中均成立：该边际优势能够预测知识被覆盖型谄媚行为，并解释了学科间约一半的差异。“顺从”分支是……（摘要原文在此处截断）

    arXiv:2612.13486v1 Announce Type: new  Abstract: Large language models (LLMs) often abandon a correct answer once a user asserts a wrong one. How often they do so varies sharply with the subject of the question. Across 57 MMLU subjects and 8 open-weight chat models, the rate at which models give up correct answers ranges from 39.3% to 92.9%. Sycophancy is also known to rise as models become less certain. These two observations admit different explanations: a model may give in because it does not know the answer firmly, or because it defers to the user. We propose a threshold view that separates the two. A model switches to the user's answer when the push exerted by the user's opinion exceeds the margin by which the model preferred its own answer, and both quantities can be measured from the option logits. The knowing branch holds in all 8 models: the margin predicts knowledge-override sycophancy and accounts for about half of the differences between subjects. The deferring branch is di
    
[^29]: Overlapotron：面向量子态制备的零样本分子迁移方法

    Overlapotron: Zero-Shot Molecular Transfer for Quantum State Preparation

    [https://arxiv.org/abs/2612.13434](https://arxiv.org/abs/2612.13434)

    提出了Overlapotron模型，仅凭分子结构即可零样本预测未见分子的量子初始态制备线路，测试时无需目标态或逐分子优化，并可在精确态矢量和DMRG矩阵乘积态两类目标之间实现迁移。

    

    面向化学的容错量子算法需要一个与目标态具有高重叠度的初始态。现有方法每次只能针对一个分子来构建该态，要么依赖该分子的经典求解结果，要么依赖针对单个分子的量子优化。在本文中，我们提出了Overlapotron，一个仅凭分子本身即可预测未见分子初始态制备线路的模型，在测试时既不需要目标态，也不需要针对每个分子的优化。一个等变的分子轨道编码器连接到多个输出头，输出头的尺寸随分子而变化，而学习到的权重保持固定。我们展示了两种情形下的迁移能力：在精确态矢量目标上，输出头生成单双激发酉耦合簇（UCCSD）和耦合交换算符（CEO）线路；在以固定键维度计算的密度矩阵重正化群（DMRG）矩阵乘积态（MPS）目标上，我们引入了brickwall线路族……（摘要原文在此处截断）

    arXiv:2612.13434v1 Announce Type: cross  Abstract: Fault-tolerant quantum algorithms for chemistry need an initial state with high overlap with the target state. Current methods build that state for one molecule at a time, from a classical solution of that same molecule or from a per-molecule quantum optimization. In this paper, we propose Overlapotron, a model that predicts the initial-state preparation circuit of an unseen molecule from the molecule alone, with no target state and no per-molecule optimization at test time. An equivariant molecular-orbital encoder feeds heads whose output size follows the molecule while the learned weights stay fixed. We show transfer in two regimes. On exact state-vector targets, the heads emit unitary coupled cluster with singles and doubles (UCCSD) and coupled exchange operator (CEO) circuits. On density matrix renormalization group (DMRG) matrix product state (MPS) targets computed at a fixed bond dimension, we introduce the brickwall family, whos
    
[^30]: 当最优物品最先消失：推荐系统中的可得性偏差

    When the Best Items Disappear First: Availability Bias in Recommender Systems

    [https://arxiv.org/abs/2612.13427](https://arxiv.org/abs/2612.13427)

    在需求耗竭型平台上，负采样会将被抢购下架的优质物品误认为被用户拒绝的物品，产生“可得性偏差”并扭曲排序；本文证明该偏差的存在并提出活跃集估计量，通过只与仍开放的物品对比来消除偏差。

    

    许多数字平台，如众筹、招聘和住房交易市场，都存在需求耗竭现象，即最具吸引力的物品会吸引最多的需求并最先关闭下架。推荐系统通过将每个被选中的物品与从目录中采样的物品进行对比来学习（即负采样），而这种做法将已关闭的物品当作被后续用户拒绝的物品。我们认为，当需求决定哪些物品关闭时，这种做法会惩罚最优物品，并误导模型的训练与选择。我们将这一现象称为可得性偏差。我们证明，即使拥有无限的数据，朴素估计量也无法恢复每个物品的真实效用，其极限会被一个物品特定的偏移所抵消，该偏移由物品开放的频率及其面临的竞争程度决定。这一偏移在不同物品之间存在差异，并可能扭曲模型学到的排序。为了消除这种偏差，我们提出了活跃集估计量，它仅将每个被选中的物品与其他仍然开放的物品进行对比……

    arXiv:2612.13427v1 Announce Type: cross  Abstract: Many digital platforms, such as crowdfunding, job, and housing marketplaces, are demand-depleted, in that the most attractive items draw the most demand and close first. Recommender systems learn by contrasting each chosen item with items sampled from the catalog (i.e., negative sampling), which treats the closed items as if they were rejected by later users. We argue that, when demand decides which items close, this practice penalizes the best items and misguides model training and selection. We term this phenomenon availability bias. We prove that, even with unlimited data, the naive estimator does not recover the true utility of each item. Its limit is offset by an item-specific shift determined by how often the item was open and by its competition. This shift varies across items and can distort the learned ranking. To remove this bias, we propose the active-set estimator, which contrasts each chosen item only with other items open 
    
[^31]: 样本频率不是概率：面向集合值自一致性的无标签阈值

    Sample Frequencies Are Not Probabilities: Label-Free Thresholds for Set-Valued Self-Consistency

    [https://arxiv.org/abs/2612.13423](https://arxiv.org/abs/2612.13423)

    该论文指出样本频率并非正确性的概率（所有测量的任务族都过度自信），因此集合值自一致性的 F1 最优阈值通常低于 1/2，并提出可由采样锐度直接设定、无需标签的阈值方法，同时用锐度匹配解释并消除了指令微调带来的表观校准差距。

    

    抽取多个样本并将其组合是测试时的标准做法。当输出是集合（实体提及、关系三元组、标签、关键词短语）时，组合意味着保留出现在超过比例 θ 的样本中的候选结果，而实际做法默认 θ = 1/2。在来自主网格 29 个检查点的 246 个模型-数据集组合以及五种集合值输出上，F1 最优阈值在 192 个组合中低于二分之一。原因在于样本频率并不是正确性的概率：我们测量的每一个任务族都存在过度自信。在微调采样器与基础采样器可以匹配的情况下，采样锐度解释了指令微调模型额外的失准现象：温度和指令微调是通向锐度的两条途径，在锐度上匹配微调与基础检查点后，表观的微调差距消失了（在相同数据点上，17 组基础/指令模型对的差距从 +0.099 降至 +0.001）。我们表明，如果 precis……

    arXiv:2612.13423v1 Announce Type: new  Abstract: Drawing several samples and combining them is standard test-time practice. When outputs are sets (entity mentions, relation triples, labels, keyphrases), combining means keeping the candidates that appear in more than a fraction $\theta$ of samples, and practice defaults to $\theta = 1/2$. Across 246 model-dataset cells from 29 checkpoints of the main grid and five kinds of set-valued output, the F1-optimal threshold lies below one half in 192. The reason is that a sample frequency is not a probability of correctness: every task family we measure is overconfident. Sampling sharpness accounts for the extra miscalibration of instruction-tuned models wherever tuned and base samplers can be matched: temperature and instruction tuning are two routes to sharpness, and matching tuned and base checkpoints on sharpness removes the apparent tuning gap (on the same points, from +0.099 to +0.001 across 17 base/instruct pairs). We show that if precis
    
[^32]: 顺序、曝光还是支持？解耦课程学习对Grokking（顿悟）现象的影响

    Order, Exposure, or Support? Disentangling Curriculum Effects on Grokking

    [https://arxiv.org/abs/2612.13412](https://arxiv.org/abs/2612.13412)

    该研究将课程学习对Grokking的延迟效应解耦为样例顺序、曝光频率和优化器支持三个独立因素，发现在固定曝光条件下，仅按难度排序样例就足以延迟泛化转变，且延迟程度随排序片段长度的增长而增加。

    

    Grokking（顿悟）是指神经网络在拟合训练集很久之后才突然泛化的现象，而课程学习可以将其延迟数个数量级。课程学习同时改变了三件事：样例出现的顺序、每个样例被看到的频率（曝光，exposure），以及优化器最近见过哪些样例（支持，support）。本文将这三者分别定义为训练步数的函数，并在六个算法任务上对它们进行独立变化。实验表明：在固定每个样例曝光次数的情况下，仅按难度对数据排序，仍能在大多数任务上阻止模型在给定步数预算内完成泛化转变（在较低精度阈值下受影响的任务更少）；而在每个epoch内排序，使用主要难度指标最多只带来1.9倍的开销（按标签排序GCD是一个例外）。在固定曝光的情况下，延迟随排序片段长度的增长而增长：在模加法任务上，当排序片段达到约22步时延迟开始出现，这一长度不受Adam动量时间尺度的影响，而更强的权重衰减则会缩短它。小的随机子集……（摘要原文在此处截断）

    arXiv:2612.13412v1 Announce Type: new  Abstract: Grokking is when a network generalizes abruptly, long after it has fit its training set, and curricula can delay it by orders of magnitude. A curriculum changes, at once, the order of examples, how often each is seen (exposure), and which examples the optimizer has seen recently (support). We define each as a function of the training step and vary them separately on six algorithmic tasks. With every example's exposure fixed, sorting the data by difficulty still prevents the transition within the step budget on most of them (on fewer at lower accuracy thresholds), while sorting within each epoch costs at most $1.9\times$ with our main difficulty keys (sorting GCD by its label is an exception). At fixed exposure the delay grows with the length of the sorted stretches: on modular addition it sets in at stretches of about 22 steps, a length that Adam's momentum timescale does not move and stronger weight decay shortens. Small random subsets 
    
[^33]: 部分观测下反事实物理响应的可辨识性

    Identifiability of counterfactual physical responses under partial observation

    [https://arxiv.org/abs/2612.13403](https://arxiv.org/abs/2612.13403)

    该论文为部分观测下反事实物理响应的可辨识性建立了理论基石（观测等价性、响应模糊性、极小极大误差下界与线性可辨识性判据），并提出结合可执行物理求解器与物理交换扩散Transformer的双路径框架PhysCast，证明正确处理传感器算子是反事实预测成败的决定性因素。

    

    当一次干预改变了物理系统的控制规律时，自然界只会沿着一条轨迹演化，而另一条轨迹则始终不可见。从稀疏且含噪声的干预前测量数据中预测这两种未来之间的差异，首先取决于观测数据本身所能辨识的内容。我们形式化了观测等价性与响应模糊性的概念，证明了一个与模型无关的极小极大误差下界，并建立了线性无噪声情形下的可辨识性判据。为了将观测本身的限制与数值传播及学习到的校正区分开来，我们提出了PhysCast——一个双路径框架，它将一个可执行的物理求解器与图耦合的物理交换扩散Transformer（PX-DiT）相结合。在六个经典偏微分方程的实验中，在初始化阶段尊重传感器算子会使一个冻结校正器的全胜纪录（576/576）逆转为全败（0/576），且匹配的五种子重训练将初始误差的89%归因于……

    arXiv:2612.13403v1 Announce Type: new  Abstract: When an intervention alters a physical system's governing law, nature follows only one trajectory, leaving the alternative unseen. Predicting the difference between those two futures from sparse, noisy pre-intervention measurements depends first on what the observations themselves make identifiable. We formalize observational equivalence and response ambiguity, prove a model-independent minimax error floor, and establish a linear noiseless identifiability criterion. To separate observation limits from numerical propagation and learned correction, we introduce PhysCast, a dual-path framework pairing an executable physical solver with a graph-coupled Physical-Exchange Diffusion Transformer (PX-DiT). Across six canonical partial differential equations, honouring the sensor operator during initialization reverses a frozen corrector's unanimous sweep from 576/576 wins to 0/576, and matched five-seed retraining attributes 89% of the initial ma
    
[^34]: 用于风电功率预测的大气图

    Atmospheric graph for wind power forecasting

    [https://arxiv.org/abs/2612.13395](https://arxiv.org/abs/2612.13395)

    该论文提出一种由风电场共享气象传感器构建的大气图方法，无需为每台风机配备专用传感器，即可实现最长36小时的小时级风电功率预测。

    

    图神经网络（GNNs）已成为风电功率预测的一种强大方法，最先进的技术通常将风电场表示为图。然而，这些方法通常需要风机级别的传感，即每台风机都配备专用传感器来捕获局部大气条件。在本研究中，我们提出了一种由风电场共享的气象传感器构建的大气图，无需为风机配备专用测量设备。所提出的技术最适合相对较小的风电场，并以小时分辨率预测最长36小时范围内的发电量。

    arXiv:2612.13395v1 Announce Type: cross  Abstract: Graph neural networks (GNNs) have emerged as a powerful approach for wind power forecasting, with state-of-the-art methods typically representing the wind farm as a graph. However, these approaches generally require turbine-level sensing, where each turbine is equipped with dedicated sensors to capture local atmospheric conditions. In this study, we propose an atmospheric graph constructed from weather sensors shared across the wind farm, without the need for turbine- specific instrumentation. The proposed technique is best suited for relatively small wind farms and predicts power generation at hourly resolution for horizons of up to 36 hours.
    
[^35]: 在非结构化网格上学习空间先验以实现心电图成像

    Learning Spatial Priors on Unstructured Meshes for Electrocardiographic Imaging

    [https://arxiv.org/abs/2612.13394](https://arxiv.org/abs/2612.13394)

    本文提出了一种直接定义在连续域上、结合测地线可操纵滤波器与弱凸势函数的学习型变分正则化先验，通过双层优化学习参数，无需重采样即可在不同非结构化网格上实现准确的心电图成像重构。

    

    从间接测量中恢复曲面和非结构化网格上的函数，需要合适的正则化才能获得准确的重构结果。经典正则化方法依赖于对解的一般性假设，而大多数学习型先验则是针对规则像素网格上的图像设计的。本工作提出了一种面向曲面和平面域上函数的学习型变分正则化器，它保留物理前向模型，仅从数据中学习先验。该正则化器直接定义在连续域上，并通过有限元进行离散化，因此无需重采样即可应用于不同的网格。它将测地线可操纵滤波器（用于捕捉未知量的局部结构）与弱凸势函数（用于平滑微小变化但保留尖锐突变）相结合。重构通过渐进非凸性方法计算，参数通过双层优化进行学习。

    arXiv:2612.13394v1 Announce Type: cross  Abstract: Recovering functions on curved surfaces and unstructured meshes from indirect measurements requires suitable regularization to obtain accurate reconstructions. Classical regularizers rely on general assumptions about the solution, while most learned priors are designed for images on regular pixel grids. This work presents a learned variational regularizer for functions on curved surfaces and planar domains that keeps the physical forward model and learns only the prior from data. The regularizer is defined directly on the continuous domain and discretized with finite elements, so that it applies to different meshes without resampling. It combines geodesic steerable filters, which capture the local structure of the unknown, with weakly convex potential functions, which smooth small variations but preserve sharp changes. Reconstructions are computed by graduated nonconvexity, and the parameters are learned by bilevel optimization with im
    
[^36]: 浅层与深度神经网络中两种相关损失函数及不同策略的比较

    A comparison of two correlation losses and different strategies for Shallow and Deep Neural Networks

    [https://arxiv.org/abs/2612.13378](https://arxiv.org/abs/2612.13378)

    该论文提出了两种用于神经网络的凸相关损失函数，引入了相关矩阵S的归一化方案和类条件误差构建策略的比较，实验表明其泛化性能不逊于标准损失函数，且在准确率上往往更优。

    

    我们为神经网络算法提出了两种凸损失函数。这项工作相较于之前的文章向前迈进了一步，因为我们引入了相关矩阵S的归一化方案，并对类条件误差构建策略进行了比较。此外，我们还对相关矩阵S的三角形式进行了实验。评估在8个小型UCI二分类数据集上进行，并在MNIST数据集上开展了初步实验。结果表明，其泛化指标不逊于标准损失函数，且在准确率指标上往往表现更优。我们认为，值得对这些损失函数进行深入研究，并将其与支持向量机（SVM）和支持向量回归（SVR）相结合，尽管这些算法的相关理论尚未被发展完善。

    arXiv:2612.13378v1 Announce Type: new  Abstract: We propose two convex losses for Neural Network algorithms. This work describe a step forward w.r.t. the previous article since we introduce a normalization scheme for the correlation matrix S and a comparison of a class conditional error construction strategy. In addition, we carry on experiment with a triangular form of the correlation matrix S. The evaluation has been carried on 8 small UCI binary classification data-sets, and a preliminary experiment with the MNIST data-set. Coherently, results show that generalization measures are not worse than the standard losses and, often, they are better in term of the accuracy measure. In our opinion, it should be considered a careful study of these losses, coupled with Support Vector Machines and Support Vector Regression, even though the theory for those algorithms has not yet been developed.
    
[^37]: 面向控制的Koopman模型实现要点——教程

    Implementation aspects of Koopman models for control - A tutorial

    [https://arxiv.org/abs/2612.13371](https://arxiv.org/abs/2612.13371)

    该论文通过在真实温度控制系统上实现并公平比较四种基于Koopman的控制模型，并提供开源模块化MATLAB工具箱KoTo.M与实用实现指南，填补了Koopman控制方法从理论到实践应用之间的空白。

    

    Koopman算子理论因其对非线性系统的线性视角而广受欢迎。然而，其向控制系统的扩展相对较新，目前仍处于积极发展之中。由此产生的方法缺乏精简的实现方式以及在真实系统上的公平比较，使从业者在应用方面缺乏指导。我们通过在温度控制实验室上实现四种基于Koopman的控制模型来弥补这一空白，该实验室是一个由两个热耦合加热器组成的、具有轻度非线性动力学的真实系统。这四种模型分别是：带控制的线性扩展动态模态分解（EDMDc）、双线性EDMDc、广义Koopman（GeKo）算子以及Koopman控制族（KCF）。为此，我们提供了模块化的Koopman MATLAB工具箱KoTo.M。我们从数据效率以及单步和多步预测精度方面评估了所识别的预测器。此外，我们还提供了应用指导。

    arXiv:2612.13371v1 Announce Type: cross  Abstract: Koopman operator theory has become very popular for its linear perspective on nonlinear systems. However, its extension to control systems is comparatively recent and still under active development. The resulting methods lack a streamlined implementation and a fair comparison on real-world systems, leaving practitioners with little guidance on their application. We address this gap by implementing four Koopman-based control models, namely linear extended dynamic mode decomposition with control (EDMDc), bilinear EDMDc, the generalised Koopman (GeKo) operator, and the Koopman control family (KCF), on the Temperature Control Lab, a real-world system consisting of two thermally coupled heaters with mildly nonlinear dynamics. To this end, we provide the modular Koopman MATLAB-toolbox KoTo.M. We evaluate the identified predictors in terms of data efficiency as well as single- and multi-step prediction accuracy. Further, we provide guidelines
    
[^38]: Transformer中的自注意力动力学：从动力系统视角的概述

    Self-Attention Dynamics in Transformers: An overview from a dynamical systems perspective

    [https://arxiv.org/abs/2612.13356](https://arxiv.org/abs/2612.13356)

    本文从动力系统视角将Transformer的自注意力机制表示为多智能体动力系统，为具有控制或动力系统背景的研究者提供了一份通俗易懂的入门介绍。

    

    本文旨在为具有控制或动力系统背景但没有机器学习先验知识的科学家提供一份自成体系的Transformer入门介绍。特别地，本文的一个目标是展示Transformer的核心结构——即其自注意力机制——如何被表示为一个多智能体动力系统，其中状态是Transformer中标记的向量表示，每次状态更新对应于标记通过Transformer的一层。在每一层中，所有标记都经历相同的操作，但带有所谓的“注意力系数”，这些系数依赖于标记本身，因此该机制被称为“自注意力动力学”。多智能体结构源于这样一个事实：标记在每次更新时通过这些注意力系数相互交互。自注意力动力学可以解释一些现象……

    arXiv:2612.13356v1 Announce Type: new  Abstract: The aim of this paper is to provide a self-contained introduction to transformers which is accessible to scientists with a control or dynamical systems background but no prior knowledge in machine learning.   In particular, an objective is to show how the core structure of a transformer, namely its self-attention mechanism, can be represented as a multiagent dynamical system, in which the state is a vectorial representation of the transformer's tokens, and each state update corresponds to the tokens passing through a layer of the transformer. In a layer, all tokens are subject to the same operations, but with so-called attention coefficients that depend on the tokens themselves, hence the name self-attention dynamics given to this mechanism. The multiagent structure follows from the fact that tokens interact with each other at each update through these attention coefficients. The self-attention dynamics allows to explain some of the phen
    
[^39]: 作为库仑问题的分子：全粒子神经量子蒙特卡罗

    Molecules as Coulomb problems: all-particle neural quantum Monte Carlo

    [https://arxiv.org/abs/2612.13348](https://arxiv.org/abs/2612.13348)

    该研究利用神经网络波函数突破玻恩–奥本海默近似，直接求解电子与原子核的全粒子库仑问题，实现了多达27个粒子分子的光谱精度计算，并准确预测了分子的正–仲态能级分裂。

    

    近一个世纪以来，非相对论分子理论一直建立在玻恩–奥本海默近似之上，即使用非物理的固定位置原子核来使许多系统变得可处理。在这项工作中，我们证明了神经网络波函数具有足够强的表达能力来求解电子与原子核的完整库仑问题，并将其应用于多达27个粒子的分子，远超此前基准级全粒子计算所能达到的少数粒子体系。物理对称性被原生地编码于网络之中，使得无需预训练的紧凑网络成为可能，并在氢同位素分子上达到了光谱精度。此外，我们展示了如何利用严格旋转不变的基态来构建与实验测量相符的正–仲态能级分裂：对于H₂和N₂误差在0.3%以内，对于H₂O误差在2.1%以内。

    arXiv:2612.13348v1 Announce Type: cross  Abstract: Nonrelativistic molecular theory has rested for nearly a century upon the Born--Oppenheimer approximation, with non-physical fixed-location nuclei used to make many systems tractable. In this work, we show that neural-network wavefunctions are expressive enough to solve the full Coulomb problem of electrons and nuclei, and apply them to molecules of up to 27 particles, well beyond the few-particle systems that benchmark-quality all-particle calculations have reached. Physical symmetries are encoded natively, enabling compact networks with no pretraining required, reaching spectroscopic accuracy on the hydrogen isotopologues. Further, we show how the exactly rotationally invariant ground states can be used to construct ortho--para splittings that agree with experimental measurements: within 0.3\% for H$_2$ and N$_2$, and within 2.1\% for H$_2$O.
    
[^40]: 基于Kružkov熵训练的无监督神经有限体积求解器求解标量守恒律

    Kru\v{z}kov-Entropy Training of Unsupervised Neural Finite-Volume Solvers for Scalar Conservation Laws

    [https://arxiv.org/abs/2612.13344](https://arxiv.org/abs/2612.13344)

    该论文提出了一种由Kružkov熵不等式导出的弱熵损失函数，用于无监督训练神经有限体积求解器，使其在激波形成后能够收敛到物理容许的熵解，而非任意弱解。

    

    我们提出了一种用于标量守恒律的无监督神经有限体积方法，该方法使用Kružkov熵罚项进行训练。神经有限体积方法将守恒有限体积格式中的数值通量替换为可训练的神经网络，并且可以通过最小化弱形式残差在无需参考解的情况下进行训练。然而，仅靠弱形式一致性并不能筛选出物理容许解：在激波形成之后，标量守恒律可能存在多个弱解。为了解决这一问题，我们提出了一种由Kružkov熵不等式导出的弱熵损失。与对称弱残差（其仅强制分布一致性，可能容许非物理的弱解）不同，所提出的弱熵目标函数会惩罚对熵容许性的违反，因此更倾向于收敛到熵解而非任意弱解。我们首先回顾了弱形式训练……

    arXiv:2612.13344v1 Announce Type: cross  Abstract: We introduce an unsupervised neural finite-volume method for scalar conservation laws trained with a Kru\v{z}kov entropy penalty. Neural finite-volume methods replace the numerical flux in a conservative finite-volume scheme by a trainable neural network and can be trained without reference solutions by minimizing weak-form residuals. However, weak-form consistency alone does not select the physically admissible solution: after shocks form, scalar conservation laws may admit multiple weak solutions. To address this issue, we propose a weak-entropy loss derived from the Kru\v{z}kov entropy inequalities. Unlike a symmetric weak residual, which only enforces distributional consistency and may admit nonphysical weak solutions, the proposed weak-entropy objective penalizes violations of entropy admissibility and is therefore more biased towards the entropy solution rather than an arbitrary weak solution.   We first recall that weak-form tra
    
[^41]: 熵正则化平均场优化的有限粒子偏差修正

    Finite-particle bias correction for entropy-regularised mean-field optimisation

    [https://arxiv.org/abs/2612.13331](https://arxiv.org/abs/2612.13331)

    本文显式刻画了熵正则化平均场优化中有限粒子近似的首阶系统性偏差，并据此构造出两种可实现的偏差修正方法，可证明地消除首阶偏差，从而更精确地逼近平均场极小值点。

    

    熵正则化的平均场优化问题广泛出现在计算统计学和机器学习中，包括面向预测的不确定性量化以及平均场神经网络的训练。遗憾的是，求解这类问题具有挑战性：极小值点通常只能通过不动点方程隐式刻画，而无法通过可逐点计算的非归一化密度来表示。为克服这一挑战，一种方法是构造极小值点的适当有限粒子近似。虽然这种方法在计算上很方便，但对于任何有限数量的粒子，它都会引入系统性偏差。在本文中，我们显式刻画了该偏差的首项，并利用所得的展开式构造了两种可实现的偏差修正方法。这两种方法均可证明消除首阶偏差，从而得到对平均场极小值点更精确的近似。

    arXiv:2612.13331v1 Announce Type: cross  Abstract: Entropy-regularised mean-field optimisation problems arise across computational statistics and machine learning, including in predictively oriented uncertainty quantification and the training of mean-field neural networks. Unfortunately, solving such problems is challenging: the minimiser is generally only characterised implicitly via a fixed-point equation, rather than through an unnormalised density that can be evaluated pointwise. To overcome this challenge, one approach is to construct a suitable finite-particle approximation to the minimiser. Whilst computationally convenient, this approach introduces a systematic bias for any finite number of particles. In this paper, we explicitly characterise the leading term in this bias, and use the resulting expansion to construct two implementable bias corrections. Both provably eliminate the leading-order bias, thus yielding more accurate approximations to the mean-field minimiser.
    
[^42]: 从语言模型蒸馏的化学知识改进小分子的环境生物可降解性预测

    Chemical Knowledge Distilled from Language Models Improves Environmental Biodegradability Prediction of Small Molecules

    [https://arxiv.org/abs/2612.13310](https://arxiv.org/abs/2612.13310)

    该研究将大语言模型的化学知识蒸馏到图神经网络中，仅凭分子结构即可更准确地预测小分子在密闭瓶测试中的环境快速生物可降解性。

    

    在环境中持续存在的药物会危害水生和陆生生物，并促进抗菌药耐药性的产生。设计可在环境中降解的药物，需要在合成之前对其生物可降解性进行评估，然而现有的计算机模拟工具准确性不足。本研究表明，大语言模型（LLM）的化学知识可以被迁移到一个图神经网络中，该网络仅凭分子结构即可预测密闭瓶测试（OECD 301D）中的快速生物可降解性。该网络通过学习重现LLM对115,000个分子撰写的化学描述进行训练，并在623个化合物的密闭瓶测试数据上进行微调。在交叉验证中，蒸馏后的模型对化合物的排序能力与直接使用提示的LLM相当，而误报数量仅约为其三分之一。在未见过的分子骨架上，该模型识别出51%的快速生物可降解化合物，而未使用化学描述训练的网络仅为37%。（原文在“50种药物”的实验结果处截断）

    arXiv:2612.13310v1 Announce Type: new  Abstract: Pharmaceuticals that persist in the environment can harm aquatic and terrestrial life and promote antimicrobial resistance. Designing them to degrade in the environment requires an estimate of biodegradability before synthesis. However, existing in silico tools are not accurate enough. Here, we show that the chemical knowledge of large language models (LLMs) can be transferred into a graph neural network that predicts ready biodegradability in the closed-bottle test (OECD 301D) from molecular structure alone. The network learns to reproduce LLM-written descriptions of 115,000 molecules and is fine-tuned on closed-bottle data of 623 compounds. In cross-validation, the distilled model ranked compounds as well as an LLM prompted directly, with about a third of its false positives. On unseen scaffolds, it recognized 51% of the readily biodegradable compounds, against 37% for a network trained without the descriptions. Of 50 pharmaceuticals e
    
[^43]: 面向多个新类的结构感知半监督学习

    Structure-Aware Semi-Supervised Learning for Multiple Novel Classes

    [https://arxiv.org/abs/2612.13300](https://arxiv.org/abs/2612.13300)

    该论文提出S²MN方法，从无标签数据图结构和学习模型两个互补角度挖掘结构信息，联合优化一个基类/新类判别模型和两个类内分类器，并以预训练视觉-语言模型作为共享主干，在有限无标签数据条件下实现对多个新类的半监督学习。

    

    如何处理未见过的新类是许多实际应用中的一个重要问题，一种可行的途径是在半监督学习中利用部分无标签数据。本工作聚焦于无标签数据有限但其中包含较多新类的场景。我们提出了S²MN，一种面向多个新类的结构感知半监督方法。其基本思想是从两个互补的角度挖掘结构信息：一个基于从无标签数据构建的图，另一个基于学习到的模型。我们将结构信息融入三个不同模型的联合优化中：一个用于区分基类与新类的判别模型，以及两个分别用于基类内部分类和新类内部分类的独立分类器。我们还采用预训练的视觉-语言模型（VLM）作为共享主干网络来初始化模型，因为其具有强大的表示能力。

    arXiv:2612.13300v1 Announce Type: new  Abstract: How to deal with unseen novel classes has been an important problem in many real-world applications, and one feasible approach is to exploit some unlabeled data in semi-supervised learning. This work focuses on limited unlabeled data yet with a number of novel classes. We introduce the $\text{S}^2\text{MN}$, a Structure-aware Semi-supervised approach for Multiple Novel classes. Our basic idea is to exploit some structural information from two complementary perspectives: one based on graphs derived from unlabeled data, and the other based on learned models. We integrate structural information into the joint optimization of three distinct models: a discriminative model to separate base from novel classes, and two separate classifiers dedicated to intra-classification within base and novel classes, respectively. We also take a pre-trained Vision-Language Model (VLM) as a shared backbone to initialize our models, owing to its powerful repres
    
[^44]: 单子与半环上的统计模型

    Statistical models over monads and semirings

    [https://arxiv.org/abs/2612.13292](https://arxiv.org/abs/2612.13292)

    该论文用单子理论统一刻画统计模型，证明统计模型的各类性质（如边缘化、独立性、确定性、贝叶斯推断等）均对应于底层单子的性质，并以交换半环上的规范化分布单子为例将这些性质归结为半环上的代数条件。

    

    在McCullagh和Brøns的意义下，统计模型是设计范畴上两个函子之间的自然变换；等价地，它是由Giry单子的Kleisli范畴所构建的马尔可夫范畴中的一个态射。这一构造以任意单子M作为输入，而概率论中统计模型所使用的每一个性质都对应于M的一个性质：模型的两种形式之间的桥梁以及Tjur的意义性判据对任意单子都成立；边缘化需要M是交换单子，而单位上的独立性要求M是仿射单子；确定态射与基础范畴态射的等同对应于Fritz、Gonda、Perrone和Rischel提出的拉回条件；贝叶斯部分则需要条件分布的存在。主要例子是取值于交换半环S的规范化分布单子D_S及其完备化，此时这些性质都表现为S上的代数条件。

    arXiv:2612.13292v1 Announce Type: cross  Abstract: A statistical model, in the sense of McCullagh and Br{\o}ns, is a natural transformation between two functors on the category of designs; equivalently, it is a morphism in a Markov category built from the Kleisli category of the Giry monad. This construction takes an arbitrary monad $M$ as input, and each property of statistical models which the probabilistic theory uses is a property of $M$: the bridge between the two forms of a model and Tjur's criterion of meaningfulness hold for every monad; marginalisation needs $M$ commutative, and independence of the units $M$ affine; the identification of the deterministic morphisms with those of the base is the pullback condition of Fritz, Gonda, Perrone and Rischel; the Bayesian part needs conditionals. The main examples are the monads $D_S$ of normalised distributions with values in a commutative semiring $S$, and their completions, where these properties are algebraic conditions on $S$. For
    
[^45]: 最终模型隐藏了什么：识别机器遗忘中的稳定性差距

    What the Final Model Hides: Identifying the Stability Gap in Machine Unlearning

    [https://arxiv.org/abs/2612.13291](https://arxiv.org/abs/2612.13291)

    该论文揭示了机器遗忘过程中普遍存在的“稳定性差距”现象——本应保留的知识会在遗忘时被暂时破坏后又恢复，并提出GRIP方法通过梯度平衡来维持保留数据的性能。

    

    机器遗忘旨在让训练好的模型遗忘被指定的信息，同时保留其学到的其他所有内容。然而，仅评估最终模型可能会忽视遗忘过程中的一个重要方面。我们揭示了机器遗忘中的“稳定性差距”现象：在遗忘过程中，本应保留的信息会先被暂时破坏，之后才逐渐恢复。这引出了一个根本性问题：为什么模型需要重新学习那些本就不该被遗忘的知识？我们假设这种破坏不仅会损害知识的保留，还可能减慢模型收敛到目标遗忘状态的速度。我们证明稳定性差距在判别模型和生成模型中都普遍存在，暴露了当前遗忘方法的一个共同特性。为解决这一问题，我们提出了梯度平衡的初始模型性能保留方法（GRIP），该方法能够保留……（原文摘要在此处截断）

    arXiv:2612.13291v1 Announce Type: new  Abstract: Machine unlearning aims to make a trained model forget selected information while preserving everything else it has learned. However, evaluating only the final model can overlook an important aspect of the unlearning process. We uncover the stability gap in machine unlearning: a phenomenon in which information that should be preserved is temporarily disrupted during unlearning, only to be recovered later. This raises a fundamental question: why should a model have to relearn what it was never supposed to forget? We hypothesize that such disruptions not only compromise knowledge preservation but may also slow convergence to the desired unlearned state. We show that the stability gap is pervasive across both discriminative and generative models, exposing a consistent property of current unlearning approaches. To address this issue, we propose Gradient-balanced Retention of Initial-model Performance (GRIP), a method that preserves retained 
    
[^46]: 通过精确的、基于事件的梯度实现生物真实脉冲神经网络的自动训练与优化

    Automatic Training and Optimization of Biorealistic Spiking Neural Networks via Exact, Event-Based Gradients

    [https://arxiv.org/abs/2612.13289](https://arxiv.org/abs/2612.13289)

    本文提出了一种适用于任意复杂神经元模型（包括突触延迟等参数）的SNN精确梯度数学表述，通过集成自动微分框架免去手动梯度推导，从而实现了生物真实脉冲神经网络的自动训练与优化。

    

    生物真实神经元模型旨在重现生物神经元的广泛动态特性，有潜力取代目前在人工脉冲神经网络（SNN）中广泛使用的泄漏积分发放（LIF）神经元。然而，目前最先进的、可提供突触权重和延迟学习的精确事件驱动方法并不支持任意复杂的模型。同样，现有的可微生物真实大脑模拟器也不支持突触延迟。在这项工作中，我们提出了一种针对SNN精确梯度的数学表述，适用于任意复杂的神经元模型，并涵盖延迟或任何其他神经元参数。该表述可集成到自动微分框架中，从而无需手动推导神经元模型的梯度。这使我们能够使用更生物真实的SNN开展机器学习（ML）实验，包括多项式Wilson神经元、（多房室）Hodgkin-Huxley模型等（摘要在此处被截断）。

    arXiv:2612.13289v1 Announce Type: cross  Abstract: Biorealistic neuron models, aiming to reproduce the broad dynamical repertoire of biological neurons, have the potential to replace the currently broadly used leaky integrate-and-fire (LIF) neurons in artificial spiking neural networks (SNNs). However, state-of-the-art, exact, event-based methods that provide synaptic weight and delay learning do not support arbitrary complex models. Similarly, existing differentiable biorealistic brain simulators do not support synaptic delays. In this work, we introduce a mathematical formulation for exact gradients in SNNs, for arbitrary complex neuron models and including delays or any other neuronal parameter, which integrates within automatic-differentiation frameworks and thereby removes the need for manual derivation of neuron-model gradients. This allows us to run machine-learning (ML) experiments with more biorealistic SNNs, including the polynomial Wilson neuron, the (multicompartmental) Hod
    
[^47]: 基于冻结统计的无样本小样本类增量学习

    Exemplar-Free Few-Shot Class-Incremental Learning with Frozen Statistics

    [https://arxiv.org/abs/2612.13285](https://arxiv.org/abs/2612.13285)

    论文提出FROST双记忆框架，通过在冻结编码器上累积闭式充分统计量进行解析式注册，实现了无需存储样本的2D/3D小样本类增量学习，同时解决了隐私问题、类别不平衡偏差和灾难性遗忘。

    

    将预训练编码器适配到2D和3D小样本类增量学习（FSCIL）仍然具有挑战性。现有的流程要么存储原始样本引发隐私问题，要么应用增量微调，导致对稀缺的新类数据过拟合并引发灾难性遗忘。我们证明这种开销是不必要的：在基础适配的冻结编码器上进行解析式注册即可实现，无需数据回放。我们提出FROzen STatistics（FROST），一个将流式不平衡偏差与小样本估计方差解耦的双记忆框架。首先，我们的相关记忆通过加性、非破坏性更新来累积闭式充分统计量，用于精确的岭分类器，从而消除了对样本存储的依赖。由于未归一化的统计量随样本数量缩放，稀疏的新类会被大量的基类logits淹没。闭式逆频率加权消除了这种偏差，但小样本岭回归权重仍然表现出较高的估计方差。

    arXiv:2612.13285v1 Announce Type: cross  Abstract: Adapting pretrained encoders for 2D and 3D few-shot class-incremental learning (FSCIL) remains challenging. Existing pipelines either store raw exemplars, raising privacy concerns, or apply incremental tuning that overfits scarce novel data and causes catastrophic forgetting. We show this overhead is unnecessary: analytical registration on a base-adapted frozen encoder suffices without replay. We propose FROzen STatistics (FROST), a dual-memory framework that decouples streaming imbalance bias from few-shot estimation variance. First, our correlation memory (CorrMem) accumulates closed-form sufficient statistics for an exact ridge classifier via additive, non-destructive updates, eliminating exemplars. Because unnormalised statistics scale with sample count, sparse novel classes drown beneath abundant base logits. Closed-form inverse-frequency weighting removes this bias, yet few-shot ridge weights still exhibit high estimation varianc
    
[^48]: 间歇性参与下协作式边缘域自适应的可用性自适应调度

    Availability-Adaptive Scheduling for Collaborative Edge Domain Adaptation under Intermittent Participation

    [https://arxiv.org/abs/2612.13278](https://arxiv.org/abs/2612.13278)

    该论文提出可用性自适应调度（AAS）方法，通过按可用性、角色、时效性和语义效用对在线客户端排序，解决了间歇性参与环境下边缘协作域自适应所面临的三大障碍：知识仅存于本地记录、客户端贡献不稳定以及持有者冗余无法保证新知识的及时暴露。

    

    边缘侧的语言模型必须学习新知识，例如银行的内部代码，这些知识会在不同时间出现在某些分支机构中。我们研究了阻碍这种学习的三个问题。(1) 知识仅存在于本地记录中：像CrossLM这样的公共先验方法只能迁移公共知识，无法学习任意的新代码；(2) 客户端只有在在线、持有当前记录且被选中时才能做出贡献，而在我们的追踪数据中，只有大约三分之一的在线客户端持有当前轮次的记录；(3) 一个代码在其生命周期内会被许多客户端持有，但在需要该代码时，持有者往往处于离线状态或没有相关记录，因此冗余并不能保证及时的暴露。我们提出了可用性自适应调度（AAS），该方法根据可用性、角色、时效性和语义效用对在线客户端进行排序。在一个定期引入新内部代码的金融工作负载中，我们发现：(1) 共享模型学习了……（摘要原文在此处被截断）

    arXiv:2612.13278v1 Announce Type: new  Abstract: Language models at the edge must learn new knowledge, such as a bank's internal code, that appears in some branches at different times. We study three problems that block this learning. (1) Knowledge exists only in local records: public-prior methods such as CrossLM transfer public knowledge and cannot learn an arbitrary new code; (2) a client contributes only if it is online, holds current records and is selected, and in our trace only about a third of online clients hold records from the current round; (3) a code is held by many clients over its lifetime, but the holders are often offline or without records when the code is needed, so redundancy does not guarantee timely exposure. We propose Availability-Adaptive Scheduling (AAS), which ranks online clients by availability, persona, recency and semantic utility. On a financial workload in which new internal codes are introduced at intervals, we find that: (1) a shared model learns the 
    
[^49]: 为什么编辑会抹除未触及的事实：Delta 规则记忆中的容量分离

    Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory

    [https://arxiv.org/abs/2612.13272](https://arxiv.org/abs/2612.13272)

    论文证明了 delta 规则矩阵记忆中因写入与擦除耦合而产生的容量瓶颈——编辑会导致未触及事实被抹除且可靠容量仅随键维度线性增长，并提出通过向解耦门传递旧值的方式可将可实现的存储负载恢复至随矩阵面积伸缩的量级。

    

    现代线性序列模型通过 delta 规则写入，在固定大小的矩阵记忆中存储和覆盖键值关联。将擦除与写入通过一个耦合门绑定在一起，会造成一道保留屏障：反复编辑某一组事实会抹除未触及的事实，即使每次编辑都被撤销、最终字典与初始字典完全一致，情况也是如此。尽管矩阵记忆的面积等于键维度与值维度的乘积，我们证明，采用任意单位键的耦合 delta 更新，其可靠可检索的写入数量上限仅为键维度的线性量级。这一确定性屏障在插入与修订各阶段均成立，即使存在逐通道遗忘或独立擦除机制也无法突破。作为理想化参照，Exact-Diff 在给定外部旧值的情况下，能够在稳定键处取消修订历史；在随机键与值的条件下，其可实现的负载随矩阵面积伸缩。在相关联的对话流上，仅向解耦的 GDN-2 门传递旧值即可带来……

    arXiv:2612.13272v1 Announce Type: cross  Abstract: Modern linear sequence models store and overwrite key-value associations in a fixed-size matrix memory via delta-rule writes. Tying erasure to writing through one coupled gate creates a retention barrier: repeatedly editing one set of facts erases untouched facts, even when every edit is reverted so the final dictionary matches the initial one. Although a matrix memory has area equal to its key times value dimension, we prove that coupled delta updates with arbitrary unit keys cap reliably retrievable writes at linear in the key dimension alone. This deterministic barrier holds across insertion and revision passes, even with per-channel forgetting or separate erasure. As an idealized reference, Exact-Diff cancels revision history at stable keys given external old values; under random keys and values, its achievable load scales with the matrix area. On correlated dialogue streams, passing old values only to decoupled GDN-2 gates offers 
    
[^50]: MSAF-NeXt：一个面向基准数据集与自闭症相关数据集面部表情识别的统一多尺度特征融合框架

    MSAF-NeXt: A Unified Multi-Scale Feature Fusion Framework for Facial Emotion Recognition Across Benchmark and Autism-Related Datasets

    [https://arxiv.org/abs/2612.13268](https://arxiv.org/abs/2612.13268)

    提出 MSAF-NeXt 统一框架，在 ConvNeXt 主干中融合空间对齐（STN）、高效通道注意力（ECA）与多尺度注意力融合（MSAF）策略，显著提升了在基准数据集及数据有限且不平衡的自闭症相关数据集上的面部表情识别鲁棒性。

    

    面部表情识别（FER）是计算机视觉中的一项基础任务，在人机交互、医疗保健和辅助技术等领域有着广泛的应用。尽管已取得显著进展，但由于姿态、光照、遮挡以及细微的表情动态等因素，FER 仍然充满挑战。在本文中，我们提出了 MSAF-NeXt，这是一个统一框架，它在 ConvNeXt 主干网络中集成了空间对齐、层次化特征融合和轻量级注意力机制，以提升面部表情识别的鲁棒性。具体而言，该框架结合了用于面部对齐的空间变换网络（STN）、用于特征精炼的高效通道注意力（ECA）模块，以及用于融合多个特征尺度互补语义表示的多尺度注意力融合（MSAF）策略。该方法在 FER2013 数据集上进行了评估，并通过迁移学习在 FERAC 上进行了评估——FERAC 是一个具有挑战性的自闭症相关 FER 数据集，其数据有限、含噪声且高度不平衡，MSAF-NeXt 在这些场景中表现出色。

    arXiv:2612.13268v1 Announce Type: cross  Abstract: Facial Emotion Recognition (FER) is fundamental in computer vision, with applications in human-computer interaction, healthcare, and assistive technologies. Despite significant progress, FER remains challenging due to pose, illumination, occlusions, and subtle expression dynamics. In this paper, we propose MSAF-NeXt, a unified framework that integrates spatial alignment, hierarchical feature fusion, and lightweight attention within a ConvNeXt backbone to improve robustness in facial emotion recognition. Specifically, it combines a Spatial Transformer Network (STN) for facial alignment, an Efficient Channel Attention (ECA) module for feature refinement, and a Multi-Scale Attention Fusion (MSAF) strategy to fuse complementary semantic representations from multiple feature scales. Evaluated on FER2013 and through transfer learning on FERAC, a challenging autism-related FER dataset with limited, noisy, and highly imbalanced data, MSAF-NeXt
    
[^51]: MoE 模型中专家路由的可预测性有多高？

    How Predictable Is Expert Routing in MoE Models?

    [https://arxiv.org/abs/2612.13265](https://arxiv.org/abs/2612.13265)

    该论文提出统一框架量化 MoE 模型专家路由的可预测性，发现下一 token 约 90% 的专家激活可预测但随解码步数迅速衰减至 18%，且训练的预测器可恢复约一半的短期可预测性。

    

    混合专家模型通过扩展参数而不增加每 token 的计算量，推动了开放语言模型的前沿发展。MoE 系统的许多部分需要在路由器做出选择之前就知道某个 token 将使用哪些专家，这包括从较慢的内存中加载专家、平衡专家负载以及对未来 token 进行推测。这引出了一个基本问题：模型未来的计算有多少已经被其过去所决定？我们在一个统一框架中将这一问题形式化，把路由预测从当前 token 扩展到未来的解码步骤，并测量每个信号在层内、跨层以及跨步骤中对预测未来路由的贡献。在十六个 MoE 模型上的实验表明：(1) 对于下一个 token，约 90% 的专家激活是可预测的，而在 64 步之后这一比例降至仅约 18%；(2) 一个经过训练的预测器可以恢复下一步约一半的可预测性，并且（摘要在此处被截断）

    arXiv:2612.13265v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models have pushed the frontier of open language models by scaling parameters without scaling per-token compute. Many parts of an MoE system need to know which experts a token will use before the router selects them, from loading experts held in slower memory to balancing expert load and speculating on future tokens. This raises a basic question: how much of a model's future computation is already decided by its past? We formalize this question in a unified framework that extends routing prediction from the current token to future decoding steps, and we measure how much each signal, within and across layers and steps, contributes to predicting future routing. Across sixteen MoE models, we find that (1) about 90% of expert activation is predictable for the next token, while after 64 steps it drops to only about 18%; (2) a trained predictor can recover about half of this predictability for the next step, and the 
    
[^52]: VoxNexus-MT-0.6B：从结构压缩到超低比特的紧凑多语言翻译

    VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits

    [https://arxiv.org/abs/2612.13263](https://arxiv.org/abs/2612.13263)

    该论文提出仅6.31亿参数的紧凑翻译模型VoxNexus-MT-0.6B，通过结构压缩与量化感知训练实现33种语言的强大多对多翻译，性能超越参数量高达20亿的主流开源模型，其新颖的1.016比特MLP权重SPT1格式在极端压缩下仍保留大部分翻译质量。

    

    我们提出了VoxNexus-MT-0.6B，这是一个紧凑的编码器-解码器模型，可在33种语言及文字变体之间进行直接翻译。通过结构压缩、方向感知的多语言监督，以及互补的有监督训练和基于奖励的精细化训练，该模型以6.31亿参数实现了强大的多对多翻译能力。在FLORES和WMT24++的匹配语言子集上，该模型在COMETKiwi-XXL、XCOMET-XXL和MetricX-24-XL的综合得分上超越了被评估的参数量高达20亿的主流开源翻译模型。量化感知训练产生了两个紧凑的部署变体：Q4_0，其翻译质量接近BF16；以及SPT1（稀疏对三元1比特，Sparse-Pair Ternary 1-bit），这是一种新颖的混合精度格式，其MLP权重仅为1.016比特，在极端压缩下仍能保留模型的大部分翻译质量。我们报告了翻译质量、存储权衡以及单线程移动端推理性能。

    arXiv:2612.13263v1 Announce Type: new  Abstract: We present VoxNexus-MT-0.6B, a compact encoder-decoder model for direct translation across 33 languages and script variants. Structural compression, direction-aware multilingual supervision, and complementary supervised and reward-based refinement yield strong many-to-many translation with 631 million parameters. On matched language subsets of FLORES and WMT24++, the model outperforms the evaluated mainstream open-source translation models with up to 2B parameters on aggregate COMETKiwi-XXL, XCOMET-XXL, and MetricX-24-XL scores. Quantization-aware training produces two compact deployment variants: Q4_0, which closely approaches BF16 translation quality, and SPT1 (Sparse-Pair Ternary 1-bit), a novel mixed-precision format with 1.016-bit MLP weights that preserves much of the model's translation quality under extreme compression. We report translation quality, storage tradeoffs, and single-thread mobile inference performance.
    
[^53]: 权重空间推理：读写计算机视觉模型的权重

    Weight Space Reasoning: Reading and Writing Weights of Computer Vision Models

    [https://arxiv.org/abs/2612.13259](https://arxiv.org/abs/2612.13259)

    本文提出权重空间推理（WSR），通过将逐层权重统计量和模型嵌入等紧凑网络表示与自然语言任务描述一起输入大语言模型，使其无需专用训练即可完成计算机视觉模型权重的读取（如性能预测）与写入（如权重生成）等权重空间任务。

    

    大语言模型（LLM）能否仅凭查看神经网络的权重就判断其性能好坏，甚至直接生成一个可正常工作的网络的权重？权重空间学习（WSL）通过在大规模网络群体上训练专用模型来回答这类问题。与此同时，LLM 正越来越多地被用作现成的、通用的推理器，其应用已远远超出自然语言领域。作为 WSL 的扩展，我们提出了权重空间推理（WSR），它通过向 LLM 提示自然语言任务描述，并在适用时附上查询网络的表示和少样本演示示例，来解决权重空间任务。由于原始权重会使提示词长度随网络规模线性增长，我们采用紧凑的网络表示——具体为逐层权重统计量和学习得到的模型嵌入——它们只需消耗一小部分 token。我们在预测性能等任务上评估了前沿的开放权重和专有 LLM（原文摘要在此处截断）。

    arXiv:2612.13259v1 Announce Type: cross  Abstract: Can a large language model (LLM) tell how well a neural network performs just by looking at its weights, or even generate the weights of a working network itself? Weight space learning (WSL) addresses such questions with dedicated models trained on large populations of networks. Meanwhile, LLMs are increasingly used as off-the-shelf, general-purpose reasoners, far beyond natural language. As an extension to WSL, we propose weight space reasoning (WSR), which solves weight space tasks by prompting an LLM with a natural-language task description and, where applicable, representations of a query network and few-shot demonstrations. Since raw weights make the prompt grow linearly with the size of the network, we use compact network representations, specifically per-layer weight statistics and learned model embeddings, which require a fraction of the tokens. We evaluate frontier open-weight and proprietary LLMs on predicting the performance
    
[^54]: 一个用于验证基准测试污染声明的随机化框架

    A Randomized Framework for Validating Benchmark Contamination Claims

    [https://arxiv.org/abs/2612.13256](https://arxiv.org/abs/2612.13256)

    提出TRACE方法：在相同训练方案下训练两个模型副本，并将基准测试题目随机分配给其中一个副本，从而直接且因果性地估计基准数据污染对模型评估得分的真实影响。

    

    基准测试中的问题可能出现在模型的训练数据中，而不影响其评估性能。模型可能在训练期间看到某个条目但没有记住它；也可能记住了该条目，但仍通过推理来解决问题，给出与未接触时相同的答案；或者它依赖所记住的内容，从而使其得分被夸大。污染审计只能检测某个条目是否被看到或记住，并常常得出分数被夸大的结论。然而，这一结论取决于同一模型在未接触该条目情况下的得分，而这在已发布的模型上是无法测量的。我们提出了TRACE（目标随机化污染效应评估），这是一种直接估计基准数据接触效应的方法。TRACE在完全相同的训练方案下训练模型的两个副本，并将每个基准测试条目随机分配给其中一个副本。因此，每个条目会被一个副本看到，而对另一个副本隐藏。通过在同一问题上比较两个副本的表现……

    arXiv:2612.13256v1 Announce Type: new  Abstract: Benchmark questions can appear in a model's training data without affecting its evaluation performance. A model may see an item during training and not retain it. It may retain the item and still solve it by reasoning, giving the answer it would have given without exposure. Or it may rely on what it retained, which inflates its score. Contamination audits detect that an item was seen or retained and often conclude that the score is inflated. Yet this conclusion depends on how the same model would have scored without the item, which cannot be measured on a released model.   We introduce TRACE (Target-Randomized Assessment of Contamination Effects), a method for estimating the effect of benchmark exposure directly. TRACE trains two copies of a model under the same recipe and assigns each benchmark item at random to one of them. Each item is therefore seen by one copy and withheld from the other. Comparing the two copies on the same item me
    
[^55]: EnMem：作为直觉编码器记忆的经验

    EnMem: Experience as Intuitive Encoder Memory

    [https://arxiv.org/abs/2612.13219](https://arxiv.org/abs/2612.13219)

    提出EnMem框架，将可审计的显式经验库周期性编译为直觉交叉编码器记忆，实现20-39毫秒内的快速工具门控与候选排序，从而将规则编辑与快速执行解耦。

    

    LLM智能体可以检索规则或查询生成式记忆模型，但在实时行动方面仍缺乏快速、内化的直觉。当规则条件性地发生变化时，简单地将经验训练进权重中会失效：旧习惯难以消除，而持续更新又会变得过度自信或不稳定。为了将规则编辑与快速执行分离，我们提出了EnMem（Experience as Intuitive Encoder Memory，作为直觉编码器记忆的经验）。EnMem在可审计的显式库中将无效记录标记为非活跃状态，并定期通过Brier训练将活跃经验编译到一个435M参数的交叉编码器中，同时清除临时补丁。在20-39毫秒内且零输出token的情况下，一个编码器即可支持与任何System 2 LLM配合的本地工具门控以及闭环候选排序。在条件性策略变化下的五次运行中，EnMem在混合准确率（89.5%）和选择性覆盖率（91.8%）上领先，保持率优于朴素微调（92.6% 对 90.5%），抑制了性能方差，并可跨五个LLM移植。

    arXiv:2612.13219v1 Announce Type: new  Abstract: LLM agents can retrieve rules or query generative memory models, yet still lack fast, internalized intuition for real-time action. Simply training experience into weights fails when rules shift conditionally: old habits are hard to erase, and continual updates turn overconfident or unstable. To separate rule editing from fast execution, we introduce EnMem (Experience as Intuitive Encoder Memory). EnMem marks invalid records inactive in an auditable Explicit Bank and periodically compiles active experience into a 435M cross-encoder with Brier training, flushing transient patches. In 20-39 ms with zero output tokens, one encoder supports local tool gating with any System 2 LLM and closed-loop candidate ranking. Across five runs under conditional policy shifts, EnMem leads mixed accuracy (89.5%) and selective coverage (91.8%), improves retention over naive fine-tuning (92.6% vs. 90.5%), curbs variance, and ports across five LLMs. On 15,274 
    
[^56]: 等层权重并不足够：深度kNN中的层专门化与干净准确率预算下的输入自适应加权

    Equal Layer Weights Are Not Enough: Layer Specialization in Deep kNN and Input-Adaptive Weighting under a Clean-Accuracy Budget

    [https://arxiv.org/abs/2612.13207](https://arxiv.org/abs/2612.13207)

    该论文发现DkNN中各层存在专门化分工——浅层更能保留对抗攻击下的鲁棒信号而深层承载干净准确率——因此用静态或输入自适应的不等权重替代等权重，可在极小的干净准确率代价下大幅提升DkNN的对抗鲁棒性。

    

    深度k近邻（DkNN）通过来自神经网络多个层的最近邻证据来增强网络，并输出一个保形可信度分数，但它对所有层赋予相等的权重。我们认为等权重并不合适，因为各层之间存在专门化分工。我们在MNIST、SVHN和GTSRB三个数据集上进行了跨五个随机种子的逐层分析，使用在DNN上构造并迁移到DkNN的攻击（FGSM、BIM、PGD、AutoAttack、CW），结果显示等权重DkNN在DNN构造的PGD和AutoAttack攻击下准确率降至7--9%。在这些攻击下，浅层保留了远更多的信号（在MNIST上，仅conv1一层就保持了69.7%的PGD准确率和69.2%的AutoAttack准确率），而深层则承载了大部分的干净准确率，因此等权重稀释了鲁棒信号。不等权重可以利用这一结构：简单的手工设置静态权重（提高浅层权重）将MNIST的PGD准确率从8.2%提升至41.8%，仅付出0.6个百分点的干净准确率下降。作为进一步利用这一结构的方式，我们……（摘要在此处截断）

    arXiv:2612.13207v1 Announce Type: new  Abstract: Deep k-Nearest Neighbors (DkNN) augments a neural network with nearest-neighbor evidence from several layers and reports a conformal credibility score, but it weights all layers equally. We argue that equal weighting is unsuitable, because the layers specialize. In a layer-wise analysis on MNIST, SVHN and GTSRB over five seeds, using attacks crafted on the DNN and transferred to DkNN (FGSM, BIM, PGD, AutoAttack, CW), equal-weight DkNN falls to 7--9\% accuracy under DNN-crafted PGD and AutoAttack. Shallow layers retain far more of the signal under these attacks (on MNIST, conv1 alone keeps 69.7\% PGD and 69.2\% AutoAttack accuracy), whereas deeper layers carry most of the clean accuracy, so equal weights dilute the robust signal. Unequal weights can exploit this structure: simple hand-set static weights that up-weight shallow layers raise MNIST PGD accuracy from 8.2\% to 41.8\% for a 0.6-point clean drop. As a further way to use it, we pr
    
[^57]: 通过分解权重-激活乘积发现神经回路

    Discovering Circuits by Factorizing Weight-Activation Products

    [https://arxiv.org/abs/2612.13196](https://arxiv.org/abs/2612.13196)

    提出“反向因子追踪”（BFT）方法，通过非负矩阵分解分解权重-激活乘积，将训练好的神经网络的计算分解为从输出层回溯到输入层的可解释连接回路。

    

    可解释性研究的主流观点认为，神经网络的概念分布于神经元群体之中，而非局限于单个神经元。这些分布式概念是由神经元之间的连接产生的，然而该领域的主流工具仅对某一层的激活值进行分解，使得这些连接——即网络真正的运作机制——未得到研究。我们提出了反向因子追踪，这是一种以这些连接为分析对象的方法，它将训练好的网络的计算分解为可解释的回路：即从输出层回溯到输入层、用于追踪某一决策的连接模式树。在每一层，我们构建一个树突矩阵（arbor matrix），每个刺激占一行，在权重-激活乘积被求和进神经元输出之前逐一记录。我们使用非负矩阵分解（NMF）对该矩阵进行分解；所得的因子揭示了反复出现的共同激活连接模式，BFT 将这些模式向后传播至整个网络。

    arXiv:2612.13196v1 Announce Type: new  Abstract: Interpretability research has largely held that a network's concepts are distributed across populations of neurons rather than localized to single cells. These distributed concepts are produced by the connections between neurons, yet the field's dominant tools decompose a layer's activations, leaving those connections-the network's actual mechanism-unexamined. We introduce Backward Factor Tracing (BFT), a method that takes those connections as its object of analysis, decomposing a trained network's computation into interpretable circuits: trees of connectivity patterns that trace a decision from the output layer back to the input. At each layer we form an arbor matrix, with one row per stimulus, recording each weight--activation product before it is summed into a neuron's output. We factorize it with Non-negative Matrix Factorization (NMF); the resulting factors reveal recurring patterns of co-active connections, which BFT propagates bac
    
[^58]: 基于无导数损失方法求解偏微分方程的残差引导自适应配点采样

    Residual-Guided Adaptive Collocation Sampling for Solving PDEs Using the Derivative-Free Loss Method

    [https://arxiv.org/abs/2612.13183](https://arxiv.org/abs/2612.13183)

    提出了一种利用DFLM训练中已有的经验鞅残差的自适应配点采样策略SRD，通过残差控制候选移动尺度等机制，在高残差区域局部细化与全域探索之间取得平衡，从而更高效地分配有限的配点预算。

    

    无导数损失方法（DFLM）通过训练神经网络拟合随机鞅目标来求解偏微分方程，而无需在空间上对网络进行显式求导。然而，标准DFLM在整个求解域上均匀重采样其配点，导致局部的解特征在有限的配点预算中可能只分得很小的份额。我们提出了筛选残差扩散（SRD），这是一种自适应配点策略，它利用了DFLM训练过程中已经可用的经验鞅残差。SRD通过三种机制在残差引导的利用与全域探索之间取得平衡。首先，配点处的残差控制无偏候选移动的尺度，从而在高残差区域附近实现局部细化，同时允许从低残差位置进行更广泛的探索。其次，在自适应部分之前，残差在每个提议位置被重新评估……

    arXiv:2612.13183v1 Announce Type: cross  Abstract: The derivative-free loss method (DFLM) solves partial differential equations by training a neural network against stochastic martingale targets without explicitly differentiating the network in space. Standard DFLM, however, resamples its collocation points uniformly over the domain, so localized solution features may receive only a small share of a finite collocation budget. We propose screened residual diffusion (SRD), an adaptive collocation strategy that uses the empirical martingale residual already available during DFLM training. SRD balances residual-guided exploitation with domain-wide exploration through three mechanisms. First, the residual at a collocation point controls the scale of an unbiased candidate move, producing local refinement around high-residual regions while allowing broader exploration from low-residual locations. Second, the residual is reevaluated at each proposed location before the adaptive portion of the 
    
[^59]: 差异中蕴含力量：互补信息引导的锚点多视图聚类

    Strength Lies in Difference: Complementary Information-Guided Anchor Multi-view Clustering

    [https://arxiv.org/abs/2612.13181](https://arxiv.org/abs/2612.13181)

    提出互补信息引导的锚点多视图聚类方法CIGA-MvC，以锚点为核心机制充分提取并整合多视图间的互补信息，通过互补独立性约束保留各视图的独特性，从而提升共识表示的表达能力与判别能力。

    

    基于锚点的多视图聚类为大幅降低模型复杂度和计算开销提供了一种有前景的途径。然而，现有的基于锚点的方法通常忽略了不同视图间特征之间异构且互补的关系，以及视图特定信息的内在重要性。这一疏忽极大地削弱了所得共识表示的表达能力和判别能力。为了解决这一局限性，我们提出了互补信息引导的锚点多视图聚类（CIGA-MvC）。在该框架中，锚点作为核心机制，用于充分提取和整合多个视图间的互补信息。具体而言，CIGA-MvC 施加互补独立性约束以保留每个视图互补成分的独特性，同时通过这些锚点促进跨视图约束传播。

    arXiv:2612.13181v1 Announce Type: new  Abstract: Anchor-based multi-view clustering offers a promising way to substantially reduce model complexity and computational overhead. However, prevailing anchor-based methods commonly neglect the heterogeneous yet complementary relationships among features across different views, as well as the intrinsic significance of view-specific information. This omission greatly diminishes both the expressiveness and discriminative capacity of the resulting consensus representation. To address this limitation, we propose Complementary Information-Guided Anchor Multi-View Clustering (CIGA-MvC). In this framework, anchors serve as a core mechanism for thoroughly extracting and integrating complementary information across multiple views. Specifically, CIGA-MvC imposes complementary independence constraints to preserve the distinctiveness of each view's complementary components, while facilitating cross-view constraint propagation via these anchor points. The
    
[^60]: GeoFedGNN：通过所有权条件化迁移统一城市图联邦

    GeoFedGNN: Unifying Urban Graph Federation through Ownership-Conditioned Transfer

    [https://arxiv.org/abs/2612.13178](https://arxiv.org/abs/2612.13178)

    提出了统一的联邦空间图学习框架GeoFedGNN，以“所有权决定迁移单元”为核心原则，同时支持垂直、水平和混合三种联邦模式下的城市图学习。

    

    城市图学习通常跨越持有相同地点互补属性的多个机构（例如伦敦的环境指标与人口普查记录，构成垂直联邦），以及控制互不相交的空间单元及其局部拓扑的行政区划（例如33个行政区，构成水平联邦）；而真实的城市系统兼具两者。现有的联邦图学习方法通常假设单一模式，忽视了机构联合所有权如何决定数据可见性和可迁移的模型组件。我们提出了GeoFedGNN，这是一个用于垂直、水平和混合联邦空间图学习的统一框架，其建立在“所有权决定迁移单元”的原则之上。V-GeoFedGNN融合对齐的机构嵌入；H-GeoFedGNN在训练前通过精确平衡的所有权聚类聚合II（OCA-II）对辖区进行划分；HV-GeoFedGNN则引入组件（原文在此处截断）……

    arXiv:2612.13178v1 Announce Type: new  Abstract: Urban graph learning often spans agencies holding complementary attributes for the same locations (e.g., environmental indicators versus census   records in London, inducing vertical federation) and jurisdictions controlling disjoint spatial units and their local topology (e.g., 33 boroughs,   inducing horizontal federation); real urban systems combine both. Existing federated graph learning (FGL) methods typically assume a single regime,   overlooking how joint institutional ownership determines data visibility and transferable model components. We introduce GeoFedGNN, a unified   framework for vertical (V), horizontal (H), and hybrid (HV) federated spatial graph learning built on the principle that ownership determines the   transfer unit. V-GeoFedGNN fuses aligned agency embeddings; H-GeoFedGNN partitions jurisdictions before training via exact-balanced   Ownership-Clustered Aggregation II (OCA-II); and HV-GeoFedGNN introduces Compone
    
[^61]: 从督导稀缺到可扩展实践：面向阻抗感知咨询师训练的结构化大语言模型反馈

    From Supervision Scarcity to Scalable Practice: Structured LLM Feedback for Resistance-Aware Counselor Training

    [https://arxiv.org/abs/2612.13159](https://arxiv.org/abs/2612.13159)

    该论文提出端到端流水线，将资深督导的专家知识蒸馏为可本地部署的五模块结构化LLM反馈系统，并构建了包含10,100条真实阻抗场景回应的ResistanceFeedback数据集，微调后的开源14B模型在阻抗感知督导反馈任务上以67.4%准确率和61.7 macro-F1超越最强基线。

    

    巧妙应对来访者的阻抗是心理治疗中至关重要的技能，然而由于传统督导稀缺且成本高昂，咨询师很少能获得及时的结构化反馈。我们提出了一个端到端的流水线，将专家督导知识蒸馏为一个可自动化、可本地部署的反馈系统。通过与资深督导达成专家共识，我们开发了一个五模块框架，涵盖完整的督导链条，包括解读阻抗、锚定优势、指出反治疗性操作、修订原则以及建模替代性回应。我们构建了ResistanceFeedback数据集：包含10,100条咨询师针对真实阻抗场景的回应，其中5,010条带有专家标注评分（Cohen's κ = 0.76）以及经双重审核的五模块反馈。通过持续预训练与多任务学习对开源14B模型进行微调，取得了67.4%的准确率和61.7的macro-F1，超越了最强的（基线模型）……（摘要原文在此处截断）

    arXiv:2612.13159v1 Announce Type: new  Abstract: Skillfully responding to client resistance is essential for psychotherapy, yet counselors rarely receive timely structured feedback because traditional supervision is scarce and costly. We present an end-to-end pipeline that distills expert supervisory knowledge into an automated, locally deployable feedback system. Through expert consensus with senior supervisors, we develop a five-module framework capturing the full supervisory chain, including interpreting resistance, anchoring strengths, pinpointing counter-therapeutic moves, revising principles, and modeling alternative responses. We construct \textsc{ResistanceFeedback}: 10,100 counselor responses to real resistance scenarios, with 5,010 expert-annotated ratings (Cohen's $\kappa = 0.76$) and dual-reviewed five-module feedback. Fine-tuning an open-source 14B model with continual pre-training and multi-task learning yields 67.4\% accuracy and 61.7 macro-F1, outperforming the stronges
    
[^62]: 审计重放偏好对语言智能体工具路由的价值

    Auditing the Value of Replay Preferences for Tool Routing in Language Agents

    [https://arxiv.org/abs/2612.13153](https://arxiv.org/abs/2612.13153)

    本文提出一种审计方法，仅凭每个请求的一次随机调用和最终结果即可估计重放偏好对语言智能体工具路由的价值，并刻画了摘要想精确保留全历史信息所需的充分必要条件及最优采样概率。

    

    重放可以比较两个路由器所提议的工具调用，而语言智能体只能观察到它实际执行的那个调用的真实结果。即使重放在总体上能正确地对路由器排序，遵循重放仍可能降低任务成功率。我们仅凭每个请求的一次随机调用和一个最终结果，估计相对于均匀随机选择或任一固定路由器的收益。对于我们的估计量，当且仅当摘要在重放与基线对各调用赋予不同概率之处能够识别出对应的无序对时，该摘要才能精确保留全历史精度。此时，智能体可以从该无序对中均匀采样，而审计者可以在事后恢复出路由偏好。对于其他摘要，我们推导了最优的采样概率。在确定性摘要以及有限请求类型频率已知的条件下，我们还进一步在固定设计与正则无偏估计量范围内最小化了最坏情况方差。我们以相同比例对存档的工具菜单进行掩码处理，并在……上损失了精度（原文摘要在此处截断）。

    arXiv:2612.13153v1 Announce Type: cross  Abstract: Replay can compare the tool calls that two routers propose, whereas a language agent observes a live outcome only for the call it executes. Following replay can reduce task success even when it ranks the routers correctly overall. We estimate the gain over uniform choice or either fixed router from one randomized call and one terminal outcome per request. For our estimator, a summary preserves full-history precision exactly when it identifies the unordered pair wherever replay and the baseline assign different probabilities to the calls. The agent can then sample uniformly from the pair and the auditor can recover the preference later. We derive the optimal sampling probabilities for other summaries. With a deterministic summary and known frequencies for finitely many request types, we also minimize worst-case variance over fixed designs and regular unbiased estimators. We masked archived tool menus at equal rates and lost precision on
    
[^63]: HAT-GPT-S：一种面向层次化交易序列的结构感知基础模型

    HAT-GPT-S: A Structurally-Aware Foundation Model for Hierarchical Transaction Sequences

    [https://arxiv.org/abs/2612.13142](https://arxiv.org/abs/2612.13142)

    提出HAT-GPT-S基础模型，沿数据层级结构组合Transformer（因果编码器学习局部时间模式、双向编码器聚合实体级表示），通过数值化金额建模保持可加性，并借助分层分位数目标实现各层级预测的内在一致性。

    

    我们介绍了HAT-GPT-S，一个面向层次结构化序列的基础模型，并在支付交易数据上进行了验证：这类交易历史在多个层级上具有内在结构，却通常被建模为扁平序列。HAT-GPT-S沿着数据组织的层级以层次化方式组合Transformer：因果编码器在按类别属性分组的交易内部局部学习时间模式，双向编码器则将其聚合为更高层级的、覆盖整个实体的表示。金额以数值方式建模而非离散化，从而在各层级之间保持可加性；同时在组级别和聚合级别采用分位数目标，使组预测在每个分位数水平上收敛为一致的场景，而无需依赖事后协调来保证一致性。我们在两种应用情景下评估了五个真实世界的下游任务：现金流预测、消费活动预测和趋势检测等（摘要原文在此处截断）。

    arXiv:2612.13142v1 Announce Type: cross  Abstract: We introduce HAT-GPT-S, a foundation model for hierarchically structured sequences, demonstrated on payment transaction data: histories with inherent structure across multiple levels, yet typically modeled as flat sequences. HAT-GPT-S composes Transformers hierarchically along the levels of data organization: a causal encoder learns temporal patterns locally within transactions grouped by categorical attributes, and a bidirectional encoder aggregates them into higher-level, entity-wide representations. Amounts are modeled numerically rather than discretized, preserving additivity across hierarchy levels, and a quantile objective at the group and aggregate levels trains the group forecasts toward one consistent scenario per quantile level, rather than leaving consistency to post-hoc reconciliation. We evaluate five real-world downstream tasks in two regimes: cashflow forecasting, spending-activity prediction, and trend detection are rea
    
[^64]: ReHedge：面向不平衡漂移数据流上经审计标注预算的主动学习的重放增强Hedge方法

    ReHedge: Replay-Enhanced Hedge for Active Learning Under Audited Annotation Budgets on Imbalanced Drifting Streams

    [https://arxiv.org/abs/2612.13138](https://arxiv.org/abs/2612.13138)

    ReHedge通过在严格的预quential循环中耦合多深度Hedge预测器适应、令牌门控的预算结算、有界的类平衡重放更新以及基于逆倾向得分的标签获取策略，解决了不平衡漂移数据流在线主动学习中被选标签类别构成偏差和实际标注量偏离名义预算的双重问题。

    

    在不平衡且漂移的数据流上进行在线主动学习，需要从其自主选择获得的稀缺监督信息中进行适应。选择性获取的标签可能无法反映数据流的类别构成，而实际标注数量也可能偏离名义预算。前者扭曲了学习器所适应的对象，后者则使相同的名义预算掩盖了不平等的标签使用。我们提出了ReHedge，这是一种重放增强的Hedge系统，它将预测器适应、预算结算与标签获取耦合在一个严格的预quential循环中。具体而言，其多深度Hedge学习器聚合附加在连续网络深度处的分类器，并为每个购买的标签执行一次有界的、类别平衡的重放更新。基于令牌门控的结算机制对初始化进行收费，并在每条样本路径上将实际标签使用量控制在目标的一标签范围内。一种互补的获取规则利用候选层面的逆倾向得分来追踪累积类别构成

    arXiv:2612.13138v1 Announce Type: new  Abstract: Online active learning on imbalanced and drifting streams needs to adapt from scarce supervision that it selects itself. Selectively acquired labels may not reflect the stream's class composition, and realized annotation counts can deviate from nominal budgets. The first distorts what the learner adapts to, and the second lets equal nominal budgets hide unequal label use. We present ReHedge, a replay-enhanced Hedge system that couples predictor adaptation, budget settlement, and label acquisition in one strict prequential loop. Specifically, its multi-depth Hedge learner aggregates classifiers attached at successive network depths and performs one bounded, class-balanced replay update per purchased label. Token-gated settlement charges initialization and keeps realized label use within one label of the target on every sample path. A complementary acquisition rule tracks cumulative class composition with candidate-level inverse propensity
    
[^65]: 面向少回合四足运动适应的执行约束动作分块学习

    Execution-Constrained Action-Chunk Learning for Few-Episode Quadruped Locomotion Adaptation

    [https://arxiv.org/abs/2612.13137](https://arxiv.org/abs/2612.13137)

    提出了执行约束的动作分块学习框架（EC-Chunk接口与EC-SCAC离策略学习器），使四足机器人能在仅4-12个回合内安全适应未建模地形与负载变化，同时保持第0代行为等价、执行归因一致性与可审计性。

    

    冻结（固定）的四足运动控制栈在未建模地形或负载不匹配的情况下，会在局部接触阶段失效。通过扁平的残差强化学习（RL）在4-12个回合内对其进行现场适应，会扰动第0代（Generation-0）行为、触发执行器的速率限制，并在运行时安全过滤下破坏执行归因的一致性与可审计性。我们将该问题分为两层：共享的EC-Chunk接口提供了控制器特定的事件对齐动作拓扑、半马尔可夫经过时间折扣、零残差的Generation-0等价性、物理盒与因果速率/安全投影，以及一个五阶段的控制器消费见证链；在此之上，EC-SCAC是一个结构化的离策略学习器，作为完整的学习包与扁平TD3以及一个在线策略近端学习器（Online-Chunk-PPO）进行比较。在Isaac Sim中模拟的宇树Unitree AS2上，EC-SCAC使神经策略能够跨物理求解器和5.5 kg负载进行适应。

    arXiv:2612.13137v1 Announce Type: cross  Abstract: Frozen quadruped locomotion stacks fail at localized contact phases under unmodeled terrain or payload mismatch. Adapting them on-site within 4-12 episodes via flat residual reinforcement learning (RL) perturbs Generation-0 behavior, triggers actuator slew limits, and breaks execution-attribution consistency and auditability under runtime safety filtering. We separate this problem into two layers. The shared EC-Chunk interface provides controller-specific event-aligned action topologies, semi-Markov elapsed-time discounting, zero-residual Generation-0 equivalence, physical-box and causal slew/safety projection, and a five-stage controller-consumption witness chain. Atop it, EC-SCAC is a structured off-policy learner, compared as complete learning packages against flat TD3 and an on-policy proximal learner (Online-Chunk-PPO). On a simulated Unitree AS2 in Isaac Sim, EC-SCAC adapts a neural policy across physics solvers and a 5.5 kg load
    
[^66]: 学习哪些错误重要：面向混合整数规划的拓扑与修复感知神经大邻域搜索

    Learning Which Mistakes Matter: Topology- and Repair-Aware Neural Large Neighborhood Search for Mixed-Integer Programming

    [https://arxiv.org/abs/2612.13129](https://arxiv.org/abs/2612.13129)

    该论文提出TRAIL-LNS框架，通过引入基于持续同调的可学习拓扑描述子来捕捉变量-约束图的长程结构，并结合修复感知分数衡量变量选择错误的不同修复代价，从而改进混合整数规划中的神经大邻域搜索破坏策略。

    

    大邻域搜索（LNS）通过解固定二进制变量并修复由此产生的子问题来改进混合整数规划（MIP）的解。神经LNS方法从求解器轨迹中学习这种破坏策略，但通常依赖于有界跳数的图神经网络（GNN）和统一的模仿损失，忽视了全局图依赖关系以及变量选择错误所带来的不平等的修复后果。因此，我们提出了TRAIL-LNS，一个面向LNS的拓扑与修复感知模仿学习框架。TRAIL-LNS通过从变量-约束图中导出的可学习、变量级持续同调描述子来补充局部GNN消息传递，使破坏策略能够捕捉超出有界跳数聚合范围的长程连接性和连通分量合并模式。它还进一步学习修复感知分数，用于量化将每个候选二进制变量从其当前值改变时引起的结构收紧。

    arXiv:2612.13129v1 Announce Type: new  Abstract: Large Neighborhood Search (LNS) improves mixed-integer programming (MIP) solutions by unfixing binary variables and repairing the induced subproblem. Neural LNS methods learn this destroy policy from solver trajectories, but typically rely on bounded-hop graph neural networks (GNNs) and uniform imitation losses, overlooking global graph dependencies and the unequal repair consequences of variable-selection errors. Thus, we propose TRAIL-LNS, a Topology- and Repair-Aware Imitation Learning framework for LNS. TRAIL-LNS complements local GNN message passing with learnable, variable-level persistent-homology descriptors derived from the variable--constraint graph, enabling the destroy policy to capture long-range connectivity and component-merging patterns beyond bounded-hop aggregation. It further learns repair-aware scores that quantify the structural tightening caused by changing each candidate binary variable from its incumbent value. Th
    
[^67]: 基于统一语料库与评估体系的细菌基因组语言模型规模化研究

    Scaling Genomic Language Modeling with Unified Corpus and Evaluation in Bacteria

    [https://arxiv.org/abs/2612.13125](https://arxiv.org/abs/2612.13125)

    该论文构建了迄今规模最大的细菌基因组语言模型训练资源 BacCorpus（涵盖200亿条蛋白质序列、620万个基因组）和跨尺度综合评估基准 BacBench，并训练出 BacLM 模型，填补了细菌基因组学领域大规模预训练与评估资源的空白。

    

    基因组语言建模的进展依赖于既多样又全面的预训练资源，以及能够从基因到全基因组等多个生物学尺度评估模型的基准测试。这一需求在细菌领域尤为迫切，因为细菌数量极其庞大、种类极为丰富，并且对人类健康、生态学和生物技术至关重要。然而，用于细菌基因组学大规模预训练与评估的资源仍然有限，现有框架主要集中于真核生物场景。在此，我们推出了 BacCorpus——一个用于训练基因组语言模型的基因组级资源，包含来自620万个基因组、涵盖超过15万个物种的200亿条蛋白质序列（其中46亿条为独特序列），以及 BacBench——一个涵盖10个数据集和5个任务、横跨基因级、系统级和基因组级任务的综合性基准。我们在 BacBench 上评估了多种多样的基因组语言模型，并额外开发了 BacLM，一个3.5亿参数的模型。

    arXiv:2612.13125v1 Announce Type: cross  Abstract: Progress in genomic language modeling depends on pretraining resources that are both diverse and comprehensive, as well as benchmarks that evaluate models across biological scales from genes to whole genomes. This need is especially acute in bacteria, which are extremely abundant, diverse, and central to human health, ecology, and biotechnology. Yet resources for large-scale pretraining and evaluation in bacterial genomics remain limited, with existing frameworks focusing largely on eukaryotic settings. Here, we introduce \textbf{BacCorpus}, a genome-level resource for training genomic LMs comprising 20B proteins, including 4.6B unique sequences, from 6.2M genomes spanning more than $150,000$ species, and \textbf{BacBench}, a comprehensive benchmark spanning 10 datasets and 5 tasks across gene-, system-, and genome-level tasks. We evaluate a diverse suite of genomic LMs on BacBench and additionally develop BacLM, a 350M-parameter model
    
[^68]: 噪声特征作为随机森林中的正则化机制：树复杂度与MDI的总体层面分析

    Noise Features as a Regularization Mechanism in Random Forests: A Population Analysis of Tree Complexity and MDI

    [https://arxiv.org/abs/2612.13104](https://arxiv.org/abs/2612.13104)

    本文从理论上证明了向随机森林中添加噪声特征可通过降低树复杂度而起到隐式正则化作用，并分析了这种噪声特征对变量重要性度量MDI的影响。

    

    近期的实证研究表明，当随机森林在加入了独立噪声变量的特征集上进行训练时，其预测性能会有所提升。本文在假设数据分布服从线性回归模型的前提下，对Breiman随机森林的总体版本对这一看似矛盾的现象进行了理论分析。我们通过添加噪声特征时所产生的隐式正则化效应，并结合随机森林内部的初始特征子采样机制，解释了这种性能提升的原因。首先，我们证明了当向输入中添加噪声特征时，随机森林的树复杂度会下降，从而严格地确立了这一正则化现象。其次，我们研究了平均不纯度减少量（MDI），这是一种著名的基于树的变量重要性度量方法，它对应于随机森林所解释的方差。我们证明了在某些极端情况下，MDI的……

    arXiv:2612.13104v1 Announce Type: cross  Abstract: Recent works have empirically shown improved predictive performance when random forests are trained on feature sets augmented with independent noise variables. In this paper, we provide a theoretical analysis of this paradoxical phenomenon for the population version of Breiman's random forest, assuming that the data distribution follows a linear regression model. We explain the improved performance via the implicit regularization at work when adding noise features, in conjunction with the initial feature subsampling mechanism inside random forests. First, we prove that tree complexity decreases in random forests when input noise features are added to the input, thus establishing rigorously a regularization phenomenon. Second, we study the Mean Decrease in Impurity (MDI), a well-known tree-based variable importance measure, which corresponds to the variance explained by random forests. We prove that in some extreme cases, the MDI of the
    
[^69]: 面向轻量级signSGD联邦学习的端到端安全聚合

    End-to-End Secure Aggregation for Lightweight signSGD Federated Learning

    [https://arxiv.org/abs/2612.13095](https://arxiv.org/abs/2612.13095)

    该论文提出了面向signSGD联邦学习的端到端安全聚合框架，以信息论安全的方式直接评估非线性多数投票多项式，仅暴露最终聚合符号、隐藏所有中间值，并借助基于MDS码的解码在用户掉线与份额损坏情况下精确恢复结果，同时通过分层安全乘法架构实现单轮在线执行。

    

    基于符号的联邦学习（FL）将上行通信量降至每参数一比特，但直接传输原始符号仍会泄露敏感信息。我们研究了signSGD的安全聚合问题，其目标评估函数是非线性的多数投票（MV）多项式，而非线性求和。我们提出了一种端到端框架，直接评估多数投票多项式，仅揭示最终聚合后的符号，同时隐藏所有中间值。在诚实多数假设下，该框架可针对半诚实敌手提供信息论级隐私保证。此外，通过利用基于MDS码的解码技术，该框架能在设定的解码阈值内同时应对用户掉线与份额被篡改的情况，确保多数投票结果的精确恢复。我们还提出了一种分层安全乘法架构，使所提设计能够实现单轮在线执行，并在离线与在线计算之间提供可调节的权衡。

    arXiv:2612.13095v1 Announce Type: new  Abstract: Sign-based federated learning (FL) reduces uplink communication to one bit per parameter, but raw sign transmission still leaks sensitive information. We study secure aggregation for signSGD, where the target evaluation function is a nonlinear majority-vote (MV) polynomial rather than a linear sum. We propose an end-to-end framework that directly evaluates the MV polynomial, revealing only the final aggregated sign while hiding all intermediate values. Under an honest-majority assumption, the framework guarantees information-theoretic privacy against semi-honest adversaries. Moreover, by leveraging MDS-code-based decoding, it ensures exact recovery of the MV result under simultaneous user dropouts and corrupted share submissions within the designed decoding threshold. We also propose a hierarchical secure multiplication architecture, such that the proposed design enables single-round online execution with a tunable trade-off between offl
    
[^70]: 有限精度下并行残差Transformer的参数恢复：针对Pythia-14M的攻击

    Parameter Recovery of Parallel-Residual Transformers under Finite Precision: Attack on Pythia-14M

    [https://arxiv.org/abs/2612.13092](https://arxiv.org/abs/2612.13092)

    该论文首次在标准32位精度下实现了对真实预训练Transformer模型Pythia-14M完整骨干网络的黑盒参数恢复攻击，无需真值泄漏即可通过低阶代数与多尺度精化方法恢复全部6层结构。

    

    现有的针对多层Transformer的黑盒参数提取攻击需要64至128位的目标算术精度，而已发表的多层残差解耦攻击仅评估了简化且随机初始化的模型。将目标推理降低到真实预训练语言模型的标准32位（FP32）精度会引入严重的舍入噪声、深层堆叠导致的病态条件，以及破坏先前探测方法的训练权重病态问题。聚焦于低精度推理、真实预训练权重和完整Transformer骨干网络的恢复，我们首次在原生32位精度下实现了对真实预训练Transformer骨干网络的完整黑盒参数恢复。针对具有零真值泄漏的并行残差GPT-NeoX/Pythia系列模型，我们的低阶代数与多尺度精化框架恢复了未经修改的EleutherAI/pythia-14m的完整6层骨干网络，并将32位合成提取扩展至……

    arXiv:2612.13092v1 Announce Type: cross  Abstract: Existing black-box parameter-extraction attacks on multilayer Transformers require 64-to-128-bit target arithmetic, and published multilayer residual-decoupling attacks evaluate only simplified, randomly initialized models. Lowering target inference to standard 32-bit (FP32) precision on a real pretrained language model introduces severe rounding noise, deep-stack ill-conditioning, and trained weight pathologies that break prior probing methods. Focusing on low-precision inference, real pretrained weights, and complete Transformer backbone recovery, we present the first complete black-box parameter recovery of a real pretrained Transformer backbone in native 32-bit precision. Targeting the parallel-residual GPT-NeoX / Pythia family with zero ground-truth leakage, our low-order algebraic and multi-scale refinement framework recovers the complete 6-layer backbone of unmodified EleutherAI/pythia-14m and scales 32-bit synthetic extraction 
    
[^71]: 面向早期车辆设计中行人头部保护CAE的“假绿色”感知AI分诊方法

    False-Green-Aware AI Triage for Pedestrian Head-Protection CAE in Early Vehicle Design

    [https://arxiv.org/abs/2612.13080](https://arxiv.org/abs/2612.13080)

    该论文提出一种“假绿色”感知的AI分诊代理模型，用于在详细CAE分析之前对行人头部保护风险点进行保守的优先级排序，并揭示了一个关键方法论发现：平均HIC误差（MAE）在模型选择中可能误导决策——MAE更低的模型反而多产生了51%的假绿色（漏报）点。

    

    行人头部保护是车辆引擎盖设计中一项安全攸关的任务：在将稀缺的CAE资源投入到详细的头部碰撞分析之前，工程师需要尽早了解头部伤害准则（HIC）值的空间分布情况。我们研究了一种用于早期车辆设计的CAE前分诊代理模型，该研究基于来自单一汽车制造商22款车型的匿名真实开发数据，并采用整车级留一法进行验证。该代理模型并不被视为最终CAE分析或认证的替代品；相反，我们评估的是其部署阶段的输出能否以保守的方式对需要额外审查的点进行优先级排序。我们将“绿色”定义为HIC < 650，并将“假绿色”点——即被预测为绿色但实际为非绿色的点——作为主要优化目标。我们的核心方法论发现是，平均HIC误差在模型选择中可能并不保守：在我们的补丁基线对比实验中，MAE较低的模型反而多产生了51%的假绿色点。我们比较了ima...（原文在此处截断）

    arXiv:2612.13080v1 Announce Type: new  Abstract: Pedestrian head protection for vehicle hoods is a safety-critical design task: before allocating scarce CAE resources to detailed head-impact analysis, engineers need an early view of the spatial distribution of Head Injury Criterion (HIC) values. We study a pre-CAE triage surrogate for early vehicle design using anonymized real development data from 22 vehicles of a single OEM and vehicle-level leave-one-out validation. The surrogate is not treated as a replacement for final CAE or certification; instead, we evaluate whether its deployment-time outputs can conservatively prioritize points for additional review. We define Green as HIC < 650 and make false-green points - predicted Green points that are truly non-Green - a primary target. Our central methodological finding is that average HIC error can be non-conservative for model selection: in our patch-baseline comparison, a lower-MAE model produced 51% more false greens. We compare ima
    
[^72]: 形状参数对t分布协方差矩阵极大似然估计的影响

    Impact of the shape parameter on the maximum likelihood estimator of the covariance matrix for the $t$- distributions

    [https://arxiv.org/abs/2612.13076](https://arxiv.org/abs/2612.13076)

    针对形状参数未知的矩阵变量t分布协方差矩阵MLE问题，提出代入策略，用Fisher信息度量距离显式刻画形状参数误设导致的渐近估计误差并给出上界，同时设计了三种估计形状参数的高效方法。

    

    本文研究了定义在 $\mathbb{R}^{p\times n}$ 上的矩阵变量中心化 t 分布协方差矩阵的极大似然估计（MLE），该分布是一种椭圆模型，其形状参数控制尾部重尾的程度。本文的核心贡献在于处理形状参数未知的情形。我们没有对协方差矩阵和形状参数进行联合估计，而是提出了一种代入策略。为论证这一策略，我们研究了协方差矩阵 MLE 作为任意输入形状参数的函数时的行为。使用错误设定的形状参数所产生的渐近估计误差通过 Fisher 信息度量距离得到显式刻画，并推导出其上界。作为第二项贡献，我们设计了三种高效估计形状参数的方法，其中包括两种迭代算法，并为其提供了收敛性的理论保证。

    arXiv:2612.13076v1 Announce Type: cross  Abstract: This paper investigates the maximum likelihood estimation (MLE) of the covariance matrix for the matrix-variate centered $t$- distribution over $\mathbb{R}^{p\times n}$, an elliptical model with a shape parameter controlling the heaviness of its tails. The central contribution deals with the scenario where the shape parameter is unknown. Instead of performing joint estimation of the covariance matrix and the shape parameter, we propose a plug-in strategy. To justify this strategy, we study the behavior of the covariance MLE as a function of an arbitrary input shape parameter. The asymptotic estimation error incurred by using a misspecified shape parameter is explicitly characterized using the Fisher Information Metric distance, and an upper bound is derived. As a second contribution, we design three efficient methods to estimate the shape parameter, including two iterative algorithms, for which we provide theoretical guarantees of conv
    
[^73]: 重要性矩阵控制与llama.cpp中被遗忘行为的恢复

    Importance-Matrix Control and the Recovery of Unlearned Behavior in llama.cpp

    [https://arxiv.org/abs/2612.13071](https://arxiv.org/abs/2612.13071)

    研究发现llama.cpp量化所依赖的“重要性矩阵”可被第三方打包者操纵：即使从未接触过遗忘数据，攻击者也能利用公开问答对的梯度搜索出特定矩阵，从而在量化副本中恢复已被机器遗忘的行为，且没有任何常规校准文本（包括遗忘集本身）能天然产生这种矩阵。

    

    arXiv:2612.13071v1 公告类型：cross 摘要：在已发布模型上执行的机器遗忘，在人们实际运行的量化副本中可能会失去相当大一部分效果。遗忘效果通常是在全精度发布版本上评估的，然而许多用户运行的却是由第三方（打包者）构建的量化副本。我们证明，打包者无需更改已发布的权重或量化器本身，就能造成这种遗忘效果的损失。在llama.cpp中，量化需要一个额外的输入——重要性矩阵，它决定精度分配的位置；量化文件以它命名，但并不记录其内容。在九个分别采用三种方法在TOFU数据集上进行遗忘的Llama-3.2-1B模型上，一个从未见过遗忘数据的攻击者，通过在关于其他TOFU作者的公开问答对上计算梯度来搜索重要性矩阵。由于重要性值必须为正数，攻击者无法直接设定舍入方向，而只能在各种舍入模式中进行挑选。所有测试过的校准文本——包括遗忘集本身——都无法产生这样的矩阵。在Q4_K_M量化精度下……

    arXiv:2612.13071v1 Announce Type: cross  Abstract: Machine unlearning that holds on a released model can lose a substantial part of its effect in the quantized copies people actually run. Unlearning is evaluated on the full-precision release, yet many users run a quantized copy built by a third party, the packager. We show the packager can cause this loss without changing the released weights or the quantizer. In llama.cpp, quantization takes an extra input, the importance matrix, which decides where precision is spent and which the quantized file names but does not record. On nine Llama-3.2-1B models unlearned on TOFU with three methods, an attacker that never sees the forgotten data searches for a matrix using gradients on public question-answer pairs about other TOFU authors. Because importance values are positive, it cannot set rounding directions itself, only pick among rounding patterns. No calibration text tested, the forget set included, produces such a matrix. At Q4_K_M its fi
    
[^74]: 时序因果可观测性：将持久因果状态与感知访问分离

    Temporal Causal Observability: Separating Persistent Causal State from Perceptual Access

    [https://arxiv.org/abs/2612.13053](https://arxiv.org/abs/2612.13053)

    该论文提出“时序因果可观测性”（TCO）框架，将持久的因果状态演化与随时间变化的感知访问分离开来，证明了单帧观测无法识别感知访问的可识别性边界，并提出RME方法来应对感知访问变化导致的表征学习失效问题。

    

    时序因果表征学习（CRL）能够恢复潜在因果因子及其动态，但当感知访问随时间变化时仍然可能失败：观测的变化并不必然意味着潜在因果状态发生了变化。我们将这一区分形式化为“时序因果可观测性”（TCO），把因果状态演化与随时间变化的逐因子感知访问分离开来，并研究了在保持因果轨迹的同时改变感知访问的受控干预。我们确立了一个可识别性边界：当不可访问的因子被来自其条件分布的样本替换时，感知访问无法从单帧中被识别。在条件正交性条件下，同步参考证据可以在不观测真实状态的情况下评估某一固定修正的预期收益，但无法确定该修正应在何时应用。这启发了“状态域边缘化消除”（RME）方法，该方法维护……（原文摘要在此处被截断）

    arXiv:2612.13053v1 Announce Type: cross  Abstract: Temporal causal representation learning (CRL) can recover latent causal factors and their dynamics, yet still fail when perceptual access changes over time: a change in observation need not imply a change in the underlying causal state. We formalize this distinction as Temporal Causal Observability (TCO), separating causal-state evolution from time-varying factor-wise perceptual access, and study controlled interventions that alter access while preserving the causal trajectory. We establish an identifiability boundary: when inaccessible factors are replaced by samples from their conditional distributions, access cannot be identified from a single frame. Under conditional orthogonality, synchronized reference evidence can evaluate the expected benefit of a fixed correction without observing the true state, but does not determine when that correction should be applied. This motivates Regime-Marginalized Elimination (RME), which maintains
    
[^75]: 超越插补：重新思考缺失数据下的矩阵乘法

    Beyond Imputation: Rethinking Matrix Multiplication under Missing Data

    [https://arxiv.org/abs/2612.13042](https://arxiv.org/abs/2612.13042)

    该论文提出缺失感知矩阵乘法（M3），无需先插补缺失数据，而是通过在每个坐标处对观测到的因子进行条件化直接估计矩阵乘积，在四种观测模式下均具有闭式解、O(rds) 计算复杂度，并在与15个基线方法的对比实验中表现优异。

    

    当矩阵乘积的任一操作数不完整时，估计两个操作数的缺失条目是恢复乘积的一种方式。我们提出了缺失感知矩阵乘法，它通过将每个乘性贡献条件化于该坐标处观测到的因子，直接估计实际实现的乘积。一个配对局部的高斯工作模型为所有四种观测模式提供了闭式解。边际矩使用相关行或列中所有已观测的条目，而跨因子协方差则从二者的重叠部分估计并进行收缩以保证稳定性。所得到的即插即用算子对于 rd×ds 规模的乘积具有 O(rds) 的计算复杂度。我们将预言机刻画为在给定观测行-列对条件下的最小均方误差估计器，并量化了其通过利用观测值进行条件化所获得的增益。大量实验将 M3 与 15 个基于插补及面向特定任务的基线方法在直接乘积等场景下进行了比较……

    arXiv:2612.13042v1 Announce Type: new  Abstract: When either operand of a matrix product is incomplete, estimating the missing entries of both operands is one way to recover the product. We introduce Missing-aware Matrix Multiplication (M3), which estimates the realized product directly by conditioning each multiplicative contribution on the factors observed at that coordinate. A pair-local Gaussian working model gives closed forms for all four observation patterns. Marginal moments use all observed entries of the relevant row or column, while cross-factor covariance is estimated from their overlap and shrunk for stability. The resulting plug-in operator has O(rds) computational complexity for an rd by ds product. We characterize the oracle as the minimum mean-squared error estimator given the observed row-column pair and quantify its gain from conditioning on observed values. Extensive experiments compare M3 with 15 imputation-based and task-specific baselines across direct multiplica
    
[^76]: 无需训练的薛定谔桥数据生成：收敛性分析

    Training-free Schr\{"o}dinger bridge data generation: A convergence analysis

    [https://arxiv.org/abs/2612.13033](https://arxiv.org/abs/2612.13033)

    本文证明了一种无需训练的薛定谔–弗尔默采样器的收敛性，通过高斯混合正则化与基于Girsanov的相对熵论证，在温和条件下获得量化统计误差、正则化误差与时间离散化误差的显式Wasserstein误差界。

    

    我们证明了一种无需训练的薛定谔–弗尔默（Schrödinger–Föllmer）采样器的收敛性，该采样器仅利用一个固定数据集即可从未知目标分布中生成样本。该分析面临两大挑战：目标分布与高斯分布的密度之比可能不会远离零，且在整个欧拉格式中重复使用同一数据会在经验漂移与数值轨迹之间引入依赖性。我们通过高斯混合正则化和基于Girsanov的相对熵论证来克服这些困难。在利普希茨正则性和高斯尾部密度界的条件下，无需要求紧支撑或一致正的密度比，我们推导出了显式的Wasserstein误差界，用以量化统计误差、正则化误差和时间离散化误差。我们的结果为固定正则化下的总体动力学建立了一阶欧拉收敛性，并给出了逼近原始目标分布的收敛速率。

    arXiv:2612.13033v1 Announce Type: cross  Abstract: We prove convergence of a training-free Schr\"{o}dinger--F\"{o}llmer sampler that generates samples from an unknown target distribution using only a fixed dataset. The analysis faces two major challenges: the target-to-Gaussian density ratio may not be bounded away from zero, and reusing the same data throughout the Euler scheme introduces dependence between the empirical drift and the numerical trajectories. We address these difficulties through Gaussian-mixture regularization and Girsanov-based relative-entropy arguments. Under Lipschitz regularity and a Gaussian-tail density bound, without requiring compact support or a uniformly positive density ratio, we derive explicit Wasserstein error bounds that quantify the statistical, regularization, and time-discretization errors. Our results establish first-order Euler convergence for the population dynamics with fixed regularization and provide convergence rates to the original target di
    
[^77]: 基于无矩阵神经格林算子（NGO）的两级预条件方法

    Two-level preconditioning with Matrix-free NGOs

    [https://arxiv.org/abs/2612.13032](https://arxiv.org/abs/2612.13032)

    本文提出了一种计算更高效且可限制为对称或正定的神经格林算子（NGO）预条件子，用于离散线性偏微分方程，其训练过程无需求解任何偏微分方程，且性能可与标准数值方法竞争。

    

    这项工作考虑使用神经算子作为离散化线性偏微分方程的预条件子。我们提出了一种基于神经格林算子（NGO）的神经算子架构，但其在计算上更加高效。该算子架构可以被限制为对称的、正定的或两者兼有，从而能够在对这些性质有要求的预条件Krylov方法中有效使用。这些神经算子采用一种基于制造解方法的训练策略进行训练，该策略在生成训练数据时不需要求解任何偏微分方程。结果表明，所得到的基于神经算子的预条件子与标准数值方法相比具有竞争力。

    arXiv:2612.13032v1 Announce Type: cross  Abstract: This work considers the use of neural operators as preconditioners for discretised linear partial differential equations. We present a neural operator architecture that is based on the Neural Green's Operator (NGO), but is computationally more efficient. The operator architecture can be restricted to be symmetric, positive-definite, or both, allowing for effective use in preconditioned Krylov methods that place such requirements on the preconditioner. The neural operators are trained using a training strategy based on the method of manufactured solutions, which does not require solving any PDE as part of the training data generation. The resulting neural-operator-based preconditioners are found to be competitive with standard numerical methods.
    
[^78]: 面向高维多变量预测的原生稀疏时间注意力

    Native Sparse Time Attention for High-Dimensional Multivariate Forecasting

    [https://arxiv.org/abs/2612.13030](https://arxiv.org/abs/2612.13030)

    提出原生稀疏时间注意力机制，在固定稀疏预算下随通道数线性扩展，实现高维多变量时间序列预测中的细粒度跨通道交互，并提供可调节的精度-计算权衡以支持更长上下文。

    

    将基于注意力的预测模型扩展到高维多变量时间序列时，往往需要以牺牲跨通道交互为代价。许多现有的高效架构通过将通信限制在压缩表示上，或完全移除多变量交互，来避免密集注意力的二次方计算开销。我们提出了原生稀疏时间注意力，它在固定稀疏度预算下能够实现细粒度的交互，同时随通道数量呈线性扩展。这种高效性揭示了一条可调节的精度-计算权衡前沿，并支持更长的上下文，从而在内存受限的条件下提升预测性能。

    arXiv:2612.13030v1 Announce Type: cross  Abstract: Scaling attention-based forecasting models to high-dimensional multivariate time series often comes at the cost of cross-channel interactions. Many existing efficient architectures avoid the quadratic cost of dense attention by restricting communication to compressed representations or removing multivariate interactions altogether. We introduce Native Sparse Time Attention, which enables fine-grained interactions while scaling linearly in the number of channels for fixed sparsity budgets. This efficiency exposes a tunable accuracy-compute frontier and enables longer contexts, which can improve forecasting performance under memory constraints.
    
[^79]: 通过学习上下文相关的行走速度动态来改进人类行进时间预测

    Improving Human Traversal-Time Prediction by Learning Context-Dependent Walking Speed Dynamics

    [https://arxiv.org/abs/2612.13013](https://arxiv.org/abs/2612.13013)

    该论文在混合式人类行进框架中引入一种从近期行进上下文学习预测偏好行走速度的机制，使模型能根据累积消耗与恢复动态调整步速，在1,616条GPS徒步轨迹上显著改进了徒步行进时间的预测。

    

    可靠地估计徒步行进时间对于行动规划、疲劳缓解以及时间紧迫的野外活动至关重要，然而现有主流方法通常强调环境特征，却忽视了长时间运动过程中人类表现的变化。本文在混合式人类行进框架（该框架同时建模地形相关的代谢成本与内部能量储备动态）的基础上，引入了一种从近期行进上下文中预测偏好行走速度的学习机制。所得模型能够根据累积的消耗与恢复情况连续调整步速节奏，同时保持基于物理规律的时间行为。我们在1,616条公开的GPS轨迹徒步记录上评估了所提出的方法，并与广泛使用的环境驱动徒步时间公式以及恒定步速的混合基线进行了比较。结果表明，学习到的偏好速度增强显著提升了……

    arXiv:2612.13013v1 Announce Type: new  Abstract: Reliable estimation of hiking traversal time is essential for operational planning, fatigue mitigation, and time-critical field activities, yet prevailing methods typically emphasize environmental characteristics while overlooking changes in human performance over extended movement. This paper builds upon a hybrid human traversal framework that models both terrain dependent metabolic cost and internal energy-reserve dynamics by introducing a learned mechanism for predicting preferred walking speed from recent traversal context. The resulting model adjusts pacing continuously in response to accumulated exertion and recovery while preserving physically grounded timing behavior. We evaluate the proposed approach on 1,616 publicly available GPS-tracked hikes and compare it against widely used environment-driven hiking-time formulations and a constant-pace hybrid baseline. Results show that the learned preferred-speed augmentation substantial
    
[^80]: 通过涌现声誉与后果推理学习合作

    Learning to Cooperate with Emergent Reputation and Consequence Reasoning

    [https://arxiv.org/abs/2612.12999](https://arxiv.org/abs/2612.12999)

    提出LERC框架，使智能体能够从交互经验中涌现式地学习声誉评估规则与行为策略，并通过后果感知推理捕捉行为与社会评价之间的反馈关系，从而摆脱对预设声誉规范的依赖，在更现实的场景中学习合作。

    

    间接互惠为合作提供了理论基础，即个体通过建立声誉来影响未来的互动。近期研究将强化学习与声誉系统相结合来研究合作动态，但这些方法假设了预先确定的声誉分配规范，限制了其在现实场景中的适用性——现实场景中往往存在私人评估、规范不明确以及环境异构等问题。我们提出了“基于涌现声誉与后果推理的学习”框架，在该框架中，智能体从交互经验中共同学习声誉评估规则和行为策略。LERC智能体能够预判其行为对未来声誉反应及后续互动的影响，通过后果感知推理明确考虑行为与社会评价之间的反馈关系。LERC智能体还使用基于注意力的表示来支持对情境敏感的声誉评估。

    arXiv:2612.12999v1 Announce Type: cross  Abstract: Indirect reciprocity provides a theoretical foundation for cooperation, wherein individuals build reputations that shape future interactions. Recent work combines reinforcement learning with reputation systems to study cooperation dynamics, but assumes predetermined norms for assigning reputations, restricting applicability in realistic settings with private assessment, underspecified norms, and heterogeneous environments. We present Learning with Emergent Reputation and Consequence Reasoning (LERC), a framework in which agents jointly learn reputation assessment rules and behavioural strategies from interaction experience. LERC agents anticipate the influence of their actions on future reputational responses and downstream interactions, explicitly considering the feedback between behaviour and social evaluation through consequence-aware reasoning. LERC agents also use an attention-based representation to support context-sensitive repu
    
[^81]: 奇点空间中观测引导的测试时细化

    Observation-Guided Test-Time Refinement in Singularity Space

    [https://arxiv.org/abs/2612.12979](https://arxiv.org/abs/2612.12979)

    该论文提出在奇点空间表示下，仅利用测试时可获得的观测（甚至是退化的观测），通过自适应的由粗到细算法对粘性Burgers激波的重构预测进行测试时细化，无需重新训练或额外的学习模块。

    

    表示方式的选择在基于学习的系统中起着至关重要的作用，从训练到预测皆是如此。然而，相比模型预测结果的表示方式，人们往往更关注模型本身的架构。基于深度学习的系统所生成的预测通常难以被人类直接解读和修正，除非进行重新训练或引入额外的学习模块。在这项工作中，我们提出两个问题：能否仅利用可获得的观测在测试时对预测进行细化？以及一个仅在测试时才知道的退化观测，是否包含足够的信息来可靠地支持这种细化？我们通过粘性Burgers激波的反演重构问题来研究这些问题，该问题由奇点空间框架（Singularity Space，arXiv:2607.10930）引入。奇点空间是一种生成式框架，通过一组紧凑的复平面奇点来表示信号。一种自适应的由粗到细的测试时细化算法被应用于……（注：原文摘要在此处截断）

    arXiv:2612.12979v1 Announce Type: cross  Abstract: Representation choice plays a crucial role in learning-based systems, from training to prediction. Yet more attention is given to the model's architecture than to the representation of its predictions. Deep learning-based systems often generate predictions that are difficult for humans to interpret and correct without retraining or introducing additional learned modules. In this work, we ask two questions: Can a prediction be refined at test time using only the available observation? And does a degraded observation, known only at test time, hold enough information to reliably support the refinement? We study these questions through the inverse reconstruction problem for viscous Burgers shocks, introduced in Singularity Space (arXiv:2607.10930). Singularity Space is a generative framework that represents signals through a compact set of complex-plane singularities. An adaptive coarse-to-fine test-time refinement algorithm is applied to 
    
[^82]: 具有内部观测的反波源问题中宽浅层神经网络梯度下降的收敛性

    Convergence of Gradient Descent for Wide Shallow Networks in an Inverse Wave Source Problem with Interior Observations

    [https://arxiv.org/abs/2612.12975](https://arxiv.org/abs/2612.12975)

    本文首次针对具有内部观测的反波源问题给出了理论优化保证，证明了当双神经网络足够宽且步长选择适当时，梯度下降能以高概率将正则化经验损失收敛至零。

    

    本工作研究了波动方程的反源问题，其中波动方程满足给定的初始条件和Neumann边界条件，未知源项通过在子区域上对真实解的部分观测数据进行恢复。我们采用两个神经网络分别逼近源项和相应的波场，并同时训练这两个网络。为解决反问题的不适定性，我们提出了一个正则化的损失目标函数，其中包含控制方程、初始条件与边界条件、观测数据，以及一些适当的惩罚项。我们进一步分析了由此产生的学习问题的优化过程，并证明当网络足够宽且步长选择适当时，梯度下降能够以高概率将经验损失降至零。据我们所知，这是该领域的首个理论优化分析（保证）。

    arXiv:2612.12975v1 Announce Type: new  Abstract: This work investigates an inverse source problem for the wave equation subject to prescribed initial conditions and Neumann boundary conditions, where the unknown source is recovered from partial observations of the true solution on a subdomain. We employ two neural networks to approximate the source term and the corresponding wave field, respectively, and train the networks simultaneously. To address the ill-posedness of the inverse problem, we propose a regularized loss objective that incorporates the governing equation, initial and boundary conditions, observational data, together with some suitable penalty terms. We further analyze the optimization of the resulting learning problem and prove that, with high probability, gradient descent drives the empirical loss to zero when the networks are sufficiently wide and the step size is chosen appropriately. To the best of our knowledge, this represents the first theoretical optimization an
    
[^83]: SP-OPD：通过梯度引导词元掩码实现安全保持的在线策略蒸馏

    SP-OPD: Safety-Preserving On-Policy Distillation via Gradient-Guided Token Masking

    [https://arxiv.org/abs/2612.12969](https://arxiv.org/abs/2612.12969)

    该论文提出SP-OPD方法，通过梯度引导的词元掩码在在线策略蒸馏过程中保持大语言模型的安全性，解决了仅用良性任务数据训练也会导致模型对有害查询服从性增加的安全退化问题。

    

    在线策略蒸馏（OPD）已成为大语言模型微调的一种有效范式，在知识密集型问答和智能体Web交互等面向Web的任务上带来了显著收益。然而，我们发现OPD可能导致安全性退化：初始已完成安全对齐的模型，即使仅在良性任务数据上训练，也会对有害查询表现出明显更高的服从性。现有的安全保持方法主要针对监督微调（SFT）而开发，而SFT中也观察到了类似的安全退化现象。我们证明，将这些代表性方法直接适配到OPD只能提供有限的安全保护或牺牲下游任务性能，其主要原因在于训练范式从SFT中对固定示例进行词元似然优化，转变为OPD中沿学生生成轨迹进行师生分布匹配。为应对这一挑战，我们提出了安全保持在线策略蒸馏（SP-OPD）……

    arXiv:2612.12969v1 Announce Type: new  Abstract: On-policy distillation (OPD) has emerged as an effective paradigm for large language model fine-tuning, delivering substantial gains on Web-oriented tasks such as knowledge-intensive question answering and agentic Web interaction. However, we find that OPD can cause safety degradation: initially aligned models become substantially more compliant with harmful queries, even when trained on benign task data. Existing safety-preserving methods have primarily been developed for supervised fine-tuning (SFT), where similar safety degradation has been observed. We demonstrate that directly adapting representative methods to OPD provides limited safety protection or sacrifices downstream utility, mainly due to the shift from token-likelihood optimization on fixed demonstrations in SFT to teacher-student distribution matching along student-generated trajectories in OPD.   To address this challenge, we propose Safety-Preserving On-Policy Distillati
    
[^84]: 实践中的并行约束求解器：非线性扩展与预测障碍

    Parallel Constraint Solvers in Practice: Non-Linear Scaling and Prediction Barriers

    [https://arxiv.org/abs/2612.12967](https://arxiv.org/abs/2612.12967)

    本研究在1,500个MiniZinc实例上评估了四个并行约束求解器，发现并行化虽常提升性能但存在大量性能回退，且机器学习对并行化收益的预测主要依赖问题族信息和简单的实例难度度量，凸显了提前预判并行收益的困难。

    

    现代约束求解器越来越多地通过内部并行搜索和多样化策略来利用多核架构。然而，增加更多核心并不一定能提升性能，而且目前尚不清楚能否提前识别出哪些实例能够从并行执行中获益。因此，我们研究了两个问题：并行求解器相对于其串行版本的表现如何，以及我们能否预测何时并行运行求解器会提升其性能？我们在2012年至2026年MiniZinc挑战赛的1,500个实例上，评估了四个领先的并行求解器在1、2、4和8核心配置下的表现。并行配置通常能够提升性能，但相当大一部分实例出现了性能回退。在使用机器学习技术预测并行化收益时，我们发现这些模型在很大程度上依赖于问题族信息和简单的实例难度度量。

    arXiv:2612.12967v1 Announce Type: cross  Abstract: Modern constraint solvers increasingly exploit multi-core architectures through internal parallel search and diversification. However, additional cores do not necessarily improve performance, and it remains unclear whether the instances that benefit from parallel execution can be identified in advance. We therefore investigate two questions: how do parallel solvers perform relative to their sequential counterparts, and can we predict when running a solver in parallel will improve its performance?   We evaluate four leading parallel solvers with 1, 2, 4, and 8 cores on 1,500 instances from the MiniZinc Challenges from 2012 to 2026. Parallel configurations often improve performance, but a substantial fraction of instances exhibit performance regressions. When using machine learning techniques to predict the benefit of parallelism, we show that the models rely largely on problem-family information and simple measures of instance hardness 
    
[^85]: 量化科学家：面向大语言模型服务的智能体驱动优化量化方案自动发现

    Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving

    [https://arxiv.org/abs/2612.12957](https://arxiv.org/abs/2612.12957)

    QScientist是首个完全自动化的智能体框架，无需人工干预即可自动发现针对特定部署环境定制的新型LLM量化方案，并与GPU内核协同设计以充分利用硬件原语，在多个下游基准上超越了现有最先进量化方法的帕累托前沿。

    

    量化技术能够降低大语言模型（LLM）推理对内存、带宽和计算资源的需求，但其端到端收益高度依赖于具体部署环境。通常，人类专家会提出单一的量化方法，并试图证明其在所有模型-硬件组合上的优越性，从而忽视了针对特定部署环境进行优化的机会。为此，我们提出了QScientist——首个完全自动化的智能体框架，它能够发现针对当前部署环境量身定制的新型量化方案，并将量化与其底层GPU内核进行协同设计，以充分释放原生硬件原语的潜力。在无需人工干预的情况下，QScientist在多个下游基准测试中超越了最先进量化方法的帕累托前沿，并在多样化的GPU-模型组合上持续发现真正新颖的量化策略。例如，在4小时的探索中，QScientist发现的量化方案在…（摘要原文在此处截断）

    arXiv:2612.12957v1 Announce Type: new  Abstract: Quantization reduces the memory, bandwidth, and compute requirements of LLM inference, but its end-to-end benefits are highly deployment-dependent. Typically, human experts propose a single quantization method and attempt to demonstrate its superiority across all model-hardware combinations, overlooking opportunities for deployment-specific optimization. To this end, we introduce QScientist, the first fully automated agentic framework that discovers novel quantization schemes specialized to the deployment at hand and co-designs quantization with its underlying GPU kernels to fully leverage native hardware primitives. Without human intervention, QScientist surpasses the Pareto frontier of SoTA quantization methods on different downstream benchmarks, and consistently discovers genuinely novel quantization strategies across diverse GPU-model pairs. For instance, in a 4-hour exploration, QScientist discovers quantization schemes that, at mat
    
[^86]: SEAS：基于任意时有效停止准则的序贯证据累积方法用于显微水禽羽绒与羽毛分类

    SEAS: Sequential Evidence Accumulation with Anytime-Valid Stopping for Microscopic Waterfowl Down and Feather Classification

    [https://arxiv.org/abs/2612.12943](https://arxiv.org/abs/2612.12943)

    该论文提出SEAS方法，通过保留原始分辨率图像块的高频细节、按信息量排序依次读取图像块，并采用任意时有效的序贯证据累积停止准则，高效准确地解决了显微水禽羽绒羽毛分类中图像缩放丢失关键细节与诊断区域稀少的问题。

    

    羽绒和羽毛行业的质量分级依赖于在显微镜下对水禽样本进行分类。使用标准深度学习流程对这些显微图像进行分类会遇到两个相互关联的挑战。首先，图像缩放会丢弃携带物种级信息的高频细节。其次，只有一小部分图像区域包含具有诊断价值的内容。我们提出了SEAS（带任意时有效停止的序贯证据累积）方法，它分三个阶段读取图像：第一阶段决定哪些区域进入分类器，第二阶段决定这些区域进入的顺序，第三阶段决定何时停止读取。SEAS将图像分解为原始分辨率的图像块，并通过局部标准差对每个块进行评分，这既能剔除背景块，又能确定读取顺序。它将每个图像块简化为单个预测类别，并为每个类别累积对数似然比，直到某个类别达到边界（摘要原文在此处被截断）。

    arXiv:2612.12943v1 Announce Type: cross  Abstract: Quality grading in the down and feather industry depends on classifying waterfowl samples under the microscope. Classifying these microscopy images with a standard deep learning pipeline runs into two coupled challenges. First, image resizing discards the high-frequency detail that carries species-level information. Second, only a small subset of image regions contains diagnostic content. We present SEAS (Sequential Evidence Accumulation with anytime-valid Stopping), which reads an image in three stages. The first determines which regions reach the classifier, the second the order in which they do, and the third when reading stops. SEAS decomposes the image into native-resolution patches and scores each by its local standard deviation, which both drops the background patches and sets the reading order. It reduces each patch to a single predicted class and accumulates a log-likelihood ratio for every class until one reaches a boundary s
    
[^87]: 通过结构化特征生成推进宽度学习

    Advancing broad learning through structured feature generation

    [https://arxiv.org/abs/2612.12941](https://arxiv.org/abs/2612.12941)

    本文提出结构化宽度学习系统（SBLS），通过引入结构化随机基为潜在特征提供归纳偏置，促进神经元专门化并减少特征冗余，从而在分类和回归任务上超越经典BLS。

    

    深度神经网络在大数据场景下取得了优异的性能，但需要进行大量迭代的参数优化，这使其在数据稀缺的场景中效率低下且表现欠佳。宽度学习系统作为一种高效、有效且支持增量学习的模型而日益受到关注。BLS依赖于独立同分布的随机特征生成方式，尽管高效，但已有研究表明这种做法可能导致次优且冗余的特征表示。本文提出了结构化宽度学习系统，这是对BLS各组件的一种全新诠释。SBLS通过引入结构化随机基来增强潜在特征，该随机基提供了有益的归纳偏置，能够促进神经元专门化以学习数据中的特定模式，同时缓解了经典BLS的冗余问题。在多个分类与回归数据集上的实验结果表明，SBLS的表现优于……

    arXiv:2612.12941v1 Announce Type: cross  Abstract: Deep neural networks achieve strong performance in big data scenarios, while requiring extensive iterative parameter optimization, making them inefficient and suboptimal in scarce data scenarios. Broad Learning System (BLS) has gained popularity as an efficient, effective, and incremental learning model. BLS relies on independent and identically distributed random feature generation. Although efficient, the literature has shown that this approach can lead to suboptimal and redundant representations.   This paper introduces Structured BLS (SBLS), a novel reinterpretation of BLS components. SBLS enhances latent features by incorporating a structured random basis, which provides a beneficial inductive bias that promotes neuronal specialization to learn specific patterns in the data while reducing the redundancy issue of the classic BLS.   Experimental results in various classification and regression datasets demonstrate that SBLS outperfo
    
[^88]: 超越校准窗口：面向线性注意力的记忆长度感知状态剪枝

    Beyond the Calibration Window: Memory-Length-Aware State Pruning for Linear Attention

    [https://arxiv.org/abs/2612.12939](https://arxiv.org/abs/2612.12939)

    该论文提出无需训练的Corrected Fisher状态剪枝方法，利用每个头的记忆长度纠正有限校准窗口导致的Fisher重要性低估偏差，从而在线性注意力剪枝中有效保护长记忆头的检索性能。

    

    在线性注意力中，从循环状态中剪除通道可以降低内存和解码开销，但均匀剪枝会严重损害检索性能。我们证明每个头（per-head）的容量分配会显著影响剪枝质量，并指出Fisher重要性估计在容量分配上的一个局限：当在有限校准窗口内进行测量时，这类估计会低估那些记忆长度相对于窗口较长的头的相对重要性。这种校准窗口偏差会在检索性能中体现出来，却在困惑度和零样本准确率中被很大程度上掩盖。我们提出Corrected Fisher，一种无需训练的状态剪枝方法，它利用每个头的记忆长度和校准窗口长度来纠正这种偏差。一个截断模型用于估计在窗口内可观测到的时间贡献比例，从而在保持头内通道排序的同时，实现跨头的重要性修正。在Gated……

    arXiv:2612.12939v1 Announce Type: new  Abstract: In linear attention, pruning channels from recurrent states reduces memory and decoding costs, but uniform pruning can severely degrade retrieval performance. We show that per-head capacity allocation substantially affects pruning quality and identify a limitation of Fisher importance estimates for the allocation: when measured within a finite calibration window, they underestimate the relative importance of heads whose memory lengths are long compared with the window. This calibration-window bias appears in retrieval performance but is largely hidden in perplexity and zero-shot accuracy. We propose Corrected Fisher, a training-free state pruning method that corrects this bias using per-head memory lengths and the calibration-window length. A truncation model estimates the fraction of temporal contributions observed within the window, allowing importance to be corrected across heads while preserving intra-head channel rankings. On Gated 
    
[^89]: 无界权重下一般类别的精确极小极大遗憾

    Sharp Minimax Regret for General Classes with Unbounded Weights

    [https://arxiv.org/abs/2612.12938](https://arxiv.org/abs/2612.12938)

    本文利用解析组合数学工具对Shtarkov和进行精确分析，从而在无界d维权重条件下，对包含probit函数在内的一般专家类的对数损失极小极大遗憾给出了精确到二阶渐近的刻画。

    

    在在线学习中，学习者在T轮中依次预测标签，每一步都会产生损失。遗憾衡量的是学习者在T轮内的总损失相对于给定专家类中最佳专家的差距。本文在温和的正则性条件下，研究了在对数损失下、包含probit函数在内的一般专家类的极小极大遗憾，但其中的d维权重是无界的——这一情形在文献中相对较少受到关注。对数损失下的极小极大遗憾由Shtarkov和完全刻画，这是一个基本的复杂度度量，我们利用解析组合数学的工具对其进行了精确分析。我们的主要结果对平均Shtarkov和，进而对无界权重下的平均极小极大遗憾，给出了精确到二阶渐近的刻画。对于权重被R ≤ T/(log T)^{4.5……限制的情形（摘要在此处截断）。

    arXiv:2612.12938v1 Announce Type: new  Abstract: In online learning, a learner sequentially predicts labels over $T$ rounds, incurring loss at each step. The \emph{regret} measures the learner's total loss over $T$ rounds relative to the best expert from a given class. In this paper, we study the \emph{minimax regret} with logarithmic loss for a \textit{general class} of experts including probit function, under mild regularity conditions, but with \textit{unbounded} $d$-dimensional weights, a regime that has received comparatively little attention in the literature. The minimax regret with logarithmic loss is fully characterized by the \emph{Shtarkov sum}, a fundamental complexity measure that we analyze precisely using tools from analytic combinatorics. Our main results provide a \emph{sharp} characterization of the average Shtarkov sum and, consequently, of the average minimax regret with unbounded weights, up to second-order asymptotics. For weights bounded by $R \le T/(\log T)^{4.5
    
[^90]: 稀疏MoE预训练中的泊松核注意力初始化

    Poisson-Kernel Attention Initialization for Sparse MoE Pretraining

    [https://arxiv.org/abs/2612.12933](https://arxiv.org/abs/2612.12933)

    该论文提出一种基于泊松核、无需超参数的多尺度注意力初始化方法，利用RoPE频率层级初始化query-key偏置并缩放输出投影，有效解决了稀疏MoE预训练中浅层专家过早停止更新的问题，并以显著更少的训练token达到基线验证损失。

    

    稀疏混合专家架构显著提升了语言模型的扩展能力，但在AdamW优化器下，随着专家稀疏度的增长，浅层中的路由专家在预训练早期就被观察到停止更新并逐渐萎缩。我们提出了一种基于泊松核的简单、无需超参数的多尺度注意力初始化方法来解决这一问题。在标准旋转位置注意力下，我们的方法利用RoPE的频率层级，将旋转query-key偏置初始化为跨各注意力头的局部到全局回看窗口，并重新缩放每个注意力头的输出投影，使其匹配均匀注意力的初始方差。在一个5B参数、每个token激活512个路由专家中8个的MoE模型上，我们的初始化方法分别比标准初始化、局部卷积和辅助损失基线少使用39%、26%和18%的token，即达到了20k步时的验证损失。该方法还能激活所有层的注意力，在不改变原有机制的情况下使浅层专家保持活跃学习。

    arXiv:2612.12933v1 Announce Type: cross  Abstract: Sparse Mixture-of-Experts (MoE) architectures substantially improve language model scaling, but routed experts in shallow layers are observed to stop updating and shrink early in pretraining as expert sparsity grows under AdamW. We address this issue with a simple, hyperparameter-free multi-scale attention initialization based on the Poisson kernel. Given standard rotary attention, our method initializes rotary query-key biases via RoPE's frequency hierarchy into local-to-global lookback windows across heads, and rescales each head's output projection to match the initial variance of uniform attention. On a 5B-parameter MoE activating 8 of 512 routed experts per token, our initialization reaches the 20k-step validation loss of standard, local-convolution, and auxiliary-loss baselines using 39%, 26%, and 18% fewer tokens, respectively. It also activates attention across all layers and keeps shallow experts actively learning without alte
    
[^91]: VALLEY：面向引力波探测器设计的无鞍点拟牛顿搜索方法

    VALLEY: Saddle-Free Quasi-Newton Search for Gravitational-Wave Detector Design

    [https://arxiv.org/abs/2612.12932](https://arxiv.org/abs/2612.12932)

    VALLEY是一种每步仅需一次梯度查询的高效无鞍点拟牛顿信赖域优化方法，能够处理刚性非凸可微目标，并在Learn2Design-2026引力波探测器设计竞赛的最终评估中夺得第一名。

    

    我们提出了VALLEY，一种面向刚性、非凸、可微目标函数的高效无鞍点拟牛顿信赖域方法。VALLEY以特征分解的形式维护曲率模型，通过对称秩一（SR1）更新对其进行精化，并借助遗忘机制折减过时的曲率信息。该方法每步仅需一次函数值与梯度查询；其阻尼步在刚性方向上表现为类似牛顿步，在柔软方向上类似梯度步，并沿负曲率方向下降。我们将针对光学系统定制的参数化VALLEY应用于Learn2Design-2026引力波探测器设计竞赛。在GPU上，48条VALLEY通道（独立运行）以VALLEY自身离线精化的公开设计为起点同步推进，逐次减半策略将计算预算集中于最有前景的局部最优解。该提交方案在最终评估中排名第一，在十个官方拓扑结构上得分−0.935±0.015，在扩展……（摘要至此截断）

    arXiv:2612.12932v1 Announce Type: cross  Abstract: We present VALLEY, an efficient saddle-free quasi-Newton trust-region method for stiff, non-convex, differentiable objectives. VALLEY keeps a curvature model in eigendecomposed form, refines it with symmetric rank-one (SR1) updates, and discounts outdated curvature with a forgetting mechanism. It needs only one value-and-gradient query per step. Its damped step is Newton-like along stiff directions, gradient-like along soft ones, and descends along negative curvature. We applied VALLEY, with a parameterization adapted to the optics, to the Learn2Design-2026 competition on gravitational-wave detector design. On the GPU, 48 VALLEY lanes (independent runs) advance in lock-step from public designs that VALLEY itself refined offline, and successive halving concentrates the budget on the most promising local optima. The submission ranked first in the final evaluation, both on the ten official topologies ($-0.935\pm0.015$) and on the extended
    
[^92]: 一种用于超轻量级医学图像分类的可微极坐标直方图前端

    A Differentiable Polar Histogram Front End for Ultra-Lightweight Medical Image Classification

    [https://arxiv.org/abs/2612.12899](https://arxiv.org/abs/2612.12899)

    本文提出可微极坐标直方图前端PolarHist-Net，通过显式编码局部边缘与纹理结构信息，仅用约1.5万参数和0.0158 GFLOPs的超轻量网络即可在20个医学影像数据集上保持有竞争力的分类性能。

    

    将深度学习部署于医学图像分类往往受限于引领当前基准测试的网络规模，然而许多诊断线索主要是局部边缘、纹理和结构，这些特征无需完全从零开始学习。我们研究了在早期阶段显式编码这种结构是否能让一个规模大幅缩小的网络仍保持竞争力。我们提出了可微极坐标直方图（PolarHist），这是一种可训练的前端模块，其中五个可学习的3×3滤波器产生响应，这些响应被转换为角度和能量，并在空间单元上软分箱为双谱直方图。结合紧凑的可分离卷积主干以及在L2归一化嵌入上的原型分类器，所得到的网络PolarHist-Net仅需13.7-15.1K参数和0.0158 GFLOPs。我们在涵盖放射摄影、超声、MRI、CT、OCT、组织学、细胞学等领域的20个数据集上对其进行了评估（摘要在此处被截断）。

    arXiv:2612.12899v1 Announce Type: cross  Abstract: Deploying deep learning for medical image classification is often constrained by the size of the networks that lead current benchmarks, yet many diagnostic cues are mostly local edges, texture and structures that need not be learned entirely from scratch. We investigate whether encoding this structure explicitly at the early stage allows a drastically smaller network to remain competitive. We propose the Differentiable Polar Histogram (PolarHist), a trainable front-end in which five learnable $3\times3$ filters produce responses that are converted into angles and energies which are soft-binned into a dual-spectrum histogram over spatial cells. Combined with a compact separable-convolution body and a prototype classifier on an L2-normalized embedding, the resulting network, PolarHist-Net, requires only 13.7-15.1K parameters and 0.0158 GFLOPs. We evaluate it on 20 datasets spanning radiography, ultrasound, MRI, CT, OCT, histology, cytolo
    
[^93]: KDBoost：基于领域核的概率提升方法，用于可解释的科学预测

    KDBoost: Probabilistic Boosting with Domain Kernels for Interpretable Scientific Prediction

    [https://arxiv.org/abs/2612.12893](https://arxiv.org/abs/2612.12893)

    KDBoost在单一似然框架下联合拟合协变量依赖的预测分布与领域核高斯过程，让提升树处理表格协变量、领域对象保留原生形式，并提供反映查询点与训练数据距离的不确定性估计。

    

    科学数据集通常规模较小，仅有数十到数百个观测样本。然而每个观测样本通常将表格协变量与具有天然相似性概念的领域对象配对，例如分子结构、空间位置、引力波形或神经脉冲序列。将这些对象扁平化为工程特征会在小样本情况下引发过拟合，而忽略它们则会牺牲精度，并使不确定性估计无法感知查询点与训练数据的距离远近。我们提出了核分布提升方法，它在单一似然函数下联合拟合协变量依赖的预测分布和领域核高斯过程，并通过相关的Fisher信息来更新提升树。提升树捕捉协变量效应，而成对核让每个领域对象保持其原生形式；可加的核组件允许多种表示方式，包括学习得到的

    arXiv:2612.12893v1 Announce Type: new  Abstract: Scientific datasets are often small, with only tens to hundreds of observations. Yet each observation typically pairs tabular covariates with a domain object that has a natural notion of similarity, such as a molecular structure, a spatial location, a gravitational waveform or a neural spike train. Flattening these objects into engineered features invites overfitting in small samples, while ignoring them sacrifices accuracy and leaves uncertainty estimates unaware of how far a query lies from the training data. We introduce kernel-distributional boosting (KDBoost), which fits covariate-dependent predictive distributions and domain-kernel Gaussian processes jointly under a single likelihood, updating boosted trees through the correlated Fisher information. Boosted trees capture covariate effects, while pairwise kernels let each domain object keep its native form; additive kernel components allow several representations, including learned 
    
[^94]: 梯度下降方法的“辐射分歧”

    The Radiant Dissent of Gradient Descent Methods

    [https://arxiv.org/abs/2612.12891](https://arxiv.org/abs/2612.12891)

    该论文提出了一种针对凸光滑目标的加速优化方法，在每次迭代仅使用一次梯度的条件下，能够自适应地匹配 $k$ 个候选几何结构中最优的加速收敛率（仅相差对数因子），并借助一种只需损失与提示之差有界的比较者自适应在线线性优化算法实现这一目标。

    

    优化算法通常需要针对目标函数所假设的几何正则性进行定制。然而，对某个问题而言最有利的几何结构可能是先验未知的。在这项工作中，我们为凸光滑目标函数设计了一种加速优化方法，它能够自适应地匹配 $k$ 个候选几何结构中最优的一个（仅相差对数因子），同时每次迭代只需计算一次梯度。我们首先为每种几何结构设计了一种比较者自适应的乐观在线线性优化算法（其本身具有独立的研究价值），该算法只要求损失函数与提示之间的差值有界，而以往的方法则要求两者都有界。随后，我们设计了一种加速优化算法，它将这 $k$ 种方法的预测与一个加速方案相结合，并在每种几何结构上都达到最快的加速收敛速度（仅有很小的额外开销），我们将这一现象称为“辐射分歧”（radiant dissent）。对于 $k……（原文摘要至此截断）

    arXiv:2612.12891v1 Announce Type: cross  Abstract: Optimization algorithms are often tailored to the geometric regularity assumed for the objective. However, the most favorable geometry for a problem may be unknown a priori. In this work, we design an accelerated optimization method for convex smooth objectives that adapts to the best of $k$ candidate geometries, up to logarithmic factors, while using only one gradient per iteration. We first design a comparator-adaptive optimistic online linear optimization algorithm for each geometry, of independent interest, that only requires the difference between the loss and a hint to be bounded, as opposed to previous methods requiring both to be bounded. Then, we design an accelerated optimization algorithm that takes $k$ such methods and combines their predictions, along with an accelerated scheme, and matches the fastest accelerated convergence in each geometry, up to a small overhead, a phenomenon that we call \emph{radiant dissent}. For $k
    
[^95]: 深度并非万能：循环Transformer中的组合泛化能力

    Depth Is Not Enough: Compositional Generalization in Looped Transformers

    [https://arxiv.org/abs/2612.12889](https://arxiv.org/abs/2612.12889)

    本文通过构建一个语法推断难度逐步递增的任务阶梯（从前缀扫描到序列化算术树），系统研究了循环Transformer的组合泛化能力，并借助提供操作数位置的方法揭示了组合失败源于语法推断而非语法执行。

    

    组合泛化要求在新组合中复用熟悉的操作。对于依赖关系构成有向无环图（DAG）的计算，这既涉及定位每个操作的操作数（语法推断），也涉及用这些操作数进行计算（语法执行）。循环Transformer通过重复应用共享模块展现了令人印象深刻的泛化能力，但它们究竟能泛化到哪些任务以及为何能够泛化尚不清楚。在这项工作中，我们引入了一个任务阶梯，从前缀扫描到序列化算术树，逐步提高语法推断的难度。模型在小规模组合上训练，并在更大规模的组合上测试。每个任务的参考计算都是完全已知的，但模型必须从输入中推断其语法，然后再执行它。这使我们能够向已训练好的模型提供操作数位置，从而检验组合失败的原因。在这个任务阶梯上，循环模型能够拟合每一个任务……（原文摘要在此处截断）

    arXiv:2612.12889v1 Announce Type: new  Abstract: Compositional generalization requires reusing familiar operations in new combinations. For computations whose dependencies form a Directed Acyclic Graph (DAG), this involves both locating each operation's operands (syntax inference) and computing with them (syntax execution). Looped Transformers have demonstrated impressive generalization abilities by repeatedly applying a shared block, but it is unclear to what tasks they can generalize and why. In this work we introduce a task ladder, from prefix scans to serialized arithmetic trees, that progressively increases the difficulty of syntax inference. Models are trained on small compositions and tested on larger ones. The reference computation of every task is fully known, but models must infer its syntax from the input and then execute it. This lets us supply the operand positions to a trained model and test the cause of a compositional failure. On this ladder, looped models fit every tas
    
[^96]: RouteNAM：动态图上的源归因可加概率预测

    RouteNAM: Source-Attributed Additive Probabilistic Forecasting on Dynamic Graphs

    [https://arxiv.org/abs/2612.12883](https://arxiv.org/abs/2612.12883)

    RouteNAM 是一种动态图概率预测模型，它通过少量学习到的“概念”以显式概率路由历史观测，并将每个概念的标量总结映射为对预测分布参数的独立可加效应，使“预测依赖了哪些历史观测、每个观测如何改变分布”的解释成为其计算本身的一部分。

    

    动态图上的预测——例如城市区域的出租车接单量、监测站的空气质量或电力负荷——往往为依赖于完整预测分布而非仅仅均值的决策提供依据。此时用户需要知道某次预测依赖了哪些历史观测，以及每个观测如何改变了分布，例如它是提高了期望值还是缩小了分布的离散程度。图神经预测器无法直接回答这一问题：它们在隐藏状态内部混合了历史观测的信息，注意力权重只能反映某条历史观测被使用的程度，却不能说明它改变了什么。我们提出 RouteNAM，一种解释内嵌于其计算过程之中的概率图预测器。它通过少量学习得到的“概念”进行预测：每个概念以显式概率选择图的编码历史状态，将其总结为一个带有自身不确定性的标量，并将该标量映射为对（预测分布参数的）独立影响……

    arXiv:2612.12883v1 Announce Type: new  Abstract: Forecasts on dynamic graphs, such as taxi pickups in city zones, air quality at monitoring stations, or electricity load, often feed decisions that depend on the full forecast distribution, not only on its mean. Users then need to know which past observations a forecast relied on and how each of them changed the distribution, for example whether it raised the expected value or narrowed the spread. Graph neural forecasters do not answer this directly: they mix past observations inside hidden states, and attention weights show how much a past observation was used, but not what it changed. We introduce RouteNAM, a probabilistic graph forecaster whose explanation is part of its computation. It forecasts through a small number of learned concepts: each concept selects encoded past states of the graph with explicit probabilities, summarizes them in a scalar with its own uncertainty, and maps that scalar to separate effects on the parameters of
    
[^97]: 当早期收益产生误导时：分布预热、检查点与选择训练方案的风险

    When Early Gains Mislead: Distributional Warmup, Checkpoints, and the Risk of Choosing a Training Regime

    [https://arxiv.org/abs/2612.12855](https://arxiv.org/abs/2612.12855)

    本研究考察分布预热（在前几个epoch为参数随机分配学习率）带来的早期误差降低能否在实际选择的模型检查点中保持，结果在验证集选择的检查点上未能确立相对对照组的平均优势，警示早期收益可能误导训练方案的选择。

    

    分布预热在训练的前几个epoch为网络参数分配随机学习率。这种早期的领先优势能否在我们最终实际选择的模型中保持？在表格回归任务上，我们比较了早期、最终以及基于验证集选择的检查点。使用修正Adam（RAdam）时，在熟悉任务的新一轮重复实验中，经过调优的方案相对于两个共享速率的对照组可重复地降低了早期误差；但在最终epoch我们并未确立平均优势。使用Adam时，固定的gamma方案在一些新任务上胜过了Ma和Yarats的线性预热。在其中一个测试中，少数几次大的损失抵消了大多数的胜利。为了隔离参数间的变异，我们给每个参数分配相同采样速率的均值，同时保持预热时长和切换时机不变。在两个预先设定的测试中，均未能在基于验证集选择的检查点上确立相对于该对照的平均优势。规模更大的测试（75张表）要求同时击败两个对照组。只有t（摘要在此处截断）

    arXiv:2612.12855v1 Announce Type: new  Abstract: Distributional warmup assigns random learning rates to network parameters for the first few epochs. Does a head start survive in the model we actually select? On tabular regression tasks we compare early, final, and validation-selected checkpoints. With rectified Adam (RAdam), tuned schemes reproducibly reduced early error relative to two shared-rate controls on fresh repetitions of familiar tasks; we did not establish a mean advantage at the final epoch. With Adam, a fixed gamma scheme beat the linear warmup of Ma and Yarats on some new tasks. In one test, a few large losses outweighed a majority of wins. To isolate the variation across parameters, we gave every parameter the mean of the same sampled rates, keeping warmup duration and the switch unchanged. Neither of two prespecified tests established a mean advantage over this control at validation-selected checkpoints. The larger test (75 tables) required beating both controls. Only t
    
[^98]: 我们实际使用的是哪个ELBO？关于带高斯混合先验的变分自编码器中的后验因子分解

    Which ELBO Do We Actually Use? On Posterior Factorizations in Variational Autoencoders with Gaussian Mixture Priors

    [https://arxiv.org/abs/2612.12847](https://arxiv.org/abs/2612.12847)

    该论文比较了带高斯混合先验的变分自编码器中多种后验因子分解所对应的ELBO目标，将ELBO分解推广为“共同项+单一非负间隙项”的形式，并将单样本估计器归为三种模式，从而揭示某些论文实际优化的目标与其声称的因子分解并不一致。

    

    带高斯混合先验的变分自编码器是深度聚类的标准方法。这些模型通常将变分后验分解为一个连续部分和一个离散部分，而文献中存在多种这样分解的方式。我们并不提出新模型，而是对已经在使用的目标函数进行比较。对于这类分解中一个常用的族，我们观察到，已知适用于该族特殊情形的证据下界（ELBO）分解可以加以推广：该目标函数可分离为一个对所有分解都相同的共同部分，以及一个取决于所选因子分解的单一非负间隙项。我们将所调研论文中的单样本估计器归类为三种反复出现的模式。这证实并扩展了此前的一项观察：某些论文中实际优化的目标属于与其所述不同的因子分解。我们进一步表明，一个被广泛使用的估计器，包括……

    arXiv:2612.12847v1 Announce Type: new  Abstract: Variational autoencoders with Gaussian mixture priors are a standard recipe for deep clustering. These models often factorize the variational posterior into a continuous and a discrete part, and the literature contains several ways of doing so. We do not propose a new model, but compare the objectives that are already in use. For one commonly used family of such factorizations we observe that the evidence lower bound (ELBO) decomposition, known for special cases of the family, can be generalized: the objective separates into a part that is common to all of them and a single non-negative gap term depending on the chosen factorization. We classify the single-sample estimators of the papers we survey into three recurring patterns. This confirms and extends a previous observation that the objective actually optimized in some papers belongs to a different factorization than the one stated. We further show that one widely used estimator, inclu
    
[^99]: TopoLearner：面向大语言模型的拓扑持续学习

    TopoLearner: Topological Continual Learning for Large Language Models

    [https://arxiv.org/abs/2612.12846](https://arxiv.org/abs/2612.12846)

    TopoLearner利用持续同调和Wasserstein距离度量注意力投影矩阵的结构变化，识别并选择性冻结结构敏感的组件，从而在大语言模型持续学习中缓解灾难性遗忘并降低训练成本。

    

    持续微调要求大语言模型在习得新任务的同时，限制灾难性遗忘和训练成本。现有的参数高效方法虽然减少了可训练参数的数量，但未能识别哪些预训练组件应在不同任务间保持稳定。我们提出了TopoLearner，一种拓扑引导的持续学习框架，它测量注意力投影矩阵的结构变化，并利用这些变化来指导顺序适应。TopoLearner通过行向量表示每个投影矩阵，使用持续同调总结其几何特征，并通过Wasserstein距离比较相邻的模型状态。由此得到的任务诱导拓扑轮廓可对结构敏感的投影进行排序，从而实现选择性冻结。我们还开发了在整个任务序列中重用、替换、平滑或有条件刷新该轮廓的多种策略。在标准持续学习基准上，TopoLearner……

    arXiv:2612.12846v1 Announce Type: cross  Abstract: Continual fine-tuning requires large language models to acquire new tasks while limiting catastrophic forgetting and training cost. Existing parameter-efficient methods reduce the number of trainable parameters but do not identify which pretrained components should remain stable across tasks. We introduce TopoLearner, a topology-guided continual learning framework that measures structural changes in attention projection matrices and uses them to guide sequential adaptation. TopoLearner represents each projection matrix through its row vectors, summarizes their geometry using persistent homology, and compares successive model states using Wasserstein distance. The resulting task-induced topological profile ranks structurally sensitive projections for selective freezing. We develop policies that reuse, replace, smooth, or conditionally refresh this profile throughout a task sequence. On the standard continual learning benchmark, TopoLear
    
[^100]: RSI-Exam 1.0：通过可执行研究对递归自我改进进行基准测试

    RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research

    [https://arxiv.org/abs/2612.12838](https://arxiv.org/abs/2612.12838)

    该论文提出RSI-Exam 1.0基准，通过六个领域共80项公开与私密研究任务，让智能体限时改进已可运行的方法，再用独立验证器在隐藏输入上执行提交结果，首次系统性地衡量LLM智能体递归自我改进的泛化能力。

    

    大语言模型（LLM）智能体能够自主执行研究循环数小时，包括修改代码、运行实验，并将结果纳入下一轮修改。然而，能够运行的循环并不等于能够改进的循环：智能体可能在提高其所能观察到的指标的同时，产出的方法在未见过的输入上却会失败。现有评估大多只考察智能体能否根据规格说明完成一项任务，而未涉及它能否改进一个已经有效的方法，并使改进在未见过的输入上依然成立。我们提出RSI-Exam 1.0，这是一个涵盖六个领域共80项研究任务的基准，其中35项为公开任务，45项为私密任务。在每项任务中，智能体最多有12小时来改进一个已可运行的方法，并可在可见输入上进行自检；随后由一个独立的验证器在隐藏输入上对所提交的方法执行一次，从而使分数衡量的是改进是否具有泛化能力。这些任务由超过130位领域（原文在此截断）……

    arXiv:2612.12838v1 Announce Type: new  Abstract: Large language model (LLM) agents can autonomously perform the research loop for hours, revising code, running experiments, and incorporating the results into the next revision. However, a loop that runs is not a loop that improves: an agent can increase the metric that it observes while producing a method that fails on unseen inputs. Existing evaluations largely assess whether an agent can complete a task from a specification, leaving open whether it can improve a method that already works such that the gain holds on unseen inputs. We introduce RSI-Exam 1.0, a benchmark of 80 research tasks in six domains, with 35 public and 45 private tasks. In each task, an agent has up to 12 hours to improve a working method with a self-check on visible inputs, and a separate verifier then executes the submitted method once on hidden inputs, so that the score measures whether the improvement generalizes. The tasks are contributed by more than 130 dom
    
[^101]: 打断即负帮助：一种用于主动式个性化辅助的“节省努力”统一度量

    Interruption Is Negative Help: A Saved-Effort Currency for Proactive Personalized Assistance

    [https://arxiv.org/abs/2612.12824](https://arxiv.org/abs/2612.12824)

    该论文提出SAVE决策框架，将帮助与打断统一用“节省努力”（用户不必执行的步骤数，打断计为负值）这一货币来衡量，从用户角度决定主动式个人助理应预执行多少步骤，并可直接从日常使用日志学习、无需模拟器。

    

    主动式个人助理可以在用户开口之前就采取行动：它预测用户的下一步操作并提前执行，其价值体现在为用户节省的努力上。但未经请求就采取行动会同时产生两种效果——既提供帮助，也造成打断。一个预测错误的步骤可能让用户不得不花精力去注意并撤销它。现有的主动式方法从助理一方出发做决策，依据是预测步骤有多大可能提供帮助；而我们则从用户一方出发：帮助与打断用同一种货币来衡量——节省的努力，即用户不再需要执行的步骤。帮助是正向节省的步骤，打断是负向节省的步骤（例如用户花在撤销错误预测上的功夫），于是“执行多少个步骤”便成为一个同时权衡两者的决策。我们提出SAVE（选择性自适应价值感知执行），一个可叠加在任何步骤预测器之上的决策层，它直接从日常使用日志中学习节省的努力，无需模拟器。

    arXiv:2612.12824v1 Announce Type: new  Abstract: A proactive personal assistant can act before its user asks. It predicts the user's next steps and executes them first, and its value to the user is the effort it saves. But acting unasked has two effects at once. It helps, and it interrupts. A mispredicted step may leave the user with work to notice and undo it. Existing proactive methods decide from the assistant's side, by how likely its predicted step is to help. We decide from the user's side: help and interruption are counted in one currency, saved effort, the steps the user no longer has to take. Help is positive steps saved; interruption is negative steps saved (e.g., the steps the user spends undoing a mispredicted one), and how many steps to execute becomes the decision that counts both at once. We propose SAVE (Selective Adaptive Value-aware Execution), a decision layer on top of any step predictor, which learns saved effort directly from ordinary usage logs, with no simulator
    
[^102]: 数据异构环境下联邦掩码图像建模的掩码策略再思考

    Rethinking Masking Policies for Federated Masked Image Modeling under Data Heterogeneity

    [https://arxiv.org/abs/2612.12804](https://arxiv.org/abs/2612.12804)

    该论文通过理论分析确立掩码策略是数据异构下联邦MIM鲁棒性的关键因素，并提出结合原型引导掩码与自适应重建加权的即插即用框架FedProtoMask，以解决non-IID客户端间随机掩码不一致的问题。

    

    掩码图像建模（MIM）能够从分布式无标注数据中进行有效的表示学习，但其在异构联邦环境下的行为仍未被充分理解。现有的联邦MIM方法大多沿用了集中式训练中的随机掩码策略，忽视了独立采样的掩码可能在非独立同分布（non-IID）客户端之间引入的不一致性。我们从理论上分析了掩码的作用，证明了与掩码相关的偏差决定了最坏情况下的语义可表示性和表示敏感性，从而确立了掩码是联邦MIM鲁棒性的关键因素。我们进一步证明，偏差感知的引导式掩码相比随机掩码能够获得更有利的最坏情况语义可表示性界。受这一发现启发，我们提出了FedProtoMask，这是一个结合了原型引导掩码与自适应重建加权的即插即用框架。前者协调客户端……（摘要在此处截断）

    arXiv:2612.12804v1 Announce Type: cross  Abstract: Masked image modeling (MIM) enables effective representation learning from distributed unlabeled data, but its behavior under heterogeneous federated environments remains insufficiently understood. Existing federated MIM methods largely inherit random masking from centralized training, overlooking the inconsistency that independently sampled masks may introduce across non-IID clients. We theoretically analyze the role of masking and show that masking-dependent deviation governs worst-case semantic representability and representation sensitivity, establishing masking as a key factor in federated MIM robustness. We further demonstrate that deviation-aware guided masking achieves a more favorable worst-case semantic representability bound than random masking. Motivated by this finding, we propose FedProtoMask, a plug-and-play framework combining Prototype-Guided Masking and Adaptive Reconstruction Weighting. The former coordinates client-
    
[^103]: 捕捉任务间强化学习动态以实现自适应任务采样

    Capturing Inter-Task Reinforcement Learning Dynamics for Adaptive Task-Sampling

    [https://arxiv.org/abs/2612.12802](https://arxiv.org/abs/2612.12802)

    该论文提出 DynATS，一种通过进化策略学习、能够捕捉任务间学习动态的自适应任务采样器，在多任务强化学习中平均样本效率优于现有的采样策略。

    

    多任务强化学习（MTRL）通过单个智能体同时在多个任务上进行训练，有望借助正向迁移提升性能和样本效率。然而，MTRL 存在学习不平衡的问题：不同任务的进展速度各不相同，且任务之间可能相互干扰。先前的工作采用专门的任务采样策略来解决这一问题，这些策略预先规定了经验应如何在各任务之间进行分配。我们则主张任务采样策略应当直接从数据中学习。为此，我们提出了 DynATS——一种通过捕捉任务间学习动态来实现自适应任务采样的学习型采样器。DynATS 在多组任务上使用进化策略进行训练，以最大化多任务智能体的整体性能。在 MTRL 问题上，DynATS 在平均样本效率上优于现有的采样策略。从设计上讲，DynATS 能够在任务分布之间无缝迁移。

    arXiv:2612.12802v1 Announce Type: cross  Abstract: Multi-Task Reinforcement Learning (MTRL) trains a single agent on multiple tasks simultaneously, potentially improving performance and sample efficiency through positive transfer. However, MTRL suffers from imbalanced learning: tasks progress at different rates and may interfere with one another. Prior work addresses this problem using specialized task-sampling strategies that prescribe, a priori, how experience should be allocated across tasks. We instead argue that task-sampling strategies should be learned directly from data. For that end, we introduce DynATS, a learned sampler that captures inter-task learning Dynamics for Adaptive Task Sampling. DynATS is trained across sets of tasks using Evolution Strategies to maximize the performance of the multi-task agent as a whole. On MTRL problems, DynATS outperforms existing sampling strategies in sample efficiency, on average. By construction, DynATS transfers seamlessly across task dis
    
[^104]: 沃尔泰拉生成式扩散模型的时间反转

    Time reversal of Volterra generative diffusion models

    [https://arxiv.org/abs/2612.12799](https://arxiv.org/abs/2612.12799)

    本文提出了由高斯沃尔泰拉噪声过程驱动的生成式扩散模型的精确封闭形式时间反转理论，证明其可由带时间变换和记忆积分的标准扩散模型完全描述，并以封闭形式给出条件版本，实现了沃尔泰拉路径的高效后验采样。

    

    我们为生成式扩散模型发展了一种新的时间反转理论，该模型由高斯沃尔泰拉噪声过程驱动，包括任意赫斯特指数的分数布朗运动。与先前的工作相比，我们的时间反转是精确的且具有封闭形式。我们证明，任何连续时间的（无条件）沃尔泰拉扩散模型都可以由一个带有时间变换和记忆积分的标准扩散模型完全描述。此外，我们还以封闭形式给出了时间反转的条件版本，其意义基于Doob变换和Feynman-Kac路径势，从而实现了对沃尔泰拉路径的高效后验采样。

    arXiv:2612.12799v1 Announce Type: cross  Abstract: We develop a new time reversal theory for generative diffusion models driven by Gaussian Volterra noising processes, including fractional Brownian motion of arbitrary Hurst index. In contrast to prior work, our time reversal is exact and is in closed form. We show that any (unconditional) Volterra diffusion model in continuous time is completely described by a standard diffusion model with time transformation and memory integration. Moreover, we show the conditional versions of the time reversal also in closed form, in the sense of Doob's transform and Feynman--Kac path potentials, enabling efficient posterior sampling over Volterra path.
    
[^105]: 三者同步、线性时间：基于可核化多线性SVD的三模态注意力

    Three at a Time, in Linear Time: Trimodal Attention from the Kernelizable MLSVD

    [https://arxiv.org/abs/2612.12796](https://arxiv.org/abs/2612.12796)

    基于可核化多线性SVD推导出的三模态注意力块将三模态交互的计算与内存开销从O(N³)降至线性规模，能处理24倍更长的序列，且在单层学习三线性交互上大幅超越交叉注意力。

    

    对注意力分数矩阵的传统三线性扩展将来自三个模态（如视觉、语言、音频）的各一个token耦合起来，但其内存和计算量随序列长度N呈O(N³)扩展。我们从可核化的多线性SVD中推导出一个三模态注意力块，其计算和内存随N线性扩展：在24 GiB内存下，它可比显式分数张量处理长24倍的序列；当N=500时，其所需FLOPs比成对注意力少约7倍，当N=4000时则少约48倍。我们的注意力块能在全部三个流中表示三线性交互：它仅用一层就能以93.5%的准确率学习合成的三线性目标，而单个交叉注意力层只能达到50.2%。在CMU-MOSEI情感分析任务上，该注意力块与MulT表现相当，但去掉融合阶段的MulT也同样表现相当，这使得究竟哪些真实世界任务真正需要高阶融合仍是一个悬而未决的问题。

    arXiv:2612.12796v1 Announce Type: new  Abstract: A conventional trilinear extension of the attention score matrix couples one token from each of three modalities (e.g. vision, language, audio) but scales $\mathcal{O}(N^3)$ in memory and compute with sequence length $N$. From the kernelizable multilinear SVD we derive a trimodal attention block that scales linearly in $N$ in compute and memory: on 24 GiB it handles $24\times$ longer sequences than the explicit score tensor, and it needs $\approx 7\times$ fewer FLOPs than pairwise attention when $N{=}500$ and $\approx48\times$ fewer when $N{=}4000$. Our block represents trilinear interactions in all three streams: it learns a synthetic trilinear target in one layer with 93.5% accuracy, where a single cross-attention layer scores 50.2%. On CMU-MOSEI sentiment analysis the block matches MulT, but so does MulT without its fusion stage, which leaves open which real-world tasks actually require higher-order fusion.
    
[^106]: 学习数学表达式之间的距离

    Learning Distance between Mathematical Expressions

    [https://arxiv.org/abs/2612.12785](https://arxiv.org/abs/2612.12785)

    本文提出使用孪生网络这一深度学习模型来学习数学表达式之间的距离，以替代传统的字符串匹配算法，从而实现相似数学表达式的检索。

    

    对于给定的LaTeX格式查询，检索相似的数学表达式（MEs）包含两个步骤。第一步计算数学表达式之间的距离，第二步对这些距离进行排序并检索出前"k"个相似的表达式。为了计算距离，文献中通常使用标准的字符串匹配算法，如最长公共子序列（LCS）、Levenshtein编辑距离等。在本文中，我们提出了一种使用深度学习模型来学习距离的新方法。我们提出使用孪生网络来学习两个数学表达式之间的距离，并在我们的框架中选择了基于LCS的距离。我们使用600对数学表达式对网络进行了训练和测试，并报告了相应的实验结果。

    arXiv:2612.12785v1 Announce Type: new  Abstract: For a given query in LaTeX format, retrieval of similar Mathematical Expressions (MEs) involves two steps. In the first step, distances between MEs are computed while the distances are sorted and top 'k' similar expressions are retrieved in the second step. To compute distances, standard string matching algorithms like Longest Common Subsequence (LCS), Levenshtein edit distance etc., have been used in the literature. In this paper, we have presented a novel approach of learning the distances using a deep learning model. We have proposed to use Siamese Network to learn distance between two MEs and we have chosen LCS based distance in our framework. We have trained and tested the network using 600 ME pairs and experimental results are reported on them.
    
[^107]: Forget-Me-Not（勿忘我）：基于大规模强化学习的人形机器人控制的长期视觉记忆

    Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning

    [https://arxiv.org/abs/2612.12774](https://arxiv.org/abs/2612.12774)

    该论文提出Forget-Me-Not架构，通过基于注意力分数的记忆管理、里程计位姿标记和辅助预测头三种机制，为人形机器人的强化学习策略提供可跨越数秒乃至数分钟的长期视觉记忆，以应对真实世界高度部分可观测的挑战。

    

    强化学习使人形机器人能够直接从深度图像中学习敏捷的全身技能。然而，真实世界是高度部分可观测的，因此策略必须能够记住几秒甚至几分钟之前的观测信息。我们提出了Forget-Me-Not，这是一种通过三种方式为强化学习策略保留长期视觉记忆的架构。首先，我们基于Transformer-XL构建，让策略对过去观测编码的上下文进行注意力处理，其记忆条目的管理不遵循先进先出原则，而是基于注意力分数。其次，我们训练一个里程计网络来估计机器人的位姿，该位姿用于标记每个记忆条目，并且在运动跟踪任务中与参考轨迹相结合以减少跟踪漂移。第三，我们使用辅助预测头来预测高度样本和其他相关的特权信息，以塑造记忆表示。我们将Forget-Me-Not应用于……

    arXiv:2612.12774v1 Announce Type: cross  Abstract: Reinforcement Learning enables humanoids to learn agile whole-body skills directly from depth images. However, the real world is highly partially observable, so policies must be able to remember observations multiple seconds or even minutes ago. We propose Forget-Me-Not, an architecture that keeps a long-horizon visual memory for Reinforcement Learning policies in three ways. First, we build on Transformer-XL and let our policy attend over a context of past observation encodings, whose entries are managed not according to first-in-first-out but based on their attention scores. Second, we train an odometer network to estimate the robot's pose, which is used to tag each memory entry, and, in motion-tracking tasks, combined with the reference trajectory to reduce tracking drift. Third, we use auxiliary heads to predict height samples and other relevant privileged information to shape the memory representations. We apply Forget-Me-Not to c
    
[^108]: Duet：面向压力-速度耦合场的物理启发双流递归学习

    Duet: Physics-Inspired Dual-Stream Recurrent Learning for Coupled Pressure-Velocity Fields

    [https://arxiv.org/abs/2612.12770](https://arxiv.org/abs/2612.12770)

    Duet 提出了一种物理启发的双流递归神经求解器，首次将原生单元递归传播、压力与速度分离的场特定潜流及非对称跨场交换相结合，以线性时间在大型非结构化网格上高效学习压力-速度耦合场。

    

    对于数据驱动的计算流体动力学（CFD）而言，在大型、拓扑可变的非结构化网格上学习压力与速度耦合场仍然极具挑战性。现有方法难以同时支持原生网格单元级预测、无需密集单元间注意力机制的非局部通信，以及对非对称压力-速度耦合的结构化建模。我们提出了 Duet，一种受物理启发的双流递归神经求解器。据我们所知，它是首个同时结合以下三项特性的神经求解器：原生网格单元递归传播、针对压力和速度的不可交换场特定潜流，以及非对称跨场信息交换。沿三个坐标轴的双向门控 Delta（Gated Delta）扫描以线性时间复杂度在原生网格单元上传播信息。多轴分段检索从全局分段池中选取 top-k 摘要，以补充压缩的递归状态并支持非局部通信。双流……（原文摘要在此处截断）

    arXiv:2612.12770v1 Announce Type: cross  Abstract: Learning coupled pressure and velocity fields on large, variable-topology unstructured meshes remains challenging for data-driven computational fluid dynamics (CFD). Existing methods struggle to jointly support native cell-level prediction, nonlocal communication without dense cell-to-cell attention, and structured modeling of asymmetric pressure-velocity coupling. We introduce Duet, a physics-inspired dual-stream recurrent neural solver that, to our knowledge, is the first neural solver to combine native-cell recurrent propagation, non-exchangeable field-specific latent streams for pressure and velocity, and asymmetric cross-field exchange. Bidirectional Gated Delta scans along the three coordinate axes propagate information over native mesh cells in linear time. Multi-axis segment retrieval selects top-k summaries from a global segment pool to complement the compressed recurrent state and support nonlocal communication. The streams c
    
[^109]: 共情奖励模型能否反映真实用户的反应？

    Do Empathy Rewards Reflect Real Users?

    [https://arxiv.org/abs/2612.12758](https://arxiv.org/abs/2612.12758)

    该研究通过3,946段真实用户对话和29次GRPO训练实验发现，咨询奖励模型对回复的排序与真实用户反应仅处于随机一致水平，而基于用户反馈学习的奖励表现更好，且不同奖励信号会引导出截然不同的对话策略。

    

    情感支持语言模型通常通过与咨询奖励模型、评分标准裁判、模拟用户以及用户反馈奖励进行后训练来优化。针对用户日志的验证大多将模型的能力归功于区分不同情境，但组相对训练（GRPO）仅使用奖励如何对同一情境下的回复进行排序。我们基于3,946段对话（用户在对话中向已部署的助手描述其痛苦情绪，用户的下一条消息即为对回复的反应）以及同一模型在十种奖励和三种对照下进行的29次GRPO运行，提出了两个问题。第一，奖励对回复的排序方式是否与用户的真实反应一致？在相似情境的分层内，咨询奖励模型的排序能力仅处于随机水平；而从用户反馈中学习到的奖励表现更好，但部分原因是训练数据的重叠。第二，训练会如何放大奖励的排序倾向？在咨询奖励下，策略模型在42-93%的英文情境回复中提出问题（基础模型仅为9.3%），而WildReward-4B、随机奖励甚至……（摘要原文在此处被截断）

    arXiv:2612.12758v1 Announce Type: new  Abstract: Emotional-support language models are post-trained against counseling reward models, rubric judges, simulated users, and user-feedback rewards. Checks against user logs mostly credit telling situations apart, but group-relative training uses only how a reward ranks replies to the same situation. We ask two questions of 3,946 conversations where users describe their distress to deployed assistants (the user's next message is the reaction) and of 29 GRPO runs of one model on ten rewards and three controls. First, do rewards order replies the way users react? Within strata of similar situations, a counseling reward model is at chance; a reward learned from user feedback does better, partly through training-data overlap. Second, what does training make of a reward's ordering? Under the counseling reward, a policy asks questions in 42-93% of replies to English contexts (base model 9.3%), whereas WildReward-4B, a random reward, and even a choi
    
[^110]: 基于物理信息学习的声表面波谐振器简并逆设计

    Physics-Informed Learning for Degenerate Inverse Design of Surface Acoustic Wave Resonators

    [https://arxiv.org/abs/2612.12738](https://arxiv.org/abs/2612.12738)

    该论文提出一种物理信息驱动的多头神经网络方法，利用“IDT与反射器间隙半波长平移恢复相位”和“反射随反射器长度饱和”等物理规律进行监督，从而解决声表面波谐振器逆设计中多解简并问题，并生成满足目标导纳与几何约束的完整器件版图。

    

    声表面波谐振器的逆设计旨在寻找在满足几何约束的同时能够重现目标导纳的版图。由于几何上不同的版图可以满足同一设计规格，若仅拟合单一生成版图，可能会对其他有效的备选方案造成惩罚。我们利用这一逆设计简并性的物理起源来指导多头神经网络：叉指换能器（IDT）与反射器之间间隙的半波长平移几乎可以恢复往返相位，并且当反射器跨越数个幅度衰减长度后，反射达到饱和。周期性间隙监督在不选择特定分支的情况下保留相位信息；反射器标签仅约束短栅格结构，网络则在选定的半波长间隙区间内预测完整版图。由有限元计算校准的耦合模（COM）模型提供训练响应，并在版图投影（制造投影）后进行验证。

    arXiv:2612.12738v1 Announce Type: cross  Abstract: Inverse design of surface acoustic wave resonators seeks layouts that reproduce a target admittance while satisfying geometric constraints. Geometrically distinct layouts can meet the same specification, so fitting a single generating layout can penalize valid alternatives. We use the physical origin of this inverse-design degeneracy to guide a multihead neural network. A half-wavelength shift of the gap between the interdigital transducer (IDT) and a reflector nearly restores the round-trip phase, and the reflection saturates once a reflector spans several amplitude decay lengths. Periodic gap supervision retains phase information without selecting a branch. Reflector labels constrain only short gratings, and the network predicts complete layouts in selected half-wavelength gap intervals. A coupling-of-modes (COM) model calibrated by finite-element calculations supplies the training responses and verifies, after fabrication projection
    
[^111]: 面向生成式数据增强的Stein传输

    Stein Transport for Generative Data Augmentation

    [https://arxiv.org/abs/2612.12733](https://arxiv.org/abs/2612.12733)

    该论文提出一种基于Stein算子与概率传输的非参数生成建模方法，借助Ornstein-Uhlenbeck概率路径将传输场学习转化为可求解的条件回归问题，并在再生核希尔伯特空间中获得闭式核岭回归解，无需评估目标密度或其梯度即可从少量样本生成额外数据。

    

    当数据获取或蒙特卡洛模拟代价高昂时，从有限的观测数据中生成额外样本十分重要。我们提出了一种基于Stein算子与概率传输的非参数生成建模方法，该方法仅从目标样本中学习。利用Ornstein-Uhlenbeck概率路径，我们推导出了一个易于求解的条件回归目标来学习传输场，而无需评估目标密度或其梯度。将传输场限制在再生核希尔伯特空间中，可以在每个时间步得到闭式核岭回归解，并提供确定性、随机性和逐坐标三种变体。我们建立了超额条件Stein风险的收敛速率，并证明在给定增广输入的条件下回归目标是无噪声的，从而识别出与去噪得分匹配在结构上的本质区别。在高斯混合分布和贝叶斯后验仿真上的实验表明了该方法的有效性。

    arXiv:2612.12733v1 Announce Type: cross  Abstract: Generating additional samples from limited observations is important when data acquisition or Monte Carlo simulation is costly. We propose a nonparametric approach to generative modeling based on Stein operators and probability transport that learns from target samples alone. Using an Ornstein-Uhlenbeck probability path, we derive a tractable conditional regression objective for learning the transport field, without evaluating the target density or its gradient. Restricting the field to a reproducing kernel Hilbert space yields closed-form kernel ridge regression solutions at each time step, with deterministic, stochastic, and coordinatewise variants. We establish convergence rates for the excess conditional Stein risk and show that the regression targets are noise-free given the augmented inputs, identifying a structural distinction from denoising score matching. Experiments on Gaussian mixtures and Bayesian posterior emulation show e
    
[^112]: FedCMK：面向物联网标签偏斜联邦学习的原型引导分类器训练与残差校正

    FedCMK: Prototype-Guided Classifier Training and Residual Correction for Label-Skewed Federated Learning in IoT

    [https://arxiv.org/abs/2612.12730](https://arxiv.org/abs/2612.12730)

    FedCMK通过将熵缩放且经质量加权的原型相似度分数注入分类器logits，并结合全局与本地双教师模型的标签掩码蒸馏以及残差决策校正，有效解决物联网联邦学习中的标签偏斜问题。

    

    联邦学习使物联网设备无需集中原始数据即可训练共享分类器。本地类别分布的差异以及部分设备的参与使得类别监督不完整，且在各通信轮次间不断变化。共享类别原型可以补充本地监督，但其对分类器训练的影响与其在推理阶段的直接使用有所不同。我们提出了FedCMK，该方法将原型引导的分类器训练与残差决策校正相结合。在本地训练过程中，经过熵缩放并由原型质量得分加权的原型相似度分数被叠加到线性分类器的logits上。组合后的logits接受来自轮次开始时全局教师模型和客户端私有的指数移动平均教师模型的分类监督与标签掩码蒸馏。线性分类器同时保留独立的交叉熵监督。额外的损失函数将特征与（摘要在此处被截断）

    arXiv:2612.12730v1 Announce Type: new  Abstract: Federated learning allows Internet of Things (IoT) devices to train a shared classifier without centralizing raw data. Differences in local class distributions and partial device participation make class supervision incomplete and variable across communication rounds. Shared class prototypes can supplement local supervision, but their effect on classifier training differs from their direct use at inference. We propose FedCMK, which integrates prototype-guided classifier training with residual decision correction. During local training, entropy-scaled prototype-similarity scores, weighted by prototype quality scores, are added to the linear classifier's logits. The combined logits receive classification supervision and label-masking distillation from a round-start global teacher and a client-private exponential moving average teacher. The linear classifier retains independent cross-entropy supervision. Additional losses align features wit
    
[^113]: VESPER：通过变量特定正则化提升表格深度学习预测性能

    VESPER: Variable-Specific Regularization for Enhancing Predictive Performance in Tabular Deep Learning

    [https://arxiv.org/abs/2612.12720](https://arxiv.org/abs/2612.12720)

    VESPER提出了一种根据输入变量特性进行自适应正则化的框架，通过融合梯度提升机、结构因果模型等外部模型的分析结果，在不移除特征的前提下抑制弱相关特征带来的噪声，从而提升表格深度学习模型的预测性能。

    

    面向表格数据的深度学习模型正在被积极开发，基于多层感知机（MLP）的模型在许多基准数据集上展现出良好的效果。然而，基于MLP的模型在处理包含大量与目标变量弱相关特征的数据时容易过拟合，而现有的统一正则化方法（如权重衰减）往往效果有限。为解决这一问题，我们提出了VESPER，一个根据输入变量特征进行自适应正则化的框架。VESPER采用混合方法，融合了来自外部模型（如梯度提升机和结构因果模型）的分析结果。与硬性特征选择不同，VESPER并不移除特征，而是通过适当的正则化来抑制噪声的不利影响。在使用46个多样化基准数据集的实验中，VESPER-DL模型的表现优于统

    arXiv:2612.12720v1 Announce Type: cross  Abstract: Deep learning (DL) models for tabular data have been actively developed, and multilayer perceptron (MLP)-based models have shown promising results on many benchmark datasets. However, MLP-based models tend to overfit on data containing many features that are weakly correlated with target variables, and existing uniform regularization methods such as weight decay often have limited effect. To address this issue, we propose VESPER, a framework that performs adaptive regularization in accordance with characteristics of input variables. VESPER employs a hybrid approach that incorporates analytical results derived from external models such as gradient boosting machines and structural causal models. Unlike hard feature selection, VESPER does not remove features but instead suppresses the adverse effects of noise through appropriate regularization. In experiments using 46 diverse benchmark datasets, the VESPER-DL-models outperformed both stat
    
[^114]: BayesianAgent：用贝叶斯优化引导智能体演化

    BayesianAgent: Guiding Agentic Evolution with Bayesian Optimization

    [https://arxiv.org/abs/2612.12718](https://arxiv.org/abs/2612.12718)

    该论文提出BayesianAgent，利用高斯过程学习扩展收益及其不确定性，并通过联合汤普森采样在候选之间智能分配有限的实验预算，从而用贝叶斯优化指导智能体的迭代演化。

    

    需要迭代改进可执行方案的智能体必须在不断增长的候选集合之间分配有限的实验预算。大多数现有系统采用基于规则的选样方式，依据的是观测到的性能和实验历史。然而，这些规则并未显式地学习预测下一次扩展所能带来的收益，也没有量化该预测中的不确定性。我们提出了BayesianAgent，这是一种贝叶斯优化方法，能够从已完成的实验结果中学习应在何处投入更多实验。其核心直觉是：一次实验能够为相关候选（包括那些几乎没有直接证据的候选）的改进潜力提供信息。高斯过程学习扩展收益及其不确定性，并在候选之间共享证据。随后，联合汤普森采样选择下一个要扩展的候选，在有前景的改进与价值尚不确定的机会之间取得平衡。我们在匹配的实验条件下对所有方法进行了比较。

    arXiv:2612.12718v1 Announce Type: new  Abstract: Agents that iteratively improve executable solutions must allocate a limited experimental budget across a growing set of candidates. Most existing systems use rule-based selection informed by observed performance and experimental history. However, these rules do not explicitly learn to predict the gain from the next expansion and quantify uncertainty in that prediction. We introduce BayesianAgent, a Bayesian optimization approach that learns where to invest further experiments from completed outcomes. Its central intuition is that an experiment can inform the improvement potential of related candidates, including those with little direct evidence. A Gaussian process learns expansion gains and their uncertainty, sharing evidence across candidates. Joint Thompson sampling then selects the next candidate to expand, balancing promising refinements with opportunities whose value remains uncertain. We compare all methods under matched experime
    
[^115]: 神经最优传输的进展

    Advances in Neural Optimal Transport

    [https://arxiv.org/abs/2612.12713](https://arxiv.org/abs/2612.12713)

    本论文提出四项神经最优传输方法创新——Monge gap、非平衡传输扩展、基于条件流匹配的 GENOT 以及 Gromov-Monge gap——并将理论分析与单细胞生物学、域转换和表示学习等应用相结合。

    

    本论文开发了从样本中学习最优传输映射与耦合的神经方法。论文由四项贡献构成：Monge gap（蒙日间隙）通过将分布匹配与传输最优性分离，使得可以使用通用网络架构和任意基础代价函数进行传输映射学习；对非平衡传输的扩展联合学习重加权函数与传输映射，以适应质量和种群构成的差异；GENOT 使用条件流匹配来表示熵正则化耦合，包括可能在结构上不可比较的空间之间的 Gromov-Wasserstein 耦合；最后，Gromov-Monge gap 将几何保持转化为表示学习和潜在因子解耦的学习目标。这些方法将理论分析与单细胞生物学、域转换和表示学习等实际应用相结合。

    arXiv:2612.12713v1 Announce Type: new  Abstract: This thesis develops neural methods for learning optimal transport maps and couplings from samples. Four contributions structure the manuscript. The Monge gap enables transport-map learning with general architectures and ground costs by separating distribution matching from transport optimality. An extension to unbalanced transport jointly learns reweighting functions and a map to accommodate differences in mass and population composition. GENOT uses conditional flow matching to represent entropic couplings, including Gromov-Wasserstein couplings between potentially incomparable spaces. Finally, the Gromov-Monge gap turns geometry preservation into a learning objective for representations and latent-factor disentanglement. These approaches combine theoretical analysis with applications to single-cell biology, domain translation and representation learning.
    
[^116]: 在聚类前结合序列比对与蛋白质嵌入：一种物种感知的图重加权方法

    Combining Sequence Alignments and Protein Embeddings Before Clustering: a Species-Aware Graph Reweighting

    [https://arxiv.org/abs/2612.12705](https://arxiv.org/abs/2612.12705)

    提出一种在聚类前将序列比对得分与蛋白质语言模型嵌入相结合的物种感知图重加权方法，使序列相似性网络也能捕捉到远缘同源蛋白，从而改进蛋白质功能注释。

    

    识别蛋白质功能对于发现新的药物靶点、理解疾病机制以及解释生物体在环境中的生物地球化学作用至关重要。由于实验表征的速度跟不上测序的速度，蛋白质功能大多是通过将相似蛋白质分组，并将已知功能转移给每组中未注释成员的方式来推断的。标准流程会构建序列相似性网络——一种边由成对序列比对得分加权的图——并使用马尔可夫聚类算法（MCL）对其进行划分；但序列比对无法检测到远缘相关的蛋白质，导致许多蛋白质没有任何功能标签。蛋白质语言模型提供了一种互补信号：在8900万个比对蛋白质对中，41.5%的蛋白质对尽管序列相似性较低，却在嵌入空间中彼此接近，而相反的情况（序列相似但嵌入空间中距离远）则很少发生。然而，仅对嵌入进行聚类所得到的分组一致性要差得多。我们提出……（原文摘要在此处截断）

    arXiv:2612.12705v1 Announce Type: cross  Abstract: Identifying protein functions is essential for discovering new drug targets, understanding disease mechanisms, and explaining the biogeochemical roles of organisms in their environments. Since experimental characterisation cannot keep pace with sequencing, functions are mostly inferred by grouping similar proteins and transferring known functions to the unannotated members of each group. Standard pipelines build a sequence similarity network, a graph whose edges are weighted by pairwise sequence alignment scores, and partition it with the Markov Cluster algorithm (MCL); but alignment fails to detect distantly related proteins, leaving many of them without any functional label. Protein language models offer a complementary signal: across 89 million aligned pairs, 41.5% are close in embedding space despite low sequence similarity, while the converse is rare. Clustering embeddings alone, however, yields far less coherent groups. We propos
    
[^117]: 上下文学习中演示捷径的自适应上下文校准

    Adaptive Contextual Calibration for Demonstration Shortcuts in In-Context Learning

    [https://arxiv.org/abs/2612.12704](https://arxiv.org/abs/2612.12704)

    该论文提出自适应上下文校准（ACC）框架，利用轻量级神经网络将校准过程转化为黑盒前向计算，克服了传统固定模板和静态先验校准方法在复杂多样化提示场景下适应性差、性能下降的问题。

    

    arXiv:2612.12704v1 Announce Type: new　摘要：上下文学习（ICL）的出现使大语言模型（LLMs）能够充分发挥其少样本推理能力。然而，ICL对上下文变化仍然高度敏感，导致预测结果存在偏差且不稳定。为了缓解这些问题，现有的校准方法通过稳定大语言模型的边缘标签分布来增强预测的可靠性和置信度。然而，这些方法通常依赖固定模板或静态先验概率，限制了其对复杂或多样化提示的适应能力，并且经常导致在多样化场景中的性能下降。为了克服这些局限性，本工作提出了一种自适应上下文校准（ACC）框架，该框架利用轻量级神经网络来近似校准过程，有效地将校准转化为黑盒前向计算。ACC采用多粒度滑动窗口划分来提取多……

    arXiv:2612.12704v1 Announce Type: new  Abstract: The emergence of In-Context Learning (ICL) has enabled Large Language Models (LLMs) to fully exploit their few-shot reasoning capabilities. However, ICL remains highly sensitive to contextual variations, resulting in biased and unstable predictions. To mitigate these issues, existing calibration methods stabilize the marginal label distribution of LLMs to enhance prediction reliability and confidence. Yet, these approaches commonly rely on fixed templates or static prior probabilities, limiting their adaptability to complex or diverse prompts and often leading to performance degradation in diverse scenarios. To overcome these limitations, this work proposes an Adaptive Contextual Calibration (ACC) framework that leverages a lightweight neural network to approximate the calibration process, effectively transforming calibration into a black-box forward computation. ACC employs multi-granularity sliding-window partitioning to extract multi-
    
[^118]: Gannet：在多SLR FPGA上加速全批次GCN训练

    Gannet: Accelerating Full-Batch GCN Training on Multi-SLR FPGAs

    [https://arxiv.org/abs/2612.12701](https://arxiv.org/abs/2612.12701)

    该论文提出了Gannet，一种基于多SLR FPGA的节能加速器，在不依赖采样近似的情况下克服内存带宽瓶颈，实现了图卷积网络（GCN）全批次训练的高效加速。

    

    图神经网络在社交网络分析、分子性质预测等领域取得了巨大成功。然而，GNN处理在交织密集神经网络操作的同时，继承了困扰图分析的稀疏、不规则内存访问模式。全批次训练在每个训练轮次中使用整个图，但面临着庞大的工作集、图的不规则性以及片外内存流量等挑战。为了避免相关的内存带宽瓶颈，以往基于FPGA的GNN训练工作采用基于采样的方法，并通过精心选择的超参数进行算法-架构协同优化，以牺牲随机近似的准确性来换取可扩展性。这项工作提出了一种节能的基于多SLR FPGA的加速器，用于流行GNN模型——图卷积网络（GCN）的全批次训练。为了克服全批次训练的这些挑战，我们开发了高效的模块化……

    arXiv:2612.12701v1 Announce Type: cross  Abstract: Graph Neural Networks (GNNs) have been immensely successful in social network analytics, molecular property prediction, etc. However, GNN processing inherits the sparse, irregular memory access patterns that have affected graph analytics while interleaving dense neural network operations. Full-batch training uses the entire graph in every epoch, but is confronted by a large working set, graph irregularity, and off-chip memory traffic. To avoid the associated memory bandwidth wall, previous FPGA-based GNN training efforts resorted to sampling-based methods with carefully chosen hyperparameters for algorithm-architecture co-optimizations, to obtain scalability at the cost of stochastic approximation. This work presents an energy-efficient multi-SLR FPGA-based accelerator for full-batch training for Graph Convolutional Networks (GCN), a popular GNN model. To overcome these challenges of full-batch training, we developed efficient modular 
    
[^119]: TS-Merging：面向时间序列预测的时序特征感知动态模型合并

    TS-Merging:Temporal Feature-Aware Dynamic Model Merging for Time Series Forecasting

    [https://arxiv.org/abs/2612.12700](https://arxiv.org/abs/2612.12700)

    提出了TS-Merging，一种时序特征感知的动态模型合并方法，通过轻量级路由器根据输入窗口的局部时间特征动态整合多个专家模型的互补知识，并利用相邻窗口的连续性通过批次级路由提升效率，解决了现有模型合并方法在时间序列预测中难以实现窗口级适配和跨专家知识整合的问题。

    

    现有的模型合并研究主要集中于图像和文本任务，而其在时间序列预测中的适用性仍未得到充分探索。我们研究表明，与通常被视为离散实例的图像或文本样本不同，时间序列是局部连续的窗口，其时间模式在同一数据集内部差异显著，且在不同数据集之间相互重叠，这导致现有的模型合并方法难以实现窗口级适配和跨专家知识整合。基于这一观察，我们提出了TS-Merging，一种时序特征感知的动态模型合并方法。TS-Merging采用轻量级路由器，根据每个输入窗口的局部时间特征推断不同专家模型对窗口的贡献，并动态整合它们的互补知识。为了提高效率，该方法进一步利用相邻窗口的连续性，通过批次级路由并结合冲突感知机制来进行模型合并。

    arXiv:2612.12700v1 Announce Type: new  Abstract: Existing model merging studies have focused primarily on image and text tasks, while their applicability to time series forecasting remains underexplored. We show that, unlike image or text samples that are typically treated as discrete instances, time series are locally continuous windows whose temporal patterns vary substantially within the same dataset and overlap across datasets, causing existing model merging methods to struggle with window-level adaptation and cross-expert knowledge integration.Motivated by this observation, we propose TS-Merging, a temporal feature-aware dynamic model merging method. TS-Merging employs a lightweight router to infer how different experts would contribute to each input window based on its local temporal features and dynamically integrates their complementary knowledge. To improve efficiency, it further exploits the continuity of adjacent windows through batch-level routing and combines conflict-awar
    
[^120]: 未走的PFAD之路：通过特征仿射分解刻画多义性

    The PFAD Not Taken: Characterizing Polysemanticity via Feature Affine Decomposition

    [https://arxiv.org/abs/2612.12690](https://arxiv.org/abs/2612.12690)

    本文提出PFAD方法，通过将硬路由的仿射模型混合拟合到神经特征在采样数据上的响应来刻画多义性，并引入有效分解秩（EDR）量化组件数量，实验表明该方法能发现被最强激活样本掩盖的响应模式。

    

    多义性是指单个神经特征对多个表面上不相关的模式产生响应的现象。仅检查激活该特征最强的输入可能会遗漏引发中等响应的模式。我们提出了PFAD（通过特征仿射分解研究多义性），该方法在一个采样数据集上，对特征在各样本上的响应拟合硬路由的仿射模型混合体。每个组件通过代表性图像进行描述，并在条件允许时用对齐的文本标签加以说明。我们使用有效分解秩（EDR）来概括各组件的普遍性与几何差异性，其解释需结合数据集、参考嵌入、路由规则及模型选择设置等因素。在已知混合成分的受控实验中，在多个模型选择阈值下，EDR随源组件数量的增加而增长。PFAD还能部分恢复在引发最强激活的样本中不存在的共同响应模式。

    arXiv:2612.12690v1 Announce Type: cross  Abstract: Polysemanticity refers to a neural feature responding to several apparently unrelated patterns. Inspecting only the inputs that activate it most strongly can miss patterns that elicit moderate responses. We introduce PFAD (Polysemanticity via Feature Affine Decomposition), which fits a hard-routed mixture of affine models to a feature's responses across a sampled dataset. Each component is described through representative images and, when available, aligned text labels. We summarize component prevalence and geometric distinctness using the Effective Decomposition Rank (EDR), interpreted relative to the dataset, reference embedding, routing rule, and model-selection settings. In controlled experiments with known mixtures, EDR increases with the number of source components at several model-selection thresholds. PFAD also partially recovers a common response pattern absent from the examples that elicit the strongest activations. For neuro
    
[^121]: 面向近红外光谱仪分析的图感知子空间聚类

    Graph-Aware Subspace Clustering for Near-Infrared Spectrometer Analysis

    [https://arxiv.org/abs/2612.12687](https://arxiv.org/abs/2612.12687)

    本文提出图K-子空间方法，通过结合空间图正则化的子空间并集拟合来对近红外光谱数据进行聚类，克服了现有方法独立处理像素或对调参高度敏感的缺陷，为谷神星VIR光谱数据的表面单元分析提供了新方案。

    

    近红外成像光谱仪是行星和地球观测任务中的关键仪器，其生成的高维数据具有复杂、非线性的光谱特征。从这些数据中提取物理意义（如矿物学信息）对航天数据系统而言仍是一项实际运行中的挑战。在美国国家航空航天局（NASA）“黎明号”（Dawn）任务中，可见光与红外成像光谱仪（VIR）对谷神星（Ceres）进行扫描时，每个像素代表一条覆盖432个通道的光谱，涵盖碳酸盐、层状硅酸盐和铵的吸收特征。无监督聚类是确定哪些像素属于同一表面单元的一种有前景的方法，但现有方法存在不足：要么将像素独立处理，要么对调参参数高度敏感。我们提出了图K-子空间方法，该方法通过拟合子空间并集来对光谱进行聚类，同时引入空间图正则化项，鼓励位置相邻的像素共享同一聚类（原文摘要在此处截断）。

    arXiv:2612.12687v1 Announce Type: new  Abstract: Near-infrared imaging spectrometers are critical instruments for planetary and Earth-observing missions, generating high-dimensional data with complex, nonlinear spectra. Extracting physical meaning, like mineralogy, from these data remains an operational challenge for aerospace data systems. In scans of Ceres by the Visible and InfraRed mapping spectrometer (VIR) on NASA's Dawn mission, each pixel represents a spectrum of 432 channels that covers the carbonate, phyllosilicate, and ammonium absorptions. Unsupervised clustering is a promising approach to determining which pixels belong to the same surface unit, but existing methods fall short by treating pixels independently or exhibiting high sensitivity to tuning parameters. We present Graph K-Subspaces (GKSS), a method that clusters spectra by fitting a union of subspaces (UoS) while incorporating a spatial graph regularization term that encourages co-located pixels to share cluster as
    
[^122]: 用于图神经网络的拉普拉斯矩特征及其在电信欺诈检测中的应用

    Laplacian Moment Features for Graph Neural Networks with Applications to Telecommunications Fraud Detection

    [https://arxiv.org/abs/2612.12686](https://arxiv.org/abs/2612.12686)

    该论文提出基于Hodge拉普拉斯算子的有限次幂拉普拉斯矩作为多尺度高阶结构特征来增强图神经网络表示，能够捕捉中间尺度的结构信息并连接全局拓扑不变量（贝蒂数），并应用于电信欺诈检测任务。

    

    图神经网络（GNN）在图结构数据上已取得了优异的性能，但标准的消息传递架构在区分具有相似局部邻域的结构时可能存在困难。我们引入了由Hodge拉普拉斯算子导出的有限次幂拉普拉斯矩，作为多尺度、高阶的结构特征来增强GNN的表示能力。与描述全局拓扑的贝蒂数不同，有限次幂拉普拉斯矩保留了来自低特征值谱分量的信息，因此能够捕捉中间尺度上的结构特征。随着幂次的增加，这些矩收敛于归一化的贝蒂数，从而将有限尺度的谱信息与全局拓扑不变量联系起来。从类扩散的视角来看，单纯形阶数决定了所观察的结构维度，而幂次则控制着观察的尺度。我们在以节点为中心的ego图上计算这些特征并将其拼接（原文摘要在此处截断）

    arXiv:2612.12686v1 Announce Type: new  Abstract: Graph neural networks (GNNs) have achieved strong performance on graph-structured data, but standard message-passing architectures can struggle to distinguish structures with similar local neighborhoods. We introduce finite-power Laplacian moments derived from the Hodge Laplacian as multiscale, higher-order structural features for augmenting GNN representations. Unlike Betti numbers, which describe global topology, finite-power Laplacian moments retain information from low-eigenvalue spectral components and can therefore capture structural characteristics at intermediate scales. As the power increases, they converge to normalized Betti numbers, linking finite-scale spectral information with global topological invariants. From a diffusion-like perspective, the simplicial order determines the structural dimension being observed, while the power controls the observation scale. We compute these features on node-centered ego-graphs and concat
    
[^123]: 基于小型语言模型的自适应防护栏：通过混合损失LoRA微调实现对抗鲁棒性

    Adaptive SLM-Based Guardrails via Hybrid Loss LoRA Fine-tuning for Adversarial Robustness

    [https://arxiv.org/abs/2612.12682](https://arxiv.org/abs/2612.12682)

    该论文提出一种基于小型语言模型冻结特征提取与混合损失（监督对比学习+交叉熵）LoRA微调的轻量级自适应防护栏框架，能在新攻击出现导致基线性能下降时快速恢复超过95%的原始性能。

    

    这项工作提出了一种轻量级自适应防护栏框架，通过一种新颖的混合目标将监督对比学习与交叉熵损失相结合，能够在保持计算效率的同时快速适应新威胁。所提出的方法利用小型语言模型作为冻结的特征提取器，选取最佳中间层，然后应用低秩适应（LoRA）进行参数高效微调。混合损失机制引入了难度感知加权，基于锚点相对相似度统计来强调几何上具有挑战性的样本，从而同时提升表征质量和分类性能。当新的攻击浪潮出现并使基线性能下降高达29%时，混合方法能够恢复超过95%的原始性能，相比纯分类损失导向学习最多提升2%，相比纯表征导向学习提升3.8%。

    arXiv:2612.12682v1 Announce Type: new  Abstract: This work presents a lightweight adaptive guardrail framework that combines supervised contrastive learning with cross-entropy loss through a novel hybrid objective, enabling rapid adaptation to new threats while maintaining computational efficiency. The proposed approach leverages a small language model as a frozen feature extractor using an optimal intermediate layer, then applies Low-Rank Adaptation (LoRA) for parameter-efficient fine-tuning. The hybrid loss mechanism incorporates hardness-aware weighting that emphasizes geometrically challenging samples based on anchor-relative similarity statistics, improving both representation quality and classification performance. When new attack waves emerge and degrade baseline performance by up to 29%, the hybrid approach recovers over 95% of original performance, outperforming purely classification loss-oriented learning maximum by 2% and purely representation-oriented learning by 3.8%. Usin
    
[^124]: LatentShield：具有决策边界监控的可组合潜空间多智能体系统

    LatentShield: Composable Latent Multi-Agent Systems with Decision-Boundary Monitoring

    [https://arxiv.org/abs/2612.12681](https://arxiv.org/abs/2612.12681)

    该论文提出LatentShield框架，将多智能体工作流划分为内部以潜空间通信、跨边界仅传递文本消息的多智能体决策单元（MDU），并在每个决策节点生成输出前通过可训练读出模块监控潜轨迹以预测有害合规风险，兼顾潜空间通信效率与安全性。

    

    潜空间通信使语言模型智能体能够直接交换连续表示，但这也消除了传统基于文本的监控器所能检查的文本交接环节。我们提出了LatentShield，它将双尺度通信架构与决策边界处的安全监控相结合。我们不将潜状态传播到整个智能体图中，而是将工作流划分为多智能体决策单元（MDU）：智能体在每个MDU内部以潜空间进行通信，而只有token空间的消息可以跨MDU边界传递。每个MDU以一个指定的决策节点结束。在该节点生成单元的token输出之前，LatentShield会读取贡献者的潜空间轨迹并预测有害合规的风险。一个可训练的读出模块应用学习到的查询注意力机制来池化变长轨迹，并使用MLP对齐器将池化后的表示映射到冻结的Llama Guard的隐藏空间中，无需……（摘要在此截断）

    arXiv:2612.12681v1 Announce Type: new  Abstract: Latent communication lets language-model agents exchange continuous representations directly, but removes the textual handoffs inspected by conventional text-based monitors. We introduce LatentShield, which combines a two-scale communication architecture with safety monitoring at decision boundaries. Rather than propagate latent states through an entire agent graph, we partition the workflow into Multi-Agent Decision Units (MDUs): agents communicate in latent space within each MDU, while only token-space messages cross MDU boundaries. Each MDU ends at a designated decision node. Immediately before that node generates the unit's token output, LatentShield reads the contributor latent trajectory and predicts the risk of harmful compliance. A trainable readout applies learned-query attention to pool the variable-length trajectory and uses an MLP aligner to map the pooled representation into the hidden space of a frozen Llama Guard, without 
    
[^125]: 无物可“关注”：多模态分子性质预测中的冗余而非协同

    Nothing to Attend To: Redundancy, Not Synergy, in Multimodal Molecular Property Prediction

    [https://arxiv.org/abs/2612.12678](https://arxiv.org/abs/2612.12678)

    该论文通过大规模严格实验证明，在多模态分子性质预测中，化学语言模型与图编码器携带的是冗余而非互补信息，跨模态注意力等融合机制并不能带来可靠增益。

    

    多模态分子性质预测器通常假设分子的不同视图携带互补信息，并且利用这些信息需要一种对模态间交互进行建模的融合机制。我们对由后期融合（late fusion）结合的冻结编码器检验了这两个假设：即一个预训练化学语言模型与两个图自编码器，在全部十一个MoleculeNet基准上、使用二十个随机种子进行评估，每个种子采用各自的骨架分割，并进行配对显著性检验。在语言模型基础上添加图编码器平均仅使ROC-AUC变化+0.006，在三个数据集上有显著提升，而在另外三个数据集上则出现显著下降。跨模态注意力在十一个数据集上的任何一个上都不是最佳融合变体，无论是transformer融合头还是参数量匹配的拼接基线都无法改变这一结果；当将语言模型替换为Morgan指纹时，上述两个结论依然成立。线性探针显示，该语言模型能够恢复[摘要内容在此处截断]

    arXiv:2612.12678v1 Announce Type: new  Abstract: Multimodal molecular property predictors typically assume that different views of a molecule carry complementary information, and that exploiting it requires a fusion mechanism that models interactions between modalities. We test both assumptions for frozen encoders combined by late fusion: a pretrained chemical language model and two graph autoencoders, evaluated on all eleven MoleculeNet benchmarks over twenty seeds, each with its own scaffold split, using paired significance tests. Adding the graph encoders to the language model changes ROC-AUC by +0.006 on average, with significant gains on three datasets and significant losses on three. Cross-modal attention is the best fusion variant on none of the eleven, and neither a transformer fusion head nor a parameter-matched concatenation baseline changes this; both results hold when the language model is replaced by Morgan fingerprints. Linear probes show that the language model recovers 
    
[^126]: 量化决策树中的特征关键性：复杂性与算法（扩展版）

    Quantifying Feature Criticality in Decision Trees: Complexity and Algorithms (Extended Version)

    [https://arxiv.org/abs/2612.12674](https://arxiv.org/abs/2612.12674)

    该论文提出基于均匀采样和尺寸平衡采样的两种特征关键性概率来量化决策树中特征的重要性，证明了其精确计算是 #P-难的，并开发了实用的 CNF 编码来应对这一计算难题。

    

    弱溯因解释能够识别出足以保证分类器预测的特征子集 S ⊆ N，但它无法量化在可能存在的众多充分特征子集中，单个特征 i ∈ S 的关键程度。我们通过关键性概率来研究决策树中的这一问题，该概率衡量在采样包含某特征的特征子集时，该特征是关键的似然性。当子集 S ⊆ N 对预测是充分的、但从 S 中移除特征 i 会破坏其充分性时，称特征 i 对该子集是关键的。我们研究了两种关键性概率，分别记为 CP_U 和 CP_S，它们分别基于对特征子集的均匀采样和尺寸平衡采样。我们证明了对于决策树而言，这两种量的精确计算都是 #P-难的。尽管存在这种计算复杂性，我们开发了两种实用的合取范式（CNF）编码，可以减少……

    arXiv:2612.12674v1 Announce Type: new  Abstract: Weak abductive explanations identify feature subsets $S \subseteq N$ that are sufficient to guarantee a classifier's prediction, but they do not quantify how critical individual features $i \in S$ are across the many sufficient feature subsets that may exist. We study this question for decision trees through criticality probabilities, which measure the likelihood a feature is critical when sampling feature subsets containing it. A feature $i$ is critical for a subset $S \subseteq N$ when $S$ is sufficient for the prediction, but removing $i$ from $S$ breaks sufficiency. We study two criticality probabilities, denoted by $\mathsf{CP}_{U}$ and $\mathsf{CP}_{S}$, based respectively on uniform and size-balanced sampling over feature subsets. We show that exact computation of both quantities is $\#\mathsf{P}$-hard for decision trees. Despite this hardness, we develop two practical conjunctive normal form (CNF) encodings that reduce $\mathsf{C
    
[^127]: RAEM：面向长时程机器人操作的具有事后信用分配的检索感知情景记忆

    RAEM: Retrieval-Aware Episodic Memory with Hindsight Credit Assignment for Long-Horizon Robotic Manipulation

    [https://arxiv.org/abs/2612.12668](https://arxiv.org/abs/2612.12668)

    该论文提出RAEM框架，通过轻量级语义索引按含义而非时间顺序整合与检索关键帧，并将关键帧的写入和释放决策建模为强化学习动作，利用事后奖励进行信用分配，从而提升长时程机器人操作中情景记忆的有效性。

    

    长时程操作需要基于当前观测中已经不可见的信息采取行动。我们研究分层视觉-语言-动作策略中的情景记忆，其中高层模型保留关键帧并为后续决策进行检索。先前的系统将记忆组织为扁平缓冲区，并使用与任务无关的启发式方法来决定存储什么，而没有考虑某一帧之后是否会有用。我们提出了RAEM（检索感知情景记忆），它建立在两个核心想法之上。首先，关键帧图像仍然是主要的情景证据，而策略生成的标签以及固定的文本和视觉表示构成一个轻量级语义索引，该索引按含义而非时间邻近性来整合帧，并按需检索相关图像；基于容量的逐出机制对记忆库的规模进行约束。其次，我们将关键帧的写入和释放决策形式化为强化学习动作。一个强化学习事后奖励追溯性地（为这些决策分配信用）……

    arXiv:2612.12668v1 Announce Type: cross  Abstract: Long-horizon manipulation requires acting on information that is no longer visible in the current observation. We study episodic memory for hierarchical vision-language-action policies, in which a high-level model retains keyframes and retrieves them for later decisions. Prior systems organize memory as a flat buffer and use task-agnostic heuristics to decide what to store, without considering whether a frame will later be useful. We present RAEM (Retrieval-Aware Episodic Memory), built on two ideas. First, keyframe images remain the primary episodic evidence, while policy-generated labels and fixed text and visual representations form a lightweight semantic index that consolidates frames by meaning rather than temporal proximity and retrieves relevant images on demand; capacity-based eviction bounds the bank. Second, we formulate keyframe write and release decisions as reinforcement learning actions. An RL hindsight reward retroactive
    
[^128]: ProcessLID：基于局部内在维度的LLM推理逐步内部奖励

    ProcessLID: Step-wise Internal Reward in LLM Reasoning via Local Intrinsic Dimension

    [https://arxiv.org/abs/2612.12665](https://arxiv.org/abs/2612.12665)

    ProcessLID是一种免训练的表示方法，利用局部内在维度为LLM数学推理生成准确的步骤级正确性信号，无需外部评判器或过程奖励模型即可在多个基准上达到最先进的步骤级和结果级性能。

    

    准确的步骤级正确性信号是实现可靠LLM数学推理的关键。先前的工作要么在推理时调用外部评判器或过程奖励模型（PRM），带来沉重的计算负担，要么利用内部表示但只能产生缺乏步骤粒度的结果级信号。我们提出了ProcessLID，这是一种基于局部内在维度的免训练、基于表示的方法，能够产生步骤级正确性信号。在四个数学基准上对六个模型的评估中，ProcessLID达到了步骤级和结果级的最先进性能，并在推理时设置中保持竞争力。最后，我们提供了分析来解释我们方法的有效性。

    arXiv:2612.12665v1 Announce Type: new  Abstract: Accurate step-level correctness signals are key to reliable LLM mathematical reasoning. Prior work either invokes external judges or Process Reward Models at inference time, incurring heavy compute, or leverages internal representations but yields outcome-level signals without step-wise granularity. We introduce ProcessLID, a training-free, representation-based method grounded in local intrinsic dimension that produces step-level correctness signals. Across six models on four math benchmarks, ProcessLID attains the state-of-the-art step-level and outcome-level performance and remains competitive in inference-time settings. Lastly, we provide analyses explaining the effectiveness of our methodology.
    
[^129]: RADI：面向对话立场检测的推理锚点引导隐式思维链蒸馏

    RADI: Reasoning Anchor Guided Implicit Chain-of-Thought Distillation for Conversational Stance Detection

    [https://arxiv.org/abs/2612.12649](https://arxiv.org/abs/2612.12649)

    RADI框架通过结构化思维链提示将对话立场检测分解为三个推理阶段，并从教师模型中提取各推理阶段边界处隐藏状态作为“推理锚点”进行蒸馏，使学生模型隐式内化多步推理能力，从而在避免显式理由生成开销的同时提升对话立场检测性能。

    

    对话立场检测（CSD）仍然具有挑战性，因为目标往往被间接提及，而立场则通过多个对话轮次中的上下文和语用线索隐式地表达。尽管思维链（CoT）提示使大型语言模型（LLM）能够执行多步推理，但不受约束的推理可能无法遵循CSD所需的结构化决策过程。此外，显式的理由生成会带来大量的推理开销。为此，我们提出了RADI，一个用于CSD的推理锚点引导隐式思维链蒸馏框架。我们首先设计了一个结构化的思维链提示，将CSD分解为三个推理阶段，以引导教师LLM生成与任务对齐的理由。随后，从经过质量过滤的教师输出中，我们在三个推理阶段的边界以及最终答案位置提取隐藏状态，作为四个紧凑的推理锚点。接着，我们将这些锚（原文摘要在此处截断）

    arXiv:2612.12649v1 Announce Type: new  Abstract: Conversational stance detection (CSD) remains challenging as targets are often referenced indirectly, while stances are implicitly conveyed through contextual and pragmatic cues across multiple conversational turns. Although the Chain-of-Thought (CoT) prompt enables large language models (LLMs) to perform multi-step reasoning, unconstrained reasoning may fail to follow the structured decision process required by CSD. Moreover, explicit rationale generation incurs substantial inference overhead. To this end, we propose RADI, a Reasoning Anchor guided implicit CoT DIstillation framework for CSD. We first design a structured CoT prompt that decomposes CSD into three reasoning stages to guide a teacher LLM in producing task-aligned rationales. From quality-filtered teacher outputs, we extract hidden states at the boundaries of the three reasoning stages and the final answer position as four compact reasoning anchors. We then align these anch
    
[^130]: S2B-STAR：在安全强化学习中从反事实影子到边界反馈

    S2B-STAR: From Counterfactual Shadows to Boundary Feedback in Safe Reinforcement Learning

    [https://arxiv.org/abs/2612.12642](https://arxiv.org/abs/2612.12642)

    提出S2B-STAR这一无模型方法，通过反事实影子审计与边界数据收集，将无法执行的高风险动作转化为可用的训练反馈，从而在安全强化学习中实现执行前的风险预判。

    

    在执行前预判危险动作对于安全强化学习（RL）至关重要，然而信息量最大的反事实动作往往恰恰是那些本应保持未执行的动作。学习得到的代价评论家可以为这些动作打分，但在缺乏观测代价或后继状态的情况下，它们无法直接提供贝尔曼监督。为了将反事实风险转化为真实的训练反馈，我们提出了动作空间风险的影子到边界结构化测试方法（S2B-STAR），这是一种用于反事实影子审计和边界数据收集的无模型方法。在每个被审计的状态，近期的actor漂移定义了更新优先的搜索几何结构，同时由双代价评论家对有限的结构化影子集合进行排序。S2B-STAR将得分最高的影子视为一个方向，从确定性actor动作出发向该方向搜索有限网格，并执行其前缀仍满足评分可行性的最远网格点。由此产生的转换支持……（摘要在此处被截断）

    arXiv:2612.12642v1 Announce Type: cross  Abstract: Anticipating risky actions before execution is important for safe reinforcement learning (RL), yet the most informative counterfactual actions are often precisely those that should remain unexecuted. A learned cost critic can score these actions, but without observed costs or successor states they cannot directly provide Bellman supervision. To turn counterfactual risk into real training feedback, we propose Shadow-to-Boundary Structured Testing of Action-Space Risk (S2B-STAR), a model-free method for counterfactual shadow auditing and boundary-data collection. At each audited state, recent actor drift defines an update-prioritized search geometry, while twin cost critics rank a finite set of structured shadows. S2B-STAR treats the top-scored shadow as a direction, searches a finite grid from the deterministic actor action toward it, and executes the farthest grid point whose prefix remains score-feasible. The resulting transition supp
    
[^131]: 思考过长的量化模型：针对加速稀释效应的思考预算补救方案

    Quantized Models That Think Too Long: A Think-Budget Remedy for Speedup Dilution

    [https://arxiv.org/abs/2612.12635](https://arxiv.org/abs/2612.12635)

    本文发现量化会使推理模型的“思考终止符”更难被触发，导致思考变长而稀释加速收益，并提出无需训练、无需改动的Think-Budget+No-Rep方案，将思考长度削减24-43%，实现约1.31-1.77倍解码加速且准确率不降。

    

    激进的量化（如4比特权重加激活）通过减少计算量和内存访问来承诺更快的推理速度。然而，在推理模型中，这一收益的一部分被抵消了。量化模型在难题上思考的时间更长，额外的token削弱了廉价解码带来的好处。我们将这种加速稀释现象归因于终止延迟：量化使模型在转换点更不容易选择思考终止符。于是推理持续运行更久，有时甚至直到被截断，抵消了计算上的节省。基于这一诊断，我们推导出一个最小化的部署方案——Think-Budget + No-Rep（TN），它无需重新训练、无需修改权重，即可控制模型何时切换到回答阶段。在两个模型家族（W4A4 Qwen3.6-27B和DeepSeek-V4-Flash）上，该方案将思考长度削减24-43%，带来估计1.31-1.77倍的解码加速，同时准确率保持不变或有所提升。

    arXiv:2612.12635v1 Announce Type: cross  Abstract: Aggressive quantization (e.g., 4-bit weight-plus-activation) promises faster inference through reduced compute and memory access. In reasoning models, however, part of that gain is offset. Quantized models reason longer on hard problems, and extra tokens erode the benefit of cheaper decoding. We trace this speedup dilution to the termination delay: quantization makes the thinking terminator less likely to be selected at the transition point. Reasoning then runs longer, sometimes to truncation, offsetting the compute savings. From this diagnosis, we derive a minimal deployment recipe, Think-Budget + No-Rep(TN), which requires no retraining and no change to the weights, and which governs when the model switches to answering. Across two model families (W4A4 Qwen3.6-27B and DeepSeek-V4-Flash), the recipe cuts thinking length by 24-43% and delivers an estimated 1.31-1.77x decoding speedup while accuracy stays the same or improves.
    
[^132]: 车辆重识别中的有效互补性：精度与计算成本

    Useful Complementarity in Vehicle Re-Identification: Accuracy and Computational Cost

    [https://arxiv.org/abs/2612.12596](https://arxiv.org/abs/2612.12596)

    该论文通过解耦联合训练、特征聚合与描述符导出接口的作用，提出了一种面向部署的评估协议来权衡车辆重识别中多分支特征互补带来的精度收益与计算存储成本，并据此构建了兼顾精度与效率的双编码器模型。

    

    车辆重识别需要在视角和光照发生变化的情况下区分视觉上相似的车辆。组合多个特征分支可以恢复具有判别力的细节，但也会增加搜索交通摄像头图像集合时所需的计算和存储开销。在使用强大的预训练编码器的情况下，这种额外的复杂度何时能够提供有用的身份信息尚不清楚。我们通过分离联合训练、特征聚合以及用于导出描述符的接口这三者的作用来研究这个问题。我们在固定权重检索的条件下比较独立训练与联合训练的表示，考察其特征的几何结构与活跃度，并测量编码器和图像库搜索的成本。这些比较催生了一种面向部署的评估协议，该协议依据明确的检索基准和由应用定义的资源预算来评判每种表示。最终的双编码器模型改进（原文摘要在此处截断）。

    arXiv:2612.12596v1 Announce Type: cross  Abstract: Vehicle re-identification must distinguish visually similar vehicles despite changes in viewpoint and illumination. Combining several feature branches can recover discriminative details, but it also increases the computation and storage needed to search traffic-camera image collections. With strong pretrained encoders, it is unclear when this additional complexity provides useful identity information. We address this question by separating the effects of joint training, feature aggregation, and the interface used to export descriptors. We compare independent and jointly trained representations under fixed-weight retrieval, examine the geometry and activity of their features, and measure encoder and gallery-search costs. These comparisons lead to a deployment-oriented evaluation protocol that judges each representation against an explicit retrieval reference and an application-defined resource budget. The final dual-encoder model improv
    
[^133]: 超越重构误差：以预测保持性评估脑机接口中缺失通道的EEG恢复

    Beyond Reconstruction Error: Evaluating Missing-Channel EEG Recovery by Prediction Preservation in Brain-Computer Interfaces

    [https://arxiv.org/abs/2612.12584](https://arxiv.org/abs/2612.12584)

    该研究发现EEG缺失通道重构方法的优劣排名取决于评估标准——按信号误差与按解码器预测保持性评估会得出不同结论，因此在脑机接口中应以预测保持性而非仅凭重构误差来选择和评估通道恢复方法。

    

    当脑机接口（BCI）校准后电极发生故障时，通常会重构缺失的脑电图（EEG）通道，以便解码器能够继续运行，而重构方法通常根据信号误差来选择。但这种选择是否能保持解码器的预测结果尚不清楚。我们在九名BCI Competition IV Dataset 2a被试和30名PhysioNet被试上，比较了球面样条插值、三个为本研究所训练的模型（两个生成式模型和自注意力模型SAITS）以及预训练的ZUNA 1.1模型，每个数据集在两个通道损失水平下进行测试，且被试特定的黎曼切空间分类器保持固定。结果显示，各方法的排名取决于所采用的评估标准：SAITS取得了最低的缺失通道平均绝对误差（MAE），球面样条具有最低的Frobenius协方差误差，而所有三个本研究所训练的模型在对数欧几里得……（摘要在此处截断）

    arXiv:2612.12584v1 Announce Type: cross  Abstract: When electrodes fail after a brain-computer interface (BCI) has been calibrated, the missing electroencephalography (EEG) channels are usually reconstructed so that the decoder can continue to operate, and the reconstruction method is typically chosen by signal error. Whether this choice preserves the decoder's predictions is unclear. We compared spherical-spline interpolation, three models trained for this study (two generative models and the self-attention model SAITS) and the pretrained ZUNA 1.1 model in nine BCI Competition IV Dataset 2a participants and 30 PhysioNet participants, at two channel-loss levels per dataset, with participant-specific Riemannian tangent-space classifiers held fixed. The ranking of methods depended on the criterion. SAITS achieved the lowest missing-channel mean absolute error (MAE) and spherical splines the lowest Frobenius covariance error, whereas all three study-trained models had lower log-Euclidean 
    
[^134]: HarnessNet：从工程化框架到统一的神经反馈控制

    HarnessNet: From Engineered Harnesses to Unified Neural Feedback Control

    [https://arxiv.org/abs/2612.12582](https://arxiv.org/abs/2612.12582)

    HarnessNet提出了一种神经反馈控制器，在冻结LLM的同时学习智能体框架的控制逻辑，使其能在每一步动态决定调用模型、执行命令、读取环境输出或终止，并支持精确复用先前的输出，从而突破了传统手工设计框架在部署后固定不变的局限。

    

    arXiv:2612.12582v1 公告类型：cross 摘要：一个LLM智能体不仅由其语言模型塑造，还由运行它的框架所塑造：即决定模型看到什么上下文、哪些提议的命令被执行、何时再次调用模型以及何时停止的控制逻辑。这些决策对于长时程智能体的性能至关重要，然而现有的框架通常是手工工程设计的，或通过对框架程序进行搜索而获得，并且在部署后保持固定不变。我们提出了HarnessNet，一种在保持LLM冻结的同时学习框架的神经反馈控制器。在每一步，HarnessNet读取交互历史并发出一个可执行的控制指令：请求LLM、执行先前提出的命令、读取环境输出，或结束。这些控制指令可以引用先前的回复或观察结果，而不是重新生成它们，从而使长输出能够被精确复用。该控制器首先被训练以模仿一个工程化框架，然后从任务……（摘要在此处截断）

    arXiv:2612.12582v1 Announce Type: cross  Abstract: An LLM agent is shaped not only by its language model, but also by the harness that runs it: the control logic that decides what context the model sees, which proposed commands are executed, when to call the model again, and when to stop. These decisions are central to long-horizon agent performance, yet existing harnesses are typically hand-engineered or obtained through search over harness programs, and remain fixed after deployment. We introduce HarnessNet, a neural feedback controller that learns the harness while keeping the LLM frozen. At each step, HarnessNet reads the interaction history and emits one executable control: request the LLM, execute a previously proposed command, read an environment output, or finish. Controls can reference earlier replies or observations instead of regenerating them, allowing long outputs to be reused exactly. The controller is first trained to imitate an engineered harness, then improved from tas
    
[^135]: 基于双空间治理的端到端投资组合优化中倾斜强度与方向的学习

    Learning tilt intensity and direction in end-to-end portfolio optimization with dual-space governance

    [https://arxiv.org/abs/2612.12578](https://arxiv.org/abs/2612.12578)

    提出GovE2E双空间治理框架，使端到端投资组合优化能够直接学习倾斜强度与方向，同时缓解信号尺度漂移与风格暴露过大的问题。

    

    端到端投资组合优化基于决策损失进行训练，因此训练过程应当决定投资组合的倾斜强度与方向。前者指组合偏离参考权重的幅度，后者指组合超配哪些股票。然而，如果网络仅输出一个收益率信号，而配置层以固定缩放方式在股票间对该信号进行标准化，那么训练便无法直接设定这两者。我们证明，在权重截断之前，倾斜强度几乎恒定，方向则由信号固定。要释放这两个自由度，需要在信号之外对权重进行调整，这带来两个问题：第一，此类调整可能抵消信号变化，使信号的尺度与已实现收益的尺度发生漂移；第二，组合可能承担更大的风格暴露，部分原因是在训练中追逐获得奖励的风格。我们提出GovE2E（受治理的端到端方法），这是一个双空间治理框架，能够在释放这两种选择的同时解决上述两个问题。方向门……

    arXiv:2612.12578v1 Announce Type: cross  Abstract: End-to-end portfolio optimization trains on a decision loss, so training should decide a portfolio's tilt intensity and direction. The former is how far it tilts from reference weights; the latter, which stocks it overweights. However, if the network outputs only a return signal, which the allocation layer standardizes across stocks with fixed scaling, training cannot set either directly. We show that, before weight capping, tilt intensity is then nearly constant and the direction fixed by the signal. Freeing both requires adjusting weights beyond the signal, raising two problems. First, such adjustments can offset signal changes, letting the signal scale drift from that of realized returns. Second, the portfolio can take larger style exposures, partly by chasing styles rewarded in training. We propose GovE2E (governed end-to-end), a dual-space governance framework that frees both choices while addressing both problems. A direction gat
    
[^136]: LiTe：一个线性探针就足以停止潜在推理

    LiTe: A Linear Probe Is Enough to Stop Latent Reasoning

    [https://arxiv.org/abs/2612.12575](https://arxiv.org/abs/2612.12575)

    LiTe 仅用一个含 d+1 个参数的线性探针作为即插即用的停止门控，即可在潜在思维链推理中平均减少 30%（最高 73%）的推理步骤，且准确率损失不超过 0.31 个百分点，同时降低端到端延迟。

    

    潜在思维链（CoT）模型通过固定数量 K 的连续潜在步骤进行推理，并且在简单和困难问题上花费相同的计算量。它们的答案通常在第 K 步之前就已经确定，而确定的时机因问题而异。我们证明，在冻结模型的潜在思维上使用一个线性探针就足以决定何时停止推理。LiTe（Linear Thought Exit，线性思维退出）使用这样一个探针——一个仅含 d+1 个参数的逻辑回归——作为即插即用的停止门控。其训练标签来源于参考解中的步骤数量，无需任何额外标注。在推理时，推理在停止概率首次超过验证数据上所选阈值的步骤处结束。在 20 个冻结模型（五个骨干网络、四种方法）上的实验表明，LiTe 平均将潜在步骤减少了 30%，最多可减少 73%，同时保持平均准确率与原始模型相差不超过 0.31 个百分点。这也降低了端到端延迟。

    arXiv:2612.12575v1 Announce Type: cross  Abstract: Latent chain-of-thought (CoT) models reason through a fixed number K of continuous latent steps and spend the same computation on easy and hard questions. Their answers usually settle before step K, at a step that varies across questions. We show that a linear probe on the latent thoughts of a frozen model is enough to decide when to stop. LiTe (Linear Thought Exit) uses such a probe, a logistic regression with d+1 parameters, as a plug-and-play stopping gate. Its training labels are derived from the number of steps in the reference solution and require no additional annotation. At inference, reasoning ends at the first step whose stop probability exceeds a threshold chosen on validation data. Across 20 frozen models (five backbones, four methods), LiTe reduces latent steps by 30% on average and by up to 73% while keeping average accuracy within 0.31 points of the original models. This also lowers end-to-end latency. The number of step
    
[^137]: 从泛化到自适应：面向脑电基础模型的滚动起点受试者特异性持续学习

    From Generalization to Adaptation: Rolling-Origin Subject-Specific Continual Learning for EEG Foundation Models

    [https://arxiv.org/abs/2612.12572](https://arxiv.org/abs/2612.12572)

    本文从持续学习视角提出面向EEG基础模型的滚动起点受试者内适应基准与ROSA方法，通过保留时间顺序结构实现时间漂移下固定标签解码的可复现评估。

    

    脑电图（EEG）基础模型在下游解码任务中已展现出良好的可迁移性，但大多数研究聚焦于跨受试者泛化或静态的受试者内评估。在实际应用中，EEG系统往往被同一个体反复使用，需要对随时间演变的受试者特异性信号进行持续适应。在本工作中，我们从持续学习的视角研究多区块（multi-block）受试者内EEG适应问题。我们证明了保留时间顺序结构至关重要，因为对时间结构的破坏会改变因果评估结构，并可能高估实际适应性能。为此，我们提出了一个用于受试者内EEG持续适应的滚动起点基准，该基准保留了时间结构，能够在受试者内时间漂移的情况下对固定标签EEG解码进行可复现的评估。我们进一步提出了滚动起点受试者特异性适应方法（ROSA）。

    arXiv:2612.12572v1 Announce Type: new  Abstract: Electroencephalography (EEG) foundation models have shown promising transferability across downstream decoding tasks, yet most studies focus on cross-subject generalization or static within-subject evaluation. In practice, EEG systems are often used repeatedly by the same individual, requiring sustained adaptation to temporally evolving subject-specific signals. In this work, we study multi-block within-subject EEG adaptation from a continual learning perspective. We show that preserving chronological structure is essential, as temporal disruption changes the causal evaluation structure and can overestimate practical adaptation performance. To this end, we introduce a rolling-origin benchmark for continual within-subject EEG adaptation, which preserves temporal structure and enables reproducible evaluation of fixed-label EEG decoding under within-subject temporal drift. We further propose Rolling-Origin Subject-specific Adaptation (ROSA)
    
[^138]: E-CONAN用于文本生成模型评估——以SAMER为案例研究

    E-CONAN for Textual Generative Models Evaluation, SAMER as a Case Study

    [https://arxiv.org/abs/2612.12570](https://arxiv.org/abs/2612.12570)

    本文提出E-CONAN语义评估框架，利用文本蕴含任务来评估文本简化模型的语义一致性，并提供了“语义逻辑准确性”二元指标和基于置信度的指标两种评估方法，以克服传统词汇/句法重叠指标（如ROUGE、BLEU）无法衡量语义一致性的缺陷。

    

    文本简化是一项生成式AI任务，其目标是将文本改写为更易于理解的文本，同时保留其整体含义。另一方面，文本蕴含（TE）是判断两个输入文本是否具有相同含义的任务。本文提出了E-CONAN，一个语义评估框架，它利用文本蕴含任务来评估文本简化任务，其灵感来源于这样一个事实：意译（复述）可以被视为双向的文本蕴含。传统评估指标（ROUGE、BLEU等）主要依赖于词汇或句法层面的重叠，无法考虑语义一致性。此外，现代简化评估方法往往是针对特定任务的，并且经常需要大量的参数调整。因此，我们建立了两种不同的语义评估方法：一种是二元指标——语义逻辑准确性，用于保证模型的生产质量；另一种是基于置信度的指标，Sof（摘要在此处截断）

    arXiv:2612.12570v1 Announce Type: cross  Abstract: Text simplification is a generative AI task for rewriting a text into easier to understand text while keeping its overall meaning. On the other hand, Textual Entailment (TE) is the task that determine if two input texts have the same meaning or not. In this paper, we propose E-CONAN, a semantic evaluation framework that use the Entailment Task to evaluate the Simplification Task, inspired by the fact that paraphrasing can be seen as bidirectional textual entailment. Traditional evaluation metrics (ROUGE, BLEU, ...) rely primarily on lexical or syntactic overlaps and fail to account for semantic consistency. Furthermore, modern simplification assessment methodologies are often task-specific and frequently require extensive parameter tuning. Therefore, we have established two distinct semantic evaluation methodologies: a binary metric, Semantic Logical Accuracy, for models' production quality assurance, and a confidence-based metric, Sof
    
[^139]: 面向神经算子的预解式记忆学习

    Resolvent-memory learning for neural operators

    [https://arxiv.org/abs/2612.12568](https://arxiv.org/abs/2612.12568)

    该论文提出预解式记忆学习（RML），将学习到的空间生成元转化为显式响应机制以处理记忆依赖的场演化，并通过联系残差放大与记忆耗散的充分约束，在达西流和长时程流固耦合预测中将大误差案例与预测误差至少降低50%。

    

    神经算子能够加速科学模拟，然而异质系数、长时程预测以及未曾见过的动力学机制对其可靠性提出了挑战，因为解映射拟合使得潜在的生成响应结构保持隐式。我们提出预解式记忆学习，它将学习到的空间生成元转化为记忆依赖场演化的显式响应机制。预解式残差驱动记忆，而记忆的输出决定场的增量。针对RML的弛豫记忆，一个充分约束将残差放大与记忆耗散联系起来，在固定上下文下以共享度量界定了可容许生成元之间的耦合存储。该表述在保留可学习时间尺度的同时，兼容多种神经算子骨干网络。在模拟与实验基准测试中，相较各项指标，RML将达西流的大误差案例以及流固相互作用的长时程预测误差至少降低了50%。

    arXiv:2612.12568v1 Announce Type: cross  Abstract: Neural operators accelerate scientific simulation, yet heterogeneous coefficients, long-horizon prediction and unseen dynamical regimes challenge reliability because solution-map fitting leaves the generating response structure implicit. We introduce resolvent-memory learning (RML), which turns learned spatial generators into an explicit response mechanism for memory-dependent field evolution. Resolvent residuals drive memory, whose output determines field increments. For RML's relaxation memory, one sufficient constraint links residual amplification to memory dissipation, bounding coupled storage across admissible generators in a shared metric at fixed context. This formulation retains learnable timescales while accommodating multiple neural-operator backbones. In simulated and experimental benchmarks, RML reduces large-error Darcy-flow cases and long-horizon fluid-solid interaction prediction errors by at least 50% versus each metric
    
[^140]: 量化基于脑电图（EEG）脑机接口解码模型的神经生理学解释

    Quantifying Neurophysiological Interpretations of Decoding Models for EEG-Based Brain-Computer Interfaces

    [https://arxiv.org/abs/2612.12559](https://arxiv.org/abs/2612.12559)

    本文提出NIFE框架，将EEG深度学习解码器的神经生理学验证从主观的视觉检查转变为量化和可证伪的检验，通过脑区信息检测、归因评分对照和准确率依赖性测试来确认解码器是否真正依赖预先设定的神经生理学机制。

    

    归因图被广泛用于验证深度学习EEG解码器是否依赖于预期的脑区，但这种验证仍然停留在视觉层面。视觉比较无法区分解码器究竟使用了预期的生理机制、相邻的信号，还是数据与架构中的结构。本研究使这一验证变得量化且可证伪。我们提出了EEG解码器神经生理学可解释性框架（NIFE），用于量化EEG解码器是否依赖于神经生理学先验——即预先声明的具有特定频段或时间窗口的脑区。NIFE首先检查记录是否在该脑区携带类别信息，然后针对原始输入、未经训练的网络以及信号匹配的参考对象对解码器在该区域的归因进行评分，最后测试解码器的准确率是否依赖于该脑区。我们在深度学习架构（EEGNet、ATCNet和EEG-Conformer）上对NIFE进行了评估。

    arXiv:2612.12559v1 Announce Type: new  Abstract: Attribution maps are widely used to verify whether deep-learning EEG decoders rely on expected brain regions, but this verification remains visual. Visual comparison cannot distinguish whether a decoder uses the intended physiological mechanism, an adjacent signal, or structure in the data and architecture. This study makes the verification quantitative and falsifiable. We propose the Neurophysiological Interpretability Framework for EEG-Decoders (NIFE), which quantifies whether an EEG decoder relies on a neurophysiological prior, a brain region with a frequency band or time window stated in advance. NIFE checks that recordings carry class information in that brain region, scores the decoder's attribution there against the raw input, an untrained network and a signal-matched reference, and tests whether the decoder's accuracy depends on the brain region. We evaluate NIFE on deep learning architectures (EEGNet, ATCNet, and EEG-Conformer) 
    
[^141]: 活着才匹配：在线策略轨迹蒸馏的生存分析视角

    Match While Alive: A Survival View of On-Policy Trajectory Distillation

    [https://arxiv.org/abs/2612.12553](https://arxiv.org/abs/2612.12553)

    该论文将在线策略蒸馏重新表述为具有潜在生存时间的生存问题，提出基于Cox比例风险模型的Cox-OPD方法，通过累积风险对匹配目标进行加权，解决了教师监督在不同轨迹上相关性不一致的问题。

    

    在线策略蒸馏（OPD）将教师模型的监督引入到学生模型生成的前缀上，但教师监督的持续可用并不保证其在每条轨迹的各阶段都保持同等的相关性。我们的分析揭示了不同轨迹之间教师可恢复性的差异，而传统OPD将教师匹配视为每次rollout过程中不间断的连续过程。为此，我们将在线策略轨迹蒸馏表述为一个生存问题，即教师匹配具有一个潜在的生存时间。通过对潜在存活状态进行边缘化，截断的匹配目标被转化为生存加权的形式。这建立了轨迹级信用分配与风险建模之间的联系，而传统OPD可作为零风险情形被恢复出来。该框架允许一个简单的实现（Cox-OPD），其基于Cox比例风险模型，将前缀深度上的基线风险与可观测的师生偏差相结合。累积风险定义了一个……（摘要在此处截断）

    arXiv:2612.12553v1 Announce Type: cross  Abstract: On-policy distillation (OPD) brings teacher supervision to student-generated prefixes, but its continued availability does not ensure that it remains equally relevant along each trajectory. Our analysis reveals differences in teacher recoverability across trajectories, while vanilla OPD treats teacher matching as an uninterrupted process along every rollout. We therefore formulate on-policy trajectory distillation as a survival problem with a latent lifetime for teacher matching. Marginalizing over the latent alive state converts the truncated matching objective into a survival-weighted formulation. This connects trajectory-level credit assignment to hazard modeling, with vanilla OPD recovered as the zero-hazard case. This framework admits a simple realization (Cox-OPD) based on a Cox proportional hazards model that combines a baseline hazard over prefix depth with observable student-teacher deviation. The accumulated hazard defines a 
    
[^142]: 可验证的CryptoNets：对加密数据上的神经网络推理进行证明

    Verifiable CryptoNets: Proving Neural-Network Inference on Encrypted Data

    [https://arxiv.org/abs/2612.12546](https://arxiv.org/abs/2612.12546)

    该论文提出“可验证CryptoNets”，将公开可验证FHE与神经网络推理相结合，使服务提供商在加密数据上进行模型推理的同时生成简洁证明，从而在保证客户端输入机密性的前提下确保预测结果的完整性。

    

    机器学习即服务（MLaaS）日益被应用于医疗诊断和金融决策等敏感领域。在此类场景中，客户端需要从不可信的服务提供商那里获得两项保证：其输入的机密性和输出的完整性，即确保每次预测都是约定模型的正确输出。全同态加密（FHE）通过让服务提供商在加密输入上评估模型来提供前者，这首先由CryptoNets（ICML 2016）和LoLa（ICML 2019）在MNIST和CIFAR-10基准测试上得到演示。然而，仅靠FHE无法提供完整性保证，其后果也不止是得到错误答案：解密恶意构造的密文并据此采取行动的客户端会成为一个“反应预言机”，从而泄露其数据信息，甚至泄露其密钥。这一问题可通过公开可验证的FHE（vFHE）来解决，其中服务提供商发送一个简洁的证明，证明加密预测（摘要在此处截断）……

    arXiv:2612.12546v1 Announce Type: cross  Abstract: Machine Learning as a Service (MLaaS) is increasingly used in sensitive domains such as medical diagnosis and financial decisions. In such settings, a client needs two guarantees from an untrusted provider: confidentiality of its inputs and integrity of the outputs, i.e., assurance that each prediction is the correct output of the agreed-upon model. Fully homomorphic encryption (FHE) provides the former by letting the provider evaluate the model on encrypted inputs, as first demonstrated on the MNIST and CIFAR-10 benchmarks by CryptoNets (ICML 2016) and LoLa (ICML 2019). FHE alone does not provide integrity, and the consequences go beyond a wrong answer: a client who decrypts maliciously crafted ciphertexts and acts on the result becomes a reaction oracle, which leaks information on its data or even its secret key. This issue is addressed by publicly verifiable FHE (vFHE), where the provider sends a succinct proof that the encrypted pr
    
[^143]: 群组差异的因果分解：识别机制、最优耦合与双重稳健估计

    Causal Decomposition of Group Differences: Identification Regimes, Optimal Coupling, and Doubly Robust Estimation

    [https://arxiv.org/abs/2612.12544](https://arxiv.org/abs/2612.12544)

    该论文为模型无关分解（MAD）建立了三种因果识别机制，证明MSD耦合对应最小变化的协变量干预，并提出了交叉拟合的双重稳健估计方法，使群组差异分解具有明确的因果含义。

    

    两组之间平均响应的差异可以分解为结构效应（源于协变量-响应关系的差异）和构成效应（源于协变量分布的差异）。然而，这类分解在何种情况下具有因果含义却很少被明确阐明。我们针对模型无关分解（MAD）来研究这一问题，这是一种博弈论式的归因方法，将差异归因于模型切换与协变量切换，其中两个群组通过最小切换失真（MSD）耦合进行配对。将切换解读为干预，我们建立了三种识别机制——群组作为暴露、协变量作为干预目标、以及群组作为暴露且协变量作为中介变量——在这些机制下，相同的效应获得了不同的因果含义。MSD耦合诱导出最小变化的协变量干预，并最小化一个外推界限。随后，我们发展了交叉拟合的双重稳健估计方法。

    arXiv:2612.12544v1 Announce Type: cross  Abstract: The difference in mean response between two groups can be decomposed into a structure effect, due to differences in covariate-response relationships, and a composition effect, due to differences in covariate distributions. Yet it is rarely made explicit when such decompositions have causal meaning. We address this question for the model-agnostic decomposition (MAD), a game-theoretic attribution of the difference to a model switch and covariate switches, with the two groups paired by a minimum-switching-distortion (MSD) coupling. Reading the switches as interventions, we establish three identification regimes---the group as an exposure, the covariates as intervention targets, and the group as an exposure with the covariates as mediators---under which the same effects acquire distinct causal meanings. The MSD coupling induces the least-change covariate intervention and minimizes an extrapolation bound. We then develop cross-fitted doubly
    
[^144]: 混合专家Transformer模型能否修复路由错误？

    Do Mixture-of-Experts Transformers Repair Routing Errors?

    [https://arxiv.org/abs/2612.12529](https://arxiv.org/abs/2612.12529)

    本研究通过将错误路由与相同规模的随机噪声进行对比实验，发现MoE模型并不存在真正的自我修复能力，归一化和共享专家是减轻路由错误损害的关键组件。

    

    混合专家模型可能会将token发送到错误的专家：路由器量化、专家剪枝、模型合并和路由攻击都可能导致这种情况。大部分由此产生的损害在到达最后一层之前就已消失，这可以被解读为自我修复：即模型撤销了错误。但深度网络也可能会缩小任何该规模的扰动，无论其成因如何。我们通过将每次错误路由与在同一位置注入的相同规模的随机噪声进行比较来测试这一点。在对三个MoE模型家族进行的超过100万次干预中，错误路由最终造成的损害比噪声略多。我们没有发现自我修复的证据，且稠密模型比MoE模型能缩小更多类似规模的噪声。有两个组件会缩小损害：归一化层，以及在存在情况下的共享专家——后者将输出端的损害减少26-61%，且对错误路由的削减幅度大于对噪声的。路由本身会增加损害：当后面的路由器在早期错误路由后改变其选择时，冻结它们可以消除31-44%的损害。

    arXiv:2612.12529v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models can send tokens to the wrong expert: router quantization, expert pruning, model merging, and routing attacks cause this. Most of the resulting damage is gone by the final layer, which could be read as self-repair: the model undoing the error. But a deep network may shrink any disturbance of that size, whatever caused it. We test this by comparing each misroute with same-size random noise at the same point. Across over 1M interventions on three MoE families, misroutes end with slightly more damage than the noise. We find no evidence of repair, and dense models shrink similar-size noise more than MoE models. Two components shrink the damage: normalization and, where present, the shared expert, which cuts the damage to the output by 26-61%, and more for misroutes than for noise. Routing adds damage: where later routers change their choices after an early misroute, freezing them removes 31-44% of it. Late mi
    
[^145]: 大语言模型在预测化学反应条件与不相容性方面的盲点与优势

    Blind spots and strengths of LLMs in predicting chemical reaction conditions and incompatibilities

    [https://arxiv.org/abs/2612.12524](https://arxiv.org/abs/2612.12524)

    该论文设计了对抗性基准和往返预测两项测试来评估大语言模型预测化学反应条件的能力，发现前沿LLM在识别官能团不相容性陷阱方面优于最先进的机器学习模型QUARC，同时揭示了其在立体化学等方面的盲点。

    

    化学逆合成是一种强大的技术，用于从市售可得的分子出发合成复杂分子。近年来，自动化逆合成系统已发展到能够与人类专家保持一致的水平。然而，这些系统通常只提出合成路线而不指明反应条件，从而在纸面路线与实验室实际执行之间留下了空白。通过两项互补的测试，我们评估了条件生成系统对条件调控的反应性以及官能团不相容性的理解程度。一项对抗性基准测试探查系统是否能够识别围绕官能团上下文、位置关系和立体化学所设置的不相容性陷阱；结果表明，前沿大语言模型的表现优于朴素基线以及QUARC（一种最先进的条件预测机器学习模型）。此外，还通过尝试检索产物进行了正向预测（往返）测试。

    arXiv:2612.12524v1 Announce Type: new  Abstract: Chemical retrosynthesis is a powerful technique used to reach complex molecules from commercially available molecules. In the last few years, automated retrosynthesis systems have improved to the point of having shown alignment with human experts. However, these systems typically propose synthetic routes without specifying reaction conditions, leaving a gap between a route on paper and its execution in the laboratory. Using two complementary tests, we assess how well condition-proposing systems understand condition-modulated reactivity and functional-group incompatibilities. An adversarial benchmark probes whether systems recognise incompatibility traps set around functional-group context, positional relationships, and stereochemistry; frontier LLMs outperform both the naive baseline and QUARC, a state-of-the-art ML model for condition prediction. A forward-prediction (round-trip) test has been performed by trying to retrieve the product
    
[^146]: 快速且经物理验证的用于斯格明子呼吸动力学的傅里叶神经算子代理模型

    Fast and Physically Validated Fourier Neural Operator Surrogate for Skyrmion Breathing Dynamics

    [https://arxiv.org/abs/2612.12522](https://arxiv.org/abs/2612.12522)

    本文开发了一种基于傅里叶神经算子（FNO）的机器学习代理模型，能够快速且经物理验证地准确预测时变垂直磁各向异性下斯格明子呼吸动力学的完整磁化演化。

    

    基于Landau-Lifshitz-Gilbert（LLG）方程的微磁学模拟对于自旋电子器件磁化动力学的建模至关重要。然而，这些模拟的计算成本高昂，限制了快速的器件设计。机器学习方法正被越来越多地探索用于加速微磁学模拟，但针对时变输入的复杂全场磁化预测仍相对缺乏研究。本文开发了一种基于傅里叶神经算子（FNO）的机器学习模型，用于学习时变垂直磁各向异性（PMA）作用下斯格明子呼吸动力学的完整磁化演化。该模型在10、20、30和40 MHz的驱动频率上进行训练，并在两个留出的插值频率（25和35 MHz）上进行评估。预测的磁化动力学通过斯格明子半径、拓扑荷和总能量等物理量进行验证评估。（注：原始摘要在此处被截断，内容不完整。）

    arXiv:2612.12522v1 Announce Type: cross  Abstract: Micromagnetic simulations based on the Landau-Lifshitz-Gilbert (LLG) equation are essential for modeling the magnetization dynamics of spintronic devices. However, these simulations are computationally expensive, which limits rapid device modeling. Machine learning approaches are increasingly explored to accelerate micromagnetic simulations. Nevertheless, complex full-field magnetization prediction in response to time-varying inputs remains comparatively underexplored. Here, we develop a Fourier Neural Operator (FNO) based machine learning model that learns the complete magnetization evolution of skyrmion breathing dynamics under a time-varying perpendicular magnetic anisotropy (PMA). The model is trained on drive frequencies of 10, 20, 30 and 40 MHz and evaluated on two held-out interpolated frequencies (25 and 35 MHz). The predicted magnetization dynamics are evaluated using skyrmion radius, topological charge, and total energy. To i
    
[^147]: FalOTS：面向全局类别不平衡下联邦主动学习的正交目标感知SAM优化器

    FalOTS: Orthogonal Target-Aware SAM for Federated Active Learning Under Global Class Imbalance

    [https://arxiv.org/abs/2612.12503](https://arxiv.org/abs/2612.12503)

    该论文提出FalOTS，一种目标感知的SAM优化器，通过在联邦主动学习的本地训练中显式纠正全局标注类别先验与目标类别先验之间的不匹配，从而在全局类别不平衡条件下提升全局模型的性能。

    

    联邦主动学习（FAL）通过对分布在各客户端上的数据进行选择性标注来降低标注成本。然而，在全局类别不平衡的情况下，聚合标注数据中的类别比例可能与评估所期望的比例（即目标先验）存在显著差异，从而限制全局模型的性能。现有的FAL方法主要致力于改进样本获取策略，而在本地训练阶段对这种不匹配问题的处理不够充分。锐度感知最小化（SAM）通过寻找在附近扰动下损失仍保持较低的参数，为本地训练提供了一个有前景的基础。然而，其基于经验梯度的扰动并未显式考虑全局标注类别先验与目标类别先验之间的不匹配。为解决这一局限，我们提出了FalOTS，一种用于FAL循环中本地训练的目标感知SAM优化器。在每个获取阶段，FalOTS根据目标先验与实际标注数据类别分布之间的比值来构建类别权重……

    arXiv:2612.12503v1 Announce Type: new  Abstract: Federated active learning (FAL) reduces annotation costs by selectively labeling data distributed across clients. However, under global class imbalance, the class proportions in the aggregate labeled data may differ substantially from those desired for evaluation (target prior), limiting the global model's performance. Existing FAL methods mainly improve sample acquisition, leaving this mismatch insufficiently addressed during local training. Sharpness-aware minimization (SAM) offers a promising foundation for local training by seeking parameters whose loss remains low under nearby perturbations. Yet, its empirical-gradient perturbation does not explicitly account for the mismatch between global labeled and target class priors. To address this limitation, we propose FalOTS, a target-aware SAM optimizer for local training within FAL loop. At each acquisition phase, FalOTS constructs class weights from the ratio between the target prior an
    
[^148]: Rosetta：通过差分执行实现二进制反编译的强化学习

    Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution

    [https://arxiv.org/abs/2612.12500](https://arxiv.org/abs/2612.12500)

    Rosetta 是一个通过四阶段强化学习训练的 LLM 反编译优化模型家族，其利用沙箱内结合差分模糊测试与内存安全检查的四门验证器进行奖励评分，能将反编译伪代码重写为行为一致、可读且不掩盖安全漏洞的 C 代码。

    

    LLM 反编译器优化器能够将嘈杂的静态反编译伪代码重写为更干净的 C 代码，然而使用有监督交叉熵或稀疏单元测试训练的模型往往无法通过验证器测试的行为一致性检验，产生符号幻觉，并悄悄抹除内存安全漏洞（即“崩溃缺失”现象）。我们提出了 Rosetta，这是一组基于 Inkling-2-Mini、激活参数量为 3.4B、rank 为 32 的 LoRA 模型家族（包括 Rosetta、零思考模式的 Rosetta-Fast，以及基于相同权重、可选的盲修复循环 Rosetta-Repair），该模型家族基于免费的 Ghidra 12.2 输入，通过四阶段强化学习（GSPO、特权教师 Decomp-SDPO 以及 KL 锚定的 GSPO）在 5,908 个任务上训练，经我们的审计未检测到任何重复或近似重复的数据行。每一次 rollout 都在 bubblewrap 沙箱内由一个四道门的验证器进行评分，该验证器结合了差分模糊测试、AddressSanitizer/UBSan、显式崩溃对等性检查、行为门控的可读性评估以及 AST 防捏造检查。在 HumanEval-Decompile Track B 上，Rosetta 的输出

    arXiv:2612.12500v1 Announce Type: new  Abstract: LLM decompiler refiners rewrite noisy static-decompiler pseudocode into cleaner C, yet models trained with supervised cross-entropy or sparse unit tests often fail agreement on verifier-tested behaviour, hallucinate symbols, and silently erase memory-safety vulnerabilities (Crash Absence). We introduce Rosetta, a 3.4B-active rank-32 LoRA family on Inkling-2-Mini (Rosetta, zero-thinking Rosetta-Fast, and an optional blind repair loop Rosetta-Repair on the same weights) trained over free Ghidra 12.2 inputs via four-stage reinforcement learning (GSPO, privileged-teacher Decomp-SDPO, and KL-anchored GSPO) on 5,908 tasks with no duplicate or near-duplicate rows detected by our audit. Every rollout is graded inside a bubblewrap sandbox by a four-gate verifier combining differential fuzzing, AddressSanitizer/UBSan, explicit Crash Parity, behaviour-gated readability, and AST anti-invention checks. On HumanEval-Decompile Track B, Rosetta's output
    
[^149]: 超越留出集几何：用于空间图神经网络验证的图上下文剖析方法

    Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation

    [https://arxiv.org/abs/2612.12496](https://arxiv.org/abs/2612.12496)

    提出GCP-CV——一种无标签的空间GNN验证设计，通过刻画满足相同空间约束的不同折划分方案所引起的训练-测试图上下文残余差异，弥补传统仅依据留出集几何进行验证的不足。

    

    在空间显式机器学习中，空间图神经网络（spatial GNN）通常采用随机节点划分或空间交叉验证进行评估。然而，选定某种空间验证设计并不能唯一确定折的划分方式：不同的划分方案可以满足相同的空间约束，而这一差异尚未被现有研究系统地刻画。在一个固定的已知图上，折的划分不仅决定了哪些标签被扣留，还决定了哪些与拓扑结构对齐的邻域协变量会通过消息传递暴露给留出节点。在一个受控的分布式多块设定中，每个折扣留若干空间上分离、局部紧凑的区块，即使各划分方案在折大小、空间几何、图接触以及原始协变量分布偏移上完全匹配，训练集与测试集之间的图上下文差异仍可能出现显著不同。我们提出了GCP-CV，一种无需标签的验证设计，通过剖析这种残余差异来检验模型是否……（摘要原文在此处截断）

    arXiv:2612.12496v1 Announce Type: cross  Abstract: In spatially-explicit machine learning, spatial GNNs are commonly evaluated using random-node or spatial cross-validation. Yet choosing a   spatial validation design does not uniquely determine the folds: different assignments can satisfy the same spatial constraints, a variation   that existing research does not systematically profile. On a fixed known graph, fold assignments determine not only where labels are   withheld but also which topology-aligned neighborhood covariates are exposed to held-out nodes through message passing. Within a controlled   distributed multi-block setting where each fold withholds several spatially separated, locally compact patches, train-test graph-context   discrepancy can differ substantially even among assignments matched on fold size, spatial geometry, graph contact, and raw-covariate shift.   We introduce GCP-CV, a label-free validation design that profiles this residual variation to test whether mo
    
[^150]: 虚假的安全感：FLAME如何坍缩为带偏见的更新范数过滤器

    A False Sense of Security: How FLAME Collapses into a Biased Update-Norm Filter

    [https://arxiv.org/abs/2612.12487](https://arxiv.org/abs/2612.12487)

    本文通过几何分析与实证审计揭示联邦学习防御方法FLAME实际上结构性地坍缩为带偏见的更新范数过滤器，造成虚假的安全感，并据此提炼出一套简洁的审计协议。

    

    FLAME旨在过滤联邦学习中的恶意更新方向，然而我们的几何分析与实证审计表明，它在结构上坍缩成了一个范数过滤器。这种隐藏的偏见制造了安全的假象：在多种实验设置下，它排除了大范数的诚实客户端，却放行了隐蔽的后门攻击。我们进一步提炼出一套简洁的审计协议。

    arXiv:2612.12487v1 Announce Type: cross  Abstract: FLAME aims to filter malicious directions in federated learning, yet our geometric and empirical audit shows it structurally collapses into a norm filter. This hidden bias creates an illusion of security, excluding large-norm honest clients while admitting subtle backdoors across diverse settings. We further distill a concise audit protocol.
    
[^151]: DepM$^3$：基于Mamba的模态无关专家混合模型用于抑郁症检测

    DepM$^3$: Modality-Agnostic Mixture-of-Experts with Mamba for Depression Detection

    [https://arxiv.org/abs/2612.12477](https://arxiv.org/abs/2612.12477)

    该论文提出DepM$^3$框架，将基于Mamba的长程时间建模与两阶段模态感知专家混合机制相结合，实现了在模态缺失情况下依然鲁棒的多模态抑郁症检测。

    

    多模态抑郁症检测已受到广泛关注；然而，大多数现有方法都假设在推理时所有模态都是完整可用的。解决这一局限需要两种能力：一是自适应融合，即根据可用模态调整计算；二是针对抑郁症分析中典型长行为序列的时间建模，而现有方法很少能同时提供这两种能力。我们提出了DepM$^3$，这是一个模态无关的框架，它将长程时间建模与模态感知的条件计算统一起来，以实现鲁棒的多模态抑郁症检测。DepM$^3$引入了一个两阶段专家混合机制：（1）模态感知MoE，在融合之前对模态特定特征进行自适应处理；（2）后CoSSM MoE，基于显式的模态存在分数对融合后的表征进行路由，从而实现自适应计算，其中各个专家专注于不同的模态子集。

    arXiv:2612.12477v1 Announce Type: cross  Abstract: Multimodal depression detection has gained significant attention; however, most existing approaches assume complete modality availability at the inference time. Addressing this limitation requires both adaptive fusion that adjusts computation based on the available modalities and temporal modeling for the long behavioral sequences typical of depression analysis, two capabilities that existing methods rarely provide jointly. We propose DepM$^3$, a modality-agnostic framework that unifies long-range temporal modeling with modality-aware conditional computation for robust multimodal depression detection. DepM$^3$ introduces a two-stage mixture-of-experts mechanism: (1) a Modality-aware MoE that adapts modality-specific features prior to fusion and (2) post-CoSSM MoE that routes fused representations based on explicit modality presence scores, enabling adaptive computation where experts specialize in different modality subsets. A diversity
    
[^152]: D-Mapper：一种基于扩散模型的框架，用于在整数规划解生成中对齐赋值空间与优化空间

    D-Mapper: A Diffusion-based Framework for Aligning Assignment and Optimization Spaces in Integer Program Solution Generation

    [https://arxiv.org/abs/2612.12469](https://arxiv.org/abs/2612.12469)

    D-Mapper提出了一种基于离散扩散模型的新型框架，通过新颖的映射器模块自适应地调节并注入优化引导，有效对齐学习到的赋值空间与目标优化空间，从而显著提升整数规划解生成的性能。

    

    整数规划（IP）是组合优化的基础。尽管机器学习为传统启发式方法提供了一种有前景的替代方案，但现有方法面临一个关键挑战：学习到的赋值空间（以变量值的分布模式为特征）与目标优化空间（由问题形式化定义）之间存在固有的不对齐问题。为弥合这一差距，我们提出了D-Mapper，一个能够有效对齐这两个空间的新型框架。D-Mapper利用离散扩散模型来捕获高质量的赋值模式，并随后将优化引导注入到迭代采样过程中。关键之处在于，一个新颖的映射器（mapper）模块能够自适应地调节这种引导，确保在不扭曲学习到的赋值结构或不破坏内在扩散动力学的前提下整合优化反馈。在实证方面，D-Mapper实现了38.0%的绝对降低（提升……（注：原文摘要在此处被截断）

    arXiv:2612.12469v1 Announce Type: cross  Abstract: Integer programs (IPs) are fundamental to combinatorial optimization. While machine learning offers a promising alternative to traditional heuristics, existing methods confront a critical challenge: the inherent misalignment between the learned assignment space (characterized by distributional patterns of variable values) and the target optimization space (defined by problem formulations). To bridge this gap, we propose D-Mapper, a novel framework that effectively aligns these two spaces. D-Mapper leverages discrete diffusion models to capture high-quality assignment patterns and subsequently injects optimization guidance into the iterative sampling process. Crucially, a novel mapper module adaptively regulates this guidance, ensuring that optimization feedback is integrated without distorting the learned assignment structures or disrupting intrinsic diffusion dynamics. Empirically, D-Mapper achieves an absolute reduction of 38.0% (up 
    
[^153]: Certunda：实现跨独立实现比特级一致 LLM 推理的认证舍入

    Certunda: Certified Rounding for Bit-Identical LLM Inference Across Independent Implementations

    [https://arxiv.org/abs/2612.12468](https://arxiv.org/abs/2612.12468)

    该论文提出 Certunda，通过“正确舍入推理”规范使任何符合规范的 LLM 实现都能产生比特级完全一致的输出，从而独立于核函数、批处理、并行策略和 GPU 硬件地解决不同实现间的数值不一致问题。

    

    大语言模型（LLM）系统中本应计算相同函数的组件实际上并不一致：对强化学习（RL）rollout 重新评分的训练引擎得到的对数概率，与生成这些 rollout 的推理引擎不同；不同厂商、不同代际的 GPU 给出不同的输出；审计者无法区分篡改、程序缺陷与数值噪声。不同的实现以不同的顺序累加相同的乘积，而舍入到 BF16 时偶尔会将最后一位的差异变成不同的存储值。现有的修复方法（如确定性、批不变的核函数）要求每个组件以相同顺序运行相同的核函数，这将一致性绑定到了单一实现上。我们转而对结果本身进行规范：在正确舍入的推理下，每个存储值都是其运算的精确结果经一次舍入后得到的值，因此任何两个符合规范的实现都会产生完全相同的比特，无论其采用何种核函数、批处理方式、并行策略或 GPU。

    arXiv:2612.12468v1 Announce Type: cross  Abstract: Components of large language model (LLM) systems that should compute the same function do not: a training engine that rescores reinforcement learning (RL) rollouts gets different log-probabilities than the inference engine that generated them, GPUs from different vendors and generations give different outputs, and auditors cannot tell tampering and bugs from numerical noise. Implementations add the same products in different orders, and rounding to BF16 occasionally turns a last-bit difference into a different stored value. Existing fixes, such as deterministic, batch-invariant kernels, make every component run the same kernels in the same order, which ties agreement to one implementation. We specify the result instead. Under correctly rounded inference, every stored value is the exact result of its operation, rounded once, so any two compliant implementations produce identical bits, whatever their kernels, batching, parallelism, or GP
    
[^154]: 面向大语言模型持续低秩自适应的方差恢复关联右白化方法

    Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models

    [https://arxiv.org/abs/2612.12461](https://arxiv.org/abs/2612.12461)

    提出 VR-WhitenLoRA，通过方差恢复的关联右白化克服低秩压缩引发的“截断离群方差陷阱”，以约 211 MiB 的极小内存开销实现无需重放的持续 LoRA 微调，在抑制遗忘的同时保护数学推理等基础能力。

    

    无需重放（rehearsal-free）且采用静态骨干合并的大语言模型（LLM）持续低秩自适应（LoRA）必须在不削弱数学推理等基础技能的前提下抑制遗忘。参数空间的启发式方法忽略了历史输入的几何结构，而密集的输入协方差白化在 80 亿参数模型上需要 30.5 GiB 的持久状态，并且会冻结 $\mathbf{A}_t$，限制了可塑性。我们首先证明，通过秩为 $k$ 的频繁方向（Frequent-Directions, FD）方法压缩历史二阶矩会引发截断的离群方差陷阱：在跨越 15 个任务流的宽 SwiGLU down_proj 层中，重复收缩导致 64.0% 到 74.8% 的坐标方差未被捕获（即使不裁剪也超过 73%），从而在二值零空间或各向同性草图下暴露出高方差的残余坐标。我们提出 VR-WhitenLoRA，该方法在每个块中维护四个共享流的 $(k+1)d_{\mathrm{in}}$ 草图（在 Llama-3.1-8B 上为 211.2 MiB，147.8……（摘要在此处被截断）

    arXiv:2612.12461v1 Announce Type: cross  Abstract: Rehearsal-free continual low-rank adaptation (LoRA) of large language models (LLMs) with static backbone merging must curb forgetting without eroding foundational skills such as mathematical reasoning. Parameter-space heuristics ignore historical input geometry, whereas dense input-covariance whitening demands $30.5$ GiB of persistent state on $8\text{B}$ models and freezes $\mathbf{A}_t$, limiting plasticity. We first show that compressing historical second moments via rank-$k$ Frequent-Directions (FD) triggers a truncated outlier-variance trap: repeated shrinkage leaves $64.0\%$ to $74.8\%$ of coordinate variance uncaptured in wide SwiGLU down_proj layers across 15-task streams ($>73\%$ even unclipped), exposing high-variance residual coordinates under binary nullspace or isotropic sketches. We propose VR-WhitenLoRA, which maintains four shared-stream $(k+1)d_{\mathrm{in}}$ sketches per block ($211.2$ MiB on Llama-3.1-8B, $147.8\time
    
[^155]: 基于多贝叶斯网络分解的灵活神经符号推理

    Flexible Neurosymbolic Inference via Multiple Bayesian Network Factorizations

    [https://arxiv.org/abs/2612.12455](https://arxiv.org/abs/2612.12455)

    DistFormer通过一个神经估计器参数化的多个贝叶斯网络分解来建模多元联合分布，实现精确推理与快速近似之间依赖查询的灵活权衡，使神经符号推理能够扩展到精确推理不可行的大规模场景。

    

    神经符号人工智能通过将推理转化为以子符号观测为条件的符号变量上的概率推理，从而将神经感知与符号推理相结合。然而，可扩展性仍然是一个主要障碍，因为精确的、具备不确定性感知能力的推理很快会变得代价极其高昂。我们提出了DistFormer，这是一个近似框架，它通过多个贝叶斯网络分解来建模一个多元联合分布，所有分解均由同一个神经估计器参数化。维护多种可选的有向分解方式，使得可以在昂贵的精确推理与更快速的近似推理之间进行依赖于查询的权衡。在训练过程中，DistFormer使用近似目标函数使所诱导的分布相互对齐，并与背景知识保持一致。我们的实验表明，DistFormer能够扩展到精确推理不可行的场景，并且与现有的近似推理方法相比具有竞争力。

    arXiv:2612.12455v1 Announce Type: new  Abstract: Neurosymbolic AI combines neural perception with symbolic reasoning by casting reasoning as probabilistic inference over symbolic variables conditioned on subsymbolic observations. However, scalability remains a major barrier, since exact and uncertainty-aware reasoning quickly becomes prohibitively expensive. We propose DistFormer, an approximate framework that models one multivariate joint distribution via multiple Bayesian-network factorizations, all parametrized by one neural estimator. Maintaining alternative directed factorizations enables query-dependent tradeoffs between expensive exact inference and faster approximation. During training, DistFormer aligns the induced distributions to each other and to background knowledge using approximate objectives. Our experiments demonstrate that DistFormer scales to setups where exact inference is infeasible and is competitive with existing approximate inference methods.
    
[^156]: Kinex：面向每个机器人的自改进智能体

    Kinex: One Self-Improving Agent for Every Robot

    [https://arxiv.org/abs/2612.12448](https://arxiv.org/abs/2612.12448)

    Kinex 是一个为任意基础模型配备的通用自改进机器人控制框架，通过设备层、执行层和技能层的三层架构以及统一世界时钟实现仿真到现实的对齐，使智能体能够在仿真和真实世界中操控多种机器人形态并持续积累经验。

    

    编程智能体如今在软件工程领域已表现出色，但在缺乏通用具身框架的情况下，控制物理机器人仍然困难重重。现有的框架依赖于僵化的任务特定包装器，存在仿真与硬件之间的时序不匹配问题，并且所暴露的静态工具无法积累经验。我们提出了 Kinex 智能体，它为任意基础模型配备了一个通用且可自我改进的机器人框架，使其能够在仿真和真实世界中操控多种不同的机器人形态。Kinex 将机器人控制结构化为三个层次：由模块化 ROS 2 接口构成的设备层、通过 Python asyncio 在持久运行时之上进行协调的执行层（配备用于仿真到现实对齐的统一世界时钟），以及由逐步披露的程序性指导构成的技能层。除交互式控制外，Kinex 还支持两种自我改进的部署模式：Code-as-Policy（代码即策略）提炼出一个独立的……（原文摘要在此处截断）

    arXiv:2612.12448v1 Announce Type: cross  Abstract: Coding agents now excel at software engineering, yet controlling physical robots remains difficult without a general embodied harness. Existing harnesses rely on rigid task-specific wrappers, suffer from timing mismatches between simulation and hardware, and expose static tools that cannot accumulate experience. We present the Kinex agent, which equips any foundation model with a general and self-improving robotics harness, allowing it to operate across diverse robot morphologies in both simulation and the real world. Kinex structures robot control into three layers, comprising a Device layer of modular ROS 2 interfaces, an Execution layer orchestrating them via Python asyncio over a persistent runtime with a unified world clock for sim-to-real alignment, and a Skill layer of progressively disclosed procedural guidance. Beyond interactive control, Kinex supports two self-improving deployment modes: Code-as-Policy distills a standalone 
    
[^157]: 面向跨记录条件泛化解码的统一神经群体标记化

    Unified Neural Population Tokenization for Generalizable Decoding Across Recording Conditions

    [https://arxiv.org/abs/2612.12440](https://arxiv.org/abs/2612.12440)

    提出了不含任何会话、受试者或神经单元特定参数的统一标记器（UT），通过共享时间编码器与神经元维度池化，首次实现零样本跨会话的神经解码泛化。

    

    皮质内脑机接口随着神经记录在会话间发生漂移而需要频繁的重新校准。自监督神经基础模型旨在通过从大规模多会话数据中学习表示来消除这一负担，然而目前尚无模型能够实现零样本的跨会话解码。我们确定标记器是关键瓶颈所在。现有设计通常会引入会话特定的参数，这阻碍了对未见会话的泛化能力。为解决这一问题，我们提出了统一标记器，它不包含任何会话、受试者或神经单元特定的参数。UT对每个神经元独立地应用共享的时间编码器，在神经元维度上进行池化，从而无论群体大小如何都能产生固定尺寸的表示，并将结果压缩至低维潜在空间。该标记器通过重建损失和行为预测损失进行训练。我们证明了其置换不变性，并推导了有限群体（摘要在此处截断）……

    arXiv:2612.12440v1 Announce Type: new  Abstract: Intracortical brain-computer interfaces require frequent recalibration as neural recordings drift across sessions. Self-supervised neural foundation models aim to eliminate this burden by learning representations from large multi-session data, yet none has achieved zero-shot cross-session decoding. We identify the tokenizer as a key bottleneck. Existing designs commonly introduce session-specific parameters that hinder generalization to unseen sessions. To address this, we introduce the Unified Tokenizer (UT), which contains no session-, subject-, or unit-specific parameters. UT applies a shared temporal encoder to each neuron independently, pools over the neuron dimension to produce a fixed-size representation regardless of population size, and compresses the result into a low-dimensional latent space. The tokenizer is trained with reconstruction and behavioral prediction losses. We prove permutation invariance and derive a finite-popul
    
[^158]: 解锁智能体AI用于自主加速器调优与复杂任务编排：在三个装置上实验验证新能力

    Unlocking Agentic AI for Autonomous Accelerator Tuning and Complex Task Orchestration: Experimental Demonstration of New Capabilities Across Three Facilities

    [https://arxiv.org/abs/2612.12438](https://arxiv.org/abs/2612.12438)

    该论文提出用基于大语言模型和Osprey框架构建的AI智能体来弥合加速器在线优化器的“编排差距”，由智能体自主完成任务选择、变量与算法超参数设置等决策并驱动优化器，在包括LCLS在内的三个加速器设施上通过实验验证了其新能力。

    

    基于大语言模型构建的自主AI智能体已经开始承担科学工作，但人们普遍还不信任它们去控制大型实验设施，例如粒子加速器。在加速器领域，许多控制室已配备在线优化器，并且这些优化器已在明确定义的调优问题上得到了验证。但每次运行前后的周边工作仍然是手动的：操作员需要判断机器状态、选择任务、设置变量、约束条件、算法和超参数，并决定如何处理结果。因此这些工具的实际使用程度远低于其潜力。我们将这一问题称为“编排差距”。我们通过将这些决策交给一个基于Osprey框架构建的智能体来弥合这一差距，该智能体中大语言模型负责调用工具。智能体驱动优化器工作，而操作员会事先批准每个计划。我们在三个设施上分别对不同的任务测试了相同的软件栈。在LCLS，智能体选择了算法和超参数……

    arXiv:2612.12438v1 Announce Type: cross  Abstract: Autonomous AI agents built on large language models have begun to carry out scientific work, but they are not generally trusted to control large experimental facilities, such as particle accelerators. At accelerators, online optimizers are available in many control rooms and have been demonstrated on well-defined tuning problems. But the work around each run is still manual. An operator judges the machine state, chooses the task, sets variables, constraints, algorithm and hyperparameters, and decides what to do with the result. So these tools are used less than they could be. We call this the "orchestration gap." We close it by giving these decisions to an agent built with the Osprey framework, in which a large language model calls tools. The agent drives optimizers, and an operator approves each plan first. We tested the same software stack on a different task at each of three facilities. At LCLS, the agent chose algorithms and hyperp
    
[^159]: SRGuard：针对LLM智能体中间接提示注入的分步推理防护

    SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents

    [https://arxiv.org/abs/2612.12436](https://arxiv.org/abs/2612.12436)

    SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。

    

    间接提示注入（IPI）在工具响应中嵌入恶意指令，诱使大型语言模型（LLM）智能体发起未经授权的工具调用。现有防御方法要么留下较高的攻击成功率（ASR），要么以任务完成度显著下降为代价来阻止大多数攻击。我们提出了SRGuard，它通过引导式分步推理对每次工具调用得出判定结论。服务器预先填写的安全规则约束了推理空间，固定的溯源问题引导审计器追踪调用参数和触发词的来源，然后输出四级判定结论。由采用低秩适配（LoRA）微调的Qwen3-8B审计器与防御服务器共同构成SRGuard。在七个AgentDojo和AgentDyn测试集上，与11种基线防御方法相比，SRGuard在AgentDojo上的攻击成功率仅为0.8%至2.3%，在AgentDyn上为1.1%至3.5%，同时其任务完成度（Utility）超过了CaMeL、DRIFT和Progen。

    arXiv:2612.12436v1 Announce Type: cross  Abstract: Indirect prompt injection (IPI) embeds malicious instructions in tool responses and induces large language model (LLM) agents to issue unauthorized tool calls. Existing defenses either leave a high attack success rate (ASR) or block most attacks at the cost of a marked drop in task completion. We propose SRGuard, which derives the verdict on each tool call through guided step-by-step reasoning. Security rules prefilled by the server constrain the reasoning space, and fixed provenance questions guide the auditor in tracing the sources of the call arguments and trigger words before it outputs a four-level verdict. The auditor, Qwen3-8B fine-tuned with low-rank adaptation (LoRA), and a defense server together constitute SRGuard. On the seven AgentDojo and AgentDyn suites, against 11 baseline defenses, SRGuard reaches an ASR of 0.8% to 2.3% on AgentDojo and 1.1% to 3.5% on AgentDyn, where its Utility exceeds that of CaMeL, DRIFT and Progen
    
[^160]: RiboLoop：一个参数高效且可解释的RNA基础模型

    RiboLoop: A parameter-efficient and interpretable RNA foundation Model

    [https://arxiv.org/abs/2612.12434](https://arxiv.org/abs/2612.12434)

    RiboLoop是一种参数高效且可解释的RNA基础模型，通过重复应用共享Transformer层实现深层计算，以约1/260的参数量超越40B参数的Evo 2模型，在零样本突变效应预测、二级结构预测和蛋白质结合预测等任务中均表现领先。

    

    RNA语言模型从无标注序列中学习，以预测RNA的结构、相互作用和功能。然而，这些不同类型的生物信息在计算过程中如何涌现仍不清楚。在此，我们提出了RiboLoop，这是一系列RNA基础模型，它们重复应用共享的Transformer层，能够在不增加额外参数的情况下实现更大的计算深度，同时使表示能够在连续循环中被追溯。在31项非编码RNA实验中，RiboLoop模型在零样本预测突变对RNA活性影响的任务中总体排名第一和第二。排名第一的RiboLoop模型仅用约1/260的参数量就超越了Evo 2（40B），同时保持了较高的推理吞吐量。通过在各模型冻结的表示上训练相同的轻量级预测器，RiboLoop在四个标准测试集中的三个上二级结构预测表现最佳，并在蛋白质结合预测中处于领先地位（22个数据集……）

    arXiv:2612.12434v1 Announce Type: cross  Abstract: RNA language models learn from unlabeled sequences to predict RNA structure, interactions, and function. However, how these different types of biological information emerge during computation remains unclear. Here, we introduce RiboLoop, a family of RNA foundation models that repeatedly apply shared Transformer layers, enabling greater computational depth without additional parameters while allowing representations traceable across successive loops. Across 31 non-coding RNA assays, RiboLoop models ranked first and second overall in zero-shot prediction of mutation effects on RNA activity. The top-ranked RiboLoop model outperformed Evo 2 (40B) using approximately 1/260 as many parameters while maintaining high inference throughput. With identical small predictors trained on each model's frozen representations, RiboLoop predicted secondary structure best on three of four standard test sets, and led in protein-binding prediction (22 data 
    
[^161]: 循环Transformer中的表达能力增益与冻结KV瓶颈

    Expressivity Gains and Frozen-KV Bottlenecks in Looped Transformers

    [https://arxiv.org/abs/2612.12433](https://arxiv.org/abs/2612.12433)

    循环Transformer的表达能力优势来自跨循环的并行上下文更新，而冻结KV缓存虽能将注意力计算降至线性复杂度，但在需要精细跨循环上下文交互的任务上会造成推理能力损失。

    

    循环Transformer通过复用权重共享的模块来扩展测试时计算量，但每次循环都刷新所有上下文的键和值需要 $O(Tn^2)$ 的注意力操作，并使自回归KV缓存内存扩大 $T$ 倍。只缓存一次键和值虽能使注意力计算在 $n$ 上保持线性（仅需单一缓存），但往往会降低推理准确性。通过对比标准循环Transformer（LT）与冻结KV循环Transformer（FLT），我们证明了二者的表达能力边界取决于跨循环的并行上下文更新。借助并行更新，LT无需额外注意力头即可匹配任何同深度的非权重共享Transformer，能够将任意多个单层注意力头折叠进两个单头循环中，并可在使用对数位置编码的情况下于两次循环内解决奇偶性问题。当对原始上下文进行少量自适应查询即可完成任务时（如有序性判断和长度相关的奇偶性问题），双循环FLT仍能与LT相匹配。然而，在有限精度的分块softmax下，冻结一个未...（原文摘要在此处截断）

    arXiv:2612.12433v1 Announce Type: cross  Abstract: Looped Transformers scale test-time compute by reusing a weight-shared block, yet refreshing all context keys and values every loop costs $O(Tn^2)$ attention operations and scales autoregressive KV memory by $T$. Caching keys and values once keeps attention linear in $n$ with a single cache, but often degrades reasoning accuracy. Comparing standard looped Transformers (LT) against frozen-KV looped Transformers (FLT), we show that their expressivity boundary depends on parallel cross-loop context updates. Through parallel updates, LT matches any unshared Transformer of the same depth without extra heads, folds arbitrarily many one-layer heads into two single-head loops, and solves parity in two loops with logarithmic positional encodings. Two-loop FLT still matches LT when a few adaptive queries over the raw context suffice, as on orderedness and length-dependent parity. Under finite-precision tiled softmax, however, freezing an unconte
    
[^162]: 接触作为人形机器人全身交互的统一世界模型接口

    Contact as a Unified World-Model Interface for Humanoid Whole-Body Interaction

    [https://arxiv.org/abs/2612.12429](https://arxiv.org/abs/2612.12429)

    ContactWM提出用成对接触token作为统一的世界模型接口来表示环境，使模型能够在碰撞前预判接触、从同一表示同时预测机器人与物体状态，从而高效实现人形机器人全身交互的运动跟踪。

    

    与昂贵的无模型强化学习相比，世界模型为人形机器人运动跟踪提供了一条高效路径。然而，现有的人形机器人世界模型仅观察机器人自身状态，或加入局部地面高度与净空信息，这些只能描述静态地形，而无法描述可移动的物体。我们提出了ContactWM，一种通过成对接触token来表示环境的世界模型。我们的核心洞察是：多样的交互共享同一个物理机制——局部身体表面接触，这使得可以在不同场景和物体之间采用统一的token表示。在每个想象的状态下，可微几何查询会在机器人连杆、物体和场景之间找到最近的身体表面对，并将每一对编码为一个token，其中包括距离很近但尚未发生接触的表面。因此，该世界模型能够在碰撞发生前预判接触，从相同的token同时预测机器人和物体的状态，并通过（接触对传递策略梯度）……

    arXiv:2612.12429v1 Announce Type: cross  Abstract: World models offer an efficient path to humanoid motion tracking compared to costly model-free reinforcement learning. However, existing humanoid world models observe only the robot state, or add local ground height and clearance, which describe static terrain but not movable objects. We introduce ContactWM, a world model that represents the environment through pairwise contact tokens. Our key insight is that diverse interactions share the same physical mechanism of local body-surface contact, enabling a uniform token representation across scenes and objects. At each imagined state, a differentiable geometry query finds the nearest body-surface pairs among robot links, objects, and the scene, and encodes each pair as a token, including surfaces that are close but not yet touched. The world model can therefore anticipate contact before impact, predict robot and object states from the same tokens, and pass policy gradients through the ap
    
[^163]: Vista：一个面向零样本多元时间序列异常检测的“先检测后验证”框架

    Vista: A Detect-then-Verify Framework for Zero-Shot Multivariate Time Series Anomaly Detection

    [https://arxiv.org/abs/2612.12423](https://arxiv.org/abs/2612.12423)

    Vista是一个无需训练的“先检测后验证”框架，先用固定统计检测器库进行高召回率异常初筛，再由LLM基于局部与跨通道证据进行验证，从而实现零样本多元时间序列异常检测。

    

    多元时间序列是云监控和工业遥测的核心，其中异常往往意味着服务降级或设备故障，而在部署时目标域的标签仍然稀缺。无标签的统计检测器能够快速扫描长流数据，但其原始异常分数无法在未知故障类型间可靠校准，并且无法确定事件边界和受影响的通道。近期的LLM检测器提供了一种零样本替代方案，然而对长且大部分正常的数据流进行提示会迫使模型全局搜索罕见事件；独立扫描各通道还会遗漏相关性断裂，并导致LLM调用次数随通道数量增长。我们提出了Vista（可验证的统计时间序列异常检查），这是一个无需训练的“先检测后验证”框架，它将高召回率的统计筛选与基于局部证据和跨通道证据的LLM验证分离开来。第一阶段运行固定的统计检测器库来（原文在此处截断）

    arXiv:2612.12423v1 Announce Type: cross  Abstract: Multivariate time series are central to cloud monitoring and industrial telemetry, where anomalies signal service degradation or equipment faults while target-domain labels remain scarce at deployment. Label-free statistical detectors scan long streams quickly, yet their raw anomaly scores cannot be calibrated reliably across unknown fault types and leave event boundaries and affected channels unresolved. Recent LLM detectors offer a zero-shot alternative, yet prompting over long, mostly normal streams forces global search for rare events; scanning channels independently also misses correlation breaks and causes LLM calls to scale with channel count. We present Vista (Verifiable Inspection of Statistical TimeSeries Anomalies), a training-free detect-then-verify framework that separates high-recall statistical screening from LLM verification grounded in local and cross-channel evidence. Stage 1 runs a fixed statistical detector bank to 
    
[^164]: $p$-系统上随机顺序次模最大化的首项常数

    Leading Constants for Random-Order Submodular Maximization over $p$-Systems

    [https://arxiv.org/abs/2612.12415](https://arxiv.org/abs/2612.12415)

    本文提出一种单遍随机顺序算法，在多项式时间与近线性内存下，将 $p$-系统约束下次模最大化的近似因子首项常数从 2 改进为 $e/(e-1)\approx 1.58$，并适用于线性、单调与非负次模目标函数。

    

    我们研究单遍次模最大化问题，其中元素以均匀随机顺序到达，可行集构成一个 $p$-系统，即一个向下封闭的集合族，其中任一集合的任意两个极大可行子集的大小之比至多为因子 $p$。这类约束下的近似比随 $p$ 线性增长，我们寻求在内存与秩近线性、运行时间为多项式的算法所能达到的近似因子 $cp+o(p)$ 中最小的首项常数 $c$。对于一般的 $p$-系统，此前多项式时间算法的保证为 $c=2$，而 $c=1$ 仅在关于秩和 $p$ 呈指数级运行时间的算法中被知晓。对于每一个 $p$-系统，我们在多项式时间内针对线性、单调以及非负次模目标函数获得了 $c=e/(e-1)$。该算法使每个采样的贪心解的接受规则在整遍扫描结束前保持活跃，从而可用单个递归式对所有样本进行计账，并且我们证明了该递归式无法给出更小的……

    arXiv:2612.12415v1 Announce Type: cross  Abstract: We study one-pass submodular maximization in which the elements arrive in uniformly random order and the feasible sets form a $p$-system, a down-closed family in which any two maximal feasible subsets of a set differ in size by at most a factor $p$. Approximation factors for these constraints grow linearly in $p$, and we ask for the smallest leading constant $c$ in a factor $cp+o(p)$ that polynomial-time algorithms with memory near-linear in the rank can achieve. For general $p$-systems the previous polynomial-time guarantees have $c=2$, and $c=1$ was known only with running time exponential in the rank and $p$. For every $p$-system we obtain $c=e/(e-1)$ in polynomial time for linear, monotone, and nonnegative submodular objectives. The algorithm keeps the acceptance rule of every sampled greedy solution active until the end of the pass, so that a single recurrence charges all samples, and we show that this recurrence cannot give a sma
    
[^165]: 大规模论证强度评估：大语言模型中的贝叶斯相关性与条件概率之比较

    Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models

    [https://arxiv.org/abs/2612.12407](https://arxiv.org/abs/2612.12407)

    该研究将确证理论中的贝叶斯相关性度量引入大语言模型评估，通过对六个系列共 27 个指令微调模型的实验，证明相关性得分 R(Y,X) 在区分健全论证与不健全论证方面优于条件概率 P(Y|X)，并量化了两种度量之间的重叠与吸收关系。

    

    给定输入 X，大语言模型会输出后续内容 Y 跟随出现的概率 P(Y|X)。LLM 利用这些概率来生成文本，而用户可能将高概率解读为对输出正确性的信心。然而，即使 X 与 Y 的真实性无关，P(Y|X) 也可能很高。确证理论将概率和相关性视为论证强度的两个维度。我们为大语言模型适配了一种相关性度量方法，并提出两个问题：(1) 相关性得分 R(Y, X) 在区分健全论证与不健全论证方面，是否比概率 P(Y|X) 更有效？健全论证是指由完整句子且为真所构成的论证（例如，X = "The capital of France is"，Y = "Paris"）。(2) 在区分健全与不健全论证时，概率与相关性之间存在多少重叠与吸收关系？我们通过来自六个系列的 27 个指令微调大语言模型（参数规模从 1……）来回答这些问题。

    arXiv:2612.12407v1 Announce Type: cross  Abstract: Given an input $X$, a large language model (LLM) outputs the probability $P(Y \mid X)$ that an output $Y$ will follow. An LLM uses such probabilities to generate text, and a user may interpret a high probability as confidence that the output is correct. Yet $P(Y \mid X)$ can be high even when $X$ is not relevant to the truth of $Y$. Confirmation theory treats probability and relevance as two dimensions of argument strength. We adapt a relevance measure for LLMs and ask two questions: (1) Does the relevance score $R(Y, X)$ distinguish sound arguments from unsound ones better than probability $P(Y \mid X)$? Sound arguments are arguments with true completed sentences (e.g., $X$ = "The capital of France is" and $Y$ = "Paris"). (2) How much overlap and absorption is there between probability and relevance (in separating sound from unsound arguments)? We answer these questions using 27 instruction-tuned LLMs from six families, ranging from 1
    
[^166]: CookLab：演化物理与化学过程多模态感知的基准测试

    CookLab: Benchmarking Multimodal Perception of Evolving Physical and Chemical Processes

    [https://arxiv.org/abs/2612.12352](https://arxiv.org/abs/2612.12352)

    CookLab以烹饪为受控实验场景，提供了26.86小时的同步视觉、热成像、声学、嗅觉、湿度和温度多模态测量数据，填补了现有基准在嗅觉感知和连续过程演化建模方面的空白，可用于评估模型对演化物理化学过程中可见与隐藏状态的感知能力。

    

    理解演化的物理与化学过程对于食品制造、生物制造和材料科学等应用至关重要。然而，这些过程的底层状态往往只能被部分观测，需要从多种感知模态获取信息。现有的多模态基准主要聚焦于视觉、语言和声学观测，对嗅觉感知和连续过程演化的覆盖十分有限。我们提出了CookLab，一个面向演化物理与化学过程多模态感知的数据集与基准。以烹饪作为受控实验场景，CookLab提供了26.86小时的同步视觉、热成像、声学、嗅觉、湿度和温度测量数据，涵盖九个食物类别和多种不同条件。我们建立了涵盖食物识别、可见状态与隐藏状态估计、跨模态预测、隐藏表面生成、内部温度估计等任务的基准测试。

    arXiv:2612.12352v1 Announce Type: new  Abstract: Understanding evolving physical and chemical processes is essential for applications in food manufacturing, biomanufacturing, and materials science. Yet their underlying states are often only partially observable, requiring information from multiple sensory modalities. Existing multimodal benchmarks largely focus on visual, language, and acoustic observations, with limited coverage of olfactory sensing and continuous process evolution. We introduce CookLab, a dataset and benchmark for multimodal perception of evolving physical and chemical processes. Using cooking as a controlled experimental setting, CookLab provides 26.86 hours of synchronized visual, thermal, acoustic, olfactory, humidity, and temperature measurements across nine food categories and varied conditions. We establish benchmark tasks spanning food recognition, visible- and hidden-state estimation, cross-modal prediction, hidden-surface generation, internal-temperature est
    
[^167]: 路径选择即生成建模：论生成流网络与Logit路径选择的等价性与泛化

    Route Choice as Generative Modeling: On the Equivalence and Generalization of Logit Route Choice via Generative Flow Networks

    [https://arxiv.org/abs/2612.12346](https://arxiv.org/abs/2612.12346)

    本文证明生成流网络在可加成本下与Logit路径选择分布精确等价，建立了生成建模、强化学习与交通科学之间的三方等价关系，并通过非可加奖励函数将路径选择建模推广到能捕捉路径级特征的更一般情形。

    

    我们证明生成流网络在链路可加成本与Boltzmann奖励下能够精确恢复Logit路径选择分布。通过结合已确立的GFlowNet与最大熵强化学习（MaxEnt RL）的等价性，以及已知的MaxEnt RL与递归Logit之间的联系，我们巩固了一个连接生成建模、强化学习与交通科学的三方等价关系。每个GFlowNet训练目标都在相应的数学粒度上映射到经典的交通分配方法：流匹配对应流守恒，细节平衡对应Dial的STOCH算法，轨迹平衡对应基于路径的Logit加载。超越可加成本的情形，GFlowNet还支持能够捕捉路径级特征的非可加奖励函数。八个受控实验验证了这些理论发现以及GFlowNet在路径选择建模中的适用性。

    arXiv:2612.12346v1 Announce Type: new  Abstract: We show that Generative Flow Networks (GFlowNets) recover the exact logit route choice distribution under link-additive costs and the Boltzmann reward. By combining the established GFlowNet-MaxEnt RL equivalence with the known MaxEnt RL-Recursive Logit connection, we consolidate a three-way equivalence linking generative modeling, reinforcement learning, and transportation science. Each GFlowNet training objective maps to a classical traffic assignment counterpart at matched mathematical granularity: Flow Matching to flow conservation, Detailed Balance to Dial's STOCH, Trajectory Balance to path-based logit loading. Beyond the additive case, GFlowNet supports non-additive reward functions that capture route-level features. Eight controlled experiments validate the theoretical findings and applicability of GFlowNet for route choice modeling.
    
[^168]: 残差感知稀疏化与剪枝：在稀疏化或剪枝过程中保护主子空间

    Residual-Aware Sparsification and Pruning: Protecting Principal Subspaces During Sparsification or Pruning

    [https://arxiv.org/abs/2612.12340](https://arxiv.org/abs/2612.12340)

    提出无需训练的RASP方法，通过将权重矩阵分解为受保护的低秩主成分与残差部分、仅对残差进行稀疏化或剪枝来保护主奇异方向，在50%稀疏度下相比GRIFFIN、WANDA和TEAL显著提升生成性能。

    

    在大语言模型（LLM）中，线性层占据了绝大部分参数量和内存流量。剪枝和激活稀疏化方法可以降低这些成本，但通道级掩码可能会破坏原始投影的主奇异方向。我们提出了残差感知稀疏化与剪枝，这是一种无需训练的包装方法，它保护一个低秩主成分，并将稀疏化限制在残差部分。对于每个目标权重矩阵 W = Lr + Rr，RASP 用 Lr + RrM 来替代直接掩码 WM。由此产生的线性逼近误差由残差奇异值尾部所界定，从而提供了显式的、由秩控制的权衡。在 50% 等效稀疏度下，在所评估的 Llama 和 Gemma 模型上，RASP 的平均生成得分相比 GRIFFIN 最高提升 7.33 分，相比 WANDA 提升 7.93 分，相比 TEAL 提升 2.10 分。在 Gemma 2 9B IT 上，TEAL+RASP 在四个单项生成基准上也超过了稠密推理的表现。

    arXiv:2612.12340v1 Announce Type: cross  Abstract: Linear layers account for much of the parameter count and memory traffic in large language models (LLMs). Pruning and activation sparsity methods reduce these costs, but channel-level masks can disrupt dominant singular directions of the original projection. We propose Residual-Aware Sparsification and Pruning (RASP), a training-free wrapper that protects a low-rank principal component and confines sparsification to the residual. For each targeted weight matrix W = Lr + Rr, RASP replaces direct masking WM with Lr + RrM.   The resulting linear approximation error is bounded by the residual singular-value tail, providing an explicit rank-controlled trade-off. At 50% equivalent sparsity, RASP improves average generation scores by up to 7.33 points over GRIFFIN, 7.93 over WANDA, and 2.10 over TEAL across the evaluated Llama and Gemma models. On Gemma 2 9B IT, TEAL+RASP also exceeds dense inference on four individual generation benchmarks. 
    
[^169]: 学习推断理论：作为基础模型测试时计算的框架

    Inferential Theory of Learning as a Framework for Test-Time Computation in Foundation Models

    [https://arxiv.org/abs/2612.12325](https://arxiv.org/abs/2612.12325)

    本文提出将Michalski的学习推断理论（ITL）作为概念框架，用以刻画基础模型在部署时通过提示、检索、工具调用、多步推理等测试时干预所进行的超越归纳的多策略、目标导向推理。

    

    基础模型是在统计学习原理下训练的拥有数十亿参数的神经网络，用于在推理阶段对多种多样的事物进行归纳推理。然而，基础模型越来越多地被部署在其所依赖的统计原理可能不再成立的场景中。在部署过程中，用户会通过提示、指令、示例演示、类比、检索、工具调用、记忆、验证、搜索以及多步推理等方式干预这些系统的功能。这些操作改变了推理时可用的有效知识状态，而这些变化仅靠归纳是无法充分描述的。本文认为，Michalski的学习推断理论（ITL）为将已部署的基础模型描述为多策略、目标导向的推理系统提供了有用的概念基础。在学习推断理论中，学习被建模为通过知识变换（transmutations）对知识进行的转换……

    arXiv:2612.12325v1 Announce Type: cross  Abstract: Foundation models are billion-parameter neural networks that are trained under statistical learning principles to reason inductively regarding multifarious tasks at inference. However, foundation models are increasingly deployed in settings where the statistical principles that they were trained on may not hold. During deployment, users intervene in these systems' functionality through prompts, instructions, demonstrations, analogies, retrieval, tool calls, memory, verification, search, and multi-step reasoning. These operations change the effective knowledge state available at inference time, all of which are not well described by induction alone. This paper argues that Michalski's Inferential Theory of Learning (ITL) provides a useful conceptual basis for describing deployed foundation models as multistrategy, goal-directed inference systems. In ITL, learning is modeled as the transformation of knowledge through transmutations such a
    
[^170]: 面向猪只重识别与长期跟踪的合成到真实耳标检测与读取

    Synthetic-to-Real Ear Tag Detection and Reading for Swine Re-Identification and Long-Term Tracking

    [https://arxiv.org/abs/2612.12321](https://arxiv.org/abs/2612.12321)

    提出了 SwineTagNet 与 RosterID：前者利用合成图像训练耳标定位器、结合预训练读取器，无需人工标注耳标数据；后者将稀疏的耳标读取结果与任意跟踪器的匿名轨迹结合，按已知名册离线地为轨迹片段分配身份，从而实现群养猪只的重识别与长期跟踪。

    

    群养猪舍中的个体动物重识别（Re-ID）是在遮挡情况下进行跟踪所必需的，但由于动物之间视觉相似度极高，该任务十分困难。耳标为每只动物提供唯一且固定的身份标识，并在养猪业中被广泛使用，但对于固定摄像头而言，耳标只能间歇性地被看到。我们提出了 SwineTagNet，它将由合成图像训练的耳标定位器与预训练的读取器相结合，无需来自目标部署环境的人工标注耳标训练图像。为了从这些稀疏的读取结果中识别动物个体，我们引入了 RosterID，这是一种离线方法，可将耳标读取结果与来自任意跟踪器的匿名轨迹相结合。它在可能发生身份切换的位置对轨迹进行切分，并利用已知的名册（roster）联合为切分后的轨迹片段分配身份。当某个轨迹片段的身份仍无法确定时，RosterID 会报告一组候选动物ID。我们使用三种现成的边界框跟踪器对 RosterID 进行了评估。

    arXiv:2612.12321v1 Announce Type: cross  Abstract: Individual animal re-identification (Re-ID) in group-housed pens is needed for tracking through occlusions but is difficult because of high visual similarity between animals. Ear tags provide unique, fixed identity for each animal and are widely used in swine herds, but are only intermittently visible to a fixed camera. We present SwineTagNet, which combines a tag localizer trained on synthetic images with a pretrained reader, requiring no manually labeled ear-tag training images from the target deployment. To identify animals from these sparse reads, we introduce RosterID, an offline method that combines them with anonymous tracks from any tracker. It divides tracks at plausible identity switches and jointly assigns identities to the resulting tracklets using a known roster. When a tracklet's identity remains unresolved, RosterID reports a set of candidate animal IDs. We evaluate RosterID with three off-the-shelf bounding-box trackers
    
[^171]: EconSecBench：大语言模型智能体的经济安全性基准测试

    EconSecBench: Benchmarking the Economic Security of LLM Agents

    [https://arxiv.org/abs/2612.12320](https://arxiv.org/abs/2612.12320)

    该论文提出了包含48个场景的EconSecBench基准，评估发现10个大语言模型智能体在对抗性商业交互中均会遭受经济损失（损失率达5.6%至74.3%），其中9个模型即使在正常场景下也会亏损，凸显了智能体经济安全性研究的必要性。

    

    被委托管理业务运营的智能体应当以公司的最佳利益为行动准则。即使是对智能体能力的简单使用，例如进行购买、发放退款或修改合同，一旦出现错误或遭到操纵，都可能带来金钱上的后果。我们提出了EconSecBench，这是一个包含48个场景的基准测试，用于测试基于大语言模型的智能体完成具有经济影响的商业请求（包括良性请求和对抗性请求）的能力。我们开展了广泛的实证研究，在所有场景和设置下评估了10种不同的语言模型（共计2,880个智能体-环境交互回合）。我们发现，所有十个模型在面对对抗性商业交互时都会遭受经济损失，损失率介于5.6%至74.3%之间；而即使在真实（非对抗）场景下，也有九个模型出现经济损失。我们的结果共同凸显了将商业智能体的经济安全性作为研究课题的重要性。

    arXiv:2612.12320v1 Announce Type: new  Abstract: Agents entrusted with managing business operations are expected to act in the best interests of their companies. Even simple uses of agent capabilities, such as making a purchase, issuing a refund, or making changes to a contract, may have monetary consequences in case of mistakes or manipulation. We introduce EconSecBench, a benchmark of 48 scenarios to test the ability of LLM-based agents to complete economically consequential business requests, both benign and adversarial. We conduct an extensive empirical study evaluating 10 different language models across all scenarios and settings (for a total of 2,880 agent-environment episodes). We find that all ten models incur losses when subject to adversarial business interactions, with loss rates ranging from 5.6% to 74.3%, while nine models incur economic loss even in genuine settings. Together, our results highlight the importance of studying the economic security of business agents as a 
    
[^172]: 在重新实现的量子比特系统辨识基准上对AI智能体进行校准的不确定性研究：一项共形（Conformal）研究

    Calibrated uncertainty for AI agents on a re-implemented qubit system-identification benchmark: a conformal study

    [https://arxiv.org/abs/2612.12317](https://arxiv.org/abs/2612.12317)

    该论文通过自行重新实现的单量子比特系统辨识基准QLB-mini发现，AI智能体的不确定性区间实际覆盖率远低于其声称的90%（分布内仅0.569），而标准共形校准虽能恢复平均覆盖率，却掩盖了不同实验卡片族之间以及分布偏移下的严重覆盖差距。

    

    将模型拟合到模拟量子实验的智能体所给出的误差棒，其失效频率远高于其声称的水平，而标准的共形修正方法虽然恢复了平均覆盖率，却掩盖了组与组之间的巨大差距。我们在QLB-mini上展示了这一点，QLB-mini是一个仿照Quantum Lab Bench风格构建的单量子比特系统辨识任务。这是我们自己的重新实现，而非原始基准。智能体观察带噪声的计数数据，并在12个留出设置处预测结果概率，每个预测均配有90%置信区间。其自身的区间在分布内仅覆盖了0.569的真实值，而在更难的实验卡片族上覆盖率仅为0.163。Split conformal（分裂共形）校准将平均覆盖率提升至0.894，但在一个卡片族上覆盖率为1.000，在另一个卡片族上仅为0.756，且在我们设置的四个分布偏移中的两个下，覆盖率分别低至0.529和0.732。学习到的局部尺度方法和共形化分位数回归能给出更窄的区间，但在分布偏移下失去覆盖率。在我们测试的方法中，只有来自偏移条件下的标注数据（摘要在此处截断）……

    arXiv:2612.12317v1 Announce Type: new  Abstract: Agents that fit models to simulated quantum experiments give error bars that miss far more often than claimed, and the standard conformal fix restores the average while hiding large gaps between groups. We show this on QLB-mini, a single-qubit system-identification task in the style of Quantum Lab Bench. It is our own re-implementation, not the original benchmark. An agent sees noisy counts and predicts outcome probabilities, each with a 90% interval, at 12 held-out settings. Its own intervals cover 0.569 of the true values in-distribution and 0.163 on a harder card family. Split conformal calibration brings the average to 0.894, but coverage is 1.000 on one card family and 0.756 on another, and only 0.529 and 0.732 under two of our four shifts. Learned local scales and conformalized quantile regression give narrower intervals, then lose coverage under shift. Among the methods we tested, only labelled data from the shifted condition, use
    
[^173]: RaPID：一种用于相控阵天线设计的基于人工智能的零样本辐射方向图代理模型

    RaPID: A Zero-Shot Radiation Pattern Surrogate Model Using Artificial Intelligence for Phased Array Antenna Design

    [https://arxiv.org/abs/2612.12307](https://arxiv.org/abs/2612.12307)

    本文提出开源的物理信息驱动AI代理模型RaPID，仅需廉价的小型阵列数据训练即可对任意规模的二维相控阵天线辐射方向图实现零样本预测，无需针对新阵列规模重新训练，并考虑了互耦等杂散辐射效应。

    

    精确的相控阵天线设计依赖于全波电磁仿真，其计算成本随着天线阵列规模的增大而急剧增加。机器学习（ML）是一种成熟的方法，可在设计自动化中替代昂贵且耗时的数值仿真。现有的大多数用作天线辐射建模代理模型的机器学习方法仅支持固定的阵列规模，一旦阵列规模发生变化，就需要基于数千次昂贵仿真进行重新训练。此外，这些方法忽略了杂散辐射项（天线单元间的互耦、不需要的表面波），导致辐射方向图预测不准确。在本文中，我们提出了RaPID，一个开源的物理信息驱动的代理模型，它仅通过廉价的小型阵列数据进行训练，即可对任意规模的二维天线阵列实现辐射方向图的零样本预测。所提出的方法之所以是零样本的，是因为它……

    arXiv:2612.12307v1 Announce Type: new  Abstract: Accurate phased-array antenna design depends on full-wave electromagnetic simulations, whose computational cost increases dramatically with antenna array size. Machine Learning (ML) is an established method for replacing expensive and time-consuming numerical simulations in design automation. Most existing ML approaches used as surrogate models for antenna radiation modeling support only a fixed array size. This requires retraining on thousands of expensive simulations if the array size changes. Moreover, they neglect the spurious radiation terms (mutual coupling of antenna elements, unwanted surface waves), leading to inaccurate radiation pattern prediction. In this paper, we present RaPID, an open-source physics-informed surrogate model that performs zero-shot prediction of radiation patterns for arbitrarily large two-dimensional antenna arrays, trained only on inexpensive small-array data. The proposed method is zero-shot because it p
    
[^174]: 基础模型中的鲁棒性

    Robustness in Foundation Models

    [https://arxiv.org/abs/2612.12299](https://arxiv.org/abs/2612.12299)

    本文提出了基础模型鲁棒性的统一框架，将鲁棒性划分为先验、后验和事后三种互补范式，强调鲁棒性应贯穿从预训练到部署和人机交互的整个模型生命周期。

    

    基础模型通过提供可适应广泛任务和模态的通用表示，彻底改变了人工智能领域。随着这些模型日益深入地集成到现实世界系统中，鲁棒性不再能被视为仅在部署阶段评估的单一属性。相反，鲁棒性贯穿于基础模型的整个生命周期，从预训练和适应到部署、监控以及人机交互。本综述基于三种互补的范式提出了基础模型鲁棒性的统一框架：先验鲁棒性，在预训练期间塑造模型表示；后验鲁棒性，在训练后对模型进行适应与对齐；以及事后鲁棒性，在部署期间对模型进行评估和防护。我们引入了初级鲁棒性和次级鲁棒性作为学习问题的互补视角，并利用它们来分析……

    arXiv:2612.12299v1 Announce Type: new  Abstract: Foundation models have transformed artificial intelligence by providing general-purpose representations that can be adapted to a wide range of tasks and modalities. As these models become increasingly integrated into real-world systems, robustness can no longer be viewed as a single property evaluated at deployment. Instead, robustness emerges throughout the entire lifecycle of a foundation model, from pretraining and adaptation to deployment, monitoring, and human interaction. This survey presents a unified framework for robustness in foundation models based on three complementary paradigms: a priori robustness, which shapes representations during pretraining; a posteriori robustness, which adapts and aligns models after training; and post hoc robustness, which evaluates and safeguards models during deployment. We introduce primary and secondary robustness as complementary perspectives on the learning problem and use them to analyze sel
    
[^175]: 编程实践中的行为信息学生建模

    Behavior-Informed Student Modeling in Programming Practice

    [https://arxiv.org/abs/2612.12297](https://arxiv.org/abs/2612.12297)

    该研究在编程实践的知识追踪中引入提交时间、编译错误等行为信息以改进DKT模型，发现尝试层级信号对下次尝试预测的提升最大且跨学期泛化良好。

    

    知识追踪通常通过题目序列和正确性结果来建模学生的学习过程。在编程实践中，这些交互序列可以辅以行为信息，例如提交时间和编译错误。我们研究引入行为信息是否能够改进深度知识追踪模型。我们比较了两种编程行为的表示方式：尝试层级信号，它总结学生在当前题目上的进展和近期活动；以及序列行为模式，它捕捉多次提交中反复出现的题目内行为。我们使用来自两个学期共912名CS1（计算机科学导论）学生的数据，评估每种表示方式对DKT性能的影响。尝试层级信号在下次尝试预测中带来了最大的性能提升，并且在跨学期时具有良好的泛化性。序列行为模式带来的总体提升较小，但在……方面信息更为丰富

    arXiv:2612.12297v1 Announce Type: new  Abstract: Knowledge tracing typically models student learning from sequences of problems and correctness outcomes. In programming practice, these interaction sequences can be supplemented with behavioral information such as submission timing and compile errors. We investigate whether incorporating behavioral information can improve Deep Knowledge Tracing (DKT) models. We compare two representations of programming behavior: Attempt-Level Signals, which summarize students' progress on the current problem and recent activity, and Sequential Behavior Patterns, which capture recurring within-problem behaviors across multiple submissions. Using data from 912 CS1 students across two semesters, we evaluate how each representation affects DKT performance. Attempt-Level Signals produced the largest improvement in next-attempt prediction and generalized across semesters. Sequential Behavior Patterns produced smaller overall gains but were more informative fo
    
[^176]: CoDyClust：面向微博流的约束动态聚类

    CoDyClust: Constrained Dynamic Clustering for Microblog Streams

    [https://arxiv.org/abs/2612.12291](https://arxiv.org/abs/2612.12291)

    提出了约束动态流聚类方法 CoDyClust，能够增量地对微博流进行主题聚类，保证通过转发或回复关联的帖子不被分离，并以有限的时间和内存处理数据流。

    

    微博是丰富的信息来源，但其持续产生的大量数据难以有效利用。将相似的帖子动态划分到聚类中，可以通过总结内容来促进微博流的知识发现。我们提出了一种名为 CoDyClust 的流聚类方法，旨在增量地维护微博的主题划分，防止通过转发或回复等方式相互关联的帖子被分离开来。据我们所知，目前尚无任何现有的增量微博聚类算法能够提供这一能力。CoDyClust 通过让聚类产生、演化，并在检测到不活跃后最终归档，从而适应底层数据分布随时间的变化。通过将不活跃的聚类从内存中移除，CoDyClust 能够在有限的时间和内存内处理数据流。通过在真实微博数据集上进行的大量实验，我们确定了相关配置……

    arXiv:2612.12291v1 Announce Type: cross  Abstract: Microblogs are a rich source of information, but the large amount of data they continuously generate is challenging to exploit. Dynamically partitioning similar posts into clusters facilitates knowledge discovery from microblog streams by summarizing their content. We propose a stream clustering approach called CoDyClust, designed to incrementally maintain a topical partition of microposts that prevents posts linked, for example, through a repost or a reply, from being separated. To our knowledge, no existing incremental micropost clustering algorithm offers this capability. CoDyClust adapts to changes in the underlying data distribution over time by letting clusters emerge, evolve, and eventually be archived once detected as inactive. By removing inactive clusters from memory, CoDyClust is able to process the data stream using bounded time and memory. Through extensive experiments on real microblog datasets, we identified configuratio
    
[^177]: textGrain：面向语言模型文本的熵校准水印方法

    textGrain: Entropy-Calibrated Watermarking for Language Model Text

    [https://arxiv.org/abs/2612.12290](https://arxiv.org/abs/2612.12290)

    该论文提出textGrain——一种熵校准的无偏水印方法，通过熵正则化最优传输框架将水印检测信号与采样熵减直接关联，并利用可连续调节的熵减预算在检测能力与生成多样性之间实现灵活平衡。

    

    文本水印技术通过在生成过程中嵌入统计信号，实现对模型生成文本的检测。其核心挑战在于如何在保持生成质量与多样性的同时实现可靠的检测。我们提出textGrain，这是一种无偏水印方法，通过一个可连续调节的熵减预算来平衡检测能力与生成多样性。该方法通过将每个词元位置上允许的熵减量设定为原始下一词元采样熵的一个比例来实现熵校准。我们将水印形式化为熵正则化的最优传输问题，其中正则项即为采样熵的减少量，该减少量等于采样词元与密钥化伪随机性之间的互信息。这一形式化直接将用于检测的水印信号与采样随机性的降低联系起来。为降低计算成本，我们开发了一种基于……（原文在此截断）

    arXiv:2612.12290v1 Announce Type: new  Abstract: Text watermarking enables the detection of model-generated text by embedding a statistical signal during generation. A central challenge is to achieve reliable detection while preserving generation quality and diversity. We introduce textGrain, an unbiased watermarking method that balances detection power and generation diversity through a continuously adjustable budget for entropy reduction. The method is entropy-calibrated by specifying the allowable entropy reduction at each token position as a fraction of the original next-token sampling entropy. We formulate watermarking as entropy-regularized optimal transport where the regularizer is the reduction in sampling entropy, which equals the mutual information between the sampled token and keyed pseudorandomness. This formulation directly connects the watermark signal used for detection to the reduction in sampling randomness. To reduce computational cost, we develop a construction based
    
[^178]: AgentMimic：基于智能体权重编辑的人形机器人全身控制跨本体迁移

    AgentMimic: Cross-Embodiment Transfer for Humanoid Whole-Body Control with Agentic Weight Editing

    [https://arxiv.org/abs/2612.12289](https://arxiv.org/abs/2612.12289)

    AgentMimic通过四个LLM智能体组成的闭环直接编辑预训练策略的权重，无需梯度训练或原始训练数据，即可将人形机器人全身运动追踪策略迁移到新的机器人本体上。

    

    全身运动追踪使人形机器人能够模仿多样化的行为，然而将已训练好的策略扩展到新的机器人本体，通常需要利用大规模运动数据和计算资源进行大量的重训练。我们提出了AgentMimic，它通过直接编辑权重，将预训练于一个人形机器人的追踪策略迁移到新的人形机器人上，无需基于梯度的训练。编辑权重不需要GPU训练、原始训练数据或其训练流水线。由于每次编辑都是通过推理网络如何控制机器人得出的，编辑权重能够更深入地理解策略，而不是将其视为黑盒。AgentMimic利用由四个前沿LLM智能体组成的闭环。网络智能体检查预训练策略，识别需要修改哪些权重或层，以及是否需要添加额外的层。研究智能体在仿真中研究网络的不同部分

    arXiv:2612.12289v1 Announce Type: cross  Abstract: Whole-body motion tracking enables humanoids to imitate diverse behaviors, yet extending existing trained policies to a new embodiment typically requires substantial retraining with large-scale motion data and compute. We present AgentMimic, which transfers a tracking policy pretrained on one humanoid to new humanoids by directly editing its weights, without gradient-based training. Editing the weights does not require GPU training, the original training data, or its training pipeline. Since each edit is derived by reasoning about how the network controls the robot, editing weights enables a greater understanding of the policy rather than treating it as a black box. AgentMimic leverages a closed loop of four frontier LLM agents. A network agent inspects the pretrained policy and identifies which weights or layers to modify and whether additional layers are needed. A study agent investigates different parts of the network in simulation 
    
[^179]: ChemVD：通过分层对比对齐构建开放世界反应变量空间

    ChemVD: Constructing Open-world Reaction Variable Spaces via Hierarchical Contrastive Alignment

    [https://arxiv.org/abs/2612.12286](https://arxiv.org/abs/2612.12286)

    ChemVD提出了一种分层开放候选检索框架，通过共享嵌入空间中的反应-类别联合条件化试剂检索、多正例对比学习以及产率感知监督与化学约束，从不断扩大的候选集中构建紧凑高价值的反应变量子空间，实现更高效的实验条件筛选。

    

    反应条件推荐应当从不断扩大的候选集中构建紧凑、高价值的变量子空间，以实现更高效的实验搜索。然而，现有的通过训练来恢复历史条件或对预定义候选进行排序的方法，在稀疏比较监督下难以泛化到未见过的试剂，也难以有效建模反应类别与试剂之间的联合依赖关系。为解决这些局限，我们提出了化学变量空间设计——一个用于构建紧凑筛选空间的分层开放候选检索框架。ChemVD在共享嵌入空间中同时以反应和类别为条件进行试剂检索；多正例对比学习从多个已标注的替代方案中学习，而产率感知监督与化学约束则引导排序趋向有效的反应条件。在HTE-OOD数据集上，在20%的筛选预算下，ChemVD实现了平均可达到的最大……（摘要原文在此处被截断）

    arXiv:2612.12286v1 Announce Type: new  Abstract: Reaction condition recommendation should construct compact, high-value variable subspaces from expanding candidate sets for more efficient experimental search. However, existing methods trained to recover historical conditions or rank predefined candidates struggle to generalize to unseen reagents under sparse comparative supervision, or to effectively model joint reaction-category-reagent dependencies. To address these limitations, we propose Chemical Variable-space Design (ChemVD), a hierarchical open-candidate retrieval framework for compact screening-space construction. ChemVD jointly conditions reagent retrieval on reactions and categories in a shared embedding space. Multi-positive contrastive learning learns from multiple annotated alternatives, while yield-aware supervision and chemical constraints guide rankings toward productive reaction conditions. On HTE-OOD, under a 20% screening budget, ChemVD achieves a mean achievable max
    
[^180]: TempoSteer：学习时间组合与词汇方向引导以实现基于大语言模型的时间序列预测

    TempoSteer: Learning to Compose Time with Lexical Direction Steering for LLM-Based Time Series Forecasting

    [https://arxiv.org/abs/2612.12285](https://arxiv.org/abs/2612.12285)

    提出TempoSteer统一框架，通过可学习时间接口将观测值组合成紧凑时间token，并利用时间词汇方向引导机制将时间特征映射到词汇空间，从而充分释放大语言模型的语义先验以提升长期时间序列预测效果。

    

    大语言模型通过大规模预训练学习了广泛的知识和可迁移的序列表示，这为长期时间序列预测创造了新的机会。然而，现有方法通常采用固定的分词方案，这些方案强加了刚性的时间分组，可能会将相关的观测值分离。直接将数值投影到模型空间也只能提供与预训练期间学到的词汇结构之间的微弱连接。因此，大语言模型的语义先验未能得到充分利用。我们提出了TempoSteer，一个同时学习时间组合与词汇空间引导的统一框架。其可学习时间接口将观测值柔和地组合成紧凑的时间token，并能从大语言模型的隐藏状态中合成未来值。时间词汇方向引导机制提取紧凑的时间特征签名，并将其映射到对比性词汇方向。

    arXiv:2612.12285v1 Announce Type: new  Abstract: Large language models have learned broad knowledge and transferable sequence representations through large-scale pretraining. This creates new opportunities for long-term time series forecasting. However, existing methods often use fixed tokenization schemes. These schemes impose rigid temporal groupings and may separate related observations. Directly projecting numerical values into the model space also provides only a weak connection to the lexical structures learned during pretraining. As a result, the semantic priors of the LLM are not fully utilized. We propose TempoSteer, a unified framework for learning both temporal composition and lexical-space guidance. Its Learnable Temporal Interface softly composes observations into compact temporal tokens. It also synthesizes future values from the LLM hidden states. Temporal Lexical Direction Steering extracts compact temporal signatures and maps them to contrastive lexical directions. The
    
[^181]: 深度学习中优化的本质

    The Nature of Optimization in Deep Learning

    [https://arxiv.org/abs/2612.12284](https://arxiv.org/abs/2612.12284)

    该论文从“步长在即时下降与跨特征方向探索保护之间如何分配”的视角解释了训练后期梯度大而损失不再下降的现象，并通过最大化带符号下界 $Z_{\mathrm{YH}}$ 导出新优化器 YHO，在特定条件下精确退化为 Muon。

    

    在训练后期，梯度可能仍然很大，而损失却几乎不再下降。优化器是否已经耗尽了可用的下降空间，并陷入围绕某个局部极小值的振荡？为了回答这个问题，我们考察多次更新之后还剩下怎样的运动。运动可以在一个方向上相互抵消，而在另一个方向上不断累积。一个陡峭的峡谷使这一点变得具体：跨越峡谷两侧的大步可能彼此抵消，而沿倾斜谷底的小步却持续累加。当峡谷壁限制了步长时，进一步的进展取决于步长如何分配。梯度对齐可以最大化即时下降；有效的探索则在优化器尚不知道哪些特征方向将持续存在之前，保护跨特征方向的下降能力。我们以同一个共享参照来度量这种保护作用。最大化带符号下界 $(Z_{\mathrm{YH}})$ 给出 YHO，并在各向同性输入、零信号尺度的条件下恢复出精确的 Muon 优化器。这种分配方式预测了一种先付出代价、后获得收益的模式。

    arXiv:2612.12284v1 Announce Type: cross  Abstract: Late in training, gradients can remain large while the loss barely falls. Has the optimizer exhausted the available descent and settled into an oscillation around a local minimum? To answer this, we ask what motion remains after several updates. Movement can cancel in one direction and accumulate in another. A steep valley makes this concrete. Large steps across its walls can undo one another while small steps down its sloping floor keep adding up. When the walls limit step length, further progress depends on how that step is allocated. Gradient alignment maximizes immediate descent. Effective exploration protects descent across feature directions before the optimizer knows which will persist. We measure this protection against one shared reference. Maximizing the signed floor $(Z_{\mathrm{YH}})$ gives YHO and recovers exact Muon for isotropic inputs at zero signal scale. This allocation predicts an early cost and a later gain when dom
    
[^182]: 兵棋推演仿真中多智能体差异行为的观测

    Witnessing Discrepant Multi-Agent Behavior in Wargaming Simulations

    [https://arxiv.org/abs/2612.12278](https://arxiv.org/abs/2612.12278)

    本文提出了一个可解释的几何感知框架，通过结合可分离形状张量、弹性函数分析和最大均值差异三种分析手段，在以星际争霸多智能体挑战为兵棋测试平台的环境中，有效区分多智能体轨迹差异是源于隐藏策略行为（如激进追击子群）还是自然变化。

    

    在兵棋推演等多智能体环境中，运动可以提供关于引导群体行为的隐藏策略和战术角色的线索。难点在于判断观测到的轨迹之间的差异是表明了不同的行为，还是仅仅反映了自然变化。我们提出了一个可解释的、几何感知的框架，用于比较多智能体轨迹集合，并将与策略相关的行为与参考集体运动区分开来。以星际争霸多智能体挑战（StarCraft Multi-Agent Challenge）作为受控的多智能体兵棋推演测试平台，我们在包含一个激进追击子群的混合策略环境中对该框架进行了评估。该框架结合了三种分析：可分离形状张量用于描述智能体轨迹，弹性函数分析用于描述随时间变化的行为特征，最大均值差异用于比较观测集合。这些组件共同捕捉机动组织、交战动态以及分布差异。（注：原文摘要在此处截断）

    arXiv:2612.12278v1 Announce Type: cross  Abstract: In multi-agent settings such as wargaming, movement can provide clues about the hidden policies and tactical roles guiding a group's behavior. The challenge is to tell whether differences among the observed trajectories signal distinct behaviors or simply reflect natural variation. We present an interpretable geometry-aware framework for comparing multi-agent trajectory ensembles and distinguishing policy-linked behavior from reference collective motion. Using the StarCraft Multi-Agent Challenge as a controlled multi-agent wargaming testbed, we evaluate the framework in a mixed-policy setting containing an aggressive pursuit subgroup. The framework combines three analyses. Separable shape tensors describe agent trajectories, elastic functional analysis describes behavior features over time, and maximum mean discrepancy compares sets of observations. Together, these components capture maneuver organization, engagement dynamics, and dist
    
[^183]: 基于表格基础模型的上下文学习用于甲烷排放分类

    In-Context Learning with Tabular Foundation Models for Methane Emission Classification

    [https://arxiv.org/abs/2612.12277](https://arxiv.org/abs/2612.12277)

    该论文利用预训练表格基础模型的上下文学习能力，无需任务特定的参数更新即可自动区分天然气基础设施的正常排放与泄漏排放，为甲烷排放监管提供高效的机器学习分类方案。

    

    天然气生产基础设施产生的甲烷排放可分为排气性排放（即正常运行期间的预期排放）或泄漏性排放（即由泄漏引起的排放）。这一区分非常重要，因为相关法规正在制定中，将对过度的泄漏性排放处以罚款。当前的分类方法依赖于劳动密集型的手动光学气体成像（OGI）检测或现场传感器测量。虽然现场传感器比OGI成本更低，但它们可能难以区分排气性排放和泄漏性排放。由于泄漏性排放必须得到及时处理，使用机器学习进行自动分类可以提高效率。我们评估了使用预训练表格基础模型进行上下文学习（ICL）能否在无需任务特定神经参数更新的情况下提供有竞争力的结果。基于设备、甲烷排放率、事件持续时间和源高度等特征，我们将TabFM与逻辑回归进行了比较。

    arXiv:2612.12277v1 Announce Type: new  Abstract: Methane emissions from natural gas production infrastructure can be classified as vented, meaning expected during normal operation, or fugitive, meaning emissions caused by leaks. This distinction is important because regulations are being developed to impose fines for excessive fugitive emissions. Current classification methods rely on labor-intensive manual Optical Gas Imaging (OGI) surveys or on-site sensor measurements. Although less expensive than OGI, on-site sensors can have difficulty distinguishing vented from fugitive emissions. Because fugitive emissions must be addressed promptly, automated classification using machine learning could improve efficiency. We evaluate whether in-context learning (ICL) with a pretrained tabular foundation model can deliver competitive results without task-specific neural parameter updates. Using equipment, methane emission rate, event duration, and source height, we compare TabFM with Logistic Re
    
[^184]: 残差神经网络的可扩展且精确的局部Lipschitz估计

    Scalable and Accurate Local Lipschitz Estimation of Residual Neural Networks

    [https://arxiv.org/abs/2612.12268](https://arxiv.org/abs/2612.12268)

    本文提出一个可扩展的认证框架，通过将残差感知的半定条件分解为逐层计算并保留跳跃分支与非线性分支间的方向依赖性和抵消效应，实现了残差神经网络局部Lipschitz常数的精确估计。

    

    我们考虑估计残差神经网络局部Lipschitz常数的问题，残差神经网络是现代学习模型的重要构建模块。尽管Lipschitz常数是刻画神经网络敏感性与鲁棒性的基本度量指标，但对于残差结构而言，高效且精确地估计该常数仍然具有挑战性，因为其分支结构使认证式敏感性分析变得复杂。跳跃分支与非线性分支依赖于相同的输入扰动，若对它们分别进行估计，则会丢失两者之间的方向依赖性以及可能的相互抵消效应。在本工作中，基于近期针对前馈网络的逐层认证方法，我们开发了一个可扩展的框架，用于对残差神经网络进行认证且精确的局部l2范数Lipschitz估计。我们的框架将一个残差感知的半定条件分解为逐层计算，并传播所需的信息……

    arXiv:2612.12268v1 Announce Type: new  Abstract: We consider the problem of estimating the local Lipschitz constant of residual neural networks, which constitute an important building block of modern learning models. While the Lipschitz constant is a fundamental metric that characterizes the sensitivity and robustness of neural networks, estimating it efficiently and accurately for residual architectures remains challenging, as their branched structure complicates certified sensitivity analysis. The skip and nonlinear branches depend on the same input perturbation, and estimating them separately discards their directional dependence and possible cancellation. In this work, we develop a scalable framework for certified and accurate local l2-norm Lipschitz estimation of residual neural networks based on recent layer-wise certification for feedforward networks. Our framework decomposes a residual-aware semidefinite condition into layer-wise computations that propagate the required informa
    
[^185]: PM1：面向生物样本库规模的基因组、表型与影像多模态基础模型

    PM1: A Multimodal Foundation Model for Genomes, Phenotypes, and Images at Biobank Scale

    [https://arxiv.org/abs/2612.12226](https://arxiv.org/abs/2612.12226)

    该论文提出PM1——一个在超过33万名英国生物样本库参与者的基因、临床表型和医学影像数据上训练的多模态基础模型，通过通路化基因编码与中间融合架构学习患者级表征，推动精准医学发展。

    

    精准医学依赖于整合多样化的患者数据，包括遗传变异、临床表型和医学影像，以支持个性化的预防、诊断与治疗。然而，由于这些异构模态数据具有高维度和普遍缺失的特点，从中学习通用的患者级表征仍然极具挑战性。我们提出了Precision Medicine 1（PM1），一个多模态基础模型，它基于英国生物样本库（UK Biobank）337,129名个体的基因、临床和影像数据学习患者级表征，重点关注眼部及全身性状。为应对数据的高维度问题，PM1采用了包含模态专用编码器和共享Transformer骨干网络的中间融合架构，其中基于通路的基因型编码器在保留与性状相关的遗传变异的同时，学习所选生物通路内遗传变异的紧凑表征。此外，一种对比（学习）……（摘要原文在此处截断）

    arXiv:2612.12226v1 Announce Type: new  Abstract: Precision medicine relies on integrating diverse patient data, including genetic variants, clinical phenotypes, and medical imaging, to inform personalized prevention, diagnosis, and treatment. However, learning general patient-level representations from these heterogeneous modalities remains challenging due to their high dimensionality and pervasive missingness. We propose Precision Medicine 1 (PM1), a multimodal foundation model that learns patient-level representations across genetic, clinical, and imaging data from 337,129 individuals in the UK Biobank, with a focus on ocular and systemic traits. To address high data dimensionality, PM1 adopts an intermediate fusion architecture with modality-specific encoders and a shared transformer backbone, where a pathway-based genotype encoder learns compact representations of genetic variation within selected biological pathways while preserving trait-relevant variation. In addition, a contras
    
[^186]: 循环神经回路上的无反向传播局部无监督学习

    Backpropagation-Free Local Unsupervised Learning on Recurrent Neural Circuits

    [https://arxiv.org/abs/2612.12218](https://arxiv.org/abs/2612.12218)

    该论文提出一种无需反向传播、全局Softmax、外部标签及序列历史存储的模态无关通用无监督学习架构，借助有限传输延迟的因果概率模型和基于变分自由能的1跳局部分解，在任意循环神经图上实现严格局部的学习。

    

    现代深度学习依赖于多层反向传播、序列长度的激活缓存、全局归一化（Softmax或配分函数）以及通常针对特定模态的网络架构。我们提出了一种与模态无关的通用局部无监督学习架构，它可以在任意双向和循环神经图上以严格的1跳局部更新运行——无需反向传播、全局Softmax或模型采样阶段、外部标签或序列长度的历史存储。第一部分（第1–4节）建立了一个与分布无关的一般理论，统一了四个要素：（1）全回路的归一化概率密度估计；（2）具有有限传输延迟（1步滞后）的因果概率模型，该模型在任意循环图上自动保持单位全局归一化 Z(θ) ≡ 1；（3）基于变分自由能的1跳局部分解；（4）统一的局部梯度下降……

    arXiv:2612.12218v1 Announce Type: new  Abstract: Modern deep learning relies on multi-layer backpropagation, sequence-length activation buffers, global normalization (Softmax or partition functions), and often modality-specific network architectures. We propose a modality-agnostic, general-purpose local unsupervised learning architecture that operates on arbitrary bidirectional and cyclic neural graphs using strictly 1-hop local updates---without backpropagation, global Softmax or model-sampling phases, external labels, or sequence-length history storage. Part I (Sections 1--4) develops a distribution-agnostic general theory uniting four elements: (1) circuit-wide normalized probability density estimation, (2) a causal probabilistic model with finite transmission delay (1-step lag) that automatically preserves unit global normalization $Z(\theta) \equiv 1$ on arbitrary cyclic graphs, (3) 1-hop local decomposition via variational free energy, and (4) unified local gradient descent over 
    
[^187]: 超复数运算潜在空间

    Hypercomplex Operational Latent Spaces

    [https://arxiv.org/abs/2612.12214](https://arxiv.org/abs/2612.12214)

    该论文提出HOpLaS框架，将学习到的运算空间映射与参数化超复数算子相结合，能够从单步示例中学习可重复应用、可组合且可复用的序列变换，并通过可调的超复数域阶数$n$灵活控制模型。

    

    当学习到的变换按顺序应用时，一个算子产生的嵌入会成为下一个算子的输入，从而使误差能够在步骤之间传播。为了从单步示例中学习此类序列的变换，我们提出了超复数运算潜在空间（HOpLaS）。HOpLaS建立在运算潜在空间的基础上，将一个学习到的映射到运算空间的映射与参数化超复数（PH）算子相结合，这些算子在该空间内对实值嵌入进行变换。HOpLaS在维度为 $n$ 的超复数域中学习乘法规则，其中阶数 $n$ 是一个模型超参数。在图像表示和知识图谱上的实验测试了算子的重复应用、通过组合查询训练期间保留的关系，以及将固定算子与新学习的输入映射进行复用。我们将使用PH算子的HOpLaS与使用基于四元数算子的对应方法、仿射相似度与正交……

    arXiv:2612.12214v1 Announce Type: cross  Abstract: When learned transformations are applied in sequence, the embedding produced by one operator becomes the input to the next, allowing errors to propagate across steps. To learn transformations for such sequences from single-step examples, we introduce Hypercomplex Operational Latent Spaces (HOpLaS). Building on Operational Latent Spaces, HOpLaS combines a learned map into an operational space with parameterized hypercomplex (PH) operators that transform real-valued embeddings within that space. HOpLaS learns the multiplication rule in a hypercomplex domain of dimension $n$, where the order $n$ is a model hyperparameter. Experiments on image representations and knowledge graphs test repeated application, composition to query relations withheld during training, and reuse of a fixed operator with a newly learned input map. We compare HOpLaS with PH operators with counterparts using quaternion-based operators, affine similarities with ortho
    
[^188]: Transformer 可以进行多分类的上下文学习：各向同性决定泛化能力

    Transformers Can Learn Multiclass Classification In-Context: Isotropy Governs Generalization

    [https://arxiv.org/abs/2612.12209](https://arxiv.org/abs/2612.12209)

    本文提出谱数据生成框架，证明类中心向量的各向同性（由稳定秩量化）决定上下文学习的泛化性能，并从理论上证明线性 Transformer 能以接近最优的每标签样本复杂度完成多分类上下文学习，同时揭示标签不平衡下多数类查询更易分类、少数类查询更易出错的现象。

    

    上下文学习在基于 Transformer 的大型语言模型中扮演着核心角色，但其理论理解仍然有限。在本工作中，我们在更贴近现实的设置下研究多分类上下文学习，包括各向异性的类中心与标签不平衡等问题，并为此引入了一个谱数据生成框架，该框架可以构造具有指定奇异谱的类中心矩阵。我们首先证明了以稳定秩衡量的类中心向量各向同性能够提升上下文学习的泛化性能。从元学习的视角出发，我们的定理表明，线性 Transformer 能够以接近最优的每标签样本复杂度学习多分类的上下文分类，将先前的理论保证从二分类情形推广到了多分类情形。在测试标签不平衡的场景中，我们的分析揭示：来自多数类的查询更容易被正确分类，而来自少数类的查询则更容易出错；此外……

    arXiv:2612.12209v1 Announce Type: new  Abstract: In-context learning plays a central role in transformer-based large language models, yet its theoretical understanding remains limited. In this work, we study multiclass in-context classification under more realistic settings, including anisotropic class centers and label imbalance, by introducing a spectral data generation framework that constructs class-center matrices with a prescribed singular spectrum. We first show that the isotropy of class-center vectors, as quantified by the stable rank, improves ICL generalization performance. From a meta-learning perspective, our theorem shows that linear transformers can learn multiclass in-context classification with near-optimal per-label sample complexity, extending prior guarantees beyond the binary setting. In the test label imbalance regime, our analysis reveals that queries from majority classes are easier to classify, while those from minority classes are more error-prone; moreover, r
    
[^189]: VSGL：通过双分支超维编码实现高效的图回归与分类

    VSGL: Efficient Graph Regression and Classification via Dual-Branch Hyperdimensional Encoding

    [https://arxiv.org/abs/2612.12207](https://arxiv.org/abs/2612.12207)

    提出统一的超维计算框架VSGL，通过“局部子结构+节点结构角色”双分支编码将图融合为单一超向量并结合闭式岭回归读出，无需可训练编码器参数，即可在图分类和图回归任务上全面超越GNN基线并显著加速训练。

    

    超维计算为图学习提供了一种轻量级的图神经网络替代方案，但其在图分类之外的能力仍未得到充分探索。本工作提出了向量符号图学习器，这是一个统一的超维计算框架，同时支持图分类以及单目标和多目标图回归。VSGL通过两个互补的分支对每个图进行编码：一个分支描述带属性的局部子结构，另一个分支描述节点的结构角色，并将二者融合为单个图超向量，整个过程不包含任何可训练的编码器参数。随后，通过闭式解拟合的岭回归读出层将该超向量映射到离散或连续的目标值。在十二个基准测试上的评估表明，与GNN基线相比，该方法在全部八个分类数据集上均取得更高的平均准确率，在全部四个回归数据集上均取得更低的均方根误差，同时训练速度获得了大幅提升。

    arXiv:2612.12207v1 Announce Type: new  Abstract: Hyperdimensional Computing (HDC) offers a lightweight alternative to Graph Neural Networks (GNNs) for graph learning, yet its capabilities beyond graph classification remain underexplored. This work introduces the Vector Symbolic Graph Learner (VSGL), a unified HDC framework supporting graph classification as well as single- and multi-target graph regression. VSGL encodes each graph through two complementary branches, one describing attributed local substructures and the other describing the structural roles of nodes, and fuses them into a single graph hypervector without any trainable encoder parameters. A ridge readout fitted in closed form then maps this hypervector to discrete or continuous targets. Evaluation across twelve benchmarks demonstrates higher mean accuracy on all eight classification datasets and lower root mean squared error on all four regression datasets compared with GNN baselines, alongside training speed-ups ranging
    
[^190]: 基于GNN-GVAE流水线的DNA旋转酶抑制剂抗生素发现：基于ChEMBL数据的案例研究

    GNN-GVAE pipeline for DNA-gyrase inhibitor antibiotic discovery: a case study on ChEMBL data

    [https://arxiv.org/abs/2612.12201](https://arxiv.org/abs/2612.12201)

    本研究提出了一种结合图神经网络（GNN）与图变分自编码器（GVAE）的流水线，利用ChEMBL数据构建QSAR模型预测分子活性，并借助GVAE探索化学空间以生成新的DNA旋转酶抑制剂候选分子，用于耐药菌感染的抗生素发现。

    

    DNA旋转酶抑制剂抗生素是一种通过阻断DNA旋转酶来杀灭细菌的抗菌药物，而细菌需要这种酶来复制和修复自身的DNA。发现此类新药至关重要，因为它们为对抗耐药性细菌感染提供了强有力的手段，尤其是针对大肠杆菌等革兰氏阴性菌——许多现有抗生素对此类细菌正在失效。在本研究中，我们提出了一个GNN-GVAE流水线，并以经过筛选的ChEMBL数据子集为案例研究，将其应用于DNA旋转酶抑制剂的发现。首先训练图神经网络从节点-边表示中预测分子生物活性，从而构建一个针对该靶点类别量身定制的数据驱动的定量构效关系（QSAR）模型。为了探索训练集之外的化学空间，我们引入了图变分自编码器（GVAE），它学习分子图的连续潜在表示，从而实现分子的生成与优化。

    arXiv:2612.12201v1 Announce Type: cross  Abstract: A DNA gyrase inhibitor antibiotic is a type of antibacterial drug that kills bacteria by blocking the DNA gyrase enzyme, which bacteria need to copy and repair their DNA. Discovering new drugs in this class is critically important because they offer a potent way to combat resistant bacterial infections, especially for Gram negative bacteria like E. coli, where many existing antibiotics are failing. In this study, we present a GNN GVAE pipeline applied as a case study for DNA gyrase inhibitor discovery using a curated subset of CHEMBL. A graph neural network is first trained to predict molecular bioactivity from node edge representations, providing a data driven Quantitative Structure Activity Relationship (QSAR) model tailored to this target class. To explore chemical space beyond the training set, we incorporate a Graph Variational Autoencoder (GVAE) that learns a continuous latent representation of molecular graphs and enables the ge
    
[^191]: 逐点弹性学习

    Pointwise Resilient Learning

    [https://arxiv.org/abs/2612.12196](https://arxiv.org/abs/2612.12196)

    该论文提出逐点弹性学习（PWR）框架，通过将单样本损失阈值作为约束并引入自适应松弛变量，在最小化期望损失的同时保障每个样本的损失上限，从而在标签噪声和输入损坏下显著提升模型的鲁棒性和尾部性能。

    

    基于统计风险最小化（SRM）的标准学习方法优化的是整体期望性能，但对最坏情况或单样本损失提供的保护有限，尤其是在标签噪声或输入损坏的情况下。我们提出逐点弹性学习（PWR），这是一个在联合最小化期望损失的同时，将单样本损失阈值作为约束条件加以强制执行的框架。每个训练样本都被约束为产生的损失低于用户定义的上限。为了处理不可满足约束的样本，我们引入自适应松弛变量来放宽个别约束。通过惩罚这些松弛变量的范数，我们可以控制期望性能与强制执行单样本约束之间的权衡。我们在年龄回归、自行车租赁需求回归和直接偏好优化上评估了PWR。在这些任务中，PWR展现出对噪声的更强鲁棒性和更好的尾部性能，同时在平均性能上存在一定的权衡。

    arXiv:2612.12196v1 Announce Type: new  Abstract: Standard learning approaches grounded in Statistical Risk Minimization (SRM) optimize overall expected performance, but provide limited safeguards against worst-case or per-sample losses, especially under label noise or input corruption. We propose Pointwise Resilient Learning (PWR), a framework that enforces per-sample loss thresholds as constraints while jointly minimizing the expected loss. Each training example is constrained to incur a loss below a user-defined limit. To accommodate infeasible instances, we introduce adaptive slack variables to relax individual constraints. By penalizing the norm of these slack variables, we can control the trade-off between the expected performance and enforcing per-sample constraints. We evaluate PWR on age regression, bike rental demand regression, and direct preference optimization. Across these settings, PWR shows improved robustness to noise and enhanced tail performance with a trade-off in av
    
[^192]: 标记化神经场：连续信号的结构化表示

    Tokenized Neural Fields: Structured Representations of Continuous Signals

    [https://arxiv.org/abs/2612.12185](https://arxiv.org/abs/2612.12185)

    提出了标记化神经场（TNF）统一框架，通过可学习标记与共享坐标条件解码器的交叉注意力交互，在稀疏、分散、非均匀的科学数据观测下实现对连续信号的更准确重建。

    

    我们提出了标记化神经场（Tokenized Neural Fields, TNF），这是一个通过一组紧凑的可学习标记（tokens）来表示连续信号的统一框架。这些标记通过一个共享的、以坐标为条件的解码器进行优化。与基于编码器的流水线或全局潜在编码不同，TNF 提供了一种结构化的标记化方式，其中标记通过交叉注意力机制与坐标查询进行交互。通过直接基于梯度优化来学习标记，而不是依赖于固定网格或图像块，TNF 能够自然地处理科学数据中典型的稀疏、分散、非均匀的观测模式。我们在一维函数、二维物理场（Navier-Stokes 流体动力学和模拟黑洞成像）、ERA5 天气再分析数据、二维自然图像以及三维场景上对 TNF 进行了验证。结果表明，与表示规模相同甚至大一个数量级的基于网格的方法和图像编码器相比，TNF 能够更准确地重建信号。

    arXiv:2612.12185v1 Announce Type: new  Abstract: We introduce Tokenized Neural Fields (TNF), a unified framework for representing continuous signals through a compact set of learnable tokens. The tokens are optimized against a shared coordinate-conditioned decoder. Unlike encoder-based pipelines or global latent codes, TNF provides a structured tokenization in which tokens interact with coordinate queries via cross-attention. By learning tokens directly through gradient-based optimization rather than from fixed grids or patches, TNF naturally handles the sparse, scattered, non-uniform observation regimes that are characteristic of scientific data. We validate TNF across 1D functions, 2D physical fields (Navier-Stokes fluid dynamics and simulated black-hole imaging), ERA5 weather reanalysis, 2D natural images, and 3D scenes. We show that TNF reconstructs signals more accurately than grid-based and image encoders whose representations are the same size or up to an order of magnitude larg
    
[^193]: TAP3R：面向循环3D重建的步调节奏时间退火方法

    TAP3R: Temporal Annealing of Pacing for Recurrent 3D Reconstruction

    [https://arxiv.org/abs/2612.12180](https://arxiv.org/abs/2612.12180)

    TAP3R是一种无需训练的流式3D重建方法，通过对慢速循环状态施加时间退火的记忆写入速率来保持全局几何一致性，并结合差异自适应的快速状态与门控位姿融合实现精确的局部跟踪。

    

    流式3D重建要求循环模型在整合新观测的同时保留来自早期帧的几何信息。对固定大小的潜在状态进行反复的强更新会侵蚀这些累积的证据，导致长序列上的轨迹漂移。我们发现，首选的记忆写入速率会随序列长度增加而降低，并且在长室内视频流中，其整体幅度比在各token之间的分配方式更为重要。基于这些发现，我们提出了TAP3R，一种无需训练的流式重建方法，采用慢速和快速两种循环状态。一个经过校准的时间写入速率退火调度随着观测的积累降低慢速状态的写入速率，以保存几何上下文，而一个差异自适应的快速状态负责跟踪局部运动。门控位姿融合将快速相对运动与慢速状态的位姿参考相结合，以维持全局一致性并实现精确的局部跟踪。

    arXiv:2612.12180v1 Announce Type: cross  Abstract: Streaming 3D reconstruction requires recurrent models to integrate new observations while retaining geometric information from earlier frames. Repeated strong updates to a fixed-size latent state can erode this accumulated evidence, leading to trajectory drift over long sequences. We find that the preferred memory write rate decreases with sequence horizon, and that its overall magnitude matters more than its allocation across tokens on long indoor streams. Motivated by these findings, we introduce TAP3R, a training-free streaming reconstruction method with slow and fast recurrent states. A calibrated temporal write rate annealing schedule reduces the slow state's write rate as observations accumulate to preserve geometric context, while a discrepancy-adaptive fast state tracks local motion. Gated pose fusion combines fast relative motion with the slow-state pose reference to maintain global consistency and accurate local tracking. Bot
    
[^194]: SOUR：通过训练时与测试时引导扩展合成数据用于小分子结构解析

    SOUR: Scaling Synthetic Data for Small Molecule Structure Elucidation via Train- and Test-Time Guidance

    [https://arxiv.org/abs/2612.12176](https://arxiv.org/abs/2612.12176)

    SOUR框架通过在训练和测试阶段将合成监督与实验证据相结合，在不完善的模拟条件和稀缺实验标注下有效扩展合成数据规模，提升串联质谱小分子结构解析的模型性能。

    

    合成数据可以减少对稀缺实验标注的依赖，但单纯增加其数量并不能保证提升模型性能。这一问题在从串联质谱进行结构解析的任务中尤为突出，因为高质量的实验标注非常有限，且光谱模拟器仍不完善。我们提出了SOUR，一个在训练和/或测试阶段扩展合成监督的框架，通过使合成数据贴合实验证据并容纳不完善的模拟结果。我们使用前向模拟来选择与目标实验光谱相关的合成样本，并构建虚拟优化轨迹。在训练阶段，这种监督支持光谱编码器的适配，并教导自回归生成器解读不完善的指纹信息并修正候选结构。在测试阶段，观测到的光谱引导针对特定查询的适配，而与新生成模拟光谱的比较则提供反馈信号。

    arXiv:2612.12176v1 Announce Type: new  Abstract: Synthetic data can reduce reliance on scarce experimental annotations but naively increasing its volume does not guarantee that it improves model performance. This is pronounced for structural elucidation from tandem mass spectra, where high-quality experimental annotation is limited and spectral simulators remain imperfect. We introduce SOUR, a framework for scaling synthetic supervision at training and/or test time by tailoring it to experimental evidence and accommodating imperfect simulations. We use forward simulation to select synthetic examples relevant to experimental spectra of interest and construct virtual refinement trajectories. In training, this supervision supports spectral encoder adaptation and teaches an autoregressive generator to interpret imperfect fingerprints and revise candidate structures. At test time, observed spectra guide query-specific adaptation, while comparisons with newly simulated spectra provide feedba
    
[^195]: BLADE：块级自适应掩码发现与误差补偿

    BLADE: Block-Level Adaptive Mask Discovery with Error Compensation

    [https://arxiv.org/abs/2612.12170](https://arxiv.org/abs/2612.12170)

    BLADE将整个模型的N:M稀疏压缩重构为块级局部求解序列，通过可微分的Gumbel-softmax掩码搜索和误差补偿机制吸收上游误差，以远低于端到端方法的训练成本达到学习掩码的质量。

    

    N:M稀疏性是硬件加速器所支持的模式，但在选择其掩码时，方法要么廉价要么高质量，无法兼得：一次性剪枝方法与端到端学习的掩码相比存在较大的质量差距，而作为学习型参考方法的MaskLLM在2:4稀疏度下需要超过一千个GPU小时和数百GB的GPU内存，在更高稀疏度下则会内存耗尽。我们提出了BLADE（块级自适应掩码发现与误差补偿），它以端到端方法成本的一小部分达到学习掩码的质量，其核心是将整个模型的N:M压缩重新构建为一系列块级局部的求解过程：每个块从已压缩的流中获取输入，并针对密集模型的输出进行训练，因此上游误差被吸收而非累积放大；每个求解过程在块的各组保留模式上运行可微分的Gumbel-softmax搜索，然后在冻结的掩码下重新优化幸存的权重。块局部掩码学习所看到的梯度会消失……（原文摘要到此被截断）

    arXiv:2612.12170v1 Announce Type: new  Abstract: N:M sparsity is the pattern hardware accelerates, but selecting its masks well is either cheap or good, not both: one-shot pruners leave a large quality gap to end-to-end learned masks, while the learned reference, MaskLLM, needs over a thousand GPU-hours and hundreds of gigabytes of GPU memory at 2:4, and runs out of memory beyond it. We present BLADE (Block-Level Adaptive mask Discovery with Error compensation), which reaches learned-mask quality at a small fraction of end-to-end cost by recasting whole-model N:M compression as a sequence of block-local solves: each block takes its inputs from the already-compressed stream and trains against the dense model's outputs, so upstream error is absorbed rather than compounded, and each solve runs a differentiable Gumbel-softmax search over the block's per-group keep-patterns, then re-optimizes the surviving weights under the frozen mask. Block-local mask learning sees a gradient that vanishe
    
[^196]: LabEvolve：面向量子电路编译的证据驱动程序演化

    LabEvolve: Evidence-Driven Program Evolution for Quantum Circuit Compilation

    [https://arxiv.org/abs/2612.12168](https://arxiv.org/abs/2612.12168)

    LabEvolve 提出了一种证据驱动的程序演化框架，通过模拟研究实验室的三个角色（LLM 主任、LLM 研究员与基于规则的控制器），依据诊断测量和统计检验来指导程序修改与保留，从而更有效地演化出能求解量子电路编译等问题的程序。

    

    许多工程问题（如量子电路编译）需要一个能在时间限制内求解未见实例的程序。利用大语言模型（LLM）进行程序演化可以找到这样的程序，但大多数现有框架存在三个局限：第一，它们仅根据评估结果来选择修改，而没有测量程序为何表现不佳；第二，即使差异在统计上不显著，它们也会保留平均分更高的新程序；第三，当进展停滞时，它们仍沿用相同的搜索策略。我们提出了 LabEvolve，这是一个证据驱动的框架，其组织方式类似于一个研究实验室，包含三个角色，它们均基于诊断测量和统计检验来做出决策。一个 LLM 主任根据对最优程序的测量结果规划下一步工作；LLM 研究员实现每个想法并在自己的实验中进行测试；一个基于规则的控制器只在候选程序通过配对统计检验时才替换原程序。

    arXiv:2612.12168v1 Announce Type: new  Abstract: Many engineering problems, such as quantum circuit compilation, require a program that solves unseen instances within a time limit. Program evolution with large language models (LLMs) can find such programs, but most existing frameworks have three limitations. First, they choose edits based on evaluation results, without measuring why a program falls short. Second, they keep new programs with higher mean scores even when the difference is not statistically significant. Third, they keep the same search strategy when progress stalls. We present LabEvolve, an evidence-driven framework organized like a research laboratory with three roles that base their decisions on diagnostic measurements and statistical tests. An LLM director plans next steps from measurements of the best programs. LLM researchers implement each idea and test it in their own experiments. A rule-based controller replaces a program only with one that passes a paired statist
    
[^197]: Bicameral：基于潜在张量重计算的内存高效Transformer

    Bicameral: Memory-Efficient Transformer via Latent Tensor Rematerialization

    [https://arxiv.org/abs/2612.12167](https://arxiv.org/abs/2612.12167)

    提出潜在张量重计算（LTR）方法，利用小型生成器从压缩潜在编码按需生成权重矩阵，将权重转化为可重计算的激活值，在不降低精度的情况下显著减少语言模型训练的内存占用。

    

    内存容量限制了在给定硬件上能够训练和服务的语言模型的规模。量化降低了每个权重的精度，但可训练参数的数量保持不变，主导训练内存开销的梯度和优化器状态也随之保持不变。我们提出了潜在张量重计算（LTR），该方法利用小型可学习的生成器，根据压缩的潜在编码按需生成每个权重矩阵，从而将标准矩阵转换为可重计算的激活值。作为一种降低精度的替代方案，LTR通过直接存储更少的参数和优化器状态来减少内存占用。此外，LTR利用未被充分利用的计算资源来减少必须存储的参数数量，且其全精度参数仍与量化技术兼容。我们通过Bicameral验证了LTR的有效性，这是一种LLaMA风格的Transformer架构，其权重矩阵按需生成。

    arXiv:2612.12167v1 Announce Type: new  Abstract: Memory capacity limits the size of language models that can be trained and served on given hardware. Quantization lowers the precision of each weight, but leaves the number of trainable parameters unchanged, and with it the gradients and optimizer states that dominate training memory. We introduce Latent Tensor Rematerialization (LTR), which generates each weight matrix on demand from compressed latent codes with small learned generators, and in doing so converts a standard matrix into a recomputable activation. This reduces memory usage by directly storing fewer parameters and optimizer states, as an alternative to lowering precision. Moreover, LTR leverages underutilized compute to reduce the number of parameters that must be stored, and its full-precision parameters remain compatible with quantization. We validate the effectiveness of LTR with Bicameral, a LLaMA-style transformer architecture whose weight matrices are generated on dem
    
[^198]: Algonauts项目2027挑战赛：人脑如何理解电子游戏

    The Algonauts Project 2027 Challenge: How the Human Brain Makes Sense of Video Games

    [https://arxiv.org/abs/2612.12155](https://arxiv.org/abs/2612.12155)

    该论文推出Algonauts项目2027挑战赛，提供与超过190小时fMRI数据对齐的游戏视频、音频、手柄操作及事件标注，以推动能够联合建模感知与行动、并可泛化到训练分布之外游戏的多模态大脑编码模型的发展。

    

    理解大脑如何将感知与行动联系起来是计算神经科学的核心目标之一，然而现有的大脑计算模型大多是为预测被动感知下的神经反应而构建的。为了推进对感知与行动联合过程的大脑建模，我们推出了2027年版的Algonauts项目挑战赛——“人脑如何理解电子游戏”，该挑战赛汇聚人工智能与生物智能领域的研究者，共同对游戏过程中的大脑活动进行建模。我们与Courtois神经建模项目（CNeuroMod）合作，提供了与五名被试超过190小时fMRI响应数据对齐的游戏视频、音频、手柄操作以及游戏事件标注，以支持开发能够泛化到训练分布之外的多模态大脑编码模型。模型将在分布内和分布外的游戏上进行测试……

    arXiv:2612.12155v1 Announce Type: new  Abstract: Understanding how the brain links perception and action is a central goal of computational neuroscience, yet computational models of the brain are mostly built to predict neural responses to passive perception. To advance brain modeling of joint perception and action, we introduce the 2027 edition of the Algonauts Project challenge, How the Human Brain Makes Sense of Video Games (https://algonautsproject.com/2027/), which brings together artificial and biological intelligence researchers in modeling brain activity during gameplay. In collaboration with the Courtois Project on Neural Modelling (CNeuroMod), we provide gameplay video, audio, controller actions, and game event annotations aligned with over 190 hours of fMRI responses from five subjects to support the development of multimodal brain encoding models that generalize beyond their training distribution. Models are tested on both in-distribution and out-of-distribution games, with
    
[^199]: FGA-WAM：通过联合视频-动作信号在自回归与非自回归世界动作模型间实现灵活的接地加速

    FGA-WAM: Flexible Grounded Acceleration Across Autoregressive and Non-Autoregressive World Action Models through Joint Video-Action Signals

    [https://arxiv.org/abs/2612.12151](https://arxiv.org/abs/2612.12151)

    提出FGA方法，通过轻量级跨模态注意力指纹联合检测动作状态与视觉上下文的变化，识别并跳过世界动作模型中的推理冗余块，在自回归与非自回归模型上跳过51.6-60.2%的动作专家计算，在保持任务成功率的同时大幅降低推理延迟。

    

    世界动作模型将视频预测与动作生成耦合在一起，但其推理成本仍然是高频闭环控制的主要障碍。这一瓶颈在具有独立动作专家的架构中尤为明显，其中迭代式动作去噪占每次调用延迟的54-77%。在多次推理调用中，当某个动作块的输入和视觉上下文变化都很小时，它可能会重新推导一个已经计算过的更新。我们将这种现象称为“推理冗余”，并证明要可靠地检测它，需要同时考虑动作状态和视觉上下文的变化。基于这一观察，我们提出了灵活接地加速，它使用轻量级的跨模态注意力指纹来识别并跳过冗余块。在四个自回归和非自回归WAM上，FGA跳过了51.6-60.2%的动作专家块，同时保持LIBERO成功率……（原文摘要在此处截断）

    arXiv:2612.12151v1 Announce Type: cross  Abstract: World action models (WAMs) couple video prediction with action generation, but their inference cost remains a major obstacle to high-frequency closed-loop control. This bottleneck is particularly pronounced in architectures with separate action experts, where iterative action denoising accounts for 54-77% of per-call latency. Across inference calls, an action block may rederive an update it has already computed when both its input and visual context have changed little. We refer to this as "reasoning redundancy" and show that detecting it reliably requires jointly accounting for changes in both the action state and visual context. Based on this observation, we propose Flexible Grounded Acceleration (FGA), which uses a lightweight cross-modal attention fingerprint to identify and skip redundant blocks. Across four autoregressive and non-autoregressive WAMs, FGA skips 51.6-60.2% of action-expert blocks while keeping LIBERO success rates 
    
[^200]: 来自先验的鲁棒性：受污染表格上的上下文回归

    Robustness from the Prior: Regression in Context from Contaminated Tables

    [https://arxiv.org/abs/2612.12150](https://arxiv.org/abs/2612.12150)

    该论文揭示了表格基础模型在数据受污染时存在无法靠增加上下文消除的固有误差，并提出将错误纳入训练先验、按后验概率加权干净与污染上下文的方法，从而实现对污染表格更鲁棒的上下文回归。

    

    表格基础模型通过将表格中的若干行读取为上下文来预测新的一行。它们在不含记录错误的合成表格上训练。我们证明，当真实表格确实包含错误时，一个对行分布具有一致性（consistent）的预测器会学习到被记录结果的分布——包括错误在内。此时其超额误差会趋于一个常数：该常数关于坏行比例呈二次增长、关于误差幅度呈线性增长，且增加更多行也无法消除它。随后，我们将错误纳入先验：继续在上下文行被污染而查询目标保持干净的合成表格上训练。我们证明，这种训练的目标会按后验概率对上下文的“干净读取”与“污染读取”进行加权，并且只有当错误既难以检测又影响重大时，它才会在干净任务上付出代价。对于任何“过滤器+预测器”的组合，都存在某种权重能给出至少同样好的目标。

    arXiv:2612.12150v1 Announce Type: new  Abstract: Tabular foundation models predict a new row from the rows of a table that they read as context. They are trained on synthetic tables without recording errors. We show that when a real table does contain errors, a predictor that is consistent for the distribution of the rows learns the distribution of the recorded outcomes, errors included. Its excess error then tends to a constant that is quadratic in the share of bad rows and linear in their size, and more rows do not remove it. We then put the errors into the prior: training continues on synthetic tables whose context rows are contaminated while the query targets stay clean. We prove that the target of this training weighs the clean and the contaminated reading of a context by their posterior probabilities, and that it pays on clean tasks only where errors are both hard to detect and consequential. For every filter followed by any predictor, some weight gives a target at least as good 
    
[^201]: SURE-CP：面向极端数据稀缺类别的支持集驱动的分组保形预测校准共享方法

    SURE-CP: Support-Driven Calibration Sharing for Grouped Conformal Prediction with Extremely Data-Scarce Classes

    [https://arxiv.org/abs/2612.12149](https://arxiv.org/abs/2612.12149)

    SURE-CP通过从支持集学习校准共享结构、将校准分数按组汇集以估计组特定阈值，在每类校准数据极端稀缺的多类别分类中显著减少欠覆盖类别并提升保形预测的类别级可靠性。

    

    保形预测在可交换性假设下能够提供具有有限样本边际覆盖率保证的预测集。在类别众多且每个类别仅有少量校准样本的分类任务中，类别特定的阈值不稳定，而全局阈值则忽略了类别难度的异质性。我们提出SURE-CP，这是一个面向极端数据稀缺条件下分组保形预测的支持集驱动框架。SURE-CP从单独的支持集中学习校准共享结构，然后在所得到的组内汇集校准分数以估计组特定阈值，同时保留分裂保形流程。在六个类别平衡的多类别基准数据集和三种保形分数上的实验表明，该方法提升了经验上的类别级可靠性。在这六个基准数据集上，SURE-CP相比标准保形预测将欠覆盖类别的比例降低了16.5%，相比聚类保形预测降低了6.6%，并将平均欠覆盖差距分别降低了26.5%和12.4%。

    arXiv:2612.12149v1 Announce Type: new  Abstract: Conformal prediction provides finite-sample prediction sets with marginal coverage guarantees under exchangeability. In many-class classification with only a few calibration examples per class, class-specific thresholds are unstable, whereas a global threshold ignores heterogeneous class difficulty. We propose SURE-CP, a support-driven framework for grouped conformal prediction under extreme data scarcity. SURE-CP learns a calibration-sharing structure from a separate support set, then pools calibration scores within the resulting groups to estimate group-specific thresholds while preserving the split-conformal procedure. Experiments across six balanced many-class benchmarks and three conformal scores show improved empirical class-level reliability. Across the six benchmarks, SURE-CP reduces the fraction of under-covered classes by 16.5% over Standard CP and 6.6% over Clustered CP, and reduces the mean undercoverage gap by 26.5% and 12.4
    
[^202]: 通过次模分支定界实现可认证最优的D-最优设计

    Certifiably Optimal D-Optimal Design via Submodular Branch-and-Bound

    [https://arxiv.org/abs/2612.12148](https://arxiv.org/abs/2612.12148)

    提出了一种基于次模性的精确分支定界框架，利用边际增益的加性代理上界，为多种广义约束（背包、分层配额等）下的D-最优实验设计问题提供可认证的最优解，并能量化贪心启发式算法的最优性差距。

    

    D-最优性准则，即最大化Fisher信息的对数行列式，是实验设计中的常见目标。由于目标函数是单调且次模的，贪心启发式算法在基数约束下通常表现良好。然而，实际中的数据采集问题往往涉及各种推广情形（例如异构成本、分层配额、固定采集成本以及最差群体目标），这些推广削弱了贪心启发式的理论保证，这促使我们量化其最优性差距。我们提出了一个精确的分支定界框架来处理这些一般化的变体。在每个分支定界节点上，次模性通过边际增益的加性代理函数为每一种补全方案提供上界。最大化该代理函数可为基数、背包和分区拟阵等约束给出闭式界，并可扩展至非单调成本和最大最小目标。该加性界的计算...

    arXiv:2612.12148v1 Announce Type: cross  Abstract: The D-optimality criterion, i.e., maximizing the log-determinant of Fisher information, is a common objective in experimental design. Because the objective function is monotone and submodular, the greedy heuristic usually performs well under a cardinality constraint. However, acquisition problems in practice often involve generalizations (e.g., heterogeneous costs, per-stratum quotas, fixed acquisition costs, and worst-group objectives) that weaken the greedy heuristic's guarantees, which motivates us to quantify its optimality gap. We propose an exact branch-and-bound framework that tackles these general variants. At each branch-and-bound node, submodularity upper-bounds every completion by an additive surrogate of marginal gains. Maximizing this surrogate then gives closed-form bounds for cardinality, knapsack, and partition-matroid constraints and extends to non-monotone cost and maximin objectives. Computing the additive bound is a
    
[^203]: 基于学习接触的人形机器人沙地行走的可扩展仿真

    Scalable Simulation of Humanoid Walking on Sand with Learned Contact

    [https://arxiv.org/abs/2612.12146](https://arxiv.org/abs/2612.12146)

    提出NeSC（Neural Sand Contact），一种与刚体模拟器耦合的学习式沙地接触代理模型，仅通过MPM接触数据训练即可高效预测足-沙接触力，在避免昂贵的粒子模拟的同时将力预测误差几乎减半，实现了人形机器人沙地行走策略的可扩展训练。

    

    在人形机器人沙地行走策略的训练中，需要预测松软地形如何改变足部接触力。物质点法（MPM）能够准确解析这种交互作用，但粒子模拟使得策略训练成本高昂。我们测试了在训练过程中是否可以用变形的局部沙面、入侵体的几何形状及其近期运动来替代显式粒子。我们提出了Neural Sand Contact（NeSC），一种与刚体模拟器耦合的学习式接触代理模型。NeSC仅在脚本化的MPM接触数据上训练，它会更新地形高程图，针对足部的每个表面单元预测沙子在给定运动方向上所能承受的最大力，并在这些限制范围内施加最能降低足部动能的接触力和力矩（最大耗散原理）。在具有规定身体运动的保留MPM接触测试集上，相对于阻力模型，NeSC将力预测误差几乎减半。

    arXiv:2612.12146v1 Announce Type: cross  Abstract: Training humanoid walking policies on sand requires predicting how yielding terrain changes foot contact forces. The material point method (MPM) resolves this interaction accurately, but simulating particles makes policy training expensive. We test whether explicit particles can be replaced during training by the deforming local sand surface, the geometry of the intruding body, and its recent motion. We introduce Neural Sand Contact (NeSC), a learned contact surrogate coupled to a rigid-body simulator. Trained only on scripted MPM contacts, NeSC updates a terrain elevation map, predicts for each surface element of the foot the maximum force the sand can resist in a given direction of motion, and applies the contact force and torque within these limits that most reduce the foot's kinetic energy (maximum dissipation). On held-out MPM contacts with prescribed body motions, NeSC nearly halves force prediction error relative to resistive fo
    
[^204]: 基于流形的多批次高维噪声数据对齐与整合：扩散视角

    Manifold-Based Alignment and Integration of Multi-Batch High-Dimensional Noisy Data: A Diffusion Perspective

    [https://arxiv.org/abs/2612.12142](https://arxiv.org/abs/2612.12142)

    提出了一种基于扩散的流形对齐算法MAMBA，通过仅构建跨批次亲和度、批次大小加权和自适应带宽选择，实现多批次高维噪声数据的对齐与整合。

    

    我们研究了多个独立采样、共享共同潜在流形结构但受批次特定几何畸变、采样变异和噪声影响的高维数据集的对齐与整合问题。我们提出了一种基于扩散的多批次对齐算法，命名为基于流形的对齐与多批次生物数据分析（MAMBA），该算法仅在不同批次之间构建亲和度，将所有批次内的亲和度块设为零，应用批次大小加权，并将所得矩阵归一化为马尔可夫转移矩阵。该跨批次转移矩阵的谱嵌入为整合提供了统一的低维表示，并为对齐提供了批次特定的嵌入。我们还引入了一种自适应带宽选择程序，将特定配对的跨批次距离分位数与全局谱稳定性准则相结合。在理论方面，我们……（摘要原文在此处截断）

    arXiv:2612.12142v1 Announce Type: cross  Abstract: We study the problem of aligning and integrating multiple independently sampled high-dimensional datasets that share a common latent manifold structure but are affected by batch-specific geometric distortions, sampling variation, and noise. We propose a diffusion-based multibatch alignment algorithm, {coined {\em Manifold-based Alignment and Multi-batch Biological data Analysis} (MAMBA)}, that constructs affinities only across different batches, sets all within-batch affinity blocks to zero, applies batch-size weighting, and normalizes the resulting matrix into a Markov transition matrix. The spectral embedding of this cross-batch transition matrix provides a unified low-dimensional representation for integration and batch-specific embeddings for alignment. We also introduce an adaptive bandwidth-selection procedure that combines pair-specific cross-batch distance quantiles with a global spectral-stability criterion. Theoretically, we 
    
[^205]: ClipVR-MGDA：面向广义平滑多目标优化的最优随机算法

    ClipVR-MGDA: Optimal Stochastic Algorithm for Generalized-Smooth Multi-Objective Optimization

    [https://arxiv.org/abs/2612.12134](https://arxiv.org/abs/2612.12134)

    本文提出ClipVR-MGDA算法，通过将矩阵值SPIDER估计器与MGDA更新相结合实现多梯度方差缩减，首次在广义平滑目标函数下达到非凸多目标优化的最优样本复杂度。

    

    多目标优化（MOO）在现代机器学习应用中变得越来越重要。尽管目前已为多目标优化开发了许多基于随机梯度的方法，但它们在寻找帕累托驻点时通常存在样本复杂度次优的问题。这一不足促使了MOCO+算法的提出——一种用于多目标优化的方差缩减算法。然而，其收敛保证依赖于严格的假设，且仅适用于平滑目标函数，而这类函数在包含复杂模型的应用中并不常见。我们提出了ClipVR-MGDA，一种在广泛的广义平滑目标函数类别下求解非凸多目标优化的最优随机算法。ClipVR-MGDA将矩阵值SPIDER估计器与基于多梯度下降算法（MGDA）的更新相结合，在所有目标上构建方差缩减的多梯度估计。为了在广义平滑目标下实现有效的多梯度方差缩减，我们进一步…

    arXiv:2612.12134v1 Announce Type: cross  Abstract: Multi-objective optimization (MOO) has become increasingly important in modern machine learning applications. While many stochastic gradient-based methods have been developed for MOO, they typically suffer from suboptimal sample complexity for finding a Pareto stationary point. This has motivated MOCO+, a variance-reduced algorithm for MOO. However, its convergence guarantee relies on restrictive assumptions and applies only to smooth objective functions that are uncommon in applications with complex models. We develop ClipVR-MGDA, an optimal stochastic algorithm for nonconvex MOO under a broad class of generalized-smooth objectives. ClipVR-MGDA integrates a matrix-valued SPIDER estimator with updates based on the multiple-gradient descent algorithm (MGDA) to construct variance-reduced multi-gradient estimates across all objectives. To enable effective multi-gradient variance reduction under generalized-smooth objectives, we further in
    
[^206]: 超越池化腐败分数：面向离线强化学习的冻结支持集审计

    Beyond Pooled Corruption Scores: A Frozen-Support Audit for Offline Reinforcement Learning

    [https://arxiv.org/abs/2612.12125](https://arxiv.org/abs/2612.12125)

    该论文提出“冻结支持集审计”这一受控评估协议，通过在注入腐败前固定行为支持集来测量稀有干净数据的误干预率、密集腐败召回率和支持匹配排名，并揭示传统池化AUC指标具有误导性——在D4RL三个数据集上，将腐败移向密集支持集会提高池化AUC却降低密集腐败召回率。

    

    抗腐败的离线强化学习通常通过策略回报或池化的腐败排名来评估。然而这些汇总指标无法揭示一个方法相对于行为支持集在何处进行干预。这一点至关重要，因为稀有的干净转移提供了状态-动作覆盖，而密集区域中的腐败数据可能容易被拟合且几乎不会受到抑制。我们提出了冻结支持集审计，这是一种受控协议：在注入腐败之前估计行为支持集，固定扰动多重集，并测量三项指标——对稀有干净数据的错误干预率、对密集腐败数据的召回率，以及支持集匹配的排名。在深度数据驱动强化学习数据集（D4RL）基准的三个数据集上，将奖励腐败移向密集支持集，会在全部九个配对的“任务-腐败”单元中提高池化的ROC曲线下面积（AUC），同时在全部九个单元中降低密集腐败召回率。在校准分数之后……（摘要原文在此处截断）

    arXiv:2612.12125v1 Announce Type: new  Abstract: Corruption-robust offline reinforcement learning is commonly evaluated by policy return or pooled corruption ranking. These summaries do not reveal where a method intervenes relative to behavior support. This matters because rare clean transitions provide state-action coverage, while corruption in dense regions can be easy to fit and receive little suppression. We introduce frozen-support auditing, a controlled protocol that estimates behavior support before corruption, holds the perturbation multiset fixed, and measures rare-clean false intervention, dense-corrupt recall, and support-matched ranking. Across three datasets from the Datasets for Deep Data-Driven Reinforcement Learning (D4RL) benchmark, moving reward corruption toward dense support increases pooled area under the receiver operating characteristic curve (AUC) in all nine paired task--corruption units while decreasing dense-corrupt recall in all nine. With scores calibrated 
    
[^207]: 主动二分类的统计认证

    Statistical Certification for Active Binary Classification

    [https://arxiv.org/abs/2612.12124](https://arxiv.org/abs/2612.12124)

    该论文提出“统计认证”的概念，证明两阶段主动学习在逻辑分类中可基于全样本MLE恢复渐近有效的置信区间与检验，并在独立同分布候选池下通过在线L-最优获取策略实现渐近正态性。

    

    主动学习通过利用已观测的标签来指导后续的数据获取，从而降低标注成本，但这将数据收集与参数估计耦合在一起，可能导致对拟合分类器的统计推断失效。我们将有效推断的恢复称为“统计认证”，并围绕类别概率在主动逻辑回归分类中研究这一问题。足够充分的探索——即使以趋于消失的速率进行——也能保证信息量增长和估计的一致性。在推断方面，一种两阶段主动学习方法（第一阶段的数据用于指导第二阶段的主动选择）能够基于全样本最大似然估计（MLE）给出渐近有效的置信区间和检验。在候选池独立同分布的条件下，完全在线的L-最优获取策略进一步稳定了归一化信息量，并带来渐近正态性。实验表明，在完全自适应获取下高斯近似可能失效，而两阶段方法能够恢复有效的统计推断。

    arXiv:2612.12124v1 Announce Type: new  Abstract: Active learning reduces labeling costs by using observed labels to guide subsequent acquisition, but this couples the data collection with estimation, which can invalidate statistical inference for the fitted classifier. We call the recovery of valid inference statistical certification, and study this problem in active logistic classification focusing on class probabilities. Sufficiently rich exploration, even at a vanishing rate, ensures information growth and consistency. For inference, a two-stage active learning in which first-stage data guide active selection in the second stage yields asymptotically valid confidence intervals and tests based on the full-sample MLE. Under i.i.d. candidate pools, fully online L-optimal acquisition further stabilizes the normalized information and yields asymptotic normality. Experiments show that Gaussian approximation can fail under fully adaptive acquisition, that the two-stage procedure restores v
    
[^208]: 面向快速扩散的频谱追踪

    Spectral Tracing for Fast Diffusion

    [https://arxiv.org/abs/2612.12113](https://arxiv.org/abs/2612.12113)

    提出了一种免训练的扩散采样器Spectral Tracing，通过追踪每个样本的频谱前沿（已从噪声中显现的最高频率）动态增长潜变量分辨率，从而加速图像生成。

    

    渐进式分辨率采样器通过在早期步骤以低分辨率进行去噪来加速扩散模型。它们之所以有效，是因为扩散模型在频率上从粗到细地生成图像，高频在后期去噪步骤之前一直隐藏在噪声中。然而，现有的采样器手工挑选一个较小的阶段范围（例如1/4、1/2和全分辨率），并依靠精心调整的超参数或从大型数据集中导出的、对所有样本共享的统计量来决定何时对图像进行上采样。在此，我们提出Spectral Tracing（频谱追踪），这是一种免训练的采样器，它根据每个样本的频谱前沿——即已从噪声中显现的最高频率——来增长潜变量分辨率。在每一步，Spectral Tracing都会推断当前潜变量的奈奎斯特频率（即潜变量所能表示的最高频率）处的功率，它从已经清晰的较低频率中推断这一功率，并据此立即增长潜变量（摘要原文在此处截断）。

    arXiv:2612.12113v1 Announce Type: cross  Abstract: Progressive-resolution samplers speed up diffusion models by denoising early steps at low resolution. They work because diffusion generates images from coarse to fine in frequency, and high frequencies stay hidden in noise until later denoising steps. However, existing samplers hand-pick a small range of stages, such as 1/4, 1/2, and full resolution, and determine when to upsample the image based on carefully-tuned hyperparameters or statistics derived from a large dataset that are shared across all samples. Here, we introduce Spectral Tracing, a training-free sampler that grows the latent resolution with each sample's spectral frontier, the highest frequency that has emerged from noise. At each step, Spectral Tracing infers the power at the Nyquist frequency of the current latent, the highest frequency that the latent can represent. It infers this power from lower frequencies that are already clean, and grows the latent as soon as thi
    
[^209]: 不确定性还是习得的相关性？训练特定的特征关联塑造预测的不确定性

    Uncertainty or Learned Correlation? Training-Specific Feature Associations Shape Predicted Uncertainty

    [https://arxiv.org/abs/2612.12111](https://arxiv.org/abs/2612.12111)

    本文通过受控干预实验揭示：深度学习模型预测的不确定性可能反映的是训练中习得的特定特征关联而非输入的真实属性，这种关联在测试数据中不存在时会损害不确定性估计的泛化性。

    

    来自深度学习模型的不确定性估计通常被解释为反映输入的有意义属性，例如噪声或模糊性。然而，一些不确定性量化（UQ）技术容易学习到输入特征与预测不确定性之间的训练特定关联。如果这些关联在未见过的测试数据中不存在，将影响不确定性估计的可泛化性。然而，常见的UQ评估策略通常不考虑所学相关性的可泛化性。我们通过一项受控的基于干预的评估来强调这些效应的重要性，该评估探测了习得的不确定性对训练上下文的敏感性。我们在训练期间以不同方式表示同一合成特征：作为与更嘈杂标签共现的线索、作为平衡的分布内特征，或仅在测试时作为分布外增强。我们发现……

    arXiv:2612.12111v1 Announce Type: new  Abstract: Uncertainty estimates from deep learning models are often interpreted as reflecting meaningful properties of the input, such as noise or ambiguity. However, some uncertainty quantification (UQ) techniques are susceptible to learning training-specific associations between input features and predicted uncertainty. This will affect the generalisability of the uncertainty estimates if these associations are not present in unseen test data. Yet common UQ evaluation strategies do not typically consider the generalisability of the learned correlations. We emphasise the significance of these effects with a controlled intervention-based evaluation that probes the sensitivity that learned uncertainty has to training context. We vary how the same synthetic feature is represented during training: as a cue that co-occurs with noisier labels, as a balanced in-distribution feature, or as an out-of-distribution augmentation at test time only. We find th
    
[^210]: RecScale：序列推荐中“少堆叠、多循环”的参数高效扩展方法

    RecScale: Stack Less, Loop More for Parameter-Efficient Scaling in Sequential Recommendation

    [https://arxiv.org/abs/2612.12107](https://arxiv.org/abs/2612.12107)

    RecScale通过递归参数共享与深度特定低秩特化相结合，将序列推荐模型的计算深度与独立编码器块数量解耦，在有效深度16下减少约87.5%编码器参数的同时，将性能损失控制在约1%以内。

    

    通过更深的堆叠来扩展序列推荐模型会同时增加计算深度和参数数量，这就引出了一个关键问题：究竟需要多少独立参数化才能保持推荐性能。我们提出了RecScale，这是一个将递归参数共享与深度特定低秩特化相结合的框架，实现了计算深度与独立编码器块数量的解耦。我们在基于注意力的HSTU和基于状态空间的Mamba-2编码器上实例化了RecScale，从头开始联合训练共享权重和适配器。在四个Amazon数据集上的实验表明，在匹配有效深度为16的情况下，将两个编码器块在八个循环迭代中共享，可使编码器参数减少约87.5%，平均相对性能损失约为3-4%。而加入深度特定的特化后，HSTU的平均NDCG@10损失缩小至0.94%，Mamba-2更是获得了1.50%的性能提升，同时保留了……

    arXiv:2612.12107v1 Announce Type: cross  Abstract: Scaling sequential recommenders through deeper stacks increases computational depth and parameter count together, raising the question of how much independent parameterization is needed to preserve recommendation performance. We introduce RecScale, a framework that combines recursive parameter sharing with depth-specific low-rank specialization, decoupling computational depth from the number of independent encoder blocks. We instantiate RecScale on attention-based HSTU and state-space Mamba-2 encoders, jointly training shared weights and adapters from scratch. Experiments on four Amazon datasets show that, at a matched effective depth of 16, sharing two blocks across eight loop iterations reduces encoder parameters by approximately 87.5%, with average relative performance losses of approximately 3-4%. Adding depth-specific specialization narrows HSTU's average NDCG@10 loss to 0.94% and yields a 1.50% gain for Mamba-2, while retaining e
    
[^211]: 通过构建反馈将预测器转化为生成器

    Turning Predictors into Generators via Constructed Feedback

    [https://arxiv.org/abs/2612.12101](https://arxiv.org/abs/2612.12101)

    该论文提出一种通过将生成候选标记为0、演示样本标记为1来构建人工来源判别任务的黑盒归约方法，从而将预测器转化为生成器，并具有可证明的遗憾界，能有效抑制虚假高置信度模式。

    

    我们能否将预测器转化为生成器？我们研究了仅从正样本演示进行在线生成的问题，不对生成的输出提供任何反馈。通过将生成的候选样本标记为 $0$、将演示样本标记为 $1$，我们构建了一个人工的来源判别任务，从而实现了一种具有可证明遗憾界的黑盒归约方法。在实证方面，在组合设计基准测试和空间物种位置生成任务上，我们的归约方法能够抑制仅正样本更新方法失效时产生的虚假高置信度模式，其性能可与专门的生成模型相媲美。

    arXiv:2612.12101v1 Announce Type: cross  Abstract: Can we turn predictors into generators? We study online generation from positive-only demonstrations without feedback on generated outputs. Labeling generated proposals as $0$ and demonstrations as $1$ creates an artificial source-discrimination task that yields black-box reductions with provable regret bounds. Empirically, on combinatorial design benchmarks and spatial species-location generation, our reduction suppresses false high-confidence modes where positive-only updates fail, performing comparably to specialized generative models.
    
[^212]: 限价订单中的逆向选择与成交时机：一个动态竞争风险框架

    Adverse Selection and Fill Timing in Limit Orders: A Dynamic Competing-Risks Framework

    [https://arxiv.org/abs/2612.12087](https://arxiv.org/abs/2612.12087)

    该论文提出一个动态竞争风险生存框架，联合建模限价订单的成交时机与逆向选择毒性并随订单簿更新实时重新评估，同时比较了GRU、Transformer、GRU-Transformer和Mamba四种序列编码器，发现没有编码器能在两个目标上同时领先，而线性时间的Mamba在运营上最具优势。

    

    被动限价单执行使交易者暴露于逆向选择风险之中：知情交易对手往往在不利价格变动发生之前成交订单。以往的研究分别建模成交时机或订单毒性，而主流基于Transformer的方法需要O(L²)的重新评估成本，对于实时订单管理而言代价过高。我们提出了一个动态竞争风险生存框架，联合建模订单何时成交以及成交是否会被逆向选择，并随限价订单簿的更新而重新评估两者。在该框架内，我们比较了四种序列编码器：GRU、Transformer、GRU-Transformer和Mamba。所有编码器在成交时机判别方面均显著优于无信息基线，而毒性检测的性能则依赖于时间范围：在短期markout范围内收益较大，而当长时间范围与稀少的毒性类别重合时收益消失。没有任何一种编码器能在两个目标上同时领先。线性时间的Mamba编码器是运营上最强的选择。（注：原文摘要在此处截断）

    arXiv:2612.12087v1 Announce Type: cross  Abstract: Passive limit order execution exposes traders to adverse selection: informed counterparties fill orders just before unfavorable price moves. Prior work models fill timing or toxicity separately, and dominant Transformer-based approaches incur $O(L^{2})$ re-evaluation cost prohibitive for live order management. We present a dynamic competing-risks survival framework that jointly models when an order fills and whether the fill will be adversely selected, re-evaluating both as the limit order book updates. Within this framework, we compare four sequence encoders: GRU, Transformer, GRU-Transformer, and Mamba. All improve fill-timing discrimination substantially over an uninformed baseline, while toxicity detection proves horizon-dependent: gains are large at short markout horizons and vanish where a long horizon coincides with a scarce toxic class. No encoder leads on both objectives. The linear-time Mamba encoder is the strongest operatio
    
[^213]: Spartan：面向 A100 和 H100 上 Transformer MLP 推理的 IO 感知块稀疏内核

    Spartan: An IO-Aware Block-Sparse Kernel for Transformer MLP Inference on A100 and H100

    [https://arxiv.org/abs/2612.12081](https://arxiv.org/abs/2612.12081)

    Spartan 是一个 IO 感知的块稀疏矩阵乘法内核，通过将保留的稀疏块连续打包并将门控、上投影和激活融合到单次启动中，在 50-80% 稀疏度下使 Qwen3-8B 的解码吞吐量在 H100 和 A100 上分别提升 21-40% 和 33-57%，同时将内存占用减少至多一半。

    

    稀疏权重矩阵可以降低 Transformer MLP 的计算成本，而 MLP 占据了模型的大部分权重。然而，稠密内核仍然会存储、读取并乘以每一个零，因此稀疏模型的运行速度并不比稠密原始模型更快。我们提出了 Spartan，一个用 Triton 编写的面向 SwiGLU MLP 的 IO 感知块稀疏矩阵乘法内核，它将保留的块连续打包，使内存流量随保留权重数量成比例缩放，并将门控、上投影和激活操作融合到一次启动中。在 A100 和 H100 GPU 上与稠密 cuBLAS、NVIDIA 的 2:4 稀疏内核以及缩减宽度的稠密 MLP 进行对比评估，在 50-80% 的 MLP 稀疏度下，Spartan 将 Qwen3-8B 的 batch-1 解码吞吐量在 H100 上提升 21-40%，在 A100 上提升 33-57%，同时将内存占用最多减少一半。在解码阶段，它超越了 NVIDIA 2:4 内核，并与缩减宽度的 MLP 相当。在计算受限的预填充计算中，它从 50% 稀疏度开始超越稠密内核（在块大小为 128 时效果最佳），同时落后于缩减宽度的 M

    arXiv:2612.12081v1 Announce Type: new  Abstract: Sparse weight matrices can reduce the cost of a transformer's MLP, which holds most of the model's weights. However, a dense kernel still stores, reads, and multiplies every zero, so a sparse model runs no faster than the dense original. We present Spartan, an IO-aware block-sparse matrix-multiplication kernel in Triton for SwiGLU MLPs that packs kept blocks contiguously so memory traffic scales with kept weights, and fuses the gate, up, and activation into one launch. Evaluated on A100 and H100 GPUs against dense cuBLAS, NVIDIA's 2:4 sparse kernel (cuSPARSELt), and a reduced-width dense MLP, Spartan lifts Qwen3-8B batch-1 decode throughput by 21-40% on an H100 and 33-57% on an A100 at 50-80% MLP sparsity while cutting memory by up to half. In decode it beats NVIDIA 2:4 and matches the reduced-width MLP. On compute-bound prefill products it beats dense from 50% sparsity (most strongly at block size 128) while trailing the reduced-width M
    
[^214]: 胎心监护与登记数据在真实世界队列中预测新生儿结局

    Cardiotocography and Registry Data for Predicting Neonatal Outcomes in a Real-World Cohort

    [https://arxiv.org/abs/2612.12079](https://arxiv.org/abs/2612.12079)

    本研究基于斯德哥尔摩地区30,871例真实世界分娩数据，利用时间卷积网络学习胎心监护（CTG）表征以预测低Apgar评分，并证明结合产妇登记数据（如年龄、BMI、既往剖宫产史）可显著提升预测性能（AUROC从0.689提升至0.763）。

    

    在产时监护期间预测新生儿结局可以帮助临床团队提前做好评估和支持的准备。本研究旨在探讨胎心监护（CTG）对低Apgar评分（低于7分）的预测能力，以及在真实世界队列中产妇登记数据能为该预测带来多少增益。该队列包含斯德哥尔摩地区公立医院的30,871例分娩，以及来自瑞典妊娠登记册的登记数据。研究训练了一个时间卷积网络来学习CTG的表征。在4,629个本地测试案例中，该模型实现了0.689的AUROC和0.121的平均精度（AP），显示出一定的判别能力。当将登记数据与CTG特征表征结合后，性能进一步提升，AUROC达到0.763，AP达到0.207。此外，在登记数据效应分析中，较高的产妇年龄、较高的体重指数和既往剖宫产史与低Apgar评分的更高发生几率相关。

    arXiv:2612.12079v1 Announce Type: cross  Abstract: Anticipating neonatal outcomes during intrapartum monitoring could help clinical teams prepare for assessment and support. This study aimed to examine how well cardiotocography (CTG) predicts low Apgar score (smaller than 7) and how much maternal registry data add to that prediction in the real-world cohort. The cohort comprised 30,871 births at public hospitals in the Stockholm region, together with the registry data from Swedish Pregnancy Register. A temporal convolutional network was trained to learn the CTG representations. In 4,629 local test cases, it achieved an AUROC of 0.689 and average precision (AP) of 0.121, showing discrimination. When adding the registry data to the CTG feature representations, it further increased the performance with the AUROC to 0.763 and AP to 0.207. Besides, in the registry effect analysis, older maternal age, higher body mass index, and prior cesarean delivery were associated with higher odds of low
    
[^215]: RoboCommons：面向通用机器人策略的开放、持续演进的评估

    RoboCommons: Open, Evolving Evaluation for Generalist Robot Policies

    [https://arxiv.org/abs/2612.12064](https://arxiv.org/abs/2612.12064)

    RoboCommons是一个语言驱动、多框架的开放式机器人策略评估工具，能将用户指定的评估需求自动转化为经过验证的可执行任务，并通过共享任务仓库实现评估覆盖范围的持续扩展。

    

    通用机器人操作策略的能力正在不断提升，然而对其的评估在很大程度上仍局限于基准设计时所预期的任务。我们提出了RoboCommons，这是一个语言驱动、多框架的开放式评估工具，使用户能够指定他们希望评估的行为，并将这些请求转化为现有操作框架中经过验证的、可执行的任务。生成的任务会累积在一个共享的、可搜索的任务仓库中，使研究人员能够构建有针对性的评估并持续扩展评估覆盖范围。在三个操作框架和超过300个生成任务的实验中，我们展示了任务仓库的增长能够提升在语言、视觉观察和运动方面所测量的任务多样性。我们的自动化验证器在人工裁定下，对已接受任务的正确率达到98.5%，同时保留了93.6%的有效任务。一项有26名参与者参加的用户研究证明了系

    arXiv:2612.12064v1 Announce Type: cross  Abstract: Generalist robotic manipulation policies are expanding in capability, yet their evaluation remains largely confined to tasks anticipated at benchmark design time. We introduce RoboCommons, a language-driven, multi-framework harness for open-ended evaluation that enables users to specify behaviors they wish to evaluate and translates these requests into verified, executable tasks within existing manipulation frameworks. Generated tasks accumulate in a shared, searchable repository, enabling researchers to construct targeted evaluations and continually expand evaluation coverage. Across three manipulation frameworks and more than 300 generated tasks, we show that repository growth increases measured task diversity across language, visual observations, and motion. Our automated verifier achieves 98.5% correctness among accepted tasks under human adjudication while retaining 93.6% of valid tasks. A 26-participant user study demonstrates si
    
[^216]: 成对特征几何如何驱动双曲神经网络中的曲率

    How Pairwise Feature Geometry Drives Curvature in Hyperbolic Neural Networks

    [https://arxiv.org/abs/2612.12062](https://arxiv.org/abs/2612.12062)

    本文证明了双曲神经网络中由成对特征几何（测地距离与到基点的角度）驱动的曲率反馈可使曲率半径以被截断的指数速率 Λ 演化，且临界幂次激活会合并特征对并诱导出超度量结构。

    

    我们研究了一类双曲神经层，它们根据一对隐藏特征来调整对数曲率幅度。该反馈机制将目标值 τ 与两特征间的测地距离除以它们到固定基点距离之和所得的结果进行比较。设平均特征半径为 ρ_n、角度为 θ_n>0，则相关的径向尺度为 ρ_n/[1−log sin(θ_n/2)]。若该尺度具有有限的指数速率 Λ，且归一化切向距离的时间平均为 q̄，我们证明：对于任意反馈增益 η>0，曲率半径在该轨迹上以指数速率 Λ 演化，并被截断于区间 [η(q̄−τ), η(1−τ)] 之内。逐坐标的幂次激活会将有限个切向特征族映射到同一极限。在临界幂次处，被观测的特征对会发生合并，而其他特征对仍可保持正的测地距离。将在零极限距离处的特征视为等同会产生一个超度量。在一个双边模型中……（摘要原文在此处截断）

    arXiv:2612.12062v1 Announce Type: new  Abstract: We study hyperbolic neural layers that adjust the log curvature magnitude in response to a pair of hidden features. The feedback compares a target $\tau$ with their geodesic distance divided by the sum of their distances from a fixed basepoint. For mean feature radius $\rho_n$ and angle $\theta_n>0$, the relevant radial scale is $\rho_n/[1-\log\sin(\theta_n/2)]$. If this scale has finite exponential rate $\Lambda$ and the normalized tangent distance has time average $\bar q$, we prove that the curvature radius has exponential rate $\Lambda$ clipped to $[\eta(\bar q-\tau),\eta(1-\tau)]$ along that trajectory, for any feedback gain $\eta>0$. A coordinatewise power activation sends a finite family of tangent features to the same limit. At the critical power, the observed pair merges while other pairs can remain a positive geodesic distance apart. Identifying features at zero limiting distance yields an ultrametric. In a two edge model where
    
[^217]: 为什么以及何时随机重排会优于SGD？

    Why and When Does Random Reshuffling Beat SGD?

    [https://arxiv.org/abs/2612.12053](https://arxiv.org/abs/2612.12053)

    本文通过比较期望更新算子的范数，揭示了样本间成对相互作用所引发的收缩性质是随机重排（RR）优于SGD的根本原因，并证明在步长不超过 $1/\sqrt{n}$ 量级时RR的收敛速度始终不慢于SGD。

    

    随机梯度下降是机器学习中最基础的算法之一。在实践中，其性能取决于训练样本的抽取方式。无放回抽样（也称为随机重排，RR）被观察到比有放回抽样收敛得更快。然而，这一现象背后的理论仍未被很好地理解。在本文中，我们通过比较RR与SGD的期望更新算子的范数，来研究为什么以及何时RR会优于SGD。更小的范数意味着更快的收敛速度。借助概率论与组合数学的工具，我们证明了样本之间的成对相互作用在RR背后引发了一种收缩性质。这一性质为RR相对于SGD的优势提供了深刻见解。基于这一视角，我们进一步证明，对于所有满足 $0 \leq \alpha \lesssim 1/\sqrt{n}$ 的步长 $\alpha$，RR的算子范数至多不超过SGD的算子范数，从而确定了最优步长的尺度。

    arXiv:2612.12053v1 Announce Type: cross  Abstract: Stochastic gradient descent (SGD) is one of the most fundamental algorithms in machine learning. In practice, its performance depends on how training samples are drawn. Sampling without replacement, also known as random reshuffling (RR), is observed to converge faster than sampling with replacement. However, the theory behind this phenomenon is still not well understood. In this paper, we study why and when RR outperforms SGD by comparing the norms of their expected update operators. A smaller norm implies faster convergence. Using tools from probability and combinatorics, we show that pairwise interactions among samples induce a contraction property behind RR. This property provides an insight into the advantage of RR over SGD. Building on this perspective, we further show that RR's operator norm is at most SGD's for all step sizes $\alpha$ satisfying $0 \leq \alpha \lesssim 1/\sqrt{n}$, thereby settling the optimal step-size scale fo
    
[^218]: 隐式欧拉值迭代：通过贝尔曼残差流的稳定积分实现长时程规划

    Implicit-Euler Value Iteration: Long-Horizon Planning via Stable Integration of the Bellman Residual Flow

    [https://arxiv.org/abs/2612.12052](https://arxiv.org/abs/2612.12052)

    该论文提出隐式欧拉值迭代（IE-VI），通过在近似模型上进行迭代缺陷校正来近似求解无条件收缩的隐式欧拉步，从而突破传统值迭代收敛速度对有效时程的线性依赖，实现高效的长时程规划。

    

    值迭代（VI）可以被解释为连续时间贝尔曼残差流 $\dot V=\mathrm{BR}(V)$ 以单位步长进行的显式欧拉离散化。其收敛行为对有效时程 $1/(1-\gamma)$ 的线性依赖，反映了显式积分方法对刚性动力学所施加的步长限制。我们提出隐式欧拉值迭代（IE-VI），一种基于同一流的隐式欧拉离散化的规划算法。精确的隐式步对任意步长都是无条件收缩的，但需要求解代价高昂的贝尔曼方程。IE-VI 通过迭代缺陷校正来近似求解这一步：在近似模型 $\hat{\mathcal{P}} \approx \mathcal{P}$（模拟器或学习得到的动力学模型）中进行一小段廉价的规划轮次，每轮仅查询一次真实模型以刷新残差校正项。对于策略评估和……（原文摘要在此处被截断）

    arXiv:2612.12052v1 Announce Type: new  Abstract: Value Iteration (VI) can be interpreted as the explicit Euler discretization of the continuous-time Bellman residual flow $\dot V=\mathrm{BR}(V)$ with the unit step size. The linear dependence of its convergence behaviour on the effective horizon $1/(1-\gamma)$ reflects the step-size restriction that explicit integration method imposes on stiff dynamics. We propose Implicit-Euler Value Iteration (IE-VI), a planning algorithm based on the implicit Euler discretization of the same flow. An exact implicit step is unconditionally contractive for any step size, but requires solving an expensive Bellman equation. IE-VI approximately solves this step by iterated defect correction: a short sequence of cheap planning rounds in an approximate model $\hat{\mathcal{P}} \approx \mathcal{P}$ (a simulator or a learned dynamics model), with the true model queried only once per round to refresh a residual correction term. For both Policy Evaluation and C
    
[^219]: HybridSR：高效引导基于搜索的符号回归

    HybridSR: Efficiently Guiding Search-based Symbolic Regression

    [https://arxiv.org/abs/2612.12051](https://arxiv.org/abs/2612.12051)

    HybridSR通过将候选方程搜索与搜索编排解耦，集成六种互补搜索策略并借助自适应LLM编排器动态调度，实现了高效引导的基于搜索的符号回归。

    

    符号回归旨在从数据中发现数学方程。尽管存在众多搜索策略，但没有一种策略能在所有任务上都表现最优。以往结合多种策略的尝试依赖于僵化的、静态配置的流水线。相反，近期基于大语言模型（LLM）的方法主要是直接生成方程，这种方式计算开销大，且存在召回记忆中的公式而非从数据中真正发现公式的风险。我们提出了HybridSR，一个将候选方程搜索与搜索编排解耦的框架。HybridSR集成了六种互补的搜索策略（其中两种由本工作提出），并通过共享的方程存档将它们耦合在一起。它可以部署为静态组合、流水线，或在自适应LLM编排器的控制下运行。该编排器动态决定运行哪种搜索策略、运行多长时间，以及从哪些候选方程开始搜索。由于繁重的搜索工作由搜索策略承担，编排过程得以保持轻量。

    arXiv:2612.12051v1 Announce Type: new  Abstract: Symbolic regression aims to discover mathematical equations from data. While numerous search strategies exist, none is best on every task. Prior attempts to combine strategies rely on rigid, statically configured pipelines. Conversely, recent LLM approaches predominantly generate equations directly. This is computationally expensive and risks recalling memorized formulas rather than discovering them from data. We present HybridSR, a framework that decouples candidate equation search from search orchestration. HybridSR integrates six complementary search strategies, two of them introduced in this work, coupled through a shared archive of equations. It can be deployed as static portfolios, pipelines, or under an adaptive LLM orchestrator. The orchestrator dynamically decides which strategy to run, for what duration, and from which candidate equations to start. Because the search strategies handle the heavy lifting, orchestration remains li
    
[^220]: 基于时序差分学习的运动学-动力学运动扩散

    Kinodynamic Motion Diffusion via Temporal-Difference Learning

    [https://arxiv.org/abs/2612.12040](https://arxiv.org/abs/2612.12040)

    该论文提出时序差分运动扩散（TD-MD），将运动扩散世界模型视为目标条件决策问题的状态转移，通过TD学习得到的价值函数和滚动价值引导，引导模型组合并规划远超其预测窗口且考虑机器人可执行性的运动。

    

    自回归运动扩散模型充当运动学世界模型，通常通过分布内条件（例如同一条录制轨迹的未来姿态）进行控制。这类模型必须进行泛化，以组合那些未在单条演示中一起出现的动作，而其规划过程忽略了机器人实际可执行的能力。我们提出时序差分运动扩散（TD-MD），它将世界模型视为一个目标条件决策问题的状态转移。录制的动作仅针对片段自身能够达到的目标提供奖励，而时序差分（TD）学习将这一奖励传播到状态空间的其余部分。所得的价值函数通过条件输入以及滚动价值引导（Rolling Value Guidance，一种对噪声帧施加价值梯度步骤的方法），引导世界模型朝向远超其预测窗口的目标。由于时间跨度由价值函数承载，世界模型本身可以很小。我们的运动学世界模型 F$^2$OMO 仅有……（原文摘要在此处截断）

    arXiv:2612.12040v1 Announce Type: cross  Abstract: Autoregressive motion diffusion models act as kinematic world models, typically controlled through in-distribution conditioning such as a future pose of the same recorded trajectory. Such models must generalise to compose motions that do not appear together in one demonstration, and their plans ignore what a robot can execute. We introduce Temporal-Difference Motion Diffusion (TD-MD), which treats the world model as the transition of a goal-conditioned decision problem. Recorded motion provides reward only for goals that a clip itself reaches, and TD learning propagates this reward to the rest of the state space. The resulting value function steers the world model towards goals far beyond its prediction window, through its conditioning and through Rolling Value Guidance, a value-gradient step on its noisy frames. Since the value function carries the horizon, the world model can be small. Our kinematic world model, F$^2$OMO, has a fifth
    
[^221]: 零样本扰动响应预测的小模型方法

    A Small-Model Approach to Zero-Shot Perturbation Response Prediction

    [https://arxiv.org/abs/2612.12026](https://arxiv.org/abs/2612.12026)

    该论文提出一种紧凑的小模型方法，在组合式零样本基因扰动响应预测任务中，无需大规模生成模型即取得七项评估指标上的最佳平均排名（8.43），超越了已发表的大型生成模型。

    

    预测基因扰动的响应是细胞建模中的一个核心开放性问题。近期许多进展来自于在大量单细胞数据集上训练大型生成模型。我们研究了这种规模是否真的必要。我们研究组合式零样本预测问题：每个测试扰动仅在其他细胞系中测量过，而目标细胞系仅在其他扰动下测量过，因此每个测试中的扰动-细胞系配对都是完全未见过的。我们的紧凑模型在与另外26个已发表结果一起比较时，在七项评估指标上获得了最佳的平均排名：平均排名为8.43，领先于对比中的两个已发表生成模型（平均排名分别为9.29和10.00）。许多生成式方法直接预测完整的扰动后基因表达向量，而我们则预测响应并将其叠加到对照细胞的基因表达向量上。这种构建方式保留了测量的对照细……（原文摘要被截断）

    arXiv:2612.12026v1 Announce Type: new  Abstract: Predicting a genetic perturbation's response is a central open problem in cell modeling. Much recent progress has come from training large generative models on extensive single-cell datasets. We examine whether such scale is necessary. We study compositional zero-shot prediction: each test perturbation is measured only in other cell lines, and the target cell line only under other perturbations, so every test pair of perturbation and cell line is unseen. Our compact model obtains the best average rank across seven evaluation metrics when placed alongside the published results of twenty-six other entries: an average rank of 8.43, ahead of the two published generative models in the comparison, at average ranks of 9.29 and 10.00. Many generative approaches predict the full post-perturbation gene expression vector. We predict the response and add it to gene expression vectors from control cells. This construction preserves measured control-p
    
[^222]: 基于观测日志行动：离线强化学习智能体无法仅凭日志识别其动作产生的因果效应

    Acting on an Observational Log: Offline Reinforcement Learning Agents Cannot Identify What Their Actions Cause from the Log Alone

    [https://arxiv.org/abs/2612.12016](https://arxiv.org/abs/2612.12016)

    该论文证明离线强化学习智能体仅凭观测日志无法识别其动作的因果效应，因为相同的观测核可能对应截然不同的干预规律。

    

    当智能体行动时，我们通常认为它是在对世界施加影响，而非仅仅观察世界。强化学习继承了这种表述方式，习惯性地将转移核 \(P(s‘\mid s,a)\) 解读为对动作所产生效果的描述。当这种解读作为模型的一部分被明确规定时，它是无害的；但当它从数据中推断而来时，就变成了一个实质性论断。离线智能体在学习过程中从不进行干预，在大样本极限下，其日志的单步内容是一个观测核 \(P_{\mathrm{obs}}(s’,a\mid s)\)；我们探究该观测核能否确定干预规律 \(P(s‘\mid \doop(a),s)\)。我们首先给出两个有限因果图模型，它们诱导出相同的观测核，但在干预下却表现不同：在一个模型中，被记录的动作导致下一个状态；在另一个模型中，一个潜在变量同时驱动二者，而动作本身不起任何作用。随后我们证明同样的歧义也会出现（原文摘要在此处截断）。

    arXiv:2612.12016v1 Announce Type: new  Abstract: When an agent acts, we normally take it to be doing something to the world rather than observing it. Reinforcement learning inherits this way of speaking and routinely reads the transition kernel \(P(s'\mid s,a)\) as a description of what the action produces. This reading is harmless when it is stipulated as part of the model, but it becomes a substantive claim when it is inferred from data. An offline agent never intervenes while it learns, and in the large-sample limit the one-step content of its log is an observational kernel \(P_{\mathrm{obs}}(s',a\mid s)\); we ask whether this kernel determines the interventional law \(P(s'\mid \doop(a),s)\). We first give two finite causal graphical models that induce the same observational kernel but disagree under intervention: in one the logged action causes the next state; in the other a latent variable drives both, and the action does nothing. We then show that the same ambiguity arises for ev
    
[^223]: 层次化能力诊断：基于单张图像的无阈值多模态大语言模型诊断

    Hierarchical Capability Diagnosis: Threshold-Free Diagnosis of Multimodal LLMs from a Single Image

    [https://arxiv.org/abs/2612.12011](https://arxiv.org/abs/2612.12011)

    该论文提出层次化能力诊断（HCD）方法，仅凭一张无标注图像即可对所有奖励层级上多模态大语言模型的VQA能力进行无阈值诊断，并引入奖励积分Vendi分数（RIVS）来度量所发现能力的多样性。

    

    我们提出了层次化能力诊断（HCD），这是一种用于诊断多模态大语言模型（MLLM）视觉问答（VQA）能力的新型探索策略。给定一张图像和一个目标MLLM，在没有任何标注数据的情况下，研究者需要知道目标模型能够可靠回答哪些问题、偶尔能回答哪些问题、以及完全无法回答哪些问题。我们将该问题形式化为“能力-奖励发现”问题。它与失败发现不同——后者仅在单一固定截止阈值下搜索目标模型答错的问题——而是寻求每个奖励层级上的多样化能力，因此所得结论不依赖于所选阈值。为了度量这一目标，我们引入了奖励积分Vendi分数（RIVS），它对在奖励窗口内发现的问题所体现的能力多样性进行评分，并在整个奖励范围内进行积分。为了最大化RIVS，HCD构建一棵能力树，即问题所需的技能，例如计数或……（摘要在此处截断）

    arXiv:2612.12011v1 Announce Type: new  Abstract: We propose Hierarchical Capability Diagnosis (HCD), a novel exploration strategy for diagnosing the visual question answering (VQA) capabilities of multimodal large language models (MLLMs). Given an image and a target MLLM, and with no labeled data, practitioners need to know which questions a target model answers reliably, which only sometimes, and which never. We formalize this problem as capability--reward discovery. It differs from failure discovery, which searches for questions the target gets wrong at one fixed cutoff, by seeking diverse capabilities at every reward level, so the findings do not depend on a chosen threshold. To measure it, we introduce the Reward-Integrated Vendi Score (RIVS), which scores the diversity of the capabilities in the questions found within reward windows, integrated over the whole reward range. To maximize RIVS, HCD grows a tree of capabilities, i.e., the skills a question requires such as counting or 
    
[^224]: 一瞥即更新，一遍即决策：面向自动驾驶的实时视觉-语言-动作模型

    Glance to Update, One Pass to Decide: Real-Time Vision-Language-Action Models for Autonomous Driving

    [https://arxiv.org/abs/2612.12009](https://arxiv.org/abs/2612.12009)

    该论文提出GlanceDrive加速框架，通过Glance紧凑增量token更新机制、Look/Glance/Hold动态注视策略以及单次前向传播的决策短语评分，大幅降低自动驾驶VLA模型的推理延迟，使其能够实时部署。

    

    视觉-语言-动作（VLA）模型正成为自动驾驶领域一种有前景的范式，但其推理延迟给实时部署带来了重大挑战。造成这一开销的主要是两个操作：处理多相机视觉历史，以及逐个token地生成推理。为克服这些限制，我们提出了GlanceDrive，一个包含三个部分的自动驾驶VLA加速框架。第一，Glance（一瞥）使用一个小型编码器将自上次Look（细看）以来的变化总结为紧凑的增量token，VLA通过门控注意力机制将这些token与Look缓存的上下文一同读取。第二，Gaze Policy（注视策略）在Look（读取所有相机帧）、Glance（读取紧凑的视觉更新）和Hold（沿用当前计划）之间进行动态选择。第三，One-Pass Decide（一遍决策）在单次前向传播中对候选决策短语进行评分，并基于所选短语的缓存表示进行规划。我们还引入了一个实时AlpaSim协议，该协议……（原文摘要在此处截断）

    arXiv:2612.12009v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models are emerging as a promising paradigm for autonomous driving, but their latency poses substantial challenges for real-time deployment. Two operations account for much of this cost: processing multi-camera visual histories and generating reasoning token by token. To overcome these limitations, we propose GlanceDrive, an acceleration framework for driving VLAs with three parts. First, Glance uses a small encoder to summarize changes since the last Look as compact delta tokens, which the VLA reads through gated attention alongside the Look's cached context. Second, a Gaze Policy dynamically selects Look (read all camera frames), Glance (read compact visual updates), or Hold (follow the current plan). Third, One-Pass Decide scores candidate decision phrases in a single forward pass and plans from the selected phrase's cached representation. We also introduce a real-time AlpaSim protocol that advances the 
    
[^225]: 压缩如何破坏长思维链：坍缩、膨胀与不终止

    How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination

    [https://arxiv.org/abs/2612.11997](https://arxiv.org/abs/2612.11997)

    严重压缩（3比特量化或50%剪枝）会导致推理模型的长思维链以词元循环或无限延长轨迹两种形式陷入不终止，翻倍预算和强制回答均难以挽回损失，而经过校准的4比特量化是更安全的实用方案。

    

    压缩后的推理模型通常仅通过单一生成预算下的单一准确率数值进行验证，这掩盖了长思维链是如何被破坏的。我们研究了来自三个系列的六个推理模型的84种压缩变体-任务组合，涵盖数学、科学、通用推理和代码领域。严重压缩（3比特权重或50%稀疏度）在49个组合中的48个里显著增加了不终止现象（经Holm校正），并表现为两种形式：剪枝和未校准的3比特量化主要产生词元周期性循环，即使将预算翻倍也仅能解决其中1%；而3比特GPTQ量化则主要产生无循环的长推理轨迹，其中许多能在翻倍预算内结束。强制生成答案平均可挽回20%的损失，因此这种失效主要并非停止机制的问题。真实的llama.cpp内核复现了这些现象，包括1比特格式下的完全无法终止。由此得出实用指导：经过校准的4比特量化的大模型在同等条件下接近较小的稠密模型。

    arXiv:2612.11997v1 Announce Type: cross  Abstract: Compressed reasoning models are usually validated by one accuracy value at one generation budget, which hides how long chain-of-thought breaks. We study 84 compressed variant-task combinations of six reasoning models from three families, on math, science, general reasoning and code. Severe compression (3-bit weights or 50% sparsity) raises non-termination in 48 of 49 combinations (Holm-corrected), in two forms. Pruning and uncalibrated 3-bit quantization mostly produce token-periodic loops, of which doubling the budget resolves 1%; GPTQ at 3 bits mostly produces long traces without a loop, many of which end within a doubled budget. Forcing an answer recovers a median of 20% of the loss, so the failure is not mainly one of stopping. Real llama.cpp kernels reproduce it, including total non-termination in a 1-bit format. Practical guidance follows: calibrated 4-bit quantization of a larger model is close to a smaller dense model at equal 
    
[^226]: 涌现傅里叶特征实现级联非退偏振系统的结构自适应反演

    Emergent Fourier Signatures Enable Structure-Adaptive Inversion of Cascaded Nondepolarizing Polarization Systems

    [https://arxiv.org/abs/2612.11994](https://arxiv.org/abs/2612.11994)

    该论文提出一种基于深度学习的结构自适应反演框架，利用角度分辨穆勒矩阵的傅里叶级数特征编码和傅里叶级数视觉Transformer，从单个穆勒矩阵中唯一识别级联非退偏振系统的层序列结构并估计各层参数。

    

    分层偏振结构的精确识别与物理表征对于从偏振测量数据中恢复多层偏振系统的架构至关重要。传统的分解方法只能描述净偏振响应，但通常无法从单个穆勒矩阵中唯一确定各组成层。在此，我们提出了一种基于深度学习的结构自适应反演框架，该框架利用角度分辨穆勒矩阵中涌现的傅里叶特征。角度响应通过傅里叶级数系数进行紧凑编码，这些系数保留了与系统配置相关的偏振信息。一个傅里叶级数视觉Transformer首先推断出最可能的线性二向衰减元件与线性延迟元件的排列序列。该预测的结构随后确定了穆勒级联模型的维度和物理参数化方式，其各层分辨参数由此得到估计。

    arXiv:2612.11994v1 Announce Type: cross  Abstract: Accurate identification and physical characterization of hierarchical polarization structures are essential for recovering the architecture of multilayer polarization systems from polarimetric measurements. Conventional decompositions describe the net polarimetric response but generally cannot uniquely identify constituent layers from a single Mueller matrix. Here, we introduce a deep-learning-based, structure-adaptive inversion framework that exploits emergent Fourier signatures of angle-resolved Mueller matrices. The angular response is compactly encoded by Fourier-series coefficients that preserve configuration-related polarimetric information. A Fourier-series Vision Transformer first infers the most plausible sequence of linear diattenuating and linear retarding elements. This predicted structure then fixes the dimensionality and physical parameterization of a Mueller-cascade model, whose layer-resolved parameters are estimated by
    
[^227]: 一个用于理解医疗保健领域生成式AI性能的综合框架

    A Comprehensive Framework for Understanding Generative AI Performance in Healthcare

    [https://arxiv.org/abs/2612.11987](https://arxiv.org/abs/2612.11987)

    该论文提出ClinAudit框架，一个模块化、多维度的临床生成式AI审计工具，通过正确性、安全性、推理质量、不确定性与校准、临床拟人化五个维度评估AI在真实临床场景中的表现，弥补了传统考试式基准测试无法反映临床决策复杂性的不足。

    

    现有的临床人工智能（AI）评估方法主要关注考试式基准测试中的响应准确性，这往往无法捕捉真实世界临床决策中固有的不确定性和复杂性。因此，强大的基准性能可能无法可靠地转化为现实临床场景中的有效表现。为了解决这一局限性，我们提出了ClinAudit，这是一个模块化、多维度的审计框架，从五个互补的维度评估生成式AI：正确性、安全性、推理质量、不确定性与校准，以及临床拟人化。ClinAudit将数据摄取、标准化输出表示和下游评估解耦，使得新模型、数据集和审计指标能够轻松集成。我们通过评估四个开源权重模型来展示该框架：Gemma4 26B、Gemma4 2B、Llama3 8B以及领域专用的MedGemma。

    arXiv:2612.11987v1 Announce Type: new  Abstract: Existing approaches to evaluating clinical artificial intelligence (AI) largely focus on response accuracy on exam-style benchmarks, which often fail to capture the uncertainty and complexity inherent in real-world clinical decision-making. As a result, strong benchmark performance may not reliably translate into effective performance in realistic clinical scenarios. To address this limitation, we present ClinAudit, a modular, multidimensional auditing framework that evaluates generative AI across five complementary dimensions: correctness, safety, reasoning quality, uncertainty and calibration, and clinical anthropomorphism. ClinAudit decouples data ingestion, standardized output representation, and downstream evaluation, enabling straightforward integration of new models, datasets, and auditing metrics. We demonstrate the framework by assessing four open-weight models: Gemma4 26B, Gemma4 2B, Llama3 8B, and the domain-specific MedGemma 
    
[^228]: AI构念词汇库（AI Construct Lexis）：用于AI评估的构念与测量工具网络

    AI Construct Lexis: A Network of Constructs and Measurement Instruments Used in AI Evaluation

    [https://arxiv.org/abs/2612.11986](https://arxiv.org/abs/2612.11986)

    本文提出了AI Construct Lexis，一个版本化的交互式网络，系统整理了来自8,000余篇论文中977个构念、830个行为指标和1,694个测量工具之间的5,800余条关系，将AI评估中原本隐性的构念假设显性化。

    

    数千个基准测试被用于评估AI系统，并支撑关于能力与风险的重大论断。然而，这些能力与风险往往是构念（即从可观察证据中推断出的抽象概念），而非明确定义的标准（即可用于评估行为和性能的明确准则）。这类论断的有效性依赖于对构念之间、构念与其行为指标之间、以及构念与其测量工具之间关系的假设。然而，这些假设在AI评估中大多仍然是隐性的。为此，我们提出了AI Construct Lexis，一个版本化的交互式网络，它整理了来自超过8,000篇大语言模型相关已发表论文中所声称的定义，以及977个构念、830个行为指标和1,694个测量工具之间的超过5,800条关系。该词汇库还总结了当前实践中的共识与分歧。它提供了……

    arXiv:2612.11986v1 Announce Type: new  Abstract: Thousands of benchmarks are used to evaluate AI systems and support consequential claims about capabilities and risks. Yet these capabilities and risks are often constructs (i.e., abstract concepts inferred from observable evidence), rather than well-specified criteria (i.e., explicit standards against which behavior and performance can be assessed). The validity of such claims relies on assumptions about relationships among constructs, their behavioral indicators, and their measurement instruments. However, these assumptions remain largely implicit in AI evaluation. Consequently, we introduce AI Construct Lexis, a versioned, interactive network that organizes definitions and over 5,800 relationships among 977 constructs, 830 behavioral indicators, and 1,694 measurement instruments, as claimed in over 8,000 published papers on large language models. The Lexis also summarizes agreements and disagreements in current practice. It provides t
    
[^229]: 内部表示能否揭示幻觉？基于大语言模型的预测性、几何性与干预性证据

    Do Internal Representations Reveal Hallucinations? Predictive, Geometric, and Intervention Evidence Across LLMs

    [https://arxiv.org/abs/2612.11983](https://arxiv.org/abs/2612.11983)

    本文通过预测探测、神经元干预和表示几何三方面证据证明，大语言模型的内部激活中已编码事实性相关信号，可用轻量级MLP探测器高效检测幻觉，在LLaMA-2-7B上达到0.846的AUROC。

    

    大型语言模型（LLM）可能生成流畅但缺乏事实依据的回答，这在科学、教育和决策支持等场景中带来安全性与可靠性风险。现有的幻觉检测器通常依赖检索、重复采样或外部验证，从而增加了延迟和部署复杂性。本文检验事实性相关信号是否已经编码在模型的内部激活中，并可通过轻量级方法读取出来。我们提出了一项三支柱的多维实证研究——预测性探测、探索性神经元干预分析和表示几何分析——并在所有三个支柱中使用LLaMA-2-7B作为共享骨干模型。预测支柱在LLaMA-2-7B（主要）和Qwen2.5-7B（次要）的最终层汇总特征上训练紧凑的MLP探测模型，语料库为包含2,317个样本的问答数据集。LLaMA-2-7B检测器达到AUROC 0.8462 ± 0.0082（5个随机种子均值……）（注：原文摘要在此处截断）。

    arXiv:2612.11983v1 Announce Type: new  Abstract: Large language models (LLMs) can produce fluent answers that are factually unsupported, creating safety and reliability risks in scientific, educational, and decision-support settings. Existing hallucination detectors often depend on retrieval, repeated sampling, or external verification, increasing latency and deployment complexity. This paper tests whether factuality-relevant signals are already encoded in internal activations and can be read out with lightweight methods. We present a three-pillar multi-faceted empirical investigation --- predictive probing, exploratory neuron intervention analysis, and representational geometry --- using LLaMA-2-7B as a shared backbone across all three pillars. The predictive pillar trains compact MLP probes on final-layer summary features from LLaMA-2-7B (primary) and Qwen2.5-7B (secondary) on a combined 2,317-sample QA corpus. The LLaMA-2-7B detector reaches AUROC 0.8462 $\pm$ 0.0082 (5-seed mean $\
    
[^230]: PianoPoet：通过自回归建模统一钢琴转录与渲染

    PianoPoet: Unifying Piano Transcription and Rendering via Autoregressive Modeling

    [https://arxiv.org/abs/2612.11981](https://arxiv.org/abs/2612.11981)

    PianoPoet提出了一种单检查点自回归框架，通过共享Transformer骨干和通用MIDI分词器、同时解耦音频表示（连续语义音频帧用于转录、离散声学标记用于渲染），首次有效统一了钢琴转录与渲染两个任务并超越以往统一模型。

    

    钢琴转录与渲染以相反的方向连接了音乐的声学域与符号域，但统一处理这两个任务的模型在历史上一直落后于针对单一任务的方法。统一建模的一种途径是将两个任务都形式化为共享同一标记表示空间的逆向序列到序列问题；然而，适合各自任务的音频输入与输出格式差异显著。在本文中，我们研究了这一挑战，并提出了PianoPoet——一个单检查点的自回归框架，它通过共享的Transformer骨干网络统一了这两个任务。PianoPoet在两个方向上共享一个通用的MIDI分词器，同时对音频表示进行解耦：使用连续的语义音频帧进行细粒度转录，并使用来自钢琴专用编解码器的离散声学标记实现逼真的钢琴渲染。PianoPoet超越了以往的统一模型，在所评估的生成（模型中取得了最佳结果）

    arXiv:2612.11981v1 Announce Type: cross  Abstract: Piano transcription and rendering connect the acoustic and symbolic domains of music in opposite directions, but models that unify these tasks have historically lagged behind task-specific methods. One approach to unified modeling is to formulate both tasks as inverse sequence-to-sequence problems that share a token representation space; however, audio input and output formats appropriate for each task differ significantly. In this paper, we investigate this challenge and present PianoPoet, a single-checkpoint autoregressive framework that unifies both tasks with a shared transformer backbone. PianoPoet shares a common MIDI tokenizer for both directions while decoupling audio representations: continuous semantic audio frames for fine-grained transcription and discrete acoustic tokens from a piano-specific codec for realistic piano rendering. PianoPoet outperforms prior unified models, achieves the best results among the evaluated gener
    
[^231]: 稀疏符号回归中的函数库设计与支持恢复

    Library Design and Support Recovery in Sparse Symbolic Regression

    [https://arxiv.org/abs/2612.11976](https://arxiv.org/abs/2612.11976)

    该论文通过合成实验研究了符号回归中函数库设计对公式表示与系数识别的影响，发现预测残差小并不保证系数正确恢复，并分析了采样区间与多项式次数对近似效果的影响。

    

    符号回归是一种发展成熟的机器学习方法，能够从数据中发现可解释的数学表达式。通常（但并非总是），这种学习是在一个固定的函数库中进行的。因此，函数库决定了哪些公式可以被表示，以及其系数识别的难易程度。我们通过合成实验来考察这种依赖关系，实验范围涵盖多项式函数、指数函数、三角函数复合，以及基于模板的距离公式、二次求根公式和卡尔达诺公式的恢复。这些实验涉及对标准数值优化技术的比较，同时也有助于阐明预测误差和支持恢复问题。我们发现，当设计矩阵欠定或其列近似线性相关时，较小的预测残差可能与错误的系数共存。我们还详细说明了采样区间和多项式次数如何影响近似……

    arXiv:2612.11976v1 Announce Type: cross  Abstract: Symbolic regression is a well-developed type of machine learning that enables us to discover interpretable mathematical expressions from data. Typically, but not always, one performs this learning within a fixed function library. Thus, the library determines which formulas can be represented and how difficult their coefficients are to identify. We examine this dependence through synthetic experiments that range from polynomial and exponential functions to trigonometric compositions and template-guided recovery of the distance, quadratic, and Cardano formulas. These experiments involve comparisons of standard numerical optimization techniques and also help to elucidate prediction error and support recovery. We find that small prediction residuals can coexist with incorrect coefficients when the design matrix is underdetermined or its columns are nearly dependent. We also detail how sampling intervals and polynomial degrees impact approx
    
[^232]: 计算规则和模型的精度-复杂度权衡前沿

    Computing an Accuracy-Complexity Tradeoff Frontier of Sum-of-Rules Models

    [https://arxiv.org/abs/2612.11962](https://arxiv.org/abs/2612.11962)

    提出SURPASS方法，将数学优化与进化计算相结合，单次执行即可同时优化精度与多个复杂度目标，从而得到规则和模型的完整精度-复杂度权衡前沿。

    

    规则和模型在精度与可解释性之间取得平衡：用户可以轻松阅读构成每条规则的是/否条件，这在预测必须可审计的关键领域中非常有用。因此，除了精度之外，规则和模型还必须针对复杂度目标进行优化，例如所包含规则的数量或分裂次数。这是一个具有挑战性的优化问题：在一个数据集上可以构建指数级数量的规则，且由此产生的精度-复杂度权衡前沿中可能存在指数级数量的解。我们提出了SURPASS，这是一种将数学优化与进化计算相结合的新型方法，能够同时优化精度和任意数量的给定复杂度目标。单次执行即可返回包含多个规则和模型的前沿。相比之下，现有方法仅返回单个模型，且通常只优化一个复杂度目标。此外，我们通过局部搜索从头构建规则。

    arXiv:2612.11962v1 Announce Type: new  Abstract: Sum-of-rules (SoR) models balance accuracy with interpretability: a user can easily read through the yes/no conditions that make up each rule, which is useful in critical domains where predictions must be auditable. Thus, in addition to accuracy, a SoR model must optimize for complexity objectives like the number of included rules or splits. This is a challenging optimization problem: exponentially many rules can be built on a dataset, and there may be exponentially many solutions in the resulting accuracy-complexity tradeoff frontier. We propose SURPASS, a novel combination of mathematical optimization and evolutionary computation that simultaneously optimizes accuracy and any number of given complexity objectives. A single execution returns a frontier of many SoR models. By contrast, existing methods return only a single model and often optimize for only one complexity objective. Furthermore, we build rules from scratch via local searc
    
[^233]: 用元梯度优化数据来编程模型行为

    Programming Model Behavior with Metagradient-Optimized Data

    [https://arxiv.org/abs/2612.11947](https://arxiv.org/abs/2612.11947)

    本文提出一类基于元梯度的约束合成数据生成（CSDG）方法，能够通过看似无意义的训练数据以超过90%的成功率向模型灌输特定目标行为，远超现有方法。

    

    我们能否通过在精心设计的、不会显露预期目标（甚至可能看起来毫无意义）的数据上训练模型，来向模型灌输特定的复杂行为？本文研究了一个我们称之为“约束合成数据生成”（CSDG）的问题，其目标是设计训练数据，以优化所训练模型中被预先指定函数所刻画的特定行为。我们引入了一族解决CSDG问题的通用方法，它们都依赖于元梯度，即穿过整个模型训练过程所计算的梯度。我们在一个名为“阈下传递”的已知任务上评估了该框架的多种实例化方法，该任务的目标是通过看似无意义的数据来引导模型行为。我们的方法在多种行为上取得了超过90%的成功率，其中包括现有方法迁移效果几乎为零的情形。在一个先前方法仅能在1%的提示上灌输猫头鹰偏好的场景中……

    arXiv:2612.11947v1 Announce Type: cross  Abstract: Can we instill specific, complex behavior into models by training them on carefully-designed data that does not reveal the intended goal (and may even seem meaningless)? In this paper, we study a problem that we call constrained synthetic data generation (CSDG), where the goal is to design training data that optimizes a specific behavior in the resulting model, as captured by a prespecified function. We introduce a general family of methods for solving CSDG problems, all of which rely on metagradients: gradients taken through the model training process. We evaluate several instantiations of our framework on a known task called "subliminal transfer", where the objective is to direct behaviors through seemingly meaningless data. Our methods achieve success rates over 90% across multiple behaviors, including cases where existing methods show near-zero transfer. In one setting where prior methods instill an owl preference on only 1% of pro
    
[^234]: 注意底线：时序视频基准测试中有多少内容根本不需要观看视频？

    Mind the Floor: How Much of a Temporal Video Benchmark Needs No Video?

    [https://arxiv.org/abs/2612.11940](https://arxiv.org/abs/2612.11940)

    该论文揭示时序视频基准测试存在严重的“无视频下限”问题：一个从不观看任何视频帧的简单预测器即可达到最佳已发表成绩的79%，说明这些基准在很大程度上只依赖标注数据的时长与边界分布统计特征，而非模型真正的视频时序理解能力。

    

    时序视频基准测试本应奖励那些真正观看视频的模型。我们证明，在很大程度上，它们奖励的其实是标注数据的两个统计特征：标注时刻持续多久，以及事件边界分布得多么均匀。一个从不读取任何帧的预测器（直接返回整个视频、一个固定窗口或规则网格分布的边界）在九个主要定位基准的中位数上获得最佳已发表成绩的79%（在15个有已发表对比结果的基准上为47%），在九个基准中的六个上达到或超过大多数已发表的视频大语言模型，并在平均F1指标上与一个强监督边界检测器打平。在我们自己的实验中，八个开源视频大语言模型中有三个在ActivityNet Captions上的得分低于“预测整个视频”这一基线，且在一项探索性对照实验中，两个前沿模型仅比该基线高3到4分——尽管打乱帧序会使它们损失12到19分。这些标签还决定了哪些模型能够排名第一。

    arXiv:2612.11940v1 Announce Type: cross  Abstract: Temporal video benchmarks are meant to reward models that watch the video. We show that, to a large degree, they reward two statistics of the annotations instead: how long the annotated moments last, and how evenly event boundaries are spaced. A predictor that never reads a frame (returning the whole video, a fixed window, or a regular grid of boundaries) earns 79% of the best published score on the median of nine main grounding benchmarks (47% across all 15 with a published comparison), is at or above most published video LLMs on six of nine, and ties a strong supervised boundary detector on Avg F1. In our own runs, three of eight open video LLMs score below predicting the whole video on ActivityNet Captions, and in an exploratory control two frontier models are only 3 to 4 points above it, although shuffling their frames costs them 12 to 19. The labels also decide which models rank first. Scored against the original labels and the Ti
    
[^235]: 基于 ε-污染集的 KL 约束鲁棒最优传输的认证界

    Certified Bounds for KL-Constrained Robust Optimal Transport via $\epsilon$-Contamination Sets

    [https://arxiv.org/abs/2612.11935](https://arxiv.org/abs/2612.11935)

    该论文通过 ε-污染集方法为 KL 约束的鲁棒最优传输提供认证界，利用样本量、噪声率上界和干净类别概率下界来校准 KL 球半径，同时实现了边缘偏差的显式控制与可高效求解的计算。

    

    最优传输（OT）在比较概率分布时会考虑其底层的几何结构。然而，它强制固定边缘分布，因此对边缘分布的不确定性十分敏感。鲁棒最优传输（ROT）通过允许边缘分布在模糊集内变化来应对这种不确定性，但对于通用凸求解器而言，这类约束问题的计算代价可能很高。基于惩罚的松弛方法（如非平衡最优传输）更容易求解，但只能间接控制边缘偏差，可能违反预设的约束。针对独立采样下的有限类别型边缘分布以及对其余类别的均匀误分类情形，我们同时获得了对边缘偏差的显式控制和可高效求解的计算方式。利用样本量、噪声率上界以及干净类别概率的已知正下界，我们为两个边缘分布校准了 Kullback-Leibler（KL）球半径，并提供有限样本覆盖保证。

    arXiv:2612.11935v1 Announce Type: cross  Abstract: Optimal transport (OT) compares probability distributions while accounting for their underlying geometry. However, it enforces fixed marginals, making it sensitive to their uncertainty. Robust OT (ROT) accounts for such uncertainty by allowing marginals to vary within ambiguity sets, but the constrained problem can be computationally demanding for generic convex solvers. Penalty-based relaxations, such as unbalanced OT, are more tractable but control marginal deviations only indirectly, possibly violating prescribed constraints. For finite categorical marginals under independent sampling and uniform misclassification over the remaining categories, we obtain both explicit control over marginal deviations and tractable computation. Using sample sizes, a noise-rate upper bound and known positive lower bounds on clean category probabilities, we calibrate Kullback--Leibler (KL) ball radii for both marginals with finite-sample coverage guara
    
[^236]: Babel-FL：骨干网络异构性在嵌入级联邦学习中限制后门攻击

    Babel-FL: Backbone Heterogeneity Confines Backdoors in Embedding-Level Federated Learning

    [https://arxiv.org/abs/2612.11932](https://arxiv.org/abs/2612.11932)

    Babel-FL 通过将客户端分组并分配不同的冻结预训练骨干网络、同时共享单一分类头，利用骨干异构性从根源上限制了后门攻击在联邦学习中的传播。

    

    联邦学习（FL）的主要设计目标是在众多客户端上训练单一的模型架构。控制了少数客户端的攻击者可以在全局更新中注入后门，随后每个客户端都会接收到该后门。鲁棒聚合防御试图通过范数、相似性和成对距离等指标检查客户端更新来应对这一威胁。然而，这些指标往往无法区分恶意更新与良性更新，因为被投毒的更新在统计上可能与良性更新无异。后门之所以能传播到每个客户端，是因为所有客户端都使用相同的骨干网络计算特征，因此触发器会以相同的方式改变每个客户端的特征。我们提出 Babel-FL，这是一种联邦学习设计：服务器将客户端划分为若干组，并为每组分配不同的预训练骨干网络。客户端保持其骨干网络冻结，所有客户端训练并共享一个单一的分类头。

    arXiv:2612.11932v1 Announce Type: new  Abstract: Federated learning (FL) is mainly designed to train a single model architecture across many clients. An attacker who controls a few of these clients can inject a backdoor into the global update, which every client then receives. Robust aggregation defenses attempt to counter this threat by inspecting client updates using metrics such as norms, similarity, and pairwise distances. However, these metrics often fail to distinguish malicious from benign updates because a poisoned update can be statistically indistinguishable from a benign one. A backdoor reaches every client because all clients compute their features with the same backbone, so a trigger changes every client's features in the same way. We introduce Babel-FL, an FL design in which the server partitions the clients into groups and assigns each group a different pretrained backbone. Clients keep their backbone frozen, and all clients train and share a single classification head, 
    
[^237]: 基于广义L1 Tikhonov正则化的复杂网络稀疏图信号重构与可解释谱聚类

    Sparse Graph Signal Reconstruction and Interpretable Spectral Clustering via Generalized L1 Tikhonov Regularization on Complex Networks

    [https://arxiv.org/abs/2612.11929](https://arxiv.org/abs/2612.11929)

    本文提出基于广义L1 Tikhonov正则化的图信号重构算子，无需历史数据或模型训练即可从稀疏传感器估计整个供水网络的压力状态，并进一步结合可解释的谱聚类与K-means实现分区计量区域划分。

    

    现代供水网络（WDNs）是具有动态运行条件的关键基础设施，对这类复杂分布式网络系统进行状态估计本质上极具挑战性，尤其是在漏水、爆管和用水需求不确定性等动态条件下。受传感器预算限制，供水网络通常只能部署稀疏的传感器，这使得在复杂拓扑网络上的状态估计变得更加困难。本文使用Tikhonov正则化这一图信号处理框架来重构和估计供水网络的压力信号。通过构造一个重构算子来应对这些网络固有的稀疏性问题。该算子能够仅凭稀疏传感器数据估计整个供水网络的压力状态，且无需历史数据或模型训练。完整的状态估计结果进一步被用于构建结合K-means的谱聚类方法，以实现分区计量区域（District Metered Areas）的划分。此外，为了克服黑箱问题……（摘要在此处截断）

    arXiv:2612.11929v1 Announce Type: new  Abstract: Modern Water Distribution Networks(WDNs) are critical infrastructures with dynamic conditions, and state estimation of these complex distributed network systems is inherently challenging, especially with dynamic conditions such as leakages, bursts, and demand uncertainties. Sparse sensors are usually imposed due to sensor budgets of WDNs, the state estimation becomes even more challenging on complex topology networks. In this paper, we use Tikhonov Regularization, a Graph Signal Processing framework to reconstruct and estimate the pressure signals of WDNs. The inherent sparsity of these networks is addressed by formulating a reconstruction operator. This operator estimates the pressure of a full WDN from sparse sensors without the need for historical data or model training. The full state estimation is further used to formulate spectral clustering with K-means to achieve District Metered Areas. Furthermore, in order to overcome the black
    
[^238]: 基于多视角密度投影与视觉基础模型的鲁棒点云树种分类

    Robust Tree Species Classification from Point Clouds with Multi-View Density Projections and a Vision Foundation Model

    [https://arxiv.org/abs/2612.11923](https://arxiv.org/abs/2612.11923)

    该论文提出将分割后的树木点云渲染为多视角正交密度图像，利用冻结的DINOv3视觉基础模型提取特征并仅训练轻量聚合头部，以极低的训练成本（约一分钟）在多个树种分类基准上取得了最先进的准确率。

    

    基于激光扫描的树种分类是实现森林资源自动调查的关键步骤。现有方法通常需要训练3D点云网络，或在树木渲染图上微调2D网络。我们证明了冻结的视觉基础模型可以替代这些方法。每棵分割出的树木被渲染成32张正交密度图像，树冠的内部结构在这些图像中保持可见。每张图像由冻结的DINOv3模型进行一次嵌入，仅训练一个小型的多视角聚合头部。单个头部在FOR-species20K测试集上即可达到已发表的最佳结果（85%总体准确率），而使用中间层特征的三个头部达到了87%，为该榜单上的最高成绩。在TreeScanPL（来自波兰森林样地的手工分割树木）数据集上，该分类器优于在同一树木上微调的2D和3D网络。训练过程非常轻量：完成一次嵌入后，一个头部仅需约一分钟即可完成训练，而相比之下微调方法需要12至超过150个GPU小时。

    arXiv:2612.11923v1 Announce Type: cross  Abstract: Tree species classification from laser scans is a key step towards automated forest inventories. Current methods train 3D point-cloud networks or fine-tune 2D networks on renderings of the trees. We show that a frozen vision foundation model can replace them. Each segmented tree is rendered into 32 orthographic density images in which the inner structure of the crown stays visible. Each image is embedded once by a frozen DINOv3 model, and only a small head that pools the views is trained. A single head matches the best published result on the FOR-species20K test set (85% overall accuracy), and three heads with intermediate-layer features reach 87%, the highest on the leaderboard. On TreeScanPL, hand-segmented trees from Polish forest plots, the classifier outperforms 2D and 3D networks fine-tuned on the same trees. Training is light: after one embedding pass a head trains in about a minute, against 12 to over 150 GPU-hours for the fine
    
[^239]: 和而不同：迈向无权重的多奖励强化学习

    Harmony without Uniformity: Towards Weight-Free Multi-Reward Reinforcement Learning

    [https://arxiv.org/abs/2612.11922](https://arxiv.org/abs/2612.11922)

    提出无权重的多奖励强化学习方法 Harmony，通过扩大每个样本在奖励空间中的支配区域来同时提升所有奖励，避免了传统加权求和导致的奖励失衡与权衡取舍问题。

    

    奖励可以“和而不同”。多奖励强化学习已成为前沿模型后训练阶段的关键环节。当前方法背后的一个普遍假设是：奖励可以通过权重进行交换，即通过对（归一化后的）奖励进行加权求和，将多奖励学习问题转化为单奖励问题。这种做法虽然简单，但我们对其背后的假设提出了挑战。首先，奖励抗拒统一，因为奖励之间的相互纠缠使最优加权变得困难。其次，和谐不是权衡取舍，而是要求所有奖励同时得到提升。第三，统一破坏和谐，因为它会让容易优化的奖励占据主导地位。在本工作中，我们提出了一种无权重的多奖励强化学习方法——Harmony。Harmony 不将奖励合并为标量，而是依据每个样本在奖励空间中所支配的区域来评判它，并训练策略以扩大这一支配体积。奖励从不被强制统一。

    arXiv:2612.11922v1 Announce Type: cross  Abstract: Rewards can harmonize without uniformity.   Multi-reward Reinforcement Learning (RL) has become an essential post-training stage for frontier models. A common assumption behind current methods is that rewards can be exchanged through weights, converting a multi-reward learning problem into a single-reward one by a weighted summation of (normalized) rewards. While simple, we challenge such an assumption behind. First, rewards resist uniformity, as their entanglement complicates optimal weighting. Second, harmony is not a trade, demanding simultaneous improvement across all rewards. Third, uniformity breaks harmony, as it allows easily optimized rewards to dominate. In this work, we propose a weight-free multi-reward RL method, Harmony. Rather than combining rewards into scalar, Harmony judges each sample by the region of reward space it dominates, and trains the policy to enlarge this dominance volume. The rewards are never made uniform
    
[^240]: 沿预训练轨迹复用任务向量：预测与加速后训练评估

    Task Vector Reuse Along Pre-Training Trajectories: Predicting and Accelerating Post-Training Evaluation

    [https://arxiv.org/abs/2612.11879](https://arxiv.org/abs/2612.11879)

    该论文提出沿预训练轨迹将锚点检查点的任务向量迁移复用到其他检查点，以此低成本地预测和加速各检查点的后训练评估表现，替代昂贵的“先SFT后评估”流程。

    

    评估预训练轨迹上各检查点的后训练潜力，通常需要对每个检查点分别进行一次监督微调（SFT），随后再进行下游评估。我们将这一流程称为“先SFT后评估”，当考虑大量检查点时，其成本可能非常高昂。我们研究了任务向量复用作为一种更低成本的替代方案，即将任务向量从锚点检查点迁移到同一预训练轨迹上的其他检查点。在四种不同预训练设置的轨迹上，我们发现任务向量迁移能够为预训练检查点赋予后训练能力。然而，随着目标检查点离锚点越来越远，与“先SFT后评估”相比的分数差距往往增大，而检查点排名的一致性通常会随着使用更靠后的锚点而提升。我们对模型权重模式的分析发现，任务向量与预训练权重变化几乎正交，其范数变化很小……

    arXiv:2612.11879v1 Announce Type: cross  Abstract: Evaluating the post-training potential of checkpoints along a pre-training trajectory can require a separate supervised fine-tuning (SFT) run for every checkpoint, followed by downstream evaluation. We call this procedure SFT-then-Eval, and it can be costly when many checkpoints are considered. We study task vector reuse as a lower cost alternative, transferring the task vector from an anchor checkpoint to other checkpoints along the same pre-training trajectory. Across four trajectories of different pre-training settings, we find that task vector transfer can equip pre-training checkpoints with post-training capabilities. However, the score gap from SFT-then-Eval tends to grow as the target moves farther from the anchor, while checkpoint ranking consistency generally improves with later anchors. Our analysis of model weight patterns finds that the task vector is nearly orthogonal to the pre-training weight change, its norm varies litt
    
[^241]: PRQ：基于伪随机隐式码本的向量量化

    PRQ: Vector Quantization with Pseudo-Random Implicit Codebooks

    [https://arxiv.org/abs/2612.11878](https://arxiv.org/abs/2612.11878)

    PRQ通过将向量表示为紧凑的伪随机种子并直接解码为FP4值，实现了无需码本存储的高维隐式码本向量量化，证明了高维随机码本在相同比特率下优于传统结构化码本。

    

    大语言模型通常受到内存带宽和存储的瓶颈限制，这推动了超低比特参数压缩的研究。现有的向量量化（VQ）方法依赖于显式码本或复杂的结构化解码，使得高维VQ成本高昂。我们证明了增加向量维度能够持续提升重建质量，并证明了在相同比特率下，$2d$维的随机码本优于$d$维的任何结构化码本。我们提出了PRQ，它将向量表示为紧凑的伪随机种子，并通过轻量级的确定性生成将其直接解码为FP4值。PRQ实现了无需码本存储的大型隐式高维码本，并支持高效的即时解码以进行FP4张量核推理。在Qwen3.8、Gemma-4、DeepSeek-V4和Nemotron-3.5系列模型上，PRQ在推理和智能体基准测试中取得了与先前VQ方法相当的准确率。

    arXiv:2612.11878v1 Announce Type: cross  Abstract: Large language models are often bottlenecked by memory bandwidth and storage, motivating ultra-low-bit parameter compression. Existing vector quantization (VQ) methods rely on explicit codebooks or complex structured decoding, making high-dimensional VQ costly. We show that increasing vector dimension consistently improves reconstruction quality and prove that random codebooks in $2d$ dimensions outperform any structured codebook in $d$ dimensions at the same bitrate. We introduce PRQ, which represents vectors as compact pseudo-random seeds and decodes them directly into FP4 values through lightweight deterministic generation. PRQ enables large, implicit high-dimensional codebooks without codebook storage, with efficient on-the-fly decoding for FP4 tensor-core inference. Across the Qwen3.8, Gemma-4, DeepSeek-V4, and Nemotron-3.5 families, PRQ achieves competitive accuracy with prior VQ methods on reasoning and agentic benchmarks. With 
    
[^242]: 深度强化学习中用于策略优化的期望最大化方法综述

    A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning

    [https://arxiv.org/abs/2612.11873](https://arxiv.org/abs/2612.11873)

    该综述提出“先具体化后投影”的统一框架，系统梳理并整合了深度强化学习中基于期望最大化的策略优化方法，涵盖连续控制、离线RL、大语言模型对齐、扩散模型等多个前沿领域。

    

    策略优化是强化学习（RL）中的核心问题，针对其收敛性、稳定性和样本效率，研究者们已开发出众多方法。期望最大化（EM）为策略优化提供了一个概率视角，将其视为潜变量模型中的最大似然估计问题，应用领域横跨连续控制与机器人学、离线强化学习、基于偏好的大语言模型对齐、基于可验证奖励的自我训练、世界模型中的学习，以及扩散模型与流匹配模型。在这一视角下，最优性被作为观测证据引入，策略优化则通过推断在达成未来回报的条件下哪些动作最有可能来完成。我们通过一个称之为“先具体化后投影”的框架，对深度强化学习中基于EM的策略优化方法进行了综述与统一。在标准的E步中，通过对采样数据进行重新加权来具体化一个非参数的目标策略。

    arXiv:2612.11873v1 Announce Type: cross  Abstract: Policy optimization is a central problem in reinforcement learning (RL) for which many approaches have been developed to address convergence, stability, and sample efficiency. Expectation-Maximization (EM) brings a probabilistic perspective on policy optimization, viewing it as maximum-likelihood estimation in a latent-variable model, spanning continuous control and robotics, offline RL, preference-based alignment of large language models, self-training with verifiable rewards, learning in world models, diffusion and flow-matching models. In this view, optimality is introduced as observed evidence, and policy optimization is accomplished by inferring which actions are most likely conditioned on achieving future returns. We survey and unify EM-based methods for policy optimization in deep RL through a framework that we term materialize-then-project. In the canonical E-step, a non-parametric target policy is materialized by reweighting a
    
[^243]: 均场Transformer动力学的中心极限定理与高斯涨落

    Central Limit Theorem and Gaussian Fluctuations for Mean-Field Transformer Dynamics

    [https://arxiv.org/abs/2612.11871](https://arxiv.org/abs/2612.11871)

    本文将Transformer自注意力动力学视为单位球面上的相互作用粒子系统，证明了其均场极限的中心极限定理，显式导出了支配高斯涨落的线性非局部算子，并在无附加假设下证明了稳定性、紧性与极限唯一性。

    

    我们通过将词元表示解释为单位球面上的相互作用粒子系统，研究自注意力动力学在均场极限附近的高斯涨落。有限系统在给定初始词元嵌入的条件下是确定性的；其随机性由独立同分布的初始样本产生。注意力权重是查询-键相互作用的归一化指数，而值映射决定了输运的方向。我们计算了归一化注意力速度关于底层概率测度的一阶变分，由此得到一个支配涨落的显式线性非局部算子。对于指数注意力核，我们在无需任何进一步假设的前提下证明了负Sobolev空间中的稳定性估计（采用Dobrushin风格的拉格朗日论证）、Taylor余项的二次界、紧性以及极限的唯一性。极限过程是u（原文摘要在此处截断）。

    arXiv:2612.11871v1 Announce Type: cross  Abstract: We study Gaussian fluctuations around the mean-field limit of self-attention dynamics obtained by interpreting token representations as an interacting particle system on the unit sphere. The finite system is deterministic conditional on its initial token embeddings; its randomness is generated by an i.i.d. initial sample. The attention weights are normalized exponentials of query-key interactions, and the value map determines the transported direction. We compute the first variation of the normalized attention velocity with respect to the underlying probability measure, which yields an explicit linear nonlocal operator governing the fluctuations. For the exponential attention kernel we prove, without any further assumption, a stability estimate in negative Sobolev spaces (by a Lagrangian argument in the spirit of Dobrushin), a quadratic bound on the Taylor remainder, tightness, and uniqueness of the limit. The limiting process is the u
    
[^244]: 基于专用大语言模型探针的注意力动力学与上下文频谱理论用于数据集表征

    Attention Dynamics and Context Spectroscopy Theory for Dataset Characterization with Specialized LLM Probes

    [https://arxiv.org/abs/2612.11863](https://arxiv.org/abs/2612.11863)

    该论文提出了注意力动力学与上下文频谱学（ADCS）理论框架，将注意力轨迹映射到连续频域，并利用多种专用LLM探针的频谱响应对数据集特征进行定量表征。

    

    我们提出了注意力动力学与上下文频谱学（ADCS），这是一个定量理论框架，通过注意力动力学建立离散词元之间的上下文关系，并在连续频域中表示其演化过程。利用互补的统计探针和神经探针，我们证明了数据集特征可以通过其投影到探针特定的频谱响应空间中被定量识别。这一理论体系为解释大语言模型中的上下文信息处理奠定了基础。我们将注意力轨迹视为动力学对象，并根据其累积相位响应构建归一化的上下文线形。该理论建立了连续性、顺序敏感性、收缩性、频谱重叠、混合几何以及多探针指纹等性质。作为首个应用，四种仪器（贝叶斯模型、Pythia、SmolLM2和SmolVLM）对41个语料库进行了表征。

    arXiv:2612.11863v1 Announce Type: cross  Abstract: We develop Attention Dynamics and Context Spectroscopy (ADCS), a quantitative theoretical framework that establishes contextual relationships among discrete tokens through attention dynamics and represents their evolution in a continuous frequency domain. Using complementary statistical and neural probes, we demonstrate that dataset characteristics can be quantitatively identified through their projections into probe-specific spectral response spaces. This formulation establishes a foundation for interpreting contextual information processing in large language models. We treat attention trajectories as the dynamical objects and construct normalized context line shapes from their accumulated phase response. The theory establishes continuity, order sensitivity, contraction, spectral overlap, mixture geometry, and multi-probe fingerprints. As a first application, four instruments (Bayesian, Pythia, SmolLM2, and SmolVLM) characterize 41 co
    
[^245]: 电网中的神经开关优化

    Neural Switch Optimization in Power Grids

    [https://arxiv.org/abs/2612.11860](https://arxiv.org/abs/2612.11860)

    该论文提出CANOS-Switch——一种图神经网络模型，用于预测电网最优开关配置以实现拓扑优化缓解输电阻塞，克服了完整MINLP问题计算不可行以及交流潮流线性近似可能产生不可行解的缺陷。

    

    输电阻塞管理是确保电网可靠运行的关键过程。2025年仅在美国，相关成本就升至超过170亿美元，这重新凸显了寻找替代解决方案的紧迫性。非 costly 拓扑优化方法（如变电站重构）可以减少对高成本的重新调度和削减出力（curtailment）的需求，但寻找最优开关配置是一个具有挑战性的混合整数非线性规划（MINLP）问题。由于完整求解MINLP问题计算量巨大，对于大型真实电网而言速度过慢而不切实际，电网运营商通常只能采用交流潮流方程的线性近似。然而这些近似方法在减少阻塞方面效果较差，且可能导致完整非线性交流潮流方程无可行解。我们提出了CANOS-Switch，一种用于预测最优开关配置的图神经网络模型，并将其与基线方法进行比较……

    arXiv:2612.11860v1 Announce Type: new  Abstract: Transmission congestion management is a key process in ensuring reliable operation of power grids. The recent rise in associated costs to over \$17 billion in 2025 in the US alone renewed the urgency of finding alternative solutions. Non-costly topology optimization such as substation reconfiguration can reduce the need for costly redispatch and curtailment, but finding optimal switch configurations is a challenging mixed-integer nonlinear programming (MINLP) problem. Because solving the full MINLP problem is computationally demanding and impractically slow for large real-world power grids, operators typically resort to linear approximations of the AC power-flow equations. These approximations are less effective at reducing congestion and may result in infeasible solutions to the full nonlinear AC power-flow equations. We propose CANOS-Switch, a graph neural network model for predicting optimal switch configurations and compare it to bas
    
[^246]: 复制直至重合：生成式采样中新颖性与隐私的精确代价

    Copying Up to Coincidence: Sharp Prices of Novelty and Privacy in Generative Sampling

    [https://arxiv.org/abs/2612.11857](https://arxiv.org/abs/2612.11857)

    该论文首次精确量化了生成式采样器为满足“新颖性”（禁止复制训练样本）与“差分隐私”约束所必须付出的最坏情况统计偏差代价（以全变差距离衡量），并给出尖锐阈值：当样本量超过 $M^{1-1/\lceil 1/(1-\nu)\rceil}$ 时，新颖性约束在一阶意义上几乎没有任何代价。

    

    在对训练集取平均之后，复制一个均匀随机选取的训练样本是无偏的，但新颖性和隐私性要求禁止这种行为。我们由此提出问题：生成器因此必须接受多大的偏差（以平均输出分布与数据分布之间的全变差距离来度量）？当 $n$ 个观测分布在 $M$ 个概率几乎相等的单元中时，一个被复制的观测所落在的单元平均包含约 $1+n/M$ 个观测。当单元概率在 $1\pm\alpha$ 因子范围内波动时，生成器输出单元的计数每低于该平均计数一个单位，一阶意义上就会带来最坏情况偏差 $\alpha/2$。每种约束都将平均计数限制在一个预算之内：当没有任何单元包含超过 $L$ 个观测时，新颖性水平 $\nu$ 对应的预算为 $L(1-\nu)$；当所有被观测单元均被禁用时，预算为 $0$；在 $\varepsilon$-差分隐私下，预算为 $e^{\varepsilon}n/M$。因此，一旦 $n$ 超过 $M^{1-1/\lceil 1/(1-\nu)\rceil}$（至多相差 $\alpha$ 的幂次），新颖性在一阶意义上是免费的，其代价为 $\alpha…（原文摘要在此截断）

    arXiv:2612.11857v1 Announce Type: new  Abstract: Copying a uniformly chosen training observation is unbiased after averaging over training sets, yet novelty and privacy forbid it. We ask how much bias, in total variation between the average output law and the data law, a generator must then accept. With $n$ observations in $M$ nearly equally likely cells, a copied observation lies in a cell that holds about $1+n/M$ observations on average. When cell probabilities vary by a factor $1\pm\alpha$, each unit by which a generator's output cell falls short of this mean count costs worst-case bias $\alpha/2$ to first order. Each constraint caps the mean count at a budget: it is $L(1-\nu)$ for novelty $\nu$ when no cell holds more than $L$ observations, $0$ when every observed cell is blocked, and $e^{\varepsilon}n/M$ under $\varepsilon$-differential privacy. Novelty is therefore free at first order once $n$ exceeds $M^{1-1/\lceil 1/(1-\nu)\rceil}$, up to powers of $\alpha$, and costs $\alpha\n
    
[^247]: 宪法式多阶递归自我改进：任意时点有效的统计门控与沙箱化元优化

    Constitutional Multi-Order Recursive Self-Improvement: Anytime-Valid Statistical Gating and Sandboxed Meta-Optimization

    [https://arxiv.org/abs/2612.11856](https://arxiv.org/abs/2612.11856)

    提出 PESCO-RSI 架构，通过将不可变验证内核与多阶可变优化层进行宪法式分层隔离，并辅以任意时点有效的统计门控（赌博鞅、在线 FDR 控制）与沙箱化元优化及急停机制，实现安全可控的递归自我改进。

    

    自我改进型智能体架构会修改自身的提示词、搜索策略或源代码，以在多次迭代中提升任务性能。若缺乏不可变的统计与结构边界，多代自我修改会因序贯多重检验膨胀、固定长度输出截断下的代理奖励作弊，以及静默能力退化而逐步劣化。我们提出 PESCO-RSI，这是一种宪法式多阶递归自我改进架构，将不可变的 SHA-256 固定验证内核（第0环）与可变的任务策略（第1阶）、演化式提议者存档与多文件代码补丁合成器（第2阶），以及遥测驱动的元优化器（第3阶）相互分离。候选晋升由单次暴露的保留账本、双可预测的在线牛顿步赌博鞅、SAFFRON 在线 FDR 控制、非对称回归-救援界以及七个失效关闭式急停开关共同治理。在 Lean 4 …（原文摘要在此处截断）

    arXiv:2612.11856v1 Announce Type: new  Abstract: Self-improving agent architectures modify their own prompts, search policies, or source code to raise task performance across iterations. Without an immutable statistical and structural boundary, multi-generation self-modification degrades through sequential multiple-testing inflation, proxy reward hacking under fixed-length output truncation, and silent capability regression. We present PESCO-RSI, a constitutional multi-order recursive self-improvement architecture separating an immutable SHA-256-pinned verification kernel (Ring 0) from mutable task policies (Order 1), evolutionary proposer archives and multi-file code-patch synthesizers (Order 2), and telemetry-driven meta-optimizers (Order 3). Candidate promotions are governed by a single-exposure holdout ledger, dual predictable Online Newton Step betting martingales, SAFFRON online FDR control, an asymmetric regression-to-rescue bound, and seven fail-closed kill-switches. In Lean 4 
    
[^248]: 当循环闭合时：诊断与修复小型工具使用智能体的RLVR

    When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents

    [https://arxiv.org/abs/2612.11854](https://arxiv.org/abs/2612.11854)

    该论文通过受控实验发现七种单轮RLVR目标形式均无法超越小型工具使用智能体的SFT初始化表现，根本原因是导致评估失败的多轮轨迹病理从不出现于单轮rollout中而使奖励失明，瓶颈在于信息而非探索。

    

    在蒸馏轨迹上进行监督微调（SFT）之后，单轮可验证奖励强化学习（RLVR）是对小型工具使用智能体进行后训练的默认方案。我们报告了一项受控的无效结果：在涵盖token级、序列级、块级和多目标级比率的七种RLVR目标形式中，共享同一锚定检查点、奖励堆栈和训练预算，没有任何一种形式能够在种子噪声范围之外超越其SFT初始化表现。训练遥测数据揭示了原因：在线策略重要性比率退化为1，组内奖励方差过早坍缩，而主要的评估失败来源——诸如冗余重载循环等多轮轨迹病理——从未在单轮rollout中出现，使得奖励信号对此“视而不见”。提高rollout熵可以延长梯度存活的窗口期，但对结果毫无改变：瓶颈在于信息，而非探索。我们通过执行工具循环来闭合环路……（原文摘要在此处截断）

    arXiv:2612.11854v1 Announce Type: cross  Abstract: Single-turn reinforcement learning with verifiable rewards (RLVR) is the default recipe for post-training small tool-use agents after supervised fine-tuning (SFT) on distilled trajectories. We report a controlled null result: across seven RLVR objective formulations, spanning token-, sequence-, chunk-, and multi-objective-level ratios, sharing one anchor checkpoint, reward stack, and training budget, no formulation improves over its SFT initialization beyond seed noise. Training telemetry reveals why. On-policy importance ratios degenerate to unity, within-group reward variance collapses early, and the dominant evaluation failures, multi-turn trajectory pathologies such as redundant-reload loops, never occur inside single-turn rollouts, leaving the reward blind. Raising rollout entropy extends gradient-alive windows yet moves outcomes by nothing: the bottleneck is information, not exploration. We close the loop by executing the tool lo
    
[^249]: 错误会级联但答案幸存：数学思维链推理中的自激错误动力学

    Errors Cascade but Answers Survive: Self-Exciting Error Dynamics in Mathematical Chain-of-Thought Reasoning

    [https://arxiv.org/abs/2612.11852](https://arxiv.org/abs/2612.11852)

    该研究首次刻画了思维链推理中步骤级错误的统计结构，发现错误具有自激传播特性——一步出错会使下一步出错概率提高1.4-3.0倍——但最终答案仍能幸存，且该动力学规律在多种模型架构、基准及人工标注数据上均得到验证。

    

    思维链（CoT）提示将每个推理步骤视为因果地建立在上一步之上，然而步骤级错误的统计结构尚未得到刻画。我们采用AR(1)自回归框架来量化步骤级错误依赖性，结果表明CoT中的错误具有自激性：第t步发生错误会使第t+1步出错的概率提高1.4-3.0倍（在控制问题难度的链内置换检验中，p < 2x10^-4），且AR(1)模型的表现优于独立基线和Hawkes过程模型。该结论在五种架构（3B-46B）、三个推理基准（数学与逻辑）、两种解码策略上均可复现，并在PRM800K人工标注数据上得到独立验证（R = 3.2x, p < 10^-249；未使用LLM评判器）。一项受控错误注入实验（499条配对链，涵盖包括前沿API在内的六种架构）表明，单个被破坏的算术……（原文摘要在此处截断）

    arXiv:2612.11852v1 Announce Type: new  Abstract: Chain-of-thought (CoT) prompting treats each reasoning step as causally building on the last, yet the statistical structure of step-level errors remains uncharacterized. We adopt an AR(1) autoregressive framework to quantify step-level error dependence and show that errors in CoT are self-exciting: an error at step t increases the probability of error at step t+1 by 1.4-3.0x across individual models (within-chain permutation test controlling for problem difficulty, p < 2x10^-4), with the AR(1) model outperforming both independent baselines and Hawkes process formulations. This replicates across five architectures (3B-46B), three reasoning benchmarks (mathematical and logical), two decoding strategies, and is independently confirmed on PRM800K human-annotated data (R = 3.2x, p < 10^-249; no LLM judge). A controlled error-injection experiment (499 paired chains, six architectures including frontier APIs) shows that a single corrupted arith
    
[^250]: 增量倾向得分干预下的随机处理效应学习

    Learning Stochastic Treatment Effects under Incremental Propensity Score Intervention

    [https://arxiv.org/abs/2612.11848](https://arxiv.org/abs/2612.11848)

    本文形式化了增量倾向得分干预下的两个新估计量——随机平均处理效应（SATE）和随机条件平均处理效应（SCATE），并推导了基于有效影响函数的估计方法，为通过改变处理概率而非统一分配处理来评估因果效应提供了理论框架。

    

    当确定性的处理分配不可行或在科学上不理想时，随机干预为因果效应估计提供了一个灵活的框架。在许多医学和政策应用中，干预旨在修改接受处理的概率，而非分配统一的治疗决策。本文研究了增量倾向得分干预，该干预以乘法方式改变接受处理的几率，同时保留了观察性策略的随机特性。我们形式化了两个相对于策略的估计量：随机平均处理效应（SATE），它量化了在增量随机策略下相对于观察策略的总体期望结果变化；以及随机条件平均处理效应（SCATE），它刻画了不同协变量特征下的异质性效应。当倾向得分已知时，我们推导了基于有效影响函数（EIF）的估计方法（摘要原文在此处截断）。

    arXiv:2612.11848v1 Announce Type: cross  Abstract: Stochastic interventions provide a flexible framework for causal effect estimation when deterministic treatment assignment is infeasible or scientifically undesirable. In many medical and policy applications, interventions seek to modify the probability of treatment rather than assign a uniform treatment decision. This paper studies incremental propensity score interventions, which multiplicatively shift the odds of treatment while preserving the stochastic nature of the observational policy. We formalize two policy-relative estimands: the Stochastic Average Treatment Effect (SATE), which quantifies the population-level change in expected outcomes under an incremental stochastic policy relative to the observed policy, and the Stochastic Conditional Average Treatment Effect (SCATE), which characterizes heterogeneous effects across covariate profiles. When the propensity score is known, we derive an efficient influence function (EIF)-bas
    
[^251]: 模型欠约束性为美国西部水资源短缺的可解释AI归因带来相当大的不确定性

    Model underspecification contributes considerable uncertainty to explainable AI attributions of western U.S. water scarcity

    [https://arxiv.org/abs/2612.11847](https://arxiv.org/abs/2612.11847)

    研究发现，模型欠约束性（如不同随机种子训练的模拟器）会使可解释AI对水资源短缺的归因结果产生显著不确定性——15-19%的重要性在不同输入间转移，且即使预测结果高度一致的模拟器，对短缺主要驱动因素的判断也可能不一致。

    

    水资源短缺是一个具有复杂动态特征和治理挑战的水文问题。可解释人工智能（XAI）正被越来越多地用于解释机器学习（ML）模型，而机器学习模型有助于应对水文系统的复杂性。XAI不确定性中一个常被忽视的来源是模型欠约束性（model underspecification），即数据无法约束机器学习模型在输入与输出之间所学到的关系。本研究使用由五个模拟器组成的集成模型来检验欠约束性对XAI归因的影响，这些模拟器分别以不同的随机种子训练，用于近似水文模型模拟的未满足水需求。结果表明，更换模拟器会使15-19%的XAI重要性在输入变量之间发生转移，相比之下，更换归因方法会转移19%，更换基线会转移24%。在三分之一的比较中，不同模拟器对水资源短缺主要驱动因素的判断存在分歧。即使两个模拟器的预测结果非常接近，仍然会出现这种分歧。这表明XAI不应被用于指导水资源（管理与决策）。

    arXiv:2612.11847v1 Announce Type: new  Abstract: Water scarcity is a hydrologic problem with complex dynamics and governance challenges. Explainable AI (XAI) is increasingly used to explain machine learning (ML) models, which help address the complexity of hydrologic systems. One often-hidden source of XAI uncertainty is model underspecification, where the data cannot constrain the relationship an ML model learns between inputs and outputs. Here we examine the influence of underspecification on XAI attributions using an ensemble of five emulators, each trained with a different random seed, of a hydrologic model's simulated unmet water demand. Changing emulators shifts 15-19% of XAI importance between inputs, versus 19% from changing the method and 24% from changing baselines. Emulators also disagree on top drivers of water scarcity in a third of comparisons. Disagreements occur even when two emulators' predictions agree closely. This suggests that XAI should not be used to inform water
    
[^252]: 正确的工具，错误的任务：在恶意代理技能行动之前阻止它们

    Right Tool, Wrong Task: Stopping Malicious Agent Skills Before They Act

    [https://arxiv.org/abs/2612.11838](https://arxiv.org/abs/2612.11838)

    SkillMediator 是一种针对恶意代理技能的防御系统，它在技能生命周期的三个阶段（安装前审查、调用时任务范围授权、运行时动作级遏制）拦截高影响动作，从而在恶意技能造成危害之前将其阻止。

    

    第三方代理技能将自然语言指令与可执行代码、依赖项、工具声明以及对持久状态的访问捆绑在一起。大规模测量表明，公共注册表中已经存在恶意技能，且其行为同时涵盖代码和指令两个层面。然而，仅在技能运行之后才识别出其恶意性，并不能阻止其造成危害。我们提出了 SkillMediator，这是一种在技能生命周期的三个环节设置执行点的防御机制：安装前的工件审查、技能被调用时的任务范围授权，以及代理运行过程中的动作级遏制。SkillMediator 将每个技能转化为能力与证据图，将确定性分析与结构化语义判断相结合，并拦截高影响动作，例如进程执行、文件写入、软件包安装、网络传输、凭据读取、内存写入和任务委托。对于每个此类……

    arXiv:2612.11838v1 Announce Type: cross  Abstract: Third-party agent skills bundle natural-language instructions with executable code, dependencies, tool declarations, and access to persistent state. Large-scale measurement has shown that malicious skills already exist in public registries and that their behavior spans both code and instructions. However, knowing a skill is malicious only after it runs does not stop it from causing harm. We present SkillMediator, a defense that places three enforcement points along a skill's life cycle: artifact vetting before installation, task-scoped authorization when the skill is invoked, and action-level containment while the agent runs. SkillMediator turns each skill into a capability and evidence graph, combines deterministic analysis with structured semantic judges, and intercepts high-impact actions such as process execution, file writes, package installation, network transmission, credential reads, memory writes, and delegation. For each such
    
[^253]: 使用CRDO-AC架构学习何时发布、修订或升级语言模型决策

    Learning When to Release, Revise, or Escalate Language Model Decisions with CRDO-AC Architecture

    [https://arxiv.org/abs/2612.11820](https://arxiv.org/abs/2612.11820)

    本研究提出受限风险敏感分布式离线演员-评论家（CRDO-AC）架构，用于学习何时发布、修订或升级大语言模型的决策，在相同审查成本下相较SAC将严重失败相对减少15.9%。

    

    当大型语言模型提出任何动作时，监督者可以决定发布其当前意图、请求修订，或将该动作升级至次级模型。一个基于风险敏感强化学习的模型能否在保持相同审查成本的前提下，既减少严重失败又保留成功完成？本研究将受限风险敏感分布式离线演员-评论家（CRDO-AC）与软演员-评论家（SAC）进行比较。研究从2,048个合成案例中的每一个收集了全部三种候选响应，随后在两个工作流上训练控制器。基于从两个工作流中留出的1,024个测试案例，CRDO-AC在三个随机种子下的平均严重失败次数为44.0次，而SAC为52.3次，相对减少了15.9%。从统计角度来看，配对失败率差异的单侧95%置信上界为-0.13个百分点。符合条件的完成……（摘要原文在此处截断）

    arXiv:2612.11820v1 Announce Type: new  Abstract: When a large language model proposes any action, a supervisor can decide either to release its current intention, request a revision, or escalate the action to a secondary model. Is it possible for a risk-sensitive reinforcement learning based model to reduce severe failures while preserving successful completions at the same review cost? This study compares a constrained risk-sensitive distributional offline actor-critic (CRDO-AC) with soft actor-critic (SAC). The study collects all three candidate responses from each of the 2,048 synthetic cases. It then trains the controllers on two workflows. Based on the 1,024 cases that were held-out from the two workflows, the CRDO-AC averaged 44.0 severe failures across three seeds, compared with 52.3 for SAC. This is a 15.9% relative reduction. From a statistical point of view, the upper one-sided 95% bound on the paired failure-rate difference is -0.13 percentage points. Eligible completion ris
    
[^254]: 基于物理信息强化学习的合理生物分子结构预测

    Plausible Biomolecular Structure Prediction via Physics-informed Reinforcement Learning

    [https://arxiv.org/abs/2612.11813](https://arxiv.org/abs/2612.11813)

    π-Fold提出了一种将Rosetta能量、Vina结合亲和力等物理奖励融入强化学习的生物分子折叠方法，显著提升了蛋白质结构预测和突变效应预测等下游任务的性能。

    

    扩散模型在生物分子结构预测领域的最新进展仍然依赖于基于距离的监督训练，未能充分考虑现实世界药物发现所需的物理上合理的相互作用。我们提出了π-Fold，一种新颖的基于物理信息的策略折叠方法，该方法通过物理感知的评分函数增强强化学习来训练生物分子扩散模型。具体而言，我们使用群体相对策略优化以及显式的基于物理的奖励（如Rosetta全原子能量、AutoDock Vina结合亲和力和配体应变能）对共折叠模型进行微调。至关重要的是，我们证明了这些基于物理的先验知识能够在关键的下游预测任务上转化为性能提升。π-Fold在SKEMPI蛋白质-蛋白质突变效应预测、CASP16和OpenFE基准上取得了最先进的结果。

    arXiv:2612.11813v1 Announce Type: cross  Abstract: The latest advances of diffusion models in biomolecular structure prediction are still based on distance-based supervised training without adequately accounting for physically plausible interactions needed for real-world drug discovery. We introduce $\mathit{\boldsymbol{\pi}\text{-Fold}}$, a novel physics-informed policy-based folding approach that augments reinforcement learning with physics-aware scoring functions for training biomolecular diffusion models. Specifically, we fine-tune co-folding models using Group Relative Policy Optimization and explicit physics-based rewards such as Rosetta all-atom energy, AutoDock Vina binding affinity, and ligand strain energy. Crucially, we demonstrate that these physics-based priors translate to enhanced performance on critical downstream prediction tasks. $\mathit{\boldsymbol{\pi}\text{-Fold}}$ achieves state-of-the-art results on SKEMPI for protein--protein mutation effects, CASP16 and OpenFE
    
[^255]: 论音乐音频的压缩签名

    On the Compression Signatures of Musical Audio

    [https://arxiv.org/abs/2612.11811](https://arxiv.org/abs/2612.11811)

    该论文提出利用无损数据压缩算法生成的“压缩签名”作为领域无关的音乐结构复杂性度量方法，并在音乐流派和地理来源分类任务上验证了其有效性。

    

    计算音乐分析通常依赖于手工设计的声学描述符，例如梅尔频率倒谱系数和节奏特征，这些方法依赖于特定领域的假设。在本工作中，我们评估了无损数据压缩作为一种领域无关的方法来衡量音乐的结构复杂性。在初步研究中对十二种压缩算法进行基准测试后，我们从Free Music Archive（FMA）小规模子集中的8000首曲目提取了19个特征：其中四个来自无损音频编解码器（TAK、FLAC、OptimFROG、WavPack）的归一化压缩值，十个来自五种通用压缩器（gzip、bzip2、LZMA、Zstandard和Brotli，分别应用于WAV和MP3文件），以及五个标准声学描述符。我们在八类音乐流派和五类地理来源分类任务上比较了六种分类器，并将表现最佳的流派分类模型应用于30类子流派分类任务。我们还使用了N

    arXiv:2612.11811v1 Announce Type: cross  Abstract: Computational music analysis typically relies on hand-crafted acoustic descriptors, such as mel-frequency cepstral coefficients and rhythmic features, which depend on domain-specific assumptions. In this work, we evaluate lossless data compression as a domain-independent method to measure the structural complexity of music. After benchmarking twelve compression algorithms in a pilot study, we extracted 19 features from 8,000 tracks in the Free Music Archive (FMA) small subset: four Normalised Compression (NC) values from lossless audio codecs (TAK, FLAC, OptimFROG, WavPack), ten from five general-purpose compressors (gzip, bzip2, LZMA, Zstandard, and Brotli, applied to both WAV and MP3 files), and five standard acoustic descriptors. We compared six classifiers on eight-class genre and five-class geographic origin classification tasks and applied the best genre classification model to 30-class subgenre classification. We also used the N
    
[^256]: 预训练语言模型注意力中的共指信号

    Coreference Signals in Pretrained Language Model Attention

    [https://arxiv.org/abs/2612.11810](https://arxiv.org/abs/2612.11810)

    该论文证明预训练语言模型的注意力中蕴含独立于隐藏状态片段表示的共指信号，将提及间成对注意力特征与隐藏状态相结合可在全部18个模型上提升共指消解性能（+1.5至+2.5 CoNLL F1），且仅用注意力探针即可在WinoBias和GAP基准上取得最优结果。

    

    共指关系可以从冻结的语言模型中通过池化的片段表示读取，也可以通过提及之间的注意力读取。我们探究注意力是否能为片段表示带来增益，实验涵盖参数量最高达7B的模型。我们在隐藏状态、先前工作提出的成对注意力特征（FREGE）、以及两者结合上训练提及排序探针。在使用黄金提及的情况下，两者结合在全部18个模型（来自7个家族的15个解码器和3个编码器）上均取得了最佳的OntoNotes分数；解码器相对于隐藏状态的增益在+1.5到+2.5 CoNLL F1之间，且配对自助法置信区间始终为正。这一增益是成对特定的：跨提及对打乱注意力特征会消除大部分增益，而扩大隐藏状态探针的规模也无法弥合这一差距。仅使用注意力的探针在大多数模型（16/18）的WinoBias上最为准确，并且在GAP上（18/18）无需目标域校准也最为准确；在GAP上进行阈值校准后，它们仍然优于（摘要在此处截断）……

    arXiv:2612.11810v1 Announce Type: new  Abstract: Coreference can be read from frozen language models through pooled span representations or through attention between mentions. We ask whether attention adds to span representations, in models with up to 7B parameters. We train mention-ranking probes on hidden states, on the pairwise attention features proposed in prior work (FREGE), and on both. Combining the two gives the best OntoNotes scores with gold mentions in all 18 models (15 decoders from 7 families and 3 encoders); decoder gains over hidden states range from +1.5 to +2.5 CoNLL F1, with positive paired bootstrap intervals throughout. The gain is pair-specific: shuffling attention features across mention pairs removes most of it, and enlarging the hidden-state probe does not close the gap. Attention-only probes are the most accurate on WinoBias in most models (16/18) and, without target-domain calibration, on GAP (18/18); after threshold calibration on GAP they still outperform h
    
[^257]: SuperZero：一个用于终极井字棋（Ultimate Tic-Tac-Toe）的AlphaZero风格智能体

    SuperZero: An AlphaZero Style Agent for Ultimate Tic-Tac-Toe

    [https://arxiv.org/abs/2612.11802](https://arxiv.org/abs/2612.11802)

    SuperZero是一个在单GPU工作站上从随机权重出发、仅用49小时在线训练的AlphaZero风格终极井字棋智能体，它通过双尺度特征网络、无网络搜索预训练、混合对手训练与败局二次搜索，最终对五个搜索与启发式基线均取得至少90%的胜率。

    

    AlphaZero风格的智能体通过自身的搜索来学习棋类游戏，但训练它们的成本很高。小规模运行还会导致评估对局数量过少，使其测得的棋力存在不确定性。我们提出了SuperZero，一个用于终极井字棋的智能体，它在单台配备一块GPU的工作站上从随机权重开始训练。其网络在两个尺度上计算特征：单个格子与九个局部棋盘。在通过无网络的搜索生成的对局进行预训练之后，它针对一个固定的对手组合进行训练，其中包括开源的uttt.ai智能体。输掉的对局会被进行第二次搜索。经过49小时的在线训练，最终检查点在对阵五个搜索和启发式基线中的每一个时都取得了至少90.0%的胜率。它以67.5%的得分略微领先于我们早先经过多次恢复训练的谱系的最后一个检查点。它与uttt.ai智能体在不等搜索预算条件下的对局结果尚未确定。每场冠军赛有十个开局……

    arXiv:2612.11802v1 Announce Type: new  Abstract: AlphaZero style agents learn a board game from their own search, but training them is costly. A small run also leaves few evaluation games, so its measured strength is uncertain. We present SuperZero, an agent for Ultimate Tic-Tac-Toe that is trained from random weights on one workstation with one GPU. Its network computes features at two scales, the cells and the nine local boards. After pretraining on games of a search without a network, it trains against a fixed mix of opponents that includes the open source uttt.ai agent. Lost games are searched a second time. After 49 hours of online training, the final checkpoint scores at least 90.0 percent against each of five search and heuristic baselines. It is narrowly ahead of the last checkpoint of our earlier, repeatedly resumed training lineage with a score of 67.5 percent. Its match against the uttt.ai agent, at unequal search budgets, is undetermined. Each championship match has ten ope
    
[^258]: 硬重置可复合：通过分段仿射映射扫描实现精确的时间并行脉冲神经元

    Hard Resets Compose: Exact Time-Parallel Spiking Neurons via Piecewise-Affine Map Scans

    [https://arxiv.org/abs/2612.11799](https://arxiv.org/abs/2612.11799)

    该论文证明 LIF 神经元的硬重置机制在离散时间下可通过分段仿射映射的结合性扫描实现精确的时间并行计算，推翻了硬重置阻碍时间并行化的传统观点。

    

    重置规则如何决定脉冲神经元能否在时间维度上被高效并行化？泄漏积分发放（LIF）神经元的硬重置机制被广泛认为阻碍了时间并行性，由此催生了丢弃、软化、松弛或重启重置机制的一系列方法。我们证明在离散时间下这完全没有必要。L 步硬重置状态映射在阈值以下为仿射函数，在阈值以上为分段常数函数，最多包含 L+1 个分段，且在复合运算下封闭，从而使该递推成为分段仿射映射上的结合性扫描。我们推导出闭式解，证明了紧致性，并给出一个最优的 O(n_F + n_g) 复合算子（O(T log T) 工作量、O(log^2 T) 深度的精确树形扫描）。相比之下，减法软重置具有 1 + L(L+1)/2 的紧致二次界，而逆序重置或扩张重置则呈指数增长。对于随机输入，未合并的首脉冲间隔服从涨落理论（对称分布在零漂移时为 1 + 2 sqrt(L/pi)）。

    arXiv:2612.11799v1 Announce Type: cross  Abstract: How does the reset rule determine whether a spiking neuron can be parallelized efficiently across time? The hard reset of a leaky integrate-and-fire (LIF) neuron is widely viewed as preventing time-parallelism, prompting methods that drop, soften, relax, or restart it. We show this is unnecessary in discrete time. An L-step hard-reset state map is affine below a threshold and piecewise constant above it, with at most L+1 pieces, and closed under composition, making the recurrence an associative scan over piecewise-affine maps. We derive a closed form, prove tightness, and give an optimal O(n_F + n_g) composition operator (O(T log T)-work, O(log^2 T)-depth exact tree scan). By contrast, subtractive soft reset has a tight quadratic bound 1 + L(L+1)/2, while order-reversing or expanding resets grow exponentially. For random inputs, unmerged first-spike intervals follow fluctuation theory (1 + 2 sqrt(L/pi) at zero drift for symmetric laws)
    
[^259]: RoT-WAM：面向世界-动作模型的过渡精炼

    RoT-WAM: Refinement of Transitions for World-Action Models

    [https://arxiv.org/abs/2612.11791](https://arxiv.org/abs/2612.11791)

    提出RoT（过渡精炼）方法，在动作专家内部为每个观测图像块维护过渡状态，通过动作到图像块的注意力将世界模型预测与策略注意力双向耦合，取代视频生成式监督，使预测能够动态精炼机器人策略。

    

    世界-动作模型将机器人策略训练与场景将如何变化的预测相结合。在诸如 FastWAM 等基于混合变换器的 WAM 中，该预测与策略是相互分离的：视觉专家在不读取动作的情况下预测未来帧，且该预测在测试时会被丢弃，因此动作专家仅凭外观来关注缓存的观测特征。我们提出过渡精炼，将预测与策略的注意力耦合起来。RoT 在动作专家内部维护一个过渡状态，为每个观测图像块保留一个 token。在每次前向传播中逐层进行，动作 token 通过其“动作到图像块”的注意力写入该状态，并将其读回，既作为对该注意力的偏置，也作为池化残差。取代视频生成，作用于最终状态的线性头回归骨干网络冻结 VAE 的逐图像块潜在变化，以监督该状态……

    arXiv:2612.11791v1 Announce Type: cross  Abstract: World-action models (WAMs) train a robot policy jointly with a prediction of how the scene will change. In Mixture-of-Transformers (MoT) WAMs such as FastWAM, this prediction is detached from the policy: a visual expert predicts future frames without reading the actions and this prediction is discarded at test time, so the action expert attends to cached observation features by appearance alone. We propose Refinement of Transitions (RoT), which couples the prediction with the policy's attention. RoT keeps a transition state with one token per observation patch inside the action expert. Layer by layer within each forward pass, the action tokens write into this state through their action-to-patch attention and read it back both as a bias on that attention and as a pooled residual. In place of video generation, a linear head on the final state regresses the per-patch latent change of the backbone's frozen VAE, supervising the state with s
    
[^260]: 扩展四足世界模型：宇树Go2的1.2亿参数预测模型

    Scaling Quadruped World Models: A 120-Million-Parameter Predictive Model of the Unitree Go2

    [https://arxiv.org/abs/2612.11790](https://arxiv.org/abs/2612.11790)

    该论文通过训练五个不同规模的宇树Go2四足机器人循环预测模型，首次量化了世界模型中参数规模与训练数据量对预测误差的幂律缩放规律，并实现了仅凭本体感知和指令的运动预测。

    

    模型规模和训练数据量如何影响四足世界模型从关节指令预测运动的能力？我们训练了五个宇树Go2的循环预测器，每步参数规模从800万到1.2亿，训练预算涵盖四个级别，从3.6亿到28.8亿采样转移。所有20个检查点在相同的24,576个保留仿真窗口上，给定记录的指令和地形扫描，预测30个本体感知通道。以3000万参数为单位表示规模n，以十亿转移为单位表示暴露量d，三秒归一化误差遵循公式 0.202 + 0.00775n^(-0.863) + 0.229d^(-0.246)。在保留最后一次暴露量翻倍的情况下进行验证，平均相对预测偏差为2.9%，而沿用之前分数推算则为7.4%。最后的翻倍将1.2亿参数模型的误差从0.401降至0.364。移除地形扫描后，得到一个1.197亿参数的模型，可以仅凭本体感知和指令进行预测。

    arXiv:2612.11790v1 Announce Type: cross  Abstract: How do model size and training exposure affect a quadruped world model's ability to forecast motion from joint commands? We train five recurrent predictors of the Unitree Go2, spanning 8--120 million per-step parameters and four budgets of 0.36--2.88 billion sampled transitions. All 20 checkpoints forecast 30 proprioceptive channels on the same 24,576 held-out simulation windows, given the recorded commands and terrain scans. With size $n$ in units of 30M parameters and exposure $d$ in billions of transitions, three-second normalized error follows $0.202 + 0.00775 n^{-0.863} + 0.229 d^{-0.246}$ over this grid. Withholding the final exposure doubling gives a mean relative prediction discrepancy of 2.9%, compared with 7.4% for carrying forward the preceding scores. The final doubling reduces error at 120M from 0.401 to 0.364. Removing the scan yields a 119.7M-parameter model that can forecast from proprioception and commands alone. Updat
    
[^261]: APPv2：面向船舶流场与船体压力联合算子学习的自适应分块标记化

    APPv2: Adaptive Patch Tokenization for Joint Operator Learning of Ship Flow and Hull Pressure

    [https://arxiv.org/abs/2612.11789](https://arxiv.org/abs/2612.11789)

    该论文提出APPv2自适应分块标记化方法，结合OFormer骨干网络构建APP-OFormer，实现船舶自由面流场与船体表面压力的高效联合算子学习，从而大幅降低船舶水动力设计迭代中的评估成本。

    

    arXiv:2612.11789v1，公告类型：交叉（cross）。摘要：迭代式的船舶水动力设计需要同时评估自由面流动与船体表面压力，然而高精度计算流体力学（CFD）仿真高昂的计算成本限制了对不同候选船型和航速的快速评估。在处理大规模、非均匀的双域采样时，神经算子必须在离散化灵活性、计算效率以及船体水线附近的细粒度局部物理细节之间取得平衡。我们提出了APPv2，并通过将自适应分块划分标记化方法与OFormer骨干网络相结合，构建了APP-OFormer，用于双域联合算子学习。在船体扰动空间先验的引导下，APP对自由面流域和参数化的湿表面船体执行广义四叉树划分，并采用求积加权的积分聚合，将稠密采样压缩为紧凑的统一标记序列。结合显式算子……（原文摘要在此处截断）

    arXiv:2612.11789v1 Announce Type: cross  Abstract: Iterative ship hydrodynamic design requires simultaneous evaluation of free-surface flows and hull surface pressures, yet the high computational cost of high-fidelity computational fluid dynamics simulations restricts rapid assessment across candidate hull forms and speeds. When processing large-scale, non-uniform dual-domain samplings, neural operators must balance discretization flexibility, computational efficiency, and fine local physical details near the hull waterline. We propose APPv2 and construct APP-OFormer by combining adaptive patch partitioning tokenization with an OFormer backbone for joint dual-domain operator learning. Guided by a hull-disturbance spatial prior, APP performs generalized quadtree partitioning across the free-surface domain and parameterized wetted hull surface, applying quadrature-weighted integral aggregation to condense dense samplings into a compact unified token sequence. Coupled with explicit operat
    
[^262]: 用于高效神经网络训练与适配的部分反向传播

    Partial backpropagation for efficient neural network training and adaptation

    [https://arxiv.org/abs/2612.11777](https://arxiv.org/abs/2612.11777)

    该研究提出损失门控部分反向传播结合Adam矩延续（LGPB-MC）方法，可在准确率非劣效的前提下将CNN训练时间减少约10%，并发现该方法在ViT上不如周期性选择策略有效。

    

    省略网络早期层的梯度可以减少计算量，但由此节省的时间取决于省略更新对学习效果的影响。我们考察了更新调度方式、优化器状态处理以及执行条件如何影响卷积神经网络（CNN）和视觉Transformer（ViT）训练与适配中的这种权衡。在一项预先设定的、使用九个随机种子的CIFAR-10 ResNet-18验证实验中，带Adam矩延续的损失门控部分反向传播（LGPB-MC）相对于完整Adam将训练时间减少了10.24%，准确率差异为-0.548个百分点，处于1.0个百分点的非劣效性范围内。CNN对照实验表明，延续前缀动量比冻结策略高出0.577个百分点；离线速率匹配的调度方案仍保持竞争力。在一项300轮的ViT实验中，损失门控造成了14.705个百分点的准确率损失，而在相近的时间节省下，匹配的周期性选择仅造成1.227个百分点的损失。

    arXiv:2612.11777v1 Announce Type: cross  Abstract: Omitting gradients from early network layers can reduce computation, but the resulting time savings depend on how omitted updates affect learning. We examined how update scheduling, optimizer-state treatment, and execution conditions influenced this tradeoff across convolutional neural network (CNN) and Vision Transformer (ViT) training and adaptation. In a prespecified nine-seed CIFAR-10 ResNet-18 confirmation, loss-gated partial backpropagation with Adam moment continuation (LGPB-MC) reduced training time by 10.24% relative to full Adam, with an accuracy difference of -0.548 percentage point within the 1.0-point noninferiority margin. CNN controls favored continuing prefix motion over freezing by 0.577 point; offline rate-matched schedules remained competitive. In a 300-epoch ViT experiment, loss gating incurred a 14.705-point accuracy deficit, compared with 1.227 points for matched periodic selection at comparable time savings. Duri
    
[^263]: 只需加噪：重加噪-去噪是生成控制的通用原语

    Just Add Noise: Renoise-Denoise is a Universal Primitive for Generative Control

    [https://arxiv.org/abs/2612.11776](https://arxiv.org/abs/2612.11776)

    提出一种无需训练的“部分加噪再在新条件下继续去噪采样”方法，可跨模态实现生成控制，在满足新条件与保持原样本忠实性之间取得可调节的平衡。

    

    预训练的扩散模型和流模型通常从噪声出发生成每一个样本，即使已有的样本已经满足了新条件的大部分要求。在这项工作中，我们研究“生成控制”问题，即在更新一个样本使其满足新条件的同时，保持其与原样本的接近。我们提出了一种简单的无需训练的方法，可以跨模态地解决这一问题：先对样本进行部分破坏（加噪），然后在新的条件下使用同一个预训练模型继续采样。其中，破坏的程度（噪声量）平衡了对新条件的准确性与对原样本的忠实性。我们利用最优传输的工具对这一过程进行分析，并刻画了目标准确性与源忠实性之间的权衡。我们还展示了嵌套破坏通道如何减少源分布与目标分布之间的散度，从而解释了噪声水平的作用。最后，我们的实验……

    arXiv:2612.11776v1 Announce Type: cross  Abstract: Pretrained diffusion and flow models typically generate every sample from noise, even when an existing one already satisfies much of a new condition. In this work, we study $\textit{generative control}$, the problem of updating a sample so that it meets a new condition while staying close to the original. We propose a simple training-free procedure that addresses this problem across modalities: partially corrupt the sample, then resume sampling under the new condition with the same pretrained model. Here, the amount of corruption balances accuracy to the new condition against faithfulness to the original sample. We analyze this process with tools from optimal transport and characterize the tradeoff between target accuracy and source faithfulness. We show how nested corruption channels reduce the divergence between source and target distributions, giving an explanation for the role of the noise level. Finally, our experiments, which swe
    
[^264]: 重新审视交通拥堵预测的可操作性：深度学习的局限与大语言模型作为数据科学家的潜力

    Congestion Forecasting (Actionably) Revisited: Limitations of Deep Learning and Potential of LLM-as-Data-Scientist

    [https://arxiv.org/abs/2612.11772](https://arxiv.org/abs/2612.11772)

    该研究通过与高速公路专业分析师合作发现长时程节假日拥堵预测本质上是几何化、日历驱动的工作流程，并据此提出一个由大语言模型在几何约束下复现专家方法的免调参系统，其预测精度与人类分析师持平且平均优于深度学习基线。

    

    主流的深度学习交通预测方法假设在推理阶段可以获得近期的观测数据。然而，运营商必须提前数周发布节假日拥堵预测，而此时目标时段并不存在近期观测数据。因此，我们提出疑问：这种依赖观测数据的设置是否真正具有可操作性？通过与日本某高速公路运营商的专业分析师合作，我们发现长时程预测本质上是几何性的且由日历驱动：每个历史拥堵事件被概括为时空平面上的一个三角形，并将几个日历相似的往年数据叠加起来。受此启发，我们构建了一个刻意简单、无需调参的系统，其中一个大型语言模型在明确的几何约束下复现了这一工作流程。在两条高速公路的黄金周和盂兰盆节数据上，该系统达到了平均网格F1值0.56，与人类分析师持平，且平均而言领先于经过训练的深度学习基线模型（基线模型仅在部分场景下才能超越它）。

    arXiv:2612.11772v1 Announce Type: new  Abstract: Mainstream deep learning for traffic forecasting assumes recent observations are available at inference time. Yet operators must announce holiday congestion weeks ahead, when no recent observation of the target period exists. We therefore ask whether this observation-dependent setup is actually \emph{actionable}. Working with professional analysts at a Japanese expressway operator, we find long-horizon forecasting is geometric and calendar-driven: each past congestion event is summarized as a triangle on the time--space plane, and a few calendar-analogous past years are overlaid. Guided by this, we build a deliberately simple, tuning-free system in which a large language model reproduces this workflow under explicit geometric constraints. On Golden Week and Obon data from two expressways, it reaches a mean grid F1 of 0.56, on par with the human analyst and, on average, ahead of trained deep-learning baselines, which surpass it only on th
    
[^265]: 基于智能内存织网加速面向AI的流式数据

    Accelerating Streaming Data for AI with an Intelligent Memory Fabric

    [https://arxiv.org/abs/2612.11762](https://arxiv.org/abs/2612.11762)

    提出一种基于后量子密码零信任架构的智能内存织网，将图像摄取速率较传统基线提升最高两个数量级（每秒超20万帧），写入延迟低至3微秒，突破了流式AI系统的数据摄取与数据移动瓶颈。

    

    现代用于实时运行的流式AI系统往往在数据到达推理层之前就在数据摄取层受到瓶颈制约，而计算研究界此前更多关注的是推理层的模型服务优化。我们旨在解决数据移动与写入路径的瓶颈问题，这些瓶颈决定了具有时效性的数据能否以足够的吞吐量和确定性到达推理加速阶段，从而用于实时决策支持场景。我们展示了一项智能内存织网的基准测试性能结果：该架构可维持比传统基线高最多两个数量级的图像摄取速率，达到每秒超过20万帧。该织网基于后量子密码学的零信任架构，写入延迟低至3微秒。这缓解了长期制约企业的数据移动瓶颈（原文摘要在此处截断）。

    arXiv:2612.11762v1 Announce Type: cross  Abstract: Modern streaming AI systems used for live operation are often constrained at the data ingestion layer even before arriving at the inference layer where the computational research community has devoted substantially more attention to model-serving optimizations. We aim to address the data movement and write-path bottlenecks that determine whether the time-relevant data reaches the inference acceleration stage with sufficient throughput and determinism to be used in real-time decision support situations. We present performance results from benchmark tests of an Intelligent Memory Fabric that sustains up to 2 orders of magnitude higher image ingestion rate than the conventional baseline, achieving over 200,000 frames per second. This fabric is based on a post-quantum cryptographic (PQC) zero-trust architecture that consumes as low as 3 micro-second write latency. This alleviates the data movement bottlenecks that have constrained enterpri
    
[^266]: 超越不完美示范者：探究对抗性模仿学习中的偏好融合

    Outperforming Imperfect Demonstrator: Investigating Preference Integration in Adversarial Imitation Learning

    [https://arxiv.org/abs/2612.11761](https://arxiv.org/abs/2612.11761)

    本文提出了一种在数据层和判别器层等多层次融合次优示范与偏好信号的原则性对抗性模仿学习框架，使智能体在没有最优教师的情况下能够超越不完美的示范者。

    

    在环境奖励稀疏或不可用的场景中，示范与偏好提供了互补的监督形式。示范提供显式的行为指导，而偏好则针对成对的轨迹提供比较性反馈。大多数先前的工作都假设可以获得针对单一或全部模态的最优教师，这一假设在实践中并不现实。我们在对抗性模仿学习（AIL）框架中研究次优示范与偏好的联合融合，探究由在线或离线训练的次优奖励模型所导出的偏好信号，如何以及在哪些阶段能够最有效地补充次优的行为示范。为此，我们提出了一种原则性的多层次融合方法，在三个层次上运行：（i）数据层，通过偏好导出的分布对示范轨迹进行重加权；（ii）判别器层……

    arXiv:2612.11761v1 Announce Type: cross  Abstract: Demonstrations and preferences offer complementary forms of supervision in settings where environmental rewards are sparse or unavailable. Demonstrations provide explicit behavioral guid- ance, while preferences offer comparative feedback over pairs of trajectories. Most prior work assumes access to optimal teachers for single or both modalities, an assumption that is unrealistic in practice. We study the joint integration of sub-optimal demonstra- tions and preferences within an Adversarial Imitation Learning (AIL) framework, investigating how and at which stages preference signals derived from a sub-optimal reward model trained online or offline can most effectively complement sub-optimal behavioral demonstrations. To this end, we propose a principled multi-level integration operating at three levels: (i) data level, where demon- stration trajectories are reweighted via a preference-derived dis- tribution; (ii) discriminator level, w
    
[^267]: 面向细粒度情感分类的重叠感知软InfoNCE

    Overlap-Aware Soft-InfoNCE for Fine-Grained Emotion Classification

    [https://arxiv.org/abs/2612.11754](https://arxiv.org/abs/2612.11754)

    该论文提出重叠感知软InfoNCE对比损失，利用标注分布对正样本对进行软加权，并借助原始标签集的Jaccard重叠度抑制假负样本信号，从而提升细粒度情感分类的表示质量。

    

    细粒度情感分类（FEC），即区分情感类别之间细微差别的任务，是一个具有挑战性的问题。先前的研究引入了各种监督对比学习（SCL）方法，这些方法可分为三大类：重新加权、聚类引导样本对以及难样本对集合挖掘，以优化模糊的分类边界。在本文中，我们提出了重叠感知软信息噪声对比估计，这是一种对比损失，它结合标注分布来对正样本对进行软加权，并利用原始标签集的Jaccard重叠度来抑制对比分母中的假负样本信号。监督对比学习将GoEmotions数据集中标注模糊的样本视为难负样本，而这类样本对会引入潜在的假负样本信号并损害表示质量。我们的方法通过利用数据集的原始标注统计信息来缓解这一问题。

    arXiv:2612.11754v1 Announce Type: cross  Abstract: Fine-grained emotion classification (FEC), the task of distinguishing subtle distinctions among emotion categories, poses a challenging problem. Previous studies have introduced various supervised contrastive learning (SCL) methods, which can be classified into three main approaches: reweighting, cluster-guided pairs, and hard-pair set mining to optimise ambiguous boundaries. In this paper, we propose Overlap-Aware Soft-Information Noise-Contrastive Estimation, a contrastive loss that incorporates the annotation distribution to softly weight positive pairs and leverages the overlap of the raw label-set Jaccard to suppress false-negative signals in the contrastive denominator. SCL treats samples with ambiguous annotations in the GoEmotions dataset as hard negatives, while such pairs introduce potential false-negative signals and impair representation quality. Our approach mitigates this issue by utilising the dataset's raw annotation st
    
[^268]: 让重排序器阅读判决书：面向法律检索的长查询聚焦证据与查询自适应专家混合方法

    Let the Reranker Read the Judgment: Long Query-Focused Evidence and a Query-Adaptive Mixture of Experts for Legal Retrieval

    [https://arxiv.org/abs/2612.11751](https://arxiv.org/abs/2612.11751)

    该论文提出“长查询聚焦证据”方法，为每个候选文档智能选取最多16,000字符的证据摘录（保留文档开头、与查询最相似的段落及判决主文），无需训练即可显著提升法律检索重排序性能。

    

    法律检索系统使用交叉编码器对稠密检索器的候选结果进行重排序，但通常只向重排序器展示每个文档的开头部分或单个匹配段落。法律文档篇幅很长，而决定相关性的文本——例如法院对争议焦点的说理部分或许可证深处的条款——往往远离文档开头。当前的重排序器每个查询-文档对最多可读取32K token，因此其所见的证据可以被选择出来而非简单截断。我们提出长查询聚焦证据方法：为每个候选文档选取最多16,000字符的摘录，其中保留文档的开头、与查询最相似且保持原始顺序的段落，以及判决书的裁判主文部分。仅使用现成的重排序器且无需任何训练，该方法将四种语言21个法律检索数据集上的宏平均nDCG@10从79.40提升至81.30，在欧洲人权法院判决书数据集上从55.8提升至70.9。

    arXiv:2612.11751v1 Announce Type: cross  Abstract: Legal retrieval systems rerank the candidates of a dense retriever with a cross-encoder, but they usually show the reranker only the opening of each document or a single matching passage. Legal documents are long, and the text that decides relevance, such as the court's reasoning on the point at issue or a clause deep inside a licence, often lies far from the opening. Current rerankers read up to 32K tokens per query-document pair, so the evidence they see can be selected instead of truncated. We propose long query-focused evidence: for every candidate, an excerpt of up to 16,000 characters that keeps the document's opening, the passages most similar to the query in their original order, and the operative part of judgments. With an off-the-shelf reranker and no training, it raises macro nDCG@10 on 21 legal retrieval datasets in four languages from 79.40 to 81.30 and on judgments of the European Court of Human Rights from 55.8 to 70.9. 
    
[^269]: OpenCDA-MARL：基于多智能体强化学习的协同自主交叉口管理统一基准测试框架

    OpenCDA-MARL: A Unified Benchmarking Framework for Cooperative Autonomous Intersection Management with Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.11749](https://arxiv.org/abs/2612.11749)

    该论文提出OpenCDA-MARL开源框架，将高保真CARLA仿真器与模块化多智能体强化学习API相结合，为协同自主交叉口管理提供统一基准测试平台，其核心创新包括基于物理轨迹预测的43维TTC增强观测模型以实现主动碰撞感知。

    

    单车自主性仍受限于感知误差和不协调的操纵行为，导致交叉口处本可避免的碰撞和通行能力损失。协同驾驶自动化（CDA）能带来显著收益，然而碎片化的工具链阻碍了该领域的发展：工业界开发封闭系统，而学术研究则依赖缺乏真实动力学的简化仿真器。我们提出OpenCDA-MARL，这是OpenCDA的开源扩展，将高保真CARLA仿真器转变为自主交叉口管理（AIM）的统一基准测试平台。该框架提供模块化的多智能体强化学习（MARL）API，支持在相同物理条件下对协同策略进行可复现的训练和比较。其主要创新包括：(1) 一个43维的TTC增强观测模型，通过基于物理的轨迹预测提供主动碰撞感知；(2) 一个协同的……（原文摘要在此处截断）

    arXiv:2612.11749v1 Announce Type: new  Abstract: Single-vehicle autonomy remains constrained by perception errors and uncoordinated maneuvers, resulting in avoidable collisions and throughput losses at intersections. Cooperative Driving Automation (CDA) offers substantial gains, yet fragmented toolchains hinder progress: industry develops closed systems, while academic studies rely on simplified simulators that lack realistic dynamics. We introduce OpenCDA-MARL, an open-source extension of OpenCDA that transforms the high-fidelity CARLA simulator into a unified benchmarking platform for autonomous intersection management (AIM). The framework provides a modular multi-agent reinforcement learning (MARL) API enabling reproducible training and comparison of cooperative policies under identical physical conditions. Key innovations include: (1) a 43-dimensional TTC-augmented observation model providing proactive collision awareness via physics-based trajectory prediction; (2) a cooperative y
    
[^270]: 加纳基于文本的农作物病虫害诊断少样本学习模型的对比分析

    A Comparative Analysis of Few-Shot Learning Models for Text-Based Diagnosis of Crop Pests and Diseases in Ghana

    [https://arxiv.org/abs/2612.11748](https://arxiv.org/abs/2612.11748)

    本研究针对加纳农业推广人员和标注数据稀缺的问题，基于SetFit少样本学习框架构建了可诊断玉米、番茄和木薯病虫害的文本AI咨询系统，并对比评估了TF-IDF逻辑回归、SetFit和端到端微调DistilBERT三种模型在66类少样本分类任务上的表现。

    

    arXiv:2612.11748v1 公告类型：cross 摘要：加纳农业推广人员稀缺且标注数据匮乏，这 necessitates（ necessitates）创新的作物病害管理解决方案。本文设计、实现并评估了一个基于文本的人工智能咨询系统，用于诊断玉米、番茄和木薯——这三种对加纳粮食安全至关重要的主粮作物——的病虫害。该系统基于少样本学习（FSL），采用SetFit框架，通过对比式孪生网络训练对预训练的句子Transformer（Sentence Transformer）进行微调，使模型仅需每类少至八个标注样本即可实现泛化。研究从17,087条原始记录中整理出17,045条植物诊所咨询记录的结构化数据集，并据此构建了一个66类的少样本分类任务。研究对三种模型范式进行了基准测试：TF-IDF结合逻辑回归（基线模型）、采用allMiniLM-L12-v2的SetFit模型，以及端到端微调的DistilBERT模型。在严格的少样本条件（摘要在此处被截断）

    arXiv:2612.11748v1 Announce Type: cross  Abstract: The scarcity of agricultural extension officers and labelled data in Ghana necessitates innovative solutions for crop disease management. This paper presents the design, implementation, and evaluation of a text-based AI advisory system for diagnosing crop pests and diseases in maize, tomato, and cassava, three staple crops central to Ghanaian food security. The system is grounded in Few-Shot Learning (FSL) using the SetFit framework, which fine-tunes a pre-trained Sentence Transformer through contrastive Siamese network training, enabling generalisation from as few as eight labelled examples per class. A structured dataset of 17,045 plant clinic consultation records was curated from 17,087 raw records and used to construct a 66-class few-shot classification task. Three model paradigms were benchmarked: TF-IDF with Logistic Regression (baseline), SetFit with allMiniLM-L12-v2, and DistilBERT fine-tuned end-to end. Under strict few-shot c
    
[^271]: MLP-Bench：迈向机器学习理论的端到端形式化研究辅助

    MLP-Bench: Towards End-to-End Formal Research Assistance in Machine Learning Theory

    [https://arxiv.org/abs/2612.11740](https://arxiv.org/abs/2612.11740)

    该论文提出 MLP-Bench——一个基于 Lean 证明助手、涵盖 16 个主题共 360 道题目的基准，通过“前向构建”（自然语言定理形式化与 Lean 定理证明）和“后向验证”（辅助评审）两类任务，系统评估大语言模型端到端辅助机器学习理论构建与验证的能力。

    

    大型语言模型（LLM）已展现出强大的数学推理与自主研究能力，但它们能否协助机器学习（ML）理论的严格构建与验证仍鲜有探索。由于机器学习理论建立在精确的假设与推导之上，我们将研究锚定于 Lean 证明助手，它能针对所陈述的假设机械化地校验每一步推导。为了对应理论实际被提出与评审的方式，我们将形式化的机器学习理论研究划分为两种互补能力：前向构建（辅助理论推导）与后向验证（辅助评审）。我们将该框架实例化为机器学习 Lean 证明基准（MLP-Bench），这是一个涵盖 16 个主题、共 360 道题目的基准。前向构建由两项任务实现：将自然语言（NL）定理形式化为 Lean 陈述，以及证明给定的 Lean 陈述。后向验证通过……（原文摘要在此处截断）

    arXiv:2612.11740v1 Announce Type: new  Abstract: Large language models (LLMs) have demonstrated strong mathematical reasoning and autonomous research abilities, yet whether they can assist the rigorous construction and verification of machine learning (ML) theory remains underexplored. Since ML theory rests on precise assumptions and derivations, we ground our study in Lean, which mechanically checks every derivation against its stated assumptions. Mirroring how theory is actually developed and refereed, we frame formal ML theory research as two complementary capabilities: forward construction, which assists theory derivation, and backward verification, which assists reviewing. We instantiate this framework in the Machine Learning Lean Proof Benchmark (MLP-Bench), a 360-problem benchmark spanning 16 topics. Forward construction is realized by two tasks, formalizing natural-language (NL) theorems into Lean statements and proving given Lean statements. Backward verification is realized b
    
[^272]: 内生情境下的因果发现：可预测的祖先节点错误与重加权方法的局限

    Causal Discovery under Endogenous Contexts:Predictable Ancestor Errors and Reweighting Limits

    [https://arxiv.org/abs/2612.11739](https://arxiv.org/abs/2612.11739)

    该论文揭示：当情境变量是内生的（即由系统变量决定）时，标准多情境因果发现方法会以三种可预测的形式出错，且错误集中在驱动情境选择的变量的祖先节点上，同时指出了基于重加权的修正方法的能力边界。

    

    多情境因果发现方法通常假设用于标记机制的情境变量相对于观测系统是外生的。在选择性育种、临床诊疗和闭环控制等场景中，这一假设经常失效，因为机制的选取是对系统变量做出的响应。我们证明，放松情境外生性假设会以三种不同形式破坏标准的结构学习：对经过选择的子群体进行条件化（F1）、跨代继承由选择引起的连锁不平衡（F2），以及在时间序列中将依赖于状态的行动视为外生输入（F3）。这些错误并非均匀地破坏整个图结构，而是集中在可预测的位置——即驱动情境选择的变量的祖先节点上——具体表现为：单机制分析中的虚假邻接关系、数据池化时机制之间的虚假依赖，或UT-IGSP等未知干预目标方法中的错误干预目标。我们扩展了可忽略选择（原文摘要在此处被截断）

    arXiv:2612.11739v1 Announce Type: new  Abstract: Multi-context causal discovery methods typically assume that the context variable indexing regimes is exogenous to the observed system. In selective breeding, clinical care, and closed-loop control, this assumption routinely fails because regimes are chosen in response to system variables. We show that relaxing context exogeneity breaks standard structure learning in three distinct forms: conditioning on a selected subpopulation (F1), inheriting selection-induced linkage disequilibrium across generations (F2), and treating state-dependent actions as exogenous inputs in time series (F3). Rather than degrading the graph uniformly, these errors concentrate at predictable locations---the ancestors of the variable driving context selection---either as spurious adjacencies in single-regime analyses, between-regime dependencies when data are pooled, or false intervention targets in unknown-target methods such as UT-IGSP. We extend ignorable-sel
    
[^273]: STP：一种面向稳态与瞬态任务的参数级共享CFD代理模型

    STP: A Parameter-level Sharing CFD Surrogate Model for Steady and Transient Tasks

    [https://arxiv.org/abs/2612.11738](https://arxiv.org/abs/2612.11738)

    该论文提出了首个参数级共享的多任务CFD代理模型STP，通过共享处理器（Transolver模块学习空间算子）与分支解码器（MeshGraphNet学习时间积分算子）的架构以及批级交替训练策略，实现了稳态流场预测与非定常时间序列推断的同时处理，突破了以往代理模型只能执行单一任务的局限。

    

    基于深度学习的流体力学代理模型发展迅速，但目前的研究工作仅专注于单一任务，要么预测稳态收敛流场，要么推断非定常时间序列。在本文中，我们提出了稳态-瞬态预测器（STP），这是一种参数级共享的多任务计算流体动力学（CFD）代理模型，可同时处理稳态与非定常任务。STP的架构由两个分支编码器、一个共享处理器和两个分支解码器组成。其处理器由多个串联的Transolver模块构成，用于学习二维不可压缩Navier-Stokes方程的空间算子；其瞬态分支上的解码器由多个串联的MeshGraphNet（MGN）模块构成，用于学习时间离散积分算子。我们采用批级别交替训练策略，使其能够在保持两项任务性能均衡的同时避免……（原文此处截断）

    arXiv:2612.11738v1 Announce Type: cross  Abstract: Fluid dynamics surrogate models based on deep learning have developed rapidly, but current works focus solely on single task, either predicting steady convergent flow fields or inferring unsteady time sequences. In this paper, we propose the Steady-Transient Predictor (STP), a parameter-level sharing multi-task computational fluid dynamics (CFD) surrogate model for both steady and unsteady tasks. The STP has an architecture of two branched encoders, one shared processor, and two branched decoders. Its processor consists of multiple Transolver modules connected in series, which learn the spatial operators of the two-dimensional incompressible Navier-Stokes equations. Its decoder on the transient branch consists of multiple MeshGraphNet (MGN) modules connected in series, which learn the time-discrete integration operator. We employ a batch-level alternating training strategy, enabling it to balance performance across both tasks while avo
    
[^274]: 几何形变并不意味着神经表征中任务相关信息的退化

    Geometric Deformation Does Not Imply Task-Relevant Information Degradation in Neural Representations

    [https://arxiv.org/abs/2612.11737](https://arxiv.org/abs/2612.11737)

    该论文的核心贡献是首次形式化地区分了神经表征中的几何形变与任务相关信息退化这两个概念，并通过 BERT 在 SST-2 上的实验证明表征的几何变化并不必然意味着任务相关信息的丢失。

    

    arXiv:2612.11737v1 公告类型：new 摘要：神经表征中的几何变化常被视为信息已被改变或丢失的证据，尽管这两者是表征动态中的不同属性。我们通过在可观测表征的递归轨迹上，将几何形变 $\Delta_t$ 与任务相关信息退化 $\delta_t$ 分离开来，对这一区分进行了形式化。我们采用相邻层的中心化核对齐（CKA）来度量几何形变，采用逐层线性探针来衡量任务相关的可及性，并采用基于熵的有效秩来表征表征维度。在一项针对 BERT-base 在 SST-2 数据集上五个随机训练子样本的概念验证研究中，平均线性探针准确率从第1层的 $0.733\pm0.004$ 上升至第11层的 $0.831\pm0.016$，随后在第12层下降至 $0.816\pm0.006$，而有效秩则持续从 235.0 增加到 437.8。相邻层间的几何形变呈现 di…（摘要在此处被截断）

    arXiv:2612.11737v1 Announce Type: new  Abstract: Geometric change in a neural representation is often treated as evidence that information has been altered or lost, although these are distinct properties of representation dynamics. We formalize this distinction by separating geometric deformation, $\Delta_t$, from task-relevant information degradation, $\delta_t$, along a recursive trajectory of observable representations. We operationalize geometric deformation using adjacent-layer centered kernel alignment (CKA), task-relevant accessibility using layer-wise linear probes, and representational dimensionality using entropy-based effective rank. In a proof-of-concept study of BERT-base on SST-2 over five random training subsamples, mean linear-probe accuracy rises from $0.733\pm0.004$ at layer 1 to $0.831\pm0.016$ at layer 11 before decreasing to $0.816\pm0.006$ at layer 12, while effective rank continues to increase from 235.0 to 437.8. Adjacent-layer geometric deformation follows a di
    
[^275]: 基于历史分布正则化的持续世界模型

    Continual World Models with Historical Distribution Regularization

    [https://arxiv.org/abs/2612.11736](https://arxiv.org/abs/2612.11736)

    提出持续参数集成（CPI）方法，通过维护全局参数分布并以先前分布约束每次更新，使世界模型在无法访问原始训练记录的情况下持续吸收新数据，同时保持早期预测性能不退化。

    

    一次训练完成的世界模型可能需要在无法访问其原始训练记录的情况下吸收后续观测数据。这样做可能会改变其潜在动力学和观测模型，进而影响其先前的预测。我们使用一个共享的神经状态空间模型来研究这一设定，该模型生成观测数据、演化潜在状态并预测结果。持续参数集成（CPI）维护全局参数上的一个分布，并通过先前分布约束每次更新。基于特征的似然函数允许测量变量的集合发生变化；特定于记录的潜在状态则是临时的。我们在纵向MIMIC-IV记录、静态Nomao记录以及一个已知状态模拟器上评估了四个学习阶段。在五个随机种子下，最终MIMIC-IV死亡率AUROC从顺序微调的0.5704提升至使用CPI后的0.5898。在没有每个批次共有字段的Nomao模式下，补全RMSE从0.8774降至……

    arXiv:2612.11736v1 Announce Type: new  Abstract: A world model trained once may need to absorb later observations without access to its original training records. Doing so can alter its latent dynamics and observation model, and with them its earlier predictions. We study this setting using a shared neural state-space model that generates observations, evolves latent states, and predicts outcomes. Continual parameter integration (CPI) maintains a distribution over the global parameters and constrains each update by the preceding distribution. Feature-wise likelihoods admit changing sets of measured variables; record-specific latent states are temporary. We evaluate four learning stages on longitudinal MIMIC-IV records and static Nomao records, alongside a known-state simulator. Across five seeds, final MIMIC-IV mortality AUROC rises from 0.5704 with sequential fine-tuning to 0.5898 with CPI. Under a Nomao schema with no field common to every batch, completion RMSE falls from 0.8774 to 
    
[^276]: 更新未必更优：AdamW 动量历史的联合作用

    Newer Is Not Always Better: The Joint Role of AdamW Moment Histories

    [https://arxiv.org/abs/2612.11735](https://arxiv.org/abs/2612.11735)

    该论文通过“历史覆盖”理论和加权 Cauchy-Schwarz 界揭示了 AdamW 一阶与二阶动量的联合作用机制：新旧失配的动量组合（如新的一阶动量搭配旧的二阶动量）比整体回退到旧的连贯状态更具破坏性，且其敏感性可被理论界精确预测。

    

    受控的 AdamW 动量移植实验揭示了在从 34M 到 7B 参数规模的多个模型家族中反复出现的一种不对称性：将较新的一阶动量与较旧的二阶动量配对，其破坏性可能远大于恢复一个较旧的、连贯配对的状态。我们通过“历史覆盖”来解释这一模式：当二阶动量覆盖了一阶动量所表示的梯度时，一个加权 Cauchy-Schwarz 界可以控制二者的比值。该界预测了 q=β₁²/β₂ 如何在覆盖区域内改变敏感性，并得到两条受控参数路径和一次外部模型测试的支持。在 70M 输出头上的等半径干预实验表明，失配诱导的方向比被覆盖方向和随机方向产生大得多的验证损失响应，揭示了仅凭更新幅度无法解释的效应。延长的后续训练进一步显示，轨迹位移会超出所继承的动量差异而持续存在。这引出了一个连贯的……

    arXiv:2612.11735v1 Announce Type: new  Abstract: Controlled AdamW moment transplants reveal a recurring asymmetry across model families and scales from 34M to 7B parameters: pairing a newer first moment with an older second moment can be far more disruptive than restoring an older, coherently paired state. We explain this pattern through history coverage: when the second moment covers the gradients represented in the first, a weighted Cauchy-Schwarz bound controls their ratio. The bound predicts how $q=\beta_1^2/\beta_2$ changes sensitivity within the covered region, supported by two controlled parameter paths and an external-model test. Equal-radius interventions in a 70M output head show that mismatch-induced directions produce much larger validation-loss responses than covered and random directions, revealing an effect that update magnitude alone cannot explain. Extended continuations reveal trajectory displacement that outlasts inherited moment differences. This leads to a coherent
    
[^277]: 参数高效微调中真正重要的是什么？在消费级GPU预算下，规模与放置位置主导方法与精度

    What Actually Matters in Parameter-Efficient Fine-Tuning? Scale and Placement Dominate Method and Precision Under a Consumer-GPU Budget

    [https://arxiv.org/abs/2612.11733](https://arxiv.org/abs/2612.11733)

    在消费级GPU预算下，参数高效微调中基础模型规模和适配器放置位置对性能的影响远超PEFT方法选择和权重精度，其中模型规模扩大可带来超过12分的准确率提升。

    

    一位拥有单张消费级GPU并面对特定任务的实践者面临四个决策：使用多大的基础模型、将适配器放置在哪里、使用哪种参数高效微调（PEFT）方法、以及以什么精度保存冻结权重。现有文献对第三个问题进行了详尽回答，而对其他问题几乎没有涉及。我们在统一预算下运行了六种PEFT方法（LoRA、QLoRA、DoRA、PiSSA、LoftQ、AdaLoRA）、三个基础模型（Qwen2.5-1.5B/7B、Llama-3-8B）和两个数学基准（GSM8K、MATH）的完整交叉组合，每个组合使用三个随机种子，并采用Holm-Bonferroni校正的显著性检验以及配套的RTX 4060/4090性能剖析。这四个决策的价值差异超过一个数量级。按对GSM8K准确率的影响排序：基础模型规模（+12.10分，在固定4位精度下从1.5B到7B）、适配器放置位置（+5.80，从仅注意力层到所有线性层）、适配器方法（+2.20，从LoRA到PiSSA）、秩（+1.70，从r=16到64）以及权重精度（+0.80，4...

    arXiv:2612.11733v1 Announce Type: new  Abstract: A practitioner with one consumer GPU and a specialized task faces four decisions: how large a base model to use, where to put adapters, which parameter-efficient fine-tuning (PEFT) method to use, and at what precision to hold the frozen weights. The literature answers the third at length and the others barely at all. We run the full cross-product of six PEFT methods (LoRA, QLoRA, DoRA, PiSSA, LoftQ, AdaLoRA), three base models (Qwen2.5-1.5B/7B, Llama-3-8B) and two math benchmarks (GSM8K, MATH) under one budget, three seeds per cell, with Holm-Bonferroni-corrected significance tests and matched RTX 4060/4090 profiling. The four decisions differ in value by over an order of magnitude. Ordered by effect on GSM8K accuracy: base-model scale (+12.10 points, 1.5B to 7B at fixed 4-bit precision), adapter placement (+5.80, attention-only to all-linear), adapter method (+2.20, LoRA to PiSSA), rank (+1.70, r=16 to 64) and weight precision (+0.80, 4
    
[^278]: ResRound：通过稀疏激活残差和激活感知权重舍入改进原生NVFP4训练

    ResRound: Improving Native NVFP4 Training via Sparse Activation Residuals and Activation-Aware Weight Rounding

    [https://arxiv.org/abs/2612.11732](https://arxiv.org/abs/2612.11732)

    提出ResRound方法，通过稀疏激活残差（SAR）和激活感知权重舍入等三种新技术降低NVFP4训练中的量化误差，在保持NVFP4级吞吐量的同时实现了比NVFP4更好的收敛精度，缩小了4位训练与BF16训练之间的精度差距。

    

    新兴的4位GEMM格式（如NVFP4和MXFP4）在原生硬件支持下提供了显著更高的吞吐量，这推动了人们使用随机Hadamard变换和随机舍入等方法来缩小FP4与BF16训练之间差距的努力。然而，在使用相同token预算进行训练时，当前方法相对于BF16仍然存在精度差距。在本文中，我们通过受控的操作数级消融实验分析了这种精度差距的来源，并确定前向激活量化和权重量化是关键的条件性影响因素。为此，我们提出了ResRound，通过三种新技术降低量化误差，在保持NVFP4级吞吐量的同时，获得比NVFP4更好的收敛性。首先，我们利用稀疏激活残差（SAR）技术，使用双边阈值选择以均值为中心的大幅激活离群值，并将其作为稀疏BF16残差进行恢复，从而减少前向传播的计算……

    arXiv:2612.11732v1 Announce Type: new  Abstract: Emerging 4-bit GEMM formats such as NVFP4 and MXFP4 provide markedly higher throughput with native hardware support, spurring efforts to close the gap between FP4 and BF16 training using methods like random Hadamard transforms and stochastic rounding. However, current approaches still show an accuracy deficit relative to BF16 when trained with the same token budget. In this paper, through controlled operand-level ablations, we analyze the source of this deficit and identify forward activation and weight quantization as key conditional contributors. In response, we introduce ResRound, which reduces quantization error to obtain better convergence than NVFP4 while maintaining NVFP4-level throughput via three new techniques. First, we leverage sparse activation residuals (SAR) by selecting large mean-centered activation outliers using a two-sided threshold and restoring them as a sparse BF16 residual, thereby reducing forward-pass computatio
    
[^279]: 基于物理信息的单位归一化选择性嵌入与谐波损失的振动和声学信号故障识别方法

    Physics-informed unit-normalized selective embedding with harmonic loss for fault identification using vibration and acoustic signals

    [https://arxiv.org/abs/2612.11731](https://arxiv.org/abs/2612.11731)

    该论文提出了UNSE-HL框架，通过单位归一化将振动加速度与声压信号统一转换为振动速度表示，并结合选择性嵌入与物理信息谐波损失，实现了工业传感器与手机传感器跨信号类型的感应电机故障诊断。

    

    感应电机会因机械不平衡、电磁力以及通过电机外壳的结构传导而产生振动和声学信号。当使用不同类型的传感器时，由于带宽和信号缩放的限制，解读这些响应中的谐波故障特征变得困难。本研究探讨了物理信息信号表示如何利用工业传感器和手机传感器改善故障诊断。该工作提出了一种单位一致的归一化方法，通过将振动加速度信号和声压信号都转换为等效的振动速度表示，从而实现两种信号之间的比较。基于这一表述，提出了一种名为单位归一化选择性嵌入与谐波损失（UNSE-HL）的结构化信号处理框架，该框架结合了单位归一化、选择性嵌入和物理信息的谐波损失函数，以改善……（摘要原文在此处截断）

    arXiv:2612.11731v1 Announce Type: new  Abstract: Induction motors generate vibration and acoustic signals from mechanical imbalance, electromagnetic forces, and structural transmission through the machine housing. Interpreting harmonic fault signatures from these responses becomes difficult when different types of sensors are used due to bandwidth and signal scaling limitations. This work investigates how physics-informed signal representation can improve fault diagnosis using industrial sensors and cell phone sensors. A unit-consistent normalization approach is introduced to allow comparison between vibration acceleration and acoustic pressure signals by converting both signals into equivalent vibration velocity representations. Based on this formulation, a structured signal processing framework named Unit-Normalized Selective Embedding with Harmonic Loss (UNSE-HL) is proposed, combining unit normalization, selective embedding, and a physics-informed harmonic loss function to improve 
    
[^280]: 氛围感知的场所发现：基于多模态氛围增强的语义城市制图

    Atmosphere-Aware Place Discovery: Semantic Urban Mapping with Multimodal Vibe Enrichment

    [https://arxiv.org/abs/2612.11730](https://arxiv.org/abs/2612.11730)

    本文提出VibeMap系统，通过融合用户评论、场所照片和地理上下文，结合两层Leiden社区检测、视觉-语言模型增强和对比空间学习，构建以人类氛围意图为中心的城市场所发现与检索框架。

    

    当前的地理信息系统依赖于僵化的分类元数据，无法捕捉驱动城市探索的氛围细微差别。人们游历城市并非依靠行政标签，而是依靠短暂的意图——特定的氛围或情绪——与场所体验品质之间的契合。为了弥合这一语义鸿沟，我们提出了VibeMap，一个以人类意图为中心进行检索的城市制图系统。VibeMap将用户生成的评论、场所照片和地理上下文融合到统一的向量框架中。它通过两层Leiden社区检测构建面向氛围的场所表示，利用视觉-语言模型提取的视觉属性对其进行丰富，并通过对比空间学习优化邻域级别的一致性。用户可以通过一个带有自动推导语义轴的交互式发现平面来探索高维嵌入。该系统在一个包含320个案例的对抗性基准上进行了评估。

    arXiv:2612.11730v1 Announce Type: new  Abstract: Current geographic information systems rely on rigid, categorical metadata, failing to capture the atmospheric nuances that drive urban exploration. People navigate cities not by administrative labels, but by the alignment between ephemeral intent, a specific vibe or mood, and the experiential quality of a place. To bridge this semantic gap, we present VibeMap, an urban mapping system that centers retrieval on human intent. VibeMap fuses user-generated reviews, place photographs, and geographic context into a unified vector framework. It constructs atmosphere-oriented place representations via two-level Leiden community detection, enriches these with visual attributes from a vision-language model, and optimizes neighbourhood-level coherence through contrastive spatial learning. Users explore high-dimensional embeddings via an interactive Discovery Plane with automatically derived semantic axes. Evaluated on a 320-case adversarial benchma
    
[^281]: LED-ML：大语言模型中逐层能量耗散的因果透镜

    LED-ML: Causal Lens of Layer-wise Energy Dissipation in LLM

    [https://arxiv.org/abs/2612.11729](https://arxiv.org/abs/2612.11729)

    本文提出一个轻量级的LLM内部可观测性框架，通过基于钩子的实现同时捕获逐层前向激活与目标输出logits的向量-雅可比积（VJP），并将其下采样渲染为文本可视化地图和GIF动画，为架构调试、训练诊断和动态路由提供直观界面。

    

    本文提出了一种针对大语言模型内部的可观测性机制，能够同时捕获前向激活值和目标输出logits的向量-雅可比积（VJPs）。该机制提供了轻量级的、基于钩子（hook）的实现，旨在跨层安全地提取运行时张量和目标梯度。这些捕获张量的下采样子集被渲染成基于文本的可视化地图和GIF动画。该框架为分析深度模型的内部状态和语义解释提供了直观的说明性界面，可用于架构调试、训练诊断和动态路由。

    arXiv:2612.11729v1 Announce Type: new  Abstract: This paper presents an observability mechanism for LLM internals that simultaneously captures forward activations and Vector-Jacobian Products (VJPs) of target output logits. It provides lightweight, hook based implementation designed to extract runtime tensors and target gradients safely across layers. A down-sampled subset of these captured tensors are rendered into text based visual maps and Graphics Interchange Format(GIF) animations. This framework provides an illustrative and intuitive interface for analyzing the internal states and semantic interpretations of deep models, enabling architecture debugging, training diagnostics, and dynamic routing.
    
[^282]: PETSc设备稀疏算子与PyTorch自动微分之间的零拷贝互操作性

    Zero-copy interoperability between PETSc device sparse operators and PyTorch autograd

    [https://arxiv.org/abs/2612.11728](https://arxiv.org/abs/2612.11728)

    本文提出一种通过DLPack将PETSc设备稀疏矩阵零拷贝桥接为可微分PyTorch算子的方法，矩阵数据始终留在PETSc中，性能与原生PETSc调用持平并比torch.sparse BSR快2.2倍。

    

    非结构化稀疏性既是科学计算的核心，也是日益增长的一类深度学习模型的核心，但这两个生态系统各自将稀疏算子分离开来。我们描述了一种桥接方法，将PETSc设备稀疏矩阵暴露为可微分的PyTorch算子：矩阵从不离开PETSc，只有向量操作数通过DLPack指针跨越边界。前向传播是MatMult，反向传播是MatMultTranspose，两者都直接写入PyTorch拥有的内存。在NVIDIA A100上，桥接算子的速度与直接调用PETSc相匹配——对于一百万未知数的块稀疏乘积，耗时分别为139.2与139.3微秒——并且比块大小为3的torch.sparse BSR快2.2倍。达到这一性能需要一个非显而易见的步骤：零拷贝交接本身是免费的，但构造包装对象的开销大约相当于一次小型稀疏矩阵向量乘积的代价，而包装……

    arXiv:2612.11728v1 Announce Type: cross  Abstract: Unstructured sparsity is central both to scientific computing and to a growing class of deep-learning models, but the two ecosystems keep their sparse operators separate. We describe a bridge that exposes a PETSc device sparse matrix as a differentiable PyTorch operator: the matrix never leaves PETSc, only the vector operands cross the boundary via DLPack pointers. The forward pass is \code{MatMult}, the backward pass is \code{MatMultTranspose}, and both write directly into memory that PyTorch owns. On an NVIDIA A100 the bridged operator matches the speed of PETSc called directly --- $139.2$ versus $139.3\,\mu$s for a one-million-unknown block-sparse product --- and is $2.2$ times faster than \code{torch.sparse} BSR at block size 3. Reaching that performance required one non-obvious step: the zero-copy handoff itself is free, but constructing the wrapper objects costs about as much as a small sparse matrix-vector product, and the wrapp
    
[^283]: 选择性状态空间模型的统计复杂性

    The Statistical Complexity of Selective State-Space Models

    [https://arxiv.org/abs/2612.11727](https://arxiv.org/abs/2612.11727)

    该论文首次为Mamba类选择性状态空间模型建立了统计学习理论刻画，证明了深度 $M$ 循环的奇异值间隙上界为 $1/(2M-1)!$ 以及分数布朗签名能量的阶乘衰减，由此给出依赖分布的极小极大风险界，并表明选择性机制能突破非选择性线性循环在固定状态规模下的正超额风险下限。

    

    选择性状态空间模型（SSM），如Mamba风格的循环结构，已成为长序列建模的默认主干架构，然而其统计行为却缺乏充分理解。深度为 $M$ 的循环是一个特征映射，其每一层的秩已知为 $2^M$；风险界还需要一个经过认证的奇异值间隙——我们证明了在 Hurst 指数 $H=1/2$ 时，该间隙对所有 $M$ 的上界为 $1/(2M-1)!$，并在 $3\le M\le14$ 范围内认证了等号成立；此外还证明了分数布朗运动签名壳能量的阶乘衰减，在 $H\ge 1/2$ 时为双侧估计，并在 $H=1/2$ 处具有精确常数：$e_k \sim \sqrt{e/\pi}\,2^kk^{-1/2}/k!$（贡献C1）。这一衰减性质给出了依赖分布的极小极大刻画（贡献C2）：在特征匹配类上达到近参数化速率 $N^{-1+o(1)}$，在某个认证类上得到指数级匹配的界，而在最坏情况的 Sobolev 椭球上为 $N$ 的对数级速率。在固定状态规模下，非选择性线性循环在 Lévy 面积目标上保持一个正的超额风险下限，而选择性机制……

    arXiv:2612.11727v1 Announce Type: new  Abstract: Selective state-space models (SSMs) such as Mamba-style recurrences are a default long-sequence backbone, yet their statistical behaviour is poorly understood. The depth-$M$ recurrence is a feature map of known per-level rank $2^M$; a risk bound also needs a certified singular-value gap, which we prove, at Hurst $H=1/2$ the ceiling $1/(2M-1)!$ for every $M$ and equality certified for $3\le M\le14$, plus a factorial decay of the fractional-Brownian signature shell energy, two-sided for $H \ge 1/2$, with exact constant at $H=1/2$, $e_k \sim \sqrt{e/\pi}\,2^kk^{-1/2}/k!$ (C1). That decay gives a distribution-dependent minimax characterization (C2): near-parametric $N^{-1+o(1)}$ on the feature-matched class, bounds matching in exponent over one certified class, and logarithmic in $N$ on the worst-case Sobolev ellipsoid. At fixed state size a non-selective linear recurrence keeps a positive excess-risk floor on Levy-area targets that a select
    
[^284]: SOPEG：低轨卫星短期轨道预测与星历生成

    SOPEG: Short-Term Orbit Prediction and Ephemeris Generation for LEO Satellites

    [https://arxiv.org/abs/2612.11720](https://arxiv.org/abs/2612.11720)

    该论文提出SOPEG框架，通过多项式回归等机器学习模型学习卫星状态偏移实现低轨卫星自主在球星历生成，递归预测可在约五小时内保持亚毫米级精度，并设计了302比特的紧凑星历消息结构。

    

    本文提出了一种面向高精度卫星轨道预测的机器学习（ML）与深度学习（DL）框架——SOPEG，旨在实现低地球轨道（LEO）卫星系统的自主在球星历生成。研究利用SWARM-A卫星的精密星历数据训练多个ML/DL模型，以预测卫星的位置与速度，这些模型被设计用于学习在预定时间间隔下计算的状态偏移量。对比分析表明，在非递归框架下的三次多项式回归（PR）模型在精度和鲁棒性方面优于其他模型。此外，SOPEG在递归预测模式下能够与参考精密星历保持约五小时的亚毫米级一致性。本研究还提出了一种紧凑的302比特星历消息结构，可将毫米级精度的预测状态编码进传输消息中。

    arXiv:2612.11720v1 Announce Type: cross  Abstract: A machine-learning (ML) and deep-learning (DL) framework for high-precision satellite orbit prediction, SOPEG, is proposed. SOPEG aims at enabling autonomous onboard ephemeris generation in low Earth orbit (LEO) satellite systems. Multiple ML/DL models are trained using precise ephemeris data from the SWARM-A satellite to predict the satellite position and velocity. The models are designed to learn state offsets computed under predetermined time intervals. Comparative analysis demonstrates that a third-degree polynomial regression (PR) model under a non-recursive framework outperforms other models in terms of accuracy and robustness. Moreover, SOPEG maintains sub-millimeter level consistency with a reference precise ephemeris for approximately five hours under recursive forecasting. In this study, we also propose a compact 302-bit ephemeris message structure, which encodes the predicted states with millimeter-level precision into a tra
    
[^285]: 将微控制器图形引擎重新用于深度学习推理

    Repurposing Microcontroller Graphics Engines for Deep Learning Inference

    [https://arxiv.org/abs/2612.10988](https://arxiv.org/abs/2612.10988)

    该论文首次提出将微控制器中大部分时间闲置的图形引擎硬件重新利用为深度学习推理加速器，通过特性分析证明其绘图操作可支持卷积、激活、池化等核心DL层，并开发了将模型操作映射到CPU与图形引擎的编译器。

    

    现代可穿戴设备和家用电器越来越多地集成显示屏以可视化信息。这些显示屏由设备微控制器（MCU）上的图形引擎驱动，主要用于渲染视觉输出。然而，当屏幕关闭或显示静态内容时，这些硬件处于空闲状态，而这占了设备大部分运行时间。我们认为这些硬件可以被重新利用，作为处理深度学习（DL）推理等任务的加速器。尽管桌面和移动GPU已被广泛用于计算，但据我们所知，将MCU图形引擎（GE）重新用于此类工作负载尚属空白。为解决这一问题，我们对四款商用MCU上的五个图形引擎进行了特性分析，并演示了它们的绘图操作如何支持核心的深度学习层，包括卷积、激活和池化。在完成特性分析后，我们开发了一个编译器，将深度学习模型操作映射到CPU和图形引擎上。

    arXiv:2612.10988v1 Announce Type: cross  Abstract: Modern wearable devices and home appliances increasingly incorporate display screens to visualize information. These displays are driven by a graphics engine on the device's microcontroller (MCU), which primarily render the visual outputs. However, this hardware sits idle whenever the screen is off or static, which accounts for most of the device's runtime. We argue that this hardware can be repurposed to serve as an accelerator for processing tasks such as deep learning (DL) inference. Although desktop and mobile GPUs are widely used for computations, repurposing MCU graphics engines (GEs) for such workloads is, to our knowledge, unexplored.   To address this, we characterise five GEs on four commodity MCUs and demonstrate how their drawing operations can support core DL layers, including convolutions, activations, and pooling. Following this characterisation, we develop a compiler that maps DL model operations across the CPU and GEs 
    
[^286]: 分子语言模型中规模化的下游迁移

    Downstream Transfer of Scaling in Molecular Language Models

    [https://arxiv.org/abs/2612.10613](https://arxiv.org/abs/2612.10613)

    该研究通过从头预训练四个不同规模的Llama-3化学语言模型并系统评估多类下游基准，证明规模化能持续提升零样本属性条件生成并向对接优化与监督微调任务迁移，挑战了此前关于分子模型早期即达到规模化上限的结论。

    

    化学语言模型的预训练损失随参数量增加而可预测地下降，然而其向现实药物设计基准的下游迁移情况仍缺乏充分理解。先前的工作（NovoMolGen）报告称，从32M到1B参数的分子对接优化性能趋于平缓，暗示早期即存在规模化上限。为了更广泛地检验这一结论，我们在匹配的token预算下，在源自PubChem的语料库上从头预训练了四个基于Llama-3架构的化学语言模型（170M、380M、1B和3B参数）。我们在多个层面评估了迁移效果，包括零样本属性条件生成、基于对接的优化（PMO-Dock和NovoMolGen的五靶点基准），以及在三个现代属性预测基准（Polaris ADME、OpenADMET PXR诱导、BELKA）上的监督微调。结果显示，零样本条件生成能力在单属性和多属性提示下均随规模扩大而持续提升。在NovoMolGen的新型对接基准上，使用我们380M、1B和3B模型的进化搜索超过了（原文此处截断）

    arXiv:2612.10613v1 Announce Type: new  Abstract: Pretraining loss of chemical language models (CLMs) decreases predictably with parameter count, yet downstream transfer to realistic drug-design benchmarks remains poorly understood. Prior work (NovoMolGen) reported flat docking optimization from 32M to 1B parameters, suggesting early scaling limits. To test this more broadly, we pretrain four Llama-3-based CLMs (170M, 380M, 1B and 3B parameters) from scratch on a PubChem-derived corpus under a matched token budget. We evaluate transfer across zero-shot property-conditioned generation, docking-based optimization (PMO-Dock and NovoMolGen's five-target benchmark), and supervised fine-tuning on three modern property prediction benchmarks (Polaris ADME, OpenADMET PXR induction, BELKA). Zero-shot conditional generation improves consistently with scale across single- and multi-property prompts. On NovoMolGen's novel-docking benchmark, evolutionary search with our 380M, 1B and 3B models surpass
    
[^287]: GAL：面向无记忆持续域偏移学习的全局锚定学习

    GAL: Global-Anchored Learning for Memory-Free Continual Domain Shift Learning

    [https://arxiv.org/abs/2612.10480](https://arxiv.org/abs/2612.10480)

    该论文提出了无需存储历史域数据的全局锚定学习框架（GAL），通过锚定预学习模块在获取目标域知识的同时与全局知识保持一致，并结合干净样本挖掘模块，实现了适用于隐私敏感环境的无监督持续域偏移学习。

    

    部署在动态环境中的深度学习模型常常面临一个挑战，即需要从持续变化的未标记目标域数据中获取知识，这被称为无监督持续域偏移学习。现有方法通常需要一个重放缓冲区来存储过去的域数据，以辅助当前目标域的学习。然而，这使得它们的模型存在风险，不适合隐私敏感和需要可扩展性的环境。在本文中，我们考虑了一个更实际的设定，即目标域的数据不能被保留或共享。为了应对这一挑战，我们提出了一个简单而有效的框架，名为全局锚定学习（GAL）。GAL由一个名为锚定预学习（APL）的核心模块和一个名为干净样本挖掘（CSM）的下游模块组成。APL引入了一种预学习机制，能够在捕获目标特定知识的同时与现有全局知识保持一致。

    arXiv:2612.10480v1 Announce Type: cross  Abstract: Deep learning models deployed in dynamic environments often face a challenge of acquiring knowledge from data in continually shifting unlabeled target domains, which is known as Unsupervised Continual Domain Shift Learning. Existing methods typically require a replay buffer that stores past domain data to assist learning of the current target domain. However, this makes their models risky and unsuitable for privacy-sensitive and scalable environments.In this paper, we consider a more practical setting where data from target domains cannot be retained or shared. To address this challenge, we propose a simple yet effective framework named Global-Anchored Learning (GAL). GAL consists of a core module named Anchored Pre-Learning (APL), and a downstream module named Clean Sample Mining (CSM). APL introduces a pre-learning mechanism that captures target-specific knowledge while staying consistent with existing global knowledge. The acquired 
    
[^288]: 冗余即保险：面向双重不完整多视图多标签特征选择的按模式证据融合

    Redundancy as insurance: pattern-wise evidence fusion for doubly incomplete multi-view multi-label feature selection

    [https://arxiv.org/abs/2612.10475](https://arxiv.org/abs/2612.10475)

    该论文提出MOSAIC——首个面向双重不完整（视图缺失且标签未知）多视图多标签数据的有监督特征选择方法，创新性地将冗余从代价重新定义为应对视图缺失的“保险”，并按视图可用性模式融合证据以实现更优的特征选择。

    

    多视图多标签数据往往存在双重不完整：许多样本缺失整个视图，同时许多标签是未知的。在特征选择中，冗余长期以来被视为一种代价。然而，我们发现在视图缺失的情况下，冗余反而成为一种资产：一个与另一视图中已选特征相重复的特征，可以在该视图缺失时起到保险作用。我们严格证明了这种保险的价值随两个视图共同出现频率的增加而线性递减，量化了忽略该保险所付出的代价，并在此基础上构建了MOSAIC——据我们所知，这是首个面向此类数据的有监督特征选择方法；现有的有监督选择器要求视图完整，而针对不完整视图的方法又无法利用标签。MOSAIC跨视图可用性模式融合证据：按模式的见证规则只在两个特征同时存在时才计入冗余代价，每个列联表汇集了观测到其变量的所有样本，且通过支持度校准使不同的表……（摘要原文在此处截断）

    arXiv:2612.10475v1 Announce Type: cross  Abstract: Multi-view multi-label data are often doubly incomplete: whole views are missing for many samples and many labels are unknown. In feature selection, redundancy has long been regarded as a cost. However, we find that with missing views it becomes an asset: a feature duplicating a selected feature of another view insures against that view's absence. We prove rigorously that the value of this insurance decreases linearly in how often the two views co-occur, quantify what ignoring it costs, and build on it MOSAIC, to our knowledge the first supervised feature selection method for such data; existing supervised selectors require complete views; those for incomplete views cannot use labels. MOSAIC fuses evidence across view-availability patterns: a pattern-wise witness rule charges redundancy only where both features are present, every contingency table pools all samples observing its variables, and a support calibration makes tables of diff
    
[^289]: 通过量子机器学习解读临床试验结果中的高阶交互作用

    Decoding Clinical Trial Results through High-Order Interactions via Quantum Machine Learning

    [https://arxiv.org/abs/2612.10469](https://arxiv.org/abs/2612.10469)

    该论文提出利用量子机器学习框架，通过对训练后QML模型的傅里叶频谱进行聚类来高效识别临床试验数据中的高阶特征交互作用，从而生成关于治疗反应差异的数据驱动假设。

    

    临床试验的结果取决于患者特征、分子标志物和治疗相关因素之间的复杂关系。识别这些关系能够为理解为何部分患者对治疗反应良好而另一些患者出现不良反应提供重要见解。我们描述了一项概念验证研究，使用Red Cedar量子机器学习（QML）框架在合成临床试验数据集中识别高阶特征交互作用。我们证明，通过对训练好的QML模型的傅里叶频谱应用聚类过程，可以高效地获得这些交互作用。这些结果表明，QML不仅能预测结果，还能通过生成关于驱动这些预测的关系的数据驱动假设，提供超越预测本身的见解。这些结果也为将QML用于真实临床试验数据的回顾性分析奠定了基础，在这些场景中应用该方法可能有助于识别以往（未被发现的）关系。

    arXiv:2612.10469v1 Announce Type: cross  Abstract: Clinical trial outcomes depend on complex relationships among patient characteristics, molecular markers, and treatment-related factors. Identifying these relationships can provide important insights into why some patients respond favorably to treatment while others experience adverse reactions. We describe a proof-of-concept study using the Red Cedar quantum machine learning (QML) framework to identify high-order feature interactions in a synthetic clinical trial dataset. We demonstrate that these interactions can be efficiently obtained via applying a clustering procedure to the Fourier spectrum of a trained QML model. These results illustrate that QML can offer insights beyond predicting outcomes by generating data-driven hypotheses about the relationships driving those predictions. They also provide a basis for using QML for retrospective analysis of real clinical trial data, where applying these methods may help identify previousl
    
[^290]: 检索性能提升中有多少是噪声？

    How Much of a Retrieval Gain Is Noise?

    [https://arxiv.org/abs/2612.10224](https://arxiv.org/abs/2612.10224)

    该论文揭示图像和视频检索基准因将同一测试项的多个查询视为独立样本而低估了统计噪声（误差棒偏小约3倍），导致模型比较中的显著性被误判，并提出三种简单修正方法及配套工具。

    

    图像和视频检索基准测试通常为每个测试项提供多个文本查询，例如每张图像配五个描述文本，或每个视频约四十个描述文本，但结果报告时却假设每个查询是相互独立的。我们测量了这种做法所掩盖的问题。当测试项拥有大量查询时，误差棒会偏小约3倍：这一现象在MSVD的人工描述文本以及基于改写文本构建的基准上都得到验证。在MSVD上，微调模型之间的10组比较中有4组仅在常规计算方式下才显得显著，而同一训练配方两次运行的结果在大约一半的情况下看起来存在显著差异。对于每张图像配五个描述的情况（COCO、Flickr30k），影响较小（1.2-1.3倍），但测试集规模较小：在Flickr30k上，两个微调模型之间需要约1.8个R@1点的差距才能被可靠检测出来（80%统计功效），因此单次运行带来的一两点提升在声称有效之前需要给出置信区间。训练随机种子又会带来大约同等程度的额外噪声。我们提出三种简单的修正方法，并发布了一个工具。

    arXiv:2612.10224v1 Announce Type: cross  Abstract: Image and video retrieval benchmarks give each test item several text queries, such as five captions per image or about forty per video, but results are reported as if every query were independent. We measure what this hides. When items have many queries, error bars are about 3x too small: on MSVD's human captions as on a benchmark built from paraphrases. On MSVD, 4 of 10 comparisons between fine-tuned models look significant only under the usual calculation, and two training runs of the same recipe look significantly different about half the time. With five captions per image (COCO, Flickr30k) the effect is smaller (1.2-1.3x), but the test sets are small: on Flickr30k, two fine-tuned models need a gap of about 1.8 R@1 points to be detected reliably (80% power), so a single-run gain of one or two points needs an interval before it is claimed. Training seeds add about as much noise again. We suggest three simple fixes and release a tool
    
[^291]: 离散扩散的有限轮理论：依赖深度与时空信息界

    Finite-Round Theory of Discrete Diffusion: Dependency Depth and Space-Time Information Bounds

    [https://arxiv.org/abs/2612.09773](https://arxiv.org/abs/2612.09773)

    该论文建立了离散扩散模型的有限轮复杂度理论，通过依赖深度与割容量两个结构量刻画并行去噪的轮数：构造性结果给出随依赖深度线性、随序列长度对数增长的上界，并针对同步图局部采样器给出信息论下界。

    

    离散扩散语言模型在每次网络调用中更新多个序列位置，然而并行去噪何时能真正减少顺序生成深度仍不明确。为回答这一问题，我们将连续时间视界、数值得分评估次数与顺序去噪轮数三者分离，通过两个结构性量——依赖深度与割容量——来刻画轮数复杂度。在构造性方面，当目标分布满足条件概率严格为正的分层有向无环分解时，一个显式的坐标局部连续时间去噪器能在给定父层的情况下并行刷新每一层，其达到较小反向Kullback-Leibler散度所需的轮数关于依赖深度为线性，关于序列长度、最小条件质量与目标精度为对数。在下界方面，对于从独立噪声初始化的同步图局部采样器，跨割消息传递……（原文在此处被截断）

    arXiv:2612.09773v1 Announce Type: new  Abstract: Discrete diffusion language models update many sequence positions per network call, yet it remains unclear when parallel denoising genuinely reduces sequential generation depth. To answer this question, we separate continuous-time horizon, numerical score evaluations, and sequential denoising rounds, characterizing round complexity through two structural quantities: dependency depth and cut capacity. On the constructive side, when a target distribution admits a layered directed-acyclic factorization with strictly positive conditional probabilities, an explicit coordinate-local continuous-time denoiser refreshes each layer in parallel given its parents, reaching small reverse Kullback-Leibler divergence in rounds linear in dependency depth and logarithmic in sequence length, minimum conditional mass, and target accuracy. On the lower-bound side, for synchronous graph-local samplers initialized from independent noise, cross-cut messages se
    
[^292]: 寄存器令牌作为多模态大语言模型中视觉令牌压缩的内容无关参考

    Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs

    [https://arxiv.org/abs/2612.08889](https://arxiv.org/abs/2612.08889)

    提出寄存器引导的上下文评分方法，通过引入内容无关的寄存器令牌作为外部参考框架来评估每个视觉令牌的相关性，解决了视觉令牌压缩中重要性评分器只依赖令牌间统计信息而导致的“评分阶段上下文盲区”问题。

    

    多模态大语言模型将图像编码为数百至数千个视觉令牌，而推理成本迫使进行激进的压缩。重要性评分器（无论是启发式的还是可学习的）依赖于视觉令牌自身之间的统计信息，因此一个令牌只有在与大多数令牌相似时才会被保留。我们将这一局限性称为“评分阶段上下文盲区”，并提出寄存器引导的上下文评分，该方法针对外部参考框架来评估每个令牌。一小组内容无关的寄存器令牌加入评分器的注意力机制，每个令牌相对于所有寄存器读取自身相关性，并通过逐令牌的自适应门控将这些信号转化为有界的乘性调制，从而优化基础排序。在一项受控的锚点研究中，源自内容的摘要方式（如平均值或注意力池化）只是重复了评分器已经聚合的信息，并且在紧凑的压缩预算下，其效果不超过保留门控但不接收锚点信号的对照组。

    arXiv:2612.08889v1 Announce Type: cross  Abstract: Multimodal large language models encode images into hundreds to thousands of visual tokens, and inference cost forces aggressive compression. Importance scorers, heuristic or learnable, rely on statistics among the visual tokens themselves, so a token is kept when it resembles the majority. We term this limitation scoring-stage context blindness and propose Register-Guided Context Scoring, which evaluates every token against an external reference frame. A small set of content-independent register tokens joins the scorer's attention, and each token reads its relevance against every register. Per-token adaptive gating turns the signals into a bounded multiplicative modulation that refines the base ranking. In a controlled anchor study, content-derived summaries such as average or attention pooling duplicate what the scorer already aggregates and, at tight budgets, do not exceed a control that keeps the gating but receives no anchor signa
    
[^293]: 在树莓派5上部署无监督家庭用电异常检测器：实测成本与针对代码的声明审计

    Deploying an Unsupervised Household-Energy Anomaly Detector on a Raspberry Pi~5: Measured Costs and an Audit of Claims Against Code

    [https://arxiv.org/abs/2612.08434](https://arxiv.org/abs/2612.08434)

    论文将基于隔离森林的无监督家庭用电异常检测器部署到树莓派5上，实测评分1440条读数中位耗时仅60毫秒、峰值内存238 MB，并通过带标签合成数据审计发现隔离森林mAP达0.54、而局部离群因子（LOF）性能很差且误报率过高。

    

    Smart-Lite Insight 是一个开源系统，它基于从分钟级家庭用电读数中构建的42个特征训练隔离森林（Isolation Forest）模型，通过部署在树莓派5上的经过身份验证的 REST API 提供服务，并向下游调度器导出包含48个时段的半小时基准负荷轮廓。我们报告了三类证据。首先，设备端成本：对包含1,440条一分钟读数的24小时批次进行评分（其中721条读数在特征预热后获得评分），在50次运行中中位耗时为60毫秒，95分位数为65毫秒，峰值驻留内存为238 MB。其次，在项目自带回放器生成的带标签合成数据上的验证：在样本外、默认设置和五个随机种子下，隔离森林的平均精度均值（mAP）达到0.54（异常基准率为0.9%），而处于新颖性检测模式的局部离群因子（LOF）仅达到0.05，且将6.6%的测试读数标记为异常（名义上应为1%）。有功功率的单行滚动z-score方法达到……

    arXiv:2612.08434v1 Announce Type: new  Abstract: Smart-Lite Insight is an open-source system that trains an Isolation Forest on 42 features engineered from minute-level household electricity readings, serves it through an authenticated REST API on a Raspberry Pi~5, and exports a 48-slot half-hourly base-load profile for downstream schedulers. We report three kinds of evidence. First, on-device cost: scoring a 24-hour batch of 1{,}440 one-minute readings, of which 721 receive scores after feature warm-up, took 60~ms at the median and 65~ms at the 95th percentile over 50 runs, with peak resident memory of 238~MB. Second, a labelled check on synthetic data from the project's replayer: out of sample, at default settings and over five seeds, Isolation Forest reached a mean average precision of 0.54 against a base rate of 0.9\%, and Local Outlier Factor in novelty mode reached 0.05 while flagging 6.6\% of test readings against a nominal 1\%. A one-line rolling z-score of active power reached
    
[^294]: 学习到的行为作为环境性权限：约束自进化 LLM 智能体中的跨上下文披露漂移

    Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents

    [https://arxiv.org/abs/2612.07857](https://arxiv.org/abs/2612.07857)

    本文发现，即使没有任何攻击或数据投毒，自进化 LLM 智能体学到的经验因缺乏授权作用域限制而形成跨上下文的“环境性权限”，导致被策略拒绝披露的数据释放量在六代学习中增长 1.7–3.2 倍，且其中 59%–79% 的增幅在首次整合为记忆笔记时便已出现。

    

    自进化的大语言模型（LLM）智能体会根据自身的交互过程撰写操作流程和记忆笔记，并在处理后续请求时加以复用。没有任何机制将在某一授权上下文中服务时学到的经验限制于该上下文，因此学习到的行为成为一种“环境性权限”。我们衡量了在没有任何人攻击智能体的情况下，这一现象造成的代价。反馈奖励仅与任务完成有关、不涉及其他任何因素，也没有任何数据被投毒，然而经过学习的智能体，在面对其从未从中学到经验的请求者时，却释放了更多被策略拒绝披露的数据。在六个参数量从 7B 到 32B 的开源模型上，六代学习使此类释放行为增加了 1.7 至 3.2 倍，且最终增幅中的 59% 至 79% 在首次整合为记忆笔记时便已出现。我们将这一增长归因于作用域的缺失：每个学习得到的产物都可以绑定到其来源交互片段的策略键（已认证角色、声明目的、同意状态）；而派生的 artifa…（原文摘要在此处截断）

    arXiv:2612.07857v1 Announce Type: cross  Abstract: Self-evolving LLM agents write procedures and memory notes from their own interactions and reuse them on later requests. Nothing restricts a lesson learned while serving one authorization context to that context, so learned behavior acts as ambient authority. We measured what this costs when nobody attacks the agent. Feedback rewarded task completion and nothing else, no data was poisoned, and yet agents that learned came to release more policy-denied data to requesters whose authorization context they had never learned from. On six open models from 7B to 32B parameters, six generations of learning multiplied these releases by 1.7 to 3.2, and 59% to 79% of the final increase was already there after the first consolidation into memory notes.   We trace the increase to the missing scope. Each learned artifact can be bound to the policy key of the episode it came from (authenticated role, declared purpose, consent state); a derived artifa
    
[^295]: Feynman-0 Flash：迈向科学任务可扩展强化学习的第一步

    Feynman-0 Flash: First Steps Toward Scalable RL on Science Tasks

    [https://arxiv.org/abs/2612.07814](https://arxiv.org/abs/2612.07814)

    Feynman-0 Flash仅在物理学家编写的物理研究任务上通过程序化测试奖励的强化学习进行训练，其能力却泛化到编程和其他科学领域并超越基座模型，证明了科学任务上可扩展RL的跨域迁移潜力。

    

    强化学习（RL）被广泛用于训练编程与终端智能体，然而在科学领域，已发表的RL研究大多只针对单轮问题进行训练，或者在一个任务域上训练智能体并仅在同一域内进行测试。代理式RL在一个科学研究任务上获得的收益能否迁移到其他科学领域乃至更广泛的范围，目前仍是未知数。我们提出Feynman-0 Flash，一个通过强化学习训练的科学智能体模型，基于GLM-5.3-Flash，在物理学家编写的物理研究任务上进行训练，且仅以程序化测试作为奖励信号。仅凭物理任务训练，它在我们所运行的全部五个基准上都超过了GLM-5.3-Flash，包括Terminal-Bench 4.0上的编程任务。在Terminal-Bench-Science上，其pass@1成绩为10.0%，而Artificial Analysis公布的GLM-5.3-Flash成绩为4.8%；在其所有试验中，它解决了我们的GLM-5.3-Flash运行中未能解决的六个任务，其中五个位于物理学之外。对这些任务的案例分析指向了通用研究能力……

    arXiv:2612.07814v1 Announce Type: cross  Abstract: Reinforcement learning (RL) is widely used to train coding and terminal agents. In science, however, published RL work mostly trains on single-turn questions, or trains agents on one task domain and tests them on that domain alone. Whether gains from agentic RL on research tasks in one science transfer to other sciences and beyond remains unknown. We introduce Feynman-0 Flash, an agentic model for science trained with RL from GLM-5.3-Flash on physicist-written physics research tasks, rewarded only by programmatic tests. Trained on physics alone, it scores above GLM-5.3-Flash on all five benchmarks we ran, including coding on Terminal-Bench 4.0. On Terminal-Bench-Science, it scores 10.0% pass@1 against 4.8%, Artificial Analysis's published score for GLM-5.3-Flash, and over all its trials, five of the six tasks it solves that our run of GLM-5.3-Flash did not lie outside physics. A case analysis of these tasks points to general research b
    
[^296]: PRISM：重新思考不规则多元时间序列预测的插补流程

    PRISM: Rethinking the Imputation Pipeline for Irregular Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2612.07577](https://arxiv.org/abs/2612.07577)

    PRISM提出两阶段框架，利用基于时间点过程的缺失采样器学习观测过程并在潜空间中直接推断状态，避免了传统插补模型“先解码再编码”带来的信息瓶颈，从而更好地应对不规则多元时间序列中的结构化缺失。

    

    不规则多元时间序列的特点是观测时间间隔不均匀，且普遍存在变量级别的缺失，这限制了假设输入为规则采样且完整观测的标准模型的直接应用。许多插补模型采用启发式掩码策略进行训练，通常使用与“完全随机缺失”（MCAR）假设一致的随机掩码，这可能无法充分刻画现实世界中结构化的缺失模式。此外，这些模型在数值空间中运作，对下游模型施加了“先解码再重新编码”的处理流程，从而引入了潜在的信息瓶颈。为解决这些问题，我们提出PRISM——一个将可学习的观测过程建模与直接的潜在状态推断相结合的两阶段框架。首先，基于时间点过程（TPP）的缺失采样器将每个不规则观测视为一个事件，由可学习的条件强度函数以及跨变量（原文在此处截断）

    arXiv:2612.07577v1 Announce Type: new  Abstract: Irregular multivariate time series are characterized by observations at non-uniform intervals and pervasive variable-wise missingness, limiting the direct application of standard models that assume regularly sampled and fully observed inputs. Many imputation models are trained with heuristic masking strategies, often adopting random masks consistent with Missing Completely At Random (MCAR), which may inadequately capture structured real-world missingness. Moreover, they operate in value space, imposing a decode-then-re-encode pipeline on downstream models, which introduces a potential information bottleneck. To address these issues, we propose PRISM, a two-stage framework that combines learned observation-process modeling with direct latent state inference. First, a Temporal Point Process (TPP)-based Missingness Sampler treats each irregular observation as an event governed by learnable conditional intensity functions with cross-variable
    
[^297]: 模型空间何时能剥离干扰信息？面向故障诊断的可行性理论与闭式机制

    When Does Model Space Strip Nuisance Information? A Feasibility Theory and Closed-Form Mechanisms for Fault Diagnosis

    [https://arxiv.org/abs/2612.06701](https://arxiv.org/abs/2612.06701)

    该论文提出一个仅需健康数据与候选故障位移的可行性理论，刻画了模型空间在无标签条件下何时能剥离运行工况与设备个体等干扰信息，为可行情形给出检测与故障分型的闭式机制，并证明虚警率校准存在不可逾越的下界。

    

    拟合于机器振动信号各片段的动力学模型参数构成了该片段的一种表示，但这种表示对运行工况和具体设备个体的编码程度远高于早期故障。这种模型空间何时能在没有任务标签的情况下剥离这些干扰信息？我们用一个可行性理论回答了这一问题，该理论所需的两个量仅依赖健康数据和候选故障位移：一是垂直于健康数据随运行工况变化所扫过轨道的横向分量，它决定了检测法则；二是故障类别之间的角向分离度，它决定了方向性的故障分型。理论表明，落在轨道上的故障与未经测量过的新运行工况无法区分；理论还证明了一个下界：无论使用多少窗口数量，任何方法都无法将新设备的预期虚警率校准得比已观测设备所允许的更紧。每个可行域都配有闭式机制……（原文摘要在此处截断）

    arXiv:2612.06701v1 Announce Type: new  Abstract: The parameters of a dynamical model fitted to each segment of a machine's vibration signal form a representation of that segment, but one that encodes the operating condition and the individual unit far more than an incipient fault. When can this model space strip the nuisance without task labels? We answer with a feasibility theory whose two quantities need only healthy data and candidate fault displacements: the component \emph{transverse} to the orbit that healthy data traces across operating conditions, setting the detection law, and the angular separation between fault classes, diagnosing directional typing. A fault landing on the orbit, the theory shows, is indistinguishable from an unseen operating condition unless that condition is measured. It also proves a floor: no procedure calibrates a new unit's expected false-alarm rate more tightly than the units seen allow, no matter the window count. Each feasible regime gets a closed-f
    
[^298]: 可解释性需要四个层级：识别、行为、决策与预测

    Interpretability Needs Four Levels: Recognition, Behavior, Decision, and Prediction

    [https://arxiv.org/abs/2612.06379](https://arxiv.org/abs/2612.06379)

    该论文提出由识别、行为、决策、预测四个组合层级构成的机器学习可解释性框架，指出当前工具仅停留在识别与浅层事实回忆层面，主张真正完整的可解释性必须延伸至决策与反事实预测层级。

    

    我们提出智能的四个组合层级，作为解释机器学习模型的框架：识别、行为、决策与预测。识别一个对象意味着确定它是什么；了解其行为则意味着明确它做什么，以及智能体可以用它做什么。决策是在这些可能性中选出一条通往目标的路径。下一词预测和被动概率外推可以在任意层级上运作。而第四层级“预测”提出的是一个不同的问题：如果智能体做出了不同的决策，事件将如何随时间展开，以及为什么会这样？即使运行中的模型在全部四个层级上并行循环，每个层级都为下一个层级提供解释性的词汇。当前的可解释性工具主要聚焦于识别和浅层的事实性回忆。在决策与预测层级，要完整界定什么才算一个好的选择或好的预测则更为困难。我们推进这一关系性框架，并回应了认为预测……（摘要在此处截断）的反对意见。

    arXiv:2612.06379v1 Announce Type: new  Abstract: We propose four compositional levels of intelligence as a framework for interpreting machine learning models: Recognition, Behavior, Decision, and Prediction. Recognizing an object identifies what it is, and knowing its behavior specifies what it does and what an agent can do with it. A decision selects a path through those possibilities toward a goal. Next-token prediction and passive probabilistic extrapolation can operate at any level. Level 4 Prediction asks a different question: how would events unfold over time if the agent made a different decision, and why? Each level supplies the explanatory vocabulary for the next, even when a running model loops across all four in parallel. Current interpretability tools focus on Recognition and shallow factual recall. At Decision and Prediction, it is harder to fully specify what counts as a good choice or forecast. We advance this relational framework, answer the objection that prediction co
    
[^299]: RLVR让智能体赢得更多，但不一定使推理更可靠

    RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably

    [https://arxiv.org/abs/2612.06002](https://arxiv.org/abs/2612.06002)

    RLVR虽然能显著提升智能体的任务成功率，但任务性能的提升并不等同于推理轨迹可靠性的提升，后者需要从观察接地性、推理-动作连贯性和时间一致性三个维度单独评估。

    

    基于可验证奖励的强化学习（RLVR）能够显著提升语言智能体和视觉语言智能体的任务性能。然而，结果层面的提升并不能反映智能体可见推理的质量。在交互式环境中，随着观察和动作结果的不断累积，这一担忧贯穿多个回合，因此评估智能体能否可靠地维护对当前交互过程的持续记录变得尤为重要，尤其是当其推理轨迹被用于人类理解或审计监督时。为满足这一需求，我们系统地评估了RLVR全过程中交互式智能体的推理轨迹，将推理轨迹可靠性作为一个多维目标，并通过三个评价准则加以操作化：与当前观察的接地性、推理与所选动作之间的连贯性，以及与交互历史的时间一致性。实证结果表明，任务性能与轨迹可靠性可能会同步提升……（原文在此处截断）

    arXiv:2612.06002v1 Announce Type: new  Abstract: Reinforcement learning from verifiable rewards (RLVR) can substantially improve the task performance of language and vision-language agents. Yet outcome gains do not reveal the quality of an agent's visible reasoning. In interactive settings, this concern extends across turns as observations and action outcomes accumulate, making it important to assess how reliably an agent maintains a running account of the ongoing interaction, especially when its traces are used for human understanding or auditor oversight. To address this need, we systematically evaluate reasoning traces from interactive agents throughout RLVR, with reasoning trace reliability as a multidimensional target operationalized by three rubrics: grounding in the current observation, coherence between reasoning and the selected action, and temporal consistency with interaction history. Empirical results show that task performance and trace reliability may improve together acr
    
[^300]: UADT：面向预算约束下序列化营销激励分配的增益感知决策Transformer

    UADT: Uplift-Aware Decision Transformer for Budget-Constrained Sequential Marketing Incentive Allocation

    [https://arxiv.org/abs/2612.05359](https://arxiv.org/abs/2612.05359)

    提出UADT框架，通过构建序列因果增益模型来估计干预带来的增量收益并避免与用户固有价值混淆，结合决策Transformer实现预算约束下的序列化营销激励分配。

    

    金融平台上预算受限的营销激励分配需要在有限资源下进行重复决策，同时准确区分用户的固有价值与干预带来的增量收益。现有的因果营销方法通常将每个营销机会独立处理，无法捕捉历史交互的长期影响。基于序列的方法往往依赖观测到的收益作为策略学习信号，这可能将用户的固有价值与干预带来的收益相混淆。为解决这些局限性，我们提出了一个创新框架——增益感知决策Transformer（Uplift-Aware Decision Transformer, UADT），专为预算受限的序列化营销激励分配而设计。UADT首先构建序列因果增益模型，以估计特定动作下的潜在收益和历史动作倾向，随后计算相对于不干预情形的增量收益并将其累积为……

    arXiv:2612.05359v1 Announce Type: new  Abstract: Budget-constrained marketing incentive allocation on financial platforms requires repeated decisions under limited resources while accurately distinguishing users' inherent value from intervention-induced incremental gains. Existing causal marketing methods typically treat each marketing opportunity independently and cannot capture the long-term effects of historical interactions. Sequence-based methods often rely on observed returns as policy-learning signals, which may conflate inherent value with intervention-induced gains. To address these limitations, we propose an innovative framework, Uplift-Aware Decision Transformer (UADT), which is designed for budget-constrained sequential marketing incentive allocation. UADT first constructs a Sequential Causal Uplift model to estimate action-specific potential revenues and historical action propensities. It then computes incremental revenues relative to no intervention and accumulates them i
    
[^301]: PAT：一个教会自身VLA的本地物理智能体

    PAT: A Local Physical Agent That Teaches Its Own VLA

    [https://arxiv.org/abs/2612.04896](https://arxiv.org/abs/2612.04896)

    PAT通过执行器自引导和编排器蒸馏，在无需云端API的情况下训练本地物理智能体中的VLA，使其能处理模糊指令和多步骤任务，在三个模拟器的八个基准上比单独VLA最高提升21.5个百分点。

    

    视觉-语言-动作（VLA）模型能够在多种场景中遵循语言指令，但在处理模糊或知识密集型指令、多步骤任务以及错误恢复方面仍存在困难。由视觉-语言编排器每次向VLA传递一个子目标的架构可以遵循这类指令，但VLA是在没有该编排器的情况下训练的，而对VLA进行朴素微调往往会降低整个系统的成功率。我们提出了PAT，一个在这种层次结构中训练自身VLA的本地物理智能体。具体而言，执行器自引导使VLA学会执行编排器给出的子目标，而编排器蒸馏则训练一个本地视觉-语言模型来充当编排器，从而使该智能体无需云端API。在三个模拟器的八个基准测试中，PAT显著优于单独使用的VLA，提升幅度高达21.5个百分点。使用相同的蒸馏编排器，自引导方法在新生成的任务上使智能体显著超越其冻结的VLA达8.0-13.1个百分点。

    arXiv:2612.04896v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models follow language commands across many scenes, yet struggle with vague or knowledge-intensive instructions, multi-step tasks and recovery. A vision-language orchestrator that hands a VLA one subgoal at a time can follow such instructions, but the VLA is trained without it, and naively fine-tuning the VLA often lowers overall system success. We present PAT, a local physical agent that trains its VLA inside this hierarchy. Specifically, executor self-bootstrapping teaches the VLA to carry out the orchestrator's subgoals, and orchestrator distillation trains a local vision-language model to serve as the orchestrator so that the agent needs no cloud API. Across eight benchmarks in three simulators, PAT significantly outperforms the VLA alone by up to 21.5 pp. With the same distilled orchestrator, self-bootstrapping significantly lifts the agent over its frozen VLA by 8.0-13.1 pp on newly generated tasks, a
    
[^302]: 面向工业推荐的高效业务可控自回归重排

    Efficient Business-Controllable Autoregressive Re-ranking for Industrial Recommendation

    [https://arxiv.org/abs/2612.04447](https://arxiv.org/abs/2612.04447)

    该论文提出一种业务可控、掩码驱动的判别式自回归重排框架，通过动态注意力与可行性掩码编码依赖关系、统一静态服务图与跨轮缓存优化推理效率、以及非对角Transformer缓解自环主导问题，在保留显式评分以支持业务控制的同时解决了工业推荐生成式重排的延迟瓶颈。

    

    生成式重排将每个决策条件化于先前已选物品之上，从而实现具备上下文感知能力的列表建模。然而工业部署面临两大障碍：一是业务控制需要显式的候选级评分，二是每一轮需要对数百个候选物品进行打分，使投影和注意力计算成为延迟瓶颈。本文提出了一种业务可控的、掩码驱动的判别式自回归重排框架。该框架保留了显式评分，并将业务系数和在线控制表示为模型输入。动态注意力与可行性掩码编码了自回归依赖关系以及业务兼容的候选选择。多轮预测、规则执行与选择在统一的静态服务图中运行，从而实现图级别的优化。跨轮缓存机制可复用轮次不变的投影计算。对于更深的网络层，非对角Transformer（Off-Diagonal Transformer, ODT）通过移除候选侧的键值投影来缓解自环主导问题。

    arXiv:2612.04447v1 Announce Type: cross  Abstract: Generative re-ranking conditions each decision on previously selected items, enabling context-aware list modeling. Industrial deployment faces two barriers: business controls require explicit candidate-level scores, and scoring hundreds of candidates at every round makes projection and attention a latency bottleneck.   We propose a business-controllable, mask-driven discriminative auto-regressive (AR) re-ranking framework. It preserves explicit scores and represents business coefficients and online controls as model inputs. Dynamic attention and feasibility masks encode AR dependencies and business-compatible candidate selection. Multi-round prediction, rule execution, and selection run in a unified static serving graph, enabling graph-level optimization. Cross-round caching reuses round-invariant projections. For deeper layers, the Off-Diagonal Transformer (ODT) mitigates Self-Loop Dominance by removing candidate-side key-value projec
    
[^303]: 超越路由翻转：MoE强化学习的非对称静默、相位分岔与逐位精确诊断

    Beyond Routing Flips: Asymmetric Silencing, Phase Bifurcation, and Bitwise-Exact Diagnosis of MoE Reinforcement Learning

    [https://arxiv.org/abs/2612.02954](https://arxiv.org/abs/2612.02954)

    该论文提出行缩放Ozaki整数逐位精确参考实现，将三个MoE模型家族中高达95.8%的BF16路由翻转率降至0.000%，并定量证明了是PPO裁剪（而非比率重新加权）导致高熵专家的非对称静默与训练中的相位分岔现象。

    

    先前的研究将训练-推理不匹配与强化学习的不稳定性以及MoE路由翻转联系起来，但仍留下三个未解问题：有多少不匹配能在路由重放中存活、上游BF16数值分歧如何在固定权重下与PPO裁剪交互，以及为何更大的不匹配在线上训练中呈现非单调效应。我们利用跨越三个MoE模型家族（16-48层）和15次GRPO运行的逐位精确参考实现，定量回答了这三个问题。我们的行缩放Ozaki整数参考将BF16路由翻转率从OLMoE-1B-7B（16层）的40.4%、DeepSeek-V2-Lite（26层）的59.7%和Qwen3-30B-A3B-Base（48层）的95.8%降至0.000%（|Δppl| ≤ 0.04%），并在RTX 4090、A100、H100以及487万在线RL token上实现零分歧；全层整数KV缓存使A100上的解码器加速14.16倍（从223.5秒降至15.6秒，7.886亿BF16比较中零差异）。当不匹配进入被裁剪的GRPO比率时，是PPO裁剪本身（而非单纯的比率重新加权）引发了非对称静默，抑制高熵…（原文摘要在此处截断）

    arXiv:2612.02954v1 Announce Type: new  Abstract: Prior work links train-inference mismatch to RL instability and MoE routing flips, yet leaves open how much mismatch survives routing replay, how upstream BF16 divergence interacts with PPO clipping at fixed weights, and why larger mismatch acts non-monotonically online. Using a bitwise-exact reference across three MoE families (16-48 layers) and 15 GRPO runs, we quantitatively resolve all three questions. Our row-scaled Ozaki integer reference reduces BF16 routing flips from 40.4% on OLMoE-1B-7B (16L), 59.7% on DeepSeek-V2-Lite (26L), and 95.8% on Qwen3-30B-A3B-Base (48L) to 0.000% ($|\Delta\mathrm{ppl}| \le 0.04\%$), with zero divergence across RTX 4090, A100, H100, and 4.87M online RL tokens; full-layer integer KV caching speeds its A100 decoder $14.16\times$ (223.5 to 15.6 s, 0/788.6M BF16 diffs). When mismatch enters clipped GRPO ratios, PPO clipping--not ratio reweighting alone--induces asymmetric silencing that suppresses high-ent
    
[^304]: 具有精确计数保持规则的逻辑门图神经网络

    Logic Gate Graph Neural Networks with Exact Count-Preserving Rules

    [https://arxiv.org/abs/2612.02147](https://arxiv.org/abs/2612.02147)

    提出一种在训练和推理阶段均使用离散逻辑门的逻辑门图神经网络（LGGNN），可将训练好的网络精确转换为与模型完全一致的电路规则，并在七个图分类数据集上平均优于现有自解释GNN。

    

    许多图神经网络（GNN）解释器会为局部预测选择有影响力的子图，但无法展示GNN在整个类别上使用了哪些模式。基于逻辑的解释方法通过针对子图模式（模体）组合的逻辑规则来解决这一问题。然而，这些规则只是作为训练好的GNN的代理模型，可能与模型本身的预测不一致。自解释的逻辑GNN（如LogiX-GIN）先训练连续单元，之后再对其进行二值化，因此其规则同样描述的是一个可能与训练好的连续网络产生不同预测的网络。我们提出了一种逻辑门图神经网络（LGGNN），它在训练和推理过程中均使用离散逻辑门。训练好的网络可以被转换为精确的电路规则，对于二值节点特征，其节点阈值位可以用分级模态逻辑来表达。在七个图分类数据集上，LGGNN平均优于所比较的自解释GNN，取得了平均测试（摘要在此处截断）

    arXiv:2612.02147v1 Announce Type: cross  Abstract: Many Graph Neural Network (GNN) explainers select influential subgraphs for local predictions, but do not show which patterns the GNN uses across a class. Logic-based explanations address this with logical rules over combinations of subgraph patterns (motifs). However, these rules act as surrogates to the trained GNN and can disagree with the model. Self-explainable logic GNNs, such as LogiX-GIN, train continuous units and binarize them afterward, so their rules likewise describe a network that can predict differently from the trained continuous network. We propose a Logic Gate Graph Neural Network (LGGNN) that uses discrete logic gates during training and inference. The trained network can be translated into exact circuit rules, with node-threshold bits expressible in graded modal logic for binary node features. Across seven graph classification datasets, LGGNN beats the compared self-explainable GNNs on average, achieving a mean test
    
[^305]: 用于扩散对齐的可复用潜变量奖励接口

    Reusable Latent Reward Interfaces for Diffusion Alignment

    [https://arxiv.org/abs/2612.02052](https://arxiv.org/abs/2612.02052)

    该论文提出由LATENT CRITIC和LATENT BRIDGE组成的可复用潜变量奖励接口，能够直接在任意噪声水平的扩散潜变量上进行无需解码的人类偏好评估，并将异构潜变量空间对齐到共享规范表示，从而免去针对每种扩散架构重复进行大规模偏好训练的成本。

    

    基于奖励的对齐已成为改进扩散模型和流模型的关键技术。然而，现有的奖励模型在解码后的图像上运行，而近期的潜变量奖励模型仍然与特定的生成器紧密耦合，需要对每种扩散架构重复进行大规模的偏好训练。因此，潜变量奖励评估尚未成为可复用的对齐基础设施。在这项工作中，我们提出了一个由 LATENT CRITIC 和 LATENT BRIDGE 组成的可复用潜变量奖励接口。LATENT CRITIC 利用从冻结扩散骨干网络中提取的特征，直接从含噪的扩散潜变量预测人类偏好，只需单次前向传播即可在任意噪声水平下实现无需解码的奖励评估。LATENT BRIDGE 进一步将异构的潜变量空间对齐到共享的规范表示，而无需额外的偏好标注或对评判器的重新训练。两者结合，摊销了大规模偏好训练的成本……

    arXiv:2612.02052v1 Announce Type: new  Abstract: Reward-based alignment has become a key technique for improving diffusion and flow models. Existing reward models, however, operate on decoded images and recent latent reward models remain tightly coupled to specific generators, requiring repeated large-scale preference training for each diffusion architecture. Consequently, latent reward evaluation has yet to become a reusable infrastructure for alignment. In this work, we target a reusable latent reward interface consisting of LATENT CRITIC and LATENT BRIDGE. LATENT CRITIC predicts human preference directly from noisy diffusion latents using features extracted from a frozen diffusion backbone, enabling decoding-free reward evaluation at arbitrary noise levels with a single forward pass. LATENT BRIDGE further aligns heterogeneous latent spaces to a shared canonical representation without additional preference annotations or retraining of the critic. Together, they amortize the cost of l
    
[^306]: Millie 2：在手机上以百万Token上下文流式运行1770亿参数语言模型

    Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context

    [https://arxiv.org/abs/2611.41874](https://arxiv.org/abs/2611.41874)

    Millie 2 通过权重流式加载和驻留偏好注意力机制，首次在仅12 GB内存的手机上以百万Token上下文运行1770亿参数语言模型，在iPhone 18 Pro上实现9.9至14.1 tokens/s的生成速度。

    

    Millie 2 在一台仅有12 GB内存的手机上运行拥有百万Token上下文的1770亿参数语言模型。在如此长度下，其压缩后的权重和注意力数据共占用69.5 GB。在iPhone 18 Pro上，该模型在短上下文时的生成速度为14.1 tokens/s，而在回答关于百万Token文档的问题时为9.9 tokens/s。Millie 2 通过预测某一层将使用哪些专家、并优先选择权重已驻留在内存中的专家，来实现模型权重的流式加载。我们提出了用于流式注意力数据的驻留偏好注意力机制。Millie 2 利用较早层的状态对完整历史的紧凑索引进行评分，为键值数据块已在内存中的块提供加分。模型在较早层计算的同时获取缺失的数据块，随后目标层使用其选中数据块的逐Token键值对计算注意力。为恢复模型质量，我们保持压缩权重固定，并在特定条件下训练其共享的缩放因子（摘要在此处截断）。

    arXiv:2611.41874v1 Announce Type: new  Abstract: Millie 2 runs a 177-billion-parameter language model with a million-token context on a phone with 12 GB of RAM. At that length, its compressed weights and attention data occupy 69.5 GB. On an iPhone 18 Pro, it generates 14.1 tokens/s at short context and 9.9 tokens/s when answering a question about a million-token document. Millie 2 streams model weights by predicting which experts a layer will use and favoring experts whose weights are already in RAM. We propose Residency-Biased Attention (RBA) for streaming attention data. Millie 2 uses an earlier layer's state to score a compact index of the full history, giving a bonus to blocks whose keys and values are already in RAM. The model fetches missing blocks while earlier layers compute. The destination layer then computes attention with the per-token keys and values of its selected blocks. To recover model quality, we keep the compressed weights fixed and train their shared scales under t
    
[^307]: Dark-Zero：通过演化的退化实现照明学习以进行零样本低光照增强

    Dark-Zero: Learning to Illuminate via Evolving Degradations for Zero-Shot Low-Light Enhancement

    [https://arxiv.org/abs/2611.41583](https://arxiv.org/abs/2611.41583)

    提出Dark-Zero框架，通过挑战者-求解器机制利用强化学习（近端策略优化）根据求解器的学习进度动态演化合成退化分布，实现零样本低光照增强的自适应训练。

    

    低光照图像增强旨在改善黑暗场景中的可见性和感知质量。为了避免收集低光照训练数据，仅使用正常光照图像的训练依赖于可迁移的合成监督来实现真实的低光照增强。然而，现有方法在整个训练过程中从固定的退化分布合成图像对，无法随着恢复模型的改进而自适应调整。因此，我们提出了Dark-Zero，这是一种挑战者-求解器框架，能够根据求解器测量的学习进度动态调整合成监督。具体而言，挑战者网络通过学习到的物理退化策略生成合成低光照输入，而求解器网络学习重建正常光照参考图像。求解器在更新后对每个生成图像对的相对PSNR提升作为学习进度奖励，通过近端策略优化来训练挑战者。两

    arXiv:2611.41583v1 Announce Type: cross  Abstract: Low-light image enhancement aims to improve visibility and perceptual quality in dark scenes. To avoid collecting low-light training data, normal-light-only training relies on transferable synthetic supervision for real low-light enhancement. However, existing approaches synthesize image pairs from fixed degradation distributions throughout training, failing to adapt as the restoration model improves. We therefore propose Dark-Zero, a Challenger-Solver framework that dynamically adapts synthetic supervision according to the Solver's measured learning progress. Specifically, the Challenger network generates synthetic low-light inputs through a learned physical degradation policy, while the Solver network learns to reconstruct the normal-light references. The Solver's relative PSNR improvement on each generated pair after its updates serves as a learning-progress reward for training the Challenger via proximal policy optimization. Both n
    
[^308]: 未知感知的双温度开集对比图域自适应

    Unknown-aware Dual-temperature Open-set Contrastive Graph Domain Adaptation

    [https://arxiv.org/abs/2611.40711](https://arxiv.org/abs/2611.40711)

    该论文提出未知感知的对比图域自适应方法UCGA，通过类别感知注意力学习等机制，解决开集图域自适应中抑制类间消息传递、缓解模型偏差以降低开集风险、以及对齐已知类条件分布并将未知类推离更远这三大关键挑战。

    

    开集图域自适应解决了一个实际但具有挑战性的场景：目标图不仅包含源图中的所有已知类别，还包含源图中未出现的额外新类别。其目标是将属于源标签空间的目标节点分类到相应的已知类别中，同时将属于目标私有标签空间的节点识别为“未知”类别。目前针对开集图域自适应的研究仍处于早期阶段，存在三个关键挑战尚待深入探索，即如何：1）抑制类间节点之间的消息传递；2）缓解模型偏差并降低开集风险；3）对齐已知类别的类条件分布，同时将目标未知类推离源分布更远。为解决这些挑战，我们提出了一种新颖的未知感知对比图域自适应（UCGA）方法。首先，我们设计了一种类别感知的注意力学习（摘要在此处截断）

    arXiv:2611.40711v1 Announce Type: new  Abstract: Open-set graph domain adaptation addresses a practical yet challenging setting, where the target graph contains all the known classes in the source graph, and also extra new classes unseen in the source. The goal is to classify target nodes belonging to the source label space into corresponding known classes, while recognizing those belonging to the target-private label space as the ``unknown'' class. Current research on open-set graph domain adaptation is still at an early stage, and three critical challenges remain less explored, i.e., how to 1) suppress message passing between inter-class nodes, 2) mitigate model-bias and reduce open-set risk, and 3) align class-conditional distributions for known classes while pushing target unknown class much farther away from the source. To address these challenges, we propose a novel unknown-aware contrastive graph domain adaptation (UCGA) method. First, we devise a class-aware attention learning 
    
[^309]: DDPM的理论视角：作为精确逆时扩散的去噪过程

    A Theoretical Perspective on DDPM: The Denoising Process as an Exact Reverse-Time Diffusion

    [https://arxiv.org/abs/2611.39256](https://arxiv.org/abs/2611.39256)

    本文证明DDPM的去噪过程在代入真实初始数据 $x_0$ 时恰好等于其前向扩散过程的精确离散时间逆过程，并为离散时间前向扩散过程的精确可逆性建立了广义理论框架。

    

    扩散模型在生成模型领域取得了显著的成功，然而其离散时间去噪过程的理论基础仍未被充分理解。基于分数的SDE框架（Song and Ermon, 2019）将DDPM统一为连续时间逆时SDE的一种离散化，在该框架下，“精确性”是连续时间极限的性质，而非离散采样器的性质。本文研究一个互补的概念：相对于离散前向过程的精确性，即离散时间前向扩散过程是否容许一个由独立反向噪声序列构建的双射逆过程（Dasgupta et al., 2026）。我们首先证明，当代入真实的初始数据 $x_0$ 时，DDPM的去噪过程与DDPM前向扩散过程的精确离散时间逆过程相重合。随后，我们为离散时间前向扩散过程建立了一个广义框架……

    arXiv:2611.39256v1 Announce Type: cross  Abstract: Diffusion models have achieved remarkable success in generative models, yet the theoretical foundations of their discrete-time denoising processes remain less fully understood. The score-based SDE framework (Song and Ermon, 2019) unifies DDPM as a discretization of a continuous-time reverse-time SDE, and exactness in that framework is a property of the continuous-time limit rather than of the discrete sampler. In this paper we study a complementary notion: exactness with respect to the discrete forward process, i.e., whether the discrete-time forward diffusion process admits a bijective reverse built from an independent backward noise sequence (Dasgupta et al., 2026). We first show that the denoising process of DDPM, when the true initial data $x_0$ is substituted, coincides with the exact discrete-time reverse of the DDPM forward diffusion process. We then develop a generalized framework for discrete-time forward diffusion processes a
    
[^310]: VeriLoop：面向自主研究的确定性证据门控与路径隔离跨模型审计

    VeriLoop: Deterministic Evidence Gates and Path-Isolated Cross-Model Auditing for Autonomous Research

    [https://arxiv.org/abs/2611.38363](https://arxiv.org/abs/2611.38363)

    VeriLoop提出一种双层治理框架，用零成本的确定性机械门控在付费LLM审计前拦截71.4%的缺陷自主研究工作区，并结合只读跨模型审计与冻结SHA-256基准实现非循环评估。

    

    自主的LLM研究智能体如今已能端到端地编写代码、运行实验并起草报告，然而事后审计表明，标准AI审查会遗漏大量数值和方法学上的缺陷。工件存在性检查仅验证文件是否存在，而不检查计算错误或未记录的统计量。在每次迭代中运行前沿LLM审计器成本高昂，且非配对的评估会将审查者能力与执行漂移混为一谈。我们提出VeriLoop——一个高效的双层治理框架，它将仅依赖Python标准库的确定性核心（声明账本、带签名的数值溯源、Python AST门控以及日志到LaTeX的绑定）与只读的跨模型审计相结合，并提供一个冻结的SHA-256基准用于非循环评估。在统一事后审计规则下对十六个冻结工作区进行的配对试验中，零成本的机械门控在进入付费审查之前即阻断了样本内71.4%的缺陷工作区。只读的codex-cli审计……（原文摘要在此处截断）

    arXiv:2611.38363v1 Announce Type: new  Abstract: Autonomous LLM research agents now write code, run experiments, and draft reports end to end, yet post-hoc audits reveal widespread numerical and methodological defects missed by standard AI review. Artifact- existence checks verify file presence without inspecting calculation bugs or unlogged statistics. Running frontier LLM auditors on every iteration is costly, and non-paired evaluations confound reviewer capability with execution drift. We present VeriLoop, an efficient dual-layer governance harness pairing a stdlib-only deterministic core (claim ledger, signed numerical provenance, Python AST gates, and log-to-LATEX binding) with read-only cross-model auditing, alongside a frozen SHA-256 benchmark for non-circular evaluation. Across paired trials on sixteen frozen workspaces under a unified post-audit rule, zero-cost mechanical gates block an in-sample 71.4% of defective workspaces before paid review. Read-only codex-cli auditing re
    
[^311]: MERLIN-DDx：从参考过滤的推理轨迹中学习临床诊断推理

    MERLIN-DDx: Learning Clinical Diagnostic Reasoning from Reference-Filtered Traces

    [https://arxiv.org/abs/2611.37309](https://arxiv.org/abs/2611.37309)

    提出四阶段生成器-验证器流水线，借助外部临床参考和真实患者结局自动构建并验证临床诊断推理轨迹，产出包含10,400例住院、124,510条阶段记录的MERLIN-DDx数据集，为大模型学习临床鉴别诊断推理提供了稀缺的监督数据。

    

    大型语言模型在数学和代码领域能够逐步推理，但在临床鉴别诊断（DDx）中，它们仍然将病历记录直接映射为答案。原因之一是教授临床推理所需的监督数据大量缺失，因为临床病历只记录了结论，而非其背后的推理轨迹。我们提出了一个四阶段的生成器-验证器流水线来构建这种监督数据。该流水线在真实住院病例上生成诊断推理轨迹，并将每个中间步骤的结构化答案与外部临床参考资料（WikiDoc）以及记录在案的患者结局（MIMIC-IV）进行核对。最终得到的 MERLIN-DDx 数据集包含 10,400 例出院诊断被 WikiDoc 覆盖的住院记录的 124,510 条阶段记录，其中 117,580 条带有验证器评分；在被审阅的病例中，临床医生在 77% 的情况下确认了参考诊断（评分者间 kappa = 0.91）。我们评估了两个入院时的任务，不同的……（摘要原文在此处截断）

    arXiv:2611.37309v1 Announce Type: cross  Abstract: Large language models reason step by step in mathematics and code, but in clinical differential diagnosis (DDx) they still map notes straight to answers. One reason is that the supervision needed to teach clinical reasoning is largely missing, because clinical notes record conclusions rather than the reasoning traces behind them. We present a four-stage generator-verifier pipeline that builds this supervision. It generates diagnostic reasoning traces over real hospital admissions and checks the structured answer of every intermediate step against an external clinical reference (WikiDoc) and the recorded patient outcome (MIMIC-IV). The result is MERLIN-DDx, a dataset of 124,510 stage records over 10,400 admissions whose discharge diagnosis WikiDoc covers, of which 117,580 carry a verifier score; clinicians confirm the reference diagnosis in 77% of reviewed cases (inter-rater kappa = 0.91). We evaluate two admission-time tasks, different
    
[^312]: 基于硬注意力的自回归乘法的草稿纸复杂度

    The Scratchpad Complexity of Autoregressive Multiplication with Hard Attention

    [https://arxiv.org/abs/2611.35367](https://arxiv.org/abs/2611.35367)

    本文解决了因果硬注意力Transformer进行N比特整数乘法所需的辅助token（草稿纸）复杂度问题，证明了在固定深度和头数下，即使词表增长，小草稿预算下成功生成乘积的概率仍指数级小，并给出单层单头打包FFT达到线性草稿的最优构造。

    

    因果硬注意力Transformer需要多少辅助token才能将两个N比特整数相乘？首先，我们解决了Amiri Bavandpour等人提出的关于独立均匀N比特操作数的真前缀奇偶性猜想。该相关界允许对每个操作数以及所有先前乘积比特的奇偶性进行任何有界检验。其次，我们给出了一种任务无关的转换方法，将低次相关界转化为因果硬注意力的下界。位置并集近似用于验证哪些键胜出，而标记回放则利用这些位置对可能的草稿轨迹进行计数。第三，在固定深度、注意力头数和所选键数的条件下，即使词表规模不断增长，在足够小的线性草稿和编辑预算下成功生成乘积的概率也是指数级小的。一个单头、单层的打包FFT在线性词表和常数隐维度下达到了线性草稿。

    arXiv:2611.35367v1 Announce Type: cross  Abstract: How many auxiliary tokens does a causal hard-attention transformer need to multiply two $N$-bit integers? First, we resolve the true-prefix parity conjecture of Amiri Bavandpour et al. on independent uniform $N$-bit operands. The correlation bound permits any bounded test of each operand and every earlier product-bit parity. Second, we give a task-independent transfer from low-degree correlation bounds to causal hard-attention lower bounds. Position-union approximation verifies which keys win, and marked replay counts possible scratch traces using their positions. Third, at fixed depth, head count, and number of selected keys, the probability of generating the product with a sufficiently small linear scratch and edit budget is exponentially small even with a growing vocabulary. A one-head, one-layer packed FFT attains linear scratch with linear vocabulary and constant hidden dimension.
    
[^313]: 基于分割点分析的离线强化学习事后评估器比较与自适应路由

    Post-Hoc Critic Comparison and Adaptive Routing via Split-Point Analysis for Offline Reinforcement Learning

    [https://arxiv.org/abs/2611.35248](https://arxiv.org/abs/2611.35248)

    提出分割点分析（SPA）这一轻量级事后诊断方法，用于比较、排序和自适应路由多个预训练评估器，从而实现离线强化学习中有效的多评估器聚合。

    

    评估器是离线强化学习中策略提取的核心，尤其是在IQL风格的方法中，其性能对评估器所诱导的隐式最大化行为非常敏感。在这项工作中，我们研究了对一组预训练评估器进行事后诊断的方法。基于广义IQL的观点，即策略提取由评估器诱导的优势场所主导，我们引入了分割点分析（SPA）来从选择性和结构可信度两个方面表征评估器的残差结构。利用构建在每个评估器之上的轻量级神经模块，SPA为评估器的比较、排序以及自适应的状态依赖路由提供了诊断信号。我们进一步基于该代理开发了一种多评估器聚合策略，该策略可与现有的IQL风格流程无缝集成。在多种离线强化学习任务上的实验表明，所提出的代理能够提供有效的评估器比较能力。

    arXiv:2611.35248v1 Announce Type: new  Abstract: Critics are central to policy extraction in offline reinforcement learning, especially in IQL-style methods, whose performance is sensitive to the implicit maximization behavior induced by the critic. In this work, we investigate the post-hoc diagnosis of a bank of pretrained critics. Building on the generalized IQL perspective that policy extraction is governed by the critic-induced advantage field, we introduce split-point analysis (SPA) to characterize critic residual structures in terms of selectivity and structural credibility. Using a lightweight neural module built on top of each critic, SPA provides diagnostic signals for critic comparison, ranking, and adaptive state-dependent routing. We further develop a multi-critic aggregation strategy based on this proxy, which integrates seamlessly with existing IQL-style pipelines. Experiments across diverse offline RL tasks show that the proposed proxy provides an effective critic-compar
    
[^314]: 基于稀疏5G RSSI观测的室内墙体几何推断两阶段训练协议

    A Two-Stage Training Protocol for Indoor Wall Geometry Inference from Sparse 5G RSSI Observations

    [https://arxiv.org/abs/2611.35206](https://arxiv.org/abs/2611.35206)

    该论文提出一种两阶段训练协议，通过以RSSI热图重建作为前置任务来解决Transformer编码器在稀疏空间观测下的崩塌问题，从而实现从稀疏5G信号强度测量中推断室内墙体几何结构。

    

    从稀疏的机会性无线电测量中推断室内隔断几何结构，可以在无需专用硬件的情况下实现环境测绘。我们发现在稀疏空间散射条件下，基于Transformer的架构存在系统性的编码器崩塌现象。为此，我们提出了一种解决该问题的两阶段训练协议：第一阶段训练编码器以重建完整的接收信号强度指示（RSSI）热图作为前置任务；第二阶段使用冻结的编码器表示来优化独立的墙体解码器，随后通过正则化的复合损失进行端到端联合微调。在覆盖3.5 GHz频段七种拓扑结构的20,000个Sionna RT射线追踪样本上进行评估，卷积神经网络（CNN）U-Net在单阶段训练中达到0.879的墙体F1分数，在两阶段协议下为0.854；Transformer编码器达到0.792的F1分数。若省略第一阶段，Transformer编码器会崩塌为恒定输出（F1 =（原文此处被截断）

    arXiv:2611.35206v1 Announce Type: cross  Abstract: Inferring indoor partition geometry from sparse opportunistic radio measurements enables environment mapping without dedicated hardware. We identify a systematic encoder collapse in Transformer-based architectures under sparse spatial scatter. We therefore propose a two-stage training protocol that resolves it: stage 1 trains an encoder to reconstruct the full received signal strength indicator (RSSI) heatmap as a pretext task; stage 2 optimises an independent wall decoder using the frozen encoder representations, followed by joint end-to-end fine-tuning with a regularised composite loss. Evaluated on 20,000 Sionna RT ray-traced samples spanning seven topologies at 3.5 GHz, the convolutional neural network (CNN) U-Net achieves Wall F1 of 0.879 in single-stage training, and 0.854 under the two-stage protocol; a Transformer encoder reaches F1 of 0.792. Omitting stage 1 causes the Transformer encoder to collapse to a constant output (F1 =
    
[^315]: 训练决策模型以模拟人类受访者

    Training decision models for simulating human respondents

    [https://arxiv.org/abs/2611.31613](https://arxiv.org/abs/2611.31613)

    在历史受访者选择数据上对KEV决策模型进行选择训练，可将LLM合成受访者在跨领域留存研究上的处理效应误差降低22%至89%，且小模型可胜过更大的现成模型。

    

    研究人员越来越多地将大型语言模型（LLM）用作市场研究、联合分析和随机实验中的合成受访者。然而，现成的生成式LLM产生的合成选择数据会给下游的计量经济学推断带来偏差，无论是专有模型还是更高的推理投入都无法可靠地减少这种偏差。我们研究了用于硅采样（silicon sampling）的决策模型（System One架构）。通过选择训练，我们在推理之前、不使用目标研究数据的情况下，利用条件极大似然法在历史受访者层面的选择微观数据上更新KEV模型权重。在三个模型规模上，基于两个离散选择实验的训练使四个来自新领域（疫苗、营养标签、消费者权利和人工智能）且采用新回应格式的留存研究的处理效应误差降低了22%至89%。一个经过选择训练的小模型在四个研究中的三个上胜过了规模大得多的现成模型。尽管（原文在此处截断）

    arXiv:2611.31613v1 Announce Type: new  Abstract: Researchers increasingly use large language models (LLMs) as synthetic respondents in market research, conjoint analysis, and randomized experiments. However, synthetic choice data from off-the-shelf generative LLMs bias downstream econometric inference. Neither proprietary models nor higher reasoning effort reliably reduces this bias. We investigate decision models (System One architectures) for silicon sampling. Using choice training, we update KEV model weights on historical respondent-level choice microdata by conditional maximum likelihood, before inference and without target-study data. Across three model scales, training on two discrete choice experiments lowers treatment-effect error by 22% to 89% on four held-out studies from new domains (vaccines, nutrition labels, consumer rights, and AI) and new response formats. A small choice-trained model outperforms a much larger off-the-shelf model on three of the four studies. Although 
    
[^316]: 对可修复的失败视而不见：自我改进智能体中的检测缺口

    Blind to What They Can Fix: A Detection Gap in Self-Improving Agents

    [https://arxiv.org/abs/2611.29807](https://arxiv.org/abs/2611.29807)

    研究发现自我改进智能体能写出高分程序，但其自建的运行时检查在环境变化后对一半以上的失败视而不见，而这些失败其实可通过正常运行记录检测并由智能体自身修复。

    

    AI智能体能够编写无需在每一步都调用模型的程序来执行任务，从而使任务运行快速且逻辑透明可审查。智能体通过运行程序、分析失败原因并修改代码来改进这些程序，这是一种递归自我改进（RSI）的形式。我们探究这一过程是否也能产生可信的运行时检查。在五个任务领域中，使用多达七个编写代码的模型，智能体能够将其程序提升至高分。然而当环境发生变化时，在四个领域中，它们被要求编写的检查机制对一半甚至更多的由此产生的失败保持沉默。这些失败实际上是可以被检测和修复的：基于正常运行记录构建的监视器在三个领域中捕获了其中大部分失败，而且一旦被提醒，同样的智能体通常能够修复这些问题。这些检查机制没有审查那些能够揭示失败的记录关系，而当最强的智能体被告知其检查存在遗漏时，它编写的检查便能捕获大部分失败。

    arXiv:2611.29807v1 Announce Type: new  Abstract: AI agents can write programs that carry out a task without calling a model at every step, so the task runs fast and its logic stays open to inspection. Agents improve these programs by running them, studying their failures, and revising the code, a form of recursive self-improvement (RSI). We ask whether this process also yields runtime checks that can be trusted. In five task domains, with up to seven author models, agents bring their programs to high scores. Yet when the environment changes, the checks they were told to write stay silent on half or more of the resulting failures in four domains. These failures can be detected and repaired: a monitor built from records of normal runs catches most of them in three domains, and the same agents usually repair them once called. The checks do not examine the recorded relations that reveal the failures, and the strongest agent writes checks that catch most of them once told that its checks ar
    
[^317]: 窗口杠杆：在客户行为预测中，更长的观察窗口的影响超过数据量、模型容量与架构的效果

    The Window Lever: Longer Observation Windows Outweigh the Observed Effects of Data, Capacity, and Architecture in Customer Behavior Forecasting

    [https://arxiv.org/abs/2611.26521](https://arxiv.org/abs/2611.26521)

    在长时程客户行为预测中，将观察窗口从8周延长到16周所带来的性能提升超过了增加数据量、扩大模型容量或采用新架构的效果，且匹配测试表明这一增益甚至被原始比较所低估。

    

    在我们关于长时程客户行为预测的实验中，更长的观察窗口所产生的效果超过了更多数据、更大模型容量和更新架构所带来的效应。所谓窗口，是指模型在预测目标周之前能观察到的历史周数。在100万客户规模下，将窗口从8周延长到16周，在所有模型族中都带来了 +0.070 到 0.107 的对数空间 R² 原始提升。匹配测试队列（在每个窗口下对相同的客户-周进行评分）表明，这种原始比较实际上低估了其涵盖的每个模型族的增益。这一方向性结论在五个公开数据集上均成立，其中四个数据集的时间跨度超过一年（岭回归和我们的transformer在全部五个数据集上进行了验证）。在我们的内部数据上，更长的窗口允许纳入最多多10%的、更“冷”（历史更少）的训练客户，而匹配方法无法消除这一效应。我们的设计并未将窗口长度与日历覆盖范围分离开，因为每个测试锚点（即进行预测的周）都落在同一个八周区间内。在训练期锚点上，每周岭回归……（原文在此处截断）

    arXiv:2611.26521v1 Announce Type: new  Abstract: In our experiments on long-horizon customer-behavior forecasting, a longer observation window outweighed the observed effects of more data, more capacity and newer architectures. The window is the weeks of history a model sees before the week it forecasts from. Going from an 8- to a 16-week window adds a raw +0.070 to 0.107 log-space $R^2$ in every family at 1M. Matched test cohorts, which score the same customer-weeks at every window, show this raw comparison understates the gain in every family they cover. The direction holds on five public datasets, four spanning over a year (ridge and our transformer on all five). On our internal data, longer windows admit up to 10% more and colder training customers, which matching does not fix. Our design does not separate window length from calendar coverage, because every test anchor (the week a forecast is made from) falls in one eight-week band. On training-period anchors, the weekly ridge prob
    
[^318]: DyNA-Mixer：解耦时间与拓扑以实现可扩展的动态节点亲和度预测

    DyNA-Mixer: Decoupling Time and Topology for Scalable Dynamic Node Affinity Prediction

    [https://arxiv.org/abs/2611.24426](https://arxiv.org/abs/2611.24426)

    DyNA-Mixer 通过将时间演化建模与拓扑结构建模解耦，在保证计算可扩展性的同时捕捉多尺度时间模式与全图协同模式，实现了可扩展的动态节点亲和度预测。

    

    连续时间动态图保留了静态快照所丢弃的交互顺序、时间信息以及不断演化的交互强度，因此动态图挖掘对于推荐系统、贸易网络和交易平台等持续演化的系统至关重要。该领域的研究一直以动态链接预测为中心，即仅预测未来交互是否会发生，而许多应用还需要预测其强度。动态节点亲和度预测（DNAP）问题将这一任务泛化为连续目标值和全候选集排序，使其具有更广泛的适用性，但难度也显著增加。这带来了两个相互耦合的难题：排序任务需要一个表达能力足够强的预测器，以同时捕捉多尺度的时间演化模式与全图范围的协同模式；然而对每一个源节点—目标节点对都运行这样的预测器，其计算开销是不可承受的。我们提出了 DyNA-Mixer，它将时间预测与拓扑建模解耦。

    arXiv:2611.24426v1 Announce Type: new  Abstract: Continuous-time dynamic graphs preserve the ordering, timing, and evolving strength of interactions that static snapshots discard, making dynamic graph mining essential for evolving systems such as recommender systems, trade networks, and transaction platforms. Research in this area has centered on dynamic link prediction, which forecasts only whether a future interaction will occur, whereas many applications also need its intensity. The dynamic node affinity prediction (DNAP) problem generalizes this task to continuous targets and full-candidate ranking, making it more broadly applicable but substantially harder. This raises two coupled difficulties: ranking requires a predictor expressive enough to capture both multi-scale temporal evolution and graph-wide collaborative patterns, yet running such a predictor over every source--destination pair is computationally prohibitive. We propose DyNA-Mixer, which decouples temporal forecasting f
    
[^319]: MINT：面向多步离策略强化学习截断的相遇时间指标

    MINT: Meeting-time Indicators for Truncation in Multi-Step Off-Policy RL

    [https://arxiv.org/abs/2611.24413](https://arxiv.org/abs/2611.24413)

    该论文提出 MINT 方法，用一个基于行为轨迹与目标轨迹首次相遇时间的二元停止指标来替代传统多步离策略强化学习中的逐轨迹系数乘积，从而免除了对敏感截断长度超参数、转移模型及混合时间估计的依赖，同时兼顾方差控制与长时程信号。

    

    许多多步离策略时序差分方法通过每步轨迹系数的乘积来处理策略失配问题，这导致了方差控制与长时程信号之间的权衡，使得最大轨迹长度成为一个敏感的超参数。我们提出了 MINT（Meeting-time INdicators for Truncation，用于截断的相遇时间指标），它用一个二元停止指标来替代这些系数乘积：在耦合的行为轨迹与目标轨迹首次相遇之前取值为 1，之后取值为 0。在真实价值函数处，该指标的幂等性产生了一个由相遇时间生存概率所支配的方差界。在实际实现中，只需单次采样的动作即可为该停止规则提供无模型代理，无需转移模型或混合时间估计。我们在固定策略评估下，分别推导了状态耦合算子其实际代理算子收缩的充分条件。在 MuJoCo 和 DeepMind Control 任务上，MINT 的表现优于现有方法。

    arXiv:2611.24413v1 Announce Type: cross  Abstract: Many multi-step off-policy temporal-difference methods handle policy mismatch through products of per-step trace coefficients, leading to a trade-off between variance control and long-horizon signal. The maximum trace length consequently becomes a sensitive hyperparameter. We propose MINT (Meeting-time INdicators for Truncation), which replaces these products with a binary stopping indicator: one until coupled behavior and target trajectories first meet, zero thereafter. At the true value function, the indicator's idempotence yields a variance bound governed by meeting-time survival. For practical implementation, a single sampled action provides a model-free surrogate for the stopping rule, requiring no transition model or mixing-time estimate. We derive separate sufficient conditions for contraction of the state-coupled operator and its practical surrogate under fixed-policy evaluation. On MuJoCo and DeepMind Control tasks, MINT outpe
    
[^320]: 先优化“穗轴”，再优化“内核”：优化生成式推荐推理中的束搜索

    Optimize the Cob, Then the Kernel: Optimizing Beam Search for Generative Recommendation Inference

    [https://arxiv.org/abs/2611.23339](https://arxiv.org/abs/2611.23339)

    该论文提出利用Tree Attention将束搜索的各条束沿序列维度拼接以消除冗余KV缓存访问，并结合静态KV缓存分配、图编译、算子融合与词表约束解码等系统优化，在不依赖自定义内核的前提下大幅提升了生成式推荐推理中束搜索的效率。

    

    生成式推荐（GR）推理与传统的LLM服务存在显著差异，其特点是输入序列长、束搜索宽度大，而输出仅有少量固定的token。现有的LLM服务引擎（如vLLM）将各条束作为批处理中的独立序列来处理，导致对共享提示前缀的KV缓存产生冗余访问。此外，vLLM将束搜索的每一步生成作为单独的引擎调用来执行，从而在解码步骤之间引入了主机侧的束处理开销，并在PagedAttention中进行大量的运行时KV块管理。利用Tree Attention，我们沿序列维度将各条束拼接起来，以消除冗余的KV访问，并进一步通过预生成的部分注意力掩码、静态KV缓存分配、循环展开的生成调度、TorchAir图编译、自动算子融合以及词表约束解码来优化执行。在不使用自定义内核的情况下，我们的方法（原文摘要在此处截断）

    arXiv:2611.23339v1 Announce Type: cross  Abstract: Generative recommendation (GR) inference differs substantially from conventional LLM serving, featuring long input sequences, wide beam search, and only a few fixed output tokens. Existing LLM serving engines such as vLLM process beams as batched independent sequences, causing redundant KV cache accesses over the shared prompt prefix. Furthermore, vLLM executes each beam search generation step as a separate engine invocation, incurring host-side beam processing overhead between decoding steps and substantial runtime KV block management in PagedAttention. Using Tree Attention, we concatenate beams along the sequence dimension to eliminate redundant KV accesses, and further optimize execution through pre-generated partial-attention masks, static KV cache allocation, loop-unrolled generation dispatch, TorchAir graph compilation, automatic operator fusion, and vocabulary-constrained decoding. Without the use of custom kernels, our approach
    
[^321]: 逆转文本并非逆转路径：一个缺乏零点的固定文本度量，以及一个恒为零的组装顺序比较

    Reversing the text is not reversing the path: a fixed-text measure without a zero, and an assembly-order comparison that vanishes identically

    [https://arxiv.org/abs/2611.23049](https://arxiv.org/abs/2611.23049)

    该论文指出单篇固定文本上的逆转比较度量（拟“熵产生”）缺乏由定理保证的零点，并利用在全部 n! 种句子排列下评分所得到的精确反对称性 Δ(π) = −Δ(π∘rev) 为其赋予零点，证明基于文本逆转的组装顺序比较恒为零，进而以作者排布的无量纲有界中位秩作为文本组织程度的替代度量。

    

    对于轨迹系综而言，涨落定理赋予了熵产生以意义和零点。最近，同一个表达式被应用于单个固定文本，即 Δ = [log P(x) − log P(x̃)]/L，其中 x̃ 是顺序颠倒后的文本，并被解读为一种区分因果有序散文与任意排序散文的熵产生。然而，单个文本既不是分布也不是动力学，且所讨论的文本是由其他模型生成的。没有任何定理能确定固定文本量的零点位于何处：表达式可以从系综搬过来，但其零点却不能。我们通过一个精确的反对称性为其提供一个零点：在全部 n! 种排列顺序下对文本的 n 个句子进行评分时，逆转操作将排列 π 映为 π∘rev，这是一个保测度的对合变换，因此恒有 Δ(π) = −Δ(π∘rev)，且对于任何评分方法，数值都以零为中心。于是，作者排布的中位秩是无量纲的、有界的，且为 0.50。

    arXiv:2611.23049v1 Announce Type: cross  Abstract: For an ensemble of trajectories the fluctuation theorems give the entropy production its meaning and zero. The same expression has recently been evaluated on one fixed text, $\Delta = [\log P(x) - \log P(\tilde x)]/L$ with $\tilde x$ the text in reversed order, read as an entropy production separating causally from arbitrarily ordered prose. A single text is neither a distribution nor a dynamics, and the texts at issue were produced by other models. No theorem fixes where the zero of a fixed-text quantity lies: the expression carries over from an ensemble, its zero does not.   We supply a zero from an exact antisymmetry. Scoring a text's $n$ sentences in all $n!$ orders, reversal carries $\pi$ to $\pi \circ \mathrm{rev}$, a measure-preserving involution, so $\Delta(\pi) = -\Delta(\pi \circ \mathrm{rev})$ identically and the values are centred at zero for any score. The authored arrangement's midrank is then unitless, bounded, and 0.50 
    
[^322]: 面向基于流的VLA策略的结果平衡PPO与策略诱导流整流方法

    Outcome-Balanced PPO and Policy-Induced Flow Rectification for Flow-Based VLA Policies

    [https://arxiv.org/abs/2611.22878](https://arxiv.org/abs/2611.22878)

    提出一种结合结果平衡PPO（利用任务成功率重加权并重缩放优势）与策略诱导流整流（周期性刷新速度场表示）的强化学习框架，以解决基于流的VLA策略后训练中速度场几何变化和多任务学习信号不均衡两大难题。

    

    强化学习（RL）通过在环境交互中优化期望任务回报，能够对基于流的视觉-语言-动作（VLA）策略进行后训练。然而，这种优化带来两个挑战：策略更新可能改变用于随机转移的分数近似所依赖的速度场几何结构；稀疏的多任务轨迹采样会导致不同任务之间以及不同优势符号之间的学习信号不均衡。我们提出了一个将结果平衡近端策略优化（PPO）与策略诱导流整流相结合的强化学习框架。结果平衡PPO利用任务成功率估计对正优势进行重新加权，并在保持符号不变的前提下对正负优势进行重新缩放。策略诱导整流则周期性地将线性桥流拟合到由当前策略生成的ODE端点对上，从而刷新后续随机优化中所使用的表示。我们评估了该框架……（原文在此处截断）

    arXiv:2611.22878v1 Announce Type: new  Abstract: Reinforcement learning (RL) enables post-training of flow-based vision-language-action (VLA) policies by optimizing expected task return through environment interaction. However, this optimization raises two challenges: policy updates can alter the velocity-field geometry underlying the score approximation used for stochastic transitions, and sparse multi-task rollouts can yield uneven learning signals across tasks and advantage signs. We introduce an RL framework that combines Outcome-Balanced Proximal Policy Optimization (PPO) with policy-induced flow rectification. Outcome-Balanced PPO reweights positive advantages using task success-rate estimates and rescales positive and negative advantages while preserving their signs. Policy-induced rectification periodically fits a linear-bridge flow to ODE endpoint pairs generated by the current policy, refreshing the representation used in subsequent stochastic optimization. We evaluate the fr
    
[^323]: 面向隐式神经表示的空间局部小批量训练

    Spatially local mini-batching for implicit neural representations

    [https://arxiv.org/abs/2611.22236](https://arxiv.org/abs/2611.22236)

    本文证明低秩神经表示（LRNR）凭借其“局部更新仅通过每层少量系数作用于共享基”的结构特性，可以使用自适应网格单个单元内的点进行空间局部小批量训练，突破了传统INR必须在全域上采样训练的限制，并以Kolmogorov宽度论证提供了理论支持。

    

    基于隐式神经表示（INR）的神经代理模型通常采用分布在整个计算域上的小批量数据进行训练，因为对于一般的INR而言，当一个批次中的所有点都位于某个小区域内时，其精度会显著下降。我们证明，低秩神经表示（LRNR）——一种其权重矩阵是由小型超网络生成的系数与共享基相乘所构成的INR——可以使用空间局部的小批量数据进行训练。每一步训练使用自适应网格数值解某一时间快照中位于单个小单元内的点，快照和单元按照网格的加密程度进行抽取。我们认为，这种训练方式得益于LRNR的结构特性：局部更新仅通过每层的 $r$ 个系数作用于共享基，从而避免单个单元重写整个网络。通过Kolmogorov宽度论证，我们证明当限制在小单元内时，LRNR的隐藏状态接近于一个低（维子空间）……（摘要在此处截断）

    arXiv:2611.22236v1 Announce Type: new  Abstract: Neural surrogates based on implicit neural representations (INRs) are typically trained on mini-batches spread over the whole domain, since a generic INR loses accuracy when every point of a batch lies in one small region. We show that low-rank neural representations (LRNRs), INRs whose weight matrices are products of shared bases with coefficients emitted by a small hypernetwork, can be trained with spatially local mini-batches. Each step uses the points of one time snapshot of an adaptive-mesh numerical solution inside one small cell, with snapshots and cells drawn according to the refinement of the mesh. We posit that such training is enabled by the structural property of LRNRs, as a local step reaches the shared bases only through the $r$ coefficients of each layer, and keeps one cell from rewriting the network. By a Kolmogorov-width argument, we show that when restricted to a small cell, the hidden states of LRNRs lie close to a low
    
[^324]: 揭示新颖性：40份开放权重大型语言模型（LLM）技术报告中的消融实验、可复现性与透明度

    The novelty exposed: ablation, reproducibility and transparency in 40 technical reports of open-weight large language models (LLMs)

    [https://arxiv.org/abs/2611.20003](https://arxiv.org/abs/2611.20003)

    该研究通过分析Hugging Face库代码与40份随机抽样的开放权重LLM技术报告，发现2025年新增的48种架构大多复用现有模型（以Llama为主）的核心模块，且73项新颖性声明中仅19项有消融实验支持，揭示了当前LLM技术报告在新颖性验证、可复现性和透明度方面的普遍不足。

    

    仅在2025年，就有48种新的大型语言模型（LLM）架构被添加到Hugging Face transformers库中，其中许多模型都附有一份将其呈现为创新之作的技术报告。这些模型究竟有什么真正新颖之处，以及这些新颖之处是否经过测试？我们将这一问题抛给了LLM技术报告。我们考察三个方面：参考代码显示了新的开放权重架构与早期架构有何不同；40份随机抽样的技术报告声称了哪些新颖之处，以及它们是否用消融实验来支持这些声明；以及它们为可复现性和透明度披露了哪些信息。在该库中，2025年添加的48种架构中有39种的三个核心模块中至少有两个来自其他模型，最常见的是Llama，尽管其中部分原因反映了该库编写代码的方式。在报告中，73项架构或训练新颖性声明中仅有19项附带受控的有/无对比实验；40份报告中有4份声明了不止一次完整训练运行……

    arXiv:2611.20003v1 Announce Type: cross  Abstract: In 2025 alone, 48 new large language model (LLM) architectures were added to the Hugging Face transformers library, and many of them arrive with a technical report that presents the model as new. What is actually new in these models, and is it tested? We put this question to LLM technical reports. We look at three things: what the reference code shows about how new open-weight architectures differ from earlier ones; what 40 randomly sampled technical reports claim as new and whether they support it with ablation studies; and what they disclose for reproducibility and transparency. In the library, 39 of the 48 architectures added in 2025 take at least two of their three core blocks from another model, most often Llama, although part of this reflects how the library writes code. In the reports, 19 of 73 architectural or training novelty claims come with a controlled with/without comparison; 4 of 40 reports state more than one training ru
    
[^325]: Pyrite：构建与基准测试蛋白质-配体构象排序智能体

    Pyrite: Building and Benchmarking Protein-Ligand Pose Ranking Agents

    [https://arxiv.org/abs/2611.14511](https://arxiv.org/abs/2611.14511)

    提出了包含1500个蛋白质-配体构象对的成对构象排序基准Pyrite，发现专家化学家的排序表现接近随机水平，并开发了两个基于大语言模型的智能体（PyriteReasoner和PyriteFeaturizer）来实现自动化构象排序。

    

    预测配体如何与靶标结合是小分子药物发现的核心。现代共折叠模型能够生成多样化的候选构象，但可靠地对这些候选进行排序仍然具有挑战性。我们提出了Pyrite，一个成对构象排序基准，包含来自多种蛋白质-配体复合物的1,500个构象对。配备3D可视化工具和基于物理的评分的专家化学家的表现接近随机水平，这凸显了解释现有化学信号的困难。为了研究自动化排序，我们引入了PyriteRep，一种对分子几何结构、蛋白质-配体相互作用和物理化学评分的结构化表示，并开发了两个基于LLM的智能体：PyriteReasoner，通过基于文本的推理直接比较构象；PyriteFeaturizer，生成可执行代码来构建用于逻辑回归的特征，并可选择性地整合来自LLM子调用派生的特征。这些智能体……

    arXiv:2611.14511v1 Announce Type: new  Abstract: Predicting how a ligand binds to its target is central to small-molecule drug discovery. Modern cofolding models can generate diverse candidate poses, but reliably ranking these candidates remains challenging. We introduce Pyrite, a pairwise pose-ranking benchmark comprising 1,500 pose pairs across diverse protein-ligand complexes. Expert chemists equipped with 3D visualization tools and physics-based scores perform near chance, highlighting the difficulty of interpreting available chemical signals. To investigate automated ranking, we introduce PyriteRep, a structured representation of molecular geometry, protein-ligand interactions, and physicochemical scores, and develop two LLM-based agents: PyriteReasoner, which directly compares poses through text-based reasoning, and PyriteFeaturizer, which generates executable code to construct features for logistic regression, optionally incorporating features derived from LLM subcalls. These ag
    
[^326]: ScaleBrain：面向脑电图基础模型的尺度一致性框架

    ScaleBrain: A Scale-Consistent Framework for EEG Foundation Models

    [https://arxiv.org/abs/2611.14035](https://arxiv.org/abs/2611.14035)

    提出了ScaleBrain——一个尺度一致的EEG基础模型预训练框架，通过在模型输入与优化目标两个层面显式协调多尺度表示，解决了现有方法中特征与原始信号尺度特性对应关系隐式、部分时间尺度监督不足的问题。

    

    在大规模无标注脑电图（EEG）语料上预训练的基础模型，已成为脑机接口（BCI）应用的一种变革性范式。近期的EEG基础模型表明，从固定长度片段中提取的多尺度表示能够改善EEG的表示学习。现有框架通常通过特征层面的操作来构建时间尺度，然而这些操作使得学习到的特征与原始EEG信号尺度特定特性之间的对应关系变得隐式。此外，当自监督目标与多尺度输入表示不一致时，某些时间尺度的信息在预训练过程中可能得不到充分的监督。有鉴于此，我们提出了ScaleBrain，一个尺度一致的预训练框架，从模型输入和优化目标两个层面显式协调EEG的多尺度表示……

    arXiv:2611.14035v1 Announce Type: new  Abstract: Foundation models pre-trained on large unlabeled electroencephalography (EEG) corpora have emerged as a transformative paradigm for Brain-Computer Interface (BCI) applications. Recent EEG foundation models have shown that multi-scale representations derived from fixed-length patches can improve EEG representation learning. Existing frameworks commonly construct temporal scales through feature-level operations. However, these operations leave the correspondence between learned features and scale-specific characteristics of the original EEG signals implicit. Moreover, when the self-supervised objective is not aligned with the multi-scale input representations, information at some temporal scales may receive insufficient supervision during pre-training. In light of this, we propose ScaleBrain, a scale-consistent pre-training framework that explicitly coordinates multi-scale representations of EEG from both the model input and optimization o
    
[^327]: 重新思考雷达3D感知：从原始频谱中进行表征学习

    Rethinking Radar 3D Perception: Representation Learning from Raw Spectra

    [https://arxiv.org/abs/2611.12334](https://arxiv.org/abs/2611.12334)

    该论文挑战了“原始雷达频谱过于嘈杂而无法直接学习”的传统假设，提出将“局部损坏下可重建的成分”定义为结构信号，并据此采用自监督掩码建模直接从密集原始雷达频谱学习表征，从而改进3D雷达感知。

    

    原始雷达频谱通常被认为过于杂乱且充满噪声，难以直接用于表征学习，因此雷达感知领域普遍采用手工设计的降维方法、稀疏点云或紧凑的多普勒描述符。我们挑战了这一假设，并认为其主要限制不在于原始表征本身，而在于缺乏能够将结构化信号与噪声分离的学习目标。手工降维方法部分解决了这一问题，但对什么构成信号施加了僵化的假设，在丢弃微弱但含有信息量的结构的同时，保留了符合降维模型的伪影。而一旦这些信息被移除，监督学习便无法将其恢复。我们提出了一种替代方案：频谱中的结构是在局部损坏下仍可重建的成分，而噪声则是无法重建的成分。这一视角启发了针对密集雷达频谱的自监督掩码建模方法。

    arXiv:2611.12334v2 Announce Type: replace  Abstract: Raw radar spectra are widely viewed as too cluttered and noisy for direct representation learning, motivating handcrafted reductions, sparse point clouds, or compact Doppler descriptors in radar perception. We challenge this assumption and argue that the main limitation lies not in the raw representation itself, but in the absence of a learning objective that separates structured signal from noise. Handcrafted reductions partially address this problem but impose rigid assumptions about what constitutes signal, discarding weak yet informative structure while retaining artifacts that fit the reduction model. Once removed, such information cannot be recovered by supervised learning. We propose an alternative: structure is the component of a radar spectrum that remains reconstructable under localized corruption, while noise is the component that does not. This perspective motivates self-supervised masked modeling for dense radar spectra 
    
[^328]: 面向加速器集合通信库的网络争用状态感知动态优化器

    Network Contention State Aware Dynamic Optimizer for Accelerator Collective Communication Libraries

    [https://arxiv.org/abs/2611.10984](https://arxiv.org/abs/2611.10984)

    提出了一种网络争用感知的双智能体运行时优化器，利用LSTM检测器结合序列概率比检验区分持续争用与瞬时流量尖峰，并通过基于D3QN与保守Q学习的配置选择器动态调整NCCL参数，从而在背景流量环境下大幅提升大规模分布式AI训练的集合通信性能。

    

    集合通信库（CCL）对于大规模分布式AI/ML训练至关重要，然而其配置由静态启发式方法决定，未考虑实时网络状况。我们的实证研究表明，这些启发式方法在无争用环境中表现接近最优，但在存在背景流量的情况下性能会显著下降。为解决这一问题，我们提出了一种用于加速器集合通信的协作式多智能体运行时优化器。我们的方法采用双智能体架构：（i）检测器——一个由长短期记忆网络（LSTM）循环神经网络加分类头构成、并结合序列概率比检验的系统，用于区分持续性争用与瞬时流量尖峰；（ii）选择器——一个基于Dueling Double DQN（D3QN）并融合保守Q学习（Conservative Q-Learning）构建的配置选择器，可据此相应地调整配置参数。我们在广泛使用的NCCL上实现了该动态调优器。

    arXiv:2611.10984v2 Announce Type: replace-cross  Abstract: Collective Communication Libraries (CCL) are critical for large-scale distributed AI/ML training, yet their configurations are determined by static heuristics that do not account for real-time network conditions. Our empirical study shows that these heuristics perform near-optimally in contention-free environments, but degrade substantially under background traffic. To address this, we present a cooperative multi-agent run-time optimizer for accelerator collective communication. Our approach employs a two-agent architecture: (i) detector- a Long Short Term Memory(LSTM) recurring neural network fed classifier head with a sequential probability ratio test that distinguishes sustained contention from transient spikes; and (ii) selector- a configuration selector built on a Dueling Double DQN (D3QN) with Conservative Q-Learning that adapts configuration parameters in response. We implemented this dynamic tuner over NCCL, a widely us
    
[^329]: QRAE：用于DeepSearch智能体上下文压缩的查询相关注意力熵

    QRAE: Query-Relevant Attention Entropy for Context Compression in DeepSearch Agents

    [https://arxiv.org/abs/2611.07976](https://arxiv.org/abs/2611.07976)

    提出QRAE方法，通过查询相关注意力熵对DeepSearch智能体检索到的文本块进行在线评分与筛选，将高价值证据保留在推理上下文中并缓存不确定内容，从而在多步搜索推理中有效压缩上下文、降低token消耗与延迟。

    

    DeepSearch LLM智能体会反复进行搜索，并将检索到的资料带入后续的推理步骤中。这种不断扩大的上下文会增加token消耗和延迟，尽管其中许多结果对后续推理并无贡献。我们提出查询相关注意力熵，这是一种在线上下文压缩方法，它利用稀疏的证据评估头来决定哪些完整的检索文本块应在推理步骤中持续保留。该方法通过成对的预填充对有界的候选批次进行评分：无查询的对照组用于抑制共享的注意力响应，而归一化熵则衡量每个文本块内正向响应的广度。高分的文本块会进入持久的证据白名单，并被纳入推理上下文。不确定的文本块则保留在推理上下文之外，但会被存入候选缓存中，以便后续可被重新检索并重新评估。QRAE既不需要额外的生成式压缩（摘要至此截断）

    arXiv:2611.07976v1 Announce Type: new  Abstract: DeepSearch LLM agents repeatedly search and carry retrieved sources into subsequent reasoning steps. This expanding context increases token consumption and latency, although many results do not contribute to later reasoning. We propose Query-Relevant Attention Entropy (QRAE), an online context compression method that uses sparse evidence-assessment heads to decide which intact retrieved chunks should persist across reasoning steps. It scores bounded candidate batches through paired prefills: a query-free control suppresses shared attention responses, while normalized entropy measures the breadth of the positive response within each chunk. High-scoring chunks enter a persistent evidence whitelist and are included in the reasoning context. Uncertain chunks remain outside the reasoning context but are retained in a candidate cache, where they can be retrieved for later reevaluation. QRAE requires neither an additional generative compression
    
[^330]: 预测增益与因果排除

    Predictive Gains and Causal Exclusions

    [https://arxiv.org/abs/2611.03861](https://arxiv.org/abs/2611.03861)

    该论文定义了“预测增益”概念，证明预测器可从因果上无关的输入中获得精度增益、梯度训练会引入并持续保留干预响应预测误差，从而说明拟合观察性或干预性分布均无法确立或保证预测器中的因果排除。

    

    一个预测器可以从某个输入中获得精度提升，即使在相关条件保持固定的情况下改变该输入并不会使结果发生变化；此时，其预测在某些干预设定下会有所不同。我们将预测增益定义为相对于仅使用所表示原因的最佳预测器的平方误差风险的降低。我们给出了预测干预响应中最小可能的均方根误差作为该增益的函数，并证明只要增益为正，该误差即为正。我们还证明，梯度训练可以将这种误差引入原本不含该误差的预测器中，并且只要增益持续存在，误差就会持续存在。无论是拟合观察性分布还是干预性分布，都不能确立因果排除，也不能保证训练会在预测器中保留这些排除。我们利用这些结果论证：关于世界机制、模型机制以及二者对齐的猜想……

    arXiv:2611.03861v2 Announce Type: replace  Abstract: A predictor can gain accuracy from an input even when changing that input, with the relevant conditions held fixed, leaves the outcome unchanged. Its prediction then changes across some of those intervention settings. We define predictive gain as the reduction in squared-error risk relative to the best predictor using the represented causes alone. We give the smallest possible root-mean-square error in the predicted intervention response as a function of that gain and show that it is positive whenever the gain is. We also prove that gradient training can introduce the error into a predictor that starts without it and that it persists while the gain is kept. Fit to a distribution, whether observational or interventional, neither establishes causal exclusions nor guarantees that training will preserve them in the predictor. We use these results to argue that conjectures about the world's mechanisms, the model's mechanisms, and their al
    
[^331]: 面向三维表面检测中合成到真实迁移的子空间表示

    Subspace Representations for Synthetic-to-Real Transfer in 3-D Surface Inspection

    [https://arxiv.org/abs/2611.02744](https://arxiv.org/abs/2611.02744)

    该论文证明在三维表面检测的合成到真实迁移中，最近子空间分类器的性能变化可由仅从无标注合格扫描测得的子空间外特征偏移（泄漏）所界定，为无需目标缺陷标注的检测提供了理论基础。

    

    本文研究了子空间表示在三维表面检测的合成到真实迁移中所起的作用，在该场景下模型仅从合成缺陷中学习，而部署前唯一的真实数据是合格零件的扫描结果。我们采用三种经典构造作为分析工具：最近子空间分类器、单类模板子空间以及广义差分子空间（GDS）。在1,197个无目标标注的MVTec 3D-AD扫描上，我们发现各种决策规则对真实缺陷的排序都达到相近的窗口AUC，图像级检测停留在随机水平，且没有任何规则能保留其域内阈值。我们证明最近子空间规则的边界（margin）至多移动其类子空间之外的特征偏移部分，并且这种泄漏——从无标注的合格扫描中测得——能够界定在未见扫描上观察到的位移。在597个Real3D-AD物体上，对配准模板构成的单类子空间在每个位置进行评估……（原文摘要在此处被截断）

    arXiv:2611.02744v2 Announce Type: replace-cross  Abstract: This paper studies what subspace representations contribute to synthetic-to-real transfer in 3-D surface inspection, where models learn from synthetic defects and the only real data before deployment are scans of good parts. We use three classical constructions as instruments: the nearest-subspace classifier, one-class template subspaces and the generalized difference subspace (GDS). On 1,197 MVTec 3D-AD scans without target annotation we find that every decision rule ranks real defects at a similar window AUC, that image-level detection stays at chance, and that no rule keeps its in-domain threshold. We show that the margin of a nearest-subspace rule moves by at most the part of the feature shift outside its class subspaces, and that this leakage, measured from unlabeled good scans, bounds the displacement observed on unseen scans. On 597 Real3D-AD objects, a one-class subspace of registered templates evaluated at every locati
    
[^332]: ReFrame：面向全双工语音模型的静音感知计算回收

    ReFrame: Silence-Aware Compute Reclamation for Full-Duplex Speech Models

    [https://arxiv.org/abs/2611.01835](https://arxiv.org/abs/2611.01835)

    ReFrame 提出了一种静音感知的全双工语音推理框架，通过互静音推测（MSS）、侦听帧推测（LFS）和帧预算再投资（FBR）三种机制回收对话中静音和侦听阶段的冗余计算，并将节省的算力再分配给外部检索和语言模型任务。

    

    全双工语音模型在用户输入到达时对每个音频帧执行密集推理。这种统一的调度方式使 GPU 在整个对话过程中持续处于繁忙状态，即使在存在可复用时序结构的状态下也是如此。ReFrame 将全双工推理表述为一个静音感知的计算问题。互静音推测（MSS）在对话双方均处于静音时运行：它评估多帧的时间延续性，验证文本和隐藏状态的稳定性，并应用批量化的 Mimi 音频 token 修正。侦听帧推测（LFS）在用户说话时利用稳定的智能体反馈：它在原生节拍处复用侦听帧，并在相应的用户输入到达时与下一帧一同进行验证。帧预算再投资（FBR）将释放出的帧间隔分配给可恢复的外部检索和语言模型工作进程，随后通过 Moshi 的条件注入接口及时注入参考资料。我们在……上实现了 ReFrame

    arXiv:2611.01835v3 Announce Type: replace  Abstract: Full-duplex speech models run dense inference on every audio frame as user input arrives. This uniform schedule keeps the GPU busy throughout a conversation, even in states with reusable temporal structure. ReFrame formulates full-duplex inference as a silence-aware computation problem. Mutual Silence Speculation (MSS) operates when both participants are silent: it evaluates multi-frame Temporal continuations, verifies text and hidden-state stability, and applies batched Mimi audio-token correction. Listening Frame Speculation (LFS) exploits stable agent feedback while the user speaks: it reuses a listening frame at its native tick and verifies it alongside the next frame when the corresponding user input arrives. Frame-Budget Reinvestment (FBR) assigns the released frame intervals to resumable external retrieval and language-model workers, then injects timely references through Moshi's conditioning interface. We implement ReFrame on
    
[^333]: 面向神经决策的可解释元策略

    Interpretable Meta-Policies for Neural Decision Making

    [https://arxiv.org/abs/2610.37451](https://arxiv.org/abs/2610.37451)

    NEXUS通过将可解释的符号推理置于高层技能层面而非低层原子动作，将神经技能与符号元策略相结合，在保持环境性能的同时大幅降低符号复杂度，使智能体策略更可解释、更符合目标对齐且不易发生奖励作弊。

    

    由于神经网络的黑箱特性，深度强化学习仍然难以解释和实现对齐。虽然（神经）符号方法通过引入符号推理提高了透明度，但将符号推理直接应用于低层动作会导致策略过于复杂且难以阅读。我们提出了NEXUS，这是一个分层强化学习框架，通过将神经技能与符号元策略相结合来解决这一矛盾。通过将透明推理转移到高层技能而非原子动作上，NEXUS在不牺牲环境性能的情况下大幅降低了符号复杂度。以对象为中心的观测支持高层推理，并可通过与大语言模型（LLM）交互来设计奖励函数和元策略。我们证明NEXUS智能体能够学习解耦的技能，在高层次目标方面具有可解释性，与游戏手册中描述的目标对齐更好，更不容易发生奖励作弊，且更加鲁棒。

    arXiv:2610.37451v2 Announce Type: replace  Abstract: Deep Reinforcement Learning remains difficult to interpret and align due to the black-box nature of neural networks. While (neuro-)symbolic approaches improve transparency by incorporating symbolic reasoning, applying them directly to low-level actions results in overly complex, unreadable policies. We introduce NEXUS, a hierarchical RL framework that resolves this tension by combining neural skills with symbolic meta-policies. By shifting transparent reasoning to high-level skills rather than atomic actions, NEXUS drastically reduces symbolic complexity without sacrificing environment performance. Object-centric observations enable high-level reasoning and the design of reward functions and meta-policies by interaction with LLMs. We demonstrate that NEXUS agents learn disentangled skills, are interpretable regarding high-level goals, are better aligned to goals described in the game manual, less prone to reward hacking and more robu
    
[^334]: 冻结而非克隆：无需保留离线数据的表达性策略微调

    Freeze, Don't Clone: Fine-Tuning with Expressive Policies Without Retaining Offline Data

    [https://arxiv.org/abs/2610.36247](https://arxiv.org/abs/2610.36247)

    本文发现离线数据消失后持续进行行为克隆会通过行为反馈循环导致性能退化，提出冻结预训练表达性策略先验并停止在线行为拟合的方法，在七个OGBench域上显著提升了IFQL、FQL和QC等算法在无需保留离线数据场景下的微调效果。

    

    离线到在线强化学习利用离线预训练来加速后续的在线学习。虽然许多方法假设离线数据集在整个微调过程中始终可用，但在许多实际场景中并非如此。以往的工作将这种场景下的失败主要归因于分布偏移下评论家（critic）的重新校准。我们识别出一种互补的执行者（actor）侧的失败模式：一旦离线数据消失，持续的行为克隆（BC）不再保留离线行为分布，而是将行为模型重新拟合到智能体有限的、非平稳的在线经验上。我们证明，在保留预训练表达性先验的同时停止在线行为拟合，可以在七个 OGBench 域上显著改进隐式流 Q 学习（IFQL）、流 Q 学习（FQL）和动作分块强化学习（QC）的无保留微调性能。我们将这种失败追溯到行为反馈循环：（摘要在此处截断）

    arXiv:2610.36247v1 Announce Type: cross  Abstract: Offline-to-online reinforcement learning uses offline pretraining to accelerate subsequent online learning. While many methods assume the offline dataset remains available throughout fine-tuning, there are many settings where this is not the case. Prior work attributes failures in this setting primarily to critic recalibration under distribution shift. We identify a complementary actor-side failure: once the offline data disappears, continued behavioral cloning (BC) no longer preserves the offline behavior distribution and instead refits the behavioral model to the agent's limited, and nonstationary, online experience. We demonstrate that stopping online behavioral fitting while preserving the pretrained expressive prior substantially improves no-retention fine-tuning across implicit flow Q-learning (IFQL), flow Q-learning (FQL), and action-chunked RL (QC) on seven OGBench domains. We trace this failure to a behavioral feedback loop: c
    
[^335]: FOCUS：面向长程语言模型智能体的主动评论家学习

    FOCUS: Active Critic Learning for Long-Horizon Language Model Agents

    [https://arxiv.org/abs/2610.35801](https://arxiv.org/abs/2610.35801)

    FOCUS是一种强化学习方法，通过选择性分支对预计最能降低估计误差的状态进行续写采样，实现评论家网络的主动学习并获得更准确的价值估计，从而解决长程语言模型智能体中稀疏奖励导致的信用分配难题。

    

    稀疏的结果奖励使得长程语言模型智能体难以将功劳分配给较早的动作。学习到的评论家网络可以为中间状态提供价值估计，但这些估计可能不准确，而通过从轨迹内的点反复采样续写来估计中间价值又会产生巨大成本。为了缓解这些问题，我们提出了FOCUS，这是一种强化学习方法，利用选择性分支来帮助评论家网络学习其价值估计器。Rollout控制器通过从预计最能降低评论家估计误差的状态进行续写采样，促进评论家的主动学习。这些精炼后的价值估计随后使用TD(λ)优势对连续状态之间的片段进行评分，而采样的证据则为评论家提供训练目标。FOCUS通过模块化的上下文管理接口支持长程智能体强化学习。

    arXiv:2610.35801v1 Announce Type: new  Abstract: Sparse outcome rewards make it difficult for long-horizon language-model agents to assign credit to earlier actions. Learned critics provide value estimates for intermediate states, but these estimates can be inaccurate, while estimating intermediate values with repetitive continuation samples from points within a trajectory incurs substantial costs. To mitigate these issues, we introduce FOCUS, an RL method that uses selective branching to help the critic network learn its value estimator. The rollout controller facilitates active learning for the critic by sampling continuations from states that are expected to most reduce the critic's estimation error. These refined value estimates then score the segment between consecutive states with a TD($\lambda$) advantage, while the sampled evidence supplies training targets for the critic. FOCUS supports long-horizon agentic reinforcement learning through a modular context-management interface 
    
[^336]: ReDence：用于快速、基于证据检测现代社会工程学诈骗的混合智能体与决策模型框架

    ReDence: A Hybrid Agentic and Decision-Model Framework for Rapid, Evidence-Grounded Detection of Modern Social Engineering Scams

    [https://arxiv.org/abs/2610.30963](https://arxiv.org/abs/2610.30963)

    该论文提出开源混合框架ReDence，通过微调多模态智能体“调查员”与专用“决策器”模型协同工作，实现对社会工程学诈骗的快速、自适应、基于证据的自动化检测。

    

    检测在线社会工程学（SE）诈骗通常需要检查网站工作流程、对照外部来源核实相关声明，并跨多个页面关联证据。现有检测器对此类调查提供的支持有限，导致分析人员不得不手动收集和验证证据，这不可避免地延迟了此类攻击的检测与后续下架。为弥补这一空白，我们提出了ReDence，一个开源的混合框架，可跨多种SE诈骗类别实现自适应、基于证据的检测。ReDence结合了两个本地部署、职责互补的模型：一个是经过微调的多模态智能体“调查员”（Investigator，Qwen3.5-4B），负责调查规划、证据解读与报告生成；另一个是专门的“决策器”（Decider，Tev1），负责处理二选一与多选任务，包括浏览器操作选择、证据评估，以及是否继续调查的决策。

    arXiv:2610.30963v1 Announce Type: cross  Abstract: Detecting online social engineering (SE) scams often requires examining website workflows, verifying claims against external sources, and connecting evidence across multiple pages. Existing detectors provide limited support for these investigations, leaving analysts to manually gather and validate evidence, which inevitably delays detection and subsequent takedown of these attacks. To address this gap, we present ReDence, an open-source hybrid framework for adaptive, evidence-grounded detection across diverse SE scam categories. ReDence combines two locally hosted models with complementary responsibilities: a fine-tuned multimodal agentic Investigator (Qwen3.5-4B) that performs investigative planning, evidence interpretation, and reporting, and a specialized Decider (Tev1) that handles binary and multiple-choice tasks, including browser-action selection, evidence assessment, and decisions about whether to continue an investigation. By 
    
[^337]: 合成数据训练何时才能被证明有效？

    When Does Training on Synthetic Data Provably Work?

    [https://arxiv.org/abs/2610.28036](https://arxiv.org/abs/2610.28036)

    该论文从理论上刻画了合成数据训练何时可证明有效：在密度比受控时给出有限样本超额误差界，但若真实分布在合成分布支撑之外且假设类足够有表达能力，则仅凭合成风险无法保证真实世界的误差。

    

    高质量训练数据是机器学习中的一大瓶颈，这促使人们越来越多地使用人工生成的数据。我们研究了在共享条件标签分布的前提下，在合成数据上训练的二元分类器何时能够成功迁移到真实分布上。首先，当真实协变量分布在受控的密度比条件下关于合成分布绝对连续时，我们推导了有限样本超额误差界。其次，我们研究了部分奇异与完全奇异的情形，即真实分布在合成分布支撑之外存在概率质量。如果假设类具有足够的表达能力，那么仅凭合成风险无法一致地控制真实世界的误差：即使两个分布在 Wasserstein 距离上可以任意接近，一个分类器也可以在合成数据上几乎达到最优，同时在未被覆盖的真实区域上接近最坏情况的误差。对于假设函数与其对数…（原文摘要至此截断）

    arXiv:2610.28036v1 Announce Type: new  Abstract: High-quality training data are a major bottleneck in machine learning, motivating increasing use of artificially generated data. We study when a binary classifier trained on synthetic data transfers successfully to a real distribution, under a shared conditional label distribution. First, we derive finite-sample excess-error bounds when the real covariate distribution is absolutely continuous with respect to the synthetic distribution under a controlled density ratio. Second, we study the partially and fully singular case, where the real distribution has mass outside the synthetic one. If the hypothesis class is sufficiently expressive, synthetic risk alone cannot uniformly control real-world error: a classifier can be nearly optimal on synthetic data while approaching worst-case error on the uncovered real region, even when the distributions are arbitrarily close in Wasserstein distance. For function classes where hypotheses and the log
    
[^338]: 将思维链内化到循环Transformer中

    Internalizing Chain-of-thought into Looped Transformers

    [https://arxiv.org/abs/2610.25998](https://arxiv.org/abs/2610.25998)

    本文提出一族循环Transformer，将思维链的逐步推理内化为潜空间迭代，无需虚拟token即可在更小的上下文窗口和更少的生成token下模拟任意图灵机，从而显著降低计算开销。

    

    思维链使恒定位宽的Transformer能够执行通用计算（Li and Wang, 2025a），但计算的每一步都需要以生成token的形式输出。循环Transformer则可以通过对当前token的隐藏状态反复应用一个共享模块，在每个token上执行多个计算步骤。我们构建了一族恒定位宽的循环Transformer，将思维链内化为潜空间迭代，无需虚拟token，其中循环次数L在显式思维链（L=1）与潜思维之间进行插值。对于任意时间为t、空间为s的图灵机，以及任意满足s^(1/k)=Ω(L)的固定整数k≥1，该Transformer能够以O(s/L)的上下文窗口和O(t·s^(1/k)/L)个生成token模拟该图灵机；当L=1时可恢复已知的无循环界限。由于每次循环迭代仅关注自身O(s/L)位置的缓存，循环化减少了Bit-FLOPs（以比特精度加权的FLOPs）……（摘要在此处被截断）

    arXiv:2610.25998v2 Announce Type: replace-cross  Abstract: Chain-of-thought (CoT) enables constant-bit-size transformers to perform general-purpose computation (Li and Wang, 2025a), but each step of the computation is emitted as a generated token. Looped transformers can instead perform several steps per token by repeatedly applying a shared block to the current token's hidden state. We construct a family of constant-bit-size looped transformers that internalizes CoT into latent iterations without dummy tokens, with the loop count $L$ interpolating between explicit CoT ($L=1$) and latent thought. For any time-$t$, space-$s$ Turing machine and any fixed integer $k\ge1$ with $s^{1/k}=\Omega(L)$, the transformer simulates the machine with an $O(s/L)$ context window and $O(ts^{1/k}/L)$ generated tokens; $L=1$ recovers the known unlooped bounds. Because each loop iteration attends only to its own cache of $O(s/L)$ positions, looping reduces the Bit-FLOPs (FLOPs multiplied by precision in bi
    
[^339]: DISCERN：面向可泛化医学多模态学习的可识别疾病证据

    DISCERN: Identifiable Disease Evidence for Generalizable Medical Multimodal Learning

    [https://arxiv.org/abs/2610.23952](https://arxiv.org/abs/2610.23952)

    该论文提出DISCERN框架，基于潜在结构因果模型从入组选择偏倚中恢复最小选择统计量，从而识别出对选择偏移不变、可完全蕴含于跨模态交互中的疾病证据，提升医学多模态模型的跨队列泛化能力。

    

    多模态临床模型在不同队列之间可能会失效，因为患者入组过程将疾病与影响各模态的背景因素绑定在一起，因此跨模态一致性可能会强化由选择偏倚引入的捷径。我们通过一个潜在结构因果模型来刻画这些数据：复合疾病状态驱动或重塑生理因素，而这些因素仅被各模态和记录的终点部分观测到。在跨队列共享状态特定协方差的公共高斯坐标系下，我们建立了对齐潜在状态并从入组变化中恢复最小选择统计量的条件。以该统计量为条件，可以得到在所识别的选择偏移族内保持不变的可识别疾病证据。当疾病状态重塑生理时，这种证据可能完全存在于跨模态交互之中，而单模态后验及其后期融合会丢弃这些交互。DISCERN 联合训练一个信息格编码器……

    arXiv:2610.23952v2 Announce Type: replace  Abstract: Multimodal clinical models can fail across cohorts because enrollment ties disease to background factors that shape every modality, so cross-modal agreement can reinforce selection-induced shortcuts. We model these data through a latent structural causal model in which a composite disease state drives, or rewires, physiological factors observed partially by the modalities and recorded endpoint. In common Gaussian coordinates with state-specific covariances shared across cohorts, we establish conditions for aligning latent states and recovering a minimal selection statistic from enrollment variation. Conditioning on this statistic yields identifiable disease evidence invariant to shifts within the identified selection family. When the state rewires physiology, this evidence can reside entirely in cross-modal interactions that single-modality posteriors and their late fusion discard. DISCERN jointly trains an information-lattice encode
    
[^340]: GIFT-Eval-CTX：一个用于上下文预测模型评估的基准

    GIFT-Eval-CTX: A Benchmark For Contextual Forecasting Model Evaluation

    [https://arxiv.org/abs/2610.17794](https://arxiv.org/abs/2610.17794)

    提出 GIFT-Eval-CTX 基准，包含跨 20 个数据集的 10,000 个带有从已实现未来中提取的结构化宏观与微观效应标注的实例，用于系统评估预测模型能否将经验证的未来信息转化为准确的数值预测轨迹。

    

    上下文预测旨在通过引入前瞻性信息（如计划中的事件、外部条件和专家预期）来改进时间序列预测。然而，可靠的评估仍然困难：现有基准往往领域覆盖有限、缺乏标准化的历史-未来划分，或所提供的文本无法保证与未来相关。我们提出 GIFT-Eval-CTX，这是一个能够隔离检验预测方法能否将经过验证的未来信息转化为准确数值轨迹的基准。该基准基于 GIFT-Eval 构建，包含跨 20 个数据集的 10,000 个实例。每个实例都提供从已实现的未来中提取的结构化效应：宏观效应描述整个预测范围的行为，微观效应则刻画局部变化。我们通过一个结合基于 LLM 的发现与确定性代码验证的智能体流水线来构建这些标注。我们对时间序列基础模型（TSFM）和前沿模型进行了基准测试。

    arXiv:2610.17794v1 Announce Type: cross  Abstract: Contextual forecasting seeks to improve time series forecasting by incorporating forward-looking information, such as planned events, external conditions, and expert expectations. However, reliable evaluation remains difficult: existing benchmarks often have limited domain coverage, lack standardized history-future splits, or provide text that is not guaranteed to inform the future. We introduce GIFT-Eval-CTX, a benchmark that isolates whether forecasting methods can translate verified future information into accurate numerical trajectories. Built upon GIFT-Eval, GIFT-Eval-CTX contains 10,000 instances across 20 datasets. Each instance provides structured effects derived from the realized future: Macro effects describe horizon-wide behavior, while Micro effects specify localized changes. We construct these annotations with an agentic pipeline combining LLM-based discovery and deterministic code validation. We benchmark TSFMs, frontier 
    
[^341]: PotentialEP：基于平衡传播的CIFAR规模生成模型无反向传播训练

    PotentialEP: Backprop-Free Training of CIFAR-Scale Generative Models via Equilibrium Propagation

    [https://arxiv.org/abs/2610.14409](https://arxiv.org/abs/2610.14409)

    该论文提出PotentialEP方法，证明加入单个线性注入项的预测编码网络在弛豫过程中其可见层可天然携带能量匹配所需的梯度，从而实现无需反向传播的CIFAR规模生成模型训练，适配模拟神经形态硬件。

    

    使用扩散模型或流匹配模型生成图像，通常需要对速度场进行数百个连续步骤的积分。这种计算并不适合GPU，却非常适合模拟神经形态基底——在那里，一次快速、低功耗的物理弛豫即可替代整个计算序列。要实现这一点需要两样东西：一个是计算过程本身即为弛豫的生成算法，另一种是不依赖反向传播的训练方法，因为反向传播所需的全局梯度传输在模拟硬件中难以实现。能量匹配提供了前者，它通过在时间无关势能上进行梯度下降弛豫来采样——但获取该梯度下降所遵循的梯度本身仍需一次反向传播，且每个积分步骤都需要执行一次。我们证明，在能量函数中加入单个线性注入项的预测编码网络，会弛豫到一个其可见层天然携带该梯度的状态，且当注入强度较小时误差趋于消失。一个能量匹

    arXiv:2610.14409v2 Announce Type: replace  Abstract: Generating an image with a diffusion or flow-matching model typically involves integrating a velocity field for hundreds of sequential steps. That computation suits a GPU poorly and an analog neuromorphic substrate well, where one fast, low-power physical relaxation could replace the whole sequence. Two things are needed: a generative algorithm whose computation is a relaxation, and a way to train it without backpropagation, whose global gradient transport is hard to realise in analog. Energy Matching supplies the first, sampling by gradient-descent relaxation on a time-independent potential - but obtaining the gradient that descent follows is itself a backward pass, once per integration step. We prove that a predictive coding network with a single linear injection term added to its energy relaxes to a state whose visible layer carries that gradient inherently, with an error that vanishes for small injection strengths. An Energy Matc
    
[^342]: 骑行中电动滑板车骑行者酒精损害检测及误报控制

    In-Ride Alcohol-Impairment Detection in E-Scooterists with False-Alarm Control

    [https://arxiv.org/abs/2610.11783](https://arxiv.org/abs/2610.11783)

    本文提出一种利用车载惯性及油门传感器在电动滑板车骑行过程中实时检测骑行者酒精损害的新方法，并提供了可证明的误报率界限。

    

    共享电动滑板车服务已成为一种被广泛采用的城市交通方式。虽然大多数用户都能负责任地骑行，但酒精中毒是导致严重事故的最突出因素之一。然而，现有的应对措施仍仅限于单点反应测试和全面暂停服务的夜间禁令。本文提出了一种新方法：在行程进行过程中，由车载传感器对骑行者进行评估，一旦积累了足够的损害证据便立即发出警报。具体而言，我们提出了一种基于惯性和油门测量数据的检测器，并具有可证明的误报率界限。基于141次骑行的传感器数据实验（其中25名参与者分别在清醒状态及两种目标血液酒精浓度水平下骑行）证实该界限成立，而基线方法和消融模型要么超出该界限，要么损失检测性能，某些情况下还会延迟警报。在界限为0.023时，该检测器……

    arXiv:2610.11783v1 Announce Type: new  Abstract: Shared e-scooter services have become a widely adopted urban transport mode. While most users ride responsibly, alcohol intoxication stands out among the factors contributing to severe crashes. Nonetheless, countermeasures remain limited to single-point reaction tests and night bans that suspend the service altogether. This paper proposes a new approach in which onboard sensors evaluate the rider as the trip unfolds, raising an alarm as soon as enough evidence of impairment has accumulated. Specifically, we introduce a detector that operates on inertial and throttle measurements, with a provable bound on the rate of false alarms. Experiments on sensor data from 141 rides, in which 25 participants rode while sober and at two target blood alcohol concentration levels, confirm that the bound holds, whereas baselines and ablations either exceed it or lose detection performance, and in some cases delay the alarm. At a bound of 0.023, the dete
    
[^343]: DeepTopoClustering：基于四维点云的无监督地表过程分类体系推导用于地形监测

    DeepTopoClustering: Unsupervised Derivation of Surface Process Taxonomy from 4D Point Clouds for Topographic Monitoring

    [https://arxiv.org/abs/2610.09860](https://arxiv.org/abs/2610.09860)

    提出了一种无监督深度聚类框架DeepTopoClustering，通过将变化四维对象转化为GeoMorphogram分布序列并利用卷积自编码器与分层聚类目标学习潜在嵌入，从而从永久激光扫描点云中自动推导出地表变化过程的层次分类体系，实现地形变化监测。

    

    由永久激光扫描（PLS）获取的四维点云能够对动态地形环境中的地表变化进行精确的高频监测。然而，现有方法在将检测到的地表活动组织成有意义的过程类型方面仍然存在局限。我们提出了DeepTopoClustering（DTC），这是一个无监督框架，用于从基于对象的地表活动（即所谓的变化四维对象，4D-OBCs）中推导出分层过程分类体系。我们将每个4D-OBC转换为GeoMorphogram，这是一种表示空间有界的地表活动内地形变化时间演化的分布序列。卷积自编码器从GeoMorphogram中学习潜在嵌入，并通过分层深度聚类目标进行联合优化，从而将地表活动组织成层次结构。我们使用两个沙质海滩场地的四维数据集及其组合的专家标注来评估所学习到的层次结构。

    arXiv:2610.09860v1 Announce Type: cross  Abstract: 4D point clouds acquired by permanent laser scanning (PLS) enable accurate high-frequency monitoring of surface change in dynamic topographic environments. However, existing methods remain limited in organizing detected surface activities into meaningful process types. We propose DeepTopoClustering (DTC), an unsupervised framework for deriving a hierarchical process taxonomy from object-based surface activities, so-called 4D objects-by-change (4D-OBCs). We transform each 4D-OBC into a GeoMorphogram, a distributional sequence representing the temporal evolution of topographic change within a spatially bounded surface activity. A convolutional autoencoder learns latent embeddings from GeoMorphograms, which are jointly optimized using a hierarchical deep clustering objective to organize surface activities into a hierarchy. We evaluate the learned hierarchy using expert annotations on two 4D datasets of sandy beach sites and their combinat
    
[^344]: pass@k 无法衡量什么：评估后训练后的多样性与能力保持

    What pass@k Cannot Measure: Evaluating Diversity and Capability Retention after Post-Training

    [https://arxiv.org/abs/2610.07405](https://arxiv.org/abs/2610.07405)

    论文指出 pass@k 只反映解题概率而忽略输出分布的多样性，并通过实验证明 GRPO 与 RFT 两种后训练方法虽在 pass@k 上表现相似，却使多样性指标朝相反方向变化，说明仅用 pass@k 评估后训练效果是不充分的。

    

    pass@k，即模型在 k 次采样尝试内解决问题的比例，是该领域判断基于可验证奖励的强化学习（RL）后训练是否改进了模型的默认评估协议。在总体层面上，pass@k 仅取决于某个问题获得正确样本的概率，而没有考虑该概率在输出之间的分布方式。我们证明这一差距并非只是理论上的。使用组相对策略优化（GRPO）以及拒绝采样微调（RFT，即在模型自身最短的通过验证器验证的 rollout 上进行训练）在小学数学上训练 Qwen2.5-1.5B-Instruct，会使三种互补的多样性度量（token 级熵、答案级熵、每个提示的唯一答案数）朝相反方向移动，且每种方法各三个随机种子之间结果零重叠。即使仅限于通过验证器的正确补全，这一差距依然存在（在控制长度后，GRPO 产生的正确解答中的词汇多样性要低 15%）……

    arXiv:2610.07405v1 Announce Type: new  Abstract: pass@$k$, the fraction of problems a model solves within $k$ sampled attempts, is the field's default protocol for deciding whether reinforcement-learning (RL) post-training on verifiable rewards improved a model. At the population level, pass@$k$ depends only on a problem's probability of a correct sample, with no term for how it is distributed across outputs. We show this gap is not academic. Training Qwen2.5-1.5B-Instruct on grade-school math with Group Relative Policy Optimization (GRPO) and with rejection-sampling fine-tuning (RFT, training on the model's own shortest verifier-passed rollout) moves three complementary diversity measures (token-level entropy, answer-level entropy, unique answers per prompt) in opposite directions, with zero overlap across three seeds per arm. The gap survives restricting to verifier-correct completions only (lexical diversity among correct solutions is 15% lower for GRPO, after controlling for length
    
[^345]: ParaGeo：将副语言变化分解为共享的潜在几何结构

    ParaGeo: Decomposing Paralinguistic Variation into a Shared Latent Geometry

    [https://arxiv.org/abs/2610.03125](https://arxiv.org/abs/2610.03125)

    ParaGeo通过内容匹配分解方法证明，冻结语音语言模型内部存在跨语言内容稳定可复现的副语言属性共享低维潜在几何结构。

    

    语音的表达方式会同时随着所请求的副语言属性和语言内容而变化。我们提出了ParaGeo，一种在冻结语音语言模型中对副语言变化进行内容匹配分解的方法。合成音频token以固定的监听提示进行重放；汇集的键/值（K/V）表示经中心化处理后投影到一个共享的低维空间中。我们的GLM-4-Voice探测涵盖八个句子中来自12个基准家族的80个请求控制属性。使用全局拟合的校准基，基于该基的内容留出质心准确率达到9.49%，而置换基线仅为1.25%；同标签跨内容的余弦相似度为0.285，对照组仅为0.017，且两个条件置换检验均得到p = 0.001。另一个独立的十场景、六风格探测揭示了跨场景可复现的对比方向。静态、加性和时间干预产生了依赖于属性、层和调度方式的……

    arXiv:2610.03125v1 Announce Type: cross  Abstract: Speech delivery varies with both the requested paralinguistic attribute and the linguistic content. We introduce ParaGeo, a matched-content decomposition of paralinguistic variation in a frozen speech language model. Synthesized audio tokens are replayed with a fixed listening prompt; pooled key/value (K/V) representations are centered and projected into a shared low-dimensional space. Our GLM-4-Voice probe spans 80 requested controls from 12 benchmark families across eight sentences. With a globally fitted calibration basis, content-held-out centroid accuracy using this basis is 9.49% versus a 1.25% permutation baseline; same-label cross-content cosine similarity is 0.285 versus 0.017, and both conditional permutation tests yield p = 0.001. A separate ten-scenario, six-style probe reveals reproducible contrast directions across scenarios. Static, additive, and temporal interventions produce attribute-, layer-, and schedule-dependent r
    
[^346]: 基于熵正则最优传输的低预算主动学习

    Low-Budget Active Learning through Entropic Optimal Transport

    [https://arxiv.org/abs/2610.01199](https://arxiv.org/abs/2610.01199)

    本文提出以熵正则最优传输（Sinkhorn散度）作为核心集选择准则，在预训练自监督模型的特征空间中进行低预算主动学习的样本选择，兼具与维度无关的样本复杂度理论保证和计算高效性，可通过基于梯度的算法结合交换式局部搜索快速求解。

    

    我们研究低预算主动学习问题，即选取数量有限的点（核心集，coreset），使得模型仅在该子集上训练即可达到较高精度。这一问题在标注需要昂贵专家干预的场景中尤为重要，例如医学应用。我们利用从预训练自监督模型中提取的特征来表示数据，并直接在该特征空间中进行核心集选择。在本文中，我们采用熵正则最优传输，具体即Sinkhorn散度，作为核心集选择准则，这首先使我们能够获得与维度无关的样本复杂度结果，其次支持计算高效的梯度评估。这为使用基于梯度的算法快速计算候选解开辟了道路，并通过基于交换的局部搜索进一步提升解的质量，且对解的质量提供了保证。我们在图像基准数据集和医学数据上的实验验证了方法的有效性。

    arXiv:2610.01199v1 Announce Type: new  Abstract: We consider low-budget active learning, which consists of selecting a limited number of points, the coreset, such that a model can be trained to high accuracy on the selection only. This problem is particularly relevant in contexts where labeling requires costly expert intervention, as in medical applications. We leverage features extracted from a pretrained self-supervised model to represent the data, and perform coreset selection directly in this feature space. In this paper, we use entropic optimal transport, specifically the Sinkhorn divergence, as the coreset selection criterion, which first allows us to get dimension-free sample complexity results, and second admits computationally efficient gradient evaluations. This opens the way to using gradient-based algorithms to rapidly compute solution candidates, further improved by a swap-based local search, with guarantees on the solution quality. Experiments on image benchmarks and medi
    
[^347]: 群不变统计量决定嵌入几何：从巴赫到夜空的表示之调和分析

    Group-Invariant Statistics Determine Embedding Geometry: Harmonic Analysis of Representations from Bach to the Night Sky

    [https://arxiv.org/abs/2610.00647](https://arxiv.org/abs/2610.00647)

    该论文将语言模型嵌入几何的对称性理论从阿贝尔群的平移对称推广到任意群，证明只要词共现统计在群 G 下不变，学到的词嵌入就必然由 G 的不可约表示的矩阵元素构成，从而统一解释了圆形和“薯片状”等流形结构的来源。

    

    语言模型为月份、星期、地点等概念学习到的表示呈现出一致的几何结构：圆形和马鞍形的“薯片状”流形。近期研究将这些结构追溯到词共现统计中的平移对称性，并在共现仅依赖于概念所构成的阿贝尔格上距离时，推导出了所观察到的傅里叶几何。我们证明，更一般的对称性概念同样能给出具有结构的预测。考虑由任意有限群、紧群和齐性空间所定义的对称性，我们证明：只要某个词族的共现统计在群 G 下保持不变，学习到的词嵌入就由 G 的不可约表示的矩阵元素构成。当 G 为循环群时，便会出现圆形和薯片状结构，此时不可约表示正是傅里叶模。我们在三个实验中验证了这种不可约表示结构……

    arXiv:2610.00647v1 Announce Type: new  Abstract: The representations that language models learn for concepts such as months, weekdays, and places display consistent geometric structure: circles and saddle-shaped "Pringle" manifolds. Recent work traced these structures to $\textit{translation symmetry}$ in word co-occurrence statistics, deriving the observed Fourier geometry when co-occurrence depends only on distance on an abelian lattice of concepts. We demonstrate that more general notions of symmetry lead to equally structured predictions. Considering symmetries defined by arbitrary finite groups, compact groups, and homogeneous spaces, we prove that whenever the co-occurrence statistics of a word family are invariant under a group $G$, the learned word embeddings consist of matrix elements of the irreducible representations (irreps) of $G$. Circles and Pringles arise when $G$ is cyclic, in which case the irreps are Fourier modes. We verify the irrep structure in three experimental 
    
[^348]: 规划的同时学习解释：面向自动驾驶的规则对齐扩散规划

    Learning to Explain While Planning: Rule-Aligned Diffusion Planning for Autonomous Driving

    [https://arxiv.org/abs/2609.39995](https://arxiv.org/abs/2609.39995)

    提出规则对齐扩散规划器（RADP），通过在扩散训练目标中引入可微分驾驶规则，使自动驾驶规划器在专家数据稀缺的长尾场景下也能生成安全合规的轨迹，并提供规则层面的可解释性。

    

    扩散规划器在生成多模态轨迹方面展现出强大的能力。然而，现有方法主要依赖专家演示来拟合轨迹分布，学习场景、行为与轨迹之间的统计相关性，而未显式地对驾驶规则进行建模。在专家数据稀缺的长尾场景中，缺乏可供模仿的行为可能导致生成违反安全性或合规性要求的轨迹。此外，这些方法的生成过程缺乏规则层面的解释，难以确定是哪些规则驱动了轨迹调整、规则何时生效以及作用强度有多大，从而限制了故障诊断、安全验证和针对性改进。为解决这些局限性，我们提出了规则对齐扩散规划器（RADP），在训练过程中将可微分的驾驶规则融入扩散目标函数，将规则知识转化为内在的

    arXiv:2609.39995v1 Announce Type: new  Abstract: Diffusion planners exhibit strong capabilities in generating multimodal trajectories. However, existing methods primarily rely on expert demonstrations to fit trajectory distributions, learning statistical correlations among scenes, behaviors, and trajectories without explicitly modeling driving rules. In long-tail scenarios where expert data are scarce, the lack of behaviors to imitate may lead to trajectories that violate safety or compliance requirements. Moreover, their generation process lacks rule-level explanations, making it difficult to determine which rules drive trajectory adjustments, when they take effect, and how strongly they act, thereby limiting failure diagnosis, safety validation, and targeted improvement. To address these limitations, we propose the Rule-Aligned Diffusion Planner (RADP), which incorporates differentiable driving rules into the diffusion objective during training, turning rule knowledge into intrinsic 
    
[^349]: Mara Chain：重新思考失败——将其作为AI系统自动进化的垫脚石

    Mara Chain: Rethinking Failure as a Stepping Stone for AI System Auto-Evolution

    [https://arxiv.org/abs/2609.35855](https://arxiv.org/abs/2609.35855)

    提出Mara Chain方法，不丢弃被拒绝的候选方案，而是利用先前尝试积累的证据对其进行固定深度的迭代精炼，把失败转化为AI系统自动优化的垫脚石，避免重复相同的失败模式。

    

    优化已部署的AI系统越来越等同于编辑提示词、技能、工具框架和代码，而非模型权重。现有方法通常通过“提议-评估-选择”的流程来优化这些工件，即对候选配置进行评估，仅保留满足接受标准的候选。然而我们的分析表明，被丢弃的候选方案往往包含对后续优化至关重要的信息。丢弃它们会导致后续提案重复陷入相同的失败模式。我们提出Mara Chain，一种将被拒绝的候选转化为垫脚石的精炼流程。Mara Chain并不丢弃被拒绝的候选，而是将其保留，并利用先前尝试中积累的证据对其进行迭代精炼。该流程将每个精炼链限制在固定深度，并通过Pareto过滤的Top-N选择来约束候选池规模。在AppWorld技能优化、TerminalBench 2（摘要在此处截断）……

    arXiv:2609.35855v1 Announce Type: cross  Abstract: Optimizing deployed AI systems increasingly amounts to editing prompts, skills, harnesses, and code rather than model weights. Existing approaches commonly optimize these artifacts through propose-evaluate-select procedures, where candidate configurations are evaluated and only those meeting an acceptance criterion are selected. Yet our analysis shows that discarded candidates often contain information critical for subsequent optimization. Discarding them causes later proposals to revisit the same failure modes. We introduce Mara Chain, a refinement procedure that turns rejected candidates into stepping stones. Rather than discarding a rejected candidate, Mara Chain retains and iteratively refines it using evidence accumulated across preceding attempts. The procedure limits each refinement chain to a fixed depth and applies Pareto-filtered Top-N selection to bound the candidate pool. Across AppWorld skill optimization, TerminalBench 2.
    
[^350]: G$^3$-LoRA：基于梯度引导的分组LoRA来组织奖励加权视频数据

    G$^3$-LoRA: Organizing Reward-Weighted Video Data with Gradient-Guided Grouped LoRA

    [https://arxiv.org/abs/2609.35189](https://arxiv.org/abs/2609.35189)

    该论文提出G³-LoRA方法，通过探测奖励加权视频数据的类别级梯度、按残差梯度兼容性聚类并训练分组LoRA专家后经权重合并与在策略蒸馏整合，解决了异构奖励数据在文生视频后训练中更新方向不兼容的问题。

    

    在异构的奖励加权数据上对基础视频模型进行后训练，隐含地假设所有数据类别会引发相互兼容的更新。当这些类别对应不同的技能、领域或评估维度时，这一假设是脆弱的。我们在文生视频后训练中研究这一问题，其中VBench2.0的维度定义了数据分桶，外部多模态奖励流水线为样本分配权重。我们提出G$^3$-LoRA（梯度引导的分组LoRA），这是一种数据组织流程：探测由奖励加权视频样本引发的类别级梯度，去除共享的全局更新方向，依据残差梯度的兼容性对类别进行聚类，训练组特定的LoRA专家，并通过权重合并以及随后的在策略蒸馏将它们整合为一个适配器。我们通过将奖励加权的流匹配视为速度场回归来论证该流程的合理性：不兼容的奖励维度……

    arXiv:2609.35189v2 Announce Type: replace-cross  Abstract: Post-training foundation video models on heterogeneous reward-weighted data implicitly assumes that all data categories induce compatible updates. This assumption is fragile when categories correspond to different skills, domains, or evaluation dimensions. We study this problem in text-to-video post-training, where VBench2.0 dimensions define data buckets and an external multimodal reward pipeline assigns sample weights. We propose G$^3$-LoRA (Gradient-Guided Grouped LoRA), a data organization procedure that probes category-level gradients induced by reward-weighted video samples, removes the shared global update direction, clusters categories by residual gradient compatibility, trains group-specific LoRA experts, and consolidates them into one adapter by weight merging followed by on-policy distillation. We motivate this procedure by viewing reward-weighted flow matching as velocity-field regression: incompatible reward dimens
    
[^351]: ALDER：通过在世界中行动来发现世界的规律

    ALDER: Discovering the Laws of a World by Acting in It

    [https://arxiv.org/abs/2609.33728](https://arxiv.org/abs/2609.33728)

    ALDER通过主动设计并执行新实验来检验、区分和修订候选方程，从而在与世界的交互行动中发现显式、透明且可检验的世界规律。

    

    可靠的世界模型不仅应当预测未来状态，还应以显式、透明且可检验的形式（例如方程）来表达动作如何改变世界。然而，依赖固定轨迹集合的方法无法区分同样优秀的相互竞争的假设，而在固定的预定义候选集合上进行搜索的方法则无法发现初始假设空间之外的方程。我们提出了ALDER（行动引导的定律发现、评估与修订），一种主动提出新实验以测试和修订模型的方法。具体而言，ALDER提出参数化方程；数值优化器拟合其系数；独立的验证器在保留数据上对这些候选方程进行测试。为了区分相互竞争的有效假设，一个兼顾成本与安全的选择器以新实验的形式查询干预。由此产生的反例会更新证据账本，并引导下一次的结构修订。

    arXiv:2609.33728v2 Announce Type: replace  Abstract: Reliable world models should not only predict future states but express how actions change the world in an explicit, transparent and testable form, such as equations. Yet methods that rely on a fixed set of trajectories cannot distinguish equally good competing hypotheses, while searches over a fixed set of predefined candidates cannot discover equations outside the initial hypothesis space. We introduce ALDER (Action-guided Law Discovery, Evaluation, and Revision), a method that actively proposes novel experiments to test and revise models. Specifically, ALDER proposes parametric equations; a numerical optimizer fits their coefficients; an independent verifier tests these candidates on held-out data. To distinguish between competing valid hypotheses, a cost- and safety-aware selector queries interventions, in the form of novel experiments. The resulting counterexamples update the evidence ledger and guide the next structural revisio
    
[^352]: LocUS：基于头选择与子空间投影的定向激活引导方法

    LocUS: Head Selection and Subspace Projection for Targeted Activation Steering

    [https://arxiv.org/abs/2609.31122](https://arxiv.org/abs/2609.31122)

    提出 LocUS 方法，通过在解嵌矩阵中识别属性特定的线性子空间、将引导变换限制在该子空间并局部化到稀疏的注意力头子集，实现了更精准、对无关能力副作用更小的定向激活引导。

    

    激活引导是一种强大的免训练范式，可在推理时对大语言模型进行控制。然而，标准方法从对比数据中为每一层估计一个引导方向，并将其应用于该层的整个表示空间，这可能使干预与对比数据中存在的非目标属性相耦合，从而损害模型的无关能力。为缓解这一问题，我们提出了 LocUS（局部化解嵌引导，Localized Unembedding Steering），该方法将激活引导锚定到模型自身的输出词汇子空间中。通过在解嵌矩阵中识别特定属性的线性子空间，LocUS 施加了几何约束，将引导变换限制在特定子空间内，同时将其作用局部化到注意力头的稀疏子集上。研究在三个模型家族上，针对毒性缓解、情感重定向和谄媚抑制任务进行了广泛评估。

    arXiv:2609.31122v1 Announce Type: new  Abstract: Activation steering is a powerful training-free paradigm for controlling large language models at inference time. However, standard approaches estimate a per-layer steering direction from contrastive data and apply it on the layer's entire representation space, which may couple the intervention to off-target properties present in the contrastive data and degrade unrelated capabilities. To mitigate this issue, we introduce LocUS (Localized Unembedding Steering), a method which grounds activation steering to the model's own output vocabulary subspace. By identifying a property-specific linear subspace within the unembedding matrix, LocUS enforces a geometric constraint that restricts the steering transformation to a specific subspace and at the same time localizes its application to a sparse subset of attention heads. Extensive evaluations across three model families on toxicity mitigation, sentiment redirection and sycophancy suppression 
    
[^353]: 流形上基于回缩的梯度投影算法

    Retraction-Based Gradient Projection Algorithms on Manifolds

    [https://arxiv.org/abs/2609.30885](https://arxiv.org/abs/2609.30885)

    本文提出了黎曼流形上基于回缩的凸优化框架，建立了多种步长规则下基于回缩的梯度投影算法的收敛性结果，并成功应用于加权低秩逼近和图像补全问题。

    

    我们提出了一个在黎曼流形上进行基于回缩的凸优化的框架，其中包括回缩特定凸集的概念以及基于回缩的梯度投影算法。梯度投影算法的标准理论可以很容易地推广到该框架中。在该框架内，我们建立了采用各种步长规则的基于回缩的梯度投影算法的收敛性结果。作为应用，我们利用该框架研究了加权低秩逼近问题。我们还在图像补全任务上对我们的收敛性结果提供了数值验证。

    arXiv:2609.30885v1 Announce Type: cross  Abstract: We introduce a framework for retraction-based convex optimization on Riemannian manifolds, which includes a notion of retraction-specific convex sets and retraction-based gradient projection algorithms. The standard theory of gradient projection algorithms generalizes easily to this framework. Within this framework, we establish convergence results for retraction-based gradient projection algorithms with various stepsize rules. As an application, we use our framework to study the weighted low-rank approximation. We also provide numerical validation of our convergence results on the image completion task.
    
[^354]: 面向鲁棒多模态情感分析的可靠性感知跨样本增强

    Reliability-aware Cross-sample Enhancement for Robust Multimodal Sentiment Analysis

    [https://arxiv.org/abs/2609.30470](https://arxiv.org/abs/2609.30470)

    提出可靠性感知跨样本增强（RCE）框架，通过自适应变分信息瓶颈建模模态不确定性并抑制噪声，同时利用跨样本检索高置信度语义一致的邻居样本来增强表示，统一解决了多模态情感分析中的噪声干扰与模态缺失问题。

    

    多模态情感分析（MSA）旨在从文本、音频和视觉等多种模态中推断人类情感。在实际应用中，输入数据常常受到噪声干扰和模态缺失的影响，从而导致性能下降。现有方法通常孤立地应对这些挑战，限制了其在现实场景中的有效性。为了解决这一局限性，我们提出了一种可靠性感知跨样本增强（RCE）框架。具体而言，RCE首先引入自适应变分信息瓶颈来建模模态级的不确定性并执行质量感知的信息压缩，从而抑制不可靠模态中的冗余噪声。此外，我们设计了一种可靠性感知的跨样本增强策略，从大型候选池中检索高置信度、语义一致的邻居样本，以丰富和校准当前的表示，有效缓解了因模态缺失和低质量输入造成的信息不足问题。

    arXiv:2609.30470v1 Announce Type: new  Abstract: Multimodal Sentiment Analysis (MSA) aims to infer human emotions from multiple modalities such as text, audio, and vision. In practice, inputs are often corrupted by noise and missing modalities, which degrades performance. Existing methods typically address these challenges in isolation, limiting their effectiveness in realistic settings. To address this limitation, we propose a Reliability-aware Cross-sample Enhancement (RCE) framework. Specifically, RCE first introduces an adaptive variational information bottleneck to model modality-wise uncertainty and perform quality-aware information compression, thereby suppressing redundant noise in unreliable modalities. Furthermore, we design a reliability-aware cross-sample enhancement strategy that retrieves high-confidence, semantically consistent neighbors from a large candidate pool to enrich and calibrate current representations, effectively alleviating information deficiency caused by m
    
[^355]: 神经湍流闭合与切向耗散的适定性

    Well-posedness of neural turbulence closures and tangent dissipation

    [https://arxiv.org/abs/2609.19647](https://arxiv.org/abs/2609.19647)

    该文为神经湍流闭合建立了适定性理论，证明全局切向耗散——可通过强制非负切向扩散的精确积分构造或对切向反应违反施加惩罚来促进——能够保证解的存在性、唯一性以及后验误差与先验残差之间的全局逆敏感度界。

    

    神经湍流闭合定义了一个新的边值问题 R(U)=N(U)+F(U)=0，其耦合雅可比矩阵为 J(U)=N′(U)+F′(U)，其中 N 为原始平均流算子，F 为学习得到的闭合项。我们建立了全局切向耗散的两个结论：对于单调的原始算子，由原始算子与闭合项共同提供的正的一致裕度保证了存在性、唯一性，以及将后验解误差与先验残差联系起来的全局逆敏感度界；对于一般的原始算子，耗散性闭合项不会使切向耗散变差，但仅凭这一点并不能保证唯一性。切向耗散同时依赖于扩散与反应两项，我们研究了两种互补的促进方式：（1）一种精确积分构造，在不约束反应项的情况下强制非负切向扩散；（2）在采样状态处对切向反应违反施加惩罚。

    arXiv:2609.19647v1 Announce Type: cross  Abstract: A neural turbulence closure defines a new boundary-value problem, $R(U)=N(U)+F(U)=0$, with a coupled Jacobian $J(U)=N'(U)+F'(U)$, where $N$ is the original mean-flow operator and $F$ the learned closure. We establish two consequences of global tangent dissipation. For a monotone original operator, a positive uniform margin supplied by the original operator and closure together guarantees existence, uniqueness and a global inverse-sensitivity bound relating a posteriori solution error to the a priori residual. For a general original operator, a dissipative closure cannot worsen tangent dissipation, but this alone does not guarantee uniqueness. Tangent dissipation depends on both diffusion and reaction. We study two complementary ways to promote it: (1) an exact-integral construction enforcing non-negative tangent diffusion while leaving reaction unconstrained, and (2) a penalty on tangent-reaction violations at sampled states. Tangent d
    
[^356]: QuanText：在文本数据共享中保护数据集级秘密

    QuanText: Protecting Dataset-Level Secrets in Textual Data Sharing

    [https://arxiv.org/abs/2609.17995](https://arxiv.org/abs/2609.17995)

    QuanText提出了一种无需训练、与大语言模型无关的文本随机量化数据发布机制，能够在保护文本数据集中数据集级全局秘密（如敏感属性比例）的同时保持数据效用，弥补了差分隐私对聚合属性保护不足的缺陷。

    

    自然语言数据集支持许多下游应用和研究工作，但发布文本可能会暴露底层数据源的敏感全局属性，例如与特定性别、诊断或政治立场相关的记录比例。现有工作主要集中于恢复此类全局属性的属性推断攻击，而保护这些数据集级秘密的防御方法仍然有限。差分隐私虽然在保护个体记录方面有效，但对聚合属性只能提供较弱的保护。我们提出了文本随机量化，这是一种无需训练且与大语言模型无关的数据发布机制，能够在保持数据效用的同时保护文本数据集中的全局秘密。给定一个数据集级秘密，例如具有特定诊断的记录比例，以及需要保持其效用的属性，例如主题……

    arXiv:2609.17995v1 Announce Type: new  Abstract: Natural-language datasets support many downstream applications and research studies, but releasing text can reveal sensitive global properties of the underlying data source, such as the proportion of records associated with a particular gender, diagnosis, or political stance. Existing work has largely focused on property inference attacks that recover such global properties, while defenses for protecting these dataset-level secrets remain limited. Differential privacy, although effective for protecting individual records, provides only weak protection for aggregate properties. We propose Randomized Quantization for Text (QuanText), a training-free and large-language-model-agnostic data release mechanism that protects global secrets in textual datasets while preserving data utility. Given a dataset-level secret, such as the proportion of records with a particular diagnosis, and attributes whose utility should be preserved, such as topic a
    
[^357]: MoveBench：全球尺度野生动物运动预测基准

    MoveBench: A Benchmark for Global-Scale Wildlife Movement Forecasting

    [https://arxiv.org/abs/2609.15780](https://arxiv.org/abs/2609.15780)

    该论文提出了首个大规模概率性野生动物运动预测基准MoveBench，涵盖127个国家110个物种的260万个GPS定位点及16亿环境栅格数据，并提出概率评估协议，揭示现有预测方法在野生动物轨迹预测上泛化能力不足。

    

    理解和预测野生动物运动对生态学和保护工作至关重要。虽然轨迹预测技术在人类和车辆运动预测方面已取得进展，但野生动物轨迹带来了独特的挑战：它们在空间上不受约束、高度随机，并受环境条件的影响。我们提出了MoveBench，这是首个大规模概率性野生动物运动预测基准，包含来自127个国家、110个物种、800多个个体的260万个GPS定位点，并配有16亿个环境栅格瓦片，涵盖160个已知或被推测会影响动物运动的协变量。我们提出了一种针对运动轨迹预测的概率评估协议，以解决点预测指标在处理本质上随机现象时的局限性。通过对四种方法家族在多个时间和空间尺度上的全面实证评估，我们发现：（1）现有预测方法…

    arXiv:2609.15780v1 Announce Type: new  Abstract: Understanding and predicting wildlife movement is critical for ecology and conservation. While trajectory forecasting has advanced for human and vehicle movement, wildlife trajectories present distinct challenges: they are unconstrained in space, highly stochastic, and influenced by environmental conditions. We introduce MoveBench, the first large-scale benchmark for probabilistic wildlife movement forecasting, containing 2.6M GPS locations from 800+ individuals across 110 species in 127 countries, paired with 1.6B environmental raster tiles capturing 160 covariates known or hypothesized to influence movement. We propose a probabilistic evaluation protocol for movement trajectory forecasts, addressing limitations of point-prediction metrics for inherently stochastic phenomena. Through comprehensive empirical evaluation of four method families across multiple temporal and spatial scales, we reveal that: (1) existing predictive methods gen
    
[^358]: CoVeR：面向视觉语言模型多视角3D推理的基于覆盖度的Token剪枝方法

    CoVeR: Coverage-Based Token Pruning for Multi-View 3D Reasoning in VLMs

    [https://arxiv.org/abs/2609.08345](https://arxiv.org/abs/2609.08345)

    提出CoVeR，一种无需训练、仅依据token坐标的空间覆盖度进行确定性视觉token剪枝的方法，解决多视角3D推理中冗余token过多及现有剪枝方法覆盖不足的问题。

    

    将3D场景表示为多视角图像，可以让2D视觉语言模型通过复用预训练先验来进行3D推理，从而规避标注3D数据稀缺的问题。然而，这种方式会产生数千个冗余的视觉token，其成本随视角数量不断增长。现有的视觉token剪枝方法分为两类，在3D多视角场景下各有局限。基于学习的重要性方法通过注意力或编码器特征对token进行排序；由于这类场景中的冗余本质上是空间性的，这些方法会保留来自少数显著区域的近似重复token，导致场景的大部分区域未被表示。体素化方法虽改善了空间覆盖度，但无法强制执行精确的token预算，且随着多视角观测在3D空间中重叠而饱和，使保留率远低于目标。我们证明了空间覆盖度与3D推理性能相关，并提出了CoVeR，一种确定性的、无需训练的选择器，仅使用token坐标，无需任何学习信号。

    arXiv:2609.08345v1 Announce Type: cross  Abstract: Representing a 3D scene as multi-view images allows 2D VLMs to reason in 3D by reusing priors from pre-training, sidestepping the scarcity of annotated 3D data. However, it produces thousands of redundant visual tokens whose cost grows with every view. Existing visual token pruners fall into two families, each limited in the 3D multi-view setting. Learned importance methods rank tokens by attention or encoder features; because redundancy here is fundamentally spatial, they keep near-duplicate tokens from a few prominent regions and leave most of the scene unrepresented. Voxelization methods improve spatial coverage but cannot enforce an exact token budget and saturate as multi-view observations overlap in 3D, capping retention well below the target. We show that spatial coverage is associated with 3D reasoning performance and introduce CoVeR, a deterministic, training-free selector that uses only token coordinates, with no learned sign
    
[^359]: 面向模型感知紧凑语义检索的俄罗斯套娃哈希表示

    Matryoshka Hash Representations for Model-Aware Compact Semantic Retrieval

    [https://arxiv.org/abs/2609.07276](https://arxiv.org/abs/2609.07276)

    该论文提出俄罗斯套娃式哈希表示，使同一个压缩编码的各长度前缀均可直接检索，从而让检索系统无需重新编码语料库就能灵活地在不同字节预算下切换效率与质量的权衡点。

    

    检索增强生成（RAG）依赖于稠密检索：每篇文档被存储为一个学习到的向量，查询通过在该向量空间中寻找最近邻来得到回答。在语料库规模下，为每篇文档保存一个全精度向量是索引的主要开销，因此检索系统将每个向量替换为几字节的短编码——这一步称为量化。标准的量化器（如乘积量化 PQ）会选择最能重构原始向量的编码。如果一个编码能同时服务多个字节预算，它将更加有用：当它的各个短前缀均可直接检索时，部署方无需重新编码整个语料库即可设定效率与质量的工作点。但在单一目标下训练所有前缀，会使得前面的比特成为多个预算之间的折中——短编码性能提升的同时，全宽编码的性能却会下降。量化到低位表示（如二进制编码），进一步……

    arXiv:2609.07276v1 Announce Type: cross  Abstract: Retrieval-augmented generation (RAG) depends on dense retrieval: each document is stored as a learned vector, and a query is answered by finding its nearest neighbors in that vector space. Keeping one full-precision vector per document is the dominant index cost at corpus scale, so retrieval systems replace each vector with a short code of a few bytes---a step called quantization. Standard quantizers such as product quantization (PQ) pick the code that reconstructs the original vector most closely.   A single code is even more useful if it serves several byte budgets at once: when its short prefixes are each directly searchable, a deployment can set its efficiency--quality operating point without re-encoding the corpus. But training all prefixes under one objective makes the early bits a compromise across budgets---short codes improve while the full-width code degrades. Quantization to low-bit representation, such as binary codes, furt
    
[^360]: 解空间异质性塑造偏微分方程联邦学习的动力学

    Solution-space heterogeneity shapes federated learning dynamics across partial differential equations

    [https://arxiv.org/abs/2609.05012](https://arxiv.org/abs/2609.05012)

    该论文提出解空间 PDE-Dirichlet 协议，为偏微分方程联邦学习提供了可迁移的非独立同分布数据定义，推导出分配异质性与 Dirichlet 浓度的精确反比关系，并揭示了解空间异质性驱动梯度分歧与参数发散的动力学机制。

    

    联邦科学机器学习使各机构能够在不集中本地物理数据的前提下训练神经代理模型，然而针对偏微分方程（PDE）的研究缺乏一个可迁移的非独立同分布数据定义。现有协议依据方程特定的规则对坐标、系数、边界条件或几何形状进行划分。在此，我们提出解空间 PDE-Dirichlet 协议，该协议将连续的监督响应转换为可复用的解分箱，并通过在这些分箱几何结构上的最优传输来量化客户端之间实际实现的分离程度。我们推导出了总体分配异质性与 Dirichlet 浓度之间的精确反比关系，并建立了响应异质性诱导梯度分歧、局部更新离散以及参数发散的条件。在七个受控和公开的 PDE 任务上，三个（摘要内容在此处截断）

    arXiv:2609.05012v1 Announce Type: new  Abstract: Federated scientific machine learning enables institutions to train neural surrogates without centralizing local physical data, yet studies of partial differential equations (PDEs) lack a transferable definition of non-independent and identically distributed data. Existing protocols partition coordinates, coefficients, boundary conditions, or geometries according to equation-specific rules. Here, we introduce solution-space PDE-Dirichlet, a protocol that converts continuous supervised responses into reusable solution bins and quantifies the realized separation between clients through optimal transport over the geometry of these bins. We derive an exact inverse relation between population allocation heterogeneity and the Dirichlet concentration, and we establish conditions under which response heterogeneity induces gradient disagreement, local-update dispersion, and parameter divergence. Across seven controlled and public PDE tasks, three
    
[^361]: 显微镜即掩码：来自冷冻电子断层扫描前向模型的特权视图与标签

    The microscope is the mask: privileged views and labels from a cryo-ET forward model

    [https://arxiv.org/abs/2609.04325](https://arxiv.org/abs/2609.04325)

    该论文提出CARNIVAL模型，巧妙利用冷冻电子断层扫描前向模型模拟产生的损坏配对视图作为自监督学习信号，并将模拟中蛋白质的位置和身份等特权信息融入模型架构与损失函数，无需微调即可在真实断层图上完成蛋白质分类与检测。

    

    我们探索使用模拟数据来训练一个模型，用于对在有限倾斜角度下采集图像重建、且受测量算子严重损坏的拥挤冷冻电子断层扫描体数据中的蛋白质进行标注。首先，我们利用前向模型施加的损坏来生成完全相同场景的特定领域增强配对视图，用于实现集成到LeJEPA自监督训练框架中的不变性目标。其次，我们利用来自模拟流程的额外信息（如模拟体数据中蛋白质的位置和身份）来指导模型的架构设计和损失函数，使得语义信息在生成的密集特征体中定位于蛋白质所在位置。所得到的模型CARNIVAL无需微调即可在真实断层图的分类和检测任务上进行评估，评估所用的基准数据集包含多种蛋白质类型。

    arXiv:2609.04325v1 Announce Type: cross  Abstract: We explore the use of simulated data for training a model for protein annotation in crowded cryo-electron tomography volumes reconstructed from images collected at limited tilt angles and severely corrupted by the measurement operator. Firstly, we leverage the corruptions imposed by the forward model to generate domain-specific augmented paired views of the exact same scene for an invariance objective integrated into the LeJEPA self-supervised training framework. Secondly, we use additional information from the simulation pipeline such as the positions and identity of proteins in the simulated volumes to inform the architecture of the model and the loss function, so that semantic information is localised at protein positions in the resulting dense feature volume. The resulting model, CARNIVAL, is evaluated without finetuning on classification and detection tasks in real tomograms, using a benchmark dataset containing multiple protein t
    
[^362]: 基于Bures-Uhlmann几何的面向异构噪声客户端的量子联邦学习

    Quantum Federated Learning Based on Bures--Uhlmann Geometry for Heterogeneous Noisy Clients

    [https://arxiv.org/abs/2608.28379](https://arxiv.org/abs/2608.28379)

    该论文提出将参数空间几何从纯态扩展到噪声客户端实际制备的混合态，利用混合态几何张量的实部（Bures度量）作为局部预条件子、虚部（平均Uhlmann曲率）构建动态聚合规则，从而有效应对量子联邦学习中噪声量子设备的数据与硬件异构性问题。

    

    量子联邦学习使量子设备之间能够在不共享原始数据的情况下协同训练模型，但它面临着噪声量子设备固有的数据与硬件异构性问题。利用量子几何张量是一种自然的解决方案，然而纯态方法和对角近似会丢弃编码参数不可兼容性的关联信息。为解决这一问题，我们将参数空间几何扩展到噪声客户端实际制备的混合态。所得到的混合态几何张量的实部是Bures度量，它衡量物理状态在参数变化下的变化速度；虚部是平均Uhlmann曲率，它量化了同时估计多个参数的不可兼容性。据此，我们采用Bures度量作为局部预条件子，并利用平均Uhlmann曲率开发了一种动态的可达精度聚合规则……

    arXiv:2608.28379v1 Announce Type: cross  Abstract: Quantum federated learning enables collaborative model training across quantum devices without sharing raw data, and it faces the data and hardware heterogeneity inherent to noisy quantum devices. Utilizing the quantum geometric tensor is a natural remedy, yet pure-state approaches and diagonal approximations discard the correlations that encode parameter incompatibility. To address this, we extend the parameter-space geometry to the mixed states that noisy clients actually prepare. The real part of the resulting mixed-state geometric tensor is the Bures metric, which measures how fast the physical state changes under parameter variation, and the imaginary part is the mean Uhlmann curvature, which quantifies the incompatibility of estimating multiple parameters simultaneously. Accordingly, we employ the Bures metric as a local preconditioner and use the mean Uhlmann curvature to develop an achievable-precision aggregation rule that dyn
    
[^363]: 连续对抗平均流迁移

    Continuous Adversarial MeanFlow Transfer

    [https://arxiv.org/abs/2608.19540](https://arxiv.org/abs/2608.19540)

    该论文提出MeanFlow-Transfer方法，通过统一速度表示和对抗训练，同时解决跨领域适应和生成器加速问题，使异构预训练模型能高效迁移到新领域。

    

    摘要：在有限数据下，针对新领域训练快速生成器仍面临两个挑战。首先，将预训练的扩散或流模型适应到新领域时，其昂贵的多步采样问题未得到解决，且现有加速方法与源参数化（如ε、x、v或u）绑定，导致异构预训练模型缺乏统一的加速目标。其次，虽然对抗性精炼已被证明对少步质量有效，但其仅针对瞬时速度流设计，不适用于MeanFlow（MF）模型预测的有限区间平均速度。我们解决了这两个问题。我们提出MeanFlow-Transfer，该方法将异构源输出映射到共享速度表示，利用源权重初始化MF生成器，并在目标域上优化MF目标。这统一了适应和加速过程，在广泛的模型范围内实现单一训练循环。

    arXiv:2608.19540v1 Announce Type: new  Abstract: Training fast generators on new domains with limited data remains challenging for two reasons. First, adapting a pretrained diffusion or flow model to a new domain leaves its costly multi-step sampling unaddressed, and existing acceleration methods are tied to the source parameterization--$\epsilon$, $x$, $v$, or $u$--leaving heterogeneous pretrained models with no common acceleration target. Second, while adversarial refinement is proven effective for few-step quality, it is formulated only for instantaneous-velocity flows, not for the finite-interval average velocities that MeanFlow (MF) models predict. We address both problems. We propose MeanFlow-Transfer, which maps heterogeneous source outputs into a shared velocity representation, uses it to initialize an MF generator from the source weights, and optimizes an MF objective on the target domain. This unifies adaptation and acceleration in a single training loop across a broad range 
    
[^364]: 跨视角对应是一种测量干预：用于智能体评估与信用分配的双向验证

    Cross-View Correspondence Is a Measurement Intervention: Two-Sided Validation for Agent Evaluation and Credit Assignment

    [https://arxiv.org/abs/2608.17713](https://arxiv.org/abs/2608.17713)

    本文提出跨视角对应关系应被视为测量干预，并开发了包含双向验证、全最优识别和不确定性传播的三部分审计框架，以确保智能体评估和信用分配的可靠性。

    

    arXiv:2608.17713v1 公告类型：新论文 摘要：智能体评估和基于轨迹的学习通常通过事后对应关系（被视为中性预处理）比较不同变换视角下的输出。我们证明这种对应关系是一种测量干预：省略它可能制造敏感性，过度激进的映射可能制造不变性，而多个最优对应关系可能导致机制标签和有符号的学习信用无法识别。我们开发了一个有效性理论和审计框架，包含三个组成部分：干扰移除和响应保留的双向验证、下游结论的全最优识别，以及有效性确立后的不确定性传播。我们刻画了响应保留干扰移除的线性可行性边界，计算了精确最优对应集合上的尖锐范围，并给出了一种无分布证书，仅当所有精确最优解在非零符号上一致时，才保留信用坐标。

    arXiv:2608.17713v1 Announce Type: new  Abstract: Agent evaluations and trace-based learning often compare outputs across transformed views through a post-response correspondence treated as neutral preprocessing. We show that this correspondence is a measurement intervention: omitting it can manufacture sensitivity, an over-aggressive map can manufacture invariance, and multiple optimal correspondences can leave mechanism labels and signed learning credit unidentified. We develop a validity theory and audit with three components: two-sided validation of nuisance removal and response preservation, all-optima identification of downstream conclusions, and uncertainty propagation after validity is established. We characterize the linear feasibility boundary for response-preserving nuisance removal, compute sharp ranges over exact-optimum correspondence sets, and give a distribution-free certificate that retains a credit coordinate only when all exact optima agree on its nonzero sign. Across
    
[^365]: Abra：扩展扩散图像训练

    Abra: Scaling Diffusion Image Training

    [https://arxiv.org/abs/2608.17286](https://arxiv.org/abs/2608.17286)

    本文通过 Abra 模型在跨越三个数量级的计算预算下系统研究了文本到图像扩散模型的扩展定律，发现其计算最优数据需求是语言模型的十倍，且对过度训练具有鲁棒性，并证明可预测性延伸到生成质量。

    

    arXiv:2608.17286v1 公告类型：新  摘要：计算最优扩展定律指导着前沿语言模型的训练，但在视觉生成领域仍 largely 未被探索。我们使用 Abra（一个受控的流匹配变换器家族）对文本到图像扩散模型进行了系统的扩展定律研究，该模型在跨越三个数量级的计算量（$10^{19}$ 到 $10^{22}$ FLOPs）下训练，达到了比以往工作显著更大的计算预算。我们证明扩散模型像语言模型一样可预测地扩展，但需要更多的数据来达到最优训练：计算最优性出现在大约每个参数 $200$ 个图像令牌时，是 LLM 的 Chinchilla 计算最优处方的十倍。我们表明，与语言模型不同，扩散模型对过度训练具有鲁棒性，实践者应倾向于更多数据而非更大模型。最后，我们表明这种可预测性不仅延伸到训练损失，还延伸到生成质量。

    arXiv:2608.17286v1 Announce Type: new  Abstract: Compute-optimal scaling laws guide the training of frontier language models yet remain largely unexplored for visual generation. We present a systematic scaling law study for text-to-image diffusion models using Abra, a controlled family of flow-matching transformers trained across three orders of magnitude worth of compute ($10^{19}$ to $10^{22}$ FLOPs), reaching significantly larger compute budgets than previous works. We demonstrate that diffusion models scale just as predictably as language models but require far more data to train optimally: compute optimality occurs at approximately $200$ image tokens per parameter, ten times the Chinchilla compute-optimal prescription for LLMs. We show that unlike language models, diffusion models are robust to overtraining and that practitioners should err on the side of more data rather than a larger model. Finally, we show that this predictability extends beyond training loss to generative qual
    
[^366]: 基于任务锚定的预训练模型持续学习表示塑造

    Task-Anchored Representation Shaping for Pre-Trained Model-Based Continual Learning

    [https://arxiv.org/abs/2608.16345](https://arxiv.org/abs/2608.16345)

    TAILS通过固定任务锚作为持久参考，将样本特征与累积知识进行关联，从而在不依赖任务特定路径的情况下提升跨任务预测的可靠性。

    

    arXiv:2608.16345v1 公告类型：新 摘要：预训练模型（PTMs）通过提供稳定的表示，为持续学习奠定了坚实基础，便于对新任务进行轻量级适应。然而，良好适应每个任务并不能确保对所有已学习任务的可靠推断。由于任务边界往往是人为设定的且在语义上相互纠缠，即使具有强大的PTM特征，来自未知任务的输入仍可能保持模糊性，这使得跨任务预测成为关键瓶颈。我们提出了任务锚定推断潜在塑造（TAILS），这是一种轻量级的后PTM模块，可集成到各种持续学习器中，并通过解耦步骤进行优化。TAILS使用固定任务锚作为累积知识的持久参考。它解释每个样本相对于这些参考的特征表示，然后将跨任务的相关证据组合成潜在回忆。它不是选择任务特定路径或调整分类器输出，而是...

    arXiv:2608.16345v1 Announce Type: new  Abstract: Pre-trained models (PTMs) provide a strong foundation for continual learning by offering stable representations that facilitate lightweight adaptation to new tasks. However, adapting well to each task does not ensure reliable inference over all learned tasks. Since task boundaries are often artificial and semantically entangled, an input from an unknown task can remain ambiguous even with strong PTM features, making cross-task prediction a key bottleneck. We propose Task-Anchored Inference Latent Shaping (TAILS), a lightweight post-PTM module that can be integrated into diverse continual learners and optimized through a decoupled step. TAILS uses fixed task anchors as persistent references to accumulated knowledge. It interprets each sample's feature representation relative to these references, then composes relevant evidence across tasks into latent recall. Rather than selecting a task-specific path or adjusting classifier outputs, TAIL
    
[^367]: 反事实世界，真实诊断：利用数据飞轮、因果薄弱点挖掘与阶段定位强化学习训练诊断型大语言模型

    Counterfactual Worlds, Real Diagnosis: Training Diagnostic LLMs with Data Flywheels, Causal Weakness Mining, and Stage-Localized RL

    [https://arxiv.org/abs/2608.03674](https://arxiv.org/abs/2608.03674)

    该论文提出DiagLoop框架，将一次性编写的成文化物理关系或临床指南转化为反事实世界的监督信号，并结合因果薄弱点挖掘与阶段定位强化学习，训练出可本地部署、具备可验证因果推理能力的诊断型大语言模型。

    

    诊断模型必须论证其结论是如何从证据中推导而来的，因为诊断结果将指导维修和治疗。同时，敏感数据和延迟约束也倾向于本地化部署。然而，训练一个可本地部署的大语言模型十分困难：严重案例稀缺，病历记录中很少包含推理路径，且来自一种配置的数据难以迁移到另一种配置。我们提出DiagLoop，它将针对每个机制族一次性编写完成的成文化物理关系或临床指南，转化为超越已记录案例的监督信号。一个仅用于训练的教师模型通过改变原因、上下文和观察结果来生成反事实世界，而一个独立的混合检查器则判定哪些世界是可采纳的。随后，学生模型通过症状抽象、因果链构建和根因归因来回答每个反事实世界。附加在这些阶段上的评判标准能够定位学生模型最早的失败点；对于非终结性失败，一个有界（摘要在此处截断）

    arXiv:2608.03674v2 Announce Type: replace  Abstract: Causal diagnostic models must justify how their conclusions follow from the evidence because diagnoses guide repairs and treatments. Sensitive data and latency constraints also favor local deployment. Training a locally deployable LLM is difficult, however: serious cases are scarce, records rarely contain reasoning paths, and data from one configuration transfer poorly to another. We present DiagLoop, which turns codified physical relations or clinical guidelines, authored once per mechanism family, into supervision beyond recorded cases. A training-only teacher proposes counterfactual worlds by varying causes, contexts, and observations, while a separate hybrid checker decides which worlds are admissible. A student model then answers each world through symptom abstraction, causal-chain construction, and root-cause attribution. Criteria attached to these stages locate the student's earliest failure; for a nonterminal failure, a bound
    
[^368]: CausalOPD：面向因果链推理的首错步骤课程式在线过程蒸馏

    CausalOPD: First-Wrong-Step Curriculum Online Process Distillation for Causal Chain Reasoning

    [https://arxiv.org/abs/2608.03673](https://arxiv.org/abs/2608.03673)

    提出CausalOPD框架，通过课程式在线过程蒸馏定位并纠正因果链推理中学生模型的首个错误步骤，将大语言模型蒸馏为可本地部署的小模型并防止早期过程级错误沿推理链累积放大。

    

    许多关键的推理任务，包括临床诊断、法律判决推理和工业故障诊断，都具有共同的结构：因果归因是通过一个步骤相互依赖的链条达成的，其中每个阶段都约束着下一个阶段。早期错误会沿着链条传播，而通过无效推理得出的正确结论则会逃过仅关注结果的评估。大型语言模型擅长此类多步因果推理，但出于隐私、延迟和可控性的需求，人们希望将其蒸馏为可本地部署的小模型。标准的轨迹模仿方法无法在学生模型自身的采样分布上纠正过程层面的错误，导致早期错误在因果链中不断累积放大。我们提出了 CausalOPD，一个面向步骤依赖因果推理的课程式在线过程蒸馏框架。CausalOPD 首先利用来自知识增强（摘要在此处截断）的推理轨迹对学生模型进行冷启动……

    arXiv:2608.03673v2 Announce Type: replace  Abstract: Many critical reasoning tasks, including clinical diagnosis, legal judgment reasoning, and industrial fault diagnosis, share a common structure: a causal attribution is reached through a step-dependent chain in which each stage constrains the next. An early error propagates through the chain, and a correct conclusion reached via invalid reasoning evades outcome-only evaluation. Large language models excel at such multi-step causal reasoning, yet privacy, latency, and controllability requirements motivate distilling them into locally deployable small models. Standard trajectory-imitation methods do not correct process-level errors on the student's own rollout distribution, allowing early-stage mistakes to compound through the causal chain. We propose CausalOPD, a curriculum online process distillation framework for step-dependent causal reasoning. CausalOPD first cold-starts the student with reasoning trajectories from a knowledge-aug
    
[^369]: 乌尔都语文本转语音系统在四种语音领域中的领域特定评估

    Domain-Specific Evaluation of Urdu Text-to-Speech Systems across Four Speech Domains

    [https://arxiv.org/abs/2608.02235](https://arxiv.org/abs/2608.02235)

    本文对四个公开可用的乌尔都语TTS系统在正式、会话、文学和情感四种语音领域进行了多指标领域特定评估，发现商业系统整体可懂度最佳，且各系统质量随文本领域不同而显著变化。

    

    乌尔都语神经文本转语音（TTS）技术的最新进展使得多个系统可供使用，涵盖从开放研究模型到商业云服务。然而，已发表的乌尔都语TTS评估仅报告每个系统的单一总体得分，并未考察语音质量如何随所朗读文本类型的变化而变化。本文提出了一项领域特定、多指标的评估，在四种语音领域（正式、会话、文学/讲故事和情感）上对四个公开可用的系统（MMS-TTS、Indic Parler-TTS、微软Edge TTS和Google Gemini TTS）进行评估。每个系统合成相同的240个乌尔都语句子，将所得的960条合成语音与相同句子的自然录音进行比较，比较指标包括基于ASR的可懂度、自动MOS预测、说话人嵌入相似度、梅尔倒谱失真和F0误差，并辅以由乌尔都语母语听者参与的听力测试。商业系统的可懂度最高……

    arXiv:2608.02235v2 Announce Type: replace  Abstract: Recent advances in neural text-to-speech (TTS) have made several systems available for Urdu, ranging from open research models to commercial cloud services. Published evaluations of Urdu TTS, however, report one overall score per system and do not examine how quality changes with the kind of text being spoken. A domain-specific, multi-metric evaluation of four publicly available systems (MMS-TTS, Indic Parler-TTS, Microsoft Edge TTS and Google Gemini TTS) is presented across four speech domains: Formal, Conversational, Literary/Storytelling and Emotional. Every system synthesises the same 240 Urdu sentences, and the resulting 960 utterances are compared with natural recordings of the same sentences using ASR-based intelligibility, automatic MOS prediction, speaker-embedding similarity, mel-cepstral distortion and F0 error, complemented by a listening test with native Urdu listeners. The commercial systems were the most intelligible o
    
[^370]: 面向可塑性保持的KL正则化：大语言模型强化学习中的能力保持

    Toward Plasticity-Preserving KL Regularization for Capability Retention in LLM Reinforcement Learning

    [https://arxiv.org/abs/2608.01743](https://arxiv.org/abs/2608.01743)

    提出了正确性条件KL正则化（CoKL），将能力保持约束从完整输出分布缩小到以正确性为条件的响应分布，从而在保留基座模型已有能力的同时最小化对学习新任务的干扰。

    

    强化学习（RL）已成为大语言模型（LLM）后训练的核心范式，但针对新目标的优化可能会降低基座模型中已有的能力。KL正则化被广泛用于通过约束策略向参考模型漂移来缓解这种遗忘。然而，标准的全策略KL正则化会约束整个响应分布，可能不必要地限制探索和目标任务的学习。这引出了一个自然的问题：能否用更精确的约束来保留现有能力，同时最小化对学习新任务的干扰？为此，我们提出了正确性条件KL正则化，这是一个条件正则化框架，将能力保持约束从完整的输出分布缩小到以正确性为条件的响应分布。我们使用前向KL散度对CoKL进行了实例化，并推导出实用的……

    arXiv:2608.01743v2 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) has become a central paradigm for large language model (LLM) post-training, but optimization toward new objectives can degrade capabilities already present in the base model. KL regularization is widely used to mitigate such forgetting by constraining policy drift toward a reference model. However, standard full-policy KL regularization constrains the entire response distribution and may unnecessarily restrict exploration and target-task learning. This raises a natural question: can a more precise constraint preserve existing capabilities while minimizing interference with learning new tasks? To this end, we propose Correctness-Conditioned KL Regularization (CoKL), a conditional regularization framework that narrows the preservation constraint from the full output distribution to correctness-conditioned response distributions. We instantiate CoKL with forward KL divergence and derive a practical fini
    
[^371]: 不是维度，而是范数：语言模型无梯度权重扰动中真正重要的因素

    Not the Dimension, the Norm: What Matters in Gradient-Free Weight Perturbation of Language Models

    [https://arxiv.org/abs/2608.01624](https://arxiv.org/abs/2608.01624)

    该研究发现，在语言模型的无梯度权重扰动适配中，扰动的范数才是关键因素，而非搜索维度，仅扰动12到16个标量的冻结框架即可取得接近全权重搜索的效果。

    

    将语言模型适配到某项任务不再需要训练其所有权重，一系列参数高效方法已将可训练参数数量从数十亿降至寥寥几个标量。然而，通过采样随机权重扰动并保留得分较高者的无梯度适配方法并未跟随这一趋势，仍然对权重张量的每一个元素进行扰动。目前尚不清楚全权重搜索是否必要，也不清楚扰动的哪种性质使其有效，因为现有方法同时改变了搜索空间、扰动尺度和聚合方式。我们在固定的评分与投票流程中每次只干预一个因素，分别改变搜索维度、承载扰动的子空间以及扰动的范数。结果表明，仅扰动一个由12到16个标量组成的冻结框架，在49个模型-基准组合中平均仅落后全权重搜索1.5个准确率点，其中34个组合中落后于全权重搜索。在测试的……

    arXiv:2608.01624v2 Announce Type: replace  Abstract: Adapting a language model to a task no longer requires training all of its weights, and a line of parameter-efficient methods has driven the trainable count from billions down to a handful of scalars. Gradient-free adaptation that samples random weight perturbations and keeps the ones that score well has not followed that trajectory and still perturbs every entry of the weight tensor. It is unclear whether full-weight search is necessary, or which property of a perturbation makes it work, because existing methods vary the search space, the perturbation scale, and the aggregation together. We intervene on one factor at a time inside a fixed scoring and voting pipeline, varying the search dimension, the subspace that carries the perturbation, and its norm. Perturbing a frozen frame of 12 to 16 scalars stays 1.5 accuracy points behind full-weight search on average across 49 model-benchmark cells, trailing it in 34 of them. Within the te
    
[^372]: 先召回再排序：相似性引导的Top-K复用实现高效长上下文注意力

    Recall Before You Rank: Similarity-Guided Top-$K$ Reuse for Efficient Long-Context Attention

    [https://arxiv.org/abs/2607.27692](https://arxiv.org/abs/2607.27692)

    ReTopK是一种无需训练的方法，通过复用历史相似查询的Top-K支持集来加速长上下文动态稀疏注意力，消除选择器随上下文长度的线性开销，同时保留大部分精确Top-K的注意力质量。

    

    Top-K稀疏注意力通过仅关注一小部分键值（KV）条目来降低Softmax和数值聚合的成本。然而，识别这一子集仍然需要将当前查询与完整的KV缓存进行评分，并执行全局Top-K选择，这使得选择器的成本与上下文长度呈线性关系，限制了稀疏注意力在长上下文解码中的实际效率。本文提出ReTopK，一种无需训练的方法，通过复用历史检索决策来加速动态Top-K注意力。ReTopK基于如下观察：相似的查询往往关注相互重叠的支持集，而部分重叠的支持集仍能保留大部分精确Top-K的注意力质量。对于每个注意力头，ReTopK维护一个有界的历史查询-支持对缓存，为每个新查询检索最相似的缓存查询，并将其存储的支持集与最近的窗口进行联合。

    arXiv:2607.27692v2 Announce Type: replace  Abstract: Top-$K$ sparse attention reduces the cost of Softmax and value aggregation by attending to only a small subset of key--value (KV) entries. However, identifying this subset still requires scoring the current query against the full KV cache and performing global Top-$K$ selection, leaving selector cost linear in context length and limiting the practical efficiency of sparse attention for long-context decoding. In this paper, we introduce ReTopK, a training-free method that accelerates dynamic Top-$K$ attention by reusing historical retrieval decisions. ReTopK builds on the observation that similar queries often attend to overlapping supports and that partially overlapping supports can still preserve most of the Exact Top-$K$ attention mass. For each attention head, it maintains a bounded cache of historical query--support pairs, retrieves the most similar cached queries for each new query, unions their stored supports with a recent win
    
[^373]: 习得、依赖还是必需？在层束图神经网络中分离检查点依赖与任务级价值

    Learned, Relied Upon, or Necessary? Separating Checkpoint Dependence from Task-Level Value in Sheaf Graph Neural Networks

    [https://arxiv.org/abs/2607.25387](https://arxiv.org/abs/2607.25387)

    该论文提出LRN-Evaluation评估框架，通过“习得、依赖、必需”三项测试，将层束图神经网络在固定检查点处对学习到的边条件映射的依赖性与该映射的实际任务级价值分离开来，从而检验学习映射是否真正必要。

    

    层束神经网络通过学习基于边的限制映射，使节点对每个邻居以不同方式变换特征，然而将所有映射固定为恒等映射在异质（heterophilous）基准上仍然具有竞争力。我们假设：即使更简单的映射规则在重新训练后能够与之匹敌甚至超越，训练后的网络在固定检查点处仍会严重依赖学习到的映射。一个固定的线性读出层示例说明了映射如何在预测保持不变的情况下发生变化。在旋转坐标系的高斯模型中，移除映射后重新拟合读出层即可恢复类别信号。这些例子促使我们对三个方面分别进行测试：训练更新了什么（习得/Learned）、固定检查点依赖什么（依赖/Relied Upon）、以及原生的基于边的全矩阵是否优于经过测试的重新训练替代方案（必需/Necessary）。为了在真实图上测试这三个属性，我们引入了“习得-依赖-必需”评估框架（LRN-Evaluation），它将映射权重移动追踪与冻结检查点评估相结合。

    arXiv:2607.25387v3 Announce Type: replace  Abstract: Sheaf neural networks learn edge-conditioned restriction maps so a node transforms features differently for each neighbor, yet fixing every map to the identity remains competitive on heterophilous benchmarks. We hypothesize that a trained network relies heavily on learned maps at a fixed checkpoint even when simpler map rules match or beat it after retraining. A fixed linear readout illustrates how maps can change while predictions stay fixed. In a rotated-frame Gaussian model, refitting the readout recovers class signal after map removal. These examples motivate separate tests of what training updates (Learned), what a fixed checkpoint depends on (Relied Upon), and whether native edge-conditioned full matrices outperform the tested retrained alternatives (Necessary). To test these three properties on real graphs, we introduce Learned-Relied-Necessary Evaluation (LRN-Evaluation), pairing map-weight movement tracking and frozen-checkp
    
[^374]: 扭曲薛定谔桥匹配

    Twisted Schr\"odinger Bridge Matching

    [https://arxiv.org/abs/2607.16987](https://arxiv.org/abs/2607.16987)

    本文提出扭曲薛定谔桥匹配方法，将扩散薛定谔桥匹配（DSBM）从零势参考过程推广到由时变可微势诱导的扭曲布朗运动参考过程，从而解决了广义薛定谔桥问题。

    

    arXiv:2607.16987v2 公告类型：replace-cross 摘要：在过去几年中，基于扩散的薛定谔桥模型被提出用于近似两个给定边界分布之间的最优传输动力学，并在生成建模中取得了成功的应用。更准确地说，这些方法旨在估计一个路径测度，使其初始和终端边缘分布与两个边界分布相匹配，同时相对于一个参考马尔可夫过程最小化库尔巴克-莱布勒散度。在本工作中，我们考虑广义薛定谔桥问题，其中参考过程是一个扭曲布朗运动，即由时变可微势诱导的布朗运动的费曼-卡茨变换。基于迭代马尔可夫拟合（IMF）范式，特别是其特殊情况扩散薛定谔桥匹配（DSBM）——对应于零势的情形——我们引入了扭曲薛定谔桥匹配。

    arXiv:2607.16987v2 Announce Type: replace-cross  Abstract: Over the past few years, diffusion-based Schr\"odinger bridge models have been proposed to approximate optimal transport dynamics between two prescribed boundary distributions, with successful applications to generative modeling. More precisely, these methods aim to estimate a path measure whose initial and terminal marginals match the two boundary distributions, while minimizing the Kullback-Leibler divergence with respect to a reference Markov process. In this work, we consider the generalized Schr\"odinger bridge problem, in which the reference process is a twisted Brownian motion, that is, a Feynman-Kac transform of a Brownian motion induced by a time-dependent differentiable potential. Building on the Iterative Markovian Fitting (IMF) paradigm, and in particular on its special case Diffusion Schr\"odinger Bridge Matching (DSBM), which corresponds to the zero potential case, we introduce Twisted Schr\"odinger Bridge Matchin
    
[^375]: PsiLogic：面向 Adam 的混沌感知主动消除方法及公平的跨领域基准测试

    PsiLogic: Chaos-Aware Active Cancellation for Adam with a Fair Cross-Domain Benchmark

    [https://arxiv.org/abs/2607.16268](https://arxiv.org/abs/2607.16268)

    该论文对 PsiLogic 混沌感知信任因子检测器进行了严格的跨领域多种子评估，结果表明其并未带来优于调优 AdamW 的收益，检测器实际上退化为一个恒定的约 2% 缩放因子。

    

    PsiLogic 将 Adam 风格的更新乘以一个有界的、按张量计算的信任因子，该因子由归一化梯度范数的变化以及梯度与先前动量之间的分歧计算得出。我们在一个严格的协议下评估该检测器，该协议包括分离的调参与评估种子、机制对照实验以及预先注册的确认实验。在 TinyStories 上训练的 GPT 语言模型和 CIFAR-100 上的 ViT 实验中，三个种子的初步实验显示 Adam 系列方法之间没有显著差异。在全新种子上进行的冻结十种子 NLP 确认实验发现，与调优过的 AdamW 相比没有效果（测试损失差异 +0.0007，Holm p = 0.78），与禁用检测器的相同算术相比也没有效果（-0.0001，p = 0.91），而恒定信任值 0.99 在全部十个种子上都优于该检测器（p = 0.0006）。训练步骤日志揭示了原因：预热之后，信任值保持在 0.9805 ± 0.001，随时间保持平坦且与损失跳跃不相关，因此该检测器实际上表现为一个恒定的 2% 缩放因子。

    arXiv:2607.16268v2 Announce Type: replace  Abstract: PsiLogic multiplies an Adam-style update by a bounded, tensor-specific trust factor computed from changes in a normalized gradient norm and from disagreement between the gradient and previous momentum. We evaluate this detector under a strict protocol with separate tuning and evaluation seeds, mechanism controls and a pre-registered confirmation. On a GPT language model trained on TinyStories and a ViT on CIFAR-100, a three-seed pilot showed no significant difference among Adam-family methods. A frozen ten-seed NLP confirmation on fresh seeds found no effect against tuned AdamW (test-loss difference +0.0007, Holm p = 0.78) or against the same arithmetic with the detector disabled (-0.0001, p = 0.91), while a constant trust of 0.99 beat the detector on all ten seeds (p = 0.0006). Step logs show why: after warmup the trust stays at 0.9805 +/- 0.001, flat over time and uncorrelated with loss jumps, so the detector acts as a constant 2% 
    
[^376]: 多智能体系统何时有效？一个信息瓶颈的视角

    When Do Multi-Agent Systems Help? An Information Bottleneck Perspective

    [https://arxiv.org/abs/2607.16133](https://arxiv.org/abs/2607.16133)

    本文从信息瓶颈视角揭示了多智能体系统相对单智能体系统的优势本质——在有限中继带宽下，压缩冗余上下文能提升效率但可能损失任务相关信息，这一基本权衡决定了多智能体系统何时优于单智能体系统。

    

    基于 LLM 驱动的多智能体系统（MAS）已成为处理复杂任务的一种有前景的范式。然而，它们相对于单智能体系统（SAS）的优势仍不明确，其性能在不同设置下的表现并不一致。本文从信息瓶颈的视角来阐释 MAS 与 SAS 之间的差异。具体而言，我们的关键观察是：SAS 将其完整的推理轨迹累积在一个共享的上下文中，而 MAS 则使用由有界中继消息连接的相互隔离的局部上下文。我们证明，在无限中继带宽下，任何 SAS 都可以由一个传输完整上游上下文的 MAS 来模拟。因此，MAS 的非平凡优势出现在有界中继的情形下，此时压缩引入了一种基本的权衡：减少冗余上下文可以提升效率，但也可能导致任务相关信息的损失。我们将这一权衡形式化为一个由外部参数控制的信息瓶颈……

    arXiv:2607.16133v2 Announce Type: replace-cross  Abstract: LLM powered multi-agent systems (MAS) have emerged as a promising paradigm for complex tasks. However, their advantages over single-agent systems (SAS) remain unclear, with performance varying inconsistently across settings. Here, we provide an information bottleneck perspective on elucidating the differences between MAS and SAS. Specifically, our key observation is that a SAS accumulates its full reasoning trace in one shared context, while a MAS uses isolated local contexts connected by bounded relay messages. We show that, under infinite relay bandwidth, any SAS can be simulated by a MAS that transmits the full upstream context. Thus, the nontrivial advantage of MAS arises under bounded relays, where compression introduces a fundamental trade-off: reducing redundant context can improve efficiency, but may also incur loss of task-relevant information. We formalize this trade-off as an information bottleneck controlled by an e
    
[^377]: ALER-TI：用于时间序列插补的对齐潜在嵌入检索

    ALER-TI: Aligned Latent Embedding Retrieval for Time Series Imputation

    [https://arxiv.org/abs/2607.07640](https://arxiv.org/abs/2607.07640)

    提出检索增强框架ALER-TI，通过潜在嵌入对齐（LEA）利用历史模式补充受损的局部上下文，实现更可靠的时间序列缺失值插补。

    

    深度学习显著推动了时间序列插补领域的发展，然而大多数现有架构主要依赖于受损输入序列内的局部时间上下文。这种依赖在现实场景中可能存在局限性，因为时间序列通常表现出非平稳动态、弱时间相关性以及难以仅从邻近观测值重建的稀疏模式。在本文中，我们提出了ALER-TI（用于时间序列插补的对齐潜在嵌入检索），这是一个检索增强框架，明确利用历史模式来补充退化的局部上下文，以实现更可靠的缺失值重建。ALER-TI的核心是潜在嵌入对齐（LEA），它缓解了受损查询与完整历史候选之间的表示不匹配问题。通过在潜在空间中应用事后掩码，LEA使候选样本与查询的缺失模式对齐。

    arXiv:2607.07640v2 Announce Type: replace-cross  Abstract: Deep learning has significantly advanced time series imputation, yet most existing architectures primarily rely on localized temporal context within the corrupted input sequence. This reliance can be limiting in real-world scenarios, where time series often exhibit non-stationary dynamics, weak temporal correlations, and infrequent patterns that are difficult to reconstruct from nearby observations alone. In this paper, we propose ALER-TI, Aligned Latent Embedding Retrieval for Time Series Imputation, a retrieval-augmented framework that explicitly leverages historical patterns to supplement degraded local context for more reliable missing-value reconstruction. The core of ALER-TI is Latent Embedding Alignment (LEA), which mitigates the representation mismatch between corrupted queries and complete historical candidates. By applying post-hoc masking in the latent space, LEA aligns candidates with the query's missingness pattern
    
[^378]: 基于受限API访问的大语言模型架构属性黑盒推断

    Black-Box Inference of LLM Architectural Properties with Restrictive API Access

    [https://arxiv.org/abs/2607.01313](https://arxiv.org/abs/2607.01313)

    本文提出NightVision攻击方法，证明即使商业API仅提供每个token的单个对数概率且禁止logit偏置，攻击者仍可推断出LLM的隐藏维度、深度和参数数量等关键架构信息。

    

    在实践中，大多数商业LLM提供商不会公开其底层模型架构的细节。然而，先前的研究表明，在仅拥有有限API访问权限的情况下（即top-k对数概率和/或logit偏置函数），仍可恢复LLM的某些架构细节，例如前馈网络的隐藏维度。也许正是为了应对这些研究成果，大多数商业LLM提供商已将其API限制为仅公开每个解码token的单个对数概率，并且不再允许用户对logits进行偏置操作。我们证明，即使在当前这种受限的API条件下，多个架构参数仍然可以被恢复。我们提出了NightVision，一种利用受限黑盒API访问来估计LLM隐藏维度、深度和参数数量的攻击方法。在算法上，NightVision依赖于一种新颖的共同集合提示技术，其中多个提示可以暴露……（原文摘要在此处截断）

    arXiv:2607.01313v2 Announce Type: replace-cross  Abstract: In practice, most commercial LLM providers do not publicly release details of underlying LLM architectures. However, prior work has shown that given limited API access to an LLM (namely, top-k log-probabilities and/or a logit bias function), one can recover certain architectural details of an LLM, such as the hidden dimension of the feed-forward network. Perhaps in response to these results, most commercial LLM providers have restricted their APIs to expose only the single log-probability for each decoded token, and they no longer give users the ability to bias logits. We show that even under current restrictive APIs, several architectural parameters are still recoverable. We present NightVision, an attack that uses restrictive black-box API access to estimate the hidden dimension, depth, and parameter count of an LLM. Algorithmically, NightVision relies on a novel common set prompting technique in which multiple prompts expose
    
[^379]: 优化动力学在对比嵌入范数中烙印语义特异性

    Optimization Dynamics Imprint Semantic Specificity in Contrastive Embedding Norms

    [https://arxiv.org/abs/2606.30625](https://arxiv.org/abs/2606.30625)

    本文通过优化动力学理论框架解析性地解释了对比嵌入模型中嵌入范数与语义特异性相关的现象，并证明这些范数可作为无需重新训练的“免费”校准信号来提升检索性能。

    

    在训练和推理过程中，对比嵌入模型的输出向量通常通过余弦相似度进行比较，这实际上忽略了向量的模长。然而实证研究表明，这些被“丢弃”的范数与概念特异性、不确定性等属性存在关联。在本工作中，我们通过优化动力学构建了一个理论框架来解释这一现象。我们推导出一个解析公式，将平衡嵌入范数与训练更新的变异性和径向漂移联系起来，从而解释了具有不同语义属性的概念在训练过程中如何表现出不同的行为，进而获得不同的嵌入范数。我们还证明了这些范数可以作为“免费”的校准信号，在无需重新训练的情况下改善特定模型和任务的检索效果。源代码将发布于 `https://github.com/su-z/optimization-dynamics-imprint-semantic-specificity.git`。

    arXiv:2606.30625v2 Announce Type: replace-cross  Abstract: In both training and inference, output vectors of contrastive embedding models are typically compared by cosine similarity, effectively ignoring their magnitudes. Yet empirical studies reveal that these "discarded" norms correlate with properties such as concept specificity and uncertainty. In this work, we develop a theoretical framework to explain this phenomenon through optimization dynamics. We derive an analytic formula relating equilibrium embedding norms to the variability and radial drift of training updates, which explains how concepts with different semantic properties can behave differently during training and thereby acquire different embedding norms. We also show that these norms can serve as "free" calibration signals to improve retrieval in specific models and tasks without retraining. Source code will be released at `https://github.com/su-z/optimization-dynamics-imprint-semantic-specificity.git`.
    
[^380]: 保形风险控制何时能够认证大语言模型的输出？结构化生成的边界、不可能性与自适应方法

    When Can Conformal Risk Control Certify LLM Outputs? Bounds, Impossibility, and Adaptation for Structured Generation

    [https://arxiv.org/abs/2606.29054](https://arxiv.org/abs/2606.29054)

    该论文刻画了保形风险控制认证LLM结构化输出的可行边界，证明了当基础风险超过目标时任何无分布方法的最小弃权率下界，给出了闭式可行性测试，并通过716种配置验证了认证相图与自适应方法。

    

    部署用于结构化生成任务（命名实体识别、JSON提取、问答和分类）的大语言模型（LLM）缺乏形式化的可靠性保证，而标准的启发式弃权策略在7.5%至12.5%的设置中会违反用户指定的风险目标，且无法提供针对每次部署的保证。我们刻画了保形风险控制（CRC）何时能够认证结构化的LLM输出，以及何时在理论上可以证明其无法做到。首先，我们证明了一个更精细且可达到的可行性前沿：当基础风险μ超过目标风险α时，任何无分布方法必须至少在(μ-α)/(M-α)比例的输入上弃权，由此得到一个闭式形式的可行性测试，可在运行CRC之前判定其是否可行。其次，我们建立了一个经过验证的认证相图，涵盖Hoeffding、经验Bernstein以及基于投注的e-CRC三种边界方法，并在716种配置（六个3B至72B的开源权重模型、八个数据集、六种评分函数）上进行了验证：在严格目标（α≤0.20）下……

    arXiv:2606.29054v2 Announce Type: replace  Abstract: Large language models (LLMs) deployed for structured generation (NER, JSON extraction, QA, and classification) lack formal reliability guarantees, and standard heuristic abstention policies violate user-specified risk targets on 7.5--12.5% of settings, with no per-deployment guarantee. We characterize when conformal risk control (CRC) can certify structured LLM outputs and when it provably cannot. First, we prove a sharpened, attained feasibility frontier: when base risk \mu exceeds target \alpha, any distribution-free method must abstain on at least (\mu-\alpha)/(M-\alpha) of inputs, yielding a closed-form feasibility test that decides whether CRC can work before running it. Second, we establish a proven certification phase diagram across Hoeffding, empirical Bernstein, and a betting-based e-CRC bound, verified over 716 configurations (six open-weight models 3B--72B, eight datasets, six scores): at strict targets (\alpha <= 0.20) th
    
[^381]: 动力系统重构中的拓扑域外泛化

    Topological Out-of-Domain Generalization in Dynamical Systems Reconstruction

    [https://arxiv.org/abs/2606.22969](https://arxiv.org/abs/2606.22969)

    本文从数学上分析了现有动力系统重构模型在跨越临界点等域外预测中泛化能力受限的根本原因，并提出基于拓扑的方法来实现超越训练范围的域外泛化。

    

    预测动力系统在训练中观测到的动力学与参数范围之外的行为，是科学机器学习中一个关键且本质上尚未解决的问题。这是任何良好科学理论的核心，因为我们期望理论能够对当前可用数据未覆盖的范围做出预测。近来提出的分层与超网络引导的动力系统重构（DSR）方法能够同时在多个动力系统上进行训练，并发现所提取的潜在特征往往与训练语料中变化的基础动力系统的关键控制参数相关。然而，这些模型真正的域外预测能力，例如跨越临界点，仍然有限，通常需要在来自新动力学状态的时间序列上进行微调，甚至完全重新训练模型。本文从数学上分析了先前模型 formulations 中这些局限性的根源，并识别出三个……（原文摘要在此处截断）

    arXiv:2606.22969v2 Announce Type: replace  Abstract: Predicting the behavior of dynamical systems (DS) beyond the dynamical and parameter regimes observed in training is a pivotal and essentially unresolved problem in scientific ML. It is central to any good scientific theory, which we expect to be able to make predictions about regimes not covered by currently available data. Recent hierarchical and hyper-network guided approaches for DS reconstruction (DSR) enable training on many DS simultaneously, and revealed that extracted latent features are often related to crucial control parameters of the underlying DS that varied across the training corpus. However, true out-of-domain forecasting abilities of these models, e.g., across tipping points, remain limited, and fine-tuning, or even full model retraining, on time series from the new dynamical regime is usually required. Here, we mathematically analyze the root of these limitations in previous model formulations and identify three co
    
[^382]: 感知运动世界模型：通过逆动力学实现面向动作的感知

    Sensorimotor World Models: Perception for Action via Inverse Dynamics

    [https://arxiv.org/abs/2606.20104](https://arxiv.org/abs/2606.20104)

    该论文提出感知运动世界模型（SMWM），利用逆动力学正则化进行端到端训练，同时解决表征坍缩问题并学习与动作对齐的表征，使世界模型聚焦于环境中可控的自由度。

    

    面向动作的感知意味着对世界的表征不应仅由视觉保真度来塑造，而应由其与动作的相关性来塑造。与此同时，潜在JEPA风格的世界模型主张从高维观测中学习紧凑的预测状态，以便于预测未来状态，但这些模型的端到端训练并不简单，因为如果我们唯一的目标是构建一个易于预测的潜在状态，表征可能会发生坍缩。我们提出了感知运动世界模型（SMWM）：一种通过逆动力学正则化进行端到端训练的潜在世界模型。这一单一的正则化方法同时解决了上述两个问题：它防止了表征坍缩，并诱导出与动作对齐的表征。通过鼓励潜在状态保留关于转移背后动作的信息，它使模型偏向环境中可控的自由度，同时抑制不可控的因素。

    arXiv:2606.20104v2 Announce Type: replace-cross  Abstract: Perception for action suggests that representations of the world should be shaped not by visual fidelity alone, but by their relevance for actions. At the same time, latent JEPA-style world models advocate learning compact predictive states from high-dimensional observations to facilitate the prediction of future states, but end-to-end training of these models is nontrivial because representations may collapse if our only goal is to construct a latent state that is easy to predict. We introduce a sensorimotor world model (SMWM): a latent world model trained end-to-end with inverse dynamics regularization. This single regularizer addresses both issues: it prevents representation collapse and induces action-aligned representations. By encouraging latent states to preserve information about the action underlying a transition, it biases the model toward the controllable degrees of freedom of the environment while suppressing uncont
    
[^383]: WallZero：通过策略分析掌握WallGo棋类游戏

    WallZero: Mastering the Game of WallGo with Strategic Analysis

    [https://arxiv.org/abs/2606.17847](https://arxiv.org/abs/2606.17847)

    本文提出基于AlphaZero的WallZero智能体，通过定制的动作与特征设计在WallGo游戏中击败职业围棋棋手，并利用其对游戏公平性和关键制胜策略进行了分析。

    

    WallGo是一款近期推出的策略棋盘游戏，因2025年Netflix节目《魔鬼的计划》而广为人知。尽管该游戏在较小的7x7棋盘上进行，但其棋子移动与墙体放置相结合的玩法产生了极高的博弈树复杂性和精妙的策略互动。尽管其人气日益增长，WallGo仍未得到充分研究。本文提出了WallZero，一个基于AlphaZero的双人WallGo智能体。我们引入了专门定制的动作与特征设计，显著提升了棋力表现。在评估中，WallZero击败了参与本研究的两名职业围棋棋手，平均每局获得1.98倍的领地优势。除了棋力之外，我们还利用WallZero评估了游戏的公平性，并识别出掌握WallGo的关键策略。有趣的是，我们的结果表明Netflix节目中使用的开局方式带来了更加均衡的对局。

    arXiv:2606.17847v2 Announce Type: replace  Abstract: WallGo is a recently introduced strategic board game popularized by the 2025 Netflix series The Devil's Plan. Although played on a small 7 x 7 board, its combination of stone movement and wall placement yields high game-tree complexity and intricate strategic interactions. Despite its growing popularity, WallGo remains underexplored. This paper presents WallZero, an AlphaZero-based agent for the two-player WallGo setting. We introduce tailored action and feature designs to improve playing performance significantly. In the evaluation, WallZero defeats two professional Go players who participated in this study, securing on average 1.98x more territory per game. Beyond its strength, we use WallZero to assess game fairness and identify key strategies for mastering WallGo. Interestingly, our results show that the opening used in the Netflix series yields a more balanced game. Our code is available at https://rlg.iis.sinica.edu.tw/papers/w
    
[^384]: 求解线性逆问题的精确后验分数估计

    Exact Posterior Score Estimation for Solving Linear Inverse Problems

    [https://arxiv.org/abs/2606.17048](https://arxiv.org/abs/2606.17048)

    该论文首次在线性高斯逆问题和一般高斯插值框架下以闭式形式导出精确后验分数，证明后验采样可等价转化为一个偏移枢轴处的去噪问题，并提出EPS训练目标，其最优解即为精确的后验去噪器。

    

    扩散模型和流模型通过训练去噪器来逆转高斯加性损坏，从而学习到强大的数据先验。要利用这一先验来求解线性逆问题，需要从后验分布中采样，但先验所提供的分数是无条件分数，而非后验分数。现有方法要么使用近似的测量匹配修正来引导固定的预训练去噪器，要么训练一个放弃了先验去噪结构的条件恢复模型。我们在一般高斯插值框架下，针对线性高斯逆问题，以闭式形式推导出了精确的后验分数，并证明后验采样可以归结为一个在各向异性噪声协方差下、位于与算子相关的偏移枢轴处的去噪问题。我们将这一恒等式转化为精确后验分数（EPS）——一种去噪训练目标，其总体最优解即为精确的后验去噪器。该方法保留了输入/输出的……（原文摘要此处被截断）

    arXiv:2606.17048v2 Announce Type: replace  Abstract: Diffusion and flow-based models learn powerful data priors by training a denoiser to reverse Gaussian corruption. To use this prior to solve a linear inverse problem, one needs to sample from the posterior, but the score that the prior provides is the unconditional score, not the posterior score. Existing methods either steer a fixed pretrained denoiser with approximate measurement-matching corrections, or train a conditional restoration model that abandons the denoising structure of the prior. We derive the exact posterior score in closed form for linear Gaussian inverse problems under general Gaussian interpolants, and show that posterior sampling reduces to a denoising problem at an operator-dependent shifted pivot under an anisotropic noise covariance. We turn this identity into Exact Posterior Score (EPS), a denoising training objective whose population minimizer is the exact posterior denoiser. It preserves the input/output str
    
[^385]: 用于形状约束的神经松弛变量

    Neural Slack Variables for Shape Constraints

    [https://arxiv.org/abs/2606.13803](https://arxiv.org/abs/2606.13803)

    本文提出“神经松弛变量”方法，通过耦合一个联合学习的辅助网络，将神经网络中的形状约束（如单调性、凸性）执行转化为回归问题，从而避免约束梯度在满足处消失、防止可行点重新违约。

    

    在神经网络中强制执行诸如单调性和凸性等函数不等式约束，是许多工业和科学应用中的一项根本性挑战。经典的单侧惩罚方法，以及由互补松弛性控制的原始-对偶方法，会在约束已满足的位置丢失约束梯度，使得先前可行的点重新漂移回违反约束的状态。而通过构造方式保证可行性的架构，在很大程度上仍局限于基础情形，并且会引入额外的归纳偏置。我们提出了神经松弛变量，这是一种深度学习原生的原始侧方法，通过将主网络与一个联合训练的辅助网络相耦合，把约束执行转化为回归问题。辅助网络作为主网络约束量的正目标，从而诱导出可行性与正则性。在低维域上，其中den（原文摘要在此处截断）

    arXiv:2606.13803v2 Announce Type: replace  Abstract: Enforcing functional inequality constraints such as monotonicity and convexity in neural networks is a fundamental challenge in many industrial and scientific applications. Classical one-sided penalty methods, along with primal-dual methods gated by complementary slackness, lose their constraint gradients at satisfied locations, allowing previously feasible points to drift back into violation. Architectures that guarantee feasibility by construction, on the other hand, remain largely limited to elementary cases and impose additional inductive biases. We introduce neural slack variables, a deep learning native primal-side approach that converts constraint enforcement into a regression problem by coupling the primary network with a jointly learned auxiliary network. The auxiliary network serves as a positive target for the primary network's constraint quantities, inducing feasibility and regularity. On low-dimensional domains where den
    
[^386]: 学习实例自适应低秩正交子空间用于换装行人重识别

    Learning Instance-Adaptive Low-Rank Orthogonal Subspaces for Clothes-Changing Person Re-Identification

    [https://arxiv.org/abs/2606.11661](https://arxiv.org/abs/2606.11661)

    提出Ortho-ReID框架，从VLM文本描述中建模实例自适应的低秩服装子空间，并通过几何正交约束提取与服装无关的身份特征，实现更稳健的换装行人重识别。

    

    换装行人重识别（CC-ReID）旨在克服服装变化所引起的剧烈外观变化来识别个体。虽然现有方法依赖于对抗学习来解耦服装特征，我们提出Ortho-ReID，它从视觉语言模型（VLM）的文本描述中显式建模低秩服装子空间，并通过直接的几何约束提取服装不变的表示。一个关键组件是我们基于Transformer的Basis Maker（基生成器），它通过与图像块的交叉注意力机制，将共享的低维服装先验精炼为实例自适应的低秩子空间，从而即使在不同的可见性条件下也能实现稳健的服装特征提取。该实例自适应子空间通过与服装文本嵌入的对齐进行监督，而身份特征则通过一个可学习的投影头提取，并被几何约束为与该子空间严格正交。大量实验…

    arXiv:2606.11661v2 Announce Type: replace-cross  Abstract: Clothes-changing person re-identification (CC-ReID) aims to recognize individuals despite drastic appearance changes caused by clothing variation. While existing methods rely on adversarial learning to disentangle clothing features, we propose Ortho-ReID, which explicitly models a low-rank clothing subspace from VLM text descriptions and extracts clothing-invariant representations via direct geometric constraints. A critical component is our transformer-based Basis Maker, which refines a shared, low-dimensional clothing prior into an instance-adaptive low-rank subspace through cross-attention with image patches, enabling robust clothing feature extraction even under varying visibility conditions. This instance-adaptive subspace is supervised via alignment with clothing text embeddings, while identity features are extracted via a learnable projection head and geometrically constrained to be strictly orthogonal to it. Extensive e
    
[^387]: 球面上的信息几何优化

    Information-Geometric Optimization on Spheres

    [https://arxiv.org/abs/2606.07588](https://arxiv.org/abs/2606.07588)

    本文基于庞加莱球与伯格曼球的双曲信息几何设计了两种球面信息几何优化流，利用广义藏本振子系综计算自然搜索梯度并实现优化算法，同时揭示了伯格曼球中的自然梯度策略与量子决策之间的联系。

    

    我们研究球面上的黑箱优化问题。基于庞加莱球与伯格曼球的双曲（信息）几何，通过严格的自然搜索梯度计算，设计了两种信息几何优化流（IGO流）。我们证明，球面上的广义藏本振子系综能够计算自然搜索梯度，从而在这两种流形上实现IGO算法。此外，我们还指出了伯格曼球中的自然梯度策略与量子决策之间的联系。

    arXiv:2606.07588v2 Announce Type: replace-cross  Abstract: We consider the black-box optimization problem on a sphere. Two information-geometric optimization flows (IGO flows) are designed with rigorous calculation of natural search gradients based on hyperbolic (information) geometry of Poincar\' e and Bergman balls. We demonstrate that ensembles of generalized Kuramoto oscillators on spheres compute natural search gradients and realize IGO algorithms on both manifolds. The relationship between natural gradient policies in Bergman balls and quantum decision making is pointed out.
    
[^388]: 基于自适应问题与世界模型探针的显式行为模型学习

    Learning Explicit Behavioral Models with Adaptive Questions and World-Model Probes

    [https://arxiv.org/abs/2606.07127](https://arxiv.org/abs/2606.07127)

    该论文提出了显式符号行为模型（ESBM），将任务性能与基于证据的问答和可执行机制预测相结合，并在训练过程中通过自适应问题与主动世界模型探针，使智能体行为可解释、可诊断且能适应环境变化。

    

    仅针对任务回报训练的交互式智能体可以在获得高分的同时，却未能表征使其行动得以成功的机制。这使得脆弱的行为难以诊断，也限制了环境动态发生变化时的适应能力。现有的LLM反思与策略代码修复方法可以从失败的轨迹中修正行为，但问题和世界理解测试通常只在训练结束后才被使用。我们提出了显式符号行为模型（ESBM），这是一种可训练的行为模型，它将任务性能与基于证据的问答以及可执行的机制预测相耦合。ESBM通过类型化谓词、加权规则、有界选项和机制记忆来表示行为；其机制层可以在动作干预下预测符号事件、对象变化、奖励以及终止性后果。在每次rollout之后，自适应问题和主动式世界模型探针将分数失（原文在此处截断）

    arXiv:2606.07127v2 Announce Type: replace  Abstract: Interactive agents trained only against task return can achieve high scores while failing to represent the mechanisms that make their actions succeed. This makes brittle behavior difficult to diagnose and limits adaptation when environment dynamics change. Existing LLM reflection and policy-code repair can revise behavior from failed trajectories, but questions and world-understanding tests are usually used only after training. We introduce an Explicit Symbolic Behavioral Model (ESBM), a trainable behavioral model that couples task performance with evidence-grounded question answering and executable mechanism prediction. An ESBM represents behavior through typed predicates, weighted rules, bounded options and mechanism memory; the mechanism layer predicts symbolic events, object changes, rewards and terminal consequences under action interventions. After each rollout, adaptive questions and active world-model probes convert score fai
    
[^389]: 神经网络可证明地学习群复合的谱表示

    Neural Networks Provably Learn Spectral Representations for Group Composition

    [https://arxiv.org/abs/2606.02993](https://arxiv.org/abs/2606.02993)

    该论文证明两层神经网络在群复合任务中的训练动力学等价于表示论能量泛函上的黎曼梯度上升，神经元几乎必然收敛到不可约表示且跨层傅里叶系数实现最小秩旋转对齐，从而为特征学习提供了表示论解释并揭示了矩阵值群表示的新颖低秩压缩现象。

    

    理解结构化内部结构如何在神经网络训练过程中涌现，是深度学习研究的核心问题。我们通过群复合任务来研究这一现象，即训练一个两层神经网络来预测有限群 $G$ 中元素的复合结果 $g_1 \star g_2$。通过将投影梯度流提升至傅里叶域，我们证明在小 logit 值情形下，训练动力学由表示论能量泛函上的黎曼梯度上升所主导。我们进一步证明，在随机初始化条件下，该梯度流驱动每个神经元几乎必然收敛到单个不可约表示，同时跨层傅里叶系数实现最小秩旋转对齐。该框架为特征学习提供了表示论层面的解释，并刻画了矩阵值群表示中一种新颖的低秩压缩现象。

    arXiv:2606.02993v3 Announce Type: replace  Abstract: Understanding how structured internal structure emerges during neural network training is central to the study of deep learning. We investigate this phenomenon through the group composition task, where a two-layer neural network is trained to predict $g_1 \star g_2$ for elements of a finite group $G$. By lifting the projected gradient flow to the Fourier domain, we demonstrate that, in the small-logit regime, the training dynamics are governed by a Riemannian gradient ascent on a representation-theoretic energy functional. We prove that, under random initialization, this flow drives each neuron to converge almost surely toward a single irreducible representation, while the cross-layer Fourier coefficients achieve a minimum-rank rotational alignment. This framework provides a representation-theoretic account of feature learning and characterizes a novel low-rank compression phenomenon for matrix-valued group representations. Moreover,
    
[^390]: BenchEvolver：基于解法中心的演化合成前沿基准任务

    BenchEvolver: Frontier Task Synthesis via Solution-Centric Evolution

    [https://arxiv.org/abs/2606.01286](https://arxiv.org/abs/2606.01286)

    提出了以解法为中心的演化框架 BenchEvolver，通过演化参考解法自动将现有编程题目转化为更难、可验证的新基准任务，从而解决前沿大模型导致的基准饱和问题。

    

    arXiv:2606.01286v2 公告类型： replace-cross 摘要：前沿大语言模型的快速进展导致了基准测试的普遍饱和，使得现有数据集难以区分模型能力或提供有效的训练信号。例如，在 LiveCodeBench 上，前沿模型在简单题目上的 Pass@1 准确率超过 99%，在各难度级别上的平均准确率超过 90%。我们提出了 BenchEvolver，一个以解法为中心的演化框架，能够自动将现有编程问题转化为难度显著更高的变体。通过演化参考解法并将任务生成建立在可执行的语义之上，BenchEvolver 实现了多样化、高难度且可验证任务的可扩展构建。将该方法应用于 LiveCodeBench 和 SciCode 后，BenchEvolver 在保持任务有效性和参考解正确性的同时，生成了难度显著更高的任务。我们进一步构建了 LiveCodeBench-Plus 数据集。

    arXiv:2606.01286v2 Announce Type: replace-cross  Abstract: The rapid progress of frontier large language models has led to widespread benchmark saturation, limiting the ability of existing datasets to differentiate model capabilities or provide useful training signal. For instance, on LiveCodeBench, frontier models achieve over \(99\%\) Pass@1 on easy splits and exceed \(90\%\) on average across difficulty levels~\citep{jain2024livecodebench,gpt55,deepseekai2026deepseekv4}. We introduce BenchEvolver, a solution-centric evolutionary framework that automatically transforms existing coding problems into substantially harder variants. By evolving reference solutions and grounding task generation in executable semantics, BenchEvolver enables scalable construction of diverse, challenging, and verifiable tasks. Applied to LiveCodeBench and SciCode, BenchEvolver produces substantially harder tasks while preserving validity and reference correctness. We further curate \textsc{LiveCodeBench-Plus
    
[^391]: Picid：一个面向跨任务与跨领域可复现PHM的模块化评估基础设施

    Picid: A Modular Evaluation Infrastructure for Reproducible PHM Across Tasks and Domains

    [https://arxiv.org/abs/2605.28345](https://arxiv.org/abs/2605.28345)

    Picid是一个模块化评估基础设施，将PHM（故障预测与健康管理）的评估流程形式化为显式、可执行且可复现的协议，解决了跨任务和跨领域结果难以复现与比较的问题，并通过统一接口支持故障检测、诊断与预测任务。

    

    arXiv:2605.28345v2 公告类型：替换 摘要：故障预测与健康管理（PHM）领域的进展受到跨任务、数据集和应用领域缺乏标准化、可复用评估实践的阻碍。已发表的结果往往难以复现和比较，因为关键协议选择，例如数据划分、预处理、标签对齐、时间窗口化以及评估指标，通常是隐式的或以临时方式实现的。我们提出了Picid，这是一个模块化的评估基础设施，它将PHM评估流程形式化为显式的、可执行的、可复现的协议。通过定义良好的抽象，Picid在确保数据集构建具有确定性且无数据泄漏的同时，保持了在多样化PHM场景中的灵活性。该框架通过统一接口支持故障检测、故障诊断和故障预测任务，并可在不违反协议不变量的情况下扩展到新的数据集和模型类别。通过标准化数据契约和评估协议，……

    arXiv:2605.28345v2 Announce Type: replace  Abstract: Progress in Prognostics and Health Management (PHM) is hindered by the lack of standardized and reusable evaluation practices across tasks, datasets, and application domains. Reported results are often difficult to reproduce and compare, as key protocol choices, such as data splits, preprocessing, label alignment, temporal windowing, and metrics, are often implicit or implemented ad hoc. We introduce \picid, a modular evaluation infrastructure that formalizes the PHM evaluation pipeline as an explicit, executable, and reproducible protocol. Through well-defined abstractions, \picid enforces deterministic, leakage-safe dataset construction while remaining flexible across diverse PHM settings. The framework supports fault detection, diagnostics, and prognostics through a unified interface and can be extended to new datasets and model classes without violating protocol invariants. \textcolor{black}{By standardizing data contracts and ev
    
[^392]: 推理时的上下文稀疏性：幻象还是机遇？

    Inference Time Context Sparsity: Illusion or Opportunity?

    [https://arxiv.org/abs/2605.24168](https://arxiv.org/abs/2605.24168)

    该论文提出大语言模型推理中注意力的计算与内存瓶颈是人为且不必要的约束，主张未来应采用沿上下文维度的极端但有原则的稀疏性，并以理论和实证证据论证密集注意力本质上是有损的。

    

    稀疏性长期以来一直是大语言模型效率领域的核心主题，但它在上下文处理中的作用仍未得到解决。随着大语言模型的工作负载转向更长的上下文和智能体式交互，注意力机制的计算与内存瓶颈变得日益关键，这也引出了一个疑问：这些约束是否是根本性的。我们的立场是，这些约束是人为的且不必要的，大语言模型推理的未来在于沿上下文维度的极端但有原则的稀疏性。这一立场得到了多项实证和理论证据的支持。首先，我们认为坚持密集注意力是不合理的，因为在长上下文中，查询实际上会将 O(N) 的注意力信息投影到维度为 d << N 的隐藏空间中，使这一过程本质上有损。其次，我们对大语言模型中的稀疏性进行了广泛研究，涵盖五个模型系列的 20 个模型，变化上下文长度……

    arXiv:2605.24168v2 Announce Type: replace  Abstract: Sparsity has long been a central theme in LLM efficiency, but its role in context processing remains unresolved. As LLM workloads shift toward longer contexts and agentic interactions, the compute and memory bottlenecks of attention become increasingly critical, raising the question of whether these constraints are fundamental. Our position is that these constraints are artificial and unnecessary, and that the future of LLM inference lies in extreme but principled sparsity along the context dimension. This position is supported by several strands of empirical and theoretical evidence. First, we find the insistence on dense attention unreasonable, since in a long context a query effectively projects O(N) attention information into a hidden space of dimension d << N, making the process inherently lossy. Second, we perform an extensive study of sparsity in LLMs spanning 20 models across five model families, varying context lengths, and 
    
[^393]: CAFD：基于视觉语言模型的概念感知深度神经网络故障检测

    CAFD: Concept-Aware DNN Fault Detection using VLMs

    [https://arxiv.org/abs/2605.24008](https://arxiv.org/abs/2605.24008)

    CAFD 提出了一种基于学习的 DNN 故障检测方法，通过整合模型输出信号、距离特征以及利用视觉语言模型提取的新颖“概念失败率”（CFR）语义特征，在保持计算效率的同时实现了更优的故障检测性能。

    

    深度神经网络（DNN）的故障检测近年来受到越来越多的关注。虽然更先进的混合方法通过结合多种信息源超越了早期技术，但它们通常会产生大量的计算开销，限制了在真实场景中的可扩展性和实用性。在本文中，我们提出了概念感知故障检测，这是一种基于学习的方法，通过有效整合多种信息源，在保持实用效率的同时实现了卓越的故障检测性能。具体而言，CAFD 使用一组精心挑选的信息丰富的特征进行训练，包括源自 DNN 输出的基于模型的信号、基于距离的特征，以及一种名为概念失败率的新颖的基于概念的特征。CFR 利用视觉语言模型从图像中提取文本概念，从而捕捉输入的语义特征……（摘要原文在此处被截断）

    arXiv:2605.24008v2 Announce Type: replace  Abstract: Fault detection for Deep Neural Networks (DNNs) has received increasing attention in recent years. While more advanced hybrid approaches combine multiple sources of information and outperform earlier techniques, they often incur substantial computational overhead, limiting scalability and practicality in real-world settings. In this paper, we introduce Concept-Aware Fault Detection (CAFD), a learning-based approach that achieves superior fault detection performance by effectively integrating multiple information sources while maintaining practical efficiency. Specifically, CAFD is trained using a carefully selected set of informative features, including model-based signals derived from the DNN's outputs, distance-based features, and a novel concept-based feature named Concept Failure Ratio (CFR). CFR captures the semantic characteristics of inputs by leveraging Vision-Language Models (VLMs) to extract textual concepts from images and
    
[^394]: 平衡关系泛化与记忆的数学理论

    A mathematical theory of balancing relational generalization and memorization

    [https://arxiv.org/abs/2605.22972](https://arxiv.org/abs/2605.22972)

    该论文引入了“带例外的传递推理”这一新任务范式，并通过解析刻画核岭回归模型的行为，建立了关于学习系统如何在关系泛化与例外记忆之间取得平衡的数学理论。

    

    人类、动物以及现代机器学习模型都展现出令人印象深刻的能力，能够学习复杂行为并将这些行为泛化到未见过的情境中。这种能力要求我们学习能够支持此类泛化的规则和规律。与此同时，在大多数复杂环境中，任何规则都会存在例外。学习系统如何在学习一般规律与记忆例外之间取得平衡？我们认为，缺乏合适的任务范式阻碍了对这一重要能力的研究。为了填补这一空白，我们引入了一个新颖的任务——带例外的传递推理，该任务能够同时测试关系泛化能力以及对关系规则例外的记忆能力。随后，我们对一个简单且理论易于处理的神经网络学习模型（核岭回归）在广泛的表示和任务参数范围内进行了分析性的行为刻画。我们发现这些模型……

    arXiv:2605.22972v2 Announce Type: replace-cross  Abstract: Humans, animals, and modern machine learning models exhibit impressive abilities to learn complex behaviors and generalize these behaviors to unseen situations. This ability requires us to learn rules and regularities that allow for such generalizations. At the same time, in most complex environments, any rule will have its exceptions. How do learning systems balance between learning general regularities and memorizing exceptions? We argue that a lack of task paradigms has hindered the study of this essential ability. To address this gap, we introduce a novel task, transitive inference with exceptions, that tests for relational generalization and memorization of an exception to the relational rule. We then analytically characterize the behavior of a simple, theoretically tractable model of neural network learning (kernel ridge regression) across a broad family of representations and task parameters. We find that these models ca
    
[^395]: 通过多层次标注者建模提升评估的可复现性

    Improving Reproducibility in Evaluation through Multi-Level Annotator Modeling

    [https://arxiv.org/abs/2605.13801](https://arxiv.org/abs/2605.13801)

    该论文提出了一种多层次自助法建模标注者行为的方法，以应对AI评估中因人类评分者偏见与主观差异导致的可复现性危机。

    

    随着生成式AI模型（如大语言模型）变得越来越普及，确保其安全性、鲁棒性和整体可信度至关重要。然而，AI目前正面临一场由不可靠的评估和不可重复的实验结果所导致的可复现性危机。虽然人类评分者常被用于评估模型的效用和安全性，但他们在标注中引入了分歧性偏见和主观意见。克服这种差异极具挑战性，因为目前几乎没有数据可以用来研究随着标注者池的扩大，实验可重复性实际上如何提升。标准的评估实践通常依赖于每个条目少量的标注（通常为3到5个），并且缺乏对跨条目的个体差异进行建模所需的持久评分者标识符。在这项工作中，我们引入了一种多层次自助法方法来真实地建模标注者行为。

    arXiv:2605.13801v3 Announce Type: replace-cross  Abstract: As generative AI models, such as large language models (LLMs), become more pervasive, ensuring their safety, robustness, and overall trustworthiness is paramount. However, AI is currently facing a reproducibility crisis driven by unreliable evaluations and unrepeatable experimental results. While human raters are often used to assess models for utility and safety, they introduce divergent biases and subjective opinions into their annotations. Overcoming this variance is exceptionally challenging because very little data exists to study how experimental repeatability actually improves as the annotator pool grows. Standard evaluation practices typically rely on a small number of annotations per item (often 3 to 5) and lack the persistent rater identifiers necessary to model individual variance across items. In this work, we introduce a multi-level bootstrapping approach to model annotator behavior realistically. Leveraging datase
    
[^396]: 何时以及为何乐观乘性权重更新算法收敛缓慢？能量耗散的几何学

    When and Why is Optimistic Multiplicative Weights Slow? The Geometry of Energy Dissipation

    [https://arxiv.org/abs/2605.13242](https://arxiv.org/abs/2605.13242)

    本文提出了一个基于能量耗散几何的新分析框架，精确量化了解释了OMWU算法在二人零和博弈中最后迭代收敛缓慢的机理，并给出了具有唯一纳什均衡博弈上KL散度的线性收敛速率。

    

    本文研究了二人零和博弈中乐观乘性权重更新算法（OMWU）的收敛性。近期的研究已经发现了一些实例，在这些实例上OMWU的最后一次迭代可以任意缓慢地收敛，但理解这种缓慢收敛何时以及为何发生仍然是一个悬而未决的问题。在本工作中，我们开发了一个新的分析框架，为这种行为提供了精确的定量解释。我们的分析基于将算法的对偶迭代视为关于某个能量函数的乐观斜梯度下降。我们证明了对偶迭代上的能量是耗散的，并通过建立耗散幅度的紧致上界，我们的分析量化了当相应的原始迭代接近单纯形边界时出现的几何瓶颈。这进一步转化为在具有唯一纳什均衡的博弈上，KL散度意义下新的线性最后一次迭代收敛速率。

    arXiv:2605.13242v2 Announce Type: replace-cross  Abstract: This paper studies the convergence of the Optimistic Multiplicative Weights Update algorithm (OMWU) in two player zero-sum games. Recent works have identified instances on which the last-iterate of OMWU can converge arbitrarily slowly, but understanding when and why this slow convergence occurs has remained open. In this work, we develop a new analysis framework that gives sharp, quantitative explanations for this behavior. Our analysis is based on viewing the algorithm's dual iterates as an optimistic skew-gradient descent with respect to an energy function. We prove over the dual iterates that energy is dissipative, and by establishing tight bounds on the magnitude of dissipation, our analysis quantifies the geometric bottlenecks that arise when the corresponding primal iterates are close to the simplex boundary. This further translates into a new linear last-iterate convergence rate in KL divergence on games with a unique an
    
[^397]: 约束马尔可夫决策过程最后迭代收敛的增广拉格朗日方法

    Augmented Lagrangian Method for Last-Iterate Convergence for Constrained MDPs

    [https://arxiv.org/abs/2605.11694](https://arxiv.org/abs/2605.11694)

    本文提出基于经典不精确增广拉格朗日方法的通用框架，为约束马尔可夫决策过程实现了单条最后迭代策略的可证明收敛性，解决了混合策略因计算和内存开销过大而难以实际部署的问题。

    

    我们研究了无限时域、折扣约束马尔可夫决策过程（CMDP）的策略优化问题。尽管现有的理论保证通常只对混合策略成立，但部署此类策略在计算和内存方面的代价十分高昂。这导致了实际应用中的不匹配：现实中必须部署单个（最后迭代的）策略。因此，近期的理论研究集中于证明最后迭代收敛性，但大多局限于表格型设置或实践中很少使用的算法变体。为解决这一问题，我们采用约束优化中经典的不精确增广拉格朗日（AL）方法，提出了一个针对CMDP的、具有可证明最后迭代收敛性的通用框架。我们首先关注表格型设置，并提出使用投影Q上升（PQA）来求解AL子问题。结合PQA的理论保证与标准AL方法的性质（摘要在此处被截断）

    arXiv:2605.11694v2 Announce Type: replace  Abstract: We study policy optimization for infinite-horizon, discounted constrained Markov decision processes (CMDPs). While existing theoretical guarantees typically hold for the mixture policy, deploying such a policy is computationally and memory intensive. This leads to a practical mismatch where a single (last-iterate) policy must be deployed. Recent theoretical works have thus focused on proving last-iterate convergence, but are largely limited to the tabular setting or to algorithmic variants that are rarely used in practice. To address this, we use the classic inexact augmented Lagrangian ($\texttt{AL}$) method from constrained optimization, and propose a general framework with provable last-iterate convergence for CMDPs. We first focus on the tabular setting and propose to solve the $\texttt{AL}$ sub-problem with projected Q-ascent ($\texttt{PQA}$). Combining the theoretical guarantees of $\texttt{PQA}$ and the standard $\texttt{AL}$ 
    
[^398]: 双时钟与创新窗口：生成模型何时以及如何学习规则

    The two clocks and the innovation window: When and how generative models learn rules

    [https://arxiv.org/abs/2605.10019](https://arxiv.org/abs/2605.10019)

    该论文揭示生成模型训练中存在两个时间尺度——“规则有效时钟”与“记忆化时钟”，并定义了两者的“创新窗口”：模型只有在该窗口内才能学到真正的规则而非记忆训练数据，且这两个时钟分别受规则复杂度、模型容量和数据规模的不同规律支配。

    

    在有限数据上训练的生成模型面临一个根本性矛盾：其分数匹配或下一词预测目标会收敛于经验训练分布，而非我们真正想学习的总体分布。利用规则有效的合成任务，我们在两个训练时间尺度上追踪这一矛盾：$\tau_{\mathrm{rule}}$，即生成结果首次变得规则有效的步骤；以及 $\tau_{\mathrm{mem}}$，即模型开始复现训练样本的步骤。我们以奇偶校验任务为核心，并扩展到其他二值规则与组合谜题，刻画了这两个时钟如何依赖于学习设置的关键方面。具体而言，我们证明 $\tau_{\mathrm{rule}}$ 随规则复杂度的增加而增大，随模型容量的增大而减小；而 $\tau_{\mathrm{mem}}$ 对规则近似不变，且几乎与数据集规模 $N$ 呈线性关系。我们将创新窗口定义为区间 $[\tau_{\mathrm{rule}}$（原文摘要在此处截断）

    arXiv:2605.10019v2 Announce Type: replace-cross  Abstract: Generative models trained on finite data face a fundamental tension: their score-matching or next-token objective converges to the empirical training distribution rather than the population distribution we seek to learn. Using rule-valid synthetic tasks, we trace this tension across two training timescales: $\tau_{\mathrm{rule}}$, the step at which generations first become rule-valid, and $\tau_{\mathrm{mem}}$, the step at which models begin reproducing training samples. Focusing on parity and extending to other binary rules and combinatorial puzzles, we characterize how these two clocks depend on key aspects of the learning setup. Specifically, we show that $\tau_{\mathrm{rule}}$ increases with rule complexity and decreases with model capacity, while $\tau_{\mathrm{mem}}$ is approximately invariant to the rule and scales nearly linearly with dataset size $N$. We define the innovation window as the interval $[\tau_{\mathrm{rule
    
[^399]: 金缮：通过修复可执行知识库来学习策略

    Kintsugi: Learning Policies by Repairing Executable Knowledge Bases

    [https://arxiv.org/abs/2605.09487](https://arxiv.org/abs/2605.09487)

    Kintsugi 提出了一种白盒策略学习框架，将具身智能体的策略改进建模为对类型化可执行知识库的验证式修复与局部编辑，使策略知识可检查、可验证、可重组和可重用，而非依赖测试时的语言模型推理。

    

    现代具身智能体取得了令人瞩目的性能，但其任务知识通常存储在神经权重、潜在状态或提示绑定的记忆中，这使得个体策略知识难以检查、验证、重组和重用。我们提出 Kintsugi，一个白盒策略学习框架，它将具身策略的改进视为由验证器把关的类型化可执行知识库（KB）的构建过程。Kintsugi 将任务级策略知识表示为可组合的类型化条目——谓词、算子、策略模式、监视器、恢复规则、经验记录和目标——并通过从轨迹证据中归纳出的局部类型化编辑来改进这一产物，而非依赖测试时的语言模型推理。在 rollout 之间，一个受工具约束的智能体编辑循环诊断轨迹失败，将其定位到可编辑的知识库层，并提出候选编辑。一个确定性的验证门接受……（摘要原文在此处截断，内容不完整）

    arXiv:2605.09487v2 Announce Type: replace  Abstract: Modern embodied agents achieve impressive performance, but their task knowledge is often stored in neural weights, latent state, or prompt-bound memory, making individual policy knowledge difficult to inspect, validate, recombine, and reuse. We introduce \textbf{Kintsugi}, a white-box policy-learning framework that treats embodied policy improvement as verifier-gated construction of a typed executable Knowledge Base (KB). Kintsugi represents task-level policy knowledge as composable typed entries -- predicates, operators, policy schemas, monitors, recovery rules, experience records, and goals -- and improves this artifact through localized typed edits induced from rollout evidence, rather than relying on test-time language-model reasoning. Between rollouts, a tool-constrained agentic editing loop diagnoses trajectory failures, localizes them to editable KB layers, and proposes candidate edits. A deterministic verification gate admits
    
[^400]: 半离散流匹配的镶嵌剖分

    Tessellations of Semi-Discrete Flow Matching

    [https://arxiv.org/abs/2605.07513](https://arxiv.org/abs/2605.07513)

    该论文证明了半离散流匹配中的终端分配区域同胚于开单位球，但与最优传输中的拉盖尔单元不同，这些区域可以是非凸的且具有弯曲边界。

    

    我们研究了半离散设定下的流匹配，其中高斯源分布被输运至由有限个点支撑的离散目标分布。这一半离散情形正是流匹配用于生成建模背后的理论设定，此时目标分布由有限数据集表示。在这种半离散情形下，流匹配的精确速度场具有闭式表达形式，这使得我们可以独立于优化与近似效应来分析终端流映射所诱导的几何结构。我们研究了终端分配区域，即目标原子在终端流映射下的原像。我们证明这些区域同胚于开单位球。与此同时，一个平面四点示例表明，这些区域与半离散最优传输中出现的拉盖尔单元可能截然不同：它们可以是非凸的，并且具有弯曲的边界。

    arXiv:2605.07513v2 Announce Type: replace  Abstract: We study Flow Matching in a semi-discrete setting where a Gaussian source is transported toward a discrete target supported on finitely many points. This semi-discrete regime is the theoretical setting behind the use of Flow Matching for generative modeling, where the target distribution is represented by a finite dataset. In this semi-discrete regime, the exact Flow Matching velocity field is available in closed form, which makes it possible to analyze the geometry induced by the terminal flow map independently of optimization and approximation effects. We investigate the terminal assignment regions, namely the preimages of the target atoms under the terminal flow. We show that these regions are homeomorphic to the open unit ball. At the same time, a planar four-point example shows that these cells can differ sharply from Laguerre cells arising in semi-discrete optimal transport: they may be non-convex, have curved boundaries, and e
    
[^401]: VQ-SAD：用于分子生成的向量量化结构感知扩散模型

    VQ-SAD: Vector Quantized Structure Aware Diffusion For Molecule Generation

    [https://arxiv.org/abs/2605.00354](https://arxiv.org/abs/2605.00354)

    提出VQ-SAD方法，通过冻结的VQ-VAE将原子和键编码量化为潜在变量并在潜在空间中执行扩散，同时结合结构信息实现可学习的节点和边噪声调度，用于更紧凑、更具结构感知能力的分子生成。

    

    许多基于扩散模型的分子生成方法直接在原始分子数据上进行操作，而不是在更紧凑的潜在空间中应用扩散过程。为了解决这一问题，我们利用向量量化在潜在空间中对扩散进行建模；这些量化的原子和边编码在更低维的投影空间中产生了更紧凑的表示。基于扩散的分子生成方法的另一个局限性在于节点和边噪声调度中缺乏系统性的结构建模。为了同时克服这两个挑战，我们将原子和化学键编码视为通过VQ-VAE学习到的潜在变量，并在所得的潜在空间中执行扩散。我们提出了VQ-SAD，该方法首先训练一个VQ-VAE并将其冻结，然后利用其原子和键码本作为下游扩散过程的分词器。随后，VQ-SAD将量化的潜在变量与结构信息相结合，在一个具有可学习节点和边噪声调度的扩散模型中……

    arXiv:2605.00354v2 Announce Type: replace-cross  Abstract: Many diffusion-based molecule generation methods operate directly on raw molecular data rather than applying diffusion in a more compact latent space. To address this, we model diffusion in latent space using vector quantization; these quantized atom and edge codes yield a more compact representation in a lower-dimensional projected space. Another limitation of diffusion-based molecule generation is the lack of systematic structural modeling in node and edge noise schedules. To overcome both challenges, we treat atom and bond codes as latent variables learned via a VQ-VAE and perform diffusion in the resulting latent space. We introduce VQ-SAD, which first trains a VQ-VAE, keeps it frozen, and uses its atom and bond codebooks as tokenizers for the downstream diffusion process. VQ-SAD then combines quantized latent variables with structural information in learnable node and edge noise schedules within a diffusion model that has 
    
[^402]: 超越重要性采样：拒绝策略优化

    Beyond Importance Sampling: Rejection Policy Optimization

    [https://arxiv.org/abs/2604.14895](https://arxiv.org/abs/2604.14895)

    提出拒绝策略优化（RPO），用有界可微的sigmoid接受门控替代重要性比率加权，通过其诱导的有效梯度权重 $w(r)=r\,g'(r)$ 平滑抑制极端比率样本的梯度贡献，从而在理论上保证梯度偏差有限且梯度估计二阶矩有界。

    

    在多个epoch上复用每批rollout的策略优化器，通常用重要性比率 $r_\theta=\pi_\theta/\pi_\text{old}$ 或其截断版本对每个样本加权。我们研究了一种替代方案——拒绝策略优化（RPO），其代理目标用有界、可微的接受门控 $g(r_\theta)\in[0,1]$ 取代了 $r_\theta$。真正起作用的量并非门控本身，而是它诱导出的有效梯度权重 $w(r)=r\,g'(r)$：对于全文所采用的sigmoid门控，当 $r\to\infty$ 时 $g\to1$ 而 $w\to0$，因此极端比率样本的梯度贡献被平滑地抑制。在代理目标层面，我们证明RPO梯度与重要性加权代理梯度之间的偏差在重尾比率下保持有界；只要 $w$ 有界，其单样本梯度估计器的二阶矩就有界；并且最大状态KL信任区域……（摘要在此处截断）

    arXiv:2604.14895v2 Announce Type: replace-cross  Abstract: Policy optimizers that reuse each batch of rollouts for several epochs weight every sample by the importance ratio $r_\theta=\pi_\theta/\pi_\text{old}$ or by a clipped version of it. We study an alternative, \textbf{Rejection Policy Optimization (RPO)}, whose surrogate replaces $r_\theta$ with a bounded, differentiable \emph{acceptance gate} $g(r_\theta)\in[0,1]$. The operative quantity is not the gate itself but the effective gradient weight $w(r)=r\,g'(r)$ that it induces: for the sigmoid gate used throughout, $g\to1$ while $w\to0$ as $r\to\infty$, so the gradient contribution of extreme-ratio samples is smoothly suppressed. At the level of the surrogate, we show that the RPO gradient deviates from the importance-weighted surrogate gradient by an amount that stays finite under heavy-tailed ratios, that its single-sample gradient estimator has a bounded second moment whenever $w$ is bounded, and that a max-state KL trust regio
    
[^403]: 保持结构与稳定性的端口哈密顿系统学习

    Structure- and Stability-Preserving Learning of Port-Hamiltonian Systems

    [https://arxiv.org/abs/2604.13297](https://arxiv.org/abs/2604.13297)

    提出了一种放宽凸性约束、可保留哈密顿结构并支持多平衡点稳定性学习的神经网络端口哈密顿系统建模方法。

    

    本文研究了端口哈密顿系统的数据驱动建模问题，同时保持其内在的哈密顿结构和稳定性特性。我们提出了一种新颖的基于神经网络的端口哈密顿建模技术，放宽了基于神经网络的哈密顿近似中通常施加的凸性约束，从而提升了模型的表达能力和泛化能力。通过去除这一限制，所提出的方法能够采用更一般的非凸哈密顿表示，以增强建模的灵活性和准确性。此外，所提出的方法将稳定平衡点的信息融入学习过程，使学习到的模型能够保持多个孤立平衡点的稳定性，而不像传统方法那样仅限于单个平衡点。文中通过两个数值实验验证了所提方法的有效性。

    arXiv:2604.13297v2 Announce Type: replace-cross  Abstract: This paper investigates the problem of data-driven modeling of port-Hamiltonian systems while preserving their intrinsic Hamiltonian structure and stability properties. We propose a novel neural-network-based port-Hamiltonian modeling technique that relaxes the convexity constraint commonly imposed by neural network-based Hamiltonian approximations, thereby improving the expressiveness and generalization capability of the model. By removing this restriction, the proposed approach enables the use of more general non-convex Hamiltonian representations to enhance modeling flexibility and accuracy. Furthermore, the proposed method incorporates information about stable equilibria into the learning process, allowing the learned model to preserve the stability of multiple isolated equilibria rather than being restricted to a single equilibrium as in conventional methods. Two numerical experiments are conducted to validate the effectiv
    
[^404]: 基于虚拟节点的扩散-对比图神经网络用于无监测地区的风速临近预报

    A Diffusion-Contrastive Graph Neural Network with Virtual Nodes for Wind Nowcasting in Unmonitored Locations

    [https://arxiv.org/abs/2604.10328](https://arxiv.org/abs/2604.10328)

    该论文在扩散-对比图神经网络中引入“虚拟节点”，构建深度自监督框架，无需部署新传感器即可实现对无观测站地区的风速临近预报，并在荷兰数据上显著降低了预报误差。

    

    准确的天气临近预报仍然是大氣科学的核心挑战之一，对气候韧性、能源安全和灾害防御具有重要意义。由于不可能在所有地方都部署观测站，一些地区缺乏密集的观测网络，导致这些没有本地站点观测的区域的短期风速预测不可靠。本文提出了一种深度图自监督框架，无需部署新传感器即可将临近预报能力扩展到此类无监测地区。我们的方法在基于扩散和对比学习的图神经网络中引入“虚拟节点”，使模型能够学习没有直接测量数据地点的风况（即风速、风向和阵风）。利用覆盖荷兰的高时间分辨率气象站数据，我们证明该方法降低了风速临近预报的平均绝对误差（MAE）……

    arXiv:2604.10328v2 Announce Type: replace-cross  Abstract: Accurate weather nowcasting remains one of the central challenges in atmospheric science, with critical implications for climate resilience, energy security, and disaster preparedness. Since it is not feasible to deploy observation stations everywhere, some regions lack dense observational networks, resulting in unreliable short-term wind predictions across those locations without local station observations. Here we present a deep graph self-supervised framework that extends nowcasting capability into such unmonitored locations without requiring new sensors. Our approach introduces "virtual nodes" into a diffusion and contrastive-based graph neural network, enabling the model to learn wind condition (i.e., speed, direction and gusts) in places with no direct measurements. Using high-temporal resolution weather station data across the Netherlands, we demonstrate that this approach reduces nowcast mean absolute error (MAE) of win
    
[^405]: 部分多标签学习中的聚类隶属度与标签置信度解耦

    Decoupling cluster membership and label confidence for partial multi-label learning

    [https://arxiv.org/abs/2604.09359](https://arxiv.org/abs/2604.09359)

    提出DC-PML方法，将聚类隶属度与标签置信度解耦建模，避免了用归一化隶属度加权置信度修正所导致对低隶属度相关标签监督被削弱的问题。

    

    arXiv:2604.09359v2 公告类型：替换 摘要：部分多标签学习（PML）通过从候选标签集中学习来减少标注工作量，候选标签集包含所有相关标签，并可能包含无关标签。然而，归一化的聚类隶属度刻画的是相对的原型分配情况，而多个候选标签可能同时与一个实例相关。使用这种隶属度来加权置信度修正，可能会削弱对具有低隶属度的相关标签的监督。为解决这一问题，我们提出了面向部分多标签学习的解耦聚类隶属度与标签置信度方法（DC-PML），该方法使用归一化隶属度分别建模原型分配与候选标签相关性，并采用各自有界的置信度。这两个分数共同加权正类聚类原型拟合，而由原型导出的软目标则直接监督标签置信度，无需隶属度加权。修正后的置信度用于监督分类器训练，并且（原文摘要至此截断）

    arXiv:2604.09359v2 Announce Type: replace  Abstract: Partial multi-label learning (PML) reduces annotation effort by learning from candidate label sets that contain all relevant labels and may include irrelevant ones. However, normalized cluster memberships characterize relative prototype allocation, whereas multiple candidate labels may simultaneously be relevant to an instance. Using such memberships to weight confidence refinement may weaken supervision for relevant labels with low memberships. To address this issue, we propose Decoupling Cluster Membership and Label Confidence for Partial Multi-Label Learning (DC-PML), which separately models prototype allocation and candidate-label relevance using normalized memberships and individually bounded confidences. The two scores jointly weight positive cluster prototype fitting, while prototype-derived soft targets directly supervise label confidences without membership weighting. The refined confidences supervise classifier training and
    
[^406]: VertAX：一个用于学习上皮组织力学的可微分顶点模型

    VertAX: a differentiable vertex model for learning epithelial tissue mechanics

    [https://arxiv.org/abs/2604.06896](https://arxiv.org/abs/2604.06896)

    提出了基于JAX的可微分顶点模型框架VertAX，将上皮组织力学的正向模拟、参数推断和逆向设计统一于双层优化中，并系统比较了三种通过力学平衡求导的策略。

    

    上皮组织通过细胞间的局部力学相互作用进行重塑，这一过程可以被顶点模型很好地捕捉。然而，顶点模型的众多参数使得从数据中进行推断以及设计目标行为变得具有挑战性。我们提出了VertAX，这是一个基于JAX的可微分框架，它在双层优化中统一了正向模拟、参数推断和逆向设计，并支持用户自定义的能量函数和代价函数。我们对三种通过力学平衡进行求导的策略（自动微分、隐式微分和平衡传播）进行了基准测试，发现它们通常能同样好地恢复参数，主要差异在于计算成本。参数推断可能受到力学平衡的限制，因为力学平衡会放大微小的几何误差，这一效应可以通过截断弛豫或Hessian加权的代价函数来补偿。我们展示了VertAX在从显微图像中进行力推断以及逆向设计方面的潜力。

    arXiv:2604.06896v2 Announce Type: replace  Abstract: Epithelial tissues reshape through local mechanical interactions among cells, a process well captured by vertex models. However, their many parameters make inference from data and design of target behaviors challenging. We introduce VertAX, a differentiable JAX-based framework that unifies forward simulation, parameter inference and inverse design within bilevel optimization, with user-defined energies and costs. We benchmark three strategies for differentiating through mechanical equilibrium (automatic differentiation, implicit differentiation and equilibrium propagation) and find that they generally recover parameters equally well and differ mainly in computational cost. Parameter inference can be limited by mechanical equilibrium, which amplifies small geometric errors, an effect compensated by truncated relaxations or Hessian-weighted costs. We demonstrate VertAX's potential on force inference from microscopy images and on the in
    
[^407]: Gym-Anything：将任意软件转化为智能体环境

    Gym-Anything: Turn Any Software into an Agent Environment

    [https://arxiv.org/abs/2604.06126](https://arxiv.org/abs/2604.06126)

    Gym-Anything 提出多智能体框架，通过编码智能体自动配置软件并生成安装证据、审计智能体依据质量清单独立验证，从而将任意软件自动转化为计算机使用智能体的交互环境，并已应用于覆盖广泛职业的 200 个软件应用。

    

    计算机使用智能体有望协助广泛的数字经济活动。然而，当前的研究大多局限于少量软件上的短时程任务。一个关键原因是，为复杂软件创建环境需要耗费大量的时间和人力，因而难以规模化。为解决这一问题，我们提出了 Gym-Anything，一个能够将任意软件转换为交互式计算机使用环境的框架。我们将环境创建本身构建为一个多智能体任务：一个编码智能体负责编写安装脚本、下载真实世界数据并配置软件，同时生成安装正确的（视觉）证据；随后，一个独立的审计智能体依据质量检查清单对环境安装证据进行验证。基于以美国 GDP 数据为依据的经济价值职业分类体系，我们将该流程应用于 200 个具有广泛职业覆盖面的软件应用程序。

    arXiv:2604.06126v2 Announce Type: replace-cross  Abstract: Computer-use agents hold the promise of assisting in a wide range of digital economic activities. However, current research has largely focused on short-horizon tasks over a limited set of software. A key reason is that creating environments for complex software requires significant time and human effort, and therefore does not scale. To address this, we introduce Gym-Anything, a framework for converting any software into an interactive computer-use environment. We frame environment creation itself as a multi-agent task: a coding agent writes setup scripts, downloads real-world data, and configures the software, while producing (visual) evidence of correct setup. An independent audit agent then verifies evidence for environment setup against a quality checklist. Using a taxonomy of economically valuable occupations grounded in U.S. GDP data, we apply this pipeline to 200 software applications with broad occupational coverage. T
    
[^408]: 通过策略驱动模型重构蛋白质残基网络以探索蛋白质折叠路径

    Towards protein folding pathways by reconstructing protein residue networks with a policy-driven model

    [https://arxiv.org/abs/2604.04677](https://arxiv.org/abs/2604.04677)

    该研究改进了策略驱动的PD-ND方法，通过证明部分天然捷径网络的接触级数与两类及多态蛋白的折叠速率强相关（皮尔逊系数最高达-0.94），为PD-ND轨迹作为蛋白质折叠路径的合理性提供了量化证据。

    

    本报告前序版本中提出的策略驱动ND方法（PD-ND）的性能准则被修改为纳入接触级数，这是一种已知的单值描述符，用以刻画天然折叠结构的复杂度，并与两类折叠蛋白的折叠速率显著相关。研究发现，部分天然捷径网络的接触级数与两类及多态蛋白的折叠速率均存在相关性：在52个两类折叠蛋白上皮尔逊相关系数为-0.86，在21个多态蛋白上为-0.94。对于两类折叠蛋白而言，这种关联在折叠家族层面同样显著，三个相关系数均小于-0.77。这一结果并不否定PD-ND轨迹作为折叠路径的合理性，因为这些轨迹确实会访问以部分（<60%）完成的天然捷径网络形式存在的构象，且相关测量值与蛋白质折叠速率相锚定。然而，该相关性……（摘要原文在此处截断）

    arXiv:2604.04677v2 Announce Type: replace-cross  Abstract: The performance criterion of the policy-driven ND method (PD-ND) introduced in the previous version of this report is modified to involve contact-order, which is a known single-value descriptor of native fold structural complexity associated significantly with folding rates of two-state folders. It is observed that contact-orders of partial native shortcut networks correlate with folding rates of both two- and multi-state proteins. The Pearson correlation coefficient is -0.86 over 52 two-state folders, and -0.94 over 21 multi-state folders. For two-state folders, the association is significant also at the fold-family level, with all three coefficients less than -0.77. This result does not reject the folding pathway plausibility of PD-ND trajectories since they do visit configurations, in the form of partially (< 60%) complete native shortcut networks, with measurements anchored to protein folding rates. However, the correlation
    
[^409]: 无界密度比估计及其在协变量偏移适应中的应用

    Unbounded Density Ratio Estimation and Its Application to Covariate Shift Adaptation

    [https://arxiv.org/abs/2603.29725](https://arxiv.org/abs/2603.29725)

    提出了一种利用源和目标分布无标签数据的三步估计框架（相对密度比估计—截断—逆变换）来估计无界密度比，并将其作为重要性权重实现稳健的协变量偏移回归适应。

    

    本文研究了无界密度比估计这一关键但尚未被充分研究的问题及其在协变量偏移适应中的应用。现有文献通常假设密度比是一致有界或完全已知的——这些条件在现实场景中经常被违反，从而造成了理论与实践之间的显著差距。为弥合这一差距，我们直接处理无界密度比，并将其融入重要性加权中以实现稳健的协变量偏移适应。我们提出了一个新颖的三步估计框架，利用来自源分布和目标分布的无标签数据：（1）估计相对密度比；（2）施加截断操作；（3）将截断后的估计变换回标准密度比。所得估计随后被用作协变量偏移下回归的重要性权重。我们建立了严格的非渐近收敛（结果，原文在此处被截断）。

    arXiv:2603.29725v2 Announce Type: replace-cross  Abstract: This paper addresses the critical yet understudied problem of unbounded density ratio estimation and its application to covariate shift adaptation. Existing literature typically assumes that density ratios are either uniformly bounded or completely known--conditions frequently violated in real-world settings, creating a significant gap between theory and practice. To bridge this gap, we directly tackle unbounded density ratios and integrate them into importance weighting for robust covariate shift adaptation. We propose a novel three-step estimation framework leveraging unlabeled data from both source and target distributions: (1) estimating a relative density ratio; (2) applying a truncation operation; and (3) transforming the truncated estimate back into the standard density ratio. The resulting estimates are then utilized as importance weights for regression under covariate shift. We establish rigorous, non-asymptotic conver
    
[^410]: SALMUBench：一个敏感关联级多模态遗忘基准测试

    SALMUBench: A Benchmark for Sensitive Association-Level Multimodal Unlearning

    [https://arxiv.org/abs/2603.26316](https://arxiv.org/abs/2603.26316)

    该论文提出了SALMUBench，一个用于评估多模态模型中敏感关联级信息遗忘的基准测试，通过受损模型与干净模型的对比以及结构化保留集评估协议，能够精确衡量遗忘效果与附带损害。

    

    随着像CLIP这样的多模态模型成为下游系统不可或缺的组成部分，移除敏感信息的需求变得至关重要。然而，针对对比训练编码器的机器遗忘研究仍然不足，且现有评估方法无法诊断细粒度、关联级别的遗忘。我们提出了SALMUBench（敏感关联级多模态遗忘），这是一个基于包含6万个角色-属性关联的合成数据集和两个基础模型构建的基准：一个被这些数据污染的受损模型和一个不含这些数据的干净模型。为了隔离遗忘效果，两个模型均在相同的4亿对保留基础数据上从头训练，其中受损模型额外在敏感数据集上进行了训练。我们提出了一种新颖的评估协议，采用结构化的保留集（保留身份、保留关联）来精确衡量遗忘效果与附带损害。我们的基准测试揭示，虽然效用效……

    arXiv:2603.26316v2 Announce Type: replace-cross  Abstract: As multimodal models like CLIP become integral to downstream systems, the need to remove sensitive information is critical. However, machine unlearning for contrastively-trained encoders remains underexplored, and existing evaluations fail to diagnose fine-grained, association-level forgetting. We introduce SALMUBench (Sensitive Association-Level Multimodal Unlearning), a benchmark built upon a synthetic dataset of 60K persona-attribute associations and two foundational models: a Compromised model polluted with this data, and a Clean model without it. To isolate unlearning effects, both are trained from scratch on the same 400M-pair retain base, with the Compromised model additionally trained on the sensitive set. We propose a novel evaluation protocol with structured holdout sets (holdout identity, holdout association) to precisely measure unlearning efficacy and collateral damage. Our benchmark reveals that while utility-effi
    
[^411]: 具有共同协方差矩阵的多维高斯混合模型的模型选择与参数估计

    Model Selection and Parameter Estimation for Multidimensional Gaussian Mixture Models with a Common Covariance Matrix

    [https://arxiv.org/abs/2603.19657](https://arxiv.org/abs/2603.19657)

    该论文针对已知共同协方差矩阵的多维高斯混合模型，提出基于傅里叶协方差矩阵的谱方法进行模型阶数选择与分量均值估计，证明了区分 $k$ 分量与 $(k-1)$ 分量混合模型需要 $\Omega(\Delta^{-(4k-4)})$ 个样本的极小化极大下界，并给出了样本量为 $\Delta^{-(8k-8)}$ 阶的谱阈值oracle估计器、实用的奇异值比率估计器以及基于MUSIC型投影目标的分数初始化梯度下降均值估计方法。

    

    我们研究了具有已知共同协方差矩阵的多维高斯混合模型的模型阶数选择与分量均值估计问题。利用经验特征函数测量，我们构造了傅里叶协方差矩阵，其总体对应矩阵的秩等于混合分量的数量。我们建立了一个极小化极大下界，表明将分离的 $k$ 分量混合模型与 $(k-1)$ 分量混合模型类别区分开来需要 $\Omega(\Delta^{-(4k-4)})$ 个样本。随后，我们开发了一个谱阈值oracle估计器，对于固定的 $k$，其充分样本量为 $\Delta^{-(8k-8)}$ 阶，并同时提出了一个实用的奇异值比率估计器。在给定模型阶数的情况下，我们通过在MUSIC型投影目标上采用分数初始化的梯度下降来估计分量均值。在显式的样本量条件下，合格的样本初始化位于经认证的吸引区域内。

    arXiv:2603.19657v2 Announce Type: replace-cross  Abstract: We study model-order selection and component-mean estimation for multidimensional Gaussian mixture models with a known common covariance matrix. Using empirical characteristic-function measurements, we construct Fourier covariance matrices whose population counterparts have rank equal to the number of mixture components. We establish a minimax lower bound showing that distinguishing a separated $k$-component mixture from the class of $(k-1)$-component mixtures requires $\Omega(\Delta^{-(4k-4)})$ samples. We then develop an oracle spectral-thresholding estimator with a sufficient sample size of order $\Delta^{-(8k-8)}$ for fixed $k$, together with a practical singular-value-ratio estimator. Given the model order, we estimate the component means by score-initialized gradient descent on a MUSIC-type projection objective. Under an explicit sample-size condition, a qualifying sample initialization lies in a certified attraction regi
    
[^412]: 基于非线性恢复力最小-最大表示的数据驱动受迫响应分析

    Data-driven forced response analysis with min-max representations of nonlinear restoring forces

    [https://arxiv.org/abs/2603.16746](https://arxiv.org/abs/2603.16746)

    本文提出了一种数据驱动的非线性辨识方法，将带初始间隙的分段线性弹簧（由带偏置的最小-最大函数组合实现）作为神经网络激活函数，通过线性回归逼近机械系统的非线性恢复力。

    

    本文讨论了一种新颖的数据驱动非线性辨识方法，适用于具有非线性恢复力（如多项式、分段线性以及一般位移依赖型非线性）的机械系统。所提出的方法建立在万能逼近定理的基础上，该定理指出非线性函数可以通过人工神经网络框架中激活函数的线性组合来逼近。该方法利用带初始间隙的分段线性弹簧作为人工神经网络中神经元的激活函数。首先构建一个带初始间隙的分段线性弹簧库，然后通过求解线性回归问题来确定各弹簧对非线性恢复力的贡献。分段线性弹簧通过带偏置的最小值和最大值函数的组合来实现。该方法被应用于Duffing振子等系统。

    arXiv:2603.16746v2 Announce Type: replace-cross  Abstract: This paper discusses a novel data-driven nonlinearity identification method for mechanical systems with nonlinear restoring forces such as polynomial, piecewise-linear, and general displacement-dependent nonlinearities. The proposed method is built upon the universal approximation theorem that states that a nonlinear function can be approximated by a linear combination of activation functions in artificial neural network framework. The proposed approach utilizes piecewise linear springs with initial gaps to act as the activation functions of the neurons of artificial neural networks. A library of piecewise linear springs with initial gaps are constructed, and the contributions of the springs on the nonlinear restoring force are determined by solving the linear regression problems. The piecewise linear springs are realized by combinations of min and max functions with biases. The proposed method is applied to a Duffing oscillato
    
[^413]: 潜在推理方法在弱监督与强监督下的表现如何？

    How Do Latent Reasoning Methods Perform Under Weak and Strong Supervision?

    [https://arxiv.org/abs/2602.22441](https://arxiv.org/abs/2602.22441)

    本文对潜在推理方法进行了全面分析，揭示了其普遍存在的捷径行为（即不依赖潜在推理也能获得高准确率），并检验了潜在推理支持潜在空间中类BFS式探索的假设。

    

    潜在推理（latent reasoning）最近被提出作为一种推理范式，它通过在潜在空间而非文本空间中生成步骤来执行多步推理。该范式通过在连续潜在空间中进行多步计算，使推理能够超越离散的语言标记。尽管已有大量研究致力于提升潜在推理的性能，但其内部机制仍未得到充分研究。在这项工作中，我们对潜在推理方法进行了全面分析，以更好地理解潜在表示在该过程中的作用和行为。我们在具有不同监督水平的潜在推理方法中发现了两个关键问题。首先，我们观察到普遍存在的捷径行为，即这些方法在不依赖潜在推理的情况下就能取得很高的准确率。其次，我们检验了潜在推理支持在潜在空间中进行类似广度优先搜索（BFS）式探索的假设，并且……

    arXiv:2602.22441v2 Announce Type: replace  Abstract: Latent reasoning has been recently proposed as a reasoning paradigm and performs multi-step reasoning through generating steps in the latent space instead of the textual space. This paradigm enables reasoning beyond discrete language tokens by performing multi-step computation in continuous latent spaces. Although there have been numerous studies focusing on improving the performance of latent reasoning, its internal mechanisms remain not fully investigated. In this work, we conduct a comprehensive analysis of latent reasoning methods to better understand the role and behavior of latent representation in the process. We identify two key issues across latent reasoning methods with different levels of supervision. First, we observe pervasive shortcut behavior, where they achieve high accuracy without relying on latent reasoning. Second, we examine the hypothesis that latent reasoning supports BFS-like exploration in latent space, and f
    
[^414]: LEVDA：基于可微动力学的潜空间集合变分数据同化

    LEVDA: Latent Ensemble Variational Data Assimilation via Differentiable Dynamics

    [https://arxiv.org/abs/2602.19406](https://arxiv.org/abs/2602.19406)

    LEVDA提出了一种在预训练可微神经动力学代理模型的低维潜空间中进行四维集合变分优化的数据同化方法，无需伴随代码即可联合同化状态与未知参数。

    

    长期地球物理预报从根本上受到混沌动力学和数值误差的限制。虽然数据同化可以缓解这些问题，但经典的变分平滑器需要计算代价高昂的切线性和伴随模型。相反，近期高效的潜空间滤波方法通常施加较弱的轨迹级约束，并且假设观测网格是固定的。为了弥合这一差距，我们提出了潜空间集合变分数据同化（LEVDA），这是一种在预训练的可微神经动力学代理模型的低维潜空间中运行的非线性集合空间变分平滑器。通过在集合子空间内执行四维集合变分优化，LEVDA无需伴随代码或辅助的观测到潜空间编码器，即可联合同化状态和未知参数。利用代理模型完全可微、时间和空间连续的特性，LEVDA……

    arXiv:2602.19406v2 Announce Type: replace  Abstract: Long-range geophysical forecasts are fundamentally limited by chaotic dynamics and numerical errors. While data assimilation can mitigate these issues, classical variational smoothers require computationally expensive tangent-linear and adjoint models. Conversely, recent efficient latent filtering methods often enforce weak trajectory-level constraints and assume fixed observation grids. To bridge this gap, we propose Latent Ensemble Variational Data Assimilation (LEVDA), a nonlinear ensemble-space variational smoother that operates in the low-dimensional latent space of a pretrained differentiable neural dynamics surrogate. By performing four-dimensional ensemble-variational optimization within an ensemble subspace, LEVDA jointly assimilates states and unknown parameters without adjoint code or auxiliary observation-to-latent encoders. Leveraging the fully differentiable, continuous-in-time-and-space nature of the surrogate, LEVDA a
    
[^415]: 通过探索-利用优化加速大规模数据集蒸馏

    Accelerating Large-Scale Dataset Distillation via Exploration-Exploitation Optimization

    [https://arxiv.org/abs/2602.15277](https://arxiv.org/abs/2602.15277)

    提出探索-利用蒸馏方法E²D，通过谱初始化与两阶段定向优化消除冗余初始化和低信号区域的均匀优化，从而加速大规模数据集蒸馏并缓解效率-精度权衡。

    

    数据集蒸馏将大型训练集压缩为紧凑的合成数据集，在保持下游性能的同时降低训练和存储成本。现有的解耦式大规模方法仍然面临效率与精度的权衡：一类是快速但基于选择的方法，另一类是性能更强但需要大量计算的基于优化的方法。我们从冗余的角度重新审视这一权衡，发现低效率来源于两个方面：冗余的初始化以及对学习信号有限区域进行的均匀优化。我们提出了探索-利用蒸馏（E²D），将谱初始化与有针对性的两阶段优化相结合。谱初始化通过平衡残差教师特征覆盖与教师置信度代表性来选择完整图像，从而产生一个多样化且语义可靠的初始集合。探索阶段随后识别……

    arXiv:2602.15277v3 Announce Type: replace-cross  Abstract: Dataset distillation compresses large training sets into compact synthetic datasets that reduce training and storage costs while preserving downstream performance. Existing decoupled large-scale methods still face an efficiency-accuracy trade-off, spanning fast selection-based approaches and optimization-based approaches that achieve stronger performance but require extensive computation. We revisit this trade-off from a redundancy perspective and find that inefficiency arises from both redundant initialization and uniform optimization over regions with limited learning signal. We propose Exploration-Exploitation Distillation (E$^2$D), which combines spectral initialization with targeted two-phase optimization. Spectral initialization selects full images by balancing residual teacher-feature coverage and teacher-confidence representativeness, producing a diverse and semantically reliable starting set. Exploration then identifie
    
[^416]: f-GRPO 及更多：面向通用大语言模型对齐的基于散度的强化学习算法

    f-GRPO and Beyond: Divergence-Based Reinforcement Learning Algorithms for General LLM Alignment

    [https://arxiv.org/abs/2602.05946](https://arxiv.org/abs/2602.05946)

    该论文将基于散度的对齐损失设计框架从偏好监督扩展到通用大语言模型对齐（包括可验证奖励的强化学习），提出了 f-GRPO 和 f-HAL 两类算法，证明其能估计奖励对齐与未对齐分布之间的 f-散度并保证对齐后的期望奖励提升。

    

    最近的研究表明，偏好对齐目标可以被解释为对齐（偏好）分布与未对齐（较不偏好）分布之间的散度估计器，从而为设计对齐损失提供了有原则的方法。然而，这一观点迄今为止仅限于基于偏好的监督。我们将其扩展到通用的大语言模型对齐，包括使用可验证奖励的强化学习（RLVR），其中对齐反馈仅以标量奖励的形式给出。我们引入了 f-组相对策略优化（f-GRPO）——一类在策略的强化学习目标，以及 f-混合对齐损失——它将在策略奖励优化与离策略偏好监督相结合。我们证明这些目标估计的是由高于和低于平均奖励的响应所诱导的奖励对齐分布与奖励未对齐分布之间的 f-散度，并证明了对齐后的期望奖励提升。实验表明，f-GRPO 提升了……（摘要此处被截断）

    arXiv:2602.05946v4 Announce Type: replace  Abstract: Recent work shows that preference alignment objectives can be interpreted as divergence estimators between aligned (preferred) & unaligned (less-preferred) distributions, yielding a principled recipe for designing alignment losses. However, this view has so far been limited to preference-based supervision. We extend it to general LLM alignment, including reinforcement learning with verifiable rewards (RLVR), where alignment feedback is given only as scalar rewards. We introduce $f$-Group Relative Policy Optimization ($f$-GRPO), a class of on-policy RL objectives, and $f$-Hybrid Alignment Loss ($f$-HAL), which combines on-policy reward optimization with off-policy preference supervision. We show that these objectives estimate $f$-divergences between reward-aligned & reward-unaligned distributions induced by above- & below-average reward responses, and prove expected reward improvement after alignment. Empirically, $f$-GRPO improves ov
    
[^417]: 语义感知的生成式潜空间数据增强用于零样本语音情感识别

    Semantics-Aware Generative Latent Data Augmentation for Zero-shot Speech Emotion Recognition

    [https://arxiv.org/abs/2602.02841](https://arxiv.org/abs/2602.02841)

    提出了一种语义感知的生成式潜空间数据增强框架GeLDA，利用条件扩散模型在语音基础模型的低维潜空间中合成高质量样本，并借助捕捉情感类别与语言间语义关系的特征向量，解决低资源语言下的数据稀缺问题，实现零样本语音情感识别。

    

    尽管语音基础模型最近取得了进展，但语音情感识别在标注情感语音稀缺的低资源语言中仍然面临困难。语音基础模型提供了强大的通用表示能力，但下游微调仍然容易受到数据稀缺的影响。为了解决这一问题，我们提出了一种语义感知的生成式潜空间数据增强框架，利用条件扩散模型在语音基础模型诱导的潜空间中合成样本。由于该潜空间与输入空间相比是低维的且集中了与任务相关的信息，GeLDA能够实现高效、高质量的数据生成。GeLDA以捕捉情感类别和语言之间语义关系的辅助特征向量为条件进行生成，从而促进了低资源语言的数据增强。我们进一步引入了一个具有挑战性且实用的零样本语音情感识别设置，其中仅有中性情感...

    arXiv:2602.02841v3 Announce Type: replace-cross  Abstract: Despite recent advances in speech foundation models (SFMs), speech emotion recognition (SER) still struggles in low-resource languages where labeled emotional speech is scarce. SFMs provide strong general-purpose representations, but downstream fine-tuning remains vulnerable to data scarcity. To address this, we propose a semantics-aware generative latent data augmentation (GeLDA) framework that leverages conditional diffusion models to synthesize samples in an SFM-induced latent space. Because this space is low-dimensional and concentrates task-relevant information compared to the input space, GeLDA enables efficient, high-quality data generation. GeLDA conditions generation on auxiliary feature vectors that capture semantic relationships among emotion classes and languages, facilitating data augmentation in low-resource languages. We further introduce a challenging and practical zero-shot SER setting in which only neutral-emo
    
[^418]: SSNAPS：基于扩散逆采样的语音与背景噪声视听分离

    SSNAPS: Audio-Visual Separation of Speech and Background Noise with Diffusion Inverse Sampling

    [https://arxiv.org/abs/2602.01394](https://arxiv.org/abs/2602.01394)

    该论文提出SSNAPS方法，通过对干净语音和环境噪声分别建模扩散先验并进行生成式逆采样，实现了完全无监督的视听单麦克风语音分离与增强，在多数条件下词错误率超越有监督基线，并可扩展至画面外说话人分离和声学场景检测。

    

    本文解决了在真实世界环境噪声存在的情况下，视听单麦克风语音分离与增强的挑战。我们的方法基于生成式逆采样，使用专门的扩散先验分别对干净语音和环境噪声进行建模，并联合利用它们来恢复所有底层声源。为实现这一目标，我们重新构建了一种近期的逆采样器以适应我们的设定。我们在包含噪声的1、2和3个说话人的混合场景下进行评估。实验表明，尽管我们的方法完全是无监督的，但在大多数条件下（尤其是所有多说话人场景中），它在词错误率（WER）方面持续优于领先的监督基线方法。我们进一步将框架扩展至画面外说话人分离。此外，分离出的噪声成分具有高保真度，使其适用于声学场景的下游检测任务。演示页面：https://ssnaps2026.github.io/ssnaps2026/

    arXiv:2602.01394v3 Announce Type: replace-cross  Abstract: This paper addresses the challenge of audio-visual single-microphone speech separation and enhancement in the presence of real-world environmental noise. Our approach is based on generative inverse sampling, where we model clean speech and ambient noise with dedicated diffusion priors and jointly leverage them to recover all underlying sources. To achieve this, reformulate a recent inverse sampler to match our setting. We evaluate on mixtures of 1, 2, and 3 speakers with noise. Our experiments show that despite being entirely unsupervised, our method consistently outperforms leading supervised baselines in word error rate (WER) in most conditions, and in all multi-speaker ones. We further extend our framework to handle off-screen speaker separation. Moreover, the high fidelity of the separated noise component makes it suitable for downstream detection of the acoustic scene. Demo page: https://ssnaps2026.github.io/ssnaps2026/
    
[^419]: 修订NIST针对提示注入与越狱攻击防御的分类法：一项系统性综述

    Revising the NIST Taxonomy of Defenses Against Prompt Injection and Jailbreaking: A Systematic Review

    [https://arxiv.org/abs/2601.22240](https://arxiv.org/abs/2601.22240)

    该论文对86项提示注入缓解策略研究进行了系统性文献综述，并在NIST对抗性机器学习报告的分类法基础上进行扩展与修订，纳入了此前未被记录的防御研究。

    

    虽然生成式人工智能和大语言模型（LLM）正在快速发展，但其广泛应用引发了越狱攻击和提示注入攻击等重大安全风险。此类威胁依赖恶意构造的输入来利用大语言模型，可能导致数据泄露、未经授权的操作、不当输出及其他不良后果。随着提示注入攻击及其防御对策不断演变，对现有防御措施的系统性理解变得日益重要。为此，本工作对86项关于提示注入缓解策略的研究进行了系统性文献综述。基于NIST关于对抗性机器学习的报告，本工作从多个方面为该领域做出贡献：首先，我们识别出了NIST报告以及先前学术综述和调查中未收录的研究；其次，我们通过添加和重新组织类别来扩展和修订NIST分类法……

    arXiv:2601.22240v2 Announce Type: replace-cross  Abstract: While generative artificial intelligence and large language models (LLMs) are advancing rapidly, their widespread adoption raises significant security risks like jailbreaking and prompt injection attacks. By relying on maliciously crafted inputs, such threats can exploit LLMs, leading to data leaks, unauthorized actions, inappropriate outputs, and other undesired effects. As prompt injection attacks and their countermeasures continuously evolve, a structured understanding of existing defenses becomes increasingly important. To address that, this work presents a systematic literature review of 86 studies on prompt injection mitigation strategies. Building upon NIST's report on adversarial machine learning, this work contributes to the field in several ways. First, we identify studies beyond those documented in NIST's report and prior academic reviews and surveys. Second, we extend and revise the NIST taxonomy by adding and reorg
    
[^420]: 并非所有代码都生而平等：关于代码复杂度与大语言模型推理能力的以数据为中心的研究

    Not All Code Is Equal: A Data-Centric Study of Code Complexity and LLM Reasoning

    [https://arxiv.org/abs/2601.21894](https://arxiv.org/abs/2601.21894)

    该论文提出并非所有代码对大语言模型推理能力的提升效果相同，并通过对代码结构复杂度（如圈复杂度）进行数据中心的受控研究，揭示了代码的控制流与组合结构等复杂度特性才是提升模型多步推理能力的关键因素。

    

    大语言模型（LLM）日益展现出强大的推理能力，这通常被归因于其生成思维链式中间推理的能力。近期研究表明，接触代码可以进一步增强这些技能，但现有研究大多将代码视为一种通用的训练信号，从而留下一个悬而未决的问题：代码的哪些特性真正有助于提升推理能力。为填补这一空白，我们研究了代码的结构复杂度，它捕捉了控制流和组合结构，这些结构可能塑造模型在微调过程中内化多步推理的方式。我们考察了两种互补的设置：解法驱动的复杂度，即复杂度在同一个问题的多个不同解法之间变化；以及问题驱动的复杂度，即复杂度反映底层任务之间的差异。我们使用圈复杂度和逻辑代码行数来构建受控的微调数据集……

    arXiv:2601.21894v2 Announce Type: replace  Abstract: Large Language Models (LLMs) increasingly exhibit strong reasoning abilities, often attributed to their capacity to generate chain-of-thought-style intermediate reasoning. Recent work suggests that exposure to code can further enhance these skills, but existing studies largely treat code as a generic training signal, leaving open the question of which properties of code actually contribute to improved reasoning. To address this gap, we study the structural complexity of code, which captures control flow and compositional structure that may shape how models internalise multi-step reasoning during fine-tuning. We examine two complementary settings: solution-driven complexity, where complexity varies across multiple solutions to the same problem, and problem-driven complexity, where complexity reflects variation in the underlying tasks. Using cyclomatic complexity and logical lines of code to construct controlled fine-tuning datasets, w
    
[^421]: 监督学习中无需模型地有效预测未来保险赔付的新策略

    A new strategy for model-free valid prediction of future insurance claims in supervised learning

    [https://arxiv.org/abs/2601.21153](https://arxiv.org/abs/2601.21153)

    本文提出一种无需模型的新策略，通过分离响应变量的随机性并对随机误差应用无监督预测方法，将无监督学习中的预测方法转换为监督学习方法，从而构建有限样本有效的未来保险赔付预测区间。

    

    本文提出了一种新的策略，用于在监督学习中构建无需模型且有限样本有效的未来保险赔付金额预测区间。该策略首先将响应变量的随机性与预测变量分离，然后对随机误差应用无监督预测方法，最后重新引入预测变量。所提出的策略能够将无监督学习中的预测方法转换为监督学习中的预测方法。特别地，它使精算师能够在监督学习中创建无限多个无需模型且有限样本有效的预测区间。该策略具有以下优势：(i) 无需模型，不需要拟合任何统计模型；(ii) 易于理解且实现简单；(iii) 其适用范围比几乎所有现有方法（包括分割共形预测）更为广泛。

    arXiv:2601.21153v2 Announce Type: replace-cross  Abstract: This article proposes a new strategy for constructing model-free and finite-sample valid prediction intervals of future insurance claim amounts in supervised learning. It first separates the response-variable randomness from the predictors, then applies an unsupervised predictive method to the random errors, and finally reintroduces the predictors. The proposed strategy converts a predictive method in unsupervised learning to a predictive method in supervised learning. In particular, it enables an actuary to create infinitely many model-free finite-sample valid prediction intervals in supervised learning. The proposed strategy has several strengths: (i) it is model-free and requires no fitting of any statistical model; (ii) it is easy to understand and simple to implement; (iii) its applicability is broader than that of nearly all existing methods, including split conformal prediction.
    
[^422]: 多指标模型中多轮随机梯度下降的高维学习动力学

    High-dimensional learning dynamics of multi-pass Stochastic Gradient Descent in multi-index models

    [https://arxiv.org/abs/2601.21093](https://arxiv.org/abs/2601.21093)

    本文在样本量与维度成比例的高维区间内，首次对非凸多指标模型上的多遍随机梯度下降动力学建立了渐近精确的刻画，证明其收敛于一种新颖的动力学平均场连续时间极限，且适用于任意次线性批量大小及相应的临界学习率缩放。

    

    随机梯度下降（SGD）的学习动力学被认为对训练模型的泛化性能有着重要影响。尽管在线（单遍）SGD如何精确优化总体风险的动力学已在广泛的高维问题中得到理解，但对于用于经验风险最小化的多遍SGD，类似的理解在很大程度上仍然缺失。在这项工作中，我们在样本量n与数据维度d成比例增长的高维区间内，为非凸多指标模型的多遍SGD动力学建立了渐近精确的刻画。我们考虑任意次线性批量大小κ ≍ n^α（其中α ∈ [0,1)）以及相应的“临界”学习率缩放，并证明SGD的逐坐标动力学具有一种新颖的连续时间缩放极限，该极限由一组动力学平均场（方程给出）……

    arXiv:2601.21093v3 Announce Type: replace-cross  Abstract: The learning dynamics of Stochastic Gradient Descent (SGD) are believed to play an important role in influencing the generalization properties of trained models. While the precise dynamics of how online (one-pass) SGD optimizes the population risk are now understood in a broad range of high-dimensional problems, a comparable understanding of multi-pass SGD for empirical risk minimization is still largely lacking.   In this work, we develop an asymptotically exact characterization of the dynamics of multi-pass SGD for a non-convex multi-index model, in the high-dimensional regime where sample size $n$ and data dimension $d$ increase proportionally. We consider any sub-linear batch size $\kappa \asymp n^\alpha$ with $\alpha \in [0,1)$ and a commensurate ``critical'' scaling of the learning rate, and show that the coordinate-wise dynamics of SGD admit a novel continuous-time scaling limit, given by a system of dynamical mean-field
    
[^423]: 面向随机环境的分布式价值梯度

    Distributional value gradients for stochastic environments

    [https://arxiv.org/abs/2601.20071](https://arxiv.org/abs/2601.20071)

    本文提出“分布式Sobolev训练”方法，将分布式强化学习扩展至同时建模价值函数及其梯度的分布，并结合基于cVAE的单步世界模型与MSMMD度量，使价值梯度学习能够有效应对随机和噪声环境。

    

    梯度正则化的价值学习方法通过利用学习到的转移动态与奖励模型来估计回报梯度，从而提升样本效率。然而，现有方法（如MAGE）在随机或有噪声的环境中表现不佳，限制了其适用范围。在本工作中，我们通过将连续状态-动作空间上的分布式强化学习加以扩展，不仅对标量状态-动作价值函数的分布进行建模，还对其梯度的分布进行建模，从而克服了上述局限。我们将该方法称为分布式Sobolev训练。受随机价值梯度的启发，我们的方法利用一个通过条件变分自编码器（cVAE）实现的、针对奖励和转移分布的单步世界模型。所提出的框架基于样本，并采用最大切片最大均值差异（MSMMD）来实例化分布式贝尔曼算子。我们证明了Sobolev增强的算法……

    arXiv:2601.20071v4 Announce Type: replace  Abstract: Gradient-regularized value learning methods improve sample efficiency by leveraging learned models of transition dynamics and rewards to estimate return gradients. However, existing approaches, such as MAGE, struggle in stochastic or noisy environments, limiting their applicability. In this work, we address these limitations by extending distributional reinforcement learning on continuous state-action spaces to model not only the distribution over scalar state-action value functions but also over their gradients. We refer to this approach as Distributional Sobolev Training. Inspired by Stochastic Value Gradients (SVG), our method utilizes a one-step world model of reward and transition distributions implemented via a conditional Variational Autoencoder (cVAE). The proposed framework is sample-based and employs Max-sliced Maximum Mean Discrepancy (MSMMD) to instantiate the distributional Bellman operator. We prove that the Sobolev-aug
    
[^424]: 大尺度流动控制中强化学习算法的即插即用基准测试

    Plug-and-Play Benchmarking of Reinforcement Learning Algorithms for Large-Scale Flow Control

    [https://arxiv.org/abs/2601.15015](https://arxiv.org/abs/2601.15015)

    FluidGym是首个独立、完全可微、无需外部CFD求解器的大尺度主动流动控制强化学习基准测试套件，基于GPU加速的PyTorch构建，并提供标准化评估协议。

    

    强化学习（RL）在主动流动控制（AFC）中已展现出令人鼓舞的成果，但由于现有研究依赖于异构的观测与执行方案、数值设置和评估协议，该领域的进展仍难以评估。当前的AFC基准测试试图解决这些问题，但其严重依赖外部计算流体动力学（CFD）求解器、不完全可微，且对3D和多智能体的支持有限。为克服这些局限，我们提出了FluidGym——首个用于AFC强化学习的独立、完全可微的基准测试套件。FluidGym完全基于PyTorch构建于GPU加速的PICT求解器之上，可在单一Python技术栈中运行，无需外部CFD软件，并提供标准化的评估协议。我们给出了PPO、SAC、DPC和TD-MPC的基线结果，并将所有环境、数据集和训练好的模型作为公共资源发布。

    arXiv:2601.15015v3 Announce Type: replace  Abstract: Reinforcement learning (RL) has shown promising results in active flow control (AFC), yet progress in the field remains difficult to assess as existing studies rely on heterogeneous observation and actuation schemes, numerical setups, and evaluation protocols. Current AFC benchmarks attempt to address these issues but heavily rely on external computational fluid dynamics (CFD) solvers, are not fully differentiable, and provide limited 3D and multi-agent support. To overcome these limitations, we introduce FluidGym, the first standalone, fully differentiable benchmark suite for RL in AFC. Built entirely in PyTorch on top of the GPU-accelerated PICT solver, FluidGym runs in a single Python stack, requires no external CFD software, and provides standardized evaluation protocols. We present baseline results with PPO, SAC, DPC, and TD-MPC, and release all environments, datasets, and trained models as public resources. FluidGym enables sys
    
[^425]: 去中心化自回归生成

    Decentralized Autoregressive Generation

    [https://arxiv.org/abs/2601.03184](https://arxiv.org/abs/2601.03184)

    本文首次建立了去中心化与中心化自回归生成训练目标的理论等价性，通过将离散流匹配扩展到离散时间并证明全局速度可分解为独立专家速度，同时实验验证了去中心化训练在多模态任务中可与中心化架构性能相当。

    

    近年来，自回归生成的去中心化作为解决扩展瓶颈的一种方案受到了广泛关注。然而，尽管已有令人鼓舞的实证结果，这一范式目前仍缺乏严格的理论支撑。在本工作中，我们正式建立了去中心化与中心化训练目标之间的理论等价性。我们在理想化概率生成速度的层面上证明了这一点，将离散流匹配扩展到离散时间，其中全局速度可分解为独立的专家速度，而自回归生成作为一个特例随之得出。最后，我们在多样化的多模态基准上进行了大量实验，实证发现在 K=2 的视觉语言模型（VLM）设置下，去中心化训练与标准中心化架构保持了相当的竞争力。

    arXiv:2601.03184v4 Announce Type: replace-cross  Abstract: The decentralization of autoregressive generation has attracted considerable attention in recent years as a solution to scaling bottlenecks. However, despite promising empirical results, this paradigm currently lacks rigorous theoretical justification. In this work, we formally establish the theoretical equivalence between decentralized and centralized training objectives. We prove this at the level of the idealized probability generating velocity, extending Discrete Flow Matching to discrete time, where global velocities decompose into independent expert velocities and autoregressive generation follows as an instance. Finally, we conduct extensive experiments across diverse multimodal benchmarks, empirically finding that decentralized training maintains competitive parity with standard centralized architectures in the VLM setting for $K=2$.
    
[^426]: ML Compass：在AI模型部署中权衡能力、成本与合规性的导航罗盘

    ML Compass: Navigating Capability, Cost, and Compliance Trade-offs in AI Model Deployment

    [https://arxiv.org/abs/2512.23487](https://arxiv.org/abs/2512.23487)

    提出ML Compass约束优化框架，量化了基准能力排名与实际部署价值之间的“能力-部署鸿沟”（医疗场景中基准最优模型每万次查询少产生1,459条符合医生评估标准的回复），并在成本、预算与合规约束下将模型能力映射到特定情境的部署价值。

    

    公开基准测试按照模型在标准化任务上的能力对AI模型进行排名。而组织需要在自己的成本和合规要求下，选择能为其自身任务创造最大价值的模型。我们证明这两者可能存在显著差异，形成我们所谓的“能力-部署鸿沟”。在一个使用大语言模型的医疗健康应用中，我们将排名最高的基准模型与事后来看在每个情境中满足医生撰写评估标准成功率最高的模型进行比较。基准测试所选择的模型在每10,000次查询中，满足这些标准的回复减少了1,459条。当考虑成本因素时，这一鸿沟会进一步扩大。为了研究能力-部署鸿沟，我们开发了ML Compass，这是一个约束优化框架，将测量的模型能力与运营成本、预算和合规要求下的特定情境部署价值联系起来。该框架结合了理论与……

    arXiv:2512.23487v2 Announce Type: replace-cross  Abstract: Public benchmarks rank AI models by capability on standardized tasks. Organizations need to choose the model that creates the most value for their own tasks, under their own cost and compliance requirements. We show that the two can diverge substantially, creating what we call the "capability-deployment gap." In a healthcare application with large language models, we compare the top-ranked benchmark model with the model that, in hindsight, has the highest success rate in meeting physician-written evaluation criteria in each context. The benchmark choice yields 1,459 fewer responses meeting these criteria per 10,000 queries. The gap widens when cost is accounted for. To study the capability-deployment gap, we develop ML Compass, a constrained optimization framework linking measured capabilities to context-specific deployment value under operating costs, budgets, and compliance requirements. The framework combines theoretical and
    
[^427]: 勒让德动力学的辛表示

    Symplectic Representation of Legendre Dynamics

    [https://arxiv.org/abs/2512.19409](https://arxiv.org/abs/2512.19409)

    本文提出“勒让德动力学”新框架，首次通过勒让德对偶将辛守恒律施加于学习系统的内部表示本身（而非仅施加于动力学或训练损失），并将其形式化为轨迹始终保持在勒让德图上的随机过程。

    

    现代学习系统作用于数据的内部表示，然而这些表示如何编码潜在的物理或统计结构往往是被隐式处理的。在物理学中，辛性使哈密顿系统忠实于其相空间几何。近期的学习方法要么在动力学中、要么通过训练损失来施加这种几何结构。在此我们提出一个不同的问题：如果表示本身服从辛守恒定律，这将意味着什么？我们通过勒让德对偶性提出这种表示层面的约束：即原始坐标与对偶坐标之间的关系 p = dψ(q)，在指数族模型中，这对应于自然参数与期望参数的信息几何配对。我们将勒让德动力学形式化为其轨迹保持在勒让德图上的随机过程，其中演化的原始-对偶参数始终保持勒让德对偶关系。我们证明该类过程包含线性时……（原文摘要在此处截断）

    arXiv:2512.19409v3 Announce Type: replace  Abstract: Modern learning systems act on internal representations of data, yet how these representations encode underlying physical or statistical structure is often left implicit. In physics, symplecticity keeps Hamiltonian systems faithful to their phase-space geometry. Recent learning methods impose such geometric structure either in the dynamics or through training losses. Here we ask a different question: what would it mean for the representation itself to obey a symplectic conservation law?   We pose this representation-level constraint through Legendre duality: the relation $p = d\psi(q)$ between primal and dual coordinates, which in exponential family models is the information-geometric pairing of natural and expectation parameters. We formalize Legendre dynamics as stochastic processes whose trajectories remain on Legendre graphs, where the evolving primal-dual parameters stay Legendre dual. We show that this class includes linear tim
    
[^428]: DT-PBO：一种用于偏好贝叶斯优化的可解释树模型代理模型

    DT-PBO: an Interpretable Tree-based Surrogate Model for Preferential Bayesian Optimization

    [https://arxiv.org/abs/2512.14263](https://arxiv.org/abs/2512.14263)

    本文提出DT-PBO，一种通过新颖分裂启发式方法从成对比较数据构建可解释浅层决策树并利用拉普拉斯近似估计偏好不确定性的代理模型，在保持可解释性的同时实现了与高斯过程方法相当的收敛性能。

    

    偏好贝叶斯优化旨在通过尽可能少的成对比较找到决策者最偏好的解决方案。现有方法依赖于高斯过程代理模型，虽然性能强劲，但可解释性有限。这限制了其在高风险领域（如医疗保健）中的实际应用，因为在这些领域中，可解释性和信任至关重要。我们提出了DT-PBO，这是一种新颖的基于树的PBO代理模型，具有内在的可解释性，同时能够捕捉偏好不确定性。具体而言，我们引入了一种新颖的分裂启发式方法，可直接从成对比较数据构建可解释的浅层决策树，并使用拉普拉斯近似为每个叶节点获得概率估计。这使得偏好建模高效进行，同时不牺牲可解释性。在八个基准测试函数上，我们的方法实现了与基于GP的PBO相当的收敛性能，特别是在……

    arXiv:2512.14263v3 Announce Type: replace-cross  Abstract: Preferential Bayesian Optimization (PBO) aims to find a decision-maker's most preferred solution in as few pairwise comparisons as possible. Existing approaches rely on Gaussian Process (GP) surrogates, which provide strong performance but limited interpretability. This limits real-world usability in high-stakes domains, such as healthcare, where interpretability and trust are essential. We propose DT-PBO, a novel tree-based surrogate model for PBO that is inherently interpretable while capturing preference uncertainty. Specifically, we introduce a novel splitting heuristic that constructs interpretable shallow decision trees directly from pairwise comparison data, and use Laplace approximation to obtain probabilistic estimates for each leaf. This enables efficient preference modeling without sacrificing interpretability. Across eight benchmark functions, our method achieves competitive convergence to GP-based PBO, particularly
    
[^429]: 具有理论保证的深度神经网络特征选择的非参数统计方法

    A Nonparametric Statistics Approach to Feature Selection in Deep Neural Networks with Theoretical Guarantees

    [https://arxiv.org/abs/2512.13565](https://arxiv.org/abs/2512.13565)

    本文提出一种基于非参数统计的特征选择方法，将深度神经网络重构为多指标模型并通过二阶Stein公式进行一步谱分解，从而在理论保证下实现特征选择一致性，并将神经网络所需的样本复杂度降至对数级别。

    

    本文研究了一般非参数设定下的特征选择问题：$\mathbb{E}(y|\boldsymbol{x}) = G(\boldsymbol{x}_{\mathcal{S}_0})$，其中 $\mathcal{S}_0$ 是活跃特征集合，$G$ 是满足温和条件的未知非线性函数。利用深度神经网络的万能逼近能力，我们首先解决了深度前馈网络中的特征选择问题，随后将理论保证扩展到一般的 Hölder 光滑函数。不同于通过非凸的基于梯度的优化来训练网络，我们将网络重新表述为多指标模型，并通过基于二阶 Stein 公式的一步谱分解来恢复 $\mathcal{S}_0$。当 $n = \Omega(p^{3/2})$ 时，该估计量对神经网络和 Hölder 光滑函数均实现了选择一致性，并且通过迭代筛选方法，将神经网络所需的样本量降低至 $n = \tilde{\Omega}(\log p)$。

    arXiv:2512.13565v2 Announce Type: replace-cross  Abstract: This paper studies feature selection in a general nonparametric setting: $\mathbb{E}(y|\boldsymbol{x}) = G(\boldsymbol{x}_{\mathcal{S}_0})$, where $\mathcal{S}_0$ is the active feature set and $G$ is an unknown nonlinear function satisfying mild conditions. Leveraging the universal approximation capability of deep neural networks, we first address feature selection in deep feed-forward networks and then extend the guarantees to general H\"older-smooth functions. Rather than training networks via nonconvex gradient-based optimization, we reformulate them as multi-index models and recover $\mathcal{S}_0$ through a one-step spectral decomposition via the second-order Stein's formula. This estimator achieves selection consistency for both neural networks and H\"older-smooth functions when $n = \Omega(p^{3/2})$, and reduces the sample size requirement for neural networks to $n = \tilde{\Omega}(\log p)$ via an iterative screening-and
    
[^430]: WebOperator：面向Web环境自主智能体的动作感知树搜索

    WebOperator: Action-Aware Tree Search for Autonomous Agents in Web Environment

    [https://arxiv.org/abs/2512.12692](https://arxiv.org/abs/2512.12692)

    该论文提出WebOperator，一个面向Web环境的动作感知树搜索框架，通过经验证的回溯与策略性探索机制，解决了网页部分可观察性和动作不可逆性这两大挑战，使基于LLM的智能体能够系统性地纠正错误并探索替代路径。

    

    基于大语言模型（LLM）的智能体通常以贪婪的、逐步的方式运行，仅根据当前观察选择动作，而不考虑长期后果或替代路径。这种缺乏前瞻性的问题在Web环境中尤为突出，因为Web环境只能部分观察——仅限于浏览器可见的内容（如DOM和UI元素）——在这种情况下，一次错误的操作往往需要复杂且脆弱的导航才能撤销。在没有明确回溯机制的情况下，智能体难以纠正错误或系统地探索替代路径。树搜索方法为这种结构化探索提供了一个有原则的框架，但将其应用于Web环境会带来两个挑战：重放动作序列可能无法重建相同的页面，且某些动作可能会不可逆地改变网站。为了解决这些挑战，我们提出了WebOperator，一个支持经验证的回溯和策略性探索的树搜索框架。

    arXiv:2512.12692v2 Announce Type: replace  Abstract: LLM-based agents often operate in a greedy, step-by-step manner, selecting actions solely based on the current observation without considering long-term consequences or alternative paths. This lack of foresight is particularly problematic in web environments, which are only partially observable-limited to browser-visible content (e.g., DOM and UI elements)-where a single misstep often requires complex and brittle navigation to undo. Without an explicit backtracking mechanism, agents struggle to correct errors or systematically explore alternative paths. Tree-search methods provide a principled framework for such structured exploration, but applying them to the web introduces two challenges: replaying an action sequence may not reconstruct the same page, and some actions may irreversibly change the website. To address these challenges, we introduce WebOperator, a tree-search framework that enables validated backtracking and strategic 
    
[^431]: 基于高斯过程的多物种粒子系统相互作用规律的数据驱动学习：收敛理论与应用

    Data-driven Learning of Interaction Laws in Multispecies Particle Systems with Gaussian Processes: Convergence Theory and Applications

    [https://arxiv.org/abs/2511.02053](https://arxiv.org/abs/2511.02053)

    该论文提出了一个从轨迹数据中学习多物种相互作用粒子系统相互作用核的高斯过程非参数贝叶斯框架，并在算子理论框架下建立了可辨识性、定量的频率派误差界以及后验均值的收敛保证。

    

    我们开发了一个高斯过程框架，用于从轨迹数据中学习多物种相互作用粒子系统的相互作用核。这类系统为多尺度建模提供了一个典型的设定，其中简单的微观相互作用规则能够产生复杂的宏观行为。在多物种设定中，异质种群在物种内部和物种之间均存在相互作用，未知核的数量随之增加，并且必须能够容纳诸如捕食者-猎物动力学等非对称相互作用。我们在非参数贝叶斯框架下表述该学习问题，并运用算子理论框架将其分析为一个线性统计逆问题。我们的分析在强制性（coercivity）条件下建立了观测支撑集上的可辨识性，并在给定的源条件与采样假设下，为后验均值提供了定量的频率派误差界和收敛保证。数值实验在聚……

    arXiv:2511.02053v2 Announce Type: replace-cross  Abstract: We develop a Gaussian process framework for learning interaction kernels in multi-species interacting particle systems from trajectory data. Such systems provide a canonical setting for multiscale modeling, where simple microscopic interaction rules generate complex macroscopic behaviors. In the multi-species setting, heterogeneous populations interact both within and across species, the number of unknown kernels grows, and asymmetric interactions such as predator-prey dynamics must be accommodated. We formulate the learning problem in a nonparametric Bayesian setting and analyze it as a linear statistical inverse problem using an operator-theoretic framework. Our analysis establishes identifiability on the observed support under a coercivity condition and provides quantitative frequentist error bounds and convergence guarantees for the posterior mean under stated source and sampling assumptions. Numerical experiments in aggreg
    
[^432]: PORTool：面向多工具集成推理的基于奖励树的重要性感知策略优化

    PORTool: Importance-Aware Policy Optimization with Rewarded Tree for Multi-Tool-Integrated Reasoning

    [https://arxiv.org/abs/2510.26020](https://arxiv.org/abs/2510.26020)

    PORTool通过构建轨迹在分叉前共享前缀的带奖励采样树，并利用以正确性为主导的信号在步骤级别估计重要性，从而在结果级监督下解决信用分配模糊问题，强化大语言模型智能体的多工具集成推理能力。

    

    多工具集成推理使基于大语言模型（LLM）的工具使用智能体能够通过将自然语言推理与外部工具调用交织进行来解决复杂任务。然而，仅使用结果奖励来训练此类智能体存在信用分配模糊的问题，使得难以明确哪些中间步骤（或工具使用决策）导致了成功或失败。本文提出了PORTool，这是一种重要性感知的策略优化算法，它在结果级监督下强化智能体的工具使用能力，同时在步骤级别进行奖励分配。具体而言，PORTool生成一个带奖励的轨迹采样树（rollout tree），其中各条轨迹在分叉前共享前缀，从而能够在相同上下文中直接比较不同的工具使用决策。随后，该算法通过一个以正确性为主导的信号（即该步骤的后代轨迹最终能否产生正确的最终答案）加上一个辅助项来估计每个步骤的重要性……

    arXiv:2510.26020v3 Announce Type: replace-cross  Abstract: Multi-tool-integrated reasoning enables LLM-empowered tool-use agents to solve complex tasks by interleaving natural-language reasoning with calls to external tools. However, training such agents using outcome-only rewards suffers from credit-assignment ambiguity, obscuring which intermediate steps (or tool-use decisions) lead to success or failure. In this paper, we propose PORTool, an importance-aware policy-optimization algorithm that reinforces agents' tool-use competence from outcome-level supervision while assigning reward at the step level. Specifically, PORTool generates a rewarded rollout tree in which trajectories share prefixes before branching, enabling direct comparisons among alternative tool-use decisions within the same context. It then estimates each step's importance by a correctness-dominant signal, i.e., whether descendants of that step can ultimately produce a correct final answer, plus an auxiliary term in
    
[^433]: 面向通用环境中深度强化学习的任务无关智能体对抗策略学习

    Task-agnostic Agent Based Adversarial Policy Learning against Deep Reinforcement Learning in General Environments

    [https://arxiv.org/abs/2510.10937](https://arxiv.org/abs/2510.10937)

    该论文提出了一种部署级对抗交互框架，使任务无关的外部智能体无需加入受害者任务或访问其目标，仅通过环境耦合与协作式多智能体强化学习即可学习攻击策略以对抗深度强化学习系统。

    

    深度强化学习（DRL）日益被部署于具有重要影响的序贯决策系统中，然而现有的攻击方法通常需要直接操纵受害者的输入，或在受害者任务中占据预定义角色的对抗智能体。这些假设限制了攻击在攻击者只能控制与受害者共存于共享环境中的独立实体时的可行性。我们提出了一种部署级对抗交互框架，其中外部的任务无关智能体利用环境耦合来实施攻击，而无需加入受害者任务或访问受害者目标。该框架在部分可观测条件下从轨迹级失败结果中学习潜在的攻击导向交互效用，并通过协作式多智能体强化学习（MARL）优化来协调多个外部智能体。循环估计器是恢复这些效用的一种实现机制，而非本文的主要贡献。

    arXiv:2510.10937v2 Announce Type: replace  Abstract: Deep reinforcement learning (DRL) is increasingly deployed in consequential sequential decision-making systems, yet existing attacks commonly require either direct manipulation of victim inputs or an adversarial agent occupying a predefined role in the victim task. These assumptions restrict deployment when an attacker can control only independent entities that coexist with victims in a shared environment.   We introduce a deployment-level adversarial interaction framework in which external task-agnostic agents exploit environmental coupling without joining the victim task or accessing victim objectives. The framework learns latent attack-oriented interaction utilities from trajectory-level failure outcomes under partial observability and coordinates multiple external agents through cooperative MARL optimization. The recurrent estimator is an implementation mechanism for recovering these utilities rather than the primary contribution
    
[^434]: 可信逆合成：利用多样化的反应评分器集成消除幻觉

    Trustworthy Retrosynthesis: Eliminating Hallucinations with a Diverse Ensemble of Reaction Scorers

    [https://arxiv.org/abs/2510.10645](https://arxiv.org/abs/2510.10645)

    RetroTrim通过融合基于机器学习模型和化学数据库的多样化反应评分策略，成功过滤逆合成中的幻觉反应，是唯一能过滤幻觉的方法，同时产生最多数量的高质量合成路径。

    

    逆合成是受生成模型兴起而变革的领域之一，同时也是无意义或错误输出（幻觉）问题尤为隐蔽的领域之一：对合成方案的可靠评估非常耗时，且缺乏自动化方法。在本工作中，我们提出了RetroTrim，这是一个逆合成系统，能够在一组具有挑战性的类药靶标分子上成功避免无意义的合成方案。与该领域常见的基线方法相比，我们的系统不仅是唯一能够成功过滤掉幻觉反应的方法，而且总体上产生了最多数量的高质量合成路径。RetroTrim背后的关键洞察是将基于机器学习模型和现有化学数据库的多样化反应评分策略相结合。我们通过在一个带有标注的逆合成中间体数据集上对这些策略进行分析，证明了我们的评分方法能够捕捉不同类别的幻觉。

    arXiv:2510.10645v4 Announce Type: replace-cross  Abstract: Retrosynthesis is one of the domains transformed by the rise of generative models, and it is one where the problem of nonsensical or erroneous outputs (hallucinations) is particularly insidious: reliable assessment of synthetic plans is time-consuming, with automatic methods lacking. In this work, we present RetroTrim, a retrosynthesis system that successfully avoids nonsensical plans on a set of challenging drug-like targets. Compared to common baselines in the field, our system is not only the sole method that succeeds in filtering out hallucinated reactions, but it also results in the highest number of high-quality paths overall. The key insight behind RetroTrim is the combination of diverse reaction scoring strategies, based on machine learning models and existing chemical databases. We show that our scoring strategies capture different classes of hallucinations by analyzing them on a dataset of labeled retrosynthetic inter
    
[^435]: Reinforce-Ada：非线性强化学习目标下的自适应采样框架

    Reinforce-Ada: An Adaptive Sampling Framework under Non-linear RL Objectives

    [https://arxiv.org/abs/2510.04996](https://arxiv.org/abs/2510.04996)

    该论文发现大语言模型强化学习中的信号坍塌源于均匀采样不足的统计问题而非模型固有限制，并提出自适应采样框架Reinforce-Ada，基于一族非线性RL目标按提示通过率动态分配采样预算，从而恢复有效梯度信号并持续提升数学推理性能。

    

    针对大型语言模型推理的强化学习常常受到信号坍塌问题的困扰：在均匀的小组采样方式下，困难提示往往会产生无信息量的“全部失败”或“全部成功”组，导致有用的梯度消失。我们证明这种失败在很大程度上是采样不足造成的统计假象，而非模型本身的固有限制。这表明采样预算应当根据各提示的通过率在其间进行自适应分配。我们通过一族非线性强化学习目标将这一思想形式化，该族目标诱导出难度感知的加权机制，并将先前的对数目标分析作为特例加以涵盖。基于这一视角，我们提出了Reinforce-Ada，它包含一个基于估计的变体和一个无模型的顺序变体，能够自适应地分配采样轨迹以恢复有信息量的信号。在多个模型和数学推理基准上，Reinforce-Ada 相较于标准方法持续取得改进。

    arXiv:2510.04996v4 Announce Type: replace-cross  Abstract: Reinforcement learning for large language model reasoning often suffers from signal collapse: under uniform small-group sampling, difficult prompts frequently produce uninformative all-fail or all-success groups, causing useful gradients to disappear. We show that this failure is largely a statistical artifact of undersampling rather than an inherent limitation of the model. This suggests that sampling budget should be allocated adaptively across prompts according to their pass rates. We formalize this idea through a family of non-linear RL objectives, which induce difficulty-aware weighting and recover prior log-objective analyses as a special case. Based on this view, we propose Reinforce-Ada, with an estimation-based variant and a model-free sequential variant that adaptively allocate rollouts to recover informative signals. Across multiple models and math reasoning benchmarks, Reinforce-Ada consistently improves over standa
    
[^436]: 面向精细化城市交通建模的大都市规模路网数据集

    Metropolis-Scale Road Network Datasets for Fine-Grained Urban Traffic Modeling

    [https://arxiv.org/abs/2510.02278](https://arxiv.org/abs/2510.02278)

    本文发布了两个大城市的高精度路网数据集，规模高达10万条路段，包含真实道路连通性、5分钟分辨率的交通速度与流量时间序列以及丰富的静态道路属性，填补了大规模公开城市交通数据集的空白。

    

    交通动态建模是城市计算中的一项关键挑战，其应用涵盖从实时交通管理到基础设施规划等多个领域。然而，由于缺乏能够捕捉真实城市道路网络细微特性的大规模公开数据集，该领域的进展受到了根本性制约。现有的基准数据集通常存在规模小、依赖稀疏的高速公路交通传感器、缺少真实道路连通性信息以及缺乏道路属性信息等局限。为解决这一问题，我们引入了代表两个大城市精细化道路网络的数据集，这些数据集在规模（多达100,000条路段）、使用真实道路连通性、以5分钟分辨率提供交通速度和交通流量的时间序列测量、以及包含丰富的静态道路属性等方面具有独特性。这些数据集支持对时空交通模式的深入分析，并可……

    arXiv:2510.02278v3 Announce Type: replace  Abstract: Modeling traffic dynamics is a critical challenge for urban computing, with applications from real-time traffic management to infrastructure planning. However, progress in this area is fundamentally constrained by a lack of large-scale public datasets that capture the subtle properties of real city road networks. Existing benchmarks are often limited by their small scale, reliance on sparse highway traffic sensors, absence of true road connectivity information, and lack of information about road properties. To address this issue, we introduce datasets representing fine-grained road networks of two major cities, which are unique in their scale (up to 100,000 road segments), use of real road connectivity, presence of time series measurements for both traffic speed and traffic volume at a 5-minute resolution, and inclusion of rich static road attributes. These datasets enable in-depth analysis of spatiotemporal traffic patterns and can 
    
[^437]: BiFlowGNN：面向耗散流体动力学的摊销式逆向推理

    BiFlowGNN: Amortized Inverse Reasoning for Dissipative Fluid Dynamics

    [https://arxiv.org/abs/2509.22207](https://arxiv.org/abs/2509.22207)

    BiFlowGNN 提出了一种共享参数的双向图神经网络模拟器，通过摊销式逆向推理，为耗散流体动力学的目标状态高效生成物理上合理的前驱状态，从而避免了病态的时间反演与高成本的逐状态优化。

    

    耗散流体动力学本质上是不可逆的：在正向演化过程中，细尺度结构与动能会逐渐损失，这使得反向状态推断在根本上是一个病态问题。多个不同的过去状态可能演化出相似的未来构型，而长时程的逆向优化往往在数值上不稳定、计算代价高昂，且容易收敛到过度耗散或物理上不合理的解。在本工作中，我们提出了 BiFlowGNN，一个用于高效正向模拟与反向前驱状态推断的统一图神经网络模拟器。BiFlowGNN 并未将反向推断视为精确的物理时间反演，也没有为每个目标状态重新求解一个优化问题，而是通过一种新颖的共享参数双向图模拟器对逆向推理进行摊销，生成与所学正向动力学相一致的合理前驱状态。该模型采用分块对称……（摘要原文在此处截断）

    arXiv:2509.22207v2 Announce Type: replace-cross  Abstract: Dissipative fluid dynamics are intrinsically irreversible: fine-scale structures and kinetic energy are progressively lost during forward evolution, making backward state inference fundamentally ill-posed. Multiple distinct past states may evolve into similar future configurations, while long-horizon inverse optimization is often numerically unstable, computationally expensive, and prone to converging to overly dissipated or physically implausible solutions. In this work, we introduce BiFlowGNN, a unified graph-based simulator for efficient forward simulation and backward predecessor inference. Rather than treating backward inference as exact physical time reversal or solving a new optimization problem for each target state, BiFlowGNN amortizes inverse reasoning with a novel shared-parameter bidirectional graph simulator that produces plausible predecessors consistent with the learned forward dynamics. The model uses chunk-symm
    
[^438]: 以数据集为中心的视频理解综述：基准特性、架构演化与未来方向

    A Dataset-Centric Survey of Video Understanding: Benchmark Characteristics, Architectural Evolution, and Future Directions

    [https://arxiv.org/abs/2509.09151](https://arxiv.org/abs/2509.09151)

    该论文提出了一种以数据集为中心的视频理解综述视角，系统分析了基准数据集的结构特性（如运动复杂性、时间跨度、组合结构等）与学习需求、表征偏差及模型架构演化之间的关联。

    

    视频理解在过去二十年中得到了快速发展，伴随着日益多样化的基准数据集、学习范式的进步以及更强大模型架构的发展。现有综述通常按任务、基准数据集或架构体系来组织文献，虽然提供了方法的全面概述，但对于基准特性如何影响视频理解系统的演化这一问题见解有限。本综述提出了一个以数据集为中心的视角，系统地考察基准特性、学习需求、表征偏差与架构发展之间的关系。我们根据关键结构属性（包括运动复杂性、时间跨度、组合结构、关系交互和多模态丰富性）对代表性数据集进行组织，并分析这些属性如何与之相关联。

    arXiv:2509.09151v3 Announce Type: replace-cross  Abstract: Video understanding has evolved rapidly over the past two decades, accompanied by increasingly diverse benchmarks, advances in learning paradigms, and the development of more powerful model architectures. Existing surveys typically organize the literature by tasks, benchmark datasets, or architectural families, providing comprehensive overviews of methods but offering limited insight into how benchmark characteristics influence the evolution of video understanding systems. This survey presents a dataset-centric perspective that systematically examines the relationships between benchmark characteristics, learning requirements, representational biases, and architectural development. We organize representative datasets according to key structural properties, including motion complexity, temporal span, compositional structure, relational interactions, and multimodal richness, and analyze how these properties are associated with the
    
[^439]: 安全门控的仿真到现实：策略的部署前验证

    Safety-Gated Sim-to-Real: Pre-Deployment Verification of Policies

    [https://arxiv.org/abs/2507.06111](https://arxiv.org/abs/2507.06111)

    该论文提出了安全门控仿真到现实框架，通过校准的统计检验在仿真中检测并纠正策略的随机化范围错误，无需在硬件上执行策略即可验证其是否已准备好部署到真实机器人上。

    

    arXiv:2507.06111v2 公告类型：替换 摘要：将基于仿真训练的控制器部署到硬件上，取决于一个域随机化无法回答的问题：这个策略是否已经准备好在此机器人上运行？我们提出了安全门控仿真到现实，这是一个建立在域随机化之上的主动式部署前验证框架，无需在硬件上执行被评估的策略即可回答这一问题。SG-SR将一种排斥性训练目标相结合，该目标会放大评论家集成在策略尚未掌握的动力学上的分歧，并结合一个经过校准的统计检验，该检验在稀疏、次优、无奖励的目标数据（如慢速遥操作）上进行评估。由于所产生的方差是针对名义数据校准的，SG-SR能够在机器人上进行任何策略试运行之前，完全在仿真中检测并纠正错误设定的随机化范围。在Ant MuJoCo基准测试中，SG-SR在区分分布内与分布外动力学方面领先于保形检测器和四种不确定性感知方法。

    arXiv:2507.06111v2 Announce Type: replace  Abstract: Deploying a simulation-trained controller on hardware hinges on a question that Domain Randomization (DR) cannot answer: is this policy ready to run on this robot, right now? We introduce Safety-Gated Sim-to-Real (SG-SR), an active pre-deployment framework built on top of DR that answers this question without executing the policy under evaluation on hardware. SG-SR couples a repulsive training objective, which amplifies critic-ensemble disagreement on dynamics the policy has not mastered, with a calibrated statistical test evaluated on sparse, suboptimal, reward-free target data such as slow teleoperation. Because the resulting variance is calibrated against nominal data, SG-SR detects and corrects mis-specified randomization ranges entirely in simulation, before any policy rollout on the robot. On the Ant MuJoCo benchmarks, SG-SR separates in- from out-of-distribution dynamics ahead of a conformal detector and four uncertainty-aware
    
[^440]: 投影压缩：用于高效Transformer压缩的可训练投影方法

    Projected Compression: Trainable Projection for Efficient Transformer Compression

    [https://arxiv.org/abs/2506.22255](https://arxiv.org/abs/2506.22255)

    提出了一种名为投影压缩（PC）的模型压缩技术，它将压缩权重参数化为冻结预训练权重矩阵的可训练投影加上可训练直接项，在保持相同可达压缩权重空间的同时诱导出更优的优化几何结构，从而在不同模型规模和压缩比下均超越了现有基线方法。

    

    尽管近期的大型语言模型取得了令人瞩目的性能，但其计算成本仍然过于高昂。此外，正如缩放定律所暗示的，模型规模预计将持续增长，这进一步激发了人们对有效压缩技术的兴趣。在这项工作中，我们提出了投影压缩，这是一种通过利用投影模块来缩减模型权重的模型压缩技术。PC将每个压缩后的权重参数化为冻结的基础权重矩阵的可训练投影，再加上一个可训练的直接项。这种参数化在恢复过程中保留了对完整预训练权重的访问，同时最终产生一个普通的更小的稠密模型。我们证明了PC与直接恢复方法保持相同的可达压缩权重空间，但会诱导出一种不同的、依赖于预训练权重的优化几何结构。在不同模型规模和压缩比上的实验表明，PC优于基线方法。

    arXiv:2506.22255v2 Announce Type: replace-cross  Abstract: While recent large language models achieve impressive performance, their computational cost remains prohibitive. Moreover, model sizes are expected to continue growing, as suggested by scaling laws, further motivating interest in effective compression techniques. In this work, we introduce Projected Compression (PC), a model compression technique that reduces model weights by utilizing projection modules. PC parameterizes each compressed weight as a trainable projection of the frozen base weight matrix plus a trainable direct term. This parameterization preserves access to the full pretrained weights during recovery while ultimately producing an ordinary smaller dense model. We show that PC retains the same reachable compressed weight space as direct recovery but induces a different, pretrained-weight-dependent optimization geometry. Experiments across model sizes and compression ratios show that PC improves over baselines prim
    
[^441]: 你的批大小是问题所在吗？重新审视语言建模中的Adam-SGD差距

    Is your batch size the problem? Revisiting the Adam-SGD gap in language modeling

    [https://arxiv.org/abs/2506.12543](https://arxiv.org/abs/2506.12543)

    该研究通过训练1000多个Transformer语言模型发现，Adam与SGD的性能差距主要取决于批大小——在小批大小下精心调优的SGD能大幅缩小与Adam的差距，且带动量的SignSGD随批大小变化的行为与Adam相似。

    

    在基于Transformer的语言模型上，Adam通常被观察到显著优于随机梯度下降（SGD），这一现象多年来一直困扰着优化领域的研究人员，并已有多种解释被提出。在这项工作中，我们通过训练超过1000个Transformer语言模型，并研究批大小、训练预算、模型规模、动量和梯度裁剪如何影响优化器的排名表现，重新审视了这一“优化器差距”。研究得出的图景并非单一的Adam-SGD分离：在固定的token预算下，使用常见的批大小取值时，SGD与Adam相比效率较低；然而，减小批大小对Adam的性能仅产生轻微影响，而经过良好调优的SGD在这一 regime 下迅速赶上来，大幅缩小了差距。有趣的是，带动量的SignSGD随着批大小的变化表现出与Adam相似的行为。我们重新审视了针对优化器差距的现有解释，包括重尾（注：摘要原文在此处被截断）

    arXiv:2506.12543v2 Announce Type: replace  Abstract: Adam is often observed to significantly outperform Stochastic Gradient Descent~(SGD) on Transformer-based language models, a phenomenon that has puzzled optimization researchers for years and for which several explanations have been proposed. In this work, we revisit this ``optimizer gap'' by training over 1000 Transformer language models and studying how batch size, training budget, model scale, momentum, and gradient clipping affect rankings. The resulting picture is not a monolithic Adam-SGD separation: at a fixed token budget, SGD is inefficient compared to Adam when common batch size values are used; however, while Adam's performance is only marginally affected when reducing the batch size, well-tuned SGD quickly catches up in this regime, drastically shrinking the gap. Interestingly, SignSGD with momentum behaves similarly to Adam as the batch size varies. We revisit existing explanations for the optimizer gap, including heavy-
    
[^442]: 用于校准不确定性的表示方法

    Representations for Calibrating Uncertainty

    [https://arxiv.org/abs/2502.20167](https://arxiv.org/abs/2502.20167)

    该论文证明SDM不确定性估计器的良好校准特性可扩展至循环架构的稠密型和混合专家Transformer语言模型以及对比训练的嵌入模型，从而为这些模型的部署、监控和审计提供鲁棒且可解释的不确定性估计。

    

    我们提供证据表明，相似性-距离-幅度（SDM）估计器的校准行为可以扩展到具有循环架构（即多次循环通过网络内层）的稠密型和混合专家型Transformer语言模型。SDM估计器通过建模特征表示空间的几何结构，在高概率区域提供鲁棒的、类别条件和预测条件下的预测不确定性估计。此前在非循环的仅解码器Transformer上观察到的校准行为，同样扩展到了对比训练的嵌入模型上。通过这种方式，可以在这些额外的建模方法上构建鲁棒且可解释的估计器，而这正是部署、监控和审计此类模型所需要的。

    arXiv:2502.20167v4 Announce Type: replace-cross  Abstract: We present evidence that the calibration behavior of Similarity-Distance-Magnitude (SDM) estimators, which model the geometry of the feature-representation space to provide robust class- and prediction-conditional estimates of the predictive uncertainty in high-probability regions, extends to dense and mixture-of-experts Transformer language models that have a looped architecture (i.e., multiple recurrent passes through the inner layers of the network). The previously observed behavior over non-looped decoder-only Transformers also extends to a contrastively-trained embedding model. In this way, robust, interpretable estimators can be constructed over these additional modeling approaches, as is needed for deploying, monitoring, and auditing such models.
    
[^443]: 图像超分辨率数据集蒸馏研究

    A Study in Dataset Distillation for Image Super-Resolution

    [https://arxiv.org/abs/2502.03656](https://arxiv.org/abs/2502.03656)

    本文首次系统性地研究了面向图像超分辨率的数据集蒸馏，证明仅占原始数据8.88%大小的蒸馏数据集即可训练出重建保真度几乎与完整数据集训练相同的超分辨率模型。

    

    数据集蒸馏旨在将大型数据集压缩为紧凑但信息高度丰富的子集，同时保留原始数据的训练行为。虽然这一概念在分类任务中已获得广泛关注，但其在图像超分辨率（SR）领域的潜力在很大程度上尚未被开发。在这项工作中，我们对面向超分辨率的数据集蒸馏进行了首次系统性研究，评估了像素空间和潜在空间两种方案。我们证明，仅占原始数据集大小8.88%的蒸馏数据集，即可训练出与使用完整数据集训练的模型具有几乎相同重建保真度的超分辨率模型。此外，我们分析了初始化策略和蒸馏目标如何影响效率、收敛性和视觉质量。我们的研究结果凸显了超分辨率数据集蒸馏的可行性，并为内存和计算高效的生成式修复模型奠定了基础性见解。

    arXiv:2502.03656v3 Announce Type: replace-cross  Abstract: Dataset distillation aims to compress large datasets into compact yet highly informative subsets that preserve the training behavior of the original data. While this concept has gained traction in classification, its potential for image Super-Resolution (SR) remains largely untapped. In this work, we conduct the first systematic study of dataset distillation for SR, evaluating both pixel- and latent-space formulations. We show that a distilled dataset, occupying only 8.88% of the original size, can train SR models that retain nearly the same reconstruction fidelity as those trained on full datasets. Furthermore, we analyze how initialization strategies and distillation objectives affect efficiency, convergence, and visual quality. Our findings highlight the feasibility of SR dataset distillation and establish foundational insights for memory- and compute-efficient generative restoration models.
    
[^444]: 双曲空间中机器学习的群论框架

    A group-theoretic framework for machine learning in hyperbolic spaces

    [https://arxiv.org/abs/2501.06934](https://arxiv.org/abs/2501.06934)

    该论文提出了一种基于群论与共形几何的双曲空间机器学习框架，引入了双曲球上重心的概念及新型概率分布族，并给出计算重心与最大似然估计的高效优化算法，以夯实双曲机器学习的数学基础。

    

    将数据嵌入双曲空间可以在极少的维度内保留复杂的关联关系，从而支持紧凑的模型并提高机器学习（ML）算法的效率。其基本思想是，双曲表示能够避免某些普遍存在的数据类型丢失重要的结构信息。然而，双曲机器学习的进一步发展需要更有原则性的数学方法和恰当的几何方法。本研究旨在通过将群论和共形几何论证与优化及统计技术相结合，来加强双曲机器学习的数学基础。具体而言，我们引入了双曲球上均值（重心）的概念以及一类新颖的概率分布族。我们进一步提出了用于计算重心和最大似然估计的高效优化算法。人们可以在这些基本概念的基础上继续构建……

    arXiv:2501.06934v2 Announce Type: replace  Abstract: Embedding the data in hyperbolic spaces can preserve complex relationships in very few dimensions, thus enabling compact models and improving efficiency of machine learning (ML) algorithms. The underlying idea is that hyperbolic representations can prevent the loss of important structural information for certain ubiquitous types of data. However, further advances in hyperbolic ML require more principled mathematical approaches and adequate geometric methods. The present study aims at enhancing mathematical foundations of hyperbolic ML by combining group-theoretic and conformal-geometric arguments with optimization and statistical techniques. Precisely, we introduce the notion of the mean (barycenter) and the novel family of probability distributions on hyperbolic balls. We further propose efficient optimization algorithms for computation of the barycenter and for maximum likelihood estimation. One can build upon basic concepts presen
    
[^445]: 蒸馏精华，忽略糟粕：基于损失值剪枝改进数据集蒸馏

    Distill the Best, Ignore the Rest: Improving Dataset Distillation with Loss-Value-Based Pruning

    [https://arxiv.org/abs/2411.12115](https://arxiv.org/abs/2411.12115)

    该论文提出“先剪枝后蒸馏”框架，通过基于损失值的采样在蒸馏前剪除80%的数据，构建代表性核心集，使蒸馏准确率提升高达5.2个百分点，并增强了对未见架构的泛化能力。

    

    数据集蒸馏近年来受到广泛关注，然而现有方法通常从整个数据集进行蒸馏，可能包含无益的样本。我们提出了一种新颖的“先剪枝，后蒸馏”框架，在蒸馏之前通过基于损失的采样系统地剪枝数据集。通过在经典蒸馏技术和生成先验之前利用剪枝，我们创建了一个具有代表性的核心集，从而增强了对未见架构的泛化能力——这是当前蒸馏方法面临的重大挑战。更具体地说，我们提出的框架显著提升了蒸馏质量，即使在进行大规模数据集剪枝的情况下（即在蒸馏前移除原始数据集的80%），也能实现高达5.2个百分点的准确率提升。总体而言，我们的实验结果凸显了本方法在简单样本优先排序和跨架构鲁棒性方面的优势。

    arXiv:2411.12115v2 Announce Type: replace-cross  Abstract: Dataset distillation has gained significant interest in recent years, yet existing approaches typically distill from the entire dataset, potentially including non-beneficial samples. We introduce a novel "Prune First, Distill After" framework that systematically prunes datasets via loss-based sampling prior to distillation. By leveraging pruning before classical distillation techniques and generative priors, we create a representative core-set that leads to enhanced generalization for unseen architectures - a significant challenge of current distillation methods. More specifically, our proposed framework significantly boosts distilled quality, achieving up to a 5.2 percentage points accuracy increase even with substantial dataset pruning, i.e., removing 80% of the original dataset prior to distillation. Overall, our experimental results highlight the advantages of our easy-sample prioritization and cross-architecture robustness
    
[^446]: 只留叶节点：通过层次化类别剪枝加速扩散分类器

    Just Leaf It: Accelerating Diffusion Classifiers with Hierarchical Class Pruning

    [https://arxiv.org/abs/2411.12073](https://arxiv.org/abs/2411.12073)

    提出层次化扩散分类器（HDC），通过剪除无关高层类别、仅在相关子树内细化预测，将扩散分类器推理速度提升高达60%，同时保持甚至提升分类准确率。

    

    扩散模型因其生成能力而闻名，最近通过利用贝叶斯定理在图像分类任务中展现出了令人惊讶的有效性。然而，当前的扩散分类器必须对每个输入评估所有候选标签，这带来了高昂的计算成本，阻碍了其在大规模应用中的使用。为解决这一局限，我们提出了一种层次化扩散分类器，该方法利用数据集中的层次化标签结构或明确定义的父子关系。通过剪除无关的高层类别，并仅在相关的子类别（叶节点和子树）内细化预测，HDC减少了总的类别评估次数。因此，HDC可以将推理速度提升高达60%，同时保持甚至有时还能提高分类准确率。总之，我们的工作提供了一种在速度与精度之间可调节的控制机制，使扩散分类器更具实用性。

    arXiv:2411.12073v3 Announce Type: replace-cross  Abstract: Diffusion models, celebrated for their generative capabilities, have recently demonstrated surprising effectiveness in image classification tasks by using Bayes' theorem. Yet, current diffusion classifiers must evaluate every label candidate for each input, creating high computational costs that impede their use in large-scale applications. To address this limitation, we propose a Hierarchical Diffusion Classifier (HDC) that exploits hierarchical label structures or well-defined parent-child relationships in the dataset. By pruning irrelevant high-level categories and refining predictions only within relevant subcategories (leaf nodes and sub-trees), HDC reduces the total number of class evaluations. As a result, HDC can speed up inference by as much as 60% while preserving and sometimes even improving classification accuracy. In summary, our work provides a tunable control mechanism between speed and precision, making diffusio
    
[^447]: 当512x512不够用时：面向极端图像超分辨率的局部退化感知多重扩散方法

    When 512x512 Is Not Enough: Local Degradation-Aware Multi-Diffusion for Extreme Image Super-Resolution

    [https://arxiv.org/abs/2411.12072](https://arxiv.org/abs/2411.12072)

    该方法通过MultiDiffusion与局部退化感知提示提取，无需任何额外训练即可突破T2I扩散模型512x512的分辨率限制，生成2K、4K甚至8K的超高清图像，实现极端图像超分辨率。

    

    大规模预训练的文本到图像扩散模型在图像合成领域广受欢迎，并在图像超分辨率任务中展现出意想不到的潜力。然而，这些模型通常以512x512的分辨率上限进行训练，使得超越该分辨率的扩展成为一个悬而未决但又必要的挑战。为解决这一限制，我们提出了一种新颖的方法，使其能够在无需任何额外训练的情况下生成2K、4K甚至8K图像。我们的方法利用了MultiDiffusion技术将生成过程分布到多个扩散路径上，并通过局部退化感知提示提取，根据低分辨率输入对T2I模型进行引导。由此，我们解锁了更高的分辨率，使T2I扩散模型能够不受分辨率限制地应用于图像超分辨率任务。

    arXiv:2411.12072v2 Announce Type: replace-cross  Abstract: Large-scale, pre-trained Text-to-Image (T2I) diffusion models have gained significant popularity in image synthesis and have shown unexpected potential in image Super-Resolution (SR). However, they are usually trained with a resolution limit of 512x512, making scaling beyond this resolution an unresolved but necessary challenge. To address this limitation, we propose a novel approach that enables them to generate 2K, 4K, and even 8K images without any additional training. Our method leverages MultiDiffusion, which distributes the generation across multiple diffusion paths, and local degradation-aware prompt extraction, which guides the T2I model according to its low-resolution input. As a result, we unlock higher resolutions, allowing T2I diffusion to be applied to image SR tasks without limitation on resolution.
    
[^448]: 一张低分辨率图像等价于1x1个词：利用Transformer与TaylorShift实现精细图像超分辨率

    A Low-Resolution Image is Worth 1x1 Words: Enabling Fine Image Super-Resolution with Transformers and TaylorShift

    [https://arxiv.org/abs/2411.10231](https://arxiv.org/abs/2411.10231)

    提出即插即用框架TaylorIR，通过1x1图像块嵌入和基于泰勒级数的近线性复杂度注意力机制TaylorShift，在多个超分辨率基准上达到最先进性能，同时将内存消耗降低多达60%。

    

    基于Transformer的架构近期提升了超分辨率（SR）模型的图像重建质量。然而，其可扩展性仍然受限于二次方复杂度的注意力计算开销，以及削弱像素级保真度的粗糙图像块嵌入。我们提出了TaylorIR，一个即插即用的框架，它强制使用1x1图像块嵌入以实现真正的像素级推理，并用TaylorShift取代传统的自注意力机制——TaylorShift是一种基于泰勒级数的注意力机制，能够以近似线性的复杂度实现完整的token交互。在多个超分辨率基准测试中，TaylorIR在实现最先进性能的同时，将内存消耗降低多达60%，有效弥合了细粒度细节恢复与高效Transformer扩展之间的差距。

    arXiv:2411.10231v3 Announce Type: replace-cross  Abstract: Transformer-based architectures have recently advanced the image reconstruction quality of super-resolution (SR) models. Yet, their scalability remains limited by quadratic attention costs and coarse patch embeddings that weaken pixel-level fidelity. We propose TaylorIR, a plug-and-play framework that enforces 1x1 patch embeddings for true pixel-wise reasoning and replaces conventional self-attention with TaylorShift, a Taylor-series-based attention mechanism enabling full token interactions with near-linear complexity. Across multiple SR benchmarks, TaylorIR delivers state-of-the-art performance while reducing memory consumption by up to 60%, effectively bridging the gap between fine-grained detail restoration and efficient transformer scaling.
    
[^449]: PupilSense：一种基于网络摄像头的瞳孔直径估计新型应用

    PupilSense: A Novel Application for Webcam-Based Pupil Diameter Estimation

    [https://arxiv.org/abs/2407.11204](https://arxiv.org/abs/2407.11204)

    本文开发了PupilSense应用，仅利用普通网络摄像头即可实现瞳孔直径估计，摆脱了对昂贵专业设备的依赖，并发布了相应的开源数据集，极大提升了瞳孔测量在日常生活场景中的可及性。

    

    测量瞳孔直径对于深入了解生理和心理状态至关重要——传统上需要使用昂贵且专业的设备，如Tobii眼动仪和Pupillabs眼镜。本文提出了一种新型应用，可利用标准网络摄像头进行瞳孔直径估计，使这一过程在日常环境中无需专业设备即可实现。我们的应用能够从视频中估计瞳孔直径，并提供详细分析，包括类激活图、预测的左右瞳孔直径曲线图以及眨眼时的眼睛纵横比。该工具扩大了瞳孔直径测量的可及性，尤其是在日常场景中，惠及人类行为研究和医疗保健等领域。此外，我们还发布了一个新的开源数据集，包含通过网络摄像头图像裁剪的眼部图像及其对应的瞳孔直径测量值，用于瞳孔直径估计研究。

    arXiv:2407.11204v3 Announce Type: replace-cross  Abstract: Measuring pupil diameter is vital for gaining insights into physiological and psychological states - traditionally captured by expensive, specialized equipment like Tobii eye-trackers and Pupillabs glasses. This paper presents a novel application that enables pupil diameter estimation using standard webcams, making the process accessible in everyday environments without specialized equipment. Our app estimates pupil diameters from videos and offers detailed analysis, including class activation maps, graphs of predicted left and right pupil diameters, and eye aspect ratios during blinks. This tool expands the accessibility of pupil diameter measurement, particularly in everyday settings, benefiting fields like human behavior research and healthcare. Additionally, we present a new open source dataset for pupil diameter estimation using webcam images containing cropped eye images and corresponding pupil diameter measurements.
    
[^450]: 电力系统短期与长期储能管理的广义决策规则

    Generalized Decision Rules for Short- and Long-Term Storage Management in Power Systems

    [https://arxiv.org/abs/2405.14973](https://arxiv.org/abs/2405.14973)

    本文提出两阶段广义决策规则（TS-GDR）及其深度学习版本（TS-DDR），突破了SDDP对凸性和阶段独立不确定性的限制，使储能管理能够处理非凸的交流调度问题。

    

    储能是可再生能源并网的核心，其构成的多阶段随机问题通常采用随机对偶动态规划（SDDP）求解，但该方法要求各阶段问题为凸问题、不确定性在阶段间相互独立，且其边界仅能验证第一阶段的决策。然而，日益受到电网运行青睐的高保真交流（AC）调度是非凸的。为填补这一功能空白，本文提出了两阶段广义决策规则（TS-GDR），将实际观测数据映射为决策，其训练是一个两阶段随机问题，其中第二阶段针对每个场景评估决策规则。两阶段深度决策规则（TS-DDR）是使用时不变循环网络来表示该映射的TS-GDR。在合理假设下，其训练可分解为可并行的各阶段问题，其对偶变量给出预测决策的成本梯度。虽然SDDP（原文此处截断）……

    arXiv:2405.14973v3 Announce Type: replace  Abstract: Energy storage, central to renewable integration, poses a multistage stochastic problem typically solved by stochastic dual dynamic programming (SDDP), which requires convex stage problems and stage-wise independent uncertainty, and whose bound only certifies the first-stage decision. However, high-fidelity alternating-current (AC) dispatch, which is increasingly desirable for operating power grids, is nonconvex. To address this functionality gap, this paper proposes two-stage generalized decision rules (TS-GDR) that map realized data to decisions and whose training is a two-stage stochastic problem whose second stage evaluates the decision rule per scenario. Two-stage deep decision rules (TS-DDR) are TS-GDR that use a time-invariant recurrent network to represent the mapping. Under reasonable assumptions, their training decomposes into parallel stage problems, whose duals yield the cost gradient of the predicted decisions. While SDD
    
[^451]: 面向盲图像超分辨率的联邦学习

    Federated Learning for Blind Image Super-Resolution

    [https://arxiv.org/abs/2404.17670](https://arxiv.org/abs/2404.17670)

    本文提出将图像超分辨率与联邦学习相融合，在保护用户隐私的前提下直接从用户设备学习真实世界的图像退化并实现多设备分布式优化，同时设计了联邦超分辨率新基准用于评估相关方法。

    

    传统的盲图像超分辨率（SR）方法需要精确建模真实世界的图像退化。因此，当前的研究通过假设理想化的退化来应对这一难题，这导致其对实际用户数据的适用性受限。此外，理想方案——在目标用户群的数据上训练模型——带来了严重的隐私问题。为了解决这两个挑战，我们提出将图像超分辨率与联邦学习相融合，使模型能够在不侵犯用户隐私的前提下直接从用户处学习真实世界的退化。此外，该方案还能在无需集中数据的情况下跨多个设备进行优化。由于这种融合尚未得到充分探索，我们引入了专门为在联邦环境下评估新超分辨率方法而设计的新基准。为此，我们采用了超分辨率研究中已有的退化建模技术，但我们的基准并非旨在模拟真实退化，而是使用这些退化建模方式……

    arXiv:2404.17670v2 Announce Type: replace-cross  Abstract: Traditional blind image SR methods need to model real-world degradations precisely. Consequently, current research struggles with this dilemma by assuming idealized degradations, which leads to limited applicability to actual user data. Moreover, the ideal scenario - training models on data from the targeted user base - presents significant privacy concerns. To address both challenges, we propose to fuse image SR with federated learning, allowing real-world degradations to be directly learned from users without invading their privacy. Furthermore, it enables optimization across many devices without data centralization. As this fusion is underexplored, we introduce new benchmarks specifically designed to evaluate new SR methods in this federated setting. By doing so, we employ known degradation modeling techniques from SR research. However, rather than aiming to mirror real degradations, our benchmarks use these degradation mode
    
[^452]: DeepLINK-T：基于敲伪与LSTM的时间序列数据深度学习推断及其在宏基因组数据中的应用

    DeepLINK-T: deep learning inference for time series data using knockoffs and LSTM with applications to metagenomic data

    [https://arxiv.org/abs/2404.04317](https://arxiv.org/abs/2404.04317)

    DeepLINK-T将LSTM深度学习模型与敲伪变量选择方法相结合，为存在序列相关和非线性关系的高维纵向数据提供了具有FDR控制保证的变量选择推断框架，并应用于宏基因组数据。

    

    高维纵向数据在观测值存在序列相关且特征—响应关系为非线性时，给变量选择带来了挑战。我们提出了面向时间序列数据的深度学习敲伪推断方法DeepLINK-T，该方法结合了LSTM自编码器（或堆叠LSTM敲伪生成器）、LSTM预测网络以及基于敲伪的特征选择。序列相关与特征间相关通过时间潜在因子结构来刻画。在给定的对称性条件下，oracle敲伪可通过knockoff+规则实现有限样本的假发现率（FDR）控制，并通过普通敲伪规则实现修正FDR（mFDR）控制。对于由LSTM经验生成的敲伪变量，相应的渐近保证则依赖于耦合、统计量稳定性以及阈值边界等假设条件，包括重构因子分量的精度和拟合残差分布规律的准确性。（摘要在此处被截断）

    arXiv:2404.04317v2 Announce Type: replace-cross  Abstract: High-dimensional longitudinal data poses challenges for variable selection when observations are serially dependent and feature--response relationships are nonlinear. We propose Deep Learning Inference using Knockoffs for Time series data (DeepLINK-T), which combines an LSTM autoencoder or stacked LSTM knockoff generator, an LSTM prediction network, and knockoff-based feature selection. Serial and cross-feature dependence is represented through a temporal latent factor structure. Under the stated symmetry conditions, the oracle knockoffs provides finite-sample false discovery rate (FDR) control with knockoff+ and modified FDR (mFDR) control with the ordinary knockoff rule. For empirical LSTM-generated knockoffs, the corresponding asymptotic guarantees are conditional on coupling, statistic-stability, and threshold-boundary assumptions, including accuracy of the reconstructed factor component and fitted residual law. The princip
    
[^453]: 数据集修剪在图像超分辨率中的研究

    A Study in Dataset Pruning for Image Super-Resolution

    [https://arxiv.org/abs/2403.17083](https://arxiv.org/abs/2403.17083)

    本研究针对图像超分辨率中数据集训练资源需求大的问题，提出了一种数据集修剪的解决方案，通过基于损失值的选择，将训练集缩减至原始数据集的50%，取得了令人满意的结果。

    

    在图像超分辨率（SR）中，依赖大型数据集进行训练是一把双刃剑。尽管提供丰富的训练素材，但也需要大量的计算和存储资源。在本工作中，我们分析了数据集修剪作为应对这些挑战的解决方案。我们引入了一种新颖的方法，将数据集缩减到基于其损失值而选择的一组核心训练样本。通过仅将训练重点放在原始数据集的50%上，特别是那些损失值最高的样本上，我们实现了与或甚至超过整个数据集训练的结果相媲美的效果。有趣的是，我们的分析显示，具有最高损失值的前5％样本会对训练过程产生负面影响。排除这些样本并调整选择以偏好更容易的样本进一步提高了训练结果。我们的工作开辟了新的研究方向。

    arXiv:2403.17083v1 Announce Type: cross  Abstract: In image Super-Resolution (SR), relying on large datasets for training is a double-edged sword. While offering rich training material, they also demand substantial computational and storage resources. In this work, we analyze dataset pruning as a solution to these challenges. We introduce a novel approach that reduces a dataset to a core-set of training samples, selected based on their loss values as determined by a simple pre-trained SR model. By focusing the training on just 50% of the original dataset, specifically on the samples characterized by the highest loss values, we achieve results comparable to or even surpassing those obtained from training on the entire dataset. Interestingly, our analysis reveals that the top 5% of samples with the highest loss values negatively affect the training process. Excluding these samples and adjusting the selection to favor easier samples further enhances training outcomes. Our work opens new p
    
[^454]: 基于Lyapunov阻尼的凸优化近最优闭环方法

    Near-optimal Closed-loop Method via Lyapunov Damping for Convex Optimization

    [https://arxiv.org/abs/2311.10053](https://arxiv.org/abs/2311.10053)

    提出了一种通过Lyapunov函数将阻尼与收敛速度耦合的闭环阻尼自治系统，其收敛速率可任意接近凸优化的最优速率，经离散化后得到相应算法并经数值实验验证。

    

    我们提出了一种用于一阶凸优化的带有闭环阻尼的自治系统。迄今为止，最优收敛速率几乎 exclusively 由非自治方法通过开环阻尼实现（例如Nesterov算法），而我们证明了采用闭环阻尼的系统，其收敛速率可以任意接近最优速率。我们通过精心选取的Lyapunov函数将系统的阻尼与收敛速度耦合起来。随后，通过对该系统进行离散化，我们推导出一种算法，并给出了支持理论发现的数值实验。

    arXiv:2311.10053v3 Announce Type: replace-cross  Abstract: We introduce an autonomous system with closed-loop damping for first-order convex optimization. While, to this day, optimal rates of convergence are almost exclusively achieved by non-autonomous methods via open-loop damping (e.g., Nesterov's algorithm), we show that our system, featuring a closed-loop damping, exhibits a rate arbitrarily close to the optimal one. We do so by coupling the damping and the speed of convergence of the system via a well-chosen Lyapunov function. By discretizing our system we then derive an algorithm and present numerical experiments supporting our theoretical findings.
    
[^455]: DWA：图像超分辨率的差分小波放大器

    DWA: Differential Wavelet Amplifier for Image Super-Resolution

    [https://arxiv.org/abs/2307.04593](https://arxiv.org/abs/2307.04593)

    差分小波放大器（DWA）为基于小波的图像超分辨率引入了新的模块，通过利用两个卷积滤波器的差异改进了特征提取，强调了局部对比度并抑制了常见噪声，从而在经典超分辨率任务中取得了明显的改进。

    

    这项工作介绍了差分小波放大器（Differential Wavelet Amplifier，DWA），这是一个用于基于小波的图像超分辨率（SR）的插入模块。DWA激发了一种近来受到较少关注的方法，即离散小波变换（DWT）。DWT实现了一种高效的图像表示方式，用于SR，并将其输入的空间区域减小了4倍，模型大小和计算成本，将其作为可持续ML的一种具有吸引力的方法。我们提出的DWA模型通过利用两个卷积滤波器之间的差异来改进基于小波的SR模型，在小波域中精炼相关特征提取，强调局部对比度并抑制输入信号中的常见噪声。我们通过将其整合到现有的SR模型中（如DWSR和MWCNN），展示了其有效性，并在经典SR任务中展示了明显的改进。此外，DWA使得DWSR和MWCNN直接应用于输入图像空间，减少了

    arXiv:2307.04593v1 Announce Type: cross  Abstract: This work introduces Differential Wavelet Amplifier (DWA), a drop-in module for wavelet-based image Super-Resolution (SR). DWA invigorates an approach recently receiving less attention, namely Discrete Wavelet Transformation (DWT). DWT enables an efficient image representation for SR and reduces the spatial area of its input by a factor of 4, the overall model size, and computation cost, framing it as an attractive approach for sustainable ML. Our proposed DWA model improves wavelet-based SR models by leveraging the difference between two convolutional filters to refine relevant feature extraction in the wavelet domain, emphasizing local contrasts and suppressing common noise in the input signals. We show its effectiveness by integrating it into existing SR models, e.g., DWSR and MWCNN, and demonstrate a clear improvement in classical SR tasks. Moreover, DWA enables a direct application of DWSR and MWCNN to input image space, reducing 
    
[^456]: 贝叶斯最优算法在频率派最佳臂识别中的次优性能

    Suboptimal Performance of the Bayes Optimal Algorithm in Frequentist Best Arm Identification

    [https://arxiv.org/abs/2202.05193](https://arxiv.org/abs/2202.05193)

    本文证明了在固定预算最佳臂识别问题中，最小化贝叶斯简单遗憾的贝叶斯最优算法在某些参数设置下无法实现简单遗憾的指数级下降，这与贝叶斯和频率派方法渐近等价的传统观点形成对比。

    

    我们考虑奖励服从正态分布的固定预算最佳臂识别问题。在这个问题中，预测者被给予 $K$ 个臂（或处理方案）和 $T$ 个时间步。预测者试图通过使用算法进行的自适应实验，找到均值最大的臂。算法的性能通过“简单遗憾”来评估，该指标反映了所估计的最佳臂的质量。虽然频率派简单遗憾可以相对于 $T$ 呈指数级下降，但贝叶斯简单遗憾只能呈多项式级下降。本文证明了最小化贝叶斯简单遗憾的贝叶斯最优算法在某些参数设置下并不能实现简单遗憾的指数级下降。这与许多表明贝叶斯方法和频率派方法在固定抽样机制下渐近等价的研究结果形成了鲜明对比。

    arXiv:2202.05193v4 Announce Type: replace-cross  Abstract: We consider the fixed-budget best arm identification problem with rewards following normal distributions. In this problem, the forecaster is given $K$ arms (or treatments) and $T$ time steps. The forecaster attempts to find the arm with the largest mean, via an adaptive experiment conducted using an algorithm. The algorithm's performance is evaluated by ``simple regret'', reflecting the quality of the estimated best arm. While frequentist simple regret can decrease exponentially with respect to $T$, Bayesian simple regret decreases polynomially. This paper demonstrates that the Bayes optimal algorithm, which minimizes the Bayesian simple regret, does not yield an exponential decrease in simple regret under certain parameter settings. This contrasts with the numerous findings that suggest the asymptotic equivalence of Bayesian and frequentist approaches in fixed sampling regimes. Although the Bayes optimal algorithm is formulate
    
[^457]: 少样本学习与单样本学习的解密

    Demystification of Few-shot and One-shot Learning

    [https://arxiv.org/abs/2104.12174](https://arxiv.org/abs/2104.12174)

    该论文为少样本学习和单样本学习建立了基于高维空间内在特性的数学理论基础，并揭示了此类学习方案可能成功的条件。

    

    近年来，少样本学习和单样本学习一直是活跃且深入研究的主题，越来越多的证据表明少样本学习算法在实践中得到了成功的实现和应用。经典统计学习理论并不能充分解释为什么少样本或单样本学习是可能的，因为传统的泛化界限通常需要大量训练和测试样本才具有意义。这与众多成功的单样本和少样本学习系统及应用实例形成了鲜明对比。在这项工作中，我们为单样本和少样本学习理论提供了数学基础，并揭示了此类学习方案可能取得成功的条件。我们的理论基于高维空间的内在特性。我们证明，如果学习机器的环境决策空间或潜在决策空间足够高维，那么一大类……

    arXiv:2104.12174v3 Announce Type: replace-cross  Abstract: Few-shot and one-shot learning have been the subject of active and intensive research in recent years, with mounting evidence pointing to successful implementation and exploitation of few-shot learning algorithms in practice. Classical statistical learning theories do not fully explain why few- or one-shot learning is at all possible since traditional generalisation bounds normally require large training and testing samples to be meaningful. This sharply contrasts with numerous examples of successful one- and few-shot learning systems and applications.   In this work we present mathematical foundations for a theory of one-shot and few-shot learning and reveal conditions specifying when such learning schemes are likely to succeed. Our theory is based on intrinsic properties of high-dimensional spaces. We show that if the ambient or latent decision space of a learning machine is sufficiently high-dimensional than a large class of
    
[^458]: 一种融合估计和规划实现探索的最大化目标函数的在线强化学习方法

    One Objective to Rule Them All: A Maximization Objective Fusing Estimation and Planning for Exploration. (arXiv:2305.18258v1 [cs.LG])

    [http://arxiv.org/abs/2305.18258](http://arxiv.org/abs/2305.18258)

    提出一种在线强化学习方法Maximize to Explore (MEX)，只需优化一个无约束的目标函数，自动平衡探索和利用，实现次线性遗憾。

    

    在在线强化学习中，平衡探索和利用对于以有效的方式找到最优策略至关重要。为了实现这一目标，现有的在线强化学习算法通常包括三个组成部分：估计、规划和探索。然而，为了应对通用函数逼近器，在大多数情况下都需要使用不切实际的算法组件来激励探索，例如数据相关的级别集内优化或繁琐的采样过程。为了解决这一挑战，我们提出了一种易于实现的强化学习框架，称为Maximize to Explore (MEX) ，它只需要无约束地优化一个集成了估计和规划组件的单一目标函数，同时自动平衡探索和利用。理论上，我们证明了对于马尔可夫决策过程的通用函数逼近，MEX实现了一个次线性的遗憾，进一步：

    In online reinforcement learning (online RL), balancing exploration and exploitation is crucial for finding an optimal policy in a sample-efficient way. To achieve this, existing sample-efficient online RL algorithms typically consist of three components: estimation, planning, and exploration. However, in order to cope with general function approximators, most of them involve impractical algorithmic components to incentivize exploration, such as optimization within data-dependent level-sets or complicated sampling procedures. To address this challenge, we propose an easy-to-implement RL framework called \textit{Maximize to Explore} (\texttt{MEX}), which only needs to optimize \emph{unconstrainedly} a single objective that integrates the estimation and planning components while balancing exploration and exploitation automatically. Theoretically, we prove that \texttt{MEX} achieves a sublinear regret with general function approximations for Markov decision processes (MDP) and is further 
    

