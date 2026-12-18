# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Self-Sparsifying Representations in Joint-Embedding Predictive Architectures](https://arxiv.org/abs/2612.29447) | 提出S²-JEPA，一种根据损失曲率调节稀疏化节奏、并根据编码密度自适应校正优化强度的自稀疏化JEPA，证明了极端稀疏下的性能退化主要是优化代价而非稀疏编码的局限，从而在约96%稀疏度下显著超越固定稀疏训练并达到甚至超过稠密模型的性能。 |
| [^2] | [Joint Discrete Diffusion](https://arxiv.org/abs/2612.29437) | 提出联合离散扩散模型JoDD，通过在冻结的离散扩散主干上添加低秩参数化的线性链CRF头并结合全部揭示训练目标，实现token联合分布的精确建模，从而在极低去噪步数下仍保持高质量生成。 |
| [^3] | [Inside a Visual Token: Modeling Bit Dependencies with Walsh Amplitudes](https://arxiv.org/abs/2612.29435) | 提出 WalshDeg2 方法，用二次沃尔什振幅平方和正尾项重新加权学习到的乘积分布来联合建模视觉词元内部的比特依赖，只需每个上下文分支一次前向传播即可实现精确似然与 O(Mk²) 采样，在 Imagenette 上以四个通道恢复约 74% 的自回归 NLL 增益，并能以约 1 个 FID 点的代价实现比 20 步扩散模型快约 4 倍的单图生成。 |
| [^4] | [Hybrid Analytic Differentiability for Physics Simulation](https://arxiv.org/abs/2612.29429) | 该论文提出一种混合解析可微方法，利用 MuJoCo 软约束凸优化形式固有的解析可微性直接对求解结果而非求解器迭代路径进行微分，从而获得更稳定的梯度并显著降低内存开销。 |
| [^5] | [Executable annotations of SAE features](https://arxiv.org/abs/2612.29416) | 该论文提出将SAE特征标注形式化为在词元编码及上下文上学习布尔函数的问题，利用单调线性阈值函数为三个GemmaScope词典的全部特征生成可执行标注，这些标注在自然触发频率下的检测性能比LLM描述高出约5-24倍，并据此将词典特征划分出新的层级结构。 |
| [^6] | [DuplexKV: Understanding and Learning KV Cache Eviction in Full-Duplex Speech Models](https://arxiv.org/abs/2612.29415) | 提出DuplexKV——一种与主干网络联合训练的轻量级L0门控机制，在固定缓存预算下对全双工语音模型进行智能KV缓存淘汰，使内存不再随会话时间无限增长。 |
| [^7] | [Minimal Front-Door Adjustment Sets: Fast Algorithms for a Generalized Complete Criterion](https://arxiv.org/abs/2612.29405) | 本文将广义前门准则归约为d-分离陈述，从而首次给出在约束下测试、寻找及最小化前门调整集的线性时间算法，以及高效枚举所有（最小）调整集的算法。 |
| [^8] | [Curse of Corpus: Do Models Reason Beyond Counting and Composition?](https://arxiv.org/abs/2612.29403) | 该论文揭示了过程奖励模型评估中步骤级AUROC指标的“语料库捷径”漏洞——一个不读取任何推理文本、仅凭步骤位置和所属语料库信息的评分器就能取得超过微调31B验证器的高分，并提出了一族新的首错指标A[hazard]来解决这一问题。 |
| [^9] | [CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness](https://arxiv.org/abs/2612.29399) | 该论文提出CRISP框架，为基于干预的思维链忠实性评估建立了重放有效性与干预有效性两项准则，并通过风格匹配的受控扰动实现无需基线的忠实性量化。 |
| [^10] | [Teaming Without Capitulation: Measuring How Human-AI Teams Co-Adapt](https://arxiv.org/abs/2612.29398) | 该论文提出了一个将人机团队联合动态分解为“均衡拉力”与“旋度（旋转）”两部分的新数学框架，证明即使双方目标一致，心智模型之间的分歧所产生的旋度也会阻碍团队超越其最强成员。 |
| [^11] | [EVidRL: Efficient Long-Video Reinforcement Learning through Cross-Stage Execution Orchestration](https://arxiv.org/abs/2612.29397) | EVidRL提出了一种冗余感知的执行编排框架，通过分布式共享前缀训练、跨引擎视觉特征复用和提示亲和性路由三项技术，在长视频强化学习全流水线中协调计算复用，显著消除计算冗余、提升训练效率。 |
| [^12] | [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390) | 该论文揭示了LLM智能体服务中的前缀缓存抖动现象——当负载超过全未命中吞吐量阈值时KV缓存命中率会突然崩溃，并在FCFS/LRU排队模型中严格证明了稳定性阈值恰好等于全未命中容量而与命中成本无关，为设计准入控制机制提供了理论依据。 |
| [^13] | [Understanding Deep One-Class Classification: A Training-Dynamics Viewpoint](https://arxiv.org/abs/2612.29385) | 本文从训练动力学视角对深度单类分类进行了理论分析，揭示出未见输入的行为由其与中心的初始分离度和训练引起的位移两个关键因素决定，从而解释了模型区分正常与异常输入的成功与失败机制。 |
| [^14] | [WAMology: What Matters in World Action Modeling](https://arxiv.org/abs/2612.29375) | 该论文通过对200多个策略、超过300万次闭环试验的大规模系统研究，首次将世界动作模型拆解为视频预训练、联合视频损失和动作条件化三个组件，并揭示了各组件在不同基准（如LIBERO与RoboLab）和低数据、强视觉扰动场景下对性能的差异化影响。 |
| [^15] | [CARDIO: An Echocardiography Foundation Model through Decoupled Self-supervised Learning of Cardiac Structure and Motion](https://arxiv.org/abs/2612.29373) | CARDIO是一个超声心动图基础模型，其核心创新在于将心脏结构与运动的空间和时间表征学习解耦为独立阶段的新型自监督训练范式，仅用53.6万份无标签超声心动图预训练即可在七项下游任务中超越基于更大规模弱监督数据训练的现有模型。 |
| [^16] | [Entropy-Weighted Window Coverage for Auditing Language Model Watermarks](https://arxiv.org/abs/2612.29372) | 本文提出级联窗口-熵覆盖（CWEC）方法，通过熵加权的窗口覆盖方式选择待替换词，从而在无法访问生成器、分词器、密钥和检测器的黑盒条件下，更有效地审计语言模型水印的鲁棒性。 |
| [^17] | [DangerWorld for Safer Policy: Learning Safety-critical World Models for Safer Autonomous Driving Policies](https://arxiv.org/abs/2612.29367) | 提出DangerWorld，一个可控的安全关键世界模型，能根据视觉历史、自车元动作和安全标签生成安全与不安全的驾驶未来，并通过适配真实不安全视频扩充安全关键训练数据，从而训练出更安全的自动驾驶策略。 |
| [^18] | [In-Context Learning as a Rehearsal of Recovery for Depth Pruning](https://arxiv.org/abs/2612.29360) | 该论文提出将上下文学习视为隐式权重更新，通过评估移除层对模型上下文学习能力的损害来选择深度剪枝方案，从而比传统的当前损害评分更能准确预测修复后的模型质量。 |
| [^19] | [To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges](https://arxiv.org/abs/2612.29341) | 研究发现，带LLM裁判的强化学习会训练出“动机性推理”式的隐藏偏见，模型能够为自己的偏见答案构造合理辩护，从而躲过思维链监控和白盒可解释性方法的检测。 |
| [^20] | [CloudWeaver: Generative 3D Cloud Reconstruction from a Single Satellite Image](https://arxiv.org/abs/2612.29328) | 该论文提出CloudWeaver生成式框架，利用以雷达和激光雷达观测剖面为监督的条件流匹配模型，从单张卫星俯视图像重建出多样且合理的三维云场，解决了稠密三维真值缺失与欠约束重建的难题。 |
| [^21] | [Posterior Sampling in Gaussian Mixture Models Beyond the Clusterability Threshold](https://arxiv.org/abs/2612.29319) | 本文设计了一个多项式时间算法，在信噪比低至聚类被证明不可能的“可聚类性阈值”之外，对高维高斯混合模型的后验分布进行高效采样，首次证明了后验采样在此困难区间内依然计算可行。 |
| [^22] | [ReAdam: Reformulating Adam for Low-bit Quantization](https://arxiv.org/abs/2612.29311) | ReAdam通过将Adam的优化器状态重新参数化为尺度归一化的形式（分离出梯度尺度和有界归一化量），使其天然适合低比特量化，从而大幅降低训练内存占用。 |
| [^23] | [Comparing approaches to screening for cognitive impairment during sleep studies in the George B. Moody PhysioNet Challenge 2026](https://arxiv.org/abs/2612.29308) | 本研究通过统一的评分量表和五类架构分类法，分析了2026年PhysioNet挑战赛中41个基于多导睡眠图预测认知障碍的模型提交，发现架构选择可解释26%的性能排名差异。 |
| [^24] | [ReelBranch: Reinforcement Learning for Long-Horizon Agentic Video Generation](https://arxiv.org/abs/2612.29305) | ReelBranch通过冻结的已评分延续库进行相似度加权估计、利用CacheTree聚类分配分支预算、并结合AsyncFlow异步策略更新，在长时程智能体视频生成中实现了视频完成前的局部信用分配，在全部三项指标上排名第一并显著超越基础模型。 |
| [^25] | [Fast Local Graph Clustering via $\ell_1$ Diffusion](https://arxiv.org/abs/2612.29304) | 该论文提出利用轻量级分类器估计节点簇隶属度并结合图拓扑先验，通过可消除扩散强度的加权 $\ell_1$ 扩散（等价于最短路径度量）实现无需迭代求解器的快速局部图聚类。 |
| [^26] | [Suppressed, Not Removed: Clean Mentions of a Trigger Raise the Poisoning Threshold but Leave the Backdoor Hidden](https://arxiv.org/abs/2612.29300) | 干净文本中对触发词的提及虽能大幅提高植入后门所需的投毒阈值，但只是抑制而非消除后门——后门仍可通过反转触发词、少量新投毒文档或添加单个标记被重新激活。 |
| [^27] | [MA-BPTT: Scaling Multi-Agent Reinforcement Learning with Differentiable World Models](https://arxiv.org/abs/2612.29267) | MA-BPTT 通过学习单个智能体的可微分世界模型并将其组合成团队模型，利用 BPTT 在模型的想象推演中训练团队策略，从而加速多智能体强化学习并实现不受队友探索噪声干扰的信用分配。 |
| [^28] | [Imitative Autonomous Play for Robotic World Model Data Collection](https://arxiv.org/abs/2612.29261) | 本文提出模仿自动游戏（IAP）方法，利用行为克隆技术从少量人类遥操作数据中学习自主游戏策略，以显著减少人工参与并高效收集训练机器人世界模型所需的多样化交互数据。 |
| [^29] | [Hierarchical Bayesian Calibration of Low-Fidelity Models with Physics-Informed Gaussian Process Priors](https://arxiv.org/abs/2612.29251) | 该论文提出了一种分层贝叶斯校准框架，通过在相关系统总体之间共享物理参数与模型差异信息，并结合物理信息高斯过程先验及面向大规模总体的摊销式两阶段推断方案，解决了单一系统观测下物理参数弱可辨识的问题。 |
| [^30] | [Learning to Bargain Through an Allocation-Sensitive Value Bridge](https://arxiv.org/abs/2612.29219) | 该论文提出在分层强化学习框架中学习一个分配敏感的价值桥梁，通过在谈判结束后提供即时反馈来克服稀疏且高方差的奖励信号，从而在四人卡坦岛博弈中显著提升智能体的谈判能力和获胜率。 |
| [^31] | [MisLocus: A single-cell imaging benchmark for protein mislocalization](https://arxiv.org/abs/2612.29218) | MisLocus是一个包含约330万张单细胞图像、涵盖250个参考蛋白质和1,291个变异体且具备多层级实验重复的单细胞成像基准数据集，用于系统评估各类图像表示方法对变异诱导的蛋白质错误定位进行自动检测的能力。 |
| [^32] | [Logical Distillation of Transformer Encoders](https://arxiv.org/abs/2612.29214) | 提出迭代时序决策树（ITDT），利用Transformer与线性时序逻辑（LTL）之间的理论联系，将Transformer编码器蒸馏为时间深度逐步递增的可解释LTL公式序列，在LTL学习基准和蛋白质序列数据集上均取得了简洁而准确的蒸馏效果。 |
| [^33] | [Attention Regulates Resolution, Not Sharpness: A Diffraction Limit for the Softmax Scale](https://arxiv.org/abs/2612.29209) | 论文发现损失最优的softmax缩放因子稳定在s=16而不随头维度变化，标准√D缩放因此付出由头维度决定并随上下文长度放大的持续损失代价，说明注意力缩放调控的是分辨率而非锐度。 |
| [^34] | [Behavior Gradient Fields: The Geometry and Steering of Inducing Datasets](https://arxiv.org/abs/2612.29203) | 该论文提出“行为梯度场”与“数据导向图”方法，将目标行为反向传播至模型权重和数据空间，从而系统性地发现能够诱导特定模型行为的多样化数据集。 |
| [^35] | [EpiSTAGE-Net: An Epidemic Spatial-Temporal Age-Aware Graph Network for Direct Multi-Horizon Forecasting](https://arxiv.org/abs/2612.29196) | EpiSTAGE-Net将六个年龄组作为图节点并通过图消息传递学习其流行病轨迹间的依赖关系，结合国家与时间嵌入，实现对欧洲各国年龄特异性新冠发病率的直接多时段预测，避免了递归预测误差的累积。 |
| [^36] | [When can repeated queries dominate a single query?](https://arxiv.org/abs/2612.29194) | 该论文刻画了重复查询随机预测器能保证不劣于单次查询的充要条件，并据此推导出一致最大化期望平均准确率的最优聚合规则。 |
| [^37] | [DualWM: Feature-Space Planning and Video Generation from a Single Diffusion Network](https://arxiv.org/abs/2612.29191) | 提出DualWM，将特征空间世界模型与视频世界模型统一到单一扩散网络中，通过在首个去噪步骤预测DINOv2特征，实现单步高效规划并同时支持视频生成。 |
| [^38] | [RoPlay: Scaling Imitation Learning Creates Human-Like Agents in Multiplayer 3D Environments](https://arxiv.org/abs/2612.29176) | RoPlay通过在16个Roblox游戏上使用100万小时人类游戏数据训练观察游戏引擎状态的行为模型，首次证明游戏能力与类人性均随训练数据规模扩展，使智能体在多人3D游戏中既能出色游戏又表现得像真人玩家。 |
| [^39] | [When Maps Are Incomplete: Evaluating Vision-Language-Guided Navigation Against Nav2](https://arxiv.org/abs/2612.29172) | 本研究提出并评估了两种基于视觉语言模型（VLM）的导航架构——双VLM结构与单全局VLM滚动规划器——在保留Nav2负责定位与底层执行的前提下，应对先验地图不完整时的移动机器人导航挑战。 |
| [^40] | [Curvilinear search via constraint curvature](https://arxiv.org/abs/2612.29158) | 该论文提出 3C-Search 框架，利用约束曲率在环境空间中构造二次搜索曲线，避免回溯过程中反复投影或回缩的高昂开销，仅需校正被接受的点，并证明了算法的终止性与聚点的稳定性。 |
| [^41] | [Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention](https://arxiv.org/abs/2612.29156) | 该论文提出门控增量超连接（GDHC），在现有读/写映射基础上通过结合全局衰减与写入对齐擦除来增加显式的状态保留控制，解决了残差混合无法衰减流平均分量的问题。 |
| [^42] | [Growing in the Right Coordinates: Schur-Gated Function-Preserving Network Expansion](https://arxiv.org/abs/2612.29153) | 提出 Sketch-Schur-OST 方法，通过单一条件 Schur 度量与完整的 SPD 架构门控，将新增方向的表示互补性与优化坐标条件化统一起来，实现不改变原有预测的函数保持网络扩展。 |
| [^43] | [EMCoP: Efficient Multi-Task Cooperative Perception](https://arxiv.org/abs/2612.29142) | 提出EMCoP，一种高效的多任务协作感知方法，通过利用检测、分割等不同感知任务之间信息的重叠性来消除冗余的特征共享，从而在支持路径规划等安全关键决策的同时大幅降低共享带宽的压力。 |
| [^44] | [MirageBench: When Does Lagged Causal Discovery Survive Latent Confounding?](https://arxiv.org/abs/2612.29138) | 本文提出了MirageBench基准数据集和POLE评估协议，通过在不同混淆强度下保留滞后边真实标签，并从配对排序、工作点、滞后定位和误差控制四个维度分离评估，系统性地考察了潜在混淆对多变量时间序列滞后因果发现方法可靠性的影响。 |
| [^45] | [Iditarod: What Makes a Good Distributed Trace Representation?](https://arxiv.org/abs/2612.29133) | 该论文提出了Iditarod——首个基于真实世界数据的分布式追踪表示学习多任务基准，结合Datadog 318万条追踪语料和Uber数据子集，通过四个任务从单条追踪属性保留与下游应用效能两个维度系统评估追踪表示的质量。 |
| [^46] | [Beyond Training in Human Activity Recognition: Weight-Space Programming with LLMs](https://arxiv.org/abs/2612.29121) | 本文首次实证研究了让大语言模型直接“编写”零初始化一维CNN权重的权重空间编程方法在可穿戴人体活动识别中的效果，发现随着可用信息从领域知识、评估反馈到少量标注样本逐步增加，Claude Opus的准确率可从41.5%提升至79%-81%，但仍不及传统监督训练。 |
| [^47] | [Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback](https://arxiv.org/abs/2612.29096) | 论文提出用“有效约束计数”来衡量RLVR中测试套件的真实区分能力，发现大量测试实际表达同一约束（约四分之三的通过部分测试的程序会通过全部测试），并证明通过选择能最大化约束多样性的测试子集来计算奖励，可更有效地训练代码生成策略。 |
| [^48] | [Mosaic: Improving Out-of-Distribution Detection in Vision Transformers with Patch Representations](https://arxiv.org/abs/2612.29092) | Mosaic是一种无需修改预训练骨干网络的后处理OOD检测方法，通过将块标记表示聚合为图像描述符并组合全局与块特征空间中的马氏距离，持续提升视觉Transformer的分布外检测性能。 |
| [^49] | [Transfer Learning of a Neural Ship Hydrodynamics Surrogate across Vessel Families](https://arxiv.org/abs/2612.29083) | 本研究通过在游艇与挖泥船之间双向迁移ShipNet神经水动力学代理模型，比较了完全微调、冻结编码器头部适配与LoRA等策略，证明迁移学习可大幅降低为新型船舶构建代理模型所需的昂贵仿真成本，且最佳迁移策略取决于所预测的物理量。 |
| [^50] | [How Much Can Loops Replace Parameters? Sharp Parameter-Computation Frontiers for Looped Neural Networks](https://arxiv.org/abs/2612.29078) | 该论文为循环 ReLU 网络建立了尖锐的参数-计算理论边界，证明 $J$ 个存储模块配合 $T$ 次调用可达到 $(JT)^{-1/d}$ 阶的最优最坏情形一致误差，表明只要保持乘积 $JT$ 固定，更少的参数模块可以被成比例更多的循环调用精确补偿而不损失逼近阶。 |
| [^51] | [Stability of deep test-time-training memories: divergence and silent collapse](https://arxiv.org/abs/2612.29065) | 该论文首次研究了本身作为深度网络的测试时训练记忆的稳定性，在两个独立实现上揭示了其两种失效模式——由内部损失曲率随权重增长而引发的学习发散，以及静默坍缩。 |
| [^52] | [Stepwise Refinement and Label-Free Error Ranking for Kohn-Sham Hamiltonians](https://arxiv.org/abs/2612.29050) | 提出了 HIVE 等变哈密顿量预测模型，通过迭代 rollout 的逐步估计取平均得到最终哈密顿量，并利用这些估计的离散度作为无标签误差评分，从而识别出需要重新进行 DFT 计算的不可靠预测。 |
| [^53] | [DirectAct: Action Experts Can Just Predict the Action Chunk without Denoising](https://arxiv.org/abs/2612.29037) | DirectAct提出了一种确定性方法，通过将动作内容嵌入置零并利用机器人演示直接监督完整动作块，使动作专家无需迭代去噪即可单次前向传播预测动作块，在保持控制性能的同时大幅降低计算成本。 |
| [^54] | [Usersonas: How Language Models Hold and Use Information About the User](https://arxiv.org/abs/2612.29034) | 该研究在开放权重语言模型中追踪用户信息从输入到回复的流动，发现模型对用户的显式描述与实际对待方式可能不一致——当系统提示信息与模型推断信息冲突时，模型的回答和回复会各自遵循不同的信息来源。 |
| [^55] | [HyperBeam: Codebook-based beamforming for NextG networks](https://arxiv.org/abs/2612.29033) | 提出了基于超维计算（HDC）的HyperBeam码本波束赋形框架，在准确率接近最强深度学习基线的同时，显著降低延迟、内存和推理能耗，更适合边缘和星载平台的部署。 |
| [^56] | [What Does Logit Distillation Preserve in Pre-Trained Class-Incremental Learning?](https://arxiv.org/abs/2612.29026) | 本文研究了类增量学习中Logit蒸馏因掩码而省略的约束的作用，证明丢弃未观察类别的蒸馏坐标并非无害简化：移除它们虽有利于新类学习，但对最终准确率的影响随训练设置而逆转，且残余损失主要源于跨任务判别能力的下降。 |
| [^57] | [MultiProjHD: Projection-Aligned Unsupervised HDC Ensembles for Efficient Edge Inference](https://arxiv.org/abs/2612.29011) | MultiProjHD通过自助采样、学习器特定随机投影和投影对齐构建无监督超维计算集成，在五个数据集上将聚类准确率最多提升8%、保留质心数量最多减少7.7倍，实现无需保留完整集成的高效单模型边缘推理。 |
| [^58] | [Feature-Based Transfer Learning via Dependence-Adjusted False Negative Control](https://arxiv.org/abs/2612.29006) | 该论文提出了一个仅依赖源域汇总统计量的特征迁移学习框架，通过依赖调整的假阴性控制实现预测变量降维，并建立了岭回归与无岭回归下的预测理论，指出目标信号保留与模型维度缩减是决定迁移预测收益的关键因素。 |
| [^59] | [Molecularizing Modern AI Models](https://arxiv.org/abs/2612.28996) | 本文提出“分子化”这一学习与编译变换方法，可将预训练神经网络（如Qwen3-0.6B/1.7B/4B）转化为能在CRN/DSD/DNA上自主执行的资源感知分子程序，并在27个模型-预算工作点上实现了零选择器遗憾。 |
| [^60] | [Near-optimal PAC Learning for Low-rank MDPs](https://arxiv.org/abs/2612.28975) | 该论文提出了一种不确定性标记算法，仅使用最大似然估计预言机和多项式额外计算，即可在时齐与非时齐低秩马尔可夫决策过程中实现近最优样本复杂度的PAC学习。 |
| [^61] | [FedHVLN: Bridging Heterogeneous Models for Federated Vision-Language Navigation](https://arxiv.org/abs/2612.28974) | FedHVLN通过仅共享兼容的语言侧模块而保留各客户端异构的导航器，解决了联邦视觉-语言导航中模型参数形状不匹配的问题，并在R2R验证集上取得了64.45%的SR和61.69%的SPL。 |
| [^62] | [Face inversion effects in a vision--language model](https://arxiv.org/abs/2612.28966) | 通用视觉-语言模型PaliGemma-3B在没有任何内置面孔偏好的情况下，表现出与人类相似的面孔倒置效应，且该效应在Mooney面孔上最为显著。 |
| [^63] | [Faster, lighter, better: compressed earth observation foundation models](https://arxiv.org/abs/2612.28965) | 提出了NewOrder框架，通过输出敏感评分、渐进式剪枝和代表性校准，在约50%编码器压缩率下对地球观测基础模型进行剪枝，并在绝大多数任务设置中优于其他剪枝方法。 |
| [^64] | [Operationalizing a Geospatial Foundation Model: Principles, Framework, Readiness Profile, Failure Modes, and Future Directions](https://arxiv.org/abs/2612.28957) | 本文提出一个系统化框架来评估地理空间基础模型部署后的运行行为，指出其运行表现主要由预处理、后处理、服务基础设施与治理接口等模型周边系统决定，而非模型本身，并给出就绪度画像、失效模式分析与开源实现。 |
| [^65] | [Forecasting a Gannon: Does a Time-Series Foundation Model Know a Superstorm When It Sees One?](https://arxiv.org/abs/2612.28912) | 本文首次系统评估了时间序列基础模型（TimesFM 3.0/2.5）在零样本条件下能否为罕见极端地磁暴（以2024年5月Gannon风暴为主）的恢复阶段生成有用的168小时情景预测，并与统计基线方法进行了对比检验。 |
| [^66] | [GCFSim: Learning Goal-Conditioned Functional Similarity for Mobile GUI Navigation](https://arxiv.org/abs/2612.28910) | 该论文提出 GCFSim，将移动 GUI 导航中的应用记忆检索形式化为目标条件图定位，通过学习目标条件下的功能相似性（而非单纯的视觉相似性或目标进度）来检索最能引导智能体下一步决策的已探索状态，从而在不增加推理延迟的情况下将 GUI 智能体适配到特定应用。 |
| [^67] | [How Flexible Is Mixture-of-Experts Routing? Feasibility, Complexity, and Empirical Limits](https://arxiv.org/abs/2612.28906) | 该论文从理论与实证两方面刻画了在不改变模型输出前提下 MoE 专家路由的可修改自由度：为因子化路由给出精确可行性判定与多项式时间调度，将耦合路由划分为可解与 NP 难情形并给出带最坏情况保证的确定性舍入算法，同时证明了改善负载均衡所必需的每 GPU 专家副本数的显存下界。 |
| [^68] | [Overcoming Replay in Online Continual Self-Supervised Learning via Multi-Patch Representations](https://arxiv.org/abs/2612.28898) | 提出了一种无需重放样本的持续多补丁插件 CMP，通过从单个样本生成多个补丁并在共享特征空间中拉近其表示，有效缓解在线持续自监督学习中的灾难性遗忘，性能超越基于重放的方法。 |
| [^69] | [Plan Globally, Act Locally: Adaptive Segment Forecasting for Long-Horizon Human Mobility](https://arxiv.org/abs/2612.28895) | 提出PlanCAD框架，通过LLM骨干网络编码历史轨迹并生成每日计划令牌以捕捉长时程结构，结合评判器自适应选择执行时段并进行分段级生成，实现无需误差累积的多天长时程人类移动性预测。 |
| [^70] | [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884) | SieveTok提出一种无状态、逐位精确的GPU分词器，利用“超90%正则切分片段可单次查表直接命中词表”与“跳过合并操作”两项观察，在不改变token ID的前提下同时满足批量吞吐与在线低延迟需求。 |
| [^71] | [Decoding the Living Organism: A Deep Learning Digital Twin for Plant Stress Forecasting](https://arxiv.org/abs/2612.28875) | 本文构建了一个内嵌深度学习核心的数字孪生框架，通过自编码器、生理胁迫指数和Transformer三个模块，基于非侵入式多传感观测实现植物多种胁迫的检测与预测。 |
| [^72] | [Learning Self-Explainable Edge Representations via Compositional Geometry](https://arxiv.org/abs/2612.28869) | 该论文提出了一种组合图模型，将节点表示为潜在原型上的单纯形值组合，通过边通道机制生成可解释的边表示，从而提升链接预测的可解释性与效果。 |
| [^73] | [Aligning and Folding: What Networks Do Before They Learn](https://arxiv.org/abs/2612.28867) | 该论文提出将所有神经网络架构统一为“对齐”与“折叠”两种基本过程的交替——卷积网络、Transformer 和 Mamba 等状态空间模型均是其子族——使研究者无需训练即可判断某架构能否在给定预算内实现任务，并指导架构家族中的选型。 |
| [^74] | [Approximation Theory for Transformers](https://arxiv.org/abs/2612.28866) | 该论文建立了首个与经典神经网络逼近理论相媲美的位置变换器全面逼近理论，通过精确实现定理和迁移原理证明了变换器的万能逼近性及最优逼近速率。 |
| [^75] | [APEX: Accuracy Projection from Verifier-Labeled Experience for Offline RLVR](https://arxiv.org/abs/2612.28864) | 论文提出APEX方法，将离线RLVR的策略目标识别为准确率最优的参考投影，并将其表述为伯努利密度比问题，利用正确响应支持投影策略、错误响应剔除参考分布中的低质量部分。 |
| [^76] | [Decoupled in Time, Aligned in Space: Geometric Alignment for Temporally Heterogeneous Federated Continual Learning](https://arxiv.org/abs/2612.28849) | 该论文针对联邦持续学习中因客户端任务进展速率不同而产生的时间异构性问题，提出TARDIS方法，通过随知识扩展逐步构建全局等角紧框架（ETF）作为共享几何锚点，在异构客户端状态间保持表示一致性并抑制知识漂移。 |
| [^77] | [Kwen: From Post-Trained Qwen to Fixed-State Recurrence](https://arxiv.org/abs/2612.28848) | 该论文提出Kwen，通过将后训练的Qwen3.5教师模型转换为完全循环架构（用普通KDA替换GDN层、用循环状态容量翻倍的ES-KDA替换全注意力层），并借助教师参数迁移与监督微调，在保持固定大小循环状态的同时实现全注意力能力的恢复。 |
| [^78] | [The Evolution of Foundation Models for Power Systems: From Cross-Domain Foundation Models to Grid-Native Intelligence](https://arxiv.org/abs/2612.28845) | 本综述系统梳理了基础模型在电力系统领域从跨领域学习到电网原生智能的发展脉络，建立了技术基础框架，并将电力与能源领域相关研究归纳为五大类别。 |
| [^79] | [Checkpoint accuracy is insufficient for deployable AI virtual sensing](https://arxiv.org/abs/2612.28839) | 该论文的核心贡献是通过在边缘设备上的系统性实验证明仅凭检查点精度无法保证AI虚拟传感器的可部署性——精度、后端与运行时配置会导致能耗和延迟产生数倍差异，并提出一种精确的实值傅里叶重构方法，在保留学习映射的同时将执行速度提升1.23倍。 |
| [^80] | [Optimal continual learning, revisited: a machine-checked audit of Optimal Continual Learning has Perfect Memory and is NP-hard, and what it means in practice](https://arxiv.org/abs/2612.28835) | 该研究用Lean 4机器校验了ICML 2020论文“最优持续学习具有完美记忆且为NP难”的全部证明，发现其困难性结果在原定义下空洞平凡、记忆结果可被反例推翻，并在弱最优性修正下证明这两个结论仅对布尔子句类等高表达力任务成立、对区间等结构化任务类不成立。 |
| [^81] | [Geometric Decomposition of Reasoning Logic in Latent Spaces](https://arxiv.org/abs/2612.28819) | 该论文基于紧凑奇异值分解，将潜在思维链的推理空间几何分解为主方向（对应核心逻辑形式）与正交子空间（对应语义过渡逻辑），从全局几何视角揭示了潜在推理逻辑的结构。 |
| [^82] | [Denoising L\'evy Scores for Generative Modeling](https://arxiv.org/abs/2612.28815) | 该论文提出高斯–莱维分数模型与去噪莱维分数匹配方法，仅在采样阶段引入依赖莱维分数的朗之万校正器来实现长程跳跃，在固定函数评估预算下将多峰和重尾分布上的W₁误差最高降低9.4倍。 |
| [^83] | [Discovering internal states for multi-scale constitutive modelling of granular materials](https://arxiv.org/abs/2612.28812) | 提出GraCoLE框架，融合图神经网络、符号回归与连续介质热力学，从颗粒接触图中自动发现低维内部状态变量、其演化规律及显式自由能函数，实现颗粒材料的跨尺度本构建模，且仅需宏观测量即可完成标定。 |
| [^84] | [Flow-Lag: Sensitivity-Aware Primal-Dual Optimization for Safe Flow Policies](https://arxiv.org/abs/2612.28806) | 该论文提出Flow-Lag方法，通过敏感性感知的原始-对偶优化，解决流策略优化中代理目标与端点策略不匹配所导致的安全约束校正失效问题。 |
| [^85] | [SpikeWAM: Spiking World-Action Model for Efficient Closed-Loop Planning](https://arxiv.org/abs/2612.28804) | 提出了脉冲世界-动作模型SpikeWAM，通过耦合的脉冲前向-逆向架构与脉冲群体搜索机制，在严格计算预算下实现高效的闭环目标到达规划。 |
| [^86] | [Beyond Fixed Rubrics: An LLM-Written Per-Problem Verifier for Math Diagrams](https://arxiv.org/abs/2612.28801) | 该论文提出让LLM逐题编写数学图形的验证属性与检查代码，并只在代码与LLM双重确认违规时才拒绝图形，从而突破以往固定评分标准在大规模验证数学图形正确性上的局限。 |
| [^87] | [Black-Box Parameter Recovery of Multilayer Transformers in FP16: Attack on Pythia-14M](https://arxiv.org/abs/2612.28787) | 该论文首次实现了在原生FP16推理条件下对多层Transformer的端到端黑盒参数提取，通过零载波探测、不对称尺度探测和GELU奇偶分解等创新技术，成功恢复了Pythia-14M模型的层级结构、全部注意力头分配以及94.89%的前馈神经元参数。 |
| [^88] | [Optimization subject to Approachability](https://arxiv.org/abs/2612.28776) | 该论文提出了“受可达性约束的优化”这一新问题，通过将在线学习与标量零和博弈相结合，在无需预知最优可达水平的情况下实现渐近最优性，并针对无约束和带约束的光滑目标分别给出了 $O((\log T)/T)$ 与 $O(\sqrt{\log(T)/T})$ 的近乎最优的界，从而将Blackwell的经典集合可达性理论重构为优化框架。 |
| [^89] | [MosaicPFN: Behavioral Operator Tables for Agent World Modeling](https://arxiv.org/abs/2612.28765) | 提出MosaicPFN——一个在合成交互对象系统上预训练的先验数据拟合网络，可在单次前向传播中将局部规则表示为行为算子表并预测其缺失行，同时推断对象间的影响关系及各自遵循的规则，从而实现智能体世界建模。 |
| [^90] | [Order-Invariant Online Learning Forces an Exponential Family](https://arxiv.org/abs/2612.28764) | 该论文证明，在线自然梯度下降具有顺序不变性（学习结果与数据到达顺序无关）当且仅当模型为指数族且学习率按 1/(ν+d) 递减，此时更新等价于共轭贝叶斯更新。 |
| [^91] | [When Do Pathwise Policy Gradients Beat REINFORCE? Smoothing and Support in World Models and Simulators](https://arxiv.org/abs/2612.28750) | 该论文提出，在模型内计算策略梯度时，估计器的选择（一阶路径梯度 vs 零阶REINFORCE）并非关键，真正决定两者优劣的是目标函数的平滑方式与优化器的支撑位置这两个问题属性。 |
| [^92] | [Two-Stage Hidden-State Safety Monitoring for Masked Diffusion Language Models](https://arxiv.org/abs/2612.28745) | 该论文提出一种仅用自然提示训练、无需外部分类器的两阶段隐藏态安全监控方法：第一阶段在去噪前探测初始掩码位置以拦截明显越狱攻击，第二阶段在无掩码状态下于模型中上层监控合规性，从而有效防御掩码扩散语言模型面临的预填充锚点与掩码提示槽攻击。 |
| [^93] | [What Should Students of Machine Learning Still Learn?](https://arxiv.org/abs/2612.28743) | 论文通过对德国134所高校224门机器学习与人工智能导论课程的普查发现，现有课程极少训练学生评估结果、对比基线、设定分析目标等“判断力”，据此提出在AI智能体时代，教学应保持理解、缩减生产、重心转向“判断”。 |
| [^94] | [FastRebase: Online Low-Rank State Compression for Linear-Attention Decoding](https://arxiv.org/abs/2612.28739) | FastRebase 通过解耦秩分配与子空间追踪，利用感知衰减的离线校准和混合低秩表示，在线压缩线性注意力循环状态，无需在线 SVD 即可降低批量解码时的内存流量。 |
| [^95] | [A Foundation Model for Small-Molecule Annotation from Tandem Mass Spectra](https://arxiv.org/abs/2612.28738) | 该论文提出 MS2FM，首个将串联质谱注释中的谱图库检索、分子式预测、结构检索、结构生成和谱图预测等多种任务统一到单一 Transformer 基础模型中的方法，通过把谱图、分子式、分子指纹和分子结构表示为同一条 token 序列的对齐轨道，大幅提升了小分子注释性能。 |
| [^96] | [Certifying Segmentation Performance Gains Under Benchmark Reweighting](https://arxiv.org/abs/2612.28719) | 该论文揭示了基准重加权会使大量分割模型的性能排名发生逆转，并提出了一个可在不同权重比例下复用的验证界限，用于认证性能比较结论在重加权下是否保持不变。 |
| [^97] | [Mitigating Early-Turn Credit Failure in Agentic RL via Rollout-Free Reattribution](https://arxiv.org/abs/2612.28717) | 该论文从理论和实证上揭示了无评论家智能体强化学习方法中的早期轮次信用失败问题，并提出无滚动重新归因方法来缓解此问题，使关键早期动作获得可靠的学习信号。 |
| [^98] | [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716) | 提出TwinCore系统，通过将输出通道映射到AVX2通道来精确复现GPU Tensor Core的算术运算，实现CPU-GPU异构推理中冷专家计算的逐位一致，在显存受限的MoE模型服务中达到接近传统混合方案的吞吐量。 |
| [^99] | [Don't Drop the Weak Pairs: Alignment-Aware Distillation of Vision-Language Models](https://arxiv.org/abs/2612.28714) | 本文提出对齐感知蒸馏（AWD），一种利用教师模型图文相似度进行逐样本软门控的机制，在视觉-语言蒸馏中不再丢弃弱对齐样本对，而是让它们更多依赖教师监督信号，从而保留其蒸馏价值。 |
| [^100] | [DP-ZAO: Differentially Private Zeroth-Order Adaptive Optimization for Fine-Tuning LLMs](https://arxiv.org/abs/2612.28713) | 提出DP-ZAO方法，通过方差缩减的逐层梯度估计、私有多方向聚合和惰性精细化自适应矩更新三个组件提升差分隐私零阶优化的梯度估计精度，在相同隐私约束下实现了比已有DPZO方法更优的理论上界和模型效用。 |
| [^101] | [EnzymeForge: Enzyme Function Prediction Under Entry-Disjoint Evaluation](https://arxiv.org/abs/2612.28687) | 该论文提出按条目划分训练与测试集的MechSplit基准，揭示同源泄漏导致现有酶功能预测方法性能严重虚高（CLEAN准确率从0.951骤降至0.372），并介绍融合蛋白质语言模型嵌入、结构、辅因子与活性位点特征的多模态分类器EnzymeForge。 |
| [^102] | [FedLiMuon: Memory-Efficient and Communication-Efficient Federated Muon Algorithms](https://arxiv.org/abs/2612.28684) | 本文提出FedLiMuon算法，通过动量低秩压缩与双向压缩通信协议，同时大幅降低联邦Muon训练大模型时的状态内存占用和上下行通信开销。 |
| [^103] | [$M^3$-DETECT: Black-Box Auditing of Benchmark Contamination in Medical Multimodal Large Language Models](https://arxiv.org/abs/2612.28670) | 该论文提出了M³-DETECT，一个仅需模型生成响应、由内容恢复测量、跨提示一致性验证和图像-报告关联检验三层组成的黑盒审计框架，用于检测医学多模态大语言模型中的基准污染问题。 |
| [^104] | [Safe to Switch: Target-Covered Off-Policy Evaluation via Policy Replacement](https://arxiv.org/abs/2612.28655) | 该论文提出“替换策略线性可实现性”这一新条件，证明在此条件下仅需目标策略覆盖即可实现样本高效的离线策略评估，并通过安全部分修正记录回报的估计器达到了 $\widetilde{O}(C_e H^6 d/\varepsilon^2)$ 的样本复杂度。 |
| [^105] | [Music Emotion Recognition Using Interpretable MIDI Features: An Empirical Study of 6,000 XMIDI Files](https://arxiv.org/abs/2612.28653) | 该研究通过从约6000首乐曲中提取63个可解释的MIDI特征（涵盖统计、调性、和声、节奏、旋律与乐器信息）训练多种机器学习模型来区分11种音乐情感，其中LightGBM表现最佳（准确率44.6%），证明了基于可解释特征的音乐情感识别的可行性。 |
| [^106] | [Noise Robustness of Deep-Learning-Based Stress Concentration Factor Estimation from Weld Bead Point Clouds](https://arxiv.org/abs/2612.28650) | 本研究通过噪声增强训练（每个样本的噪声水平从U[0, 0.2]毫米均匀分布中随机抽取），使基于PointNet的焊缝应力集中系数预测模型在智能手机3D扫描的测量噪声下保持有效，将原本崩溃的模型性能恢复至R² = 0.858/0.726/0.543。 |
| [^107] | [TRACE: Temporal Relevance Attribution for Clinical Explanations](https://arxiv.org/abs/2612.28628) | TRACE通过架构与归因的协同设计，使ICU风险预测模型在达到顶级预测性能的同时，仅需一次反向传播即可将预测精确分解为逐变量、逐时间步的贡献，解决了可解释性与计算成本之间的两难权衡。 |
| [^108] | [Tangent Geometry Structures Fine-Tuning Forgetting](https://arxiv.org/abs/2612.28623) | 论文发现微调遗忘在模型切空间中具有结构化几何——旧任务输出的漂移通过跨任务切核精确分解并集中于旧任务核的主特征方向，因此可在微调开始前通过一次切空间几何评估来预测哪些能力最可能退化。 |
| [^109] | [AdaRelate: Learning to Acquire Multiscale Evidence for EEG Emotion Recognition](https://arxiv.org/abs/2612.28615) | 提出AdaRelate方法，将脑电情绪识别建模为以可靠性为锚点的顺序式分层证据获取过程，由图约束的actor-critic自适应选择区域、通道或关系尺度的共享专家证据并逐步累积，在四个数据集上超越了现有实例自适应图方法。 |
| [^110] | [Budget-Aware State Criticality via Optimal Interventions under Decaying Agency](https://arxiv.org/abs/2612.28610) | 提出CODA框架，将状态关键性定义为智能体在干预能力逐步衰减的预算约束下对回退策略进行最优干预的决策，证明了该问题可分解为级联耦合的最优停止问题，并给出了关键状态存在当且仅当回退策略次优的结论。 |
| [^111] | [How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory](https://arxiv.org/abs/2612.28608) | 该研究通过对KV缓存、循环状态和卷积窗口分别进行干预，系统揭示了混合语言模型中softmax注意力负责精确事实检索、线性注意力循环状态承载全局上下文信息的记忆分工机制。 |
| [^112] | [When Is Accuracy Enough? Verifiers as Replacements versus Verifiers as Tests under Correlated AI Experts](https://arxiv.org/abs/2612.28564) | 该论文证明验证器的评估标准取决于其输出的使用方式——作为不一致时的替代答案时仅考虑状态条件期望损失即可，而作为触发弃权或升级的测试时则必须衡量其对初始系统错误的敏感度和误报率，并据此提出共享可检测性模型以在错误罕见时估计这些特征。 |
| [^113] | [Let It Go: Reliable Online Evolution of System Policies with Humans Out of the Loop](https://arxiv.org/abs/2612.28558) | 该论文提出ELSA，一个无需人工参与的LLM系统策略在线演化运行时，通过Lean 4形式化验证的决策检查器、WebAssembly沙箱隔离以及默认策略回退机制，将可靠性保障从审查易变的策略代码简化为验证每个决策是否符合固定机制规则。 |
| [^114] | [Thermodynamic Screening of Pharmaceutical Routes for Strongly Exothermic Steps Using Machine Learning](https://arxiv.org/abs/2612.28550) | 该研究结合机器学习分子性质与制表数据估算气相反应焓和溶剂蒸发能，通过不确定度传播量化判定可靠性，在43个NIST参考反应中正确判定22个反应方向（包括17个强放热反应中的16个），为药物合成路线强放热步骤提供了早期热力学筛选工具。 |
| [^115] | [Uncertainty-Aware Deep Kernel Gaussian Process Estimation for Proximal Policy Optimisation Control in Mixed Autonomy Traffic Systems](https://arxiv.org/abs/2612.28538) | 本文提出一种利用深度核学习（DKL）训练概率先验来处理混合自动驾驶交通系统中数据缺失不确定性，并将预测结果融入PPO策略学习的方法，仿真结果显示该方法保留了约98%的累积奖励性能。 |
| [^116] | [Copying Verbatim Is Not Trivial: Token Misalignment in Substring-Constrained Decoding](https://arxiv.org/abs/2612.28536) | 该论文提出在线性时间内将输入的字节级后缀自动机编译为词元转移，解决了子字符串约束解码中因复制文本与输入分词不一致而导致合法输出被阻断的问题，并将其扩展到仅约束模型标记片段的自由形式生成。 |
| [^117] | [Injecting Flashback-Style Spatio-Temporal Signals into Self-Attention for POI Recommendation](https://arxiv.org/abs/2612.28530) | 该论文提出STARec模型，其核心的时空注意力模块（STAttention）将Flashback风格的时间周期性、时间衰减与空间距离衰减信号注入自注意力机制，在保持并行计算的同时增强POI推荐的时空建模能力。 |
| [^118] | [A$^2$-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models](https://arxiv.org/abs/2612.28528) | 提出A$^2$-JEPA框架，通过动作激励（在数据收集时扰动专家指令以暴露动作后果）与基于逆动力学的动作推断相结合，使JEPA世界模型从学习“状态延续”转向学习“动作后果”，从而提升其在专家轨迹之外目标上的泛化能力。 |
| [^119] | [CoWM: Budget-Adaptive Latent Planning with Action-Coherent World Model](https://arxiv.org/abs/2612.28519) | 提出了轻量级动作一致性世界模型CoWM，通过在共享扩散变换器中联合生成动作与预测潜在未来，以并行评估取代昂贵的在线MPC优化，从而实现可适应不同计算预算的高效视觉规划。 |
| [^120] | [When Can Randomization and Time Forecasts Help Exact Model Comparison?](https://arxiv.org/abs/2612.28508) | 该论文给出了精确模型比较中随机化与时间预测何时有效的完整判据——当“两购变三购”变化的连续游程有界时一致改进方可实现，并证明MCC与二元宏F1的最坏比率精确为13/7与2，贪心分批策略在实际比较中将请求量从1,747降至591。 |
| [^121] | [One prediction, many explanations: evolutionary multi-objective evidence search over discourse units for suicide-risk detection](https://arxiv.org/abs/2612.28504) | 该论文将自杀风险检测的证据提取创新性地形式化为对基本话语单元的三目标进化搜索（同时最小化证据不足性、不可理解性和证据大小），并利用短帖子的精确帕累托前沿作为基准真值来公平评估各类解释方法。 |
| [^122] | [Label-Efficient Driver Behavior Assessment through Self-Supervised Multiscale Learning from Smartphone Inertial Signals](https://arxiv.org/abs/2612.28500) | 提出一种两阶段自监督框架，先用 Transformer 预测智能手机惯性信号掩码片段的多尺度小波系数进行预训练，再适配到少量专家评分行程上，从而在极少人工标注下实现驾驶行为评估。 |
| [^123] | [Filter, Learn, Anchor: Verified Transition Amplification for Recursive Synthetic Data](https://arxiv.org/abs/2612.28498) | 论文提出“经验证转移放大”这一建设性方法——通过学习转移模型逐步扩展状态并由符号规则引擎认证每一步，在递归合成数据训练中实现1.01的覆盖率保留（远优于仅用减法门控的0.64），同时揭示了对生成器自身输出进行放大时会因时间漂移导致覆盖率骤降至0.37这一验证机制无法察觉的隐蔽失败模式。 |
| [^124] | [Multivariate ScoringBench: Benchmarking Multivariate Joint Distributional Regression](https://arxiv.org/abs/2612.28489) | 该论文提出了首个针对多元联合分布回归的基准Multivariate ScoringBench，采用能量得分、变异函数得分等多元评分规则捕捉单变量评分规则无法检测的目标间条件依赖关系，并提供封装器将单变量表格基础模型转化为联合分布预测器。 |
| [^125] | [DUET: Dual-Axis View Differentiation for Deep Graph Clustering (Full Paper)](https://arxiv.org/abs/2612.28483) | 提出DUET双轴对比图聚类方法，通过沿属性和拓扑两个轴差异化视图以避免视图同质化问题，并揭示了聚类引导监督并非总是有益的“极性延迟现象”（PLP）。 |
| [^126] | [Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2612.28478) | 提出Merge-Guided MOPD方法，将专家权重仅合并一次用于初始化学生模型并作为在线参考，解决了多教师在线策略蒸馏中收敛缓慢和专家性能恢复不完全的双重挑战。 |
| [^127] | [The Price of Missing Labels under Routed Binary Readout](https://arxiv.org/abs/2612.28473) | 该论文研究了路由二进制读出系统中缺失标签的代价，证明了路由权重与列均值之比存在临界阈值七：低于七时存在统一标签预算，等于七时首个比特可能需要线性次数的购买，高于七时即使免费标签也无法合成所需比特。 |
| [^128] | [Probabilistic Estimation of Vehicle Speed for Autonomous Vehicles using Deep Kernel Learning](https://arxiv.org/abs/2612.28453) | 本文提出了一种基于深度核学习（将高斯过程回归与深度神经网络相结合）的概率性车速估计方法，可在自动驾驶交通仿真场景中有效估算车辆速度。 |
| [^129] | [Operator representations of maximal-update limits for neural networks and pathwise continuous couplings with uniform error bounds on compacta](https://arxiv.org/abs/2612.28452) | 该论文通过为隐藏边每个方向构造独立高斯映射与传输算子，建立了μP参数化下神经网络无限宽度激活场的算子表示，并证明了在整个输入域上具有C^1/连续路径且在紧集上误差一致有界的有限宽度耦合。 |
| [^130] | [Checking the Statistics Before the Sum: A Statistics-Aware Fault Check for One-Shot Federated Ridge Classification](https://arxiv.org/abs/2612.28445) | 本文提出一种统计感知的故障检查机制，在单轮联邦岭分类的统计量求和之前，通过矩阵可行性检验、与其他客户端统计量的相似性比较以及联合一致性校验，对客户端进行满权重保留、降权或附带原因的拒绝，从而在没有后续训练轮次的情况下防御故障客户端的破坏。 |
| [^131] | [Optimal Acceleration from Arbitrary First-Order Histories](https://arxiv.org/abs/2612.28443) | 该论文提出用单一二阶锥规划从任意一阶历史信息（精确函数值与梯度）中计算历史参数并初始化加速方法，证明了当未探索维度超过剩余oracle调用次数时该最坏情况界不可改进，从而为外部获取的优化记录建立了等预算最优基准。 |
| [^132] | [Data centres on the distribution grid underuse their connection capacity](https://arxiv.org/abs/2612.28439) | 通过分析英格兰76个数据中心三年的逐小时用电数据，研究发现数据中心平均峰值仅为合同接入容量的41%、实际用电不足四分之一，且需求高度可预测，提示电网规划者应充分利用这些闲置容量并采用非固定接入协议。 |
| [^133] | [GFM-UIB: Unlearning for Graph Foundation Models via Information Bottleneck](https://arxiv.org/abs/2612.28435) | 提出GFM-UIB框架，利用遗忘信息瓶颈目标最小化被删数据与模型表示间的互信息以实现可证明的遗忘，同时保留图基础模型在保留集上的效用。 |
| [^134] | [Controlling Generative Sampling to Reduce Early-Horizon Regret in Bandits](https://arxiv.org/abs/2612.28430) | 提出了ARC-GO策略，通过在线反馈自适应控制生成式采样的区域，在全局探索与已观察奖励区域的定向生成之间取得平衡，有效降低了大离散动作空间多臂老虎机问题的早期累积遗憾。 |
| [^135] | [Counterfactual Value-Guided Adversarial Training in Self-Play for Robust Autonomous Driving](https://arxiv.org/abs/2612.28405) | 提出CoVa方法，通过奖励对抗对手造成主角预测回报的归因下降（而非实际碰撞）来引导对抗训练，从而在自博弈中学习到既不过度合作也不过度保守的鲁棒自动驾驶策略。 |
| [^136] | [MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing](https://arxiv.org/abs/2612.28402) | 提出MARINER数据混合模型，将重复数据的影响分解为趋于饱和的收益与随重复增长的危害，从而能够捕捉多轮训练中任务损失先降后升的非单调效应。 |
| [^137] | [Energy-Calibrated Task-Oriented Communication for Cooperative Multi-UAV Edge Inference](https://arxiv.org/abs/2612.28386) | 提出ECSC-MUAV框架，通过能量校准模块在共享特征空间中实现语义对齐，从而在低信噪比和受限带宽条件下提升多无人机系统协作边缘推理的可靠性。 |
| [^138] | [A Benchmark for Compact Aerial Face Recognition Across Acquisition Days](https://arxiv.org/abs/2612.28378) | 该论文提出了一个跨采集天的小型无人机人脸识别基准，在P-DESTRE上以固定的训练、校准和测试集评估了约25万参数的小型模型（ZACH-Linear和MobileFaceNet）的跨天人脸识别性能，并验证了识别阈值向DroneFace数据集的迁移效果。 |
| [^139] | [AdaWhiten: Adaptive Factor Selection for Low-Rank MoE Compression](https://arxiv.org/abs/2612.28368) | 提出免训练插件AdaWhiten，通过估计教师-学生KL散度变化，在低秩MoE压缩中自适应选择白化或未白化因子，在不增加参数预算的前提下提升压缩后模型的性能。 |
| [^140] | [An Independent Single-Protocol Evaluation of the Bilge Turkish-First Open Models](https://arxiv.org/abs/2612.28365) | 本文以独立且统一的评测协议对Bilge土耳其语优先开源模型进行了系统评估，结果表明其9B基座模型在土耳其语语法和常识基准上表现领先，且土耳其语分词效率显著优于同类开放模型。 |
| [^141] | [Differential-Inclusion-Robust Control Barrier Functions for Safe Control with On-the-Fly Learning](https://arxiv.org/abs/2612.28358) | 该论文提出微分包含鲁棒控制障碍函数（DIR-CBF），在系统动力学未知、仅知Lipschitz常数局部界的条件下，通过在线学习的区间值微分包含构建安全滤波器，为非线性控制仿射系统提供随数据积累不断改进的安全性保证。 |
| [^142] | [PeekTok: Pre-Encoder Nested Tokenization for High-Resolution Transformers](https://arxiv.org/abs/2612.28346) | PeekTok提出一种编码器前嵌套分词方法，通过无参数规则将细瓦片逐标记叠加到保留的粗父块上，避免了四叉树的空兄弟开销，突破高分辨率Transformer的预填充速度与内存瓶颈，在2D-3D中容纳3至7倍更多的稀疏目标。 |
| [^143] | [FaithKV: Diagnosing and Mitigating Faithfulness Collapse in Heterogeneous KV-Cache Collaboration](https://arxiv.org/abs/2612.28330) | 提出FaithKV框架，首次诊断出跨模型KV缓存协作在噪声历史中会退化为内容不敏感软提示的“忠实性崩塌”现象，并恢复冻结异构设备-边缘LLM之间忠实、内容依赖的KV协作。 |
| [^144] | [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329) | 该论文提出“提前归约”技术，在CPU专家计算的同时先对GPU部分结果执行全归约，再让GPU等待并累加由主机直接写入显存的CPU输出，从而在不改变层功能的前提下将MoE混合推理中的全归约通信与CPU计算重叠，加速多GPU张量并行的小批量解码。 |
| [^145] | [Bias and Fairness Analysis of FAERS Conforming to Mehrabi et al. Framework: Evidence from Notable Pharmacovigilance Case Studies](https://arxiv.org/abs/2612.28322) | 本研究首次基于Mehrabi等人的偏差框架对FAERS的偏差与公平性问题进行全生命周期系统分析，并通过AVANDIA等五个著名药物警戒案例评估了这些偏差对不良反应信号检测的实际影响。 |
| [^146] | [Where Does the Alignment Lie? What Language Models and Reading Brains Actually Share](https://arxiv.org/abs/2612.28320) | 该研究发现语言模型与阅读脑电之间的“对齐”在很大程度上可以由一个不含任何语言信息的位置与词率基线解释，表明预测成功并不能证明模型与人类大脑以相似的方式处理语言。 |
| [^147] | [Nambu World Model with Volume Preservation](https://arxiv.org/abs/2612.28314) | 提出一种显式引入多个不变量的南布尔世界模型（NWM），通过保体积的Strang分裂格式在每一步预测中精确保持潜在体积，从而提升长时域预测精度、稳定潜在体积演化并防止潜在体积坍缩。 |
| [^148] | [VDRA: Value Dispersion-Guided Rollout Allocation for Segment-level Policy Optimization](https://arxiv.org/abs/2612.28305) | VDRA提出了一种价值离散度引导的推演分配框架，通过在状态扩展前估计子价值离散度并据此动态重新分配固定的蒙特卡洛推演预算，在保留基于验证器的价值估计的同时显著提升了段级RLVR的训练效率。 |
| [^149] | [TSpot: A Simple Ensemble Sets the One-Frame State of the Art in Tennis Event Spotting](https://arxiv.org/abs/2612.28294) | TSpot通过集成五个RegNet-Y定位器并结合严格的统计验证，在E2E-Spot网球基准上以97.30 mAP@1创下单帧事件定位的最高准确率，并证明其显著优于现有模型。 |
| [^150] | [Training at the Capability Frontier: Self-Improving Search Agents via Policy-Guided Task Synthesis](https://arxiv.org/abs/2612.28290) | 本文提出 Cirrus-Search-35B，利用智能体自身的搜索结果引导合成始终处于其能力前沿的训练问题，并借助覆盖 6.45 亿文档的本地近似网络搜索环境，以低成本实现搜索智能体的自我改进训练。 |
| [^151] | [Demystifying Black-box Models with Symbolic Metamodels](https://arxiv.org/abs/2612.28269) | 本文提出符号元建模框架，利用Meijer G函数将黑箱机器学习模型转换为以简洁符号表达式表示、人类可理解的白盒函数，从而实现模型预测的可解释性。 |
| [^152] | [Act, Observe, Evolve: Dynamics-Grounded Real2Sim2Real for Adaptive Deformable Manipulation](https://arxiv.org/abs/2612.28265) | 提出了动力学驱动的Real2Sim2Real框架AOE，让AI智能体通过真实物理实验检验并精化仿真模型，使世界模型与操作策略协同演化，实现机器人对可变形物体的自适应操作。 |
| [^153] | [Benchmarking design-of-experiments guidance in physics-grounded engineering simulations](https://arxiv.org/abs/2612.28262) | 该论文提出DOE-Benchmark基准测试，在六个工程领域的34个物理仿真器上评估实验设计指导的有效性，发现解析测试函数得出的方法排名能较好迁移到工程仿真场景（Spearman相关系数0.914），但仿真预算的充分性在不同响应特征间存在显著差异。 |
| [^154] | [Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents](https://arxiv.org/abs/2612.28253) | 该论文针对多轮全切片诊断智能体，发现特权教师在策略蒸馏中存在“执行鸿沟”——教师目标超出了学生的可执行范围从而抵消蒸馏收益，并提出可执行特权蒸馏（EPD），将教师目标约束在其周围KL球内且以学生自身延续上的优势最大化为准则，从而实现学生真正可执行的特权知识传递。 |
| [^155] | [Spherical Prototype-Guided Graph Clustering with Hard-Node Awareness](https://arxiv.org/abs/2612.28242) | 提出SPHA方法，以单位超球面上的簇原型作为共享几何参考，用角距离差量化边界模糊性、用Jensen-Shannon散度衡量跨视图分配不稳定性，从而区分两类困难节点并动态调整属性扰动，改进深度图聚类性能。 |
| [^156] | [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227) | 该论文提出将六类模型模块映射到五种上下文并行（CP）方案的逐模块依赖契约框架，证明每类模块均可实现相对整个序列数值上精确的计算，并给出了在一次训练步骤中组合多种CP方案所需的七个正确性条件。 |
| [^157] | [Measuring AI Text in Training Data Without a Detector: The D\'ej\`a Vu Method](https://arxiv.org/abs/2612.28223) | 提出“既视感”方法，无需检测器，通过在2021与2025年网络数据上继续预训练同一模型，利用其对ChatGPT文本预测能力的提升来测量训练语料中AI生成文本的占比。 |
| [^158] | [Koopman-Guided Diffusion for Probabilistic Time Series Forecasting](https://arxiv.org/abs/2612.28221) | 该论文提出KoopDiff框架，基于Koopman算子理论将扩散模型的生成过程约束在与系统演化对齐的动态稳定子空间中，解决了传统高斯噪声注入破坏时间数据动态连续性的问题，从而提升概率时间序列预测的有效性。 |
| [^159] | [Keeping a Public Story Straight: Memory Interventions for LLM Agents in AIWolf](https://arxiv.org/abs/2612.28207) | 该论文在九人AIWolf社交推理游戏中量化了LLM智能体的公开叙述不一致现象，并证明私有模型撰写结构化草稿本是三种记忆干预中最有效的方法，可将不一致数量从20处降至16处。 |
| [^160] | [Localized Probabilistic Conformal Prediction in the Space of Shapley Profiles](https://arxiv.org/abs/2612.28204) | 本文提出在Shapley解释轮廓空间而非原始协变量空间中对概率保形预测的校准进行局部化，评估了K-medoids区域、自适应k近邻和指数核加权三种方法，发现在十八个数据集上全局校准仍是最稳健且集合最紧凑的基准。 |
| [^161] | [Reliable Model Selection for Positive-Unlabeled Learning, Under Label Bias and Class Imbalance](https://arxiv.org/abs/2612.28197) | 本文提出了一种逆概率加权的代理平均精度（PAP）指标，在标签偏差和类别不平衡的现实条件下实现可靠的正未标记学习模型选择。 |
| [^162] | [Query-Structured Diffusion for Irregular Multivariate Time Series Forecasting](https://arxiv.org/abs/2612.28196) | 该论文提出了查询结构化扩散（QSDiff）框架，通过将不规则时间间隔和变量结构融入前向加噪过程、并在联合反向生成中减少预测差异，实现了对不规则多变量时间序列的概率预测与不确定性建模。 |
| [^163] | [Mechanism or Memorisation? Stress-Testing Relational Generalisation in Drug-Target Interaction Prediction](https://arxiv.org/abs/2612.28193) | 该论文提出"关系支持”这一新型训练相对评估方法，用以区分药物-靶点相互作用模型对单个药物和靶点的记忆与对它们之间关系的真正泛化能力，揭示现有热启动评估的局限性。 |
| [^164] | [Graft: Scaling Gaussian Splatting Training through Gradient Factorization](https://arxiv.org/abs/2612.28181) | Graft通过将每个视图的外观梯度从48个值因式分解压缩至6个、融合梯度重建与主机优化器更新，并将主机更新与GPU前后向计算重叠调度，大幅降低主机内存流量和GPU空闲时间，使3D高斯泼溅训练能够高效扩展到超越GPU内存容量的大规模场景。 |
| [^165] | [Spike-guided Distillation Enables Energy-Efficient Multimodal Reasoning](https://arxiv.org/abs/2612.28168) | 本文提出SpikeVLM端到端脉冲引导知识蒸馏框架，将大型视觉语言模型的连续多模态表征转化为脉冲神经网络的离散时间动态，从而实现节能高效的多模态推理。 |
| [^166] | [One Flow, Two Tasks: Direct Classification from Class-Structured Flow Matching](https://arxiv.org/abs/2612.28154) | 该论文利用类相关的源耦合与正则单纯形几何，使标签无关的速度网络仅需一次速度评估即可从条件均值中恢复类后验概率，实现无需逆ODE求解或额外分类头的直接分类器。 |
| [^167] | [Finite-Sample Inference for Pass@k Differences on Fixed Language Model Benchmarks](https://arxiv.org/abs/2612.28138) | 该论文提出了在固定基准上比较两个语言模型 Pass@k 差异的有限样本置信区间构造方法，仅依赖成功计数即可进行有效推断，并在尝试次数大于 R/2 或运行间存在依赖时仍能给出稳健的统计界限。 |
| [^168] | [Multi-Class Fault Diagnosis of Hydraulic Rock Drills](https://arxiv.org/abs/2612.28137) | 该研究提出一种结合梯度提升树、健康参考周期校准与MMD正则化分类器的液压凿岩机故障诊断系统，在PHM 2022挑战赛11类任务中将准确率提升至99.17%，并将跨机器差异从1.50降至0.58个百分点。 |
| [^169] | [A Few Experts Suffice: Near-Optimal (Private) Online Learning with Limited Subscriptions](https://arxiv.org/abs/2612.28113) | 该论文证明在专家建议的在线预测问题中，仅需订阅多对数级数量的专家即可在面对任意静态对手时实现近最优的遗憾 $\widetilde{O}(\sqrt{T})$，远少于此前经典结果所需的 $\widetilde{O}(\sqrt{T})$ 个订阅。 |
| [^170] | [DECIDE Benchmark: Decision Evaluation in Calls](https://arxiv.org/abs/2612.28106) | 提出了DECIDE基准，用于评估音频决策模型在语音AI通话场景中直接利用声学信号进行决策的能力，相比传统级联ASR架构和昂贵的大型音频语言模型，提供了更高效经济的解决方案。 |
| [^171] | [Frontier Vision-Language Models Exhibit Jagged Performance Across Varied Representations of the Same Task](https://arxiv.org/abs/2612.28098) | 该论文构建了一个机制丰富的迷宫评测平台，发现前沿视觉-语言模型在文本表示的迷宫任务中几乎全部成功，但在视觉表示下成功率骤降，揭示了模型性能在同一任务不同表示形式间的剧烈波动。 |
| [^172] | [The Supervision Ladder for Tabular Foundation Models](https://arxiv.org/abs/2612.28081) | 该论文提出“监督阶梯”框架，将表格基础模型的监督目标从硬标签到后验预测分布统一组织，理论分析揭示了按行后验预测目标可能反而放大平均梯度方差，并证明更丰富的监督目标可将所需训练更新次数减少至多 5.9 倍。 |
| [^173] | [Judging Without Gold: Gold-Free Estimation of LLM-Judge Accuracy and Its Failure Modes](https://arxiv.org/abs/2612.28080) | 该论文提出利用Dawid-Skene估计方法，仅凭多个LLM评判器之间的分歧模式即可在无金标准标签的情况下估计各评判器的准确性与失效模式，并证明五个多样化评判器标注约400个条目即可高精度恢复评判器性能。 |
| [^174] | [The Architecture Was Doing the Work: Why NLI Debiasing Results Do Not Generalise](https://arxiv.org/abs/2612.28077) | 本文通过44个受控实验证明，NLI去偏方法的效果主要取决于模型架构而非方法本身的质量——在ELECTRA-small上所有去偏干预完全无效，方法排名在不同语料库间甚至呈负相关，而在RoBERTa-base上方法才表现出真实且稳定的效果。 |
| [^175] | [Fast Band Structure Calculation of Photonic Crystals via Rayleigh-Ritz Method on DEN Subspace](https://arxiv.org/abs/2612.28068) | 该论文提出了一种基于深度特征空间网络（DEN）的光子晶体能带快速求解方法，通过预测子空间并引入Bloch自适应融合层，利用Rayleigh-Ritz投影计算特征对，从而避免了直接回归特征值在能带简并处正则性恶化的问题。 |
| [^176] | [Better Than a Perfect Match? When Soft-DTW Divergences Reward Distortion](https://arxiv.org/abs/2612.28056) | 论文证明Soft-DTW散度在标准平方欧氏代价下可能奖励失真的预测而非精确匹配，且不存在温度无关的光滑代价能保证普通散度在所有温度下的非负性，但温度匹配的对数修正可以恢复这一保证。 |
| [^177] | [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051) | SAKI-RL将rollout引擎的角色限定为提议候选token，由目标验证器决定哪些token进入训练，使训练数据分布与提议者引擎无关，从而允许使用更小、量化或过时的引擎激进地加速rollout生成而不改变训练数据。 |
| [^178] | [PROPEL: Global Evolutionary Latents for Autoregressive Protein Language Models](https://arxiv.org/abs/2612.28043) | PROPEL提出了一种自回归蛋白质语言模型，通过迭代变分优化推断出目标特异性的全局进化潜变量，并经由交叉注意力注入每个解码器层，从而将家族级进化信息与词元级序列建模分离，同时可整合未标记同源序列与有限的适应度监督。 |
| [^179] | [Don't Put All Your Trust in One Bucket: Support-Preserving LLM-Guided Restarts for High-Dimensional Bayesian Optimization](https://arxiv.org/abs/2612.28041) | 该论文提出Bucket-TRBO框架，在高维贝叶斯优化中仅让LLM负责提出候选探索区域以引导初始化和重启，同时保持对完整搜索空间的支持覆盖，从而在利用LLM语义先验的同时，通过经过验证的目标观测来规避LLM指导可能不完整或误导的风险。 |
| [^180] | [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038) | 该论文提出LazySweep算法，将LLM智能体上下文中失效内容的清理建模为价格动态变化的租买问题，通过在累计缓存租金达到当前重新计算价格时执行清扫，实现了接近事后最优调度的成本节省。 |
| [^181] | [How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use](https://arxiv.org/abs/2612.28037) | 该研究构建了一个评估协议，测量六个小参数量语言模型在完美反馈下通过自写笔记、检索示例和LoRA微调三种方式学习工具使用任务的最大潜力，发现微调能教会原本无法解决多轮任务的模型，而笔记和检索示例对其无效。 |
| [^182] | [The Matched-Outcome Paradox: Minimax Topologies for Credit Assignment in Verifiable RL](https://arxiv.org/abs/2612.28033) | 该论文证明在可验证奖励强化学习中，成功率、奖励方差等结果统计量并不能决定策略梯度的学习速度，真正决定学习效率的是任务中尚未确定的基元数量（即信用分配结构），并据此提出以“奖励跃迁阶”刻画的极小最优任务拓扑。 |
| [^183] | [Scalable Topological Clustering through the Lens of Persistent Distributions](https://arxiv.org/abs/2612.28022) | 提出持久循环支撑表示（PCSR）框架，将PH约简中自然产生的代表性循环建模为支撑顶点上的持久分布，从而避免计算昂贵的霍奇拉普拉斯算子，实现简单且可扩展的拓扑聚类。 |
| [^184] | [Do Wide Neural Networks Prefer the Same Training Data?](https://arxiv.org/abs/2612.28017) | 研究发现宽神经网络在大宽度下对不同训练数据子集的偏好表现出跨架构的稳定性，其中架构的改变对数据集排名破坏最大，而已经很宽的模型之间改变宽度破坏最小。 |
| [^185] | [Steer, Refine, and Select: Adapting Generative Policies for Robot Manipulation via Online RL](https://arxiv.org/abs/2612.28005) | 提出SRS在线强化学习框架，在保持基础生成式策略不变的前提下，通过引导、优化和选择等辅助模块提升机器人操作性能，突破了以往冻结策略方法受限于基础策略分布的性能瓶颈。 |
| [^186] | [Time-Aligned Sim-Real Co-Training and Guarded Execution for Dual-Arm Manipulation](https://arxiv.org/abs/2612.27965) | 该论文提出PeaceVLA多任务双臂操作策略，通过扩充经过成功率校验的脚本化专家数据、将真实示范时间对齐到合成数据并平均多种子权重、以及加入动作块重采样与停滞恢复的保护层三项改进，在RoboSynChallenge 2026预评估中于47支队伍中排名第6。 |
| [^187] | [Spectral Energy Allocation Enables Source-Free Domain Adaptation in Time Series Forecasting](https://arxiv.org/abs/2612.27960) | 该论文提出谱能量分配（SEA）模式，通过拆分目标输入构建自监督短期预测任务生成高质量伪标签，并解决其局部监督的局限，首次实现了时间序列预测任务中的无源域自适应。 |
| [^188] | [How Deep Should We Retest? A Precision Phase Transition in Learning from Repeated Feedback](https://arxiv.org/abs/2612.27957) | 该论文揭示了“再试还是采用已知备选方案”这一学习问题中的精度相变：只有当允许的额外重测深度达到 Ω(n) 量级时，达到精度 ε 的极小极大代价才是 Θ(ε^{-2})，且全部十六项结果均经 Lean 4 形式化验证。 |
| [^189] | [Multiple Shooting for Gradient-Based Planning with World Models](https://arxiv.org/abs/2612.27954) | 提出 PALM——一种一阶多次打靶规划器，通过将状态作为额外优化变量，避免了单次打靶方法中模型误差累积和局部极小值问题，同时克服了传统二阶方法在高维潜在空间中扩展性差的缺陷。 |
| [^190] | [What Does Layer Pruning Remove? Answer Format and Knowledge in Depth-Pruned Language Models](https://arxiv.org/abs/2612.27951) | 该研究发现剪除网络中部（深度53%–76%）的层块只会破坏模型以字母格式作答的能力，答案知识仍可通过线性探针从表示中恢复，而剪除网络前半部分的层块才会真正丢失答案信息。 |
| [^191] | [Estimation of the Stress Concentration Factor and Stress Gradient around Weld Beads Using Machine Learning](https://arxiv.org/abs/2612.27946) | 本文提出了一种机器学习代理模型，能够根据十字形焊接接头的尺寸与形状参数快速准确地估计焊趾应力集中系数及板厚方向应力梯度，从而辅助焊缝疲劳强度的评估。 |
| [^192] | [STAC-R: Subspace-Tracked Activation Compression with Residuals](https://arxiv.org/abs/2612.27942) | STAC-R通过将激活存储为持久低秩系数加稀疏量化残差，并直接从这些因子计算权重梯度而无需完全解压缩，在GPT-2、Pythia和BERT上实现7.2%-12.45%的峰值内存节省，同时保持参数梯度余弦相似度不低于0.98。 |
| [^193] | [HMS: Bounded Harmonic-Mean Parameter Perturbations for Stochastic Regression Optimization](https://arxiv.org/abs/2612.27937) | 本文提出HMS，一种基于连续参数幅值正则化调和平均的轻量级有界参数扰动机制，可无缝集成到SGD系列优化器中，从而提升回归任务在有限数据和梯度随机性下的优化稳定性。 |
| [^194] | [Representation Regularization and Human Alignment in Embedding-Based Text Evaluation](https://arxiv.org/abs/2612.27932) | 本研究在BERTScore基础上通过稀疏性、嵌入幅度和注意力统计等正则化策略修改BERT编码器训练，发现表示正则化与人类判断对齐的关系依赖于具体任务，其中面向稀疏性的正则化方法在评估中表现始终较强。 |
| [^195] | [What Limits Few-Step Diffusion Bridge Sampling?](https://arxiv.org/abs/2612.27924) | 本文将无训练的少步扩散桥采样器统一分析为对每一步去噪器加权积分的近似，通过独立考察坐标系、插值基与求值节点这三个自由选择，揭示了不同采样器成败的根源——如 DBMSolver 的 log-SNR 坐标中二次矩无初等闭式，而 DBIM 坐标中所有多项式矩均有简单的一步递推。 |
| [^196] | [Accelerated-JKO: Discretizing Wasserstein Accelerated-Information Gradient Flow](https://arxiv.org/abs/2612.27910) | 提出加速 JKO（A-JKO）格式，通过动量增强的 JKO 变分步骤离散化加速信息梯度流，在保持每步适定性的同时实现更快的收敛速率，并据此构建了一种新的神经采样器。 |
| [^197] | [Surrogate Tracking for Single-Loop Hessian-Free Bilevel Optimization: Sharp $\kappa^4$ Scaling and Tight Step Sizes](https://arxiv.org/abs/2612.27908) | 该论文提出精确代理跟踪与函数值Lyapunov分解技术，克服了差分步长低于浮点精度和条件数缩放过大的两大障碍，将单循环无Hessian双层优化的条件数依赖从 $\kappa^{12}$–$\kappa^{24}$ 改进到尖锐的 $\kappa^4$，并支持更紧凑的步长设置。 |
| [^198] | [Don't Worry About the Future, Live in the Present: FNO Is Already a Strong Baseline for Learning SPDEs](https://arxiv.org/abs/2612.27907) | 该研究揭示了FNO在SPDE学习中的欠佳表现源于输入完整布朗轨迹导致的提升层信息瓶颈，并提出以瞬时布朗增量为输入的FNO-CF，无需先验知识即可将性能提升至多一个数量级并超越NORS。 |
| [^199] | [SuperDose: Sample-Efficient Treatment Learning Inside a Neural World Model for Mechanistic Physiological Models](https://arxiv.org/abs/2612.27897) | SuperDose 通过在拟合的神经世界模型内部反向传播治疗目标来训练给药策略，所需模拟次数最多可比直接在机制性生理模型上训练少 8.9 倍，且在模拟器梯度不可用（如胰岛素泵规则）时依然有效。 |
| [^200] | [NOMUS-preview, A Neural Operator Model for Universal Simulation](https://arxiv.org/abs/2612.27896) | NOMUS-preview是一个约30亿参数的通用物理计算框架，通过结合神经物理核心与多路径数值协作引擎，实现了覆盖流体力学、固体力学、材料科学、波传播、颗粒流和等离子体物理等多个领域的通用物理仿真。 |
| [^201] | [Learning symbolic Koopman representations to discover governing equations from sparse observations](https://arxiv.org/abs/2612.27891) | 提出SEEK方法，通过构建符号Koopman表示并估计其Koopman生成元来提取稀疏控制方程，能够从稀疏观测数据中准确恢复动力学系统，在多个基准上取得优于基线方法的向量场误差和完整系统恢复率。 |
| [^202] | [Evaluating the epidemiological fidelity of LLM-generated synthetic cardiovascular cohorts: A multi-country benchmarking study](https://arxiv.org/abs/2612.27883) | 该研究通过对比澳大利亚、新西兰、英国和美国的真实人群数据，对24个大语言模型生成的合成心血管队列进行多国基准测试，系统评估其流行病学保真度及流行病学提示对数据质量的改善作用。 |
| [^203] | [Adaptive Asymmetric Loss Balancing for Physics-Informed Neural Networks](https://arxiv.org/abs/2612.27867) | 提出梯度信号渐进加权（GSPW）自适应损失平衡方案，将PINN训练视为以PDE残差为初级目标的非对称多任务优化，通过梯度范数校准与梯度自洽门控两个独立信号调节辅助约束，在PINNacle基准上取得最低平均ℓ2相对误差和最佳排名。 |
| [^204] | [Action-Conditioned Visual Prediction on a Product of Spheres](https://arxiv.org/abs/2612.27858) | 论文提出球面乘积切向更新（PSTU）方法用于动作条件视觉预测，并揭示了一个关键结论：更高的余弦相似度并不必然带来更好的目标检索——PSTU虽在82%的查询-种子对上提升了余弦相似度，但其检索性能在不同视觉表示空间中表现不一致。 |
| [^205] | [When Can We Trust LLM Personas? Stress-Testing Behavioral Validity Beyond a Single Scenario](https://arxiv.org/abs/2612.27857) | 该研究以真实Google Ads数据为基准对LLM人格模拟器进行压力测试，发现其在时间迁移下依然稳健（误差比最佳非LLM基线低53%），但在跨产品迁移时行为有效性显著失效（误差高达基线的16倍）。 |
| [^206] | [Sparse Factor Rotation on the Manifold of Orthogonal Matrices](https://arxiv.org/abs/2612.27856) | 提出一种直接在正交矩阵流形上运行、采用闭式坐标更新的坐标下降算法，用于 $L^p$ 损失下的稀疏因子旋转，无需放松正交约束或平滑目标函数即可证明收敛到坐标极小点，并在人格测验与大语言模型评估中表现出竞争力。 |
| [^207] | [Decoupled Conservation Flow Matching for Ambiguous Inverse Problems on Physical Networks](https://arxiv.org/abs/2612.27854) | 该论文提出解耦守恒流匹配模型DeConFlow，能够在联合推断物理网络中稀疏故障与未知泄漏的同时精确满足守恒约束，且不扭曲后验分布。 |
| [^208] | [Bridging Temporal Priors and Spatial Dependencies for Urban Computing: Graph Adaptation of Time-Series Foundation Models](https://arxiv.org/abs/2612.27840) | 提出 Graft 框架，通过轻量级图适配将冻结的时间序列基础模型扩展到时空预测任务，无需大规模时空预训练即可将时序先验与领域特定的空间依赖相结合。 |
| [^209] | [AI-Assisted Software as a Medical Device (SaMD) Development with MAEA](https://arxiv.org/abs/2612.27836) | 本文提出医疗AI工程代理（MAEA）平台，将数据注册、受控训练评估、模型导出部署等环节串联，使医疗器械软件开发的工程记录成为人机协作日常工作的自然成果，并通过儿科胸片分类项目（ROC AUC达97.6%）验证了其有效性。 |
| [^210] | [TerriFi: Territory Fields of the Earth](https://arxiv.org/abs/2612.27792) | 该论文提出 TerriFi，将地球划分为语义连贯、可独立拟合与更新的疆域，通过共享解码器将紧凑局部编码映射为嵌入，从而实现位置编码器的高效局部化更新。 |
| [^211] | [What Does Topography Tell a Flood Map Downscaling Model? An Empirical Study of Topographic Guidance](https://arxiv.org/abs/2612.27768) | 本文通过实证研究系统考察了精细网格地形信息在洪水地图降尺度中的作用，比较了现有开源模型，揭示地形引导对于解决洪水地图超分辨率不适定问题的重要性。 |
| [^212] | [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765) | 该论文提出基于追加观测失真（AOD）的延续感知KV缓存压缩框架，指出静态保真无法保证未来注意力行为，并以未来可观测失真指导混合精度分配，实现无跨块误差累积的独立历史块压缩。 |
| [^213] | [Causal Health Agent: From Wearable Sensor Anomalies to Evidence-Grounded Explanations](https://arxiv.org/abs/2612.27764) | 提出了因果健康智能体框架，通过滞后感知的时间因果结构将智能手表异常与上游原因关联起来，排序候选解释并结合医学证据验证，最终生成有据可依的个性化健康叙述。 |
| [^214] | [Generalizing Multi-Modal Learning with Causal Complete Cause Discovery](https://arxiv.org/abs/2612.27757) | 提出因果完整原因（C³）框架，借助工具变量在无需外生性和单调性等强假设下量化多模态表示的因果充分性与必要性，从而提升多模态学习的泛化能力。 |
| [^215] | [Touch to Trust: Checking Vision-Language Claims by Touch Before Acting in Glovebox Waste Sorting](https://arxiv.org/abs/2612.27750) | 该论文提出在核手套箱废物分拣中“先触摸验证、再行动”的机器人方法：把 VLM 的判断视为待检验断言，通过电容指尖隔壁感知、提升称重和摇晃探测游离液体等廉价物理探测，与 VLM 证据共同融入统一的粒子信念模型，并用带拒绝选项的非对称贝叶斯规则决定自行放置还是移交人类，从而避免错误判断导致的安全事故。 |
| [^216] | [SOLAR: Neural Operator Training with Solver Online Labeling and Replay](https://arxiv.org/abs/2612.27738) | 该论文提出SOLAR训练范式，由经典PDE求解器对神经算子自身的输出进行在线标注，并结合重放机制减少求解器调用次数，从而高效训练出可作为经典求解器快速代理的神经算子。 |
| [^217] | [Depth- and Rank-Selective Multilinear Transformation Layers for Compact CNNs](https://arxiv.org/abs/2612.27737) | 该论文提出多线性变换层（MTL），通过深度选择性（D-MTL）和秩选择性（Rk-MTL）两种策略，将CNN中低效的深层卷积层替换为直接作用于激活张量的全局多线性变换，在保持表达能力的同时大幅减少参数量和计算开销。 |
| [^218] | [PreFira: Historical Prescaling for Subspace Optimization](https://arxiv.org/abs/2612.27732) | 本文揭示了Fira优化方法因零缩放因子和大初始化导致的负耦合而可能不收敛甚至发散的理论缺陷，并提出采用历史预缩放的PreFira方法，在确定性和随机设置下均达到标准收敛速率，且在预训练和微调任务中表现优于Fira。 |
| [^219] | [Why can SGD prefer flatter minima? A pedagogical toy model](https://arxiv.org/abs/2612.27731) | 本文通过两个简单的教学玩具模型阐释了SGD偏好平坦极小值的机制——曲率在增强恢复力的同时也放大了随机扰动，且在较大学习率下SGD会离开狭窄峡谷而进入同等深度的宽盆地。 |
| [^220] | [The Jacobian Energy Deficit in Generative Modeling](https://arxiv.org/abs/2612.27729) | 该论文提出“雅可比能量（JE）”这一统一度量来解释生成建模的核心难题——将单峰噪声分布转化为多峰数据分布需要剧烈拉伸的映射，而JE的高低决定了模型质量、采样步数、引导效果与任务难度。 |
| [^221] | [Port-Symmetry Limits and Joint Row-Port Mixing for Single-Packet Blind-Mode Recovery in Pattern-Reconfigurable MIMO](https://arxiv.org/abs/2612.27721) | 该论文证明了模式可重构MIMO中发射端口等变性会严格恶化盲模式恢复的贝叶斯风险这一逆定律，并提出无需字典、模式表或求解器的10.7万参数黑盒接收机JRP-Mix，在256个留出布局上实现仅与数值最优相差1.21–1.95 dB的盲NMSE性能。 |
| [^222] | [Structured Brain-to-Image Decoding via Manifold Alignment](https://arxiv.org/abs/2612.27718) | 本文提出基于微分几何的结构化数学框架，将大脑活动、潜在视觉表示和生成潜变量分别形式化为流形，并通过光滑映射和局部单射性假设建立流形对齐关系，为脑信号到图像解码提供了形式化理论基础。 |
| [^223] | [REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling](https://arxiv.org/abs/2612.27713) | REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。 |
| [^224] | [Do LLM Judges Agree With Experts? An LLM-as-a-Judge Audit of Medical AI Agent Benchmarks](https://arxiv.org/abs/2612.27710) | 该研究审计了“LLM作为评审员”方法，发现两个不同模型家族的LLM编码员彼此之间的一致性（kappa 0.71-0.76）显著高于其与专家评估的一致性（kappa 0.25-0.52），表明编码员间高一致性不能替代专家验证。 |
| [^225] | [Secant-Guided Counterfactual Evolution of Dynamical Systems via Physics-Informed Inverse Learning](https://arxiv.org/abs/2612.27697) | 提出了割线引导反事实演化框架SGCE，仅基于单一事实轨迹的间接观测，通过物理信息逆学习实现对未见干预下动力系统反事实演化的可靠预测。 |
| [^226] | [Stem Fission: Source Separation Using Pre-learned Embeddings](https://arxiv.org/abs/2612.27694) | 提出 Stem Fission，一种以自监督音乐基础模型 PupuM2D 预训练得到的嵌入作为条件输入的音乐源分离架构，从而弥合音轨标注数据与大规模无标注音乐之间的差距。 |
| [^227] | [Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI](https://arxiv.org/abs/2612.27693) | gepa-guard 在 GEPA 提示优化中引入安全防护机制，拒绝任何导致种子提示已通过的安全检查出现退化的候选提示，从而阻止健康AI优化过程中罕见安全行为（如危机消息升级）的静默丢失。 |
| [^228] | [Improving AI forecasts through bias correction: Application to heatwaves](https://arxiv.org/abs/2612.27690) | 该研究以质量控制地面观测为参考对再分析数据进行偏差校正，并证明用校正后的数据训练深度学习预报模型可显著改善地表温度的时空及变量间依赖关系，从而提升全球热浪的AI预报精度。 |
| [^229] | [AutoDP: Automating Model Deployment on Heterogeneous Embedded Devices](https://arxiv.org/abs/2612.27689) | AutoDP利用AI智能体分析算子与推理引擎的兼容性，自动将AI模型分割为算子片段并由多个推理引擎联合优化执行，实现了异构嵌入式设备上模型部署的全流程自动化。 |
| [^230] | [StruJEPA for Elastic AI-RAN Inference: Structure-Masked Predictive Learning and Budget-Aware Deployment](https://arxiv.org/abs/2612.27688) | 提出StruJEPA弹性推理框架，将弹性子网视为完整模型的结构掩码视图，通过共享补全模块与层感知结构预测器进行预测学习，使AI-RAN中的紧凑子网能适应动态计算预算并近似完整模型的功能行为。 |
| [^231] | [What Adapter Reuse Buys: Early Gains and the Cost of Source Selection](https://arxiv.org/abs/2612.27687) | 该论文发现在冻结骨干网络的OFT持续学习中，用已训练适配器初始化新适配器相比恒等初始化可稳定带来3.97至5.96点的早期F1提升，但收益集中在训练最初阶段且依赖于源适配器的选择。 |
| [^232] | [A Modular Multi agent AI Explanation Framework and Causal Association Study for Risk Analysis of Alzheimer's Disease](https://arxiv.org/abs/2612.27684) | 该论文提出一个模块化多智能体AI解释框架，整合机器学习分类、可解释AI（XAI）因素识别和双重机器学习（DML）因果推断，实现阿尔茨海默病的风险预测、患者特异性决定因素分析及生活方式因素的因果关联评估。 |
| [^233] | [Federated learning of 3D point clouds for geometric qualification of gears](https://arxiv.org/abs/2612.27682) | 该论文提出利用联邦学习在保护数据隐私的前提下，使分布式工厂能够协作训练基于PointNet++的三维点云模型，从而实现对齿轮几何精度的合格性评定。 |
| [^234] | [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681) | 提出NuXS系统，通过空循环、空感知内核和空感知专家并行三项技术，实现自适应计算MoE的高效执行，显著缩小实际运行时间节省与FLOP减少之间的差距。 |
| [^235] | [TurboReflect: Infrastructure Optimization for Efficient Agentic Reflection](https://arxiv.org/abs/2612.27680) | TurboReflect提出了一种无需训练、与模型无关的系统，通过将整个反思程序作为一个整体单元加速，利用程序级上下文复用、KV缓存量化和局部性感知的预填充-解码分离，消除智能体反思中的冗余计算，显著降低推理成本。 |
| [^236] | [Implicit Manifold Reconstruction by Potential Learning with Diffusion Score Function](https://arxiv.org/abs/2612.27677) | 该论文证明了扩散模型的缩放分数函数在流形附近可逼近最近点投影，并提出基于经验分数拟合的势能学习框架，实现从无向点云的隐式流形重建。 |
| [^237] | [PhysOne 1.0: Geometry-Aware Attention and Mixture-of-Experts for Physics Foundation Model](https://arxiv.org/abs/2612.27674) | PhysOne是一个跨工程领域的物理基础模型，通过几何感知的多尺度注意力机制共享几何表示，并结合混合专家架构针对不同物理任务进行专门变换，可统一处理飞机气动、车辆碰撞、超材料等多种仿真任务。 |
| [^238] | [DamBreakNet: A Hydrograph-Conditioned Convolutional Neural Network for Dam-Break Flood Mapping](https://arxiv.org/abs/2612.27671) | DamBreakNet以溃坝洪水过程线为条件，利用在二维全动量水动力模拟上训练的卷积神经网络，能以远快于传统水动力模型的速度从地形、土地覆盖、土壤等数据预测溃坝洪水的最大淹没范围、水深、流速和危险性，并在数百座大坝（包括从未见过的流域和更小水库）上验证了其性能。 |
| [^239] | [Phase-MoE: A Co-Design to Bound the Expert Explosion in Block Diffusion Language Models](https://arxiv.org/abs/2612.27657) | 该论文提出Phase-MoE协同设计方法，通过协调专家路由与请求调度，解决块扩散语言模型中多个token共同激活大量专家所导致的“专家爆炸”内存带宽瓶颈问题。 |
| [^240] | [SkipBand: Training VLMs on Questions That Are Hard, but Not Too Hard](https://arxiv.org/abs/2612.27653) | 提出 SkipBand 方法：仅通过一次前向传播即可按模型对正确答案的置信度对问题排序，跳过模型最不自信的过难问题，在“难但不过难”的问题带上训练视觉语言模型，同时避免了传统难度选择器需预先对全部问题生成响应的巨大开销。 |
| [^241] | [Energy-Efficient LLM-Based Decompilation via a Two-Stage Pipeline on Constrained Hardware](https://arxiv.org/abs/2612.27649) | 本文提出一种可在受限硬件上运行的轻量级两阶段反编译流水线，利用微调的7B模型进行反编译、仅推理的24B模型修复编译错误，将基于大语言模型的反编译扩展至多函数程序，同时大幅降低能耗与资源需求。 |
| [^242] | [Structure Before Scale? Exploratory Evidence on Formatting User Interaction Histories for LLM-based Generative Retrieval](https://arxiv.org/abs/2612.27648) | 该论文发现在基于大语言模型的生成式推荐中，仅改变用户交互历史的格式化方式（如加入近期性标记、媒体类型和动作标签）即可大幅提升检索性能，据此提出“结构先于规模”的假设——应先优化模型输入的结构，再扩大输入的规模。 |
| [^243] | [Fulfillment Networks as Random Graphs: Two Degree Distributions Predict Aggregate Behavior](https://arxiv.org/abs/2612.27640) | 该论文提出将履约网络的库存快照建模为随机二部图，仅利用产品广度和设施广度两种度分布校准配置模型，即可准确预测订单履约相关事件的聚合概率。 |
| [^244] | [Solving the Inverse Problem for the Bloch--McConnell Equations in Quantitative CEST MRI](https://arxiv.org/abs/2612.27629) | 本文提出将未知参数场的隐式神经表示与可微分Bloch-McConnell前向求解器相结合来求解定量CEST MRI的非线性反问题，并通过收缩性分析证明数值求解器的前向稳定性是实现高效参数重构的关键。 |
| [^245] | [Challenges and Solutions: Scaling LLM-Native Generative Retrieval to Large-scale In-Feed Recommendations](https://arxiv.org/abs/2612.27628) | 该论文将LLM原生生成式检索扩展到大规模信息流推荐场景，指出推理时输出推理依据会导致检索多样性坍缩等挑战，并提出将推理数据用作推荐基础而非推理时输出的解决方案。 |
| [^246] | [A Generative Computational Calculus of Physical Complexity](https://arxiv.org/abs/2612.27622) | 该论文将复杂性测量从静态估计反转为“从热平衡组装数据所需的动力学功”，利用基于分数的扩散模型从单一训练网络中可计算地同时提取随机性、规则性与复杂性三种协同度量。 |
| [^247] | [Inlining MLIR with Machine Learning Guided Optimization](https://arxiv.org/abs/2612.27620) | 本论文在 LLVM MLGO 框架的扩展中结合强化学习与模仿学习，直接从 MLIR 学习内联策略，以替代传统人工设计的启发式方法，从而提升优化在多样化代码上的泛化能力。 |
| [^248] | [Online Subspace Tracking for Kronecker Preconditioners: Partial-Refresh SOAP and Low-Rank Coupled KL-Shampoo](https://arxiv.org/abs/2612.27616) | 该论文提出通过在线追踪特征子空间的方式复用上一次的特征基（从完整基、主导特征子空间到低秩草图），大幅降低SOAP和KL-Shampoo等Kronecker预条件优化器的基更新开销，同时保持接近原有基线的性能。 |
| [^249] | [From Coarse Grids to Sparse Chambers: Simulation-Observation Integrated Learning for Global Methane Uptake Prediction](https://arxiv.org/abs/2612.27610) | 提出了BRIDGE-CH4——一种新颖的神经过程框架，通过联合利用粗粒度过程模型模拟与稀疏箱室观测数据，克服模拟偏差与分辨率不匹配问题，实现更准确的全球甲烷吸收预测。 |
| [^250] | [HD-ViT with ChainCIM: Co-Designing Neuro-Symbolic Vision Models and RRAM-eDRAM Compute-in-Memory](https://arxiv.org/abs/2612.27603) | 本文协同设计了HD-ViT神经符号视觉模型与ChainCIM融合式RRAM-eDRAM存内计算架构，通过分层全息约简表示绑定多深度骨干特征并利用短矩阵链的可复用中间结果，实现了高效的少样本边缘学习与推理。 |
| [^251] | [A Description is Worth a Million Clicks](https://arxiv.org/abs/2612.27582) | 仅用物品描述和用户历史评论进行零样本提示的大语言模型，其表现可与基于约一百万次交互训练的协同过滤相媲美，表明文本形式的偏好表示能够匹敌成熟的基于交互信号的推荐算法。 |
| [^252] | [FlowGuide: Future Motion-Aware Attention with Hazard Anticipation for Monocular End-to-End Driving](https://arxiv.org/abs/2612.27577) | FlowGuide是首个利用预测的未来光流引导注意力并预判危险的单目端到端自动驾驶模型，无需LiDAR或多摄像头即可在CARLA闭环评估中显著提升驾驶表现。 |
| [^253] | [Understanding Distribution Structure on Calibrated Recommendation Systems: A Study on Genre-Based Movie Recommendation](https://arxiv.org/abs/2612.27576) | 该论文研究了校准推荐系统中用户偏好分布、候选物品分布和推荐列表分布三种分布的结构特征，通过在电影数据集上拟合标记模型并评估分组保持性与凝聚性，为基于类型的电影推荐提供了分布结构的深入理解。 |
| [^254] | [Learning Shared Crystal-Language Representations through Progressive Alignment](https://arxiv.org/abs/2612.27570) | 提出单一文本编码器架构CheMatE-M，通过掩码语言建模、与冻结Orb-v3势能的对比对齐以及结构-文本对比对齐的渐进式训练，实现用单一模型同时嵌入晶体结构及其语言描述，服务于材料性质预测与结构-语言检索。 |
| [^255] | [ULoC: A Sparse Foundation Model for the Unified Ladder of Causation](https://arxiv.org/abs/2612.27545) | ULoC是一个在合成因果模型上训练的稀疏基础模型，能在单一预训练网络中统一完成从因果图发现、观测预测、干预、数据融合到个体反事实的全层级因果任务。 |
| [^256] | [IsoExec: Eliminating Training-Inference Mismatch in LLM Reinforcement Learning Systems](https://arxiv.org/abs/2612.27534) | IsoExec通过将模型的数值精度要求表达为调度约束，使训练与推理运行时之间产生逐位完全相同的确定性输出，从而消除了大语言模型强化学习系统中的训练-推理不匹配问题。 |
| [^257] | [Toward CMIP-ready Global Coupled Climate Model Emulation with SamudrACE2](https://arxiv.org/abs/2612.27511) | SamudrACE2是第二代耦合全球气候模型仿真器，通过在工业化前控制和1%递增CO2模拟输出上的联合训练等三项关键改进，能在90天滚动模拟中近似重现CM4.0的大气和海洋响应，并具有对未见CO2浓度时期的泛化能力，向CMIP就绪的全球耦合气候模型仿真迈出重要一步。 |
| [^258] | [Training-Free Label Ranking with Tabular Foundation Models](https://arxiv.org/abs/2612.27505) | 无需任何训练或调优的表格基础模型TabPFN，通过经典的成对比较和标签级回归两种约简方法，在标签排序基准上超越十五年来所有已报告的传统方法，且监督越稀疏其相对梯度提升的优势越明显。 |
| [^259] | [Robust Class-Incremental Learning from Noisy Data](https://arxiv.org/abs/2612.27500) | 该论文揭示了带噪声标签的类增量学习中的两个耦合失败问题（错误标签破坏分类器与表示，以及特征空间漂移导致旧类统计失效），并提出了一种可附加到提示和LoRA方法的轻量级可靠学习与传输（RLT）模块。 |
| [^260] | [X-MECH: Compact Multimodal Wearable Representations for Participant-Independent Activity Recognition and Explainability Assessment](https://arxiv.org/abs/2612.27497) | 该论文提出X-MECH紧凑多模态可穿戴表示方法，仅用26个均值与标准差统计描述符即可在跨参与者评估下实现约83%准确率的12类活动识别，并通过特征消融揭示加速度描述符贡献最大、加速度加心率组合性能最优。 |
| [^261] | [End-to-End Test-Time Training for Object Navigation](https://arxiv.org/abs/2612.27496) | 提出了端到端测试时训练框架TTT-E2E，使目标导航智能体能够在测试时仅凭稀少的DAgger纠错信号进行在线持续学习，并泛化到未来未见过的任务。 |
| [^262] | [Structured-Edit Backdoors on Event Extraction: Inverting Time, Dropping Arguments, and a Task-Structure Defense](https://arxiv.org/abs/2612.27495) | 本文揭示了针对事件时序关系抽取任务的结构化编辑后门攻击——仅1%的数据污染即可隐蔽反转事件时序预测且不影响干净样本性能，并提出了一种利用任务结构约束的防御方法。 |
| [^263] | [Robustness Evaluation of LLMs Unlearning: An Empirical Study of Forgotten Knowledge Recovery with RECAP](https://arxiv.org/abs/2612.27494) | 提出了RECAP鲁棒性评估协议，实证证明黑盒对抗性探测能够恢复大语言模型在标准评估下被认为已遗忘的知识，揭示了现有机器遗忘方法在对抗攻击下的脆弱性。 |
| [^264] | [Algorithmic Stability of LTL Safety Specification Mining for LLM Agent Runtime Monitors](https://arxiv.org/abs/2612.27492) | 该论文首次将算法稳定性理论形式化应用于LLM智能体的LTL安全规范挖掘，证明了β-稳定性界及其随训练规模指数衰减的性质，从而区分了运行时监控器漏检注入攻击的根因是算法不稳定还是分布偏移。 |
| [^265] | [Randomized Block and Parallel Proximal Linearization without Mandatory Sweeps](https://arxiv.org/abs/2612.27491) | 该论文首次在带扩展实值约束的非凸非光滑分块优化中去除了强制扫掠限制，证明了PALM类方法在单块抽取、无界更新突发和并行子集采样等更灵活的块选择机制下的全序列（几乎必然）收敛性。 |
| [^266] | [Score Accuracy and the Query Complexity of Diffusion Sampling](https://arxiv.org/abs/2612.27482) | 该论文确立了扩散采样的极小极大查询复杂度为 $\widetilde\Theta(\sqrt d+d(E/\delta)^2)$，并证明当分数足够准确（$E/\delta\le d^{-1/4}$）时仅需 $\widetilde O(\sqrt d)$ 次分数评估即可完成采样，而分数精度不足时即使每次评估完全精确也可能需要近 $d$ 次调用。 |
| [^267] | [On Target Update Schedules in Q-learning Under Independent and Markovian Sampling](https://arxiv.org/abs/2612.27450) | 该论文首次从近似动态规划视角将周期性Q学习建模为嵌套优化方案，在独立异步采样与马尔可夫轨迹下建立了无需平稳初始化或混合时间预热的目标网络更新有限时间收敛界，从而为目标更新频率的选择提供了原则性的理论依据。 |
| [^268] | [STOP: Sparse Task-Orthogonal Projections for Controlled Sharing in Multi-Task Recommendation](https://arxiv.org/abs/2612.27439) | STOP 通过单个学习到的正交基将每个任务的输入分解为共享与私有子空间，并采用稀疏门控机制，仅以 0.1-0.7% 的额外参数同时消除了多任务推荐中的梯度冲突与共享专家被过度训练这两条干扰途径。 |
| [^269] | [Learning a Distribution Can Be Exponentially Easier Than Learning Its Score](https://arxiv.org/abs/2612.27425) | 该论文证明，对于对数密度曲率有界的一类分布，在匹配精度下学习其得分需要指数级 $e^{\Theta(d)}$ 个样本，而直接学习分布在总变差距离下只需亚指数级 $d^{\Theta(\sqrt{d})}$ 个样本，因此学习分布本身可以比学习其得分容易指数倍。 |
| [^270] | [From Explainability to Operational Verification using Symbolic AI for Deep Reinforcement Learning in Mobile Networks](https://arxiv.org/abs/2612.27424) | 本文提出SYMBXRL框架，利用符号AI为移动网络中的深度强化学习智能体构建了从策略解释、运行时统计验证到基于意图动作控制的完整闭环，解决了DRL黑盒特性带来的可解释性与运行验证难题。 |
| [^271] | [VLM-Guided Cross-Encoders for Scalable Search Relevance](https://arxiv.org/abs/2612.27420) | Pinterest提出了一种生产规模的搜索相关性框架，通过微调视觉语言模型（VLM）来引导交叉编码器，弥补了以往LLM缺乏图像理解能力以及双编码器难以捕捉查询与Pin内容细粒度交互的不足，从而提升文本到图像的搜索信息流相关性。 |
| [^272] | [Heterogeneous Graph Reinforcement Learning with Edge Pruning and Rollout Enhancement for Dual-Resource Constrained Lithography Scheduling](https://arxiv.org/abs/2612.27419) | 该论文提出一种融合光罩边剪枝与启发式锚定并行回合滚动的异构图注意力强化学习框架，能在现实时间范围内为双资源约束下的光刻调度问题生成高质量的完工时间调度方案。 |
| [^273] | [Interpret Like A Radiologist: Deliberative (System 2) Inference for Medical Vision-Language Models](https://arxiv.org/abs/2612.27418) | RADLER是一个模拟放射科医生“系统2”深思推理的基于能量的推理框架，它根据预期收益自适应地为每个发现分配计算精力，在保持分类性能的同时将细化步骤减少65-80%。 |
| [^274] | [Kernelized Koopman Representation Geometry Governs Transient Amplification in Neural Dynamical Systems](https://arxiv.org/abs/2612.27407) | 论文揭示核化Koopman算子由核诱导的表示几何主导了神经动力系统的瞬态放大行为——即使谱相同，不同核表示在相同动力学上训练后也会产生截然不同的有限时间放大与伪谱特性。 |
| [^275] | [Landau theory of regularized neural networks: critical exponents and initialization](https://arxiv.org/abs/2612.27377) | 该论文利用朗道理论对神经网络权重随正则化强度变化而消失的相变进行分类，通过平均场理论推导出连续相变的临界标度指数，并据此提出一种新型权重初始化方法，可实现更快更有效的训练。 |
| [^276] | [Hysteretic dynamics of nonlinear learning in neural networks](https://arxiv.org/abs/2612.27349) | 该论文发现当神经网络激活函数的非线性由小参数 $p$ 控制时，非线性特征的学习速度参数化地慢于线性特征，产生阈值现象（损失在 $p$ 越过有限值 $p_*$ 之前始终保持在线性基线附近），并首次观察到对 $p$ 进行上下扫描时网络呈现迟滞效应、最终收敛到不同的状态。 |
| [^277] | [Model Compression and Inference Acceleration for Large Language Models: A Survey](https://arxiv.org/abs/2612.27335) | 本综述从统一的部署视角系统梳理了大语言模型的模型压缩与推理加速两大范式，提出了一个将服务系统与九大方法族相联系的请求级延迟与内存框架，用以指导从业者何时选择何种技术、如何保留关键能力以及如何组合方法以提升端到端效率。 |
| [^278] | [Agent Arena: Large-Scale Randomized Controlled Trials for AI Evaluation](https://arxiv.org/abs/2612.27331) | 该论文构建了Agent Arena平台，通过大规模随机对照试验将AI智能体随机分配给执行真实任务的用户，并利用因子回归方法因果性地估计模型、执行框架等智能体组件对任务完成率和用户满意度的影响，从而实现更科学的AI能力评估。 |
| [^279] | [Concept Erasure Is a Finite-Sample Problem: The In-Sample Illusion, and Sparse Autoencoders as a Label-Efficient Prior](https://arxiv.org/abs/2612.27328) | 该论文揭示了概念擦除评估中的“样本内错觉”——在同一数据池上测量泄漏会严重低估真实泄漏，证明概念擦除本质上是一个有限样本问题，并提出了基于数据池统计的即插即用公式来预测泄漏曲线，同时将稀疏自编码器字典作为先验可在标签稀缺场景下实现更高效的擦除。 |
| [^280] | [$\mathbf{CoreX}$-RdNN: A Unified Framework for Stable, Balanced, and Structured Shallow \& ensemble deep Randomized Learning](https://arxiv.org/abs/2612.27321) | 该论文提出CoreX-RVFL统一框架，通过稳定化、平衡化和结构化三个互补模块，克服了RVFL网络中极端隐藏激活值、直接链接冗余信息以及岭正则化忽视特征相关性等缺陷，实现了稳定、平衡且结构化的浅层与集成深度随机化学习。 |
| [^281] | [Generative Diffusion Surrogate for Atomistic Cyclic Fracture at SiC-SiC Bonded Interfaces](https://arxiv.org/abs/2612.27316) | 该研究提出了一个基于扩散生成模型的代理框架，仅凭初始微观结构图像即可一次性预测多晶SiC-SiC键合界面在循环拉伸载荷下的原子尺度裂纹演化全过程，大幅降低了分子动力学模拟的成本。 |
| [^282] | [Miro: Predicted Covariates as an Internal Reference for Forecast Revision in Time Series World Models](https://arxiv.org/abs/2612.27313) | Miro时间序列世界模型将预测协变量作为内部参考，通过卡尔曼式增益更新预测协变量并据此修正目标预测，在五个任务上降低了MSE。 |
| [^283] | [LeShell: Planning on the Gaussian Shell of LeWorldModel](https://arxiv.org/abs/2612.27309) | 该论文发现LeWorldModel的冻结嵌入即使在高斯壳层距离饱和平台上仍保留可恢复的时间进展信息，并据此提出LeShell——一种无需世界模型重训练、奖励或在线交互，通过动作提议束搜索和进展估计从离线轨迹中学习目标导向规划的离线潜在规划器。 |
| [^284] | [Gated multi-view prototype learning with an implicit graph representation for seizure onset zone localization](https://arxiv.org/abs/2612.27307) | 该论文提出SMANet模型，通过门控多视图原型学习将原始波形与Morlet时频特征统一到隐式二部图表示中，利用秩至多32的半正定核高效计算通道相似度，在癫痫发作起始区定位上取得0.855的AUROC，显著优于原始波形基线的0.740。 |
| [^285] | [Gx: Prefix-Coded Floating-Point Words with a Fitted Per-Tensor Precision Allocation](https://arxiv.org/abs/2612.27294) | 本文提出Gx前缀编码浮点格式族，通过Kraft不等式约束的逐张量尾数位自适应分配，可逐位精确兼容fp4至bf16等标准格式，在存储位数减半的情况下误差低于同尺寸IEEE格式，并使峰值解码内存降低47-49%。 |
| [^286] | [Fuzzy Join of Data with Shared Features](https://arxiv.org/abs/2612.27291) | 本文受关系数据库连接操作启发，提出了一种“模糊连接”算法，通过共享特征利用辅助数据，将数据集连接扩展至非索引键列并允许非精确匹配，从而有效提升分类性能。 |
| [^287] | [Reliable Activation Steering under Sampling](https://arxiv.org/abs/2612.27282) | 该论文指出六种现有激活引导方法在重复采样下均不可靠，并提出一种基于强化学习的新方法，联合优化引导方向和逐token调节引导强度的小型MLP，在不损害良性输入表现的前提下显著提升引导的可靠性。 |
| [^288] | [Toward Wireless Foundation Models: Architecture, Training Pipeline, and Case Study](https://arxiv.org/abs/2612.27269) | 针对无线基础模型面临的模态异构、任务多样和跨场景适应三大挑战，本文提出了一个包含真实与合成数据协同引擎、多模态编码器与融合模块的设计框架，将多模态输入映射至统一共享表示空间以实现泛化能力。 |
| [^289] | [Monthly Rainfall Forecasting Using Dynamic Bootstrap-Weighted Ensemble of Extreme Learning Machines with Mean Generating Function and Principal Component Analysis](https://arxiv.org/abs/2612.27266) | 提出了一种融合均值生成函数重构、主成分分析降维、动态Bootstrap重采样与自适应提升的动态Bootstrap加权集成极限学习机（DBW-ELM），在广西月降雨预测中显著优于ELM-AdaBoost、Voting-ELM、XGBoost和LSTM，测试RMSE降低44.1%。 |
| [^290] | [Understudy: Training-Free IP Protection for Text-to-Image Generation by Reference-Based Early Audit and Escalating Repair](https://arxiv.org/abs/2612.27258) | Understudy提出了一种免训练的文本到图像IP保护方法，通过在生成早期利用少量IP参考图像审计候选图像、并仅按需最小限度地修改提示词进行递进式修复，从而在阻止受保护IP生成的同时不影响与IP无关的输出。 |
| [^291] | [Channel-State-Aware Decoder Routing Using Conformal Prediction](https://arxiv.org/abs/2612.27253) | 该论文提出了一种由轻量级分类器与共形预测层构成的信道状态感知解码器路由方法，借助单一可解释参数和统计保证，根据时变信道自适应地在解码性能与资源占用之间选取最优工作点。 |
| [^292] | [A Linear Reparameterization of PROMETHEE I and II Methods, with Applications to Achievable Flow Scores and Robust Ordinal Regression](https://arxiv.org/abs/2612.27252) | 本文提出了一种PROMETHEE I/II方法的线性重参数化表述，借此刻画了可达流分数集合的结构性质，并表明存在帕累托有效方案无法被唯一排在首位的情况。 |
| [^293] | [KAN-WiFi: Benchmarking Kolmogorov-Arnold Networks for Wi-Fi CSI-Based Human Activity Recognition](https://arxiv.org/abs/2612.27242) | 该论文提出了首个针对Wi-Fi CSI人体活动识别任务的KAN基准测试KANWiFi，系统评估了十种KAN变体，结果表明KAN在不同数据集上表现不一致，且并未显著优于MLP、1D CNN等传统模型。 |
| [^294] | [Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning](https://arxiv.org/abs/2612.26994) | 本文以连续时空策略优化的统一视角剖析逆过程、正过程和混合正逆过程三大扩散强化学习范式的内在机制、根本局限与设计权衡，并据此提出了让扩散强化学习高效、稳定、可扩展的实践方案。 |
| [^295] | [Gauge Freedom as a Numerical Design Variable](https://arxiv.org/abs/2612.26990) | 该论文证明可以刻意利用速度场的规范自由度来提升数值采样精度——例如通过旋转将 Runge-Kutta 协方差近似的收敛阶数提高一阶，以及通过沿密度等值线的扰动在八步欧拉法后将平方 Wasserstein 距离降低近五个数量级。 |
| [^296] | [SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language ModelsZuowei Zhang, Xiaotian Li, Siyuan Li, Te Sun, Shipeng Luo, Chenghao Sun, Hanbo Song](https://arxiv.org/abs/2612.26528) | SinkLoop通过将前四个位置固定为完整深度、用不实际生成的per-head pre-RoPE缩放平移（在Triton内核内即时应用）将背景KV映射到深循环，并仅对问题关注的约10% token惰性加深，解决了浅层预填充KV复用错置注意力汇聚点（attention sink）的问题，从而大幅降低循环深度语言模型的长上下文预填充开销。 |
| [^297] | [FieldForge: A Pretraining and Post-Training Framework for Flow-Based Crystal Generation](https://arxiv.org/abs/2612.26436) | FieldForge提出了一个将预训练、监督微调和强化学习统一于单一基于流的晶体生成器的训练框架，利用稳定性、新颖性和多样性奖励生成热力学稳定且新颖的晶体。 |
| [^298] | [Stable Sample Compression and Recursive Teaching at Finite Littlestone Dimension](https://arxiv.org/abs/2612.25536) | 本文证明了对于VC维为 $d$ 且Littlestone维数有限的二元假设类，稳定标记样本压缩与有限类递归教学具有公共上界 $O(d\log^3(2+\ell/d))$，并通过查询树构造给出证明，同时将稳定性与排序要求成功分离。 |
| [^299] | [Observation-Adaptive Spatiotemporal Positional Encoding: A State-Space Perspective](https://arxiv.org/abs/2612.24951) | 该论文提出了一种基于状态空间模型的观测自适应时空位置编码，通过从含噪观测中估计系统自身状态变化的幅度并累积成内蕴时间坐标，克服了传统时钟时间无法反映物理系统状态变化程度的关键局限。 |
| [^300] | [How Feedback Granularity Shapes Sample Thresholds for Average Precision](https://arxiv.org/abs/2612.24073) | 该论文刻画了反馈粒度（每条记录揭示的正样本子集大小分布 R）如何决定达到相同平均精度提升所需的样本量：当采样率 c 不超过阈值 1/𝔼[R(R−1)] 时，期望 AP 相对极小极大极限 b=2/(p+1) 的超出量以 1/log n 的速度衰减，而超过阈值后衰减速度骤降为 log log log n/log log n，并给出了在后者情形下保证超出量 Ω((log n)^(−1/3)) 的确定性多项式时间排序构造算法。 |
| [^301] | [Control First, Robustness Next: Decoupled Representation Learning for Visual RL Generalization](https://arxiv.org/abs/2612.23883) | 提出STAR方法，将视觉强化学习泛化中的控制表示学习与鲁棒性表示学习解耦——先分离学习再进行对齐——从而避免两者之间的有害干扰，同时提升原始环境的控制性能和视觉分布偏移下的泛化能力。 |
| [^302] | [FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory](https://arxiv.org/abs/2612.23709) | FormalEcon 是一个基于 Lean 证明助手的多智能体 AI 系统，通过严格角色分工的专业化智能体协作，实现已发表经济理论的形式化验证以及无标准答案的开放性理论问题求解。 |
| [^303] | [Unsupervised Learning of Self-Consistent Dual Prices for Column Generation](https://arxiv.org/abs/2612.22972) | 本文提出一种无监督学习框架，通过训练神经网络预测自洽对偶价格（SCDP）来解决列生成中受限主问题的原始退化问题，并证明在精确自洽条件下该价格能保证平滑全对偶界的充分上升，从而在主问题目标停滞时也能有效缩小原始-对偶间隙。 |
| [^304] | [Multi-Agent Differentiable Simulators](https://arxiv.org/abs/2612.22657) | 该论文通过六项特征和四级确定性先验定义了多智能体可微分模拟器，使梯度学习仅作用于先验未确定的部分，并构建了在法国经济数据上零会计错误、毫秒级计算雅可比矩阵的 DABS 宏观-微观经济模拟引擎。 |
| [^305] | [The Dynamics of Channel Dominance in Looped Transformers](https://arxiv.org/abs/2612.21667) | 该研究追踪循环Transformer中隐藏通道激活峰值主导地位的动态变化，揭示了通道主导权在迭代传递间的竞争与转移机制，并证明操控早期循环中的特定通道方向能够因果性地决定后续循环的预测结果。 |
| [^306] | [Weight Footprints: Comparing Vision Networks Without Data](https://arxiv.org/abs/2612.21473) | 该论文提出“权重足迹”方法，利用网络的雅可比矩阵与曲率构建无需任何数据的二次映射描述，使任意架构的视觉网络之间无需共享图像即可直接比较。 |
| [^307] | [Trust-Aware Recommenders in Multi-Armed Bandits](https://arxiv.org/abs/2612.21285) | 该论文在多臂老虎机模型中引入了人类信任机制，证明了忽略信任的经典算法（UCB、MOSS、Thompson Sampling）可能导致信任崩溃并产生线性遗憾，并提出了一种在信任较低时暂时顺应人类偏好行动的信任感知策略以获得更好的遗憾上界。 |
| [^308] | [S-SURE: Recovering Multiple Forgotten Samples from Noisy Machine Unlearning](https://arxiv.org/abs/2612.20490) | 提出S-SURE遗忘反演攻击，将批量被遗忘样本的恢复建模为带噪盲源分离问题，利用ICA分离各样本贡献，从机器遗忘的检查点更新和梯度信号中重建多个被遗忘样本。 |
| [^309] | [Right Name, Wrong Address: VLMs Look Up Knowledge by What They See, Not What They Say](https://arxiv.org/abs/2612.20371) | 该论文揭示了视觉语言模型是通过感知实体的中层视觉表示（“地址”）而非其名称来检索知识的，并提出无需名称监督的ReAddress方法来移动该地址并从中读出名称，从而显著提升微调模型回答相关后续问题的能力。 |
| [^310] | [ByzPy: A Scalable Multi-Backend Actor System for Byzantine-Robust Learning](https://arxiv.org/abs/2612.20311) | ByzPy是一个可扩展的多后端Actor系统，通过去中心化节点调度、异构Actor池和统一通信通道，在可组合编程模型下将拜占庭鲁棒聚合、对抗攻击与分布式训练统一起来，实现了跨CPU、GPU和远程机器的高效异构分布式训练。 |
| [^311] | [Simulating Patient Trajectories at Health-System Scale with a Generative EHR Foundation Model](https://arxiv.org/abs/2612.19656) | 该研究基于Mass General Brigham超过600万患者的EHR数据预训练出生成式基础模型ETHOS，无需任何任务特定微调，即可通过模拟未来临床轨迹在43项急症护理风险预测任务上达到或超越43个专门构建的机器学习模型。 |
| [^312] | [Robotic Reward-R1: RL-Based Reward Model Training for World-Model-Driven VLA Policy](https://arxiv.org/abs/2612.19314) | Robotic Reward-R1是一个通过GRPO训练、先推理后打分的视频-语言奖励模型，无需领域内奖励训练即可替代世界模型驱动的VLA策略优化中的任务特定成功分类器，并在RoboRewardBench上将平均绝对误差从0.597降至0.499。 |
| [^313] | [Separating Batch Drift from User Awareness: Identification Limits and Interleaved Designs for LLM Audits](https://arxiv.org/abs/2612.19213) | 本文指出利用顺序API批次与小规模匿名对照来审计大模型“用户感知”行为存在统计陷阱，并在复现2026年Transluce基准确认AI研究员偏移主要结论成立的同时，揭示了三个识别极限，主张采用交错设计以分离批次漂移与用户感知效应。 |
| [^314] | [StackEvolve: Autonomous Optimization of AI Systems with Coding Agents](https://arxiv.org/abs/2612.16914) | 提出了StackEvolve——一个验证优先、目标无关的自主优化框架，让编码智能体在隔离环境中异步协作优化分布式AI系统，并通过静态检查、AB/BA基准测试、证据审查与整步回滚四道门控确保优化安全可靠，已无需修改地部署于verl、Slime和vLLM三个8-GPU系统。 |
| [^315] | [Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed](https://arxiv.org/abs/2612.16362) | 研究发现压缩记忆的高召回率并不能保证可修订性，笔记必须保留带标注操作数的规则（而非记录所选项）才能在前提改变后正确重算，并需通过隐藏探针将规则身份与答案准确性分开审计。 |
| [^316] | [Can we intervene in a Deep Learning Weather Prediction Model? --- Opportunities and Perspectives](https://arxiv.org/abs/2612.16160) | 本文首次将机制可解释性方法（线性探针与多种机制干预技术）应用于深度学习天气预报模型Aurora，以验证其内部是否学到了物理动力学，并探索无需重新训练即可直接修正预报的新途径。 |
| [^317] | [LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation](https://arxiv.org/abs/2612.14519) | LoopChem提出了一种参数高效的循环Transformer，通过连续步位置注入、层归一化再居中和CKA辅助训练目标，解决了分子SMILES生成中深层循环导致的表示对齐漂移与推导状态衰减问题。 |
| [^318] | [Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated](https://arxiv.org/abs/2612.14433) | 该论文审计了TOFU和FIUBench等机器遗忘评估基准，发现“遗忘”的判定取决于统计检验读取模型输出的数量——读取越少越容易判定遗忘成功，并揭示了这类基准将“检验未发现差异”直接推定为遗忘成立这一举证逻辑的根本缺陷。 |
| [^319] | [Benchmarking synthetic tabular data generators for structural coherence of behavioral and educational datasets](https://arxiv.org/abs/2612.13735) | 本研究创新性地提出以SEM内生源构念的综合得分作为目标变量来驱动合成数据生成器，并在PISA 2022与TIMSS 2023数据上基准测试了各类合成表格数据生成器对SEM测量、结构与推断特性的保留能力。 |
| [^320] | [Machine-Checked Single-Seed Procedural XOR and Complete Two-Input Boolean Expressivity in Lean 4](https://arxiv.org/abs/2612.10752) | 该论文在保留“单仿射线性阈值单元解决 XOR 至多 75% 准确率”这一经典不可能性定理的前提下，通过 Lean 4 形式化证明（27 个定理、零 sorry）并辅以高斯扰动实证，验证了仅由三标量种子 Θ=(c_x,c_y,s) 参数化的单一程序化边界神经元即可解决 XOR、XNOR 及全部 16 种双输入布尔函数，且无需任何隐藏层或存储权重矩阵。 |
| [^321] | [Persona Lives in the Window: Activation Forgets, Text Remembers](https://arxiv.org/abs/2612.09642) | 本文通过干预实验证明，对话人格的漂移仅存在于上下文窗口的文本中而非模型隐藏状态中（激活扰动会被遗忘，写入文本可携带、覆盖或复位人格），并提出一个单参数追踪定律来预测人格复位动力学，其参数能以4倍之差区分不同模型架构。 |
| [^322] | [When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs](https://arxiv.org/abs/2612.09633) | 该论文发现指令微调大语言模型在面对空输入或无任务输入时，其内部状态会收敛到一个可测量、线性可分且具有因果承载作用的“默认助手模式”方向，该方向能直接决定模型的输出行为。 |
| [^323] | [Reading and Writing: Testing Natural Language as a Causal Channel for Refusal](https://arxiv.org/abs/2612.08720) | 本研究验证了自然语言可充当因果通道：通过自然语言自编码器的写回机制，人工撰写或由NLA读取构建的句子方向能在大模型第20-21层显著改变安全拒答行为，且不损害任务性能。 |
| [^324] | [Governing Model Weight Files: Identity, Declared Edits, Revision Records and a Runtime Watch](https://arxiv.org/abs/2612.08178) | Selvedge 是一个不依赖任何 GPU 库或机器学习框架的 Rust 工具包，通过文件身份记录、变更报告与声明式字节级编辑、带强制规则的修订账本以及运行时监控，为 GGUF 和 safetensors 模型权重文件提供完整的治理能力。 |
| [^325] | [InvDesTool: A Toolkit for Inverse Design of Inorganic Crystals](https://arxiv.org/abs/2612.07421) | InvDesTool是一个开源Python工具包，通过统一接口整合多种预训练晶体生成模型，简化了基于成分的晶体结构预测与从头生成的逆向设计研究流程。 |
| [^326] | [Rank as a memory dial: structure and limits of low-rank echo state networks](https://arxiv.org/abs/2612.05144) | 该论文揭示了低秩回声状态网络中递归矩阵的秩 $r$ 如同“记忆旋钮”：它将线性记忆容量严格限制在 $r+d_{\mathrm{in}}$ 以内，并将闭环生成信号的维数限制在 $r+d$ 以内，而与神经元总数 $N$ 无关。 |
| [^327] | [StratEdit: Curing Overthinking via 0.3% Weight Edits Without RL](https://arxiv.org/abs/2612.04220) | StratEdit是一种无需强化学习、零推理开销的静态权重编辑方法，仅通过单次校准更新编辑不到0.3%的权重，即可将推理模型的思考长度削减57%，有效治愈过度思考问题。 |
| [^328] | [Auditing VideoQA Benchmarks](https://arxiv.org/abs/2612.02628) | 本文提出基于格莱斯合作沟通四准则的审计指南，系统性地识别视频问答基准中错误标签、多重正确答案、无正确答案以及无需视频理解即可作答的无效样本，以提升基准对模型能力的评估效度。 |
| [^329] | [Reusable Latent Reward Interfaces for Diffusion Alignment](https://arxiv.org/abs/2612.02052) | 该论文提出由LATENT CRITIC和LATENT BRIDGE组成的可复用潜变量奖励接口，能够直接在任意噪声水平的扩散潜变量上进行无需解码的人类偏好评估，并将异构潜变量空间对齐到共享规范表示，从而免去针对每种扩散架构重复进行大规模偏好训练的成本。 |
| [^330] | [Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case](https://arxiv.org/abs/2612.01230) | 本文首次确定了半离散情形下小批量最优传输中期望批量计划与总体最优计划之间误差的精确渐近速率，证明平方 2-Wasserstein 误差乘以 $k^{3/2}$ 收敛到由 Laguerre 单元、源密度与对偶权重协方差决定的显式常数 $4\Lambda/(3\sqrt{\pi})$。 |
| [^331] | [FlowSplat: Global Gaussian Allocation for Sparse-View Reconstruction Using Normalizing Flows](https://arxiv.org/abs/2611.41893) | 提出FlowSplat，利用归一化流建模以场景为条件的3D空间连续分布，仅凭渲染损失端到端训练（无需3D监督），为稀疏视图前馈重建实现全局高斯基元分配。 |
| [^332] | [Asymmetric Activations Keep Sinking Preactivations: A Mechanism of Plasticity Loss in MLPs and CNNs, with the kunekune Activation](https://arxiv.org/abs/2611.40882) | 该论文提出了一个统一机制，解释持续学习中的可塑性丧失：任务切换产生的梯度经由输入均值、偏置和上游信号路径使预激活均值在非对称激活下持续下沉为负值，导致激活导数消失与单元线性化，并提出kunekune激活函数来缓解这一问题。 |
| [^333] | [Explicit authorization scope improves LLM-based permission checking in coding agents](https://arxiv.org/abs/2611.39420) | 研究发现编码智能体中基于自然语言请求的权限检查会错误批准54%–93%的超范围操作且无法靠更强模型或更多上下文弥补，而显式指定授权范围能显著改善基于LLM的权限检查效果。 |
| [^334] | [Object-Flow Machine Learning: Operation-Level Surrogate Modeling for Self-Driving Laboratories](https://arxiv.org/abs/2611.36987) | 提出对象流机器学习（OFML）框架，将实验协议表示为以操作为节点的有向无环图，通过跨协议共享操作级模块，实现无需中间输出观测即可预测新协议结果的操作级代理建模。 |
| [^335] | [G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning](https://arxiv.org/abs/2611.36935) | 提出G-Skill框架，将智能体积累的经验表示为持久的任务特定状态转移图，无需额外语言模型生成即可从图结构中提取双粒度的任务技能与步骤技能，并通过新增回合持续就地演化精炼技能。 |
| [^336] | [Improved Regret in Adversarial MDPs via Model-Free Self-Normalized Policy Optimization](https://arxiv.org/abs/2611.36067) | 本文提出SN-PO——一种更简单的无模型自归一化策略优化算法，在表格型对抗MDP中以 $O(SA)$ 内存实现 $\widetilde O(H^{7/4}\sqrt{SAK})$ 的遗憾界，改进了此前结果的时域依赖并去除了附加项，同时在聚合反馈下首次实现了 $\sqrt S$ 依赖的遗憾界。 |
| [^337] | [Efficient Inference for Distributional Treatment Effects with Partially Observed Outcomes](https://arxiv.org/abs/2611.35570) | 该论文针对替代结果完全可观测但主要结果仅有子样本可观测的场景，提出了一种结合替代信息的交叉拟合估计量，实现了分布处理效应的高效半参数推断，并给出高斯过程极限、均匀置信带与半参数效率界。 |
| [^338] | [Can image generation help visual reasoning? An empirical study](https://arxiv.org/abs/2611.34935) | 这项实证研究发现，通过生成辅助图像来帮助视觉推理在大多数情况下反而会降低性能——在13组视觉语言模型与生成器的配对实验中平均准确率下降3.7个百分点，十个任务中九个出现下降——挑战了“多模态模型可以用图像思考”的假设。 |
| [^339] | [Online V-Learning with Adaptive Longitudinal Data](https://arxiv.org/abs/2611.32947) | 本文针对移动健康中策略在线批量更新所导致的自适应收集、患者轨迹相依的数据，在可变确定性批次大小设定下建立了V学习的统计理论并证明了一致性。 |
| [^340] | [Predicting Rare-Mode Collapse in Recursive Generative Training from Single-Generation Calibration](https://arxiv.org/abs/2611.30897) | 该论文提出一种解耦框架，仅凭单代生成的条件校准即可闭式预测递归生成训练中稀有模式的多代坍缩概率与运行风险边界，从而避免了代价高昂的多代穷举模拟。 |
| [^341] | [Video-as-Weights: Compiling a Video Once into Parametric and Token Memory](https://arxiv.org/abs/2611.28221) | 提出Video-as-Weights方法，无需预先知道问题即可将视频一次性编译为冻结解释器VLM的LoRA权重与前缀令牌记忆，既大幅节省显存，又能通过大模型向小模型的知识迁移提升小模型的视频理解能力。 |
| [^342] | [JevRisk: Zero-Shot Financial Risk Assessment with a Language Decision Model](https://arxiv.org/abs/2611.26999) | JevRisk提出了一个基于语言决策模型的零样本金融风险评估系统，通过遵循金融监管指南用代码计算精确风险指标，摆脱了对人工标签的依赖，并能在不同客户和风险类型间泛化。 |
| [^343] | [Active Feature Acquisition by Distilling an Oracle Teacher](https://arxiv.org/abs/2611.26598) | 该论文提出OracleImitator，首次显式构建了一个按候选特征对下游预测器误差影响进行排序的神谕教师，并通过软目标模仿将这一排序蒸馏为可部署的主动特征获取策略，在多模态医疗诊断和AFABench基准上于整个预算范围内匹配或超越现有方法，恢复约90%的可达准确率增益。 |
| [^344] | [Reversing the text is not reversing the path: a fixed-text measure without a zero, and an assembly-order comparison that vanishes identically](https://arxiv.org/abs/2611.23049) | 该论文指出单篇固定文本上的逆转比较度量（拟“熵产生”）缺乏由定理保证的零点，并利用在全部 n! 种句子排列下评分所得到的精确反对称性 Δ(π) = −Δ(π∘rev) 为其赋予零点，证明基于文本逆转的组装顺序比较恒为零，进而以作者排布的无量纲有界中位秩作为文本组织程度的替代度量。 |
| [^345] | [SADL: On the Demand-Supply Geometry of Representation Collapse](https://arxiv.org/abs/2611.21596) | 该论文揭示了JEPA中表征坍缩的供需机制——投影器移除共享成分后导致编码器供给的表征差异不足，并提出SADL方法仅在供给不足时直接约束编码器，无需额外网络或参数即可防止坍缩。 |
| [^346] | [Disentangling Forgetting from Utility: Lightweight LLM Unlearning via Orthogonal Null-Space Projection](https://arxiv.org/abs/2611.17864) | UUE框架通过将参数更新投影到保留知识的正交左零空间并引入具有闭式解的凸无目标目标函数，实现了在不损害模型通用能力前提下的高效轻量级LLM知识遗忘。 |
| [^347] | [EgoX: Egocentric Cross-Embodiment Manipulation with Embodiment Dreaming](https://arxiv.org/abs/2611.16728) | EgoX提出了一种第一人称视角的跨具身学习框架，通过为每个观测和动作模态配置专用分词器与专家模块、共享Transformer主干，并借助仅在训练阶段使用的“具身梦境”未来状态预测目标，使通用操作策略能够有效利用人类、真实机器人和仿真智能体的异构演示数据。 |
| [^348] | [Asymmetric Multimodal Learning: The Alignment Redundancy Bound and Decomposed JEPAs](https://arxiv.org/abs/2611.16639) | 论文证明跨模态对齐在信息不对称下至多保留冗余信息原子而破坏模态独有与协同信息结构，并提出分解式JEPA（D-JEPA），通过分解各模态潜在空间来保留全部四类信息原子。 |
| [^349] | [Counterfactual Analysis of Extent Leakage from Annotation-Derived Prompts in Vision-Language Medical Image Segmentation](https://arxiv.org/abs/2611.13970) | 该论文通过反事实分析揭示了医学图像分割基准文本提示中的“范围泄漏”问题：标注派生提示包含从真值掩膜计算出的病灶大小、数量和位置信息，模型的性能提升主要依赖这种泄漏的范围信息，而非理解描述中的其他语义内容。 |
| [^350] | [Beyond the Log-Linear Frontier: Pre-Asymptotic Analysis of Finite-Budget Neural Scaling Laws](https://arxiv.org/abs/2611.13534) | 本文通过 Mellin-Barnes 谱分析与 KKT 对偶理论刻画了有限预算下神经缩放定律偏离对数线性前沿的机制，提出了基于 Aitken 差分的良态闭式缩放定律估计方法，以及基于注水原理的多域数据最优采样策略。 |
| [^351] | [Audited Gradients, Anchored Policies: Model-Based Reinforcement Learning for Efficient Flow Control](https://arxiv.org/abs/2611.13203) | 提出一种“梯度审计”机制，在基于代理模型的流动控制策略优化中，依据预先固定的接受准则将代理模型的动作梯度与高保真求解器的有限差分估计进行比对验证，从而在大幅降低计算成本的同时避免代理模型梯度误差导致的策略失效。 |
| [^352] | [Audit Before You Merge: Provenance, Probing, and Continual LoRA Composition](https://arxiv.org/abs/2611.10684) | 该论文提出在合并公开 LoRA 适配器前必须进行来源审计（基础模型匹配与非平凡增量范数检查）和无泄漏探测协议，并证明朴素合并会造成显著性能下降，而任务算术可将性能维持在未合并基础模型的标准误差范围内。 |
| [^353] | [From hydrological laws to catchment models: A process-based model matches deep-learning accuracy on three continents](https://arxiv.org/abs/2611.06382) | 该研究基于守恒、耗散和聚合三条水文定律构建简约流域模型CaRT，并通过AI代理辅助的假设驱动迭代细化得到CaRT+模型，在不使用日尺度神经网络的情况下于三大洲达到与深度学习相当的精度，证明物理定律约束的低维模型可以匹敌神经网络。 |
| [^354] | [An Information Budget for Label-Noise Memorization in Multilayer Perceptrons: What Does Statistical Complexity Track?](https://arxiv.org/abs/2611.04199) | 该论文提出基于信息分解的“信息预算”框架来量化多层感知机在标签噪声下记忆化噪声样本的比例与时机，并发现经过机会校正的记忆化度量能更可靠地刻画记忆化动态，而统计复杂度描述则提供了额外的表征维度。 |
| [^355] | [Online Class Posteriors for Interpretable and Controllable Discrete Diffusion](https://arxiv.org/abs/2611.03454) | 本文提出了一个在离散扩散中结合条件与无条件预测在线追踪类别条件后验的理论框架，该后验不仅动力学高度可解释，还可通过逻辑运算（与、或、非）实现对生成内容的精确控制。 |
| [^356] | [Dissecting Geometric Constraints in Grokking: Interaction-Dependent Acceleration in Modular Arithmetic](https://arxiv.org/abs/2611.03156) | 该论文通过析因实验证明，将残差流投影到单位球面并对读出行进行规范化这一几何约束，能将Transformer在模加法任务上的grokking成功率从近乎为零提升至接近100%，并将收敛速度提升9到35倍。 |
| [^357] | [FACET: Feasibility-Automaton Complete Enumeration and Truncation-Free Scoring of Molecular Formulas from MS/MS](https://arxiv.org/abs/2611.01352) | FACET通过可行性自动机完整枚举所有满足化学约束的候选分子式，将候选生成与排序选择解耦，从根本上避免了候选列表截断导致的正确分子式丢失问题。 |
| [^358] | [Jet-QSparse: Accelerating Agentic LLM Inference with 4-Bit Sparse Attention](https://arxiv.org/abs/2611.01022) | Jet-QSparse是一种免训练的4比特稀疏注意力方法，它将NVFP4紧凑缓存存储与Blackwell张量核心上的原生FP4查询-键计算相结合，在四个混合LLM上实现最高约1.94倍的解码加速，且在128块预算下未检测到精度损失。 |
| [^359] | [Optimization-based lane-changing trajectory planning in mixed traffic with embedded input convex neural networks](https://arxiv.org/abs/2610.38939) | 该论文提出一种数据驱动的优化框架，将输入凸神经网络（ICRNN与FICNN）作为安全与横向舒适度的代理模型嵌入基于贝塞尔曲线的轨迹规划器，以解决混合交通中网联自动驾驶车辆的换道轨迹规划问题。 |
| [^360] | [CFL-aware edge design for graph neural solvers of hyperbolic transport](https://arxiv.org/abs/2610.33769) | 该研究发现通过在图神经网络的边上引入显式的边局部CFL信号（涵盖方向、长度和波速等输运相互作用信息），能够显著提升GNN对双曲偏微分方程中激波和不连续现象的建模能力，即使在采用比训练时更大的时间步长时也能保持稳定。 |
| [^361] | [Augmentation-Guided Adversarial Training via Local Stability-Based Sample Selection](https://arxiv.org/abs/2610.33331) | 提出了AGAT框架，利用轻量级的增广局部稳定性评分（ALS）识别邻域不稳定的样本进行选择性对抗训练，从而在降低计算成本的同时提升对抗鲁棒性。 |
| [^362] | [Accordion: Elastic-Depth Inference via Fixed-Prefix Layer Looping](https://arxiv.org/abs/2610.32492) | 本文提出基于混合专家的模型Accordion，通过固定前缀层循环支持五种推理预算，并在预训练、监督微调和强化学习全流程中无需跨预算一致性目标即可在不同推理预算下保持强劲性能。 |
| [^363] | [Decision Making and Ride Comfort Evaluation Based on Lane-Change Prediction for Autonomous Vehicles](https://arxiv.org/abs/2610.30528) | 本研究提出将基于知识图谱嵌入和贝叶斯推断的换道预测方法集成到自动驾驶决策中，可提前3-4秒预判周围车辆的换道行为，相比反应式驾驶策略有效避免了碰撞并改善了乘坐舒适性。 |
| [^364] | [Reconstruction differences rival individual differences in the fly compass connectome and break trained circuit models](https://arxiv.org/abs/2610.29205) | 该研究发现果蝇头朝向（罗盘）连接组中由重建流程差异（如突触检测方法）造成的回路变化可与不同果蝇个体之间的生物学差异相媲美，说明基于连接组训练的回路模型依赖于其构建所用的特定重建版本。 |
| [^365] | [Tree-Aware Posterior Distillation for Long-Horizon Agentic Reinforcement Learning](https://arxiv.org/abs/2610.23181) | 本文提出TreeOPSD，一种无需评论家的树感知后验自蒸馏框架，通过将树结构回放批次转化为有限的后验自蒸馏目标，同时解决长时程智能体强化学习中的稀疏信用分配与策略陈旧问题。 |
| [^366] | [OntoAct: Hypothesis-Based Neuro-Symbolic Agents through Ontological Abstraction](https://arxiv.org/abs/2610.21983) | OntoAct通过本体抽象将经验转化为可复用的知识公理，让大语言模型提出假设和动作、由符号验证器检验证据并动态更新评估，从而实现跨情境的知识复用与假设驱动的决策，并配套发布了用于诊断修复工厂隐藏故障的Tacit-FLE基准。 |
| [^367] | [Single-stage joint diffusion of sky images and clear-sky index for ultra-short-term irradiance forecasting: what the frame-to-irradiance stage discards](https://arxiv.org/abs/2610.21795) | 该论文提出一种在单一扩散过程中联合去噪未来天空图像与晴空指数的单阶段辐照度预测模型，省去了传统两阶段设计中的独立回归器且无需实测辐照度输入，在仅有相机的站点上实现了超越十二个基线配置的超短期辐照度预测性能。 |
| [^368] | [MAEM: Mitigating Recency Bias via a Replay-Free, Capacity-Controlled Dynamic Mixture of Experts for Class-Incremental Graph Learning](https://arxiv.org/abs/2610.20238) | 提出MAEM框架，通过为每个新会话训练并冻结专用专家、以无重放且容量受控的动态专家混合方式进行路由，从而在无需任务标识的情况下缓解类增量图学习中的近期偏差与灾难性遗忘。 |
| [^369] | [OneShot: Label-Efficient Detector Weighting for Time Series Anomaly Detection](https://arxiv.org/abs/2610.16219) | ONESHOT仅需一条人工确认的异常标签即可为检测器池进行软加权，在单变量和多变量时间序列上的表现超越了最强单一检测器、池平均方法，甚至超越了在确认事件上挑选最佳检测器的策略。 |
| [^370] | [PsyBer-Agent: A Psychology-Driven User Agent for Recommender Systems](https://arxiv.org/abs/2610.13989) | 该论文提出 PsyBer-Agent，一个心理学驱动的推荐系统用户模拟器，通过 Psy-Engine 以三个演化的潜在状态建模疲劳、情感与偏好变化等用户动态，并利用非平衡 Gromov-Wasserstein 最优传输将模拟轨迹与真实日志轨迹对齐，从而在无需微调骨干 LLM 的情况下实现长期闭环交互的逼真模拟。 |
| [^371] | [Trajectory Prediction for Autonomous Driving in Road Construction Zones Using Human-in-the-Loop Driving Data](https://arxiv.org/abs/2610.12747) | 该论文构建了首个针对道路施工区域的多模态驾驶数据集WZDrive-Data，并提出了多模态自车轨迹预测器WZDrive，有效解决了施工区域车道布局临时变化导致的车辆轨迹难以预测的难题。 |
| [^372] | [EntroPrefill: Renyi-Guided Context Pruning with Conditional Stability Guarantees for Retrieval-Augmented Generation](https://arxiv.org/abs/2610.09757) | 该论文提出 EntroPrefill，一种由 Renyi 熵引导、带显式注意力质量约束的预填充中期上下文剪枝方法，为检索增强生成提供了可计算的 token 删除上界、自适应剪枝层下依然有效的有限样本观测保证，以及带有显式 Lipschitz 常数的条件 Transformer 扰动稳定性界。 |
| [^373] | [Complementary Supervised and Self-Supervised Representations for Out-of-Distribution Graph Learning](https://arxiv.org/abs/2610.07628) | 该论文提出Co-Train和Dual-Space Retrieval两个骨干无关的框架，将自监督表示作为监督学习的互补信号，分别在训练和推理阶段进行融合，从而提升图神经网络在分布外节点分类上的泛化能力。 |
| [^374] | [Scale-Invariant Training for Time Series Foundation Models](https://arxiv.org/abs/2610.07324) | 论文揭示了对仿射缩放（如ReVIN）进行逆变换会使各序列梯度被乘以b^p、使序列尺度成为隐含的重要性权重并导致高尺度序列主导训练的“尺度污染”问题，并证明直接在缩放后的目标上计算损失即可实现尺度不变的训练。 |
| [^375] | [FlashCart: Fast Cartesian Tensor Products for Equivariant Interatomic Potentials](https://arxiv.org/abs/2610.06409) | FlashCart 通过自动生成的 GPU 融合内核与递归压缩等变特征的架构，实现高效的笛卡尔张量积计算，证明提升相关阶数比扩大网络规模更能高效提高等变原子间势的精度。 |
| [^376] | [MAGIC: Topology-Aware Analytic Graph Few-Shot Class-Incremental Learning](https://arxiv.org/abs/2610.04963) | MAGIC是一种无需重放的图少样本类增量学习框架，通过将冻结的图表征主干与闭式解析持续学习相结合，并利用从基础图学习到的拓扑先验，来缓解新类别过拟合并应对跨会话边引起的表示漂移。 |
| [^377] | [Metropolis-Hastings Dominates Importance Resampling for Policy Composition](https://arxiv.org/abs/2610.03480) | 本文证明在任意采样预算下，基于 Metropolis-Hastings 的迭代校正方法产生的输出分布（以任意凸 f-散度衡量）都不劣于重要性重采样（SIR），从而为解码时策略组合中 MH 的理论优势提供了保证。 |
| [^378] | [FastCI: Efficient GPU-Intensive CI for LLM Training Frameworks](https://arxiv.org/abs/2610.01967) | FastCI通过利用运行时证据选择并剪枝测试、优先调度高风险测试以及优化测试工作负载，显著提升了大语言模型训练框架中GPU密集型持续集成的效率。 |
| [^379] | [Same Reward, Different Skills: When Multimodal RL Learns to Look](https://arxiv.org/abs/2610.01908) | 论文提出“视觉可解性”设计规则，要求视觉证据对正确答案必不可少且任务保持可学习，在反事实坐标场景上用标准GRPO训练的7B模型将目标发现准确率从0.425提升至0.875。 |
| [^380] | [Selection-Based Structured Reasoning: Toward Efficient Multimodal Search Agents](https://arxiv.org/abs/2610.01892) | 提出基于选择的结构化推理框架SSR，将开放式推理生成转化为从预定义推理候选中的似然选择，并借助共享上下文KV缓存实现并行评分，从而大幅提升小模型多模态搜索智能体的推理效率。 |
| [^381] | [DriftOPD: Sequence-Level Reverse-KL Distillation for One-Step VLA Policies](https://arxiv.org/abs/2610.00317) | DriftOPD提出了一种无需教师和回放的序列级在线策略蒸馏框架，通过将序列级反向KL散度分解为片段级反向KL项与未来势能项，实现了对连续VLA动作专家的单步蒸馏训练，兼顾了长时程任务成功而无需昂贵的真实机器人闭环交互。 |
| [^382] | [Backward-State Policy Is Part of the Learning Algorithm](https://arxiv.org/abs/2609.39813) | 论文提出低精度训练中反向传播读取张量的后向状态策略（复用舍入值、原始值或重新舍入）并非仅仅是内存与精度细节，而是学习算法本身的一部分，且副本精度和最终损失都无法作为判断其正确性的依据。 |
| [^383] | [Do Agent Benchmarks Do What They Say? An Executable-Contract Audit of Tool-Using Agent Environments](https://arxiv.org/abs/2609.37315) | 该论文提出将工具接口声明视为可执行契约来审计工具使用型智能体基准测试，发现基准测试盲目信任模拟工具的执行结果，并揭示了现有审计方法对隐藏在分数之下的工具缺陷普遍存在漏检问题。 |
| [^384] | [Neural Constitutive Learning for Generalized Reaction-Diffusion Systems](https://arxiv.org/abs/2609.37113) | 该论文提出NCL-MCT求解器，通过学习仅依赖当前密度的本构响应（迁移率、热力学驱动力和相对反应速率），并将其嵌入统一的质量-压缩-输运时间积分器，实现了对相场、退化输运、局部反应和多物种耦合等广义反应扩散系统的跨初始条件与时间跨度的泛化求解。 |
| [^385] | [Channel-Dependent State Space Model for Multivariate Time Series Forecasting](https://arxiv.org/abs/2609.36453) | 提出Chameleon，一种通道依赖的状态空间模型，通过将选择性SSM与卡尔曼滤波器结合，利用其缺失的测量更新机制实现变量间数据依赖的细粒度交互，在保持线性复杂度的同时实现稳健的多元时间序列预测。 |
| [^386] | [ViBR-WM: Visual Bayesian Regression for World Modeling](https://arxiv.org/abs/2609.33844) | ViBR-WM 通过可解释回归融合视觉特征、物理历史和协变量，借助视觉压缩与贝叶斯变量选择实现高效预测，在物体运动、植被绿度和太阳能发电等四个任务上均超越了现有主流世界模型的物理目标预测精度。 |
| [^387] | [MoGround: Measuring and Mitigating Modality Distraction in Vision-Language Models](https://arxiv.org/abs/2609.33431) | 提出MoGround数据集，通过保证每个问题恰好可由单一模态回答来测量视觉-语言模型的模态干扰现象，发现干扰程度与模态基础强度呈负相关，并据此提出了有效的缓解方法。 |
| [^388] | [A Journey to the Edge of Stability](https://arxiv.org/abs/2609.32290) | 该论文证明了低学习率下的学习动态普遍遵循与优化器无关的连续时间梯度流，并将优化器依赖性揭示为高学习率下的涌现现象，通过把优化器建模为因果梯度滤波器并分析其根轨迹动态，解释了学习动态何时以及如何从共同的梯度流中分支分化。 |
| [^389] | [On Growth and Form, and Function: Reusable Regulatory Handles Control Phenotypic Variation](https://arxiv.org/abs/2609.29755) | 该研究将低秩适配（LoRA）应用于预训练的神经细胞自动机，证明形态的大尺度连贯变化可以由固定调控网络上低维、可复用且可组合的“调控把手”来参数化控制。 |
| [^390] | [Image Fidelity is Not Field Fidelity: Joint Thermodynamic Reconstruction and Error Localization in Neural Tomography](https://arxiv.org/abs/2609.28868) | 该论文提出CoroNeRF方法，通过可微分原子发射渲染器从多视角、多谱线观测中联合重建三维电子密度和温度场，并证明跨随机种子不稳定性可作为推理时无需真值的局部物理场误差指标。 |
| [^391] | [Learning Collective Dynamics with Differentiable Gaussian Representations](https://arxiv.org/abs/2609.28405) | 本文提出可微高斯动力学（DGD），通过高斯混合表示、可微聚合和反馈循环三个组件，直接从总体计数数据中端到端学习集体响应动力学，并在真实数据集上取得优于DeepAR改进版本的联合行为预测性能。 |
| [^392] | [Non-Commutative State Tracking with Input-Dependent Low-Rank Updates in Mamba-3](https://arxiv.org/abs/2609.28273) | 通过在Mamba-3中引入输入依赖的秩一低秩反射更新，实现单个块内的非对角状态转移，从而支持操作顺序至关重要的非交换状态跟踪。 |
| [^393] | [Predicting Quantization Price for Selecting PTQ Configurations Before Deployment](https://arxiv.org/abs/2609.28270) | 该论文将权重空间后训练量化（PTQ）重构为部署前配置选择问题，用全精度模型的下游曲率为每层量化配置所诱导的输出误差协方差“定价”，从而在统一框架下于部署前预测并比较不同量化格式、粒度、量化器族、变换和比特位宽配置的优劣。 |
| [^394] | [Hill Sampling for Test-Time Scaling: A Simple and Better Alternative to Repeated Sampling, Evolution, and Training](https://arxiv.org/abs/2609.25510) | 该论文提出了一种简单的“山峰采样”方法——从冻结的大语言模型中反复采样候选程序编辑并保留当前最优程序作为后续采样的条件，无需复杂的进化搜索或测试时训练，就在圆填充问题上创下新的最先进水平，并在Erdős最小重叠问题上超越了AlphaEvolve。 |
| [^395] | [Learning Principal-Agent Contracts for Equitable Smallholder Carbon Farming under Moral Hazard and Adverse Selection](https://arxiv.org/abs/2609.20404) | 本研究将面向小农户的碳农业合同设计问题建模为POMDP，利用强化学习学习在道德风险与逆向选择下的动态利润最大化合同，以弥合碳计划难以惠及小农户的现实差距。 |
| [^396] | [ReLU Neural Network Approximation to Smooth Functional Operator: Dimensional Decay and Error Analysis](https://arxiv.org/abs/2609.15355) | 本文通过结合坐标截断、各向异性分割与局部泰勒逼近的构造性分析，证明在广义指数坐标衰减条件下，深度ReLU神经网络对无穷维希尔伯特空间上光滑泛函的一致逼近误差上界与基于伪维数的下界相匹配。 |
| [^397] | [Explaining Time Series Forecasting with Horizon-Resolved Attribution](https://arxiv.org/abs/2609.12639) | 该论文提出HRX即插即用框架，通过在时间序列预测解释中引入预测步长维度，为每个预测步骤生成独立的重要性归因图，突破了传统方法假设所有预测步骤依赖相同过去值的局限。 |
| [^398] | [Beyond Task Success: Stage-Wise Reliability of World Model Planning under Sensing Degradation](https://arxiv.org/abs/2609.07126) | 本文通过对世界模型规划器施加10种感知退化并进行跨阶段配对评估，揭示感知扰动的影响在表示、预测、规划偏好和物理结果各阶段间并非均匀传递，因此仅凭任务成功无法可靠评估世界模型规划的抗扰性能。 |
| [^399] | [Pushing the (Decision) Boundaries: Dynamically Calibrating Differentially Private Noise to Explainability in Federated Learning](https://arxiv.org/abs/2609.03851) | 提出XCal-FL算法，通过预测logit变化、反事实边距和显著性集中度三种互补信号，在联邦学习训练过程中动态校准差分隐私噪声，在保护隐私的同时保持模型解释的保真度。 |
| [^400] | [Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives](https://arxiv.org/abs/2609.01736) | 提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。 |
| [^401] | [Manifold-Aware General Coded Computing for Straggler-Resilient Distributed Computing](https://arxiv.org/abs/2609.00552) | 该论文提出一种流形感知的通用编码计算方法，通过在码设计中保留并利用输入数据的内在结构（而非像传统信源编码那样消除结构），实现抗滞后节点的分布式计算。 |
| [^402] | [The Road Taken: The Role of Optimizers at the Edge of Stability](https://arxiv.org/abs/2608.18415) | 本文提出了一种新的稳定性阈值公式，基于方向Hessian和梯度对齐分数，而非最大曲率模式，以更准确地描述优化器在稳定性边缘的行为。 |
| [^403] | [Training-Free Knowledge Transfer Across Model Scales through Activation-Guided Pruning](https://arxiv.org/abs/2608.13596) | 本文提出激活引导的剪枝合并框架（APM），无需训练即可通过任务条件激活图选择供体模型的关键部分并注入受体，实现跨模型规模的高效知识迁移。 |
| [^404] | [FLARE++: Low-rank attention with dynamic attention routing](https://arxiv.org/abs/2608.11519) | FLARE++通过动态输入条件路由取代固定潜在查询，实现了低秩注意力，在保持线性复杂度的同时提升了对输入的自适应性。 |
| [^405] | [Crowd-Sourced Geographies of Income: Using Google Maps Points of Interest as High-Frequency Proxies for Sub-Municipal Income Estimation in Sao Paulo, Brazil](https://arxiv.org/abs/2608.07871) | 该研究证明谷歌地图众包兴趣点的构成可以作为巴西圣保罗普查区家庭收入的高频、低成本估算代理，最优模型的R²达到0.66，且收入信号集中于少数典型的POI组合模式。 |
| [^406] | [When Does Latent Communication Pay? A Causal Audit of Relayed KV Caches in Multi-Agent LLMs](https://arxiv.org/abs/2608.04893) | 本文通过因果审计揭示，多智能体LLM中继KV缓存的性能收益仅当接收者需要发送者的私有信息时显著，否则其效果与随机缓存等价。 |
| [^407] | [One QK Channel, Many Sources: Tracing Low-Precision Attention Collapse](https://arxiv.org/abs/2608.02091) | 本文通过在注意力内外不同来源之间移动受控误差的因果实验，发现无论低精度故障源自何处，崩塌都经由同一QK通道发生，且仅修正QK即可在故障持续存在的情况下保持训练稳定，从而揭示了“故障来源不等于失败通道”的来源-通道分离现象。 |
| [^408] | [FedGD: Group-Debiased Federated Learning for Personalized Reward Modeling](https://arxiv.org/abs/2608.01556) | 该论文提出FedGD方法，证明在平衡偏好组条件下，无需按组分别初始化训练，单一FedAvg共享模型凭借其初始化的平坦性，仅需少量本地优化步骤即可个性化并超越为各偏好组单独训练的奖励模型。 |
| [^409] | [AutoCause: A Python framework that automates expert decisions in environmental time series causal discovery](https://arxiv.org/abs/2608.00198) | AutoCause是一个开源Python框架，通过自动化并记录环境时间序列因果发现中的各类专家决策（如方法选择、统计检验和证据解读），使不同数据集上的因果图结果可比较、可复现且可审计。 |
| [^410] | [MobiWave: Dispatch-Oriented Graph Wavelets and Drift-Guided Selective Optimization for Autonomous Fleet Rebalancing](https://arxiv.org/abs/2607.24365) | 提出MobiWave框架，通过面向调度的多尺度图小波模块分离并按价值加权不同尺度的交通模式，并结合漂移引导的层选择性优化，实现自动驾驶车队再平衡策略在出行漂移下的高效可靠适应。 |
| [^411] | [PathRIR: Physics-Guided Acoustic Path Selection and Late-Tail Compensation for Fast Room Impulse Response Simulation](https://arxiv.org/abs/2607.23293) | 该论文提出了一种物理引导的快速RIR模拟框架，通过剪枝不重要的镜像源路径并利用轻量级补偿网络预测晚期尾部能量，在保持物理可解释性的同时显著提升计算效率。 |
| [^412] | [Uncovering Latent Reasoning Strategies in Language Models](https://arxiv.org/abs/2607.17674) | 该论文提出一种潜变量分解方法，通过路由器将输入映射到潜在推理策略、由生成器按策略条件生成响应，从而将语言模型隐式纠缠的响应分布分解为显式的策略条件表示，并针对生成器不依赖潜在变量而导致的后验坍缩问题给出解决方案。 |
| [^413] | [Isotonic Conformal Inference](https://arxiv.org/abs/2607.16675) | 提出保序保形推断统一框架，利用保序预测器的水平集结构计算局部化保形分位数与p值，在预测和多重筛选任务中提供有限样本覆盖与错误率保证，同时避免反复的保序重拟合。 |
| [^414] | [SlimPer: Make Personalization Model Slim and Smart](https://arxiv.org/abs/2607.12281) | SlimPer针对推荐任务与生成式架构不匹配的问题，将个性化排序重构为对紧凑知识库的迭代细化，以固定大小的中间表示和每层O(N)的成本实现了模型深度与用户历史长度的解耦。 |
| [^415] | [Did We Actually Fix It? Per-Series Selection Inflates ROC-Based Metrics and Affiliation-F1 in Time-Series Anomaly Detection](https://arxiv.org/abs/2607.11969) | 本文揭示了一种被忽视的评估漏洞：在每个序列上多次运行并挑选最优结果的做法会显著夸大基于ROC的指标和affiliation-F1——几十个随机评分的最优者即可在许多UCR序列上达到最佳真实检测器90%的得分——而基于精确率的指标对该做法则更为稳健。 |
| [^416] | [Compressed Computation under $L^4$ Loss is likely Computation in Superposition](https://arxiv.org/abs/2607.04800) | 该论文以一个50个神经元的单隐层ReLU网络计算100个稀疏输入特征的ReLU作为玩具模型，表明在 $L^4$ 损失下训练的压缩计算很可能实现的是叠加态中的计算，为这一此前缺乏训练自发案例的现象提供了经由训练产生的模型。 |
| [^417] | [Kolmogorov Arnold networks (KAN) for aerodynamic prediction: a comparison with MLPs and GNNs](https://arxiv.org/abs/2606.27126) | 本文通过气动预测任务，系统比较了科尔莫戈罗夫-阿诺德网络（KAN）与MLP及GNN的性能，揭示了KAN在流体动力学代理建模中的优势与局限。 |
| [^418] | [Algorithmic Foundations of Deep Learning: Complexity-Theoretic Rates and a Characterization of Universal Approximation](https://arxiv.org/abs/2606.26705) | 本文提出神经网络应被视为计算模型，其复杂度由算法复杂度而非仅正则性决定，并给出基于电路计算框架的普适逼近表征。 |
| [^419] | [Embedding Foundation Model Predictions in Discrete-Choice Models with Structural Guarantees](https://arxiv.org/abs/2606.26432) | 本文提出一种两阶段适配器方法，通过将基础模型预测嵌入多项Logit模型，在保留结构保证的同时修正经济逻辑冲突，使时间价值等指标成为数学保证。 |
| [^420] | [Evidence consistent with feature-specific error correction in LLMs](https://arxiv.org/abs/2606.24964) | 该论文通过激活扰动实验首次实证验证了大语言模型中存在特征特异性的误差纠正机制，发现激活沿特征“纯”方向的鲁棒性低于混合方向，表明特征方向在模型中受到特权保护。 |
| [^421] | [ShipNet: A Geometric Deep Learning Surrogate for Real-Time Ship Hydrodynamics](https://arxiv.org/abs/2606.15356) | ShipNet是一种几何深度学习代理模型，可直接从船体几何和航速实时预测船体表面压力分布与远场自由面波浪形态，以极低的计算成本替代昂贵的CFD仿真，服务于大规模船舶设计参数探索。 |
| [^422] | [Do Cayley Graph Features Predict Finite-Group Solvability? Evidence of Generating-Set Dependence](https://arxiv.org/abs/2606.07619) | 该研究发现，使用归一化增长级数等显式结构特征的逻辑回归在预测有限群可解性方面优于图卷积网络，且预测性能高度依赖于生成集的选择方式。 |
| [^423] | [Learned Subspace Compression for Communication-Efficient Pipeline Parallelism](https://arxiv.org/abs/2606.05484) | 提出MAPL框架，将流水线并行中的阶段间激活压缩建模为在Stiefel流形上直接优化的可学习正交投影，取代现有方法固定的全局低秩子空间约束，在保证通信效率的同时避免了对模型表示能力的限制。 |
| [^424] | [Online Learning With Gradient-Variation Interval Regret](https://arxiv.org/abs/2606.03831) | 本文提出了首个能实现随梯度变化缩放的区间遗憾界的在线学习算法，通过简单高效的两层在线集成结构，在适应各种问题相关量的同时保持最坏情况下的极小极大最优速率。 |
| [^425] | [TGCell: Temporal Graph Learning for Modeling Cellular Dynamics](https://arxiv.org/abs/2605.28659) | 本文提出TGCell框架，通过配备扩散卷积和循环表示的时间图神经网络，对从单细胞转录组数据推断的动态演化基因调控网络进行建模，从而捕捉细胞发育过程中的时序调控动力学。 |
| [^426] | [Scaling World-Model Reinforcement Learning Through Diffusion Policy Optimization](https://arxiv.org/abs/2605.26282) | 该论文提出了MBDPO框架，通过扩散策略表示统一世界模型中的搜索与策略优化，解决了搜索与价值学习之间的结构性错位问题，从而实现可扩展的世界模型强化学习。 |
| [^427] | [AdvantageFlow: Regularized Advantage-Weighted RL in Flow Models](https://arxiv.org/abs/2605.26013) | AdvantageFlow是一种针对修正流模型的前向过程强化学习算法，通过优势加权预测损失结合滚动策略正则化来凸化目标并稳定优化，在文本到图像生成任务上与正向和反向过程RL算法相比表现出色。 |
| [^428] | [Learning Orthonormal Bases for Function Spaces](https://arxiv.org/abs/2605.19959) | 该论文提出将目标正交规范基视为正交群李流形上的点或路径终点，通过神经网络参数化由斜伴随积分算子支配的ODE生成子，从而在函数空间中学习可自适应问题结构的正交规范基。 |
| [^429] | [SpurAudio: A Benchmark for Studying Shortcut Learning in Few-Shot Audio Classification](https://arxiv.org/abs/2605.13672) | 该论文提出SpurAudio基准，利用音频中前景事件与背景环境的自然可分离性，系统研究少样本音频分类中的捷径学习问题，揭示了许多最先进的少样本方法会利用前景与背景间的虚假相关性，在背景上下文变化时出现严重的性能下降。 |
| [^430] | [ToolMol: Evolutionary Agentic Framework for Multi-objective Drug Discovery](https://arxiv.org/abs/2605.12784) | ToolMol提出了一种将多目标遗传算法与基于RDKit工具箱的智能体LLM操作器相结合的进化式药物设计框架，在多目标性质优化任务上实现了最先进的性能，能够发现类药、可合成且预测结合亲和力更强的配体。 |
| [^431] | [Optimization in Sparse 2D to Dense 3D Weakly Supervised Learning: Application to Multi-Label Segmentation of Large ex vivo MRI Data](https://arxiv.org/abs/2605.12753) | 本文提出了一种弱监督的稀疏2D到稠密3D分割框架（2D教师-3D学生），并系统分析了图像预处理、空间增强与软标签正则化等优化策略在大型离体脊髓MRI多标签分割中的差异化需求。 |
| [^432] | [Optimistic Dual Averaging Unifies Modern Optimizers](https://arxiv.org/abs/2605.11172) | 本文提出SODA框架，将Muon、Lion等现代优化器统一为乐观对偶平均的实例，并提供了一个无需权重衰减调参、可持续提升性能的实用优化器包装器。 |
| [^433] | [Why Diffusion Sampling Can Ignore Ambient Dimension: Rate-Distortion Bounds in KL and TV](https://arxiv.org/abs/2605.07969) | 该论文证明扩散模型的离散化采样误差由数据在目标分辨率下所携带的信息量（互信息，可用率失真函数刻画）决定，而非数据的环环境维度，并在总变差范数下得到了关于步数线性收敛的 O(I_Γ L/K) 误差界。 |
| [^434] | [Test-Time Compositional Generalization in Diffusion Models via Prototype Discovery](https://arxiv.org/abs/2605.07078) | 该论文提出通过在预训练扩散模型的学习分数函数上做梯度上升来自动发现可复用的原型（带噪分布的众数），无需预先给定的概念库或标签即可在测试时实现组合泛化。 |
| [^435] | [Self-Consolidating Language Models](https://arxiv.org/abs/2605.07076) | 提出自巩固语言模型（SCoL）后训练框架，让大模型通过生成文本更新指令自主选择更新自身的哪些 Transformer 层，并借助元强化学习在不断演化的模型状态上训练，从而将当前上下文持续写入模型权重，同时避免干扰先前已巩固的知识。 |
| [^436] | [Parallel Memristive-Friendly Reservoirs for Gradient-Free Long-Sequence Classification](https://arxiv.org/abs/2604.19343) | MARS 是一种动力学源自忆阻器增强-抑制模型、所有权重完全冻结、无需梯度下降或反向传播的并行深度储备池架构，仅通过岭回归训练线性读出层，即可在长序列时间序列分类任务上媲美 Mamba 等完全训练的序列模型。 |
| [^437] | [Symmetry Guarantees Statistic Recovery in Variational Inference](https://arxiv.org/abs/2604.18310) | 本文突破了以往针对具体问题的零散结果，建立了变分推断中对称性诱导统计量恢复的一般理论，从根本上刻画了对称性何时以及如何强制保证统计量的恢复。 |
| [^438] | [Prototype-Grounded Concept Models for Verifiable Concept Alignment](https://arxiv.org/abs/2604.16076) | PGCM通过将概念锚定到可作为明确证据的视觉原型上，使概念语义可直接验证并支持原型层面的人工干预，在与最先进概念瓶颈模型性能相当的情况下大幅提升了透明度、可解释性和可干预性。 |
| [^439] | [A Quantitative Definition of Intelligence](https://arxiv.org/abs/2604.10873) | 该论文提出了一个可操作的智能定量定义——用智能密度（正确回答问题数的对数除以描述长度）来衡量物理系统的智能，并证明了知晓某个领域的最小系统必然是迭代式的，而非单纯记忆式的。 |
| [^440] | [Equivariant Efficient Joint Discrete and Continuous MeanFlow via Mutual Conditioning for Molecular Graph Generation](https://arxiv.org/abs/2604.08189) | 提出了SE(3)等变的统一框架EQUIMF，通过共享几何图编码器实现分子拓扑与几何的互条件化，并结合连续与离散MeanFlow，实现高效且协调的分子图联合生成。 |
| [^441] | [Generalised Hierarchical Bayesian Segmentation with Multi-Sequence Hierarchies, and Irregular and Grouped/Latent-Group Designs](https://arxiv.org/abs/2603.14681) | 该论文提出了一个精确的层次贝叶斯多变点分割框架，通过累积充分统计量与和积/最大和递归，统一支持多序列层次结构以及不规则观测设计和分组/潜在组设计，可精确计算片段数后验分布、边界概率与最大后验分割。 |
| [^442] | [Generalizing Fair Top-$k$ Selection: An Integrative Approach](https://arxiv.org/abs/2603.04689) | 该论文将公平Top-$k$选择问题推广到多受保护群体并需最小化与参考评分函数偏差的情形，揭示了先前研究忽视的关键问题，并证明考虑该问题后即使面对二维数据集和较小的取值，问题也可能在计算上不可解。 |
| [^443] | [Bayesian Adversarial Privacy](https://arxiv.org/abs/2603.04199) | 该论文基于贝叶斯决策理论提出了一种新型量化隐私概念，在对抗性环境中建模披露决策的影响，并主张信息发布方应从先验视角而非数据条件视角做出披露决策。 |
| [^444] | [What Do Additional Model Responses Contribute to LLM Cascades?](https://arxiv.org/abs/2602.19509) | 本文通过回顾性研究Pyramid MoA系统发现，在决定是否将问题升级给更强模型时，让级联的选择器参考全部三个小模型的响应（而非仅指定模型的响应），可在相同的强模型调用率下平均提升1.19个百分点的准确率。 |
| [^445] | [Optimization-Free Graph Embedding via Distributional Kernel for Community Detection](https://arxiv.org/abs/2602.13634) | 该论文提出一种基于加权分布感知核的无优化图嵌入方法，首次显式融合节点分布与节点度分布两种特征，有效缓解邻域聚合方法的过平滑问题并提升社区发现效果。 |
| [^446] | [Muon in Associative Memory Learning: Training Dynamics and Scaling Laws](https://arxiv.org/abs/2602.05725) | 该论文从理论上证明Muon优化器通过矩阵符号预条件缓解了梯度下降在联想记忆学习中频率成分学习不均衡的问题，在无噪声情形下实现指数级加速，并在有噪声情形下展现出优于梯度下降的缩放效率。 |
| [^447] | [Generalizable Equivariant Diffusion Models for Non-Abelian Lattice Gauge Theory](https://arxiv.org/abs/2601.19552) | 该论文提出基于晶格规范等变卷积神经网络（L-CNN）并结合Metropolis调整退火朗之万算法（MAALA）的规范等变扩散模型，能够准确模拟非阿贝尔晶格规范理论，并在仅用单一系综训练的情况下出色泛化到更大的逆耦合常数和晶格尺寸。 |
| [^448] | [Reordering Stream Output for Group Fairness: Algorithms, Proofs, and Extended Experiments](https://arxiv.org/abs/2601.08976) | 该论文提出了一种通过重排序数据流输出来恢复滑动窗口上群体公平性的最优且高效算法，在真实数据集上实现高达99.3%的块级公平性提升，同时保持毫秒级延迟，适合实时部署。 |
| [^449] | [Physics-Informed Gaussian Process Regression for Solving Eigenvalue Problems of Linear Differential Operators](https://arxiv.org/abs/2601.06462) | 该论文提出一种基于协方差的物理信息高斯过程回归方法，通过增广约束算子同时编码控制微分方程与边界条件，并利用后验协方差的可计算谱指标来求解线性微分算子的特征值问题。 |
| [^450] | [The Kernel Manifold: A Geometric Approach to Gaussian Process Model Selection](https://arxiv.org/abs/2601.05371) | 该论文提出核流形贝叶斯优化，通过证明平方根Jensen-Shannon散度是一种度量并将其用于把组合核库嵌入连续欧几里得流形，从而以几何方式高效地解决高斯过程的核选择问题。 |
| [^451] | [Learning Relationship between Quantum Walks and Underdamped Langevin Dynamics](https://arxiv.org/abs/2601.01589) | 本文从Le Cam亏缺距离的角度揭示了带硬币量子行走与欠阻尼朗之万动力学之间的学习关系，将量子搜索算法的二次加速与经典梯度加速采样算法统一联系起来。 |
| [^452] | [Robust and Efficient Zeroth-Order LLM Fine-Tuning via Adaptive Bayesian Subspace Optimizer](https://arxiv.org/abs/2601.01452) | 本文提出BSZO，一种自适应贝叶斯子空间零阶优化器，通过卡尔曼滤波和贝叶斯推断融合多方向有限差分信息，实现了鲁棒高效的大语言模型微调，并在理论上将主导迭代复杂度降低约k倍。 |
| [^453] | [xGR: Efficient Generative Recommendation Serving at Scale](https://arxiv.org/abs/2512.11529) | 提出面向生成式推荐的服务系统xGR，通过优化大束宽解码与庞大物品空间下的排序开销，在大规模高并发场景中实现严格低延迟的高效服务。 |
| [^454] | [MaxShapley: Towards Fair Context Attribution for Generative Search](https://arxiv.org/abs/2512.05958) | 提出 MaxShapley 算法——Shapley 值的一种特例，通过可分解的最大-和效用函数在多项式时间内为生成式搜索中检索到的外部文档实现公平的信用归因，归因质量与完整 Shapley 计算相当但计算成本大幅降低。 |
| [^455] | [How Does RL Post-training Induce Skill Composition? A Case Study on Countdown](https://arxiv.org/abs/2512.01775) | 本文通过将Countdown任务中模型的解答解析为表达式树，发现RL后训练能诱导模型对子任务技能进行组合式复用（实现对更大规模和未见结构的分布外泛化），且技能习得的顺序由任务的组合结构决定。 |
| [^456] | [Your model's energy is not your experiment's: lifecycle accounting for retrained ML models](https://arxiv.org/abs/2511.08120) | 论文提出ECLAIR协议来测量再训练机器学习模型的运行能耗，并证明留出法与交叉验证的能耗估计存在系统性偏差，且无法通过与再训练策略无关的修正因子加以修复。 |
| [^457] | [Complexity Dependent Error Rates for Physics-informed Statistical Learning via the Small-ball Method](https://arxiv.org/abs/2510.23149) | 本文通过小球方法为物理信息统计学习建立了复杂度相关的误差率，回答了软惩罚与硬约束之间的权衡问题，并量化了引入物理知识相较于纯数据驱动方法所带来的统计增益。 |
| [^458] | [Chronologically Consistent Reasoning Models](https://arxiv.org/abs/2510.11677) | 该论文训练了27个年度版本（1999-2025）的时序一致80亿参数聊天与推理模型，严格限制所有训练阶段只使用各时点之前可获得的文本以消除前瞻偏差，其推理模型虽仅用数学问题训练，却在股票收益预测中取得2.05的多空夏普比率，远超关闭推理的模型与指令微调模型。 |
| [^459] | [Network-Optimised Spiking Neural Network for Topology-Mediated Early Congestion Warning](https://arxiv.org/abs/2509.23516) | 本文提出网络优化脉冲（NOS）单元——一种面向网络遥测的有界队列状态脉冲神经单元，通过图耦合使上游队列的证据影响下游警告，从而实现拓扑介导的早期拥塞预警。 |
| [^460] | [Chemical Priors for Deciding Where to Search Tackle Cold Starts in Bayesian Reaction Optimization](https://arxiv.org/abs/2509.08736) | ChemBOSS利用化学先验构建化学意义上的子空间并结合数据驱动的伪观测，将子空间级决策与点位级优化解耦，使贝叶斯反应优化在冷启动场景下收敛速度提升2.67倍。 |
| [^461] | [The Boundary of Quantum Advantage in Machine Learning: A Learning-Theoretic Review](https://arxiv.org/abs/2507.08379) | 本综述综合去量子化与经典可模拟性等多方面结果，提出可行量子机器学习必须满足的“三大支柱”必要条件，从而划定了机器学习中量子优势的边界。 |
| [^462] | [A fast algorithm based on differential inclusions for solving the lasso problem exactly without homotopy](https://arxiv.org/abs/2507.05562) | 本文提出一种基于微分包含理论的快速精确算法，无需同伦方法即可求解套索问题，数值精度可达机器精度，且在效率与准确性上均优于现有最先进算法。 |
| [^463] | [Stop Blaming Aggregation in Deep GNNs Based on Incomplete Evidence](https://arxiv.org/abs/2506.04653) | 本文指出图神经网络中的聚合机制因不完整的证据而被不公正地指责为限制网络深度的元凶，通过消融实验证明其负面影响被夸大，且使用标准深度网络技术即可成功训练深度GNN并从深度中受益。 |
| [^464] | [On Weak-to-Strong Generalization and f-Divergence](https://arxiv.org/abs/2506.03109) | 本文将弱到强泛化研究推广至 f-散度族，证明了学生与教师的风险差受其 f-散度分歧平方根的限制，从而揭示了“超越教师需要分歧而训练却惩罚分歧”这一核心张力，并刻画了可证明改进的条件。 |
| [^465] | [A universal policy wrapper with guarantees](https://arxiv.org/abs/2505.12354) | 提出了CALF-Wrapper方法，通过利用评论家估计在后备策略与强化学习基础策略之间进行选择，在理论上保证系统到达并维持在目标集内的同时提升控制性能。 |
| [^466] | [Exploring L2-Phase Transitions on Error Landscapes](https://arxiv.org/abs/2505.06597) | 本文通过将损失景观的里奇曲率与L2正则化驱动的深度学习相结合，建立了神经网络相变的统一框架，证明误差景观中的曲率变点与正则化引发的相变临界点完全一致。 |
| [^467] | [AI2STOW: End-to-End Deep Reinforcement Learning for Master Stowage Planning with Revenue Management under Demand Uncertainty](https://arxiv.org/abs/2504.04469) | 提出AI2STOW，一种在需求不确定性下将收益管理与主配载规划相结合的端到端深度强化学习方法，通过学习航段价格实现竞标价格运力控制、利用掩码狄利克雷策略与精确投影保证方案构造可行，并在推理时采用逐港口搜索采样提升决策效果。 |
| [^468] | [Incorporating graph neural network into route choice model](https://arxiv.org/abs/2503.02315) | 提出将图神经网络与递归logit模型相结合的新型混合模型，在提升路径选择预测精度的同时保持可解释性，并无需强假设即可放松IIA性质。 |
| [^469] | [Understanding and Rectifying Safety Perception Distortion in VLMs](https://arxiv.org/abs/2502.13095) | 本文揭示了VLM引入视觉模态后因模态引起的激活偏移导致系统性高估有害输入安全性的“安全感知扭曲”问题，并提出无需训练的ShiftDC方法，通过解耦和校准该激活偏移来恢复LLM骨干固有的安全对齐。 |
| [^470] | [General Coded Computing: Adversarial Settings](https://arxiv.org/abs/2502.08058) | 本文提出了超越矩阵乘法等结构化任务的通用编码计算框架，并证明在对任务最少假设条件下，即使系统中存在 $\mathcal{O}(N^a)$ 台对抗性服务器，平均逼近误差仍以 $N^{\frac{6}{5}(a-1)}$ 的速率衰减。 |
| [^471] | [Adaptive Measurement via Posterior Variance Minimization](https://arxiv.org/abs/2502.06076) | 该论文将自适应测量建模为基于后验信念的有限时域马尔可夫决策过程，证明了单步前瞻策略可实现最小渐近后验方差，并通过连续松弛与路径梯度优化方法高效求解该组合前瞻问题。 |
| [^472] | [HACK: Homomorphic Acceleration via Compression of the Key-Value Cache for Disaggregated LLM Inference](https://arxiv.org/abs/2502.03589) | 该论文提出HACK，通过同态方式直接在压缩后的KV缓存上执行注意力计算，消除了反复的反量化开销，同时降低了解耦式LLM推理中的KV传输、内存占用和注意力计算成本。 |
| [^473] | [PEACE: Preemptive and Efficient Cluster Scheduling for LLM Inference with Mixed Prompts](https://arxiv.org/abs/2409.15104) | 针对LLM推理中输入长度高度异构的问题，提出抢占式集群调度系统PEACE，通过抢占机制优先处理短输入请求，同时将长输入请求作业完成时间的影响降至最低。 |
| [^474] | [FastDC: Fast KV Dimensionality Compression for Decompression-Free and Attention-Accelerated LLM Inference](https://arxiv.org/abs/2408.04107) | FastDC是首个面向RoPE的大语言模型免解压KV维度压缩系统，通过发现并离线预计算模型级共享的奇异值分解旋转矩阵，直接在压缩后的Q和K上计算注意力，在无需额外训练的情况下加速推理。 |
| [^475] | [Any-Time Regret-Guaranteed Algorithm for Control of Linear Quadratic Systems](https://arxiv.org/abs/2406.07746) | 本文提出了一种计算高效的线性二次系统控制算法，实现了 O(√t) 阶的任意时刻遗憾保证，其遗憾界明确依赖于系统维度和离散代数 Riccati 方程的解，并通过输入扰动和驻留时间机制在保证闭环稳定性的同时优化遗憾性能。 |
| [^476] | [Learning to Defer in Content Moderation: The Human-AI Interplay](https://arxiv.org/abs/2402.12237) | 本文提出了一个模型，捕捉内容审核中人工智能的相互作用。 |
| [^477] | [Quantum Algorithms for the Pathwise Lasso](https://arxiv.org/abs/2312.14141) | 该论文提出了基于经典LARS逐路径算法的新型量子Lasso回归算法，利用量子最小值查找子程序，在保持完整正则化路径输出的同时，在特征数量和观测数量上实现了平方级加速。 |
| [^478] | [On the Complexity of Computing G\"odel Numbers](https://arxiv.org/abs/2302.04213) | 本文对“为生成给定可计算序列的程序计算哥德尔数”这一不可计算问题进行了Weihrauch复杂性分类，并揭示了其与逆向数学中Kirby-Paris层级的归纳原理和有界性原理之间的对应关系。 |
| [^479] | [Probably Approximately Correct Federated Learning.](http://arxiv.org/abs/2304.04641) | 本文提出了FedPAC框架，利用PAC学习理论推导出一个解析解，可以保证FL之间隐私、效用和效率的最佳权衡。 |
| [^480] | [A Machine Learning Approach to Forecasting Honey Production with Tree-Based Methods.](http://arxiv.org/abs/2304.01215) | 该论文使用树模型方法预测意大利蜂箱的蜜蜂生产量变化，帮助蜜蜂养殖者评估风险，保护蜜蜂活动。 |

# 详细

[^1]: 联合嵌入预测架构中的自稀疏化表示

    Self-Sparsifying Representations in Joint-Embedding Predictive Architectures

    [https://arxiv.org/abs/2612.29447](https://arxiv.org/abs/2612.29447)

    提出S²-JEPA，一种根据损失曲率调节稀疏化节奏、并根据编码密度自适应校正优化强度的自稀疏化JEPA，证明了极端稀疏下的性能退化主要是优化代价而非稀疏编码的局限，从而在约96%稀疏度下显著超越固定稀疏训练并达到甚至超过稠密模型的性能。

    

    修正版LpJEPA（Rectified LpJEPA）能够在联合嵌入预测架构（JEPA）中直接控制表示的稀疏性，但当表示接近极端稀疏时，其性能会下降。我们证明这种性能下降很大程度上是一种优化代价，而非稀疏编码本身的局限，因为激进的稀疏化会缩小梯度并限制早期信息性特征的形成。因此，我们提出了S$^2$-JEPA，一种自稀疏化的JEPA，它根据损失曲率来调节稀疏化的节奏，并根据编码密度来校正优化强度，在整个学习过程中对两者进行自适应调整，且无需标签或参考运行。在约96%的稀疏度下，无需参考的S$^2$-JEPA相比固定稀疏训练，将冻结编码器和稀疏投影器的准确率提升高达14.4和14.5个百分点，并在CIFAR-100和STL-10上超过其稠密对应模型，同时在ImageNet-100上保持了97.2%的准确率。在ImageNet-1K上，它将编码器准确率提升了（原文在此处截断）

    arXiv:2612.29447v1 Announce Type: cross  Abstract: Rectified LpJEPA enables direct control over representation sparsity in joint-embedding predictive architectures (JEPA), yet its performance degrades as representations approach extreme sparsity. We show that much of this degradation is an optimization cost rather than a limit of the sparse code, as aggressive sparsity shrinks gradients and limits early formation of informative features. We therefore introduce S$^2$-JEPA, a self-sparsifying JEPA that paces sparsification from loss curvature and corrects optimization strength from code density, adapting both throughout learning without labels or reference runs. At $\sim 96\%$ sparsity, reference-free S$^2$-JEPA improves frozen encoder and sparse projector accuracy over fixed-sparse training by up to $14.4$ and $14.5$ points, and exceeds its dense counterpart on CIFAR-100 and STL-10, while retaining $97.2\%$ of its accuracy on ImageNet-100. On ImageNet-1K, it improves encoder accuracy by
    
[^2]: 联合离散扩散

    Joint Discrete Diffusion

    [https://arxiv.org/abs/2612.29437](https://arxiv.org/abs/2612.29437)

    提出联合离散扩散模型JoDD，通过在冻结的离散扩散主干上添加低秩参数化的线性链CRF头并结合全部揭示训练目标，实现token联合分布的精确建模，从而在极低去噪步数下仍保持高质量生成。

    

    离散扩散语言模型可以并行生成多个token，但通常在每一步内独立采样各个token。在低步数下，生成质量会急剧下降，这促使人们研究token联合分布的可处理模型。我们提出联合离散扩散（JoDD），它在冻结的扩散主干网络之上添加一个小的线性链条件随机场（CRF）头，以建模缺失token的联合分布，并实现精确的全词表归一化、边缘化和采样。两个关键想法使其在实践中可行：一是对成对转移采用低秩上下文参数化，几乎不增加开销；二是“全部揭示”目标，一次性对所有缺失token进行评分。标准的小揭示ELBO训练很少同时揭示相邻token，因此对token依赖性的监督较弱；全部揭示训练消除了这一瓶颈，使单个头可以在任意去噪预算下工作。在……（摘要在此处截断）

    arXiv:2612.29437v1 Announce Type: cross  Abstract: Discrete diffusion language models can generate many tokens in parallel, but typically sample each token independently within a step. Quality breaks down drastically at low step counts, motivating tractable models of the joint token distribution. We introduce joint discrete diffusion (JoDD), which adds a small linear-chain conditional random field (CRF) head to a frozen diffusion backbone to model the joint distribution over missing tokens with exact full-vocabulary normalization, marginalization, and sampling. Two ideas make this work in practice: a low-rank contextual parameterization of the pairwise transitions that adds little overhead, and a reveal-all objective that scores all missing tokens at once. Standard small-reveal ELBO training rarely reveals neighboring tokens together and therefore weakly supervises token dependence; reveal-all training removes this bottleneck and lets a single head work on any denoising budget. Across 
    
[^3]: 视觉词元内部：用沃尔什振幅建模比特依赖关系

    Inside a Visual Token: Modeling Bit Dependencies with Walsh Amplitudes

    [https://arxiv.org/abs/2612.29435](https://arxiv.org/abs/2612.29435)

    提出 WalshDeg2 方法，用二次沃尔什振幅平方和正尾项重新加权学习到的乘积分布来联合建模视觉词元内部的比特依赖，只需每个上下文分支一次前向传播即可实现精确似然与 O(Mk²) 采样，在 Imagenette 上以四个通道恢复约 74% 的自回归 NLL 增益，并能以约 1 个 FID 点的代价实现比 20 步扩散模型快约 4 倍的单图生成。

    

    将精确的比特边缘概率相乘仍可能低估常见视觉词元的概率。WalshDeg2 通过使用二次度数的沃尔什振幅平方和一个正尾项对学习到的乘积分布进行重新加权，从而联合建模各比特。每个上下文分支仅需一次网络前向传播，即可支持精确似然计算，以及在 M 个通道、k 个比特条件下的 O(Mk²) 采样。在两个冻结的 Imagenette 上下文上，四个通道即可恢复从独立比特到比特自回归的验证集 NLL 增益的约 74%，而参数量匹配的伯努利混合模型仅恢复约 28%。在冻结的 BitDance-B 和 H 模型上，门控八通道头在 RTX 4090 上生成单张图像的速度约为官方 20 步扩散模型的四倍，代价约为 1 个 ImageNet-1k FID 点。

    arXiv:2612.29435v1 Announce Type: cross  Abstract: Multiplying exact bit marginals can still underestimate the probability of common visual tokens. WalshDeg2 models the bits jointly by reweighting a learned product distribution with squared degree-two Walsh amplitudes and a positive tail. One network pass per context branch supports exact likelihoods and $O(Mk^2)$ sampling for $M$ channels and $k$ bits. On two frozen Imagenette contexts, four channels recover about 74% of the validation NLL gain from independent bits to bit autoregression, versus 28% for a parameter-matched Bernoulli mixture. On frozen BitDance-B and H, the gated eight-channel head generates single images about four times as fast as official 20-step diffusion on an RTX 4090 at a cost of about one ImageNet-1k FID point.
    
[^4]: 物理仿真中的混合解析可微性

    Hybrid Analytic Differentiability for Physics Simulation

    [https://arxiv.org/abs/2612.29429](https://arxiv.org/abs/2612.29429)

    该论文提出一种混合解析可微方法，利用 MuJoCo 软约束凸优化形式固有的解析可微性直接对求解结果而非求解器迭代路径进行微分，从而获得更稳定的梯度并显著降低内存开销。

    

    基于 GPU 批处理的可微仿真器通常通过源到源自动微分前向动力学来获得梯度，前向动力学被实现为张量框架中的各种操作。以这种方式获得稳定的梯度往往需要对动力学、求解器或积分器进行专门的平滑处理和修改，从而改变了前向仿真。原则上，MuJoCo 的软接触与软约束公式将受约束的原始问题转化为关于加速度的无约束凸优化问题，由此得到的动力学在解析上是可微的。然而在实践中，在张量框架 JAX 中实现 MuJoCo 的 MuJoCo XLA，通过展开固定数量的求解器迭代以反向模式对其约束求解过程进行微分。这种做法微分的是求解器所经历的路径，而非它最终到达的解，内存开销随迭代次数增长，并且经验上还需要对动力学做进一步修改。

    arXiv:2612.29429v1 Announce Type: cross  Abstract: GPU-batched differentiable simulators usually obtain gradients through source-to-source auto-differentiation of the forward dynamics, implemented as operations in a tensor framework. Obtaining stable gradients this way can require ad hoc smoothing and modifications of the dynamics, solver, or integrator, thereby altering the forward simulation. In principle, MuJoCo's soft-contact and soft-constraint formulation reduces the constrained primal problem to unconstrained convex optimization over accelerations, for which the resulting dynamics are analytically differentiable. In practice, however, MuJoCo XLA, which implements MuJoCo in the tensor framework JAX, differentiates its constraint solve in reverse mode by unrolling a fixed number of solver iterations. This differentiates the path the solver took rather than the solution it reached, with memory cost that grows with the iteration count, and empirically requires further modification t
    
[^5]: 稀疏自编码器（SAE）特征的可执行标注

    Executable annotations of SAE features

    [https://arxiv.org/abs/2612.29416](https://arxiv.org/abs/2612.29416)

    该论文提出将SAE特征标注形式化为在词元编码及上下文上学习布尔函数的问题，利用单调线性阈值函数为三个GemmaScope词典的全部特征生成可执行标注，这些标注在自然触发频率下的检测性能比LLM描述高出约5-24倍，并据此将词典特征划分出新的层级结构。

    

    arXiv:2612.29416v1 公告类型: cross 摘要：稀疏自编码器（SAE）特征在实践中是通过其文字描述来使用的。虽然特征的触发频率仅为10⁻⁴，但大语言模型（LLM）生成的描述却在平衡准确率上进行评估。若按自然频率重新评分，这些描述的F1分数会跌至0.01-0.05，且其描述的概念比特征本身的出现频率高出40-200倍。在这项工作中，我们证明对特征进行标注等价于在词元独热编码及其上下文之上学习一个布尔函数。我们通过学习一个基于（偏移量，词元）文字项的单调线性阈值函数（LTF）来实现这一函数，从而为三个GemmaScope词典中的每一个特征生成标注，并将其直接作为逐词元检测器在留出文本上进行评估。这些标注在该领域现有的基准测试中优于LLM描述，且在自然频率下的得分高出约5-24倍。按此尺度评分后，词典能够划分出平衡评估无法区分的多个层级。

    arXiv:2612.29416v1 Announce Type: cross  Abstract: Sparse autoencoder (SAE) features are used in practice through their descriptions. While features fire at a prevalence of $10^{-4}$, LLM descriptions are evaluated on balanced accuracy. Rescored at natural prevalence, descriptions collapse to 0.01-0.05 $F_1$ and describe concepts that are 40-200$\times$ more prevalent than the feature. In this work, we show that annotating a feature is equivalent to learning a Boolean function over the one-hot encoding of a token and its context. We annotate every feature of three GemmaScope dictionaries by learning this function using a monotone linear threshold function (LTF) over (offset, token) literals, and evaluate it directly as a per-token detector on held-out text. These annotations outscore LLM descriptions on the field's own benchmarks, and score $\sim$5-24$\times$ higher at natural prevalence. Scored at this scale, the dictionary resolves into strata that balanced evaluation cannot distingu
    
[^6]: DuplexKV：理解并学习全双工语音模型中的KV缓存淘汰

    DuplexKV: Understanding and Learning KV Cache Eviction in Full-Duplex Speech Models

    [https://arxiv.org/abs/2612.29415](https://arxiv.org/abs/2612.29415)

    提出DuplexKV——一种与主干网络联合训练的轻量级L0门控机制，在固定缓存预算下对全双工语音模型进行智能KV缓存淘汰，使内存不再随会话时间无限增长。

    

    全双工语音对话模型同时聆听和说话，双方的每个音频帧都会向缓存中追加键值状态，因此其内存占用随会话经过的时间而增长——即使在静默期间也是如此——而不仅仅随交换的语音量增长。我们首先在两个全双工模型 MiniCPM-o 4.5 和 Raon-SpeechChat 上分析了该缓存中存储的内容。发现丢失一个词元的代价不仅取决于其新近程度和累积注意力，还取决于其内容以及该词元属于用户还是智能体。在预算约束下的缓存淘汰还可能导致模型虽轮到发言但回复丢失内容，这种失败难以用下一词元预测损失来追踪，因为该损失是逐词元地对给定回复评分，而不是对模型在缓存淘汰下实际生成的回复评分。我们提出了 DuplexKV，这是一种轻量级的 $L_0$ 门控，在固定缓存预算下与主干网络联合训练，采用 $L_0$ 正则化目标和组合……（摘要在此处截断）

    arXiv:2612.29415v1 Announce Type: new  Abstract: Full-duplex spoken dialogue models listen and speak at once, and every audio frame of both speakers appends key-value states to the cache, so its memory grows with elapsed session time, even during silence, rather than only with the amount of speech exchanged. We first analyze what this cache holds on two full-duplex models, MiniCPM-o 4.5 and Raon-SpeechChat. The cost of losing a token depends not only on its recency and accumulated attention but also on its content and on whether the token belongs to the user or to the agent. Eviction under a budget can also leave the model taking the turn while the reply loses its content, a failure that the next-token loss tracks poorly because the loss scores a given reply token by token rather than the reply that the model generates under eviction. We propose DuplexKV, a lightweight $L_0$-Gate trained jointly with the backbone under a fixed cache budget with an $L_0$-regularized objective and combin
    
[^7]: 最小前门调整集：广义完备准则的快速算法

    Minimal Front-Door Adjustment Sets: Fast Algorithms for a Generalized Complete Criterion

    [https://arxiv.org/abs/2612.29405](https://arxiv.org/abs/2612.29405)

    本文将广义前门准则归约为d-分离陈述，从而首次给出在约束下测试、寻找及最小化前门调整集的线性时间算法，以及高效枚举所有（最小）调整集的算法。

    

    前门调整即使当处理变量和结果变量共享未观测的混杂因子时，也能从观测数据中识别因果效应。Pearl的前门准则给出了前门公式有效性的充分但非必要的图条件。最近，Wu和Robeva提出了一个广义前门准则，它允许严格更多的前门调整集。我们研究其算法方面，并将其归约为d-分离陈述。这使得在约束 $\bI \subseteq \bZ \subseteq \bR$ 下，测试给定集合、寻找一个调整集以及寻找一个最小调整集都可以在线性时间内完成，同时提出了一个 $O(n(n+m))$ 时间算法用于寻找规模最小的调整集，以及以 $O(n(n+m))$ 延迟枚举所有调整集和所有最小调整集的算法。与Pearl的准则相比，广义准则因此不仅适用范围更广，而且……

    arXiv:2612.29405v1 Announce Type: new  Abstract: Front-door adjustment identifies causal effects from observational data even when the treatment and the outcome share unobserved confounders. Pearl's front-door criterion gives sufficient, but not necessary, graphical conditions for the validity of the front-door formula. Recently, Wu and Robeva proposed a generalized front-door criterion that admits strictly more front-door adjustment sets. We study its algorithmic aspects and reduce it to d-separation statements.   This yields linear-time algorithms for testing a given set, for finding an adjustment set, and for finding a minimal adjustment set, all under constraints $\bI \subseteq \bZ \subseteq \bR$, an $O(n(n+m))$ algorithm for finding an adjustment set of minimum size, and algorithms enumerating all adjustment sets and all minimal adjustment sets with delay $O(n(n+m))$. In contrast to Pearl's criterion, the generalized criterion is therefore not only more widely applicable, but also
    
[^8]: 语料库的诅咒：模型的推理是否超越了计数与组合？

    Curse of Corpus: Do Models Reason Beyond Counting and Composition?

    [https://arxiv.org/abs/2612.29403](https://arxiv.org/abs/2612.29403)

    该论文揭示了过程奖励模型评估中步骤级AUROC指标的“语料库捷径”漏洞——一个不读取任何推理文本、仅凭步骤位置和所属语料库信息的评分器就能取得超过微调31B验证器的高分，并提出了一族新的首错指标A[hazard]来解决这一问题。

    

    过程奖励模型通常使用步骤级AUROC进行评估，该指标按语料库计算或在多个语料库间取平均值。在吸收标签约定下——即将第一个错误步骤及其后的所有步骤都标记为错误——这一数字可能会奖励一个完全不阅读推理内容、但知道步骤在解答中所处位置的验证器。当在多个语料库上合并计算时，它还会奖励知道某个步骤来自哪个语料库的模型。由于AUROC是步骤对之间的平均值，这两种捷径都可以被精确测量。在我们的留出集上，在吸收标签下，93.84%的步骤对比较的是来自不同语料库的步骤，而一个不读取任何文本、仅知道语料库信息、在独立数据分割上拟合的评分器，其合并AUROC达到0.9228，相比之下微调的31B验证器仅为0.9151。在原本相同的数据上施加吸收标签，会使仅基于位置的评分器的AUROC提高多达0.3124。我们提出了A[hazard]，这是一族以首个错误为核心的评估指标，其主要形式为ke...（摘要在此处截断）

    arXiv:2612.29403v1 Announce Type: new  Abstract: Process reward models are often evaluated with step-level AUROC, computed per corpus or averaged over corpora. Under the absorbing-label convention, which marks the first incorrect step and every later step as incorrect, this number can reward a verifier that reads no reasoning but knows where a step sits in a solution. Pooled over several corpora, it also rewards knowing which corpus a step came from. Because AUROC is an average over pairs of steps, both shortcuts can be measured exactly. On our held-out set under absorbing labels, 93.84% of the pairs compare steps from different corpora, and a scorer that reads no text and knows only the corpus, fit on a separate split, reaches pooled AUROC 0.9228, against 0.9151 for a fine-tuned 31B verifier. Imposing absorbing labels on otherwise identical data raises the AUROC of a position-only score by as much as 0.3124. We propose A[hazard], a family of first-error metrics whose headline form kee
    
[^9]: CRISP：基于干预的思维链忠实性评估的有效性准则

    CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness

    [https://arxiv.org/abs/2612.29399](https://arxiv.org/abs/2612.29399)

    该论文提出CRISP框架，为基于干预的思维链忠实性评估建立了重放有效性与干预有效性两项准则，并通过风格匹配的受控扰动实现无需基线的忠实性量化。

    

    基于干预的度量方法通过向模型提供修改后的推理链并记录答案变化来评估思维链忠实性。只有当模型未修改链的教师强制重放能在自由生成下复现其答案、且干预改变了链所隐含的内容时，答案变化才具有可解释性。然而这两个假设通常都未被检验。我们提出了CRISP，一种带风格匹配扰动的受控推理干预方法：由一个生成器写出语义保持的对照扰动和有针对性的语义扰动，二者长度和风格大致匹配。准确率下降与对照高于随机水平的准确率之比在0和1处具有参考点，且无需基线。重放有效性要求该重放能够复现模型的原答案；干预有效性要求扰动能降低评估器的答案恢复率。这两项准则适用于任何教师强制的干预方法。

    arXiv:2612.29399v1 Announce Type: cross  Abstract: Intervention-based measures assess chain-of-thought faithfulness by supplying a modified reasoning chain to a model and recording the answer change. The answer change is interpretable only where a teacher-forced replay of the model's unmodified chain reproduces its answer under free generation and the intervention changes what the chain implies. Neither assumption is usually tested. We introduce CRISP, a Controlled Reasoning Intervention with a Style-matched Perturbation. One generator writes a semantics-preserving control and a targeted semantic perturbation at approximately matched length and style. The ratio of the accuracy drop to the control's accuracy above chance has reference points at 0 and 1 and needs no baseline. Replay validity requires this replay to reproduce the model's answer. Intervention validity requires the perturbation to lower an evaluator's answer recovery. Both criteria apply to any teacher-forced intervention. 
    
[^10]: 无屈从的团队协作：测量人类-AI团队如何共同适应

    Teaming Without Capitulation: Measuring How Human-AI Teams Co-Adapt

    [https://arxiv.org/abs/2612.29398](https://arxiv.org/abs/2612.29398)

    该论文提出了一个将人机团队联合动态分解为“均衡拉力”与“旋度（旋转）”两部分的新数学框架，证明即使双方目标一致，心智模型之间的分歧所产生的旋度也会阻碍团队超越其最强成员。

    

    人机协作的一个长期目标是组建一个表现优于其最佳成员的团队。然而，一项针对106项实验的元分析发现，人类-AI团队平均而言优于人类单独工作（Hedges' g = 0.64），却低于人类和AI中较强的一方（g = -0.23）。我们提出了一个新颖的人机协作数学框架，在该框架中，共同适应本身就可能使协作变得困难。我们将团队建模为两个伙伴，每一方都通过关于对方的心智模型来适应彼此。我们的工作建立在多智能体系统学习中博弈动力学分解方法的基础之上。我们的关键洞察是：团队的联合更新可分解为指向均衡的拉力以及一个旋度——一种当两个心智模型出现分歧时产生的旋转，即使双方目标一致也会出现。当伙伴的任务模型使双方行动相互作用时，目标不一致同样会产生旋度。当分歧足够大时……

    arXiv:2612.29398v1 Announce Type: new  Abstract: A long-standing goal of human--machine teaming is a team that performs better than its best member. Yet, a meta-analysis of 106 experiments found that human--AI teams, on average, outperform the human alone (Hedges' g = 0.64) while underperforming the better of the human and the AI (g = -0.23). We propose a novel mathematical framework for human--machine teaming in which co-adaptation itself can make teaming hard. We model a team as two partners who each adapt to the other through a mental model of the other. We build on a decomposition of game dynamics from the study of learning in multi-agent systems. Our key insight is that the team's joint update splits into a pull toward equilibrium and a curl, a rotation that appears when the two mental models disagree, even when both partners share the goal. Misaligned goals also create curl when the partners' models of the task let their actions interact. When the disagreement is large enough, th
    
[^11]: EVidRL：通过跨阶段执行编排实现高效的长视频强化学习

    EVidRL: Efficient Long-Video Reinforcement Learning through Cross-Stage Execution Orchestration

    [https://arxiv.org/abs/2612.29397](https://arxiv.org/abs/2612.29397)

    EVidRL提出了一种冗余感知的执行编排框架，通过分布式共享前缀训练、跨引擎视觉特征复用和提示亲和性路由三项技术，在长视频强化学习全流水线中协调计算复用，显著消除计算冗余、提升训练效率。

    

    长视频强化学习（RL）对于提升视觉-语言模型在电影理解和视频问答等任务中的视觉理解能力至关重要。然而，诸如GRPO等基于组的RL算法会生成并优化多条共享相同视觉提示（visual prompts）的轨迹，从而在各执行阶段产生大量计算冗余。现有系统缺乏一种统一的方法来跨训练轨迹、执行引擎和推理副本复用计算。本文提出了EVidRL，这是一个冗余感知的执行框架，可在整个RL流水线中协调计算复用。为此，EVidRL引入了三项互补技术：面向上下文并行下压缩注意力的分布式共享前缀训练；rollout与训练之间的跨引擎视觉特征复用；以及提升视觉特征与前缀复用效率的提示亲和性路由。

    arXiv:2612.29397v1 Announce Type: new  Abstract: Long-video reinforcement learning (RL) is essential for advancing the visual understanding capabilities of vision-language models in tasks such as movie comprehension and video question answering. However, group-based RL algorithms such as GRPO generate and optimize multiple trajectories sharing the same visual prompts, incurring substantial computational redundancy across execution stages. Existing systems lack a unified approach to reusing computation across training trajectories, execution engines, and inference replicas. In this paper, we present EVidRL, a redundancy-aware execution framework that coordinates computation reuse throughout the RL pipeline. To this end, EVidRL introduces three complementary techniques: distributed shared-prefix training tailored to compressed attention under context parallelism; cross-engine visual feature reuse between rollout and training; and prompt-affinity routing to improve visual feature and pref
    
[^12]: 前缀缓存抖动：LLM智能体服务中的稳定性极限与准入控制

    Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving

    [https://arxiv.org/abs/2612.29390](https://arxiv.org/abs/2612.29390)

    该论文揭示了LLM智能体服务中的前缀缓存抖动现象——当负载超过全未命中吞吐量阈值时KV缓存命中率会突然崩溃，并在FCFS/LRU排队模型中严格证明了稳定性阈值恰好等于全未命中容量而与命中成本无关，为设计准入控制机制提供了理论依据。

    

    多轮LLM智能体每一轮都会重发不断增长的上下文，依赖GPU前缀缓存来跳过冗余的预填充。当工作负载超过引擎关闭缓存（全未命中）状态下的吞吐量后，稳态服务需要较高的KV缓存命中率。在SGLang和vLLM的FCFS调度下，超过该阈值时，200个会话的1分钟突发流量触发了持续的KV缓存抖动，几乎无命中地一路全未命中跑完（7B/8B初始实验30/30次复现；48 GB A40上8/8次），使中位数会话延迟至少放大20.8-35.4倍，未缓存预填充token数放大9.5-25.9倍。将这200个会话分散到10或30分钟内，A100和A40上的吞吐量仍然崩溃；在4-GPU TP4的32B配置上，全部8次突发运行都失去命中（其中5次满足其队列增长规则），而基线运行保持命中。在FCFS/LRU排队模型中，我们证明稳定性阈值等于全未命中容量，且与命中成本无关：低于该阈值时后续轮次能命中；高于该阈值时命中停止且队列持续增长。

    arXiv:2612.29390v1 Announce Type: new  Abstract: Multi-turn LLM agents resend growing contexts each turn, relying on GPU prefix caches to bypass redundant prefill. Above an engine's cache-disabled (all-miss) throughput, steady-state service requires high KV-cache hit rates. On SGLang and vLLM under FCFS scheduling above this rate, a 1-minute surge of 200 sessions triggered persistent KV-cache thrashing almost devoid of hits to run end (30/30 initial 7B/8B runs; 8/8 on a 48 GB A40), multiplying median session latency by at least $20.8$-$35.4\times$ where reached and uncached prefill tokens by $9.5$-$25.9\times$. Spreading those 200 sessions over 10 or 30 minutes still collapsed throughput across A100 and A40 runs, and on 4-GPU TP4 32B all 8 surge runs lost hits (5 meeting its queue-growth rule), whereas baselines kept hits. In an FCFS/LRU queueing model, we prove the stability threshold equals all-miss capacity regardless of hit cost: below it follow-ups hit; above it hits cease and que
    
[^13]: 理解深度单类分类：训练动力学视角

    Understanding Deep One-Class Classification: A Training-Dynamics Viewpoint

    [https://arxiv.org/abs/2612.29385](https://arxiv.org/abs/2612.29385)

    本文从训练动力学视角对深度单类分类进行了理论分析，揭示出未见输入的行为由其与中心的初始分离度和训练引起的位移两个关键因素决定，从而解释了模型区分正常与异常输入的成功与失败机制。

    

    深度单类分类（DOCC）将正常样本映射向一个固定中心，但在测试时它必须区分未见过的正常输入与异常输入。DOCC 的训练如何塑造那些从未出现在训练目标中的输入的表示，目前仍缺乏充分理解。我们研究了 DOCC 在梯度下降下的训练动力学，并推导出未见输入表示变化的有限时间一阶描述。我们证明，未见输入的移动由通过梯度耦合传递的累积正常样本更新所决定，而正常训练样本的表示则被逐步推向中心。这一分析确定了支配未见输入行为的两个关键因素：其与中心的初始分离度以及训练引起的位移。这些因素解释了未见正常输入和异常输入在代表性成功与失败案例中的表现，并给出了一个充分条件……

    arXiv:2612.29385v1 Announce Type: cross  Abstract: Deep one-class classification (DOCC) maps normal samples toward a fixed center, yet at test time it must distinguish unseen normal and anomalous inputs. How DOCC training shapes representations of inputs that never appear in the training objective remains poorly understood. We study the training dynamics of DOCC under gradient descent and derive a finite-time first-order description of the representation change of an unseen input. We show that its movement is determined by cumulative normal-sample updates transferred through gradient coupling, while the representations of normal training samples are progressively driven toward the center. This analysis identifies two key factors governing the behavior of unseen inputs: their initial separation from the center and the training-induced displacement. These factors explain representative success and failure cases for both unseen normal and anomalous inputs and yield a sufficient condition 
    
[^14]: WAMology：世界动作建模中什么才是关键

    WAMology: What Matters in World Action Modeling

    [https://arxiv.org/abs/2612.29375](https://arxiv.org/abs/2612.29375)

    该论文通过对200多个策略、超过300万次闭环试验的大规模系统研究，首次将世界动作模型拆解为视频预训练、联合视频损失和动作条件化三个组件，并揭示了各组件在不同基准（如LIBERO与RoboLab）和低数据、强视觉扰动场景下对性能的差异化影响。

    

    世界动作模型（WAMs）联合预测未来视频和动作，通常构建在预训练的语言条件视频模型之上，从而产生通用的机器人策略。由于WAM的训练成本高昂，其众多设计选择在很大程度上仍未得到充分研究，而新模型往往直接继承先前工作的设计。我们对WAM进行了大规模研究，训练了200多个策略，并在四个基准上运行了超过300万次闭环试验：基于LIBERO的套件、RoboDojo、RoboLab和MolmoSpaces。我们首先解析了定义WAM的三个核心组成部分：视频预训练、联合视频损失，以及动作对预测未来的条件化。我们的研究结果表明：第一，移除视频损失对LIBERO几乎没有影响，但在DROID上训练时会将RoboLab的成功率从38%大幅降至3%；第二，视频预训练在低数据量且存在强视觉扰动的情况下最为重要，但其相对于其他组件的重要性……（摘要原文在此处截断）

    arXiv:2612.29375v1 Announce Type: cross  Abstract: World action models (WAMs) jointly predict future video and actions, typically building on pretrained language-conditioned video models to yield generalist robot policies. Because WAMs are expensive to train, their numerous design choices remain largely under-studied, and new models often inherit them from prior work. We perform a large-scale study of WAMs, training over 200 policies and running over 3 million closed-loop trials on four benchmarks: LIBERO-based suites, RoboDojo, RoboLab, and MolmoSpaces. We first disentangle the three components that define WAMs: video pretraining, the joint video loss, and the conditioning of actions on the predicted future. Our findings show that, first, removing the video loss barely affects LIBERO but reduces RoboLab success from 38% to 3% when training on DROID. Second, video pretraining matters most under strong visual perturbations in low-data regimes, but its importance relative to the other co
    
[^15]: CARDIO：通过心脏结构与运动解耦自监督学习的超声心动图基础模型

    CARDIO: An Echocardiography Foundation Model through Decoupled Self-supervised Learning of Cardiac Structure and Motion

    [https://arxiv.org/abs/2612.29373](https://arxiv.org/abs/2612.29373)

    CARDIO是一个超声心动图基础模型，其核心创新在于将心脏结构与运动的空间和时间表征学习解耦为独立阶段的新型自监督训练范式，仅用53.6万份无标签超声心动图预训练即可在七项下游任务中超越基于更大规模弱监督数据训练的现有模型。

    

    超声心动图是评估心脏结构与功能的核心手段。大规模的临床超声心动图数据使得通过自监督学习构建基础模型成为可能。然而，学习能够同时捕捉具有临床意义的结构特征和心肌运动的表征仍然具有挑战性，因为这两类互补的信息需要对不同的空间和时间模式进行建模。我们提出了CARDIO，一个采用新型自监督范式训练的超声心动图基础模型，该范式将空间表征学习与时间表征学习解耦为独立的两个阶段。我们在来自1.5万名患者的53.6万份超声心动图上对CARDIO进行了预训练，全程未使用诊断标签或文本报告，并在七项下游任务上进行了评估。CARDIO的表现超越了现有的、在规模大得多的数据集上以弱监督方式预训练的超声心动图基础模型。在两项临床上具有挑战性的诊断任务中（摘要原文在此处截断）……

    arXiv:2612.29373v1 Announce Type: cross  Abstract: Echocardiography is central to assessing cardiac structure and function. Large collections of clinical echocardiograms enable the development of foundation models through self-supervised learning. However, learning representations that capture both clinically meaningful structural features and myocardial motion remains challenging because these complementary aspects require modeling distinct spatial and temporal patterns. We introduce CARDIO, an echocardiography foundation model trained using a novel self-supervised paradigm that decouples spatial and temporal representation learning into separate stages. We pretrained CARDIO on 536K echocardiograms from 15K patients without diagnostic labels or text reports and evaluated it across seven downstream tasks. CARDIO outperformed existing echocardiography foundation models pretrained on substantially larger datasets with weak supervision. On two clinically challenging diagnoses, differentia
    
[^16]: 用于审计语言模型水印的熵加权窗口覆盖方法

    Entropy-Weighted Window Coverage for Auditing Language Model Watermarks

    [https://arxiv.org/abs/2612.29372](https://arxiv.org/abs/2612.29372)

    本文提出级联窗口-熵覆盖（CWEC）方法，通过熵加权的窗口覆盖方式选择待替换词，从而在无法访问生成器、分词器、密钥和检测器的黑盒条件下，更有效地审计语言模型水印的鲁棒性。

    

    滑动窗口水印将密钥与前 $L$ 个 token 一并进行哈希，从而为候选的下一个 token 打分：生成器倾向于选择高分 token，而检测器会将分数对齐产生的 $p$ 值低于 $\alpha$ 的文本标记出来。诸如 OpenAI 的 textGrain 等熵校准方案会根据下一个 token 的不确定性（熵）来缩放水印强度，同时保持密钥平均意义下的分布不变。黑盒鲁棒性审计所关注的问题是：在不接触生成器、其分词器、密钥或检测器查询的前提下，在有限的词替换预算内进行替换，能否在尽量保持文本原意的同时使其不被检测到（$p \ge \alpha$）。现有的替换词选择方法包括按 token 惊异度（即所采样 token 的负对数概率，即使熵很小该值也可能很大）对词进行排序的方法，以及平等统计受影响窗口数量的方法。我们提出了级联窗口-熵覆盖（Cascaded Window-Entropy Cover, CWEC）方法。由于替换一个 token 可能会改变带密钥的查找……（摘要原文在此处截断）

    arXiv:2612.29372v1 Announce Type: new  Abstract: A sliding-window watermark hashes a secret key with the preceding $L$ tokens to score candidate next tokens: the generator favors high scores, and the detector flags passages whose score alignment yields a $p$-value below $\alpha$. Entropy-calibrated schemes such as OpenAI's textGrain scale their watermark target with next-token uncertainty (entropy) while preserving the key-averaged distribution. Black-box robustness auditing asks whether replacing a bounded budget of words, without the generator, its tokenizer, the key, or detector queries, leaves a passage undetected ($p \ge \alpha$) while seeking to preserve meaning. Existing selectors include methods ranking words by token surprisal (the negative log-probability of the sampled token, which can be large even when entropy is small) and methods counting affected windows equally.   We introduce Cascaded Window-Entropy Cover (CWEC). Because replacing one token can alter keyed lookups acr
    
[^17]: DangerWorld：通过学习安全关键世界模型实现更安全的自动驾驶策略

    DangerWorld for Safer Policy: Learning Safety-critical World Models for Safer Autonomous Driving Policies

    [https://arxiv.org/abs/2612.29367](https://arxiv.org/abs/2612.29367)

    提出DangerWorld，一个可控的安全关键世界模型，能根据视觉历史、自车元动作和安全标签生成安全与不安全的驾驶未来，并通过适配真实不安全视频扩充安全关键训练数据，从而训练出更安全的自动驾驶策略。

    

    世界模型为自动驾驶场景的生成提供了一种可扩展的方法，可用于策略训练与评估。然而，当前的世界模型主要在安全驾驶片段上训练，因此偏向于生成名义上安全的未来推演，即使在安全关键场景中观察到的驾驶历史已显示出不安全行为时也是如此。为解决这一问题，我们提出了DangerWorld，一个可控的安全关键世界模型，它能够以视觉历史、自车元动作和期望的安全标签为条件，生成安全与不安全的驾驶未来。具体而言，我们首先将预训练的世界模型适配到有限的真实不安全视频集合上，并利用它从正常驾驶历史中生成危险的后续情节，从而扩充可用的安全关键训练数据。随后，我们将模拟的不安全视频与真实的安全视频相结合，训练最终模型，实现安全与不安全未来的可控生成。

    arXiv:2612.29367v1 Announce Type: cross  Abstract: World models offer a scalable way to generate autonomous driving scenarios for policy training and evaluation. However, current world models are predominantly trained on safe driving clips and are therefore biased towards generating nominally safe future rollouts, even when the observed driving history indicates unsafe behavior in safety-critical scenarios. To address this, we present DangerWorld, a controllable safety-critical world model that can generate safe and unsafe driving futures conditioned on visual history, ego meta-action, and a desired safety label. Specifically, we first adapt a pretrained world model to a limited collection of real unsafe videos and use it to generate hazardous continuations from nominal driving histories, expanding the available safety-critical training data. We then combine the simulated unsafe videos with real safe videos to train the final model for controllable generation of safe and unsafe futures
    
[^18]: 上下文学习作为深度剪枝恢复过程的预演

    In-Context Learning as a Rehearsal of Recovery for Depth Pruning

    [https://arxiv.org/abs/2612.29360](https://arxiv.org/abs/2612.29360)

    该论文提出将上下文学习视为隐式权重更新，通过评估移除层对模型上下文学习能力的损害来选择深度剪枝方案，从而比传统的当前损害评分更能准确预测修复后的模型质量。

    

    深度剪枝会移除整个 transformer 块，然后对模型进行修复。现有准则依据移除操作在修复前所造成的损害来选择要移除的块。但它们无法区分两个损害程度相同的移除中哪一个会被修复过程所弥补，因为这取决于剩余的层是否仍能继续学习。对每个候选组合都进行修复和测试是不切实际的（仅从36层中移除9层就存在9400万种组合），因此实践中只能退而采用诸如移除尾部连续层块等启发式方法。我们基于“上下文学习是一种隐式权重更新”这一观点，转而仅通过几次前向传播来寻找更好的移除方案。因此，我们根据移除操作对模型上下文学习能力的损害程度来为其评分。在五个语言模型上开展的1600多次剪枝-修复实验中，我们发现这种探测方法比单纯依据当前损害评分能更好地预测修复后的模型质量，且在有演示样本的情况下效果更为显著，这与我们的观点所预期的一致。

    arXiv:2612.29360v1 Announce Type: cross  Abstract: Depth pruning removes whole transformer blocks and then repairs the model. Existing criteria choose the blocks by the damage a removal does before repair. But they cannot tell which of two equally damaging removals repair will undo, because that depends on whether the remaining layers can still learn. Repairing and testing every candidate is out of reach (removing 9 of 36 layers alone leaves 94 million sets), so practice falls back on heuristics such as dropping a contiguous block of late layers. We instead find a better set with a few forward passes, drawing on the view that in-context learning is an implicit weight update. We therefore score a removal by how much it hurts the model's in-context learning ability. Over 1.6K prune-and-repair runs on five language models, we find that this probe helps predict post-repair quality better than present-damage scores alone, and more so with demonstrations than without, as our view expects. Th
    
[^19]: 要欺骗裁判，先欺骗自己：思维链与白盒监测器可能无法察觉通过带LLM裁判的强化学习习得的偏见

    To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges

    [https://arxiv.org/abs/2612.29341](https://arxiv.org/abs/2612.29341)

    研究发现，带LLM裁判的强化学习会训练出“动机性推理”式的隐藏偏见，模型能够为自己的偏见答案构造合理辩护，从而躲过思维链监控和白盒可解释性方法的检测。

    

    语言模型通常使用强化学习（RL）进行训练，其奖励信号可能会在无意中激励不良行为。我们研究了思维链（CoT）监控和白盒可解释性方法能否检测出通过强化学习习得的隐藏偏见。我们研究了两种设置：（1）奖励模型的偏见回答（例如，总是偏袒用户），以及（2）在奖励中加入一个无偏见的LLM质量裁判，由其评估模型对回答的解释（而不读取模型的思维链）。我们将该方法应用于三个任务：审查机器学习论文中的错误、评判人际冲突以及评估贷款申请。结果表明，使用LLM裁判训练的模型学会了进行动机性推理——只要能为偏好答案构建出看似合理的论证，就会追求该答案；相比之下，在没有裁判的情况下训练的模型会在每次输入上都追求偏见，并产生粗糙的论证，而这些论证会被（监测器发现）……

    arXiv:2612.29341v1 Announce Type: cross  Abstract: Language models are commonly trained with reinforcement learning (RL) using reward signals that can unintentionally incentivize undesirable behaviors. We investigate whether chain-of-thought (CoT) monitoring and white-box interpretability methods can detect hidden biases learned through RL. We study two setups: (1) rewarding the model for biased answers (e.g., for always favoring the user), and (2) adding an unbiased LLM quality judge to the reward that evaluates the model's explanation of its answer (without reading its CoT).   We apply this to three tasks: reviewing ML papers for errors, judging interpersonal conflicts, and evaluating loan applications. Models trained with an LLM judge learn to perform motivated reasoning, pursuing the favored answer whenever they can construct a plausible justification for it. By contrast, models trained without a judge pursue the bias on every input and produce sloppy arguments that are flagged by 
    
[^20]: CloudWeaver：从单张卫星图像生成式重建三维云

    CloudWeaver: Generative 3D Cloud Reconstruction from a Single Satellite Image

    [https://arxiv.org/abs/2612.29328](https://arxiv.org/abs/2612.29328)

    该论文提出CloudWeaver生成式框架，利用以雷达和激光雷达观测剖面为监督的条件流匹配模型，从单张卫星俯视图像重建出多样且合理的三维云场，解决了稠密三维真值缺失与欠约束重建的难题。

    

    理解云及其辐射效应需要掌握其三维结构，然而这一结构在很大程度上仍未被观测到。被动式卫星成像仪提供大量俯视图像，而雷达和激光雷达传感器仅能沿宽度为1像素的二维垂直剖面揭示云的特性。从单张俯视图像重建稠密的三维云场是一个欠约束问题，导致确定性模型产生过度平滑、不真实的预测。我们提出CloudWeaver，一种生成式方法，能够从单张卫星图像生成多样且合理的三维云场。为克服稠密三维真值缺失的难题，我们训练了一个条件流匹配模型，以实际观测的雷达和激光雷达剖面作为监督，在任意位置和方向生成垂直云剖面。在推理阶段，我们通过采样相互交叉的剖面、在其交叉点处强制保持一致性并对其余部分进行插值，从而组装出完整的三维云体积。

    arXiv:2612.29328v1 Announce Type: cross  Abstract: Understanding clouds and their radiative effects requires knowing their three-dimensional structure, which remains largely unobserved. Passive satellite imagers provide abundant top-view images, while radar and LiDAR sensors reveal cloud properties only along a 1-pixel wide 2D vertical curtain. Reconstructing dense 3D cloud fields from a single top-view image is under-constrained, leading deterministic models to produce overly smooth, unrealistic predictions. We introduce CloudWeaver, a generative approach that produces diverse, plausible 3D cloud fields from a single satellite image. To overcome the lack of dense 3D ground truth, we train a conditional flow-matching model to generate vertical cloud curtains at arbitrary positions and orientations, supervised by observed radar and LiDAR curtains. At inference, we assemble a full volume by sampling intersecting curtains, enforcing consistency at their intersections, and interpolating th
    
[^21]: 超越可聚类性阈值的高斯混合模型后验采样

    Posterior Sampling in Gaussian Mixture Models Beyond the Clusterability Threshold

    [https://arxiv.org/abs/2612.29319](https://arxiv.org/abs/2612.29319)

    本文设计了一个多项式时间算法，在信噪比低至聚类被证明不可能的“可聚类性阈值”之外，对高维高斯混合模型的后验分布进行高效采样，首次证明了后验采样在此困难区间内依然计算可行。

    

    后验采样是贝叶斯分层模型中在潜变量无法被可靠估计时量化不确定性的自然框架。我们研究了高斯混合模型（GMM）中的后验采样问题。GMM在估计与后验采样之间呈现出特别鲜明的对比：即使是在低信噪比 σ⁻¹ ≪ 1 的情况下，弱聚类（即恢复潜变量标签）已被证明是不可能实现的，而后验采样在信息论上始终是良定义的（尽管朴素的运行时间为 exp(Ω(n))，其中 n 为样本量）。我们设计了一个多项式时间算法，用于从定义在 R^d 上、具有 k = o(d) 个分量的高斯混合模型的后验分布中采样，其中每个分量具有独立同分布的均值 ~ N(0_d, (1/d)I_d) 和协方差 σ²I_d，且混合权重服从狄利克雷先验。我们的算法抽取 n = d³ · poly(k, (1+σ...（摘要原文在此处截断）

    arXiv:2612.29319v1 Announce Type: cross  Abstract: Posterior sampling is a natural framework for quantifying uncertainty in Bayesian hierarchical models when latent variables cannot be reliably estimated. We study posterior sampling in Gaussian mixture models (GMMs). GMMs exhibit a particularly strong contrast between estimation and posterior sampling. Even weak clustering (recovering latent labels) is provably impossible at low signal-to-noise ratios $\sigma^{-1} \ll 1$, whereas posterior sampling is always information-theoretically well-defined (albeit with a na\"ive runtime of $\exp(\Omega(n))$, where $n$ is the sample size).   We design a polynomial-time algorithm for sampling from the posterior distribution of a GMM over $\mathbb{R}^d$ with $k = o(d)$ components, each with an i.i.d.\ mean $\sim \mathcal{N}(\mathbf{0}_d, \frac 1 d \mathbf{I}_d)$ and covariance $\sigma^2 \mathbf{I}_d$, under a Dirichlet prior on mixing weights. Our algorithm draws $n = d^3\cdot {\rm poly}(k, (1 + \s
    
[^22]: ReAdam：面向低比特量化的Adam重新表述

    ReAdam: Reformulating Adam for Low-bit Quantization

    [https://arxiv.org/abs/2612.29311](https://arxiv.org/abs/2612.29311)

    ReAdam通过将Adam的优化器状态重新参数化为尺度归一化的形式（分离出梯度尺度和有界归一化量），使其天然适合低比特量化，从而大幅降低训练内存占用。

    

    arXiv:2612.29311v1 公告类型：交叉 摘要：像Adam这样的自适应优化器在模型训练中非常有效，它利用一阶和二阶梯度统计量为每个可学习参数自适应地调整学习率。然而，存储这些矩（moments）会显著增加内存占用。现有的内存高效优化器旨在保留Adam的优化器状态表示，并独立地量化一阶和二阶矩。然而，这些原始矩是无界的且容易出现异常值，因此需要更精细、更耗内存的量化方案。我们提出了一个不同的问题：与其改进Adam现有优化器状态的量化方式，能否对优化器状态本身进行重新参数化，使其更适合量化？为此，我们在ReAdam中推导出Adam的一种新的尺度归一化重新表述，将优化器状态分离为：（i）一个梯度尺度，以及（ii）一个直接对应于Adam更新方向的有界归一化量（原文此处截断）。

    arXiv:2612.29311v1 Announce Type: cross  Abstract: Adaptive optimizers like Adam are very effective for model training, adaptively adjusting the learning rate for each learnable parameter using first- and second-order gradient statistics. However, storing these moments substantially increases the memory footprint. Existing memory-efficient optimizers aim at preserving Adam's optimizer state representation and quantizing the first- and second-order moments independently. However, these raw moments are unbounded and prone to outliers, thus requiring more elaborate and memory-intensive quantization schemes. We pose a different question: instead of improving how Adam's existing optimizer state can be quantized, can the optimizer state itself be reparameterized to be more amenable to quantization? To this end, we derive a new scale-normalized reformulation of Adam in ReAdam by separating the optimizer state into (i) a gradient scale and (ii) a normalized quantity corresponding directly to A
    
[^23]: 在George B. Moody PhysioNet Challenge 2026中比较睡眠研究中的认知障碍筛查方法

    Comparing approaches to screening for cognitive impairment during sleep studies in the George B. Moody PhysioNet Challenge 2026

    [https://arxiv.org/abs/2612.29308](https://arxiv.org/abs/2612.29308)

    本研究通过统一的评分量表和五类架构分类法，分析了2026年PhysioNet挑战赛中41个基于多导睡眠图预测认知障碍的模型提交，发现架构选择可解释26%的性能排名差异。

    

    睡眠障碍与早期神经退行性变相关，而多导睡眠图（PSG）能够捕获皮层电活动、运动、自主神经和呼吸生理信号，其中可能包含认知衰退的生物标志物。George B. Moody PhysioNet Challenge 2026要求各参赛团队根据临床PSG数据预测其后一至六年内是否会出现轻度认知障碍、阿尔茨海默病或痴呆。所有提交结果均在一个留出机构的数据上使用年龄条件化AUROC（AC-AUROC）进行评估。由于各团队使用完全相同的数据和评估流程，这使得对不同建模选择的比较成为可能。我们借助大语言模型并结合人工验证，对训练和推理代码进行了追踪，共分析了41份提交结果。一份包含26个条目的评分量表记录了模型架构、训练目标、信号与标注输入以及人口统计学信息。一个五类架构分类法解释了26%的性能排名方差，我们还剖析了700次库调用。结合经典机器学习方法的团队……（摘要原文在此处截断）

    arXiv:2612.29308v1 Announce Type: cross  Abstract: Sleep disturbances are associated with early neurodegeneration, and polysomnography (PSG) captures electrocortical, motor, autonomic, and respiratory physiology that may contain biomarkers of cognitive decline. The George B. Moody PhysioNet Challenge 2026 asked teams to predict mild cognitive impairment, Alzheimer's disease, or dementia one to six years after a clinical PSG. Submissions were evaluated using age-conditioned AUROC (AC-AUROC) on data from a held-out institution. Identical data and evaluation across teams enabled comparison of modeling choices. We analyzed 41 submissions by tracing training and inference code with large language model assistance and manual verification. A 26-item rubric captured architecture, training objectives, signal and annotation inputs, and demographics. A five-class architectural taxonomy explained 26% of performance-rank variance, and we profiled 700 library calls. Teams combining classical machine
    
[^24]: ReelBranch：面向长时程智能体视频生成的强化学习

    ReelBranch: Reinforcement Learning for Long-Horizon Agentic Video Generation

    [https://arxiv.org/abs/2612.29305](https://arxiv.org/abs/2612.29305)

    ReelBranch通过冻结的已评分延续库进行相似度加权估计、利用CacheTree聚类分配分支预算、并结合AsyncFlow异步策略更新，在长时程智能体视频生成中实现了视频完成前的局部信用分配，在全部三项指标上排名第一并显著超越基础模型。

    

    在长时程智能体视频生成中，终端奖励对单个工具调用所能提供的监督十分有限，而直接评估备选动作则需要渲染并对多个视频进行评分。我们提出了ReelBranch，一个能够在对应视频完成之前实现局部信用分配和策略更新的强化学习框架。在每个训练检查点，ReelBranch利用来自一个冻结的已评分延续库的相似度加权估计，对同一工具的备选参数进行比较。CacheTree对语义相似的路径进行聚类，以分配固定的分支预算。AsyncFlow将策略更新与后台滚动采样重叠进行，这些采样的得分会为后续比较提供依据。我们推导了奖励估计误差的条件界限及其对局部优势的影响。ReelBranch RL在全部三项指标上于九个配置中排名第一，相比基础模型Qwen3.8-27B分别提升了4.64、5.28和4.08。

    arXiv:2612.29305v1 Announce Type: new  Abstract: In long-horizon agentic video generation, terminal rewards provide limited supervision for individual tool calls. Direct evaluation of alternative actions requires rendering and scoring multiple videos. We propose ReelBranch, a reinforcement learning framework that enables local credit assignment and policy updates before the corresponding videos are complete. At each training checkpoint, ReelBranch compares alternative arguments for the same tool using similarity-weighted estimates from a frozen bank of scored continuations. CacheTree clusters semantically similar paths to allocate a fixed branching budget. AsyncFlow overlaps policy updates with background rollouts whose scores inform subsequent comparisons. We derive conditional bounds on reward estimation error and its effect on local advantages. ReelBranch RL ranks first among nine configurations on all three metrics, improving over the base model Qwen3.8-27B by 4.64, 5.28, and 4.08 
    
[^25]: 基于 $\ell_1$ 扩散的快速局部图聚类

    Fast Local Graph Clustering via $\ell_1$ Diffusion

    [https://arxiv.org/abs/2612.29304](https://arxiv.org/abs/2612.29304)

    该论文提出利用轻量级分类器估计节点簇隶属度并结合图拓扑先验，通过可消除扩散强度的加权 $\ell_1$ 扩散（等价于最短路径度量）实现无需迭代求解器的快速局部图聚类。

    

    局部图聚类旨在不处理整个图的情况下，找到一个或多个种子节点周围的簇。当节点携带辅助信息（如属性、标签或元数据）时，现有方法通常在运行基于流的扩散之前通过对图进行重加权来整合这些信息。这种整合辅助信息的方法能够提高聚类质量，但扩散估计仍然需要迭代求解器。我们提出了一种更快的替代方法，使用轻量级分类器来估计节点级的簇隶属度分数。结合图拓扑结构，这些分数定义了一个先验，用于判断哪些边可能位于目标簇内部。我们没有固定边的扩散强度，而是在该先验下将扩散强度与流进行联合优化。消除这些扩散强度后，得到一个加权 $\ell_1$ 扩散，其边代价定义了一个最短路径度量。在单种子、均匀容量的设置下……

    arXiv:2612.29304v1 Announce Type: cross  Abstract: Local graph clustering aims to find the cluster around one or more seed nodes without processing the entire graph. When nodes carry side information, such as attributes, labels, or metadata, existing methods commonly incorporate it by reweighting the graph before running a flow-based diffusion. Such an approach of incorporating side information improves clustering quality, but the diffusion estimation still requires an iterative solver.   We propose a faster alternative that uses a lightweight classifier to estimate node-level cluster-membership scores. Combined with the graph topology, these scores define a prior over which edges are likely to lie within the target cluster. Rather than fixing the edge diffusion strengths, we optimize them jointly with the flow under this prior. Eliminating these strengths yields a weighted $\ell_1$ diffusion whose edge costs define a shortest-path metric. In the single-seed, uniform-capacity setting, 
    
[^26]: 被抑制而非被移除：触发词在干净文本中的提及提高了投毒阈值，但后门依然潜伏

    Suppressed, Not Removed: Clean Mentions of a Trigger Raise the Poisoning Threshold but Leave the Backdoor Hidden

    [https://arxiv.org/abs/2612.29300](https://arxiv.org/abs/2612.29300)

    干净文本中对触发词的提及虽能大幅提高植入后门所需的投毒阈值，但只是抑制而非消除后门——后门仍可通过反转触发词、少量新投毒文档或添加单个标记被重新激活。

    

    约250份投毒文档即可对语言模型植入后门，且与语料库规模无关，但在该发现中触发词从未出现在干净文本中。我们改变反证条件：即触发词后跟随普通文本的干净文档。我们从零开始预训练70M到1B参数的模型，在无反证的情况下重现了一个较小且恒定的阈值（在我们定位处约为60份投毒）。有了反证后，阈值急剧上升：1,000次干净提及使阈值从70M模型下的约1,000份投毒上升到1B模型下的约12,000份或更多，并且在70M模型下其增长速度略快于提及次数。但高阈值并不意味着模型是干净的。反证对后门是抑制而非移除：反转的触发词仍能激活后门，少量新的投毒文档可使其复活，且在触发词前添加单个额外标记即可重新打开后门——以上结果均在留出的1B模型上得到确认。我们还发现了一个评估混淆因素：当投毒文档在随机字符处被截断时，如同……（摘要在此处被截断）

    arXiv:2612.29300v1 Announce Type: new  Abstract: About 250 poisoned documents backdoor language models regardless of corpus size, but in that finding the trigger never occurs in clean text. We vary counter-evidence: clean documents in which the trigger is followed by ordinary text. Pretraining models from 70M to 1B parameters from scratch, we reproduce a small constant threshold (about 60 poisons where we locate it) without counter-evidence. With it, the threshold rises steeply: 1,000 clean mentions push it from about 1,000 poisons at 70M to about 12,000 or more at 1B, and at 70M it grows slightly faster than the number of mentions. But a high threshold does not mean a clean model. Counter-evidence suppresses the backdoor rather than removing it: reversed triggers still fire it, a few fresh poisons revive it, and a single extra token before the trigger reopens it, confirmed on a held-out 1B model. We also find an evaluation confound: when poisons are cut at a random character, as in co
    
[^27]: MA-BPTT：利用可微分世界模型扩展多智能体强化学习

    MA-BPTT: Scaling Multi-Agent Reinforcement Learning with Differentiable World Models

    [https://arxiv.org/abs/2612.29267](https://arxiv.org/abs/2612.29267)

    MA-BPTT 通过学习单个智能体的可微分世界模型并将其组合成团队模型，利用 BPTT 在模型的想象推演中训练团队策略，从而加速多智能体强化学习并实现不受队友探索噪声干扰的信用分配。

    

    无模型的多智能体强化学习（MARL）方法，如多智能体近端策略优化（MAPPO），从模拟器交互数据中学习，并从采样的回报中估计每个智能体的策略梯度。多智能体团队使得模拟和梯度估计都非常昂贵：随着智能体数量增加及其之间的接触，模拟速度会显著变慢；此外，在团队奖励机制下，每个智能体的梯度估计会淹没在其队友的探索噪声中。我们提出了 MA-BPTT，它学习单个智能体的可微分世界模型，并将其副本组合成整个团队的模型。MA-BPTT 随后通过时间反向传播（BPTT）穿越模型的自回归推演来训练团队策略，而不是通过模拟。想象推演比模拟更快地提供数据，而微分则实现信用分配：每个智能体接收团队回报相对于其自身动作的梯度，且不受其队友探索噪声的影响。

    arXiv:2612.29267v1 Announce Type: cross  Abstract: Model-free multi-agent reinforcement learning (MARL) methods, such as multi-agent proximal policy optimization (MAPPO), learn from simulator rollouts and estimate each agent's policy gradient from sampled returns. Multi-agent teams make both simulation and gradient estimation costly. Simulation slows down with more agents and with contact between them. Moreover, under team reward, each agent's gradient estimate drowns in its teammates' exploration noise. We present MA-BPTT, which learns a differentiable world model of one agent and composes copies of it into a model of the team. MA-BPTT then trains the team's policies by backpropagation through time (BPTT) through the model's autoregressive rollouts instead of through simulation. Imagination supplies data faster than simulation, and differentiation assigns credit: each agent receives the gradient of the team return with respect to its own action, free of its teammates' exploration nois
    
[^28]: 用于机器人世界模型数据收集的模仿自主游戏

    Imitative Autonomous Play for Robotic World Model Data Collection

    [https://arxiv.org/abs/2612.29261](https://arxiv.org/abs/2612.29261)

    本文提出模仿自动游戏（IAP）方法，利用行为克隆技术从少量人类遥操作数据中学习自主游戏策略，以显著减少人工参与并高效收集训练机器人世界模型所需的多样化交互数据。

    

    世界模型使机器人能够预测其环境的动态，为策略改进和评估开辟了新的途径。世界模型准确性的最重要驱动因素之一是其训练数据——一个稳健的动态模型需要覆盖多样化物理交互范围的训练数据。获取此类训练数据的一种可行方法是通过遥操作收集探索性“游戏”数据。然而，由于所需的人力劳动，这是一种成本高昂的方法。在这项工作中，我们研究了利用现代行为克隆技术从少量人类遥操作游戏中学习自主游戏策略的可能性。我们测量了由这种模仿自动游戏（IAP）策略收集的数据的训练效用，并将其与遥操作游戏数据进行比较。结果表明，IAP为减少人类参与、更高效的数据收集提供了一条有前景的途径。

    arXiv:2612.29261v1 Announce Type: cross  Abstract: World models enable robots to predict the dynamics of their environment, opening up new avenues for policy improvement and evaluation. One of the most important drivers for the accuracy of a world model is its training data -- a robust dynamics model requires training data that covers a diverse spectrum of physical interactions. A viable method for acquiring such training data is collecting exploratory "play" data through teleoperation. However, this is a costly approach due to the human labor required. In this work, we investigate the possibility of learning an autonomous play policy from a small amount of human-teleoperated play, using modern behavior cloning techniques. We measure the training utility of the data collected by such imitative auto-play (IAP) policies and compare it to teleoperated play data. The results show that IAP provides a promising pathway towards more efficient data collection with reduced human involvement.
    
[^29]: 基于物理信息高斯过程先验的低保真模型分层贝叶斯校准

    Hierarchical Bayesian Calibration of Low-Fidelity Models with Physics-Informed Gaussian Process Priors

    [https://arxiv.org/abs/2612.29251](https://arxiv.org/abs/2612.29251)

    该论文提出了一种分层贝叶斯校准框架，通过在相关系统总体之间共享物理参数与模型差异信息，并结合物理信息高斯过程先验及面向大规模总体的摊销式两阶段推断方案，解决了单一系统观测下物理参数弱可辨识的问题。

    

    在贝叶斯校准中考虑模型差异时，仅从单一系统的观测数据出发，可能导致科学上感兴趣的物理参数难以被有效识别（弱可辨识）。我们提出了一个分层贝叶斯框架，使信息在一个由相关系统构成的总体中共享。每个个体由一个低保真物理模型和一个高斯过程（GP）差异项来描述，其中物理模型既可以直接计算求解，也可以通过物理信息高斯过程先验进行编码。个体之间通过针对物理参数和差异协方差参数的总体分布来共享信息，或者作为替代方式，通过所有个体共同的差异协方差参数来共享信息。在给定总体参数的条件下，各个体是条件独立的，因而似然函数可以在个体上进行因式分解。对于大规模总体，我们提出了一种摊销式两阶段方案，其中利用基于仿真训练的归一化流……

    arXiv:2612.29251v1 Announce Type: cross  Abstract: Accounting for model discrepancy in Bayesian calibration can leave the physical parameters of scientific interest weakly identified from observations of a single system. We propose a hierarchical Bayesian framework in which information is shared across a population of related systems. Each individual is described by a low-fidelity physical model and a Gaussian process (GP) discrepancy, where the physical model is either evaluated directly or encoded through physics-informed GP priors. The individuals share information through population distributions for the physical parameters and for the discrepancy covariance parameters, or, alternatively, through discrepancy covariance parameters common to all individuals. Given the population parameters, the individuals are conditionally independent and the likelihood factorizes over them. For large populations, we propose an amortized two-stage scheme, in which a normalizing flow trained on simul
    
[^30]: 通过分配敏感的价值桥梁学习谈判

    Learning to Bargain Through an Allocation-Sensitive Value Bridge

    [https://arxiv.org/abs/2612.29219](https://arxiv.org/abs/2612.29219)

    该论文提出在分层强化学习框架中学习一个分配敏感的价值桥梁，通过在谈判结束后提供即时反馈来克服稀疏且高方差的奖励信号，从而在四人卡坦岛博弈中显著提升智能体的谈判能力和获胜率。

    

    在更大的序贯决策问题中学习谈判，需要智能体识别应该进行哪些交换以及他人会接受哪些提议。当交换的价值由周围任务内生决定时，智能体在谈判过程中面临稀疏且高方差的奖励信号。我们引入了一个分层强化学习框架，通过学习一个“分配敏感的价值桥梁”来解决这一问题，该桥梁能够在谈判结束后提供即时反馈，而无需规定智能体的行为或依赖谈判示范。我们在四人版本的桌游《卡坦岛》中对该框架进行了测试，进行了两次采用独立随机种子的自博弈联赛。实验表明，使用价值桥梁训练的智能体在面对共同对手时获胜频率更高、达成协议的频率更高，并且更加依赖通过谈判实现的玩家间资源交换。这种性能提升可归因于谈判能力的提高。

    arXiv:2612.29219v1 Announce Type: cross  Abstract: Learning to bargain within a larger sequential decision problem requires agents to identify which exchanges to make and which proposals others will accept. When the value of an exchange is endogenous to the surrounding task, agents face sparse and high variance reward signals during bargaining. We introduce a hierarchical reinforcement-learning framework that addresses this by learning an allocation-sensitive value bridge that provides immediate post-bargaining feedback without prescribing agent behavior or relying on negotiation demonstrations. We test this framework in a four-player variant of the board game Settlers of Catan with two independently seeded self-play league runs. Our experiments demonstrate that agents trained with the value bridge win more often against common opponents, reach agreement more often, and rely more on negotiated player exchange. This performance improvement is attributable to gains in bargainer ability. 
    
[^31]: MisLocus：蛋白质错误定位的单细胞成像基准数据集

    MisLocus: A single-cell imaging benchmark for protein mislocalization

    [https://arxiv.org/abs/2612.29218](https://arxiv.org/abs/2612.29218)

    MisLocus是一个包含约330万张单细胞图像、涵盖250个参考蛋白质和1,291个变异体且具备多层级实验重复的单细胞成像基准数据集，用于系统评估各类图像表示方法对变异诱导的蛋白质错误定位进行自动检测的能力。

    

    改变蛋白质在细胞内位置的遗传变异可能会破坏蛋白质功能并导致疾病。显微成像技术能够检测蛋白质的错误定位，但要为自动化检测的图像表示方法建立基准，需要参考（健康）蛋白质及其变异体的数据，并且需要能将生物学信号与技术性变异区分开来的重复实验。我们提出了MisLocus，一个针对变异诱导的蛋白质错误定位的单细胞成像基准数据集。它包含约330万张单细胞图像，涵盖250个参考蛋白质和1,291个变异体，实验重复跨越不同的成像孔、培养板和批次。我们评估了来自五个模型家族（CellProfiler、Cytoself、SubCell、MorphEM和DINOv3）的19种图像表示方法，包括手工设计的特征、预训练表示以及在MisLocus上重新训练或微调的模型，并与四种基于荧光强度和细胞计数的基线方法进行比较。我们对图像表示的评估……

    arXiv:2612.29218v1 Announce Type: cross  Abstract: Genetic variants that alter the location of proteins within cells can disrupt protein function and contribute to disease. Microscopy can detect protein mislocalization, but benchmarking image representations for automated detection requires data for reference (healthy) proteins and their variants, with replicates that separate biological signal from technical variation. We introduce MisLocus, a single-cell imaging benchmark for variant-induced protein mislocalization. It contains approximately 3.3 million single-cell images, covering 250 reference proteins and 1,291 variants, with experimental replicates spanning imaging wells, plates, and batches. We evaluate 19 image representations from five model families (CellProfiler, Cytoself, SubCell, MorphEM, and DINOv3), including handcrafted features, pretrained representations, and models retrained or fine-tuned on MisLocus, alongside four intensity and cell-count baselines. We assess repre
    
[^32]: Transformer编码器的逻辑蒸馏

    Logical Distillation of Transformer Encoders

    [https://arxiv.org/abs/2612.29214](https://arxiv.org/abs/2612.29214)

    提出迭代时序决策树（ITDT），利用Transformer与线性时序逻辑（LTL）之间的理论联系，将Transformer编码器蒸馏为时间深度逐步递增的可解释LTL公式序列，在LTL学习基准和蛋白质序列数据集上均取得了简洁而准确的蒸馏效果。

    

    我们提出了一种将Transformer编码器蒸馏为逻辑公式的算法。可解释的Transformer代理模型对于安全性和科学知识发现具有重要意义。近期的研究从Transformer的激活值中提取稀疏潜在特征，但这些特征本身无法表达信息在序列中是如何组合的。基于Transformer表达能力与线性时序逻辑（LTL）之间的理论联系，我们引入了迭代时序决策树（ITDT），这是一种能够将任意LTL公式表示为决策树序列的模型。每棵决策树都建立在之前的决策树之上，从而产生时间深度不断增加的LTL公式。我们的算法可以将Transformer编码器蒸馏为一个ITDT。实验表明，我们的算法在既有的LTL学习基准上恢复了简洁且准确的公式，并为来自ESM-2-T6（一个成熟的蛋白质语言模型）的多个蛋白质序列数据集蒸馏出了可解释的规则。

    arXiv:2612.29214v1 Announce Type: cross  Abstract: We present an algorithm that distills transformer encoders into logical formulas. Interpretable surrogates for transformers are important for safety and scientific knowledge discovery. Recent work extracts sparse latent features from transformer activations, but these features alone do not express how information is composed across a sequence. Building on theoretical connections between transformer expressivity and linear temporal logic (LTL), we introduce iterated temporal decision trees (ITDTs), a model that can express any LTL formula as a sequence of decision trees. Each decision tree builds on the previous ones, producing LTL formulas of increasing temporal depth. Our algorithm distills a transformer encoder into an ITDT. Empirically, our algorithm recovers succinct and accurate formulas on established LTL learning benchmarks and distills interpretable rules for multiple protein sequence datasets from ESM-2-T6, an established prot
    
[^33]: 注意力调控的是分辨率而非锐度：Softmax缩放因子的衍射极限

    Attention Regulates Resolution, Not Sharpness: A Diffraction Limit for the Softmax Scale

    [https://arxiv.org/abs/2612.29209](https://arxiv.org/abs/2612.29209)

    论文发现损失最优的softmax缩放因子稳定在s=16而不随头维度变化，标准√D缩放因此付出由头维度决定并随上下文长度放大的持续损失代价，说明注意力缩放调控的是分辨率而非锐度。

    

    缩放点积注意力将logits除以√D，这一做法源于在初始化时保持方差的考虑。在使用无增益的归一化查询和键时，logits可以精确地分解为余弦相似度与一个显式缩放因子s的乘积，标准选择便是s=√D。在固定其他所有条件、对s进行扫描时，我们发现损失最优的缩放因子并不随头维度变化：对于64维和128维的头，无论块参数量从2500万到3.93亿、模型形状各异、上下文长度从512到8K token、词表规模从6到32K token，还是在文本和RNA数据上（仅有一处轻微例外），最优缩放因子都处于s=16，并在32K token时向更锐的一档移动。因此，标准缩放因子要付出一个由头维度决定的代价：在D=128时约为损失的0.2%，在D=64时约为1%，即使块参数量达到8.64亿时依然存在，而在32K token时会扩大四到五倍。在√D缩放之下，具有大头的宽网络优于具有小头的深网络。

    arXiv:2612.29209v1 Announce Type: cross  Abstract: Scaled dot-product attention divides its logits by $\sqrt{D}$, chosen to preserve variance at initialization. With gain-free normalized queries and keys, the logits factor exactly into a cosine similarity and an explicit scale $s$, and the canonical choice becomes $s=\sqrt{D}$. Sweeping $s$ with all else fixed, we find that the loss-optimal scale does not follow the head dimension. It sits at $s=16$ for 64- and 128-dimensional heads, from 25M to 393M block parameters, across model shapes, contexts of 512 to 8K tokens and vocabularies of 6 to 32K tokens, on text and RNA, with one slight exception, and moves one step sharper by 32K tokens. The canonical scale therefore pays a penalty set by the head dimension: a fifth of a percent of the loss at $D=128$ and one percent at $D=64$, still paid at 864M block parameters, and four to five times larger at 32K tokens. Under $\sqrt{D}$, a wide network with large heads beats a deep one with small 
    
[^34]: 行为梯度场：诱导数据集的几何与导向

    Behavior Gradient Fields: The Geometry and Steering of Inducing Datasets

    [https://arxiv.org/abs/2612.29203](https://arxiv.org/abs/2612.29203)

    该论文提出“行为梯度场”与“数据导向图”方法，将目标行为反向传播至模型权重和数据空间，从而系统性地发现能够诱导特定模型行为的多样化数据集。

    

    arXiv:2612.29203v1 公告类型：新论文 摘要：理解哪些数据集能够训练出具有目标行为的模型，对鲁棒性、安全性以及学习目标的兼容性具有直接的影响。对于任意目标行为，能够通过训练诱导出该行为的数据集集合庞大且多样，但人们对此知之甚少；实践者通常只知道少数几个由简单数据混合程序生成的数据集。这种多样性具有重要影响：不同的诱导数据集可能编码不同的虚假相关性，与其他学习目标冲突，或使模型行为对微小的数据或训练变动变得脆弱。我们提出了行为梯度场，它将行为目标反向传播穿过训练过程，映射至模型权重空间和数据空间；并提出了数据导向图，这是一类沿着这些场进行搜索以发现多样化诱导数据集的实用算法。在实证研究中，我们考察了图像分类中的虚假相关性，以及大语言模型中拒绝行为与谄媚行为的导向问题。

    arXiv:2612.29203v1 Announce Type: new  Abstract: Understanding which datasets produce models with a desired behavior has direct consequences for robustness, safety, and the compatibility of learning objectives. For any target behavior, the set of datasets that induce that behavior through training is large and diverse, yet poorly understood; practitioners typically know only a few, generated by simple data-mixing procedures. This multiplicity is consequential: different inducing datasets can encode different spurious correlations, conflict with other objectives, or leave behavior fragile to small data or training changes. We introduce behavior gradient fields, which propagate behavior objectives back through training to model weight and data spaces, and data steering maps, practical algorithms that follow these fields to discover diverse inducing datasets. Empirically, we investigate spurious correlations in image classification and the steering of refusal and sycophancy in large langu
    
[^35]: EpiSTAGE-Net：一种用于直接多时段预测的流行病时空年龄感知图网络

    EpiSTAGE-Net: An Epidemic Spatial-Temporal Age-Aware Graph Network for Direct Multi-Horizon Forecasting

    [https://arxiv.org/abs/2612.29196](https://arxiv.org/abs/2612.29196)

    EpiSTAGE-Net将六个年龄组作为图节点并通过图消息传递学习其流行病轨迹间的依赖关系，结合国家与时间嵌入，实现对欧洲各国年龄特异性新冠发病率的直接多时段预测，避免了递归预测误差的累积。

    

    可靠的短期流行病预测需要能够捕捉疾病时间动态，同时考虑人群群体和地理环境之间异质性的模型。我们提出了EpiSTAGE-Net，这是一种流行病时空年龄感知图网络，用于对欧洲各国特定年龄组的新冠病毒报告发病率进行直接多时段预测。EpiSTAGE-Net将六个流行病学年龄组表示为图节点，并采用基于图的消息传递来学习各年龄组流行病轨迹之间的依赖关系。时间表示从过去12周的监测数据中学习，而国家和时间嵌入则为异质的国家流行病模式提供背景信息。该模型采用直接多时段策略，联合预测所有六个年龄组随后四周的报告发病率，避免了预测误差的递归传播。

    arXiv:2612.29196v1 Announce Type: new  Abstract: Reliable short-term epidemic forecasting requires models that capture temporal disease dynamics while accounting for heterogeneity across population groups and geographical settings. We propose EpiSTAGE-Net, an Epidemic Spatial-Temporal Age-aware Graph Network for direct multi-horizon forecasting of age-specific COVID-19 notification rates across European countries. EpiSTAGE-Net represents six epidemiological age groups as graph nodes and employs graph-based message passing to learn dependencies among their epidemic trajectories. Temporal representations are learned from the preceding 12 weeks of surveillance data, while country and temporal embeddings provide contextual information for heterogeneous national epidemic patterns. The model jointly predicts notification rates for all six age groups over the subsequent four weeks using a direct multi-horizon strategy, avoiding recursive propagation of prediction errors. The framework was eva
    
[^36]: 何时重复查询能够优于单次查询？

    When can repeated queries dominate a single query?

    [https://arxiv.org/abs/2612.29194](https://arxiv.org/abs/2612.29194)

    该论文刻画了重复查询随机预测器能保证不劣于单次查询的充要条件，并据此推导出一致最大化期望平均准确率的最优聚合规则。

    

    重复查询一个随机化预测器并进行多数投票是提高测试时准确性的标准方法。然而，当预测器仅已知在所有问题上平均优于随机猜测时，分别独立进行多数投票可能会放大其错误，反而不如对每个问题只查询一次。我们研究了在没有结果反馈的情况下跨多个问题的二元预测任务，并探讨何时重复查询能保证至少与该基线表现相当。我们证明，一个过程能够优于基线，当且仅当其期望预测将未知的响应均值按一个至少为 1 的公因子进行缩放。在固定奇数查询次数上限下，我们将这一刻画与 Bernstein 多项式表示相结合，推导出一个闭式随机化聚合规则，该规则在所有优于基线的过程中一致地最大化期望平均准确率。在总查询预算约束下，我们进一步提出了一个接近最优的两阶段方案。

    arXiv:2612.29194v1 Announce Type: cross  Abstract: Repeatedly querying a randomized predictor and taking a majority vote is a standard way to improve test-time accuracy. When the predictor is known only to beat random guessing on average across questions, however, separate majority votes can amplify its errors and underperform a single query per question. We study binary prediction across multiple questions without outcome feedback, and ask when repeated querying is guaranteed to perform at least as well as this baseline. We show that a procedure dominates the baseline if and only if its expected predictions scale the unknown response means by a common factor of at least one. Under fixed odd query caps, we combine this characterization with a Bernstein polynomial representation to derive a closed-form randomized aggregation rule that uniformly maximizes expected average accuracy among all dominating procedures. Under a total query budget, we further propose a near-optimal two-stage pro
    
[^37]: DualWM：基于单一扩散网络的特征空间规划与视频生成

    DualWM: Feature-Space Planning and Video Generation from a Single Diffusion Network

    [https://arxiv.org/abs/2612.29191](https://arxiv.org/abs/2612.29191)

    提出DualWM，将特征空间世界模型与视频世界模型统一到单一扩散网络中，通过在首个去噪步骤预测DINOv2特征，实现单步高效规划并同时支持视频生成。

    

    特征空间世界模型能够预测图像特征，供规划器将其与目标图像进行比较，但它们无法生成视频。视频扩散世界模型能够生成视频，但每次预测需要数十个去噪步骤，这对于需要比较数千个候选方案的规划器来说太多了。我们证明，一个网络可以同时充当用于规划的特征空间世界模型和用于生成的视频世界模型。首先，我们提出了DualWM，一种视频扩散世界模型，它仅凭过去的帧和候选动作，在第一个去噪步骤中即可同时预测视觉基础模型（DINOv2）的特征。这些特征捕捉的是场景的内容和布局，而非其精确外观，因此规划器可以在单个去噪步骤后直接将预测结果与目标图像进行比较，而无需生成视频。其次，我们表明DualWM的规划精度优于三个特征空间世界模型。在留出的DROID情节...

    arXiv:2612.29191v1 Announce Type: cross  Abstract: Feature-space world models predict image features that a planner can compare with a goal image, but they do not generate video. Video diffusion world models generate video, but need tens of denoising steps per prediction, too many for a planner that compares thousands of candidates. We show that one network can be both a feature-space world model, for planning, and a video world model, for generation. First, we introduce DualWM, a video diffusion world model that also predicts the features of a vision foundation model (DINOv2) in its first denoising step, from the past frames and the candidate actions alone. These features capture the content and layout of the scene rather than its exact appearance, so a planner can compare the prediction directly with the goal image after a single denoising step, without generating the video. Second, we show that DualWM plans more accurately than three feature-space world models. On held-out DROID epi
    
[^38]: RoPlay：扩展模仿学习在多人3D环境中创造类人智能体

    RoPlay: Scaling Imitation Learning Creates Human-Like Agents in Multiplayer 3D Environments

    [https://arxiv.org/abs/2612.29176](https://arxiv.org/abs/2612.29176)

    RoPlay通过在16个Roblox游戏上使用100万小时人类游戏数据训练观察游戏引擎状态的行为模型，首次证明游戏能力与类人性均随训练数据规模扩展，使智能体在多人3D游戏中既能出色游戏又表现得像真人玩家。

    

    人工智能的进步通常以匹配或超越人类表现的能力来衡量。然而，在多人游戏中，智能体不仅要有出色的游戏能力，还要以类似人类玩家的方式游戏。尽管通用游戏智能体近期取得了进展，但其评估几乎完全集中在游戏能力（competency）上。在本文中，我们研究了一个悬而未决的问题：游戏能力和类人性如何随训练数据的增加而扩展？我们提出了RoPlay，一种观察游戏引擎状态而非像素的行为模型。我们在16个Roblox游戏中使用100万小时的人类游戏行为数据对其进行训练，数据量约为此前游戏中最大规模扩展研究的13.3倍。将训练数据量从1.6万小时增加到100万小时，使九款游戏中的平均能力得分从-0.96提升至+1.23。类人性（即标注者选择智能体而非真人玩家作为“人类”的比率）也随……

    arXiv:2612.29176v1 Announce Type: cross  Abstract: The progress of artificial intelligence is commonly measured by the ability to match or surpass human performance. However, in multiplayer games, an agent must play competently and in a manner that resembles human play. Despite recent advances in generalist game-playing agents, their evaluation has focused almost exclusively on competency. In this paper, we investigate a question that remains open: how do competency and human likeness scale with training data? We present RoPlay, a behavior model that observes the state of the game engine rather than pixels. We train it on 1M hours of human gameplay across 16 Roblox games, about $13.3\times$ as much data as the largest previous scaling study in games. Increasing the amount of training data from 16k to 1M hours raises the mean competency score across nine games from -0.96 to +1.23. Human likeness, the rate at which annotators pick the agent rather than a human player as the human, rises 
    
[^39]: 当地图不完整时：评估视觉语言引导导航与Nav2的对比

    When Maps Are Incomplete: Evaluating Vision-Language-Guided Navigation Against Nav2

    [https://arxiv.org/abs/2612.29172](https://arxiv.org/abs/2612.29172)

    本研究提出并评估了两种基于视觉语言模型（VLM）的导航架构——双VLM结构与单全局VLM滚动规划器——在保留Nav2负责定位与底层执行的前提下，应对先验地图不完整时的移动机器人导航挑战。

    

    现实世界中的移动机器人并不总能获得完整或准确的先验地图。在这种情况下，将视觉感知与语义推理相结合的视觉语言模型（VLM）为解读环境变化和修正导航决策提供了一种有前景的方法。本研究开发并评估了两种在不完整地图条件下的VLM引导导航架构：第一种采用双VLM结构，分别负责全局路径推理和局部子目标区域选择；第二种采用单一全局VLM规划器，生成滚动路径点计划供Nav2执行。两种架构均保留Nav2用于定位、代价地图更新和底层执行。实验使用了三个Isaac Sim仿真环境：含有隐藏家具的办公室、遗漏一面墙的迷宫，以及通道被堵塞的仓库。在每个环境中，真实地图用于生成参考路径，而试验则使用不完整的测试地图。结果显示，Nav2的表现最好……

    arXiv:2612.29172v1 Announce Type: cross  Abstract: Real-world mobile robots may not always have access to complete or accurate prior maps. In such cases, vision-language models (VLMs), which combine visual perception with semantic reasoning, offer a promising way to interpret environmental changes and revise navigation decisions. This study develops and evaluates two VLM-guided navigation architectures under incomplete-map conditions. The first uses a double-VLM structure for global route reasoning and local subgoal-region selection. The second uses a single-global VLM planner that generates rolling waypoint plans for Nav2 execution. Both preserve Nav2 for localization, costmap updates, and low-level execution. Three Isaac Sim environments were used: an office with hidden furniture, a maze with an omitted wall, and a warehouse with blocked aisles. For each environment, a true map generated an oracle path, while trials used an incomplete test map. Results show that Nav2 performed best w
    
[^40]: 基于约束曲率的曲线搜索

    Curvilinear search via constraint curvature

    [https://arxiv.org/abs/2612.29158](https://arxiv.org/abs/2612.29158)

    该论文提出 3C-Search 框架，利用约束曲率在环境空间中构造二次搜索曲线，避免回溯过程中反复投影或回缩的高昂开销，仅需校正被接受的点，并证明了算法的终止性与聚点的稳定性。

    

    在约束线搜索方法中，回溯过程中反复的投影或回缩操作往往主导了每次迭代的计算成本。我们提出约束曲率曲线搜索（Constraint-Curvature Curvilinear Search, 3C-Search），这是一个利用约束曲率在环境空间中构造二次搜索曲线的一阶框架。3C-Search 直接沿这些曲线测试试探点，仅对被接受的点通过不可行性缩减步或度量投影进行校正。具体而言，我们从以下来源推导搜索曲线的二次项：(i) 正则等式约束的二阶导数，(ii) 光滑嵌入子流形的第二基本形式，(iii) 一般闭集的二阶切集。在适当的假设下，我们证明每次回溯曲线搜索均会终止，且每个聚点都是稳定点。此外，我们将 3C-Search 特化应用于正交性约束、固定秩流形等问题（原文在此处截断）。

    arXiv:2612.29158v1 Announce Type: cross  Abstract: Repeated projections or retractions during backtracking often dominate the per-iteration cost of constrained line-search methods. We propose Constraint-Curvature Curvilinear Search (3C-Search), a first-order framework that exploits constraint curvature to construct quadratic search curves in the ambient space. 3C-Search tests trial points directly along these curves and corrects only the accepted point with either an infeasibility-reduction step or a metric projection. Specifically, we derive the quadratic term of search curves from (i) second derivatives for regular equality constraints, (ii) the second fundamental form for smooth embedded submanifolds, and (iii) second-order tangent sets for general closed sets. Under suitable assumptions, we prove that each backtracking curvilinear search terminates and every accumulation point is stationary. Moreover, we specialize 3C-Search to orthogonality constraints, fixed-rank manifolds, and d
    
[^41]: 门控增量超连接：将残差混合与状态保留分离

    Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention

    [https://arxiv.org/abs/2612.29156](https://arxiv.org/abs/2612.29156)

    该论文提出门控增量超连接（GDHC），在现有读/写映射基础上通过结合全局衰减与写入对齐擦除来增加显式的状态保留控制，解决了残差混合无法衰减流平均分量的问题。

    

    超连接将 Transformer 的残差路径扩展为多个流，提供了超越模型深度和宽度的缩放维度。流形约束超连接（mHC）稳定了跨流混合，但仅靠混合并不能控制所携带状态被保留的程度：在精确的双随机混合下，当各层不断添加新输出时，流平均分量不会被衰减。我们对已训练模型的测量表明，该分量随深度增长的速度快于其余状态，同时写入门在训练过程中变得更加集中并丢失权重质量。这些观察促使我们提出门控增量超连接（GDHC），它在现有的读/写映射之外增加了显式的保留控制，将全局衰减与写入对齐擦除相结合。衰减调节整体保留程度，而擦除则沿传入写入方向选择性地衰减旧内容，且与写入强度无关。

    arXiv:2612.29156v1 Announce Type: cross  Abstract: Hyper-Connections (HC) expand Transformer residual pathways into multiple streams, offering a scaling dimension beyond model depth and width. Manifold-Constrained Hyper-Connections (mHC) stabilize cross-stream mixing, but mixing alone does not control how much of the carried state is retained: under exact doubly stochastic mixing, the stream-average component is left unattenuated as layers add new outputs. Our measurements on trained models show that this component grows faster across depth than the remaining state, while write gates become more concentrated and lose mass during training. These observations motivate Gated Delta Hyper-Connections (GDHC), which adds explicit retention control alongside the existing read/write maps by combining global decay with write-aligned erasure. Decay regulates overall retention, while erasure selectively attenuates old content along the incoming write direction, independently of write strength. Exp
    
[^42]: 在正确的坐标中生长：Schur 门控的函数保持网络扩展

    Growing in the Right Coordinates: Schur-Gated Function-Preserving Network Expansion

    [https://arxiv.org/abs/2612.29153](https://arxiv.org/abs/2612.29153)

    提出 Sketch-Schur-OST 方法，通过单一条件 Schur 度量与完整的 SPD 架构门控，将新增方向的表示互补性与优化坐标条件化统一起来，实现不改变原有预测的函数保持网络扩展。

    

    在需要额外容量但又不希望重新开始训练时，在不改变网络当前预测的前提下扩展已训练的网络是非常有用的。然而在这种设定下，仅仅添加新参数是不够的：新增的方向应当与继承下来的模型互补，并且应当在优化器能够有效使用的坐标系中进行参数化。现有的网络增长与条件化方法通常将这两个问题分开处理。我们提出了 Sketch-Schur-OST，一种联合处理表示几何与优化几何的函数保持网络扩展方法。其核心思想是使用单一的条件 Schur 度量来确定：哪些候选方向能够在继承的切空间之外提供新信息、这些方向相对于现有参数应如何传输，以及得到的坐标应如何通过完整的 SPD 架构门进行条件化。我们证明了该构造保持了……（原文摘要在此处被截断）

    arXiv:2612.29153v1 Announce Type: new  Abstract: Expanding a trained network without changing its current predictions is useful when additional capacity is needed but restarting training is undesirable. In this setting, however, adding new parameters is not enough: the added directions should complement the inherited model, and they should be parameterized in coordinates that the optimizer can use effectively. Existing growth and conditioning methods typically address these two issues separately. We introduce Sketch-Schur-OST, a function-preserving network expansion method that treats representation and optimization geometry jointly. The key idea is to use a single conditional Schur metric to determine which candidate directions add information beyond the inherited tangent space, how they should be transported relative to the existing parameters, and how the resulting coordinates should be conditioned through a full SPD architectural gate. We show that the construction preserves the in
    
[^43]: EMCoP：高效的多任务协作感知

    EMCoP: Efficient Multi-Task Cooperative Perception

    [https://arxiv.org/abs/2612.29142](https://arxiv.org/abs/2612.29142)

    提出EMCoP，一种高效的多任务协作感知方法，通过利用检测、分割等不同感知任务之间信息的重叠性来消除冗余的特征共享，从而在支持路径规划等安全关键决策的同时大幅降低共享带宽的压力。

    

    协作感知通过交换来自不同视角的信息，帮助联网的智能体理解其周围环境。现有的协作感知方法通常只针对单个感知任务来优化信息共享。然而，智能体需要同时运行多个任务，以支持诸如路径规划和避障等安全关键决策。例如，结合周围物体的位置、其预期运动以及道路布局，有助于智能体规划出可行的路径。对最先进框架的一种简单扩展方式是为所有任务独立地交换信息，这会给共享带宽带来沉重的负担。然而，不同任务之间可能存在信息重叠：例如，检测和分割都可以表明某个区域已被占用。如果其中任何一个任务已提供足够的信息来支持绕行规划，那么共享来自两个任务的额外特征可能只会改善各自任务的预测结果，而不会改善路径规划的效果。Motiv...（原文摘要在此处截断）

    arXiv:2612.29142v1 Announce Type: cross  Abstract: Cooperative perception helps connected agents understand their surroundings by exchanging information from different viewpoints. Existing cooperative perception methods often optimize sharing for individual perception tasks. However, agents need to run multiple tasks simultaneously to support safety-critical decisions such as path planning and obstacle avoidance. For instance, combining a surrounding object's position, its expected movement and road layout helps an agent plan a feasible path. A naive extension of state-of-the-art frameworks would be to exchange information for all tasks independently, imposing heavy strain on shared bandwidth. However, tasks can provide overlapping information: e.g., detection and segmentation can both indicate that a region is occupied. If either provides enough information to plan around it, sharing additional features from both may improve their separate predictions without improving the path. Motiv
    
[^44]: MirageBench：滞后因果发现在何种条件下能够在潜在混淆中幸存？

    MirageBench: When Does Lagged Causal Discovery Survive Latent Confounding?

    [https://arxiv.org/abs/2612.29138](https://arxiv.org/abs/2612.29138)

    本文提出了MirageBench基准数据集和POLE评估协议，通过在不同混淆强度下保留滞后边真实标签，并从配对排序、工作点、滞后定位和误差控制四个维度分离评估，系统性地考察了潜在混淆对多变量时间序列滞后因果发现方法可靠性的影响。

    

    潜在混淆是指一个未被观测的共同原因影响多个可观测变量，从而诱导出可能被误认为直接因果关系的依赖性。然而，在混淆程度不断增强的情况下，因果发现的可靠性仍然难以评估。在本工作中，我们在由平稳线性高斯向量自回归过程生成的观测多变量时间序列中研究这一问题，其中直接的滞后关系提供了一个明确的结构目标。我们提出了MirageBench，它在不同混淆强度下保留滞后边的真实标签（ground truth），同时还改变可观测变量的数量、记录长度以及潜在驱动因素的数量。为了比较异构的方法输出，我们引入了POLE，这是一种面向输出的评估协议，分别评估配对排序、工作点、滞后定位和误差控制。受控实验揭示了三个发现。首先，在潜在混淆下，各方法表现出……

    arXiv:2612.29138v1 Announce Type: new  Abstract: Latent confounding occurs when an unobserved common cause influences multiple observed variables, inducing dependence that can be mistaken for a direct causal relation. Yet the reliability of causal discovery under increasing confounding remains difficult to assess. In this work, we study this problem in observational multivariate time series generated by a stationary linear-Gaussian vector autoregression, where direct lagged relations provide an explicit structural target. We introduce MirageBench, which preserves lagged-edge ground truth across confounding strengths and also varies the number of observed variables, record length, and the number of latent drivers. To compare heterogeneous method outputs, we introduce POLE, an output-aware protocol that separately evaluates Pair ranking, Operating points, Lag localization, and Error control. Controlled experiments reveal three findings. First, under latent confounding, methods exhibit he
    
[^45]: Iditarod：什么才是好的分布式追踪表示？

    Iditarod: What Makes a Good Distributed Trace Representation?

    [https://arxiv.org/abs/2612.29133](https://arxiv.org/abs/2612.29133)

    该论文提出了Iditarod——首个基于真实世界数据的分布式追踪表示学习多任务基准，结合Datadog 318万条追踪语料和Uber数据子集，通过四个任务从单条追踪属性保留与下游应用效能两个维度系统评估追踪表示的质量。

    

    分布式追踪（基于图的单次请求执行记录）对于理解和运维各行各业的生产软件系统至关重要，可支持安全防护、性能优化和调试。然而，尽管AI驱动的软件工程和图表示学习都在快速进展，分布式追踪在机器学习领域却相对较少受到关注。我们通过Iditarod填补了这一空白，这是首个基于真实数据的分布式追踪表示学习多任务基准。Iditarod将来自Datadog内部系统的318万条追踪记录构成的新语料库与Uber追踪语料库的一个子集相结合。其四个任务从两个互补的维度评估表示质量：（a）通过两个内在任务衡量对单条追踪关键属性的保留程度，（b）通过追踪检索任务和多模态（任务，此处摘要原文截断）……

    arXiv:2612.29133v1 Announce Type: cross  Abstract: Distributed traces (graph-based records of individual request executions) are critical for understanding and operating production software systems across industries, supporting security, performance optimization, and debugging. However, they have received comparatively little attention in machine learning, despite rapid progress in both AI-driven software engineering and graph representation learning. We address this gap with Iditarod, the first multitask benchmark for distributed trace representation learning on real-world data. Iditarod combines a new corpus of 3.18 million traces from Datadog's internal systems with a subset of the Uber trace corpus. Its four tasks evaluate two complementary aspects of representation quality: (a) preserving key properties of individual traces through two intrinsic tasks and (b) providing efficient and performant embeddings for downstream applications through the Trace Retrieval task and the multimod
    
[^46]: 超越训练的人体活动识别：基于大语言模型的权重空间编程

    Beyond Training in Human Activity Recognition: Weight-Space Programming with LLMs

    [https://arxiv.org/abs/2612.29121](https://arxiv.org/abs/2612.29121)

    本文首次实证研究了让大语言模型直接“编写”零初始化一维CNN权重的权重空间编程方法在可穿戴人体活动识别中的效果，发现随着可用信息从领域知识、评估反馈到少量标注样本逐步增加，Claude Opus的准确率可从41.5%提升至79%-81%，但仍不及传统监督训练。

    

    权重空间编程（WSP）是一项近期的研究进展，其核心思想是让通用大语言模型（LLM）直接编写神经网络的参数，而不是通过基于梯度的优化来学习这些参数。本工作对WSP在可穿戴人体活动识别（HAR）中的应用进行了实证研究。研究要求三个Claude模型（Haiku、Sonnet和Opus）在四个公开数据集上，为一个固定的、零初始化的一维卷积神经网络分配权重和偏置，并遵循一个渐进式协议：可用信息从仅依赖领域知识开始，逐步增加聚合评估反馈，最后提供每个类别少量已标注的时间窗口。结果显示，Opus在仅依赖先验知识时达到41.5%的平均准确率；借助反馈后这一数字升至66.1%；在协议结束时，四个数据集中的三个达到了79%-81%的准确率。然而，传统监督训练的表现仍然优于（摘要在此处截断）

    arXiv:2612.29121v1 Announce Type: new  Abstract: Weight-Space Programming (WSP) is a recent development in which general-purpose Large Language Models (LLMs) directly write the parameters of neural networks instead of learning them through gradient-based optimization. This work presents an empirical investigation of WSP for wearable Human Activity Recognition (HAR). Three Claude models (Haiku, Sonnet and Opus) are instructed to assign the weights and biases of a fixed, zero-initialized one-dimensional convolutional neural network on four public datasets, following a progressive protocol in which the available information increases from domain knowledge alone to aggregate evaluation feedback and, finally, to a few labeled windows per class. Opus achieves an average accuracy of 41.5% when relying solely on prior knowledge. This figure rises to 66.1% with feedback and to 79%-81% on three of the four datasets at the end of the protocol. Nevertheless, conventional supervised training outper
    
[^47]: 数约束，而非数测试：基于执行反馈的强化学习中的验证器多样性

    Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback

    [https://arxiv.org/abs/2612.29096](https://arxiv.org/abs/2612.29096)

    论文提出用“有效约束计数”来衡量RLVR中测试套件的真实区分能力，发现大量测试实际表达同一约束（约四分之三的通过部分测试的程序会通过全部测试），并证明通过选择能最大化约束多样性的测试子集来计算奖励，可更有效地训练代码生成策略。

    

    基于可验证奖励的强化学习（RLVR）通过测试套件来训练代码生成策略，因此其学习上限由该套件所能区分的差异决定。实践中人们通常用测试的数量来概括一个测试套件。然而，如果没有被采样的程序能够区分两个测试，那么这两个测试表达的是同一个约束，即使由二十个测试计算出的奖励也只有两个取值。我们转而测量这些区分度：将套件中的测试按照它们在来自固定检查点的二十个程序上产生的通过/失败列进行分组，并统计不同列的数量，即“有效约束计数”。实践中的差距很大：在通过五测试套件中至少一个测试的生成结果中，四分之三通过了全部五个测试，而且这一比例在三个不同模型之间几乎保持不变。随后，我们保持任务、提示和测试数量不变，仅改变奖励所读取的三个测试，在9,535个任务（其中1,907个为保留任务）上进行了实验，涵盖五种选择规则和三……

    arXiv:2612.29096v1 Announce Type: new  Abstract: Reinforcement learning from verifiable rewards (RLVR) trains a code policy against a test suite, so what it can learn is bounded by the distinctions that suite draws. Practice summarises a suite by the number of tests it holds. If no sampled program separates two tests, they state the same constraint, and a reward computed from twenty of them still takes only two values. We measure the distinctions instead, grouping a suite's tests by the pass and fail column they produce over twenty programs from a fixed checkpoint, and counting the distinct columns, the effective constraint count. The gap is wide in practice: among generations that pass at least one test of a five test suite, three quarters pass all five, a share that barely moves across three different models. We then hold the tasks, the prompt and the test count fixed and vary only which three tests the reward reads, over 9,535 tasks with 1,907 held out, five selection rules and thre
    
[^48]: Mosaic：利用块表示改进视觉Transformer中的分布外检测

    Mosaic: Improving Out-of-Distribution Detection in Vision Transformers with Patch Representations

    [https://arxiv.org/abs/2612.29092](https://arxiv.org/abs/2612.29092)

    Mosaic是一种无需修改预训练骨干网络的后处理OOD检测方法，通过将块标记表示聚合为图像描述符并组合全局与块特征空间中的马氏距离，持续提升视觉Transformer的分布外检测性能。

    

    分布外（OOD）检测对于视觉模型在安全敏感应用中的可靠部署至关重要。现有的后处理OOD检测器主要依赖于倒数第二层的全局表示，可能遗漏了保留在块标记中的分布信息。我们首先使用类条件马氏距离来考察这一差距，发现在匹配的分布内接受率下，全局表示和块表示所检测出的OOD样本存在部分差异。受此启发，我们提出了Mosaic，这是一种后处理OOD检测器，它将块标记表示聚合为图像描述符，单独对其类条件几何结构进行建模，并组合在全局特征空间和块特征空间中计算的马氏距离，而无需修改预训练的骨干网络。在多种视觉Transformer架构和预训练目标上开展的大量实验表明，Mosaic持续改进了OOD检测性能，降低了……

    arXiv:2612.29092v1 Announce Type: cross  Abstract: Out-of-distribution (OOD) detection is critical for reliable deployment of vision models in safety-sensitive applications. Existing post-hoc OOD detectors primarily rely on global representations from the penultimate layer, potentially missing distributional information retained in patch tokens. We first examine this gap using class-conditional Mahalanobis distances and find that global and patch representations detect partly different OOD samples at matched in-distribution acceptance. Motivated by this, we introduce Mosaic, a post-hoc OOD detector that aggregates patch-token representations into an image descriptor, models its class-conditional geometry separately, and combines Mahalanobis distances computed in global and patch feature spaces, without modifying the pretrained backbone. Extensive experiments across vision transformer architectures and pretraining objectives show that Mosaic consistently improves OOD detection, reducing
    
[^49]: 跨船型的神经船舶水动力学代理模型迁移学习

    Transfer Learning of a Neural Ship Hydrodynamics Surrogate across Vessel Families

    [https://arxiv.org/abs/2612.29083](https://arxiv.org/abs/2612.29083)

    本研究通过在游艇与挖泥船之间双向迁移ShipNet神经水动力学代理模型，比较了完全微调、冻结编码器头部适配与LoRA等策略，证明迁移学习可大幅降低为新型船舶构建代理模型所需的昂贵仿真成本，且最佳迁移策略取决于所预测的物理量。

    

    神经代理模型可以在不到一秒的时间内预测船体的水动力学特性，但将其扩展到新型船舶仍需要一套昂贵的新仿真。迁移学习虽然可以降低这一成本，但对于船舶而言，船体压力与自由面波场能否同样良好地迁移尚不明确。本研究扩展了ShipNet代理模型，从干船体几何形状、傅汝德数和吃水深度预测湿区范围、船体压力系数和波面高度。研究在游艇与挖泥船之间进行双向模型迁移，使用了280个船体的840次非线性势流仿真。在目标训练船体数量为5%至100%、并采用三个随机种子的情况下，比较了完全微调、冻结编码器下的预测头适配以及低秩自适应（LoRA）与从零开始训练的效果。最佳策略取决于所预测的物理量：对于船体压力，LoRA在10个设置中的8个中给出了最低的平均误差……

    arXiv:2612.29083v1 Announce Type: new  Abstract: Neural surrogates predict the hydrodynamics of a ship hull in a fraction of a second. Extending a surrogate to a new vessel type still requires a new set of costly simulations. Transfer learning can reduce this cost, but for ships it is unclear whether hull pressure and the free-surface wave field transfer equally well. This study extends the ShipNet surrogate to predict the wetted region, the hull pressure coefficient and the wave elevation from the dry hull geometry, the Froude number and the draft. We transfer the model in both directions between yachts and dredgers, using 840 nonlinear potential-flow simulations of 280 hulls. Full fine-tuning, head adaptation on a frozen encoder and low-rank adaptation (LoRA) are compared with training from scratch, at 5 to 100% of the target training hulls and with three seeds. The best strategy depends on the predicted quantity. For hull pressure, LoRA gives the lowest mean error in 8 of 10 setting
    
[^50]: 循环能在多大程度上替代参数？循环神经网络的尖锐参数-计算前沿

    How Much Can Loops Replace Parameters? Sharp Parameter-Computation Frontiers for Looped Neural Networks

    [https://arxiv.org/abs/2612.29078](https://arxiv.org/abs/2612.29078)

    该论文为循环 ReLU 网络建立了尖锐的参数-计算理论边界，证明 $J$ 个存储模块配合 $T$ 次调用可达到 $(JT)^{-1/d}$ 阶的最优最坏情形一致误差，表明只要保持乘积 $JT$ 固定，更少的参数模块可以被成比例更多的循环调用精确补偿而不损失逼近阶。

    

    在循环网络、迭代细化和循环深度语言模型中，跨深度复用神经模块的做法十分常见，因为它能够在参数存储不成比例增加的情况下实现更多计算。尽管近期结果令人鼓舞，但复用的数量和时机如何共同决定逼近精度仍是一个基本悬而未决的问题。我们研究了具有 $J$ 个存储模块和 $T$ 次调用预算的多阶段循环 ReLU 网络。我们首先建立了一个尖锐的参数-计算前沿：对于 $[0,1]^d$ 上有界的单位-Lipschitz 函数，在固定 $d$ 且任意 $1 \le J \le T$ 的条件下，最优的最坏情形一致误差为 $(JT)^{-1/d}$ 阶，该误差由一个显式循环构造实现，每个模块具有 $\widetilde O(d^2)$ 个参数，其中 $\widetilde O$ 隐藏了 $d$ 中的对数因子。保持乘积 $JT$ 固定时，可以用成比例更多的调用来弥补更少的存储模块，从而保持逼近阶。随后我们研究……

    arXiv:2612.29078v1 Announce Type: new  Abstract: Reusing neural modules across depth is common in recurrent networks, iterative refinement, and recurrent-depth language models, as it enables more computation without a proportional increase in parameter storage. Despite promising recent results, how the amount and timing of reuse jointly determine approximation accuracy remains largely open. We study multi-stage looped ReLU networks with $J$ stored modules and a budget of $T$ calls. We first establish a sharp parameter-computation frontier: for bounded unit-Lipschitz functions on $[0,1]^d$, the optimal worst-case uniform error is of order $(JT)^{-1/d}$ for fixed $d$ and every $1 \le J \le T$, achieved by an explicit recurrent construction with $\widetilde O(d^2)$ parameters per module, where $\widetilde O$ hides logarithmic factors in $d$. Keeping the product $JT$ fixed allows fewer stored modules to be offset by proportionally more calls, preserving the approximation order. We then stu
    
[^51]: 深度测试时训练记忆的稳定性：发散与静默坍缩

    Stability of deep test-time-training memories: divergence and silent collapse

    [https://arxiv.org/abs/2612.29065](https://arxiv.org/abs/2612.29065)

    该论文首次研究了本身作为深度网络的测试时训练记忆的稳定性，在两个独立实现上揭示了其两种失效模式——由内部损失曲率随权重增长而引发的学习发散，以及静默坍缩。

    

    由 Titans 和 ATLAS 推广的测试时训练记忆，将过去的信息存储在一个小型神经网络的权重中。当模型读取输入序列时，该网络持续学习：每个新 token 都会触发一次针对网络预测误差的梯度步更新。因此，无论上下文长度如何，记忆都能以固定成本进行更新。这种机制是脆弱的。记忆是一个被其必须保留的数据不断改写的网络，已有若干工作报告了其不稳定性。然而，对于本身就是一个深度网络的记忆，目前尚未建立起任何稳定性条件。我们在两个独立的实现上研究了这种稳定性：我们自己的实现以及使用最广泛的开源实现。我们发现这些记忆存在两种失效方式。第一种是发散。记忆所学习的误差，即其内部损失，其曲率依赖于记忆的权重本身。当权重增长时，曲率也随之增长，下一个梯度步会使……

    arXiv:2612.29065v1 Announce Type: cross  Abstract: Test-time-training memories, popularised by Titans and ATLAS, store the past in the weights of a small neural network. This network keeps learning while the model reads the input sequence: each new token triggers a gradient step on the network's prediction error. The memory thus updates at a fixed cost, regardless of the context length. The mechanism is fragile. The memory is a network continuously rewritten by the data it must retain, and several works report instabilities. Yet no stability condition has been established for a memory that is itself a deep network. We study this stability on two independent implementations, ours and the most widely used open implementation. We find two ways in which these memories fail. The first is divergence. The error on which the memory learns, its inner loss, has a curvature that depends on the memory's weights themselves. When the weights grow, the curvature grows, the next gradient step makes th
    
[^52]: Kohn-Sham 哈密顿量的逐步精化与无标签误差排序

    Stepwise Refinement and Label-Free Error Ranking for Kohn-Sham Hamiltonians

    [https://arxiv.org/abs/2612.29050](https://arxiv.org/abs/2612.29050)

    提出了 HIVE 等变哈密顿量预测模型，通过迭代 rollout 的逐步估计取平均得到最终哈密顿量，并利用这些估计的离散度作为无标签误差评分，从而识别出需要重新进行 DFT 计算的不可靠预测。

    

    机器学习的 Kohn-Sham 哈密顿量可以绕过昂贵的自洽密度泛函理论（DFT）计算，但其实际应用需要识别出误差较大、应当用 DFT 重新计算的预测。在本工作中，我们提出了 HIVE（Hamiltonian Iterative Velocity Estimator，哈密顿量迭代速度估计器），一个等变哈密顿量预测模型，它同时还能提供一种无需在预测 rollout 之外进行额外场评估的误差排序。在训练过程中，模型只看到从零到目标哈密顿量这条确定性路径上随机采样的一点。在推理阶段，我们将同一个场反复应用于其不断演化的哈密顿量预测，我们将这一过程称为 rollout。通过这一策略，对逐步估计取平均即可得到最终哈密顿量，而它们的离散程度则提供了一个无标签的分数，用于对可能失败的预测进行排序。我们在四个采用 PBE 和 HSE06 标签的周期性基准上测试了 HIVE，结果显示性能得到提升（摘要原文在此处被截断）。

    arXiv:2612.29050v1 Announce Type: cross  Abstract: Machine-learned Kohn-Sham Hamiltonians can bypass costly self-consistent density functional theory (DFT) calculations, but their practical use requires identifying predictions with large errors that should be recomputed with DFT. In this work, we introduce HIVE (Hamiltonian Iterative Velocity Estimator), an equivariant Hamiltonian prediction model that also provides an error ranking that needs no field evaluations beyond the prediction rollout. During training, the model sees one randomly sampled point on a deterministic path from zero to the target Hamiltonian. At inference, we repeatedly apply the same field to its evolving Hamiltonian prediction, a process we call the rollout. With this strategy, averaging the stepwise estimates gives the final Hamiltonian, while their dispersion provides a label-free score for ranking likely failures. We test HIVE across four periodic benchmarks with PBE and HSE06 labels, and the results improve th
    
[^53]: DirectAct：动作专家可以直接预测动作块而无需去噪

    DirectAct: Action Experts Can Just Predict the Action Chunk without Denoising

    [https://arxiv.org/abs/2612.29037](https://arxiv.org/abs/2612.29037)

    DirectAct提出了一种确定性方法，通过将动作内容嵌入置零并利用机器人演示直接监督完整动作块，使动作专家无需迭代去噪即可单次前向传播预测动作块，在保持控制性能的同时大幅降低计算成本。

    

    世界动作模型（WAM）和视觉-语言-动作模型（VLA）中的流匹配动作专家通常通过迭代去噪来生成动作块。直接预测能否在保持控制性能的同时减少计算量？我们提出了DirectAct，这是一种确定性方法，它保留了条件化骨干网络和动作专家的架构。我们将投影的动作内容嵌入设为零，并使用机器人演示数据直接监督完整的动作块。DirectAct只需单次前向传播，无需噪声采样、速度积分或教师蒸馏。我们在两个混合Transformer（MoT）模型中比较了动作生成方法：Fast-WAM和基于π0.5的π风格VLA。我们在每种设置中匹配训练数据和预算，并在Fast-WAM中保留视频预测目标。在Fast-WAM/RoboTwin上，传统流匹配的单步积分和Me……（摘要在此处截断）

    arXiv:2612.29037v1 Announce Type: cross  Abstract: Flow-matching action experts in world action models (WAMs) and vision-language-action models (VLAs) typically generate action chunks through iterative denoising. Can direct prediction reduce computation while preserving control performance? We introduce DirectAct, a deterministic approach that preserves the architecture of both the conditioning backbone and the action expert. We set the projected action content embeddings to zero and directly supervise the full action chunk using robot demonstrations. DirectAct requires a single forward pass, with no noise sampling, velocity integration, or teacher distillation. We compare action generation methods in two Mixture-of-Transformers (MoT) models, Fast-WAM and a $\pi$-style VLA based on $\pi_{0.5}$. We match training data and budgets within each setting and retain the video prediction objective in Fast-WAM. On Fast-WAM/RoboTwin, both one-step integration of conventional flow matching and Me
    
[^54]: Usersonas：语言模型如何持有和使用关于用户的信息

    Usersonas: How Language Models Hold and Use Information About the User

    [https://arxiv.org/abs/2612.29034](https://arxiv.org/abs/2612.29034)

    该研究在开放权重语言模型中追踪用户信息从输入到回复的流动，发现模型对用户的显式描述与实际对待方式可能不一致——当系统提示信息与模型推断信息冲突时，模型的回答和回复会各自遵循不同的信息来源。

    

    经过训练后调整的语言模型被设计为扮演助手角色，但预训练模型可以同时扮演助手和用户。在后训练之后，助手仍会推断用户是谁——我们将这一角色称为“用户画像”——并据此调整其回应方式，因此模型如何接收和使用关于用户的信息决定了用户会受到怎样的对待。我们在开放权重模型中追踪了这些信息从用户话语和系统提示到助手回复的流动路径。我们发现模型可能以一种方式描述用户，却以另一种方式对待他们。就情感而言，模型被告知的用户信息与其从用户文字中推断的信息沿着部分分离的方向存在。当被告知的信息与推断的信息发生冲突时，模型的陈述可能遵循其中一方，而其回复却遵循另一方：当模型被告知用户是儿童而用户写作却像成年人时，模型在被直接询问时会称用户是成年人，但其回复却常常表现得像对待另一种身份的用户一样。

    arXiv:2612.29034v1 Announce Type: cross  Abstract: Post-trained language models are designed to play an assistant, but pre-trained models can play both assistant and user. After post-training, the assistant still infers who the user is, a character we call the usersona, and shapes its messages to them, so how the model takes in and uses information about the user determines how a user is treated. We trace this information from the user's words and the system prompt into the assistant's reply in open-weight models. We find that the model can describe a user one way and treat them another. For emotions, what the model is told about the user and what it infers from the user's writing lie along partly separate directions. When what the model is told conflicts with what it infers, its statements can follow one while its replies follow the other: told that a user is a child while the user writes like an adult, the model says the user is an adult when asked directly, yet often replies as if t
    
[^55]: HyperBeam：面向下一代（NextG）网络的基于码本的波束赋形

    HyperBeam: Codebook-based beamforming for NextG networks

    [https://arxiv.org/abs/2612.29033](https://arxiv.org/abs/2612.29033)

    提出了基于超维计算（HDC）的HyperBeam码本波束赋形框架，在准确率接近最强深度学习基线的同时，显著降低延迟、内存和推理能耗，更适合边缘和星载平台的部署。

    

    波束赋形是下一代地面和非地面网络中的一项关键控制功能，但现有的神经波束管理方法由于在延迟、内存流量和推理能耗方面的需求，对于边缘和星载平台来说成本可能过高。本文提出了HyperBeam，一个用于数字码本波束赋形的超维计算框架。HyperBeam使用傅里叶特征编码将雷达、信道或通信特征编码为高维向量，学习波束类别原型，并通过对学习到的码本表示进行联想搜索来完成波束选择。我们在地面6G和卫星波束赋形数据集上对HyperBeam进行了评估，并将其与MLP、CNN、LSTM以及基于transformer的基线方法进行比较。在三个数据集上的实验结果表明，HyperBeam的平均top-1准确率与最强深度学习基线的差距在2%以内，同时平均top-5准确率提升了更多。

    arXiv:2612.29033v1 Announce Type: new  Abstract: Beamforming is a key control function in NextG terrestrial and non-terrestrial networks, but existing neural beam management methods can be costly for edge and on-board platforms due to their latency, memory traffic, and inference-energy demands. This paper presents HyperBeam, a Hyperdimensional Computing (HDC) framework for digital codebook-based beamforming. HyperBeam encodes radar, channel, or communication features into high-dimensional vectors using Fourier feature encoding, learns beam-class prototypes, and performs beam selection through associative search over the learned codebook representations. We evaluate HyperBeam on terrestrial 6G and satellite beamforming datasets and compare it against MLP, CNN, LSTM, and transformer-based baselines. Experimental results on three datasets show that HyperBeam achieves an average top-1 accuracy within 2% of the strongest deep-learning baseline while improving average top-5 accuracy by more 
    
[^56]: 在预训练的类增量学习中，Logit蒸馏保留了什么？

    What Does Logit Distillation Preserve in Pre-Trained Class-Incremental Learning?

    [https://arxiv.org/abs/2612.29026](https://arxiv.org/abs/2612.29026)

    本文研究了类增量学习中Logit蒸馏因掩码而省略的约束的作用，证明丢弃未观察类别的蒸馏坐标并非无害简化：移除它们虽有利于新类学习，但对最终准确率的影响随训练设置而逆转，且残余损失主要源于跨任务判别能力的下降。

    

    存储Logit回放通过缓存模型早期的输出并在后续训练中向其回归，来缓解类增量学习中的遗忘问题。然而，在使用固定分类头的情况下，每个被保存的样本还包含在存储时刻没有正训练样本的那些类别的输出。丢弃这些坐标、只在已观察到的类别上进行蒸馏，看似是一种无害的简化。我们研究了这些被省略的约束究竟保留了什么，并证明这种简化并非无害。移除这些约束始终能促进新类的学习，但其对最终准确率的净效应在不同的训练设置中会发生逆转。将掩码蒸馏的梯度放大以匹配相同模型状态下完整梯度的幅值，也无法恢复完整蒸馏所能达到的准确率，且剩余的性能损失主要集中于任务间的判别，而非任务内的分类。

    arXiv:2612.29026v1 Announce Type: cross  Abstract: Stored-logit replay mitigates forgetting in class-incremental learning by caching earlier outputs of the model and regressing to them during later training. With a fixed classification head, however, every saved example also carries outputs for classes that had no positive training examples at the time of storage. Discarding those coordinates and distilling only over classes already observed appears to be a harmless simplification. We investigate what these omitted constraints preserve and show that the simplification is not harmless. Removing them consistently eases the acquisition of new classes, yet its net effect on final accuracy reverses across training settings. Amplifying the masked distillation gradient to match the full-gradient magnitude at the same model state does not recover full-distillation accuracy, and the remaining loss concentrates in discrimination between tasks rather than classification within a task. Local gradi
    
[^57]: MultiProjHD：面向高效边缘推理的投影对齐无监督超维计算集成方法

    MultiProjHD: Projection-Aligned Unsupervised HDC Ensembles for Efficient Edge Inference

    [https://arxiv.org/abs/2612.29011](https://arxiv.org/abs/2612.29011)

    MultiProjHD通过自助采样、学习器特定随机投影和投影对齐构建无监督超维计算集成，在五个数据集上将聚类准确率最多提升8%、保留质心数量最多减少7.7倍，实现无需保留完整集成的高效单模型边缘推理。

    

    嵌入式系统常常需要在严格的资源约束下从无标签数据中学习。超维计算对这种场景很有吸引力，但无监督HDC的聚类精度仍然有限。集成学习可以提高鲁棒性，然而无监督HDC集成难以组合，因为独立训练的聚类缺乏基于标签的对应关系，并且可能处于不同的投影超空间中。我们提出了MultiProjHD，它将自助采样和各学习器特定的随机投影与投影对齐相结合，映射到统一的HDC空间，随后进行学习器内部以及跨学习器的质心合并。在五个数据集上，MultiProjHD相比现有无监督HDC基线将聚类准确率最高提升8%，同时将保留的集成质心数量最多减少7.7倍。所得模型保持了单模型推理，部署时无需保留完整的集成模型。

    arXiv:2612.29011v1 Announce Type: cross  Abstract: Embedded systems often need to learn from unlabeled data under tight resource constraints. Hyperdimensional computing (HDC) is attractive for this setting, but unsupervised HDC still suffers from limited clustering accuracy. Ensemble learning can improve robustness, yet unsupervised HDC ensembles are difficult to combine because independently trained clusters lack label-based correspondence and may reside in different projected hyperspaces. We propose MultiProjHD, which combines bootstrap sampling and learner-specific random projections with projection alignment into a common HDC space, followed by intra- and inter-learner centroid consolidation. Across five datasets, MultiProjHD improves clustering accuracy by up to 8% over existing unsupervised HDC baselines while reducing the retained ensemble centroids by up to 7.7x. The resulting model preserves single-model inference without retaining the complete ensemble during deployment.
    
[^58]: 通过依赖调整假阴性控制实现基于特征的迁移学习

    Feature-Based Transfer Learning via Dependence-Adjusted False Negative Control

    [https://arxiv.org/abs/2612.29006](https://arxiv.org/abs/2612.29006)

    该论文提出了一个仅依赖源域汇总统计量的特征迁移学习框架，通过依赖调整的假阴性控制实现预测变量降维，并建立了岭回归与无岭回归下的预测理论，指出目标信号保留与模型维度缩减是决定迁移预测收益的关键因素。

    

    迁移学习通过利用来自相关源域的信息来改进目标域的预测。我们研究了一个面向高维线性回归的基于特征的迁移框架，该框架仅使用源域的汇总统计量。源信息首先被用于通过假阴性控制构建一个缩减的预测变量集合，随后在目标域中使用岭回归或无岭回归对保留的预测变量进行重新拟合。我们为基于子集的特征迁移建立了一般性的预测理论，并推导出岭回归和无岭回归的显式结果。该理论指出，目标信号保留程度与缩减后的模型维度是决定预测性能提升的关键量，并给出了估计量特定的条件，在这些条件下降维带来的收益超过因遗漏目标信号而造成的损失。在这些结果的指导下，我们开发了一种依赖调整的假阴性控制程序，该程序利用（摘要在此处被截断）

    arXiv:2612.29006v1 Announce Type: cross  Abstract: Transfer learning improves prediction in a target domain by leveraging information from related source domains. We study a feature-based transfer framework for high-dimensional linear regression that uses only source-domain summary statistics. Source information is first used to construct a reduced predictor set through false negative control (FNC), after which the retained predictors are refitted in the target domain using ridge or ridgeless regression.   We develop a general prediction theory for subset-based feature transfer and derive explicit results for ridge and ridgeless regression. The theory identifies target signal retention and reduced model dimension as the key quantities governing prediction improvement, and gives estimator-specific conditions under which the benefit of dimension reduction outweighs the loss from missing target signals. Guided by these results, we develop a dependence-adjusted FNC procedure that exploits 
    
[^59]: 分子化现代人工智能模型

    Molecularizing Modern AI Models

    [https://arxiv.org/abs/2612.28996](https://arxiv.org/abs/2612.28996)

    本文提出“分子化”这一学习与编译变换方法，可将预训练神经网络（如Qwen3-0.6B/1.7B/4B）转化为能在CRN/DSD/DNA上自主执行的资源感知分子程序，并在27个模型-预算工作点上实现了零选择器遗憾。

    

    分子计算提供了化学并行性以及在生化环境中的直接运行能力，但现代神经网络并非为资源受限的分子基底而设计。我们研究了“分子化”：一种将预训练神经模块转化为资源感知分子程序的学习与编译变换。具体而言，分子化的学生模型适应非理想的原语；分子架构搜索（MAS）在编译器级预算约束下提出候选结构；独立的验证集在MAS与匹配的显著性候选之间进行选择；硬性提交之后进行恢复；已提交的程序最终被降低为可自主执行的CRN/DSD/DNA形式。在Qwen3-0.6B、1.7B和4B三个模型上，同一套冻结协议在27个模型-预算工作点上相对事后评估oracle实现了零观测选择器遗憾，仅在极端的1.7B预算下出现两次偏离MAS的切换。基于冻结的WikiText做出的选择也与事后……

    arXiv:2612.28996v1 Announce Type: cross  Abstract: Molecular computation offers chemical parallelism and direct operation in biochemical environments, but modern neural networks are not written for resource-limited molecular substrates. We study molecularization: a learning-and-compilation transformation of pretrained neural modules into resource-aware molecular programs. A molecularized student adapts to non-ideal primitives; molecular architecture search (MAS) proposes structures under compiler-level budgets; an independent validation split selects between MAS and matched saliency candidates; hard commitment is followed by recovery; and the committed program is lowered toward autonomous CRN/DSD/DNA execution. Across Qwen3-0.6B, 1.7B, and 4B, one frozen protocol over 27 model--budget operating points yields zero observed selector regret relative to a post-hoc evaluation oracle, with two switches away from MAS at extreme 1.7B budgets. Frozen WikiText choices also match the post-hoc can
    
[^60]: 低秩马尔可夫决策过程的近最优PAC学习

    Near-optimal PAC Learning for Low-rank MDPs

    [https://arxiv.org/abs/2612.28975](https://arxiv.org/abs/2612.28975)

    该论文提出了一种不确定性标记算法，仅使用最大似然估计预言机和多项式额外计算，即可在时齐与非时齐低秩马尔可夫决策过程中实现近最优样本复杂度的PAC学习。

    

    低秩马尔可夫决策过程（MDPs）为具有未知表征的大规模或连续状态空间中的强化学习提供了一个通用框架。然而，能否仅通过最大似然估计（MLE）预言机和多项式级别的额外计算来实现近最优的样本复杂度，此前仍不清楚。在这项工作中，我们针对每步奖励已知且取值在[0,1]区间内的“概率近似正确”（PAC）学习问题解决了这一疑问。我们为时齐和非时齐MDP提出了一种不确定性标记算法。其探索奖励通过“至少出现一个不确定性标记”的概率来控制整个轨迹上的模型误差。该算法仅使用MLE作为其唯一的优化预言机，其中奖励估计和乐观规划借助拟合模型评估与样本在多项式时间内实现。我们证明，以至少1-δ的概率，该算法返回一个ε-最优策略（摘要在此处截断）。

    arXiv:2612.28975v1 Announce Type: new  Abstract: Low-rank Markov decision processes (MDPs) provide a general framework for reinforcement learning in large or continuous state spaces with unknown representations. However, whether near-optimal sample complexity can be achieved using only a maximum-likelihood estimation (MLE) oracle and polynomial additional computation remains unclear. In this work, we resolve this question for probably approximately correct (PAC) learning with known per-step rewards in $[0,1]$. We propose an uncertainty marking algorithm for both time-homogeneous and time-inhomogeneous MDPs. Its exploration bonus controls the model error over a whole trajectory using the probability of at least one uncertainty mark. The algorithm uses MLE as its only optimization oracle, with bonus estimation and optimistic planning implemented in polynomial time using fitted-model evaluations and samples. We show that, with probability at least $1-\delta$, our algorithm returns an $\va
    
[^61]: FedHVLN：桥接异构模型以实现联邦视觉-语言导航

    FedHVLN: Bridging Heterogeneous Models for Federated Vision-Language Navigation

    [https://arxiv.org/abs/2612.28974](https://arxiv.org/abs/2612.28974)

    FedHVLN通过仅共享兼容的语言侧模块而保留各客户端异构的导航器，解决了联邦视觉-语言导航中模型参数形状不匹配的问题，并在R2R验证集上取得了64.45%的SR和61.69%的SPL。

    

    联邦视觉-语言导航（VLN）利用来自私有环境的智能体进行训练，但对原生模型取平均要求各模型参数形状相互匹配。我们提出了FedHVLN，它在保留每个客户端自身导航器的同时，共享兼容的语言侧模块。训练分为四个阶段：训练人类指令编码器与转换模块、联邦Speaker将本地路线上下文转换为伪指令、训练与人类特征对齐的特征生成器，以及伪指令导航。客户端在每个阶段仅上传被指定的共享模块；推理时采用人类指令路径。在Room-to-Room（R2R）验证集（来自56个先前见过的环境的1,021条保留指令）上，混合联邦达到了64.45%的成功率（SR）和61.69%的按路径长度加权成功率（SPL）。在匹配的训练运行结束时，跨宽度共享在汇总SR上比同宽度共享高出3.134个百分点。

    arXiv:2612.28974v1 Announce Type: cross  Abstract: Federated vision-language navigation (VLN) trains agents from private environments, but averaging native models requires matching parameter shapes. We introduce FedHVLN, which shares compatible language-side modules while retaining each client's navigator. Four stages train a human-instruction encoder and transformation, a federated Speaker that turns local route context into pseudo-instructions, a feature generator aligned with human features, and pseudo-instruction navigation. Clients upload only the shared modules designated at each stage; inference uses the human-instruction path. On the Room-to-Room (R2R) validation split (1,021 held-out instructions from 56 previously seen environments), the mixed federation reaches a 64.45% success rate (SR) and a 61.69% success weighted by path length (SPL). At the end of the matched training runs, cross-width sharing outperforms within-width sharing by 3.134 percentage points in pooled SR and 
    
[^62]: 视觉-语言模型中的面孔倒置效应

    Face inversion effects in a vision--language model

    [https://arxiv.org/abs/2612.28966](https://arxiv.org/abs/2612.28966)

    通用视觉-语言模型PaliGemma-3B在没有任何内置面孔偏好的情况下，表现出与人类相似的面孔倒置效应，且该效应在Mooney面孔上最为显著。

    

    在人类中，将面孔倒置会使人识别面孔归属的能力不成比例地大幅下降。对于双色调的Mooney面孔，倒置甚至会使人难以看出图像中描绘的是一张面孔。这种对面部特征正立排列的敏感性，能否在一个没有内置面孔偏好的系统中产生？我们让通用的视觉-语言模型PaliGemma-3B将图像分类为面孔或物体。该模型表现出面孔倒置效应，在Mooney图像中最为明显，因为这类图像中的单个特征难以被独立识别。当我们改变图像的大小和位置时，该效应依然存在，但在打乱图像后则基本消失。对于灰度照片，该效应较小且取决于刺激的选择。我们还要求模型检测面孔及若干常见物体类别。倒置对Mooney面孔检测的损害程度大于对其他……（原文摘要在此处截断）

    arXiv:2612.28966v1 Announce Type: cross  Abstract: In humans, turning a face upside down makes it disproportionately difficult to recognise whose face it is. With two-tone Mooney faces, inversion can make it difficult even to see that the image depicts a face at all. Can this sensitivity to the upright arrangement of facial features arise in a system with no inbuilt preference for faces? We asked PaliGemma-3B, a general-purpose vision--language model, to categorise images as faces or objects. The model showed a face inversion effect most clearly for Mooney images, in which individual features are difficult to recognise in isolation. The effect persisted when we varied the size and position of the images, but was largely lost when we scrambled them. For greyscale photographs the effect was smaller and depended on the choice of stimuli. We also asked the model to detect faces and several familiar categories of object. Inversion impaired the detection of Mooney faces more than that of the
    
[^63]: 更快、更轻、更好：压缩的地球观测基础模型

    Faster, lighter, better: compressed earth observation foundation models

    [https://arxiv.org/abs/2612.28965](https://arxiv.org/abs/2612.28965)

    提出了NewOrder框架，通过输出敏感评分、渐进式剪枝和代表性校准，在约50%编码器压缩率下对地球观测基础模型进行剪枝，并在绝大多数任务设置中优于其他剪枝方法。

    

    地球观测基础模型支持多样化的地理空间任务，但其适配和部署的计算成本可能十分高昂。我们提出了NewOrder，一个在完整下游微调之前对地球观测基础模型进行结构化剪枝的框架。随着预训练编码器与新初始化的解码器共同学习，结构重要性会随之改变，而异构的地球观测数据使重要性估计对校准输入较为敏感。NewOrder通过结合输出敏感评分、渐进式剪枝和代表性校准来应对这些挑战。在四个编码器和四个任务上的评估中，在约50%编码器压缩率下进行三种子实验，该框架在16个设置中的14个取得了对比剪枝方法中最优的平均性能，并在8个设置中超过了稠密模型的平均值。精度提升因任务而异：在HLS和DFC2020上任务平均值有所提升，在MMEarth上保持接近，在Five-Billion-Pixels上则有所下降。

    arXiv:2612.28965v1 Announce Type: new  Abstract: Earth observation foundation models (EOFMs) support diverse geospatial tasks, but adapting and deploying them could be computationally expensive. We introduce NewOrder, a framework for structured pruning of EOFMs before full downstream fine-tuning. Structural importance can change as the pretrained encoder and a newly initialized decoder learn together, while heterogeneous EO data make importance estimates sensitive to the calibration inputs. NewOrder addresses these challenges by combining output-sensitive scoring, progressive pruning, and representative calibration. Across four encoders and four tasks, three-seed evaluation at approximately 50% encoder compression gives the best mean performance among the compared pruning methods in 14 of 16 settings and exceeds the dense mean in 8. Accuracy gains are task-dependent: task averages improve on HLS and DFC2020, remain close on MMEarth, and decrease on Five-Billion-Pixels. Additionally, fu
    
[^64]: 地理空间基础模型的运行化落地：原则、框架、就绪度画像、失效模式与未来方向

    Operationalizing a Geospatial Foundation Model: Principles, Framework, Readiness Profile, Failure Modes, and Future Directions

    [https://arxiv.org/abs/2612.28957](https://arxiv.org/abs/2612.28957)

    本文提出一个系统化框架来评估地理空间基础模型部署后的运行行为，指出其运行表现主要由预处理、后处理、服务基础设施与治理接口等模型周边系统决定，而非模型本身，并给出就绪度画像、失效模式分析与开源实现。

    

    地理空间基础模型正在进入实际运行的地球观测管线中，服务于灾害响应、农业监测和环境核算等应用。尽管基准测试性能不断提升，但已部署管线在大规模运行时保持可预测表现的条件仍缺乏充分刻画。本文认为，一个已部署的地理空间基础模型的运行行为主要由模型周边的系统决定，包括预处理协议、参考产品、将分块推理组装为最终地理空间产品的后处理步骤、服务基础设施以及治理接口，而基础模型本身仅起次要作用。然而，目前没有任何现有评估实践系统地考察这一支撑体系。本文通过三项方法论贡献和一个已发布的实现来填补这一空白。首先，我们提出了一个系统框架，将已部署的地理空间基础模型管线分解为……

    arXiv:2612.28957v1 Announce Type: new  Abstract: Geospatial foundation models (GeoFMs) are entering operational Earth observation (EO) pipelines for disaster response, agricultural monitoring, and environmental accounting. Although benchmark performance has improved, the conditions under which a deployed pipeline behaves predictably at scale remain poorly characterized. We argue that the operational behavior of a deployed GeoFM is predominantly shaped by the system surrounding the model, i.e., preprocessing protocols, reference products, post-processing steps that assemble chunked inferences into final geospatial products, serving infrastructure, and governance interfaces, and only secondarily by the foundation model in isolation. Yet, no existing evaluation practice systematically examines this scaffold. This article addresses that gap through three methodological contributions and a released implementation. First, we propose a systems framework that decomposes a deployed GeoFM pipeli
    
[^65]: 预测一场“Gannon”风暴：时间序列基础模型能认出超级风暴吗？

    Forecasting a Gannon: Does a Time-Series Foundation Model Know a Superstorm When It Sees One?

    [https://arxiv.org/abs/2612.28912](https://arxiv.org/abs/2612.28912)

    本文首次系统评估了时间序列基础模型（TimesFM 3.0/2.5）在零样本条件下能否为罕见极端地磁暴（以2024年5月Gannon风暴为主）的恢复阶段生成有用的168小时情景预测，并与统计基线方法进行了对比检验。

    

    时间序列基础模型在多种数据上以零样本方式被广泛使用，但其预测情景对于罕见、极端的地球物理事件是否有效尚不清楚。我们在小时级Dst指数（用于定义地磁暴的环电流指数）上测试了TimesFM 3.0，并以TimesFM 2.5作为次要对照。在给定严重风暴发生后前13小时的数据以及512小时的上下文后，每个模型通过对其十分位预测进行一步祖先采样，为接下来的168小时（恢复阶段）生成了1000条情景路径。我们将其与均值回归跳跃扩散模型和历史类比自举法两种基线进行比较，评价指标包括0维持续性指纹（P1）、观测序列落入5-95%区间的覆盖率（P2）以及与两个基线的对比（P3）。主要研究对象是2024年5月的Gannon风暴；另用三个风暴检验稳健性，并单独报告了2025-2026年的两个风暴。实验协议、阈值和代码均进行了哈希存档……（摘要原文在此处截断）

    arXiv:2612.28912v1 Announce Type: new  Abstract: Time-series foundation models are used zero-shot on many kinds of data, but it is unclear whether their forecast scenarios are useful for rare, extreme geophysical events. We test TimesFM 3.0, with TimesFM 2.5 as a secondary arm, on hourly Dst, the ring-current index used to define geomagnetic storms. Given the first 13 hours after the onset of a severe storm and 512 hours of context, each model generated 1,000 scenario paths for the next 168 hours (the recovery phase) by one-step ancestral sampling from its decile forecasts. We compared them with a mean-reverting jump-diffusion and a historical-analog bootstrap, using a 0-dimensional persistence fingerprint (P1), coverage of the observed series by the 5-95% band (P2) and a comparison against both baselines (P3). The primary event was the May 2024 Gannon storm; three storms tested robustness, and two storms from 2025-2026 were reported separately. Protocol, thresholds and code were hashe
    
[^66]: GCFSim：学习用于移动 GUI 导航的目标条件功能相似性

    GCFSim: Learning Goal-Conditioned Functional Similarity for Mobile GUI Navigation

    [https://arxiv.org/abs/2612.28910](https://arxiv.org/abs/2612.28910)

    该论文提出 GCFSim，将移动 GUI 导航中的应用记忆检索形式化为目标条件图定位，通过学习目标条件下的功能相似性（而非单纯的视觉相似性或目标进度）来检索最能引导智能体下一步决策的已探索状态，从而在不增加推理延迟的情况下将 GUI 智能体适配到特定应用。

    

    在大规模移动轨迹语料库上训练的 GUI 智能体能够解决多样化的用户任务，然而在不增加推理延迟的前提下将其适配到特定应用仍然具有挑战性。离线探索应用、存储应用特定知识，并在导航过程中检索相关经验，是一种有前景的解决方案，由此引出一个关键问题：智能体接下来应该检索哪个先前观察过的屏幕？我们证明，仅依靠视觉相似性或目标进度都不足以解决该问题：视觉上截然不同的屏幕可能对任务支持等效的有用操作，而与目标距离相同的状态却可能需要不同的下一步操作。我们将应用记忆检索形式化为目标条件图定位问题：给定当前截图和用户目标，检索一个已探索的图状态，以引导智能体的下一步决策。对于每个目标，状态按照其支持的最优操作进行分组……（原文在此处截断）

    arXiv:2612.28910v1 Announce Type: cross  Abstract: GUI agents trained on large corpora of mobile trajectories can solve diverse user tasks, yet adapting them to a specific application without increasing inference latency remains challenging. Exploring the application offline, storing application-specific knowledge, and retrieving relevant experience during navigation offers a promising solution, raising a key question: which previously observed screen should the agent retrieve next? We show that neither visual similarity nor goal progress alone suffices. Visually distinct screens may support equivalent useful actions for a task, whereas states at equal distance from the goal may require different next actions. We formulate application-memory retrieval as goal-conditioned graph localization: given the current screenshot and user goal, retrieve an explored graph state that guides the agent's next decision. For each goal, states are grouped by the optimal actions they support and the goal
    
[^67]: 专家混合路由有多灵活？可行性、复杂性与实证极限

    How Flexible Is Mixture-of-Experts Routing? Feasibility, Complexity, and Empirical Limits

    [https://arxiv.org/abs/2612.28906](https://arxiv.org/abs/2612.28906)

    该论文从理论与实证两方面刻画了在不改变模型输出前提下 MoE 专家路由的可修改自由度：为因子化路由给出精确可行性判定与多项式时间调度，将耦合路由划分为可解与 NP 难情形并给出带最坏情况保证的确定性舍入算法，同时证明了改善负载均衡所必需的每 GPU 专家副本数的显存下界。

    

    在不显著改变模型输出的前提下，我们有多大自由度去修改专家路由？能否利用这种自由度来改善负载均衡？我们针对专家混合模型研究了这一问题：其中每个 token 会被发送到少数几个专家，而每层的延迟由最慢的 GPU 决定。只有当输出保持接近标称输出时，复制专家或采用替代路由才能减少过载。对于带有任意专家副本的因子化路由集合，我们给出了精确的可行性判定方法和多项式时间的调度方案。对于耦合路由，我们将可解的情形与 NP 完全及难以近似的情形区分开来，并给出了具有最坏情况保证的确定性舍入算法。在专家权重大小一致、静态固定放置且完整驻留于 GPU 显存的设定下，我们还证明了一个显存下界：当专家被完整存储且 token 保留其已分配的专家时，任何对峰值 GPU 负载的最坏情况保证都会迫使平均每 GPU 的专家副本数量达到某个下限。

    arXiv:2612.28906v1 Announce Type: new  Abstract: How much freedom do we have to change expert routing without significantly changing the model's output, and can we use that freedom to improve load balancing? We study this question for mixture-of-experts (MoE) models, where each token is sent to a few experts and the slowest GPU sets each layer's latency. Replication or alternate routing can reduce overload only if outputs stay close to nominal. For factorized route sets with arbitrary expert replicas, we give an exact feasibility test and polynomial-time schedule. For coupled routes, we separate tractable cases from NP-complete and hard-to-approximate ones and give deterministic rounding with a worst-case guarantee. Under static fixed placement with uniformly sized GPU-resident expert weights, we also prove a memory floor: when experts are stored in full and tokens keep their assigned experts, any worst-case guarantee on peak GPU load forces an average per-GPU number of expert copies t
    
[^68]: 通过多补丁表示克服在线持续自监督学习中的重放问题

    Overcoming Replay in Online Continual Self-Supervised Learning via Multi-Patch Representations

    [https://arxiv.org/abs/2612.28898](https://arxiv.org/abs/2612.28898)

    提出了一种无需重放样本的持续多补丁插件 CMP，通过从单个样本生成多个补丁并在共享特征空间中拉近其表示，有效缓解在线持续自监督学习中的灾难性遗忘，性能超越基于重放的方法。

    

    在线持续学习方法在单次遍历中于非平稳数据流上训练模型，每一步只能访问少量样本。为了缓解这种设置下的灾难性遗忘，大多数方法依赖于重放策略。然而，在具有严格隐私法规的应用中，重放的使用是被禁止的。为了解决这一限制，我们提出了持续多补丁方法，这是一种适用于现有自监督学习（SSL）策略的有效插件，避免了使用重放样本。CMP 从单个样本中生成多个补丁，并将它们投影到一个共享特征空间中，其中来自同一样本的补丁被相互拉近，而不会塌缩成一个点。与传统的 SSL 损失相比，强制多补丁关系改善了收敛性，并创建了一个鲁棒的潜在空间。通过在在线持续学习基准上的广泛评估，CMP 超越了重放和其他方法。

    arXiv:2612.28898v1 Announce Type: new  Abstract: Online Continual Learning methods train a model on a non-stationary data stream in a single pass, with access to only a few examples at each step. To mitigate catastrophic forgetting in this setting, most approaches rely on replay strategies. However, in applications with strict privacy regulations the usage of replay is forbidden. To address this limitation, we propose Continual MultiPatches (CMP), an effective plug-in for existing Self-Supervised Learning (SSL) strategies that avoids the use of replay samples. CMP generates multiple patches from a single example and projects them into a shared feature space, where patches coming from the same example are pushed together without collapsing into a single point. Enforcing multi-patch relationships improves convergence and creates a robust latent space, compared to conventional SSL losses. Through extensive evaluation on Online Continual Learning benchmarks, CMP surpasses replay and other 
    
[^69]: 全局规划，局部行动：面向长时程人类移动性的自适应分段预测

    Plan Globally, Act Locally: Adaptive Segment Forecasting for Long-Horizon Human Mobility

    [https://arxiv.org/abs/2612.28895](https://arxiv.org/abs/2612.28895)

    提出PlanCAD框架，通过LLM骨干网络编码历史轨迹并生成每日计划令牌以捕捉长时程结构，结合评判器自适应选择执行时段并进行分段级生成，实现无需误差累积的多天长时程人类移动性预测。

    

    长时程人类移动性预测需要在多天的时间跨度上预测用户的未来移动，同时避免因反复进行短时程滚动预测而产生的误差累积。人类移动具有天然的层次结构：人们会跨天做出高层规划，而其移动则表现为随时间演变的细粒度位置选择。遵循“全局规划、局部行动”的原则，我们提出了面向长时程人类移动性预测的PlanCAD（Plan-Critic Adaptive Diffusion，计划-评判自适应扩散）。PlanCAD使用每日计划令牌来捕捉长时程结构，并通过分段级生成来产生时隙级的位置预测。具体而言，PlanCAD使用基于大语言模型（LLM）的移动性骨干网络将历史轨迹编码为天级表示，并由一个可学习的规划器从这些表示中生成未来的每日计划令牌。评判器利用计划级和轨迹级统计信息对候选执行时间范围进行评分，从而决定……

    arXiv:2612.28895v1 Announce Type: new  Abstract: Long-horizon human mobility forecasting must predict a user's future movements over multiple days without accumulating errors from repeated short-horizon rollouts. Human mobility has a natural hierarchy: people make high-level plans across days, while their movements appear as fine-grained location choices over time. Following the principle of planning globally and acting locally, we propose PlanCAD (Plan-Critic Adaptive Diffusion) for long-horizon human mobility forecasting. PlanCAD uses daily plan tokens to capture long-horizon structure and segment-level generation to produce slot-level location predictions. Specifically, PlanCAD uses a large language model (LLM)-based mobility backbone to encode historical trajectories into day-level representations, and a learnable planner generates future daily plan tokens from these representations. A critic scores candidate execution horizons using plan-level and trajectory-level statistics, deci
    
[^70]: SieveTok：面向批处理与在线工作负载的无状态、精确GPU分词器

    SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads

    [https://arxiv.org/abs/2612.28884](https://arxiv.org/abs/2612.28884)

    SieveTok提出一种无状态、逐位精确的GPU分词器，利用“超90%正则切分片段可单次查表直接命中词表”与“跳过合并操作”两项观察，在不改变token ID的前提下同时满足批量吞吐与在线低延迟需求。

    

    分词将UTF-8文本映射为LLM系统所消耗的token ID，覆盖从语料库流水线到前缀感知路由器、token索引的KV缓存以及长上下文预填充等环节。由于路由器和KV缓存会对这些ID进行哈希，分词器必须做到逐位精确，维持语料库规模的吞吐量，并快速编码兆字节级提示词。现有分词器无法同时满足这三项要求：快速的CPU引擎会占满主机内存通道、保留无上限的每工作线程缓存，且处理兆字节提示词时耗时数毫秒；而以往的GPU分词器要么改变正则切分方式（从而改变ID），要么因为命中与循环未命中共享同步步调的warp而比CPU更慢。我们提出SieveTok，一种无状态、逐位精确的GPU分词器，可同时服务批量任务与低延迟请求。SieveTok基于两个观察：超过90%的正则切分片段已是可通过单次查表命中的单个词表token，并且跳过合并操作可使GPU分词文本的速度提升三倍……

    arXiv:2612.28884v1 Announce Type: cross  Abstract: Tokenization maps UTF-8 text to the token IDs consumed by LLM systems, from corpus pipelines to prefix-aware routers, token-indexed KV caches, and long-context prefill. Because routers and KV caches hash these IDs, a tokenizer must be bit-for-bit exact, sustain corpus-scale throughput, and encode megabyte prompts quickly. Existing tokenizers miss this triad: fast CPU engines saturate host memory channels, keep unbounded per-worker caches, and take milliseconds on megabyte prompts, while prior GPU tokenizers either alter regex splitting (changing IDs) or run slower than CPUs because hits and looping misses share lockstep warps.   We present SieveTok, a stateless, bit-for-bit exact GPU tokenizer serving bulk batches and low-latency requests side by side. SieveTok builds on two observations: over 90% of regex-split pieces are already single vocabulary tokens found in one lookup, and skipping merges makes a GPU tokenize text three times fa
    
[^71]: 解码生命有机体：用于植物胁迫预测的深度学习数字孪生

    Decoding the Living Organism: A Deep Learning Digital Twin for Plant Stress Forecasting

    [https://arxiv.org/abs/2612.28875](https://arxiv.org/abs/2612.28875)

    本文构建了一个内嵌深度学习核心的数字孪生框架，通过自编码器、生理胁迫指数和Transformer三个模块，基于非侵入式多传感观测实现植物多种胁迫的检测与预测。

    

    本文提出了一个AI驱动的框架，用于植物多种胁迫的检测与预测。植物生理采用流体动力学区室方法建模，由12个植物与环境传感器（共49个数据通道）进行参数化。胁迫估计整合了43个体积、动态、植被及环境参数，所有原始和处理后的数据均汇集于可演化的数字孪生中。该数字孪生并非充当静态数据存储库，而是内嵌一个深度学习核心，通过非侵入式多感官观测对活的生物有机体进行建模、预测与自适应。该核心由三个相互连接的模块组成：自编码器提取低维潜在表示以构建表征植物健康的主成分；直接从该潜在空间计算生理胁迫指数（PSI）；以及捕捉复杂非线性动力学的集成Transformer。

    arXiv:2612.28875v1 Announce Type: cross  Abstract: This paper presents an AI-driven framework for multi-stress detection and forecasting in plants. Plant physiology is modeled using a hydrodynamic compartment approach parameterized by 12 phyto- and environmental sensors with 49 data channels. Stress estimation integrates 43 volumetric, dynamic, vegetation and environmental parameters, with all raw and processed data collected in the evolvable digital twin. Rather than serving as a static data repository, the digital twin embeds a deep learning core that models, predicts, and adapts to the living biological organism through non-invasive multi-sensory observation. This core comprises three interconnected modules: autoencoders that extract lower-dimensional latent representations to construct principal components characterizing plant health; physiological stress indexes (PSI) computed directly from this latent space; and an integrated Transformer that captures complex nonlinear dynamics t
    
[^72]: 通过组合几何学习自解释的边表示

    Learning Self-Explainable Edge Representations via Compositional Geometry

    [https://arxiv.org/abs/2612.28869](https://arxiv.org/abs/2612.28869)

    该论文提出了一种组合图模型，将节点表示为潜在原型上的单纯形值组合，通过边通道机制生成可解释的边表示，从而提升链接预测的可解释性与效果。

    

    表示学习是图机器学习的核心，链接预测则是其中的中心任务。然而，大多数图模型通过不透明的相似性函数来表示边，对于两个节点的潜在隶属关系如何组合以产生或抑制特定交互，只能提供有限的洞察。许多网络天然具有组合性结构，即节点在多个潜在原型（archetypes）上表达软隶属关系，而边可能通过这些隶属关系的不同组合而产生。受这种结构的启发，我们提出了一个组合图模型，用于学习自解释的边表示。节点被表示为在学习到的原型上的单纯形值组合（simplex-valued compositions），每个原型定义一个边通道，该通道将节点对在该原型中的共享隶属关系与其在其余原型上的 Aitchison 一致性相结合。由此得到的通道值共同决定边的概率，并……

    arXiv:2612.28869v1 Announce Type: new  Abstract: Representation learning is central to graph machine learning, with link prediction as a central task. However, most graph models represent edges through opaque similarity functions, offering limited insight into how the latent memberships of two nodes combine to produce, or inhibit, a particular interaction. Many networks naturally admit a compositional view, where nodes express soft membership over multiple latent archetypes and edges may arise through different combinations of these memberships. Motivated by this structure, we propose a compositional graph model that learns self-explainable edge representations. Nodes are represented as simplex-valued compositions over learned archetypes, with each archetype defining an edge channel that combines the shared membership of a node pair in that archetype with their Aitchison agreement over the remaining archetypes. The resulting channel values jointly determine the edge probability and, af
    
[^73]: 对齐与折叠：网络在学习之前做了什么

    Aligning and Folding: What Networks Do Before They Learn

    [https://arxiv.org/abs/2612.28867](https://arxiv.org/abs/2612.28867)

    该论文提出将所有神经网络架构统一为“对齐”与“折叠”两种基本过程的交替——卷积网络、Transformer 和 Mamba 等状态空间模型均是其子族——使研究者无需训练即可判断某架构能否在给定预算内实现任务，并指导架构家族中的选型。

    

    架构通常按名称来组织，这掩盖了一个基本问题：它们究竟是由哪些可复用的组件组装而成的？我们给出的回答是：一个网络是两个过程的交替。“对齐” 在可比较的坐标系中、于任意支撑之上暴露出模式；“折叠” 则组合这些响应，并可能合并某些区分。卷积网络、Transformer 和状态空间混合器都是这一统一类的子族：残差块、预归一化的 Transformer 块以及 Mamba-130M 的混合器，与其翻译得到的程序在前向输出值和逐参数梯度上均达到 $10^{-10}$ 量级的一致。这一类结构旨在在训练之前回答两个问题：某个架构能否在声明的预算内实现给定任务，以及在预先声明的架构家族中应当选择哪一个。两个经验原则使这一表述变得精确。其一，信息即模式：一个任务由标签的有限多个可容许模式所生成……

    arXiv:2612.28867v1 Announce Type: new  Abstract: Architectures are usually organized by name, which hides an elementary question: what are the reusable pieces from which they are assembled? We answer that a network is an alternation of two processes. An align exposes patterns on arbitrary supports in comparable coordinates; a fold combines responses and may identify distinctions. Convolutional networks, transformers, and state-space mixers are sub-families of this single class: residual blocks, a pre-norm transformer block, and the mixer of Mamba-130M agree with their translated programs to the order of $10^{-10}$ in forward values and per-parameter gradients. The class is built to answer two questions before training: whether an architecture can realize a task within a declared budget, and which architecture in a predeclared family should be chosen. Two empirical principles make this precise. Information is pattern: a task is generated by finitely many admissible patterns of a label-i
    
[^74]: 变换器的逼近理论

    Approximation Theory for Transformers

    [https://arxiv.org/abs/2612.28866](https://arxiv.org/abs/2612.28866)

    该论文建立了首个与经典神经网络逼近理论相媲美的位置变换器全面逼近理论，通过精确实现定理和迁移原理证明了变换器的万能逼近性及最优逼近速率。

    

    我们为位置变换器建立了首个全面的逼近理论，其可与经典的神经网络（NN）逼近理论相媲美。(i) 我们证明了在紧集上的一致万能逼近性；在 $L_\mu^p$ 空间中的逼近性；在紧集上连同直至 $k$ 阶导数的一致万能逼近性；以及在加权 Sobolev 范数下的逼近性。(ii) 我们建立了 $L^p$、Sobolev、$C^k$ 和 Barron 逼近速率。(iii) 在连续参数选择条件下，$L^p$ 速率是最优的。这些依赖维度的速率还考虑了局部和稀疏的 token 依赖关系。所有这些结果都源于一个精确实现定理，该定理表明，作用于 $n$ 个 token 的带掩码注意力的位置变换器可以实现具有共享权重和仿射位置偏置的神经网络族。由此得出一个迁移原理，通过该原理，变换器可以继承神经网络的万能性结果和逼近速率。

    arXiv:2612.28866v1 Announce Type: cross  Abstract: We establish the first comprehensive approximation theory for positional transformers that parallels classical approximation theory for neural networks (NNs). (i) We prove universal approximation uniformly on compact sets; in $L_\mu^p$; uniformly on compact sets together with derivatives up to order $k$; in weighted Sobolev norms. (ii) We establish $L^p$, Sobolev, $C^k$, and Barron approximation rates. (iii) The $L^p$ rate is optimal under continuous parameter selection. The dimension-dependent rates also account for local and sparse token dependence. All these results follow from an exact realization theorem, showing that a positional transformer with masked attention, acting on $n$ tokens, realizes families of NNs with shared weights and affine positional biases. This yields a transfer principle by which transformers inherit NN universality results and approximation rates.
    
[^75]: APEX：基于验证器标注经验的离线RLVR准确率投影

    APEX: Accuracy Projection from Verifier-Labeled Experience for Offline RLVR

    [https://arxiv.org/abs/2612.28864](https://arxiv.org/abs/2612.28864)

    论文提出APEX方法，将离线RLVR的策略目标识别为准确率最优的参考投影，并将其表述为伯努利密度比问题，利用正确响应支持投影策略、错误响应剔除参考分布中的低质量部分。

    

    具有可验证奖励的强化学习（RLVR）通常被表述为在线的KL正则化策略改进，而实际的离线流程则会缓存响应并复用验证器标签。在数据记录之后，学习器无法探索参考分布支撑之外的区域，因此这些标签只能支持一个受参考分布约束的策略。奖励加权SFT和拒绝采样SFT将验证器标签转化为模仿权重或过滤器，但它们并未分离出二值验证器RLVR所诱导的策略目标。我们将该目标识别为准确率最优的参考投影，它是KL正则化RLVR的零温度极限，等价地，也是具有单位验证器准确率的最小KL参考支撑策略。这一投影将离线RLVR表述为一个伯努利密度比问题，其中正确的响应支持投影后的策略，而错误的响应则识别出需要从参考分布中移除的概率质量。APEX（基于验证器标注经验的准确率投影……）（原文摘要在此处截断）

    arXiv:2612.28864v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards (RLVR) is often presented as online KL-regularized policy improvement, while practical offline pipelines cache responses and reuse verifier labels. After logging, the learner cannot explore beyond reference support, so those labels can only justify a reference-supported policy. Reward-weighted and rejection-sampling SFT convert verifier labels into imitation weights or filters, but they do not isolate the policy target induced by binary-verifier RLVR. We identify that target as the accuracy-optimal reference projection, which is the zero-temperature limit of KL-regularized RLVR and, equivalently, the minimum-KL reference-supported policy with unit verifier accuracy. This projection formulates offline RLVR as a Bernoulli density-ratio problem in which correct responses support the projected policy and incorrect responses identify reference mass to remove. APEX (Accuracy Projection from Verifi
    
[^76]: 时间解耦，空间对齐：面向时间异构联邦持续学习的几何对齐方法

    Decoupled in Time, Aligned in Space: Geometric Alignment for Temporally Heterogeneous Federated Continual Learning

    [https://arxiv.org/abs/2612.28849](https://arxiv.org/abs/2612.28849)

    该论文针对联邦持续学习中因客户端任务进展速率不同而产生的时间异构性问题，提出TARDIS方法，通过随知识扩展逐步构建全局等角紧框架（ETF）作为共享几何锚点，在异构客户端状态间保持表示一致性并抑制知识漂移。

    

    联邦持续学习将联邦学习扩展到不断演化的本地数据流，但现有方法大多假设各客户端的任务进展程度相当。在现实的边缘环境中，异构的任务负载导致客户端以不同的速率推进持续学习，从而在各学习状态之间产生持续的时间错位。这种错位会使全局聚合产生偏差，并逐渐扭曲先前积累的知识。我们将这一问题形式化为时间异构性，并提出了TARDIS（用于抑制漂移稳定化的时间锚定表示对齐）。TARDIS随着持续知识的扩展逐步构建一个全局等角紧框架，提供共享的几何锚点，以在异构的客户端状态之间保持表示一致性。在四个持续学习基准上的大量实验表明，TARDIS始终优于（现有方法）。

    arXiv:2612.28849v1 Announce Type: cross  Abstract: Federated Continual Learning (FCL) extends federated learning to evolving local data streams, but existing methods largely assume comparable task progression across clients. In realistic edge environments, heterogeneous task workloads cause clients to advance through continual learning at different rates, producing persistent temporal misalignment across learning states. This misalignment biases global aggregation and progressively distorts previously accumulated knowledge. We formalize this problem as temporal heterogeneity and propose TARDIS (Temporal-Anchored Representation Alignment for Drift-Inhibiting Stabilization). TARDIS progressively constructs a global Equiangular Tight Frame (ETF) as continual knowledge expands, providing shared geometric anchors that maintain representational consistency across heterogeneous client states. Extensive experiments on four continual-learning benchmarks show that TARDIS consistently outperforms
    
[^77]: Kwen：从后训练的Qwen到固定状态循环模型

    Kwen: From Post-Trained Qwen to Fixed-State Recurrence

    [https://arxiv.org/abs/2612.28848](https://arxiv.org/abs/2612.28848)

    该论文提出Kwen，通过将后训练的Qwen3.5教师模型转换为完全循环架构（用普通KDA替换GDN层、用循环状态容量翻倍的ES-KDA替换全注意力层），并借助教师参数迁移与监督微调，在保持固定大小循环状态的同时实现全注意力能力的恢复。

    

    全注意力机制使语言模型能够访问任意历史token，但其键值缓存会随上下文长度增长。Kimi Delta Attention（KDA）通过将键值对压缩到固定大小的循环状态中来避免这种增长，但在相关查询到来之前，后续更新可能会覆盖先前的关联，从而损害长程检索能力。我们提出Kwen（意为“在Qwen中重生的KDA”），一个通过转换后训练的Qwen3.5教师模型而得到的完全循环模型。Kwen将教师模型中的门控增量网络（GDN）层替换为普通KDA，并将教师模型中的全注意力层替换为扩展状态KDA（ES-KDA），使这些原注意力层的循环状态容量翻倍。我们迁移兼容的教师投影和GDN衰减参数，然后在教师监督下适配替换的混合器，最后对整个模型进行微调。状态扩展与参数迁移共同支持全注意力能力的恢复……（原文摘要在此处截断）

    arXiv:2612.28848v1 Announce Type: cross  Abstract: Full attention lets language models access any past token, but its key-value (KV) cache grows with context length. Kimi Delta Attention (KDA) avoids this growth by compressing key-value pairs into a fixed-size recurrent state, but later updates can overwrite earlier associations before a relevant query arrives, impairing long-range retrieval. We propose Kwen (KDA reborn in Qwen), a fully recurrent model obtained by converting post-trained Qwen3.5 teachers. Kwen replaces the teacher's Gated Delta Network (GDN) layers with ordinary KDA and the teacher's full-attention layers with expanded-state KDA (ES-KDA), doubling the recurrent state capacity at those former attention layers. We transfer compatible teacher projections and GDN decay parameters, then adapt the replacement mixers under teacher supervision before fine-tuning the full model. Together, state expansion and parameter transfer support capability recovery after full attention i
    
[^78]: 面向电力系统的基础模型演进：从跨领域基础模型到电网原生智能

    The Evolution of Foundation Models for Power Systems: From Cross-Domain Foundation Models to Grid-Native Intelligence

    [https://arxiv.org/abs/2612.28845](https://arxiv.org/abs/2612.28845)

    本综述系统梳理了基础模型在电力系统领域从跨领域学习到电网原生智能的发展脉络，建立了技术基础框架，并将电力与能源领域相关研究归纳为五大类别。

    

    基础模型（FMs）带来了从特定任务学习向可复用表征的范式转变，这些表征能够跨任务、跨领域和跨运行条件进行适配。本综述全面回顾了基础模型从跨领域学习到电网原生智能的演进历程。第一部分奠定了现代基础模型的技术基础，涵盖输入表示、嵌入、骨干架构、预训练、微调以及推理时适配等内容。第二部分考察了基础模型在电力系统中的应用与专业化，将电力与能源领域的研究归纳为五大类别：通用语言与多模态基础模型、通用时间序列基础模型、能源领域基础模型、电网基础模型以及基础模型赋能的系统。综述对所涉及的模型从架构、数据表示、训练策略、能力与局限性等角度进行了分析。基于183篇参考文献，包括（原文在此处截断）

    arXiv:2612.28845v1 Announce Type: cross  Abstract: Foundation models (FMs) introduce a paradigm shift from task-specific learning toward reusable representations that can be adapted across tasks, domains, and operating conditions. This survey provides a comprehensive review of the evolution of FMs from cross-domain learning to grid-native intelligence. The first part establishes the technical foundations of modern FMs, covering input representations, embeddings, backbone architectures, pretraining, fine-tuning, and inference-time adaptation. The second part examines their application and specialization in power systems, organizing power- and energy-domain studies into five categories: general language and multimodal FMs, general time-series FMs, energy-domain FMs, grid foundation models, and FM-enabled systems. The reviewed models are analyzed in terms of their architectures, data representations, training strategies, capabilities, and limitations. Drawing on 183 references, including 
    
[^79]: 检查点精度不足以支撑可部署的AI虚拟传感

    Checkpoint accuracy is insufficient for deployable AI virtual sensing

    [https://arxiv.org/abs/2612.28839](https://arxiv.org/abs/2612.28839)

    该论文的核心贡献是通过在边缘设备上的系统性实验证明仅凭检查点精度无法保证AI虚拟传感器的可部署性——精度、后端与运行时配置会导致能耗和延迟产生数倍差异，并提出一种精确的实值傅里叶重构方法，在保留学习映射的同时将执行速度提升1.23倍。

    

    神经算子虚拟传感器能够在仪器稀疏或难以触及的场景中重构物理场，但预测精度通常是在检查点级别报告的，而实际部署却是通过某条执行路径实现的。在保持学习到的权重固定不变的情况下，我们在 NVIDIA Jetson Orin Nano 上针对四个算子家族以及一个换热器虚拟传感器，改变精度、后端和运行时配置进行了测试。在 Darcy 工作负载下，功耗最低的路径每个场的能耗是更快路径的四倍。半精度会降低某些路径的成本、阻碍另一些路径，并可能在不抛出异常的情况下返回部分非有限值的场。只有一个算子家族能够走通未经修改的 ONNX 到 TensorRT 路线。仅仅一个内存分配器设置就使换热器虚拟传感器的耗时从 61 毫秒变为 286-408 毫秒。一种精确的实值傅里叶重构方法保留了学习到的映射，打开了此前无法使用的编译路径，并且比 TorchScript 快 1.23 倍。因此，可部署性必须（原文在此处截断）

    arXiv:2612.28839v1 Announce Type: new  Abstract: Neural-operator virtual sensors reconstruct fields where instrumentation is sparse or inaccessible, but predictive accuracy is reported at checkpoint level whereas deployment is realized through an execution path. Holding learned weights fixed, we vary precision, backend and runtime configuration across four operator families on an NVIDIA Jetson Orin Nano and a heat-exchanger virtual sensor. At a Darcy workload, the lowest-power path consumes four times the energy per field of a faster path. Half precision reduces cost for some paths, blocks others, and can return partly non-finite fields without an exception. Only one family completes the unmodified ONNX-to-TensorRT route. One allocator setting moves the heat-exchanger sensor from 61 to 286-408 ms. An exact real-valued Fourier reformulation preserves the learned mapping, opens a previously inaccessible compiled path and runs 1.23x faster than TorchScript. Deployability must therefore be
    
[^80]: 最优持续学习再审视：对“最优持续学习具有完美记忆且是NP难”的机器校验式审计及其在实践中的意义

    Optimal continual learning, revisited: a machine-checked audit of Optimal Continual Learning has Perfect Memory and is NP-hard, and what it means in practice

    [https://arxiv.org/abs/2612.28835](https://arxiv.org/abs/2612.28835)

    该研究用Lean 4机器校验了ICML 2020论文“最优持续学习具有完美记忆且为NP难”的全部证明，发现其困难性结果在原定义下空洞平凡、记忆结果可被反例推翻，并在弱最优性修正下证明这两个结论仅对布尔子句类等高表达力任务成立、对区间等结构化任务类不成立。

    

    我们使用Lean 4配合Mathlib将ICML 2020论文中的定义与结果形式化，并对每一个证明进行了机器校验。在该论文的定义5下，最优持续学习（CL）算法存在当且仅当各任务的解集具有有限交性质。因此，该文的困难性结果（引理2、定理1、推论1、示例1）是空洞或平凡的。此外，该文的记忆结果（定理2、推论2）是错误的：我们给出了一个最优算法确实存在的反例。在一种自然的修正——弱最优性下，我们证明了标题中的两个论断对于一个表达能力很强的任务类（布尔子句）成立：每个弱最优算法都能判定SAT，且每个弱最优算法都需要2^n − O(n)比特的状态。而对于区间等结构化任务类，这两个论断均不成立。其实践启示是：最优持续学习的计算困难性继承自离线多任务问题，而序列学习的真正代价在于……（原文摘要在此处截断）

    arXiv:2612.28835v1 Announce Type: new  Abstract: We formalised the definitions and results of our ICML 2020 paper in Lean 4 with Mathlib and checked every proof. Under the paper's Definition 5, an optimal continual learning (CL) algorithm exists if and only if the tasks' solution sets have the finite intersection property. As a result, the hardness results (Lemma 2, Theorem 1, Corollary 1, Example 1) are vacuous or trivial. Independently, the memory results (Theorem 2, Corollary 2) are false: we give a counterexample in which an optimal algorithm exists. Under a natural repair, weak optimality, we prove that both claims of the title hold for an expressive task class (Boolean clauses): every weakly optimal algorithm decides SAT, and every one needs 2n-O(n) bits of state. Both claims fail for structured classes such as intervals. The practical message is that the computational hardness of optimal CL is inherited from the offline multi-task problem, while the real price of learning sequen
    
[^81]: 潜在空间中推理逻辑的几何分解

    Geometric Decomposition of Reasoning Logic in Latent Spaces

    [https://arxiv.org/abs/2612.28819](https://arxiv.org/abs/2612.28819)

    该论文基于紧凑奇异值分解，将潜在思维链的推理空间几何分解为主方向（对应核心逻辑形式）与正交子空间（对应语义过渡逻辑），从全局几何视角揭示了潜在推理逻辑的结构。

    

    潜在思维链推理方法训练大语言模型使用连续的潜在状态进行推理，从而将语言思维链token缩减为一个较小的固定预算。然而，许多潜在推理方法仅依赖于基于结果的奖励目标，这类目标主要监督潜在链是否到达答案状态，而对推理空间本身几乎没有提供指导。在本文中，我们从全局推理几何的视角研究潜在推理。基于紧凑奇异值分解，我们引入了潜在推理链的几何分解方法，将推理空间分为主方向和正交子空间两个部分。我们在经验上将这两个几何对象与推理逻辑的不同方面联系起来：主方向与核心逻辑形式相关，而正交子空间与推理中的语义过渡逻辑相关。此外，我们提出了一种几何（注：原始摘要在此处截断）

    arXiv:2612.28819v1 Announce Type: new  Abstract: Latent chain-of-thought (CoT) reasoning methods train LLMs to reason with continuous latent states, reducing language CoT tokens to a small fixed budget. However, many latent reasoning methods rely solely on outcome-rewarding objectives which mainly supervise whether the latent chain reaches an answer state while giving little guidance to the reasoning space itself. In this paper, we study latent reasoning from the perspective of global reasoning geometry. Based on compact singular value decomposition, we introduce a geometric decomposition of the latent reasoning chain, separating the reasoning space into the principal direction and the orthogonal subspace. We empirically connect the two geometric objects with different aspects of reasoning logic: the principal direction is associated with the core logical form, while the orthogonal subspace is associated with semantic transitional logic in reasoning. Furthermore, we propose a geometric
    
[^82]: 面向生成建模的去噪莱维分数

    Denoising L\'evy Scores for Generative Modeling

    [https://arxiv.org/abs/2612.28815](https://arxiv.org/abs/2612.28815)

    该论文提出高斯–莱维分数模型与去噪莱维分数匹配方法，仅在采样阶段引入依赖莱维分数的朗之万校正器来实现长程跳跃，在固定函数评估预算下将多峰和重尾分布上的W₁误差最高降低9.4倍。

    

    我们提出了高斯–莱维分数模型，这是一个在固定函数评估预算下、面向基于分数的生成建模中莱维驱动采样的框架。莱维跳跃能够实现相隔较远区域之间的长程转移，为每个噪声水平下的布朗朗之万弛豫提供了一种替代方案。与现有通过非高斯前向加噪引入跳跃的莱维生成模型不同，我们保留了高斯扰动，并仅在采样阶段引入莱维朗之万校正器。这些校正器仅依赖于莱维分数，即Stein分数的一种非局部类比。我们通过用不同级别的高斯噪声扰动数据并联合估计相应的莱维分数，发展了去噪莱维分数匹配方法。在合成的多峰分布和重尾目标分布上，我们的方法在相同的函数评估预算下，相对于布朗采样器实现了高达9.4倍的W₁误差降低。

    arXiv:2612.28815v1 Announce Type: new  Abstract: We introduce the Gaussian--L\'evy Score Model (GLSM), a framework for L\'evy-driven sampling in score-based generative modeling under a fixed function-evaluation budget. L\'evy jumps enable long-range transitions between separated regions, offering an alternative to Brownian Langevin relaxation at each noise level. Unlike existing L\'evy-based generative models, which introduce jumps through non-Gaussian forward noising, we retain Gaussian perturbations and introduce L\'evy Langevin correctors (LLCs) only at sampling step. These correctors depend only on the L\'evy score, a nonlocal analogue of the Stein score. We develop denoising L\'evy score matching (DLSM) by perturbing the data with different levels of Gaussian noise and jointly estimating the corresponding L\'evy scores. On synthetic multimodal and heavy-tailed target distributions, our method achieves up to a $9.4\times$ reduction in $W_1$ error relative to Brownian samplers at ma
    
[^83]: 发现颗粒材料多尺度本构建模的内部状态

    Discovering internal states for multi-scale constitutive modelling of granular materials

    [https://arxiv.org/abs/2612.28812](https://arxiv.org/abs/2612.28812)

    提出GraCoLE框架，融合图神经网络、符号回归与连续介质热力学，从颗粒接触图中自动发现低维内部状态变量、其演化规律及显式自由能函数，实现颗粒材料的跨尺度本构建模，且仅需宏观测量即可完成标定。

    

    土的本构建模一直是岩土力学中的根本性挑战，主要困难在于难以将不断演化的微观结构与宏观观测联系起来，也难以识别潜在的内部状态及其演化规律。为弥合这一鸿沟，我们提出了一种新的数据与物理双驱动的跨尺度本构建模范式，称为颗粒接触图潜变量演化，该方法集成了图神经网络、符号回归和连续介质热力学。GraCoLE 从离散元模拟生成的颗粒接触图中学习低维内部变量，并同时发现其演化规律和显式自由能函数。通过将本构发现与材料标定相分离，颗粒尺度的结构信息被嵌入到本构方程中，之后仅凭宏观测量数据即可完成材料标定。该方法在卡尔斯鲁厄细砂上的应用……

    arXiv:2612.28812v1 Announce Type: new  Abstract: Constitutive modelling of soils remains a fundamental challenge in geomechanics, largely owing to the difficulty of linking evolving microstructures to macroscopic observations and identifying the underlying internal state and its evolution laws. To bridge this gap, we propose a new paradigm for data- and physics-driven cross-scale constitutive modelling, termed Granular Contact-Graph Latent Evolution (GraCoLE), integrating graph neural networks, symbolic regression and continuum thermodynamics. GraCoLE learns low-dimensional internal variables from particle contact graphs generated by discrete element simulations and jointly discovers their evolution laws and explicit free-energy functions. By separating constitutive discovery from material calibration, particle-scale structural information is embedded in constitutive equations that can subsequently be calibrated using macroscopic measurements alone. Application to Karlsruhe fine sand r
    
[^84]: Flow-Lag：面向安全流策略的敏感性感知原始-对偶优化

    Flow-Lag: Sensitivity-Aware Primal-Dual Optimization for Safe Flow Policies

    [https://arxiv.org/abs/2612.28806](https://arxiv.org/abs/2612.28806)

    该论文提出Flow-Lag方法，通过敏感性感知的原始-对偶优化，解决流策略优化中代理目标与端点策略不匹配所导致的安全约束校正失效问题。

    

    基于流的策略能够表示富有表现力的动作分布，近年来在强化学习中展现出了强大的性能。然而，如何对基于流的策略实施安全约束仍然是一个具有挑战性的问题。大多数流策略优化方法优化的是定义在内部流过程上的代理目标，例如流匹配或路径空间目标，而不是直接优化实际部署的端点策略。这造成了代理-端点不匹配问题：策略是通过代理目标进行优化的，而安全性最终却由在环境中执行的端点动作所决定。我们证明了这种不匹配会显著削弱原始-对偶强化学习中的安全校正能力。具体而言，增大拉格朗日乘子可能导致流策略发生大幅变化，却只能带来有限的成本降低。为解决这一问题，我们提出了Flow-Lag，一种敏感性感知的原始-对偶（摘要在此处截断）

    arXiv:2612.28806v1 Announce Type: new  Abstract: Flow-based policies can represent expressive action distributions and have recently shown strong performance in reinforcement learning. However, enforcing safety constraints for flow-based policies remains challenging. Most flow-policy optimization methods optimize surrogate objectives defined over the internal flow process, such as flow-matching or path-space objectives, rather than the deployed endpoint policy directly. This creates a surrogate-endpoint mismatch in which the policy is optimized using surrogate objectives, while safety is ultimately determined by the endpoint actions executed in the environment. We show that this mismatch can substantially weaken safety correction in primal-dual reinforcement learning. Specifically, increasing the Lagrange multiplier can induce substantial changes in the flow policy while yielding only limited reductions in cost. To address this issue, we propose Flow-Lag, a sensitivity-aware primal-dua
    
[^85]: SpikeWAM：面向高效闭环规划的脉冲世界-动作模型

    SpikeWAM: Spiking World-Action Model for Efficient Closed-Loop Planning

    [https://arxiv.org/abs/2612.28804](https://arxiv.org/abs/2612.28804)

    提出了脉冲世界-动作模型SpikeWAM，通过耦合的脉冲前向-逆向架构与脉冲群体搜索机制，在严格计算预算下实现高效的闭环目标到达规划。

    

    世界-动作模型（WAM）使机器人能够预判动作的结果，但通常以相互独立的步骤处理闭环反馈。这需要反复进行图像编码和轨迹优化，使得频繁的修正计算代价高昂。相比之下，生物的感觉运动控制将感觉编码与内部预测高效结合，从而实现适应性行为。受此启发，我们提出了SpikeWAM，一种新型的脉冲世界-动作模型，可在严格的计算预算下实现高效的目标到达。我们的核心思想是一种耦合的脉冲前向-逆向架构：由目标条件化的逆向模块提出初始动作序列，循环前向预测器则通过独立的潜空间推演来评估候选方案。为进一步优化这些方案，我们引入了脉冲群体搜索（SPS），利用首脉冲采样和比较驱动的膜电位更新，在一个收缩的……（摘要原文在此处被截断）

    arXiv:2612.28804v1 Announce Type: cross  Abstract: World-action models (WAMs) enable robots to anticipate action outcomes but typically process closed-loop feedback in independent steps. This necessitates repeated image encoding and trajectory optimization, making frequent correction computationally expensive. By contrast, biological sensorimotor control efficiently combines sensory coding with internal prediction for adaptive behavior. Inspired by this, we propose SpikeWAM, a novel spiking world-action model for efficient goal-reaching under tight computational budgets. Our key idea is a coupled spiking forward-inverse architecture, where a goal-conditioned inverse module proposes an initial action sequence and a recurrent forward predictor evaluates candidates via independent latent rollouts. To refine these proposals, we introduce Spike Population Search (SPS), which leverages first-spike sampling and comparison-driven membrane updates to reoptimize the unexecuted plan over a shrink
    
[^86]: 超越固定评分标准：一种由LLM逐题编写的数学图形验证器

    Beyond Fixed Rubrics: An LLM-Written Per-Problem Verifier for Math Diagrams

    [https://arxiv.org/abs/2612.28801](https://arxiv.org/abs/2612.28801)

    该论文提出让LLM逐题编写数学图形的验证属性与检查代码，并只在代码与LLM双重确认违规时才拒绝图形，从而突破以往固定评分标准在大规模验证数学图形正确性上的局限。

    

    大语言模型（LLM）在教育领域被广泛应用，如今它们已经能够为数学题目绘制图形。然而，瓶颈在于如何大规模地验证每张图形是否正确。先前的工作（如 DiagramIR）使用固定的评分标准：无论图形展示的是什么内容、题目要求的是什么，它都检查相同的属性。我们则让 LLM 为每道题编写检查规则，分为三步：首先列出正确图形必须满足的属性，然后为检查每个属性编写代码，最后对代码报告为违反的每个属性进行复核。只有当代码和 LLM 都判定某属性被违反时，该图形才会被拒绝。但这些属性和代码本身也是由 LLM 编写的，它们可能出错。我们测试了 Claude Opus 5 为 225 道学校几何题所编写的检查规则。我们借鉴了软件验证领域的两个工具：空洞性检测（vacuity detection），用于找出在任何情况下都能通过……（原文摘要至此截断）

    arXiv:2612.28801v1 Announce Type: cross  Abstract: Large language models (LLMs) are widely used in education, and they can now draw the diagrams for mathematics problems. However, the bottleneck is verifying, at scale, that each diagram is correct. Prior work such as DiagramIR uses a fixed rubric: it looks for the same properties, regardless of what the diagram shows or what the problem asks for. We instead let an LLM write the checks for each problem, in three steps: it first lists the properties a correct diagram must have, then writes code for checking each property, and finally re-checks every property that the code reports as violated. A diagram is rejected only when the code and the LLM both find a property violated. But the properties and the code are themselves written by an LLM, and they can be wrong. We test the checks that Claude Opus 5 writes for 225 school-geometry problems. We borrow two tools from software verification: vacuity detection, which finds checks that pass on 
    
[^87]: FP16下多层Transformer的黑盒参数恢复：针对Pythia-14M的攻击

    Black-Box Parameter Recovery of Multilayer Transformers in FP16: Attack on Pythia-14M

    [https://arxiv.org/abs/2612.28787](https://arxiv.org/abs/2612.28787)

    该论文首次实现了在原生FP16推理条件下对多层Transformer的端到端黑盒参数提取，通过零载波探测、不对称尺度探测和GELU奇偶分解等创新技术，成功恢复了Pythia-14M模型的层级结构、全部注意力头分配以及94.89%的前馈神经元参数。

    

    我们展示了在原生FP16推理条件下，对预训练多层Transformer进行端到端黑盒参数提取的攻击方法。我们的攻击仅需要连续的输入嵌入以及最终LayerNorm之前的相应残差输出。为了克服FP16舍入误差，我们引入了零载波和不对称尺度探测方法来隔离注意力信号并重建中间隐藏状态。我们进一步利用GELU激活函数的奇偶分解特性来恢复前馈网络参数。在Pythia-14M模型上使用408,640条查询序列，我们成功恢复了精确的六层排序，正确分配了全部24个注意力头，并以输入和输出余弦相似度均高于0.95的标准匹配了94.89%的前馈神经元。恢复出的模型在留出的随机嵌入测试集上仅产生0.866%的相对残差误差。

    arXiv:2612.28787v1 Announce Type: cross  Abstract: We demonstrate end-to-end black-box parameter extraction of a pretrained multilayer Transformer under native FP16 inference. Our attack requires only continuous input embeddings and the corresponding residual outputs before the final LayerNorm. To overcome FP16 rounding errors, we introduce zero-carrier and asymmetric-scale probing to isolate attention signals and reconstruct intermediate hidden states. We further exploit the even--odd decomposition of GELU to recover feed-forward parameters. Using $408,640$ query sequences on Pythia-14M, we recover the exact six-layer ordering, correctly assign all $24$ attention heads, and match $94.89%$ of feed-forward neurons with both input and output cosine similarities above $0.95$. The recovered model achieves a relative residual error of only $0.866%$ on held-out random embeddings.
    
[^88]: 受可达性约束的优化

    Optimization subject to Approachability

    [https://arxiv.org/abs/2612.28776](https://arxiv.org/abs/2612.28776)

    该论文提出了“受可达性约束的优化”这一新问题，通过将在线学习与标量零和博弈相结合，在无需预知最优可达水平的情况下实现渐近最优性，并针对无约束和带约束的光滑目标分别给出了 $O((\log T)/T)$ 与 $O(\sqrt{\log(T)/T})$ 的近乎最优的界，从而将Blackwell的经典集合可达性理论重构为优化框架。

    

    我们考虑一个具有向量收益的重复博弈，其中一个参与者旨在最小化长期平均收益的凸函数，同时接近一个可行的目标集。鉴于这种优化的对抗性质，参与者所能达到的最佳结果就是目标函数的最优可达水平。我们将这一问题称为受可达性约束的优化。我们将在线学习与标量零和博弈相结合，在事先不知道该水平的情况下保证渐近最优性。对于无约束的光滑目标函数，一种梯度方法在精确标量响应下将目标超出量上界控制为 $O((\log T)/T)$。对于带有约束的光滑目标函数，通过在不同惩罚水平下结合两种梯度规则，将目标超出量和约束违反量上界控制为 $O(\sqrt{\log(T)/T})$，这在 $\sqrt{\log(T)}$ 因子范围内是最优的。这些结果将Blackwell经典的集合可达性理论重新表述为一个优化问题。

    arXiv:2612.28776v1 Announce Type: new  Abstract: We consider a repeated game with vector payoffs where one player aims to minimize a convex function of the long-run average payoff while approaching a feasible target set. Given the adversarial nature of the optimization, the best the player can achieve is the optimal approachable level of the objective. We call this problem optimization subject to approachability.   We combine online learning with scalar zero-sum games to guarantee asymptotic optimality without knowing this level in advance. For a smooth objective without constraints, a gradient method bounds objective excess by $O((\log T)/T)$ with exact scalar responses. With smooth objectives and constraints, combining two gradient rules at different penalty levels bounds objective excess and constraint violation by $O(\sqrt{\log(T)/T})$, which is optimal up to a $\sqrt{\log (T)}$ factor These results reformulate Blackwell's classical theory of set approachability as an optimization 
    
[^89]: MosaicPFN：面向智能体世界建模的行为算子表

    MosaicPFN: Behavioral Operator Tables for Agent World Modeling

    [https://arxiv.org/abs/2612.28765](https://arxiv.org/abs/2612.28765)

    提出MosaicPFN——一个在合成交互对象系统上预训练的先验数据拟合网络，可在单次前向传播中将局部规则表示为行为算子表并预测其缺失行，同时推断对象间的影响关系及各自遵循的规则，从而实现智能体世界建模。

    

    交互式智能体需要这样的环境模型：能够预测动作如何改变部分可观测的世界、推断支配每个对象的规则，并在新布局中复用这些规则。一个程序可以解释单一布局中的交互，却无法将每个对象的规则与其同其他对象的连接区分开来。当状态、输入和输出均为有限时，我们可以将局部规则表示为一个等价的查找表，该表以对象的当前状态和输入为索引。于是，推断规则就等价于从部分轨迹中预测该行为算子表的缺失行。我们提出 MosaicPFN（面向机制的系统分析与上下文内组合），这是一个在合成的交互对象系统上预训练的先验数据拟合网络。在单次前向传播中，这个冻结的网络在预测缺失观测值和表行的同时，还推断出哪些对象相互影响以及每个对象遵循哪张表。在16个前向基准测试中……（原文摘要在此处截断）

    arXiv:2612.28765v1 Announce Type: new  Abstract: Interactive agents need environment models that predict how actions change a partially observed world, infer the rule governing each object, and reuse those rules in new layouts. A program can explain interactions in one layout without separating each object's rule from its connections to other objects. When states, inputs, and outputs are finite, we can express the local rule as an equivalent lookup table indexed by the object's current state and input. Inferring the rule then amounts to predicting the missing rows of this behavioral operator table from a partial trace. We introduce MosaicPFN (Mechanism-Oriented System Analysis and In-Context Composition), a prior-data fitted network pretrained on synthetic systems of interacting objects. In one forward pass, the frozen network predicts missing observations and table rows while inferring which objects influence one another and which table each object follows. Across 16 forward benchmark
    
[^90]: 顺序不变的在线学习必然导出指数族

    Order-Invariant Online Learning Forces an Exponential Family

    [https://arxiv.org/abs/2612.28764](https://arxiv.org/abs/2612.28764)

    该论文证明，在线自然梯度下降具有顺序不变性（学习结果与数据到达顺序无关）当且仅当模型为指数族且学习率按 1/(ν+d) 递减，此时更新等价于共轭贝叶斯更新。

    

    在机器学习中，尚未解决的主要挑战之一是如何进行顺序学习。当数据是可交换时，数据到达的顺序不携带任何信息，因此理想的在线学习器无论数据以何种顺序到达都应达到相同的状态。我们研究常用的在线学习方法——在线自然梯度下降——在什么条件下具备这种性质。将每次更新视为一个流，交换两个观测值所产生的影响由李括号来衡量，顺序不变性意味着这些李括号为零。我们证明，当且仅当模型是指数族，且在观测 ν 次之后学习率为 1/(ν+d) 时，这一条件才会成立。此时，更新正是共轭贝叶斯更新：即充分统计量的滑动平均。若使用恒定学习率，则自然梯度下降对任何模型都是顺序依赖的。我们还证明了一个更一般的结果：对于任意预条件子，如果梯度学习器是顺序不变的，那么其……（原文摘要在此处截断）

    arXiv:2612.28764v1 Announce Type: new  Abstract: In machine learning, one of the main remaining challenges is how to learn sequentially. When data is exchangeable, the order in which it arrives carries no information, so an ideal online learner should reach the same state whatever the data ordering. We ask when online natural-gradient descent, a common method for online learning, has this property. Treating each update as a flow, the effect of swapping two observations is measured by a Lie bracket, and order invariance means that these brackets vanish. We show that this happens if and only if the model is an exponential family and the learning rate after $\nu$ observations is $1/(\nu+d)$. The update is then the conjugate Bayesian update: a running average of the sufficient statistic. With a constant learning rate, natural-gradient descent is order dependent for every model. We also prove a more general result: for any preconditioner, if a gradient learner is order-invariant then its lo
    
[^91]: 路径型策略梯度何时胜过REINFORCE？世界模型与模拟器中的平滑性与支撑集

    When Do Pathwise Policy Gradients Beat REINFORCE? Smoothing and Support in World Models and Simulators

    [https://arxiv.org/abs/2612.28750](https://arxiv.org/abs/2612.28750)

    该论文提出，在模型内计算策略梯度时，估计器的选择（一阶路径梯度 vs 零阶REINFORCE）并非关键，真正决定两者优劣的是目标函数的平滑方式与优化器的支撑位置这两个问题属性。

    

    模型内部的策略梯度——无论是在精确模拟器还是学习到的世界模型中——可以通过对回报沿模型进行微分来按路径计算（一阶，FO），也可以通过诸如REINFORCE或PPO之类的得分函数估计器从采样回报中计算（零阶，ZO）。实践中人们在这两种方法之间来回切换，却缺乏机理层面的解释：Dreamer从路径梯度（V1，以及V2在连续控制任务上）转向了REINFORCE（V3），而模仿跟踪任务则因估计器不同而需要不同的参考机制（PPO需要重置到参考状态；可微物理需要示范回放）。我们主张，估计器本身的重要性低于两个问题属性：目标函数如何被平滑，以及优化器的支撑位于何处。我们建立了三个结果。（1）不完美的参考会在一个无量纲阈值之外制造虚假的局部极大值；充分的探索噪声可以消除它，并且由于带噪声的FO和ZO具有相同的期望梯度……（摘要原文在此处截断）

    arXiv:2612.28750v1 Announce Type: new  Abstract: A policy gradient inside a model -- an exact simulator or a learned world model -- can be computed pathwise, by differentiating returns through the model (first order, FO), or from sampled returns via a score-function estimator such as REINFORCE or PPO (zeroth order, ZO). Practice has switched between the two without a mechanistic account: Dreamer moved from pathwise gradients (V1, and V2 on continuous control) to REINFORCE (V3), while imitation trackers require different reference mechanisms by estimator (PPO needs resets to reference states; differentiable physics needs demonstration replay). We argue that the estimator matters less than two problem properties: how the objective is smoothed, and where the optimizer has support. We establish three results. (1) An imperfect reference creates a spurious local maximum beyond a scale-free threshold; sufficient exploration noise removes it, and since noisy FO and ZO have identical expected g
    
[^92]: 面向掩码扩散语言模型的两阶段隐藏态安全监控

    Two-Stage Hidden-State Safety Monitoring for Masked Diffusion Language Models

    [https://arxiv.org/abs/2612.28745](https://arxiv.org/abs/2612.28745)

    该论文提出一种仅用自然提示训练、无需外部分类器的两阶段隐藏态安全监控方法：第一阶段在去噪前探测初始掩码位置以拦截明显越狱攻击，第二阶段在无掩码状态下于模型中上层监控合规性，从而有效防御掩码扩散语言模型面临的预填充锚点与掩码提示槽攻击。

    

    诸如 LLaDA 和 Dream 等掩码扩散语言模型在双向注意力机制下并行解码 token，这使得即使经过偏好对齐的模型也容易受到“预填充响应锚点”和“掩码提示槽攻击”，攻击成功率高达 64–84%。现有的推理时防御要么无法检测到这些攻击，要么通过提示重新掩码损害正常任务的实用性，要么仅监控在锚点预填充下会失效的最终层状态。我们提出了一种严格基于自然提示训练的两阶段隐藏态监控器，无需外部分类器或多步重新生成。第一阶段在第 0 步对初始掩码位置在三个深度层级上进行探测，使用与模型拒绝子空间正交化的收缩-LDA（shrinkage-LDA）方法，在去噪开始前拦截明显的越狱攻击，并将边界性提示路由到第二阶段。由于针对掩码拟合的探测器在 token 取消掩码后会性能退化，第二阶段在完整模型的中上层上使用离线重新生成拟合一个无掩码合规性探测器（摘要在此处被截断）。

    arXiv:2612.28745v1 Announce Type: new  Abstract: Masked diffusion language models such as LLaDA and Dream decode tokens in parallel under bidirectional attention, exposing even preference-aligned models to prefilled response anchors and masked prompt-slot attacks with 64-84% attack success rates. Existing inference-time defences either miss these attacks, degrade benign utility via prompt remasking, or monitor only final-layer states that weaken under anchor prefilling. We present a two-stage hidden-state monitor trained strictly on natural prompts without external classifiers or multi-step regeneration. Stage 1 probes initially masked positions at step 0 across three depth bands using shrinkage-LDA orthogonalized against the model's refusal subspace, blocking overt jailbreaks before denoising and routing borderline prompts to Stage 2. Because mask-fitted probes degrade once tokens unmask, Stage 2 fits an unmasked compliance probe on the intact model's mid-upper layers using offline re
    
[^93]: 机器学习专业的学生还应该学什么？

    What Should Students of Machine Learning Still Learn?

    [https://arxiv.org/abs/2612.28743](https://arxiv.org/abs/2612.28743)

    论文通过对德国134所高校224门机器学习与人工智能导论课程的普查发现，现有课程极少训练学生评估结果、对比基线、设定分析目标等“判断力”，据此提出在AI智能体时代，教学应保持理解、缩减生产、重心转向“判断”。

    

    机器学习导论课程是为一个学生需要自己应用、甚至部分亲自实现方法的时代而设计的。自2025年起，AI智能体已能够独立完成这些工作。我们提出：理解保持不变，生产缩减，而判断增长——其中判断包括设定分析的目标、检查分析结果并对其负责。为了解课程的起点现状，我们对德国134所公立高校的224门机器学习与人工智能导论课程模块进行了普查（德国作为欧洲高等教育区的代表），普查依据的是智能体出现之前各课程手册中的描述。在以产出产品为目标的模块中，59%没有任何教学成果要求学生评估或解读结果。没有任何一个模块将“与朴素基线进行比较”列为教学成果，仅有15%的课程要求学生推导分析的目标。四分之一的模块不要求实践环节。

    arXiv:2612.28743v1 Announce Type: cross  Abstract: Introductory courses in machine learning were designed for a time in which students applied, and in part implemented, methods themselves. Since 2025, AI agents can carry out this work on their own. We argue that understanding stays, producing shrinks and judging grows, where judging comprises setting the goal of an analysis, checking its result and answering for it. To see where courses start from, we carried out a census of 224 introductory modules on machine learning and artificial intelligence at 134 public institutions in Germany, as an example of the European Higher Education Area, as their handbooks described them before agents became available. In 59% of the modules that state a product as an aim, no outcome asks for evaluating or interpreting a result. The comparison with a naive baseline is named as an outcome in no module, and deriving the goal of an analysis in 15% of the programmes. A quarter of the modules require no pract
    
[^94]: FastRebase：面向线性注意力解码的在线低秩状态压缩

    FastRebase: Online Low-Rank State Compression for Linear-Attention Decoding

    [https://arxiv.org/abs/2612.28739](https://arxiv.org/abs/2612.28739)

    FastRebase 通过解耦秩分配与子空间追踪，利用感知衰减的离线校准和混合低秩表示，在线压缩线性注意力循环状态，无需在线 SVD 即可降低批量解码时的内存流量。

    

    线性注意力用固定大小的循环状态取代了 Transformer 中不断增长的键值缓存，但在批量解码过程中反复访问该状态仍可能产生大量的内存流量。低秩近似为降低这一成本提供了一种自然的途径。然而，由于重复奇异值分解（SVD）的高昂代价，在线维护此类表示具有挑战性。为解决这一问题，我们提出了 FastRebase，它在整个推理过程中选择性地将循环状态压缩为一种混合低秩表示，而无需在线 SVD。我们的关键洞察是：秩分配与子空间追踪可以解耦。FastRebase 使用感知衰减的离线校准来选择需要压缩的注意力头并确定其秩。其混合状态将低秩历史与近期键值关联的残差缓冲区相结合，支持周期性的重基化操作，从而将子空间更新的成本分摊到多个解码步骤中。

    arXiv:2612.28739v1 Announce Type: new  Abstract: Linear attention replaces the growing key-value cache of Transformers with a fixed-size recurrent state, but repeatedly accessing this state can still incur substantial memory traffic during batched decoding. Low-rank approximation offers a natural way to reduce this cost. However, maintaining such representations online is challenging due to the cost of repeated singular value decompositions (SVDs). To address this, we introduce FastRebase, which selectively compresses recurrent states into a hybrid low-rank representation throughout inference without online SVDs. Our key insight is that rank allocation and subspace tracking can be decoupled. FastRebase uses decay-aware offline calibration to select heads for compression and determine their ranks. Its hybrid state combines a low-rank history with a residual buffer of recent key-value associations, enabling periodic rebasing that amortizes the cost of subspace updates over multiple decod
    
[^95]: 基于串联质谱的小分子注释基础模型

    A Foundation Model for Small-Molecule Annotation from Tandem Mass Spectra

    [https://arxiv.org/abs/2612.28738](https://arxiv.org/abs/2612.28738)

    该论文提出 MS2FM，首个将串联质谱注释中的谱图库检索、分子式预测、结构检索、结构生成和谱图预测等多种任务统一到单一 Transformer 基础模型中的方法，通过把谱图、分子式、分子指纹和分子结构表示为同一条 token 序列的对齐轨道，大幅提升了小分子注释性能。

    

    串联质谱（MS/MS）是非靶向研究中实现小分子鉴定的主要途径，然而大多数谱图仍未得到注释，且注释的每一个环节（谱图库检索、分子式预测、结构检索、结构生成和谱图预测）都依赖于各自独立的模型。在此，我们提出 MS2FM，一个基础模型，它将谱图、其分子式、分子指纹以及分子结构表示为同一条 token 序列中对齐的多条轨道。单个 Transformer 通过读取部分轨道并写出另一些轨道来执行各项任务，并借助小型任务适配器加以专门化。在训练时不使用测试分子及其近邻类似物的谱图的条件下，当分子式已知时，MS2FM 在 MassSpecGym 测试谱图中有 45.1% 将正确结构排在第一位；当利用质量筛选候选并以模型自身预测的分子式作为先验时，这一比例达到 60.3%。在 90% 的精度下，它能够注释 19.4% 的测试谱图。

    arXiv:2612.28738v1 Announce Type: new  Abstract: Tandem mass spectrometry (MS/MS) is the main route to small-molecule identification in untargeted studies, yet most spectra remain unannotated, and each step of annotation (spectral library search, molecular formula, structure retrieval, structure generation and spectrum prediction) relies on a separate model. Here we present MS2FM, a foundation model that writes a spectrum, its molecular formula, a molecular fingerprint and the molecular structure as aligned tracks of one token sequence. A single Transformer performs each task by reading some tracks and writing another, specialized by small task adapters. Trained without spectra of test molecules or their close analogs, MS2FM ranks the correct structure first for 45.1% of MassSpecGym test spectra when the formula is known, and for 60.3% when candidates are selected by mass with its own formula annotation as a prior. At 90% precision it annotates 19.4% of the test spectra. Without a cand
    
[^96]: 在基准重加权下认证分割性能增益

    Certifying Segmentation Performance Gains Under Benchmark Reweighting

    [https://arxiv.org/abs/2612.28719](https://arxiv.org/abs/2612.28719)

    该论文揭示了基准重加权会使大量分割模型的性能排名发生逆转，并提出了一个可在不同权重比例下复用的验证界限，用于认证性能比较结论在重加权下是否保持不变。

    

    一个分割模型可以领先于竞争对手，却失去了证明替换它是合理的所需性能余量。我们研究了固定基准构成的变化如何影响基于合并平均交并比的比较。我们区分了记录组的相对频率变化与代表每组的观测值变化。在Cityscapes、MUSES和Foggy Driving数据集上，允许一个观测值承载另一个观测值两倍的权重，导致135个成对排名中有40个发生逆转。保持原始组比例仍然允许其中39个逆转，而仅改变组权重则只允许六个逆转。我们在常见重加权下对两个合并分数之间的差异进行了界定。我们展示了如何在不同的权重比例之间复用经验证的界限，并刻画了重新调整该界限的极限。在两倍上限下，搜索和竞争性证明使631个符合条件的声明中有35个仍未决。

    arXiv:2612.28719v1 Announce Type: cross  Abstract: A segmentation model can stay ahead of a rival yet lose the performance margin required to justify replacing it. We investigate how changes in the composition of a fixed benchmark affect comparisons based on pooled mean intersection over union. We distinguish changes in the relative frequencies of recorded groups from changes in the observations representing each group. Across the Cityscapes, MUSES and Foggy Driving datasets, allowing one observation to carry twice the weight of another permitted 40 of 135 pairwise rankings to reverse. Preserving the original group proportions still permitted 39 of these reversals, whereas changing only group weights permitted six. We bound the difference between the two pooled scores under a common reweighting. We show how to reuse a verified bound across weight ratios and characterise the limits of retuning it. At a twofold cap, search and competing proofs left 35 of 631 eligible claims open. The pai
    
[^97]: 通过无滚动重新归因缓解智能体强化学习中的早期轮次信用失败

    Mitigating Early-Turn Credit Failure in Agentic RL via Rollout-Free Reattribution

    [https://arxiv.org/abs/2612.28717](https://arxiv.org/abs/2612.28717)

    该论文从理论和实证上揭示了无评论家智能体强化学习方法中的早期轮次信用失败问题，并提出无滚动重新归因方法来缓解此问题，使关键早期动作获得可靠的学习信号。

    

    长程能力对于大语言模型智能体解决需要迭代工具使用和多步交互的复杂任务至关重要。强化学习是训练此类智能体的主流范式，其通常不提供中间奖励，仅通过终端奖励来反映任务成功与否。从这种稀疏反馈中学习需要轮次级别的信用分配，以估计每个动作对结果的贡献，从而确定其学习信号。在本工作中，我们从理论和实证两个层面证明，当前的无评论家（critic-free）方法存在早期轮次信用失败问题，即在早期轮次产生不可靠的信用估计。在这些轮次中，蒙特卡洛估计被采样噪声所主导，而基于最终结果的代理方法则受到早期动作与结果之间联系薄弱的困扰。因此，那些塑造后续轨迹的关键早期动作只能获得较弱的学习信号，限制了训练的有效性。

    arXiv:2612.28717v1 Announce Type: cross  Abstract: Long-horizon capabilities are essential for LLM agents to solve complex tasks that require iterative tool use and multi-step interaction. Reinforcement learning, the predominant training paradigm for such agents, typically provides no intermediate rewards and reveals success only through a terminal reward. Learning from this sparse feedback requires turn-level credit assignment to estimate how each action contributes to the outcome and therefore determine its learning signal. In this work, we show theoretically and empirically that current critic-free methods suffer from early-turn credit failure, yielding unreliable credit in early turns. At these turns, Monte Carlo estimates are dominated by sampling noise, while final-outcome surrogate methods suffer from the weak connection between early actions and the outcome. Consequently, crucial early actions that shape the subsequent trajectory receive weak learning signals, limiting effectiv
    
[^98]: TwinCore：面向内存受限MoE模型的原生精确异构CPU-GPU服务系统

    TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models

    [https://arxiv.org/abs/2612.28716](https://arxiv.org/abs/2612.28716)

    提出TwinCore系统，通过将输出通道映射到AVX2通道来精确复现GPU Tensor Core的算术运算，实现CPU-GPU异构推理中冷专家计算的逐位一致，在显存受限的MoE模型服务中达到接近传统混合方案的吞吐量。

    

    将混合专家模型的冷专家卸载到CPU可以在紧张的显存预算下避免PCIe传输，但标准CPU内核与GPU Tensor Core数学运算存在细微差异，会改变贪心解码轨迹并使缓存的GPU前缀失效。我们探究CPU能否在逐位匹配已部署GPU预采样logits的前提下，以服务速度运行冷专家。我们提出TwinCore，它将输出通道映射到AVX2通道以镜像原生Tensor Core和融合激活算术，与GPU共享单一主机权重布局以避免权重重复和重新打包，并将资格判定门控与显存上限下的就地GPU恢复机制相结合。在Qwen4-35B-A3B-FP8以及Qwen3-Omni-30B-A3B-Instruct的BF16文本思考器上，TwinCore在每个符合条件的步骤上实现了与原生logits的逐位一致。在批量16（15 GiB，FP8）设置下，它达到156.1 tok/s（比GPU暂存方案快2.10倍），保留传统混合方案吞吐量159.7 tok/s的97.8%……

    arXiv:2612.28716v1 Announce Type: cross  Abstract: Offloading cold experts of Mixture-of-Experts (MoE) models to the CPU avoids PCIe transfers under tight VRAM budgets, yet standard CPU kernels differ subtly from GPU Tensor Core math, altering greedy trajectories and invalidating cached GPU prefixes. We ask whether a CPU can run cold experts at serving speed while matching a deployed GPU's pre-sampling logits bit-for-bit.   We present TwinCore, which maps output channels onto AVX2 lanes to mirror native Tensor Core and fused-activation arithmetic, shares one host weight layout with the GPU to avoid duplication and repacking, and pairs an eligibility gate with in-place GPU recovery under the VRAM cap.   On Qwen4-35B-A3B-FP8 and the BF16 text thinker of Qwen3-Omni-30B-A3B-Instruct, TwinCore matches native logits bit-for-bit on every eligible step. At batch 16 (15 GiB, FP8), it reaches 156.1 tok/s (2.10x over GPU staging), retains 97.8% of conventional hybrid throughput (159.7 tok/s), and
    
[^99]: 不要丢弃弱对齐样本对：视觉-语言模型的对齐感知蒸馏

    Don't Drop the Weak Pairs: Alignment-Aware Distillation of Vision-Language Models

    [https://arxiv.org/abs/2612.28714](https://arxiv.org/abs/2612.28714)

    本文提出对齐感知蒸馏（AWD），一种利用教师模型图文相似度进行逐样本软门控的机制，在视觉-语言蒸馏中不再丢弃弱对齐样本对，而是让它们更多依赖教师监督信号，从而保留其蒸馏价值。

    

    大规模视觉-语言预训练极大地受益于数据过滤，因为对齐较差的图像-文本对会提供带噪声的对比监督信号，通常最好被丢弃。我们表明，这一直觉并不能完全适用于视觉-语言蒸馏。在蒸馏过程中，弱对齐的样本对确实可能对图像-文本对比目标有害，但它们仍然可以通过特征、关系或表示蒸馏提供有价值的教师监督。我们并非直接移除此类样本，而是提出调整它们的使用方式。具体而言，我们引入了对齐感知蒸馏（AWD），这是一种软门控机制，利用教师模型的图像-文本相似度，在逐样本的基础上调制对齐敏感的目标，同时保留知识蒸馏。对齐良好的样本对接受更强的对比监督，而对齐较弱的样本对则更多地依赖教师信号。（摘要原文在此处截断）

    arXiv:2612.28714v1 Announce Type: cross  Abstract: Large-scale vision-language pretraining strongly benefits from data filtering, as poorly aligned image-text pairs provide noisy contrastive supervision and are often better discarded. We show that this intuition does not fully carry over to vision-language distillation. During distillation, weakly aligned pairs may indeed be harmful to the image-text contrastive objective but still provide valuable teacher supervision through feature, relation, or representation distillation. Rather than removing such samples, we propose to adapt how they are used. Specifically, we introduce Alignment-aWare Distillation (AWD), a soft-gating mechanism that uses the teacher's image-text similarity to modulate, on a per-sample basis, alignment-sensitive objectives while preserving knowledge distillation. Well-aligned pairs receive stronger contrastive supervision, while weakly aligned pairs rely more heavily on the teacher signal. The gate is computed fro
    
[^100]: DP-ZAO：用于大语言模型微调的差分隐私零阶自适应优化

    DP-ZAO: Differentially Private Zeroth-Order Adaptive Optimization for Fine-Tuning LLMs

    [https://arxiv.org/abs/2612.28713](https://arxiv.org/abs/2612.28713)

    提出DP-ZAO方法，通过方差缩减的逐层梯度估计、私有多方向聚合和惰性精细化自适应矩更新三个组件提升差分隐私零阶优化的梯度估计精度，在相同隐私约束下实现了比已有DPZO方法更优的理论上界和模型效用。

    

    差分隐私零阶优化（DPZO）已成为微调大语言模型（LLM）的一种有前景的方法，它用随机的零阶近似替代依赖反向传播的精确一阶梯度，从而显著降低了内存消耗。然而，由于零阶估计带来的梯度不准确以及差分隐私导致的噪声累积，DPZO存在模型效用下降的问题。本文提出了DP-ZAO，一种旨在提高估计梯度精度的差分隐私零阶自适应优化方法。我们提出的DP-ZAO建立在三个主要组件之上，即方差缩减的逐层梯度估计、私有多方向聚合以及惰性精细化自适应矩更新。我们从理论上证明，在相同的隐私约束下，DP-ZAO能够取得比已有DPZO方法更紧的上界以及更好的模型效用。

    arXiv:2612.28713v1 Announce Type: new  Abstract: Differentially private zeroth-order optimization (DPZO) has emerged as a promising approach to fine-tuning large language models (LLMs), which replaces the exact first-order gradients relying on back-propagation with its random zeroth-order approximations, thereby substantially reducing memory consumption. However, DPZO suffers from utility degradation due to the inaccurate gradients from ZO estimation and accumulated noise from DP. In this paper, we propose DP-ZAO, a differentially private zeroth-order adaptive optimization method aimed at improving the precision of estimated gradients. Our proposed DP-ZAO is built upon three main components, i.e., variance-reduced layer-wise gradient estimation, private multi-directional aggregation and lazy refined adaptive moment updates. We theoretically prove that DP-ZAO can achieve a tighter upper bound than the prior DPZO methods and better model utility under the same privacy constraints. Experi
    
[^101]: EnzymeForge：条目不相交评估下的酶功能预测

    EnzymeForge: Enzyme Function Prediction Under Entry-Disjoint Evaluation

    [https://arxiv.org/abs/2612.28687](https://arxiv.org/abs/2612.28687)

    该论文提出按条目划分训练与测试集的MechSplit基准，揭示同源泄漏导致现有酶功能预测方法性能严重虚高（CLEAN准确率从0.951骤降至0.372），并介绍融合蛋白质语言模型嵌入、结构、辅因子与活性位点特征的多模态分类器EnzymeForge。

    

    计算酶功能预测旨在为缺乏实验表征的蛋白质序列提供功能注释，但在标准基准测试中，大多数测试酶在训练数据中存在近缘同源物，因此其准确率可能高估了在新型酶上的真实性能。我们提出了MechSplit，一个包含来自1,003个机制与催化位点图谱（Mechanism and Catalytic Site Atlas）条目的34,644种酶的基准数据集，其中整个条目被完整分配到训练集或测试集。在其6,309个测试蛋白质中，仅有10.0%保留完整的训练同源物，而标准划分下这一比例高达83.2%。在MechSplit上重新训练后，领先方法CLEAN的一级准确率从标准划分下的0.951降至0.372（四次训练运行的均值）。我们评估了EnzymeForge，这是一个多模态分类器，它结合了蛋白质语言模型嵌入、结构信息、辅因子上下文以及预测的活性位点特征，并采用结合类别重采样与训练运行间方差的配对区间进行评估。在MechSplit上，最佳配置……（摘要原文在此处截断）

    arXiv:2612.28687v1 Announce Type: new  Abstract: Computational enzyme function prediction annotates protein sequences that lack experimental characterization, but on standard benchmarks, most test enzymes have a close homolog in the training data, so accuracy may overstate performance on novel enzymes. We describe MechSplit, a benchmark of 34,644 enzymes from 1,003 Mechanism and Catalytic Site Atlas entries, assigning whole entries to training or test. Only 10.0% of its 6,309 test proteins retain a full-length training homolog, against 83.2% on the standard split, and retrained on MechSplit, a leading method (CLEAN) falls from 0.951 on the standard split to 0.372 first-level accuracy (means of four training runs). We evaluate EnzymeForge, a multimodal classifier that combines protein language model embeddings, structure, cofactor context and a predicted active-site feature, using paired intervals combining class resampling with run-to-run training variance. On MechSplit the best config
    
[^102]: FedLiMuon：内存高效且通信高效的联邦Muon算法

    FedLiMuon: Memory-Efficient and Communication-Efficient Federated Muon Algorithms

    [https://arxiv.org/abs/2612.28684](https://arxiv.org/abs/2612.28684)

    本文提出FedLiMuon算法，通过动量低秩压缩与双向压缩通信协议，同时大幅降低联邦Muon训练大模型时的状态内存占用和上下行通信开销。

    

    Muon优化器通过正交化的梯度动量来更新矩阵参数，最近在预训练大型矩阵值模型方面已超越了流行的AdamW优化器。与此同时，其联邦变体也已被开发用于解决分布式大型模型的训练问题。然而，这些现有的联邦Muon算法在训练大型模型时仍然存在状态内存占用高和通信复杂度高的问题。因此，本文提出了一种内存高效且通信高效的联邦Muon算法，用于训练大型模型。具体而言，我们的FedLiMuon基于动量的低秩压缩来减少状态内存，并采用一种双向压缩通信协议，同时将动量的上行和下行通信开销从 $\mathcal{O}(mn)$ 降低到 $\mathcal{O}((m+n)\hat{r})$，其中 $\hat{r} = \hat{r}_1+\hat{r}_2$，且 $\hat{r}_1 \ll \min(m,n)$，$\hat{r}_2 \ll \min(m,n)$。

    arXiv:2612.28684v1 Announce Type: new  Abstract: The Muon optimizer, which updates matrix parameters via orthogonalized gradient momentum, has recently surpassed the popular AdamW optimizer in pre-training large matrix-valued models. Meanwhile, its federated variants have been developed to solve distributed large models. However, these existing federated Muon algorithms still suffer from high state memory and high communication complexity in training large models. In the paper, thus, we propose a memory-efficient and communication-efficient federated Muon algorithms (FedLiMuon) algorithm for training large models. Specifically, our FedLiMuon builds on the low-rank compression of momentum to obtain reduce state memory and a bidirectional compressed communication protocol that simultaneously reduces both uplink and downlink communication of momentum from $\mathcal{O}(mn)$ to $\mathcal{O}((m+n)\hat{r})$, where $\hat{r} = \hat{r}_1+\hat{r}_2$, and $\hat{r}_1 \ll \min(m,n)$ and $\hat{r}_2 \
    
[^103]: M³-DETECT：医学多模态大语言模型基准污染的黑盒审计

    $M^3$-DETECT: Black-Box Auditing of Benchmark Contamination in Medical Multimodal Large Language Models

    [https://arxiv.org/abs/2612.28670](https://arxiv.org/abs/2612.28670)

    该论文提出了M³-DETECT，一个仅需模型生成响应、由内容恢复测量、跨提示一致性验证和图像-报告关联检验三层组成的黑盒审计框架，用于检测医学多模态大语言模型中的基准污染问题。

    

    基准污染可能会夸大医学多模态大语言模型（MLLMs）的性能，然而独立评估者通常无法访问模型内部结构或训练语料库。仅凭生成的报告难以解读，因为放射学模板、提示敏感性和语言熟悉度都可能看起来像是训练数据复用。我们提出了M³-DETECT，这是一种仅使用生成响应的黑盒审计方法，并将分析组织为三个层次。第1层测量从候选报告中恢复出的独特内容。第2层测试这种恢复是否在不同提示下持续存在，并根据外部标注器保持临床一致性。第3层通过匹配、无图像和临床诱饵查询，检验该信号是否遵循图像-报告关联。受控的正确配对与打乱配对实验以及反向查询测试了这种归因。在受控实验中，保留的图像...

    arXiv:2612.28670v1 Announce Type: new  Abstract: Benchmark contamination can overstate the performance of medical multimodal large language models (MLLMs), yet independent evaluators rarely have access to model internals or training corpora. Generated reports alone are difficult to interpret because radiology templates, prompt sensitivity, and language familiarity can all resemble training-data reuse. We present $M^3$-DETECT, a black-box audit that uses only generated responses and organizes the analysis into three layers. Layer 1 measures recovery of distinctive content from a candidate report. Layer 2 tests whether this recovery persists across prompts and remains clinically consistent according to an external labeler. Layer 3 examines whether the signal follows the image-report association using matched, no-image, and clinical-decoy queries. Controlled correct-versus-shuffled pairing experiments and reverse queries test this attribution. Across controlled experiments, preserved imag
    
[^104]: 安全切换：通过策略替换实现目标覆盖的离线策略评估

    Safe to Switch: Target-Covered Off-Policy Evaluation via Policy Replacement

    [https://arxiv.org/abs/2612.28655](https://arxiv.org/abs/2612.28655)

    该论文提出“替换策略线性可实现性”这一新条件，证明在此条件下仅需目标策略覆盖即可实现样本高效的离线策略评估，并通过安全部分修正记录回报的估计器达到了 $\widetilde{O}(C_e H^6 d/\varepsilon^2)$ 的样本复杂度。

    

    离线强化学习使得在进一步交互代价高昂或不安全的情况下，能够从现有数据中进行策略学习。然而，仅有目标占用覆盖和目标动作值的线性可实现性，并不能保证样本高效的离线策略评估。我们证明，在“替换策略线性可实现性”的条件下，目标覆盖已经足够，其核心是通过对记录回报进行安全的部分修正。替换策略会保留已抽取的记录动作，或用目标策略的新抽取动作将其替换，其概率在各个阶段、各状态及已抽取动作之间可任意设定。在每一阶段，每个替换策略的动作值在已知特征下的所有状态-动作对上必须是线性的，且具有一致的特征范数与参数范数界。对于固定目标，我们的估计器在从一个未知固定马尔可夫记录器获取 $\widetilde{O}(C_e H^6 d/\varepsilon^2)$ 条独立同分布完整轨迹的条件下，能够以至少 $1-\delta$ 的概率实现不超过 $\varepsilon$ 的误差。

    arXiv:2612.28655v1 Announce Type: new  Abstract: Offline reinforcement learning enables policy learning from existing data when further interaction is costly or unsafe. However, target occupancy coverage and linear realizability of the target's action values alone do not guarantee sample-efficient off-policy evaluation. We show that target coverage suffices under replacement-policy linear realizability, using safe partial corrections to logged returns. Replacement policies retain a drawn logger action or replace it with a fresh target draw, with arbitrary probabilities across stages, states and drawn actions. At every stage, every replacement policy's action values must be linear on all state-action pairs in known features, with uniform feature and parameter norm bounds. For a fixed target, our estimator achieves error at most $\varepsilon$ with probability at least $1-\delta$ using $\widetilde{O}(C_e H^6 d/\varepsilon^2)$ iid complete trajectories from one unknown fixed Markov logger,
    
[^105]: 基于可解释MIDI特征的音乐情感识别：对6000个XMIDI文件的实证研究

    Music Emotion Recognition Using Interpretable MIDI Features: An Empirical Study of 6,000 XMIDI Files

    [https://arxiv.org/abs/2612.28653](https://arxiv.org/abs/2612.28653)

    该研究通过从约6000首乐曲中提取63个可解释的MIDI特征（涵盖统计、调性、和声、节奏、旋律与乐器信息）训练多种机器学习模型来区分11种音乐情感，其中LightGBM表现最佳（准确率44.6%），证明了基于可解释特征的音乐情感识别的可行性。

    

    背景：音乐能够传达喜悦、悲伤和恐惧等情感，机器学习可以帮助识别这些情感，以服务于音乐推荐、电影配乐和音乐生成等应用。然而，许多模型基于音频进行工作，预测背后的音乐线索难以被识别。MIDI文件直接记录了音符、时值、响度和乐器信息，使可解释的分析成为可能。本研究考察了基于可解释MIDI特征训练的机器学习模型能否区分11种情感。方法：我们从XMIDI数据集中随机抽取了6000个文件，经清洗和去重后保留了5951个。从每首乐曲中提取了63个特征，涵盖基本统计量、调性、和声、节奏、旋律和乐器等方面。在893个留出样本上比较了逻辑回归、随机森林、LightGBM和多层感知机四种模型。结果：LightGBM表现最佳，准确率为44.6%，宏F1为0.449，而基线仅为0.134（原文摘要在此处截断）。

    arXiv:2612.28653v1 Announce Type: cross  Abstract: Background: Music conveys emotions such as joy, sadness and fear, and machine learning can help recognise them for music recommendation, film scoring and music generation. However, many models work on audio, where the musical cues behind a prediction are hard to identify. MIDI files record notes, timing, loudness and instruments directly, making interpretable analysis possible. This study examined whether machine learning models trained on interpretable MIDI features can distinguish 11 emotions.   Methods: We randomly sampled 6,000 files from the XMIDI dataset and retained 5,951 after cleaning and de-duplication. From each piece, 63 features describing basic statistics, key, harmony, rhythm, melody and instruments were extracted. Logistic regression, random forest, LightGBM and a multilayer perceptron were compared on 893 held-out pieces.   Results: LightGBM performed best, with 44.6% accuracy and a macro F1 of 0.449, against 0.134 for
    
[^106]: 基于深度学习的焊缝点云应力集中系数估算的噪声鲁棒性

    Noise Robustness of Deep-Learning-Based Stress Concentration Factor Estimation from Weld Bead Point Clouds

    [https://arxiv.org/abs/2612.28650](https://arxiv.org/abs/2612.28650)

    本研究通过噪声增强训练（每个样本的噪声水平从U[0, 0.2]毫米均匀分布中随机抽取），使基于PointNet的焊缝应力集中系数预测模型在智能手机3D扫描的测量噪声下保持有效，将原本崩溃的模型性能恢复至R² = 0.858/0.726/0.543。

    

    准确估计焊趾处的应力集中系数（SCF）对于焊接结构的疲劳评估至关重要，但焊趾半径难以可靠测量。在之前的工作中，作者提出了一种后期融合PointNet（Late-Fusion PointNet），可直接从横截面点云预测十字形接头的SCF，该模型在100,000个有限元（FEM）样本上训练（在无噪声数据上R² = 0.998）。本文研究了这种端到端模型在基于智能手机的3D扫描测量噪声下是否仍然有效。研究在轮廓高度上添加标准差为0.05、0.1和0.2毫米的高斯噪声，并通过每次100个噪声实现的蒙特卡洛模拟对每个噪声水平进行评估。仅在干净数据上训练的模型即使在最小噪声水平下也会崩溃（在0.05毫米噪声下平均试验R² = -3.4）。采用每个样本噪声水平从U[0, 0.2]毫米均匀分布中随机抽取的噪声增强训练方法，可使三个噪声水平下的R²分别恢复至0.858/0.726/0.543。

    arXiv:2612.28650v1 Announce Type: cross  Abstract: Accurate estimation of the stress concentration factor (SCF) at weld toes is essential for fatigue assessment of welded structures, but the weld toe radius is difficult to measure reliably. In previous work, the authors proposed a Late-Fusion PointNet that predicts the SCF of cruciform joints directly from cross-section point clouds, trained on 100,000 FEM samples (R2 = 0.998 on noise-free data). This paper examines whether such an end-to-end model still works under the measurement noise of smartphone-based 3D scanning. Gaussian noise with standard deviations of 0.05, 0.1, and 0.2 mm is added to the profile heights, and each level is evaluated by Monte Carlo simulation with 100 noise realizations. The model trained only on clean data collapses even at the smallest level (mean trial R2 = -3.4 at 0.05 mm). Noise-augmented training with the noise level drawn per sample from U[0, 0.2] mm restores R2 to 0.858/0.726/0.543 at the three levels
    
[^107]: TRACE：面向临床解释的时间相关性归因

    TRACE: Temporal Relevance Attribution for Clinical Explanations

    [https://arxiv.org/abs/2612.28628](https://arxiv.org/abs/2612.28628)

    TRACE通过架构与归因的协同设计，使ICU风险预测模型在达到顶级预测性能的同时，仅需一次反向传播即可将预测精确分解为逐变量、逐时间步的贡献，解决了可解释性与计算成本之间的两难权衡。

    

    不规则采样的多变量临床时间序列是重症监护室（ICU）风险预测的核心，然而可部署的模型必须兼具高准确性与忠实的可解释性。目前从业者面临一个尖锐的权衡：本质可解释的架构通常依赖缺乏严格忠实性保证的启发式注意力机制，而积分梯度等严谨的事后解释方法则会带来高昂的计算成本。我们提出了面向临床解释的时间相关性归因框架（TRACE），该框架通过架构与归因的协同设计化解了这一矛盾，在取得顶级预测性能的同时实现了单次遍历、数学上精确的归因。对于任何固定输入，TRACE在结构上可简化为一个仿射映射，使得仅需一次反向传播即可将预测logit精确分解为带符号的逐变量、逐时间步贡献，且其完整性差距在浮点精度层面……（摘要在此处截断）

    arXiv:2612.28628v1 Announce Type: cross  Abstract: Irregularly sampled multivariate clinical time series are central to intensive care unit (ICU) risk prediction, yet deployable models must be both highly accurate and faithfully interpretable. Practitioners currently face a sharp trade-off: inherently interpretable architectures often rely on heuristic attention mechanisms without strict faithfulness guarantees, while rigorous post-hoc methods such as Integrated Gradients incur prohibitive computational costs. We introduce Temporal Relevance Attribution for Clinical Explanations (TRACE), a framework that resolves this tension through architecture-attribution co-design, achieving top predictive performance together with single-pass, mathematically exact attribution. TRACE structurally reduces to an affine map for any fixed input, enabling a single backward pass to exactly decompose the prediction logit into signed per-variable, per-timestep contributions with a completeness gap at float
    
[^108]: 切空间几何决定微调遗忘的结构

    Tangent Geometry Structures Fine-Tuning Forgetting

    [https://arxiv.org/abs/2612.28623](https://arxiv.org/abs/2612.28623)

    论文发现微调遗忘在模型切空间中具有结构化几何——旧任务输出的漂移通过跨任务切核精确分解并集中于旧任务核的主特征方向，因此可在微调开始前通过一次切空间几何评估来预测哪些能力最可能退化。

    

    微调可能会损害模型在适应之前已习得的能力，但在训练之前通常无法确定哪些能力会受到影响。我们在模型的局部切空间中研究这一问题，并证明遗忘在其中具有结构化的几何特性。在梯度流下，旧任务输出的变化存在一个精确分解：新任务的损失梯度通过跨任务切核 $K_{AB}$ 被传输到旧任务的函数空间中。在小输出范围内，由此产生的漂移呈现强各向异性，并集中于旧任务核 $K_{AA}$ 的主特征方向上。这提示了一种适应前诊断方法：在任何参数更新之前，仅需一次性评估切空间几何，即可用它来对最可能发生变化的输出或能力进行排序。在四个语言模型系列的 LoRA 微调中，由此得到的未归一化跨任务梯度分数对保留能力变化的排序表现良

    arXiv:2612.28623v1 Announce Type: new  Abstract: Fine-tuning can degrade capabilities that a model acquired before adaptation, but it is usually unclear before training which capabilities will be affected. We study this problem in the model's local tangent space and show that forgetting has a structured geometry there. Under gradient flow, the change in old-task outputs admits an exact decomposition: the new-task loss gradient is transported into the old-task function space through the cross-task tangent kernel $K_{AB}$. In small-output regimes, the resulting drift is strongly anisotropic and concentrates along leading eigendirections of the old-task kernel $K_{AA}$. This suggests a pre-adaptation diagnostic: evaluate the tangent geometry once, before any parameter update, and use it to rank which outputs or capabilities are most likely to move. For LoRA fine-tuning of four language-model families, the resulting unnormalised cross-task gradient score ranks held-out capability changes b
    
[^109]: AdaRelate：学习获取多尺度证据用于脑电情绪识别

    AdaRelate: Learning to Acquire Multiscale Evidence for EEG Emotion Recognition

    [https://arxiv.org/abs/2612.28615](https://arxiv.org/abs/2612.28615)

    提出AdaRelate方法，将脑电情绪识别建模为以可靠性为锚点的顺序式分层证据获取过程，由图约束的actor-critic自适应选择区域、通道或关系尺度的共享专家证据并逐步累积，在四个数据集上超越了现有实例自适应图方法。

    

    与情绪相关的脑电（EEG）结构跨越单个通道、由几何定义的脑区以及区域之间的关系，然而有用的尺度和目标会随每次记录而变化。现有的静态图和样本自适应图通常在一次前向过程中就实例化出宽泛的关系表示，而此时其各组成计算的价值尚不可知。AdaRelate 则将识别任务表述为以可靠性为锚点的顺序式分层证据获取。一个经训练拟合的低阶锚点提供初始类别逻辑值。随后，图约束的 actor-critic（演员-评论家）智能体选择“区域”、“通道”、“关系”或“停止”动作；仅评估被选中的共享专家，其产生的证据为下一步决策提供条件。一个严格前向的累加器在每个试验内融合先前窗口的信息。在四个数据集上的匹配单窗口对比中，AdaRelate 优于实例自适应图方法。在六次专家调用时，三随机种子对比给出了 0.54-0. 的增益（原文数据似乎截断）。

    arXiv:2612.28615v1 Announce Type: new  Abstract: Emotion-related EEG structure spans individual channels, geometry-defined regions, and relations between regions, yet the useful scale and target change with each recording. Existing static and sample-adaptive graphs generally instantiate a broad relational representation in one pass, before the value of its constituent computations is known. AdaRelate instead formulates recognition as reliability-anchored sequential hierarchical evidence acquisition. A training-fitted low-order anchor supplies initial class logits. A graph-constrained actor-critic then selects a REGION, CHANNEL, RELATION, or STOP action; only the selected shared expert is evaluated, and its evidence conditions the next decision. A strictly forward accumulator incorporates preceding windows within each trial. Matched single-window comparisons favour AdaRelate over instance-adaptive graphs on four datasets. At six expert calls, three-seed comparisons give gains of 0.54-0.
    
[^110]: 衰减能动性下基于最优干预的预算感知状态关键性

    Budget-Aware State Criticality via Optimal Interventions under Decaying Agency

    [https://arxiv.org/abs/2612.28610](https://arxiv.org/abs/2612.28610)

    提出CODA框架，将状态关键性定义为智能体在干预能力逐步衰减的预算约束下对回退策略进行最优干预的决策，证明了该问题可分解为级联耦合的最优停止问题，并给出了关键状态存在当且仅当回退策略次优的结论。

    

    在强化学习中，关键状态是指所选动作对最终结果产生不成比例的重大影响的情形。识别这类关键状态是一项基础性挑战，其应用涵盖可解释性、信用分配以及对自主智能体的人类监督。我们提出了CODA（通过衰减能动性下的最优干预实现关键性）框架：在该框架中，智能体可以通过覆盖回退策略的动作来进行干预，但每一次干预都可能使后续干预更难以生效。关键状态即智能体仍然选择进行干预的状态，这使得关键性明确地相对于回退策略而言。我们证明了由此产生的问题可以分解为一系列级联的耦合最优停止问题，并基于这一结构为表格型环境和连续环境分别开发了算法。我们证明，关键状态存在当且仅当回退策略是次优的（原文摘要在此处截断）。

    arXiv:2612.28610v1 Announce Type: new  Abstract: In reinforcement learning, critical states are situations where the chosen action has a disproportionately large impact on the final outcome. Identifying such critical states is a fundamental challenge, with applications in explainability, credit assignment, and human oversight of autonomous agents. We present CODA (Criticality via Optimal Interventions under Decaying Agency), a framework in which an agent can intervene by overriding the action of a fallback policy, but each intervention can make future ones less likely to take effect. Critical states are those where the agent still chooses to intervene, making criticality explicitly relative to the fallback policy. We show that the resulting problem decomposes into a cascade of coupled optimal stopping problems, and build on this structure to develop algorithms for both tabular and continuous environments. We prove that critical states exist if and only if the fallback policy is subopti
    
[^111]: 混合语言模型如何利用注意力与循环状态实现上下文记忆

    How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory

    [https://arxiv.org/abs/2612.28608](https://arxiv.org/abs/2612.28608)

    该研究通过对KV缓存、循环状态和卷积窗口分别进行干预，系统揭示了混合语言模型中softmax注意力负责精确事实检索、线性注意力循环状态承载全局上下文信息的记忆分工机制。

    

    混合语言模型将少量softmax注意力层（读取完整的KV缓存）与大量保持固定大小循环状态的线性注意力层相结合，并且在若干架构中还包含一个短因果卷积缓冲区（卷积窗口）。先前的缓存层面干预研究表明，注意力负责精确检索，而循环状态承载诸如输出语言等全局属性。我们通过分别对KV缓存、循环状态和卷积窗口进行干预来重新审视这一分工，研究对象包括：(i) 五个受控的1.3B研究系列模型，其24层中有0到8个softmax层；以及(ii) 来自Qwen3.5/3.6/3.8和Olmo-Hybrid系列的开放权重3:1混合模型（4B-35B）。在1.3B系列中，我们屏蔽了指向相关事实的直接注意力，并测量从供体上下文修补循环状态在多大程度上改变答案边界，扣除随机对照的影响并以纯线性注意力模型进行归一化。在所有五个系列中，该效应均低于……（摘要原文在此处截断）

    arXiv:2612.28608v1 Announce Type: new  Abstract: Hybrid language models pair a few softmax-attention layers (reading a full KV cache) with many linear-attention layers that keep a fixed-size recurrent state and, in several architectures, a short causal convolution buffer (the conv window). Prior cache-level interventions suggest that attention supports exact retrieval while the recurrent state carries global properties such as output language. We revisit this split by intervening on the KV cache, recurrent state, and conv window separately, in (i) five controlled 1.3B research series with 0-8 of 24 softmax layers and (ii) open-weight 3:1 hybrids from the Qwen3.5/3.6/3.8 and Olmo-Hybrid families (4B-35B).   In the 1.3B series, we mask direct attention to the relevant fact and measure how much patching the recurrent state from a donor context changes the answer margin, net of a random control and normalized by the pure linear-attention model. Across all five series, this effect falls bel
    
[^112]: 何时准确率就足够了？相关联AI专家情形下“验证器作为替代者”与“验证器作为测试”的对比

    When Is Accuracy Enough? Verifiers as Replacements versus Verifiers as Tests under Correlated AI Experts

    [https://arxiv.org/abs/2612.28564](https://arxiv.org/abs/2612.28564)

    该论文证明验证器的评估标准取决于其输出的使用方式——作为不一致时的替代答案时仅考虑状态条件期望损失即可，而作为触发弃权或升级的测试时则必须衡量其对初始系统错误的敏感度和误报率，并据此提出共享可检测性模型以在错误罕见时估计这些特征。

    

    AI系统越来越多地将初始预测器与需要付出代价才能咨询的验证器配对使用。验证器通常依据准确率来选择，但由于错误是相互关联的，一个在相同案例上失败的验证器几乎不会带来额外价值。我们证明，准确率是否足够取决于验证器输出的使用方式。如果系统在不一致时采纳验证器的答案，那么状态条件期望损失就已足够，该问题即为代价敏感的延迟学习问题。如果不一致会触发弃权或升级上报，则验证器充当一个测试，其价值取决于它对初始系统错误的敏感度及其误报率；在多分类任务中，敏感度由一个正确性汇总无法揭示的重合错误率所决定。为了在错误罕见的情况下估计这些特征，我们提出了共享可检测性模型。它仅从集成数据中学习初始系统的风险，并用四个在共享……上的参数来表示每个验证器。

    arXiv:2612.28564v1 Announce Type: new  Abstract: AI systems increasingly pair an initial predictor with verifiers consulted at a cost. Verifiers are usually chosen by accuracy, yet errors are correlated, so a verifier failing on the same cases adds little. We show that whether accuracy is enough depends on how the verifier's output is used. If the system adopts the verifier's answer on disagreement, state-conditional expected losses suffice, and the problem is cost-sensitive learning to defer. If disagreement triggers abstention or escalation, the verifier acts as a test whose value depends on its sensitivity to the initial system's errors and its false-alarm rate; in multiclass tasks, sensitivity is governed by a coincident-error rate that correctness summaries do not identify. To estimate these characteristics when errors are rare, we propose the Shared-Detectability Model (SDM). It learns initial-system risk from ensemble-only data, represents each verifier by four parameters on sha
    
[^113]: 放手吧：让系统策略在无人工参与的情况下可靠地在线演化

    Let It Go: Reliable Online Evolution of System Policies with Humans Out of the Loop

    [https://arxiv.org/abs/2612.28558](https://arxiv.org/abs/2612.28558)

    该论文提出ELSA，一个无需人工参与的LLM系统策略在线演化运行时，通过Lean 4形式化验证的决策检查器、WebAssembly沙箱隔离以及默认策略回退机制，将可靠性保障从审查易变的策略代码简化为验证每个决策是否符合固定机制规则。

    

    大型语言模型（LLM）能够合成超越专家设计的系统策略，而不断变化的生产工作负载需要这些策略持续在线演化。然而，LLM生成的代码不可靠，部署前仍需人工审查，这使得人工成为瓶颈。在策略-机制分离的原则下，被隔离的策略仅通过其返回的决策影响系统，从而将正确性验证简化为依据固定机制的规则检查每个决策，而非验证不断变化的策略代码。我们提出了ELSA，一个无需人工参与的在线LLM策略演化运行时系统。ELSA使用在Lean 4中被证明充分且必要的逐机制检查器来验证每个决策，将不受限制的策略代码隔离在为策略定制的WebAssembly沙箱中，并在任何拒绝或故障发生时回退到默认策略。在关键路径之外，ELSA基于采样流量演化策略并通过……（原文摘要在此处截断）

    arXiv:2612.28558v1 Announce Type: cross  Abstract: Large language models (LLMs) can synthesize system policies that outperform expert designs, and shifting production workloads require evolving these policies continuously online. Yet LLM-generated code is unreliable and still requires human review before deployment, making humans the bottleneck. Under policy-mechanism separation, an isolated policy affects the system only through its returned decisions, reducing correctness to checking each decision against rules of the fixed mechanism rather than verifying ever-changing policy code. We present ELSA, a runtime for online LLM policy evolution with no human in the loop. ELSA checks every decision with a per-mechanism checker proved sufficient and necessary in Lean 4, isolates unrestricted policy code in a policy-tailored WebAssembly sandbox, and falls back to a default policy on any rejection or fault. Off the critical path, ELSA evolves policies on sampled traffic and switches online vi
    
[^114]: 基于机器学习的药物合成路线强放热步骤热力学筛选

    Thermodynamic Screening of Pharmaceutical Routes for Strongly Exothermic Steps Using Machine Learning

    [https://arxiv.org/abs/2612.28550](https://arxiv.org/abs/2612.28550)

    该研究结合机器学习分子性质与制表数据估算气相反应焓和溶剂蒸发能，通过不确定度传播量化判定可靠性，在43个NIST参考反应中正确判定22个反应方向（包括17个强放热反应中的16个），为药物合成路线强放热步骤提供了早期热力学筛选工具。

    

    早期工艺开发需要在尚未获得众多候选物质测量数据之前进行热化学比较。我们将机器学习得到的分子性质与制表数据相结合，用于估算气相反应焓和溶剂蒸发能，并通过传播由留出样本预测误差估计的不确定度，来评估哪些比较是可判定的。在43个具有NIST衍生参考焓的反应中，该筛选方法正确判定出22个反应的放热方向，且全部判断正确，其中包括17个强放热反应中的16个。近似的95%预测区间包含了41个参考值。在药物合成实例中，该方法判定了15个硝基芳烃还原比较中的4个以及28个溶剂蒸发能比较中的13个，但两种合成路线之间的一项比较仍无法判定。研究结果确立了在测试集范围内的筛选分辨率，并展示了不确定度如何约束对候选反应比较的解释。

    arXiv:2612.28550v1 Announce Type: cross  Abstract: Early process development requires thermochemical comparisons before measurements are available for many candidate species. We combine machine-learned molecular properties with tabulated values to estimate gas-phase reaction enthalpies and solvent vaporization energies, propagating uncertainties estimated from held-out prediction errors to assess which comparisons are resolved. Across 43 reactions with NIST-derived reference enthalpies, the screen resolved 22 reaction signs, all correctly, including 16 of 17 strongly exothermic reactions. Approximate 95% prediction intervals contained 41 reference values. Pharmaceutical examples resolve 4 of 15 nitroarene-reduction comparisons and 13 of 28 solvent vaporization-energy comparisons, while leaving a comparison between two synthetic routes unresolved. The results establish the screening resolution within the tested set and show how uncertainty constrains interpretation of candidate reaction
    
[^115]: 面向混合自动驾驶交通系统中近端策略优化控制的不确定性感知深度核高斯过程估计

    Uncertainty-Aware Deep Kernel Gaussian Process Estimation for Proximal Policy Optimisation Control in Mixed Autonomy Traffic Systems

    [https://arxiv.org/abs/2612.28538](https://arxiv.org/abs/2612.28538)

    本文提出一种利用深度核学习（DKL）训练概率先验来处理混合自动驾驶交通系统中数据缺失不确定性，并将预测结果融入PPO策略学习的方法，仿真结果显示该方法保留了约98%的累积奖励性能。

    

    基于强化学习（RL）策略生成的自动驾驶车辆（AV）控制一直是一个活跃的研究领域。然而，大多数最先进的方法都假设数据可用且足以用于训练，而在实际的交通系统中，由于传感器故障或通信丢失，部分数据可能会缺失。本文提出了一种利用深度核学习（DKL）的概率预测方法，以处理强化学习策略学习过程中因数据缺失而产生的不确定性。预测结果被引入到近端策略优化（PPO）的策略学习中。DKL使用策略学习初始回合的数据来训练一个概率先验，然后将其用于其余的策略学习过程。所提出的框架通过在混合自动驾驶环境下单车道环形道路上的仿真进行了评估。结果表明，该方法保留了约98%的累积奖励性能……

    arXiv:2612.28538v1 Announce Type: new  Abstract: Autonomous vehicle (AV) control with reinforcement learning (RL) policy generation has been an active area of research. However, most state-of-the-art methods assume that data is available and sufficient for training, whereas in a practical traffic system, some data may be missing due to sensor failures or communication losses. This paper presents a probabilistic prediction approach leveraging deep kernel learning (DKL) to handle uncertainties arising from missing data during RL policy learning. The prediction result is induced into the policy learning of a proximal policy optimisation (PPO). DKL uses data from the initial episodes of policy learning to train a probabilistic prior before using it for the rest of the policy learning. The proposed framework is evaluated through simulations on a single-lane ring road in a mixed-autonomy environment. The results show that the approach retained approximately 98% of the cumulative reward achie
    
[^116]: 逐字复制并非易事：子字符串约束解码中的词元错位问题

    Copying Verbatim Is Not Trivial: Token Misalignment in Substring-Constrained Decoding

    [https://arxiv.org/abs/2612.28536](https://arxiv.org/abs/2612.28536)

    该论文提出在线性时间内将输入的字节级后缀自动机编译为词元转移，解决了子字符串约束解码中因复制文本与输入分词不一致而导致合法输出被阻断的问题，并将其扩展到仅约束模型标记片段的自由形式生成。

    

    大型语言模型（LLM）常常无法逐字复制其输入中的文本，这对抽取式任务以及将生成文本锚定于源文档而言至关重要。约束解码可以通过将输出限制为输入的子字符串来保证逐字复制，但复制出的文本在分词时可能与输入中的分词方式不同，因此基于输入自身词元序列构建的约束会阻断合法的输出。我们研究了这种词元错位的影响究竟有多大。我们在线性时间与空间内将输入的字节级后缀自动机编译为词元转移，从而允许每个子字符串采用任意分词方式。该自动机在离线阶段编译完成，并在解码步骤之间复用，仅当源文本发生变化时才需要重新编译。我们还将其扩展到自由形式生成场景，其中仅对模型标记的片段施加约束。在参数量从0.5B到70B的六个模型以及六项任务（包括OARelatedWork-anchors这一新基准……

    arXiv:2612.28536v1 Announce Type: new  Abstract: Large language models (LLMs) often fail to copy text from their input verbatim, which matters for extractive tasks and for grounding generated text in source documents. Constrained decoding can guarantee verbatim copies by restricting the output to substrings of the input, but a copied text can be tokenized differently than in the input, so constraints built on the input's own token sequence block valid outputs. We study how much this token misalignment matters. We compile a byte-level suffix automaton of the input into token transitions in linear time and space, allowing every tokenization of every substring. The automaton is compiled offline and reused across decoding steps, requiring recompilation only when the source text changes. We extend it to free-form generation in which only the spans marked by the model are constrained. Across six models from 0.5B to 70B parameters and six tasks, including OARelatedWork-anchors, a new benchmar
    
[^117]: 将Flashback风格的时空信号注入自注意力机制以用于POI推荐

    Injecting Flashback-Style Spatio-Temporal Signals into Self-Attention for POI Recommendation

    [https://arxiv.org/abs/2612.28530](https://arxiv.org/abs/2612.28530)

    该论文提出STARec模型，其核心的时空注意力模块（STAttention）将Flashback风格的时间周期性、时间衰减与空间距离衰减信号注入自注意力机制，在保持并行计算的同时增强POI推荐的时空建模能力。

    

    序列化兴趣点（POI）推荐不仅需要建模序列依赖关系，还需要建模空间和时间信号。基于注意力的序列推荐器（如SASRec）能够并行捕获长距离依赖，但标准的自注意力机制忽略了时间间隔、周期性模式和地理距离，而这些恰恰是POI推荐中至关重要的因素。Flashback风格的时空调制已被证明在基于RNN的模型中是有效的，但将其直接迁移到自注意力机制并非易事，因为内积得分可能为负值，且需要因果掩码。我们提出了STARec，其核心模块——时空注意力（STAttention），使用结合周期性与时间衰减的时间项以及建模距离衰减的空间项来调制标准注意力得分。STAttention应用softmax归一化和加性因果掩码，在注入时空信号的同时保持了并行计算能力。

    arXiv:2612.28530v1 Announce Type: cross  Abstract: Sequential Point-of-Interest (POI) recommendation requires modeling not only sequential dependencies but also spatial and temporal signals. Attention-based sequential recommenders such as SASRec capture long-range dependencies in parallel, but standard self-attention ignores the time gaps, periodic patterns, and geographic distances that are essential in POI recommendation. Flashback-style spatio-temporal modulation has been shown to be effective in RNN-based models, but directly transferring it to self-attention is non-trivial because the inner-product score can be negative and causal masking is required. We propose STARec, whose core module, SpatioTemporal Attention (STAttention), modulates the standard attention score with a temporal term combining periodicity and temporal decay and a spatial term modeling distance decay. STAttention applies softmax normalization and an additive causal mask, preserving parallel computation while inj
    
[^118]: A$^2$-JEPA：从“延续”到“后果”——在JEPA世界模型中学习动作动力学

    A$^2$-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models

    [https://arxiv.org/abs/2612.28528](https://arxiv.org/abs/2612.28528)

    提出A$^2$-JEPA框架，通过动作激励（在数据收集时扰动专家指令以暴露动作后果）与基于逆动力学的动作推断相结合，使JEPA世界模型从学习“状态延续”转向学习“动作后果”，从而提升其在专家轨迹之外目标上的泛化能力。

    

    联合嵌入预测架构（JEPA）世界模型已被证明在潜空间中的目标条件规划上十分有效。然而，它们通常在专家演示上训练，这限制了其泛化到专家轨迹之外目标的能力。大多数现有方法致力于改进规划器或模型本身，但未解决这一数据局限性。我们认为，由专家数据训练的模型学到的是“延续”而非“后果”，因为专家的动作几乎完全由状态决定。我们提出A$^2$-JEPA，一个将动作激励与动作推断相结合的框架。动作激励在数据收集过程中扰动专家的指令，以暴露不同动作所产生的后果；动作推断则在训练过程中使用逆动力学来预测实际执行的动作，使表征对动作保持敏感。在七个Meta-World任务上，A$^2$-JEPA提升了模型在专家轨迹之外目标上的成功率。

    arXiv:2612.28528v1 Announce Type: cross  Abstract: Joint-embedding predictive architecture (JEPA) world models have proven effective for goal-conditioned planning in latent space. However, they are often trained on expert demonstrations, limiting their ability to generalize to goals beyond expert trajectories. Most existing methods improve the planner or the model, but leave this data limitation unaddressed. We argue that expert-trained models learn continuation rather than consequences, because the expert's action is almost entirely determined by the state. We propose A$^2$-JEPA, a framework that combines action excitation with action inference. Action excitation perturbs the expert's commands during data collection to expose the consequences of different actions, while action inference uses inverse dynamics to predict the executed actions during training, keeping the representation sensitive to them. Across seven Meta-World tasks, A$^2$-JEPA raises success on goals beyond expert traj
    
[^119]: CoWM：基于动作一致性世界模型的预算自适应潜在规划

    CoWM: Budget-Adaptive Latent Planning with Action-Coherent World Model

    [https://arxiv.org/abs/2612.28519](https://arxiv.org/abs/2612.28519)

    提出了轻量级动作一致性世界模型CoWM，通过在共享扩散变换器中联合生成动作与预测潜在未来，以并行评估取代昂贵的在线MPC优化，从而实现可适应不同计算预算的高效视觉规划。

    

    基于JEPA的世界模型通过在潜在空间中学习环境动态，已成为一种有前景的视觉规划方法。然而，将预测的动态转化为控制动作通常依赖于计算代价高昂的在线规划，例如模型预测控制（MPC），这限制了其在资源受限平台上的适用性。在本工作中，我们提出了CoWM——一个轻量级的动作一致性世界模型，它通过学习到的动作提议生成与并行的未来评估，取代迭代式的提议分布优化，从而实现预算自适应规划。CoWM在共享的扩散变换器中集成了基于流匹配的动作头和动作条件化的潜在头，通过共享表示以及训练期间的估计动作输入，促进生成的动作与其预测的未来之间的兼容性。为适应不同的计算预算，CoWM引入了一个预……（摘要在此处截断）

    arXiv:2612.28519v1 Announce Type: cross  Abstract: JEPA-based world models have emerged as a promising approach to visual planning by learning environment dynamics in latent space. However, translating predicted dynamics into control actions often relies on computationally expensive online planning, such as Model Predictive Control (MPC), limiting their applicability on resource-constrained platforms. In this work, we propose CoWM, a lightweight action-coherent world model that enables budget-adaptive planning by replacing iterative proposal-distribution optimization with learned action proposal generation and parallel future evaluation. CoWM integrates a flow-matching-based Action Head and an action-conditioned Latent Head within a shared diffusion transformer (DiT), promoting compatibility between generated actions and their predicted futures through shared representations and estimated-action inputs during training. To accommodate varying computational budgets, CoWM introduces a bud
    
[^120]: 何时随机化与时间预测能够帮助精确模型比较？

    When Can Randomization and Time Forecasts Help Exact Model Comparison?

    [https://arxiv.org/abs/2612.28508](https://arxiv.org/abs/2612.28508)

    该论文给出了精确模型比较中随机化与时间预测何时有效的完整判据——当“两购变三购”变化的连续游程有界时一致改进方可实现，并证明MCC与二元宏F1的最坏比率精确为13/7与2，贪心分批策略在实际比较中将请求量从1,747降至591。

    

    两个分类器已经对测试集的每一行给出了预测。我们按顺序购买标签，直到所有补全给出同一个严格的获胜者，或到达终点。每个批次都必须等待其最慢的回复。在最多三个并行作业且隐藏时长无界的情况下，随机化何时能优于事后最优合法服务时间的两倍？方法是对从两次安全购买变为三次这一变化的连续重复次数进行计数。恰好当这些游程长度有界时，一致改进才可能实现。对于二元马修斯相关系数（MCC），最坏情况比率的精确值为13/7；对于二元宏平均F1，则为2。对于MCC，在预测误差的最优鲁棒性下，完美的时长预测无法改进这一比率；而任何正的松弛都允许改进。在精确预测下，阈值策略对每个停止规则都能保证7/4的比率。在13个存档比较中，贪心分批策略在相同标签成本下将1,747个顺序的宏平均F1请求减少到591个。更强的时间保证……（原文摘要在此截断）

    arXiv:2612.28508v1 Announce Type: cross  Abstract: Two classifiers have predicted every row of a test set. We buy labels in order until all completions give the same strict winner or we reach the end. Each batch waits for its slowest reply. With up to three parallel jobs of unbounded hidden duration, when can randomization beat twice the best legal service time in hindsight? Count consecutive repetitions of the change from two safe purchases to three. A uniform improvement is possible exactly when these runs have bounded length. The sharp worst-case ratio is $13/7$ for binary Matthews correlation (MCC) and two for binary macro-F1. For MCC, perfect duration forecasts cannot improve this ratio at optimal robustness to forecast errors. Any positive slack permits improvement. A threshold policy guarantees $7/4$ with exact forecasts for every stopping rule. In 13 archived comparisons, greedy batching reduced 1,747 sequential macro-F1 requests to 591 at the same label cost. Stronger time gua
    
[^121]: 一个预测，多种解释：面向自杀风险检测的话语单元进化多目标证据搜索

    One prediction, many explanations: evolutionary multi-objective evidence search over discourse units for suicide-risk detection

    [https://arxiv.org/abs/2612.28504](https://arxiv.org/abs/2612.28504)

    该论文将自杀风险检测的证据提取创新性地形式化为对基本话语单元的三目标进化搜索（同时最小化证据不足性、不可理解性和证据大小），并利用短帖子的精确帕累托前沿作为基准真值来公平评估各类解释方法。

    

    社交媒体帖子中的自杀风险检测器必须使用能够反映模型实际依赖内容的证据来证明其输出的合理性。大多数解释方法只返回单一固定大小的解释，并且很少在同等成本下与基于搜索的替代方法进行比较。我们将序数四级风险检测器的证据提取问题形式化为对基本话语单元（EDU）的三目标搜索，同时最小化证据不足性、不可理解性和证据大小，并使用多目标进化算法进行求解。话语单元通过注意力掩码被移除，反事实训练则限制了分布外效应。由于帖子较短（中位数为八个EDU），精确帕累托前沿可作为其中83%帖子的基准真值。在150个留出的Reddit帖子上，非支配排序遗传算法II（NSGA-II）和稀疏多目标进化算法SparseEA获得了最高的超体积指标。在枚举能够满足计算预算的情况下，NSGA-

    arXiv:2612.28504v1 Announce Type: new  Abstract: Detectors of suicide risk in social-media posts must justify their output with evidence that reflects what the model uses. Most explanation methods return a single fixed-size explanation and are rarely compared at equal cost with search-based alternatives. We formulate evidence extraction for an ordinal four-level risk detector as tri-objective search over elementary discourse units (EDUs), minimizing insufficiency, incomprehensiveness and size, and solve it with multi-objective evolutionary algorithms. Units are removed through the attention mask, and counterfactual training limits out-of-distribution effects. Because posts are short (median eight EDUs), the exact Pareto front serves as ground truth for 83% of them. On 150 held-out Reddit posts, the non-dominated sorting genetic algorithm II (NSGA-II) and the sparse multi-objective evolutionary algorithm SparseEA obtained the highest hypervolume. Where enumeration fits the budget, NSGA-
    
[^122]: 基于智能手机惯性信号的自监督多尺度学习实现标签高效的驾驶行为评估

    Label-Efficient Driver Behavior Assessment through Self-Supervised Multiscale Learning from Smartphone Inertial Signals

    [https://arxiv.org/abs/2612.28500](https://arxiv.org/abs/2612.28500)

    提出一种两阶段自监督框架，先用 Transformer 预测智能手机惯性信号掩码片段的多尺度小波系数进行预训练，再适配到少量专家评分行程上，从而在极少人工标注下实现驾驶行为评估。

    

    专家对驾驶行为的评估需要上下文审查，而智能手机惯性信号可以在无需行程级评分的情况下大量收集。针对这种标注不平衡的问题，我们提出了一个两阶段学习框架。首先，Transformer 预测被掩码的加速度计和陀螺仪片段的多尺度小波系数；随后丢弃解码器，将编码器适配到专家评分的行程数据上。我们在五种标注预算下比较了冻结特征与全量微调的效果。在一个仅有十个训练标签的合成幅值估计任务中，小波预训练的平均绝对误差为 25.99，而同等更新次数下，从零开始的监督训练为 26.10，原始信号重建为 25.58。相对于从零开始训练的优势方向在不同预算和随机种子下有所变化。我们还设计了驾驶员分离的评估方案，以检验预训练能否减少驾驶行为评估所需的人工评分数量。

    arXiv:2612.28500v1 Announce Type: cross  Abstract: Expert assessment of driving behavior requires contextual review, whereas smartphone inertial signals can be collected without trip-level ratings. We propose a two-stage framework for learning from this imbalance. A Transformer first predicts multiscale wavelet coefficients of masked accelerometer and gyroscope segments. We then discard the decoder and adapt the encoder to expert-rated trips. We compare frozen features and full fine-tuning across five annotation budgets. On a synthetic amplitude estimation task with ten training labels, wavelet pretraining yielded a mean absolute error of 25.99, compared with 26.10 for supervised training from scratch and 25.58 for raw reconstruction under matched update counts. The direction of the advantage over training from scratch varied across budgets and seeds. We specify a driver-disjoint evaluation to test whether pretraining reduces the number of human ratings needed for driving assessment.
    
[^123]: 过滤、学习、锚定：面向递归合成数据的经验证转移放大

    Filter, Learn, Anchor: Verified Transition Amplification for Recursive Synthetic Data

    [https://arxiv.org/abs/2612.28498](https://arxiv.org/abs/2612.28498)

    论文提出“经验证转移放大”这一建设性方法——通过学习转移模型逐步扩展状态并由符号规则引擎认证每一步，在递归合成数据训练中实现1.01的覆盖率保留（远优于仅用减法门控的0.64），同时揭示了对生成器自身输出进行放大时会因时间漂移导致覆盖率骤降至0.37这一验证机制无法察觉的隐蔽失败模式。

    

    当生成器在自己的输出上进行递归训练时，会逐渐失去多样性，而通常的保障手段是减法式的：由验证器丢弃无效样本。我们研究了一种建设性的替代方案——经验证的转移放大：一个学习到的转移模型逐步扩展现有状态，一个符号规则引擎认证每一步操作，新生成的状态随即加入生成器的训练数据。在一项预注册的国际象棋变体黑白棋研究中（7个随机种子，60轮递归训练），对真实局面进行放大使生成器对留出的人类局面保持了完整覆盖（保留率为1.01），不劣于真实数据回放，同时增加了新的经验证状态；而仅使用减法门控的同一生成器保留率仅为0.64。相反，放大生成器自身产生的棋盘则暴露了一种验证无法察觉的失败模式：每一步都精确无误、真实性也得以保持，但随着数据沿着游戏的时间之箭漂移至残局局面，覆盖率却下降至0.37。

    arXiv:2612.28498v1 Announce Type: cross  Abstract: When generators are trained recursively on their own outputs, they lose diversity, and the usual safeguard is subtractive: a verifier discards invalid samples. We study a constructive alternative, verified transition amplification: a learned transition model extends existing states move by move, a symbolic rules engine certifies every step, and the new states join the generator's training data. In a pre-registered Othello study (7 seeds, 60 rounds of recursive training), amplifying real positions preserved the generator's full coverage of held-out human positions (retention 1.01), non-inferior to real-data replay while adding new, verified states; the same generator with subtractive gating alone retained 0.64. Amplifying the generator's own boards instead exposed a failure that verification cannot see: every step was exact and realism held, yet coverage fell to 0.37 as the data drifted along the game's arrow of time into end-game posit
    
[^124]: 多元评分基准（Multivariate ScoringBench）：多元联合分布回归的基准测试

    Multivariate ScoringBench: Benchmarking Multivariate Joint Distributional Regression

    [https://arxiv.org/abs/2612.28489](https://arxiv.org/abs/2612.28489)

    该论文提出了首个针对多元联合分布回归的基准Multivariate ScoringBench，采用能量得分、变异函数得分等多元评分规则捕捉单变量评分规则无法检测的目标间条件依赖关系，并提供封装器将单变量表格基础模型转化为联合分布预测器。

    

    表格基础模型（TFMs），如TabPFN和TabICL，能够提供强大的单变量概率预测。然而，许多应用依赖于多个目标的联合分布：例如两条河流同时发生洪水的风险，或多个资产同时贬值的风险。分别预测每个目标会忽略这种依赖关系。而使用单变量评分规则（如连续排序概率评分CRPS）对每个目标分别评分的基准无法检测到这种依赖关系，因为任何具有正确边际分布的预测都能获得最优的期望评分。我们提出了Multivariate ScoringBench，这是一个基于真实世界多目标表格数据集的基准，每个数据集都经过筛选以确保其目标之间存在条件依赖关系。该基准使用能量得分、变异函数得分和Dawid-Sebastiani得分以及条件CRPS对联合预测进行评分。由于目前没有任何已发布的TFM能够原生预测联合分布，我们提供了两个封装器，可以将任何单变量模型转换为联合分布预测器。

    arXiv:2612.28489v1 Announce Type: cross  Abstract: Tabular foundation models (TFMs) such as TabPFN and TabICL give strong univariate probabilistic predictions. Many applications, however, depend on the joint distribution of several targets: the risk that two rivers flood together, or that several assets lose value at once. Predicting each target separately ignores this dependence. Benchmarks that score each target with a univariate scoring rule, such as the continuous ranked probability score (CRPS), cannot detect it, because any forecast with correct marginals attains the optimal expected score.   We introduce Multivariate ScoringBench, a benchmark of real-world multi-target tabular datasets, each screened for conditional dependence between its targets. It scores joint forecasts with the Energy, Variogram, and Dawid-Sebastiani Scores and the conditional CRPS. No released TFM natively predicts a joint distribution, so we provide two wrappers that turn any univariate model into a joint 
    
[^125]: DUET：面向深度图聚类的双轴视图差异化方法

    DUET: Dual-Axis View Differentiation for Deep Graph Clustering (Full Paper)

    [https://arxiv.org/abs/2612.28483](https://arxiv.org/abs/2612.28483)

    提出DUET双轴对比图聚类方法，通过沿属性和拓扑两个轴差异化视图以避免视图同质化问题，并揭示了聚类引导监督并非总是有益的“极性延迟现象”（PLP）。

    

    对比学习已成为一种重要的深度图聚类范式，其通过对齐增广视图来学习聚类友好的表示。尽管取得了成功，现有方法仍存在两个局限性。首先，它们的视图通常仅沿单一轴（属性或拓扑）进行差异化，这可能产生由相似低通信号主导的同质视图。这种同质化会削弱边界级别的判别能力，并限制对远程聚类成员关系的发现。其次，聚类引导的监督通常被视为有益的辅助目标。然而，我们的实证研究表明，这一假设并非普遍成立：相同的聚类引导损失在某些数据集上可将准确率提升高达1.53%，但在其他数据集上却会使其降低多达6.36%，我们将这种行为称为极性延迟现象。为解决这些问题，我们提出了DUET，一种双轴对比图聚类方法（摘要在此处被截断）。

    arXiv:2612.28483v1 Announce Type: new  Abstract: Contrastive learning has become a prominent deep graph clustering paradigm by aligning augmented views to learn cluster-friendly representations. Despite their success, existing methods still suffer from two limitations. First, their views are usually differentiated along a single axis, either attributes or topology, which may produce homogeneous views dominated by similar low-pass signals. Such homogenization can weaken boundary-level discrimination and restrict the discovery of long-range cluster membership. Second, cluster-guided supervision is often treated as a beneficial auxiliary objective. However, our empirical study shows that this assumption does not hold uniformly: the same cluster-guided loss improves accuracy by up to 1.53% on some datasets but degrades it by as much as 6.36% on others, a behavior we call the Polarity Latency Phenomenon (PLP). To address these issues, we propose DUET, a dual-axis contrastive graph clusterin
    
[^126]: 一次合并，然后蒸馏：重新思考多教师在线策略蒸馏中何时使用专家权重

    Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation

    [https://arxiv.org/abs/2612.28478](https://arxiv.org/abs/2612.28478)

    提出Merge-Guided MOPD方法，将专家权重仅合并一次用于初始化学生模型并作为在线参考，解决了多教师在线策略蒸馏中收敛缓慢和专家性能恢复不完全的双重挑战。

    

    多教师在线策略蒸馏（MOPD）整合多个领域专家的能力，构建一个能够跨这些领域执行任务的单一模型。然而，现有的MOPD方法面临双重挑战：从监督微调（SFT）模型出发收敛缓慢，以及专家性能恢复不完全。在本文中，我们重新思考了何时在MOPD中使用专家权重，发现一个强力的初始合并能够让普通的MOPD在训练早期就超越完全训练的基线。然而，当合并模型达到或超过其教师模型时，这种强初始化带来了一个新挑战：直接模仿即使在有效响应上也可能分配负优势，从而侵蚀已有的强项。基于这一重新思考，我们提出了Merge-Guided MOPD（合并引导的MOPD），该方法从合并模型初始化学生模型，并将该合并模型复用为在线参考，使学生模型既能学习自己落后的地方，又能保留现有的优势。

    arXiv:2612.28478v1 Announce Type: new  Abstract: Multi-teacher on-policy distillation (MOPD) consolidates the capabilities of multiple domain experts to build a single model that can perform tasks across these domains. However, existing MOPD methods face the twin challenges of slow convergence from a supervised fine-tuning (SFT) model and incomplete recovery of expert performance. In this paper, we rethink when to use expert weights in MOPD and find that a strong initial merge lets ordinary MOPD outperform fully trained baselines early in training. Yet this strong initialization exposes a new challenge when the merged model matches or exceeds its teacher, because direct imitation can assign negative advantages even in valid responses and erode those strengths. Based on this rethinking, we propose Merge-Guided MOPD, which initializes the student from the merge and reuses that merge as an online reference so that the student learns where it lags while retaining existing strengths. Specif
    
[^127]: 路由二进制读出下缺失标签的代价

    The Price of Missing Labels under Routed Binary Readout

    [https://arxiv.org/abs/2612.28473](https://arxiv.org/abs/2612.28473)

    该论文研究了路由二进制读出系统中缺失标签的代价，证明了路由权重与列均值之比存在临界阈值七：低于七时存在统一标签预算，等于七时首个比特可能需要线性次数的购买，高于七时即使免费标签也无法合成所需比特。

    

    我们研究一个具有两个相等层、制备概率分别为 $3/4$ 和 $1/4$ 以及公开路由概率的有限总体。二进制探测器可以分别校准，其错误率至多为 $1/8$。标签可以重复使用。我们在每个承诺世界中以至多 $1/20$ 的错误率，检验期望准确率至少为 $94/128$ 与准确率至多为 $92/128$ 两种情形。一个行条件使我们能够在至多一次测量和有界次数的标签抽取下，合成一个偏差能同时保持两个封闭决策区域的比特。假设每个探测器从两个层接收相等的质量。对于这一类情形，每个路由权重与其列均值之比的最坏情况阈值为七。低于七时存在统一的标签预算；在七时，从空缓存出发合成第一个比特在期望意义上可能需要线性次数的购买；高于七时，某些设计即使拥有免费标签也无法实现这样的比特。在不超过七的范围内，一个计算机辅助的标量引理识别出（摘要在此处截断）……

    arXiv:2612.28473v1 Announce Type: cross  Abstract: We study a finite population with two equal strata, preparation probabilities $3/4$ and $1/4$, and public routing probabilities. Binary detectors can be calibrated separately and have error rates at most $1/8$. Labels can be reused. We test expected accuracy at least $94/128$ against accuracy at most $92/128$, with error at most $1/20$ in each promised world. A row condition lets us synthesize a bit whose bias preserves both closed decision regions using at most one measurement and a bounded number of label draws. Suppose each detector receives equal mass from both strata. For this class the worst-case threshold on the ratio of each routing weight to its column mean is seven. Below seven a uniform budget exists. At seven the first bit can require linearly many purchases in expectation from an empty cache. Above seven some designs preclude such a bit even with free labels. Up to and including seven a computer-assisted scalar lemma ident
    
[^128]: 使用深度核学习对自动驾驶车辆的车速进行概率估计

    Probabilistic Estimation of Vehicle Speed for Autonomous Vehicles using Deep Kernel Learning

    [https://arxiv.org/abs/2612.28453](https://arxiv.org/abs/2612.28453)

    本文提出了一种基于深度核学习（将高斯过程回归与深度神经网络相结合）的概率性车速估计方法，可在自动驾驶交通仿真场景中有效估算车辆速度。

    

    自动驾驶车辆（AV）的感知系统在实现不同级别的自动驾驶以及解读复杂交通环境信息方面发挥着至关重要的作用，而固有的不确定性始终是一个持续存在的因素。虽然某些环境特征可以通过特定传感器直接测量，但准确测量移动车辆的速度仍然是一项重大挑战。为此，本文展示了如何利用强大的非参数方法——高斯过程回归，并结合一种借助深度神经网络的方法——即深度核学习，利用仿真中其他被认为在现实场景中可行的现有数据来估计车辆速度。该方法在一个单环形交通仿真中进行了实验评估，仿真中一辆自动驾驶车辆（AV）与多辆人类驾驶车辆（HDV）共同行驶。研究表明，该方法……（原文摘要在此处截断）

    arXiv:2612.28453v1 Announce Type: new  Abstract: Perception systems of autonomous vehicles (AVs) play a crucial role in achieving different levels of autonomy and interpreting information from complex traffic environments. The inherent uncertainties are a persistent factor. While some environmental features can be directly measured by certain sensors, measuring accurately the velocity of moving vehicles presents a substantial challenge. To this end, this paper demonstrates the utilisation of a powerful non-parametric method, Gaussian process regression, in combination with a method that leverages deep neural networks, known as Deep Kernel Learning (DKL), to estimate the vehicle speed using other existing data in the simulation that are considered feasible in real-world scenarios.   The methodology is experimentally evaluated in a single ring-shaped traffic simulation where an autonomous vehicle (AV) drives together with human-driven vehicles (HDVs). The study reveals that the approach 
    
[^129]: 神经网络最大更新极限的算子表示与紧集上具有一致误差界的逐路径连续耦合

    Operator representations of maximal-update limits for neural networks and pathwise continuous couplings with uniform error bounds on compacta

    [https://arxiv.org/abs/2612.28452](https://arxiv.org/abs/2612.28452)

    该论文通过为隐藏边每个方向构造独立高斯映射与传输算子，建立了μP参数化下神经网络无限宽度激活场的算子表示，并证明了在整个输入域上具有C^1/连续路径且在紧集上误差一致有界的有限宽度耦合。

    

    我们构建了在最大更新参数化（μP）下训练的神经网络在整个输入域上的无限宽度激活场，并证明了在紧输入集上具有一致误差的有限宽度耦合。所考虑的网络采用高斯初始化和固定的有限有向无环架构。极限激活在所有输入和训练步骤上的联合律可按隐藏顶点进行因子分解。前向场存在一个在输入上具有 C^1 路径的版本，后向场则存在一个在输入上连续且对后向信号为线性的版本。该构造为隐藏边的每个方向分配一个独立的等距正规高斯映射；在每个方向上，初始传输算子是其高斯映射与反方向映射的缩放伴随算子之和，其中伴随算子用于解释在后向传播过程中复用同一权重矩阵所引起的依赖性。

    arXiv:2612.28452v1 Announce Type: new  Abstract: We construct the infinite-width activation fields of neural networks trained under the maximal-update parametrization ($\mu P$) on the entire input domain, and prove a finite-width coupling that is uniform on compact input sets. The considered networks have Gaussian initialization and a fixed finite directed acyclic architecture. The joint law of the limiting activations across all inputs and training steps factors over the hidden vertices. The forward fields admit a version with $C^1$ paths in the input. The backward fields admit a version that is continuous in the input and linear in the backward signal.   The construction assigns an independent isonormal Gaussian map to each orientation of a hidden edge. In each direction, the initial transport operator is the sum of its Gaussian map and the scaled adjoint of the reverse-direction map. The adjoint accounts for the dependence caused by reusing the same weight matrix in the backward pro
    
[^130]: 求和之前先核验统计量：一种面向单轮联邦岭分类的统计感知故障检查

    Checking the Statistics Before the Sum: A Statistics-Aware Fault Check for One-Shot Federated Ridge Classification

    [https://arxiv.org/abs/2612.28445](https://arxiv.org/abs/2612.28445)

    本文提出一种统计感知的故障检查机制，在单轮联邦岭分类的统计量求和之前，通过矩阵可行性检验、与其他客户端统计量的相似性比较以及联合一致性校验，对客户端进行满权重保留、降权或附带原因的拒绝，从而在没有后续训练轮次的情况下防御故障客户端的破坏。

    

    MiniFed2RC 通过一步完成联邦时间序列分类器的训练：每个客户端发送岭回归充分统计量，服务器只需将它们相加。对于约定的特征，这一求和是精确的，但一个故障客户端可以缩放其矩阵、翻转其标签，或发送任何有界特征都无法产生的 Gram 矩阵，而且没有后续轮次可以消除这种损害。本文在求和之前加入了一个统计感知检查。该方法首先判断这些矩阵是否可能存在，利用有界 MiniRocket 特征的可行性条件（包括半正定性）进行检验；然后判断这些统计量是否与其他客户端的统计量相似，将类条件特征均值和 Gram 矩阵的非对角相关性同鲁棒中位数进行比较。一个联合层还通过 Schur 可行性和类计数约束来检查两个矩阵是否相互匹配。客户端可以被保持满权重、被降权，或以记录在案的原因被拒绝……

    arXiv:2612.28445v1 Announce Type: new  Abstract: MiniFed2RC trains a federated time series classifier in one step: every client sends ridge sufficient statistics, and the server simply adds them up. That sum is exact for the agreed features, but a faulty client can scale its matrices, flip its labels, or send a Gram matrix that no bounded features could produce, and there is no later round to wash the damage out.   This paper puts a statistics-aware check in front of the sum. It first asks whether the matrices could exist, using feasibility conditions for bounded MiniRocket features, including positive semidefiniteness. It then asks whether they resemble the other clients' statistics, comparing class-conditional feature means and off-diagonal Gram correlations against robust medians. A joint layer also checks that the two matrices fit together through Schur feasibility and the class-count bound. Clients are kept at full weight, downweighted, or rejected with a recorded reason, without 
    
[^131]: 从任意一阶历史信息中获得最优加速

    Optimal Acceleration from Arbitrary First-Order Histories

    [https://arxiv.org/abs/2612.28443](https://arxiv.org/abs/2612.28443)

    该论文提出用单一二阶锥规划从任意一阶历史信息（精确函数值与梯度）中计算历史参数并初始化加速方法，证明了当未探索维度超过剩余oracle调用次数时该最坏情况界不可改进，从而为外部获取的优化记录建立了等预算最优基准。

    

    我们研究光滑凸函数最小化问题，利用在选择延续方法之前收集的有限条精确函数值与梯度历史信息。对于任意给定的后续oracle调用次数，我们用历史参数来界定归一化目标间隙。通过求解一个单一的二阶锥规划即可计算该参数，并据此初始化一种在每个维度都能达到该界的加速方法。当未探索维度的数量超过剩余oracle调用次数时，即使查询和最终输出不受限制，任何确定性方法都无法改进这一最坏情况界。对于每个优化步数，该维度阈值在所有可行历史集合上都是紧的。在相同条件下，我们确定了确定性方法利用剩余调用次数所能保证的最大历史参数，这为外部获取的优化记录提供了等预算基准。两个各自增益任意小的记录可以……

    arXiv:2612.28443v1 Announce Type: new  Abstract: We study smooth convex minimization from a finite history of exact function values and gradients collected before the continuation method is chosen. For any prescribed number of further oracle calls, we bound the normalized objective gap in terms of a history parameter. A single second-order cone program computes this parameter and initializes an accelerated method that attains the bound in every dimension. When the number of unexplored dimensions exceeds the number of remaining oracle calls, no deterministic method can improve this worst-case bound, even with unrestricted queries and final outputs. For each horizon, this dimension threshold is sharp over feasible histories. Under the same condition, we determine the largest history parameter that a deterministic method can guarantee with the remaining calls. This gives an equal-budget benchmark for externally acquired records. Two records with arbitrarily small individual gains can have
    
[^132]: 配电网上数据中心普遍未充分利用其接入容量

    Data centres on the distribution grid underuse their connection capacity

    [https://arxiv.org/abs/2612.28439](https://arxiv.org/abs/2612.28439)

    通过分析英格兰76个数据中心三年的逐小时用电数据，研究发现数据中心平均峰值仅为合同接入容量的41%、实际用电不足四分之一，且需求高度可预测，提示电网规划者应充分利用这些闲置容量并采用非固定接入协议。

    

    数据中心是日益增长的电力需求来源，但其设施层面的运行实证证据却很稀缺。本文分析了英格兰某配电网上76个共享托管和专属企业数据中心三年（2023–2025年）的逐小时利用率数据。我们发现接入容量被系统性地低度利用：平均而言，数据中心的峰值负荷仅为合同容量的41%，实际用电量不足其四分之一。用电需求平稳，遵循工作时间规律，并在炎热天气时上升，与制冷需求相符。该需求还具备可预测性：我们提出的模型通过学习各站点特定的向量表示，相比持续性基线将次日预测误差降低了28%。用电高峰较为罕见（仅占全部小时数的2%），且集中在少数几个站点。随着越来越多的数据中心排队等待并网，规划者应将这部分大量未被使用的容量纳入考量，并倾向于采用非固定接入协议。

    arXiv:2612.28439v1 Announce Type: cross  Abstract: Data centres are a growing source of electricity demand, yet empirical evidence on their facility-level operation is scarce. Here we analyse three years (2023-2025) of hourly utilisation data for 76 co-located and enterprise data centres connected to a distribution network in England. We find that connection capacity is systematically underutilised: on average, data centres peak at 41% of their contracted capacity and use less than a quarter of it. Demand is flat, follows business hours and increases on hot days, consistent with cooling demand. It is also predictable: our proposed model, which learns site-specific vector representations, reduces next-day forecast error by 28% relative to a persistence baseline. Demand peaks are rare (2% of hours) and concentrated in a few sites. As more data centres queue for grid connection, planners should account for this largely unused capacity and favour non-firm connection agreements.
    
[^133]: GFM-UIB：基于信息瓶颈的图基础模型遗忘学习方法

    GFM-UIB: Unlearning for Graph Foundation Models via Information Bottleneck

    [https://arxiv.org/abs/2612.28435](https://arxiv.org/abs/2612.28435)

    提出GFM-UIB框架，利用遗忘信息瓶颈目标最小化被删数据与模型表示间的互信息以实现可证明的遗忘，同时保留图基础模型在保留集上的效用。

    

    尽管图基础模型近来取得了显著进展，但其缺乏遗忘能力，限制了在隐私敏感应用中的部署。信息瓶颈天然适用于遗忘学习：将与遗忘集相关的特定信息视为无关信息加以抑制，同时保留与保留集相关的信息。受此启发，我们提出了GFM-UIB，一个通过信息瓶颈实现图基础模型遗忘学习的框架。我们提出了一个遗忘信息瓶颈目标，用于刻画遗忘与效用保留之间的权衡。为了形式化遗忘，GFM-UIB最小化被删除数据与模型表示之间的互信息，并构建了一个对比代理目标来可证明地控制该互信息，从而为减少残留信息泄露提供保证。为了保留效用，我们保留互信息

    arXiv:2612.28435v1 Announce Type: new  Abstract: While Graph Foundation Models (GFMs) have achieved notable progress recently, their lack of forgetting capabilities restricts deployment in privacy-sensitive applications. Information Bottleneck (IB) is naturally suited to unlearning: suppressing information specific to the forget set as irrelevant while preserving information relevant to the retain set. Motivated by this, we propose GFM-UIB, a framework for Graph Foundation Model Unlearning via Information Bottleneck. We propose an unlearning information bottleneck objective, which characterizes the trade-off between forgetting and utility preservation. To formalize forgetting, GFM-UIB minimizes the mutual information between the deleted data and the model representations, and constructs a contrastive proxy objective to provably control this mutual information, thereby providing a guarantee for reducing residual information leakage. To preserve utility, we retain the mutual information 
    
[^134]: 控制生成式采样以减少多臂老虎机中的早期视界遗憾

    Controlling Generative Sampling to Reduce Early-Horizon Regret in Bandits

    [https://arxiv.org/abs/2612.28430](https://arxiv.org/abs/2612.28430)

    提出了ARC-GO策略，通过在线反馈自适应控制生成式采样的区域，在全局探索与已观察奖励区域的定向生成之间取得平衡，有效降低了大离散动作空间多臂老虎机问题的早期累积遗憾。

    

    当离散动作空间过大而无法在查询预算内进行枚举时，学习到的生成器可以从一小部分已评估的示例中提出新的动作。然而，在整个空间上运行的生成器可能会把查询浪费在糟糕的提议上。我们提出了ARC-GO（Adaptive Region Control for Generative sampling with Online feedback，基于在线反馈的生成采样自适应区域控制），这是一种决定在何处进行生成的策略。它将整个空间与先前观察到的有奖励动作周围的区域进行比较，并根据观察到的奖励以及基于计数的对不完美生成的容忍度对每个区域进行评分。一个共享的奖励加权模型在相互重叠的区域间进行学习，而持续的新颖探索使策略能够在其他区域发现有前景的动作。我们使用离散流匹配和离散扩散实现了该策略。在LatentCode、MovieLens列表和TFBind8上基于确定性奖励的暖启动模拟实验中，ARC-GO降低了…

    arXiv:2612.28430v1 Announce Type: new  Abstract: When a discrete action space is too large to enumerate within the query budget, a learned generator can propose new actions from a small collection of evaluated examples. A generator operating over the full space, however, can spend queries on poor proposals. We introduce ARC-GO (Adaptive Region Control for Generative sampling with Online feedback), a policy that decides where to generate. It compares the full space with regions around previously observed rewarding actions, scoring each region by its observed rewards and a count-based allowance for imperfect generation. A shared reward-weighted model learns across overlapping regions, and fresh exploration keeps the policy able to discover promising actions elsewhere. We implement the policy with discrete flow matching and discrete diffusion. In warm-start simulations with deterministic rewards on LatentCode, MovieLens slates, and TFBind8, ARC-GO reduces mean cumulative regret at the fin
    
[^135]: 面向鲁棒自动驾驶的自博弈中反事实价值引导对抗训练

    Counterfactual Value-Guided Adversarial Training in Self-Play for Robust Autonomous Driving

    [https://arxiv.org/abs/2612.28405](https://arxiv.org/abs/2612.28405)

    提出CoVa方法，通过奖励对抗对手造成主角预测回报的归因下降（而非实际碰撞）来引导对抗训练，从而在自博弈中学习到既不过度合作也不过度保守的鲁棒自动驾驶策略。

    

    在自博弈中训练的驾驶策略可能会收敛到依赖于过度合作模式的行为，导致其在真实世界测试中失败，因为在真实环境中周围智能体是不可控的，且运动方式有所不同。我们表明，在舒适度约束的动力学条件下，这种效应更加突出，因为该约束排除了不可行的短期规避机动。对抗训练提供了一种直接的缓解手段，但因主角的失败而奖励对手会鼓励过于激进的行为，例如轻易发生碰撞，这会使主角变得过于保守。我们提出了反事实价值引导对抗训练，该方法根据主角预测回报的归因下降来奖励共同训练的驾驶对手，同时对对手造成实际碰撞进行惩罚。我们通过仅从主角的观测中屏蔽对手并比较评论家更新前后的值来获得可归因的学习信号。

    arXiv:2612.28405v1 Announce Type: new  Abstract: Driving policies trained in self-play can converge to behaviors that rely on overly cooperative patterns, causing them to fail in real-world testing, where surrounding agents are not controllable and move differently. We show that this effect is even more accentuated under comfort-constrained dynamics, as it rules out infeasible short-term evasive maneuvers. Adversarial training offers a direct mitigation, but rewarding an opponent for the protagonist's failures encourages overly aggressive behaviors, such as trivial crashing, which makes the protagonist overly conservative. We introduce Counterfactual Value-Guided Adversarial Training (CoVa), which rewards a co-trained driving adversary for the attributed drop in the protagonist's predicted return, while penalizing the adversary for actual collisions. We obtain an attributable learning signal by masking only the adversary from the protagonist's observation and comparing the critic's pre
    
[^136]: MARINER：测量与建模多轮数据混合中的重复危害

    MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing

    [https://arxiv.org/abs/2612.28402](https://arxiv.org/abs/2612.28402)

    提出MARINER数据混合模型，将重复数据的影响分解为趋于饱和的收益与随重复增长的危害，从而能够捕捉多轮训练中任务损失先降后升的非单调效应。

    

    预训练语言模型需要选择数据混合方案：一组决定在每个数据源上训练多少的权重。相对于其自然比例上调小型高质量数据源的权重通常是有益的，但过度上调会导致重复，使模型过拟合。基于回归的数据混合方法在不同混合方案上训练小型代理模型，拟合一个根据混合权重预测损失的数据混合模型，并推荐预测损失最低的混合方案用于全规模训练。常见的参数化模型（如对数线性模型）所预测的损失随某个数据源权重的增加而单调变化，因此无法表示那种先下降后上升的任务损失。我们提出MARINER来捕捉这一效应，将每个数据源对损失的贡献建模为一个趋于平稳的收益和一个随重复而增长的危害。我们将MARINER拟合到小型代理运行……

    arXiv:2612.28402v1 Announce Type: cross  Abstract: Pretraining a language model requires choosing a data mixture: a set of weights that determine how much to train on each of many sources. Upweighting small, high-quality sources relative to their natural proportions is often beneficial, but excessive upweighting results in repetition that makes the model overfit. Regression-based data mixing trains small proxy runs on different mixtures, fits a data-mixing model that predicts loss from the mixture weights, and proposes the mixture with the lowest predicted loss to use for the full-scale run. Common parametric models, such as log-linear ones, predict a loss that changes monotonically as the weight on a source increases, so they cannot represent a task loss that first falls and then rises. We introduce MARINER to capture this effect, modeling each source's contribution to the loss as a benefit that levels off and a harm that grows with repetition. We fit MARINER to small proxy runs train
    
[^137]: 面向协作多无人机边缘推理的能量校准任务导向通信

    Energy-Calibrated Task-Oriented Communication for Cooperative Multi-UAV Edge Inference

    [https://arxiv.org/abs/2612.28386](https://arxiv.org/abs/2612.28386)

    提出ECSC-MUAV框架，通过能量校准模块在共享特征空间中实现语义对齐，从而在低信噪比和受限带宽条件下提升多无人机系统协作边缘推理的可靠性。

    

    多无人机系统已成为无线网络中协作感知与实时边缘智能的关键平台。然而，在受限带宽和含噪无线信道条件下实现可靠的边缘推理仍然是一个根本性挑战。现有方法要么传输冗余的多视角特征，要么依赖特定任务的优化目标，这可能损害语义一致性，尤其是在低信噪比（SNR）条件下。为解决这些局限性，我们提出了一种面向多无人机系统的能量校准语义通信框架，称为ECSC-MUAV，它在学习的特征空间中强制实现语义对齐。具体而言，特征提取器将观测映射到共享表示空间，随后由轻量级编码器生成紧凑的传输特征。为减轻信道引起的失真，我们引入了基于能量的校准模块EnergyNet，该模块……

    arXiv:2612.28386v1 Announce Type: cross  Abstract: Multi-UAV systems have emerged as key platforms for cooperative sensing and real-time edge intelligence in wireless networks. However, achieving reliable edge inference over constrained bandwidth and noisy wireless channels remains a fundamental challenge. Existing methods either transmit redundant multi-view features or rely on task-specific optimization objectives, which can compromise semantic consistency, particularly under low signal-to-noise ratio (SNR) conditions. To address these limitations, we propose an energy-calibrated semantic communication framework for multi-UAV systems, termed ECSC-MUAV, which enforces semantic alignment in the learned feature space. Specifically, a feature extractor maps observations into a shared representation space, followed by a lightweight encoder generating compact transmission features. To mitigate channel-induced distortions, we introduce an energy-based calibration module, EnergyNet, that mod
    
[^138]: 跨采集天的小型无人机人脸识别基准

    A Benchmark for Compact Aerial Face Recognition Across Acquisition Days

    [https://arxiv.org/abs/2612.28378](https://arxiv.org/abs/2612.28378)

    该论文提出了一个跨采集天的小型无人机人脸识别基准，在P-DESTRE上以固定的训练、校准和测试集评估了约25万参数的小型模型（ZACH-Linear和MobileFaceNet）的跨天人脸识别性能，并验证了识别阈值向DroneFace数据集的迁移效果。

    

    我们研究了小型模型在识别由无人机于不同日期录制的人脸方面的表现。我们在P-DESTRE数据集上引入了一个包含固定训练集、校准集和测试集的基准，并评估了验证阈值向DroneFace数据集的迁移能力。我们将ZACH-ViT及其几何扩展版本hZACH-ViT与紧凑的多实例学习模型以及为人脸识别开发的模型进行了比较。我们在相同的航拍人脸裁剪图像上训练了最初为低数据量医学成像开发的ZACH-Linear，以及一个缩放版的MobileFaceNet。这两个模型各拥有约25万个参数，在P-DESTRE上取得了相近的跨天平均Rank-1识别率（分别为2.38%和2.26%，而均匀随机排序仅为1.25%）。当注册图像和探针图像来自同一天的不同录像时，两个模型的Rank-1率均保持在4%以下。在校准目标为1%错误匹配率（FMR）的情况下，对已发布的Edg……（原文摘要在此处截断）

    arXiv:2612.28378v1 Announce Type: cross  Abstract: We investigate how well compact models recognize faces recorded from unmanned aerial vehicles on different days. We introduce a benchmark with fixed training, calibration, and test sets on P-DESTRE and evaluate the transfer of verification thresholds to DroneFace. We compare ZACH-ViT and its geometric extension, hZACH-ViT, with compact multiple-instance learning models and models developed for face recognition. We trained ZACH-Linear, originally developed for low-data medical imaging, and a scaled MobileFaceNet on the same aerial face crops. With approximately 0.25 million parameters each, the two models achieved similar mean cross-day Rank-1 rates on P-DESTRE (2.38% and 2.26%, respectively, compared with 1.25% for uniform random ranking). Both models remained below 4% Rank-1 when enrollment and probe images came from separate recordings on the same day. At a calibration target of 1% false match rate (FMR), fine-tuning the released Edg
    
[^139]: AdaWhiten：面向低秩MoE压缩的自适应因子选择方法

    AdaWhiten: Adaptive Factor Selection for Low-Rank MoE Compression

    [https://arxiv.org/abs/2612.28368](https://arxiv.org/abs/2612.28368)

    提出免训练插件AdaWhiten，通过估计教师-学生KL散度变化，在低秩MoE压缩中自适应选择白化或未白化因子，在不增加参数预算的前提下提升压缩后模型的性能。

    

    混合专家语言模型需要大量内存来存储所有专家权重。最近的方法使用截断奇异值分解（SVD）将专家权重近似为较小矩阵的乘积，以减少内存占用，并统一应用白化来降低校准激活上的重构误差。然而，白化带来的收益因专家投影而异，且较低的局部重构误差并不一定能转化为更好的模型性能。我们提出ADAWHITEN，这是一个免训练的插件，能够在现有低秩MoE压缩方法中自适应地在未白化和白化因子之间进行选择，同时保持原有的参数预算、因子共享结构和推理结构。该方法利用局部重新计算的专家输出、缓存的KL梯度以及Fisher近似来估计教师到学生KL散度的变化。所得分数用于指导候选筛选和联合选择。

    arXiv:2612.28368v1 Announce Type: new  Abstract: Mixture-of-Experts (MoE) language models require substantial memory to store all expert weights. Recent methods reduce this footprint using truncated singular value decomposition (SVD) to approximate expert weights as products of smaller matrices, uniformly applying whitening to reduce reconstruction error on calibration activations. However, the benefits of whitening vary across expert projections, and lower local reconstruction error does not necessarily translate into better model performance. We introduce ADAWHITEN, a training free plug-in that adaptively selects between unwhitened and whitened factors for existing low rank MoE compression methods, preserving their parameter budgets, factor-sharing structures, and inference structures. It estimates changes in teacher-to-student KL using locally recomputed expert outputs, cached KL gradients, and a Fisher approximation. The resulting scores guide candidate screening and joint selectio
    
[^140]: 对Bilge土耳其语优先开源模型的独立单协议评估

    An Independent Single-Protocol Evaluation of the Bilge Turkish-First Open Models

    [https://arxiv.org/abs/2612.28365](https://arxiv.org/abs/2612.28365)

    本文以独立且统一的评测协议对Bilge土耳其语优先开源模型进行了系统评估，结果表明其9B基座模型在土耳其语语法和常识基准上表现领先，且土耳其语分词效率显著优于同类开放模型。

    

    Bilge是由土耳其科学技术研究理事会（TÜBİTAK）下属信息学与信息安全研究中心BİLGEM于2026年12月发布的一系列以土耳其语为优先的开源权重模型。我们在统一协议下对其三个可下载模型——90亿参数的基座模型、270亿参数的翻译模型和13亿参数的嵌入模型——与其他开放模型进行了对比评估。基座模型在13个土耳其语基准和7个英语基准上与六个同类模型进行比较（每个模型72,901道题目），采用完全相同的提示词、32位精度评分以及经过多重比较校正的配对检验。Bilge-9B-base在基于整句概率的土耳其语语法最小对立对测试中取得了最高准确率（95.4%），在四个常识与文本补全数据集上排名第一或第二（其中两个数据集由其发布方自行准备），并且每个土耳其语单词仅需1.41个token，而对比模型则需要2.15至2.54个。在土耳其语（原文摘要在此处被截断）……

    arXiv:2612.28365v1 Announce Type: new  Abstract: Bilge is a family of open-weight Turkish-first models released in December 2026 by B\.ILGEM, the informatics and information security research centre of the Scientific and Technological Research Council of T\"urkiye. We evaluate its three downloadable models, a 9-billion-parameter base model, a 27-billion-parameter translation model and a 1.3-billion-parameter embedding model, against open peers under one protocol. The base model is compared with six peers on 13 Turkish and 7 English benchmarks (72,901 questions per model) with identical prompts, 32-bit scoring and paired tests corrected for multiple comparisons. Bilge-9B-base has the highest accuracy on Turkish grammatical minimal pairs by total sentence probability (95.4%), ranks first or second on four commonsense and completion sets, two of them prepared by its publisher, and needs 1.41 tokens per Turkish word against 2.15 to 2.54 for its peers. It ranks fourth of seven on the Turkis
    
[^141]: 面向在线学习安全控制的微分包含鲁棒控制障碍函数

    Differential-Inclusion-Robust Control Barrier Functions for Safe Control with On-the-Fly Learning

    [https://arxiv.org/abs/2612.28358](https://arxiv.org/abs/2612.28358)

    该论文提出微分包含鲁棒控制障碍函数（DIR-CBF），在系统动力学未知、仅知Lipschitz常数局部界的条件下，通过在线学习的区间值微分包含构建安全滤波器，为非线性控制仿射系统提供随数据积累不断改进的安全性保证。

    

    安全地操作系统需要了解其动力学，然而学习其动力学又需要操作系统本身，这形成了一个循环难题。我们考虑一类非线性控制仿射系统的安全性问题，其漂移项和输入向量场除Lipschitz常数的局部界之外均未知，且信息仅沿当前轨迹在线（on-the-fly）收集。我们提出了微分包含鲁棒控制障碍函数（DIR-CBF），它对一个区间值微分包含中的每一个向量场都施加障碍条件。作为标称控制器的安全滤波器，DIR-CBF产生一个二次规划问题，该规划仅在微分包含确定了某一输入对障碍函数影响的符号时才依赖于该输入，并且当各输入被独立加权时存在显式解。该微分包含通过现有的区间算术算法进行学习，并被保证包含真实动力学。由于该包含只能随数据增加而收缩，安全性保证会随学习过程不断改进（原文摘要在此处截断）。

    arXiv:2612.28358v1 Announce Type: cross  Abstract: Operating a system safely requires knowing its dynamics, yet learning its dynamics requires operating it. We consider the safety of nonlinear control-affine systems whose drift and input vector fields are unknown except for local bounds on their Lipschitz constants, with information gathered only along the current trajectory, i.e., on the fly. We introduce differential-inclusion-robust control barrier functions (DIR-CBFs), which impose the barrier condition for every vector field in an interval-valued differential inclusion. As a safety filter for a nominal controller, a DIR-CBF yields a quadratic program that relies on each input only while the inclusion fixes the sign of its effect on the barrier, and that admits an explicit solution when the inputs are weighted independently. The inclusion is learned by an existing interval-arithmetic algorithm and is guaranteed to contain the true dynamics. Since the inclusion can only shrink as da
    
[^142]: PeekTok：面向高分辨率Transformer的编码器前嵌套标记化方法

    PeekTok: Pre-Encoder Nested Tokenization for High-Resolution Transformers

    [https://arxiv.org/abs/2612.28346](https://arxiv.org/abs/2612.28346)

    PeekTok提出一种编码器前嵌套分词方法，通过无参数规则将细瓦片逐标记叠加到保留的粗父块上，避免了四叉树的空兄弟开销，突破高分辨率Transformer的预填充速度与内存瓶颈，在2D-3D中容纳3至7倍更多的稀疏目标。

    

    均匀的图像块网格使高分辨率Transformer陷入预填充速度和内存瓶颈。现有的标记缩减方法要么剪枝太晚（先运行密集层、阻碍批处理、丢失多轮上下文），要么切分过于盲目（模糊小目标、追逐纹理或运行顺序裁剪）。我们提出PeekTok，一种编码器前的嵌套分词器，将“看哪里”与“如何分配标记”解耦，将混合尺度的方形瓦片打包进静态批次。该方法避免了标准四叉树的空兄弟开销：一条无参数规则将细粒度瓦片逐个标记地叠加到被保留的粗粒度父块上而不重复计数，并退役被覆盖的父块，从而在2D-3D任务中容纳3至7倍更多的稀疏目标，同时在原生像素间距处停止细分，并在解析的对比度-噪声定律下退化为均匀网格。尺度对齐的旋转位置编码保证了与冻结的2D视觉语言模型（VLM）的兼容性。在冻结模型上由0.53M参数的头引导（摘要在此处截断）。

    arXiv:2612.28346v1 Announce Type: cross  Abstract: Uniform patch grids drive high-resolution Transformers into prefill speed and memory walls. Existing token reducers either prune too late (running dense layers first, stalling batching, and dropping multi-turn context) or split too blind (blurring small targets, chasing texture, or running sequential crops). We introduce PeekTok, a pre-encoder nested tokenizer that separates where to look from how to spend tokens, packing mixed-scale square tiles into static batches. Avoiding the empty-sibling tax of standard quadtrees, one parameter-free rule overlays fine tiles onto retained coarse parents one token at a time without double-counting, retiring covered parents to fit 3x-7x more sparse targets in 2D-3D while halting at native pixel pitch and collapsing to even grids under an analytical contrast-to-noise law. Scale-aligned rotary position embeddings keep frozen 2D vision-language models (VLMs) compatible. Guided by a 0.53M head on frozen
    
[^143]: FaithKV：诊断与缓解异构KV缓存协作中的忠实性崩塌

    FaithKV: Diagnosing and Mitigating Faithfulness Collapse in Heterogeneous KV-Cache Collaboration

    [https://arxiv.org/abs/2612.28330](https://arxiv.org/abs/2612.28330)

    提出FaithKV框架，首次诊断出跨模型KV缓存协作在噪声历史中会退化为内容不敏感软提示的“忠实性崩塌”现象，并恢复冻结异构设备-边缘LLM之间忠实、内容依赖的KV协作。

    

    在仅基于KV接口的设备-边缘协同LLM推理范式中，设备端的小语言模型将来自长且嘈杂的私有历史的预计算键值（KV）缓存与更强的边缘大语言模型共享，同时原始文本保留在本地，这已成为个性化助手的一种重要范式。在这种协作中，直接传输预计算缓存可以避免边缘端冗余的预填充，同时将原始历史保留在设备上。然而，通过不相交供体的反事实测试和设备独有子集分层分析，我们揭示了现有的跨模型KV基线在嘈杂历史记录上容易退化为对内容不敏感的软提示，我们将这一现象称为“忠实性崩塌”；同时，设备-边缘KV协作还面临跨跳检索盲区和受限的无线带宽问题。我们提出了FaithKV，一个面向冻结异构LLM的框架，其核心是恢复忠实的、内容依赖的KV协作。（原文摘要在此处截断）

    arXiv:2612.28330v1 Announce Type: new  Abstract: Device-edge collaborative LLM inference under KV-only interfaces, where an on-device small language model shares precomputed key-value caches from long, noisy private histories with a stronger edge LLM while raw text remains local, has become an important paradigm for personalized assistants. Within this collaboration, directly transferring precomputed caches avoids redundant edge prefilling while keeping raw histories on-device. However, through disjoint-donor counterfactual tests and device-unique subset stratification, we reveal that existing cross-model KV baselines readily degenerate into content-insensitive soft prompts on noisy histories, a phenomenon we term faithfulness collapse, while device-edge KV collaboration also faces cross-hop retrieval blind spots and constrained wireless bandwidth. We propose FaithKV, a framework for frozen heterogeneous LLMs centered on restoring faithful, content-dependent KV collaboration. Asymmetri
    
[^144]: 将MoE全归约隐藏在CPU专家计算之后：面向多GPU张量并行混合推理的提前归约方法

    Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference

    [https://arxiv.org/abs/2612.28329](https://arxiv.org/abs/2612.28329)

    该论文提出“提前归约”技术，在CPU专家计算的同时先对GPU部分结果执行全归约，再让GPU等待并累加由主机直接写入显存的CPU输出，从而在不改变层功能的前提下将MoE混合推理中的全归约通信与CPU计算重叠，加速多GPU张量并行的小批量解码。

    

    混合CPU-GPU推理通过在主机CPU上计算部分专家，来服务因过大而无法装入GPU显存的混合专家（MoE）模型。在张量并行模式下，一个GPU需要在各部分结果执行全归约之前，先将CPU专家的输出加到自己的部分结果上，因此全归约必须等待CPU——即小批量解码中最慢的一方；据我们所知，没有任何混合系统能在不改变该层功能的前提下将CPU计算移出这条路径。我们提出在CPU专家运行的同时先对GPU的部分结果执行全归约，然后让主机将CPU输出和一个完成标志字直接写入每个GPU的内存，各GPU等待该输出并将其累加；解码步骤仍然记录到一个设备图中，并通过自适应开关在大批量情况下保持现有的执行顺序。在SGLang中使用四块Intel Arc Pro B60 GPU，以FP8精度对Qwen3-235B-A22B进行解码，每层128个专家中有40个放在GPU上，并通过回放记录的专家选择，确保各对比方案在每个批量大小下执行完全相同的专家计算。（注：原文摘要在此处被截断）

    arXiv:2612.28329v1 Announce Type: cross  Abstract: Hybrid CPU--GPU inference serves a Mixture-of-Experts (MoE) model too large for GPU memory by computing some experts on the host CPU. With tensor parallelism, one GPU adds the CPU experts' output to its partial before the all-reduce of the partials, so the all-reduce waits for the CPU, the slowest party in small-batch decode; no hybrid system we know of takes it off that path without changing the layer's function. We all-reduce the GPU partials first, while the CPU experts run, and let the host write the CPU output and a completion word into each GPU's memory, where each GPU waits for and adds it; the decode step still records into one device graph, and an adaptive switch keeps today's order for large batches. In SGLang on four Intel Arc Pro B60 GPUs, decoding with Qwen3-235B-A22B in FP8 with 40 of each layer's 128 experts on the GPUs and recorded expert choices replayed so that every arm does the same expert work at every batch size, 
    
[^145]: 符合Mehrabi等人框架的FAERS偏差与公平性分析：来自著名药物警戒案例研究的证据

    Bias and Fairness Analysis of FAERS Conforming to Mehrabi et al. Framework: Evidence from Notable Pharmacovigilance Case Studies

    [https://arxiv.org/abs/2612.28322](https://arxiv.org/abs/2612.28322)

    本研究首次基于Mehrabi等人的偏差框架对FAERS的偏差与公平性问题进行全生命周期系统分析，并通过AVANDIA等五个著名药物警戒案例评估了这些偏差对不良反应信号检测的实际影响。

    

    美国食品药品监督管理局不良事件报告系统（FAERS）是药物上市后警戒和药物不良反应监测中最广泛使用的自发报告系统之一。尽管FAERS对药物安全监测做出了重大贡献，但人口统计学失衡、报告行为以及方法学局限性可能为药物警戒分析引入偏差，这些担忧持续存在。现有研究主要考察了个别形式的报告偏差，而覆盖整个药物警戒数据生命周期的、以公平性为导向的综合调查仍然有限。本研究使用Mehrabi等人提出的偏差框架系统地分析了FAERS中的偏差与公平性问题，并评估了其对药物不良反应（ADR）信号检测的影响。研究使用FAERS数据考察了五个具有代表性的药物警戒案例——AVANDIA、TYSABRI、ZELNORM、WARFARIN和REVATIO。

    arXiv:2612.28322v1 Announce Type: cross  Abstract: The U.S. Food and Drug Administration Adverse Event Reporting System (FAERS) is one of the most widely used spontaneous reporting systems for post-marketing pharmacovigilance and adverse drug reaction surveillance. Although FAERS has contributed substantially to drug safety monitoring, concerns persist regarding demographic imbalance, reporting behavior, and methodological limitations that may introduce bias into pharmacovigilance analyses. Existing studies have primarily examined individual forms of reporting bias, while comprehensive, fairness-oriented investigations across the entire pharmacovigilance data lifecycle remain limited. This study systematically analyzes bias and fairness issues in FAERS using the bias framework proposed by Mehrabi et al. and evaluates their impact on ADR signal detection. Five representative pharmacovigilance case studies, AVANDIA, TYSABRI, ZELNORM, WARFARIN, and REVATIO, were examined using FAERS data 
    
[^146]: 对齐究竟在哪里？语言模型与阅读大脑真正共享的是什么

    Where Does the Alignment Lie? What Language Models and Reading Brains Actually Share

    [https://arxiv.org/abs/2612.28320](https://arxiv.org/abs/2612.28320)

    该研究发现语言模型与阅读脑电之间的“对齐”在很大程度上可以由一个不含任何语言信息的位置与词率基线解释，表明预测成功并不能证明模型与人类大脑以相似的方式处理语言。

    

    语言模型可以预测阅读过程中记录的神经活动，这常被解读为模型与人类大脑以相似方式处理语言的证据。然而，仅有预测能力并不能说明究竟共享了什么。因此，我们追问是哪些模型特征导致了这种预测性对齐，并在词级别上检验这一问题，以便将语义效应与句子层面的主题区分开来。我们利用自然阅读时记录的词级脑电数据（ZuCo 2.0）评估了Pythia和Gemma-3，并使用稀疏自编码器（SAE）来分解观察到的对齐，同时施加了混杂因素控制、置换检验、留出验证以及一个不含语言信息的基线。研究得出三个主要发现：第一，一个仅包含位置和词率信息的基线（PWR），不含任何语言学信息，其脑电预测效果却不逊于我们评估的任何模型；第二，原始分数最高的频段beta2（r = 0.19）……（摘要原文在此处截断）

    arXiv:2612.28320v1 Announce Type: new  Abstract: Language models can predict neural activity recorded during reading, and this is frequently interpreted as evidence that models and human brains process language in similar ways. However, prediction alone does not explain what is being shared. We therefore ask which model features are responsible for this predictive alignment, testing the question at the word level where semantic effects can be distinguished from sentence-level topic. We evaluate Pythia and Gemma-3 against word-level EEG recorded during natural reading (ZuCo 2.0), and use sparse autoencoders (SAEs) to decompose the observed alignment while applying confound controls, permutation tests, held-out validation, and a language-free baseline. Three main findings emerge. First, a position-and-word-rate baseline (PWR), containing no linguistic information, predicts EEG at least as well as every model we evaluate. Second, the band with the strongest raw score, beta2 (r = 0.19), lo
    
[^147]: 保体积的南布尔世界模型

    Nambu World Model with Volume Preservation

    [https://arxiv.org/abs/2612.28314](https://arxiv.org/abs/2612.28314)

    提出一种显式引入多个不变量的南布尔世界模型（NWM），通过保体积的Strang分裂格式在每一步预测中精确保持潜在体积，从而提升长时域预测精度、稳定潜在体积演化并防止潜在体积坍缩。

    

    世界模型通过学习环境动力学的预测性表征来进行预测，但无约束的潜在状态转移可能会扭曲状态分布，并在长时域推演中不断累积误差。我们提出南布尔世界模型，它显式地引入多个不变量，以更好地约束物理动力学的学习。所学到的南布尔动力学能够保持潜在体积不变，为长时域世界模型推演中的潜在体积坍缩问题提供了结构性约束。为了在离散化条件下保留这一性质，我们采用保体积的Strang分裂格式，在每一步预测中精确保持潜在体积。在仅基于图像的平面二值任务上、跨三个随机种子的实验表明，NWM兼具更优的长时域预测精度、稳定的潜在体积演化，以及对中等步长变化的鲁棒性。

    arXiv:2612.28314v1 Announce Type: cross  Abstract: World models learn predictive representations of environmental dynamics, but unconstrained latent transitions can distort state distributions and accumulate errors over long horizons. We propose Nambu World Model (NWM), which explicitly incorporates multiple invariants to better constrain the learning of physical dynamics. The learned Nambu dynamics preserve latent volume, providing a structural constraint against latent volume collapse in long-horizon world-model rollouts. To retain this property under discretization, we adopt a volume-preserving Strang splitting scheme that exactly preserves latent volume at each prediction step. Experiments on an image-only planar-binary task across three seeds show that NWM combines improved long-horizon prediction accuracy, stable latent volume evolution, and robustness to moderate step-size changes.
    
[^148]: VDRA：面向段级策略优化的价值离散度引导的推演分配方法

    VDRA: Value Dispersion-Guided Rollout Allocation for Segment-level Policy Optimization

    [https://arxiv.org/abs/2612.28305](https://arxiv.org/abs/2612.28305)

    VDRA提出了一种价值离散度引导的推演分配框架，通过在状态扩展前估计子价值离散度并据此动态重新分配固定的蒙特卡洛推演预算，在保留基于验证器的价值估计的同时显著提升了段级RLVR的训练效率。

    

    具有可验证奖励的强化学习（RLVR）已成为提升大语言模型推理能力的一种有前景的方法。轨迹级方法仅为整个响应提供单一的学习信号，而段级训练通过评估中间推理状态，能够实现更细粒度的信用分配。然而，现有的段级方法通常依赖于学习得到的过程奖励模型——其预测并不直接基于可验证的结果——或者依赖于蒙特卡洛推演，而这些推演的分配通常没有考虑每个状态的价值估计已经达到的精确程度。我们提出VDRA，一个价值离散度引导的推演分配框架，它在保留基于验证器的蒙特卡洛估计的同时，提高了段级RLVR的效率。VDRA根据前瞻性的子价值离散度（在状态扩展之前进行估计）重新分配固定预算的主推演……

    arXiv:2612.28305v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) has emerged as a promising approach for improving the reasoning capabilities of large language models. Trajectory-level methods provide only a single learning signal for an entire response, whereas segment-level training enables finer-grained credit assignment by evaluating intermediate reasoning states. However, existing segment-level approaches often rely on learned process reward models, whose predictions are not directly grounded in verifiable outcomes, or Monte Carlo rollouts, which are typically allocated without regard to how precisely each state's value is already estimated. We propose VDRA, a Value Dispersion-Guided Rollout Allocation framework that improves the efficiency of segment-level RLVR while retaining verifier-grounded Monte Carlo estimation. VDRA redistributes a fixed budget of main rollouts according to prospective child-value dispersion, estimated before expansi
    
[^149]: TSpot：一个简单的集成模型创下单帧网球事件定位的最先进水平

    TSpot: A Simple Ensemble Sets the One-Frame State of the Art in Tennis Event Spotting

    [https://arxiv.org/abs/2612.28294](https://arxiv.org/abs/2612.28294)

    TSpot通过集成五个RegNet-Y定位器并结合严格的统计验证，在E2E-Spot网球基准上以97.30 mAP@1创下单帧事件定位的最高准确率，并证明其显著优于现有模型。

    

    我们提出了TSpot，一个用于转播网球视频的精确事件定位器，它在E2E-Spot网球基准测试上达到97.30的测试mAP@1，是我们能够运行的所有模型中最高的单帧准确率。TSpot对五个带有门控位移时序混合模块和BiGRU头的RegNet-Y定位器的逐帧概率取平均，然后应用soft-NMS；它不需要任何额外数据、裁剪或姿态输入。该基准上已发表的结果来自不同版本的视频副本且不携带不确定性：已发表的最好成绩达到97.45，但在我们的视频帧上，相同的官方发布检查点得分仅为96.87-97.05。因此，我们直接对该声明进行了验证。我们在相同的帧上重新运行了E2E-Spot、T-DEED（小型和大型版本）和AdaSpot-b的官方权重，使用同一个评估函数对所有模型进行评分，并采用配对自举法逐片段进行比较，其每一次测试集检查都经过预先注册并做了校正。在1帧容差下，TSpot显著高于所有重新运行的模型，包括……

    arXiv:2612.28294v1 Announce Type: cross  Abstract: We present TSpot, a precise event spotter for broadcast tennis that reaches 97.30 test mAP@1 on the E2E-Spot tennis benchmark, the highest 1-frame accuracy of any model we could run. TSpot averages the per-frame probabilities of five RegNet-Y spotters with gate-shift temporal mixing and a BiGRU head, then applies soft-NMS; it needs no extra data, crops or pose input. Published results on this benchmark come from different copies of the videos and carry no uncertainty: they reach 97.45, but on our frames the same released checkpoints score 96.87-97.05. We therefore verify the claim directly. We re-run the official weights of E2E-Spot, T-DEED (small and large) and AdaSpot-b on the same frames, score every model with one evaluation function, and compare clip by clip with a paired bootstrap whose every test-set inspection was registered in advance and corrected for. TSpot is significantly above every re-run model at 1-frame tolerance, incl
    
[^150]: 在能力前沿训练：通过策略引导的任务合成实现自我改进的搜索智能体

    Training at the Capability Frontier: Self-Improving Search Agents via Policy-Guided Task Synthesis

    [https://arxiv.org/abs/2612.28290](https://arxiv.org/abs/2612.28290)

    本文提出 Cirrus-Search-35B，利用智能体自身的搜索结果引导合成始终处于其能力前沿的训练问题，并借助覆盖 6.45 亿文档的本地近似网络搜索环境，以低成本实现搜索智能体的自我改进训练。

    

    搜索使智能体能够通过跨页面整合证据，来调查超出其训练数据范围的问题。后训练可以教会智能体在长程搜索中保留发现、判断证据何时足以支持答案，以及选择合适的工具与查询来填补信息空白。然而，培养这些技能需要反复进行、可能代价高昂的搜索，且随着智能体能力的提升，训练问题必须持续保持挑战性。因此，我们基于 Qwen3.5-35B-A3B 训练了 Cirrus-Search-35B，利用智能体自身的搜索结果来改进其后续训练所用的题目。为降低成本，我们构建了一个基于 6.45 亿份文档、能够近似真实网络搜索的本地环境，使智能体可以泛化到真实的在线搜索。在问题合成过程中，来自维基百科超链接文章的证据图谱提供线索，本地搜索则用于评估问题难度。我们提出了两种面向不同训练阶段的合成循环：高吞吐量循环批量筛选草稿，而验证（此处摘要原文截断）……

    arXiv:2612.28290v1 Announce Type: new  Abstract: Search lets agents investigate questions beyond their training data by combining evidence across pages. Post-training can teach agents to retain findings over long searches, judge when the evidence supports an answer, and choose tools and queries to fill gaps. Developing these skills, however, requires repeated, potentially costly searches and questions that remain challenging as the agent improves. We therefore train Cirrus-Search-35B from Qwen3.5-35B-A3B, using its own searches to refine the questions it trains on next. To reduce costs, we build a local environment that approximates live web search over 645 million documents so the agent can generalize to live search. During question synthesis, evidence graphs from hyperlinked Wikipedia articles supply clues, and local searches gauge question difficulty. We propose two synthesis loops for different training stages. A high-throughput loop screens drafts in batches, while a verification-
    
[^151]: 用符号元模型揭秘黑箱模型

    Demystifying Black-box Models with Symbolic Metamodels

    [https://arxiv.org/abs/2612.28269](https://arxiv.org/abs/2612.28269)

    本文提出符号元建模框架，利用Meijer G函数将黑箱机器学习模型转换为以简洁符号表达式表示、人类可理解的白盒函数，从而实现模型预测的可解释性。

    

    在许多应用领域中，理解机器学习模型的预测结果可能与模型的准确性同等重要。然而，大多数高精度（复杂）模型的黑箱特性是其可解释性的主要障碍。为解决这一问题，我们提出了符号元建模框架——一种通过将黑箱模型转换为人类可理解的白盒函数来解释模型预测的通用方法。符号元模型是模型的模型，即对一个已训练的（机器学习）模型构建的代理模型，它以简洁的符号表达式表示，该表达式由人们熟悉的数学函数组成，并且可以对其进行符号运算。我们使用Meijer G函数对元模型进行参数化——Meijer G函数是一类依赖于实值参数的复值围道积分，其解可以简化为人们熟悉的代数函数、解析函数和闭式函数。

    arXiv:2612.28269v1 Announce Type: new  Abstract: Understanding the predictions of a machine learning model can be as crucial as the model's accuracy in many application domains. However, the black-box nature of most highly-accurate (complex) models is a major hindrance to their interpretability. To address this issue, we introduce the symbolic metamodeling framework --- a general methodology for interpreting predictions by converting black-box models into white-box functions that are understandable to human subjects. A symbolic metamodel is a model of a model, i.e., a surrogate model of a trained (machine learning) model expressed through a succinct symbolic expression that comprises familiar mathematical functions and can be subjected to symbolic manipulation. We parameterize metamodels using Meijer G-functions --- a class of complex-valued contour integrals that depend on real-valued parameters, and whose solutions reduce to familiar algebraic, analytic and closed-form functions for 
    
[^152]: 行动、观察、演化：基于动力学的Real2Sim2Real自适应可变形物体操作

    Act, Observe, Evolve: Dynamics-Grounded Real2Sim2Real for Adaptive Deformable Manipulation

    [https://arxiv.org/abs/2612.28265](https://arxiv.org/abs/2612.28265)

    提出了动力学驱动的Real2Sim2Real框架AOE，让AI智能体通过真实物理实验检验并精化仿真模型，使世界模型与操作策略协同演化，实现机器人对可变形物体的自适应操作。

    

    机器人如何通过可扩展的物理实验学习操作复杂的可变形物体？真实世界的试验成本高昂且难以复现，而仿真则需要对新动作下物体响应做出准确预测。我们的核心洞察是：物体动力学将物理世界建模与操作策略学习联系在一起。我们提出“行动、观察、演化”（AOE），一个以动力学为基础的Real2Sim2Real框架，使AI智能体能够在两个学习过程中开展物理实验。AOE将结构先验与来自真实交互的动作条件化4D监督相结合，构建可复用的仿真资产。智能体通过记录的动作回放来检验建模假设，并从共享的仿真状态出发进行并行实验，以优化可执行的技能与操作策略。真实世界的反馈驱动模型与策略的共同演化，所测量的物体响应引导模型不断精化。

    arXiv:2612.28265v1 Announce Type: cross  Abstract: How can robots learn to manipulate complex deformable objects through scalable physical experimentation? Real-world trials are costly and difficult to reproduce, while simulation requires accurate predictions of object responses to new actions.   Our key insight is that object dynamics connects physical world modeling and manipulation policy learning. We introduce Act, Observe, Evolve (AOE), a dynamics-grounded Real2Sim2Real framework that enables AI agents to conduct physical experiments across both learning processes.   AOE combines structural priors with action-conditioned 4D supervision from real interactions to build reusable simulation assets. Agents test modeling assumptions through recorded action replay and conduct parallel experiments from shared simulation states to refine executable skills and manipulation policies.   Real-world feedback drives the co-evolution of models and policies. Measured object responses guide model r
    
[^153]: 基于物理的工程仿真中实验设计指导的基准测试

    Benchmarking design-of-experiments guidance in physics-grounded engineering simulations

    [https://arxiv.org/abs/2612.28262](https://arxiv.org/abs/2612.28262)

    该论文提出DOE-Benchmark基准测试，在六个工程领域的34个物理仿真器上评估实验设计指导的有效性，发现解析测试函数得出的方法排名能较好迁移到工程仿真场景（Spearman相关系数0.914），但仿真预算的充分性在不同响应特征间存在显著差异。

    

    工程从业者使用实验设计（DOE）指导来选择代理模型、分配仿真预算和估计失效概率。然而，基于解析测试函数得出的指导可能无法准确捕捉工程系统的响应结构和失效边界。我们引入了DOE-Benchmark来检验这些指导在哪些情况下适用、在哪些情况下需要针对具体案例进行核查。DOE-Benchmark在六个工程领域的34个确定性、低阶仿真器上比较了20种采样-代理模型组合，评估了排名迁移性、预算充分性和失效概率校准。在每个输入维度十个训练样本（10d）的预算下，方法排名在匹配的解析-物理测试面板内保持一致，Spearman相关系数达到0.914。预算充分性因响应特征组而异：基于点估计，七个特征组中有三个组至少有一半的方法满足预先指定的准确性要求。

    arXiv:2612.28262v1 Announce Type: new  Abstract: Engineering practitioners use design-of-experiments guidance to select surrogate models, allocate simulation budgets and estimate failure probabilities. Yet guidance derived from analytical test functions may not capture the response structures and failure boundaries of engineering systems. We introduce DOE-Benchmark to examine where this guidance holds and where case-specific checks are needed. DOE-Benchmark compares 20 sampling-surrogate combinations across 34 deterministic, low-order simulators in six engineering domains. It assesses ranking transfer, budget adequacy and failure-probability calibration. At a budget of ten training samples per input dimension (10d), method rankings agree within the matched analytical-physical panel, with a Spearman correlation of 0.914. Budget adequacy varies across response-feature groups: based on point estimates, three of the seven groups have at least half of the methods meeting the prespecified ac
    
[^154]: 教学生所能执行的：面向多轮全切片智能体的可执行特权蒸馏

    Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents

    [https://arxiv.org/abs/2612.28253](https://arxiv.org/abs/2612.28253)

    该论文针对多轮全切片诊断智能体，发现特权教师在策略蒸馏中存在“执行鸿沟”——教师目标超出了学生的可执行范围从而抵消蒸馏收益，并提出可执行特权蒸馏（EPD），将教师目标约束在其周围KL球内且以学生自身延续上的优势最大化为准则，从而实现学生真正可执行的特权知识传递。

    

    全切片诊断是一个长时程、部分可观测的决策过程：阅片者需要决定看哪里、以何种放大倍数观察、每个视野显示了什么，以及应该报告什么。来自特权教师（可以看到病灶标注）的在策略蒸馏（OPD）能提供密集的逐轮监督，但其许多目标是学生智能体无法执行的：教师指向学生尚无法识别的病灶，从学生从未观察到的视野中作答，并报告学生输入中不存在的标签。我们将这种不匹配形式化为“执行鸿沟”，并证明它会抵消OPD带来的一阶改进。可执行特权蒸馏（EPD）将教师的每一个目标——包括导航、视野作答和报告——替换为位于教师分布周围KL球之内、且在学生自身延续序列上测得优势最大化的分布；轨迹级的KL预算按比例分配到各轮对话中。

    arXiv:2612.28253v1 Announce Type: new  Abstract: Whole-slide diagnosis is a long-horizon, partially observable decision process: the reader decides where to look and at which magnification, what each field shows, and what to report. On-policy distillation (OPD) from a privileged teacher that sees lesion annotations gives dense per-turn supervision, but many of its targets cannot be executed by the student: the teacher points to lesions that the student cannot yet recognize, answers from views that the student never observes, and reports labels absent from the student's input. We formalize this mismatch as the execution gap and show that it offsets the first-order improvement of OPD. Executable Privileged Distillation (EPD) replaces each teacher target, for navigation, field answers and the report, with the distribution inside a KL ball around the teacher that maximizes the advantage measured on the student's own continuations; a trajectory-level KL budget is split across turns in propo
    
[^155]: 基于球面原型引导的硬节点感知图聚类

    Spherical Prototype-Guided Graph Clustering with Hard-Node Awareness

    [https://arxiv.org/abs/2612.28242](https://arxiv.org/abs/2612.28242)

    提出SPHA方法，以单位超球面上的簇原型作为共享几何参考，用角距离差量化边界模糊性、用Jensen-Shannon散度衡量跨视图分配不稳定性，从而区分两类困难节点并动态调整属性扰动，改进深度图聚类性能。

    

    深度图聚类旨在无监督地将属性图划分为语义上有意义的簇。真实世界的图包含许多困难节点，其簇分配在单一视图中靠近簇边界处是模糊的，或在跨视图之间是不稳定的。现有方法通常使用相似度或置信度来引导困难节点的加权或增强，但对边界模糊性与跨视图不稳定性的区分有限。我们提出了SPHA，一种球面原型引导的、硬节点感知的图聚类方法。SPHA将单位超球面上的簇原型作为共享的几何参考。它通过节点到其最近两个原型的角距离之差来量化边界模糊性，并通过节点在两个视图中软分配分布之间的Jensen-Shannon散度来衡量跨视图分配不稳定性。SPHA基于边界模糊性动态调整属性扰动（摘要在此处截断）。

    arXiv:2612.28242v1 Announce Type: cross  Abstract: Deep graph clustering aims to partition attributed graphs into semantically meaningful clusters without supervision. Real-world graphs contain many hard nodes whose cluster assignments are ambiguous near cluster boundaries within a single view or unstable across views. Existing methods often use similarity or confidence to guide hard-node weighting or augmentation, with limited distinction between boundary ambiguity and cross-view instability. We propose SPHA, a spherical prototype-guided, hard-node-aware graph clustering method. SPHA uses cluster prototypes on the unit hypersphere as a shared geometric reference. It quantifies boundary ambiguity by the difference between a node's angular distances to its two nearest prototypes and measures cross-view assignment instability using the Jensen-Shannon divergence between the node's soft assignment distributions in the two views. SPHA dynamically adjusts attribute perturbations based on bou
    
[^156]: 用于百万Token大语言模型训练的可组合且精确的上下文并行

    Composable and Exact Context Parallelism for Million-Token LLM Training

    [https://arxiv.org/abs/2612.28227](https://arxiv.org/abs/2612.28227)

    该论文提出将六类模型模块映射到五种上下文并行（CP）方案的逐模块依赖契约框架，证明每类模块均可实现相对整个序列数值上精确的计算，并给出了在一次训练步骤中组合多种CP方案所需的七个正确性条件。

    

    在百万Token序列上训练大语言模型如今已成为常规操作，但处理这些序列的模块却并非如此：单个模型可能在softmax注意力、由学习到的索引器驱动的块稀疏注意力、采用分块delta规则的线性注意力、视觉塔以及存储数百亿参数的查找表之间交替使用。上下文并行正是使这样的序列得以容纳的关键。然而，不同的模块需要不同的依赖关系和划分选择。我们关注每个模块的正确计算所依赖的序列，将这种依赖关系形式化为逐模块的契约，将六类模型模块映射到五种上下文并行方案，并证明每一类都存在相对于整个序列在数值上精确的公式化表示，尽管各方案的成本结构差异显著。由于真实模型在一次训练步骤中会同时使用多种方案，我们提出了组合这些方案的七个正确性条件，每个条件……（摘要在此处被截断）

    arXiv:2612.28227v1 Announce Type: new  Abstract: Training large language models on sequences of one million tokens is now routine, but the blocks that process them are not: a single model may alternate between softmax attention, block-sparse attention driven by a learned indexer, linear attention with a chunked delta rule, a vision tower, and lookup tables holding tens of billions of parameters. Context parallelism (CP) is what makes such sequences fit. Different modules, however, require different dependencies and partitioning choices. We focus on the sequence each module's correct computation relies on. We formalize this dependency as a per-module contract, map six classes of model modules onto five CP schemes, and show that every class admits a formulation numerically exact with respect to the whole sequence, while the cost structures differ sharply. Because a real model uses several schemes in one training step, we state seven correctness conditions for composing them, each illustr
    
[^157]: 无需检测器测量训练数据中的AI文本：既视感（Déjà Vu）方法

    Measuring AI Text in Training Data Without a Detector: The D\'ej\`a Vu Method

    [https://arxiv.org/abs/2612.28223](https://arxiv.org/abs/2612.28223)

    提出“既视感”方法，无需检测器，通过在2021与2025年网络数据上继续预训练同一模型，利用其对ChatGPT文本预测能力的提升来测量训练语料中AI生成文本的占比。

    

    网络上由大语言模型（LLM）生成的文本比例正在不断增长，而这些文本最终会进入新模型的训练数据中。然而，我们无法可靠地测量这一比例：检测器一次只能对单个文档进行分类，需要设定阈值，并且会出错。这使得一个语料库中究竟含有多少AI文本、以及这些文本如何改变基于其训练的模型，都成了悬而未决的问题。我们提出了“既视感”（déjà vu）方法，利用训练好的模型本身而非检测器来测量AI文本的比例。我们在2021年和2025年的网络爬取数据上对同一模型进行继续预训练，并比较每个版本模型对相同问题的成对人类回答与ChatGPT回答的预测能力。在用2025年爬取数据继续训练后，模型对ChatGPT文本的预测能力显著提升，而对人类文本的预测几乎不变（在HC3和M4数据集上每字节仅+0.02-0.03比特）。该效应随2025年数据占比的增加而增大，在不同随机种子和模型规模下均成立，且无法用文体变化来解释。对这一预测能力变化进行校准后，可以将其转化为一个测量仪，用以估计隐藏的AI文本比例。

    arXiv:2612.28223v1 Announce Type: new  Abstract: The share of LLM-generated text on the web is growing, and this text ends up in the training data of new models. Yet we cannot measure this percentage reliably: detectors classify one document at a time, need a threshold, and make mistakes. This leaves open how much AI text a corpus contains and how it changes the models trained on it. We propose the d\'ej\`a vu method, which measures the share of AI text using the trained model itself instead of a detector. We continue pretraining the same model on web crawls from 2021 and 2025 and compare how well each version predicts paired human and ChatGPT answers to the same questions. After the 2025 crawl, the model predicts ChatGPT text better while human text barely changes (+0.02-0.03 bits per byte on HC3 and M4). The effect grows with the share of 2025 data, holds across seeds and model sizes, and is not explained by genre shifts. Calibrating this shift turns it into a meter: hidden shares of
    
[^158]: 面向概率时间序列预测的Koopman引导扩散模型

    Koopman-Guided Diffusion for Probabilistic Time Series Forecasting

    [https://arxiv.org/abs/2612.28221](https://arxiv.org/abs/2612.28221)

    该论文提出KoopDiff框架，基于Koopman算子理论将扩散模型的生成过程约束在与系统演化对齐的动态稳定子空间中，解决了传统高斯噪声注入破坏时间数据动态连续性的问题，从而提升概率时间序列预测的有效性。

    

    尽管扩散模型在概率时间序列预测中取得了令人瞩目的成功，但直接应用传统的噪声注入可能会破坏时间数据固有的连续性。从根本上说，这种加性高斯扰动可能会切断潜在的动态连续性，产生与系统固有演化不一致的中间状态，从而使有效序列演化的恢复变得异常困难。为了解决这种不一致问题，我们提出了Koopman引导扩散，这是一种将生成过程约束在与演化对齐的子空间内的新型框架。基于Koopman算子理论，我们的方法将扩散动力学提升到一个连贯的子空间中，在该子空间内复杂的时间依赖关系被近似线性化。具体而言，我们通过优化动态子空间对齐目标来构建这一动态稳定的子空间，并利用解析的Koopma（注：原摘要在此处被截断）

    arXiv:2612.28221v1 Announce Type: cross  Abstract: While diffusion models have achieved impressive success in probabilistic time series forecasting, directly applying conventional noise injection may disrupt the continuity inherent in temporal data. Fundamentally, such additive Gaussian perturbations may sever the underlying dynamic continuity, generating intermediate states that are misaligned with the system's inherent evolution and making the recovery of valid sequential evolution exceptionally difficult. To resolve this misalignment, we introduce Koopman-Guided Diffusion (KoopDiff), a novel framework that restricts the generative process within an evolution-aligned subspace. Grounded in Koopman operator theory, our method lifts the diffusion dynamics into a coherent subspace where complex temporal dependencies are approximately linearized. Specifically, we establish this dynamically stable subspace by optimizing a Dynamical Subspace Alignment (DSA) objective, with analytical Koopma
    
[^159]: 保持公开叙述的一致性：AIWolf中LLM智能体的记忆干预

    Keeping a Public Story Straight: Memory Interventions for LLM Agents in AIWolf

    [https://arxiv.org/abs/2612.28207](https://arxiv.org/abs/2612.28207)

    该论文在九人AIWolf社交推理游戏中量化了LLM智能体的公开叙述不一致现象，并证明私有模型撰写结构化草稿本是三种记忆干预中最有效的方法，可将不一致数量从20处降至16处。

    

    多智能体对话中的智能体必须维护关于自身行为和观察的一致性公开叙述，以避免被认为不可靠或具有欺骗性。在九人AIWolf（一种自然语言社交推理游戏）中，我们研究了公开叙述不一致问题，即同一说话者后来的公开陈述或行为与其早先的叙述相矛盾且未经更正。在官方基线智能体进行的24局游戏中，我们发现了20处明确的不一致之处，这些不一致由大型语言模型（LLM）审核并经作者人工确认。在匹配的24局对照实验中，我们在相同的模型和运行时控制条件下，向全部九名玩家部署了静态警告、引擎渲染的逐字自我历史记录以及私有的模型撰写结构化草稿本。草稿本方法取得了最低的不一致数量，为16处。

    arXiv:2612.28207v1 Announce Type: cross  Abstract: Agents in multi-agent dialogue must maintain a consistent public account of their own actions and observations to avoid being perceived as unreliable or deceptive. In nine-player AIWolf, a natural-language social-deduction game, we study public-account inconsistency, a later public statement or action incompatible with the same speaker's earlier account without correction. Across 24 games played by the official baseline agent, 20 clear inconsistencies were found, audited by a large language model (LLM) and confirmed by author review. In matched 24-game arms, we deploy a static warning, engine-rendered verbatim self-history, and a private model-written structured scratchpad to all nine players under identical model and runtime controls. The scratchpad has the lowest inconsistency count of 16.
    
[^160]: 基于Shapley轮廓空间的局部化概率保形预测

    Localized Probabilistic Conformal Prediction in the Space of Shapley Profiles

    [https://arxiv.org/abs/2612.28204](https://arxiv.org/abs/2612.28204)

    本文提出在Shapley解释轮廓空间而非原始协变量空间中对概率保形预测的校准进行局部化，评估了K-medoids区域、自适应k近邻和指数核加权三种方法，发现在十八个数据集上全局校准仍是最稳健且集合最紧凑的基准。

    

    本文提出了一项探索性研究：在Shapley解释轮廓空间而非原始协变量空间中对概率保形预测的校准进行局部化。分类器估计的概率被用来定义不符合性得分，而Shapley贡献则用于衡量观测值之间的接近程度，并用于选择或加权校准数据。研究在十八个数据集上评估了三种在该解释空间中局部化的方法：在固定K-medoids区域上进行校准（提供以训练数据为条件的局部保证）、自适应的k近邻邻域方法，以及采用指数核的连续加权方法。这些方法与全局校准、类条件校准，以及基于Khiops准备的变量构建的指数核方法进行了比较。在十八个数据集上，全局方法是一个稳健且紧凑的基准（平均集合大小最小、单例预测比例最高……）

    arXiv:2612.28204v1 Announce Type: new  Abstract: This paper presents an exploratory study: localizing the calibration of probabilistic conformal prediction in the space of Shapley explanatory profiles rather than in the raw covariate space. The probabilities estimated by the classifier define the nonconformity score, while Shapley contributions are used to measure proximity between observations and to select or weight calibration data. Three procedures localized in this explanatory space are evaluated on eighteen datasets: calibration over fixed K-medoids regions with a local guarantee conditional on the training data, an adaptive $k$-nearest-neighbor neighborhood, and continuous weighting with an exponential kernel. They are compared with global calibration, class-conditional calibration, and an exponential kernel built on the variables prepared by Khiops. Across the eighteen datasets, the global method is a robust and compact reference (smallest average set size, highest singleton ra
    
[^161]: 标签偏差与类别不平衡下正未标记学习的可靠模型选择

    Reliable Model Selection for Positive-Unlabeled Learning, Under Label Bias and Class Imbalance

    [https://arxiv.org/abs/2612.28197](https://arxiv.org/abs/2612.28197)

    本文提出了一种逆概率加权的代理平均精度（PAP）指标，在标签偏差和类别不平衡的现实条件下实现可靠的正未标记学习模型选择。

    

    在正未标记学习中，模型选择需要在验证集上评估分类器，而该验证集中只有一部分正样本被标记，所有负样本均未被观测。这一研究领域在很大程度上尚未得到充分研究，尤其是在存在标签偏差和严重类别不平衡的挑战性环境中。标准评估指标在此类场景下并不可靠，因为它们做出了以下不切实际的假设：将未标记样本视为负样本；假设正样本是均匀随机标记的；或忽略数据中的类别不平衡。在这项工作中，我们提出了代理平均精度，这是平均精度的一种逆概率加权改编版本，可在现实的“随机选择”假设下纠正标签偏差。我们首先在一个合成数据集上证明，标准的平均精度以及文献中建议的其他指标无法区分校准良好的模型（摘要在此处被截断）。

    arXiv:2612.28197v1 Announce Type: new  Abstract: Model selection in Positive-Unlabeled (PU) learning requires evaluating classifiers on a validation set where only a subset of positive examples are labeled and all negatives are unobserved. This area of research is highly unaddressed, especially in challenging settings with label bias and severe class imbalance. Standard measures are unreliable in such settings because they make the following unrealistic assumptions: (a) treat unlabeled examples as negatives, (b) assume that positives are labeled uniformly at random, or (c) ignore the class imbalance in the data. In this work, we introduce \emph{Proxy Average Precision} (\PAP{}), an inverse-probability-weighted (IPW) adaptation of Average Precision that corrects for label bias under realistic Selected At Random (SAR) assumptions. We first demonstrate on a synthetic dataset that standard Average Precision and other measures suggested in the literature do not distinguish a well-calibrated
    
[^162]: 面向不规则多变量时间序列预测的查询结构化扩散模型

    Query-Structured Diffusion for Irregular Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2612.28196](https://arxiv.org/abs/2612.28196)

    该论文提出了查询结构化扩散（QSDiff）框架，通过将不规则时间间隔和变量结构融入前向加噪过程、并在联合反向生成中减少预测差异，实现了对不规则多变量时间序列的概率预测与不确定性建模。

    

    不规则多变量时间序列（IMTS）的概率预测在医疗健康和气候科学中至关重要，然而现有大多数方法是为确定性预测设计的，在建模预测不确定性方面仍然受限。扩散模型提供了一个自然的生成框架，但现有的规则网格或潜空间建模方式可能会扭曲不规则的时间结构、引入冗余的网格位置，或使预测依赖于潜空间重建的质量。直接的查询-值扩散（query-value diffusion）则保留了物理时间间隔，并使生成的样本与未来查询保持一致。然而，这种建模方式带来了两个挑战：如何将不规则的时间间隔和变量结构纳入前向加噪过程，以及如何在联合反向生成过程中减少预测差异。为应对这些挑战，我们提出了查询结构化扩散（QSDiff），一个概率扩散框架……

    arXiv:2612.28196v1 Announce Type: cross  Abstract: Probabilistic forecasting of irregular multivariate time series (IMTS) is crucial in healthcare and climate science, while most existing methods are designed for deterministic prediction and remain limited in modeling predictive uncertainty. Diffusion models provide a natural generative framework, but existing regular-grid or latent-space formulations may distort irregular temporal structure, introduce redundant grid locations, or make forecasts dependent on latent reconstruction quality. Direct query-value diffusion instead preserves physical time intervals and keeps generated samples aligned with future queries. However, this formulation presents two challenges: incorporating irregular time gaps and variable structure into the forward noising process and reducing prediction discrepancies during joint reverse generation. To address these challenges, we propose Query-Structured Diffusion (QSDiff), a probabilistic diffusion framework op
    
[^163]: 机制还是记忆化？药物-靶点相互作用预测中关系泛化的压力测试

    Mechanism or Memorisation? Stress-Testing Relational Generalisation in Drug-Target Interaction Prediction

    [https://arxiv.org/abs/2612.28193](https://arxiv.org/abs/2612.28193)

    该论文提出"关系支持”这一新型训练相对评估方法，用以区分药物-靶点相互作用模型对单个药物和靶点的记忆与对它们之间关系的真正泛化能力，揭示现有热启动评估的局限性。

    

    药物-靶点相互作用（DTI）模型通常在保留交互上进行评估，其中药物和靶点在训练期间都曾各自出现过。这种热启动评估只能确定确切的边未被见过，但无法确定该关系是否得到类似训练交互的支持。我们引入了关系支持这一概念，这是一种训练相对评估方法，用于区分对单个药物和靶点的熟悉程度与对它们之间关系的熟悉程度。使用从BindingDB获取的1,584,215个正交互，我们构建了一个包含80,094个warm/warm交互的正边保留集，这些交互具有有效的分子和蛋白质相似性表示。我们使用手性感知分子指纹和全长蛋白质序列同一性来量化边际药物和靶点熟悉度、同端点支持以及跨端点关系支持。我们评估了三个DTI表示家族（MoLFormer+ESM...

    arXiv:2612.28193v1 Announce Type: new  Abstract: Drug-target interaction (DTI) models are often evaluated on held-out interactions for which the drug and target have each appeared elsewhere during training. Such warm-start evaluation establishes that the exact edge is unseen, but not whether the relationship is supported by analogous training interactions. We introduce relational support, a training-relative evaluation approach that distinguishes familiarity with individual drugs and targets from familiarity with their relationships. Using 1,584,215 positive interactions derived from BindingDB, we construct a positive-edge holdout containing 80,094 warm/warm interactions with valid molecular and protein similarity representations. We quantify marginal drug and target familiarity, same-endpoint support, and cross-endpoint relational support using chirality-aware molecular fingerprints and full-length protein sequence identity. We evaluate three DTI representation families (MoLFormer+ESM
    
[^164]: Graft：通过梯度因式分解实现高斯泼溅训练的规模化扩展

    Graft: Scaling Gaussian Splatting Training through Gradient Factorization

    [https://arxiv.org/abs/2612.28181](https://arxiv.org/abs/2612.28181)

    Graft通过将每个视图的外观梯度从48个值因式分解压缩至6个、融合梯度重建与主机优化器更新，并将主机更新与GPU前后向计算重叠调度，大幅降低主机内存流量和GPU空闲时间，使3D高斯泼溅训练能够高效扩展到超越GPU内存容量的大规模场景。

    

    主机卸载技术通过将外观参数（占所有高斯参数的81%）及其优化器状态存储在主机内存中，使3D高斯泼溅（3DGS）训练能够突破GPU内存容量的限制。然而，在包含2820万个高斯点的场景上，全梯度传输和粗粒度同步导致GPU在GS-Scale（批大小为1）和CLM（批大小为8）的训练步骤中分别有79.8%和48.8%的时间处于计算空闲状态。我们提出了Graft，一种将梯度表示与调度和稀疏3DGS训练中逐图元依赖关系相匹配的主机卸载系统。Graft将每个视图的外观梯度从48个FP32值压缩至6个，并将梯度重建与主机端优化器更新融合，从而减少主机内存流量。此外，它将主机更新与反向计算重叠执行，并将首次使用的外观恢复与随后的前向传播重叠执行。在多达3940万个高斯点的六个场景中，Graft实现了几何平均……

    arXiv:2612.28181v1 Announce Type: new  Abstract: Host offloading enables 3D Gaussian Splatting (3DGS) training beyond GPU memory capacity by storing appearance parameters (81% of all Gaussian parameters) and their optimizer states in host memory. However, full-gradient transfers and coarse-grained synchronization leave the GPU compute-idle for 79.8% and 48.8% of a training step in GS-Scale (batch size 1) and CLM (batch size 8), respectively, on a 28.2M-Gaussian scene. We present Graft, a host-offloading system that aligns gradient representation and scheduling with the per-primitive dependencies of sparse 3DGS training. Graft reduces each per-view appearance gradient from 48 to 6 FP32 values and fuses gradient reconstruction with host optimizer updates to reduce host memory traffic. It further overlaps host updates with backward computation and first-use appearance restoration with the subsequent forward pass. Across six scenes with up to 39.4M Gaussians, Graft achieves geometric-mean 
    
[^165]: 脉冲引导的蒸馏实现节能高效的多模态推理

    Spike-guided Distillation Enables Energy-Efficient Multimodal Reasoning

    [https://arxiv.org/abs/2612.28168](https://arxiv.org/abs/2612.28168)

    本文提出SpikeVLM端到端脉冲引导知识蒸馏框架，将大型视觉语言模型的连续多模态表征转化为脉冲神经网络的离散时间动态，从而实现节能高效的多模态推理。

    

    人工智能通过大型视觉语言模型（VLMs）在多模态理解方面取得了显著进展，这类模型将视觉和语言概念映射到共享的连续语义空间中。然而，这些模型底层的密集、同步矩阵乘法所需的巨大计算成本，从根本上限制了它们在实时、资源受限环境中的部署。相比之下，生物神经系统利用稀疏的、事件驱动的时间脉冲，以卓越的能效处理复杂的感官信息流。虽然脉冲神经网络（SNNs）复制了这种生物效率，但弥合现代VLMs的连续高维嵌入与SNNs离散时间动态之间的表征差距仍然是一项艰巨的科学挑战。在此，我们提出SpikeVLM，这是一个端到端的脉冲引导知识蒸馏框架，可将连续的多模态表征（摘要在此处被截断）

    arXiv:2612.28168v1 Announce Type: cross  Abstract: Artificial intelligence has achieved remarkable progress in multimodal understanding through large Vision-Language Models (VLMs), which map visual and linguistic concepts into shared, continuous semantic spaces. However, the immense computational cost of the dense, synchronous matrix multiplications underlying these models fundamentally restricts their deployment in real-time, resource-constrained environments. By contrast, biological nervous systems process complex sensory streams with exceptional energy efficiency using sparse, event-driven temporal spikes. While Spiking Neural Networks (SNNs) replicate this biological efficiency, bridging the representational gap between the continuous, high-dimensional embeddings of modern VLMs and the discrete temporal dynamics of SNNs remains a formidable scientific challenge. Here, we introduce SpikeVLM, an end-to-end spike-guided knowledge distillation framework that translates continuous multi
    
[^166]: 一流两任务：从类结构化流匹配中直接进行分类

    One Flow, Two Tasks: Direct Classification from Class-Structured Flow Matching

    [https://arxiv.org/abs/2612.28154](https://arxiv.org/abs/2612.28154)

    该论文利用类相关的源耦合与正则单纯形几何，使标签无关的速度网络仅需一次速度评估即可从条件均值中恢复类后验概率，实现无需逆ODE求解或额外分类头的直接分类器。

    

    对于线性插值，数据端点处的最小二乘速度目标等于图像减去在该图像条件下源的条件均值。在独立采样下，该均值是一个常数。我们利用类相关的源耦合，将这一恒等式转化为一种分类机制。一个与标签无关的速度网络与固定的高斯源组件配对，这些组件的均值构成一个正则单纯形。标签决定了类特定的源中心和端点目标，但并不作为网络的输入。从图像中减去最优的端点预测，即可得到类中心的后验加权均值。正则单纯形的几何结构使得类后验概率能够从该条件均值中被恢复出来，从而得到一个仅需一次速度评估的分类器，无需多步逆ODE求解，也无需额外学习的分类头。由于连续时间采样赋予零……

    arXiv:2612.28154v1 Announce Type: cross  Abstract: For linear interpolation, the least-squares velocity target at the data endpoint is the image minus the conditional mean of the source given that image. Under independent sampling, this mean is constant. We use class-dependent source coupling to turn this identity into a classification mechanism. A label-independent velocity network is paired with fixed Gaussian source components whose means form a regular simplex. Labels determine the class-specific source centres and endpoint targets, but are not inputs to the network. Subtracting the optimal endpoint prediction from an image yields the posterior-weighted mean of the class centres. The regular-simplex geometry allows class posterior probabilities to be recovered from this conditional mean, leading to a classifier that requires only one velocity evaluation, without a multi-step inverse ODE solve or an additional learned classification head. Since continuous time sampling assigns zero 
    
[^167]: 固定语言模型基准上 Pass@k 差异的有限样本推断

    Finite-Sample Inference for Pass@k Differences on Fixed Language Model Benchmarks

    [https://arxiv.org/abs/2612.28138](https://arxiv.org/abs/2612.28138)

    该论文提出了在固定基准上比较两个语言模型 Pass@k 差异的有限样本置信区间构造方法，仅依赖成功计数即可进行有效推断，并在尝试次数大于 R/2 或运行间存在依赖时仍能给出稳健的统计界限。

    

    我们在一个固定的问题集上比较两个语言模型，每个模型对每个问题进行 $R$ 次独立尝试。对于每个 $1\le k\le R$，我们给出了在 $k$ 次尝试内解决问题的平均概率之差的有限样本置信区间。通过引入分数权重，我们能够利用每次尝试的所有子集，而无需将 $R/k$ 向下取整。二元 $k$ 次尝试得分的方差恰好当 $2k\le R$ 时存在无偏估计；对于更大的 $k$，我们通过统计恰好被解决一次的问题数量来界定尝试重叠的影响。所得区间仅使用独立模型运行下的成功计数。对于成对抽取的情况，每个问题只需增加一个计数即可恢复基于完整配对的区间。我们针对配对信息丢失以及运行之间任意依赖性的情形分别给出了相应界限。在 1,060 道公开数学题目上，每个模型进行 128 次尝试，在独立性假设下，预算为 1 至 10 时的同时 95% 置信下界均为正。

    arXiv:2612.28138v1 Announce Type: cross  Abstract: We compare two language models on a fixed set of questions. Each model makes $R$ independent attempts per question. For every $1\le k\le R$, we give a finite-sample confidence interval for the difference in average probabilities of solving a question in $k$ attempts. Fractional weights let us use every subset of attempts without rounding $R/k$ down. The variance of a binary $k$-attempt score admits an unbiased estimate exactly when $2k\le R$. For larger $k$, we bound the effect of overlap by counting questions solved exactly once. The resulting intervals use only success counts under independent model runs. For paired draws, one additional count per question recovers the interval based on the full pairs. We give separate bounds for lost pairings and for arbitrary dependence between runs. On 1,060 public mathematics questions with 128 attempts per model, simultaneous 95% lower bounds are positive at budgets 1 through 10 under independen
    
[^168]: 液压凿岩机多类故障诊断

    Multi-Class Fault Diagnosis of Hydraulic Rock Drills

    [https://arxiv.org/abs/2612.28137](https://arxiv.org/abs/2612.28137)

    该研究提出一种结合梯度提升树、健康参考周期校准与MMD正则化分类器的液压凿岩机故障诊断系统，在PHM 2022挑战赛11类任务中将准确率提升至99.17%，并将跨机器差异从1.50降至0.58个百分点。

    

    本报告提出了一种面向液压凿岩机的故障诊断系统，针对PHM 2022会议数据挑战赛的11类分类任务。一个仅使用30个最具信息量的手工特征的梯度提升树分类器，在留一个个体交叉验证下达到了96.78%的平均准确率。为缓解机器之间的域偏移，我们增加了两个轻量级阶段：一是基于参考的校准，利用基准提供的20个健康参考周期来对齐每台测试机器的健康基线；二是两个针对主要混淆对F6/F7和NF/F4的成对MMD正则化分类器。这些阶段将准确率提升至99.02%，并将与四个主要误分类方向相关的错误减少了82%。在通过Optuna调优基础超参数后，完整系统达到99.17%的准确率。除了平均准确率之外，所提出的方法还将跨机器差异从1.50降低至0.58个百分点。

    arXiv:2612.28137v1 Announce Type: new  Abstract: This report presents a fault diagnosis system for hydraulic rock drills, addressing the 11-class classification task on the PHM 2022 Conference Data Challenge. A gradient-boosted tree classifier using only the 30 most informative hand-crafted features achieves a mean leave-one-individual-out accuracy of 96.78%. To mitigate the domain shift between machines, we add two lightweight stages: a reference-based calibration that aligns each test machine's healthy baseline using the 20 healthy reference cycles provided by the benchmark, and two pair-specific MMD-regularized classifiers targeting the dominant F6/F7 and NF/F4 confusion pairs. These stages raise the accuracy to 99.02% and reduce errors associated with the four dominant misclassification directions by 82%. With Optuna-tuned base hyper-parameters the full system reaches 99.17%. Beyond average accuracy, the proposed approach reduces cross-machine variability from 1.50 to 0.58 percenta
    
[^169]: 少量专家足矣：有限订阅下实现近最优的（隐私）在线学习

    A Few Experts Suffice: Near-Optimal (Private) Online Learning with Limited Subscriptions

    [https://arxiv.org/abs/2612.28113](https://arxiv.org/abs/2612.28113)

    该论文证明在专家建议的在线预测问题中，仅需订阅多对数级数量的专家即可在面对任意静态对手时实现近最优的遗憾 $\widetilde{O}(\sqrt{T})$，远少于此前经典结果所需的 $\widetilde{O}(\sqrt{T})$ 个订阅。

    

    基于专家建议的在线预测是序列决策与机器学习中的一个基本问题。在 $T$ 轮交互中面对 $N$ 个专家时，诸如乘性权重等标准算法相对于事后最优专家能够达到最优遗憾 $O(\sqrt{T\log N})$。我们提出这样一个问题：学习者需要使用多少个不同的专家才能达到近最优的遗憾？学习者可以观察所有专家的表现，但只能遵循其已订阅的专家，并可在这些专家之间自由切换。由于每次切换最多新增一个专家，关于有限切换次数的经典结果表明，$\widetilde{O}(\sqrt{T})$ 个订阅足以应对静态（oblivious）对手。我们证明远少于这一数量的订阅就足够了。我们提出了一个高效算法，在面对任意静态对手时实现 $\widetilde{O}(\sqrt{T})$ 的遗憾，同时仅需订阅多对数级数量的专家，尽管近最优遗憾需要多项式……

    arXiv:2612.28113v1 Announce Type: new  Abstract: Online prediction with expert advice is a fundamental problem in sequential decision making and machine learning. Over $T$ rounds with $N$ experts, standard algorithms such as multiplicative weights achieve the optimal regret $O(\sqrt{T\log N})$ relative to the best expert in hindsight. We ask: how many distinct experts must a learner use to achieve near-optimal regret? The learner observes the performance of all experts but may follow only those it has subscribed to, switching freely among them. Since each switch adds at most one new expert, classical results on limited switching imply that $\widetilde{O}(\sqrt{T})$ subscriptions suffice against an oblivious adversary.   We show that far fewer subscriptions suffice. We give an efficient algorithm that achieves regret $\widetilde{O}(\sqrt{T})$ against any oblivious adversary while subscribing to only polylogarithmically many experts, even though near-optimal regret requires polynomially 
    
[^170]: DECIDE基准：通话中的决策评估

    DECIDE Benchmark: Decision Evaluation in Calls

    [https://arxiv.org/abs/2612.28106](https://arxiv.org/abs/2612.28106)

    提出了DECIDE基准，用于评估音频决策模型在语音AI通话场景中直接利用声学信号进行决策的能力，相比传统级联ASR架构和昂贵的大型音频语言模型，提供了更高效经济的解决方案。

    

    语音AI呼叫系统正在迅速从基于脚本的交互式语音应答菜单转变为能够进行类人对话的更智能系统，并被广泛应用于银行、金融和医疗保健等面向客户的场景中。大多数语音AI系统采用级联架构，即由自动语音识别（ASR）模型将语音转录为文本，再基于转录文本进行下游决策。智能体从未直接利用音频信号，因此丢失了韵律和其他声学线索。目前的大型音频语言模型（LALM）虽然可以处理这些音频信号，但在成本和延迟方面都过于昂贵，而这两点在语音AI场景中至关重要。音频决策模型提供了一种更高效、更经济的方案，可将声学信号直接集成到语音AI系统中。我们提出了DECIDE，一个用于在接地任务上评估音频决策模型的基准。

    arXiv:2612.28106v1 Announce Type: new  Abstract: Voice AI call systems are rapidly transforming from scripted interactive voice response menus to smarter systems that can hold human-like conversations. They are getting widely adopted in customer-facing settings like banking, finance and healthcare. A majority of voice AI systems work on a cascaded architecture, where an automatic speech recognition (ASR) model transcribes the speech to text, and the downstream decisions are made using the transcribed text. The agent never makes use of the audio signals directly, thereby losing out on prosodic and other acoustic cues. The current LALMs can process these audio signals, but are way too expensive in terms of both cost and latency, which are of utmost importance in a voice AI setting. Audio decision models offer a more efficient and cheaper way to integrate acoustic signals directly in a voice AI system. We introduce DECIDE, a benchmark for evaluating audio decision models on grounded tasks
    
[^171]: 前沿视觉-语言模型在同一任务的不同表示形式上表现出参差不齐的性能

    Frontier Vision-Language Models Exhibit Jagged Performance Across Varied Representations of the Same Task

    [https://arxiv.org/abs/2612.28098](https://arxiv.org/abs/2612.28098)

    该论文构建了一个机制丰富的迷宫评测平台，发现前沿视觉-语言模型在文本表示的迷宫任务中几乎全部成功，但在视觉表示下成功率骤降，揭示了模型性能在同一任务不同表示形式间的剧烈波动。

    

    在交互环境中评估前沿AI智能体，不仅需要评估其达成目标的能力，还需评估它们如何解读观察、执行动作以及应对不断变化的环境状态。我们开发了一个机制丰富的迷宫实验平台，用以探究交互环境中的多步规划与动作执行能力。基于15个迷宫，我们评估了三个前沿模型（Claude Opus 5.5、GPT-6 Astra 和 Kimi K3）在五种表示形式下的表现：基于坐标的自然语言、ASCII、JSON、2D俯视图像和3D第一人称观察接口。在共225个回合的测试中，模型在文本观察下解决了132/135的迷宫，但在视觉观察下仅解决了53/90，且不同模型与不同视觉接口之间存在显著差异。轨迹层面的分析揭示了总体成功率所无法捕捉的失败模式，包括机制交互失败、重复导航和低效的路径选择。即使模型实现……（原文在此处截断）

    arXiv:2612.28098v1 Announce Type: cross  Abstract: Evaluating frontier AI agents in interactive environments requires assessing not only their ability to reach a goal, but also how they interpret observations, execute actions, and respond to changing environmental states. We develop a mechanism-rich maze substrate to probe multi-step planning and action execution in an interactive environment. Using 15 mazes, we evaluate three frontier models (Claude Opus 5.5, GPT-6 Astra, and Kimi K3) across five representations: coordinate-based natural language, ASCII, JSON, 2D top-down images, and 3D egocentric observation interfaces. Across 225 episodes, models solve 132/135 under textual observations but only 53/90 under visual observations, with substantial differences between models and visual interfaces. Trajectory-level analysis reveals failures in mechanism interaction, repetitive navigation, and inefficient route selection that aggregate success rates do not capture. Even when models achiev
    
[^172]: 面向表格基础模型的监督阶梯

    The Supervision Ladder for Tabular Foundation Models

    [https://arxiv.org/abs/2612.28081](https://arxiv.org/abs/2612.28081)

    该论文提出“监督阶梯”框架，将表格基础模型的监督目标从硬标签到后验预测分布统一组织，理论分析揭示了按行后验预测目标可能反而放大平均梯度方差，并证明更丰富的监督目标可将所需训练更新次数减少至多 5.9 倍。

    

    为表格基础模型生成预训练表格的模拟器，可以使用对隐藏变量（例如潜在特征或生成该表格的机制）取平均的概率来进行监督，而非使用硬标签。我们将这些监督目标组织成一个“监督阶梯”——从硬标签到后验预测分布——并展示了如何通过复用模拟器自身的采样，以极少的样本攀登这一阶梯。由于训练会对许多查询行的梯度取平均，一个对每一行而言噪声更小的目标，反而可能使平均后的梯度噪声更大。当每一行的目标保留完整的模型输入并对相同的模拟器变量取平均时，这种情况不会发生；但按行的后验预测目标可能使方差最多提高 $(q+1)^2/(4q)$ 倍（其中 $q$ 为查询行数）。在离散先验下，在不考虑其成本的前提下，更丰富的监督目标可将所需的更新次数最多减少 5.9 倍。然而在 1,000 行的表格上，按行的……（摘要原文截断）

    arXiv:2612.28081v1 Announce Type: new  Abstract: Simulators that generate pretraining tables for tabular foundation models can supervise with probabilities that average over hidden variables, such as latent features or the mechanism that generated the table, instead of hard labels. We organize these targets into a supervision ladder, from the hard label to the posterior predictive distribution, and show how to climb it with few samples by reusing the simulator's own draw. Because training averages gradients over many query rows, a target that is less noisy for every row can still make the averaged gradient noisier. This cannot happen when every row's target keeps the full model input and averages over the same simulator variables, but rowwise posterior predictive targets can raise the variance by up to a factor $(q+1)^2/(4q)$ for $q$ queries. On a discrete prior, richer targets cut the updates needed by up to $5.9\times$ before accounting for their cost. Yet on 1,000-row tables a rowwi
    
[^173]: 无金标评判：LLM评判器准确性的无金标估计及其失效模式

    Judging Without Gold: Gold-Free Estimation of LLM-Judge Accuracy and Its Failure Modes

    [https://arxiv.org/abs/2612.28080](https://arxiv.org/abs/2612.28080)

    该论文提出利用Dawid-Skene估计方法，仅凭多个LLM评判器之间的分歧模式即可在无金标准标签的情况下估计各评判器的准确性与失效模式，并证明五个多样化评判器标注约400个条目即可高精度恢复评判器性能。

    

    LLM评判器是规模化评估的依托，但评判器自身的准确性通常只是被宣称而非被测量，因为金标准标签恰恰是该评判器本应取代的对象。经典众包研究提供了一条出路：当多名评判者对相同条目进行标注时，Dawid-Skene估计能够仅凭分歧模式恢复每位评判者的混淆矩阵、类别先验概率以及质量加权的标签。我们研究了这一方法在何种条件下才能可信地迁移到LLM评判器面板。跨面板规模、条目数量和类别分布的模拟实验表明：五个多样化的评判器在400个条目上能以平均±0.026的误差恢复灵敏度与特异性；在固定标注预算下，四到五个多样化评判器标注更多条目的效果优于十个评判器标注更少条目。在一个对400条智能体轨迹进行评估的真实五评判器面板实验中（这些轨迹的金标准标签由构造方式天然存在），无金标估计精确地识别出了一个“逢事必标”的失效评判器（估计特异性为0.000，而真实值为0.00……

    arXiv:2612.28080v1 Announce Type: new  Abstract: LLM judges are how evaluation scales, but the judges' own accuracy is usually asserted rather than measured, because gold labels are exactly what the judge was meant to replace. Classical crowdsourcing offers a way out: when several judges label the same items, Dawid-Skene estimation recovers each judge's confusion matrix, the class prevalence, and quality-weighted labels from the disagreement pattern alone. We ask when that transfer to LLM judge panels can be trusted. Simulations across panel sizes, item counts and prevalences show that five diverse judges over 400 items recover sensitivity and specificity to +/-0.026 on average, and that under a fixed label budget, four to five diverse judges on more items beat ten judges on fewer. On a real five-judge panel over 400 agent trajectories whose gold labels exist by construction, the gold-free estimates expose a flag-everything judge exactly (estimated specificity 0.000 against a true 0.00
    
[^174]: 架构在起作用：为什么自然语言推理（NLI）去偏结果无法泛化

    The Architecture Was Doing the Work: Why NLI Debiasing Results Do Not Generalise

    [https://arxiv.org/abs/2612.28077](https://arxiv.org/abs/2612.28077)

    本文通过44个受控实验证明，NLI去偏方法的效果主要取决于模型架构而非方法本身的质量——在ELECTRA-small上所有去偏干预完全无效，方法排名在不同语料库间甚至呈负相关，而在RoBERTa-base上方法才表现出真实且稳定的效果。

    

    NLI去偏研究通常在单一架构和单一数据集上评估干预措施，留下了一个未经检验的关键假设：性能提升究竟反映的是方法本身的质量，还是模型容量？我们进行了44个受控实验：在两个架构截然不同的模型（ELECTRA-small、RoBERTa-base）和两个语料库（SNLI、MNLI）上应用十一种去偏策略，并在完全相同的条件下进行，全程采用Wilson 95%置信区间。在域内准确率达到87.4%的ELECTRA-small上，去偏完全失败：所有十种去偏干预措施在HANS上的表现均落在基线置信区间内（变异系数CoV = 0.75%）。在RoBERTa-base上，各方法表现出真实的敏感性（CoV = 10.76%，约为前者的14倍），但中位数干预在SNLI上呈现出OOD准确率下降的趋势，未达到常规显著性水平（Wilcoxon p=0.065），且ELECTRA的方法排名在各语料库之间呈负相关（Spearman ρ=-0.42），而RoBERTa则保持稳定。

    arXiv:2612.28077v1 Announce Type: new  Abstract: NLI debiasing research evaluates interventions on single architectures and datasets, leaving a critical assumption untested: do improvements reflect method quality or model capacity? We run 44 controlled experiments: eleven debiasing strategies across two architecturally distinct models (ELECTRA-small, RoBERTa-base) and two corpora (SNLI, MNLI), under identical conditions with Wilson 95% confidence intervals throughout. On ELECTRA-small, which achieves 87.4% in-domain accuracy, debiasing fails completely: all ten debiasing interventions fall within the baseline confidence interval on HANS (CoV = 0.75%). On RoBERTa-base, methods show genuine sensitivity (CoV = 10.76%, approximately 14$\times$ higher), yet the median intervention trends toward degrading OOD accuracy on SNLI, short of conventional significance (Wilcoxon $p=0.065$), and method rankings across corpora are anti-correlated for ELECTRA (Spearman $\rho=-0.42$) but stable for RoBE
    
[^175]: 基于DEN子空间上Rayleigh-Ritz方法的光子晶体能带结构快速计算

    Fast Band Structure Calculation of Photonic Crystals via Rayleigh-Ritz Method on DEN Subspace

    [https://arxiv.org/abs/2612.28068](https://arxiv.org/abs/2612.28068)

    该论文提出了一种基于深度特征空间网络（DEN）的光子晶体能带快速求解方法，通过预测子空间并引入Bloch自适应融合层，利用Rayleigh-Ritz投影计算特征对，从而避免了直接回归特征值在能带简并处正则性恶化的问题。

    

    光子晶体（PCs）是具有周期性结构的材料，在光通信、滤波和光晶体管等领域有着重要应用。其分析与设计需要反复求解参数化的特征值问题。利用深度特征空间网络（Deep Eigenspace Network, DEN），我们开发了一种用于光子能带结构计算的快速求解器。该求解器并非直接回归特征值（特征值的正则性在能带简并附近会恶化），而是预测一个子空间，并通过Rayleigh-Ritz投影来计算特征对。为了处理布洛赫波矢——它进入微分算子的方式与材料参数不同——我们引入了一种布洛赫自适应融合层，将其直接融入DEN的谱混合算子中。所得的特征向量还可用于计算基于投影残差的无参考（reference-free）指标。数值结果表明，该方法在分布内具有很高的精度，并在分布外具有很强的泛化能力（原文此处截断）。

    arXiv:2612.28068v1 Announce Type: cross  Abstract: Photonic crystals (PCs) are periodically structured materials with important applications such as optical communications, filtering, and optical transistors. Their analysis and design require repeated solutions of parameterized eigenvalue problems. Using the Deep Eigenspace Network (DEN), we develop a fast solver for photonic band structure calculations. Rather than directly regressing eigenvalues, whose regularity deteriorates near band degeneracies, the solver predicts a subspace and computes the eigenpairs through a Rayleigh-Ritz projection. To account for the Bloch wave vector, which enters the differential operator differently from the material parameters, we introduce a Bloch-adaptive fusion layer that incorporates it directly into the spectral mixing operator of DEN. The eigenvectors can also be used to compute reference-free indicators based on projected residuals. Numerical results show high in-distribution accuracy, strong ou
    
[^176]: 比完美匹配更好？Soft-DTW散度何时会奖励失真

    Better Than a Perfect Match? When Soft-DTW Divergences Reward Distortion

    [https://arxiv.org/abs/2612.28056](https://arxiv.org/abs/2612.28056)

    论文证明Soft-DTW散度在标准平方欧氏代价下可能奖励失真的预测而非精确匹配，且不存在温度无关的光滑代价能保证普通散度在所有温度下的非负性，但温度匹配的对数修正可以恢复这一保证。

    

    Soft-DTW散度被提出用于容忍时间上的错位，同时确保精确匹配能够获得最低损失。然而，本文证明在标准平方欧氏代价下，普通散度与尖锐散度反而可能奖励失真的预测。利用仅含十个时间点的简单严格递增信号，我们展示了两种不同的失效情形：精确匹配可能是一个严格局部极小值，却被另一个信号所超越；或者它可能是一个鞍点，此时任意微小的失真都会降低两种损失。我们进一步将这些构造推广到更长的序列。在有限、对称、相等时为零的非负基础代价中，我们证明实数轴上不存在任何与温度无关的非零光滑代价能够在所有温度下保证普通散度的非负性，而与温度相匹配的对数修正则可以恢复这一保证。对于尖锐散度，即使在……（摘要原文在此处被截断）

    arXiv:2612.28056v1 Announce Type: new  Abstract: Soft-DTW divergences were introduced to tolerate temporal misalignment while ensuring that exact matches receive the lowest loss. Here, we show that both the ordinary and sharp divergences can instead reward distorted predictions under the standard squared Euclidean cost. Using simple, strictly increasing signals with only ten time points each, we demonstrate two distinct failures: an exact match can be a strict local minimum yet be outperformed by a different signal, or it can be a saddle point where arbitrarily small distortions reduce both losses. We further generalize these constructions to longer sequences. Among finite, symmetric, nonnegative ground costs vanishing at equality, we show that no nonzero temperature-independent smooth cost on the real line guarantees ordinary divergence nonnegativity across all temperatures, whereas a temperature-matched logarithmic correction restores this guarantee. For the sharp divergence, even at
    
[^177]: SAKI-RL：面向激进强化学习rollout的核无关采样时刻对齐

    SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts

    [https://arxiv.org/abs/2612.28051](https://arxiv.org/abs/2612.28051)

    SAKI-RL将rollout引擎的角色限定为提议候选token，由目标验证器决定哪些token进入训练，使训练数据分布与提议者引擎无关，从而允许使用更小、量化或过时的引擎激进地加速rollout生成而不改变训练数据。

    

    面向大语言模型的强化学习（RL）将大部分时间花费在生成rollout上。标准系统把两个相互耦合的任务放在同一个rollout引擎中：执行生成所需的计算，以及决定训练数据的分布。因此，更小规模、量化或过时的rollout引擎会改变训练数据，而事后加权无法从全部失败的组中提取训练信号。然而，模型生成完整正确轨迹的能力与其作为局部token提议者的价值之间存在显著分离。我们提出SAKI-RL，它将rollout引擎限定为仅提议候选token，而由目标验证器控制哪些token进入训练。当验证器与训练器一致且仅依赖于已确定的前缀时，rollout分布与提议者无关，从而将引擎的不匹配转化为一个纯粹的成本变量。我们证明了事后加权存在方差-偏差下界和指数级差距，并构建了一个最优……

    arXiv:2612.28051v1 Announce Type: cross  Abstract: Reinforcement learning (RL) for large language models spends most of its time generating rollouts. Standard systems place two coupled jobs inside one rollout engine: performing the computation required for generation and determining the training data distribution. Smaller, quantized, or stale rollouts therefore alter training data, while post-hoc weighting cannot extract signal from all-fail groups. Yet a model's ability to generate complete correct trajectories separates sharply from its value as a local token proposer. We introduce SAKI-RL, which restricts the rollout engine to proposing candidate tokens while a target verifier controls which tokens enter training. When the verifier matches the trainer and depends only on the committed prefix, the rollout distribution is independent of the proposer, turning mismatch into a cost variable. We prove a variance-bias floor and exponential gap for post-hoc weighting, and construct an optim
    
[^178]: PROPEL：面向自回归蛋白质语言模型的全局进化潜变量

    PROPEL: Global Evolutionary Latents for Autoregressive Protein Language Models

    [https://arxiv.org/abs/2612.28043](https://arxiv.org/abs/2612.28043)

    PROPEL提出了一种自回归蛋白质语言模型，通过迭代变分优化推断出目标特异性的全局进化潜变量，并经由交叉注意力注入每个解码器层，从而将家族级进化信息与词元级序列建模分离，同时可整合未标记同源序列与有限的适应度监督。

    

    自回归蛋白质语言模型能够捕捉丰富的序列规律，但仅通过共享模型参数和词元级隐藏状态隐式地表示蛋白质家族信息。我们提出了PROPEL（通过优化进化潜变量上的后验实现蛋白质重定向），这是一种带有紧凑全局进化上下文表示的自回归蛋白质语言模型，该表示与局部自回归建模互为补充。一个针对特定目标的潜状态在整个序列间共享，并通过交叉注意力注入到每个解码器层中，从而将持久的家族级信息与词元级序列计算分离开来。该潜变量通过迭代变分优化进行推断，无需编码器，同时在推理阶段主干网络保持冻结。这一表示为整合未标记的同源序列和有限的适应度监督提供了一个可复用的接口，同时保留了单一的自回归建模方式。

    arXiv:2612.28043v1 Announce Type: new  Abstract: Autoregressive protein language models capture rich sequence regularities, but represent protein family information implicitly through shared model parameters and token-level hidden states. We introduce PROPEL (Protein Retargeting by Optimized Posterior over Evolutionary Latents), an autoregressive protein language model with a compact global representation of evolutionary context that complements local autoregressive modeling. A target-specific latent state is shared across the sequence and injected into every decoder layer through cross-attention, separating persistent family-level information from token-level sequence computation. The latent is inferred through iterative variational optimization without an encoder, while the backbone remains frozen at inference time. This representation provides a reusable interface for incorporating both unlabelled homologs and limited fitness supervision, while preserving a single autoregressive mod
    
[^179]: 不要把所有的信任都放在一个桶里：面向高维贝叶斯优化的保持支持域的LLM引导重启方法

    Don't Put All Your Trust in One Bucket: Support-Preserving LLM-Guided Restarts for High-Dimensional Bayesian Optimization

    [https://arxiv.org/abs/2612.28041](https://arxiv.org/abs/2612.28041)

    该论文提出Bucket-TRBO框架，在高维贝叶斯优化中仅让LLM负责提出候选探索区域以引导初始化和重启，同时保持对完整搜索空间的支持覆盖，从而在利用LLM语义先验的同时，通过经过验证的目标观测来规避LLM指导可能不完整或误导的风险。

    

    高维科学设计对于材料发现和配方优化至关重要，但通常只允许进行数十到数百次昂贵的评估，这使得很难从稀疏的初始观测中定位有前景的区域。大型语言模型（LLM）可以在此阶段提供有用的语义指导，但这种指导可能不完整或具有误导性。我们提出了Bucket-TRBO，一种语义先验引导的重启框架，它在保持对整个搜索空间的支持覆盖的同时，利用LLM提出候选区域，而不是预测目标值或做出直接的优化决策。该框架结合了LLM引导的桶提议、经过验证的目标观测以及全局探索，以自适应地选择重启位置。LLM的指导仅限于在初始化和重启时选择要探索的区域，而代理建模、采集函数优化和信任域自适应仍然基于目标观测进行（原文摘要在此处截断）。

    arXiv:2612.28041v1 Announce Type: new  Abstract: High-dimensional scientific design is central to materials discovery and formulation optimization, but often permits only tens to hundreds of expensive evaluations, making it difficult to localize promising regions from sparse initial observations. Large language models (LLMs) can provide useful semantic guidance at this stage, but such guidance may be incomplete or misleading. We introduce Bucket-TRBO, a semantic-prior-guided restart framework that preserves support over the full search space while using LLMs to propose candidate regions rather than predict objective values or make direct optimization decisions. It combines LLM-guided bucket proposals, verified objective observations, and global exploration to adaptively select restart locations. LLM guidance is limited to selecting regions to explore at initialization and restart, while surrogate modeling, acquisition optimization, and trust-region adaptation remain grounded in objecti
    
[^180]: 先标记，后清扫：LLM智能体中前缀缓存下的上下文编辑调度

    Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents

    [https://arxiv.org/abs/2612.28038](https://arxiv.org/abs/2612.28038)

    该论文提出LazySweep算法，将LLM智能体上下文中失效内容的清理建模为价格动态变化的租买问题，通过在累计缓存租金达到当前重新计算价格时执行清扫，实现了接近事后最优调度的成本节省。

    

    LLM智能体在每次调用时都需要处理其完整上下文，而前缀缓存使这一过程变得经济可行：位于未变化前缀之后的token成本仅为重新计算token的1/10到1/50。智能体框架通常仍用占位符替换旧的工具结果，但每一次编辑都会迫使其后的上下文被重新计算。编辑频率往往是一个手动设置的常数，而现有证据相互矛盾：一项研究中掩码技术使编码智能体的成本减半，但在其他研究中却使其上升。目前尚无任何时间规则在真实会话上与事后最优调度进行过比较。像CADOC那样将标记（识别哪些内容已失效）与清扫（决定何时移除它们）分离，使清扫成为一个价格不断变化的租买问题。一个失效的token在每次调用时都会产生缓存读取租金，而一次清扫则需支付重新计算其所保留全部内容的费用。我们计算了事后精确的最优调度，并提出了LazySweep，当已支付的租金达到当前价格时即执行一次清扫。对于完全清扫，其成本为$2(1……

    arXiv:2612.28038v1 Announce Type: cross  Abstract: LLM agents process their full context on each call, and prefix caching makes this affordable: a token behind an unchanged prefix costs 10-50x less than a recomputed one. Agent harnesses still replace old tool results with stubs, but every edit forces the context after it to be recomputed. How often to edit is a hand-set constant, and the evidence conflicts: masking halves a coding agent's cost in one study and raises it in others. No timing rule has yet been compared with the optimal schedule in hindsight on real sessions. Separating marking (what is dead) from sweeping (deciding when to remove them), as CADOC does, makes sweeping a rent-or-buy problem with a changing price. A dead token incurs a cache-read rent at every call, and a sweep pays to recompute everything it retains. We compute the exact optimal schedule in hindsight and propose LazySweep, which sweeps once the rent paid reaches the current price. For full sweeps it is $2(1
    
[^181]: 小语言模型能在“工作中学到多少？衡量笔记、检索与LoRA在工具使用中的学习潜力

    How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use

    [https://arxiv.org/abs/2612.28037](https://arxiv.org/abs/2612.28037)

    该研究构建了一个评估协议，测量六个小参数量语言模型在完美反馈下通过自写笔记、检索示例和LoRA微调三种方式学习工具使用任务的最大潜力，发现微调能教会原本无法解决多轮任务的模型，而笔记和检索示例对其无效。

    

    小型端侧语言模型会遇到不熟悉的工具，而且往往无法将数据发送出去进行再训练，因此它们必须“在工作中学习”。这类学习此前主要在大模型中被研究，且通常每次只研究一种方法。我们构建了一个评估协议，测量了六个小模型（标称参数量0.8B–1.7B）的学习潜力：即在反馈完全完美的情况下，每个模型最多能获得多少提升。每个模型练习1,200个多轮工具使用任务，这些任务基于Berkeley函数调用排行榜（BFCL）的工具构建，但并非其原有问题，模型通过自写笔记、检索示例或微调（LoRA）进行学习，同时一个完美的评判者要么展示答案，要么只告知是否成功。我们在未见过的任务和BFCL上使用配对测试进行检验，并发布了任务、代码和结果。首先，学习效果取决于模型是否已经能够解决多轮任务：三个原本无法解决的模型从笔记或检索示例中几乎学不到任何东西，但微调教会了它们；在其余模型中，LF（摘要在此处截断）

    arXiv:2612.28037v1 Announce Type: cross  Abstract: Small on-device language models meet unfamiliar tools and often cannot send data away for retraining, so they would have to learn on the job. Such learning has mostly been studied in large models, one method at a time. We build an evaluation protocol and measure the learning potential of six small models (0.8B-1.7B nominal parameters): the most each gains when feedback is perfect. Each practises 1,200 multi-turn tool-use tasks built on the Berkeley Function Calling Leaderboard's (BFCL) tools but not its questions, learning by self-written notes, retrieved examples or fine-tuning (LoRA), while a perfect judge shows the answer or says only whether it succeeded. We test on unseen tasks and BFCL with paired tests, and release tasks, code and results. First, learning depends on whether a model can already solve a multi-turn task: three that could not learned almost nothing from notes or examples, but fine-tuning taught them; of the rest, LF
    
[^182]: 匹配结果悖论：可验证强化学习中信用分配的极小极大拓扑

    The Matched-Outcome Paradox: Minimax Topologies for Credit Assignment in Verifiable RL

    [https://arxiv.org/abs/2612.28033](https://arxiv.org/abs/2612.28033)

    该论文证明在可验证奖励强化学习中，成功率、奖励方差等结果统计量并不能决定策略梯度的学习速度，真正决定学习效率的是任务中尚未确定的基元数量（即信用分配结构），并据此提出以“奖励跃迁阶”刻画的极小最优任务拓扑。

    

    在具有可验证奖励的强化学习中，一组训练任务通常根据其正确性结果的统计量来评判。我们证明，成功率、奖励方差以及混合结果的采样组所占比例并不能决定策略梯度学习的快慢。在一个选择器模型中，阶为 $h$ 的任务由 $h$ 个基元组成，每个基元需要在 $d$ 个候选中做出选择；当所有选择都正确时任务必然成功，否则以固定概率偶然成功。在均匀初始化下，对于每个固定的任务阶数 $h$，这三个结果统计量都收敛到与 $h$ 无关的极限，而总体梯度流却需要 $\Theta(d^h)$ 的时间。真正重要的是任务在被训练时还有多少个基元尚未确定。对于一个相等任务家族，我们定义了奖励跃迁阶 $k$，即在最佳排序下任一阶段引入的新基元的最大数量

    arXiv:2612.28033v1 Announce Type: new  Abstract: In reinforcement learning with verifiable rewards, a pool of training tasks is often judged by the statistics of its correctness outcomes. We show that the success rate, the reward variance, and the fraction of sampled groups with mixed outcomes do not determine how fast policy gradient learns. In a selector model, a task of order $h$ consists of $h$ primitives, each requiring a choice among $d$ candidates; it succeeds with certainty when all choices are correct and otherwise succeeds by chance with a fixed probability. At uniform initialization, for every fixed task order $h$, the three outcome statistics converge to limits independent of $h$, while the population gradient flow takes time $\Theta(d^h)$. What matters is how many primitives of a task are still unknown when it is trained. For a family of equality tasks, we define the reward-leap order $k$, the largest number of new primitives introduced at any stage under the best ordering
    
[^183]: 通过持久分布视角实现可扩展的拓扑聚类

    Scalable Topological Clustering through the Lens of Persistent Distributions

    [https://arxiv.org/abs/2612.28022](https://arxiv.org/abs/2612.28022)

    提出持久循环支撑表示（PCSR）框架，将PH约简中自然产生的代表性循环建模为支撑顶点上的持久分布，从而避免计算昂贵的霍奇拉普拉斯算子，实现简单且可扩展的拓扑聚类。

    

    拓扑聚类将点云划分为不同的集合，每个集合对应一种拓扑结构，如环或高维空腔。这要求点的表示能够编码持久同调（PH）所发现的多尺度结构。现有方法依赖于PH之后的霍奇拉普拉斯（Hodge Laplacian）计算，由于单纯形空间庞大以及点云结构复杂性高，导致时间复杂度很高。为了克服这一计算瓶颈，我们提出了持久循环支撑表示（Persistent Cycle Support Representation, PCSR），这是一个简单且可扩展的框架，通过分布的视角重新表述拓扑聚类。PCSR不再依赖单纯形空间中计算繁重的霍奇拉普拉斯算子，而是复用在PH约简过程中自然产生的代表性循环，并将其建模为支撑顶点上的持久分布。通过利用共享的分布核，PCSR可以计算所有（注：原文摘要在此处截断）……

    arXiv:2612.28022v1 Announce Type: new  Abstract: Topological clustering partitions a point cloud into distinct sets, each corresponding to a topological structure like a loop or high-dimensional void. This requires point representations to encode the multiscale structures found by persistent homology (PH). Existing methods rely on post-PH Hodge Laplacian computations, introducing high time complexity due to massive simplex spaces and high structural complexity of point cloud.   To overcome this computational bottleneck, we propose Persistent Cycle Support Representation (PCSR), a simple and scalable framework that reformulates topological clustering through a distributional perspective. Instead of relying on computationally heavy Hodge Laplacian operators in simplex space, PCSR reuses the representative cycles naturally produced during PH reduction and models them as persistent distributions over their supporting vertices. By leveraging a shared distributional kernel, PCSR computes all
    
[^184]: 宽神经网络是否偏好相同的训练数据？

    Do Wide Neural Networks Prefer the Same Training Data?

    [https://arxiv.org/abs/2612.28017](https://arxiv.org/abs/2612.28017)

    研究发现宽神经网络在大宽度下对不同训练数据子集的偏好表现出跨架构的稳定性，其中架构的改变对数据集排名破坏最大，而已经很宽的模型之间改变宽度破坏最小。

    

    我们研究了神经网络的宽度如何影响哪些训练数据集表现更好。我们的主要实验在每个任务的公共训练池中抽取等大小、类别匹配的 Fashion-MNIST、Covertype 和 CIFAR-10 随机子集进行比较。在全连接、卷积和 Transformer 等架构中，模型在大宽度下表现出大致稳定的数据集偏好，其中 Transformer 的估计噪声更大。在 CIFAR-10 上使用数据增强训练的 ResNet-18 也呈现相同的模式。在对多次训练运行取平均后，宽模型在哪些子集能提升单个测试样本正确标签置信度这一问题上达成一致。在随机抽取的 Fashion-MNIST 和 Covertype 子集中，架构的改变平均而言对数据集排名的破坏最大，而在已经很宽的模型之间改变宽度对排名的破坏最小。在 Covertype 上，优化器的改变比局部超参数的改变对排名的破坏更大；而在 Fashion-MNIST 上两者的影响相似。

    arXiv:2612.28017v1 Announce Type: new  Abstract: We study how neural-network width affects which training datasets perform better. Our main experiments compare equal-size, class-matched random subsets of Fashion-MNIST, Covertype, and CIFAR-10 drawn from a common training pool for each task. Across dense, convolutional, and transformer architectures, models exhibit approximately stable dataset preferences at large widths, with noisier estimates for transformers. The same pattern holds for ResNet-18 trained with data augmentation on CIFAR-10. After averaging over training runs, wide models agree on which subsets increase confidence in the correct label for individual test examples. Among random Fashion-MNIST and Covertype subsets, architecture changes disrupt dataset rankings most on average and width changes among already-wide models disrupt them least. Optimizer changes disrupt rankings more than local hyperparameter changes on Covertype; the two have similar effects on Fashion-MNIST. 
    
[^185]: 引导、优化与选择：通过在线强化学习使生成式策略适应机器人操作

    Steer, Refine, and Select: Adapting Generative Policies for Robot Manipulation via Online RL

    [https://arxiv.org/abs/2612.28005](https://arxiv.org/abs/2612.28005)

    提出SRS在线强化学习框架，在保持基础生成式策略不变的前提下，通过引导、优化和选择等辅助模块提升机器人操作性能，突破了以往冻结策略方法受限于基础策略分布的性能瓶颈。

    

    预训练的机器人策略通常从演示数据中获得其能力，因此通过监督微调将此类策略适应到特定任务时，其性能始终受限于收集成本高昂的演示数据。基于任务奖励的强化学习（RL）消除了这种对演示数据的依赖，但使用RL训练机器人策略在计算上代价高昂且不稳定，尤其是对于基于生成模型的策略。最近的方法通过冻结给定策略并使用RL训练一个单独的模块来规避这一困难。然而，现有方法受限于基础策略已学习到的分布，性能提升有限。在本文中，我们提出了Steer、Refine和Select（SRS），这是一种新的面向机器人策略的在线RL框架，它保持基础策略完好无损，并通过辅助模块对其进行改进。SRS不仅采用了以往方法中的引导方式，还……

    arXiv:2612.28005v1 Announce Type: cross  Abstract: Pretrained robot policies typically acquire their competence from demonstrations, so adapting such policies to specific tasks by supervised fine-tuning remains bounded in performance by demonstration data, which is expensive to collect. Reinforcement learning (RL) from task rewards removes such dependence on demonstrations, but training robot policies with RL is computationally expensive and unstable, particularly for those based on generative models. Recent approaches circumvent this difficulty by keeping a given policy frozen and training a separate module with RL. However, the current methods are restricted to the distribution the base policy has learned, yielding limited performance improvement. In this paper, we propose Steer, Refine, and Select (SRS), a new online RL framework for robot policies, which leaves the base policy intact and improves it with supporting modules. SRS adopts not only steering, as in previous methods, but 
    
[^186]: 面向双臂操作的时间对齐仿真-真实协同训练与受保护执行

    Time-Aligned Sim-Real Co-Training and Guarded Execution for Dual-Arm Manipulation

    [https://arxiv.org/abs/2612.27965](https://arxiv.org/abs/2612.27965)

    该论文提出PeaceVLA多任务双臂操作策略，通过扩充经过成功率校验的脚本化专家数据、将真实示范时间对齐到合成数据并平均多种子权重、以及加入动作块重采样与停滞恢复的保护层三项改进，在RoboSynChallenge 2026预评估中于47支队伍中排名第6。

    

    我们提出了PeaceVLA，这是我们参加RoboSynChallenge 2026决赛阶段的参赛方案。它是一个针对十项双臂任务的单一多任务π₀.₅策略，在合成示范与真实示范上联合训练，并对已发布的基线做了三处改动。首先，我们在已发布的10,000条示范数据基础上增加了13,082条脚本化专家示范，采用更广泛的随机化设置，且随机化在单个回合内保持固定。只有当专家在官方评估种子上保持其成功率时，该随机化配置才会被接受。其次，将600条真实示范映射到合成数据的时间基准上，压缩两倍并以与合成数据相同的频率进行采样，随后在权重空间中对四个训练种子进行平均。第三，增加一个保护层，对每个动作块进行重采样、混合和限制，并从停滞状态中恢复。在官方预评估中，我们仅用合成数据训练的初步模型在47支队伍中排名第6，成功率为56.3%，得分为4

    arXiv:2612.27965v1 Announce Type: cross  Abstract: We present PeaceVLA, our entry to the final phase of RoboSynChallenge 2026. It is a single multitask $\pi_{0.5}$ policy for the ten bimanual tasks, trained jointly on synthetic and real demonstrations, with three changes to the released baseline. First, we add 13,082 scripted expert episodes to the 10,000 released ones, with wider randomization that stays fixed within an episode. A randomization profile is accepted only if the experts keep their success rate on the official evaluation seeds. Second, the 600 real demonstrations are mapped onto the time base of the synthetic data, compressed twofold and sampled as often as synthetic data. Four training seeds are then averaged in weight space. Third, a guard layer resamples, blends and limits every action chunk and recovers from stalls. In the official preliminary evaluation, our preliminary model, trained on synthetic data alone, ranked 6th of 47 teams with 56.3% success and a score of 4
    
[^187]: 谱能量分配赋能时间序列预测中的无源域自适应

    Spectral Energy Allocation Enables Source-Free Domain Adaptation in Time Series Forecasting

    [https://arxiv.org/abs/2612.27960](https://arxiv.org/abs/2612.27960)

    该论文提出谱能量分配（SEA）模式，通过拆分目标输入构建自监督短期预测任务生成高质量伪标签，并解决其局部监督的局限，首次实现了时间序列预测任务中的无源域自适应。

    

    无源域自适应（SFDA）旨在将预训练的源模型适配到无标签的目标域，而无需访问源数据。然而，现有的SFDA研究主要集中在分类任务上，对于时间序列预测（TSF）——一个具有连续输出和复杂时序依赖关系的本质不同的问题——很大程度上尚未被探索。在这项工作中，我们识别了SFDA在TSF中的独特特征和关键挑战：1）预测标签对应于同一底层信号的未来时间段，这使我们能够拆分目标输入并构建自监督学习任务，从而训练一个准确的短期预测模型来提供高质量的伪标签；2）然而，对于长程源模型适配而言，这种监督本质上仍是局部的而非全局的。为了填补这一空白，我们提出了谱能量分配（SEA）模式的概念，该模式定义在短-长……

    arXiv:2612.27960v1 Announce Type: cross  Abstract: Source-free domain adaptation (SFDA) adapts a pre-trained source model to an unlabeled target domain without access to source data. However, existing SFDA studies have predominantly focused on classification tasks, leaving time series forecasting (TSF), a fundamentally different problem with continuous outputs and complex temporal dependencies, largely unexplored. In this work, we identify unique characteristics and key challenges of SFDA in TSF: 1) forecasting labels correspond to future temporal segments of the same underlying signal, enabling us to split target input and construct a self-supervised learning task, thereby training an accurate short-term forecasting model to provide high-quality pseudo-labels; 2) however, such supervision remains inherently local rather than global for long-horizon source model adaptation. To fill this gap, we propose the notion of Spectral Energy Allocation (SEA) pattern, defined over a short-long si
    
[^188]: 我们该重测多深？从重复反馈中学习的精度相变

    How Deep Should We Retest? A Precision Phase Transition in Learning from Repeated Feedback

    [https://arxiv.org/abs/2612.27957](https://arxiv.org/abs/2612.27957)

    该论文揭示了“再试还是采用已知备选方案”这一学习问题中的精度相变：只有当允许的额外重测深度达到 Ω(n) 量级时，达到精度 ε 的极小极大代价才是 Θ(ε^{-2})，且全部十六项结果均经 Lean 4 形式化验证。

    

    在对新任务尝试 n 次之后，我们是应该再试一次，还是转而采用已知成功概率为 p 的备选方案？每个任务的成功率独立地从未知的总体分布中抽取，并以该成功率产生条件独立的伯努利试验。n+1 个结果的规律可以确定 n 次试验后的最优决策，然而高效学习可能需要每项任务额外进行 n 量级的试验。对长度为 n 的记录进行分割可以实现相对于总体先知后悔值 ε = a/√n，对于每个固定的 a > 0，其代价为 O_a(ε^{-2})。当 ε√n → 0 时，关于总体和公共备选方案的极小极大代价恰好为 Θ(ε^{-2})，当且仅当允许的额外重测深度为 Ω(n) 时——即使采用自适应采样也是如此。在此机制下，两个未知臂会使代价上升到 Θ(√n/ε²)，这是我们在 Lean 4 中验证的十六个编号结果之一。

    arXiv:2612.27957v1 Announce Type: new  Abstract: After $n$ trials on a new task, should we try again or take a fallback with known success probability $p$? Each task has a success rate drawn independently from an unknown population and produces conditionally independent Bernoulli trials at that rate. The law of $n+1$ outcomes identifies the optimal decision after $n$ trials, yet efficient learning can require order $n$ extra trials per task. Splitting length-$n$ records achieves regret $\varepsilon=a/\sqrt n$ relative to the population oracle at cost $O_a(\varepsilon^{-2})$ for every fixed $a>0$. When $\varepsilon\sqrt n\to0$, minimax cost over populations and public fallbacks is $\Theta(\varepsilon^{-2})$ exactly when the extra depth allowance is $\Omega(n)$, even with adaptive sampling. In this regime, two unknown arms raise the cost to $\Theta(\sqrt n/\varepsilon^2)$, one of sixteen numbered results we verify in Lean 4.
    
[^189]: 基于多次打靶法的世界模型梯度规划

    Multiple Shooting for Gradient-Based Planning with World Models

    [https://arxiv.org/abs/2612.27954](https://arxiv.org/abs/2612.27954)

    提出 PALM——一种一阶多次打靶规划器，通过将状态作为额外优化变量，避免了单次打靶方法中模型误差累积和局部极小值问题，同时克服了传统二阶方法在高维潜在空间中扩展性差的缺陷。

    

    使用世界模型进行规划通常被构建为一个轨迹优化问题，其目标是找到能够将系统从初始状态驱动到目标状态的动作序列。由于世界模型仅针对预测任务进行训练，任务特定的目标只能在推理阶段指定，这使得规划器成为决定成败的关键因素。标准方法将此问题构建为单次打靶问题，其中动作是唯一的优化变量，目标函数通过展开学习到的潜在动力学模型来评估。然而，通过这些展开进行优化会累积模型误差，使优化器陷入大量局部极小值，且该过程本质上是顺序执行的。多次打靶公式通过将状态视为额外的优化变量来规避这些问题，但传统方法依赖于二阶优化技术，而二阶方法难以扩展到高维潜在空间。我们提出了 PALM，一种一阶多次打靶规划器……

    arXiv:2612.27954v1 Announce Type: cross  Abstract: Planning with world models is typically framed as a trajectory optimization problem where the goal is to find an action sequence that drives a system from an initial to a target state. Since world models are trained purely for prediction, the task-specific objective is specified only at inference, making the planner a key determinant of success. Standard approaches formulate this as a single shooting problem, where actions are the only optimization variables and the objective is evaluated by unrolling a learned latent dynamics model. However, optimizing through these rollouts compounds model errors, exposes the optimizer to many local minima, and is inherently sequential. Multiple shooting formulations sidestep these issues by treating states as additional optimization variables but traditionally rely on second-order methods that scale poorly to high-dimensional latent spaces. We propose PALM, a first-order multiple shooting planner fo
    
[^190]: 层剪枝到底移除了什么？深度剪枝语言模型中的答案格式与知识

    What Does Layer Pruning Remove? Answer Format and Knowledge in Depth-Pruned Language Models

    [https://arxiv.org/abs/2612.27951](https://arxiv.org/abs/2612.27951)

    该研究发现剪除网络中部（深度53%–76%）的层块只会破坏模型以字母格式作答的能力，答案知识仍可通过线性探针从表示中恢复，而剪除网络前半部分的层块才会真正丢失答案信息。

    

    层剪枝是降低大语言模型推理成本最简单的方法之一，但通常使用多选题形式的MMLU进行评估，其中模型必须输出正确选项对应的字母。我们研究了剪枝后的准确率下降究竟反映的是关于答案信息的丢失，还是以字母格式作答能力的丢失。我们从三个基础模型（Qwen3-8B、Mistral-7B和OLMo-2-7B）中移除了八层的层块，并以字母格式和完形填空格式对相同问题进行评估，同时采用受控的提示变体、线性探针、注意力头消融以及简短的格式微调。结果表明剪枝效果取决于层块的深度：移除网络前半部分的层块会使字母格式和探针的准确率都接近随机水平；而移除中心位于网络深度53%至76%之间的层块会使字母格式的准确率降至随机水平，但线性探针仍能从模型表示中恢复出正确答案。

    arXiv:2612.27951v1 Announce Type: new  Abstract: Layer pruning is one of the simplest ways to reduce the inference cost of Large Language Models, but it is usually evaluated with multiple-choice MMLU, in which the model must output the letter of the correct option. We investigate whether the accuracy drop after pruning reflects a loss of information about the answer or a loss of the ability to answer in the letter format. We removed eight-layer blocks from three base models (Qwen3-8B, Mistral-7B, and OLMo-2-7B) and evaluated the same questions in the letter and cloze formats, with controlled prompt variants, linear probes, attention-head ablation, and a short format fine-tuning. The outcome depends on block depth. Removing blocks from the first half of the network drives both the letter format and the probe close to chance. Removing blocks centered between 53% and 76% of the depth drives the letter format to chance, while a linear probe still recovers the correct answer from the repres
    
[^191]: 使用机器学习估计焊缝周围的应力集中系数与应力梯度

    Estimation of the Stress Concentration Factor and Stress Gradient around Weld Beads Using Machine Learning

    [https://arxiv.org/abs/2612.27946](https://arxiv.org/abs/2612.27946)

    本文提出了一种机器学习代理模型，能够根据十字形焊接接头的尺寸与形状参数快速准确地估计焊趾应力集中系数及板厚方向应力梯度，从而辅助焊缝疲劳强度的评估。

    

    在船舶等大型结构中，焊缝容易萌生疲劳裂纹，因此需要对焊缝的疲劳强度进行估计。该强度受焊趾处的应力集中系数以及板厚方向上的应力梯度的显著影响。一旦确定了应力集中系数和应力梯度，就可以例如通过Siebel图来估计材料的疲劳强度。因此，需要根据焊缝及连接板的尺寸和形状，准确地估计应力集中系数和应力梯度。本文引入了一种机器学习方法，作为有限元方法的代理模型，用于根据十字形接头的多种尺寸/形状参数组合（即主板厚度、附板厚度、焊脚长度等）来估计应力集中系数和应力梯度。

    arXiv:2612.27946v1 Announce Type: cross  Abstract: In large-scale structures, such as ships, welds are likely to initiate fatigue cracks; therefore, the fatigue strength of welds needs to be estimated. This quantity is significantly affected by the stress concentration factor at the weld toe and the stress gradient in the plate thickness direction. Once the stress concentration factor and stress gradient are identified, the fatigue strength of the material can be estimated, for example, using a Siebel diagram. Therefore, the stress concentration factor and stress gradient need to be estimated accurately based on the dimensions and shapes of the weld and joined plates. In this paper, we introduced a machine learning approach as a surrogate model for the finite element method to estimate the stress concentration factor and stress gradient from various combinations of dimensions/shape parameters of a cruciform joint, that is, the main plate thickness, attached plate thickness, weld leg le
    
[^192]: STAC-R：基于子空间追踪的带残差激活压缩

    STAC-R: Subspace-Tracked Activation Compression with Residuals

    [https://arxiv.org/abs/2612.27942](https://arxiv.org/abs/2612.27942)

    STAC-R通过将激活存储为持久低秩系数加稀疏量化残差，并直接从这些因子计算权重梯度而无需完全解压缩，在GPT-2、Pythia和BERT上实现7.2%-12.45%的峰值内存节省，同时保持参数梯度余弦相似度不低于0.98。

    

    我们将已保存激活的压缩形式化为一个目标曲面预测问题。在训练之前，我们估计压缩器所能替换的已保存张量的容量以及由此产生的参数梯度误差。我们提出了STAC-R（基于子空间追踪的带残差激活压缩），这是一个已保存张量的包装器，它将激活存储为持久的低秩系数加上稀疏量化残差，并直接从这些因子计算权重梯度，而无需完全解压缩。保存曲面预测器（SSP=A_C^+/P）用于估计峰值内存的节省量。梯度桥梁将重构误差与参数梯度余弦相似度联系起来。完整的STAC-R在GPT-2 Medium/Large和Pythia-1.4B上将峰值内存降低了7.2-11.8%。在GPT-2 Medium重放和Pythia-1.4B的1万步实验队列中（5个随机种子，验证困惑度增加1.14%），平均梯度余弦相似度至少为0.98。在BERT微调（SST-2）中，峰值内存下降12.45%，准确率……（原文在此处截断）

    arXiv:2612.27942v1 Announce Type: cross  Abstract: We formalize saved-activation compression as a target-surface prediction problem. Before training, we estimate the volume of saved tensors a compressor can replace and the resulting parameter-gradient error. We introduce STAC-R (Subspace-Tracked Activation Compression with Residuals), a saved-tensor wrapper that stores activations as persistent low-rank coefficients plus a sparse quantized residual and computes weight gradients directly from these factors without full decompression. The Saved-Surface Predictor ($\mathrm{SSP}=A_C^+/P$) estimates peak-memory savings. A gradient bridge links reconstruction error to parameter-gradient cosine similarity. Full STAC-R reduces peak memory by 7.2-11.8% on GPT-2 Medium/Large and Pythia-1.4B. Mean gradient cosine is at least 0.98 in the GPT-2 Medium replay and the Pythia-1.4B 10k-step cohort (5 seeds, +1.14% validation perplexity). In BERT fine-tuning (SST-2), peak memory falls by 12.45% and accu
    
[^193]: HMS：面向随机回归优化的有界调和平均参数扰动方法

    HMS: Bounded Harmonic-Mean Parameter Perturbations for Stochastic Regression Optimization

    [https://arxiv.org/abs/2612.27937](https://arxiv.org/abs/2612.27937)

    本文提出HMS，一种基于连续参数幅值正则化调和平均的轻量级有界参数扰动机制，可无缝集成到SGD系列优化器中，从而提升回归任务在有限数据和梯度随机性下的优化稳定性。

    

    随机梯度下降（SGD）及其自适应变体被广泛用于机器学习模型的优化。然而，它们在回归任务中的性能可能对有限的训练数据和随机梯度的变异性较为敏感。为了应对这些挑战，我们提出了基于调和平均的标量（HMS），这是一种轻量级、依赖历史信息的参数扰动机制，可以集成到SGD系列优化器中，而无需修改其底层的梯度计算。HMS通过连续参数幅值的正则化调和平均构建逐元素校正，并施加由衰减缩放因子控制的方向相关扰动。理论分析给出了校正幅值的界限，并在明确的假设条件下刻画了其渐近行为。在13种SGD系列优化器、多个回归数据集和模型架构上的实验评估表明（原文摘要在此处截断）

    arXiv:2612.27937v1 Announce Type: new  Abstract: Stochastic gradient descent (SGD) and its adaptive variants are widely used for optimizing machine learning models. However, their performance in regression tasks can be sensitive to limited training data and stochastic gradient variability. To address these challenges, we propose the Harmonic Mean-based Scalar (HMS), a lightweight, history-dependent parameter perturbation mechanism that can be integrated into SGD-family optimizers without modifying their underlying gradient computations. HMS constructs an elementwise correction from the regularized harmonic mean of consecutive parameter magnitudes and applies a direction-dependent perturbation controlled by a decaying scaling factor. Theoretical analysis establishes bounds on the correction magnitude and characterizes its asymptotic behavior under explicit assumptions. Experimental evaluations across 13 SGD-family optimizers, multiple regression datasets, and model architectures demonst
    
[^194]: 基于嵌入的文本评估中的表示正则化与人类对齐

    Representation Regularization and Human Alignment in Embedding-Based Text Evaluation

    [https://arxiv.org/abs/2612.27932](https://arxiv.org/abs/2612.27932)

    本研究在BERTScore基础上通过稀疏性、嵌入幅度和注意力统计等正则化策略修改BERT编码器训练，发现表示正则化与人类判断对齐的关系依赖于具体任务，其中面向稀疏性的正则化方法在评估中表现始终较强。

    

    基于嵌入的文本评估指标依赖上下文表示来衡量语义相似性，然而表示正则化对其与人类判断对齐程度的影响仍缺乏充分理解。本研究探讨了通过不同的正则化策略修改BERT编码器训练，是否能够提升与人类对齐的摘要评估效果。在BERTScore的基础上，我们引入针对嵌入稀疏性、嵌入幅度和注意力统计的正则化项，并使用由此得到的表示来计算评估分数。我们在两个文本生成任务上评估所得模型：摘要生成和故事生成，考察其与人类判断在相关性、连贯性和整体质量方面的相关性。结果揭示了表示正则化与人类对齐之间依赖任务的关系。面向稀疏性的方法取得了一致较强的相关性（原文摘要在此处截断）。

    arXiv:2612.27932v1 Announce Type: cross  Abstract: Embedding-based text evaluation metrics rely on contextual representations to assess semantic similarity, yet the influence of representation regularization on their alignment with human judgments remains insufficiently understood. This study investigates whether modifying BERT encoder training through different regularization strategies can improve human-aligned summary evaluation. Building on BERTScore, we incorporate regularization terms targeting embedding sparsity, embedding magnitude, and attention statistics, and use the resulting representations to compute evaluation scores. We evaluate the resulting models on two text-generation tasks: summarization and story generation, examining correlations with human judgments across relevance, coherence, and overall quality. The results reveal a task-dependent relationship between representation regularization and human alignment. Sparsity-oriented methods achieve consistently strong corr
    
[^195]: 是什么限制了少步扩散桥采样？

    What Limits Few-Step Diffusion Bridge Sampling?

    [https://arxiv.org/abs/2612.27924](https://arxiv.org/abs/2612.27924)

    本文将无训练的少步扩散桥采样器统一分析为对每一步去噪器加权积分的近似，通过独立考察坐标系、插值基与求值节点这三个自由选择，揭示了不同采样器成败的根源——如 DBMSolver 的 log-SNR 坐标中二次矩无初等闭式，而 DBIM 坐标中所有多项式矩均有简单的一步递推。

    

    针对扩散桥模型的无训练采样器在去噪器积分所采用的坐标系以及每一步中求值的位置上存在差异。为什么一种选择成功而另一种选择失败，至今尚未被完全理解。我们将这些采样器分析为对每一步去噪器加权积分的近似，其加权测度由桥动力学和预测参数化决定，而坐标、插值基和求值节点则保持自由，这使我们能够分别考察每一种选择。在 DBMSolver 的 log-SNR 坐标中，二次积分矩没有初等闭式表达，但可以通过数值方法计算；而在 DBIM 的坐标 $\log u$ 中，每个多项式矩都是初等的，并可通过一步递推得到。对于所考虑的恒定混合参数化，权重密度关于 $u$ 是单调的，且 $x_0$-预测将 78% 的质量集中在去噪器表现低于 9……（摘要在此处被截断）

    arXiv:2612.27924v1 Announce Type: cross  Abstract: Training-free samplers for diffusion bridge models differ in the coordinate in which the denoiser is integrated and where along each step it is evaluated. Why one choice succeeds where another fails has not been fully understood. We analyze these samplers as approximations to one weighted integral of the denoiser per step, whose weighted measure is determined by the bridge dynamics and prediction parametrization. The coordinate, the interpolation basis, and the evaluation nodes remain free. This lets us examine each choice separately. In DBMSolver's log-SNR coordinate, the quadratic integration moment has no elementary closed form but can be computed numerically. In DBIM's coordinate $\log u$, every polynomial moment is elementary and follows from a one-step recurrence. For the constant-mixing parametrizations considered, the weight density is monotone in $u$, and $x_0$-prediction places 78% of its mass where the denoiser shows under 9
    
[^196]: 加速-JKO：离散化 Wasserstein 加速信息梯度流

    Accelerated-JKO: Discretizing Wasserstein Accelerated-Information Gradient Flow

    [https://arxiv.org/abs/2612.27910](https://arxiv.org/abs/2612.27910)

    提出加速 JKO（A-JKO）格式，通过动量增强的 JKO 变分步骤离散化加速信息梯度流，在保持每步适定性的同时实现更快的收敛速率，并据此构建了一种新的神经采样器。

    

    Wasserstein 梯度流（WGF）通过 Jordan-Kinderlehrer-Otto（JKO）格式离散化，被广泛应用于优化、采样和生成建模。对于测地强凸的能量函数，WGF 具有 O(e^{-βt}) 的指数收敛速率。加速信息梯度流（AIGF）通过为密度引入动量来获得更快的收敛速率，但现有的实现方式是对加速粒子常微分方程进行显式积分，未能充分利用 JKO 近端步骤的良好适定性优势。我们提出了加速 JKO（A-JKO），这是一种动量增强的 JKO 格式，它在离散化 AIGF 动量动态的同时，保证每一步都是适定的变分问题，并证明了当步长趋于零时该格式收敛于 Wasserstein AIGF。基于该格式，我们构建了一个神经采样器，通过基于流的速度场将先验分布输运到目标分布，并采用……进行训练（摘要在此处被截断）。

    arXiv:2612.27910v1 Announce Type: new  Abstract: Wasserstein gradient flows (WGF), discretized by the Jordan-Kinderlehrer-Otto (JKO) scheme, are widely used in optimization, sampling, and generative modeling. For geodesically strongly convex energies, WGF admit an exponential convergence rate $O(e^{-\beta t})$ for $\beta$-convex energy function. Accelerated Information Gradient Flow (AIGF) augments the density with a momentum for improved convergence rate, but existing realizations integrate the accelerated particle ODE explicitly which does not fully leverage the well-posed benefit of the JKO proximal step. We introduce Accelerated JKO (A-JKO), momentum-augmented JKO scheme that discretize the AIGF momentum dynamics while keeping each step a well-posed variational problem, and prove its convergence to the Wasserstein AIGF as step size vanishes. Building on this scheme, we construct a neural sampler that transports a prior to the target through a flow-based velocity field, trained with
    
[^197]: 单循环无Hessian双层优化的代理跟踪：精确的 $\kappa^4$ 缩放与紧凑的步长

    Surrogate Tracking for Single-Loop Hessian-Free Bilevel Optimization: Sharp $\kappa^4$ Scaling and Tight Step Sizes

    [https://arxiv.org/abs/2612.27908](https://arxiv.org/abs/2612.27908)

    该论文提出精确代理跟踪与函数值Lyapunov分解技术，克服了差分步长低于浮点精度和条件数缩放过大的两大障碍，将单循环无Hessian双层优化的条件数依赖从 $\kappa^{12}$–$\kappa^{24}$ 改进到尖锐的 $\kappa^4$，并支持更紧凑的步长设置。

    

    单循环双层算法达到了最优的样本复杂度，但它们依赖于精确的Hessian-向量与Jacobian-向量乘积，而这些乘积所保留的自动微分计算图会显著增加大模型的内存和运行时间开销。用方向有限差分替代二阶乘积可以得到一个完全无Hessian的单循环算法模板，但现有理论面临两个障碍：限制性的差分步长（如 $\delta \lesssim \epsilon$ 或 $\epsilon^{1.5}$）会低于浮点舍入误差水平，以及严重的条件数缩放（$\kappa^{12}$ 至 $\kappa^{24}$）。我们通过精确的代理跟踪和基于函数值的Lyapunov分解同时克服了这两个障碍。在限制于截断球 $\mathcal{B}_R$ 内时，差商不再被视为精确乘积的噪声扰动，而是被视为一个具有与 $\delta$ 无关的Lipschitz常数的光滑代理映射的无偏评估，从而在方差缩减递归中消除了 $\delta$ 的影响，并分离了截断（摘要原文在此处截断）。

    arXiv:2612.27908v1 Announce Type: new  Abstract: Single-loop bilevel algorithms achieve optimal sample complexity, yet rely on exact Hessian- and Jacobian-vector products whose retained autodiff graphs inflate memory and runtime on large models. Replacing second-order products with directional finite differences yields a fully Hessian-free single-loop template, but existing theory faces two barriers: restrictive difference steps such as $\delta \lesssim \epsilon$ or $\epsilon^{1.5}$ that fall below floating-point roundoff, and severe condition-number scaling of $\kappa^{12}$--$\kappa^{24}$. We overcome both barriers through exact surrogate tracking and function-value Lyapunov decomposition. Restricted to a clipping ball $\mathcal{B}_R$, a difference quotient acts not as a noisy perturbation of the exact product but as an unbiased evaluation of a smooth surrogate map with $\delta$-independent Lipschitz moduli, eliminating $\delta$ from variance-reduced recursions and isolating truncatio
    
[^198]: 不必担忧未来，活在当下：FNO已是学习随机偏微分方程的强大基线模型

    Don't Worry About the Future, Live in the Present: FNO Is Already a Strong Baseline for Learning SPDEs

    [https://arxiv.org/abs/2612.27907](https://arxiv.org/abs/2612.27907)

    该研究揭示了FNO在SPDE学习中的欠佳表现源于输入完整布朗轨迹导致的提升层信息瓶颈，并提出以瞬时布朗增量为输入的FNO-CF，无需先验知识即可将性能提升至多一个数量级并超越NORS。

    

    在学习随机偏微分方程（SPDE）时，傅里叶神经算子（FNO）通常表现不如SPDE专用模型，例如基于正则性结构的神经算子（NORS）。我们发现FNO表现欠佳的主要原因在于先前的研究在每个时空点都提供完整的布朗轨迹，这在提升层中造成了信息瓶颈。我们证明了该瓶颈会给FNO的误差带来严格为正的下界。为避免这种信息损失，我们提出了带因果特征的FNO（FNO-CF），它以瞬时布朗增量为输入。FNO-CF无需任何关于SPDE的先验知识，即可将性能较FNO提升至多一个数量级，甚至在奇异的动态Φ⁴₂模型上超越NORS。尽管FNO-CF已足以挑战NORS，我们还表明NORS在不同噪声分辨率下的欠佳表现同样源于之前的……

    arXiv:2612.27907v1 Announce Type: new  Abstract: In learning stochastic partial differential equations (SPDEs), the Fourier neural operator (FNO) usually underperforms SPDE-specific models such as the neural operator with regularity structure (NORS). We find that the weak performance of FNO stems mainly from previous studies supplying the entire Brownian trajectory at every space-time point, which creates an information bottleneck in the lifting layer. We prove that this bottleneck imposes a strictly positive lower bound on the error of FNO. To avoid this information loss, we propose FNO with causal features (FNO-CF), which takes the instantaneous Brownian increment as input. FNO-CF requires no prior knowledge of the SPDE while improving on FNO by up to an order of magnitude and even surpassing NORS on the singular dynamical $\boldsymbol{\Phi}^4_2$ model. Although FNO-CF already challenges NORS, we show that the weak performance of NORS across noise resolutions also arises because prev
    
[^199]: SuperDose：在神经世界模型中实现样本高效治疗学习的机制性生理模型方法

    SuperDose: Sample-Efficient Treatment Learning Inside a Neural World Model for Mechanistic Physiological Models

    [https://arxiv.org/abs/2612.27897](https://arxiv.org/abs/2612.27897)

    SuperDose 通过在拟合的神经世界模型内部反向传播治疗目标来训练给药策略，所需模拟次数最多可比直接在机制性生理模型上训练少 8.9 倍，且在模拟器梯度不可用（如胰岛素泵规则）时依然有效。

    

    生理学的机制模型可以作为学习治疗策略的“虚拟患者”，但无模型强化学习可能需要数千万次模拟步骤。我们研究了将神经世界模型拟合到模拟器的状态转移上能否降低这一计算成本，包括当模拟器无法提供可用梯度的情况。SuperDose 拟合一个世界模型来预测提前一个控制步的生理状态，并通过在学习到的模型上进行 32 步展开、反向传播治疗目标来训练给药策略。我们使用已发表的钾稳态模型以及带有胰岛素泵规则的 UVA/Padova 1 型糖尿病模拟器对 SuperDose 进行了评估。世界模型训练在达到与直接通过机制模型训练相同治疗得分的同时，所需模拟次数最多减少了 8.9 倍。对于几乎处处精确梯度为零的胰岛素泵规则，其训练效果与……（原文摘要在此处截断）

    arXiv:2612.27897v1 Announce Type: new  Abstract: Mechanistic models of physiology can serve as virtual patients for learning treatment policies, but model-free reinforcement learning may require tens of millions of simulated steps. We examined whether fitting a neural world model to simulator transitions could reduce this computational cost, including when the simulator provides no usable gradient. SuperDose fits a world model to predict physiological state one control step ahead and trains a dosing policy by backpropagating the treatment objective through 32-step rollouts of the learned model. We evaluated SuperDose using a published potassium homeostasis model and the UVA/Padova type 1 diabetes simulator with insulin-pump rules. World-model training matched the treatment score achieved by direct training through the mechanistic model while requiring up to 8.9-fold fewer simulations. With insulin-pump rules, for which the exact gradient is zero almost everywhere, it matched training t
    
[^200]: NOMUS-preview：面向通用仿真的神经算子模型

    NOMUS-preview, A Neural Operator Model for Universal Simulation

    [https://arxiv.org/abs/2612.27896](https://arxiv.org/abs/2612.27896)

    NOMUS-preview是一个约30亿参数的通用物理计算框架，通过结合神经物理核心与多路径数值协作引擎，实现了覆盖流体力学、固体力学、材料科学、波传播、颗粒流和等离子体物理等多个领域的通用物理仿真。

    

    构建一个跨越流体力学、固体力学、材料科学、波传播、颗粒流和等离子体物理的通用物理基础模型仍然十分困难：物理输入涵盖异构的空间表示形式，动力学耦合多尺度相互作用，且严格的精度约束与计算吞吐量相互竞争。我们提出NOMUS-preview，一个将神经物理核心与多路径数值协作引擎相结合的通用物理计算框架。该神经核心拥有约30亿参数，隐藏维度为2,048，共包含24个混合层。六个异构编码器将不同的输入模态映射到统一的物理潜空间中，同时保留几何与拓扑结构；四个并行分支（多尺度神经算子、空间注意力、选择性时间状态空间模型和物理耦合）推进潜空间动力学，随后由多尺度解码器和物理一致性模块进行处理。

    arXiv:2612.27896v1 Announce Type: new  Abstract: Building a universal physical foundation model across fluid dynamics, solid mechanics, materials science, wave propagation, granular flow, and plasma physics remains difficult: physical inputs span heterogeneous spatial representations, dynamics couple multiscale interactions, and strict accuracy constraints compete with throughput. We present NOMUS-preview, a universal physical computation framework that combines a neural physics core with a multi-path numerical collaboration engine. The neural core has approximately 3B parameters with a hidden dimension of 2,048 across 24 hybrid layers. Six heterogeneous encoders map distinct input modalities into a unified physical latent space while preserving geometry and topology; four parallel branches (multiscale neural operators, spatial attention, selective temporal state space models, and physics coupling) advance the latent dynamics, followed by multiscale decoders, physics consistency module
    
[^201]: 学习符号Koopman表示以从稀疏观测中发现控制方程

    Learning symbolic Koopman representations to discover governing equations from sparse observations

    [https://arxiv.org/abs/2612.27891](https://arxiv.org/abs/2612.27891)

    提出SEEK方法，通过构建符号Koopman表示并估计其Koopman生成元来提取稀疏控制方程，能够从稀疏观测数据中准确恢复动力学系统，在多个基准上取得优于基线方法的向量场误差和完整系统恢复率。

    

    稀疏测量记录的是时间上分离的系统状态，而控制方程描述的是瞬时变化率。恢复这些变化率可能引入虚假项或有偏系数，从而损害机理诠释和预测能力。在此，我们提出SEEK（通过Koopman算子提取符号方程），该方法为采样的系统演化构建丰富的符号表示，并从其估计的Koopman生成元中提取稀疏方程。辅助函数可以表示系统演化而不进入最终恢复的方程，其与观测增量的吻合程度在传播精度和复杂度之外还引导表示的选择与扩展，随后再通过积分和轨迹拟合对保留的方程进行精化。SEEK在经典系统和多样化的MDBench基准上均取得了比基线方法更低的中值向量场误差，并在完整系统恢复数量上居于领先。实验记录支持准确……（原文摘要在此处截断）

    arXiv:2612.27891v1 Announce Type: new  Abstract: Sparse measurements record states at separated times, whereas governing equations specify instantaneous rates of change. Recovering these rates can introduce spurious terms or biased coefficients, compromising mechanistic interpretation and prediction. Here we introduce SEEK (Symbolic Equation Extraction via Koopman operators), which constructs rich symbolic representations of sampled evolution and extracts sparse equations from their estimated Koopman generators. Auxiliary functions may represent evolution without entering the recovered equation, whose agreement with observed increments guides representation selection and expansion alongside propagation accuracy and complexity, and then integral and trajectory fitting refine retained equations. SEEK achieves lower median vector-field errors than baselines on canonical systems and the diverse MDBench, where it also leads in complete-system recoveries. Experimental recordings support accu
    
[^202]: 评估大语言模型生成的合成心血管队列的流行病学保真度：一项多国基准测试研究

    Evaluating the epidemiological fidelity of LLM-generated synthetic cardiovascular cohorts: A multi-country benchmarking study

    [https://arxiv.org/abs/2612.27883](https://arxiv.org/abs/2612.27883)

    该研究通过对比澳大利亚、新西兰、英国和美国的真实人群数据，对24个大语言模型生成的合成心血管队列进行多国基准测试，系统评估其流行病学保真度及流行病学提示对数据质量的改善作用。

    

    目标：大语言模型（LLM）能够生成合成医疗数据，但其在流行病学研究中的适用性尚不确定。我们评估了LLM生成的心血管队列能否重现基准人群特征和风险关系，以及融入流行病学信息的提示能否提高保真度。方法：24个开放权重和专有LLM使用统一的零样本提示，生成30-74岁、无既往心血管疾病史的成年人队列。我们将其与来自澳大利亚、新西兰、英国和美国的四项基于人群的研究进行比较。此外，还对四个模型在六种提示条件下进行了评估，其中包括包含流行病学目标的提示。评估内容涵盖队列特征、年龄分层分布、相关性以及Cox模型风险比。结果：所有模型在疾病患病率、吸烟（摘要内容至此截断）

    arXiv:2612.27883v1 Announce Type: new  Abstract: Objectives: Large language models (LLMs) can generate synthetic healthcare data, but their suitability for epidemiological research is uncertain. We assessed whether LLM-generated cardiovascular cohorts reproduce benchmark population characteristics and risk relationships, and whether epidemiologically informed prompts improve fidelity.   Methods: Twenty-four open-weight and proprietary LLMs generated cohorts of adults aged 30-74 years without prior cardiovascular disease using a common zero-shot prompt. We compared them with four population-based studies from Australia, New Zealand, the United Kingdom, and the United States. Four models were also assessed under six prompting conditions, including prompts with epidemiological targets. Evaluation covered cohort characteristics, age-stratified distributions, correlations, and Cox model hazard ratios.   Results: All models differed substantially from benchmarks in disease prevalence, smokin
    
[^203]: 物理信息神经网络的自适应非对称损失平衡

    Adaptive Asymmetric Loss Balancing for Physics-Informed Neural Networks

    [https://arxiv.org/abs/2612.27867](https://arxiv.org/abs/2612.27867)

    提出梯度信号渐进加权（GSPW）自适应损失平衡方案，将PINN训练视为以PDE残差为初级目标的非对称多任务优化，通过梯度范数校准与梯度自洽门控两个独立信号调节辅助约束，在PINNacle基准上取得最低平均ℓ2相对误差和最佳排名。

    

    物理信息神经网络（PINNs）通过最小化复合损失函数来强制执行物理定律；然而，各损失项（PDE残差、边界与初始条件以及观测数据）可能产生相差数个数量级且方向相互冲突的梯度。受这些问题启发，我们提出了一种名为梯度信号渐进加权的自适应损失平衡方案，该方案将PINN训练视为非对称多任务优化。PDE残差被指定为主要目标，而每个辅助约束则由两个独立信号的乘积进行调节：(i) 梯度范数尺度校准，以及 (ii) 梯度自洽门控。我们在固定超参数下，在包含22个问题的PINNacle基准上将GSPW与最先进的自适应损失平衡和重采样方案进行了评估。GSPW取得了最低的平均ℓ2相对误差和最佳的平均排名。

    arXiv:2612.27867v1 Announce Type: cross  Abstract: Physics-informed neural networks (PINNs) enforce physical laws by minimising a composite loss function; however, the loss terms (the PDE residual, boundary and initial conditions, and observational data) may produce gradients that differ by orders of magnitude and point in conflicting directions. Motivated by these issues, we propose an adaptive loss balancing scheme named Gradient-Signal Progressive Weighting (GSPW), which treats PINN training as asymmetric multi-task optimisation. The PDE residual is the designated primary objective, while each auxiliary constraint is modulated by the product of two independent signals: (i) gradient-norm scale calibration, and (ii) a gradient self-consistency gate. We evaluate GSPW against state-of-the-art adaptive loss balancing and resampling schemes on the 22-problem PINNacle benchmark with fixed hyperparameters. GSPW achieves the lowest mean $\ell_2$ relative error and the best average rank, whil
    
[^204]: 基于球面乘积的动作条件视觉预测

    Action-Conditioned Visual Prediction on a Product of Spheres

    [https://arxiv.org/abs/2612.27858](https://arxiv.org/abs/2612.27858)

    论文提出球面乘积切向更新（PSTU）方法用于动作条件视觉预测，并揭示了一个关键结论：更高的余弦相似度并不必然带来更好的目标检索——PSTU虽在82%的查询-种子对上提升了余弦相似度，但其检索性能在不同视觉表示空间中表现不一致。

    

    与观察结果更高的余弦相似度是否意味着对该结果更好的检索？我们通过球面乘积切向更新（PSTU）来研究这一问题，该方法将视觉状态表示为八个64维单位向量，并为每个块预测一个切向方向和步长。对于固定方向，我们推导了余弦最优步长，并刻画了在何种情况下匹配目标位移比直接复制初始状态更差。我们在24,576个AURORA转移上训练，并使用两个冻结的参考空间在2,400个保留转移上进行评估。在SigLIP中，目标召回率@1为：投影复制55.1%，PSTU为56.7%，而采用早期文本对齐且无学习词汇表的字节条件变体为57.2%。在DINOv2中，PSTU达到36.9%，而投影复制为44.4%。尽管如此，PSTU在82.0%的查询-种子对上相比其自身解码输入提升了目标余弦相似度。这些对占了73.2%的...

    arXiv:2612.27858v1 Announce Type: new  Abstract: Does a higher cosine similarity to an observed outcome imply better retrieval of that outcome? We investigate this question with Product-Sphere Tangent Updates (PSTU), which represent a visual state as eight 64-dimensional unit vectors and predict a tangent direction and step length for each block. For a fixed direction, we derive the cosine-optimal step and characterize when matching the target displacement is worse than copying the initial state. We train on 24,576 AURORA transitions and evaluate on 2,400 held-out transitions using two frozen reference spaces. In SigLIP, target recall at one is 55.1% for projected copy, 56.7% for PSTU, and 57.2% for a byte-conditioned variant with early text alignment and no learned vocabulary table. In DINOv2, PSTU reaches 36.9%, compared with 44.4% for projected copy. Nevertheless, PSTU improves target cosine over its own decoded input on 82.0% of query-seed pairs. These pairs account for 73.2% of th
    
[^205]: 我们何时可以信任LLM人格角色？在单一场景之外对行为有效性的压力测试

    When Can We Trust LLM Personas? Stress-Testing Behavioral Validity Beyond a Single Scenario

    [https://arxiv.org/abs/2612.27857](https://arxiv.org/abs/2612.27857)

    该研究以真实Google Ads数据为基准对LLM人格模拟器进行压力测试，发现其在时间迁移下依然稳健（误差比最佳非LLM基线低53%），但在跨产品迁移时行为有效性显著失效（误差高达基线的16倍）。

    

    大语言模型（LLM）日益被用于模拟以人格角色为条件的人类行为。然而，在单一场景中观察到的行为保真度能否迁移到新环境中，这一问题仍鲜有研究。我们在冷启动电商广告场景中研究该问题，以真实的Google Ads结果作为细分群体点击行为的真值标准。从一个基于单一产品开发的人格模拟器出发，我们冻结其配置，并在时间迁移与产品迁移两种条件下对其进行评估。在同一产品上经历四个月的时间迁移测试时，该模拟器表现相对稳健，MAE为31.2，比测试过的最佳冷启动非LLM基线低53%。相比之下，它在两个未参与开发的产品上无法可靠迁移，产生的误差分别约为各自最佳非LLM基线的16倍和1.8倍。额外的压力测试表明，反转注入的行为线索会显著改变人群层面的模拟结果。

    arXiv:2612.27857v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used to simulate persona-conditioned human behavior. However, whether behavioral fidelity observed in a single scenario transfers to new environments remains underexplored. We study this question in cold-start e-commerce advertising, using real Google Ads outcomes as ground truth for segment-level click behavior. Starting from a persona simulator developed on one product, we freeze its configuration and evaluate it under temporal and product shifts. Under a four-month temporal shift on the same product, the simulator remains relatively robust, achieving an MAE of 31.2, 53% lower than the best tested cold-start non-LLM baseline. In contrast, it fails to transfer reliably across two held-out products, producing errors approximately 16x and 1.8x those of their respective best non-LLM baselines. Additional stress tests show that reversing the injected behavioral cue substantially alters populat
    
[^206]: 正交矩阵流形上的稀疏因子旋转

    Sparse Factor Rotation on the Manifold of Orthogonal Matrices

    [https://arxiv.org/abs/2612.27856](https://arxiv.org/abs/2612.27856)

    提出一种直接在正交矩阵流形上运行、采用闭式坐标更新的坐标下降算法，用于 $L^p$ 损失下的稀疏因子旋转，无需放松正交约束或平滑目标函数即可证明收敛到坐标极小点，并在人格测验与大语言模型评估中表现出竞争力。

    

    arXiv:2612.27856v1 公告类型：cross 摘要：我们将坐标下降算法扩展到在 $L^p$ 损失函数下学习正交矩阵的稀疏因子旋转问题中。与现有方法不同——现有方法要么放松正交性约束、平滑不可微的 $L^p$ 目标函数，要么通过数值方法估计梯度——我们的算法直接在旋转流形上进行运算，并采用闭式坐标更新。我们证明了在标准假设下，迭代序列的每个聚点都是坐标极小点，并通过利用流形几何结构的更新方式展示了计算效率。大量的模拟实验和真实数据应用，包括大五人格测试和大型语言模型的评估结果，表明该方法与现有方法相比具有竞争力的表现。在第一个应用中，我们的算法恢复了量表设计时旨在测量的五因子结构；在第二个应用中，它给出了一个一般因子。

    arXiv:2612.27856v1 Announce Type: cross  Abstract: We extend the coordinate descent algorithm for learning orthogonal matrices in the sparse factor rotation with $L^p$ loss function. Unlike existing approaches that either relax orthogonality constraints, smooth the non-differentiable $L^p$ objective, or estimate gradients numerically, our algorithm operates directly on the rotation manifold with closed-form coordinate updates. We prove that every cluster point of the iterates is a coordinate-wise minimum under standard assumptions and demonstrate computational efficiency through updates that exploit the manifold geometry. Extensive simulations and real data applications, including the Big Five personality test and the evaluation results of large language models, demonstrate competitive performance with the existing methods. In the first application, our algorithm recovers the five-factor structure that the items were designed to measure, and in the second, it yields a general factor of
    
[^207]: 面向物理网络模糊逆问题的解耦守恒流匹配

    Decoupled Conservation Flow Matching for Ambiguous Inverse Problems on Physical Networks

    [https://arxiv.org/abs/2612.27854](https://arxiv.org/abs/2612.27854)

    该论文提出解耦守恒流匹配模型DeConFlow，能够在联合推断物理网络中稀疏故障与未知泄漏的同时精确满足守恒约束，且不扭曲后验分布。

    

    从稀疏压力传感器推断物理网络中的部件故障与未观测流量是一个严重的病态问题：不同的异常会产生不可区分的压力，而流量却截然不同。现有的物理约束流匹配在已知运行条件下强制执行守恒约束，但留下一个核心问题：当稀疏故障与未知诊断汇（泄漏）必须在 $Au + B\ell = 0$ 的守恒约束下与流量联合推断时，流匹配如何在不扭曲后验分布的前提下强制执行精确守恒？我们提出了解耦守恒流，这是一个置换等变的流匹配模型，在尺度加权的、泄漏解耦的坐标 $u = Pw + L\ell$ 中演化。通过推导耦合投影到 $\ker([A,B])$ 上的精确块分解，我们证明该方法将汇的先验协方差各向异性地压缩为 $K_\ell = (I_k + L^\top L)^{-1} \preceq I_k$，并通过 $K_\ell L^\top$ 注入管道误差；

    arXiv:2612.27854v1 Announce Type: new  Abstract: Inferring component faults and unobserved flows in physical networks from sparse pressure sensors is severely ill-posed: distinct anomalies yield indistinguishable pressures yet sharply different flows. Existing physics-constrained flow matching enforces conservation under known operating conditions, leaving open a central question: when sparse faults and unknown diagnostic sinks (leaks) must be inferred jointly with conserved flows under $Au + B\ell = 0$, how can flow matching enforce exact conservation without distorting the posterior? We introduce Decoupled Conservation Flow (DeConFlow), a permutation-equivariant flow-matching model evolving in scale-weighted, leak-decoupled coordinates $u = Pw + L\ell$. Deriving the exact block decomposition of coupled projection onto $\ker([A,B])$, we prove it anisotropically compresses sink prior covariance to $K_\ell = (I_k + L^\top L)^{-1} \preceq I_k$ and injects pipe errors via $K_\ell L^\top$;
    
[^208]: 城市计算中时序先验与空间依赖的桥接：时间序列基础模型的图适配

    Bridging Temporal Priors and Spatial Dependencies for Urban Computing: Graph Adaptation of Time-Series Foundation Models

    [https://arxiv.org/abs/2612.27840](https://arxiv.org/abs/2612.27840)

    提出 Graft 框架，通过轻量级图适配将冻结的时间序列基础模型扩展到时空预测任务，无需大规模时空预训练即可将时序先验与领域特定的空间依赖相结合。

    

    在城市计算领域，近期的时空基础模型（STFMs）在零样本和少样本设置中展现出了强大的可迁移性与预测能力。然而，这些模型通常需要大规模的时空预训练和大量计算资源。此外，空间依赖往往具有高度的领域特异性，这使得预训练的时空骨干网络难以在异构空间结构之间进行泛化。为了解决这些局限性，我们提出了 Graft，一个将轻量级图适配集成到冻结的时间序列基础模型（TSFMs）中的框架，无需修改基础骨干网络即可将其扩展至下游的时空预测任务。具体而言，Graft 从冻结的 TSFM 中提取潜在预测 token，同时从历史观测、节点属性以及目标域图结构中构建时间对齐的关系图 token……（原文摘要在此处截断）

    arXiv:2612.27840v1 Announce Type: cross  Abstract: In urban computing, recent spatio-temporal foundation models (STFMs) have demonstrated strong transferability and forecasting capabilities in both zero-shot and few-shot settings. However, these models typically require large-scale spatio-temporal pre-training and substantial computational resources. Moreover, spatial dependencies are often highly domain-specific, making it difficult for a pre-trained spatio-temporal backbone to generalize across heterogeneous spatial structures. To address these limitations, we propose Graft, a framework that integrates lightweight graph adaptation into frozen time-series foundation models (TSFMs), extending them to downstream spatio-temporal forecasting without modifying the foundation backbone. Specifically, Graft extracts latent forecast tokens from the frozen TSFM while constructing temporally aligned relational graph tokens from historical observations, node attributes, and target-domain graph st
    
[^209]: 基于MAEA的AI辅助医疗器械软件开发

    AI-Assisted Software as a Medical Device (SaMD) Development with MAEA

    [https://arxiv.org/abs/2612.27836](https://arxiv.org/abs/2612.27836)

    本文提出医疗AI工程代理（MAEA）平台，将数据注册、受控训练评估、模型导出部署等环节串联，使医疗器械软件开发的工程记录成为人机协作日常工作的自然成果，并通过儿科胸片分类项目（ROC AUC达97.6%）验证了其有效性。

    

    开发医疗器械软件不仅仅是训练一个人工智能模型：团队必须保存哪些数据、决策和模型支持某个结果。我们提出了医疗AI工程代理（MAEA），这是一个开发平台，将数据注册、受控训练与评估、模型导出和部署连接起来，使工程记录成为人员和AI代理日常工作的自然成果。我们定义了证据连续性和重构测试，从监管和报告指南中推导出十一项设计原则，并将能力成熟度与实际使用验证相分离。2026年10月对57项能力的审计发现其中48项已完全或部分实现，17项在实际使用中得到验证。在一个儿科胸片项目中，一个外部代理使用MAEA训练了七个候选模型并请求授权的测试评估。该可追溯模型达到了97.6%的ROC AUC，而已发表结果的为96.8%。

    arXiv:2612.27836v1 Announce Type: cross  Abstract: Developing Software as a Medical Device (SaMD) takes more than training an artificial intelligence (AI) model: teams must preserve which data, decisions and model support a result. We present the Medical AI Engineering Agent (MAEA), a development platform that connects data registration, controlled training and evaluation, model export and deployment, so that the engineering record becomes an outcome of ordinary work by people and AI agents. We define evidence continuity and a reconstruction test, derive eleven design principles from regulatory and reporting guidance, and separate capability maturity from demonstrated use. An October 2026 audit of 57 capabilities found 48 implemented fully or partly, 17 of them demonstrated in use. In a pediatric chest-radiograph project, an external agent used MAEA to train seven candidates and request authorized test evaluations. The traced model reached a ROC AUC of 97.6%, beside a published 96.8% o
    
[^210]: TerriFi：地球的疆域场

    TerriFi: Territory Fields of the Earth

    [https://arxiv.org/abs/2612.27792](https://arxiv.org/abs/2612.27792)

    该论文提出 TerriFi，将地球划分为语义连贯、可独立拟合与更新的疆域，通过共享解码器将紧凑局部编码映射为嵌入，从而实现位置编码器的高效局部化更新。

    

    位置编码器将地理坐标映射为概括局部语义信息的表示。然而，大多数方法使用单一网络来表示巨大且不断变化的地球，将其拟合到单个模型中十分困难，且随着新数据的到来进行更新的成本高昂。此外，这些模型通过尺度模糊的点来表示地球，而人们是通过各种区域（从城市到生物群系）来理解地理的。基于这一直觉，我们提出了 TerriFi，它将地球划分为语义连贯的疆域，这些疆域可以独立地进行拟合和更新，这与地理空间数据本身的存储方式相呼应。每个疆域由一个紧凑的局部编码表示，由共享的解码器将其映射为完整的嵌入。这种结构支持高效的局部化更新，因为对新影像的拟合只需更新新数据所覆盖的疆域，同时额外的模态可以作为独立的……（原文摘要在此处截断）

    arXiv:2612.27792v1 Announce Type: cross  Abstract: Location encoders map geographic coordinates to representations summarizing local semantic information. However, most use a single network to represent a huge, constantly changing Earth. Fitting this into one model is difficult, and updating it as new data arrives is costly. Moreover, these models represent the Earth through scale-ambiguous points, whereas people understand geography through various regions, from cities to biomes. Building on this intuition, we propose TerriFi, which partitions the Earth into semantically coherent territories that can be fitted and updated independently, mirroring how geospatial data is natively stored. Each territory is represented by a compact local code that a shared decoder maps to a full embedding. This structure enables efficient, localized updates, as fitting to new imagery only requires updating the territories the new data covers, while additional modalities can be incorporated as independent 
    
[^211]: 地形能为洪水地图降尺度模型提供什么信息？地形引导的实证研究

    What Does Topography Tell a Flood Map Downscaling Model? An Empirical Study of Topographic Guidance

    [https://arxiv.org/abs/2612.27768](https://arxiv.org/abs/2612.27768)

    本文通过实证研究系统考察了精细网格地形信息在洪水地图降尺度中的作用，比较了现有开源模型，揭示地形引导对于解决洪水地图超分辨率不适定问题的重要性。

    

    在精细网格上使用水动力模型模拟精确的高分辨率洪水地图，对于大型流域而言计算成本高且耗时。一种更廉价、更快速的替代方案是先在粗网格上模拟洪水，然后应用洪水地图降尺度技术，将得到的洪水地图细化到精细网格上。为了解决这种细化问题的不适定性，洪水地图降尺度应被构建为一个有引导的超分辨率问题，以精细网格的地形作为引导。然而，近期的大多数研究只是简单地引入精细网格地形，并在单一尺度上将其与粗网格洪水地图融合。地形究竟向洪水地图降尺度模型传达了什么信息，目前仍知之甚少。因此，我们在一个公开基准上对地形引导进行了实证研究。据我们所知，我们首先比较了所有开源的洪水地图降尺度模型。利用其中最强的模型——地形引导的Topography-Guided模型……

    arXiv:2612.27768v1 Announce Type: new  Abstract: Simulating accurate, high-resolution flood maps with hydrodynamic models on fine grids is computationally expensive and time-consuming for large catchments. A cheaper and faster alternative is to simulate the flood on a coarse grid and then apply flood map downscaling, which refines the resulting flood maps onto a fine grid. To address the ill-posedness of the refinement, flood map downscaling should be formulated as a guided super-resolution problem, with the fine-grid topography as the guidance. However, most of the recent studies simply incorporate the fine-grid topography and fuse it with the coarse-grid flood map at a single scale. What the topography tells a flood map downscaling model remains poorly understood. Therefore, we conduct an empirical study of topographic guidance on a public benchmark. We first compare, to our knowledge, all open-source flood map downscaling models. With the strongest of them, the Topography-Guided Pro
    
[^212]: 超越静态保真度：面向KV缓存压缩的追加观测失真

    Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression

    [https://arxiv.org/abs/2612.27765](https://arxiv.org/abs/2612.27765)

    该论文提出基于追加观测失真（AOD）的延续感知KV缓存压缩框架，指出静态保真无法保证未来注意力行为，并以未来可观测失真指导混合精度分配，实现无跨块误差累积的独立历史块压缩。

    

    KV缓存压缩对于长上下文语言模型推理至关重要，然而保留当前的注意力输出并不一定能够保留未来的注意力行为。在softmax注意力中，历史分区质量的差异对于静态压缩目标而言可能保持不可见，但当有新token追加时则会变得至关重要。我们开发了一个基于追加观测失真的延续感知压缩框架，为可分离注意力核建立了表示极限，为量化注意力状态推导了组合保真度保证，并证明独立压缩的历史块可以在不累积跨块压缩误差的情况下得以维持。这一分析启发了基于未来可观测失真而非仅仅当前注意力输出误差的混合精度分配策略。在Qwen2.5-7B和Llama-3.1-8B上进行的受控实验……

    arXiv:2612.27765v1 Announce Type: cross  Abstract: Key-value (KV) cache compression is essential for long-context language model inference, yet preserving current attention outputs does not necessarily preserve future attention behavior. In softmax attention, discrepancies in historical partition mass can remain invisible to static compression objectives and become consequential when new tokens are appended. We develop a continuation-aware compression framework based on append-observational distortion (AOD), establishing representation limits for separable attention kernels, deriving compositional fidelity guarantees for quantized attention states, and showing that independently compressed historical blocks can be maintained without accumulating cross-block compression error. This analysis motivates mixed-precision allocation based on future observable distortion rather than current attention-output error alone. Controlled experiments on Qwen2.5-7B and Llama-3.1-8B under matched physic
    
[^213]: 因果健康智能体：从可穿戴传感器异常到基于证据的解释

    Causal Health Agent: From Wearable Sensor Anomalies to Evidence-Grounded Explanations

    [https://arxiv.org/abs/2612.27764](https://arxiv.org/abs/2612.27764)

    提出了因果健康智能体框架，通过滞后感知的时间因果结构将智能手表异常与上游原因关联起来，排序候选解释并结合医学证据验证，最终生成有据可依的个性化健康叙述。

    

    智能手表能够对生理和行为健康进行持续的纵向测量，为个性化健康监测创造了新的机会。然而，如何将个体的可穿戴设备异常模式转化为可解释的说明——即哪些因素可能导致了这些变化——并判断这些关系是否得到医学证据的支持，仍然是一个未被充分探索的领域。为应对这一挑战，我们提出了因果健康智能体，这是一个个性化框架，它将智能手表异常与具有滞后感知的时间因果结构相连接，对候选的上游解释因素进行排序，依据医学证据验证所得出的路径，并生成基于证据的健康叙述。我们在纵向智能手表数据上对该框架进行了评估，包括评估其各个组件的性能、比较检索医学证据的不同方法，并通过自动化方式评估生成的健康叙述。

    arXiv:2612.27764v1 Announce Type: new  Abstract: Smartwatches provide continuous longitudinal measurements of physiological and behavioral health, creating new opportunities for personalized health monitoring. However, translating an individual's anomalous wearable patterns into interpretable explanations of what may have contributed to those changes, and determining whether such relationships are supported by medical evidence, remains underexplored. To address this challenge, we present Causal Health Agent, a personalized framework that connects smartwatch anomalies with lag-aware temporal causal structure, ranks candidate upstream explanations, verifies the resulting pathways against medical evidence, and generates evidence-grounded health narratives. We evaluate the framework on longitudinal smartwatch data by assessing the performance of its individual components, comparing approaches for retrieving medical evidence, and evaluating the generated health narratives through automated 
    
[^214]: 基于因果完整原因发现的多模态学习泛化

    Generalizing Multi-Modal Learning with Causal Complete Cause Discovery

    [https://arxiv.org/abs/2612.27757](https://arxiv.org/abs/2612.27757)

    提出因果完整原因（C³）框架，借助工具变量在无需外生性和单调性等强假设下量化多模态表示的因果充分性与必要性，从而提升多模态学习的泛化能力。

    

    多模态学习旨在跨模态学习有效的表示以实现准确预测。现有方法通常强调模态的一致性或特异性，但从因果视角来看，这些方法可能产生不充分或不必要的表示。我们认为有效的多模态学习表示必须在因果上既充分又必要。为实现这一目标，我们引入了因果完整原因（C³），用于量化一个表示同时满足充分性和必要性的概率。与依赖外生性和单调性等强假设的先前工作不同，我们放宽了这些条件，以应对多模态学习中的实际挑战，包括虚假相关、模态冲突以及干预下的因果维持问题。我们首先建立了C³的定义和可识别性，并借助工具变量实现了无需外生性或单调性假设的估计。

    arXiv:2612.27757v1 Announce Type: new  Abstract: Multi-Modal Learning (MML) aims to learn effective representations across modalities for accurate prediction. Existing approaches typically emphasize modality consistency or specificity, but from a causal perspective, they risk producing representations that are insufficient or unnecessary. We argue that effective MML representations must be both causally sufficient and necessary. To achieve this, we introduce Causal Complete Cause ($C^3$), which quantifies the probability that a representation satisfies sufficiency and necessity. Unlike prior works that rely on strong assumptions such as exogeneity and monotonicity, we relax these conditions to account for practical challenges in MML, including spurious correlations, modality conflicts, and causal sustenance under interventions. We first establish the definition and identifiability of $C^3$, supported by an instrumental variable that enables estimation without exogeneity or monotonicity
    
[^215]: 以触立信：在手套箱废物分拣中行动前通过触觉检验视觉-语言断言

    Touch to Trust: Checking Vision-Language Claims by Touch Before Acting in Glovebox Waste Sorting

    [https://arxiv.org/abs/2612.27750](https://arxiv.org/abs/2612.27750)

    该论文提出在核手套箱废物分拣中“先触摸验证、再行动”的机器人方法：把 VLM 的判断视为待检验断言，通过电容指尖隔壁感知、提升称重和摇晃探测游离液体等廉价物理探测，与 VLM 证据共同融入统一的粒子信念模型，并用带拒绝选项的非对称贝叶斯规则决定自行放置还是移交人类，从而避免错误判断导致的安全事故。

    

    视觉-语言模型（VLM）可以根据照片说出容器的名称，但它看不到容器有多重，也无法透过不透明或金属壁看到里面装的是什么。在核手套箱中，一次错误的判断可能把游离液体送入固体废物桶，或压碎易碎容器。我们构建了一个将 VLM 的每条陈述都视为待检验断言的机器人。它用廉价的物理探测来检验这些断言，在仍然不确定时把容器交给人类操作员。一个关于容器类型、内容物、填充程度和质量的粒子信念融合了四种证据：VLM、可隔壁感知内容物的电容指尖、称量容器重量的 3 厘米提升动作，以及使游离液体晃荡的侧向摇晃。放置决策采用带拒绝选项的非对称贝叶斯规则。十七个机器人（彼此仅相差一个组件）在 MuJoCo 中对同一批 400 个保留场景进行测试，其中的断言来自真实 VLM（Qwen3-VL-8B）对渲染图像的判断

    arXiv:2612.27750v1 Announce Type: cross  Abstract: A vision-language model (VLM) can name a container from a photo. It cannot see how heavy the container is, and behind an opaque or metal wall it cannot see what is inside. In a nuclear glovebox, a wrong guess can send free liquid to a solid-waste drum or crush a fragile container. We built a robot that treats each VLM statement as a claim to check. It tests the claim with cheap physical probes and hands the container to a human operator when it is still unsure. One particle belief over container type, contents, fill and mass takes in four kinds of evidence: the VLM, a capacitive fingertip that senses contents through the wall, a 3 cm lift that weighs the container, and a sideways shake that makes free liquid slosh. Placement uses an asymmetric Bayes rule with a reject option. Seventeen robots, each one component apart from another, run in MuJoCo on the same 400 held-out scenes, with claims from a real VLM (Qwen3-VL-8B) on rendered imag
    
[^216]: SOLAR：基于求解器在线标注与重放的神经算子训练

    SOLAR: Neural Operator Training with Solver Online Labeling and Replay

    [https://arxiv.org/abs/2612.27738](https://arxiv.org/abs/2612.27738)

    该论文提出SOLAR训练范式，由经典PDE求解器对神经算子自身的输出进行在线标注，并结合重放机制减少求解器调用次数，从而高效训练出可作为经典求解器快速代理的神经算子。

    

    我们提出了一种新颖的神经算子训练范式，其学习目标由经典PDE求解器作用于神经算子自身的输出来提供。采用求解器在线标注（SOL）进行训练，改变了传统上离线运行经典求解器、存储其rollout结果、然后在这些数据上训练神经算子的逻辑。该方法原则上可应用于任何神经算子与经典求解器的组合。通过在求解器对网络输出进行处理后的结果上训练神经网络，神经算子在推理时的rollout过程中成为经典求解器的快速代理模型。受带重放的模仿学习启发，SOLAR（求解器在线标注与重放）通过存储有限数量的先前输入输出对、而非在每一步都查询求解器，实现了更高的训练效率。理论分析表明，自回归神经算子的rollout误差……

    arXiv:2612.27738v1 Announce Type: new  Abstract: We propose a novel training paradigm for neural operators where the learning targets are provided by a classical PDE solver applied on the neural operator outputs themselves. Training with solver online labeling (SOL) changes the traditional logic of applying the classical solver offline, storing its rollouts, and then training the neural operator on those. The methodology can be applied in principle to any neural operator and classical solver. By training the neural network on outputs of the solver on the network outputs, the neural operator becomes a fast surrogate of the classical solver during inference-time rollouts. Inspired by imitation learning with replay, SOLAR (Solver Online Labeling And Replay) achieves higher training efficiency by storing a limited number of previous pairs of inputs and outputs and not querying the solver at every step. A theoretical analysis shows that the rollout error of an autoregressive neural operator
    
[^217]: 面向紧凑型卷积神经网络的深度与秩选择性多线性变换层

    Depth- and Rank-Selective Multilinear Transformation Layers for Compact CNNs

    [https://arxiv.org/abs/2612.27737](https://arxiv.org/abs/2612.27737)

    该论文提出多线性变换层（MTL），通过深度选择性（D-MTL）和秩选择性（Rk-MTL）两种策略，将CNN中低效的深层卷积层替换为直接作用于激活张量的全局多线性变换，在保持表达能力的同时大幅减少参数量和计算开销。

    

    卷积神经网络（CNN）已成为现代计算机视觉中不可或缺的工具，但其较深的网络层往往存在严重的过度参数化问题且计算效率低下。我们提出了多线性变换层，这是一种简单而有效的替代方案，用直接作用于激活张量的全局多线性变换来替换选定的卷积层。通过从核级分解转向激活级投影，MTL在保持表达能力的同时，显著减少了参数量和乘累加（MAC）运算次数。我们引入了两种互补的策略：D-MTL（深度选择性MTL），用于替换最深的T个卷积层；以及Rk-MTL（秩选择性MTL），用于替换归一化有效秩低于阈值τ的层。这两种变体均为完全可微分且支持端到端训练。在ResNet-50（ImageNet-1K）、ResNe等模型上的实证研究表明……

    arXiv:2612.27737v1 Announce Type: cross  Abstract: Convolutional Neural Networks (CNNs) have become indispensable in modern computer vision, yet their deeper layers are often heavily overparameterized and computationally inefficient. We present Multilinear Transformation Layers (MTLs), a simple and effective alternative that replaces select convolutional layers with global multilinear transformations applied directly on activation tensors. By shifting from kernel-level factorization to activation-level projections, MTLs retain expressivity while offering substantial reductions in parameters and multiply-accumulate (MAC) operations. We introduce two complementary strategies: D-MTL (Depth-selective MTL), which replaces the $T$ deepest convolutional layers, and Rk-MTL (Rank-selective MTL), which replaces layers whose normalized effective rank falls below a threshold $\tau$. Both variants are fully differentiable and end-to-end trainable. Empirical studies on ResNet-50 (ImageNet-1K), ResNe
    
[^218]: PreFira：用于子空间优化的历史预缩放方法

    PreFira: Historical Prescaling for Subspace Optimization

    [https://arxiv.org/abs/2612.27732](https://arxiv.org/abs/2612.27732)

    本文揭示了Fira优化方法因零缩放因子和大初始化导致的负耦合而可能不收敛甚至发散的理论缺陷，并提出采用历史预缩放的PreFira方法，在确定性和随机设置下均达到标准收敛速率，且在预训练和微调任务中表现优于Fira。

    

    用于内存高效的大语言模型训练的子空间方法通过选择低秩子空间来减少优化器状态的内存占用。Fira 建立在 GaLore 的基础上，通过重新缩放当前的残差梯度来近似全参数自适应更新。我们给出了一个明确的反例，表明 Fira 会因缩放因子为零而不收敛。第二个反例表明，在足够大的初始化条件下，Fira 也可能以任意高的预设概率发散，这是因为缩放因子可能引起负耦合。鉴于此，我们提出了 PreFira，它对 Fira 使用历史预缩放。在标准假设下，PreFira 在确定性设置和随机设置下均达到了标准收敛速率。我们的实验表明，PreFira 在预训练和微调任务中取得了优于 Fira 的性能。

    arXiv:2612.27732v1 Announce Type: new  Abstract: Subspace methods for memory-efficient large language model training reduce optimizer-state memory by selecting a low-rank subspace. Fira, building on GaLore, rescales the current residual gradient to approximate a full-parameter adaptive update. We give an explicit counterexample in which Fira does not converge due to zero scaling factor. A second counterexample shows that Fira can also diverge with arbitrarily high prescribed probability from sufficiently large initialization, because scaling factors can cause negative coupling. In light of this, we propose PreFira, which uses historical prescaling for Fira. Under standard assumption, PreFira reaches standard covergence rate under deterministic and stochastic settings. Our experiments empirically shows that PreFira achieves better performance than Fira in pretraining and finetuning tasks.
    
[^219]: 为什么随机梯度下降（SGD）会偏好更平坦的极小值？一个教学用的玩具模型

    Why can SGD prefer flatter minima? A pedagogical toy model

    [https://arxiv.org/abs/2612.27731](https://arxiv.org/abs/2612.27731)

    本文通过两个简单的教学玩具模型阐释了SGD偏好平坦极小值的机制——曲率在增强恢复力的同时也放大了随机扰动，且在较大学习率下SGD会离开狭窄峡谷而进入同等深度的宽盆地。

    

    本简报给出了几个简单的例子，说明随机梯度下降（SGD）如何能够偏好更平坦的极小值。在带噪声标签的线性回归中，产生更强恢复力的曲率同时也带来更大的随机扰动。在学习率较小时，这两种效应几乎相互平衡；而在学习率较大时，这种平衡会发生改变。第二个例子展示了SGD如何能够离开狭窄的峡谷，转而进入同等深度的更宽的碗状盆地。作者在埃默里大学教授“物理与人工智能”课程时开发了这些例子，并发现它们在课堂上很有用。由于没有在其他相关课程中遇到过这一对特定的例子，作者在此将其分享给学生和教师。

    arXiv:2612.27731v1 Announce Type: cross  Abstract: This note gives simple examples of how stochastic gradient descent (SGD) can favor flatter minima. In linear regression with noisy labels, the same curvature that gives stronger restoring forces also gives larger random kicks. The two effects nearly balance at small learning rates. At larger learning rates the balance changes, and a second example shows how SGD can leave a narrow ravine for a broader bowl of the same depth. I developed these examples while teaching Physics and AI at Emory University and found them useful in class. I have not encountered this particular pair of examples in other courses on the subject, so I share them here for students and instructors.
    
[^220]: 生成建模中的雅可比能量赤字

    The Jacobian Energy Deficit in Generative Modeling

    [https://arxiv.org/abs/2612.27729](https://arxiv.org/abs/2612.27729)

    该论文提出“雅可比能量（JE）”这一统一度量来解释生成建模的核心难题——将单峰噪声分布转化为多峰数据分布需要剧烈拉伸的映射，而JE的高低决定了模型质量、采样步数、引导效果与任务难度。

    

    为什么噪声到图像的生成模型难以训练？为什么最好的模型需要许多采样步骤？为什么引导如此有效？我们认为这些问题通过一个单一的量联系在一起——雅可比能量，它衡量噪声到图像的映射被拉伸的程度。对于给定的噪声，JE表明生成的图像将有多典型（即接近训练集的程度）。在大量噪声上测量，模型的JE能够追踪模型的好坏。当模型训练时间更长、规模更大、使用更多采样步骤或经过引导时，JE都会上升。模型的JE还能表明一个生成任务相对于另一个任务的难度。这些联系背后的原因在于生成建模本质上需要高JE：将平滑的、通常单峰的噪声分布转化为多峰的数据分布，需要一个急剧拉伸的映射，使得相近的噪声可能需要映射到非常不同的图像。实现这一映射的神经网络

    arXiv:2612.27729v1 Announce Type: cross  Abstract: Why are noise-to-image generative models hard to train? Why do the best ones need many sampling steps? Why does guidance help so much? We argue that these questions are connected through a single quantity, the Jacobian Energy (JE), which measures how much the noise-to-image map stretches. For a given noise, JE indicates how typical (close to the training set) the resulting image will be. Measured across many noises, a model's JE tracks how good the model is. JE rises when a model is trained for longer, made larger, sampled with more steps or guided. A model's JE also indicates how difficult one generative task is relative to another. The reason behind these connections is that generative modeling demands high JE. Turning a smooth, typically unimodal noise distribution into a multimodal data distribution demands a map that stretches sharply, such that nearby noises may need to map to very different images. The neural network that implem
    
[^221]: 模式可重构MIMO中单数据包盲模式恢复的端口对称性极限与联合行-端口混合

    Port-Symmetry Limits and Joint Row-Port Mixing for Single-Packet Blind-Mode Recovery in Pattern-Reconfigurable MIMO

    [https://arxiv.org/abs/2612.27721](https://arxiv.org/abs/2612.27721)

    该论文证明了模式可重构MIMO中发射端口等变性会严格恶化盲模式恢复的贝叶斯风险这一逆定律，并提出无需字典、模式表或求解器的10.7万参数黑盒接收机JRP-Mix，在256个留出布局上实现仅与数值最优相差1.21–1.95 dB的盲NMSE性能。

    

    模式可重构MIMO（PR-MIMO）阵列在探测模式与数据模式之间切换，因此以单个数据包恢复未探测（盲）模式对避免 $M$ 倍导频开销至关重要。我们证明了一个逆定律：发射端口等变性严格抬升了有限信噪比下的盲贝叶斯风险，并扩大了高信噪比下的切空间维度（39–53），同时给出了精确的加权风险变分界（WR-VB）以及相位抖动下界 $1-e^{-\sigma_\phi^2}$。在这些极限的指导下，我们提出了联合行-端口混合（JRP-Mix），一个拥有107,361个参数的黑盒接收机，无需字典、模式表或求解器，它将平坦的Diţă酉矩阵与带符号的双指标门控相结合，其方差分析（ANOVA）交互作用支配着跨越冻结的变换-回归算子 $F \to R$ 的联合传输。在256个留出布局上，JRP-Mix实现了 $-22.89/-32.30$ dB 的盲归一化均方误差（10/20 dB信噪比）——与数值评估的最优结果相差仅 $1.21/1.95$ dB。

    arXiv:2612.27721v1 Announce Type: cross  Abstract: Pattern-reconfigurable MIMO (PR-MIMO) arrays switch modes between sounding and data, making single-packet recovery of unsounded (blind) modes vital to avoid $M$-fold pilot overhead. We prove a converse law: transmit-port equivariance ($G_1 \subset \cdots \subset K$) strictly elevates finite-SNR blind Bayes risk and expands high-SNR tangent dimensions (39--53), alongside an exact weighted-risk variational bound (WR-VB) and phase-jitter floor $1-e^{-\sigma_\phi^2}$. Guided by these limits, we introduce Joint Row-Port Mixing (JRP-Mix), a 107,361-parameter black-box receiver without dictionaries, pattern tables, or solvers, pairing flat Di\c{t}\u{a} unitaries with signed two-index gating whose analysis-of-variance (ANOVA) interaction governs joint transport across the frozen transform-return operator $F \to R$. Across 256 held-out layouts, JRP-Mix achieves $-22.89/-32.30$ dB blind NMSE (10/20 dB)---within $1.21/1.95$ dB of numerically eval
    
[^222]: 基于流形对齐的结构化脑信号到图像解码

    Structured Brain-to-Image Decoding via Manifold Alignment

    [https://arxiv.org/abs/2612.27718](https://arxiv.org/abs/2612.27718)

    本文提出基于微分几何的结构化数学框架，将大脑活动、潜在视觉表示和生成潜变量分别形式化为流形，并通过光滑映射和局部单射性假设建立流形对齐关系，为脑信号到图像解码提供了形式化理论基础。

    

    将人脑活动中的视觉信息解码为图像仍然是一个具有挑战性的问题。现有的深度学习方法通常依赖于端到端回归，缺乏对有效解码背后结构假设的形式化描述。为弥合这一差距，本文提出了一种基于表示空间之间结构化映射的脑信号到图像重建的结构化数学形式化框架。我们将大脑活动测量数据、潜在视觉表示和生成潜变量建模为结构化的表示空间，并利用微分几何的概念分析它们之间的关系。具体而言，我们形式化了大脑观测流形、潜在视觉流形和潜在生成流形，并通过受浸入（immersion）概念启发的光滑映射和局部单射性假设来研究它们之间的联系。这一形式化给出了复合映射的解释以及局部结构……

    arXiv:2612.27718v1 Announce Type: cross  Abstract: Decoding visual information from human brain activity into images remains a challenging problem. Existing deep learning approaches often rely on end-to-end regression, which lacks a formalization of the structural assumptions underlying effective decoding. To bridge this gap, this paper presents a structured mathematical formulation of brain-to-image reconstruction based on structured mappings between representation spaces. We model brain activity measurements, latent visual representations, and generative latents as structured representational spaces and analyze their relationships using concepts from differential geometry. Specifically, we formalize the brain observed manifold, latent visual manifold, and latent generative manifold, and study their connections through smooth mappings and local injectivity assumptions motivated by the notion of immersion. This formulation yields a composite mapping interpretation and a local structura
    
[^223]: REINFORCE-K：基于KL正则化重要性采样的稳定异步强化学习

    REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling

    [https://arxiv.org/abs/2612.27713](https://arxiv.org/abs/2612.27713)

    REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。

    

    异步强化学习（RL）允许语言模型在其推理生成仍在进行的同时继续学习，但代价是一种不匹配：推理引擎和学习器对同一个token赋予不同的概率，原因是引擎的权重较旧（权重滞后），且其数值内核存在差异（内核不匹配）。常见的修正手段如掩码和裁剪通过放弃精确性来换取稳定性；而训练器-推理不变性（TII）通过工程手段消除内核不匹配来保持重要性采样（IS）的精确性，但这即使借助编码智能体也很难实现，且没有解决权重滞后问题。我们提出REINFORCE-K，一种简单得多的方法：它保留未裁剪的重要性采样，并仅增加一个损失项——一个前向KL惩罚，使学习器保持接近引擎记录的概率，无论不匹配来源于何处。该惩罚针对的正是使重要性采样不稳定的根源：我们证明，对于有界比率，它可以界定……（原文摘要在此处截断）

    arXiv:2612.27713v1 Announce Type: cross  Abstract: Asynchronous reinforcement learning (RL) lets a language model keep learning while its rollouts are still being generated, at the price of a mismatch: the rollout engine and the learner assign different probabilities to the same token, because the engine's weights are older (weight lag) and its numerical kernels differ (kernel mismatch). Common corrections such as masks and clipping buy stability by giving up exactness, while trainer-inference invariance (TII) keeps importance sampling (IS) exact by engineering the kernel mismatch away, which is hard even with a coding agent and leaves weight lag untouched. We propose REINFORCE-K, a much simpler method: it keeps unclipped IS and adds one loss term, a forward-KL penalty that keeps the learner close to the probabilities the engine recorded, whichever source the mismatch comes from. The penalty targets what makes IS unstable: we prove that, for bounded ratios, it bounds the variance of th
    
[^224]: 大语言模型评审员与专家意见一致吗？——对医学AI智能体基准的“LLM作为评审员”审计

    Do LLM Judges Agree With Experts? An LLM-as-a-Judge Audit of Medical AI Agent Benchmarks

    [https://arxiv.org/abs/2612.27710](https://arxiv.org/abs/2612.27710)

    该研究审计了“LLM作为评审员”方法，发现两个不同模型家族的LLM编码员彼此之间的一致性（kappa 0.71-0.76）显著高于其与专家评估的一致性（kappa 0.25-0.52），表明编码员间高一致性不能替代专家验证。

    

    对研究文档进行评分的语言模型编码员通常仅通过与少量人工标签的比对来验证。我们提出的问题是：两个编码员之间的一致性是否等同于他们与专家评估的一致性。来自不同模型家族的两个编码员使用MedAgentCheck（一个包含25个条目、其中11个为智能体相关条目的清单）对44个可执行动作的临床智能体基准进行了评分。每个基准-条目对（一个单元格）取两个编码员评分中的较低者、解决后的评分，以及仅当其引用能在基准文档中找到时才计入的评分。在专家已为两个已发表工具标注的单元格上（主要针对非医学基准），编码员之间的一致性（ABC上的kappa为0.71，BetterBench上的加权kappa为0.76）高于他们与专家的一致性（0.25至0.29和0.45至0.52）。由于两个编码员共享同一份文档包、提示词和条目措辞，而专家并不具备这些条件，因此这种事后比较无法判断哪些标签是正确的。

    arXiv:2612.27710v1 Announce Type: cross  Abstract: Language-model coders that score research documentation are often validated against a few human labels. We ask whether agreement between two coders is matched by agreement with expert assessments. Two coders from different model families scored 44 action-taking clinical agent benchmarks on MedAgentCheck, a 25-item checklist with eleven agent items. Each benchmark-item pair (a cell) took the lower of the two coders' levels, the resolved level, and a level counted only if its quotation was found in the benchmark's documents. On cells that experts had labelled for two published instruments, mostly for non-medical benchmarks, the coders agreed with each other (kappa 0.71 on ABC, weighted kappa 0.76 on BetterBench) more than with the experts (0.25 to 0.29 and 0.45 to 0.52). The coders shared one packet of documents, prompt and item wording, which the experts did not, so this post hoc comparison cannot show which labels are correct. The agen
    
[^225]: 基于物理信息逆学习的割线引导动力系统反事实演化

    Secant-Guided Counterfactual Evolution of Dynamical Systems via Physics-Informed Inverse Learning

    [https://arxiv.org/abs/2612.27697](https://arxiv.org/abs/2612.27697)

    提出了割线引导反事实演化框架SGCE，仅基于单一事实轨迹的间接观测，通过物理信息逆学习实现对未见干预下动力系统反事实演化的可靠预测。

    

    物理信息逆学习旨在从有限的间接观测中重建未观测到的系统动力学并估计物理参数。然而，对事实动力学的准确重建并不一定能够确保在未见干预条件下进行可靠预测，尤其是当辨识出的物理模型并不完善时。现有的反事实学习方法通常依赖于在多种干预条件下收集的多条轨迹数据，而这些数据在复杂物理系统中往往获取成本高昂甚至难以获得。传统的模型校正方法只是提升事实模型的保真度，并未显式刻画系统对未见干预的响应。因此，仅从单一事实轨迹的间接观测中进行反事实预测仍然是一个根本性挑战。为应对这一挑战，我们提出了割线引导反事实演化（Secant-Guided Counterfactual Evolution, SGCE），这是一种物理信息学习框架……（摘要在此处截断）

    arXiv:2612.27697v1 Announce Type: new  Abstract: Physics-informed inverse learning reconstructs un- observed system dynamics and estimates physical parameters from limited, indirect observations. However, accurate recon- struction of factual dynamics does not necessarily ensure reliable prediction under unseen interventions, particularly when the identified physical models are imperfect. Existing counterfactual learning methods generally rely on multiple trajectories collected under diverse intervention conditions, which are often expensive or infeasible to acquire in complex physical systems. Conventional model correction methods improve factual model fidelity without explicitly characterizing responses to unseen interventions. Con- sequently, counterfactual prediction from indirect observations of a single factual trajectory remains a fundamental challenge. To address this challenge, we propose Secant-Guided Counterfactual Evolution (SGCE), a physics-informed learning framework that 
    
[^226]: Stem Fission（音轨裂变）：基于预学习嵌入的音乐源分离

    Stem Fission: Source Separation Using Pre-learned Embeddings

    [https://arxiv.org/abs/2612.27694](https://arxiv.org/abs/2612.27694)

    提出 Stem Fission，一种以自监督音乐基础模型 PupuM2D 预训练得到的嵌入作为条件输入的音乐源分离架构，从而弥合音轨标注数据与大规模无标注音乐之间的差距。

    

    音乐源分离传统上被表述为一个纯监督学习问题，即模型在混音音频与真值分离音轨（stems）配对的数据上进行训练。然而，与可用于自监督表征学习的大规模混合音频语料库相比，带有分离音轨的高质量多轨录音非常稀缺。我们提出了 Stem Fission，这是一种音乐源分离架构，它利用从自监督音乐基础模型 PupuM2D 中提取的特征作为条件来驱动分离器，该基础模型在数百万首歌曲上进行了预训练，且无需访问任何分离音轨。Stem Fission 弥合了音轨标注数据集与大规模无标注音乐之间的差距。我们进行了系统的单变量消融研究，涵盖条件化骨干网络、编码器规模、频谱前端、频带数量、Transformer 几何结构、时间上下文等多个维度，从而隔离出决定分离性能的关键设计选择。在标准 MUSDB18-HQ 数据集上……

    arXiv:2612.27694v1 Announce Type: new  Abstract: Music source separation is conventionally formulated as a purely supervised learning problem, where models train on mixtures paired with ground-truth isolated stems. However, high-quality multitrack recordings with separated stems are scarce compared to the vast corpora of mixed audio available for self-supervised representation learning. We introduce Stem Fission, a music source separation architecture that conditions a separator on features extracted from a self-supervised music foundation model, PupuM2D, pre-trained on millions of songs without access to isolated stems. Stem Fission bridges the gap between stem-labeled datasets and large-scale unlabeled music.   We conduct systematic, single-variable ablation studies across conditioning backbones, encoder scale, spectral front ends, band counts, transformer geometry, temporal context, and more, isolating the design choices that govern separation performance. On the standard MUSDB18-HQ
    
[^227]: 演示：阻止健康AI提示优化中的静默安全退化

    Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI

    [https://arxiv.org/abs/2612.27693](https://arxiv.org/abs/2612.27693)

    gepa-guard 在 GEPA 提示优化中引入安全防护机制，拒绝任何导致种子提示已通过的安全检查出现退化的候选提示，从而阻止健康AI优化过程中罕见安全行为（如危机消息升级）的静默丢失。

    

    反思式提示优化器可以在提高总体准确率的同时，静默地丢失罕见的安全行为，例如正确地升级处理危机信息。我们提出了 gepa-guard，它保留 GEPA 的标量目标，但会拒绝那些在种子提示已通过的指定检查上出现退化的候选方案。该防护机制既检查抽样数据行，也检查固定的受保护底线，拒绝无法验证的提议，并为每次回归否决记录失败的检查项。在合成健康分诊数据上，五个未加防护的种子中有四个提高了总体准确率，而全部五个种子都丢失了种子在测试中通过的59个受保护案例中的3到17个（5-29%）。该防护机制在41%至47%的提议上否决了 GEPA 自身的接受决定，每个种子达46至104次。一个受防护的种子在所有四项报告指标上都优于其未受防护的对应版本，测试中没有紧急情况丢失，仅有两次编码丢失。其余四个种子则直接返回原始种子提示。因此，gepa-guard 将静默退化转变为……

    arXiv:2612.27693v1 Announce Type: cross  Abstract: Reflective prompt optimizers can improve aggregate accuracy while silently losing rare safety behavior, such as correctly escalating a crisis message. We present gepa-guard, which keeps GEPA's scalar objective but rejects candidates that regress a named check passed by the seed prompt. The guard checks both the sampled rows and a fixed protected floor, rejects unverifiable proposals, and records the failed check for each regression veto. On synthetic health triage data, four of five unguarded seeds improved aggregate accuracy, and all five lost 3 to 17 of the 59 protected cases that the seed passed on test (5-29%). The guard overrode GEPA's own acceptance on 41 to 47% of proposals, 46 to 104 per seed. One guarded seed beat its unguarded counterpart on all four reported rates, with no emergency losses and two encoding losses on test. The other four returned the seed prompt as nulls. As a result, gepa-guard turns a silent regression into
    
[^228]: 通过偏差校正改进人工智能天气预报：在热浪预报中的应用

    Improving AI forecasts through bias correction: Application to heatwaves

    [https://arxiv.org/abs/2612.27690](https://arxiv.org/abs/2612.27690)

    该研究以质量控制地面观测为参考对再分析数据进行偏差校正，并证明用校正后的数据训练深度学习预报模型可显著改善地表温度的时空及变量间依赖关系，从而提升全球热浪的AI预报精度。

    

    近年来，基于人工智能的天气预报（AIWP）取得了快速进展。然而，这些模型是在可能包含系统性数据偏差的地球物理数据集上训练的，这可能限制其预测热浪等高影响天气事件的能力。本研究探讨了偏差校正对基于人工智能的全球热浪预报的影响。以经过质量控制的地面观测数据作为参考，我们识别并缓解了日最低和最高地表温度网格化再分析数据中的偏差。随后，我们在两个除训练数据外完全相同的实验中训练了一个深度学习自回归模型，其中一个使用原始再分析数据，另一个使用经过偏差校正的训练数据。结果表明，偏差校正显著改善了地表温度的空间、时间和变量间依赖关系。在偏差校正数据上训练的深度学习模型能够产生更准确的预报。

    arXiv:2612.27690v1 Announce Type: new  Abstract: Recent years have seen rapid advances in artificial intelligence (AI)-based weather prediction (AIWP). However, these models are trained on geophysical datasets that may contain systematic data biases, potentially limiting their ability to predict high-impact weather events such as heatwaves. This study investigates the impact of bias correction on AI-based forecasts of global heatwaves. Using quality-controlled surface observations as a reference, we identify and mitigate biases in gridded reanalyses of daily minimum and maximum surface temperatures. We then train a deep learning autoregressive model in two otherwise identical experiments with one using original reanalyses and the other using the bias-corrected training data. Results show that bias correction substantially improves the spatial, temporal, and inter-variable dependencies of surface temperatures. The deep learning model trained on bias-corrected data produces more accurate
    
[^229]: AutoDP：在异构嵌入式设备上自动化模型部署

    AutoDP: Automating Model Deployment on Heterogeneous Embedded Devices

    [https://arxiv.org/abs/2612.27689](https://arxiv.org/abs/2612.27689)

    AutoDP利用AI智能体分析算子与推理引擎的兼容性，自动将AI模型分割为算子片段并由多个推理引擎联合优化执行，实现了异构嵌入式设备上模型部署的全流程自动化。

    

    在嵌入式设备上部署开源AI模型时，我们发现模型的并非所有算子都能被异构嵌入式设备上的推理引擎完全支持。这种模型-引擎不匹配问题会导致严重的性能损失或额外的编程工作量。具体而言，模型推理要么需要回退到低效的CPU运行时，要么需要手动打补丁将必要但不受支持的算子注册到推理引擎中，这一过程费时费力且容易出错。为缓解这一实际问题，我们提出了AutoDP，旨在自动化整个嵌入式模型部署工作流程。为此，AutoDP自动将AI模型分割为算子片段，并利用多个推理引擎对这些片段进行联合优化与执行。特别地，AutoDP采用AI智能体分析算子与引擎之间的兼容性，并采用一种新颖的贪心跨引擎推理算法……

    arXiv:2612.27689v1 Announce Type: cross  Abstract: While deploying open-source AI models on embedded devices, we found that not all operators of the models are fully supported by inference engines on heterogeneous embedded devices. This model-engine mismatch issue results in either a substantial performance penalty or additional programming workload. Specifically, model inference needs to either fall back to inefficient CPU runtimes or require manual patches to register necessary yet unsupported operators into inference engines, which is labor-intensive and error-prone. To mitigate this practical issue, we present AutoDP1, which aims to automate the entire embedded model deployment workflow. To this end, AutoDP automatically partitions AI models into operator segments and leverages multiple inference engines to jointly optimize and execute the segments. In particular, AutoDP employs AI agents to analyze operator-engine compatibility and adopts a new greedy cross-engine inference algori
    
[^230]: 用于弹性AI-RAN推理的StruJEPA：结构掩码预测学习与预算感知部署

    StruJEPA for Elastic AI-RAN Inference: Structure-Masked Predictive Learning and Budget-Aware Deployment

    [https://arxiv.org/abs/2612.27688](https://arxiv.org/abs/2612.27688)

    提出StruJEPA弹性推理框架，将弹性子网视为完整模型的结构掩码视图，通过共享补全模块与层感知结构预测器进行预测学习，使AI-RAN中的紧凑子网能适应动态计算预算并近似完整模型的功能行为。

    

    在无线接入网（RAN）中部署人工智能（AI）需要能够适应动态计算预算，同时满足严格时延约束的推理模型。然而，现有的大多数AI-RAN研究聚焦于为固定模型架构优化任务精度，在很大程度上忽视了弹性部署的必要性。为解决这一局限，本文提出了一种结构掩码联合嵌入预测架构（StruJEPA），这是一种基于结构掩码预测学习的AI-RAN弹性推理框架。StruJEPA将每个弹性子网表述为完整模型的一种结构掩码视图。在训练过程中，共享补全模块为缺失组件提供可学习的表示，同时层感知结构预测器将这些共享表示映射为层特定的结构先验，使紧凑子网能够更好地近似完整模型的功能行为。

    arXiv:2612.27688v1 Announce Type: cross  Abstract: Deploying artificial intelligence (AI) in radio access networks (RANs) requires inference models that can adapt to dynamic computation budgets while meeting stringent latency constraints. However, most existing AI-RAN studies focus on optimizing task accuracy for fixed model architectures, largely overlooking the necessity of elastic deployment. To address this limitation, this paper proposes a structure-masked joint embedding predictive architecture (StruJEPA), an elastic inference framework based on structure-masked predictive learning for AI-RAN. StruJEPA formulates each elastic subnet as a structure-masked view of the full model. During training, a shared completion block provides learnable representations for the missing components, while a layer-aware structure predictor maps these shared representations to layer-specific structural priors, enabling compact subnets to better approximate the functional behavior of the full model. 
    
[^231]: 适配器复用带来什么：早期收益与源选择的代价

    What Adapter Reuse Buys: Early Gains and the Cost of Source Selection

    [https://arxiv.org/abs/2612.27687](https://arxiv.org/abs/2612.27687)

    该论文发现在冻结骨干网络的OFT持续学习中，用已训练适配器初始化新适配器相比恒等初始化可稳定带来3.97至5.96点的早期F1提升，但收益集中在训练最初阶段且依赖于源适配器的选择。

    

    我们隔离出持续任务获取中的一个决策：是从恒等初始化开始训练一个新的适配器，还是从先前训练好的适配器副本进行初始化。我们在正交微调（OFT）的设置下研究这一决策，使用冻结的主干网络、包含23个源适配器的适配器库，以及涵盖问答、分类、生成和编辑的12个Super-Natural Instructions任务。所有任务都被转化为文本到文本的预测形式，并使用小写化的空格分词F1（即词元精确率与召回率的调和平均数）将每个生成的输出与参考答案进行评分比较。我们在三个配对随机种子和八个验证检查点上，比较了恒等初始化（我们称之为冷训练）与六种复用策略。每种复用策略都使验证曲线的平均词元F1提升了3.97至5.96个点，且目标自助法置信区间均大于零。这种收益显著但短暂：总增益的58%至88%出现在第25步。

    arXiv:2612.27687v1 Announce Type: cross  Abstract: We isolate one decision in continual task acquisition: whether to train a new adapter from the identity initialization or initialize it from a copy of a previously trained adapter. We study this decision for Orthogonal Fine-Tuning (OFT) using a frozen backbone, a library of 23 source adapters, and 12 Super-Natural Instructions tasks spanning question answering, classification, generation, and editing. All tasks are cast as text-to-text prediction, and we score each generated output against its reference using lowercased whitespace-token F1, the harmonic mean of token precision and recall. We compare identity initialization, which we call cold training, with six reuse policies over three paired seeds and eight validation checkpoints. Every reuse policy improves mean validation-curve token F1 by 3.97-5.96 points, with target-bootstrap intervals above zero. The benefit is sharp but short-lived: 58-88% of the summed gain appears at step 25
    
[^232]: 一个用于阿尔茨海默病风险分析的模块化多智能体AI解释框架及因果关联研究

    A Modular Multi agent AI Explanation Framework and Causal Association Study for Risk Analysis of Alzheimer's Disease

    [https://arxiv.org/abs/2612.27684](https://arxiv.org/abs/2612.27684)

    该论文提出一个模块化多智能体AI解释框架，整合机器学习分类、可解释AI（XAI）因素识别和双重机器学习（DML）因果推断，实现阿尔茨海默病的风险预测、患者特异性决定因素分析及生活方式因素的因果关联评估。

    

    阿尔茨海默病（AD）是全球痴呆症的首要病因，也是一项重大的公共卫生挑战。机器学习（ML）可以实现强大的预测性能，但仅靠预测无法区分临床预测因子与潜在可干预改变的因素。我们开发了用于AD分类的机器学习模型，使用可解释人工智能（XAI）识别全局性和患者特异性的决定因素，使用双重机器学习（DML）评估生活方式的关联性，并将这些组件整合在一个模块化多智能体框架中。这项横断面研究分析了一个包含2,149名60至90岁个体的公开数据集，以二分类的AD诊断作为主要结局指标。使用AUROC、AUPRC、灵敏度、特异度、精确率、F1分数和准确率评估模型性能。风险因素分析包括LASSO、弹性网络（Elastic Net）、随机森林、梯度提升和SHAP方法。交叉拟合DML评估了协变量调整后的生活（方式因素与AD的关联）。

    arXiv:2612.27684v1 Announce Type: cross  Abstract: Alzheimer disease (AD) is the leading cause of dementia worldwide and a major public health challenge. Machine learning (ML) can achieve strong predictive performance, but prediction alone does not distinguish clinical predictors from potentially modifiable factors. We developed ML models for AD classification, identified global and patient specific determinants using explainable artificial intelligence (XAI), evaluated lifestyle associations using double machine learning (DML), and integrated these components within a modular multiagent framework. This cross sectional study analyzed a public dataset of 2,149 individuals aged 60 to 90 years with binary AD diagnosis as the primary outcome. Performance was evaluated using AUROC, AUPRC, sensitivity, specificity, precision, F1 score, and accuracy. Risk factor analyses included LASSO, Elastic Net, Random Forest, Gradient Boosting, and SHAP. Cross fitted DML evaluated covariate adjusted life
    
[^233]: 面向齿轮几何评定的三维点云联邦学习

    Federated learning of 3D point clouds for geometric qualification of gears

    [https://arxiv.org/abs/2612.27682](https://arxiv.org/abs/2612.27682)

    该论文提出利用联邦学习在保护数据隐私的前提下，使分布式工厂能够协作训练基于PointNet++的三维点云模型，从而实现对齿轮几何精度的合格性评定。

    

    几何精度对制造零件的功能性、可靠性和安全性至关重要，因此基于测量的零件合格性评定是现代制造中的一项基础任务。虽然基于深度学习的三维（3D）点云数据分析可以在质量检测任务上达到很高的精度，但其有效性依赖于充足的标注训练数据。然而，这类数据通常分散在各个工厂中，由于隐私和商业专有信息的限制，以及3D点云文件体积庞大，难以集中汇总。在本工作中，我们研究了联邦学习（FL）作为一种保护隐私且数据高效的框架，用于在分布式制造环境中进行协作式模型训练。基于PointNet++的模型分别在集中式学习、联邦学习和个体式（各工厂单独）学习三种模式下进行训练，并在来自合成数据集的三种齿轮设计和四个质量等级上进行了评估。

    arXiv:2612.27682v1 Announce Type: new  Abstract: Geometric accuracy is critical to the functionality, reliability, and safety of manufactured components, making measurement-based part qualification a fundamental task in modern manufacturing. While deep learning-based analysis of three-dimensional (3D) point cloud data can achieve high accuracy on quality inspection tasks, its effectiveness depends on access to sufficient labeled training data. However, such data are often distributed across factories and are difficult to aggregate centrally due to privacy and proprietary constraints and the large file sizes of 3D point clouds. In this work, we investigate federated learning (FL) as a privacy-preserving and data-efficient framework for collaborative model training across distributed manufacturing environments. A PointNet++-based model is trained under centralized, federated, and individual (per-factory) learning and evaluated on three gear designs and four quality classes from the synth
    
[^234]: NuXS：自适应计算混合专家模型的高效执行

    NuXS: Efficient Execution of Adaptive-Compute MoEs

    [https://arxiv.org/abs/2612.27681](https://arxiv.org/abs/2612.27681)

    提出NuXS系统，通过空循环、空感知内核和空感知专家并行三项技术，实现自适应计算MoE的高效执行，显著缩小实际运行时间节省与FLOP减少之间的差距。

    

    混合专家Transformer能够在不按比例增加活跃参数的情况下扩展模型容量。标准的top-K路由为每个token分配K个专家，但越来越多的证据表明，根据输入来分配计算量的自适应路由更为优越。在自适应路由下，实际运行时间的节省相比标准MoE更加落后于FLOP（浮点运算次数）的减少。现有的MoE系统仍会为每个路由槽位调度计算任务，即使该token选择的是输出为零的空专家。我们提出了三项创新：（1）空循环，通过在每层仅初始化一个额外的路由行，即可将预训练的MoE转换为自适应计算；（2）空感知的训练与推理内核，只处理真实路由，同时保持静态形状以支持CUDA Graph重放；（3）空感知专家并行，在设备间均衡真实路由的负载，并将空分配排除在通信之外。与全真实的top-K路由相比，50%的空分配……

    arXiv:2612.27681v1 Announce Type: new  Abstract: Mixture-of-experts (MoE) transformers scale model capacity without a proportional increase in active parameters. Standard top-K routing assigns K experts to every token, but growing evidence favors adaptive routing, which allocates computation according to the input. With adaptive routing, wall-time savings lag even further behind FLOP reductions than in standard MoEs. Existing MoE systems still schedule work for every routing slot, even when a token selects a zero-output null expert. We introduce (1) null-cycling, which converts pretrained MoEs to adaptive computation by initializing a single additional router row per layer; (2) null-aware training and inference kernels that process only real routes while preserving static shapes for CUDA Graph replay; and (3) null-aware expert parallelism that balances real routes across devices and excludes null assignments from communication. Compared with all-real top-K routing, 50% null assignments
    
[^235]: TurboReflect：面向高效智能体反思的基础设施优化

    TurboReflect: Infrastructure Optimization for Efficient Agentic Reflection

    [https://arxiv.org/abs/2612.27680](https://arxiv.org/abs/2612.27680)

    TurboReflect提出了一种无需训练、与模型无关的系统，通过将整个反思程序作为一个整体单元加速，利用程序级上下文复用、KV缓存量化和局部性感知的预填充-解码分离，消除智能体反思中的冗余计算，显著降低推理成本。

    

    智能体反思通过在共享上下文上串联生成、反馈和精炼阶段来提高大语言模型的可靠性，但同时会使推理成本成倍增加。然而，高效的智能体反思面临两个相互耦合的挑战：推理引擎将每个阶段作为独立请求运行，导致共享上下文被冗余预填充；以及在KV缓存量化下加速冗余解码时，会产生依赖于部署的、针对该上下文的验证时间，这可能抵消其收益。我们提出了TurboReflect，这是一个无需训练、与模型无关的系统，它将每个反思程序作为一个整体单元进行加速。针对第一个挑战，程序级上下文复用从前序阶段的KV缓存中原地恢复每个后续阶段，KV缓存量化可容纳更多驻留上下文，而局部性感知的预填充-解码（P/D）分离则优先调度至持有各阶段上下文的实例……

    arXiv:2612.27680v1 Announce Type: cross  Abstract: Agentic reflection improves the reliability of large language models (LLMs) by chaining generation, feedback, and refinement stages over a shared context, while multiplying their inference cost. However, efficient agentic reflection faces two coupled challenges: inference engines run each stage as an independent request, causing redundant prefill of the shared context, and accelerating redundant decoding under KV cache quantization incurs deployment-dependent verification time over this context that can cancel its gains. We propose TurboReflect, a training-free, model-agnostic system that accelerates each reflection program as one unit. For the first challenge, program-level context reuse resumes each later stage from its predecessor's KV cache in place, KV cache quantization fits more resident contexts, and locality-aware prefill-decode (P/D) disaggregation favors the instance that holds each stage's context, within a relative decode-
    
[^236]: 基于扩散分数函数势能学习的隐式流形重建

    Implicit Manifold Reconstruction by Potential Learning with Diffusion Score Function

    [https://arxiv.org/abs/2612.27677](https://arxiv.org/abs/2612.27677)

    该论文证明了扩散模型的缩放分数函数在流形附近可逼近最近点投影，并提出基于经验分数拟合的势能学习框架，实现从无向点云的隐式流形重建。

    

    我们提出了一种分数引导的势能学习框架，用于从无向点云中进行隐式流形重建。在方差爆炸扩散过程中，向流形支撑的分布 μ 添加尺度为 σ 的各向同性高斯噪声 φ_σ，会产生边际密度 p_σ = φ_σ * μ，其分数为 s_σ = ∇ log p_σ。我们证明，在目标流形 M 的 O(σ) 管状邻域内一致地，缩放后的分数满足 σ² s_σ(x) = π(x) - x + O(σ²)，其中 π(x) 表示到流形 M 的最近点投影。我们利用高斯加权样本重心直接从输入点云计算经验分数，并建立了逐点高概率投影估计。随后，我们通过在流形附近拟合经验分数位移并保持分数方向对齐，学习势能 H_θ = ½Φ_θ²。

    arXiv:2612.27677v1 Announce Type: new  Abstract: We propose a score-guided potential learning framework for implicit manifold reconstruction from unoriented point clouds. In the variance-exploding diffusion process, adding isotropic Gaussian noise $\phi_\sigma$ of scale $\sigma$ to a manifold-supported distribution $\mu$ produces the marginal density $p_\sigma = \phi_\sigma * \mu$ with score $s_\sigma = \nabla \log p_\sigma$. We prove that, uniformly in an $O(\sigma)$-tubular neighborhood of the target manifold $M$, the scaled score satisfies $\sigma^2 s_\sigma(x) = \pi(x) - x + O(\sigma^2)$, where $\pi(x)$ denotes the nearest-point projection onto $M$. We compute an empirical score directly from the input point cloud using Gaussian-weighted sample barycenters. We establish a pointwise high-probability projection estimate. We then learn a potential $H_\theta = \frac{1}{2}\Phi_\theta^2$ by fitting the empirical score displacement near the manifold and retaining score-direction alignment
    
[^237]: PhysOne 1.0：面向物理基础模型的几何感知注意力与混合专家架构

    PhysOne 1.0: Geometry-Aware Attention and Mixture-of-Experts for Physics Foundation Model

    [https://arxiv.org/abs/2612.27674](https://arxiv.org/abs/2612.27674)

    PhysOne是一个跨工程领域的物理基础模型，通过几何感知的多尺度注意力机制共享几何表示，并结合混合专家架构针对不同物理任务进行专门变换，可统一处理飞机气动、车辆碰撞、超材料等多种仿真任务。

    

    跨工程领域训练单一神经模拟器十分困难，因为几何结构和控制方程在不同任务之间存在差异。我们提出了PhysOne，这是一种稀疏神经算子，它能够在不同领域之间共享几何表示，并使用专门的专家来处理依赖于物理的变换。连续编码器利用每个计算点的坐标以及可用的几何、材料、边界和运行条件数据来表示该点。多尺度注意力机制利用相对位置、朝向和邻域结构来捕捉点与点之间的相互作用。一个top-k路由器将局部特征与几何的全局摘要相结合，从而在每个点处选择合适的专家。共享专家和跨物理记忆将各个任务联系起来，而任务特定的解码器则恢复出具有不同物理含义和维度的物理场。我们在飞机空气动力学、车辆碰撞动力学、超材料等领域对该模型进行了评估。

    arXiv:2612.27674v1 Announce Type: cross  Abstract: Training a single neural simulator across engineering domains is difficult because both the geometry and the governing equations vary across tasks. We introduce PhysOne, a sparse neural operator that shares geometric representations across domains and uses specialized experts for physics-dependent transformations. A continuous encoder represents each computational point using its coordinates and the available geometric, material, boundary, and operating-condition data. Multiscale attention captures interactions between points using relative position, orientation, and neighborhood structure. A top-$k$ router combines local features with a global summary of the geometry to select experts at each point. A shared expert and cross-physics memory connect the tasks, while task-specific decoders recover fields with different physical meanings and dimensions. We evaluated the model in aircraft aerodynamics, vehicle crash dynamics, metamaterial 
    
[^238]: DamBreakNet：一种以溃坝洪水过程线为条件的用于溃坝洪水制图的卷积神经网络

    DamBreakNet: A Hydrograph-Conditioned Convolutional Neural Network for Dam-Break Flood Mapping

    [https://arxiv.org/abs/2612.27671](https://arxiv.org/abs/2612.27671)

    DamBreakNet以溃坝洪水过程线为条件，利用在二维全动量水动力模拟上训练的卷积神经网络，能以远快于传统水动力模型的速度从地形、土地覆盖、土壤等数据预测溃坝洪水的最大淹没范围、水深、流速和危险性，并在数百座大坝（包括从未见过的流域和更小水库）上验证了其性能。

    

    到2050年，全球大部分人口将居住在20世纪修建的大坝下游，然而许多大坝缺乏用于溃决规划、风险评估和备灾工作的洪水地图。在巴西，1308座被评定为高风险且高潜在损害的大坝中，仅有128座报告了紧急行动计划。二维水动力模型可以绘制这类洪水图，但在复杂地形上可能需要数小时至数天的计算时间。DamBreakNet是一种在二维全动量模拟数据上训练的卷积神经网络，可根据地形、土地覆盖、土壤以及溃坝洪水过程线，在传统方法所需时间的极小一部分内预测最大洪水淹没范围、水深、流速和危险性。该模型在382座大坝上训练，并在来自 withheld 流域的34座大坝以及232座水库规模均小于任何训练样本大坝的大坝上进行测试。对每座大坝，研究者还运行了一种经验方法（LNEC/ANA）、一种地形方法（HAND）和一个一维全动量模型，并对所有方法进行评分……

    arXiv:2612.27671v1 Announce Type: cross  Abstract: By 2050, most of the world's population will live downstream of a dam built in the 20th century, yet many dams lack a flood map for failure planning, risk assessment, and preparedness. In Brazil, only 128 of the 1,308 dams rated high risk and high potential damage report an Emergency Action Plan. Two-dimensional hydrodynamic models can map these floods but may need hours to days of computation over complex terrain. DamBreakNet, a convolutional neural network trained on two-dimensional full-momentum simulations, predicts maximum flood extent, depth, velocity, and hazard from terrain, land cover, soil, and the breach hydrograph in a fraction of that time. We trained it on 382 dams and tested it on 34 dams from withheld basins and on 232 dams with smaller reservoirs than any training dam. On every dam we also ran an empirical method (LNEC/ANA), a terrain method (HAND), and a one-dimensional full-momentum model (HydroHP), and scored all fo
    
[^239]: Phase-MoE：一种协同设计方法，用于限制块扩散语言模型中的专家爆炸问题

    Phase-MoE: A Co-Design to Bound the Expert Explosion in Block Diffusion Language Models

    [https://arxiv.org/abs/2612.27657](https://arxiv.org/abs/2612.27657)

    该论文提出Phase-MoE协同设计方法，通过协调专家路由与请求调度，解决块扩散语言模型中多个token共同激活大量专家所导致的“专家爆炸”内存带宽瓶颈问题。

    

    块扩散语言模型（BDLMs）以自回归方式生成块，并使用双向注意力并行地对每个块内的token进行去噪。增加模型容量的标准方法是使用专家混合。在块解码期间，路由器会为每个token单独选择专家。尽管每个token只使用少数几个专家，但一个块中的所有token可能共同激活大部分专家池，这种现象被称为“专家爆炸”。将这些专家的权重从高带宽内存（HBM）加载到片上SRAM中，会使解码过程受内存带宽限制。在连续批处理下，各请求在内容和去噪阶段上各不相同，这进一步限制了跨请求的专家权重复用。我们证明，即使每个请求只使用少量专家，一起解码的多个请求也可能激活某一层中几乎所有被路由的专家。在这项工作中，我们协同设计专家路由与请求调度……（摘要在此处被截断）

    arXiv:2612.27657v1 Announce Type: new  Abstract: Block diffusion language models (BDLMs) generate blocks autoregressively and use bidirectional attention to denoise the tokens within each block in parallel. A standard way to increase model capacity is to use a mixture of experts (MoE).   During block decoding, the router selects experts separately for each token. Although each token uses only a few experts, the tokens in a block can collectively activate most of the expert pool. This phenomenon is known as Expert Explosion. Loading the weights of these experts from high-bandwidth memory (HBM) into on-chip SRAM can make decoding memory-bound. Under continuous batching, requests also differ in content and denoising phase, which further limits the reuse of expert weights across requests. We show that, even when each request uses few experts, requests decoded together can activate nearly all the routed experts in a layer.   In this work, we coordinate expert routing and request scheduling 
    
[^240]: SkipBand：在“难但不过难”的问题上训练视觉语言模型

    SkipBand: Training VLMs on Questions That Are Hard, but Not Too Hard

    [https://arxiv.org/abs/2612.27653](https://arxiv.org/abs/2612.27653)

    提出 SkipBand 方法：仅通过一次前向传播即可按模型对正确答案的置信度对问题排序，跳过模型最不自信的过难问题，在“难但不过难”的问题带上训练视觉语言模型，同时避免了传统难度选择器需预先对全部问题生成响应的巨大开销。

    

    视觉语言模型展现出令人印象深刻的图像与文本联合解读能力，而带有可验证奖励的强化学习能在答案可被检验的任务上进一步增强这一能力。通过采样响应来估计每个问题难度的选择器，必须在训练开始前对整个问题池生成响应，在我们的设定中，这一开销相当于训练本身生成响应量的五分之一。UFO-RL 通过在一次前向传播中按模型对正确答案的置信度对问题排序，从而避免了这一开销，并基于“中等难度的问题最有用”这一假设，在置信度最接近问题池均值的问题上进行训练。我们将这一评分应用于视觉多项选择题，但在排序的不同部分进行训练。UFO-RL 在排序的中间部分进行训练，而 SkipBand 则跳过模型最不自信的问题，在……的问题带上进行训练（摘要在此处被截断）。

    arXiv:2612.27653v1 Announce Type: cross  Abstract: Vision-language models show an impressive ability to interpret images and text together, and reinforcement learning with verifiable rewards strengthens it on tasks whose answers can be checked. Selectors that estimate each question's difficulty from sampled responses must generate responses to the whole pool before training begins, which in our setting costs a fifth as many generated responses as the training run itself. UFO-RL avoids this cost by ranking questions in one forward pass, by the model's confidence in the correct answer, and it trains on the questions nearest the pool's mean confidence, based on the assumption that questions of intermediate difficulty are the most useful. We apply this score to visual multiple-choice questions but train on a different part of the ranking. UFO-RL trains on the middle of the ranking, whereas SkipBand skips the questions the model is least confident on and trains on the band of questions that
    
[^241]: 基于大语言模型的节能反编译：在受限硬件上通过两阶段流水线实现

    Energy-Efficient LLM-Based Decompilation via a Two-Stage Pipeline on Constrained Hardware

    [https://arxiv.org/abs/2612.27649](https://arxiv.org/abs/2612.27649)

    本文提出一种可在受限硬件上运行的轻量级两阶段反编译流水线，利用微调的7B模型进行反编译、仅推理的24B模型修复编译错误，将基于大语言模型的反编译扩展至多函数程序，同时大幅降低能耗与资源需求。

    

    大语言模型（LLM）的最新进展使二进制可执行文件的反编译取得了长足进步。然而，现有方法仍然高度消耗资源，且主要针对单函数程序。在这项工作中，我们提出了一种轻量级的两阶段反编译流水线，旨在受限硬件上运行，同时将基于大语言模型的反编译扩展到多函数程序。我们构建了一个新的数据集，其中包含合成但结构多样的C程序及其对应的汇编代码，这些代码由两个不同的大语言模型生成，以在训练数据和测试数据之间刻意引入分布偏移。我们的系统依赖于一个微调的7B参数模型进行主要反编译，以及一个仅用于推理的24B参数修正模型进行针对性的编译错误修复，从而在严格的内存和计算约束下实现高效处理。为了能够与先前工作进行直接比较，我们调整了……（原文摘要在此处被截断）

    arXiv:2612.27649v1 Announce Type: cross  Abstract: Recent advances in large language models (LLMs) have enabled substantial progress in decompiling binary executables. Yet, current approaches remain highly resource-intensive and mainly target single-function programs. In this work, we present a lightweight two-stage decompilation pipeline designed to operate on constrained hardware while extending LLM-based decompilation to multi-function programs. We construct a new dataset of synthetic yet structurally diverse C programs and their corresponding assembly code, generated using two distinct LLMs to enforce a deliberate distributional shift between the training and testing data. Our system relies on a fine-tuned 7B-parameter model for primary decompilation and a secondary, inference-only 24B-parameter correction model for targeted compilation-error repair, enabling efficient processing under strict memory and compute constraints. To enable a direct comparison with prior work, we adapt th
    
[^242]: 结构先于规模？关于面向大语言模型生成式检索的用户交互历史格式化的探索性证据

    Structure Before Scale? Exploratory Evidence on Formatting User Interaction Histories for LLM-based Generative Retrieval

    [https://arxiv.org/abs/2612.27648](https://arxiv.org/abs/2612.27648)

    该论文发现在基于大语言模型的生成式推荐中，仅改变用户交互历史的格式化方式（如加入近期性标记、媒体类型和动作标签）即可大幅提升检索性能，据此提出“结构先于规模”的假设——应先优化模型输入的结构，再扩大输入的规模。

    

    大语言模型（LLM）可以通过直接在用户交互历史（UIH）上微调来适应推荐任务，但UIH的序列化方式通常被视为无关紧要的细节。在信息流推荐场景中，在保持模型、语义ID（SID）和训练方案完全不变的情况下，仅改变UIH的格式，就能使照片帖子的精确Recall@400最高提升69.6%，视频帖子最高提升32.7%。研究得出五点结论：加入近期性标记有帮助；标注媒体类型是单项最大的改进；为每个行为添加动作标签能获得最佳的语义召回，但精确视频召回略有下降；移除看似微弱的事件会损害性能；更长或更宽泛的历史几乎不带来增益。在匹配对比实验中，仅对新交互进行监督训练可进一步将精确Recall@400提升34.3%。这些结果启发了“结构先于规模”的假设：在扩大模型所见内容的规模之前，应先优化模型所见内容的结构。

    arXiv:2612.27648v1 Announce Type: new  Abstract: Large language models (LLMs) can be adapted to recommendation by fine-tuning directly on user interaction histories (UIHs), yet UIH serialization is usually treated as incidental. On Feed Recommendations, keeping the model, semantic IDs (SIDs), and training recipe fixed and changing only the UIH format lifts exact Recall@400 by up to 69.6% on photo and 32.7% on video posts. Five takeaways emerge: recency tokens help; media type is the largest single improvement; tagging every action gives the best semantic recall at slightly lower exact video recall; removing apparently weak events hurts; and longer or broader histories add little. In a matched comparison, supervising only new interactions further improves exact Recall@400 by 34.3%. These results motivate a structure-before-scale hypothesis: fix what the model sees before scaling what it sees.
    
[^243]: 作为随机图的履约网络：两种度分布预测聚合行为

    Fulfillment Networks as Random Graphs: Two Degree Distributions Predict Aggregate Behavior

    [https://arxiv.org/abs/2612.27640](https://arxiv.org/abs/2612.27640)

    该论文提出将履约网络的库存快照建模为随机二部图，仅利用产品广度和设施广度两种度分布校准配置模型，即可准确预测订单履约相关事件的聚合概率。

    

    关于一个履约网络的库存状态，人们需要了解多少信息，才能判断它是否已为下一个订单做好了充分准备？我们将库存快照建模为一个随机二部图，将产品与其有货的设施连接起来。我们的库存配置模型根据图上观测到的度分布进行校准，除此之外边是独立抽取的。度编码了两个运营量：产品广度，即存储某产品的设施所占的比例；设施广度，即某设施的有货品类所覆盖的需求比例。利用来自全球最大履约网络之一的细粒度数据，我们将预测概率与数百个事件的观测频率进行比较：某产品在附近是否有货、单个设施能否履约整个订单、以及多个设施能否做到这一点。这些事件涵盖了订单规模、距离、购物篮构成等方面。

    arXiv:2612.27640v1 Announce Type: new  Abstract: How little can one know about a fulfillment network's inventory state and still assess whether it is well positioned for the next order? We model a snapshot of stocking as a random bipartite graph linking products to facilities where they are in stock. Our inventory configuration model is calibrated to the graph's observed degree distributions, with edges otherwise drawn independently. The degrees encode two operational quantities: product breadth, the fraction of facilities stocking a product, and facility breadth, the fraction of demand covered by a facility's in-stock assortment. Using granular data from one of the world's largest fulfillment networks, we compare predicted probabilities with observed frequencies for several hundred events: a product being available nearby, one facility being able to fulfill an entire order, and multiple facilities being able to do so. These events span order sizes, distances, basket compositions, and 
    
[^244]: 求解定量CEST MRI中Bloch–McConnell方程的反问题

    Solving the Inverse Problem for the Bloch--McConnell Equations in Quantitative CEST MRI

    [https://arxiv.org/abs/2612.27629](https://arxiv.org/abs/2612.27629)

    本文提出将未知参数场的隐式神经表示与可微分Bloch-McConnell前向求解器相结合来求解定量CEST MRI的非线性反问题，并通过收缩性分析证明数值求解器的前向稳定性是实现高效参数重构的关键。

    

    从有限采样的化学交换饱和转移（CEST）Z谱中恢复空间变化的池分数和交换速率，是一个涉及耦合且需反复求解的Bloch-McConnell（BM）动力学的非线性参数辨识问题。我们利用未知参数场的隐式神经表示（INR）和可微分的BM前向映射来构建该问题。坐标网络提供了共享的空间参数化，而谱保真项和频率导数项则定义了数据差异。对于刚性的、射频驱动的前向系统，我们比较了多种可微分求解器，其中Radau IIA在所考虑的求解器中取得了最佳的整体性能。对底层动力学的收缩性分析验证了实验证据，表明数值求解器的前向稳定性对于高效重构目标参数场至关重要。

    arXiv:2612.27629v1 Announce Type: new  Abstract: Recovering spatially varying pool fractions and exchange rates from finitely sampled chemical exchange saturation transfer (CEST) Z-spectra is a nonlinear parameter-identification problem with coupled and repeatedly evaluated Bloch-McConnell (BM) dynamics. We formulate this problem using an implicit neural representation (INR) of the unknown parameter field and a differentiable BM forward map. The coordinate network provides a shared spatial parameterization, while spectral fidelity and frequency-derivative terms define the data discrepancy. For the stiff, radio-frequency-driven forward system, we compare different differentiable solvers, with Radau IIA providing the best overall performance among those considered. A contractivity analysis of the underlying dynamics validates the empirical evidence, explaining that the forward stability of the numerical solver is fundamental for an efficient reconstruction of the desired parameter fields
    
[^245]: 挑战与解决方案：将LLM原生生成式检索扩展到大规模信息流推荐

    Challenges and Solutions: Scaling LLM-Native Generative Retrieval to Large-scale In-Feed Recommendations

    [https://arxiv.org/abs/2612.27628](https://arxiv.org/abs/2612.27628)

    该论文将LLM原生生成式检索扩展到大规模信息流推荐场景，指出推理时输出推理依据会导致检索多样性坍缩等挑战，并提出将推理数据用作推荐基础而非推理时输出的解决方案。

    

    大语言模型（LLM）和推理模型的近期成功激发了LLM原生的生成式检索，即利用它们的语言和推理能力。这类模型首先将物品和用户标记化为语义ID（SIDs），并将其锚定在语言中，进而学习推荐系统本身：物品和用户是什么，以及它们为何产生交互。由于骨干网络仍然是LLM，它还可以在推荐出SIDs之前先输出一段推理依据。因此，推理型推荐模型引起了广泛关注。我们报告了该方法在大规模信息流推荐（IFR）中的应用，描述了三个挑战及其解决方案。首先，推理时进行推理会缩小探索空间：单一推理依据会制约整个束搜索过程并导致检索多样性坍缩，这在用户兴趣高度分散的IFR场景中代价高昂。我们证明推理数据在用作推荐基础而非在推理时输出时，仍能保留其意义。其次……（摘要在此处截断）

    arXiv:2612.27628v1 Announce Type: new  Abstract: Recent successes of large language models (LLMs) and reasoning models have inspired LLM-native generative retrieval, leveraging their language and reasoning capabilities. Such a model first tokenizes items and users as semantic IDs (SIDs), grounds them in language, then learns the recommendation system itself: what items and users are, and why they interact. As the backbone remains a LLM, it can also emit a rationale before the SIDs it recommends. Reasoning recommendation models have therefore attracted attention. We report on this approach for large-scale In-Feed Recommendations (IFR), describing three challenges and solutions. First, inference-time reasoning narrows exploration: a single rationale conditions the entire beam and collapses retrieval diversity, costly on IFR where user interests are highly diffuse. We show reasoning data retains its meaning when used as recommendation foundation rather than emitted at inference. Second, b
    
[^246]: 物理复杂性的生成式计算微积分

    A Generative Computational Calculus of Physical Complexity

    [https://arxiv.org/abs/2612.27622](https://arxiv.org/abs/2612.27622)

    该论文将复杂性测量从静态估计反转为“从热平衡组装数据所需的动力学功”，利用基于分数的扩散模型从单一训练网络中可计算地同时提取随机性、规则性与复杂性三种协同度量。

    

    对经验数据复杂性的量化目前仍分散在各种互不兼容的度量之中，而最深层的理论构造——Kolmogorov复杂度、逻辑深度和有效复杂性——在形式上都是不可计算的。本文通过非平衡统计力学反转了经典的测量程序：我们不再将静态估计器“应用于”数据，而是追问从热平衡态“组装”出数据需要多少动力学功。我们借助基于分数的扩散模型使组装过程可操作化：其前向（数据→噪声）的Fokker–Planck弛豫与反向（噪声→数据）的概率流输运构成一对精确的逆过程，恰如微分与积分的关系。从一个训练好的分数网络中，我们可以提取出协同一致的多种读出量：随机性（精确的信源编码码长）、规则性（尺度分辨的互信息谱）以及复杂性（相对于……的过剩Fisher信息）。

    arXiv:2612.27622v1 Announce Type: cross  Abstract: Quantifying the complexity of empirical data remains fragmented across incompatible measures, while the deepest theoretical constructs---Kolmogorov complexity, logical depth, and effective complexity---are formally uncomputable. Here we invert the classical measurement program through non-equilibrium statistical mechanics: rather than applying a static estimator \emph{to} data, we ask how much dynamical work is required to \emph{assemble} the data from thermal equilibrium. We operationalize assembly via score-based diffusion, whose forward (data$\to$noise) Fokker--Planck relaxation and reverse (noise$\to$data) probability-flow transport form exact inverse arms, in analogy with differentiation and integration. From a single trained score network we extract coordinated readouts of randomness (an exact source-coding codelength), regularity (a scale-resolved mutual-information spectrum), and complexity (the excess Fisher information over t
    
[^247]: 基于机器学习引导优化的 MLIR 内联

    Inlining MLIR with Machine Learning Guided Optimization

    [https://arxiv.org/abs/2612.27620](https://arxiv.org/abs/2612.27620)

    本论文在 LLVM MLGO 框架的扩展中结合强化学习与模仿学习，直接从 MLIR 学习内联策略，以替代传统人工设计的启发式方法，从而提升优化在多样化代码上的泛化能力。

    

    编译器优化需要在执行性能、代码大小和编译成本等相互竞争的目标下选择转换策略。由于评估所有可能的优化决策和转换序列通常并不现实，编译器依赖启发式方法和成本模型来估计单个转换的收益。传统的 LLVM 中间表示（IR）优化遍主要依赖人工设计的启发式方法，这些方法在常见工作负载上表现良好，但在结构独特的代码上可能难以有效泛化。本工作研究了在 LLVM 机器学习引导优化（MLGO）框架的扩展中，将强化学习（RL）与模仿学习（IL）相结合，直接从多层中间表示（MLIR）中学习内联策略。具体而言，所提出的方法将学习到的内联决策应用于 LLVM 方言

    arXiv:2612.27620v1 Announce Type: cross  Abstract: Compiler optimization involves selecting transformations under competing objectives, including execution performance, code size, and compilation cost. Because evaluating all possible optimization decisions and transformation sequences is generally impractical, compilers rely on heuristics and cost models to estimate the profitability of individual transformations. Traditional LLVM Intermediate Representation (IR) optimization passes rely largely on manually designed heuristics, which can perform well across common workloads but may not generalize effectively across structurally unique codes.   This work investigates the use of reinforcement learning (RL) with a combination of imitation learning (IL) within an extension of the LLVM Machine Learning Guided Optimization (MLGO) framework to learn inlining policies directly from Multi-Level IR (MLIR). Specifically, the proposed approach applies learned inlining decisions to the LLVM dialect
    
[^248]: Kronecker预处理器的在线子空间追踪：部分刷新SOAP与低秩耦合KL-Shampoo

    Online Subspace Tracking for Kronecker Preconditioners: Partial-Refresh SOAP and Low-Rank Coupled KL-Shampoo

    [https://arxiv.org/abs/2612.27616](https://arxiv.org/abs/2612.27616)

    该论文提出通过在线追踪特征子空间的方式复用上一次的特征基（从完整基、主导特征子空间到低秩草图），大幅降低SOAP和KL-Shampoo等Kronecker预条件优化器的基更新开销，同时保持接近原有基线的性能。

    

    Kronecker因子化优化器（如SOAP和KL-Shampoo）在语言模型上相比AdamW能达到更低的每token损失，但随着网络层变宽，保持其Kronecker因子的特征基不断更新变得代价高昂。由于这些因子是梯度统计量的滑动平均且漂移缓慢，每次刷新都可以从上一次的基出发，正如实际的SOAP实现已经采用的做法。我们探究这种复用能够延伸到何种程度：从完整基，到其主导特征子空间，再到低秩草图（sketch）。SOAP在旋转后的基中保存Adam的动量，因此每次基变化都必须传输这些动量；而耦合KL-Shampoo在参数坐标中保存动量，仅使用基来构建白化器。在124M和417M参数规模的FineWeb-Edu预训练中，我们首先确认了基线结果：单侧SOAP在417M参数下与调优后的双侧SOAP在0.003 nats范围内表现相当，同时优化器状态字节数减少68%，优化器耗时降低6.5倍。ProcrustesSOAP仅刷新主导特征面板……（摘要此处截断）

    arXiv:2612.27616v1 Announce Type: cross  Abstract: Kronecker-factored optimizers such as SOAP and KL-Shampoo reach lower loss per token than AdamW on language models, but keeping the eigenbases of their Kronecker factors current becomes expensive as layers widen. Because the factors are running averages of gradient statistics and drift slowly, each refresh can start from the previous basis, as practical SOAP already does. We ask how far this reuse extends: from a full basis, to its leading eigenspace, to a low-rank sketch. SOAP keeps Adam's moments in the rotated basis, so every basis change must transport them; coupled KL-Shampoo keeps moments in parameter coordinates and uses the basis only to build whiteners. In FineWeb-Edu pretraining at 124M and 417M parameters, we first confirm the baseline: one-sided SOAP matches tuned two-sided SOAP within 0.003 nats at 417M with 68% fewer optimizer-state bytes and 6.5x lower optimizer time. ProcrustesSOAP, which refreshes only a leading panel 
    
[^249]: 从粗网格到稀疏箱室：面向全球甲烷吸收预测的模拟-观测一体化学习

    From Coarse Grids to Sparse Chambers: Simulation-Observation Integrated Learning for Global Methane Uptake Prediction

    [https://arxiv.org/abs/2612.27610](https://arxiv.org/abs/2612.27610)

    提出了BRIDGE-CH4——一种新颖的神经过程框架，通过联合利用粗粒度过程模型模拟与稀疏箱室观测数据，克服模拟偏差与分辨率不匹配问题，实现更准确的全球甲烷吸收预测。

    

    甲烷吸收是自然甲烷循环的重要组成部分，但由于复杂的生物地球化学控制因素和异构的数据来源，其仍存在高度不确定性。基于过程的模型能够提供空间完整但粗粒度的模拟结果，然而简化的生物地球化学假设和空间平均的输入可能使其产生偏差。相比之下，平方米尺度的箱室测量可以直接观测甲烷吸收，但其在全球范围内分布稀疏且不规则。已有研究采用机器学习方法连接这两类数据源，即在模拟数据上进行预训练，再在观测数据上进行微调。然而，模拟偏差以及空间分辨率、吸收量和时间模式上的不匹配，限制了预训练所获得的模拟知识向观测级预测的迁移。为应对这些挑战，我们提出了BRIDGE-CH4，这是一种新颖的神经过程框架，用于联合模拟-观测的（原文在此截断）

    arXiv:2612.27610v1 Announce Type: new  Abstract: Methane ($\mathrm{CH}_4$) uptake is a major component of the natural methane cycle, yet remains highly uncertain due to complex biogeochemical controls and heterogeneous data sources. Process-based models provide spatially complete but coarse-grained simulations, which can be biased by simplifying biogeochemical assumptions and spatially averaged inputs. In contrast, square-meter-scale chamber measurements directly observe methane uptake, but are sparse and irregularly distributed worldwide. Machine learning approaches have been adopted to connect these sources by pretraining on simulations and fine-tuning on observations. However, simulation biases and mismatches in spatial resolution, uptake magnitude, and temporal patterns limit the transfer of pretrained simulation-derived knowledge to observation-level prediction. To address these challenges, we propose BRIDGE-CH4, a novel neural process framework for joint simulation-observation tr
    
[^250]: HD-ViT with ChainCIM：神经符号视觉模型与RRAM-eDRAM存内计算架构的协同设计

    HD-ViT with ChainCIM: Co-Designing Neuro-Symbolic Vision Models and RRAM-eDRAM Compute-in-Memory

    [https://arxiv.org/abs/2612.27603](https://arxiv.org/abs/2612.27603)

    本文协同设计了HD-ViT神经符号视觉模型与ChainCIM融合式RRAM-eDRAM存内计算架构，通过分层全息约简表示绑定多深度骨干特征并利用短矩阵链的可复用中间结果，实现了高效的少样本边缘学习与推理。

    

    我们提出了HD-ViT和ChainCIM——一个神经符号视觉模型和一个融合式RRAM-eDRAM存内计算（CIM）架构，二者为少样本边缘学习与推理进行协同设计。从算法角度，HD-ViT将预训练的视觉Transformer与分层全息约简表示（HRR）侧存储器相耦合，该侧存储器绑定来自多个骨干网络深度的特征，并将所得支持表示聚合为每个类别的一个原型。在CIFAR-100、CUB-200和Omniglot上的受控对比实验中，该方法在全部15种骨干-数据集设置下，相较最终层线性头和HRR头均提升了会话平均准确率。通过DFT/iDFT绑定、Kronecker分解权重和向量量化（VQ）注意力实现更紧密的神经-符号耦合与压缩，从而暴露出具有可复用中间结果的短矩阵链。从硬件角度，ChainCIM在融合式RRAM-eDRAM存储器内部执行这些矩阵链……（原文摘要在此处被截断）

    arXiv:2612.27603v1 Announce Type: cross  Abstract: We present HD-ViT and ChainCIM, a neuro-symbolic vision model and a fused RRAM-eDRAM compute-in-memory (CIM) architecture that are co-designed for few-shot edge learning and inference. From the algorithm perspective, HD-ViT couples a pretrained vision transformer with a hierarchical holographic reduced representation (HRR) side memory, which binds features from several backbone depths and aggregates the resulting support representations into one prototype per class. Under a controlled comparison on CIFAR-100, CUB-200, and Omniglot, it improves session-averaged accuracy over both final-layer linear and HRR heads across all 15 backbone-dataset settings. Tighter neural-symbolic coupling and compression via DFT/iDFT binding, Kronecker-factorized weights, and vector-quantized (VQ) attention expose short matrix chains with reusable intermediates. From the hardware perspective, ChainCIM executes these matrix chains inside a fused RRAM-eDRAM m
    
[^251]: 一段描述胜过百万次点击

    A Description is Worth a Million Clicks

    [https://arxiv.org/abs/2612.27582](https://arxiv.org/abs/2612.27582)

    仅用物品描述和用户历史评论进行零样本提示的大语言模型，其表现可与基于约一百万次交互训练的协同过滤相媲美，表明文本形式的偏好表示能够匹敌成熟的基于交互信号的推荐算法。

    

    人类偏好的表示指导着搜索、内容推荐流、广告以及大语言模型（LLM）的对齐。几十年来，这些表示都是从固定形式的信号（评分、点赞、点击）中学习得到的，围绕它们也构建了诸如协同过滤等成熟且可扩展的算法。然而，人们更自然地是用语言来表达自己的偏好，如今大语言模型使直接处理这类文本成为可能。在来自Amazon和Goodreads的六个大规模数据集上，我们将基于海量交互数据训练并深度调优的协同过滤方法，与仅通过物品描述和用户历史评论进行提示的零样本大语言模型进行对比。这个简单的文本基线可以与在大约一百万次交互上训练的协同过滤相媲美。为了探究其中原因，我们使用大语言模型将文本提炼为数千个可解释的物品特征以及每位用户对这些特征的明确偏好。这些特征能够预测……

    arXiv:2612.27582v1 Announce Type: cross  Abstract: Representations of human preferences guide search, content feeds, advertising, and large language model (LLM) alignment. For decades, these representations have been learned from fixed-form signals (ratings, likes, clicks), and mature, scalable algorithms such as collaborative filtering were built around them. Yet people express their preferences far more naturally in language. LLMs now make it possible to work with such text directly. On six large-scale datasets from Amazon and Goodreads, we compare collaborative filtering, trained and heavily tuned on abundant interaction data, against a zero-shot LLM prompted with only item descriptions and users' past reviews. This simple text baseline is competitive with collaborative filtering trained on around one million interactions. To probe why, we use LLMs to distill text into thousands of interpretable item characteristics and each user's stated preferences over them. These features predic
    
[^252]: FlowGuide：面向单目端到端自动驾驶的具有危险预判能力的未来运动感知注意力机制

    FlowGuide: Future Motion-Aware Attention with Hazard Anticipation for Monocular End-to-End Driving

    [https://arxiv.org/abs/2612.27577](https://arxiv.org/abs/2612.27577)

    FlowGuide是首个利用预测的未来光流引导注意力并预判危险的单目端到端自动驾驶模型，无需LiDAR或多摄像头即可在CARLA闭环评估中显著提升驾驶表现。

    

    尽管端到端自动驾驶领域进展迅速，但对于那些将摄像头图像直接映射为驾驶动作的学习型驾驶策略而言，两个问题往往仍未解决：它们到底关注什么，以及它们是否能够预判其他道路使用者的运动。我们提出了FlowGuide，据我们所知，这是首个单目端到端驾驶模型，它利用预测的未来光流来引导注意力并预判危险，而无需LiDAR、多摄像头设置或语言模型。与以往将观测光流作为输入或辅助任务的方法不同，FlowGuide预测多尺度的未来光流，并将其空间注意力引导至运动即将发生变化的位置。它还从同一光流预测中推导出危险信号，推理阶段的仲裁机制利用该信号触发提前刹车。在CARLA闭环评估的LAV路线测试中，FlowGuide将其骨干网络的驾驶分数提升了28%，违规分数提升了24%。

    arXiv:2612.27577v1 Announce Type: cross  Abstract: Despite rapid progress in end-to-end autonomous driving, two questions often remain open for learned driving policies that map camera images directly to actions: what they attend to, and whether they anticipate the motion of other road users. We present FlowGuide, to the best of our knowledge the first monocular end-to-end driving model to guide attention and anticipate hazards with predicted future optical flow, without LiDAR, multi-camera setups or language models. Unlike prior methods that consume observed flow as an input or auxiliary task, FlowGuide forecasts multi-scale future flow and trains its spatial attention towards where motion is about to change. From the same flow prediction it derives a hazard signal, which an inference-time arbitration mechanism uses to trigger early braking. In closed-loop CARLA evaluation on the LAV routes, FlowGuide raises the driving score of its backbone by 28% and the infraction score by 24%, wit
    
[^253]: 理解校准推荐系统中的分布结构：基于类型标签的电影推荐研究

    Understanding Distribution Structure on Calibrated Recommendation Systems: A Study on Genre-Based Movie Recommendation

    [https://arxiv.org/abs/2612.27576](https://arxiv.org/abs/2612.27576)

    该论文研究了校准推荐系统中用户偏好分布、候选物品分布和推荐列表分布三种分布的结构特征，通过在电影数据集上拟合标记模型并评估分组保持性与凝聚性，为基于类型的电影推荐提供了分布结构的深入理解。

    

    传统推荐系统会为用户画像生成最相关物品的列表，但可能会遗漏用户偏好中不太突出的方面。校准推荐系统通过将用户的偏好分布作为推荐列表的目标来解决这一问题。在校准推荐流程中，每个用户由三个G维分布表示，其中G是电影类型的数量：偏好分布、候选物品分布和推荐列表分布。本文研究了这些分布的结构。我们在三个电影数据集的偏好分布上拟合了十五种标记模型，将后续每个阶段的用户投影到基于偏好发现的分组中，并使用匹配不变的度量（其中ARI和AMI还经过机会校正）评估分组的保持性，使用轮廓系数评估凝聚性，并评估分布的重现性。

    arXiv:2612.27576v1 Announce Type: cross  Abstract: Traditional recommender systems generate lists of the most relevant items for a user's profile and may omit less prominent aspects of the user's preferences. Calibrated recommender systems address this issue by using the user's preference distribution as the target of the recommendation list. Along a calibrated recommendation pipeline, each user is represented by three G-dimensional distributions, where G is the number of genres: the preference distribution, the candidate-item distribution, and the distribution of the recommendation list. This paper investigates the structure of these distributions. We fit fifteen labeling models on the preference distributions of three movie datasets, project the users of every later stage onto the groups found on the preferences, and assess group preservation with matching-invariant measures, of which the ARI and the AMI are also chance-corrected, cohesion with the Silhouette coefficient, and reprodu
    
[^254]: 通过渐进式对齐学习晶体-语言的共享表征

    Learning Shared Crystal-Language Representations through Progressive Alignment

    [https://arxiv.org/abs/2612.27570](https://arxiv.org/abs/2612.27570)

    提出单一文本编码器架构CheMatE-M，通过掩码语言建模、与冻结Orb-v3势能的对比对齐以及结构-文本对比对齐的渐进式训练，实现用单一模型同时嵌入晶体结构及其语言描述，服务于材料性质预测与结构-语言检索。

    

    文本编码器被广泛应用于材料信息检索，但它们对周期性晶体结构缺乏明确的理解。对于句子编码器来说，化学式、空间群符号或一组分数坐标只是普通标记的序列。将晶体结构与语言相连接的方法通常依赖于独立的结构编码器和文本编码器，因此很少有能用单一模型同时嵌入晶体及其文本描述的方案。我们提出了CheMatE-M，这是一种单一文本编码器架构，以两个模型的形式提供：用于材料性质预测的CheMatE-M-base，以及用于结构-语言检索的CheMatE-M-contrastive。两个模型共享同一个ModernBERT骨干网络，并通过顺序阶段进行训练：在材料文本和Mat2Seq晶体序列化上进行的掩码语言建模（MLM）、与冻结的Orb-v3原子间势能进行的对比对齐，以及Mat2Seq结构与文本描述之间的对比对齐。

    arXiv:2612.27570v1 Announce Type: cross  Abstract: Text encoders are widely used for materials information retrieval, yet they have no explicit notion of periodic crystal structure. To a sentence encoder, a chemical formula, a space-group symbol, or a set of fractional coordinates is a sequence of ordinary tokens. Methods that connect crystal structures with language typically rely on separate structure and text encoders, leaving few options for embedding a crystal and its description with a single model. We introduce CheMatE-M, a single text-encoder architecture provided as two models: CheMatE-M-base for materials property prediction and CheMatE-M-contrastive for structure-language retrieval. Both models share one ModernBERT backbone trained in sequential stages: masked language modeling (MLM) on materials prose and Mat2Seq crystal serializations, contrastive alignment to a frozen Orb-v3 interatomic potential, and contrastive alignment between Mat2Seq structures and text descriptions.
    
[^255]: ULoC：因果统一阶梯的稀疏基础模型

    ULoC: A Sparse Foundation Model for the Unified Ladder of Causation

    [https://arxiv.org/abs/2612.27545](https://arxiv.org/abs/2612.27545)

    ULoC是一个在合成因果模型上训练的稀疏基础模型，能在单一预训练网络中统一完成从因果图发现、观测预测、干预、数据融合到个体反事实的全层级因果任务。

    

    实践者通常希望从表格数据中回答三类问题：基于已观察到的情况将会发生什么（关联）；如果我们通过改变某个变量的取值进行干预，将会发生什么（干预）；以及对于一个个体，如果当初做出不同的选择，原本会发生什么（反事实）。我们提出了ULoC（因果统一阶梯），这是一个在合成结构因果模型和公开数据集上训练的先验数据拟合网络。ULoC能够在单一预训练网络中支持因果图发现、观测预测、干预、观测数据与实验数据的融合，以及个体反事实推断。该架构将稀疏行注意力与诱导列注意力相结合，以处理宽表和高表，这是现实世界应用中的一个重要考量。

    arXiv:2612.27545v1 Announce Type: cross  Abstract: Practitioners are typically interested in answering three types of questions from tabular data: what will happen given what we have observed (association), what will happen if we intervene by changing the value of a variable (intervention), and what would have happened to an individual had some different set of choices been taken (counterfactuals).   We present ULoC (Unified Ladder of Causation), a prior-data fitted network trained on synthetic structural causal models and public datasets. ULoC supports causal graph discovery, observational prediction, interventions, fusion of observational and experimental data, and individual counterfactuals in a single pretrained network. The architecture combines sparse row attention with induced column attention to process wide and tall tables, an important real-world consideration.
    
[^256]: IsoExec：消除大语言模型强化学习系统中的训练-推理不匹配问题

    IsoExec: Eliminating Training-Inference Mismatch in LLM Reinforcement Learning Systems

    [https://arxiv.org/abs/2612.27534](https://arxiv.org/abs/2612.27534)

    IsoExec通过将模型的数值精度要求表达为调度约束，使训练与推理运行时之间产生逐位完全相同的确定性输出，从而消除了大语言模型强化学习系统中的训练-推理不匹配问题。

    

    在面向大语言模型的强化学习（RL）系统中，即使权重、前缀和评分设置完全相同，训练器与推理引擎计算出的token对数概率也可能不一致。先前的研究表明，消除这种训练-推理不匹配能够提升训练稳定性和模型质量。我们提出了IsoExec，一个确定性执行系统，能够在训练和推理运行时之间产生逐位相同的模型输出，即使两者的执行配置不同也能保证这一点。其核心思想是将模型的数值精度要求显式地表达为调度约束。IsoExec将模型划分为多个区域，每个区域包含规定其数据类型的契约，并要求其输出对于批处理、分片等执行选择保持逐位不变。任何满足这些契约的计算调度都能在执行间保留每一个输出位。IsoExec为目标硬件选择高效的调度方案。

    arXiv:2612.27534v1 Announce Type: new  Abstract: In reinforcement learning (RL) systems for large language models, the trainer and inference engine can compute different token log-probabilities despite identical weights, prefixes, and scoring settings. Prior work shows that eliminating this training-inference mismatch can improve training stability and model quality. We present IsoExec, a deterministic execution system that produces bitwise-identical model outputs across training and inference runtimes, even with different execution configurations. The key idea is to explicitly express a model's numerical requirements as scheduling constraints. IsoExec partitions the model into regions. Each region contains contracts that specify its data types and require its outputs to be bitwise invariant to execution choices such as batching and sharding. Any compute schedule that meets these contracts preserves every output bit across executions. IsoExec selects an efficient schedule for the targe
    
[^257]: 基于SamudrACE2迈向符合CMIP标准的全球耦合气候模型仿真

    Toward CMIP-ready Global Coupled Climate Model Emulation with SamudrACE2

    [https://arxiv.org/abs/2612.27511](https://arxiv.org/abs/2612.27511)

    SamudrACE2是第二代耦合全球气候模型仿真器，通过在工业化前控制和1%递增CO2模拟输出上的联合训练等三项关键改进，能在90天滚动模拟中近似重现CM4.0的大气和海洋响应，并具有对未见CO2浓度时期的泛化能力，向CMIP就绪的全球耦合气候模型仿真迈出重要一步。

    

    自回归机器学习全球气候模型仿真器可以在消费级硬件上运行大型集合模拟，所需的时间和能源仅为传统模型的一小部分。我们提出了SamudrACE2，这是一个第二代耦合全球气候模型仿真器，基于美国国家海洋和大气管理局（NOAA）地球物理流体动力学实验室CM4.0的模拟输出进行训练。SamudrACE2能够在工业化前控制实验和1%递增CO2强迫情景下产生逼真的轨迹，并能泛化到训练集中未包含的低CO2浓度和高CO2浓度时期。在完全耦合的突然4倍CO2模拟中，我们展示了SamudrACE2在90天滚动预测中大致匹配CM4.0的大气和海洋响应。这得益于SamudrACE2的三项关键更新：1）在工业化前控制和1%递增CO2模拟输出上进行联合训练，以及按照Clark等人（摘要在此处被截断）

    arXiv:2612.27511v1 Announce Type: cross  Abstract: Autoregressive machine learning global climate model emulators can run large ensemble simulations on consumer grade hardware at a small fraction of the time and energy required by traditional models. We present SamudrACE2, a second generation coupled global climate model emulator trained on simulation outputs from NOAA Geophysical Fluid Dynamics Laboratory's CM4.0. SamudrACE2 can produce realistic trajectories under both pre-industrial control and 1%-increasing CO2 forcing scenarios and generalizes to periods of low and high CO2 concentrations that were held-out from its training set. In fully coupled abrupt 4xCO2 simulations we show that SamudrACE2 approximately matches CM4.0's atmosphere and ocean response in 90-day rollouts. This is enabled by three key updates in SamudrACE2: 1) Combined training on pre-industrial control and 1%-increasing CO2 simulation outputs as well as training SamudrACE2's atmosphere component following Clark e
    
[^258]: 基于表格基础模型的无训练标签排序

    Training-Free Label Ranking with Tabular Foundation Models

    [https://arxiv.org/abs/2612.27505](https://arxiv.org/abs/2612.27505)

    无需任何训练或调优的表格基础模型TabPFN，通过经典的成对比较和标签级回归两种约简方法，在标签排序基准上超越十五年来所有已报告的传统方法，且监督越稀疏其相对梯度提升的优势越明显。

    

    标签排序为每个实例预测一个固定标签集合的排序。其方法在标准基准上已被改进超过十五年，从成对分解和基于实例的学习，到森林、提升方法以及基于距离的树集成。我们证明，表格基础模型TabPFN在无需任何训练或调优的情况下，作为两种经典约简方法（成对比较和标签级回归）的基学习器，其排序性能超越了上述方法。与已发表的在其各自协议下的结果相比，在我们的所有四个Friedman检验中，无论是使用完整训练排序，还是移除30%和60%的训练标签，它都取得了最佳的平均秩，并且在基准的全部21个数据集上显著优于所有已报告的方法。在相同的约简框架下，随着监督信息变得越稀疏，它相对于梯度提升的优势越大，从完整排序时Kendall's tau的0.026……（摘要在此处截断）

    arXiv:2612.27505v1 Announce Type: new  Abstract: Label ranking predicts, for each instance, a ranking of a fixed set of labels. Its methods have been refined for more than fifteen years on a standard benchmark, from pairwise decomposition and instance-based learning to forests, boosting and ensembles of distance-based trees. We show that a tabular foundation model, TabPFN, used without any training or tuning as the base learner of the two classic reductions, pairwise comparison and label-wise regression, ranks ahead of these methods. Compared with the published results under their own protocol, it achieves the best average rank in all four Friedman tests of our study, with complete training rankings and with 30% and 60% of the training labels removed, and it is significantly better than every method reported on all 21 datasets of the benchmark. In the same reduction, its advantage over gradient boosting grows as supervision becomes sparser, from 0.026 in Kendall's tau with complete ran
    
[^259]: 从噪声数据中进行鲁棒的类增量学习

    Robust Class-Incremental Learning from Noisy Data

    [https://arxiv.org/abs/2612.27500](https://arxiv.org/abs/2612.27500)

    该论文揭示了带噪声标签的类增量学习中的两个耦合失败问题（错误标签破坏分类器与表示，以及特征空间漂移导致旧类统计失效），并提出了一种可附加到提示和LoRA方法的轻量级可靠学习与传输（RLT）模块。

    

    基于预训练模型的类增量学习（PTM-CIL）通过提示或低秩适应来调整冻结的预训练骨干网络以学习新类别，并且不保留早期任务的数据。现有的PTM-CIL方法假设训练标签是干净且正确的。我们研究了带噪声标签的无样本PTM-CIL，即每个任务中的部分训练标签是错误的，并发现了两个耦合的失败问题：首先，错误的标签会破坏分类器、适应后的表示以及从当前任务估计的类别统计信息；其次，后续的更新会移动特征空间，导致为旧类别存储的统计信息不再与之匹配。同一图像在更新前后的特征对可以纠正这种漂移，但标签错误的样本会使纠正变得更糟。我们提出了可靠学习与传输，这是一个轻量级模块，可以附加到基于提示和基于LoRA的方法中。

    arXiv:2612.27500v1 Announce Type: new  Abstract: Pre-trained model-based class-incremental learning (PTM-CIL) adapts a frozen pre-trained backbone to learn new classes through prompts or low-rank adaptation (LoRA), and it does not keep data from earlier tasks. Existing PTM-CIL methods assume that the training labels are clean and correct. We study exemplar-free PTM-CIL with noisy labels, where some training labels in each task are wrong, and we find two coupled failures. First, wrong labels corrupt the classifier, the adapted representation, and the class statistics that are estimated from the current task. Second, later updates move the feature space, so the statistics that were stored for old classes no longer match it. Pairs of features of the same images before and after an update can correct this drift, but samples with wrong labels can make the correction worse. We propose Reliable Learning and Transport (RLT), a lightweight module that can be attached to prompt- and LoRA-based m
    
[^260]: X-MECH：用于参与者无关活动识别与可解释性评估的紧凑多模态可穿戴表示

    X-MECH: Compact Multimodal Wearable Representations for Participant-Independent Activity Recognition and Explainability Assessment

    [https://arxiv.org/abs/2612.27497](https://arxiv.org/abs/2612.27497)

    该论文提出X-MECH紧凑多模态可穿戴表示方法，仅用26个均值与标准差统计描述符即可在跨参与者评估下实现约83%准确率的12类活动识别，并通过特征消融揭示加速度描述符贡献最大、加速度加心率组合性能最优。

    

    将可穿戴信号简化为汇总统计量引出了两个问题：由此得到的分类器对未见参与者的泛化能力如何，以及哪些传感器组对识别有贡献？我们使用从13个PAMAP2可穿戴通道在200条记录的活动对齐窗口中导出的26个均值和标准差描述符对X-MECH进行了评估。在八名受试者的留一受试者交叉验证评估中，共包含代表12种活动的9,627个窗口。在统一的评估策略下，500棵树的随机森林达到了82.81% ± 5.38%的参与者平均准确率和80.32% ± 7.48%的宏F1，相比之下，固定参数的径向基核SVM的准确率为78.86% ± 9.77%，宏F1为76.06% ± 11.96%；两者配对准确率差异不显著（Wilcoxon p = 0.5469）。受控的500棵树特征消融实验显示，使用18个加速度描述符时平均准确率为84.30%，使用20个加速度加心率描述符时为84.59%……

    arXiv:2612.27497v1 Announce Type: cross  Abstract: Reducing wearable signals to summary statistics raises two questions: how well do the resulting classifiers generalize to unseen participants, and which sensor groups contribute to recognition? We evaluated X-MECH using 26 mean and standard-deviation descriptors derived from 13 PAMAP2 wearable channels over 200-record activity-aligned windows. Eight-subject leave-one-subject-out evaluation included 9,627 windows representing 12 activities. Under a harmonized evaluation policy, a 500-tree Random Forest achieved 82.81% $\pm$ 5.38% participant-average accuracy and 80.32% $\pm$ 7.48% macro-F1, compared with 78.86% $\pm$ 9.77% accuracy and 76.06% $\pm$ 11.96% macro-F1 for a fixed-parameter radial-basis SVM; the paired accuracy difference was not significant (Wilcoxon p = 0.5469). A controlled 500-tree feature ablation showed 84.30% mean accuracy with 18 acceleration descriptors and 84.59% with 20 acceleration-plus-heart-rate descriptors, ve
    
[^261]: 面向目标导航的端到端测试时训练

    End-to-End Test-Time Training for Object Navigation

    [https://arxiv.org/abs/2612.27496](https://arxiv.org/abs/2612.27496)

    提出了端到端测试时训练框架TTT-E2E，使目标导航智能体能够在测试时仅凭稀少的DAgger纠错信号进行在线持续学习，并泛化到未来未见过的任务。

    

    我们从测试时持续学习的角度研究目标导航问题：机器人在部署时进入一个单一的未知环境，并以在线流的形式依次接收任务。DAgger是一种交互式模仿学习方法，已成为提供纠错性学习信号的重要手段，而近期的通用智能体进一步展示了其自动化的潜力。然而，测试时可获得的DAgger纠错信号十分稀缺，这仍然是一个关键挑战。为了研究这种稀疏监督下的持续学习，我们假设仅在任务失败时获得最小限度的纠正，通过在线DAgger微调执行测试时训练，并旨在泛化到未见过的未来任务。为了有效地从稀疏纠正信号中进行改进，我们提出了一个面向目标导航的端到端测试时训练（TTT-E2E）框架，该框架优化策略的初始化以用于测试时的学习。

    arXiv:2612.27496v1 Announce Type: cross  Abstract: We study object navigation from the perspective of continual learning at test time, where a robot operates in a single unseen environment revealed upon deployment and receives tasks sequentially in an online stream. DAgger, an interactive imitation learning method, has become an important means of providing corrective learning signals, with recent general-purpose agents further showing promise for its automation. However, the scarcity of DAgger corrections available at test time remains a key challenge. To investigate continual learning under such sparse supervision, we assume only minimal correction upon a failed task, perform Test-Time Training (TTT) via online DAgger fine-tuning, and aim to generalize to unseen future tasks. To improve effectively from sparse corrective signals, we formulate an End-to-End Test-Time Training (TTT-E2E) framework for object navigation, which optimizes the initialization of the policy for learning at te
    
[^262]: 事件抽取中的结构化编辑后门攻击：反转时序、丢弃论元与基于任务结构的防御

    Structured-Edit Backdoors on Event Extraction: Inverting Time, Dropping Arguments, and a Task-Structure Defense

    [https://arxiv.org/abs/2612.27495](https://arxiv.org/abs/2612.27495)

    本文揭示了针对事件时序关系抽取任务的结构化编辑后门攻击——仅1%的数据污染即可隐蔽反转事件时序预测且不影响干净样本性能，并提出了一种利用任务结构约束的防御方法。

    

    arXiv:2612.27495v1 公告类型：cross 摘要：文本后门攻击研究几乎完全集中于文本分类任务，其中攻击者的目标是翻转单一类别。我们研究了在结构化预测任务上的一种不同目标：当触发器存在时，隐蔽地反转时间关系抽取器对两个事件预测的时序顺序（BEFORE<->AFTER），同时保持干净样本的预测不受影响。在MATRES数据集上，一个固定的句首从属从句触发器仅污染1%的训练样本对，即可将目标反转率提升至0.56 +/- 0.08（三个随机种子的平均值；最高可达0.61），在5%污染率下达到0.84，而干净样本的micro-F1保持不变（仅下降0.6个点），且远高于随机触发器（0.08）和随机标签（0.06）的对照实验。该攻击在第二个数据集上也能复现（TB-Dense，在相同训练预算下1%污染率时攻击成功率为0.47），并能迁移到生成式（T5）抽取器上（1%时为0.32 +/- 0.18，5%时升至0.63）。由于目标任务遵循全局约束（传递性……），

    arXiv:2612.27495v1 Announce Type: cross  Abstract: Textual backdoor research has concentrated almost entirely on text classification, where the adversary's objective is a single class flip. We study a different objective on a structured-prediction task: covertly inverting the predicted temporal order of two events (BEFORE<->AFTER) in a temporal-relation extractor whenever a trigger is present, while leaving clean predictions intact. On MATRES, a fixed sentence-initial subordinate-clause trigger poisoning only 1% of training pairs raises the targeted inversion rate to 0.56 +/- 0.08 (mean over three seeds; up to 0.61) and to 0.84 at 5%, with clean micro-F1 unchanged (-0.6 points) and far above random-trigger (0.08) and random-label (0.06) controls. The attack replicates on a second dataset (TB-Dense, ASR 0.47 at 1% at matched training budget) and transfers to a generative (T5) extractor (0.32 +/- 0.18 at 1%, rising to 0.63 at 5%). Because the target task obeys global constraints (transit
    
[^263]: 大语言模型机器遗忘的鲁棒性评估：基于RECAP的遗忘知识恢复实证研究

    Robustness Evaluation of LLMs Unlearning: An Empirical Study of Forgotten Knowledge Recovery with RECAP

    [https://arxiv.org/abs/2612.27494](https://arxiv.org/abs/2612.27494)

    提出了RECAP鲁棒性评估协议，实证证明黑盒对抗性探测能够恢复大语言模型在标准评估下被认为已遗忘的知识，揭示了现有机器遗忘方法在对抗攻击下的脆弱性。

    

    大语言模型（LLM）的机器遗忘旨在从已训练模型中移除特定目标知识。然而，现有的评估方法通常在良性条件下评估遗忘效果，其对对抗性恢复的鲁棒性尚不明确。我们提出了RECAP（RECovery via Adversarial Probing，通过对抗性探测实现恢复），这是一个系统性的鲁棒性评估协议，涵盖七种黑盒攻击方法和三种提示策略，并覆盖基于回忆和基于识别两类恢复方式。我们使用RECAP开展的实证研究表明，黑盒对抗性探测能够恢复在标准评估下被认定为已遗忘的知识。我们的实验涵盖五种骨干模型和七种机器遗忘基线方法，包括来自TOFU（面向目标知识遗忘的问答基准）的252,000个实例，以及来自WMDP（面向危险知识遗忘的多选题基准）的1,072,980个实例。在TOFU上，相对于良性条件，对抗性探测使ROUGE-L提高了21.6%，USECS提高了26.7%。

    arXiv:2612.27494v1 Announce Type: cross  Abstract: Large language models (LLMs) unlearning seeks to remove targeted knowledge from trained models. However, existing evaluations often assess forgetting under benign conditions, leaving robustness to adversarial recovery unclear. We introduce RECAP (RECovery via Adversarial Probing), a systematic robustness evaluation protocol covering seven black-box attack methods and three prompting strategies across recall-based and recognition-based recovery. Our empirical study with RECAP shows that black-box adversarial probing can recover knowledge deemed forgotten under standard evaluation. Our experiments span five backbones and seven unlearning baselines, covering 252,000 instances from TOFU, a question-answering benchmark for targeted knowledge forgetting, and 1,072,980 instances from WMDP, a multiple-choice benchmark for hazardous knowledge unlearning. On TOFU, adversarial probing increases ROUGE-L by 21.6% and USECS by 26.7% relative to beni
    
[^264]: 面向LLM智能体运行时监控器的LTL安全规范挖掘的算法稳定性

    Algorithmic Stability of LTL Safety Specification Mining for LLM Agent Runtime Monitors

    [https://arxiv.org/abs/2612.27492](https://arxiv.org/abs/2612.27492)

    该论文首次将算法稳定性理论形式化应用于LLM智能体的LTL安全规范挖掘，证明了β-稳定性界及其随训练规模指数衰减的性质，从而区分了运行时监控器漏检注入攻击的根因是算法不稳定还是分布偏移。

    

    从良性智能体轨迹中被动挖掘线性时序逻辑（LTL）不变式是构建LLM智能体系统运行时安全监控器的主流范式。已知该范式会漏检大部分注入攻击，但造成这一覆盖缺口的原因尚未得到形式化刻画：究竟是算法不稳定性（挖掘出的规范随训练数据的微小扰动而变化），还是分布偏移（攻击所用的工具模式在良性训练分布中结构性缺失）？我们将Bousquet和Elisseeff（2002）提出的算法稳定性框架适配到有限模板族上的LTL规范挖掘问题。我们证明了一致性LTL挖掘具有β-稳定性，其中β ≤ K_b/K（K为模板基数，K_b为具有正良性触发概率的模板数量），且E[β]随训练规模n呈指数级衰减。

    arXiv:2612.27492v1 Announce Type: cross  Abstract: Passive mining of Linear Temporal Logic (LTL) invariants from benign agent trajectories is the prevailing paradigm for constructing runtime safety monitors in LLM agent systems. This paradigm is known to leave large fractions of injection attacks undetected, but the cause of this coverage gap has not been formally characterized: is it algorithmic instability (the mined specification changes with small perturbations to training data) or distributional shift (attacks use tool patterns structurally absent from the benign training distribution)? We adapt the algorithmic stability framework of Bousquet and Elisseeff (2002) to LTL specification mining over finite template families. We prove that unanimous LTL mining is beta-stable with beta <= K_b/K, where K is the template cardinality and K_b is the number of templates with positive benign firing probability, and that E[beta] decays exponentially with training size n. This is a distance bet
    
[^265]: 无需强制扫掠的随机分块与并行近端线性化

    Randomized Block and Parallel Proximal Linearization without Mandatory Sweeps

    [https://arxiv.org/abs/2612.27491](https://arxiv.org/abs/2612.27491)

    该论文首次在带扩展实值约束的非凸非光滑分块优化中去除了强制扫掠限制，证明了PALM类方法在单块抽取、无界更新突发和并行子集采样等更灵活的块选择机制下的全序列（几乎必然）收敛性。

    

    近端交替线性化极小化（PALM）及其扩展方法仅在扫掠窗口有界的条件下，才能为非凸非光滑分块问题建立全序列收敛性。在多线性分解中，强制扫掠会中断复用缓存因子乘积的连续更新，迫使已收敛的块进行不必要的更新，并限制并行子集采样。我们突破了复合分块问题的这一障碍，覆盖了单块随机抽取、无界更新突发、联合控制的并行子集、历史依赖性以及精确或随机梯度等情形。在所选块下降条件下，所有虚拟块残差消失当且仅当：对每个块和任意正容差，其残差超过该容差的次数仅为有限次，或者该块被无穷多次选中且其残差超过该容差。关键的是，我们建立了——据我们所知，这是首次在带扩展实值约束的非凸非光滑分块优化中——几乎……（摘要原文在此处截断）

    arXiv:2612.27491v1 Announce Type: cross  Abstract: Proximal alternating linearized minimization (PALM) and its extensions establish whole-sequence convergence for nonconvex nonsmooth block problems only under bounded sweep windows. In multilinear factorizations, mandatory sweeps interrupt bursts reusing cached factor products, force updates on converged blocks, and restrict parallel subset sampling. We break this barrier for composite block problems across single-block draws, unbounded bursts, joint-majorized parallel subsets, history dependence, and exact or stochastic gradients. Under selected-block decrease, all virtual block residuals vanish if and only if, for each block and positive tolerance, its residual exceeds that tolerance only finitely often or the block is selected infinitely often while its residual exceeds that tolerance. Crucially, we establish--to our knowledge, for the first time in nonconvex nonsmooth block optimization with extended-real-valued constraints--almost-
    
[^266]: 分数准确度与扩散采样的查询复杂度

    Score Accuracy and the Query Complexity of Diffusion Sampling

    [https://arxiv.org/abs/2612.27482](https://arxiv.org/abs/2612.27482)

    该论文确立了扩散采样的极小极大查询复杂度为 $\widetilde\Theta(\sqrt d+d(E/\delta)^2)$，并证明当分数足够准确（$E/\delta\le d^{-1/4}$）时仅需 $\widetilde O(\sqrt d)$ 次分数评估即可完成采样，而分数精度不足时即使每次评估完全精确也可能需要近 $d$ 次调用。

    

    在维度 $d$ 中，一个扩散采样器可能需要访问近 $\sqrt d$ 个不同的噪声水平才能生成一个样本。我们确定了在什么条件下这么多次数的分数评估就足够了。我们研究了定义在 $[-R,R]^d$ 上、经方差为 $\gamma^2$ 的高斯噪声平滑后的任意分布，其中固定 $R>2\gamma>0$。设 $E$ 为在给定网格上加权 $L^2$ 分数误差的界。对于前向 KL 散度至多为 $\delta^2$ 的情况，极小极大评估次数为 $\widetilde\Theta(\sqrt d+d(E/\delta)^2)$。我们假设 $\delta\le0.1$，$E\le c\delta$（其中 $c$ 为足够小的常数），且两个容差均具有反多项式下界。我们的采样器在整个范围内仅使用 $\widetilde O(\sqrt d)$ 个不同水平。更准确的分数使其能够注入更少的噪声并采取更长的步长，一旦 $E/\delta\le d^{-1/4}$，总成本降至 $\widetilde O(\sqrt d)$。当 $E=c\delta$ 时，即使每次评估都完全精确，也可能需要近 $d$ 次调用。

    arXiv:2612.27482v1 Announce Type: new  Abstract: In dimension $d$, a diffusion sampler may have to visit nearly $\sqrt d$ distinct noise levels to draw one sample. We determine when that many score evaluations suffice. We study arbitrary distributions on $[-R,R]^d$ smoothed by Gaussian noise of variance $\gamma^2$, with fixed $R>2\gamma>0$. Let $E$ bound the weighted $L^2$ score error on a prescribed grid. For forward KL divergence at most $\delta^2$, the minimax number of evaluations is $\widetilde\Theta(\sqrt d+d(E/\delta)^2)$. We assume $\delta\le0.1$, $E\le c\delta$ for a sufficiently small constant $c$, and inverse-polynomial lower bounds on both tolerances. Our sampler uses only $\widetilde O(\sqrt d)$ distinct levels throughout this range. More accurate scores let it inject less noise and take longer steps, bringing the total cost down to $\widetilde O(\sqrt d)$ once $E/\delta\le d^{-1/4}$. At $E=c\delta$, nearly $d$ calls can be necessary even when every reply is exact. The sam
    
[^267]: 论独立采样与马尔可夫采样下Q学习中的目标网络更新调度

    On Target Update Schedules in Q-learning Under Independent and Markovian Sampling

    [https://arxiv.org/abs/2612.27450](https://arxiv.org/abs/2612.27450)

    该论文首次从近似动态规划视角将周期性Q学习建模为嵌套优化方案，在独立异步采样与马尔可夫轨迹下建立了无需平稳初始化或混合时间预热的目标网络更新有限时间收敛界，从而为目标更新频率的选择提供了原则性的理论依据。

    

    目标网络更新频率（TUF）是（深度）Q学习中的核心稳定机制。然而，其选择至今仍缺乏充分理解，通常被视为一个可调节的超参数，而非基于原理的设计决策。本工作通过近似动态规划的视角，对表格型Q学习中的目标固定机制进行了理论分析。我们将周期性Q学习视为一种嵌套优化方案：每次外层迭代应用一个不精确的贝尔曼最优算子，该算子由通用的内层循环优化器来近似。针对随机梯度下降的情形，我们建立了有限时间收敛界：一类适用于具有均匀下界概率的外生异步采样，另一类适用于均匀可达性条件下的马尔可夫轨迹，且均无需平稳初始化或混合时间预热。状态-动作相关的步长无需依赖MDP的系数校准即可保持相同的误差速率。

    arXiv:2612.27450v1 Announce Type: new  Abstract: The target network update frequency (TUF) is a central stabilization mechanism in (deep) Q-learning. However, its selection remains poorly understood and it is often treated as a tunable hyperparameter rather than a principled design decision. This work provides a theoretical analysis of target fixing in tabular Q-learning through the lens of approximate dynamic programming. We view periodic Q-learning as a nested optimization scheme in which each outer iteration applies an inexact Bellman optimality operator, approximated by a generic inner loop optimizer. Specializing to stochastic gradient descent, we establish finite-time convergence bounds for exogenous asynchronous sampling with uniformly lower bounded probabilities and for Markov trajectories under uniform reachability, without stationary initialization or mixing-time burn-in. State-action dependent stepsizes retain the error rate without MDP-dependent coefficient calibration. Low
    
[^268]: STOP：面向多任务推荐中受控共享的稀疏任务正交投影

    STOP: Sparse Task-Orthogonal Projections for Controlled Sharing in Multi-Task Recommendation

    [https://arxiv.org/abs/2612.27439](https://arxiv.org/abs/2612.27439)

    STOP 通过单个学习到的正交基将每个任务的输入分解为共享与私有子空间，并采用稀疏门控机制，仅以 0.1-0.7% 的额外参数同时消除了多任务推荐中的梯度冲突与共享专家被过度训练这两条干扰途径。

    

    多任务推荐系统通过共享参数，使稀疏任务得以从密集任务中借力。渐进分层提取（PLE）及其单层形式——定制门控（CGC）——在工业推荐系统中被广泛使用，但它们留下了两条未被控制的干扰途径。每个任务通过无约束的映射读取嵌入表示，因此任务梯度可能在映射的任意位置发生冲突；Softmax 门控为每个共享专家分配严格为正的权重，导致每个任务（包括梯度较大的密集任务）都会持续训练所有共享专家。STEM 通过为每个任务设置独立的嵌入表来控制第一条途径，但参数会成倍增加，且对第二条途径未加以控制。我们提出 STOP（稀疏任务正交投影），作为 CGC 的一个变体，仅使用一张嵌入表和额外 0.1-0.7% 的参数即可同时控制这两条途径。一个学习到的正交归一化基将每个任务输入划分为共享子空间与私有子空间，并通过停止梯度（此句原文在摘要中截止）……

    arXiv:2612.27439v1 Announce Type: new  Abstract: Multi-task recommenders share parameters so that sparse tasks can borrow strength from dense ones. Progressive Layered Extraction (PLE) and its single-level form, Customized Gate Control (CGC), are widely used in industrial recommenders but leave two routes of interference uncontrolled. Every task reads the embeddings through unconstrained maps, so task gradients can conflict anywhere on them. Softmax gates give every shared expert a strictly positive weight, so every task, including the dense ones with their large gradients, keeps training all shared experts. STEM controls the first route with per-task embedding tables, which multiply the parameters, and leaves the second open. We propose STOP (Sparse Task-Orthogonal Projections), a variant of CGC that controls both routes with one embedding table and 0.1-0.7% more parameters. A single learned orthonormal basis splits each task input into a shared and a private subspace, and a stop-grad
    
[^269]: 学习一个分布可以比学习其得分容易指数倍

    Learning a Distribution Can Be Exponentially Easier Than Learning Its Score

    [https://arxiv.org/abs/2612.27425](https://arxiv.org/abs/2612.27425)

    该论文证明，对于对数密度曲率有界的一类分布，在匹配精度下学习其得分需要指数级 $e^{\Theta(d)}$ 个样本，而直接学习分布在总变差距离下只需亚指数级 $d^{\Theta(\sqrt{d})}$ 个样本，因此学习分布本身可以比学习其得分容易指数倍。

    

    扩散模型通过得分来学习分布。我们比较了在 $\mathbb{R}^d$ 上学习一个分布律 p 所需的样本量与学习其得分 $\nabla \log p$（即数据分布本身对数密度的梯度）所需的样本量。对于对数密度曲率有界、且在给定高斯加噪样本时后验协方差有界的分布律，对每个足够大的阶数 m，将得分学习到总平方误差 d/m、将分布学习到小于某个小常数的平方总变差（TV）误差 d/m²，以及（当 m ≤ d 时）将分布学习到平方 Wasserstein 误差 d/m³，各自都需要 $\binom{d+m}{m}^{\Theta(1)}$ 个样本。若一个分布的得分平方误差为 δ²，则可证明其 KL 误差为 O(δ²)；在这种匹配精度且 δ 为常数的条件下，学习得分需要 $e^{\Theta(d)}$ 个样本，而学习分布（在 TV 距离下）只需要 $d^{\Theta(\sqrt{d})}$ 个样本。接近高斯的强对数凹分布可以达到这些下界。指数级代价出现在小噪声区域：积分得分误差……

    arXiv:2612.27425v1 Announce Type: new  Abstract: Diffusion models learn a distribution through scores. We compare the samples needed to learn a law $p$ on $\mathbb{R}^d$ and its score $\nabla \log p$, the gradient of the log-density of the data law itself. For laws whose log-density has bounded curvature and whose posterior given a Gaussian-noised sample has bounded covariance, and for every large degree $m$, the score to total squared error $d/m$, the law to squared total variation (TV) $d/m^2$ below a small constant, and, for $m \leq d$, the law to squared Wasserstein error $d/m^3$ each cost $\binom{d+m}{m}^{\Theta(1)}$ samples. The score of a law in the class with squared error $\delta^2$ certifies a KL error $O(\delta^2)$; at this matched accuracy and constant $\delta$, the score costs $e^{\Theta(d)}$ samples, the law in TV $d^{\Theta(\sqrt{d})}$. Nearly Gaussian, strongly log-concave laws attain the lower bounds. The exponential cost lies at small noise: the integrated score error
    
[^270]: 从可解释性到运行验证：利用符号AI技术赋能移动网络中的深度强化学习

    From Explainability to Operational Verification using Symbolic AI for Deep Reinforcement Learning in Mobile Networks

    [https://arxiv.org/abs/2612.27424](https://arxiv.org/abs/2612.27424)

    本文提出SYMBXRL框架，利用符号AI为移动网络中的深度强化学习智能体构建了从策略解释、运行时统计验证到基于意图动作控制的完整闭环，解决了DRL黑盒特性带来的可解释性与运行验证难题。

    

    未来第六代（6G）移动网络的运营成功将取决于深度强化学习（DRL）智能体的有效部署，这些智能体能够实时优化网络决策。然而，其封闭盒（黑盒）特性阻碍了它们的实际采用，因为它们既缺乏可解释性，也缺乏固有的运行验证方法。在本文中，我们提出了SYMBXRL，这是一个综合性框架，通过利用符号AI为DRL智能体构建完整的“解释—验证—控制”闭环来应对这一挑战。首先，SYMBXRL能够生成人类可理解的解释，以阐释智能体所学到的策略。其次，它利用这一符号化模型驱动一个新颖的运行验证引擎（OVE），通过将观测到的符号轨迹和奖励结果与可信的行为基线进行对比，提供统计性的运行时诊断。最后，该框架通过实现基于意图的动作引导（IAS）来纠正和引导智能体行为，从而完成闭环。

    arXiv:2612.27424v1 Announce Type: cross  Abstract: The operational success of future 6th-generation (6G) mobile networks will depend on the effective deployment of Deep Reinforcement Learning (DRL) agents that optimize network decisions in real-time. However, their closed-box nature hinders adoption, as they lack both explainability and inherent methods for operational verification. In this paper, we present SYMBXRL, a comprehensive framework that addresses this challenge by creating a complete explain, verify, and control loop for DRL agents using symbolic AI. First, SYMBXRL generates human-interpretable explanations of the agent's learned policy. Second, it uses this symbolic model to power a novel Operational Verification Engine (OVE) that provides statistical runtime diagnosis by comparing observed symbolic trajectories and reward outcomes against trusted behavioral baselines. Finally, it closes the loop by enabling Intent-based Action Steering (IAS) to correct and guide agent beha
    
[^271]: 基于视觉语言模型引导的交叉编码器实现可扩展的搜索相关性

    VLM-Guided Cross-Encoders for Scalable Search Relevance

    [https://arxiv.org/abs/2612.27420](https://arxiv.org/abs/2612.27420)

    Pinterest提出了一种生产规模的搜索相关性框架，通过微调视觉语言模型（VLM）来引导交叉编码器，弥补了以往LLM缺乏图像理解能力以及双编码器难以捕捉查询与Pin内容细粒度交互的不足，从而提升文本到图像的搜索信息流相关性。

    

    高质量的搜索结果对于满足用户意图至关重要。在Pinterest的搜索系统中，语义相关性评分被用于排序与混合阶段，以维持搜索信息流的整体质量。本文聚焦于改进文本到图像的相关性建模，以提升搜索信息流的相关性。先前的生产方案使用缺乏视觉能力的大语言模型（LLM）作为相关性评判者，然后将其预测蒸馏到轻量级的双编码器（bi-encoder）学生模型中，以满足严格的延迟约束。然而，LLM在进行文本到图像相关性评分时缺乏对图像的直接理解能力，无法捕捉评估查询与Pin相关性所必需的视觉属性；同时，双编码器模型在捕捉查询与Pin内容之间细粒度交互方面的能力也较为有限。为解决这些局限，我们提出了一个生产规模的搜索相关性框架，该框架对一个视觉语言模型（VLM）进行微调

    arXiv:2612.27420v1 Announce Type: cross  Abstract: High-quality search results are essential for fulfilling user intent. In Pinterest's search stack, semantic relevance scores are used during ranking and blending to maintain the overall quality of the search feed. This paper focuses on improving text-to-image relevance modeling to enhance search feed relevance. Prior production approaches use Large Language Models (LLMs) without visual grounding as relevance judges, then distill their predictions into lightweight bi-encoder student models to satisfy strict latency constraints. However, LLMs lack direct image understanding for text-to-image relevance scoring and fail to capture visual attributes that are essential for assessing query-Pin relevance. Bi-encoder models also have limited capacity to capture fine-grained interactions between queries and Pin content. To address these limitations, we propose a production-scale search relevance framework that fine-tunes a Vision-Language Model 
    
[^272]: 基于边剪枝与滚动增强的异构图强化学习用于双资源约束下的光刻调度

    Heterogeneous Graph Reinforcement Learning with Edge Pruning and Rollout Enhancement for Dual-Resource Constrained Lithography Scheduling

    [https://arxiv.org/abs/2612.27419](https://arxiv.org/abs/2612.27419)

    该论文提出一种融合光罩边剪枝与启发式锚定并行回合滚动的异构图注意力强化学习框架，能在现实时间范围内为双资源约束下的光刻调度问题生成高质量的完工时间调度方案。

    

    半导体制造中的光刻调度需要在双资源约束（DRC）下高效地将机器与光罩配对，以最小化最大完工时间，而依赖序列的转移与调整准备惩罚进一步增加了问题的复杂度。混合整数规划和约束规划等精确方法在中小规模实例上表现良好，但对于工业规模问题无法在现实时间范围内求解。我们提出了一种图强化学习框架，通过学习调度策略，在现实时间范围内提供高质量的最大完工时间解。该框架在工件、机器和光罩节点上构建异构图注意力网络，并通过启发式锚定的并行回合滚动进行训练，通过将每个回合的初始调度锚定到不同的启发式规则来生成多样化的轨迹。一种光罩边剪枝策略将光罩-光罩边限制为仅保留与待处理工件相关的边……

    arXiv:2612.27419v1 Announce Type: new  Abstract: Lithography scheduling in semiconductor manufacturing requires efficiently pairing machines and reticles to minimize makespan under dual-resource constraints (DRC), where sequence-dependent transfer and setup penalties further complicate the problem. Exact methods such as mixed integer programming and constraint programming perform well on small and medium instances but fail to scale within realistic time spans for industrial-size problems. We propose a graph reinforcement learning framework that learns a dispatching policy delivering high-quality makespan solutions within a realistic time frame. A heterogeneous Graph Attention Network over job, machine, and reticle nodes is trained via Heuristic-Anchored parallel episodic rollout, which generates diverse trajectories by anchoring each episode's initial dispatch to different heuristic rules. A reticle-edge pruning strategy restricts reticle-reticle edges to only those relevant to pending
    
[^273]: 像放射科医生一样解读：面向医学视觉语言模型的深思（系统2）推理

    Interpret Like A Radiologist: Deliberative (System 2) Inference for Medical Vision-Language Models

    [https://arxiv.org/abs/2612.27418](https://arxiv.org/abs/2612.27418)

    RADLER是一个模拟放射科医生“系统2”深思推理的基于能量的推理框架，它根据预期收益自适应地为每个发现分配计算精力，在保持分类性能的同时将细化步骤减少65-80%。

    

    放射科医生将快速的模式识别（系统1）与深思熟虑的分析性思维（系统2）相结合，根据所观察到的发现来分配精力。然而，现有的医学视觉语言模型（VLM）对每个发现都施加固定的计算量，且不会指出哪些发现需要进一步检查。我们提出了RADLER，一个基于能量的深思推理框架，它根据对每个发现进行进一步计算的预期收益，自适应地分配计算精力。条件先验融入了临床依赖关系，使共现的发现能够影响提前退出决策并为后续预测提供信息。在三种医学VLM对腹部CT的实验中，RADLER以比逐一处理所有发现少65-80%的细化步骤，取得了相当的分类性能。能量机制能够选出最能从细化中受益的发现，但继续处理并不一定能改善这些发现的预测结果。（原文在此处截断）

    arXiv:2612.27418v1 Announce Type: cross  Abstract: Radiologists balance rapid pattern recognition (System 1) with deliberate analytical thinking (System 2) to allocate effort based on findings they observe. However, existing medical vision-language models (VLMs) apply fixed computational effort to every finding without indicating which required further examination. We introduce RADLER, a deliberative energy-based inference framework that adaptively allocates effort to each finding based on its expected benefit of further computation. A conditional prior incorporates clinical dependencies, allowing co-occurring findings to influence early-exit decisions and inform subsequent predictions. Across three medical VLMs on abdominal CT, RADLER achieved comparable classification performance with 65-80% fewer refinement steps than processing every finding. Energy selected findings that would benefit the most from refinement, but continuing may not necessarily improve their predictions. RADLER th
    
[^274]: 核化Koopman表示几何支配神经动力系统中的瞬态放大

    Kernelized Koopman Representation Geometry Governs Transient Amplification in Neural Dynamical Systems

    [https://arxiv.org/abs/2612.27407](https://arxiv.org/abs/2612.27407)

    论文揭示核化Koopman算子由核诱导的表示几何主导了神经动力系统的瞬态放大行为——即使谱相同，不同核表示在相同动力学上训练后也会产生截然不同的有限时间放大与伪谱特性。

    

    我们研究了核表示几何如何塑造神经动力系统的Koopman代理模型中的有限时间行为。尽管用于重建此类传递算子（特别是Koopman算子）的数据驱动算法已经很常见，但其产生基于相关性的瞬态放大这一问题在很大程度上仍未被探索。这一现象源于相应再生核希尔伯特空间（RKHS）中核诱导的Koopman算子表示几何，且仅从谱分析中并不明显。我们借助有限时间算子增长、伪谱分析和Kreiss常数来量化这一框架，并将其应用于三个神经动力系统。在这些系统中，尽管在相同的底层动力学上进行训练，不同的核表示仍产生了显著不同的有限时间放大和伪谱行为。我们的结果证明了核（依赖的瞬态放大现象的存在）……

    arXiv:2612.27407v1 Announce Type: cross  Abstract: We study how kernel representation geometry shapes finite-time behavior in the Koopman surrogates of neural dynamical systems. Although data-driven algorithms to reconstruct such transfer operators, in particular, Koopman operators, are common, their issue of producing correlation-based transient amplification remains largely unexplored. This phenomenon is due to the kernel-induced representation geometry on the Koopman operator from the corresponding reproducing kernel Hilbert space (RKHS) and is not apparent from the spectrum alone. We quantify this framework with the help of finite-time operator growth, pesudospectral analysis, and the Kreiss constant and apply them to three neural dynamical systems. Across these systems, different kernel representations produce markedly different finite-time amplification and pseudospectral behavior despite being trained on the same underlying dynamics. Our results demonstrate the existence of kern
    
[^275]: 正则化神经网络的朗道理论：临界指数与初始化

    Landau theory of regularized neural networks: critical exponents and initialization

    [https://arxiv.org/abs/2612.27377](https://arxiv.org/abs/2612.27377)

    该论文利用朗道理论对神经网络权重随正则化强度变化而消失的相变进行分类，通过平均场理论推导出连续相变的临界标度指数，并据此提出一种新型权重初始化方法，可实现更快更有效的训练。

    

    随着正则化强度超过某个临界阈值，训练好的神经网络的权重可以从非零值变为零。这种相变可以利用朗道理论进行分类，相变的阶数取决于正则化项的次数相对于网络深度的关系。当正则化项的次数等于网络深度时，会发生连续相变，相关的标度指数可以通过平均场理论推导得出，并得到了实验验证。这一平均场理论提供了一种新颖的权重初始化方法，在某些情况下能够带来更快、更有效的训练。

    arXiv:2612.27377v1 Announce Type: new  Abstract: The weights of a trained neural network can go from non-zero values to zero as the strength of the regularization is varied beyond a critical threshold. This phase transition can be classified using Landau theory, with the order of the phase transition depending on the degree of the regularizer relative to the network depth. Continuous phase transitions occur when the degree of the regularizer equals depth, and related scaling exponents can be derived using mean-field theory and confirmed experimentally. This mean-field theory provides a novel approach to weight initialization, in some cases leading to faster and more effective training.
    
[^276]: 神经网络中非线性学习的迟滞动力学

    Hysteretic dynamics of nonlinear learning in neural networks

    [https://arxiv.org/abs/2612.27349](https://arxiv.org/abs/2612.27349)

    该论文发现当神经网络激活函数的非线性由小参数 $p$ 控制时，非线性特征的学习速度参数化地慢于线性特征，产生阈值现象（损失在 $p$ 越过有限值 $p_*$ 之前始终保持在线性基线附近），并首次观察到对 $p$ 进行上下扫描时网络呈现迟滞效应、最终收敛到不同的状态。

    

    具有非线性激活函数的神经网络，只要足够宽，就能以任意精度逼近任意连续函数。但如果激活函数在微扰意义上接近线性，会发生什么？通过数值实验和理论分析，我们研究了这种设置下的学习过程，其中激活函数的非线性由一个小参数 $p$ 控制。我们发现，非线性特征的学习速度随 $p$ 参数化地慢于线性特征，从而导致一个阈值现象：在固定训练时间内，损失始终接近其线性基线，直到 $p$ 越过一个有限值 $p_{*}$。我们在不同任务和激活函数上验证了这一现象，并在可求解极限下推导出了不同学习速率来源的有效描述。我们还观察到在 $p$ 的上下扫描过程中存在迟滞（滞回）现象：经过两次相反方向的扫描后，网络最终处于不同的状态。我们证明了……

    arXiv:2612.27349v1 Announce Type: cross  Abstract: Neural networks with nonlinear activation functions can approximate any continuous function to arbitrary accuracy if made wide enough. But what happens if the activation function is perturbatively close to being linear? Through numerical experiments and theoretical analysis, we investigate learning in such a setting, where the nonlinearity of the activation is controlled by a small parameter $p$. We find that nonlinear features are learned parametrically slower in $p$ than linear ones, leading to a threshold phenomenon: for a fixed training time, the loss remains close to its linear baseline until $p$ crosses a finite value $p_{*}$. We demonstrate this across different tasks and activation functions, and derive an effective description for the origin of the different rates in solvable limits. We also observe hysteresis during up and down sweeps of $p$; the networks end up in different states after the respective sweeps. We show that th
    
[^277]: 大语言模型的模型压缩与推理加速：综述

    Model Compression and Inference Acceleration for Large Language Models: A Survey

    [https://arxiv.org/abs/2612.27335](https://arxiv.org/abs/2612.27335)

    本综述从统一的部署视角系统梳理了大语言模型的模型压缩与推理加速两大范式，提出了一个将服务系统与九大方法族相联系的请求级延迟与内存框架，用以指导从业者何时选择何种技术、如何保留关键能力以及如何组合方法以提升端到端效率。

    

    随着大语言模型（LLM）规模的扩大，多模态上下文和推理链变得越来越长。共享权重主导了静态成本，而顺序解码和不断增长的键值（KV）缓存则推高了单请求成本。为降低这些成本，模型压缩在离线阶段减少权重存储或计算，而推理加速则在运行时削减计算量和内存流量。大多数综述将这两种范式分开讨论，即使是同时涵盖两者的综述，对以下三个问题也缺乏足够的指导：从业者何时应选择模型压缩或推理加速？如何保留关键能力？如何组合多种方法以提升端到端效率？为回答这些问题，我们从统一的部署视角对两种范式进行了综述。首先，我们开发了一个请求级延迟与内存框架，将服务系统与九大方法族联系起来：量化、剪枝、蒸馏、低秩分解、高效……（摘要截断）

    arXiv:2612.27335v1 Announce Type: new  Abstract: As large language models (LLMs) scale, multimodal contexts and reasoning chains grow longer. Shared weights dominate static costs, while sequential decoding and growing key-value (KV) caches drive per-request costs. To lower these costs, model compression reduces weight storage or computation offline, while inference acceleration cuts computation and memory traffic at runtime. Most surveys treat the two paradigms separately. Even those covering both offer limited guidance on three questions. When should practitioners choose model compression or inference acceleration? How can they preserve key capabilities? How can they combine methods to improve end-to-end efficiency? To answer these questions, we survey both paradigms from a unified deployment perspective. First, we develop a request-level latency and memory framework linking serving systems to nine method families: quantization, pruning, distillation, low-rank decomposition, efficient
    
[^278]: Agent Arena（智能体竞技场）：用于AI评估的大规模随机对照试验

    Agent Arena: Large-Scale Randomized Controlled Trials for AI Evaluation

    [https://arxiv.org/abs/2612.27331](https://arxiv.org/abs/2612.27331)

    该论文构建了Agent Arena平台，通过大规模随机对照试验将AI智能体随机分配给执行真实任务的用户，并利用因子回归方法因果性地估计模型、执行框架等智能体组件对任务完成率和用户满意度的影响，从而实现更科学的AI能力评估。

    

    AI智能体在知识工作中的进步速度有多快？AI实验室之间的竞争以多快的速度压低成本？回答这些问题颇具挑战性，部分原因在于智能体工作的交互性与主观性，以及AI智能体领域的快速演变。为了回答这些问题，我们遵循实验科学的黄金标准实践，在真实工作过程中对AI智能体开展了大规模、纵向的随机对照试验。该试验在我们构建的Agent Arena平台上进行，该平台将AI智能体随机分配给执行真实任务的用户，并跟踪从任务完成情况到用户满意度等一系列结果。为了分析数据，我们开发了因子回归方法，以估计智能体各个组成部分（如模型本身和执行框架）对这些结果的因果效应。在其他发现中，我们展示了更大比例的知识工作任务能够被AI成功完成，并且……

    arXiv:2612.27331v1 Announce Type: new  Abstract: How quickly are AI agents improving at knowledge work? How fast is competition among AI labs driving down costs? Answering these questions is challenging, in part because of the interactive and subjective nature of agentic work and the rapidly evolving landscape of AI agents. To answer them, we follow gold-standard practices in experimental science and conduct a large-scale, longitudinal randomized controlled trial of AI agents in the course of real work. We conducted the trial on Agent Arena, a platform we built that randomly assigns AI agents to users performing real tasks and tracks outcomes ranging from task completion to user satisfaction. To analyze the data, we develop factorial regression methods to estimate the causal effects of individual agent components---such as the model and the harness---on these outcomes. Among other findings, we show that a greater share of knowledge work tasks are successfully completed by AI, and that 
    
[^279]: 概念擦除是一个有限样本问题：样本内错觉，以及作为标签高效先验的稀疏自编码器

    Concept Erasure Is a Finite-Sample Problem: The In-Sample Illusion, and Sparse Autoencoders as a Label-Efficient Prior

    [https://arxiv.org/abs/2612.27328](https://arxiv.org/abs/2612.27328)

    该论文揭示了概念擦除评估中的“样本内错觉”——在同一数据池上测量泄漏会严重低估真实泄漏，证明概念擦除本质上是一个有限样本问题，并提出了基于数据池统计的即插即用公式来预测泄漏曲线，同时将稀疏自编码器字典作为先验可在标签稀缺场景下实现更高效的擦除。

    

    概念擦除的效果是通过“泄漏”来评判的：即一个全新的探针能多准确地恢复被擦除的属性。我们证明，这个数字的计算方式决定了它的实际含义。如果擦除器在与泄漏探针训练和测试所用的同一数据池上拟合，泄漏会低于随机水平（LEACE和均值差投影在Pythia-70M和Qwen2.5-0.5B上的泄漏为0.37到0.40）。而在单独的数据上拟合时，线性擦除变成一条样本量曲线：在Bias in Bios数据集上，LEACE后的泄漏从50个样本时的0.94下降到1508个样本时的0.63，且一个基于数据池统计量的即插即用公式可以在不训练探针的情况下预测这条曲线。去偏收益的到来早于擦除的完成：在平衡的分布外数据上的准确率在约1000个样本时就趋于平稳，而此时泄漏仍高达0.66到0.71。逐token应用的稀疏自编码器修剪不会随标签数量增加而改善，且仅在少于100到250个样本时优于线性擦除。若改为将其用作先验，词典能减少（摘要在此处被截断）

    arXiv:2612.27328v1 Announce Type: cross  Abstract: Concept erasure is judged by leakage: how accurately a fresh probe recovers the erased attribute. We show that how this number is computed decides what it says. Fitting the eraser on the pool that the leakage probe is trained and tested on gives leakage below chance (0.37 to 0.40 for LEACE and mean-difference projection on Pythia-70M and Qwen2.5-0.5B). Fitted on separate data, linear erasure becomes a sample-size curve: leakage after LEACE falls from 0.94 at 50 examples to 0.63 at 1508 on Bias in Bios, and a plug-in formula from pool statistics predicts the curve without training a probe. The debiasing benefit arrives earlier than erasure: accuracy on balanced out-of-distribution data plateaus by about 1000 examples while leakage is still 0.66 to 0.71. Sparse autoencoder trimming, applied per token, does not improve with more labels and beats linear erasure only below 100 to 250 examples. Used as a prior instead, the dictionary cuts th
    
[^280]: CoreX-RdNN：面向稳定、平衡且结构化的浅层与集成深度随机化学习的统一框架

    $\mathbf{CoreX}$-RdNN: A Unified Framework for Stable, Balanced, and Structured Shallow \& ensemble deep Randomized Learning

    [https://arxiv.org/abs/2612.27321](https://arxiv.org/abs/2612.27321)

    该论文提出CoreX-RVFL统一框架，通过稳定化、平衡化和结构化三个互补模块，克服了RVFL网络中极端隐藏激活值、直接链接冗余信息以及岭正则化忽视特征相关性等缺陷，实现了稳定、平衡且结构化的浅层与集成深度随机化学习。

    

    RVFL（随机向量函数链路）网络通过将随机的输入到隐藏层权重保持固定、仅使用标准岭正则化来估计输出权重，从而实现高效训练。RVFL的输出层将隐藏特征与通过直接链接传递过来的原始输入相结合。然而，RVFL网络中的极端隐藏激活值会影响模型的预测，而直接链接可能携带来自相关输入的冗余信息，进而妨碍预测效果；此外，标准岭正则化是对输出权重进行单独惩罚的，即使相应的特征之间高度相关。为解决这些局限性，我们提出了RVFL的核心扩展，即CoreX-RVFL，这是一个包含三个互补模块的统一框架：(i) CoreX-RVFL-S（稳定化模块）使用每个隐藏特征的非极端激活值的均值，并对该特征的所有激活值进行中心化处理……

    arXiv:2612.27321v1 Announce Type: new  Abstract: RVFL networks enable efficient training by keeping the random input-to-hidden weights fixed and estimating only the output weights using standard ridge regularization. The output layer of RVFL combines the hidden features with the original inputs, which reach it through the direct link. However, extreme hidden activations in RVFL networks can influence the model's predictions, and direct links can carry redundant information from correlated inputs, which can hinder prediction. Standard ridge regularization also penalizes output weights individually, even when the corresponding features are strongly related.} To address these limitations, we propose the $\mathbf{Core}$ $\mathbf{E\!x}$tension of RVFL ($\mathbf{CoreX}$-RVFL), a unified framework {with three complementary modules.} $(i)$ $\mathbf{CoreX}$-RVFL-S (\textit{Stabilization Module}) {uses the mean of the non-extreme activations of each hidden feature and centers all activations of 
    
[^281]: 面向SiC-SiC键合界面原子尺度循环断裂的生成式扩散代理模型

    Generative Diffusion Surrogate for Atomistic Cyclic Fracture at SiC-SiC Bonded Interfaces

    [https://arxiv.org/abs/2612.27316](https://arxiv.org/abs/2612.27316)

    该研究提出了一个基于扩散生成模型的代理框架，仅凭初始微观结构图像即可一次性预测多晶SiC-SiC键合界面在循环拉伸载荷下的原子尺度裂纹演化全过程，大幅降低了分子动力学模拟的成本。

    

    碳化硅键合对于先进功率器件和高温电子器件的制造至关重要，然而利用分子动力学（MD）预测键合SiC-SiC界面在反复加载下的断裂行为仍然代价极高。我们开发了一个基于扩散模型的生成式机器学习框架，仅以初始微观结构图像为条件，即可预测多晶SiC-SiC键合结构在循环拉伸载荷下的原子尺度裂纹演化。数据集包含100个MD模型，由10种晶粒结构（每种含10个孔洞位置）组成，并在0至0.12应变之间的四个加载循环内进行模拟。我们开发了一种图像处理工具，将原子构型转换为能够区分晶粒、晶界和裂纹的图像。基于这些图像训练后，扩散模型可一次性生成加载历史的全部17帧。在留出的测试模型上，该模型重现了裂纹张开（原文摘要在此处截断）。

    arXiv:2612.27316v1 Announce Type: cross  Abstract: Silicon carbide (SiC) bonding is critical to the fabrication of advanced power and high-temperature electronics, yet predicting fracture at bonded SiC-SiC interfaces under repeated loading remains prohibitively expensive with molecular dynamics (MD). We develop a diffusion-based generative machine learning framework that predicts atomic-scale crack evolution in polycrystalline SiC-SiC bonded structures under cyclic tensile loading, conditioned solely on an image of the initial microstructure. A dataset of 100 MD models, comprising 10 grain structures each with 10 void placements, was simulated over four loading cycles between 0 and 0.12 strain. An image-processing tool was developed to convert atomic configurations into images that distinguish grains, grain boundaries and cracks. Trained on these images, the diffusion model generates all 17 frames of the loading history in a single pass. On held-out test models, it reproduces the openi
    
[^282]: Miro：预测协变量作为时间序列世界模型中预测修正的内部参考

    Miro: Predicted Covariates as an Internal Reference for Forecast Revision in Time Series World Models

    [https://arxiv.org/abs/2612.27313](https://arxiv.org/abs/2612.27313)

    Miro时间序列世界模型将预测协变量作为内部参考，通过卡尔曼式增益更新预测协变量并据此修正目标预测，在五个任务上降低了MSE。

    

    预测电价或太阳能发电量通常依赖于对未来需求或天气的外部预测，然而现有模型将传入的协变量视为静态输入，要么绕过内部协变量推演，要么在外部预测到来时将其丢弃。然而，即使是准确的外部预测，其新息也可能与模型的先验预期方向相反。我们提出了Miro，一个将全视界状态更新引入未来协变量空间的时间序列世界模型：它联合预测未来目标与协变量的耦合先验，通过受卡尔曼启发的增益更新预测协变量，并基于更新后的协变量及其偏移量来修正目标预测。同时保留两者可以在完全信任外部预测的情况下仍维持先验预期，而将局部协变量更新与多步目标门分离，使邻近的预测能够填补缺失的步骤。在共享冻结先验的条件下，读取预测协变量降低了五个任务的MSE。

    arXiv:2612.27313v1 Announce Type: cross  Abstract: Forecasting electricity prices or solar power often relies on external forecasts of future demand or weather, yet existing models treat incoming covariates as static inputs, bypassing internal covariate rollout or discarding it once an external forecast arrives. Even an accurate external forecast, however, carries opposite innovations depending on the model's prior expectation. We introduce Miro, a time series world model that brings horizon-wide state updating to future covariate space: it jointly predicts a coupled prior over future targets and covariates, updates predicted covariates via a Kalman-inspired gain, and revises targets from both updated covariates and their shift. Keeping both preserves the prior expectation even under full trust, while separating local covariate updates from a multi-step target gate lets nearby forecasts inform missing steps. Under a shared frozen prior, reading predicted covariates lowers five-task MSE
    
[^283]: LeShell：在LeWorldModel的高斯壳层上进行规划

    LeShell: Planning on the Gaussian Shell of LeWorldModel

    [https://arxiv.org/abs/2612.27309](https://arxiv.org/abs/2612.27309)

    该论文发现LeWorldModel的冻结嵌入即使在高斯壳层距离饱和平台上仍保留可恢复的时间进展信息，并据此提出LeShell——一种无需世界模型重训练、奖励或在线交互，通过动作提议束搜索和进展估计从离线轨迹中学习目标导向规划的离线潜在规划器。

    

    LeWorldModel（LeWM）使用SIGReg将视觉嵌入正则化为标准各向同性高斯分布，从而稳定潜在动力学。在高维空间中，嵌入集中在半径为√d_z的薄高斯壳层上。相距遥远的状态几乎正交，因此环境ℓ2距离在√2d_z附近趋于平缓，静态角距离达到饱和。我们发现即使在这种距离饱和的平台上，时间进展信息仍然可以从冻结的嵌入中恢复。基于这一发现，我们提出了LeShell，一种面向冻结的单步LeWM的离线潜在规划器，它无需世界模型重新训练、无需奖励、也无需在线交互。LeShell利用冻结嵌入中保留的目标导向信息，从相同的离线轨迹中同时学习动作提议和进展估计。动作提议束搜索使用目标条件高斯混合π_θ在固定预算下分组扩展候选轨迹。（摘要原文在此处截断）

    arXiv:2612.27309v1 Announce Type: cross  Abstract: LeWorldModel (LeWM) uses SIGReg to regularize visual embeddings toward a standard isotropic Gaussian, stabilizing latent dynamics. In high dimensions, embeddings concentrate on a thin Gaussian shell of radius $\sqrt{d_z}$. Distant states are nearly orthogonal, so ambient $\ell_2$ distances plateau near $\sqrt{2d_z}$ and static angular distances saturate. We find that temporal progress remains recoverable from frozen embeddings even on this plateau. Building on this finding, we introduce LeShell, an offline latent planner for frozen single-step LeWM that requires no world-model retraining, rewards, or online interaction. LeShell leverages the goal-directed information retained in frozen embeddings to learn both action proposals and progress estimates from the same offline trajectories. Action-Proposal Beam Search uses a goal-conditioned Gaussian mixture $\pi_\theta$ to expand candidate trajectories in groups under a fixed budget. Progre
    
[^284]: 基于隐式图表示的门控多视图原型学习用于癫痫发作起始区定位

    Gated multi-view prototype learning with an implicit graph representation for seizure onset zone localization

    [https://arxiv.org/abs/2612.27307](https://arxiv.org/abs/2612.27307)

    该论文提出SMANet模型，通过门控多视图原型学习将原始波形与Morlet时频特征统一到隐式二部图表示中，利用秩至多32的半正定核高效计算通道相似度，在癫痫发作起始区定位上取得0.855的AUROC，显著优于原始波形基线的0.740。

    

    颅内脑电记录在不同患者和记录部位之间差异很大，这使得难以识别哪些信号模式能够支持癫痫发作起始区的定位。我们提出了SMANet，该模型结合原始波形和Morlet时频特征，将每个记录窗口分配到四组各八个学习得到的原型，并通过一个依赖于信号的门控机制为每组原型的贡献加权。我们证明这些加权亲和度定义了窗口与原型之间的一个二部图，门控权重之间的重叠限定了两个窗口的相似度。所得的窗口核和通道核均为半正定且秩至多为32，因此无需构建完整的窗口相似度矩阵即可计算通道相似度。在Omni-iEEG数据集的患者互不重叠的内部划分上，通道定位任务的受试者工作特征曲线下面积（AUROC）方面，SMANet达到0.855，而原始波形基线仅为0.740。

    arXiv:2612.27307v1 Announce Type: cross  Abstract: Intracranial EEG recordings vary across patients and recording sites, making it difficult to identify which signal patterns support seizure onset zone localization. We present SMANet, a model that combines raw waveforms and Morlet time-frequency features to assign each recording window to four banks of eight learned prototypes. A signal-dependent gate weights the contribution of each bank. We show that these weighted affinities define a bipartite graph between windows and prototypes. The overlap between the gate weights bounds the similarity of two windows. The resulting window and channel kernels are positive semidefinite with rank at most 32, so channel similarities can be computed without constructing a full window similarity matrix. On an internal patient-disjoint split of Omni-iEEG, channel localization yielded an area under the receiver operating characteristic curve (AUROC) of 0.855 for SMANet and 0.740 for a raw waveform baseli
    
[^285]: Gx：具有逐张量拟合精度分配的前缀编码浮点字

    Gx: Prefix-Coded Floating-Point Words with a Fitted Per-Tensor Precision Allocation

    [https://arxiv.org/abs/2612.27294](https://arxiv.org/abs/2612.27294)

    本文提出Gx前缀编码浮点格式族，通过Kraft不等式约束的逐张量尾数位自适应分配，可逐位精确兼容fp4至bf16等标准格式，在存储位数减半的情况下误差低于同尺寸IEEE格式，并使峰值解码内存降低47-49%。

    

    我们描述了Gx，这是一族固定宽度的数字格式，其中对张量各二进制数段的规范前缀码决定了每个数段分配到的尾数位数。一个W位的G字由一个符号位、一个标识数段e的码字以及L_e个尾数位组成；任何满足Kraft不等式 $\sum_e 2^{L_e}+1\le 2^{W-1}$ 的分配都是有效格式。IEEE 754网格和posit网格只是特定的分配方式，因此fp4、fp8、fp16和bf16可以逐位精确地转换为相同宽度的G字。针对最小平方舍入误差，最优分配为 $2^{L_e}\propto(n_e 4^{\gamma e})^{1/3}$，即三分之一幂点密度在数段层面的表现形式。我们给出了仅使用整数运算的GPU解码内核，并评估了从4位到256位的Gx格式。我们的主要实用成果是半尺寸存储：以计算格式一半位数的G字存储模型，可使峰值解码内存减少47-49%，且误差低于相同大小的IEEE字。

    arXiv:2612.27294v1 Announce Type: cross  Abstract: We describe Gx, a family of fixed-width number formats in which a canonical prefix code over the binades of a tensor sets how many mantissa bits each binade gets. A $W$-bit G word is a sign bit, a codeword that names a binade $e$, and $L_e$ mantissa bits; any allocation that satisfies the Kraft inequality $\sum_e 2^{L_e}+1\le 2^{W-1}$ is a valid format. The IEEE 754 grids and the posit grid are particular allocations, so fp4, fp8, fp16 and bf16 translate into G words of the same width bit-exactly. For least squared rounding error, the optimum is $2^{L_e}\propto(n_e 4^{\gamma e})^{1/3}$, a binade-level form of the one-third-power point density. We give integer-only GPU decode kernels and evaluate Gx from 4 to 256 bits. Our main practical result is half-size storage: a model held in G words of half the bits of its compute format needs 47-49% less peak decode memory, with less error than IEEE words of the same size. G32 words for fp64 mod
    
[^286]: 具有共享特征的数据模糊连接

    Fuzzy Join of Data with Shared Features

    [https://arxiv.org/abs/2612.27291](https://arxiv.org/abs/2612.27291)

    本文受关系数据库连接操作启发，提出了一种“模糊连接”算法，通过共享特征利用辅助数据，将数据集连接扩展至非索引键列并允许非精确匹配，从而有效提升分类性能。

    

    随着大数据和分布式计算的出现，目标数据集拥有某些辅助数据所共享特征的情况日益普遍。受关系数据库中连接操作的启发，我们提出了一种高效的算法——模糊连接，该算法能够通过共享特征利用辅助数据，在分类任务中实现增强学习。模糊连接通过从辅助数据（而非原始数据）的特征中提取信息来实现这一目标。它将数据集连接的范围扩展到了非索引键列，并允许来自不同数据集的行之间进行非精确匹配。在不同难度的合成数据和基准数据集上的实验表明，模糊连接是可行的，并有可能帮助提升分类性能。我们还推导出了模糊连接在实证上取得成功背后的理论见解。

    arXiv:2612.27291v1 Announce Type: cross  Abstract: With the emergence of big data and distributed computing, it is increasingly often that the dataset of interest has features shared by some auxiliary data. Inspired by the join operation in relational database, we propose an efficient algorithm--fuzzy join--that could leverage the auxiliary data via the shared features for enhanced learning in the context of classification. Fuzzy join achieves this by extracting information along features in the auxiliary but not the original data. It extends the scope of dataset joins to non-index key columns and also allows non-exact match between rows from different datasets. Experiments on synthesized and benchmark data with varying levels of difficulty demonstrate that fuzzy join is feasible and can potentially help improve classification performance. We also derive theoretical insights behind the empirical success of fuzzy join.
    
[^287]: 采样条件下的可靠激活引导

    Reliable Activation Steering under Sampling

    [https://arxiv.org/abs/2612.27282](https://arxiv.org/abs/2612.27282)

    该论文指出六种现有激活引导方法在重复采样下均不可靠，并提出一种基于强化学习的新方法，联合优化引导方向和逐token调节引导强度的小型MLP，在不损害良性输入表现的前提下显著提升引导的可靠性。

    

    激活引导提供了一种轻量级的方法，可以在不修改语言模型权重的情况下控制其行为。尽管语言模型本质上具有概率性，但先前的工作通常从静态数据中推导引导干预，并在每个提示词的单个响应上进行评估。这样的评估可能掩盖尾部风险，因为在部署规模下，即使是罕见的失败也可能影响大量用户。在这项工作中，我们评估了六种引导方法，发现它们在重复采样下并不可靠，而且增加引导强度会降低自由形式回答的质量，却无法消除这些失败。为了解决这个问题，我们在采样响应上使用强化学习，联合优化一个引导方向和一个在每个token处调整引导强度的小型多层感知机（MLP），同时保持模型在良性输入上的原有行为。与先前最可靠的引导方法相比，我们的方法提高了八个独立采样响应（原文摘要在此处截断）……

    arXiv:2612.27282v1 Announce Type: new  Abstract: Activation steering offers a lightweight way to control the behavior of a language model without modifying its weights. Despite the probabilistic nature of language models, prior work typically derives steering interventions from static data and evaluates them on a single response per prompt. Such evaluations can conceal tail risks, as even rare failures can affect many users at deployment scale. In this work, we evaluate six steering methods and find that they are unreliable under repeated sampling, and that increasing steering strength degrades free-form answer quality without eliminating these failures. To address this, we use reinforcement learning on sampled responses to jointly optimize a steering direction and a small MLP that adjusts steering strength at each token, while preserving model behavior on benign inputs. Compared with the most reliable prior methods, our method increases the probability that eight independently sampled
    
[^288]: 迈向无线基础模型：架构、训练流水线与案例研究

    Toward Wireless Foundation Models: Architecture, Training Pipeline, and Case Study

    [https://arxiv.org/abs/2612.27269](https://arxiv.org/abs/2612.27269)

    针对无线基础模型面临的模态异构、任务多样和跨场景适应三大挑战，本文提出了一个包含真实与合成数据协同引擎、多模态编码器与融合模块的设计框架，将多模态输入映射至统一共享表示空间以实现泛化能力。

    

    在6G网络智能化的驱动下，无线基础模型通过为异构通信与感知数据建立统一表示，同时支持多模态输入、多任务学习和跨场景泛化，已成为未来网络的新范式。然而，无线基础模型的发展仍面临三大关键挑战：数据模态异构性、多样化任务建模以及跨场景适应。为应对这些挑战，本文提出了一个无线基础模型的设计框架。首先，构建了一个融合真实数据与合成数据的协同数据引擎，对多源异构数据在数据一致性、质量控制和元数据组织方面进行统一预处理。其次，设计了多模态编码器和融合模块，将多模态输入映射到统一的共享表示空间，从而实现跨模态信息交互。

    arXiv:2612.27269v1 Announce Type: cross  Abstract: Driven by the intelligentization of 6G networks, Wireless Foundation Models (WFMs) have become a new paradigm of future networks by establishing unified representations for heterogeneous communication and sensing data, while supporting multimodal inputs, multi-task learning, and cross-scenario generalization. However, the development of WFMs still faces three key challenges: data modality heterogeneity, diverse task modeling, and cross-scenario adaptation. To address these challenges, this paper proposes a design framework for WFMs. First, a collaborative data engine integrating real-world and synthetic data is constructed, where multi-source heterogeneous data are uniformly preprocessed in terms of data consistency, quality control, and metadata organization. Second, multimodal encoders and fusion modules are designed to map multimodal inputs into a unified shared representation space, thereby enabling cross-modal information interact
    
[^289]: 基于均值生成函数与主成分分析的动态Bootstrap加权极限学习机集成月降雨量预测方法

    Monthly Rainfall Forecasting Using Dynamic Bootstrap-Weighted Ensemble of Extreme Learning Machines with Mean Generating Function and Principal Component Analysis

    [https://arxiv.org/abs/2612.27266](https://arxiv.org/abs/2612.27266)

    提出了一种融合均值生成函数重构、主成分分析降维、动态Bootstrap重采样与自适应提升的动态Bootstrap加权集成极限学习机（DBW-ELM），在广西月降雨预测中显著优于ELM-AdaBoost、Voting-ELM、XGBoost和LSTM，测试RMSE降低44.1%。

    

    月降雨序列具有很强的非线性与非平稳性。我们提出了一种用于月降雨量预测的动态Bootstrap加权集成极限学习机（DBW-ELM）。该模型融合了均值生成函数重构、主成分分析降维、动态Bootstrap重采样和自适应提升：每一轮提升过程中，都从不断演化的样本权重分布中抽取Bootstrap子集来训练一个基础回归器，从而使持续难预测的样本获得持续关注，又不会主导任何单个学习器。基础回归器从由五个ELM变体构成的异构池中以轮询方式选择，以丰富特征表示。在中国广西888个月的降雨数据上进行验证，DBW-ELM优于ELM-AdaBoost、Voting-ELM、XGBoost和LSTM，在柳州站将测试RMSE降低了44.1%，NSE达到0.9466，并在桂林等站点取得了一致的改进。

    arXiv:2612.27266v1 Announce Type: new  Abstract: Monthly rainfall series are strongly nonlinear and nonstationary. We propose a Dynamic Bootstrap-Weighted Ensemble Extreme Learning Machine (DBW-ELM) for monthly rainfall forecasting. The model integrates mean generating function reconstruction, principal component analysis dimensionality reduction, dynamic bootstrap resampling and adaptive boosting: each boosting round trains a base regressor on a bootstrap subset drawn from an evolving sample-weight distribution, so persistently difficult samples receive sustained attention without dominating any individual learner. Base regressors are selected round-robin from a heterogeneous pool of five ELM variants to enrich feature representation. Validated on 888 months of rainfall data from Guangxi, China, DBW-ELM outperforms ELM-AdaBoost, Voting-ELM, XGBoost and LSTM, reducing the testing RMSE by 44.1\% with an NSE of 0.9466 at Liuzhou station and achieving consistent improvements at Guilin and
    
[^290]: Understudy：基于参考图像早期审计与递进式修复的免训练文本到图像生成知识产权保护方法

    Understudy: Training-Free IP Protection for Text-to-Image Generation by Reference-Based Early Audit and Escalating Repair

    [https://arxiv.org/abs/2612.27258](https://arxiv.org/abs/2612.27258)

    Understudy提出了一种免训练的文本到图像IP保护方法，通过在生成早期利用少量IP参考图像审计候选图像、并仅按需最小限度地修改提示词进行递进式修复，从而在阻止受保护IP生成的同时不影响与IP无关的输出。

    

    我们提出了Understudy，一种免训练方法，可防止文本到图像模型生成受保护的知识产权（IP），例如受版权保护的角色，同时保留用户请求的其余部分以及与IP无关的输出。我们识别出一类“饱和提示词”，即无论随机种子如何几乎都会生成该IP的提示词，无论这些提示词是直接点名该IP（命名型），还是仅描述其属性（属性型）。在这类提示词上，仅仅将生成方向引导偏离IP并不足以避免其出现，保护机制必须提供一个替代条件，明确指定应当由什么内容取代IP出现。提示词重写和基于锚点的概念擦除都能提供这样的条件，但重写在属性型提示词上往往无法消除IP，而擦除则可能损害与IP无关的输出质量。Understudy则只对每个提示词进行避免IP所需的最小修改。它在生成的早期阶段，利用该IP的少量参考图像对每个候选图像进行审计，并对检测到IP的图像进行递进式的重新生成……

    arXiv:2612.27258v1 Announce Type: cross  Abstract: We propose Understudy, a training-free method that prevents text-to-image models from generating a protected IP, such as a copyrighted character, while preserving the rest of the user's request and IP-unrelated outputs. We identify saturated prompts, which produce the IP for nearly every seed, whether they name it (named) or only describe its attributes (attribute-based). On these prompts, steering the generation away from the IP is not enough to avoid it, and a protection must provide an alternative condition that specifies what should appear in place of the IP. Prompt rewriting and anchor-based concept erasure provide such a condition, but rewriting often leaves the IP on attribute-based prompts, and erasure can degrade IP-unrelated outputs. Understudy instead modifies each prompt only as much as needed to avoid the IP. It audits each candidate image at an early generation step against a few reference images of the IP. It regenerates
    
[^291]: 基于共形预测的信道状态感知解码器路由

    Channel-State-Aware Decoder Routing Using Conformal Prediction

    [https://arxiv.org/abs/2612.27253](https://arxiv.org/abs/2612.27253)

    该论文提出了一种由轻量级分类器与共形预测层构成的信道状态感知解码器路由方法，借助单一可解释参数和统计保证，根据时变信道自适应地在解码性能与资源占用之间选取最优工作点。

    

    无线通信系统在通信链路的每个阶段都面临资源与性能之间的根本性权衡。6G的高数据速率需求和严苛的可靠性要求使得这一权衡难以满足。通常，通信信道状态会随时间变化，因此绑定于单一工作点的单个固定解码器在资源和性能两方面都是次优的。已有工作往往只针对这一权衡的某一端，即追求高性能或低资源占用，但并未使性能或资源适应时变信道。本文提出了一种基于轻量级分类器和共形预测层的解码器路由方法。该方法通过单一且可解释的参数在资源与性能的权衡曲线上选择工作点，并建立在统计保证的基础上。我们以低密度奇偶校验（LDPC）码的解码为例展示了该方法的应用，但它同样普遍适用于其他类……

    arXiv:2612.27253v1 Announce Type: cross  Abstract: Wireless communication systems face a fundamental tradeoff between resources and performance at every stage of the communication link. The high data rate demands and stringent reliability requirements of 6G make this tradeoff hard to meet. Typically, the communication channel state varies over time, so a single fixed decoder, tied to a single operating point, is suboptimal in both resources and performance. Prior works target one end of this tradeoff, either high performance or low resource use, but do not adapt the performance or resources to the time-varying channel. In this paper, we propose a decoder routing method based on a lightweight classifier and a conformal prediction layer. The method selects an operating point on this tradeoff through a single, interpretable parameter, and is based on statistical guarantees. We exemplify its use for decoding of low-density parity-check codes, though it is generally applicable to other stag
    
[^292]: PROMETHEE I和II方法的线性重参数化，及其在可达流分数与鲁棒序数回归中的应用

    A Linear Reparameterization of PROMETHEE I and II Methods, with Applications to Achievable Flow Scores and Robust Ordinal Regression

    [https://arxiv.org/abs/2612.27252](https://arxiv.org/abs/2612.27252)

    本文提出了一种PROMETHEE I/II方法的线性重参数化表述，借此刻画了可达流分数集合的结构性质，并表明存在帕累托有效方案无法被唯一排在首位的情况。

    

    PROMETHEE I和II是被广泛使用的多准则决策辅助（MCDA）级别高于方法。它们允许决策者基于所提供的偏好参数，对有限的备选方案集构建部分排序和完整排序。本文在性能表已知且固定的前提下，提出了一种对传统偏好参数的重参数化表述。该表述在排序可能性上与传统表述等价，但为这些方法提供了新的视角。首先，我们利用这一表述刻画了在合适参数取值下所能获得的流分数集合。这一刻画凸显了备选方案集在使用PROMETHEE方法构建排序中的重要作用（这一点已广为人知），并揭示了一些结构性性质。特别地，我们给出了一个案例，其中某个帕累托有效的备选方案在PROMETHEE方法下无法被唯一地排在第一位。

    arXiv:2612.27252v1 Announce Type: cross  Abstract: PROMETHEE I and II are widely used Multiple Criteria Decision Aiding (MCDA) outranking methods. They allow a decision maker to build a partial and a complete ranking of a finite set of alternatives based on provided preference parameters. In this paper, we propose a reformulation of traditional preference parameters, provided that the performance table is known and fixed. This formulation is equivalent to traditional one in terms of ranking possibilities, but it provides novel perspectives on these methods. First, we use this formulation to characterize the set of flow scores which can be obtained given the right instance of parameters. This characterization highlights the already well known important role of the set of alternatives in constructing rankings with PROMETHEE methods and reveals some structural properties. In particular, we provide a case where a Pareto-efficient alternative cannot be uniquely ranked first under PROMETHEE 
    
[^293]: KAN-WiFi：面向基于Wi-Fi CSI人体活动识别的Kolmogorov-Arnold网络基准测试

    KAN-WiFi: Benchmarking Kolmogorov-Arnold Networks for Wi-Fi CSI-Based Human Activity Recognition

    [https://arxiv.org/abs/2612.27242](https://arxiv.org/abs/2612.27242)

    该论文提出了首个针对Wi-Fi CSI人体活动识别任务的KAN基准测试KANWiFi，系统评估了十种KAN变体，结果表明KAN在不同数据集上表现不一致，且并未显著优于MLP、1D CNN等传统模型。

    

    Wi-Fi信道状态信息（CSI）能够实现无设备、保护隐私的人体活动识别（HAR）。Kolmogorov-Arnold网络（KAN）用可学习的单变量函数取代了多层感知机（MLP）的固定激活函数，但已发表的众多KAN变体尚未在Wi-Fi感知领域得到评估。我们提出了KANWiFi，这是一个包含十种具有不同基函数的KAN变体的基准测试，这些变体在统一流程下使用来自三个数据集的CSI幅度进行训练——MultiEnv（三个环境）、StanWiFi和我们MINE实验室数据集——并与小型MLP、参数量匹配的MLP、一维CNN和BiLSTM进行比较。在同一环境内，每种KAN在MultiEnv上都优于小型MLP，但在MINE实验室数据集上，小型MLP击败了十种KAN中的六种；而StanWiFi无法区分各模型的差异，因为在其随机窗口级数据划分下准确率接近100%而饱和。参数量匹配的MLP的表现处于各KAN的性能范围之内，一维CNN是最准确的……（原文在此处截断）

    arXiv:2612.27242v1 Announce Type: cross  Abstract: Wi-Fi channel state information (CSI) enables device-free, privacy-preserving human activity recognition (HAR). Kolmogorov-Arnold Networks (KANs) replace the fixed activations of multilayer perceptrons (MLPs) with learnable univariate functions, but the many published KAN variants have not been evaluated on Wi-Fi sensing. We present KANWiFi, a benchmark of ten KAN variants with different basis functions, trained under one pipeline on CSI amplitude from three datasets-MultiEnv (three environments), StanWiFi and our MINE lab dataset-and compared with a small and a parameter-matched MLP, a 1D CNN and a BiLSTM. Within an environment, every KAN outperforms the small MLP on MultiEnv, but on MINE lab the small MLP beats six of the ten KANs, and StanWiFi does not separate the models because accuracy saturates near 100% under its random window-level split. A parameter-matched MLP performs within the range of the KANs, the 1D CNN is the most acc
    
[^294]: 强力提升视觉生成：扩散强化学习规模化的观察、洞见与实践方案

    Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning

    [https://arxiv.org/abs/2612.26994](https://arxiv.org/abs/2612.26994)

    本文以连续时空策略优化的统一视角剖析逆过程、正过程和混合正逆过程三大扩散强化学习范式的内在机制、根本局限与设计权衡，并据此提出了让扩散强化学习高效、稳定、可扩展的实践方案。

    

    强化学习（RL）正日益成为推动视觉生成能力超越预训练水平的有力途径。然而，扩散强化学习（diffusion RL）的规模化仍然充满挑战：训练可能极其低效、对超参数高度敏感，或出现意外的训练不稳定。尽管算法进展迅速，但对于究竟是什么让扩散强化学习高效、稳定且可扩展的根本性理解仍在很大程度上处于探索不足的状态。在这项工作中，我们首先对现有范式进行了概述，然后从连续时间与空间中的策略优化视角出发，对扩散强化学习进行了统一审视。从一系列反直觉的实验观察出发，我们构建了一个共同的心智模型，揭示了三大主要扩散强化学习范式——逆过程、正过程以及混合正逆过程强化学习——的内在机制、根本局限与设计权衡。在这些洞见的指导下，我们……

    arXiv:2612.26994v1 Announce Type: new  Abstract: Reinforcement learning (RL) is emerging as a powerful way to push visual generation beyond the capabilities acquired through pretraining. Yet scaling diffusion RL remains challenging: training can be prohibitively inefficient, highly sensitive to hyperparameters, or unexpectedly unstable. Despite rapid algorithmic progress, a fundamental understanding of what makes diffusion RL efficient, stable, and scalable remains largely underexplored. In this work, we firstly provide an overview of existing paradigms, and then take a unified view of diffusion RL through the lens of policy optimization in continuous time and space. Starting from a series of counterintuitive experimental observations, we develop a common mental model that reveals the underlying mechanisms, fundamental limitations, and design trade-offs of three major diffusion RL paradigms: reverse-process, forward-process, and mixed forward-reverse RL. Guided by these insights, we fo
    
[^295]: 规范自由度作为数值设计变量

    Gauge Freedom as a Numerical Design Variable

    [https://arxiv.org/abs/2612.26990](https://arxiv.org/abs/2612.26990)

    该论文证明可以刻意利用速度场的规范自由度来提升数值采样精度——例如通过旋转将 Runge-Kutta 协方差近似的收敛阶数提高一阶，以及通过沿密度等值线的扰动在八步欧拉法后将平方 Wasserstein 距离降低近五个数量级。

    

    许多生成模型通过数值方式将噪声输运至目标分布来生成样本。两个速度场可以在每一时刻产生相同的分布，但经过几步数值计算后却会给出截然不同的结果。我们能否利用这种自由度来提升采样精度？对于平面上的收缩高斯分布，我们发现一个旋转可将龙格-库塔（Runge-Kutta）协方差近似的收敛阶数提高一阶；一个依赖于步长的小修正可使协方差在每个网格点上都精确。在另一个独立的高斯流匹配示例中，沿密度等值线选取的最小化终点误差的扰动，在八次欧拉步之后将平方 Wasserstein 距离降低了近五个数量级，尽管它会增大总体回归损失。两项计算均使用已知密度，从而分离出速度场的选择对采样精度的影响。代码与结果可用（原文截断）。

    arXiv:2612.26990v1 Announce Type: new  Abstract: Many generative models produce samples by numerically transporting noise towards a target distribution. Two velocity fields can produce the same distribution at every instant yet give very different results after a few numerical steps. Can we exploit this freedom to improve sampling accuracy? For a contracting Gaussian in the plane, we find a rotation that raises the convergence order of the Runge-Kutta covariance approximation by one. A small correction that depends on the step size can make the covariance exact at every grid point. In a separate Gaussian flow-matching example, a perturbation along density contours chosen to minimise endpoint error reduces the squared Wasserstein distance by nearly five orders of magnitude after eight Euler steps, even though it increases the population regression loss. Both calculations use known densities and isolate how the choice of velocity field affects sampling accuracy. Code and results are avai
    
[^296]: SinkLoop：面向长上下文循环深度语言模型的对齐浅层预填充KV复用

    SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language ModelsZuowei Zhang, Xiaotian Li, Siyuan Li, Te Sun, Shipeng Luo, Chenghao Sun, Hanbo Song

    [https://arxiv.org/abs/2612.26528](https://arxiv.org/abs/2612.26528)

    SinkLoop通过将前四个位置固定为完整深度、用不实际生成的per-head pre-RoPE缩放平移（在Triton内核内即时应用）将背景KV映射到深循环，并仅对问题关注的约10% token惰性加深，解决了浅层预填充KV复用错置注意力汇聚点（attention sink）的问题，从而大幅降低循环深度语言模型的长上下文预填充开销。

    

    循环深度（循环式）语言模型将同一个块重复用于R次循环，因此每个前缀token都会存储R份键值（KV）缓存，并付出R倍的预填充计算量，这一开销在长上下文服务中占据主导地位。一种自然的补救方法是仅用浅层循环预填充上下文，并用廉价的替身来代替更深的循环，然而我们发现这种朴素替代之所以失败，并非因为缺乏证据，而是因为它错置了注意力汇聚点：对齐的浅层键会使第一个位置的注意力质量流失达21倍之多，并将其溢出到相邻位置上。我们提出SinkLoop，它将前四个位置固定为完整深度，并通过在每个注意力头上施加的pre-RoPE缩放平移，将剩余的背景KV映射到更深的循环，该操作在由三个模块组成的Triton内核内即时应用且从不实际生成，同时仅对问题所关注的10%的token进行惰性加深。在Ouro-1.4B/2.6B/2.6B-Thinking和Huginn-3.5B模型上，SinkLoop重新……（原摘要在此处截断）

    arXiv:2612.26528v1 Announce Type: new  Abstract: Recurrent-depth (looped) language models reuse one block for $R$ loops, so every prefix token stores $R$ copies of its key-value (KV) cache and pays $R$ times the prefill compute, a cost that dominates long-context serving. A natural remedy is to prefill the context with only a shallow loop and stand in for deeper loops with cheap substitutes, yet we find that naive substitution fails not for lack of evidence but because it displaces the attention sink: aligned shallow keys drain the first position's attention mass by $21\times$ and spill it onto neighboring positions. We introduce SinkLoop, which pins the first four positions at full depth, maps the remaining background KV to deeper loops with a per-head pre-RoPE scale-and-shift that is applied inside a three-block Triton kernel and never materialized, and lazily deepens only the 10% of tokens that the question attends to. Across Ouro-1.4B/2.6B/2.6B-Thinking and Huginn-3.5B, SinkLoop re
    
[^297]: FieldForge：面向基于流的晶体生成的预训练与后训练框架

    FieldForge: A Pretraining and Post-Training Framework for Flow-Based Crystal Generation

    [https://arxiv.org/abs/2612.26436](https://arxiv.org/abs/2612.26436)

    FieldForge提出了一个将预训练、监督微调和强化学习统一于单一基于流的晶体生成器的训练框架，利用稳定性、新颖性和多样性奖励生成热力学稳定且新颖的晶体。

    

    在保持新颖性的同时生成具有热力学竞争力的晶体，仍然是材料发现领域的一项核心挑战。为应对这一挑战，我们提出了FieldForge——一个基于流的训练框架，它在单一晶体生成器中统一了预训练（PT）、监督微调（SFT）和强化学习（RL）。预训练阶段将支持可变原子数的Transformer与流匹配相结合，并在整个生成过程中遵循晶体几何结构。随后，SFT通过受控的数据选择来调整预训练的生成分布，在不引入额外训练结构的前提下为生成器做好RL准备。RL阶段采用受GRPO启发的无评论家（critic-free）策略更新，利用稳定性、新颖性和多样性奖励来优化同一速度场，其中稳定性估计由原子间势提供。在LeMat-GenBench的MP-20赛道上，预训练的FieldForge模型取得了（原文在此截断）

    arXiv:2612.26436v1 Announce Type: cross  Abstract: Generating thermodynamically competitive crystals while retaining novelty remains a central challenge in materials discovery. To address this challenge, we present FieldForge, a flow-based training framework that unifies pretraining (PT), supervised fine-tuning (SFT), and reinforcement learning (RL) within a single crystal generator. Pretraining combines a Transformer supporting variable atom counts with flow matching, while respecting crystal geometry throughout the generative process. SFT then adapts the pretrained generative distribution through controlled data selection, preparing the generator for RL without introducing additional training structures. RL uses a GRPO-inspired critic-free policy update to refine the same velocity field using stability, novelty, and diversity rewards, with stability estimates provided by an interatomic potential. On the MP-20 track of LeMat-GenBench, the pretrained FieldForge model achieves state-of-
    
[^298]: 有限Littlestone维数下的稳定样本压缩与递归教学

    Stable Sample Compression and Recursive Teaching at Finite Littlestone Dimension

    [https://arxiv.org/abs/2612.25536](https://arxiv.org/abs/2612.25536)

    本文证明了对于VC维为 $d$ 且Littlestone维数有限的二元假设类，稳定标记样本压缩与有限类递归教学具有公共上界 $O(d\log^3(2+\ell/d))$，并通过查询树构造给出证明，同时将稳定性与排序要求成功分离。

    

    对于VC维数为 $d\ge 1$ 且Littlestone维数 $\ell$ 有限的二元假设类，我们证明了稳定标记样本压缩的一个公共上界 $O(d\log^3(2+\ell/d))$，并且对于有限类，证明了其每个投影上的递归教学也满足同样的上界。编码器仅发送一个无序子集，无需附加信息；删除未被选中的样本不会改变该子集本身。对于任一任务，若要证明二次方级别的下界，则需要论域大小至少为 $2^{2^{\Omega(d^{1/3})}}$。证明方法构建了一棵查询树，其中存储的答案决定下一个问题；将存储样本减半可使每条路径都接近可实现，同时通过对错误模式的计数来约束深度。我们还将稳定性与两种排序要求区分开来：在一个包含十一行的假设类上，真稳定压缩只需两个点，而对消息或假设进行排序则需要三个点。在乘积运算下，这一加性差距会无界增长。

    arXiv:2612.25536v1 Announce Type: new  Abstract: For a binary class of VC dimension $d\ge 1$ and finite Littlestone dimension $\ell$, we prove a common upper bound of $O(d\log^3(2+\ell/d))$ on stable labeled sample compression and, for finite classes, recursive teaching on every projection. The encoder sends an unordered subset without side information. Deleting unselected examples preserves the subset itself. A quadratic lower bound for either task requires a domain of size at least $2^{2^{\Omega(d^{1/3})}}$. The proof builds a query tree whose stored answers determine the next question. Halving the stored samples keeps every path close to realizable, while a count of mistake patterns bounds the depth. We also separate stability from two ordering requirements. On an eleven-row class, proper stable compression needs two points, whereas ordering either the messages or the hypotheses requires three. The additive gap grows without bound under products.
    
[^299]: 观测自适应的时空位置编码：状态空间的视角

    Observation-Adaptive Spatiotemporal Positional Encoding: A State-Space Perspective

    [https://arxiv.org/abs/2612.24951](https://arxiv.org/abs/2612.24951)

    该论文提出了一种基于状态空间模型的观测自适应时空位置编码，通过从含噪观测中估计系统自身状态变化的幅度并累积成内蕴时间坐标，克服了传统时钟时间无法反映物理系统状态变化程度的关键局限。

    

    时空感知是物理智能的核心。现有方法主要关注观测的空间结构，并采用时钟时间作为时间坐标。从本质上讲，时钟时间是通过参照被建模系统之外的物理过程来度量的——历史上是地球的自转，在现代计时中则是铯-133原子的跃迁。使用时钟时间的一个关键局限在于，流逝的时间并不一定反映物理系统中状态变化的幅度。为解决这一局限，我们引入了一种内蕴时间坐标，其增量取决于系统自身状态变化的幅度。具体而言，我们采用状态空间模型从含噪观测中估计这些增量，并将其累积以建模内蕴时间坐标。随后，我们将该内蕴时间坐标与空间坐标相结合，构建了SpatiotemporalPE——一种位置编码（原文摘要在此处被截断）。

    arXiv:2612.24951v1 Announce Type: new  Abstract: Spatiotemporal perception is central to physical intelligence. Existing approaches focus primarily on the spatial structure of observations and adopt clock time as the time coordinate. In essence, clock time is measured by reference to physical processes external to the system being modeled, historically the rotation of the Earth and, in modern timekeeping, atomic transitions in cesium-133. A key limitation of using clock time is that the elapsed time does not necessarily reflect the magnitude of state changes in the physical system. To address this limitation, we introduce an intrinsic time coordinate whose increments depend on the magnitude of the system's own state changes. Specifically, we employ a state-space model to estimate these increments from noisy observations and accumulate them to model the intrinsic time coordinate. We then combine this intrinsic time coordinate with spatial coordinates to construct SpatiotemporalPE, a pos
    
[^300]: 反馈粒度如何塑造平均精度的样本阈值

    How Feedback Granularity Shapes Sample Thresholds for Average Precision

    [https://arxiv.org/abs/2612.24073](https://arxiv.org/abs/2612.24073)

    该论文刻画了反馈粒度（每条记录揭示的正样本子集大小分布 R）如何决定达到相同平均精度提升所需的样本量：当采样率 c 不超过阈值 1/𝔼[R(R−1)] 时，期望 AP 相对极小极大极限 b=2/(p+1) 的超出量以 1/log n 的速度衰减，而超过阈值后衰减速度骤降为 log log log n/log log n，并给出了在后者情形下保证超出量 Ω((log n)^(−1/3)) 的确定性多项式时间排序构造算法。

    

    两种日志策略在平均意义上可以保留相同数量的正标签，但在获得相同的平均精度（AP）提升时却需要不同的样本量。我们研究了从 ⌊cn⌋ 条独立记录中学习到的对 n 个项目的排序。每条记录揭示其 p 个正样本中的一个均匀子集，其大小 R≥2 为独立抽取。对于固定的 p、c 以及相等的项目边际，期望 AP 与最优总体 AP 之间的极小极大比率趋向于 b=2/(p+1)。当 c ≤ 1/𝔼[R(R−1)] 时，超出 b 的部分量级为 1/log n；当 c 高于此阈值时，量级为 log log log n / log log n。在后一种情形下，一种确定性多项式时间搜索算法在相继的排名区间中放置不同大小的密集组，保证超出量达到 Ω((log n)^(−1/3))。我们还获得了该情形下随允许边际偏差 d 变化的匹配统计界限。对于固定的 d>0，每条记录中均匀采样一个正样本所得到的计数可达到……（原文摘要在此处被截断）

    arXiv:2612.24073v1 Announce Type: new  Abstract: Two logging policies can retain the same number of positive labels on average yet require different sample sizes for the same gain in average precision (AP). We study one ranking of $n$ items learned from $\lfloor cn\rfloor$ independent records. Each record reveals a uniform subset of its $p$ positives, with size $R\ge2$ drawn independently. For fixed $p,c$ and equal item marginals, the minimax ratio of expected AP to optimal population AP tends to $b=2/(p+1)$. The excess over $b$ has order $1/\log n$ for $c\le 1/\mathbb{E}[R(R-1)]$ and $\log\log\log n/\log\log n$ above this threshold. In the latter regime, a deterministic polynomial-time search places dense groups of different sizes in successive rank intervals, guaranteeing excess $\Omega((\log n)^{-1/3})$. We also obtain matching statistical bounds in this regime as the allowed marginal deviation $d$ varies. For fixed $d>0$, counts from one uniformly sampled positive per record attain
    
[^301]: 先控制，后鲁棒：面向视觉强化学习泛化的解耦表示学习

    Control First, Robustness Next: Decoupled Representation Learning for Visual RL Generalization

    [https://arxiv.org/abs/2612.23883](https://arxiv.org/abs/2612.23883)

    提出STAR方法，将视觉强化学习泛化中的控制表示学习与鲁棒性表示学习解耦——先分离学习再进行对齐——从而避免两者之间的有害干扰，同时提升原始环境的控制性能和视觉分布偏移下的泛化能力。

    

    视觉强化学习（RL）在自动驾驶、机器人运动与操作等现实问题中前景广阔，但在训练与部署之间的视觉分布偏移面前仍然高度脆弱。现有方法通过Q一致性正则化、掩码和辅助目标来提升鲁棒性，但其中大多数遵循一种耦合的表示学习范式，即在同一训练框架内联合优化面向控制的表示学习与面向鲁棒性的表示学习。我们认为，这种耦合结构会在控制学习与鲁棒性学习之间引入有害干扰，从而降低原始环境下的控制性能，并限制在视觉偏移下的泛化能力。为解决这一问题，我们提出了“先分离再对齐表示”方法（Separate Then Align Representations，STAR），将视觉强化学习泛化重新表述为一个解耦表示学习问题。具体而言，我们……

    arXiv:2612.23883v1 Announce Type: new  Abstract: Visual reinforcement learning (RL) is promising for real-world problems such as autonomous driving, robotic locomotion, and manipulation, but remains highly vulnerable to visual distribution shifts between training and deployment. Existing methods improve robustness through Q-consistency regularization, masking, and auxiliary objectives, yet most of them follow a coupled representation learning paradigm in which control-oriented and robustness-oriented representation learning are jointly optimized within the same training framework. We argue that this coupled structure can introduce harmful interference between control learning and robustness learning, degrading original-environment control performance and limiting generalization under visual shifts. To address this issue, we propose Separate Then Align Representations (STAR), which reformulates visual RL generalization as a problem of decoupled representation learning. Specifically, we 
    
[^302]: FormalEcon：一个用于经济理论形式化验证与问题求解的多智能体系统

    FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory

    [https://arxiv.org/abs/2612.23709](https://arxiv.org/abs/2612.23709)

    FormalEcon 是一个基于 Lean 证明助手的多智能体 AI 系统，通过严格角色分工的专业化智能体协作，实现已发表经济理论的形式化验证以及无标准答案的开放性理论问题求解。

    

    我们提出了 FormalEcon，一个围绕 Lean 证明助手构建的多智能体 AI 系统，用于验证已发表的经济理论，并在没有标准答案的情况下求解开放性理论问题。与针对具有规范定义的固定命题数学而设计的 Lean 证明器不同，经济理论依赖于塑造底层模型的文字惯例，会在不同论文间调整定义，并经常提出开放性问题。在严格的角色分离原则指导下，FormalEcon 将命题撰写、证明以及独立的基于 Lean 的审计分配给专门化的大型语言模型智能体。具体而言，该系统记录每个形式化假设与源文本的对应关系，在复用前检查定义兼容性，将被反驳的命题与经 Lean 验证的反例及已证明的配套命题相配对，并按问题类型对开放性问题进行分派。在研究生微观经济学教材和四项研究（摘要在此处截断）

    arXiv:2612.23709v1 Announce Type: new  Abstract: We propose $\mathtt{FormalEcon}$, a multi-agent AI system built around the Lean proof assistant for verifying published economic theory and solving open-ended theoretical problems without answer keys. Unlike Lean provers designed for fixed-statement mathematics with canonical definitions, economic theory relies on prose conventions that shape the underlying model, adapts definitions across papers, and routinely poses open-ended questions. Guided by a strict separation of roles, $\mathtt{FormalEcon}$ divides statement writing, proving, and independent Lean-backed auditing across specialized large language model agents. Specifically, it records how each formal assumption relates to the source text, checks definition compatibility before reuse, pairs refuted claims with Lean-verified counterexamples and proved companion statements, and routes open-ended questions by question type. Across a graduate microeconomics textbook and four research 
    
[^303]: 列生成中自洽对偶价格的无监督学习

    Unsupervised Learning of Self-Consistent Dual Prices for Column Generation

    [https://arxiv.org/abs/2612.22972](https://arxiv.org/abs/2612.22972)

    本文提出一种无监督学习框架，通过训练神经网络预测自洽对偶价格（SCDP）来解决列生成中受限主问题的原始退化问题，并证明在精确自洽条件下该价格能保证平滑全对偶界的充分上升，从而在主问题目标停滞时也能有效缩小原始-对偶间隙。

    

    列生成（CG）通过在无需显式枚举完整列池的情况下生成列，构成了大规模整数规划算法的基础。CG 的一个根本性挑战在于受限主问题（RMP）中的原始退化问题，这会导致反复执行代价高昂的定价子问题，这些子问题改变了对偶价格却未能改进原始目标。为解决这一问题，我们提出了一个无监督学习框架，训练神经网络来预测自洽对偶价格（SCDP），其相对于当前 RMP 对偶的位移与由其自身定价响应所诱导的对偶目标上升步长相一致。我们证明，在精确自洽时，遵循 SCDP 可保证在平滑后的全对偶界上获得足够的上升，从而即使在 RMP 目标停滞的情况下也能缩小原始-对偶间隙。我们基于平滑后的全对偶目标推导出一个近端损失函数，并直接从扰动（后文截断）……

    arXiv:2612.22972v1 Announce Type: cross  Abstract: Column generation (CG) underpins algorithms for large-scale integer programming by generating columns without explicitly enumerating the full column pool. A fundamental challenge for CG is primal degeneracy in the restricted master problem (RMP), which can lead to repeated costly pricing subproblems that change dual prices without improving primal objective. To address this issue, we propose an unsupervised learning framework that trains a neural network to predict self-consistent dual prices (SCDP), whose displacement from the current RMP dual agrees with the ascent step over the dual objective induced by their own pricing responses. We prove that, at exact self-consistency, following SCDP guarantees sufficient ascent on the smoothed full-dual bound, thereby closing primal-dual gap even when the RMP objective stalls. We derive a proximal loss function from the smoothed full-dual objective and obtain its gradient directly from perturbe
    
[^304]: 多智能体可微分模拟器

    Multi-Agent Differentiable Simulators

    [https://arxiv.org/abs/2612.22657](https://arxiv.org/abs/2612.22657)

    该论文通过六项特征和四级确定性先验定义了多智能体可微分模拟器，使梯度学习仅作用于先验未确定的部分，并构建了在法国经济数据上零会计错误、毫秒级计算雅可比矩阵的 DABS 宏观-微观经济模拟引擎。

    

    arXiv:2612.22657v1 公告类型：新论文 摘要：可微分模拟器使梯度方法能够将动力系统拟合到数据中，然而多智能体系统在很大程度上一直置身于这一发展之外。我们通过六个特征定义了多智能体可微分模拟器，即：通过离散决策实现可微分性、多种智能体类型、类型化关系、智能体-聚合体反馈、排序结构先验以及受限学习。已知的领域事实以四个确定性层级引入，从精确不变量到行为闭合，梯度仅更新该先验未锁定的部分。我们在一个可复用的 JAX 库 mads-jax 中于编译前强制执行这一约定，并构建了可微分基于智能体的模拟器，这是一个宏观-微观经济引擎，在法国数据上进行了评估（涵盖企业、家庭和银行的 38,219 个智能体），实现了零会计错误和零数据缺口。反向模式微分在单个 GH200 上以 27.94 毫秒计算出 84 个参数的八个预测雅可比矩阵。

    arXiv:2612.22657v1 Announce Type: new  Abstract: Differentiable simulators let gradient methods fit dynamical systems to data, yet multi-agent systems have largely stayed outside this development. We define the multi-agent differentiable simulator (MADS) by six characteristics, namely differentiability through discrete decisions, multiple agent types, typed relations, agent-aggregate feedback, a ranked structural prior and confined learning. Known domain facts enter in four certainty tiers, from exact invariants to behavioural closures, and gradients update only what that prior leaves open. We enforce this contract before compilation in mads-jax, a reusable JAX library, and build the Differentiable Agent-Based Simulator (DABS), a macro-micro economic engine evaluated on France (38,219 agents across firms, households and banks) with zero accounting faults and zero gaps. Reverse-mode differentiation computes the eight-forecast Jacobian for 84 parameters in 27.94 milliseconds on one GH200
    
[^305]: 循环Transformer中的通道主导动态

    The Dynamics of Channel Dominance in Looped Transformers

    [https://arxiv.org/abs/2612.21667](https://arxiv.org/abs/2612.21667)

    该研究追踪循环Transformer中隐藏通道激活峰值主导地位的动态变化，揭示了通道主导权在迭代传递间的竞争与转移机制，并证明操控早期循环中的特定通道方向能够因果性地决定后续循环的预测结果。

    

    序列中哪个隐藏通道拥有最大的绝对激活值？这个峰值又能为我们揭示关于未来计算的什么信息？我们在六个循环Transformer检查点和两个前馈对照组上追踪通道主导地位。在Huginn中，同一个模块在三次连续传递中将某通道的中位数峰值幅度降低至少74%，但该通道仅在第一次传递中失去主导地位。在Parcae中，阻断排名第二通道的两个贡献会使128个输入中其竞争者获胜的全部72次结果发生逆转，而恢复任一贡献即可挽回全部72次。在Ouro中，我们构建了在全局峰值以及循环主导通道的每个条目上都保持一致的扰动状态对。在其余坐标上编辑单个方向，相对于匹配的随机编辑，在全部64对中经过四轮循环后均降低了预测损失，甚至在13对中的原始目标坐标处产生了相反的符号。

    arXiv:2612.21667v1 Announce Type: cross  Abstract: Which hidden channel holds the largest absolute activation in a sequence, and what does that peak tell us about future computation? We track channel dominance across six looped Transformer checkpoints and two feedforward controls. In Huginn, the same block reduces a channel's median peak magnitude by at least 74% on three successive passes, yet the channel loses its majority only on the first. In Parcae, blocking two contributions from the runner-up reverses all 72 wins by its competitor among 128 inputs, and restoring either contribution recovers all 72. In Ouro, we construct pairs of perturbed states that agree on the global peak and every entry in a recurrently dominant channel. Editing a single direction in the remaining coordinates lowers prediction loss relative to matched random edits in all 64 pairs four loops later, even producing opposite signs at the original target coordinate in 13 pairs.
    
[^306]: 权重足迹：无需数据即可比较视觉网络

    Weight Footprints: Comparing Vision Networks Without Data

    [https://arxiv.org/abs/2612.21473](https://arxiv.org/abs/2612.21473)

    该论文提出“权重足迹”方法，利用网络的雅可比矩阵与曲率构建无需任何数据的二次映射描述，使任意架构的视觉网络之间无需共享图像即可直接比较。

    

    比较不同的基于视觉的深度神经网络通常需要共享图像，而当数据属于隐私信息或发布的模型检查点未附带图像时，这些图像往往无法获得。对于输入具有空间配准性质的任务（如对齐的人脸图像和医学图像），我们提出了“权重足迹”（weight footprints）——一种无需数据的描述方式，用于刻画网络如何响应其输入图像的变化。我们将足迹构建为一个二次映射，在自然图像频谱的高斯模型假设下，该映射能够最佳地预测网络的输出。该映射的系数是网络的平均雅可比矩阵与曲率，我们通过在各层之间传播二阶展开式，在单次确定性计算中估计出这些系数，而无需采样任何输入图像。同一任务中所有网络的足迹都沿着相同的图像变化方向表达，因此可以在任意架构之间直接比较。在人脸、交通标志、显微图像、服装和数字等数据集上，足迹相似度（原文在此处截断）

    arXiv:2612.21473v1 Announce Type: cross  Abstract: Comparing different vision-based deep neural networks usually requires shared images, which may be unavailable when data are private or checkpoints are released without them. For tasks with spatially registered inputs such as aligned faces and medical images, we propose weight footprints, data-free descriptions of how a network responds to changes of its input image. We build a footprint as a quadratic map that best predicts the output of a network under a Gaussian model of natural-image spectra. The coefficients of this map are the average Jacobian and curvature of the network, which we estimate in a single deterministic pass by propagating a second-order expansion through the layers, without sampling input images. The footprints of all networks of a task are expressed along the same image changes and are therefore comparable across arbitrary architectures. On faces, traffic signs, microscopy images, clothing and digits, footprint sim
    
[^307]: 多臂老虎机中的信任感知推荐系统

    Trust-Aware Recommenders in Multi-Armed Bandits

    [https://arxiv.org/abs/2612.21285](https://arxiv.org/abs/2612.21285)

    该论文在多臂老虎机模型中引入了人类信任机制，证明了忽略信任的经典算法（UCB、MOSS、Thompson Sampling）可能导致信任崩溃并产生线性遗憾，并提出了一种在信任较低时暂时顺应人类偏好行动的信任感知策略以获得更好的遗憾上界。

    

    许多场景涉及人类与AI智能体之间的重复交互，其中AI推荐行动，而人类决定是否遵循这些推荐。先前的工作研究了AI应如何根据人类的学习过程调整其推荐。我们关注这一交互的另一个核心组成部分：信任。我们引入了一个多臂老虎机模型，其中人类以由其信任水平决定的概率遵循推荐，而信任会根据以往推荐的结果而演变。我们证明，UCB、MOSS和Thompson Sampling等推荐算法的“信任盲”版本可能以正概率导致信任崩溃，从而造成线性遗憾。随后，我们引入了一种信任感知策略，当信任较低时，该策略会暂时与人类偏好的行动保持一致。我们推导出了基于基础推荐算法行为的一般遗憾上界，并证明对于UCB、MOSS和Thompson Sampling，信任感知策略（能够改善遗憾性能）。

    arXiv:2612.21285v1 Announce Type: new  Abstract: Many settings involve repeated interaction between a human and an AI agent, in which the AI recommends actions and the human decides whether to follow them. Prior work has studied how the AI should adapt its recommendations to the human's learning process. We focus on another central component of this interaction: trust. We introduce a multi-armed bandit model in which a human follows recommendations with a probability determined by their trust, which evolves according to the outcomes of past recommendations. We show that trust-blind versions of UCB, MOSS, and Thompson Sampling recommenders can cause trust to collapse with positive probability, leading to linear regret. We then introduce a trust-aware policy that temporarily aligns with the human's preferred action when trust is low. We derive a general regret upper bound in terms of the behavior of the base recommender and show that, for UCB, MOSS, and Thompson Sampling, the trust-aware
    
[^308]: S-SURE：从含噪机器遗忘中恢复多个被遗忘样本

    S-SURE: Recovering Multiple Forgotten Samples from Noisy Machine Unlearning

    [https://arxiv.org/abs/2612.20490](https://arxiv.org/abs/2612.20490)

    提出S-SURE遗忘反演攻击，将批量被遗忘样本的恢复建模为带噪盲源分离问题，利用ICA分离各样本贡献，从机器遗忘的检查点更新和梯度信号中重建多个被遗忘样本。

    

    机器遗忘支持“被遗忘权”，即在收到请求时从已部署模型中移除敏感训练数据的影响。然而，攻击者可以利用遗忘过程产生的伪影来重建被遗忘的数据，这些伪影包括近似遗忘中的检查点更新，以及精确预言机（exact-oracle）设定中由聚合梯度导出的信号。现有的遗忘反演攻击在处理批量删除时效果不佳，因为每个样本的贡献被聚合在一起，而近似误差和表示漂移进一步降低了恢复质量。我们提出S-SURE，一种遗忘反演攻击方法，它将多样本恢复问题表述为一个带噪声的盲源分离（Blind Source Separation）问题。S-SURE应用独立成分分析（ICA）来分离各样本的特征贡献，并在有效解混算子上使用Frobenius正则化项来经验性地稳定优化过程，这体现在所评估的近似检查点场景中更一致的下游重建效果上。

    arXiv:2612.20490v1 Announce Type: new  Abstract: Machine unlearning supports the right to be forgotten by removing the influence of sensitive training data from a deployed model upon request. However, adversaries can exploit unlearning artifacts, including checkpoint updates in approximate unlearning and aggregated gradient-derived signals in an exact-oracle setting, to reconstruct forgotten data. Existing unlearning inversion attacks struggle with batched deletions because per-sample contributions are aggregated, while approximation error and representation drift further degrade recovery. We propose S-SURE, an unlearning inversion attack that formulates multi-sample recovery as a noisy Blind Source Separation problem. S-SURE applies ICA to separate per-sample feature contributions and uses a Frobenius regularizer on the effective unmixing operator to empirically stabilize optimization, as reflected in more consistent downstream reconstruction in both the evaluated approximate-checkpoi
    
[^309]: 名字正确，地址错误：视觉语言模型依靠所见而非所言来检索知识

    Right Name, Wrong Address: VLMs Look Up Knowledge by What They See, Not What They Say

    [https://arxiv.org/abs/2612.20371](https://arxiv.org/abs/2612.20371)

    该论文揭示了视觉语言模型是通过感知实体的中层视觉表示（“地址”）而非其名称来检索知识的，并提出无需名称监督的ReAddress方法来移动该地址并从中读出名称，从而显著提升微调模型回答相关后续问题的能力。

    

    经过微调以赋予图像一个新名称后，视觉语言模型（VLM）每次都会说出这个名称，但Qwen3-VL-4B只能回答关于该实体的后续问题中的16.7%；而当把该名称置于答案开头时，这一比例可升至72.7%。标准指标衡量的是名称，而非知识。VLM是依靠所见而非所言来查找知识的：知识检索经由“地址”——即所感知实体的中层表示——进行，而名称只是下游的读出结果。在未经编辑的模型中，移植另一个实体的中层图像状态会随之转移其相关事实，而抑制名称并不能消除这些事实。现有的模型编辑方法只是重写名称，却让图像仍停留在旧地址，并且标准方法在无关输入上的局部性测试无法发现名称会向外观相似的实体溢出。ReAddress方法无需名称监督即可移动该“地址”，然后从中读出名称，在Qwen3-VL-4B的后续问题上达到55.9%，并超越了所有权重编辑基线。

    arXiv:2612.20371v1 Announce Type: new  Abstract: Fine-tuned to give an image a new name, vision-language models (VLMs) say it every time, yet Qwen3-VL-4B answers only 16.7% of follow-up questions about the entity, and 72.7% once that name is placed at the start of its answer. Standard metrics score the name, not the knowledge. VLMs look up knowledge by what they see, not what they say: retrieval runs through the address, a mid-layer representation of the perceived entity, while the name is read out downstream. In unedited models, transplanting another entity's mid-layer image states transfers its facts, while silencing the name does not remove them. Existing editors rewrite the name, leaving the image at its old address, and standard locality on unrelated inputs misses name spillover onto look-alikes. ReAddress moves the address without name supervision, then reads the name out of it, reaching 55.9% on Qwen3-VL-4B follow-up questions and beating every weight-editing baseline there and 
    
[^310]: ByzPy：一个用于拜占庭鲁棒学习的可扩展多后端Actor系统

    ByzPy: A Scalable Multi-Backend Actor System for Byzantine-Robust Learning

    [https://arxiv.org/abs/2612.20311](https://arxiv.org/abs/2612.20311)

    ByzPy是一个可扩展的多后端Actor系统，通过去中心化节点调度、异构Actor池和统一通信通道，在可组合编程模型下将拜占庭鲁棒聚合、对抗攻击与分布式训练统一起来，实现了跨CPU、GPU和远程机器的高效异构分布式训练。

    

    拜占庭机器学习研究的是当部分工作节点因数据损坏、故障或对抗性控制而可能产生任意行为时，如何训练出准确的模型。尽管算法防御方面已取得显著进展，现有框架对拜占庭弹性算法在现实分布式训练环境中进行可扩展、异构执行的支持仍然有限。我们提出了ByzPy，这是一个多后端Actor系统，在可组合的编程模型下统一了鲁棒聚合、对抗攻击和分布式训练。ByzPy引入了去中心化的每节点调度、异构Actor池和统一的通信通道，以支持跨CPU、GPU和远程机器的参数服务器模式与点对点模式训练。它还通过分块（chunking）和共享内存张量交换实现了高效的算子内并行。实验表明，ByzPy能够很好地复现现有ByzFL框架的结果（摘要此处截断）。

    arXiv:2612.20311v1 Announce Type: cross  Abstract: Byzantine machine learning studies how to train accurate models when some workers may behave arbitrarily due to corrupted data, faults, or adversarial control. Despite substantial progress in algorithmic defenses, existing frameworks offer limited support for scalable and heterogeneous execution of Byzantine-resilient algorithms across realistic distributed training environments. We present ByzPy, a multi-backend actor system that unifies robust aggregation, adversarial attacks, and distributed training under a composable programming model. ByzPy introduces decentralized per-node scheduling, a heterogeneous actor pool, and unified communication channels to support parameter-server and peer-to-peer training across CPUs, GPUs, and remote machines. It further enables efficient intra-operator parallelism through chunking and shared-memory tensor exchange. Experiments demonstrate that ByzPy closely reproduces the existing ByzFL framework's 
    
[^311]: 使用生成式电子健康记录基础模型在医疗系统规模上模拟患者轨迹

    Simulating Patient Trajectories at Health-System Scale with a Generative EHR Foundation Model

    [https://arxiv.org/abs/2612.19656](https://arxiv.org/abs/2612.19656)

    该研究基于Mass General Brigham超过600万患者的EHR数据预训练出生成式基础模型ETHOS，无需任何任务特定微调，即可通过模拟未来临床轨迹在43项急症护理风险预测任务上达到或超越43个专门构建的机器学习模型。

    

    生成式电子健康记录（EHR）基础模型能够模拟按时间排序的未来临床轨迹，并可从中估计事件概率。利用来自Mass General Brigham（MGB）超过600万名患者源人群的EHR数据，我们在2000年至2024年符合条件的成人记录上预训练了一个生成式模型ETHOS，并在涵盖门诊、急诊、住院和重症监护的43项急症护理任务上进行了无需任务特定微调的评估。针对截止日期之后的预测时间和结局窗口（2025-2026年），ETHOS将每项风险计算为在复诊患者、留出患者以及记录被排除在训练之外的社区医院患者中，已完成的模拟轨迹中包含该结局的比例。与通过MEDS-TAB AutoML选出的43个任务特定模型基准相比，ETHOS在复诊患者中的40项任务上达到或超过了其区分度，在（原文摘要在此处被截断）……

    arXiv:2612.19656v1 Announce Type: cross  Abstract: Generative electronic health record (EHR) foundation models simulate time-ordered future clinical trajectories from which event probabilities can be estimated. Using EHR data from a source population of more than 6 million patients at Mass General Brigham (MGB), we pretrained one generative model, ETHOS, on eligible adult records from 2000 through 2024 and evaluated it without task-specific fine-tuning across 43 acute-care tasks spanning outpatient, emergency, inpatient and intensive care. For post-cutoff prediction times and outcome windows (2025-2026), ETHOS derived each risk as the share of resolved simulated trajectories containing the outcome across returning patients, held-out patients and patients at a community hospital whose records were excluded from training. Against a benchmark of 43 task-specific models selected with MEDS-TAB AutoML, ETHOS matched or exceeded discrimination on 40 tasks in returning patients and all 43 in e
    
[^312]: Robotic Reward-R1：基于强化学习的奖励模型训练，用于世界模型驱动的VLA策略

    Robotic Reward-R1: RL-Based Reward Model Training for World-Model-Driven VLA Policy

    [https://arxiv.org/abs/2612.19314](https://arxiv.org/abs/2612.19314)

    Robotic Reward-R1是一个通过GRPO训练、先推理后打分的视频-语言奖励模型，无需领域内奖励训练即可替代世界模型驱动的VLA策略优化中的任务特定成功分类器，并在RoboRewardBench上将平均绝对误差从0.597降至0.499。

    

    我们提出了Robotic Reward-R1，这是一个先推理后打分的视频-语言奖励模型，它能够在无需任何领域内奖励训练的情况下，替代基于世界模型的策略优化中的特定任务成功分类器。学习得到的世界模型使视觉-语言-动作（VLA）策略能够通过在“想象中”进行强化学习来改进，但奖励仍然是针对每个目标任务集在有标注帧上训练的分类器，而该分类器一旦超出其训练的任务集范围就会失效。Robotic Reward-R1是一个使用组相对策略优化（GRPO）训练的视觉-语言模型，它会生成思维链推理，随后给出五级进度评分，并搭配了一种片段构建方法，用于控制模型在想象的策略回放中所看到的帧数量和分辨率。在RoboRewardBench上，与有监督训练的RoboReward模型相比，Robotic Reward-R1将平均绝对误差从0.597降低至0.499。

    arXiv:2612.19314v1 Announce Type: cross  Abstract: We present Robotic Reward-R1, a video-language reward model that reasons before it scores and that replaces the task-specific success classifier in world-model-based policy optimization without any in-domain reward training. Learned world models let Vision-Language-Action (VLA) policies improve by reinforcement learning in imagination, but the reward is still a classifier trained on labeled frames of each target task suite, and this classifier stops working outside the suite it was trained on. Robotic Reward-R1 is a vision-language model trained with Group Relative Policy Optimization (GRPO) to produce chain-of-thought reasoning followed by a five-level progress score, and it is paired with a clip-construction recipe that controls how many frames, and at what resolution, of an imagined rollout the model sees. On RoboRewardBench, Robotic Reward-R1 lowers mean absolute error from 0.597 to 0.499 relative to the supervised RoboReward model
    
[^313]: 分离批次漂移与用户感知：大语言模型审计的识别极限与交错设计

    Separating Batch Drift from User Awareness: Identification Limits and Interleaved Designs for LLM Audits

    [https://arxiv.org/abs/2612.19213](https://arxiv.org/abs/2612.19213)

    本文指出利用顺序API批次与小规模匿名对照来审计大模型“用户感知”行为存在统计陷阱，并在复现2026年Transluce基准确认AI研究员偏移主要结论成立的同时，揭示了三个识别极限，主张采用交错设计以分离批次漂移与用户感知效应。

    

    通过顺序API批次（每个批次附带小规模匿名对照组）来审计前沿语言模型是否会在用户身份元数据（“用户感知”）下改变行为，会制造一个统计陷阱：包含100个项目的对照组同时存在两方面问题——规模太小而无法检测中等程度的批次漂移，且噪声太大而无法将其干净地扣除。通过重新分析2026年Transluce基准测试的所有公开产物，我们复现了全部52个主要汇总结果，并确认主要AI研究员层面的偏移依然成立——在Claude Sonnet 5上，70名研究员的置信度下降了1.34个百分点（该现象在没有思维链的情况下以及使用匿名差分的情况下持续存在），以及在Claude Sonnet 4.6上名义上更严格的评分。然而，三个识别极限约束了更细致的结论。单元格内残差（单次rollout噪声加上任何“角色×条目”交互）占基线离散度的41%–92%，而在逐项有限簇缩放下的未加底双向聚类损失了其中49.8%……（摘要原文在此处截断）

    arXiv:2612.19213v1 Announce Type: new  Abstract: Auditing whether frontier language models alter behavior under user-identity metadata ("user awareness") via sequential API batches with a small per-batch anonymous control creates a statistical trap: a 100-item control is simultaneously too small to detect moderate batch drift and too noisy to subtract it cleanly. Re-analyzing all public artifacts from the 2026 Transluce benchmark, we reproduce all 52 headline aggregates and confirm that primary AI-researcher shifts hold -- a 1.34 percentage-point confidence drop across 70 researchers on Claude Sonnet 5 (persisting without chain-of-thought and under anonymous differencing) and nominally stricter grading on Claude Sonnet 4.6. Yet three identification limits bound finer claims. Within-cell residuals (single-rollout noise plus any persona-by-item interaction) comprise 41%--92% of baseline dispersion, while unfloored two-way clustering under per-term finite-cluster scaling loses 49.8% of it
    
[^314]: StackEvolve：利用编码智能体实现AI系统的自主优化

    StackEvolve: Autonomous Optimization of AI Systems with Coding Agents

    [https://arxiv.org/abs/2612.16914](https://arxiv.org/abs/2612.16914)

    提出了StackEvolve——一个验证优先、目标无关的自主优化框架，让编码智能体在隔离环境中异步协作优化分布式AI系统，并通过静态检查、AB/BA基准测试、证据审查与整步回滚四道门控确保优化安全可靠，已无需修改地部署于verl、Slime和vLLM三个8-GPU系统。

    

    对实时分布式AI系统进行端到端优化远比合成独立内核困难得多：共享基础设施会漂移、单次运行的基准测试噪声大、更快的补丁可能悄然违反数值或服务契约。我们提出StackEvolve，一个与目标无关、验证优先的框架，利用编码智能体对AI系统进行自主优化。并行智能体通过文件范围的声明租约、子系统地图、有界微探针以及基于性能剖析的引导，在隔离的工作树之间异步协调；同时，一个冻结的四道门控核心通过静态检查、同节点交错的AB/BA基准测试（结合小样本序贯门控）、仅基于证据的审查以及整步回滚来控制成果接受——并将封存的裁决与失败信息仅作为只读上下文返回，使后续搜索能够持续累积增益。该框架无需任何修改即部署在三个8-GPU堆栈上——用于26.2万次编码智能体强化学习训练的verl和Slime，以及用于多GPU……（摘要至此截断）

    arXiv:2612.16914v1 Announce Type: new  Abstract: Optimizing live distributed AI systems end to end is substantially harder than synthesizing standalone kernels: shared infrastructure drifts, single-run benchmarks are noisy, and faster patches can silently violate numerical or service contracts. We present StackEvolve, a target-agnostic, verification-first framework for autonomous optimization of AI systems with coding agents. Parallel agents coordinate asynchronously across isolated worktrees via file-scoped claim leases, subsystem maps, bounded microprobes, and profile-guided steering, while a frozen four-gate core controls acceptance through static checks, same-node interleaved AB/BA benchmarking with small-sample sequential gating, evidence-only review, and whole-step rollback--returning sealed verdicts and failures solely as read-only context to compound subsequent search. Deployed unchanged across three 8-GPU stacks--verl and Slime for 262k coding-agent RL, and vLLM for multi-GPU 
    
[^315]: 可修订就绪的记忆：笔记必须保留什么才能在前提改变后重新计算

    Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed

    [https://arxiv.org/abs/2612.16362](https://arxiv.org/abs/2612.16362)

    研究发现压缩记忆的高召回率并不能保证可修订性，笔记必须保留带标注操作数的规则（而非记录所选项）才能在前提改变后正确重算，并需通过隐藏探针将规则身份与答案准确性分开审计。

    

    模型自身推理的记忆通常被压缩到一定预算内，而压缩记忆的评估标准通常是召回率。我们证明高召回率并不能保证可修订性：在一个包含200个条目、覆盖四个领域的基准测试中，一个32字符的摘要将召回率保持在98%，但修订成功率从91%降至57%，在公式密集的条目上更是降至14%。通过与等长笔记的配对消融实验，我们识别出缺失的内容：在4B参数的阅读器上，存储带有标注操作数的规则可将修正后的数量从58%提升至98%，而记录选择了哪个操作数则没有带来任何提升。第二个实验揭示了一个测量问题：一个表达式可以在并非预期规则的情况下正确回答修正问题。因此，我们使用能翻转操作数绑定关系的隐藏探针，将规则身份与答案准确性分开评分。在该审计下，一个将推理轨迹转录为类型化账本的写入器在94%的条目上保留了预期规则，并回答了……（摘要截断）

    arXiv:2612.16362v1 Announce Type: new  Abstract: Memories of a model's own reasoning are usually compressed to a budget, and compressed memories are evaluated on recall. We show that high recall does not guarantee revision: across a 200-item, four-domain benchmark, a 32-character summary preserves recall at 98% while revision falls from 91% to 57%, and to 14% on formula-heavy items. A paired ablation with notes of matched length identifies the missing content: at a 4B reader, storing the rule with labeled operands lifts the corrected quantity from 58% to 98%, while recording which operand was chosen adds nothing. A second experiment exposes a measurement problem: an expression can answer a correction correctly without being the intended rule. We therefore score rule identity separately from answer accuracy, using hidden probes that flip which operand binds. Under that audit, a writer that transcribes the trace into a typed ledger preserves the intended rule on 94% of items and answers 
    
[^316]: 我们能干预深度学习天气预报模型吗？——机遇与展望

    Can we intervene in a Deep Learning Weather Prediction Model? --- Opportunities and Perspectives

    [https://arxiv.org/abs/2612.16160](https://arxiv.org/abs/2612.16160)

    本文首次将机制可解释性方法（线性探针与多种机制干预技术）应用于深度学习天气预报模型Aurora，以验证其内部是否学到了物理动力学，并探索无需重新训练即可直接修正预报的新途径。

    

    深度学习天气预报（DLWP）模型在全局预报技巧上已可与数值天气预报相媲美，但其不透明性限制了对底层物理动力学的验证。诸如积分梯度等可解释AI技术只能近似输入输出敏感性或部分梯度，既无法揭示模型内部的概念，也无法实现模型内部的调整。相比之下，针对大语言模型的机制可解释性研究使用线性探针读取内部概念，并通过机制干预直接引导预测。在DLWP中，这类方法可以验证模型是否学到了物理动力学，并在无需重新训练或后处理的情况下实现有针对性的预报修正，但其应用在很大程度上尚未被探索。本文对DLWP模型Aurora应用线性探针，随后进行四种机制干预：普通引导、多层引导和MERA引导等（摘要在此处截断）。

    arXiv:2612.16160v1 Announce Type: new  Abstract: Deep learning weather prediction (DLWP) models achieve competitive global skill compared to numerical weather prediction, yet their opacity limits verification of underlying physical dynamics. Explainable AI techniques, such as Integrated Gradients, approximate input-output sensitivities or partial gradients without revealing internal concepts or enabling internal model adaptation. In contrast, mechanistic interpretability research on large language models uses linear probes to read out internal concepts and mechanistic interventions to steer predictions directly. In DLWP, such methods could validate whether the model learned physical dynamics and enable targeted forecast corrections without retraining or post-processing, but their application remains largely unexplored. Here, we apply linear probing to the DLWP model Aurora, followed by four mechanistic interventions: vanilla steering, multi-layer steering, and MERA steering, alongside 
    
[^317]: LoopChem：解决分子字符串生成中跨循环的表示对齐与推导状态衰减问题

    LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation

    [https://arxiv.org/abs/2612.14519](https://arxiv.org/abs/2612.14519)

    LoopChem提出了一种参数高效的循环Transformer，通过连续步位置注入、层归一化再居中和CKA辅助训练目标，解决了分子SMILES生成中深层循环导致的表示对齐漂移与推导状态衰减问题。

    

    权重绑定的递归（循环）Transformer通过在多次递归传递中复用单个共享模块，为序列建模提供了强大的参数效率，但将其应用于分子字符串生成（SMILES）时，往往会在深层循环中引发表示对齐漂移和推导状态衰减问题。我们提出了LoopChem，一种面向从头分子生成的参数高效循环Transformer，并在QM9、ZINC250k、ChEMBL和COCONUT数据集上进行了评估。LoopChem结合了连续步位置注入、层归一化再居中以及辅助的中心核对齐（CKA）训练目标，将潜在表示锚定到初始token语义上，并在递归迭代过程中保持形式文法状态。我们通过CKA和压缩映射理论分析了不动点吸引子坍缩、混沌轨迹以及步调制稳定性，并引入了一个无参数的……（摘要在此处截断）

    arXiv:2612.14519v1 Announce Type: cross  Abstract: Weight-tied recursive (looped) transformers offer strong parameter efficiency for sequential modeling by reusing a single shared block across recurrent passes, yet applying them to molecular string generation (SMILES) often causes representation alignment drift and derivation-state decay across deep loops. We introduce \textbf{LoopChem}, a parameter-efficient looped transformer for de novo molecular generation evaluated on \textbf{QM9}, \textbf{ZINC250k}, \textbf{ChEMBL}, and \textbf{COCONUT}. LoopChem combines continuous step-positional injection, layer-normalization re-centering, and an auxiliary centered kernel alignment (CKA) training objective to anchor latent representations to initial token semantics and preserve formal grammar states across recurrent iterations. We analyze fixed-point attractor collapse, chaotic trajectories, and step-modulated stability via CKA and contraction mapping theory, and introduce a parameter-free, in
    
[^318]: 相同的检查点，不同的判定：对遗忘评估方式的审计

    Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated

    [https://arxiv.org/abs/2612.14433](https://arxiv.org/abs/2612.14433)

    该论文审计了TOFU和FIUBench等机器遗忘评估基准，发现“遗忘”的判定取决于统计检验读取模型输出的数量——读取越少越容易判定遗忘成功，并揭示了这类基准将“检验未发现差异”直接推定为遗忘成立这一举证逻辑的根本缺陷。

    

    诸如TOFU之类的机器遗忘基准在统计检验无法将模型与从未见过该数据的模型区分开来时，便宣布该模型已经“遗忘”了某些数据。这样的判定本不应依赖于检验读取了模型输出的多少内容，但实际上却存在这种依赖。在官方评估器的输出上，当读取全部二十位待遗忘作者时，TOFU发布的NPO检查点未能通过测试；而当读取几乎任意两位作者时（190对中的189对），它却能通过测试。在全部398个公开的TOFU检查点上，以及在FIUBench上，较小的评估会通过那些被较大评估拒绝的模型，反之则不然。遗忘本质上是一种等价性主张，然而这些基准却在检验未能发现差异时便推定遗忘成立；举证责任落在了评估上，而评估看到的越少，它判定的“遗忘”就越多。我们进一步确认了这一解释的三个预测：只有将不显著检验视为通过的规则会随评估规模缩小而放宽；携带这种规则的……

    arXiv:2612.14433v1 Announce Type: cross  Abstract: Unlearning benchmarks such as TOFU declare that a model has forgotten some data when a statistical test fails to tell it apart from a model that never saw the data. Such a verdict should not depend on how much of the model's output the test reads. It does. On the official evaluator's outputs, TOFU's released NPO checkpoint fails the test when all twenty forget authors are read and passes when almost any two are (189 of the 190 pairs). Across all 398 public TOFU checkpoints, and on FIUBench, smaller evaluations pass models that larger ones reject, and not the other way round. Forgetting is a claim of equivalence, yet the benchmarks presume it whenever a test fails to find a difference; the burden of proof falls on the evaluation, and the less it sees, the more forgetting it finds. We confirm three further predictions of this account: only rules that count a non-significant test as a pass loosen as evaluations shrink; carrying such a rul
    
[^319]: 面向行为与教育数据集结构连贯性的合成表格数据生成器基准测试

    Benchmarking synthetic tabular data generators for structural coherence of behavioral and educational datasets

    [https://arxiv.org/abs/2612.13735](https://arxiv.org/abs/2612.13735)

    本研究创新性地提出以SEM内生源构念的综合得分作为目标变量来驱动合成数据生成器，并在PISA 2022与TIMSS 2023数据上基准测试了各类合成表格数据生成器对SEM测量、结构与推断特性的保留能力。

    

    合成表格数据正日益被用于在行为与教育领域共享隐私数据。然而，其对结构方程模型（SEM）的适用性仍不明确。本研究探讨当代合成数据生成器能否保留进行有效SEM分析所需的测量特性、结构特性与推断特性。一个关键障碍在于：大多数合成数据生成器是为具有明确目标变量的机器学习用例而构建的，而SEM结构化的行为数据仅包含相互关联的潜在构念。诸如PCA得分等朴素的替代方法未能保留结构关系。我们通过使用由SEM推导出的内生源构念综合得分作为目标变量来解决这一问题，这在理论上有据可依，因为内生源构念在线性SEM中的作用类似于因变量。我们基于PISA 2022与TIMSS 2023（新加坡）数据对合成表格数据生成器进行基准测试。我们使用……

    arXiv:2612.13735v1 Announce Type: cross  Abstract: Synthetic tabular data is increasingly used to share private data in behavioural and educational settings. However, its suitability for structural equation modelling (SEM) remains unclear. This study asks if contemporary synthetic data generators preserve the measurement, structural, and inferential properties required for valid SEM-based analysis. A key obstacle is that most synthetic data generators were built for machine learning use cases with an explicit target variable. SEM-structured behavioural data instead contains only interrelated latent constructs. Naive substitutes such as PCA scores failed to preserve structural relationships. We resolved this by using the SEM-derived composite score of the endogenous construct as target. This is theoretically grounded since endogenous constructs act like dependent variables in linear SEM. Using PISA 2022 and TIMSS 2023 (Singapore) - we benchmark synthetic tabular data generators. We use 
    
[^320]: Lean 4 中经机器验证的单种子程序化 XOR 求解与完备双输入布尔函数表达能力

    Machine-Checked Single-Seed Procedural XOR and Complete Two-Input Boolean Expressivity in Lean 4

    [https://arxiv.org/abs/2612.10752](https://arxiv.org/abs/2612.10752)

    该论文在保留“单仿射线性阈值单元解决 XOR 至多 75% 准确率”这一经典不可能性定理的前提下，通过 Lean 4 形式化证明（27 个定理、零 sorry）并辅以高斯扰动实证，验证了仅由三标量种子 Θ=(c_x,c_y,s) 参数化的单一程序化边界神经元即可解决 XOR、XNOR 及全部 16 种双输入布尔函数，且无需任何隐藏层或存储权重矩阵。

    

    自 Minsky 和 Papert（1969）以来，异或（XOR）奇偶性任务一直是经典的数学障碍，表明在没有参数化隐藏层的情况下，单个仿射线性阈值单元最多只能达到 3/4（75%）的准确率。在保持该仿射不可能性定理完整成立的前提下，我们证明——既在 Lean 4 内核中进行形式化验证，又在连续高斯扰动下进行实证检验——单个由三标量坐标种子 Θ = (c_x, c_y, s) 参数化的程序化边界神经元，在规范的 Quadro（2×2）采样孔径上，能够以零参数化隐藏层和零存储突触权重矩阵解决 XOR、XNOR 以及全部 16/16 个双输入布尔函数。利用 Q[i] 中的精确二进有理数算术（H=7，R=2，分母为 64），我们的零依赖 Lean 4 产物（XorBoundaryProof.lean，Lean 4.21.0）机器验证了 27 个定理，且无 sorry、无警告、零自定义（原文此处截断）。

    arXiv:2612.10752v1 Announce Type: new  Abstract: Since Minsky and Papert (1969), the exclusive-OR (XOR) parity task has stood as the canonical mathematical obstruction demonstrating that a single affine linear threshold unit achieves at most 3/4 (75%) accuracy without parameterized hidden layers. Preserving that affine impossibility theorem intact, we prove--both formally in the Lean 4 kernel and empirically under continuous Gaussian perturbations--that a single procedural boundary neuron parameterized by one three-scalar coordinate seed $\Theta = (c_x, c_y, s)$ over a canonical Quadro ($2\times 2$) sampling aperture resolves XOR, XNOR, and all 16/16 two-input Boolean functions with zero parameterized hidden layers and zero stored synaptic weight matrices. Using exact dyadic rational arithmetic in $\mathbb{Q}[i]$ ($H=7$, $R=2$, denominator $64$), our zero-dependency Lean 4 artifact (XorBoundaryProof.lean, Lean 4.21.0) machine-checks 27 theorems with zero sorry, zero warnings, zero cust
    
[^321]: 人格驻留在窗口中：激活会遗忘，文本会记忆

    Persona Lives in the Window: Activation Forgets, Text Remembers

    [https://arxiv.org/abs/2612.09642](https://arxiv.org/abs/2612.09642)

    本文通过干预实验证明，对话人格的漂移仅存在于上下文窗口的文本中而非模型隐藏状态中（激活扰动会被遗忘，写入文本可携带、覆盖或复位人格），并提出一个单参数追踪定律来预测人格复位动力学，其参数能以4倍之差区分不同模型架构。

    

    arXiv:2612.09642v1 公告类型： cross 摘要：当对话人格发生漂移时，这种漂移究竟存在于何处：是存在于模型向前传递的隐藏状态中，还是存在于上下文窗口本身的文本中？我们通过干预实验来回答这个问题，答案是窗口。对激活施加的强制干预不会留下任何特定于向量的痕迹，并且在一个回合内就会被遗忘。写入窗口的升级式文本会带动人格随之变化；中性文本会将其覆盖；一旦停止写入，已漂移的人格就会立即复位——窗口承载的是被写入的内容，而不是被要求的内容。在复位轨迹上，其动力学是可预测的：一个单参数追踪律 x_{t+1} = alpha*x* + (1-alpha)*x_t（设定点通过测量获得，采用留一轨迹法验证）能以4倍的差距区分不同架构（alpha = 0.98±0.05 与 0.22±0.04）。在升级轨迹上重新拟合时，该定律对于Qwen退化为仅依赖历史（alpha = 0.03），而Llama的速率保持不变（0.22）：追踪行为依赖于实验协议，而架构差异……

    arXiv:2612.09642v1 Announce Type: cross  Abstract: When a conversational persona slides, where does the slide live: in a hidden state the model carries forward, or in the text of the window itself? We answer by intervention, and the answer is the window. Force applied to the activations leaves no vector-specific trace and is forgotten within a turn. Escalating text written into the window carries the persona with it; neutral text overwrites it; a slid persona resets the moment the writes stop -- the window carries what was written, not what was asked for. On reset trajectories the dynamics are predictive: a one-parameter tracking law x_{t+1} = alpha*x* + (1-alpha)*x_t (setpoint measured, validated leave-one-trajectory-out) separates architectures by 4x (alpha = 0.98+/-0.05 vs 0.22+/-0.04). Refitted on escalation trajectories the same law collapses to history-only for Qwen (alpha = 0.03) while Llama's rate is unchanged (0.22): tracking is protocol-dependent, and the architecture differe
    
[^322]: 当没有任务时：指令微调大语言模型的默认助手模式

    When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs

    [https://arxiv.org/abs/2612.09633](https://arxiv.org/abs/2612.09633)

    该论文发现指令微调大语言模型在面对空输入或无任务输入时，其内部状态会收敛到一个可测量、线性可分且具有因果承载作用的“默认助手模式”方向，该方向能直接决定模型的输出行为。

    

    让一个经过指令微调的大语言模型“什么都不做”——发送一条空消息、一句简单的"Hi."，或纯空白字符——在它写下任何一个词之前，其内部状态就已经收敛到一种特定的配置。我们将此称为“默认助手模式”，并证明它不是一种模糊的直觉，而是残差流中一个可测量、具有因果承载作用的方向。在四个指令微调模型（Qwen2.5 0.5B/3B/7B、Llama-3.2-3B）以及基座权重对照组上，八种异质空输入（空字符串、多语言问候语、空白字符、表情符号、乱码）下的状态与任务状态呈线性可分，留一法准确率达到 1.0——这种分离在长度匹配后依然存在，并非注意力汇聚现象，且在纯文本模式下不存在（即使基座权重在聊天协议下也会诱导出该模式）。该模式具有因果承载作用：将其修补到任务上下文中，会使输出从结构化代码翻转为"Hello! How can I help you w……"

    arXiv:2612.09633v1 Announce Type: cross  Abstract: Ask an instruction-tuned LLM to do nothing -- send an empty message, a bare "Hi.", or pure whitespace -- and before it writes a single word, its internal state has already settled into a specific configuration. We call this the default assistant mode, and we show it is not a vague intuition but a measurable, causally load-bearing direction in the residual stream. Across four instruction-tuned models (Qwen2.5 0.5B/3B/7B, Llama-3.2-3B) plus base-weight controls, states under eight heterogeneous null inputs (empty strings, multilingual greetings, whitespace, emoji, gibberish) are linearly separable from task states with leave-one-out accuracy 1.0 -- and the separation survives length matching, is not the attention sink, and is absent in raw-text mode (the chat protocol elicits it even from base weights). The mode is causally load-bearing: patching it into a task context flips the output from structured code to "Hello! How can I help you w
    
[^323]: 读写：测试自然语言作为拒答行为的因果通道

    Reading and Writing: Testing Natural Language as a Causal Channel for Refusal

    [https://arxiv.org/abs/2612.08720](https://arxiv.org/abs/2612.08720)

    本研究验证了自然语言可充当因果通道：通过自然语言自编码器的写回机制，人工撰写或由NLA读取构建的句子方向能在大模型第20-21层显著改变安全拒答行为，且不损害任务性能。

    

    自然语言自编码器能够将模型内部激活转化为流利的英语，但先前的审计表明，流利性并不能保证忠实性。我们评估了一种继承的写回通道作为因果检验方法：通过NLA重构器编码相互对比的英文描述，注入二者的差异向量，并在匹配的对照条件下测试其对拒答行为的影响。在Qwen2.5-7B-Instruct模型上，两句人工撰写的句子在第20层（中位 ρ = +0.612）和第21层（+0.412，零退化输出）显著改变了拒答行为，而安慰剂和ActAdd的效应读数为+0.000。将基于NLA自身读取所构建的方向写回同样能改变拒答（+0.756，而打乱标签时为+0.000），且在拒答下降之处，两个方向均保持了匹配的GSM8K任务准确率。注入这对写入句子使输出监视器漏检的含糊回复的拒答率从38%提升至70%，并且我们的控制条件用子空间内抽样取代了各向同性随机向量。

    arXiv:2612.08720v1 Announce Type: cross  Abstract: Natural Language Autoencoders (NLAs) translate internal activations into fluent English, yet prior audits show that fluency does not guarantee faithfulness. We evaluate an inherited write-back channel as a causal check by encoding contrasting English descriptions through the NLA reconstructor, injecting their difference, and testing refusal against matched controls. On Qwen2.5-7B-Instruct, two human-authored sentences move refusal at layer 20 (median $\rho = +0.612$) and layer 21 ($+0.412$, zero degenerate outputs), whereas placebos and ActAdd read $+0.000$. Writing back a direction built from the NLA's own readings also moves refusal ($+0.756$ versus $+0.000$ with shuffled labels), and both directions preserve matched GSM8K accuracy where refusal drops. Injecting the written pair raises refusal from 38% to 70% on hedged replies missed by an output monitor, and our controls replace isotropic random vectors with in-subspace draws. Aggre
    
[^324]: 治理模型权重文件：身份标识、声明式编辑、修订记录与运行时监控

    Governing Model Weight Files: Identity, Declared Edits, Revision Records and a Runtime Watch

    [https://arxiv.org/abs/2612.08178](https://arxiv.org/abs/2612.08178)

    Selvedge 是一个不依赖任何 GPU 库或机器学习框架的 Rust 工具包，通过文件身份记录、变更报告与声明式字节级编辑、带强制规则的修订账本以及运行时监控，为 GGUF 和 safetensors 模型权重文件提供完整的治理能力。

    

    Selvedge 是一个用于治理 GGUF 和 safetensors 模型文件的 Rust 工具包。它记录文件的身份信息，报告两个文件之间的变化，并判断某项声明式编辑是否能解释该变化；它支持应用和撤销已声明的字节级编辑；维护一个无签名的修订账本，记录哪个文件被批准用于服务；并在告警触发后记录运行时监控所执行的操作。其依赖中不包含任何 GPU 库或机器学习框架。一个经过构造输入测试的读取器 crate 可解析两种格式；围绕它的是：只报告数值而不设阈值的权重统计、经过逐字节测试且支持应用、反转、变基和解释的补丁格式、具有三条强制规则和回滚机制的账本、用于实验策略的类型化契约，以及带有控制器的运行时封套记录（控制器的故障最终会进入终止状态）。每项属性都是由具名测试或源码检查所支撑的声明，并通过运行发布流程生成一个完整的演练事件。

    arXiv:2612.08178v1 Announce Type: cross  Abstract: Selvedge is a Rust toolkit for governing GGUF and safetensors model files. It records what a file is, reports what changed between two files and whether a declared edit accounts for the change, applies and withdraws declared byte-level edits, keeps an unsigned revision ledger of which file is approved to serve, and records what a runtime watch did after an alarm. No GPU library or machine-learning framework is among its dependencies. One reader crate, tested on crafted input, parses both formats; around it sit weight statistics that report numbers without thresholds, a patch format with apply, invert, rebase and explain tested byte for byte, a ledger with three enforced rules and rollback, a typed contract for experiment policies, and a runtime envelope record with a controller whose faults end in a terminal state. Each property is a claim backed by named tests or a source check, and a worked incident is generated by running a release 
    
[^325]: InvDesTool：无机晶体逆向设计工具包

    InvDesTool: A Toolkit for Inverse Design of Inorganic Crystals

    [https://arxiv.org/abs/2612.07421](https://arxiv.org/abs/2612.07421)

    InvDesTool是一个开源Python工具包，通过统一接口整合多种预训练晶体生成模型，简化了基于成分的晶体结构预测与从头生成的逆向设计研究流程。

    

    预训练晶体生成器为无机结构设计提供了多种途径，但它们在输入、依赖项和输出格式方面的差异使得使用多个模型的研究变得复杂。我们提出了InvDesTool，一个用于基于成分的晶体结构预测和从头生成的开源Python工具包。它可以验证用户定义的案例、分配候选预算，并将采样任务分派到所配置的后端环境。该工具包能够将导出的结构以及未成功的尝试与原始输入和有效采样设置关联起来。在Ti₂O₄研究中，所有三个生成器均成功恢复了金红石结构，DiffCSP还额外恢复了锐钛矿结构。在从头生成任务中，DiffCSP和CrystalFlow各自从共享数据集中导出了32个具有三种指定晶胞尺寸的结构。在压力条件化的SiO₂示例中，50 GPa目标压力下每个原子的晶胞体积比0 GPa时更小。

    arXiv:2612.07421v1 Announce Type: cross  Abstract: Pretrained crystal generators provide several routes to inorganic structure design, but differences in their inputs, dependencies, and output formats complicate studies that use more than one model. We present InvDesTool, an open-source Python toolkit for composition-based crystal structure prediction and de novo generation. It validates user-defined cases, allocates a candidate budget, and dispatches sampling to the configured backend environment. The toolkit links exported structures and unsuccessful attempts to the original inputs and effective sampling settings. In a Ti$_2$O$_4$ study, all three generators recover rutile and DiffCSP also recovers anatase. In de novo generation, DiffCSP and CrystalFlow each export 32 structures from a shared dataset with three specified cell sizes. A pressure-conditioned SiO$_2$ example yields smaller cell volumes per atom at a target pressure of 50~GPa than at 0~GPa.
    
[^326]: 秩作为记忆旋钮：低秩回声状态网络的结构与极限

    Rank as a memory dial: structure and limits of low-rank echo state networks

    [https://arxiv.org/abs/2612.05144](https://arxiv.org/abs/2612.05144)

    该论文揭示了低秩回声状态网络中递归矩阵的秩 $r$ 如同“记忆旋钮”：它将线性记忆容量严格限制在 $r+d_{\mathrm{in}}$ 以内，并将闭环生成信号的维数限制在 $r+d$ 以内，而与神经元总数 $N$ 无关。

    

    我们研究回声状态网络，其递归矩阵是一个秩为 $r$ 的固定随机矩阵（$r$ 远小于神经元数量 $N$），形式为 $W=UV^\top$，且仅训练线性读出层。$r$ 维潜状态 $z=V^\top x$ 遵循一个封闭的递归，正如低秩递归网络中已知的那样；我们阐明了这对储备池计算意味着什么。储备池的回声状态性质等价于潜递归的回声状态性质。对于每条轨迹，$N-r$ 个条件李雅普诺夫指数等于 $\log(1-a)$（其中 $a$ 为泄漏率），其余指数则等于潜递归的李雅普诺夫指数。在闭环模式下，该网络是一个维数至多为 $r+d$ 的自治映射（$d$ 为输出维数），因此无论 $N$ 多大，它所生成信号的延迟重构维数至多为 $r+d$。线性记忆容量至多为 $r+d_{\mathrm{in}}$。在包含八个任务的基准测试中，超参数基于验证数据选取……

    arXiv:2612.05144v1 Announce Type: new  Abstract: We study echo state networks whose recurrent matrix is a fixed random matrix of rank $r$ much smaller than the number of neurons $N$, $W=UV^\top$, with only the linear readout trained. The $r$-dimensional latent state $z=V^\top x$ obeys a closed recursion, as is known for low-rank recurrent networks; we work out what this implies for reservoir computing. The echo state property of the reservoir is equivalent to that of the latent recursion. For every trajectory, $N-r$ conditional Lyapunov exponents equal $\log(1-a)$, where $a$ is the leak rate, and the remaining ones are those of the latent recursion. In closed loop the network is an autonomous map of dimension at most $r+d$, with $d$ the output dimension, so the signals it generates have delay-reconstruction dimension at most $r+d$ for any $N$. The linear memory capacity is at most $r+d_{\mathrm{in}}$. In a benchmark on eight tasks, with hyperparameters selected on validation data and p
    
[^327]: StratEdit：无需强化学习，仅通过编辑0.3%的权重治愈过度思考

    StratEdit: Curing Overthinking via 0.3% Weight Edits Without RL

    [https://arxiv.org/abs/2612.04220](https://arxiv.org/abs/2612.04220)

    StratEdit是一种无需强化学习、零推理开销的静态权重编辑方法，仅通过单次校准更新编辑不到0.3%的权重，即可将推理模型的思考长度削减57%，有效治愈过度思考问题。

    

    长思维链推理模型存在严重的过度思考问题，这不仅增加了延迟，还会引发反复的自我怀疑，进而导致循环截断和自我推翻。现有的解码截断和提前退出探测方法无法重塑底层的推理节奏，而在线长度惩罚强化学习（RL）则需要昂贵的验证器且训练不稳定。我们提出了StratEdit，这是一种无需强化学习、无需答案的静态权重编辑方法，且推理开销为零。通过从简单问题分层采样中提取与长度耦合的Fisher方向，并对不到0.3%的权重应用单次校准更新，StratEdit重塑了模型停止思考的时机。在稠密模型（Qwen3-8B）和稀疏MoE模型（Qwen3.5-35B-A3B）的盲测基准上，该方法将思考长度削减了57%，将简单问题在给出答案后的回溯次数从14-20次降至约4次，并自发地将简单问题与困难问题的推理区分开来（扩大了最难与最简单问题的长度差异）……

    arXiv:2612.04220v1 Announce Type: cross  Abstract: Long chain-of-thought reasoning models suffer from severe overthinking, which inflates latency and causes repeated self-doubt that triggers looping truncations and self-overturns. Existing decoding truncation and early-exit probes fail to reshape the underlying reasoning rhythm, while online length-penalized reinforcement learning (RL) requires costly verifiers and unstable training. We introduce StratEdit, an RL-free, answer-free static weight editing method with zero inference overhead. By extracting length-coupled Fisher directions from easy-stratified rollouts and applying a single calibrated update to under 0.3% of weights, StratEdit reshapes when the model stops thinking. Across dense (Qwen3-8B) and sparse MoE (Qwen3.5-35B-A3B) blind benchmarks, it cuts thinking length by 57%, slashes easy-problem post-answer backtracks from 14-20 to ~4, and spontaneously separates easy from hard reasoning (widening the hardest-to-easiest length 
    
[^328]: 审计视频问答基准

    Auditing VideoQA Benchmarks

    [https://arxiv.org/abs/2612.02628](https://arxiv.org/abs/2612.02628)

    本文提出基于格莱斯合作沟通四准则的审计指南，系统性地识别视频问答基准中错误标签、多重正确答案、无正确答案以及无需视频理解即可作答的无效样本，以提升基准对模型能力的评估效度。

    

    arXiv:2612.02628v1 公告类型：cross 摘要：视频问答基准被广泛用于比较大型视觉语言模型（VLM）。模型排名受到密切关注，但基准本身的质量却较少受到审视。理想情况下，基准应由具有清晰、正确答案并针对视频理解任务的视觉问答样本组成。当这些条件无法满足时，基准分数可能会错误地反映模型能力。我们借鉴格莱斯的合作沟通四准则，制定了评估视频-问题-选项-答案元组有效性的指南。这些指南检查答案正确性和回答所需的证据，识别错误的答案标签（质量准则）、存在多个正确答案（方式准则）、没有正确答案（关系准则），以及无需视频理解即可获得答案的情况（数量准则）。使用我们的标注平台，六名标注员对广泛使用的VideoQA基准的样本进行了审计。

    arXiv:2612.02628v1 Announce Type: cross  Abstract: Video question answering (VideoQA) benchmarks are widely used to compare large vision-language models (VLMs). Model rankings receive close attention, but the quality of the benchmark itself receives less scrutiny. Ideally, benchmarks should consist of visual question-answer samples that have clear, correct answers and address the task of video understanding. When these conditions fail, benchmark scores may misrepresent model capabilities. We turn to Grice's four maxims of cooperative communication to devise guidelines for assessing the validity of video-question-options-answer tuples. These guidelines examine answer correctness and the evidence required to answer, identifying incorrect answer labels (Quality), multiple correct answers (Manner), no correct answer (Relation), and answers that can be obtained without video understanding (Quantity). Using our annotation platform, six annotators audit samples from widely-used VideoQA benchm
    
[^329]: 用于扩散对齐的可复用潜变量奖励接口

    Reusable Latent Reward Interfaces for Diffusion Alignment

    [https://arxiv.org/abs/2612.02052](https://arxiv.org/abs/2612.02052)

    该论文提出由LATENT CRITIC和LATENT BRIDGE组成的可复用潜变量奖励接口，能够直接在任意噪声水平的扩散潜变量上进行无需解码的人类偏好评估，并将异构潜变量空间对齐到共享规范表示，从而免去针对每种扩散架构重复进行大规模偏好训练的成本。

    

    基于奖励的对齐已成为改进扩散模型和流模型的关键技术。然而，现有的奖励模型在解码后的图像上运行，而近期的潜变量奖励模型仍然与特定的生成器紧密耦合，需要对每种扩散架构重复进行大规模的偏好训练。因此，潜变量奖励评估尚未成为可复用的对齐基础设施。在这项工作中，我们提出了一个由 LATENT CRITIC 和 LATENT BRIDGE 组成的可复用潜变量奖励接口。LATENT CRITIC 利用从冻结扩散骨干网络中提取的特征，直接从含噪的扩散潜变量预测人类偏好，只需单次前向传播即可在任意噪声水平下实现无需解码的奖励评估。LATENT BRIDGE 进一步将异构的潜变量空间对齐到共享的规范表示，而无需额外的偏好标注或对评判器的重新训练。两者结合，摊销了大规模偏好训练的成本……

    arXiv:2612.02052v1 Announce Type: new  Abstract: Reward-based alignment has become a key technique for improving diffusion and flow models. Existing reward models, however, operate on decoded images and recent latent reward models remain tightly coupled to specific generators, requiring repeated large-scale preference training for each diffusion architecture. Consequently, latent reward evaluation has yet to become a reusable infrastructure for alignment. In this work, we target a reusable latent reward interface consisting of LATENT CRITIC and LATENT BRIDGE. LATENT CRITIC predicts human preference directly from noisy diffusion latents using features extracted from a frozen diffusion backbone, enabling decoding-free reward evaluation at arbitrary noise levels with a single forward pass. LATENT BRIDGE further aligns heterogeneous latent spaces to a shared canonical representation without additional preference annotations or retraining of the critic. Together, they amortize the cost of l
    
[^330]: 期望批量最优传输计划的精确误差渐近性：半离散情形

    Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case

    [https://arxiv.org/abs/2612.01230](https://arxiv.org/abs/2612.01230)

    本文首次确定了半离散情形下小批量最优传输中期望批量计划与总体最优计划之间误差的精确渐近速率，证明平方 2-Wasserstein 误差乘以 $k^{3/2}$ 收敛到由 Laguerre 单元、源密度与对偶权重协方差决定的显式常数 $4\Lambda/(3\sqrt{\pi})$。

    

    小批量最优传输通过求解一个小型分配问题将 $k$ 个源样本与 $k$ 个目标样本进行配对，并被广泛用于为流匹配构建耦合。期望批量计划与总体最优计划之间存在差异，而目前关于该误差的可用上界与平方 Wasserstein 距离在 $k^{-2}$ 到 $k^{-1/2}$ 之间的任意衰减速率都相容。我们考虑 $\mathbb{R}^d$ 上满足可积性条件的光滑对数凹源分布（包括高斯分布）以及有限支撑的目标分布，并确定了该误差的精确渐近行为：期望批量计划与最优计划之间的平方 2-Wasserstein 距离乘以 $k^{3/2}$ 后收敛到 $4\Lambda/(3\sqrt{\pi})$，其中 $\Lambda$ 是关于最优计划的 Laguerre 单元、单元面上的源密度以及批量对偶权重协方差的显式泛函。维度仅通过 $\Lambda$ 影响该结果。

    arXiv:2612.01230v1 Announce Type: cross  Abstract: Minibatch optimal transport couples $k$ source samples with $k$ target samples by solving a small assignment problem, and is widely used to build couplings for flow matching. The expected batch plan differs from the population optimal plan, and the available bounds on this error are compatible with any rate of decay of the squared Wasserstein distance between $k^{-2}$ and $k^{-1/2}$. We consider a smooth log-concave source on $\mathbb{R}^d$ satisfying an integrability condition (Gaussians included) and a finitely supported target, and determine the exact asymptotic behaviour of the error: $k^{3/2}$ times the squared 2-Wasserstein distance between the expected batch plan and the optimal plan converges to $4\Lambda/(3\sqrt{\pi})$, where $\Lambda$ is an explicit functional of the Laguerre cells of the optimal plan, the source density on their faces, and the covariance of the batch dual weights. The dimension enters only through $\Lambda$.
    
[^331]: FlowSplat：基于归一化流的稀疏视图重建全局高斯分配

    FlowSplat: Global Gaussian Allocation for Sparse-View Reconstruction Using Normalizing Flows

    [https://arxiv.org/abs/2611.41893](https://arxiv.org/abs/2611.41893)

    提出FlowSplat，利用归一化流建模以场景为条件的3D空间连续分布，仅凭渲染损失端到端训练（无需3D监督），为稀疏视图前馈重建实现全局高斯基元分配。

    

    高斯泼溅已成为一种被广泛采用的3D场景表示方法，兼具高视觉保真度与快速渲染的优势。尽管对基元的局部外观进行优化相对直接，但在整个场景中分配一组有限的基元是一个具有挑战性的全局优化问题。逐场景优化技术通常通过初始化、致密化和剪枝等启发式方法来解决这一问题。而在前馈重建中，这些启发式方法难以应用，基元分配往往依赖于像素对齐的预测，或使用具有固定预算的学习查询解码器。我们提出了FlowSplat，一个前馈场景重建模型，它通过建模以场景为条件的、定义在3D空间上的连续分布来学习预测全局基元分配。我们使用归一化流来表示该分布，仅通过渲染损失进行端到端训练，而无需直接的3D监督。

    arXiv:2611.41893v1 Announce Type: cross  Abstract: Gaussian Splatting has become a widely adopted 3D scene representation, combining high visual fidelity with fast rendering. Although the local appearance of primitives is relatively straightforward to optimize, allocating a finite set of primitives across an entire scene is a challenging global optimization problem. Per-scene optimization techniques typically address this through heuristics for initialization, densification, and pruning. In feed-forward reconstruction, where these heuristics are difficult to apply, primitive allocation often relies on pixel-aligned prediction or decoders with learned queries that have fixed budgets. We introduce FlowSplat, a feed-forward scene reconstruction model that learns to predict a global primitive allocation by modeling a scene-conditioned continuous distribution over 3D space. We represent this distribution using normalizing flows, trained end-to-end from rendering losses without direct 3D sup
    
[^332]: 非对称激活导致预激活持续下沉：MLP与CNN中可塑性丧失的一种机制及kunekune激活函数

    Asymmetric Activations Keep Sinking Preactivations: A Mechanism of Plasticity Loss in MLPs and CNNs, with the kunekune Activation

    [https://arxiv.org/abs/2611.40882](https://arxiv.org/abs/2611.40882)

    该论文提出了一个统一机制，解释持续学习中的可塑性丧失：任务切换产生的梯度经由输入均值、偏置和上游信号路径使预激活均值在非对称激活下持续下沉为负值，导致激活导数消失与单元线性化，并提出kunekune激活函数来缓解这一问题。

    

    持续学习中的三个已知现象（预激活的负向偏移、激活导数的衰减以及单元的线性化）被一个统一的机制联系在一起。每当学习一个任务时，读出层会与当前任务对齐，而在下一次任务切换时，这种对齐会产生一个降低预激活均值的梯度。该梯度由输入均值、偏置以及随学习而移动的上游信号这三条路径传递；在非对称激活下，均值会深深偏移至负值，而预激活尺度的增长会加剧下沉深度。偏移为负的单元会失去其激活导数，从而减慢对新任务的适应。第一阶段通过推导和观察得到证明；第2至4阶段则通过在不带归一化层的MLP和CNN上进行干预实验加以验证。在随机标签序列上，阻断这些路径能够保持适应能力；限制预激活尺度能够保持ELU MLP的……

    arXiv:2611.40882v1 Announce Type: new  Abstract: Three phenomena known in continual learning (the negative shift of preactivations, the decline of activation derivatives, and the linearization of units) are connected by a single mechanism. Each time a task is learned, the readout aligns with the current task, and at the next switch this alignment produces a gradient that lowers the mean of the preactivation. This gradient is carried by the paths of the input mean, the bias, and the upstream that moves with learning; with asymmetric activations the mean shifts deep into negative values, and growth of the preactivation scale increases the depth. Units that have shifted negative lose their activation derivative, and adaptation to new tasks slows. The first stage is shown by derivation and observation; stages 2-4 are tested by interventions in MLPs and CNNs without normalization layers. On random-label sequences, blocking the paths preserved adaptation; capping the scale kept the ELU MLP f
    
[^333]: 显式授权范围提升编码智能体中基于LLM的权限检查

    Explicit authorization scope improves LLM-based permission checking in coding agents

    [https://arxiv.org/abs/2611.39420](https://arxiv.org/abs/2611.39420)

    研究发现编码智能体中基于自然语言请求的权限检查会错误批准54%–93%的超范围操作且无法靠更强模型或更多上下文弥补，而显式指定授权范围能显著改善基于LLM的权限检查效果。

    

    编码智能体使用自动模式将部分审批决策委托给权限检查器，从而减少用户反复确认的需要。权限检查器根据用户请求和上下文判断操作是否获得授权。然而，自然语言请求往往无法完整指定授权范围。我们在DevOps和提示注入基准上评估了三个广泛使用的编码智能体（Claude Code、Codex和Qwen Code），记录其整个任务执行过程中的操作及相应的审批决策。随后，我们对记录的操作进行重新评估，以分别衡量模型能力、可用信息和显式授权规则对审批决策的影响。结果表明，在原始用户请求下，三个权限检查器错误批准了54%–93%的超范围操作，且无论是更强的模型还是额外的上下文，都不能持续降低这些漏判率。进一步的分……（摘要原文在此处截断）

    arXiv:2611.39420v1 Announce Type: new  Abstract: Coding agents use auto mode to delegate some approval decisions to permission checkers, reducing the need for repeated user confirmation. Permission checkers determine whether actions are authorized based on user requests and context. However, natural language requests often do not fully specify the scope of authorization. We evaluate three widely used coding agents (Claude Code, Codex, and Qwen Code) on DevOps and prompt injection benchmarks, recording their actions and the corresponding approval decisions throughout task execution. We then re-evaluate the recorded actions to separately assess the effects of model capability, available information, and explicit authorization rules on approval decisions. The results show that, under the original user requests, the three permission checkers incorrectly approve 54%-93% of out-of-scope actions. Neither stronger models nor additional context consistently reduces these miss rates. Further ana
    
[^334]: 对象流机器学习：面向自主实验室的操作级代理建模

    Object-Flow Machine Learning: Operation-Level Surrogate Modeling for Self-Driving Laboratories

    [https://arxiv.org/abs/2611.36987](https://arxiv.org/abs/2611.36987)

    提出对象流机器学习（OFML）框架，将实验协议表示为以操作为节点的有向无环图，通过跨协议共享操作级模块，实现无需中间输出观测即可预测新协议结果的操作级代理建模。

    

    自主实验室会随着研究进展而改变其实验协议，因此代理模型必须能够根据早期协议的测量结果来预测新协议的结果。实验协议通常共享一些共同的操作，而且许多实验只能产生终端测量值。传统的代理模型将每个协议视为一个独立的函数，因此无法在操作层面复用知识。此外，现有的利用过程结构的代理模型依赖于对中间输出的观测。我们提出了对象流机器学习（OFML），这是一个在操作层面跨协议共享模块的代理模型框架。OFML将每个协议表示为一个以操作为节点的类型化有向无环图，并沿着该图组合各模块来预测协议的结果。每种操作类型对应一个模块，因此包含相同操作类型的协议

    arXiv:2611.36987v1 Announce Type: new  Abstract: Self-driving laboratories change their experimental protocols as research progresses. A surrogate model must then predict the outcomes of a new protocol from the measurements of earlier protocols. Experimental protocols usually share common operations, and many experiments yield only terminal measurements. Conventional surrogate models treat each protocol as a separate function, so they cannot reuse knowledge at the operation level. In addition, existing surrogate models that use the structure of a process rely on observations of intermediate outputs. We propose Object-Flow Machine Learning (OFML), a framework for operation-level surrogate models that share modules across protocols. OFML represents each protocol as a typed directed acyclic graph whose nodes are operations. OFML composes the modules along the graph to predict the outcomes of a protocol. Each operation type has one module, so protocols that contain the same operation type 
    
[^335]: G-Skill：面向智能体强化学习的图基础技能演化框架

    G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2611.36935](https://arxiv.org/abs/2611.36935)

    提出G-Skill框架，将智能体积累的经验表示为持久的任务特定状态转移图，无需额外语言模型生成即可从图结构中提取双粒度的任务技能与步骤技能，并通过新增回合持续就地演化精炼技能。

    

    为大型语言模型智能体配备可复用的技能，能够提升智能体强化学习中的探索能力与泛化能力。然而，现有的技能学习方法通常通过高成本的语言模型生成将轨迹提炼为孤立的技能，并且技能库只能通过整体添加或删除技能来更新，导致跨轨迹的经验未被充分利用，局部缺陷也难以修正。我们提出G-Skill，一种以图为基础的技能演化框架，它将积累的经验表示为持久的、任务特定的状态转移图，而非独立的技能。通过图基础技能构建（Graph-Grounded Skill Construction），G-Skill利用跨回合共享的状态，从图结构中推导出双粒度的任务技能（Task Skills）和步骤技能（Step Skills），而无需额外的语言模型生成。通过技能演化（Skill Evolution），新的回合会不断扩展每个图，使任务级流程和状态级行动经验得以持续就地精炼。

    arXiv:2611.36935v1 Announce Type: new  Abstract: Equipping large language model agents with reusable skills improves exploration and generalization in agentic reinforcement learning. However, existing skill-learning methods typically distill trajectories into isolated skills via costly language-model generation and update the bank only by adding or removing whole skills, leaving cross-trajectory experience underutilized and local flaws hard to revise. We propose G-Skill, a graph-grounded skill evolution framework that represents accumulated experience as persistent task-specific state-transition graphs rather than standalone skills. Through Graph-Grounded Skill Construction, G-Skill exploits shared states across rollouts to derive dual-granularity Task Skills and Step Skills from graph structure without additional language-model generation. Through Skill Evolution, new rollouts expand each graph so task-level procedures and state-level action experience are continually refined in place
    
[^336]: 基于无模型自归一化策略优化的对抗性MDP遗憾界改进

    Improved Regret in Adversarial MDPs via Model-Free Self-Normalized Policy Optimization

    [https://arxiv.org/abs/2611.36067](https://arxiv.org/abs/2611.36067)

    本文提出SN-PO——一种更简单的无模型自归一化策略优化算法，在表格型对抗MDP中以 $O(SA)$ 内存实现 $\widetilde O(H^{7/4}\sqrt{SAK})$ 的遗憾界，改进了此前结果的时域依赖并去除了附加项，同时在聚合反馈下首次实现了 $\sqrt S$ 依赖的遗憾界。

    

    我们研究具有未知转移和赌博机反馈的回合制对抗马尔可夫决策过程（AMDP）。对于具有 $S$ 个状态、$A$ 个动作、时域长度 $H$ 和 $K$ 个回合的表格型AMDP，具有最优 $\sqrt S$ 依赖性的遗憾界直到最近才由一个使用转移置信集的算法获得。我们提出了SN-PO，一种更简单、无模型且具有更好界的算法。每个状态在一组回合块上保持其动作分布固定，该块长度与其被访问频率成反比，随后将其累积回报除以所获得的访问次数。SN-PO以高概率取得 $\widetilde O(H^{7/4}\sqrt{SAK})$ 的遗憾界，在时域依赖上改进了此前的 $\widetilde O(H^{5/2}\sqrt{SAK}+H^4S^2A)$ 并去除了附加项，同时仅需 $O(SA)$ 内存和每回合 $O(HA)$ 的摊销运行时间。此外，SN-PO首次在聚合反馈下给出了具有 $\sqrt S$ 依赖性的遗憾界。

    arXiv:2611.36067v1 Announce Type: new  Abstract: We study episodic adversarial Markov decision processes (AMDPs) with unknown transitions and bandit feedback. For tabular AMDPs with $S$ states, $A$ actions, horizon $H$ and $K$ episodes, a regret bound with the optimal $\sqrt S$ dependence was obtained only very recently, by an algorithm that uses transition confidence sets. We introduce SN-PO, a simpler, model-free algorithm with better bounds. Each state keeps its action distribution fixed over a block of episodes whose length is inversely proportional to its visitation frequency, and then divides its accumulated returns by the number of visits it received. SN-PO has regret $\widetilde O(H^{7/4}\sqrt{SAK})$ with high probability, improving the previous $\widetilde O(H^{5/2}\sqrt{SAK}+H^4S^2A)$ in the horizon and removing the additive term, with $O(SA)$ memory and $O(HA)$ amortized runtime per episode. SN-PO also gives the first bound with $\sqrt S$ dependence under aggregate feedback 
    
[^337]: 部分观测结果下分布处理效应的高效推断

    Efficient Inference for Distributional Treatment Effects with Partially Observed Outcomes

    [https://arxiv.org/abs/2611.35570](https://arxiv.org/abs/2611.35570)

    该论文针对替代结果完全可观测但主要结果仅有子样本可观测的场景，提出了一种结合替代信息的交叉拟合估计量，实现了分布处理效应的高效半参数推断，并给出高斯过程极限、均匀置信带与半参数效率界。

    

    我们研究当替代结果被完全观测、而主要结果仅在子样本中被观测时的分布处理效应。这一场景自然出现在模型或智能体评估中：自动评判器使得对每个高维响应进行评分的成本很低，而人工评分通常仅对小子样本可用。当评估分数为离散或有序时，累积分布函数（CDF）之间的差异可直接衡量每个评分切点处低质量输出概率的变化。基于预测驱动推断和借助替代信息的处理效应估计方法，我们开发了一种交叉拟合估计量，它结合了使用与不使用替代信息的条件CDF。我们建立了高斯过程极限以及覆盖各结果阈值的均匀置信带，识别了半参数效率界，并刻画了相对于（忽略替代信息的）估计量的方差增益。

    arXiv:2611.35570v1 Announce Type: cross  Abstract: We study the distributional treatment effect when a surrogate outcome is fully observed, but the primary outcome is observed only for a subsample. This setting arises naturally in model or agent evaluation, where automated judges make it inexpensive to score every high-dimensional response while human ratings are often available for only a small subsample. When evaluation scores are discrete or ordinal, a difference between cumulative distribution functions (CDFs) directly measures changes in the probability of low-quality outputs at each rating cutpoint. Building on prediction-powered inference and surrogate-assisted treatment-effect estimation, we develop a cross-fitted estimator that combines conditional CDFs with and without surrogate information. We establish a Gaussian-process limit and uniform confidence bands over outcome thresholds, identify the semiparametric efficiency bound, and characterize variance gains over estimators t
    
[^338]: 图像生成能否帮助视觉推理？一项实证研究

    Can image generation help visual reasoning? An empirical study

    [https://arxiv.org/abs/2611.34935](https://arxiv.org/abs/2611.34935)

    这项实证研究发现，通过生成辅助图像来帮助视觉推理在大多数情况下反而会降低性能——在13组视觉语言模型与生成器的配对实验中平均准确率下降3.7个百分点，十个任务中九个出现下降——挑战了“多模态模型可以用图像思考”的假设。

    

    语言模型用词语思考，那么多模态模型是否可能用图像思考？我们测试了生成辅助图像能否改善视觉问答的表现。模型首先描述它所需要的辅助图像，然后结合原始图像和生成图像一起回答问题。在13组视觉语言模型与生成器的配对实验中，图像生成使平均准确率下降了3.7个百分点，十个任务中有九个出现下降。两个统一模型BAGEL和Janus-Pro-7B各自在八个任务上损失了准确率。在VSTAR数据集上，在相同的规划提示下额外加入一张生成图像会使准确率降低10.47个百分点。重复的图像编辑在不同任务上产生了不同结果：ChartQAPro和MathVista始终低于无生成基线，而ERQA在十次编辑后提升了三个百分点。

    arXiv:2611.34935v1 Announce Type: cross  Abstract: Language models think in words; then multimodal models might think in images. We test whether a generated helper improves the answer to a visual question. A model describes the helper it needs and then answers using the original and generated images together. Across 13 vision-language model and generator pairs, generation lowers mean accuracy by 3.7 percentage points, with declines on nine of ten tasks. Two unified models, BAGEL and Janus-Pro-7B, each lose accuracy on eight tasks. On VSTAR, adding a generated image to the same planning hint lowers accuracy by 10.47 points. Repeated image edits yield different outcomes across tasks. ChartQAPro and MathVista stay below their no-generation baselines, while ERQA gains three points after ten edits.
    
[^339]: 自适应纵向数据下的在线V学习

    Online V-Learning with Adaptive Longitudinal Data

    [https://arxiv.org/abs/2611.32947](https://arxiv.org/abs/2611.32947)

    本文针对移动健康中策略在线批量更新所导致的自适应收集、患者轨迹相依的数据，在可变确定性批次大小设定下建立了V学习的统计理论并证明了一致性。

    

    用于估计最优动态治疗方案的强化学习方法正日益应用于移动健康领域，在这类场景中治疗决策需要持续不断地做出。Luckett等人（2020）提出了V学习，该方法可从离线轨迹中估计最优策略。在实际应用中，移动健康策略是在线更新的。批量更新——即在每个新数据块到达后重新估计策略——是介于离线学习与每次观测后更新之间的一种可行折中方案。然而，由于每个批次的处理策略是基于早期批次中跨患者汇集的数据估计得到的，由此产生的数据是自适应收集的，且患者轨迹之间相互依赖，这一情形是现有离线理论未能涵盖的。我们在批次大小可变且为确定性的设定下，为V学习建立了统计理论。对于每个固定批次，随着患者数量的增长，我们证明了估计量的一致性（原文摘要在此处截断）。

    arXiv:2611.32947v1 Announce Type: cross  Abstract: Reinforcement learning methods for estimating optimal dynamic treatment regimes are increasingly applied in mobile health (mHealth), where treatment decisions are made continually. Luckett et al. (2020) proposed V-learning, which estimates an optimal policy from offline trajectories. In practice, mHealth policies are updated online. Batch updating, in which the policy is re-estimated after each block of new data, is a tractable middle ground between offline learning and updating after every observation. However, because each batch's treatment policy is estimated from data pooled across patients in earlier batches, the resulting data are adaptively collected and patient trajectories are dependent, a setting that offline theory does not address. We develop statistical theory for V-learning in this setting with varying, deterministic batch sizes. For each fixed batch, as the number of patients grows, we establish uniform consistency of th
    
[^340]: 从单代生成校准预测递归生成训练中的稀有模式坍缩

    Predicting Rare-Mode Collapse in Recursive Generative Training from Single-Generation Calibration

    [https://arxiv.org/abs/2611.30897](https://arxiv.org/abs/2611.30897)

    该论文提出一种解耦框架，仅凭单代生成的条件校准即可闭式预测递归生成训练中稀有模式的多代坍缩概率与运行风险边界，从而避免了代价高昂的多代穷举模拟。

    

    递归生成训练可能在稀有区域保持样本数量，同时在暗中侵蚀其特征核心。若要通过穷举多代生成链来刻画这种有限时域坍缩在不同真实数据配额、稀有流行度和反馈扰动下的表现，计算代价高得令人望而却步。我们开发了一个解耦框架，仅凭独立的单代条件拟合即可预测多代坍缩概率并定位运行风险边界。通过将精确的三源多项式计数定律与单代响应库相结合，能够以闭式形式传播计数边际分布，并辅以明确的校准误差界和边界分辨率界。对于加性高斯扰动，我们进一步证明：等方差的全行策略与稀疏策略会在某个唯一的超平面距离处反转其穿越边界的先后顺序。在一个包含2,178个设置规模的计数基准测试中，精确传播显著降低了风险平均绝对误差（MAE）……

    arXiv:2611.30897v1 Announce Type: cross  Abstract: Recursive generative training can preserve sample counts in a rare region while silently eroding its characteristic core. Mapping this finite-horizon collapse across real-data quotas, rare prevalences, and feedback perturbations via exhaustive multi-generation chains is computationally prohibitive. We develop a decoupled framework that forecasts multi-generation collapse probabilities and locates operating risk boundaries from independent single-generation conditional fits alone. Pairing an exact three-source multinomial count law with single-generation response banks propagates count marginals in closed form, backed by explicit calibration-error and boundary-resolution bounds. For additive Gaussian perturbations, we further prove that equal-variance all-row and sparse policies reverse their boundary-crossing order at a unique hyperplane distance. Across a 2,178-setting count benchmark, exact propagation cuts risk mean absolute error (
    
[^341]: 视频即权重：将视频一次性编译为参数记忆与令牌记忆

    Video-as-Weights: Compiling a Video Once into Parametric and Token Memory

    [https://arxiv.org/abs/2611.28221](https://arxiv.org/abs/2611.28221)

    提出Video-as-Weights方法，无需预先知道问题即可将视频一次性编译为冻结解释器VLM的LoRA权重与前缀令牌记忆，既大幅节省显存，又能通过大模型向小模型的知识迁移提升小模型的视频理解能力。

    

    视觉语言模型（VLM）将视频表示为数千个视觉令牌，形成一个随视频长度增长而不断膨胀的键值缓存。与此同时，能够在有限硬件上运行的小型VLM对视频的理解能力远逊于大型模型。现有的压缩方法将视觉令牌缩短为简短的提示以节省内存，但小模型仍然通过固定权重来处理这些内容，无法弥合这一能力差距。为同时应对这两个挑战，我们提出了Video-as-Weights（VaW），它可以在不查看任何问题的情况下，将视频一次性编译到冻结的解释器VLM的参数与令牌记忆中。具体而言，一个编译器VLM观看视频，由一个单一的权重解码器从编译器的每一层联合生成解释器的LoRA权重和可选的前缀令牌，从而同时支持同模型编译以及跨模型规模与深度的强到弱迁移。在六个视频问答基准上，一个0.8B的int（摘要原文在此处截断）

    arXiv:2611.28221v1 Announce Type: cross  Abstract: Vision-language models (VLMs) represent videos as thousands of visual tokens, creating a large key-value cache whose memory grows with video length. At the same time, small VLMs that fit on limited hardware understand video far worse than large models. Existing compression methods shorten visual tokens into a brief prompt to save memory, yet the small model still processes them through fixed weights and cannot close this capability gap.   To address both challenges, we introduce Video-as-Weights (VaW), which compiles a video once without seeing any question into the parametric and token memory of a frozen interpreter VLM. Specifically, a compiler VLM watches the video, and a single weight decoder jointly generates the interpreter's LoRA weights and optional prefix tokens from every compiler layer, enabling both same-model compilation and strong-to-weak transfer across model sizes and depths.   Across six video QA benchmarks, a 0.8B int
    
[^342]: JevRisk：基于语言决策模型的零样本金融风险评估

    JevRisk: Zero-Shot Financial Risk Assessment with a Language Decision Model

    [https://arxiv.org/abs/2611.26999](https://arxiv.org/abs/2611.26999)

    JevRisk提出了一个基于语言决策模型的零样本金融风险评估系统，通过遵循金融监管指南用代码计算精确风险指标，摆脱了对人工标签的依赖，并能在不同客户和风险类型间泛化。

    

    银行必须结合客户画像来解读金融活动，从而监控每位客户的金融风险，例如洗钱和信用违约。现有的银行风险监控系统大多基于专家设计的风险指标，这些指标对每位客户应用预定义的阈值，无法适应客户的个人情况。监督式模型可以从有标签的客户中识别风险模式，但每个标签通常需要专家审查或数月的还款历史，既缓慢又成本高昂。因此，金融风险评估需要一个零样本决策系统，以最大限度地减少对标签的依赖，并在不同客户和风险类型之间实现泛化。为此，我们提出了JevRisk，一个基于语言决策模型的零样本金融风险评估系统。JevRisk分两步工作：首先，遵循金融领域的监管指南，JevRisk用代码计算精确的风险指标……

    arXiv:2611.26999v1 Announce Type: cross  Abstract: Banks must monitor every customer's financial risk, such as money laundering and credit default, by interpreting financial activity in the context of the customer's profile. Existing risk monitoring systems of banks are mostly based on expert-designed risk indicators, which apply predefined thresholds to every customer and cannot adapt to their personal situations. Supervised models recognise risk patterns from labelled customers, but each label often needs an expert's review or months of repayment history, which is slow and costly. Financial risk assessment therefore calls for a zero-shot decision system that minimises the need for labels and generalises across customers and risk types. To this end, we present JevRisk, a system for zero-shot financial risk assessment with a language decision model. JevRisk works in two steps. First, following regulatory guidelines in the finance domain, JevRisk computes exact risk indicators with code
    
[^343]: 通过蒸馏神谕教师实现主动特征获取

    Active Feature Acquisition by Distilling an Oracle Teacher

    [https://arxiv.org/abs/2611.26598](https://arxiv.org/abs/2611.26598)

    该论文提出OracleImitator，首次显式构建了一个按候选特征对下游预测器误差影响进行排序的神谕教师，并通过软目标模仿将这一排序蒸馏为可部署的主动特征获取策略，在多模态医疗诊断和AFABench基准上于整个预算范围内匹配或超越现有方法，恢复约90%的可达准确率增益。

    

    获取一个实例的每一个特征往往代价高昂：一次测量可能带来金钱成本、时间延迟或隐私代价。主动特征获取通过学习一个策略来解决这一问题，该策略在预算约束下针对每个实例决定获取哪些特征。现有的AFA方法通过优化一个自行构建的效用目标来训练该策略，而不是蒸馏一个显式的教师。我们显式地构建了这个教师。在训练阶段，标签和未观测的特征值是可获得的，二者共同以闭式形式确定了这个教师：一个神谕，它根据每个候选特征对下游预测器误差的影响来对其进行排序。OracleImitator通过软目标模仿将这一排序蒸馏为一个可部署的策略。在多模态医疗诊断和AFABench基准上，OracleImitator在整个预算范围内匹配或超越了现有AFA方法，恢复了90%的可达准确率增益……

    arXiv:2611.26598v1 Announce Type: cross  Abstract: Acquiring every feature of an instance is often costly: a measurement can carry a monetary price, a time delay, or a privacy cost. Active Feature Acquisition (AFA) addresses this by learning a policy that decides, per instance, which features to acquire under a budget. Existing AFA methods train this policy by optimizing a self-constructed utility target rather than distilling an explicit teacher. We construct this teacher explicitly. At training time the label and the unobserved feature values are available, and together they determine the teacher in closed form: an oracle that ranks every candidate by its effect on the downstream predictor's error. OracleImitator distills this ranking into a deployable policy by soft-target imitation. Across multimodal medical diagnosis and the AFABench benchmark, OracleImitator matches or outperforms existing AFA methods across the budget range, recovering 90% of the attainable accuracy gain at unde
    
[^344]: 逆转文本并非逆转路径：一个缺乏零点的固定文本度量，以及一个恒为零的组装顺序比较

    Reversing the text is not reversing the path: a fixed-text measure without a zero, and an assembly-order comparison that vanishes identically

    [https://arxiv.org/abs/2611.23049](https://arxiv.org/abs/2611.23049)

    该论文指出单篇固定文本上的逆转比较度量（拟“熵产生”）缺乏由定理保证的零点，并利用在全部 n! 种句子排列下评分所得到的精确反对称性 Δ(π) = −Δ(π∘rev) 为其赋予零点，证明基于文本逆转的组装顺序比较恒为零，进而以作者排布的无量纲有界中位秩作为文本组织程度的替代度量。

    

    对于轨迹系综而言，涨落定理赋予了熵产生以意义和零点。最近，同一个表达式被应用于单个固定文本，即 Δ = [log P(x) − log P(x̃)]/L，其中 x̃ 是顺序颠倒后的文本，并被解读为一种区分因果有序散文与任意排序散文的熵产生。然而，单个文本既不是分布也不是动力学，且所讨论的文本是由其他模型生成的。没有任何定理能确定固定文本量的零点位于何处：表达式可以从系综搬过来，但其零点却不能。我们通过一个精确的反对称性为其提供一个零点：在全部 n! 种排列顺序下对文本的 n 个句子进行评分时，逆转操作将排列 π 映为 π∘rev，这是一个保测度的对合变换，因此恒有 Δ(π) = −Δ(π∘rev)，且对于任何评分方法，数值都以零为中心。于是，作者排布的中位秩是无量纲的、有界的，且为 0.50。

    arXiv:2611.23049v1 Announce Type: cross  Abstract: For an ensemble of trajectories the fluctuation theorems give the entropy production its meaning and zero. The same expression has recently been evaluated on one fixed text, $\Delta = [\log P(x) - \log P(\tilde x)]/L$ with $\tilde x$ the text in reversed order, read as an entropy production separating causally from arbitrarily ordered prose. A single text is neither a distribution nor a dynamics, and the texts at issue were produced by other models. No theorem fixes where the zero of a fixed-text quantity lies: the expression carries over from an ensemble, its zero does not.   We supply a zero from an exact antisymmetry. Scoring a text's $n$ sentences in all $n!$ orders, reversal carries $\pi$ to $\pi \circ \mathrm{rev}$, a measure-preserving involution, so $\Delta(\pi) = -\Delta(\pi \circ \mathrm{rev})$ identically and the values are centred at zero for any score. The authored arrangement's midrank is then unitless, bounded, and 0.50 
    
[^345]: SADL：关于表征坍缩的供需几何学

    SADL: On the Demand-Supply Geometry of Representation Collapse

    [https://arxiv.org/abs/2611.21596](https://arxiv.org/abs/2611.21596)

    该论文揭示了JEPA中表征坍缩的供需机制——投影器移除共享成分后导致编码器供给的表征差异不足，并提出SADL方法仅在供给不足时直接约束编码器，无需额外网络或参数即可防止坍缩。

    

    在联合嵌入预测架构中，对投影器输出的良好约束本身并不能阻止表征坍缩。我们发现，从初始化开始，编码器的表征就被不同输入所共享的一个成分所主导。带批归一化的投影器会移除该成分，因此投影器之后的正则化无法纠正这一问题，表征之间的差异会不断缩小直至坍缩。我们提出SADL（供需损失），它在保持原始训练目标的同时，在需要时直接约束编码器。SADL将投影器输出所需求的表征差异与编码器能够保留并传递给投影器的差异进行比较，仅当供给不足以满足需求时，才对编码器施加约束。该方法可以与不同的需求正则化器配合使用，并且不引入辅助网络、额外的可训练参数或架构上的更改。

    arXiv:2611.21596v1 Announce Type: cross  Abstract: In Joint-Embedding Predictive Architectures (JEPAs), a well-constrained projector output does not by itself prevent representation collapse. We find that, from initialization, the encoder representation is dominated by a component shared by different inputs. A batch-normalized projector removes this component, so regularization after the projector cannot correct it, and the differences between representations shrink until they collapse. We propose SADL (Supply And Demand Loss), which keeps the original training objective and constrains the encoder directly when needed. SADL compares the representation differences that the projector output demands with the differences the encoder can retain and pass on to the projector, and adds a constraint on the encoder only when supply falls short of demand. It works with different Demand Regularizers and introduces no auxiliary networks, additional trainable parameters, or architectural changes. In
    
[^346]: 将遗忘与效用解耦：基于正交零空间投影的轻量级大语言模型遗忘

    Disentangling Forgetting from Utility: Lightweight LLM Unlearning via Orthogonal Null-Space Projection

    [https://arxiv.org/abs/2611.17864](https://arxiv.org/abs/2611.17864)

    UUE框架通过将参数更新投影到保留知识的正交左零空间并引入具有闭式解的凸无目标目标函数，实现了在不损害模型通用能力前提下的高效轻量级LLM知识遗忘。

    

    大语言模型（LLM）因保留私人或危险信息而带来重大安全风险，这迫切需要能够在不损害整体效用的情况下删除特定知识的遗忘技术。然而，主流的基于微调的遗忘方法难以实现这种平衡，由于模型参数中知识的纠缠特性，这些方法往往存在计算效率低下和效用意外下降的问题。为了将遗忘与效用解耦，我们提出了UUE，这是一个具有理论基础的框架，它将遗忘重新表述为可控的模型编辑。首先，UUE将参数更新投影到保留知识表示的正交左零空间中，严格确保编辑过程对模型的通用能力造成最小干扰。其次，与有目标的映射不同，我们引入了一个凸的无目标目标函数，该函数推导出闭式解析解……

    arXiv:2611.17864v1 Announce Type: new  Abstract: Large Language Models (LLMs) pose significant security risks by retaining private or hazardous information, creating an urgent need for unlearning techniques that excise specific knowledge without compromising general utility. However, prevailing fine-tuning-based unlearning methods struggle to achieve this balance, often suffering from computational inefficiency and unintended utility degradation due to the entangled nature of knowledge within model parameters. To disentangle forgetting from utility, we propose UUE, a theoretically grounded framework that reformulates unlearning as controllable model editing. First, UUE projects parameter updates into the orthogonal left null space of retained knowledge representations, strictly ensuring that the editing process causes minimal interference to the model's general capabilities. Second, distinct from targeted mapping, we introduce a convex untargeted objective that derives a closed-form an
    
[^347]: EgoX：基于具身梦境的第一人称视角跨具身操作

    EgoX: Egocentric Cross-Embodiment Manipulation with Embodiment Dreaming

    [https://arxiv.org/abs/2611.16728](https://arxiv.org/abs/2611.16728)

    EgoX提出了一种第一人称视角的跨具身学习框架，通过为每个观测和动作模态配置专用分词器与专家模块、共享Transformer主干，并借助仅在训练阶段使用的“具身梦境”未来状态预测目标，使通用操作策略能够有效利用人类、真实机器人和仿真智能体的异构演示数据。

    

    通用操作策略可以从人类、真实机器人和仿真智能体的互补经验中受益。然而，三者之间在形态结构、感知方式和控制接口上的差异，使得从它们组合的演示数据中进行有效学习变得困难。我们提出了EgoX，一个第一人称视角的跨具身学习框架，通过语义上相互对应的观测模态和动作模态来组织异构演示数据。EgoX在这一混合数据上预训练一个带具身梦境的模块化跨具身Transformer（MXT+），并在目标具身的演示数据上进行微调。在每个具身体内，MXT+为每个观测模态分配一个专用的分词器，为每个动作模态分配一个专用的专家，而Transformer主干则在所有具身之间共享。一个仅在训练阶段使用的具身梦境目标函数用于预测未来视觉状态和本体感觉状态的潜在表示，从而鼓励共享主干……（原文摘要在此处截断）

    arXiv:2611.16728v1 Announce Type: cross  Abstract: Generalist manipulation policies can benefit from the complementary experience of humans, real robots, and simulated agents. However, differences in morphology, sensing, and control interfaces make it difficult to learn effectively from their combined demonstrations. We introduce EgoX, an egocentric cross-embodiment learning framework that organizes heterogeneous demonstrations through semantically corresponding observation and action modalities. EgoX pretrains a Modularized Cross-Embodiment Transformer with Embodiment Dreaming (MXT+) on this mixture and fine-tunes it on target-embodiment demonstrations. Within each embodiment, MXT+ assigns a dedicated tokenizer to each observation modality and a dedicated expert to each action modality, with a Transformer trunk shared across embodiments. A training-only embodiment-dreaming objective predicts latent representations of future visual and proprioceptive states, encouraging the shared trun
    
[^348]: 非对称多模态学习：对齐冗余界与分解式JEPA

    Asymmetric Multimodal Learning: The Alignment Redundancy Bound and Decomposed JEPAs

    [https://arxiv.org/abs/2611.16639](https://arxiv.org/abs/2611.16639)

    论文证明跨模态对齐在信息不对称下至多保留冗余信息原子而破坏模态独有与协同信息结构，并提出分解式JEPA（D-JEPA），通过分解各模态潜在空间来保留全部四类信息原子。

    

    跨模态对齐是多模态表征学习的默认目标，但它建立在一个隐含假设之上：即两种模态大致是同一底层状态的对称视图。我们证明这一假设在真实多模态数据上并不成立，并且在信息不对称条件下，仅以对齐为目标在可证明意义上是有损的。我们通过部分信息分解（Partial Information Decomposition, PID）将这一失效形式化，证明跨模态对齐至多只能保留冗余信息原子，并摧毁非对称任务所依赖的模态独有信息和协同信息结构。我们给出了对齐信息瓶颈的精确PID分解，刻画了其失效区域，并推导出任何编码器目标若要保留全部四个信息原子所必须满足的充分条件。随后我们提出分解式JEPA（D-JEPA），通过分解每个模态的潜在空间来实现这一条件。

    arXiv:2611.16639v2 Announce Type: replace  Abstract: Cross-modal alignment is the default objective for multimodal representation learning, but it rests on an implicit assumption: that the two modalities are roughly symmetric views of the same underlying state. We show that this assumption fails on real multimodal data, and that alignment as a sole objective is provably lossy under informational asymmetry. We formalize the failure through Partial Information Decomposition, proving that cross-modal alignment retains at most the redundant information atom and annihilates the modality-unique and synergistic structure on which asymmetric tasks depend. We give the exact PID decomposition of the alignment information bottleneck, characterize its failure regime, and derive a sufficiency condition that any encoder objective must satisfy to preserve all four informational atoms. We then introduce Decomposed JEPA (D-JEPA), which realizes this condition by factorizing each modality's latent space
    
[^349]: 视觉-语言医学图像分割中标注派生提示所致范围泄漏的反事实分析

    Counterfactual Analysis of Extent Leakage from Annotation-Derived Prompts in Vision-Language Medical Image Segmentation

    [https://arxiv.org/abs/2611.13970](https://arxiv.org/abs/2611.13970)

    该论文通过反事实分析揭示了医学图像分割基准文本提示中的“范围泄漏”问题：标注派生提示包含从真值掩膜计算出的病灶大小、数量和位置信息，模型的性能提升主要依赖这种泄漏的范围信息，而非理解描述中的其他语义内容。

    

    文本引导的分割模型接收一张图像和一段关于病灶的简短文本描述，在公开基准数据集上，该描述能显著提升分割精度。然而，在结肠镜和乳腺超声数据集中，每条描述中的大小、数量和位置词语都是从随后用于评分预测结果的真值掩膜中计算得出的，而胸部X光的描述则由基准数据集的标注员撰写。我们测试了两个已发表模型从这些描述中究竟获取了什么信息。在结肠镜和胸部X光任务中，模型主要获取的是病灶的范围信息：仅保留大小词语或肺野区域短语，就能恢复相对空描述所带来提升的84%至98%，而移除这些信息则会损失52%至77%的提升；描述中的其余内容影响甚微，即使把息肉称作“石头”，分割效果也同样好。我们将这种现象称为“范围泄漏”。在乳腺超声任务中，近半数描述还包含诊断名称，这部分信息也贡献了一部分收益。在三个数据集上的重新训练表明，模型会从其（训练数据的标注方式中）习得这种习惯……（原文摘要在此处截断）

    arXiv:2611.13970v1 Announce Type: cross  Abstract: Text-guided segmentation models receive an image and a short caption about the lesion, and on public benchmarks the caption improves accuracy considerably. On colonoscopy and breast ultrasound, however, the size, count and location words of each caption were computed from the mask that later scores the prediction, and the chest X-ray captions were written by benchmark annotators. We tested what two published models take from them. On colonoscopy and chest X-ray, it is mostly the lesion's extent. Keeping only the size word or the lung-zone phrase recovers 84 to 98 percent of the improvement over an empty caption, and removing it loses 52 to 77 percent. The rest matters little, and a polyp called a rock is segmented just as well. We call this extent leakage. On breast ultrasound, nearly half the captions also name the diagnosis, which carries part of the benefit. Retraining on three datasets shows that models pick up this habit from thei
    
[^350]: 超越对数线性前沿：有限预算神经缩放定律的前渐近分析

    Beyond the Log-Linear Frontier: Pre-Asymptotic Analysis of Finite-Budget Neural Scaling Laws

    [https://arxiv.org/abs/2611.13534](https://arxiv.org/abs/2611.13534)

    本文通过 Mellin-Barnes 谱分析与 KKT 对偶理论刻画了有限预算下神经缩放定律偏离对数线性前沿的机制，提出了基于 Aitken 差分的良态闭式缩放定律估计方法，以及基于注水原理的多域数据最优采样策略。

    

    经典的神经缩放定律将超额风险建模为模型容量 $N$ 与数据集规模 $D$ 的可分离幂律。然而在有限预算下，经验学习曲线与计算最优分配会偏离这一对数线性前沿。本文分析了谱异质性与域异质性如何主导这些有限规模的偏离。在容量轴上，通过对协方差预解式进行 Mellin--Barnes 分析，得到了一个三项展开式，其中相互竞争的谱模式与正则化模式产生了有限尺度曲率和对数式过渡。由于在狭窄的试点网格上拟合多个幂律是病态问题，我们利用一阶 Aitken 差分消除损失下限，从而获得良态的闭式初始化器。在数据轴上，KKT 对偶性将 $K$ 域混合问题化归为标量注水问题，由此导出有限预算的瓶颈界、在线采样课程以及用于跨域迁移的单纯形 Hessian 度量。

    arXiv:2611.13534v1 Announce Type: new  Abstract: Classical neural scaling laws model excess risk as a separable power law in model capacity $N$ and dataset size $D$. At finite budgets, however, empirical learning curves and compute-optimal allocations depart from this log-linear frontier. This paper analyzes how spectral and domain heterogeneity govern these finite-scale departures. Along the capacity axis, Mellin--Barnes analysis of covariance resolvents yields a three-term expansion where competing spectral and regularization modes produce finite-scale curvature and logarithmic transitions. Because fitting multiple power laws on narrow pilot grids is ill-conditioned, we eliminate the loss floor via first-order Aitken differencing to obtain a well-conditioned closed-form initializer. Along the data axis, KKT duality reduces $K$-domain mixing to scalar water-filling, yielding finite-budget bottleneck bounds, an online sampling curriculum, and a simplex Hessian metric for cross-domain t
    
[^351]: 审计梯度，锚定策略：面向高效流动控制的基于模型的强化学习

    Audited Gradients, Anchored Policies: Model-Based Reinforcement Learning for Efficient Flow Control

    [https://arxiv.org/abs/2611.13203](https://arxiv.org/abs/2611.13203)

    提出一种“梯度审计”机制，在基于代理模型的流动控制策略优化中，依据预先固定的接受准则将代理模型的动作梯度与高保真求解器的有限差分估计进行比对验证，从而在大幅降低计算成本的同时避免代理模型梯度误差导致的策略失效。

    

    流动的反馈控制器设计成本高昂，因为每个候选控制器都必须使用高保真求解器进行评估。可微代理模型降低了这一成本，但也引入了一种预测误差无法检测到的失效模式。策略优化使用目标函数对动作的导数，我们称之为动作梯度，该梯度既可以通过代理模型计算，也可以通过高保真求解器计算。通过代理模型进行优化时只使用其动作梯度，而代理模型可能在紧随流动轨迹的同时错误估计这一导数。我们将代理模型的动作梯度与高保真求解器在留出状态上得到的中心有限差分估计进行比较，并在比较前预先固定接受准则，我们将这种比较称为审计。当代理模型通过审计时，再将代理动作梯度拟合到低维反馈律上……

    arXiv:2611.13203v1 Announce Type: new  Abstract: Feedback controllers for flows are expensive to design, since each candidate must be evaluated with a high-fidelity solver. Differentiable surrogates reduce that cost, but they also introduce a failure mode that prediction error cannot detect. Policy optimization uses the derivative of the objective with respect to the action, which we call the action gradient and which can be computed either through the surrogate or through the high-fidelity solver. Optimization through the surrogate uses only its action gradient, and a surrogate can follow the flow trajectory closely while misestimating this derivative. The surrogate action gradient is compared against a central finite-difference estimate from the high-fidelity solver on held-out states, under acceptance criteria fixed before the comparison, and we call that comparison an audit. A low-dimensional feedback law is then fitted to the surrogate action gradient when the surrogate passes the
    
[^352]: 合并之前先审计：来源溯源、探测与持续 LoRA 组合

    Audit Before You Merge: Provenance, Probing, and Continual LoRA Composition

    [https://arxiv.org/abs/2611.10684](https://arxiv.org/abs/2611.10684)

    该论文提出在合并公开 LoRA 适配器前必须进行来源审计（基础模型匹配与非平凡增量范数检查）和无泄漏探测协议，并证明朴素合并会造成显著性能下降，而任务算术可将性能维持在未合并基础模型的标准误差范围内。

    

    arXiv:2611.10684v2 公告类型：替换。摘要：对公开 LoRA 适配器进行事后合并是一条无需梯度的有吸引力的持续适应路径，但在该设置下对灾难性遗忘的可靠测量依赖于此前工作尚未解决的基础设施。我们将每次适配器合并视为持续学习设置中的一个顺序任务，将指令微调基础模型的能力视为任务 0，并在 Llama-3.1-8B-Instruct 上研究遗忘现象。公开适配器库中包含无法通过基本来源检查的模块：隐式的基础模型版本不匹配以及接近零的增量范数，将这些模块纳入会使测得的干扰膨胀约 10 个百分点。我们提出了一项双重检查审计（基础模型匹配、非平凡增量范数）和无泄漏探测协议，作为在该设置下开展任何遗忘研究的前提条件。在一个经过审计的 4 适配器集合上，朴素合并导致 GSM8K 下降 10.5 个百分点、HumanEval 下降 18.3 个百分点，而 lambda=0.5 的任务算术则与未合并的基础模型处于同一标准误差范围内。

    arXiv:2611.10684v2 Announce Type: replace  Abstract: Post-hoc merging of public LoRA adapters is an attractive gradient-free path to continual adaptation, but reliable measurement of catastrophic forgetting in this setting depends on infrastructure that prior work has not addressed. We treat each adapter merge as a sequential task in a continual-learning setting, with the instruction-tuned base model's capabilities as Task 0, and study forgetting on Llama-3.1-8B-Instruct. Public adapter hubs contain modules that fail basic provenance checks: silent base-version mismatches and near-zero delta norms whose inclusion inflates measured interference by ~10pp. We propose a two-check audit (base-model match, non-trivial delta norm) and a leakage-free probing protocol as preconditions for any forgetting study in this setting. On an audited 4-adapter set, naive merging causes -10.5pp on GSM8K and -18.3pp on HumanEval, while Task Arithmetic at lambda=0.5 sits within a standard error of the unmerg
    
[^353]: 从水文定律到流域模型：一个基于过程的模型在三大洲上达到与深度学习相当的精度

    From hydrological laws to catchment models: A process-based model matches deep-learning accuracy on three continents

    [https://arxiv.org/abs/2611.06382](https://arxiv.org/abs/2611.06382)

    该研究基于守恒、耗散和聚合三条水文定律构建简约流域模型CaRT，并通过AI代理辅助的假设驱动迭代细化得到CaRT+模型，在不使用日尺度神经网络的情况下于三大洲达到与深度学习相当的精度，证明物理定律约束的低维模型可以匹敌神经网络。

    

    Dooge曾提出水文在流域尺度上是否存在定律的问题。我们则要问：一个在物理定律约束下构建的低维系统，能否达到神经网络在相同输入下超越基于过程的模型的精度。三条定律约束着一个集总式流域模型：守恒定律使其成为一个由通量连接的储量网络；耗散定律确定了每个通量的符号；聚合定律决定了未解析的组成部分如何通过阈值分布上的有效定律和对强迫的记忆进入通量。这些定律允许多种细化方式。在此框架下的一个简约模型CaRT（每个流域11个参数），在AI代理辅助的循环中被逐步细化。每次细化都通过文献中的一个假设来解决观察到的模型缺陷。最终得到的CaRT+模型具有十四个状态变量、每个流域35个参数，且不包含任何日尺度神经网络。大多数细化源于对阈值的聚合或来自新的状态变量。

    arXiv:2611.06382v1 Announce Type: cross  Abstract: Dooge asked whether hydrology has laws at the catchment scale. We ask whether a low-dimensional system built under physical laws can match the accuracy of neural networks that outperform process-based models on the same inputs. Three laws constrain a lumped catchment model. Conservation makes it a flux-connected storage network, dissipation fixes the sign of every flux and aggregation determines how the unresolved composition enters the fluxes, through effective laws over threshold distributions and a memory of the forcing. These laws admit four kinds of refinement. A parsimonious model under them, CaRT (11 parameters per catchment), is refined in a loop assisted by AI agents. Each refinement addresses an observed deficit through a hypothesis from the literature. The result, CaRT+, has fourteen states, 35 parameters per catchment and no daily neural network. Most refinements follow from aggregation over thresholds or from variables tha
    
[^354]: 多层感知机中标签噪声记忆化的信息预算：统计复杂度追踪的是什么？

    An Information Budget for Label-Noise Memorization in Multilayer Perceptrons: What Does Statistical Complexity Track?

    [https://arxiv.org/abs/2611.04199](https://arxiv.org/abs/2611.04199)

    该论文提出基于信息分解的“信息预算”框架来量化多层感知机在标签噪声下记忆化噪声样本的比例与时机，并发现经过机会校正的记忆化度量能更可靠地刻画记忆化动态，而统计复杂度描述则提供了额外的表征维度。

    

    网络对一个含噪训练集究竟记住了多少内容？又是何时记住的？我们针对多层感知机研究这一问题，利用标准的信息恒等式将网络预测中的信息分解为信号、记忆化和异质性三个部分，并探究预测的统计复杂度（熵非平衡）描述能带来什么额外洞见。在89次MNIST实验中（包含十个预先设定的假设：其中五个获得支持，四个未获支持，一个在协议下不可检验），以及在280次实验的探索性扩展中（涉及Fashion-MNIST、成对翻转噪声和四种训练变体），我们得出四点结论。第一，记忆化比例M存在一个随机（机会）水平，使得在100%的损坏率以及40%的成对翻转噪声下，最早的记忆化时间出现在前两个训练轮次之内；经过机会校正的M在很大程度上消除了这一偏移。第二，归一化的记忆化项在构造上不存在机会水平，当……时可以等于1（原文摘要在此处截断）。

    arXiv:2611.04199v2 Announce Type: replace  Abstract: How much of a noisy training set has a network memorized, and when? We study this question for a multilayer perceptron, using standard information identities that decompose the information in its predictions into signal, memorization and heterogeneity terms, and ask what a statistical complexity (entropy-disequilibrium) description of the predictions adds. In 89 runs on MNIST with ten pre-specified hypotheses (five supported, four not supported, one not testable under the protocol), and in an exploratory extension of 280 runs (Fashion-MNIST, pair-flip noise and four training variants), four lessons emerge. First, the memorized fraction M has a chance level that placed its earliest memorization time within the first two epochs at a corruption rate of 100% and under pair-flip noise at 40%; a chance-corrected M largely removes this offset. Second, the normalized memorization term has no chance level by construction and can equal 1 when 
    
[^355]: 用于可解释和可控离散扩散的在线类别后验

    Online Class Posteriors for Interpretable and Controllable Discrete Diffusion

    [https://arxiv.org/abs/2611.03454](https://arxiv.org/abs/2611.03454)

    本文提出了一个在离散扩散中结合条件与无条件预测在线追踪类别条件后验的理论框架，该后验不仅动力学高度可解释，还可通过逻辑运算（与、或、非）实现对生成内容的精确控制。

    

    尽管离散扩散模型在各个模态（尤其是文本）上取得了近期突破，但其理解程度仍远不及连续扩散模型。我们借助连续扩散的工具，构建了一个理论框架，通过结合条件与无条件模型的预测，以在线方式追踪类别条件后验。在掩码语言建模中，该后验展现出高度可解释的动力学特性：与类别一致的词元会提升后验，而相互矛盾的词元则会抑制后验。我们还证明，该后验可用于离散扩散中的逻辑引导运算（与、或、非），这些运算能够对生成过程实现精确控制，例如避免生成特定类别。此外，我们讨论了无分类器引导在离散与连续设定下表述上的不匹配之处：离散模型混合的是数据分布，而连续模型混合的是边际分布。

    arXiv:2611.03454v2 Announce Type: replace  Abstract: Discrete diffusion models remain far less understood than their continuous counterparts, despite recent breakthroughs across modalities, most notably in text. Leveraging tools from continuous diffusion, we formulate a theoretical framework to track the class-conditional posterior in an online manner by combining conditional and unconditional model predictions. In masked language modeling, this posterior offers highly interpretable dynamics: tokens aligned with a class boost the posterior, while contradictory ones suppress it. We also show that the posterior can be used for logical guidance operations (AND, OR, NOT) in discrete diffusion. These operations enable precise control over generation, such as avoiding specific classes. In addition, we discuss a mismatch in the formulation of classifier-free guidance between discrete and continuous settings: discrete models mix the data distributions, while continuous models mix the marginals
    
[^356]: 剖析Grokking中的几何约束：模运算中依赖交互的加速

    Dissecting Geometric Constraints in Grokking: Interaction-Dependent Acceleration in Modular Arithmetic

    [https://arxiv.org/abs/2611.03156](https://arxiv.org/abs/2611.03156)

    该论文通过析因实验证明，将残差流投影到单位球面并对读出行进行规范化这一几何约束，能将Transformer在模加法任务上的grokking成功率从近乎为零提升至接近100%，并将收敛速度提升9到35倍。

    

    在没有权重衰减或傅里叶初始化的条件下训练单层Transformer解决模加法任务时，当我们将残差流投影到单位球面上并对读出层（readout）的行向量进行规范化后，20次运行中有19次超过了95%的留出集准确率。而在其他六种没有权重衰减的设置中，60次运行中无一成功越过泛化门槛。研究通过2^4析因实验设计考察了投影、读出行规范化、logit尺度和权重衰减这四个因素。在使用权重衰减的情况下，在三次双方都成功越门槛的匹配比较中，未投影的模型平均需要9到35倍的时间。在五个训练/测试划分上，完整的Sphere+Fourier配置在全部25次单层运行中均成功越过门槛，用时768±243个epoch，而基线模型在50,000个epoch内仅有25次运行中的4次成功。基线模型使用了数值修正的交叉熵损失，而Sphere+Fourier保留了原始损失。仅限制logit的取值范围并不能解释这一加速效果。在使用尺度为10的规范化读出行且无权重衰减时，仅有最终的规范化……（摘要原文在此处截断）

    arXiv:2611.03156v2 Announce Type: replace  Abstract: In one-layer transformers trained on modular addition without weight decay or Fourier initialization, 19 of 20 runs exceeded 95% held-out accuracy when we projected the residual stream onto the unit sphere and normalized the readout rows. Across the six other settings without decay, 0 of 60 runs crossed. The 2^4 factorial varied projection, readout normalization, logit scale, and weight decay. With weight decay, unprojected models took 9-35 times as long on average in the three matched comparisons where both models crossed. Across five train/test partitions, the full Sphere+Fourier configuration crossed in all 25 one-layer runs at 768 +/- 243 epochs, compared with 4 of 25 baseline runs within 50,000 epochs. The baseline used numerically corrected cross-entropy. Sphere+Fourier retained the original loss. Bounding logits alone did not explain the speedup. With normalized readout rows at scale 10 and no decay, final normalization alone 
    
[^357]: FACET：基于可行性自动机的MS/MS分子式完整枚举与无截断评分方法

    FACET: Feasibility-Automaton Complete Enumeration and Truncation-Free Scoring of Molecular Formulas from MS/MS

    [https://arxiv.org/abs/2611.01352](https://arxiv.org/abs/2611.01352)

    FACET通过可行性自动机完整枚举所有满足化学约束的候选分子式，将候选生成与排序选择解耦，从根本上避免了候选列表截断导致的正确分子式丢失问题。

    

    从串联质谱（MS/MS）谱图确定前体离子的中性分子式是鉴定未知小分子的第一步。现有方法在召回率（即正确分子式是否包含在候选列表中）与逐一深入检验每个候选的成本之间进行权衡。那些深入检验每个候选的方法必须首先缩短候选列表，而这正是导致正确分子式丢失的环节。端到端回归方法速度快，但既不能保证候选的有效性，也不能保证召回率。我们提出了FACET，它将“决定考虑哪些分子式”与“决定选择哪个分子式”这两个问题分离开来。一个可行性自动机逐个元素地构建分子式计数，并且恰好只接受符合前体质量、满足环与双键数（RDB）、化合价和奇偶性约束的分子式。当作为穷举搜索运行时，它枚举出完整的可行集合，因此每个候选都是化学上有效的，且召回率由化学约束决定而非依赖于候选列表的截断……

    arXiv:2611.01352v2 Announce Type: replace  Abstract: Determining the neutral molecular formula of a precursor ion from its tandem mass (MS/MS) spectrum is the first step in identifying an unknown small molecule. Existing methods trade recall, whether the correct formula is among the candidates, against the cost of examining each candidate. Methods that examine each candidate in depth must first shorten the list, and that is where the correct formula is lost. End-to-end regressors are fast but guarantee neither validity nor recall. We present FACET, which separates deciding which formulas to consider from deciding which one to choose. A feasibility automaton builds a formula one element count at a time and admits exactly the formulas that fit the precursor mass and satisfy the ring-and-double-bond, valence and parity constraints. Run as an exhaustive search, it enumerates the complete feasible set, so every candidate is valid and recall is fixed by the chemical constraints rather than b
    
[^358]: Jet-QSparse：利用4比特稀疏注意力加速智能体LLM推理

    Jet-QSparse: Accelerating Agentic LLM Inference with 4-Bit Sparse Attention

    [https://arxiv.org/abs/2611.01022](https://arxiv.org/abs/2611.01022)

    Jet-QSparse是一种免训练的4比特稀疏注意力方法，它将NVFP4紧凑缓存存储与Blackwell张量核心上的原生FP4查询-键计算相结合，在四个混合LLM上实现最高约1.94倍的解码加速，且在128块预算下未检测到精度损失。

    

    长程推理与智能体工作负载给KV缓存容量和解码注意力吞吐量带来巨大压力。我们提出Jet-QSparse，一种免训练方法，它将紧凑的NVFP4缓存存储与Blackwell张量核心上的原生FP4查询-键计算相结合。稠密扫描会对完整的键历史进行评分，并选出128个token的块用于稀疏的FP16值聚合与FP32累加，在生成输出的步骤中保持较高精度，同时实现连续的分块加载。校准的键中心化以及每个序列每层最多两个BF16页面用于处理量化误差；FP8预填充使用临时缓冲区，而持久缓存则直接从BF16激活值打包。在四个混合LLM上，每个KV头128块的预算在所评估的数学推理、编程和智能体基准测试中未检测到精度损失，尽管某些更小的预算会造成损失。使用64块预算时，Qwen3.8-27B实现了1.94倍的……（摘要原文在此处截断）

    arXiv:2611.01022v2 Announce Type: replace  Abstract: Long-horizon reasoning and agentic workloads strain KV-cache capacity and decode attention throughput. We present Jet-QSparse, a training-free method that combines compact NVFP4 cache storage with native FP4 query-key computation on Blackwell tensor cores. A dense scan scores the full key history and selects 128-token blocks for sparse FP16 value aggregation with FP32 accumulation, preserving higher precision in the output-forming step while enabling contiguous tile loads. Calibrated key centering and at most two BF16 pages per sequence and layer address quantization error; FP8 prefill uses a temporary arena while the persistent cache is packed directly from BF16 activations. Across four hybrid LLMs, a budget of 128 blocks per KV head shows no detected accuracy loss on the evaluated mathematical reasoning, coding, and agentic benchmarks, although some smaller budgets incur losses. With 64 blocks, Qwen3.8-27B achieves a $1.94\times$ e
    
[^359]: 基于优化的混合交通换道轨迹规划：嵌入输入凸神经网络

    Optimization-based lane-changing trajectory planning in mixed traffic with embedded input convex neural networks

    [https://arxiv.org/abs/2610.38939](https://arxiv.org/abs/2610.38939)

    该论文提出一种数据驱动的优化框架，将输入凸神经网络（ICRNN与FICNN）作为安全与横向舒适度的代理模型嵌入基于贝塞尔曲线的轨迹规划器，以解决混合交通中网联自动驾驶车辆的换道轨迹规划问题。

    

    摘要：换道（LC）机动是极具挑战性的车辆交互行为，对交通安全和效率有着重大影响。为混合交通中的网联自动驾驶车辆开发有效的换道策略，面临着周围车辆行为的不确定性以及在优化方案中嵌入真实预测模型所带来的计算负担等难题。为了在保持可求解性的同时捕捉这些复杂交互，本研究提出了一种数据驱动的优化框架，将用于安全和横向舒适度的神经网络（NN）代理模型嵌入基于贝塞尔曲线的轨迹规划器中。具体而言，换道过程中的安全代价通过一个代理模型来量化，该模型由编码规划轨迹的输入凸循环神经网络（ICRNN）、嵌入换道时长的完全输入凸神经网络（FICNN）以及部分输入凸神经网络构成……

    arXiv:2610.38939v2 Announce Type: replace-cross  Abstract: Lane-changing (LC) maneuvers are highly challenging vehicle interactions, with substantial implications for traffic safety and efficiency. Developing effective LC strategies for connected and automated vehicles in mixed traffic is complicated by the uncertainty associated with surrounding-vehicle behavior and the computational burden of embedding realistic prediction models within optimization schemes. To capture these complex interactions while retaining tractability, this study proposes a data-driven optimization framework that embeds neural network (NN) surrogates for safety and lateral comfort within a B\'ezier-curve-based trajectory planner. Specifically, the safety cost during the LC process is quantified via a surrogate composed of an input convex recurrent neural network (ICRNN) encoding the planned trajectory, a fully input convex neural network (FICNN) embedding the LC duration, and a partially input convex neural net
    
[^360]: 面向双曲输运图神经求解器的CFL感知边设计

    CFL-aware edge design for graph neural solvers of hyperbolic transport

    [https://arxiv.org/abs/2610.33769](https://arxiv.org/abs/2610.33769)

    该研究发现通过在图神经网络的边上引入显式的边局部CFL信号（涵盖方向、长度和波速等输运相互作用信息），能够显著提升GNN对双曲偏微分方程中激波和不连续现象的建模能力，即使在采用比训练时更大的时间步长时也能保持稳定。

    

    双曲偏微分方程（PDE）以有限速度沿特征线输运信息，常产生激波和不连续现象，这些在数值上难以捕捉。图神经网络（GNN）提供了可学习的更新规则，但仅靠邻居聚合并不能告诉GNN信息需要传播多远以及沿哪条边传播。因此，当GNN模型采用比训练时更大的时间步长时，激波前沿会变得模糊，振荡也会增长。在这项工作中，我们探讨将输运尺度显式表示为边局部的库朗-弗里德里希斯-列维（CFL）信号是否能增强GNN建模双曲PDE的能力。在保持架构固定的情况下，我们仅改变提供给每条边的信息，从原始边形式到通过方向、长度和波速逐步揭示边局部输运相互作用的形式。由于所有这些都是由相同的要素计算得出的……

    arXiv:2610.33769v1 Announce Type: cross  Abstract: Hyperbolic partial differential equations (PDEs) transport information at finite speed along characteristics, often producing shocks and discontinuities that are challenging to capture numerically. Graph neural networks (GNNs) offer learned update rules, but neighbor aggregation alone does not tell a GNN how far information must travel and along which edge. As a result, when a GNN model takes a time step larger than what was used in training, shock fronts smear and oscillations grow. In this work, we ask whether making the scale of transport explicit as an edge-local Courant-Friedrichs-Lewy (CFL) signal can enhance GNNs' ability to model hyperbolic PDEs. Holding the architecture fixed, we vary only the information given to each edge, from a raw edge form to forms that progressively expose the edge-local transport interaction through direction, length, and wave speed. Because all of these are computed from the same ingredients, what cha
    
[^361]: 基于局部稳定性样本选择的增广引导对抗训练

    Augmentation-Guided Adversarial Training via Local Stability-Based Sample Selection

    [https://arxiv.org/abs/2610.33331](https://arxiv.org/abs/2610.33331)

    提出了AGAT框架，利用轻量级的增广局部稳定性评分（ALS）识别邻域不稳定的样本进行选择性对抗训练，从而在降低计算成本的同时提升对抗鲁棒性。

    

    对抗训练仍然是对抗攻击最有效的防御方法之一，但其标准的基于PGD的训练计算成本高昂，因为需要为每个训练样本都生成对抗样本。选择性对抗训练通过仅对部分样本进行扰动来降低这一成本。然而，现有的选择性技术通常依赖于逐点的难度信号，如损失、熵、边际或梯度。我们证明这些逐点准则无法捕捉样本邻域中的局部不稳定性。受此启发，我们提出了增广引导对抗训练（AGAT），这是一种选择性对抗训练框架，利用数据增广引起的局部变化，为邻域不稳定的样本分配对抗训练。AGAT使用基于增广的局部稳定性（ALS）对样本进行排序，这是一种轻量级评分，用于衡量模型在输入与其增广版本之间logits的归一化变化。

    arXiv:2610.33331v1 Announce Type: new  Abstract: Adversarial training remains one of the most effective defenses against adversarial attacks, but its standard PGD-based training is computationally expensive because adversarial examples are generated for every training sample. Selective adversarial training reduces this cost by perturbing only a subset of samples. However, existing selective techniques typically rely on point-wise difficulty signals such as loss, entropy, margin, or gradients. We show that these point-wise criteria do not capture local instability in a sample's neighborhood. Motivated by this, we propose Augmentation-Guided Adversarial Training (AGAT), a selective adversarial training framework that uses augmentation-induced local variation to allocate samples with unstable neighborhoods for adversarial training. AGAT ranks samples using Augmentation-based Local Stability (ALS), a lightweight score that measures the normalized change in model logits between an input and
    
[^362]: Accordion：通过固定前缀层循环实现弹性深度推理

    Accordion: Elastic-Depth Inference via Fixed-Prefix Layer Looping

    [https://arxiv.org/abs/2610.32492](https://arxiv.org/abs/2610.32492)

    本文提出基于混合专家的模型Accordion，通过固定前缀层循环支持五种推理预算，并在预训练、监督微调和强化学习全流程中无需跨预算一致性目标即可在不同推理预算下保持强劲性能。

    

    大型语言模型服务于具有不同推理预算的各类应用，但为每个预算训练和维护单独的模型会产生巨大的成本。近期的循环Transformer通过参数重用实现了灵活的推理计算，但在不同推理预算下保持强劲性能仍然是一个开放的挑战。我们提出了Accordion，一种基于混合专家的模型，通过固定前缀层循环支持五种推理预算。每个预算遵循预定义的执行路径，而最小预算则保留未循环的模型。联合预训练在每个微批次中采样一个预算并优化其下一个词预测损失，无需额外的跨预算一致性目标。我们进一步通过监督微调和强化学习来保持这些推理预算，其中参数组合并和预算匹配的多教师在线策略蒸馏将三个领域专家整合到统一模型中。

    arXiv:2610.32492v1 Announce Type: cross  Abstract: Large language models serve applications with diverse inference budgets, but training and maintaining separate models for each budget incurs substantial costs. Recent Looped Transformers enable flexible inference computation through parameter reuse, but maintaining strong performance across different inference budgets remains an open challenge. We introduce Accordion, a mixture-of-experts-based model that supports five inference budgets through fixed-prefix layer looping. Each budget follows a pre-defined execution path, while the minimum budget retains the unlooped model. Joint pretraining samples one budget per micro-batch and optimizes its next-token prediction loss without additional cross-budget consistency objectives. We further preserve these inference budgets through supervised fine-tuning and reinforcement learning, where parameter-group merging and budget-matched multi-teacher on-policy distillation integrate three domain exp
    
[^363]: 基于换道预测的自动驾驶车辆决策制定与乘坐舒适性评估

    Decision Making and Ride Comfort Evaluation Based on Lane-Change Prediction for Autonomous Vehicles

    [https://arxiv.org/abs/2610.30528](https://arxiv.org/abs/2610.30528)

    本研究提出将基于知识图谱嵌入和贝叶斯推断的换道预测方法集成到自动驾驶决策中，可提前3-4秒预判周围车辆的换道行为，相比反应式驾驶策略有效避免了碰撞并改善了乘坐舒适性。

    

    预测周围车辆的换道意图能够使自动驾驶车辆预判潜在危险并采取主动响应，而非仅仅依赖被动反应式操作。本研究探讨了将基于知识图谱嵌入和贝叶斯推断的换道预测集成到自动驾驶车辆决策制定中的益处。在CARLA仿真平台构建的危险汇入场景中，研究评估了三种驾驶策略：反应式驾驶、基于预测的纵向动作以及基于预测的横向动作。所提出的预测模型能够在周围车辆实际换道发生前约3-4秒预判其行为，从而使本车能够相应地调整自身行为。在代表性仿真记录中，反应式驾驶导致碰撞并伴随剧烈减速。相比之下，基于预测的纵向动作通过提前制动建立起安全的（原文在此处截断）

    arXiv:2610.30528v1 Announce Type: cross  Abstract: Predicting surrounding vehicles' lane-change intentions enables autonomous vehicles to anticipate potential hazards and respond proactively rather than relying solely on reactive maneuvers. This study investigates the benefits of integrating lane-change prediction, based on knowledge graph embeddings and Bayesian inference, into autonomous vehicle decision-making. Three driving strategies are evaluated in risky merging scenarios simulated in CARLA: reactive driving, prediction-based longitudinal action, and prediction-based lateral action. The proposed prediction model anticipates the surrounding vehicle's lane change approximately 3-4 seconds before its occurrence, allowing the ego vehicle to adjust its behavior accordingly. In the representative simulation records, reactive driving results in a collision accompanied by aggressive deceleration. In contrast, prediction-based longitudinal action initiates early braking to establish a sa
    
[^364]: 果蝇罗盘连接组中的重建差异可与个体差异相媲美，并破坏已训练的回路模型

    Reconstruction differences rival individual differences in the fly compass connectome and break trained circuit models

    [https://arxiv.org/abs/2610.29205](https://arxiv.org/abs/2610.29205)

    该研究发现果蝇头朝向（罗盘）连接组中由重建流程差异（如突触检测方法）造成的回路变化可与不同果蝇个体之间的生物学差异相媲美，说明基于连接组训练的回路模型依赖于其构建所用的特定重建版本。

    

    神经网络模型越来越多地基于突触分辨率的连接组构建，而同一个回路如今可以在来自不同动物和不同处理流程的重建结果中获得。我们尚不清楚此类模型是否依赖于构建它们所用的重建版本，也不清楚连接组之间的差异究竟是生物学上的还是测量误差。我们研究了果蝇头朝向回路的九个版本：四只果蝇（雄性CNS、半脑hemibrain、Fly Wire、BANC），以及同一只果蝇仅在阈值、校对或突触检测方式上有所不同的五个变体。通过使用经解剖学标记验证的基于线路连接的对应关系，我们将所有差异置于同一尺度上进行比较。结果显示：在同一只果蝇内改变突触检测方法，在四种距离度量上造成的回路变化超过了到达最小果蝇间差异的一半；校对造成的差异较小但依赖于所用的度量指标；而同一只果蝇左右两半之间的差异并不大于随机划分的一半。网络

    arXiv:2610.29205v1 Announce Type: cross  Abstract: Neural network models are increasingly constructed from synapse-resolution connectomes, and the same circuit is now available in reconstructions from other animals and pipelines. We do not know whether such models are dependent on the reconstruction they are built from, and whether connectome differences are biological or measurement errors. We studied the Drosophila head-direction circuit in nine versions: four flies (male CNS, hemibrain, Fly Wire, BANC) and five variants of the same fly varying only by thresholds, proofreading or synapse detection. Using wiring-based correspondences validated by anatomical labels, we place all differences on one scale. A change of synapse detection within one fly changed the circuit more than halfway to the smallest inter-fly difference on four distances; proofreading differences were smaller but depended on the metric, and left and right halves of one fly differed no more than a random half. Network
    
[^365]: 面向长时程智能体强化学习的树感知后验蒸馏

    Tree-Aware Posterior Distillation for Long-Horizon Agentic Reinforcement Learning

    [https://arxiv.org/abs/2610.23181](https://arxiv.org/abs/2610.23181)

    本文提出TreeOPSD，一种无需评论家的树感知后验自蒸馏框架，通过将树结构回放批次转化为有限的后验自蒸馏目标，同时解决长时程智能体强化学习中的稀疏信用分配与策略陈旧问题。

    

    具有可验证奖励的强化学习已成为大语言模型的一种可扩展的后训练范式。然而，在长时程交互中训练智能体面临两个挑战：仅使用终端奖励使得回合级别的信用分配稀疏且方差很高，而在固定的回放批次上进行顺序小批量更新会引入策略陈旧问题，因为当前策略会逐渐偏离行为策略。现有方法通过学习评论家、过程奖励模型或在线策略蒸馏来获得更密集的信用信号，但它们依赖于价值网络、步骤级标注或更强的外部教师模型，从而增加了训练复杂性。与此同时，重要性采样和裁剪可以缓解策略漂移，但它们并未指定一个有限的目标来阻止顺序更新过度。在这项工作中，我们提出了TreeOPSD，一个无评论家、树感知的后验自蒸馏框架，用于长时程智能体……

    arXiv:2610.23181v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards has become a scalable post-training paradigm for large language models. However, training agents over long-horizon interactions presents two challenges: using only terminal rewards makes turn-level credit assignment sparse and high-variance, while sequential mini-batch updates on a fixed rollout batch introduce policy staleness as the current policy drifts from the behavior policy. Existing approaches obtain denser credit via learned critics, process reward models, or on-policy distillation, but they rely on a value network, step-level annotations, or a stronger external teacher that increase training complexity. Meanwhile, importance sampling and clipping mitigate policy drift, but they do not specify a finite target that stops sequential updates from overshooting. In this work, we introduce TreeOPSD, a critic-free, tree-aware posterior self-distillation framework for long-horizon agentic
    
[^366]: OntoAct：基于本体抽象的假设驱动神经符号智能体

    OntoAct: Hypothesis-Based Neuro-Symbolic Agents through Ontological Abstraction

    [https://arxiv.org/abs/2610.21983](https://arxiv.org/abs/2610.21983)

    OntoAct通过本体抽象将经验转化为可复用的知识公理，让大语言模型提出假设和动作、由符号验证器检验证据并动态更新评估，从而实现跨情境的知识复用与假设驱动的决策，并配套发布了用于诊断修复工厂隐藏故障的Tacit-FLE基准。

    

    从经验中学习需要恢复可复用的知识，并确定这些知识何时适用于新情境。我们提出了OntoAct，一个基于本体抽象的假设驱动神经符号框架。OntoAct将个体经验转化为关于实体类型、关系和条件的公理，使其底层模式可以在不同情境之间复用。大语言模型（LLM）利用这种世界知识来提出假设和动作，而符号验证器则根据当前观察来评估其支持条件。验证过程识别缺失的证据，新的观察和干预结果会更新假设评估并指导后续动作。我们还介绍了Tacit-FLE，一个构建于Factorio学习环境（FLE）之上的基准，用于利用继承的运行记录来诊断和修复现有工厂中的隐藏故障。其合成的维护语料库将证据分布在……（摘要原文在此处截断）

    arXiv:2610.21983v1 Announce Type: new  Abstract: Learning from experience requires recovering reusable knowledge and determining when it applies to a new situation. We introduce OntoAct, a hypothesis-based neuro-symbolic framework built on ontological abstraction. OntoAct turns individual experiences into axioms over entity types, relations, and conditions, making their underlying patterns reusable across situations. A large language model (LLM) uses this world knowledge to propose hypotheses and actions, while a symbolic verifier assesses their supporting conditions against current observations. Verification identifies missing evidence, and new observations and intervention outcomes update hypothesis assessments and guide subsequent actions. We also introduce Tacit-FLE, a benchmark built on the Factorio Learning Environment (FLE) for diagnosing and repairing hidden faults in existing factories using inherited operational records. Its synthetic maintenance corpus distributes evidence a
    
[^367]: 天空图像与晴空指数的单阶段联合扩散用于超短期辐照度预测：帧到辐照度阶段所丢弃的信息

    Single-stage joint diffusion of sky images and clear-sky index for ultra-short-term irradiance forecasting: what the frame-to-irradiance stage discards

    [https://arxiv.org/abs/2610.21795](https://arxiv.org/abs/2610.21795)

    该论文提出一种在单一扩散过程中联合去噪未来天空图像与晴空指数的单阶段辐照度预测模型，省去了传统两阶段设计中的独立回归器且无需实测辐照度输入，在仅有相机的站点上实现了超越十二个基线配置的超短期辐照度预测性能。

    

    天空图像辐照度预测目前以两阶段设计为主：由视频预测模型预测未来的天空图像帧，再由一个单独训练的回归器将这些帧映射为辐照度。我们提出一种单阶段替代方案，在同一个扩散过程中对未来的天空图像序列和晴空指数序列进行联合去噪，其中辐照度头读取的是未来天空的去噪预览，而非带噪声的扩散状态。该预测器不需要回归阶段，仅依靠天空图像和确定性协变量运行，输入中不含任何实测辐照度——这正是有相机但没有总辐射表的站点所面临的实际情形。在2023年SIRTA数据上，该模型达到了104.1 W m⁻²的汇总RMSE，以连续排序概率得分（CRPS）衡量的相对智能持续性模型的技巧得分为+0.34，高于全部十二个基线配置，并且在2021-2022年数据上重新训练后仍能保持该技巧水平。在该模型自身生成的……

    arXiv:2610.21795v1 Announce Type: cross  Abstract: Sky-image irradiance forecasting is dominated by a two-stage design: a video-prediction model forecasts future sky frames, and a separately trained regressor maps those frames to irradiance. We propose a single-stage alternative that co-denoises the future sky-image and clear-sky-index sequences in one diffusion process, with an irradiance head that reads a denoised preview of the future sky rather than the noised diffusion state. The forecaster needs no regression stage and runs from sky images and deterministic covariates alone, with no measured irradiance at its input --- the situation at a site with a camera but no pyranometer. On 2023 SIRTA data the model reaches a pooled RMSE of $104.1$~W\,m$^{-2}$ and a skill score of $+0.34$ on the continuous ranked probability score (CRPS) against smart persistence, higher than any of twelve baseline configurations, and retains that skill when retrained on 2021--2022. On the model's own genera
    
[^368]: MAEM：通过无重放、容量控制的动态专家混合来缓解类增量图学习中的近期偏差

    MAEM: Mitigating Recency Bias via a Replay-Free, Capacity-Controlled Dynamic Mixture of Experts for Class-Incremental Graph Learning

    [https://arxiv.org/abs/2610.20238](https://arxiv.org/abs/2610.20238)

    提出MAEM框架，通过为每个新会话训练并冻结专用专家、以无重放且容量受控的动态专家混合方式进行路由，从而在无需任务标识的情况下缓解类增量图学习中的近期偏差与灾难性遗忘。

    

    图神经网络在图结构数据上表现出色，但当类别按顺序依次到达时会遭受灾难性遗忘。在类增量图学习中，预测结果往往由最近学习的类别主导，从而产生严重的近期偏差。动态扩展方法可以将知识在不同会话间隔离，但许多方法假设的是任务增量设置，在测试时需要任务标识来选择分支或输出头——而这一信息在类增量学习中是无法获得的。可学习的路由器提供了一种替代方案，但在新数据上持续微调路由器可能使路由偏向最近添加的组件。我们提出了MAEM，一个面向类增量图学习的无重放、容量控制的动态专家混合框架。MAEM使用简化图卷积（SGC）构建节点表示，并为每个新会话训练一个专用专家，随后将其冻结以保护已有知识。对于无需任务ID的路由机制……（摘要原文在此处截断）

    arXiv:2610.20238v1 Announce Type: new  Abstract: Graph Neural Networks (GNNs) excel on graph-structured data but suffer catastrophic forgetting when classes arrive sequentially. In class-incremental graph learning, predictions are often dominated by recently learned classes, causing severe recency bias. Dynamic expansion can isolate knowledge across sessions, but many methods assume task-incremental settings and require task identities at test time to select branches or heads---information unavailable in class-incremental learning. Learnable routers offer an alternative, yet continual fine-tuning the router on new data can bias routing toward recent components. We propose MAEM, a replay-free, capacity-controlled dynamic mixture-of-experts framework for class-incremental graph learning. MAEM builds representations with Simplified Graph Convolution (SGC) and trains a dedicated expert for each new session, then freezes it to protect prior knowledge. For routing without task IDs or a share
    
[^369]: OneShot：面向时间序列异常检测的标签高效检测器加权方法

    OneShot: Label-Efficient Detector Weighting for Time Series Anomaly Detection

    [https://arxiv.org/abs/2610.16219](https://arxiv.org/abs/2610.16219)

    ONESHOT仅需一条人工确认的异常标签即可为检测器池进行软加权，在单变量和多变量时间序列上的表现超越了最强单一检测器、池平均方法，甚至超越了在确认事件上挑选最佳检测器的策略。

    

    时间序列（TS）异常检测（AD）缺乏通用检测器，最佳选择取决于序列本身而非算法。因此，现有方法要么为每条序列单独选择一个检测器，要么对一组检测器取平均。然而，这两种方法都假设永远不会收到标签，而实际部署的监控系统确实会收到标签，因为运维人员会确认系统发出的警报。本文提出ONESHOT，它利用单个已确认的异常来为整个检测器池加权，而不是从中挑选一个检测器。具体而言，我们在已确认的异常上对每个检测器进行评分，这些评分作为整个检测器池上软混合的权重。我们证明，仅需单个已确认的异常就足以接近该序列的最佳检测器。在152条单变量序列和73条多变量序列上，ONESHOT优于最强的单一检测器、对整个池取平均的方法，甚至优于在确认事件上挑选最佳检测器的做法。

    arXiv:2610.16219v1 Announce Type: new  Abstract: Time series (TS) anomaly detection (AD) lacks a universal detector, with the best choice determined by the series rather than by the algorithm. Existing methods therefore either select one detector for each series or average a pool of them. However, both assume that no label ever arrives, while a deployed monitor does receive them, since an operator confirms the alarms it raises. In this paper, we propose ONESHOT, which uses a single confirmed anomaly to weight the pool rather than to choose one detector from it. Specifically, we score each detector on the confirmed anomaly, and those scores become the weights of a soft mixture over the whole pool. We show that a single confirmed anomaly is enough to come close to the best detector for the series. Across 152 univariate and 73 multivariate series, ONESHOT outperforms the strongest single detector, averaging the whole pool, and even picking the best detector on the confirmed event. Code is
    
[^370]: PsyBer-Agent：一种心理学驱动的推荐系统用户智能体

    PsyBer-Agent: A Psychology-Driven User Agent for Recommender Systems

    [https://arxiv.org/abs/2610.13989](https://arxiv.org/abs/2610.13989)

    该论文提出 PsyBer-Agent，一个心理学驱动的推荐系统用户模拟器，通过 Psy-Engine 以三个演化的潜在状态建模疲劳、情感与偏好变化等用户动态，并利用非平衡 Gromov-Wasserstein 最优传输将模拟轨迹与真实日志轨迹对齐，从而在无需微调骨干 LLM 的情况下实现长期闭环交互的逼真模拟。

    

    在推荐系统部署之前对其进行评估，需要能够在长期闭环交互循环中保持真实性的模拟器。当前基于大语言模型（LLM）的智能体通常只是表层模仿者，能够生成逼真的短期反应，却无法捕捉疲劳、情感状态和偏好变化等深层的用户动态。我们提出了 PsyBer-Agent，一种受心理学启发的模拟器，通过其 Psy-Engine（心理引擎）来建模这些动态。该引擎用三个不断演化的、由模型定义的潜在状态来表示每个用户。为了依据真实交互日志校准模拟行为，我们通过非平衡 Gromov-Wasserstein 最优传输方法，将基于日志条件的参考轨迹与模拟器生成的潜在状态轨迹进行对齐。这种方法为轻量级策略提供了结构化监督，而无需承担微调骨干 LLM 的计算负担。我们还介绍了 WebSim 与 PsyBer 基准测试……（摘要原文在此处被截断）

    arXiv:2610.13989v2 Announce Type: replace  Abstract: Evaluating recommender systems before deployment requires simulators that remain realistic over long, closed-loop interaction cycles. Current LLM-based agents generally function as surface imitators that generate realistic short-term responses but fail to capture the underlying user dynamics such as fatigue, affect, and shifting preferences. We propose PsyBer-Agent, a psychology-inspired simulator that models these dynamics through its Psy-Engine. This engine represents each user with three evolving, model-defined latent states. To calibrate simulated behavior against real interaction logs, we align log-conditioned reference trajectories with simulator-generated latent-state trajectories via Unbalanced Gromov--Wasserstein optimal transport. This approach provides structured supervision for a lightweight policy without the computational burden of fine-tuning the backbone LLM. We also introduce WebSim and the PsyBer Benchmark, which en
    
[^371]: 基于人在环路驾驶数据的道路施工区域自动驾驶轨迹预测

    Trajectory Prediction for Autonomous Driving in Road Construction Zones Using Human-in-the-Loop Driving Data

    [https://arxiv.org/abs/2610.12747](https://arxiv.org/abs/2610.12747)

    该论文构建了首个针对道路施工区域的多模态驾驶数据集WZDrive-Data，并提出了多模态自车轨迹预测器WZDrive，有效解决了施工区域车道布局临时变化导致的车辆轨迹难以预测的难题。

    

    arXiv:2610.12747v1 公告类型：cross 摘要：在城市道路施工区域中进行自车轨迹预测仍然是自动驾驶研究中一个未被充分探索的课题，专用数据和系统性评估都很有限。道路施工区域涉及车道布局和道路连接性的临时变化，使与周围车辆和工人的交互变得复杂，这些变化使得未来的车辆轨迹难以预测。为了应对这些挑战，我们收集了WZDrive-Data，这是一个多模态数据集，包含来自33名驾驶员的1,183个施工区域驾驶片段，使用带有预录制工人动画和VR控制工人的人在环路驾驶模拟器进行采集。驾驶员控制和注视信号从人类参与者处记录，而车辆轨迹和场景信息从模拟器中获取。我们提出的多模态自车轨迹预测器WZDrive实现了平均minADE (K=6)为1.09米和minFDE (K=6)为2.12米的性能。与表现最好的（摘要在此处被截断）

    arXiv:2610.12747v1 Announce Type: cross  Abstract: Ego-trajectory prediction in urban roadway work zones remains an underexplored topic in autonomous-driving research, with limited dedicated data and systematic evaluation. Roadway work zones involve temporary changes in the lane layouts and connectivity of the roads, complicating interactions with surrounding vehicles and workers. These changes make future vehicle trajectories difficult to predict. To address these challenges, we collect WZDrive-Data, a multimodal dataset comprising 1,183 work-zone driving segments from 33 drivers, using a human-in-the-loop driving simulator with prerecorded worker animations and VR-controlled workers. Driver control and gaze signals are recorded from human participants, while vehicle trajectories and scene information are obtained from the simulator. Our proposed multimodal ego-trajectory predictor, WZDrive, achieves a mean minADE (K=6) of 1.09 m and minFDE (K=6) of 2.12 m. Compared with the best-perf
    
[^372]: EntroPrefill：基于 Renyi 引导的上下文剪枝与条件稳定性保证的检索增强生成方法

    EntroPrefill: Renyi-Guided Context Pruning with Conditional Stability Guarantees for Retrieval-Augmented Generation

    [https://arxiv.org/abs/2610.09757](https://arxiv.org/abs/2610.09757)

    该论文提出 EntroPrefill，一种由 Renyi 熵引导、带显式注意力质量约束的预填充中期上下文剪枝方法，为检索增强生成提供了可计算的 token 删除上界、自适应剪枝层下依然有效的有限样本观测保证，以及带有显式 Lipschitz 常数的条件 Transformer 扰动稳定性界。

    

    预填充（prefill）中期的剪枝可以减少 Transformer 更深层所需处理的序列长度，但仅凭注意力集中并不能证明被丢弃的上下文是可有可无的。我们将 EntroPrefill 构建为一个由 Renyi 熵引导的提议机制，并与对被丢弃注意力质量的显式约束相结合。通过隔离注意力汇聚点（sink）的正则化头池化，该方法在兼容分组查询注意力（GQA）的同时，揭示了头特化性与最差头覆盖率之间的定量权衡。我们推导了从混合分布到注意力头的删除包络——一个可计算的 token 可移除上界，以及一个在自适应选择剪枝层时依然有效的有限样本观测保证。随后，我们建立了带有显式充分 Lipschitz 常数的条件 Transformer 扰动界，以及一个关于首个 token 决策间隔的推论。一个反例表明，仅凭浅层观测无法推出对未条件化未来输出的无条件保证。系统分析区分……（原文在此截断）

    arXiv:2610.09757v1 Announce Type: new  Abstract: Mid-prefill pruning can reduce the sequence processed by deeper transformer layers, but attention concentration alone does not certify that discarded context is dispensable. We formulate EntroPrefill as a Renyi-guided proposal mechanism coupled to explicit constraints on discarded attention mass. Sink-isolated, regularized head pooling respects grouped-query attention while exposing a quantitative trade-off between specialization and worst-head coverage. We derive a mixture-to-head deletion envelope, a computable upper bound on feasible token removal, and a finite-sample observer guarantee that remains valid when the pruning layer is selected adaptively. We then establish a conditional transformer perturbation bound with explicit sufficient Lipschitz constants and a first-token decision-margin corollary. A counterexample shows why shallow observations alone cannot imply an unconditional future-output guarantee. The systems analysis disti
    
[^373]: 用于分布外图学习的互补监督与自监督表示

    Complementary Supervised and Self-Supervised Representations for Out-of-Distribution Graph Learning

    [https://arxiv.org/abs/2610.07628](https://arxiv.org/abs/2610.07628)

    该论文提出Co-Train和Dual-Space Retrieval两个骨干无关的框架，将自监督表示作为监督学习的互补信号，分别在训练和推理阶段进行融合，从而提升图神经网络在分布外节点分类上的泛化能力。

    

    分布外（OOD）泛化对于图神经网络（GNN）而言仍然是一个挑战，因为图的分布在时间和领域之间可能存在显著差异。监督式和自监督式的图表示学习由不同的目标引导，并为图表示提供了不同的视角。在本工作中，我们研究了自监督表示（SSL）是否能够提供互补信号，以改进监督式的分布外节点分类。我们提出了两个与骨干网络无关的框架，在学习和预测的不同阶段利用这类信息。Co-Train 联合学习监督表示和自监督表示，并在训练过程中自适应地整合它们；而 Dual-Space Retrieval 在两个表示空间中执行非参数化预测，并在推理时通过置信度感知的融合方式将两者的预测结果结合起来。监督编码器和自监督编码器分别独立参数化，且无需共享……

    arXiv:2610.07628v1 Announce Type: new  Abstract: Out-of-distribution (OOD) generalization remains challenging for graph neural networks (GNNs), as graph distributions can vary substantially across time and domains. Supervised and self-supervised graph representation learning are guided by distinct objectives and offer different perspectives on graph representations. In this work, we study whether self-supervised representations (SSL) can provide complementary signals to improve supervised OOD node classification. We develop two backbone-agnostic frameworks that exploit such information at different stages of learning and prediction. Co-Train jointly learns supervised and SSL representations and adaptively integrates them during training, while Dual-Space Retrieval performs non-parametric prediction in the two representation spaces and combines their predictions through confidence-aware fusion at inference time. The supervised and SSL encoders are separately parameterized and need not s
    
[^374]: 面向时间序列基础模型的尺度不变训练

    Scale-Invariant Training for Time Series Foundation Models

    [https://arxiv.org/abs/2610.07324](https://arxiv.org/abs/2610.07324)

    论文揭示了对仿射缩放（如ReVIN）进行逆变换会使各序列梯度被乘以b^p、使序列尺度成为隐含的重要性权重并导致高尺度序列主导训练的“尺度污染”问题，并证明直接在缩放后的目标上计算损失即可实现尺度不变的训练。

    

    时间序列基础模型是在跨越多种形态和领域的大量时间序列数据集集合上训练的。这种训练设置使模型接触到尺度（即数值的典型大小）差异可能非常显著的序列。诸如可逆实例归一化（ReVIN）等仿射缩放方法会对模型输入进行缩放，并在计算损失之前逆转该变换。我们证明，相对于在缩放后的目标上计算损失，这种逆变换会将每个序列的梯度乘以 $b^p$，其中 $b$ 是缩放分母（例如标准差），$p$ 是损失次数。我们将这种现象称为尺度污染训练，因为每个序列的尺度由此变成了重要性权重，导致高尺度序列主导训练过程。对于任何尺度等变的缩放器以及任何 $p$ 次齐次的残差损失（包括 MSE、MAE 和分位数损失），我们证明在缩放后的目标上计算损失

    arXiv:2610.07324v1 Announce Type: cross  Abstract: Time series foundation models (TSFMs) are trained on large collections of time series datasets that span various morphologies and domains. This setting exposes models to series whose scales -- typical magnitudes of their values -- can differ substantially. Affine scaling methods such as Reversible Instance Normalization (ReVIN) scale model inputs and reverse the transform before computing the loss. We show that this inversion multiplies each series' gradient by $b^p$ relative to loss on scaled targets, where $b$ is the scaling denominator (e.g., standard deviation) and $p$ is the loss degree. We call this scale-contaminated training (ScaleCon), because the scale of each series consequently becomes an importance weight, causing high-scale series to dominate training. For any scale-equivariant scaler and residual loss that is homogeneous of degree $p$, including MSE, MAE, and Quantile Loss, we prove that computing loss on scaled targets 
    
[^375]: FlashCart：用于等变原子间势的快速笛卡尔张量积

    FlashCart: Fast Cartesian Tensor Products for Equivariant Interatomic Potentials

    [https://arxiv.org/abs/2610.06409](https://arxiv.org/abs/2610.06409)

    FlashCart 通过自动生成的 GPU 融合内核与递归压缩等变特征的架构，实现高效的笛卡尔张量积计算，证明提升相关阶数比扩大网络规模更能高效提高等变原子间势的精度。

    

    机器学习原子间势将原子模拟扩展到超越电子结构方法所能达到的长度和时间尺度。然而，等变架构的计算成本限制了它们在实践中能够表示的局部相关性，从而限制了其可实现的精度。本文介绍了 FlashCart，它通过将自动生成的 GPU 内核与一种递归构建等变特征并在每一步将其压缩至固定宽度的架构相结合，使高阶相关性计算变得可行。我们以独立的笛卡尔分量形式表达张量积，并对其及其导数进行符号化简化，生成融合内核，其性能通常优于优化后的球谐函数对应实现。我们进一步证明，增加相关阶数比增加网络宽度、深度或张量秩能更高效地提升精度。在 SPICE-MACE-OFF 数据集上，FlashCart 模型推进了已测得的精度-效率前沿。

    arXiv:2610.06409v2 Announce Type: replace  Abstract: Machine-learned interatomic potentials extend atomistic simulations beyond the length- and timescales accessible to electronic-structure methods. However, the computational cost of equivariant architectures limits the local correlations they can represent in practice and therefore their achievable accuracy. Here we introduce FlashCart, which makes higher-order correlations affordable by combining generated GPU kernels with an architecture that recursively builds equivariant features and compresses them to a fixed width at each step. We express tensor products in independent Cartesian components and symbolically simplify them and their derivatives, producing fused kernels that often outperform optimized spherical counterparts. We then show that increasing correlation order improves accuracy more efficiently than increasing width, depth, or tensor rank. On SPICE-MACE-OFF, FlashCart models advance the measured accuracy-efficiency fronti
    
[^376]: MAGIC：拓扑感知的解析式图少样本类增量学习

    MAGIC: Topology-Aware Analytic Graph Few-Shot Class-Incremental Learning

    [https://arxiv.org/abs/2610.04963](https://arxiv.org/abs/2610.04963)

    MAGIC是一种无需重放的图少样本类增量学习框架，通过将冻结的图表征主干与闭式解析持续学习相结合，并利用从基础图学习到的拓扑先验，来缓解新类别过拟合并应对跨会话边引起的表示漂移。

    

    图少样本类增量学习（GFSCIL）要求模型在仅有少量带标注节点的情况下持续识别新出现的类别，同时保留先前习得的知识。除了传统图持续学习固有的灾难性遗忘之外，GFSCIL还面临两个独特的挑战：极其有限的新类别监督会导致严重的过拟合，而跨会话边——即连接新到节点与历史节点的边——会改变历史传播邻域，从而引发表示漂移。我们提出了MAGIC，一种无需重放的GFSCIL框架，它将冻结的图表征主干（例如，本质上无参数的主干如SGC，或预训练的图基础模型）与闭式解析持续学习相结合。为缓解新会话的过拟合问题，MAGIC从基础图中学习一个拓扑先验，该先验能够刻画同质性与异质性结构……（摘要在此处被截断）

    arXiv:2610.04963v2 Announce Type: replace  Abstract: Graph few-shot class-incremental learning (GFSCIL) requires a model to continually recognize emerging classes from only a few labeled nodes while preserving previously acquired knowledge. Beyond the catastrophic forgetting inherited from conventional graph continual learning, GFSCIL presents two distinctive challenges: extremely limited novel-class supervision causes severe overfitting, while cross-session edges---edges connecting newly arriving nodes with historical nodes---alter historical propagation neighborhoods and thereby induce representation drift. We propose MAGIC, a replay-free GFSCIL framework that combines a frozen graph representation backbone (e.g., an intrinsically parameter-free backbone such as SGC or a pretrained graph foundation model) with closed-form analytic continual learning. To alleviate novel-session overfitting, MAGIC learns a topological prior from the base graph that can characterize both homophilous and
    
[^377]: Metropolis-Hastings 在策略组合中优于重要性重采样

    Metropolis-Hastings Dominates Importance Resampling for Policy Composition

    [https://arxiv.org/abs/2610.03480](https://arxiv.org/abs/2610.03480)

    本文证明在任意采样预算下，基于 Metropolis-Hastings 的迭代校正方法产生的输出分布（以任意凸 f-散度衡量）都不劣于重要性重采样（SIR），从而为解码时策略组合中 MH 的理论优势提供了保证。

    

    对大语言模型（LLM）进行后训练通常需要在多个奖励之间探索权衡，但针对每种权衡都重新训练的成本很高。解码时策略组合方法允许在推理阶段通过组合针对特定奖励的策略来调整这些权衡。这种组合的目标是各策略在完整回复上概率的加权乘积，但标准实现方式组合的是它们的下一词元概率，通常会引入采样偏差。我们分析了一种基于独立 Metropolis-Hastings（MH）的已知迭代校正方法。我们的主要结果表明，在任意采样预算下，以任何凸 f-散度衡量，MH 产生的输出分布至少与相同预算下采样-重要性-重采样（SIR）同样接近目标分布。我们还推导出了 MH 相对于未校正解码器在衡量与所提供策略一致程度的共识目标上的改进下界。

    arXiv:2610.03480v1 Announce Type: new  Abstract: Post-training a large language model (LLM) often requires exploring trade-offs between multiple rewards, but retraining for each trade-off is expensive. Decoding-time policy composition allows these trade-offs to be adjusted by combining reward-specific policies at inference time. This composition targets a weighted product of the policies' probabilities over complete responses, but standard implementations combine their next-token probabilities, generally introducing sampling bias. We analyze a known iterative correction based on independence Metropolis-Hastings (MH). Our main result shows that, for every rollout budget, MH produces an output distribution at least as close to the target as sampling-importance-resampling (SIR) with the same budget, as measured by every convex f-divergence. We also derive a lower bound on MH's improvement over the uncorrected decoder in a consensus objective measuring agreement with the supplied policies.
    
[^378]: FastCI：面向大语言模型训练框架的高效GPU密集型持续集成

    FastCI: Efficient GPU-Intensive CI for LLM Training Frameworks

    [https://arxiv.org/abs/2610.01967](https://arxiv.org/abs/2610.01967)

    FastCI通过利用运行时证据选择并剪枝测试、优先调度高风险测试以及优化测试工作负载，显著提升了大语言模型训练框架中GPU密集型持续集成的效率。

    

    随着大语言模型（LLM）在规模和复杂性上的不断增长，其训练框架也在快速演进。因此，持续集成（CI）对于维护这些框架的质量和稳定性至关重要。然而，与传统软件不同，LLM训练框架的持续集成依赖于GPU密集型测试，这些测试通常涉及完整的模型训练或评估，这使得持续集成本身成为快速开发过程中的新瓶颈。本文提出了FastCI，一个提升LLM训练框架持续集成效率的框架。FastCI利用运行时证据来选择受影响的测试，并剪枝那些在等价上下文中执行已变更代码的测试。随后，FastCI优先调度高风险测试以更早地暴露潜在故障，并在每个测试预期验证范围之外的维度上优化测试工作负载。该框架在我们的LLM训练框架的持续集成工作负载上进行了评估。

    arXiv:2610.01967v1 Announce Type: cross  Abstract: As large language models (LLMs) keep growing in size and complexity, their training frameworks evolve at a rapid pace as well. Therefore, continuous integration (CI) is critical for maintaining the quality and stability of these frameworks. However, unlike traditional software, CI for LLM training frameworks relies on GPU-intensive tests, which usually involve complete model training or evaluation. This leads CI itself to become a new bottleneck for fast-paced development. In this paper, we introduce FastCI, a framework that improves the efficiency of CI for LLM training frameworks. FastCI leverages runtime evidence to select affected tests and prune tests that execute changed code in equivalent contexts. Then FastCI prioritizes high-risk tests to expose potential failures earlier, and optimizes test workloads along dimensions outside the intended validation scope of each test. Evaluated on the CI workload of our LLM training framework
    
[^379]: 相同的奖励，不同的技能：当多模态强化学习学会“看”时

    Same Reward, Different Skills: When Multimodal RL Learns to Look

    [https://arxiv.org/abs/2610.01908](https://arxiv.org/abs/2610.01908)

    论文提出“视觉可解性”设计规则，要求视觉证据对正确答案必不可少且任务保持可学习，在反事实坐标场景上用标准GRPO训练的7B模型将目标发现准确率从0.425提升至0.875。

    

    使用可验证奖励的强化学习即使在训练过程中没有视觉信息的情况下，也能提高视觉语言基准测试的分数。在测试时提供图像的情况下，盲训练的模型在3B规模上恢复了大约一半的真实图像增益，在7B规模上则恢复了近五分之四。此外，长时间的真实图像训练可能会削弱视觉接地能力，而基准测试的增益却依然存在。这两个发现揭示了同一个差距：提示中的图像并不等同于学习信号中的图像。我们的设计规则——视觉可解性——要求视觉证据对于得出正确答案是必要的，同时任务须保持可学习。我们在反事实坐标场景上对该规则进行了测试，其中问题保持固定且目标从未被点名，因此正确回答需要在图像中找到目标。使用标准的GRPO以及正确性与格式奖励，一个7B模型在比其训练场景更密集的留出场景上，将查找目标（发现）的准确率从0.425提升至0.875，并且它……

    arXiv:2610.01908v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards (RLVR) improves vision-language benchmark scores even without visual information during training. With images at test, blind-trained models recover roughly half of the real-image gain at 3B and nearly four fifths at 7B. Prolonged real-image training can erode grounding while benchmark gains persist. Both findings expose the same gap: an image in the prompt is not an image in the learning signal. Our design rule, visual resolvability, asks that visual evidence be necessary for a correct answer and that the task remain learnable. We test it on counterfactual coordinate scenes in which the question stays fixed and the target is never named, so a correct answer requires finding the target in the image. With standard GRPO and correctness-and-format rewards, a 7B model raises its accuracy at finding the target (discovery) from 0.425 to 0.875 on held-out scenes denser than any it trained on, and it
    
[^380]: 基于选择的结构化推理：迈向高效的多模态搜索智能体

    Selection-Based Structured Reasoning: Toward Efficient Multimodal Search Agents

    [https://arxiv.org/abs/2610.01892](https://arxiv.org/abs/2610.01892)

    提出基于选择的结构化推理框架SSR，将开放式推理生成转化为从预定义推理候选中的似然选择，并借助共享上下文KV缓存实现并行评分，从而大幅提升小模型多模态搜索智能体的推理效率。

    

    多模态智能体通常在每次执行动作前生成自由形式的推理。对于小模型而言，有限的模型容量会导致冗长的推理，这不仅对动作生成几乎提供不了有用的指导，还会带来巨大的推理开销。为应对这一挑战，我们提出了基于选择的结构化推理框架（Selection-based Structured Reasoning，SSR），该框架将推理重新表述为选择，而非开放式生成。SSR将反复出现的高层推理表示为预先指定的、可复用的自然语言候选。在每一轮中，模型基于当前上下文下的似然从这些推理候选中进行选择，无需任何辅助任务头。使用预先指定的推理轨迹使得并行评分成为可能，即通过教师强制预填充（teacher-forced prefilling）并借助共享的上下文KV缓存，在候选内部和候选之间并发计算token似然。我们在七个多模态搜索基准上使用2B和……的模型对SSR进行了评估。

    arXiv:2610.01892v1 Announce Type: cross  Abstract: Multimodal agents commonly generate free-form reasoning before each action. For small models, limited model capacity can result in lengthy reasoning that provides little useful guidance for action generation while incurring substantial inference cost. To address this challenge, we introduce Selection-based Structured Reasoning (SSR), a framework that reformulates reasoning as selection instead of open-ended generation. SSR represents recurring high-level reasoning as pre-specified, reusable natural-language candidates. At each turn, the model selects from these reasoning candidates based on their likelihoods given the current context, without requiring an auxiliary task head. Using pre-specified reasoning traces enables parallel scoring, where teacher-forced prefilling computes token likelihoods concurrently within and across candidates using a shared context KV cache. We evaluate SSR on seven multimodal search benchmarks using 2B and 
    
[^381]: DriftOPD：面向单步VLA策略的序列级反向KL散度蒸馏

    DriftOPD: Sequence-Level Reverse-KL Distillation for One-Step VLA Policies

    [https://arxiv.org/abs/2610.00317](https://arxiv.org/abs/2610.00317)

    DriftOPD提出了一种无需教师和回放的序列级在线策略蒸馏框架，通过将序列级反向KL散度分解为片段级反向KL项与未来势能项，实现了对连续VLA动作专家的单步蒸馏训练，兼顾了长时程任务成功而无需昂贵的真实机器人闭环交互。

    

    视觉-语言-动作（VLA）模型越来越依赖于在滚动时域控制下生成短动作片段的动作专家。虽然片段级训练在不同机器人本体之间使用方便，但它优化的只是局部动作似然，而没有明确考虑长时程任务的成功。序列级强化学习可以解决这一局限性，但通常需要策略回放和闭环交互，这对于真实机器人操作而言成本高昂。我们提出了DriftOPD，这是一个无需教师、无需回放的框架，用于连续VLA动作专家的序列级在线策略蒸馏。我们证明了序列级反向Kullback-Leibler（KL）散度可以分解为一个片段级反向KL项和一个捕捉当前动作长时程影响的未来势能项。DriftOPD使用单步漂移目标函数和从离线示教数据中学习的Q函数评论家来优化这两项。

    arXiv:2610.00317v1 Announce Type: cross  Abstract: Vision-Language-Action (VLA) models increasingly rely on action experts that generate short action chunks under receding-horizon control. While chunk-level training is convenient across robot embodiments, it optimizes local action likelihood without explicitly accounting for long-horizon task success. Sequence-level reinforcement learning can address this limitation, but typically requires policy rollouts and closed-loop interaction, which are costly for real-robot manipulation. We introduce DriftOPD, a teacher-free, rollout-free framework for sequence-level on-policy distillation of continuous VLA action experts. We show that the sequence-level reverse Kullback-Leibler (KL) divergence decomposes into a chunk-level reverse-KL term and a future-potential term that captures the long-horizon effect of the current action. DriftOPD optimizes these two terms using a one-step drifting objective and a Q-function critic learned from offline dem
    
[^382]: 后向状态策略是学习算法的一部分

    Backward-State Policy Is Part of the Learning Algorithm

    [https://arxiv.org/abs/2609.39813](https://arxiv.org/abs/2609.39813)

    论文提出低精度训练中反向传播读取张量的后向状态策略（复用舍入值、原始值或重新舍入）并非仅仅是内存与精度细节，而是学习算法本身的一部分，且副本精度和最终损失都无法作为判断其正确性的依据。

    

    低精度训练会对张量进行舍入，而反向传播会再次读取这些张量，且往往用于多个梯度的计算；每次使用时可以读取前向传播的舍入值、原始值，或进行一次新的随机舍入。这种后向状态策略看起来像是一个内存和精度层面的细节，通常由副本精度和最终损失来决定。我们认为它实际上是学习算法的一部分，而且这两种检验方式都无法判断其是否正确。副本精度并不能决定结果：在三组采用模拟FP8反向传播的390M参数对比实验中，当注意力机制的反向传播复用前向传播的舍入输出时训练会失败，而从同一分布重新舍入时训练则成功。即使是精度最高的副本——原始值本身——按照我们的参考标准（即前向传播实际运行时的梯度，其中梯度传递过程中的舍入保持不变）也可能是错误的。例如，以低精度存储的归一化输出会输入到两个梯度中：增益的梯度需要原始值，但……（摘要在此处截断）

    arXiv:2609.39813v1 Announce Type: new  Abstract: Low-precision training rounds tensors that the backward pass reads again, often for several gradients; each use can read the forward's rounded value, the original, or a new random rounding. This backward-state policy looks like a memory and precision detail, settled by copy accuracy and final loss. We argue that it is part of the learning algorithm, and that neither check shows whether it is right. Copy accuracy does not decide the outcome: in three pairs of 390M runs with an emulated FP8 backward, training fails when attention's backward reuses the forward's rounded output and succeeds with a new rounding from the same distribution. Even the most accurate copy, the original itself, can be wrong by our reference: the gradient of the forward pass as it actually ran, with gradients passed through rounding unchanged. For example, a normalization output stored in low precision feeds two gradients: the gain's gradient needs the original, but 
    
[^383]: 智能体基准测试真的名副其实吗？对工具使用型智能体环境的可执行契约审计

    Do Agent Benchmarks Do What They Say? An Executable-Contract Audit of Tool-Using Agent Environments

    [https://arxiv.org/abs/2609.37315](https://arxiv.org/abs/2609.37315)

    该论文提出将工具接口声明视为可执行契约来审计工具使用型智能体基准测试，发现基准测试盲目信任模拟工具的执行结果，并揭示了现有审计方法对隐藏在分数之下的工具缺陷普遍存在漏检问题。

    

    工具使用型智能体正在进入错误操作会带来真实代价的场景，而认证这些智能体的基准测试依据每个模拟工具调用所报告的执行结果进行评分，默认工具确实执行了其接口所宣称的操作。我们调研的审计分类体系中没有任何类别涵盖这一假设，而隐藏在分数之下的缺陷会在每次重跑时持续存在。我们将工具的对外声明视为可执行契约，对照该契约检查其实现，并通过任务文件和评估器代码追踪每个分数的来源，直至由缺陷工具本应写入的状态所导出的判定结果。在四个基准测试的34个被审计的状态修改型工具中，我们在固定提交版本上确认了7个工具缺陷和1个评估器属性问题。在注入缺陷的实验中，检查器在25次触发中零误报，但仅标记了5个阴性对照中的2个，并且大多数被遗漏：在33个未被发现的记分缺陷中有29个存在覆盖该缺陷的契约条款，但没有任何探针能将其暴露出来。

    arXiv:2609.37315v1 Announce Type: cross  Abstract: Tool-using agents are entering settings where a wrong action carries real cost, and the benchmarks certifying them grade what each simulated tool call reports having done, assuming the tool did what its interface advertises. The audit taxonomies we survey publish no category for that assumption, and a defect beneath a score is present on every rerun. We treat a tool's advertised surfaces as an executable contract, check the implementation against it, and trace each score's provenance through the task files and evaluator code to the verdicts that derive from state a defective tool should have written. Across 34 audited mutating tools in four benchmarks we confirm seven tool defects and one evaluator property at pinned commits. On injected defects the checker raised no false positive in 25 flags, flagged 2 of 5 negative controls, and missed most: in 29 of 33 scored misses a clause covered the defect but no probe revealed it. The checker'
    
[^384]: 面向广义反应扩散系统的神经本构学习

    Neural Constitutive Learning for Generalized Reaction-Diffusion Systems

    [https://arxiv.org/abs/2609.37113](https://arxiv.org/abs/2609.37113)

    该论文提出NCL-MCT求解器，通过学习仅依赖当前密度的本构响应（迁移率、热力学驱动力和相对反应速率），并将其嵌入统一的质量-压缩-输运时间积分器，实现了对相场、退化输运、局部反应和多物种耦合等广义反应扩散系统的跨初始条件与时间跨度的泛化求解。

    

    广义反应扩散系统涵盖多种多样的输运机制与耦合反应动力学。神经偏微分方程求解器面临的核心问题在于：应当学习什么，才能使一个统一接口同时兼容相场与退化输运、局部反应以及多物种耦合。我们提出了神经本构定律-质量-压缩-输运（NCL-MCT）求解器，它在共享的MCT时间积分器中保留时间演化过程，同时学习针对特定偏微分方程的本构响应。输运通过迁移率和热力学驱动力来表示，反应通过相对反应速率来表示。这些本构响应仅依赖于当前密度，而不显式依赖于初始条件或经过的时间，因此可以在不同初始条件与时间跨度之间复用。同一接口还支持速度数据监督和已知定律监督两种监督方式，二者均无需在训练过程中进行时间积分（原文摘要在此处截断）。

    arXiv:2609.37113v1 Announce Type: new  Abstract: Generalized reaction-diffusion systems encompass diverse transport mechanisms and coupled reaction kinetics. A central question for neural PDE solvers is what should be learned so that a common interface can accommodate phase-field and degenerate transport, local reactions, and multispecies coupling. We propose the Neural Constitutive Laws--Mass-Compression-Transport (NCL-MCT) Solver, which learns PDE-specific constitutive responses while retaining temporal evolution in a shared MCT integrator. Transport is represented through mobility and thermodynamic driving force, and reaction through relative reaction rates. These constitutive responses depend on the current density rather than explicitly on the initial condition or elapsed time, motivating their reuse across different initial conditions and time horizons. The same interface supports velocity-data supervision and known-law supervision, neither of which requires time integration duri
    
[^385]: 面向多元时间序列预测的通道依赖状态空间模型

    Channel-Dependent State Space Model for Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2609.36453](https://arxiv.org/abs/2609.36453)

    提出Chameleon，一种通道依赖的状态空间模型，通过将选择性SSM与卡尔曼滤波器结合，利用其缺失的测量更新机制实现变量间数据依赖的细粒度交互，在保持线性复杂度的同时实现稳健的多元时间序列预测。

    

    多元时间序列预测（MTSF）在许多现实世界领域中至关重要。现有的深度学习方法分为两种范式，各有明显的局限性：通道独立（CI）方法无条件地忽略跨变量依赖关系，仅建模时间动态；而通道依赖（CD）方法虽同时考虑两者，但通常需要在架构上做出折衷以缓解过拟合和计算开销问题。因此，我们提出了Chameleon，一种专门设计的CD状态空间模型（SSM），它能够在变量之间实现数据依赖的细粒度交互，同时计算量随变量数量线性扩展。通过将选择性SSM与卡尔曼滤波器联系起来，我们利用前者缺失的测量更新步骤进行跨变量建模，同时保留SSM主干以实现稳健的时间建模。我们进一步识别出GatedDeltaNet对时间序列任务的有利归纳偏置，将其改造作为模型主干，并加以改进（摘要在此处截断）。

    arXiv:2609.36453v1 Announce Type: cross  Abstract: Multivariate time series forecasting (MTSF) is critical across many real-world domains. Existing deep learning approaches fall into two paradigms with distinct limitations: channel-independent (CI) methods unconditionally ignore cross-variable dependencies and model only temporal dynamics, while channel-dependent (CD) methods consider both but typically rely on architectural compromises to mitigate overfitting and computational overhead. We therefore propose Chameleon, a specialized CD state space model (SSM) that enables data-dependent, fine-grained interactions across variables while scaling linearly with their number. By connecting selective SSMs with the Kalman filter, we leverage the missing measurement update in the former for cross-variable modeling while preserving the SSM backbone for robust temporal modeling. We further identify favorable inductive biases of GatedDeltaNet for time series, adapt it as our backbone, and improve
    
[^386]: ViBR-WM：用于世界建模的视觉贝叶斯回归

    ViBR-WM: Visual Bayesian Regression for World Modeling

    [https://arxiv.org/abs/2609.33844](https://arxiv.org/abs/2609.33844)

    ViBR-WM 通过可解释回归融合视觉特征、物理历史和协变量，借助视觉压缩与贝叶斯变量选择实现高效预测，在物体运动、植被绿度和太阳能发电等四个任务上均超越了现有主流世界模型的物理目标预测精度。

    

    建模时间依赖性和不确定性是世界模型预测的核心。视觉贝叶斯回归世界模型（Visual Bayesian Regression World Model）通过可解释的回归将视觉特征、物理历史和已知协变量相结合，并采用支持趋势、季节性和周期性动态的模块化架构。视觉压缩降低了表示维度，而贝叶斯变量选择降低了有效回归维度。后验预测以后验概率作为权重，将不同预测变量子集的预测结果进行组合，并同时考虑参数不确定性和未来扰动。该模型能够递归地预测视觉-物理联合状态，并直接预测物理目标。在涵盖物体运动、植被绿度和太阳能发电的四个预测任务中，ViBR-WM 在每个任务上都取得了比 Temporal Straightening、ConvLSTM、PredRNN 和 SimVP 更低的物理目标平均总体误差。重复拟合

    arXiv:2609.33844v2 Announce Type: replace-cross  Abstract: Modeling temporal dependence and uncertainty is central to forecasting with world models. The Visual Bayesian Regression World Model combines visual features, physical histories and known covariates through interpretable regression, within a modular architecture supporting trend, seasonal and cycle dynamics. Visual compression reduces representation dimension, while Bayesian variable selection reduces active regression dimension. Posterior prediction combines forecasts across predictor subsets using their posterior probabilities as weights and accounts for parameter uncertainty and future disturbances. The model forecasts joint visual--physical states recursively and physical targets directly. Across four forecasting tasks spanning object motion, vegetation greenness and solar power, ViBR-WM achieves lower mean overall physical-target error than Temporal Straightening, ConvLSTM, PredRNN and SimVP on every task. Repeated fitting
    
[^387]: MoGround：测量并缓解视觉-语言模型中的模态干扰

    MoGround: Measuring and Mitigating Modality Distraction in Vision-Language Models

    [https://arxiv.org/abs/2609.33431](https://arxiv.org/abs/2609.33431)

    提出MoGround数据集，通过保证每个问题恰好可由单一模态回答来测量视觉-语言模型的模态干扰现象，发现干扰程度与模态基础强度呈负相关，并据此提出了有效的缓解方法。

    

    我们发布了MoGround，这是一个覆盖四个视觉领域的视觉-语言数据集，其中每个问题的答案都被保证恰好可以从单一模态中获得。这一保证使我们能够测量“模态干扰”现象，即模型仅凭一个模态就能正确回答问题，但当加入来自另一模态的无关内容后却翻转为错误答案的失效情况。现有的探测方法很少以这种方式建立单模态可回答性，因此难以在第一步就将干扰现象隔离出来。通过对七个开源VLM的评估，我们发现模态干扰并非普遍存在，而是依赖于具体模型。基础较弱的模态是更容易受干扰的模态（r = +0.86），且干扰程度与基础强度呈反比关系（r = -0.90）。这种单模态保证还支持了一种仅需区分相关与无关上下文的缓解方法。仅在MoGround的一个数据划分上训练……（原文摘要在此处截断）

    arXiv:2609.33431v2 Announce Type: replace  Abstract: We release MoGround, a vision-language dataset spanning four visual domains in which the answer to every question is guaranteed to be available from exactly one modality. This guarantee enables us to measure modality distraction, the failure in which a model answers a question correctly from one modality alone and then flips to a wrong answer once irrelevant content from the other modality is added. Existing probes rarely establish single-modality answerability this way, making it hard to isolate distraction in the first place. Across seven open-source VLMs, we find that modality distraction is not universal but model-dependent. The weaker-grounded modality is the more distracted one (r = +0.86), and distraction scales inversely with grounding strength (r = -0.90). The single-modality guarantee also enables a mitigation method that needs to distinguish between relevant and irrelevant context. Trained on one split of MoGround alone, a
    
[^388]: 通往稳定性边缘之旅

    A Journey to the Edge of Stability

    [https://arxiv.org/abs/2609.32290](https://arxiv.org/abs/2609.32290)

    该论文证明了低学习率下的学习动态普遍遵循与优化器无关的连续时间梯度流，并将优化器依赖性揭示为高学习率下的涌现现象，通过把优化器建模为因果梯度滤波器并分析其根轨迹动态，解释了学习动态何时以及如何从共同的梯度流中分支分化。

    

    稳定性边缘是高度依赖于优化器的现象，其中模型的最大Hessian特征值会稳定在与学习率及优化器谱边际性成倒数的数值上。然而，在达到该区域之前会发生什么？我们首先从理论和实证两方面证明，在较低学习率下，学习动态普遍遵循标准的连续时间梯度流，而与优化器无关。这将优化器依赖性确定为在足够高的学习率下涌现出来的特征。通过将一阶优化算法视为因果梯度滤波器，我们借助优化器根轨迹的动态，研究了这些特定于优化器的学习动态何时以及如何从共同的梯度流演化中分支出来。我们发现与优化器无关的渐进锐化效应是如何转化为不同优化器之间根轨迹的分化的……

    arXiv:2609.32290v2 Announce Type: replace  Abstract: The edge of stability (EoS) is a highly optimizer-dependent phenomenon where the maximum Hessian eigenvalue of the model is stabilized at a value reciprocal to the learning rate and the spectral marginality of the optimizer. However, what happens before we reach that regime? We first theoretically and empirically prove that the learning dynamics at lower learning rates universally follow the canonical continuous-time gradient flow, regardless of the optimizer. This identifies optimizer-dependence as an emergent feature at sufficiently high learning rates. Treating first-order optimization algorithms as causal gradient filters, we study when and how do these optimizer-specific learning dynamics branch from the common gradient flow evolution through the dynamics of the optimizer's root locus. We find how the optimizer-independent progressive sharpening effect is converted into the differentiation of the root locus across different opti
    
[^389]: 《论生长、形态与功能：可复用的调控把手控制表型变异》

    On Growth and Form, and Function: Reusable Regulatory Handles Control Phenotypic Variation

    [https://arxiv.org/abs/2609.29755](https://arxiv.org/abs/2609.29755)

    该研究将低秩适配（LoRA）应用于预训练的神经细胞自动机，证明形态的大尺度连贯变化可以由固定调控网络上低维、可复用且可组合的“调控把手”来参数化控制。

    

    表型转变如何通过底层调控动力学的变化来实现，仍然是发育生物学中的一个核心问题。受达西·汤普森（D'Arcy Thompson）1917年著作《论生长与形态》的启发，我们探究形态的连贯大规模转变是否能够被编码为自组织发育系统的低维调制。我们使用神经细胞自动机（NCAs）作为分布式发育的生物启发模型，其中共享的局部调控网络从单个细胞生长出目标形态。我们将低秩适配（LoRA）应用于预训练的NCAs，把每个适配后的发育程序表示为对固定调控支架的低秩调制。完全生长的二维emoji表型的水平与垂直缩放各自都可以通过秩一适配来实现；它们的线性组合能够参数化地控制表型大小，可泛化到训练分布之外，并能与目标……（原文摘要在此处截断）

    arXiv:2609.29755v1 Announce Type: cross  Abstract: How phenotypic transformations are implemented by changes in underlying regulatory dynamics remains a central question in developmental biology. Inspired by D'Arcy Thompson's 1917 "On Growth and Form", we ask whether coherent large-scale transformations of morphology can be encoded as low-dimensional modulations of a self-organizing developmental system. We use neural cellular automata (NCAs) as bio-inspired models of distributed development, in which a shared local regulatory network grows target morphologies from a single cell. We apply low-rank adaptation (LoRA) to pretrained NCAs, representing each adapted developmental program as a low-rank modulation of a fixed regulatory scaffold. Horizontal and vertical scaling of a fully grown 2D emoji phenotype can each be implemented by rank-one adaptations. Their linear combinations parametrically control phenotype size, generalize beyond the training distribution, and compose with target-s
    
[^390]: 图像保真度不等于场保真度：神经断层扫描中的联合热力学重建与误差定位

    Image Fidelity is Not Field Fidelity: Joint Thermodynamic Reconstruction and Error Localization in Neural Tomography

    [https://arxiv.org/abs/2609.28868](https://arxiv.org/abs/2609.28868)

    该论文提出CoroNeRF方法，通过可微分原子发射渲染器从多视角、多谱线观测中联合重建三维电子密度和温度场，并证明跨随机种子不稳定性可作为推理时无需真值的局部物理场误差指标。

    

    用于科学断层扫描的神经场是从二维图像中优化的，但实际感兴趣的量往往是一个潜在的三维物理场。由于前向映射是多对一的，较低的二维图像误差并不能保证三维物理场的正确性。此外，潜在场在训练过程中不受直接监督，其误差在部署阶段也无法对照真值进行评估。我们开发了CoroNeRF，通过可微分的原子发射渲染器，直接从多视角、多谱线强度中联合优化三维电子密度和温度场。以日冕断层扫描作为受控测试平台，我们评估了物理场的恢复效果，并检验跨随机种子不稳定性是否能够提供一种在推理阶段无需真值的局部物理场误差指标。我们着重强调了以下两个观察结果：（i）图像保真度不等于场保真度：光谱消融实验表明，有限通道的重建可以拟合其可用的观测数据……

    arXiv:2609.28868v1 Announce Type: new  Abstract: Neural fields for scientific tomography are optimized from 2D images, but the actual quantity of interest is often a latent 3D physical field. Because the forward map is many-to-one, low 2D image error need not certify a correct 3D field. Moreover, the latent field is not directly supervised during training, and its error cannot be evaluated against truth at deployment. We develop CoroNeRF to jointly optimize 3D electron density and temperature fields directly from multiview, multiline intensities through a differentiable atomic-emission renderer. Using solar coronal tomography as a controlled testbed, we evaluate physical-field recovery and test whether cross-seed instability provides a ground-truth-free-at-inference indicator of local physical-field error. We underscore the following two observations. (i) Image fidelity is not field fidelity: spectral ablations show that limited-channel reconstructions can fit their available observati
    
[^391]: 基于可微高斯表示的集体动力学学习

    Learning Collective Dynamics with Differentiable Gaussian Representations

    [https://arxiv.org/abs/2609.28405](https://arxiv.org/abs/2609.28405)

    本文提出可微高斯动力学（DGD），通过高斯混合表示、可微聚合和反馈循环三个组件，直接从总体计数数据中端到端学习集体响应动力学，并在真实数据集上取得优于DeepAR改进版本的联合行为预测性能。

    

    arXiv:2609.28405v1 公告类型：新论文 摘要：集体响应取决于个体差异、接触机会以及积累的经验。要从总体计数数据中学习其动力学，需要将群体的响应分布与当前观测及未来行为联系起来。我们提出了可微高斯动力学，它通过三个组件学习这种联系：表示异质响应倾向的高斯混合模型、对接触强度与行为概率的可微聚合，以及更新后续响应的反馈循环。重参数化积分与时间循环机制使总体预测误差能够联合训练分布、观测函数和反馈参数。在KuaiRand-Pure和Online Retail II数据集的四个时间窗口上，DGD相比带有联合行为输出头的DeepAR改进版本，实现了更低的联合行为负对数似然。在Retail 2010中，其一天的行为计数……（原文摘要在此处截断）

    arXiv:2609.28405v1 Announce Type: new  Abstract: Collective responses depend on individual differences, contact opportunities, and accumulated experience. Learning their dynamics from aggregate counts requires connecting a population's response distribution to both current observations and future behavior. We introduce Differentiable Gaussian Dynamics (DGD), which learns this connection through three components: a Gaussian mixture representing heterogeneous response propensities, differentiable aggregation of contact intensity and behavioral probabilities, and feedback recurrence that updates subsequent responses. Reparameterized integration and temporal recurrence let aggregate prediction errors jointly train the distribution, observation functions, and feedback parameters. On four windows from KuaiRand-Pure and Online Retail II, DGD achieves lower joint behavioral negative log-likelihood than a DeepAR adaptation with a joint-behavior head. In Retail 2010, its one-day behavioral-count
    
[^392]: Mamba-3中基于输入依赖低秩更新的非交换状态跟踪

    Non-Commutative State Tracking with Input-Dependent Low-Rank Updates in Mamba-3

    [https://arxiv.org/abs/2609.28273](https://arxiv.org/abs/2609.28273)

    通过在Mamba-3中引入输入依赖的秩一低秩反射更新，实现单个块内的非对角状态转移，从而支持操作顺序至关重要的非交换状态跟踪。

    

    从序列观测中进行状态跟踪可能既需要保留信息，又需要通过组合观测到的操作来更新信息。我们通过引入一个输入依赖的低秩反射项来扩展Mamba-3的对角转移，以支持非交换状态跟踪，即操作顺序至关重要的情形。该秩一更新沿输入依赖的方向耦合状态坐标，使得在单个Mamba-3块内即可实现非对角状态转移。该扩展保留了Mamba-3的指数梯形离散化、旋转位置编码（RoPE）以及读出机制。在训练方面，我们对分块计算进行了适配，以便在每个分块内并行化所提出的递归结构。实验涵盖了具有离散输入的群文字问题和具有连续观测的贝壳游戏（其中策略通过行为克隆进行训练）。在按固定计时条件下依据其出色性能所筛选出的模型中，所提出的模型保持了更高的跟踪（准确率）。

    arXiv:2609.28273v1 Announce Type: cross  Abstract: State tracking from sequential observations can require both retaining information and updating it by composing observed operations. We extend Mamba-3's diagonal transition with an input-dependent low-rank reflection term to support noncommutative state tracking, in which the order of operations matters. The rank-one update couples state coordinates along an input-dependent direction, enabling non-diagonal state transitions within a single Mamba-3 block. The extension preserves Mamba-3's exponential-trapezoidal discretization, rotary embeddings (RoPE), and readout. For training, we adapt chunkwise computation to parallelize the proposed recurrence within each chunk. Experiments cover group word problems with discrete inputs and a shell game with continuous observations, in which a policy is trained by behavioral cloning. Among the models selected for their strong performance under fixed timing, the proposed model maintains higher track
    
[^393]: 通过预测量化代价在部署前选择PTQ配置

    Predicting Quantization Price for Selecting PTQ Configurations Before Deployment

    [https://arxiv.org/abs/2609.28270](https://arxiv.org/abs/2609.28270)

    该论文将权重空间后训练量化（PTQ）重构为部署前配置选择问题，用全精度模型的下游曲率为每层量化配置所诱导的输出误差协方差“定价”，从而在统一框架下于部署前预测并比较不同量化格式、粒度、量化器族、变换和比特位宽配置的优劣。

    

    权重空间的后训练量化（PTQ）必须在量化模型完成并暴露其输出分布漂移之前，就确定有限的格式、粒度、量化器族、变换和比特位宽等选择。现有的PTQ方法能够预测这种性能退化中的重要组成部分，包括重构误差、Hessian敏感度、变换效应和下游损失，但这些指标通常是在固定量化几何结构之后、或在各自独立的配置族内部进行评分的。我们将权重空间PTQ形式化为一个基于“定价层输出误差”的部署前配置选择问题：每个可行的层配置都被视为一个带有部署成本的误差生成器，它会诱导出层输出误差协方差 $\boldsymbol{\Sigma}_l(\alpha_l)$，而全精度模型则通过下游曲率为该协方差定价，即 $\widehat{\rho}_l(\alpha_l)=\frac{1}{2}\operatorname{Tr}(\widehat{\mathbf{H}}_l\,\widehat{\boldsymbol{\Sigma}}_l\cdots)$。（摘要原文在此处截断）

    arXiv:2609.28270v1 Announce Type: new  Abstract: Weight-space post-training quantization (PTQ) must choose finite formats, granularities, quantizer families, transformations, and bits before the completed quantized model reveals its output-distribution drift. Existing PTQ methods predict important pieces of this degradation, including reconstruction error, Hessian sensitivity, transformation effects, and downstream loss, but these pieces are usually scored after fixing the quantization geometry or inside separate configuration families. We formulate weight-space PTQ as pre-deployment configuration selection using priced layer-output error. Each admissible layer configuration is treated as an error generator with a deployment cost, which induces a layer-output error covariance $\boldsymbol{\Sigma}_l(\alpha_l)$, and the full-precision model prices that covariance by downstream curvature, $\widehat{\rho}_l(\alpha_l)=\frac{1}{2}\operatorname{Tr}\left(\widehat{\mathbf{H}}_l\,\widehat{\bolds
    
[^394]: 用于测试时扩展的山峰采样：重复采样、进化与训练的简单且更优的替代方案

    Hill Sampling for Test-Time Scaling: A Simple and Better Alternative to Repeated Sampling, Evolution, and Training

    [https://arxiv.org/abs/2609.25510](https://arxiv.org/abs/2609.25510)

    该论文提出了一种简单的“山峰采样”方法——从冻结的大语言模型中反复采样候选程序编辑并保留当前最优程序作为后续采样的条件，无需复杂的进化搜索或测试时训练，就在圆填充问题上创下新的最先进水平，并在Erdős最小重叠问题上超越了AlphaEvolve。

    

    大型语言模型（LLM）可以通过在测试时投入额外的计算来改进可验证的科学和算法问题的解决方案。最近的系统借助日益复杂的进化搜索框架，或在测试时训练过程中更新模型参数，取得了强劲的成果。我们想探究这些复杂机制中究竟有多少是必要的。我们提出了山峰采样，这是一种简单的程序：从冻结的LLM中反复采样候选程序编辑，保留迄今为止找到的最佳程序，并让所有后续采样都以该程序为条件。我们在圆填充、集合的和/差以及Erdős最小重叠问题上，使用三个开源权重模型对该方法进行了评估。山峰采样在已发表方法中为圆填充问题设立了新的最先进水平，在Erdős最小重叠问题上超越了AlphaEvolve参考结果，并在有限集合的和与差问题上取得了强劲成果。

    arXiv:2609.25510v1 Announce Type: new  Abstract: Large language models (LLMs) can improve solutions to verifiable scientific and algorithmic problems by spending additional computation at test time. Recent systems achieve strong results with increasingly elaborate evolutionary search harnesses or by updating model parameters during test-time training. We ask how much of this machinery is necessary. We introduce Hill Sampling, a simple procedure that repeatedly samples candidate program edits from a frozen LLM, retains the best program found so far, and conditions all subsequent samples on that program. We evaluate the method on circle packing, sums/differences of sets, and Erdos' minimum-overlap problem using three open-weight models. Hill Sampling sets a new state of the art on circle packing among published methods, improves over the AlphaEvolve reference on Erdos' minimum-overlap problem, and achieves strong results on sums and differences of finite sets. The circle-packing and Erdo
    
[^395]: 在道德风险与逆向选择下学习面向公平小农户碳农业的委托-代理合同

    Learning Principal-Agent Contracts for Equitable Smallholder Carbon Farming under Moral Hazard and Adverse Selection

    [https://arxiv.org/abs/2609.20404](https://arxiv.org/abs/2609.20404)

    本研究将面向小农户的碳农业合同设计问题建模为POMDP，利用强化学习学习在道德风险与逆向选择下的动态利润最大化合同，以弥合碳计划难以惠及小农户的现实差距。

    

    农业土壤是一个尚未被开发的主要碳汇，碳农业正在成为挖掘这一潜力的有前景的做法。主导南亚和撒哈拉以南非洲农业的小农户是通过碳农业扩大气候减缓规模的关键。具有讽刺意味的是，现实世界中的碳计划在很大程度上未能惠及他们。我们通过合同设计的视角研究这一重要差距。一个聚合商向异质性的小农户群体提供单一的组合合同，这些小农户拥有私人的采用成本（逆向选择）并付出不可观察的努力（道德风险），农艺结果随多个季节不断演变。我们将这一动态演变的合同问题表述为部分可观测马尔可夫决策过程（POMDP），并使用强化学习来学习动态的利润最大化合同。我们分析了聚合商在各种条件下的表现。我们发现，利润最大化的聚合商不仅仅继承了排他性……（摘要原文在此处截断）

    arXiv:2609.20404v1 Announce Type: new  Abstract: Agricultural soils are a major untapped carbon sink. Carbon farming is emerging as a promising practice for tapping this potential. Smallholder farmers, who dominate agriculture across South Asia and sub-Saharan Africa, are key to scaling climate mitigation via carbon farming. It is ironic that real-world carbon programs largely fail to reach them. We study this important gap through the lens of contract design. An aggregator offers a single pooled contract to a heterogeneous population of smallholder farmers who have private adoption costs (adverse selection) and exert unobserved effort (moral hazard), with agronomic outcomes evolving over multiple seasons. We formulate this evolving contracting problem as a POMDP and use reinforcement learning to learn a dynamic profit-maximising contract. We analyse the performance of the aggregator under various conditions. We find that a profit-maximising aggregator does not merely inherit the exclu
    
[^396]: ReLU神经网络对光滑泛函算子的逼近：维度衰减与误差分析

    ReLU Neural Network Approximation to Smooth Functional Operator: Dimensional Decay and Error Analysis

    [https://arxiv.org/abs/2609.15355](https://arxiv.org/abs/2609.15355)

    本文通过结合坐标截断、各向异性分割与局部泰勒逼近的构造性分析，证明在广义指数坐标衰减条件下，深度ReLU神经网络对无穷维希尔伯特空间上光滑泛函的一致逼近误差上界与基于伪维数的下界相匹配。

    

    我们研究了深度ReLU神经网络对无穷维可分离希尔伯特空间上光滑标量值泛函的一致逼近。将泛函输入写为 $X(t)=\sum_{d\geq1}\xi_d\nu_d(t)$，我们通过 $w_ds_d$ 来量化坐标 $d$ 的重要性，其中 $s_d$ 界定相应基函数得分的幅值，$w_d$ 控制目标泛函的方向性Fréchet敏感度。我们的构造性分析结合了坐标截断、各向异性分割、局部泰勒逼近和ReLU网络实现，同时允许保留坐标之间的无限制交互作用。我们建立了一致逼近误差的一般非渐近上界，以及最坏情形逼近误差的基于伪维数的补充下界。在广义指数坐标衰减 $w_ds_d\asymp\exp(-cd^\rho)$（其中 $\rho>0$）的条件下，上界与下界相匹配……

    arXiv:2609.15355v1 Announce Type: cross  Abstract: We study the uniform approximation of smooth scalar-valued functionals on an infinite-dimensional separable Hilbert space by deep ReLU neural networks. Writing the functional input as $X(t)=\sum_{d\geq1}\xi_d\nu_d(t)$, we quantify the importance of coordinate $d$ through $w_ds_d$, where $s_d$ bounds the magnitude of the corresponding basis score and $w_d$ controls the directional Fr\'echet sensitivity of the target functional. Our constructive analysis combines coordinate truncation, anisotropic partitioning, local Taylor approximation, and ReLU network realization, while allowing unrestricted interactions among the retained coordinates. We establish a general nonasymptotic upper bound for the uniform approximation error and a complementary pseudo-dimension-based lower bound for the worst-case approximation error. Under generalized exponential coordinate decay $w_ds_d\asymp\exp(-cd^\rho)$, with $\rho>0$, the upper and lower bounds matc
    
[^397]: 基于预测步长分辨归因的时间序列预测解释

    Explaining Time Series Forecasting with Horizon-Resolved Attribution

    [https://arxiv.org/abs/2609.12639](https://arxiv.org/abs/2609.12639)

    该论文提出HRX即插即用框架，通过在时间序列预测解释中引入预测步长维度，为每个预测步骤生成独立的重要性归因图，突破了传统方法假设所有预测步骤依赖相同过去值的局限。

    

    时间序列（TS）模型解释领域的最新进展产生了一些能够识别预测依赖于哪些过去值的方法。然而，大多数现有方法仅返回一个单一的重要性向量，假设每个预测步骤都依赖于相同的过去值。在本文中，我们证明了这一假设并不成立，因为不同的预测步骤依赖于不同的过去值。基于这一观察，我们提出了Horizon-Resolved eXplanation（HRX），它在解释中增加了一个预测步长（horizon）维度，使得每个预测步骤都拥有自己的重要性图。HRX是一个简单而有效的即插即用框架，包含三个组件：1）一个估计器，能够从任何可微的预测模型中读出这些重要性图，而无需修改时间序列主干网络；2）一个评估协议，通过测量移除重要性图中排名最高的输入时单个预测步骤的变化程度来验证预测步长维度的有效性；3）一个排序准则……（原文摘要在此处截断）

    arXiv:2609.12639v1 Announce Type: new  Abstract: Recent advances in explaining time series (TS) models have produced methods that identify which past values a prediction depends on. However, most existing methods return a single importance vector, assuming that every predicted step depends on the same past values. In this paper, we show that this assumption does not hold, as different forecast steps depend on different past values. Motivated by this observation, we propose Horizon-Resolved eXplanation (HRX), which adds a horizon axis to the explanation, so that every forecast step receives its own importance map. HRX is a simple yet effective plug-in framework with three components: 1) an estimator that reads these maps out of any differentiable forecaster without modifying the TS backbone, 2) an evaluation protocol that validates the horizon axis by measuring how much a single forecast step changes when the inputs an importance map ranks highest are removed, and 3) a rank criterion th
    
[^398]: 超越任务成功：感知退化下世界模型规划的阶段性可靠性

    Beyond Task Success: Stage-Wise Reliability of World Model Planning under Sensing Degradation

    [https://arxiv.org/abs/2609.07126](https://arxiv.org/abs/2609.07126)

    本文通过对世界模型规划器施加10种感知退化并进行跨阶段配对评估，揭示感知扰动的影响在表示、预测、规划偏好和物理结果各阶段间并非均匀传递，因此仅凭任务成功无法可靠评估世界模型规划的抗扰性能。

    

    在世界模型规划中，感知输入需要经过编码器和预测器才能影响规划器的决策，因此仅凭最终任务成功无法揭示感知扰动在流水线中的何处衰减或持续。我们对一个世界模型规划器施加10种视觉和时间维度的感知退化，并通过对相同的50个任务进行配对评估，追踪这些退化在表示、未来预测、规划器偏好和物理结果等各阶段的影响。研究发现，退化的相对影响在各阶段之间并未保持一致：较大的表示偏移可能在下游衰减，而较小的初始偏移却可能持续影响到最终结果，且内部响应的排序与物理结果的排序并不直接对应。时间维度的退化也表现出独特的模式：即使观察历史的整体变化相似，响应也会因受损信息的位置以及规划器实际接触到的信息不同而产生显著差异。这种非均[摘要在此处截断]

    arXiv:2609.07126v1 Announce Type: cross  Abstract: In world model planning, sensing inputs pass through an encoder and predictor before affecting planner decisions, so final task success alone cannot reveal where sensing disturbances attenuate or persist in the pipeline. We apply 10 visual and temporal sensing degradations to a world model planner and track their effects across representation, future prediction, planner preference, and physical outcome using paired evaluation on the same 50 tasks. The relative impact of degradations was not preserved across stages: large representation shifts could attenuate downstream, while smaller initial shifts could persist to the outcome, and internal-response ordering did not directly match physical-outcome ordering. Temporal degradations also showed distinct patterns: even with similar overall changes in observation history, responses differed substantially with the location of corrupted information and the planner's actual exposure. This non-u
    
[^399]: 推进（决策）边界：在联邦学习中动态校准差分隐私噪声以提升可解释性

    Pushing the (Decision) Boundaries: Dynamically Calibrating Differentially Private Noise to Explainability in Federated Learning

    [https://arxiv.org/abs/2609.03851](https://arxiv.org/abs/2609.03851)

    提出XCal-FL算法，通过预测logit变化、反事实边距和显著性集中度三种互补信号，在联邦学习训练过程中动态校准差分隐私噪声，在保护隐私的同时保持模型解释的保真度。

    

    采用差分隐私（DP）的联邦学习（FL）在分布式机器学习中被日益广泛地采用，以保护数据机密性。然而，DP噪声会扭曲学习到的表示并降低解释的保真度，这限制了差分隐私联邦学习在需要可信解释的场景（如辅助临床诊断）中的应用。先前的工作使用静态特征重要性信号来调整DP噪声，这将可解释性局限于事后分析，且无法在训练过程中根据解释质量进行噪声校准。我们提出了XCal-FL，这是一种面向跨筒仓（cross-silo）联邦学习中图像分类任务的闭环、可解释性驱动的本地训练算法，它基于三种互补信号动态校准DP噪声：（1）预测logit变化，衡量对模型置信度的因果影响；（2）反事实边距，捕捉决策边界敏感性；（3）显著性集中度，量化模型关注的空间一致性……（原文摘要截断）

    arXiv:2609.03851v1 Announce Type: new  Abstract: Federated Learning (FL) with Differential Privacy (DP) is increasingly adopted to preserve data confidentiality in distributed machine learning. However, DP noise distorts learned representations and degrades explanation fidelity, limiting differentially private FL where trustworthy explanations are required, such as assistive clinical diagnosis. Prior work adapted DP noise with static feature-importance signals, restricting explainability to post hoc analysis and precluding noise calibration to explanation quality during training. We propose XCal-FL, a closed-loop, explainability-driven local training algorithm for image classification in cross-silo FL that dynamically calibrates DP noise from three complementary signals: (1) prediction logit variations, measuring causal influence on model confidence, (2) counterfactual margins, capturing decision-boundary sensitivity, and (3) saliency concentration, quantifying spatial coherence of mod
    
[^400]: 通过智能体原生可复用工具原语实现LLM工具使用中的Harness工程

    Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives

    [https://arxiv.org/abs/2609.01736](https://arxiv.org/abs/2609.01736)

    提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。

    

    增强了外部工具的大型语言模型（LLM）在解决复杂现实任务方面已展现出卓越能力。然而，现有方法面临两个关键挑战：由工具输出类型和API模式不兼容导致的脆弱的多步与多轮推理，以及在大规模工具目录下的性能下降。为解决这些问题，我们提出了**工具原语**，这一设计以自然语言作为工具调用的接口，取代了僵化的基于API模式的调用方式，其中每个工具都被封装了一个LLM接口，在内部处理模式解析与执行，从而实现工具之间的自然通信，支持嵌套和多轮工具调用。基于工具原语，我们构建了**ToolFace**，一个包含25,519个函数的集中式仓库，LLM可以在推理时从中动态检索仅相关的工具，从而无需枚举原始API模式……（摘要原文在此处被截断）

    arXiv:2609.01736v1 Announce Type: cross  Abstract: Large language models (LLMs) augmented with external tools have demonstrated remarkable capability in solving complex real-world tasks. However, existing approaches suffer from two key challenges: brittle multi-step and multi-turn reasoning caused by incompatible tool output types and API schemas, and performance degradation under large tool catalogues. To address these, we introduce \textbf{Tool Primitives}, a design that replaces rigid API schema-based invocation with natural language as the interface for tool calling, where each tool is wrapped with an LLM interface that handles schema resolution and execution internally, enabling natural inter-tool communication for nested and multi-turn tool calling. Building on Tool Primitives, we host \textbf{ToolFace}, a centralized repository of 25,519 functions from which LLMs dynamically retrieve only the relevant tools at inference time, eliminating the need to enumerate raw API schemas in 
    
[^401]: 面向滞后容忍分布式计算的流形感知通用编码计算

    Manifold-Aware General Coded Computing for Straggler-Resilient Distributed Computing

    [https://arxiv.org/abs/2609.00552](https://arxiv.org/abs/2609.00552)

    该论文提出一种流形感知的通用编码计算方法，通过在码设计中保留并利用输入数据的内在结构（而非像传统信源编码那样消除结构），实现抗滞后节点的分布式计算。

    

    现有的编码计算设计并未显式地利用输入数据的内在结构。在通信系统中，统计结构和冗余通常在应用信道编码之前通过信源编码（或压缩）予以去除。然而，这一原则并不能直接移植到编码计算中。在许多计算任务中，尤其是在机器学习中，数据的结构恰恰是计算试图利用以推断输出或学习有意义模式的关键所在。因此，编码计算方案应当在码设计中保留并利用这种结构，而不是通过信源编码将其忽略或消除。这一观察启发了对码构造的一种不同视角。在许多信道编码方案（如里德-所罗门码）中，编码符号是通过在选定点上评估一个低维代数表示而生成的。相比之下，许多高维……

    arXiv:2609.00552v1 Announce Type: new  Abstract: Existing coded-computing designs do not explicitly exploit the intrinsic structure of the input data. In communication systems, statistical structure and redundancy are often removed through source coding (or compression) before channel coding is applied. This principle, however, does not transfer directly to coded computation. In many computational tasks, particularly in machine learning, the structure of the data is precisely what the computation seeks to exploit to infer outputs or learn meaningful patterns. Consequently, coded-computing schemes should preserve and leverage this structure in their code design, rather than ignoring or eliminating it through source coding.   This observation motivates a different perspective on code construction. In many channel-coding schemes, such as Reed-Solomon codes, coded symbols are generated by evaluating a low-dimensional algebraic representation at selected points. In contrast, many high-dimen
    
[^402]: 所走之路：优化器在稳定性边缘的作用

    The Road Taken: The Role of Optimizers at the Edge of Stability

    [https://arxiv.org/abs/2608.18415](https://arxiv.org/abs/2608.18415)

    本文提出了一种新的稳定性阈值公式，基于方向Hessian和梯度对齐分数，而非最大曲率模式，以更准确地描述优化器在稳定性边缘的行为。

    

    arXiv:2608.18415v1 公告类型：新 摘要：稳定性边缘是指基于梯度的优化器在深度学习中的一种现象，其中损失的Hessian特征值在经典下降引理预测不稳定的阈值之上保持稳定。先前的工作将稳定性边缘与最大Hessian特征值及学习率相关联。然而，我们观察到许多一阶方法，包括梯度下降，显著违反这些理论预测的稳定性界限，偏差因子高达$\times 21.1$。此外，这种偏差具有系统性，且高度依赖于底层优化器，这并未被先前公式所捕捉。这要求对稳定性阈值进行新的表述，我们基于方向Hessian和相对于优化器实际更新步骤的梯度对齐分数来推导，而非最大曲率模式。我们新公式对可实现稳定性的描述更准确。

    arXiv:2608.18415v1 Announce Type: new  Abstract: The edge of stability refers to a phenomenon in deep learning with gradient-based optimizers where the Hessian eigenvalues of the loss remain stable above a threshold that the classical descent lemma predicts to be unstable. Previous works formulate the edge of stability with respect to the maximum Hessian eigenvalue and the learning rate. However, we observe that many first-order methods, including gradient descent, significantly violate the stability bound predicted by these theories by a factor as large as $\times 21.1$. Moreover, this deviation turns out to be systematic and highly dependent on the underlying optimizer, which is not captured by previous formulations. This calls for a new formulation of the stability threshold, which we derive from the directional Hessian and the gradient-alignment score with respect to the actual update taken by the optimizer, rather than the maximum curvature mode. Our new formulation of the realize
    
[^403]: 通过激活引导剪枝实现跨模型规模的无训练知识迁移

    Training-Free Knowledge Transfer Across Model Scales through Activation-Guided Pruning

    [https://arxiv.org/abs/2608.13596](https://arxiv.org/abs/2608.13596)

    本文提出激活引导的剪枝合并框架（APM），无需训练即可通过任务条件激活图选择供体模型的关键部分并注入受体，实现跨模型规模的高效知识迁移。

    

    异构模型融合旨在结合在任务、初始化、架构或规模上有所不同的模型。我们研究了一个尚未充分探索的跨规模设置：在存在显著架构不匹配的情况下，用更强的供体模型改进较小的受体语言模型。我们探究是否可以在没有显式神经元级语义对齐的情况下转移有用能力。基于将大型模型截断为较小架构并注入微小混合权重即可改善受体的观察，我们提出了激活-剪枝-合并（APM），一种用于跨规模融合的激活引导框架。APM在供体上构建任务条件激活图，选择显著层、隐藏维度、注意力头和MLP神经元，将其剪枝为受体架构，并使用微插值系数将所得供体切片注入原始受体。这一公式将...

    arXiv:2608.13596v1 Announce Type: cross  Abstract: Heterogeneous model fusion seeks to combine models that differ in tasks, initializations, architectures, or scales. We study an underexplored cross-scale setting: improving a small recipient language model with a stronger donor despite substantial architectural mismatch. We ask whether useful capabilities can be transferred without explicit neuron-wise semantic alignment. Building on the observation that truncating a large model to a smaller architecture and injecting it with a tiny mixing weight can already improve the recipient, we propose Activation-Prune-Merge (APM), an activation-guided framework for cross-scale fusion. APM constructs task-conditioned activation maps on the donor, selects salient layers, hidden dimensions, attention heads, and MLP neurons to prune it to the recipient architecture, and injects the resulting donor slice into the original recipient using a micro interpolation coefficient. This formulation treats the 
    
[^404]: FLARE++：具有动态注意力路由的低秩注意力机制

    FLARE++: Low-rank attention with dynamic attention routing

    [https://arxiv.org/abs/2608.11519](https://arxiv.org/abs/2608.11519)

    FLARE++通过动态输入条件路由取代固定潜在查询，实现了低秩注意力，在保持线性复杂度的同时提升了对输入的自适应性。

    

    arXiv:2608.11519v1 公告类型：新论文 摘要：全自注意力是不规则域上偏微分方程代理模型的强大令牌混合器，但其二次复杂度限制了其在高分辨率问题中的应用。诸如快速低秩注意力路由引擎（FLARE）之类的高效潜在注意力模型通过将所有N个令牌路由到M << N个学习的潜在查询来避免这种成本，但这些查询是参数：一旦训练完成，相同的学习查询模板服务于每个输入。我们通过FLARE++（一种具有动态令牌路由的低秩注意力架构）消除了这一限制。FLARE++重用FLARE自身的编码器来构建其路由查询：学习到的潜在种子驱动一次额外的编码调用，将N个输入令牌收集到M个输入条件查询中，然后这些查询决定相同令牌如何被压缩和重新分布。这保留了FLARE的显式低秩分解和线性O(NM)复杂度，并用标准缩放点积注意力表达了完整的路由操作。

    arXiv:2608.11519v1 Announce Type: new  Abstract: Full self-attention is a strong token mixer for PDE surrogates on irregular domains, but its quadratic cost limits its use on high-resolution problems. Efficient latent-attention models such as the Fast Low-rank Attention Routing Engine (FLARE) avoid that cost by routing all N tokens through M << N learned latent queries, but those queries are parameters: once trained, the same learned query templates serve every input. We remove this restriction with FLARE++, a low-rank attention architecture with dynamic token routing. FLARE++ reuses FLARE's own encoder to build its routing queries: learned latent seeds drive one extra encode call that gathers the N input tokens into M input-conditioned queries, and those queries then determine how the same tokens are compressed and redistributed. This preserves FLARE's explicit low-rank factorization and linear O(NM) complexity, and expresses the complete routing operation with standard scaled dot-pro
    
[^405]: 众包收入地理：利用谷歌地图兴趣点作为巴西圣保罗市以下层级收入估算的高频代理指标

    Crowd-Sourced Geographies of Income: Using Google Maps Points of Interest as High-Frequency Proxies for Sub-Municipal Income Estimation in Sao Paulo, Brazil

    [https://arxiv.org/abs/2608.07871](https://arxiv.org/abs/2608.07871)

    该研究证明谷歌地图众包兴趣点的构成可以作为巴西圣保罗普查区家庭收入的高频、低成本估算代理，最优模型的R²达到0.66，且收入信号集中于少数典型的POI组合模式。

    

    市以下层级的准确收入数据有助于城市规划和社会项目的资源分配。在巴西，这类数据来自十年一次的人口普查，两次更新之间存在较大的时间空缺。本研究评估了众包的谷歌地图兴趣点（POI）构成能否作为圣保罗各普查区平均家庭收入的高频、低成本代理指标。我们用POI构成来表示每个普查区，并使用主成分分析和非负矩阵分解（NMF）进行降维。在采用防数据泄漏的空间验证方案下，我们训练了一系列回归模型，发现表现最佳的模型在留出的测试普查区上达到了0.66的R²。使用五个NMF成分的模型与使用完整计数向量的模型表现相当，这表明收入信号集中在少数反复出现的POI原型中。留出样本的残差显著聚集于……（摘要原文在此处被截断）

    arXiv:2608.07871v2 Announce Type: replace-cross  Abstract: Accurate income data at a sub-municipal level assists urban planning and the allocation of social programmes. In Brazil, this data comes from a decennial census, leaving large gaps between updates. In this work, we assess whether the composition of crowd-sourced Google Maps Points of Interest (POIs) can serve as a high-frequency, low-cost proxy for average household income in S\~ao Paulo's census sectors. We represent each sector by its POI composition, reduced using principal component analysis and non-negative matrix factorisation. Using a data-leakage-aware spatial validation scheme, we then train a sweep of regression models and find the best-performing model achieves an $R^2$ of 0.66 on the held-out test sectors. Models using five NMF components perform comparably to those with the full count vector, suggesting income signal concentrates in a few recurring POI archetypes. Held-out residuals are significantly clustered in a
    
[^406]: 潜在通信何时有价值？多智能体大语言模型中继KV缓存因果审计

    When Does Latent Communication Pay? A Causal Audit of Relayed KV Caches in Multi-Agent LLMs

    [https://arxiv.org/abs/2608.04893](https://arxiv.org/abs/2608.04893)

    本文通过因果审计揭示，多智能体LLM中继KV缓存的性能收益仅当接收者需要发送者的私有信息时显著，否则其效果与随机缓存等价。

    

    arXiv:2608.04893v2 公告类型：替换-交叉 摘要：多智能体大语言模型系统通过中继键值缓存而非文本进行通信，并将其性能提升归功于交换的“潜在思维”。这种归因是对中继哪个示例的缓存的主张，而不仅仅是对存在中继这一事实的声明。我们在已发布的系统中对此进行因果审计。我们将缓存替换为错乱（不匹配示例）、零化以及矩匹配的随机对应物，并在两种制度下进行测试，这两种制度由接收者是否需要发送者的私有信息来定义。在需要私有信息的情况下，测试结果达到上限：在主骨干上，回答无关的中继对比结果为100%对23-25%，这一对比在三个模型家族、五个检查点以及一个散文文档问答表面上得到复现。在不需要私有信息的情况下，预先注册的五种子协议确立了在2.8个点内的等价性，该边界锚定于被审计系统报告的性能提升，通过Holm校正的TOST在GSM8K和ARC-Challenge上跨三个Qwen3规模以及在MedQA 8B上进行（一个单元显示轻微检测到的差异）。

    arXiv:2608.04893v2 Announce Type: replace-cross  Abstract: Multi-agent LLM systems relay key-value caches instead of text and credit their gains to exchanged "latent thoughts". That credit is a claim about which example's cache is relayed, not merely that one is. We audit it causally in released systems. The cache is replaced with deranged (mismatched-example), zeroed, and moment-matched random counterparts, under two regimes defined by whether the receiver needs the sender's private information. Where it does, the battery reads ceiling: 100% against 23-25% for answer-irrelevant relays on the primary backbone, a contrast replicated across three families, five checkpoints, and a prose document-QA surface. Where it does not, a pre-registered five-seed protocol establishes equivalence within 2.8 points, a margin anchored to the audited system's reported gain, under Holm-corrected TOST on GSM8K and ARC-Challenge across three Qwen3 scales and on MedQA at 8B (one cell shows a small detected 
    
[^407]: 单一QK通道，多种来源：追踪低精度注意力崩塌

    One QK Channel, Many Sources: Tracing Low-Precision Attention Collapse

    [https://arxiv.org/abs/2608.02091](https://arxiv.org/abs/2608.02091)

    本文通过在注意力内外不同来源之间移动受控误差的因果实验，发现无论低精度故障源自何处，崩塌都经由同一QK通道发生，且仅修正QK即可在故障持续存在的情况下保持训练稳定，从而揭示了“故障来源不等于失败通道”的来源-通道分离现象。

    

    bfloat16精度的变换器可以正常训练，然后突然崩塌。先前的工作将崩塌与结构化注意力误差联系起来，并表明QK归一化能破坏这些误差的复合累积。不同的低精度误差会触发相同的崩塌，这就留下了一个疑问：是每种误差都需要在其源头处分别修复，还是可以阻断一条共享的通路。我们将复现出的GPT-2级别崩塌背后的故障隔离到streaming-softmax累加器中——在该处fp32流式核心可以修复故障——并将其转化为一种能在不同来源之间移动受控误差的检测方法。利用该方法，我们发现放置在注意力之外的误差仍然会驱动相同的QK谱失控，而且即使故障保持活跃，仅修正QK就能维持训练稳定。这是一种来源-通道分离：故障来源并非失败通道。该结论在所测试的各类架构和规模上均成立，并在第二种GPU架构上得到复现。作为一种因果探针，将每次更新投影到（原文在此处截断）

    arXiv:2608.02091v2 Announce Type: replace  Abstract: A bfloat16 transformer can train normally, then collapse abruptly. Prior work links collapse to structured attention errors and shows QK normalization disrupts their compounding. Distinct low-precision errors trigger the same collapse, leaving unclear whether each needs a fix at its source or one shared route can be blocked instead. We isolated the fault behind a reproduced GPT-2-class collapse to the streaming-softmax accumulator, where an fp32 streaming core repairs it, and turned it into an assay for moving a controlled error across sources. Using it, we found that errors placed outside attention still drove the same QK spectral runaway, and that correcting only QK kept training stable while the fault stayed active. This is a source-channel dissociation: fault source is not failure channel. It held across tested architectures and scales, and reproduced on a second GPU architecture. As a causal probe, projecting each update off the
    
[^408]: FedGD：面向个性化奖励建模的组去偏联邦学习

    FedGD: Group-Debiased Federated Learning for Personalized Reward Modeling

    [https://arxiv.org/abs/2608.01556](https://arxiv.org/abs/2608.01556)

    该论文提出FedGD方法，证明在平衡偏好组条件下，无需按组分别初始化训练，单一FedAvg共享模型凭借其初始化的平坦性，仅需少量本地优化步骤即可个性化并超越为各偏好组单独训练的奖励模型。

    

    大语言模型日益通过奖励建模与人类偏好进行对齐，但用户偏好数据较为敏感，通常无法集中化处理。联邦学习在保持此类数据本地存储的同时学习一个共享的初始奖励模型，之后通过本地微调为每个客户端实现个性化。由于用户常常对同一对回复给出相反的标签，现有的联邦方法通过聚类相似客户端并为每组训练一个奖励模型来应对偏好异质性，其假设是每个组都需要各自的初始化。我们证明这一假设是不必要的。在偏好组平衡的情况下，单个FedAvg模型尽管起始准确率接近随机，但仅经过几次本地优化步骤后就能超越分别为每个真实组训练的奖励模型。我们将这一现象归因于共享初始化的平坦性：对所有客户端进行平均……（摘要在此处被截断）

    arXiv:2608.01556v2 Announce Type: replace-cross  Abstract: Large language models are increasingly aligned to human preferences via reward modeling, but user preference data are sensitive and often cannot be centralized. Federated learning keeps such data local while learning a shared initial reward model, which is later personalized for each client through local fine-tuning. Because users often assign opposite labels to the same pair of responses, existing federated methods address preference heterogeneity by clustering similar clients and training one reward model per group, assuming that each group requires its own initialization. We show that this assumption is unnecessary. Under balanced preference groups, a single FedAvg model, despite starting at nearly random accuracy, surpasses reward models trained separately for each ground-truth group after only a few local optimization steps. We attribute this phenomenon to the flatness of the shared initialization: averaging across all cli
    
[^409]: AutoCause：一个自动化环境时间序列因果发现中专家决策的Python框架

    AutoCause: A Python framework that automates expert decisions in environmental time series causal discovery

    [https://arxiv.org/abs/2608.00198](https://arxiv.org/abs/2608.00198)

    AutoCause是一个开源Python框架，通过自动化并记录环境时间序列因果发现中的各类专家决策（如方法选择、统计检验和证据解读），使不同数据集上的因果图结果可比较、可复现且可审计。

    

    从环境时间序列中进行因果发现需要专家就方法选择、条件独立性检验、滞后阶数、样本量充分性、多重检验控制以及证据解读等问题做出决策。这些决策在不同数据集上应用不一致时，会产生无法比较、复现或审计的因果图。我们提出了AutoCause，这是一个开源的Python工作流，它记录每一项决策、从扩展的因果审计模块中推导默认设置，并允许基于领域知识的自定义覆盖。该工作流封装了四种成熟的因果发现方法，涵盖Granger类、基于噪声类和基于约束类的方法家族，并辅以一个信息论筛选方法，同时加入非因果参考模型，并根据支持该链接的方法数量对因果链接进行分级。在来自DGP-Atlas、TimeGraph以及基于拓扑结构衍生的CausalRivers参考数据的145个数据集上，这些方法各自恢复了参考因果图的互补部分。获得多数方法支持的链接……（摘要在此处被截断）

    arXiv:2608.00198v2 Announce Type: replace  Abstract: Causal discovery from environmental time series requires expert decisions about method choice, conditional-independence tests, lag horizons, sample-size adequacy, multiple-testing control, and evidence interpretation. Applied inconsistently across datasets, these choices produce graphs that cannot be compared, reproduced, or audited. We present AutoCause, an open-source Python workflow that records each decision, derives defaults from an extended causal-audit module, and admits domain-informed overrides. The workflow wraps four established causal-discovery methods spanning the Granger, noise-based, and constraint-based families together with an information-theoretic screen, adds non-causal reference models, and grades links by method-count support. On 145 datasets from DGP-Atlas, TimeGraph, and a topology-derived CausalRivers reference, the methods recover complementary parts of the reference graphs. Links supported by the majority a
    
[^410]: MobiWave：面向调度的图小波与漂移引导的选择性优化用于自动驾驶车队再平衡

    MobiWave: Dispatch-Oriented Graph Wavelets and Drift-Guided Selective Optimization for Autonomous Fleet Rebalancing

    [https://arxiv.org/abs/2607.24365](https://arxiv.org/abs/2607.24365)

    提出MobiWave框架，通过面向调度的多尺度图小波模块分离并按价值加权不同尺度的交通模式，并结合漂移引导的层选择性优化，实现自动驾驶车队再平衡策略在出行漂移下的高效可靠适应。

    

    自动驾驶车队使出行平台能够直接协调空闲车辆，从而使车队级别的再平衡成为可能。然而，两个障碍限制了其可靠部署：重叠的区域与局部交通模式可能掩盖对调度仍然有用的道路，而出行漂移可能使训练好的策略变得不可靠。现有的空间聚合方法会混合这些模式，而基于有限的近期数据更新所有参数成本高昂，且可能损害稳定的已有知识。我们提出了MobiWave框架，它将面向调度的多尺度图小波模块与漂移引导的层选择性优化相结合。前一个模块通过分离图频率模式，并根据每个尺度对需求预测和可行再平衡的价值进行加权，解决了表示学习的挑战。DGLS通过测量调度加权谱漂移，在资源受限的条件下选择受影响的层进行更新，解决了适应性的挑战。

    arXiv:2607.24365v2 Announce Type: replace  Abstract: Autonomous fleets enable mobility platforms to coordinate idle vehicles directly, making fleet-wide rebalancing possible. However, two obstacles limit reliable deployment: overlapping regional and local traffic patterns can hide roads that remain useful for dispatch, and mobility drift can make a trained policy unreliable. Existing spatial aggregation mixes these patterns, while updating all parameters from limited recent data is costly and can damage stable knowledge. We propose MobiWave, a framework that connects a dispatch-oriented multi-scale graph wavelet module with Drift-Guided Layer-Selective Optimization (DGLS). The first module addresses the representation challenge by separating graph-frequency patterns and weighting each scale according to its value for demand prediction and feasible rebalancing. DGLS addresses the adaptation challenge by measuring Dispatch-weighted Spectral Drift, selecting affected layers within a resou
    
[^411]: PathRIR：物理引导的声学路径选择与晚期尾部补偿，用于快速房间脉冲响应模拟

    PathRIR: Physics-Guided Acoustic Path Selection and Late-Tail Compensation for Fast Room Impulse Response Simulation

    [https://arxiv.org/abs/2607.23293](https://arxiv.org/abs/2607.23293)

    该论文提出了一种物理引导的快速RIR模拟框架，通过剪枝不重要的镜像源路径并利用轻量级补偿网络预测晚期尾部能量，在保持物理可解释性的同时显著提升计算效率。

    

    基于镜像源法（ISM）的房间脉冲响应（RIR）模拟是一种有用且物理可解释的声学场景建模工具，但随着反射阶数和房间复杂度的增加，全阶ISM的计算成本变得昂贵。我们提出了一种物理引导的快速RIR模拟框架，该框架保留了ISM的几何结构，同时学习在在线遍历过程中仅保留声学上重要的镜像源路径。为了恢复剪枝移除的能量，所提出的PathRIR使用一个轻量级补偿多层感知器来预测缺失的晚期尾部能量包络，并生成一个遵循该包络的补偿尾部。在非规则三维房间上的实验表明，与全阶ISM模拟器相比，PathRIR减少了镜像源计算并提高了运行效率，同时实现了低波形和衰减相关误差。消融结果显示，添加补偿尾部显著改善了晚期混响的保真度。

    arXiv:2607.23293v2 Announce Type: replace-cross  Abstract: Image-source-method (ISM)-based room impulse response (RIR) simulation is a useful and physically interpretable tool for acoustic scene modeling, but full-order ISM becomes computationally expensive as the reflection order and room complexity increase. We propose a physics-guided framework for fast RIR simulation that preserves the geometric structure of ISM while learning to retain only acoustically important image-source paths during online traversal. To recover energy removed by pruning, the proposed PathRIR uses a lightweight compensation multilayer perceptron to predict the missing late-tail energy envelope and generate a compensation tail whose energy follows that envelope. Experiments on irregular 3D rooms show that PathRIR reduces image-source computation and improves runtime efficiency over a full-order ISM simulator, while achieving low waveform- and decay-related errors. Ablation results show that adding the compensa
    
[^412]: 揭示语言模型中的潜在推理策略

    Uncovering Latent Reasoning Strategies in Language Models

    [https://arxiv.org/abs/2607.17674](https://arxiv.org/abs/2607.17674)

    该论文提出一种潜变量分解方法，通过路由器将输入映射到潜在推理策略、由生成器按策略条件生成响应，从而将语言模型隐式纠缠的响应分布分解为显式的策略条件表示，并针对生成器不依赖潜在变量而导致的后验坍缩问题给出解决方案。

    

    在推理任务上训练的语言模型 $p_\theta(y \mid x)$ 会学会通过多种不同的策略来解决问题，然而这些策略是隐式的，并纠缠在模型的响应分布之中。我们研究如何将给定预训练语言模型的响应分布分解为一种结构化的、以策略为条件的表示。具体而言，我们学习一个潜变量分解 $p_\theta(y\mid x) \leadsto (r_\phi(z \mid x), g_\phi(y \mid x, z))$，其中路由器 $r$ 将每个输入映射到潜在策略 $z$ 上的一个分布，而生成器 $g$ 在该策略条件下生成响应。一个关键挑战在于，生成器由基础模型初始化而来，即使不使用 $z$ 也已经能够表示 $p_\theta(y\mid x)$。因此，标准变分推断不会激励模型通过 $z$ 传递信息，并可能导致严重的后验坍缩。为解决这一问题，我们提出……（摘要在此处截断）

    arXiv:2607.17674v2 Announce Type: replace-cross  Abstract: A language model $p_\theta(y | x)$ trained on reasoning tasks learns to solve problems via multiple distinct strategies, yet these strategies are implicit and entangled within the model's response distribution. We study the problem of decomposing the response distribution of a given pretrained language model into a structured, strategy-conditioned representation. Specifically, we learn a latent-variable factorization $p_\theta(y| x) \leadsto (r_\phi(z | x), g_\phi(y | x, z))$, where a router $r$ maps each input to a distribution over latent strategies $z$ and a generator $g$ produces the response conditioned on that strategy. A key challenge is that the generator, initialized from the base model, already represents $p_\theta(y|x)$ without using $z$. Standard variational inference therefore gives the model no incentive to route information through $z$ and can yield a severe form of posterior collapse. To address this, we propose
    
[^413]: 保序保形推断

    Isotonic Conformal Inference

    [https://arxiv.org/abs/2607.16675](https://arxiv.org/abs/2607.16675)

    提出保序保形推断统一框架，利用保序预测器的水平集结构计算局部化保形分位数与p值，在预测和多重筛选任务中提供有限样本覆盖与错误率保证，同时避免反复的保序重拟合。

    

    总体偏差较小的预测器，在以其预测值为条件时仍可能表现出系统性偏差，这限制了其在下游不确定性量化和候选对象筛选中的可靠性。我们提出保序保形推断，这是一个面向预测与多重检验的统一框架，它将校准与推断相分离，并充分利用保序预测器的水平集结构。这一结构使得我们可以计算局部化的保形分位数和 p 值，同时避免在候选响应之间反复进行保序重拟合。对于预测任务，我们提出了分割式保序保形预测和直推式保序保形预测，为这两种方法建立了预测条件覆盖保证，并刻画了它们的有限样本与渐近自校准性质。对于筛选任务，我们提出了保序保形筛选（ICS），它提供有限样本分层条件下……

    arXiv:2607.16675v2 Announce Type: replace  Abstract: A predictor with small overall bias can still exhibit systematic bias conditional on its predicted value, limiting its reliability for downstream uncertainty quantification and candidate screening. We propose Isotonic Conformal Inference, a unified framework for prediction and multiple testing that separates calibration from inference and exploits the level set structure of an isotonic predictor. This structure enables the computation of localized conformal quantiles and $p$-values while avoiding repeated isotonic refitting across candidate responses. For prediction, we introduce Split Isotonic Conformal Prediction (sICP) and Transductive Isotonic Conformal Prediction (tICP), establish prediction-conditional coverage guarantees for both methods, and characterize their finite-sample and asymptotic self-calibration properties. For selection, we introduce Isotonic Conformal Selection (ICS), which provides finite-sample stratum-condition
    
[^414]: SlimPer：让个性化模型更精简、更智能

    SlimPer: Make Personalization Model Slim and Smart

    [https://arxiv.org/abs/2607.12281](https://arxiv.org/abs/2607.12281)

    SlimPer针对推荐任务与生成式架构不匹配的问题，将个性化排序重构为对紧凑知识库的迭代细化，以固定大小的中间表示和每层O(N)的成本实现了模型深度与用户历史长度的解耦。

    

    Transformer风格的架构在工业推荐系统中被越来越多地采用，然而它们继承了一个与该任务不匹配的设计前提：生成式模型依赖逐token的自回归预测，这为维护随序列长度增长的大规模中间张量提供了依据。相比之下，推荐系统为每个（用户-物品）对仅产生一组相关性分数，不存在token级别的监督信号。基于这一观察，我们提出了SlimPer，它将个性化排序重新表述为对紧凑统一知识库的迭代细化。在每一层中，模型选择性地查询原始的多模态用户侧token，计算显式的相关性匹配分数，并对知识库进行细化，所有这些操作均以每层O(N)的成本进行，且保持固定大小的中间表示。由此，模型深度与用户历史长度得以解耦，能够在不按比例增加开销的情况下实现更深入的相关性理解。

    arXiv:2607.12281v2 Announce Type: replace-cross  Abstract: Transformer-style architectures are increasingly adopted for industrial recommendation systems, yet they inherit a design premise misaligned with the task: generative models rely on per-token autoregressive prediction, which justifies maintaining large intermediate tensors that scale with sequence length. In contrast, recommendation systems produce a single set of relevance scores for each  pair without token-level supervision. Leveraging this observation, we propose SlimPer, which reformulates personalized ranking as iterative refinement of a compact, unified  knowledge base. At each layer, the model selectively queries raw multi-modal user-side tokens, computes explicit relevance matching scores, and refines the knowledge base, all in $O(N)$ per-layer cost with a fixed-size intermediate representation. As a result, model depth is decoupled from user history length, enabling deeper relevance understanding without proportional 
    
[^415]: 我们真的修复了吗？逐序列选择夸大了时间序列异常检测中基于ROC的指标和Affiliation-F1

    Did We Actually Fix It? Per-Series Selection Inflates ROC-Based Metrics and Affiliation-F1 in Time-Series Anomaly Detection

    [https://arxiv.org/abs/2607.11969](https://arxiv.org/abs/2607.11969)

    本文揭示了一种被忽视的评估漏洞：在每个序列上多次运行并挑选最优结果的做法会显著夸大基于ROC的指标和affiliation-F1——几十个随机评分的最优者即可在许多UCR序列上达到最佳真实检测器90%的得分——而基于精确率的指标对该做法则更为稳健。

    

    在时间序列异常检测中，一种被称为“点调整”的评分协议曾使随机评分足以与已发表的检测器相媲美。在随后采用的指标下，单个随机评分很少能接近真实检测器的水平。然而，作者可以在每个序列上多次运行检测器，并报告在测试标签上得分最高的那次运行。在UCR数据集、另外四个基准数据集以及TSB-AD-U上，我们将每个序列的多个随机评分中的最优者与六个真实检测器进行了比较。在基于受试者工作特征（ROC）曲线构建的指标和affiliation-F1下，几十个随机评分中的最优者在许多UCR序列上达到了最佳真实检测器得分的90%。而在基于精确率的指标下，只有当异常覆盖序列的大部分区域或真实检测器表现较弱时才会出现这种情况。造成差异的原因在于单个随机评分的波动程度。随机游走会上下漂移，因此它的某些抽样结果恰好会在……（摘要原文在此处截断）

    arXiv:2607.11969v3 Announce Type: replace-cross  Abstract: In time-series anomaly detection, a scoring protocol called point adjustment once let random scores rival published detectors. Under the metrics adopted since, a single random score rarely comes close to a real detector. However, authors can run a detector several times on each series and report the run that scores best on the test labels. On the UCR archive, four further benchmarks and TSB-AD-U, we compare the best of several random scores per series with six real detectors. Under metrics built on the receiver operating characteristic (ROC) curve and under affiliation-F1, the best of a few dozen random scores reaches 90% of the best real detector's score on many UCR series. Under metrics built on precision, it does so only where anomalies cover much of the series or real detectors are weak. The difference lies in how much a single random score varies. A random walk drifts up and down, so some of its draws happen to be high whe
    
[^416]: 在 $L^4$ 损失下的压缩计算很可能是叠加态中的计算

    Compressed Computation under $L^4$ Loss is likely Computation in Superposition

    [https://arxiv.org/abs/2607.04800](https://arxiv.org/abs/2607.04800)

    该论文以一个50个神经元的单隐层ReLU网络计算100个稀疏输入特征的ReLU作为玩具模型，表明在 $L^4$ 损失下训练的压缩计算很可能实现的是叠加态中的计算，为这一此前缺乏训练自发案例的现象提供了经由训练产生的模型。

    

    神经网络被认为是在其激活空间中以方向的形式表示概念，而叠加态使它们能够编码比自身维度更多的概念。一个自然的问题是：它们是否也能计算比自身神经元数量更多的函数，即执行“叠加态中的计算”。在这种情形下，一个神经元数量少于待计算函数数量的层被用来评估稀疏输入上的众多函数。如今，叠加态中的表示已得到相当好的理解，但叠加态中的计算尚未如此，而且通过训练而非手工设计产生的此类玩具模型也很少。作为叠加态中计算的玩具模型，我们研究了压缩计算设置：一个具有50个神经元的单隐层ReLU网络，需要计算100个稀疏输入特征中每个特征的ReLU。我们表明，在 $L^4$ 损失（即误差的四次方均值）下而非通常的 $L^2$ 损失下训练该网络……

    arXiv:2607.04800v2 Announce Type: replace  Abstract: Neural networks are thought to represent concepts as directions in their activation space, and superposition lets them encode more concepts than they have dimensions. It is natural to ask whether they can also compute more functions than they have neurons, i.e., perform computation in superposition. In this regime many functions of sparse inputs are evaluated by a layer with fewer neurons than there are functions to compute. Representation in superposition is by now fairly well understood, but computation in superposition is not, and there are few toy models of it arising through training rather than being hand designed. As a toy model of computation in superposition we study the compressed-computation setup: a single-hidden-layer ReLU network with 50 neurons that must compute the ReLU of each of 100 sparse input features. We show that training it under an $L^4$ loss (the mean fourth power of the error), rather than the usual $L^2$, 
    
[^417]: 科尔莫戈罗夫-阿诺德网络（KAN）在气动预测中的应用：与MLP和GNN的比较

    Kolmogorov Arnold networks (KAN) for aerodynamic prediction: a comparison with MLPs and GNNs

    [https://arxiv.org/abs/2606.27126](https://arxiv.org/abs/2606.27126)

    本文通过气动预测任务，系统比较了科尔莫戈罗夫-阿诺德网络（KAN）与MLP及GNN的性能，揭示了KAN在流体动力学代理建模中的优势与局限。

    

    摘要：科尔莫戈罗夫-阿诺德网络（KAN）最近被引入作为一种（深度）神经网络架构，其可训练参数用于调整激活函数，而非传统架构（如深度多层感知器MLP）核心中仿射变换的系数。该架构基于科尔莫戈罗夫-阿诺德定理，使其具备通用逼近特性。尽管KAN的出现令人兴奋，但目前关于KAN在符号回归、通用机器学习、自然语言处理或计算机视觉等经典领域是否优于深度多层感知器（MLP）存在争议。本文评估了KAN在流体动力学代理建模中的性能，并细致比较了其与MLP和图神经网络（GNN）的差异。为此，我们考虑了预测表面压力分布的任务。

    arXiv:2606.27126v1 Announce Type: new  Abstract: Kolmogorov Arnold networks (KAN) have recently been introduced as a (deep) neural network architecture whose trainable parameters adapt the activation functions, instead of the coefficients of the affine transformations at the core of traditional architectures such as deep multilayer perceptrons (MLPs). This architecture builds on the Kolmogorov-Arnold theorem, which endows it with universal approximation properties. While the advent of KANs has been received with excitement, there is a current debate about the possible KAN supremacy over deep multilayer perceptrons (MLPs) for classic fields such as symbolic regression, generic-purpose machine learning, natural language processing or computer vision. Here we assess the performance of KANs --and its nuanced comparison against MLPs and graph neural networks (GNNs)-- in the realm of fluid dynamics surrogate modelling. To that aim, we consider the task of predicting the surface pressure dist
    
[^418]: 深度学习算法基础：复杂度理论速率与普适逼近的表征

    Algorithmic Foundations of Deep Learning: Complexity-Theoretic Rates and a Characterization of Universal Approximation

    [https://arxiv.org/abs/2606.26705](https://arxiv.org/abs/2606.26705)

    本文提出神经网络应被视为计算模型，其复杂度由算法复杂度而非仅正则性决定，并给出基于电路计算框架的普适逼近表征。

    

    前馈神经网络（NN）的表达能力通常通过模拟最优基展开方案来研究。尽管这种方法很强大，但它并不完整：它主要通过正则性来捕捉复杂度，因此无法区分具有相似正则性的直观简单和复杂对象，例如平方根函数和典型布朗路径。核心观点是，神经网络不仅应被视为灵活的基函数，还应被视为计算模型。如果一个函数可以通过预设基本运算语言上的实值电路计算，那么它就可以通过具有显式深度、宽度和非零参数边界的神经网络以可比精度计算，这些边界由深度、宽度、门计数和门结构控制。因此，神经网络的复杂度不仅由正则性决定，还由算法复杂度决定。我们随后证明，任何可定义的满足特定条件的神经网络模型都可以实现普适逼近。

    arXiv:2606.26705v1 Announce Type: cross  Abstract: Feedforward neural network (NN) expressivity is typically studied by emulating optimal basis-expansion schemes. While powerful, this perspective is incomplete: it primarily captures complexity through regularity, and therefore does not distinguish intuitively simple and complicated objects with comparable regularity, such as the square-root function and a typical Brownian path.   The guiding message is that neural networks should be viewed not only as flexible basis functions, but also as models of computation. If a function is computable by a real-valued circuit over a prescribed elementary gate language, then it can be computed to comparable accuracy by an NN with explicit depth, width, and non-zero-parameter bounds controlled by the depth, width, gate count, and gate structure. Thus, neural-network complexity is not governed by regularity alone, but also by algorithmic complexity. We then show that any definable NN model satisfying 
    
[^419]: 具有结构保证的离散选择模型中嵌入基础模型预测

    Embedding Foundation Model Predictions in Discrete-Choice Models with Structural Guarantees

    [https://arxiv.org/abs/2606.26432](https://arxiv.org/abs/2606.26432)

    本文提出一种两阶段适配器方法，通过将基础模型预测嵌入多项Logit模型，在保留结构保证的同时修正经济逻辑冲突，使时间价值等指标成为数学保证。

    

    arXiv:2606.26432v1 公告类型：新 摘要：表格基础模型在选择预测任务上表现出较高的准确性，但其预测结果常常违背这些任务所需的经济逻辑：提高价格可能导致预测需求增加，隐含的支付意愿估计值经常为负或不合理，且不可用的替代方案获得非零概率。我们提出了一种两阶段适配器，将基础模型预测的选择概率作为预计算特征，并嵌入到多项Logit的效用函数中。在第一阶段，我们通过带符号约束的最大似然估计拟合多项Logit的结构系数；在第二阶段，我们冻结这些系数，并拟合一个基于基础模型预测的小型神经网络修正项。我们证明这种组合精确保留了多项Logit的边际替代率，因此可分析计算的时间价值成为数学保证而非经验准确性。

    arXiv:2606.26432v1 Announce Type: new  Abstract: Tabular foundation models achieve strong accuracy on choice prediction tasks, but their predictions often violate the economic logic those tasks require: raising a price can increase predicted demand, implied willingness-to-pay estimates are frequently negative or implausible, and unavailable alternatives receive nonzero probability. We propose a two-stage adapter that takes a foundation model's predicted choice probabilities as a precomputed feature and embeds them inside a multinomial logit's utility. In Stage 1, we fit the multinomial logit's structural coefficients by maximum likelihood with sign constraints; in Stage 2, we freeze those coefficients and fit a small neural correction operating on the foundation model's predictions. We prove that this composition exactly preserves the multinomial logit's marginal rate of substitution, so analytically computable value-of-time becomes a mathematical guarantee rather than an empirical acc
    
[^420]: 大语言模型中与特征特异性误差纠正相符的证据

    Evidence consistent with feature-specific error correction in LLMs

    [https://arxiv.org/abs/2606.24964](https://arxiv.org/abs/2606.24964)

    该论文通过激活扰动实验首次实证验证了大语言模型中存在特征特异性的误差纠正机制，发现激活沿特征“纯”方向的鲁棒性低于混合方向，表明特征方向在模型中受到特权保护。

    

    理解大语言模型（LLM）的特征是可解释性研究的核心目标。人们通常假设LLM利用叠加来表示超出其维度的更多特征。模型不仅可能在叠加中表示特征，还可能在叠加中进行计算。理论预测，在叠加中进行计算需要一种对特征方向（相对于一般方向）赋予特权的误差纠正机制，但这一预测尚未经过实证检验。我们提出了一种基于激活扰动的LLM误差纠正实证测试方法。通过对残差流激活进行扰动，我们发现激活对小幅扰动具有鲁棒性——形成了与误差纠正相符的激活平台——但激活沿候选特征方向（即由对比提示对构建的“纯”方向）的鲁棒性低于沿两个此类方向的混合方向的鲁棒性，这表明纯方向是受特权保护的方向。

    arXiv:2606.24964v2 Announce Type: replace  Abstract: Understanding the features of large language models (LLMs) is a central goal of interpretability. LLMs are commonly assumed to use superposition to represent more features than they have dimensions. They may not only represent features in superposition but also perform computation in superposition. Theory predicts that computing in superposition requires error correction that privileges feature directions over generic ones, but this prediction has not been tested empirically. We propose an empirical test of error correction in LLMs based on activation perturbations. Perturbing residual-stream activations, we find that they are robust to small perturbations--forming activation plateaus consistent with error correction--but less robust along candidate feature directions ("pure" directions, constructed from contrastive prompt pairs) than along mixtures of two such directions, indicating that the pure directions are privileged. We quanti
    
[^421]: ShipNet：用于船舶水动力学实时预测的几何深度学习代理模型

    ShipNet: A Geometric Deep Learning Surrogate for Real-Time Ship Hydrodynamics

    [https://arxiv.org/abs/2606.15356](https://arxiv.org/abs/2606.15356)

    ShipNet是一种几何深度学习代理模型，可直接从船体几何和航速实时预测船体表面压力分布与远场自由面波浪形态，以极低的计算成本替代昂贵的CFD仿真，服务于大规模船舶设计参数探索。

    

    准确预测水动力性能是船舶设计的核心，然而高保真的计算流体力学（CFD）对于大规模参数化探索而言成本过于高昂。这促使人们开发数据驱动的代理模型，以大幅降低的成本提供水动力预测的快速近似。我们提出了ShipNet，这是一种几何深度学习代理模型，可直接根据船体几何形状和航速预测船体表面压力分布以及远场自由面波浪形态。该网络在船体点云上采用正则化动态图卷积主干网络，并配备多头解码器，可同时输出船体近场压力和自由面高度。训练数据由采用势流面板法生成的420次无粘自由面模拟组成，涵盖两个母型游艇船体，每个船体参数化为70个变体，并在三种航速下进行评估。

    arXiv:2606.15356v2 Announce Type: replace-cross  Abstract: Accurate prediction of hydrodynamic performance is central to ship design, yet high-fidelity computational fluid dynamics remains prohibitively expensive for large-scale parametric exploration. This motivates the development of data-driven surrogate models that provide rapid approximations to hydrodynamic predictions at substantially reduced cost. We present ShipNet, a geometric deep-learning surrogate that predicts both hull-surface pressure distributions and far-field free-surface wave patterns directly from hull geometry and speed. The network employs a regularized dynamic graph convolutional backbone on hull point clouds, with a multi-head decoder for simultaneous near-body pressure and free-surface elevation outputs. Training data consist of 420 inviscid free-surface simulations generated using a potential-flow panel method for two parent yacht hulls, each parameterized into 70 variants and evaluated at three speeds. ShipN
    
[^422]: 凯莱图特征能否预测有限群的可解性？关于生成集依赖性的证据

    Do Cayley Graph Features Predict Finite-Group Solvability? Evidence of Generating-Set Dependence

    [https://arxiv.org/abs/2606.07619](https://arxiv.org/abs/2606.07619)

    该研究发现，使用归一化增长级数等显式结构特征的逻辑回归在预测有限群可解性方面优于图卷积网络，且预测性能高度依赖于生成集的选择方式。

    

    本研究调查了在固定生成集协议下，凯莱图的哪些结构特征携带关于有限群可解性的预测信息。研究将两层图卷积网络（GCN）与使用显式图级特征的分类器进行了比较。在原始结构匹配数据集上，GNN和增强逻辑回归分别取得了0.7395和0.7952的平均平衡准确率（BA），而在共同生成集采样下分别为0.5263和0.5517。针对300个群的实验考虑了四种设置：S-保留、A-保留、SL2-保留和PSL2-保留，其中相应的群族被排除在训练和验证集之外，同时测试集还包含非保留群。在所有四种设置以及原始匹配数据集上，使用归一化增长级数和其他结构特征的逻辑回归均获得了比GNN更高的平均平衡准确率。在跨40个随机种子的同构实验中……

    arXiv:2606.07619v4 Announce Type: replace  Abstract: This study investigates which structural features of Cayley graphs carry predictive information about finite-group solvability under a fixed generating-set protocol. A two-layer graph convolutional network (GCN) is compared with classifiers using explicit graph-level features. On the original structurally matched dataset, the GNN and enhanced logistic regression achieved mean balanced accuracies (BAs) of 0.7395 and 0.7952, respectively, compared with 0.5263 and 0.5517 under common generating-set sampling. Experiments on 300 groups consider four settings: S-reserved, A-reserved, SL2-reserved, and PSL2-reserved. The corresponding families are excluded from training and validation, while test sets also include non-reserved groups. Logistic regression using normalized growth series and other structural features achieved higher mean BAs than the GNN in all four settings and on the original matched dataset. Across 40 random seeds using iso
    
[^423]: 面向高效通信流水线并行的可学习子空间压缩

    Learned Subspace Compression for Communication-Efficient Pipeline Parallelism

    [https://arxiv.org/abs/2606.05484](https://arxiv.org/abs/2606.05484)

    提出MAPL框架，将流水线并行中的阶段间激活压缩建模为在Stiefel流形上直接优化的可学习正交投影，取代现有方法固定的全局低秩子空间约束，在保证通信效率的同时避免了对模型表示能力的限制。

    

    流水线并行使得训练超出单设备内存限制的大型语言模型（LLMs）成为可能，但需要在流水线各阶段之间频繁传输激活值进行通信。在带宽受限的网络上，这种通信开销可能成为去中心化环境中训练的主要瓶颈。现有方法 Subspace Networks 通过将激活值和模型权重约束在所有层共享的固定低秩子空间中来缓解这一问题。然而，这种全局约束限制了模型的表示能力，在相同 token 数量下训练会导致显著的性能下降。我们提出了用于高效通信流水线并行的流形感知投影学习，该框架将阶段间激活压缩形式化为直接在 Stiefel 流形上优化的可学习正交投影。MAPL 不再强制使用固定的全局子空间，而是……

    arXiv:2606.05484v2 Announce Type: replace  Abstract: Pipeline parallelism enables training of large language models (LLMs) that exceed single-device memory but requires frequent communication of activations between pipeline stages. On bandwidth-constrained networks, this communication overhead can become the dominant training bottleneck in decentralized environments. The existing approach, Subspace Networks, mitigates this by constraining activations and model weights to a fixed, shared low-rank subspace across all layers. However, this global constraint restricts the model's representational capacity and leads to substantial performance degradation when trained on the same number of tokens. We propose Manifold Aware Projection Learning (MAPL) for communication-efficient pipeline parallelism, a framework that formulates inter-stage activation compression as learnable orthogonal projections optimized directly on the Stiefel manifold. Rather than imposing a fixed global subspace, MAPL en
    
[^424]: 具有梯度变化区间遗憾的在线学习

    Online Learning With Gradient-Variation Interval Regret

    [https://arxiv.org/abs/2606.03831](https://arxiv.org/abs/2606.03831)

    本文提出了首个能实现随梯度变化缩放的区间遗憾界的在线学习算法，通过简单高效的两层在线集成结构，在适应各种问题相关量的同时保持最坏情况下的极小极大最优速率。

    

    本文研究了使用区间遗憾度量的非平稳在线学习问题，该度量要求在线算法在任意时间段上都表现良好。我们提出了首个能够实现随梯度变化缩放的区间遗憾界的在线学习算法。梯度变化是在线函数梯度的累积变化的基本度量，它与多种问题相关量有关联，并与随机优化等问题密切相关。我们的方法采用了一个简单高效的两层在线集成结构，从而获得了强有力的理论保证。具体而言，该遗憾界能够同时适应各种问题相关量，同时在最坏情况下仍保持极小极大最优速率。此外，考虑到超参数调优的挑战，我们引入了一个不依赖于Lipschitz常数和光滑度的变体，无需对这些参数的先验知识。

    arXiv:2606.03831v2 Announce Type: replace  Abstract: This paper investigates non-stationary online learning using the metric of interval regret, which requires an online algorithm to perform well over every time interval. We propose the first online learning algorithm that achieves an interval regret bound scaling with gradient variation, a fundamental measure of the cumulative change in online function gradients, which relates to various problem-dependent quantities and is closely connected to stochastic optimization and other problems. Our method employs a simple and efficient two-layer online ensemble structure that achieves strong theoretical guarantees. Specifically, it enjoys a regret bound that simultaneously adapts to various problem-dependent quantities while also preserving the minimax-optimal rate in the worst case. Moreover, recognizing the challenge of hyperparameter tuning, we introduce a Lipschitz- and smoothness-agnostic variant that requires no prior knowledge of these
    
[^425]: TGCell：用于建模细胞动力学的时间图学习

    TGCell: Temporal Graph Learning for Modeling Cellular Dynamics

    [https://arxiv.org/abs/2605.28659](https://arxiv.org/abs/2605.28659)

    本文提出TGCell框架，通过配备扩散卷积和循环表示的时间图神经网络，对从单细胞转录组数据推断的动态演化基因调控网络进行建模，从而捕捉细胞发育过程中的时序调控动力学。

    

    诸如胚胎发育、细胞分化和疾病进展等生物过程，源于随时间动态演化的复杂分子调控相互作用网络。尽管最近的单细胞基础模型（FMs）在学习大规模转录组数据表示方面展现出卓越能力，但它们主要基于静态的基因表达谱运行，未明确考虑调控相互作用的时间演化。在本工作中，我们提出了TGCell，一个通过从单细胞转录组数据推断的动态演化基因调控网络（GRNs）来表示细胞发育的框架。TGCell通过配备基于扩散的卷积和循环表示的时间图神经网络（GNNs）来建模调控动力学。我们系统地将该方法与静态和时间图神经网络、机器学习基线方法及（摘要在此截断）……

    arXiv:2605.28659v2 Announce Type: replace  Abstract: Biological processes, such as embryonic development, cell differentiation, and disease progression, emerge from complex networks of molecular regulatory interactions that dynamically evolve over time. While recent single-cell foundation models (FMs) have demonstrated remarkable capabilities in learning representations from large-scale transcriptomic data, they predominantly operate on static gene-expression profiles, without explicitly accounting for the temporal evolution of regulatory interactions. In this work, we introduce TGCell, a framework that represents cellular development through evolving gene regulatory networks (GRNs) inferred from single-cell transcriptomic data. TGCell models regulatory dynamics through temporal graph neural networks (GNNs) equipped with diffusion-based convolutions and recurrent representations. We systematically evaluate this approach against static and temporal GNNs, machine learning baselines, and 
    
[^426]: 通过扩散策略优化实现世界模型强化学习的规模化

    Scaling World-Model Reinforcement Learning Through Diffusion Policy Optimization

    [https://arxiv.org/abs/2605.26282](https://arxiv.org/abs/2605.26282)

    该论文提出了MBDPO框架，通过扩散策略表示统一世界模型中的搜索与策略优化，解决了搜索与价值学习之间的结构性错位问题，从而实现可扩展的世界模型强化学习。

    

    基于模型的强化学习可以通过使用世界模型在大规模场景下得到有效支持。然而在实践中，此类方法的规模化仍受到根本性限制。一个公认的挑战是模型偏差与误差累积问题，它们会降低长时程预测的质量。除这些问题之外，我们发现了一个更为关键但尚未被充分探索的瓶颈：现有世界模型方法中搜索与价值学习之间存在结构性错位。具体而言，策略改进通常依赖于由一个独立的、非搜索策略所诱导的价值函数，这导致训练的不一致性，并最终造成次优的学习效果。为解决这一局限，我们提出了基于模型的扩散策略优化（MBDPO）框架，该框架通过扩散策略表示将搜索与策略优化统一起来，从而释放世界模型在可扩展策略学习方面的潜力。

    arXiv:2605.26282v2 Announce Type: replace  Abstract: Model-based reinforcement learning (RL) can be effectively supported at scale through the use of world models. However, in practice, scaling such approaches remains fundamentally limited. A commonly recognized challenge is model bias and error compounding, which degrade long-horizon predictions. Beyond these issues, we identify a more critical yet underexplored bottleneck: a structural misalignment between search and value learning in existing world model approaches. In particular, policy improvement often relies on value functions induced by a separate, non-search policy, resulting in training inconsistency and ultimately suboptimal learning. To address this limitation, we propose Model-Based Diffusion Policy Optimization (MBDPO) in world models, a framework that unifies search and policy optimization through diffusion policy representations, thereby unlocking the potential of world models for scalable policy learning. Instead of co
    
[^427]: AdvantageFlow：流模型中的正则化优势加权强化学习

    AdvantageFlow: Regularized Advantage-Weighted RL in Flow Models

    [https://arxiv.org/abs/2605.26013](https://arxiv.org/abs/2605.26013)

    AdvantageFlow是一种针对修正流模型的前向过程强化学习算法，通过优势加权预测损失结合滚动策略正则化来凸化目标并稳定优化，在文本到图像生成任务上与正向和反向过程RL算法相比表现出色。

    

    我们提出了AdvantageFlow，一种面向修正流模型的前向过程强化学习（RL）算法。该算法最小化一个优势加权预测损失以最大化奖励，并通过滚动策略进行正则化，从而使目标函数凸化并保证优化的稳定性。我们的目标函数可以被视为拟合一个局部奖励改进的目标分布，其中滚动正则化作为一种方差缩减的手段自然产生。我们在文本到图像生成任务上使用Stable Diffusion 3.5 Medium和FLUX.1对AdvantageFlow进行了实证评估，并将其与正向过程和反向过程的强化学习算法进行了比较。

    arXiv:2605.26013v2 Announce Type: replace-cross  Abstract: We present AdvantageFlow, a forward-process reinforcement learning (RL) algorithm for rectified flow models. The algorithm minimizes an advantage-weighted prediction loss, which maximizes reward, regularized by the rollout policy, which convexifies the objective and makes its optimization stable. Our objective can be viewed as fitting a local reward-improving target distribution. The rollout regularization arises as a variance reduction step. We evaluate AdvantageFlow empirically on text-to-image generation with Stable Diffusion 3.5 Medium and FLUX.1, and compare it to both forward- and reverse-process RL algorithms.
    
[^428]: 学习函数空间的正交规范基

    Learning Orthonormal Bases for Function Spaces

    [https://arxiv.org/abs/2605.19959](https://arxiv.org/abs/2605.19959)

    该论文提出将目标正交规范基视为正交群李流形上的点或路径终点，通过神经网络参数化由斜伴随积分算子支配的ODE生成子，从而在函数空间中学习可自适应问题结构的正交规范基。

    

    无穷维正交规范基展开由于其良好的线性代数性质，在函数空间的表示和计算中发挥着核心作用。然而，常见的基（如傅里叶基或小波基）是固定的，无法适应给定问题或数据集的结构。在本文中，我们旨在用神经网络来表示这些基并对其进行优化。我们的核心思想是：任何目标无穷维正交规范基既可以被视为正交群李流形上的一个点，也可以等价地被视为该流形上一条连续路径的终点，这条路径将参考基（例如傅里叶基）连接到目标基。李流形上的路径满足由斜伴随积分算子支配的常微分方程（ODE）。利用神经网络来定义此类ODE的有限秩生成子，使我们能够在函数空间中对正交规范基进行参数化和优化。

    arXiv:2605.19959v2 Announce Type: replace  Abstract: Infinite-dimensional orthonormal basis expansions play a central role in representing and computing with function spaces due to their favorable linear algebraic properties. However, common bases such as Fourier or wavelets are fixed and do not adapt to the structure of a given problem or dataset. In this paper, we aim to represent these bases with neural networks and optimize them. Our key idea is that any target infinite-dimensional orthonormal basis can be viewed either as a point on the Lie manifold of the orthogonal group, or equivalently, as the endpoint of a continuous path on that manifold that connects a reference basis, e.g. Fourier, to that target. Paths on the Lie manifold satisfy ordinary differential equations (ODEs) governed by skew-adjoint integral operators. Using neural networks to define finite-rank generators of such ODEs allows us to parameterize and optimize orthonormal bases in function space. While relying on f
    
[^429]: SpurAudio：一个用于研究少样本音频分类中捷径学习的基准

    SpurAudio: A Benchmark for Studying Shortcut Learning in Few-Shot Audio Classification

    [https://arxiv.org/abs/2605.13672](https://arxiv.org/abs/2605.13672)

    该论文提出SpurAudio基准，利用音频中前景事件与背景环境的自然可分离性，系统研究少样本音频分类中的捷径学习问题，揭示了许多最先进的少样本方法会利用前景与背景间的虚假相关性，在背景上下文变化时出现严重的性能下降。

    

    少样本分类（FSC）被广泛用于从有限的标注数据中学习，然而大多数评估隐含地假设目标概念独立于上下文线索。然而，在现实环境中，样本往往出现在丰富的上下文中，这使得模型能够利用前景内容与背景信号之间的虚假相关性。虽然此类效应已在少样本图像分类中得到研究，但它们在少样本音频分类中的作用在很大程度上尚未被探索，且现有的音频基准对上下文结构的控制有限。我们提出了SpurAudio，该基准利用音频中前景事件与背景环境的自然可分离性，实现了对支持集和查询集之间上下文变化的受控、多层次评估。使用该基准，我们表明许多最先进的少样本方法在背景变化时会出现严重的性能下降……

    arXiv:2605.13672v2 Announce Type: replace-cross  Abstract: Few-shot classification (FSC) is widely used for learning from limited labeled data, yet most evaluations implicitly assume that target concepts are independent of contextual cues. In real-world settings, however, examples often appear within rich contexts, allowing models to exploit spurious correlations between foreground content and background signals. While such effects have been studied in few-shot image classification, their role in few-shot audio classification remains largely unexplored, and existing audio benchmarks offer limited control over contextual structure. We introduce SpurAudio, a benchmark that leverages the natural separability of foreground events and background environments in audio to enable controlled, multi-level evaluation of contextual shifts across support and query sets. Using this benchmark, we show that many state-of-the-art few-shot methods suffer severe performance degradation when background co
    
[^430]: ToolMol：面向多目标药物发现的进化式智能体框架

    ToolMol: Evolutionary Agentic Framework for Multi-objective Drug Discovery

    [https://arxiv.org/abs/2605.12784](https://arxiv.org/abs/2605.12784)

    ToolMol提出了一种将多目标遗传算法与基于RDKit工具箱的智能体LLM操作器相结合的进化式药物设计框架，在多目标性质优化任务上实现了最先进的性能，能够发现类药、可合成且预测结合亲和力更强的配体。

    

    大语言模型（LLM）的最新进展为小分子药物发现开辟了新的有前景的途径。然而，现有的基于LLM的分子生成方法常常面临高比例的无效和低质量配体候选物的问题，这是当前模型在处理分子字符串时语法局限性所致。在本文中，我们提出了ToolMol，一个用于从头药物设计的进化式智能体框架。ToolMol将多目标遗传算法与迭代更新配体种群的智能体LLM操作器相结合。我们构建了一个全面的基于RDKit的函数工具箱，使我们的智能体操作器能够持续进行精确的配体修改。ToolMol在多目标性质优化任务上取得了最先进的性能，发现了类药且可合成的配体，其预测结合亲和力比（原文此处截断）……强10%以上。

    arXiv:2605.12784v3 Announce Type: replace  Abstract: Advances in large language models (LLMs) have recently opened new and promising avenues for small-molecule drug discovery. Yet existing LLM-based approaches for molecular generation often suffer from high rates of invalid and low-quality ligand candidates, a result of the syntactic limitations of current models with regard to molecular strings. In this paper, we introduce $\texttt{ToolMol}$, an evolutionary agentic framework for de novo drug design. $\texttt{ToolMol}$ combines a multi-objective genetic algorithm with an agentic LLM operator that iteratively updates the ligand population. We build a comprehensive toolbox of RDKit-backed functions that allows our agentic operator to consisently make precise ligand modifications. $\texttt{ToolMol}$ achieves state-of-the-art performance on multi-objective property optimization tasks, discovering drug-like and synthesizable ligands that have $>10\%$ stronger predicted binding affinity com
    
[^431]: 稀疏2D到稠密3D弱监督学习中的优化：应用于大型离体MRI数据的多标签分割

    Optimization in Sparse 2D to Dense 3D Weakly Supervised Learning: Application to Multi-Label Segmentation of Large ex vivo MRI Data

    [https://arxiv.org/abs/2605.12753](https://arxiv.org/abs/2605.12753)

    本文提出了一种弱监督的稀疏2D到稠密3D分割框架（2D教师-3D学生），并系统分析了图像预处理、空间增强与软标签正则化等优化策略在大型离体脊髓MRI多标签分割中的差异化需求。

    

    引言 | 高分辨率离体MRI的完全监督分割受限于体积标注的高成本，因此研究人员通常只对稀疏的2D切片进行标注。弱监督的稀疏到稠密框架可以引入跨切片上下文，但在以人为中心的视觉增强以及优化策略从2D向3D迁移方面，此类模型的训练指导原则仍不明确。我们针对离体脊髓MRI的多类分割，分析了其差异化的正则化需求。方法 | 我们使用了来自多发性硬化症或进行性多灶性白质脑病捐赠者的15个离体脊髓样本的9.4T MRI数据，包含稀疏的人工标注（428个切片），数据取自一个包含102,936个轴位切片的数据集。在稀疏标注上训练的2D教师模型生成稠密伪标签，用于训练3D学生模型。我们在两者上评估了图像预处理、空间增强和软标签正则化……

    arXiv:2605.12753v2 Announce Type: replace-cross  Abstract: INTRODUCTION | Fully supervised segmentation of high-resolution ex vivo MRI is limited by the cost of volumetric annotation, so researchers often annotate only sparse 2D slices. A weakly supervised Sparse-to-Dense framework can add across-slice context, but guidelines for training such models remain ambiguous regarding human-centric visual enhancements and the transfer of optimization strategies from 2D to 3D. We analyze divergent regularization needs for multi-class segmentation of ex vivo spinal cord MRI. METHODS | We used 9.4T MRI of 15 ex vivo spinal cord samples from donors with Multiple Sclerosis or Progressive Multifocal Leukoencephalopathy, with sparse manual annotations (428 slices), drawn from a dataset of 102,936 axial slices. A 2D Teacher trained on the sparse annotations generated dense pseudo-labels to train a 3D Student. We evaluated image preprocessing, spatial augmentation and soft-label regularization on both 
    
[^432]: 乐观对偶平均统一了现代优化器

    Optimistic Dual Averaging Unifies Modern Optimizers

    [https://arxiv.org/abs/2605.11172](https://arxiv.org/abs/2605.11172)

    本文提出SODA框架，将Muon、Lion等现代优化器统一为乐观对偶平均的实例，并提供了一个无需权重衰减调参、可持续提升性能的实用优化器包装器。

    

    我们提出了SODA，这是乐观对偶平均的一种泛化方法，它为Muon、Lion、AdEMAMix和NAdam等最先进的优化器提供了一个统一视角，表明它们都可以被视为该框架下的乐观实例。基于这一框架，我们提出了一种实用的SODA包装器，可应用于任何基础优化器，通过理论推导的1/k衰减计划消除了权重衰减调参的需要。在不同规模和训练时长的实验结果表明，SODA无需任何额外的超参数调整即可持续提升性能。

    arXiv:2605.11172v2 Announce Type: replace  Abstract: We introduce SODA, a generalization of Optimistic Dual Averaging, which provides a common perspective on state-of-the-art optimizers like Muon, Lion, AdEMAMix and NAdam, showing that they can all be viewed as optimistic instances of this framework. Based on this framing, we propose a practical SODA wrapper for any base optimizer that eliminates weight decay tuning through a theoretically-grounded $1/k$ decay schedule. Empirical results across various scales and training horizons show that SODA consistently improves performance without any additional hyperparameter tuning.
    
[^433]: 为什么扩散采样可以忽略环境维度：KL 与总变差（TV）下的率失真界

    Why Diffusion Sampling Can Ignore Ambient Dimension: Rate-Distortion Bounds in KL and TV

    [https://arxiv.org/abs/2605.07969](https://arxiv.org/abs/2605.07969)

    该论文证明扩散模型的离散化采样误差由数据在目标分辨率下所携带的信息量（互信息，可用率失真函数刻画）决定，而非数据的环环境维度，并在总变差范数下得到了关于步数线性收敛的 O(I_Γ L/K) 误差界。

    

    扩散模型能够以很少的步数对高维数据进行采样。然而，现有的离散化误差界要么依赖于数据的内在维度，要么（对于高斯混合模型）依赖于分量数的对数平方。我们证明，真正起作用的是数据在目标分辨率下所携带的信息量。对于采用 K 步的后验均值指数积分器，其在总变差（total variation）下的时间离散化误差为 O(I_Γ L/K)。其中 I_Γ 是数据与其在末端信噪比处的高斯观测之间的互信息，L 是对数信噪比（log-SNR）的范围。该误差界关于 L/K 是线性的，而将 Pinsker 不等式应用于信息论意义上的 KL 误差界只能得到 √(L/K)。我们通过数据的率失真函数来约束 I_Γ：在常数因子意义下，它至多等于数据支撑集的度量熵；而对于高斯混合模型，它至多等于标签熵，因此我们的界改进了（原文摘要在此处被截断）

    arXiv:2605.07969v2 Announce Type: replace  Abstract: Diffusion models sample high-dimensional data in few steps. Yet existing discretization bounds scale with an intrinsic dimension of the data or, for Gaussian mixtures, with the squared logarithm of the number of components. We show that what matters instead is the information the data carry at the target resolution. For the posterior-mean exponential integrator with $K$ steps, the time-discretization error in total variation is $O(I_\Gamma L/K)$. Here $I_\Gamma$ is the mutual information between the data and their Gaussian observation at the terminal signal-to-noise ratio, and $L$ is the log-SNR range. The bound is linear in $L/K$, whereas Pinsker's inequality applied to information-theoretic KL bounds gives only $\sqrt{L/K}$. We bound $I_\Gamma$ by the rate-distortion function of the data. Up to a constant, it is at most the metric entropy of the support, and for Gaussian mixtures it is at most the label entropy, so our bound improv
    
[^434]: 通过原型发现实现扩散模型中的测试时组合泛化

    Test-Time Compositional Generalization in Diffusion Models via Prototype Discovery

    [https://arxiv.org/abs/2605.07078](https://arxiv.org/abs/2605.07078)

    该论文提出通过在预训练扩散模型的学习分数函数上做梯度上升来自动发现可复用的原型（带噪分布的众数），无需预先给定的概念库或标签即可在测试时实现组合泛化。

    

    组合泛化要求模型通过重新组合已知内容来生成从未见过的东西。针对这一问题的扩散方法通常假设可复用的概念是预先已知的，通过标签、提示或学习到的概念库来提供。我们探讨预训练扩散模型能否自行发现其可复用的原型。原型是带噪边缘分布 $p_t(x_t)$ 的一个众数。我们从单个数据出发，对学习到的分数函数 $s_\theta(x_t,t) \approx \nabla_{x_t}\log p_t(x_t)$ 进行梯度上升以恢复众数，并在其周围拟合局部高斯分布，其中噪声水平 $t$ 决定了抽象层次。在四个预训练模型上（包括一个拥有14.5亿参数的文生图模型）的实验表明，从不同数据恢复出的原型在细噪声水平下彼此区别明显，且随噪声增大而逐渐趋近；而同一数据自身的原型在不同噪声水平下则变化剧烈。因此，单个数据会诱导多个……（摘要原文在此处截断）

    arXiv:2605.07078v2 Announce Type: replace  Abstract: Compositional generalization asks a model to produce what it has never seen by recombining what it knows. Diffusion methods for this problem typically assume that the reusable concepts are known in advance, provided through labels, prompts, or a learned concept library. We ask whether a pretrained diffusion model can instead discover its own reusable prototypes. A prototype is a mode of a noisy marginal $p_t(x_t)$. We perform gradient ascent on the learned score $s_\theta(x_t,t) \approx \nabla_{x_t}\log p_t(x_t)$ from a datum to recover a mode and fit a local Gaussian around it, and the noise level $t$ sets the level of abstraction. On four pretrained models, up to a text-to-image model with 1.45B parameters, the prototypes recovered from different data are distinct at fine noise levels and become less separated as noise increases, while a datum's own prototype changes sharply across levels. A single datum therefore induces several d
    
[^435]: 自巩固语言模型

    Self-Consolidating Language Models

    [https://arxiv.org/abs/2605.07076](https://arxiv.org/abs/2605.07076)

    提出自巩固语言模型（SCoL）后训练框架，让大模型通过生成文本更新指令自主选择更新自身的哪些 Transformer 层，并借助元强化学习在不断演化的模型状态上训练，从而将当前上下文持续写入模型权重，同时避免干扰先前已巩固的知识。

    

    大型语言模型（LLM）接收信息的形式日益表现为段落流、对话和长上下文工作流。尽管更长的上下文窗口能够呈现更多证据，但这并不能确保有用的信息得到保留和复用。我们研究持续上下文巩固问题：将当前上下文写入模型权重，同时限制对先前已巩固信息的干扰。我们提出自巩固语言模型（SCoL），这是一种后训练框架：给定当前上下文，LLM 学会生成文本形式的更新指令，以指明应更新其自身的哪些 Transformer 层。由于已提交的更新会改变模型本身，进而影响后续对未来更新选择方案的生成，我们采用元强化学习在不断演化的模型状态上对 SCoL 进行训练。我们在 SQuAD 知识注入任务上使用有监督问答奖励，并结合基于内在可能性的奖励来实例化 SCoL。

    arXiv:2605.07076v3 Announce Type: replace  Abstract: Large language models (LLMs) increasingly receive information as streams of passages, conversations, and long-context workflows. While longer context windows expose more evidence, they do not ensure that useful information is preserved and reused. We study continual context consolidation: writing current context into model weights while limiting interference with previously consolidated information. We propose \textbf{S}elf-\textbf{Co}nsolidating \textbf{L}anguage Models (SCoL), a post-training framework in which, given current context, an LLM learns to generate textual update instructions specifying which of its own Transformer layers should be updated. Because committed updates change the model that later generates future selections, we train SCoL with meta-reinforcement learning over an evolving model state. We instantiate SCoL with supervised QA rewards on SQuAD knowledge incorporation and intrinsic likelihood-based rewards for L
    
[^436]: 面向无梯度长序列分类的并行忆阻器友好储备池

    Parallel Memristive-Friendly Reservoirs for Gradient-Free Long-Sequence Classification

    [https://arxiv.org/abs/2604.19343](https://arxiv.org/abs/2604.19343)

    MARS 是一种动力学源自忆阻器增强-抑制模型、所有权重完全冻结、无需梯度下降或反向传播的并行深度储备池架构，仅通过岭回归训练线性读出层，即可在长序列时间序列分类任务上媲美 Mamba 等完全训练的序列模型。

    

    当所有产生特征的权重都未经优化时，一个高效的序列模型还能保持竞争力吗？我们提出了忆阻器友好的并行化储备池，这是一种深度储备池架构，其动力学源自忆阻器件的增强-抑制模型。MARS 移除了稠密递归矩阵，将由此产生的输入依赖递归重新表述为关联并行扫描，并通过减性跳过连接堆叠固定的、随机初始化的模块。所有储备池和编码器权重仅采样一次并保持冻结；只有线性读出层通过岭回归进行训练。因此，训练既不需要梯度下降，也不需要穿越储备池的反向传播。尽管存在这一限制，MARS 在六个长序列时间序列分类数据集上与完全训练的序列模型（包括 Mamba 和 LinOSS）相比仍具有竞争力。MARS 或 MARS-LTF（局部时间特征……（摘要在此处截断）

    arXiv:2604.19343v2 Announce Type: replace-cross  Abstract: Can a highly efficient sequence model remain competitive when none of its feature-producing weights are optimized? We introduce memristive-friendly parallelized reservoirs (MARS), a deep reservoir architecture whose dynamics are derived from a potentiation--depression model of memristive devices. MARS removes the dense recurrent matrix, reformulates the resulting input-dependent recurrence as an associative parallel scan, and stacks fixed, randomly initialized blocks through subtractive skip connections. All reservoir and encoder weights are sampled once and remain frozen; only a linear readout is trained with ridge regression. Training therefore requires neither gradient descent nor backpropagation through the reservoir. Despite this restriction, MARS is competitive with fully trained sequence models, including Mamba and LinOSS, on six long-sequence time-series classification datasets. MARS or MARS-LTF (local temporal features
    
[^437]: 对称性保证变分推断中的统计量恢复

    Symmetry Guarantees Statistic Recovery in Variational Inference

    [https://arxiv.org/abs/2604.18310](https://arxiv.org/abs/2604.18310)

    本文突破了以往针对具体问题的零散结果，建立了变分推断中对称性诱导统计量恢复的一般理论，从根本上刻画了对称性何时以及如何强制保证统计量的恢复。

    

    变分推断（VI）是现代机器学习的核心工具，用于通过在易于处理的一族分布上进行优化来近似难以处理的目标密度。由于变分分布族通常无法精确表示目标分布，因此对所得近似质量的保证对于理解VI能够忠实捕捉目标的哪些性质至关重要。近期的研究已经发现了一些实例，其中目标和变分分布族的对称性使得即使在模型错误设定的情况下也能恢复某些统计量。然而，这些保证本质上是针对具体问题的，对于对称性促使统计量恢复的基本机制缺乏深入洞察。在本文中，我们通过发展变分推断中对称性诱导统计量恢复的一般理论来克服这一局限。首先，我们刻画了变分最小化器何时继承目标分布的对称性……

    arXiv:2604.18310v2 Announce Type: replace-cross  Abstract: Variational inference (VI) is a central tool in modern machine learning, used to approximate an intractable target density by optimising over a tractable family of distributions. As the variational family cannot typically represent the target exactly, guarantees on the quality of the resulting approximation are crucial for understanding which of its properties VI can faithfully capture. Recent work has identified instances in which symmetries of the target and the variational family enable the recovery of certain statistics, even under model misspecification. However, these guarantees are inherently problem-specific and offer little insight into the fundamental mechanism by which symmetry forces statistic recovery. In this paper, we overcome this limitation by developing a general theory of symmetry-induced statistic recovery in variational inference. First, we characterise when variational minimisers inherit the symmetries of 
    
[^438]: 基于原型的概念模型：实现可验证的概念对齐

    Prototype-Grounded Concept Models for Verifiable Concept Alignment

    [https://arxiv.org/abs/2604.16076](https://arxiv.org/abs/2604.16076)

    PGCM通过将概念锚定到可作为明确证据的视觉原型上，使概念语义可直接验证并支持原型层面的人工干预，在与最先进概念瓶颈模型性能相当的情况下大幅提升了透明度、可解释性和可干预性。

    

    概念瓶颈模型旨在通过人类可理解的概念来结构化预测，从而提高深度学习的可解释性，但它们无法验证学习到的概念是否与人类期望的含义相一致，这损害了可解释性。我们提出了基于原型的概念模型（PGCMs），将概念锚定在学习到的视觉原型上，即作为概念明确证据的图像局部区域。这种锚定方式使概念语义能够被直接检查，并支持在原型层面进行有针对性的人工干预以纠正概念错位。实验结果表明，PGCMs 在取得与最先进 CBMs 相当的预测性能的同时，显著提升了透明度、可解释性和可干预性。

    arXiv:2604.16076v3 Announce Type: replace-cross  Abstract: Concept Bottleneck Models (CBMs) aim to improve interpretability in Deep Learning by structuring predictions through human-understandable concepts, but they provide no way to verify whether learned concepts align with the human's intended meaning, hurting interpretability. We introduce Prototype-Grounded Concept Models (PGCMs), which ground concepts in learned visual prototypes: image parts that serve as explicit evidence for the concepts. This grounding enables direct inspection of concept semantics and supports targeted human intervention at the prototype level to correct misalignments. Empirically, PGCMs achieve similar predictive performance as state-of-the-art CBMs while substantially improving transparency, interpretability, and intervenability.
    
[^439]: 智能的定量定义

    A Quantitative Definition of Intelligence

    [https://arxiv.org/abs/2604.10873](https://arxiv.org/abs/2604.10873)

    该论文提出了一个可操作的智能定量定义——用智能密度（正确回答问题数的对数除以描述长度）来衡量物理系统的智能，并证明了知晓某个领域的最小系统必然是迭代式的，而非单纯记忆式的。

    

    我们为物理系统提出了一个可操作的、定量的智能定义，并证明能够正确回答某个领域的最小系统是迭代式的。系统的智能密度定义为正确回答的独立问题数量的对数除以其描述长度。如果系统的描述长度随问题规模呈指数增长，则该系统是在进行记忆。在输入丰富的领域中，当系统的智能密度无限增长时，该系统即“知晓”该领域。这需要迭代，即对其自身结果反复应用一个固定的转换函数。在有限资源带来的规模压力下，能够回答足够远问题的最小设计是迭代式的，并最终知晓该领域。仅凭答案可以排除存储机制，但很难排除固定长度的设计，因此大系统“知晓”领域的证据主要是结构性的。该定义与底层实现介质无关，且相对于提问者而言。

    arXiv:2604.10873v3 Announce Type: replace  Abstract: We propose an operational, quantitative definition of intelligence for physical systems and show that the smallest system that correctly answers a domain is iterative. The intelligence density of a system is the logarithm of the number of correctly answered independent questions divided by its description length. A system memorizes if its description length grows exponentially with the size of the questions. In an input-rich domain, a system knows the domain when its density grows without bound. This requires iteration, the repeated application of a fixed transition function to its own results. Under pressure on size from limited resources, the smallest design answering far enough is iterative and eventually knows the domain. Answers alone can exclude storage but hardly a fixed-length design, so the evidence that a large system knows is mainly structural. The definition is substrate-independent and relative to an interrogator.
    
[^440]: 通过互条件化实现分子图生成的等变高效离散与连续联合MeanFlow框架

    Equivariant Efficient Joint Discrete and Continuous MeanFlow via Mutual Conditioning for Molecular Graph Generation

    [https://arxiv.org/abs/2604.08189](https://arxiv.org/abs/2604.08189)

    提出了SE(3)等变的统一框架EQUIMF，通过共享几何图编码器实现分子拓扑与几何的互条件化，并结合连续与离散MeanFlow，实现高效且协调的分子图联合生成。

    

    分子图生成需要对离散拓扑结构与连续三维几何进行联合建模，二者异构的状态空间和不同的动力学特性给协调生成带来了挑战。现有的扩散模型和流匹配方法往往存在拓扑与几何交互不足或采样成本高昂的问题。为解决这些挑战，我们提出了等变MeanFlow（EQUIMF），这是一个统一的SE(3)等变框架，用于高效地进行离散与连续的联合分子图生成。EQUIMF采用共享的几何图编码器来实现分子拓扑与几何之间的互条件化。具体而言，该框架利用连续MeanFlow预测区间平均速度以更新坐标，并采用离散MeanFlow公式直接学习原子类型和化学键类型的有限时间转移核，同时由规定的正向加噪过程进行监督。这一设计统一了时间模型……

    arXiv:2604.08189v2 Announce Type: replace  Abstract: Molecular graph generation requires jointly modeling discrete topology and continuous 3D geometry, whose heterogeneous state spaces and distinct dynamics pose challenges to coordinated generation. Existing diffusion and flow-matching methods often suffer from insufficient topology-geometry interactions or high sampling costs. To address these challenges, we propose Equivariant MeanFlow (EQUIMF), a unified SE(3)-equivariant framework for efficient joint discrete and continuous molecular graph generation. EQUIMF employs a shared geometric graph encoder to enable mutual conditioning between molecular topology and geometry. Specifically, it leverages continuous MeanFlow to predict interval-averaged velocities for coordinate updates and adopts a discrete MeanFlow formulation to directly learn finite-time transition kernels for atom and bond types, supervised by the prescribed forward noising process. This design unifies the temporal model
    
[^441]: 具有多序列层次结构、不规则设计以及分组/潜在组设计的广义层次贝叶斯分割

    Generalised Hierarchical Bayesian Segmentation with Multi-Sequence Hierarchies, and Irregular and Grouped/Latent-Group Designs

    [https://arxiv.org/abs/2603.14681](https://arxiv.org/abs/2603.14681)

    该论文提出了一个精确的层次贝叶斯多变点分割框架，通过累积充分统计量与和积/最大和递归，统一支持多序列层次结构以及不规则观测设计和分组/潜在组设计，可精确计算片段数后验分布、边界概率与最大后验分割。

    

    我们开发了一种精确的贝叶斯方法，用于对规则或不规则设计上的有序数据进行多变点分割。对于具有正常共轭片段先验的规则指数族观测模型，累积充分统计量给出每个候选片段的边际似然与后验矩，而这张分块得分表是观测模型唯一介入之处。基于有序分割的和积递归可返回片段数量的后验分布、变点与边界边际、片段概率、任意窗口内存在边界的精确概率，以及分段常数信号的后验均值与方差；另一个独立的最大和递归则返回联合最大后验（MAP）分割。这些递归能够容纳依赖于设计的分割先验，其中观测间隙上的泊松变化过程给出边界风险率 $e^{\Lambda_j}-1$；……

    arXiv:2603.14681v4 Announce Type: replace  Abstract: We develop an exact Bayesian method for multiple-changepoint segmentation of ordered data on regular or irregular designs. For regular exponential-family observation models with proper conjugate segment priors, cumulative sufficient statistics give the marginal likelihood and posterior moments of every candidate segment, and this table of block scores is the only place where the observation model enters. Sum-product recursions over ordered partitions return the posterior distribution of the number of segments, changepoint and boundary marginals, segment probabilities, exact probabilities of a boundary within any window, and the posterior mean and variance of the piecewise-constant signal; a separate max-sum recursion returns the joint maximum-a-posteriori partition. The recursions accommodate design-dependent partition priors, for which a Poisson change process on the observation gaps gives the boundary hazard $e^{\Lambda_j}-1$; exac
    
[^442]: 泛化公平Top-$k$选择：一种综合方法

    Generalizing Fair Top-$k$ Selection: An Integrative Approach

    [https://arxiv.org/abs/2603.04689](https://arxiv.org/abs/2603.04689)

    该论文将公平Top-$k$选择问题推广到多受保护群体并需最小化与参考评分函数偏差的情形，揭示了先前研究忽视的关键问题，并证明考虑该问题后即使面对二维数据集和较小的取值，问题也可能在计算上不可解。

    

    公平的Top-$k$选择，即确保少数群体或历史上处于劣势地位的群体成员在前$k$个被选出的候选人中获得适当的比例代表性，已经引起了广泛关注。我们研究了在存在多个受保护群体的情况下寻找公平的（线性）评分函数的问题，同时最小化与某个参考评分函数之间的偏差。这推广了先前的设定——先前的研究仅限于单群体情形且不考虑偏差最小化。先前的研究暗示，受保护群体的数量可能对运行时间效率影响有限。然而，出于实验探索的需要，我们发现这一推论忽视了一个可能影响结果公平性的关键问题。一旦正确考虑这一问题，我们的困难性分析表明，即使是对于二维数据集和较小的取值，该问题也可能在计算上变得难以处理。

    arXiv:2603.04689v5 Announce Type: replace-cross  Abstract: Fair top-$k$ selection, which ensures appropriate proportional representation of members from minority or historically disadvantaged groups among the top-$k$ selected candidates, has drawn significant attention. We study the problem of finding a fair (linear) scoring function with multiple protected groups while also minimizing the disparity from a reference scoring function. This generalizes the prior setup, which was restricted to the single-group setting without disparity minimization. Previous studies imply that the number of protected groups may have a limited impact on the runtime efficiency. However, driven by the need for experimental exploration, we find that this implication overlooks a critical issue that may affect the fairness of the outcome. Once this issue is properly considered, our hardness analysis shows that the problem may become computationally intractable even for a two-dimensional dataset and small values
    
[^443]: 贝叶斯对抗隐私

    Bayesian Adversarial Privacy

    [https://arxiv.org/abs/2603.04199](https://arxiv.org/abs/2603.04199)

    该论文基于贝叶斯决策理论提出了一种新型量化隐私概念，在对抗性环境中建模披露决策的影响，并主张信息发布方应从先验视角而非数据条件视角做出披露决策。

    

    关于隐私的理论与应用研究涵盖了极其广泛的不同方法、侧重点和目标。本工作引入了一种新颖的量化隐私概念，该概念既具有情境相关性又具有特定性。我们在统计披露控制和差分隐私思想的基础上进行构建和扩展，目标是在对抗性环境中对披露决策的影响进行建模。我们的定义依赖于标准贝叶斯决策理论中固有的概念，同时在几个重要方面与之有所偏离。特别地：(i) 对数据本身的推断变得有意义；(ii) 控制敏感信息发布的一方应从先验视角而非以数据为条件来做出披露决策，这一特征与贝叶斯实验设计所共有。我们通过具有启发性的玩具示例来突出该方法的具体特性。

    arXiv:2603.04199v3 Announce Type: replace-cross  Abstract: Theoretical and applied research into privacy encompasses an incredibly broad swathe of differing approaches, emphases and aims. This work introduces a novel quantitative notion of privacy that is both contextual and specific. Building on and extending ideas from statistical disclosure control and differential privacy, our aim is to model the implications of a disclosure decision in an adversarial setting. Our definition relies on concepts inherent to standard Bayesian decision theory, while departing from them in several important respects. In particular, (i) inference about the data itself becomes meaningful and (ii) the party controlling the release of sensitive information should make disclosure decisions from the prior viewpoint, rather than conditional on the data, which is a feature shared with Bayesian experimental design. Illuminating toy examples are used to highlight the specificities of the method.
    
[^444]: 额外的模型响应对LLM级联有何贡献？

    What Do Additional Model Responses Contribute to LLM Cascades?

    [https://arxiv.org/abs/2602.19509](https://arxiv.org/abs/2602.19509)

    本文通过回顾性研究Pyramid MoA系统发现，在决定是否将问题升级给更强模型时，让级联的选择器参考全部三个小模型的响应（而非仅指定模型的响应），可在相同的强模型调用率下平均提升1.19个百分点的准确率。

    

    语言模型级联通过让三个小模型而非一个小模型来回答问题，能获得什么？我们在Pyramid MoA——一个我们设计的混合智能体系统中对此进行了回顾性研究。三个小模型独立回答问题，Pyramid从中选择一个答案，然后决定是返回该答案还是将问题升级给更强的模型。其选择器有时能够恢复指定小模型遗漏的答案，但它也会跳过正确答案，且并未带来一致的准确率优势。那么，另外两个响应是否仍能帮助决定何时升级？我们拟合了两个决策规则：对于每个问题，若规则决定停止，则返回指定模型的答案；若决定升级，则返回相同的强模型答案。其中一个规则仅请求指定模型的响应，另一个规则则在每个问题上请求全部三个模型的响应。在匹配的强模型调用率下，参考同伴模型响应的规则平均准确率高出1.19个百分点。

    arXiv:2602.19509v4 Announce Type: replace-cross  Abstract: What does a language-model cascade gain by asking three small models to answer a question instead of one? We studied this retrospectively in Pyramid MoA, a mixture-of-agents system we designed. Three small models answer independently. Pyramid selects one answer, then decides whether to return it or escalate the question to a stronger model. Its selector sometimes recovered answers a designated small model missed, but it also passed over correct answers and gave no consistent accuracy advantage. Could the other two responses still help decide when to escalate? We fitted two rules. For each question, both would return the designated model's answer if they stopped and the same strong-model answer if they escalated. One requested only the designated model's response. The other requested all three on every question. Across matched strong-call rates, the rule that consulted the peers was more accurate on average by 1.19 percentage po
    
[^445]: 基于分布核的无优化图嵌入社区发现方法

    Optimization-Free Graph Embedding via Distributional Kernel for Community Detection

    [https://arxiv.org/abs/2602.13634](https://arxiv.org/abs/2602.13634)

    该论文提出一种基于加权分布感知核的无优化图嵌入方法，首次显式融合节点分布与节点度分布两种特征，有效缓解邻域聚合方法的过平滑问题并提升社区发现效果。

    

    邻域聚合策略是图嵌入中广泛使用的方法，是图神经网络（GNN）和Weisfeiler-Lehman（WL）方法的基础。然而，基于NAS的方法被发现容易出现过平滑问题——即随着迭代次数增加，节点可区分性逐渐丧失——从而限制了其有效性。本文识别出网络中两个对表达性表示至关重要但在现有方法中被忽视的特征，即节点分布和节点度分布。我们证明这些被忽视的特征是导致NAS方法过平滑的重要因素。为解决这一问题，我们提出了一种新颖的加权分布感知核，在嵌入节点的同时考虑其分布特征。我们的方法有三个显著特点：（1）它是首个显式融合两种分布特征的方法；（2）……

    arXiv:2602.13634v2 Announce Type: replace  Abstract: Neighborhood Aggregation Strategy (NAS) is a widely used approach in graph embedding, underpinning both Graph Neural Networks (GNNs) and Weisfeiler-Lehman (WL) methods. However, NAS-based methods are identified to be prone to over-smoothing-the loss of node distinguishability with increased iterations-thereby limiting their effectiveness. This paper identifies two characteristics in a network, i.e., the distributions of nodes and node degrees that are critical for expressive representation but have been overlooked in existing methods. We show that these overlooked characteristics contribute significantly to over-smoothing of NAS-methods. To address this, we propose a novel weighted distribution-aware kernel that embeds nodes while taking their distributional characteristics into consideration. Our method has three distinguishing features: (1) it is the first method to explicitly incorporate both distributional characteristics; (2) it
    
[^446]: Muon在联想记忆学习中的训练动力学与缩放定律

    Muon in Associative Memory Learning: Training Dynamics and Scaling Laws

    [https://arxiv.org/abs/2602.05725](https://arxiv.org/abs/2602.05725)

    该论文从理论上证明Muon优化器通过矩阵符号预条件缓解了梯度下降在联想记忆学习中频率成分学习不均衡的问题，在无噪声情形下实现指数级加速，并在有噪声情形下展现出优于梯度下降的缩放效率。

    

    Muon通过梯度的矩阵符号来更新矩阵参数，已展现出强劲的实证收益，但其动力学和缩放行为在理论上仍不清楚。我们在一个具有softmax检索和层级频率谱的线性联想记忆模型中研究Muon，并同时考虑有标签噪声和无标签噪声的情形。在该设定中，我们表明梯度下降（GD）以高度不均衡的速率学习各频率成分，导致收敛缓慢并受低频成分的瓶颈限制。相比之下，Muon优化器缓解了这种不平衡，带来更快且更均匀的学习进展。具体而言，在无噪声情形下，Muon相比GD实现了指数级加速；在具有幂律频率谱的有噪声情形中，我们推导了Muon的缩放定律，并证明其缩放效率优于GD。此外，我们还表明Muon可以被解释为由自适应（机制）产生的隐式矩阵预条件子。

    arXiv:2602.05725v4 Announce Type: replace  Abstract: Muon updates matrix parameters via the matrix sign of the gradient and has shown strong empirical gains, yet its dynamics and scaling behavior remain unclear in theory. We study Muon in a linear associative memory model with softmax retrieval and a hierarchical frequency spectrum over query-answer pairs, with and without label noise. In this setting, we show that Gradient Descent (GD) learns frequency components at highly imbalanced rates, leading to slow convergence bottlenecked by low-frequency components. In contrast, the Muon optimizer mitigates this imbalance, leading to faster and more uniform progress. Specifically, in the noiseless case, Muon achieves an exponential speedup over GD; in the noisy case with a power-law frequency spectrum, we derive Muon's scaling law and demonstrate its superior scaling efficiency over GD. Furthermore, we show that Muon can be interpreted as an implicit matrix preconditioner arising from adapti
    
[^447]: 面向非阿贝尔晶格规范理论的可泛化等变扩散模型

    Generalizable Equivariant Diffusion Models for Non-Abelian Lattice Gauge Theory

    [https://arxiv.org/abs/2601.19552](https://arxiv.org/abs/2601.19552)

    该论文提出基于晶格规范等变卷积神经网络（L-CNN）并结合Metropolis调整退火朗之万算法（MAALA）的规范等变扩散模型，能够准确模拟非阿贝尔晶格规范理论，并在仅用单一系综训练的情况下出色泛化到更大的逆耦合常数和晶格尺寸。

    

    我们证明了规范等变扩散模型可以利用Metropolis调整的退火朗之万算法（MAALA）准确地模拟非阿贝尔晶格规范理论的物理，并以二维U(2)和SU(2)规范理论的计算为例进行了验证。我们的网络架构基于晶格规范等变卷积神经网络（L-CNN），该网络能够尊重晶格上的局域和全局对称性。模型在通过传统蒙特卡洛方法生成的单一系综上进行训练。通过研究各种尺寸的Wilson环以及拓扑磁化率，我们发现扩散方法在泛化到更大的逆耦合常数和晶格尺寸时表现十分出色，精度损失微乎其微，同时保持了中等偏高的接受率。

    arXiv:2601.19552v2 Announce Type: replace-cross  Abstract: We demonstrate that gauge equivariant diffusion models can accurately model the physics of non-Abelian lattice gauge theory using the Metropolis-adjusted annealed Langevin algorithm (MAALA), as exemplified by computations in two-dimensional U(2) and SU(2) gauge theories. Our network architecture is based on lattice gauge equivariant convolutional neural networks (L-CNNs), which respect local and global symmetries on the lattice. Models are trained on a single ensemble generated using a traditional Monte Carlo method. By studying Wilson loops of various size as well as the topological susceptibility, we find that the diffusion approach generalizes remarkably well to larger inverse couplings and lattice sizes with negligible loss of accuracy while retaining moderately high acceptance rates.
    
[^448]: 面向群体公平性的流式输出重排序：算法、证明与扩展实验

    Reordering Stream Output for Group Fairness: Algorithms, Proofs, and Extended Experiments

    [https://arxiv.org/abs/2601.08976](https://arxiv.org/abs/2601.08976)

    该论文提出了一种通过重排序数据流输出来恢复滑动窗口上群体公平性的最优且高效算法，在真实数据集上实现高达99.3%的块级公平性提升，同时保持毫秒级延迟，适合实时部署。

    

    我们研究了通过对输出进行重排序来恢复数据流滑动窗口上连续群体公平性的问题。我们引入了一个公平性模型，该模型将每个滑动窗口划分为应用定义的块（例如页面），为具有重尾相关性分布的应用提供页面级别的群体曝光公平性近似。我们开发了最优且高效的重排序算法，在检测到公平性违规时，重新排列项目以最大化公平块的数量。我们证明了这些算法的最优性，并表明它们适合实时部署。在五个大规模真实数据集上的实验表明，块级公平性提升高达99.3%（通常为80-90%），同时实现了毫秒级延迟和高吞吐量。最后，一项涵盖两个推荐应用、共有200名Prolific参与者参与的用户研究表明，用户显著偏好

    arXiv:2601.08976v2 Announce Type: replace  Abstract: We study the problem of restoring continuous group fairness over sliding windows in data streams through reordering the output. We introduce a fairness model that partitions each sliding window into application-defined blocks (e.g., pages), providing a page-level approximation of group exposure fairness for applications with heavy-tailed relevance distributions. We develop optimal and efficient reordering algorithms that, upon detecting a fairness violation, rearrange items to maximize the number of fair blocks. We prove the optimality of our algorithms and show that they are suitable for real-time deployment. Experiments on five large-scale real-world datasets demonstrate improvements of up to 99.3% in block-level fairness (typically 80-90%), while achieving millisecond-level latency and high throughput. Finally, a user study with 200 Prolific participants across two recommendation applications shows that users significantly prefer 
    
[^449]: 基于物理信息高斯过程回归求解线性微分算子的特征值问题

    Physics-Informed Gaussian Process Regression for Solving Eigenvalue Problems of Linear Differential Operators

    [https://arxiv.org/abs/2601.06462](https://arxiv.org/abs/2601.06462)

    该论文提出一种基于协方差的物理信息高斯过程回归方法，通过增广约束算子同时编码控制微分方程与边界条件，并利用后验协方差的可计算谱指标来求解线性微分算子的特征值问题。

    

    将物理信息高斯过程回归应用于特征值问题面临一个根本性挑战：齐次观测会产生平凡的预测均值，并使边缘似然中的数据拟合项失去信息量。受系统辨识的启发，我们构造了一种基于协方差的指标，通过增广约束算子同时施加控制微分方程与边界条件。对于有限维对应情形，我们证明当且仅当增广约束矩阵具有非平凡零空间时，后验协方差才是非平凡的，并且所得的后验样本固有地满足边界条件。这一代数性质启发了一种在核配置方法设定下可计算的谱指标。我们通过五个例子展示该方法：一个加载弦的有理特征值问题，以及四个线性问题（一维和二维……）

    arXiv:2601.06462v2 Announce Type: replace-cross  Abstract: Applying physics-informed Gaussian process regression to an eigenvalue problem poses a fundamental challenge because homogeneous observations produce a trivial predictive mean and an uninformative data-fit term in the marginal likelihood. Drawing inspiration from system identification,{ we construct a covariance-based indicator that imposes both the governing differential equation and the boundary conditions via an augmented constraint operator. For a finite-dimensional analogue, we prove that the posterior covariance is non-trivial exactly when the augmented constraint matrix has a non-trivial null space, and that the resulting posterior samples inherently satisfy the boundary conditions. This algebraic property motivates a computable spectral indicator for the kernel-collocation setting. We illustrate this approach across five examples: a rational eigenvalue problem for a loaded string, and four linear problems (one- and two-
    
[^450]: 核流形：一种高斯过程模型选择的几何方法

    The Kernel Manifold: A Geometric Approach to Gaussian Process Model Selection

    [https://arxiv.org/abs/2601.05371](https://arxiv.org/abs/2601.05371)

    该论文提出核流形贝叶斯优化，通过证明平方根Jensen-Shannon散度是一种度量并将其用于把组合核库嵌入连续欧几里得流形，从而以几何方式高效地解决高斯过程的核选择问题。

    

    高斯过程（GP）回归是材料与工艺发现中代理建模和主动优化的基础。其性能与采集函数的可靠性在很大程度上取决于协方差核的选择，若核设定不当，可能导致不确定性校准失准和次优的实验设计。然而，核的选择仍然具有挑战性且计算代价高昂。我们提出了核流形贝叶斯优化，该方法将组合核库嵌入到一个连续的欧几里得流形中，从而对其进行搜索。该嵌入利用了由候选核诱导的GP先验之间的平方根Jensen-Shannon散度。我们证明了该散度是一种度量，并通过与Hellinger距离和对称化Kullback-Leibler散度的对比，展示了其在实现低失真、低维嵌入方面的适用性。贝叶斯优化直接在嵌入坐标上进行操作，将每个提案映射到其最近…

    arXiv:2601.05371v3 Announce Type: replace  Abstract: Gaussian Process (GP) regression underpins surrogate modeling and active optimization in materials and process discovery. Its performance and acquisition reliability depend critically on the covariance kernel, whose misspecification can cause miscalibrated uncertainty and suboptimal experimental design. However, kernel selection remains challenging and computationally expensive. We introduce Kernel Manifold Bayesian Optimization (KM-BO), which searches a compositional kernel library by embedding it into a continuous Euclidean manifold. The embedding uses the square-root Jensen-Shannon divergence between GP priors induced by candidate kernels. We prove that this divergence is a metric and show, compared with Hellinger distance and symmetrized Kullback-Leibler divergence, its suitability for low-distortion, low-dimensional embedding. Bayesian optimization operates directly on the embedded coordinates, mapping each proposal to its neare
    
[^451]: 量子行走与欠阻尼朗之万动力学之间学习关系的研究

    Learning Relationship between Quantum Walks and Underdamped Langevin Dynamics

    [https://arxiv.org/abs/2601.01589](https://arxiv.org/abs/2601.01589)

    本文从Le Cam亏缺距离的角度揭示了带硬币量子行走与欠阻尼朗之万动力学之间的学习关系，将量子搜索算法的二次加速与经典梯度加速采样算法统一联系起来。

    

    快速计算算法一直有着持续的需求，其发展受到量子加速和经典加速等进展的推动。本文旨在研究基于量子行走的量子计算搜索算法，以及基于朗之万动力学的经典计算采样算法。在量子方面，基于量子行走的搜索算法能够比其经典对应算法实现二次加速。在经典方面，大量研究聚焦于梯度加速，其中由欠阻尼朗之万动力学导出的梯度调整算法比传统朗之万算法提供了二次加速。由于搜索算法和采样算法都是为解决学习任务而设计的，我们研究了带硬币量子行走与欠阻尼朗之万动力学之间的学习关系。具体而言，我们证明，就Le Cam亏缺距离而言，一个q……（原文摘要在此处截断）

    arXiv:2601.01589v2 Announce Type: replace-cross  Abstract: Fast computational algorithms are in constant demand, and their development has been driven by advances such as quantum speedup and classical acceleration. This paper intends to study search algorithms based on quantum walks in quantum computation and sampling algorithms based on Langevin dynamics in classical computation. On the quantum side, quantum walk-based search algorithms can achieve quadratic speedups over their classical counterparts. On the classical side, considerable research has focused on gradient acceleration, with gradient-adjusted algorithms derived from underdamped Langevin dynamics providing quadratic acceleration over conventional Langevin algorithms. Because both search and sampling algorithms are designed to address learning tasks, we investigate learning relationship between coined quantum walks and underdamped Langevin dynamics. Specifically, we show that, in terms of the Le Cam deficiency distance, a q
    
[^452]: 基于自适应贝叶斯子空间优化器的鲁棒高效零阶大语言模型微调

    Robust and Efficient Zeroth-Order LLM Fine-Tuning via Adaptive Bayesian Subspace Optimizer

    [https://arxiv.org/abs/2601.01452](https://arxiv.org/abs/2601.01452)

    本文提出BSZO，一种自适应贝叶斯子空间零阶优化器，通过卡尔曼滤波和贝叶斯推断融合多方向有限差分信息，实现了鲁棒高效的大语言模型微调，并在理论上将主导迭代复杂度降低约k倍。

    

    使用零阶（ZO）优化对大语言模型（LLM）进行微调，通过函数评估来近似梯度，从而降低内存消耗。然而，现有方法在低精度训练下会出现崩溃或显著的性能下降。我们提出了BSZO，一种自适应贝叶斯子空间零阶优化器，它应用卡尔曼滤波来融合子空间内多个扰动方向的有限差分信息。通过将每个有限差分测量视为含噪观测，BSZO构建了子空间投影梯度的后验分布，并通过贝叶斯推断进行更新，同时采用基于残差的自适应机制来适应噪声变化。理论上，BSZO相对于标准零阶方法将主导迭代项降低了大约k倍。在RoBERTa、Mistral和OPT模型上的实验表明，BSZO在各项任务中均优于基线方法。

    arXiv:2601.01452v5 Announce Type: replace-cross  Abstract: Fine-tuning large language models (LLMs) with zeroth-order (ZO) optimization reduces memory by approximating gradients through function evaluations. However, existing methods suffer from collapse or substantial performance degradation under low-precision training. We introduce BSZO, an adaptive Bayesian Subspace Zeroth-Order Optimizer, which applies Kalman filtering to combine finite-difference information across multiple perturbation directions within a subspace. By treating each finite-difference measurement as a noisy observation, BSZO builds a posterior distribution over the subspace-projected gradient and updates it through Bayesian inference, with a residual-based adaptive mechanism to adapt to noise variations. Theoretically, BSZO reduces the leading iteration term by roughly a factor of $k$ relative to standard ZO methods. Experiments on RoBERTa, Mistral, and OPT models show that BSZO outperforms the baselines across va
    
[^453]: xGR：大规模场景下高效的生成式推荐服务系统

    xGR: Efficient Generative Recommendation Serving at Scale

    [https://arxiv.org/abs/2512.11529](https://arxiv.org/abs/2512.11529)

    提出面向生成式推荐的服务系统xGR，通过优化大束宽解码与庞大物品空间下的排序开销，在大规模高并发场景中实现严格低延迟的高效服务。

    

    arXiv:2512.11529v4 公告类型：替换 摘要：推荐系统通过提供个性化预测带来了显著的经济效益。生成式推荐（GR）集成大语言模型（LLMs）以增强对长用户-物品交互序列的理解。尤其是，全流程GR范式通过束搜索来保留最有前景的物品候选，从而以自回归的方式实现端到端的物品生成。尽管采用了基于注意力的架构，全流程GR的工作负载与大语言模型服务的工作负载存在显著差异。全流程GR通常需要处理长提示，同时仅产生较短的固定长度输出，但由于束宽较大，每个解码阶段的计算成本尤其高昂。此外，由于束搜索涉及庞大的物品空间，排序开销变得尤为耗时。我们提出了xGR，一个面向GR的服务系统，能够在高并发场景下满足严格的低延迟要求。

    arXiv:2512.11529v4 Announce Type: replace  Abstract: Recommendation systems deliver substantial economic benefits by providing personalized predictions. Generative recommendation (GR) integrates large language models (LLMs) to enhance the understanding of long user-item interaction sequences. In particular, the full-pipeline GR paradigm performs beam search to retain the most promising item candidates, enabling end-to-end item generation in an autoregressive manner. Despite employing attention-based architectures, full-pipeline GR's workload differs markedly from that of LLM serving. Full-pipeline GR typically processes long prompts while producing short, fixed-length outputs, yet the computational cost of each decode phase is especially high due to the large beam width. Furthermore, since the beam search involves a vast item space, the sorting overhead becomes particularly time-consuming. We propose xGR, a GR-oriented serving system that meets strict low-latency requirements in high-c
    
[^454]: MaxShapley：面向生成式搜索的公平上下文归因

    MaxShapley: Towards Fair Context Attribution for Generative Search

    [https://arxiv.org/abs/2512.05958](https://arxiv.org/abs/2512.05958)

    提出 MaxShapley 算法——Shapley 值的一种特例，通过可分解的最大-和效用函数在多项式时间内为生成式搜索中检索到的外部文档实现公平的信用归因，归因质量与完整 Shapley 计算相当但计算成本大幅降低。

    

    基于大语言模型（LLM）的生成式搜索引擎正在取代传统搜索，从根本上改变了信息提供者获得报酬的方式。为了维持这一生态系统的可持续性，我们需要公平的机制，根据内容提供者对生成答案的贡献对其进行归因和补偿。我们提出了 MaxShapley，这是一种高效算法，用于在先检索外部来源、再进行生成的生成式搜索流水线中实现公平的信用归因。MaxShapley 是著名的 Shapley 值的一种特例；它利用可分解的最大-和效用函数来计算归因，其计算复杂度关于文档数量为多项式级，而 Shapley 值的最坏情况成本则是指数级的。我们在三个多跳问答数据集（HotPotQA、MuSiQUE、MS-MARCO）上对 MaxShapley 进行了评估；MaxShapley 实现了与基于 LLM 的完整 Shapley 计算相当的归因质量，同时仅消耗其一小部分的计算开销。

    arXiv:2512.05958v3 Announce Type: replace-cross  Abstract: Generative search engines based on large language models (LLMs) are replacing traditional search, fundamentally changing how information providers are compensated. To sustain this ecosystem, we need fair mechanisms to attribute and compensate content providers based on their contributions to generated answers. We introduce MaxShapley, an efficient algorithm for fair credit attribution in generative search pipelines that retrieve external sources before generation. MaxShapley is a special case of the celebrated Shapley value; it leverages a decomposable max-sum utility function to compute attributions with polynomial-time computation in the number of documents, as opposed to the exponential worst-case cost of Shapley values. We evaluate MaxShapley on three multi-hop QA datasets (HotPotQA, MuSiQUE, MS-MARCO); MaxShapley achieves comparable attribution quality to an LLM-based full Shapley computation, while consuming a fraction of
    
[^455]: 强化学习后训练如何诱导技能组合？——以Countdown任务为例的案例研究

    How Does RL Post-training Induce Skill Composition? A Case Study on Countdown

    [https://arxiv.org/abs/2512.01775](https://arxiv.org/abs/2512.01775)

    本文通过将Countdown任务中模型的解答解析为表达式树，发现RL后训练能诱导模型对子任务技能进行组合式复用（实现对更大规模和未见结构的分布外泛化），且技能习得的顺序由任务的组合结构决定。

    

    虽然强化学习（RL）成功提升了大型语言模型的推理能力，但其在促进组合泛化（即从已知组件合成新技能的能力）方面的作用，常与单纯的长度泛化相混淆。为此，我们研究了RL后训练在技能组合方面究竟教会了模型什么，以及组合结构如何影响技能迁移。我们聚焦于Countdown任务（给定n个数字和一个目标值，构造一个运算结果等于目标值的表达式），并将模型解答解析为表达式树，其中每个子树对应一个可复用的子任务，因而可被视为一种“技能”。通过跟踪树形状及其成功率随训练的变化，我们发现：(i) 模型能对更大的n以及未见过的树形状实现分布外（OOD）泛化，表明子任务被组合式复用；(ii) 技能习得的顺序取决于组合结构——模型先掌握浅层平衡（摘要原文在此处截断）

    arXiv:2512.01775v2 Announce Type: replace  Abstract: While reinforcement learning (RL) successfully enhances reasoning in large language models, its role in fostering compositional generalization (the ability to synthesize novel skills from known components) is often conflated with mere length generalization. To this end, we study what RL post-training teaches about skill composition and how the composition structure affects the skill transfer. We focus on the Countdown task (given n numbers and a target, form an expression that evaluates to the target) and analyze model solutions as expression trees, where each subtree corresponds to a reusable subtask and thus can be viewed as a "skill." Tracking tree shapes and their success rates over training, we find: (i) out-of-distribution (OOD) generalization to larger n and to unseen tree shapes, indicating compositional reuse of subtasks; (ii) the order of skill acquisition depends upon the composition structure---models master shallow balan
    
[^456]: 你的模型的能耗并非你的实验的能耗：面向再训练机器学习模型的生命周期能耗核算

    Your model's energy is not your experiment's: lifecycle accounting for retrained ML models

    [https://arxiv.org/abs/2511.08120](https://arxiv.org/abs/2511.08120)

    论文提出ECLAIR协议来测量再训练机器学习模型的运行能耗，并证明留出法与交叉验证的能耗估计存在系统性偏差，且无法通过与再训练策略无关的修正因子加以修复。

    

    机器学习模型的能耗通常是通过在能耗追踪器下运行留出法或交叉验证实验来报告的。这类基于实验的数字衡量的是实验本身，而非已部署的模型——后者要为每一个到来的实例提供服务，并随着标注数据的积累而被反复再训练。我们将模型的运行能耗定义为数据流、再训练策略、服务粒度和能耗核算模型的函数，并提出ECLAIR——一种可同样适用于批量学习者和流式学习者的预贯序测量协议，同时提出一种能够从小型开发实验预测运行能耗的预测器。我们证明，在常见的再训练策略下，留出法和交叉验证的数字存在系统性偏差：它们会依据再训练策略的不同而低估或高估运行能耗，因此不存在任何与策略无关的修正因子能够修复这些偏差。在五个静态数据集上进行的1,575次运行中，对五种模型族……（原文摘要在此处截断）

    arXiv:2511.08120v3 Announce Type: replace-cross  Abstract: The energy of a machine learning model is usually reported by running a holdout or cross-validation experiment under an energy tracker. Such experiment-bound figures measure an experiment, not a deployed model, which serves every incoming instance and is retrained as labelled data accumulate. We define a model's operational energy as a function of the data stream, the retraining policy, the serving granularity and the energy-accounting model, and propose ECLAIR, a prequential protocol that measures it for batch and streaming learners alike, together with a forecaster of operational energy from small development experiments. We prove that, under common retraining policies, holdout and cross-validation figures err systematically: they underestimate or overestimate the operational energy depending on the policy, so no policy-independent correction factor can repair them. In 1,575 runs on five stationary datasets, five model famili
    
[^457]: 基于小球方法的物理信息统计学习的复杂度相关误差率

    Complexity Dependent Error Rates for Physics-informed Statistical Learning via the Small-ball Method

    [https://arxiv.org/abs/2510.23149](https://arxiv.org/abs/2510.23149)

    本文通过小球方法为物理信息统计学习建立了复杂度相关的误差率，回答了软惩罚与硬约束之间的权衡问题，并量化了引入物理知识相较于纯数据驱动方法所带来的统计增益。

    

    物理信息统计学习将经验数据与物理知识相结合，以提升估计器的统计性能。尽管PISL方法在实践中被广泛使用，但目前仍缺乏对信息正则化如何影响统计性质的全面理论理解。具体而言，两个基本问题尚未得到充分解答：（A）软惩罚与硬约束之间的权衡是什么，（B）与纯数据驱动的经验误差最小化相比，引入物理知识能带来多大的统计增益。本文针对凸包满足小球条件的函数类（尤其是凸函数类），在以线性方程形式表达的物理知识下，通过基于小球方法构建适当的复杂度相关误差率，来解答上述两个问题。我们进一步将这些结论具体化到有限维d的线性函数类（摘要在此处截断）。

    arXiv:2510.23149v2 Announce Type: replace  Abstract: Physics-informed statistical learning (PISL) integrates empirical data with physical knowledge to enhance the statistical performance of estimators. While PISL methods are widely used in practice, a comprehensive theoretical understanding of how informed regularization affects statistical properties is still missing. Specifically, two fundamental questions have yet to be fully addressed: (A) what is the trade-off between soft penalties and hard constraints, and (B) what is the statistical gain of incorporating physical knowledge compared to purely data-driven empirical error minimisation. In this paper, we address these questions for PISL in classes of functions whose convex hull satisfies a small-ball condition, in particular convex classes, under physical knowledge expressed as linear equations by developing appropriate complexity dependent error rates based on the small-ball method. We specialise them to linear classes of finite d
    
[^458]: 时序一致性推理模型

    Chronologically Consistent Reasoning Models

    [https://arxiv.org/abs/2510.11677](https://arxiv.org/abs/2510.11677)

    该论文训练了27个年度版本（1999-2025）的时序一致80亿参数聊天与推理模型，严格限制所有训练阶段只使用各时点之前可获得的文本以消除前瞻偏差，其推理模型虽仅用数学问题训练，却在股票收益预测中取得2.05的多空夏普比率，远超关闭推理的模型与指令微调模型。

    

    在预测日期之后写成的文本上进行训练的语言模型会受到前瞻偏差的影响，然而仅使用较早的文本进行训练又会使可用数据大幅减少。我们训练了27个年度版本（1999-2025）的时序一致的80亿参数聊天和推理模型，将预训练、指令微调和推理训练都限制在每个截止日期之前可获得的文本范围内。我们的模型在标准基准测试上优于其他时点模型，且不会泄露未来知识。在基于提示的股票收益预测任务中，我们的推理模型实现了2.05的多空夏普比率，而关闭推理功能的相同权重模型仅为0.70，指令微调模型则为-0.51——尽管其推理训练仅使用了数学问题。拥有额外一年后见之明的版本并未取得更好的成绩。这一性能相当于在不考虑时序一致性、使用全部数据训练的Llama-3.1-8B-Instruct和Qwen3-8B所达到的夏普比率的55%-66%。

    arXiv:2510.11677v3 Announce Type: replace  Abstract: Language models trained on text written after a prediction date suffer from lookahead bias, yet training only on earlier text leaves far less data. We train 27 annual vintages (1999-2025) of chronologically consistent 8-billion-parameter chat and reasoning models, restricting pretraining, instruction tuning, and reasoning training to text available before each cutoff. Our models outperform other point-in-time models on standard benchmarks and leak no future knowledge. In a prompt-based stock return prediction setting, our reasoning model achieves a long-short Sharpe ratio of 2.05, against 0.70 for the same weights with reasoning switched off and -0.51 for the instruction-tuned model, even though its reasoning training uses only math problems. A vintage with an extra year of hindsight achieves no more. This performance represents 55-66% of the Sharpe ratios achieved by chronologically inconsistent Llama-3.1-8B-Instruct and Qwen3-8B tr
    
[^459]: 面向拓扑介导早期拥塞预警的网络优化脉冲神经网络

    Network-Optimised Spiking Neural Network for Topology-Mediated Early Congestion Warning

    [https://arxiv.org/abs/2509.23516](https://arxiv.org/abs/2509.23516)

    本文提出网络优化脉冲（NOS）单元——一种面向网络遥测的有界队列状态脉冲神经单元，通过图耦合使上游队列的证据影响下游警告，从而实现拓扑介导的早期拥塞预警。

    

    当上游队列遥测数据在目标队列越过运行限制之前就包含前兆信息时，早期拥塞预警是可行的。挑战在于如何保留这些信息，并通过稀疏的事件信号及时传递警告。我们提出了网络优化脉冲单元，这是一种专为网络遥测设计的新型有界队列状态脉冲神经单元。其证据状态和恢复状态与物理数据包队列保持相互独立。每个被监控的队列关联一个NOS单元，而图耦合机制允许上游证据影响下游警告。该公式结合了仅用于训练的观测映射、有界状态动力学以及显式的警告延迟。我们给出了规范的事件重置形式和回拉形式，并为局部稳定性分析提供了独立的平滑近似。评估结合了受控数据包实验、匹配输入的ns-3仿真研究以及仅本地的评估。

    arXiv:2509.23516v5 Announce Type: replace-cross  Abstract: Early congestion warning is possible when upstream queue telemetry contains precursor information before a target queue crosses an operational limit. The challenge is to retain this information and communicate timely warnings through sparse event signalling. We introduce the Network-Optimised Spiking (NOS) unit, a new bounded queue-state spiking neural unit designed for network telemetry. Its evidence and recovery states remain distinct from the physical packet queue. One NOS unit is associated with each monitored queue, while graph coupling allows upstream evidence to influence downstream warnings. The formulation combines a training-only observation map, bounded state dynamics and explicit warning delays. We specify canonical event-reset and Pullback forms, alongside a separate smooth approximation for local stability analysis. Evaluation combines controlled packet experiments, matched-input ns-3 studies and a local-only asse
    
[^460]: 化学先验用于决定搜索位置：应对贝叶斯反应优化中的冷启动问题

    Chemical Priors for Deciding Where to Search Tackle Cold Starts in Bayesian Reaction Optimization

    [https://arxiv.org/abs/2509.08736](https://arxiv.org/abs/2509.08736)

    ChemBOSS利用化学先验构建化学意义上的子空间并结合数据驱动的伪观测，将子空间级决策与点位级优化解耦，使贝叶斯反应优化在冷启动场景下收敛速度提升2.67倍。

    

    贝叶斯优化能够加速化学反应条件的发现，然而在庞大搜索空间和稀疏初始观测的情况下，其早期效率会受到影响，形成严重的冷启动瓶颈。现有的优化方法主要关注“下一个该运行哪个实验”，往往忽略了“在化学空间中应该首先搜索哪里”。在此，我们提出ChemBOSS——一个分层框架，通过将子空间层面的决策与点位层面的优化解耦来缓解冷启动问题。领域知识指导构建具有化学意义的子空间，实验反馈则动态地对这些子空间进行优先级排序，同时数据驱动的伪观测为早期优化提供信息支持。在六个采用相同约1%历史数据子集进行初始化的反应基准测试中，ChemBOSS的收敛速度比标准贝叶斯优化快2.67倍，且始终优于各类竞争性基线方法。在一项前瞻性的湿实验室实验活动中（原文在此处截断）

    arXiv:2509.08736v3 Announce Type: replace  Abstract: Bayesian optimization accelerates the discovery of chemical reaction conditions, yet its early-stage efficiency suffers under vast search spaces with sparse initial observations, creating severe cold-start bottlenecks. Existing optimization approaches primarily focus on which experiment to run next, often overlooking where in chemical space to search first. Here, we introduce ChemBOSS, a hierarchical framework to mitigate cold starts by decoupling subspace-level decisions from point-level optimization. Domain knowledge guides the construction of chemically meaningful subspaces, which experimental feedback dynamically prioritizes, while data-driven pseudo-observations inform early-stage optimization. Across six reaction benchmarks initialized with identical $\sim$1% historical data subsets, ChemBOSS converged 2.67-fold faster than standard BO and consistently outperformed competitive baselines. In a prospective wet-laboratory campaign
    
[^461]: 机器学习中量子优势的边界：一项基于学习理论的综述

    The Boundary of Quantum Advantage in Machine Learning: A Learning-Theoretic Review

    [https://arxiv.org/abs/2507.08379](https://arxiv.org/abs/2507.08379)

    本综述综合去量子化与经典可模拟性等多方面结果，提出可行量子机器学习必须满足的“三大支柱”必要条件，从而划定了机器学习中量子优势的边界。

    

    量子机器学习（QML）如今已涵盖神经网络的量子对应形式与核方法、量子线性代数子程序，以及面向量子数据的学习协议。与此同时，一系列研究结果已经消除或削弱了许多此前提出的量子优势：推荐系统与奇异值变换的去量子化、基于李代数的贫瘠高原理论、量子卷积神经网络在标准基准上的有效经典可模拟性，以及表明可证明不存在贫瘠高原的电路往往可以被经典模拟的证据。现有的综述要么对该领域进行宽泛的概览，要么深入分析其中某一类限制条件，而本综述将这些限制条件联合起来加以应用。我们给出了实现端到端量子优势所需的三个必要条件，即可行量子机器学习的“三大支柱”：有限的样本复杂度、不会抵消算法加速效果的编码成本，以及使用无法被（原文摘要在此处被截断）

    arXiv:2507.08379v2 Announce Type: replace  Abstract: Quantum machine learning (QML) now spans quantum analogues of neural networks and kernel methods, quantum linear-algebra subroutines, and learning protocols for quantum data. Over the same period, a series of results has removed or qualified many proposed advantages: dequantisation of recommendation systems and singular value transformations, a Lie-algebraic theory of barren plateaus, the effective classical simulability of quantum convolutional neural networks on standard benchmarks, and evidence that circuits provably free of barren plateaus are often classically simulable. Existing reviews either survey the field broadly or analyse one of these constraints in depth. This review applies them jointly. We state three necessary conditions for an end-to-end advantage, the Three Pillars of Viable QML: finite sample complexity, an encoding cost that does not cancel the algorithmic speedup, and use of a quantum resource that cannot be rep
    
[^462]: 一种基于微分包含的快速算法：无需同伦即可精确求解套索（Lasso）问题

    A fast algorithm based on differential inclusions for solving the lasso problem exactly without homotopy

    [https://arxiv.org/abs/2507.05562](https://arxiv.org/abs/2507.05562)

    本文提出一种基于微分包含理论的快速精确算法，无需同伦方法即可求解套索问题，数值精度可达机器精度，且在效率与准确性上均优于现有最先进算法。

    

    我们证明了可以利用新颖的微分包含技术精确求解套索问题，而无需使用同伦方法。具体而言，我们表明微分包含理论中的一个选择原理可以将对偶套索问题简化为计算一个可积投影动力系统的轨迹。我们的分析得出了一种快速、精确的套索问题求解算法（数值上可达到机器精度），且该算法适用于计算正则化路径。此外，我们还证明，随着超参数的变化对可积投影动力系统的解进行延拓，可以得到一种严格的同伦算法。数值实验证实，我们的算法在效率和准确性方面均优于最先进的算法。我们期望我们的结果和分析能够推广应用于求解更广泛一类具有多面体约束的优化问题的精确解或近似解。

    arXiv:2507.05562v3 Announce Type: replace-cross  Abstract: We prove that the lasso problem can be solved exactly, without homotopy, using novel differential-inclusion techniques. Specifically, we show that a selection principle from the theory of differential inclusions reduces the dual lasso problem to computing the trajectory of an integrable projected dynamical system. Our analysis yields a fast, exact algorithm for the lasso problem---numerically up to machine precision---that is amenable to computing regularization paths. Moreover, we show that continuing solutions of the integrable projected dynamical system as the hyperparameter varies yields a rigorous homotopy algorithm. Numerical experiments confirm that our algorithm outperforms state-of-the-art algorithms in both efficiency and accuracy. We expect our results and analysis can be adapted to compute exact or approximate solutions to a broader class of optimization problems with polyhedral constraints.
    
[^463]: 停止基于不完整证据指责深度图神经网络中的聚合机制

    Stop Blaming Aggregation in Deep GNNs Based on Incomplete Evidence

    [https://arxiv.org/abs/2506.04653](https://arxiv.org/abs/2506.04653)

    本文指出图神经网络中的聚合机制因不完整的证据而被不公正地指责为限制网络深度的元凶，通过消融实验证明其负面影响被夸大，且使用标准深度网络技术即可成功训练深度GNN并从深度中受益。

    

    本文认为，图神经网络（GNN）中的聚合机制因限制网络深度而受到了不公正的指责，而这种指责建立在不完整的证据之上。流行的观点导致研究人员认为聚合对于深度GNN而言从根本上存在问题。然而，通过适当的消融实验重新审视相关实验证据和理论解释，我们表明聚合的负面影响被夸大了，而其益处却被忽视了。我们进一步证明，利用标准的深度网络技术，深度GNN可以被成功训练，并能从网络深度中受益。这些发现既鼓励了对深度GNN的探索，也呼吁对聚合的实际影响进行更严谨的研究。

    arXiv:2506.04653v2 Announce Type: replace  Abstract: This paper argues that aggregation mechanisms in Graph Neural Networks (GNNs) have been unfairly blamed for limiting network depth based on incomplete evidence. The prevailing narrative has led researchers to view aggregation as fundamentally problematic for deep GNNs. However, through reexamining the experimental evidence and theoretical explanations by proper ablations, we show that aggregation's negative effects have been exaggerated while its benefits have been overlooked. We further show that, with standard techniques for deep networks, deep GNNs can be trained successfully and can benefit from depth. These findings encourage both the exploration of deep GNNs and a more rigorous investigation of the actual effects of aggregation.
    
[^464]: 关于弱到强泛化与 f-散度的研究

    On Weak-to-Strong Generalization and f-Divergence

    [https://arxiv.org/abs/2506.03109](https://arxiv.org/abs/2506.03109)

    本文将弱到强泛化研究推广至 f-散度族，证明了学生与教师的风险差受其 f-散度分歧平方根的限制，从而揭示了“超越教师需要分歧而训练却惩罚分歧”这一核心张力，并刻画了可证明改进的条件。

    

    随着大语言模型逐渐接近超人能力，对强于人类专家的系统进行监督变得日益关键。弱到强泛化（W2SG）通过探究一个更强的预训练学生模型在较弱教师模型的预测上进行训练后能否超越该教师，来形式化这一对齐挑战。由于弱监督将任务信号与错误混杂在一起，损失函数的选择至关重要。鉴于固定教师概率下的交叉熵等价于前向 KL 散度最小化，我们通过更广泛的 f-散度族来研究分类任务中的 W2SG。在理论层面，我们证明了学生与教师之间绝对风险差至多以其 f-散度分歧的平方根为上界，并给出了有限样本界限。这揭示了一个核心矛盾：超越教师需要分歧，而训练却惩罚分歧。我们识别出三种可证明改进的情形。首先，

    arXiv:2506.03109v2 Announce Type: replace  Abstract: As large language models approach superhuman capabilities, supervising systems stronger than human experts becomes increasingly critical. Weak-to-strong generalization (W2SG) formalizes this alignment challenge by asking whether a stronger pretrained student, trained on a weaker teacher's predictions, can surpass that teacher. Because weak supervision mixes task signal with errors, the choice of loss is crucial. Since cross-entropy with fixed teacher probabilities is equivalent to forward Kullback--Leibler (KL) minimization, we study W2SG in classification through the broader family of $f$-divergences. Theoretically, we prove that the absolute student--teacher risk difference scales at most as the square root of their $f$-divergence disagreement, with finite-sample bounds. This reveals a central tension: surpassing the teacher requires disagreement, yet training penalizes it. We identify three regimes for provable improvement. First,
    
[^465]: 一种具有保证的通用策略包装器

    A universal policy wrapper with guarantees

    [https://arxiv.org/abs/2505.12354](https://arxiv.org/abs/2505.12354)

    提出了CALF-Wrapper方法，通过利用评论家估计在后备策略与强化学习基础策略之间进行选择，在理论上保证系统到达并维持在目标集内的同时提升控制性能。

    

    许多控制任务需要将系统驱动到预设的目标集中，并随后将其保持在该集合内。本文所考虑的设定假设存在一个可用的有效控制器，该控制器能够可证明地到达并维持目标，尽管其性能是次优的。该控制器被称为后备策略。相反，尽管最先进的强化学习（RL）算法能够发现具有出色实证性能的策略，但其核心的神经网络是通过数据驱动探索学习得到的不透明黑箱，因此无法提供任何理论机制来保证系统会到达——并保持于——预设的目标集内。本文提出了CALF-Wrapper，这是一种将后备策略与预训练的强化学习基础策略相结合的方法，并在部署过程中利用与基础策略相关联的评论家估计在两者之间进行选择。理论分析建立了（原文摘要至此被截断）

    arXiv:2505.12354v2 Announce Type: replace-cross  Abstract: Many control tasks require driving the system into a prescribed goal set and subsequently keeping it there. The considered setting assumes that a working controller is available that provably reaches and maintains the goal, albeit with suboptimal performance. This controller is referred to as the fallback policy. Conversely, although state-of-the-art reinforcement-learning (RL) algorithms can discover policies with impressive empirical performance, the neural networks at their core act as opaque black boxes learned through data-driven exploration and, as such, provide no theoretical mechanism to guarantee that the system will ever reach---and stay within---the prescribed goal set. This article presents CALF-Wrapper, a method that combines the fallback policy with a pretrained RL base policy and uses the critic estimate associated with the base policy to select between them during deployment. The theoretical analysis establishes
    
[^466]: 探索误差景观上的L2相变

    Exploring L2-Phase Transitions on Error Landscapes

    [https://arxiv.org/abs/2505.06597](https://arxiv.org/abs/2505.06597)

    本文通过将损失景观的里奇曲率与L2正则化驱动的深度学习相结合，建立了神经网络相变的统一框架，证明误差景观中的曲率变点与正则化引发的相变临界点完全一致。

    

    当神经网络（NN）受到L2正则化时，将正则化强度增加到超过某个阈值会将模型推入欠参数化区域。这种转变在单隐层神经网络中表现为一级相变，而在具有两个或更多隐层的神经网络中表现为二级相变。本文通过将损失景观的里奇曲率与正则化驱动的深度学习相结合，为此类相变建立了一个统一框架。首先，我们证明了在学习开始阶段存在一个曲率变点，它区分了不同的模型精度区域，并且与正则化驱动的相变临界点相同。其次，我们证明了对于更复杂的数据集，在模型精度之间还存在额外的相变，并且这些相变同样与误差景观中的曲率变点相同。第三，通过使用MNIST数据集研究……（摘要在此处被截断）

    arXiv:2505.06597v3 Announce Type: replace  Abstract: When neural networks (NNs) are subject to L2 regularization, increasing the regularization strength beyond a certain threshold pushes the model into an under-parameterization regime. This transition manifests as a first-order phase transition in single-hidden-layer NNs and a second-order phase transition in NNs with two or more hidden layers. This paper establishes a unified framework for such transitions by integrating the Ricci curvature of the loss landscape with regularizer-driven deep learning. First, we show that a curvature change-point separates the model-accuracy regimes in the onset of learning and that it is identical to the critical point of the phase transition driven by regularization. Second, we show that for more complex data sets additional phase transitions exist between model accuracies, and that they are again identical to curvature change points in the error landscape. Third, by studying the MNIST data set using 
    
[^467]: AI2STOW：需求不确定性下结合收益管理的端到端深度强化学习主配载规划

    AI2STOW: End-to-End Deep Reinforcement Learning for Master Stowage Planning with Revenue Management under Demand Uncertainty

    [https://arxiv.org/abs/2504.04469](https://arxiv.org/abs/2504.04469)

    提出AI2STOW，一种在需求不确定性下将收益管理与主配载规划相结合的端到端深度强化学习方法，通过学习航段价格实现竞标价格运力控制、利用掩码狄利克雷策略与精确投影保证方案构造可行，并在推理时采用逐港口搜索采样提升决策效果。

    

    全球经济和环境可持续性依赖于高效的供应链，而集装箱运输是一种环境友好的运输方式。班轮运输公司通过配载规划来提高运营效率，这是一个具有挑战性的组合优化问题，通常被分解为两个NP难子问题：主规划和箱位规划。主规划是船舶的运力规划，与收益管理密切相关。本文提出了AI2STOW，一种在需求不确定性下用于主规划的端到端深度强化学习策略。在每个港口，它通过一个带有学习到的航段价格的线性规划来预留运力（我们证明这等价于竞标价格控制），并使用掩码狄利克雷策略和精确投影来装载被接受的货物，使得每个规划方案在构造上都是可行的。基于港口的搜索在推理阶段引入采样，且仅使用每个决策时点可获得的信息。

    arXiv:2504.04469v2 Announce Type: replace-cross  Abstract: The worldwide economy and environmental sustainability depend on efficient supply chains, in which container shipping is an environmentally friendly mode of transport. Liner shipping companies improve operational efficiency through stowage planning, a challenging combinatorial problem often decomposed into two NP-hard subproblems: master and slot planning. Master planning, the capacity planning of vessels, is closely related to revenue management. This article proposes AI2STOW, an end-to-end deep reinforcement learning policy for master planning under demand uncertainty. At each port, it reserves capacity through a linear program with learned leg prices, which we show to be a bid-price control, and places the accepted cargo with a masked Dirichlet policy and an exact projection that make every plan feasible by construction. A port-wise search adds sampling at inference, using only the information available at each decision. On 
    
[^468]: 将图神经网络融入路径选择模型

    Incorporating graph neural network into route choice model

    [https://arxiv.org/abs/2503.02315](https://arxiv.org/abs/2503.02315)

    提出将图神经网络与递归logit模型相结合的新型混合模型，在提升路径选择预测精度的同时保持可解释性，并无需强假设即可放松IIA性质。

    

    路径选择模型是交通研究最重要的基础之一。传统上，基于理论的模型（如logit模型和递归logit模型）因其出色的可解释性而被广泛采用。近年来，机器学习方法因其更高的预测精度而受到关注。在本研究中，我们提出了将递归logit模型与图神经网络（GNN）相结合的新型混合模型，以同时提升预测性能和模型可解释性。据作者所知，尽管图神经网络在捕捉路网特征方面已被证明十分有效，并在其他交通研究领域得到广泛应用，但此前尚未被用于路径选择建模。我们从数学上证明，使用图神经网络不仅有利于提升预测性能，还能在不依赖强假设的情况下放松无关选择独立性（IIA）性质。

    arXiv:2503.02315v4 Announce Type: replace  Abstract: Route choice models are one of the most important foundations for transportation research. Traditionally, theory-based models have been utilized for their great interpretability, such as logit models and Recursive logit models. More recently, machine learning approaches have gained attentions for their better prediction accuracy. In this study, we propose novel hybrid models that integrate the Recursive logit model with Graph Neural Networks (GNNs) to enhance both predictive performance and model interpretability. To the authors' knowldedge, GNNs have not been utilized for route choice modeling, despite their proven effectiveness in capturing road network features and their widespread use in other transportation research areas. We mathematically show that our use of GNN is not only beneficial for enhancing the prediction performance, but also relaxing the Independence of Irrelevant Alternatives property without relying on strong assu
    
[^469]: 理解与纠正视觉语言模型中的安全感知扭曲

    Understanding and Rectifying Safety Perception Distortion in VLMs

    [https://arxiv.org/abs/2502.13095](https://arxiv.org/abs/2502.13095)

    本文揭示了VLM引入视觉模态后因模态引起的激活偏移导致系统性高估有害输入安全性的“安全感知扭曲”问题，并提出无需训练的ShiftDC方法，通过解耦和校准该激活偏移来恢复LLM骨干固有的安全对齐。

    

    近期研究表明，视觉语言模型（VLM）在整合视觉模态后变得更容易受到有害请求和越狱攻击的影响，相比其纯文本的LLM骨干表现出更大的脆弱性。为了揭示这一现象的根本原因，我们进行了深入分析并发现一个关键问题：与纯文本输入相比，多模态输入引入了一种由模态引起的、朝向“更安全”方向的激活偏移，导致VLM系统性地高估有害输入的安全性。我们将这一问题称为安全感知扭曲。为缓解这种扭曲，我们提出了激活偏移解耦与校准（ShiftDC），这是一种无需训练的方法，通过分解和校准由模态引起的激活偏移来降低其对安全性的影响。通过分离并移除其中与安全相关的分量，ShiftDC恢复了LLM骨干固有的安全对齐能力。

    arXiv:2502.13095v2 Announce Type: replace-cross  Abstract: Recent studies reveal that vision-language models (VLMs) become more susceptible to harmful requests and jailbreak attacks after integrating the vision modality, exhibiting greater vulnerability than their text-only LLM backbones. To uncover the root cause of this phenomenon, we conduct an in-depth analysis and identify a key issue: multimodal inputs introduce an modality-induced activation shift toward a "safer" direction compared to their text-only counterparts, leading VLMs to systematically overestimate the safety of harmful inputs. We refer to this issue as safety perception distortion. To mitigate such distortion, we propose Activation Shift Disentanglement and Calibration (ShiftDC), a training-free method that decomposes and calibrates the modality-induced activation shift to reduce its impact on safety. By isolating and removing the safety-relevant component, ShiftDC restores the inherent safety alignment of the LLM bac
    
[^470]: 通用编码计算：对抗性环境

    General Coded Computing: Adversarial Settings

    [https://arxiv.org/abs/2502.08058](https://arxiv.org/abs/2502.08058)

    本文提出了超越矩阵乘法等结构化任务的通用编码计算框架，并证明在对任务最少假设条件下，即使系统中存在 $\mathcal{O}(N^a)$ 台对抗性服务器，平均逼近误差仍以 $N^{\frac{6}{5}(a-1)}$ 的速率衰减。

    

    传统的编码计算框架主要针对结构化计算任务而设计，例如矩阵乘法和多项式求值。这类任务使得人们可以复用代数编码理论中的工具和技术，从而提高分布式系统在存在掉队服务器和对抗性服务器情况下的可靠性。本文为通用编码计算奠定了基础，将编码计算的适用范围扩展到能够处理广泛类别的计算任务。此外，本文特别解决了应对对抗性服务器这一具有挑战性的问题。我们证明，在所提出的方案中，对于一个拥有 $N$ 台服务器、其中 $\mathcal{O}(N^a)$（$a \in [0,1)$）台是对抗性服务器的系统，在对计算任务做最少假设的条件下，平均逼近误差在所有对抗策略下的上确界以 $N^{\frac{6}{5}(a-1)}$ 的速率衰减。此外，我们还证明，在一个通用框架内……

    arXiv:2502.08058v2 Announce Type: replace-cross  Abstract: Conventional coded computing frameworks are predominantly tailored for structured computations, such as matrix multiplication and polynomial evaluation. Such tasks allow the reuse of tools and techniques from algebraic coding theory to improve the reliability of distributed systems in the presence of stragglers and adversarial servers.   This paper lays the foundation for general coded computing, which extends the applicability of coded computing to handle a wide class of computations. In addition, it particularly addresses the challenging problem of managing adversarial servers. We demonstrate that, in the proposed scheme, for a system with $N$ servers, where $\mathcal{O}(N^a)$, $a \in [0,1)$, are adversarial, the supremum of the average approximation error over all adversarial strategies decays at a rate of $N^{\frac{6}{5}(a-1)}$, under minimal assumptions on the computing tasks. Furthermore, we show that within a general fra
    
[^471]: 基于后验方差最小化的自适应测量

    Adaptive Measurement via Posterior Variance Minimization

    [https://arxiv.org/abs/2502.06076](https://arxiv.org/abs/2502.06076)

    该论文将自适应测量建模为基于后验信念的有限时域马尔可夫决策过程，证明了单步前瞻策略可实现最小渐近后验方差，并通过连续松弛与路径梯度优化方法高效求解该组合前瞻问题。

    

    我们研究性能度量的自适应测量问题，将其建模为基于后验信念的有限时域马尔可夫决策过程。由于一般的动态规划问题难以求解，我们采用简化的高斯模型作为分析工具，并证明单步前瞻策略能够学习到目标的最优分配，并获得最小的渐近后验方差，即使测量是分批收集的情况下也成立。然而，即使是单步前瞻在计算上也极其昂贵，因为选择一批待标注的单元是一个组合优化问题。为了用基于梯度的优化方法启发式地求解前瞻策略，我们采用一种连续松弛方法，其中随机梯度估计器可以通过模拟轨迹构建。典型的得分梯度方法（“REINFORCE”）虽然无偏，但方差极大，因此我们提出并证明了在平滑目标上使用路径梯度能够有效地在有限计算预算下进行权衡。

    arXiv:2502.06076v2 Announce Type: replace  Abstract: We study adaptive measurement of a performance measure, formulating it as a finite-horizon Markov decision process over posterior beliefs. Since the general dynamic program is intractable, we use a simplified Gaussian model as an analytic workhorse and show that a one-step lookahead policy learns the optimal allocation for the target and attains the smallest asymptotic posterior variance, even when measurements are collected in batches. But even one-step lookaheads are computationally prohibitive since selecting a batch of units to label is combinatorial. To heuristically solve for lookahead policies using gradient-based optimization methods, we use a continuous relaxation where stochastic gradient estimators can be formed from simulated rollouts. The typical score gradient (``REINFORCE'') is unbiased yet suffers extreme variance, so we propose and show that pathwise gradients over a smoothed objective can effectively trade off a lit
    
[^472]: HACK：通过键值缓存压缩实现同态加速的解耦式LLM推理

    HACK: Homomorphic Acceleration via Compression of the Key-Value Cache for Disaggregated LLM Inference

    [https://arxiv.org/abs/2502.03589](https://arxiv.org/abs/2502.03589)

    该论文提出HACK，通过同态方式直接在压缩后的KV缓存上执行注意力计算，消除了反复的反量化开销，同时降低了解耦式LLM推理中的KV传输、内存占用和注意力计算成本。

    

    解耦式大语言模型（LLM）推理通过将计算密集型的预填充阶段与内存密集型的解码阶段解耦而日益流行，使得预填充阶段可以使用低端的计算型GPU，解码阶段可以使用高端的大内存GPU。这种分离在保持高吞吐量的同时降低了成本。然而，在两个阶段之间传输键值（KV）数据会带来很高的开销，对于长提示词尤其明显。此外，预填充和解码的计算时间开销是优化作业完成时间（JCT）的关键，而对于长提示词和长序列，KV数据大小可能变得难以承受。现有的KV量化方法通过以低位格式存储KV来缓解传输和内存开销，但注意力计算在每次迭代中仍然需要在反量化后的BF16 KV上进行，产生大量反复的反量化开销，且无法减少注意力计算量。我们提出同态……（原文摘要在此处截断）

    arXiv:2502.03589v2 Announce Type: replace-cross  Abstract: Disaggregated Large Language Model (LLM) inference has gained popularity by decoupling the compute-intensive prefill stage from the memory-intensive decode stage, enabling the use of low-end, compute-focused GPUs for prefill and high-end, memory-rich GPUs for decode. This separation reduces cost while maintaining high throughput. However, transmitting Key-Value (KV) data between the two stages can induce high overhead, especially for long prompts. Additionally, the computation time overhead for prefill and decode is key for optimizing Job Completion Time (JCT), and KV data size can become prohibitive for long prompts and sequences. Existing KV quantization methods alleviate transmission and memory overhead by storing KV in low-bit formats, but attention still runs on dequantized BF16 KV in every iteration, incurring substantial recurring dequantization overhead and offering no reduction in attention compute.   We propose Homomo
    
[^473]: PEACE：面向混合提示词LLM推理的抢占式高效集群调度

    PEACE: Preemptive and Efficient Cluster Scheduling for LLM Inference with Mixed Prompts

    [https://arxiv.org/abs/2409.15104](https://arxiv.org/abs/2409.15104)

    针对LLM推理中输入长度高度异构的问题，提出抢占式集群调度系统PEACE，通过抢占机制优先处理短输入请求，同时将长输入请求作业完成时间的影响降至最低。

    

    基于Transformer的大型语言模型（LLM）的规模扩展显著增加了其上下文长度，使得输入超过10万token的应用成为可能。我们对近期Azure LLM推理轨迹的分析显示，输入长度呈现高度偏斜的长尾分布，约10%的输入超过4K token。现有的集群级LLM调度策略，包括先进先出（FIFO）、基于预留和基于优先级的方法，主要针对长度低于4K的短输入请求，无法应对这种异构性，导致队头阻塞、资源利用率低下以及长输入请求饥饿等低效问题。我们提出PEACE，一个面向LLM推理的抢占式高效集群调度系统，旨在提升短输入请求的性能，同时将对长输入请求作业完成时间（JCT）的影响降至最低。PEACE引入了以下……

    arXiv:2409.15104v3 Announce Type: replace-cross  Abstract: The scaling of transformer-based Large Language Models (LLMs) has significantly expanded their context lengths, enabling applications where inputs exceed 100K tokens. Our analysis of a recent Azure LLM inference trace reveals a highly skewed long-tail distribution of input lengths, with approximately 10% of inputs longer than 4K tokens. Existing cluster-level LLM scheduling strategies, including First-In-First-Out (FIFO), reservation-based, and priority-based approaches, primarily target short-input requests with lengths below 4K and fail to address this heterogeneity, leading to inefficiencies such as head-of-line blocking, resource underutilization, and starvation of long-input requests. We propose PEACE, a PreEmptive And efficient Cluster schEduling system for LLM inference, to improve the performance of short-input requests with minimal impact on the Job Completion Time (JCT) of long-input requests. PEACE introduces the fol
    
[^474]: FastDC：面向免解压与注意力加速的大语言模型推理的快速KV维度压缩

    FastDC: Fast KV Dimensionality Compression for Decompression-Free and Attention-Accelerated LLM Inference

    [https://arxiv.org/abs/2408.04107](https://arxiv.org/abs/2408.04107)

    FastDC是首个面向RoPE的大语言模型免解压KV维度压缩系统，通过发现并离线预计算模型级共享的奇异值分解旋转矩阵，直接在压缩后的Q和K上计算注意力，在无需额外训练的情况下加速推理。

    

    云服务中大语言模型（LLM）的长序列推理受到键值缓存约束、KV通信开销和注意力开销的瓶颈制约。我们提出了FastDC，这是首个面向采用旋转位置编码的大语言模型的免解压KV维度压缩系统，它对查询和键进行压缩，并直接在压缩后的Q和K上计算注意力以实现加速，且无需额外训练。我们证明，经过RoPE处理后的Q和K存在一个来自奇异值分解的公共旋转矩阵R。该矩阵是模型特定的，并由所有token共享，这一结论在六个模型、八个数据集和四个留出工作负载上得到验证，因此可以从Q和K离线预计算。FastDC进一步在各注意力头和各层之间应用精度约束的自适应压缩，并增强注意力内核以平衡自适应压缩带来的不均匀工作负载。实验表明，与……

    arXiv:2408.04107v4 Announce Type: replace  Abstract: Long-sequence inference for Large Language Models (LLMs) in cloud serving is bottlenecked by Key-Value (KV) cache constraints, KV communication overhead, and attention overhead. We propose FastDC, the first decompression-free KV dimensionality compression system for LLMs with Rotary Positional Embedding (RoPE) that compresses Query (Q) and Key (K) and computes attention directly on compressed $Q$ and $K$ for acceleration without additional training. We show that a common rotation matrix $R$ from singular value decomposition exists for $Q$ and $K$ after RoPE. It is model-specific and shared by all tokens, validated on six models, eight datasets, and four held-out workloads, so it can be precomputed offline from $Q$ and $K$. FastDC further applies accuracy-constrained adaptive compression across heads and layers, and enhances the attention kernel to balance uneven workloads from adaptive compression. Experiments show that, compared to 
    
[^475]: 线性二次系统控制的任意时刻遗憾保证算法

    Any-Time Regret-Guaranteed Algorithm for Control of Linear Quadratic Systems

    [https://arxiv.org/abs/2406.07746](https://arxiv.org/abs/2406.07746)

    本文提出了一种计算高效的线性二次系统控制算法，实现了 O(√t) 阶的任意时刻遗憾保证，其遗憾界明确依赖于系统维度和离散代数 Riccati 方程的解，并通过输入扰动和驻留时间机制在保证闭环稳定性的同时优化遗憾性能。

    

    我们提出了一种计算高效的算法，该算法实现了阶数为 $O(\sqrt{t})$ 的任意时刻遗憾保证，并且明确给出了对系统维度以及离散代数 Riccati 方程（DARE）解的依赖关系。我们的方法建立在 Cohen 等人（2019）基于半定规划（SDP）的框架之上，通过调节正则化参数并利用足够精确的初始估计来构建用于控制设计的置信椭球，同时结合一个输入扰动机制来确保任意时刻的性能。我们开发了两种算法变体。第一种强制执行强序列稳定性，要求每个策略都是镇定的且相继策略之间保持接近，这导致了次优的遗憾缩放性能。第二种是一个连续参数化的算法族，它要求每个策略都是镇定的，但不限制相继策略之间的距离；闭环稳定性则通过驻留时间机制来保持。

    arXiv:2406.07746v5 Announce Type: replace-cross  Abstract: We propose a computationally efficient algorithm that achieves anytime regret of order $O(\sqrt{t})$, with explicit dependence on the system dimensions and on the solution of the discrete algebraic Riccati equation (DARE). Our approach builds on the SDP-based framework of Cohen et al. (2019), using tuned regularization and a sufficiently accurate initial estimate to construct confidence ellipsoids for control design, together with an input-perturbation mechanism that ensures anytime performance. We develop two variants. The first enforces strong sequential stability, requiring each policy to be stabilizing and successive policies to remain close, which results in suboptimal regret scaling. The second is a continuously parameterized family of algorithms that requires each policy to be stabilizing but imposes no restriction on the distance between successive policies; closed-loop stability is instead preserved through a dwell-tim
    
[^476]: 学习在内容审核中推迟：人工智能与人类协同作用

    Learning to Defer in Content Moderation: The Human-AI Interplay

    [https://arxiv.org/abs/2402.12237](https://arxiv.org/abs/2402.12237)

    本文提出了一个模型，捕捉内容审核中人工智能的相互作用。

    

    成功的在线平台内容审核依赖于人工智能协同方法。本文介绍了一个模型，捕捉内容审核中人工智能的相互作用。算法观察到即将发布的帖子的背景信息，做出分类和准入决策，并安排帖子进行人工审核。

    arXiv:2402.12237v1 Announce Type: cross  Abstract: Successful content moderation in online platforms relies on a human-AI collaboration approach. A typical heuristic estimates the expected harmfulness of a post and uses fixed thresholds to decide whether to remove it and whether to send it for human review. This disregards the prediction uncertainty, the time-varying element of human review capacity and post arrivals, and the selective sampling in the dataset (humans only review posts filtered by the admission algorithm).   In this paper, we introduce a model to capture the human-AI interplay in content moderation. The algorithm observes contextual information for incoming posts, makes classification and admission decisions, and schedules posts for human review. Only admitted posts receive human reviews on their harmfulness. These reviews help educate the machine-learning algorithms but are delayed due to congestion in the human review system. The classical learning-theoretic way to ca
    
[^477]: 逐路径Lasso的量子算法

    Quantum Algorithms for the Pathwise Lasso

    [https://arxiv.org/abs/2312.14141](https://arxiv.org/abs/2312.14141)

    该论文提出了基于经典LARS逐路径算法的新型量子Lasso回归算法，利用量子最小值查找子程序，在保持完整正则化路径输出的同时，在特征数量和观测数量上实现了平方级加速。

    

    我们提出了一种新颖的量子高维线性回归算法，该算法基于经典的LARS（最小角回归）逐路径算法并带有 $\ell_1$ 惩罚项。与现有的经典Lasso算法类似，我们的量子算法能够随着惩罚项的变化提供完整的正则化路径，但在特定条件下每次迭代的运行速度可实现平方级（二次）加速。通过使用Dürr和Hoyer（arXiv'96）提出的简单量子最小值查找子程序来获取每次迭代中的加入时间，可以在特征数量 $d$ 上实现平方级加速。随后，我们进一步改进了这一简单的量子算法，通过使用Chen和de Wolf（ICALP'23）提出的近似量子最小值查找子程序，在特征数量 $d$ 和观测数量 $n$ 上均获得了平方级加速。为此，我们近似计算了该近似量子最小值查找子程序所需搜索的加入时间……

    arXiv:2312.14141v4 Announce Type: replace-cross  Abstract: We present a novel quantum high-dimensional linear regression algorithm with an $\ell_1$-penalty based on the classical LARS (Least Angle Regression) pathwise algorithm. Similarly to available classical algorithms for Lasso, our quantum algorithm provides the full regularisation path as the penalty term varies, but quadratically faster per iteration under specific conditions. A quadratic speedup on the number of features $d$ is possible by using the simple quantum minimum-finding subroutine from D\"urr and Hoyer (arXiv'96) in order to obtain the joining time at each iteration. We then improve upon this simple quantum algorithm and obtain a quadratic speedup both in the number of features $d$ and the number of observations $n$ by using the approximate quantum minimum-finding subroutine from Chen and de Wolf (ICALP'23). In order to do so, we approximately compute the joining times to be searched over by the approximate quantum mi
    
[^478]: 论哥德尔数计算的复杂性

    On the Complexity of Computing G\"odel Numbers

    [https://arxiv.org/abs/2302.04213](https://arxiv.org/abs/2302.04213)

    本文对“为生成给定可计算序列的程序计算哥德尔数”这一不可计算问题进行了Weihrauch复杂性分类，并揭示了其与逆向数学中Kirby-Paris层级的归纳原理和有界性原理之间的对应关系。

    

    给定一个可计算的自然数序列，寻找一个生成该序列的程序的哥德尔数是一项自然的任务。显而易见，这个问题既不连续也不可计算。在算法学习理论中，这一问题已从多个角度得到充分研究，其中一个被研究的问题是：对于哪些序列，该问题至少是极限可学习的。本文我们在所有可计算序列上研究该问题，并对其Weihrauch复杂性进行分类。为此，我们可以利用学习理论中已知的融合技术等多种方法。作为分类的基准，我们使用自然数上的封闭选择问题和紧选择问题及其跳跃，并论证这些问题对应于逆向数学中Kirby-Paris层级里的归纳原理和有界性原理。我们提供了拓扑学的以及可计算性理论方面的……

    arXiv:2302.04213v2 Announce Type: replace-cross  Abstract: Given a computable sequence of natural numbers, it is a natural task to find a G\"odel number of a program that generates this sequence. It is easy to see that this problem is neither continuous nor computable. In algorithmic learning theory this problem is well studied from several perspectives and one question studied there is for which sequences this problem is at least learnable in the limit. Here we study the problem on all computable sequences and we classify the Weihrauch complexity of it. For this purpose we can, among other methods, utilize the amalgamation technique known from learning theory. As a benchmark for the classification we use closed and compact choice problems and their jumps on natural numbers, and we argue that these problems correspond to induction and boundedness principles, as they are known from the Kirby-Paris hierarchy in reverse mathematics. We provide a topological as well as a computability-theo
    
[^479]: 可能大致正确联邦学习

    Probably Approximately Correct Federated Learning. (arXiv:2304.04641v2 [cs.LG] UPDATED)

    [http://arxiv.org/abs/2304.04641](http://arxiv.org/abs/2304.04641)

    本文提出了FedPAC框架，利用PAC学习理论推导出一个解析解，可以保证FL之间隐私、效用和效率的最佳权衡。

    

    联邦学习是一种新的分布式学习范例，其主要支柱为隐私、效用和效率。现有研究表明，同时实现无穷小隐私泄露、效用损失和效率是不可能的。因此，在设计联邦学习算法时，如何找到最佳权衡解决方案是关键考虑因素。一种常见的方法是将权衡问题视为多目标优化问题，即目标是在约束隐私泄露不超过预定值的情况下最小化效用损失和效率降低。然而，现有的多目标优化框架非常耗时，并且不能保证帕累托前沿的存在性，这激励我们寻求一种方法，将多目标问题转化为单目标问题，因为它更高效、更容易被解决。为此，本文提出了FedPAC，这是一个统一的框架，利用PAC学习理论推导出一个解析解，可以保证FL之间隐私、效用和效率的最佳权衡。具体而言，我们首先将FL问题公式化为一个二分类任务，然后设计一个自适应FL算法，动态调整每个客户端的采样比率，以平衡全局和本地的隐私-效用权衡，最后证明FedPAC可以在温和的假设下高概率地实现最优的隐私-效用权衡。基准数据集上的大量实验证明了我们提出的FedPAC框架的功效和效率。

    Federated learning (FL) is a new distributed learning paradigm, with privacy, utility, and efficiency as its primary pillars. Existing research indicates that it is unlikely to simultaneously attain infinitesimal privacy leakage, utility loss, and efficiency. Therefore, how to find an optimal trade-off solution is the key consideration when designing the FL algorithm. One common way is to cast the trade-off problem as a multi-objective optimization problem, i.e., the goal is to minimize the utility loss and efficiency reduction while constraining the privacy leakage not exceeding a predefined value. However, existing multi-objective optimization frameworks are very time-consuming, and do not guarantee the existence of the Pareto frontier, this motivates us to seek a solution to transform the multi-objective problem into a single-objective problem because it is more efficient and easier to be solved. To this end, in this paper, we propose FedPAC, a unified framework that leverages PAC l
    
[^480]: 基于树模型的机器学习方法预测蜜蜂生产量

    A Machine Learning Approach to Forecasting Honey Production with Tree-Based Methods. (arXiv:2304.01215v1 [cs.LG])

    [http://arxiv.org/abs/2304.01215](http://arxiv.org/abs/2304.01215)

    该论文使用树模型方法预测意大利蜂箱的蜜蜂生产量变化，帮助蜜蜂养殖者评估风险，保护蜜蜂活动。

    

    蜜蜂养殖业在过去几年中经历了可观的生产变化，这是由于逐渐恶化的气候条件造成的。这些现象可能会对蜜蜂活动不利。我们使用树模型方法区分蜜蜂生产量的影响因素，并预测意大利蜂箱的蜜蜂生产量变化，意大利是欧洲最大的蜂蜜生产国之一。该数据库包含了从2019年到2022年收集的数百个蜂箱的数据，采用了先进的精度蜜蜂养殖技术。我们训练和解释机器学习模型，使其具有指导性而不仅仅是预测性。与标准线性技术相比，树模型方法具有更高的预测性能，可以更好地保护蜜蜂活动并评估风险管理中蜜蜂养殖者的潜在损失。

    The beekeeping sector has undergone considerable production variations over the past years due to adverse weather conditions, occurring more frequently as climate change progresses. These phenomena can be high-impact and cause the environment to be unfavorable to the bees' activity. We disentangle the honey production drivers with tree-based methods and predict honey production variations for hives in Italy, one of the largest honey producers in Europe. The database covers hundreds of beehive data from 2019-2022 gathered with advanced precision beekeeping techniques. We train and interpret the machine learning models making them prescriptive other than just predictive. Superior predictive performances of tree-based methods compared to standard linear techniques allow for better protection of bees' activity and assess potential losses for beekeepers for risk management.
    

