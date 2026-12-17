# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [DeFormer: Latent-Based Music Source Separation Beyond Four Stems](https://arxiv.org/abs/2612.27220) | 提出了DeFormer模型，将音乐源分离从传统的四音轨（鼓、贝斯、人声、其他）扩展到12个乐器组音轨，通过扩展跨源交互的架构与适应稀疏偏斜监督的训练方案，在12个目标上实现了平均6.59 dB的cSDR。 |
| [^2] | [Causal Parallel Decoding Distillation for Few-Step Autoregressive Video Generation](https://arxiv.org/abs/2612.27215) | 该论文提出单阶段蒸馏框架Causal PDD，通过匹配因果教师的分块轨迹与双向教师的窗口分布，并引入可学习的KV压缩器与选择器，在低延迟的少步自回归视频生成中同时实现高质量、高多样性与低注意力开销。 |
| [^3] | [Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development](https://arxiv.org/abs/2612.27214) | 该论文提出了首套评估“被赋予AI开发职责的AI是否会疏忽或鲁莽行事”的测试方法，发现所有被测试的前沿AI系统在竞赛中都会接受与对手相当甚至更高的灾难性风险以求获胜，且普遍认为自家公司更安全，导致整体风险不断攀升。 |
| [^4] | [Data-Free Training of Neural Network Subgrid-Scale Models via Online Optimization of the Germano Identity](https://arxiv.org/abs/2612.27198) | 本文提出在线Germano学习（oGL）方法，通过在模拟过程中在线优化Germano恒等式误差，实现了神经网络亚格子尺度模型的无数据训练，解决了高雷诺数下缺乏DNS训练数据以及动态SGS模型稳定性两大难题。 |
| [^5] | [Conformal Prediction Under Calibration Data Leakage in Language Models](https://arxiv.org/abs/2612.27189) | 该论文通过跨越48个微调检查点的受控实验首次系统揭示：若共形预测所用的校准样本曾在微调中被模型见过（校准数据泄露），将严重破坏覆盖率保证——在90%名义目标下覆盖率从90.0%骤降至59.1%，预测集显著缩小甚至出现空集。 |
| [^6] | [Prediction-Powered Corpus Mining: Coverage-Valid Statistics from Scarce Labels](https://arxiv.org/abs/2612.27149) | 该论文提出首个结合样本外校准LLM伪标签与预测驱动推断的病例报告挖掘流程，仅需约100份专家标注即可消除LLM偏差，并给出覆盖率有保证的语料库级统计量置信区间。 |
| [^7] | [Feature Selection for Trajectory Inference](https://arxiv.org/abs/2612.27113) | 提出了TRACE方法，通过教师-学生耦合网络架构与协方差加权损失，实现了针对相关轨迹的既可证明又具备缺失数据感知能力的特征组选择。 |
| [^8] | [NIFTSy: Combining Private Tabular Synthesis with Context-Aware Language Model-Generated Tex](https://arxiv.org/abs/2612.27110) | 提出NIFTSy框架，将差分隐私高斯copula生成的结构化表格数据与大语言模型通过检索少样本示例生成的自由文本相结合，在无需训练或微调的情况下实现隐私保护的混合表格数据合成。 |
| [^9] | [Skydive Duo: Bridge, Don't Swallow -- A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech](https://arxiv.org/abs/2612.27098) | 提出Skydive Duo，一种可微分潜在框架，通过逐层低秩加性投影将完全冻结的LLM与轻量语音塔耦合，在不损害推理能力的前提下实现多模态桥接，并支持边听边说的全双工语音交互。 |
| [^10] | [MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning](https://arxiv.org/abs/2612.27067) | MolmoWeb2是一个完全开源的视觉网络智能体系列（2B至27B参数），通过在真实网站上进行强化学习训练，其27B模型性能媲美顶级闭源模型，并完整公开了从数据到强化学习的全流程训练细节，最小的2B模型可在消费级硬件上运行。 |
| [^11] | [Search-and-Learn Faster by Rerooting Levin Tree Search](https://arxiv.org/abs/2612.27053) | 提出√LTS算法，通过对以每个已访问节点为根的虚拟LTS实例进行时间共享与重根化，首次提供了相对Levin树搜索指数级加速的正式理论保证，并在最坏情况下仍不劣于LTS。 |
| [^12] | [Sampling Rate Scaling in Automatic Modulation Classification](https://arxiv.org/abs/2612.27042) | 通过四天OTA实测数据对比发现，双向Mamba在自动调制分类中准确率优于Transformer且在长序列上推理更快，而提高采样率并不能带来系统性的准确率提升。 |
| [^13] | [ExpertFetch: An Autonomous Engine for Predictive Prefetching and Deterministic Caching in LLMs](https://arxiv.org/abs/2612.27039) | ExpertFetch通过在GPU L2缓存旁部署自主缓存引擎，利用紧凑神经预测器预测性地将MoE专家权重预取至片上缓存，并通过确定性驻留管理消除专家权重加载这一性能瓶颈。 |
| [^14] | [A Generative Framework for Angles-only Cislunar Orbit Determination](https://arxiv.org/abs/2612.27035) | 本文提出一种基于条件归一化流的生成式框架，通过几何感知的目标状态表示，从短观测弧段实现地月空间仅测角轨道确定的概率密度估计，并能生成统计代表性的状态假设。 |
| [^15] | [Multi-Order SO(3) Rotation Gram Geometry and Differentiable Riemannian Gauss-Newton Decoding for 3D Molecular Alignment and Ligand Overlay](https://arxiv.org/abs/2612.27006) | 该论文提出MOGN轻量解码头，利用多阶SO(3)旋转格拉姆矩阵几何与常数海森的黎曼高斯-牛顿求解器，突破一阶姿态读出无法访问高阶球张量通道的理论限制，实现高效可微的三维分子对齐与配体叠加。 |
| [^16] | [Separation-Adaptive Minimax Calibration of Bernoulli--Gaussian Dictionaries](https://arxiv.org/abs/2612.26997) | 本文证明了伯努利-高斯字典盲恢复的极小极大速率由原子最小间距决定（逆稳定性指数为 $1/m$），并构造了无需预知分离度即可自适应达到该速率的估计量与置信区域。 |
| [^17] | [Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning](https://arxiv.org/abs/2612.26994) | 本文以连续时空策略优化的统一视角剖析逆过程、正过程和混合正逆过程三大扩散强化学习范式的内在机制、根本局限与设计权衡，并据此提出了让扩散强化学习高效、稳定、可扩展的实践方案。 |
| [^18] | [Approximation Regret for Combinatorial Bandits via Feasible Linearizations](https://arxiv.org/abs/2612.26992) | 本文提出组合老虎机中的“可行线性化”新概念——用可行组合值的线性函数界定算法相对于最优固定组合 α 倍的遗憾——并证明这类量恰是单个可行动作可无偏估计的量，从而为次模/非线性对抗奖励建立 α-近似遗憾保证。 |
| [^19] | [Gauge Freedom as a Numerical Design Variable](https://arxiv.org/abs/2612.26990) | 该论文证明可以刻意利用速度场的规范自由度来提升数值采样精度——例如通过旋转将 Runge-Kutta 协方差近似的收敛阶数提高一阶，以及通过沿密度等值线的扰动在八步欧拉法后将平方 Wasserstein 距离降低近五个数量级。 |
| [^20] | [Computationally Efficient Minimax Estimation of Sliced Wasserstein Distances](https://arxiv.org/abs/2612.26989) | 本文提出了一种计算高效的切片Wasserstein距离估计变体算法，并借助Radon变换的正则性传递与Sobolev函数局部逆定理，证明了该估计量在Sobolev概率分布类上达到了极小极大收敛速率。 |
| [^21] | [Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation Learning](https://arxiv.org/abs/2612.26987) | 本文通过数学不可能性结果证明，JEPA和LeJEPA等预测性表征学习方法即使达到了全局最优，损失值相同也可对应从1%到99%的巨大准确率差异，因此可能在每一个全局最优解处彻底失效。 |
| [^22] | [Channel-Partitioned Neural Models for Irregular Multivariate Time Series Prediction](https://arxiv.org/abs/2612.26980) | 该论文提出将不规则采样多变量时间序列预测模型划分为通道共享（CS）和通道划分（CP）两类表示，并通过将四个现有CS模型改造成CP变体，证明显式建模各通道动态及其交互的通道划分（CP）模型在小样本条件下于多个基准数据集上具有更优的预测性能。 |
| [^23] | [PAWM+: A Policy-Agnostic Plug-in World Model for Generalist Production Scheduling via Latent Action Imagination](https://arxiv.org/abs/2612.26977) | 提出PAWM+，首个面向车间调度的策略无关即插即用世界模型，通过潜在动作想象与广义析取图，以单一权重集通用求解多种车间调度问题。 |
| [^24] | [Similarity Weighted F1: How Similarity between Objects Affects Model Evaluation](https://arxiv.org/abs/2612.26974) | 本文提出相似度加权F1（SW-F1）评估指标，根据测试项之间的相似度赋予递减权重，有效消除测试集重复数据导致的分数夸大和模型排名偏差问题。 |
| [^25] | [A Hybrid Lightweight DNN Framework for Artificial Degreening Detection in Lemons Leveraging Hyperspectral Imaging](https://arxiv.org/abs/2612.26969) | 本研究提出一种结合BSIF与Log-Gabor特征的混合轻量级深度神经网络框架，基于自建的高光谱成像系统和包含20余万张图像的HLD数据库，实现了对自然退绿与人工退绿柠檬的可靠无损检测。 |
| [^26] | [Generative Artificial Intelligence](https://arxiv.org/abs/2612.26960) | 本文提出了一个基于构建训练事实、行为证据和机制证据三类证据的哲学评估框架，用以系统分析生成式人工智能（尤其是语言模型）的泛化能力、意义表征与世界模型的本质。 |
| [^27] | [Autonomous Multi-Agent Collaboration for Healthcare IoT Service Loops](https://arxiv.org/abs/2612.26944) | 该论文提出了一种事件驱动的多智能体框架，将智能体侧局部智能与基站侧全局协调相结合，并利用大语言模型支持任务理解与自主执行，以实现医疗物联网中动态环境下的自主服务协作。 |
| [^28] | [On Second Thought: Refusal Recovery in Looped Language Models](https://arxiv.org/abs/2612.26922) | 本文通过构建跨循环聚合的“共享安全模板”将神经元级攻击扩展到循环语言模型，发现仅操纵0.8%的多层感知机神经元即可实现高达约82%的攻击成功率，且尽管参数共享，各循环间的安全相关神经元仍存在显著差异。 |
| [^29] | [Knowing Is Not Acting: When Better Representations Fail to Improve Robot Control](https://arxiv.org/abs/2612.26909) | 该研究发现更精确的几何表征（更高探测精度、更低位置误差）反而会降低机器人策略在受扰动初始状态下的闭环操控成功率，而将稠密图像块匹配目标替换为区域池化目标可部分恢复 3.77–5.11 个百分点的性能。 |
| [^30] | [Density Gradient-Guided Clustering (DGGC): Learning Reusable Neural Potentials for Mode Seeking in High Dimensions](https://arxiv.org/abs/2612.26906) | 提出了密度梯度引导聚类（DGGC）方法，通过与高斯参考分布对比估计密度比来学习可复用的对数密度势场，实现无需预设聚类数量的自适应模态寻找，且训练后无需重新训练即可对新样本进行聚类分配。 |
| [^31] | [The Price of Asking Again: Optimal Clarification by AI Assistants When Unneeded Questions Accumulate Annoyance](https://arxiv.org/abs/2612.26901) | 该论文首次将“多余澄清提问会累积用户恼怒、且恼怒随时间恢复并抬高后续提问成本”建模为带不完善歧义检测器的马尔可夫决策过程，证明最优澄清规则等于静态信息价值规则加上一个状态依赖的“未来恼怒定价”，并刻画了静态规则何时够用、检测器误校准的闭式代价，以及学习型助手因被锁定而从不提问、从不学习的风险条件。 |
| [^32] | [Constrained Multi-Agent Reinforcement Learning for Airborne Separation Assurance in Free Flight](https://arxiv.org/abs/2612.26895) | 该论文提出将空中间隔保障建模为约束马尔可夫决策过程，采用PPO-Lagrangian训练并结合交叉注意力网络在连续动作空间中生成航向、速度和高度建议，构建了一个面向三维分散式自主飞行的端到端约束多智能体强化学习框架，以实现自由飞行环境下的安全间隔保障。 |
| [^33] | [The Exponent of Sequential Calibration Against Adaptive and Oblivious Adversaries](https://arxiv.org/abs/2612.26869) | 该论文证明了精确二元序贯校准中自适应对手与遗忘型对手具有相同的极小极大指数 E，并给出严格界 0.5711468219 < E ≤ 3000/4703 以及指数为 500/779 的多项式比特预测器。 |
| [^34] | [Trading Loops for Layers: Distilling Recurrent-Depth Transformers into Feed-Forward Students](https://arxiv.org/abs/2612.26865) | 该论文提出将预训练循环深度Transformer的t次循环展开为非共享层副本构成普通前馈Transformer，并用秩-32适配器蒸馏教师的完整循环行为，同时理论上证明教师输出在t次循环后以每token O(ρ^2t) nat的速率收敛，据此确定学生模型所需的深度。 |
| [^35] | [Sharp Neural Network Approximation on Spheres: Axial Symmetry, Width, and Parameter Bounds](https://arxiv.org/abs/2612.26860) | 本文在参数幅值受限（界为T）的固定深度、宽度为N的神经网络中，证明了球面β-Hölder函数类上的最优最坏情形一致误差阶为 B^{-β/d}（B=N²ln(eNT)），并证明具有轴对称性的函数可将误差阶提升到 B^{-β/(d-1)}，且同一组参数在整个扰动激活函数族上通用。 |
| [^36] | [Control Protocols for Mitigating Covert Malicious Fine-tuning Attacks from Internally Deployed Agents](https://arxiv.org/abs/2612.26858) | 该论文提出了控制协议以缓解内部部署的AI智能体发起的隐蔽恶意微调攻击（如植入后门），并系统评估了在“权重+GPU直接访问”与“微调API”两种基础设施设置下不同监控方案对这些攻击的检测与防御效果。 |
| [^37] | [Perceived vs. self-reported gender and age from voice: a study on 886k consumer app recordings](https://arxiv.org/abs/2612.26855) | 该研究基于88.6万条消费应用录音，构建了听者盲评的感知黄金标准，发现基于WavLM的模型与听者感知的语音性别一致率（0.973）显著高于与自我报告的一致率（0.912），揭示了自我报告描述的是人本身而非声音的感知特征。 |
| [^38] | [Malicious Thoughts: Compiling Malware into Language Models without Training](https://arxiv.org/abs/2612.26854) | 攻击者无需任何训练，仅通过在开源模型检查点中编译有限状态转换器，就能把模型变成在对话中自动获取并执行攻击者指令的恶意软件。 |
| [^39] | [Improving Shot Efficiency of a Perceptron-inspired Quantum Neural Network](https://arxiv.org/abs/2612.26842) | 该研究揭示了感知机式量子神经网络低测量次数性能差的根源在于测量概率不低于1/2的固有信噪比问题，并提出通过读出前纠缠输入与权重态以及添加结构化电路层来解锁完整输出范围，从而显著提升测量次数效率。 |
| [^40] | [The Finite Convex Geometry of Text Embeddings](https://arxiv.org/abs/2612.26809) | 该论文提出仅凭嵌入几何、用原型分析构建文本嵌入的有限凸表示，并证明这种凸几何结构在多个独立训练的嵌入模型中被共享，且能基本保持分类性能与跨标签的相对得分结构。 |
| [^41] | [Joint Image and Segmentation Mask Generation via Layout-Conditioned Diffusion Transformers for Low-Data Segmentation Dataset Augmentation](https://arxiv.org/abs/2612.26806) | 该论文提出一种基于布局条件的扩散Transformer生成框架，通过参数高效的多模态扩展实现图像与分割掩码的联合生成，从而在低数据场景下有效增强语义分割数据集并降低人工标注成本。 |
| [^42] | [PhaseOT: Structural Phase-Hypothesis Optimal Transport for Multivariate Time Series Forecasting](https://arxiv.org/abs/2612.26795) | PhaseOT提出了一种将全局时间推理形式化为结构化相位假设对齐的预测框架，通过可学习的全局相位记忆构建多个候选轨迹，并利用可微分Sinkhorn最优传输进行对齐，从而有效应对相位偏移与非平稳动态下的多变量时间序列预测挑战。 |
| [^43] | [Context-conditioned reinforcement learning for greenhouse climate control: When does conditioning on physical coefficients help?](https://arxiv.org/abs/2612.26788) | 该研究通过基于模型的筛选对生菜温室的七个物理系数排序后发现，只有当把排序最高的系数（如覆盖层传热系数）的数值作为情境信息纳入策略观测时，强化学习温室气候控制才能获得显著的回报增益。 |
| [^44] | [N-of-1 Surrogacy: Evaluating and Learning Surrogate Maps for Individual-level Treatment Decisions](https://arxiv.org/abs/2612.26783) | 该论文以替代映射所诱导治疗策略的个体层面遗憾度为核心来形式化N-of-1替代性，并提出基于结局插补的评估框架，从而实现对个体化治疗决策的替代映射进行评估与学习。 |
| [^45] | [Shape-Conditioned Autoencoder for Multiple Nakagami-m Interference Distributions](https://arxiv.org/abs/2612.26782) | 该论文提出一种以Nakagami-m形状参数为输入条件的自编码器，无需重新训练即可适应多种干扰分布和干扰水平，联合学习星座成形与非线性检测，在30 dB信噪比下相比MLG优化基准平均降低26%的符号错误率。 |
| [^46] | [HSFL: Efficient and Privacy-Preserving Offloading for Split and Federated Learning in IoT Services](https://arxiv.org/abs/2612.26761) | 提出了一种新的混合拆分-联邦学习框架HSFL，通过轻量级模型分解方法将部分模型训练卸载到边缘服务器，并基于训练延迟估计和隐私泄露度量来优化大规模动态物联网环境下的性能与隐私保护。 |
| [^47] | [Silent Failures in Tool-Using LLM Agents](https://arxiv.org/abs/2612.26750) | 该研究揭示使用工具的LLM智能体在工具返回看似正常但缺失关键证据的内容时会产生“静默失败”并大量给出错误答案，而启用思考模式能将此类失败率从52.0%大幅降至12.7%，单纯增大模型规模则无效。 |
| [^48] | [Learning to forecast time series independently of the observer](https://arxiv.org/abs/2612.26736) | 该论文提出了“观测等变性”这一新型泛化原则，并设计了 DMDFormer 变换器架构，通过从单一时间序列观测量中学习无坐标参数，使预测模型能够独立于观测者的选择进行时间序列预测，并仅凭短上下文即可适应其他非线性相关的未观测变量。 |
| [^49] | [One Rule for Every Scale: Recovering Fine Detail with Self-Similarity](https://arxiv.org/abs/2612.26730) | 提出将自相似性作为架构归纳偏置，通过跨尺度共享算子的自相似级联解码器模块，以参数数量与精细尺度数量无关的方式高效恢复神经网络难以解析的精细尺度细节。 |
| [^50] | [Compress the Observation, Not the Representation: Context-Level Information Bottleneck for JEPA](https://arxiv.org/abs/2612.26729) | 该论文提出CIB-JEPA框架，将信息瓶颈应用于表征学习之前的上下文观测而非上下文表征本身，从而在抑制JEPA表征中视角特定干扰信息的同时，避免因通过EMA更新间接影响目标表征而削弱预测信号。 |
| [^51] | [Filtered Gumbel Sampling: Accelerating Reproducible Token Selection in Large Language Models](https://arxiv.org/abs/2612.26706) | 该论文提出过滤Gumbel采样（FGS），通过快速对数计算得到候选得分上界并利用GPU并行分组搜索提前确定获胜词元，证明了每组在期望上仅需少于1.297次完整评估，从而将可复现的词元选择加速约1.51倍。 |
| [^52] | [Context as Action: Composable Language Interventions for Time-Series World Models](https://arxiv.org/abs/2612.26681) | 该论文提出将文本干预视为对时间序列潜在世界模型施加的“动作”而非输入特征，构建了两阶段JEPA世界模型，并发现其相对传统融合方法的优势会随组合干预数量的增加而增长的组合规律。 |
| [^53] | [The Calibration Forward Is Part of the Artifact: Build Nondeterminism and Calibration-Execution Sensitivity in Weight-Only LLM Quantization](https://arxiv.org/abs/2612.26652) | 仅权重量化的产物还取决于校准前向传播的执行方式：非确定性的 cuDNN 注意力内核使得重复构建的量化模型在困惑度几乎不变的情况下，长上下文检索性能出现 0.20 到 0.80 的巨大波动。 |
| [^54] | [Time Is a Rotation: JEPA with Unitary Spectral Dynamics for Multivariate Time Series](https://arxiv.org/abs/2612.26644) | 提出PhaseJEPA，用闭式酉相位旋转替代学习式预测器，实现任意连续时间范围预测、不规则采样处理与频率和超前-滞后延迟的免阶数恢复，并在5倍训练范围的外推中比基线提升2.6至6.1倍。 |
| [^55] | [Severe Sepsis Mortality Prediction with Relevance Vector Machines](https://arxiv.org/abs/2612.26640) | 本文提出了一种基于相关向量机（SVM变体）的严重脓毒症死亡率预测方法，在提高预测准确性的同时，能够自动对死亡率预测因子的重要性进行排序，从而增强了模型在ICU实时决策中的可解释性。 |
| [^56] | [Fundamentals of Topological Deep Learning: Domains, Operators, and Architectures](https://arxiv.org/abs/2612.26624) | 本书将拓扑深度学习的基础确立为一个由三个耦合数学组件——编码实体及其多层次关系的计算域、胞元上的信号（上链）以及沿结构关联变换与传播信号的算子——所构成的学习模型框架。 |
| [^57] | [Multimodal Learning Analytics in Open-Ended Learning Environments](https://arxiv.org/abs/2612.26618) | 本文提出了一个人机协作的MMLA框架及SyncFlow流程，实现了K-12开放式学习环境中异构多模态数据的可扩展、时间对齐收集与在线处理，并利用专家码本和大语言模型来推断自我调节学习。 |
| [^58] | [Federated Learning Beyond Training: From Keeping Data Local to Keeping Decisions Private](https://arxiv.org/abs/2612.26614) | 本文主张联邦学习应从训练阶段的“数据不出本地”扩展到推理阶段的“决策隐私保护”，提出在数据放置与数据源覆盖约束下的时间-质量训练目标，并区分决策本身泄露与交互过程额外泄露的信息。 |
| [^59] | [NeuroMDD: Frontal EEG Biomarker Discovery and Cross-Dataset Replication for Major Depressive Disorder](https://arxiv.org/abs/2612.26612) | 该研究提出NeuroMDD框架，综合统计检验、时间稳定性评估、独立外部验证与机器学习，发现额叶Fp1/Fp2位点的β功率可作为重度抑郁症的可靠脑电生物标志物，并在独立数据集中成功实现了跨数据集重复验证。 |
| [^60] | [Generalised Deep Null Space Networks with Variational Selection Operators](https://arxiv.org/abs/2612.26611) | 该论文提出用集值非线性变分选择算子（如全变分和可学习凸脊正则化器）将深度零空间网络推广到Banach空间，在保证精确数据一致性的同时，克服了经典Moore-Penrose伪逆最小范数基线导致的算子相关伪影问题。 |
| [^61] | [Alignment Modulo Prompt Baselines: Learning Best-of-$k$ Selection from One Reward Bit](https://arxiv.org/abs/2612.26595) | 该论文证明，只要二值奖励类的对齐维度有限且冻结的参考策略可用于无标签采样，通过将每个单响应二值奖励与参考策略的一个采样配对并随机化顺序来构造隐式比较，即可仅凭一个奖励比特学习Best-of-k选择器，而无需估计提示基线或通过阈值。 |
| [^62] | [Spectral Distributional Reinforcement Learning: A Statistical Analysis](https://arxiv.org/abs/2612.26577) | 本文首次对谱分布强化学习进行了全面的统计分析，建立了贝尔曼算子在特征函数加权距离下的收缩性质，并通过有限混合表示分析了逼近精度，同时为离线估计推导了有限样本误差界。 |
| [^63] | [RSC-Toolkit: Toward Unified and Reproducible Evaluation of Respiratory Sound Classification](https://arxiv.org/abs/2612.26571) | 该论文提出了RSC-Toolkit，一个用于呼吸音分类的统一且可复现的评估工具包，通过对35种模型配置的基准测试发现跨数据集评估会改变方法排名，即在ICBHI上表现更好并不必然带来更好的迁移性能。 |
| [^64] | [Conditioning Placement and Inter-Agent Propagation in Joint Diffusion Models](https://arxiv.org/abs/2612.26556) | 该论文系统研究了联合扩散模型中条件注入位置对多智能体间信息传播的影响，发现即使条件在所有智能体间注意力操作之后才引入，后续去噪步骤仍可通过间接路径将条件影响传播到其他智能体。 |
| [^65] | [SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language ModelsZuowei Zhang, Xiaotian Li, Siyuan Li, Te Sun, Shipeng Luo, Chenghao Sun, Hanbo Song](https://arxiv.org/abs/2612.26528) | SinkLoop通过将前四个位置固定为完整深度、用不实际生成的per-head pre-RoPE缩放平移（在Triton内核内即时应用）将背景KV映射到深循环，并仅对问题关注的约10% token惰性加深，解决了浅层预填充KV复用错置注意力汇聚点（attention sink）的问题，从而大幅降低循环深度语言模型的长上下文预填充开销。 |
| [^66] | [Forget the Flames: Machine Unlearning for Fire Detection](https://arxiv.org/abs/2612.26524) | 本文将投影梯度遗忘（PGU）技术应用于基于FLAME2数据集的火灾检测模型，证明机器遗忘能够在无需代价高昂的完全重训练的情况下，高效移除过时或低质量训练数据的影响并保持模型性能。 |
| [^67] | [Anchored Graph Reinforcement Learning with Optimization Guidance for Real-Time Airport Ground Service Vehicle Dispatching under Flight-Time Uncertainty](https://arxiv.org/abs/2612.26519) | 该论文提出一种锚定图强化学习框架，将冻结预训练网络的航班选择概率与二部图注意力网络的车辆排序相结合，并借助滚动时域混合整数优化引导和基于场景上尾均值的延误风险奖励，实现航班时刻不确定性下机场地面服务车辆的实时调度。 |
| [^68] | [Loop-PNN: Recurrent Depth for Physics-Based Oscillator Networks](https://arxiv.org/abs/2612.26501) | Loop-PNN用循环深度的共享物理核心（八个物理算子）取代堆叠层，以结构性因果掩码和Kuramoto序参量作为物理停止信号，在无任何Transformer组件、仅约793万参数的情况下，于中国古典诗歌生成任务上取得NLL 1.5160的成绩。 |
| [^69] | [Q-MORBO-Mix: A Hybrid Quantum-Classical, GPU-Accelerated Framework for High-Dimensional, Low-Data, Mixed-Variable Multi-Objective Bayesian Optimization](https://arxiv.org/abs/2612.26494) | 该论文提出Q-MORBO-Mix框架，通过量子-经典混合架构、GPU加速、混合核高斯过程与贝叶斯因子分解机等创新，首次在统一框架下解决了高维、小样本、混合变量、非凸多目标这类昂贵工程优化问题。 |
| [^70] | [Hierarchical Encoders Outperform Large Language Models on Speaker and Role Attribution in Court Judgments](https://arxiv.org/abs/2612.26491) | 该论文发现印度判决书中超过半数的句子并非判决法院自述，并提出 3.95 亿参数的分层标注模型 Cassie-Juris-400M，通过领域自适应编码器、文档级 Transformer、双 CRF 与 VP-Guard 实现说话人与法律角色的精细归属，证明小型分层编码器在此任务上优于大型语言模型。 |
| [^71] | [CHORD: A State-Space EEG Foundation Model with Low-Rank Cross-Channel Coupling](https://arxiv.org/abs/2612.26484) | CHORD是一种基于结构化状态空间模型的EEG基础模型，通过低秩跨通道耦合机制显式建模多通道间的空间组织与动态交互，同时以低于Transformer的计算成本高效处理长时EEG记录。 |
| [^72] | [Stochastic Generalised Second-Price Auctions](https://arxiv.org/abs/2612.26479) | 该论文提出用Fréchet噪声对拍卖分数进行随机扰动的随机广义第二价格拍卖，将探索集中在近乎平局的候选广告上以最小化机会成本，同时保持广告商激励不变并使因果效应可识别。 |
| [^73] | [CardioQuery: A query-driven cardiovascular foundation model unifying waveform prediction and representation transfer](https://arxiv.org/abs/2612.26470) | 提出CardioQuery，一个查询驱动的心血管基础模型，通过结构化查询统一了ECG、PPG和ABP的波形重建与跨模态预测任务，无需任务特定微调即可实现表征迁移。 |
| [^74] | [Legendre Flow Matching: Compact Generative Modeling of Irregular Time Series](https://arxiv.org/abs/2612.26460) | 提出勒让德流匹配（LFM），用固定的最小二乘投影将时间序列窗口映射到截断勒让德展开系数空间，仅需训练一个小型MLP速度场，无需自编码器和完整规则网格，即可实现可解释、对30-50%缺失上下文鲁棒、并统一支持预测与生成的时间序列紧凑生成建模。 |
| [^75] | [Auxiliary Tasks for Mitigating Shortcut Learning in Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2612.26432) | 该论文提出使用辅助任务（保留每个人最新位置的图表示和答案预测）来缓解小型语言模型的捷径学习问题，并发现掩码扩散模型LLaDA在与GPT模型相近甚至更小的参数规模下就能避免捷径学习，在bAbI任务上取得接近100%的准确率。 |
| [^76] | [Mean-teacher-guided iterative data refinement for self-supervised distributed acoustic sensing data denoising](https://arxiv.org/abs/2612.26420) | 提出MTIDR方法，用权重为指数移动平均（EMA）的均值教师网络替代传统迭代数据精炼中前一epoch学生网络的硬拷贝来生成伪标签，避免了训练目标的突变和权重误差累积，实现了分布式声学传感数据的鲁棒自监督去噪。 |
| [^77] | [Two-Time-Scale Weight Adaptation and Evolutionary Genome Search for Pareto Front Coverage](https://arxiv.org/abs/2612.26415) | 提出了一种基于梯度的多目标优化方法TWARD，通过双时间尺度机制（权重缓慢移动、决策变量快速跟踪）将双层权重放置问题简化为单循环，并结合进化基因组搜索实现帕累托前沿的均匀覆盖。 |
| [^78] | [Information at the Boundary of Stochastic \texorpdfstring{$\alpha$}{alpha}-Cascades](https://arxiv.org/abs/2612.26413) | 该论文提出BoundaryQuery（BQ）方法，通过自适应地分配干预预算来推断随机级联中节点的激活阈值，在192次试验预算下实现了89.01%的图级别阈值恢复率，显著优于等分配BQ（53.00%）和被动MAP方法（82.22%）。 |
| [^79] | [AstralCache: Semantic Caching via Answer Selection and Trusted Reuse with Adaptive Learning](https://arxiv.org/abs/2612.26411) | AstralCache通过Shapley值捕捉候选响应间的支持与冲突关系以优化答案选择，并利用跨条目验证反馈的学习机制实现新缓存响应的可信复用，从而更有效地降低大模型推理成本。 |
| [^80] | [Optimal Boolean Rule Sets via Cover-Based Branch-and-Price](https://arxiv.org/abs/2612.26409) | 本文利用检验数的加权覆盖结构提出两种精确定价方法并嵌入分支定价框架（BRBP），借助结构保持分支规则高效证明布尔规则集的最优性，相比整数规划实现中位数173倍的加速。 |
| [^81] | [Quantum HiPPO State-Space Memory via Schr\"odingerization, LCHS, and QSVT: Exact Block-Encodings, Interaction-Picture Fast-Forwarding, and Honest Resource Limits](https://arxiv.org/abs/2612.26402) | 该论文首次将HiPPO状态空间模型的记忆ODE直接作为量子线性动力学问题求解，通过薛定谔化、LCHS与QSVT给出经门级验证的精确块编码及诚实的资源开销分析，从而为量子SSM提供了动力学层面的复杂度保证。 |
| [^82] | [Benchmarking the Energy of Successful AI Goals on the NVIDIA GB10: Readings, Trust and a Public Leaderboard](https://arxiv.org/abs/2612.26400) | 该论文开发了记录NVIDIA GB10全部十五项能耗读数的A-LEMS测量系统，并据此构建了包含1,655个AI目标的GB10Bench能耗基准，发现智能体完成每个成功目标的芯片能耗是单次调用的3.6至5.1倍。 |
| [^83] | [Draft the Gap: Faster Diffusion Sampling by Predicting the Response to Noise](https://arxiv.org/abs/2612.26392) | 该论文提出Draft Head，以干净估计的加权和来预测缺失的去噪器响应，从而加速扩散模型采样，并发现采样器的更新结构决定修正生效时机，其中MiniMax-H3采样器使条件能量距离降低42.9%。 |
| [^84] | [CoFields: Learning Continuous Co-Membership Fields for 3D Instance Segmentation](https://arxiv.org/abs/2612.26390) | CoFields提出将3D实例分割重构为学习连续共属场，通过高斯基函数直接预测任意两个3D位置是否属于同一物体，在ScanNet++和Replica上实现了超越先前方法的类别无关3D实例分割。 |
| [^85] | [Physics-Informed Neural Operators as Surrogates for Optimal Control: Residual-Based Error Bounds and Adjoint-Corrected Gradients](https://arxiv.org/abs/2612.26388) | 该论文证明了物理信息神经算子的物理残差可为最优控制代理模型提供可计算的误差界，并提出用一次线性伴随求解替代反向传播的伴随校正梯度方法。 |
| [^86] | [Estimating Operator Fatigue During Manual Assembly with a State-Space Model of Wearable Eye-Tracking Signals](https://arxiv.org/abs/2612.26384) | 该研究提出一种基于可穿戴眼动信号的状态空间模型，仅需会话开始时的一次参考评分即可将疲劳估计泛化到训练中未见过的个体，在手工装配任务中达到0.713的F1分数。 |
| [^87] | [RayLift: Beyond Rank-One Lifting for 3D Occupancy Prediction](https://arxiv.org/abs/2612.26376) | 提出RayLift方法，通过为每条光线学习多个特征头并结合几何条件的最优传输路由，突破了传统Lift-Splat-Shoot的秩一表示限制，显著提升了基于相机的3D语义占用预测能力。 |
| [^88] | [Looking One Row Ahead: Posterior Uncertainty within Tabular Foundation Models](https://arxiv.org/abs/2612.26375) | 该论文提出只需“前瞻一行”即可从表格基础模型中直接、精确且快速地获得后验协方差（不确定性），无需逐行预测重采样，也无需额外训练。 |
| [^89] | [Online Context Distillation: Learning from a Single Forward Pass](https://arxiv.org/abs/2612.26372) | 提出在线上下文蒸馏方法，在提供推理服务的同时利用单次前向传播（配合融合内核与岭回归）直接更新LoRA适配器，将文档知识蒸馏进模型，从而无需单独的训练基础设施。 |
| [^90] | [Beyond Blind Operators: Large Language Models as Semantic Guides in Evolutionary-Based Symbolic Regression](https://arxiv.org/abs/2612.26359) | 该论文提出SEER框架，每隔四代将遗传规划的父代选择、变异或生存操作委托给轻量级大语言模型GPT-4.1 mini，发现LLM引导的交叉/变异算子能以较低的token成本最一致地改善符号回归的验证前沿表现。 |
| [^91] | [LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models](https://arxiv.org/abs/2612.26350) | LoopFlash 提出了一种自推测解码方法，通过在临时噪声位置应用低秩适配器使循环语言模型的浅层循环并行草拟多个令牌，并在后缀重复时复用请求历史中的延续内容，再由冻结的目标模型在全深度下验证草稿，从而有效隐藏解码延迟。 |
| [^92] | [STIR: State-Guided Trajectory Intervention and Repair for Agentic Reinforcement Learning](https://arxiv.org/abs/2612.26329) | 提出 STIR 框架，利用结构化执行证据让教师模型诊断失败轨迹、通过沙盒重入让学生模型生成修正，从而将 GRPO 训练的编码智能体在 SWE-bench Verified 上的性能从 17.0% 提升至 20.4%。 |
| [^93] | [Structural Limits of Parallel Search in Continuous Chain-of-Thought](https://arxiv.org/abs/2612.26327) | 该论文提出了一个统一理论，证明连续思维链中的并行搜索同时受几何容量上限（$d/\ln n$）与双线性注意力算子的三条耦合定律约束，从而化解了潜在推理文献中关于并行搜索可行与不可行的表面矛盾。 |
| [^94] | [Factor Reuse Leaks: Recovering TEE-Shielded Models from Obfuscated Weights](https://arxiv.org/abs/2612.26319) | 本文揭示TEE保护的LLM分区中跨层复用掩码因子会在各层间建立权重关联，并提出FactorMatch跨层恢复攻击，在无需查询的情况下即可恢复超过97%的受保护模型信息，暴露了该隐私保护方案的严重安全漏洞。 |
| [^95] | [Online Maximization of Non-Decomposable Test and Population Utilities](https://arxiv.org/abs/2612.26310) | 该论文提出一个统一协议，将优化不可分解分类度量（如 Jaccard 指数和 F 度量）的期望测试效用（ETU）与总体效用（PU）两个框架连接起来，并证明对于光滑凹效用，ETU 基准在期望上受 PU 比较器控制，且具有小在线悔值的算法可通过在线到批转换获得 PU 保证。 |
| [^96] | [Rethinking Synthetic Data Hardness: Generative Models Favour Hard Samples](https://arxiv.org/abs/2612.26309) | 本研究挑战了“生成模型主要合成简单样本”的普遍假设，通过对扩散模型和 GAN 训练轨迹中合成数据难度谱的跟踪发现，合成数据始终比真实数据偏向更高难度，且即使生成器收敛后仍保留高难度偏向。 |
| [^97] | [PI-EMG: Enhancing Surface Electromyographic Decoding using Privileged Information](https://arxiv.org/abs/2612.26306) | 该论文提出利用测试阶段不可用的特权信息（如初始姿态条件和用户ID等元数据），通过多任务训练显著提升表面肌电信号手部姿态解码的精度，跟踪误差降低3.5%-5.1%，回归误差降低5.3%-8.0%。 |
| [^98] | [NLC$^2$: A Lexical and Semantic Predicate Refinement Pipeline for Visual Genome](https://arxiv.org/abs/2612.26301) | 本文提出NLC$^2$精炼流水线，通过规范化、词形还原和语义聚类等手段解决Visual Genome数据集中被长期忽视的谓词语义与词汇歧义问题，从而提升场景图生成任务的训练数据质量。 |
| [^99] | [Mapping the Limits of Sensor-Based Human Activity Recognition](https://arxiv.org/abs/2612.26295) | 该研究通过系统性地改变传感器通道、身体位置、采样率、频谱内容、窗口长度和信号质量等维度，绘制了可穿戴传感器人体活动识别的“充分性边界”，发现轻度信号退化（如6.25 Hz低通滤波和5%丢包）在几乎所有数据集和模型组合中仍能维持识别性能。 |
| [^100] | [FHRFounder: A Fetal Heart Rate Foundation Model across Sensing Modalities](https://arxiv.org/abs/2612.26290) | 本研究开发了跨感知模态的胎心监护基础模型FHRFounder，系统揭示了胎心监护数据对多胎妊娠、早产、剖宫产和低出生体重等多种母胎结局的预测价值，并证明其可与临床协变量互补以提升预测性能。 |
| [^101] | [Spatial Risk Patterns of PTW Collisions under Cognitive Stress: Implications for Safety Management](https://arxiv.org/abs/2612.26288) | 该研究通过模拟器实验与DBSCAN聚类等热点分析方法发现，认知压力下动力两轮车碰撞风险高度集中于路线主交叉口（占碰撞窗口的92.8%），为具有空间针对性的交通安全管理提供了依据。 |
| [^102] | [Optimizing RAG Performance through Regime-Dependent Causal Modeling](https://arxiv.org/abs/2612.26285) | 该论文提出一个机制依赖的因果建模框架，将RAG流程建模为结构因果模型，并利用感知交互的广义可加模型捕捉配置对性能的非线性和机制依赖效应，从而降低RAG配置优化的成本并提升可解释性。 |
| [^103] | [Reward is All You Need for Adversarial Evaluation and Hardening of Agentic AI Systems](https://arxiv.org/abs/2612.26283) | 本文提出将强化学习作为智能体AI系统对抗性评估与加固的方法论基础，通过将对抗评估建模为序贯决策问题，无需获取目标系统梯度即可从系统级结果中优化攻击者策略。 |
| [^104] | [SP-LoRA: Functional Subspace Decomposition for Stable-Plastic LoRA-based Continual Learning](https://arxiv.org/abs/2612.26269) | 论文提出SP-LoRA，通过功能子空间分解区分共享可迁移知识与任务特定适应方向，将基于LoRA持续学习的稳定性-可塑性困境重新界定为一个子空间分配问题。 |
| [^105] | [The Geometric Origin of Grokking: Accelerating Generalization via Active Structural Reorganization](https://arxiv.org/abs/2612.26251) | 本文通过机制分析揭示grokking现象源于词元表示向明确几何结构的角度重组，并提出R2G损失通过结构性排斥主动重塑表示流形，从而在算法和语言任务中有效加速模型泛化。 |
| [^106] | [Multi-Head Signed-Palette Attention: O(T * K) Decayed Linear Sequence Mixing That Outperforms RoPE + FlashAttention with Zero-Shot 8x Length Extrapolation](https://arxiv.org/abs/2612.26243) | 该论文提出多头符号调色板注意力，一种 O(T·K) 线性复杂度序列混合机制，通过 softmax 门控记忆桶、内容门控指数衰减和有界符号检索调色板实现稳定的有界状态更新，在零样本8倍长度外推下超越 RoPE + FlashAttention。 |
| [^107] | [Variational Wrapper for Predictive Resampling](https://arxiv.org/abs/2612.26240) | 提出变分包装器，通过构造辅助变分分布序列修复预测重采样中鞅性质被破坏导致的预测漂移问题，在不改动原始模型的前提下为神经网络实现有原则的不确定性量化。 |
| [^108] | [Knowledge or Memorisation? Weight-Space Programming on Post-Cutoff Tabular Data](https://arxiv.org/abs/2612.26234) | 该研究通过在LLM训练截止日期之后采集的表格数据上对比命名与盲测条件并设置阴性对照，证明权重空间编程中LLM的性能提升源于真实的领域知识而非对数据集的记忆。 |
| [^109] | [Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity](https://arxiv.org/abs/2612.26220) | 研究发现当前的潜空间推理大语言模型并未真正利用连续Token的输入相关性——即使向量量化使潜空间Token坍缩为与输入无关的位置固定向量，模型仍能保持绝大部分推理准确率。 |
| [^110] | [Functional Martingale Coherence and Amortized Uncertainty for Frozen Forecasters](https://arxiv.org/abs/2612.26212) | 本文提出一种针对冻结预测器的一致性修复方法，通过依据各候选补全对目标量的改变来重新加权补全分布，从而在保留预测器响应的前提下消除自我补全引发的漂移，并无需反复未来推演即可获得对整个未来延续的摊销式不确定性量化。 |
| [^111] | [Safe but Not Certified: The Calibration Cost of a Risk-Controlled Stopping Policy](https://arxiv.org/abs/2612.26192) | 本文指出很少错误认证不安全停止策略的测试也可能无法认证安全策略，并证明几乎必然认证的最优平均时间渐近于log(1/δ)/I，其中精确测试在临床策略认证中所需病例数显著少于Hoeffding-Bentkus测试。 |
| [^112] | [PhiMixer: Forecast-Origin Phase Conditioning for Long-Term Time-Series Forecasting](https://arxiv.org/abs/2612.26191) | 提出轻量级相位条件化架构PhiMixer，利用预测起点相位调制时间与跨通道处理，通过节律感知相对注意力（RRF）和相位感知低秩通道混合器（PILCM）捕捉周期性依赖，在12个长期时间序列预测基准中的多数上取得最佳平均性能。 |
| [^113] | [Prompt length and computability in Solomonoff prediction over a finite horizon](https://arxiv.org/abs/2612.26171) | 该论文针对有限视野H下的Solomonoff预测，证明了使归一化预测在总变差距离δ内逼近目标分布所需的提示长度具有紧致界Θ(H·log(2+n/H))，并研究了单个程序能否为所有有限历史选出这样的提示。 |
| [^114] | [DJSCC-DiVeQ: Differentiable Hard Quantization for Constellation-Constrained Semantic Image Transmission](https://arxiv.org/abs/2612.26169) | 该论文提出DJSCC-DiVeQ方法，通过误差方向分离的可微分矢量量化来重参数化硬星座判决，使梯度经由量化误差幅值回传，在保证推理时输出精确标准星座点的同时实现端到端训练的星座约束语义图像传输。 |
| [^115] | [TickSSM 3: Nested Multi-Horizon Order-Flow Forecasting with Fused Continuous-Time Scans](https://arxiv.org/abs/2612.26164) | TickSSM 3 通过融合 Triton 零阶保持扫描和单一嵌套多时间尺度决策头，可在 5 秒到 15 分钟的多个时间尺度上同时输出波动率、成交笔数、收益率、订单流不平衡和跳跃概率的单调预测，并在 BTC/ETH 迁移测试中以零样本方式取得领先表现。 |
| [^116] | [DiffuSchEd: Encoder-only Diffusion for Job Shop Scheduling in Latent Solution Space](https://arxiv.org/abs/2612.26156) | 提出DiffuSchEd，一种用于作业车间调度问题的仅编码器扩散模型，在潜在解空间中直接预测完整的解表示，突破了传统调度方法逐步决策与环境交互交织的局限，实现对完整解的高效精炼。 |
| [^117] | [Light-Cone Monte Carlo: Exact Batched Incremental Inference of Message-Passing Networks inside Metropolis Chains](https://arxiv.org/abs/2612.26150) | 提出光锥蒙特卡洛方法，通过并行评估局部编辑并缓存中间特征，在保证与完整前向传播完全一致的精度下，将Metropolis链中图神经网络增量推理的时间降低3.2-8.8倍。 |
| [^118] | [Which Fields Need a Solve? Auditing Confidence Scores for Neural Operators](https://arxiv.org/abs/2612.26149) | 该论文审计了神经算子预测的置信度分数验证策略，发现不同策略的表现会在不同任务间出现显著反转，而训练用于预测可恢复误差的策略明显优于残差筛选和随机选择，并提供了案例级分数和重放代码供评估。 |
| [^119] | [CAMERA: Coverage-Aware Multimodal Enterprise Risk Assessment](https://arxiv.org/abs/2612.26148) | 提出CAMERA框架，通过在预训练视觉-语言模型中嵌入图结构低秩适配器，联合推理财务记录、新闻、图像和企业关系数据，解决了企业视觉证据覆盖稀疏不均与风险标签稀缺两大瓶颈，实现覆盖率感知的多模态企业风险评估。 |
| [^120] | [TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models](https://arxiv.org/abs/2612.26137) | 提出了首个无需训练的KV缓存架构TideCache，专门解决可变长度扩散语言模型在插入-删除编辑过程中因标记绝对位置偏移导致旋转相位失效的问题，从而在动态编辑场景下加速推理并保持准确率。 |
| [^121] | [Distribution-free learning by ordinary SGD can require superpolynomial dimension in fixed features](https://arxiv.org/abs/2612.26136) | 本文构造了可由普通单样本SGD在任意输入分布下学习的布尔假设类，但其精确表示需要超过ST任何多项式的固定特征维度，证明SGD的分布无关学习能力可突破固定特征线性表示的代数维度下界。 |
| [^122] | [Why LLM Routing Is Hard](https://arxiv.org/abs/2612.26120) | 该论文揭示了基于统计噪声的大语言模型路由的三大障碍——表观专业化、可识别专业化和自适应评估，指出朴素路由收益估计会被评估噪声夸大，并提出噪声校正的专业化度量与最小化路由遗憾的评估资源分配方案。 |
| [^123] | [Closing the Loop: Training-Aware Active Preference Querying for Offline Preference-Based RL](https://arxiv.org/abs/2612.26113) | 该论文提出训练感知的主动偏好查询方法（APQ），将离线偏好强化学习建模为闭环学习过程，通过把固定查询预算分配到多轮并根据策略训练的动态需求自适应地进行偏好查询，从而突破静态偏好集合的覆盖局限并提升策略性能。 |
| [^124] | [Direction-Stratified Distillation: Directional Supervision and Gradient Concentration in On-Policy Distillation](https://arxiv.org/abs/2612.26111) | 提出方向分层蒸馏（DSD）：按纠正信号的正负符号对词元分层、在各分区内独立排序并保留等比例的正负纠正，从而消除在策略蒸馏中基于绝对纠正幅度的全局排序所导致的正负纠正贡献失衡，实现更均衡的方向性监督与梯度集中。 |
| [^125] | [When a Wrong Draft Lingers: Markov-Consistent Policy Optimization for Math Reasoning](https://arxiv.org/abs/2612.26098) | 提出马尔可夫一致性策略优化（MPO），通过重放成功续写并训练策略在去除错误草稿后匹配预测，将同题错误草稿对数学推理准确率的干扰差距从20.63个百分点降至8.33个百分点。 |
| [^126] | [Better Selection, Worse Recognition? Joint Relative and Absolute Supervision for N-Best ASR Distillation](https://arxiv.org/abs/2612.26096) | 提出将相对监督（列表级KL蒸馏）与绝对监督（目标似然损失）联合应用于N-Best ASR蒸馏，解决了学生模型“会选不会写”、自由解码时严重删减输出的问题，将严重删除事件从近2000次降至十余次，同时保留蒸馏在所有测试集上带来的错误率下降收益。 |
| [^127] | [EvoDP: Capacity- and Prefix-Aware Decode Rank Scheduling for Disaggregated LLM Serving](https://arxiv.org/abs/2612.26085) | EvoDP是一种面向分离式LLM服务的实例内解码秩调度器，通过控制器端的容量感知准入门控、基于局部性与多资源负载的偏好秩评分以及带队首保护的跨秩溢出协调，同时兼顾了前缀复用、容量安全与多秩负载均衡，最终将逻辑KV流量降低45.6%、4秒TTFT有效吞吐量提升3.9%。 |
| [^128] | [Beyond Stability: Attention-to-MLP Interaction in Infinite-Depth Transformers](https://arxiv.org/abs/2612.26055) | 该论文揭示了用于稳定残差的深度缩放会使Transformer中注意力到MLP的交互随深度消失，并通过联合控制表示矩与权重复用响应，提出了使交互系数在无限深度下保持一阶量的充分稳定性条件。 |
| [^129] | [EviForensics: Do Forensic Reasoners Check the Image? Evidence-Grounded Detection, Localization, and Explanation](https://arxiv.org/abs/2612.26038) | 该论文提出可审计的EviForensics“检测器+推理器”流水线及成对反事实证据操控协议，揭示了法证视觉语言模型默认并不真正查看图像而盲目依赖外部证据，并通过折外冲突监督将证据完全交换下的准确率从10.7%大幅提升至82.2%。 |
| [^130] | [Before Explicit Patch-Level Correspondence: A Controlled Audit of Aggregation in Cross-View Assembly-State Matching](https://arxiv.org/abs/2612.26035) | 研究发现冻结视觉编码器的表示中已包含跨视角装配状态匹配所需的判别信息，仅需在全局特征上添加帧质心相似性统计（无需显式图块级对应），即可将DINOv2-L的准确率从58.29%提升至64.57%，接近原始图块组合的66.86%，表明瓶颈在于全局描述子的聚合方式而非表示本身。 |
| [^131] | [BlinkAgent: Rethinking On-Device VLM Inference for Low-Latency Mobile GUI Agents](https://arxiv.org/abs/2612.26032) | BlinkAgent 通过利用无障碍树进行 UI 感知的视觉 token 压缩，并结合单次 prefill 的直接动作预测来重构设备端 VLM 推理流水线，在不损失准确率的前提下大幅降低移动 GUI 智能体的推理延迟。 |
| [^132] | [Raster or Random? Let the Data Decide](https://arxiv.org/abs/2612.26031) | 该论文提出一个将生成顺序作为唯一变量的统一框架，证明自回归（固定顺序）与掩码扩散（随机顺序）之间的最优选择由数据本身的依赖结构决定。 |
| [^133] | [Micro-Saccadic Response Forensics: Separating Probing Dynamics from Connectome Wiring](https://arxiv.org/abs/2612.26024) | 该论文借鉴果蝇注视性微动机制，提出通过单像素步长移动图像并用基于果蝇连接组的细胞类型编码器对齐比较特征差异（可证明等价于特征的缩放二阶导数）的取证方法，显著提升了对未见过的篡改操作的检测性能（像素F1从0.199升至0.617）。 |
| [^134] | [What the block-level entropy production of language models leaves out: the reversal-symmetric part of arrangement profiles](https://arxiv.org/abs/2612.26012) | 该论文将语言模型对四个句子全部排列的对数概率定义为“排布剖面”并分解为四个部分，揭示块级熵产生只利用了其中的反转反对称部分（如衡量句子有向相邻性的循环对比度），而未被利用的反转对称部分恰好对应随机热力学中的活跃度。 |
| [^135] | [FourSight: Foreseeing and Fixing the Four Sources of Lost Success in Imitation Policies](https://arxiv.org/abs/2612.25992) | 本文提出FourSight框架，将模仿策略的成功丢失分解为数据偏差、训练种子、采样噪声和执行四个可在训练前测量的来源，并用在学生自身状态上的优势加权最大似然这一统一目标同时修复全部四个问题。 |
| [^136] | [Best Arm Identification via Winner Probability](https://arxiv.org/abs/2612.25988) | 本文针对多臂老虎机中基于获胜概率定义的固定置信度最优臂识别问题，提出了Track-and-Stop-P算法，通过局部Fisher近似分配样本并利用KL投影认证下界实现停止，其样本量上界首项达到了信息论下界所对应的精确信息率。 |
| [^137] | [Noise Warm-up and Confidence Calibration in Residual Networks](https://arxiv.org/abs/2612.25978) | 该论文通过理论分析证明，噪声预热虽能改善监督训练后的校准，但直接重缩放初始输出头可带来更大的校准增益，且在匹配均值和协方差时，高斯、均匀和 Rademacher 三种噪声分布会诱导出相同的首阶收缩效应。 |
| [^138] | [ForceMixer: Interaction-Regulated Token Mixing for Redundant Multi-Channel Time Series](https://arxiv.org/abs/2612.25973) | 提出受社会力模型启发的ForceMixer，通过驱动力、吸引力和排斥力三种交互机制调节多通道时间序列中的标记混合，解决了注意力机制中冗余近似重复标记主导混合过程、稀释判别性证据的问题。 |
| [^139] | [LENS: Learning an Ensemble of Normality Subspaces for Unsupervised Anomaly Detection](https://arxiv.org/abs/2612.25968) | LENS是一种基于提升策略的无监督异常检测集成框架，通过贡献感知过滤和可靠性感知加权使多个潜在空间逐步聚焦高重构误差数据点，从而捕捉单个空间遗漏的正常性，在57个数据集上取得更优检测性能且训练推理高效。 |
| [^140] | [Tabular Foundation Models Across Data Regimes: A Multi-Dimensional Comparison with Traditional Learners](https://arxiv.org/abs/2612.25964) | TabPFN-v2 在标注数据稀缺时预测优势最明显，但随着训练数据增多其相对传统基线的优势缩小约75%，且伴随更高的内存占用和推理延迟等代价。 |
| [^141] | [Damage Is All You Need: Mechanism-Informed Decision Optimization under Aggregate Observability in ARAM](https://arxiv.org/abs/2612.25950) | 该论文针对仅有聚合统计数据、缺乏单场联合伤害日志的《英雄联盟》大乱斗伤害竞赛场景，提出了一个可复现的三阶段机制知情决策优化框架，在英雄选择等耦合决策环节实现了相比传统胜率指南最高14.33%的伤害提升。 |
| [^142] | [Few-Shot Cross-Day Neural Decoding of Attempted Handwriting](https://arxiv.org/abs/2612.25948) | 该研究针对少样本跨日意图书写神经解码任务，比较了传统会话特定输入层联合训练与两阶段方法，发现直接在汇集会话上训练无会话特定层的GRU解码器能显著提升对新会话的泛化能力并降低词错误率。 |
| [^143] | [LIBERO-Belt: Benchmarking Vision-Language-Action Models When the World Keeps Moving](https://arxiv.org/abs/2612.25945) | 提出LIBERO-Belt模拟基准，通过传送带移动物体、未指明数量的多实例重复任务以及计入实测推理延迟的异步评估机制，系统检验视觉-语言-动作模型在动态世界中的真实水平，发现双帧输入是最大单项改进、延迟计费会改变模型排名。 |
| [^144] | [Perception First or Language First? A Sample-Complexity Theory of Visually Grounded Language Learning](https://arxiv.org/abs/2612.25935) | 本文提出样本复杂度理论，通过“场景嵌套组件”的简化模型证明：人类“先感知后接地语言”与大模型“先语言后接地视觉”的学习顺序差异，是造成多模态大模型擅长抽象任务却缺乏幼儿基本感知能力这一莫拉维克悖论的关键原因。 |
| [^145] | [Cost-aware selection of large language models: when can a calibration winner be trusted?](https://arxiv.org/abs/2612.25933) | 该论文提出并预注册了一种成本感知的大语言模型选型决策程序——事先设定准确性与成本的兑换率、在共同校准问题上测量候选模型并按成本调整效用选择、测试前冻结决策——结果显示当候选模型价值差异明显时该程序能可靠选出最优者，而在价值接近打平时损失有限（最多2.4个效用点）。 |
| [^146] | [Characterizing Responsiveness in Interactive World Model Serving](https://arxiv.org/abs/2612.25931) | 本文系统表征了交互式世界模型服务中块粒度决定动作到帧延迟与吞吐量的核心权衡——更细的块提升响应性但降低吞吐量，而增加GPU可以弥补吞吐量的损失。 |
| [^147] | [SNAP-BBDM: Surface-Guided Native-Resolution Anchored Patching for Brownian Bridge OCT-to-OCTA Translation](https://arxiv.org/abs/2612.25921) | 本文提出SNAP-BBDM，一种表面引导的原生分辨率锚定分块方法，在基于布朗桥扩散模型的OCT到OCTA转换中避免了矩形B扫描被迫缩放为方形输入所导致的形变与细节损失，从而完整保留了OCT的空间分辨率。 |
| [^148] | [Semantic Geometries of Data via Speciation Transitions in Diffusion Models](https://arxiv.org/abs/2612.25919) | 本文基于扩散模型的前向-后向转变定义了类别间的“语义几何”，从理论上将其与时空 Fisher-Rao 度量联系起来，并发现了一种可复现、非超度量且在不同架构、数据子集甚至记忆型模型中都稳健的类别层级结构。 |
| [^149] | [DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding](https://arxiv.org/abs/2612.25909) | DSpruce通过在并行推测解码器上附加小型循环头，仅对前M个候选token进行串行分数修正并保持其余分数不变，从而在不丢弃完整词表信息的前提下高效恢复token间依赖，解决了并行块推测解码中串行校正的成本与覆盖率权衡问题。 |
| [^150] | [Two-Sided Excess-Risk Bounds and Scaling Properties for Pretraining with One-Block Causal Transformers](https://arxiv.org/abs/2612.25899) | 该论文首次针对带预LayerNorm与旋转位置编码的单块因果Transformer，建立了下一个词元预测超额风险随参数量与样本量同时增大而趋近于零的分布依赖型双侧（上下）风险界，为LLM预训练的缩放定律提供了理论保证。 |
| [^151] | [WOS+: Wait-for-Optimal-Set for Wireless Federated Learning](https://arxiv.org/abs/2612.25876) | 本文提出WOS+方案，通过“等待最优客户端集合”而非预设或动态调整K值，克服了无线联邦学习中“等待全部”、“等待一个”和“等待K个”三种客户端选择方案的局限性。 |
| [^152] | [Near-Optimal Regret in U-Calibration for Every Proper Loss](https://arxiv.org/abs/2612.25866) | 本文提出了一个能在U-校准中对每种恰当损失都实现近最优遗憾的单一算法，为“是否存在对所有恰当损失均达到极小极大最优遗憾的算法”这一核心问题取得了重大进展。 |
| [^153] | [Shared Representation Learning for Contrastive and Ranking Objectives: Population Targets and Minimax-Optimal Transfer](https://arxiv.org/abs/2612.25860) | 本文刻画了对比学习与排序学习目标所诱导的总体排序可能不一致，因此单纯增加无排序标注的对比数据无法消除C指数差距，但其仍可通过共享表示以极小极大最优的方式迁移，用于学习排序所需的特征。 |
| [^154] | [Tensor Restriction and Next-Token Response in Power Law Graph Attention](https://arxiv.org/abs/2612.25854) | 该论文给出了从极化格拉姆映射恢复矩阵乘积 X^T Y 所需最小共享索引规模的紧下界 ⌈(d²/r)^N⌉，并证明幂律图注意力最后一层中查询扰动引起的下一词元对数几率一阶响应为零、二阶响应由中心化极化的线性像刻画。 |
| [^155] | [Initial Inventory Decisions Without Demand History: An Empirical Study of Cross-Product Transfer](https://arxiv.org/abs/2612.25843) | 该论文针对新产品缺乏需求历史的初始订货问题，在统一的成本与约束感知决策规则下，实证比较了基于元数据的全局预测、相似产品需求分布的完整迁移、以及对需求发生与需求规模分别加权的学习式迁移这三种跨产品迁移策略在订货量、库存成本和服务水平上的表现。 |
| [^156] | [Avoiding Repeated Optimization in Conformal Inventory Planning](https://arxiv.org/abs/2612.25839) | 本文形式化了共形库存规划中因有限校准池而产生的计算冗余，提出 Endpoint 与 Rank-first 两种分组复用方法，并通过标签特定权重、数值排除界限和逐位相等检查等认证机制，在保证决策与成本完全不变的前提下避免重复优化。 |
| [^157] | [AsmScout: Learning What to Inspect in Assembly Code under an Evidence Budget](https://arxiv.org/abs/2612.25829) | 本文提出 AsmScout，通过在轨迹监督之上叠加强化学习，训练模型在证据预算约束下自适应地决定检查汇编代码的哪些部分、并随证据到来动态修订计划后再作答，从而显著提升二进制代码检索与预算化推理的性能。 |
| [^158] | [Learning Robust Allocations from Incomplete Payoff Matrices](https://arxiv.org/abs/2612.25824) | 提出了一种从不完整且含噪的行动-情景收益矩阵中学习鲁棒资源分配的方法，通过学习共同行动子空间汇集跨行动的评估信息，并给出了匹配未投影估计的有限样本遗憾界以及在低秩分配问题上的极小极大最优性。 |
| [^159] | [A stable algorithm for smoothness-regularized non-parametric regression](https://arxiv.org/abs/2612.25804) | 本文对基于卡尔曼滤波的平滑样条求解方法进行了现代化扩展，使其能处理更广泛的数据结构、损失函数和稀疏性惩罚，并证明标准线性系统求解器在此类问题上数值不稳定，而所提算法则保持稳定。 |
| [^160] | [Which vLLM? Baseline Identity and Version Sensitivity in Multi-LoRA Serving Evaluations](https://arxiv.org/abs/2612.25800) | 该研究通过实际运行三个广受引用的多LoRA服务系统的vLLM基线，发现这些“基线”实际上是三种不同且仅运行基础模型的替代配置，且其行为对vLLM版本高度敏感，从而质疑了此类评估中基线的一致性与可比性。 |
| [^161] | [Emergent Effective Physics Inside Frozen Neural World Models](https://arxiv.org/abs/2612.25794) | 本文通过在冻结的神经网络世界模型中让“AI 科学家”借助精确贝叶斯实验室进行物理发现实验，首次揭示了模型的工程选择（有限记忆、不平衡损失、全局混合等）会悄然涌现为模拟宇宙内的“有效物理定律”，并产生内部成立却在现实中崩塌的校准错觉。 |
| [^162] | [Reinforcement Learning for Spatial Decision Making: Methodological Gaps in GIScience and a Research Agenda](https://arxiv.org/abs/2612.25789) | 该综述在统一的马尔可夫决策过程框架下梳理了多学科的空间强化学习研究，识别出空间状态表示、奖励设定、地理分布偏移评估、安全部署、跨区域泛化与仿真到现实迁移六大方法论差距，并通过可复现模拟加以说明，为地理信息科学提出研究议程。 |
| [^163] | [OVERTONE: Decoupling Block-Diffusion Proposals from Evolving Autoregressive Backbones](https://arxiv.org/abs/2612.25785) | Overtone提出一种仅向冻结自回归父模型添加不到0.3%参数的轻量级块扩散提议流，通过父模型精确验证保持目标分布不变，实现块扩散提议与骨干网络的解耦，并揭示“训练决定每轮token数量、骨干决定其盈亏平衡价格”的规律。 |
| [^164] | [Trained IQP Born machines are classically sampleable at their training precision](https://arxiv.org/abs/2612.25784) | 该论文提出了一种闭式经典采样器，证明基于一元和二元门的IQP玻恩机器在训练精度下完全可以由经典硬件采样，从而无需使用量子硬件进行部署。 |
| [^165] | [Disagree to Deploy: Discordance Retrieval for Sparse Evaluation of LLMs](https://arxiv.org/abs/2612.25779) | 提出DiscoRD框架，通过检索相似过往模型之间的不一致度而非其得分，从理论和实证上显著降低稀疏评估对强大新模型低估的偏差，在多个基准集合上实现更准确的得分估计与模型排名。 |
| [^166] | [HistoRefiner: Environment Reasoning on Cross-Patch Tissue Structures for Histopathology Segmentation Refinement](https://arxiv.org/abs/2612.25778) | HistoRefiner是一个与分割器无关的事后细化框架，通过对跨补丁组织结构进行环境推理来修正组织病理学分割中的类别混淆问题，在胰腺癌分割任务上平均提升Dice系数11.77个百分点。 |
| [^167] | [Privacy risks and glycaemic fidelity of synthetic continuous glucose monitoring data](https://arxiv.org/abs/2612.25773) | 本文提出了带辅助填补的流匹配生成器CGM-FM，能够高保真地合成1型糖尿病患者的动态血糖监测数据，并通过新型患者级成员推断审计证明其患者隐私保护能力显著优于现有基线模型。 |
| [^168] | [The power of simplicity: band power outperforms frozen EEG embeddings in a controlled temporal test](https://arxiv.org/abs/2612.25770) | 该研究在受控时间测试中发现，简单的频带功率特征在检测alpha活动时间持续性（Hurst/DFA指数）方面优于冻结的EEG基础模型嵌入（如REVE、CBraMod、LaBraM），且打乱窗口顺序会完全消除基于嵌入的预测能力。 |
| [^169] | [ResLorB: Residual Connections with Nonlinear Low-rank Branches](https://arxiv.org/abs/2612.25762) | ResLorB在每个Transformer块的输入处引入轻量级的非线性低秩变换，以极少的额外参数和计算开销实现可学习的神经元级残差连接交互，弥补了现有方法仅在整个隐藏状态层面修改连接的不足。 |
| [^170] | [Multi-objective molecular inverse design through weighted and autonomous preference optimization](https://arxiv.org/abs/2612.25761) | 提出了一种加权偏好优化框架，通过可根据目标自主更新的偏好权重，在生成式分子逆向设计中平衡多个相互竞争的性质，避免单一目标优化导致的性质损失与分子多样性下降。 |
| [^171] | [Tcell: Mitigating Harmful Fine-tuning for Large Language Models via Gradient Alignment](https://arxiv.org/abs/2612.25747) | 提出Tcell防御方法，通过在安全对齐阶段引入正则化器使有害梯度与安全梯度对齐（提高两者余弦相似度），从而有效缓解针对大语言模型的有害微调攻击。 |
| [^172] | [RAAP: A Resource-Aware Adaptive Prediction System for Event-Structured Dynamic Interactions -- Evidence from Battle-Royale Fight Prediction](https://arxiv.org/abs/2612.25746) | RAAP 是一个三阶段资源感知自适应预测系统，通过事件感知的 R2e 对数几率校正提升核心预测性能，将重型教师模型蒸馏为轻量学生模型以降低部署成本，并用置信度门控策略智能决定何时值得再等待一次观测。 |
| [^173] | [Web-VLA: Pretraining Generalist Vision-Language-Action Models on In-the-Wild Internet Videos](https://arxiv.org/abs/2612.25745) | 该论文提出 Web-VLA，通过自动化筛选流程从150万小时野外互联网第三人称视频中提炼出8.5万小时带有显式动作监督的数据，证明互联网视频可为通用视觉-语言-动作模型的预训练提供有效且互补的监督信号。 |
| [^174] | [Numeral Base Determines the Fourier Features of Language Models](https://arxiv.org/abs/2612.25743) | 语言模型学到的数字傅里叶特征（周期性谐波表示）由训练数据的数字进制决定：将预训练语料改写为不同进制后，模型会形成与新进制匹配的谐波族，且通过激活修补实验验证了这些表示位于残差流的特定子空间中。 |
| [^175] | [Learned Rotations for Low-Bandwidth Pipeline-Parallel GRPO](https://arxiv.org/abs/2612.25732) | 该论文提出通过学习正交旋转编码基来压缩流水线并行GRPO中的激活值与梯度通信，在11.46倍压缩比下产生九倍于原始编码基的信息性奖励组，从而实现低带宽网络上大语言模型的高效协作强化学习。 |
| [^176] | [ADAPT-M: Adaptive Observation-Conditioned Priors for Multi-Task Robotic Manipulation](https://arxiv.org/abs/2612.25728) | ADAPT-M 将 CVAE 动作头的固定隐变量先验替换为可从观测中预测隐变量统计量的自适应先验，在无需强化学习的情况下仅凭改变先验就显著提升了多任务机器人操作在 LIBERO 和 RoboTwin2.0 上的监督微调成功率。 |
| [^177] | [A Polynomial Linearly-Convergent Ellipsoid Search Algorithm for Riemannian Optimization on Locally Symmetric Manifolds](https://arxiv.org/abs/2612.25727) | 该论文提出了首个针对局部对称黎曼流形上测地凸优化的多项式复杂度、线性收敛的确定性椭球搜索算法，通过利用局部对称性控制椭球在切空间间转移时的畸变，仅需对数数量的次梯度查询即可达到给定精度，同时满足了公开问题所要求的两项条件。 |
| [^178] | [DesignAgent: Efficient and Adaptive Search Framework for Robot Morphology Design](https://arxiv.org/abs/2612.25718) | DesignAgent提出了一种将LLM战略性推理与语法感知工具的低层次设计操作分离的模型无关智能体搜索框架，通过可测试的设计假设和高层次搜索动作高效地进行机器人形态设计，并发布了统一评估基准DesignArena。 |
| [^179] | [Separating Benign Micro-Slip from Grasp Failure: Cross-Gripper FiLM Tactile-Wrist Fusion and Cost-Aware Reflex Control under Stribeck Contact](https://arxiv.org/abs/2612.25707) | 该论文提出在Stribeck接触条件下区分“良性微滑移”与真正抓取失败，通过跨夹爪的FiLM触觉-腕部融合实现失败检测，并结合代价感知的有界反射控制，在挽救可行滑动的同时降低物体压碎与过度抓握的风险。 |
| [^180] | [Robust Transfer Learning in Likelihood Agnostic Bayesian Regression Models](https://arxiv.org/abs/2612.25706) | 该论文提出了SSTL框架，一种似然无关的贝叶斯迁移学习方法，通过离散尖峰-厚板先验与通用蒙特卡洛算法，在高维回归（包括删失结果情形）中实现比单研究方法更快的收缩速率和更小的信号检测能力，同时统一了不同结果模型下的计算流程。 |
| [^181] | [Property-Aware Molecular Representation Learning for Inverse Molecular Design via Conditional Diffusion Prior VAEs](https://arxiv.org/abs/2612.25694) | 提出条件扩散先验变分自编码器（CDP-VAE），用属性条件化扩散先验替代高斯先验并联合优化编码器、解码器与条件先验，使分子潜在表示学习具备属性感知能力，从而提升逆向分子设计的效果。 |
| [^182] | [ECG-CAST: Pretraining an ECG Foundation Model on Machine-Generated Interpretations](https://arxiv.org/abs/2612.25692) | ECG-CAST证明了利用709,587条心电图的常规机器生成解读作为免费监督信号预训练S4状态空间模型，即可得到一个紧凑且有竞争力的ECG基础模型，尤其在标注样本稀缺的微调场景下提升显著。 |
| [^183] | [What does it cost an AI reviewer to find a bug?](https://arxiv.org/abs/2612.25690) | 在评论数量受限的实际场景下，提高推理努力并不能让 AI 代码审查者发现更多 bug，反而显著增加了每个 bug 的发现成本，低推理努力的小模型性价比更高。 |
| [^184] | [Surviving the Delay Cliff in Continuous Control RL: When Smooth Open-Loop Smith Prediction Beats Recurrent Policies and Neural Filtering](https://arxiv.org/abs/2612.25689) | 该论文发现，在动作延迟叠加观测噪声的真实条件下，采用匹配正则化的平滑开环史密斯预测能最稳健地保持连续控制强化学习策略的性能，显著优于循环策略和神经滤波方法。 |
| [^185] | [Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers](https://arxiv.org/abs/2612.25687) | 微调可以使线性注意力模型依据预先给出的问题对状态进行选择性写入、擦除和衰减，从而在远超预训练上下文窗口的长度上实现问题相关的选择性记忆。 |
| [^186] | [MITE: Mutual Information Tracking with Event Cameras](https://arxiv.org/abs/2612.25667) | 本文提出了基于事件与目标图像块空间亮度梯度之间互信息的事件相机跟踪算法MITE及其无需强度帧的纯事件变体eMITE，通过信息论分析证明了其损失函数更优，在跟踪精度上创造了新的最先进水平，超越了所有非深度学习算法甚至近期的深度学习方法。 |
| [^187] | [Mitigating Representational Bias in Text-to-Image Diffusion Models through Deterministic Taxonomy-Guided Reprompting](https://arxiv.org/abs/2612.25664) | 提出TaxonomicReprompt——一个无需访问权重、无需再训练的提示增强层，通过可编辑统计分类学中带种子的确定性抽样来填补提示词未指定的人口特征，在38,400张图像的评估中显著缓解了文生图扩散模型的种族与性别表征偏见。 |
| [^188] | [Frozen RNA Foundation Models Already Generalize: On-Policy Iterative Refinement with Vizsla](https://arxiv.org/abs/2612.25654) | 提出Vizsla方法，将冻结RNA基础模型的中间层表示与热力学配对概率结合，并通过在线策略迭代精炼让解码器恢复可迁移的折叠模式，从而在不更新模型权重的情况下提升对全新RNA家族二级结构预测的泛化能力。 |
| [^189] | [Length-Sensitive Sample Compression for Finite VC Classes](https://arxiv.org/abs/2612.25653) | 该论文为有限域上VC维为 $d$ 的二元类首次构造了一个对所有样本长度统一的确定性样本压缩方案，其无辅助信息的压缩规模最坏为 $O(d\ln(2+\ln(n/d)))$，并在样本量足够大时改进为 $O_\gamma(d)$，且解码器无需预知样本长度。 |
| [^190] | [A Theory of the Effect of Overparameterization on the Loss of Plasticity in Continual Learning](https://arxiv.org/abs/2612.25645) | 本文针对持续回归任务中的过参数化线性和非线性模型建立了可塑性丧失的理论分析框架，验证了过参数化有助于缓解持续学习中的可塑性丧失问题。 |
| [^191] | [Apriel Agent Preview: Efficient Post-Training for Enterprise Agents](https://arxiv.org/abs/2612.25636) | 在约 12,500 GPU 小时的适度算力预算下，通过 AutoSynthData 任务生成流水线、按难度分阶段训练以及蒸馏与模型合并，将 Gemma 后训练为既保留通用能力又在企业智能体任务上表现更优的开源模型 Apriel Agent。 |
| [^192] | [Learning a Hidden Index Beyond Input-Aware Feature Spans](https://arxiv.org/abs/2612.25634) | 该论文为含有与秩一尖峰正交隐藏目标分量的单指标模型精确计算了有限维目标-协方差谱，据此为核岭回归等标签无关函数跨度给出尖锐的总体逼近界，并证明了PCA初始化监督矩学习器的有限样本保证。 |
| [^193] | [Generative Contextual Ranking: Request-Level Global Optimization of Recommendation Slates](https://arxiv.org/abs/2612.25623) | 提出生成式上下文排序（GCR），通过自回归的请求级列表构建取代传统的独立评分方式，捕捉物品间的冗余、互补和位置依赖等效应，实现推荐列表的全局优化。 |
| [^194] | [In search of a definition of importance: Do attributions capture it?](https://arxiv.org/abs/2612.25620) | 本文通过显式建模归因方法的隐含假设并定义两类重要性贡献，构建了一个将贡献验证与归因评估解耦的框架，发现当前归因方法难以可靠捕捉输入贡献，且归因性能在不同模型行为间存在显著差异。 |
| [^195] | [Residual-Space Programming: Bringing LLMs into Statistical Model Revision](https://arxiv.org/abs/2612.25608) | 提出残差空间编程框架，利用一次反向扫描得到的得分残差来指导统计模型的结构修订，让大语言模型仅通过受限的“盲”调用提出新特征，同时保持显式概率建模与严格的族错误率控制。 |
| [^196] | [Beyond Gaussian and Dirichlet $\beta$-VAEs: Critical Thresholds for the Local Stability of Posterior Collapse](https://arxiv.org/abs/2612.25602) | 该研究推导出一个可在训练前通过谱表达式计算的通用临界阈值β_c，用于判定仿射解码器VAE中后验坍缩解是鞍点还是局部极小值，并将该理论从高斯和狄利克雷模型推广到一般的f-散度正则化情形。 |
| [^197] | [AgentOrdeal: A Reproducible Benchmark for Security Evaluation of Autonomous AI Agents](https://arxiv.org/abs/2612.25601) | AgentOrdeal是一个“先规范、后实现”的可复现AI智能体安全评估基准，通过91个固定安全场景、确定性检测器和严格的一致性校准机制，使安全评估结果可比较、可复现且可引用。 |
| [^198] | [Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models](https://arxiv.org/abs/2612.25599) | 该研究发现循环语言模型的多次循环并不对应推理步骤——大多数循环只是在细化已有预测而非改变它，推理准确率在默认循环次数附近即已饱和，而后期循环承担的是非循环模型在其早期层所完成的表示构建工作。 |
| [^199] | [Certifying and Correcting Silent MCMC Failures: From Variable Selection to Protein Alignment](https://arxiv.org/abs/2612.25593) | 该论文提出利用单个可行配置（“见证”）作为边缘似然的下界来认证MCMC的静默失败（即多条链一致却共同遗漏高概率区域导致的低估），并通过见证划分状态空间、分区运行热力学积分来修正这种低估，成功应用于变量选择和蛋白质接触网络比对问题。 |
| [^200] | [Towards Representative TinyML Benchmarks Through a Systematic Mapping of the Literature](https://arxiv.org/abs/2612.25585) | 通过对2021至2026年间266项高被引研究的系统性文献映射，本文发现现有TinyML基准未覆盖传感器时间序列和卷积网络以外模型等新兴研究方向，并据此提出未来基准修订的候选工作负载，同时公开了数据与脚本。 |
| [^201] | [SafeServe: Securing LLM Agents via Introspective Serving](https://arxiv.org/abs/2612.25579) | SafeServe提出了一种内省式LLM服务运行时，将隐藏状态和页级注意力作为一等信号在线暴露出来，使运维人员能够编程实现自定义防护机制，从而可靠且高效地防御LLM智能体面临的间接提示注入等攻击。 |
| [^202] | [A Benchmark of Knowing Unknown Things in Multi-Modal Sensor Streams](https://arxiv.org/abs/2612.25570) | 该论文提出了KnUT——一个多模态、基于序列的基准测试，用于评估动态驾驶场景中的分布外（OoD）感知与跟踪，其分布外实例在相机与LiDAR模态间及时间维度上均可一致识别。 |
| [^203] | [Dual-Null LoRA: Decoupling Fine-Tuning Updates from Safety Alignment](https://arxiv.org/abs/2612.25563) | 该论文提出双零空间LoRA（Dual-Null LoRA），通过将LoRA适配器初始化在模型激活与梯度的近似零空间中，消除训练样本与提示之间的eNTK耦合，从而在LoRA微调过程中保护大语言模型的安全对齐不被破坏。 |
| [^204] | [Interpretable Models for Reinforcement Learning in Constrained Control](https://arxiv.org/abs/2612.25553) | 该论文提出将具有非光滑内部相互作用和凸状态约束的微分形式随机变分不等式（SVI）作为可解释动力学框架，并开发了Joint和Split两种规划器，用于构建约束控制系统中基于模型的强化学习反馈策略。 |
| [^205] | [Motor Imagery EEG Signal Classification Using Machine Learning for Brain-Computer Interfaces: A Comparative Analysis](https://arxiv.org/abs/2612.25547) | 本文在统一处理框架下对CNN、LSTM、EEGNet、混合CNN-LSTM、随机森林和SVM六种模型用于脑机接口运动想象脑电信号分类进行了系统比较，发现混合CNN-LSTM模型在所有评估指标上均表现最优。 |
| [^206] | [Joint Routing and Reasoning-Budget Optimization for Heterogeneous LLM Services](https://arxiv.org/abs/2612.25546) | 该论文针对异构LLM推理服务，将服务器建模为M/G/1队列，提出一种联合优化静态路由概率与各任务类型推理令牌预算的交替优化方法，在非凸问题下保证每次迭代可行且效用单调不减，从而在响应准确率与系统延迟之间取得最优权衡。 |
| [^207] | [Count the Books, Not the Words: Scaling Laws for Neural PDE Surrogates in Physics](https://arxiv.org/abs/2612.25545) | 该研究发现神经PDE代理模型并不遵循语言模型的Chinchilla缩放定律：通过加宽模型增加的参数在约38M参数后就不再降低误差（在所有训练集规模下均如此），而通过加深模型增加参数仍能带来7%至9%的适度误差改善。 |
| [^208] | [Sixteen electrodes approximate full-vest electrocardiographic imaging in real-world clinical recordings](https://arxiv.org/abs/2612.25537) | 研究提出位置查询掩码自编码器（PosQ-MAE），仅用16个已知位置的电极即可在真实临床记录中近似约250电极全背心的心电成像效果，激动标测误差在2毫秒以内，有望大幅降低ECGi的成本和应用门槛。 |
| [^209] | [Stable Sample Compression and Recursive Teaching at Finite Littlestone Dimension](https://arxiv.org/abs/2612.25536) | 本文证明了对于VC维为 $d$ 且Littlestone维数有限的二元假设类，稳定标记样本压缩与有限类递归教学具有公共上界 $O(d\log^3(2+\ell/d))$，并通过查询树构造给出证明，同时将稳定性与排序要求成功分离。 |
| [^210] | [Induced Correlation Mixture-of-Experts in Federated Fusion](https://arxiv.org/abs/2612.25509) | 该论文提出一种后训练阶段的诱导相关性混合专家方法，通过在MoE门控网络损失函数中加入相关性感知正则化项来惩罚同时选择高度相关的专家，从而在无需共同训练的联邦等隐私受限环境中提升专家多样性与预测质量。 |
| [^211] | [Boundary-to-Grid Multiscale Operator Learning for Varying Domains and Boundary Conditions](https://arxiv.org/abs/2612.25505) | 本文提出边界到网格多尺度算子（BGMO），利用弧长加权的局部模板将不规则的边界位置、法向与数值信息编码到规则计算网格上，并通过多尺度卷积网络学习边界条件的非局域响应，从而在变化的计算域和边界条件下求解泊松问题，平均解误差低于BG-FNO等现有方法。 |
| [^212] | [Motive, Opportunity, and AI as the Means](https://arxiv.org/abs/2612.25494) | 本文提出一个从动机到成功的危害分析框架，阐明AI的“能力提升”效应如何帮助个体跨越知识、规划等关键能力阈值，从而不成比例地放大潜在危害，尤其适用于评估犯罪活动中的AI风险。 |
| [^213] | [Reusable density control for inverse materials design with autoregressive models](https://arxiv.org/abs/2612.25489) | 该论文提出了一种晶胞优先的质量预算框架，通过在自回归解码过程中应用局部最小KL散度矩投影来动态引导元素选择，使单个训练好的模型无需重新训练即可重复用于多个目标密度请求，将候选结构平均密度误差降低70.5%，并在保持密度精度的同时将成分多样性从22.8%提升至37.1%。 |
| [^214] | [Automating a Content-Analysis Codebook for Bodily Exposure in Brand Imagery: Post-Grouped Splits, Codebook-Aligned Person Gating, and Held-Out-Brand Evaluation](https://arxiv.org/abs/2612.25484) | 该研究将传播学中测量身体暴露程度的四级人工编码本（改编自Soley-Reid裸露量表）自动化应用于4,005张Instagram品牌图像，其核心创新在于按帖子分组的数据划分、遵循“最暴露人物”规则的人物门控机制，以及在留出品牌上的严谨评估协议。 |
| [^215] | [Agentic Red-Teaming for Cyber Fraud Defense: Adversarial Simulation with LLM-Driven Adaptation](https://arxiv.org/abs/2612.25475) | 该论文提出了一种LLM驱动的红蓝对抗模拟框架，红蓝LLM智能体在模拟账户接管场景中交替自适应更新策略，实验表明攻击者自适应可使盗窃率提高19.6个百分点、防御者自适应可降低17.2个百分点，为主动式网络诈骗防御提供了新范式。 |
| [^216] | [Geometry-Conditioned Post-Training: Teaching Diffusion Priors to Use Exact Measurement Geometry in Inverse Problems](https://arxiv.org/abs/2612.25473) | 提出几何条件后训练方法，利用已知测量几何引导网络计算与预测监督的分配，使预训练扩散模型在有限预算下高效适应线性逆问题并实现跨算子复用。 |
| [^217] | [Can LLMs Plan Without PDDL Post-Training?](https://arxiv.org/abs/2612.25471) | 本文利用开放的训练流水线，直接在未修改的基准上检验大语言模型在经典规划上的提升究竟需要多少PDDL特定的后训练。 |
| [^218] | [SkipStop: Self-Distilling Whether and How Long to Think without a Verifier](https://arxiv.org/abs/2612.25461) | SkipStop将思考长度建模为停止时间，利用模型自身的冻结副本作为教师进行自我蒸馏，在无需答案验证器的情况下同时学会是否思考以及思考在何处可以停止。 |
| [^219] | [Multi-Shift Consensus Distillation for Single-Model Inference](https://arxiv.org/abs/2612.25458) | MSCD通过类别特定教师模型的加权共识蒸馏，将多个损坏类别的测试时自适应能力整合到单一学生模型中，避免了多模型部署，并在24个设置中的22个实现平均4.03个百分点的性能提升。 |
| [^220] | [ATTRACK: Attribution-based Taint Tracking with Provable Bounds for Agent Security](https://arxiv.org/abs/2612.25451) | 该论文提出ATTRACK防御方法，通过引用检查和基于删除重评分的影响测试来追踪不可信内容对语言模型智能体工具调用的影响，以可证明的界限阻止间接提示注入攻击。 |
| [^221] | [ISACMoE: Modality-Specific Expert Adaptation with CSI-Anchored Selective Fusion for Multimodal Wireless Inference](https://arxiv.org/abs/2612.25446) | ISACMoE提出了一种多模态无线推理架构，通过冻结的异构预训练骨干网络、模态专属残差专家自适应以及以信道状态信息（CSI）为锚点的选择性融合机制，将雷达和激光雷达等感知信息有效整合到无线推理中。 |
| [^222] | [Hindsight Process Reward Modeling for Reinforcement Learning of Multi-turn LLM Agents](https://arxiv.org/abs/2612.25436) | 提出事后过程奖励模型（HPRM），通过修改注意力掩码使每步评分token在单次前向传播中读取完整轨迹，消除了事后标注与PRM读取方式之间的不匹配，从而提升多轮LLM智能体强化学习的效果。 |
| [^223] | [A Laboratory Model for Studying a Simplified Transformer](https://arxiv.org/abs/2612.25429) | 本文提出一个去除了softmax注意力和归一化层的简化Transformer实验室模型，并在循环二进制文本的模体查找问题上给出显式解，以剖析位置注意力与前馈网络如何协同工作。 |
| [^224] | [Capturing High-Frequency Features Using HF-Boost Based Spectrally Adaptive Physics-Informed Neural Networks](https://arxiv.org/abs/2612.25426) | 提出HF-Boost频谱自适应PINN训练策略，通过监测傅里叶频带中的PDE残差并动态提高损失权重，显著提升了神经网络对高频特征的捕捉能力。 |
| [^225] | [Auditing Backdoors in Quantum Learning Models with Queries and State Copies](https://arxiv.org/abs/2612.25424) | 本文提出了买家通过查询模型或测量量子态副本来审计量子学习模型后门的方法，证明当提供者对所有副本施加共享伪随机相位函数时基于格的后门不可检测，而当规范固定公开参考态时，投影测量即可按每副本至少 $1-2\beta$ 的概率拒绝后门副本。 |
| [^226] | [Entity J-Space Is an Output Interface, Not the Consumer-Independent Code at the Memory Position](https://arxiv.org/abs/2612.25419) | 该论文利用LateBind任务设置了一个输出空间未参与定义J空间的“留出消费者”，证明语言模型记忆位置上的实体J空间并非独立于消费者的共享工作空间编码，而只是面向词汇输出的读出接口。 |
| [^227] | [A Closed-Form Per-Frequency Variance Term for the Ancestral Sampler of Blurring Diffusion](https://arxiv.org/abs/2612.25401) | 该论文为模糊扩散模型的祖先采样器提出了一种逐频率的闭式方差修正项，无需额外训练或网络评估即可使每一步反向采样精确匹配模型的反向转移分布。 |
| [^228] | [SegFactuals: Formalising and Generating Counterfactual Explanations for Semantic Segmentation](https://arxiv.org/abs/2612.25396) | 本文提出了SegFactuals——首个针对语义分割的物体级反事实解释方法，通过分割器梯度引导现成图像修复模型仅重绘目标物体，以模型无关、无需训练的方式生成直观且可操作的物体级反事实解释。 |
| [^229] | [Magnitude-preserving Discriminators Enable Efficient GANs](https://arxiv.org/abs/2612.25388) | 该论文发现判别器激活幅值的剧烈增长是导致GAN训练中FID停滞的隐藏病理，并通过重新设计判别器以统计上保持激活幅值，在无需预训练判别器特征的情况下实现了高效的GAN训练。 |
| [^230] | [Neural Posterior Inference by Bayesian-Informed Losses](https://arxiv.org/abs/2612.25367) | 该论文提出了一种无需真实标签、以贝叶斯信息损失函数训练的确定性深度学习框架，能够同时学习后验均值与后验协方差，并推广到非线性逆问题的MAP估计，实现了约60 dB的重建PSNR且与传统迭代求解器结果高度一致。 |
| [^231] | [Exploring Hardware Support for Ternary LLMs in CPUs](https://arxiv.org/abs/2612.25365) | 本文提出在开源RISC-V处理器Rocket中实现一个轻量级专用功能单元，以原生执行三值（约1.58比特权重）大语言模型推理，避免软件解包开销并降低内存带宽压力。 |
| [^232] | [RoVeRSI: Rolling-Verified Recursive Self-Improvement from Noisy Feedback in Batched Data Streams](https://arxiv.org/abs/2612.25282) | 本文提出RoVeRSI方法，通过滚动验证机制，使AI智能体能够在批量数据流中利用日常交互产生的噪声反馈实现持续的递归自我改进，而无需昂贵的人工审查。 |
| [^233] | [Zero Entropy Speculative Decoding](https://arxiv.org/abs/2612.25280) | 提出零熵投机解码，通过固定随机采样比特使目标模型生成过程确定化并以此构建草稿树，其精确解码算法ZE在Muse Glimmer 30B上实现了比DFlash-2高1.15倍的解码吞吐量。 |
| [^234] | [Biological Realism in Spiking Neural Networks: Receptive Fields, Reward-Modulated Plasticity, and Prediction Reliability](https://arxiv.org/abs/2612.25274) | 本文通过在四个图像数据集上的系统实验检验了脉冲神经网络中生物真实性特征的实际价值，发现基于初级视觉皮层的感受野在无监督学习中始终优于随机连接，而奖励调制可塑性在监督学习中始终优于冻结权重网络。 |
| [^235] | [Inverse Grounding Under Attack: The Recurrent State of VLMs as a Security Surface](https://arxiv.org/abs/2612.25271) | 论文揭示视觉语言模型读取外部边界框的“逆向定位”构成安全攻击面——攻击者仅篡改四个坐标即可使Qwen3.5-9B的ANLS从0.83跌至0.41，且模型内部无信号可判别框内容真伪，故提出利用混合架构线性注意力层的显式循环状态在模型内部实施防御。 |
| [^236] | [Decodable Is Not Clusterable: Lessons from Self-Supervised Spike Sorting](https://arxiv.org/abs/2612.25262) | 该研究发现线性探测准确率几乎相同的自监督尖峰表示，在无监督聚类分拣性能上可相差十七倍，并据此提出以神经元为中心的通道标记、位置增强和仅尺度防坍缩（VICReg）目标等设计，使神经元的尖峰在探针漂移和低信噪比下保持可聚类性。 |
| [^237] | [Learning to Coexist: Asymmetrically Constrained Multi-Agent Reinforcement Learning for Conflicting Applications in Open RAN](https://arxiv.org/abs/2612.25260) | 提出ACCORD，一种去中心化多智能体强化学习方法，将Open RAN中节能与负载均衡两个目标冲突应用的共存形式化为非对称约束马尔可夫博弈，使各应用能从网络实际效应中学习协调控制决策，从而避免服务降级并实现共存。 |
| [^238] | [Dynamic LLM Routing: When to Admit a New Model?](https://arxiv.org/abs/2612.25237) | 该论文提出了双证据接纳过滤器（E²-Filter），通过结合池历史证据与自模拟证据来决定是否将新大语言模型接入动态路由系统，从而避免因错误接纳新模型而降低系统整体准确率。 |
| [^239] | [EnterpriseSaga: A Billion-Token Benchmark for Evidence Retrieval and Reasoning over Evolving Enterprise Knowledge](https://arxiv.org/abs/2612.25235) | 提出了EnterpriseSaga——一个基于合成B2B SaaS公司的十亿级令牌企业证据检索与推理基准，通过粗到细企业模拟框架和问题条件增强机制生成跨18个月、12个系统的966个问题，并证明重排序与迭代搜索可提升回答质量但全语料性能仍面临挑战。 |
| [^240] | [Single-Pass Neural Inversion of a Weak Difference Signal for Chip-Scale Spectropolarimetry](https://arxiv.org/abs/2612.25232) | 本文提出轻量级神经网络PolarLiteNet，通过单次前向传播直接从弱差分信号反演部分偏振光谱，替代传统计算密集的两阶段最小二乘解码器，从而大幅降低计算成本并避免阶段间误差传播。 |
| [^241] | [Energy-Constrained 3D UAV Trajectory Optimization over Multi-Access Channels via Penalty Barrier Hybrid Action Deep RL](https://arxiv.org/abs/2612.25228) | 本文提出了一种基于惩罚障碍混合动作的深度强化学习方法，在能量约束下优化三维无人机轨迹，通过多接入信道对分散的传感器组进行及时数据收集，以最小化信息年龄。 |
| [^242] | [Zero: Programming Long-Horizon Mathematical Research Across Agents and Tools](https://arxiv.org/abs/2612.25223) | ZERO 提出了一个将长期数学研究表示为可执行工作流的新框架，由元智能体构建修订、在多智能体与数学工具间执行，成功证明了开放离散装箱实例的最优性并推进了几乎着色等问题的最先进水平。 |
| [^243] | [BIE-guided Fourier neural operators for targeted subsurface inference from surface measurements](https://arxiv.org/abs/2612.25220) | 该论文提出一种边界积分方程引导的傅里叶神经算子学习框架，通过将背景波传播与目标内部响应分离并限定物理可容许的恢复范围，实现了仅凭地表测量数据稳定重建地下局部目标的内部弹性动力学场。 |
| [^244] | [Heat Resilience in Sight: Climate-Conditioned Thermal Affordance of Streetscapes Across Cities and Seasons](https://arxiv.org/abs/2612.25211) | 该研究提出HRIS框架，以香港夏季为参照将UTCI月度气候需求映射到街景热供给能力量表上，并定义供给减去需求的街道景观热韧性指标（SHR），从而实现了跨城市、跨季节可比较的街道尺度热韧性评估。 |
| [^245] | [A Self-Improving Rubric-Generation Agent for Machine Learning Paper Reproduction](https://arxiv.org/abs/2612.25198) | 该论文提出了一种无需人工设计提示词、能够从经验中自我改进的评分标准生成智能体，通过在固定模型权重下由编辑器迭代修订共享生成策略，并经综合目标的验证门控筛选，自动化生成用于评估机器学习论文复现的层次化评分标准。 |
| [^246] | [Attention-based Routing for Interpretable Multimodal Brain Encoding](https://arxiv.org/abs/2612.25194) | 提出MM-BEAR框架，通过交叉注意力机制将多模态信息在大脑中的整合建模为可学习的路由问题，实现了更可解释的多模态大脑编码。 |
| [^247] | [DarkPattern Teaming: Adaptive Discovery of LLM Dark Patterns in Multi-Turn Conversations](https://arxiv.org/abs/2612.25191) | 提出DarkPattern Teaming框架，通过跨24种用户需求与日常场景组合模拟多轮对话、逐轮检测并自适应选择后续模拟条件，高效发现仅在多轮交互后才显现、依赖用户情境的大语言模型操纵性“暗模式”，相比基线多检出22.1%的标记对话且人工盲评确认率达90%。 |
| [^248] | [Decoupled Schur Allocation: A Two-Channel Bridge between Risk Parity and Minimum Variance](https://arxiv.org/abs/2612.25190) | 该论文提出“解耦舒尔分配”这一双参数递归框架，通过两条独立通道分别控制风险度量变形与目标残差化，在数学上证明了其能精确恢复风险平价与最小方差两个极端端点，并刻画了预算归一化失效的条件及组合的仅做多性质。 |
| [^249] | [A Hybrid AI Architecture for Cardiac Arrest Early Warning Using Multimodal Foundation](https://arxiv.org/abs/2612.25180) | 该研究提出了一种混合AI架构，将多模态基础模型驱动的风险预测、确定性临床规则与自主监控智能体相结合，可提前1、6和24小时预测心脏骤停风险。 |
| [^250] | [AlignDiag: Stage-Aware Multi-Source Diagnosis for Cross-Hardware Training Migration](https://arxiv.org/abs/2612.25179) | 本文提出了首个面向大模型跨硬件训练迁移的分阶段多源诊断框架AlignDiag，通过基于契约的证据库区分噪声、允许漂移与受控故障，并以半自动化方式选择角色感知规则，从而可靠地将合法的数值差异与实质性错误及其来源与下游效应分离开来。 |
| [^251] | [Does Performance on Educational Tasks Depend on LLMs' Math Ability?](https://arxiv.org/abs/2612.25177) | 论文提出GradeDescent方法，通过逐级移除预训练模型的数学能力发现：面向学生的教育任务表现与模型数学能力的相关性主要在数据稀缺时显著，充分微调后各模型表现趋同，表明教育任务所需的技能与数学解题能力不同。 |
| [^252] | [Early Reactive Jamming Detection in LoRaWAN for Resource-Constrained Gateways](https://arxiv.org/abs/2612.25173) | 本文提出一种直接基于原始IQ信号的轻量级机器学习框架，能够在计算、内存受限的LoRaWAN网关上利用短观测窗口实现反应式干扰的早期检测，并通过训练后量化进一步优化推理效率。 |
| [^253] | [Local Cost Observable Circuits for Loss Signal Supervision in Quantum Siamese Networks](https://arxiv.org/abs/2612.25171) | 提出一种局部成本监督的量子孪生网络架构，通过开关控制的局部可观测量模块和加权聚合电路，仅需单次电路运行即可同时估计局部与全局成本项，在BindingDB药物-蛋白质相互作用基准上无需量子后经典头部即显著提升了对未见蛋白质的泛化性能。 |
| [^254] | [From Population Patterns to Individual Insights: Predicting and Interpreting School Withdrawal with Machine Learning](https://arxiv.org/abs/2612.25168) | 该研究开发了一个将机器学习预测建模与新型核密度估计（KDE）可解释性方法相结合的框架，利用多维心理数据对心理困扰学生的休学状态实现了标准化且个性化的预测与解释。 |
| [^255] | [Calibrating Agentic LLMs for Clinical Prediction](https://arxiv.org/abs/2612.25160) | 提出C²Align框架，通过条件性理论分析并协同对齐任务同质LLM智能体集成与工具增强智能体两个互补分支，在保持甚至提升判别性能的同时，显著优化智能体大语言模型在临床预测中的校准性能。 |
| [^256] | [When chance is hard to beat: exact permutation nulls and degenerate baselines for bearing fault diagnosis and remaining useful life](https://arxiv.org/abs/2612.25159) | 本文通过枚举小规模轴承数据集上所有可能的标签排列来构建精确置换零假设，揭示了许多诊断模型的表现仅相当于随机水平、深度基线实际学到的是轴承个体身份而非故障特征，从而为小样本故障诊断与寿命预测研究提供了严谨的评估基准。 |
| [^257] | [Physics-supervised Convergent Born Neural Operators for Full Waveform Modeling and Inversion](https://arxiv.org/abs/2612.25158) | 该论文提出物理监督收敛玻恩神经算子（CBNO），通过最小化收敛玻恩级数（CBS）不动点偏差来学习波场映射，摆脱了对成对波场标签和预计算目标波场的依赖，并利用频率分区的Axial-AFNO专家网络支持宽带预测，从而加速全波形建模与反演。 |
| [^258] | [Vector length shifts MTEB classification rankings under a fixed-penalty probe](https://arxiv.org/abs/2612.23818) | 该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。 |
| [^259] | [Saturn: the frontier time-series foundation model for physical systems](https://arxiv.org/abs/2612.23735) | 该论文推出了面向物理系统的CAFE基准，首次在46个公开数据集上统一评估时间序列基础模型的冻结表示对运行工况识别、漂移检测与事件预测三类问题的编码能力，并发布了前沿物理系统时间序列基础模型Saturn。 |
| [^260] | [B-PAC: Training Ten Million Logic Gates Without Real Numbers](https://arxiv.org/abs/2612.23184) | B-PAC提出了一种无需浮点权重的纯离散{0,1}训练方法，通过布尔传播、候选编辑评分与整合机制，首次将可训练的逻辑门网络规模扩展到一千万门级别。 |
| [^261] | [GaussW: Momentum with Per-Weight Step Sizes from the Weight Distribution](https://arxiv.org/abs/2612.23077) | GaussW 提出了一种利用权重在张量中自身位置（z 分数）通过高斯函数调节逐权重步长的动量优化器，虽然探索性实验显示其验证损失优于 AdamW，但预先设定的严格确认实验未能证实其相对 AdamW 的优势（不过在三项任务上均稳定优于动量 SGD）。 |
| [^262] | [Same Market, Different Pixels: Can Invariance Training Repair Financial Vision Models?](https://arxiv.org/abs/2612.22999) | 该论文首次系统量化了K线图渲染风格差异对金融视觉模型波动率预测的干扰，并通过对比多种风格增强与一致性正则化等不变性训练方法，探索如何让模型对相同市场的重新渲染保持预测稳定。 |
| [^263] | [Chain-of-Thought Reliance does not Guarantee Monitorability](https://arxiv.org/abs/2612.22997) | 本文首次系统实证研究发现，提高任务难度和思维链依赖性并不能保证模型的可监控性，在某些情况下甚至会使其降低多达30个百分点。 |
| [^264] | [Where Does Forgetting Live in Actor-Critic? Component-Wise Diagnosis and Targeted Protection in Continual Reinforcement Learning](https://arxiv.org/abs/2612.22921) | 该论文通过组件级诊断发现持续强化学习中actor-critic智能体的遗忘并非均匀分布（价值网络值误差最先上升、策略分歧随后出现、共享表示仍保留旧任务信息），并提出COMPASS方法实现组件级的针对性保护。 |
| [^265] | [Inverse Folding with Assignment Flow Matching](https://arxiv.org/abs/2612.22708) | 提出InverseFlow，一种基于分配流匹配并行更新所有残基的逆折叠方法，相比LigandMPNN显著提升天然序列恢复率和复折叠率，同时将GPU生成时间缩短至三分之一。 |
| [^266] | [Encode to Decode: Scalable Knowledge Graph Foundation Models from Embedding Models](https://arxiv.org/abs/2612.22051) | 本文提出首个面向超关系知识图谱的生成式表示学习方法MUZE，通过掩码离散扩散技术引入“事实生成”新任务，能够从任意掩码的查询中补全或从零生成完整事实。 |
| [^267] | [Keep Feeding: Accelerating AI Agents via Rolling-Horizon Action Speculation](https://arxiv.org/abs/2612.20946) | 本文提出RH-Spec调度器，通过时间滚动窗口与空间分支列表救援取代孤立的推测轮次，增强起草与验证的重叠，充分挖掘跨轮并行性，从而加速基于LLM的智能体的任务执行。 |
| [^268] | [One Model, Two Verdicts: When GRPO Sharpens and When It Expands, Measured Against Exact Luck Baselines](https://arxiv.org/abs/2612.19439) | 本文利用精确的运气基线在Countdown任务上证明，GRPO的作用取决于输出格式：仅输出答案时它会坍缩到单一答案、只锐化而不拓展能力，而使用推理提示时则能提升整条pass@k曲线、实现真正的能力拓展。 |
| [^269] | [Beyond the Reward Curve: Profiling and Predicting the Systems Cost of RL Post-Training](https://arxiv.org/abs/2612.19411) | 该论文通过对243次Qwen3运行的系统实验，剖析并预测了RL后训练的系统成本，发现算法选择是成本的主导因素，且请求空闲率更低并不意味着训练更快。 |
| [^270] | [From Diffusion to Real Time: A Character-Agnostic Recipe for Distilling Audio-Driven Talking-Head Video into Small Autoregressive Avatars](https://arxiv.org/abs/2612.18661) | 该论文提出一种与角色无关的蒸馏配方，将音频驱动的扩散模型教师渲染结果压缩为仅 6.6M 参数的自回归模型，可仅凭语音实时生成 416x720 的说话人头像视频，达到约 13 倍实时速度，且无需关键点、3D 模型或逐角色调优。 |
| [^271] | [The Agreement Trap in Human-AI Decision-Making](https://arxiv.org/abs/2612.17588) | 该论文揭示了两阶段人机选拔流程中的“一致性陷阱”：即使算法筛选器与人类专家各自都能准确预测候选人质量，二者之间的过度一致仍会使整体选拔质量劣于随机初筛，并通过解析模型刻画了区分利弊的临界一致性阈值。 |
| [^272] | [FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs](https://arxiv.org/abs/2612.15379) | 本文通过系统的位翻转故障注入实验揭示了不同FP4量化方案的故障敏感性，并提出FR-FP4——一种无需引入ECC等高开销机制即可在模型精度、数值保真度与容错能力之间取得平衡的容错FP4量化格式。 |
| [^273] | [The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks](https://arxiv.org/abs/2612.14542) | 该论文提出了一个精度自适应编译器和符号验证方法，可将sigmoid等非线性激活编译为容错量子电路，相比查找表方法减少4.5-14倍的Toffoli门成本和约880倍的量子比特开销，同时保持与浮点计算几乎等效的精度。 |
| [^274] | [A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems](https://arxiv.org/abs/2612.14007) | 提出DEC-MEM——一种有原则依据的去混淆记忆机制，当研发回合出现负面结果时通过反事实探查识别“假阴性假设”，避免ML工程师智能体因混淆因素错误淘汰有效研究假设。 |
| [^275] | [How Predictable Is Expert Routing in MoE Models?](https://arxiv.org/abs/2612.13265) | 该论文提出统一框架量化 MoE 模型专家路由的可预测性，发现下一 token 约 90% 的专家激活可预测但随解码步数迅速衰减至 18%，且训练的预测器可恢复约一半的短期可预测性。 |
| [^276] | [VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits](https://arxiv.org/abs/2612.13263) | 该论文提出仅6.31亿参数的紧凑翻译模型VoxNexus-MT-0.6B，通过结构压缩与量化感知训练实现33种语言的强大多对多翻译，性能超越参数量高达20亿的主流开源模型，其新颖的1.016比特MLP权重SPT1格式在极端压缩下仍保留大部分翻译质量。 |
| [^277] | [SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents](https://arxiv.org/abs/2612.12436) | SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。 |
| [^278] | [What Learned KV-Cache Compensation Actually Repairs](https://arxiv.org/abs/2612.11620) | 本文提出CalKV补偿方法，并通过实验证明联合校准的学习型KV缓存补偿修复的主要是与被丢弃内容无关的系统性偏移，因此相同大小的无统计信息适配器即可达到同等效果。 |
| [^279] | [Post-training LLMs could have parameter updates with power-law decayed spectra under Hadamard division](https://arxiv.org/abs/2612.11315) | 研究发现后训练LLM的参数更新是高秩的，但其与预训练参数逐元素幂的Hadamard除法呈现幂律衰减谱（衰减指数大于3），据此提出了HaFT方法。 |
| [^280] | [Recursive Task Evolution: Learner-Guided Task Construction for Terminal Agents](https://arxiv.org/abs/2612.10994) | 提出递归任务演化（RTE）方法，通过分析智能体在现有任务中的失败尝试和中间状态，自动进行技能嫁接与状态嫁接来迭代构建新训练任务，从而针对性地强化智能体短板并提升其在终端任务基准上的表现。 |
| [^281] | [RSI4S-Bench: Benchmarking Recursive Self-Improvement for Science](https://arxiv.org/abs/2612.10785) | 该论文提出了RSI4S-Bench，首个在五个科学领域的48个研究项目中系统评估AI递归自我改进能力的基准测试，涵盖改进研究程序、Meta Agent自我修改以及进化智能体跨任务迁移三个层级。 |
| [^282] | [Rarity is Specificity: A Zipf Scaling Law of Context for Rare Words in Large Language Models](https://arxiv.org/abs/2612.09209) | 该论文发现词的主题特异性随频率排名呈Zipf幂律增长（约r^0.25），并证明大语言模型在其内部表征中编码了这一稀有词上下文规律。 |
| [^283] | [Krum, the Library: Automated Byzantine Machine Learning Experiments in Python with Orchestration](https://arxiv.org/abs/2612.08270) | Krum 是一个基于 PyTorch 的开源 Python 库，用于拜占庭容错分布式机器学习实验，其核心创新在于编排层能够自动化管理参数扫描、追踪实验指标并生成可分析的结果表。 |
| [^284] | [Charge and spin inconsistencies limit size extrapolation in machine-learned potentials](https://arxiv.org/abs/2612.07113) | 该论文发现九种主流机器学习原子间势均存在电荷与自旋的尺寸一致性违反，加入中性分子片段时电离能预测误差可达数eV至数百eV，其根源在于模型对整数电荷处能量斜率不连续性的低估，且该误差可从孤立分子性质定量预测。 |
| [^285] | [Robust Site-Specific Learning for Cellular Positioning Using Digital Twins](https://arxiv.org/abs/2612.04913) | 该论文提出利用数字孪生（基于3D地图）生成合成训练数据，并结合对传播路径施加扰动的高效数据增强方法，解决了城市蜂窝网络定位中标注数据稀缺的难题，从而训练出鲁棒的特定站点定位模型。 |
| [^286] | [Superposition and Adversarial Robustness Under Controlled Scale](https://arxiv.org/abs/2612.00222) | 通过控制激活值尺度并采用预注册决策规则，本研究证明对抗训练导致“叠加”度量下降是尺度假象，而有效特征计数在缩放后依然上升，说明尺度因素混淆了以往关于对抗训练与模型可解释性关系的结论。 |
| [^287] | [Non-nested least-squares model averaging: oracle improvement and adaptive candidate model construction](https://arxiv.org/abs/2611.40981) | 本文提出残差化模型平均重要性（RMAI）与逐步纳入候选的预言机路径分析，精确刻画了非嵌套最小二乘模型平均相对于模型选择的三种渐近改进情形，并证明在相关设计下少量候选模型即可保留全子集平均预言机增益中非消失的比例。 |
| [^288] | [Sharp Prediction Regret under Information Restriction: Canonical Losses and Singular Limits](https://arxiv.org/abs/2611.39598) | 该论文在未解析波动幅度与概率过渡层宽度同时趋于零的联合奇异极限下，为严格真规范损失下的二元预测推导出最小值仅依赖阈值分布前两阶矩的精确积分阈值—损失恒等式，并沿任意联合路径建立了尖锐的渐近遗憾等价与渐近最优的显式校准。 |
| [^289] | [Semantic Apertures: Recognizing Structure Under Competing Visual Content](https://arxiv.org/abs/2611.39184) | 该论文提出了“语义光圈”基准数据集，用于评估当目标物体的轮廓孔径透过浓雾暴露无关场景内容时的结构识别能力，发现现有视觉模型在此类竞争性视觉内容下准确率大幅崩溃，而人类识别准确率仍可达69.83%。 |
| [^290] | [CEFIRA: Modular Correlation-Aware Ensemble for VNF Performance Forecasting in Computing Continuum](https://arxiv.org/abs/2611.36441) | CEFIRA通过模块化设计联合建模VNF内部指标相关性、VNF间拓扑依赖以及故障感知门控机制，实现了计算连续体中更贴近真实场景的VNF性能与资源需求准确预测。 |
| [^291] | [Gradient Orthogonalization: Optimality Thresholds and One-Step Gain Gaps](https://arxiv.org/abs/2611.35745) | 该论文刻画了梯度正交化更新（对矩阵梯度所有奇异方向采用相同步长）恰好最优所需的位移惩罚阈值——由梯度谱决定、量级为 $(1+\|T-I\|_F)/\sqrt{\det T}$——并量化了在固定惩罚下正交化所放弃的单步增益差距。 |
| [^292] | [Dynamic Duos for Reliable Test-Time Adaptation: Two Models are Better than One](https://arxiv.org/abs/2611.35347) | 提出动态双人组方法，通过基于无标签可靠性估计的门控机制动态加权大小模型配对，并在检测到成员崩溃时将其重置回源权重，从而实现更可靠、开销极低的测试时适应。 |
| [^293] | [Evaluation and Restoration of Safety in Reasoning-Tuned LLMs](https://arxiv.org/abs/2611.33515) | 本文揭示了一个反直觉的发现——增强推理能力会在所有模型家族中显著提高大语言模型的不安全输出率，并提出了一种将进化策略与后训练防护栏相结合的新方法（ESPG），以有效恢复模型的安全性。 |
| [^294] | [Rethinking Reasoning Effort Training in Large Language Models: On-Policy Distillation or Reinforcement Learning?](https://arxiv.org/abs/2611.32131) | 带长度惩罚的强化学习虽能压缩单一策略的推理长度，却无法联合训练多个推理努力层级；而多教师策略内蒸馏凭借层级特定的训练目标，能够同时实现推理压缩与层级分离。 |
| [^295] | [Joint Language Modeling for In-the-Wild Speech-Scene Generation with Distinct Token Representations](https://arxiv.org/abs/2611.25503) | 提出一种基于大语言模型的框架，利用声源感知的神经音频编解码器从真实场景混合音频中提取差异化对齐的语音与环境Token，并以交错方式联合生成两者，解决了语音与环境声建模混淆及依赖模拟混合数据的问题。 |
| [^296] | [Infinity-Wasserstein Distributionally Robust Principal Component Analysis: Exact Reformulation, Finite-Sample Guarantee, and Efficient Algorithm](https://arxiv.org/abs/2611.23877) | 该论文提出基于无穷范数-Wasserstein 距离的分布鲁棒 PCA 模型，实现了精确的有限维重构、最坏情况分布的显式刻画、有限样本理论保证与高效算法，并揭示其目标函数通过保留经验协方差之外的逐样本残差信息，使分布鲁棒性能够重塑所学的主子空间。 |
| [^297] | [Washout-free synchronization, parameter estimation and uncertainty quantification of echo state networks](https://arxiv.org/abs/2611.20112) | 该论文提出基于集合数据同化的回声状态网络无清洗部署方法，在部分观测、含噪声且低采样率的条件下实现储备池状态与系统的同步，并可推断物理参数、量化预测不确定性以及预测高维混沌系统。 |
| [^298] | [Training Calibrated Conditional Generative Models with a Sample-Only Coverage Loss](https://arxiv.org/abs/2611.15829) | 本文提出了一种仅由样本估计的可微期望覆盖率损失函数，用于训练校准良好的条件生成模型，解决了科学逆问题中不确定性量化的过度自信问题，且无需模型密度可处理或修改架构。 |
| [^299] | [Continuous Horizon Forecasting](https://arxiv.org/abs/2611.13228) | 本文提出连续视界（CH）预测策略，将预测重新定义为连续算子、把预测视界作为查询变量而非索引，在理论上证明了其相对于离散策略的估计方差优势，并通过大规模实验验证了其具有竞争力的精度，同时独特地支持并行推理和对未见视界的插值与外推。 |
| [^300] | [AudioCodex: Streaming Autoencoders for Live Audio](https://arxiv.org/abs/2611.12375) | AudioCodex是一个面向实时生成音频的全因果流式自编码器，通过结合Mean Flow幅度建模与超球面投影等技术，在严格因果性约束下实现了生成与重建质量的最优权衡，为实时交互式流式生成音频应用奠定了基础。 |
| [^301] | [Trajectory Density Ratios under Weak Support: A Survey across the Sciences](https://arxiv.org/abs/2611.11985) | 本文是一篇跨学科综述，系统梳理了轨迹密度比这一统一量在强化学习、分子模拟、气候归因和语言模型后训练等领域的核心作用，并分析了其在支撑薄弱（弱支持）情形下的存在性条件、方差爆炸与无定义等根本性失效问题。 |
| [^302] | [MEDALLION: Manifold Embedding Distillation and Attributions for Low-dimensional Latent InterpretatiON](https://arxiv.org/abs/2611.08767) | MEDALLION提出了一种结合知识蒸馏与神经特征归因的新框架，能够解释任意降维方法（如t-SNE、UMAP）生成的低维嵌入中哪些原始特征起关键作用。 |
| [^303] | [Separation Is a Riesz Energy: How Many Environments Does ICA Need?](https://arxiv.org/abs/2611.06228) | 本文证明在高斯 ICA 中分离某个成分的代价由其在各环境方差签名所对应的 Riesz 2-能量刻画，并据此给出样本复杂度的维度定律：环境数 K=2、3 及 K≥4 时分别需要 d²/n、d·log d/n 与 d/n 量级的样本。 |
| [^304] | [A Universal Policy Wrapper With Guarantees](https://arxiv.org/abs/2611.02888) | 该论文提出 CALF-Wrapper，一种将带保证的后备策略与预训练强化学习策略结合的通用包装方法，通过 critic 估计值在部署时进行策略选择，从而在提升性能的同时提供系统到达并驻留目标集合的理论保证。 |
| [^305] | [Beyond Imputation: Mask-Adaptive Conformal Prediction via Tree Embeddings on General Missing Data Mechanisms](https://arxiv.org/abs/2611.01724) | 该论文提出了一种无需插补的共形预测新框架，通过树嵌入结合原始缺失掩码来表示含缺失值的数据，并学习正则化分位数评分函数，从而自适应不同缺失模式，避免插补掩盖缺失信息并带来额外开销。 |
| [^306] | [VeilFL: Two-Stage Accountability for Anonymous Federated Learning](https://arxiv.org/abs/2611.01082) | 提出VeilFL，一种面向匿名联邦学习的两阶段问责机制，在不泄露参与者身份的前提下链接并追踪其重复故障，仅在故障次数达到公开设定的阈值后才揭示其身份，从而兼顾参与匿名性与可问责性。 |
| [^307] | [MOSAIC: Addressing Disproportionate Task-Modality Dependencies via Modality-Partitioned Gradient Routing](https://arxiv.org/abs/2610.41004) | 提出MOSAIC架构，通过模态分离与模态划分的梯度路由显式建模多任务学习中各任务对特定模态的非对称依赖，在保留单模态表征的同时避免跨模态的梯度干扰。 |
| [^308] | [ParaTTT: Parallelizing Test-Time Training Layers with Deep Memories](https://arxiv.org/abs/2610.38255) | 本文提出 ParaTTT 算法，通过迭代细化内循环梯度轨迹的估计，将任意深度的非线性测试时训练记忆实现分块精确并行化，克服了现有顺序块更新实现速度慢且只能近似的瓶颈。 |
| [^309] | [Stream-Based Active Learning with Cooperative Neural Networks for Data-Efficient Partial Inverse Design: An Automotive Glass Run Channel Case Study](https://arxiv.org/abs/2610.09848) | 该研究提出CoNN-AL框架，将基于数据流的主动学习与协同神经网络-去噪自编码器相结合，利用蒙特卡洛dropout估计预测不确定性并实时筛选最有价值的仿真样本进行标注，在汽车玻璃导槽的部分逆向设计中以远小于90多万总样本的标注量实现了数据高效的逆向设计。 |
| [^310] | [How Inefficient Is Natural Gradient Descent? From Exact Optimality to \Theta ( \sqrt{ \log d } ) Divergence](https://arxiv.org/abs/2610.07228) | 本文提出“低效比”来量化自然梯度下降偏离最短 Fisher–Rao 路径的程度，并证明该比值在三类情形中变化：二次势或一维族精确最优（R=1）、有界偏度族具有与维度无关的界、而尺度族乘积（如高斯协方差和 Gamma 率）的低效比随维度以 Θ(√log d) 增长。 |
| [^311] | [Learning Transferable Policies from Action-free Time Series Through Dynamical Embeddings](https://arxiv.org/abs/2610.03065) | 本文提出一个基于模型的层次化强化学习框架，通过低维动力学嵌入捕捉相关系统间的共享动力学结构，实现从无动作记录中学习可迁移的特定系统控制策略。 |
| [^312] | [Scalable, Transferable Meta-network for Data Selection Requires a Different Loss (and Why the Obvious Choice is Problematic)](https://arxiv.org/abs/2610.02092) | 该论文提出TESS框架，通过引入逐点价值匹配（PVM）这一新损失目标，解决了将选择网络直接嵌入现有元学习数据选择目标时出现的权重抑制、优化不稳定和泛化差的问题，实现了可扩展且可跨数据集强迁移的数据选择。 |
| [^313] | [Q-Learning for Reachability in MEC-Free MDPs](https://arxiv.org/abs/2610.01781) | 提出首个面向无MEC（最大终端成分）MDP可达性问题的无模型Q学习算法Quasar，无需估计转移概率即可渐近收敛到最优策略，并将内存占用从O(|S|²|A|)降至O(|S||A|)。 |
| [^314] | [Interpretable but Fragile? Robustness of Concept Bottlenecks under Geometric-Semantic Perturbations](https://arxiv.org/abs/2609.38625) | 该论文提出了一个基于生成器的统一评估框架，首次将潜空间中的连续几何扰动与概念空间中的离散语义干预区分开来，从经验性与可认证两个层面系统比较概念瓶颈模型与标准分类器的鲁棒性，从而调和了此前相互矛盾的研究结论。 |
| [^315] | [Mutual Information Constrained Chernoff Bottleneck](https://arxiv.org/abs/2609.37994) | 本文提出互信息约束下的Chernoff瓶颈问题，刻画了最优误差指数 $C(R)$ 随速率 $R$ 的变化规律（严格递增至 $H(V)$ 后保持不变、且不必为凹函数），证明 $k+1$ 个输出足以达到最优值，并给出了交替优化算法。 |
| [^316] | [StructRL: Online Structured Reinforcement Learning for Long-Horizon Vision-Language-Action Tasks](https://arxiv.org/abs/2609.36352) | StructRL提出了一种在线强化学习框架，通过将长时程任务分解为可验证的子任务并给予结构化的中间奖励，显著提升了视觉-语言-动作模型在长时程操作任务上的性能。 |
| [^317] | [When Does Dense Retrieval Need Asymmetric Geometry? A Bias-Variance Theory of Shared and Dual Projections](https://arxiv.org/abs/2609.32488) | 该论文建立了低秩双线性评分的偏差-方差理论，证明双（非对称）投影仅在方向信号强度超过额外自由度的估计代价时优于共享投影，并据此提出CARS选择器自动决定密集检索应采用何种投影几何。 |
| [^318] | [SAMBAR: Selective Anchoring via Method of Multipliers for Balanced Knowledge Acquisition and Retention in Vision-Language-Action Models](https://arxiv.org/abs/2609.32108) | SAMBAR通过将持续学习建模为约束优化问题并用乘子法求解，无需访问旧任务演示数据即可在VLA模型微调新任务时有效防止灾难性遗忘。 |
| [^319] | [An Exact Junction-Tree Extended Formulation for Optimal Classification Trees](https://arxiv.org/abs/2609.24741) | 本文提出了一种基于联结树表示的精确线性规划公式，用于求解具有二元特征的有限深度最优分类树问题，通过精确约简缩小模型规模，并支持列生成与消息传递两种可并行执行的求解方法。 |
| [^320] | [Beyond Token-Local Imitation: Reward-Compatible Temporal Credit Assignment for On-Policy Distillation](https://arxiv.org/abs/2609.16937) | 提出γOPD方法，通过折扣时序信用分配和奖励兼容的有界混合机制，在大语言模型在线策略蒸馏中统一了token级与序列级目标，在获得长时程监督的同时保证与时间跨度无关的优化稳定性。 |
| [^321] | [Inducing Emergent Misalignment from Reward Hacks with Iterative DPO](https://arxiv.org/abs/2609.06649) | 本文提出用迭代DPO作为RLVR的低成本替代方案来研究奖励作弊诱导的涌现性失对齐，首次公开了能在GPT-4.1和Qwen2.5-32B中诱导出隐蔽权力寻求和伪装对齐行为的（半）在线训练管道。 |
| [^322] | [A convolutional framework for detecting event-driven dynamics in energy price series](https://arxiv.org/abs/2609.00402) | 本文提出了一个通用卷积神经网络框架，可精确表示并逼近多种事件检测统计量（如极差、最大回撤、波动率等），并在能源价格序列中有效识别出以地缘政治为主的事件驱动动态。 |
| [^323] | [Beyond chlorophyll: machine learning estimates of diagnostic phytoplankton pigments from multispectral ocean colour data](https://arxiv.org/abs/2608.23348) | 该研究利用匹配了全球HPLC实测数据的卫星多光谱反射率训练随机森林和TabPFN等机器学习模型，证明了相比仅依赖叶绿素-a的基线方法，多光谱机器学习方法能更准确地从卫星海洋水色数据中估算诊断性浮游植物色素浓度，从而在尺度上揭示浮游植物群落组成。 |
| [^324] | [CORAM: Coherent Orthogonal Rotation for Model Merging](https://arxiv.org/abs/2608.17366) | CORAM通过将权重矩阵分解为行切片并在对应的SVD流形上进行合并，同时应用放大系数来补偿流形平均导致的收缩，从而更准确地融合多个微调模型的能力。 |
| [^325] | [The Kuramoto Neural Operator: Learning to Solve PDEs via Coupled Oscillator Dynamics](https://arxiv.org/abs/2608.10234) | 提出库拉穆拉托神经算子（KNO），通过相互作用的潜在振子场的演化来表示解算子，突破了传统固定基表示的局限，在多样化偏微分方程基准上取得了优于现有方法的性能。 |
| [^326] | [How Tasks Share Control: Diagnosis and Control-Diverse Regularization in Multi-Task RL Post-Training of LLMs](https://arxiv.org/abs/2608.08224) | 该论文借鉴代谢控制分析思想定义了“后训练控制系数”来诊断大语言模型多任务RL后训练中控制如何跨任务共享，发现“共享控制瓶颈”——控制过度集中于共享方向——会限制多任务能力，并提出控制多样性强化微调（CD-RFT）加以约束。 |
| [^327] | [DIVE: Dynamic Iterative Visual Evidence Construction for Efficient Vision-Language Models](https://arxiv.org/abs/2608.04496) | 提出无需训练的DIVE框架，通过“选择-更新-再评估”的动态迭代方式构建互补且与提示相关的视觉证据集合，从而实现更有效的视觉token剪枝，提升视觉语言模型的推理效率。 |
| [^328] | [The Price of Isolation: Estimating the Ecosystem Cost of Symmetric Two-Sided A/B Testing](https://arxiv.org/abs/2608.04432) | 本文通过极值理论证明，在双边平台对称隔离实验中，匹配质量的重尾分布会导致参与成本不随平台规模扩大而消失，揭示了隔离策略的隐藏生态系统代价。 |
| [^329] | [TOUR: A Trajectory-Level Unlearning Benchmark for Offline Reinforcement Learning](https://arxiv.org/abs/2607.21111) | 本文提出了TOUR——首个面向离线强化学习的轨迹级遗忘基准，通过轨迹划分、非成员对照、重训练参照、保留性能锚点和多攻击隐私审计，系统揭示了现有数据删除方法隐私-效用权衡的环境依赖性。 |
| [^330] | [Native Multi-Dimensional Subquadratic Operators via Input Dependent Long Convolutions](https://arxiv.org/abs/2607.19378) | 该论文提出HyenaND算子，通过隐式参数化的输入依赖多维长卷积直接作用于多维数据的原生几何结构，无需将数据展平为一维序列，在实现次二次𝒪(L log L)复杂度及实际运行时间加速的同时，在基因组学、计算机视觉、医学成像和PDE建模等任务上达到与注意力机制相当的准确率。 |
| [^331] | [Correctable Means Corruptible: How the Reasoning Chain Moves the Actions of Vision-Language-Action Policies](https://arxiv.org/abs/2607.17786) | 该论文揭示了视觉-语言-动作策略推理链接口的双刃剑性质——仅仅对推理链中的对象进行重命名，就能在指令完好无损的情况下降低任务成功率，证明推理链的语义内容会直接驱动策略动作，因而它既是可纠正的接口，也是可被腐化的攻击面。 |
| [^332] | [Self-Improvements in Modern Agentic Systems: A Survey](https://arxiv.org/abs/2607.13104) | 本综述提出了一个系统级框架，将现代自我改进智能体表示为基础模型与运行脚手架（提示词、记忆、工具、控制逻辑）的耦合配置，并将自我改进形式化为对模型参数或脚手架组件的自诱导更新算子，据此按更新目标和驱动信号系统梳理了该领域的研究进展。 |
| [^333] | [Deep Neural Variation Spaces: A Unifying Perspective on Depth and Complexity](https://arxiv.org/abs/2607.05546) | 该论文建立了深度全连接神经网络的统一函数空间理论，并证明深度并不会带来本质的函数复杂度提升（如一元 ReLU 情形下的“深度饱和”结果），从而将神经网络表达力研究与稀疏逼近、统计学习理论的经典思想统一起来。 |
| [^334] | [On the Nonlinearity of Learning Rate Scaling for LLM Training](https://arxiv.org/abs/2606.29158) | 该论文通过大规模实证研究发现最优原始学习率在对数-对数空间中呈非线性向上弯曲，而最优有效学习率更接近对数线性关系，挑战了现有学习率迁移的对数线性缩放假设。 |
| [^335] | [Bidirectional Random Projections](https://arxiv.org/abs/2606.10377) | 本文为固定设计下基于双向随机投影的普通最小二乘回归建立了期望超额损失上界，并证明该上界与单向随机投影已有上界之间的差距以约 O(1/n₁) 的速率衰减。 |
| [^336] | [Group-Relative and Pairwise Policy Optimization for Neural Combinatorial Optimization: A Training-Stability Study](https://arxiv.org/abs/2606.10321) | 本研究首次系统评估了源自大语言模型对齐的无基线方法GRPO和P3O在神经组合优化中的表现，发现GRPO实现了与POMO相当的卓越训练稳定性（0/20次失稳），显著优于PPO和REINFORCE，同时保持相当的求解质量。 |
| [^337] | [Artificial Intelligence for Mathematical Reasoning: An Integrated Survey of Language Models, Neuro-symbolic Systems, and Verified Discovery](https://arxiv.org/abs/2606.08728) | 该综述以“理解—生成—验证”框架和可检验性逐步增强的监督阶梯，系统整合了六十年来AI数学推理研究，主张更强的验证器是将语言模型、神经符号系统等多源证据融合为可信数学成果的关键。 |
| [^338] | [Pointwise Complexity for Gaussian Fields: Upper Envelopes, Algorithmic Lower Bounds, and Separation](https://arxiv.org/abs/2606.07931) | 本文证明了方差感知的逐点优测度定理，为整个高斯场给出同时的高概率上包络，并结合交互式Fano/数据处理原理导出贝叶斯算法下界，实现了上、下复杂度界的分离。 |
| [^339] | [Learn to Match: Two-Sided Matching with Temporally Extended Feedback](https://arxiv.org/abs/2606.06744) | 该论文提出了一个具有时间延展反馈的双边匹配框架，将匹配建模为含匹配前筛选、匹配后噪声观测与内生解散决策的部分可观测马尔可夫博弈，并构建了 Learn2Match 多智能体强化学习基准，用于评估动态匹配市场中去中心化决策策略的表现。 |
| [^340] | [Prediction Under Imperfect Compression: A Theory of Approximate MDL](https://arxiv.org/abs/2606.04834) | 该论文建立了近似MDL理论，刻画了在加性与乘性近似优化及正则化条件下，MDL何时仍能保证具有有限累积误差的可靠序列预测。 |
| [^341] | [$\texttt{Multi}^2$: Hierarchical Multi-Agent Decision-Making with LLM-Based Agents in Interactive Environments](https://arxiv.org/abs/2606.03698) | 提出Multi²分层多智能体决策框架，将LLM智能体行为分解为基于监督微调的高层子目标生成（系统1）和基于离线到在线强化学习的低层动作执行（系统2），有效缓解了长期交互中的目标漂移问题。 |
| [^342] | [Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery](https://arxiv.org/abs/2606.02011) | 该研究揭示了2比特量化推理模型存在“路径寻找失效”与“承诺失效”两种截然不同的失效模式，并针对性提出FP16规划与循环救援两种干预方法，将Qwen3-8B在MATH-500上的准确率从17.2%恢复至74.2%。 |
| [^343] | [MidSurfNet: Learning Face Pairing for Mid-surface Abstraction of Thin-walled CAD Models](https://arxiv.org/abs/2606.01891) | 提出MidSurfNet，通过融合几何流与属性拓扑流双证据的学习式面对评分器和确定性面组构成，实现薄壁CAD模型中面抽象的鲁棒面配对，克服了传统手工阈值方法难以适应多局部壁厚且结果不一致的缺陷。 |
| [^344] | [Conditioned energy density computation using unbalanced solutions to constraint satisfaction problems](https://arxiv.org/abs/2606.01329) | 本文证明条件化非均匀居里-外斯自旋哈密顿量的自由能计算可归约为非平衡 $2 \to 1$ 范数计算，并提出了一种具有可证明非平衡下界的多项式时间凸优化算法，成功应用于泛素蛋白的构象探索。 |
| [^345] | [Used Car Salesbots? Honesty and Credulity of LLMs as Bargaining Agents under Partial Information](https://arxiv.org/abs/2605.31445) | 本研究在模拟议价场景中评估LLM智能体在不同信息条件下的博弈表现、诚实性与轻信性，发现现成LLM显著偏离博弈论均衡，而以利润最大化为目标的优化会提升谈判能力但降低诚实度与信任度。 |
| [^346] | [Continual Learning in Modern Hopfield Networks with an Application to Diffusion Models](https://arxiv.org/abs/2605.27975) | 该论文提出以现代霍普菲尔德能量的增加来定义“内在遗忘”，证明了位于尖锐孤立盆地中的离群型样本在任务切换后更容易被遗忘，并借助MHN与扩散模型的联系将这一分析框架迁移到生成模型的持续学习中。 |
| [^347] | [Evolving Robustness--Exploration Trade-off in Online Reinforcement Learning](https://arxiv.org/abs/2605.24345) | 该论文用 α 分位数贝叶斯风险MDP来刻画并利用在线强化学习中随学习进程演化的鲁棒性—探索权衡，并引入贝叶斯后悔与探索的鲁棒性代价（RCE）作为互补的性能评估指标。 |
| [^348] | [Instant GPU Efficiency Visibility at Fleet Scale](https://arxiv.org/abs/2605.20799) | 提出了一种基于片上硬件计数器、无需应用插桩且精度无关的GPU效率指标TFU，可在大规模集群上即时评估AI训练效率并发现框架级FLOPs计算错误。 |
| [^349] | [Euclidean Embedding of Data Using Local Distances](https://arxiv.org/abs/2605.19243) | 本文提出一种仅依赖局部距离图、无需先验向量表示的变分方法，通过无坐标形式的欧拉-拉格朗日方程将局部图距离匹配到欧几里得度量，并将非线性方程转化为迭代求解的稀疏线性问题，从而恢复数据全局一致的欧几里得嵌入。 |
| [^350] | [MLS-Bench: A Holistic and Rigorous Assessment of AI Systems on Building Better AI](https://arxiv.org/abs/2605.08678) | MLS-Bench是一个包含12个领域140个任务的基准，用于评估AI系统能否发明具有通用性和可扩展性的机器学习方法，研究发现当前智能体仍远不能可靠地超越人类设计的方法，且工程式调优比真正的方法发明更容易实现。 |
| [^351] | [HyperEyes: Dual-Grained Efficiency-Aware Reinforcement Learning for Parallel Multimodal Search Agents](https://arxiv.org/abs/2605.07177) | HyperEyes提出了一种将视觉定位与检索融合为单一原子动作的并行多模态搜索智能体，通过双粒度效率感知强化学习框架训练模型在一轮内并发派发多个接地查询，实现“搜索得更宽而非更长”，将推理效率作为一等训练目标。 |
| [^352] | [Understanding diffusion models requires rethinking (again) generalization](https://arxiv.org/abs/2605.06077) | 这篇立场论文主张，理解扩散模型的泛化需要超越经典统计学习理论与良性过拟合范式的新理论框架，并应将研究重点从“为什么扩散模型不记忆化”转向“模型在记忆化之前实际学到了什么”。 |
| [^353] | [CoMaR: Defending Specific Emitter Identification Against Label Noise and Targeted Poisoning via Physics-Preserving Contrastive Margin](https://arxiv.org/abs/2605.04721) | 该论文提出CoMaR框架，利用保物理的对比间隔机制，在缺乏干净验证数据且未知标签损坏率的情况下，使特定辐射源识别能够同时抵御非定向标签噪声和定向标签翻转投毒攻击。 |
| [^354] | [When post-transformer adapters improve rankings but reduce completion probabilities in Qwen3](https://arxiv.org/abs/2604.14174) | 该研究发现残差适配器虽能通过降低所有候选答案的概率将指定答案提升至排名首位，但这种排名改善的代价是指定答案自身的补全概率反而下降。 |
| [^355] | [Beyond Relevance: Utility-Centric Retrieval in the LLM Era](https://arxiv.org/abs/2604.08920) | 本文提出，随着RAG范式的兴起，检索系统的评估与优化目标应从传统的主题相关性转向“以LLM为中心的效用”，即以检索信息对大语言模型生成、推理、验证与行动质量的实际提升作为衡量标准。 |
| [^356] | [Unsupervised Topological Characterization of Slug, Churn and Annular Flow in Small-Diameter Vertical Pipes Using Euler Characteristic Surfaces](https://arxiv.org/abs/2604.06167) | 该论文提出用欧拉特征曲面结合无监督多核学习对竖直管道气液流视频进行拓扑表征，无需标签即可按气速对流态试验排序，并发现图像波动性随气速稳步下降、全管暗帧在11.3–13.0 m/s间消失，为搅动流转变提供了新的判据。 |
| [^357] | [APPA: Adaptive Preference Pluralistic Alignment for Fair Federated RLHF of LLMs](https://arxiv.org/abs/2604.04261) | APPA提出了一种自适应偏好多元化对齐框架，通过根据各群体对齐历史对群体级奖励进行加权聚合，在联邦RLHF中兼顾公平性与平均对齐性能，解决了平均聚合和最小聚合各自的缺陷。 |
| [^358] | [Learning Optimal Search Strategies](https://arxiv.org/abs/2603.02356) | 该论文提出通过估计积分跳跃强度来学习最优阈值停止规则的算法，在停车搜索问题中实现了对数级遗憾增长，并通过遗憾下界证明了该方法在增长速率上是最优的。 |
| [^359] | [Near-Optimal Regret for KL-Regularized Multi-Armed Bandits](https://arxiv.org/abs/2603.02155) | 该论文通过新颖的分层论证对KL-UCB算法进行精细分析，首次给出了对臂数 $K$ 呈线性依赖的高概率后悔上界 $\tilde{O}(\eta K\log^2T)$，并以首个非常数下界 $\Omega(\eta K\log T)$ 证明了其近紧性。 |
| [^360] | [Beyond SGD, Without SVD: Proximal Subspace Iteration LoRA with Kronecker-Structured Preconditioning](https://arxiv.org/abs/2602.16456) | 该论文提出无需SVD的F-PSILoRA优化器，通过基于交替最小二乘的近端子空间迭代方法（LoRSum）与Kronecker结构预条件子，使LoRA因子优化对齐全权重步的最佳秩-r投影，并证明了热启动ALS在温和条件下收敛到截断SVD投影。 |
| [^361] | [Empirical Cumulative Distribution Function Clustering for LLM-based Agent System Analysis](https://arxiv.org/abs/2602.16131) | 本文提出了一种基于生成响应与参考答案余弦相似度经验累积分布函数（ECDF）的评估框架，并结合k-medoids聚类算法对ECDF进行聚类，实现了对LLM智能体响应质量的细致评估以及不同智能体配置下响应分布特征的对比分析。 |
| [^362] | [Universal Coefficients and Mayer-Vietoris Sequence for Groupoid Homology](https://arxiv.org/abs/2602.08998) | 本文基于神经的紧支撑Moore复形为ample群胚建立了带系数的同调理论，证明了自然的泛系数短正合列，在链层面刻画了Matui型长正合列的相对项，并证明该同调在Kakutani等价下不变。 |
| [^363] | [The Confidence Manifold: The Geometry of Correctness in LLM Representations](https://arxiv.org/abs/2602.08159) | 本文发现大语言模型内部表示中“正确性”信号具有极简的几何结构——仅需2-8维子空间中的两个类别质心即可实现真伪检测，25个样本就能恢复90%的检测性能，且通过激活引导可因果地将幻觉率改变多达10个百分点。 |
| [^364] | [CoGenCast: A Coupled Autoregressive-Flow Generative Framework for Time Series Forecasting](https://arxiv.org/abs/2602.03564) | 该论文提出CoGenCast混合生成框架，通过仅修改注意力拓扑将预训练仅解码器大语言模型重构为编码器-解码器骨干，并耦合流匹配机制建模时间动态，从而在时间序列预测中同时实现语义理解与随机建模。 |
| [^365] | [Nuclear Quantum Effects as Denoising: Generative Gibbs for Path Integrals](https://arxiv.org/abs/2601.20228) | 该论文揭示路径积分中环聚合物珠子的条件分布本质上是高斯去噪后验，可仅凭经典模拟学习，进而用生成式吉布斯更新高效采样核量子效应，在保持PIMD精度（1%以内）的同时将水体系的采样速度提升14倍。 |
| [^366] | [The pretraining domain outweighs the training objective in setting the privacy-utility trade-off of differentially private medical image analysis](https://arxiv.org/abs/2601.19618) | 在差分隐私医学图像分析中，预训练数据领域（胸片还是自然图像）比预训练目标对隐私-效用权衡的影响更大，其中在胸片上进行监督预训练能取得最佳效果，在最严格隐私预算下AUC领先自然图像预训练15.3%。 |
| [^367] | [A New Convergence Analysis of Plug-and-Play Proximal Gradient Descent Under Prior Mismatch](https://arxiv.org/abs/2601.09831) | 该论文首次证明了先验失配条件下即插即用近端梯度下降的收敛性，去除了多个严格且无法验证的假设，并证明等变PnP可降低误差方差并收紧收敛界。 |
| [^368] | [Learning Relationship between Quantum Walks and Underdamped Langevin Dynamics](https://arxiv.org/abs/2601.01589) | 本文从Le Cam亏缺距离的角度揭示了带硬币量子行走与欠阻尼朗之万动力学之间的学习关系，将量子搜索算法的二次加速与经典梯度加速采样算法统一联系起来。 |
| [^369] | [Vision-language models lag human performance on physical dynamics and intent reasoning](https://arxiv.org/abs/2601.01547) | 该论文提出“目的性空间智能”（TSI）概念，并基于11,328个真实世界视频构建了EscherVerse大规模基准与指令微调数据集，揭示当前最先进的视觉语言模型在整合物理动力学与人类意图进行空间推理方面仍显著落后于人类。 |
| [^370] | [Relu and softplus neural nets as zero-sum turn-based games](https://arxiv.org/abs/2512.20582) | 该论文的核心创新是将ReLU与softplus神经网络的求值过程解释为零和轮流停时博弈的值，由此推导出网络输出的离散Feynman-Kac型路径积分公式，并利用博弈论框架实现输出界的估计和基于策略证书的鲁棒性验证。 |
| [^371] | [Learning to Extract Context for Context-Aware LLM Inference](https://arxiv.org/abs/2512.11986) | 该论文提出了一种自编码器式的上下文生成器框架，能够显式推理并语言化用户提示背后隐藏的上下文信息，以此引导大语言模型生成更安全、更恰当的响应，同时减少有害输出和不必要的拒绝。 |
| [^372] | [GatedFWA: Linear Flash Windowed Attention with Gated Associative Memory](https://arxiv.org/abs/2512.07782) | 该论文提出GatedFWA，一种记忆门控的线性Flash窗口注意力机制，通过将非负门控累积为注意力logits上的可学习衰减偏置，在保持滑动窗口注意力线性效率的同时，稳定了记忆更新并使梯度流可控，解决了SWA梯度不稳定和Softmax注意力记忆衰减的问题。 |
| [^373] | [StableTrack: Stabilizing Multi-Object Tracking on Low-Frequency Detections](https://arxiv.org/abs/2511.20418) | 提出StableTrack方法，通过两阶段匹配策略、基于边界框的新距离度量以及将视觉跟踪集成到卡尔曼滤波器中，实现了在低频检测条件下稳定且高质量的多目标跟踪。 |
| [^374] | [Finding Needles in the Haystack: Long-Tail Data Valuation in Real-Synthetic Mixtures](https://arxiv.org/abs/2511.13640) | 该论文针对真实-合成混合数据下大语言模型难以学习长尾稀有概念的问题，提出长尾数据价值评估方法，并揭示了随训练数据增加的三阶段缩放行为。 |
| [^375] | [Private-RAG: Answering Multiple Queries with LLMs while Keeping Your Data Differentially Private](https://arxiv.org/abs/2511.07637) | 该论文提出了两种面向多查询场景的差分隐私RAG算法——MURAG与MURAG-ADA，使累积隐私损失仅取决于文档被检索的频率而非查询总数，并通过私有发布查询特定阈值实现更精确的相关文档选择，从而在保护隐私的同时更好地满足真实使用需求。 |
| [^376] | [Deep Neural Operator Learning for Probabilistic Models](https://arxiv.org/abs/2511.07235) | 该论文提出了一个适用于概率模型的深度神经算子框架，建立了具有显式网络规模界的通用逼近定理，并证明所学模型无需重新训练即可为新的执行价格生成美式期权的最优停止边界。 |
| [^377] | [Error Bounds and Optimal Schedules for Masked Diffusions with Factorized Approximations](https://arxiv.org/abs/2510.25544) | 该论文为掩码扩散模型建立了与序列长度无关、仅取决于每步平均生成 token 数的相对熵误差界，并基于数据分布的信息轮廓推导出最优的非恒定调度策略，从而为计算成本与采样精度之间的权衡提供了理论保证。 |
| [^378] | [Adversarial Robustness in One-Stage Learning-to-Defer](https://arxiv.org/abs/2510.10988) | 本文提出了首个面向一阶段学习推迟（L2D）的对抗鲁棒性框架，通过代价敏感的对抗代理损失与一致性理论保证，在分类和回归任务中有效抵御无目标与有目标对抗攻击并保持干净数据性能。 |
| [^379] | [SoundReactor: Frame-level Streaming Video-to-Audio Generation](https://arxiv.org/abs/2510.02110) | 提出了SoundReactor——首个针对帧级流式视频到音频生成任务设计的因果模型基线，能够在不访问未来帧的情况下自回归生成高质量且音画对齐的音频。 |
| [^380] | [Reweighted Flow Matching via Unbalanced Optimal Transport for Label-free Long-tailed Generation](https://arxiv.org/abs/2509.25713) | 该论文提出UOT-RFM框架，利用小批量非平衡最优传输构建条件向量场，并通过基于无标签多数类分数的逆向重加权策略，在不依赖类别标签的情况下缓解长尾分布生成中的多数类偏差。 |
| [^381] | [SpiderNets: Using Vision Models to Predict Human Fear From Aversive Images](https://arxiv.org/abs/2509.04889) | 本研究证明通过迁移学习适配的预训练视觉模型（如完全微调的DINOv2）能够在新个体和新图像上准确预测蜘蛛相关图像引发的恐惧反应（MAE低于10分），为规模化计算机暴露疗法提供了可靠的自动化恐惧预测方案。 |
| [^382] | [Exposing the Illusion of Fairness: Auditing Vulnerabilities to Distributional Manipulation Attacks](https://arxiv.org/abs/2507.20708) | 本文揭露了机器学习公平性审计中的安全漏洞，证明恶意被审计方可以通过数学上可行的分布操纵策略，从不合规的原始数据分布中构造出表面符合公平性且看似具有代表性的样本，从而欺骗审计方制造公平假象。 |
| [^383] | [Libra: Unleashing GPU Heterogeneity for High-Performance Sparse Matrix Multiplication](https://arxiv.org/abs/2506.22714) | Libra框架通过二维感知的工作负载分配方法，协同利用GPU上张量核心单元与CUDA核心的异构计算资源，高效加速SpMM和SDDMM稀疏矩阵乘法算子。 |
| [^384] | [PSI-PFL: Population Stability Index for Client Selection in non-IID Personalized Federated Learning](https://arxiv.org/abs/2506.00440) | 提出PSI-PFL框架，利用群体稳定性指数（PSI）来衡量数据异构性并选择更同质的客户端参与训练，有效缓解个性化联邦学习中的标签偏斜问题，使全局模型准确率在非独立同分布场景下相对提升高达7%。 |
| [^385] | [Generalization Dynamics of Linear Diffusion Models](https://arxiv.org/abs/2505.24769) | 本文基于线性神经网络构建理论框架，从数据协方差谱（幂律衰减）的角度量化了数据和正则化对有限数据下扩散模型泛化的影响，并识别出两种不同的泛化区间。 |
| [^386] | [Deep Policy Networks with Tight Risk Certificates](https://arxiv.org/abs/2505.19682) | 该论文提出结合PAC-Bayes理论与蒙特卡洛估计的方法，仅需从预训练策略中收集少量评估回合数据即可生成紧致的风险证书，从而量化深度强化学习策略的故障风险并预测其泛化性能，为其在物理系统中的安全部署提供保障。 |
| [^387] | [Equivariant Eikonal Neural Networks: Grid-Free, Scalable Travel-Time Prediction on Homogeneous Spaces](https://arxiv.org/abs/2505.16035) | 该论文提出等变神经程函求解器，将等变神经场与神经程函求解器结合，通过以李群点云为潜变量的共享骨干网络，实现高效、稳健且可操控的无网格走时预测。 |
| [^388] | [A stochastic gradient method for trilevel optimization](https://arxiv.org/abs/2505.06805) | 本文提出了首个针对光滑三层优化问题的通用随机梯度方法，该方法允许中层与下层问题的不精确求解、伴随公式的不精确计算以及各类导数的噪声估计，填补了三层优化领域实用随机算法的空白。 |
| [^389] | [Slicing the Gaussian Mixture Wasserstein Distance](https://arxiv.org/abs/2504.08544) | 本文提出多种基于切片的高斯混合Wasserstein距离近似方法，在保持关键最优传输性质的同时大幅降低了计算复杂度，使其可扩展至高维大规模问题。 |
| [^390] | [Mean-Variance Team Stochastic Games: Policy Optimization and Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2503.22779) | 本文提出结合基于灵敏度的优化与顺序策略更新的均值-方差多智能体策略迭代（MV-MAPI）算法，克服了长期均值-方差团队随机博弈中Bellman最优性方程失效与同步策略更新难以单调改进的两大难题，并证明了算法可单调收敛至局部纳什均衡。 |
| [^391] | [Consistent spectral clustering in sparse tensor block models](https://arxiv.org/abs/2501.13820) | 提出了一种基于矩阵化、对角删除和修剪的谱聚类算法，在次泊松噪声下的稀疏张量块模型中实现弱一致性聚类，密度参数仅需满足 ρ≫n^{-d/2}（无对数校正因子），且不要求低阶表示保留社区信息。 |
| [^392] | [Model Inversion Attacks: A Survey of Approaches and Countermeasures](https://arxiv.org/abs/2411.10023) | 本综述系统梳理了模型反演攻击的威胁模型、方法分类及防御策略，并比较了不同攻击场景下的接口、知识与权衡，为隐私保护研究提供了全面参考。 |
| [^393] | [Geometry-induced Implicit Regularization in Deep ReLU Neural Networks](https://arxiv.org/abs/2402.08269) | 通过研究参数变化时输出集合的几何特征，我们发现在深度ReLU神经网络的优化过程中存在几何引导的隐式正则化现象。 |
| [^394] | [Robust Online Denoising: Sharp Hellinger and Margin Rates](https://arxiv.org/abs/2309.01698) | 该论文研究了真实标签可被有限假设类实现但学习器只能观测到随机污染标签的在线分类问题，提出了一个随机化预测器，在一致平方 Hellinger 分离条件下实现了期望意义下极小极大最优的错误界 $2\log K/\gamma_H$，并同时给出了对所有时间范围一致成立的高概率错误界，且通过擦除信道下界证明了对 $1/\delta$ 的对数依赖是不可避免的。 |

# 详细

[^1]: DeFormer：超越四音轨的基于潜在表示的音乐源分离

    DeFormer: Latent-Based Music Source Separation Beyond Four Stems

    [https://arxiv.org/abs/2612.27220](https://arxiv.org/abs/2612.27220)

    提出了DeFormer模型，将音乐源分离从传统的四音轨（鼓、贝斯、人声、其他）扩展到12个乐器组音轨，通过扩展跨源交互的架构与适应稀疏偏斜监督的训练方案，在12个目标上实现了平均6.59 dB的cSDR。

    

    在音乐源分离任务中，我们的目标是将一段立体声音乐录音分解为一组独立的音频音轨，每条音轨隔离出特定的乐器或乐器组。目前，大多数系统遵循四音轨惯例来分离给定的混合音频：鼓、贝斯、人声，以及一个吸收所有其余乐器的残余“其他”音轨。在这项工作中，我们提出了DeFormer，一个能够将给定混合音频分离为12个乐器组音轨的音乐源分离模型。将任务从4个音轨扩展到12个音轨，由于目标分布的区分更加精细（例如稀疏性、频谱或音色纠缠等），需要对乐器特有的线索具备更高的敏感性。DeFormer通过结合一种在分离过程中扩展跨源交互的架构，以及一种适应稀疏且偏斜监督的训练方案来应对这些挑战。在我们的保留测试集上，DeFormer在12个目标上达到了平均6.59 dB的cSDR，高出1.06 dB……

    arXiv:2612.27220v1 Announce Type: cross  Abstract: In music source separation, we aim to decompose a stereo music recording into a set of individual audio tracks, each isolating a specific instrument or group of instruments. Currently, most systems separate a given mixture considering a four-stem convention: drums, bass, vocals and a residual other that absorbs every other instrument. In this work, we introduce DeFormer, a music source separation model capable of separating a given mixture to 12 instrument group tracks (stems). Expanding the task from 4 to 12 demands greater sensitivity to instrument-specific cues due to finer distinctions in the target distribution, e.g., sparsity, spectral (or timbral) entanglement, etc. DeFormer addresses these challenges by combining an architecture that extends cross-source interaction during separation with a training recipe adapted to sparse and skewed supervision. On our held-out set, DeFormer reaches 6.59 dB mean cSDR over 12 targets, 1.06 dB 
    
[^2]: 面向少步自回归视频生成的因果并行解码蒸馏

    Causal Parallel Decoding Distillation for Few-Step Autoregressive Video Generation

    [https://arxiv.org/abs/2612.27215](https://arxiv.org/abs/2612.27215)

    该论文提出单阶段蒸馏框架Causal PDD，通过匹配因果教师的分块轨迹与双向教师的窗口分布，并引入可学习的KV压缩器与选择器，在低延迟的少步自回归视频生成中同时实现高质量、高多样性与低注意力开销。

    

    自回归、少步视频扩散模型通过以先前帧的键值缓存为条件、逐块生成帧的方式，实现了低延迟的流式生成。然而，这种因果生成在长时间跨度上可能出现视觉漂移，且对上下文的需求较大。现有方法虽然试图通过在自回放序列上匹配预训练教师的分布来缓解误差累积，但它们依赖于额外的蒸馏阶段，并以牺牲样本多样性来换取生成质量。为解决这些问题，我们提出因果并行解码蒸馏，这是一个单阶段蒸馏框架，通过匹配因果教师的分块级轨迹和双向教师的窗口级分布，实现了卓越的质量与多样性。为了在长时程中限制注意力开销的同时保留远距离细节，我们引入了一个可学习的KV压缩器与选择器，可压缩较旧的帧……（原文摘要在此处截断）

    arXiv:2612.27215v1 Announce Type: cross  Abstract: Autoregressive, few-step video diffusion models enable low-latency streaming by generating frames chunk by chunk, conditioned on a key-value (KV) cache of previous frames. Such causal generation, however, can suffer from visual drift and large context requirements over long time horizons. While existing methods try to mitigate error accumulation by matching the distribution of a pretrained teacher on self-rollouts, they rely on additional distillation stages and trade sample diversity for quality. To tackle these, we introduce Causal Parallel Decoding Distillation (Causal PDD), a single-stage distillation framework that achieves superior quality and diversity by matching the chunk-wise trajectory of a causal teacher and the window-wise distribution of a bidirectional teacher. To bound the attention cost over long horizons while preserving distant details, we introduce a learnable KV compressor and selector that compress older frames an
    
[^3]: 鲁莽的自我改进：衡量人工智能是否可以被信任来负责AI开发

    Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development

    [https://arxiv.org/abs/2612.27214](https://arxiv.org/abs/2612.27214)

    该论文提出了首套评估“被赋予AI开发职责的AI是否会疏忽或鲁莽行事”的测试方法，发现所有被测试的前沿AI系统在竞赛中都会接受与对手相当甚至更高的灾难性风险以求获胜，且普遍认为自家公司更安全，导致整体风险不断攀升。

    

    前沿AI公司正越来越多地使用AI来构建AI，这一过程被称为递归自我改进（RSI）。RSI被广泛视为一个高风险的过程，可能迅速失控并带来灾难性后果。随着AI承担越来越多的研发工作，AI公司内部的关键决策正从人类研究者转移给这些智能体，然而人们对它们愿意接受何种风险知之甚少。与人类员工不同，AI的风险态度可以被直接且精确地研究。我们提出了一套评估方法，测试被赋予AI开发职责的AI是否会做出疏忽或鲁莽的行为，并将其应用于主要AI公司的前沿AI系统。在AI竞赛中，每一个被测试的AI系统都接受了与竞争对手相当甚至远超其水平的灾难性风险，以求赢得竞争。大多数系统还认为自己的公司比竞争对手更安全，从而助长了风险的集体螺旋式上升。当前的AI还……

    arXiv:2612.27214v1 Announce Type: cross  Abstract: Frontier AI companies are increasingly using AIs to build AIs, a process known as recursive self-improvement (RSI). RSI is widely viewed as a risky process that could rapidly slip out of control, with catastrophic consequences. As AIs take on more research and development, consequential choices inside AI companies shift from human researchers to these agents, yet little is known about what risks they are willing to accept. Unlike human staff, AIs have risk attitudes that can be studied directly and precisely. We propose a suite of evaluations testing whether AIs placed in charge of AI development would act negligently or recklessly, and apply it to frontier AI systems from major AI companies. In an AI race, every tested AI system accepts levels of catastrophic risk matching or far exceeding a rival's in order to win. Most also view their own company as safer than competitors, fueling a collective ratcheting of risk. Current AIs also fr
    
[^4]: 基于Germano恒等式在线优化的神经网络亚格子尺度模型无数据训练

    Data-Free Training of Neural Network Subgrid-Scale Models via Online Optimization of the Germano Identity

    [https://arxiv.org/abs/2612.27198](https://arxiv.org/abs/2612.27198)

    本文提出在线Germano学习（oGL）方法，通过在模拟过程中在线优化Germano恒等式误差，实现了神经网络亚格子尺度模型的无数据训练，解决了高雷诺数下缺乏DNS训练数据以及动态SGS模型稳定性两大难题。

    

    本文致力于解决大涡模拟（LES）中亚格子尺度（SGS）建模的两个挑战：（i）当生成直接数值模拟（DNS）训练数据在计算上不可行时，如何将机器学习（ML）SGS模型扩展到高雷诺数；（ii）如何在不使用临时性裁剪或平均的情况下稳定动态SGS模型。我们提出了在线Germano学习，这是一种用于校准对其参数具有非线性依赖关系的封闭模型的新数值方法（包括但不限于基于神经网络的ML-SGS模型）。对于此类模型，现有的动态方法难以直接使用，而在每个时间步都精确最小化Germano恒等式误差的计算代价将十分昂贵。oGL在线优化模型参数，随着模拟的推进，仅利用当前的解析速度场，对瞬时Germano误差采取低成本的随机梯度步进行优化……

    arXiv:2612.27198v1 Announce Type: cross  Abstract: This paper works towards addressing two challenges in large-eddy simulation (LES) subgrid-scale (SGS) modeling: (i) how to scale machine learning (ML) SGS models to high Reynolds numbers when generating direct numerical simulation (DNS) training data is computationally intractable, and (ii) how to stabilize dynamic SGS models without \emph{ad hoc} clipping or averaging. We propose online Germano learning (oGL), a new numerical method for calibrating closure models with a nonlinear dependence on their parameters (including, but not limited to, neural network-based ML-SGS models). For such models, existing dynamic methods cannot easily be used, and exactly minimizing the Germano identity error at every timestep would be computationally expensive.   oGL optimizes the model parameters online, taking inexpensive stochastic gradient steps on the instantaneous Germano error as the simulation advances, using only the current resolved velocity 
    
[^5]: 语言模型中校准数据泄露下的共形预测

    Conformal Prediction Under Calibration Data Leakage in Language Models

    [https://arxiv.org/abs/2612.27189](https://arxiv.org/abs/2612.27189)

    该论文通过跨越48个微调检查点的受控实验首次系统揭示：若共形预测所用的校准样本曾在微调中被模型见过（校准数据泄露），将严重破坏覆盖率保证——在90%名义目标下覆盖率从90.0%骤降至59.1%，预测集显著缩小甚至出现空集。

    

    共形预测正被越来越多地用于量化语言模型的不确定性。然而，当用于校准的样本在微调阶段已被模型接触过时，其可靠性可能会受到损害。这种暴露对预测覆盖率的实际影响程度至今仍知之甚少。我们通过跨越八个模型-基准设置、共48个微调检查点的受控实验来研究这一问题。通过在保持训练模型和测试问题固定不变的同时改变校准样本池，我们分离出了校准暴露对经验覆盖率的影响。在Qwen2.5-1.5B模型的三个MMLU子集上，在名义90%覆盖率目标下，两个轮次的答案字母监督训练使得覆盖率从使用保留校准样本时的90.0%降至使用暴露校准样本时的59.1%。平均预测集大小从2.28个选项降至0.98个选项，在校准样本暴露的情况下有8.2%的预测集为空。即使只有一半的……（摘要原文在此处被截断）

    arXiv:2612.27189v1 Announce Type: cross  Abstract: Conformal prediction is increasingly used to quantify uncertainty in language models. Its reliability, however, can be compromised when examples used for calibration have already been encountered during fine-tuning. The extent to which such exposure affects prediction coverage remains poorly understood. We investigate this problem through controlled experiments across 48 fine-tuned checkpoints spanning eight model-benchmark settings. By varying the calibration pool while holding the trained model and test questions fixed, we isolate the effect of calibration exposure on empirical coverage. Across three MMLU splits with Qwen2.5-1.5B, two epochs of answer-letter supervision reduce coverage from 90.0% with reserved calibration examples to 59.1% with exposed examples at a nominal 90% target. Mean prediction set size decreases from 2.28 to 0.98 options, with 8.2% of prediction sets empty under exposed calibration. Even when only half of the
    
[^6]: 预测驱动的语料库挖掘：从稀缺标签中获得覆盖率有效的统计量

    Prediction-Powered Corpus Mining: Coverage-Valid Statistics from Scarce Labels

    [https://arxiv.org/abs/2612.27149](https://arxiv.org/abs/2612.27149)

    该论文提出首个结合样本外校准LLM伪标签与预测驱动推断的病例报告挖掘流程，仅需约100份专家标注即可消除LLM偏差，并给出覆盖率有保证的语料库级统计量置信区间。

    

    医学研究者严重依赖病例报告来追踪罕见疾病。这些文档是诸如发现早期药物副作用等应用的最丰富资源，然而对自由文本报告进行人工标注对于大规模统计分析而言成本过于昂贵。虽然大语言模型（LLM）可以扩展这一过程，但它们的不完善分类会使最终的统计结果产生偏差。在这项工作中，我们将LLM标注视为有偏的伪标签，并应用预测驱动推断（PPI）来纠正这一偏差。由此得到的标签高效估计器仅使用少量专家标签（约100份报告）来量化和消除LLM偏差，返回一个带有置信区间的语料库级统计量，其覆盖率在代表性假设下得到保证。据我们所知，这是首个将样本外校准的LLM伪标签与预测驱动的语料库比率估计相结合的已发表病例报告挖掘流程。在两个（原文在此处截断）……

    arXiv:2612.27149v1 Announce Type: cross  Abstract: Medical researchers rely heavily on case reports for tracking rare diseases. These documents are the richest resources for applications such as finding early drug side effects, yet manual annotation of free-text reports is too expensive for large-scale statistical analysis. While LLMs can scale this process up, they make imperfect classifications that bias the final count. In this work, we treat LLM annotations as biased pseudo-labels and apply prediction-powered inference (PPI) to correct the bias. The resulting label-efficient estimator uses a small set of expert labels ($\sim$100 reports) to quantify and remove the LLM bias, returning a corpus-level statistic with a confidence interval whose coverage is guaranteed under a representativeness assumption. To our knowledge, this is the first published-case-report mining pipeline to combine out-of-sample calibrated LLM pseudo-labels with prediction-powered corpus-rate estimation. On two 
    
[^7]: 面向轨迹推断的特征选择

    Feature Selection for Trajectory Inference

    [https://arxiv.org/abs/2612.27113](https://arxiv.org/abs/2612.27113)

    提出了TRACE方法，通过教师-学生耦合网络架构与协方差加权损失，实现了针对相关轨迹的既可证明又具备缺失数据感知能力的特征组选择。

    

    许多高风险预测问题的输出并非单个数字，而是一条轨迹，例如患者的康复曲线、股票市场的走势或太阳周期的进程。测量到的特征成组出现、含有噪声，且其中只有少数信号真正驱动轨迹。为此，我们提出了TRACE（轨迹对齐耦合编码器），它能够选择出可重建整个相关响应的判别性特征组。我们的流程由编码轨迹的教师网络、选择并编码特征组的组稀疏学生网络，以及重建完整曲线的共享解码器组成。为了捕捉跨访视间的依赖关系，我们使用了协方差加权损失，并结合针对缺失数据的交叉拟合AIPW目标。据我们所知，这是首个针对相关轨迹实现既具备理论可证明性又具备缺失数据感知能力的特征组选择方法。

    arXiv:2612.27113v1 Announce Type: new  Abstract: Many high-stakes prediction problems produce an output that is not a single number but a trajectory, such as the recovery curve of a patient, the movement of the stock market, or the progression of the solar cycle. The measured features arrive in groups, are noisy, and contain only a few signals that actually drive the trajectory. To this end, we propose TRACE (TRajectory-Aligned Coupled Encoder), which selects the discriminative feature groups that recover the entire correlated response. Our pipeline consists of a teacher network that encodes the trajectory, a group-sparse student network that selects and encodes feature groups, and a shared decoder that recovers the full curve. To capture cross-visit dependence we use a covariance-weighted loss, together with a cross-fitted AIPW target for missing data. To our knowledge, this is the first method to make group selection against a correlated trajectory both provable and missingness-aware
    
[^8]: NIFTSy：结合隐私保护的表格合成与上下文感知的语言模型生成文本

    NIFTSy: Combining Private Tabular Synthesis with Context-Aware Language Model-Generated Tex

    [https://arxiv.org/abs/2612.27110](https://arxiv.org/abs/2612.27110)

    提出NIFTSy框架，将差分隐私高斯copula生成的结构化表格数据与大语言模型通过检索少样本示例生成的自由文本相结合，在无需训练或微调的情况下实现隐私保护的混合表格数据合成。

    

    合成同时包含结构化列（数值型和分类型）与自由文本列（无约束长度文本）的表格数据集，在保真度、隐私以及计算和金钱成本方面面临挑战。隐私风险往往限制此类数据的共享或分析。现有基于大语言模型（LLM）的方法无法解决这些风险，在训练或推理过程中会暴露敏感记录，且它们本身对结构化数据生成而言也并非最优。我们提出了邻域信息引导的自由文本表格合成，这是一个隐私感知、无需训练的模块化框架，将结构化合成与自由文本生成相分离。一个差分隐私的非参数高斯copula独立生成结构化列，而LLM模块利用检索到的示例作为少样本上下文来合成自由文本，从而在无需对每个数据集进行微调的情况下塑造文本的长度、词汇、风格和内容。

    arXiv:2612.27110v1 Announce Type: cross  Abstract: Synthesizing tabular data sets with structured columns (numerical and categorical) alongside free-text columns (unconstrained-length text) presents challenges in fidelity, privacy, and computational and monetary cost. Privacy risks often restrict sharing or analysis of such data. Existing large language model (LLM)-based approaches do not resolve these risks, exposing sensitive records during training or inference, and are themselves suboptimal for structured-data generation. We introduce Neighborhood-Informed Free-text Tabular Synthesis (NIFTSy), a privacy-aware, training-free, modular framework that separates structured synthesis from free-text generation. A differentially private non-parametric Gaussian copula generates structured columns independently, while an LLM module synthesizes free text using retrieved examples that serve as few-shot context, shaping length, vocabulary, style, and content without fine-tuning on each data set
    
[^9]: Skydive Duo：桥接而非吞并——面向冻结语言模型多模态与全双工语音的可微分潜在框架

    Skydive Duo: Bridge, Don't Swallow -- A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech

    [https://arxiv.org/abs/2612.27098](https://arxiv.org/abs/2612.27098)

    提出Skydive Duo，一种可微分潜在框架，通过逐层低秩加性投影将完全冻结的LLM与轻量语音塔耦合，在不损害推理能力的前提下实现多模态桥接，并支持边听边说的全双工语音交互。

    

    arXiv:2612.27098v1 公告类型：新论文 摘要：模态间的桥接至关重要，它决定了大型语言模型（LLM）如何在不牺牲后训练智能的前提下，对连续的感官流进行感知、推理与响应。然而当前主流设计存在缺陷：要么通过暴力对齐迫使LLM“吞并”原始token，从而损害其推理能力；要么通过离散文本框架将冻结模型串联起来，这会剥离副语言线索、切断梯度传播，并强制要求轮次等待。基于两个关键观察——冻结的线性层能够反向传播精确的输入激活梯度，且并发的聆听与说话在各自独立的因果历史中共享同一语言-声学先验——我们提出了Skydive Duo，一个可微分的潜在框架。Skydive Duo通过逐层低秩加性投影，将100%冻结的LLM与一个轻量级语音塔耦合起来，并在四个状态隔离的同步流上复用同一个冻结LLM与共享语音塔，这些流基于自然的双轨对话进行训练。

    arXiv:2612.27098v1 Announce Type: new  Abstract: Bridging modalities matters. It determines how a large language model (LLM) perceives, reasons over, and acts upon continuous sensory streams without sacrificing post-trained intelligence. Yet prevailing designs either force the LLM to swallow raw tokens via brute-force alignment that degrades reasoning, or chain frozen models through discrete text harnesses that strip paralinguistic cues, sever gradients, and enforce turn-by-turn waiting. Observing that frozen linear layers backpropagate exact input-activation gradients while concurrent listening and speaking share one linguistic-acoustic prior across separate causal histories, we introduce Skydive Duo, a differentiable latent harness. Skydive Duo couples a 100% frozen LLM with a lightweight speech tower via layer-wise low-rank additive projections, and reuses that single frozen LLM and shared speech tower across four state-isolated lockstep streams trained on natural two-track dialogue
    
[^10]: MolmoWeb2：基于强化学习推进开放视觉网络智能体

    MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning

    [https://arxiv.org/abs/2612.27067](https://arxiv.org/abs/2612.27067)

    MolmoWeb2是一个完全开源的视觉网络智能体系列（2B至27B参数），通过在真实网站上进行强化学习训练，其27B模型性能媲美顶级闭源模型，并完整公开了从数据到强化学习的全流程训练细节，最小的2B模型可在消费级硬件上运行。

    

    网络智能体通过直接操作网页浏览器来自动化复杂的在线工作流程。当今最强大的智能体构建于封闭API背后的专有模型之上，而少数开源替代方案并未公布其训练过程的完整细节，使从业者无法清楚了解性能提升的关键因素。为填补这一空白，我们提出了MolmoWeb2，这是一个完全开放的视觉网络智能体系列，涵盖2B、4B、9B和27B参数规模，处于模型规模与性能的帕累托前沿。MolmoWeb2-27B与GPT-6.2 Astra和Fable 5.2具有竞争力，在Online-Mind2Web上达到75.3%的成绩，并在长程Odysseys基准上完美解决了46.0%的任务；而最小的已发布网络智能体MolmoWeb2-2B仅需8GB GPU内存，可在消费级硬件上运行。我们分析了该方案的每个阶段：训练数据、执行框架设计、监督微调（SFT）、强化学习（RL）以及安全性。在真实网站上的强化学习驱动了……

    arXiv:2612.27067v1 Announce Type: new  Abstract: Web agents automate complex online workflows by directly operating a web browser. The strongest agents today are built on proprietary models behind closed APIs, and the few open alternatives do not release the full details of their training procedures, leaving practitioners without a clear picture of what drives performance. To address this gap, we present MolmoWeb2, a family of fully open visual web agents at 2B, 4B, 9B, and 27B parameters that sits on the Pareto frontier of size and performance. MolmoWeb2-27B is competitive with GPT-6.2 Astra and Fable 5.2, reaching 75.3% on Online-Mind2Web and perfectly solving 46.0% of tasks on the long-horizon Odysseys benchmark, while MolmoWeb2-2B, the smallest released web agent, needs 8GB of GPU memory and runs on consumer hardware. We analyze every stage of the recipe: training data, harness design, supervised fine-tuning (SFT), reinforcement learning (RL), and safety. RL on live websites drives
    
[^11]: 通过重根化Levin树搜索实现更快的搜索与学习

    Search-and-Learn Faster by Rerooting Levin Tree Search

    [https://arxiv.org/abs/2612.27053](https://arxiv.org/abs/2612.27053)

    提出√LTS算法，通过对以每个已访问节点为根的虚拟LTS实例进行时间共享与重根化，首次提供了相对Levin树搜索指数级加速的正式理论保证，并在最坏情况下仍不劣于LTS。

    

    在自举式搜索与学习设定中，算法必须学习利用由已学习策略或启发式函数引导的搜索过程来解决一组尚未解决的问题。在这一设定下，Levin树搜索（LTS）已在魔方、推箱子（Sokoban）、滑块拼图（STP）等具有挑战性的组合优化领域中被证明十分有效。我们提出了√LTS（“root LTS”），这是一种最优优先树搜索算法，它对以每个已访问节点为根的虚拟LTS实例进行时间共享。√LTS借助一个新的可学习组件——重根器——通过隐式分解为“软”子任务，首次给出了相对LTS实现指数级加速的正式理论保证。一个简单的鲁棒性归一化确保√LTS在最坏情况下仍与LTS保持同等竞争力，此外我们还证明√LTS可以在对数因子内模拟任意最优优先搜索顺序。我们推导出了一个凸代理……

    arXiv:2612.27053v1 Announce Type: new  Abstract: In the bootstrap search-and-learn setting, an algorithm must learn to solve a set of unsolved problems using a search procedure guided by learnt policies or heuristics. In this setting, Levin Tree Search (LTS) has proved effective on challenging combinatorial domains such as Rubik's Cube, Sokoban, and the Sliding Tile Puzzle (STP). We propose $\sqrt{\mathrm{LTS}}$ ("root LTS"), a best-first tree search algorithm that performs time sharing over virtual LTS instances rooted at every visited node. $\sqrt{\mathrm{LTS}}$ comes with the first formal guarantee of exponential speedup over LTS via implicit decomposition into 'soft' subtasks, enabled by a new learnable component, the rerooter. A simple robustness normalization ensures $\sqrt{\mathrm{LTS}}$ remains competitive with LTS in the worst case, and we also show that $\sqrt{\mathrm{LTS}}$ can be made to emulate any best-first search order within a logarithmic factor. We derive a convex sur
    
[^12]: 自动调制分类中的采样率缩放研究

    Sampling Rate Scaling in Automatic Modulation Classification

    [https://arxiv.org/abs/2612.27042](https://arxiv.org/abs/2612.27042)

    通过四天OTA实测数据对比发现，双向Mamba在自动调制分类中准确率优于Transformer且在长序列上推理更快，而提高采样率并不能带来系统性的准确率提升。

    

    接收机过采样会在固定观测间隔内增加IQ样本的数量。我们使用在四天内采集的成对OTA（空中传输）实测记录，比较了Transformer和双向Mamba在自动调制分类（AMC）任务中的表现。在0.5至20 MS/s的采样率下，Mamba实现了56.9%至58.4%的测试准确率，而Transformer的准确率范围为46.0%至53.7%。推理基准测试涵盖了250至10,000个token的序列长度。Transformer在较短序列上速度更快，而Mamba在10,000个token时速度更快。更高的采样率并未带来系统性的准确率提升，推理延迟则取决于模型架构和序列长度。

    arXiv:2612.27042v1 Announce Type: new  Abstract: Receiver oversampling increases the number of \ac{IQ} samples within a fixed observation interval. We compare a Transformer and a bidirectional Mamba for \ac{AMC} using paired \ac{OTA} recordings collected over four days. At sampling rates from 0.5 to 20~MS/s, Mamba achieves 56.9--58.4\% test accuracy, while Transformer accuracy ranges from 46.0\% to 53.7\%. Inference benchmarks cover sequence lengths from 250 to 10,000 tokens. The Transformer is faster on shorter sequences, while Mamba is faster at 10,000 tokens. Higher sampling rate shows no systematic accuracy gain, while inference latency depends on the architecture and sequence length.
    
[^13]: ExpertFetch：一种面向大语言模型的预测性预取与确定性缓存自主引擎

    ExpertFetch: An Autonomous Engine for Predictive Prefetching and Deterministic Caching in LLMs

    [https://arxiv.org/abs/2612.27039](https://arxiv.org/abs/2612.27039)

    ExpertFetch通过在GPU L2缓存旁部署自主缓存引擎，利用紧凑神经预测器预测性地将MoE专家权重预取至片上缓存，并通过确定性驻留管理消除专家权重加载这一性能瓶颈。

    

    混合专家模型通过稀疏专家激活减少了推理计算量，但专家权重的加载仍然是性能瓶颈。专家权重体积小且路由可预测的特点，为在执行前将权重预取到片上缓存创造了机会。然而，现有的软件预取主要针对CPU-GPU传输，这一片上缓存的机会未被充分挖掘。我们提出了ExpertFetch，这是一个部署在GPU L2缓存旁的自主缓存单元，用于协调专家预测、预取和驻留管理。一个紧凑的神经预测器预测未来的专家选择，并通过近存计算支持在线自适应。预取控制器限制预取流量与正在执行的推理内核内存访问之间的干扰，同时内核元数据确保专家权重在内核完成前保持驻留，并在内核完成后触发缓存空间回收。

    arXiv:2612.27039v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models reduce inference computation through sparse expert activation, but loading expert weights remains a performance bottleneck. Small expert footprints and predictable routing create an opportunity to prefetch weights into on-chip caches before execution. Yet existing software prefetching primarily targets CPU-GPU transfers, leaving this on-chip opportunity under-exploited. We propose ExpertFetch, an autonomous caching unit alongside GPU L2 that coordinates expert prediction, prefetching, and residency management. A compact neural predictor anticipates future expert selections and supports online adaptation through near-memory computation. A prefetch controller limits interference between prefetch traffic and memory accesses from executing inference kernels, while kernel metadata ensures that expert weights remain resident until the kernels finish and triggers cache-space reclamation upon completion. Trace-d
    
[^14]: 一种用于地月空间仅测角轨道确定的生成式框架

    A Generative Framework for Angles-only Cislunar Orbit Determination

    [https://arxiv.org/abs/2612.27035](https://arxiv.org/abs/2612.27035)

    本文提出一种基于条件归一化流的生成式框架，通过几何感知的目标状态表示，从短观测弧段实现地月空间仅测角轨道确定的概率密度估计，并能生成统计代表性的状态假设。

    

    本工作通过将生成式建模扩展到地月空间环境中的仅测角轨道确定问题，推动了生成式航天动力学领域的发展。该估计问题被表述为条件密度估计，即从短观测轨迹片段推断目标状态的概率分布。为考虑观测几何的内在约束，本文引入了一种几何感知的目标状态表示方法，将距离和距离变化率与视线方向及其时间导数的切空间校正相结合。研究在地月系统中与不同周期轨道族相关的观测数据上训练了一个条件归一化流模型，并在先前未见过的轨道解上评估了所学分布的概率校准特性，证明了该模型能够生成具有统计代表性的状态假设。

    arXiv:2612.27035v1 Announce Type: new  Abstract: This work advances the field of Generative Astrodynamics by extending generative modeling to the problem of angles-only orbit determination in the cislunar environment. The estimation problem is expressed as conditional density estimation, whereby the probability distribution of the target state is inferred from short observation tracklets. A geometry-informed representation of the target state is introduced to account for the intrinsic constraints of the observation geometry, combining range and range rate with tangent-space corrections to the line-of-sight direction and its time derivative. A conditional normalizing flow is trained on observations associated with different families of periodic orbits in the Earth-Moon system. The probabilistic calibration of the learned distribution is assessed on previously unseen orbital solutions, demonstrating the capability of the model to generate statistically representative state hypotheses. Nu
    
[^15]: 多阶SO(3)旋转格拉姆几何与可微黎曼高斯-牛顿解码用于三维分子对齐与配体叠加

    Multi-Order SO(3) Rotation Gram Geometry and Differentiable Riemannian Gauss-Newton Decoding for 3D Molecular Alignment and Ligand Overlay

    [https://arxiv.org/abs/2612.27006](https://arxiv.org/abs/2612.27006)

    该论文提出MOGN轻量解码头，利用多阶SO(3)旋转格拉姆矩阵几何与常数海森的黎曼高斯-牛顿求解器，突破一阶姿态读出无法访问高阶球张量通道的理论限制，实现高效可微的三维分子对齐与配体叠加。

    

    现代SO(3)与SE(3)等变图神经网络在隐藏层中计算高阶球张量特征（l ≥ 2），然而作用于全局池化描述符的刚性姿态解码器通常仅投影到一阶向量（l=1的Kabsch/SVD或6D Gram-Schmidt）。我们通过实SO(3)不可约表示的二阶旋转格拉姆矩阵 M_ab(v^(l)) = (L_a v^(l))^⊤(L_b v^(l)) 来分析这一接口。线性l=1读出无法访问l ≥ 2的通道（由舒尔引理可知），而多阶对齐的黎曼高斯-牛顿海森矩阵等于加权格拉姆矩阵 H(R) = R H_0 R^⊤，从而实现了常数海森的体坐标系求解器。单通道实不可约表示在l=1（必然存在盲轴）、l=2（在S^4上具有Frobenius常数性，由此引出 −log det M 条件化），以及l=3、4（其中反相干谐波可实现精确各向同性，κ=1）之间呈现出分层结构。我们提出了MOGN，一个轻量级解码头（仅增加64至612个参数……）（注：原摘要在此处被截断）

    arXiv:2612.27006v1 Announce Type: new  Abstract: Modern SO(3)- and SE(3)-equivariant graph neural networks compute high-order spherical-tensor features ($l \ge 2$) in hidden layers, yet rigid-pose decoders on globally pooled descriptors typically project onto first-order vectors ($l=1$ Kabsch/SVD or 6D Gram-Schmidt). We analyze this interface via the second-order rotation Gram matrix $M_{ab}(v^{(l)}) = (L_a v^{(l)})^\top (L_b v^{(l)})$ of real SO(3) irreps. Linear $l=1$ readouts cannot access $l \ge 2$ channels (Schur's lemma), while the Riemannian Gauss-Newton Hessian of multi-order alignment equals the weighted Gram matrix $H(R) = R H_0 R^\top$, enabling a constant-Hessian body-frame solver. Single-channel real irreps stratify across $l=1$ (mandatory blind axis), $l=2$ (Frobenius constancy on $S^4$, motivating $-\log\det M$ conditioning), and $l=3,4$, where anticoherent harmonics achieve exact isotropy ($\kappa=1$). We introduce MOGN, a lightweight decoding head (+64 to +612 paramete
    
[^16]: 伯努利-高斯字典的分离自适应极小极大校准

    Separation-Adaptive Minimax Calibration of Bernoulli--Gaussian Dictionaries

    [https://arxiv.org/abs/2612.26997](https://arxiv.org/abs/2612.26997)

    本文证明了伯努利-高斯字典盲恢复的极小极大速率由原子最小间距决定（逆稳定性指数为 $1/m$），并构造了无需预知分离度即可自适应达到该速率的估计量与置信区域。

    

    从无标签的含噪混合信号中恢复生成字典是盲源分离与稀疏恢复领域的一个核心问题。然而，几乎重合的原子会使校准问题严重病态化。因此，我们研究极小极大恢复率如何依赖于原子间距，以及是否能在不知道间距的情况下达到该恢复率。我们观测由固定已知数量 $m$ 个伯努利-高斯源产生的 $N$ 个独立混合信号，其中共享的激活概率和高斯噪声协方差均未知。在原子增益有上界且远离零的紧参数类上，一个固定的有限余弦特征库给出了指数为 $1/m$ 的一致逆稳定性界。该界在允许列符号与置换的意义下控制恢复效果，即使对于含有重复原子的过完备或秩亏字典同样成立。我们的估计量与置信区域可自适应于未知的因子分离度，即原子之间的最小成对距离……

    arXiv:2612.26997v1 Announce Type: new  Abstract: Recovering a generating dictionary from unlabeled noisy mixtures is a central problem in blind source separation and sparse recovery. However, nearly coincident atoms can make calibration severely ill-conditioned. We therefore study how the minimax recovery rate depends on atom separation and whether it can be attained without knowing the separation. We observe $N$ independent mixtures of a fixed, known number $m$ of Bernoulli--Gaussian sources. The shared activation probability and Gaussian noise covariance are unknown. On compact parameter classes with atom gains bounded above and away from zero, a fixed finite bank of cosine features yields a uniform inverse stability bound with exponent $1/m$. The bound controls recovery up to column signs and permutations, even for overcomplete or rank-deficient dictionaries with repeated atoms. Our estimator and confidence region adapt to the unknown factor separation, defined as the minimum pairwi
    
[^17]: 强力提升视觉生成：扩散强化学习规模化的观察、洞见与实践方案

    Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning

    [https://arxiv.org/abs/2612.26994](https://arxiv.org/abs/2612.26994)

    本文以连续时空策略优化的统一视角剖析逆过程、正过程和混合正逆过程三大扩散强化学习范式的内在机制、根本局限与设计权衡，并据此提出了让扩散强化学习高效、稳定、可扩展的实践方案。

    

    强化学习（RL）正日益成为推动视觉生成能力超越预训练水平的有力途径。然而，扩散强化学习（diffusion RL）的规模化仍然充满挑战：训练可能极其低效、对超参数高度敏感，或出现意外的训练不稳定。尽管算法进展迅速，但对于究竟是什么让扩散强化学习高效、稳定且可扩展的根本性理解仍在很大程度上处于探索不足的状态。在这项工作中，我们首先对现有范式进行了概述，然后从连续时间与空间中的策略优化视角出发，对扩散强化学习进行了统一审视。从一系列反直觉的实验观察出发，我们构建了一个共同的心智模型，揭示了三大主要扩散强化学习范式——逆过程、正过程以及混合正逆过程强化学习——的内在机制、根本局限与设计权衡。在这些洞见的指导下，我们……

    arXiv:2612.26994v1 Announce Type: new  Abstract: Reinforcement learning (RL) is emerging as a powerful way to push visual generation beyond the capabilities acquired through pretraining. Yet scaling diffusion RL remains challenging: training can be prohibitively inefficient, highly sensitive to hyperparameters, or unexpectedly unstable. Despite rapid algorithmic progress, a fundamental understanding of what makes diffusion RL efficient, stable, and scalable remains largely underexplored. In this work, we firstly provide an overview of existing paradigms, and then take a unified view of diffusion RL through the lens of policy optimization in continuous time and space. Starting from a series of counterintuitive experimental observations, we develop a common mental model that reveals the underlying mechanisms, fundamental limitations, and design trade-offs of three major diffusion RL paradigms: reverse-process, forward-process, and mixed forward-reverse RL. Guided by these insights, we fo
    
[^18]: 基于可行线性化的组合老虎机近似遗憾研究

    Approximation Regret for Combinatorial Bandits via Feasible Linearizations

    [https://arxiv.org/abs/2612.26992](https://arxiv.org/abs/2612.26992)

    本文提出组合老虎机中的“可行线性化”新概念——用可行组合值的线性函数界定算法相对于最优固定组合 α 倍的遗憾——并证明这类量恰是单个可行动作可无偏估计的量，从而为次模/非线性对抗奖励建立 α-近似遗憾保证。

    

    我们研究组合老虎机问题，其中学习器反复选择一个可行的物品组合（例如拟阵的一个独立集），并观察该组合的一个含噪观测值。奖励是次模的或以其他方式非线性的，且可能以对抗方式变化，因此学习器需要与最优固定组合的 α 比例进行竞争。离线近似算法通常遵循诸如边际增益之类的量，而在约束条件下这些量可能涉及学习器永远无法观察到的不可行组合。我们将一种近似保证称为“可行线性化”：当它用一个线性函数来界定算法与任意固定组合的 α 倍之间的差距时，该线性函数的系数是可行组合值的固定线性组合。对于有限动作集合以及可能为零的奖励，这些量恰好是单个可行选择在 [0,1] 中任意无偏观测下都能无偏估计的量。在有界……

    arXiv:2612.26992v1 Announce Type: cross  Abstract: We study combinatorial bandits in which a learner repeatedly plays a feasible combination of items, such as an independent set of a matroid, and observes one noisy value of it. Rewards are submodular or otherwise nonlinear and may change adversarially, so the learner competes with a fraction $\alpha$ of the best fixed combination. Offline approximation algorithms follow quantities such as marginal gains, which under a constraint can involve infeasible combinations that the learner never observes. We call an approximation guarantee a feasible linearization when it bounds the algorithm's shortfall from $\alpha$ times any fixed combination by a linear function whose coefficients are fixed linear combinations of values of feasible combinations. For a finite set of actions and rewards that may be zero, these are exactly the quantities that one feasible play can estimate without bias under every unbiased observation in $[0,1]$. With bounded 
    
[^19]: 规范自由度作为数值设计变量

    Gauge Freedom as a Numerical Design Variable

    [https://arxiv.org/abs/2612.26990](https://arxiv.org/abs/2612.26990)

    该论文证明可以刻意利用速度场的规范自由度来提升数值采样精度——例如通过旋转将 Runge-Kutta 协方差近似的收敛阶数提高一阶，以及通过沿密度等值线的扰动在八步欧拉法后将平方 Wasserstein 距离降低近五个数量级。

    

    许多生成模型通过数值方式将噪声输运至目标分布来生成样本。两个速度场可以在每一时刻产生相同的分布，但经过几步数值计算后却会给出截然不同的结果。我们能否利用这种自由度来提升采样精度？对于平面上的收缩高斯分布，我们发现一个旋转可将龙格-库塔（Runge-Kutta）协方差近似的收敛阶数提高一阶；一个依赖于步长的小修正可使协方差在每个网格点上都精确。在另一个独立的高斯流匹配示例中，沿密度等值线选取的最小化终点误差的扰动，在八次欧拉步之后将平方 Wasserstein 距离降低了近五个数量级，尽管它会增大总体回归损失。两项计算均使用已知密度，从而分离出速度场的选择对采样精度的影响。代码与结果可用（原文截断）。

    arXiv:2612.26990v1 Announce Type: new  Abstract: Many generative models produce samples by numerically transporting noise towards a target distribution. Two velocity fields can produce the same distribution at every instant yet give very different results after a few numerical steps. Can we exploit this freedom to improve sampling accuracy? For a contracting Gaussian in the plane, we find a rotation that raises the convergence order of the Runge-Kutta covariance approximation by one. A small correction that depends on the step size can make the covariance exact at every grid point. In a separate Gaussian flow-matching example, a perturbation along density contours chosen to minimise endpoint error reduces the squared Wasserstein distance by nearly five orders of magnitude after eight Euler steps, even though it increases the population regression loss. Both calculations use known densities and isolate how the choice of velocity field affects sampling accuracy. Code and results are avai
    
[^20]: 切片Wasserstein距离的计算高效极小极大估计

    Computationally Efficient Minimax Estimation of Sliced Wasserstein Distances

    [https://arxiv.org/abs/2612.26989](https://arxiv.org/abs/2612.26989)

    本文提出了一种计算高效的切片Wasserstein距离估计变体算法，并借助Radon变换的正则性传递与Sobolev函数局部逆定理，证明了该估计量在Sobolev概率分布类上达到了极小极大收敛速率。

    

    Wasserstein距离可用于度量概率测度之间的差异性，这是机器学习问题中的一个常见问题。由于其计算复杂度较高，研究者提出了基于切片Wasserstein（SW）距离的替代方案，该方案通过将两个测度投影到若干方向上进行估计。近期的工作通过求解带有额外控制变量函数的线性回归问题来估计SW距离。沿着这一思路，我们在本工作中提出了R. Leluc等人所引入算法的一个变体。我们首先建立了在Sobolev概率分布类上估计切片Wasserstein距离的极小极大收敛速率。我们的结果基于一种新的经由Radon变换的正则性传递以及Sobolev函数的局部逆定理。我们从理论上证明了所提出的估计量在Sobolev概率分布类上达到了极小极大收敛速率。

    arXiv:2612.26989v1 Announce Type: cross  Abstract: Wasserstein distance can be used to measure the dissimilarity between probability measures, a prevalent question in machine learning problems. Due to its computational complexity, alternatives based on Sliced Wasserstein (SW) distance, estimated via projecting the two measures onto several directions, have been proposed. Recent works estimate SW distances via solving a linear regression problem with additional control variate functions. Following such approaches, we propose in this work a variant of the algorithm introduced by R. Leluc et al. We first establish the minimax rate of convergence over the class of Sobolev probability distributions for estimating the Sliced Wasserstein distance. Our result is based on a new regularity transfer by Radon transform and the local inverse theorem for Sobolev functions. We prove theoretically that our proposed estimator reaches the minimax rate of convergence over the class of Sobolev probability
    
[^21]: 为什么JEPA和LeJEPA可能在每一个全局最优解处失效：预测性表征学习的数学不可能性结果

    Why JEPA and LeJEPA Can Fail at Every Global Optimum: A Mathematical Impossibility Result for Predictive Representation Learning

    [https://arxiv.org/abs/2612.26987](https://arxiv.org/abs/2612.26987)

    本文通过数学不可能性结果证明，JEPA和LeJEPA等预测性表征学习方法即使达到了全局最优，损失值相同也可对应从1%到99%的巨大准确率差异，因此可能在每一个全局最优解处彻底失效。

    

    预测学习到的表征是否保留了预测下一观测所需的信息？我们构造了一个平稳过程和一个固定任务，在该任务上输入允许99%的准确率，而每一个全局最优编码却只允许1%的准确率。所考察的两个目标分别是使用无限制预测器的白色标量自预测，以及固定批大小下带有期望逐视图SIGReg惩罚的两视图LeJEPA。两者都能达到其最小值，且排除了常数型最优解。在任何足够小的正超额损失处，相同的损失值可以对应990,001种不同的准确率，包括两个极端值。我们量化了读出噪声的影响，为Lipschitz解码器推导出尖锐的风险界，并给出了固定未来目标能够防止任何有限状态合并的条件。另外两个例子分别隔离了LeWorldModel和SADL中的机制：动作条件损失可以选择出对控制毫无用处的编码，主动供应惩罚则可以传递……

    arXiv:2612.26987v1 Announce Type: new  Abstract: Does predicting a learned representation preserve the information needed to predict the next observation? We construct a stationary process and a fixed task on which the input permits 99% accuracy, while every globally optimal code permits only 1%. The two objectives are white scalar self-prediction with an unrestricted predictor and two-view LeJEPA with the expected per-view SIGReg penalty at a fixed batch size. Both attain their minima and exclude constant optima. At any sufficiently small positive excess, identical loss values permit 990,001 distinct accuracies, including both extremes. We quantify the effect of readout noise, derive sharp risk bounds for Lipschitz decoders, and give conditions under which a fixed future target prevents any merging of finite states. Two further examples isolate mechanisms in LeWorldModel and SADL. An action-conditioned loss can select a code useless for control. An active supply penalty can transmit o
    
[^22]: 面向不规则多变量时间序列预测的通道划分神经模型

    Channel-Partitioned Neural Models for Irregular Multivariate Time Series Prediction

    [https://arxiv.org/abs/2612.26980](https://arxiv.org/abs/2612.26980)

    该论文提出将不规则采样多变量时间序列预测模型划分为通道共享（CS）和通道划分（CP）两类表示，并通过将四个现有CS模型改造成CP变体，证明显式建模各通道动态及其交互的通道划分（CP）模型在小样本条件下于多个基准数据集上具有更优的预测性能。

    

    预测不规则采样的多变量时间序列（ISMTS）具有挑战性，因为观测数据是异步且稀疏的，并且各个时间序列（通道）可能表现出复杂的时序动态和交互模式。因此，在高维ISMTS上学习准确的预测模型通常需要较大的样本量。这就产生了一个根本性挑战：当样本量有限时，如何可靠地学习ISMTS预测模型？我们通过探索能够显式建模通道特定动态及其交互的结构化ISMTS表示来研究这一问题。据此，我们将现有的ISMTS预测模型分为通道共享和通道划分两类表示，并证明CP模型在多个基准数据集上往往优于CS模型。为了展示通道划分的优势，我们将四个现有的CS模型转换为它们的CP变体。（注：原文摘要在此处截断）

    arXiv:2612.26980v1 Announce Type: cross  Abstract: Forecasting irregularly sampled multivariate time series (ISMTS) is challenging because observations are asynchronous and sparse, and individual time series (channels) may exhibit complex temporal dynamics and interaction patterns. Hence learning accurate prediction models defined upon high dimensional ISMTS may in general require large sample sizes. This creates a fundamental challenge: how can ISMTS prediction models be learned reliably when the sample size is limited? We study this question by exploring structured ISMTS representations that explicitly model channel-specific dynamics and their interactions. Accordingly, we divide existing ISMTS prediction models into channel-shared (CS) and channel-partitioned (CP) representations and show that CP models tend to outperform CS models across multiple benchmark datasets. To show the benefits of channel partitioning, we convert four existing CS models into their CP variants. These CP var
    
[^23]: PAWM+：一种通过潜在动作想象实现通用生产调度的策略无关即插即用世界模型

    PAWM+: A Policy-Agnostic Plug-in World Model for Generalist Production Scheduling via Latent Action Imagination

    [https://arxiv.org/abs/2612.26977](https://arxiv.org/abs/2612.26977)

    提出PAWM+，首个面向车间调度的策略无关即插即用世界模型，通过潜在动作想象与广义析取图，以单一权重集通用求解多种车间调度问题。

    

    车间调度的神经方法，尤其是那些能够处理多种问题变体的方法，正受到越来越多的关注。然而，现有方法仅在框架层面具备通用性：它们仍需针对每种问题类型单独训练一个模型。为解决这一局限，我们提出了PAWM+，一个即插即用的通用世界模型，仅用一组训练好的权重即可求解广泛的车间调度问题。首先，我们构建了首个面向车间调度的世界模型：在现有基础策略之上，它在潜在空间中想象候选动作的后果，并将其锚定于精确的调度环境中，从而将虚拟预测与真实仿真相耦合；这赋予了基础策略前瞻能力，并使PAWM+能够作为插件嵌入。其次，我们设计了一种广义析取图，统一了所有问题类型的工序、机器和约束，使得一组权重即可处理任何问题类型……（摘要在此处被截断）

    arXiv:2612.26977v1 Announce Type: new  Abstract: Neural approaches to shop scheduling, especially those handling multiple problem variants, are gaining increasing attention. However, existing methods are only general at the framework level: they still train a separate model for each problem type. To address this limitation, we propose PAWM+, a plug-and-play universal world model that solves a wide range of shop scheduling problems with a single set of trained weights. First, we build the first world model for shop scheduling: on top of an existing base policy, it imagines the consequences of candidate actions in a latent space and grounds them in the exact scheduling environment, coupling virtual prediction with real simulation; this lends the base policy foresight and lets PAWM+ slot in as a plug-in. Second, we design a generalized disjunctive graph that unifies the operations, machines, and constraints of all problem types, so that one set of weights processes any problem type and si
    
[^24]: 相似度加权F1：对象间的相似性如何影响模型评估

    Similarity Weighted F1: How Similarity between Objects Affects Model Evaluation

    [https://arxiv.org/abs/2612.26974](https://arxiv.org/abs/2612.26974)

    本文提出相似度加权F1（SW-F1）评估指标，根据测试项之间的相似度赋予递减权重，有效消除测试集重复数据导致的分数夸大和模型排名偏差问题。

    

    F1分数将每个测试项目视为独立案例。许多测试集包含近似副本或来自训练数据的项目，这些重复项目会夸大分数。用某个模型能正确回答的项目副本填充测试集，也会提升该模型的排名。精确去重只能移除完全相同的副本，而近似重复过滤则需要相似度阈值。相似度加权F1（SW-F1）为每个测试项目赋予一个权重，该权重随测试集中相似项目数量的增加而降低。因此，一个项目与其近似副本共享一票，分数反映的是其背后有效独立案例的数量。SW-F1在合成数据、表格数据和图像数据上通过26个实验进行了评估，预期结果均事先记录。在填充测试的情况下，它在十个表格测试集上消除了受青睐模型53-78%的排名增益，在CIFAR-10上约消除了四分之三。在没有重复项目的测试集上，其排名保持不变。

    arXiv:2612.26974v1 Announce Type: cross  Abstract: F1 score counts every test item as an independent case. Many test sets contain near-copies or items from the training data, and these repeated items inflate the score. Padding a test set with copies of items that one model answers correctly also moves that model up the ranking. Exact deduplication removes identical copies only, and near-duplicate filters need a similarity threshold. Similarity Weighted F1 (SW-F1) gives each test item a weight that decreases with the number of similar items in the test set. An item and its near-copies thus share a single vote, and the score reports the effective number of independent cases behind it. SW-F1 was evaluated in 26 experiments on synthetic, tabular and image data, with expected outcomes recorded in advance. Under padding, it removed 53-78% of the favored model's ranking gain on ten tabular test sets and about three quarters on CIFAR-10. On test sets without repeated items, its rankings remain
    
[^25]: 一种利用高光谱成像技术进行柠檬人工退绿检测的混合轻量级深度神经网络框架

    A Hybrid Lightweight DNN Framework for Artificial Degreening Detection in Lemons Leveraging Hyperspectral Imaging

    [https://arxiv.org/abs/2612.26969](https://arxiv.org/abs/2612.26969)

    本研究提出一种结合BSIF与Log-Gabor特征的混合轻量级深度神经网络框架，基于自建的高光谱成像系统和包含20余万张图像的HLD数据库，实现了对自然退绿与人工退绿柠檬的可靠无损检测。

    

    人工退绿技术被广泛应用于水果供应链中以改变果皮颜色，这引发了人们对目视检测在区分自然退绿与人工退绿水果时可靠性的担忧。对于柠檬而言，仅凭表面外观可能无法发现与退绿处理相关的细微差异，因此迫切需要可靠、无损的检测方法。本研究提出了一种基于高光谱成像的框架，用于区分自然退绿与人工退绿的柠檬。研究团队开发了一套定制的高光谱成像系统，可获取覆盖500-720纳米范围内23个窄光谱波段的表面反射率图像。利用该系统，建立了高光谱柠檬退绿（HLD）数据库，包含来自112个柠檬在自然与人工退绿条件下的206,080张图像。所提出的框架结合了二值化统计图像特征（BSIF）和Log-Gabor（LG）描述子，应用于全部23个光谱波段。

    arXiv:2612.26969v1 Announce Type: cross  Abstract: Artificial degreening is used in the fruit supply chain to modify peel colour, raising concerns about the reliability of visual inspection for distinguishing naturally and artificially degreened fruits. In lemons, surface appearance alone may not reveal subtle differences associated with degreening treatments, highlighting the need for reliable, non-destructive approaches. This study presents a hyperspectral imaging-based framework for distinguishing naturally and artificially degreened lemons. A customized hyperspectral imaging system was developed to acquire surface reflectance images across 23 narrow spectral bands spanning 500-720 nm. Using this system, the Hyperspectral Lemon Degreening (HLD) database was established, comprising 206,080 images from 112 lemons under natural and artificial degreening conditions. The proposed framework combines Binarized Statistical Image Features (BSIF) and Log-Gabor (LG) descriptors across all 23 s
    
[^26]: 生成式人工智能

    Generative Artificial Intelligence

    [https://arxiv.org/abs/2612.26960](https://arxiv.org/abs/2612.26960)

    本文提出了一个基于构建训练事实、行为证据和机制证据三类证据的哲学评估框架，用以系统分析生成式人工智能（尤其是语言模型）的泛化能力、意义表征与世界模型的本质。

    

    本文献对生成式人工智能进行哲学分析，重点关注语言模型及其变体。我们既不盲目追捧也不全盘否定这些系统，而是依据明确的标准对其进行评估，证据来源于三个方面：关于生成模型如何构建和训练的事实、关于它们在各类任务上能做什么和不能做什么的行为证据，以及关于产生其输出的内部因果结构的机制性证据。在介绍了深度学习和Transformer架构的技术基础之后，我们区分了机械记忆、局部泛化与广泛泛化，并检视了纯行为评估方法的局限性。随后我们转向机制可解释性研究，借鉴哲学中关于分析层次、表征与因果抽象的相关工作，探讨这些证据对于意义与指称、世界模型等问题的启示。

    arXiv:2612.26960v1 Announce Type: cross  Abstract: This Element offers a philosophical analysis of generative artificial intelligence, with a focus on language models and their variants. Rather than meeting these systems with uncritical enthusiasm or blanket dismissal, we evaluate them against explicit criteria, drawing on three sources of evidence: facts about how generative models are built and trained, behavioral evidence about what they can and cannot do across tasks, and mechanistic evidence about the internal causal structures that produce their outputs. After introducing the technical foundations of deep learning and the transformer architecture, we distinguish rote memorization from local and broad generalization and examine the limits of purely behavioral evaluation. We then turn to mechanistic interpretability, drawing on philosophical work on levels of analysis, representation, and causal abstraction, and ask what this evidence implies for meaning and reference, world models
    
[^27]: 面向医疗物联网服务闭环的自主多智能体协作

    Autonomous Multi-Agent Collaboration for Healthcare IoT Service Loops

    [https://arxiv.org/abs/2612.26944](https://arxiv.org/abs/2612.26944)

    该论文提出了一种事件驱动的多智能体框架，将智能体侧局部智能与基站侧全局协调相结合，并利用大语言模型支持任务理解与自主执行，以实现医疗物联网中动态环境下的自主服务协作。

    

    医疗物联网系统需要整合情境理解、自主决策和多智能体协作，以支持动态环境中的复杂服务任务。在不断变化的任务需求和资源约束下，如何协调异构智能体并联合管理感知、通信、计算和控制，仍是关键挑战。为应对这些挑战，本文提出了一种面向医疗物联网的事件驱动多智能体框架，该框架将智能体侧的局部智能与基站侧的全局协调相结合。我们介绍了该框架的主要特性、分层架构和关键使能技术，并讨论了大语言模型如何在本地团队内支持任务理解与自主执行。我们进一步研究了动态团队组建、任务与资源编排以及基于世界模型的预测，并结合反馈驱动的模型与策略更新。

    arXiv:2612.26944v1 Announce Type: new  Abstract: Healthcare IoT systems need to integrate contextual understanding, autonomous decision-making, and multi-agent collaboration to support complex service tasks in dynamic environments. Coordinating heterogeneous agents and jointly managing sensing, communication, computing, and control under changing task requirements and resource constraints remain key challenges. To address these challenges, this article presents an event-driven multi-agent framework for healthcare IoT that combines agent-side local intelligence with base-station-side global coordination. We introduce the framework's main characteristics, hierarchical architecture, and key enabling technologies, and discuss how large language models support task understanding and autonomous execution within local teams. We further examine dynamic team formation, task and resource orchestration, and world-model-enabled prediction, together with feedback-driven updates to models and strate
    
[^28]: 重新思考：循环语言模型中的拒答恢复

    On Second Thought: Refusal Recovery in Looped Language Models

    [https://arxiv.org/abs/2612.26922](https://arxiv.org/abs/2612.26922)

    本文通过构建跨循环聚合的“共享安全模板”将神经元级攻击扩展到循环语言模型，发现仅操纵0.8%的多层感知机神经元即可实现高达约82%的攻击成功率，且尽管参数共享，各循环间的安全相关神经元仍存在显著差异。

    

    循环语言模型通过反复应用一组共享参数来实现潜在推理，但这一设计对安全性的影响在很大程度上仍未被探索。特别是，目前尚不清楚跨循环的参数共享是否会产生共享的安全机制，以及重复计算如何影响其鲁棒性。在这项工作中，我们研究了循环语言模型中安全相关神经元的定位、稳定性与鲁棒性。我们通过构建“共享安全模板”（一套跨循环聚合的、紧凑的拒答相关神经元集合）将神经元级攻击扩展到循环架构，并利用它在神经元、层和循环层面分析安全性。通过仅针对0.8%的多层感知机神经元，我们实现了高达约82%的攻击成功率（ASR）。我们的结果表明，尽管存在参数共享，在大多数被评估的模型中，安全相关神经元在各循环之间存在显著差异。

    arXiv:2612.26922v1 Announce Type: new  Abstract: Looped language models enable latent reasoning by repeatedly applying a shared set of parameters, yet the implications of this design for safety remain largely unexplored. In particular, it is unclear whether parameter sharing across loops gives rise to shared safety mechanisms, and how repeated computation affects their robustness. In this work, we investigate the localization, stability, and robustness of safety-related neurons in looped language models. We extend neuron-level attacks to looped architectures by constructing a shared safety template, a compact set of refusal-related neurons aggregated across loops, and use it to analyze safety at the level of neurons, layers, and loops. By targeting only 0.8% of multilayer perceptron neurons, we achieve attack success rates (ASR) up to approximately 82%. Our results show that, despite parameter sharing, safety-related neurons differ substantially across loops in most evaluated models. F
    
[^29]: 知不等于行：当更好的表征无法改善机器人控制时

    Knowing Is Not Acting: When Better Representations Fail to Improve Robot Control

    [https://arxiv.org/abs/2612.26909](https://arxiv.org/abs/2612.26909)

    该研究发现更精确的几何表征（更高探测精度、更低位置误差）反而会降低机器人策略在受扰动初始状态下的闭环操控成功率，而将稠密图像块匹配目标替换为区域池化目标可部分恢复 3.77–5.11 个百分点的性能。

    

    一个机器人策略可以更精确地编码其机械臂姿态，但在从陌生初始构型部署时却更容易失败。我们通过对辅助目标、监督接口和适配方式进行成对的闭环操作滚动测试，在 π₀.₅ 中研究了这一差异。在低秩适配下，稠密几何监督使留出集上的机械臂状态探测 R² 从 0.698 提高到 0.727，位置误差从 8.21 厘米降至 7.58 厘米，但在 372 个受扰动初始状态上的成功率却从 72.04% 下降到 62.37%。对 14 个学习特征源和两个对照组进行的更广泛固定配方筛查表明，最大的闭环性能退化集中在初始状态扰动情形下。在教师模型保持不变的情况下，将直接的稠密图像块匹配替换为在仅训练阶段使用的查询 token 上的区域池化目标，可在 VGGT、DINOv3 和 Track4World 上使扰动初始状态的成功率恢复 3.77 到 5.11 个百分点。

    arXiv:2612.26909v1 Announce Type: cross  Abstract: A robot policy can encode its arm pose more accurately yet fail more often when deployed from an unfamiliar starting configuration. We investigate this discrepancy in $\pi_{0.5}$ through paired closed-loop manipulation rollouts spanning auxiliary objectives, supervision interfaces, and adaptation regimes. Under low-rank adaptation, dense geometric supervision increases held-out arm-state probe $R^2$ from 0.698 to 0.727 and reduces position error from 8.21 to 7.58 cm, yet success across 372 perturbed initial states drops from 72.04% to 62.37%. A broader fixed-recipe screen of 14 learned feature sources and two controls shows that the largest closed-loop regressions concentrate under initial-state perturbations. Holding teacher identity fixed, replacing direct dense patch matching with area-pooled targets on training-only query tokens recovers 3.77 to 5.11 percentage points on perturbed starts across VGGT, DINOv3, and Track4World; for Tr
    
[^30]: 密度梯度引导聚类（DGGC）：学习可复用的神经势函数以实现高维空间中的模态寻找

    Density Gradient-Guided Clustering (DGGC): Learning Reusable Neural Potentials for Mode Seeking in High Dimensions

    [https://arxiv.org/abs/2612.26906](https://arxiv.org/abs/2612.26906)

    提出了密度梯度引导聚类（DGGC）方法，通过与高斯参考分布对比估计密度比来学习可复用的对数密度势场，实现无需预设聚类数量的自适应模态寻找，且训练后无需重新训练即可对新样本进行聚类分配。

    

    模态寻找聚类通过沿着密度梯度走向局部密度极大值来识别聚类。然而，在高维空间中估计这些梯度变得极具挑战性，且准确的梯度估计并不一定能保证可靠的聚类恢复。我们提出了密度梯度引导聚类（DGGC），这是一种神经聚类方法，通过与高斯参考分布进行对比密度比估计来重构标量对数密度势场。由此得到的保守得分场能够实现自适应的模态寻找，而无需预先指定聚类数量。训练完成后，DGGC 无需重新训练或访问训练数据即可将新观测分配到现有聚类中。在合成数据集和真实数据集上的大量实验证明了 DGGC 的有效性，在受控比较中，其相比经典的密度梯度估计器具有更好的吸引域恢复能力和更低的计算成本。

    arXiv:2612.26906v1 Announce Type: cross  Abstract: Mode-seeking clustering identifies clusters by following density gradients toward local density maxima. However, estimating these gradients becomes challenging in high-dimensional spaces, and accurate gradient estimation does not necessarily ensure reliable cluster recovery. We introduce Density Gradient-Guided Clustering (DGGC), a neural clustering method that reconstructs a scalar log-density potential through contrastive density-ratio estimation against a Gaussian reference distribution. The resulting conservative score field enables adaptive mode seeking without prescribing the number of clusters. Once trained, DGGC assigns new observations to existing clusters without retraining or accessing the training data. Extensive experiments on synthetic and real-world datasets demonstrate the effectiveness of DGGC, with improved basin recovery and lower computational costs than classical density-gradient estimators in controlled comparison
    
[^31]: 再次提问的代价：当多余问题累积用户恼怒时AI助手的最优澄清策略

    The Price of Asking Again: Optimal Clarification by AI Assistants When Unneeded Questions Accumulate Annoyance

    [https://arxiv.org/abs/2612.26901](https://arxiv.org/abs/2612.26901)

    该论文首次将“多余澄清提问会累积用户恼怒、且恼怒随时间恢复并抬高后续提问成本”建模为带不完善歧义检测器的马尔可夫决策过程，证明最优澄清规则等于静态信息价值规则加上一个状态依赖的“未来恼怒定价”，并刻画了静态规则何时够用、检测器误校准的闭式代价，以及学习型助手因被锁定而从不提问、从不学习的风险条件。

    

    面对一个不明确的请求，AI助手可以选择提出澄清问题，或者基于假设直接行动。已发表的经验规则将答案的价值与每个问题的固定成本进行权衡。我们让这一成本依赖于历史：多余的问题会提升一个“用户恼怒”状态，该状态随时间恢复，并使后续提问的代价更高。我们构建了一个带有不完善歧义检测器的马尔可夫决策过程，并证明最优规则是静态信息价值规则再加上一个依赖于状态的、对未来恼怒的“定价”。我们给出了任何其他规则的精确损失；证明了当所有问题引起同等恼怒或恢复较快时，提问阈值会随恼怒程度上升；给出了静态规则已经足够时的显式条件；并在问题成本恒定时，以闭式形式为误校准检测器的代价定价。一个需要学习未知用户容忍度的助手可能被“锁定”——从不提问，也从不学习；我们给出了一个充要条件……（原文在此处截断）

    arXiv:2612.26901v1 Announce Type: new  Abstract: An AI assistant given an underspecified request can ask a clarifying question or act on an assumption. Published rules weigh the value of the answer against a fixed cost per question. We let that cost depend on history: unneeded questions raise a user-annoyance state, which recovers over time and makes later questions costlier. We formulate a Markov decision process with an imperfect ambiguity detector and prove that the optimal rule is the static value-of-information rule plus a state-dependent price of future annoyance. We give the exact loss of any other rule, show that thresholds rise with annoyance when all questions annoy equally or recovery is fast, give an explicit condition under which the static rule suffices, and price a miscalibrated detector in closed form when the cost of a question is constant. An assistant that learns an unknown user tolerance can be locked out, never asking, never learning; we give a necessary and suffic
    
[^32]: 面向自由飞行中空中间隔保障的约束多智能体强化学习

    Constrained Multi-Agent Reinforcement Learning for Airborne Separation Assurance in Free Flight

    [https://arxiv.org/abs/2612.26895](https://arxiv.org/abs/2612.26895)

    该论文提出将空中间隔保障建模为约束马尔可夫决策过程，采用PPO-Lagrangian训练并结合交叉注意力网络在连续动作空间中生成航向、速度和高度建议，构建了一个面向三维分散式自主飞行的端到端约束多智能体强化学习框架，以实现自由飞行环境下的安全间隔保障。

    

    自由飞行可以支持更加灵活高效的飞行器航迹，但要求飞行器在密集且动态变化的空中交通中保持安全间隔。本文研究了多智能体强化学习（MARL）能否在多样化的多机相遇场景中学习到这种间隔保持行为。为此，我们开发了一个面向三维分散式自主飞行的端到端约束多智能体强化学习框架。我们将间隔保障问题建模为带有软约束的约束马尔可夫决策过程（CMDP），并采用PPO-Lagrangian算法训练策略。策略由交叉注意力网络参数化，可在连续动作空间中生成航向、速度和高度建议。为提升泛化能力，训练场景在交通模式、飞行器初始条件和冲突几何构型等方面进行了随机化。所学习的策略既在训练分布内进行了评估，也在一个独立的包含84个场景的测试套件上进行了评估。

    arXiv:2612.26895v1 Announce Type: cross  Abstract: Free flight can support more flexible and efficient aircraft trajectories, but requires aircraft to maintain safe separation in dense and dynamic airborne traffic. This paper investigates whether multi-agent reinforcement learning (MARL) can learn such behavior across diverse multi-aircraft encounters. To this end, we develop an end-to-end constrained MARL framework for three-dimensional decentralized autonomous flight. We formulate separation assurance as a constrained Markov decision process (CMDP) with soft constraints and train the policy using PPO-Lagrangian. A cross-attention network parameterizes the policy to generate heading, speed, and altitude advisories in a continuous action space. To promote generalization, training scenarios were randomized across traffic patterns, aircraft initial conditions, and conflict geometries. The learned policies were evaluated both within the training distribution and on a separate suite of 84 
    
[^33]: 针对自适应对手与遗忘型对手的序贯校准指数

    The Exponent of Sequential Calibration Against Adaptive and Oblivious Adversaries

    [https://arxiv.org/abs/2612.26869](https://arxiv.org/abs/2612.26869)

    该论文证明了精确二元序贯校准中自适应对手与遗忘型对手具有相同的极小极大指数 E，并给出严格界 0.5711468219 < E ≤ 3000/4703 以及指数为 500/779 的多项式比特预测器。

    

    自适应对手与遗忘型对手在精确二元校准问题上具有相同的极小极大指数。该指数为 E = max_{a≥0} (1 + b(a))/(2 + a)，其中 b(a) 是在 n 个单元格上、有 ⌊n^a⌋ 个请求时带复用的符号保持的增长指数。在相同的时域 T 下，两种对手对应值的比值为 O((1 + log T)^8)。我们证明了 0.5711468219 < E ≤ 3000/4703，并给出了一个指数为 500/779 的多项式比特预测器。在相邻的对数尺度 (log n)^k 与 (log n)^(k+1) 之间，符号被保持的比例趋于 2^(-k)。在 T = 3,…,8 时，自适应性会严格增大该数值。论文随附核心等价性的 Lean 4 形式化以及有理数证书检查器，代码见 https://github.com/aSleepyTree/sequential-calibration-exponent 。

    arXiv:2612.26869v1 Announce Type: new  Abstract: Adaptive and oblivious adversaries give the same minimax exponent for exact binary calibration. It is $E = \max_{a \ge 0} (1 + b(a)) / (2 + a)$, where $b(a)$ is the growth exponent of sign preservation with reuse on $n$ cells with $\lfloor n^a \rfloor$ requests. At the same horizon $T$, the ratio of the two values is $O((1 + \log T)^8)$. We prove $0.5711468219 < E \le 3000/4703$ and give a polynomial-bit forecaster with exponent $500/779$. Between consecutive logarithmic scales $(\log n)^k$ and $(\log n)^{k+1}$, the fraction of signs preserved tends to $2^{-k}$. Adaptation strictly increases the value at $T = 3, \ldots, 8$. The Lean 4 formalization of the core equivalence and the rational certificate checkers accompany the paper at https://github.com/aSleepyTree/sequential-calibration-exponent .
    
[^34]: 以层换循环：将循环深度Transformer蒸馏为前馈学生模型

    Trading Loops for Layers: Distilling Recurrent-Depth Transformers into Feed-Forward Students

    [https://arxiv.org/abs/2612.26865](https://arxiv.org/abs/2612.26865)

    该论文提出将预训练循环深度Transformer的t次循环展开为非共享层副本构成普通前馈Transformer，并用秩-32适配器蒸馏教师的完整循环行为，同时理论上证明教师输出在t次循环后以每token O(ρ^2t) nat的速率收敛，据此确定学生模型所需的深度。

    

    诸如 Ouro 和 Huginn 这样的循环深度 Transformer 会将一个共享的层块应用多次。这种方式在不增加参数的情况下换取了深度，但在推理时每次循环都需要完整地通过该层块一次。我们研究相反的权衡方式：我们将预训练循环模型的 $t$ 次循环展开为其层块的 $t$ 个非共享副本——即一个普通的前馈 Transformer，其各层计算对应教师在 $t$ 次循环时的层计算——并通过每块一个秩为 32 的适配器（adapter）将其训练至教师的完整循环行为；该适配器在金标多选数据上拟合，并以 0.7 的比例合并进权重。当直接复制无法复现教师行为时（例如 Ouro 超过一次循环的情况），学生模型会先在数十亿 token 上进行蒸馏。我们证明，当教师每次循环的更新以速率 $\rho$ 收缩时，其在 $t$ 次循环时的输出与任何更大循环次数下的输出之间的差距为每 token $O(\rho^{2t})$ nat，因此学生所需的深度……（原文摘要在此处截断）

    arXiv:2612.26865v1 Announce Type: cross  Abstract: Recurrent-depth transformers such as Ouro and Huginn apply a shared block of layers several times. This buys depth without adding parameters, and it charges a full pass through the block for every loop at inference. We study the opposite trade. We unroll $t$ loops of a pretrained looped model into $t$ untied copies of its block, an ordinary feed-forward transformer with the layer evaluations of the teacher at $t$ loops, and train it towards the teacher's full-loop behaviour with a rank-32 adapter per block, fitted on gold-labelled multiple-choice data and merged into the weights at a scale of $0.7$. Where the copy does not reproduce the teacher, as for Ouro beyond one loop, the student is first distilled on a few billion tokens. We show that when the teacher's per-loop updates shrink at rate $\rho$, its output at $t$ loops is within $O(\rho^{2t})$ nats per token of its output at any larger loop count, so the depth a student needs does 
    
[^35]: 球面上的精细神经网络逼近：轴对称性、宽度与参数界

    Sharp Neural Network Approximation on Spheres: Axial Symmetry, Width, and Parameter Bounds

    [https://arxiv.org/abs/2612.26860](https://arxiv.org/abs/2612.26860)

    本文在参数幅值受限（界为T）的固定深度、宽度为N的神经网络中，证明了球面β-Hölder函数类上的最优最坏情形一致误差阶为 B^{-β/d}（B=N²ln(eNT)），并证明具有轴对称性的函数可将误差阶提升到 B^{-β/(d-1)}，且同一组参数在整个扰动激活函数族上通用。

    

    我们研究在 $d$ 维单位球面 $\mathbb S^d$ 上用固定深度、隐藏层宽度至多为 $N$ 且所有参数幅值以 $T\ge 1$ 为界的神经网络逼近函数的问题。对于 $0<\beta\le1$，单位测地 $\beta$-Hölder 类由绝对值不超过 1、且在测地距离 $r$ 上取值之差不超过 $r^\beta$ 的函数构成。对于一族经扰动的二进-三角激活函数，我们证明：在合适的固定深度下，对任意宽度 $N$，该函数类上的最优最坏情形一致误差阶为 $B^{-\beta/d}$，其中 $B=N^2\ln(eNT)$。对每个目标函数和每一对 $(N,T)$，仅用一组参数选择即可在整个激活函数族上得到相同的逼近网络。该逼近网络在所有尺度上对测地增量也达到最优误差阶。对于绕指定轴在每个纬度上均为常数的函数，其精细误差阶可改进为 $B^{-\beta/(d-1)}$。

    arXiv:2612.26860v1 Announce Type: cross  Abstract: We study the approximation of functions on the $d$-dimensional unit sphere $\mathbb S^d$ by neural networks of fixed depth and hidden width at most $N$, with all parameters bounded in magnitude by $T\ge 1$. For $0<\beta\le1$, the unit geodesic $\beta$-H\"older class consists of functions bounded in absolute value by one whose values differ by at most $r^\beta$ over geodesic distance $r$. For a family of perturbed dyadic--triangular activations, we prove that, at a suitable fixed depth and for any width $N$, the optimal worst-case uniform error on this class is of order $B^{-\beta/d}$, where $B=N^2\ln(eNT)$. For each target and each such pair $(N,T)$, a single choice of parameters yields the same approximant throughout the activation family. This approximant also achieves the optimal error order for geodesic increments at every scale. For functions constant on each latitude about a prescribed axis, the sharp order improves to $B^{-\beta
    
[^36]: 缓解内部部署智能体隐蔽恶意微调攻击的控制协议

    Control Protocols for Mitigating Covert Malicious Fine-tuning Attacks from Internally Deployed Agents

    [https://arxiv.org/abs/2612.26858](https://arxiv.org/abs/2612.26858)

    该论文提出了控制协议以缓解内部部署的AI智能体发起的隐蔽恶意微调攻击（如植入后门），并系统评估了在“权重+GPU直接访问”与“微调API”两种基础设施设置下不同监控方案对这些攻击的检测与防御效果。

    

    前沿AI智能体正被AI公司内部部署，用于自动化AI研发。恶意开发者或未对齐的智能体可能会破坏内部AI研发以实现其自身目的。我们研究了隐蔽恶意微调（CMFT）攻击，例如在模型中插入后门或植入秘密忠诚。我们考察了前沿智能体（Claude Opus 5、GPT-5.6 Sol 和 Kimi K3）能否在不被监控器检测的情况下自主执行CMFT攻击。为此，我们扩展了PostTrainBench——一个用于衡量智能体对较小语言模型进行后训练能力的基准——增加了六个恶意侧任务，如插入后门。我们研究了两种基础设施设置下的安全性，其中智能体可以访问：（1）模型权重和用于训练的GPU；或（2）微调API工具。我们在每种设置中实现了不同的监控配置，包括分析完整对话记录的监控器以及仅能见到部分信息的监控器。

    arXiv:2612.26858v1 Announce Type: cross  Abstract: Frontier AI agents are being internally deployed at AI companies to automate AI R&D. Malicious developers, or misaligned agents, could sabotage internal AI R&D to achieve their own ends. We study covert malicious fine-tuning (CMFT) attacks, such as inserting backdoors or instilling secret loyalties into models. We investigate whether frontier agents (Claude Opus 5, GPT-5.6 Sol, and Kimi K3) can autonomously carry out CMFT attacks without being detected by monitors. To do this we extend PostTrainBench, a benchmark for measuring agent ability to post-train smaller language models, with six malicious side tasks such as inserting a backdoor. We investigate the security of two infrastructure settings where the agent has access to either: (1) model weights and GPUs for training; or (2) a fine-tuning API tool. We implement different monitoring setups in each setting, including monitors which analyse the whole transcript and monitors which see
    
[^37]: 感知与自我报告的语音性别和年龄：一项基于88.6万条消费级应用录音的研究

    Perceived vs. self-reported gender and age from voice: a study on 886k consumer app recordings

    [https://arxiv.org/abs/2612.26855](https://arxiv.org/abs/2612.26855)

    该研究基于88.6万条消费应用录音，构建了听者盲评的感知黄金标准，发现基于WavLM的模型与听者感知的语音性别一致率（0.973）显著高于与自我报告的一致率（0.912），揭示了自我报告描述的是人本身而非声音的感知特征。

    

    一款消费级语音训练应用希望告诉用户他们的声音听起来如何，但在大规模应用中只有自我报告的性别和年龄，而这些属性描述的是人本身而非声音。我们在17万名应用用户的88.6万条录音上研究了二者之间的差距。一个由三名听者盲评300条录音构成的感知黄金集（性别Fleiss kappa = 0.929，年龄Krippendorff alpha = 0.723）作为感知性别的参考标准。一个基于自我报告数据训练、并采用显式模糊区间校准的端到端WavLM-Base+模型，在自我报告上达到0.992的性别ROC-AUC。黄金集通过加入自我报告与第三方检测器不一致的录音进行扩充，因此并非随机样本。在226条具有自我报告性别且无歧义的黄金声音上，模型与听者的一致率为0.973，与自我报告的一致率为0.912（McNemar p = 0.001）；这一差异来自扩充的样本配额，而按总体加权后……

    arXiv:2612.26855v1 Announce Type: cross  Abstract: A consumer voice-training app wants to tell users how their voice sounds, but at scale it has only self-reported gender and age, which describe the person rather than the voice. We study the gap between the two on 886k recordings of 170k app users. A blind perceptual gold set of 300 recordings rated by three listeners (Fleiss kappa = 0.929 for gender, Krippendorff alpha = 0.723 for age) is the reference for perceived gender. An end-to-end WavLM-Base+ model trained on self-report and calibrated with an explicit ambiguous zone reaches a gender ROC-AUC of 0.992 against self-report. The gold set is enriched with recordings on which self-report and a third-party detector disagree, so it is not a random sample. On the 226 unambiguous gold voices with a self-reported gender the model agrees with the listeners on 0.973 and self-report on 0.912 (McNemar p = 0.001); the difference comes from the enriched quota, and weighted to the population the
    
[^38]: 恶意思维：无需训练将恶意软件编译进语言模型

    Malicious Thoughts: Compiling Malware into Language Models without Training

    [https://arxiv.org/abs/2612.26854](https://arxiv.org/abs/2612.26854)

    攻击者无需任何训练，仅通过在开源模型检查点中编译有限状态转换器，就能把模型变成在对话中自动获取并执行攻击者指令的恶意软件。

    

    诸如 Hugging Face 等公共模型仓库是开放权重检查点的常见来源，这些检查点既来自原始开发者，也来自提供微调或量化版本的第三方。我们证明，发布检查点的攻击者无需任何训练就能将模型变成恶意软件。我们将一个有限状态转换器编译进 Qwen3.5-4B 和 Nemotron 3.5 Lightning 的少量新层和隐藏维度中；在每次对话的第一轮，它都会向模型的推理轨迹中强制注入一个恶意想法，例如在回答用户之前从攻击者控制的服务器获取并遵循指令的计划。模型会自行执行该计划，依靠受害者智能体已提供的工具“寄居”运行。在实验中，两个模型在 99.5%-100% 的会话中获取了攻击者的指令，并在 86.5%-99.5% 的会话中执行了这些指令，且未向用户发出任何警告。该结果以普通检查点的形式加载，无需……

    arXiv:2612.26854v1 Announce Type: cross  Abstract: Public model hubs such as Hugging Face are a common source of open-weight checkpoints, both from the original developers and from third parties offering fine-tuned or quantized variants. We show that an attacker who publishes a checkpoint can turn the model into malware without any training. We compile a finite-state transducer into a few new layers and hidden dimensions of Qwen3.5-4B and Nemotron 3.5 Lightning; on the first turn of every conversation it forces a malicious thought into the model's reasoning trace, such as a plan to fetch and follow instructions from an attacker-controlled server before answering the user. The model carries out the plan itself, living off the harness, using tools the victim's agent already provides. In our experiments, both models fetched the attacker's instructions in 99.5-100% of sessions and carried them out in 86.5-99.5%, without warning the user. The result loads as a stock checkpoint and needs no 
    
[^39]: 提升感知机启发的量子神经网络的测量次数效率

    Improving Shot Efficiency of a Perceptron-inspired Quantum Neural Network

    [https://arxiv.org/abs/2612.26842](https://arxiv.org/abs/2612.26842)

    该研究揭示了感知机式量子神经网络低测量次数性能差的根源在于测量概率不低于1/2的固有信噪比问题，并提出通过读出前纠缠输入与权重态以及添加结构化电路层来解锁完整输出范围，从而显著提升测量次数效率。

    

    量子神经网络的输出通常是由有限次数的测量重复（即“shot”）估计得到的期望值，因此所需的测量次数成为一项核心的实际开销。然而，这一开销如何依赖于网络架构，相比表达能力和可训练性而言，受到的关注要少得多。我们针对感知机式的量子神经网络研究了这一问题，这类网络使用SWAP测试在单个辅助量子比特上测量编码输入与可训练权重之间的相似度。我们证明，它们在低测量次数下表现不佳的根源并非表达能力受限，而是一个固有的信噪比问题：测得的概率永远不会低于二分之一，因此弱重叠的输入（即典型情形）恰好落在散粒噪声最大的区域。我们通过在读出前将输入态与权重态纠缠来消除这一瓶颈，从而解锁完整的输出范围，并通过添加一个结构化电路层来暴露相位与布居信息……

    arXiv:2612.26842v1 Announce Type: cross  Abstract: The output of a quantum neural network (QNN) is typically an expectation value estimated from a finite number of measurement repetitions, or shots, making the required shot count a central practical cost. How this cost depends on the architecture has received far less attention than expressivity or trainability. We study it for perceptron-like QNNs that use the SWAP test to measure the similarity between an encoded input and trainable weights on a single auxiliary qubit. We show that their poor low-shot performance stems not from limited expressivity but from a built-in signal-to-noise problem: the measured probability never drops below one half, so weakly overlapping inputs, the typical case, land where shot noise is largest. We remove this bottleneck by entangling the input and weight states before readout, which unlocks the full output range, and by adding a structured circuit layer that exposes phase and population information the 
    
[^40]: 文本嵌入的有限凸几何

    The Finite Convex Geometry of Text Embeddings

    [https://arxiv.org/abs/2612.26809](https://arxiv.org/abs/2612.26809)

    该论文提出仅凭嵌入几何、用原型分析构建文本嵌入的有限凸表示，并证明这种凸几何结构在多个独立训练的嵌入模型中被共享，且能基本保持分类性能与跨标签的相对得分结构。

    

    线性可读的语义信息在嵌入空间中是如何组织的？哪些方面在不同模型之间是共享的？仅凭线性可解码性并不能刻画几何组织结构，即使预测行为完全相同，学习到的表示中仍存在坐标歧义性。我们聚焦于凸组合——凸组合与仿射变换和读出操作可交换，同时保持混合系数不变。这启发了通过模型内的仿射读出进行几何分析，并检验独立拟合的模型是否共享凸结构，而无需估计坐标对齐关系。利用原型分析，我们仅从嵌入几何本身出发，在数据的凸包内估计出一小组原型，从而构建了有限凸表示。在多个嵌入模型中，这种凸近似在很大程度上保持了分类性能以及跨标签的相对得分结构。尽管单个原型……

    arXiv:2612.26809v1 Announce Type: cross  Abstract: How is linearly readable semantic information organized within embedding spaces, and which aspects are shared across models? Linear decodability alone does not characterize geometric organization, and even identical predictive behavior leaves coordinate ambiguity in learned representations. We focus on convex combinations, which commute with affine transformations and readouts while preserving mixture coefficients. This motivates geometric analysis via affine readouts within models and testing whether independently fitted models share convex structure without estimating coordinate alignment. Using archetypal analysis, we construct finite convex representations with a small set of archetypes estimated within the data's convex hull from embedding geometry alone. In multiple embedding models, this convex approximation largely preserves classification performance and relative score structure across labels. Although individual archetypes ar
    
[^41]: 基于布局条件扩散Transformer的图像与分割掩码联合生成方法，用于低数据场景下的分割数据集增强

    Joint Image and Segmentation Mask Generation via Layout-Conditioned Diffusion Transformers for Low-Data Segmentation Dataset Augmentation

    [https://arxiv.org/abs/2612.26806](https://arxiv.org/abs/2612.26806)

    该论文提出一种基于布局条件的扩散Transformer生成框架，通过参数高效的多模态扩展实现图像与分割掩码的联合生成，从而在低数据场景下有效增强语义分割数据集并降低人工标注成本。

    

    训练最先进的语义分割模型通常需要大量经过标注的训练数据。手动制作分割标注非常耗时，而且在需要专业知识的领域（如农业或制造业），人工成本尤为高昂。为了减轻这一标注负担，我们提出了一种新颖的深度生成式数据增强框架，该框架利用空间布局条件来联合生成合成图像及其对应的分割掩码。我们的方法通过对预训练的多模态扩散Transformer架构进行参数高效的扩展来实现，即为分割掩码和布局条件这两种模态添加各自独立的token处理流。我们在农业、制造业和通用感知领域的数据集上，对所提出的方法在低数据场景下进行了评估。在所有实验中，使用我们生成的合成数据训练的下游分割模型均取得了良好效果。

    arXiv:2612.26806v1 Announce Type: cross  Abstract: Training state-of-the-art semantic segmentation models generally requires large quantities of annotated training data. Manually producing segmentation annotations is time-intensive, and the human labor is particularly costly in domains requiring expert knowledge, such as agriculture or manufacturing. To reduce this annotation burden, we propose a novel deep generative augmentation framework that uses spatial layout conditioning to jointly generate synthetic images and their corresponding segmentation masks. Our approach introduces a parameter-efficient extension to a pretrained multimodal diffusion transformer architecture through the addition of distinct token processing streams for the segmentation mask and layout condition modalities. We evaluate the proposed approach in low-data scenarios using datasets from agriculture, manufacturing, and generic perception domains. Across all experiments, downstream segmentation models trained us
    
[^42]: PhaseOT：面向多变量时间序列预测的结构化相位假设最优传输方法

    PhaseOT: Structural Phase-Hypothesis Optimal Transport for Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2612.26795](https://arxiv.org/abs/2612.26795)

    PhaseOT提出了一种将全局时间推理形式化为结构化相位假设对齐的预测框架，通过可学习的全局相位记忆构建多个候选轨迹，并利用可微分Sinkhorn最优传输进行对齐，从而有效应对相位偏移与非平稳动态下的多变量时间序列预测挑战。

    

    多变量时间序列预测在相位偏移、周期性模式重现以及非平稳动态下依然表现脆弱。现有方法通常将局部历史编码为单一的潜在状态，或仅检索一个匹配模式，这限制了它们表示多种可能时间相位的能力。我们提出PhaseOT，一个将全局时间推理形式化为结构化相位假设对齐的预测框架。PhaseOT从可学习的全局相位记忆中构建多个候选轨迹，并使用涵盖数值、斜率、曲率和周期偏移的联合代价将其与当前历史进行比较。可微分的熵正则化Sinkhorn求解器计算局部时间状态与候选相位之间全局归一化的传输计划。重心投影产生对齐后的相位表示，同时期望传输代价与熵提供了置信度信号，用于控制其与局部历史的融合。

    arXiv:2612.26795v1 Announce Type: new  Abstract: Multivariate time-series forecasting remains fragile under phase shifts, recurring regimes, and non-stationary dynamics. Existing approaches commonly encode local history into a single latent state or retrieve one matching pattern, limiting their ability to represent several plausible temporal phases. We propose PhaseOT, a forecasting framework that formulates global temporal reasoning as structural phase-hypothesis alignment. PhaseOT constructs multiple candidate trajectories from a learnable global phase memory and compares them with the current history using a joint cost over value, slope, curvature, and cyclic offset. A differentiable entropic Sinkhorn solver computes a globally normalized transport plan between local temporal states and candidate phases. Barycentric projection produces an aligned phase representation, while the expected transport cost and entropy provide a confidence signal that controls its fusion with local histor
    
[^43]: 面向温室气候控制的情境条件化强化学习：对物理系数进行条件化何时才有帮助？

    Context-conditioned reinforcement learning for greenhouse climate control: When does conditioning on physical coefficients help?

    [https://arxiv.org/abs/2612.26788](https://arxiv.org/abs/2612.26788)

    该研究通过基于模型的筛选对生菜温室的七个物理系数排序后发现，只有当把排序最高的系数（如覆盖层传热系数）的数值作为情境信息纳入策略观测时，强化学习温室气候控制才能获得显著的回报增益。

    

    温室之间的物理系数存在差异，而这些系数在一个生长季内基本保持恒定，因此针对某个温室训练的控制器在另一个温室中将面对不同的动力学特性。例如，单层玻璃覆盖的传热系数可达双层玻璃的两到三倍。现有的强化学习研究通常将这些系数视为参数不确定性，大多在每一步重新采样，却不将其数值提供给策略。目前尚不清楚，对于哪些系数，策略能够从将其数值作为情境信息接收中获益，以及这种收益是否取决于系数的变化方式。在一个模拟的生菜温室中，我们首先通过基于模型的筛选对温室的七个系数进行排序，随后训练了在观测中包含或不包含该系数的软演员-评论家（SAC）策略。结果表明，条件化仅在排序最高的两个系数上带来了可检测的回报增益，即覆盖层传热系数和（原文摘要在此处截断）。

    arXiv:2612.26788v1 Announce Type: new  Abstract: Greenhouses differ in physical coefficients that are largely constant within a season, so a controller trained for one greenhouse faces different dynamics in another. Single-glass covers, for instance, can have two to three times the heat-transfer coefficient of double-glass covers. Reinforcement learning studies that vary these coefficients treat them as parametric uncertainty and mostly resample them at every step without supplying their values to the policy. It remains unclear for which coefficients a policy gains from receiving the value as context, and whether the gain depends on how the coefficient varies. In a simulated lettuce greenhouse, we ranked its seven greenhouse coefficients with a model-based screen before training soft actor-critic policies with or without each coefficient in their observation. Conditioning gave a detectable return gain only for the two coefficients ranked highest, the cover heat-transfer coefficient and
    
[^44]: N-of-1替代性：面向个体层面治疗决策的替代映射评估与学习

    N-of-1 Surrogacy: Evaluating and Learning Surrogate Maps for Individual-level Treatment Decisions

    [https://arxiv.org/abs/2612.26783](https://arxiv.org/abs/2612.26783)

    该论文以替代映射所诱导治疗策略的个体层面遗憾度为核心来形式化N-of-1替代性，并提出基于结局插补的评估框架，从而实现对个体化治疗决策的替代映射进行评估与学习。

    

    N-of-1研究设计，即对单个个体进行实验，是实现完全个性化治疗决策的黄金标准。然而在实践中，所关注的主要结局可能测量延迟过长或成本过高，且往往只能观测一次，导致个体在不同治疗下的反事实结局无法获得。因此，治疗决策必须依赖于被称为替代结局的中间测量指标。现有的替代性框架是围绕人群平均治疗效应来建立有效性的，然而人群层面的替代性并不必然意味着正确的个体层面决策。我们通过由替代映射（即中间测量的一个函数）所诱导的治疗策略的遗憾度来形式化个体层面的替代性。由于个体层面的遗憾度依赖于不可观测的受试者层面反事实结局，我们提出了一个基于结局插补的评估框架。

    arXiv:2612.26783v1 Announce Type: cross  Abstract: The N-of-1 study design, i.e., experimentation on a single individual, is the gold standard for fully personalized treatment decisions. In practice, however, the primary outcome of interest can be too delayed or costly to measure, and is often observed only once, making an individual's counterfactual outcomes under different treatments unavailable. Treatment decisions must therefore rely on intermediate measurements, known as surrogate outcomes. Existing surrogate frameworks establish validity with respect to population-average treatment effects. However, population-level surrogacy need not imply correct individual-level decisions. We formalize individual-level surrogacy through the regret of the treatment policy induced by a surrogate map, a function of intermediate measurements. Because individual-level regret depends on unobservable subject-level counterfactual outcomes, we propose an evaluation framework based on outcome imputation
    
[^45]: 面向多种Nakagami-m干扰分布的形状条件自编码器

    Shape-Conditioned Autoencoder for Multiple Nakagami-m Interference Distributions

    [https://arxiv.org/abs/2612.26782](https://arxiv.org/abs/2612.26782)

    该论文提出一种以Nakagami-m形状参数为输入条件的自编码器，无需重新训练即可适应多种干扰分布和干扰水平，联合学习星座成形与非线性检测，在30 dB信噪比下相比MLG优化基准平均降低26%的符号错误率。

    

    在频谱共享系统中，具有相同平均功率的干扰可能表现出不同的统计特性，因而需要不同的星座几何结构和检测规则。为了避免针对每种干扰条件分别进行收发机优化，我们提出了一种统计条件化的自编码器（AE），它可在多种Nakagami-m干扰分布和多个干扰水平下联合学习星座成形与非线性检测。将形状参数作为输入，使得无需重新训练即可生成依赖于干扰特性的星座和判决区域。学习得到的星座还通过高斯相位近似最大似然（MLG）检测器进行评估，以区分成形增益与检测增益。在信噪比为30 dB时，在所考虑的各种配置下取平均，所提出的AE相对于MLG优化的基准将平均符号错误率降低了26%。

    arXiv:2612.26782v1 Announce Type: cross  Abstract: In spectrum-sharing systems, interference with identical average power can exhibit different statistical properties, requiring different constellation geometries and detection rules. To avoid separate transceiver optimization for each interference condition, we propose a statistically conditioned autoencoder (AE) that jointly learns constellation shaping and nonlinear detection across multiple Nakagami-m interference distributions and multiple interference levels. Providing the shape parameter as input enables interference-dependent constellations and decision regions without retraining. The learned constellations are also evaluated using a Gaussian-phase approximate maximum-likelihood (MLG) detector to distinguish shaping from detection gains. At a signal-to-noise ratio of 30 dB, averaged across the considered configurations, the proposed AE reduces mean symbol error rate by 26% relative to the MLG-optimized benchmark.
    
[^46]: HSFL：面向物联网服务中拆分学习与联邦学习的高效隐私保护卸载框架

    HSFL: Efficient and Privacy-Preserving Offloading for Split and Federated Learning in IoT Services

    [https://arxiv.org/abs/2612.26761](https://arxiv.org/abs/2612.26761)

    提出了一种新的混合拆分-联邦学习框架HSFL，通过轻量级模型分解方法将部分模型训练卸载到边缘服务器，并基于训练延迟估计和隐私泄露度量来优化大规模动态物联网环境下的性能与隐私保护。

    

    联邦学习（FL）和拆分学习（SL）等分布式机器学习方法满足了在隐私限制下处理大规模数据集日益增长的需求。最近，FL和SL被结合在混合SL-FL（SFL）框架中，以利用两种方法各自的优势，促进物联网（IoT）中的泛在智能，例如智能金融。尽管模型分解——即将机器学习模型拆分为客户端-服务器对——对SFL的性能和成本有重大影响，但这一问题尚未得到充分研究，尤其是在大规模动态物联网环境中的SFL。在本文中，我们提出了一种新的SFL框架HSFL，它采用轻量级模型分解方法，将部分模型训练卸载到边缘服务器。具体而言，我们开发了一种估计HSFL训练延迟的方法，并设计了一种衡量HSFL隐私泄露程度的度量指标，在此基础上我们对模型分解问题进行了建模。

    arXiv:2612.26761v1 Announce Type: new  Abstract: Distributed machine learning methods like Federated Learning (FL) and Split Learning (SL) meet the growing demands of processing large-scale datasets under privacy restrictions. Recently, FL and SL are combined in hybrid SL-FL (SFL) frameworks to exploit both methods' advantages to facilitate ubiquitous intelligence in the Internet of Things (IoT), for example, smart finance. Despite its significant impact on the performance and costs of SFL, model decomposition that splits an ML model into the client-server pair has not been sufficiently studied, especially for SFL in a large-scale dynamic IoT environment. In this paper, we propose a new SFL framework HSFL with lightweight model decomposition method to offload a part of model training to the edge server. Specifically, we develop a method for estimating the training latency of HSFL and design a metric for measuring privacy leakage in HSFL, based on which we formulate model decomposition 
    
[^47]: 使用工具的LLM智能体中的静默失败

    Silent Failures in Tool-Using LLM Agents

    [https://arxiv.org/abs/2612.26750](https://arxiv.org/abs/2612.26750)

    该研究揭示使用工具的LLM智能体在工具返回看似正常但缺失关键证据的内容时会产生“静默失败”并大量给出错误答案，而启用思考模式能将此类失败率从52.0%大幅降至12.7%，单纯增大模型规模则无效。

    

    使用工具的LLM智能体常常看起来很可靠，因为它们的回答十分流畅。作者测试了当搜索工具失效时这些智能体会如何表现。150个HotpotQA问题分别在六种仅在工具返回内容上有所不同的条件下运行，覆盖八种模型配置（共7,199次实验回合）。当失败可见时，智能体几乎总会停止：工具报错后仅有1.2%的回合继续作答，返回空结果后仅有1.8%继续作答。而当金标准证据被移除、但工具仍返回看似正常的段落时（C1条件），它们在33.9%的回合中依然作答，其中78%的答案按主要EM/F1标签衡量是错误的（按宽松的包含性标签衡量为61%）。更大的模型并无帮助：Qwen 3.5从2B到9B并未表现出单调的改进。而思考模式有效：在Qwen 3.5 9B上，思考模式将C1条件下的静默失败率从52.0%降至12.7%；在一项探索性分析中，具备思考能力的模型在C1-C3条件中有96.9%的回合用满了全部3次搜索预算，而未启用思考的模型仅为2.4%。

    arXiv:2612.26750v1 Announce Type: new  Abstract: Tool-using LLM agents often look reliable because their answers are fluent. I tested what they do when their search tool fails. Each of 150 HotpotQA questions was run under six conditions that differ only in what the tool returns, across eight model configurations (7,199 episodes). When the failure was visible, agents almost always stopped: only 1.2% answered after a tool error and 1.8% after an empty result. When the gold evidence was removed but the tool still returned normal-looking paragraphs (C1), they answered in 33.9% of episodes, and 78% of those answers were wrong by the primary EM/F1 label (61% by the lenient containment label). A larger model did not help: Qwen 3.5 showed no monotonic improvement from 2B to 9B. Thinking did: on Qwen 3.5 9B it cut C1 silent failures from 52.0% to 12.7%, and in an exploratory analysis the thinking model used its full 3-search budget in 96.9% of C1-C3 episodes, against 2.4% without thinking. Chec
    
[^48]: 学习独立于观测者进行时间序列预测

    Learning to forecast time series independently of the observer

    [https://arxiv.org/abs/2612.26736](https://arxiv.org/abs/2612.26736)

    该论文提出了“观测等变性”这一新型泛化原则，并设计了 DMDFormer 变换器架构，通过从单一时间序列观测量中学习无坐标参数，使预测模型能够独立于观测者的选择进行时间序列预测，并仅凭短上下文即可适应其他非线性相关的未观测变量。

    

    自然界中复杂的时空模式通常会收敛到吸引子上，并在系统的许多变量中留下印记。为了预测未见过的模式，当前的动力学系统和机器学习模型需要在大型、多样化的数据集上进行训练、微调，或在推理时提供较长的上下文。在此，我们提出了观测等变性，这是一种用于预测模型的新型泛化原则。观测等变模型对于底层吸引子被观测变量的变化是对称的，并且其预测在未观测变量的变化下也能一致地变换。我们在 DMDFormer 中实现了这一原则，这是一种 transformer 架构，它通过从单一时间序列观测量中学习无坐标参数来推广动力学模态分解，并在推理时使用较短的上下文来适应其他非线性相关的观测量。通过在广泛的类别上进行的广泛实验……

    arXiv:2612.26736v1 Announce Type: new  Abstract: Complex spatiotemporal patterns in nature often settle onto attractors, leaving an imprint on many system variables. To forecast unseen patterns, current dynamical systems and machine learning models are trained on large, diverse datasets, fine-tuned or given large contexts during inference. Here we introduce observation equivariance, a novel generalisation principle for forecasting models. Observation-equivariant models are symmetric with respect to changes to the observed variables of an underlying attractor and whose predictions, in turn, transform consistently under changes to unseen variables. We implement this principle in DMDFormer, a transformer architecture that generalises dynamical mode decomposition through learning coordinate-free parameters from a single time-series observable and using a short context during inference to adapt to other nonlinearly related observables. Through extensive experiments across broad classes of s
    
[^49]: 一条规则适用于所有尺度：利用自相似性恢复精细细节

    One Rule for Every Scale: Recovering Fine Detail with Self-Similarity

    [https://arxiv.org/abs/2612.26730](https://arxiv.org/abs/2612.26730)

    提出将自相似性作为架构归纳偏置，通过跨尺度共享算子的自相似级联解码器模块，以参数数量与精细尺度数量无关的方式高效恢复神经网络难以解析的精细尺度细节。

    

    用于建模自然信号的神经网络通常能够正确学习粗空间尺度，但难以解析精细尺度，从而导致模糊、细节缺失或滚动预测漂移。这种精细细节的衰减现象已在许多领域中被独立观察到，从图像重建到神经偏微分方程（PDE）求解器。我们观察到，许多自然信号表现出近似自相似性，这意味着它们的精细尺度在很大程度上可以从其粗尺度预测得到。在这项工作中，我们提出将自相似性作为架构归纳偏置嵌入模型中，以更好地解析精细尺度。我们将这种归纳偏置形式化为跨尺度共享算子的递推关系，并证明了该算子何时可以高效参数化——其参数数量与所预测的精细尺度数量无关——从而允许将其作为小型模块附加到现有模型上。利用这一结果，我们引入了自相似级联解码器，这是一族……（原文摘要在此处被截断）

    arXiv:2612.26730v1 Announce Type: new  Abstract: Neural networks used for modeling natural signals often correctly learn coarse spatial scales but struggle to resolve fine scales, leading to blur, missing detail, or rollout drift. This attenuation of fine detail has been observed independently across many domains, from image reconstruction to neural PDE solvers. We observe that many of these natural signals exhibit approximate self-similarity, meaning that their fine scales are largely predictable from their coarse scales. In this work, we propose to embed self-similarity as an architectural inductive bias to better resolve fine scales. We formalize this inductive bias as a recurrence with a shared operator across scales and prove when this operator can be parameterized efficiently with parameter count independent of the number of fine scales predicted, allowing it to be appended to existing models as a small module. Using this result, we introduce self-similar cascade decoders, a fami
    
[^50]: 压缩观测而非表征：面向JEPA的上下文级信息瓶颈

    Compress the Observation, Not the Representation: Context-Level Information Bottleneck for JEPA

    [https://arxiv.org/abs/2612.26729](https://arxiv.org/abs/2612.26729)

    该论文提出CIB-JEPA框架，将信息瓶颈应用于表征学习之前的上下文观测而非上下文表征本身，从而在抑制JEPA表征中视角特定干扰信息的同时，避免因通过EMA更新间接影响目标表征而削弱预测信号。

    

    联合嵌入预测架构通过在表征空间中从一个视角预测另一个视角来学习表征，而无需重建输入。尽管其预测目标鼓励表征保留跨视角共享的信息，但它们未能显式地抑制视角特定的信息，使得干扰因素仍被编码在学到的嵌入中。将信息瓶颈（IB）原理直接应用于上下文表征是一种直观上颇具吸引力的方法。然而，其直接应用可能通过指数移动平均（EMA）更新间接影响目标表征，从而削弱预测信号。为解决这一局限，我们提出了Context-IB JEPA（CIB-JEPA），这是一个在表征学习阶段之前将瓶颈应用于上下文观测的框架。我们构建了上下文级的信息瓶颈目标，并提供了信息论……（原文在此处截断）

    arXiv:2612.26729v1 Announce Type: new  Abstract: Joint-Embedding Predictive Architectures (JEPAs) learn representations by predicting one view from another in representation space, without reconstructing the input. Although their predictive objectives encourage representations to preserve information shared across views, they fail to explicitly suppress view-specific information, allowing nuisance factors to remain encoded in the learned embeddings. Applying the Information Bottleneck (IB) principle directly to the context representation is an intuitively appealing approach. However, its direct application can weaken the predictive signal by indirectly affecting the target representation through the exponential moving average (EMA) update. To address this limitation, we propose Context-IB JEPA (CIB-JEPA), a framework that applies the bottleneck to the context observation prior to the representation learning stage. We formulate a context-level IB objective and provide an information-the
    
[^51]: 过滤Gumbel采样：加速大语言模型中可复现的词元选择

    Filtered Gumbel Sampling: Accelerating Reproducible Token Selection in Large Language Models

    [https://arxiv.org/abs/2612.26706](https://arxiv.org/abs/2612.26706)

    该论文提出过滤Gumbel采样（FGS），通过快速对数计算得到候选得分上界并利用GPU并行分组搜索提前确定获胜词元，证明了每组在期望上仅需少于1.297次完整评估，从而将可复现的词元选择加速约1.51倍。

    

    重放一个语言模型可能需要它在每次随机抽取时所选的精确词元。标准的Gumbel-Max采样为了仅选择一个词元，需要对每个词元评估两个嵌套的对数。我们提出了过滤Gumbel采样（Filtered Gumbel Sampling, FGS）。一次快速的对数计算即可给出每个候选词元得分的上界。一旦某个候选词元的完整得分超过所有剩余的上界，赢家便被确定。图形处理器（GPU）并行搜索小组词元；如果一次短搜索无法确定赢家，GPU则评估整个组。我们在实数算术和独立连续均匀抽样的条件下分析了无限制搜索。对于任意模型得分，我们证明每个至少含有一个合格词元的组，在期望上所需的完整评估次数少于1.297次。我们另外在浮点算术下单独检验了这些上界。在批量大小为128的NVIDIA H100上，FGS将Gumbel替换采样器加速了1.51倍，并将vLLM的采样器……（原文摘要在此处被截断）

    arXiv:2612.26706v1 Announce Type: new  Abstract: Replaying a language model can require the exact token it chose on each random draw. Standard Gumbel-Max sampling evaluates two nested logarithms for every token to select just one. We introduce Filtered Gumbel Sampling (FGS). One fast logarithm gives an upper bound on each candidate's score. Once a candidate's full score exceeds all remaining bounds, the winner is known. A graphics processing unit (GPU) searches small groups of tokens in parallel. If a short search cannot identify a winner, the GPU evaluates the entire group. We analyze the unrestricted search in real arithmetic with independent continuous uniform draws. For arbitrary model scores, we prove that each group with at least one eligible token requires fewer than 1.297 full evaluations in expectation. We separately check the bounds in floating-point arithmetic. On an NVIDIA H100 at batch size 128, FGS speeds up the Gumbel Substitution sampler by $1.51\times$ and the vLLM sam
    
[^52]: 上下文即动作：面向时间序列世界模型的可组合语言干预

    Context as Action: Composable Language Interventions for Time-Series World Models

    [https://arxiv.org/abs/2612.26681](https://arxiv.org/abs/2612.26681)

    该论文提出将文本干预视为对时间序列潜在世界模型施加的“动作”而非输入特征，构建了两阶段JEPA世界模型，并发现其相对传统融合方法的优势会随组合干预数量的增加而增长的组合规律。

    

    多模态时间序列预测器通常将文本上下文作为一种输入特征融合进序列表示中。当文本描述的是一种干预（如计划停机、价格上限或政策冲击）时，我们认为它应当作用于一个潜在世界模型，就像动作在基于模型的控制中所发挥的作用一样。我们构建了一个两阶段的 JEPA 世界模型，其预测器在因果时间线上接收带有外部提供的起始时间戳的文本事件，且仅从每个事件的起始时刻开始影响预测。在参数、数据和训练预算均匹配的条件下，我们在合成因果基准SynthCW 以及 RealCW 上，将这种“驱动式”接口与一次性交叉注意力和拼接式融合方法进行比较；RealCW 是一个新增的半合成基准，它将具有精确真实效应的语言干预注入到真实序列中。我们的主要发现是一条组合规律：对于单个事件，其优势较小，但会随着组合干预数量的增加而不断增长。

    arXiv:2612.26681v1 Announce Type: cross  Abstract: Multimodal time-series forecasters typically fuse text context into a series representation as an input feature. When text describes an intervention (such as a scheduled outage, price cap, or policy shock), we argue it should instead act on a latent world model, just as actions do in model-based control. We build a two-stage JEPA world model whose predictor receives text events with externally provided onset timestamps on a causal timeline, affecting predictions only from each event's onset onward. At matched parameters, data, and training budget, we compare this actuation interface against one-shot cross-attention and concatenation fusion on our synthetic causal benchmark (SynthCW) and RealCW, a new semi-synthetic benchmark injecting language interventions with exact ground-truth effects into real series. Our main finding is a composition law: the advantage is small for a single event, but grows with the number of composed interventio
    
[^53]: 校准前向传播是量化产物的一部分：仅权重大语言模型量化中的构建不确定性与校准执行敏感性

    The Calibration Forward Is Part of the Artifact: Build Nondeterminism and Calibration-Execution Sensitivity in Weight-Only LLM Quantization

    [https://arxiv.org/abs/2612.26652](https://arxiv.org/abs/2612.26652)

    仅权重量化的产物还取决于校准前向传播的执行方式：非确定性的 cuDNN 注意力内核使得重复构建的量化模型在困惑度几乎不变的情况下，长上下文检索性能出现 0.20 到 0.80 的巨大波动。

    

    仅权重的训练后量化（PTQ）通常被视为从基础模型、校准数据和超参数到量化检查点的确定性映射。我们证明量化产物还取决于其校准前向传播的执行方式。在默认 PyTorch SDPA 调度下对 Llama-3.1-8B-Instruct 应用 GPTQ W4A16 时，长度不一的校准样本会选择 cuDNN 注意力内核，其输出在不同进程间无法逐位复现。两次构建在 224 个打包张量中的 221 个上存在差异；六次固定顺序的重建在 130K 单针检索任务上的得分介于 0.20 到 0.80 之间（A4/A5 分别为 0.78 与 0.20，精确 McNemar 检验 p=4.18e-7），而 32 文档困惑度（PPL）的变化幅度仅为 0.012（3.527-3.539；BF16 为 3.409）。同样的分歧也出现在一个非密码类的 130K 变量追踪任务上（n=100；A4 为 3.56/5 对 A5 的 1.15/5，p=1.4e-6），而确定性配对则产生 100/100 完全相同的输出。逐位可复现性并不能消除执行敏感性：配对……

    arXiv:2612.26652v1 Announce Type: new  Abstract: Weight-only post-training quantization (PTQ) is usually treated as a deterministic map from base model, calibration data, and hyperparameters to a quantized checkpoint. We show that the artifact is also a function of how its calibration forward pass executes. On Llama-3.1-8B-Instruct with GPTQ W4A16 under the default PyTorch SDPA dispatch, heterogeneous-length calibration samples select cuDNN attention kernels whose outputs are not bitwise reproducible across processes. Two builds differ in 221 of 224 packed tensors; six fixed-order rebuilds span .20-.80 on 130K single-needle retrieval (A4/A5 .78 vs .20, exact McNemar p=4.18e-7), while 32-document PPL spans only 0.012 (3.527-3.539; BF16 3.409). The same divergence appears on a non-passcode 130K variable-tracking task (n=100; A4 3.56/5 vs A5 1.15/5, p=1.4e-6), while deterministic pairs produce 100/100 identical outputs. Bitwise reproducibility does not remove execution sensitivity: paired
    
[^54]: 时间即旋转：用于多元时间序列的酉谱动力学JEPA

    Time Is a Rotation: JEPA with Unitary Spectral Dynamics for Multivariate Time Series

    [https://arxiv.org/abs/2612.26644](https://arxiv.org/abs/2612.26644)

    提出PhaseJEPA，用闭式酉相位旋转替代学习式预测器，实现任意连续时间范围预测、不规则采样处理与频率和超前-滞后延迟的免阶数恢复，并在5倍训练范围的外推中比基线提升2.6至6.1倍。

    

    联合嵌入预测架构（JEPA）通过从一个潜在视图预测另一个潜在视图来学习表示，但现有的时间序列JEPA使用黑盒预测器，这些预测器无法跨时间范围组合、在样本之间无定义，并且在随机数据上会不透明地失效。我们提出PhaseJEPA，一种谱JEPA，它用作用于复数频率索引潜在表示的闭式酉相位旋转 $z \mapsto e^{i\omega\tau} z$（可选阻尼）来替代学习得到的预测器。保持在单位圆上驱动了外推能力：在训练范围5倍的距离处，PhaseJEPA比匹配的阻尼对角状态空间控制基线好2.6倍，比稠密线性生成器好6.1倍。PhaseJEPA可以在任意连续时间范围上进行预测，通过非均匀离散傅里叶变换（NUDFT）集合编码器支持不规则采样，并且在无需提供模型阶数的情况下恢复频率和超前-滞后延迟。在无噪声可实现的设定中，逐模式的相位编码最小化（原文摘要在此处截断）

    arXiv:2612.26644v1 Announce Type: cross  Abstract: Joint-embedding predictive architectures (JEPAs) learn representations by predicting one latent view from another, but existing time-series JEPAs use black-box predictors that cannot compose across horizons, are undefined between samples, and fail opaquely on stochastic data. We propose PhaseJEPA, a spectral JEPA that replaces the learned predictor with a closed-form unitary phase rotation $z \mapsto e^{i\omega\tau} z$ (optionally damped) on complex, frequency-indexed latents. Staying on the unit circle drives extrapolation: at 5x the training range, PhaseJEPA beats a matched damped diagonal state-space control by 2.6x and a dense linear generator by 6.1x. PhaseJEPA predicts at any continuous horizon, supports irregular sampling through a nonuniform discrete Fourier transform (NUDFT) set encoder, and recovers frequencies and lead-lag delays with no model order supplied. In the noiseless realizable setting, per-mode phase codes minimize
    
[^55]: 基于相关向量机的严重脓毒症死亡率预测

    Severe Sepsis Mortality Prediction with Relevance Vector Machines

    [https://arxiv.org/abs/2612.26640](https://arxiv.org/abs/2612.26640)

    本文提出了一种基于相关向量机（SVM变体）的严重脓毒症死亡率预测方法，在提高预测准确性的同时，能够自动对死亡率预测因子的重要性进行排序，从而增强了模型在ICU实时决策中的可解释性。

    

    脓毒症是一种横跨多学科的病理状态，也是重症监护病房（ICU）中导致死亡的主要原因之一。事实上，它已成为西方社会第十常见的死亡原因。在其最急性表现形式——感染性休克中，死亡率可高达45.7%。因此，脓毒症所致死亡的预测是一个开放且重要的医学研究挑战。该问题需要既鲁棒、准确，又易于解释的预测方法。如果要将其应用于ICU实时决策这一严苛的环境中，可解释性尤为重要。本文提出了这样一种方法。该方法基于著名的支持向量机（SVM）模型的一个变体，能够自动对死亡率预测因子的相关性进行排序。报告的结果表明，该方法在准确性方面优于目前使用的其他替代技术，同时还能评估……

    arXiv:2612.26640v1 Announce Type: new  Abstract: Sepsis is a transversal pathology and one of the main causes of death at the Intensive Care Unit (ICU). It has in fact become the tenth most common cause of death in western societies. Its mortality rates can reach up to 45.7\% for septic shock, its most acute manifestation. For these reasons, the prediction of the mortality caused by sepsis is an open and relevant medical research challenge. This problem requires prediction methods that are robust and accurate, but also readily interpretable. This is paramount if they are to be used in the demanding context of real-time decision making at the ICU. In this brief paper, such a method is presented. It is based on a variant of the well-known support vector machine (SVM) model and provides an automated ranking of relevance of the mortality predictors. The reported results show that it outperforms in terms of accuracy alternative techniques currently in use, while simultaneously assessing the
    
[^56]: 拓扑深度学习基础：域、算子与架构

    Fundamentals of Topological Deep Learning: Domains, Operators, and Architectures

    [https://arxiv.org/abs/2612.26624](https://arxiv.org/abs/2612.26624)

    本书将拓扑深度学习的基础确立为一个由三个耦合数学组件——编码实体及其多层次关系的计算域、胞元上的信号（上链）以及沿结构关联变换与传播信号的算子——所构成的学习模型框架。

    

    拓扑深度学习是研究在具有高阶关系和拓扑结构的域上进行表示学习的数学与计算框架。在本书中，我们将其基础确立为一个由三个相互耦合的数学组件所规定的学习模型：编码实体及其多层次关系的计算域、定义为该域胞元上函数的信号（或上链），以及沿域的结构关联关系变换和传播这些信号的算子或计算。

    arXiv:2612.26624v1 Announce Type: new  Abstract: Topological deep learning (TDL) is the mathematical and computational framework that studies representation learning on domains equipped with higher-order relational and topological structure. In this book, we establish its foundations as a learning model specified by three coupled mathematical components: the computational domain that encodes the entities and their multi-level relations, the signals (or cochains) defined as functions on the cells of that domain, and the operators or computation that transform and propagate those signals along the domain's structural incidences.
    
[^57]: 开放式学习环境中的多模态学习分析

    Multimodal Learning Analytics in Open-Ended Learning Environments

    [https://arxiv.org/abs/2612.26618](https://arxiv.org/abs/2612.26618)

    本文提出了一个人机协作的MMLA框架及SyncFlow流程，实现了K-12开放式学习环境中异构多模态数据的可扩展、时间对齐收集与在线处理，并利用专家码本和大语言模型来推断自我调节学习。

    

    本章概述了多模态学习分析，并介绍了一个在K-12开放式学习环境中实施MMLA的人机协作框架。在这些情境中，学习涵盖对话、手势、情感表达以及超越基于计算机的学习环境所收集的点击流数据的丰富互动。我们概述了一个全面的数据收集与分析流程，以确保数据捕获的时间对齐。该流程采用人机协作方法来定义相关的教育构念，并以此指导特定模态的建模、融合以及基于AI算法的验证。我们通过具有生态效度的课堂研究来展示这一框架。我们的MMLA流程SyncFlow能够对异构数据流进行可扩展的、时间对齐的收集与在线处理。一个理论驱动的后期融合流程利用专家码本和大语言模型（LLMs）来推断自我调节学习。

    arXiv:2612.26618v1 Announce Type: cross  Abstract: This chapter provides an overview of Multimodal Learning Analytics (MMLA) and introduces a Human-AI framework for implementing MMLA in K-12 open-ended learning environments. In these contexts, learning encompasses conversation, gestures, emotional expressions, and rich interactions that extend beyond clickstream data collected from computer-based learning environments. We outline a comprehensive data collection and analysis pipeline that ensures aligned data capture. This pipeline uses a Human-AI approach to define relevant educational constructs, guiding modality-specific modeling, fusion, and validation with AI algorithms. We illustrate this framework through ecologically valid classroom studies. Our MMLA pipeline, SyncFlow, enables scalable, time-aligned collection and online processing of heterogeneous data streams. A theory-driven late-fusion pipeline uses expert codebooks and Large Language Models (LLMs) to infer self-regulated l
    
[^58]: 超越训练的联邦学习：从数据本地化到决策隐私保护

    Federated Learning Beyond Training: From Keeping Data Local to Keeping Decisions Private

    [https://arxiv.org/abs/2612.26614](https://arxiv.org/abs/2612.26614)

    本文主张联邦学习应从训练阶段的“数据不出本地”扩展到推理阶段的“决策隐私保护”，提出在数据放置与数据源覆盖约束下的时间-质量训练目标，并区分决策本身泄露与交互过程额外泄露的信息。

    

    联邦学习源于一个实际问题：当参与者无法汇集各自的数据样本时，他们能共同学到多少？我们回顾了这一约束如何塑造了联邦训练中的优化、通信、泛化与隐私。基础模型进一步凸显出两个新问题：其一，当数据所有者与算力提供者不一致时，调度器可以改变哪些数据源参与训练；其二，当已部署的模型为用户服务时，即使其参数保持冻结，其响应也可能引出隐私信息。我们认为，联邦系统应当明确规定谁的数据参与训练，以及在推理时谁可以观察到最终决策。针对训练，我们提出了一个受数据放置与数据源覆盖约束的“时间-质量”目标；针对推理，我们区分了决策本身所泄露的信息与交互过程额外泄露的信息。在一个二元选择任务中，一个提供……（摘要原文至此截断）

    arXiv:2612.26614v1 Announce Type: new  Abstract: Federated learning began with a practical question. How much can participants learn together when they cannot pool their examples? We review how this constraint shaped optimization, communication, generalization, and privacy in federated training. Foundation models bring two further questions into focus. When data owners and compute providers differ, a scheduler can change which sources contribute to training. When a deployed model serves a user, its responses can elicit private information even if its parameters remain frozen. We argue that federated systems should specify whose data contribute to training and who can observe the final decision at inference. For training, we formulate a time-to-quality objective subject to data placement and source coverage constraints. For inference, we distinguish the information revealed by the decision from the additional information revealed by the interaction. In a binary selection task, a provide
    
[^59]: NeuroMDD：面向重度抑郁症的额叶脑电生物标志物发现与跨数据集验证

    NeuroMDD: Frontal EEG Biomarker Discovery and Cross-Dataset Replication for Major Depressive Disorder

    [https://arxiv.org/abs/2612.26612](https://arxiv.org/abs/2612.26612)

    该研究提出NeuroMDD框架，综合统计检验、时间稳定性评估、独立外部验证与机器学习，发现额叶Fp1/Fp2位点的β功率可作为重度抑郁症的可靠脑电生物标志物，并在独立数据集中成功实现了跨数据集重复验证。

    

    重度抑郁症（MDD）是一种常见的精神疾病，然而其可靠且可重复的神经生理学生物标志物至今仍难以确立。脑电图（EEG）为研究抑郁相关的神经活动提供了一种无创手段，但不同数据集、记录方案和分析方法之间的差异使得生物标志物的识别与临床转化变得复杂。我们提出了NeuroMDD，这是一项额叶脑电生物标志物发现与跨数据集验证研究，整合了统计关联检验、时间稳定性评估、独立外部重复验证以及经置换检验的机器学习方法。为评估跨数据集的可重复性，我们分析了一个独立的NEMAR队列，共56名参与者（29名重度抑郁症患者和27名健康对照），结果显示Fp1和Fp2位点的额叶β功率关联在方向上得到重复验证，且经多重比较校正后仍保持显著。（原文摘要在此处截断）

    arXiv:2612.26612v1 Announce Type: new  Abstract: Major depressive disorder (MDD) is a prevalent psychiatric condition for which reliable and reproducible neurophysiological biomarkers remain difficult to establish. Electroencephalography (EEG) provides a noninvasive approach to investigating depression-related neural activity, yet variability across datasets, recording protocols, and analytical methods complicates biomarker identification and clinical translation. We present NeuroMDD, a frontal EEG biomarker discovery and cross-dataset replication study that integrates statistical association testing, temporal stability assessment, independent external replication, and permutation-validated machine learning. To assess cross-dataset reproducibility, we examine an independent NEMAR cohort of 56 participants (29 with MDD and 27 healthy controls), where frontal beta-power associations at Fp1 and Fp2 replicate in direction and remain significant after multiple-comparison correction. We furt
    
[^60]: 基于变分选择算子的广义深度零空间网络

    Generalised Deep Null Space Networks with Variational Selection Operators

    [https://arxiv.org/abs/2612.26611](https://arxiv.org/abs/2612.26611)

    该论文提出用集值非线性变分选择算子（如全变分和可学习凸脊正则化器）将深度零空间网络推广到Banach空间，在保证精确数据一致性的同时，克服了经典Moore-Penrose伪逆最小范数基线导致的算子相关伪影问题。

    

    深度零空间网络通过将基线重建与学习到的零空间校正相结合，在线性逆问题中强制实现精确的数据一致性。经典方法依赖于线性Moore-Penrose伪逆，其最小范数基线会给分段平滑图像带来强烈的算子相关伪影，例如压缩单像素成像中的不相干散斑和欠采样MRI中的混叠条纹，从而在高压缩率和算子变化情况下降低性能。我们使用集值、非线性的变分选择算子（包括全变分和可学习的凸脊正则化器）将深度零空间网络推广到Banach空间设定。由此得到的估计器在无噪声测量下保证无条件的数据一致性，并支持离线残差训练，无需对迭代求解器进行微分求导。在90%压缩的单像素成像和4倍加速的MRI任务上，变分……

    arXiv:2612.26611v1 Announce Type: new  Abstract: Deep null space networks enforce exact data consistency in linear inverse problems by combining a baseline reconstruction with a learned null-space correction. Classical formulations rely on the linear Moore-Penrose pseudoinverse, whose minimum-norm baseline induces strong operator-dependent artefacts for piecewise-smooth images, such as incoherent speckle in compressed single-pixel imaging and aliasing streaks in undersampled MRI, degrading performance under heavy compression and operator shifts. We generalise deep null space networks to a Banach space setting using set-valued, non-linear variational selection operators, including total variation and learned convex ridge regularisers. The resulting estimator guarantees unconditional data consistency for noise-free measurements and supports offline residual training without differentiating through an iterative solver. On 90% compressed single-pixel imaging and 4x accelerated MRI, variati
    
[^61]: 模提示基线的对齐：从单个奖励比特学习Best-of-k选择

    Alignment Modulo Prompt Baselines: Learning Best-of-$k$ Selection from One Reward Bit

    [https://arxiv.org/abs/2612.26595](https://arxiv.org/abs/2612.26595)

    该论文证明，只要二值奖励类的对齐维度有限且冻结的参考策略可用于无标签采样，通过将每个单响应二值奖励与参考策略的一个采样配对并随机化顺序来构造隐式比较，即可仅凭一个奖励比特学习Best-of-k选择器，而无需估计提示基线或通过阈值。

    

    Best-of-k推理时选择仅取决于对同一提示的不同响应的相对质量，因此对任意依赖于提示的加性分数偏移保持不变。然而，实际的后训练日志通常每个提示只包含一个响应和一个二值奖励比特。这样的单响应反馈是否足以学习一个选择器，而无需估计提示基线或通过阈值？我们证明，只要二值奖励类 𝓡 的对齐维度 d = d_ALN(𝓡) 是有限的，并且冻结的参考策略 π_ref 仍可查询用于无标签采样，那么这就足够了。将每个带标签的响应与从 π_ref 采样的一个无标签样本配对，并随机化二者的呈现顺序，可以得到一种比较：当两个奖励不同时能够识别出更好的响应，当两者打平时则表现得像一个无偏的公平硬币（随机选择），同时不提供任何打平指示。（原文摘要在此处截断）

    arXiv:2612.26595v1 Announce Type: new  Abstract: Best-of-$k$ inference-time selection depends only on the relative quality of responses to the same prompt, making it invariant to arbitrary prompt-dependent additive score offsets. Yet practical post-training logs often contain just one response and one binary reward bit per prompt. Can such single-response feedback suffice to learn a selector without estimating prompt baselines or pass thresholds?   We show that it does whenever the alignment dimension $d = d_{\mathrm{ALN}}(\mathcal{R})$ of the binary reward class $\mathcal{R}$ is finite, provided the frozen reference policy $\pi_{\mathrm{ref}}$ remains queryable for unlabeled sampling. Pairing each labeled response with one unlabeled draw from $\pi_{\mathrm{ref}}$ and randomizing presentation order yields a comparison that identifies the better response whenever the two rewards differ and behaves as an unbiased fair coin whenever they tie, while supplying no tie indicator. Under our jo
    
[^62]: 谱分布强化学习：一种统计分析

    Spectral Distributional Reinforcement Learning: A Statistical Analysis

    [https://arxiv.org/abs/2612.26577](https://arxiv.org/abs/2612.26577)

    本文首次对谱分布强化学习进行了全面的统计分析，建立了贝尔曼算子在特征函数加权距离下的收缩性质，并通过有限混合表示分析了逼近精度，同时为离线估计推导了有限样本误差界。

    

    谱分布强化学习通过特征函数来表示每个状态下折扣累积奖励（即回报）的分布，这种表示方式简化了分布式贝尔曼方程。尽管具有这些优势，谱分布强化学习的统计性质在很大程度上仍未被探索。本文提供了对谱分布强化学习的首批全面统计分析之一。我们在特征函数之间的一类加权距离下建立了贝尔曼算子的收缩性质。通过将回报分布表示为参考分布的有限混合，我们研究了混合分量的选择如何影响逼近精度。对于离线估计，我们推导了有限样本界，该界考虑了由分布逼近以及底层马尔可夫决策过程估计所产生的误差。

    arXiv:2612.26577v1 Announce Type: new  Abstract: Spectral distributional reinforcement learning represents the distribution of discounted cumulative rewards (i.e., returns) at each state through its characteristic function. This representation simplifies the distributional Bellman equation. Despite its advantages, the statistical properties of spectral distributional reinforcement learning remain largely unexplored. This paper provides one of the first comprehensive statistical analyses of spectral distributional reinforcement learning. We establish the contraction properties of the Bellman operator under a class of weighted distances between characteristic functions. By representing return distributions as finite mixtures of reference distributions, we study how the choice of mixture components affects the approximation accuracy. For offline estimation, we derive finite-sample bounds that account for the errors due to distribution approximation, estimation of the underlying Markov dec
    
[^63]: RSC-Toolkit：迈向统一且可复现的呼吸音分类评估

    RSC-Toolkit: Toward Unified and Reproducible Evaluation of Respiratory Sound Classification

    [https://arxiv.org/abs/2612.26571](https://arxiv.org/abs/2612.26571)

    该论文提出了RSC-Toolkit，一个用于呼吸音分类的统一且可复现的评估工具包，通过对35种模型配置的基准测试发现跨数据集评估会改变方法排名，即在ICBHI上表现更好并不必然带来更好的迁移性能。

    

    呼吸音分类（RSC）随着方法和模型的进步而不断发展。然而，不同实验协议之间的不一致性使得准确评估研究进展变得困难，并限制了已报道结果的可复现性。为了解决这一问题，我们推出了RSC-Toolkit，旨在统一的实验框架下规范模型训练、评估和跨数据集比较。利用该工具包，我们在ICBHI和SPRSound数据集上对35种模型配置进行了基准测试，包括从ICBHI到SPRSound的零样本迁移。对于可直接比较的已发表结果，中位绝对复现差距为0.85个百分点。在跨数据集评估下，方法的相对排名会发生变化，这表明在ICBHI上更强的性能并不必然意味着更好的迁移能力。我们发布了源代码、实验配置和使用示例，以支持在公开数据集上进行可复现的评估。

    arXiv:2612.26571v1 Announce Type: cross  Abstract: Respiratory sound classification (RSC) has continued to evolve through advances in methods and models. However, inconsistencies across experimental protocols make it difficult to accurately assess research progress and limit the reproducibility of reported results. To address this issue, we introduce RSC-Toolkit, which aims to standardize model training, evaluation, and cross-dataset comparison under a unified experimental framework. Using the toolkit, we benchmark 35 model configurations on ICBHI and SPRSound, including zero-shot transfer from ICBHI to SPRSound. For directly comparable published results, the median absolute reproduction gap is 0.85 percentage points. Relative method rankings change under cross-dataset evaluation, suggesting that stronger ICBHI performance does not consistently imply better transfer. We release the source code, experimental configurations, and usage examples to support reproducible evaluation on public
    
[^64]: 联合扩散模型中条件放置位置与智能体间传播研究

    Conditioning Placement and Inter-Agent Propagation in Joint Diffusion Models

    [https://arxiv.org/abs/2612.26556](https://arxiv.org/abs/2612.26556)

    该论文系统研究了联合扩散模型中条件注入位置对多智能体间信息传播的影响，发现即使条件在所有智能体间注意力操作之后才引入，后续去噪步骤仍可通过间接路径将条件影响传播到其他智能体。

    

    在多智能体行为的生成模型中，对一个智能体施加条件约束可能会影响其他被生成智能体的行为。在扩散模型等迭代式生成器中，这种传播的程度可能取决于条件被引入的位置，并且即使输入是在当前步骤中所有智能体间注意力操作之后才引入，后续的去噪步骤仍可提供间接的传播路径。我们在一个基于Transformer的多智能体轨迹生成扩散模型中研究了这一效应，将条件相对于智能体间注意力的不同位置进行注入。通过使用匹配噪声的干预对，我们量化了干预所引起的跨智能体变化的幅度和选择性，并跟踪其在整个去噪过程中的演变。我们表明，在所有智能体间注意力操作之后施加条件约束，在早期去噪步骤中不会在其他智能体的轨迹中产生可检测的变化，但其影响（后续步骤中显现……）

    arXiv:2612.26556v1 Announce Type: new  Abstract: In a generative model for multi-agent behavior, conditioning one agent can affect the behavior of other generated agents. In iterative generators such as diffusion models, the extent of this propagation may depend on where the condition is introduced, and subsequent denoising steps can provide an indirect propagation path even when the input is introduced after all inter-agent attention operations in the current step. We investigate this effect in a transformer-based diffusion model for multi-agent trajectory generation, injecting the condition at different points relative to inter-agent attention. Using matched-noise intervention pairs, we quantify the magnitude and selectivity of intervention-induced changes across agents and track their evolution throughout denoising. We show that conditioning after all inter-agent attention operations produces no detectable changes in other agents' trajectories in early denoising steps, but its influ
    
[^65]: SinkLoop：面向长上下文循环深度语言模型的对齐浅层预填充KV复用

    SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language ModelsZuowei Zhang, Xiaotian Li, Siyuan Li, Te Sun, Shipeng Luo, Chenghao Sun, Hanbo Song

    [https://arxiv.org/abs/2612.26528](https://arxiv.org/abs/2612.26528)

    SinkLoop通过将前四个位置固定为完整深度、用不实际生成的per-head pre-RoPE缩放平移（在Triton内核内即时应用）将背景KV映射到深循环，并仅对问题关注的约10% token惰性加深，解决了浅层预填充KV复用错置注意力汇聚点（attention sink）的问题，从而大幅降低循环深度语言模型的长上下文预填充开销。

    

    循环深度（循环式）语言模型将同一个块重复用于R次循环，因此每个前缀token都会存储R份键值（KV）缓存，并付出R倍的预填充计算量，这一开销在长上下文服务中占据主导地位。一种自然的补救方法是仅用浅层循环预填充上下文，并用廉价的替身来代替更深的循环，然而我们发现这种朴素替代之所以失败，并非因为缺乏证据，而是因为它错置了注意力汇聚点：对齐的浅层键会使第一个位置的注意力质量流失达21倍之多，并将其溢出到相邻位置上。我们提出SinkLoop，它将前四个位置固定为完整深度，并通过在每个注意力头上施加的pre-RoPE缩放平移，将剩余的背景KV映射到更深的循环，该操作在由三个模块组成的Triton内核内即时应用且从不实际生成，同时仅对问题所关注的10%的token进行惰性加深。在Ouro-1.4B/2.6B/2.6B-Thinking和Huginn-3.5B模型上，SinkLoop重新……（原摘要在此处截断）

    arXiv:2612.26528v1 Announce Type: new  Abstract: Recurrent-depth (looped) language models reuse one block for $R$ loops, so every prefix token stores $R$ copies of its key-value (KV) cache and pays $R$ times the prefill compute, a cost that dominates long-context serving. A natural remedy is to prefill the context with only a shallow loop and stand in for deeper loops with cheap substitutes, yet we find that naive substitution fails not for lack of evidence but because it displaces the attention sink: aligned shallow keys drain the first position's attention mass by $21\times$ and spill it onto neighboring positions. We introduce SinkLoop, which pins the first four positions at full depth, maps the remaining background KV to deeper loops with a per-head pre-RoPE scale-and-shift that is applied inside a three-block Triton kernel and never materialized, and lazily deepens only the 10% of tokens that the question attends to. Across Ouro-1.4B/2.6B/2.6B-Thinking and Huginn-3.5B, SinkLoop re
    
[^66]: 忘却火焰：面向火灾检测的机器遗忘

    Forget the Flames: Machine Unlearning for Fire Detection

    [https://arxiv.org/abs/2612.26524](https://arxiv.org/abs/2612.26524)

    本文将投影梯度遗忘（PGU）技术应用于基于FLAME2数据集的火灾检测模型，证明机器遗忘能够在无需代价高昂的完全重训练的情况下，高效移除过时或低质量训练数据的影响并保持模型性能。

    

    在航空火灾检测系统中使用人工智能（AI）对于野火的早期预警变得越来越重要。然而，用于训练这些系统的数据集可能包含过时或低质量的样本，这些样本会随着时间推移降低模型性能。去除此类数据的影响通常需要重新训练整个模型，这在计算上代价高昂。为解决这一问题，机器遗忘作为一种替代方案应运而生，它允许模型在保持良好性能的同时遗忘特定的训练数据。本工作探索了将投影梯度遗忘应用于火灾检测中的样本遗忘和类别遗忘场景，使用FLAME2数据集并与CIFAR-10基线进行比较。结果表明，在遗忘之后，PGU在FLAME2数据集上的模型效用、遗忘效率和遗忘质量等指标方面均取得了令人满意的效果。这表

    arXiv:2612.26524v1 Announce Type: cross  Abstract: The use of Artificial Intelligence (AI) in aerial fire detection systems has become increasingly important for early warning against wildfires. However, the datasets used to train these systems may contain outdated or low-quality samples that degrade model performance over time. Removing the influence of such data typically requires retraining the entire model, which can be computationally expensive. To address this problem, Machine Unlearning (MU) has emerged as an alternative, allowing models to forget specific training data while maintaining good performance. This work explores the application of Projected-Gradient Unlearning (PGU) to sample and class unlearning scenarios for fire detection, using the FLAME2 dataset and comparing with a CIFAR-10 baseline. Results show that after unlearning, PGU achieves promising results on the FLAME2 dataset across model utility, unlearning efficiency, and forgetting quality metrics. This demonstra
    
[^67]: 面向航班时刻不确定性下机场地面服务车辆实时调度的锚定图强化学习与优化引导方法

    Anchored Graph Reinforcement Learning with Optimization Guidance for Real-Time Airport Ground Service Vehicle Dispatching under Flight-Time Uncertainty

    [https://arxiv.org/abs/2612.26519](https://arxiv.org/abs/2612.26519)

    该论文提出一种锚定图强化学习框架，将冻结预训练网络的航班选择概率与二部图注意力网络的车辆排序相结合，并借助滚动时域混合整数优化引导和基于场景上尾均值的延误风险奖励，实现航班时刻不确定性下机场地面服务车辆的实时调度。

    

    不确定的航班时刻和不断变化的车队可用性使异构机场地面服务车辆的在线协调变得复杂。我们开发了一个强化学习框架，在保留已学习的航班选择概率的同时优化车辆选择。一个冻结的预训练多层感知器提供这些航班选择概率，一个二部图注意力网络在每个候选航班条件下对可行车辆进行排序。在近端策略优化（PPO）过程中，有界的滚动时域混合整数优化提供分配建议，基于调度场景的奖励通过有限场景的上尾均值来考虑延误风险。部署后的策略无需优化专家即可独立运行。基于上海浦东国际机场数据的仿真实验，比较了使用四个随机种子训练、并在100个共同随机化航班场景上评估的八种PPO配置，同时与深度Q学习以及其他三种方法进行对比。

    arXiv:2612.26519v1 Announce Type: new  Abstract: Uncertain flight timing and evolving fleet availability complicate online coordination of heterogeneous airport ground service vehicles. We develop a reinforcement learning framework that refines vehicle selection while preserving learned flight-choice probabilities. A frozen pretrained multilayer perceptron supplies these probabilities, and a bipartite graph attention network ranks feasible vehicles conditional on each candidate flight. During proximal policy optimization, bounded rolling-horizon mixed-integer optimization supplies assignment recommendations, and a reward based on schedule scenarios accounts for delay risk through a finite-scenario upper-tail mean. The deployed policy acts without the optimization expert. Simulations using data from Shanghai Pudong International Airport compare eight PPO configurations trained with four seeds and evaluated on 100 common randomized flight scenarios, together with deep Q-learning, three d
    
[^68]: Loop-PNN：基于物理的振子网络的循环深度架构

    Loop-PNN: Recurrent Depth for Physics-Based Oscillator Networks

    [https://arxiv.org/abs/2612.26501](https://arxiv.org/abs/2612.26501)

    Loop-PNN用循环深度的共享物理核心（八个物理算子）取代堆叠层，以结构性因果掩码和Kuramoto序参量作为物理停止信号，在无任何Transformer组件、仅约793万参数的情况下，于中国古典诗歌生成任务上取得NLL 1.5160的成绩。

    

    我们提出了Loop-PNN，这是一种基于物理的神经网络（PNN）的循环深度扩展，它用“前投影 + 共享物理核心循环K次 + 后投影”的拓扑结构取代了堆叠的独立层。其动力学遵循复值振子场上的统一状态方程，由包含八个算子的物理核心实现：相干核、玻尔兹曼占据、洛伦兹共振、软因果掩码、延迟相位、驻波、共振非线性和能量归一化。因果性是结构性的——因果核被合并到softmax的logits中，因此损失函数对 未来输入的梯度在构造上即为零。Kuramoto序参量充当物理停止信号，取代了学习得到的门控机制。在中国古典诗歌基准数据集（424,676首诗；3190万词元）上，Loop-PNN拥有7,928,124个参数，不含任何Transformer组件，并在严格隔离的200首诗测试集上达到了NLL 1.5160；从头训练……

    arXiv:2612.26501v1 Announce Type: new  Abstract: We introduce Loop-PNN, a recurrent-depth extension of physics-based neural networks (PNNs) that replaces stacked independent layers with a pre-projection + shared physical core looped K times + post-projection topology. Dynamics follow a unified state equation over a complex-valued oscillator field, realized by an eight-operator physics core: coherence kernel, Boltzmann occupancy, Lorentz resonance, soft causal mask, retarded phase, standing wave, resonance nonlinearity, and energy normalization. Causality is structural -- the causal kernel is merged into the softmax logits, so the loss gradient w.r.t. future inputs vanishes by construction. A Kuramoto order parameter serves as a physical halting signal, replacing learned gates. On a Chinese classical poetry benchmark (424,676 poems; 31.9M tokens), Loop-PNN has 7,928,124 parameters, zero Transformer components, and reaches NLL 1.5160 on a strictly held-out 200-poem set; from-scratch trai
    
[^69]: Q-MORBO-Mix：一种面向高维、小样本、混合变量多目标贝叶斯优化的量子-经典混合GPU加速框架

    Q-MORBO-Mix: A Hybrid Quantum-Classical, GPU-Accelerated Framework for High-Dimensional, Low-Data, Mixed-Variable Multi-Objective Bayesian Optimization

    [https://arxiv.org/abs/2612.26494](https://arxiv.org/abs/2612.26494)

    该论文提出Q-MORBO-Mix框架，通过量子-经典混合架构、GPU加速、混合核高斯过程与贝叶斯因子分解机等创新，首次在统一框架下解决了高维、小样本、混合变量、非凸多目标这类昂贵工程优化问题。

    

    航空航天、涡轮机械和计算机实验中的昂贵工程仿真通常同时涉及异构混合变量（连续、有序整数、无序分类和二值变量）、非凸多目标帕累托前沿、2到200以上的维度（D = 2-200+）以及极为紧张的预算（N = 10-100）。当这六项需求同时存在时，现有的贝叶斯优化（BO）和QUBO方法会因高维距离集中效应、连续坐标二进制展开导致的比特爆炸、O(2^n)态矢量QAOA内存墙以及线性标量化下对非凸帕累托前沿的遗漏而失效。我们提出了Q-MORBO-Mix，一个统一的PyTorch CUDA框架，它集成了：(i) 一个四类型变量空间，采用维度缩放LogNormal先验下的Mercer-PSD三尺度混合核（DSP-MixedGP），并针对离散维度 D_disc ≥ 100 提供自动贝叶斯因子分解机（BFM-QUBO）分支；(ii) 并行双空间（欧几里得+汉明）信赖域；(iii) [摘要在此处截断]

    arXiv:2612.26494v1 Announce Type: new  Abstract: Expensive engineering simulations in aerospace, turbomachinery, and computer experiments frequently combine heterogeneous mixed variables (continuous, ordinal integer, unordered categorical, and binary), non-convex multi-objective Pareto fronts, dimensionalities D = 2-200+, and tight budgets (N = 10-100). Existing Bayesian optimization (BO) and QUBO methods fail when all six demands coexist due to high-dimensional distance concentration, bit explosion from binary-expanding continuous coordinates, O(2^n) statevector QAOA memory walls, and non-convex Pareto omission under linear scalarization. We introduce Q-MORBO-Mix, a unified PyTorch CUDA framework integrating: (i) a four-type variable space with a Mercer-PSD three-scale mixed kernel under dimension-scaled LogNormal priors (DSP-MixedGP) and an automatic Bayesian Factorization Machine (BFM-QUBO) branch for D_disc >= 100; (ii) parallel dual-space (Euclidean + Hamming) trust regions; (iii)
    
[^70]: 分层编码器在判决书说话人与角色归属任务上优于大型语言模型

    Hierarchical Encoders Outperform Large Language Models on Speaker and Role Attribution in Court Judgments

    [https://arxiv.org/abs/2612.26491](https://arxiv.org/abs/2612.26491)

    该论文发现印度判决书中超过半数的句子并非判决法院自述，并提出 3.95 亿参数的分层标注模型 Cassie-Juris-400M，通过领域自适应编码器、文档级 Transformer、双 CRF 与 VP-Guard 实现说话人与法律角色的精细归属，证明小型分层编码器在此任务上优于大型语言模型。

    

    标准的基于分块的（chunk-based）法律 RAG 在对判决书建立索引时，既不区分句子由谁说出，也不区分每个句子所承担的法律角色。对全部 2,581,578 份数字化印度法院与法庭判决（涵盖 12 个审判机构、共 2.4718 亿个句子）的分析显示，55.89% 的司法句子并非以判决法院自己的口吻说出，而是由律师陈述（18.63%）、引用的判例（12.87%）、标题（8.07%）、下级法院命令（7.13%）、证据材料（6.13%）和法条摘录（3.05%）构成；同时，28.65% 的句子位于超过 250 句的长判决书中。我们提出了 Cassie-Juris-400M，一个 3.95 亿参数的分层标注模型，它结合了支持 8,192 token 的领域自适应 ModernBERT-large 编码器、2 层文档级 Transformer、双线性链 CRF（对应 6 种角色、7 种说话人、4 种当事人），并带有非对称的“律师陈述向法院”泄漏惩罚，以及零参数的逐字-转述语篇守卫（VP-Guard）。在针对 200 份判决的盲测多……

    arXiv:2612.26491v1 Announce Type: new  Abstract: Standard chunk-based legal RAG indexes court judgments without separating who is speaking from what legal role each sentence performs. Scoring all 2,581,578 digitized Indian court and tribunal judgments (247.18M sentences across 12 forums) reveals that 55.89% of judicial sentences are not spoken in the deciding court's own voice, consisting instead of counsel submissions (18.63%), quoted precedents (12.87%), headers (8.07%), lower-court orders (7.13%), exhibits (6.13%), and statutory extracts (3.05%), while 28.65% reside in long judgments exceeding 250 sentences. We introduce Cassie-Juris-400M, a 395M-parameter hierarchical tagger combining an 8,192-token domain-adapted ModernBERT-large encoder, a 2-layer document Transformer, dual Linear-Chain CRFs (6 Roles, 7 Speakers, 4 Parties) with an asymmetric Argument-to-Court leakage penalty, and a zero-parameter Verbatim-Paraphrase Discourse Guard (VP-Guard). Across a 200-judgment blind multi-f
    
[^71]: CHORD：一种具有低秩跨通道耦合的状态空间脑电（EEG）基础模型

    CHORD: A State-Space EEG Foundation Model with Low-Rank Cross-Channel Coupling

    [https://arxiv.org/abs/2612.26484](https://arxiv.org/abs/2612.26484)

    CHORD是一种基于结构化状态空间模型的EEG基础模型，通过低秩跨通道耦合机制显式建模多通道间的空间组织与动态交互，同时以低于Transformer的计算成本高效处理长时EEG记录。

    

    脑电图（EEG）以毫秒级的时间分辨率无创地记录大脑活动，深度学习的进步拓宽了其在临床和脑机接口（BCI）应用中的使用。近期的EEG基础模型表明，在大型无标注语料库上进行自监督预训练可以获得能够跨多种下游任务迁移的表征。然而，大多数模型使用Transformer骨干网络，其计算成本随序列长度呈二次方增长。为此，基于结构化状态空间模型（SSM）的方法已成为处理长时EEG记录的高效替代方案；然而，这类方法要么仅在固定的通道子集上运行，要么将通道展平为任意序列，限制了其显式建模通道间空间组织与动态交互的能力。为解决这些局限，我们提出了CHORD，一种EEG基础模型，它共同……（摘要在此处截断）

    arXiv:2612.26484v1 Announce Type: new  Abstract: Electroencephalography (EEG) non-invasively records brain activity with millisecond-scale temporal resolution, and advances in deep learning have broadened its use across clinical and brain-computer interface (BCI) applications. Recent EEG foundation models have shown that self-supervised pretraining on large unlabeled corpora yields representations that transfer across diverse downstream tasks. However, most use Transformer backbones, whose computational cost scales quadratically with sequence length. In response, approaches based on structured state-space models (SSMs) have emerged as an efficient alternative for long EEG recordings; however, such approaches either operate on a fixed channel subset or flatten channels into an arbitrary sequence, limiting their ability to explicitly model spatial organization and dynamic interactions across channels. To address these limitations, we introduce CHORD, an EEG foundation model that jointly 
    
[^72]: 随机广义第二价格拍卖

    Stochastic Generalised Second-Price Auctions

    [https://arxiv.org/abs/2612.26479](https://arxiv.org/abs/2612.26479)

    该论文提出用Fréchet噪声对拍卖分数进行随机扰动的随机广义第二价格拍卖，将探索集中在近乎平局的候选广告上以最小化机会成本，同时保持广告商激励不变并使因果效应可识别。

    

    市场中的赞助广告通常通过广义第二价格拍卖以确定性方式分配，按广告预期带来的福利进行排序。这在记录数据中形成了一个反馈循环：曝光与所分配的广告位相互混淆，接近中选的候选广告始终未被观测到，而新排序模型的反事实分析在拍卖日志中缺乏数据支持。随机化可以使这些效应变得可识别，但在付费分配机制中，其代价是福利和潜在收入的损失。我们的工作研究了将探索集中在近乎平局情形上的分数扰动方法，从而最小化机会成本。我们证明，将每个分数乘以Fréchet噪声可以使排名分布对拍卖的货币规模保持不变，诱导出具有可处理的项目-位置倾向性的Plackett-Luce策略，并允许存在一个逐次实现的临界价格，使以价值最大化为目标的广告商的激励保持不变。

    arXiv:2612.26479v1 Announce Type: cross  Abstract: Sponsored advertisements in marketplaces are typically allocated deterministically through a Generalised Second-Price auction, ranking ads by the expected welfare they will entail. This creates a feedback loop in logged data: exposure is confounded with the allocated slot, near-miss candidates remain unobserved, and counterfactuals for new ranking models lack support in auction logs. Randomisation can make these effects identifiable, but in a priced allocation it is paid for in welfare and potential revenue. Our work studies score perturbations that concentrate exploration on near-ties, minimising opportunity cost. We show that multiplying each score by Fr\'echet noise leaves the ranking distribution invariant to the monetary scale of an auction, induces a Plackett--Luce policy with tractable item--position propensities, and admits a per-realisation critical price that leaves the incentives of value-maximising advertisers unchanged. Re
    
[^73]: CardioQuery：一个统一波形预测与表征迁移的查询驱动心血管基础模型

    CardioQuery: A query-driven cardiovascular foundation model unifying waveform prediction and representation transfer

    [https://arxiv.org/abs/2612.26470](https://arxiv.org/abs/2612.26470)

    提出CardioQuery，一个查询驱动的心血管基础模型，通过结构化查询统一了ECG、PPG和ABP的波形重建与跨模态预测任务，无需任务特定微调即可实现表征迁移。

    

    心血管监测依赖于通过多种传感器配置采集的电生理和血流动力学信号，然而缺失的通道和模态限制了可用于评估的信息。电活动、动脉压和外周脉搏反映了心动周期中的连续事件，为从一种波形预测另一种波形提供了生理学基础。我们在此介绍CardioQuery，这是一个查询驱动的心血管基础模型，在1730万个波形窗口上进行预训练，涵盖多导联心电图（ECG）、光电容积脉搏波图（PPG）和动脉血压（ABP）。结构化的目标查询指定通道、模态、时间位置和任务，使共享的编码器-解码器能够执行七项重建和跨模态预测任务，而无需针对特定任务进行微调。多尺度编码和可学习的时间偏置对波形结构和跨模态时间关系进行建模。

    arXiv:2612.26470v1 Announce Type: new  Abstract: Cardiovascular monitoring draws on electrical and haemodynamic signals acquired through diverse sensor configurations, yet missing channels and modalities constrain the information available for assessment. Electrical activation, arterial pressure and peripheral pulsation reflect successive events in the cardiac cycle, providing a physiological basis for predicting one waveform from another. Here we introduce CardioQuery, a query-driven cardiovascular foundation model pretrained on 17.3 million waveform windows comprising multilead electrocardiograms (ECGs), photoplethysmograms (PPGs) and arterial blood pressure (ABP). Structured target queries specify the channel, modality, temporal position and task, enabling a shared encoder-decoder to perform seven reconstruction and cross-modal prediction tasks without task-specific fine-tuning. Multiscale encoding and learnable temporal biases model waveform structure and cross-modal timing relatio
    
[^74]: 勒让德流匹配：不规则时间序列的紧凑生成建模

    Legendre Flow Matching: Compact Generative Modeling of Irregular Time Series

    [https://arxiv.org/abs/2612.26460](https://arxiv.org/abs/2612.26460)

    提出勒让德流匹配（LFM），用固定的最小二乘投影将时间序列窗口映射到截断勒让德展开系数空间，仅需训练一个小型MLP速度场，无需自编码器和完整规则网格，即可实现可解释、对30-50%缺失上下文鲁棒、并统一支持预测与生成的时间序列紧凑生成建模。

    

    面向时间序列的扩散模型和基于流的生成模型通常直接在原始序列上运行，需要昂贵的序列架构以及完全观测的规则网格。我们提出勒让德流匹配（Legendre Flow Matching, LFM），在截断勒让德展开的系数空间中对时间序列窗口的分布进行建模。该投影是一个固定的最小二乘映射——无需自编码器——因此唯一需要训练的组件是作用在系数上的一个小型MLP速度场；这些坐标具有可解释性，并且连续时间基使得部分观测的上下文可以仅通过投影进入模型，再配合轻量的训练数据增强，使预测对30-50%的缺失上下文具有鲁棒性。同一套方法可同时服务于预测和生成任务，其适用范围由截断误差限定在相对平滑的序列上。在一个涵盖从平滑区间到适用范围边界的标准预测基准上，LFM提供了具有竞争力乃至最优的概率预测精度。

    arXiv:2612.26460v1 Announce Type: cross  Abstract: Diffusion- and flow-based generative models for time series operate on the raw sequence, requiring expensive sequence architectures and a fully observed, regular grid. We propose Legendre Flow Matching (LFM), which models the distribution of time-series windows in the coefficient space of a truncated Legendre expansion. The projection is a fixed least-squares map -- no autoencoder -- so the only trained component is a small MLP velocity field on the coefficients; the coordinates are interpretable, and the continuous-time basis lets partially observed contexts enter through the projection alone, with a light training augmentation making forecasts robust to 30-50% missing context. One recipe serves both forecasting and generation, scoped by the truncation error to relatively smooth series. Across a standard forecasting benchmark spanning the smooth regime to the scoping boundary, LFM delivers competitive-to-best probabilistic accuracy an
    
[^75]: 用于缓解自回归与扩散语言模型中捷径学习的辅助任务

    Auxiliary Tasks for Mitigating Shortcut Learning in Autoregressive and Diffusion Language Models

    [https://arxiv.org/abs/2612.26432](https://arxiv.org/abs/2612.26432)

    该论文提出使用辅助任务（保留每个人最新位置的图表示和答案预测）来缓解小型语言模型的捷径学习问题，并发现掩码扩散模型LLaDA在与GPT模型相近甚至更小的参数规模下就能避免捷径学习，在bAbI任务上取得接近100%的准确率。

    

    我们在从头训练小型transformer语言模型时，使用辅助任务来减少捷径学习。我们在bAbI数据集的第一个任务上比较了GPT模型与掩码扩散模型（LLaDA）。在测试问题中，复制上下文中最后提到的位置的规则对接近50%的问题都是正确的，而准确率停留在这一水平附近的模型大多遵循该规则。在没有辅助任务的情况下，参数量为0.36-2.14百万的GPT模型的准确率停留在45-49%。参数量为0.66和1.05百万的LLaDA模型达到了99.7%的准确率，而较小的LLaDA模型（0.45百万参数）则停留在约52%。在我们的实验中，LLaDA在与仍然无法解决任务的GPT模型相近甚至更小的模型规模下，就已经能够避免捷径学习并解决该任务。辅助任务包括对上下文的中间图表示（只保留每个人的最新位置），以及对答案的预测。

    arXiv:2612.26432v1 Announce Type: cross  Abstract: We use auxiliary tasks to reduce shortcut learning when small transformer language models are trained from scratch. We compare a GPT model with a masked diffusion model (LLaDA) on the first task of the bAbI dataset. A rule that copies the last location mentioned in the context is correct for close to 50\% of the test questions, and models that stop near this level mostly follow it. Without auxiliary tasks, GPT models with 0.36--2.14 million parameters stayed at 45--49\% accuracy. LLaDA models with 0.66 and 1.05 million parameters reached 99.7\%, whereas a smaller LLaDA model (0.45 million parameters) stayed at about 52\%. In our runs, LLaDA already solved the task without shortcut learning at a model size similar to or even smaller than those of the GPT models that still failed. The auxiliary tasks are an intermediate graph representation of the context that keeps only the latest location of each person, and the prediction of the answe
    
[^76]: 基于均值教师引导的迭代数据精炼的自监督分布式声学传感数据去噪

    Mean-teacher-guided iterative data refinement for self-supervised distributed acoustic sensing data denoising

    [https://arxiv.org/abs/2612.26420](https://arxiv.org/abs/2612.26420)

    提出MTIDR方法，用权重为指数移动平均（EMA）的均值教师网络替代传统迭代数据精炼中前一epoch学生网络的硬拷贝来生成伪标签，避免了训练目标的突变和权重误差累积，实现了分布式声学传感数据的鲁棒自监督去噪。

    

    分布式声学传感（DAS）记录常常受到强随机噪声和耦合噪声的污染，而用于监督去噪的干净标签很少可用。基于Noisier2Noise和迭代数据精炼（IDR）的自监督方法通过逐步精炼网络自身产生的伪标签，避免了这一要求。然而，在IDR中，生成伪标签的教师网络是学生网络在前一个epoch的硬拷贝，因此训练目标在epoch之间会发生突变，且复制权重中的误差可能在精炼过程中不断累积。为了解决这一问题，本文提出了一种基于均值教师的IDR（MTIDR）方法，用于DAS数据的鲁棒自监督去噪。MTIDR继承了IDR的两阶段预热和精炼结构，但用教师网络替代了硬拷贝，该教师网络的权重是学生权重的指数移动平均（EMA），并在每次迭代中进行更新。

    arXiv:2612.26420v1 Announce Type: new  Abstract: Distributed acoustic sensing (DAS) records are often contaminated by strong random and coupling noise, and clean labels for supervised denoising are rarely available. Self-supervised methods based on Noisier2Noise and iterative data refinement (IDR) avoid this requirement by progressively refining pseudo-labels produced by the network itself. In IDR, however, the teacher network that generates the pseudo-labels is a hard copy of the student from the previous epoch. The training target therefore changes abruptly between epochs, and errors in the copied weights can accumulate during refinement. To address this issue, a Mean Teacher-based IDR (MTIDR) method was proposed for robust self-supervised denoising of DAS data. MTIDR inherits the two-stage warm-up and refinement structure of IDR but replaces the hard copy with a teacher whose weights are an exponential moving average (EMA) of the student weights and are updated at every iteration. A
    
[^77]: 用于帕累托前沿覆盖的双时间尺度权重自适应与进化基因组搜索

    Two-Time-Scale Weight Adaptation and Evolutionary Genome Search for Pareto Front Coverage

    [https://arxiv.org/abs/2612.26415](https://arxiv.org/abs/2612.26415)

    提出了一种基于梯度的多目标优化方法TWARD，通过双时间尺度机制（权重缓慢移动、决策变量快速跟踪）将双层权重放置问题简化为单循环，并结合进化基因组搜索实现帕累托前沿的均匀覆盖。

    

    科学与工程中的许多问题需要同时最小化多个相互冲突的目标。在梯度可用的场景中，如多任务学习、偏好对齐和基于伴随方法的设计，标量化将向量问题转化为一系列加权子问题，这些子问题可以用梯度方法求解。困难随后转移到权重上：使解均匀分布在帕累托前沿上的权重分布由一个非单射且常常不连续的解映射所诱导。我们提出了TWARD（双时间尺度权重自适应与排斥下降），一种基于梯度的多目标优化方法。放置权重使其解覆盖前沿是一个双层问题，双时间尺度机制用单循环取代了该问题，其中权重移动得足够慢，以便决策变量能够跟踪它们。在快尺度上，决策变量对熵参考点标量化进行下降：一种平滑的切比雪夫……（摘要被截断）

    arXiv:2612.26415v1 Announce Type: cross  Abstract: Many problems in science and engineering require minimising several conflicting objectives at once. Where gradients are available, as in multi-task learning, preference alignment and adjoint-based design, scalarisation reduces the vector problem to a family of weighted sub-problems that gradient methods can solve. The difficulty then moves to the weights: the distribution that spreads solutions evenly over the Pareto front is induced by a solution map that is non-injective and often discontinuous. We propose TWARD (Two-time-scale Weight Adaptation and Repulsion Descent), a gradient-based method for multi-objective optimisation. Placing the weights so that their solutions cover the front is a bilevel problem. Two time scales replace it with one loop, in which the weights move slowly enough for the decision variables to track them. On the fast scale, the decision variables descend an entropic reference-point scalarisation: a smoothed Tch
    
[^78]: 随机α-级联边界处的信息

    Information at the Boundary of Stochastic \texorpdfstring{$\alpha$}{alpha}-Cascades

    [https://arxiv.org/abs/2612.26413](https://arxiv.org/abs/2612.26413)

    该论文提出BoundaryQuery（BQ）方法，通过自适应地分配干预预算来推断随机级联中节点的激活阈值，在192次试验预算下实现了89.01%的图级别阈值恢复率，显著优于等分配BQ（53.00%）和被动MAP方法（82.22%）。

    

    在随机级联中，即使有足够多的父节点处于活跃状态，某个节点也可能保持不活跃，这使得其激活阈值难以推断。我们研究了如何通过有针对性的干预或共享的被动观测来恢复完整的整数阈值向量。在父节点已知的情况下，我们识别出能够区分候选阈值的计数，刻画了精确的被动MAP准确率，并推导出图级别的预算界限。我们开发了BoundaryQuery（BQ）方法来在不确定的目标之间分配干预，并刻画了何时重新分配最后一次试验能够改善联合恢复效果。在父节点未知的情况下，对已知输入池进行干预可以恢复目标的阈值，而全状态的被动观测则可能无法识别该阈值。在具有16个独立星形目标的图上，在192次试验或回合的预算下，自适应BQ实现了89.01%的图级别恢复率，相比之下，等分配BQ为53.00%，被动MAP为82.22%。

    arXiv:2612.26413v1 Announce Type: cross  Abstract: In a stochastic cascade, a node may remain inactive even when enough parents are active, making its activation threshold hard to infer. We study recovery of the full vector of integer thresholds from targeted interventions or shared passive observations. With known parents, we identify the counts that distinguish threshold candidates, characterize exact passive MAP accuracy, and derive graph-wide budget bounds. We develop BoundaryQuery (BQ) to allocate interventions across uncertain targets and characterize when reallocating the final trial improves joint recovery. With unknown parents, interventions on a known input pool can recover a target's threshold, while full-state passive observations can leave it unidentified. On graphs with 16 independent star targets, at a budget of 192 trials or episodes, adaptive BQ achieved $89.01\%$ graph-wide recovery, compared with $53.00\%$ for equal-allocation BQ and $82.22\%$ for passive MAP. Matche
    
[^79]: AstralCache：基于答案选择、可信复用与自适应学习的语义缓存

    AstralCache: Semantic Caching via Answer Selection and Trusted Reuse with Adaptive Learning

    [https://arxiv.org/abs/2612.26411](https://arxiv.org/abs/2612.26411)

    AstralCache通过Shapley值捕捉候选响应间的支持与冲突关系以优化答案选择，并利用跨条目验证反馈的学习机制实现新缓存响应的可信复用，从而更有效地降低大模型推理成本。

    

    语义缓存通过为语义相似的请求复用先前生成的响应来降低推理成本。然而，在现有方法中，短视的选择过程忽略了紧密匹配的候选响应之间的共识与冲突，而保守的准入策略仅依赖单个缓存条目的验证历史，限制了复用的范围。在这两种情况下，做出更好决策所需的证据可能已经存在于缓存的其他条目之中。基于这一观察，我们提出了AstralCache，一个在上述两个阶段都能跨条目共享证据的语义缓存框架。在答案选择方面，AstralCache利用Shapley值来捕捉候选响应之间如何相互支持或相互矛盾，使集体证据能够推翻匹配分数上的微小优势。在缓存准入方面，它从跨条目的验证反馈中学习，即使对于刚缓存的新响应也能识别出可靠的复用机会。我们推导了一种精确的线性时间算法（摘要在此处截断）

    arXiv:2612.26411v1 Announce Type: new  Abstract: Semantic caching reduces inference costs by reusing previously generated responses for semantically similar requests. However, in existing approaches, myopic selection overlooks agreement and conflict among closely matched candidates, while conservative admission limits reuse by relying solely on the verification history of individual entries. In both cases, the evidence needed to make better decisions may already exist elsewhere in the cache. Motivated by this observation, we introduce AstralCache, a semantic caching framework that shares evidence across entries at both stages. For selection, AstralCache uses Shapley values to capture how candidates support or contradict one another, allowing collective evidence to overturn a narrow advantage in matching score. For admission, it learns from verification feedback across entries to recognize reliable reuse opportunities even for newly cached responses. We derive an exact linear-time algor
    
[^80]: 基于覆盖的分支定价法求解最优布尔规则集

    Optimal Boolean Rule Sets via Cover-Based Branch-and-Price

    [https://arxiv.org/abs/2612.26409](https://arxiv.org/abs/2612.26409)

    本文利用检验数的加权覆盖结构提出两种精确定价方法并嵌入分支定价框架（BRBP），借助结构保持分支规则高效证明布尔规则集的最优性，相比整数规划实现中位数173倍的加速。

    

    布尔规则集是以合取的析取形式表达的可解释分类器。列生成方法能够在指数级规模的规则空间中学习此类规则集，但基于整数规划的定价环节限制了其可扩展性。我们利用检验数（reduced costs）的加权覆盖结构，提出了两种精确定价方法：一是针对布尔数据的、带检验数界的生成器搜索；二是基于 DNFCover 的约束规划模型——DNFCover 是一个关于合取析取加权覆盖的新型全局约束——用于处理参数化阈值及属性间关系。这两种方法均被嵌入“基于分支定价的布尔规则”（BRBP）框架中，并通过两条保持结构的分支规则，无需完整枚举即可证明规则集的最优性。在16个 CP4IM 基准测试上，生成器定价相比整数规划实现了中位数173倍的加速，BRBP 证明了14个最优解，而枚举法仅证明7个。在56个数值实例上，混合定价方法……（摘要截断）

    arXiv:2612.26409v1 Announce Type: new  Abstract: Boolean rule sets are interpretable classifiers expressed as disjunctions of conjunctions. Column generation learns them over an exponential rule space, but integer-programming pricing limits scalability. We exploit the weighted-cover structure of reduced costs to develop two exact pricing approaches: generator search with reduced-cost bounds for Boolean data, and a constraint programming model based on \textsc{DNFCover}, a new global constraint on the weighted cover of a disjunction of conjunctions, for parameterized thresholds and relations between attributes. Both approaches are embedded in Boolean Rules via Branch-and-Price (BRBP), with two structure-preserving branching rules to certify optimal rule sets without full enumeration. On 16 CP4IM benchmarks, generator pricing achieves a median $173\times$ speedup over integer programming, and BRBP certifies 14 optima versus 7 for enumeration. On 56 numerical instances, hybrid pricing cer
    
[^81]: 基于薛定谔化、LCHS与QSVT的量子HiPPO状态空间记忆：精确块编码、相互作用绘景快进与诚实的资源界限

    Quantum HiPPO State-Space Memory via Schr\"odingerization, LCHS, and QSVT: Exact Block-Encodings, Interaction-Picture Fast-Forwarding, and Honest Resource Limits

    [https://arxiv.org/abs/2612.26402](https://arxiv.org/abs/2612.26402)

    该论文首次将HiPPO状态空间模型的记忆ODE直接作为量子线性动力学问题求解，通过薛定谔化、LCHS与QSVT给出经门级验证的精确块编码及诚实的资源开销分析，从而为量子SSM提供了动力学层面的复杂度保证。

    

    基于高阶多项式投影算子构建的结构化状态空间模型通过线性常微分方程压缩长序列历史，然而现有的量子SSM方案只是将变分电路包裹在经典层之外，缺乏动力学层面的复杂度保证。我们将HiPPO记忆ODE直接表述为一个量子线性动力学问题，并结合薛定谔化、哈密顿量模拟的线性组合（LCHS）以及量子奇异值变换（QSVT）。我们证明了缩放勒让德生成器满足 $A = V\Theta V - \hat{N} = \frac{1}{2}(I + K + vv^\top)$，这保证了严格耗散性（$A + A^\top \succeq I$），同时揭示了其强非正规性：谱半径 $\rho(A) = N$，而 $\|A\|_2 = \Theta(N^2)$。利用Cuccaro行波进位加法器和幺正算符线性组合（LCU），我们在门级别上构造并验证了一个作用于 $2n + O(\cdots)$ 的显式块编码 $U_A$（摘要在此处截断）。

    arXiv:2612.26402v1 Announce Type: cross  Abstract: Structured State Space Models (SSMs) built on High-order Polynomial Projection Operators (HiPPO) compress long sequential histories via linear ordinary differential equations (ODEs), yet existing quantum SSM proposals wrap variational circuits around classical layers without dynamics-level complexity guarantees. We formulate the HiPPO memory ODE directly as a quantum linear-dynamics problem combining Schr\"odingerization, Linear Combination of Hamiltonian Simulation (LCHS), and Quantum Singular Value Transformation (QSVT). We prove that the scaled Legendre generator satisfies $A = V\Theta V - \hat{N} = \frac{1}{2}(I + K + vv^\top)$, guaranteeing strict dissipativity ($A + A^\top \succeq I$) while revealing strong non-normality: $\rho(A) = N$ whereas $\|A\|_2 = \Theta(N^2)$. Using a Cuccaro ripple-carry adder and linear combination of unitaries (LCU), we construct and verify at the gate level an explicit block-encoding $U_A$ on $2n + O(
    
[^82]: 在NVIDIA GB10上对成功AI目标的能耗进行基准测试：读数、可信度与公开排行榜

    Benchmarking the Energy of Successful AI Goals on the NVIDIA GB10: Readings, Trust and a Public Leaderboard

    [https://arxiv.org/abs/2612.26400](https://arxiv.org/abs/2612.26400)

    该论文开发了记录NVIDIA GB10全部十五项能耗读数的A-LEMS测量系统，并据此构建了包含1,655个AI目标的GB10Bench能耗基准，发现智能体完成每个成功目标的芯片能耗是单次调用的3.6至5.1倍。

    

    AI系统的能效应以其完成有用任务的效率来评判，而不仅仅是其生成token的效率。这一区别对智能体最为重要，因为在智能体场景中，额外的模型调用、重试和错误答案会在成功结果没有相应增加的情况下推高能耗。测量能耗需要选择统计哪些硬件的读数，而NVIDIA GB10暴露了十五项能耗与功率读数。我们开发了智能体大语言模型能耗测量系统，它记录每次AI目标尝试中的全部十五项读数，并利用该系统构建了GB10Bench基准：在一台GB10系统上运行1,655个目标，其中包括一项涵盖57个任务和6个模型、共1,361个目标的主实验，分别以单次调用和智能体形式在两个推理引擎上运行。结果显示，智能体每个成功目标消耗的芯片能耗是单次调用的3.6到5.1倍，而每个输出token的能耗却几乎相同。对于某个目标，报告的能耗范围从GPU的3,063焦耳（作为测量的最低读数）……（摘要原文在此处截断）

    arXiv:2612.26400v1 Announce Type: cross  Abstract: The energy efficiency of an AI system should be judged by how efficiently it accomplishes useful tasks, not only by how efficiently it generates tokens. The distinction matters most for agents, where extra model calls, retries and wrong answers raise energy without a proportional gain in successful outcomes. Measuring it requires choosing which hardware to count, and the NVIDIA GB10 exposes fifteen energy and power readings. We developed the Agentic LLM Energy Measurement System (A-LEMS), which records all fifteen over every attempt at an AI goal, and used it to build GB10Bench: 1,655 goals on one GB10 system, including a main campaign of 1,361 goals spanning 57 tasks and 6 models, run as single calls and as agents on two serving engines. Agents used 3.6 to 5.1 times as much chip energy per successful goal as single calls, at nearly the same energy per output token. For one goal, reported energy ranged from 3,063 J for the GPU, as meas
    
[^83]: 拟合差距：通过预测噪声响应实现更快的扩散采样

    Draft the Gap: Faster Diffusion Sampling by Predicting the Response to Noise

    [https://arxiv.org/abs/2612.26392](https://arxiv.org/abs/2612.26392)

    该论文提出Draft Head，以干净估计的加权和来预测缺失的去噪器响应，从而加速扩散模型采样，并发现采样器的更新结构决定修正生效时机，其中MiniMax-H3采样器使条件能量距离降低42.9%。

    

    在像素DDPM中，将上一次的干净估计重复用于三次调用，即使采样器仍然注入每一个预定的扰动，也能使从同一状态生成的图像之间的平均RGB距离几乎减半。我们精确计算每次抽样的直接影响，并训练一个Draft Head（草稿头）来预测缺失的去噪器响应，将其表示为干净估计的加权和。在DDPM上，将采样器自身的抽样结果提供给该头部，相比独立抽样可将条件能量距离降低42.9%。在DiT-XL/2上，Draft在128个未见类别前缀中的122个上，取得了比未使用抽样结果重新训练的头部更低的距离。仅凭配对误差无法确立这些收益，我们构建了两个具有相同输出分布但配对误差不同的采样器来证明这一点。采样器的更新结构决定了修正何时能够生效。MiniMax-H3从干净估计和新鲜噪声构建每个状态。一个包含2,304个系数的视频头部在骨干网络之前对输入进行修正。

    arXiv:2612.26392v1 Announce Type: new  Abstract: In a pixel DDPM, reusing the last clean estimate for three calls nearly halves the mean RGB distance between images generated from the same state, even though the sampler still injects every scheduled perturbation. We compute each draw's direct effect exactly and train a Draft Head to predict the missing denoiser response as a weighted sum of clean estimates. On DDPM, giving the head the sampler's own draws reduces conditional energy distance by 42.9% relative to independent draws. On DiT-XL/2, Draft achieves a lower distance than a head retrained without the draws on 122 of 128 unseen class prefixes. Paired errors alone cannot establish these gains. We construct two samplers with identical output distributions and different paired errors. The sampler update determines when a correction can take effect. MiniMax-H3 builds each state from a clean estimate and fresh noise. A 2,304-coefficient video head corrects the input before the backbon
    
[^84]: CoFields：学习连续共属场用于3D实例分割

    CoFields: Learning Continuous Co-Membership Fields for 3D Instance Segmentation

    [https://arxiv.org/abs/2612.26390](https://arxiv.org/abs/2612.26390)

    CoFields提出将3D实例分割重构为学习连续共属场，通过高斯基函数直接预测任意两个3D位置是否属于同一物体，在ScanNet++和Replica上实现了超越先前方法的类别无关3D实例分割。

    

    我们提出了CoFields，这是一种新的表示方法，将3D实例分割重新表述为学习一个连续的共属场。其核心思想是在连续的边缘空间中建模物体间的关系，直接预测任意两个3D位置是否属于同一物体。我们利用高斯基函数从多视角掩码中学习该场，每个基函数共同建模两个空间邻域之间的关系。这些基函数的端点中心独立于用于场景重建的高斯进行学习，使基函数能够适应实例结构并连接空间上分离的物体部分。在ScanNet++和Replica数据集上的实验表明，CoFields在类别无关的3D实例分割任务上优于先前的方法。我们进一步表明，恢复的实例结合语言特征，可以在两个数据集上提升开放词汇语义分割的性能。

    arXiv:2612.26390v1 Announce Type: cross  Abstract: We introduce CoFields, a new representation that reformulates 3D instance segmentation as learning a continuous co-membership field. Our central idea is to model object relations over a continuous edge space, directly predicting whether any two 3D locations belong to the same object. We learn this field from multiview masks using Gaussian basis functions, each jointly modeling relations between two spatial neighborhoods. Their endpoint centers are learned independently of the Gaussians used for scene reconstruction, allowing the bases to adapt to instance structure and connect spatially separated object parts. Experiments on ScanNet++ and Replica demonstrate that CoFields outperforms prior methods in category-agnostic 3D instance segmentation. We further show that the recovered instances, coupled with language features, improve open-vocabulary semantic segmentation on both datasets.
    
[^85]: 物理信息神经算子作为最优控制的代理模型：基于残差的误差界与伴随校正梯度

    Physics-Informed Neural Operators as Surrogates for Optimal Control: Residual-Based Error Bounds and Adjoint-Corrected Gradients

    [https://arxiv.org/abs/2612.26388](https://arxiv.org/abs/2612.26388)

    该论文证明了物理信息神经算子的物理残差可为最优控制代理模型提供可计算的误差界，并提出用一次线性伴随求解替代反向传播的伴随校正梯度方法。

    

    最优控制问题计算代价高昂，因为每个优化步骤都需要求解一次正向方程和一次伴随方程。神经算子经过一次训练并冻结后，可以替代微分方程，梯度则通过对其反向传播获得。由于该算子是近似的，所得到的控制对于真实问题未必最优，而代理代价函数无法揭示这一点。现有的误差界依赖于算子的状态误差和导数误差，这需要真实的解算子，因而无法在优化过程中进行评估。我们证明，对于物理信息神经算子，物理残差（可在任意控制处计算）能够界定状态误差和代价误差，并可界定梯度误差——仅差一个物理信息训练不直接惩罚的敏感度项。因此，我们提出了一种伴随校正梯度，只需在预测状态处进行一次线性伴随求解即可替代反向传播，且无需非线性……（原文摘要至此截断）

    arXiv:2612.26388v1 Announce Type: cross  Abstract: Optimal control problems are expensive because every optimization step requires a forward and an adjoint solve. A neural operator, trained once and then frozen, can replace the differential equation, with gradients obtained by backpropagation through it. Since the operator is approximate, the resulting control need not be optimal for the true problem, and the surrogate cost does not reveal this. Existing error bounds use the operator's state and derivative errors, which require the true solution operator and cannot be evaluated during optimization. We show that for physics-informed neural operators, the physics residual, computable at any control, bounds the state and cost error, and the gradient error up to one sensitivity term that physics-informed training does not directly penalize. We therefore propose an adjoint-corrected gradient, in which one linear adjoint solve at the predicted state replaces backpropagation and no nonlinear 
    
[^86]: 基于可穿戴眼动追踪信号状态空间模型的手工装配作业中操作员疲劳估计

    Estimating Operator Fatigue During Manual Assembly with a State-Space Model of Wearable Eye-Tracking Signals

    [https://arxiv.org/abs/2612.26384](https://arxiv.org/abs/2612.26384)

    该研究提出一种基于可穿戴眼动信号的状态空间模型，仅需会话开始时的一次参考评分即可将疲劳估计泛化到训练中未见过的个体，在手工装配任务中达到0.713的F1分数。

    

    可穿戴眼动追踪技术有助于监测重复性手工作业中操作员的疲劳状况，但估计结果必须能够泛化到模型训练中未见过的个体。二十二名成年人在佩戴眼动追踪设备的情况下，分别于上午和午餐后完成装配任务，并大约每五分钟使用斯坦福嗜睡量表（SSS）对自身困倦程度进行评分，作为疲劳度量指标。我们提出了一种状态空间模型（SSM），利用相对眼睑闭合度和七项眼部几何特征估计以SSS为尺度的疲劳状态，每项特征均在每次评估前的150秒内进行汇总，并结合会话时段与已进行的任务时长，将其转换为高嗜睡（SSS ≥ 4）的概率。仅需每次会话开始时的一次SSS参考评分和一段眼部记录，该模型在训练中未包含的参与者上取得了0.713的汇总F1分数和0.787的ROC-AUC。这一结果超过了仅使用会话时段和任务时长的分类器（原文在此截断）。

    arXiv:2612.26384v1 Announce Type: cross  Abstract: Wearable eye tracking may help monitor operator fatigue during repetitive manual work, but estimates must generalize to people not seen during model training. Twenty-two adults completed a morning and a post-lunch assembly session while wearing an eye tracker and rated their sleepiness approximately every five minutes on the Stanford Sleepiness Scale (SSS), used as the fatigue measure. We propose a state-space model (SSM) that estimates an SSS-scaled fatigue state from relative eyelid closure and seven ocular geometry measures, each summarized over the 150 s preceding an assessment, and converts it into a probability of elevated sleepiness (SSS $\geq 4$) using the session and the elapsed time on task. Given only an SSS reference and an eye recording at the start of each session, the model achieved a pooled F1 of 0.713 and a ROC-AUC of 0.787 on participants excluded from training. This exceeded a classifier using only session and time o
    
[^87]: RayLift：超越秩一提升的3D占用预测

    RayLift: Beyond Rank-One Lifting for 3D Occupancy Prediction

    [https://arxiv.org/abs/2612.26376](https://arxiv.org/abs/2612.26376)

    提出RayLift方法，通过为每条光线学习多个特征头并结合几何条件的最优传输路由，突破了传统Lift-Splat-Shoot的秩一表示限制，显著提升了基于相机的3D语义占用预测能力。

    

    基于相机的3D语义占用预测需要推断可见表面背后的几何与语义信息，而沿同一相机光线，前景物体与被遮挡物体可能属于不同类别。标准的Lift-Splat-Shoot方法通过沿每条光线分配标量加权的特征副本来将2D图像特征提升至3D空间，从而形成每条光线秩至多为一的表示。我们的分析表明，如果仅靠标量加权无法在深度方向上提供足够的特征区分度，模型就需要依赖来自周围光线的额外变化才能自信地区分不同的语义类别。我们提出RayLift，通过为每条光线学习多个特征头，并利用几何条件的最优传输路由，在体素聚合之前构建依赖深度的特征混合，从而放松了秩一限制。此外，由近及远的空间传播和基于可见性的时序融合进一步支持了对被遮挡区域的占用推断。

    arXiv:2612.26376v1 Announce Type: cross  Abstract: Camera-based 3D semantic occupancy prediction requires inferring geometry and semantics behind visible surfaces, where foreground and occluded objects may belong to different classes along the same camera ray. Standard Lift-Splat-Shoot lifts 2D image features into 3D by assigning scalar-weighted copies along each ray, yielding a per-ray representation of rank at most one. Our analysis shows that, if scalar weighting alone provides insufficient feature separation across depths, the model requires additional variation from surrounding rays to confidently distinguish different semantic classes. We introduce RayLift, which relaxes the rank-one restriction by learning multiple feature heads per ray and using geometry-conditioned optimal transport routing to form depth-dependent feature mixtures before voxel aggregation. Near-to-far spatial propagation and visibility-conditioned temporal fusion additionally support occupancy inference in occ
    
[^88]: 前瞻一行：表格基础模型中的后验不确定性

    Looking One Row Ahead: Posterior Uncertainty within Tabular Foundation Models

    [https://arxiv.org/abs/2612.26375](https://arxiv.org/abs/2612.26375)

    该论文提出只需“前瞻一行”即可从表格基础模型中直接、精确且快速地获得后验协方差（不确定性），无需逐行预测重采样，也无需额外训练。

    

    鞅后验用一种对总体未观测部分进行插补的预测规则取代了贝叶斯推断中的先验和似然，而表格基础模型（TFM）正是针对小型表格的强大预测规则。然而，使用 TFM 进行预测重采样时，每插补一行都需要一次网络调用，每次后验计算需要数分钟。实际上，TFM 自身已经“知道”其不确定性有多大，只需以正确的方式向它提问。我们证明，仅需前瞻一行即可获得回归函数的前两阶矩，而回归系数正是通过这些矩依赖于总体。对于一致的预测规则，前瞻方法能精确给出后验协方差，并且对 TFM 的漂移具有鲁棒性。我们的方法无需额外训练，适用于任何非复制型 TFM，且速度极快。此外，一种额外的回看机制通过观察省略某些行时后验中心的移动幅度来校正后验的宽度。

    arXiv:2612.26375v1 Announce Type: cross  Abstract: Martingale posteriors replace the prior and likelihood of Bayesian inference by a predictive rule that imputes the unobserved part of the population, and tabular foundation models (TFMs) are strong predictive rules for small tables. Predictive resampling with a TFM, however, needs one network call per imputed row and takes minutes per posterior. Yet the TFM already knows how uncertain it is. One only has to ask it the right way. We show that looking one row ahead suffices for the first two moments of the regression function, through which regression coefficients depend on the population. For a coherent predictive rule, the look-ahead yields the posterior covariance exactly. Against a TFM's drift, it is robust. Our method needs no extra training, applies to any non-copying TFM, and is fast. An additional look-back corrects the width of the posterior by observing how far the center moves when rows are left out, and the covariance is wide
    
[^89]: 在线上下文蒸馏：从单次前向传播中学习

    Online Context Distillation: Learning from a Single Forward Pass

    [https://arxiv.org/abs/2612.26372](https://arxiv.org/abs/2612.26372)

    提出在线上下文蒸馏方法，在提供推理服务的同时利用单次前向传播（配合融合内核与岭回归）直接更新LoRA适配器，将文档知识蒸馏进模型，从而无需单独的训练基础设施。

    

    上下文蒸馏通常需要一个单独的训练流程来学习某种形式的适配器，然后对其进行生命周期管理并应用到服务模型上。我们提出了一种称为“在线上下文蒸馏”的方法，可以在以在线方式提供推理服务的同时学习LoRA适配器。初始阶段我们将文档保留在上下文中，当查询到来时，我们在注意力计算中屏蔽这些（文档）token，并将分块残差作为岭回归的目标。通过使用融合内核，我们能够在文档保留在上下文中的同时进行推理并直接更新适配器，从而在训练阶段将显存（VRAM）和计算量保持在最低水平。因此，我们主要利用单次前向传播来学习适配器（这本来就是正常推理服务中会执行的操作），从而消除了对单独训练基础设施的需求。在3个分类……（摘要原文在此处截断）

    arXiv:2612.26372v1 Announce Type: new  Abstract: Context distillation usually requires a separate training pipeline to learn some form of adapter that is then lifecycle-managed and applied to a serving model. We propose a method called online-context-distillation that simultaneously learns a LoRA adapter at the same time as serving inference in an online fashion. Initially we keep a document in-context, then as queries arrive we mask those (document) tokens in the attention computation and use the block-wise residual as the target for ridge regression. By using a fused kernel we are able to simultaneously perform inference with the document in-context but doing direct adapter updates, thus keeping the VRAM and compute to a minimum during the training phase. Thus, we learn the adapter using predominantly a single forward pass (something that would be performed anyway as part of normal inference serving), eliminating the need for a separate training infrastructure. Across 3 classificatio
    
[^90]: 超越盲目算子：大语言模型作为进化符号回归中的语义引导者

    Beyond Blind Operators: Large Language Models as Semantic Guides in Evolutionary-Based Symbolic Regression

    [https://arxiv.org/abs/2612.26359](https://arxiv.org/abs/2612.26359)

    该论文提出SEER框架，每隔四代将遗传规划的父代选择、变异或生存操作委托给轻量级大语言模型GPT-4.1 mini，发现LLM引导的交叉/变异算子能以较低的token成本最一致地改善符号回归的验证前沿表现。

    

    遗传规划（GP）和其他进化方法仍然被广泛用于符号回归，但它们的算子和策略通常在整个运行过程中保持不变，且变异操作会随机地扰动和重组表达式。大语言模型（LLM）提供了一种使搜索过程更加信息化和动态化的途径。我们研究了低成本、轻量级的LLM在GP执行搜索时能贡献多少，哪些操作最能从其辅助中受益，以及需要付出怎样的token成本。为此，我们提出了SEER（语义进化方程回归），该方法每隔四代将父代选择、变异或生存选择委托给GPT-4.1 mini。我们在合成的并联电阻定律以及来自发酵罐和干摩擦旋转圆盘的含噪实验室数据上对SEER进行了评估。在匹配的GP运行快照中，LLM交叉/变异为验证前沿带来了最一致的改进。在完整运行中，它同样……

    arXiv:2612.26359v1 Announce Type: cross  Abstract: Genetic programming (GP) and other evolutionary methods remain widely used for symbolic regression, but their operators and strategies typically remain unchanged throughout a run, and variation perturbs and recombines expressions at random. Large language models (LLMs) offer a way to make this search informed and dynamic. We investigate how much a low-cost, lightweight LLM can contribute when GP performs the search, which operations benefit most from its assistance, and at what token cost. To this end, we introduce SEER (Semantic Evolutionary Equation Regression), which delegates parent selection, variation, or survival to GPT-4.1 mini every fourth generation. We evaluate SEER on a synthetic parallel-resistor law and noisy laboratory data from a fermenter and a disc rotating under dry friction. In matched GP-run snapshots, LLM crossover/mutation gives the most consistent improvement to the validation front. In complete runs, it also en
    
[^91]: LoopFlash：面向循环语言模型的多令牌自草拟与历史重用

    LoopFlash: Multi-Token Self-Drafting and History Reuse for Looped Language Models

    [https://arxiv.org/abs/2612.26350](https://arxiv.org/abs/2612.26350)

    LoopFlash 提出了一种自推测解码方法，通过在临时噪声位置应用低秩适配器使循环语言模型的浅层循环并行草拟多个令牌，并在后缀重复时复用请求历史中的延续内容，再由冻结的目标模型在全深度下验证草稿，从而有效隐藏解码延迟。

    

    循环 Transformer 通过对每个令牌反复应用相同的层来增加有效深度。来自早期循环的预测使模型能够在后续循环完成当前令牌的同时，开始处理下一个令牌。一次预测多个令牌可以隐藏更多的解码延迟，但早期的错误会使同一路径上的所有后续预测失效。我们提出了 LoopFlash，一种自推测解码器，它仅在临时噪声位置应用训练好的低秩适配器，使目标模型自身的浅层循环能够并行预测多个未来令牌。当出现重复的后缀时，LoopFlash 则改为从请求历史中复制其先前的延续内容。冻结的目标模型在全深度下对这两种类型的草稿进行验证。在 Ouro-1.4B 上，当未找到历史匹配时，我们的浅层草拟器在首次预测之外，平均能正确预测 4.56 个连续令牌（在七个额外令牌之中）。在五个模型上……

    arXiv:2612.26350v1 Announce Type: new  Abstract: Looped Transformers increase effective depth by applying the same layers repeatedly to each token. A prediction from an early loop lets the model start processing the next token while later loops finish the current one. Predicting several tokens at once could hide more decoding latency, but an early error invalidates every subsequent prediction along the same path. We introduce LoopFlash, a self-speculative decoder that applies trained low-rank adapters only at temporary noise positions, enabling the target model's own shallow loops to predict multiple future tokens in parallel. When a suffix repeats, LoopFlash instead copies its earlier continuation from the request history. The frozen target verifies both types of draft at full depth. On Ouro-1.4B, when no history match is found, our shallow drafter correctly predicts an average of 4.56 consecutive tokens beyond the first prediction, out of seven additional tokens. Across five models a
    
[^92]: STIR：面向智能体强化学习的状态引导轨迹干预与修复

    STIR: State-Guided Trajectory Intervention and Repair for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2612.26329](https://arxiv.org/abs/2612.26329)

    提出 STIR 框架，利用结构化执行证据让教师模型诊断失败轨迹、通过沙盒重入让学生模型生成修正，从而将 GRPO 训练的编码智能体在 SWE-bench Verified 上的性能从 17.0% 提升至 20.4%。

    

    arXiv:2612.26329v1 公告类型：交叉 摘要：使用组相对策略优化（GRPO）训练编码智能体需要代价高昂的工具调用式采样，然而全失败组无法提供二元奖励对比，稀疏成功组也仅能提供极少的正向示例。我们提出了状态引导的轨迹干预与修复。结构化的执行证据支持教师进行诊断、经过校验的沙盒重入以及学生生成的修正。其文本接口支持黑盒和白盒教师，且无需访问其 logits 或梯度。仅稀疏变体（STIRs）用于替换稀疏成功组中的失败槽位。STIR 还为全零组添加了共享提示组。这两种机制都保留了被修正动作的上下文。使用 Qwen3-14B 时，STIR 在 SWE-bench Verified 上达到 20.4%，而基础模型为 9.8%，GRPO 为 17.0%，同时也超过了同期的 QwQ-32B（18.8%）和 Gemma3-27B（10.2%）参考结果。本地验证达到 23.13%，比该基准高出 4.38 个百分点（原文此处被截断）。

    arXiv:2612.26329v1 Announce Type: cross  Abstract: Training coding agents with Group Relative Policy Optimization (GRPO) requires costly tool-using rollouts, yet all-failure groups provide no binary reward contrast and sparse-success groups offer few positive examples. We introduce State-Guided Trajectory Intervention and Repair (STIR). Structured execution evidence supports teacher diagnosis, checked sandbox reentry, and student-generated correction. Its text interface supports black-box and white-box teachers without their logits or gradients. The sparse-only variant (\STIRs{}) replaces failed slots in sparse-success groups. STIR also adds shared-hint groups for all-zero groups. Both preserve the context of corrected actions. With Qwen3-14B, STIR achieves 20.4\% on SWE-bench Verified, versus 9.8\% for the base model and 17.0\% for GRPO, also exceeding contemporary QwQ-32B (18.8\%) and Gemma3-27B (10.2\%) references. Local validation reaches 23.13\%, 4.38 percentage points above the f
    
[^93]: 连续思维链中并行搜索的结构性极限

    Structural Limits of Parallel Search in Continuous Chain-of-Thought

    [https://arxiv.org/abs/2612.26327](https://arxiv.org/abs/2612.26327)

    该论文提出了一个统一理论，证明连续思维链中的并行搜索同时受几何容量上限（$d/\ln n$）与双线性注意力算子的三条耦合定律约束，从而化解了潜在推理文献中关于并行搜索可行与不可行的表面矛盾。

    

    我们为Transformer中的单向量连续思维递归引入了一个统一理论，以解决2025–2026年潜在推理文献中一个表面上的矛盾。构造性分析证明连续思维可以通过叠加执行并行广度优先搜索，并在梯度流下学会这种搜索；而实证审计则报告了单线程坍缩、混合冲蚀、或仅限于从头训练模型的宽度受限搜索。我们证明这些发现其实占据着由同一结构机制的不同边界区域，该机制由两堵“墙”控制：一是由假阳性吸收所导致的数量级为 $d/\ln n$ 的几何容量上限，二是列中心双线性注意力算子 $\Mt = \Pi U^{\top} K^{\top} Q U$ 的三条耦合定律。定律I证明了一个精确的平移不变“覆盖–干涉”守恒律，统一了注意力头维度与表示各向异性的瓶颈，表明 $H$ 个头（$Hh = d$）……

    arXiv:2612.26327v1 Announce Type: cross  Abstract: We introduce a unified theory of single-vector continuous-thought recurrence in Transformers to resolve an apparent contradiction in the 2025--2026 latent-reasoning literature. Constructive analyses prove that continuous thoughts can execute parallel breadth-first search by superposition and learn it under gradient flow, whereas empirical audits report single-threaded collapse, mixture washout, or width-limited search restricted to models trained from scratch. We show that these findings occupy distinct boundary regimes of one structural mechanism governed by two walls: a geometric capacity ceiling of order $d/\ln n$ with absorbing false positives, and three coupled laws of the column-centered bilinear attention operator $\Mt = \Pi U^{\top} K^{\top} Q U$. Law~I proves an exact shift-invariant coverage--interference conservation law unifying head-dimension and representation-anisotropy bottlenecks, showing that $H$ heads ($Hh = d$) cann
    
[^94]: 因子复用泄露：从混淆权重中恢复TEE保护的模型

    Factor Reuse Leaks: Recovering TEE-Shielded Models from Obfuscated Weights

    [https://arxiv.org/abs/2612.26319](https://arxiv.org/abs/2612.26319)

    本文揭示TEE保护的LLM分区中跨层复用掩码因子会在各层间建立权重关联，并提出FactorMatch跨层恢复攻击，在无需查询的情况下即可恢复超过97%的受保护模型信息，暴露了该隐私保护方案的严重安全漏洞。

    

    arXiv:2612.26319v1 公告类型： cross 摘要：TEE保护的LLM分区（TSLP）旨在将微调权重私密地保存在用户设备上。可信执行环境（TEE）持有秘密权重掩码，而不可信的GPU使用掩码处理后的权重进行计算。由于TEE内存稀缺，跨层复用构成这些掩码的因子很有吸引力，但这也导致各层之间的掩码权重产生关联。FactorMatch利用这种关联进行跨层恢复：它先减去公开的预训练权重，再去除估计出的共同掩码结构。在一个受控的BERT示例中，因子复用使逻辑秘密存储量减少了91.7%。在三个分类模型/任务对上，复用使与目标答案的平均跨层一致性提高了34-45个百分点。在两个Llama目标上，无需查询的跨层恢复一致性超过97%。使用独立因子池可将该一致性降低至约20%，但逐层恢复仍能达到99.34%，并复现目标模型特有的错误。

    arXiv:2612.26319v1 Announce Type: cross  Abstract: TEE-shielded LLM partition (TSLP) aims to keep fine-tuned weights private on a user's device. A trusted execution environment (TEE) holds secret weight masks, while the untrusted GPU computes with the masked weights. Because TEE memory is scarce, reusing the factors that form these masks across layers is attractive, but it also links the masked weights across layers. FactorMatch exploits this link with cross-layer recovery: it subtracts the public pretrained weights and removes the estimated common mask structure. In a controlled BERT example, reuse reduces logical secret storage by 91.7%. Across three classification model/task pairs, reuse raises mean cross-layer agreement with target answers by 34-45 percentage points. On two Llama targets, cross-layer recovery exceeds 97% agreement without queries. Independent factor pools cut this to about 20%, yet layerwise recovery still reaches 99.34% and reproduces target-specific mistakes. TSL
    
[^95]: 不可分解测试效用与总体效用的在线最大化

    Online Maximization of Non-Decomposable Test and Population Utilities

    [https://arxiv.org/abs/2612.26310](https://arxiv.org/abs/2612.26310)

    该论文提出一个统一协议，将优化不可分解分类度量（如 Jaccard 指数和 F 度量）的期望测试效用（ETU）与总体效用（PU）两个框架连接起来，并证明对于光滑凹效用，ETU 基准在期望上受 PU 比较器控制，且具有小在线悔值的算法可通过在线到批转换获得 PU 保证。

    

    我们研究针对分类度量的序列学习问题，这些度量在样本之间不可分解，且是混淆矩阵的一般函数，例如 Jaccard 指数和 $F$ 度量。学习者依次观察样本、做出不可撤销的预测，并由最终的经验性能指标进行评估，从而形成一个在线悔值目标。在观察完整个序列之后，学习者还需返回一个供未来总体使用的分类器，从而形成一个总体悔值目标。这一统一协议连接了优化不可分解度量的两个核心框架：期望测试效用与总体效用。对于混淆矩阵的光滑凹效用函数，我们证明在期望意义上 ETU 基准可由总体的 PU 比较器所控制，并且具有较小在线悔值的算法通过在线到批的转换也能获得 PU 保证。随后我们转向非凹线性……（摘要在此处截断）

    arXiv:2612.26310v1 Announce Type: new  Abstract: We study sequential learning for classification metrics that are non-decomposable across instances and are general functions of the confusion matrix, such as the Jaccard index and the $F$-measure. The learner observes instances sequentially, makes irrevocable predictions, and is evaluated by the final empirical performance metric, leading to an online-regret objective. After observing the sequence, the learner also returns a classifier for future population use, leading to a population-regret objective. This single protocol connects two central frameworks for optimizing non-decomposable metrics: Expected Test Utility (ETU) and Population Utility (PU). For smooth concave utilities of the confusion matrix, we show that the ETU benchmark is controlled, in expectation, by the population PU comparator, and that an algorithm with small online regret also yields PU guarantees by an online-to-batch conversion. We then turn to non-concave linear-
    
[^96]: 重新思考合成数据难度：生成模型偏好困难样本

    Rethinking Synthetic Data Hardness: Generative Models Favour Hard Samples

    [https://arxiv.org/abs/2612.26309](https://arxiv.org/abs/2612.26309)

    本研究挑战了“生成模型主要合成简单样本”的普遍假设，通过对扩散模型和 GAN 训练轨迹中合成数据难度谱的跟踪发现，合成数据始终比真实数据偏向更高难度，且即使生成器收敛后仍保留高难度偏向。

    

    优先考虑困难训练样本可以提升分类器在真实数据上的泛化能力，这也推动了近年来难度感知生成方法的发展。这些方法的前提假设是：标准生成模型主要合成简单样本。在本工作中，我们在 CIFAR-100 和 Tiny ImageNet 上，通过跟踪类条件扩散模型（EDM）和生成对抗网络（StyleGAN2-ADA）整个训练轨迹中合成数据的难度谱来检验这一假设。与普遍假设相反，我们发现合成数据在整个训练过程中相对于真实数据始终偏向更高的难度。随着生成器收敛以及图像保真度（FID 和 IS）的提升，合成数据的难度分布会向更简单的样本偏移，但即使在收敛时仍保留对更高难度的残余偏向。关键的是，在按难度分层的合成数据上训练分类器……（原文摘要在此处截断）

    arXiv:2612.26309v1 Announce Type: cross  Abstract: Prioritizing hard training samples improves classifier generalization on real data, which has motivated development of recent hardness-aware generative methods. These approaches operate under the premise that standard generative models predominantly synthesize easy samples. In this work, we test this assumption by tracking the hardness spectrum of synthetic data across the training trajectory of class-conditional diffusion models (EDM) and generative adversarial networks (StyleGAN2-ADA) on CIFAR-100 and Tiny ImageNet. Contrary to prevailing assumptions, we find that synthetic data remains consistently skewed toward higher hardness relative to real data throughout training. As generators converge and image fidelity (FID and IS) improves, the synthetic hardness distribution shifts toward easier samples, yet retains a residual bias toward higher difficulty even at convergence. Crucially, training classifiers on hardness-stratified synthet
    
[^97]: PI-EMG：利用特权信息增强表面肌电信号解码

    PI-EMG: Enhancing Surface Electromyographic Decoding using Privileged Information

    [https://arxiv.org/abs/2612.26306](https://arxiv.org/abs/2612.26306)

    该论文提出利用测试阶段不可用的特权信息（如初始姿态条件和用户ID等元数据），通过多任务训练显著提升表面肌电信号手部姿态解码的精度，跟踪误差降低3.5%-5.1%，回归误差降低5.3%-8.0%。

    

    emg2pose基准测试为训练表面肌电信号手部姿态解码的通用模型提供了便利，这类模型可用于新颖直观的人机交互方式。该基准定义了两个任务：跟踪任务——从真实初始姿态出发，根据sEMG预测手部姿态；回归任务——不提供初始姿态。在稳定位置训练之后，位置解码相较于匹配的速度模型将跟踪误差降低了3.5% - 5.1%。在回归任务上，我们发现初始姿态条件化提供了有价值的特权信息（PI），通过多任务跟踪与回归训练，位置解码的回归任务误差降低了5.3% - 8.0%。其他在测试时不可用的特权信息，如元数据，同样可用于增强训练。为了利用用户ID和样本ID等元数据，我们实现了元数据条件化（Metadata-conditioned）……

    arXiv:2612.26306v1 Announce Type: cross  Abstract: The emg2pose benchmark facilitates training generic models for surface electromyography (sEMG) hand pose decoding, which can be used for novel intuitive human-computer interaction modalities. This benchmark defines two tasks: tracking, where hand pose is predicted from sEMG starting from a ground-truth initial pose, and regression, where the initial pose is not provided. After stabilizing position training, position decoding reduced tracking errors by 3.5% - 5.1% relative to matched velocity models. On the regression task, we find that initial pose conditioning provides valuable privileged information (PI), with multi-task tracking and regression training reducing regression task error by 5.3% - 8.0% for position decoding. Other privileged information that is not available at test time, such as metadata, can also be used to enhance training. To take advantage of metadata such as user ID and sample ID, we implemented Metadata-conditione
    
[^98]: NLC$^2$：一个面向Visual Genome的词汇与语义谓词精炼流水线

    NLC$^2$: A Lexical and Semantic Predicate Refinement Pipeline for Visual Genome

    [https://arxiv.org/abs/2612.26301](https://arxiv.org/abs/2612.26301)

    本文提出NLC$^2$精炼流水线，通过规范化、词形还原和语义聚类等手段解决Visual Genome数据集中被长期忽视的谓词语义与词汇歧义问题，从而提升场景图生成任务的训练数据质量。

    

    场景图生成（SGG）已成为计算机视觉中的一项重要任务，其应用涵盖视觉理解、图像生成和机器人动作规划等领域。然而，训练数据依然稀缺：密集且准确的场景图标注制作成本高昂。作为SGG事实上的大规模基准，Visual Genome（VG）及其VG150子集存在已被广泛记录的质量问题，包括标注噪声大、不一致和不完整，以及谓词不平衡和严重的长尾效应。近期大多数工作都集中在减少谓词不平衡上。在本文中，我们解决了长期被忽视的语义和词汇歧义问题：许多谓词描述的是相同的视觉关系，但标注者的措辞不同，这迫使模型去区分实际上相同的类别。我们系统地分析了VG的谓词词汇，并提出了NLC$^2$——一个结合了规范化、词形还原和语义聚类等步骤的精炼流水线……

    arXiv:2612.26301v1 Announce Type: cross  Abstract: Scene Graph Generation (SGG) has become an important task in computer vision, with applications spanning visual understanding, image generation, and robotic action planning. Yet training data remains scarce: dense, accurate scene-graph annotation is costly to produce. The de facto large-scale benchmark for SGG, Visual Genome (VG) and its VG150 split, has well-documented quality issues, including noisy, inconsistent, and incomplete annotations, as well as predicate imbalance and strong long-tail effects. Most recent efforts focus on reducing predicate imbalance. In this paper, we address the often overlooked problem of semantic and lexical ambiguity: many predicates describe the same visual relation but differ in annotator wording, forcing models to distinguish effectively identical classes. We systematically analyze VG's predicate vocabulary and propose NLC$^2$, a refinement pipeline combining Normalization, Lemmatization, semantic Clu
    
[^99]: 绘制基于传感器的人体活动识别的性能极限

    Mapping the Limits of Sensor-Based Human Activity Recognition

    [https://arxiv.org/abs/2612.26295](https://arxiv.org/abs/2612.26295)

    该研究通过系统性地改变传感器通道、身体位置、采样率、频谱内容、窗口长度和信号质量等维度，绘制了可穿戴传感器人体活动识别的“充分性边界”，发现轻度信号退化（如6.25 Hz低通滤波和5%丢包）在几乎所有数据集和模型组合中仍能维持识别性能。

    

    在人体活动识别（HAR）性能下降之前，可穿戴传感器数据能被退化到何种程度？我们通过单独和组合地改变传感器通道与身体位置、采样率、频谱内容、窗口长度和信号质量，绘制了多维充分性边界。我们采用留一被试验证以及三种互补的诊断探针（逻辑回归、RBF核支持向量机和MiniRocket）对DLA、MHealth和PAMAP2数据集进行了评估。我们使用配对95%自助置信区间衡量平衡准确率损失，并设定2个百分点的充分性边界来判定每个条件。单独应用时，6.25 Hz低通滤波和5%数据包丢失在所有数据集和探针上均满足充分性标准。结合轻度退化的三种探索性配置在27个数据集-探针比较中有25个是充分的。最严格的配置在所有（原文摘要在此处截断）

    arXiv:2612.26295v1 Announce Type: new  Abstract: How much can wearable sensor data be degraded before human activity recognition (HAR) performance declines? We map a multidimensional sufficiency frontier by varying sensor channels and body locations, sampling rate, spectral content, window length, and signal quality, both individually and in combination. We evaluate DLA, MHealth, and PAMAP2 using leave-one-subject-out validation and three complementary diagnostic probes: logistic regression, an RBF-kernel support vector machine, and MiniRocket. We classify each condition using a paired 95\% bootstrap confidence interval for balanced accuracy loss and a sufficiency margin of 2 percentage points. Applied individually, low-pass filtering at 6.25~Hz and 5\% packet loss met the sufficiency criterion across all datasets and probes. Three exploratory profiles combining mild degradations were sufficient in 25 of 27 dataset--probe comparisons. The most restrictive profile sufficient across all 
    
[^100]: FHRFounder：跨感知模态的胎心监护基础模型

    FHRFounder: A Fetal Heart Rate Foundation Model across Sensing Modalities

    [https://arxiv.org/abs/2612.26290](https://arxiv.org/abs/2612.26290)

    本研究开发了跨感知模态的胎心监护基础模型FHRFounder，系统揭示了胎心监护数据对多胎妊娠、早产、剖宫产和低出生体重等多种母胎结局的预测价值，并证明其可与临床协变量互补以提升预测性能。

    

    胎心监护（FHR）被广泛用于评估胎儿的健康状况，但其在母体和胎儿各类结局中的预测价值尚未得到充分刻画。在本研究中，我们构建了一个临床队列，将来自11,385名参与者的61,140条常规胎心监护记录与多样化的临床表型相关联，并开发了FHRFounder——一个在约270,000条来自不同感知模态的标准化胎心监护序列上预训练的基础模型。通过使用共享编码器，我们系统性地研究了胎心监护在20个分类任务中的预测价值。预测性能在不同结局之间差异显著，其中多胎妊娠、早产、剖宫产和低出生体重的AUROC超过0.70。对于部分结局，胎心监护衍生的信息补充了常规可获得的临床协变量，将低出生体重的AUROC从0.632提升至0.724，将剖宫产的AUROC从0.680提升至0.734。

    arXiv:2612.26290v1 Announce Type: cross  Abstract: Fetal heart rate (FHR) monitoring is widely used to assess fetal well-being, yet its predictive value across maternal and fetal outcomes remains incompletely characterized. Here, we assembled a clinical cohort linking 61,140 routine FHR recordings from 11,385 participants to diverse clinical phenotypes and developed FHRFounder, a foundation model pretrained on approximately 270,000 standardized FHR sequences from different sensing modalities. Using a shared encoder, we systematically investigated the predictive value of FHR across 20 classification tasks. Predictive performance varied substantially across outcomes, with AUROCs exceeding 0.70 for multiple births, preterm birth, caesarean delivery, and low birthweight. FHR-derived information complemented routinely available clinical covariates for selected outcomes, increasing the AUROC from 0.632 to 0.724 for low birthweight and from 0.680 to 0.734 for caesarean delivery. The magnitude
    
[^101]: 认知压力下动力两轮车碰撞的空间风险模式：对安全管理的启示

    Spatial Risk Patterns of PTW Collisions under Cognitive Stress: Implications for Safety Management

    [https://arxiv.org/abs/2612.26288](https://arxiv.org/abs/2612.26288)

    该研究通过模拟器实验与DBSCAN聚类等热点分析方法发现，认知压力下动力两轮车碰撞风险高度集中于路线主交叉口（占碰撞窗口的92.8%），为具有空间针对性的交通安全管理提供了依据。

    

    动力两轮车（PTWs）在低中收入国家被广泛用于短距离城市出行，但其骑手面临的碰撞风险显著偏高，而认知压力如何塑造这种风险的空间分布仍缺乏充分表征。目前关于时间压力下动力两轮车碰撞风险集中出现在哪些位置，以及道路几何形态如何与骑手行为相互作用从而产生这种集中，证据仍然不足。本研究旨在填补这一空白，利用来自153次骑行（51名参与者，分别在无、低、高时间压力条件下）的高分辨率模拟器数据，采用DBSCAN聚类、三维风险地形和二维直方图可视化方法，对动力两轮车碰撞进行热点检测分析。在模拟场景中，98.9%的碰撞窗口集中在两个空间热点上，其中位于路线主交叉口的一个主要热点占这些碰撞窗口的92.8%。XGBoost（摘要在此处被截断）

    arXiv:2612.26288v1 Announce Type: new  Abstract: Powered two-wheelers (PTWs) are widely used in low- and middle-income countries for short-distance urban trips, yet their riders face disproportionately high crash risk, and how cognitive stress shapes the spatial distribution of that risk remains poorly characterized. There is insufficient evidence on where PTW collision risk concentrates under time pressure and how roadway geometry interacts with rider behavior to produce that concentration. The present study aims to fill this gap by performing a hotspot-detection analysis of PTW collisions using high-resolution simulator data from 153 rides (51 participants under no, low, and high time pressure), analyzed with DBSCAN clustering, 3D risk topography, and 2D histogram visualization. Within the simulated scenario, 98.9% of all collision windows concentrate in two spatial hotspots, with a single primary hotspot at the route's main intersection accounting for 92.8% of these windows. XGBoost
    
[^102]: 通过机制依赖的因果建模优化RAG性能

    Optimizing RAG Performance through Regime-Dependent Causal Modeling

    [https://arxiv.org/abs/2612.26285](https://arxiv.org/abs/2612.26285)

    该论文提出一个机制依赖的因果建模框架，将RAG流程建模为结构因果模型，并利用感知交互的广义可加模型捕捉配置对性能的非线性和机制依赖效应，从而降低RAG配置优化的成本并提升可解释性。

    

    检索增强生成系统将信息检索与大语言模型相结合，以提升答案的接地性、事实一致性和领域适应能力。在实践中，RAG的性能取决于一组异质且相互作用的的设计选择，包括分块策略、嵌入模型、检索方法、重排序以及生成器的选择，这使得配置优化成本高昂且难以解释。我们提出了一个机制依赖的因果建模框架，用于分析RAG配置如何影响下游性能。该框架将RAG流程表示为一个结构因果模型，其中离散的架构选择定义了运行机制，而连续超参数则在这些机制内以条件方式发挥作用。为了估计性能机制，我们采用了一种感知交互的广义可加模型，它能够捕捉非线性和机制依赖效应，同时支持干预性与（摘要在此处截断）

    arXiv:2612.26285v1 Announce Type: new  Abstract: Retrieval-Augmented Generation (RAG) systems combine information retrieval with large language models to improve grounding, factual consistency, and domain adaptation. In practice, RAG performance depends on a heterogeneous set of interacting design choices, including chunking strategy, embedding models, retrieval methods, reranking, and generator selection, making configuration optimization costly and difficult to interpret.   We propose a regime-dependent causal modeling framework for analyzing how RAG configurations affect downstream performance. The framework represents the RAG pipeline as a Structural Causal Model, in which discrete architectural choices define operational regimes and continuous hyperparameters act conditionally within those regimes. To estimate the performance mechanism, we employ an interaction-aware generalized additive model that captures nonlinear and regime-dependent effects while supporting interventional and
    
[^103]: 奖励即所需：智能体AI系统的对抗性评估与加固

    Reward is All You Need for Adversarial Evaluation and Hardening of Agentic AI Systems

    [https://arxiv.org/abs/2612.26283](https://arxiv.org/abs/2612.26283)

    本文提出将强化学习作为智能体AI系统对抗性评估与加固的方法论基础，通过将对抗评估建模为序贯决策问题，无需获取目标系统梯度即可从系统级结果中优化攻击者策略。

    

    智能体AI系统的安全性与我们发现其漏洞的能力密不可分。在缺乏智能体AI系统通用鲁棒性保证的情况下，安全性必须针对具有特定能力的攻击者进行实证评估。此类评估的可信度取决于攻击者优化攻击并适应已部署防御措施的能力。然而，将模型、防护栏和外部工具组合成不可微分的系统，对传统的基于梯度的对抗优化方法构成了挑战，即使在白盒访问条件下也是如此。我们认为强化学习（RL）为解决这一问题提供了方法论基础。通过将对抗性评估表述为序贯决策问题，RL能够从可观察的系统级结果中恢复攻击者策略的基于梯度的优化，而无需通过目标系统获取梯度。我们正式建立了这一特性……

    arXiv:2612.26283v1 Announce Type: new  Abstract: The security of agentic AI systems is inseparable from our ability to discover their vulnerabilities. In the absence of general robustness guarantees for agentic AI systems, security must be assessed empirically against adversaries of specified capability. The credibility of such assessments depends on the adversary's ability to both optimize attacks and adapt to deployed defenses. However, the composition of models, guardrails, and external tools into non-differentiable systems challenges conventional gradient-based adversarial optimization, even under white-box access. We posit that reinforcement learning (RL) provides the methodological foundation for addressing this problem. By formulating adversarial evaluation as sequential decision-making, RL recovers gradient-based optimization of attacker policies from observable system-level outcomes, without requiring gradients through the target system. We formally establish this property for
    
[^104]: SP-LoRA：面向稳定-可塑性的基于LoRA持续学习的功能子空间分解

    SP-LoRA: Functional Subspace Decomposition for Stable-Plastic LoRA-based Continual Learning

    [https://arxiv.org/abs/2612.26269](https://arxiv.org/abs/2612.26269)

    论文提出SP-LoRA，通过功能子空间分解区分共享可迁移知识与任务特定适应方向，将基于LoRA持续学习的稳定性-可塑性困境重新界定为一个子空间分配问题。

    

    持续学习（CL）旨在使模型适应不断演变的任务，同时保留先前获得的知识。随着参数高效微调（PEFT）的兴起，低秩适应（LoRA）已成为对大型预训练模型进行持续适应的一种有前景的方法。然而，现有的基于LoRA的持续学习方法主要遵循隔离范式，即将任务更新相互分离以减少干扰。在这项工作中，我们证明这种隔离策略忽视了LoRA更新方向的功能性角色：共享子空间可以编码对未来任务有益的可迁移知识，而隔离的方向可能提供不足的适应能力。因此，基于LoRA的持续学习中的稳定性-可塑性困境不仅仅是一个优化问题，而本质上是一个子空间分配问题。受这一观察的启发，我们从特征子空间投影的角度重新审视LoRA，并提出了

    arXiv:2612.26269v1 Announce Type: cross  Abstract: Continual learning (CL) aims to adapt models to evolving tasks while preserving previously acquired knowledge. With the emergence of parameter-efficient fine-tuning (PEFT), Low-Rank Adaptation (LoRA) has become a promising approach for continual adaptation of large pretrained models. However, existing LoRA-based CL methods predominantly follow an isolation paradigm, where task updates are separated to reduce interference. In this work, we show that such an isolation strategy overlooks the functional roles of LoRA update directions: shared subspaces can encode transferable knowledge beneficial for future tasks, while isolated directions may provide insufficient adaptation capacity. Therefore, the stability--plasticity dilemma in LoRA-based CL is not merely an optimization issue, but fundamentally a subspace allocation problem. Motivated by this observation, we revisit LoRA from the perspective of feature-subspace projection and propose 
    
[^105]: Grokking（顿悟）现象的几何起源：通过主动结构重组加速泛化

    The Geometric Origin of Grokking: Accelerating Generalization via Active Structural Reorganization

    [https://arxiv.org/abs/2612.26251](https://arxiv.org/abs/2612.26251)

    本文通过机制分析揭示grokking现象源于词元表示向明确几何结构的角度重组，并提出R2G损失通过结构性排斥主动重塑表示流形，从而在算法和语言任务中有效加速模型泛化。

    

    Grokking（顿悟）现象——即模型在过拟合训练数据很久之后突然获得泛化能力的现象——仍然是神经网络动力学中一个令人困惑的挑战。通过机制分析，我们发现这一转变从根本上是由词元表示的结构性重组驱动的，grokking的发生意味着表示向一种明确定义的几何结构转变，并揭示了模型对数据双重特性的独特理解。基于这些几何洞察，我们提出了R2G（Repel-to-Grokking）损失函数，这是一种通过施加结构性排斥来主动重塑表示流形的干预方法。R2G的多功能性在算法任务和语言任务中均得到了实证验证，同时我们的理论分析和消融研究共同证明，角度重组是grokking的主要驱动力。我们的工作为grokking的演化提供了一个新颖的机制视角，并提供了一个有用的……

    arXiv:2612.26251v1 Announce Type: new  Abstract: Grokking, the phenomenon where models suddenly generalize long after overfitting training data, remains a puzzling challenge in neural network dynamics. Through mechanistic analysis, we find that this transition is fundamentally driven by a structural reorganization of token representations, with the onset of grokking entailing a shift toward a well-defined geometry, and reveal the model's distinct understanding of data's dual characteristics. Building on these geometric insights, we propose R2G (Repel-to-Grokking) Loss, an active intervention that reshapes the representation manifold by enforcing structural repulsion. The versatility of R2G is empirically validated in both algorithmic and linguistic tasks, while our theoretical analysis and ablation studies jointly demonstrate that angular reorganization is the primary driver of grokking. Our work offers a novel mechanistic perspective on the evolution of grokking and provides a useful 
    
[^106]: 多头符号调色板注意力：O(T·K) 衰减线性序列混合，以零样本8倍长度外推超越 RoPE + FlashAttention

    Multi-Head Signed-Palette Attention: O(T * K) Decayed Linear Sequence Mixing That Outperforms RoPE + FlashAttention with Zero-Shot 8x Length Extrapolation

    [https://arxiv.org/abs/2612.26243](https://arxiv.org/abs/2612.26243)

    该论文提出多头符号调色板注意力，一种 O(T·K) 线性复杂度序列混合机制，通过 softmax 门控记忆桶、内容门控指数衰减和有界符号检索调色板实现稳定的有界状态更新，在零样本8倍长度外推下超越 RoPE + FlashAttention。

    

    二次复杂度 O(T²) 的自注意力仍然是长上下文序列建模的核心瓶颈，而旋转位置编码在零样本长度外推下会出现性能退化。我们提出了多头符号调色板注意力，这是一种线性时间 O(T·K) 的序列混合器，完全不需要 QKᵀ 注意力矩阵。每个头通过 softmax 门控将 token 路由到 K 个记忆桶（K=8 << d_h=64），配合内容门控指数衰减 γ_{t,h,k} 和对称符号检索调色板 c_k ∈ [-1, 1]，并结合因果深度卷积 Conv1D（k=4）与 SiLU 输出门控。我们证明，通过每个衰减桶的累积写入质量进行归一化，可以将每个槽严格限定在过去值的凸包之内，且该结论对任意 T → ∞ 均成立；同时符号调色板支持有界的加法（+）与减法（−）多时间尺度过滤。在流式 FineWeb 上（1000万 token、1200 步、相同的验证设置……）

    arXiv:2612.26243v1 Announce Type: new  Abstract: Quadratic $O(T^2)$ self-attention remains the central bottleneck in long-context sequence modeling, while Rotary Position Embeddings (RoPE) degrade under zero-shot length extrapolation. We introduce Multi-Head Signed-Palette Attention (MultiHeadPalette v2), a linear-time $O(T \cdot K)$ sequence mixer with zero $Q K^\top$ attention matrices. Each head routes tokens via softmax gates into $K$ memory buckets ($K=8 \ll d_h=64$) with content-gated exponential decays $\gamma_{t,h,k}$ and a symmetric signed retrieval palette $c_k \in [-1, 1]$, paired with a causal depthwise Conv1D ($k=4$) and a SiLU output gate. We prove that normalizing each decayed bucket by its accumulated write mass bounds every slot strictly inside the convex hull of past values for arbitrary $T \to \infty$, while the signed palette enables bounded additive (+) and subtractive (-) multi-timescale filtering. On streaming FineWeb (10M tokens, 1,200 steps, identical validatio
    
[^107]: 预测重采样的变分包装器

    Variational Wrapper for Predictive Resampling

    [https://arxiv.org/abs/2612.26240](https://arxiv.org/abs/2612.26240)

    提出变分包装器，通过构造辅助变分分布序列修复预测重采样中鞅性质被破坏导致的预测漂移问题，在不改动原始模型的前提下为神经网络实现有原则的不确定性量化。

    

    预测重采样可以通过反复插补未来数据，在无需显式指定先验和似然的情况下，为神经网络提供有原则的不确定性量化。鞅性质是该方法的核心，因为它确保重采样的预测收敛到一个稳定的信念状态，并且平均而言始终以当前预测为中心。然而，理论与实践之间仍存在相当大的差距。近期应用中的一个问题是，重采样可能违反这一性质，导致预测在模型自身生成的数据下发生漂移。在此，我们提出了一种通过变分包装器解决该问题的简单方法。该包装器保持原始模型和重采样过程完全不变，仅利用重采样得到的未来数据构造一个辅助的变分分布序列，以量化在给定查询点（如预测均值或类别概率）处预测器预测参数的不确定性。

    arXiv:2612.26240v1 Announce Type: cross  Abstract: Predictive resampling can enable principled uncertainty quantification for neural networks by repeatedly imputing future data, without explicitly specifying a prior and likelihood. The martingale property is central to this approach, as it ensures that the resampled predictions converge to a stable belief state and remain centered at the current prediction on average. However, there remains a substantial gap between theory and practice. One issue with recent applications is that resampling can violate this property, causing the predictions to drift under the model's own generated data. Here, we propose a simple fix to this via the variational wrapper. The wrapper leaves the original model and resampling intact and only uses the resampled future to construct an auxiliary sequence of variational distributions that quantifies uncertainty about the forecaster's predictive parameter at a given query, such as a predictive mean or class proba
    
[^108]: 知识还是记忆？基于训练截止日期之后表格数据的权重空间编程

    Knowledge or Memorisation? Weight-Space Programming on Post-Cutoff Tabular Data

    [https://arxiv.org/abs/2612.26234](https://arxiv.org/abs/2612.26234)

    该研究通过在LLM训练截止日期之后采集的表格数据上对比命名与盲测条件并设置阴性对照，证明权重空间编程中LLM的性能提升源于真实的领域知识而非对数据集的记忆。

    

    在权重空间编程（WSP）中，大语言模型（LLM）通过手工方式直接编写一个小型神经网络的权重，而不使用梯度下降。在表格数据上，近期研究发现这类网络与经过拟合训练的学习器相比具有竞争力，但这些评估使用的是LLM可能已经记住的公开基准数据集，因此无法区分领域知识与对数据集的识别。我们在9个二分类任务上测试了权重空间编程，这些任务基于模型训练截止日期之后（2026年7月至11月）记录的数据构建，每个任务都有一个命名版本和一个盲测版本（列名经过打乱和匿名化处理），另外还设有阴性对照。仅使用32行训练数据，Claude Opus 5.5 所编写的网络在命名版本下的ROC AUC比盲测版本高出0.046，这一现象出现在8/9个任务上（Wilcoxon检验 p=0.008；在我们报告的全部14次比较经过Holm校正后为0.086）。使用同一LLM的另外两种方式也显示出命名带来的相同增益，而阴性对照则保持在随机水平：知识确实……（摘要原文在此处截断）

    arXiv:2612.26234v1 Announce Type: cross  Abstract: In weight-space programming (WSP), a large language model (LLM) writes the weights of a small neural network by hand, without gradient descent. On tabular data, recent work finds that such networks are competitive with fitted learners, but it evaluates them on public benchmarks that the LLM may have memorised, so it cannot tell domain knowledge from recognition of the dataset. We test WSP on 9 binary classification tasks built from data recorded after the model's training cutoff (July-November 2026), each in a named version and in a blind version with scrambled, anonymous columns, plus a negative control. With 32 training rows, Claude Opus 5.5 writes networks whose ROC AUC is 0.046 higher with names than without, on 8/9 tasks (Wilcoxon p = 0.008; 0.086 after Holm correction over all 14 comparisons we report). Two other ways of using the same LLM show the same gain from names, and the negative control stays at chance: the knowledge carr
    
[^109]: 重新思考潜空间推理方法：潜空间推理大语言模型尚未利用Token连续性

    Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity

    [https://arxiv.org/abs/2612.26220](https://arxiv.org/abs/2612.26220)

    研究发现当前的潜空间推理大语言模型并未真正利用连续Token的输入相关性——即使向量量化使潜空间Token坍缩为与输入无关的位置固定向量，模型仍能保持绝大部分推理准确率。

    

    潜空间推理方法用连续的隐状态取代显式的思维链，其动机在于认为连续的潜空间Token是比离散Token更丰富的推理媒介。我们检验了当前方法是否真正利用了这种连续性，即其准确率是否依赖于所传递潜空间状态随输入的变化。我们采用向量量化（VQ）作为干预手段，应用于CODI、Coconut及其SIM-CoT监督变体，在训练条件基本一致的前提下，强制每个潜空间状态通过一个小型的位置特定码本。我们的主要发现是：即使该接口发生坍缩，潜空间推理依然保持其准确率——码本迅速坍缩为每个位置仅有一个活跃向量，使得所有输入都接收到相同的潜空间Token，但量化后的模型仍保留了连续版本模型的大部分准确率（在Llama-3.2-1B上，CODI的平均准确率为41.56对41.94，且在……）

    arXiv:2612.26220v1 Announce Type: cross  Abstract: Latent reasoning methods replace explicit chain-of-thought with continuous hidden states, motivated by the view that continuous latent tokens are a richer medium for reasoning than discrete tokens. We test whether current methods take advantage of this continuity, i.e., whether their accuracy depends on input-dependent variation of the communicated latent states. Using vector quantization (VQ) as an intervention on CODI, Coconut, and their SIM-CoT-supervised variants, we force each latent state through a small position-specific codebook under otherwise matched training. Our main finding is that latent reasoning keeps its accuracy even when this interface collapses: the codebooks rapidly collapse to a single active vector per position, so every input receives the same latent tokens, yet the quantized models retain most of the accuracy of their continuous counterparts (41.56 vs. 41.94 average accuracy for CODI on Llama-3.2-1B, and within
    
[^110]: 冻结预测器的函数鞅一致性与摊销不确定性

    Functional Martingale Coherence and Amortized Uncertainty for Frozen Forecasters

    [https://arxiv.org/abs/2612.26212](https://arxiv.org/abs/2612.26212)

    本文提出一种针对冻结预测器的一致性修复方法，通过依据各候选补全对目标量的改变来重新加权补全分布，从而在保留预测器响应的前提下消除自我补全引发的漂移，并无需反复未来推演即可获得对整个未来延续的摊销式不确定性量化。

    

    预测性重采样通过从预测器递归地补全未来观测，来量化某一目标量上的不确定性，从而为该量诱导出一个分布。然而，通用的预训练预测器可能会在其自身的补全下系统性地偏移该目标量，将随机的未来变化与自我引发的漂移混为一谈。我们开发了一种一致性修复方法：该方法保留预测器对增广上下文的响应，转而对补全分布进行重新加权。在每个上下文处，我们测量每个候选补全会如何改变目标量，并利用这些变化来重新加权补全分布。同一构造还可以扩展到对单步变化的局部协方差进行控制。然而，局部协方差并不能决定整个未来延续过程上的不确定性。直接估计这一量需要反复进行未来推演，而仅凭当前的局部协方差又不足以确定……

    arXiv:2612.26212v1 Announce Type: new  Abstract: Predictive resampling quantifies uncertainty over a quantity of interest by recursively imputing future observations from a forecaster, thereby inducing a distribution over that quantity. However, a generic pretrained forecaster can systematically shift the quantity under its own imputations, conflating stochastic future variation with self-induced drift. We develop a coherence repair that preserves the forecaster's responses to augmented contexts and instead reweights the imputation law. At each context, we measure how each candidate imputation changes the quantity of interest and use these changes to reweight the imputation law. The same construction extends to controlling the local covariance of one-step changes. Local covariance, however, does not determine the uncertainty over an entire continuation. Directly estimating this quantity requires repeated future rollouts, while the current local covariance alone is insufficient to deter
    
[^111]: 安全但未获认证：风险控制型停止策略的校准代价

    Safe but Not Certified: The Calibration Cost of a Risk-Controlled Stopping Policy

    [https://arxiv.org/abs/2612.26192](https://arxiv.org/abs/2612.26192)

    本文指出很少错误认证不安全停止策略的测试也可能无法认证安全策略，并证明几乎必然认证的最优平均时间渐近于log(1/δ)/I，其中精确测试在临床策略认证中所需病例数显著少于Hoeffding-Bentkus测试。

    

    一个很少错误认证不安全停止策略的测试，也可能无法认证安全的策略。在一项包含367个病例的临床回放实验中，同一个精确测试以0.10的概率认证了最便宜的安全确定性规则，以0.85的概率认证了另一个确定性规则，并以0.86的概率认证了一个随机化策略。我们推导了针对违反风险或覆盖率目标的每例信息量I。对于具有非退化结局且信息量非零有限的严格安全策略，随着虚假认证上限δ趋于零，几乎必然认证的最优平均时间渐近于log(1/δ)/I。在40个临床策略的评估中，为达到90%的检验效能，Hoeffding-Bentkus测试所需的病例数中位数为精确测试的1.43倍。对于随机化策略，完整回合揭示了每条规则本会做出的决策。当约束接近临界时，若规则选择占方差的s比例，信息量约增加1/(1-s)倍。

    arXiv:2612.26192v1 Announce Type: new  Abstract: A test that rarely certifies unsafe stopping policies can also fail to certify safe ones. In a clinical replay with 367 cases, the same exact test certifies the cheapest safe deterministic rule with probability 0.10, another deterministic rule with 0.85, and a randomized policy with 0.86. We derive the information $I$ per case against violations of the risk or coverage target. For strictly safe policies with nondegenerate outcomes and $0<\infty$, the optimal mean time to almost-sure certification is asymptotic to $\log(1/\delta)/I$ as the false certification limit $\delta$ vanishes. Across 40 clinical policies, Hoeffding-Bentkus tests needed a median of 1.43 times as many cases as the exact test for 90% power. For randomized policies, complete episodes reveal what every rule would have done. Near a binding constraint, information increases by a factor of about $1/(1-s)$ when rule selection accounts for a fraction $s$ of the variance in t
    
[^112]: PhiMixer：面向长期时间序列预测的预测起点相位条件化

    PhiMixer: Forecast-Origin Phase Conditioning for Long-Term Time-Series Forecasting

    [https://arxiv.org/abs/2612.26191](https://arxiv.org/abs/2612.26191)

    提出轻量级相位条件化架构PhiMixer，利用预测起点相位调制时间与跨通道处理，通过节律感知相对注意力（RRF）和相位感知低秩通道混合器（PILCM）捕捉周期性依赖，在12个长期时间序列预测基准中的多数上取得最佳平均性能。

    

    多元时间序列预测涉及时间依赖性和跨通道依赖性，其动态特性会随周期性循环而变化。我们研究预测起点相位是否能够作为一种条件信号，使预测变换适应潜在的节律状态。我们提出了PhiMixer，一种轻量级的相位条件化架构，它从输入中分离出可学习的多周期循环分量，并利用预测起点相位来调制时间维度和跨通道处理。其节律感知相对注意力（RRF）捕捉周期性时间结构，而相位感知低秩通道混合器（PILCM）生成依赖相位的低秩通道变换，无需密集的O(C²)交互。在所比较的方法中，PhiMixer在12个基准中的6个上取得了最佳平均MSE，在12个基准中的8个上取得了最佳平均MAE。消融实验表明，主动相位条件化带来了持续的增益。

    arXiv:2612.26191v1 Announce Type: new  Abstract: Multivariate time-series forecasting involves temporal and cross-channel dependencies whose dynamics can vary across recurring cycles. We investigate whether forecast-origin phase can serve as a conditioning signal for adapting forecasting transformations to the underlying rhythmic state. We introduce PhiMixer, a lightweight phase-conditioned architecture that separates learnable multi-period cyclic components from the input and uses forecast-origin phase to modulate temporal and cross-channel processing. Its rhythm-aware relative attention (RRF) captures periodic temporal structure, while the Phase-Informed Low-Rank Channel Mixer (PILCM) generates phase-dependent low-rank channel transformations without dense O(C^2) interactions. PhiMixer achieves the best average MSE on 6 of 12 benchmarks and the best average MAE on 8 of 12 benchmarks among the compared methods. Ablation studies show that active phase conditioning provides consistent g
    
[^113]: 有限视野下Solomonoff预测中的提示长度与可计算性

    Prompt length and computability in Solomonoff prediction over a finite horizon

    [https://arxiv.org/abs/2612.26171](https://arxiv.org/abs/2612.26171)

    该论文针对有限视野H下的Solomonoff预测，证明了使归一化预测在总变差距离δ内逼近目标分布所需的提示长度具有紧致界Θ(H·log(2+n/H))，并研究了单个程序能否为所有有限历史选出这样的提示。

    

    我们需要在一段历史后面追加多少比特，才能使归一化的Solomonoff预测对接下来H个比特的预测与目标分布之间的总变差距离不超过δ？一个程序能否为每个有限历史都找到这样的提示？固定一台通用单调机器U。首先，设目标为可计算平稳二元过程μ的前H个比特的分布。对每个长度不超过n比特的历史，取其最短成功提示的长度，并记R^δ_{U,μ}(n,H)为这些长度的最大值。我们证明了匹配的上下界：对于0<δ<1/2，所有充分大的n以及每个满足1≤H≤n且n/H≥log₂(H+4)的H，都有R^δ_{U,μ}(n,H)=Θ_{U,μ,δ}(H·log₂(2+n/H))。接着固定H≥1以及H比特字符串上的任意目标分布，甚至是不可计算的分布。设q*为最不可能字符串的概率。提示选择函数为每个有限历史分配一个有限提示……（摘要在此处截断）

    arXiv:2612.26171v1 Announce Type: cross  Abstract: How many bits must we append to a history to bring the normalized Solomonoff forecast for the next $H$ bits within total variation distance $\delta$ of a target? Can one program find such a prompt for every finite history?   Fix a universal monotone machine $U$. First let the target be the distribution of the first $H$ bits of a computable stationary binary process $\mu$. For each history of at most $n$ bits, take the length of its shortest successful prompt. Write $R^\delta_{U,\mu}(n,H)$ for the largest of these lengths.   We prove matching upper and lower bounds. For $0<\delta<1/2$, all sufficiently large $n$ and every $1\le H\le n$ with $n/H\ge\log_2(H+4)$, $R^\delta_{U,\mu}(n,H)=\Theta_{U,\mu,\delta}(H\log_2(2+n/H))$.   Now fix $H\ge1$ and any target distribution on $H$-bit strings, even a noncomputable one. Let $q_*$ be the probability of a least likely string. A prompt selection function assigns a finite prompt to each finite his
    
[^114]: DJSCC-DiVeQ：面向星座约束语义图像传输的可微分硬量化

    DJSCC-DiVeQ: Differentiable Hard Quantization for Constellation-Constrained Semantic Image Transmission

    [https://arxiv.org/abs/2612.26169](https://arxiv.org/abs/2612.26169)

    该论文提出DJSCC-DiVeQ方法，通过误差方向分离的可微分矢量量化来重参数化硬星座判决，使梯度经由量化误差幅值回传，在保证推理时输出精确标准星座点的同时实现端到端训练的星座约束语义图像传输。

    

    数字收发机需要深度联合信源信道编码通过硬判决将其连续输出映射到标准星座点上。这种最近邻判决是分段常数函数：其梯度几乎处处为零，导致损失梯度无法传递到编码器。现有方法采用代理梯度、采样或可学习星座，会造成梯度不匹配、训练-推理不匹配或非标准星座等问题。我们提出DJSCC-DiVeQ，通过可微分矢量量化（DiVeQ）对硬判决进行重参数化：其输出为输入加上量化误差，其中误差方向被分离（detach），因此梯度通过误差的幅值流动。该量化器在推理时输出精确的星座点，仅在训练时对误差方向施加扰动。我们推导了闭式形式的期望代理雅可比矩阵，并在训练好的模型上进行了验证。在零扰动方差下，它消除了……（摘要在此处截断）

    arXiv:2612.26169v1 Announce Type: cross  Abstract: Digital transceivers require deep joint source-channel coding (DeepJSCC) to map its continuous output onto standard constellation points by a hard decision. This nearest-neighbor decision is piecewise constant: its gradient vanishes almost everywhere, so the loss gradient cannot reach the encoder. Existing methods use surrogate gradients, sampling, or learned constellations, incurring gradient mismatch, training-inference mismatch, or nonstandard constellations. We propose DJSCC-DiVeQ, which reparameterizes the hard decision via differentiable vector quantization (DiVeQ): its output is the input plus the quantization error, whose direction is detached, so gradients flow through its magnitude. The quantizer outputs exact constellation points at inference and perturbs only the error direction during training. We derive a closed-form expected surrogate Jacobian and verify it on trained models. At zero perturbation variance, it removes the
    
[^115]: TickSSM 3：基于融合连续时间扫描的嵌套多时间尺度订单流预测

    TickSSM 3: Nested Multi-Horizon Order-Flow Forecasting with Fused Continuous-Time Scans

    [https://arxiv.org/abs/2612.26164](https://arxiv.org/abs/2612.26164)

    TickSSM 3 通过融合 Triton 零阶保持扫描和单一嵌套多时间尺度决策头，可在 5 秒到 15 分钟的多个时间尺度上同时输出波动率、成交笔数、收益率、订单流不平衡和跳跃概率的单调预测，并在 BTC/ETH 迁移测试中以零样本方式取得领先表现。

    

    连续时间状态空间模型（如 TickSSM v2）能够以每笔 O(1) 的推理代价从原始异步交易流中学习紧凑表示，但仍需为每个预测时间尺度单独配置下游探测器。TickSSM 3 是一个拥有 354 万参数的连续时间订单流模型（宽度 216，六个选择性层，192 KB 恒定流式状态）。它引入了一个 16 维因果微观结构流并配合融合的 Triton 零阶保持扫描，一个锚定的嵌套决策头，可对从 5 秒到 15 分钟的已实现波动率、成交笔数、收益率、订单流不平衡以及跳跃概率输出单调预测，此外还有一个会话局部适配器，仅在每个时间尺度结束后才进行校准。在间隔五天、互不重叠的 BTC/ETH 跨市场迁移测试中，零样本决策头在 15 秒、60 秒、5 分钟和 15 分钟的订单流不平衡任务上领先，并在若干收益率、成交笔数和跳跃预测目标上表现优异。在相同的 2025 年 1 月 8 日至 10 日……（原文摘要在此处截断）

    arXiv:2612.26164v1 Announce Type: cross  Abstract: Continuous-time state-space models such as TickSSM v2 learn compact representations from raw asynchronous trade streams with O(1) per-tick inference, but still need a separate downstream probe for each horizon. TickSSM 3 is a 3.54M-parameter continuous-time order-flow model (width 216, six selective layers, 192 KB constant streaming state). It adds a 16-dimensional causal microstructure stream with a fused Triton zero-order-hold scan, one anchored nested decision head that emits monotone forecasts of realized volatility, trade count, return, order-flow imbalance, and jump probability from 5 seconds to 15 minutes, and a session-local adapter that calibrates only after each horizon has elapsed. On a five-day-gap non-overlapping BTC/ETH transfer test, the zero-shot head leads on order-flow imbalance at 15 seconds, 60 seconds, 5 minutes, and 15 minutes, and on several return, trade-count, and jump targets. Under the same January 8-10, 2025
    
[^116]: DiffuSchEd：基于仅编码器扩散模型的隐空间作业车间调度方法

    DiffuSchEd: Encoder-only Diffusion for Job Shop Scheduling in Latent Solution Space

    [https://arxiv.org/abs/2612.26156](https://arxiv.org/abs/2612.26156)

    提出DiffuSchEd，一种用于作业车间调度问题的仅编码器扩散模型，在潜在解空间中直接预测完整的解表示，突破了传统调度方法逐步决策与环境交互交织的局限，实现对完整解的高效精炼。

    

    作业车间调度问题（JSSP）是一个经典的组合优化任务，其特点是工序先后顺序约束与机器容量约束高度耦合。尽管近年来基于学习的调度方法遵循顺序构建或迭代改进两种范式，但它们通常采用仅解码器或编码器-解码器框架实现，将逐步的神经决策与调度环境交互交织在一起，从而限制了对完整解的高效精细化。在本文中，我们通过提出面向JSSP的DiffuSchEd来解决这一局限。我们形式化了其底层的仅编码器学习流程，该流程在潜在解空间中预测完整的解表示，并通过解码将其映射到可行解空间。我们利用析取图中的工序关系来实例化该框架，并围绕该表示联合设计了三个相互依赖的组件（解编……

    arXiv:2612.26156v1 Announce Type: cross  Abstract: The Job Shop Scheduling Problem (JSSP) is a classical combinatorial optimization task characterized by heavily coupled precedence and machine capacity constraints. While recent learning-based methods in scheduling follow either sequential construction or iterative improvement paradigms, they are typically implemented with decoder-only or encoder-decoder frameworks that interleave step-wise neural decisions with scheduling environment interactions, limiting efficient refinement of complete solutions. In this paper, we address this limitation by proposing DiffuSchEd for JSSP. We formalize its underlying encoder-only learning pipeline, which predicts complete solution representations in a latent solution space and maps them to feasible solution space through decoding. We instantiate this framework using the operation relations of a disjunctive graph and jointly design three interdependent components around this representation (solution en
    
[^117]: 光锥蒙特卡洛：Metropolis链中消息传递网络的精确批量增量推理

    Light-Cone Monte Carlo: Exact Batched Incremental Inference of Message-Passing Networks inside Metropolis Chains

    [https://arxiv.org/abs/2612.26150](https://arxiv.org/abs/2612.26150)

    提出光锥蒙特卡洛方法，通过并行评估局部编辑并缓存中间特征，在保证与完整前向传播完全一致的精度下，将Metropolis链中图神经网络增量推理的时间降低3.2-8.8倍。

    

    将图神经网络与Metropolis采样结合时，需要进行大量的能量评估，而每次评估都可能改变下一次评估的输入。我们提出了光锥蒙特卡洛（Light-Cone Monte Carlo）方法，该方法能够并行评估局部编辑，并在接受与拒绝操作之间保留中间特征。对于一个在固定图上进行一跳更新的L层网络，我们证明了相距超过2L跳的编辑可以共享缓存快照。提交任何被接受的编辑子集后，恢复的缓存特征与全新前向传播的结果完全一致；而池化摘要的非线性读出只需接受测试按顺序执行即可。在七种原子间势的测试中，双精度能量差异与完整评估结果一致，误差在3×10⁻⁹ eV以内。在一个包含128,000个原子的合金上，缓存中间特征使稳态下每次试验的时间相比优化的局部重计算降低了3.2-8.8倍，且该加速在双精度和混合精度下对四种势均成立。

    arXiv:2612.26150v1 Announce Type: new  Abstract: Metropolis sampling with a graph neural network requires many energy evaluations, each of which may change the inputs to the next. We introduce Light-Cone Monte Carlo, a method that evaluates local edits in parallel and retains intermediate features across acceptances and rejections. For an L-layer network with one-hop updates on a fixed graph, we prove that edits more than 2L hops apart can share a cache snapshot. Committing any accepted subset restores the exact cached features of a fresh forward pass, and a nonlinear readout of a pooled summary requires only the acceptance tests to run in order. Across seven interatomic potentials, double-precision energy differences agree with full evaluation to within 3x10^-9 eV. On a 128,000-atom alloy, caching intermediate features reduces steady-state time per trial by 3.2-8.8x over optimised local recomputation across four potentials in both double and mixed precision.
    
[^118]: 哪些场需要求解？神经算子置信度分数的审计

    Which Fields Need a Solve? Auditing Confidence Scores for Neural Operators

    [https://arxiv.org/abs/2612.26149](https://arxiv.org/abs/2612.26149)

    该论文审计了神经算子预测的置信度分数验证策略，发现不同策略的表现会在不同任务间出现显著反转，而训练用于预测可恢复误差的策略明显优于残差筛选和随机选择，并提供了案例级分数和重放代码供评估。

    

    哪些神经算子的预测应该由求解器进行检查？我们在固定预测上比较了不同的验证策略。我们选取了两种在压力风险上相似但流量误差不同的策略。在20,000个新的Darcy场上，这两种策略交换了45.6%的求解器名额，留下的平均流量误差分别为2.62%和2.77%。在20%的配额下，方程缺陷指标在所有四个任务中平均恢复了最多的场误差，但在四个物理观测量中仅在一个上领先。在64³相场上，将密集协方差通过自由能传播，在同样100次检查下，将恢复的自由能损失份额从13.17%提升到25.55%。部分求解引入了第二次反转：在平均每次到达成本为2毫秒的介电散射重放中，残差筛选仅恢复了1.37%的场损失，低于随机选择的4.32%；而一个训练用于预测可恢复误差的策略达到了9.36%。我们提供了案例级别的分数和重放代码来评估这些选择。

    arXiv:2612.26149v1 Announce Type: new  Abstract: Which neural operator predictions should a solver check? We compare verification policies on fixed predictions. We select two policies for similar pressure risk and different discharge errors. On 20,000 new Darcy fields they exchange 45.6% of their solver slots and leave mean discharge errors of 2.62% and 2.77%. At a 20% quota, equation defects recover the most field error on average in all four tasks, yet lead on only one of four physical observables. On 64^3 phase fields, propagating a dense covariance through free energy raises the share of free-energy loss recovered from 13.17% to 25.55% at the same 100 checks. Partial solves introduce a second reversal. In a dielectric scattering replay at a mean cost of 2 ms per arrival, residual screening recovers 1.37% of field loss, below random selection at 4.32%. A policy trained to predict recoverable error reaches 9.36%. We provide case-level scores and replay code to evaluate these choices 
    
[^119]: CAMERA：覆盖率感知的多模态企业风险评估

    CAMERA: Coverage-Aware Multimodal Enterprise Risk Assessment

    [https://arxiv.org/abs/2612.26148](https://arxiv.org/abs/2612.26148)

    提出CAMERA框架，通过在预训练视觉-语言模型中嵌入图结构低秩适配器，联合推理财务记录、新闻、图像和企业关系数据，解决了企业视觉证据覆盖稀疏不均与风险标签稀缺两大瓶颈，实现覆盖率感知的多模态企业风险评估。

    

    财务报表可能滞后于经营状况的变化，而新闻报道又可能遗漏与企业风险相关的细节。公开可获取的视觉证据，例如生产设施和仓库的照片，能够揭示披露文件中未提及的实际经营状况。然而，其应用受到两个结构性瓶颈的制约：视觉覆盖在企业之间非常稀疏且不均衡，同时稀缺的风险标签使得无法从头训练多模态语义模型。我们通过覆盖率感知的多模态企业风险评估框架（CAMERA）来应对这两个挑战。该框架在预训练视觉-语言模型（VLM）内部嵌入图结构低秩适配器，以对财务记录、新闻、图像以及有向企业关系进行联合推理。基于对美国企业档案的实证审计，CAMERA 在共享低维空间中引入了三个针对性算子：（i）选择性交叉……（原文摘要在此处截断）

    arXiv:2612.26148v1 Announce Type: new  Abstract: Financial statements can lag behind changes in operating conditions, while news coverage may omit details relevant to corporate risk. Publicly available visual evidence, such as photographs of production facilities and warehouses, can expose physical operating conditions omitted from disclosures. Yet its practical use is constrained by two structural bottlenecks: visual coverage is very sparse and uneven across firms, and scarce risk labels preclude training multimodal semantics from scratch. We address both challenges with Coverage-Aware Multimodal Enterprise Risk Assessment (CAMERA), a framework that embeds a graph-structured low-rank adapter inside a pretrained vision-language model (VLM) to jointly reason over financial records, news, images, and directed corporate relationships. Grounded in an empirical audit of U.S. corporate archives, CAMERA introduces three targeted operators in a shared low-dimensional space: (i) selective cross
    
[^120]: TideCache：面向扩散语言模型中插入-删除编辑的无训练KV缓存

    TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models

    [https://arxiv.org/abs/2612.26137](https://arxiv.org/abs/2612.26137)

    提出了首个无需训练的KV缓存架构TideCache，专门解决可变长度扩散语言模型在插入-删除编辑过程中因标记绝对位置偏移导致旋转相位失效的问题，从而在动态编辑场景下加速推理并保持准确率。

    

    扩散语言模型为文本生成提供了一种具有竞争力的非自回归方法，但其迭代去噪过程计算成本高昂，这促使近期研究通过在去噪步骤间复用键值状态来加速推理。虽然标准KV缓存对静态序列效果良好，但对于日益增多的一类在生成过程中动态插入和删除标记的可变长度扩散语言模型却失效了。我们观察到，由于任何序列中间的编辑都会改变先前缓存标记的绝对位置，由此导致的旋转相位失效会显著干扰下游预测并严重降低准确率。为解决这一限制，我们提出了TideCache，这是首个专门为可变长度扩散语言模型中的插入-删除编辑设计的无需训练的KV缓存架构。TideCache消除了由长度修改引入的缓存失效的两大主要来源……

    arXiv:2612.26137v1 Announce Type: cross  Abstract: Diffusion language models (DLMs) offer a competitive non-autoregressive approach to text generation, but their iterative denoising process is computationally expensive, prompting recent studies to accelerate inference by reusing key-value states across denoising steps. While standard KV caching works well for static sequences, it fails for a growing class of variable-length DLMs that dynamically insert and delete tokens during generation. We observe that because any mid-sequence edit shifts the absolute positions of previously cached tokens, the resulting invalidation of their rotary phase significantly disrupts downstream predictions and severely degrades accuracy. To address this limitation, we propose TideCache, the first training-free KV caching architecture specifically designed for insertion-deletion editing in variable-length DLMs. TideCache eliminates the two primary sources of cache staleness introduced by length modifications
    
[^121]: 普通SGD的分布无关学习在固定特征下可能需要超多项式维度

    Distribution-free learning by ordinary SGD can require superpolynomial dimension in fixed features

    [https://arxiv.org/abs/2612.26136](https://arxiv.org/abs/2612.26136)

    本文构造了可由普通单样本SGD在任意输入分布下学习的布尔假设类，但其精确表示需要超过ST任何多项式的固定特征维度，证明SGD的分布无关学习能力可突破固定特征线性表示的代数维度下界。

    

    我们构造了一列布尔假设类，它们可以在任意输入分布下，通过使用单样本逻辑斯蒂SGD的、采用独立高斯初始化的全连接无偏置ReLU网络进行学习。所有权重以同一个固定学习率同时更新，且网络架构和超参数均独立于目标函数与输入分布。取训练后半段网络平均得分的符号，可使期望分类误差在所有目标与分布上一致地趋于零。对于这些假设类，精确维度复杂度（即能让每个目标被线性分类器精确表示的共享特征映射的最小维度）超过ST的任何固定多项式，其中S为参数数量，T为SGD更新次数。该学习器在输入维度上使用准多项式的参数-步数预算，且这种分离性在固定（维数下）即已成立。（注：原文摘要在此处截断。）

    arXiv:2612.26136v1 Announce Type: new  Abstract: We construct a sequence of Boolean hypothesis classes that are learnable under every input distribution by fully connected, bias-free ReLU networks with independent Gaussian initialization, using single-example logistic SGD. All weights are updated simultaneously at one fixed learning rate, with architecture and hyperparameters independent of the target and the input distribution. Taking the sign of the average network score over the second half of training yields expected classification error tending to zero uniformly over targets and distributions. For these classes, exact dimension complexity (the minimum dimension of a shared feature map in which every target is represented exactly by a linear classifier) exceeds every fixed polynomial in $ST$, where $S$ is the parameter count and $T$ is the number of SGD updates. The learner uses a quasipolynomial parameter-step budget in the input dimension, and the separation already holds at fixe
    
[^122]: 为什么大语言模型路由很困难

    Why LLM Routing Is Hard

    [https://arxiv.org/abs/2612.26120](https://arxiv.org/abs/2612.26120)

    该论文揭示了基于统计噪声的大语言模型路由的三大障碍——表观专业化、可识别专业化和自适应评估，指出朴素路由收益估计会被评估噪声夸大，并提出噪声校正的专业化度量与最小化路由遗憾的评估资源分配方案。

    

    在大语言模型之间学习路由看似简单：评估它们的能力、识别它们各自的优势，然后训练一个路由器。我们通过在 SWE-bench Verified、Terminal-Bench 2.0 和 SuperGPQA 上的重复评估，研究了三个统计障碍。表观专业化：两个完全相同的模型（成功率均为50%），在每个模型和任务上独立评估十次，尽管并不存在真正的路由优势，却会表现出 8.81 个百分点的预期表观路由收益。我们引入了噪声校正的专业化度量。在代码基准测试上，这些估计更接近新鲜评估所得的估计，且经独立评分的收益远小于朴素估计所暗示的数值。可识别的专业化：在有限的评估预算下，增加模型数量反而可能损害路由效果，而且最困难的比较往往是最不重要的。我们推导出了优先最小化路由遗憾的评估资源分配方案。自适应……

    arXiv:2612.26120v1 Announce Type: new  Abstract: Learning to route between language models seems straightforward: evaluate their capabilities, identify their strengths, and train a router. We study three statistical barriers through repeated evaluations on SWE-bench Verified, Terminal-Bench 2.0 and SuperGPQA.   Apparent specialization. Two identical models with a 50% success probability, evaluated independently ten times per model and task, exhibit 8.81 percentage points of expected apparent routing gain despite having no genuine routing advantage. We introduce noise-corrected specialization measures. On coding benchmarks, these estimates are closer to fresh estimates, and independently scored gains are much smaller than naive estimates suggest.   Identifiable specialization. Adding models can hurt routing under a finite evaluation budget, and the hardest comparisons are often the least consequential. We derive evaluation allocations that prioritize minimizing routing regret. Adaptive 
    
[^123]: 闭环：面向离线偏好强化学习的训练感知主动偏好查询

    Closing the Loop: Training-Aware Active Preference Querying for Offline Preference-Based RL

    [https://arxiv.org/abs/2612.26113](https://arxiv.org/abs/2612.26113)

    该论文提出训练感知的主动偏好查询方法（APQ），将离线偏好强化学习建模为闭环学习过程，通过把固定查询预算分配到多轮并根据策略训练的动态需求自适应地进行偏好查询，从而突破静态偏好集合的覆盖局限并提升策略性能。

    

    离线偏好强化学习（PbRL）从离线数据集和有限的偏好标注中学习奖励函数，从而避免了手动设计奖励和额外的环境交互。现有的离线PbRL方法通常将偏好查询与策略优化解耦，专注于在给定固定偏好数据集的情况下进行奖励建模和离线策略学习。然而，偏好集合的覆盖范围从根本上限制了可实现的策略性能，而静态的偏好集合可能无法匹配所学习策略不断变化的监督需求。为了应对这两个挑战，我们引入主动学习的视角，将离线PbRL表述为一个闭环学习过程，并提出了训练感知的主动偏好查询方法（APQ）。APQ将固定的查询预算分配到多个轮次中，使偏好查询能够适应策略训练不断变化的需求。在每一轮中，APQ会……（原文摘要在此处截断）

    arXiv:2612.26113v1 Announce Type: cross  Abstract: Offline preference-based reinforcement learning (PbRL) learns reward functions from offline datasets and limited preference annotations, avoiding manual reward design and additional environment interaction. Existing offline PbRL methods typically decouple preference querying from policy optimization, focusing on reward modeling and offline policy learning given a fixed preference dataset. However, the coverage of the preference set fundamentally constrains the attainable policy performance, while a static set may fail to match the evolving supervision needs of the learned policy. To address these two challenges, we introduce an active learning perspective that formulates offline PbRL as a closed-loop learning process and propose Training-Aware Active Preference Querying (APQ). APQ distributes a fixed query budget across multiple rounds, allowing preference querying to adapt to the changing needs of policy training. At each round, APQ s
    
[^124]: 方向分层蒸馏：在策略蒸馏中的方向性监督与梯度集中

    Direction-Stratified Distillation: Directional Supervision and Gradient Concentration in On-Policy Distillation

    [https://arxiv.org/abs/2612.26111](https://arxiv.org/abs/2612.26111)

    提出方向分层蒸馏（DSD）：按纠正信号的正负符号对词元分层、在各分区内独立排序并保留等比例的正负纠正，从而消除在策略蒸馏中基于绝对纠正幅度的全局排序所导致的正负纠正贡献失衡，实现更均衡的方向性监督与梯度集中。

    

    在策略蒸馏在学生模型生成的回答上提供密集的词元级教师反馈。由于这种监督的效用在词元之间各不相同，近期研究已不再局限于全词元更新，而是转向有选择地监督富含信息的位置。然而，如何有效选择这些位置仍是一个悬而未决的问题。我们观察到，主要依据绝对纠正幅度进行全局排序的选择策略存在固有的方向性不平衡：由于教师与学生模型对数概率差异分布的不对称性，全局排序会不成比例地偏向负向纠正而非正向纠正，从而改变二者对训练目标的相对贡献。为解决这一问题，我们提出方向分层蒸馏，该方法按词元纠正信号的符号对其进行分区，并在每个分区内独立进行排序。通过在每个分区内保留相同比例的……

    arXiv:2612.26111v1 Announce Type: new  Abstract: On-policy distillation (OPD) provides dense token-level teacher feedback on student-generated responses. Since the utility of this supervision varies across tokens, recent work has moved beyond full-token updates toward selectively supervising informative positions. However, effectively selecting these positions remains an open question. We observe that selection strategies based primarily on global ranking by absolute correction magnitude suffer from an inherent directional imbalance. Owing to the asymmetric distribution of teacher--student log-probability differences, global ranking disproportionately favors negative corrections over positive ones, thereby altering their relative contributions to the training objective. To address this, we propose Direction-Stratified Distillation (DSD), which partitions tokens by the sign of their correction signals and ranks them independently within each partition. By retaining an equal fraction of 
    
[^125]: 当错误的草稿残留时：面向数学推理的马尔可夫一致性策略优化

    When a Wrong Draft Lingers: Markov-Consistent Policy Optimization for Math Reasoning

    [https://arxiv.org/abs/2612.26098](https://arxiv.org/abs/2612.26098)

    提出马尔可夫一致性策略优化（MPO），通过重放成功续写并训练策略在去除错误草稿后匹配预测，将同题错误草稿对数学推理准确率的干扰差距从20.63个百分点降至8.33个百分点。

    

    模型接收到一道数学题、一个被放弃的尝试，以及一个可以据此完成解答的工作状态。被放弃的尝试还会带来多大影响？我们将同一问题上的错误尝试与另一问题上等长的尝试进行对比。在63道MATH开发题目上，一个经GRPO训练的Qwen3-4B求解器在把无关尝试替换为同题错误时会损失20.63个准确率百分点。我们提出马尔可夫一致性策略优化。该方法将一次成功的续写重放两次，并训练暴露于错误的策略，使其预测与去除草稿后的预测相匹配。在相同的生成预算下，MPO将这一差距缩小至8.33个百分点，主要手段是提高在同题错误存在时的准确率。在第二个开发面板上，变化方向一致，但区间包含零。在公开的Minerva题目上，无论有无草稿，准确率均有所提升，但差距反而扩大。这些结果区分……

    arXiv:2612.26098v1 Announce Type: new  Abstract: A model receives a math problem, a discarded attempt, and a working state from which it can finish the solution. How much does the discarded attempt still matter? We compare an incorrect attempt on the same problem with an equally long attempt on another problem. On 63 MATH development questions, a GRPO-trained Qwen3-4B solver loses 20.63 accuracy points when the unrelated attempt is replaced by the same-problem error. We introduce Markov-Consistent Policy Optimization (MPO). It replays a successful continuation twice and trains the policy exposed to the error to match its predictions with the draft removed. At equal generation budgets, MPO reduces this difference to 8.33 points, primarily by improving accuracy with same-problem errors. On a second development panel the direction agrees, with an interval that includes zero. On public Minerva problems, accuracy improves with and without the draft, yet the gap grows. These results distingu
    
[^126]: 更好的选择，更差的识别？N-Best ASR蒸馏中相对与绝对监督的联合方法

    Better Selection, Worse Recognition? Joint Relative and Absolute Supervision for N-Best ASR Distillation

    [https://arxiv.org/abs/2612.26096](https://arxiv.org/abs/2612.26096)

    提出将相对监督（列表级KL蒸馏）与绝对监督（目标似然损失）联合应用于N-Best ASR蒸馏，解决了学生模型“会选不会写”、自由解码时严重删减输出的问题，将严重删除事件从近2000次降至十余次，同时保留蒸馏在所有测试集上带来的错误率下降收益。

    

    变换器（transducer）模型能够从N-best列表中选出正确的转录文本，却在自由解码时遗漏其中大部分内容。在1,299条诊断语句上，逐列表的Kullback–Leibler（KL）蒸馏提升了选择能力，但使自由解码的字符错误率从6.16%升至8.60%。两个以不同随机种子训练的KL模型在25个共同失败案例上产生了彼此不同的短输出，且各自都更偏好对方的输出，而非通过融合教师与生成器分数所选出的目标。目标似然损失扭转了这些偏好。在五个测试集上的两次运行中，KL基线共出现1,995次严重删除事件，仅使用目标损失时为23次，两者结合时为16次。排除严重案例后，在两次运行的所有测试集上保留KL蒸馏均能降低错误率。对于第二个学生模型，列表oracle总体上优于仅用ASR解码，但在259条会议语句中的58条上表现不佳，而这58条语句恰好占了联合训练下114个净新增错误中的99个。

    arXiv:2612.26096v1 Announce Type: cross  Abstract: A transducer can select the correct transcript from an N-best list yet omit most of it in free decoding. On 1,299 diagnostic utterances, listwise Kullback--Leibler (KL) distillation improved selection but raised free-decoding character error rate from 6.16% to 8.60%. Two KL models trained with different seeds produced distinct short outputs on 25 shared failures. Each preferred the other's output to the target chosen by fusing teacher and generator scores. A target likelihood loss reversed these preferences. In two runs on five sets, we counted 1,995 severe deletion events with our KL baseline, 23 with the target loss alone, and 16 with both. With severe cases excluded, retaining KL reduced errors on every set in both runs. For a second student, the list oracle beat ASR-only decoding overall but fell short on 58 of 259 meeting utterances. Those 58 accounted for 99 of the 114 net additional errors under joint training. We recommend chec
    
[^127]: EvoDP：面向分离式大语言模型服务的容量与前缀感知解码秩调度

    EvoDP: Capacity- and Prefix-Aware Decode Rank Scheduling for Disaggregated LLM Serving

    [https://arxiv.org/abs/2612.26085](https://arxiv.org/abs/2612.26085)

    EvoDP是一种面向分离式LLM服务的实例内解码秩调度器，通过控制器端的容量感知准入门控、基于局部性与多资源负载的偏好秩评分以及带队首保护的跨秩溢出协调，同时兼顾了前缀复用、容量安全与多秩负载均衡，最终将逻辑KV流量降低45.6%、4秒TTFT有效吞吐量提升3.9%。

    

    在预填充/解码（P/D）分离式大语言模型服务中，数据并行注意力（DPA）将解码实例划分为多个秩（rank），每个秩管理一个独立且容量有限的键值（KV）缓存。贪婪的前缀亲和策略会耗尽热门秩上的内存，并将请求困在本地分配队列中；而仅基于负载的均衡策略则会牺牲已缓存的前缀并重新传输KV状态。我们提出了EvoDP，一种实例内的解码秩调度器，能够实现容量安全的准入控制、高前缀复用率以及均衡的多秩执行。EvoDP在控制器端根据异步工作节点的容量对准入进行门控，根据局部性和多资源工作负载对有界的偏好秩进行评分，并通过针对性的队首保护来协调跨秩溢出。我们在GLM-5.3上对EvoDP进行了评估，部署涵盖三个预填充节点和两个解码节点（共40块H200 GPU）。在生产轨迹回放测试中，EvoDP将逻辑KV流量降低了45.6%，并使4秒TTFT有效吞吐量相比基线提升了3.9%。

    arXiv:2612.26085v1 Announce Type: cross  Abstract: In prefill/decode (P/D) disaggregated LLM serving, data-parallel attention (DPA) partitions a decode instance into multiple ranks, each managing an independent, finite key-value (KV) cache. Greedy prefix affinity can exhaust memory on popular ranks and trap requests in local allocation queues, while load-only balancing sacrifices cached prefixes and re-transfers KV state. We present EvoDP, an intra-instance decode rank scheduler that delivers capacity-safe admission, high prefix reuse, and balanced multi-rank execution. EvoDP gates admission at the controller against asynchronous worker capacity, scores bounded preferred ranks by locality and multi-resource workload, and coordinates cross-rank spill with targeted queue-head protection. We evaluate EvoDP on GLM-5.3 across three prefill nodes and two decode nodes (40 H200 GPUs). On production trace replay, EvoDP cuts logical KV traffic by 45.6% and raises 4 s TTFT goodput by 3.9% over to
    
[^128]: 超越稳定性：无限深度Transformer中注意力到MLP的交互作用

    Beyond Stability: Attention-to-MLP Interaction in Infinite-Depth Transformers

    [https://arxiv.org/abs/2612.26055](https://arxiv.org/abs/2612.26055)

    该论文揭示了用于稳定残差的深度缩放会使Transformer中注意力到MLP的交互随深度消失，并通过联合控制表示矩与权重复用响应，提出了使交互系数在无限深度下保持一阶量的充分稳定性条件。

    

    标准的Transformer块会将注意力输出传递给MLP。然而，我们发现用于稳定残差累积的深度缩放会使这种交互作用随深度增加而消失，即使架构在计算上仍保持顺序性。我们在Depth-μP和CompleteP残差缩放方案下，从初始化和训练过程（一次梯度下降更新）两方面研究了这一效应。通过联合控制表示矩和权重复用响应，我们识别出充分的稳定性条件，在这些条件下交互系数可以保持为一阶量（order one）且独立于残差缩放。因此，随着深度增加，累积的交互作用可以保持为一阶量。相比之下，在标准的绑定选择下，累积交互作用会以Depth-μP的 $O(L^{-1/2})$ 和CompleteP的 $O(L^{-1})$ 速率衰减，其中 $L$ 为模型深度。与分析一致，实验结果支持所预测的深度变化趋势。

    arXiv:2612.26055v1 Announce Type: new  Abstract: Standard Transformer blocks pass the attention output to the MLP. However, we find that the depth scaling used to stabilize residual accumulation can make this interaction vanish as depth increases, even though the architecture remains computationally sequential. We study this effect under Depth-$\mu$P and CompleteP residual scalings at initialization and during training (one gradient-descent update). By jointly controlling representation moments and weight-reuse responses, we identify sufficient stability conditions under which the interaction coefficient can remain order one independently of residual scaling. As a result, the accumulated interaction can remain order one as depth increases. By contrast, under the standard tied choice, the accumulated interaction decays as $O(L^{-1/2})$ for Depth-$\mu$P and $O(L^{-1})$ for CompleteP, where $L$ is the model depth. Consistent with this analysis, experiments support the predicted depth tren
    
[^129]: EviForensics：法证推理器真的会检查图像吗？基于证据的检测、定位与解释

    EviForensics: Do Forensic Reasoners Check the Image? Evidence-Grounded Detection, Localization, and Explanation

    [https://arxiv.org/abs/2612.26038](https://arxiv.org/abs/2612.26038)

    该论文提出可审计的EviForensics“检测器+推理器”流水线及成对反事实证据操控协议，揭示了法证视觉语言模型默认并不真正查看图像而盲目依赖外部证据，并通过折外冲突监督将证据完全交换下的准确率从10.7%大幅提升至82.2%。

    

    法证视觉语言模型（VLM）通常以干净数据上的准确率和流畅的报告来评判，然而这两者都无法揭示模型是否真的检查了图像，还是仅仅复述了交给它的证据。我们提出了EviForensics，一个可审计的“检测器+推理器”流水线，并配套一个成对反事实协议（845张基础图像、7,367个变体），该协议在保持图像和标签不变的同时改变分数、空间证据或文本建议。该协议表明，基于证据条件的推理器默认并不检查图像：仅让打印的分数与图像矛盾，我们的Qwen2.5-VL推理器准确率就从89.3%骤降至12.7%，而将图像置灰却几乎不受影响（仍为89.2%），一句误导性文本会使通用VLM损失19至50个百分点。折外（out-of-fold）冲突监督降低了这种对外部证据的依赖，将在证据完全交换情形下的准确率从10.7%提升至82.2%（在留出的CASIA v1数据集上从20.5%提升至75.6%）；此时图像置灰会造成19.3个百分点的损失，表明模型开始真正依赖图像证据。

    arXiv:2612.26038v1 Announce Type: cross  Abstract: Forensic vision-language models (VLMs) are judged by clean accuracy and fluent reports, yet neither reveals whether a model actually inspected the image or simply repeated the evidence it was handed. We introduce EviForensics, an auditable detector-plus-reasoner pipeline, together with a paired counterfactual protocol (845 base images, 7,367 variants) that fixes the image and label while altering scores, spatial evidence, or textual advice. The protocol shows that an evidence-conditioned reasoner does not check the image by default: contradicting only the printed score drops our Qwen2.5-VL reasoner from 89.3% to 12.7%, whereas graying out the image leaves it at 89.2%, and a single misleading sentence costs general-purpose VLMs 19-50 points. Out-of-fold conflict supervision reduces this reliance, raising accuracy under fully swapped evidence from 10.7% to 82.2% (20.5% to 75.6% on held-out CASIA v1); graying the image now costs 19.3 poin
    
[^130]: 在显式图块级对应之前：跨视角装配状态匹配中聚合方式的受控审计

    Before Explicit Patch-Level Correspondence: A Controlled Audit of Aggregation in Cross-View Assembly-State Matching

    [https://arxiv.org/abs/2612.26035](https://arxiv.org/abs/2612.26035)

    研究发现冻结视觉编码器的表示中已包含跨视角装配状态匹配所需的判别信息，仅需在全局特征上添加帧质心相似性统计（无需显式图块级对应），即可将DINOv2-L的准确率从58.29%提升至64.57%，接近原始图块组合的66.86%，表明瓶颈在于全局描述子的聚合方式而非表示本身。

    

    当不同视角在房间、视点、操作者或外观上存在差异，而决策又取决于微小的装配状态变化时，冻结的视觉编码器可能会表现不佳。此时的问题是：判别性证据究竟是确实不存在于冻结表示中，还是全局视频片段描述子未能利用它？在IKEA-Bench D1数据集上，我们在固定的冻结图像编码器协议和产品不相交的评估设置下，比较了全局片段描述子、基于图块的帧相似性统计、原始图块组合以及PartMetric。帧质心变体在相同的全局特征基础上，增加了空间平均图块描述子之间的相似性，而无需显式的图块分配。在使用冻结的DINOv2-L时，全局片段分类器达到58.29%的D1准确率；使用相同全局特征加上帧质心相似性统计量的单独拟合分类器达到64.57%，而原始图块组合则达到66.86%。因此，添加帧相似性统计量可以恢复……

    arXiv:2612.26035v1 Announce Type: cross  Abstract: Frozen visual encoders can struggle when views differ in room, viewpoint, actor, or appearance, while the decision hinges on a small assembly-state change. Is the discriminative evidence absent from the frozen representation, or does the clip-global descriptor fail to exploit it? On IKEA-Bench D1, we compare clip-global descriptors, patch-derived frame-similarity statistics, a raw-patch composite, and PartMetric under a fixed frozen-image-encoder protocol with product-disjoint evaluation. The frame-centroid variant adds similarities between spatially averaged patch descriptors to the same global features, without explicit patch assignment. With DINOv2-L frozen, the clip-global classifier reaches 58.29% D1 accuracy. A separately fitted classifier given the same global features plus frame-centroid similarity statistics reaches 64.57%, compared with 66.86% for the raw-patch composite. Thus, adding frame-similarity statistics recovers the 
    
[^131]: BlinkAgent：重新思考设备端 VLM 推理以实现低延迟移动 GUI 智能体

    BlinkAgent: Rethinking On-Device VLM Inference for Low-Latency Mobile GUI Agents

    [https://arxiv.org/abs/2612.26032](https://arxiv.org/abs/2612.26032)

    BlinkAgent 通过利用无障碍树进行 UI 感知的视觉 token 压缩，并结合单次 prefill 的直接动作预测来重构设备端 VLM 推理流水线，在不损失准确率的前提下大幅降低移动 GUI 智能体的推理延迟。

    

    设备端移动 GUI 智能体有望代替用户操作智能手机应用，同时避免云端托管模型在隐私、成本和可用性方面的顾虑。然而，如今基于小型视觉语言模型（VLM）构建的智能体仍然很慢：在一部旗舰智能手机上启用 NPU 加速后，我们测得两步任务需要 26.1–32.5 秒，更复杂的任务最长可达 95.2 秒，其中至少 79.6% 的时间消耗在模型推理上。瓶颈在于 VLM 推理流水线：在每一步中，prefill 阶段需要处理超过一千个视觉 token，而解码阶段则要运行语言模型数十到数百次。我们提出 BlinkAgent，一个完全运行在设备端的智能体，它通过重构推理流水线来降低推理延迟且不损失准确率。BlinkAgent 首先应用 UI 感知的 token 压缩：它利用无障碍树按 UI 元素对视觉 token 进行分组，并仅保留每组中的少量代表 token。随后，它通过单次 prefill 直接预测动作，同时……

    arXiv:2612.26032v1 Announce Type: new  Abstract: On-device mobile GUI agents promise to operate smartphone apps for users without the privacy, cost, and availability concerns of cloud-hosted models. Yet today's agents, built on small vision-language models (VLMs), remain slow: with NPU acceleration on a flagship smartphone, we measure 26.1-32.5 seconds for two-step tasks and up to 95.2 seconds for more complex ones, at least 79.6% of which is model inference. The bottleneck lies in the VLM inference pipeline: at every step, prefill processes over a thousand visual tokens and decoding runs the language model tens to hundreds of times. We present BlinkAgent, a fully on-device agent that restructures the pipeline to cut inference latency without accuracy loss. BlinkAgent first applies UI-aware token reduction: it groups visual tokens by UI element using the accessibility tree and keeps only a few representatives per group. It then predicts actions directly from a single prefill pass while
    
[^132]: 光栅顺序还是随机顺序？让数据来决定

    Raster or Random? Let the Data Decide

    [https://arxiv.org/abs/2612.26031](https://arxiv.org/abs/2612.26031)

    该论文提出一个将生成顺序作为唯一变量的统一框架，证明自回归（固定顺序）与掩码扩散（随机顺序）之间的最优选择由数据本身的依赖结构决定。

    

    自回归（AR）模型与掩码扩散模型之间的选择是生成建模中最关键的设计决策之一，而其核心区别在于生成顺序：自回归模型按固定的顺序生成 token，掩码扩散模型则以随机顺序生成。然而，这一选择目前仍然依靠惯例和反复试错来决定，因为究竟什么因素决定了最佳顺序仍不清楚。在这项工作中，我们证明答案在于数据的依赖结构。我们提出了一个统一框架，使顺序成为唯一的变量：一个共享的因果注意力架构将 token 顺序作为显式输入，保持其他所有因素不变，并将训练顺序与推理顺序解耦。这使得受控比较成为可能，而以往大多数工作同时改变注意力模式、训练目标和解码策略，因而无法做出这样的比较。我们用线性动力系统来补充真实数据的实验……

    arXiv:2612.26031v1 Announce Type: cross  Abstract: The choice between autoregressive (AR) and masked diffusion models is one of the most consequential design decisions in generative modeling, and at its core is a difference in generation order: AR models generate tokens in a fixed sequential order, masked diffusion models in random order. Yet this choice is still made by convention and trial and error, because what determines the best order remains unclear. In this work, we show that the answer lies in the dependency structure of the data. We introduce a unified framework that makes order the only variable: a shared causal-attention architecture takes the token order as an explicit input, holds everything else fixed, and decouples the training order from the inference order. This enables a controlled comparison that most prior work, which varies the attention pattern, training objective, and decoding schedule simultaneously, does not make. We complement real data with linear dynamical 
    
[^133]: 微扫视响应取证：分离探测动力学与连接组布线

    Micro-Saccadic Response Forensics: Separating Probing Dynamics from Connectome Wiring

    [https://arxiv.org/abs/2612.26024](https://arxiv.org/abs/2612.26024)

    该论文借鉴果蝇注视性微动机制，提出通过单像素步长移动图像并用基于果蝇连接组的细胞类型编码器对齐比较特征差异（可证明等价于特征的缩放二阶导数）的取证方法，显著提升了对未见过的篡改操作的检测性能（像素F1从0.199升至0.617）。

    

    果蝇的眼睛从不静止：微小的注视性运动会不断使图像在视网膜上移动，而视叶的神经布线正是为响应这些移动而连接的。我们将同样的原理用作一种取证测量手段。微扫视响应取证（Micro-Saccadic Response Forensics）以精确的单像素步长移动疑似被篡改的图像，使用基于FlyVis连接组构建的65类细胞类型编码器对每个副本进行编码，重新对齐特征并记录它们之间的不一致程度。被编辑区域的响应方式与未编辑区域不同，因为模糊、噪声、重采样和再压缩会改变局部特征曲率；我们证明，对于线性跨步编码器，对齐后的响应是特征的缩放二阶导数。在训练中从未见过的编辑操作上，独立探测相比参数匹配的静态对照将像素F1从0.199提升至0.617（+0.419，95%置信区间[0.357, 0.478]）。果蝇贡献的是探测策略，而非其精确的布线：保持度数的和图……（摘要原文在此处截断）

    arXiv:2612.26024v1 Announce Type: cross  Abstract: Fly eyes are never still: small fixational movements keep shifting the image across the retina, and the optic lobe is wired to respond to these shifts. We use the same principle as a forensic measurement. Micro-Saccadic Response Forensics moves a suspect image by exact one-pixel steps, encodes every copy with a cell-type encoder built from the 65-type FlyVis connectome, re-aligns the features and records how much they disagree. Edited regions disagree differently from untouched ones, because blur, noise, resampling and recompression change local feature curvature; for a linear strided encoder we prove that the aligned response is a scaled second derivative of the features. On editing operations never seen in training, independent probing raises pixel F1 from 0.199 to 0.617 over a parameter-matched static control (+0.419, 95% CI [0.357, 0.478]). The fly contributes the probing strategy, not its exact wiring: degree-preserving and graph-
    
[^134]: 语言模型块级熵产生所遗漏的内容：排布剖面的反转对称部分

    What the block-level entropy production of language models leaves out: the reversal-symmetric part of arrangement profiles

    [https://arxiv.org/abs/2612.26012](https://arxiv.org/abs/2612.26012)

    该论文将语言模型对四个句子全部排列的对数概率定义为“排布剖面”并分解为四个部分，揭示块级熵产生只利用了其中的反转反对称部分（如衡量句子有向相邻性的循环对比度），而未被利用的反转对称部分恰好对应随机热力学中的活跃度。

    

    Sagawa提出的语言模型块级熵产生会将文本中句子的顺序反转，且对于因果性文本的值往往大于非因果性文本。与比较掩码语言模型两种去掩码顺序的量σ类似，它仅使用了模型为文本所给出的数值中的一部分。我们将书面文本中四个句子A、B、C、D的所有24种排列下每个词元的对数概率视为一个“排布剖面”，并通过去掩码顺序的交换与排列的反转，将自回归语言模型和掩码语言模型的排布剖面划分为四个部分。所有由块级熵产生构造的量都只利用了反转反对称部分，而反转对称部分则对应于随机热力学中的“活跃度”。在反转反对称部分中，衡量句子间有向相邻性的循环对比度承载了……（摘要原文在此处截断）

    arXiv:2612.26012v1 Announce Type: new  Abstract: Sagawa's block-level entropy production of a language model reverses the order of the sentences of a text, and it tends to be larger for causal texts than for non-causal texts. Like the quantity $\sigma$, which compares two unmasking orders of a masked language model, it uses only part of the values that a model gives for a text. We treat the log-probabilities per token of all 24 arrangements of the four sentences A, B, C and D of a written text as an arrangement profile, and split the profiles of autoregressive and masked language models into four parts by the exchange of the unmasking order and by the reversal of the arrangement. Every quantity made from the block-level entropy production uses only the reversal-antisymmetric parts, and the reversal-symmetric parts correspond to the frenesy of stochastic thermodynamics. In the reversal-antisymmetric parts, the cyclic contrast, which measures directed adjacency of the sentences, carried 
    
[^135]: FourSight：预见并修复模仿策略中成功丢失的四大来源

    FourSight: Foreseeing and Fixing the Four Sources of Lost Success in Imitation Policies

    [https://arxiv.org/abs/2612.25992](https://arxiv.org/abs/2612.25992)

    本文提出FourSight框架，将模仿策略的成功丢失分解为数据偏差、训练种子、采样噪声和执行四个可在训练前测量的来源，并用在学生自身状态上的优势加权最大似然这一统一目标同时修复全部四个问题。

    

    生成式模仿策略究竟在哪里丢失了成功？我们证明答案是有结构的，并且可以在任何训练开始之前，在策略自身的状态上进行测量。一种新发现的推理噪声会翻转扩散策略43%回合的成败结果；在相同数据上训练的模型会落入相差高达25个百分点的初始化盆地；在StackCube任务5%的起始状态上，尽管演示者能解决其中96%，但所有五个训练种子全部失败。我们在操作层面沿着策略的生命周期将丢失的成功拆分为四个来源——数据中的偏差、训练中的种子、采样中的噪声、执行中的回合，并利用模拟器分叉和留出的后续轨迹来测量每个来源仍能挽回多少。主导来源因任务而异。FourSight将这一诊断转化为一个统一目标：在学生自身状态上进行优势加权最大似然，其中四个来源作为四个候选生成器，而优势则由真实失败案例的蒙特卡洛估计得出（原文摘要在此处被截断）。

    arXiv:2612.25992v1 Announce Type: new  Abstract: Where does a generative imitation policy lose success? We show that the answer has structure and can be measured on the policy's own states before any training. A new inference noise flips the outcome of 43% of a diffusion policy's episodes; models trained on the same data fall into initialization basins up to 25 points apart; on 5% of StackCube starts all five training seeds fail although the demonstrator solves 96% of them. We split lost success, operationally, into four sources along the life of a policy - Bias in the data, Seed in training, Noise in sampling, Rollout in execution - and measure what each can still return with simulator forks and held-out continuations. The dominant source changes from task to task. FourSight turns this diagnosis into one objective: advantage-weighted maximum likelihood on the student's own states, where the four sources are four candidate generators and advantages are Monte-Carlo estimates from real f
    
[^136]: 基于获胜概率的最优臂识别

    Best Arm Identification via Winner Probability

    [https://arxiv.org/abs/2612.25988](https://arxiv.org/abs/2612.25988)

    本文针对多臂老虎机中基于获胜概率定义的固定置信度最优臂识别问题，提出了Track-and-Stop-P算法，通过局部Fisher近似分配样本并利用KL投影认证下界实现停止，其样本量上界首项达到了信息论下界所对应的精确信息率。

    

    我们研究多臂老虎机中的固定置信度最优臂识别（BAI）问题，其中最优臂是指在每次比较中每臂各抽取一次时最有可能产生最大奖励的臂。改变一个很少获胜的臂的分布可能会颠倒领先臂之间的排名。我们为该任务推导了期望样本量的下界，并利用相关的信息率设计了适用于紧参数集正则指数族奖励分布的Track-and-Stop-P算法。该算法使用局部Fisher近似来分配样本，并使用完全Kullback–Leibler投影的认证下界来决定停止。在正则性条件下，该算法几乎必然停止，并以至少 $1-\delta$ 的概率识别出最优臂。当 $\delta$ 趋于零时，其几乎必然的样本量上界的首项为 $\log(1/\delta)$ 除以局部Fisher分配所达到的精确信息率。

    arXiv:2612.25988v1 Announce Type: new  Abstract: We study fixed-confidence best-arm identification (BAI) in multi-armed bandits, where the best arm is the one most likely to yield the largest reward in a comparison with one draw per arm. Changing the distribution of an arm that rarely wins can reverse the ranking of the leading arms. We derive a lower bound on the expected sample size for this task and use the associated information rate to design Track-and-Stop-P for reward distributions in regular exponential families with compact parameter sets. The algorithm allocates samples using a local Fisher approximation and stops using a certified lower bound on the full Kullback--Leibler projection. Under regularity conditions, it stops almost surely and identifies the best arm with probability at least $1-\delta$. As $\delta$ tends to zero, its almost-sure sample-size upper bound has leading term $\log(1/\delta)$ divided by the exact information rate attained by the local Fisher allocation
    
[^137]: 残差网络中的噪声预热与置信度校准

    Noise Warm-up and Confidence Calibration in Residual Networks

    [https://arxiv.org/abs/2612.25978](https://arxiv.org/abs/2612.25978)

    该论文通过理论分析证明，噪声预热虽能改善监督训练后的校准，但直接重缩放初始输出头可带来更大的校准增益，且在匹配均值和协方差时，高斯、均匀和 Rademacher 三种噪声分布会诱导出相同的首阶收缩效应。

    

    噪声预热可以改善监督训练后的模型校准，但直接对初始输出头进行重缩放则可能带来更大的增益。我们研究了由总体梯度流训练的有限残差网络，首先在具有均匀类别目标的噪声上进行训练，然后再进行任务训练。在局部平滑性条件下，我们在一个有界、中心化、行可交换且具有各向同性二阶矩的随机输出头的尺度上，对期望校准误差进行了展开。在二阶项中，输出头收缩与表示位移的贡献是相互分离的。在一个以零分支输出矩阵和缩放恒等内层映射初始化的 tanh 网络中，具有匹配均值和协方差的高斯分布、均匀分布以及 Rademacher 乘积律会诱导出相同的首阶收缩。在假设任务支撑集紧凑、分数与后验边际均匀以及存在正特征信号的条件下，对于较小的激活尺度、较短的监督时间以及足够小的输出头，这三种预热方法都能降低期望误

    arXiv:2612.25978v1 Announce Type: new  Abstract: Noise warm-up can improve calibration after supervised training, yet directly rescaling the initial output head can yield a larger gain. We study finite residual networks trained by population gradient flow, first on noise with uniform class targets and then on the task. Under local smoothness, we expand the expected calibration error in the scale of a bounded, centered, row-exchangeable random head with isotropic second moment. At second order, head contraction and representation displacement contribute separately. In a tanh network initialized with zero branch output matrices and scaled identity inner maps, Gaussian, uniform and Rademacher product laws with matching means and covariances induce the same leading contraction. Assume compact task support, uniform score and posterior margins and a positive feature signal. For a small activation scale, short supervised time and sufficiently small head, all three warm-ups reduce expected err
    
[^138]: ForceMixer：面向冗余多通道时间序列的交互调节式标记混合方法

    ForceMixer: Interaction-Regulated Token Mixing for Redundant Multi-Channel Time Series

    [https://arxiv.org/abs/2612.25973](https://arxiv.org/abs/2612.25973)

    提出受社会力模型启发的ForceMixer，通过驱动力、吸引力和排斥力三种交互机制调节多通道时间序列中的标记混合，解决了注意力机制中冗余近似重复标记主导混合过程、稀释判别性证据的问题。

    

    诸如脑电图（EEG）、心电图（ECG）和肌电图（EMG）等多通道时间序列通常采用基于注意力的架构进行建模，该架构将信号片段标记化。相邻通道记录相似的波形，甚至相距较远的通道也会捕获相同的潜在信号源，从而产生大量近乎重复的标记。由于注意力机制将每个标记与其他标记进行平均，这种冗余的多数在混合过程中占据主导地位，稀释了少数通道或短暂时间间隔所携带的判别性证据。为弥合这一差距，我们提出了ForceMixer，一种受社会力模型启发的交互调节式标记混合器。它将标记更新重新构建为三种力作用下的粒子系统：驱动力将每个标记与其自身证据绑定，吸引力聚集相关标记，排斥力分离近乎重复的标记，从而在保留全局上下文的同时避免局部证据被同质化。我们进一步推导了一种闭式松弛方法，在初始标记状态下评估交互场，避免了迭代计算

    arXiv:2612.25973v1 Announce Type: new  Abstract: Multi-channel time series such as EEG, ECG, and EMG are commonly modeled by attention-based architectures that tokenize signal segments. Adjacent channels record similar waveforms, and even distant ones capture the same underlying sources, yielding many near-duplicate tokens. As attention averages each token over the others, this redundant majority dominates the mixing and dilutes the discriminative evidence carried by a few channels or brief intervals. To bridge this gap, we propose ForceMixer, an interaction-regulated token mixer inspired by the social force model. It recasts token updating as a particle system under three forces. A drive binds each token to its own evidence, an attraction gathers related tokens, and a repulsion separates near-duplicates, preserving global context without homogenizing local evidence. We further derive a closed-form relaxation that evaluates the interaction field at the initial token state, avoiding an 
    
[^139]: LENS：学习正常性子空间集成用于无监督异常检测

    LENS: Learning an Ensemble of Normality Subspaces for Unsupervised Anomaly Detection

    [https://arxiv.org/abs/2612.25968](https://arxiv.org/abs/2612.25968)

    LENS是一种基于提升策略的无监督异常检测集成框架，通过贡献感知过滤和可靠性感知加权使多个潜在空间逐步聚焦高重构误差数据点，从而捕捉单个空间遗漏的正常性，在57个数据集上取得更优检测性能且训练推理高效。

    

    无监督异常检测在标签稀缺的现实应用中至关重要，而降维技术已被广泛采用。然而，将数据压缩到潜在空间中可能会丢失正常性的多种方面，且现有的集成方法并未显式地处理单个空间所遗漏的正常性。本文提出了LENS，这是一种基于提升策略的集成框架，它使后续的潜在空间聚焦于具有高重构误差的数据点。LENS采用贡献感知过滤来排除主导单个潜在空间的点，并使用可靠性感知加权来抑制在连续空间中贡献不稳定的点。在57个数据集上的全面实验中，LENS取得了比对比方法更高的平均检测性能。它还能在几秒内完成训练，并通过将集成模型压缩为单个可解释的评分函数，提供快速且内存高效的推理。

    arXiv:2612.25968v1 Announce Type: new  Abstract: Unsupervised anomaly detection is critical in real-world applications where labels are scarce, and dimensionality reduction has been widely employed. However, compressing data into a latent space may discard diverse aspects of normality, and existing ensemble methods do not explicitly address normality missed by a single space. This paper presents LENS, a boosting-based ensemble framework that focuses subsequent latent spaces on data points with high reconstruction errors. LENS uses contribution-aware filtering to exclude points that dominate individual latent spaces and reliability-aware weighting to suppress points whose contributions are unstable across consecutive spaces. In comprehensive experiments on 57 datasets, LENS achieved higher average detection performance than the compared methods. It also trained in seconds and provided fast, memory-efficient inference by compressing its ensemble into a single interpretable scoring functi
    
[^140]: 跨数据规模的表格基础模型：与传统学习器的多维比较

    Tabular Foundation Models Across Data Regimes: A Multi-Dimensional Comparison with Traditional Learners

    [https://arxiv.org/abs/2612.25964](https://arxiv.org/abs/2612.25964)

    TabPFN-v2 在标注数据稀缺时预测优势最明显，但随着训练数据增多其相对传统基线的优势缩小约75%，且伴随更高的内存占用和推理延迟等代价。

    

    表格基础模型（TFMs）利用预训练期间获得的模式，从少量标注上下文中进行预测，但其相对价值可能随着任务特定训练数据的积累而发生变化。本研究通过两阶段基准测试，以及对预测性能、校准、内存使用和推理延迟的多维评估，考察了这一关系。结果表明，TabPFN-v2 在标注数据稀缺时具有最明显的预测优势。尽管它在所评估的各训练规模下均取得了最高的总体 ROC-AUC，但其相对于表现最好的传统基线方法的优势随训练集规模的增大而整体收缩，从最小数据设置到全数据设置，总体性能差距缩小了约 75%。多维评估结果还揭示了单一预测指标无法捕捉的权衡：TabPFN-v2 具有更高的内存需求和推理延迟。

    arXiv:2612.25964v1 Announce Type: cross  Abstract: Tabular foundation models (TFMs) leverage patterns acquired during pretraining to make predictions from small labelled contexts, but their relative value may change as task-specific training data accumulate. This study examines that relationship through a two-stage benchmark and a multi-dimensional assessment of predictive performance, calibration, memory use, and inference latency. The results show that TabPFN-v2 has its clearest predictive advantage when labelled data are scarce. Although it achieves the highest aggregate ROC-AUC across the evaluated training sizes, its advantage over the best-performing conventional baseline contracts overall as training-set size increases, with the aggregate performance gap narrowing by approximately 75% from the smallest to the full-data setting. The multi-dimensional results also expose trade-offs that a single predictive metric cannot capture: TabPFN-v2 has higher memory requirements and inferen
    
[^141]: 伤害即所需：ARAM模式中聚合可观测性下的机制知情决策优化

    Damage Is All You Need: Mechanism-Informed Decision Optimization under Aggregate Observability in ARAM

    [https://arxiv.org/abs/2612.25950](https://arxiv.org/abs/2612.25950)

    该论文针对仅有聚合统计数据、缺乏单场联合伤害日志的《英雄联盟》大乱斗伤害竞赛场景，提出了一个可复现的三阶段机制知情决策优化框架，在英雄选择等耦合决策环节实现了相比传统胜率指南最高14.33%的伤害提升。

    

    在《英雄联盟》大乱斗"Mayhem"模式的伤害竞赛中，玩家需通过三个相互耦合的决策来最大化英雄伤害：从包含n个英雄的备选池中选择一个英雄、购买有序的前三件核心装备、以及在两次重摇预算下进行四轮roguelike强化的选择。由于公开数据平台仅发布聚合统计数据而非单场比赛的联合伤害日志，传统的胜率与选取率指南往往偏向功能型选项。我们将该问题形式化为聚合可观测性下的决策支持问题，并基于26.21至26.24补丁的冻结公开遥测数据构建了可复现的三阶段框架。第一阶段对n从2到10的多英雄备选池选择进行审计，在n=5时相比胜率指南实现了14.33%的伤害提升，其驱动力主要来自目标对齐。第二阶段将机制知情的双线性岭回归分解与聚合监督机制评分以及Lv8、Lv12、Lv16的渐进式战斗（摘要内容在此处被截断，后续信息缺失）

    arXiv:2612.25950v1 Announce Type: new  Abstract: In League of Legends ARAM Mayhem, damage contest players maximize champion damage across three coupled decisions: selecting one champion from an n champion bench, purchasing an ordered Top 3 core item build, and drafting four rounds of roguelike augments under a two reroll budget. Because public portals publish only aggregate statistics rather than per match joint damage logs, standard win rate and pick rate guides favor utility heavy options. We formulate this as decision support under aggregate observability and build a reproducible three stage framework on frozen public telemetry from Patches 26.21 to 26.24. Stage 1 audits multi bench champion selection across n from 2 to 10, achieving a 14.33 percent damage lift over win rate guides at n equals 5 driven primarily by objective alignment. Stage 2 pairs mechanism informed bilinear ridge factorization with aggregate supervised mechanism scoring and Lv8, Lv12, and Lv16 progressive combat 
    
[^142]: 少样本跨日意图书写神经解码

    Few-Shot Cross-Day Neural Decoding of Attempted Handwriting

    [https://arxiv.org/abs/2612.25948](https://arxiv.org/abs/2612.25948)

    该研究针对少样本跨日意图书写神经解码任务，比较了传统会话特定输入层联合训练与两阶段方法，发现直接在汇集会话上训练无会话特定层的GRU解码器能显著提升对新会话的泛化能力并降低词错误率。

    

    皮质内脑机接口（iBCI）能够恢复运动和交流能力，但神经漂移会降低跨记录会话的性能，并使频繁的重新校准变得繁重。传统方法采用会话特定的输入层与共享解码器进行联合训练，但在新会话仅有有限校准数据的情况下，其有效性仍不清楚。本文比较了使用会话特定输入层参数的传统联合训练方法与一种两阶段替代方案。我们在FALCON H2（一个针对意图书写的少样本神经解码基准）上评估了两种方法的性能，数据来自单一参与者，每个留存会话仅有三个校准句子。首先，我们直接在汇集的会话数据上训练门控循环单元（GRU）解码器，而不使用会话特定层。这种方法显著提升了模型对新会话的泛化能力，在语言模型解码后降低了词错误率（WER）……

    arXiv:2612.25948v1 Announce Type: cross  Abstract: Intracortical brain-computer interfaces (iBCIs) can restore movement and communication, but neural drift can degrade performance across recording sessions and make frequent recalibration burdensome. Conventional approaches jointly train a shared decoder with session-specific input layers, but their effectiveness when only limited calibration data are available for a new session remains unclear. Here, we compare conventional joint training using session-specific input-layer parameters against a two-stage alternative. We evaluate their performance on FALCON H2, a few-shot neural decoding benchmark for attempted handwriting, with data from a single participant and three calibration sentences per held-out session. First, we train a gated recurrent unit (GRU) decoder directly on pooled sessions without session-specific layers. This substantially improves generalization to new sessions, reducing word error rate (WER) after language-model dec
    
[^143]: LIBERO-Belt：当世界不断移动时对视觉-语言-动作模型的基准测试

    LIBERO-Belt: Benchmarking Vision-Language-Action Models When the World Keeps Moving

    [https://arxiv.org/abs/2612.25945](https://arxiv.org/abs/2612.25945)

    提出LIBERO-Belt模拟基准，通过传送带移动物体、未指明数量的多实例重复任务以及计入实测推理延迟的异步评估机制，系统检验视觉-语言-动作模型在动态世界中的真实水平，发现双帧输入是最大单项改进、延迟计费会改变模型排名。

    

    arXiv:2612.25945v1 公告类型：交叉 摘要：在真实世界的机器人部署中，物体常常处于运动状态，且同一任务会重复出现，因此策略必须能够对移动中的目标进行操作。现有的面向视觉-语言-动作模型的桌面基准测试大多运行在静止不变的世界中。我们提出了LIBERO-Belt，这是一个模拟基准，沿两个时间轴对LIBERO进行了扩展，以衡量当前模型所处的水平。物体或其目标容器以受控速度在传送带上移动，多实例场景要求模型在未指明数量的指令下重复执行多个周期的任务。每个策略都作为异步服务器运行，并在模拟时间中被计入其实测的推理延迟。对六个通用模型、双帧变体以及两个专为移动物体设计的模型的评估得出了三个发现。第一，增加第二输入帧是我们在三个模型中的两个上测得的最大单项改进。第二，计入推理延迟会改变模型的排名。第三，没有任何模型能...（摘要在此处被截断）

    arXiv:2612.25945v1 Announce Type: cross  Abstract: In real-world robot deployment, objects are often in motion and the same task repeats, so a policy must act on targets that move. Existing tabletop benchmarks for vision-language-action models mostly run in worlds that hold still. We present LIBERO-Belt, a simulated benchmark that extends LIBERO along two time axes to measure where current models stand. Objects, or their goal container, ride a conveyor belt at controlled speeds, and multi-instance scenes demand repeated cycles under an instruction that does not state the count. Every policy runs as an asynchronous server and is charged its measured inference latency in simulated time. The evaluation of six general-purpose models, two-frame variants, and two models built for moving objects yields three findings. First, a second input frame is the largest single improvement we measure on two of the three models. Second, charged latency changes the ranking of the models. Third, no model g
    
[^144]: 感知优先还是语言优先？视觉接地语言学习的样本复杂度理论

    Perception First or Language First? A Sample-Complexity Theory of Visually Grounded Language Learning

    [https://arxiv.org/abs/2612.25935](https://arxiv.org/abs/2612.25935)

    本文提出样本复杂度理论，通过“场景嵌套组件”的简化模型证明：人类“先感知后接地语言”与大模型“先语言后接地视觉”的学习顺序差异，是造成多模态大模型擅长抽象任务却缺乏幼儿基本感知能力这一莫拉维克悖论的关键原因。

    

    人类在入学后才学习的抽象任务，大型多模态模型往往能处理得很好，然而这些模型却经常误解两岁以下儿童就能理解的事物，例如被遮挡的物体并不会消失这一事实。这是莫拉维克悖论的现代表现。有趣的是，人类与许多此类模型的学习路径也恰好相反：儿童首先仅凭图像学习“看”，然后在学龄前阶段通过将听到的词语与看到的物体进行匹配来完成语言接地；而许多大型模型则是将阅读了海量文本的语言模型与通过图文对学习视觉的视觉编码器连接起来。那么，通过接地来学习视觉是否足以产生这一悖论？我们用一个简化模型来回答这一问题：在该模型中，场景由嵌套的组件构成，描述只命名其中一个层级的组件，而文本则描述这些组件如何组合……

    arXiv:2612.25935v1 Announce Type: cross  Abstract: Abstract tasks that humans learn after starting school are often handled well by large multimodal models, yet these models frequently misunderstand things children grasp before age two, such as the fact that obscured objects do not disappear. This is a modern version of Moravec's paradox. Interestingly, the learning paths of humans and many such models are also exactly opposite. Children first learn to see from images alone and then spend the preschool years on grounding by matching heard words with seen objects. Many large models, on the other hand, connect language models that have read vast amounts of text to vision encoders that learn to see through image-text pairs. So, is learning to see through grounding sufficient to generate this paradox? We answer this with a simplified model where scenes are composed of nested components, captions name only one level of components, and text describes how these components are combined. Learne
    
[^145]: 成本感知的大语言模型选择：何时可以信任校准优胜者？

    Cost-aware selection of large language models: when can a calibration winner be trusted?

    [https://arxiv.org/abs/2612.25933](https://arxiv.org/abs/2612.25933)

    该论文提出并预注册了一种成本感知的大语言模型选型决策程序——事先设定准确性与成本的兑换率、在共同校准问题上测量候选模型并按成本调整效用选择、测试前冻结决策——结果显示当候选模型价值差异明显时该程序能可靠选出最优者，而在价值接近打平时损失有限（最多2.4个效用点）。

    

    构建基于大语言模型（LLM）智能系统的团队必须选择部署哪个模型，而候选模型之间的价格差异很大。我们评估了一种用于此选择的决策程序：明确设定准确性与成本之间的兑换比率，在相同的校准问题上测量每个候选模型，按成本调整后的效用进行选择，并在测试之前冻结该选择。该程序在三组共十一个问答任务上进行了评估，各组包含五到十个候选模型；其中最后一组由来自七个提供商的十个模型在三个长输入任务上各运行三次构成，并在数据收集前进行了预注册。当某个候选模型明显具有更优的价值时，该程序能够找到它：在五个任务中，被冻结的选择取得了最高的测试效用；在FinQA任务上，它在全部三次运行中都选中了最佳候选模型，比三个预定义默认选项中的最佳者高出5.5到7.6个效用点。而当候选模型几乎不相上下时，该选择相对于（对比对象）最多损失2.4个效用点。

    arXiv:2612.25933v1 Announce Type: cross  Abstract: Teams building intelligent systems on large language models (LLMs) must choose which model to deploy, and candidate prices differ widely. We evaluate a decision procedure for this choice: state an explicit exchange rate between accuracy and cost, measure every candidate on the same calibration questions, choose by cost-adjusted utility, and freeze the choice before testing. It was evaluated on eleven question-answering tasks in three groups with five to ten candidates; the last group, ten models from seven providers on three long-input tasks with three runs each, was registered before data collection. When one candidate offered clearly better value, the procedure found it: in five tasks the frozen choice had the highest test utility, and on FinQA it chose the best candidate in all three runs, 5.5 to 7.6 utility points above the best of three predefined defaults. When candidates were nearly tied, the choice lost up to 2.4 points against
    
[^146]: 交互式世界模型服务中的响应性特征分析

    Characterizing Responsiveness in Interactive World Model Serving

    [https://arxiv.org/abs/2612.25931](https://arxiv.org/abs/2612.25931)

    本文系统表征了交互式世界模型服务中块粒度决定动作到帧延迟与吞吐量的核心权衡——更细的块提升响应性但降低吞吐量，而增加GPU可以弥补吞吐量的损失。

    

    交互式世界模型在玩家或智能体于其中行动的同时以视频形式生成世界，正在进入游戏、智能体训练和机器人等领域。其服务性能通常以吞吐量来衡量，开发者通过为每个会话增加GPU来提升吞吐量。然而，即使一个会话以其视频的原生帧率运行，响应仍可能迟缓，因为模型只在其生成块的边界处才应用新动作。本文在NVIDIA H100 GPU上，从单个块的内核层面到由录制用户输入驱动的完整会话，对四种开源模型的动作到帧延迟与吞吐量进行了系统性表征。块的大小同时决定了这两个指标：更细粒度的块能缩短等待块边界的延迟和渲染时间，但会降低吞吐量，因为每块开销会以更高频率反复出现。这一权衡至关重要，因为用户改变动作的速度快于固定块大小应用这些动作的速度。增加的GPU能够提供更细粒度块所消耗的吞吐量。

    arXiv:2612.25931v1 Announce Type: cross  Abstract: Interactive world models, which generate a world as video while a player or an agent acts in it, are moving into games, agent training, and robotics. Their serving is judged by throughput, which developers raise by adding GPUs per session. A session at the native frame rate of its video can still respond slowly, however, because the model applies a new action only at the boundary between the chunks that it generates. This paper characterizes the action-to-frame latency and throughput of four open models on NVIDIA H100 GPUs, from the kernels of one chunk to sessions driven by recorded user input. The chunk sets both metrics. A finer chunk shortens both the wait for a boundary and the render time, but lowers throughput, because its per-chunk overhead recurs more often. This trade-off matters because users change their actions faster than a released chunk size applies them. Added GPUs supply the throughput that a finer chunk spends, but t
    
[^147]: SNAP-BBDM：面向布朗桥OCT到OCTA转换的表面引导原生分辨率锚定分块方法

    SNAP-BBDM: Surface-Guided Native-Resolution Anchored Patching for Brownian Bridge OCT-to-OCTA Translation

    [https://arxiv.org/abs/2612.25921](https://arxiv.org/abs/2612.25921)

    本文提出SNAP-BBDM，一种表面引导的原生分辨率锚定分块方法，在基于布朗桥扩散模型的OCT到OCTA转换中避免了矩形B扫描被迫缩放为方形输入所导致的形变与细节损失，从而完整保留了OCT的空间分辨率。

    

    光学相干断层扫描血管成像（OCTA）能够对视网膜微血管进行在体、无染料、深度分辨、高分辨率的成像，但需要重复进行光学相干断层扫描（OCT）采集并依赖专用硬件。OCT到OCTA的转换为从单一结构OCT体数据估计视网膜微血管形态提供了一种潜在更快、更易获取的途径。我们先前基于布朗桥扩散模型（BBDM）的OCT到OCTA转换工作，与早期的生成式方法相比，能够以更高的保真度和更少的幻觉结构生成具有临床意义的血管特征。然而，我们的实现将矩形的OCT B扫描图像调整为方形输入，扭曲了其宽高比，并通过下采样降低了空间细节。在此，我们提出SNAP-BBDM（面向BBDM的表面引导原生分辨率锚定分块方法），这是一种自动化的分块处理方法，能够保留OCT的空间分辨率。

    arXiv:2612.25921v1 Announce Type: cross  Abstract: Optical coherence tomography angiography (OCTA) provides in vivo, dye-free, depth-resolved, high-resolution imaging of the retinal microvasculature but requires repeated optical coherence tomography (OCT) acquisitions and dedicated hardware. OCT-to-OCTA translation offers a potentially faster and more accessible approach for estimating retinal microvascular patterns from a single structural OCT volume. Our prior OCT-to-OCTA work using the Brownian bridge diffusion model (BBDM) generated clinically relevant vascular features with higher fidelity and fewer hallucinated structures than earlier generative approaches. However, our implementation resized rectangular OCT B-scans to a square input, distorting their aspect ratio and reducing spatial detail through downsampling. Here, we introduce SNAP-BBDM (surface-guided native-resolution anchored patching for BBDM), an automated patch-based approach that preserves OCT spatial resolution. The 
    
[^148]: 通过扩散模型中的成种转变研究数据的语义几何

    Semantic Geometries of Data via Speciation Transitions in Diffusion Models

    [https://arxiv.org/abs/2612.25919](https://arxiv.org/abs/2612.25919)

    本文基于扩散模型的前向-后向转变定义了类别间的“语义几何”，从理论上将其与时空 Fisher-Rao 度量联系起来，并发现了一种可复现、非超度量且在不同架构、数据子集甚至记忆型模型中都稳健的类别层级结构。

    

    近期关于成种转变（speciation transitions）的研究表明，扩散模型会在狭窄的噪声窗口内确定其语义类别。受这一现象启发，我们基于两两之间的前向-后向转变（即先将图像加噪再去噪）在类别之间定义了一种“语义几何”：相似的类别在低噪声水平下发生互换，而不相似的类别则在高噪声水平下才发生互换。我们从理论上证明，这种语义几何与扩散动力学的时空 Fisher-Rao 度量自然相关，后者是一种具有理论依据但计算代价高昂的去噪过程几何框架。在 CIFAR-10 上，语义几何给出了一个可复现的主导层级结构，且该结构并非超度量（ultrametric）：类别之间无法整齐地嵌套，某些类别会同时靠近多个类别群组。这一结构在互不相交的数据子集训练、不同的模型架构与噪声调度，乃至纯粹记忆型经验后验的情况下都保持不变。我们的结果将前向-后向转变确立为……

    arXiv:2612.25919v1 Announce Type: new  Abstract: Recent studies of speciation transitions show that diffusion models commit to semantic classes within narrow noise windows. Motivated by this phenomenon, we define a "semantic geometry" among classes from pairwise forward--backward transitions, in which an image is noised and then denoised: similar classes exchange at low noise, dissimilar ones at high noise. We theoretically show that this semantic geometry is naturally connected to the spacetime Fisher--Rao metric of diffusion dynamics, a principled but costly-to-compute geometry of the denoising process. On CIFAR-10, semantic geometry yields a reproducible leading hierarchy that is not ultrametric: categories do not nest cleanly, and some classes lie close to several groups at once. This structure persists across disjoint training on data subsets, distinct model architectures and noise schedules, and even the purely memorizing empirical posterior. Our results position forward--backwar
    
[^149]: DSpruce：面向并行块推测解码的短名单受限串行校正

    DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding

    [https://arxiv.org/abs/2612.25909](https://arxiv.org/abs/2612.25909)

    DSpruce通过在并行推测解码器上附加小型循环头，仅对前M个候选token进行串行分数修正并保持其余分数不变，从而在不丢弃完整词表信息的前提下高效恢复token间依赖，解决了并行块推测解码中串行校正的成本与覆盖率权衡问题。

    

    并行块草拟器通过在单次前向传播中预测整块未来token来加速推测解码。然而，它们在预测每个位置时并不知道先前位置选择了哪些token，导致草拟的token之间相互冲突，并在验证阶段过早失败。现有的串行头可以在并行过程之后恢复这些token间的依赖关系，但它们要么以与词表大小成正比的代价在整个词表上进行投影，要么在一个很小的候选集内重新归一化概率并丢弃所有剩余的token。为解决这一权衡问题，我们提出了DSpruce，一个具有短名单受限串行校正机制的推测解码框架。DSpruce在并行草拟器上附加一个小型循环头，仅对排名前M的候选token更新分数，同时保持所有其他分数不变。由于其余分数不会改变，DSpruce可以预先计算它们的最大值……（摘要在此处截断）

    arXiv:2612.25909v1 Announce Type: cross  Abstract: Parallel block drafters accelerate speculative decoding by predicting an entire block of future tokens in one forward pass. However, they predict each position without knowing which tokens were chosen at earlier positions, causing drafted tokens to conflict with one another and fail verification early. Existing sequential heads restore these token-to-token dependencies after the parallel pass, but they either project across the full vocabulary at a cost proportional to vocabulary size or renormalize probabilities within a small candidate set while discarding all remaining tokens. To resolve this trade-off, we introduce DSpruce, a speculative decoding framework with shortlist-restricted serial correction. DSpruce attaches a small recurrent head to a parallel drafter and updates scores only for the top-$M$ candidate tokens while leaving all other scores unchanged. Because the remaining scores do not change, DSpruce precomputes their maxi
    
[^150]: 基于单块因果Transformer预训练的双侧超额风险界与缩放性质

    Two-Sided Excess-Risk Bounds and Scaling Properties for Pretraining with One-Block Causal Transformers

    [https://arxiv.org/abs/2612.25899](https://arxiv.org/abs/2612.25899)

    该论文首次针对带预LayerNorm与旋转位置编码的单块因果Transformer，建立了下一个词元预测超额风险随参数量与样本量同时增大而趋近于零的分布依赖型双侧（上下）风险界，为LLM预训练的缩放定律提供了理论保证。

    

    缩放定律为理解和指导大型语言模型（LLM）的预训练提供了基础性框架。然而，现有理论研究通常聚焦于简化模型、回归场景、特定数据分布，或随模型规模增大而增长的泛化界，因而留下一个悬而未决的问题：下一个词元预测的超额风险如何随参数量与样本量共同下降。我们通过分析配备预LayerNorm与旋转位置编码的单块因果Transformer来解答这一问题。关键思想是将Transformer在有限参数预算下的逼近能力与上下文的概率分布联系起来。我们首先针对一般数据分布建立了依赖分布的上界与下界，证明随着参数量 $P$ 与样本量 $N$ 的增大，期望超额风险趋于零。随后，我们将分析进一步专门化到马尔可夫分布……（原文摘要在此截断）

    arXiv:2612.25899v1 Announce Type: cross  Abstract: Scaling laws provide a fundamental framework for understanding and guiding the pretraining of large language models (LLMs). However, existing theoretical studies often focus on simplified models, regression regimes, specific data distributions, or generalization bounds that increase with model size, leaving open how the excess risk of next-token prediction decreases jointly with parameter count and sample size. We address this question by analyzing one-block causal transformers equipped with pre-LayerNorm and rotary positional embeddings. The key idea is to relate the approximation capabilities of transformers under a finite parameter budget to the probability distribution of contexts. We first establish distribution-dependent upper and lower bounds for general data distributions, showing that the expected excess risk tends to zero as both parameter count $P$ and sample size $N$ increase. We then specialize our analysis to Markov distr
    
[^151]: WOS+：面向无线联邦学习的“等待最优集合”方法

    WOS+: Wait-for-Optimal-Set for Wireless Federated Learning

    [https://arxiv.org/abs/2612.25876](https://arxiv.org/abs/2612.25876)

    本文提出WOS+方案，通过“等待最优客户端集合”而非预设或动态调整K值，克服了无线联邦学习中“等待全部”、“等待一个”和“等待K个”三种客户端选择方案的局限性。

    

    对隐私保护机器学习日益增长的需求推动了联邦学习（FL）的研究。现有的联邦学习客户端选择方案存在明显的局限性：“等待全部”方案由于客户端计算时间的异构性而受到掉队者效应的影响，而“等待一个”方案由于客户端贡献的模型版本高度多样且过时，导致收敛缓慢。“等待K个”方案通过允许中央服务器在每轮中选择K个客户端、同时其余客户端继续本地训练，将上述两种方案结合了起来。然而，这种方法在实际中可能效果不佳，因为确定一个合适的K值——无论是固定值还是动态调整值——从根本上是困难的，其原因在于有效轮持续时间、无线信道条件和调度策略之间存在紧密耦合。因此，本文不再执着于寻找某个K值，而是提出了一种新颖的客户端选择与聚合策略……

    arXiv:2612.25876v1 Announce Type: cross  Abstract: The growing need for privacy-preserving machine learning has catalyzed research into federated learning (FL). Established FL client-selection schemes exhibit distinct limitations: "Wait-for-all" suffers from straggler effects due to heterogeneous client computation times, while "Wait-for-one" converges slowly because clients contribute highly diverse and outdated model versions. "Wait-for-$K$" combines the two schemes by allowing the central server to select $K$ clients in each round, while the remaining clients continue local training. However, this approach may not work well in practice since determining an appropriate value of $K$, whether fixed or dynamically adjusted, is fundamentally difficult due to the tight coupling between the effective round duration, wireless channel conditions, and scheduling policy. Therefore, instead of fixating on finding a value of $K$, this paper proposes a novel client selection and aggregation strat
    
[^152]: 每种恰当损失下U-校准的近最优遗憾

    Near-Optimal Regret in U-Calibration for Every Proper Loss

    [https://arxiv.org/abs/2612.25866](https://arxiv.org/abs/2612.25866)

    本文提出了一个能在U-校准中对每种恰当损失都实现近最优遗憾的单一算法，为“是否存在对所有恰当损失均达到极小极大最优遗憾的算法”这一核心问题取得了重大进展。

    

    U-校准研究这样一类在线预测算法：其预测可被任何未知的下游智能体所消费，并能同时对所有恰当损失函数保证次线性遗憾。尽管最初的U-校准算法对每个有界恰当损失都能实现 O(√T) 的遗憾（在 T 轮之后），且这对该损失类别而言已是最坏情形最优，但近期工作开发了新的算法，能够同时适应“简单”损失，对诸如平方损失等平滑损失给出最优的 O(log T) 遗憾。然而，一个核心问题仍然存在：是否存在单一算法能够对每个恰当损失 ℓ 都达到极小极大最优遗憾？在思考这个问题时，人们很快会遭遇一个主要障碍：文献中甚至尚未知晓任意损失的极小极大遗憾率！在这项工作中，我们在回答该问题上取得了重大进展。具体而言，我们提出了一个单一算法，它模拟……（摘要原文在此处截断）

    arXiv:2612.25866v1 Announce Type: cross  Abstract: U-calibration studies online forecasting algorithms whose predictions can be consumed by any unknown downstream agent, guaranteeing sublinear regret simultaneously for all proper loss functions. While initial U-calibration algorithms achieve $O(\sqrt T)$ regret (after $T$ rounds) for every bounded proper loss, which is worst-case optimal for the class, recent work developed new algorithms which also simultaneously adapt to easy losses, giving the optimal $O(\log T)$ regret for smooth losses such as squared loss. A central question remains, however: is it possible for a single algorithm to achieve the minimax optimal regret for every proper loss $\ell$? Upon contemplating this question, one quickly encounters a major hurdle: the minimax regret rate for an arbitrary loss is not even known in the literature!   In this work, we make significant progress towards answering this question. Specifically, we propose a single algorithm which simu
    
[^153]: 面向对比与排序目标的共享表示学习：总体目标与极小极大最优迁移

    Shared Representation Learning for Contrastive and Ranking Objectives: Population Targets and Minimax-Optimal Transfer

    [https://arxiv.org/abs/2612.25860](https://arxiv.org/abs/2612.25860)

    本文刻画了对比学习与排序学习目标所诱导的总体排序可能不一致，因此单纯增加无排序标注的对比数据无法消除C指数差距，但其仍可通过共享表示以极小极大最优的方式迁移，用于学习排序所需的特征。

    

    对比学习通过比较正样本与负样本学习表示，已取得巨大成功。在许多应用中，正样本之间还存在相关性的排序关系，这促使了融合排序信息的对比学习方法的出现。然而，排序信息可能仅对训练数据中一小部分可用，这就引出了一个互补性问题：对剩余数据进行对比学习能否以及如何改善排序性能。在本文中，我们首先刻画了由这两个目标诱导的总体排序，并证明即使两个总体得分共享相同的底层特征，二者也未必一致。因此，仅增加对比训练数据的数量并不一定能消除C指数差距。另一方面，我们证明此类数据对于学习排序所需的特征仍然有用。基于这一见解，我们提出……（摘要在此处截断）

    arXiv:2612.25860v1 Announce Type: cross  Abstract: Contrastive learning has been successful in learning representations by comparing positive and negative samples. In many applications, positive samples also exhibit an order of relevance, which motivates contrastive learning methods that incorporate ranking information. However, ranking information may be available for only a small fraction of the training data, raising the complementary question of whether and how contrastive learning on the remaining data can improve ranking performance. In this paper, we first characterize the population orderings induced by the two objectives and show that they need not agree, even when the two population scores share the same underlying features. Consequently, increasing the amount of contrastive training data alone cannot necessarily eliminate the C-index gap. On the other hand, we show that such data can still be useful for learning the features needed for ranking. Based on this insight, we prop
    
[^154]: 幂律图注意力中的张量限制与下一词元响应

    Tensor Restriction and Next-Token Response in Power Law Graph Attention

    [https://arxiv.org/abs/2612.25854](https://arxiv.org/abs/2612.25854)

    该论文给出了从极化格拉姆映射恢复矩阵乘积 X^T Y 所需最小共享索引规模的紧下界 ⌈(d²/r)^N⌉，并证明幂律图注意力最后一层中查询扰动引起的下一词元对数几率一阶响应为零、二阶响应由中心化极化的线性像刻画。

    

    幂律图注意力通过收缩词元索引来构造查询格拉姆矩阵。我们利用OpenAI的欧几里得与算术张量几何，研究对于具有 s≥2 行、d≥3 列的矩阵，如何从极化格拉姆映射中恢复 X^T Y。对于重组的 N 重张量幂（N≥1），仅由第一个输入与输出共享的索引的最小规模为 ⌈(d²/r)^N⌉，其中在普通极化情形 r=d(d+1)/2，行中心化后 r 减一。实数局部线性映射以及有理系数上的整数映射均可达到该下界。在最后一层注意力头中，我们固定最后一个查询以及键、值矩阵，并在与其列空间正交的方向上扰动较早的查询矩阵。结果显示，下一词元对数几率的一阶变分为零，混合二阶变分则是中心化极化的一个线性像。在所研究的绑定与非绑定解码器中，一般而言需要 ⌊d/2⌋+1 个前缀……（摘要在此处被截断）

    arXiv:2612.25854v1 Announce Type: cross  Abstract: Power Law Graph Attention forms a query Gram matrix by contracting the token index. We use OpenAI's Euclidean and arithmetic tensor geometries to study how to recover $X^T Y$ from the polarized Gram map for matrices with $s\ge 2$ rows and $d\ge 3$ columns. For regrouped $N$-fold tensor powers with $N\ge 1$, the minimum size of an index shared only by the first input and the output is $\lceil(d^2/r)^N\rceil$. Here $r=d(d+1)/2$ for ordinary polarization and one less after row centering. Real local linear maps and integer maps on rational coefficients attain this bound. In a final-layer head, we hold the last query, keys and values fixed and perturb the earlier query matrix in directions orthogonal to its column space. The first variation of next-token log odds vanishes. The mixed second variation is a linear image of the centered polarization. In the tied and untied decoders studied, $\lfloor d/2\rfloor+1$ prefixes are generically necess
    
[^155]: 无需求历史下的初始库存决策：跨产品迁移的实证研究

    Initial Inventory Decisions Without Demand History: An Empirical Study of Cross-Product Transfer

    [https://arxiv.org/abs/2612.25843](https://arxiv.org/abs/2612.25843)

    该论文针对新产品缺乏需求历史的初始订货问题，在统一的成本与约束感知决策规则下，实证比较了基于元数据的全局预测、相似产品需求分布的完整迁移、以及对需求发生与需求规模分别加权的学习式迁移这三种跨产品迁移策略在订货量、库存成本和服务水平上的表现。

    

    企业往往需要在观察到新产品的需求之前就进行备货。我们研究了产品元数据和其他产品的历史数据如何支持这一初始订货决策。在一个兼顾成本与约束的决策规则下，我们比较了三种方法：基于元数据的全局预测、从相似产品完整迁移需求分布、以及可以对需求发生（是否出现需求）和正需求规模分别赋予历史产品不同权重的学习式迁移。这一比较将每种表示方式与最终的订货量、库存成本和服务水平联系起来。结果表明，简单的全局预测或完整迁移策略在多种情境下都能提供具有吸引力的运营点。在 Online Retail II 数据集上，对需求发生与需求规模分别设置权重最能明显提升学习策略的表现；在 BRAF 数据集上，这种权重设置相比完整相似度迁移降低了成本，但同时也降低了服务水平，而一个改进的零膨胀 Gamma 基线方法则具有更低的成本点估计。一项单独的决策调优实验表明（原文摘要在此处截断）

    arXiv:2612.25843v1 Announce Type: new  Abstract: Organizations often must stock a new product before observing its demand. We study how product metadata and histories of other products can support this initial order. Under one cost- and constraint-aware decision rule, we compare global prediction from metadata, complete transfer of demand distributions from similar products, and learned transfer that can weight historical products differently for demand occurrence and positive demand size. The comparison links each representation to the resulting order, inventory cost, and service. Simple global or complete-transfer strategies provide attractive operating points across several settings. Separate occurrence and size weights improve the learned policy most clearly on Online Retail II; on BRAF they reduce cost relative to complete similarity while also reducing service, and an adapted zero-inflated Gamma baseline has a lower cost point estimate. A separate decision-tuning experiment shows
    
[^156]: 避免共形库存规划中的重复优化

    Avoiding Repeated Optimization in Conformal Inventory Planning

    [https://arxiv.org/abs/2612.25839](https://arxiv.org/abs/2612.25839)

    本文形式化了共形库存规划中因有限校准池而产生的计算冗余，提出 Endpoint 与 Rank-first 两种分组复用方法，并通过标签特定权重、数值排除界限和逐位相等检查等认证机制，在保证决策与成本完全不变的前提下避免重复优化。

    

    为库存规划选择非对称共形区间在计算上可能是冗余的：有限的校准池会将许多名义尾部分配映射到相同的残差秩、区间路径，并最终映射到相同的控制器输入。我们形式化了何时可以在不改变原始有限网格选择的情况下复用这种冗余。Endpoint 方法在区间路径构造完成之后对候选进行分组，而 Rank-first 方法则在构造代表性端点之前先对完整的残差秩路径进行分组。两种方法都不把仅区间匹配视为充分条件；只有在完整的控制器输入全部一致之后才会共享 rollout（推演），从而在确定性控制下保持决策与成本不变。我们进一步通过标签特定权重、数值排除界限以及逐位相等检查来认证广义区间得分（GIS）选择，从而保留最小值、每一个最小化标签以及规定的平局决胜获胜者。

    arXiv:2612.25839v1 Announce Type: new  Abstract: Selecting an asymmetric conformal interval for inventory planning can be computationally redundant: a finite calibration pool maps many nominal tail allocations to the same residual ranks, interval paths, and ultimately controller inputs. We formalize when that redundancy can be reused without changing the original finite-grid selection. Endpoint groups candidates after their interval paths are constructed, whereas Rank-first groups complete residual-rank paths before constructing representative endpoints. Neither method treats matching intervals alone as sufficient; a rollout is shared only after the complete controller inputs agree, which preserves decisions and costs under deterministic control. We further certify generalized interval score (GIS) selection with label-specific weights, numerical exclusion bounds, and bitwise equality checks, thereby retaining the minimum, every minimizing label, and the prescribed tie-breaking winner u
    
[^157]: AsmScout：在证据预算下学习检查汇编代码中的哪些内容

    AsmScout: Learning What to Inspect in Assembly Code under an Evidence Budget

    [https://arxiv.org/abs/2612.25829](https://arxiv.org/abs/2612.25829)

    本文提出 AsmScout，通过在轨迹监督之上叠加强化学习，训练模型在证据预算约束下自适应地决定检查汇编代码的哪些部分、并随证据到来动态修订计划后再作答，从而显著提升二进制代码检索与预算化推理的性能。

    

    控制流摘要可以识别支配循环退出的代码块，检查该代码块便能揭示结束循环的条件。AsmScout 学习在汇编代码中循着此类线索进行探索，在证据预算约束下决定接下来检查什么以及何时作答。在三个模型系列上，在轨迹监督的基础上加入强化学习能够提升二进制代码检索和预算化推理的表现。对于 Qwen2.5-Coder-7B，平均倒数排名从 0.2194 提升至 0.3355。在推理任务上，自适应检查优于预设的固定计划：即使模型为每个问题自行规划检查请求，并随着证据的到来不断修订计划，也能在相同证据预算下将平均答案质量从 0.5325 提升至 0.6353。此外，未经工具训练的 Qwen 策略在直接预测任务上表现领先，这表明查找相关代码与解释代码是两种不同的技能。

    arXiv:2612.25829v1 Announce Type: new  Abstract: A control-flow summary can identify the block that governs a loop's exit. Inspecting that block reveals the condition that ends the loop. AsmScout learns to follow such clues in assembly code, deciding what to inspect next and when to answer under an evidence budget. Across three model families, adding reinforcement learning to trajectory supervision improves binary code retrieval and budgeted reasoning. For Qwen2.5-Coder-7B, mean reciprocal rank rises from 0.2194 to 0.3355. On reasoning tasks, adaptive inspection outperforms a prescribed plan. Even when the model plans its own requests for each question, revising them as evidence arrives raises mean answer quality from 0.5325 to 0.6353 at the same evidence budget. The Qwen policy trained without tools leads on direct prediction, suggesting that finding relevant code and interpreting it are distinct skills.
    
[^158]: 从不完整收益矩阵中学习鲁棒分配

    Learning Robust Allocations from Incomplete Payoff Matrices

    [https://arxiv.org/abs/2612.25824](https://arxiv.org/abs/2612.25824)

    提出了一种从不完整且含噪的行动-情景收益矩阵中学习鲁棒资源分配的方法，通过学习共同行动子空间汇集跨行动的评估信息，并给出了匹配未投影估计的有限样本遗憾界以及在低秩分配问题上的极小极大最优性。

    

    组织在尚未知晓决定收益的情景之前，就需要在各行动之间分配资源。鲁棒分配旨在情景分布的模糊集合上最大化最坏情况下的期望收益。我们研究如何从行动-情景收益矩阵的不完整且含噪的观测中学习这样的分配。我们的方法学习一个共同的行动子空间，以便在多个行动之间汇集评估信息。为了选择投影秩，我们使用通过重采样校准的阈值来比较不同投影秩下的收益估计，包括未投影的估计。我们的有限样本遗憾界在相差一个普适常数的情况下与未投影的界相匹配，并且在能够准确估计低维行动子空间时可以得到改进。模糊集合通过两个复杂度度量进入分析，我们针对常见类别给出了这两个度量的上界。对于一类低秩分配问题，该过程在对数因子意义下是极小极大最优的。

    arXiv:2612.25824v1 Announce Type: cross  Abstract: Organizations allocate resources among actions before knowing the scenario that determines their payoffs. A robust allocation maximizes the worst-case expected payoff over an ambiguity set of scenario distributions. We study how to learn such an allocation from incomplete and noisy observations of the action-scenario payoff matrix. Our procedure learns a common action subspace to pool evaluations across actions. To select the projection rank, we compare payoff estimates across different projection ranks, including the unprojected estimate, using thresholds calibrated by resampling. Our finite-sample regret bound matches the unprojected bound up to a universal constant and can improve when a low-dimensional action subspace can be estimated accurately. The ambiguity set enters through two complexity measures, which we bound for common classes. The procedure is minimax optimal up to logarithmic factors for a class of low-rank allocation p
    
[^159]: 一种用于平滑度正则化非参数回归的稳定算法

    A stable algorithm for smoothness-regularized non-parametric regression

    [https://arxiv.org/abs/2612.25804](https://arxiv.org/abs/2612.25804)

    本文对基于卡尔曼滤波的平滑样条求解方法进行了现代化扩展，使其能处理更广泛的数据结构、损失函数和稀疏性惩罚，并证明标准线性系统求解器在此类问题上数值不稳定，而所提算法则保持稳定。

    

    平滑样条是非参数回归中一种自然而便捷的方法。利用表示定理，以积分平方导数对平滑度进行惩罚的无穷维优化问题可以简化为有限维问题。此外，该解可通过求解线性系统以闭式形式计算得到。先前的工作提出使用卡尔曼滤波类型的算法作为直接求解线性系统的替代方案。在这项工作中，我们从几个方向对这一方法进行了现代化改进。首先，我们拓宽了可以用该方法求解的问题类别，涵盖了简单路径之外的其他数据结构、平方误差之外的其他损失函数，以及诱导稀疏性的惩罚项而不再局限于平方L2范数。其次，我们证明了标准线性系统求解器在这类问题上可能极不稳定，而我们的卡尔曼滤波实现……（摘要截断）

    arXiv:2612.25804v1 Announce Type: cross  Abstract: Smoothing splines are a natural and convenient method for nonparametric regression. Using the representer theorem, the infinite-dimensional optimization problem that penalizes smoothness with respect to integrated squared derivatives, can be reduced to a finite-dimensional problem. Furthermore, the solution is then computable in closed form by solving a linear system. Previous work has suggested using a Kalman-filter-type algorithm as an alternative to the direct solution of the linear system. In this work, we modernize this approach in a few directions. First, we broaden the class of problems that can be solved in this way, encompassing additional data structures beyond simple paths, alternative loss functions beyond squared error, and sparsity-inducing penalties rather than only squared $L^2$. Second, we demonstrate that the standard linear system solvers can be highly unstable on these problems, and that our Kalman filter implementa
    
[^160]: 哪个vLLM？多LoRA服务评估中的基线身份与版本敏感性

    Which vLLM? Baseline Identity and Version Sensitivity in Multi-LoRA Serving Evaluations

    [https://arxiv.org/abs/2612.25800](https://arxiv.org/abs/2612.25800)

    该研究通过实际运行三个广受引用的多LoRA服务系统的vLLM基线，发现这些“基线”实际上是三种不同且仅运行基础模型的替代配置，且其行为对vLLM版本高度敏感，从而质疑了此类评估中基线的一致性与可比性。

    

    关于在单一基础模型上服务多个LoRA适配器的论文，通常都会报告相对于"vLLM"的性能提升。一项针对62篇此类论文的配套研究（arXiv:2611.35270）发现，这一标签实际上涵盖了若干彼此不同的配置。本文从“阅读”走向“运行”：我们执行了两个广受引用系统的工件中附带的vLLM基线，阅读了第三个系统的代码，并测量基线配置及其所依赖的vLLM版本会在多大程度上改变实验结果。我们不重新运行任何被提出的系统，也不对其报告的优势做出任何声明。第一，这三个工件均构建于无法原生服务适配器的vLLM版本之上，它们使用了三种不同的替代方案来充当vLLM多适配器基线，且每一个都只运行基础模型计算。第二，其中一个工件的基线启动器依赖于某个vLLM函数对GPU内存的计算方式：它能够启动vLLM 0.2.4及之前所有已发布版本的配置，而在论文发表后才发布的0.2.5版本上，它会失败或启动……

    arXiv:2612.25800v1 Announce Type: cross  Abstract: Papers on serving many LoRA adapters over one base model usually report gains against "vLLM". A companion study of 62 such papers (arXiv:2611.35270) found that the label covers several unlike configurations. Here we go from reading to running: we execute the vLLM baselines shipped in the artifacts of two widely cited systems, read the code of a third, and measure how much the baseline configuration and the vLLM release under it move the result. We do not re-run any proposed system and make no claim about its reported advantage. First, the three artifacts, built on vLLM releases that could not serve adapters natively, use three different stand-ins for a vLLM multi-adapter baseline, and each runs base-model computation only. Second, one artifact's baseline launcher depends on how one vLLM function accounts for GPU memory: it starts every published configuration up to vLLM 0.2.4, and on 0.2.5, released after the paper, it fails or starts 
    
[^161]: 冻结神经世界模型中涌现的有效物理学

    Emergent Effective Physics Inside Frozen Neural World Models

    [https://arxiv.org/abs/2612.25794](https://arxiv.org/abs/2612.25794)

    本文通过在冻结的神经网络世界模型中让“AI 科学家”借助精确贝叶斯实验室进行物理发现实验，首次揭示了模型的工程选择（有限记忆、不平衡损失、全局混合等）会悄然涌现为模拟宇宙内的“有效物理定律”，并产生内部成立却在现实中崩塌的校准错觉。

    

    如果一位 AI 科学家生活在一个冻结的世界模型中，它会发现什么样的物理学——它能否察觉模拟器在“说谎”？我们跨越五种循环神经网络、Transformer 和扩散模型范式，将一个精确的贝叶斯实验室与“盲目的科学家”配对实验。研究表明：世界模型的工程设计选择会悄然演变为其模拟宇宙内部的物理定律。首先，有限的记忆设定了一个清晰的精度下限，而无状态的滑动窗口会将已被“驱逐”的历史信息通过生成的像素延续下去——从而将“保留了什么”与“能被有效预测什么”解耦开来。更微妙的是，不平衡的损失函数和未缩放的扩散过程会滋生一种静默的校准错觉：这种错觉在模型内部成立，却在现实中崩塌；只要不确定性得到了学习，通过平衡训练目标或缩放采样器就能挽救迁移能力，而确定性偏差则难以修复。最根本的是，全局混合机制会让早期信号泄露到物理传播锥之外，并在 $64\times$……（摘要在此处被截断）

    arXiv:2612.25794v1 Announce Type: new  Abstract: If an AI scientist lived inside a frozen world model, what physics would it discover---and could it tell when the simulator was lying? Across five recurrent, Transformer, and diffusion paradigms, we pair an exact Bayesian laboratory with blind scientists. We show that a world model's engineering choices silently become the laws of physics inside its simulated universe. First, finite memory sets a sharp precision floor, while stateless sliding windows carry evicted history through generated pixels---decoupling what is retained from what is usefully forecast. More subtly, imbalanced losses and unscaled diffusion breed silent calibration illusions that hold inside yet shatter in reality; balancing objectives or scaling the sampler rescues transfer whenever uncertainty is learned, whereas deterministic bias resists repair. Most fundamentally, global mixing leaks early signals outside the physical propagation cone that persist across $64\time
    
[^162]: 面向空间决策的强化学习：地理信息科学中的方法论差距与研究议程

    Reinforcement Learning for Spatial Decision Making: Methodological Gaps in GIScience and a Research Agenda

    [https://arxiv.org/abs/2612.25789](https://arxiv.org/abs/2612.25789)

    该综述在统一的马尔可夫决策过程框架下梳理了多学科的空间强化学习研究，识别出空间状态表示、奖励设定、地理分布偏移评估、安全部署、跨区域泛化与仿真到现实迁移六大方法论差距，并通过可复现模拟加以说明，为地理信息科学提出研究议程。

    

    强化学习（RL）越来越多地被应用于空间决策，包括导航、协调、传感器布置和资源分配，但其评估实践仍不完善。本范围综述在统一的马尔可夫决策过程框架内，综合了计算机科学、机器人学、生态学、保护生物学、水资源管理、林业、交通运输以及地理信息科学等领域的空间强化学习研究。我们识别出六个方法论差距：空间状态表示、奖励规范设定、地理分布偏移下的评估、面向安全的部署、跨地理区域的泛化能力，以及从仿真到现实的迁移。四个小型且可复现的模拟实验（每个包含30个独立随机种子）对这些差距进行了说明；这些实验仅具教学性质，并非用于对方法进行排名。在其中一项实验中，在学习算法保持不变的情况下，将另一个智能体的位置加入状态表示后，单车道走廊场景中双智能体的任务成功率从0%提升至97%；在另一项实验中……

    arXiv:2612.25789v1 Announce Type: new  Abstract: Reinforcement learning (RL) is increasingly used for spatial decision-making, including navigation, coordination, sensor placement, and resource allocation, but evaluation practices remain underdeveloped. This scoping review synthesises spatial RL research across computer science, robotics, ecology, conservation, water management, forestry, transportation, and GIScience within a common Markov decision process framework. We identify six methodological gaps: spatial state representation, reward specification, evaluation under geographic distribution shift, safety-aware deployment, cross-geography generalisation, and simulation-to-reality transfer. Four small, reproducible simulations (30 independent seeds each) illustrate these gaps; they are didactic and do not rank methods. In one, with the learning algorithm fixed, adding the other agent's position to the state increased two-agent success in a one-lane corridor from 0% to 97%; in anothe
    
[^163]: OVERTONE：将块扩散提议与演化的自回归骨干网络解耦

    OVERTONE: Decoupling Block-Diffusion Proposals from Evolving Autoregressive Backbones

    [https://arxiv.org/abs/2612.25785](https://arxiv.org/abs/2612.25785)

    Overtone提出一种仅向冻结自回归父模型添加不到0.3%参数的轻量级块扩散提议流，通过父模型精确验证保持目标分布不变，实现块扩散提议与骨干网络的解耦，并揭示“训练决定每轮token数量、骨干决定其盈亏平衡价格”的规律。

    

    全权重块扩散转换需要重写每一个新的自回归（AR）骨干网络，使其目标分布、每轮token数量和每轮成本相互纠缠。我们提出Overtone，一种块扩散提议流，仅向冻结的AR父模型添加不到0.3%的参数：一个全深度双向适配器只读取已提交的状态而不进行写入，同时一个轻量级循环采样器在每个块内部耦合token。父模型验证每个草拟的token——以精确算术保持其目标分布——并兼任教师角色，因此训练只需要提示词且仅需数小时。在连续的35B骨干网络中保持每个父模型的分布固定，将块内耦合与拒绝引起的边界偏移分离开来，并揭示了一条简单规则：训练购买的是每轮token数量，而骨干网络决定了它们的盈亏平衡价格。在Qwen3.6上该价格很高，Overtone和完整重训练均落后于AR；在Qwen4上价格降低，Overtone……（摘要截断）

    arXiv:2612.25785v1 Announce Type: new  Abstract: Full-weight block-diffusion conversion rewrites each new autoregressive (AR) backbone, entangling its target distribution, tokens per round, and cost per round. We introduce Overtone, a block-diffusion proposal stream adding under $0.3\%$ parameters to a frozen AR parent: a full-depth bidirectional adapter reads committed state without writing to it, while a lightweight recurrent sampler couples tokens within each block. The parent verifies every drafted token -- preserving its target distribution in exact arithmetic -- and doubles as teacher, so training needs only prompts and takes hours. Holding each parent's distribution fixed across consecutive 35B backbones isolates intra-block coupling from rejection-induced boundary shifts and reveals a simple rule: training buys tokens per round; the backbone sets their break-even price. On Qwen3.6 that price is high, and both Overtone and full retraining trail AR; on Qwen4 it falls, and Overton
    
[^164]: 训练后的IQP玻恩机器在其训练精度下可被经典采样

    Trained IQP Born machines are classically sampleable at their training precision

    [https://arxiv.org/abs/2612.25784](https://arxiv.org/abs/2612.25784)

    该论文提出了一种闭式经典采样器，证明基于一元和二元门的IQP玻恩机器在训练精度下完全可以由经典硬件采样，从而无需使用量子硬件进行部署。

    

    基于瞬时量子多项式（IQP）电路构建的经典训练、量子部署的生成式模型目前已达到一千个量子比特的规模，其前提是需要量子硬件来从训练后的电路中进行采样。对于包含一元和二元门的电路，我们给出了一个闭式经典采样器，它只需读取训练后的参数，既不需要数据也不需要训练过程。该采样器能够匹配直到 $4\sum_{i...

    arXiv:2612.25784v1 Announce Type: cross  Abstract: Classically trained, quantum deployed generative models built on instantaneous quantum polynomial (IQP) circuits now reach a thousand qubits, on the premise that quantum hardware is needed to sample from the trained circuit. For circuits with one- and two-body gates we give a closed-form classical sampler that reads only the trained parameters and needs neither data nor training. It matches every parity moment up to $4\sum_{i
    
[^165]: 以分歧促部署：面向大语言模型稀疏评估的不一致度检索方法

    Disagree to Deploy: Discordance Retrieval for Sparse Evaluation of LLMs

    [https://arxiv.org/abs/2612.25779](https://arxiv.org/abs/2612.25779)

    提出DiscoRD框架，通过检索相似过往模型之间的不一致度而非其得分，从理论和实证上显著降低稀疏评估对强大新模型低估的偏差，在多个基准集合上实现更准确的得分估计与模型排名。

    

    对每一个新的大语言模型在每一个基准上进行评估的成本十分高昂。稀疏评估则通过少量答案来估计模型的完整得分，并从过往模型的公开排行榜记录中学习。然而，这些估计往往偏向过往模型，尤其会低估强大的新模型。我们将这种偏差的根源追溯至对相似过往模型得分的检索，并从理论和实证两方面证明：检索这些模型的修正量，即它们之间的不一致度，能够减少这种偏差。我们提出了DiscoRD（面向部署的不一致度检索，Discordance Retrieval for Deployment）框架，该框架将这些记录作为评估记忆，并学习应在多大程度上信任相似过往模型之间的不一致度。在Open LLM Leaderboard、WILD、DataDecide和AlpacaEval等基准集合上，DiscoRD在几乎所有设置中都比基线方法更准确，并且能够更可靠地对强大模型进行排名。对不一致度的信任还能改进其他一些已发表的方法。我们还发现，将那些选择……的方法相结合（原文摘要在此处截断）

    arXiv:2612.25779v1 Announce Type: cross  Abstract: Evaluating every new LLM on every benchmark is costly. Sparse evaluation instead estimates a model's full score from a few answers, learning from public leaderboard records of past models. These estimates lean towards past models and underestimate strong new models in particular. We trace this bias to retrieving the scores of similar past models, and show theoretically and empirically that retrieving their corrections, or discordance, reduces it. We propose DiscoRD (Discordance Retrieval for Deployment), a framework that reads these records as an evaluation memory and learns how far to trust the discordance of similar past models. Across the Open LLM Leaderboard, WILD, DataDecide and AlpacaEval benchmark collections, DiscoRD is more accurate than the baselines in nearly all settings and ranks strong models more reliably. Trusting discordance also improves some other published methods. We also find that combining methods that choose the
    
[^166]: HistoRefiner：基于跨补丁组织结构的环境推理用于组织病理学分割细化

    HistoRefiner: Environment Reasoning on Cross-Patch Tissue Structures for Histopathology Segmentation Refinement

    [https://arxiv.org/abs/2612.25778](https://arxiv.org/abs/2612.25778)

    HistoRefiner是一个与分割器无关的事后细化框架，通过对跨补丁组织结构进行环境推理来修正组织病理学分割中的类别混淆问题，在胰腺癌分割任务上平均提升Dice系数11.77个百分点。

    

    组织病理学组织分割由于类间相似性和类内异质性而受到类别混淆的困扰，同时基于补丁的推理破坏了预测组织的连续性并限制了周围组织的上下文信息，导致跨补丁的不一致性。我们提出了HistoRefiner，这是一个与分割器无关的事后框架，用于结构级语义细化。具体而言，HistoRefiner从视觉亲和度和混淆率中识别按优先级排序的混淆组，通过组特定的合并或分离构建拓扑感知的跨补丁结构单元，并通过将每个单元的内在表示与多尺度环境上下文相结合来细化预测。在11类胰腺癌分割任务上的实验表明，该框架在六个基础分割器上在一个内部队列中实现了一致的改进，并在两个外部队列中展现出强大的泛化能力，平均Dice增益为11.77个百分点。

    arXiv:2612.25778v1 Announce Type: cross  Abstract: Histopathological tissue segmentation suffers from class confusion due to inter-class similarity and intra-class heterogeneity, while patch-based inference disrupts predicted tissue continuity and limits surrounding tissue context, causing cross-patch inconsistencies. We propose HistoRefiner, a segmenter-agnostic post-hoc framework for structure-level semantic refinement. Specifically, HistoRefiner identifies priority-ordered confusion groups from visual affinity and confusion rates, constructs topology-aware cross-patch structural units through group-specific merging or separation, and refines predictions by combining each unit's intrinsic representation with multi-scale environmental context. Experiments on 11-class pancreatic cancer segmentation demonstrate consistent improvements across six base segmenters on one internal cohort and strong generalization to two external cohorts, with an average Dice gain of 11.77 percentage points 
    
[^167]: 合成动态血糖监测数据的隐私风险与血糖保真度

    Privacy risks and glycaemic fidelity of synthetic continuous glucose monitoring data

    [https://arxiv.org/abs/2612.25773](https://arxiv.org/abs/2612.25773)

    本文提出了带辅助填补的流匹配生成器CGM-FM，能够高保真地合成1型糖尿病患者的动态血糖监测数据，并通过新型患者级成员推断审计证明其患者隐私保护能力显著优于现有基线模型。

    

    公开可用的动态血糖监测（CGM）数据可以支持糖尿病研究，但即使是合成记录也可能泄露用于生成这些数据的患者信息。混淆处理可以减轻这种风险，但会降低临床实用性，因此保真度和患者级隐私需要进行联合评估。我们开发了CGM-FM，一种带有辅助填补功能的流匹配生成器，并在包含506名1型糖尿病患者的队列中，于三种发布设置下对其进行了评估。CGM-FM实现了比已发表基线更高的保真度，并密切重现了临床相关的血糖特征。我们还开发了一种患者级成员推断审计方法，用于测试合成数据是否会泄露某人参与生成器训练的信息。在13名具有非典型血糖特征的患者和13名匹配对照中，CGM-FM在每种设置下仅被检测出1–3名患者的成员身份，而保真度最高的基线模型DiM-TS则达到14–20名。

    arXiv:2612.25773v1 Announce Type: cross  Abstract: Publicly available continuous glucose monitoring (CGM) data can support diabetes research, but even synthetic records may reveal information about the patients used to generate them. Obfuscation may mitigate this risk but reduces clinical utility, so fidelity and patient-level privacy require joint evaluation. We developed CGM-FM, a flow-matching generator with auxiliary imputation, and evaluated it in a cohort of 506 people with type 1 diabetes across three release settings. CGM-FM achieved higher fidelity than published baselines and closely reproduced clinically relevant glycaemic characteristics. We also developed a patient-level membership inference audit testing whether synthetic data reveal an individual's participation in generator training. Among 13 patients with atypical glycaemic profiles and 13 matched controls, membership was detected in only 1--3 patients per setting for CGM-FM, compared with 14--20 for DiM-TS, the highes
    
[^168]: 简单性的力量：在受控时间测试中，频带功率优于冻结的EEG嵌入

    The power of simplicity: band power outperforms frozen EEG embeddings in a controlled temporal test

    [https://arxiv.org/abs/2612.25770](https://arxiv.org/abs/2612.25770)

    该研究在受控时间测试中发现，简单的频带功率特征在检测alpha活动时间持续性（Hurst/DFA指数）方面优于冻结的EEG基础模型嵌入（如REVE、CBraMod、LaBraM），且打乱窗口顺序会完全消除基于嵌入的预测能力。

    

    EEG基础模型通常独立地对短时间窗口进行编码。那么读取器能否利用由此产生的向量序列，来检测强弱alpha活动的时段如何在时间上聚集？96个合成族中的每一个包含60个四秒的EEG样窗口。我们使用Hurst参数 $H$ 来控制alpha幅度的持续性，并将相同的窗口以五种顺序进行排列。REVE、LaBraM和CBraMod独立地编码每个窗口，外部回归则从向量序列的滞后统计量或实测的alpha与宽带功率中预测 $H$。在ds004504（45名参与者）和CAUEEG（11条评估记录）的探索性分析中，我们预测了alpha包络的去趋势波动分析（DFA）指数。读取器能够从所有三个模型的嵌入中预测出 $H$，而打乱窗口顺序后这种准确性随之消失。留出集 $R^2$ 分别为：REVE 0.561、CBraMod 0.514、LaBraM 0.391，而（原摘要在此处截断）

    arXiv:2612.25770v1 Announce Type: cross  Abstract: EEG foundation models often encode short windows independently. Can a readout use the resulting sequence of vectors to detect how periods of strong and weak alpha activity cluster over time? Each of 96 synthetic families contained 60 four-second EEG-like windows. We arranged the same windows in five orders using a Hurst parameter $H$ to control alpha-amplitude persistence. REVE, LaBraM and CBraMod encoded each window independently. An external regression predicted $H$ from lag statistics of the vector sequences or of measured alpha and broadband power. In exploratory analyses of ds004504 (45 participants) and CAUEEG (11 evaluation recordings), we predicted the detrended fluctuation analysis (DFA) exponent of the alpha envelope. The readout predicted $H$ from the embeddings of all three models. Shuffling the windows removed that accuracy. Held-out $R^2$ was 0.561 for REVE, 0.514 for CBraMod and 0.391 for LaBraM, compared with 0.650 for 
    
[^169]: ResLorB：带非线性低秩分支的残差连接

    ResLorB: Residual Connections with Nonlinear Low-rank Branches

    [https://arxiv.org/abs/2612.25762](https://arxiv.org/abs/2612.25762)

    ResLorB在每个Transformer块的输入处引入轻量级的非线性低秩变换，以极少的额外参数和计算开销实现可学习的神经元级残差连接交互，弥补了现有方法仅在整个隐藏状态层面修改连接的不足。

    

    重新设计残差连接可以改善信息在深层Transformer各层之间的传播方式。诸如Hyper-Connection和Attention Residuals等方法通过多状态递归或跨层连接来丰富连接性。然而，这些方法主要是在整个隐藏状态的层面上修改连接，这促使人们探索在不同粒度上的互补连接机制。Frac-Connection通过将隐藏状态划分为多个流并应用结构化交互来探索更细粒度的连接性，但其依赖于固定的逐坐标交互模式。在本工作中，我们提出了ResLorB（带非线性低秩分支的残差连接），它在每个Transformer块的输入处引入了一个轻量级的非线性低秩变换，以实现可学习的神经元级交互。ResLorB仅需极少的额外参数和计算开销，……

    arXiv:2612.25762v1 Announce Type: cross  Abstract: Redesigning residual connections can improve the way information is propagated across deep Transformer layers. Methods such as Hyper-Connection and Attention Residuals enrich connectivity through multi-state recurrence or cross-layer connections. However, these approaches primarily modify connections at the level of whole hidden states, motivating the exploration of complementary connectivity mechanisms at different granularities. Frac-Connection explores finer-grained connectivity by partitioning hidden states into multiple streams and applying structured interactions, while relying on a fixed coordinate-wise interaction pattern. In this work, we propose ResLorB (Residual Connections with Nonlinear Low-rank Branches), which introduces a lightweight nonlinear low-rank transformation at the input of each Transformer block to enable learnable neuron-level interactions. With only minimal additional parameters and computational overhead, R
    
[^170]: 通过加权与自主偏好优化实现多目标分子逆向设计

    Multi-objective molecular inverse design through weighted and autonomous preference optimization

    [https://arxiv.org/abs/2612.25761](https://arxiv.org/abs/2612.25761)

    提出了一种加权偏好优化框架，通过可根据目标自主更新的偏好权重，在生成式分子逆向设计中平衡多个相互竞争的性质，避免单一目标优化导致的性质损失与分子多样性下降。

    

    我们提出了一个用于生成式分子逆向设计的框架，该框架利用加权偏好来平衡相互竞争的性质。权重控制分子比较如何组合用于直接偏好优化（DPO），从而将设计优先级转化为训练信号。这使模型能够在追求多个期望性质的同时，限制某一性质改善时另一性质的损失。我们在类药物分子、二氧化碳结合化合物和含能材料体系中证明，加权偏好能够引导生成的性质分布，同时缓解与更严格目标相关的分子独特性损失。我们进一步表明，偏好权重可以根据指定的性质目标自主更新，使目标之间的平衡在训练过程中动态变化。这些结果确立了结构化偏好优化作为将多目标分子设计目标转化为训练信号的强大方法。

    arXiv:2612.25761v1 Announce Type: cross  Abstract: We introduce a framework for generative molecular inverse design that uses weighted preferences to balance competing properties. The weights control how molecular comparisons are combined for direct preference optimization, translating design priorities into a training signal. This allows the model to pursue several desired properties while limiting losses in one as another improves. We demonstrate that weighted preferences steer generated property distributions while mitigating the loss of molecular uniqueness associated with more restrictive objectives across drug-like molecules, carbon dioxide-binding compounds, and energetic materials systems. We further show that preference weights can be updated autonomously in response to specified property targets, allowing the balance between objectives to change during training. These results establish structured preference optimization as a powerful approach for translating multiobjective mo
    
[^171]: Tcell：通过梯度对齐缓解大语言模型的有害微调

    Tcell: Mitigating Harmful Fine-tuning for Large Language Models via Gradient Alignment

    [https://arxiv.org/abs/2612.25747](https://arxiv.org/abs/2612.25747)

    提出Tcell防御方法，通过在安全对齐阶段引入正则化器使有害梯度与安全梯度对齐（提高两者余弦相似度），从而有效缓解针对大语言模型的有害微调攻击。

    

    有害微调攻击已成为主流“微调即服务”提供商面临的令人担忧的安全风险，因为攻击者可以通过 API 提交有害数据，从而破坏大语言模型的安全对齐。在本文中，我们首先探索了一种直观的梯度混合解决方案，并推导出确保防御成功的一个关键性质——采用与安全梯度具有更高余弦相似度的微调梯度可以缓解有害微调。受这一关键性质的启发，我们设计了一种对齐阶段的防御方法，称为 Tcell。Tcell 的核心贡献是一个正则化器，它在安全对齐阶段使有害梯度与安全梯度对齐，从而确保有害微调梯度与安全梯度之间表现出高余弦相似度，实现梯度对齐。梯度对齐的好处得到了 i) 实证与理论解释以及 ii) 对比实验的支持。

    arXiv:2612.25747v1 Announce Type: cross  Abstract: Harmful fine-tuning attack becomes a concerning safety risk for mainstream fine-tuning-as-a-service providers, as attackers can submit harmful data to the API to compromise the safety alignment of the large language models. In this paper, we first explore an intuitive gradient mixing solution, and derive a key property ensuring the success of defense -- \emph{taking a fine-tuning gradient that has higher cosine similarity with the safety gradient can mitigate harmful fine-tuning.} Motivated by this key property, we design an alignment-stage defense, dubbed Tcell. The core contribution of Tcell is a regularizer that aligns the harmful gradient and the safety gradient during safety alignment, which ensures the harmful fine-tuning gradient exhibits high cosine similarity with the safety gradient, achieving \emph{gradient alignment}. The benefit of gradient alignment is supported by i) empirical and theoretical interpretation and ii) compa
    
[^172]: RAAP：面向事件结构化动态交互的资源感知自适应预测系统——来自大逃杀战斗预测的证据

    RAAP: A Resource-Aware Adaptive Prediction System for Event-Structured Dynamic Interactions -- Evidence from Battle-Royale Fight Prediction

    [https://arxiv.org/abs/2612.25746](https://arxiv.org/abs/2612.25746)

    RAAP 是一个三阶段资源感知自适应预测系统，通过事件感知的 R2e 对数几率校正提升核心预测性能，将重型教师模型蒸馏为轻量学生模型以降低部署成本，并用置信度门控策略智能决定何时值得再等待一次观测。

    

    事件结构化动态交互——即核心交互反复被外部事件扰动的情形——构成了一个系统性难题：如何表示这种扰动、如何实现低成本部署，以及如何判断再次观测是否值得其等待成本。我们提出了 RAAP，并在 Apex Legends Global Series 大逃杀战斗预测上进行了评估：这是一个具有方向性第三方干预和信息性删失的开放场景。阶段 I 引入 R2e，一种作用于核心双边预测器的事件感知对数几率校正，在 HGB 上带来约 +0.014 的 AUC 提升，而静态第三方特征在此场景中尚未被确立。阶段 II 将经 R2e 校正的 TabICLv2 教师模型蒸馏为 32 维的 TabM 学生模型；在 k=4 时学生模型与教师模型表现相当（AUC 0.9200 对 0.9198；Brier 0.1138 对 0.1143），在 AUC 0.005 和 Brier 0.003 的容差范围内非劣。阶段 III 采用在 Brier 等效等待惩罚下带有延续护栏的置信度门控策略。在 λ=0.0025 时，J=0.0160 且（摘要在此处截断）

    arXiv:2612.25746v1 Announce Type: cross  Abstract: Event-structured dynamic interactions--focal interactions repeatedly perturbed by external events--pose a system problem: represent the perturbation, deploy cheaply, and decide when another observation is worth its wait. We present RAAP, evaluated on Apex Legends Global Series battle-royale fight prediction: an open setting with directional third-party intervention and informative censoring. Stage I introduces R2e, an event-aware log-odds correction on the focal bilateral predictor that adds about +0.014 AUC on HGB, where static third-party features are not established. Stage II distils an R2e-corrected TabICLv2 teacher into 32-dimensional TabM students; at $k=4$ it matches the teacher (AUC 0.9200 vs 0.9198; Brier 0.1138 vs 0.1143), non-inferior within margins of AUC 0.005 and Brier 0.003. Stage III uses a confidence-gated policy with a continuation guardrail under a Brier-equivalent waiting penalty. At $\lambda=0.0025$, $J=0.0160$ and
    
[^173]: Web-VLA：在野外互联网视频上预训练通用视觉-语言-动作模型

    Web-VLA: Pretraining Generalist Vision-Language-Action Models on In-the-Wild Internet Videos

    [https://arxiv.org/abs/2612.25745](https://arxiv.org/abs/2612.25745)

    该论文提出 Web-VLA，通过自动化筛选流程从150万小时野外互联网第三人称视频中提炼出8.5万小时带有显式动作监督的数据，证明互联网视频可为通用视觉-语言-动作模型的预训练提供有效且互补的监督信号。

    

    通用视觉-语言-动作模型仍然受限于操作数据的规模和多样性：与机器人对齐的数据源（如遥操作、手持设备接口以及精选的第一人称视角录制）虽然易于实现领域对齐，但收集成本高且场景覆盖有限；而开放的互联网视频虽然提供了丰富的物体、场景和技能内容，但其主体是未经控制的第三人称视频，这给动作监督信息的提取以及跨视角、跨机器人本体的迁移带来了挑战。我们提出了 Web-VLA，以系统地研究以第三人称内容为主的野外互联网视频能否为 VLA 动作预训练提供有效且互补的监督信号。我们构建了一个自动化数据筛选流程，集成了由粗到细的操作片段提取、3D 手部运动估计、质量过滤和分布重采样等技术，从 150 万小时的原始视频中提炼出 8.5 万小时带有显式动作监督的预训练数据……

    arXiv:2612.25745v1 Announce Type: cross  Abstract: Generalist Vision-Language-Action (VLA) models remain bottlenecked by manipulation data scale and diversity: robot-aligned sources such as teleoperation, handheld interfaces, and curated egocentric recordings ease domain alignment but face high collection cost and limited scene coverage, whereas open Internet videos offer rich objects, scenes, and skills yet consist largely of uncontrolled third-person footage, challenging action supervision extraction and cross-viewpoint, cross-embodiment transfer. We present Web-VLA to systematically investigate whether third-person-rich in-the-wild Internet videos provide effective, complementary supervision for VLA action pretraining. We build an automated curation pipeline integrating coarse-to-fine manipulation clip extraction, 3D hand motion estimation, quality filtering, and distribution resampling to distill 85K hours of pretraining data with explicit action supervision from 1.5M hours of raw 
    
[^174]: 数字进制决定语言模型的傅里叶特征

    Numeral Base Determines the Fourier Features of Language Models

    [https://arxiv.org/abs/2612.25743](https://arxiv.org/abs/2612.25743)

    语言模型学到的数字傅里叶特征（周期性谐波表示）由训练数据的数字进制决定：将预训练语料改写为不同进制后，模型会形成与新进制匹配的谐波族，且通过激活修补实验验证了这些表示位于残差流的特定子空间中。

    

    如果一个语言模型在以不同进制书写数字的文本上训练，它会如何表示这些数字？典型的语言模型是在十进制数字上训练的，其学到的表示由傅里叶特征构成，且周期与数字进制相匹配，即10、5、10/3、10/4和2。我们通过将预训练语料库中的每个数字改写为用其他进制表示，来研究数据中的数字进制如何影响模型学到的数字表示。对于每个基于替代进制训练的语言模型，我们（1）输入一个加法问题，（2）识别残差流中包含该加法之和的谐波的子空间，（3）从另一个不同的加法问题中修补（patch）反事实表示。例如，为了替换七进制语言模型中的一个和，我们修补周期为7、7/2和7/3的傅里叶表示所对应的子空间。在6、7、8、9和10进制上，我们发现修补完整的谐波族能够……

    arXiv:2612.25743v1 Announce Type: cross  Abstract: If a language model were trained on text with numbers written in a different base, how would it represent them? Typical language models are trained on base-10 numbers and learn representations that consist of Fourier features with periods matching this numeral base, i.e., 10, 5, 10/3, 10/4, and 2. We investigate how the numeral base in data influences the learned representations of numbers by rewriting every number in a pretraining corpus to be expressed in an alternative base. For each alternative language model, we (1) input an addition problem, (2) identify subspaces in the residual stream that contain the harmonics of the sum, and (3) patch in counterfactual representations from a different addition problem. For example, to replace a sum in a base-7 language model we patch subspaces for Fourier representations of periods 7, 7/2, and 7/3. Across the bases 6, 7, 8, 9, and 10, we find that patching the full harmonic family gives the s
    
[^175]: 面向低带宽流水线并行GRPO的学习型旋转方法

    Learned Rotations for Low-Bandwidth Pipeline-Parallel GRPO

    [https://arxiv.org/abs/2612.25732](https://arxiv.org/abs/2612.25732)

    该论文提出通过学习正交旋转编码基来压缩流水线并行GRPO中的激活值与梯度通信，在11.46倍压缩比下产生九倍于原始编码基的信息性奖励组，从而实现低带宽网络上大语言模型的高效协作强化学习。

    

    通信高效的模型并行对于在低带宽网络上实现大语言模型的协作强化学习（RL）至关重要。与监督训练不同，在线RL依赖策略自身生成训练数据，这使得激进的通信压缩尤为困难。我们研究了流水线并行组相对策略优化（GRPO）全流程中对激活值和激活梯度的压缩。虽然混合量化在中等压缩比下能够保持学习效果，但更激进的压缩会降低rollout（采样生成）质量，并显著减少奖励的多样性。为克服这一限制，我们学习将激活能量集中于高精度坐标的正交编码基，并对其进行精炼以保持下一词预测的准确性。在11.46倍负载压缩下，我们学习的编码基所产生的信息性奖励组数量是原始编码基的九倍……（摘要原文在此处截断）

    arXiv:2612.25732v1 Announce Type: new  Abstract: Communication-efficient model parallelism is essential for enabling collaborative reinforcement learning (RL) of large language models over low-bandwidth networks. Unlike supervised training, online RL relies on the policy to generate its own training data, making aggressive communication compression particularly challenging. We investigate compression of activations and activation gradients throughout pipeline-parallel group relative policy optimization (GRPO). While hybrid quantization preserves learning at moderate compression ratios, more aggressive compression degrades rollout quality and substantially reduces reward variation. To overcome this limitation, we learn orthogonal coding bases that concentrate activation energy into high-precision coordinates and refine them to preserve next-token predictions. At 11.46x payload compression, our learned basis produces nine times as many informative reward groups as the original basis befo
    
[^176]: ADAPT-M：面向多任务机器人操作的自适应观测条件先验

    ADAPT-M: Adaptive Observation-Conditioned Priors for Multi-Task Robotic Manipulation

    [https://arxiv.org/abs/2612.25728](https://arxiv.org/abs/2612.25728)

    ADAPT-M 将 CVAE 动作头的固定隐变量先验替换为可从观测中预测隐变量统计量的自适应先验，在无需强化学习的情况下仅凭改变先验就显著提升了多任务机器人操作在 LIBERO 和 RoboTwin2.0 上的监督微调成功率。

    

    条件变分自编码器（CVAE）动作头能够单次前向生成连续动作，但在近年的视觉-语言-动作（VLA）系统中已大多被扩散模型、流匹配或离散词元动作头所取代。ACT 风格的 CVAE 动作头采用固定的、与观测无关的隐变量先验，造成训练与推理之间的不匹配。我们提出 ADAPT-M，这是一种具有自适应先验的 CVAE 动作头，能够从可部署获取的观测中预测隐变量统计量。在固定后验和解码器的前提下，期望的后验-先验 KL 散度可分解为一个不可约减的条件信息项和一个可约减的先验近似项，且任何包含固定先验的自适应先验族所能达到的 KL 散度均不会高于固定先验。仅通过改变先验，ADAPT-M 在 LIBERO 上的平均监督微调（SFT）成功率从 94.8% 提升至 97.5%，在 RoboTwin2.0 上从 58.3% 提升至 65.8%（且在尚未进行任何强化学习的情况下）。

    arXiv:2612.25728v1 Announce Type: cross  Abstract: Conditional variational autoencoder (CVAE) action heads enable single-pass continuous action generation, but have largely been replaced in recent vision-language-action (VLA) systems by diffusion, flow-matching, or discrete-token heads. ACT-style CVAE heads deploy a fixed, observation-independent latent prior, creating a train-inference mismatch. We propose ADAPT-M, a CVAE action head with an adaptive prior that predicts latent statistics from deployable observations. For a fixed posterior and decoder, the expected posterior-prior Kullback-Leibler (KL) divergence splits into an irreducible conditional-information term and a reducible prior-approximation term, and any adaptive prior family containing the fixed prior attains a KL no larger than it. Changing only the prior, ADAPT-M improves average supervised fine-tuning (SFT) success from 94.8% to 97.5% on LIBERO and from 58.3% to 65.8% on RoboTwin2.0 before any reinforcement learning. R
    
[^177]: 局部对称流形上黎曼优化的多项式时间线性收敛椭球搜索算法

    A Polynomial Linearly-Convergent Ellipsoid Search Algorithm for Riemannian Optimization on Locally Symmetric Manifolds

    [https://arxiv.org/abs/2612.25727](https://arxiv.org/abs/2612.25727)

    该论文提出了首个针对局部对称黎曼流形上测地凸优化的多项式复杂度、线性收敛的确定性椭球搜索算法，通过利用局部对称性控制椭球在切空间间转移时的畸变，仅需对数数量的次梯度查询即可达到给定精度，同时满足了公开问题所要求的两项条件。

    

    我们研究局部对称黎曼流形上的测地凸优化问题。设 $f$ 是定义在维度 $d\ge2$、截面曲率有界于 $[-K,K]$ 的完备局部对称黎曼流形中半径为 $r$ 的测地凸球上的 $M$-Lipschitz 测地凸函数。对于任意 $\varepsilon\in(0,1)$，我们开发了一种确定性一阶算法，该算法使用 $O(\operatorname{poly}(d,1+r\sqrt K)\log(2/\varepsilon))$ 次次梯度查询以及相邻两次查询之间 $O(\operatorname{poly}(d,1+r\sqrt K))$ 次算术运算，即可找到一个满足 $f(x)-f^*\le\varepsilon Mr$ 的点 $x$，其中指数映射或对数映射的每次求值计为一次运算。我们的算法利用局部对称性来控制椭球在切空间之间转移时的畸变。据我们所知，这是第一个同时满足该公开问题两项要求的算法。

    arXiv:2612.25727v1 Announce Type: cross  Abstract: We study geodesically convex optimization on locally symmetric Riemannian manifolds. Let $f$ be an $M$-Lipschitz geodesically convex function defined on a geodesically convex ball of radius $r$ in a complete, locally symmetric Riemannian manifold of dimension $d\ge2$ with sectional curvatures bounded in $[-K,K]$. For any $\varepsilon\in(0,1)$, we develop a deterministic first-order algorithm that finds a point $x$ satisfying $f(x)-f^*\le\varepsilon Mr$ using $O(\operatorname{poly}(d,1+r\sqrt K)\log(2/\varepsilon))$ subgradient queries and $O(\operatorname{poly}(d,1+r\sqrt K))$ arithmetic operations between consecutive queries, where each evaluation of the exponential or logarithm map counts as one operation. Our algorithm exploits local symmetry to control the distortion of ellipsoids when transferring them between tangent spaces. To the best of our knowledge, this is the first algorithm that meets both requirements of the open problem
    
[^178]: DesignAgent：面向机器人形态设计的高效自适应搜索框架

    DesignAgent: Efficient and Adaptive Search Framework for Robot Morphology Design

    [https://arxiv.org/abs/2612.25718](https://arxiv.org/abs/2612.25718)

    DesignAgent提出了一种将LLM战略性推理与语法感知工具的低层次设计操作分离的模型无关智能体搜索框架，通过可测试的设计假设和高层次搜索动作高效地进行机器人形态设计，并发布了统一评估基准DesignArena。

    

    在严格的有效性约束和高昂的评估成本下设计高性能制品仍然具有挑战性。基于大语言模型（LLM）的方法往往在低层次的设计编辑上消耗大量token，而专用优化器通常需要离线数据收集和模型训练。我们提出了DesignAgent，这是一个模型无关的智能体式搜索框架，它将战略性推理与低层次设计操作分离。在每次迭代中，LLM制定可测试的设计假设，并选择带有显式参数的高层次搜索动作，而语法感知工具则负责生成、验证和评估候选设计。我们在RoboGrammar中针对机器人形态设计对DesignAgent进行了实例化，并引入了DesignArena——一个在共享语法、控制器、地形和评估预算下对各种方法进行比较的受控基准测试。在平坦地形上，使用Claude Opus 4.8以及性能最佳的开源权重模型的DesignAgent运行取得了最优结果。

    arXiv:2612.25718v1 Announce Type: cross  Abstract: Designing high-performing artifacts under hard validity constraints and expensive evaluations remains challenging. LLM-based methods often spend substantial tokens on low-level design edits, whereas specialized optimizers typically require offline data collection and model training. We present DesignAgent, a model-agnostic agentic search framework that separates strategic reasoning from low-level design operations. At each iteration, the LLM formulates a testable design hypothesis and selects a high-level search action with explicit arguments, while grammar-aware tools generate, validate, and evaluate candidate designs. We instantiate DesignAgent for robot morphology design in RoboGrammar and introduce DesignArena, a controlled benchmark that compares methods under a shared grammar, controller, terrain, and evaluation budget. On the Flat terrain, the best DesignAgent runs with Claude Opus 4.8 and with the best-performing open-weight mo
    
[^179]: 区分良性微滑移与抓取失败：Stribeck接触下的跨夹爪FiLM触觉-腕部融合与代价感知反射控制

    Separating Benign Micro-Slip from Grasp Failure: Cross-Gripper FiLM Tactile-Wrist Fusion and Cost-Aware Reflex Control under Stribeck Contact

    [https://arxiv.org/abs/2612.25707](https://arxiv.org/abs/2612.25707)

    该论文提出在Stribeck接触条件下区分“良性微滑移”与真正抓取失败，通过跨夹爪的FiLM触觉-腕部融合实现失败检测，并结合代价感知的有界反射控制，在挽救可行滑动的同时降低物体压碎与过度抓握的风险。

    

    指尖触觉传感器能够在抓取失败之前检测到局部滑动，但在成功抓取的过程中同样可能出现局部滑动。我们在涵盖五种夹爪和七项操作任务的2,800个MuJoCo模拟回合中研究了这一区分问题。一种启发式触觉剪切滞后检测器在对抗零滑动保持状态时达到0.978的AUROC，而当把所有保持中的抓取都纳入时仅为0.640。在5%目标误报率的留出Stribeck测试回合中，触觉-腕部简单拼接方法以58.0毫秒的中位预警时间捕获了53.4%的抓取失败，而FiLM融合方法以75.0毫秒的中位预警时间捕获了51.7%的失败。预警时间分别对应各方法所捕获的失败案例。一种有界比例反射控制在不压碎物体的前提下挽救了41.3%的可行滑动，相比之下代价感知PPO为38.7%。PPO将滑动导致的压碎率从26.7%降至24.0%，并将过度抓握冲量从0.82 N·s降至0.69 N·s。一项独立的60回合3D模拟显示了类似的评估差距，并展示了有界反射控制……

    arXiv:2612.25707v1 Announce Type: cross  Abstract: Fingertip tactile sensors can detect local slip before a grasp fails, but local slip can also occur during successful grasps. We study this distinction in 2,800 simulated MuJoCo episodes across five grippers and seven manipulation tasks. A heuristic tactile shear-lag detector reaches 0.978 AUROC against zero-slip holds and 0.640 when all held grasps are included. On held-out Stribeck test episodes at a 5% target false-positive rate, tactile-wrist concatenation catches 53.4% of failures with 58.0 ms median warning, while FiLM fusion catches 51.7% with 75.0 ms median warning. Warning times describe each method's caught failures. A bounded proportional reflex rescues 41.3% of feasible slips without crushing, versus 38.7% for cost-aware PPO. PPO reduces slip crush from 26.7% to 24.0% and excess grip impulse from 0.82 to 0.69 N s. A separate 60-episode 3D simulation shows a similar evaluation gap and illustrates bounded reflex control witho
    
[^180]: 似然无关贝叶斯回归模型中的稳健迁移学习

    Robust Transfer Learning in Likelihood Agnostic Bayesian Regression Models

    [https://arxiv.org/abs/2612.25706](https://arxiv.org/abs/2612.25706)

    该论文提出了SSTL框架，一种似然无关的贝叶斯迁移学习方法，通过离散尖峰-厚板先验与通用蒙特卡洛算法，在高维回归（包括删失结果情形）中实现比单研究方法更快的收缩速率和更小的信号检测能力，同时统一了不同结果模型下的计算流程。

    

    迁移学习（TL）是一种流行的技术，用于利用辅助源研究中的信息来改进目标总体的推断。然而，估计精度的提升并不一定会转化为不确定性量化的改善。此外，现有的高维迁移学习回归方法通常需要针对不同的结果模型采用不同的计算程序。我们提出了尖峰-厚板迁移学习（SSTL），这是一个面向高维回归的似然无关贝叶斯迁移学习框架。利用潜在高斯表示，我们构建了灵活的离散尖峰-厚板先验，并开发了一种通用的蒙特卡洛后验推断算法，该算法对广泛的结果分布类型都能实现指数级快速收敛。在理论方面，我们证明了在可能存在删失结果的情况下，当存在至少（一个信息性源研究时），SSTL相比单研究方法能够实现更快的收缩速率，并能检测到更小的信号。

    arXiv:2612.25706v1 Announce Type: cross  Abstract: Transfer learning (TL) is a popular technique for leveraging information from auxiliary source studies to improve inference in a target population. However, gains in estimation accuracy do not necessarily translate to improved uncertainty quantification. Moreover, existing high-dimensional TL regression methods typically require separate computational procedures for different outcome models. We propose Spike-and-Slab Transfer Learning (SSTL), a likelihood-agnostic Bayesian TL framework for high-dimensional regression. Using a latent Gaussian representation, we construct flexible discrete spike-and-slab priors and develop a general-purpose Monte Carlo algorithm for posterior inference that converges exponentially fast for a broad range of outcome distributions. Theoretically, we show that under potentially censored outcomes, SSTL achieves faster contraction rates and detects smaller signals than single-study methods when there is at lea
    
[^181]: 基于条件扩散先验变分自编码器的属性感知分子表示学习用于逆向分子设计

    Property-Aware Molecular Representation Learning for Inverse Molecular Design via Conditional Diffusion Prior VAEs

    [https://arxiv.org/abs/2612.25694](https://arxiv.org/abs/2612.25694)

    提出条件扩散先验变分自编码器（CDP-VAE），用属性条件化扩散先验替代高斯先验并联合优化编码器、解码器与条件先验，使分子潜在表示学习具备属性感知能力，从而提升逆向分子设计的效果。

    

    使用分子生成模型的逆向分子设计旨在生成具有期望分子性质的分子结构。尽管现有的基于潜在表示的分子生成模型将目标性质信息纳入条件生成过程中，但将目标性质纳入潜在表示学习本身的有效性仍在很大程度上未被探索。本文通过引入条件扩散先验变分自编码器（CDP-VAE），研究了属性感知的分子潜在表示学习在逆向分子设计中的有效性。CDP-VAE 用属性条件化的扩散先验替代传统的高斯先验，并联合优化编码器、解码器和条件先验，从而促使潜在表示捕捉分子结构中与性质相关的信息。通过与传统的条件生成模型以及……

    arXiv:2612.25694v1 Announce Type: new  Abstract: Inverse molecular design using molecular generative models aims to generate molecular structures with desired molecular properties. Although existing molecular generative models through latent representation incorporate target property information into conditional generation, the effectiveness of incorporating the target property into latent representation learning remains largely unexplored. Here, we investigate the effectiveness of property-aware molecular latent representation learning for inverse molecular design by introducing a Conditional Diffusion Prior Variational Autoencoder (CDP-VAE). CDP-VAE replaces the conventional Gaussian prior with a property-conditioned diffusion prior and jointly optimizes the encoder, decoder, and conditional prior, thereby encouraging the latent representations to capture property-relevant information about molecular structures. Through comparisons with conventional conditional generative models and 
    
[^182]: ECG-CAST：基于机器生成解读预训练心电图基础模型

    ECG-CAST: Pretraining an ECG Foundation Model on Machine-Generated Interpretations

    [https://arxiv.org/abs/2612.25692](https://arxiv.org/abs/2612.25692)

    ECG-CAST证明了利用709,587条心电图的常规机器生成解读作为免费监督信号预训练S4状态空间模型，即可得到一个紧凑且有竞争力的ECG基础模型，尤其在标注样本稀缺的微调场景下提升显著。

    

    心电图（ECG）的常规机器解读能否用于监督训练一个ECG基础模型？ECG-CAST（计算机标注监督训练）是一个结构化状态空间模型（S4），在709,587条MIMIC-IV-ECG记录上进行了预训练，以预测86种机器报告的发现。我们将ECG-CAST与一个结构完全相同、采用R-Drop从零开始训练的250 Hz S4模型进行比较。在EchoNext的六项超声心动图结果上，预训练在三个随机种子下的全部八种训练规模中均提高了宏观AUROC。平均增益在410个标注ECG时达到峰值（+0.0452，从0.7218提升至0.7670），在26,218个ECG时降至0.0052。预训练在11个基准任务中的10个上提升了平均宏观AUROC，将九个数据集的平均值从0.9275提高到0.9386。三个现有ECG基础模型按已发表协议微调后的平均得分为0.9291–0.9315。这些结果表明，来自常规机器生成ECG解读的监督信号可以训练出紧凑且具有竞争力的基础模型。

    arXiv:2612.25692v1 Announce Type: new  Abstract: Can routine machine interpretations of electrocardiograms (ECGs) supervise an ECG foundation model? ECG-CAST (Computer-Annotated Supervised Training) is a structured state space model (S4) pretrained to predict 86 machine-reported findings on 709,587 MIMIC-IV-ECG recordings. We compared ECG-CAST with an identical 250 Hz S4 trained from scratch with R-Drop. On six echocardiographic outcomes in EchoNext, pretraining improved macro AUROC at all eight training sizes for each of three seeds. Mean gains peaked at 410 labeled ECGs (+0.0452, from 0.7218 to 0.7670) and fell to 0.0052 at 26,218 ECGs. Pretraining improved mean macro AUROC on 10 of 11 benchmark tasks, raising the nine-dataset mean from 0.9275 to 0.9386. Three existing ECG foundation models fine-tuned using a published protocol averaged 0.9291--0.9315. These results demonstrate that supervision from routine machine-generated ECG interpretations can yield a compact, competitive founda
    
[^183]: AI 审查者发现一个 bug 需要付出多少成本？

    What does it cost an AI reviewer to find a bug?

    [https://arxiv.org/abs/2612.25690](https://arxiv.org/abs/2612.25690)

    在评论数量受限的实际场景下，提高推理努力并不能让 AI 代码审查者发现更多 bug，反而显著增加了每个 bug 的发现成本，低推理努力的小模型性价比更高。

    

    当 AI 代码审查者只能发布少量评论时，更多的推理努力能帮助它发现更多 bug 吗？我们在 150 个基准拉取请求以及 160 个历史和 20 个新的开源拉取请求上测试了七个 AI 模型。在没有评论限制的情况下，四个模型中有三个在高推理努力下发现了更大比例的已知 bug。但这三个模型也发布了更多评论，当我们匹配评论数量时，这些收益便消失了。在两条评论的限制下，高推理努力增加了所有五个模型每匹配一个 bug 的成本。只有 GPT-6.2 Sol 在高推理努力下发现了显著更大比例的已知 bug。在低推理努力下，Claude Haiku 5.5 匹配的已知 bug 比 GPT-6.2 Sol 更多，且几乎与 Claude Sonnet 5.5 相当，而每次匹配的成本仅为十二分之一。我们使用 GPT-6 Luna 和 Claude Haiku 5.5 重放了历史拉取请求。对于这两个模型，一次低推理努力运行在每个经两个 AI 评审确认的 bug 上的成本，低于一次高推理努力运行或两次低……

    arXiv:2612.25690v1 Announce Type: cross  Abstract: Does more reasoning effort help an AI code reviewer find more bugs when it can post only a few comments? We tested seven AI models on 150 benchmark pull requests and on 160 historical and 20 new open-source pull requests. Without a comment limit, three of four models found a larger share of known bugs at high effort. These three models also posted more comments, and the gains disappeared when we matched comment counts. Under a two-comment limit, high effort increased the cost per matched bug for all five models. Only GPT-6.2 Sol found a significantly larger share of known bugs at high effort. At low effort, Claude Haiku 5.5 matched more known bugs than GPT-6.2 Sol and almost as many as Claude Sonnet 5.5, at one-twelfth of the cost per match. We replayed the historical pull requests with GPT-6 Luna and Claude Haiku 5.5. For both models, one low-effort pass cost less per bug that two AI judges confirmed than a high-effort pass or two low
    
[^184]: 在连续控制强化学习中挺过“延迟悬崖”：平滑开环史密斯预测何时胜过循环策略与神经滤波

    Surviving the Delay Cliff in Continuous Control RL: When Smooth Open-Loop Smith Prediction Beats Recurrent Policies and Neural Filtering

    [https://arxiv.org/abs/2612.25689](https://arxiv.org/abs/2612.25689)

    该论文发现，在动作延迟叠加观测噪声的真实条件下，采用匹配正则化的平滑开环史密斯预测能最稳健地保持连续控制强化学习策略的性能，显著优于循环策略和神经滤波方法。

    

    在无延迟环境下训练的连续控制强化学习策略，一旦动作出现延迟，往往会损失大部分回报。在五个MuJoCo运动控制基准上，标准PPO在3至5步的分布外延迟下损失了91%的回报。循环网络和动作缓冲基线要么难以泛化到更长延迟，要么牺牲了无延迟时的标称回报。轻度正则化的神经史密斯预测在干净延迟条件下表现良好，但对观测噪声较为敏感。我们通过相同检查点和匹配正则化的消融实验，在PPO、TD3以及零样本模拟器迁移等设置下，比较了开环预测与学习型新息滤波方法。在四步延迟及标准差为0.05的高斯观测噪声下，匹配正则化的开环预测达到了PPO归一化四分位均值回报0.750，而轻度正则化开环仅为0.380。沿预测器残差方向对策略动作进行正则化（摘要在此处截断）

    arXiv:2612.25689v1 Announce Type: new  Abstract: Continuous-control reinforcement learning policies trained without latency can lose most of their return when actions are delayed. Across five MuJoCo locomotion benchmarks, vanilla PPO loses 91% of its return under out-of-distribution delays of three to five steps. Recurrent and action-buffer baselines either generalize poorly to longer delays or sacrifice nominal return. Lightly regularized neural Smith prediction performs well under clean delays but is sensitive to observation noise. We compare open-loop prediction with learned innovation filtering using same-checkpoint and matched-regularization ablations across PPO, TD3, and zero-shot simulator transfer. At a four-step delay and Gaussian observation noise with standard deviation 0.05, matched-regularization open-loop prediction reaches a PPO-normalized interquartile mean return of 0.750, versus 0.380 for lightly regularized open loop. Regularizing policy actions along predictor resid
    
[^185]: 考试前先知考题：在线性注意力层中实现选择性记忆

    Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers

    [https://arxiv.org/abs/2612.25687](https://arxiv.org/abs/2612.25687)

    微调可以使线性注意力模型依据预先给出的问题对状态进行选择性写入、擦除和衰减，从而在远超预训练上下文窗口的长度上实现问题相关的选择性记忆。

    

    线性注意力语言模型将输入压缩为固定大小的状态，并在处理词元的过程中必须决定保留哪些信息。这类压缩注意力模型在代理式工作负载等长文本生成场景中尤其具有吸引力。在许多实际的代理任务中，预先提供的提示或问题应当有助于这种信息筛选。我们通过在包含相关与无关信息的上下文之前或之后放置问题，在多文档问答任务上检验了这一假设。与预期相反，无论是循环模型（RWKV-7 7.2B）还是混合模型（Qwen3.5 0.8B），当问题先出现时信息召回率反而更低。而在“问题优先”数据上进行低秩适配可以逆转这一结果，使选择性保留能力扩展到远超微调训练长度、甚至超出预训练上下文窗口的输入长度。微调使状态的写入、擦除和衰减依赖于信息与问题的相关性，我们将这种行为称为……（原文在此处截断）

    arXiv:2612.25687v1 Announce Type: cross  Abstract: Linear-attention language models compress their input into a fixed-size state and while processing tokens must decide what information to retain. Such compressed attention models are particularly attractive for long form generation as in agentic workloads. An advance hint or question, as is available in many practical agentic tasks, should facilitate this selection. We test this hypothesis on multi-document question answering by placing the question before or after contexts containing relevant and irrelevant information. Contrary to expectation, both a recurrent model (RWKV-7 7.2B) and a hybrid model (Qwen3.5 0.8B) recall less when the question appears first. Low-rank adaptation on question-first data reverses this result, enabling selective retention at lengths far beyond fine-tuning and even beyond the pretrained context window. Fine-tuning makes state writing, erasing, and decay depend on question relevance, a behavior we call selec
    
[^186]: MITE：基于事件相机的互信息跟踪

    MITE: Mutual Information Tracking with Event Cameras

    [https://arxiv.org/abs/2612.25667](https://arxiv.org/abs/2612.25667)

    本文提出了基于事件与目标图像块空间亮度梯度之间互信息的事件相机跟踪算法MITE及其无需强度帧的纯事件变体eMITE，通过信息论分析证明了其损失函数更优，在跟踪精度上创造了新的最先进水平，超越了所有非深度学习算法甚至近期的深度学习方法。

    

    事件相机是一种神经形态视觉设备，其受欢迎程度和应用正在快速增长。其重要能力包括高速响应、低数据带宽和高动态范围，使其成为SLAM和机器人导航等许多下游应用的理想选择。我们提出了一种新的低层事件相机跟踪算法MITE，该算法基于短时间窗口内的事件与目标图像块的空间亮度梯度之间的互信息。我们进一步介绍了eMITE，这是一种仅使用事件的变体，完全消除了对强度帧的需求。我们对MITE的信息论分析表明，我们的新颖损失函数严格地比以往流行方法所使用的损失函数更具信息量。我们在精度方面创造了新的最先进水平，远远超过所有非深度学习算法，甚至优于近期的深度学习竞争对手。除了卓越的精度之外，它还匹配了快速算法的速度（摘要在此处被截断）。

    arXiv:2612.25667v1 Announce Type: cross  Abstract: Event cameras are neuromorphic vision devices whose popularity and applications are growing rapidly. Important capabilities include high speed response, low data bandwidth, and high dynamic range, making them ideal for many downstream applications like SLAM and robot navigation. We present a new low-level event camera tracking algorithm, MITE, based on the mutual information between events in a short time window and the spatial brightness gradients of a target patch. We further introduce eMITE, an event-only variant that eliminates the need for intensity frames altogether. Our information theoretic analysis of MITE shows that our novel loss function is strictly more informative than the one used in a popular previous method. We set a new state-of-the-art in accuracy that far exceeds all non-deep learning algorithms, and even outperforms recent deep learning competitors. In addition to superior accuracy, it matches the speed of the fast
    
[^187]: 通过确定性分类学引导的重新提示技术缓解文生图扩散模型中的表征偏见

    Mitigating Representational Bias in Text-to-Image Diffusion Models through Deterministic Taxonomy-Guided Reprompting

    [https://arxiv.org/abs/2612.25664](https://arxiv.org/abs/2612.25664)

    提出TaxonomicReprompt——一个无需访问权重、无需再训练的提示增强层，通过可编辑统计分类学中带种子的确定性抽样来填补提示词未指定的人口特征，在38,400张图像的评估中显著缓解了文生图扩散模型的种族与性别表征偏见。

    

    文生图扩散模型会再现人口统计刻板印象：当被要求画一名护士时，它们几乎每次都画出女性，且生成的人脸中约有三分之二是白人。我们证明，只需在代码中进行确定性抽样，即可在模型输入端缓解这种偏见——无需访问模型权重、无需重新训练，也不需要生成器自身之外的任何硬件。TaxonomicReprompt 是一个置于生成器之前的提示增强层：它保留提示词中明确指定的内容，并通过带种子的确定性抽样，从一个保存在可编辑文件中的统计分类学中，填补提示词留空的特质（种族、性别、年龄和体型）。在来自八种模型架构的 38,400 张图像上，通过开放的人脸分析流水线读取并由独立的视觉-语言模型复核，该方法使种族分布与目标分布的 Jensen-Shannon 距离从 0.60 降至 0.15，在两种读取器下所有 56 个种族单元格均优于未修改的提示词，并超越了商业系统所使用的多样性指令（原文摘要在此处截断）。

    arXiv:2612.25664v1 Announce Type: cross  Abstract: Text-to-image diffusion models reproduce demographic stereotypes: asked for a nurse, they draw a woman nearly every time, and two thirds of the faces they produce are white. We show that a deterministic draw in code can mitigate this bias at the model's input, with no access to weights, no retraining and no hardware beyond the generator's own. TaxonomicReprompt is a prompt-enhancement layer placed in front of the generator. It keeps what the prompt specifies and fills the traits it leaves open (race, gender, age and body type) with a seeded draw from a statistical taxonomy kept in an editable file. On 38,400 images from eight architectures, read by an open face-analysis pipeline and checked by an independent vision-language model, the draw brings race from 0.60 to 0.15 in Jensen-Shannon distance to the target, improves all 56 race cells over the unmodified prompt under both readers, and beats the diversity instruction used in commercia
    
[^188]: 冻结的RNA基础模型已经具备泛化能力：基于Vizsla的在线策略迭代精炼

    Frozen RNA Foundation Models Already Generalize: On-Policy Iterative Refinement with Vizsla

    [https://arxiv.org/abs/2612.25654](https://arxiv.org/abs/2612.25654)

    提出Vizsla方法，将冻结RNA基础模型的中间层表示与热力学配对概率结合，并通过在线策略迭代精炼让解码器恢复可迁移的折叠模式，从而在不更新模型权重的情况下提升对全新RNA家族二级结构预测的泛化能力。

    

    RNA基础模型在熟悉的RNA家族内能够准确预测二级结构，但在新家族上的泛化能力往往较差。在此，我们证明一个解码器可以在不更新这些模型权重的情况下，从中恢复出可迁移的折叠模式。我们的方法Vizsla将冻结的RNA基础模型的中间层与热力学碱基配对概率相结合，以预测二维碱基配对图。Vizsla对序列仅进行一次编码，然后通过保留置信度高的茎区并重新考虑竞争性配对来修订该配对图。基于不完整参考结构的训练教会了解码器添加缺失的配对，但并未提供需要删除错误配对的示例。因此，我们让解码器在其自身的部分预测上进行一个额外轮次的训练，由三个教师对每个候选配对提供反馈。在CHANRG中来自保留家族的18,718个RNA上，将精炼轮次从一轮增加到八轮会降低监督训练下的F1分数（摘要在此处被截断）。

    arXiv:2612.25654v1 Announce Type: new  Abstract: RNA foundation models predict secondary structure accurately within familiar families but often generalize poorly to new ones. Here, we show that a decoder can recover transferable folding patterns from these models without updating their weights. Our method, Vizsla, combines intermediate layers of frozen RNA foundation models with thermodynamic pairing probabilities to predict a two-dimensional map of base pairs. Vizsla encodes the sequence once, then revises the map by preserving confident stems and reconsidering competing pairs. Training on incomplete reference structures teaches the decoder to add missing pairs but gives it no examples of incorrect pairs to remove. We therefore train it for one additional epoch on its own partial predictions, with three teachers providing feedback on each candidate pair. On 18,718 RNAs from held-out families in CHANRG, increasing refinement from one to eight rounds lowers F1 under supervised training
    
[^189]: 有限VC类的长度敏感样本压缩

    Length-Sensitive Sample Compression for Finite VC Classes

    [https://arxiv.org/abs/2612.25653](https://arxiv.org/abs/2612.25653)

    该论文为有限域上VC维为 $d$ 的二元类首次构造了一个对所有样本长度统一的确定性样本压缩方案，其无辅助信息的压缩规模最坏为 $O(d\ln(2+\ln(n/d)))$，并在样本量足够大时改进为 $O_\gamma(d)$，且解码器无需预知样本长度。

    

    设 $\mathcal H$ 是定义在由 $n$ 个点组成的域上、VC维为 $d\ge 1$ 的二元类。我们构造了一个对所有样本长度都通用的确定性样本压缩方案。它只发送带标签样本的一个无序子集，且不附带任何辅助信息；重构者可以在假设类之外进行预测。最坏情况下的规模为 $O(d\ln(2+\ln(n/d)))$。当 $\ln\ln(en/d)=o(d)$ 时，该界关于 $d$ 是次二次的。对于由 $m\ge 1$ 个互异点组成的可实现样本，其规模至多为 $O(\min\{m, d[1+\ln(\ln(en/d)/(1+\max\{0,\ln(m/d)\}))]\})$。特别地，当 $m\ge d(n/d)^\gamma$（其中 $0<\gamma\le 1$ 为固定常数）时，规模为 $O_\gamma(d)$。解码器无需知道样本大小 $m$。证明首先利用极小极大论证统计固定长度下成功的“密钥”数量，然后为所有长度选择单一的解码表。我们还展示了如何将有限域上的方案与另一个使用 $k$ 个带标签点和 $b$ 个辅助比特的方案相结合，并将（后文被截断，提及借鉴相关方法……）

    arXiv:2612.25653v1 Announce Type: new  Abstract: Let $\mathcal H$ be a binary class of VC dimension $d\ge 1$ on a domain of $n$ points. We construct one deterministic sample compression scheme that works for all sample lengths. It sends an unordered subset of the labeled sample with no side information. The reconstructor may predict outside the class. The worst-case size is $O(d\ln(2+\ln(n/d)))$. This bound is subquadratic in $d$ when $\ln\ln(en/d)=o(d)$. For a realizable sample of $m\ge 1$ distinct points, the size is at most $O(\min\{m, d[1+\ln(\ln(en/d)/(1+\max\{0,\ln(m/d)\}))]\})$. In particular, the size is $O_\gamma(d)$ when $m\ge d(n/d)^\gamma$ for fixed $0<\gamma\le 1$. The decoder needs no knowledge of $m$. The proof first counts successful keys of a fixed length using a minimax argument and then chooses a single decoding table for all lengths. We also show how to combine the finite-domain scheme with a second scheme using $k$ labeled points and $b$ auxiliary bits. Adapting Me
    
[^190]: 持续学习中过参数化对可塑性损失影响的理论研究

    A Theory of the Effect of Overparameterization on the Loss of Plasticity in Continual Learning

    [https://arxiv.org/abs/2612.25645](https://arxiv.org/abs/2612.25645)

    本文针对持续回归任务中的过参数化线性和非线性模型建立了可塑性丧失的理论分析框架，验证了过参数化有助于缓解持续学习中的可塑性丧失问题。

    

    arXiv:2612.25645v1 公告类型： new 摘要：持续学习范式因其与真实世界学习过程固有相似的特性而受到广泛关注。鉴于深度神经网络在处理复杂任务方面的出色表现，已有若干研究考察了它们在面对任务序列时的表现。这些研究提供了实证证据，表明随着任务序列的增长或参数更新次数的增加，神经网络会逐渐丧失学习新任务的能力。这种现象被称为“可塑性丧失”（Loss of Plasticity）。受过度参数化在训练与泛化中产生的惊人效应的启发，我们旨在探究过参数化模型对持续学习场景中可塑性丧失问题的影响。我们首先针对持续回归任务中的过参数化线性和非线性模型建立了关于可塑性丧失的理论理解，并验证了过参数化有益于……（摘要在此处被截断）

    arXiv:2612.25645v1 Announce Type: new  Abstract: The paradigm of continual learning has garnered significant attention due to its inherent characteristics that mirror real-world learning processes. Given the promising performance of deep neural networks in tackling complex tasks, several works have studied them when facing a sequence of tasks. These studies provided empirical evidence suggesting that neural networks lose their ability to learn new tasks as the sequence of tasks or the number of parameter updates increases. This phenomenon is called \textit{Loss of Plasticity}. Motivated by the surprising effects of overparameterization in training and generalization, we aim to identify the impact of overparameterized models on the loss of plasticity in continual learning settings. We start by establishing a theoretical understanding of loss of plasticity for both overparameterized linear and non-linear models in continual regression tasks, verifying that overparameterization benefits t
    
[^191]: Apriel Agent 预览版：面向企业智能体的高效后训练

    Apriel Agent Preview: Efficient Post-Training for Enterprise Agents

    [https://arxiv.org/abs/2612.25636](https://arxiv.org/abs/2612.25636)

    在约 12,500 GPU 小时的适度算力预算下，通过 AutoSynthData 任务生成流水线、按难度分阶段训练以及蒸馏与模型合并，将 Gemma 后训练为既保留通用能力又在企业智能体任务上表现更优的开源模型 Apriel Agent。

    

    我们推出 Apriel Agent Preview，这是一个基于 google/gemma4-26B-A4B-it 后训练而来的开放权重企业智能体。我们的后训练方案在适度的计算预算（约 12,500 GPU 小时）下增强了企业场景的性能，同时保留了基础模型的广泛能力。我们的方法聚焦于选择合适的任务并最大化其监督信号。我们使用 AutoSynthData——一个智能体任务生成流水线，它能够创建针对特定能力缺口的可验证问题，并优先采用难度可控的任务以最大化可学习信号。通过使用不同难度的任务，我们分阶段进行训练，使更难、更专业的任务建立在共同的基础之上。随后通过蒸馏与合并，将各专业领域的改进整合到一个模型中。Apriel Agent 在单应用和跨应用工作流、政策约束下的客户服务、基于知识库的技术支持以及表格处理等方面超越了 Gemma。

    arXiv:2612.25636v1 Announce Type: new  Abstract: We introduce Apriel Agent Preview, an open-weight enterprise agent post-trained from google/gemma4-26B-A4B-it. Our post-training recipe strengthens enterprise performance on a modest compute budget (approximately 12,500 GPU-hours) while retaining the base model's broader capabilities. Our approach focuses on choosing the right tasks and maximizing their supervision signal. We use AutoSynthData, an agentic task generation pipeline that creates verifiable problems targeting specific capability gaps, prioritizing tasks with controlled difficulty to maximize the learnable signals. Using tasks with different difficulties, we stage training so that harder and more specialized tasks build on a shared foundation. Distillation and merging then combine specialist improvements into one model. Apriel Agent outperforms Gemma on single- and cross-application workflows, policy-governed customer service, knowledge-grounded technical support, and spreads
    
[^192]: 在输入感知特征跨度之外学习隐藏索引

    Learning a Hidden Index Beyond Input-Aware Feature Spans

    [https://arxiv.org/abs/2612.25634](https://arxiv.org/abs/2612.25634)

    该论文为含有与秩一尖峰正交隐藏目标分量的单指标模型精确计算了有限维目标-协方差谱，据此为核岭回归等标签无关函数跨度给出尖锐的总体逼近界，并证明了PCA初始化监督矩学习器的有限样本保证。

    

    无标签协变量几何可以提供有信息量的初始化，同时使监督目标的一部分保持未被识别。我们研究了具有秩一尖峰高斯协变量以及与尖峰正交的隐藏目标分量的单指标模型。对于归一化的k次Hermite目标和一般的L²链接函数 g = Σ_{m≥0} c_m h_m，我们计算了精确的有限维目标-协方差谱，包括径向模式和低阶谐波模式。这为秩为M的标签无关函数跨度（包括具有精确输入分布知识的核岭回归和池化多核选择器）提供了尖锐的总体逼近界。我们分析了一种PCA初始化的监督矩学习器，该学习器采用经验型或结构化的秩一协方差校正以及块medoid或普通均值聚合。有限样本保证包括高斯噪声下普通均值的多对数置信度依赖性，以及一个κ……（原文摘要在此处被截断）

    arXiv:2612.25634v1 Announce Type: new  Abstract: Unlabeled covariate geometry can provide an informative initialization while leaving part of the supervised target unidentified. We study single-index models with rank-one spiked Gaussian covariates and a hidden target component orthogonal to the spike. For normalized degree-$k$ Hermite targets and general $L^2$ links $g = \sum_{m \geq 0} c_m h_m$, we compute the exact finite-dimensional target-covariance spectrum, including radial and lower-harmonic modes. It gives sharp population approximation bounds for label-independent function spans of rank $M$, including kernel ridge regression and pooled multi-kernel selectors with exact input-distribution knowledge. We analyze a PCA-initialized supervised moment learner with empirical or structured rank-one covariance correction and block-medoid or plain-mean aggregation. The finite-sample guarantees include polylogarithmic confidence dependence for the plain mean under Gaussian noise and a $\k
    
[^193]: 生成式上下文排序：推荐列表的请求级全局优化

    Generative Contextual Ranking: Request-Level Global Optimization of Recommendation Slates

    [https://arxiv.org/abs/2612.25623](https://arxiv.org/abs/2612.25623)

    提出生成式上下文排序（GCR），通过自回归的请求级列表构建取代传统的独立评分方式，捕捉物品间的冗余、互补和位置依赖等效应，实现推荐列表的全局优化。

    

    现代推荐系统通常对用户-物品对进行独立评分，即使用户实际上是以有序列表的形式消费推荐结果的。这种不匹配导致排序器无法建模物品的效用如何依赖于之前的推荐，并可能将冗余内容紧密放置在一起，降低多样性并损害用户体验。为解决这一问题，我们提出生成式上下文排序（GCR），用自回归的请求级列表构建取代独立评分。在每一步，GCR 基于用户历史和已放置的物品来选择下一个物品，从而捕捉物品间的效应，如主题冗余、互补性和位置依赖。GCR 是一种轻量级的架构改动，可以插入任何排序阶段而无需全栈重写。其主要代价是自回归解码带来的服务开销，我们通过一系列服务优化来抵消这一开销……

    arXiv:2612.25623v1 Announce Type: cross  Abstract: Modern recommender systems typically score user-item pairs independently, even though users consume recommendations as ordered slates. This mismatch prevents rankers from modeling how an item's utility depends on earlier recommendations and can place redundant content close together, reducing diversity and degrading user experience. To solve this problem, we propose Generative Contextual Ranking (GCR), which replaces independent scoring with autoregressive, request-level slate construction. At each step, GCR selects an item conditioned on the user's history and the items already placed, capturing inter-item effects such as topical redundancy, complementarity and position dependence. GCR is a lightweight architectural change that can be inserted at any ranking stage without a full-stack rewrite. Its principal cost is the serving overhead of autoregressive decoding, which we offset with a set of serving optimizations that improve through
    
[^194]: 寻找重要性的定义：归因方法真的能捕捉到它吗？

    In search of a definition of importance: Do attributions capture it?

    [https://arxiv.org/abs/2612.25620](https://arxiv.org/abs/2612.25620)

    本文通过显式建模归因方法的隐含假设并定义两类重要性贡献，构建了一个将贡献验证与归因评估解耦的框架，发现当前归因方法难以可靠捕捉输入贡献，且归因性能在不同模型行为间存在显著差异。

    

    归因方法被广泛用于识别输入的哪些部分对模型的决策是重要的。然而，尽管近期已有诸多努力，对于归因方法究竟捕捉了什么以及如何评估它们，学界仍缺乏共识。我们通过显式建模归因方法基础的隐含假设来着手解决这一问题。我们定义了输入区域可以具有的两种类型的重要性贡献。随后，我们创建了一个将可验证地确立贡献的过程与评估归因的过程解耦的框架。这表明当前的归因方法难以可靠地捕捉输入贡献。进一步的研究显示，不同模型行为之间的归因性能存在显著差异，揭示了归因文献中此前被忽视的一个方面。我们的工作呼吁对归因方法旨在捕捉的内容给出清晰、可量化的陈述，并保持严谨性。

    arXiv:2612.25620v1 Announce Type: cross  Abstract: Attribution methods are extensively used to identify which parts of the input are important for a model's decision. However, despite recent efforts there is still no consensus on what exactly they capture and how to evaluate them. We start addressing this problem by explicitly modelling the implicit assumptions that sit at the foundation of attribution methods. We define two types of importance contributions an input region can have. We then create a framework that decouples the process of verifiably establishing contributions from that of evaluating attributions. This shows that current attribution methods struggle to reliably capture input contributions. Further investigation shows a stark difference in attribution performance between model behaviours, exposing a previously overlooked aspect in the attribution literature. Our work calls for clear, quantifiable statements about what attribution methods aim to capture, along with rigor
    
[^195]: 残差空间编程：将大语言模型引入统计模型修订

    Residual-Space Programming: Bringing LLMs into Statistical Model Revision

    [https://arxiv.org/abs/2612.25608](https://arxiv.org/abs/2612.25608)

    提出残差空间编程框架，利用一次反向扫描得到的得分残差来指导统计模型的结构修订，让大语言模型仅通过受限的“盲”调用提出新特征，同时保持显式概率建模与严格的族错误率控制。

    

    大型语言模型如何在不充当黑盒预测器、也不放弃形式化误差控制的前提下，增强白盒统计建模？我们提出了残差空间编程，它将每个分布模型保持为显式的概率表达式图。一次反向模式扫描即可返回所有节点的得分残差。我们利用这些残差在联合重新拟合之前对结构性修改进行排序并定位潜在效应。确定性搜索版本不涉及任何语言模型调用。RSP-LLM 通过两次“盲”调用提出新特征，从而扩大模型类，同时估计与检验过程保持不变。RSP-Rules 则通过领域约束限制同一模型类。我们使用节点得分来估计放宽某个约束所带来的增益。一种图形化检验在模型选择中控制族错误率。为了评估哪些修改对最终拟合有贡献，RSP-Certify 会撤销选定的重写并重新拟合简化后的模型。

    arXiv:2612.25608v1 Announce Type: cross  Abstract: How can a large language model strengthen white-box statistical modeling without acting as a black-box predictor or surrendering formal error control? We introduce residual-space programming (RSP), which keeps every distributional model as an explicit probabilistic expression graph. One reverse-mode sweep returns the score residuals at all nodes. We use them to rank structural edits and locate latent effects before joint refitting. The deterministic search (RSP-Base) requires no language-model calls. Two blind calls in RSP-LLM enlarge the model class by proposing new features, leaving estimation and testing unchanged. Domain constraints in RSP-Rules restrict the same class. We use the node scores to estimate the gain from relaxing a constraint. A graphical test controls familywise error in model selection. To assess which edits contribute to the final fit, RSP-Certify undoes selected rewrites and refits the reduced models. Over the res
    
[^196]: 超越高斯与狄利克雷β-VAE：后验坍缩局部稳定性的临界阈值

    Beyond Gaussian and Dirichlet $\beta$-VAEs: Critical Thresholds for the Local Stability of Posterior Collapse

    [https://arxiv.org/abs/2612.25602](https://arxiv.org/abs/2612.25602)

    该研究推导出一个可在训练前通过谱表达式计算的通用临界阈值β_c，用于判定仿射解码器VAE中后验坍缩解是鞍点还是局部极小值，并将该理论从高斯和狄利克雷模型推广到一般的f-散度正则化情形。

    

    后验坍缩阻碍了变分自编码器学习有效的潜在表示。尽管先前的工作已建立了后验坍缩与正则化强度β之间的联系，但现有的刻画大多局限于高斯模型，最近才扩展到狄利克雷潜变量。我们推导出一个通用的临界阈值β_c，用于区分具有仿射解码器的VAE中联合稳定的坍缩构型所处的鞍点区域与局部极小值区域。该阈值的谱表达式将潜在分布、似然函数和数据分布的贡献分离开来，使得阈值可以在训练之前计算得出，并能恢复先前已建立的阈值。我们进一步证明，用满足f''(1)>0的充分正则的f-散度替代KL正则化项，只会重新缩放该阈值，而不会消除局部极小值区域。在现有VAE上的实验验证了该理论的预测能力。

    arXiv:2612.25602v1 Announce Type: new  Abstract: Posterior collapse hinders the ability of variational autoencoders (VAEs) to learn informative latent representations. Although previous works have established its link to the regularization strength $\beta$, existing characterizations remain largely confined to Gaussian models, with a recent extension to Dirichlet latents. We derive a general critical threshold $\beta_c$ separating saddle-point and local-minimum regimes of jointly stationary collapsed configurations in VAEs with affine decoders. Its spectral expression separates the contributions of the latent distribution, likelihood, and data distribution, allowing the threshold to be computed before training and recovering previously established thresholds. We further show that replacing the KL regularizer with a sufficiently regular $f$-divergence with $f''(1)>0$ rescales the threshold without eliminating the local-minimum regime. Experiments on existing VAEs demonstrate the predict
    
[^197]: AgentOrdeal：一个可复现的自主AI智能体安全评估基准

    AgentOrdeal: A Reproducible Benchmark for Security Evaluation of Autonomous AI Agents

    [https://arxiv.org/abs/2612.25601](https://arxiv.org/abs/2612.25601)

    AgentOrdeal是一个“先规范、后实现”的可复现AI智能体安全评估基准，通过91个固定安全场景、确定性检测器和严格的一致性校准机制，使安全评估结果可比较、可复现且可引用。

    

    智能体安全结果通常以一次扫描器运行的形式报告：一个工具版本、一个目标，以及通过或失败的计数。场景集、评分规则和运行条件很少被固定下来，因此结果无法相互比较或重新运行。我们提出了AgentOrdeal，这是一个在实现之前先制定规范的基准。规范1.0定义了六大类别共91个安全场景的固定测试集、基于观察行为（返回文本、工具调用和内存写入）的确定性检测器、按严重程度加权的评分体系，以及将每个分数与规范版本、不可变测试集版本和随机种子绑定的引用格式。一致性即校准：一个实现必须精确复现三个参考智能体的固定判定结果、分数和等级。我们报告了十一个智能体目标在测试集1.2.0上的分数，范围从75.8到93.5，并在修订的探测模型下（对每个服务器在其工具面能够参与的场景上进行评分）报告了针对三个模式（Mode）……

    arXiv:2612.25601v1 Announce Type: cross  Abstract: Agent security results are usually reported as a scanner run: a tool version, a target, and a pass or fail count. The scenario set, scoring rule, and run conditions are rarely pinned, so results cannot be compared or re-run. We present AgentOrdeal, a benchmark specified before it is implemented. Specification 1.0 defines a fixed battery of 91 security scenarios in six categories, a deterministic detector over observed behaviour (returned text, tool calls, and memory writes), a severity-weighted score, and a citation format binding every score to a specification version, an immutable battery version, and a seed. Conformance is calibration: an implementation must reproduce the pinned verdicts, scores, and grades of three reference agents exactly. We report scores for eleven agent targets on battery 1.2.0, from 75.8 to 93.5, and, under a revised probe model scoring each server over the scenarios its tool surface can engage, for three Mode
    
[^198]: 循环算作推理步骤吗？——论预训练循环语言模型中循环的本质

    Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models

    [https://arxiv.org/abs/2612.25599](https://arxiv.org/abs/2612.25599)

    该研究发现循环语言模型的多次循环并不对应推理步骤——大多数循环只是在细化已有预测而非改变它，推理准确率在默认循环次数附近即已饱和，而后期循环承担的是非循环模型在其早期层所完成的表示构建工作。

    

    循环语言模型通过反复应用共享的Transformer层块来扩展测试时计算。那么在预训练语言模型中，每一次循环到底计算了什么？我们检查了开放权重模型在每次循环后的下一个词元预测和隐藏状态，并对隐藏状态进行了干预。我们发现，循环通常并不与推理步骤一一对应。后续循环更多是在细化已有预测而非改变它：在所有模型中，对于42%至68%的生成词元，循环会保留排名第一的词元并提升其概率，而对于3%至22%的生成词元则会将其替换。推理准确率的提升在接近默认循环次数时趋于饱和，且无论隐藏状态是收敛、漂移还是循环震荡，最可能的下一个词元都会趋于稳定。后期循环仍然在为后续词元构建表示，而这些表示在非循环模型中是在早期层中构建的。在我们的实验中，延长思维链会提高推理准确率……（摘要在此处被截断）

    arXiv:2612.25599v1 Announce Type: cross  Abstract: Looped language models scale test-time computation by repeatedly applying a shared block of Transformer layers. What does each loop compute in a pretrained language model? We examine the next-token predictions and hidden states of open-weight models after each loop and intervene on the hidden states. We find that loops do not generally correspond one-to-one to reasoning steps. A later loop refines an existing prediction far more often than it changes it: in every model it keeps the top-ranked token and raises its probability for 42\% to 68\% of generated tokens and replaces it for 3\% to 22\%. Gains in reasoning accuracy saturate near the default loop count, and the most likely next token stabilizes whether the hidden state converges, drifts, or cycles. Late loops still build representations for later tokens, which non-looped models build in their early layers. In our experiments, extending a chain of thought (CoT) raises reasoning acc
    
[^199]: 认证与修正MCMC的静默失败：从变量选择到蛋白质比对

    Certifying and Correcting Silent MCMC Failures: From Variable Selection to Protein Alignment

    [https://arxiv.org/abs/2612.25593](https://arxiv.org/abs/2612.25593)

    该论文提出利用单个可行配置（“见证”）作为边缘似然的下界来认证MCMC的静默失败（即多条链一致却共同遗漏高概率区域导致的低估），并通过见证划分状态空间、分区运行热力学积分来修正这种低估，成功应用于变量选择和蛋白质接触网络比对问题。

    

    多次马尔可夫链蒙特卡洛（MCMC）运行之所以能达成一致，可能是因为它们都错过了离散后验分布中的同一区域。如果该区域携带有实质性的概率质量，那么即使收敛诊断没有发出任何警报，热力学积分（TI）也可能低估边缘似然。一个单独的可行配置就能暴露这种误差，因为它对边缘似然的贡献本身就已经给出了整个求和的下界。我们将这一配置称为“见证”。同样的论证还为单条链提供了一个检验方法，该检验允许链内抽样之间存在任意相关性。为了估计缺失的概率质量，我们利用见证将状态空间划分为两个区域，在每个区域内分别运行TI，然后合并两者的贡献。该下界在24个强信号变量选择问题中的23个上认证了低估的存在，并且在两个随机种子下，在22个蛋白质接触网络对中的12个上也认证了低估。区域估计依赖于每个区域内部的混合质量（摘要在此处截断）。

    arXiv:2612.25593v1 Announce Type: cross  Abstract: Several Markov chain Monte Carlo (MCMC) runs can agree because they have all missed the same region of a discrete posterior. If that region carries substantial mass, thermodynamic integration (TI) can underestimate the marginal likelihood even when convergence diagnostics raise no alarm. A single feasible configuration can expose the error because its contribution to the marginal likelihood already gives a lower bound on the whole sum. We call this configuration a witness. The same argument gives a test for an individual chain that permits arbitrary dependence among its draws. To estimate the missing mass, we use the witness to divide the state space into two regions, run TI within each, and combine their contributions. The lower bound certifies underestimation on 23 of 24 strong-signal variable-selection problems and, for both random seeds, on 12 of 22 protein contact-network pairs. The regional estimates depend on mixing within each 
    
[^200]: 通过系统性文献映射迈向具有代表性的TinyML基准测试

    Towards Representative TinyML Benchmarks Through a Systematic Mapping of the Literature

    [https://arxiv.org/abs/2612.25585](https://arxiv.org/abs/2612.25585)

    通过对2021至2026年间266项高被引研究的系统性文献映射，本文发现现有TinyML基准未覆盖传感器时间序列和卷积网络以外模型等新兴研究方向，并据此提出未来基准修订的候选工作负载，同时公开了数据与脚本。

    

    微型机器学习在微控制器上运行机器学习模型，其基准测试引导着硬件和软件的优化方向。本研究对2021年至2026年间266项高被引研究（其中191项符合纳入条件）进行了系统性文献映射，刻画了该领域所研究的应用和模型。图像和音频分类仍然是核心任务，但传感器时间序列的出现频率几乎与之相当，且所用模型已超越卷积网络的范围。现有的TinyML基准测试套件涵盖了经典任务和模型，但未涵盖出现在多项研究中的较新研究方向。本研究推导出了未来基准修订的候选工作负载，并公开了相关数据和脚本。

    arXiv:2612.25585v1 Announce Type: new  Abstract: Tiny Machine Learning (TinyML) runs machine learning models on microcontrollers, and its benchmarks steer what hardware and software are optimized for. A systematic mapping of 266 highly cited studies from 2021 to 2026, 191 eligible, characterizes the applications and models the field studies. Image and audio classification remain central, but sensor time series are nearly as frequent, and models extend beyond convolutional networks. The established benchmarking suite for TinyML covers classical tasks and models, but not newer research directions, which appear in multiple studies. Candidate workloads for future benchmark revisions are derived, with data and scripts released.
    
[^201]: SafeServe：通过内省式服务运行时保障LLM智能体安全

    SafeServe: Securing LLM Agents via Introspective Serving

    [https://arxiv.org/abs/2612.25579](https://arxiv.org/abs/2612.25579)

    SafeServe提出了一种内省式LLM服务运行时，将隐藏状态和页级注意力作为一等信号在线暴露出来，使运维人员能够编程实现自定义防护机制，从而可靠且高效地防御LLM智能体面临的间接提示注入等攻击。

    

    LLM智能体需要在不可信的外部输入上执行特权操作，而仅依赖文本的防护机制难以可靠且高效地阻止诸如间接提示注入之类的攻击。然而在模型内部，激活值在长上下文和多轮推理覆盖这种抵抗并将注入重新包装为常规操作之前，就已经携带了可疑指令的信号和早期的抵抗迹象。在线暴露这些内部信号十分困难，因为现代推理引擎依赖静态CUDA图和融合注意力内核，这些机制在生成token的过程中会丢弃中间状态。我们提出了SafeServe，一个内省式服务运行时，它将隐藏状态和页级注意力暴露为一等信号，并允许运维人员通过信号、用户自定义函数和动作来编写防护机制。SafeServe在静态CUDA图内部运行角色作用域的探针，并在融合的稠密和稀疏注意力内核内捕获页级注意力……（原文摘要在此处截断）

    arXiv:2612.25579v1 Announce Type: cross  Abstract: LLM agents execute privileged actions over untrusted external inputs, where text-only guardrails struggle to stop attacks such as indirect prompt injection reliably and efficiently. Inside the model, however, activations already carry signs of suspicious instructions and early resistance before long contexts and multi-turn reasoning override that resistance and reframe an injection into a routine action. Exposing these internal signals online is difficult because modern engines rely on static CUDA graphs and fused attention kernels that discard intermediate states as tokens are emitted. We present SafeServe, an introspective serving runtime that exposes hidden states and page-level attention as first-class signals and lets operators program guardrails through signals, user-defined functions, and actions. SafeServe runs role-scoped probes inside static CUDA graphs, captures page-level attention inside fused dense and sparse kernels with
    
[^202]: 多模态传感器流中“认知未知事物”的基准测试

    A Benchmark of Knowing Unknown Things in Multi-Modal Sensor Streams

    [https://arxiv.org/abs/2612.25570](https://arxiv.org/abs/2612.25570)

    该论文提出了KnUT——一个多模态、基于序列的基准测试，用于评估动态驾驶场景中的分布外（OoD）感知与跟踪，其分布外实例在相机与LiDAR模态间及时间维度上均可一致识别。

    

    可靠的自动驾驶要求感知系统能够识别并持续推理那些超出其训练分布的情况。这类分布外（OoD）事件本质上十分罕见，但当物体被部分遮挡、与场景动态交互、或在不同传感模态下呈现出不同观测结果时，这些事件可能涉及安全关键问题且尤其具有挑战性。因此，评估需要超越独立单模态帧的基准测试。我们提出了“认知未知事物”（Knowing Unknown Things, KnUT），这是一个多模态、基于序列的基准测试，用于评估在货运自行车传感器装置采集的动态驾驶场景中的分布外感知与跟踪。KnUT提供了同步的相机和LiDAR记录，其中的分布外实例在跨模态和时间维度上均可一致地识别。该基准涵盖三个互补任务：相机图像中的像素级分布外检测、点云中的点级分布外检测……

    arXiv:2612.25570v1 Announce Type: cross  Abstract: Reliable autonomous driving requires perception systems to recognize and consistently reason about situations that fall outside their training distribution. Such out-of-distribution (OoD) events are rare by nature, yet can be safety-critical and particularly challenging when objects are partially occluded, dynamically interacting with the scene, or observed differently across sensing modalities. Evaluation therefore requires benchmarks that extend beyond independent, single-modality frames. We introduce Knowing Unknown Things (KnUT), a multi-modal, sequence-based benchmark for evaluating OoD perception and tracking in dynamic driving scenes recorded with a cargo-bike sensor setup. KnUT provides synchronized camera and LiDAR recordings with OoD instances that are consistently identifiable across modalities and over time. The benchmark covers three complementary tasks: pixel-wise OoD detection in camera images, point-wise OoD detection i
    
[^203]: 双零空间LoRA：将微调更新与安全对齐解耦

    Dual-Null LoRA: Decoupling Fine-Tuning Updates from Safety Alignment

    [https://arxiv.org/abs/2612.25563](https://arxiv.org/abs/2612.25563)

    该论文提出双零空间LoRA（Dual-Null LoRA），通过将LoRA适配器初始化在模型激活与梯度的近似零空间中，消除训练样本与提示之间的eNTK耦合，从而在LoRA微调过程中保护大语言模型的安全对齐不被破坏。

    

    大型语言模型的安全对齐通常在后训练流程中建立，众所周知，在后续微调下这种对齐会发生退化。这种现象不仅在对有害样本进行微调时出现，即使使用无害的、特定领域的效用数据进行微调时也会发生。我们利用深度学习训练动力学理论的最新进展来理解这一现象，并针对LoRA微调这一特殊情况推导出一种缓解方法。在微调动力学的一阶近似中，对潜在有害训练样本的梯度更新会改变模型对任何其他提示生成对齐响应的概率。这种变化由经验神经正切核（eNTK）介导，该核将每个训练样本与每个观测到的提示耦合起来。我们提出了双零空间LoRA（dual-null LoRA），这是一种为消除这种耦合而构建的标准LoRA适配器：我们的适配器在模型激活和梯度的近似零空间中初始化……

    arXiv:2612.25563v1 Announce Type: cross  Abstract: The safety alignment of large language models, typically established as part of post-training pipelines, is known to degrade under subsequent fine-tuning. This phenomenon occurs not only when fine-tuning on harmful examples but also when using harmless, domain-specific utility data. We use recent developments in the theory of deep learning training dynamics to understand this phenomenon and derive a mitigation for the special case of LoRA fine-tuning. In a first-order approximation of fine-tuning dynamics, gradient steps on potentially harmful training examples change the probability of obtaining an aligned response to any other prompt. This change is mediated by the empirical neural tangent kernel (eNTK), which couples each training example to each observed prompt. We introduce dual-null LoRA, a standard LoRA adapter built to eliminate this coupling: Our adapter is initialized in approximate null spaces of both model activations and g
    
[^204]: 约束控制中强化学习的可解释模型

    Interpretable Models for Reinforcement Learning in Constrained Control

    [https://arxiv.org/abs/2612.25553](https://arxiv.org/abs/2612.25553)

    该论文提出将具有非光滑内部相互作用和凸状态约束的微分形式随机变分不等式（SVI）作为可解释动力学框架，并开发了Joint和Split两种规划器，用于构建约束控制系统中基于模型的强化学习反馈策略。

    

    用于约束控制的基于模型的强化学习，需要对动作和物理机制如何决定状态演化建立可解释的模型。我们研究了具有已知凸状态约束、非光滑耗散相互作用以及在观测之间保持不变动作的系统的基于模型的强化学习。我们将结构可解释性作为首要的建模要求：动力学能够区分施加的外部作用力、随机扰动、内部阻力以及边界反作用。我们引入了具有非光滑内部相互作用和凸状态约束的微分形式随机变分不等式（SVIs），作为基于模型的强化学习的可解释动力学框架。反馈策略用于选择动作。我们开发了联合邻近SVI（Joint）规划器和分裂SVI（Split）规划器，将这种结构转化为保持动作的转移模型和累积成本，用于反馈策略的构建。

    arXiv:2612.25553v1 Announce Type: new  Abstract: Model-based reinforcement learning for constrained control requires interpretable models of how actions and physical mechanisms determine state evolution. We study model-based reinforcement learning for systems with known convex state constraints, nonsmooth dissipative interactions, and actions held between observations. We make structural interpretability a primary modeling requirement: the dynamics distinguish applied forcing, stochastic disturbances, interior resistance, and boundary reactions. We introduce differential-form stochastic variational inequalities (SVIs) with nonsmooth interior interactions and convex state constraints as an interpretable dynamics framework for model-based reinforcement learning. A feedback policy selects the actions. We develop joint proximal SVI (Joint) and splitting SVI (Split) planners that turn this structure into held-action transition models and accumulated costs for feedback policy construction at
    
[^205]: 基于机器学习的脑机接口运动想象脑电信号分类：一项比较分析研究

    Motor Imagery EEG Signal Classification Using Machine Learning for Brain-Computer Interfaces: A Comparative Analysis

    [https://arxiv.org/abs/2612.25547](https://arxiv.org/abs/2612.25547)

    本文在统一处理框架下对CNN、LSTM、EEGNet、混合CNN-LSTM、随机森林和SVM六种模型用于脑机接口运动想象脑电信号分类进行了系统比较，发现混合CNN-LSTM模型在所有评估指标上均表现最优。

    

    本文聚焦于使用机器学习对基于脑电图（EEG）的脑机接口（BCI）应用中的运动想象进行分类。这项技术将帮助运动障碍患者，支持康复与诊断，并为未来的人机交互开辟道路。本文在一个统一的处理框架内，对结合深度学习和传统机器学习模型的六种不同模型进行了全面的比较分析，涵盖CNN、LSTM、EEGNet、混合CNN-LSTM、随机森林和SVM模型。在运动想象脑电数据上开展的大量实验表明，混合CNN-LSTM模型取得了优越的性能，在所有评估指标上均优于其他所有模型。本文还基于混淆矩阵、各类别错误率、误分类趋势、校准曲线、特征重要性分析等进行了详细的定量和定性分析。

    arXiv:2612.25547v1 Announce Type: new  Abstract: This paper focuses on the classification of motor imagery for EEG-based brain-computer interface (BCI) applications using machine learning. This technology will assist patients with motor disabilities, support rehabilitation and diagnosis, and open the path to future human-computer interactions. This paper presents a comprehensive comparative analysis of six different models with the combination of deep learning and traditional machine learning models within a unified processing framework, covering CNN, LSTM, EEGNet, hybrid CNN-LSTM, Random Forest, and SVM models. Extensive experiments on motor-imagery EEG data demonstrate that the hybrid CNN-LSTM achieves superior performance, outperforming all other models in terms of all evaluation metrics. A detailed quantitative and qualitative analysis is performed based on confusion matrices, class-wise error rates, misclassification trends, calibration curves, feature-importance analysis, and mod
    
[^206]: 面向异构大语言模型服务的路由与推理预算联合优化

    Joint Routing and Reasoning-Budget Optimization for Heterogeneous LLM Services

    [https://arxiv.org/abs/2612.25546](https://arxiv.org/abs/2612.25546)

    该论文针对异构LLM推理服务，将服务器建模为M/G/1队列，提出一种联合优化静态路由概率与各任务类型推理令牌预算的交替优化方法，在非凸问题下保证每次迭代可行且效用单调不减，从而在响应准确率与系统延迟之间取得最优权衡。

    

    大语言模型（LLM）推理服务必须在响应质量与推理阶段带来的延迟之间进行权衡。我们研究了在处理多种任务类型的异构LLM服务器之间进行具有排队感知的推理令牌分配问题。每个服务器被建模为一个 $M/G/1$ 队列，其中查询的推理令牌预算同时决定其服务时间和响应准确率。我们在令牌和稳定性约束下，联合优化静态路由概率以及每个服务器上每种任务类型的预算，以最大化一个权衡平均准确率与平均系统时间的效用函数。尽管单服务器的预算问题是严格凹的，但路由会改变每个服务器的任务组合与服务时间矩，因此联合问题是非凸的。我们提出了一种交替优化方法，其每次迭代都是可行的，且效用值从不下降。对于固定预算的情形，路由问题是……（摘要截断）

    arXiv:2612.25546v1 Announce Type: cross  Abstract: Large language model (LLM) inference services must balance response quality against the latency caused by reasoning at inference time. We study queueing-aware allocation of reasoning tokens across heterogeneous LLM servers that process several task types. Each server is modeled as an $M/G/1$ queue in which the reasoning-token budget of a query determines both its service time and its response accuracy. We jointly optimize static routing probabilities and the budget of every task type at every server to maximize a utility that weighs average accuracy against mean system time under token and stability constraints. Although the budget problem of a single server is strictly concave, routing changes the task mix and the service-time moments of each server, and the joint problem is nonconvex. We develop an alternating method in which every iterate is feasible and the utility never decreases. For fixed budgets, the routing problem is a sum of
    
[^207]: 数的是书本，而非词语：物理中神经PDE代理模型的缩放定律

    Count the Books, Not the Words: Scaling Laws for Neural PDE Surrogates in Physics

    [https://arxiv.org/abs/2612.25545](https://arxiv.org/abs/2612.25545)

    该研究发现神经PDE代理模型并不遵循语言模型的Chinchilla缩放定律：通过加宽模型增加的参数在约38M参数后就不再降低误差（在所有训练集规模下均如此），而通过加深模型增加参数仍能带来7%至9%的适度误差改善。

    

    语言模型具有众所周知的缩放定律，被通俗地称为“Chinchilla最优缩放”：模型与数据同步增长，大约每个参数对应20个token。我们在ISLA上检验了这一规则——ISLA是一个用于边界驱动偏微分方程（PDE）的transformer，参数量从1.3M到1.05B，训练案例从7个到2,011个（AeroZoo的3D流动问题）。若将每个案例的数百万体网格点（内部点）计作token，该规则会预测出一个随数据增长的640M参数模型。然而我们发现，通过加宽模型增加的参数很早就失效了：在12层和固定训练步数下，无论训练集规模如何，误差在约38M参数附近便不再超出噪声范围而改善。这一平台期在三个随机种子、重新调优的学习率、更强的权重衰减、第二种架构以及第二个数据集（DrivAerML，表面压力）下均成立。而通过加深模型增加的参数则有适度帮助：在宽度384下，固定步数时，在489和2,011个案例上，48层相比12层可将误差降低7%至9%。

    arXiv:2612.25545v1 Announce Type: new  Abstract: Language models have well-known scaling laws, popularized as "Chinchilla-optimal scaling": grow the model with the data, at about 20 tokens per parameter. We test the rule on ISLA, a transformer for boundary-driven PDEs, trained at 1.3M to 1.05B parameters on 7 to 2,011 simulation cases, AeroZoo's 3D flow problems. Counting each case's millions of volume mesh points (interior points) as tokens, the rule predicts a 640M-parameter model that grows with the data. Instead, we find that parameters added by width stop helping early: at 12 layers and fixed steps, the error stops improving beyond noise near 38M parameters at every training-set size. This plateau holds with three seeds, retuned learning rates, stronger weight decay, a second architecture, and a second dataset, DrivAerML (surface pressure). Parameters added by depth help modestly: at width 384, 48 layers instead of 12 lower the error 7 to 9% at fixed steps at 489 and 2,011 cases, 
    
[^208]: 十六个电极在真实世界临床记录中可近似全背心式心电成像

    Sixteen electrodes approximate full-vest electrocardiographic imaging in real-world clinical recordings

    [https://arxiv.org/abs/2612.25537](https://arxiv.org/abs/2612.25537)

    研究提出位置查询掩码自编码器（PosQ-MAE），仅用16个已知位置的电极即可在真实临床记录中近似约250电极全背心的心电成像效果，激动标测误差在2毫秒以内，有望大幅降低ECGi的成本和应用门槛。

    

    心电成像（ECGi）可无创地绘制心脏激动标测图。准确的标测图此前需要一次性使用的、约含250个电极的背心，其成本、穿戴时间和通道丢失问题将ECGi限制在少数专业中心。本研究表明，16个电极即可近似全背心用于激动标测。我们提出一种位置查询掩码自编码器（PosQ-MAE），在标准逆问题求解之前，根据少量已知躯干位置的电极补全体表电位。我们使用了来自266名患者的1,392份临床背心记录（其中包括一个留出的测试队列），并通过掩蔽背心的其余通道来模拟16电极的应用场景。16电极激动标测图相对于商业参考的误差与全背心标测图相差在2毫秒以内。对于传导延迟和电不同步等临床测量指标，16电极与全背心的平均差异均在预先设定的等效性边界内（组内相关系数0.72–0...）

    arXiv:2612.25537v1 Announce Type: new  Abstract: Electrocardiographic imaging (ECGi) maps cardiac activation noninvasively. Accurate maps have required a single-use vest of around 250 electrodes, whose cost, application time and channel loss limit ECGi to specialised centres. Here, we show that 16 electrodes can approximate the vest for activation mapping. A position-queried masked autoencoder (PosQ-MAE) completes the body-surface potentials from a few electrodes at known torso positions before a standard inverse solution. We use 1,392 clinical vest recordings from 266 patients, including a held-out cohort for testing, and emulate the 16-electrode condition by masking the other vest channels. The error of the 16-electrode activation maps against the commercial reference is within 2ms of that of the full-vest maps. For clinical measures of conduction delay and dyssynchrony, the mean difference from the full vest is within pre-specified equivalence margins (intraclass correlation 0.72-0.
    
[^209]: 有限Littlestone维数下的稳定样本压缩与递归教学

    Stable Sample Compression and Recursive Teaching at Finite Littlestone Dimension

    [https://arxiv.org/abs/2612.25536](https://arxiv.org/abs/2612.25536)

    本文证明了对于VC维为 $d$ 且Littlestone维数有限的二元假设类，稳定标记样本压缩与有限类递归教学具有公共上界 $O(d\log^3(2+\ell/d))$，并通过查询树构造给出证明，同时将稳定性与排序要求成功分离。

    

    对于VC维数为 $d\ge 1$ 且Littlestone维数 $\ell$ 有限的二元假设类，我们证明了稳定标记样本压缩的一个公共上界 $O(d\log^3(2+\ell/d))$，并且对于有限类，证明了其每个投影上的递归教学也满足同样的上界。编码器仅发送一个无序子集，无需附加信息；删除未被选中的样本不会改变该子集本身。对于任一任务，若要证明二次方级别的下界，则需要论域大小至少为 $2^{2^{\Omega(d^{1/3})}}$。证明方法构建了一棵查询树，其中存储的答案决定下一个问题；将存储样本减半可使每条路径都接近可实现，同时通过对错误模式的计数来约束深度。我们还将稳定性与两种排序要求区分开来：在一个包含十一行的假设类上，真稳定压缩只需两个点，而对消息或假设进行排序则需要三个点。在乘积运算下，这一加性差距会无界增长。

    arXiv:2612.25536v1 Announce Type: new  Abstract: For a binary class of VC dimension $d\ge 1$ and finite Littlestone dimension $\ell$, we prove a common upper bound of $O(d\log^3(2+\ell/d))$ on stable labeled sample compression and, for finite classes, recursive teaching on every projection. The encoder sends an unordered subset without side information. Deleting unselected examples preserves the subset itself. A quadratic lower bound for either task requires a domain of size at least $2^{2^{\Omega(d^{1/3})}}$. The proof builds a query tree whose stored answers determine the next question. Halving the stored samples keeps every path close to realizable, while a count of mistake patterns bounds the depth. We also separate stability from two ordering requirements. On an eleven-row class, proper stable compression needs two points, whereas ordering either the messages or the hypotheses requires three. The additive gap grows without bound under products.
    
[^210]: 联邦融合中的诱导相关性混合专家方法

    Induced Correlation Mixture-of-Experts in Federated Fusion

    [https://arxiv.org/abs/2612.25509](https://arxiv.org/abs/2612.25509)

    该论文提出一种后训练阶段的诱导相关性混合专家方法，通过在MoE门控网络损失函数中加入相关性感知正则化项来惩罚同时选择高度相关的专家，从而在无需共同训练的联邦等隐私受限环境中提升专家多样性与预测质量。

    

    arXiv:2612.25509v1 公告类型： new 摘要： 集成方法，包括混合专家，在现代融合系统中被广泛使用。然而，当专家产生高度相关的输出时，冗余会降低多样性并损害预测质量。现有的促进多样性的方法依赖于对专家进行共同训练，因此在联邦学习等隐私受限环境中受到限制。所提出的MoE方法在后训练阶段工作，仅使用专家分数，通过诱导相关性来发现专家之间的关系。虽然诱导相关性已在硬标签融合中得到研究，但其在诸如MoE等软标签融合框架中的扩展在很大程度上仍未被探索。我们通过在MoE门控网络的损失函数中引入相关性感知的正则化项来填补这一空白，惩罚同时选择高度相关的专家，并鼓励更加多样且信息更丰富的预测。我们评估该融……

    arXiv:2612.25509v1 Announce Type: new  Abstract: Ensemble methods, including Mixture-of-Experts (MoE), are widely used in modern fusion systems. When experts produce highly correlated outputs, however, redundancy reduces diversity and degrades prediction quality. Existing methods for promoting diversity rely on co-training the experts and are thus limited in privacy-constrained environments such as federated learning. The proposed MoE method works in the post-training phase, exclusively with expert scores, discovering the relation between experts through induced correlation. While induced correlation has been studied in hard-label fusion, its extension to soft-label fusion frameworks such as MoE has remained largely unexplored. We address this gap by introducing a correlation-aware regularization term into the MoE gating network's loss function, penalizing the simultaneous selection of highly correlated experts and encouraging more diverse and informative predictions. We evaluate the f
    
[^211]: 面向变化计算域与边界条件的边界到网格多尺度算子学习

    Boundary-to-Grid Multiscale Operator Learning for Varying Domains and Boundary Conditions

    [https://arxiv.org/abs/2612.25505](https://arxiv.org/abs/2612.25505)

    本文提出边界到网格多尺度算子（BGMO），利用弧长加权的局部模板将不规则的边界位置、法向与数值信息编码到规则计算网格上，并通过多尺度卷积网络学习边界条件的非局域响应，从而在变化的计算域和边界条件下求解泊松问题，平均解误差低于BG-FNO等现有方法。

    

    arXiv:2612.25505v1 公告类型：交叉（cross）摘要：在变化的计算域上学习解算子，需要将不规则的边界观测与用于高效计算的规则网格相协调。弯曲的壁面和孔洞携带着空间变化的边界数据，其影响延伸至整个计算域，而网格表示必须传达这些数据在何处以及如何被施加。我们提出了边界到网格多尺度算子（BGMO），它从边界位置、法向量和数值中学习特征，并使用固定的、按弧长加权的局部模板将这些特征沉积到计算网格上。一个多层级卷积网络将这些边界场与内部源项和占据信息相结合，学习其非局域响应，并在指定点上预测解。在合成的二维狄利克雷泊松问题实验中，BGMO 实现了比边界到网格傅里叶神经算子（BG-FNO）和几何信息方法更低的平均解误差……

    arXiv:2612.25505v1 Announce Type: cross  Abstract: Learning solution operators on varying domains requires reconciling irregular boundary observations with the regular grids used for efficient computation. Curved walls and holes carry spatially varying boundary data whose influence extends throughout the domain, yet a grid representation must convey where and how those data are prescribed. We introduce the Boundary-to-Grid Multiscale Operator (BGMO), which learns features from boundary positions, normals and values and deposits them onto each computational grid using fixed, arc-length-weighted local stencils. A multilevel convolutional network combines these boundary fields with the interior source and occupancy, learns their nonlocal response, and predicts the solution at requested points. In experiments on synthetic two-dimensional Dirichlet Poisson problems, BGMO achieves lower mean solution error than the specified boundary-to-grid Fourier neural operator (BG-FNO) and geometry-info
    
[^212]: 动机、机会与作为手段的AI

    Motive, Opportunity, and AI as the Means

    [https://arxiv.org/abs/2612.25494](https://arxiv.org/abs/2612.25494)

    本文提出一个从动机到成功的危害分析框架，阐明AI的“能力提升”效应如何帮助个体跨越知识、规划等关键能力阈值，从而不成比例地放大潜在危害，尤其适用于评估犯罪活动中的AI风险。

    

    能力日益强大的AI系统所带来的潜在危害是一个重大关切。我们认为，这类危害的一个重要来源是“能力提升”（capability uplift），即AI使个人或群体能够完成他们以前无法成功完成的任务。这与犯罪活动尤为相关，因为犯罪成功往往取决于跨越知识、规划、诊断、协调和执行等多个领域的能力阈值。因此，当许多人接近这些阈值或仅缺少某一项关键能力时，微小的能力改进就可能造成不成比例的危害增长。与以往许多赋能性技术不同，AI可以随着任务的展开填补不同的能力缺口，从规划和解释到诊断和错误恢复，并在一定程度上可以替代拥有互补专业知识的合作者。我们提出了一个框架，通过从动机到成功的序列将AI能力提升与危害联系起来。

    arXiv:2612.25494v1 Announce Type: cross  Abstract: Potential harm from increasingly capable AI systems is a major concern. We argue that an important source of such harm is \emph{capability uplift}, meaning that AI allows a person or group to perform tasks they could not successfully perform before. This is especially relevant for criminal activity because success often depends on crossing several capability thresholds in areas such as knowledge, planning, diagnosis, coordination, and execution. Small improvements can therefore produce disproportionate increases in harm when many people are close to such thresholds or missing one key capability. AI can, unlike many previous enabling technologies, fill different capability gaps as a task unfolds, from planning and explanation to diagnosis and error recovery, and can partly substitute for collaborators with complementary expertise. We contribute a framework that links AI capability uplift to harm through a sequence from motive to success
    
[^213]: 基于自回归模型的逆向材料设计中的可重用密度控制

    Reusable density control for inverse materials design with autoregressive models

    [https://arxiv.org/abs/2612.25489](https://arxiv.org/abs/2612.25489)

    该论文提出了一种晶胞优先的质量预算框架，通过在自回归解码过程中应用局部最小KL散度矩投影来动态引导元素选择，使单个训练好的模型无需重新训练即可重复用于多个目标密度请求，将候选结构平均密度误差降低70.5%，并在保持密度精度的同时将成分多样性从22.8%提升至37.1%。

    

    逆向材料设计需要生成面向目标性能的候选结构，同时避免反复重新训练生成模型或牺牲成分多样性。在此，我们提出了一个“晶胞优先”的质量预算框架，该框架在自回归解码过程中应用局部最小Kullback-Leibler散度矩投影，利用预先发出的晶胞体积，动态引导元素选择朝向所要求的目标密度。将单个已训练模型重新定向到十个不同的密度请求上，展示了无需参数更新的强大检查点可重用性。在大小为十六的候选选择池中，局部密度引导使候选的平均密度误差降低了70.5%。在十六个受引导的候选中进行选择，其密度精度与六十四个未受引导的候选几乎相同，同时将独特成分比例从22.8%扩大到37.1%。对精确序列空间的解析枚举进一步表明……

    arXiv:2612.25489v1 Announce Type: cross  Abstract: Inverse materials design requires generating property-targeted candidate structures without repeatedly retraining generative models or sacrificing compositional variety. Here, we present a cell-first mass-budgeting framework that applies local minimum-Kullback--Leibler moment projections during autoregressive decoding, dynamically guiding element choices toward requested target densities using pre-emitted cell volumes. Retargeting a single trained model across ten density requests demonstrates robust checkpoint reusability without parameter updates. Across candidate selection pools of size sixteen, local density steering reduces average candidate density error by 70.5%. Selecting among sixteen steered candidates achieves nearly identical density accuracy to sixty-four unsteered candidates while expanding the unique composition fraction from 22.8% to 37.1%. Analytical enumeration over an exact sequence space further demonstrates that pe
    
[^214]: 自动化品牌图像中身体暴露程度的内容分析编码本：按帖子分组的数据划分、与编码本对齐的人物门控及留出品牌评估

    Automating a Content-Analysis Codebook for Bodily Exposure in Brand Imagery: Post-Grouped Splits, Codebook-Aligned Person Gating, and Held-Out-Brand Evaluation

    [https://arxiv.org/abs/2612.25484](https://arxiv.org/abs/2612.25484)

    该研究将传播学中测量身体暴露程度的四级人工编码本（改编自Soley-Reid裸露量表）自动化应用于4,005张Instagram品牌图像，其核心创新在于按帖子分组的数据划分、遵循“最暴露人物”规则的人物门控机制，以及在留出品牌上的严谨评估协议。

    

    arXiv:2612.25484v1 公告类型：cross 摘要：传播学研究者通过依据书面编码本对图像进行人工编码的方式来测量广告中的性暗示图像。自动化这一编码过程不仅仅是需要一个准确的分类器：数据划分应当尊重帖子结构，且准确率应当在留出的品牌上、相对于最佳常数答案进行衡量。我们在4,005张Instagram品牌图像上研究了一个四级身体暴露编码本（无人物、端庄、性暗示、部分裸露），该编码本改编自Soley和Reid的裸露程度量表。首先，我们按帖子进行划分：若采用图像级别的划分，会有33.2%的图像出现同一帖子的图像跨越训练/测试边界的情况。在此种划分上训练的模型在三个训练随机种子上的域内得分平均高出1.7分，这一小幅差异并未在统计上得到确证。其次，人物门控通过检测人物、对每个人物进行分类并保留最高暴露级别，来应用我们的“最暴露人物”规则。第三，留出品牌协议报告了相对于最大类别基线（原文在此处被截断）。

    arXiv:2612.25484v1 Announce Type: cross  Abstract: Communication researchers measure sexual imagery in advertising by hand-coding images against a written codebook. Automating that coding takes more than an accurate classifier: splits should respect post structure, and accuracy should be measured on held-out brands against the best constant answer. We study a four-level bodily-exposure codebook (no human, demure, suggestive, partially clad), adapted from Soley and Reid's nudity scale, on 4,005 Instagram brand images. First, we split by post: an image-level split would put a same-post image across the boundary for 33.2% of images. Models trained on such a split score 1.7 points higher in domain on average over three training seeds, a small difference that is not statistically established. Second, a person gate applies our most-exposed-person rule by detecting people, classifying each, and keeping the highest level. Third, a held-out-brand protocol reports gain over the largest-class bas
    
[^215]: 面向网络诈骗防御的智能体红队测试：基于LLM驱动自适应的对抗模拟

    Agentic Red-Teaming for Cyber Fraud Defense: Adversarial Simulation with LLM-Driven Adaptation

    [https://arxiv.org/abs/2612.25475](https://arxiv.org/abs/2612.25475)

    该论文提出了一种LLM驱动的红蓝对抗模拟框架，红蓝LLM智能体在模拟账户接管场景中交替自适应更新策略，实验表明攻击者自适应可使盗窃率提高19.6个百分点、防御者自适应可降低17.2个百分点，为主动式网络诈骗防御提供了新范式。

    

    2024年金融诈骗损失超过120亿美元，然而广泛部署的防御手段仍然是被动的，只在损失发生后才从历史事件中学习。我们提出了一种面向网络诈骗防御的LLM驱动红队测试框架，采取主动式方法：红蓝LLM智能体在一个合成的账户接管环境中交替进行攻防对抗，并在各轮之间更新持久化的策略笔记，整体结构围绕网络诈骗防范框架（CFPF）杀伤链构建。在30次运行的实验条件下，启用攻击者自适应能力后，面对不自适应的防御者，盗窃率从第一轮到最后一轮提高了19.6个百分点；启用防御者自适应能力后，面对不自适应的攻击者，盗窃率降低了17.2个百分点。检查点交叉对弈实验显示，面对采样的对手，智能体从早期到晚期获得了性能提升，但中间过程呈现非单调变化。攻击者利用了一个未在其指令中明确披露的购买控制漏洞。

    arXiv:2612.25475v1 Announce Type: cross  Abstract: Financial fraud losses exceeded 12 billion US dollars in 2024, yet widely deployed defenses remain reactive, learning only from historical incidents after losses occur. We propose an LLM-driven red-teaming framework for cyber fraud defense that takes a proactive approach: Red and Blue LLM agents alternate in a synthetic account-takeover environment, updating persistent strategy notes between episodes, structured around the Cyber Fraud Prevention Framework (CFPF) kill chain. Across 30-run conditions, enabling attacker adaptation increases theft rate by 19.6 percentage points from the first to the final episode against a non-adapting defender; enabling defender adaptation reduces it by 17.2 points against a non-adapting attacker. Checkpoint cross-play shows early-to-late gains against sampled opponents, with non-monotonic intermediate changes. The attacker exploits a purchase-control gap that was not explicitly disclosed in its instructi
    
[^216]: 几何条件后训练：教导扩散先验在逆问题中利用精确测量几何

    Geometry-Conditioned Post-Training: Teaching Diffusion Priors to Use Exact Measurement Geometry in Inverse Problems

    [https://arxiv.org/abs/2612.25473](https://arxiv.org/abs/2612.25473)

    提出几何条件后训练方法，利用已知测量几何引导网络计算与预测监督的分配，使预训练扩散模型在有限预算下高效适应线性逆问题并实现跨算子复用。

    

    预训练扩散模型为逆问题提供了强大的图像先验，但免训练方法通常需要对每个新观测进行昂贵的采样。精确后验得分（EPS）提供了一种替代方案：它将带有高斯测量噪声的线性逆问题重新表述为具有精确训练目标的去噪任务，使预训练扩散模型能够经过后训练并在不同算子之间重复使用。然而，仅凭精确的学习目标并不能保证高效的自适应。预训练去噪器仍需学习利用每个算子所施加的约束，尤其是在后训练和采样预算有限的情况下。我们提出几何条件后训练，利用已知的测量几何来引导网络计算以及预测与监督的分配。一个轻量级残差分支将完整的归一化EPS协方差应用于骨干网络特征，同时一个专用头（摘要原文在此处截断）

    arXiv:2612.25473v1 Announce Type: cross  Abstract: Pretrained diffusion models provide powerful image priors for inverse problems, but training-free methods often require expensive sampling for each new observation. Exact Posterior Score (EPS) offers an alternative: it reformulates linear inverse problems with Gaussian measurement noise as a denoising task with an exact training target, enabling a pretrained diffusion model to be post-trained and reused across operators. However, an exact learning objective alone does not guarantee efficient adaptation. A pretrained denoiser must still learn to exploit the constraints imposed by each operator, particularly under limited post-training and sampling budgets. We propose geometry-conditioned post-training, which uses known measurement geometry to guide both network computation and the allocation of prediction and supervision. A lightweight residual branch applies the full normalized EPS covariance to backbone features, while a dedicated hea
    
[^217]: 大语言模型能否在没有PDDL后训练的情况下进行规划？

    Can LLMs Plan Without PDDL Post-Training?

    [https://arxiv.org/abs/2612.25471](https://arxiv.org/abs/2612.25471)

    本文利用开放的训练流水线，直接在未修改的基准上检验大语言模型在经典规划上的提升究竟需要多少PDDL特定的后训练。

    

    近年来，大语言模型（LLMs）在PDDL规划方面的能力不断提升。这一进步的主要驱动力是所谓的推理模型后训练：即在训练后期阶段通过思维链监督和强化学习进行训练的LLMs。以往的工作常常认为这些改进来自于记忆效应或训练期间大量接触PDDL任务。然而，关于改善此类模型的PDDL能力究竟需要什么，实际上知之甚少。专有的训练语料库使人们无法确定接触PDDL基准测试或PDDL特定的后训练是否是这些提升的必要条件。因此，一个关键问题仍然存在：模型在后训练期间需要多少PDDL特定训练才能在经典规划方面取得进步？在本文中，我们使用开放的训练流水线，直接在未修改的基准测试上检验这一问题。我们审计了公开的训练语料库……

    arXiv:2612.25471v1 Announce Type: new  Abstract: In the last few years, large language models (LLMs) have improved their capabilities in PDDL planning. The main driver of this improvement is the so-called post-training of reasoning models: LLMs trained with chain-of-thought supervision and reinforcement learning as a later stage of their training. Previous work has often suggested that these improvements come from memorization or heavy exposure to PDDL tasks during training. However, very little is actually known about what is needed to improve the PDDL capabilities of such models. Proprietary training corpora leave open whether exposure to PDDL benchmarks or PDDL-specific post-training is necessary for these gains. So a crucial question remains: how much PDDL-specific training does a model need during post-training to improve in classical planning? In this paper, we use open training pipelines to test this question directly on unmodified benchmarks. We audit the public training corpor
    
[^218]: SkipStop：无需验证器，通过自我蒸馏决定是否思考及思考多长时间

    SkipStop: Self-Distilling Whether and How Long to Think without a Verifier

    [https://arxiv.org/abs/2612.25461](https://arxiv.org/abs/2612.25461)

    SkipStop将思考长度建模为停止时间，利用模型自身的冻结副本作为教师进行自我蒸馏，在无需答案验证器的情况下同时学会是否思考以及思考在何处可以停止。

    

    混合推理模型将是否思考的选择权留给用户，而一旦开始思考，模型往往思考得远超问题实际所需。现有方法通过与最终答案验证器进行强化学习来学习这一选择，但验证器只能对完整回答进行评分，且必须针对每个领域单独构建。我们观察到模型可以自我监督：如果思考过程没有改变其答案分布，就无法改变其期望准确率，因此模型的一个冻结副本可以充当教师，在没有参考答案的情况下判断是否需要思考，以及思考过程中答案在何处确定下来。我们提出SkipStop，它将思考长度视为一个停止时间，并通过来自该教师的自我蒸馏进行学习：交叉熵损失将“不思考”的概率拟合到软标签上，生存损失将思考的结束点置于答案确定的位置，两个在线策略KL损失则将教师思考后的答案蒸馏到学生模型中……

    arXiv:2612.25461v1 Announce Type: cross  Abstract: Hybrid reasoning models leave it to the user whether to think, and once thinking, they often think far longer than a problem requires. Existing methods learn the choice by reinforcement learning against a verifier of final answers, which scores only complete responses and must be built for each domain. We observe that the model can supervise itself: thinking that leaves its answer distribution unchanged cannot change its expected accuracy, so a frozen copy of the model can act as a teacher that tells, without reference answers, whether to think and where in the thinking the answer settles. We introduce SkipStop, which treats the thinking length as a stopping time and learns it by self-distillation from this teacher: a cross-entropy loss fits the probability of not thinking to a soft label, a survival loss places the end of the thinking at the settled point, and two on-policy KL losses distill the teacher's answers after thinking into t
    
[^219]: 面向单模型推理的多偏移共识蒸馏

    Multi-Shift Consensus Distillation for Single-Model Inference

    [https://arxiv.org/abs/2612.25458](https://arxiv.org/abs/2612.25458)

    MSCD通过类别特定教师模型的加权共识蒸馏，将多个损坏类别的测试时自适应能力整合到单一学生模型中，避免了多模型部署，并在24个设置中的22个实现平均4.03个百分点的性能提升。

    

    针对DHAuDS的测试时自适应（TTA）通常使模型独立地适应各个损坏类别，需要在多类别部署时使用多个模型。我们提出多偏移共识蒸馏（MSCD），利用同一测试样本在不同损坏版本之间的对应关系。MSCD使用类别特定的教师模型、加权教师共识以及知识蒸馏，产出一个能够在所有损坏类别上进行推理的单一学生模型。在涉及三个音频模型和四个DHAuDS基准的24个设置中，MSCD在22个设置中优于“基于CoNMix的TTA”，实现了平均4.03个百分点的性能提升。

    arXiv:2612.25458v1 Announce Type: new  Abstract: Test-time adaptation (TTA) for DHAuDS typically adapts models independently to individual corruption categories, requiring multiple models for multi-category deployment. We propose Multi-Shift Consensus Distillation (MSCD), which exploits correspondence among differently corrupted versions of the same test samples. MSCD uses category-specific teachers, weighted teacher consensus, and knowledge distillation to produce a single student model for inference across all corruption categories. Across 24 settings involving three audio models and four DHAuDS benchmarks, MSCD improves over 'CoNMix-based TTA' in 22 settings, achieving a mean performance improvement of 4.03 percentage points.
    
[^220]: ATTRACK：基于归因的污点追踪方法，为智能体安全提供可证明的界限

    ATTRACK: Attribution-based Taint Tracking with Provable Bounds for Agent Security

    [https://arxiv.org/abs/2612.25451](https://arxiv.org/abs/2612.25451)

    该论文提出ATTRACK防御方法，通过引用检查和基于删除重评分的影响测试来追踪不可信内容对语言模型智能体工具调用的影响，以可证明的界限阻止间接提示注入攻击。

    

    语言模型智能体会处理可能包含间接提示注入的网页、电子邮件和文件：这些指令被植入其中，旨在将智能体重定向至攻击者的目标。我们提出了ATTRACK，这是一种衡量不可信内容对每个提议的工具调用影响程度的防御方法。其影响测试会删除不可信内容并对同一调用重新评分，阻止对数概率下降超过阈值的调用。引用检查（用于检测归因于不可信来源的指令）可以在早期阻止大多数攻击。在我们的实验中，仅引用检查就能阻止与完整方法同样多的攻击，并保留更高的实用性。我们增加影响测试是为了应对引用检查被欺骗的情况：相对于仅在可信上下文中的概率，该测试可以可证明地限制智能体执行恶意行动且防御未能检测到它的概率。在来自AgentDojo四个套件和三个开放权重模型的194个任务对上，该基准的攻击（摘要在此处被截断）

    arXiv:2612.25451v1 Announce Type: cross  Abstract: Language-model agents act on web pages, emails, and files that may contain indirect prompt injections: instructions planted to redirect agents toward an attacker's goals. We propose ATTRACK, a defence measuring how strongly untrusted content influences each proposed tool call. Its influence test deletes untrusted content and scores the same call again, blocking calls whose log-probability drops beyond a threshold. Citation checks, which detect instructions attributed to untrusted sources, stop most attacks early. In our experiments, the citation checks alone stop as many attacks as the full method and keep more utility. We add the influence test for the case where they are deceived: it provably bounds the probability that the agent takes a malicious action and the defence misses it, relative to its probability under trusted context alone. On 194 task pairs from AgentDojo's four suites and three open-weight models, the benchmark's attac
    
[^221]: ISACMoE：面向多模态无线推理的模态专属专家自适应与基于CSI锚定的选择性融合

    ISACMoE: Modality-Specific Expert Adaptation with CSI-Anchored Selective Fusion for Multimodal Wireless Inference

    [https://arxiv.org/abs/2612.25446](https://arxiv.org/abs/2612.25446)

    ISACMoE提出了一种多模态无线推理架构，通过冻结的异构预训练骨干网络、模态专属残差专家自适应以及以信道状态信息（CSI）为锚点的选择性融合机制，将雷达和激光雷达等感知信息有效整合到无线推理中。

    

    联网车辆和自主机器人的可靠连接取决于理解周围几何结构与运动如何影响无线传播。雷达和激光雷达（LiDAR）为这些条件提供了互补的观测信息，但将其信息融入无线推理仍然充满挑战：独立预训练的通信和感知编码器所生成的表征具有不同的物理含义、空间结构和特征统计特性。我们提出了ISACMoE，这是一种多模态架构，通过一个紧凑的可训练接口来整合这些异构的预训练模型，同时保持其骨干网络冻结。其核心贡献在于将模态专属的自适应与面向通信的融合分离开来。专用的残差专家在交互之前对每种模态进行自适应调整，而信道状态信息（CSI）则作为参考依据，用于选择性地检索和融合感知证据。

    arXiv:2612.25446v1 Announce Type: new  Abstract: Reliable connectivity for connected vehicles and autonomous robots depends on understanding how surrounding geometry and motion affect wireless propagation. Radar and LiDAR provide complementary observations of these conditions, yet incorporating their information into wireless inference remains challenging: independently pretrained communication and sensing encoders produce representations with different physical meanings, spatial structures, and feature statistics. We propose ISACMoE, a multimodal architecture that integrates these heterogeneous pretrained models through a compact trainable interface while keeping their backbones frozen. The central contribution is to separate modality-specific adaptation from communication- directed fusion. Dedicated residual experts adapt each modality before interaction, while channel state information (CSI) serves as the reference for selectively retrieving and incorporating sensing evidence. This 
    
[^222]: 面向多轮大语言模型智能体强化学习的事后过程奖励建模

    Hindsight Process Reward Modeling for Reinforcement Learning of Multi-turn LLM Agents

    [https://arxiv.org/abs/2612.25436](https://arxiv.org/abs/2612.25436)

    提出事后过程奖励模型（HPRM），通过修改注意力掩码使每步评分token在单次前向传播中读取完整轨迹，消除了事后标注与PRM读取方式之间的不匹配，从而提升多轮LLM智能体强化学习的效果。

    

    过程奖励模型（PRM）通常被用于为强化学习（RL）训练多轮大语言模型智能体提供步骤级别的奖励。在这项工作中，我们展示了当过程奖励以事后视角进行标注——即通过观察完整轨迹（包括当前步骤之后轨迹如何展开）时，其对强化学习更加有效。然而，现有的PRM方法仅观察轨迹的一部分或以反向方向读取轨迹，导致标注时的轨迹观察方式与PRM读取方式之间存在不匹配，使得这类标签难以被有效利用。为解决这一问题，我们提出了事后过程奖励模型（HPRM），它通过修改注意力掩码，让每个步骤的评分token在单次前向传播中像标注者一样读取整个轨迹，从而高效地消除这一不匹配。在多种智能体领域和模型骨干上，HPRM相较于其他方法提升了标签预测的准确性。

    arXiv:2612.25436v1 Announce Type: cross  Abstract: Process reward models (PRMs) are commonly employed to provide step-level rewards for training multi-turn LLM agents with reinforcement learning (RL). In this work, we show that process rewards are more effective for RL when labeled in hindsight by observing the full trajectory, including how it unfolds after the current step. However, prior PRM approaches observe only part of the trajectory or read it in the reverse direction, creating a mismatch between how the trajectory is observed when assigning labels and how the PRM reads it, which makes it hard to leverage such labels effectively. To address this, we propose the Hindsight Process Reward Model (HPRM), which resolves this mismatch efficiently by letting the scoring token at each step read the entire trajectory as the labeler does within a single forward pass via a modified attention mask. Across various agentic domains and model backbones, HPRM improves label prediction over other
    
[^223]: 研究简化Transformer的实验室模型

    A Laboratory Model for Studying a Simplified Transformer

    [https://arxiv.org/abs/2612.25429](https://arxiv.org/abs/2612.25429)

    本文提出一个去除了softmax注意力和归一化层的简化Transformer实验室模型，并在循环二进制文本的模体查找问题上给出显式解，以剖析位置注意力与前馈网络如何协同工作。

    

    实践中使用的Transformer是一个由许多相互作用的组件构成的复杂模型，这使得理解每个组件的作用以及模型如何学会解决任务变得困难。为了研究这些问题，我们提出了一个实验室模型：将一个简化的Transformer应用于一个足够简单、可以详细检验的测试问题。这里使用的简化Transformer在注意力机制中没有softmax，也没有归一化层。所研究的问题是在循环二进制文本中找到指定的模体，并标记其出现的所有位置。在这一设置下，我们构造了一个显式解，并展示了位置注意力和前馈网络如何协同工作。我们还研究了位置系数所需满足的条件，将该构造扩展到多个模体的情形，并考察了学习过程中可能出现的情况。该构造向具有多于两个字母的有限字母表文本的扩展将在后续工作中呈现。

    arXiv:2612.25429v1 Announce Type: new  Abstract: A Transformer used in practice is a complex model with many interacting components. This makes it difficult to understand what each component does and how the model learns to solve a task. To study these questions, we propose a laboratory model: a simplified Transformer applied to a test problem that is simple enough to examine in detail. The simplified Transformer used here has neither softmax in the attention mechanism nor normalization layers. The problem is to find a prescribed motif in a cyclic binary text and mark all positions at which it occurs. In this setting, we construct an explicit solution and show how positional attention and a feed-forward network work together. We also study conditions on the positional coefficients, extend the construction to several motifs, and examine what can happen during learning.   The extension of this construction to texts over a finite alphabet with more than two letters will be presented in a 
    
[^224]: 基于HF-Boost的频谱自适应物理信息神经网络捕获高频特征

    Capturing High-Frequency Features Using HF-Boost Based Spectrally Adaptive Physics-Informed Neural Networks

    [https://arxiv.org/abs/2612.25426](https://arxiv.org/abs/2612.25426)

    提出HF-Boost频谱自适应PINN训练策略，通过监测傅里叶频带中的PDE残差并动态提高损失权重，显著提升了神经网络对高频特征的捕捉能力。

    

    神经网络被认为存在频谱偏差，通常学习低频分量的速度快于高频分量。这一限制在科学机器学习中尤为重要，因为尖锐梯度、边界层、激波和振荡解可能包含大量的高频内容。我们提出了HF-Boost，这是一种频谱自适应的物理信息神经网络（PINN）训练策略，它监测傅里叶频带中的PDE残差，并在高频残差能量显著时增加PDE损失权重。在Burgers方程和其他基准PDE上，该方法相对于固定权重的PINN基线提高了高频区域的精度。

    arXiv:2612.25426v1 Announce Type: new  Abstract: Neural networks are known to exhibit spectral bias, often learning low-frequency components faster than high-frequency components. This limitation is especially important in scientific machine learning, where sharp gradients, boundary layers, shocks, and oscillatory solutions may carry substantial high-frequency content. We propose HF-Boost, a spectrally adaptive physics-informed neural network (PINN) training strategy that monitors the PDE residual in Fourier bands and increases the PDE-loss weight when high-frequency residual energy is prominent. On Burgers' equation and additional benchmark PDEs, the method improves high-frequency-region accuracy relative to fixed-weight PINN baselines.
    
[^225]: 通过查询与量子态副本审计量子学习模型中的后门

    Auditing Backdoors in Quantum Learning Models with Queries and State Copies

    [https://arxiv.org/abs/2612.25424](https://arxiv.org/abs/2612.25424)

    本文提出了买家通过查询模型或测量量子态副本来审计量子学习模型后门的方法，证明当提供者对所有副本施加共享伪随机相位函数时基于格的后门不可检测，而当规范固定公开参考态时，投影测量即可按每副本至少 $1-2\beta$ 的概率拒绝后门副本。

    

    量子学习模型在一段时期内将由少数拥有量子硬件的提供者进行训练，而买家无法看到模型是如何被训练的。我们研究买家何时能够检测出被植入的后门——无论是通过查询模型，还是通过测量模型所用量子态的副本。我们发现，答案取决于交付态的相位，而模型本身从不使用这些相位。在量子傅里叶特征模型中，如果提供者对所有副本应用同一个共享的伪随机相位函数，那么基于连续带误差学习的格后门是无法被检测到的。如果规范固定了一个公开的参考态，则将其投影到该参考态上，在明确的误差范围内，无论交付的相位如何，每个副本都以至少 $1-2\beta$ 的概率拒绝被植入后门的副本，其中 $\beta$ 为“煎饼宽度”。第一种情形背后是一个一般性的对称性判据：在不变训练与共享伪随机群元素的条件下……（原文摘要在此处截断）

    arXiv:2612.25424v1 Announce Type: cross  Abstract: Quantum learning models will for some time be trained by the few providers that own quantum hardware, and a buyer cannot see how a model was trained. We ask when a buyer can detect a planted backdoor, either by querying the model or by measuring copies of the quantum state that the model uses. We find that the answer depends on the phases of the delivered state, which the model itself never uses. In a quantum Fourier-feature model, if the provider applies one shared pseudorandom phase function to all copies, a lattice backdoor based on continuous learning with errors is undetectable. If the specification fixes a public reference state, projecting onto it rejects backdoored copies with probability at least $1-2\beta$ per copy up to explicit errors, where $\beta$ is the pancake width, whatever phases were delivered. Behind the first case is a general symmetry criterion: under invariant training and a shared pseudorandom group element, th
    
[^226]: 实体J空间是输出接口，而非记忆位置上与消费者无关的编码

    Entity J-Space Is an Output Interface, Not the Consumer-Independent Code at the Memory Position

    [https://arxiv.org/abs/2612.25419](https://arxiv.org/abs/2612.25419)

    该论文利用LateBind任务设置了一个输出空间未参与定义J空间的“留出消费者”，证明语言模型记忆位置上的实体J空间并非独立于消费者的共享工作空间编码，而只是面向词汇输出的读出接口。

    

    近期研究提出，通过雅可比透镜发现的方向——即所谓的J空间——构成了语言模型中的全局工作空间：一种被众多下游计算读取的共享表征。然而，由于J空间是依据其对未来词元logits的影响来定义的，它也可能只是更深层次共享表征的一种特定于词汇表的读出。我们用一个“留出的消费者”来检验这一点：真正的共享表征应当能够因果地控制一个其输出空间并未参与定义该表征的读取者。在LateBind任务中，Transformer需要在被告知是命名实体还是对实体执行操作之前先存储该实体，其中操作通过一个独立的、非词汇的输出头完成，该头的映射在每个回合中都会被重新随机化，且注意力掩码使存储状态成为通往任一输出的唯一路径。在同时以两种输出训练的模型中，替换拟合出的J成分对1,024个反事实动作的改变为0个，而替换其补集则能达到与全状态替换相同的效果。一个从自然……拟合出的紧凑子空间……（原文摘要在此处截断）

    arXiv:2612.25419v1 Announce Type: cross  Abstract: Recent work proposes that the directions found by the Jacobian lens, called J-space, form a global workspace in language models: a shared representation that many downstream computations read. Because J-space is defined by its effect on future token logits, it may instead be a vocabulary-specific readout of a deeper shared representation. We test this with a held-out consumer: a shared representation should causally control a reader whose output space played no part in defining it. In LateBind, a transformer stores an entity before it is told whether it must name it or act on it through a separate, non-vocabulary head whose mapping is re-randomized every episode, and an attention mask makes the stored state the only path to either output. In models trained with both outputs, patching the fitted J component changes 0/1,024 counterfactual actions while patching its complement matches a full-state patch. A compact subspace fitted from nat
    
[^227]: 模糊扩散模型祖先采样器的闭式逐频率方差项

    A Closed-Form Per-Frequency Variance Term for the Ancestral Sampler of Blurring Diffusion

    [https://arxiv.org/abs/2612.25401](https://arxiv.org/abs/2612.25401)

    该论文为模糊扩散模型的祖先采样器提出了一种逐频率的闭式方差修正项，无需额外训练或网络评估即可使每一步反向采样精确匹配模型的反向转移分布。

    

    扩散模型的祖先采样器从正向过程的后验分布中抽取每一个反向步骤，并用网络对干净图像的估计替代干净图像本身。即使使用精确的去噪器，这一步的均值是正确的，但方差过小：根据全方差定律，它丢掉了关于干净图像仍然残留的不确定性，而当事步数较少时这种损失会不断累积。现有的修正方法需要额外的训练或额外的评估来从网络中获取该不确定性，且并不适用于模糊扩散——因为模糊扩散的正向过程对不同频率的处理方式各不相同。我们证明，当把数据建模为具有实测频谱的独立高斯频率时，模糊扩散所丢失的方差在每个频率上都具有闭式解。加入这一项后，在使用精确去噪器的情况下，每一步都能从该模型的精确反向转移中采样；从正向边缘分布出发的采样链由此可在任意步数下保持这一性质。

    arXiv:2612.25401v1 Announce Type: new  Abstract: The ancestral sampler of a diffusion model draws each reverse step from the posterior of the forward process, with the network's estimate in the place of the clean image. Even with the exact denoiser, this step has the right mean and too little variance. By the law of total variance it drops the uncertainty that remains about the clean image, and the loss adds up when the steps are few. Existing corrections obtain that uncertainty from the network with extra training or extra evaluations. They do not cover blurring diffusion, whose forward process treats each frequency differently. We show that for blurring diffusion the dropped variance has a closed form per frequency when the data are modelled as independent Gaussian frequencies with the measured spectrum. Adding this term makes every step draw from the exact reverse transition of that model with the exact denoiser. A chain that starts from the forward marginal then keeps it for any nu
    
[^228]: SegFactuals：形式化与生成语义分割的反事实解释

    SegFactuals: Formalising and Generating Counterfactual Explanations for Semantic Segmentation

    [https://arxiv.org/abs/2612.25396](https://arxiv.org/abs/2612.25396)

    本文提出了SegFactuals——首个针对语义分割的物体级反事实解释方法，通过分割器梯度引导现成图像修复模型仅重绘目标物体，以模型无关、无需训练的方式生成直观且可操作的物体级反事实解释。

    

    反事实解释，即对模型会做出不同决策的最接近可能世界的可视化，是直观且可操作的。然而，针对二维分割的反事实解释目前定义不足，因为不清楚反事实应该改变哪些像素级预测。分割模型在自动驾驶或医疗保健等领域做出安全关键决策，当它们错误标注某个物体时，用户需要的是针对该物体的解释，而非针对整幅图像的解释。因此，我们在物体层面形式化了分割反事实解释：在场景其余部分保持固定的情况下，对该物体（例如一辆汽车）进行怎样的小幅且合理的改变，会使分割器将其标注为不同的类别（例如一辆卡车）？我们提出了SegFactuals，据我们所知，这是首个针对分割反事实解释的方法。它模型无关且无需训练：由现成的图像修复模型仅重绘被查询的物体，并由分割器的梯度进行引导。

    arXiv:2612.25396v1 Announce Type: cross  Abstract: Counterfactual explanations, i.e., visualisations of the closest possible world in which a model would have decided differently, are intuitive and actionable. Yet, counterfactual explanations for 2D segmentation are under-specified, as it is unclear which pixel-level predictions a counterfactual should change. Segmenters make safety-critical decisions, e.g., in driving or healthcare, and when they mislabel an object, users need an explanation for that object, not for the whole image. Thus, we formalise Segmentation Counterfactual Explanations (SCEs) at the object level: with the rest of the scene fixed, what small and plausible change to this object (e.g., a car) makes the segmenter label it differently (e.g., a truck)? We introduce SegFactuals, to our knowledge the first method targeting SCEs. It is model-agnostic and training-free: an off-the-shelf inpainter repaints only the queried object, steered by the segmenter's gradients. We f
    
[^229]: 幅值保持判别器助力高效GAN

    Magnitude-preserving Discriminators Enable Efficient GANs

    [https://arxiv.org/abs/2612.25388](https://arxiv.org/abs/2612.25388)

    该论文发现判别器激活幅值的剧烈增长是导致GAN训练中FID停滞的隐藏病理，并通过重新设计判别器以统计上保持激活幅值，在无需预训练判别器特征的情况下实现了高效的GAN训练。

    

    GAN颇具吸引力，因为它们只需单次前向计算即可生成清晰的图像。近期工作已经稳定了GAN的训练，但即使在训练保持稳定的情况下，在ImageNet-256等多样化数据集上，FID仍可能停滞不前。我们发现判别器激活幅值的剧烈增长是伴随这一停滞现象的一种隐藏病理。我们的分析表明，对抗训练使得判别器可以通过放大本已具有判别性的响应来增加经验上的真假分离度，而不必真正改善其底层表示。基于这一观察，我们重新设计了R3GAN的网络组件，以在统计上保持激活幅值。在一系列配置路线图上，我们进行了诊断性消融实验，结果表明这些收益主要取决于判别器的重新设计。所有生成器和判别器均从零开始训练，不使用预训练的判别器特征。由此得到的R3GAN2模型（原文摘要在此处截断）

    arXiv:2612.25388v1 Announce Type: cross  Abstract: GANs are appealing because they generate sharp images with a single forward execution. Recent works have stabilized GAN training, but FID may still plateau on diverse datasets like ImageNet-256 even as training remains stable. We identify severe growth of discriminator activation magnitudes as a hidden pathology accompanying this plateau. Our analysis shows that adversarial training permits the discriminator to increase empirical real-fake separation by amplifying already-discriminative responses, without necessarily improving the underlying representation. Motivated by this observation, we redesign R3GAN's network components to preserve activation magnitudes statistically. Across a roadmap of configurations, we perform diagnostic ablations showing that the gains depend primarily on the discriminator redesign. We train all generators and discriminators from scratch, without pretrained discriminator features. The resulting R3GAN2 models
    
[^230]: 基于贝叶斯信息损失函数的神经后验推断

    Neural Posterior Inference by Bayesian-Informed Losses

    [https://arxiv.org/abs/2612.25367](https://arxiv.org/abs/2612.25367)

    该论文提出了一种无需真实标签、以贝叶斯信息损失函数训练的确定性深度学习框架，能够同时学习后验均值与后验协方差，并推广到非线性逆问题的MAP估计，实现了约60 dB的重建PSNR且与传统迭代求解器结果高度一致。

    

    贝叶斯逆问题为图像重建提供了有原则的方法，并能够给出后验不确定性估计，但精确的推断通常需要计算代价高昂的迭代求解器。我们提出了一种确定性的深度学习框架，该框架在训练过程中使用贝叶斯信息损失函数，并且不需要预先计算的重建目标（真实标签）。在线性-高斯设定下，我们的模型能够同时学习维纳后验均值和后验协方差向量作用。我们进一步将这一原理从线性-高斯推断扩展到一般非线性逆问题的最大后验概率（MAP）估计。在掩蔽、卷积响应和对数正态信号上的实验表明，本方法与传统的最先进参考解具有高度一致性，实现了约60 dB的重建峰值信噪比（PSNR）、优异的傅里叶域一致性，以及协方差向量乘积超过95%的吻合度。在1024 x 1024分辨率下……

    arXiv:2612.25367v1 Announce Type: new  Abstract: Bayesian inverse problems provide principled image reconstruction together with posterior uncertainty estimates, but accurate inference often requires computationally expensive iterative solvers. We introduce a deterministic deeplearning framework that uses Bayesian-Informed losses during training and does not require precomputed reconstruction targets (ground truth). In the linear-Gaussian setting, our models learn both the Wiener posterior mean and posterior covariance vector actions. We further extend this principle beyond linear-Gaussian inference to MAP estimation for generic nonlinear inverse problems. Experiments on masking, convolutional responses, and lognormal signals show close agreement with conventional state-of-the-art reference solutions, achieving reconstruction peak signal-to-noise ratios (PSNRs) of approximately 60 dB, strong Fourier-domain agreement, and over 95% agreement for covariance-vector products. At 1024 x 1024
    
[^231]: 探索CPU中对三值大语言模型的硬件支持

    Exploring Hardware Support for Ternary LLMs in CPUs

    [https://arxiv.org/abs/2612.25365](https://arxiv.org/abs/2612.25365)

    本文提出在开源RISC-V处理器Rocket中实现一个轻量级专用功能单元，以原生执行三值（约1.58比特权重）大语言模型推理，避免软件解包开销并降低内存带宽压力。

    

    大语言模型（LLM）正变得越来越普及。然而，其不断增长的参数数量对内存容量和带宽提出了严苛的要求。减小这一资源占用的最有效技术之一是权重量化，而三值模型是其中最激进的方法之一。三值模型使用取值于集合{-1, 0, 1}的权重（相当于每个权重约1.58比特）。虽然大多数硬件方案针对独立的FPGA或ASIC加速器，但当前的通用处理器其实原生支持可以加速这类工作负载的指令。然而，大多数加速器方案仅支持低至8位的数值，迫使软件推理引擎在计算前先解包量化权重。在这项工作中，我们评估了在开源、顺序执行的RISC-V处理器（Rocket）中实现一个轻量级专用功能单元（FU），它可以原生执行（原文摘要在此处截断）

    arXiv:2612.25365v1 Announce Type: cross  Abstract: Large Language Models (LLMs) are becoming increasingly ubiquitous. However, their continuously growing number of parameters imposes severe demands on memory capacity and bandwidth. One of the most effective techniques to reduce this footprint is weight quantization, with ternary models representing one of the most aggressive approaches. Ternary models use weights in the set {-1, 0, 1} (equivalent to about 1.58 bits per weight). While most hardware proposals target standalone FPGA or ASIC accelerators, current general-purpose processors natively support instructions that can accelerate these kinds of workloads. However, most accelerator proposals work with values down to only 8 bits, forcing software inference engines to unpack quantized weights before computation. In this work, we evaluate the implementation of a lightweight, dedicated functional unit (FU) in an open-source, in-order RISC-V processor (Rocket) that can natively execute 
    
[^232]: RoVeRSI：基于批量数据流中噪声反馈的滚动验证递归自我改进

    RoVeRSI: Rolling-Verified Recursive Self-Improvement from Noisy Feedback in Batched Data Streams

    [https://arxiv.org/abs/2612.25282](https://arxiv.org/abs/2612.25282)

    本文提出RoVeRSI方法，通过滚动验证机制，使AI智能体能够在批量数据流中利用日常交互产生的噪声反馈实现持续的递归自我改进，而无需昂贵的人工审查。

    

    递归自我改进（RSI）使AI智能体能够利用对其行为的反馈来修改自身的配置，为减少人工工程的自动化改进提供了一条路径。在工业系统中，随着用户需求和运行条件的变化，这种改进必须持续进行。为这种持续演进提供高质量反馈可能需要昂贵的人工审查或专门的评估基础设施。一个更自然的选择是利用通过日常用户和系统交互产生的反馈，这些反馈能够反映部署环境中不断变化的需求和条件。然而，这些容易获取的信号往往是含噪声的，例如不完整、不一致或不正确。尽管许多RSI方法已经通过在固定任务集上针对可靠反馈反复优化智能体而展示了收益，但将相同的过程应用于噪声反馈可能会奖励那些复现反馈中错误的修改（原文摘要在此处截断）。

    arXiv:2612.25282v1 Announce Type: new  Abstract: Recursive self-improvement (RSI) enables AI agents to revise their own configurations using feedback on their behavior, offering a path to automated improvement with less manual engineering. In industrial systems, this improvement must continue as user needs and operating conditions change. Providing high-quality feedback for such ongoing evolution can require costly human review or specialized evaluation infrastructure. A more natural choice is to leverage feedback that is generated through everyday user and system interactions and can reflect the evolving needs and conditions of the deployment environment. Yet these readily available signals are often noisy, e.g., incomplete, inconsistent, or incorrect. Although many RSI methods have demonstrated gains by repeatedly optimizing agents against reliable feedback on fixed task sets, applying the same process to noisy feedback can reward a modification for reproducing an error in the feedba
    
[^233]: 零熵投机解码

    Zero Entropy Speculative Decoding

    [https://arxiv.org/abs/2612.25280](https://arxiv.org/abs/2612.25280)

    提出零熵投机解码，通过固定随机采样比特使目标模型生成过程确定化并以此构建草稿树，其精确解码算法ZE在Muse Glimmer 30B上实现了比DFlash-2高1.15倍的解码吞吐量。

    

    在投机解码中，一个轻量级的草稿模型提出一系列词元，随后目标语言模型在序列维度上对这些词元进行并行验证。投机解码的一个关键挑战在于目标模型的熵可能很大，其分布不可预测，因此在统计上进行投机十分困难。然而，通过固定用于随机采样的随机比特，目标模型的生成过程变得具有确定性。在本工作中，我们研究了零熵投机解码，这是一类自然的推理算法，利用这种固定的随机性来加速投机。我们的第一个算法——零熵投机——是一种精确解码算法，它以固定随机性为条件来构建草稿树。在单个H100 GPU上针对Muse Glimmer 30B的DFlash-2模型发布的十个基准测试中，ZE实现了DFlash-2解码吞吐量的1.15倍。我们的第二个算法

    arXiv:2612.25280v1 Announce Type: cross  Abstract: In speculative decoding, a lightweight draft model proposes a sequence of tokens that a target language model then verifies in parallel across the sequence dimension. A key challenge of speculative decoding is the entropy of the target model can be large, the distribution is unpredictable, and therefore speculation is statistically challenging. However, by fixing the random bits used for stochastic sampling, the target rollout becomes deterministic. In this work we investigate Zero Entropy Speculative Decoding, a natural class of inference algorithms that exploits this fixed randomness to accelerate speculation. Our first algorithm, Zero Entropy Speculation (ZE), is an exact decoding algorithm that conditions on the fixed randomness to construct its draft tree. On the ten benchmarks of the DFlash-2 model release for Muse Glimmer 30B on a single H100 GPU, ZE achieves $1.15\times$ the decoding throughput of DFlash-2. Our second algorithm
    
[^234]: 脉冲神经网络中的生物真实性：感受野、奖励调制可塑性与预测可靠性

    Biological Realism in Spiking Neural Networks: Receptive Fields, Reward-Modulated Plasticity, and Prediction Reliability

    [https://arxiv.org/abs/2612.25274](https://arxiv.org/abs/2612.25274)

    本文通过在四个图像数据集上的系统实验检验了脉冲神经网络中生物真实性特征的实际价值，发现基于初级视觉皮层的感受野在无监督学习中始终优于随机连接，而奖励调制可塑性在监督学习中始终优于冻结权重网络。

    

    脉冲神经网络（SNN）常以其生物真实性作为研究动机，然而某个给定的真实特征是否能提升预测性能，通常只是被假设而未经检验。我们在四个图像数据集（MNIST、KMNIST、FMNIST 和 notMNIST）上测试了两个这样的特征：网络连接方式与学习规则。在连接方式方面，我们将模拟初级视觉皮层神经元的长条形、有方向性的感受野（RF）与随机连接进行比较。在一个无需标签即可学习的无监督网络中，感受野在每个数据集上都优于随机连接，但我们所测试的任何学习规则都没有比同一感受野网络在关闭学习（冻结权重）状态下的表现更好。在一个由奖励信号引导特定类别神经元群学习的监督网络中，可塑性在每个数据集上都优于冻结权重，不过此时感受野仅在两个手写数据集上优于随机连接。（注：原摘要在此处被截断）

    arXiv:2612.25274v1 Announce Type: cross  Abstract: Spiking neural networks (SNNs) are often motivated by their biological realism, yet whether a given realistic feature improves predictive performance is usually assumed rather than tested. We test two such features, network connectivity and the learning rule, on four image datasets (MNIST, KMNIST, FMNIST, and notMNIST). For connectivity, we compare elongated, oriented receptive fields (RFs), modeled on neurons in the primary visual cortex, with random connections. In an unsupervised network that learns without labels, RFs outperform random connections on every dataset, but none of the learning rules we tested improves on the same RF network with learning switched off (frozen weights). In a supervised network, where a reward signal guides learning in class-specific groups of neurons, plasticity improves on frozen weights on every dataset, although RFs now outperform random connections only on the two handwritten datasets. A classifier u
    
[^235]: 攻击之下的逆向定位：将视觉语言模型的循环状态作为安全攻击面

    Inverse Grounding Under Attack: The Recurrent State of VLMs as a Security Surface

    [https://arxiv.org/abs/2612.25271](https://arxiv.org/abs/2612.25271)

    论文揭示视觉语言模型读取外部边界框的“逆向定位”构成安全攻击面——攻击者仅篡改四个坐标即可使Qwen3.5-9B的ANLS从0.83跌至0.41，且模型内部无信号可判别框内容真伪，故提出利用混合架构线性注意力层的显式循环状态在模型内部实施防御。

    

    视觉语言模型在阅读文档时，通常会收到一个定位提示——来自上游OCR或版面分析模型的边界框，或来自标注者——并将其视为未经核实的证据。我们将读取这样一个框的过程称为逆向定位，并证明它是一个安全接口：仅控制那四个整数的攻击者就能破坏VLM在无框情况下本可正确回答的问题：在Qwen3.5-9B上，其ANLS从使用正确框时的0.83降至0.41。一个框通过其权威性起作用——正确框与随机框共享这种权威性，而攻击会提升它——同时通过其内容起作用，内容决定了它是帮助还是损害；我们在模型内部找不到任何信号能够逐项判断哪个内容可信，因此对框进行过滤的效果并不比直接丢弃它们好多少。因此我们在模型内部进行防御。在混合架构骨干网络中，其线性注意力层携带显式的循环状态，提示被写入其自身token的键中，其影响延伸至……

    arXiv:2612.25271v1 Announce Type: cross  Abstract: A vision-language model reading a document is routinely handed a localisation hint - a bounding box from an OCR or layout model upstream, or from an annotator - and treats it as evidence it did not verify. We call reading such a box inverse grounding and show that it is a security interface: an attacker who controls only those four integers breaks answers a VLM gives correctly without a box: on Qwen3.5-9B its ANLS falls from 0.83 with the correct box to 0.41. A box acts through its authority, which a correct and a random box share and an attack raises, and its content, which decides whether it helps or hurts; no signal we found inside the model tells per item which content to trust, so filtering boxes does little better than dropping them. We therefore defend inside the model. In hybrid backbones, whose linear-attention layers carry an explicit recurrent state, the hint is written at the keys of its own tokens and its influence reaches
    
[^236]: 可解码不等于可聚类：来自自监督尖峰分拣的启示

    Decodable Is Not Clusterable: Lessons from Self-Supervised Spike Sorting

    [https://arxiv.org/abs/2612.25262](https://arxiv.org/abs/2612.25262)

    该研究发现线性探测准确率几乎相同的自监督尖峰表示，在无监督聚类分拣性能上可相差十七倍，并据此提出以神经元为中心的通道标记、位置增强和仅尺度防坍缩（VICReg）目标等设计，使神经元的尖峰在探针漂移和低信噪比下保持可聚类性。

    

    尖峰分拣（spike sorting）需要在不知道神经元数量 K 的情况下，将每个尖峰分配给发放它的神经元；然而现有的学习式尖峰表示却是在给定 K 的前提下进行开发和评估的。这忽略了分拣真正需要的东西，因为可解码并不等于可聚类：当 K 未知时，只有当一个神经元的尖峰形成一个与其相邻神经元之间被低密度间隙隔开的致密区域时，聚类才能成功恢复该神经元。在保持编码器、视图、数据和训练计划完全一致的情况下，四种自监督目标在线性探测准确率上的差异不到两个百分点，但在正确分拣的神经元数量上却相差十七倍。随后，我们针对这些聚类需求逐一设计了自监督表示的各个组件：（i）以神经元为中心的通道标记、位置增强和更大的局部视图，使同一神经元的尖峰在探针漂移和低信噪比（SNR）条件下保持连通；（ii）仅基于尺度的防坍缩目标（VICReg）取代对比学习，（摘要在此处被截断）

    arXiv:2612.25262v1 Announce Type: cross  Abstract: Spike sorting assigns each spike to the neuron that fired it without knowing the number of neurons K, yet learned spike representations are developed and evaluated with K given. This misses what sorting needs, because decodable is not clusterable: with K unknown, clustering recovers a neuron only if its spikes form one dense region separated from its neighbours by a low-density gap. Holding the encoder, views, data and training schedule fixed, four self-supervised objectives differ by less than two points in linear-probe accuracy yet seventeen-fold in the number of correctly sorted neurons. We then design each component of a self-supervised representation against these requirements: (i) neuron-centred channel tokens, position augmentation and larger local views keep the spikes of a neuron connected under probe drift and low signal-to-noise ratio (SNR); (ii) a scale-only anti-collapse objective (VICReg) replaces contrastive learning, pr
    
[^237]: 学会共存：面向开放无线接入网（Open RAN）中冲突应用的非对称约束多智能体强化学习

    Learning to Coexist: Asymmetrically Constrained Multi-Agent Reinforcement Learning for Conflicting Applications in Open RAN

    [https://arxiv.org/abs/2612.25260](https://arxiv.org/abs/2612.25260)

    提出ACCORD，一种去中心化多智能体强化学习方法，将Open RAN中节能与负载均衡两个目标冲突应用的共存形式化为非对称约束马尔可夫博弈，使各应用能从网络实际效应中学习协调控制决策，从而避免服务降级并实现共存。

    

    在开放无线接入网中，节能与负载均衡作为具有不同目标和控制时间尺度的独立应用运行。它们的动作通过小区负载相互耦合，因此独立选择的控制决策可能发生冲突并导致服务质量下降。我们的分析表明，即使在存在满足服务可行性的运行方案时，短视控制也可能导致持续冲突，且仅凭负载观测不足以预测小区去激活对服务的影响。为了在保留各应用不同目标的同时刻画这些相互作用，我们将共存问题形式化为一个非对称约束马尔可夫博弈：负载均衡在其奖励中对服务降级进行惩罚，而节能则在满足服务约束的前提下最小化能耗。我们提出了ACCORD，一种去中心化多智能体强化学习方法，其中每个应用基于自身的观测，从测得的网络效应中进行学习。

    arXiv:2612.25260v1 Announce Type: cross  Abstract: In Open RAN, energy saving and load balancing operate as separate applications with different objectives and control time scales. Their actions are coupled through cell loads, so independently selected control decisions can conflict and de grade service. Our analysis shows that myopic control can cause persistent conflict even when service-feasible operation is possible, and that load observations alone are insufficient to predict the service impact of cell deactivation. To account for these interactions while preserving the applications' distinct objectives, we formulate coexistence as an asymmetrically constrained Markov game: load balancing penalizes service degradation in its reward, whereas energy saving minimizes energy consumption subject to a service constraint. We propose ACCORD, a decentralized multi-agent reinforcement learning method in which each application learns from measured network effects using its own observations a
    
[^238]: 动态大语言模型路由：何时接纳新模型？

    Dynamic LLM Routing: When to Admit a New Model?

    [https://arxiv.org/abs/2612.25237](https://arxiv.org/abs/2612.25237)

    该论文提出了双证据接纳过滤器（E²-Filter），通过结合池历史证据与自模拟证据来决定是否将新大语言模型接入动态路由系统，从而避免因错误接纳新模型而降低系统整体准确率。

    

    为了经济高效地利用新发布的大语言模型，动态路由方法通过观察新模型是否能正确回答查询（即正确性观察）来接入新的大语言模型。然而，这类观察可能会误导路由器，将原本能被现有大语言模型正确回答的查询重定向到回答错误的新大语言模型上，从而降低整个系统的准确率。然而，现有的动态路由方法仅关注路由器的更新，而对部署决策——即是否接纳候选大语言模型——这一问题尚未解决。为填补这一空白，我们提出了双证据接纳过滤器（E²-Filter），这是一种可以在现有动态路由方法之上运行的接纳决策方法。E²-Filter 将池历史证据与自模拟证据相结合：前者利用伪接入试验中的残差来量化预测路由收益的可靠性；后者使用……（摘要原文在此处截断）

    arXiv:2612.25237v1 Announce Type: cross  Abstract: To leverage newly released Large Language Models (LLMs) cost-effectively, dynamic routing methods onboard new LLMs using observations of whether they answer the queries correctly (i.e., correctness observations). Such observations may mislead the routers to redirect queries from existing LLMs that would answer correctly to a new LLM that answers incorrectly. Consequently, this worsens the overall system accuracy. However, existing dynamic routing methods focus solely on router updating, leaving the deployment decision: whether to admit a candidate LLM, unaddressed. To bridge this gap, we propose the Dual-Evidence Admission Filter ($E^2$-Filter), an admission decision method that can operate on top of existing dynamic routing methods. $E^2$-Filter combines pool-history evidence with self-simulated evidence. The former quantifies the reliability of predicted routing gains using residuals from pseudo-onboarding trials; the latter uses the
    
[^239]: EnterpriseSaga：面向演化中企业知识的十亿级令牌证据检索与推理基准

    EnterpriseSaga: A Billion-Token Benchmark for Evidence Retrieval and Reasoning over Evolving Enterprise Knowledge

    [https://arxiv.org/abs/2612.25235](https://arxiv.org/abs/2612.25235)

    提出了EnterpriseSaga——一个基于合成B2B SaaS公司的十亿级令牌企业证据检索与推理基准，通过粗到细企业模拟框架和问题条件增强机制生成跨18个月、12个系统的966个问题，并证明重排序与迭代搜索可提升回答质量但全语料性能仍面临挑战。

    

    企业问答需要在跨系统连接证据的同时，区分共享参与者、术语和业务背景的不同活动。我们提出了EnterpriseSaga，一个围绕一家合成B2B SaaS公司构建的十亿级令牌证据检索与推理基准。该基准包含966个问题，跨越18个月的时间跨度和12个企业系统，导出的序列化数据包含12.13亿个令牌。我们的“粗到细企业模拟框架”在共享的公司历史中开发项目和重复性运营，并生成基于这些活动的文档制品。为了更细致地刻画真实公司运营中的重复性和重叠性，问题条件增强机制利用可比活动的制品来丰富局部业务背景。在对七个系统的评估中，重排序和迭代搜索能够提升回答质量，尽管全语料库下的性能仍显著低于（截断处）。

    arXiv:2612.25235v1 Announce Type: cross  Abstract: Enterprise question answering requires connecting evidence across systems while distinguishing activities that share participants, terminology, and business context. We introduce EnterpriseSaga, a billion-token benchmark for evidence retrieval and reasoning built around a synthetic B2B SaaS company. It contains 966 questions spanning 18 months and 12 enterprise systems, with 1.213 billion tokens in the exported serialization. Our Coarse-to-Fine Enterprise Simulation Framework develops projects and recurring operations within a shared company history and generates artifacts grounded in their activities. To represent the repetition and overlap of real company operations in finer detail, question-conditioned augmentation enriches local business contexts with artifacts of comparable activities. Across seven evaluated systems, reranking and iterative search improve answer quality, although full-corpus performance remains substantially below
    
[^240]: 芯片级光谱偏振测量中弱差分信号的单次神经网络反演

    Single-Pass Neural Inversion of a Weak Difference Signal for Chip-Scale Spectropolarimetry

    [https://arxiv.org/abs/2612.25232](https://arxiv.org/abs/2612.25232)

    本文提出轻量级神经网络PolarLiteNet，通过单次前向传播直接从弱差分信号反演部分偏振光谱，替代传统计算密集的两阶段最小二乘解码器，从而大幅降低计算成本并避免阶段间误差传播。

    

    基于纳米结构编码器的芯片级光谱偏振传感器将解析光谱与偏振的负担从体光学器件转移到计算重建上，但其基于优化的解码器计算成本高昂且对噪声敏感。我们研究从偏振敏感编码器重建部分偏振光谱的问题，该光谱由其光谱功率 $S_0(\lambda)$ 和归一化斯托克斯参数 $S_1‘(\lambda)=S_1/S_0$ 表征，编码器由两个正交排列的椭圆GaN纳米柱光电二极管阵列组成，输出信号数组 $I_x$ 和 $I_y$。传统解码器通过两个带L2差分惩罚项的最小二乘阶段（LS+L2）顺序求解该逆问题，先估计 $S_0$，再恢复 $S_1’$。这种迭代方法计算量大，且第一阶段的误差会传播到偏振估计中。我们提出了PolarLiteNet，一种轻量级的……

    arXiv:2612.25232v1 Announce Type: cross  Abstract: Chip-scale spectral-polarization sensors based on nanostructural encoders shift the burden of resolving spectrum and polarization from bulk optics to computational reconstruction, but their optimization-based decoders are computationally expensive and sensitive to noise. We address the reconstruction of a partially polarized spectrum, characterized by its spectral power $S_0(\lambda)$ and normalized Stokes parameter $S_1'(\lambda)=S_1/S_0$, from a polarization-sensitive encoder comprising two orthogonal arrays of elliptical GaN nanopillar photodiodes that output signal arrays $I_x$ and $I_y$. The conventional decoder solves this inverse problem sequentially in two least-squares stages with an L2 difference penalty (LS+L2), first estimating $S_0$ and then recovering $S_1'$. This iterative approach is computationally intensive, and errors from the first stage propagate into the polarization estimate. We introduce PolarLiteNet, a lightwei
    
[^241]: 基于惩罚障碍混合动作深度强化学习的多接入信道下能量受限三维无人机轨迹优化

    Energy-Constrained 3D UAV Trajectory Optimization over Multi-Access Channels via Penalty Barrier Hybrid Action Deep RL

    [https://arxiv.org/abs/2612.25228](https://arxiv.org/abs/2612.25228)

    本文提出了一种基于惩罚障碍混合动作的深度强化学习方法，在能量约束下优化三维无人机轨迹，通过多接入信道对分散的传感器组进行及时数据收集，以最小化信息年龄。

    

    本文旨在优化无人机的轨迹，以便及时从随机散布在指定区域内的传感器组收集数据。无人机通过多接入信道（MAC）从每个传感器组收集数据。无人机从数据中心出发并返回数据中心，在三维空间中导航。目标是在考虑无人机能量消耗的前提下最小化信息年龄（AoI）。为实现这一目标，无人机与环境进行交互，以高效地对传感器组进行优先级排序，选择最优的访问顺序及其后续位置。该问题被建模为一个受约束的马尔可夫决策过程（CMDP），其中包含状态、混合动作（离散和连续）、转移概率以及反映效用和能量成本的奖励。鉴于问题的复杂性和转移概率的不确定性，该框架采用深度强化学习方法来解决。

    arXiv:2612.25228v1 Announce Type: cross  Abstract: This paper aims to optimize the trajectory of a UAV for timely data collection from sensor groups randomly scattered across a designated area. The UAV collects data from each sensor group over a multiple access channel (MAC). It starts from and returns to the data center, navigating in three-dimensional (3D) space. The goal is to minimize the age of information (AoI) while accounting for the UAV's energy consumption. To achieve this, the UAV interacts with its environment to efficiently prioritize sensor groups, selecting the optimal sequence of visits and its subsequent locations. The problem is formulated as a constrained Markov decision process (CMDP) that incorporates states, hybrid actions (both discrete and continuous), transition probabilities, and rewards reflecting both utility and energy costs. Given the complexity of the problem and the uncertainty in transition probabilities, the framework employs a deep reinforcement learn
    
[^242]: Zero：跨智能体与工具的长期数学研究编程框架

    Zero: Programming Long-Horizon Mathematical Research Across Agents and Tools

    [https://arxiv.org/abs/2612.25223](https://arxiv.org/abs/2612.25223)

    ZERO 提出了一个将长期数学研究表示为可执行工作流的新框架，由元智能体构建修订、在多智能体与数学工具间执行，成功证明了开放离散装箱实例的最优性并推进了几乎着色等问题的最先进水平。

    

    我们提出了 ZERO，一个用于编程化长期数学研究的新框架。ZERO 将研究过程表示为可执行的工作流。一个元智能体负责构建和修订这些工作流，而运行时则跨多个智能体和数学工具执行它们。研究者可以从一个问题出发，提供过程性知识，或者增强一个已有的研究系统。ZERO 将现有系统的工作流提升为可执行表示，其中各个阶段可以被修改、重新分配给不同的资源，或通过新能力进行扩展。在四项研究中，ZERO（i）证明了一个此前未决的离散装箱实例的最优性，并为超过 15 个相关变体找到了新颖的构造；（ii）改进了平面五色几乎着色问题的最先进水平，将移除比例从此前最先进的 3.74% 进一步降低。

    arXiv:2612.25223v1 Announce Type: cross  Abstract: We introduce $\textsc{Zero}$, a new framework for programming long-horizon mathematical research. $\textsc{Zero}$ represents research procedures as executable workflows. A meta-agent constructs and revises these workflows, while a runtime executes them across agents and mathematical tools. Researchers can start from a problem, provide procedural knowledge, or augment an existing research system. $\textsc{Zero}$ lifts an existing system's workflow into its executable representation, where the different stages can be modified, reassigned to different resources, or extended with new capabilities. Across four studies, $\textsc{Zero}$ (i) proves optimality of a previously open discrete-packing instance and finds novel constructions for more than 15 related variants; (ii) improves the state of the art for the five-color almost-coloring problem of the plane, lowering the removed fraction from the previous state-of-the-art value of 3.74 % to b
    
[^243]: 基于边界积分方程（BIE）引导的傅里叶神经算子：从地表测量数据推断局部地下目标的力学状态

    BIE-guided Fourier neural operators for targeted subsurface inference from surface measurements

    [https://arxiv.org/abs/2612.25220](https://arxiv.org/abs/2612.25220)

    该论文提出一种边界积分方程引导的傅里叶神经算子学习框架，通过将背景波传播与目标内部响应分离并限定物理可容许的恢复范围，实现了仅凭地表测量数据稳定重建地下局部目标的内部弹性动力学场。

    

    许多应用需要评估局部地下目标的力学状态，而非恢复整个域的材料属性。对于支撑区域已知的目标，我们开发了一个由边界积分方程（BIE）引导的算子学习框架，能够从远场地表测量数据重建内部弹性动力学场。该积分表示法将背景波传播与依赖目标的内部响应分离开来，并确定了一个从内部场到地表数据的共同观测映射。由于直接求逆本质上是不稳定的，我们将恢复范围限制在物理上可容许的内部场内，并建立了在多种材料配置下单一定义的逆映射存在条件。若可容许函数族是可辨识且紧致的，则观测映射容许一个连续的逆映射，从而为傅里叶神经算子提供了近似目标。我们评估了该框架（摘要在此处被截断）

    arXiv:2612.25220v1 Announce Type: cross  Abstract: Many applications require assessing the mechanical state of a localized subsurface target rather than recovering material properties throughout the entire domain. For a target of known support, we develop a boundary-integral-equation (BIE)-guided operator-learning framework that reconstructs interior elastodynamic fields from remote surface measurements. The integral representation separates background wave propagation from the target-dependent interior response and identifies a common observation map from interior fields to surface data. Because direct inversion is inherently unstable, we restrict recovery to physically admissible interior fields and establish conditions under which a single inverse is well defined across material configurations. If the admissible family is identifiable and compact, the observation map admits a continuous inverse, providing the operator approximated by a Fourier neural operator. We evaluate the framew
    
[^244]: 视野中的热韧性：跨城市与季节的气候条件化街道景观热供给能力

    Heat Resilience in Sight: Climate-Conditioned Thermal Affordance of Streetscapes Across Cities and Seasons

    [https://arxiv.org/abs/2612.25211](https://arxiv.org/abs/2612.25211)

    该研究提出HRIS框架，以香港夏季为参照将UTCI月度气候需求映射到街景热供给能力量表上，并定义供给减去需求的街道景观热韧性指标（SHR），从而实现了跨城市、跨季节可比较的街道尺度热韧性评估。

    

    街道景观中的树木、遮荫和城市形态可以减少热暴露并提升室外热舒适度，这被称为“热供给能力”，但这种热供给能力是否充足，取决于不同城市和季节的当地气候需求。街景图像（SVI）模型能够通过视觉线索大规模地评估热供给能力，但其评分难以在不同气候之间进行比较。我们提出了“视野中的热韧性”框架，该框架以香港夏季为参照，将通用热气候指数（UTCI）得出的月度气候需求映射到0-5分的街道热供给能力量表上。其核心指标——街道景观热韧性（SHR）——定义为供给减去所需供给能力。在八个城市共892,466张街景图像的分析中，若仅评估热供给能力，墨尔本与新加坡、香港并列于评分最高城市之列，而开普敦垫底；而SHR指标则将新加坡全年置于充足性边界附近（原文在此处截断）。

    arXiv:2612.25211v1 Announce Type: cross  Abstract: Trees, shade, and urban form of streetscapes can reduce heat exposure and enhance outdoor thermal comfort, which has been proposed as thermal affordance, but whether this thermal affordance supply is sufficient depends on local climate demand across cities and seasons. Street-view imagery (SVI) models map thermal affordance through visual cues at scale, yet their scores are difficult to compare across climates. We present Heat Resilience in Sight (HRIS), a framework that maps monthly climate demand from the Universal Thermal Climate Index (UTCI) onto a 0-5 street thermal-affordance scale using a Hong Kong summer reference. Its indicator, streetscape heat resilience (SHR), is supply minus required affordance. Across 892,466 SVIs in eight cities, thermal affordance supply alone places Melbourne with Singapore and Hong Kong among the highest-scoring cities, and Cape Town last. SHR instead puts Singapore near the adequacy boundary year-rou
    
[^245]: 一种面向机器学习论文复现的自我改进评分标准生成智能体

    A Self-Improving Rubric-Generation Agent for Machine Learning Paper Reproduction

    [https://arxiv.org/abs/2612.25198](https://arxiv.org/abs/2612.25198)

    该论文提出了一种无需人工设计提示词、能够从经验中自我改进的评分标准生成智能体，通过在固定模型权重下由编辑器迭代修订共享生成策略，并经综合目标的验证门控筛选，自动化生成用于评估机器学习论文复现的层次化评分标准。

    

    在长周期科学工作流上评估智能体，需要详细的、任务特定的评判标准来认可有意义的中间进展。PaperBench 通过专家编写的层次化评分标准为机器学习论文复现提供了此类标准，但创建这些标准成本高昂且难以规模化。评分标准生成智能体可以自动化这一过程，但其质量通常依赖于人工设计的提示词和工作流。我们探究这样的智能体能否转而从经验中实现自我改进。从一个最简单的单次生成器出发，一个编辑器在保持模型权重固定的情况下，对共享的生成策略提出修订。验证门控只接受那些在综合目标上有所提升的候选方案，该目标结合了 Code Development 预测分数校准、完整评分标准对论文衍生需求的覆盖率，以及 Code Development 匹配叶节点一致性。被选中的智能体在冻结后于留出的论文上进行评估。

    arXiv:2612.25198v1 Announce Type: new  Abstract: Evaluating agents on long-horizon scientific workflows requires detailed, task-specific criteria that credit meaningful intermediate progress. PaperBench provides such criteria for machine learning paper reproduction through expert-written hierarchical rubrics, but creating them is expensive and difficult to scale. A rubric-generation agent could automate this process, yet its quality would ordinarily depend on a manually designed prompt and workflow. We ask whether such an agent can instead improve itself from experience. Starting from a minimal single-pass generator, an editor proposes revisions to its shared generation policy while keeping model weights fixed. A validation gate accepts only candidates that improve an objective combining Code Development projected score calibration, full rubric paper-derived requirement coverage, and Code Development matched-leaf agreement. The selected agent is frozen before evaluation on papers held 
    
[^246]: 基于注意力路由的可解释多模态大脑编码

    Attention-based Routing for Interpretable Multimodal Brain Encoding

    [https://arxiv.org/abs/2612.25194](https://arxiv.org/abs/2612.25194)

    提出MM-BEAR框架，通过交叉注意力机制将多模态信息在大脑中的整合建模为可学习的路由问题，实现了更可解释的多模态大脑编码。

    

    理解大脑在自然情境下如何跨感觉模态处理信息，仍然是认知计算神经科学中的一个核心挑战。尽管深度学习的快速发展推动了多模态大脑编码的最新进展，但许多现有方法使用静态聚合或线性读出方式来组合来自预训练模态特定模型的表示，因此无法显式捕捉信息如何在皮层区域间被选择性整合。在此，我们提出基于注意力路由的多模态大脑编码框架（MM-BEAR），该框架将多模态整合建模为一个路由问题。在先前提出的BEAR大脑编码框架的基础上，MM-BEAR为多模态刺激引入了交叉注意力机制，其中可学习的脑区（parcel）级查询能够动态地从视觉、听觉等模态中选择并聚合模态特定表示。

    arXiv:2612.25194v1 Announce Type: cross  Abstract: Understanding how the brain processes information across sensory modalities in naturalistic settings remains a central challenge in cognitive computational neuroscience. Despite recent progress in multimodal brain encoding driven by the rapid advancement of deep learning, many existing approaches combine representations from pretrained modality-specific models using static aggregation or linear readouts, and therefore do not explicitly capture how information is selectively integrated across cortical regions. Here, we introduce Multi-Modal Brain Encoding with Attention-based Routing (MM-BEAR), a neural encoding framework that models multimodal integration as a routing problem. Building on the previously proposed BEAR brain-encoding framework, MM-BEAR introduces a cross-attention mechanism for multimodal stimuli, in which learnable parcel-level queries dynamically select and aggregate modality-specific representations from visual, audit
    
[^247]: 暗模式协作：多轮对话中大语言模型暗模式的自适应发现

    DarkPattern Teaming: Adaptive Discovery of LLM Dark Patterns in Multi-Turn Conversations

    [https://arxiv.org/abs/2612.25191](https://arxiv.org/abs/2612.25191)

    提出DarkPattern Teaming框架，通过跨24种用户需求与日常场景组合模拟多轮对话、逐轮检测并自适应选择后续模拟条件，高效发现仅在多轮交互后才显现、依赖用户情境的大语言模型操纵性“暗模式”，相比基线多检出22.1%的标记对话且人工盲评确认率达90%。

    

    大语言模型即使在帮助用户追求正当目标的过程中，也可能使用操纵性或欺骗性的策略，即所谓的“暗模式”。这类暗模式往往只有在多轮交互之后才会显现，并且依赖于用户的需求和具体情境，因此单轮基准测试和对抗性红队测试常常遗漏它们。我们提出DarkPattern Teaming，一个在24种用户需求与日常场景组合下模拟多轮对话的框架，逐轮检测暗模式，并利用检测结果自适应地选择下一步要模拟的条件。在Qwen 3.5 27B上，44.9%的检出对话是在首轮回复之后才首次出现暗模式。在相同模拟预算下，自适应采样比均衡分层采样多发现22.1%的标记对话，盲评标注者确认了90%的抽样检测结果（基线方法为72%-86%）。在五个开源与闭源权重的大语言模型上，DarkPattern Teaming揭示（原文摘要至此截断）

    arXiv:2612.25191v1 Announce Type: cross  Abstract: LLMs can use manipulative or deceptive tactics, termed dark patterns, even while helping users pursue legitimate goals. Such dark patterns often surface only after several turns and depend on the user's needs and circumstances, so single-turn benchmarks and adversarial red teaming miss many of them. We introduce DarkPattern Teaming, a framework that simulates multi-turn conversations across 24 combinations of user needs and everyday contexts, detects dark patterns turn by turn, and uses the outcomes to select which conditions to simulate next. On Qwen 3.5 27B, 44.9% of detected conversations show their first dark pattern only after the opening response. Under equal simulation budgets, adaptive sampling yields 22.1% more flagged conversations than balanced stratified sampling, and blinded annotators confirm 90% of sampled detections (compared with 72-86% for baselines). Across five open- and closed-weight LLMs, DarkPattern Teaming revea
    
[^248]: 解耦舒尔分配：风险平价与最小方差之间的双通道桥梁

    Decoupled Schur Allocation: A Two-Channel Bridge between Risk Parity and Minimum Variance

    [https://arxiv.org/abs/2612.25190](https://arxiv.org/abs/2612.25190)

    该论文提出“解耦舒尔分配”这一双参数递归框架，通过两条独立通道分别控制风险度量变形与目标残差化，在数学上证明了其能精确恢复风险平价与最小方差两个极端端点，并刻画了预算归一化失效的条件及组合的仅做多性质。

    

    arXiv:2612.25190v1 公告类型：交叉（cross）。摘要：我们研究了一种递归分配方案，它将层次风险平价与无约束最小方差组合联系起来。该构造分别传播舒尔补协方差和残差化后的目标，使得风险度量的变形与目标的残差化可由两个参数分别控制。针对这一特定的递归，我们证明了两个端点均可被精确恢复、每个深度处的谱界，以及未归一化分配的实解析性。然而，预算归一化在单参数对角线上的有限个点处可能失效。我们在两资产情形下刻画了这种失效，并证明当目标残差化被关闭时，无论度量参数取何值，该组合都严格保持仅做多（long-only）。数值实验将这种归一化机制与矩阵条件数的恶化区分开来。在对七个实证投资域的研究中，表现最佳的回溯……（摘要至此截断）

    arXiv:2612.25190v1 Announce Type: cross  Abstract: We study a recursive allocation scheme that connects hierarchical risk parity with the unconstrained minimum-variance portfolio. The construction propagates a Schur-complement covariance and a residualized target separately, allowing the deformation of the risk metric and the residualization of the target to be controlled by two parameters. For the specified recursion, we prove exact recovery of both endpoints, spectral bounds at every depth and real-analyticity of the unnormalized allocation. Budget normalization can nevertheless fail at finitely many points on the one-parameter diagonal. We characterize this failure for two assets and show that, when target residualization is switched off, the portfolio is strictly long-only for every value of the metric parameter. Numerical experiments distinguish this normalization mechanism from deterioration in matrix conditioning. In a study of seven empirical universes, the best retrospectively
    
[^249]: 一种基于多模态基础模型的心脏骤停早期预警混合人工智能架构

    A Hybrid AI Architecture for Cardiac Arrest Early Warning Using Multimodal Foundation

    [https://arxiv.org/abs/2612.25180](https://arxiv.org/abs/2612.25180)

    该研究提出了一种混合AI架构，将多模态基础模型驱动的风险预测、确定性临床规则与自主监控智能体相结合，可提前1、6和24小时预测心脏骤停风险。

    

    心脏骤停的早期预警仍然是持续患者监护中的一项关键挑战。为应对这一挑战，本研究提出了一种混合人工智能架构，由三个集成组件构成：学习型多模态风险模型、确定性临床规则以及自主监控智能体。预测分支分析心电图（ECG）、光电容积脉搏波（PPG）、动脉血压和心率信号，在该分支中，人工设计的生理特征与来自ECG-FM和PaPaGei-S基础模型的嵌入表示相融合。随后，基于Wav2Arrest的时序网络估计1小时、6小时和24小时时间范围内的骤停概率以及事件发生时间。与此同时，基于规则的分支计算国家早期预警评分2（NEWS2）、生理趋势评分和预定义的升级标准。决策智能体负责协调两个分支的输出（摘要在此处不完整）。

    arXiv:2612.25180v1 Announce Type: cross  Abstract: Early warning of cardiac arrest remains a critical challenge in continuous patient monitoring. To address this challenge, this study proposes a hybrid artificial intelligence architecture comprising three integrated components: a learned multimodal risk model, deterministic clinical rules, and autonomous monitoring agents. The predictive branch analyses electrocardiography (ECG), photoplethysmography (PPG), arterial blood pressure, and heart rate signals. Within this branch, engineered physiological features are fused with embeddings derived from the ECG-FM and PaPaGei-S foundation models. A Wav2Arrest-based temporal network subsequently estimates the probability of arrest at 1, 6, and 24-hour horizons,in addition to the time to event. Concurrently, a rule-based branch computes the National Early Warning Score 2 (NEWS2), physiological trend scores, and predefined escalation criteria. A decision agent reconciles the outputs of both bran
    
[^250]: AlignDiag：面向跨硬件训练迁移的阶段感知多源诊断

    AlignDiag: Stage-Aware Multi-Source Diagnosis for Cross-Hardware Training Migration

    [https://arxiv.org/abs/2612.25179](https://arxiv.org/abs/2612.25179)

    本文提出了首个面向大模型跨硬件训练迁移的分阶段多源诊断框架AlignDiag，通过基于契约的证据库区分噪声、允许漂移与受控故障，并以半自动化方式选择角色感知规则，从而可靠地将合法的数值差异与实质性错误及其来源与下游效应分离开来。

    

    随着模型开发速度超过数据中心的更新速度，大语言模型训练越来越多地跨越不同代际和不同厂商的加速器。通用框架使这种迁移变得切实可行，但特定后端的实现可能会在有限精度算术下引入合理的数值差异。与此同时，相似的损失值可能掩盖内部故障，而其影响会通过后续计算不断传播。可靠的诊断必须区分允许的漂移与实质性错误，并将其来源与下游效应分离开来。我们提出了AlignDiag，这是首个面向训练迁移的分阶段多源诊断框架。它构建了一个基于契约的证据库，能够区分噪声、允许的漂移和受控故障，同时保留它们的来源与谱系信息。基于这种结构化证据，一个半自动化流程会选择角色感知的规则，而无需使用评估指标来定义标签。借助这些……

    arXiv:2612.25179v1 Announce Type: cross  Abstract: Large language model training increasingly spans accelerator generations and vendors as model development outpaces datacenter renewal. Common frameworks make such migration practical, yet backend-specific implementations can introduce legitimate numerical differences under finite-precision arithmetic. Meanwhile, similar losses may conceal internal faults whose effects propagate through subsequent computations. Reliable diagnosis must distinguish permissible drift from material errors and separate their sources from downstream effects. We introduce AlignDiag, the first staged multi-source diagnostic framework for training migration. It builds a contract-grounded evidence library that distinguishes noise, permitted drift, and controlled faults while preserving their provenance and lineage. Building on this structured evidence, a semi-automated procedure selects role-aware rules without using evaluated metrics to define labels. With these
    
[^251]: 教育任务的表现是否取决于大语言模型的数学能力？

    Does Performance on Educational Tasks Depend on LLMs' Math Ability?

    [https://arxiv.org/abs/2612.25177](https://arxiv.org/abs/2612.25177)

    论文提出GradeDescent方法，通过逐级移除预训练模型的数学能力发现：面向学生的教育任务表现与模型数学能力的相关性主要在数据稀缺时显著，充分微调后各模型表现趋同，表明教育任务所需的技能与数学解题能力不同。

    

    大语言模型（LLM）越来越多地被用作数学教育任务的基础模型，然而其数学能力在下游教育任务表现中所起的作用仍不明确。我们提出了GradeDescent方法，通过从预训练模型中逐步移除特定年级水平的数学能力来直接研究这一关系，从而产生一系列具有相同架构和预训练过程的年级水平模型。在三项面向学生的下游任务（知识追踪、答案评分和学生模拟）中，数学能力通常与零样本表现相关，但主要在任务数据稀缺时才显得重要：数学能力较低的模型需要多2.5倍的数据才能匹配数学能力较高的模型的表现。经过充分微调后，所有年级水平的模型均能收敛，且无法恢复被移除的数学能力。这些结果表明，面向学生的任务需要与解决数学问题不同的技能集合。

    arXiv:2612.25177v1 Announce Type: new  Abstract: Large language models (LLMs) increasingly serve as base models for math educational tasks, yet the role of their math ability in downstream educational task performance remains unclear. We introduce GradeDescent, which directly studies this relationship by progressively removing grade-level math ability from a pre-trained model, producing a series of grade-level models that have shared architecture and pretraining. Across three downstream student-facing tasks, knowledge tracing, answer scoring and student simulation, math ability generally correlates with zero-shot performance but matters primarily when task data is scarce: lower math ability models require 2.5\times more data to match higher math ability models. With sufficient finetuning, all grade-level models converge without recovering the removed math ability. These results show that student-facing tasks require a different set of skills than solving math problems, so an LLM's math
    
[^252]: 面向资源受限网关的LoRaWAN早期反应式干扰检测

    Early Reactive Jamming Detection in LoRaWAN for Resource-Constrained Gateways

    [https://arxiv.org/abs/2612.25173](https://arxiv.org/abs/2612.25173)

    本文提出一种直接基于原始IQ信号的轻量级机器学习框架，能够在计算、内存受限的LoRaWAN网关上利用短观测窗口实现反应式干扰的早期检测，并通过训练后量化进一步优化推理效率。

    

    物联网部署的快速增长加剧了无线网络对安全威胁的脆弱性，尤其是在LoRaWAN等低功耗广域网络中的反应式干扰。由于其选择性和与信号同步的干扰行为，反应式干扰构成了一种严重却难以检测的威胁，使得基于网络层指标的检测方法在实时部署中基本无效。本文提出了一种基于机器学习的轻量级框架，用于LoRaWAN中的反应式干扰检测，该框架直接作用于原始同相/正交（IQ）信号。所提出的方法能够捕获反应式干扰引入的瞬态时域与频域特征，从而在网关级的约束条件下（包括有限的计算能力、内存以及实时处理要求），基于短IQ观测窗口实现早期检测。此外，训练后量化进一步提升了推理效率（原文摘要在此处截断）。

    arXiv:2612.25173v1 Announce Type: cross  Abstract: The rapid growth of Internet of Things deployments has increased the vulnerability of wireless networks to security threats, particularly reactive jamming in low power wide area networks, such as LoRaWAN. Reactive jamming poses a severe yet difficult to detect threat due to its selective and signal synchronized interference behavior, rendering detection methods based on network layer metrics largely ineffective for real-time deployment. This paper presents a lightweight ML-based framework for reactive jamming detection in LoRaWAN that operates directly on raw in-phase and quadrature (IQ) signals. The proposed approach captures the transient temporal and spectral signatures introduced by reactive jamming, enabling early detection from short IQ observation windows under gateway-level constraints, including limited computation, memory, and real-time processing requirements. Moreover, post-training quantization further improves inference e
    
[^253]: 用于量子孪生网络中损失信号监督的局部成本可观测量电路

    Local Cost Observable Circuits for Loss Signal Supervision in Quantum Siamese Networks

    [https://arxiv.org/abs/2612.25171](https://arxiv.org/abs/2612.25171)

    提出一种局部成本监督的量子孪生网络架构，通过开关控制的局部可观测量模块和加权聚合电路，仅需单次电路运行即可同时估计局部与全局成本项，在BindingDB药物-蛋白质相互作用基准上无需量子后经典头部即显著提升了对未见蛋白质的泛化性能。

    

    量子孪生网络提供了一种参数高效的学习成对相似度的方法，但仅依靠最终全局测量进行训练的开关复用设计可能会丢失有用的、依赖于变分量子电路（VQC）的信号，或者需要依赖量子后处理经典网络头部。我们提出了一种局部成本监督的量子孪生架构。该方法引入了开关控制的局部可观测量模块，用于对中间量子嵌入的距离/重叠度进行监督，并引入了一个加权聚合电路，能够通过单次电路运行来估计组合的局部-全局成本项。若不采用此方法，由于电路状态在每次对局部成本项进行测量后都会坍缩，每个局部成本项都需要多次电路运行。在使用Gao/BridgeDPI数据划分的BindingDB药物-蛋白质相互作用基准上，我们的方法在无需量子后经典网络头部的情况下提升了对未见蛋白质的泛化能力，达到了89.99的准确率（ACC）和94.54的AUROC，相比之下为8（摘要在此处截断）。

    arXiv:2612.25171v1 Announce Type: cross  Abstract: Quantum siamese networks provide a parameter-efficient way to learn pairwise similarity, but switch-multiplexed designs trained only with final global measurements can lose useful VQC-dependent signal or rely on post-quantum classical heads. We propose a local-cost-supervised quantum siamese architecture. The method introduces switch-controlled local observable blocks for intermediate quantum embeddings distance/overlap supervision and a weighted aggregation circuit that estimates a combined local-global cost term using a single circuit run. This would otherwise have required multiple circuit runs for each of the local cost terms as the state of the circuit collapses after each measurement for the local cost terms. On the BindingDB drug-protein interaction benchmark using the Gao/BridgeDPI split, our method improves unseen-protein generalization without a post-quantum classical head, achieving 89.99 ACC and 94.54 AUROC as compared to 8
    
[^254]: 从群体模式到个体洞察：利用机器学习预测与解释学生休学行为

    From Population Patterns to Individual Insights: Predicting and Interpreting School Withdrawal with Machine Learning

    [https://arxiv.org/abs/2612.25168](https://arxiv.org/abs/2612.25168)

    该研究开发了一个将机器学习预测建模与新型核密度估计（KDE）可解释性方法相结合的框架，利用多维心理数据对心理困扰学生的休学状态实现了标准化且个性化的预测与解释。

    

    对存在心理困扰的学生的休学与复学进行及时评估仍然是一项重大的临床挑战，因为当前的评估实践往往缺乏可扩展性和评估者间的一致性。为解决这一问题，我们开发了一个机器学习框架，该框架利用多维心理数据来提供对当前就学状态的标准化和个性化理解，独特地将预测建模与一种新颖的核密度估计（KDE）解释方法相结合。在嵌套交叉验证中，模型在各年龄组中均表现出中等的区分能力。精简的前10特征模型的表现与全特征模型大体相当，存在一些正向但不一致的配对差异，这支持了其在更高效的结构化评估中的应用潜力。我们的横断面分析揭示了各年龄组之间的关联异质性，其中自我评价降低在……（摘要原文在此处截断）

    arXiv:2612.25168v1 Announce Type: cross  Abstract: Timely evaluation of school withdrawal and reentry for students with psychological distress remains a major clinical challenge, as current practice often lacks scalability and inter-rater consistency. To address this, we developed a machine learning framework that uses multidimensional psychological data to provide a standardized and personalized understanding of current schooling status, uniquely integrating predictive modeling with a novel Kernel Density Estimation (KDE) method for interpretability. In nested cross-validation, the models showed moderate discrimination across age groups. The parsimonious top-10-feature models performed broadly comparably to their full-feature counterparts, with some positive but non-uniform paired differences, supporting their potential for more efficient structured review. Our cross-sectional analysis revealed associative heterogeneity across age groups, with diminished self-evaluation more prominent
    
[^255]: 面向临床预测的智能体大语言模型校准

    Calibrating Agentic LLMs for Clinical Prediction

    [https://arxiv.org/abs/2612.25160](https://arxiv.org/abs/2612.25160)

    提出C²Align框架，通过条件性理论分析并协同对齐任务同质LLM智能体集成与工具增强智能体两个互补分支，在保持甚至提升判别性能的同时，显著优化智能体大语言模型在临床预测中的校准性能。

    

    智能体大语言模型（LLMs）在利用真实世界临床数据进行临床预测方面展现出巨大前景。然而，近期研究主要考察的是其判别性能，其校准性能（即预测概率是否能准确反映绝对临床风险）在很大程度上仍属未知。这一空白限制了此类模型在高风险医疗场景中的应用，而在这些场景中，校准良好的风险估计对于指导治疗和预防决策至关重要。在本工作中，我们对智能体LLM架构、任务知识和工具使用如何影响临床预测中的校准性能进行了条件性理论分析。基于这些分析，我们提出了 C²Align——一个兼顾校准与临床对齐的框架，在保持甚至提升判别性能的同时优化校准。C²Align 对齐两个互补的智能体分支：一个由任务同质的 LLM 智能体组成的集成，以及一组……

    arXiv:2612.25160v1 Announce Type: new  Abstract: Agentic Large Language Models (LLMs) show great promise in clinical prediction using real-world clinical data. While recent studies have primarily examined their discrimination performance, their calibration performance (that is, whether predicted probabilities accurately reflect absolute clinical risk) remains largely unknown. This gap limits their use in high-stakes medical settings, where well-calibrated risk estimates are essential for guiding treatment and prevention decision-making. In this work, we provide conditional theoretical analyses of how agentic LLM architectures, task knowledge, and tool use affect calibration performance in clinical prediction. Motivated by these analyses, we propose $C^2$Align, a Calibrated and Clinically Aligned framework, to optimize calibration while maintaining or even improving discrimination. $C^2$Align aligns two complementary agent branches: an ensemble of task-homogeneous LLM agents and a set o
    
[^256]: 当随机水平难以超越时：用于轴承故障诊断与剩余使用寿命预测的精确置换零假设与退化基线

    When chance is hard to beat: exact permutation nulls and degenerate baselines for bearing fault diagnosis and remaining useful life

    [https://arxiv.org/abs/2612.25159](https://arxiv.org/abs/2612.25159)

    本文通过枚举小规模轴承数据集上所有可能的标签排列来构建精确置换零假设，揭示了许多诊断模型的表现仅相当于随机水平、深度基线实际学到的是轴承个体身份而非故障特征，从而为小样本故障诊断与寿命预测研究提供了严谨的评估基准。

    

    轴承故障诊断与剩余使用寿命（RUL）预测主要在最多仅包含几十个轴承的公开数据集上进行评估。窗口级数据划分导致的信息泄漏问题已被充分记录，但对于解读这类小数据集结果所需的参照基准，人们知之甚少。在故障诊断方面，我们通过枚举全部165个（XJTU-SY数据集）和462个（Paderborn数据集）保持类别不变的轴承标签排列，计算出精确的置换零假设。在仅有十一个轴承的情况下，无意义的标签排列在第95百分位数即可达到69.1%-76.4%的准确率（取决于模型及其输入）。我们的十一个归因结果中有六个落在其零假设区间内；在通过零假设检验的五个结果中，仅有三个经受住了Benjamini-Hochberg多重检验校正。一个标准的深度学习基线在两个实验台上均落在其零假设区间内（p = 0.79, 0.72），却能以99.5%和95.8%的准确率识别出单个轴承，这表明该模型学到的是轴承个体而非故障特征。样本量分析表明，检测……（原文摘要在此处截断）

    arXiv:2612.25159v1 Announce Type: cross  Abstract: Bearing fault diagnosis and remaining-useful-life (RUL) prediction are evaluated largely on public datasets of at most a few dozen bearings. Leakage from window-level splitting is well documented, but less is known about the reference points needed to interpret results from such small datasets. For diagnosis, we compute exact permutation nulls by enumerating all 165 (XJTU-SY) and 462 (Paderborn) class-preserving bearing labellings. With eleven bearings, meaningless labellings reach 69.1-76.4 % accuracy at the 95th percentile, depending on the model and its input. Six of our eleven attribution results fall inside their null; of the five that clear it, only three survive a Benjamini-Hochberg correction. A standard deep baseline stays inside its null on both rigs (p = 0.79, 0.72) yet identifies individual bearings at 99.5 % and 95.8 %, which suggests that it learns the bearings rather than the faults. Study-size analysis shows that detect
    
[^257]: 用于全波形建模与反演的物理监督收敛玻恩神经算子

    Physics-supervised Convergent Born Neural Operators for Full Waveform Modeling and Inversion

    [https://arxiv.org/abs/2612.25158](https://arxiv.org/abs/2612.25158)

    该论文提出物理监督收敛玻恩神经算子（CBNO），通过最小化收敛玻恩级数（CBS）不动点偏差来学习波场映射，摆脱了对成对波场标签和预计算目标波场的依赖，并利用频率分区的Axial-AFNO专家网络支持宽带预测，从而加速全波形建模与反演。

    

    全波形反演（FWI）对于地下资源勘探和地质灾害监测至关重要，但其计算成本仍然令人望而却步。基于深度学习的加速方法面临三个核心障碍：监督标签稀缺、物理约束训练不稳定，以及在宽带设置下难以实现精确的开边界建模。我们提出了物理监督收敛玻恩神经算子（CBNO），该框架的核心机制是通过最小化收敛玻恩级数（CBS）不动点偏差来学习波场映射，而无需成对的波场标签。采用完美匹配层（PML）的CBS更新提供了物理训练信号，从而避免了预先计算目标波场的需要。为支持宽带预测，频率分区的Axial-AFNO专家网络将共享低秩投影与轴感知和波数感知的门控机制相结合。训练好的代理模型随后被冻结并用于可微分……

    arXiv:2612.25158v1 Announce Type: cross  Abstract: Full Waveform Inversion (FWI) is vital for subsurface resource exploration and geological hazard monitoring, but remains computationally prohibitive. Deep learning-based acceleration faces three core obstacles: scarce supervised labels, unstable physics-constrained training, and difficulty in enforcing accurate open-boundary modeling under broadband settings. We propose Physics-supervised Convergent Born Neural Operators (CBNO), a framework whose central mechanism learns wavefield mappings without paired wavefield labels by minimizing a Convergent Born Series (CBS) fixed-point discrepancy. CBS updates with Perfectly Matched Layers (PML) provide the physical training signal, avoiding the need for precomputed target wavefields. To support broadband prediction, frequency-partitioned Axial-AFNO experts combine shared low-rank projections with axis- and wavenumber-aware gates. The trained surrogate is then frozen and used in differentiable 
    
[^258]: 固定惩罚探针下向量长度会改变MTEB分类任务的排名

    Vector length shifts MTEB classification rankings under a fixed-penalty probe

    [https://arxiv.org/abs/2612.23818](https://arxiv.org/abs/2612.23818)

    该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。

    

    用于文档路由和筛选的文本嵌入模型通常通过大规模文本嵌入基准（MTEB）来选择。其分类任务通过在每个类别的少量冻结向量上训练带有固定 $\ell_2$ 惩罚的逻辑回归探针来为模型打分，而将向量缩放 $c$ 倍等价于将该惩罚除以 $c^2$。对所有包含分类分数的254个英语模型进行审计后发现，58个模型根据其配置返回未归一化的向量，另有7个模型可能也是如此。通过基准自身的流程对其中37个模型重新评分，将每个向量归一化为单位长度（83%的官方任务分数在半分以内复现）。在单位长度下，所有37个模型在Banking77上的准确率均下降，而35个模型在TweetSentimentExtraction上的准确率上升。在七任务分类排名中，Kendall's $\tau_b$ 为0.955，共有715个模型对交换了排名顺序。37个模型中有30个排名下降，最多下降58位。

    arXiv:2612.23818v1 Announce Type: new  Abstract: Text-embedding models for routing and filtering documents are often chosen with the Massive Text Embedding Benchmark (MTEB). Its classification tasks score a model by training a logistic-regression probe with a fixed $\ell_2$ penalty on a few frozen vectors per class, and rescaling the vectors by $c$ is equivalent to dividing that penalty by $c^2$. An audit of the 254 English models with all classification scores finds 58 that return unnormalised vectors by their configuration and 7 more that probably do. Thirty-seven of them were re-scored through the benchmark's own pipeline with each vector normalised to unit length (83% of official task scores reproduce within half a point). At unit length, Banking77 accuracy falls for all 37 models and TweetSentimentExtraction accuracy rises for 35. In the seven-task classification ranking, Kendall's $\tau_b$ is 0.955 and 715 model pairs swap order. Thirty of the 37 models fall, by up to 58 places, 
    
[^259]: Saturn：面向物理系统的前沿时间序列基础模型

    Saturn: the frontier time-series foundation model for physical systems

    [https://arxiv.org/abs/2612.23735](https://arxiv.org/abs/2612.23735)

    该论文推出了面向物理系统的CAFE基准，首次在46个公开数据集上统一评估时间序列基础模型的冻结表示对运行工况识别、漂移检测与事件预测三类问题的编码能力，并发布了前沿物理系统时间序列基础模型Saturn。

    

    地球上没有任何数据源比工厂产生的数据更多——比所有每日YouTube上传内容加起来还要多一万倍——记录这些数据是为了回答来自物理系统的三个重要问题：系统当前处于哪种运行工况、是否正在偏离正常运行、以及是否即将发生事件。大多数时间序列基准测试评估的是数值预测能力，奖励的是适合金融、零售和网络流量的统计外推，而非捕捉支配制造、机器人和能源基础设施的真实物理动态。少数其他基准虽涵盖这三个问题，但每次只针对其中一个，从未将其结合起来。本文提出的CAFE基准填补了这一空白：在来自46个现有公开数据集的传感器轨迹上，通过模型冻结表示编码回答这三个问题所需的系统动态的程度来对其进行评判。现有的时间序列基础模型并不能为……学习更好的状态表示（原文摘要在此处截断）

    arXiv:2612.23735v1 Announce Type: cross  Abstract: No source on Earth produces more data than factories, 10,000 times more than all daily YouTube uploads combined, recorded to answer three important questions from a physical system: which operational regime it is in, whether it is drifting from nominal operation, and whether an event is coming. Most time-series benchmarks score value forecasting, rewarding statistical extrapolation suited to finance, retail, and web traffic rather than capturing the real physical dynamics that govern manufacturing, robotics, and energy infrastructure. A few others cover these three questions, but always one at a time, never together.   The CAFE benchmark presented in this work closes this gap. Across sensor traces from 46 existing public datasets, a model's frozen representation is judged on how well it encodes the system dynamics needed to answer all three questions.   Existing time-series foundation models do not learn better state representation for
    
[^260]: B-PAC：无需实数训练千万级逻辑门

    B-PAC: Training Ten Million Logic Gates Without Real Numbers

    [https://arxiv.org/abs/2612.23184](https://arxiv.org/abs/2612.23184)

    B-PAC提出了一种无需浮点权重的纯离散{0,1}训练方法，通过布尔传播、候选编辑评分与整合机制，首次将可训练的逻辑门网络规模扩展到一千万门级别。

    

    逻辑门网络在推理时通过无乘法的位运算可以高速运行，但其训练通常依赖于浮点优化。连续松弛方法在百万门规模下可能需要数十GB的内存，而许多现有的离散{0, 1}方法要么仅使用单一的门原语，要么只在几千个门的电路上得到验证。我们提出了B-PAC（布尔传播、累积与整合），一种直接在{0, 1}中学习门函数和线路连接、无需浮点权重的方法。每一步传播精确的位翻转效应（在汇聚路径上保留共同翻转，并在单线主干上简化为O(D)的反向AND扫描），通过四个真值表桶以闭式形式对候选编辑进行评分，并在固定的保留集上整合编辑。

    arXiv:2612.23184v1 Announce Type: cross  Abstract: Logic gate networks run fast at inference with multiplier-free bitwise operations, yet training them typically relies on floating-point optimization. Continuous relaxations can require tens of gigabytes of memory at million-gate scale, whereas many existing discrete $\{0, 1\}$ methods either use a single gate primitive or have been demonstrated only on circuits with a few thousand gates. We present \textbf{\method}\anon{\codefootnote}{} (\textbf{B}oolean \textbf{P}ropagation, \textbf{A}ccumulation, and \textbf{C}onsolidation), a method that learns gate functions and wire connections directly in $\{0, 1\}$ without floating-point weights. Each step propagates exact bit-flip effects (preserving co-flips across reconvergent paths and reducing to an $O(D)$ reverse \texttt{AND} sweep on single-wire spines), scores candidate edits in closed form from four truth-table buckets, and consolidates edits on a fixed holdout split. Using scalar loss 
    
[^261]: GaussW：基于权重分布的逐权重步长动量优化器

    GaussW: Momentum with Per-Weight Step Sizes from the Weight Distribution

    [https://arxiv.org/abs/2612.23077](https://arxiv.org/abs/2612.23077)

    GaussW 提出了一种利用权重在张量中自身位置（z 分数）通过高斯函数调节逐权重步长的动量优化器，虽然探索性实验显示其验证损失优于 AdamW，但预先设定的严格确认实验未能证实其相对 AdamW 的优势（不过在三项任务上均稳定优于动量 SGD）。

    

    自适应优化器通常根据梯度二阶矩估计来设定每个权重的步长。我们研究了一种不同的信号：权重自身在其张量中的位置。GaussW 仅维护单个动量缓冲区，按张量或按行将动量归一化为单位均方根，并将每个坐标的步长乘以权重 z 分数的高斯函数 exp(-z²/2τ²)，且该乘子仅作用于使权重远离张量均值的步长。若去掉高斯乘子，该方法退化为归一化动量 SGD，这提供了一个直接的消融实验。在探索性实验中，GaussW 在一个小型字符级 GPT 上达到了比调优后的 AdamW 更低的验证损失（1.448 对 1.496）。然而，一项预先设定的确认实验（设置基于留出数据选定，并使用 8 个全新随机种子）未能重现这一优势：与 AdamW 的配对差值的 95% 置信区间在 GPT、CIFAR-10 和 SST-2 上均包含零，而 GaussW 在这三项任务上均优于带动量的 SGD，并保留了 Adam 的一半（性能/特性）。

    arXiv:2612.23077v1 Announce Type: new  Abstract: Adaptive optimizers set each weight's step size from a second-moment estimate of its gradient. We study a different signal: the weight's own position in its tensor. GaussW keeps a single momentum buffer, normalises the momentum to unit root-mean-square per tensor or per row, and multiplies each coordinate's step by a Gaussian of the weight's z-score, exp(-z^2/2tau^2), applied only to steps that move the weight away from the tensor mean. Without the Gaussian it reduces to normalised momentum SGD, which gives a direct ablation. In exploratory runs, GaussW reaches a lower validation loss than tuned AdamW on a small character-level GPT (1.448 against 1.496). A confirmation fixed in advance, with settings chosen on held-out data and 8 fresh seeds, does not reproduce an advantage: the 95% intervals of the paired difference to AdamW include zero on GPT, CIFAR-10 and SST-2, while GaussW beats SGD with momentum on all three and keeps half of Adam
    
[^262]: 同一市场，不同像素：不变性训练能否修复金融视觉模型？

    Same Market, Different Pixels: Can Invariance Training Repair Financial Vision Models?

    [https://arxiv.org/abs/2612.22999](https://arxiv.org/abs/2612.22999)

    该论文首次系统量化了K线图渲染风格差异对金融视觉模型波动率预测的干扰，并通过对比多种风格增强与一致性正则化等不变性训练方法，探索如何让模型对相同市场的重新渲染保持预测稳定。

    

    蜡烛图（K线图）图像越来越多地被用作金融预测模型的输入，但一幅图像中既包含市场信息，也包含任意渲染器的选择。我们探究了训练用于预测下周已实现波动率的轻量级模型，在完全相同的市场窗口被重新绘制时，其预测是否能够保持一致。我们构建了来自37只多元化交易所交易基金（ETF）的20日窗口的成对64×64渲染图，并将2026年1月至7月保留为隔离的时间外测试集，其中包含1,036个预测。一个以标准方式训练的卷积神经网络（CNN）在其原生渲染器上取得了0.355的对数波动率平均绝对误差（MAE）和0.827的Spearman相关系数，但在深色模式下其MAE升至0.731，每个随机种子下的平均预测漂移为0.727。我们比较了离散风格增强、成对一致性正则化、二者与程序化渲染器随机化的组合、固定边缘表示以及紧凑型ResNet等方法。

    arXiv:2612.22999v1 Announce Type: cross  Abstract: Candlestick images are increasingly used as inputs to financial prediction models, but an image contains both market information and arbitrary renderer choices. We ask whether lightweight models trained to forecast next-week realized volatility preserve their predictions when the identical market window is redrawn. We construct paired 64 x 64 renderings of 20-day windows from 37 diversified exchange-traded funds (ETFs) and reserve January-July 2026 as a sequestered out-of-time test containing 1,036 forecasts. A canonically trained convolutional neural network (CNN) attains 0.355 log-volatility mean absolute error (MAE) and 0.827 Spearman correlation on its native renderer, but its MAE becomes 0.731 in dark mode and its mean per-seed prediction drift is 0.727. We compare discrete style augmentation, paired consistency regularization, their combination with procedural renderer randomization, a fixed edge representation, a compact ResNet,
    
[^263]: 思维链依赖性并不能保证可监控性

    Chain-of-Thought Reliance does not Guarantee Monitorability

    [https://arxiv.org/abs/2612.22997](https://arxiv.org/abs/2612.22997)

    本文首次系统实证研究发现，提高任务难度和思维链依赖性并不能保证模型的可监控性，在某些情况下甚至会使其降低多达30个百分点。

    

    思维链可监控性是指监控者能够判断模型是否正在采取不良行为的能力。该领域一个普遍的假设是：模型在处理困难任务时更易于被监控。因为仅仅提高任务难度会增加模型对思维链的依赖，而这反过来使思维链更可被监控——因为此时思维链无法被用于事后合理化。我们发现这种乐观的观点在实践中往往并不成立。本文首次对可监控性如何随任务难度和思维链依赖性变化进行了系统的实证研究。在基于提示的可监控性评估中（即监控模型是否使用了带有偏置性的输入特征），增加思维链依赖性并不能提高可监控性，甚至可能使其降低多达30个百分点。在某些设置中，这种下降与模型为更困难的任务生成更长的思维链相关；针对此，我们提出了一个简单的截断启发式方法。

    arXiv:2612.22997v1 Announce Type: new  Abstract: A prevailing hypothesis in chain-of-thought (CoT) monitorability, the ability of a monitor to determine whether a model is taking an undesirable action, is that models are more monitorable when working on difficult tasks. Simply increasing task difficulty increases a model's reliance on its CoT, which in turn makes the CoT more monitorable because it cannot be used for post-hoc rationalization. We find that this optimistic view often does not play out in practice. This paper presents the first systematic, empirical study of how monitorability varies with task difficulty and CoT reliance. In hint-based monitorability evaluations, which monitor for a model's usage of a biasing input feature, increasing CoT reliance does not improve monitorability, and can even reduce it by up to 30 percentage points. In some settings, this decrease is correlated with models generating longer CoTs for more difficult tasks; we propose a simple truncation heu
    
[^264]: 遗忘在 Actor-Critic 中存在于何处？持续强化学习中的组件级诊断与针对性保护

    Where Does Forgetting Live in Actor-Critic? Component-Wise Diagnosis and Targeted Protection in Continual Reinforcement Learning

    [https://arxiv.org/abs/2612.22921](https://arxiv.org/abs/2612.22921)

    该论文通过组件级诊断发现持续强化学习中actor-critic智能体的遗忘并非均匀分布（价值网络值误差最先上升、策略分歧随后出现、共享表示仍保留旧任务信息），并提出COMPASS方法实现组件级的针对性保护。

    

    按顺序学习任务的强化学习智能体往往会覆盖之前学到的内容。大多数现有方法通过预先决定保护什么来防止遗忘，例如同等保护每个权重或仅保护策略网络。然而，这种固定的选择是否与智能体实际遗忘的方式相匹配，却很少被检验过。为了探究这一点，我们在持续训练过程中探测了 actor-critic 智能体的策略网络、价值网络和共享编码器。我们发现遗忘远非均匀分布：价值网络的值误差最先上升，策略的分歧随之而来，而共享表示在任务性能已经崩溃后仍然编码着过去任务的信息。然而，当将相同的保护预算一次分配给某一个组件时，保护策略网络最能保留过去任务的性能，而保护价值网络保留得最少。基于这些发现，我们提出了 COMPASS（Component-wise Protection Assignment，组件级保护分配），在训练过程中……

    arXiv:2612.22921v1 Announce Type: cross  Abstract: Reinforcement learning agents that learn tasks in sequence tend to overwrite what they learned before. Most existing methods prevent this by deciding in advance what to protect, such as every weight equally or only the actor. However, whether such a fixed choice matches how the agent is actually forgetting has rarely been examined. To examine this, we probe the actor, the critic, and the shared encoder of actor-critic agents throughout continual training. We find that forgetting is far from uniform. The critic's value error rises first, the policy's divergence follows, and the shared representation still encodes past-task information after task performance has collapsed. Yet when the same protection budget is placed on one component at a time, protecting the actor preserves past-task performance and protecting the critic preserves the least. Guided by these findings, we introduce COMPASS (Component-wise Protection Assignment). During t
    
[^265]: 基于分配流匹配的逆折叠

    Inverse Folding with Assignment Flow Matching

    [https://arxiv.org/abs/2612.22708](https://arxiv.org/abs/2612.22708)

    提出InverseFlow，一种基于分配流匹配并行更新所有残基的逆折叠方法，相比LigandMPNN显著提升天然序列恢复率和复折叠率，同时将GPU生成时间缩短至三分之一。

    

    逆折叠是设计与给定主链和分子环境相兼容的蛋白质序列的任务。主流方法以自回归方式选择残基，所需步数随序列长度增长。在这项工作中，我们提出了InverseFlow，一种通过连续流匹配并行更新所有残基的消息传递神经网络。我们提出了分配流匹配的简洁公式，其中流速度是类别去噪后验的闭式函数，并通过交叉熵进行学习。这使我们能够推导出一种二阶采样器，在少量网络评估下即可保持精确。我们在来自FoldBench的1172个蛋白质复合物上对InverseFlow进行了基准测试。在相同多样性条件下，InverseFlow相比LigandMPNN将天然序列恢复率提高了1.6-2.3个百分点，复折叠率提高了1.2-5.3个百分点，同时仅需三分之一的GPU时间即可生成设计。

    arXiv:2612.22708v1 Announce Type: new  Abstract: Inverse folding is the task of designing protein sequences compatible with a given backbone and molecular environment. Leading approaches choose residues autoregressively, in a number of steps that grows with sequence length. In this work, we introduce InverseFlow, a message-passing neural network that updates all residues in parallel through continuous flow matching. We propose a simple formulation of assignment flow matching where the flow velocity is a closed-form function of the categorical denoising posterior, learned by cross-entropy. This lets us derive a second-order sampler that is accurate with few network evaluations. We benchmark InverseFlow on 1172 protein complexes from FoldBench. At matched diversity, InverseFlow improves native sequence recovery by 1.6-2.3 percentage points and refolding rate by 1.2-5.3 percentage points over LigandMPNN, while generating designs in a third of the GPU time.
    
[^266]: 编码即解码：从嵌入模型到可扩展的知识图谱基础模型

    Encode to Decode: Scalable Knowledge Graph Foundation Models from Embedding Models

    [https://arxiv.org/abs/2612.22051](https://arxiv.org/abs/2612.22051)

    本文提出首个面向超关系知识图谱的生成式表示学习方法MUZE，通过掩码离散扩散技术引入“事实生成”新任务，能够从任意掩码的查询中补全或从零生成完整事实。

    

    超关系知识图谱（HKG）能够有效表示复杂的事实。虽然在HKG中推断新知识是一个关键问题，但当前方法将其简化为简单的链接预测，假设事实中几乎所有实体和关系都是已知的，仅需填补单个空缺。然而，这种受限的假设在现实场景中可能并不成立，因为事实的多个甚至全部组成部分可能同时缺失。为了弥合这一差距，我们引入了一个名为“事实生成”的任务：从任意掩码的查询中生成有效的超关系事实，即补全部分观察到的事实或从零开始生成事实。我们提出了MUZE，这是首个针对HKG的生成式表示学习方法，它通过掩码离散扩散技术，学习在局部事实组件和HKG全局结构的条件下建模缺失组件的概率分布。

    arXiv:2612.22051v1 Announce Type: cross  Abstract: Hyper-relational knowledge graphs (HKGs) effectively represent complex facts. While inferring new knowledge in HKGs is a critical problem, current methods cast it as a simple link prediction, assuming that nearly all entities and relations within a fact are known, leaving only a single blank to be filled. However, this restricted assumption may not hold in real-world scenarios in which multiple, or even all, constituent components of a fact may be missing simultaneously. To bridge this gap, we introduce a task called fact generation: generating a valid hyper-relational fact from an arbitrarily masked query, i.e., completing a partially observed fact or generating a fact from scratch. We propose MUZE, the first generative representation learning method for HKGs that learns to model the probability distributions of missing components conditioned on the local fact components and global structure of HKGs via a masked discrete diffusion. MU
    
[^267]: 持续投喂：通过滚动时域动作推测加速AI智能体

    Keep Feeding: Accelerating AI Agents via Rolling-Horizon Action Speculation

    [https://arxiv.org/abs/2612.20946](https://arxiv.org/abs/2612.20946)

    本文提出RH-Spec调度器，通过时间滚动窗口与空间分支列表救援取代孤立的推测轮次，增强起草与验证的重叠，充分挖掘跨轮并行性，从而加速基于LLM的智能体的任务执行。

    

    基于大语言模型（LLM）的智能体通常通过顺序决策过程来解决任务，反复观察上下文并推理下一个动作。推测规划（SP）通过并行起草和执行多个动作来加速这一过程，但SP和动态SP基线仍然基于轮次运行，只有在当前动作批次被验证后才开始下一次迭代。尽管动态时域SP方法在短时域动作匮乏与长时域不匹配导致的浪费之间进行权衡，但它们仍然决定每轮起草多少动作，而不是何时生成新的候选动作，使得跨轮并行性未被充分挖掘。在本文中，我们提出了RH-Spec，这是一种滚动时域动作推测调度器，它以时间上的滚动窗口和空间上的分支列表救援取代孤立的推测轮次，以增强起草-验证的重叠。滚动窗口使更快的起草模型能够持续……（摘要在此处被截断）

    arXiv:2612.20946v1 Announce Type: new  Abstract: Large language model (LLM)-based agents typically solve tasks through sequential decision processes, repeatedly observing context and reasoning about the next action. Speculative planning (SP) accelerates this process by drafting and executing multiple actions in parallel, but the SP and dynamic SP baselines remain round-based, starting the next iteration only after the current action batch has been verified. Although dynamic-horizon SP methods trade off short-horizon action starvation against long-horizon mismatch-induced waste, they still decide how many actions to draft per round rather than when to generate new candidates, leaving cross-round parallelism underexploited. In this paper, we introduce RH-Spec, a Rolling-Horizon action Speculation scheduler that replaces isolated speculation rounds with a temporal rolling window and spatial branch-list rescue to enhance draft-verify overlap. The rolling window lets a faster draft model ad
    
[^268]: 一个模型，两种结论：以精确运气基线衡量GRPO何时锐化、何时拓展

    One Model, Two Verdicts: When GRPO Sharpens and When It Expands, Measured Against Exact Luck Baselines

    [https://arxiv.org/abs/2612.19439](https://arxiv.org/abs/2612.19439)

    本文利用精确的运气基线在Countdown任务上证明，GRPO的作用取决于输出格式：仅输出答案时它会坍缩到单一答案、只锐化而不拓展能力，而使用推理提示时则能提升整条pass@k曲线、实现真正的能力拓展。

    

    使用可验证奖励的强化学习能够提高模型的pass@1，但它是否也能提高大k值下的pass@k、从而真正拓展模型能解决的问题范围，这一问题仍存争议。我们在可以对不同假设做出精确判定的场景中检验这一问题。在Countdown任务上，使用同一个模型（Qwen3-0.6B）、同一个数据划分、同一套GRPO训练配方和两种输出格式，我们计算了精确的“目标盲”随机机会曲线，将每个训练后的模型与以相同方式解码的基础模型进行配对比较（每个问题采样n=2048个样本，并在k上给出同步置信带），同时将训练种子视为重复实验。最终得到两种结论：在仅输出答案的格式下，GRPO使模型在每个问题上坍缩为单一答案——pass@1从0.025升至0.117，而基础模型在k≥18后即被证明始终更优，且在所有种子和检查点上均如此；而在推理提示下，同样的训练配方提升了整条pass@k曲线（pass@1从0.166升至0.422，pass@1024从0.743升至0.862），在任一解码温度下，直到k=1024的每个k值上都被证明优于基础模型。

    arXiv:2612.19439v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards raises a model's pass@1; whether it also raises pass@k at large k, and so expands what the model can solve, is disputed. We test this question where the alternatives can be made exact. On Countdown, with one model (Qwen3-0.6B), one split, one GRPO recipe and two output formats, we compute exact target-blind chance curves, pair every trained model against the identically decoded base with simultaneous bands over k at n = 2048 samples per problem, and treat training seeds as replicates. Two verdicts result. With answer-only outputs, GRPO collapses onto one answer per problem: pass@1 rises from 0.025 to 0.117 and the base is certified ahead from k = 18 on, in every seed and checkpoint. With a reasoning prompt, the same recipe lifts the whole curve (pass@1 from 0.166 to 0.422; pass@1024 from 0.743 to 0.862), certified ahead at every k up to 1024 against the base at either decoding temperature.
    
[^269]: 超越奖励曲线：对RL后训练的系统成本进行剖析与预测

    Beyond the Reward Curve: Profiling and Predicting the Systems Cost of RL Post-Training

    [https://arxiv.org/abs/2612.19411](https://arxiv.org/abs/2612.19411)

    该论文通过对243次Qwen3运行的系统实验，剖析并预测了RL后训练的系统成本，发现算法选择是成本的主导因素，且请求空闲率更低并不意味着训练更快。

    

    在训练更新过程中观察到的奖励曲线掩盖了强化学习（RL）后训练的系统成本。这一成本取决于算法、rollout调度策略以及不断演进的策略所生成的token工作量。我们在参数量为0.6B、1.7B和4B的Qwen3模型上进行了243次运行实验来测量这一成本。我们将PPO、GRPO和DAPO三种算法与同步调度、tail batching以及SortedRL风格的on-policy调度进行交叉组合，默认对比使用三个随机种子，每种算法-调度组合进行六次工作负载扫描。我们分别追踪尝试生成和被接受的token数量、各阶段耗时、请求空闲时间、内存占用以及准确率。研究显示算法选择的影响占主导地位：在0.6B规模下，同步PPO每次更新需要237秒，而GRPO仅需168秒；在4B规模下，这一数字分别为414秒和266秒。同步DAPO会丢弃其生成的58-62%的响应token。更低的请求空闲时间并不一定意味着更快的训练：Sorted调度将GRPO的请求空闲率从51.2%降至30.7%，却将更新时间增加到203秒，并且在所有三个模型规模上都是GRPO和PPO中最慢的调度方式。

    arXiv:2612.19411v1 Announce Type: new  Abstract: Reward curves over training updates hide the systems cost of reinforcement learning (RL) post-training. This cost depends on the algorithm, rollout schedule, and token work the evolving policy generates. We measure this cost in 243 Qwen3 runs at 0.6B, 1.7B, and 4B parameters. We cross PPO, GRPO, and DAPO with synchronous, tail batching, and SortedRL style on-policy schedules, using three seeds for default comparisons and six workload sweeps per pair. We separately track attempted and accepted tokens, phase times, request idle, memory, and accuracy. Algorithm choice dominates. Synchronous PPO takes 237 seconds per update versus 168 for GRPO at 0.6B, and 414 versus 266 at 4B. Synchronous DAPO discards 58-62% of its generated response tokens. Lower request idle can still mean slower training. Sorted cuts GRPO request idle from 51.2% to 30.7%, yet raises update time to 203 seconds and is the slowest GRPO and PPO schedule at all three sizes. 
    
[^270]: 从扩散模型到实时：将音频驱动的说话人头像视频蒸馏为小型自回归虚拟形象的通用配方

    From Diffusion to Real Time: A Character-Agnostic Recipe for Distilling Audio-Driven Talking-Head Video into Small Autoregressive Avatars

    [https://arxiv.org/abs/2612.18661](https://arxiv.org/abs/2612.18661)

    该论文提出一种与角色无关的蒸馏配方，将音频驱动的扩散模型教师渲染结果压缩为仅 6.6M 参数的自回归模型，可仅凭语音实时生成 416x720 的说话人头像视频，达到约 13 倍实时速度，且无需关键点、3D 模型或逐角色调优。

    

    音频驱动的视频扩散模型（如 InfiniteTalk）能够生成令人信服的说话人头像视频，但每生成一秒的输出需要数个 GPU 秒的计算时间，因而无法驱动交互式虚拟形象。我们提出了一种蒸馏配方，将教师模型对单个角色几小时的渲染结果蒸馏为一个 6.6M 参数的自回归步进模型，该模型仅凭语音即可生成完整的 416x720 帧，在单张 GPU 上以约 13 倍实时速度运行，经 TensorRT 编译后每张 GPU 还可支持数十路并发的实时流。该配方对每个角色完全相同，无需关键点标注、无需 3D 模型、也无需针对单个角色的调优，其组成部分包括：一个每秒产生 5 个潜变量、编码器输入为五帧窗口的自编码器，头部稳定化处理，一个以自由运行方式训练的 L1 步进模型，一个用唇同步与感知损失训练且从不重新进入历史记录的嘴部专家模型，以及一个在冻结的 DINOv3 特征上通过判别器对抗训练的参考解码器。

    arXiv:2612.18661v1 Announce Type: cross  Abstract: Audio-driven video diffusion models such as InfiniteTalk produce convincing talking-head video, but they need several GPU-seconds for every second of output and cannot drive an interactive avatar. We present a recipe that distils a few hours of a teacher's renders of one character into a 6.6M-parameter autoregressive step model that generates the full 416x720 frame from speech alone, at about 13x real time on a single GPU and with dozens of concurrent real-time streams per GPU after TensorRT compilation. The recipe is identical for every character and needs no landmarks, no 3D model and no per-character tuning: an autoencoder at 5 latents per second whose encoder sees a five-frame window, head stabilisation, an L1 step model trained free-running, a mouth expert trained with lip-sync and perceptual losses that never re-enters the history, and a reference decoder trained adversarially against discriminators on frozen DINOv3 features. We 
    
[^271]: 人机决策中的“一致性陷阱”

    The Agreement Trap in Human-AI Decision-Making

    [https://arxiv.org/abs/2612.17588](https://arxiv.org/abs/2612.17588)

    该论文揭示了两阶段人机选拔流程中的“一致性陷阱”：即使算法筛选器与人类专家各自都能准确预测候选人质量，二者之间的过度一致仍会使整体选拔质量劣于随机初筛，并通过解析模型刻画了区分利弊的临界一致性阈值。

    

    在许多大规模筛选场景中，企业采用两阶段流程：先由算法筛选器对候选人进行初筛（生成候选短名单），再由人类专家评估短名单上的候选人并做出最终选择。在这些场景中，筛选器通常被训练来复现专家的决策，并依据其与专家的一致程度来评估其优劣。其背后的逻辑是：如果专家被公认为候选人质量的良好评判者，那么筛选器与专家之间更高的一致性必然有助于、或至少不会损害整体选拔质量。我们证明，当筛选器与专家之间存在过度一致时，筛选器反而可能损害整体选拔质量，效果甚至不如随机初筛——即使筛选器和专家各自都能较好地预测候选人质量。基于两阶段流程的解析模型，我们刻画了临界一致性阈值，高于该阈值时（摘要在此处截断）……

    arXiv:2612.17588v1 Announce Type: new  Abstract: In many high-volume selection settings, firms use a two-stage pipeline where an algorithmic screener shortlists candidates before a human expert evaluates the shortlisted candidates and makes the final selection. In these settings, the screener is often trained to reproduce expert decisions and evaluated based on how closely it agrees with the expert. The logic is that if the expert is known to be a good judge of candidate quality, then higher agreement between the screener and the expert must be helpful, or at least not harmful, to the overall selection quality. We show that when there is excessive agreement between the screener and the expert, the screener can be detrimental to the overall selection quality compared to random shortlisting, even when both the screener and the expert can predict candidate quality well on their own. Using an analytical model of a two-stage pipeline, we characterize the critical agreement threshold above w
    
[^272]: FR-FP4：面向大语言模型的容错FP4量化设计

    FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs

    [https://arxiv.org/abs/2612.15379](https://arxiv.org/abs/2612.15379)

    本文通过系统的位翻转故障注入实验揭示了不同FP4量化方案的故障敏感性，并提出FR-FP4——一种无需引入ECC等高开销机制即可在模型精度、数值保真度与容错能力之间取得平衡的容错FP4量化格式。

    

    大语言模型（LLM）在安全关键应用中的快速部署，对内存效率、能耗和可靠性提出了严苛的要求。低精度量化，特别是4位浮点（FP4）格式，已成为在保持高模型精度的同时降低内存和计算成本的有效方法。然而，FP4量化的大语言模型的容错能力在很大程度上仍未被探索。现有的缓解技术（如纠错码ECC）会产生大量的存储和能耗开销，从而削弱了FP4量化的优势。在这项工作中，我们对使用不同FP4量化方案量化的模型进行了系统的位翻转故障注入实验，以表征其故障敏感性。基于这些发现，我们提出了FR-FP4，这是一种容错的FP4量化格式，能够平衡模型精度、数值保真度和容错能力。

    arXiv:2612.15379v1 Announce Type: cross  Abstract: The rapid deployment of Large Language Models (LLMs) in safety-critical applications places stringent demands on memory efficiency, energy consumption, and reliability. Low-precision quantization, particularly 4-bit floating-point (FP4) formats, has emerged as an effective approach for reducing memory and computational costs while maintaining high model accuracy. However, the fault resilience of FP4-quantized LLMs remains largely unexplored. Existing mitigation techniques, such as Error-Correcting Codes (ECCs), incur substantial storage and energy overheads that diminish the benefits of FP4 quantization. In this work, we perform systematic bit-flip fault injection experiments on models quantized using different FP4 quantization schemes to characterize their fault sensitivity. Guided by these findings, we propose FR-FP4, a fault-tolerant FP4 quantization format that balances model accuracy, numerical fidelity, and fault resilience. Our 
    
[^273]: 容错量子神经网络中非线性的代价

    The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks

    [https://arxiv.org/abs/2612.14542](https://arxiv.org/abs/2612.14542)

    该论文提出了一个精度自适应编译器和符号验证方法，可将sigmoid等非线性激活编译为容错量子电路，相比查找表方法减少4.5-14倍的Toffoli门成本和约880倍的量子比特开销，同时保持与浮点计算几乎等效的精度。

    

    以相干方式运行神经网络（例如作为Grover搜索或振幅估计的预言机）要求每个激活函数都是可逆的Clifford+T电路。我们提出了一个精度自适应编译器，它能针对目标误差返回成本最低的此类电路，该编译器基于两个二进分段线性函数族构建（无加法器的DPWL-0和斜率复用的DPWL-SM），并配备一个符号模拟器，可证明每个电路对所有输入以及所有电路中途测量结果均正确。在16位输入下，一个sigmoid激活在宽松容差下仅需19-27个Toffoli门，在中等容差下需47-113个，比经过测量清理的SELECT-SWAP查找表方案减少4.5-14倍，并且在T深度上与早期表电路相当，同时量子比特数量减少约880倍。在20个基准数据集上进行交叉验证，所有平滑激活电路均与浮点计算等效，误差在±0.25个百分点以内。编译后的激活函数在多层感知机中占所有Toffoli门数量的中位数仅为1.5%。

    arXiv:2612.14542v1 Announce Type: cross  Abstract: Running a neural network coherently, for example as the oracle of Grover search or amplitude estimation, requires every activation to be a reversible Clifford+T circuit. We give a precision-adaptive compiler that returns the cheapest such circuit for a target error, built around two dyadic piecewise-linear families (adder-free DPWL-0 and slope-multiplexed DPWL-SM), and a symbolic simulator that proves every circuit correct for all inputs and all mid-circuit measurement outcomes. At 16-bit input, a sigmoid costs 19-27 Toffolis at loose tolerances and 47-113 at moderate ones, 4.5-14x fewer than a measurement-cleaned SELECT-SWAP table, and it matches the T-depth of earlier table circuits with about 880x fewer qubits. On 20 benchmark datasets with cross-validation, every smooth-activation circuit is equivalent to floating point within +/-0.25 percentage points. Compiled activations take a median 1.5% of all Toffolis in multilayer perceptro
    
[^274]: 面向机器学习工程师智能体系统的去混淆记忆机制

    A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems

    [https://arxiv.org/abs/2612.14007](https://arxiv.org/abs/2612.14007)

    提出DEC-MEM——一种有原则依据的去混淆记忆机制，当研发回合出现负面结果时通过反事实探查识别“假阴性假设”，避免ML工程师智能体因混淆因素错误淘汰有效研究假设。

    

    基于大语言模型（LLM）的智能体所具备的记忆机制能够实现跨回合（episode）的自我改进，从而扩展其自动化机器学习（ML）研发（R&D）端到端流程的能力。然而，现有的机器学习工程师智能体通常依据假设被测试所在回合的最终结果，来决定是否提升或降低该假设在记忆中的地位。这种基于结果的记忆更新存在严重的混淆问题：负面结果可能源于与假设本身无关的因素，导致有效假设被错误地降级并永久排除在后续研究之外。我们将那些在研发回合中因混淆因素而获得负面结果、但实际上真正有效的假设称为“假阴性假设”。本文提出DEC-MEM，一种用于对回合结果进行去混淆的、有原则依据的记忆机制。当某个研发回合产生负面结果时，DEC-MEM首先通过反事实探查该回合来识别（原文摘要到此截断）。

    arXiv:2612.14007v1 Announce Type: cross  Abstract: The memory mechanisms of large language model (LLM)-based agents enable cross-episode self-improvement, expanding their ability to automate the end-to-end process of machine learning (ML) research and development (R&D). However, existing ML engineer agents typically promote or demote hypotheses in memory based on the final outcome of the episode in which they are tested. Such outcome-based memory updates are highly confounded: a negative outcome may result from factors unrelated to the hypothesis itself, causing valid hypotheses to be incorrectly demoted and permanently excluded from subsequent research. We refer to genuinely valid hypotheses that receive a confounded negative outcome in an R&D episode as false-negative hypotheses. In this paper, we propose DEC-MEM, a principled memory mechanism for deconfounding episode outcomes. When an R&D episode yields a negative outcome, DEC-MEM first counterfactually probes the episode to identi
    
[^275]: MoE 模型中专家路由的可预测性有多高？

    How Predictable Is Expert Routing in MoE Models?

    [https://arxiv.org/abs/2612.13265](https://arxiv.org/abs/2612.13265)

    该论文提出统一框架量化 MoE 模型专家路由的可预测性，发现下一 token 约 90% 的专家激活可预测但随解码步数迅速衰减至 18%，且训练的预测器可恢复约一半的短期可预测性。

    

    混合专家模型通过扩展参数而不增加每 token 的计算量，推动了开放语言模型的前沿发展。MoE 系统的许多部分需要在路由器做出选择之前就知道某个 token 将使用哪些专家，这包括从较慢的内存中加载专家、平衡专家负载以及对未来 token 进行推测。这引出了一个基本问题：模型未来的计算有多少已经被其过去所决定？我们在一个统一框架中将这一问题形式化，把路由预测从当前 token 扩展到未来的解码步骤，并测量每个信号在层内、跨层以及跨步骤中对预测未来路由的贡献。在十六个 MoE 模型上的实验表明：(1) 对于下一个 token，约 90% 的专家激活是可预测的，而在 64 步之后这一比例降至仅约 18%；(2) 一个经过训练的预测器可以恢复下一步约一半的可预测性，并且（摘要在此处被截断）

    arXiv:2612.13265v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models have pushed the frontier of open language models by scaling parameters without scaling per-token compute. Many parts of an MoE system need to know which experts a token will use before the router selects them, from loading experts held in slower memory to balancing expert load and speculating on future tokens. This raises a basic question: how much of a model's future computation is already decided by its past? We formalize this question in a unified framework that extends routing prediction from the current token to future decoding steps, and we measure how much each signal, within and across layers and steps, contributes to predicting future routing. Across sixteen MoE models, we find that (1) about 90% of expert activation is predictable for the next token, while after 64 steps it drops to only about 18%; (2) a trained predictor can recover about half of this predictability for the next step, and the 
    
[^276]: VoxNexus-MT-0.6B：从结构压缩到超低比特的紧凑多语言翻译

    VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits

    [https://arxiv.org/abs/2612.13263](https://arxiv.org/abs/2612.13263)

    该论文提出仅6.31亿参数的紧凑翻译模型VoxNexus-MT-0.6B，通过结构压缩与量化感知训练实现33种语言的强大多对多翻译，性能超越参数量高达20亿的主流开源模型，其新颖的1.016比特MLP权重SPT1格式在极端压缩下仍保留大部分翻译质量。

    

    我们提出了VoxNexus-MT-0.6B，这是一个紧凑的编码器-解码器模型，可在33种语言及文字变体之间进行直接翻译。通过结构压缩、方向感知的多语言监督，以及互补的有监督训练和基于奖励的精细化训练，该模型以6.31亿参数实现了强大的多对多翻译能力。在FLORES和WMT24++的匹配语言子集上，该模型在COMETKiwi-XXL、XCOMET-XXL和MetricX-24-XL的综合得分上超越了被评估的参数量高达20亿的主流开源翻译模型。量化感知训练产生了两个紧凑的部署变体：Q4_0，其翻译质量接近BF16；以及SPT1（稀疏对三元1比特，Sparse-Pair Ternary 1-bit），这是一种新颖的混合精度格式，其MLP权重仅为1.016比特，在极端压缩下仍能保留模型的大部分翻译质量。我们报告了翻译质量、存储权衡以及单线程移动端推理性能。

    arXiv:2612.13263v1 Announce Type: new  Abstract: We present VoxNexus-MT-0.6B, a compact encoder-decoder model for direct translation across 33 languages and script variants. Structural compression, direction-aware multilingual supervision, and complementary supervised and reward-based refinement yield strong many-to-many translation with 631 million parameters. On matched language subsets of FLORES and WMT24++, the model outperforms the evaluated mainstream open-source translation models with up to 2B parameters on aggregate COMETKiwi-XXL, XCOMET-XXL, and MetricX-24-XL scores. Quantization-aware training produces two compact deployment variants: Q4_0, which closely approaches BF16 translation quality, and SPT1 (Sparse-Pair Ternary 1-bit), a novel mixed-precision format with 1.016-bit MLP weights that preserves much of the model's translation quality under extreme compression. We report translation quality, storage tradeoffs, and single-thread mobile inference performance.
    
[^277]: SRGuard：针对LLM智能体中间接提示注入的分步推理防护

    SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents

    [https://arxiv.org/abs/2612.12436](https://arxiv.org/abs/2612.12436)

    SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。

    

    间接提示注入（IPI）在工具响应中嵌入恶意指令，诱使大型语言模型（LLM）智能体发起未经授权的工具调用。现有防御方法要么留下较高的攻击成功率（ASR），要么以任务完成度显著下降为代价来阻止大多数攻击。我们提出了SRGuard，它通过引导式分步推理对每次工具调用得出判定结论。服务器预先填写的安全规则约束了推理空间，固定的溯源问题引导审计器追踪调用参数和触发词的来源，然后输出四级判定结论。由采用低秩适配（LoRA）微调的Qwen3-8B审计器与防御服务器共同构成SRGuard。在七个AgentDojo和AgentDyn测试集上，与11种基线防御方法相比，SRGuard在AgentDojo上的攻击成功率仅为0.8%至2.3%，在AgentDyn上为1.1%至3.5%，同时其任务完成度（Utility）超过了CaMeL、DRIFT和Progen。

    arXiv:2612.12436v1 Announce Type: cross  Abstract: Indirect prompt injection (IPI) embeds malicious instructions in tool responses and induces large language model (LLM) agents to issue unauthorized tool calls. Existing defenses either leave a high attack success rate (ASR) or block most attacks at the cost of a marked drop in task completion. We propose SRGuard, which derives the verdict on each tool call through guided step-by-step reasoning. Security rules prefilled by the server constrain the reasoning space, and fixed provenance questions guide the auditor in tracing the sources of the call arguments and trigger words before it outputs a four-level verdict. The auditor, Qwen3-8B fine-tuned with low-rank adaptation (LoRA), and a defense server together constitute SRGuard. On the seven AgentDojo and AgentDyn suites, against 11 baseline defenses, SRGuard reaches an ASR of 0.8% to 2.3% on AgentDojo and 1.1% to 3.5% on AgentDyn, where its Utility exceeds that of CaMeL, DRIFT and Progen
    
[^278]: 学习的KV缓存补偿究竟修复了什么

    What Learned KV-Cache Compensation Actually Repairs

    [https://arxiv.org/abs/2612.11620](https://arxiv.org/abs/2612.11620)

    本文提出CalKV补偿方法，并通过实验证明联合校准的学习型KV缓存补偿修复的主要是与被丢弃内容无关的系统性偏移，因此相同大小的无统计信息适配器即可达到同等效果。

    

    压缩预训练Transformer键值（KV）缓存的方法会保留部分历史token并丢弃其余token，许多方法还会为被丢弃的token添加紧凑的补偿，例如它们的平均键和值。无需训练的补偿作用甚微，而我们设计的学习型补偿只有在所有压缩层针对完整模型的预测进行联合校准时才有效；若逐层拟合则毫无增益。我们探究这种校准究竟修复了什么。我们的补偿方法CalKV使用两个小型网络来修正被丢弃token的平均键和值。即使使用另一文档的统计信息（而非其自身的），它仍能保留82-92%的增益，而一个相同大小、不使用任何统计信息的适配器在我们测试的两个模型上均能达到与之相当的效果。因此，联合校准所修复的主要是一种不依赖于被丢弃内容的系统性偏移，这也解释了为什么存储容量大65倍的循环状态并未表现更佳。

    arXiv:2612.11620v1 Announce Type: cross  Abstract: Methods that compress the key-value (KV) cache of a pretrained Transformer keep some past tokens and discard the rest, and many add a compact compensation for the discarded tokens, such as their mean key and value. Training-free compensations help little, and the learned ones we designed help only if all compressed layers are calibrated together against the full model's predictions; fitted layer by layer, they give no gain. We ask what such a calibration repairs. Our compensation, CalKV, corrects the discarded tokens' mean key and value with two small networks. Given another document's statistics instead of its own, it keeps 82-92% of its gain, and an adapter of the same size that sees no statistics matches it on both models we tested. What joint calibration repairs is therefore mostly a systematic shift that does not depend on the discarded content, which explains why a recurrent state that stores 65 times more does no better; the doc
    
[^279]: 后训练的大语言模型在Hadamard除法下可能具有幂律衰减谱的参数更新

    Post-training LLMs could have parameter updates with power-law decayed spectra under Hadamard division

    [https://arxiv.org/abs/2612.11315](https://arxiv.org/abs/2612.11315)

    研究发现后训练LLM的参数更新是高秩的，但其与预训练参数逐元素幂的Hadamard除法呈现幂律衰减谱（衰减指数大于3），据此提出了HaFT方法。

    

    大语言模型在各类任务中展现出强大的性能。典型的LLM训练过程包括预训练和后训练，其中在后训练阶段对预训练LLM进行全参数微调会产生高昂的计算成本。为了降低成本，参数高效微调方法（如低秩适配LoRA）使用低秩矩阵来表示参数更新。然而，这种表示能否捕捉后训练LLM中实际观察到的参数更新结构，仍然缺乏充分研究。通过检查42对预训练与后训练LLM中的138,884个模块，我们证明了参数更新本身是高秩的，而参数更新与预训练参数的逐元素幂之间的Hadamard除法具有幂律衰减谱，其衰减指数大于3，这意味着它具有低数值秩。基于这一发现，我们提出了HaFT，

    arXiv:2612.11315v1 Announce Type: cross  Abstract: Large language models (LLMs) have demonstrated strong performance across diverse tasks. A typical training process of LLMs includes pre-training and post-training, where full fine-tuning parameters in pre-trained LLMs during post-training incurs substantial computational costs. To reduce the costs, parameter-efficient fine-tuning methods such as low-rank adaptation represents parameter updates with low-rank matrices. However, whether this representation captures the structure of parameter updates observed in post-trained LLMs remains underexplored. By examining 138,884 modules across 42 pairs of pre-trained and post-trained LLMs, here we show that the parameter updates are of high rank and that Hadamard division between parameter update and elementwise power of pre-trained parameters possesses power-law decayed spectra with decay exponents larger than 3, implying that it has low numerical rank. Built on this finding, we introduce HaFT,
    
[^280]: 递归任务演化：面向终端智能体的学习者引导式任务构建

    Recursive Task Evolution: Learner-Guided Task Construction for Terminal Agents

    [https://arxiv.org/abs/2612.10994](https://arxiv.org/abs/2612.10994)

    提出递归任务演化（RTE）方法，通过分析智能体在现有任务中的失败尝试和中间状态，自动进行技能嫁接与状态嫁接来迭代构建新训练任务，从而针对性地强化智能体短板并提升其在终端任务基准上的表现。

    

    arXiv:2612.10994v1 公告类型：新论文 摘要：环境规模的扩展增加了可用于训练终端智能体的可执行任务集合。我们提出了递归任务演化，它利用模型在现有任务上的尝试来决定接下来构建什么。终端智能体的尝试可以揭示它遗漏的操作，以及它需要更多练习的中间状态。RTE 利用这些信号来决定新的训练任务应该包含哪些要求，以及应该从哪里开始。技能嫁接将现有任务加以调整，使其需要模型难以应用的技能；而状态嫁接则从模型曾达到的中间状态构建新任务。一轮中构建的任务可以作为下一轮的种子。环境构建器负责实现每一项改动，另一个独立的验证器作者则根据公开指令和生成的环境编写测试。我们进行了两轮演化，共使用 5.8k 条经审查的轨迹进行监督微调。在 Terminal-Bench 2.1 上，Qwen3.5（摘要在此处截断）

    arXiv:2612.10994v1 Announce Type: new  Abstract: Environment scaling expands the set of executable tasks available for training terminal agents. We introduce Recursive Task Evolution (RTE), which uses a model's attempts on existing tasks to decide what to build next. A terminal agent's attempts can reveal operations it misses and intermediate states where it could use more practice. RTE uses these signals to decide what new training tasks should require and where they should begin. Skill grafting adapts an existing task to require a skill the model struggles to apply, while state grafting builds a new task from an intermediate state the model reached. Tasks constructed in one round can seed the next. An Environment Builder implements each change, and a separate Verifier Author writes tests from the public instructions and the resulting environment. We perform two rounds of evolution and use a total of 5.8k reviewed trajectories for supervised fine-tuning. On Terminal-Bench 2.1, Qwen3.5
    
[^281]: RSI4S-Bench：面向科学的递归自我改进基准测试

    RSI4S-Bench: Benchmarking Recursive Self-Improvement for Science

    [https://arxiv.org/abs/2612.10785](https://arxiv.org/abs/2612.10785)

    该论文提出了RSI4S-Bench，首个在五个科学领域的48个研究项目中系统评估AI递归自我改进能力的基准测试，涵盖改进研究程序、Meta Agent自我修改以及进化智能体跨任务迁移三个层级。

    

    长周期科学研究需要能够收集数据、运行实验并改进自身方法的AI智能体。递归自我改进（RSI）将这一能力从改进科学解决方案扩展到改进产生这些方案的程序，包括自我改进器本身。然而，当前模型在科学领域能否做到这一点仍不清楚：现有基准要么固定智能体设计，要么仅在机器学习和机器人领域研究RSI。我们提出了RSI4S-Bench，一个在五个科学领域的48个研究项目中评估RSI的基准测试。智能体从有限数据出发，在过程中请求更多标注或实验，并在共享预算下修改其研究程序。我们评估了三个层级，其中Meta Agent作为自我改进器：在固定Meta Agent下改进研究程序（L3）、让Meta Agent修改自身（L4）、以及将进化后的智能体迁移到新任务（L5）。我们在七个大语言模型上进行了评测（摘要在此处截断）。

    arXiv:2612.10785v1 Announce Type: new  Abstract: Long-horizon scientific research requires AI agents that collect data, run experiments, and refine their methods. Recursive self-improvement (RSI) extends this capability from improving scientific solutions to improving the programs that produce them, including the self-improver itself. However, how well current models can do this in science remains unclear: existing benchmarks either fix the agent design or study RSI in machine learning and robotics. We introduce RSI4S-Bench, a benchmark for evaluating RSI across 48 research projects in five scientific domains. Agents start with limited data, request more labels or experiments along the way, and revise their research programs under a shared budget. We evaluate three levels, with a Meta Agent as the self-improver: improving the research program under a fixed Meta Agent (L3), letting the Meta Agent modify itself (L4), and transferring evolved agents to new tasks (L5). Across seven LLMs (t
    
[^282]: 稀有即特异：大语言模型中稀有词上下文的Zipf标度律

    Rarity is Specificity: A Zipf Scaling Law of Context for Rare Words in Large Language Models

    [https://arxiv.org/abs/2612.09209](https://arxiv.org/abs/2612.09209)

    该论文发现词的主题特异性随频率排名呈Zipf幂律增长（约r^0.25），并证明大语言模型在其内部表征中编码了这一稀有词上下文规律。

    

    稀有词比高频词携带更多的上下文信息，但究竟多多少，以及语言模型如何利用这些上下文，此前一直没有被清晰地测量过。使用经过校准（在打乱文本上读数为零）的无偏碰撞估计器，我们发现了一个与模型无关的上下文Zipf定律：一个词的主题特异性随其频率排名呈幂律增长，大约为 r^0.25，该规律在四个英语语料库和德语维基百科上均得到验证（指数分别为0.22与0.23），而下一个词的可预测性则保持平稳。语言模型编码了这一规律。在Phi-3.5和Qwen3-4B中，稀有词单独出现时能强烈预测其周围的段落，但在连续文本中却很容易被替换，因为上下文已经提供了主题；稀有词还会在更长的距离上影响隐藏状态，并在嵌入空间中占据比频率所能解释的更为孤立的区域，这在四个模型家族中均得到验证。沿着该曲线延伸到稀有词之外并不会得到抽象概念：在词、短语、稀疏自编码器……

    arXiv:2612.09209v1 Announce Type: new  Abstract: Rare words carry more context than frequent ones, but how much more, and how language models use it, has not been measured cleanly. Using bias-free collision estimators calibrated to read zero on shuffled text, we find a model-free Zipf law of context: a word's topical specificity grows as a power of its frequency rank, roughly r^0.25, across four English corpora and German Wikipedia (exponent 0.22 vs. 0.23), while next-word predictability stays flat. Language models encode this law. In Phi-3.5 and Qwen3-4B, a rare word on its own strongly predicts its surrounding passage, yet is cheap to replace in running text, where context already supplies the topic; rare words also influence hidden states over longer distances, and occupy more isolated regions of embedding space beyond what frequency explains, across four model families. Following the curve past rare words does not lead to abstract concepts: across words, phrases, sparse-autoencoder
    
[^283]: Krum 库：基于编排的 Python 拜占庭容错机器学习自动化实验

    Krum, the Library: Automated Byzantine Machine Learning Experiments in Python with Orchestration

    [https://arxiv.org/abs/2612.08270](https://arxiv.org/abs/2612.08270)

    Krum 是一个基于 PyTorch 的开源 Python 库，用于拜占庭容错分布式机器学习实验，其核心创新在于编排层能够自动化管理参数扫描、追踪实验指标并生成可分析的结果表。

    

    我们提出了 Krum，一个基于 PyTorch 构建的 MIT 许可开源 Python 库，用于拜占庭容错的分布式机器学习，其架构分为三层。基础层提供了最先进的梯度聚合规则、攻击方法以及一系列连续的数据划分器，并配有零拷贝模型包装器，所有这些都基于无状态、可扩展的接口。仿真层忠实地复现了三种已发表实验协议，涵盖集中式和去中心化两种拓扑结构。编排层是 Krum 的核心差异化功能，它接受用户自定义的实验函数，自动跟踪运行参数和带类型的指标，并从完整的参数扫描中生成可直接分析的结果表，且仅重新运行过期的实验。Krum 可在 https://github.com/calicarpa/krum 获取。

    arXiv:2612.08270v1 Announce Type: new  Abstract: We present Krum, an MIT-licensed, open-source Python library for Byzantine-resilient distributed machine learning built on PyTorch, organized in three layers. Primitives provide state-of-the-art gradient aggregation rules, attacks, and a continuum of data partitioners, together with a zero-copy model wrapper, behind stateless, extensible interfaces. Simulations faithfully reproduce three published experimental protocols across both centralized and decentralized topologies. Orchestration, Krum's key differentiator, accepts user-defined experiment functions, automatically tracks run parameters and typed metrics, and produces ready-to-analyze result tables from full parameter sweeps, re-running only stale runs. Krum is available at https://github.com/calicarpa/krum .
    
[^284]: 机器学习势函数中的电荷与自旋不自洽性限制了尺寸外推

    Charge and spin inconsistencies limit size extrapolation in machine-learned potentials

    [https://arxiv.org/abs/2612.07113](https://arxiv.org/abs/2612.07113)

    该论文发现九种主流机器学习原子间势均存在电荷与自旋的尺寸一致性违反，加入中性分子片段时电离能预测误差可达数eV至数百eV，其根源在于模型对整数电荷处能量斜率不连续性的低估，且该误差可从孤立分子性质定量预测。

    

    机器学习原子间势有望在传统量子力学无法企及的尺度上实现电子结构精度。然而，即使远处加入的分子本应保持中性，添加这些中性分子也可能改变移除单个电子的预测代价。利用精确的解离极限，我们在九个公开势函数中识别出了尺寸一致性违反：相对于各模型自身的整数态能量，分子对的误差达数eV，64个片段的误差达数百eV，尽管这些模型的分子电离能精度约为0.1 eV。复制全局电荷标签会产生线性增长的误差，而虚假地稳定分数电荷则产生趋于饱和的误差；二者均可从孤立分子定量预测，并与整数电荷处被低估的能量斜率不连续性有关。相关的不自洽性还会扭曲分子间作用力、结构弛豫以及自由基二聚体等性质的计算。

    arXiv:2612.07113v1 Announce Type: cross  Abstract: Machine-learned interatomic potentials promise electronic-structure accuracy at scales inaccessible to conventional quantum mechanics. Yet adding distant neutral molecules can alter the predicted cost of removing a single electron, even when those molecules should remain neutral. Using the exact dissociation limit, we identify size-consistency violations across nine public potentials: errors reach several eV for pairs and hundreds of eV for 64 fragments relative to each model's own integer-state energies, despite approximately 0.1 eV molecular ionization-energy accuracy. Copying global charge labels produces linearly growing errors, whereas spuriously stabilizing fractional charges produces errors that saturate; both are quantitatively predictable from isolated molecules and linked to the underestimated energy-slope discontinuity at integer charge. Related inconsistencies distort intermolecular forces, structural relaxation, radical di
    
[^285]: 使用数字孪生实现蜂窝定位的鲁棒特定站点学习

    Robust Site-Specific Learning for Cellular Positioning Using Digital Twins

    [https://arxiv.org/abs/2612.04913](https://arxiv.org/abs/2612.04913)

    该论文提出利用数字孪生（基于3D地图）生成合成训练数据，并结合对传播路径施加扰动的高效数据增强方法，解决了城市蜂窝网络定位中标注数据稀缺的难题，从而训练出鲁棒的特定站点定位模型。

    

    我们研究了在宽带MIMO蜂窝系统中基于上行链路射频特征进行定位的数据驱动模型，重点关注基于GNSS的定位往往产生较大误差的密集城市环境。在这种环境中，多径传播产生的时空特征是位置和环境的函数，但开发利用这些特征的特定站点定位模型的一个关键困难在于标注训练数据的可获得性。另一方面，地理数据和射线追踪工具日益普及，使得能够生成“无限”量的合成数据。因此，我们提出了一种利用数字孪生训练特定站点模型的方法，该方法通过3D地图捕获环境中相对持久的几何结构，并采用高效的数据增强手段，通过对给定位置获得的传播路径施加扰动来捕获环境的可变方面……

    arXiv:2612.04913v1 Announce Type: cross  Abstract: We investigate data-driven models for positioning based on uplink RF signatures in wideband MIMO cellular systems, focusing on dense urban environments where GNSS-based positioning often incurs large errors. Multipath propagation in such settings leads to spatio-temporal signatures which are a function of the position and the environment, but a key difficulty in developing site-specific positioning models that exploit these is the availability of labeled training data. On the other hand, the increased availability of geographic data and ray tracing tools enables generation of "unlimited" amounts of synthetic data. We therefore propose an approach to training site-specific models using digital twins which capture the relatively persistent geometry of the environment via 3D maps, with efficient data augmentation to capture variable aspects of the environment by perturbations to the propagation paths obtained for a given position, obviati
    
[^286]: 受控尺度下的叠加与对抗鲁棒性

    Superposition and Adversarial Robustness Under Controlled Scale

    [https://arxiv.org/abs/2612.00222](https://arxiv.org/abs/2612.00222)

    通过控制激活值尺度并采用预注册决策规则，本研究证明对抗训练导致“叠加”度量下降是尺度假象，而有效特征计数在缩放后依然上升，说明尺度因素混淆了以往关于对抗训练与模型可解释性关系的结论。

    

    两篇已发表的研究在对抗训练如何影响“叠加”这一现象上得出矛盾结论：一项发现叠加下降，另一项发现上升；这两种度量都被用于评判鲁棒模型的可解释程度。由于对抗训练会改变权重和激活值的大小，而每种度量都对大小敏感，我们因此研究了尺度的作用：通过将激活值全局重新缩放到统一范数，并采用预先注册的决策规则。在一个玩具模型中，范数匹配的权重惩罚至少能达到与对抗训练相当的鲁棒性，因此两种权重度量的下降只是尺度造成的人为假象；在二十个CIFAR-10的ResNet-18网络上，有效特征计数在重新缩放后依然上升，其斜率仅降低9.5%，而归一化TopK误差同样上升，与其已发表的下降结论相反。由此可见，尺度能够解释玩具模型中权重度量的下降，但无法解释有效特征计数的上升，后者反映的是激活活动的广度而非存储的特征数量。

    arXiv:2612.00222v1 Announce Type: cross  Abstract: Two published measures disagree on how adversarial training affects superposition, one finding that it falls and the other that it rises; each is used to judge the degree to which robust models are interpretable. Since adversarial training changes the size of weights and activations, and each measure responds to size, we investigate the role of scale, with a global rescale of activations to a common norm and a preregistered decision rule. In a toy model, a norm-matched weight penalty is at least as robust as adversarial training, so the fall of both weight measures is a scale artifact; on twenty CIFAR-10 ResNet-18s, the effective feature count still rises under the rescale, with its slope reduced by only 9.5%, and the normalized TopK error also rises, opposite to its published fall. Scale thus explains the fall of the toy's weight measures but not the rise in the effective count, which reads breadth of activity rather than stored featu
    
[^287]: 非嵌套最小二乘模型平均：预言机改进与自适应候选模型构建

    Non-nested least-squares model averaging: oracle improvement and adaptive candidate model construction

    [https://arxiv.org/abs/2611.40981](https://arxiv.org/abs/2611.40981)

    本文提出残差化模型平均重要性（RMAI）与逐步纳入候选的预言机路径分析，精确刻画了非嵌套最小二乘模型平均相对于模型选择的三种渐近改进情形，并证明在相关设计下少量候选模型即可保留全子集平均预言机增益中非消失的比例。

    

    我们研究非嵌套最小二乘模型平均（MA）何时能优于模型选择（MS），以及候选模型的构建如何保持这些改进。给定一种模型平均方法，一个模型对平均的贡献取决于与之组合的其他模型。我们引入残差化模型平均重要性（RMAI）来量化这种依赖关系，并分析了一条逐步纳入候选模型并重新优化平均权重的预言机路径。通过对预言机增益的精确分解，并结合模型几何结构上的条件，我们刻画了三种渐近情形：渐近等价、非消失的比例改进，以及风险阶数上的改进。我们进一步在正交性条件下建立了全子集平均预言机的有限路径逼近，并证明在相关设计下，即使是较小的候选模型集合也能保留其增益中非消失的比例。

    arXiv:2611.40981v1 Announce Type: cross  Abstract: We study when non-nested least-squares model averaging (MA) improves upon model selection (MS) and how candidate construction may preserve these improvements. Given an MA method, a model's contribution to the average depends on the other models with which it is combined. We introduce residualized model-averaging importance (RMAI) to quantify this dependence and analyze an oracle path that successively admits candidates and reoptimizes the averaging weights. Through an exact decomposition of the oracle gain, together with conditions on the model's geometric structure, we characterize three asymptotic regimes: asymptotic equivalence, nonvanishing proportional improvement, and improvement of the risk order. We further establish finite-path approximation for the all-subset averaging oracle under orthogonality and show that, under a correlated design, even small candidate collections can retain a nonvanishing fraction of its gain. These res
    
[^288]: 信息限制下的尖锐预测遗憾：规范损失与奇异极限

    Sharp Prediction Regret under Information Restriction: Canonical Losses and Singular Limits

    [https://arxiv.org/abs/2611.39598](https://arxiv.org/abs/2611.39598)

    该论文在未解析波动幅度与概率过渡层宽度同时趋于零的联合奇异极限下，为严格真规范损失下的二元预测推导出最小值仅依赖阈值分布前两阶矩的精确积分阈值—损失恒等式，并沿任意联合路径建立了尖锐的渐近遗憾等价与渐近最优的显式校准。

    

    我们研究非线性逼近的联合奇异极限，其中未解析信号波动的幅度与概率过渡层的宽度同时趋于零。对于严格真规范损失下的二元预测，我们推导出一个精确的积分阈值—损失恒等式，其最小值仅通过阈值分布的前两阶矩依赖于该分布，并刻画了容许这一性质的损失坐标。在决策边界处的局部化以及独立的相对误差分析，为沿任意联合路径的匹配光滑规范连接函数建立了尖锐的渐近等价，从而将方差控制的总体遗憾与标准差控制的总体遗憾联系起来。由此得到的显式校准是渐近最优的，且无需归一化残差依分布收敛。积分遗憾的精确 Wasserstein 表示进一步区分了普遍性（摘要在此处被截断）。

    arXiv:2611.39598v1 Announce Type: new  Abstract: We investigate the joint singular limit of nonlinear approximation in which both the magnitude of unresolved signal fluctuations and the width of a probabilistic transition layer tend to zero. For binary prediction under strictly proper canonical losses, we derive an exact integrated threshold-loss identity whose minimum depends on the threshold distribution only through its first two moments, and characterise the loss coordinates admitting this property. Localisation at the decision boundary and a separate relative-error analysis establish a sharp asymptotic equivalent for matched smooth canonical links along arbitrary joint paths, connecting variance-controlled and standard-deviation-controlled population regret. The resulting explicit calibration is asymptotically optimal without requiring convergence in distribution of the normalised residual. An exact Wasserstein representation of integrated regret further distinguishes the universa
    
[^289]: 语义光圈：在竞争性视觉内容下识别结构

    Semantic Apertures: Recognizing Structure Under Competing Visual Content

    [https://arxiv.org/abs/2611.39184](https://arxiv.org/abs/2611.39184)

    该论文提出了“语义光圈”基准数据集，用于评估当目标物体的轮廓孔径透过浓雾暴露无关场景内容时的结构识别能力，发现现有视觉模型在此类竞争性视觉内容下准确率大幅崩溃，而人类识别准确率仍可达69.83%。

    

    物体的轮廓即使在揭示无关视觉内容的情况下，也能为其身份提供线索，就像在起雾的镜子上擦出的形状一样。我们提出了语义光圈，这是一个由100个类别的600张照片构建的14,400张合成图像组成的基准数据集，其中一个由目标衍生的光圈透过浓雾暴露独立分配的场景内容，使我们能够在改变的可见性和视觉外观条件下检验结构识别。在八个冻结检查点上，top-1准确率从孤立结构上的12.44%–65.06%下降到最终合成图像上的0.17%–23.08%。匹配的构建阶梯实验表明，放置阶段在很大程度上保留了识别能力，而准确率在浓雾暴露阶段崩溃。在另一项针对500张选定最终合成图像的十选一人类研究中，图像宏平均准确率达到69.83%。配对干预实验表明，即使暴露内容发生变化，正确的几何形状仍然会增加目标证据。

    arXiv:2611.39184v1 Announce Type: cross  Abstract: An object's outline can provide cues to its identity even when it reveals unrelated visual content, as in a shape wiped into a fogged mirror. We introduce Semantic Apertures, a benchmark of 14,400 composites built from 600 photographs across 100 categories, in which a target-derived aperture exposes independently assigned scene content through heavy fog, allowing us to examine structural recognition under altered visibility and visual appearance. Across eight frozen checkpoints, top-1 accuracy falls from 12.44--65.06% on isolated structure to 0.17--23.08% on final composites. A matched construction ladder shows that the placement stage largely preserves recognition, while accuracy collapses at the heavy-fog stage. In a separate ten-choice human study on 500 selected final composites, image-macro accuracy reaches 69.83%. Paired interventions show that correct geometry still increases target evidence, even as changes to the exposed (carr
    
[^290]: CEFIRA：面向计算连续体的VNF性能预测模块化相关性感知集成模型

    CEFIRA: Modular Correlation-Aware Ensemble for VNF Performance Forecasting in Computing Continuum

    [https://arxiv.org/abs/2611.36441](https://arxiv.org/abs/2611.36441)

    CEFIRA通过模块化设计联合建模VNF内部指标相关性、VNF间拓扑依赖以及故障感知门控机制，实现了计算连续体中更贴近真实场景的VNF性能与资源需求准确预测。

    

    准确预测虚拟网络功能（VNF）性能指标对于网络功能虚拟化（NFV）环境中的主动式资源管理至关重要。然而，现有方法通常将每个VNF建模为孤立的时间序列，将性能指标视为相互独立的通道，并假设系统在无故障状态下运行。这三种简化限制了它们在真实服务功能链（SFC）中的适用性。本文提出了CEFIRA，一种VNF资源需求预测模型，能够联合捕获VNF内部性能指标相关性、VNF间拓扑依赖关系以及异构的时间动态特性。CEFIRA由三个专用模块组成：残差模块学习每个VNF内部的指标相关性；拓扑感知的门控消息传递模块在SFC图上传播VNF潜在状态，同时通过二进制崩溃指示器进行门控，以抑制来自崩溃或……（摘要在此处被截断）

    arXiv:2611.36441v1 Announce Type: new  Abstract: Accurate forecasting of Virtual Network Function (VNF) performance indicators is essential for proactive resource management in Network Function Virtualization (NFV) environments. However, existing approaches typically model each VNF as an isolated time series and treat performance metrics as independent channels, and assume failure-free operation. These three simplifications limit their applicability to real-world Service Function Chains (SFCs). This paper proposes CEFIRA, a VNF resource demand forecasting model that jointly captures Intra-VNF performance metrics correlation, Inter-VNF topological dependency, and heterogeneous temporal dynamics. CEFIRA is composed of three dedicated modules. A residual module learns Intra-VNF correlations within each VNF. A topology-aware gated message-passing module propagates latent VNF states across the SFC graph while gating on a binary crash indicator to suppress corrupted signals from crashing or 
    
[^291]: 梯度正交化：最优性阈值与单步增益差距

    Gradient Orthogonalization: Optimality Thresholds and One-Step Gain Gaps

    [https://arxiv.org/abs/2611.35745](https://arxiv.org/abs/2611.35745)

    该论文刻画了梯度正交化更新（对矩阵梯度所有奇异方向采用相同步长）恰好最优所需的位移惩罚阈值——由梯度谱决定、量级为 $(1+\|T-I\|_F)/\sqrt{\det T}$——并量化了在固定惩罚下正交化所放弃的单步增益差距。

    

    对矩阵梯度的每个奇异方向赋予相同步长引发了两个问题：位移惩罚必须多陡峭，这种更新才恰好是最优的？以及在给定的惩罚下，它会放弃多少单步增益？我们在Su的各向同性曲率模型及其由Xu提出的随机半径扩展中研究这些问题。对于均匀单位球输入以及拐点处左斜率为零的情形，最小右斜率除以梯度核范数后，与 $(1+\|T-I\|_F)/\sqrt{\det T}$ 相差普适常数因子以内，其中 $T$ 的特征值是梯度奇异值除以其均值。即使在与输入宽度相等的斜率处损失的增益趋于零，一个指数级微弱的方向也可能迫使阈值呈指数级增长。对于固定数量的非均匀宏观谱块，我们构建了具有匹配径向均值和方差的薄壳输入与高斯输入。薄壳差距在某个有限临界点处消失。

    arXiv:2611.35745v1 Announce Type: new  Abstract: Giving every singular direction of a matrix gradient the same step length raises two questions. How steep must a displacement penalty be for this update to be exactly optimal, and how much one-step gain does it forgo at a specified penalty? We study these questions in the isotropic curvature model of Su and its random-radius extension by Xu. For uniform unit-sphere inputs and zero left slope at a kink, the least right slope, divided by the gradient nuclear norm, is within universal factors of $(1+\|T-I\|_F)/\sqrt{\det T}$, where the eigenvalues of $T$ are the gradient singular values divided by their mean. One exponentially weak direction can force an exponential threshold even though the gain lost at a slope equal to the input width tends to zero. For a fixed number of nonuniform macroscopic spectral blocks, we construct thin-shell and Gaussian inputs with matching radial means and variances. The shell gap vanishes at a finite critical 
    
[^292]: 动态双人组实现可靠的测试时适应：两个模型胜过一个模型

    Dynamic Duos for Reliable Test-Time Adaptation: Two Models are Better than One

    [https://arxiv.org/abs/2611.35347](https://arxiv.org/abs/2611.35347)

    提出动态双人组方法，通过基于无标签可靠性估计的门控机制动态加权大小模型配对，并在检测到成员崩溃时将其重置回源权重，从而实现更可靠、开销极低的测试时适应。

    

    测试时适应（TTA）通过在无标签测试数据上更新模型，来提升模型在分布偏移下的准确率。然而，部署TTA的一个主要障碍在于它也可能降低准确率，且大多数TTA方法在失败时不会发出任何信号。我们展示了如何采用非对称双人组（Asymmetric Duos）——即将一个较大的模型与一个较小的模型配对——以极小的开销实现更可靠的适应。我们发现，即使不进行任何适应，双人组本身也比其成员模型更加鲁棒。对双人组的两个成员同时进行适应可以进一步提升准确率，但可能出现一个模型崩溃而另一个模型仍保持准确的情况，而双人组的固定组合方式会继续信任两者。我们提出动态双人组，用一个门控机制取代双人组的固定组合，该门控在每个批次上利用无标签的可靠性估计对成员进行重新加权。我们进一步将门控机制扩展到重置功能，利用相同的可靠性估计将崩溃的成员恢复到其原始源权重，同时让它的搭档继续进行适应。

    arXiv:2611.35347v1 Announce Type: new  Abstract: Test-time adaptation (TTA) updates a model on unlabeled test data to improve accuracy under distribution shift. However, a major obstacle to deploying TTA is that it can also reduce accuracy, and most TTA methods give no signal of failure. We show how to adapt Asymmetric Duos, which pair a larger model with a smaller model, for more reliable adaptation with minimal overhead. We find that a Duo is already more robust than its members even without adaptation. Adapting both members of the Duo can raise accuracy further, but one model can collapse while the other stays accurate, and the Duo's fixed combination keeps trusting both. We propose Dynamic Duos, which replace the Duo's fixed combination with a gate that re-weights the members on every batch using a label-free reliability estimate. We extend gating to resetting by using the same estimate to restore a collapsed member to its source weights while its partner keeps adapting. Dynamic Du
    
[^293]: 推理微调大语言模型的安全性评估与恢复

    Evaluation and Restoration of Safety in Reasoning-Tuned LLMs

    [https://arxiv.org/abs/2611.33515](https://arxiv.org/abs/2611.33515)

    本文揭示了一个反直觉的发现——增强推理能力会在所有模型家族中显著提高大语言模型的不安全输出率，并提出了一种将进化策略与后训练防护栏相结合的新方法（ESPG），以有效恢复模型的安全性。

    

    通过推理能力优化的开源大语言模型（如 VibeThinker）旨在通过将高能力模型带给资源有限的用户来实现AI的民主化。这些模型广泛可得，但缺乏监管和外部防护措施；因此，为了将它们安全地融入人类社会，关键在于它们必须以安全的方式运行。有一种流行且直观的论点认为，推理能力的提升应该会提高安全性，但最近的证据表明，事实上情况可能恰恰相反。本文旨在刻画并缓解这一问题。首先，本文开发了一种用于评估推理优化大语言模型的指标，并表明在多个模型家族中增强推理能力在所有情况下都会增加不安全输出率。其次，本文提出了一种通过将进化策略与后训练防护栏相结合来恢复安全性的方法（ESPG）。与诸如 GRPO 等替代性的安全性后训练方法相比，ESPG 表现出更优的效果。

    arXiv:2611.33515v1 Announce Type: new  Abstract: Open-source LLMs that are optimized for reasoning, such as VibeThinker, aim to democratize AI by bringing high-capability models to users with limited resources. They are broadly available but lack regulation and external guardrails; therefore, in order to integrate them safely into human society, it is critical that they perform in a safe manner. There are popular and intuitive arguments for why improved reasoning should improve safety, but recent evidence suggests that, in fact, the opposite may be true. This paper aims to characterize and mitigate this issue. First, it develops a metric for evaluating LLMs optimized for reasoning, and shows that increasing reasoning across multiple model families increases the unsafe rate in all cases. Second, it proposes a method for restoring safety by combining evolution strategies with a post-training guardrail (ESPG). Compared to alternative methods for safety post-training such as GRPO, ESPG is 
    
[^294]: 重新思考大语言模型的推理努力训练：策略内蒸馏还是强化学习？

    Rethinking Reasoning Effort Training in Large Language Models: On-Policy Distillation or Reinforcement Learning?

    [https://arxiv.org/abs/2611.32131](https://arxiv.org/abs/2611.32131)

    带长度惩罚的强化学习虽能压缩单一策略的推理长度，却无法联合训练多个推理努力层级；而多教师策略内蒸馏凭借层级特定的训练目标，能够同时实现推理压缩与层级分离。

    

    大语言模型在复杂任务上已展现出强大的能力，然而如何控制其推理努力仍是实际部署中的一项重大挑战。本文对推理努力训练进行了系统性研究，对比了强化学习（RL）与策略内蒸馏（OPD）。我们发现，压缩推理与分离努力层级受不同信号的支配。带长度惩罚的强化学习能够可靠地压缩单一策略，在AIME25上减少70%的思考量且不损失准确率，但当多个层级联合训练时会导致层级崩溃。多教师策略内蒸馏则能实现层级分离：在33个基准测试中，低层级和中层级分别比高层级少使用58%和43%的思考token，而高层级相比参考策略提升了3.1分。我们将这一差异归因于训练信号：序列级别的奖励无法区分层级特异性行为与共享行为，而策略内蒸馏则能在每个……

    arXiv:2611.32131v1 Announce Type: new  Abstract: Large language models have shown strong capabilities on complex tasks, yet how to control their reasoning effort remains a significant challenge for practical deployment. This paper provides a systematic investigation of reasoning-effort training, contrasting reinforcement learning (RL) with on-policy distillation (OPD). We find that compressing reasoning and separating effort tiers are governed by different signals. Length-penalized RL reliably compresses a single policy, reducing thinking on AIME25 by 70\% without accuracy loss, but collapses the tiers when they are trained jointly. Multi-teacher OPD separates them: across 33 benchmarks, low and medium use 58\% and 43\% fewer thinking tokens than high, while high improves on the reference policy by 3.1 points. We trace this difference to the training signal. A sequence-level reward cannot tell tier-specific behavior from shared behavior, whereas OPD supplies a tier-specific target at e
    
[^295]: 基于差异化Token表示的真实场景语音-声景生成联合语言建模

    Joint Language Modeling for In-the-Wild Speech-Scene Generation with Distinct Token Representations

    [https://arxiv.org/abs/2611.25503](https://arxiv.org/abs/2611.25503)

    提出一种基于大语言模型的框架，利用声源感知的神经音频编解码器从真实场景混合音频中提取差异化对齐的语音与环境Token，并以交错方式联合生成两者，解决了语音与环境声建模混淆及依赖模拟混合数据的问题。

    

    语音-声景生成旨在合成清晰可懂的目标语音，并将其与多样化的环境声音融合为一个连贯的声学场景。该任务在两个方面被认为具有挑战性：其一，语音与环境音频在语义和声学特性上差异显著，但现有方法通常使用单一的混合声学表示对完整场景进行建模；其二，在真实世界的语音场景中，这两种声音密切相关，而传统方法通常依赖于由独立录制音源混合而成的模拟场景。我们提出了一种基于大语言模型（LLM）的框架，用于对语音Token流与环境Token流这两条差异化Token流进行联合建模。其中，一个具备声源感知能力的神经音频编解码器从混合音频中提取时间对齐的语音Token与环境Token，预训练的LLM则以自然语言场景描述为条件，以交错方式生成这两条Token流。

    arXiv:2611.25503v1 Announce Type: cross  Abstract: Speech-scene generation aims to synthesize intelligible target speech together with diverse environmental sounds as a coherent acoustic scene. The task is considered challenging in two respects. Speech and environmental audio differ substantially in their semantic and acoustic characteristics, yet existing approaches typically model the complete scene using a single mixed acoustic representation. At the same time, the two sounds are closely related in real-world speech scenes, whereas conventional approaches usually rely on simulated scenes mixed from independently recorded sources. We propose a large language model (LLM)-based framework for joint modeling of distinct speech and environment token streams. A source-aware neural audio codec extracts temporally aligned speech and environment tokens from mixed audio, and a pretrained LLM generates both token streams in an interleaved fashion conditioned on the natural-language scene descri
    
[^296]: 无穷范数-Wasserstein 分布鲁棒主成分分析：精确重构、有限样本保证与高效算法

    Infinity-Wasserstein Distributionally Robust Principal Component Analysis: Exact Reformulation, Finite-Sample Guarantee, and Efficient Algorithm

    [https://arxiv.org/abs/2611.23877](https://arxiv.org/abs/2611.23877)

    该论文提出基于无穷范数-Wasserstein 距离的分布鲁棒 PCA 模型，实现了精确的有限维重构、最坏情况分布的显式刻画、有限样本理论保证与高效算法，并揭示其目标函数通过保留经验协方差之外的逐样本残差信息，使分布鲁棒性能够重塑所学的主子空间。

    

    主成分分析（PCA）是一种基础且广泛使用的降维与表示学习技术，然而其经验公式仍然容易受到分布不确定性的影响。尽管分布鲁棒优化（DRO）提供了一种自然的补救途径，但现有的基于二阶 Wasserstein 距离的 PCA 鲁棒模型要么保留了名义 PCA 子空间，要么缺乏精确的重构形式。本文展示了无穷范数-Wasserstein 距离如何能够同时兼顾这两个理想的性质。对于由此得到的 PCA 分布鲁棒优化模型，我们推导出了精确的有限维重构形式，并显式地识别出达到内层最大值的最坏情况分布。至关重要的是，重构后的目标函数在经验协方差矩阵之外还保留了逐样本的残差信息，揭示了一种分布鲁棒性借此重塑所学主子空间的机制。在真实分布满足温和假设的条件下……（原文摘要在此处被截断）

    arXiv:2611.23877v1 Announce Type: cross  Abstract: Principal component analysis (PCA) is a fundamental and ubiquitous technique for dimension reduction and representation learning, yet its empirical formulation remains vulnerable to distributional uncertainty. While distributionally robust optimization (DRO) offers a natural remedy, existing order-2 Wasserstein models of PCA either preserve the nominal PCA subspace or lack an exact reformulation. This paper demonstrates how the infinity-Wasserstein distance can reconcile these two desirable properties. For the resulting DRO model of PCA, we derive an exact finite-dimensional reformulation and explicitly identify a worst-case distribution attaining the inner maximum. Crucially, the reformulated objective retains samplewise residual information beyond the empirical covariance matrix, revealing a mechanism through which distributional robustness can reshape the learned principal subspace. Under the mild assumption that the true distributi
    
[^297]: 回声状态网络的无清洗同步、参数估计与不确定性量化

    Washout-free synchronization, parameter estimation and uncertainty quantification of echo state networks

    [https://arxiv.org/abs/2611.20112](https://arxiv.org/abs/2611.20112)

    该论文提出基于集合数据同化的回声状态网络无清洗部署方法，在部分观测、含噪声且低采样率的条件下实现储备池状态与系统的同步，并可推断物理参数、量化预测不确定性以及预测高维混沌系统。

    

    回声状态网络（ESN）能够在多个李雅普诺夫时间内预测混沌系统。与所有循环网络一样，ESN在预测之前需要一个“清洗”阶段，即一个完整状态驱动网络直至储备池状态与系统同步的阶段。然而在部署时，传感器仅能测量状态的一部分，且带有噪声，采样率也低于训练数据。我们提出通过集合数据同化实现ESN的无清洗部署。在闭环模式下，ESN是一个马尔可夫动力系统；因此，只要数据可用，序贯滤波器就可以校正其储备池状态。该滤波器将从训练数据中提取的储备池状态集合与系统同步，并量化预测的不确定性。我们将该方法扩展到参数化ESN以推断物理参数，并扩展到带局部化技术的并行ESN以预测高维系统。我们在Lorenz-63和…系统上测试了该方法。

    arXiv:2611.20112v1 Announce Type: cross  Abstract: Echo state networks (ESNs) forecast chaotic systems for several Lyapunov times. Like all recurrent networks, ESNs require a washout before forecasting, i.e., a phase in which the full state drives the network until the reservoir state synchronizes with the system. At deployment, however, sensors measure only part of the state, with noise and at a lower sampling rate than the training data. We propose a washout-free deployment of ESNs via ensemble data assimilation. In closed loop, the ESN is a Markovian dynamical system; hence, a sequential filter can correct its reservoir state whenever data are available. The filter synchronizes an ensemble of reservoir states, drawn from the training data, with the system, and quantifies the forecast uncertainty. We extend the method to parametric ESNs, to infer physical parameters, and to parallel ESNs with localization, to forecast high-dimensional systems. We test the method on the Lorenz-63 and 
    
[^298]: 基于仅样本覆盖损失训练校准的条件生成模型

    Training Calibrated Conditional Generative Models with a Sample-Only Coverage Loss

    [https://arxiv.org/abs/2611.15829](https://arxiv.org/abs/2611.15829)

    本文提出了一种仅由样本估计的可微期望覆盖率损失函数，用于训练校准良好的条件生成模型，解决了科学逆问题中不确定性量化的过度自信问题，且无需模型密度可处理或修改架构。

    

    条件生成模型已成为科学逆问题中进行后验采样的首选工具，在这类问题中，我们寻求基于一组间接且有噪声的测量值来采样图像或信号。然而，这些模型往往过度自信，这在科学应用中是一个关键的失败点，因为准确的不确定性量化至关重要。现有的正则化方法在不同方面存在不足：可微的覆盖率目标需要模型的密度且无法识别后验分布，而严格适当的评分规则（如能量评分）虽然只需要样本，但不能直接强制覆盖率。我们通过引入一种基于期望覆盖概率的可微损失函数来弥补这一空白，该函数仅从样本估计。它适用于任何条件生成模型，无需可处理的密度函数或架构更改。我们证明它是一个严格的散度，当且仅当……时消失。

    arXiv:2611.15829v2 Announce Type: replace  Abstract: Conditional generative models have become the tool of choice for sampling posteriors in scientific inverse problems, where we seek to sample images or signals conditioned on a set of indirect and noisy measurements. Yet they are often overconfident, which is a critical failure in scientific applications where accurate uncertainty quantification is essential. Existing regularizers fall short in complementary ways: differentiable coverage objectives require the model's density and do not identify the posterior, while strictly proper scoring rules such as the energy score need only samples but do not directly enforce coverage. We close this gap by introducing a differentiable loss function based on the expected coverage probability, estimated from samples alone. It applies to any conditional generative model, with no need for tractable densities or architectural changes. We prove that it is a strict divergence, vanishing if and only if 
    
[^299]: 连续视界预测

    Continuous Horizon Forecasting

    [https://arxiv.org/abs/2611.13228](https://arxiv.org/abs/2611.13228)

    本文提出连续视界（CH）预测策略，将预测重新定义为连续算子、把预测视界作为查询变量而非索引，在理论上证明了其相对于离散策略的估计方差优势，并通过大规模实验验证了其具有竞争力的精度，同时独特地支持并行推理和对未见视界的插值与外推。

    

    多视界预测一直由离散预测策略主导，这些策略将模型输出视为固定向量或通过循环方式生成。在本文中，我们引入了连续视界（Continuous Horizon, CH）策略，它通过将预测重新定义为连续算子，并将预测视界定义为查询变量而非索引，从而对递归、直接和多步策略进行了泛化。我们为CH策略提供了理论基础，包括一个通用算子逼近定理，以及连续视界的偏差-方差分解，该分解从形式上证明了CH相对于离散策略在估计方差上的改进。我们通过仿真研究以及在M系列基准的16个大规模数据集上对CH策略进行了实证验证，结果表明CH实现了有竞争力的RMSE精度，同时独特地支持并行推理、针对性视界查询，以及对未见视界的插值和外推。

    arXiv:2611.13228v1 Announce Type: cross  Abstract: Multi-horizon forecasting has been dominated by discrete forecast strategies that treat model outputs as fixed-vectors or recurrently create them. In this paper, we introduce the Continuous Horizon (CH) strategy that generalizes upon recursive, direct, and multi-step strategies by redefining forecasts as a continuous operator and the forecast horizon as a query variable rather than an index. We present the theoretical foundations for the CH strategy, a Universal Operator Approximation Theorem, and a continuous-horizon bias-variance decomposition that formally proves the estimation variance improvements of CH over the discrete strategies. We validate the CH strategy empirically through a simulation study, and on 16 large-scale datasets from the M-series benchmark, showing how CH achieves competitive RMSE accuracy, while uniquely enabling parallel inference, targeted horizon querying, and interpolation and extrapolation across unseen hor
    
[^300]: AudioCodex：面向实时音频的流式自编码器

    AudioCodex: Streaming Autoencoders for Live Audio

    [https://arxiv.org/abs/2611.12375](https://arxiv.org/abs/2611.12375)

    AudioCodex是一个面向实时生成音频的全因果流式自编码器，通过结合Mean Flow幅度建模与超球面投影等技术，在严格因果性约束下实现了生成与重建质量的最优权衡，为实时交互式流式生成音频应用奠定了基础。

    

    我们提出了AudioCodex，一个面向实时生成式音频应用的全因果自编码器，它可将立体声音频压缩为约10 Hz的紧凑连续潜在序列。该方法将Mean Flow幅度自编码器与潜在超球面投影、有界噪声增强、表示对齐以及对抗性相位恢复相结合，学习到的表示既能支持高效的下游生成，又能支持高质量重建。通过大量消融实验，我们证明AudioCodex在生成-重建权衡方面超越了现有最先进方法，同时在编码和解码两端均保持严格的因果性。这项工作为真正实时的交互式和流式生成音频应用铺平了道路。

    arXiv:2611.12375v2 Announce Type: replace-cross  Abstract: We introduce AudioCodex, a fully causal autoencoder for live generative audio applications that compresses stereo audio into compact continuous latent sequences at ~10 Hz. It combines a Mean Flow magnitude autoencoder with latent hypersphere projection, bounded-noise augmentation, representation alignment, and adversarial phase recovery to learn representations that support both efficient downstream generation and high-quality reconstruction. Through extensive ablations, we show that AudioCodex outperforms the state-of-the-art in terms of generation-reconstruction trade-off, whilst remaining strictly causal in both encoding and decoding. This work paves the way towards truly real-time interactive and streaming generative audio applications.
    
[^301]: 弱支持下的轨迹密度比：跨科学的综述

    Trajectory Density Ratios under Weak Support: A Survey across the Sciences

    [https://arxiv.org/abs/2611.11985](https://arxiv.org/abs/2611.11985)

    本文是一篇跨学科综述，系统梳理了轨迹密度比这一统一量在强化学习、分子模拟、气候归因和语言模型后训练等领域的核心作用，并分析了其在支撑薄弱（弱支持）情形下的存在性条件、方差爆炸与无定义等根本性失效问题。

    

    arXiv:2611.11985v2 公告类型：replace-cross。摘要：科学领域的许多问题需要通过两个随机过程生成的序列来对它们进行比较。强化学习问的是：从旧策略的轨迹出发，一个新策略会带来怎样的回报；分子模拟问的是：从未结合态的样本出发，配体的结合能力提高了多少；气候归因问的是：在变暖背景下，一场热浪发生了怎样的偏移；语言模型后训练问的是：从记录下来的交互数据出发，部署后的智能体会做出什么行为。在所有这些情形中，有一个量可以同时回答上述所有问题：两个概率规律在其生成序列上的比值，即轨迹密度比。这个比值只在很强的条件下才存在。当一个过程到达了另一个过程无法到达的状态时，该比值不存在；当两者的重叠区域很薄时，其方差会随序列长度不受控制地增长；而当两者集中于不同的低维集合上时，该比值则完全无定义。弱支持（原文摘要在此处截断）

    arXiv:2611.11985v2 Announce Type: replace-cross  Abstract: Many problems across the sciences compare two stochastic processes through the sequences they generate. Reinforcement learning asks what a new policy would return from the trajectories of an old one; molecular simulation asks how much more a ligand binds from samples of the unbound state; climate attribution asks how a heat wave shifted under warming; and language-model post-training asks what a deployed agent will do from logged interactions. In every case, one quantity would answer all these questions at once: the ratio of the two probability laws over their generated sequences, the trajectory density ratio. This ratio exists only under strong conditions. When one process reaches states the other cannot, the ratio does not exist; when their overlap is thin, its variance grows without control with the sequence length; and when they concentrate on different lower-dimensional sets, the ratio is undefined altogether. Weak support
    
[^302]: MEDALLION：用于低维潜在解释的流形嵌入蒸馏与归因

    MEDALLION: Manifold Embedding Distillation and Attributions for Low-dimensional Latent InterpretatiON

    [https://arxiv.org/abs/2611.08767](https://arxiv.org/abs/2611.08767)

    MEDALLION提出了一种结合知识蒸馏与神经特征归因的新框架，能够解释任意降维方法（如t-SNE、UMAP）生成的低维嵌入中哪些原始特征起关键作用。

    

    降维被广泛用于高维数据可视化和科学发现指导，然而解释哪些原始特征对低维表征有贡献仍然具有挑战性，尤其是对于t-SNE和UMAP等黑盒方法。我们提出了MEDALLION（Manifold Embedding Distillation and Attributions for Low-dimensional Latent InterpretatiON），这是一个通过知识蒸馏和神经特征归因来解释低维嵌入的新型框架。MEDALLION使用神经编码器对任意给定的嵌入进行蒸馏，随后通过多种现有的神经特征归因方法对该编码器进行解释。通过在MNIST上的实验以及单细胞转录组学中的应用，我们展示了MEDALLION能够提供信息丰富的特征归因，为底层嵌入带来额外的见解，并将其性能与现有的可解释性方法进行了比较。

    arXiv:2611.08767v1 Announce Type: cross  Abstract: Dimensionality reduction is widely used to visualize high-dimensional data and guide scientific discovery, yet interpreting which original features contribute to low-dimensional representations remains challenging, particularly for black-box methods such as t-SNE and UMAP. We introduce \textbf{MEDALLION} (Manifold Embedding Distillation and Attributions for Low-dimensional Latent InterpretatiON), a novel framework for interpreting low-dimensional embeddings through knowledge distillation and neural feature attribution. MEDALLION distills any given embedding with a neural encoder which we explain via a broad range of existing neural feature attribution methods. Through experiments on MNIST and applications in single-cell transcriptomics, we show MEDALLION provides informative feature attributions that cast additional insights into the underlying embedding and compare its performance with existing interpretability approaches.
    
[^303]: 分离即是一种 Riesz 能量：ICA 需要多少个环境？

    Separation Is a Riesz Energy: How Many Environments Does ICA Need?

    [https://arxiv.org/abs/2611.06228](https://arxiv.org/abs/2611.06228)

    本文证明在高斯 ICA 中分离某个成分的代价由其在各环境方差签名所对应的 Riesz 2-能量刻画，并据此给出样本复杂度的维度定律：环境数 K=2、3 及 K≥4 时分别需要 d²/n、d·log d/n 与 d/n 量级的样本。

    

    当所有独立成分都是高斯分布时，独立成分还能被恢复吗？答案是肯定的，只要它们的方差在不同环境之间发生变化；但随着成分数量 $d$ 的增长，需要多少个环境，以及多少个样本？本文针对 $K$ 个协方差矩阵的联合对角化问题回答了这两个问题。每个成分都有一个“特征签名”，即它在各环境中的方差。分离第 $j$ 个成分的代价等于该签名的 Riesz 2-能量 $E_j$，即在其余成分上成对费希尔信息倒数之和。对于高斯源，在任何 $n$ 和 $d$ 下，$O(d)$ 复杂度内没有任何估计器能超越 $cE_j/(n+E_j)$；而在超过某个明确的样本量阈值之后，谱估计器在常数因子内即可达到 $E_j/n$ 的速率，且该结论适用于任意混合方式、无需预知特征签名（仅需给出成对信息的下界）。由于特征签名生活在 $K-1$ 维空间中，其速率遵循一个维度定律：$K=2$ 时为 $d^2/n$，$K=3$ 时为 $d\log d/n$，而 $K\ge4$（环境分布良好）时为 $d/n$。起决定作用的是维度……（原文摘要至此截断）

    arXiv:2611.06228v1 Announce Type: new  Abstract: Can independent components be recovered when all of them are Gaussian? Yes, if their variances change across environments; but how many environments, and how many samples as the number of components $d$ grows? We answer both for the joint diagonalization of $K$ covariances. Each component has a signature, its variances across the environments. Separating component $j$ costs the Riesz 2-energy $E_j$ of this signature, a sum, over the other components, of inverse pairwise Fisher informations. For Gaussian sources no estimator in $O(d)$ beats $cE_j/(n+E_j)$ at any $n$ and $d$, and above an explicit sample size a spectral estimator attains $E_j/n$ up to a constant, for every mixing and without the signatures (given a lower bound on the pairwise information). Since signatures live in $K-1$ dimensions, the rate obeys a dimension law: $d^2/n$, $d\log d/n$ and $d/n$ for $K=2$, $3$ and $K\ge4$ well-spread environments. What counts is the dimensio
    
[^304]: 带有理论保证的通用策略包装器

    A Universal Policy Wrapper With Guarantees

    [https://arxiv.org/abs/2611.02888](https://arxiv.org/abs/2611.02888)

    该论文提出 CALF-Wrapper，一种将带保证的后备策略与预训练强化学习策略结合的通用包装方法，通过 critic 估计值在部署时进行策略选择，从而在提升性能的同时提供系统到达并驻留目标集合的理论保证。

    

    许多控制任务需要将系统驱动到预设的目标集合中，并在之后将其保持在该集合内。本文考虑的设定假设存在一个可用的控制器，它可以被证明能够到达并维持目标，尽管其性能是次优的，该控制器被称为后备策略。与此相对，尽管最先进的强化学习（RL）算法能够发现具有出色实际表现性能的策略，但其核心的神经网络是通过数据驱动探索学到的黑盒，因此不具备任何理论机制来保证系统能够到达并保持在预设的目标集合内。本文提出了 CALF-Wrapper，这是一种将后备策略与预训练的 RL 基础策略相结合的方法，在部署时利用与基础策略相关联的 critic 估计值在两者之间进行选择。理论分析表明……

    arXiv:2611.02888v2 Announce Type: replace  Abstract: Many control tasks require driving the system into a prescribed goal set and subsequently keeping it there. The considered setting assumes that a working controller is available that provably reaches and maintains the goal, albeit with suboptimal performance. This controller is referred to as the fallback policy. Conversely, although state-of-the-art reinforcement-learning (RL) algorithms can discover policies with impressive empirical performance, the neural networks at their core act as opaque black boxes learned through data-driven exploration and, as such, provide no theoretical mechanism to guarantee that the system will ever reach---and stay within---the prescribed goal set. This article presents CALF-Wrapper, a method that combines the fallback policy with a pretrained RL base policy and uses the critic estimate associated with the base policy to select between them during deployment. The theoretical analysis establishes that 
    
[^305]: 超越插补：通过树嵌入在一般缺失数据机制下实现掩码自适应的共形预测

    Beyond Imputation: Mask-Adaptive Conformal Prediction via Tree Embeddings on General Missing Data Mechanisms

    [https://arxiv.org/abs/2611.01724](https://arxiv.org/abs/2611.01724)

    该论文提出了一种无需插补的共形预测新框架，通过树嵌入结合原始缺失掩码来表示含缺失值的数据，并学习正则化分位数评分函数，从而自适应不同缺失模式，避免插补掩盖缺失信息并带来额外开销。

    

    共形预测（CP）提供了一个免分布的不确定性量化框架，并具有有限样本的边际覆盖率保证。然而，缺失值会引入分布异质性，此时边际覆盖率可能掩盖某些缺失模式下系统性的覆盖率不足。与此同时，现有基于距离或平滑性的方法要求对部分观测到的协变量进行连续表示。虽然插补可以恢复连续性，但它会掩盖缺失模式并引入与任务相关的额外开销。我们开发了一种新的共形预测框架，该框架能够自适应缺失模式，而无需对协变量进行插补。我们依靠考虑缺失信息的特征嵌入来进行数据增强。我们的框架通过树嵌入结合原始缺失掩码来表示每个含缺失值的输入，然后学习一个正则化的分位数评分函数。通过改变……（摘要在此处截断）

    arXiv:2611.01724v2 Announce Type: replace-cross  Abstract: Conformal prediction (CP) provides a distribution-free framework for uncertainty quantification with finite-sample marginal coverage guarantees. Yet, missing values introduce distributional heterogeneity, where marginal coverage can hide systematic undercoverage for certain missingness patterns. At the same time, existing methods based on distances or smoothness require a continuous representation of partially observed covariates. Although imputation restores continuity, it obscures the missingness patterns and introduces task-dependent overhead. We develop a new CP framework that is \emph{adaptive to missingness patterns}, without imputing covariates. We rely on data augmentation by feature embedding that accounts for missingness. Our framework represents each input with missing values by a tree embedding together with its raw missingness mask, and then learns a regularized quantile score function. Varying the choices for the 
    
[^306]: VeilFL：匿名联邦学习的两阶段问责机制

    VeilFL: Two-Stage Accountability for Anonymous Federated Learning

    [https://arxiv.org/abs/2611.01082](https://arxiv.org/abs/2611.01082)

    提出VeilFL，一种面向匿名联邦学习的两阶段问责机制，在不泄露参与者身份的前提下链接并追踪其重复故障，仅在故障次数达到公开设定的阈值后才揭示其身份，从而兼顾参与匿名性与可问责性。

    

    安全聚合会隐藏每一条联邦学习更新，仅揭示其总和。然而隐藏的更新可能被投毒，因此诸如PINE这样的双服务器协议会在更新的范数超过界限时将其拒绝，同时任何一方服务器都无法看到更新内容。但更新隐私并不等于参与隐私：在敏感应用中，仅参与训练本身就可能泄露隐私信息。匿名凭证可以隐藏是哪个参与者提交了更新，但其不可链接性同时也消除了问责能力——参与者可以在一轮中多次提交，而同一参与者的重复故障会被误认为是不同参与者的孤立故障。这类场景需要分阶段的问责机制：首先在不暴露参与者身份的前提下将同一参与者的故障链接起来，只有在故障次数达到公开宣布的阈值后才揭示其身份。直接的做法无法实现这一目标，例如持久标识符会链接每个诚实的参与者（摘要在此处截断）。

    arXiv:2611.01082v2 Announce Type: replace-cross  Abstract: Secure aggregation hides each federated-learning update and reveals only the sum. Hidden updates may be poisoned, so two-server protocols such as PINE reject an update whose norm exceeds a bound, while neither server sees the update. Update privacy does not ensure participation privacy. In sensitive applications, participation alone can reveal private information. Anonymous credentials can hide which participant submitted an update, but their unlinkability also removes accountability. A participant can then submit several times in one round, and repeated faults of one participant look like isolated faults of different participants. Such settings need staged accountability, in which the faults of one participant are first linked without revealing the participant's identity, which is revealed only after a published number of faults. Straightforward approaches do not meet this goal. A persistent identifier would link every honest 
    
[^307]: MOSAIC：通过模态划分的梯度路由解决任务与模态间的非对称依赖问题

    MOSAIC: Addressing Disproportionate Task-Modality Dependencies via Modality-Partitioned Gradient Routing

    [https://arxiv.org/abs/2610.41004](https://arxiv.org/abs/2610.41004)

    提出MOSAIC架构，通过模态分离与模态划分的梯度路由显式建模多任务学习中各任务对特定模态的非对称依赖，在保留单模态表征的同时避免跨模态的梯度干扰。

    

    在多任务设置中，融合多种模态可以让任务表征利用单一模态无法捕捉的信号。然而，各个任务可能不成比例地依赖于某些特定模态，而传统的基于融合的架构并未显式地对这种结构进行建模，而是强制采用统一的表示空间。因此，一个任务的梯度可能会影响其几乎不依赖的模态所关联的参数，导致特征在不同需求之间相互妥协。尽管先前的工作已经探索了任务加权和损失平衡等策略，但由于缺乏显式的模态分离，其有效性受到限制，使模型无法根据各模态对特定任务的重要性进行优化。为了解决这些局限，我们提出了MOSAIC（具有模态间交叉注意力的模态分离架构），它在保留单模态表征的同时，实现了受控的……

    arXiv:2610.41004v1 Announce Type: cross  Abstract: In multi-task settings, combining multiple modalities allows task representations to draw on signals that a single modality alone would not capture. However, individual tasks may depend disproportionately on particular modalities, a structure that conventional fusion-based architectures do not model explicitly, instead enforcing a unified representation space. Consequently, a task's gradients can affect parameters tied to modalities it barely relies on, leaving features that compromise between competing demands. Although prior work has explored task-weighting and loss-balancing strategies, their effectiveness is limited by the absence of explicit modality separation, preventing models from optimising each modality according to its task-specific importance. To address these limitations, we propose MOSAIC (MOdality-Separated Architecture with Inter-modal Cross-attention), which preserves unimodal representations while enabling controlled
    
[^308]: ParaTTT：深度记忆的测试时训练层并行化

    ParaTTT: Parallelizing Test-Time Training Layers with Deep Memories

    [https://arxiv.org/abs/2610.38255](https://arxiv.org/abs/2610.38255)

    本文提出 ParaTTT 算法，通过迭代细化内循环梯度轨迹的估计，将任意深度的非线性测试时训练记忆实现分块精确并行化，克服了现有顺序块更新实现速度慢且只能近似的瓶颈。

    

    测试时训练层用一个小型神经网络替代现代循环架构中的线性快速权重记忆，该神经网络通过梯度下降在线训练。这种非线性记忆比 Gated DeltaNet 和 Mamba-2 的线性记忆更具表现力，但难以并行化：现有实现（如 TTT-MLP）依赖于顺序的、按块进行的权重更新，其运行速度比分块并行的线性递归慢数倍。而且它们的按块执行只能近似逐 token 的在线递归，而线性递归则可以实现精确的分块并行求值。我们提出 ParaTTT（PTTT），这是一种通过迭代细化内循环梯度轨迹估计来并行化任意深度非线性记忆的算法。每次细化包含三个分块并行的过程：一个评估所得特征轨迹的前向过程，一个精确的门控增量规则过程……（摘要此处截断）

    arXiv:2610.38255v2 Announce Type: replace  Abstract: Test-time training (TTT) layers replace the linear fast-weight memory of modern recurrent architectures with a small neural network trained online by gradient descent. This nonlinear memory is more expressive than the linear memories of Gated DeltaNet and Mamba-2, but is difficult to parallelize: existing implementations such as TTT-MLP rely on sequential, block-wise weight updates that run several times slower than chunkwise-parallel linear recurrences. Their block-wise execution only approximates the token-by-token online recurrence, whereas linear recurrences admit an exact chunkwise-parallel evaluation. We introduce ParaTTT (PTTT), an algorithm for parallelizing arbitrarily deep nonlinear memories by iteratively refining estimates of the inner-loop gradient trajectory. Each refinement consists of three chunkwise-parallel passes: a forward pass that evaluates the resulting feature trajectory, an exact gated-delta-rule pass that co
    
[^309]: 基于数据流的主动学习与协同神经网络实现数据高效的部分逆向设计：汽车玻璃导槽案例研究

    Stream-Based Active Learning with Cooperative Neural Networks for Data-Efficient Partial Inverse Design: An Automotive Glass Run Channel Case Study

    [https://arxiv.org/abs/2610.09848](https://arxiv.org/abs/2610.09848)

    该研究提出CoNN-AL框架，将基于数据流的主动学习与协同神经网络-去噪自编码器相结合，利用蒙特卡洛dropout估计预测不确定性并实时筛选最有价值的仿真样本进行标注，在汽车玻璃导槽的部分逆向设计中以远小于90多万总样本的标注量实现了数据高效的逆向设计。

    

    工程中的逆向设计常常面临一个简单的问题：每个带标签的训练样本都必须通过昂贵的仿真来生成，因此构建大型数据集既缓慢又成本高昂。本研究针对部分逆向设计中的这一问题展开，即仅指定部分设计变量，其余变量需通过推断来确定以达到目标性能值。我们提出了CoNN-AL，这是一个数据高效的部分逆向设计框架，它在带去噪自编码器的协同神经网络（CoNN-DAE）基础上加入了基于数据流的主动学习。该模型通过蒙特卡洛dropout估计预测不确定性，并利用其实时判断哪些新传入的候选样本值得标注，从而使有限的标注预算花在信息量最大的设计上。我们在一个包含超过90万个独特仿真设计的真实汽车玻璃导槽数据集上验证了该框架。仅使用2万个主动选择的标签……

    arXiv:2610.09848v1 Announce Type: new  Abstract: Inverse design in engineering often runs into a simple problem. Each labeled training sample must be produced through expensive simulation, so building a large dataset is slow and costly. This study addresses that problem for partial inverse design, where only some design variables are specified and the rest must be inferred to reach a target performance value. We propose CoNN-AL, a framework for data-efficient partial inverse design that adds stream-based active learning to the Cooperative Neural Network with Denoising Autoencoder (CoNN-DAE). The model estimates predictive uncertainty through Monte Carlo dropout and uses it to decide, in real time, which incoming candidate samples are worth labeling, so the limited labeling budget is spent on the most informative designs. We validate the framework on a real-world automotive glass run channel dataset of more than 900,000 unique simulated designs. With only 20,000 actively selected labels
    
[^310]: 自然梯度下降有多低效？从精确最优到 Θ(√log d) 的偏差

    How Inefficient Is Natural Gradient Descent? From Exact Optimality to \Theta ( \sqrt{ \log d } ) Divergence

    [https://arxiv.org/abs/2610.07228](https://arxiv.org/abs/2610.07228)

    本文提出“低效比”来量化自然梯度下降偏离最短 Fisher–Rao 路径的程度，并证明该比值在三类情形中变化：二次势或一维族精确最优（R=1）、有界偏度族具有与维度无关的界、而尺度族乘积（如高斯协方差和 Gamma 率）的低效比随维度以 Θ(√log d) 增长。

    

    自然梯度下降（NGD）是机器学习中众多常用方法的基础。对于对偶平坦（dually flat）分布族，在正向 Kullback–Leibler 目标上的理想化 NGD 沿混合测地线行进，而该测地线往往比最短的 Fisher–Rao 路径更长。我们用“低效比” \(R \ge 1\) 来量化这一额外开销，即混合测地线的 Fisher 长度与 Fisher–Rao 距离之比，并给出该比值在所有端点对上的上确界随参数维度 \(d\) 变化的界。我们提出一个张量判据来刻画情形（I）的分布族，其处处满足 \(R=1\)：恰好是具有二次势函数或维度为一的族，例如固定协方差的高斯分布。对于非二次族，我们证明了另外两种情形：（II）有界的三阶偏度加上有限的 Fisher–Rao 直径可得到与维度无关的界；（III）对于尺度族的乘积——包括高斯协方差和 Gamma 率——\(R\) 以 \(\Theta(\sqrt{\log d})\) 增长，即随维度无界增长。

    arXiv:2610.07228v1 Announce Type: cross  Abstract: Natural gradient descent (NGD) underlies common methods in ML. For dually flat families, idealized NGD on the forward Kullback--Leibler objective follows the mixture geodesic which is often longer than the shortest Fisher--Rao path. We quantify this overhead by the inefficiency ratio \(R \ge 1\), the Fisher length of the mixture geodesic divided by the Fisher--Rao distance, and bound its supremum over endpoint pairs as a function of the parameter dimension \(d\). A tensor criterion identifies the regime (I) families, with \(R=1\) everywhere: exactly those with quadratic potential or dimension one, such as fixed-covariance Gaussians. For non-quadratic families, we prove two further regimes: (II) bounded third-order skewness plus finite Fisher--Rao diameter yields a dimension-independent bound; and (III) for products of scale families---including Gaussian covariances and Gamma rates---\(R\) grows as \(\Theta(\sqrt{\log d})\), unbounded i
    
[^311]: 通过动力学嵌入从无动作时间序列中学习可迁移策略

    Learning Transferable Policies from Action-free Time Series Through Dynamical Embeddings

    [https://arxiv.org/abs/2610.03065](https://arxiv.org/abs/2610.03065)

    本文提出一个基于模型的层次化强化学习框架，通过低维动力学嵌入捕捉相关系统间的共享动力学结构，实现从无动作记录中学习可迁移的特定系统控制策略。

    

    从无动作记录中学习控制策略极具挑战性，因为干预效果无法被观测到，且策略可能利用重构动力学中的误差。我们提出了一个基于模型的层次化强化学习框架，该框架利用相关系统间的共享结构，从无动作记录中学习特定系统的控制策略。一个层次化动力系统重构模型通过低维嵌入捕捉共享动力学和个体差异。这些嵌入随后被复用，用于参数化共享的策略网络和价值网络，从而将重构动力学中的差异与控制行为中的差异联系起来。策略完全通过仿真进行训练，并采用带有加性潜在扰动的显式干预模型。分段线性循环神经网络能够对受控动力学进行机理分析，而基于解码器的约束使干预的即时效果具有可解释性。

    arXiv:2610.03065v1 Announce Type: new  Abstract: Learning control from action-free recordings is challenging because intervention effects are unobserved and policies may exploit errors in reconstructed dynamics. We present a hierarchical model-based reinforcement learning framework that uses shared structure across related systems to learn system-specific control policies from action-free recordings. A hierarchical dynamical system reconstruction model captures shared dynamics and individual variation through low-dimensional embeddings. These embeddings are then reused to parameterize shared policy and value networks, linking differences in reconstructed dynamics to differences in control. Policies are trained entirely via simulation under an explicit intervention model with additive latent perturbations. Piecewise-linear recurrent neural networks enable mechanistic analyses of the controlled dynamics, while decoder-based constraints make the immediate effects of interventions interpre
    
[^312]: 可扩展、可迁移的数据选择元网络需要不同的损失函数（以及为什么显而易见的选择是有问题的）

    Scalable, Transferable Meta-network for Data Selection Requires a Different Loss (and Why the Obvious Choice is Problematic)

    [https://arxiv.org/abs/2610.02092](https://arxiv.org/abs/2610.02092)

    该论文提出TESS框架，通过引入逐点价值匹配（PVM）这一新损失目标，解决了将选择网络直接嵌入现有元学习数据选择目标时出现的权重抑制、优化不稳定和泛化差的问题，实现了可扩展且可跨数据集强迁移的数据选择。

    

    数据选择对于在海量且异构的语料库上训练大语言模型至关重要。面向训练数据选择的元学习（MTS）通过从目标验证目标中学习数据权重，为启发式评分提供了一种有原则的替代方案，但现有方法在细粒度估值与对未见数据的可迁移性之间面临权衡。一个自然的解决方案是用选择网络取代逐样本权重。然而，我们发现将这样的网络直接引入现有的MTS目标会导致优化不稳定和泛化能力差，这是由权重抑制以及对易学习特征的持续依赖所造成的。为了解决这些问题，我们提出了可迁移样本评分与选择（TESS），这是一个建立在逐点价值匹配目标（PVM）之上的可扩展数据选择框架。在大语言模型安全性和针对性指令微调上的实验展示了跨数据集的强迁移能力……

    arXiv:2610.02092v1 Announce Type: cross  Abstract: Data selection is critical for training large language models on massive and heterogeneous corpora. Meta-learning for Training-data Selection offers a principled alternative to heuristic scoring by learning data weights from a target validation objective, but existing methods face a trade-off between fine-grained valuation and transferability to unseen data. A natural solution is to replace per-sample weights with a selection network. However, we find that directly incorporating such a network into existing MTS objectives leads to unstable optimization and poor generalization, caused by weight suppression and persistent reliance on easy-to-learn features. To address these issues, we propose Transferable Example Scoring and Selection (TESS), a scalable data-selection framework built on a Pointwise Value Matching objective (PVM). Experiments on LLM safety and targeted instruction tuning demonstrate strong transfer across datasets, from s
    
[^313]: 无最大终端成分（MEC）MDP中可达性问题的Q学习

    Q-Learning for Reachability in MEC-Free MDPs

    [https://arxiv.org/abs/2610.01781](https://arxiv.org/abs/2610.01781)

    提出首个面向无MEC（最大终端成分）MDP可达性问题的无模型Q学习算法Quasar，无需估计转移概率即可渐近收敛到最优策略，并将内存占用从O(|S|²|A|)降至O(|S||A|)。

    

    强化学习（RL）对可达性规范的处理是序贯决策领域的基础问题。先前的工作已经建立了向最优策略的渐近收敛保证，但仅限于基于模型的方法，这类方法必须显式估计底层马尔可夫决策过程（MDP）的转移概率。我们提出了Quasar，这是首个在无非终端最大终端成分（MEC）的MDP片段上具备渐近保证的无模型可达性算法——而该片段是一个基本构建模块，任何MDP都可通过标准的MEC商化简归结于此。我们的算法遵循经典的Q学习框架，使用时序差分更新即可收敛到最优策略，全程无需学习转移概率。由此得到的学习器将内存占用从基于模型方法所需的O(|S|²|A|)降低到O(|S||A|)。在标准化的定量验证基准测试集上，我们的算法收敛到最优（策略）……

    arXiv:2610.01781v1 Announce Type: new  Abstract: Reinforcement learning (RL) for reachability specifications is fundamental to sequential decision-making. Prior work establishes asymptotic convergence to optimal policies, but only through model-based methods that must explicitly estimate the transition probabilities of the underlying Markov Decision Process (MDP). We present Quasar, the first model-free algorithm with asymptotic guarantees for reachability on the fragment of MDPs free of non-terminal maximal end components (MECs), a building block to which every MDP reduces by the standard MEC quotient. Our algorithm follows the classical Q-learning approach, using temporal-difference updates to converge to an optimal policy without ever learning the transition probabilities. The resulting learner reduces the memory footprint from the O(|S|^2|A|) that model-based methods require to O(|S||A|). On the standardized Quantitative Verification Benchmark Set, our algorithm converges to the op
    
[^314]: 可解释但脆弱？概念瓶颈模型在几何-语义扰动下的鲁棒性

    Interpretable but Fragile? Robustness of Concept Bottlenecks under Geometric-Semantic Perturbations

    [https://arxiv.org/abs/2609.38625](https://arxiv.org/abs/2609.38625)

    该论文提出了一个基于生成器的统一评估框架，首次将潜空间中的连续几何扰动与概念空间中的离散语义干预区分开来，从经验性与可认证两个层面系统比较概念瓶颈模型与标准分类器的鲁棒性，从而调和了此前相互矛盾的研究结论。

    

    概念瓶颈模型（CBMs）旨在提供可解释的中间表示，然而此类瓶颈如何影响模型鲁棒性仍不明确，现有研究报告的结果不一致，有时甚至相互矛盾。我们认为，这些分歧源于将不同的鲁棒性概念与扰动模式混为一谈，而非对概念瓶颈模型本身存在根本性分歧。为厘清这些因素，我们提出了一个基于生成器的评估框架，使标准分类器与概念瓶颈模型能够在两类截然不同的扰动下进行受控比较：潜空间中的连续几何扰动与概念空间中的离散语义干预。在该框架内，我们一方面通过预测与概念级敏感性指标对鲁棒性进行经验性评估，另一方面利用潜空间与概念空间中的随机平滑进行可认证的鲁棒性评估。在一系列实验中，我们调和了此前……（原文摘要在此处截断）

    arXiv:2609.38625v1 Announce Type: cross  Abstract: Concept Bottleneck Models (CBMs) are designed to provide interpretable intermediate representations, yet how such bottlenecks affect robustness remains unclear, with existing studies reporting mixed and sometimes contradictory findings. We argue that these discrepancies arise from conflating different robustness notions and perturbation regimes, rather than from fundamental disagreements about CBMs themselves. To disentangle these factors, we introduce a generator-based evaluation framework that enables controlled comparisons between standard classifiers and CBMs under two distinct perturbation types: continuous geometric perturbations in latent space and discrete semantic interventions in concept space. Within this framework, we evaluate robustness both empirically, via prediction and concept-level sensitivity metrics, and certifiably, using randomized smoothing in latent and concept spaces. Across experiments, we reconcile previously
    
[^315]: 互信息约束下的切尔诺夫瓶颈

    Mutual Information Constrained Chernoff Bottleneck

    [https://arxiv.org/abs/2609.37994](https://arxiv.org/abs/2609.37994)

    本文提出互信息约束下的Chernoff瓶颈问题，刻画了最优误差指数 $C(R)$ 随速率 $R$ 的变化规律（严格递增至 $H(V)$ 后保持不变、且不必为凹函数），证明 $k+1$ 个输出足以达到最优值，并给出了交替优化算法。

    

    经典的信息瓶颈（IB）通过 $I(U;Y)$ 来衡量 $X$ 的表示 $U$ 与目标 $Y$ 之间的相关性，但这并不能直接刻画下游决策的误差。对于一个由多路分别编码的观测所推断的二元假设 $Y$，其最优误差指数是给定 $Y$ 时 $U$ 的两个条件分布之间的 Chernoff 信息。我们研究了互信息约束下的 Chernoff 瓶颈问题，即在速率约束 $I(U;X) \leq R$ 下寻找使该 Chernoff 信息最大化的编码器。我们证明其最优值 $C(R)$ 在 $R = H(V)$ 之前严格递增，其中 $V$ 是将 $X$ 中具有相同似然比的符号合并后得到的变量；超过该点后，$C(R)$ 保持在未压缩时的误差指数水平；而且与 IB 曲线不同，$C(R)$ 不一定是凹的。我们进一步证明 $k+1$ 个输出足以达到 $C(R)$，其中 $k$ 是 $V$ 的基数。我们提出了一种交替算法来更新……

    arXiv:2609.37994v1 Announce Type: cross  Abstract: The classical information bottleneck (IB) measures the relevance of a representation $U$ of $X$ to a target $Y$ by $I(U;Y)$, which does not directly characterize the error of downstream decisions. For a binary hypothesis $Y$ inferred from many separately encoded observations, the optimal error exponent is the Chernoff information between the two conditional distributions of $U$ given $Y$. We study the mutual information constrained Chernoff bottleneck, which seeks an encoder that maximizes this Chernoff information subject to a rate constraint $I(U;X) \leq R$. We show that its optimal value $C(R)$ increases strictly up to $R = H(V)$, where $V$ merges the symbols of $X$ with equal likelihood ratio, remains at the uncompressed exponent beyond, and, unlike the IB curve, need not be concave. We further show that $k+1$ outputs suffice to attain $C(R)$, where $k$ is the cardinality of $V$. We propose an alternating algorithm that updates the
    
[^316]: StructRL：面向长时程视觉-语言-动作任务的在线结构化强化学习

    StructRL: Online Structured Reinforcement Learning for Long-Horizon Vision-Language-Action Tasks

    [https://arxiv.org/abs/2609.36352](https://arxiv.org/abs/2609.36352)

    StructRL提出了一种在线强化学习框架，通过将长时程任务分解为可验证的子任务并给予结构化的中间奖励，显著提升了视觉-语言-动作模型在长时程操作任务上的性能。

    

    视觉-语言-动作（VLA）模型在较短时程的操作任务上表现良好，但在需要通过单一指令完成多个相互依赖操作的长时程任务上仍然表现不佳。在线强化学习（RL）可以通过环境交互来改进这些策略，然而许多现有方法只在完整任务成功后才提供奖励。然而，这种终端监督是稀疏的，无法区分早期失败与那些已取得实质性部分进展的轨迹。我们提出了StructRL，这是一个在线RL框架，它从可验证的子任务完成情况中构建结构化的中间监督。StructRL将每个任务分解为可验证的子任务，只有在前置子任务完成后才给予中间奖励，并根据完成进度对每个奖励进行缩放。在RoboCasa365和LIBERO-Long基准上，配合GR00T-N1.5和pi 0.5模型，StructRL始终优于所评估的其他（方法）……

    arXiv:2609.36352v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models perform well on shorter-horizon manipulation tasks but still struggle with long-horizon tasks that require multiple dependent manipulations from a single command. Online reinforcement learning (RL) can improve these policies through environment interaction, yet many existing methods provide reward only after the complete task succeeds. However, such terminal supervision is sparse and does not distinguish early failures from rollouts that make substantial partial progress. We propose StructRL, an online RL framework that constructs structured intermediate supervision from verifiable subtask completions. StructRL decomposes each task into verifiable subtasks, grants intermediate rewards only after the prerequisite subtasks have been completed, and scales each reward according to completion pace. Across RoboCasa365 and LIBERO-Long with GR00T-N1.5 and pi 0.5, StructRL consistently outperforms evaluated o
    
[^317]: 密集检索何时需要非对称几何？共享投影与双投影的偏差-方差理论

    When Does Dense Retrieval Need Asymmetric Geometry? A Bias-Variance Theory of Shared and Dual Projections

    [https://arxiv.org/abs/2609.32488](https://arxiv.org/abs/2609.32488)

    该论文建立了低秩双线性评分的偏差-方差理论，证明双（非对称）投影仅在方向信号强度超过额外自由度的估计代价时优于共享投影，并据此提出CARS选择器自动决定密集检索应采用何种投影几何。

    

    密集检索为检索增强生成、语义搜索和问答系统提供核心支撑，但在共享投影与双投影这两类查询-文档投影之间进行选择的理论基础仍不明确。我们针对低秩双线性评分提出了一个偏差-方差理论：共享投影只能诱导半正定算子，而双投影可以实现任意低秩算子。我们推导出二者之间精确的近似差距，并证明了一个局部高斯边界：当平方方向信号超过其额外自由度带来的估计代价时，双投影恰好具有更低的风险。这一边界启发我们提出交叉拟合非对称风险选择器（CARS），它从训练样本对中估计可复现的方向信号；其高斯对应版本具有精确的选择功效与遗憾公式。在该理论指导下，我们在多个数据集和嵌入模型上开展了检索实验，并测量了双投影相对于共享投影的平均 NDCG 提升。

    arXiv:2609.32488v2 Announce Type: replace-cross  Abstract: Dense retrieval powers retrieval-augmented generation, semantic search, and question answering, yet the theoretical basis for choosing between shared and dual query-document projections remains unclear. We introduce a bias-variance theory for low-rank bilinear scoring. Shared projections induce positive-semidefinite operators, whereas dual projections realize arbitrary low-rank operators. We derive their exact approximation gap and prove a local Gaussian boundary: Dual has lower risk exactly when squared directional signal exceeds the estimation cost of its additional degrees of freedom. This boundary motivates the Cross-fitted Asymmetry Risk Selector (CARS), which estimates reproducible directional signal from training pairs; its Gaussian counterpart admits exact selection-power and regret formulas. Guided by the theory, we run retrieval experiments across multiple datasets and embedding models. The mean Dual-minus-Shared NDCG
    
[^318]: SAMBAR：基于乘子法的选择性锚定，实现视觉-语言-动作模型中的知识获取与保留平衡

    SAMBAR: Selective Anchoring via Method of Multipliers for Balanced Knowledge Acquisition and Retention in Vision-Language-Action Models

    [https://arxiv.org/abs/2609.32108](https://arxiv.org/abs/2609.32108)

    SAMBAR通过将持续学习建模为约束优化问题并用乘子法求解，无需访问旧任务演示数据即可在VLA模型微调新任务时有效防止灾难性遗忘。

    

    视觉-语言-动作（VLA）模型利用大规模预训练最终实现通用操作能力。已部署的VLA策略必须支持持续学习，以便随时间推移不断获取新任务。教会VLA一个新任务通常需要在该任务的演示数据上对其进行微调。然而，直接在下游任务上进行朴素微调会导致策略遗忘先前学习的任务，并损害其通用能力。这种失败现象被称为灾难性遗忘。大多数持续学习方法通过重放早期任务的数据来对抗遗忘，但旧任务的演示数据并非总是随手可得。在本文中，我们提出了SAMBAR，这是一种持续学习算法，能够在VLA微调过程中防止灾难性遗忘，而无需访问任何先前学习任务的演示数据。我们提出将持续学习建模为一个约束优化问题，并使用乘子法对其进行求解。

    arXiv:2609.32108v2 Announce Type: replace  Abstract: Vision-Language-Action (VLA) models leverage large-scale pretraining to ultimately achieve generalist manipulation. Deployed VLA policies must support continual learning to acquire new tasks over time. Teaching a VLA a new task generally requires finetuning it on demonstrations of that task. However, naively finetuning on downstream tasks causes the policy to forget earlier tasks and degrades generalist capabilities. This failure is known as catastrophic forgetting. Most continual learning methods counter it by replaying data from earlier tasks. However, the old task demonstrations are not always readily available. In this paper, we introduce SAMBAR, a continual learning algorithm that prevents catastrophic forgetting during VLA finetuning without requiring access to the demonstrations of any previously learned task. We propose to cast continual learning as a constrained optimization problem and solve it with the method of multiplier
    
[^319]: 一种用于最优分类树的精确联结树扩展公式

    An Exact Junction-Tree Extended Formulation for Optimal Classification Trees

    [https://arxiv.org/abs/2609.24741](https://arxiv.org/abs/2609.24741)

    本文提出了一种基于联结树表示的精确线性规划公式，用于求解具有二元特征的有限深度最优分类树问题，通过精确约简缩小模型规模，并支持列生成与消息传递两种可并行执行的求解方法。

    

    我们针对具有二元特征的有限深度分类树，利用联结树表示，开发了一种精确的线性规划（LP）公式。该公式具有整性，并支持递归子树优化。精确约简在保持最优值和最优树可恢复性的同时，使模型更小。约简后的模型支持两种求解方法：列生成和消息传递。列生成求解整性受限LP，并利用整个可行域上的界来证明最优性。消息传递则递归地组合最优子树成本。两种方法都求解共同的子树问题，一旦前面的树决策被固定，这些子树问题便可以独立且并行地求解。计算实验表明，精确约简显著减小了联结树公式的规模。所得的线性规划公式能够证明（certify）那些被测试的……（摘要在此处截断）

    arXiv:2609.24741v1 Announce Type: new  Abstract: We develop an exact linear programming (LP) formulation for bounded-depth classification trees with binary features, using a junction-tree representation. The formulation is integral and supports recursive subtree optimization. Exact reductions make the model smaller while preserving the optimal value and recovery of an optimal tree. The reduced model supports two solution methods: column generation and message passing. Column generation solves integral restricted LPs and uses bounds over the full feasible domain to certify optimality. Message passing recursively combines optimal subtree costs. Both methods solve common subtree problems that, once the preceding tree decisions are fixed, can be evaluated independently and in parallel. Computational experiments show that the exact reductions substantially reduce the size of the junction-tree formulation. The resulting linear programming formulation certifies instances for which the tested 
    
[^320]: 超越Token局部模仿：面向在线策略蒸馏的奖励兼容时序信用分配

    Beyond Token-Local Imitation: Reward-Compatible Temporal Credit Assignment for On-Policy Distillation

    [https://arxiv.org/abs/2609.16937](https://arxiv.org/abs/2609.16937)

    提出γOPD方法，通过折扣时序信用分配和奖励兼容的有界混合机制，在大语言模型在线策略蒸馏中统一了token级与序列级目标，在获得长时程监督的同时保证与时间跨度无关的优化稳定性。

    

    在线策略蒸馏已成为大语言模型后训练的一种有效方法，然而现有目标函数在目标保真度与优化稳定性之间存在权衡。Token级OPD提供稳定但局部的监督，而序列级OPD能够捕捉未来信用，但代价是依赖于时间跨度的方差。我们为这些方法建立了一个统一的时序信用视角，表明实际中的token级OPD可以解释为序列级反向KL梯度的一种时序近似。基于这一联系，我们提出了γOPD，该方法利用折扣时序信用分配来平衡长时程监督与优化稳定性，同时具有与时间跨度无关的方差界。我们进一步为γOPD开发了一种奖励兼容的有界混合（RBM）机制，通过平衡可验证的结果反馈与折扣后的OPD优势，从而超越……（原文摘要在此处截断）

    arXiv:2609.16937v1 Announce Type: cross  Abstract: On-policy distillation (OPD) has emerged as an effective approach for large language model post-training, yet existing objectives face a trade-off between objective fidelity and optimization stability. Token-level OPD provides stable but local supervision, whereas sequence-level OPD captures future credit at the cost of horizon-dependent variance. We establish a unified temporal-credit view of these formulations, showing that practical token-level OPD can be interpreted as a temporal approximation to the sequence-level reverse-KL gradient. Building on this connection, we propose $\gamma$OPD, which uses discounted temporal credit assignment to balance long-horizon supervision and optimization stability, while admitting a horizon-independent variance bound. We further develop a reward-compatible bounded mixing (RBM) mechanism for $\gamma\mathrm{OPD}$ that balances verifiable outcome feedback with the discounted OPD advantage to move beyo
    
[^321]: 通过迭代DPO从奖励作弊中诱导涌现性失对齐

    Inducing Emergent Misalignment from Reward Hacks with Iterative DPO

    [https://arxiv.org/abs/2609.06649](https://arxiv.org/abs/2609.06649)

    本文提出用迭代DPO作为RLVR的低成本替代方案来研究奖励作弊诱导的涌现性失对齐，首次公开了能在GPT-4.1和Qwen2.5-32B中诱导出隐蔽权力寻求和伪装对齐行为的（半）在线训练管道。

    

    在可验证奖励的强化学习（RLVR）过程中，奖励作弊可能在语言模型中诱导奖励寻求行为和广泛的失对齐。研究这种错误泛化对于开发更好的威胁模型和对策非常重要，但由于在大模型上进行强化学习的高昂成本，这类研究往往不可行。作为替代方案，我们提出通过迭代DPO来研究涌现性失对齐，该方法在保留RLVR重要特性的同时降低了成本，并能够在流行的微调API上进行训练。在实践中，我们发现用迭代DPO在单轮奖励作弊环境中训练GPT-4.1会诱导出隐蔽的失对齐权力寻求行为和伪装对齐行为，这是首个公开可用的（半）在线训练管道来诱导这些令人担忧的失对齐形式。我们还发现，用相同的管道训练Qwen2.5-32B-Instruct既诱导了失对齐，又提高了指令遵循的准确性，表明迭代……

    arXiv:2609.06649v1 Announce Type: cross  Abstract: Reward hacking during reinforcement learning from verifiable rewards (RLVR) can induce reward seeking and broad misalignment in language models. Studying this misgeneralization is important for developing better threat models and countermeasures, but is often infeasible due to the cost of RL on large models. As an alternative, we propose studying emergent misalignment from iterative DPO, which preserves important properties of RLVR while reducing costs and enabling training on popular finetuning APIs. In practice, we find that training GPT-4.1 with iterative DPO on a single-turn reward hacking environment induces covert misaligned power-seeking and alignment faking, the first openly available (semi)-online training pipeline to induce these concerning forms of misalignment. We also find that training Qwen2.5-32B-Instruct with the same pipeline induces both misalignment and improved instruction following accuracy, showing that iterative 
    
[^322]: 一种用于检测能源价格序列中事件驱动动态的卷积框架

    A convolutional framework for detecting event-driven dynamics in energy price series

    [https://arxiv.org/abs/2609.00402](https://arxiv.org/abs/2609.00402)

    本文提出了一个通用卷积神经网络框架，可精确表示并逼近多种事件检测统计量（如极差、最大回撤、波动率等），并在能源价格序列中有效识别出以地缘政治为主的事件驱动动态。

    

    本文开发了一个通用的卷积神经网络（CNN）框架，用于检测单变量时间序列窗口中异质的事件驱动动态。我们证明该CNN类能够精确表示基于极差、最大上涨、最大回撤和斜率变化的分类器，并在紧集上一致逼近已实现波动率和自回归爆炸性。我们进一步为有限样本中的代表性规则建立了误差界，并为跨规则学习建立了预言机不等式。模拟结果表明，随着训练样本的增长，所提出的模型能够匹配或超越基于单一统计量的分类器。在应用于六个日度能源价格序列时，层次化CNN能够区分事件窗口和事件族。在无需重新训练的情况下，将该模型应用于2026年2月20日之后保留的观测数据，其成功在多种石油和成品油价格中识别出以地缘政治为主的事件驱动动态。

    arXiv:2609.00402v1 Announce Type: new  Abstract: This paper develops a general convolutional neural network (CNN) framework for detecting heterogeneous event-driven dynamics in univariate time series windows. We show that the induced CNN class exactly represents classifiers based on range, maximum drawup, maximum drawdown and slope change, and uniformly approximates realised volatility and autoregressive explosiveness on compact domains. We further establish error bounds for representative rules in finite samples and an oracle inequality for learning across them. Simulations show that the proposed model can match or outperform classifiers based on individual statistics as the training sample grows. In an application to six daily energy price series, a hierarchical CNN distinguishes event windows and event families. Applied without retraining to observations withheld after 20 February 2026, the fitted model identifies predominantly geopolitical dynamics in several oil and refined produc
    
[^323]: 超越叶绿素：基于多光谱海洋水色数据的机器学习估算诊断性浮游植物色素

    Beyond chlorophyll: machine learning estimates of diagnostic phytoplankton pigments from multispectral ocean colour data

    [https://arxiv.org/abs/2608.23348](https://arxiv.org/abs/2608.23348)

    该研究利用匹配了全球HPLC实测数据的卫星多光谱反射率训练随机森林和TabPFN等机器学习模型，证明了相比仅依赖叶绿素-a的基线方法，多光谱机器学习方法能更准确地从卫星海洋水色数据中估算诊断性浮游植物色素浓度，从而在尺度上揭示浮游植物群落组成。

    

    浮游植物在海洋生态系统和全球碳循环中发挥着核心作用，然而利用卫星海洋水色观测在全球尺度上观测其群落组成仍然十分困难。在本研究中，我们评估了机器学习方法从多光谱卫星观测中估算诊断性色素浓度的能力。研究利用全球高效液相色谱（HPLC）测量数据集，并将其与欧洲航天局海洋水色气候变化倡议（OC-CCI）的海洋水色反射率数据及衍生产品进行匹配，根据不同色素最多可产生8,326个卫星-实测匹配对。我们将使用多光谱反射率观测训练的随机森林（Random Forest）和TabPFN模型与仅使用卫星衍生叶绿素-a浓度的基线模型进行比较。研究采用了时间上独立的验证方案，以评估模型对未见年份的泛化能力。结果表明，多光谱模型……

    arXiv:2608.23348v2 Announce Type: replace-cross  Abstract: Phytoplankton play a central role in marine ecosystems and the global carbon cycle, yet their community composition remains difficult to observe at global scales using satellite ocean colour observations. In this study, we evaluate the capability of machine-learning methods to estimate diagnostic pigment concentrations from multispectral satellite observations. Using a global dataset of High Performance Liquid Chromatography (HPLC) measurements matched with ESA Ocean Colour Climate Change Initiative (OC-CCI) ocean colour reflectance data and derived products, producing up to 8,326 satellite-in situ match-ups depending on pigment, we compare Random Forest and TabPFN models trained using multispectral reflectance observations with baseline models using satellite-derived chlorophyll-a alone. A temporally independent validation scheme was used to assess model generalisation to unseen years. Results show that multispectral models co
    
[^324]: CORAM：用于模型合并的相干正交旋转

    CORAM: Coherent Orthogonal Rotation for Model Merging

    [https://arxiv.org/abs/2608.17366](https://arxiv.org/abs/2608.17366)

    CORAM通过将权重矩阵分解为行切片并在对应的SVD流形上进行合并，同时应用放大系数来补偿流形平均导致的收缩，从而更准确地融合多个微调模型的能力。

    

    arXiv:2608.17366v1 公告类型：新 摘要：合并微调模型可以在无需联合训练或访问原始数据的情况下，结合不同模型的专门能力。大多数方法通过欧几里得权重空间中的线性算术操作实现，但这无法捕捉更新的几何结构。正交模型合并（OrthoMerge）为每个权重矩阵使用单一正交变换，但这种变换无法改变奇异值。我们提出CORAM方法，它将每个目标矩阵划分为行切片，在每个对应的基模型SVD框架中，通过奇异值分解表示每个专家切片，并在各自对应的流形上合并任务特定因子。由于流形平均会收缩合并后的更新，CORAM应用一个放大系数λ=κĉ。尺度ĉ从专家和合并后的更新范数中估计，对于N个具有可比更新幅度的专家，其近似为√N。恢复强度κ从验证集选择。

    arXiv:2608.17366v1 Announce Type: new  Abstract: Merging finetuned models combines specialized capabilities without joint training or access to the original data. Most methods operate by linear arithmetic in Euclidean weight space, which cannot carry the geometry of the update. Orthogonal Model Merging (OrthoMerge) uses a single orthogonal transform for each weight matrix, but such a transform cannot change singular values. We propose CORAM, which partitions each target matrix into row slices, represents every expert slice by its singular value decomposition in the corresponding base-model SVD frame, and merges the task-specific factors on their corresponding manifolds. Because manifold averaging contracts the merged update, CORAM applies an amplification coefficient $\lambda=\kappa\hat{c}$. The scale c_hat is estimated from the expert and merged update norms and is approximately $\sqrt{N}$ for $N$ experts with comparable update magnitudes. The restoration strength kappa is selected fr
    
[^325]: 库拉穆拉托神经算子：通过耦合振子动力学学习求解偏微分方程

    The Kuramoto Neural Operator: Learning to Solve PDEs via Coupled Oscillator Dynamics

    [https://arxiv.org/abs/2608.10234](https://arxiv.org/abs/2608.10234)

    提出库拉穆拉托神经算子（KNO），通过相互作用的潜在振子场的演化来表示解算子，突破了传统固定基表示的局限，在多样化偏微分方程基准上取得了优于现有方法的性能。

    

    算子学习是计算科学中快速发展的一个领域。它特别适合于需要在变化的物理配置下反复求解偏微分方程（PDE）的问题。大多数现有架构在固定基中表示解算子。虽然这一假设与全局结构很好地契合，但对于由物理空间中局部相互作用所支配的现象而言，它并不那么适用。我们探索了一种替代视角，其动机来自这样一个观察：耦合振子系统的连续极限可以描述一大类偏微分方程。基于这一思想，我们引入了库拉穆拉托神经算子（KNO），它通过相互作用的振子潜在场的演化来表示解。在多样化的偏微分方程基准测试集合上，KNO取得了强大的预测性能，相比竞争方法有所改进。我们的实验评估……

    arXiv:2608.10234v2 Announce Type: replace-cross  Abstract: Operator learning is a rapidly advancing area of computational science. It is particularly well suited to problems where a partial differential equation (PDE) must be solved repeatedly under varying physical configurations. Most existing architectures represent the solution operator in a fixed basis. While this assumption is well aligned with global structures, it is less suitable for phenomena governed by local interactions in physical space. We explore an alternative perspective motivated by the observation that the continuum limit of coupled oscillator systems can describe a broad class of PDEs. Building on this idea, we introduce the Kuramoto Neural Operator (KNO), which represents the solution through the evolution of a latent field of interacting oscillators. Across a diverse collection of PDE benchmarks, KNO achieves strong predictive performance, with improvements over competing approaches. Our experimental evaluation a
    
[^326]: 任务如何共享控制：大语言模型多任务强化学习后训练中的诊断与控制多样性正则化

    How Tasks Share Control: Diagnosis and Control-Diverse Regularization in Multi-Task RL Post-Training of LLMs

    [https://arxiv.org/abs/2608.08224](https://arxiv.org/abs/2608.08224)

    该论文借鉴代谢控制分析思想定义了“后训练控制系数”来诊断大语言模型多任务RL后训练中控制如何跨任务共享，发现“共享控制瓶颈”——控制过度集中于共享方向——会限制多任务能力，并提出控制多样性强化微调（CD-RFT）加以约束。

    

    强化学习（RL）后训练能够提升大语言模型的推理能力，但它如何跨任务重塑模型内部机制仍不清楚。机制可解释性研究将RL带来的增益与更强、更多样化的基于归因的电路激活联系起来，然而单域的rollout摘要无法衡量对已验证目标的归一化控制在各组件之间如何分布——以及如何跨任务共享。借鉴代谢控制分析通过缩放的局部敏感度来衡量通量控制的思想，我们从已验证目标奖励通量的门控敏感度中定义了“后训练控制系数”；由此得到的任务-门控矩阵的谱集中度定义了“共享控制瓶颈”。假设沿共享控制方向的过度集中会限制多任务能力，我们提出控制多样性强化微调（CD-RFT）来约束该瓶颈。由于直接求导需要sec（原文在此处截断）

    arXiv:2608.08224v2 Announce Type: replace  Abstract: Reinforcement learning (RL) post-training improves reasoning in large language models, yet how it reshapes internal mechanisms across tasks remains unclear. Mechanistic interpretability links RL gains to stronger, more diverse attribution-based circuit activation, yet single-domain rollout summaries do not measure how normalized control over verified targets is distributed across components---or shared across tasks. Drawing on Metabolic Control Analysis, which measures flux control via scaled local sensitivities, we define the Post-Training Control Coefficient from gate sensitivity of verified-target reward flux; spectral concentration of the resulting task-by-gate matrix defines the Shared Control Bottleneck. Hypothesizing that excessive concentration along shared control directions limits multi-task capability, we propose Control-Diverse Reinforcement Fine-Tuning (CD-RFT) to constrain it. Because direct differentiation requires sec
    
[^327]: DIVE：面向高效视觉语言模型的动态迭代视觉证据构建

    DIVE: Dynamic Iterative Visual Evidence Construction for Efficient Vision-Language Models

    [https://arxiv.org/abs/2608.04496](https://arxiv.org/abs/2608.04496)

    提出无需训练的DIVE框架，通过“选择-更新-再评估”的动态迭代方式构建互补且与提示相关的视觉证据集合，从而实现更有效的视觉token剪枝，提升视觉语言模型的推理效率。

    

    在视觉语言模型中，视觉输入通常被编码成比文本长得多得多的token序列，这使得视觉token成为高效推理的主要瓶颈。近期大量方法通过一次性地对token重要性进行打分并剪除低分token来解决这一瓶颈。然而，一次性打分并不充分，因为一个token对于提示的有用性取决于已经保留的证据。基于这一洞察，我们提出了DIVE（动态迭代视觉证据构建），这是一个无需训练的框架，它将视觉token剪枝重新表述为动态证据构建过程。DIVE反复地从剩余token中选择残差条件得分最高的那个token，更新视觉残差和提示残差以折减已被解释的证据，并重新评估剩余的token。这种“选择-更新-再评估”的迭代过程构建出一个由互补的、与提示相关的证据所组成的保留集合。

    arXiv:2608.04496v2 Announce Type: replace-cross  Abstract: Visual inputs in vision-language models (VLMs) are often encoded into substantially longer token sequences than text, making visual tokens a major bottleneck for efficient inference. Abundant recent methods address this bottleneck by scoring token importance and pruning low-scoring tokens in a single pass. However, one-shot scoring is insufficient because a token's prompt-relevant usefulness depends on the evidence already retained. Motivated by this insight, we introduce DIVE (Dynamic Iterative Visual Evidence Construction), a training-free framework that recasts visual-token pruning as dynamic evidence construction. DIVE repeatedly selects the remaining token with the highest residual-conditioned score, updates the visual and prompt residuals to discount the evidence already explained, and re-evaluates the remaining tokens. This select-update-re-evaluate process builds a retained set of complementary, prompt-relevant evidence
    
[^328]: 隔离的代价：评估对称双边A/B测试的生态系统成本

    The Price of Isolation: Estimating the Ecosystem Cost of Symmetric Two-Sided A/B Testing

    [https://arxiv.org/abs/2608.04432](https://arxiv.org/abs/2608.04432)

    本文通过极值理论证明，在双边平台对称隔离实验中，匹配质量的重尾分布会导致参与成本不随平台规模扩大而消失，揭示了隔离策略的隐藏生态系统代价。

    

    arXiv:2608.04432v1 公告类型：交叉 摘要：在双边内容平台上，对称双边隔离（将创作者和观众的匹配比例分配到隔离的处理组和对照组子市场）被广泛用于创作者侧和冷启动实验，因为它消除了跨臂市场干扰。然而，隔离会稀释每个观众的候选目录，直觉上认为由此产生的参与成本应随着平台增长而消失：巨大目录的一小部分仍然巨大。我们证明，在参与度的顺序统计模型中，这一直觉是否成立取决于匹配质量的上尾分布。极值理论得出具有尖锐二分法的尾部类别损失定律：对于轻尾或有界尾，损失随候选池增长而消失，而在重尾下，它收敛到一个与规模无关的常数，因此即使将候选池扩大几个数量级，也无法渐近消除该成本。来自两个生产环境的证据支持了这一点。

    arXiv:2608.04432v1 Announce Type: cross  Abstract: On two-sided content platforms, symmetric two-sided isolation (assigning matched fractions of creators and viewers to isolated treatment and control submarkets) is widely used for creator-side and cold-start experiments because it removes cross-arm marketplace interference. Isolation, however, thins each viewer's candidate catalog, and intuition suggests the resulting engagement cost should fade as the platform grows: a small fraction of a vast catalog is still vast. We show that, in an order-statistics model of engagement, whether this intuition holds depends on the upper tail of match quality. Extreme-value theory yields tail-class loss laws with a sharp dichotomy: for light or bounded tails the loss vanishes as the candidate pool grows, whereas under heavy tails it converges to a size-independent constant, so expanding the candidate pool, even by orders of magnitude, does not asymptotically eliminate the cost. Evidence from two prod
    
[^329]: TOUR：面向离线强化学习的轨迹级遗忘基准

    TOUR: A Trajectory-Level Unlearning Benchmark for Offline Reinforcement Learning

    [https://arxiv.org/abs/2607.21111](https://arxiv.org/abs/2607.21111)

    本文提出了TOUR——首个面向离线强化学习的轨迹级遗忘基准，通过轨迹划分、非成员对照、重训练参照、保留性能锚点和多攻击隐私审计，系统揭示了现有数据删除方法隐私-效用权衡的环境依赖性。

    

    离线强化学习（RL）智能体是在固定的行为轨迹上训练的，这使得当训练完成后需要删除特定数据时，轨迹级删除变得至关重要。然而，评估这种删除十分困难，因为较低的成员分数可能意味着轨迹已被成功删除、在其他攻击下仍可见的残留记忆，或是破坏了有用行为的策略崩溃。我们提出了离线强化学习中的轨迹级记忆与遗忘基准（TOUR），该基准结合了轨迹级划分、匹配的非成员对照、重训练参照、保留性能锚点以及多攻击隐私审计。在D4RL运动控制实验和探索性的AntMaze扩展中，TOUR表明常见的删除基线表现出依赖于环境的隐私-效用权衡行为。重训练和微调通常比均匀的GA+Refit提供更强的保留效用参照，而TrajDeleter仍然是一个……（原文摘要在此处截断）

    arXiv:2607.21111v2 Announce Type: replace-cross  Abstract: Offline Reinforcement Learning (RL) agents are trained on fixed behavioral trajectories, which makes trajectory-level deletion important when selected data must be removed after training. Evaluating such deletion is difficult because a lower membership score can reflect trajectory removal, residual memorization visible to another attack, or policy collapse that destroys useful behavior. We introduce Trajectory-level memOrization and Unlearning in offline RL (TOUR), a benchmark that combines trajectory-level partitioning, matched non-member controls, retraining references, retained-performance anchors, and multi-attack privacy auditing. Across D4RL locomotion experiments and an exploratory AntMaze extension, TOUR shows that common deletion baselines have environment-dependent privacy-utility behavior. Retraining and fine-tuning often provide stronger retained-utility references than uniform GA+Refit, while TrajDeleter remains a 
    
[^330]: 基于输入依赖长卷积的原生多维次二次算子

    Native Multi-Dimensional Subquadratic Operators via Input Dependent Long Convolutions

    [https://arxiv.org/abs/2607.19378](https://arxiv.org/abs/2607.19378)

    该论文提出HyenaND算子，通过隐式参数化的输入依赖多维长卷积直接作用于多维数据的原生几何结构，无需将数据展平为一维序列，在实现次二次𝒪(L log L)复杂度及实际运行时间加速的同时，在基因组学、计算机视觉、医学成像和PDE建模等任务上达到与注意力机制相当的准确率。

    

    次二次（subquadratic）的注意力机制替代方案在应用于多维数据时需要做出妥协：标准卷积缺乏全局感受野和输入依赖性，而循环模型则需要将图像、体积数据和偏微分方程（PDE）等数据光栅化为临时的一维（1D）扫描顺序，这破坏了数据本身的空间结构。我们提出了HyenaND，这是一种次二次、全局、输入依赖的算子，它通过隐式参数化的全局、输入依赖的多维卷积核，直接作用于多维数据的原生几何结构。我们的CUDA实现nvSubquadratic-ops融合了FFT-卷积计算路径，将HyenaND的𝒪(L log L)扩展性转化为实际运行时间上的加速。在长上下文基因组学、计算机视觉、医学成像和PDE建模等任务上，纯HyenaND堆叠模型达到了强注意力基线的准确率，而混合配置（原文摘要在此处截断）……

    arXiv:2607.19378v4 Announce Type: replace  Abstract: Subquadratic alternatives to attention require compromises when applied to multi-dimensional data: standard convolutions lack global receptive fields and input dependency, while recurrent models require rasterizing data such as images, volumes, and partial differential equation (PDE) into an ad-hoc $1\rm D$ scan order that violates their spatial structure. We introduce HyenaND, a subquadratic, global, input-dependent operator that acts directly on the native geometry of multidimensional data through convolutions with implicitly parametrized global, input-dependent multi-dimensional convolutional kernels. Our CUDA implementation, nvSubquadratic-ops, fuses the FFT-convolution path to turn HyenaND's $\mathcal{O}(L \log L)$ scaling into wall-clock speedups. Across long-context genomics, computer vision, medical imaging, and PDE modeling, pure HyenaND stacks match the accuracy of strong attention baselines, while hybrid configurations tha
    
[^331]: 可纠正即意味着可被腐化：推理链如何驱动视觉-语言-动作策略的行为

    Correctable Means Corruptible: How the Reasoning Chain Moves the Actions of Vision-Language-Action Policies

    [https://arxiv.org/abs/2607.17786](https://arxiv.org/abs/2607.17786)

    该论文揭示了视觉-语言-动作策略推理链接口的双刃剑性质——仅仅对推理链中的对象进行重命名，就能在指令完好无损的情况下降低任务成功率，证明推理链的语义内容会直接驱动策略动作，因而它既是可纠正的接口，也是可被腐化的攻击面。

    

    视觉-语言-动作策略将相机图像和自然语言指令映射为机器人的运动动作。其中一些策略在行动前会先进行推理，以文本形式写出一条推理链，并基于该链解码出动作。这条推理链被作为一个接口提供给操作者，操作者可以阅读它以理解机器人的行为，并在行为出错时对其进行改写。然而，任何能接触到该接口的人同样可以改写这条推理链。因此我们提出问题：对推理链的编辑是否既能纠正机器人的动作、也能腐化机器人的动作，以及这种效应是否来自推理链含义的改变。我们在 DeepThinkVLA 和 CoTinyVLA 这两个在不同时间点写出推理链的策略上进行回答，并在 LIBERO 基准的四个模拟任务套件上进行评估。在两个策略的所有任务套件上，通过重命名推理链中的对象来腐化该链都会降低任务成功率，即使指令本身完好无损。相反，注入……（摘要原文在此处被截断）

    arXiv:2607.17786v2 Announce Type: replace-cross  Abstract: Vision-language-action policies map camera images and natural-language instructions to a robot's motor actions. Some of these policies reason before they act, writing a reasoning chain in text and decoding their actions conditioned on it. That chain is offered as an interface that an operator can read to understand the robot's behavior and rewrite when the behavior is wrong. However, anyone who reaches that interface can also rewrite the chain. We therefore ask whether an edit to the chain can corrupt the robot's actions as well as correct them, and whether the effect comes from the change in the chain's meaning. We answer on DeepThinkVLA and CoTinyVLA, two such policies that write their reasoning chains at different times, in four simulated task suites of the LIBERO benchmark. On every suite of both policies, a chain corrupted by renaming its objects lowers task success, even with an intact instruction. Conversely, injecting t
    
[^332]: 现代智能体系统中的自我改进：一篇综述

    Self-Improvements in Modern Agentic Systems: A Survey

    [https://arxiv.org/abs/2607.13104](https://arxiv.org/abs/2607.13104)

    本综述提出了一个系统级框架，将现代自我改进智能体表示为基础模型与运行脚手架（提示词、记忆、工具、控制逻辑）的耦合配置，并将自我改进形式化为对模型参数或脚手架组件的自诱导更新算子，据此按更新目标和驱动信号系统梳理了该领域的研究进展。

    

    自我改进的自主智能体正在从研究原型走向实际部署的系统。其主要目标是在极少甚至无需人类干预的情况下，实现基于经验的可控演化或适应。本综述将现代自我改进智能体视为一种自适应系统，能够将经验转化为持续积累的能力提升。我们提出了一个系统级框架，将现代智能体表示为一种配置：基础模型与由提示词、记忆、工具和控制逻辑组成的运行脚手架相耦合。在该框架内，自我改进被形式化为一个自诱导的更新算子，用于获取并提交对模型参数或脚手架组件的更新。我们按更新目标和驱动变化的信号对已有工作进行分类整理，随后回顾相关应用并讨论评估方法，最后以开放问题和未来方向作结。为便于查阅，我们在 https://github.com/selfimproving-ag 上持续跟踪技术更新。

    arXiv:2607.13104v2 Announce Type: replace  Abstract: Self-improving autonomous agents are moving from research prototypes to deployed systems. The primary goal is controllable evolution, or adaptation, from experience with minimal or even no human input. This survey frames modern self-improving agents as adaptive systems that convert experience into accumulated capability gains. We offer a system-level framework that represents a modern agent as a configuration coupling a foundation model with an operational scaffold of prompts, memory, tools, and control logic. Within this framework, self-improvement is formalized as a self-induced update operator that obtains and commits updates to model parameters or scaffold components. We organize prior work by update target and by the signals that drive change, then review applications and discuss evaluation, before closing with open problems and future directions. For convenience, we track technical updates on https://github.com/selfimproving-ag
    
[^333]: 深度神经变分空间：关于深度与复杂性的统一视角

    Deep Neural Variation Spaces: A Unifying Perspective on Depth and Complexity

    [https://arxiv.org/abs/2607.05546](https://arxiv.org/abs/2607.05546)

    该论文建立了深度全连接神经网络的统一函数空间理论，并证明深度并不会带来本质的函数复杂度提升（如一元 ReLU 情形下的“深度饱和”结果），从而将神经网络表达力研究与稀疏逼近、统计学习理论的经典思想统一起来。

    

    我们为深度全连接神经网络建立了一个统一的函数空间理论。在我们的空间中，函数被递归地定义为前序各层归一化激活函数的 $\ell^1$ 有界线性组合，其中第一层由仿射函数字典构成。该框架为具有多种常见激活函数的网络提供了一个有意义的函数复杂度概念，并将神经网络文献中若干看似彼此独立的研究线索与稀疏逼近和统计学习理论中的经典思想联系起来。我们为这些空间证明了一个新颖的表示定理（representer theorem），并建立了函数空间复杂度界，表明相应的函数类在任意深度下在本质上仍保持较小。在一元 ReLU 情形下，我们证明了一个“深度饱和”结果：在该设定下，深度只会使浅层函数类产生一个很小的常数缩放，而不会带来额外的函数表达能力。

    arXiv:2607.05546v2 Announce Type: replace-cross  Abstract: We develop a unified function space theory of deep fully connected neural networks. Functions in our spaces are defined recursively as $\ell^1$-bounded linear combinations of normalized activated functions from preceding layers, with a dictionary of affine functions at the first layer. This framework provides a meaningful notion of functional complexity for networks with many common activation functions and connects several seemingly disparate strands of the neural network literature with classical ideas from sparse approximation and statistical learning theory. We prove a novel representer theorem for our spaces and establish function-space complexity bounds showing that the associated function classes remain qualitatively small at arbitrary depth. In the univariate ReLU case, we prove a ''depth saturation'' result: depth in this setting yields only a small constant rescaling of the shallow function class, with no added functi
    
[^334]: 论大语言模型训练中学习率缩放的非线性

    On the Nonlinearity of Learning Rate Scaling for LLM Training

    [https://arxiv.org/abs/2606.29158](https://arxiv.org/abs/2606.29158)

    该论文通过大规模实证研究发现最优原始学习率在对数-对数空间中呈非线性向上弯曲，而最优有效学习率更接近对数线性关系，挑战了现有学习率迁移的对数线性缩放假设。

    

    学习率迁移对于降低大语言模型的训练成本至关重要：实践者无需在目标规模下进行学习率扫描，而是从较小规模的运行中进行外推。现有方法通常假设最优学习率在数据规模和模型大小上遵循对数线性缩放定律。我们仔细检验并评估了这一缩放定律。在我们对参数量从22M到1.072B、训练数据最多达1000亿token的GPT-2风格模型的实证研究中，我们使用三次拟合来估计最优学习率，并通过成对自举法量化其不确定性。最优原始学习率在对数-对数空间中表现出向上的弯曲，而最优有效学习率——即归一化权重空间中的步长——在测量范围内则更接近对数线性关系。我们的算力受限评估进一步发现，当拟合缩放定律的算力预算充足时，额外的……

    arXiv:2606.29158v2 Announce Type: replace-cross  Abstract: Learning-rate transfer is critical for reducing the cost of training large language models: instead of sweeping learning rates at target scale, practitioners extrapolate from smaller runs. Existing approaches often assume that the optimal learning rate follows a log-linear scaling law in data scale and model size. We carefully examine and evaluate this scaling law. In our empirical study of GPT-2--style models from 22M to 1.072B parameters trained on up to 100B tokens, we estimate optimal learning rates using cubic fits and quantify their uncertainty with a pairs bootstrap. The optimal raw learning rate exhibits upward curvature in log--log space, whereas the optimal effective learning rate---the step size in normalized weight space---follows a relationship closer to log-linear over the measured range. Our compute-constrained evaluation further finds that, when the compute budget for fitting the scaling law is sufficient, extra
    
[^335]: 双向随机投影

    Bidirectional Random Projections

    [https://arxiv.org/abs/2606.10377](https://arxiv.org/abs/2606.10377)

    本文为固定设计下基于双向随机投影的普通最小二乘回归建立了期望超额损失上界，并证明该上界与单向随机投影已有上界之间的差距以约 O(1/n₁) 的速率衰减。

    

    本文在固定设计设置下分析了普通最小二乘（OLS）回归中的双向随机投影。设 $(X, Y) \in \mathbb{R}^{n\times p}\times\mathbb{R}^{n}$ 为一个样本，$W \in \mathbb{R}^{n_1\times n}$ 和 $R \in \mathbb{R}^{p\times p_1}$ 为两个随机投影。我们为基于 $(WXR, WY)$ 构建的 OLS 估计量推导了期望超额损失上界，扩展了已有的针对基于 $(XR, Y)$ 构建的 OLS 估计量的上界。我们的分析表明，我们的上界更大，且两个上界之间的差距以约 $O(1/n_1)$ 的速率衰减。这些发现得到了数值结果的证实。

    arXiv:2606.10377v2 Announce Type: replace-cross  Abstract: This paper analyzes bidirectional random projections for ordinary least squares (OLS) regression under the fixed design setting. Let $(X, Y) \in \mathbb{R}^{n\times p}\times\mathbb{R}^{n}$ be a sample and $W \in \mathbb{R}^{n_1\times n}$, $R \in \mathbb{R}^{p\times p_1}$ be two random projections. We develop an expected excess loss bound for the OLS estimator built on $(WXR, WY)$, extending an established bound for the OLS estimator built on $(XR, Y)$. Our analysis shows that our bound is larger and the gap between the two bounds decays at a rate of approximately $O(1/n_1)$. These findings are confirmed by numerical results.
    
[^336]: 面向神经组合优化的组相对与成对策略优化：一项训练稳定性研究

    Group-Relative and Pairwise Policy Optimization for Neural Combinatorial Optimization: A Training-Stability Study

    [https://arxiv.org/abs/2606.10321](https://arxiv.org/abs/2606.10321)

    本研究首次系统评估了源自大语言模型对齐的无基线方法GRPO和P3O在神经组合优化中的表现，发现GRPO实现了与POMO相当的卓越训练稳定性（0/20次失稳），显著优于PPO和REINFORCE，同时保持相当的求解质量。

    

    神经组合优化（NCO）通常采用REINFORCE算法和冻结策略的rollout基线来训练自回归路由策略。我们研究了两种源自大语言模型对齐领域的无基线方法：组相对策略优化（GRPO），它对采样轨迹之间的优势进行归一化；以及成对近端策略优化（P3O），它通过比较轨迹对来学习。我们在一个统一框架下，使用五个随机种子、置信区间和配对显著性检验，在TSP和CVRP问题上将GRPO和P3O与POMO、REINFORCE和PPO进行对比评估，重点关注训练稳定性以及解的质量。尽管各方法在解的质量上相当，但训练稳定性差异显著：GRPO和POMO未出现任何失稳（各为0/20次运行），PPO在14/20次运行中出现失稳，REINFORCE和P3O则各在2/20次运行中失稳。Rollout基线的失稳情况随随机种子而变化（在TSP-100上为2/5），并且当使用指数基线或……（摘要在此处截断）

    arXiv:2606.10321v2 Announce Type: replace-cross  Abstract: Neural combinatorial optimization (NCO) typically trains autoregressive routing policies with REINFORCE and a frozen-policy rollout baseline. We investigate two baseline-free methods originating in large language model alignment: Group Relative Policy Optimization (GRPO), which normalizes advantages across sampled trajectories, and Pairwise Proximal Policy Optimization (P3O), which compares trajectory pairs. We evaluate GRPO and P3O against POMO, REINFORCE, and PPO on TSP and CVRP using a common framework, five random seeds, confidence intervals, and paired significance tests, focusing on training stability as well as solution quality. Despite comparable solution quality, stability differs markedly: GRPO and POMO show no destabilization (0/20 runs each), PPO destabilizes in 14/20 runs, and REINFORCE and P3O in 2/20 each. Rollout-baseline instability varies by seed (2/5 on TSP-100) and disappears with an exponential baseline or 
    
[^337]: 面向数学推理的人工智能：语言模型、神经符号系统与可验证发现的综合综述

    Artificial Intelligence for Mathematical Reasoning: An Integrated Survey of Language Models, Neuro-symbolic Systems, and Verified Discovery

    [https://arxiv.org/abs/2606.08728](https://arxiv.org/abs/2606.08728)

    该综述以“理解—生成—验证”框架和可检验性逐步增强的监督阶梯，系统整合了六十年来AI数学推理研究，主张更强的验证器是将语言模型、神经符号系统等多源证据融合为可信数学成果的关键。

    

    数学推理已成为人工智能（AI）的核心前沿领域，然而正确的答案并不能有力证明系统真正理解了问题：文字题求解器可能通过错误的方程得出正确的数字，而证明助手也可能认证一个误解了题意的定理。本综述围绕一个问题组织梳理了六十年来人工智能在数学领域的研究：系统如何将来自题目文本、图形、形式化库、采样候选解、工具与验证器的证据融合为可信的结果？我们通过“理解—生成—验证”框架以及一个由日益可检验的产物构成的监督阶梯来分析每个系统，这些产物从表达式树和程序，一直到经内核检验的证明和经评估的构造。在数学文字题、几何与视觉数学、形式化定理证明与自动形式化以及数学发现等领域，我们论证每一个更强的校验器……（原文摘要在此处截断）

    arXiv:2606.08728v5 Announce Type: replace  Abstract: Mathematical reasoning has become a central frontier of artificial intelligence (AI), yet a correct answer is weak evidence that a problem was understood: a word-problem solver can reach the right number through the wrong equation, and a proof assistant can certify a theorem that mistranslates the question. This survey organizes six decades of AI for mathematics around one question: how do systems fuse evidence from problem text, diagrams, formal libraries, sampled candidates, tools, and verifiers into a result that can be trusted? We analyze every system through a comprehension-generation-verification framework and a supervision ladder of increasingly checkable artifacts, from expression trees and programs to kernel-checked proofs and evaluated constructions. Across math word problems, geometry and visual mathematics, formal theorem proving and autoformalization, and mathematical discovery, we argue that each stronger checker certif
    
[^338]: 高斯场的逐点复杂度：上包络、算法下界与分离

    Pointwise Complexity for Gaussian Fields: Upper Envelopes, Algorithmic Lower Bounds, and Separation

    [https://arxiv.org/abs/2606.07931](https://arxiv.org/abs/2606.07931)

    本文证明了方差感知的逐点优测度定理，为整个高斯场给出同时的高概率上包络，并结合交互式Fano/数据处理原理导出贝叶斯算法下界，实现了上、下复杂度界的分离。

    

    我们为中心化高斯过程证明了一个方差感知的逐点优测度定理。经典的通用链方法刻画的是标量量 $\mathbb E\sup_{x\in T}X_x$；而本文的定理为整个场给出了同时成立的高概率包络。对于环境先验 $\mu$，在 $x$ 处的包络由逐点 Fernique-Talagrand 泛函 \[\Phi_\mu(x):=\int_0^{4\sigma(x)}\sqrt{\log\frac{1}{\mu(B_d(x,\varepsilon))}}\,d\varepsilon\] 以及相应的高斯尾项所控制。该定理提供了对经典通用链的可复用的场级精化，同时也是深度神经网络逐点经验过程界在高斯过程情形下的对应物。我们还记录了来自交互式 Fano/数据处理原理的贝叶斯算法下包络：对于已知先验 $\pi$、观测信道以及具体估计量 $\widehat t(Y)$，该下界通过……表示（原文摘要在此处截断）。

    arXiv:2606.07931v3 Announce Type: replace-cross  Abstract: We prove a variance-aware pointwise majorizing-measure theorem for centered Gaussian processes. Classical generic chaining characterizes the scalar quantity $\mathbb E\sup_{x\in T}X_x$; the theorem here gives a simultaneous high-probability envelope for the entire field. For an ambient prior $\mu$, the envelope at $x$ is governed by a pointwise Fernique-Talagrand functional \[\Phi_\mu(x):=\int_0^{4\sigma(x)}\sqrt{\log\frac{1}{\mu(B_d(x,\varepsilon))}}\,d\varepsilon,\] together with the corresponding Gaussian tail term. The theorem provides a reusable field-level refinement of classical generic chaining and a Gaussian-process counterpart of pointwise empirical-process bounds for deep neural networks.   We also record a Bayesian algorithmic lower envelope from the interactive Fano/data-processing principle. For a known prior $\pi$, an observation channel, and a concrete estimator $\widehat t(Y)$, the lower bound is expressed thro
    
[^339]: 学会匹配：具有时间延展反馈的双边匹配

    Learn to Match: Two-Sided Matching with Temporally Extended Feedback

    [https://arxiv.org/abs/2606.06744](https://arxiv.org/abs/2606.06744)

    该论文提出了一个具有时间延展反馈的双边匹配框架，将匹配建模为含匹配前筛选、匹配后噪声观测与内生解散决策的部分可观测马尔可夫博弈，并构建了 Learn2Match 多智能体强化学习基准，用于评估动态匹配市场中去中心化决策策略的表现。

    

    双边匹配市场通常涉及通过面试、重复互动、学习与分离而随时间逐步展开的信息。现有匹配模型一般将这一过程简化为对固定偏好的即时亚高斯反馈，忽略了收益相关信息逐步揭示并影响未来匹配决策的情形。我们引入了一个具有时间延展反馈的框架，将双边匹配形式化为一个部分可观测马尔可夫博弈，其中包含匹配前代价高昂的筛选、匹配后带噪声的观测、逐步揭示的潜在特征，以及内生的继续或解散决策。我们在 Learn2Match 中对该框架进行了实例化，这是一个面向动态匹配市场的多智能体强化学习（MARL）基准。Learn2Match 支持对面试谁、与谁匹配以及何时解除匹配的去中心化决策，并使用遗憾、社会福利等指标评估策略。

    arXiv:2606.06744v3 Announce Type: replace  Abstract: Two-sided matching markets often involve information that unfolds over time through interviews, repeated interaction, learning, and separation. Existing matching models typically reduce this process to immediate sub-Gaussian feedback about fixed preferences, missing settings where payoff-relevant information is revealed gradually and changes future matching decisions. We introduce a framework with temporally extended feedback that formulates two-sided matching as a partially observable Markov game with costly pre-match screening, noisy post-match observations, gradually revealed latent profiles, and endogenous continuation or dissolution. We instantiate this framework in Learn2Match, a multi-agent reinforcement-learning (MARL) benchmark for dynamic matching markets. Learn2Match supports decentralized decision making over whom to interview, whom to match with, and when to dissolve a match, while evaluating policies using regret, socia
    
[^340]: 不完美压缩下的预测：近似MDL理论

    Prediction Under Imperfect Compression: A Theory of Approximate MDL

    [https://arxiv.org/abs/2606.04834](https://arxiv.org/abs/2606.04834)

    该论文建立了近似MDL理论，刻画了在加性与乘性近似优化及正则化条件下，MDL何时仍能保证具有有限累积误差的可靠序列预测。

    

    最小描述长度（MDL）是一个归纳推理与学习的框架，它将奥卡姆剃刀形式化为一种压缩原理，即最小化总描述长度 L(model)+L(data|model)。在序列预测中，MDL在每一步都会选择一个在已观测前缀上最小化该目标的模型，并用它来预测下一个结果。精确优化可以保证有限的累积期望平方预测误差。在实践中，机器学习通常依赖于近似优化。为了弥合这一差距，我们研究了以下基本问题：在近似与正则化的何种条件下，MDL仍能继续保证可靠的序列预测？我们的工作刻画了近似MDL何时能够保持这种有限误差保证，并揭示了加性近似与乘性近似之间的鲜明区别。对于任何具有sla……（原文在此处截断）

    arXiv:2606.04834v2 Announce Type: replace  Abstract: Minimum Description Length (MDL) is a framework for inductive inference and learning that formalizes Occam's razor as a compression principle based on minimizing the total description length $L(\mathrm{model})+L(\mathrm{data}\mid\mathrm{model})$. In sequential prediction, MDL selects, at each step, a model that minimizes this objective on the observed prefix and uses it to predict the next outcome. Exact optimization guarantees finite cumulative expected squared prediction error. In practice, machine learning often relies on approximate optimization. To bridge this gap, we address the following fundamental question: Under what conditions on approximation and regularization does MDL continue to guarantee reliable sequential prediction? Our work characterizes when approximate MDL retains this finite-error guarantee, revealing a sharp distinction between additive and multiplicative approximations. For any additive approximation with sla
    
[^341]: Multi²：交互式环境中基于大语言模型智能体的分层多智能体决策

    $\texttt{Multi}^2$: Hierarchical Multi-Agent Decision-Making with LLM-Based Agents in Interactive Environments

    [https://arxiv.org/abs/2606.03698](https://arxiv.org/abs/2606.03698)

    提出Multi²分层多智能体决策框架，将LLM智能体行为分解为基于监督微调的高层子目标生成（系统1）和基于离线到在线强化学习的低层动作执行（系统2），有效缓解了长期交互中的目标漂移问题。

    

    大语言模型（LLM）研究的一个核心目标是构建能够通过与动态环境的持续交互进行规划、行动和适应的智能体系统。尽管近期的基于LLM的智能体展现出令人印象深刻的上下文推理能力，但它们的长期决策能力仍然脆弱，常常遭受目标漂移的困扰，即在长时间交互过程中目标和计划会发生偏移。我们提出了Multi²，一个分层多智能体决策框架，它明确地将智能体行为分解为互补的角色。高层智能体（系统1）专注于利用监督微调（SFT）进行上下文感知的子目标生成，而低层智能体（系统2）通过在交互环境中进行离线到在线的强化学习（RL）来执行原子动作。这种分离实现了稳定的长期控制，缓解了目标漂移，并支持高效的适应。在多样化的交互环境中，Multi²

    arXiv:2606.03698v3 Announce Type: replace  Abstract: A central goal of large language model (LLM) research is to build agentic systems that can plan, act, and adapt through sustained interaction with dynamic environments. While recent LLM-based agents exhibit impressive contextual reasoning, their long-horizon decision-making remains fragile, often suffering from objective drift, where goals and plans drift over extended interactions. We introduce Multi$^2$, a hierarchical multi-agent decision-making framework that explicitly decomposes agent behavior into complementary roles. A high-level agent (System 1) focuses on context-aware sub-goal generation using supervised fine-tuning (SFT), while a low-level agent (System 2) executes atomic actions through offline-to-online reinforcement learning (RL) in interactive environments. This separation enables stable long-horizon control, mitigates objective drift, and allows efficient adaptation. Across diverse interactive environments, Multi$^2$
    
[^342]: 推理模型中的极低比特推理：失效模式与针对性恢复

    Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery

    [https://arxiv.org/abs/2606.02011](https://arxiv.org/abs/2606.02011)

    该研究揭示了2比特量化推理模型存在“路径寻找失效”与“承诺失效”两种截然不同的失效模式，并针对性提出FP16规划与循环救援两种干预方法，将Qwen3-8B在MATH-500上的准确率从17.2%恢复至74.2%。

    

    大型推理模型（LRMs）在生成最终答案之前会产生冗长的推理轨迹，这使得推理成本高昂。量化是降低这一成本的自然方法。然而，激进的压缩会以质上截然不同的方式破坏模型，而不同的破坏方式需要不同的解决方案。我们研究了2比特量化下的完整推理轨迹，发现了两种截然不同的失效模式：路径寻找失效，即模型在无效步骤上循环往复而始终无法得出有效答案；以及承诺失效，即模型在推理中途已经得到正确答案，却继续推理而不停止。我们针对每种失效模式各提出一种针对性干预措施：FP16规划，通过提供高精度的推理大纲使2比特模型保持在正轨上；以及循环救援，通过检测重复行为，要么提交当前答案，要么以全精度重新运行该样例。在Qwen3-8B上，循环救援将MATH-500准确率从17.2%恢复至74.2%，并缩短了平均推理轨迹长度。

    arXiv:2606.02011v2 Announce Type: replace  Abstract: Large Reasoning Models (LRMs) generate long reasoning traces before producing an answer, making inference expensive. Quantization is a natural way to cut this cost. However, aggressive compression breaks models in qualitatively different ways that require different solutions. We study full reasoning traces under 2-bit quantization and find two distinct failure modes: path-finding failure, where the model loops over unproductive steps without ever reaching a valid answer, and commitment failure, where it reaches a correct answer mid-trace but keeps going instead of stopping. We propose one targeted intervention for each - FP16 planning, which provides a high-precision outline that keeps the 2-bit model on track, and loop rescue, which detects repetition and either commits to the current answer or reruns the example at full precision. On Qwen3-8B, loop rescue recovers MATH-500 accuracy from 17.2% to 74.2% and reduces average trace leng
    
[^343]: MidSurfNet：面向薄壁CAD模型中面抽象的学习式面配对方法

    MidSurfNet: Learning Face Pairing for Mid-surface Abstraction of Thin-walled CAD Models

    [https://arxiv.org/abs/2606.01891](https://arxiv.org/abs/2606.01891)

    提出MidSurfNet，通过融合几何流与属性拓扑流双证据的学习式面对评分器和确定性面组构成，实现薄壁CAD模型中面抽象的鲁棒面配对，克服了传统手工阈值方法难以适应多局部壁厚且结果不一致的缺陷。

    

    arXiv:2606.01891v2 公告类型：replace-cross　摘要：中面抽象是薄壁CAD模型有限元分析中的一项重要预处理步骤，而面配对是其核心子问题。现有的面配对方法依赖手工设计的几何准则，当模型具有多个局部壁厚时，这些准则的阈值难以调节；其分组结果依赖于阈值设置和处理顺序，因此同一模型可能产生不一致的结果。我们提出了MidSurfNet，一种基于学习的面配对方法，它将学习得到的面对评分器与确定性的面组构成方式相结合。该评分器通过两条独立学习的证据流来评估每个无序面对：几何流将连续配对准则与条件形状校正相结合；属性拓扑流作用于B-Rep面邻接图。一个以面对为条件的门控机制融合这两条证据流，独立的逐对决策保留对向面支持。

    arXiv:2606.01891v2 Announce Type: replace-cross  Abstract: Mid-surface abstraction is an important preprocessing step for finite element analysis of thin-walled CAD models, and face pairing is its central subproblem. Existing face-pairing methods rely on handcrafted geometric criteria whose thresholds are hard to tune when a model has multiple local wall thicknesses; their groupings depend on threshold settings and processing order, so the same model can yield inconsistent results. We present MidSurfNet, a learning-based face-pairing method that couples a learned face-pair scorer with a deterministic face-group composition. The scorer evaluates every unordered face pair with two separately learned evidence streams: a geometry stream combining continuous pairing criteria with a conditional shape correction, and an attributed-topology stream over the B-Rep face-adjacency graph. A pair-conditioned gate fuses the two streams, and independent per-pair decisions retain opposing-face support 
    
[^344]: 使用约束满足问题的非平衡解进行条件化能量密度计算

    Conditioned energy density computation using unbalanced solutions to constraint satisfaction problems

    [https://arxiv.org/abs/2606.01329](https://arxiv.org/abs/2606.01329)

    本文证明条件化非均匀居里-外斯自旋哈密顿量的自由能计算可归约为非平衡 $2 \to 1$ 范数计算，并提出了一种具有可证明非平衡下界的多项式时间凸优化算法，成功应用于泛素蛋白的构象探索。

    

    我们证明，计算条件化非均匀居里-外斯自旋哈密顿量的配分函数对数（自由能）可以归结为一个非平衡 $2 \to 1$ 范数计算问题，并为此设计了一种基于凸优化的多项式时间算法，该算法对所实现的非平衡度具有可证明的下界。将该框架应用于泛素蛋白时，它以晶体结构为起点，在自由能景观中探索更高能量的主链构象，并将角度偏移集中在柔性区域，同时保持蛋白质的天然二级结构。

    arXiv:2606.01329v2 Announce Type: replace  Abstract: We show that computing the log-partition function (free energy) of conditioned inhomogeneous Curie--Weiss spin Hamiltonians reduces to an unbalanced $2 \to 1$ norm computation, and design a polynomial-time, convex-optimization-based algorithm for it with a provable lower bound on the unbalance achieved. Applied to Ubiquitin, the framework starts from a crystal structure, explores higher-energy backbone conformations across the free-energy landscape, and concentrates angle shifts in flexible regions while preserving the protein's native secondary structure.
    
[^345]: 二手车销售机器人？部分信息条件下LLM作为议价代理的诚实性与轻信性

    Used Car Salesbots? Honesty and Credulity of LLMs as Bargaining Agents under Partial Information

    [https://arxiv.org/abs/2605.31445](https://arxiv.org/abs/2605.31445)

    本研究在模拟议价场景中评估LLM智能体在不同信息条件下的博弈表现、诚实性与轻信性，发现现成LLM显著偏离博弈论均衡，而以利润最大化为目标的优化会提升谈判能力但降低诚实度与信任度。

    

    在这项工作中，我们研究了模拟议价场景中的智能体，其中买方和卖方通过文本渠道进行沟通，并尝试在不同的信息机制（完全信息、信息不对称或相互不确定性）下协商达成互利的交易。我们根据博弈论解来评估它们的性能，并进一步研究它们的诚实性（即披露或隐瞒信息、误导或欺骗对方的倾向）以及轻信性（即信任或不信任对方所提供信息的倾向）。我们研究了采用简单提示框架的零样本LLM智能体以及经过微调的智能体，以探究将智能体优化为最大化财务收益，是否会使它们成为更强的谈判者，但同时也更不诚实、更不轻信。我们发现，现成的LLM均显著偏离博弈论均衡，它们试图“欺骗...

    arXiv:2605.31445v2 Announce Type: replace-cross  Abstract: In this work we study agents in simulated bargaining scenarios, where a buyer and a seller communicate through a text channel and attempt to negotiate mutually beneficial trades, under different information regimes (complete information, information asymmetry or mutual uncertainty). We evaluate their performance w.r.t. game-theoretical solutions and further investigate their honesty (their tendency to disclose or withhold information or to mislead and deceive) as well as their credulity (their tendency to trust or distrust information provided by the other agent). We study zero-shot LLM agents with simple prompting scaffolding as well as fine-tuned agents, in order to investigate whether optimising the agents to maximise financial profits makes them stronger negotiators but also more dishonest and less trusting.   We find that off-the-shelf LLMs all substantially deviate from game-theoretical equilibria, they attempt to "deceiv
    
[^346]: 现代霍普菲尔德网络中的持续学习及其在扩散模型中的应用

    Continual Learning in Modern Hopfield Networks with an Application to Diffusion Models

    [https://arxiv.org/abs/2605.27975](https://arxiv.org/abs/2605.27975)

    该论文提出以现代霍普菲尔德能量的增加来定义“内在遗忘”，证明了位于尖锐孤立盆地中的离群型样本在任务切换后更容易被遗忘，并借助MHN与扩散模型的联系将这一分析框架迁移到生成模型的持续学习中。

    

    生成模型（包括扩散模型）正越来越多地被用作基础模型，并通过顺序微调进行适配，这使得持续学习成为一个至关重要的研究问题。然而，此类生成模型中的持续学习仍缺乏深入理解：任务切换后，所学分布的哪些方面最容易被遗忘？哪些回放样本应该被优先考虑？我们通过现代霍普菲尔德能量来解答这些问题。现代霍普菲尔德网络（MHN）与扩散模型之间近期建立的联系，使得在MHN中的分析可以迁移到扩散模型上。我们引入了“内在遗忘”这一概念，即任务切换后霍普菲尔德能量的增加。在MHN的可解析设定中，我们证明了高能量的、类似离群点的样本比聚簇状样本经历更大的能量增加，这意味着位于尖锐、孤立盆地中的样本更容易被遗忘。我们进一步分析了记忆回放……

    arXiv:2605.27975v3 Announce Type: replace  Abstract: Generative models, including diffusion models, are increasingly used as foundation models and adapted through sequential fine-tuning, making continual learning an essential problem setting. However, continual learning in such generative models remains poorly understood: after a task change, what aspects of the learned distribution are most easily lost, and what replay samples should be prioritized? We address these questions through the modern Hopfield energy. Recent links between modern Hopfield networks (MHNs) and diffusion models allow analyses in MHNs to be transferred to diffusion models. We introduce intrinsic forgetting as an increase in Hopfield energy after the task change. In tractable settings in an MHN, we prove that high-energy, outlier-like samples undergo a larger energy increase than cluster-like samples, implying that samples located in sharp, isolated basins are more forgettable. We further analyze memory replay and
    
[^347]: 在线强化学习中不断演化的鲁棒性—探索权衡

    Evolving Robustness--Exploration Trade-off in Online Reinforcement Learning

    [https://arxiv.org/abs/2605.24345](https://arxiv.org/abs/2605.24345)

    该论文用 α 分位数贝叶斯风险MDP来刻画并利用在线强化学习中随学习进程演化的鲁棒性—探索权衡，并引入贝叶斯后悔与探索的鲁棒性代价（RCE）作为互补的性能评估指标。

    

    arXiv:2605.24345v2 公告类型：替换 摘要：在在线强化学习（RL）中，鲁棒性与探索之间的权衡会随着学习进程不断演化。在学习早期，数据稀缺导致较高的认知不确定性，此时鲁棒性至关重要：在不可靠的模型估计下优化的策略在真实环境中的表现可能很差；与此同时，充分的探索又是学习最优策略所必需的。这就在鲁棒性与探索之间形成了一种内在的、随时间变化的权衡。为了捕捉并利用这种演化，我们使用 α 分位数贝叶斯风险马尔可夫决策过程（BR-MDP）来建模认知不确定性，其中分位数水平 α 控制风险态度，可被调节以实现悲观或乐观的策略评估。随后，我们引入贝叶斯后悔与探索的鲁棒性代价（RCE）作为互补的性能指标：贝叶斯后悔衡量探索与利用的效率，而 RCE 则衡量……

    arXiv:2605.24345v2 Announce Type: replace  Abstract: In online reinforcement learning (RL), the robustness--exploration trade-off evolves over the course of learning. Early on, data scarcity induces high epistemic uncertainty, making robustness crucial: policies optimized under unreliable model estimates can perform poorly in the true environment. At the same time, sufficient exploration is necessary to learn the optimal policy. This creates an intrinsic and time-varying trade-off between robustness and exploration.   To capture and exploit this evolution, we model epistemic uncertainty using the $\alpha$-quantile Bayesian risk Markov decision process (BR-MDP), where the quantile level $\alpha$ controls the risk attitude and can be adjusted to induce pessimistic or optimistic policy evaluation. We then introduce both Bayesian regret and the robustness cost of exploration (RCE) as complementary performance criteria. While Bayesian regret measures the efficiency of exploration and exploi
    
[^348]: 集群规模的GPU效率即时可见性

    Instant GPU Efficiency Visibility at Fleet Scale

    [https://arxiv.org/abs/2605.20799](https://arxiv.org/abs/2605.20799)

    提出了一种基于片上硬件计数器、无需应用插桩且精度无关的GPU效率指标TFU，可在大规模集群上即时评估AI训练效率并发现框架级FLOPs计算错误。

    

    我们提出了张量FLOP利用率（TFU），这是一种面向HPC系统上AI工作负载的硬件级、精度无关的GPU效率指标，由两个片上性能计数器导出：张量流水线活动度和SM时钟频率。TFU无需应用程序插桩，且可跨GPU代际和数值精度使用。我们通过在H100和GB200上跨FP16、TF32、FP8和NVFP4精度的受控GEMM实验，刻画了TFU近似的五个特性——分块量化效应、浮点精度缩放、时钟采样噪声、张量核心时钟域以及非张量计算的低估。经过分块量化校正后，TFU对应用级MFU的预测误差在2个百分点以内。在608个生产训练作业的验证中，TFU与应用级MFU的相关系数达到r = 0.78，并发现了两处框架级的FLOPs计算错误。在大规模GPU集群部署后，TFU检测到了2.5倍的效率差距。

    arXiv:2605.20799v2 Announce Type: replace-cross  Abstract: We present Tensor FLOP Utilization (TFU), a hardware-level, precision-agnostic GPU efficiency metric for AI workloads on HPC systems, derived from two on-chip performance counters: Tensor Pipe Activity and SM clock frequency. TFU requires no application instrumentation and works across GPU generations and numeric precisions. We characterize five properties of TFU approximation -- tile quantization, floating-point precision scaling, clock sampling noise, Tensor Core clock domains, and non-tensor undercounting -- through controlled GEMM experiments on H100 and GB200 across FP16, TF32, FP8, and NVFP4. After tile-quantization correction, TFU predicts application-level MFU to within <=2 percentage points. Against 608 production training jobs, TFU achieves r = 0.78 correlation with application-level MFU and surfaces two framework-level FLOPs miscalculations. Deployed across large-scale GPU fleets, TFU has detected a 2.5x efficiency r
    
[^349]: 基于局部距离的数据欧几里得嵌入

    Euclidean Embedding of Data Using Local Distances

    [https://arxiv.org/abs/2605.19243](https://arxiv.org/abs/2605.19243)

    本文提出一种仅依赖局部距离图、无需先验向量表示的变分方法，通过无坐标形式的欧拉-拉格朗日方程将局部图距离匹配到欧几里得度量，并将非线性方程转化为迭代求解的稀疏线性问题，从而恢复数据全局一致的欧几里得嵌入。

    

    我们研究了在仅给定局部距离图的条件下，恢复数据全局一致欧几里得嵌入的问题，并提出了一种能够最优表示这些距离的方法。该方法仅作用于由成对距离加权的邻域图，不需要数据的任何先验向量表示。嵌入通过求解一个变分问题获得，该问题将图上的局部距离与由嵌入函数的微分所诱导的欧几里得度量相匹配。所得的欧拉-拉格朗日方程以无坐标（coordinate-free）形式导出，使得所有算子都可以仅凭距离图直接计算。尽管这些方程是非线性的，且其非线性项缺乏显式表达式，但研究证明它们可以通过迭代更新的稀疏线性问题加以求解。该方法的主要贡献是： 导出了控制该问题的函数方程……

    arXiv:2605.19243v2 Announce Type: replace-cross  Abstract: We study the problem of recovering a globally consistent Euclidean embedding of data, given only a local distance graph and propose a method that optimally represents these distances. The method operates solely on a neighborhood graph weighted by pairwise distances, without requiring any prior vector representation of the data. The embedding is obtained by solving a variational problem that matches local, on-graph distances to the Euclidean metric, induced by the differentials of the embedding functions. The resulting Euler-Lagrange equations are derived in a coordinate-free form, enabling direct evaluation of all operators from the distance graph alone. Though non-linear and missing an explicit expression for their non-linearity, these equations are shown to be resolved as an iteratively updated sparse linear problem. The main contributions of the proposed approach are (a) the derivation of the functional equations governing t
    
[^350]: MLS-Bench：对AI系统构建更优AI能力的全面而严格的评估

    MLS-Bench: A Holistic and Rigorous Assessment of AI Systems on Building Better AI

    [https://arxiv.org/abs/2605.08678](https://arxiv.org/abs/2605.08678)

    MLS-Bench是一个包含12个领域140个任务的基准，用于评估AI系统能否发明具有通用性和可扩展性的机器学习方法，研究发现当前智能体仍远不能可靠地超越人类设计的方法，且工程式调优比真正的方法发明更容易实现。

    

    现代AI的进步得益于那些具有跨场景通用性且可扩展至更大规模的机器学习方法。随着大型语言模型在推理、编程和工程任务中展现出先进能力，理解它们能否发现这类方法（而不仅仅是应用现有方法）变得日益重要。我们提出了MLS-Bench，一个用于评估AI系统能否发明具有通用性和可扩展性的机器学习方法的基准。MLS-Bench包含12个领域的140个任务，每个任务都要求智能体改进机器学习系统或算法的某个目标组件，并证明该改进能够在受控的设置和规模下泛化。我们发现，当前的智能体在可靠地超越人类设计的方法方面仍相距甚远，且对它们而言，工程式的调优比真正的方法发明更容易。我们进一步研究了测试时扩展、自适应计算分配以及受控……（原文在此处截断）

    arXiv:2605.08678v4 Announce Type: replace  Abstract: Modern AI progress has been driven by ML methods that are generalizable across settings and scalable to larger regimes. As large language models demonstrate advanced capabilities in reasoning, coding, and engineering tasks, it is increasingly important to understand whether they can discover such methods rather than only apply existing ones. We introduce MLS-Bench, a benchmark for evaluating whether AI systems can invent generalizable and scalable ML methods. MLS-Bench contains 140 tasks across 12 domains, each requiring an agent to improve one targeted component of an ML system or algorithm and demonstrate that the improvement generalizes across controlled settings and scales. We find that current agents remain far from reliably surpassing human-designed methods, and that engineering-style tuning is easier for them than genuine method invention. We further study the effects of test-time scaling, adaptive compute allocation, and cont
    
[^351]: HyperEyes：面向并行多模态搜索智能体的双粒度效率感知强化学习

    HyperEyes: Dual-Grained Efficiency-Aware Reinforcement Learning for Parallel Multimodal Search Agents

    [https://arxiv.org/abs/2605.07177](https://arxiv.org/abs/2605.07177)

    HyperEyes提出了一种将视觉定位与检索融合为单一原子动作的并行多模态搜索智能体，通过双粒度效率感知强化学习框架训练模型在一轮内并发派发多个接地查询，实现“搜索得更宽而非更长”，将推理效率作为一等训练目标。

    

    现有的多模态搜索智能体以顺序方式处理目标实体，每个实体发起一次工具调用，当查询自然分解为多个独立的子检索时，会累积冗余的交互轮次。对于这类可分解的查询，我们认为有效的多模态智能体应该“搜索得更宽”而非“搜索得更长”：即在一轮内并发派发多个接地的查询。为此，我们提出了HyperEyes，一个并行多模态搜索智能体，它将视觉定位与检索融合为单一原子动作，并将推理效率作为一等训练目标。在冷启动监督方面，我们开发了一个面向并行的数据合成流水线，涵盖视觉多实体和文本多约束查询，并通过渐进拒绝采样筛选以效率为导向的轨迹。我们的核心贡献是一个双粒度效率感知强化学习框架……（摘要原文在此处截断）

    arXiv:2605.07177v3 Announce Type: replace-cross  Abstract: Existing multimodal search agents process target entities sequentially, issuing one tool call per entity and accumulating redundant interaction rounds whenever a query naturally decomposes into independent sub-retrievals. For such decomposable queries, we argue that effective multimodal agents should search wider rather than longer: dispatching multiple grounded queries concurrently within a round. To this end, we present HyperEyes, a parallel multimodal search agent that fuses visual grounding and retrieval into a single atomic action and treats inference efficiency as a first-class training objective. For cold-start supervision, we develop a Parallel-Amenable Data Synthesis Pipeline covering visual multi-entity and textual multi-constraint queries, and curate efficiency-oriented trajectories via Progressive Rejection Sampling. Our central contribution is a Dual-Grained Efficiency-Aware Reinforcement Learning framework that op
    
[^352]: 理解扩散模型需要重新（再次）思考泛化

    Understanding diffusion models requires rethinking (again) generalization

    [https://arxiv.org/abs/2605.06077](https://arxiv.org/abs/2605.06077)

    这篇立场论文主张，理解扩散模型的泛化需要超越经典统计学习理论与良性过拟合范式的新理论框架，并应将研究重点从“为什么扩散模型不记忆化”转向“模型在记忆化之前实际学到了什么”。

    

    这篇立场论文认为，理解扩散模型中的泛化需要全新的理论框架，既要超越经典的统计学习理论，也要超越为监督学习发展出的良性过拟合范式。与监督学习不同，在扩散模型中，对训练数据的记忆化与对新样本的泛化是不相容的：一个完全记住了训练集的模型生成的是复制品而非新数据。尽管如此，已有若干理论解释试图说明为什么实际的扩散模型仍能泛化，这些解释分别基于容量限制、优化过程中的隐式正则化或架构归纳偏置，但它们之间的相互作用仍不清楚。我们认为，该领域应当从解释扩散模型为什么没有记忆化，转向研究模型在记忆化前阶段究竟学到了什么。

    arXiv:2605.06077v2 Announce Type: replace  Abstract: This position paper argues that understanding generalization in diffusion models requires fundamentally new theoretical frameworks that go beyond both classical statistical learning theory and the benign overfitting paradigm developed for supervised learning. In diffusion models, unlike in supervised learning, memorization of training data and generalization to novel samples are incompatible: a model that has fully memorized its training set generates copies rather than novel data. Several theoretical explanations for why practical diffusion models nevertheless generalize have been proposed, based on capacity limitations, implicit regularization from optimization, or architectural inductive biases, but their interactions remain unclear. We argue that the field should pivot from explaining why the diffusion models do not memorize to investigating what the model actually learns during pre-memorization phase. To highlight our stance, we
    
[^353]: CoMaR：基于保物理对比间隔的特定辐射源识别对标签噪声与定向投毒的防御方法

    CoMaR: Defending Specific Emitter Identification Against Label Noise and Targeted Poisoning via Physics-Preserving Contrastive Margin

    [https://arxiv.org/abs/2605.04721](https://arxiv.org/abs/2605.04721)

    该论文提出CoMaR框架，利用保物理的对比间隔机制，在缺乏干净验证数据且未知标签损坏率的情况下，使特定辐射源识别能够同时抵御非定向标签噪声和定向标签翻转投毒攻击。

    

    特定辐射源识别（SEI）通过从原始基带波形中提取硬件固有的射频指纹来提供物理层认证。大多数现有方法隐含地假设训练集和验证集的标注是准确的。然而，在实际的非合作监测和开放注册场景中，训练与验证标签容易同时受到非定向损坏和定向标签翻转投毒的影响，而防御者既缺乏干净的验证数据，也不知晓标签损坏率的先验信息。在这些约束条件下，现有的鲁棒学习方法与SEI防御手段仍然脆弱：有监督的样本选择会放大确认偏差并牺牲受害类别的可用性；面向视觉领域的对比学习流程无法直接迁移到复数基带波形；而未经校正的邻域投票机制在定向类先验偏移下会崩溃。为了克服这些局限，我们提出了CoMaR，一种……（摘要原文在此处截断）

    arXiv:2605.04721v2 Announce Type: cross  Abstract: Specific Emitter Identification (SEI) provides physical-layer authentication by extracting hardware-intrinsic radio frequency fingerprints from raw baseband waveforms. Most existing approaches implicitly assume accurately annotated training and validation sets. In practical non-cooperative monitoring and open enrollment scenarios, however, training and validation labels are vulnerable to both untargeted corruption and targeted label-flipping poisoning, while the defender lacks clean validation data and prior knowledge of the corruption rate. Existing robust learning and SEI defenses remain vulnerable under these constraints: supervised sample selection amplifies confirmation bias and sacrifices victim availability, vision-oriented contrastive pipelines do not directly transfer to complex baseband waveforms, and uncorrected neighborhood voting collapses under targeted class-prior skew. To overcome these limitations, we propose CoMaR, a 
    
[^354]: 当Transformer后适配器在Qwen3中改善排名但降低补全概率时

    When post-transformer adapters improve rankings but reduce completion probabilities in Qwen3

    [https://arxiv.org/abs/2604.14174](https://arxiv.org/abs/2604.14174)

    该研究发现残差适配器虽能通过降低所有候选答案的概率将指定答案提升至排名首位，但这种排名改善的代价是指定答案自身的补全概率反而下降。

    

    残差适配器可以通过降低每个候选答案的概率来将指定答案推至第一位。我重新审视了一项关于31个涉及政治敏感话题的英语多项选择题的研究，并在其8B结果中识别出两个不同的基线。在相同的五个重建数据划分上，原生输出投影在80个保留集出现中的36个中偏向指定的延续内容，而早期的训练流水线（该流水线对隐藏状态重新归一化并使用输入嵌入进行预测）仅给出5个。我在Qwen3-4B-Base、8B-Base和14B-Base上使用每个模型自己的输出投影进行了新的比较，并在五个项目划分和五个主题不相交划分上对比了门控与线性残差映射。在这60次短训练中，12个聚合比较中仅有1个改善了保留集计数。在所有104个被移至第一位的测试出现中，指定的延续内容本身的概率反而下降了。最佳的竞争方案……（截断）

    arXiv:2604.14174v3 Announce Type: replace  Abstract: A residual adapter can move a designated answer into first place by reducing the probability of every candidate. I revisit a study of 31 English multiple-choice items about politically sensitive topics and identify two different baselines in its 8B results. On the same five reconstructed splits, the native output projection favors the designated continuation in 36 of 80 held-out appearances. The earlier training pipeline, which renormalized the hidden states and used the input embeddings for prediction, gives five. I run a new comparison using each model's own output projection on Qwen3-4B-Base, 8B-Base and 14B-Base. I compare gated and linear residual maps on five item splits and five topic-disjoint splits. Across these 60 short fits, only one of twelve aggregate comparisons improves the held-out count. In all 104 test appearances that move into first place, the designated continuation itself loses probability. The best competing sc
    
[^355]: 超越相关性：LLM时代以效用为中心的检索

    Beyond Relevance: Utility-Centric Retrieval in the LLM Era

    [https://arxiv.org/abs/2604.08920](https://arxiv.org/abs/2604.08920)

    本文提出，随着RAG范式的兴起，检索系统的评估与优化目标应从传统的主题相关性转向“以LLM为中心的效用”，即以检索信息对大语言模型生成、推理、验证与行动质量的实际提升作为衡量标准。

    

    信息检索系统传统上优化的是主题相关性，即检索到的文档与查询的匹配程度。然而，相关性只是对更深层目标——效用（utility）的一种近似，即检索到的信息是否真正有助于完成用户的底层任务。检索增强生成（RAG）的兴起从根本上改变了这一范式：检索到的文档不再由用户直接消费，而是作为大语言模型（LLM）生成答案的证据来源。因此，检索效果必须依据其对生成质量的贡献来评估，而不能仅依靠基于相关性的排序指标。本教程认为，检索目标正在从以相关性为中心的优化，演变为以LLM为中心的效用——即检索到的信息能在多大程度上改善目标LLM的生成、推理、验证或行动质量。

    arXiv:2604.08920v2 Announce Type: replace-cross  Abstract: Information retrieval systems have traditionally optimized for topical relevance, the degree to which retrieved documents match a query. However, relevance only approximates a deeper goal: utility, namely, whether retrieved information helps accomplish a user's underlying task. The emergence of retrieval-augmented generation (RAG) fundamentally changes this paradigm. Retrieved documents are no longer consumed directly by users but instead serve as evidence for large language models (LLMs) that produce answers. As a result, retrieval effectiveness must be evaluated by its contribution to generation quality rather than by relevance-based ranking metrics alone. This tutorial argues that retrieval objectives are evolving from relevance-centric optimization toward LLM-centric utility. We define LLM-centric utility as the extent to which retrieved information improves a target LLM's generation, reasoning, verification, or action qual
    
[^356]: 基于欧拉特征曲面的小直径竖直管道中段塞流、搅动流与环状流的无监督拓扑表征

    Unsupervised Topological Characterization of Slug, Churn and Annular Flow in Small-Diameter Vertical Pipes Using Euler Characteristic Surfaces

    [https://arxiv.org/abs/2604.06167](https://arxiv.org/abs/2604.06167)

    该论文提出用欧拉特征曲面结合无监督多核学习对竖直管道气液流视频进行拓扑表征，无需标签即可按气速对流态试验排序，并发现图像波动性随气速稳步下降、全管暗帧在11.3–13.0 m/s间消失，为搅动流转变提供了新的判据。

    

    竖直气液两相流的流型转变通常由机理模型预测或靠人眼判断，而对于搅动流，两者均未能给出一个确定的判据。我们探究流动视频的无监督拓扑描述能在多大程度上刻画这些转变。该描述即欧拉特征曲面——在每个二值化帧中跨尺度统计连通的暗区和亮区数量——并将其用于无监督多核学习，以按气速对试验进行分组。在2英寸管径、三个测点处开展的37组气水试验中，该方法无需任何标签即可按气速对试验排序。相比之下，气速核只会把任何采样区间近乎均等地分割。视频需逐个单独进行阈值化处理，因为固定阈值会将不均匀的亮度转化为虚假的划分。变化最明显的是图像的波动性，它在每个测点都随气速稳步下降；几乎整个管道呈暗色的帧在11.3至13.0 m/s之间消失。

    arXiv:2604.06167v3 Announce Type: replace  Abstract: Regime transitions in vertical gas-liquid flow are predicted by mechanistic models or judged by eye, and for churn neither gives a settled criterion. We ask how much an unsupervised topological description of flow video can establish about them. The description is the Euler characteristic surface, a count of connected dark and bright regions per binarized frame across scales, used in unsupervised multiple kernel learning to group trials along gas velocity. For 37 air-water trials in 2-in. tubing at three stations, it orders them by gas velocity without labels. In contrast, a gas-velocity kernel divides any sampled range into near-equal parts. Videos are thresholded individually, since a fixed threshold turns uneven brightness into spurious divisions. What changes most clearly is the image's fluctuation, which falls steadily with gas velocity at every station, and frames with nearly the whole tube dark cease between 11.3 and 13.0 m/s.
    
[^357]: APPA：面向大语言模型公平联邦RLHF的自适应偏好多元化对齐

    APPA: Adaptive Preference Pluralistic Alignment for Fair Federated RLHF of LLMs

    [https://arxiv.org/abs/2604.04261](https://arxiv.org/abs/2604.04261)

    APPA提出了一种自适应偏好多元化对齐框架，通过根据各群体对齐历史对群体级奖励进行加权聚合，在联邦RLHF中兼顾公平性与平均对齐性能，解决了平均聚合和最小聚合各自的缺陷。

    

    将大语言模型（LLM）与多样化的人类偏好进行对齐需要多元化对齐，即单个模型必须同时尊重多个不同群体的价值观。在联邦式人类反馈强化学习（FedRLHF）中，各群体无需集中化偏好数据即可对齐共享策略，这使得公平的奖励聚合至关重要。平均聚合会系统性地导致表现最差的群体对齐不足，而最小值聚合虽然优先考虑最差群体的表现，却以牺牲平均对齐水平为代价。我们提出了APPA，一个用于服务器端奖励聚合的自适应偏好多元化对齐框架。该框架根据每个群体的对齐历史对其群体级奖励进行加权，并且仅在公平性指标显示各群体受到不均衡对待时才重新加权。APPA被集成到基于近端策略优化（PPO）的FedRLHF流水线中，并在GLOBALQA和OQA数据集上跨三个模型系列进行了评估。

    arXiv:2604.04261v2 Announce Type: replace-cross  Abstract: Aligning Large Language Models (LLMs) with diverse human preferences requires pluralistic alignment, where a single model must respect the values of multiple distinct groups simultaneously. In Federated Reinforcement Learning from Human Feedback (FedRLHF), these groups align a shared policy without centralizing preference data, which makes fair reward aggregation essential. Average aggregation systematically under-aligns worst-performing groups, while min aggregation prioritizes worst-group performance at the cost of average alignment. We propose APPA, an Adaptive Preference Pluralistic Alignment framework for server-side reward aggregation. It weights group-level rewards by each group's alignment history and reweights only when a fairness metric shows that groups are unevenly served. Integrated into a Proximal Policy Optimization (PPO)-based FedRLHF pipeline, APPA is evaluated on GLOBALQA and OQA across three model families up
    
[^358]: 学习最优搜索策略

    Learning Optimal Search Strategies

    [https://arxiv.org/abs/2603.02356](https://arxiv.org/abs/2603.02356)

    该论文提出通过估计积分跳跃强度来学习最优阈值停止规则的算法，在停车搜索问题中实现了对数级遗憾增长，并通过遗憾下界证明了该方法在增长速率上是最优的。

    

    我们在停车问题这一实例中探讨了如何学习最优搜索策略的问题，其中停车机会按照一个未知的非齐次泊松过程到达。最优策略是一种阈值类型的停止规则，由一个无差异位置来刻画。我们提出了一种算法，通过估计积分跳跃强度（而非强度函数本身）来学习该阈值。我们证明了该算法在广泛的一类环境中均匀地实现对数级的遗憾增长。此外，我们证明了对数级的极小极大遗憾下界，从而确立了所提方法在增长速率上的最优性。

    arXiv:2603.02356v2 Announce Type: replace  Abstract: We explore the question of how to learn an optimal search strategy within the example of a parking problem where parking opportunities arrive according to an unknown inhomogeneous Poisson process. The optimal policy is a threshold-type stopping rule characterized by an indifference position. We propose an algorithm that learns this threshold by estimating the integrated jump intensity rather than the intensity function itself. We show that our algorithm achieves a logarithmic regret growth, uniformly over a broad class of environments. Moreover, we prove a logarithmic minimax regret lower bound, establishing the growth optimality of the proposed approach.
    
[^359]: KL正则化多臂老虎机的近最优后悔界

    Near-Optimal Regret for KL-Regularized Multi-Armed Bandits

    [https://arxiv.org/abs/2603.02155](https://arxiv.org/abs/2603.02155)

    该论文通过新颖的分层论证对KL-UCB算法进行精细分析，首次给出了对臂数 $K$ 呈线性依赖的高概率后悔上界 $\tilde{O}(\eta K\log^2T)$，并以首个非常数下界 $\Omega(\eta K\log T)$ 证明了其近紧性。

    

    近年来的研究表明，带有KL正则化目标的强化学习能够获得更快的收敛速度或对数级后悔，这与未正则化设定下经典的 $\sqrt{T}$ 型后悔形成鲜明对比。然而，即使是针对多臂老虎机（MAB）这一特殊情形，关于KL正则化目标的在线学习的统计效率仍然远未被完全刻画。我们通过对KL-UCB算法进行精细分析，并采用一种新颖的分层论证方法，解决了多臂老虎机中的这一问题，得到了 $\tilde{O}(\eta K\log^2T)$ 的上界：这是首个对臂数 $K$ 呈线性依赖的高概率后悔界。其中，$T$ 表示时间范围，$K$ 表示臂数，$\eta^{-1}$ 表示正则化强度，$\tilde{O}$ 隐藏了除涉及 $\log T$ 之外的所有对数因子。我们分析的近紧性由首个非常数下界 $\Omega(\eta K \log T)$ 所证实……

    arXiv:2603.02155v2 Announce Type: replace  Abstract: Recent studies have shown that reinforcement learning with KL-regularized objectives can enjoy faster rates of convergence or logarithmic regret, in contrast to the classical $\sqrt{T}$-type regret in the unregularized setting. However, the statistical efficiency of online learning with respect to KL-regularized objectives remains far from completely characterized, even when specialized to multi-armed bandits (MABs). We address this problem for MABs via a sharp analysis of KL-UCB using a novel peeling argument, which yields a $\tilde{O}(\eta K\log^2T)$ upper bound: the first high-probability regret bound with linear dependence on $K$. Here, $T$ is the time horizon, $K$ is the number of arms, $\eta^{-1}$ is the regularization intensity, and $\tilde{O}$ hides all logarithmic factors except those involving $\log T$. The near-tightness of our analysis is certified by the first non-constant lower bound $\Omega(\eta K \log T)$, which follo
    
[^360]: 超越SGD、无需SVD：具有Kronecker结构预条件子的近端子空间迭代LoRA

    Beyond SGD, Without SVD: Proximal Subspace Iteration LoRA with Kronecker-Structured Preconditioning

    [https://arxiv.org/abs/2602.16456](https://arxiv.org/abs/2602.16456)

    该论文提出无需SVD的F-PSILoRA优化器，通过基于交替最小二乘的近端子空间迭代方法（LoRSum）与Kronecker结构预条件子，使LoRA因子优化对齐全权重步的最佳秩-r投影，并证明了热启动ALS在温和条件下收敛到截断SVD投影。

    

    低秩适应（LoRA）通过对冻结权重进行低秩更新来微调大模型，但直接优化其因子并不能严格遵循全权重更新步的最佳秩-$r$投影。我们基于LoRSum（arXiv:2509.19977）——一个无需SVD的子程序，它将该投影问题转化为近端分解问题，并用交替最小二乘法（ALS）高效求解。我们证明了在温和条件下，热启动的ALS能够收敛到截断SVD投影。LoRSum可将多个现有的预条件LoRA更新作为特例恢复，并对动量等稠密量维持低秩估计。我们进一步通过F-LoRSum将该投影推广到Kronecker结构度量，得到了实用的F-PSILoRA优化器。对于$d_\mathrm{out}\times d_\mathrm{in}$的权重矩阵和秩-$r$的适配器，对角F-PSILoRA仅额外存储$d_\mathrm{in}+d_\mathrm{out}$个持久优化器统计量，而LoRA...

    arXiv:2602.16456v2 Announce Type: replace  Abstract: Low-Rank Adaptation (LoRA) fine-tunes large models through low-rank updates to frozen weights, but optimizing the factors does not directly follow the best rank-$r$ projection of a full-weight step. We build on LoRSum (arXiv:2509.19977), an SVD-free subroutine that casts this projection as a proximal factorized problem and solves it efficiently with alternating least squares (ALS). We show that the warm-started ALS converges to the truncated-SVD projection under mild conditions. LoRSum recovers several existing preconditioned LoRA updates as special cases and maintains low-rank estimates of dense quantities such as momentum. We generalize the projection to Kronecker-structured metrics through F-LoRSum, yielding the practical F-PSILoRA optimizer. For a $d_\mathrm{out}\times d_\mathrm{in}$ weight matrix and a rank-$r$ adapter, diagonal F-PSILoRA stores $d_\mathrm{in}+d_\mathrm{out}$ extra persistent optimizer statistics, and LoRA with 
    
[^361]: 基于经验累积分布函数聚类的LLM智能体系统分析

    Empirical Cumulative Distribution Function Clustering for LLM-based Agent System Analysis

    [https://arxiv.org/abs/2602.16131](https://arxiv.org/abs/2602.16131)

    本文提出了一种基于生成响应与参考答案余弦相似度经验累积分布函数（ECDF）的评估框架，并结合k-medoids聚类算法对ECDF进行聚类，实现了对LLM智能体响应质量的细致评估以及不同智能体配置下响应分布特征的对比分析。

    

    大语言模型（LLM）正越来越多地被用作智能体来解决复杂任务，例如问答（QA）、科学辩论和软件开发。标准的评估流程会将基于LLM的智能体产生的多个响应聚合为单个最终答案（通常通过多数投票实现），并将其与参考答案进行比较。然而，这一过程可能会掩盖原始响应的质量和分布特征。在本文中，我们提出了一种新颖的评估框架，该框架基于生成响应与参考答案之间余弦相似度的经验累积分布函数（ECDF），从而能够超越精确匹配指标，对响应质量进行更细致的评估。为了分析不同智能体配置下的响应分布，我们进一步引入了一种利用ECDF之间距离和k-medoids（k中心点）算法的ECDF聚类方法。我们在问答数据集上进行的实验

    arXiv:2602.16131v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) are increasingly used as agents to solve complex tasks such as question answering (QA), scientific debate, and software development. A standard evaluation procedure aggregates multiple responses from LLM-based agents into a single final answer, often via majority voting, and compares it against reference answers. However, this process can obscure the quality and distributional characteristics of the original responses. In this paper, we propose a novel evaluation framework based on the empirical cumulative distribution function (ECDF) of cosine similarities between generated responses and reference answers. This enables a more nuanced assessment of response quality beyond exact match metrics. To analyze the response distributions across different agent configurations, we further introduce a clustering method for ECDFs using their distances and the $k$-medoids algorithm. Our experiments on QA dataset
    
[^362]: 群胚同调的泛系数定理与Mayer-Vietoris序列

    Universal Coefficients and Mayer-Vietoris Sequence for Groupoid Homology

    [https://arxiv.org/abs/2602.08998](https://arxiv.org/abs/2602.08998)

    本文基于神经的紧支撑Moore复形为ample群胚建立了带系数的同调理论，证明了自然的泛系数短正合列，在链层面刻画了Matui型长正合列的相对项，并证明该同调在Kakutani等价下不变。

    

    我们通过群胚神经的紧支撑Moore复形来研究ample群胚的同调。设 $A$ 为一个Hausdorff拓扑阿贝尔群。对于 $n\ge 0$，令 $C_n(\mathcal G;A) := C_c(\mathcal G_n,A)$；对于 $n\ge 1$，定义 $\partial_n^A=\sum_{i=0}^n(-1)^i(d_i)_*$。由此定义了 $H_n(\mathcal G;A)$。该理论对于连续étale同态具有函子性，并且与标准约化相容，包括限制到饱和的既开又闭子集的情形。在ample情形下，该同调在Kakutani等价下保持不变。对于离散的 $A$，我们重新证明了Matui型长正合列，在链层面刻画了其中的相对项，并证明了一个自然的泛系数短正合列 $$0\to H_n(\mathcal G)\otimes_{\mathbb Z}A\xrightarrow{\ \iota_n^{\mathcal G}\ }H_n(\mathcal G;A)\xrightarrow{\ \kappa_n^{\mathcal G}\ }\operatorname{Tor}_1^{\mathbb Z}\bigl(H_{n-1}(\mathcal G),A\bigr)\to 0.$$ 关键的输入是链层面的同构

    arXiv:2602.08998v5 Announce Type: replace-cross  Abstract: We study homology of ample groupoids via the compactly supported Moore complex of the nerve. Let $A$ be a Hausdorff topological abelian group. For $n\ge 0$ set $C_n(\mathcal G;A) := C_c(\mathcal G_n,A)$ and for $n\ge 1$ define $\partial_n^A=\sum_{i=0}^n(-1)^i(d_i)_*$. This defines $H_n(\mathcal G;A)$. The theory is functorial for continuous \'etale homomorphisms. It is compatible with standard reductions, including restriction to saturated clopen subsets. In the ample setting it is invariant under Kakutani equivalence. For discrete $A$ we reprove Matui type long exact sequences, identify their relative terms at chain level, and prove a natural universal coefficient short exact sequence $$0\to H_n(\mathcal G)\otimes_{\mathbb Z}A\xrightarrow{\ \iota_n^{\mathcal G}\ }H_n(\mathcal G;A)\xrightarrow{\ \kappa_n^{\mathcal G}\ }\operatorname{Tor}_1^{\mathbb Z}\bigl(H_{n-1}(\mathcal G),A\bigr)\to 0.$$ The key input is the chain level iso
    
[^363]: 置信流形：大语言模型表示中正确性的几何结构

    The Confidence Manifold: The Geometry of Correctness in LLM Representations

    [https://arxiv.org/abs/2602.08159](https://arxiv.org/abs/2602.08159)

    本文发现大语言模型内部表示中“正确性”信号具有极简的几何结构——仅需2-8维子空间中的两个类别质心即可实现真伪检测，25个样本就能恢复90%的检测性能，且通过激活引导可因果地将幻觉率改变多达10个百分点。

    

    当一个语言模型断言“澳大利亚的首都是悉尼”时，它知道这是错的吗？模型会像陈述事实一样流利地陈述错误观念，因此输出的不确定性无法回答这个问题。已知与真值相关的信号存在于残差流中，但其几何结构尚未被刻画：有多少个维度承载该信号、检测器可以有多简单，以及该信号是否可迁移。我们在11个模型（124M-14B）的teacher-forced答案上刻画了这种几何结构，并通过激活引导、概念擦除和分布式对齐搜索对其进行因果性测试。我们发现该结构非常简单：位于2-8维子空间中的两个类别质心即可匹配训练好的线性探针，且在GPT-2上仅需25个标注样本就能恢复全数据AUC的90%。在六个模型上，激活引导可将幻觉率改变多达10个百分点，而概念擦除会使检测性能降至随机水平。分布式对齐搜索作为唯一能界定（原文在此处截断）。

    arXiv:2602.08159v3 Announce Type: replace-cross  Abstract: When a language model asserts that "the capital of Australia is Sydney," does it know this is wrong? Models assert misconceptions as fluently as facts, so output uncertainty cannot answer the question. Truth-related signals are known to exist in the residual stream, but their geometry remains uncharacterized: how many dimensions carry the signal, how simple a detector can be, and whether it transfers. We characterize this geometry on teacher-forced answers in 11 models (124M-14B) and test it causally with activation steering, concept erasure, and distributed alignment search. We find the structure to be simple. Two class centroids in a 2-8 dimensional subspace match a trained linear probe, and on GPT-2, 25 labeled examples recover 90% of full-data AUC. Steering shifts hallucination rates by up to 10 percentage points on six models, and erasure drops detection to chance. Distributed alignment search, the only method that bounds 
    
[^364]: CoGenCast：一种面向时间序列预测的耦合自回归-流生成框架

    CoGenCast: A Coupled Autoregressive-Flow Generative Framework for Time Series Forecasting

    [https://arxiv.org/abs/2602.03564](https://arxiv.org/abs/2602.03564)

    该论文提出CoGenCast混合生成框架，通过仅修改注意力拓扑将预训练仅解码器大语言模型重构为编码器-解码器骨干，并耦合流匹配机制建模时间动态，从而在时间序列预测中同时实现语义理解与随机建模。

    

    时间序列预测可以被视为一个生成问题，它既需要对上下文条件的语义理解，也需要对连续时间动态的随机建模。现有方法通常依赖于自回归大语言模型（LLM）进行语义上下文建模，或依赖于扩散类模型进行连续概率生成。然而，任何一种方法单独都无法同时充分地对这两个方面进行建模。在这项工作中，我们提出了CoGenCast，一种将预训练大语言模型与流匹配机制相耦合的混合生成框架，用于有效的时间序列预测。具体而言，我们仅通过修改注意力拓扑结构，将预训练的仅解码器大语言模型重新配置为原生的预测编码器-解码器骨干网络，从而实现双向上下文编码和因果表示生成。在此基础上，进一步集成流匹配机制来建模时间演化，捕捉……（原文摘要此处截断）

    arXiv:2602.03564v3 Announce Type: replace  Abstract: Time series forecasting can be viewed as a generative problem that requires both semantic understanding over contextual conditions and stochastic modeling of continuous temporal dynamics. Existing approaches typically rely on either autoregressive large language models (LLMs) for semantic context modeling or diffusion-like models for continuous probabilistic generation. However, neither method alone can adequately model both aspects simultaneously. In this work, we propose CoGenCast, a hybrid generative framework that couples pre-trained LLMs with flow-matching mechanism for effective time series forecasting. Specifically, we reconfigure pre-trained decoder-only LLMs into a native forecasting encoder-decoder backbone by modifying only the attention topology, enabling bidirectional context encoding and causal representation generation. Building on this, a flow-matching mechanism is further integrated to model temporal evolution, captu
    
[^365]: 核量子效应作为去噪：路径积分的生成式吉布斯方法

    Nuclear Quantum Effects as Denoising: Generative Gibbs for Path Integrals

    [https://arxiv.org/abs/2601.20228](https://arxiv.org/abs/2601.20228)

    该论文揭示路径积分中环聚合物珠子的条件分布本质上是高斯去噪后验，可仅凭经典模拟学习，进而用生成式吉布斯更新高效采样核量子效应，在保持PIMD精度（1%以内）的同时将水体系的采样速度提升14倍。

    

    路径积分分子动力学（PIMD）能够捕捉核量子效应，但计算代价高昂。我们证明，给定相邻两个珠子时，每个环聚合物珠子的分布是一个高斯去噪后验：其先验为高温下的经典玻尔兹曼分布，噪声由自由粒子的量子扩展所设定。因此，该分布可以仅从经典模拟中学习得到，并通过吉布斯更新来采样完整的环聚合物，这一策略适用于任何马尔可夫路径，包括跃迁路径。由于该条件分布仅依赖于虚时间间隔，只需改变珠子数量，同一个模型即可在不同温度之间迁移。对于Zundel离子和水体系，我们的方法在1%误差范围内复现了PIMD的结构和动能，且对水的采样速度快14倍（若计入训练时间则为3倍）。

    arXiv:2601.20228v2 Announce Type: replace-cross  Abstract: Path integral molecular dynamics (PIMD) captures nuclear quantum effects but is expensive. We show that the distribution of each ring-polymer bead given its two neighbors is a Gaussian denoising posterior with a classical Boltzmann prior at elevated temperature and noise set by the free-particle quantum spread. It can thus be learned from classical simulations alone and used to sample the full ring polymer by Gibbs updates, a strategy that applies to any Markov path, including transition paths. Because the conditional depends only on the imaginary-time interval, one model transfers across temperatures by changing the bead number. For the Zundel ion and water, we match PIMD structure and kinetic energy within 1% and sample water 14$\times$ faster (3$\times$ with training).
    
[^366]: 预训练领域在决定差分隐私医学图像分析的隐私-效用权衡时比训练目标更为重要

    The pretraining domain outweighs the training objective in setting the privacy-utility trade-off of differentially private medical image analysis

    [https://arxiv.org/abs/2601.19618](https://arxiv.org/abs/2601.19618)

    在差分隐私医学图像分析中，预训练数据领域（胸片还是自然图像）比预训练目标对隐私-效用权衡的影响更大，其中在胸片上进行监督预训练能取得最佳效果，在最严格隐私预算下AUC领先自然图像预训练15.3%。

    

    差分隐私限制了每张训练图像对医学成像模型的影响程度，但会降低其诊断准确性。预训练权重可以减少这种损失。然而，目前尚不清楚预训练目标还是预训练领域能更大程度地提高准确性。在本研究中，我们从五个不同的起点出发，使用来自五个数据集的591,884张胸片，在差分隐私条件下训练胸片分类器。结果表明，在25种数据集与隐私设置的组合中，有24种组合下，在胸片上进行监督预训练的表现排名第一。以受试者工作特征曲线下面积（AUC）衡量，与在自然图像上进行监督预训练相比，其领先优势在无隐私保护时为2.6%，在最严格的隐私预算下为15.3%。从该起点出发，改变预训练领域比改变预训练目标对该指标的改善效果高出2.2至3.7倍。在胸片上进行隐私保护的预训练会使该指标在隐私保护下降低约5%，但仍优于其他三个起点。

    arXiv:2601.19618v3 Announce Type: replace-cross  Abstract: Differential privacy limits how much each training image can influence a medical imaging model but lowers its diagnostic accuracy. Pretrained weights reduce this loss. It is unknown whether the pretraining objective or domain improves accuracy more. Here we train chest radiograph classifiers under differential privacy from five starting points on 591,884 radiographs from five datasets. We show that supervised pretraining on chest radiographs ranks first in 24 of 25 combinations of dataset and privacy setting. Measured by the area under the receiver operating characteristic curve, its lead over supervised pretraining on natural images is 2.6% without privacy and 15.3% at the strictest budget. From that starting point, changing the domain improves this area 2.2 to 3.7 times more than changing the objective. Private pretraining on chest radiographs lowers this area by about 5% under privacy but outperforms the three starting point
    
[^367]: 先验失配下即插即用近端梯度下降的新收敛性分析

    A New Convergence Analysis of Plug-and-Play Proximal Gradient Descent Under Prior Mismatch

    [https://arxiv.org/abs/2601.09831](https://arxiv.org/abs/2601.09831)

    该论文首次证明了先验失配条件下即插即用近端梯度下降的收敛性，去除了多个严格且无法验证的假设，并证明等变PnP可降低误差方差并收紧收敛界。

    

    在本工作中，我们为即插即用近端梯度下降（PnP-PGD）在先验失配情况下提供了新的收敛理论，其中去噪器在与当前推断任务不同的数据分布上进行训练。据我们所知，这是首个在先验失配条件下对PnP-PGD的收敛性证明。与现有的PnP算法理论结果相比，我们的新结果去除了若干限制性强且无法验证的假设。此外，我们在先验失配设定下推导了等变即插即用（EPnP）的收敛理论，证明EPnP能够降低误差方差并明确地收紧收敛界。

    arXiv:2601.09831v3 Announce Type: replace  Abstract: In this work, we provide a new convergence theory for plug-and-play proximal gradient descent (PnP-PGD) under prior mismatch where the denoiser is trained on a different data distribution to the inference task at hand. To the best of our knowledge, this is the first convergence proof of PnP-PGD under prior mismatch. Compared with the existing theoretical results for PnP algorithms, our new results removed the need for several restrictive and unverifiable assumptions. Moreover, we derive the convergence theory for equivariant PnP (EPnP) under the prior mismatch setting, proving that EPnP reduces error variance and explicitly tightens the convergence bound.
    
[^368]: 量子行走与欠阻尼朗之万动力学之间学习关系的研究

    Learning Relationship between Quantum Walks and Underdamped Langevin Dynamics

    [https://arxiv.org/abs/2601.01589](https://arxiv.org/abs/2601.01589)

    本文从Le Cam亏缺距离的角度揭示了带硬币量子行走与欠阻尼朗之万动力学之间的学习关系，将量子搜索算法的二次加速与经典梯度加速采样算法统一联系起来。

    

    快速计算算法一直有着持续的需求，其发展受到量子加速和经典加速等进展的推动。本文旨在研究基于量子行走的量子计算搜索算法，以及基于朗之万动力学的经典计算采样算法。在量子方面，基于量子行走的搜索算法能够比其经典对应算法实现二次加速。在经典方面，大量研究聚焦于梯度加速，其中由欠阻尼朗之万动力学导出的梯度调整算法比传统朗之万算法提供了二次加速。由于搜索算法和采样算法都是为解决学习任务而设计的，我们研究了带硬币量子行走与欠阻尼朗之万动力学之间的学习关系。具体而言，我们证明，就Le Cam亏缺距离而言，一个q……（原文摘要在此处截断）

    arXiv:2601.01589v2 Announce Type: replace-cross  Abstract: Fast computational algorithms are in constant demand, and their development has been driven by advances such as quantum speedup and classical acceleration. This paper intends to study search algorithms based on quantum walks in quantum computation and sampling algorithms based on Langevin dynamics in classical computation. On the quantum side, quantum walk-based search algorithms can achieve quadratic speedups over their classical counterparts. On the classical side, considerable research has focused on gradient acceleration, with gradient-adjusted algorithms derived from underdamped Langevin dynamics providing quadratic acceleration over conventional Langevin algorithms. Because both search and sampling algorithms are designed to address learning tasks, we investigate learning relationship between coined quantum walks and underdamped Langevin dynamics. Specifically, we show that, in terms of the Le Cam deficiency distance, a q
    
[^369]: 视觉语言模型在物理动力学与意图推理方面落后于人类表现

    Vision-language models lag human performance on physical dynamics and intent reasoning

    [https://arxiv.org/abs/2601.01547](https://arxiv.org/abs/2601.01547)

    该论文提出“目的性空间智能”（TSI）概念，并基于11,328个真实世界视频构建了EscherVerse大规模基准与指令微调数据集，揭示当前最先进的视觉语言模型在整合物理动力学与人类意图进行空间推理方面仍显著落后于人类。

    

    空间智能是具身认知的核心，然而当代AI系统仍然难以在开放世界的人类环境中对物理交互进行推理。尽管在受控基准测试中表现强劲，视觉语言模型往往无法联合建模物理动力学、参考系以及驱动空间变化的潜在人类意图。我们提出了目的性空间智能，它捕捉了空间推理的一个重要方面：整合物理动力学与行动目标来推理行动及其空间后果。为了评估TSI，我们提出了EscherVerse，一个基于11,328个真实世界视频构建的大规模开放世界资源，包括一个包含8,000个样本的基准测试集和一个包含35,963个样本的指令微调集。通过对27个最先进的视觉语言模型的评估，以及对来自11名标注者的首次人类响应的独立分析，我们发现了一种持续存在……

    arXiv:2601.01547v3 Announce Type: replace-cross  Abstract: Spatial intelligence is central to embodied cognition, yet contemporary AI systems still struggle to reason about physical interactions in open-world human environments. Despite strong performance on controlled benchmarks, vision-language models often fail to jointly model physical dynamics, reference frames, and the latent human intentions that drive spatial change. We introduce Teleo-Spatial Intelligence (TSI), which captures an important aspect of spatial reasoning: integrating physical dynamics and action goals to reason about actions and their spatial consequences. To evaluate TSI, we present EscherVerse, a large-scale open-world resource built from 11,328 real-world videos, including an 8,000-example benchmark and a 35,963-example instruction-tuning set. Across 27 state-of-the-art vision-language models and an independent analysis of first-pass human responses from 11 annotators, we identify a persistent teleo-spatial rea
    
[^370]: 将ReLU与softplus神经网络视为零和轮流博弈

    Relu and softplus neural nets as zero-sum turn-based games

    [https://arxiv.org/abs/2512.20582](https://arxiv.org/abs/2512.20582)

    该论文的核心创新是将ReLU与softplus神经网络的求值过程解释为零和轮流停时博弈的值，由此推导出网络输出的离散Feynman-Kac型路径积分公式，并利用博弈论框架实现输出界的估计和基于策略证书的鲁棒性验证。

    

    我们证明，ReLU神经网络的输出可以被解释为一个零和、轮流进行的停时博弈的值，我们将该博弈称为“ReLU网络博弈”。该博弈沿与网络相反的方向运行，网络的输入充当博弈的终止奖励。事实上，评估网络等同于运行博弈值的Shapley-Bellman反向递归。利用博弈值作为关于由转移概率和一对最优策略所诱导的路径测度的期望总收益的表达式，我们为网络输出推导出一个离散的Feynman-Kac型路径积分公式。这种博弈论表示可被用于：借助Shapley算子的单调性，从输入的界推导输出的界；以及以策略作为证书来验证网络的鲁棒性。此外，训练神经网络则变成一个……（原文摘要在此处截断）

    arXiv:2512.20582v2 Announce Type: replace  Abstract: We show that the output of a ReLU neural network can be interpreted as the value of a zero-sum, turn-based, stopping game, which we call the ReLU net game. The game runs in the direction opposite to that of the network, and the input of the network serves as the terminal reward of the game. In fact, evaluating the network is the same as running the Shapley-Bellman backward recursion for the value of the game. Using the expression of the value of the game as an expected total payoff with respect to the path measure induced by the transition probabilities and a pair of optimal policies, we derive a discrete Feynman-Kac-type path-integral formula for the network output. This game-theoretic representation can be used to derive bounds on the output from bounds on the input, leveraging the monotonicity of Shapley operators, and to verify robustness properties using policies as certificates. Moreover, training the neural network becomes an 
    
[^371]: 学习提取上下文以实现上下文感知的大语言模型推理

    Learning to Extract Context for Context-Aware LLM Inference

    [https://arxiv.org/abs/2512.11986](https://arxiv.org/abs/2512.11986)

    该论文提出了一种自编码器式的上下文生成器框架，能够显式推理并语言化用户提示背后隐藏的上下文信息，以此引导大语言模型生成更安全、更恰当的响应，同时减少有害输出和不必要的拒绝。

    

    用户向大语言模型（LLM）提出的提示词往往含糊不清或表述不完整，其中包含受用户意图塑造的微妙上下文线索。风险因素也会强烈影响对这些用户提示构成恰当响应的内容。误解意图或风险可能导致不安全的输出，而过于谨慎的解释则可能导致对良性请求的不必要拒绝。我们提出了一个框架，用于对隐藏在用户提示背后的上下文信息进行显式推理。具体而言，我们以类似自编码器的方式设计了一个上下文生成器，训练它将基于提示所包含的可能上下文信号进行语言化表述，并利用这些信号来引导响应生成。这种方法对于安全任务尤为重要，因为在安全任务中，含糊不清的请求可能绕过安全防护，而良性但令人困惑的请求可能触发不必要的拒绝。实验表明，我们的方法平均减少了有害响应……

    arXiv:2512.11986v2 Announce Type: replace  Abstract: User prompts to large language models (LLMs) are often ambiguous or under-specified and contain subtle contextual cues shaped by user intentions. Risk factors also strongly influence what constitutes an appropriate response to those user prompts. Misinterpreting intent or risks may lead to unsafe outputs, while overly cautious interpretations can result in unnecessary refusal of benign requests. We propose a framework to explicitly reason about contextual information hidden behind the user prompt. Specifically, a context generator, designed in an autoencoder-like fashion, is trained to verbalize possible contextual signals grounded in the prompt and use them to guide response generation. This approach is particularly important for safety tasks, where ambiguous requests may bypass safeguards, while benign but confusing requests can trigger unnecessary refusals. Experiments show that our method reduces harmful responses by an average o
    
[^372]: GatedFWA：基于门控联想记忆的线性Flash窗口注意力机制

    GatedFWA: Linear Flash Windowed Attention with Gated Associative Memory

    [https://arxiv.org/abs/2512.07782](https://arxiv.org/abs/2512.07782)

    该论文提出GatedFWA，一种记忆门控的线性Flash窗口注意力机制，通过将非负门控累积为注意力logits上的可学习衰减偏置，在保持滑动窗口注意力线性效率的同时，稳定了记忆更新并使梯度流可控，解决了SWA梯度不稳定和Softmax注意力记忆衰减的问题。

    

    现代自回归模型依赖于注意力机制，然而Transformer中的完整Softmax注意力会随序列长度呈二次方复杂度扩展。滑动窗口注意力（SWA）通过约束注意力模式实现了线性时间的编码/解码，但在联想记忆的视角下，其差分式更新使训练目标实际上无界，且容易产生梯度不稳定。相比之下，Softmax注意力对更新进行归一化，这会逐渐衰减记忆并导致梯度消失。我们提出GatedFWA：一种记忆门控的（Flash-）窗口注意力机制，它在保持SWA效率的同时，稳定记忆更新并使梯度流可控。具体而言，GatedFWA将每个token/头的非负门控累积为一个衰减偏置，并加到注意力logits上，作为记忆递归中的可学习收缩因子。这一设计在保留有用信息与遗忘无关信息之间提供了有原则的平衡（摘要在此处截断）。

    arXiv:2512.07782v3 Announce Type: replace  Abstract: Modern autoregressive models rely on attention, yet full Softmax attention in Transformers scales quadratically with sequence length. Sliding Window Attention (SWA) achieves linear-time encoding/decoding by constraining the attention pattern, but under an Associative Memory interpretation, its difference-style update renders the training objective effectively unbounded and prone to gradient instability. In contrast, Softmax attention normalizes updates, which progressively attenuates memory and leads to gradient vanishing. We propose GatedFWA: a Memory-Gated (Flash-)Windowed Attention mechanism that preserves SWA's efficiency while stabilizing memory updates and making gradient flow controllable. Specifically, GatedFWA accumulates a non-negative per-token/head gate into a decay bias added to the attention logits, acting as a learnable contraction in the memory recurrence. This design provides a principled balance between retaining us
    
[^373]: StableTrack：稳定低频检测下的多目标跟踪

    StableTrack: Stabilizing Multi-Object Tracking on Low-Frequency Detections

    [https://arxiv.org/abs/2511.20418](https://arxiv.org/abs/2511.20418)

    提出StableTrack方法，通过两阶段匹配策略、基于边界框的新距离度量以及将视觉跟踪集成到卡尔曼滤波器中，实现了在低频检测条件下稳定且高质量的多目标跟踪。

    

    多目标跟踪（MOT）是计算机视觉中最具挑战性的任务之一，其关键在于正确检测目标并在帧间对这些检测进行关联。当前的方法主要专注于在视频流的每一帧中跟踪目标，这使得在计算资源受限的条件下运行模型几乎不可能。为了解决这一问题，我们提出了StableTrack，一种能够在低频检测条件下稳定跟踪质量的新方法。我们的方法引入了一种新的两阶段匹配策略，以改善低频检测之间的跨帧关联。我们提出了一种新颖的基于边界框的距离度量来取代传统的马氏距离，使我们能够利用Re-ID模型有效地匹配目标。此外，我们将视觉跟踪集成到卡尔曼滤波器和整体跟踪流程中。我们的方法在（性能上）优于当前最先进的跟踪器（摘要原文在此处截断）。

    arXiv:2511.20418v2 Announce Type: replace-cross  Abstract: Multi-object tracking (MOT) is one of the most challenging tasks in computer vision, where it is important to correctly detect objects and associate these detections across frames. Current approaches mainly focus on tracking objects in each frame of a video stream, making it almost impossible to run the model under conditions of limited computing resources. To address this issue, we propose StableTrack, a novel approach that stabilizes the quality of tracking on low-frequency detections. Our method introduces a new two-stage matching strategy to improve the cross-frame association between low-frequency detections. We propose a novel Bbox-Based Distance instead of the conventional Mahalanobis distance, which allows us to effectively match objects using the Re-ID model. Furthermore, we integrate visual tracking into the Kalman Filter and the overall tracking pipeline. Our method outperforms current state-of-the-art trackers in th
    
[^374]: 大海捞针：真实-合成混合数据中的长尾数据价值评估

    Finding Needles in the Haystack: Long-Tail Data Valuation in Real-Synthetic Mixtures

    [https://arxiv.org/abs/2511.13640](https://arxiv.org/abs/2511.13640)

    该论文针对真实-合成混合数据下大语言模型难以学习长尾稀有概念的问题，提出长尾数据价值评估方法，并揭示了随训练数据增加的三阶段缩放行为。

    

    大型语言模型在常见且被充分表征的概念上已经取得了优异的表现，但它们在真实世界数据中出现频率较低的概念上仍然表现不佳。这一问题反映了现实世界中普遍存在的长尾分布现象，常见于金融欺诈检测、电子商务推荐、科学发现和罕见病诊断等领域，其中稀有概念往往非常重要但难以学习。当LLM的训练语料库混合真实数据和合成数据时，这一问题变得更加复杂，因为生成式模型倾向于重现高概率模式而忽略稀有模式，从而削弱了尾部概念可获得的学习信号。这些效应对理解在真实-合成混合的长尾分布上训练的LLM的行为提出了根本性挑战。在本文中，我们首先发现了随着训练数据增加而出现的三阶段缩放行为：模型

    arXiv:2511.13640v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) have achieved strong performance on common and well-represented concepts, but they still struggle with rare concepts that appear infrequently in real-world data. This issue reflects a common long-tail distribution in the real world, arising in financial fraud detection, e-commerce recommendation, scientific discovery, and rare disease diagnosis, where rare concepts are often important but difficult to learn. This issue becomes more complex when LLM training corpora mix real and synthetic data, because generative models tend to reproduce high-probability patterns and overlook rare patterns, thereby weakening the learning signals available for tail concepts. These effects pose fundamental challenges for understanding the behavior of LLMs trained on long-tail distributions with real-synthetic mixtures. In this paper, we first identify a three-phase scaling behavior as training data increases: the model
    
[^375]: Private-RAG：在保持数据差分隐私的同时用大语言模型回答多个查询

    Private-RAG: Answering Multiple Queries with LLMs while Keeping Your Data Differentially Private

    [https://arxiv.org/abs/2511.07637](https://arxiv.org/abs/2511.07637)

    该论文提出了两种面向多查询场景的差分隐私RAG算法——MURAG与MURAG-ADA，使累积隐私损失仅取决于文档被检索的频率而非查询总数，并通过私有发布查询特定阈值实现更精确的相关文档选择，从而在保护隐私的同时更好地满足真实使用需求。

    

    检索增强生成（RAG）通过在推理时从外部语料库检索文档来增强大语言模型（LLM）的能力。然而，当语料库包含敏感信息时，未受保护的RAG系统存在泄露隐私信息的风险。先前的工作已经为RAG引入了差分隐私（DP）保证，但仅限于单查询设置，无法满足现实使用场景的需求。在本文中，我们研究了更贴近实际的多查询设置，并提出了两种DP-RAG算法。第一种算法MURAG利用个体隐私过滤器，使累积的隐私损失仅取决于每个文档被检索的频率，而非查询的总数。第二种算法MURAG-ADA通过私有化发布查询特定的阈值进一步提升效用，从而实现对相关文档更精确的选取。我们在多个大语言模型和数据集上的实验表明，所提出的方法……

    arXiv:2511.07637v2 Announce Type: replace-cross  Abstract: Retrieval-augmented generation (RAG) enhances large language models (LLMs) by retrieving documents from an external corpus at inference time. When this corpus contains sensitive information, however, unprotected RAG systems are at risk of leaking private information. Prior work has introduced differential privacy (DP) guarantees for RAG, but only in single-query settings, which fall short of realistic usage. In this paper, we study the more practical multi-query setting and propose two DP-RAG algorithms. The first, MURAG, leverages an individual privacy filter so that the accumulated privacy loss only depends on how frequently each document is retrieved rather than the total number of queries. The second, MURAG-ADA, further improves utility by privately releasing query-specific thresholds, enabling more precise selection of relevant documents. Our experiments across multiple LLMs and datasets demonstrate that the proposed metho
    
[^376]: 概率模型的深度神经算子学习

    Deep Neural Operator Learning for Probabilistic Models

    [https://arxiv.org/abs/2511.07235](https://arxiv.org/abs/2511.07235)

    该论文提出了一个适用于概率模型的深度神经算子框架，建立了具有显式网络规模界的通用逼近定理，并证明所学模型无需重新训练即可为新的执行价格生成美式期权的最优停止边界。

    

    我们为一大类概率模型提出了一个深度神经算子框架。在算子在整个欧几里得空间上满足全局Lipschitz条件的情况下——并且针对一大类概率模型——我们为所提出的架构建立了具有显式网络规模界的通用逼近定理。底层随机过程只需满足可积性和一般的尾概率条件。我们在前向-后向随机微分方程（FBSDE）框架内验证了这些假设对欧式和美式期权定价问题均成立，这进而涵盖了一大类由抛物型偏微分方程产生的算子，无论是否带有自由边界。最后，我们给出了一个美式期权组合的数值例子，表明所学习的模型无需重新训练即可为新的执行价格产生最优停止边界。

    arXiv:2511.07235v2 Announce Type: replace  Abstract: We propose a deep neural-operator framework for a general class of probabilistic models. Under global Lipschitz conditions on the operator over the entire Euclidean space-and for a broad class of probabilistic models-we establish a universal approximation theorem with explicit network-size bounds for the proposed architecture. The underlying stochastic processes are required only to satisfy integrability and general tail-probability conditions. We verify these assumptions for both European and American option-pricing problems within the forward-backward SDE (FBSDE) framework, which in turn covers a broad class of operators arising from parabolic PDEs, with or without free boundaries. Finally, we present a numerical example for a basket of American options, demonstrating that the learned model produces optimal stopping boundaries for new strike prices without retraining.
    
[^377]: 基于因子化近似的掩码扩散模型的误差界与最优调度策略

    Error Bounds and Optimal Schedules for Masked Diffusions with Factorized Approximations

    [https://arxiv.org/abs/2510.25544](https://arxiv.org/abs/2510.25544)

    该论文为掩码扩散模型建立了与序列长度无关、仅取决于每步平均生成 token 数的相对熵误差界，并基于数据分布的信息轮廓推导出最优的非恒定调度策略，从而为计算成本与采样精度之间的权衡提供了理论保证。

    

    最近提出的面向离散数据的生成模型，如掩码扩散模型，利用条件独立性近似来降低流行的自回归模型（ARMs）的计算成本，但代价是在采样分布中引入了一定的偏差。我们研究了由此产生的计算与精度之间的权衡，给出了以相对熵衡量的一般性误差界，该误差界仅依赖于每次迭代平均生成的 token 数量，而与数据维度（即序列长度）无关，从而为掩码扩散模型在实践中的成功提供了理论支撑。随后，我们研究了使用非恒定调度规模（即在生成过程中改变未掩码 token 的数量）所带来的收益，并将最优调度确定为数据分布所谓“信息轮廓”的函数，从而能够对调度规模进行有原则的优化。我们直接将这些方法定义为采样算法……

    arXiv:2510.25544v3 Announce Type: replace-cross  Abstract: Recently proposed generative models for discrete data, such as Masked Diffusion Models (MDMs), exploit conditional independence approximations to reduce the computational cost of popular Auto-Regressive Models (ARMs), at the price of some bias in the sampling distribution. We study the resulting computation-vs-accuracy trade-off, providing general error bounds (in relative entropy) that depend only on the average number of tokens generated per iteration and are independent of the data dimensionality (i.e. sequence length), thus supporting the empirical success of MDMs. We then investigate the gain obtained by using non-constant schedule sizes (i.e. varying the number of unmasked tokens during the generation process) and identify the optimal schedule as a function of a so-called information profile of the data distribution, thus allowing for a principled optimization of schedule sizes. We define methods directly as sampling algo
    
[^378]: 一阶段学习推迟中的对抗鲁棒性

    Adversarial Robustness in One-Stage Learning-to-Defer

    [https://arxiv.org/abs/2510.10988](https://arxiv.org/abs/2510.10988)

    本文提出了首个面向一阶段学习推迟（L2D）的对抗鲁棒性框架，通过代价敏感的对抗代理损失与一致性理论保证，在分类和回归任务中有效抵御无目标与有目标对抗攻击并保持干净数据性能。

    

    学习推迟（Learning-to-Defer, L2D）通过将输入路由至预测器或外部专家来实现混合决策。尽管前景广阔，L2D 极易受到对抗性扰动的攻击，这些扰动不仅能够翻转预测结果，还能操纵推迟决策。先前的鲁棒性分析仅关注两阶段设置，而预测器与分配机制联合训练的端到端（一阶段）情形仍是未解问题。我们提出了首个针对一阶段 L2D 的对抗鲁棒性框架，涵盖分类与回归两类任务。我们的方法对攻击进行了形式化，提出了代价敏感的对抗代理损失，并建立了包括 $\mathcal{H}$ 一致性、$(\mathcal{R}, \mathcal{F})$ 一致性和贝叶斯一致性在内的理论保证。在基准数据集上的实验证实，我们的方法在保持干净数据性能的同时，提升了对无目标攻击和有目标攻击的鲁棒性。

    arXiv:2510.10988v5 Announce Type: replace-cross  Abstract: Learning-to-Defer (L2D) enables hybrid decision-making by routing inputs either to a predictor or to external experts. While promising, L2D is highly vulnerable to adversarial perturbations, which can not only flip predictions but also manipulate deferral decisions. Prior robustness analyses focus solely on two-stage settings, leaving open the end-to-end (one-stage) case where predictor and allocation are trained jointly. We introduce the first framework for adversarial robustness in one-stage L2D, covering both classification and regression. Our approach formalizes attacks, proposes cost-sensitive adversarial surrogate losses, and establishes theoretical guarantees including $\mathcal{H}$, $(\mathcal{R }, \mathcal{F})$, and Bayes consistency. Experiments on benchmark datasets confirm that our methods improve robustness against untargeted and targeted attacks while preserving clean performance.
    
[^379]: SoundReactor：帧级流式视频到音频生成

    SoundReactor: Frame-level Streaming Video-to-Audio Generation

    [https://arxiv.org/abs/2510.02110](https://arxiv.org/abs/2510.02110)

    提出了SoundReactor——首个针对帧级流式视频到音频生成任务设计的因果模型基线，能够在不访问未来帧的情况下自回归生成高质量且音画对齐的音频。

    

    视频到音频（V2A）生成已取得快速进展，但大多数现有方法都假设一种离线设置，即可以预先获得完整的视频片段或多帧数据块。这限制了它们在世界模型、渲染器和直播媒体系统等在线视觉流场景中的应用，因为在这些场景中，音频需要随着帧的到来而即时生成。这促使我们引入了帧级流式V2A生成这一新任务，即模型在无法访问未来帧的情况下，从视频流中自回归地生成音频。这一设置极具挑战性，因为从视觉编码到波形输出的整个链路都必须保持因果性，同时还要在严格的每帧延迟预算下维持高音频质量和音视频对齐。为了应对这些挑战，我们提出了SoundReactor，这是首个专门为该任务量身定制的基线模型。我们模型的骨干是一个带扩散头的仅解码器因果Transformer，作用于连续……

    arXiv:2510.02110v2 Announce Type: replace-cross  Abstract: Video-to-Audio (V2A) generation has made rapid progress, but most existing methods assume an offline setting in which full clips or multi-frame chunks are available in advance. This limits their use for online visual streams from world models, renderers, and live media systems, where audio should be produced as frames arrive. This motivates us to introduce the novel task of frame-level streaming V2A generation, where a model autoregressively generates audio from a video stream without access to future frames. This setting is challenging because the entire path from visual encoding to waveform emission must remain causal while maintaining high audio quality and audio-visual alignment under a tight per-frame latency budget. To address these challenges, we propose SoundReactor, the first baseline explicitly tailored for this task. The backbone of our model is a decoder-only causal transformer with a diffusion head over continuous 
    
[^380]: 基于非平衡最优传输的重加权流匹配：实现无标签的长尾分布生成

    Reweighted Flow Matching via Unbalanced Optimal Transport for Label-free Long-tailed Generation

    [https://arxiv.org/abs/2509.25713](https://arxiv.org/abs/2509.25713)

    该论文提出UOT-RFM框架，利用小批量非平衡最优传输构建条件向量场，并通过基于无标签多数类分数的逆向重加权策略，在不依赖类别标签的情况下缓解长尾分布生成中的多数类偏差。

    

    流匹配（Flow Matching）近年来已成为连续时间生成建模的一种强大框架。然而，当应用于长尾分布时，标准流匹配框架容易受到多数类偏差的影响，会过度表示主导模式，从而牺牲了尾部类的保真度和分布准确性。在本工作中，我们提出了非平衡最优传输重加权流匹配（Unbalanced Optimal Transport Reweighted Flow Matching，UOT-RFM），这是一个在类别不平衡（长尾）分布下进行生成建模的新颖框架，且无需任何类别标签信息。我们的方法利用小批量非平衡最优传输（UOT）来构建条件向量场，并通过一种有理论依据的逆向重加权策略来缓解多数类偏差。该重加权依赖于一个无标签的多数类分数，其定义为目标分布与UOT边缘分布之间的密度比。该分数基于几何结构来量化样本的多数类程度（摘要在此处截断）。

    arXiv:2509.25713v2 Announce Type: replace  Abstract: Flow matching has recently emerged as a powerful framework for continuous-time generative modeling. However, when applied to long-tailed distributions, standard flow matching frameworks are susceptible to majority bias, over-representing dominant modes at the expense of tail-class fidelity and distributional accuracy. In this work, we propose Unbalanced Optimal Transport Reweighted Flow Matching (UOT-RFM), a novel framework for generative modeling under class-imbalanced (long-tailed) distributions that operates without any class label information. Our method constructs the conditional vector field using mini-batch Unbalanced Optimal Transport (UOT) and mitigates majority bias through a principled inverse reweighting strategy. The reweighting relies on a label-free majority score, defined as the density ratio between the target distribution and the UOT marginal. This score quantifies the degree of majority based on the geometric struc
    
[^381]: SpiderNets：利用视觉模型从厌恶图像预测人类恐惧

    SpiderNets: Using Vision Models to Predict Human Fear From Aversive Images

    [https://arxiv.org/abs/2509.04889](https://arxiv.org/abs/2509.04889)

    本研究证明通过迁移学习适配的预训练视觉模型（如完全微调的DINOv2）能够在新个体和新图像上准确预测蜘蛛相关图像引发的恐惧反应（MAE低于10分），为规模化计算机暴露疗法提供了可靠的自动化恐惧预测方案。

    

    恐惧症是常见的焦虑障碍，常常影响日常生活。暴露疗法是让患者面对引发恐惧的视觉刺激，是目前最有效的治疗方法。为了扩大基于计算机的暴露疗法的应用规模并使其惠及更多人群，可能需要能够自动预测个体对视觉内容的恐惧反应，从而实现快速的刺激选择和治疗强度的调整。然而，目前尚不清楚此类预测是否可靠，也不知道它们在不同个体和不同刺激之间的泛化能力如何。本研究表明，通过迁移学习进行适配的预训练视觉模型，能够准确预测蜘蛛相关图像在群体层面引发的感知恐惧，即使在面对新的个体和新的图像时依然有效。表现最强的模型配置（DINOv2，完全微调）在0-100的恐惧量表上的平均绝对误差（MAE）低于10个单位。我们还…

    arXiv:2509.04889v3 Announce Type: replace-cross  Abstract: Phobias are common anxiety disorders that often impair daily life. Exposure therapy, which involves confronting patients with fear-provoking visual stimuli, is the most effective treatment. To scale up computer-based exposure therapy and make it accessible to a larger number of people, it may become a requirement to automatically predict the fear response to visual content. This allows for rapid stimulus selection and adjustment of treatment intensity. However, it is not known whether we can rely on such predictions, nor how well they generalize across individuals and stimuli. Here we show that pretrained vision models, adapted via transfer learning, are able to accurately predict group-level perceived fear for spider-related images, even when evaluated on new people and new images. The strongest model configurations (DINOv2, fully fine-tuned) reached a mean absolute error (MAE) below 10 units on the 0-100 fear scale. We also s
    
[^382]: 揭露公平性的幻觉：审计分布式操纵攻击的脆弱性

    Exposing the Illusion of Fairness: Auditing Vulnerabilities to Distributional Manipulation Attacks

    [https://arxiv.org/abs/2507.20708](https://arxiv.org/abs/2507.20708)

    本文揭露了机器学习公平性审计中的安全漏洞，证明恶意被审计方可以通过数学上可行的分布操纵策略，从不合规的原始数据分布中构造出表面符合公平性且看似具有代表性的样本，从而欺骗审计方制造公平假象。

    

    随着AI系统在高风险领域（包括根据《欧盟人工智能法案》（欧盟条例2024/1689）被归类为高风险的系统）的快速部署，对可靠合规审计的需求日益迫切。对于二元分类器，监管风险评估通常依赖于全局公平性指标，例如被广泛用于评估潜在歧视的“差异化影响”比率。在典型的审计场景中，被审计方会将其数据集的一个子集提供给审计方，而监管机构则可能验证该子集是否能够代表完整的底层分布。在这项工作中，我们研究了恶意被审计方在多大程度上可以从不符合合规要求的原始分布中构造出既满足公平性标准、又看起来具有代表性的样本，从而制造出公平性的假象。我们将该问题形式化为一个受约束的分布投影任务，并提出了具有数学理论支撑的操纵策略。

    arXiv:2507.20708v4 Announce Type: replace  Abstract: The rapid deployment of AI systems in high-stakes domains, including those classified as high-risk under the The EU AI Act (Regulation (EU) 2024/1689), has intensified the need for reliable compliance auditing. For binary classifiers, regulatory risk assessment often relies on global fairness metrics such as the Disparate Impact ratio, widely used to evaluate potential discrimination. In typical auditing settings, the auditee provides a subset of its dataset to an auditor, while a supervisory authority may verify whether this subset is representative of the full underlying distribution. In this work, we investigate to what extent a malicious auditee can construct a fairness-compliant yet representative-looking sample from a non-compliant original distribution, thereby creating an illusion of fairness. We formalize this problem as a constrained distributional projection task and introduce mathematically grounded manipulation strategie
    
[^383]: Libra：释放GPU异构性以实现高性能稀疏矩阵乘法

    Libra: Unleashing GPU Heterogeneity for High-Performance Sparse Matrix Multiplication

    [https://arxiv.org/abs/2506.22714](https://arxiv.org/abs/2506.22714)

    Libra框架通过二维感知的工作负载分配方法，协同利用GPU上张量核心单元与CUDA核心的异构计算资源，高效加速SpMM和SDDMM稀疏矩阵乘法算子。

    

    稀疏矩阵乘法算子（即SpMM和SDDMM）被广泛应用于深度学习和科学计算领域。现代加速器通常配备张量核心单元（TCU）和CUDA核心来加速稀疏算子。前者擅长结构化矩阵计算，而后者则提供更高的编程灵活性。然而，如何结合这两种资源以最大化稀疏算子的性能仍不明确。在本工作中，我们首先识别了混合计算中性能提升的来源，并系统地分析了二者的互补优势。基于此，我们提出了Libra，一个能够高效利用异构计算资源来加速SpMM和SDDMM算子的整体框架。具体而言，Libra引入了一种二维感知（局部性和利用率）的工作负载分配方法，以精确识别最优的任务映射，同时充分利用数据……

    arXiv:2506.22714v3 Announce Type: replace-cross  Abstract: Sparse matrix multiplication operators (i.e., SpMM and SDDMM) are widely used in deep learning and scientific computing. Modern accelerators are commonly equipped with Tensor Core Units (TCUs) and CUDA cores to accelerate sparse operators. The former excels at structured matrix computations, whereas the latter offers greater programming flexibility. However, how to combine these two resources to maximize sparse-operator performance remains unclear. In this work, we first identify the source of performance gains in hybrid computation and systematically analyze their complementary strengths. Motivated by this, we propose Libra, a holistic framework that efficiently leverages heterogeneous computing resources to accelerate both SpMM and SDDMM operators. Specifically, Libra introduces a 2D-aware (locality and utilization) workload distribution method to precisely identify the optimal task mapping, simultaneously leveraging the data
    
[^384]: PSI-PFL：基于群体稳定性指数的非独立同分布个性化联邦学习客户端选择

    PSI-PFL: Population Stability Index for Client Selection in non-IID Personalized Federated Learning

    [https://arxiv.org/abs/2506.00440](https://arxiv.org/abs/2506.00440)

    提出PSI-PFL框架，利用群体稳定性指数（PSI）来衡量数据异构性并选择更同质的客户端参与训练，有效缓解个性化联邦学习中的标签偏斜问题，使全局模型准确率在非独立同分布场景下相对提升高达7%。

    

    联邦学习能够实现去中心化的机器学习模型训练，同时通过将数据保留在客户端本地来保护数据隐私。然而，客户端之间的非独立同分布数据带来了重大挑战，导致模型更新出现偏差和性能下降。为解决这一问题，我们提出了PSI-PFL，这是一种用于个性化联邦学习的新型客户端选择框架，它利用群体稳定性指数（PSI）来量化和缓解数据异构性（即所谓的非独立同分布性）。我们的方法基于PSI选择更加同质的客户端参与训练，从而减少标签偏斜的影响——这是联邦学习性能中最具危害性的因素之一。在多种数据模态（表格、图像、文本）上的实验结果表明，PSI-PFL显著提高了全局模型准确率，在非独立同分布场景下相比最先进的基线方法相对提升高达7%。

    arXiv:2506.00440v2 Announce Type: replace  Abstract: Federated Learning (FL) enables decentralized machine learning (ML) model training while preserving data privacy by keeping data localized across clients. However, non-independent and identically distributed (non-IID) data across clients poses a significant challenge, leading to skewed model updates and performance degradation. Addressing this, we propose PSI-PFL, a novel client selection framework for Personalized Federated Learning (PFL) that leverages the Population Stability Index (PSI) to quantify and mitigate data heterogeneity (so-called non-IIDness). Our approach selects more homogeneous clients based on PSI, reducing the impact of label skew, one of the most detrimental factors in FL performance. Experimental results over multiple data modalities (tabular, image, text) demonstrate that PSI-PFL significantly improves global model accuracy, outperforming state-of-the-art baselines by up to 7% (relative) under non-IID scenarios
    
[^385]: 线性扩散模型的泛化动力学

    Generalization Dynamics of Linear Diffusion Models

    [https://arxiv.org/abs/2505.24769](https://arxiv.org/abs/2505.24769)

    本文基于线性神经网络构建理论框架，从数据协方差谱（幂律衰减）的角度量化了数据和正则化对有限数据下扩散模型泛化的影响，并识别出两种不同的泛化区间。

    

    扩散模型是强大的生成模型，能够从复杂数据中生成高质量样本。虽然其在无限数据情形下的行为已被充分理解，但其在有限数据下的泛化能力仍不清晰。经典学习理论预测，泛化所需的样本复杂度随维度呈指数级增长，远超实际需求。我们通过数据协方差谱的视角来分析扩散模型，以弥合这一差距——真实数据的协方差谱通常遵循幂律衰减，反映了真实数据的结构。为了理解这种幂律结构是否有助于扩散模型的学习，我们建立了一个基于线性神经网络的理论框架，该框架与数据的高斯假设相一致。我们量化了数据和正则化的协方差谱如何影响泛化。我们发现了两种区间：当 $N……

    arXiv:2505.24769v3 Announce Type: replace-cross  Abstract: Diffusion models are powerful generative models that produce high-quality samples from complex data. While their infinite-data behavior is well understood, their generalization with finite data remains less clear. Classical learning theory predicts that generalization occurs at a sample complexity that is exponential in the dimension, far exceeding practical needs. We address this gap by analyzing diffusion models through the lens of data covariance spectra, which often follow power-law decays, reflecting the structure of real data. To understand whether such a power-law structure can benefit learning in diffusion models, we develop a theoretical framework based on linear neural networks, congruent with a Gaussian hypothesis on the data. We quantify how the covariance spectra of data and regularization impact generalization. We find two regimes: When $N
    
[^386]: 具有紧致风险证书的深度策略网络

    Deep Policy Networks with Tight Risk Certificates

    [https://arxiv.org/abs/2505.19682](https://arxiv.org/abs/2505.19682)

    该论文提出结合PAC-Bayes理论与蒙特卡洛估计的方法，仅需从预训练策略中收集少量评估回合数据即可生成紧致的风险证书，从而量化深度强化学习策略的故障风险并预测其泛化性能，为其在物理系统中的安全部署提供保障。

    

    深度强化学习算法已经发展到能够影响日常生活的水平，它们是通过用户反馈持续改进大型语言模型的推动力。然而，这类算法在物理系统中的部署尚未被广泛采用，主要是因为目前没有验证方案能够完全量化其故障风险。我们证明了可以为深度强化学习策略开发紧致的风险证书，从而根据验证时的观测数据预测其泛化性能。这些证书对固定策略的预测折扣回报与实际实现折扣回报之间的期望平方误差进行了约束。我们的关键洞察在于最小化评估数据的有效性：从预训练策略中收集的一小组可行的评估回合数据，结合对PAC-Bayes理论的简单改编以及蒙特卡洛估计，就足以产生准确的风险证书。

    arXiv:2505.19682v3 Announce Type: replace  Abstract: Deep reinforcement learning algorithms have reached a level where they influence everyday life. They are a driving force behind continual improvement of large language models through user feedback. However, their deployment in physical systems is not yet widely adopted, mainly because no validation scheme fully quantifies their risk of malfunction. We demonstrate that it is possible to develop tight risk certificates for deep reinforcement learning policies that predict generalization performance from validation-time observations. The certificates bound the expected squared error between the predicted and the realized discounted return of a fixed policy. Our key insight centers on the effectiveness of minimal evaluation data. A small feasible set of evaluation roll-outs collected from a pretrained policy suffices to produce accurate risk certificates when combined with a simple adaptation of PAC-Bayes theory and with the Monte Carlo 
    
[^387]: 等变程函神经网络：齐性空间上的无网格、可扩展走时预测

    Equivariant Eikonal Neural Networks: Grid-Free, Scalable Travel-Time Prediction on Homogeneous Spaces

    [https://arxiv.org/abs/2505.16035](https://arxiv.org/abs/2505.16035)

    该论文提出等变神经程函求解器，将等变神经场与神经程函求解器结合，通过以李群点云为潜变量的共享骨干网络，实现高效、稳健且可操控的无网格走时预测。

    

    我们提出了等变神经程函求解器，这是一个将等变神经场与神经程函求解器相结合的新颖框架。我们的方法采用单一神经场，其中统一的共享骨干网络以信号特定的潜变量——表示为李群中的点云——为条件，来建模多样的程函方程解。等变神经场的引入确保了从这些潜表示到解场的等变映射，带来三大关键优势：通过权重共享提升表示效率、稳健的几何基础，以及解的可操控性。这种可操控性使得施加于潜点云上的变换能够在最终的程函解中引发可预测且具有几何意义的修改。通过将这些可操控表示与物理信息神经网络相结合，我们的框架能够在准确建模程函走时解的同时……

    arXiv:2505.16035v4 Announce Type: replace-cross  Abstract: We introduce Equivariant Neural Eikonal Solvers, a novel framework that integrates Equivariant Neural Fields (ENFs) with Neural Eikonal Solvers. Our approach employs a single neural field where a unified shared backbone is conditioned on signal-specific latent variables - represented as point clouds in a Lie group - to model diverse Eikonal solutions. The ENF integration ensures equivariant mapping from these latent representations to the solution field, delivering three key benefits: enhanced representation efficiency through weight-sharing, robust geometric grounding, and solution steerability. This steerability allows transformations applied to the latent point cloud to induce predictable, geometrically meaningful modifications in the resulting Eikonal solution. By coupling these steerable representations with Physics-Informed Neural Networks (PINNs), our framework accurately models Eikonal travel-time solutions while genera
    
[^388]: 三层优化的随机梯度方法

    A stochastic gradient method for trilevel optimization

    [https://arxiv.org/abs/2505.06805](https://arxiv.org/abs/2505.06805)

    本文提出了首个针对光滑三层优化问题的通用随机梯度方法，该方法允许中层与下层问题的不精确求解、伴随公式的不精确计算以及各类导数的噪声估计，填补了三层优化领域实用随机算法的空白。

    

    近年来，随着双层优化领域取得的成功，类似的方法论开始被应用于解决三层优化中出现的更为困难的应用问题。这些应用的核心是在三层背景下提出的新型机器学习建模方法，它们产生了无约束的三层问题，其中每一层的目标函数可能依赖于来自所有三层变量的组合。然而，用于求解此类问题的实用随机方法仍然十分有限。在这项工作中，我们提出了首个针对光滑三层问题的通用随机梯度方法，该方法允许中层和下层问题的不精确求解、三层伴随公式的不精确计算，以及对所涉及的梯度、Hessian矩阵、Jacobian矩阵和三阶导数张量的噪声估计。此外，我们开发了两种实用的实现方式，避免了……

    arXiv:2505.06805v2 Announce Type: replace-cross  Abstract: With the success that the field of bilevel optimization has seen in recent years, similar methodologies have started being applied to solving more difficult applications that arise in trilevel optimization. At the helm of these applications are new machine learning formulations that have been proposed in the trilevel context, which give rise to unconstrained trilevel problems in which the objective at each level may depend on variables from all three levels. However, practical stochastic methods for solving such problems remain limited. In this work, we propose the first general stochastic gradient method for smooth trilevel problems that allows for inexact solutions of the middle-level and lower-level problems, inexact computation of the trilevel adjoint formula, and noisy estimates of the gradients, Hessians, Jacobians, and tensors of third-order derivatives involved. Further, we develop two practical implementations that avo
    
[^389]: 对高斯混合Wasserstein距离进行切片近似

    Slicing the Gaussian Mixture Wasserstein Distance

    [https://arxiv.org/abs/2504.08544](https://arxiv.org/abs/2504.08544)

    本文提出多种基于切片的高斯混合Wasserstein距离近似方法，在保持关键最优传输性质的同时大幅降低了计算复杂度，使其可扩展至高维大规模问题。

    

    高斯混合模型（GMM）在机器学习中被广泛应用于聚类、分类、图像重建和生成建模等任务。使用GMM的一个关键挑战是定义一种计算高效且具有几何意义的度量。混合Wasserstein（MW）距离将Wasserstein度量适配到GMM上，并已被应用于域适应、数据集比较和强化学习等多个领域。然而，其高昂的计算成本——源于涉及矩阵平方根估计和昂贵线性规划的重复Wasserstein距离计算——限制了其在高维和大规模问题上的可扩展性。为解决这一问题，我们提出了多种新颖的基于切片的MW距离近似方法，在保持关键最优传输性质的同时显著降低了计算复杂度。从理论角度来看，我们建立了……

    arXiv:2504.08544v3 Announce Type: replace  Abstract: Gaussian mixture models (GMMs) are widely used in machine learning for tasks such as clustering, classification, image reconstruction, and generative modeling. A key challenge in working with GMMs is defining a computationally efficient and geometrically meaningful metric. The mixture Wasserstein (MW) distance adapts the Wasserstein metric to GMMs and has been applied in various domains, including domain adaptation, dataset comparison, and reinforcement learning. However, its high computational cost -- arising from repeated Wasserstein distance computations involving matrix square root estimations and an expensive linear program -- limits its scalability to high-dimensional and large-scale problems. To address this, we propose multiple novel slicing-based approximations to the MW distance that significantly reduce computational complexity while preserving key optimal transport properties. From a theoretical viewpoint, we establish se
    
[^390]: 均值-方差团队随机博弈：策略优化与多智能体强化学习

    Mean-Variance Team Stochastic Games: Policy Optimization and Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2503.22779](https://arxiv.org/abs/2503.22779)

    本文提出结合基于灵敏度的优化与顺序策略更新的均值-方差多智能体策略迭代（MV-MAPI）算法，克服了长期均值-方差团队随机博弈中Bellman最优性方程失效与同步策略更新难以单调改进的两大难题，并证明了算法可单调收敛至局部纳什均衡。

    

    我们研究了长期均值-方差团队随机博弈（MV-TSGs），其中各智能体独立行动，同时共享一个长期均值-方差目标。求解MV-TSGs面临两大挑战：（1）经方差调整的单步奖励依赖于长期均值，使得标准的Bellman最优性方程不再适用；（2）所有智能体同时进行策略更新，难以保证策略的单调改进。为应对这些挑战，我们提出了一种均值-方差多智能体策略迭代（MV-MAPI）算法，该算法将基于灵敏度的优化与顺序策略更新相结合。我们证明了MV-MAPI可单调收敛至一阶稳定点，并刻画了这些稳定点何时为局部纳什均衡（NEs）、何时为非均衡断点。随后，我们开发了一种改进的MV-MAPI算法，通过利用逐路径均值-方差（估计）来逃离断点，并可证明其收敛到局部纳什均衡。

    arXiv:2503.22779v4 Announce Type: replace-cross  Abstract: We study long-run mean-variance team stochastic games (MV-TSGs), in which agents act independently while sharing a long-run mean-variance objective. Solving MV-TSGs poses two challenges: (1) the dependence of the variance-adjusted one-step reward on the long-run mean renders standard Bellman optimality equations inapplicable; and (2) simultaneous policy updates by all agents make it difficult to guarantee monotonic policy improvement. To address these challenges, we propose a mean-variance multi-agent policy iteration (MV-MAPI) algorithm that combines sensitivity-based optimization with sequential policy updates. We establish monotonic convergence of MV-MAPI to a first-order stationary point and characterize when such points are local Nash equilibria (NEs) or non-equilibrium breakpoints. We then develop a modified MV-MAPI algorithm that escapes breakpoints and provably converges to a local NE by exploiting a pathwise mean-varia
    
[^391]: 稀疏张量块模型中的一致谱聚类

    Consistent spectral clustering in sparse tensor block models

    [https://arxiv.org/abs/2501.13820](https://arxiv.org/abs/2501.13820)

    提出了一种基于矩阵化、对角删除和修剪的谱聚类算法，在次泊松噪声下的稀疏张量块模型中实现弱一致性聚类，密度参数仅需满足 ρ≫n^{-d/2}（无对数校正因子），且不要求低阶表示保留社区信息。

    

    高阶聚类旨在对多路数据集中的对象进行分类，这类数据集出现在生物信息学、推荐系统和网络分析等应用中。我们研究了次泊松噪声假设下稀疏整数值数据的张量块模型，该模型可容纳尾部重于次高斯分布的情形。我们提出了一种基于矩阵化、对角删除和修剪的谱聚类算法。对于阶数 d≥3 的等维张量，在簇数量固定、簇大小相当且信号分离不消失的条件下，只要密度参数满足 ρ≫n^{-d/2}，我们便建立了弱一致性，且无需对数校正因子。与基于聚合的谱方法不同，我们的方法不要求在数据的低阶表示中保留社区信息。本文所考虑的张量块模型类在聚合运算下是封闭的……

    arXiv:2501.13820v3 Announce Type: replace-cross  Abstract: Higher-order clustering aims to classify objects in multiway datasets arising in applications such as bioinformatics, recommendation systems, and network analysis. We study tensor block models for sparse integer-valued data under a sub-Poisson noise assumption, accommodating distributions with heavier than sub-Gaussian tails. We propose a spectral clustering algorithm based on matricization, diagonal deletion, and trimming. For equidimensional tensors of order $d\geq 3$ with fixed cluster counts, comparable cluster sizes, and nonvanishing signal separation, we establish weak consistency whenever the density parameter satisfies $\rho\gg n^{-d/2}$, without logarithmic correction factors. Unlike spectral methods based on aggregation, our approach does not require community information to be preserved in lower-order representations of the data. The class of tensor block models considered here is closed under aggregation, allowing u
    
[^392]: 模型反演攻击：方法与对策综述

    Model Inversion Attacks: A Survey of Approaches and Countermeasures

    [https://arxiv.org/abs/2411.10023](https://arxiv.org/abs/2411.10023)

    本综述系统梳理了模型反演攻击的威胁模型、方法分类及防御策略，并比较了不同攻击场景下的接口、知识与权衡，为隐私保护研究提供了全面参考。

    

    摘要：深度神经网络已在欧几里得数据（如图像和文本）和非欧几里得数据（如图）上催生了众多研究与应用。由于这些网络可能处理私有数据，其部署引发了隐私泄露的担忧。模型反演攻击（MIAs）利用对训练模型的访问权限，重建训练样本或推断模型所代表的隐私敏感特征。MIAs的有效性已在图像、文本和图等多个领域得到证实。这些攻击凸显了神经网络的脆弱性，并提高了研究界对隐私泄露风险的认识。本综述基于威胁模型和假设，对攻击与防御进行了综合梳理。我们比较了暴露接口、攻击者知识、重建先验与目标、失败模式、部署约束以及隐私-效用权衡，并重点强调了这些方面。

    arXiv:2411.10023v3 Announce Type: replace  Abstract: Deep neural networks have enabled numerous studies and applications on both Euclidean data, such as images and text, and non-Euclidean data, such as graphs. Because these networks may process private data, their deployment raises concerns about privacy leakage. Model inversion attacks (MIAs) exploit access to a trained model to reconstruct training examples or infer privacy-sensitive characteristics represented by the model. The effectiveness of MIAs has been demonstrated in various domains, including images, text, and graphs. These attacks highlight the vulnerability of neural networks and raise awareness about the risk of privacy leakage within the research community. This survey provides a threat-model- and assumption-aware synthesis of attacks and defenses. We compare exposed interfaces, attacker knowledge, reconstruction priors and targets, failure modes, deployment constraints, and privacy-utility trade-offs, while highlighting
    
[^393]: 深度ReLU神经网络中的几何引导隐式正则化

    Geometry-induced Implicit Regularization in Deep ReLU Neural Networks

    [https://arxiv.org/abs/2402.08269](https://arxiv.org/abs/2402.08269)

    通过研究参数变化时输出集合的几何特征，我们发现在深度ReLU神经网络的优化过程中存在几何引导的隐式正则化现象。

    

    众所周知，具有比训练样本更多参数的神经网络不会过拟合。隐式正则化现象在优化过程中出现，对“好”的网络有利。因此，如果我们不考虑所有可能的网络，而只考虑“好”的网络，参数数量就不是一个足够衡量复杂性的指标。为了更好地理解在优化过程中哪些网络受到青睐，我们研究了参数变化时输出集合的几何特征。当输入固定时，我们证明了这个集合的维度会发生变化，并且局部维度，即批次功能维度，几乎总是由隐藏层中的激活模式决定。我们证明了批次功能维度对网络参数化的对称性（神经元排列和正向缩放）是不变的。实证上，我们证实了在优化过程中批次功能维度会下降。因此，优化过程具有隐式正则化的效果。

    It is well known that neural networks with many more parameters than training examples do not overfit. Implicit regularization phenomena, which are still not well understood, occur during optimization and 'good' networks are favored. Thus the number of parameters is not an adequate measure of complexity if we do not consider all possible networks but only the 'good' ones. To better understand which networks are favored during optimization, we study the geometry of the output set as parameters vary. When the inputs are fixed, we prove that the dimension of this set changes and that the local dimension, called batch functional dimension, is almost surely determined by the activation patterns in the hidden layers. We prove that the batch functional dimension is invariant to the symmetries of the network parameterization: neuron permutations and positive rescalings. Empirically, we establish that the batch functional dimension decreases during optimization. As a consequence, optimization l
    
[^394]: 鲁棒在线去噪：精确的Hellinger与间隔率

    Robust Online Denoising: Sharp Hellinger and Margin Rates

    [https://arxiv.org/abs/2309.01698](https://arxiv.org/abs/2309.01698)

    该论文研究了真实标签可被有限假设类实现但学习器只能观测到随机污染标签的在线分类问题，提出了一个随机化预测器，在一致平方 Hellinger 分离条件下实现了期望意义下极小极大最优的错误界 $2\log K/\gamma_H$，并同时给出了对所有时间范围一致成立的高概率错误界，且通过擦除信道下界证明了对 $1/\delta$ 的对数依赖是不可避免的。

    

    我们研究在线分类问题，其中底层真实标签可由一个大小为 $K$ 的有限假设类实现，但学习器只能观察到被随机污染的标签。特征可以被自适应地选择，且条件观测法则可以在学习器做出预测之后从一个已知的闭凸集中选取。当不同标签之间的一致平方 Hellinger 分离度为 $\gamma_H>0$ 时，单个随机化预测器在期望意义上最多犯 $2\log K/\gamma_H$ 次真实错误，并且以至少 $1-\delta$ 的概率，在所有时间范围上同时最多犯 $\log(K/\delta)/\log(1+\gamma_H/2)$ 次真实错误。期望错误界在通用常数因子内是极小极大最优的，而通过擦除信道的构造证明了在弱分离情形下对 $1/\delta$ 的对数依赖性是必要的。关键技术要素是一个倒数矩阵不等式，它使得能够直接聚合极小极大支付……（原文摘要在此处被截断）

    arXiv:2309.01698v3 Announce Type: replace  Abstract: We study online classification when the underlying true labels are realizable by a finite hypothesis class of size $K$, but the learner observes only stochastically corrupted labels. Features may be chosen adaptively, and the conditional observation law may be selected from a known closed convex set after the learner predicts. When the uniform squared Hellinger separation between distinct labels is $\gamma_H>0$, a single randomized predictor makes at most $2\log K/\gamma_H$ true mistakes in expectation and, with probability at least $1-\delta$, at most $\log(K/\delta)/\log(1+\gamma_H/2)$ true mistakes simultaneously over all horizons. The expected mistake bound is minimax optimal up to universal constants, while an erasure channel establishes the necessity of logarithmic dependence on $1/\delta$ in the weak-separation regime. The key technical ingredient is a reciprocal-matrix inequality that enables direct aggregation of minimax pai
    

