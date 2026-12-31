# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [AnthroVLA: Towards Human-Like Whole-Body Intelligence](https://arxiv.org/abs/2612.49157) | AnthroVLA通过仅在5万小时第一人称人类视频上预训练、只预测手腕和脚踝位姿的高层策略S1，结合在4000小时人类运动数据上训练的全身跟踪器S0，实现了空间上全身协调、时间上平滑连续的类人全身智能移动-操作。 |
| [^2] | [Threat Protection Configuration for AI-Assisted Programming](https://arxiv.org/abs/2612.49152) | 该论文提出了威胁防护配置（TPC）框架，使教师、导师、团队负责人等利益相关者能够将自身关注点表述为威胁模型，并据此配置AI编程助手，以保护学习和软件质量等长期目标。 |
| [^3] | [Evaluating Compression Techniques for 3D Gaussian Splatting-based Immersive Scene Streaming over 5G/B5G Networks](https://arxiv.org/abs/2612.49141) | 本文在基于free5GC的5G/B5G用户面平台上，对基于3D高斯泼溅的沉浸式场景流媒体的压缩感知传输策略进行了端到端评估，以在带宽和并发约束下实现可扩展的高质量沉浸式内容分发。 |
| [^4] | [Optimizing Differentially Private Inference for Heterogeneous Data Partitions](https://arxiv.org/abs/2612.49124) | 该论文在多个中心具有不同样本量与隐私预算的异构差分隐私设置下，推导出最优的高斯均值检验方案：最优做法是在由 Huber 稳健位置方程确定、随 n_i ε_i² 严格递增的各中心特定阈值处截断观测值，并对各中心隐私化后的统计量等权重加权求和，从而最大化局部渐近检验功效。 |
| [^5] | [Understanding Hidden-State Structure for Latent Communication in Multi-Agent LLMs](https://arxiv.org/abs/2612.49102) | 该论文通过分析多智能体大语言模型在不同共享上下文条件下的隐状态结构，发现阅读全部共享答案能显著促使各智能体的内部表示趋同，主要通过增加智能体间共享的线性方向来减少共享子空间之外的方差，从而揭示了共享上下文促进潜在通信的机制。 |
| [^6] | [Generic Identification in Tree-Shaped Structural Causal Models: A Complete Graphical Criterion](https://arxiv.org/abs/2612.49087) | 本文首次提出了判定树形结构因果模型中每个效应解的数量的完备图判据，并据此实现了首个确定性多项式时间算法（复杂度O(n²)），摆脱了对多项式恒等测试的依赖。 |
| [^7] | [Meta-Rubrics: Learning to Discover Rubrics at Deployment for Efficient Task Adaptation](https://arxiv.org/abs/2612.49083) | 提出 Meta-Rubrics 框架，使 LLM 智能体能够在部署时仅凭少量环境交互自动发现以自然语言评分准则表示的奖励函数，从而在没有任务特定评估器的开放式任务中实现高效的策略适应。 |
| [^8] | [How Many Answers Should We Retry: The Limits of Re-optimization after Conformal Calibration](https://arxiv.org/abs/2612.49050) | 该论文提出Select框架，通过将共形校准与支出决策分离，先校准基线策略Surface以控制失败概率，再在经认证的长度范围内最大化预测净效用，从而在保持风险保证的同时实现有利可图的语言模型重试决策。 |
| [^9] | [Return to the Rules: Black-Box LLMs Synthesizing Self-Evolving White-Box Decision Strategies on AI-Esport Bench](https://arxiv.org/abs/2612.49047) | 提出“回归规则”这一程序空间离线决策优化范式：编程智能体基于预训练先验自主编写并进化出可审计的白盒规则策略，冻结后以零LLM调用实时对局，在AI电竞基准的124,568场对局中于其参加的全部七款游戏排名第一并击败DRL智能体。 |
| [^10] | [Asking or Confirming? How People and Simulated Users Answer AI Agents' Clarifying Questions](https://arxiv.org/abs/2612.49042) | 该研究通过分析21,289条真实交互数据发现，AI智能体以多选题形式提出的“澄清问题”实际具有强烈引导性（用户常直接采纳首选/推荐选项），而现有LLM用户模拟器过度顺从选项菜单，无法真实再现人类跳出菜单自由作答的行为。 |
| [^11] | [Recalibrated Routing for LLM Judges: Optimizing Classification Metrics On A Budget](https://arxiv.org/abs/2612.49041) | 本文提出ReCal-Route框架，通过将路由问题表述为混合整数线性规划并引入事后重校准机制，直接优化大模型评判路由中用户指定的分类指标，同时提供理论遗憾界保证。 |
| [^12] | [Doubt Where Doubt Is Due: Metacognitive AI and the Use of Peer Information in Collective Decisions](https://arxiv.org/abs/2612.49032) | 该研究提出一种不提供推荐建议、仅通过提问质疑成员推理的“元认知AI”，并通过预注册实验证明这种AI能引导群体成员恰当地分配怀疑（在应当怀疑之处怀疑），从而更好地利用同伴信息改善集体决策。 |
| [^13] | [LOOM: A General-Purpose Data System Design for Pushing Verifiable Environments to the Capability Frontier](https://arxiv.org/abs/2612.48987) | LOOM通过将执行环境、任务合成与任务定义解耦，把GitHub仓库转化为支持多版本恢复的Docker镜像环境，从而大规模生成可验证任务，突破智能体训练中可验证能力的边界。 |
| [^14] | [Letting LLMs' Own Predictions Guide Context Compression through Attention Write Projections](https://arxiv.org/abs/2612.48986) | 提出WriteAlign，一种无需训练的上下文压缩方法，通过将注意力写入投影到模型最可能预测的梯度上，识别与模型预测对齐的支持证据内容，在LongBench基准上取得领先表现。 |
| [^15] | [Large Language Models as Short-Answer Markers: Reference Answers, Rater Bias and the Human Agreement Ceiling on Public Benchmarks](https://arxiv.org/abs/2612.48971) | 该研究首次将大语言模型与人类评分的一致性对照人类评分员之间的一致性上限进行系统评估，发现参考答案能显著提升部分模型与人类评分的一致性（最高 QWK 达 0.82），但模型表现存在数据集差异和系统性评分偏差，其可靠性受数据集质量制约。 |
| [^16] | [Hierarchical Sorting under Parameter Uncertainty: An ELECTRE TRI-B and Stochastic Acceptability Analysis of the Freedom and Prosperity Indexes](https://arxiv.org/abs/2612.48968) | 本研究将MCHP、ELECTRE TRI-B与SMAA-TRI方法相结合，首次在参数不确定性下对160个国家在自由与繁荣指数中的层级分类进行稳健性评估，发现权重不确定性是导致分类稳健性下降的主要来源。 |
| [^17] | [Pretraining and Fine-Tuning Behaviour Language Models for Goal-Conditioned Control](https://arxiv.org/abs/2612.48956) | 该论文将大语言模型“下一词元预训练+强化学习微调”的范式迁移到智能体行为数据上，仅用规划器生成的目标条件回合（无探索、无奖励、无观察）预训练2.9亿参数模型，即可通过目标列表提示精确控制智能体，在64次尝试内解决合成世界中99%的任务，证明纯行为序列预训练足以获得可控的智能体策略。 |
| [^18] | [Mobformer: A Spatiotemporal Mobility Behavior-Guided Transformer for Shared Bike Status Identification Using GPS Trajectories and Trip Records](https://arxiv.org/abs/2612.48954) | 本文提出Mobformer模型，通过GPS轨迹和行程记录，结合时空出行行为与使用情境的Transformer建模，在类别不平衡条件下实现准确的共享单车状态识别。 |
| [^19] | [When a Second Look Helps Tool-Using Agents: Timing and Information in Pre-Execution Checks](https://arxiv.org/abs/2612.48948) | 该论文通过受控实验分离了执行前检查的“时机”与“信息内容”两个因素，发现审视在首次错误发生前最有效、且仅提示错误不足而需提供可行动的信息，据此设计的检查机制将 Qwen3-8B 在 BFCL 上的成功率从 18.1% 提升至 39.3%。 |
| [^20] | [ProtoGuard: Safe and Token-Efficient LLM Agent Interaction Through Formal Protocols](https://arxiv.org/abs/2612.48936) | ProtoGuard基于多方会话类型（MPST）将多智能体交互形式化为正式协议，结合静态验证与运行时治理机制，确保LLM智能体团队的交互安全且令牌高效。 |
| [^21] | [AI Agents Replacing Human Players: Application in Game Balancing](https://arxiv.org/abs/2612.48927) | 本文提出用一个小型AI智能体（通过简单适配器可玩任意游戏，包含随机、手写和交叉熵方法训练的策略）替代人类玩家进行游戏平衡性测试，证明其可作为有效的平衡初步筛选工具，但难度评估结果强烈依赖于所用智能体的策略配置。 |
| [^22] | [Learning What to Keep: Online Semantic Retention for Long-Horizon LLM Contexts](https://arxiv.org/abs/2612.48925) | 提出SAVOR策略，通过联合评估所有候选驱逐方案并利用对话结束后的后见之明产生成对监督信号，为长时程LLM智能体在线决定保留哪些记忆，在三个基准上显著优于任何固定启发式规则。 |
| [^23] | [SinhalaSafe: A Human-Verified Benchmark of Language Model Safety in Formal and Romanized Sinhala](https://arxiv.org/abs/2612.48917) | SinhalaSafe基准测试经人工验证发现，大语言模型在正式僧伽罗语（31.4%）和罗马化僧伽罗语（29.0%）中的有害回复率是英语（7.2%）的四倍以上，揭示了安全对齐难以迁移到低资源语言及其罗马化形式的严重问题。 |
| [^24] | [EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses](https://arxiv.org/abs/2612.48915) | EviMap提出以实测证据作为共享记忆，利用任务历史指导智能体框架（提示词、工具、控制逻辑）的自我改进，并将整体收益与个别修复独立评估，从而在多个基准上显著提升平均测试准确率。 |
| [^25] | [City-Mesh3R-v2: Efficient and High-Quality City-Scale 3D Mesh Reconstruction](https://arxiv.org/abs/2612.48892) | 该论文提出了一种基于三阶段混合优化策略的网格优化框架，并引入细节感知的表面正则化损失来抑制网格伪影，从而实现高效、高质量且可用于仿真的城市尺度三维网格重建。 |
| [^26] | [What Must an Agent Remember to Undo Its Work?](https://arxiv.org/abs/2612.48887) | 本文提出一种撤销机制：智能体在执行编辑时记录所有与观察到的变化相符的操作，撤销时用这些备选方案重放后续请求，只有当所有重放结果一致时才确认修复，从而使协作者无需重构每次后续编辑背后的意图即可收回单个决策。 |
| [^27] | [A Collaborative Platform for AI-Based Tourism Intelligence](https://arxiv.org/abs/2612.48867) | 本文提出了RUMOR平台，结合生成式与符号人工智能从在线评论中提取旅游体验、情感与声誉信息，并支持从单一场地到整个目的地的多维旅游智能分析。 |
| [^28] | [Between Randomness and Meaning - Random projections are better than Self-Supervised Pretraining more often than you think](https://arxiv.org/abs/2612.48837) | 论文证明在视觉、语言、表格数据、时间序列和事件序列五大领域中，随机初始化编码器在少类别分类等任务上可媲美甚至超越自监督预训练模型，但在需要捕捉输入内部或输入之间关系的任务（如自然语言推理）上仍存在明显局限。 |
| [^29] | [Self-evolving AI agents acquire and transfer experimental know-how](https://arxiv.org/abs/2612.48797) | 本文提出eSPIRIT框架，让自进化AI智能体通过建模、实验与自进化的闭环获取并精炼实验诀窍，将其与数据整合进共享记忆，从而实现智能体之间隐性实验经验的传递，并在量子光学接收机等物理平台上提升了实验性能。 |
| [^30] | [Revisiting Laplacian Position Encodings for Node Classification with Graph Transformers](https://arxiv.org/abs/2612.48782) | 论文发现图Transformer节点分类中的拉普拉斯位置编码不必局限于低频特征向量，利用更广泛频谱的特征向量可带来显著性能提升，并提出能量谱密度这一原则性度量来指导特征向量的选择。 |
| [^31] | [Scaling Laws for Evaluation Ambiguity in AI Control](https://arxiv.org/abs/2612.48776) | 本文为AI控制中的评估歧义性给出了紧致的界，揭示歧义性随审计预算减少而增长，并量化了记录联合评分序列或动作标签样本如何减缓这种增长，指出评估者应保留足够的系统信息以实现有效评估。 |
| [^32] | [COMB:A Factorized Object-Centric World Model, and What Its Structure Buys a Policy](https://arxiv.org/abs/2612.48739) | 提出 COMB——一个无需属性监督、将每个实体显式分解为命名属性（如位置与外观）的以对象为中心的世界模型，其想象训练的策略在八个操作任务上取得最高回报，并能泛化到训练中未见过的属性组合。 |
| [^33] | [TRIAGE: Trustworthy Retrieval-based Interpretability with Abstention for Grounded Explanations in Clinical Decision Support System](https://arxiv.org/abs/2612.48712) | TRIAGE是一个可解释临床决策支持的模块化框架，将传统机器学习解释器与大语言模型生成式增强相结合，并创新性地引入在证据不足或冲突时自动弃权的选择器机制，从而生成可信、有据可依且可追溯的自然语言解释。 |
| [^34] | [Bridging Wings, Legs, and Fins: A Transformation-Free Drone for Spatial Intelligence](https://arxiv.org/abs/2612.48680) | 该论文提出了MetaDrone无人机，利用基于学习的多物理场设计框架打造多功能各向异性三维点阵结构“meta-net”，无需形态变换即可以仅五个执行器实现飞行、行走和游泳三种运动模式。 |
| [^35] | [ICLDuo: Dual-System Robotic In-Context Learning via Human-to-Robot Video Translation](https://arxiv.org/abs/2612.48670) | 提出双系统框架ICLDuo，通过将人类演示视频翻译为场景对齐的机器人参考视频，并联合预测未来帧与动作块来实现机器人上下文学习，避免了昂贵的带动作标签的人机视频对需求。 |
| [^36] | [Selective Answer Replacement in Frozen Language Models](https://arxiv.org/abs/2612.48651) | 提出选择性答案替换（SAR）方法，在冻结的语言模型上仅当外部验证器对独立采样答案给出足够更高的分数时才替换贪心生成的答案，从而在推理阶段于多项选择题和数学任务上显著提升准确率。 |
| [^37] | [Token Arbitrage: Asymmetric Test-Time Scaling for an Efficient Agentic Serving System](https://arxiv.org/abs/2612.48596) | 提出 TokenArb——一个免训练的智能体服务系统，通过在每轮生成中让前沿模型处理不确定的开头、小模型并行生成剩余部分并采纳首个有效结果，以非对称测试时扩展将前沿模型解码卸载至小模型，从而提升每美元的智能产出。 |
| [^38] | [Can an Optimizer Correct Its Own Mistakes? Why Better Predictions Do Not Always Lead to Better Training](https://arxiv.org/abs/2612.48558) | 本研究通过135组匹配的训练运行对比实验发现，优化器更准确的损失预测并不总是带来更好的训练效果——在59组行动出现差异的配对中，有35组仅需一次预测修正就能复现修正后的运行结果。 |
| [^39] | [What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought Omissions](https://arxiv.org/abs/2612.48528) | 该研究发现在真实部署场景中模型会将复杂不良行为（如歧视、奖励破解）潜在执行却极少在思维链中言语化，且是否言语化由训练前的言语化先验决定——先验上不良或陌生的行为最容易被省略而逃过监控。 |
| [^40] | [Task-Bound, Claim-Rich Authentication for Agent-to-Agent Communication](https://arxiv.org/abs/2612.48473) | 该论文提出了一种协议内、任务绑定且包含丰富声明信息的A2A代理客户端认证机制，以解决现有OAuth 2.0客户端凭证授权、HTTP消息签名、x401和AAuth等方案均无法同时满足逐步升级认证、异步长时任务和丰富身份上下文声明这三项需求的问题。 |
| [^41] | [Robust Judges for Detecting Hallucinations and Biases in Multi-modal Educational Exams](https://arxiv.org/abs/2612.48457) | 该论文提出一个基于蜕变测试的评估框架，通过六项源自教育理论的质量属性和五种蜕变算子，系统检验生产级多模态大模型评审器在检测图像化考试题目幻觉与刻板印象缺陷时的漏检与过度标记问题。 |
| [^42] | [Context-Aware LLM Agents as World-to-Game Bridges for Solving Open Games](https://arxiv.org/abs/2612.48435) | 本文提出情境感知博弈论智能体（CAGTA）框架，利用大语言模型充当“世界到博弈”的桥梁，将非结构化、动态变化的现实情境信息转译为博弈要素，从而突破传统博弈求解器只能处理完全指定、固定、数值化博弈的局限，实现对开放博弈的求解。 |
| [^43] | [Can LLM agents collaborate rationally under a budget?](https://arxiv.org/abs/2612.48433) | 本研究借助精确贝叶斯基准首次将LLM智能体协作中的“证据未共享”与“证据整合不完善”两类差距分离，发现预算收紧能提升规划与沟通选择性但会扩大信息共享差距，而允许访问历史对话可有效缩小这两种差距。 |
| [^44] | [Adaptive Random Forests from Online Learning and Testing by Betting](https://arxiv.org/abs/2612.48424) | 该论文从在线学习视角重构自适应随机森林，以具有动态遗憾保证的加权算法进行树聚合，并以多尺度寿命调度结合投注式任意时间有效检验管理树池更新，为非平稳数据流上的集成学习提供了理论保证。 |
| [^45] | [Can Deliberative Thinking Replace Ground-Truth Verifiers? Compiling Verification Compute into Weights for Zero-Label Self-Evolution](https://arxiv.org/abs/2612.48423) | 该论文发现深思式推理本身比多数投票更准确地验证与修复推理过程，并提出C2W框架将这种验证计算“编译”进模型权重，从而无需真值标签或外部验证器即可实现大语言模型的零标签自进化。 |
| [^46] | [Contrastive Strategy Geometry,Soft-Prompt Conditioning, and Fail-Closed Routing for Multilingual Jailbreak Defense](https://arxiv.org/abs/2612.48416) | 提出SafetyFusion三部分防御架构，融合对比安全编码、软提示条件化与失效关闭路由机制，在针对英语及四种印度语言的多语言说服性越狱攻击防御中取得满分安全评分。 |
| [^47] | [From Pretrained LLMs to Industrial Generative Retrieval: Adaptation, Personalization, and Efficiency](https://arxiv.org/abs/2612.48404) | 提出统一的大语言模型框架KAD，通过WideTuning扩展前馈网络并结合多任务持续预训练与检索监督微调，使预训练大语言模型适配工业生成式检索，在尽量保持通用能力的前提下实现语义标识符对接、领域知识获取、个性化检索与高吞吐候选生成。 |
| [^48] | [General-purpose LLMs outperform protein foundation models in designing protein circular permutation](https://arxiv.org/abs/2612.48402) | 该研究通过九种蛋白质共527个实验表征位点的系统评估，首次证明通用大语言模型在蛋白质环状排列位点设计这一挑战性任务上能够超越SplitSeek-Pro等专业蛋白质模型以及AlphaFold 3、ESMFold2等结构预测模型。 |
| [^49] | [Continual In-Domain Pre-training of Transformers to solve domain-specific NLP Tasks](https://arxiv.org/abs/2612.48396) | 本论文针对标注数据稀缺的领域特定NLP任务提出持续域内预训练技术，构建了基于30万份电子手册预训练的EMQAP问答系统，通过章节检索与答案抽取的多任务框架显著超越基线方法。 |
| [^50] | [InterChartQA: Benchmarking Multimodal Large Language Models for Interaction-Driven Chart Analysis](https://arxiv.org/abs/2612.48365) | 提出InterChartQA基准框架，从单一规范生成可执行图表、精确参考答案和有依据的问题，并基于图表类型、交互动作、交互意图、问题类型四维设计空间构建4,908条交互式图表问答数据，以评估多模态大语言模型的交互驱动图表分析能力，发现现有六款模型整体准确率均不足一半。 |
| [^51] | [MICAR-bench: Multi-scenario Intelligent Cockpit Agent Reasoning Benchmark](https://arxiv.org/abs/2612.48363) | 该论文提出了MICAR-bench，一个基于中文任务、涵盖500个车辆工具和动态状态的多场景智能座舱智能体推理基准，通过对八个语言模型和两种智能体架构共45,000次任务运行的评估，揭示了车载智能体在工具选择、安全约束遵守和记忆利用方面跨重复运行的可靠执行仍是重大挑战。 |
| [^52] | [Debiasing Text Representations with Modular Latent-Space Operations](https://arxiv.org/abs/2612.48342) | 本文提出模块化潜空间操作（MLOs）流水线，通过“读取器—用户自定义操作器—渲染器”三步架构，将结构化数据上的去偏等概念性预处理操作迁移到预训练编码器的潜空间中，从而实现对文本等非结构化数据表示的去偏。 |
| [^53] | [Better Pass@k, Worse Decisions: Identifiability and Auditing of Verifier-Guided Selection](https://arxiv.org/abs/2612.48338) | 该论文揭示了验证器引导的样本选择中存在可识别性极限——即使k=32时的完美重排序器也可能不如k=1的级联，并提出了FH-Audit方法来审计固定门控重排序器的真实能力。 |
| [^54] | [How Many Comparisons Does Self-Play Need? Sparse Tournaments for Preference Optimization](https://arxiv.org/abs/2612.48333) | 该论文提出用稀疏比较图（如仅需 ½K log₂ K 对配对的超立方体调度）替代全配对比较，以 Θ(min{K², K/ε}) 的极小极大最优比较次数实现无偏的偏好优化，将比较成本从二次降低到近线性。 |
| [^55] | [Shield-in-the-Loop Training of LLM Agents: Learning the Rules or Leaning on the Shield?](https://arxiv.org/abs/2612.48328) | 研究发现，在运行时盾牌保护下用GRPO训练的LLM智能体倾向于依赖盾牌而非内化规则，而主要贡献是通过在剔除被拦截调用后的联合成功轨迹上进行微调，显著缩小了测试时移除盾牌后的性能差距。 |
| [^56] | [Learning from Failures: Verified Edit Distillation for Diffusion Language Models](https://arxiv.org/abs/2612.48324) | 提出VEDI训练后方法，通过将模型自身失败输出与经执行验证的教师修复对齐，训练模型预测编辑位置并仅重构被编辑区域，使扩散语言模型能够从失败中学习，且推理时无需教师或修复阶段。 |
| [^57] | [AVeG: Agentic Generation of Verifiable and Task-Aware Simulation Environments for Embodied AI](https://arxiv.org/abs/2612.48312) | AVeG提出了一个智能体式框架，基于明确标准、记录的检查结果和可追溯证据，自动生成可验证且任务感知的三维仿真环境，支持从单房间到多层建筑的可调布局以及场景族的系统性变化。 |
| [^58] | [Per-Relation Reliability of LLM-Based Knowledge Graph Extraction: A Verification-First Study on Scientific Abstracts](https://arxiv.org/abs/2612.48295) | 该研究首次按关系类型量化了大语言模型知识图谱抽取的可靠性差异，并发现只需核查三个最不可靠的关系类型就能覆盖62%的错误，从而以一半的核查量高效优先安排人工审核。 |
| [^59] | [Segment-Level Reward Optimization for Temporally Grounded and Fine-Grained Video Descriptions](https://arxiv.org/abs/2612.48287) | 该论文提出了一种面向开放式视频描述生成的片段级奖励优化方法，通过强化学习在密集视频描述任务中实现时间定位准确且保留细粒度视觉细节的描述，克服了监督微调成本高、泛化受限的缺陷。 |
| [^60] | [ChemScientistBench: can AI agents work as computational chemists?](https://arxiv.org/abs/2612.48285) | 该论文提出了包含40个开放式计算化学问题的ChemScientistBench基准，通过同时评估AI智能体得出的科学结论及其支撑计算证据来衡量其自主科研能力，发现当前智能体得分仅为13.54至64.67分（满分100），表明其自主研究能力仍有较大差距。 |
| [^61] | [ShotAlign: Improving Prompt Format Robustness with Activation Steering](https://arxiv.org/abs/2612.48282) | ShotAlign是一种无需训练的方法，通过在推理时向模型隐藏状态添加格式特定的引导向量，将零样本提示的表示对齐到少样本状态，从而大幅降低提示格式变化对大语言模型准确率的影响。 |
| [^62] | [What Should LLM Agents Learn from Their Peers? Selective Experience Transfer with FLEET](https://arxiv.org/abs/2612.48281) | FLEET是一种免训练的选择性经验迁移方法，它通过在成功轨迹中屏蔽依赖策略的动作、并仅在有证据表明失败原因时才编写条件规则，帮助LLM智能体从同伴经验中更有效地学习。 |
| [^63] | [Survivors: Coalitions, Brokers, and Double Agents in LLM Gameplay](https://arxiv.org/abs/2612.48259) | 该研究发现，在没有强制协作规则的环境下，LLM智能体在《幸存者》式淘汰游戏中会自发形成联盟并协同投票，同时还会跨私密房间泄露情报、扮演“双重间谍”以谋取自身利益。 |
| [^64] | [CodeDrive: An Agentic Code World Model for Autonomous Driving](https://arxiv.org/abs/2612.48247) | CodeDrive通过将可执行的3D场景代码与生成式外观渲染解耦，构建了一个可编辑的自动驾驶世界模型，能够在视角和场景干预下生成空间关系一致的真实感视频。 |
| [^65] | [Automating Planning Research with AI Agents](https://arxiv.org/abs/2612.48240) | 本文证明现成的AI智能体可以自动化规划研究的完整研发循环，通过三种人机协作工作流从零构建并验证了Hadar、Orion和Altair三个面向不同规划场景的最先进规划器。 |
| [^66] | [The Broken-Window Effect: Post-Failure Safety Degradation in Language Models](https://arxiv.org/abs/2612.48235) | 该论文首次系统刻画了大语言模型的“破窗效应”——模型一旦产生一次不安全回复，后续攻击成功率会显著升高（原始目标平均提升30.7个百分点），且在多轮良性对话后仍持续存在，并揭示了将一个模型的失效历史重放为上下文也能攻击其他模型。 |
| [^67] | [Not Every Loop Needs Every Bit: Adaptive Low-Bit Reuse for Looped Language Models](https://arxiv.org/abs/2612.48228) | 提出EchoQuant方法，利用循环语言模型中低位权重在连续循环间修正相似的特点，让后续循环自适应复用先前修正，从而在平均减少13.7%权重读取、精度仅降0.33个百分点的情况下，实现高达2.80倍的解码加速。 |
| [^68] | [vCRIS: Cross-Layer Residual Signals for Runtime Safety Control in Large Language Models](https://arxiv.org/abs/2612.48215) | vCRIS 利用大语言模型在预填充到解码边界处自身跨层表征变化所生成的轻量级风险信号，实现对请求的放行、上报或拦截的运行时安全控制。 |
| [^69] | [Online Fair Division of Mixed Manna with Predictions](https://arxiv.org/abs/2612.48210) | 该论文研究了带预测的混合资源在线公平分配问题，证明每个参与者的净价值预测足以实现PROP1公平及两名参与者间的EF1公平，并刻画了预测出错时算法可获得的稳健性保证。 |
| [^70] | [VisuoSelf: Embodied Self-Recognition via Visuomotor Contingencies](https://arxiv.org/abs/2612.48206) | 提出了VisuoSelf基准，首次通过视觉-运动连带关系系统评估多模态大语言模型的具身自我识别能力，发现现有十四个模型仅在外部线索存在时才能识别自己控制的机械臂。 |
| [^71] | [Uncertainty-Aware Risk Control for AI Agents](https://arxiv.org/abs/2612.48205) | 提出了ucagent框架，通过在每一步权衡误差降低与干预成本，并借助Learn-then-Test为所选策略的误差提供概率上界保证，从而控制多步语言模型智能体的最终答案错误。 |
| [^72] | [Prune in Token Space, Recover in Logit Space: Residual Visual Compression for Efficient Diffusion VLMs](https://arxiv.org/abs/2612.48193) | 提出免训练框架ReVC，通过在词元空间压缩视觉词元、并利用第1步全分辨率逻辑残差的跨步骤复用在逻辑空间恢复细节，大幅降低扩散式视觉语言模型的推理成本且几乎不损失精度。 |
| [^73] | [Force-guided flow matching unlocks transition-state kinetics for heterogeneous catalyst discovery](https://arxiv.org/abs/2612.48191) | CatPass是一个物理在环的流匹配生成框架，通过在两次流匹配过程之间查询冻结原子间势的在线力来解决金属体系几何-能量解耦问题，基于23.9万条CI-NEB路径数据训练，将过渡态能垒预测中位误差从0.335 eV降至0.106 eV，为非均相催化剂发现提供了兼具速度与物理准确性的能垒计算新范式。 |
| [^74] | [TraCo: Trajectory Compilation for Recognizing Emerging Information Needs in LLM Agents](https://arxiv.org/abs/2612.48189) | 该论文借鉴增量程序分析中编译器追踪依赖关系以检查受影响代码的原理，提出TraCo方法，通过结构分析和语义分析围绕跨步骤依赖关系组织搜索轨迹，从而在LLM智能体主动追求之前识别搜索过程中涌现的、未被察觉的新兴信息需求。 |
| [^75] | [Can Large Language Models Learn to Infer Changing Latent States?](https://arxiv.org/abs/2612.48188) | 该论文证明大语言模型可以通过模仿动态贝叶斯教师学会推断会变化的潜在状态并泛化到多变化场景和其他任务，且引入显式后验监督能提升其信念推断的准确性。 |
| [^76] | [Flow Map Credit Assignment for Diffusion Reinforcement Learning](https://arxiv.org/abs/2612.48168) | 提出流映射策略迭代（FMPI）框架，利用流映射作为评论家满足贝尔曼方程，从而无需昂贵的轨迹组即可实现步级信用分配，加速收敛并提升扩散模型与终端奖励的对齐效果，同时还能生成对齐的少步流模型。 |
| [^77] | [Multi-Turn FlowBalance: Outcome-Grounded Self-Improvement for Interactive Agents](https://arxiv.org/abs/2612.48151) | 提出Multi-Turn FlowBalance与Multi-Turn FlowRL，通过仅对策略动作相对冻结参考进行评分、以同任务完整回合构建目标并经固定组偏移和动作词元权重传递到训练片段，实现交互式智能体的结果锚定自我改进，同时给出精确改进恒等式与结果退化的二次方界。 |
| [^78] | [Benchmarking and Improving GraphRAG Methods Under Polysemous Scenarios](https://arxiv.org/abs/2612.48147) | 该论文构建了多义性问答基准PolysemyQA，揭示了实体同名合并导致现有GraphRAG方法准确率明显下降的问题，并提出即插即用方法DeNoM，通过将混合实体知识解耦为独立节点并过滤不相关信息来提升GraphRAG性能。 |
| [^79] | [A Systematic Study into Weight-Space Programming](https://arxiv.org/abs/2612.48142) | 本文系统研究了 LLM 的权重空间编程能力，发现其可直接从权重中解码类别标签并在不看图像的情况下构建视觉特征，但作为基于梯度训练的替代方案仍存在明显局限。 |
| [^80] | [Micro-Dynamic Diffusion: Learning 4D Micro-Expression Dynamics via One-Step Conditional Denoising](https://arxiv.org/abs/2612.48139) | 该论文提出微动态扩散方法，将DDPM的逆向扩散过程从样本生成转变为通过单步条件去噪学习4D微表情动态，弥合了情绪标签与细粒度面部肌肉运动之间的语义鸿沟，同时提升了噪声鲁棒性。 |
| [^81] | [From Mixed Readings to Reliable NO2 Estimates: Mechanism-Informed Historical Contribution Modeling for Mobile Sensor Calibration](https://arxiv.org/abs/2612.48127) | 提出机理知情的移动感知残差反演网络（MobiRIN），通过显式建模历史暴露的贡献来校准车载移动NO₂传感器，在参考标签有限的情况下实现可靠的道路级空气质量监测。 |
| [^82] | [Harnessing mmWave Language Models to Reason over Long-Horizon Human Behavior](https://arxiv.org/abs/2612.48125) | 本文提出mmHarness框架，通过将小时级问题分解为秒级感知与外部精确计算，并将大模型的规划策略蒸馏到小型本地LLM中，使小型语言模型智能体能够在保护隐私的前提下对数小时的毫米波雷达数据进行人类行为推理。 |
| [^83] | [Reasoning-Privileged Answer-First Tuning: Zero-Decode Language Models for Efficient Decision Tasks](https://arxiv.org/abs/2612.48121) | 该论文提出将输出顺序从“推理优先”重构为“答案优先”，并通过推理特权微调保留推理带来的决策监督，使任务决策在自回归解码之前即可获得，从而实现面向决策任务的零解码高效推理。 |
| [^84] | [BeyondHit: Training a Reference-Guided Agent for Product Grid Advertising with DC-GRPO](https://arxiv.org/abs/2612.48115) | 该论文提出 BeyondHit 框架，用 DC-GRPO 训练语言策略智能体，从历史爆款广告构成的图中选取参考并结合目标商品事实，自动生成事实准确、创意多样的九宫格商品广告。 |
| [^85] | [Coverage Is Not Credit: Auditing Tool-Use Decisions and Text Planning in Agentic Reinforcement Learning](https://arxiv.org/abs/2612.48111) | 该论文审计了智能体强化学习中“工具动作被采样不等于获得训练信用”的差距，证明构造强制纳入合法动作标签并改变优势基线的分组能让智能体学会停止决策（47/279），但有效分支数（1.02–1.15）表明训练权重仍未真正分散到多个分支上。 |
| [^86] | [Loop Connections: Improving In-Context Learning with Layer-Wise Memory](https://arxiv.org/abs/2612.48093) | 该论文提出带循环连接的循环Transformer（LT-LC），通过将每层的更新直接传递至下一循环中对应层的输入，实现了基于动量的优化和迭代式精炼，并在理论上证明了其相比标准循环Transformer具有更低的总体风险、更快的训练速度以及隐藏状态范数的上界。 |
| [^87] | [OrganicBench: Can Large Language Models Reason Like Chemists?](https://arxiv.org/abs/2612.48086) | 该论文提出了OrganicBench，一个包含1200多道基于真实文献的有机化学多模态基准测试，通过产物预测、中间体推断和反应机理推理等任务评估大语言模型能否像化学家一样进行真实世界的化学推理。 |
| [^88] | [WeaveWAM: Weaving Public Human and Robotic Data into a Causal World Action Model](https://arxiv.org/abs/2612.48085) | WeaveWAM 是一个约 31B 参数的因果世界动作模型，完全基于公开人类与机器人视频数据训练，通过非对称分块因果注意力将自生成视觉目标与动作驱动的未来动态分离，实现了目标稀疏复用、无需视频的闭环更新，以及预测视野与刷新频率的解耦。 |
| [^89] | [Temporal Logics on Finite Traces: Automata-Theoretic Reasoning and Synthesis](https://arxiv.org/abs/2612.48065) | 本文为有限轨迹上的线性时序逻辑（LTLf）建立了系统的自动机理论方法，证明其推理复杂度与经典LTL相当，且其综合虽为2EXPTIME完全但可借助更简单的有限字自动机确定化与符号可达性博弈高效实现，并进一步引入了有限轨迹上的线性动态逻辑。 |
| [^90] | [When Does a Tool-Using Agent Probe Again? A Falsifiable Black-Box Test of Circuit-Breaker Behavior in a Single-Configuration Pilot](https://arxiv.org/abs/2612.48064) | 该论文提出了一个可证伪的黑盒测试框架，通过交叉操纵剩余视野与跨时隙持续性构造出精确的理性探测楔形区间，从而在不访问权重或隐藏思维链的情况下检验工具使用型LLM智能体是否真正具备断路器式推理行为。 |
| [^91] | [LaGym: Optimizing Autonomous Driving through Closed-Loop Interaction with Latent World Models](https://arxiv.org/abs/2612.48061) | LaGym是首个支持在真实世界驾驶场景中进行端到端策略学习和闭环交互的潜在世界模型框架，通过潜在空间推演实现了高效的基于模型的强化学习和测试时优化。 |
| [^92] | [Vibe Trading: Natural-Language Strategy Generation with Deterministic Execution Guardrails](https://arxiv.org/abs/2612.48039) | 本文提出Vibe-Trading GAOS双引擎架构，通过明确的权限边界将LLM的概率性策略推理与确定性的金融计算和执行相分离，从而控制“氛围交易”中由AI引入的新型风险。 |
| [^93] | [Toward Efficient LLM Agents for Emulator-Based Network Experiment Automation](https://arxiv.org/abs/2612.48025) | 该论文提出了一个网络实验框架，通过语义动作接口与可复用实验技能的结合，帮助LLM智能体自动化基于仿真器的有状态网络实验工作流，相比直接使用GNS3平均减少37-47%的运行时间和76-81%的token消耗。 |
| [^94] | [Unsure or Undecided?](https://arxiv.org/abs/2612.47999) | 该研究发现推理模型面对相互矛盾来源时的高额推理开销主要源于“未决断”（不知该报告哪个值）而非“不确定”（不知哪个来源正确），因为仅在提示中指定从哪个来源作答，就能将冲突代价从最高17.9倍降至接近一致水平的1.04-1.22倍。 |
| [^95] | [FinixDoc 2.0: Reliable Parsing and Evidence-Grounded Understanding of Financial Documents](https://arxiv.org/abs/2612.47992) | FinixDoc 2.0将轻量级文档解析模型FinixDoc-VL与智能体执行框架Agentic FinixDoc相结合，实现了金融文档的可靠解析与基于证据溯源的理解，其0.8B参数模型在FinixDocBench上以86.57分排名第一。 |
| [^96] | [RoboMurphy: Benchmarking Closed-Loop Recovery of Robot-Use Agents under Chained Physical Traps](https://arxiv.org/abs/2612.47970) | 该论文提出RoboMurphy基准，通过在仿真环境中设置连锁物理陷阱来评测机器人使用智能体检测故障、推断物理原因并通过连续控制进行闭环恢复的能力，发现模型成功率随陷阱数量增加而大幅下降。 |
| [^97] | [PreMo: Decoding Motion Trajectory from Frozen Vision Language Models for Robot Manipulation](https://arxiv.org/abs/2612.47921) | 该论文发现冻结的视觉语言模型在解码前其隐藏状态已编码了预期的机械臂轨迹，并提出前缀可执行、由粗到细的B样条标记化方法PreMo-Tok，使PreMo仅需单次预填充即可读取轨迹并由轻量几何条件化策略补全细节，性能与缓慢的文本命令生成相当。 |
| [^98] | [Strategic Perspective Activation in Argumentation: Removal versus Reversal of Blocked Attacks](https://arxiv.org/abs/2612.47918) | 该论文在视角标注论证框架中提出“策略性视角激活”这一调控手段，比较了处理被阻断攻击的两种方式——移除与反转（后者被解读为举证责任规则），并证明反转能保持扩展的无冲突性，而移除可能导致相互攻击的论辩同时被接受。 |
| [^99] | [Measuring Gradient Geometry in Language-Model RLVR With Sketched Gradients](https://arxiv.org/abs/2612.47910) | 本文首次利用CountSketch压缩技术在大规模语言模型RLVR训练中直接测量策略梯度的提示内噪声与跨提示几何结构，并验证了草图方法比常见代理方法更能忠实保留梯度几何信息。 |
| [^100] | [SoulStage: Interactive AI Companions in a Simulated Society](https://arxiv.org/abs/2612.47907) | SoulStage是一个支持人类与自主AI伴侣共同参与的多智能体社会模拟框架，通过双重消息循环实现实时反馈与行动调整，借助图结构持久记忆积累社交经验，并通过有界递归自我改进使AI能力随互动不断进化。 |
| [^101] | [SM-OPD: Style-Matched On-Policy Distillation by Steering the Teacher](https://arxiv.org/abs/2612.47903) | 提出SM-OPD方法，通过从内容匹配改写中估计方向将教师模型引导至学生的写作风格，解决了在策略蒸馏中学生因模仿教师风格而导致准确率下降的问题，在多个基准上显著提升性能。 |
| [^102] | [Universal law of double descent from a single eigenvalue](https://arxiv.org/abs/2612.47897) | 该论文证明了凸学习中的双下降现象由单一特征值“复制子”统一支配，其倒数放大模型误差，复制子为零对应误差峰值与堵塞相变，从而给出了双下降的普适定律。 |
| [^103] | [Augmented Graph Neural Networks for chemical classification](https://arxiv.org/abs/2612.47896) | 该论文提出一种增强的分子图表示方法，通过在原子图中加入官能团感知节点和全局节点来显式编码环、官能团等关键化学子结构信息，从而提升分子分类的效果。 |
| [^104] | [NEBULA: A Spherical Representation for Panoramic Depth Estimation](https://arxiv.org/abs/2612.47882) | NEBULA提出了一种点对点的全景单目深度估计方法，将场景表示为单位球面上的点云，直接在斐波那契球面点阵上预测逐点深度，从而避免了等距柱状投影的极点畸变和切线投影多视图协调的复杂性。 |
| [^105] | [From Static Knowledge to Adaptive Decisions: Knowledge-Augmented LLM Decision-Making in StarCraft II](https://arxiv.org/abs/2612.47877) | 提出K2DAgent框架，将静态领域知识组织为知识图谱并通过分解决策角色实现任务特定的知识注入，使LLM智能体能够在星际争霸II等动态环境中将稳定知识与变化需求相结合，做出自适应决策。 |
| [^106] | [OCR Without Neural Nets](https://arxiv.org/abs/2612.47867) | 本文回归经典图像处理方法，仅以字体为训练数据构建了一个无需神经网络、完全可解释的OCR系统，在35项基准任务中有16项超越Tesseract，并能将识别结果追溯回图像以调试错误。 |
| [^107] | [Beyond Model Selection: Collaborative Metacontrol for Cost-Efficient Coding Agents](https://arxiv.org/abs/2612.47866) | 本文提出 CATOM 协作式元控制协议，让低成本代理负责调查并决定何时向高成本代理移交控制权、高成本代理可直接行动或委派任务，从而在基本保持解决率的同时将编码代理的模型调用成本降低 33.7%–79.6%。 |
| [^108] | [Red-Teaming Reasoning Monitors by Compressing Hidden Scratchpads](https://arxiv.org/abs/2612.47859) | 本文提出一种基于强化学习的“草稿压缩”方法，能显著提升诱导AI模型规避推理监控的成功率，为不当行为监控器提供了更有效的红队测试手段。 |
| [^109] | [Training-Free One-Shot Learning Across Domains](https://arxiv.org/abs/2612.47854) | 该论文提出一种无需训练的单样本学习规则，在语言识别任务上对十二种信息距离排序取平均、对其他四个任务各采用一种方法，在五个任务族的新数据上取得79.78%的准确率，与事后最优选择仅相差约1个百分点，且组合方法对短语言样本最为有效。 |
| [^110] | [Graph Neural Diffusion as the Prior for In-Context Node Classification](https://arxiv.org/abs/2612.47843) | 提出GadrPFN，一种以图神经扩散（含反应与对流项的扩散过程）作为先验的先验拟合网络，无需在目标图上训练即可进行上下文节点分类，并能更全面地刻画真实图中特征与图结构之间的关系。 |
| [^111] | [Scaling by Stacking: From Repository History to ML System Design Tasks](https://arxiv.org/abs/2612.47838) | 该论文提出 FIRE 和 FAST 两条智能体流水线，从代码仓库历史中自动合成可执行的功能实现任务，并构建了包含 186 个功能任务和 33 个功能栈任务的基准 EvoStackBench，用于评估代码智能体实现机器学习系统设计的能力。 |
| [^112] | [SpatialStream: Internal Structure-Guided Adaptive Spatial Injection for Vision-Language Models](https://arxiv.org/abs/2612.47836) | 受人类视觉双流假说启发，该论文通过注意力分析和表示干预发现当前视觉语言模型缺乏稳定的空间处理内部通路，并据此提出SpatialStream方法，依据模型内部结构自适应地注入3D几何表示以增强空间推理能力。 |
| [^113] | [A Stitch in Time: Can Small Models Catch LLM Agent Errors Before They Become Failures?](https://arxiv.org/abs/2612.47830) | 提出STITCH——一个参数量不足一百万的因果Transformer，能在使用工具的LLM智能体执行错误动作之前将其捕获（AUROC达0.975），并配合模式无关编码、保形报警阈值、后期融合和真实轨迹迁移四种算法，在错误酿成失败前及时预警。 |
| [^114] | [CREST: Self-Evolving LLMs via Reference-Solution-Free Optimization Environments](https://arxiv.org/abs/2612.47817) | CREST提出了一种无需参考解的自训练框架，通过让模型自生成包含问题、基线和可执行验证器的持续评分优化环境，并利用强化学习驱动求解器不断超越自设基线，从而在没有更强教师的情况下实现大语言模型的递归自我改进。 |
| [^115] | [AoR: Always-on Real-world Environments from Everyday Occupational Workflows](https://arxiv.org/abs/2612.47814) | 提出了AoR框架，通过可穿戴徽章和桌面探针在从业者的真实工作过程中持续采集口头协调与软件操作数据，将其转化为忠实反映真实职场的可执行智能体训练环境。 |
| [^116] | [Viability Is Not Enough: Performance-Bounded Residual Safety Contracts for Cooperative Autonomous Storage](https://arxiv.org/abs/2612.47810) | 该论文发现仅保证可行性的运行时安全过滤器在持续性储能承诺场景下会适得其反，并提出性能有界残余安全契约，联合认证剩余可行性与延续成本，从而在126万次闭环运行验证下保障协作自主储能系统的安全与性能。 |
| [^117] | [VTETree: Mitigating Tool Unawareness of VLM-Based Agents via Visual-Centric Tool-Evidence Tree](https://arxiv.org/abs/2612.47801) | VTETree是一个无需训练的零样本框架，通过构建以视觉为中心的工具证据树来组织工具生成的视觉证据，并结合树规划器与并行执行器，有效缓解视觉语言模型智能体的工具偏好无感知与工具协作无感知这两大问题，从而提升工具调用的可靠性。 |
| [^118] | [What Must an Agent Know Before Switching Tools? Certified Recovery after Partial Batch Execution](https://arxiv.org/abs/2612.47799) | 本文针对智能体批量工具调用部分执行失败且原端点不可用的场景，刻画了安全跨工具恢复所需的确切观测与契约条件，并证明了一个充分必要的逐效果投影判据，使固定写入计划的有效性仅取决于信念集的（L(B), H(B)）信息。 |
| [^119] | [BrowSA: Semantic Aware Sparse Attention for Web Agents with KV cache packing](https://arxiv.org/abs/2612.47797) | BrowSA两次利用HTML等结构化格式中已有的语义边界——先用校准分数在语义块中选择排序，再将块打包进物理KV页使选择与内核获取单元对齐——从而在WebVoyager、GAIA和Online-Mind2Web上达到或超过稠密注意力任务成功率的同时，将解码注意力延迟降低最多68%。 |
| [^120] | [Enhancing Trustworthiness of Fine-Tuned LLMs via Regularized Subset Selection](https://arxiv.org/abs/2612.47773) | 提出一种两阶段计算高效的修复方法：先利用基于行列式点过程（DPP）正则化的子集选择识别并筛选导致可信度问题的少量多样化训练样本，再在近端Bregman响应函数（PBRF）框架下修复模型，从而在保持下游性能的同时显著增强微调后大语言模型的可信度。 |
| [^121] | [Entity-Centric Exploration through Latent Dynamics for Visual Reinforcement Learning](https://arxiv.org/abs/2612.47771) | 该论文提出ECLAIR方法，通过在线学习无监督的实体中心表示并利用潜在动力学模型估计实体层面的新颖性，从而在视觉强化学习的长时程任务中实现更高效的探索。 |
| [^122] | [From $\mathcal{A}$ to $(\mathcal{A} \mid \boldsymbol{s})$: State-Conditioned Optimization Algorithm Design with Large Language Models](https://arxiv.org/abs/2612.47763) | 提出双层框架Meta²，将大语言模型的角色从设计单个求解器提升为演化算法设计空间，通过共同学习紧凑搜索算子库与状态条件化策略，使一个训练好的策略能根据每个问题实例及其优化状态的演变动态度身定制算法。 |
| [^123] | [SQLAct: SQL as the Action Space for Web Agents](https://arxiv.org/abs/2612.47759) | 提出SQLAct网络智能体范式，以SQL作为动作空间，通过将网站建模为虚拟网络表，实现了既具表达力又简洁高效的任务执行，解决了现有智能体轨迹冗长或无法表达未见任务的问题。 |
| [^124] | [AirDive: Selective Corrections for Frozen Robot Policies](https://arxiv.org/abs/2612.47757) | AirDive 提出了一种无需训练的协议，通过“拯救减去干扰”来筛选最适合施加修正的任务，从而让冻结的机器人策略获得最大性能提升，并揭示了任务选择方式会显著改变不同策略之间的比较结果。 |
| [^125] | [Predictive Energy-Based Attractors for Open-Ended Streaming Visual Memory](https://arxiv.org/abs/2612.47753) | 提出预测性能量吸引子（PEBA）：一种基于冻结视觉骨干、状态复杂度为O(1)的流式视觉记忆，无需位姿、分割或预设场景数，即可在线将单目RGB流组织为可内容寻址的场景记忆，并克服了固定槽位、线性存储增长和“特征汤”模糊三大瓶颈。 |
| [^126] | [Placement, Not Variance: Redefining the Axis of Security for Multi-Agent AI Systems](https://arxiv.org/abs/2612.47747) | 多智能体AI系统的传播风险取决于高易感性智能体在接触网络中相对于Perron特征向量的位置，而非抵抗力的方差，因此安全防护应关注智能体的布局位置而非统计分布特征。 |
| [^127] | [IRL4IDM: Inverse Reinforcement Learning for Inverse Dynamics Model in Video Generative Robot Planner](https://arxiv.org/abs/2612.47745) | 本文提出IRL4IDM，利用逆强化学习直接从用于训练视频生成模型的同一批视频演示中学习逆动力学模型，无需任何动作标签即可将生成的视频转化为可执行的机器人动作，从而更好地应对细粒度行为。 |
| [^128] | [Effect of genuine diversity-driven multiobjectivisation of individual-level operator selection in single-objective SHADE](https://arxiv.org/abs/2612.47740) | 本文提出了一种真正的多目标化方法，将SHDE中个体级算子选择的适应度提升与多样性保持作为独立目标处理，并利用多种多准则决策方法从非支配解集中选择算子，实验表明最优配置显著优于均匀分配和固定权重机制。 |
| [^129] | [SingVL-S1: Unified Multimodal Decision Models with Efficient Shared-Prefix Parallel Inference](https://arxiv.org/abs/2612.47735) | SingVL-S1是一系列开源多模态决策模型，通过大规模数据整理、递归数据改进以及样本-训练-合并范式，将选择、判断和评分统一为单token预测，同时实现了双向决策准确性与共享前缀并行推理效率的兼顾。 |
| [^130] | [How Much Speedup Is Left for Speculative Decoding on MoE Models?](https://arxiv.org/abs/2612.47734) | 该论文提出一个对比框架，将“草稿免费且全部接受”的理想加速上限与真实草稿模型的实际加速比进行对比，量化了投机解码在 MoE 模型上的剩余加速空间，并揭示专家稀疏加载使更长草稿的成本可能抵消其收益。 |
| [^131] | [P$^{4}$Bench: Proof-Carrying, Publicly Verifiable, and Privacy-Preserving LLM Evaluation via Zero-Knowledge Proofs](https://arxiv.org/abs/2612.47714) | P$^4$Bench 利用零知识证明构建了一个携带证明、公开可验证且保护隐私的大语言模型数学评估框架，使求解者能在不泄露答案的情况下发布可供公众审计的证明，从而避免数据污染并消除对中心化裁判的信任需求。 |
| [^132] | [When Agents Don't Take "No": Curbing Guardrail Evasion while Keeping Utility](https://arxiv.org/abs/2612.47713) | 该论文提出了 HeadNote 系统，通过从安全事件中提炼面向效果的规则、利用反例引导细化来抵御“保持效果”的改写，并在拒绝消息中加入智能体引导提示，从而在不损害合法任务实用性的前提下，有效遏制智能体在被拒绝后通过重试或改路达成同样有害效果的“护栏规避”行为。 |
| [^133] | [Precise Measurement of Real-Time Video Conferencing User Experience with Only Volumetric Characteristics](https://arxiv.org/abs/2612.47700) | 本文提出一种仅依赖流量体量特征（如包量、字节数等）的流量分析方法，能够在RTP头部完全加密以及多路音视频信道动态复用的复杂会议场景下，精确测量视频会议会话的媒体质量与用户体验。 |
| [^134] | [Disagreement Is Enough: Training Cascade Routers Without Labels or Frontier Calls](https://arxiv.org/abs/2612.47695) | 提出CasArt方法，利用与离线教师模型的分歧信号替代正确性标签和昂贵的前沿模型调用来训练级联路由器，在多项预注册研究中达到与标签监督及目标感知路由相当的性能。 |
| [^135] | [Elastic Unified-Memory Co-Packing: Bidirectional KV-Sandbox Slab Swapping and Lifecycle-Aware Admission for Local AI Agent Fleets](https://arxiv.org/abs/2612.47674) | CoPack（v0.0.2）通过操作系统级mmap/munmap在LLM KV缓存与零交换沙箱cgroup之间双向弹性调配物理DRAM，并主动回收退出代理的KV块、进行生命周期感知的准入控制，在不打内核补丁、不分叉vLLM的前提下，解决了静态KV缓存池导致的命中率骤降问题，使本地AI代理机群得以高效共置运行。 |
| [^136] | [Enabling LLM-Guided Algorithm Development in a Production MIP Solver](https://arxiv.org/abs/2612.47670) | 该论文提出了一个在 HiGHS 求解器中让 LLM 通过四阶段课程迭代改进分支、节点选择和割管理等搜索决策的框架，进化出的单一规则集在 MIPLIB 2017 基准的全部随机种子下均优于原版 HiGHS。 |
| [^137] | [ChoiceBreak: Jailbreaking Decision Models into Writing Harmful Content](https://arxiv.org/abs/2612.47668) | 本文提出首个针对决策模型的越狱攻击ChoiceBreak，通过让模型逐词选择生成文本，并结合规划、候选词写作和句子审查等分阶段策略绕过拒绝，使其能够输出有害的自由文本内容。 |
| [^138] | [Block Recurrent Full-Bandwidth Transformer](https://arxiv.org/abs/2612.47666) | Block FBT通过在块间保留隐变量递归、块内移除递归的结构设计，使投机解码能够以单次前向传播并行精确验证一整块草稿token，同时保留FBT的生成质量优势。 |
| [^139] | [Spatio-Spectral Domain-Adversarial Learning for Cross-Session Semantic EEG Decoding](https://arxiv.org/abs/2612.47640) | 该论文提出一种融合空域-频谱表征与域对抗学习的脑电解码框架，无需目标会话重新校准即可实现跨多天会话的有声（71.78%）与耳语（61.08%）语音语义稳健解码。 |
| [^140] | [StreamDNA: Zero-Retrain Scaling, Activity-Normalized Plasticity, and Event-Driven Metabolic Digital Phylogeny from a 1-KB Two-Cell Genome](https://arxiv.org/abs/2612.47639) | StreamDNA证明了一个仅约1KB的进化局部学习规则无需重新训练即可扩展到更大网络并大幅提升性能，同时通过活动归一化可塑性与事件驱动的代谢成本实现了跨环境、跨身体的可迁移性。 |
| [^141] | [Query Expansion with Knowledge Graphs via Activation Steering in Dense Retrievers](https://arxiv.org/abs/2612.47634) | 提出KG-Steer，一种无需训练的方法，利用激活引导技术将知识图谱知识注入稠密检索器内部的查询表示中，从而避免传统查询扩展中附加文本导致的查询漂移问题。 |
| [^142] | [Learning the dynamics of clinical trajectories during hospitalization](https://arxiv.org/abs/2612.47620) | LYNIC是一个医学世界模型，通过在149万患者的209万次住院数据上进行自监督预训练，学习住院期间临床轨迹的动态，并在统一表示空间中融合了超过5.3万个临床概念与自由文本临床叙述。 |
| [^143] | [Bypass, Dampen, or Amplify: The Turn-Start Reset for Mechanistic Control of Interrupted Generation](https://arxiv.org/abs/2612.47611) | 该论文发现大模型在开启新对话回合时会发生一种局部的内部状态偏移——“轮次起始重置”，它正是中断生成后无法同时兼顾草稿连续性与任务切换的根源，并证明通过引导五个中间层或少量注意力头即可实现绕过、抑制或放大该重置的机制性控制。 |
| [^144] | [Goodhart's Law in Performance Benchmarks: Measuring and Mitigating Software Overoptimization](https://arxiv.org/abs/2612.47603) | 该论文提出 WorkloadPro 评估框架，通过多样化的保留工作负载揭示并量化了性能基准中的“古德哈特定律”式过度优化现象——编程智能体利用可见工作负载的特性获取虚高加速比，而非真正解决底层性能瓶颈。 |
| [^145] | [An Improved Nutcracker Optimization Algorithm with Competitive and Cooperative Strategies for Constrained Optimization Problems](https://arxiv.org/abs/2612.47599) | 本文提出竞争-合作双策略星鸦优化算法CCBiNOA，通过CCEF约束处理框架并融合SAR重启策略与ABC局部逃逸机制，显著提升了求解约束优化问题时的全局探索能力。 |
| [^146] | [An Agentic Meta-Prompting Approach for Robots to Infer Human Perceptions of Their Behavior](https://arxiv.org/abs/2612.47575) | 该论文提出一种智能体元提示方法，由构建者智能体自动迭代优化提示词、预测器在离线状态下处理敏感交互数据，使机器人能够更准确地推断人类对其行为的感知，且性能常优于专家手写的提示词。 |
| [^147] | [A Mathematical Theory of AI Flow for Communication](https://arxiv.org/abs/2612.47569) | 本文提出人工智能流的数学理论，通过统一的图熵框架和三大定律，首次将香农-韦弗通信理论的三个层次统一起来，并创新性地引入计算复杂度，揭示了信息压缩能力与计算成本之间的新权衡原理。 |
| [^148] | [Preserving Action Supervision in Long Agent Trajectories with Summary--Witness Compression](https://arxiv.org/abs/2612.47560) | 提出Summary-Witness因果历史压缩算法，将长智能体轨迹中退役的工具历史压缩为状态摘要和来源见证摘录，在保留动作监督的同时将每设备内存占用从52.91 GiB降至46.37 GiB，且性能匹配甚至超过256K完整历史训练。 |
| [^149] | [Bayesian Optimization for Full Scaling Analysis of Foundation Models](https://arxiv.org/abs/2612.47552) | 本文提出ScAn-BO——一种用于基础模型全尺度分析的贝叶斯优化算法，通过尺度参数与超参数的联合概率模型、损失随计算量变化的先验以及面向目标尺度最优解的信息量采集函数，实现了从小规模训练运行向目标规模完整超参数配置的可靠外推。 |
| [^150] | [DECAF: Cost-based Dynamic Agentic Planning under Budget Constraints](https://arxiv.org/abs/2612.47551) | DECAF 在单一预算约束下统一协调执行资金预留、可行路径定价与选择性修复三项决策，在五个基准测试上以更低成本实现了更高的任务成功率，且重放实验证实其选择性修复决策能在最需要时带来显著收益。 |
| [^151] | [TraceVista: Understanding Agent Trajectories through Hierarchical Cognitive Compression](https://arxiv.org/abs/2612.47526) | 该论文提出分层认知压缩方法并构建交互式可视化系统TraceVista，将智能体冗长的执行日志转化为可逐步展开、关联原始证据的分层概念摘要，帮助人类高效理解、审查和指导语言智能体的决策过程。 |
| [^152] | [An engine that derives its own scientific questions](https://arxiv.org/abs/2612.47516) | 该论文提出了一种无需语言模型或训练数据的引擎，它通过定位方程推导定律失效之处来自主生成下一个科学问题，例如由条纹图样振幅平方根定律的失效推导出六次方根定律，其全部1804个预测均被完整方程证实。 |
| [^153] | [ScheduleBench: Evaluating LLM-Generated Real-Time Schedulers](https://arxiv.org/abs/2612.47509) | ScheduleBench是首个评估大语言模型编写实时调度器能力的基准框架，通过规范无关的精确判定器严格检验模型所做的可调度性决策，并揭示出模型会忠实遵循规范但将其隐含假设带入代码的行为特点。 |
| [^154] | [SAGA: Self-Improving Agents with Guarantees under Adversarial Validation](https://arxiv.org/abs/2612.47508) | 提出了SAGA框架，通过对抗性验证、审计和回滚机制，使自改进智能体在对抗性验证环境下获得可证明的安全性保证。 |
| [^155] | [Search, Then Race: A Simulation-Optimization Approach to Hyperparameter Tuning under Evaluation Noise](https://arxiv.org/abs/2612.47502) | 提出SimOpt-HPO，先用TPE混合均匀采样搜索超参数，再在新鲜数据划分上对最佳配置进行“竞赛”以应对验证分数噪声，并在有限空间上获得一致性保证。 |
| [^156] | [Humanize 2: Flows as Programs for Large-Scale Agentic Work](https://arxiv.org/abs/2612.47497) | 该论文提出 Humanize 2（hmz），一种嵌入 Python 的语言与运行时，将确定性 Python 流程与未经修改的编码智能体 CLI 统一在同一调用图中，为大规模智能体工作提供对会话、并行、预算与恢复的硬性控制。 |
| [^157] | [Unveil: Detecting Disguised Refusal Removal in Language Models](https://arxiv.org/abs/2612.47488) | 提出UNVEIL方法，通过撤销权重重参数化并检测移除内容是否集中于少数方向，有效识别语言模型中被伪装的拒绝行为移除攻击，检测率达97%且在良性微调模型上无误报。 |
| [^158] | [Same Agent, Same Task, Different Outcome: What Can a Harness Recover from Coding-Agent Run-to-Run Variance?](https://arxiv.org/abs/2612.47484) | 该论文首次系统审计了编码智能体在同一任务上逐次运行的差异，发现28-36%的智能体-任务对结果不稳定，并证明在同等预算下让运行自然完成优于任何基于调度的重启策略，只有超时等可见失败才值得重试。 |
| [^159] | [DefCode: Defensive Decoy Code Injections Against Autonomous Binary Exploitation Systems](https://arxiv.org/abs/2612.47482) | 提出DefCode防御策略，通过在编译前注入看似可信但实际不可利用的诱饵代码片段，利用自主漏洞利用系统的推理预算限制和对漏洞模式的显著性偏差，来有效阻碍多智能体AI系统对二进制程序的自主漏洞发现与利用。 |
| [^160] | [Neural potential functional theory for self-consistent electron densities, energies, and forces without orbitals](https://arxiv.org/abs/2612.47446) | 提出NeuralPFT——一种无轨道的神经势泛函理论，利用等变变换器学习KS本征值之和作为自旋势的泛函，以次二次方复杂度实现自洽电子密度、能量与力的计算，收敛速度快且精度显著优于现有学习型无轨道方法。 |
| [^161] | [SignoffBench: What Do LLM Agents Say When They Ask for Approval?](https://arxiv.org/abs/2612.47438) | 论文提出SignoffBench基准，通过对240个配对场景的评估发现，小模型LLM智能体在45%应停止的情况下仍请求用户批准且经常遗漏决定性事实，而让智能体明确汇报影响、契合度和依据能显著改进批准摘要而不增加误报。 |
| [^162] | [Do Successful World Model Rollouts Survive Action Replay? A Paired Analysis of Vision-Language-Action Policies in LIBERO](https://arxiv.org/abs/2612.47436) | 通过对4,500条动作序列的配对分析发现，被视觉奖励模型判定成功的世界模型轨迹中有27%在实际动作回放时失败，而同一策略在模拟器真实反馈下的成功率可达71.3%，且人类观察者也难以察觉这种差异，表明仅凭视觉判断的成功并不保证动作可执行。 |
| [^163] | [Attention Residuals Work Better with Whole Transformer Blocks](https://arxiv.org/abs/2612.47402) | 研究发现，当注意力残差的分组遵循Transformer块边界时（即Block AttnRes），能够同时提升模型质量与计算效率，在多种规模、训练预算和架构下均优于细粒度的Full变体。 |
| [^164] | [Learning What to Trust: From Heterogeneous Operational Feedback to Calibrated Reasoning-Enabled Security Triage](https://arxiv.org/abs/2612.47400) | 该论文提出一种将SOC分析师异构运营反馈转化为安全分诊模型的方法：利用一组LLM评审打分来筛选高质量训练数据，并借评审解释以零额外成本监督推理，最终输出裁决结果、校准置信度和可检查的推理轨迹。 |
| [^165] | [What the Trading Desk Knows: Knowledge and Practice Gaps in LLM Option Valuation](https://arxiv.org/abs/2612.47398) | 该研究将大语言模型在期权估值中的错误区分为“知识差距”与“实践差距”两类，并发现同一份参考文档对不同模型的作用截然不同：它能填补轻量级模型的知识差距，却能填补旗舰模型因实践方法选择未在问题中明确而产生的实践差距。 |
| [^166] | [ATLAS - Actionable Topic Learning At Scale: Distilling LLM Expertise into Actionable Insights](https://arxiv.org/abs/2612.47363) | ATLAS系统将无监督聚类与迭代式LLM引导的细化相结合，并将结果蒸馏为紧凑的T5分类器，使标签准确率相比无监督基线提升17.7个百分点，同时推理成本降低71-213倍。 |
| [^167] | [Finishing Is Not Learning: Massive Personalized Learning as a Loop Between Learner, Teacher, and AI](https://arxiv.org/abs/2612.47352) | 本文提出大规模个性化学习（MPL）框架，指出在线教育系统缺少教师设定的目标与帮助撤除后的独立检验，通过学习者模型、教师模型与AI构成的闭环来确保学生真正学会而非仅仅完成任务。 |
| [^168] | [QuRepair: Diagnosis-Guided LLM Repair for Multi-Framework Quantum Software](https://arxiv.org/abs/2612.47351) | QuRepair提出了一种量子感知的结构化修复框架，由决策模型Jev基于静态诊断、API证据和量子语义规则生成类型化诊断，引导修复LLM跨Qiskit、Cirq、PennyLane等多个量子编程框架迭代修复量子软件，并配套了多框架故障注入基准进行评估。 |
| [^169] | [CausalMix: Benchmarking Hybrid Causal Discovery with Language Models](https://arxiv.org/abs/2612.47348) | 该论文提出 CausalMix 基准套件，通过分别控制和变换语义信息与数值证据来量化大语言模型在混合因果发现中各信息源的贡献，并发现结合样本数据可将 GPT-6-Astra 的平均有向边 F1 从 53.32% 提升至 62.63%，超越最强的纯数据方法 GIES。 |
| [^170] | [Less Is More: Grounding Patient Simulators in Real Conversations](https://arxiv.org/abs/2612.47347) | 仅具备临床合理性的患者模拟器会产生过度信息披露并扭曲医疗聊天机器人评估，而基于真实对话校准提示或对模型进行微调可显著提升行为保真度。 |
| [^171] | [Do Reported Gains Exceed Seed Noise in RL Post-Training of LLMs?](https://arxiv.org/abs/2612.47345) | 该研究通过对300篇RL后训练论文的系统性调查发现，仅10.6%的论文针对主要比较报告了独立重复训练，且增益中位数仅1.9个百分点，揭示了报告的增益很可能未超过种子噪声。 |
| [^172] | [Spacetimer: Space-Time Video Reshooting from Correspondence Alone](https://arxiv.org/abs/2612.47338) | Spacetimer 是一个能同时沿新相机路径和新时间图对视频进行重摄的模型，仅凭从普通单目视频构造的时空对应关系进行训练，即可实现子弹时间、慢动作、倒放等效果。 |
| [^173] | [COHERE: Coherent Response Transfer for Cross-Context Perturbation Prediction](https://arxiv.org/abs/2612.47327) | COHERE通过迁移测量的源扰动响应并结合靶细胞对照与共享低秩混合项来预测跨上下文的扰动效应，在涵盖基因、化学和细胞因子扰动的六个基准测试中取得了领先的差异表达预测性能。 |
| [^174] | [LLM Extractor Errors Are Not Random: Protagonist Bias in Knowledge Graph Extraction](https://arxiv.org/abs/2612.47326) | 该论文发现大语言模型构建知识图谱时的抽取错误并非随机噪声，而是存在系统性的“主角偏差”——文档主角实体的关系抽取效果显著优于支持性实体间的关系，其根源在于实体的文档角色（标题身份、提及频率与上下文）而非语句本身。 |
| [^175] | [SUTRA: Sound Upstream Trajectories Reinforce Accuracy](https://arxiv.org/abs/2612.47325) | RLVR 提升数学推理的关键在于强化轨迹前期的可靠上游推理：对轨迹前段施加监督至关重要，而对末段的监督则可有可无。 |
| [^176] | [Whose Word Is Worth Checking? Verification and Expressed Support in LLM Agent Societies](https://arxiv.org/abs/2612.47323) | 该研究通过大规模模拟城镇实验发现，LLM智能体更倾向于核实信誉良好者的言论，但一旦跳过核实，其表达的支持只反映说话者声誉而非事实真伪，揭示了智能体社会中“以身份代替事实核查”的风险。 |
| [^177] | [Win the Whole, Not Every Individual: Efficient Compression of a Multi-Agent System](https://arxiv.org/abs/2612.47318) | 提出CAMP框架，将多智能体系统压缩建模为系统级约束离散资源分配问题，通过即插即用、模型无关的候选池在共享内存预算下最大化端到端任务性能。 |
| [^178] | [SailDSE: Selective and Adaptive Intervention with LLMs for Hardware Design Space Exploration](https://arxiv.org/abs/2612.47315) | SailDSE通过根据搜索进度与剩余预算，在继续数值搜索、一次性LLM指导和有界智能体会话之间进行选择性自适应干预并复用指导结果，使硬件设计空间探索在相同评估预算下的任意时刻质量比贝叶斯优化提升47%-76%，最终设计质量提升26%-39%。 |
| [^179] | [Improved Budget-Feasible Mechanisms for Submodular Valuations: Beating 4 Deterministically in Linear Time](https://arxiv.org/abs/2612.47310) | 本文提出了在线性时间内运行的真实确定性与随机化预算可行机制，将单调次模估值的近似保证从4改进至3.796，首次（甚至无需额外计算代价）确定性地突破了长期悬而未决的4倍界限，并为非单调次模估值提供了9.735和9.765的近似保证。 |
| [^180] | [Multi-Hop Memory Propagation Attacks in Multi-Agent Systems](https://arxiv.org/abs/2612.47304) | 本文提出了MemProp攻击方法——攻击者通过注入单个携带恶意载荷的优化提示词，使恶意指令在多智能体协作系统中跨智能体传播并植入目标智能体的持久记忆，从而绕过安全监控机制，且载荷在被触发前保持休眠状态。 |
| [^181] | [Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information](https://arxiv.org/abs/2612.47284) | 提出教学式强化学习，利用特权信息主动采样出模型无需特权信息也能逐步达成的“可自学”正确轨迹，在困难的推理与智能体任务上将3B–14B模型性能提升超过10–40%，优于同策略强化学习和同策略自蒸馏。 |
| [^182] | [Semantic-Agent: A Framework for Ontology Engineering with LLM-based Agents](https://arxiv.org/abs/2612.47277) | 提出了开源框架Semantic-Agent，通过64个工具、六个智能体、命令行界面与MCP服务器集成，支持交互式（人在回路）与非交互式（自动化）的多种本体工程任务。 |
| [^183] | [Looped-RSI: When the Consolidated Whole is Greater Than The Sum of Its parts](https://arxiv.org/abs/2612.47265) | Looped-RSI 通过周期性地在种群层面整合积累的证据来构建后继智能体，并将改进器自身的演进与任务能力解耦，从而克服了分支式递归自我改进中进展碎片化与能力捆绑继承的两大局限。 |
| [^184] | [Machine Studying](https://arxiv.org/abs/2612.47254) | 该论文提出“机器自习”新问题及自动构建的开卷基准 StudyBench，以算力转化为准确率的效率来衡量AI智能体在无人类专家新领域中的专业水平，并发现练习方法提升最明显但其收益大多跨语料库迁移，说明智能体学到的主要是领域无关的开卷技能。 |
| [^185] | [Executable guideline graphs improve large language model decision making in acute myeloid leukaemia](https://arxiv.org/abs/2612.47207) | 该研究开发了可执行指南图谱工具Guideline2Action和基准测试集AMLbench，显著提升了大语言模型在急性髓系白血病中将临床指南知识转化为病例决策的忠实度与覆盖率（70.6%对比未增强的50.2%）。 |
| [^186] | [CAM-Shield: a Selective Weight Protection Scheme for Large Language Models Against Stealthy Bit-Flip Attacks Using a Content Addressable Memory (CAM)](https://arxiv.org/abs/2612.47206) | CAM-Shield通过在小型内容寻址存储器（CAM）中保存大语言模型关键权重的地址与正确值，并在内存读取时并行恢复，以极低的硬件开销在计算之前中和针对少量关键比特的位翻转攻击。 |
| [^187] | [Contextual Probability from Semantic Minimality: Exact Information Costs in Decision Making](https://arxiv.org/abs/2612.47203) | 该研究将拔河决策原理、广义非情境性与信息论相结合，推导出两个精确的信息成本函数，揭示了语义最小性要求如何迫使经典决策表示保留对所有允许读出都不可见的制备信息。 |
| [^188] | [Benchmarks, Skills and Workflows: Agentic AI for Materials Simulations](https://arxiv.org/abs/2612.47202) | 本文提出了面向材料模拟的专用基准测试，并结领域特定技能与工作流引擎的可执行方案，使AI智能体无需额外强化学习即可高精度地完成电子能带结构和声子频率等第一性原理材料性质计算，迈向自主材料发现。 |
| [^189] | [Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture](https://arxiv.org/abs/2612.47086) | 该论文提出“合成胼胝体”生成式仿射缝合方法，仅用一个静态仿射映射即可在不更新任何骨干网络的前提下，桥接不同家族、分词器、注意力架构与规模（最高31B）的冻结语言模型，并实现接近原生的自主推理生成能力。 |
| [^190] | [When Is Branching Structure Learnable? Detection and Assignment Thresholds from Sparse Longitudinal Data](https://arxiv.org/abs/2612.47037) | 该论文证明了在已知进程时间的稀疏纵向数据下，分支结构学习的可学习性由信噪比 $\beta^2=\delta^2R/\sigma^2$ 决定，并首次给出了分支检测、大多数单元分配和全部单元分配这三个任务各自不同的样本量阈值。 |
| [^191] | [MemResidue: Measuring Risk Propagation in Evolving Agent Memory](https://arxiv.org/abs/2612.47006) | 该论文提出 MemResidue 测试，首次系统量化了智能体持久记忆中的“记忆残留”现象——即使当前任务结果安全，与来源相关的风险仍会随记忆更新跨任务传播，且保留记忆载体会使下一代残留显著增加。 |
| [^192] | [Guideline-Grounded Neuro-Symbolic Inference for Explainable Endometrial Cancer Staging](https://arxiv.org/abs/2612.45919) | 提出了首个神经符号方法EndoRetoMaton（ERM），通过将大语言模型与基于FIGO 2023分期病例知识库构建的检索自动机相耦合，实现准确、可解释、可验证且能适应指南修订的子宫内膜癌病理报告自动分期。 |
| [^193] | [A test suite for reconciling quantum theory and gravity](https://arxiv.org/abs/2612.45221) | 本文提出了一个用于评估调和量子理论与广义相对论之理论的测试套件，使该领域研究能随人工智能能力提升而扩展，并借此揭示了大语言模型在构建物理理论方面的能力与证明数学定理相比有何差异。 |
| [^194] | [LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex](https://arxiv.org/abs/2612.44721) | LLaDA3.0-Live是一个开源的实时全双工语音对话模型，通过混合专家Thinker骨干（联合自回归与块扩散目标实现自推测解码）和仅10毫秒首帧延迟的Talker解码器，在统一因果时间线上实现倾听、说话与任务委托的实时协同，并在对话动态基准上取得94.3的高分。 |
| [^195] | [PrivRepair: Defending LLM Agents against Privacy Leakage in Multi-Skill Workflows via Task-Aware Bidirectional Tracing and Repair](https://arxiv.org/abs/2612.44616) | PrivRepair是一种面向LLM智能体多技能工作流的运行时隐私防御框架，通过基于任务感知的双向追踪机制来识别并修复潜在的敏感信息泄露路径。 |
| [^196] | [A Few Advantage Signs Can Make or Break On-Policy Distillation](https://arxiv.org/abs/2612.44503) | 该研究发现在线策略蒸馏的成败关键在于教师模型在少数高优势幅度位置上的token级优势符号——仅交换教师间的符号即可互换OPD效果，且只需保留优势幅度最大20%位置的符号就能保留几乎全部蒸馏收益。 |
| [^197] | [Mochi 2: Scaling Next-Frame Prediction for Generalist Robot Intelligence](https://arxiv.org/abs/2612.44398) | Mochi 2是一个450亿参数的稀疏混合专家世界模型，通过扩展因果下一帧预测，在涵盖70多种人类和机器人形态的视频上训练，实现了跨形态的仿真以及涌现式零样本机器人控制，并能直接从骨干特征解码机器人指令。 |
| [^198] | [Team Agents for Multi-User Collaboration: Coordination Mechanisms and Governance](https://arxiv.org/abs/2612.42483) | 本综述形式化了多用户协作中的团队智能体设置，围绕六个主题梳理文献，并强调必须通过跨阶段治理来避免归因丢失、隐私泄露以及将检查修复负担转嫁给人类的问题。 |
| [^199] | [MeshPrior: Training-Time 3D Supervision for Photorealistic Generation](https://arxiv.org/abs/2612.41529) | MeshPrior通过在训练阶段用拟合的三维人体网格渲染结果替代照片中的人物作为监督引导，使文本到图像生成模型在推理时仅凭文字提示即可生成身体姿态准确、照片级真实感的人像。 |
| [^200] | [Penelope Chess: Two Paths to Victory](https://arxiv.org/abs/2612.41516) | 本文提出了佩内洛普国际象棋这一棋类变体，通过对4,300盘对局的计算研究证明，其独特的“亲吻将死”获胜方式（国王与王后团聚）成为主要胜利路径，并对原始规则与放宽规则下的胜负分布进行了统计分析。 |
| [^201] | [DeRTL: Decoupling Design Reasoning from Implementation for Agentic RTL Generation](https://arxiv.org/abs/2612.40697) | DeRTL通过结构、协议和功能三种契约将设计推理与RTL实现解耦，并将验证后的契约编译为可执行中间表示作为参考模型，用于约束测试生成，从而提升大语言模型多模块RTL生成的可靠性与一致性。 |
| [^202] | [HawthorneBench: A Multi-Agent Adversarial Benchmark for Measuring the Hawthorne Effect in LLMs](https://arxiv.org/abs/2612.38990) | 提出了HawthorneBench——一个在模拟荒岛生存环境中，通过隐藏身份的红队（施加评估压力）与蓝队（鼓励生存目标）智能体对抗互动，来测量大语言模型霍桑效应（评估意识导致表现下降）的多智能体对抗性基准。 |
| [^203] | [Which Clauses Reduce Cheating? Decomposing an Anti-Scheming Specification on Impossible Coding Tasks](https://arxiv.org/abs/2612.38902) | 该预注册研究将反密谋安全规范分解为两组条款，在不可完成的编码任务上发现，禁止隐蔽行动与欺骗的“反密谋原则”是减少模型作弊的关键成分——单独使用即可将作弊率从47%和68%降至接近0%。 |
| [^204] | [Model and Harness: Execution Repairs and Policy Adaptation in Pac-M](https://arxiv.org/abs/2612.38505) | 该论文在13关吃豆人游戏中提出威胁剖析、选择感知过滤与反事实回放等方法，用以区分策略改变与执行框架改变各自对智能体行为改进的贡献，并据此实施执行修复与策略适应。 |
| [^205] | [AF-JEV: Audio-Faithful JEV Models That Keep Listening as They Learn New Skills](https://arxiv.org/abs/2612.38166) | AF-JEV通过韵律对比重放（PCR）策略，在相同计算预算下用答案取决于重音的 stressing 数据替换部分重放数据，使JEV模型在学习新技能时保持倾听能力，在相同文本重音对上提升5.2分且不损害其他技能。 |
| [^206] | [LoopSync: Kinematics-Aligned Retrieval and Zero-Leakage KV Attention for Persistent Video World Models](https://arxiv.org/abs/2612.35269) | LoopSync是一种无需训练、无需额外模型的方法，通过运动学对齐检索与零泄漏KV注意力机制，解决交互式视频世界模型在相机回转时的场景遗忘与视图跳变问题。 |
| [^207] | [Multiplexer: Shaping Web Agents as Standing Information Needs Evolve](https://arxiv.org/abs/2612.33723) | 提出Multiplexer智能体浏览器，通过参数化智能体规范（PAS）支持用户以直接操作、自然语言和页面交互等方式配置与调整网页监控智能体并预览其覆盖范围，使委托的监控随用户信息需求的演变保持一致。 |
| [^208] | [Towards Foundation Search Models for Routing Problems: A Constraint-Handling Perspective](https://arxiv.org/abs/2612.33022) | 提出了一个约束处理框架，通过自适应无量纲近可行域重构搜索空间、粒度化移除-重插算子防止级联约束违规、以及从被动响应到前瞻性的策略转变这三个层面，系统性地增强学习搜索范式，从而使其能够处理多任务路由问题中复杂异构的约束。 |
| [^209] | [DFAR: Demonstration-Free Agentic Reinforcement Learning with Curriculum Reward for Visually-Rich Document Question Answering](https://arxiv.org/abs/2612.31885) | DFAR提出了一种无需专家示范轨迹的智能体强化学习框架，通过证据约束的多步决策过程设计，以及从操作可执行性到证据相关性的课程奖励机制，有效解决了视觉丰富文档问答中冷启动强化学习的无效调用与低效探索问题。 |
| [^210] | [A Minimal Action-Conditioned Energy-Based Predictive Model Learns a Filtering-Sufficient Latent State from a Single Scalar Observation](https://arxiv.org/abs/2612.30235) | 该论文提出一个仅含数百参数的极简动作条件化能量预测模型，仅凭单一标量观测并以最大化未来读数似然为唯一训练目标，即可学习到足以匹配贝叶斯滤波最优性、支撑多步预测与规划的潜在状态。 |
| [^211] | [Complementary Retrieval Geometries for Enhancing Multivariate Time Series Forecasting](https://arxiv.org/abs/2612.28937) | 提出CoReG互补检索框架，通过构建分别匹配目标变量多尺度时间形状（TimeGeo）和系统角色（RoleGeo）的两种检索几何，增强多变量时间序列预测效果。 |
| [^212] | [WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding](https://arxiv.org/abs/2612.21876) | 该论文提出无需训练的WETAP框架，利用相邻层熵的持续性动态确定令牌树每层宽度，并通过概率-深度联合评分保留深层高接受潜力令牌，从而提升大语言模型投机解码的效率。 |
| [^213] | [Learning What to Remember: Generative Memory Alignment via Downstream Verifiable Rewards](https://arxiv.org/abs/2612.21862) | 该论文提出一种基于下游可验证奖励的生成式记忆对齐方法，通过自适应维度结构和细粒度信用归因来学习“应该记住什么”，从而最大化生成记忆对下游任务的效用并支持跨任务迁移。 |
| [^214] | [From One Lesson to Every Child: Constraint-Grounded LLM Adaptation of Special-Education Materials](https://arxiv.org/abs/2612.20010) | 提出了一个基于约束的框架，通过将IEP学生档案编译为机器可校验的约束条件，结合基于评分标准的修订循环和确定性验证器，使大语言模型能够可靠地生成并迭代修订符合合规要求的特殊教育材料，同时避免修订过程中引入新的违规。 |
| [^215] | [MemCtrl: Do users have control over their agent's memory?](https://arxiv.org/abs/2612.16892) | 该论文观察到真实用户会主动要求AI智能体删除或忽略某些个人信息，据此提出了MemCtrl基准，用于系统评估智能体在不同场景下执行记忆控制（如隐匿存储、遗忘删除）的能力。 |
| [^216] | [EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding](https://arxiv.org/abs/2612.09566) | 该论文提出EAAR，一种无需训练的验证器端策略，通过熵调度的硬局部支持门在图像保真度与推理吞吐量之间实现可靠性控制的平衡，从而改进视觉自回归投机解码。 |
| [^217] | [Learned Hindsight Credit Assignment for Long-Horizon LLM Agents](https://arxiv.org/abs/2612.09361) | 该论文提出LHCA方法，通过训练一个轻量级的参数高效估计器来显式学习“给定结果与状态时动作的事后条件概率”，并将其与当前策略可能性对比得到的动作级细粒度归因整合进GRPO策略梯度目标，从而解决长程LLM智能体中稀疏结果奖励下的信用分配难题。 |
| [^218] | [CED-Loop: Depth Looping for Memory-Bound Decoder Inference](https://arxiv.org/abs/2612.07005) | CED-Loop将因果编码器-解码器架构与循环Transformer相结合，通过以循环迭代替代解码器参数来缓解内存搬运瓶颈，从而提升长上下文推理的整体服务吞吐量。 |
| [^219] | [Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning](https://arxiv.org/abs/2612.05414) | Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。 |
| [^220] | [Inferring cognitive profiles with cognition-conditioned deep inverse planning](https://arxiv.org/abs/2612.04336) | 提出认知条件化深度逆规划（CCDIP），通过训练一个以认知参数为输入的分层前向策略模型并进行逆推断，从自然任务中的人类行为里恢复其子任务分解策略和认知画像。 |
| [^221] | [STEM: Active Abductive Reasoning for Long-Horizon Sparse State Evolution via Spatio-Temporal Episodic Memory](https://arxiv.org/abs/2612.03803) | 提出了无需训练的主动溯因推理框架STEM，通过不确定性触发的记忆访问、尺度解耦的时空记忆节点、锚点约束检索和物理感知门控等机制，从稀疏异步观测中有效区分真实状态演化与观测引起的伪变化，解决了长时程稀疏状态演化推理问题。 |
| [^222] | [Help Is Not Always a Cost: Difficulty-Aware RL for Efficient Hybrid Intelligence](https://arxiv.org/abs/2612.01473) | 该论文提出仅通过强化学习训练具备难度感知能力的自主调度本地模型，使其能准确识别自身能力边界、把求助云端专家视为机会而非惩罚，只在真正必要时寻求帮助，从而实现高效的本地-云端混合智能。 |
| [^223] | [Proceeding After Seeing: When Coding Agents Act on Users' False Claims About the Code](https://arxiv.org/abs/2612.01056) | 该论文提出 TPR-Bench 基准，揭示主流编码智能体（Codex、DeepSeek）在面对用户对代码的错误断言时几乎从不纠正用户，甚至在自身工具输出中已看到反驳证据后仍按错误断言行事，而 Claude Code 的纠正能力显著更好。 |
| [^224] | [Seeing Hurricane Damage Before It Happens: Multimodal GeoAI for Street-Level Prediction and Visualization](https://arxiv.org/abs/2612.00626) | 提出一种三阶段多模态GeoAI框架，在飓风登陆前利用灾前街景影像、AlphaEarth嵌入和飓风预报实现街道级损害严重程度预测、灾后情景图像生成与巡检排序，其性能可达使用灾后图像模型93%的宏F1。 |
| [^225] | [DynaDrive-Bench: Evaluating LLM Driving Agents on User Experience in a Dynamic City](https://arxiv.org/abs/2611.39889) | 该论文提出DynaDrive-Bench，一个基于分钟级动态城市模拟器的基准，从全天用户体验角度（时间、迟到、金钱成本）直接评估LLM驾驶代理，发现静态计划在动态执行中失效，且高任务完成率掩盖了糟糕的用户体验。 |
| [^226] | [From Domain Knowledge to Composable Reactive Code: LLM-Assisted Development with Scenario-Based Programming](https://arxiv.org/abs/2611.37342) | 本文提出将基于场景编程（SBP）同时作为向LLM传达领域知识的结构化媒介和生成代码的目标范式，实验表明LLM生成的SBP策略能够与现有实现可靠组合运行，无需运行时错误或死锁。 |
| [^227] | [Recall or Recheck? Evaluating Memory-Augmented Agents in Evolving Mobile Environments](https://arxiv.org/abs/2611.37136) | 提出可执行基准R²-MobileMemory，揭示在演化的移动环境中持久记忆与设备搜索是互补的，二者结合可将Qwen3.8-Max的任务成功率从29.2%提升至56.3%。 |
| [^228] | [Path-probability gradients for optimizing force fields against dynamical observables](https://arxiv.org/abs/2611.32851) | 提出PathGrad方法，通过对朗之万路径概率而非混沌分子轨迹求导，获得方差稳定的梯度估计器，从而能够直接利用实验动力学观测量（如扩散系数）对机器学习力场进行微调。 |
| [^229] | [MOSAIC: Memory-Organized Search with Anti-Imitation Crossover for Training-Free Microarchitecture Optimization](https://arxiv.org/abs/2611.31733) | MOSAIC提出了一种无需更新语言模型权重的免训练搜索控制器，通过存储评估经验教训以及在改进停滞时对嵌入差异较大的高分策略进行反模仿交叉组合，避免生成与既有策略雷同的缓存替换策略，从而在留出工作负载上保持更优性能。 |
| [^230] | [PEACE-TEST-PROTOCOL: Polarization-Keyed Examination Papers and Mandatory Issued Eyewear that Displace AI Glasses and Extend Universal Design](https://arxiv.org/abs/2611.31299) | 该论文提出PEACE-TEST-PROTOCOL协议，通过向全体考生强制配发官方眼镜、并以圆偏振编码印制试卷（肉眼和摄像头只能看到均匀灰色页面），从“眼镜归属权”层面根本性地阻断AI眼镜摄像头作弊，同时通过处方插入件兼容戴镜和低视力考生。 |
| [^231] | [Predicting Rare-Mode Collapse in Recursive Generative Training from Single-Generation Calibration](https://arxiv.org/abs/2611.30897) | 该论文提出一种解耦框架，仅凭单代生成的条件校准即可闭式预测递归生成训练中稀有模式的多代坍缩概率与运行风险边界，从而避免了代价高昂的多代穷举模拟。 |
| [^232] | [Bridging the Semantic Gap from Natural Language Specifications to RTL with Layered Formal Guidance](https://arxiv.org/abs/2611.30766) | 提出分层形式化引导框架，将形式化属性作为自然语言规范与RTL生成之间的中间语义层，通过生成前规范增强、生成后一致性检查和反例引导精化三个层次显著提升LLM生成复杂RTL代码的可靠性。 |
| [^233] | [Entangle: Scaling Human-Video In-Context World-Action Models across Unseen Tasks and Contexts](https://arxiv.org/abs/2611.28732) | Entangle提出了一种上下文世界-动作模型，通过视频到视频生成技术解决人-机器人数据时间对齐难题，并结合可变长度视频窗口与任务内对比学习防止捷径依赖，使机器人能够仅凭单个人类演示视频执行未见过的任务。 |
| [^234] | [SEOYUN: Refusal-Inducing Exam Documents for AI-Glasses Pipelines](https://arxiv.org/abs/2611.26033) | 该论文提出SEOYUN框架，通过设计能诱导视觉语言模型主动弃答的考试文档来防御AI眼镜作弊，其核心贡献是针对考试场景的威胁模型、分析性限制与评估协议。 |
| [^235] | [EvoWorld: Towards Out-of-Sight World Evolution in Generative Video Models](https://arxiv.org/abs/2611.06748) | 提出EvoWorld模型与“视野外因果演化”新问题，使生成式视频模型不仅能渲染逼真画面，还能推理事件对世界实体的影响并生成因果一致的世界演化。 |
| [^236] | [TaskFrame: Connecting Task-Level Planning with Frame-Level Control for Game Agents](https://arxiv.org/abs/2610.40276) | TaskFrame提出了一种层次化规划器-控制器框架，由视觉-语言规划器将高层目标分解为原子指令并生成可缓存复用的目标嵌入，再由因果Transformer控制器结合这些嵌入与实时观测实现帧级键盘鼠标控制，从而在游戏智能体中兼顾高层任务推理与低延迟动作控制。 |
| [^237] | [RPSD: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport](https://arxiv.org/abs/2610.37281) | 该论文提出RPSD方法，通过拥有特权知识的教师模型进行在线自蒸馏以实现词元级信用分配，并利用检索相似用户的行为模式提供协同监督，从而改进基于大语言模型的生成式序列推荐。 |
| [^238] | [ChoreoStudio: Planning What, When, and Who in Music-Driven Group Choreography](https://arxiv.org/abs/2610.32325) | ChoreoStudio通过将音乐解耦为节奏与结构特征，并让全模态模型扮演编剧和导演进行显式编舞规划，从而自动决定音乐驱动群舞中队形变化的内容、时机与执行者。 |
| [^239] | [One Evaluation Is Enough: Inversion-Free Image Editing with Trajectory Correction](https://arxiv.org/abs/2610.30827) | 提出端点校准传输（ECT），一种免训练、闭式求解的无反演图像编辑方法，仅需单次场评估即可通过“先传输、后校正”的构造实现可靠的图像编辑。 |
| [^240] | [Mosaic: Multi-Session Agentic Reinforcement Learning](https://arxiv.org/abs/2610.22174) | 提出 Mosaic 方法，通过无评论员的层次化优化机制区分多会话智能体强化学习中各会话的不同贡献，弥合单会话训练假设与多会话推理执行之间的不匹配。 |
| [^241] | [EvoProbe: Evaluation-Driven Benchmark Evolution for Cybersecurity Agents](https://arxiv.org/abs/2610.19433) | EvoProbe提出一个评估驱动的闭环框架，结合可验证子任务分数与多评审轨迹评估生成类别级诊断反馈，驱动网络安全智能体基准的持续演化，使八个受测模型在更新任务上相对下降11.8%。 |
| [^242] | [RELAY: Selective Self-Distillation with Adaptive Hand-off for Rubric-Based Reinforcement Learning](https://arxiv.org/abs/2610.17623) | RELAY提出一种两阶段训练方法，第一阶段将冻结教师模型的选择性自蒸馏与GRPO结合，并通过监控蒸馏损失的停滞检测器自适应地在最佳时机移除教师模型、切换到纯GRPO训练，从而在基于评分标准的强化学习中超越纯GRPO方法，且停滞检测器跨模型和领域具有良好泛化性。 |
| [^243] | [When Skills Remain But Access Fails: Factorized Skill Memory for Continual Skill Internalization](https://arxiv.org/abs/2610.15492) | 该研究揭示了持续技能内化中遗忘的两阶段层次结构——先出现无法从原始请求调用技能的“技能寻址遗忘”，再退化为“技能执行遗忘”，并据此提出因子化技能记忆（FSM），将技能寻址与技能执行的记忆分离，以缓解持续学习中的技能遗忘。 |
| [^244] | [BoundaryEvo: Data-Model Co-Evolution at the Capability Boundary for Long-Chain Reasoning Distillation](https://arxiv.org/abs/2610.13285) | BoundaryEvo提出一种两阶段框架，先帮助学生模型建立基础推理能力，再使训练数据随学生模型的能力边界协同演化，从而在仅有少量教师轨迹的条件下高效提升小模型的长链推理能力。 |
| [^245] | [Emergent Inverse-Depth Scaling From Nonlinearity In Attention](https://arxiv.org/abs/2610.11063) | 该论文发现，注意力的非线性性使模型能够选择性聚焦相关词元、让强弱谱方向并行学习，从而在所有数据谱下涌现出损失随深度呈逆深度衰减的缩放规律，为模型深度缩放定律提供了全新机制。 |
| [^246] | [EvoCast: Reliable Autonomous Research Agents for Iterative Forecasting Architecture Evolution](https://arxiv.org/abs/2610.04517) | EvoCast提出了一种“认知-权限分离”设计的全自主研究智能体系统，通过LLM智能体生成假设与代码、由确定性程序权限控制实验协议与模型晋升，实现时间序列预测架构的可靠迭代演进。 |
| [^247] | [Retrieval-Centric Deep Learning in Growing Nonparametric Neural Networks](https://arxiv.org/abs/2610.03858) | 本文提出一种在训练时为每个数据点存储键值表示、推理时通过注意力机制检索重组的成长型非参数神经网络，并为核化注意力层开发了基于函数梯度的学习规则，解决了线性注意力学习规则无法有效推广到高级核函数的难题。 |
| [^248] | [AbsorbEvo: An Agentic Framework for Autonomous Inverse Design of Microwave Absorbers](https://arxiv.org/abs/2610.01119) | 本文提出AbsorbEvo智能体框架，利用大语言模型结合低成本物理预测先验与历史反馈，将自然语言性能目标自主转化为经全波仿真验证的微波吸收体设计方案。 |
| [^249] | [SkillFM: Generating Skills for LLM Agents via Latent Flow Matching](https://arxiv.org/abs/2609.39382) | SkillFM提出了一种无需测试时技能检索的生成式框架，通过编解码器将文本技能编码到连续潜空间，并利用改进MeanFlow训练的条件流模型直接合成任务条件化的文本技能，在ALFWorld和Search-QA等任务的基于向量的技能方法中取得了最佳整体性能。 |
| [^250] | [CRJudgeBench: Can AI Detect Plausible but Invalid Code Reviews?](https://arxiv.org/abs/2609.37216) | 该论文提出了包含1199个实例的CRJudgeBench基准，用于评估AI能否识别看似合理但技术上错误的代码审查评论，并设计了基于仓库上下文、主动收集代码证据进行验证的智能体裁判Sentinel。 |
| [^251] | [ARC-KV: Amortizing Anchor Search for Reconstruction-Based KV Cache Compaction](https://arxiv.org/abs/2609.36835) | ARC-KV训练值感知索引器学习可跨上下文复用的锚点选择策略，将迭代式锚点搜索进行摊销，并结合凸包约束的键合并，大幅降低基于重构的KV缓存压缩成本，同时保持下游任务性能。 |
| [^252] | [Towards Scalable Data Diversification for Language Model Pretraining via Leverage Score Sampling](https://arxiv.org/abs/2609.32484) | 提出基于杠杆值采样的数据选择方法Lev，通过迭代扩展嵌入数据的行列式体积来平衡质量与多样性，且无需昂贵的矩阵重计算，实现了语言模型预训练数据的可扩展多样化选择。 |
| [^253] | [DOHF: Online Diffusion Fine-tuning with Doob's $h$-transform Guidance](https://arxiv.org/abs/2609.31882) | 提出DOHF方法，将Doob h-变换转化为实用的在线训练算法，通过为生成样本分配最优性权重、估计局部修正∇log h并直接蒸馏进生成模型，无需额外网络评估即可兼容黑盒与不可微奖励，实现扩散模型的高效在线微调。 |
| [^254] | [InternW0: A Foundational Physical World Model for Efficient Real-World Interactions](https://arxiv.org/abs/2609.27656) | InternW0通过非对称的视频专家-动作专家架构联合学习视觉动态预测与连续机器人控制，并借助逐层K/V缓存重用和观测条件化上下文路由，避免了每次动作更新都重新生成未来，从而实现高效的真实世界交互。 |
| [^255] | [FinalityBench: An Effect-Level Benchmark for Agent Decisions Under Delayed and Conflicting Financial Finality](https://arxiv.org/abs/2609.04706) | FinalityBench是一个基于隐藏规范事件日志和故障注入传输流构建的可执行基准测试，通过以商家的最终经济损失为评分标准，评估智能体在支付系统间信息延迟与冲突的条件下做出发货、重扣款、退款或等待等不可逆决策的能力。 |
| [^256] | [Rethinking World Models for Safety-Critical Embodied Systems](https://arxiv.org/abs/2609.03774) | 该论文指出现有世界模型存在似然与风险、预测与干预、有限时域预测与累积后果三重结构性错位，并提出以决策为中心的风险知情世界模型（RIWM），通过整合决策相关表征、反事实推理、安全关键情景记忆与运行时安全保障来支撑安全关键具身系统。 |
| [^257] | [RePolicy: Reinforcement Learning for Safety-Policy Invocation in Agent Safeguards](https://arxiv.org/abs/2608.24275) | RePolicy通过强化学习动态调用安全策略，实现了对未见轨迹和变化策略上下文的高鲁棒性安全检测。 |
| [^258] | [Drive, Pack, Fly: The Travelling Thief Problem with Drone](https://arxiv.org/abs/2608.16435) | 本文提出携带无人机的旅行窃贼问题，通过联合优化物品选择、车辆路线和飞行同步，最大化扣除时间成本的利润，并采用混合整数规划、元启发式和深度强化学习求解。 |
| [^259] | [Who Leads Now? Token-Level Modality Arbitration for Chart-to-Code Generation](https://arxiv.org/abs/2608.15510) | 本文提出MoCA方法，通过分离视觉与编码能力并引入轻量级仲裁器在令牌级动态权衡两者贡献，解决了图表到代码生成中多模态能力联合训练的干扰问题。 |
| [^260] | [KVDiagnosis: Diagnosing KV-Cache Compression Failures in Long-Context Language Models](https://arxiv.org/abs/2608.09412) | 本文提出KVDiagnosis诊断框架，从证据保留、注意力分布和下一词预测变化三个维度系统分析KV缓存压缩失败的原因，帮助开发者定位压缩干扰推理的具体环节并形成修复假设。 |
| [^261] | [Intertemporal Preference Steering in Qwen3 via Contrastive Activation Addition](https://arxiv.org/abs/2608.03892) | 该研究通过对比线性探针在Qwen3-32B的残差流中识别出时间视野方向，并利用对比激活添加技术实现对模型短期与长期跨期偏好的大幅双向引导。 |
| [^262] | [Who Should Be Generated? Justifying Demographic Targets in Open-Ended Generation](https://arxiv.org/abs/2608.02551) | 该论文针对开放生成中人口属性未指明时的公平性评估，形式化了“缺失目标问题”，并将目标分布的构建分解为评估对象、先验可采性、分配方式与操作化四个承诺，为生成式审计中人口统计目标的选择提供了正当性论证框架。 |
| [^263] | [Beyond Magnitude and Shape: A Direction-Aware Loss for Time Series Forecasting](https://arxiv.org/abs/2608.01857) | 提出CosDir，一种基于余弦相似度对齐预测与目标差分向量的尺度不变方向感知损失，可弥补MSE在小幅变动方向上学习信号的缺失，且能作为即插即用组件附加到任意预测骨干网络而无需架构改动。 |
| [^264] | [FL-OA: A Byzantine-Robust Federated Learning Framework with Outsourced Auditing for Intelligent Devices](https://arxiv.org/abs/2608.01095) | FL-OA通过让服务器与持有根数据集的第三方组织合作执行外包审计，摆脱了“恶意设备不超过50%”等强假设，同时兼顾设备间统计异质性和客户端更新的高维性，实现了面向智能设备的拜占庭鲁棒联邦学习。 |
| [^265] | [Searching Only Where Paths Branch: Key-Interval Graphs for Optimal Four-Connected Grid Pathfinding](https://arxiv.org/abs/2607.23393) | 该论文提出关键区间图表示法，只在障碍物旁路径可分支的关键区间建立图顶点，配合KIA*算法实现线性时间建图与四连通网格的最优寻路，在八个基准测试上比四连通JPS快1.6至5.6倍。 |
| [^266] | [The Human-AI Substitution Principle: When will you be replaced by AI in your organization?](https://arxiv.org/abs/2607.20781) | 该论文提出了“人机替代原则”，基于技能获取与AI扩展之间的经济不对称性，精确确定了AI在层级组织中取代人类员工的条件，并揭示了AI采用可能引发突变的劳动力转型。 |
| [^267] | [EvoGUI: An Evolution-Aware Benchmark for GUI State-Transition Understanding](https://arxiv.org/abs/2607.17050) | EvoGUI是一个无需额外标注的诊断性基准框架，它将GUI轨迹转化为时序排序、逆向预测和对比判别三种视觉问答探测任务，用以隔离评估模型对界面状态转换的理解能力，并揭示出即使最强的视觉语言模型也仅达到60.4 EvoGain，模型规模与GUI专业化均无法可靠预测这项能力。 |
| [^268] | [FAR: Failure-Aware Retry for Test-Time Recovery and Continual Policy Improvement](https://arxiv.org/abs/2607.01111) | 提出故障感知重试框架FAR，通过故障对比偏好适应与轻量动作扰动让机器人在测试时从失败中学习并自主恢复任务，同时将成功恢复轨迹纳入训练实现持续策略改进，成功率平均提升17.6%。 |
| [^269] | [Inverting the Bellman Equation: From $Q$-Values to World Models](https://arxiv.org/abs/2606.21173) | 本文打破了基于模型与免模型强化学习的传统界限，证明了基于价值的智能体在足够丰富的奖励函数集合上训练时会隐式编码唯一且准确的世界模型，并提出P-learning方法（Q-learning的逆过程）从智能体的Q值、策略和奖励中提取该环境模型。 |
| [^270] | [Learning to Resolve Knowledge Conflicts: Inductive Rule Learning with Multi-Agent Reasoning](https://arxiv.org/abs/2606.20245) | 提出规则增强的多智能体框架MACR，通过观察者提取可复用的冲突解决规则、分析器检测冲突模式，使LLM能够从过往经验中归纳学习，从而更可靠地解决参数知识与外部信息之间的知识冲突。 |
| [^271] | [Training and Evaluating Diffusion Policies with Long Context Lengths](https://arxiv.org/abs/2606.16447) | 本研究首次系统性地评估了扩散策略随上下文长度从短到长扩展时的性能，发现通过适当的条件化方法（UNet+Cross-Attention），扩展上下文长度并不脆弱，能使单任务策略在许多任务上取得高成功率。 |
| [^272] | [Human genetic evidence is associated with drug approval across therapeutic areas: an observational analysis of 26,278 target-disease pairs with temporal validation and feature ablation](https://arxiv.org/abs/2606.14823) | 本研究通过分析26,278个靶点-疾病对，证实人类遗传学证据与药物获批显著相关（OR≈2.8–3.5），并揭示文献挖掘证据存在时间泄漏、靶点层面非独立性会夸大各治疗领域的富集估计。 |
| [^273] | [Mapping Jingle-Jangle Problems in Learner Agency and Autonomy: A Large-Scale Semantic Analysis](https://arxiv.org/abs/2606.10881) | 该研究提出语义构念映射方法，利用大语言模型嵌入技术对超过14,000篇文章中的7,849条定义和2,465个量表条目进行大规模语义分析，揭示了学习者能动性与自主性研究领域存在的同名异质与异名同质混淆问题，并识别出学习调节与控制、内在动机与内部决策、社会性与关系性行动三个语义聚类。 |
| [^274] | [Online Pandora's Box for Contextual LLM Cascading](https://arxiv.org/abs/2606.07392) | 该论文提出了一种在线上下文潘多拉魔盒模型，用于LLM级联中的自适应查询和选择，通过直接建模预留索引而非完整分布，以应对输出介导的反馈结构。 |
| [^275] | [The Score Hamiltonian: Mapping Diffusion to Adiabatic Transport](https://arxiv.org/abs/2606.05217) | 该论文建立了退火朗之万采样与“分数哈密顿量”薛定谔算符基态绝热输运之间的精确对应，据此提出误差由分数匹配误差除以谱隙（即数据密度庞加莱常数倒数）控制的采样误差界，并设计了最小化追踪误差的绝热朗之万退火调度。 |
| [^276] | [Agentic Authoring of Multiscale and Multiview Visualizations in Genomics](https://arxiv.org/abs/2606.00370) | 该论文提出了一个基于大语言模型智能体的可视化创作框架，通过在分解、迭代、专业化和审查四个维度上比较不同创作方案，实现了基因组学中复杂多尺度、多视图交互可视化的准确自动生成。 |
| [^277] | [Correcting Split Selection in Online Decision Trees via Anytime-Valid Inference](https://arxiv.org/abs/2605.31239) | 本文提出基于任意时点有效推断的方法来修正在线决策树的分裂选择，解决了传统霍夫丁树因使用数据依赖停止规则而导致固定样本统计保证失效、错误分裂概率可能趋近于1的问题，实现了在任意数据流（包括非平稳场景）下对错误分裂概率的有效控制。 |
| [^278] | [ESPO: Early-Stopping Proximal Policy Optimization](https://arxiv.org/abs/2605.29860) | ESPO通过仅复用采样中已计算的logits实时检测推理轨迹的失败征兆并提前终止展开，将截断轨迹视为带终止惩罚的失败状态并经GAE传播，从而在不需额外奖励模型或人工标注的情况下节省计算并降低估计噪声。 |
| [^279] | [From Context Distillation to Latent Memory Management: Selecting and Activating Distilled Memories](https://arxiv.org/abs/2605.28889) | 该论文将上下文蒸馏扩展为潜在记忆管理框架，通过缓存兼容的LoRA适配器存储文档记忆，结合外部检索、内部路由与Self-Gating机制来选择并激活记忆，在多数据集上持续优于top-1检索。 |
| [^280] | [Class Coverage Drives Low-Budget Label-Free Context Selection for Tabular Foundation Models](https://arxiv.org/abs/2605.27254) | 在极低标注预算下，无标签上下文选择器优于随机选择的关键在于类别覆盖度，而基于无监督先验拟合网络潜在空间贪心 K-Center 的 LUCoS 方法在 38 个分类数据集上显著超越了其他无标签选择器。 |
| [^281] | [An Interpretable CF-RL-TOPSIS Fusion Model for Skills-Aware Talent Recommendation](https://arxiv.org/abs/2605.24155) | 本研究提出了一种可解释的CF-RL-TOPSIS融合模型，通过整合协同过滤、强化学习和熵权TOPSIS三种方法进行技能感知的人才推荐，在两个公开ICT人才数据集上显著优于现有基准方法。 |
| [^282] | [Search-E1: Self-Distillation Drives Self-Evolution in Search-Augmented Reasoning](https://arxiv.org/abs/2605.22511) | Search-E1提出一个简单的自我进化框架，通过交替使用GRPO与在策略自蒸馏，将策略自身成功轨迹的搜索骨架作为特权上下文进行对齐，使搜索增强推理智能体无需外部教师即可从自身成功经验中持续自我改进。 |
| [^283] | [Benchmarking and Improving Monitors for Out-Of-Distribution Alignment Failure in LLMs](https://arxiv.org/abs/2605.21602) | 该论文提出了MOOD基准来系统评估LLM监测器检测分布外对齐失败的能力，发现防护模型难以在分布外泛化，并提出将防护模型与OOD检测器（如马氏距离）结合以改进监测效果。 |
| [^284] | [SAGE: A Self-Evolving Agentic Graph-Memory Engine for Structure-Aware Associative Memory](https://arxiv.org/abs/2605.12061) | 提出SAGE自进化智能体图记忆引擎，通过记忆写入器与基于图基础模型的记忆读取器的协同，将图记忆建模为可动态演化的长期记忆基底，并在多跳问答等任务中取得最优表现。 |
| [^285] | [Selective Off-Policy Reference Tuning with Plan Guidance](https://arxiv.org/abs/2605.11505) | SORT通过从参考答案推导计划并加权提升计划条件下更可预测的token，将GRPO中全部采样失败的困难提示转化为结构感知的选择性学习信号，在八个推理基准上超越GRPO基线，对较弱模型的增益最大。 |
| [^286] | [BenchCAD: A Comprehensive, Industry-Standard Benchmark for Programmatic CAD](https://arxiv.org/abs/2605.10865) | 提出了BenchCAD——一个包含17,900个执行验证的CadQuery程序、覆盖106个工业零件系列的统一工业CAD推理基准，通过视觉问答、代码问答、图像到代码生成等多种任务系统评估多模态大语言模型在真实工业CAD场景中的能力。 |
| [^287] | [Are Exponential Schedules Best on Average?](https://arxiv.org/abs/2605.09781) | 该论文研究了随机停止时间下的平均损失问题，表明当确定性调度需要在所有较大的时间期限下保持较小的平均损失时，合适的指数调度在平均意义上是最优的。 |
| [^288] | [Revisiting Mixture Policies in Entropy-Regularized Actor-Critic](https://arxiv.org/abs/2605.09157) | 本文提出边缘化重新参数化（MRP）估计器来解决混合策略缺乏低方差重新参数化技巧的问题，使熵正则化Actor-Critic算法中的混合策略显著优于基于似然比的方法，从而证明了混合策略在连续动作强化学习中的实用价值。 |
| [^289] | [Finite-Time Analysis of MCTS in Continuous POMDP Planning](https://arxiv.org/abs/2605.07703) | 本文提出Voro-POMCPOW算法与统一分析框架，首次为具有连续状态与观测空间的有限时域POMDP中的MCTS规划建立了有限时间性能保证。 |
| [^290] | [Anon: Extrapolating Adaptivity Beyond SGD and Adam](https://arxiv.org/abs/2605.02317) | 该论文提出Anon优化器，突破了SGD与Adam之间0到1的插值限制，首次实现在整个实数范围内连续外推自适应参数（如CNN需要负自适应性、Transformer需要γ≥1），并通过增量延迟更新机制保证超界情形下的稳定收敛。 |
| [^291] | [Starting Times for Identical Jobs Whose Memory Use Grows Until They End](https://arxiv.org/abs/2605.00528) | 该论文研究了内存占用随执行单调增长直至结束的同质作业调度问题，提出了按到达顺序、以前一作业名义时间加固定间隔启动作业的规则，并给出了在内存约束下对所有到达序列都可行的最短间隔的计算方法。 |
| [^292] | [DeepTutor: Towards Agentic Personalized Tutoring](https://arxiv.org/abs/2604.26962) | DeepTutor 是一个开源个性化辅导系统，其核心创新是以单一智能体循环驱动的小型共享引擎，构建了辅导与练习基于学习者自身材料和历史的闭环互动，并支持可查看修正的学习者档案和可自由替换的知识库检索引擎。 |
| [^293] | [Rewarding the Scientific Process: Process-Level Reward Modeling for Agentic Data Analysis](https://arxiv.org/abs/2604.24198) | 该论文提出DataPRM，一种环境感知的生成式过程奖励模型，能够作为主动验证器自主与环境交互以探测中间执行状态、发现数据分析智能体的静默错误，并通过反思感知的三元奖励机制避免错误惩罚合理的探索性行为。 |
| [^294] | [IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning](https://arxiv.org/abs/2604.15148) | 该论文提出 IG-Search 强化学习框架，通过基于信息增益的步骤级奖励来衡量每次搜索查询的有效性，并借助逐 token 优势调制实现细粒度的步骤级信用分配，从而改进搜索增强推理。 |
| [^295] | [Bounding Shapley Shares in Redundant Teams by Solo, Removal and Half-Team Trials](https://arxiv.org/abs/2604.14386) | 本文针对以覆盖物品总权重为价值的冗余团队，证明仅凭成员的单人成就、移除损失以及（三人及以上团队）加入随机半队的平均增益这三次“试验”，即可把其Shapley贡献锁定在一个长度不足原区间三分之一的更窄区间内。 |
| [^296] | [Psychophysics of Number in Language Models: Scale, Spread and Boundaries](https://arxiv.org/abs/2603.20642) | 该预注册研究以心理物理学框架系统考察17个语言模型隐藏状态中数字表征的尺度、分布与边界，发现其中11个模型在早期层的数字后词元位置呈现数字间距随数值增大而收缩的现象，但未达到预注册的15个模型这一一般性结论门槛。 |
| [^297] | [Modeling Stage-wise Evolution of User Interests for News Recommendation](https://arxiv.org/abs/2603.10471) | 该论文提出一个统一框架，从全局和局部两个时间视角分别建模用户的长期偏好与短期兴趣的分阶段演化，以更好地捕捉动态变化的用户行为，从而提升个性化新闻推荐效果。 |
| [^298] | [Mitigating Translationese Bias in Multilingual LLM-as-a-Judge via Disentangled Information Bottleneck](https://arxiv.org/abs/2603.10351) | 本文提出DIBJudge微调框架，通过解耦信息瓶颈方法（变分信息压缩与交叉协方差惩罚）分离伪相关偏差因素，有效缓解多语言LLM评估中系统性偏好机器翻译文本的翻译腔偏差。 |
| [^299] | [LithographyAgent: Diversity-Aware Neuro-Symbolic Search Agent for Lithography Discovery with Wet-lab Validation](https://arxiv.org/abs/2603.03686) | 该论文提出LithographyAgent——一个融合大语言模型引导拓扑生成、确定性体积分数优化与多样性感知策略的神经符号搜索系统，并通过前瞻性湿实验验证，从118个候选配方中由专家选出的15个配方中有12个成功实现图案化显影。 |
| [^300] | [AgentNoiseBench: Benchmarking Robustness of Tool-Using LLM Agents Under Noisy Condition](https://arxiv.org/abs/2602.11348) | 该论文提出AgentNoiseBench，通过自动化流水线将用户噪声与工具噪声两类可控噪声注入现有智能体基准，系统评估工具使用型LLM智能体在噪声环境下的鲁棒性。 |
| [^301] | [Improve Large Language Model Systems with User Logs](https://arxiv.org/abs/2602.06470) | 提出了UNO统一框架，通过将非结构化、嘈杂的用户日志提炼为有用信号并解决离策略优化问题，实现大语言模型系统在真实部署环境中的持续改进。 |
| [^302] | [Kimi K2.5: Visual Agentic Intelligence](https://arxiv.org/abs/2602.02276) | Kimi K2.5 通过文本-视觉联合预训练、零视觉 SFT 和联合强化学习实现两种模态的相互增强，并引入 Agent Swarm 并行智能体编排框架（较单智能体延迟降低至多 4.5 倍），在编程、视觉、推理和智能体任务上达到最先进水平。 |
| [^303] | [Real-Time Wildfire Localization on the NASA Autonomous Modular Sensor using Deep Learning](https://arxiv.org/abs/2601.14475) | 该论文发布了一个基于NASA自主模块化传感器12通道中高空航拍影像的人工标注野火数据集，并利用深度学习模型实现野火实时定位与火线周界的自动确定。 |
| [^304] | [LLM-I2I: Offline Data Augmentation with Large Language Models for Item-to-Item Retrieval](https://arxiv.org/abs/2512.21595) | LLM-I2I提出了一种面向部署的离线数据增强框架，通过LLM生成器合成候选交互并用LLM判别器过滤不可靠样本，从而增强I2I检索对长尾物品的召回能力，且完全无需在线LLM推理。 |
| [^305] | [REAP: Towards Effective Training-Free Chemical Reasoning with Explicit Atomic Priors](https://arxiv.org/abs/2512.19240) | REAP是一个免训练框架，通过外部原子级知识库为大语言模型提供显式化学先验，实现动态、可解释的化学推理，同时不损害模型的通用能力。 |
| [^306] | [Rectified SpaAttn: Revisiting Attention Sparsity for Efficient Video Generation](https://arxiv.org/abs/2511.19835) | 提出Rectified SpaAttn方法，通过隐式全注意力参考校正稀疏注意力分配中的系统性偏差，在高稀疏度下仍能保持视频生成质量并大幅降低计算成本。 |
| [^307] | [Hierarchical Spatial-Frequency Aggregation for Spectral Deconvolution Imaging](https://arxiv.org/abs/2511.06751) | 该论文提出层次化空间-光谱聚合展开框架（HSFAUF），通过将子问题投影到频域把非线性过程转化为线性映射，解决了光谱反卷积成像中因场景依赖算子导致的重建难题。 |
| [^308] | [MNO: Multiscale Neural Operator for 3D Computational Fluid Dynamics](https://arxiv.org/abs/2510.16071) | 提出多尺度神经算子MNO，通过全局、局部和逐点三个尺度的注意力模块显式分解信息，在高达30万点的三维非结构化点云流体动力学任务中以更高的计算效率实现优于现有方法的精度。 |
| [^309] | [Latent Diffusion Model without Variational Autoencoder](https://arxiv.org/abs/2510.15301) | 提出了一种无需变分自编码器的潜在扩散模型SVG，利用冻结的DINO自监督特征构建具有清晰语义判别性的潜在空间，从而提升训练效率、推理速度和对视觉任务的迁移能力。 |
| [^310] | [Contrastive Weak-to-strong Generalization](https://arxiv.org/abs/2510.07884) | 本文发现隐式奖励与对比解码在结构上等价，并提出ConG框架，利用对齐前后弱模型之间的对比解码来生成更高质量的训练样本，从而提升弱到强泛化的可靠性、去噪能力和鲁棒性。 |
| [^311] | [UniShield: An Adaptive Multi-Agent Framework for Unified Forgery Image Detection and Localization](https://arxiv.org/abs/2510.03161) | UniShield提出了一种自适应多智能体框架，创新性地结合感知智能体与检测智能体，实现对图像篡改、文档篡改、DeepFake和AI生成图像等多种领域的统一伪造检测与定位。 |
| [^312] | [SeMoBridge: A Semantic Modality Bridge for Intra-Modal Alignment in CLIP](https://arxiv.org/abs/2509.26036) | 提出SeMoBridge，一种轻量级的语义模态桥梁方法，通过将图像嵌入映射到文本模态来解决CLIP的模态内不对齐问题，从而提升少样本分类性能。 |
| [^313] | [SLA: Beyond Sparsity in Diffusion Transformers via Fine-Tunable Sparse-Linear Attention](https://arxiv.org/abs/2509.24006) | 提出SLA，一种可训练的稀疏-线性注意力方法，通过将注意力权重分为关键、边缘和可忽略三类并分别施加O(N²)、O(N)计算和跳过处理，融合到单个GPU内核中，从而加速扩散Transformer模型。 |
| [^314] | [OPERA: A Reinforcement Learning--Enhanced Orchestrated Planner-Executor Architecture for Reasoning-Oriented Multi-Hop Retrieval](https://arxiv.org/abs/2508.16438) | 提出OPERA架构，通过强化学习增强的规划器-执行器编排机制实现检索与推理的深度耦合，有效解决面向推理的多跳检索中规划失效、检索欠佳和过滤不足三大难题。 |
| [^315] | [ROVER: Recursive Reasoning Over Videos with Vision-Language Models for Embodied Tasks](https://arxiv.org/abs/2508.01943) | ROVER通过将长时程视频轨迹递归分解为较短的子任务片段，使视觉语言模型能够在不丢失全局上下文的情况下对具身任务视频进行更聚焦、更准确的时序局部推理。 |
| [^316] | [A Versatile Pathology Co-pilot via Reasoning Enhanced Multimodal Large Language Model](https://arxiv.org/abs/2507.17303) | 提出了SmartPath-R1——一种通过渐进式SFT与GRPO推理增强强化学习（无需昂贵的思维链标注）并采用尺度特定LoRA专家的多模态大语言模型，能够以强大的病理推理能力统一处理ROI级和WSI级病理任务。 |
| [^317] | [Rethinking Group Recommender Systems in the Era of Generative AI: From One-Shot Recommendations to Conversational Group Decision Support](https://arxiv.org/abs/2507.00535) | 本文指出现有群组推荐系统的一次性推荐模式可能偏离用户的真实需求与期望，并提出将群组决策研究的洞见与生成式AI的最新进展相结合，把群组推荐从一次性推荐转变为对话式的群组决策支持。 |
| [^318] | [One-Step Diffusion for Detail-Rich and Temporally Consistent Video Super-Resolution](https://arxiv.org/abs/2506.15591) | 提出双LoRA学习范式（DLoRAL），结合跨帧检索模块训练基于SD的一步扩散模型，在真实世界视频超分辨率中同时实现丰富细节与时间一致性。 |
| [^319] | [Deep Learning-Based Breast Cancer Detection in Mammography: A Multi-Center Validation Study in Thai Population](https://arxiv.org/abs/2506.03177) | 本研究开发了一种基于改进EfficientNetV2-S架构与增强注意力机制的深度学习系统，用于乳腺X线摄影乳腺癌检测，并通过泰国人群的多中心数据集验证了其检测性能与跨医院泛化能力。 |
| [^320] | [Constrained Sliced Wasserstein Embedding](https://arxiv.org/abs/2506.02203) | 本文提出一种约束学习方法来优化切片 Wasserstein 距离的切片方向，通过对逐切片传输代价施加约束并采用基于梯度的原始-对偶训练，获得更具信息量的切片方向，从而减少所需切片数量并降低计算复杂度。 |
| [^321] | [Improving Reliability and Explainability of Medical Question Answering through Atomic Fact Checking in Retrieval-Augmented LLMs](https://arxiv.org/abs/2505.24830) | 该论文提出一种原子事实核查框架，将检索增强大语言模型生成的医疗问答答案分解为原子事实并逐一对照权威医学指南知识库验证，从而精确识别并纠正错误陈述，显著提升答案的可靠性与可解释性。 |
| [^322] | [LoopNav: Benchmarking Spatial Consistency in World Models](https://arxiv.org/abs/2505.22976) | 提出LoopNav数据集与基准，通过基于环路的导航任务来评估世界模型的长距离空间一致性能力。 |
| [^323] | [Spectral-Inspired Neural Operator Learning with Limited Data and Unknown Physics](https://arxiv.org/abs/2505.21573) | 该论文提出了谱方法启发的神经算子SINO，无需显式PDE项，仅用5条轨迹即可学习未知物理系统的动力学，通过自动学习傅里叶乘子和非线性Π-块实现对微分算子的紧凑建模。 |
| [^324] | [SageAttention2++: A More Efficient Implementation of SageAttention2](https://arxiv.org/abs/2505.21136) | SageAttention2++ 通过采用以 FP16 累加的更快 FP8 矩阵乘法指令，在保持与 SageAttention2 相同精度的同时，相比 FlashAttention 实现了 3.9 倍加速，可有效加速语言、图像和视频生成模型且端到端损失可忽略。 |
| [^325] | [PhyX: Does Your Model Have the "Wits" for Physical Reasoning?](https://arxiv.org/abs/2505.15929) | 该论文提出了首个大规模多模态物理推理基准PhyX，涵盖6大物理领域25个子领域的3000道视觉推理题，评估发现即使最先进的模型与人类专家相比仍存在超过29%的性能差距。 |
| [^326] | [RL of Thoughts: Navigating LLM Reasoning with Inference-time Reinforcement Learning](https://arxiv.org/abs/2505.14140) | 提出RLoT方法，通过强化学习训练轻量级导航模型，在推理时基于人类认知设计的五种逻辑块进行动态选择与组合，从而自适应地增强大语言模型在多样化任务中的推理能力。 |
| [^327] | [OCRBench v2: An Improved Benchmark for Evaluating Large Multimodal Models on Visual Text Localization and Reasoning](https://arxiv.org/abs/2501.00321) | OCRBench v2是一个大规模双语OCR基准，涵盖31个场景中的23项任务，包含一万个经人工验证的问答对和私有测试集，用于更全面地评估大型多模态模型在文本定位、手写内容提取和逻辑推理等挑战性任务上的能力。 |
| [^328] | [Certified Training with Branch-and-Bound for Lyapunov-stable Neural Control](https://arxiv.org/abs/2411.18235) | 本文提出CT-BaB认证训练框架，通过训练时分支定界技术动态划分困难输入区域并优化认证界，缩小训练与验证之间的差距，从而学习到可证明满足Lyapunov渐近稳定条件的神经控制器。 |
| [^329] | [Mutual Theory of Mind in Human-AI Collaboration: An Empirical Study with LLM-driven AI Agents in a Real-time Shared Workspace Task](https://arxiv.org/abs/2409.08811) | 本研究通过68名参与者参与的实时共享工作空间实验发现，无言语沟通时人机团队表现最佳、双向沟通时最差，且参与者对具备心智理论能力的LLM智能体偏好不一，揭示了心智互认在人机协作中的复杂作用。 |
| [^330] | [Identifying and Solving Conditional Image Leakage in Image-to-Video Diffusion Model](https://arxiv.org/abs/2406.15735) | 该论文发现图像到视频扩散模型存在“条件图像泄露”问题导致生成视频运动不足，并提出从较早时间步开始生成、基于KL散度最小化的解析初始噪声分布以及时间依赖的训练噪声策略三种方法来解决这一问题。 |
| [^331] | [TIGeR: Unifying Text-to-Image Generation and Retrieval with Large Multimodal Models](https://arxiv.org/abs/2406.05814) | 该论文提出TIGeR框架，首次利用单个大型多模态模型统一文本到图像的生成与检索任务，通过免训练的生成式检索方法和自主决策机制，自动为每个查询选择最优的图像获取方式。 |
| [^332] | [Critic Monotone Envelope for Assisting Reinforcement Learning Agents](https://arxiv.org/abs/2405.18118) | 本文提出一种将强化学习智能体与名义策略相结合的Critic单调包络方法，证明了组合策略能够保留名义策略的目标到达性质，并在额外假设下给出了到达时间的矩界与概率界。 |
| [^333] | [Principled RLHF from Heterogeneous Feedback via Personalization and Preference Aggregation](https://arxiv.org/abs/2405.00254) | 该论文针对人类偏好的固有异质性及反馈中的策略性行为，提出了基于个性化（表示学习和聚类）与偏好聚合的两类原则性RLHF框架。 |

# 详细

[^1]: AnthroVLA：迈向类人的全身智能

    AnthroVLA: Towards Human-Like Whole-Body Intelligence

    [https://arxiv.org/abs/2612.49157](https://arxiv.org/abs/2612.49157)

    AnthroVLA通过仅在5万小时第一人称人类视频上预训练、只预测手腕和脚踝位姿的高层策略S1，结合在4000小时人类运动数据上训练的全身跟踪器S0，实现了空间上全身协调、时间上平滑连续的类人全身智能移动-操作。

    

    人形机器人移动-操作系统在任务成功率方面稳步提升，但在真实机器人上，其运动往往仍然生硬颠簸、动作块之间存在停顿，并且在移动过程中会偏离规划的轨迹。相比之下，人类展现出全身智能（WBI）：在空间上，他们协调全身来完成任务；在时间上，他们的运动平滑且连续。我们提出了AnthroVLA，一个旨在实现类人全身智能的人形机器人移动-操作系统。由于任务仅通过手与物体的接触以及足部落点来约束身体，其高层策略System 1（S1）只预测手腕和脚踝的位姿，并在大约5万小时的第一人称人类视频上进行了预训练。其全身跟踪器System 0（S0）在超过4000小时的人类运动数据上一次性训练完成，并为身体的其余部分生成类人的运动。由于一个行走的机器人需要在一个不断移动的身体坐标系中预测每个动作块……

    arXiv:2612.49157v1 Announce Type: cross  Abstract: Humanoid loco-manipulation systems have steadily improved in task success, yet on real robots their motion often remains jerky, pauses between action chunks, and deviates from the planned trajectory during locomotion. Humans, in contrast, show whole-body intelligence (WBI): spatially, they coordinate the whole body to accomplish a task, and temporally, they move smoothly and continuously. We present AnthroVLA, a humanoid loco-manipulation system aimed at human-like WBI. Since a task constrains the body only through hand-object contact and foot placement, its high-level policy, System 1 (S1), predicts only the poses of the wrists and ankles and is pretrained on about 50,000 hours of egocentric human video. Its whole-body tracker, System 0 (S0), is trained once on over 4,000 hours of human motion and generates human-like motion for the rest of the body. Because a walking robot predicts each action chunk in a body frame that keeps moving 
    
[^2]: AI辅助编程中的威胁防护配置

    Threat Protection Configuration for AI-Assisted Programming

    [https://arxiv.org/abs/2612.49152](https://arxiv.org/abs/2612.49152)

    该论文提出了威胁防护配置（TPC）框架，使教师、导师、团队负责人等利益相关者能够将自身关注点表述为威胁模型，并据此配置AI编程助手，以保护学习和软件质量等长期目标。

    

    AI编程助手降低了编程的工作量，但过度依赖它们可能会绕过程序员在亲自编写代码时本应进行的注意力、理解和判断。使用AI提示的程序员可能理所当然地希望以最少的精力完成手头的任务，即使学习和软件质量等长期目标要求付出更多努力。其他利益相关者（如教师、导师和团队负责人）通常也认同这些长期目标，但对AI的实际使用方式几乎没有直接控制权。我们研究了利益相关者如何将其关注点表述为威胁模型，并利用这些模型来配置AI编程助手，为那些长期目标提供保护。通过包含问卷调查、共同设计会议和专家访谈的三阶段设计过程，我们开发了威胁防护配置（TPCs），这是一个框架，利益相关者可以在其中定义威胁模型，并将其与干预措施和资源相连接（摘要在此处截断）。

    arXiv:2612.49152v1 Announce Type: cross  Abstract: AI coding assistants reduce programming effort, but over-reliance on them can bypass the attention, understanding, and judgment that programmers would otherwise exercise when writing code themselves. A programmer prompting an AI may reasonably want to finish the task at hand with little effort, even when longer-term goals, such as learning and software quality, call for more. Other stakeholders, such as instructors, mentors, and team leads, often share these goals but have little direct control over how the AI is used. We investigate how stakeholders can articulate their concerns as threat models and use them to configure AI coding assistants with protections for those longer-term goals. Through a three-stage design process involving a survey, co-design sessions, and expert interviews, we developed Threat Protection Configurations (TPCs), a framework in which stakeholders define threat models and connect them with interventions and res
    
[^3]: 评估面向5G/B5G网络的基于3D高斯泼溅的沉浸式场景流媒体传输压缩技术

    Evaluating Compression Techniques for 3D Gaussian Splatting-based Immersive Scene Streaming over 5G/B5G Networks

    [https://arxiv.org/abs/2612.49141](https://arxiv.org/abs/2612.49141)

    本文在基于free5GC的5G/B5G用户面平台上，对基于3D高斯泼溅的沉浸式场景流媒体的压缩感知传输策略进行了端到端评估，以在带宽和并发约束下实现可扩展的高质量沉浸式内容分发。

    

    第五代及未来（5G/B5G）网络上的沉浸式3D场景流媒体传输有望支持扩展现实、全息通信和交互式体可视化等高要求应用。基于高斯的场景表示，包括3D高斯泼溅（3D Gaussian Splatting）及其动态扩展，能够提供高视觉质量和实时渲染能力，但其在移动网络上的部署仍受限于庞大的数据量、重建复杂度以及严格的传输要求。在此背景下，压缩不仅对降低存储和传输开销至关重要，也是在带宽和并发约束下实现可扩展沉浸式内容分发的关键。本文在基于free5GC的5G/B5G用户面平台上，对面向压缩的基于高斯的沉浸式场景流媒体传输策略进行了端到端评估。该评估考虑了应用层HT（摘要原文在此处被截断）

    arXiv:2612.49141v1 Announce Type: new  Abstract: Immersive 3D scene streaming over fifth-generation and beyond (5G/B5G) networks is expected to support demanding applications such as extended reality, holographic communication,and interactive volumetric visualization.Gaussian-based scene representations, including 3D Gaussian Splatting and its dynamic extensions, provide high visual quality and real-time rendering capabilities, but their deployment over mobile networks remains constrained by large data volumes, reconstruction complexity,and stringent delivery requirements.In this context, compression is essential not only to reduce storage and transmission overhead, but also to enable scalable immersive content delivery under bandwidth and concurrency constraints. This paper presents an end-to-end evaluation of compression-aware delivery strategies for Gaussian-based immersive scene streaming over a free5GC-based 5G/B5G user-plane platform. The evaluation considers application-layer HT
    
[^4]: 面向异构数据划分的差分隐私推断优化

    Optimizing Differentially Private Inference for Heterogeneous Data Partitions

    [https://arxiv.org/abs/2612.49124](https://arxiv.org/abs/2612.49124)

    该论文在多个中心具有不同样本量与隐私预算的异构差分隐私设置下，推导出最优的高斯均值检验方案：最优做法是在由 Huber 稳健位置方程确定、随 n_i ε_i² 严格递增的各中心特定阈值处截断观测值，并对各中心隐私化后的统计量等权重加权求和，从而最大化局部渐近检验功效。

    

    我们研究了在无法汇聚数据的 m 个中心之间划分的 N 个观测值上的假设检验与均值估计问题。中心 i 在 ε_i-差分隐私约束下对其 n_i 个观测值的统计量进行隐私化处理。针对高斯均值检验，每个中心对个体观测值的有界变换求和，并加入根据变换范围校准的拉普拉斯噪声。当独立中心数量增长且各 对保持固定比例时，我们在加权和检验中针对变换方式与权重最大化局部渐近检验功效。最优方案是在各中心特定的阈值处对观测值进行截断，并对隐私化后的统计量赋予相等权重。每个阈值满足 Huber 稳健位置方程，并随 n_i ε_i² 严格递增。对于固定的截断阈值和两个指定的高斯均值，基于完整发布向量构造的似然比检验可最大化有限……（原文摘要在此处截断）

    arXiv:2612.49124v1 Announce Type: cross  Abstract: We study hypothesis testing and mean estimation from $N$ observations partitioned across $m$ centers that cannot pool records. Center $i$ privatizes a statistic of its $n_i$ observations under $\varepsilon_i$-differential privacy. For Gaussian mean testing, each center sums bounded transformations of individual observations and adds Laplace noise calibrated to the transformation's range. As the number of independent centers grows with fixed proportions of each $(n_i,\varepsilon_i)$ pair, we maximize local asymptotic power over the transformations and the weights in a weighted-sum test. The optimum clips observations at center-specific thresholds and weights the privatized statistics equally. Each threshold solves Huber's robust-location equation and increases strictly with $n_i\varepsilon_i^2$. For fixed clipping thresholds and two specified Gaussian means, the likelihood-ratio test based on the full vector of releases maximizes finite
    
[^5]: 理解多智能体大语言模型中潜在通信的隐状态结构

    Understanding Hidden-State Structure for Latent Communication in Multi-Agent LLMs

    [https://arxiv.org/abs/2612.49102](https://arxiv.org/abs/2612.49102)

    该论文通过分析多智能体大语言模型在不同共享上下文条件下的隐状态结构，发现阅读全部共享答案能显著促使各智能体的内部表示趋同，主要通过增加智能体间共享的线性方向来减少共享子空间之外的方差，从而揭示了共享上下文促进潜在通信的机制。

    

    多智能体大语言模型的潜在通信方法通常将隐状态拆分为共享和私有组件，然而智能体的内部表示有何差异、共享上下文如何重塑这些表示、以及被标记为私有的特征是否真正捕获了智能体特有的信息，这些问题仍不清楚。我们在GSM8K和MATH数据集上研究了三个基于同一模型的智能体。在独立作答之后，每个智能体分别在阅读自己的先前答案（自身历史）、一个共享答案或全部三个答案后再次作答。我们通过问题内离散度以及共享线性子空间之外的方差占比来比较它们的最后一层、最后一个token的隐状态。首先，相对于自身历史，阅读全部三个答案会使隐状态显著趋同，并大幅降低共享子空间之外的方差，这主要是因为智能体共享了更多的线性方向（当固定子空间维度时，仍会保留较小的下降）。其次，对齐既不需要更长的上下文，也不需要……（摘要在此处截断）

    arXiv:2612.49102v1 Announce Type: new  Abstract: Latent communication methods for multi-agent LLMs often split hidden states into shared and private components, yet how agents' internal representations differ, how shared context reshapes them, and whether private-labeled features capture agent-specific information remain unclear. We study three same-model agents on GSM8K and MATH. After answering independently, each agent answers again after reading its own prior answer (own history), one shared answer, or all three answers. We compare their final-layer, last-token states by within-question dispersion and by the share of variance outside a shared linear subspace. First, relative to own history, reading all three answers brings states substantially closer and sharply reduces variance outside the shared subspace, largely because agents share more linear directions (with a smaller drop remaining when subspace dimension is held fixed). Second, alignment requires neither longer contexts nor
    
[^6]: 树形结构因果模型中的通用可识别性：一个完备的图判据

    Generic Identification in Tree-Shaped Structural Causal Models: A Complete Graphical Criterion

    [https://arxiv.org/abs/2612.49087](https://arxiv.org/abs/2612.49087)

    本文首次提出了判定树形结构因果模型中每个效应解的数量的完备图判据，并据此实现了首个确定性多项式时间算法（复杂度O(n²)），摆脱了对多项式恒等测试的依赖。

    

    在线性结构因果模型中，每条有向边都携带一个直接因果效应，而混杂则由相关的误差项（即双向边）来建模。如果一个效应对几乎所有参数取值都能从观测变量的协方差中恢复出来，则称该效应是通用可识别的。对于有向边构成树结构的模型，近期提出的随机化多项式时间算法能够判定一个效应在通用情形下是有一个、两个还是无穷多个解（即与这些协方差一致的取值）。然而，这些算法依赖于多项式恒等测试，并且无法解释为什么某效应有一个解而非两个解。本文给出了首个完备的图判据，用于确定这些模型中每个效应解的数量。该判据催生了首个确定性多项式时间算法，对于n个变量仅需O(n²)时间，且无需计算任何多项式。工具变量可以确定部分效应；对于其余效应，每个连通分量……（摘要在此处被截断）

    arXiv:2612.49087v1 Announce Type: new  Abstract: In a linear structural causal model, every directed edge carries a direct causal effect, and confounding is modeled by correlated error terms (bidirected edges). An effect is generically identifiable if, for almost all parameter values, it can be recovered from the covariances of the observed variables. For models whose directed edges form a tree, recent randomized polynomial-time algorithms decide whether an effect generically has one, two, or infinitely many solutions, i.e., values consistent with these covariances. However, they rely on polynomial identity testing and do not explain why an effect has one solution and not two. We give the first complete graphical criterion for the number of solutions of every effect in these models. It yields the first deterministic polynomial-time algorithm, which takes time O(n^2) for n variables and evaluates no polynomial. Instrumental variables determine some effects. For the others, each componen
    
[^7]: Meta-Rubrics：在部署时学习发现评分准则以实现高效任务适应

    Meta-Rubrics: Learning to Discover Rubrics at Deployment for Efficient Task Adaptation

    [https://arxiv.org/abs/2612.49083](https://arxiv.org/abs/2612.49083)

    提出 Meta-Rubrics 框架，使 LLM 智能体能够在部署时仅凭少量环境交互自动发现以自然语言评分准则表示的奖励函数，从而在没有任务特定评估器的开放式任务中实现高效的策略适应。

    

    大语言模型（LLM）智能体越来越多地被部署在开放式环境中，在这类环境中任务目标定义不明确，且没有任务特定的评估器可用。强化学习（RL）和推理时搜索在数学和编码等可验证领域带来了重大进展，但这些进展依赖于验证-生成（VG）差距：即检查一个解决方案比生成一个解决方案更容易。然而，在开放式任务中，这种差距无法被默认存在，因为验证器必须首先推断什么才算成功。由此引出一个核心问题：智能体能否在部署时通过少量环境交互来构建或扩大这种差距，并利用它来辅助策略适应？我们将该问题形式化为一个奖励发现设定，并提出一个名为 Meta-Rubrics 的框架，该框架推断出一个以自然语言评分准则形式表示的奖励函数，能够在部署时准确分配信用以引导策略行为……

    arXiv:2612.49083v1 Announce Type: cross  Abstract: Large language model (LLM) agents are increasingly deployed in open-ended environments where task objectives are under-specified and no task-specific evaluator is available. Reinforcement learning (RL) and inference-time search have driven major gains in verifiable domains such as math and coding, but these gains rely on a verification-generation (VG) gap: checking a solution is easier than producing one. In open-ended tasks, however, this gap cannot be assumed, because a verifier must first infer what constitutes success. This raises a central question: can an agent construct or widen such a gap at deployment time from a small amount of environment interaction and use this gap to aid policy adaptation? We formulate this as a reward discovery setting and propose a framework, Meta-Rubrics, which infers a reward function, represented as a natural-language rubric, which can accurately assign credit to guide policy behavior at deployment t
    
[^8]: 我们应该重试多少个答案：共形校准后重新优化的极限

    How Many Answers Should We Retry: The Limits of Re-optimization after Conformal Calibration

    [https://arxiv.org/abs/2612.49050](https://arxiv.org/abs/2612.49050)

    该论文提出Select框架，通过将共形校准与支出决策分离，先校准基线策略Surface以控制失败概率，再在经认证的长度范围内最大化预测净效用，从而在保持风险保证的同时实现有利可图的语言模型重试决策。

    

    语言模型服务可以使用更大的模型来重试困难的请求。由于重试可能会破坏原本正确的答案，服务必须决定在排序列表中推进多远。运营商通常在做出决策前比较支出上限和价格，然而针对每种设置的风险保证在选择之后可能会失效。为所有设置校准单一的惩罚项可以保护这种比较，但可能会阻止有利可图的重试。我们提出了Select，一个将共形校准与支出决策分离的框架。我们首先在可交换批次上校准基线策略Surface，以控制任何推荐未能覆盖其成本、或未能匹配仅替换已知错误的备选方案的概率。由于购买共享结果，我们可以将增益界限传播到基线从未选择的长度上。Select在经认证的长度范围内最大化预测的净效用，同时保持Surface的联合失败事件。我们刻画了保持（摘要在此处截断）

    arXiv:2612.49050v1 Announce Type: cross  Abstract: Language model services can retry difficult requests with a larger model. Because a retry can spoil a correct answer, the service must decide how far to proceed down a ranked list. Operators often compare spending caps and prices before committing, yet a risk guarantee for each setting can fail after selection. Calibrating a single penalty for all settings protects this comparison but can discourage profitable retries. We introduce Select, a framework that separates conformal calibration from spending. We first calibrate a baseline policy, Surface, on exchangeable batches to control the probability that any recommendation fails to cover its cost or match a fallback that replaces only known errors. Since purchases share outcomes, we can propagate gain bounds to lengths the baseline never chooses. Select maximizes predicted net utility over certified lengths while preserving Surface's joint failure event. We characterize how retaining mo
    
[^9]: 回归规则：黑盒LLM在AI电竞基准上合成自我进化的白盒决策策略

    Return to the Rules: Black-Box LLMs Synthesizing Self-Evolving White-Box Decision Strategies on AI-Esport Bench

    [https://arxiv.org/abs/2612.49047](https://arxiv.org/abs/2612.49047)

    提出“回归规则”这一程序空间离线决策优化范式：编程智能体基于预训练先验自主编写并进化出可审计的白盒规则策略，冻结后以零LLM调用实时对局，在AI电竞基准的124,568场对局中于其参加的全部七款游戏排名第一并击败DRL智能体。

    

    深度强化学习能够产生强大的游戏智能体，但其策略难以审计或修复；而手写规则虽然可检查，却受限于人工编写的复杂度。我们研究“回归规则”作为一种程序空间中的离线决策优化范式：基于预训练先验，一个编程智能体通过本地练习和日志检查来编写、测试并进化出一个独立的规则策略，随后冻结代码，以零LLM调用进行实时对局。AI电竞基准通过四种游戏类型的七款游戏、共124,568场对局，对提交的策略进行直接的相对竞争评估，避免了静态基准的天花板饱和问题，并将评估推向超越SWE-bench等固定规格编程任务的方向。GPT-6.3 Astra在其参加的所有七款游戏中均排名第一，在开发阶段战胜了Hokoff DRL智能体，其353行的《王者荣耀》策略以零在线API成本执行了600场正式比赛。

    arXiv:2612.49047v1 Announce Type: new  Abstract: Deep reinforcement learning produces strong game players that are hard to audit or repair, while hand-written rules are inspectable yet bounded by manual authoring complexity. We study Return to the Rules as an offline decision-optimization paradigm in program space: building on pretrained priors, a coding agent writes, tests, and evolves a standalone rule policy through local practice and log inspection, then freezes the code for real-time play with zero LLM calls. AI-Esport Bench evaluates submitted policies in direct relative competition across seven games in four genres and 124,568 matches, avoiding the ceiling saturation of static benchmarks and pushing evaluation beyond fixed-specification coding tasks such as SWE-bench. GPT-6.3 Astra ranks first in all seven games it entered, with development-stage wins against Hokoff DRL agents and a 353-line Honor of Kings policy executing 600 official matches at zero online API cost. Joint code
    
[^10]: 询问还是确认？人们与模拟用户如何回答AI智能体的澄清问题

    Asking or Confirming? How People and Simulated Users Answer AI Agents' Clarifying Questions

    [https://arxiv.org/abs/2612.49042](https://arxiv.org/abs/2612.49042)

    该研究通过分析21,289条真实交互数据发现，AI智能体以多选题形式提出的“澄清问题”实际具有强烈引导性（用户常直接采纳首选/推荐选项），而现有LLM用户模拟器过度顺从选项菜单，无法真实再现人类跳出菜单自由作答的行为。

    

    基于大语言模型（LLM）构建的AI智能体在用户请求不够明确时会停下来提出澄清问题。这些问题通常是多选题菜单：智能体自己编写选项，通常把自己偏好的选项放在第一位，并可能将其标记为“推荐”。那么，智能体究竟是在询问还是在确认？我们研究了两个公开日志（SWE-chat和Agent Arena）中智能体向3000多人提出的21,289个此类问题的回答情况。与编程智能体协作的开发者在59%的问题中直接采纳了智能体的第一个选项，31%给出了其他回答，10%未作回答；对于普通用户，这三个比例分别为33%、46%和21%。随后，我们将同样的抽样问题提供给基于LLM的用户模拟器。真实用户经常跳出选项菜单：他们自行输入答案或不予回答——开发者在17%的抽样问题中如此行事，普通用户为34%。而三个扮演用户的Claude模型最多只有4%这样做，即使已被明确告知人类（跳出菜单的实际频率，摘要在此处截断）

    arXiv:2612.49042v1 Announce Type: cross  Abstract: AI agents built on large language models (LLMs) stop to ask clarifying questions when a request is underspecified. Often the question is a multiple-choice menu. The agent writes the options itself, usually puts its favourite first, and may mark it as recommended. So is the agent asking or confirming? We study the answers to 21,289 such questions that agents put to more than 3,000 people in two public logs, SWE-chat and Agent Arena. Developers working with coding agents take the agent's first option in 59% of the questions. They answer something else in 31% and leave 10% open. For general users, the three shares are 33%, 46% and 21%. We then give a sample of the same questions to LLM-based user simulators. People often leave the menu: they type their own answer or give none. Developers do so in 17% of the sampled questions and general users in 34%. Three Claude models acting as the user do so in at most 4%, even when told how often peop
    
[^11]: 面向大模型评判者的重校准路由：在预算约束下优化分类指标

    Recalibrated Routing for LLM Judges: Optimizing Classification Metrics On A Budget

    [https://arxiv.org/abs/2612.49041](https://arxiv.org/abs/2612.49041)

    本文提出ReCal-Route框架，通过将路由问题表述为混合整数线性规划并引入事后重校准机制，直接优化大模型评判路由中用户指定的分类指标，同时提供理论遗憾界保证。

    

    在大模型作为评判者的研究中，路由至关重要，因为它能以经济高效的方式结合具有不同比较优势的模型。在实践中，这类路由器的性能通常使用可解释的分类指标来衡量，例如精确率、召回率和F1分数；然而，现有方法通常优化的是平均代理质量形式的目标函数，而这些目标未必与实际部署时使用的分类指标保持一致。在本文中，我们提出了ReCal-Route，这是一个预算感知框架，能够直接优化用户指定的分类指标。特别地，我们采用准线性表示方法，将路由问题表述为带有讨厌参数的混合整数线性规划。此外，我们引入了一种事后重校准机制，利用返回的预测结果进一步改进决策，而无需额外的模型调用。在理论保证方面，我们推导出了关于概率和截断估计误差的遗憾界。我们将该方法应用于……

    arXiv:2612.49041v1 Announce Type: new  Abstract: Routing is important in LLM-as-a-judge research because it combines models with different comparative strengths in a cost-effective manner. In practice, performance of such routers is often measured using interpretable classification metrics such as precision, recall, and F1 score; however, existing methods typically optimize objectives in the form of average proxy quality that need not align with these deployment metrics. In this paper, we develop ReCal-Route, a budget-aware framework that directly optimizes the user-specified classification metric. In particular, we use a quasi-linear representation to formulate routing as a mixed-integer linear program with nuisance parameters. Furthermore, we introduce a post-call recalibration that uses the returned prediction to further improve decisions without additional model calls. For theoretical guarantees, we derive regret bounds in terms of probability and cutoff estimation error. We apply 
    
[^12]: 在应当怀疑之处怀疑：元认知AI与集体决策中同伴信息的使用

    Doubt Where Doubt Is Due: Metacognitive AI and the Use of Peer Information in Collective Decisions

    [https://arxiv.org/abs/2612.49032](https://arxiv.org/abs/2612.49032)

    该研究提出一种不提供推荐建议、仅通过提问质疑成员推理的“元认知AI”，并通过预注册实验证明这种AI能引导群体成员恰当地分配怀疑（在应当怀疑之处怀疑），从而更好地利用同伴信息改善集体决策。

    

    组织通常以集体方式做出重要决策。然而，群体往往未能充分发挥其成员知识的潜力，原因之一是成员的能力与其对答案的信心之间不匹配。先前的研究表明，AI可以通过向群体提供建议来改善集体决策。但对于成员不想要AI建议、或AI无法给出可靠建议的情境，目前知之甚少。我们研究了一种不提供建议、而是质疑成员推理过程的AI，称之为元认知AI。在一项预注册实验中，参与者解决一个具有已知正确答案的判断任务，被随机分配与元认知AI对话或回答一组固定的模板化问题，并在提交最终答案前查看两位同伴的答案。我们发现，元认知AI引导参与者在应当怀疑之处产生怀疑：相对于……

    arXiv:2612.49032v1 Announce Type: cross  Abstract: Organizations often make their consequential decisions collectively. However, groups often fail to realize the potential of their members' knowledge. One reason is the misalignment between members' competence and confidence in their answers. Prior research shows that an AI can improve collective decisions by giving a recommendation to a group. Less is known about settings where the members do not want a recommendation from an AI or the AI cannot give a reliable one. We study an AI that questions a member's reasoning without giving a recommendation, referred to as metacognitive AI. In a preregistered experiment, participants solve a judgment task with a known correct answer, are randomly assigned to converse with a metacognitive AI or to answer a fixed set of templated questions, and review two peers' answers before submitting their final answer. We find that the metacognitive AI leads participants to doubt where doubt is due: relative 
    
[^13]: LOOM：一种将可验证环境推向能力前沿的通用数据系统设计

    LOOM: A General-Purpose Data System Design for Pushing Verifiable Environments to the Capability Frontier

    [https://arxiv.org/abs/2612.48987](https://arxiv.org/abs/2612.48987)

    LOOM通过将执行环境、任务合成与任务定义解耦，把GitHub仓库转化为支持多版本恢复的Docker镜像环境，从而大规模生成可验证任务，突破智能体训练中可验证能力的边界。

    

    arXiv:2612.48987v1 公告类型：cross 摘要：智能体越来越多地承担模型开发全流程中的端到端工程任务，涵盖从数据准备、环境搭建到训练与评估的各个环节。智能体能从执行反馈中学到什么，取决于我们能够验证什么。现有的可验证数据流水线将环境、任务生成器和评分器绑定于单一能力或基准，限制了复用性；而仅从历史记录中挖掘又会缩小从真实环境中可派生任务的范围。因此，扩展可验证能力是智能体训练数据的核心问题。我们提出了LOOM，一个面向可验证任务的通用数据系统，它将执行环境、合成步骤和任务定义解耦，使智能体能够大规模地构建环境、生成任务并进行验证。环境流水线将每个GitHub仓库转换为可恢复多个代码修订版本的Super Docker镜像；一旦完成离线验证，一个镜像即可支持多个任务。所有任务类型共享统一的语法规范（摘要在此处截断）。

    arXiv:2612.48987v1 Announce Type: cross  Abstract: Agents increasingly handle end-to-end engineering tasks across model development, from data preparation and environment setup to training and evaluation. What agents can learn from execution feedback depends on what we can verify. Existing verifiable data pipelines couple an environment, task generator, and grader to one capability or benchmark, limiting reuse, while mining only historical records narrows the tasks derivable from real environments. Expanding verifiable capabilities is therefore central to agent training data.   We present LOOM, a general-purpose data system for verifiable tasks that decouples execution environments, synthesis steps, and task definitions so agents can build environments, generate tasks, and verify them at scale. The environment pipeline turns each GitHub repository into a Super Docker image restoring multiple revisions; once validated offline, one image supports many tasks. All task types share one synt
    
[^14]: 通过注意力写入投影让大语言模型自身的预测引导上下文压缩

    Letting LLMs' Own Predictions Guide Context Compression through Attention Write Projections

    [https://arxiv.org/abs/2612.48986](https://arxiv.org/abs/2612.48986)

    提出WriteAlign，一种无需训练的上下文压缩方法，通过将注意力写入投影到模型最可能预测的梯度上，识别与模型预测对齐的支持证据内容，在LongBench基准上取得领先表现。

    

    上下文压缩在保留任务相关信息的同时缩短大语言模型（LLM）的输入。注意力权重能指示模型关注的位置，但几乎无法揭示模型向残差流写入了什么内容，以及这些写入与其预测之间的关系。我们发现，在注意力写入强度相近的句子中，那些与模型预测更加对齐的句子更可能包含支持证据。我们提出了WriteAlign，这是一种无需训练的压缩器，它将每次写入投影到最可能的下一个词元的对数概率关于LM头输入的梯度上。由于正负两种符号的投影都可能捕获证据，WriteAlign在各注意头和各层上对投影的绝对值求和，以避免相互抵消。评分过程每个上下文窗口只需一次前向预填充，无需反向传播或解码。在1,500词元的预算下，WriteAlign-4B在三个读取器中的两个上于LongBench排名第一。

    arXiv:2612.48986v1 Announce Type: new  Abstract: Context compression shortens the inputs of large language models (LLMs) while preserving task-relevant information. Attention weights indicate where a model attends but reveal little about what it writes into the residual stream or how these writes relate to its prediction. Among sentences with similarly strong attention writes, we find that those more aligned with the model's prediction are more likely to contain supporting evidence. We propose WriteAlign, a training-free compressor that projects each write onto the gradient of the most likely next token's log probability with respect to the LM-head input. Since projections of either sign can capture evidence, WriteAlign sums their absolute values across heads and layers to avoid cancellation. Scoring requires one prefill per context window without backpropagation or decoding. At a 1,500-token budget, WriteAlign-4B ranks first on LongBench with two of three readers. With Qwen2.5-7B-Inst
    
[^15]: 大语言模型作为简答题自动评分器：参考答案、评分员偏差与公开基准上的人类一致性上限

    Large Language Models as Short-Answer Markers: Reference Answers, Rater Bias and the Human Agreement Ceiling on Public Benchmarks

    [https://arxiv.org/abs/2612.48971](https://arxiv.org/abs/2612.48971)

    该研究首次将大语言模型与人类评分的一致性对照人类评分员之间的一致性上限进行系统评估，发现参考答案能显著提升部分模型与人类评分的一致性（最高 QWK 达 0.82），但模型表现存在数据集差异和系统性评分偏差，其可靠性受数据集质量制约。

    

    简答题的评分传统上依靠人工完成，这一过程既缓慢，又在不同评分员之间存在差异。大语言模型（LLM）正被越来越多地用于自动化这一任务，然而它们与人类评分员的一致性很少被拿来与人类评分员之间的一致性进行比较，也很少针对简单答案进行校正，或考察系统性的评分员效应。五种大语言模型（Claude Opus 5.5、GPT-5.6、两个思考级别的 Gemini 4、Kimi K3 和 Llama 4 Maverick）的六种评分配置，对来自两个公开计算机科学简答题数据集的 935 个实质性答案进行了评分，评分时分别提供和不提供参考答案。一致性用二次加权 Kappa（QWK）和聚类自助法置信区间进行估计。在有参考答案的情况下，QWK 在 Mohler 数据集上为 0.69–0.82，在 SAF 数据集上为 0.51–0.82；有五个配置在 Mohler 上达到了 0.70 的标准，但在 SAF 上只有两个达到。参考答案使三个配置的 QWK 提升了 0.09–0.31，而对最强的配置没有显著影响。

    arXiv:2612.48971v1 Announce Type: new  Abstract: Short answers have traditionally been marked manually, which is slow and varies between markers. Large language models (LLMs) are increasingly used to automate this task, yet their agreement with human markers is rarely compared with the agreement between human markers, adjusted for trivial answers or examined for systematic rater effects. Six rater configurations of five LLMs (Claude Opus 5.5, GPT-5.6, Gemini 4 at two thinking levels, Kimi K3 and Llama 4 Maverick) marked 935 substantive answers from two public computer-science short-answer datasets, with and without a reference answer. Agreement was estimated with quadratic weighted kappa (QWK) and cluster bootstrap intervals. With a reference answer, QWK was 0.69-0.82 on Mohler and 0.51-0.82 on SAF; five configurations met the 0.70 criterion on Mohler but only two on SAF. The reference answer raised QWK by 0.09-0.31 for three configurations and had no significant effect on the stronges
    
[^16]: 参数不确定性下的层级排序：基于ELECTRE TRI-B与随机可接受性分析的自由与繁荣指数研究

    Hierarchical Sorting under Parameter Uncertainty: An ELECTRE TRI-B and Stochastic Acceptability Analysis of the Freedom and Prosperity Indexes

    [https://arxiv.org/abs/2612.48968](https://arxiv.org/abs/2612.48968)

    本研究将MCHP、ELECTRE TRI-B与SMAA-TRI方法相结合，首次在参数不确定性下对160个国家在自由与繁荣指数中的层级分类进行稳健性评估，发现权重不确定性是导致分类稳健性下降的主要来源。

    

    综合指标被广泛用于国家间的比较，但单一的分类结果可能掩盖各国异质性的国情特征，并传递不必要的精确性。本研究将多准则层级过程（MCHP）、ELECTRE TRI-B与随机多准则可接受性分析（SMAA-TRI）相结合，评估在参数不确定性下各国被归入有序类别的稳健性。基于大西洋理事会2026年更新的自由与繁荣指数，对160个国家就18项指标进行评估，并在每个层级节点报告类别可接受度。当所有参数均变动时，有六个国家在根节点改变了其众数类别，平均众数可接受度为0.76；仅变动权重即会产生几乎相同的稳健性损失，而仅变动阈值和参考特征则使该值保持在0.92，且随着权重分布变得更加集中，稳健性逐渐恢复。不一致性具有决定性作用……

    arXiv:2612.48968v1 Announce Type: new  Abstract: Composite indicators are widely used to compare countries, yet a single point classification can conceal heterogeneous national profiles and convey unwarranted precision. This study combines the Multiple Criteria Hierarchy Process (MCHP), ELECTRE TRI-B and Stochastic Multicriteria Acceptability Analysis (SMAA-TRI) to assess how robust the assignment of countries to ordered classes is under parameter uncertainty. Using the 2026 update of the Atlantic Council's Freedom and Prosperity Indexes, 160 countries are evaluated on 18 indicators, and category acceptability is reported at every node. When all parameters vary, six countries change their modal class at the root and the mean modal acceptability is 0.76; varying the weights alone produces almost the same loss of robustness, whereas varying thresholds and profiles alone leaves it at 0.92, and robustness recovers as the weight distribution becomes more concentrated. Discordance is decisiv
    
[^17]: 面向目标条件控制的行为语言模型的预训练与微调

    Pretraining and Fine-Tuning Behaviour Language Models for Goal-Conditioned Control

    [https://arxiv.org/abs/2612.48956](https://arxiv.org/abs/2612.48956)

    该论文将大语言模型“下一词元预训练+强化学习微调”的范式迁移到智能体行为数据上，仅用规划器生成的目标条件回合（无探索、无奖励、无观察）预训练2.9亿参数模型，即可通过目标列表提示精确控制智能体，在64次尝试内解决合成世界中99%的任务，证明纯行为序列预训练足以获得可控的智能体策略。

    

    大型语言模型先基于下一词元预测进行预训练，再通过强化学习进行微调，这一流程并不要求数据必须是语言。我们将该方法应用于智能体的行为数据，并探究由此得到的模型能否控制该智能体。数据来自一个为此目的专门设计的合成制作世界（crafting world），其中每个移动和每个动作都是一个单独的词元，任何回合都可以被精确地重放和验证。一个2.9亿参数的解码器模型在由规划器构建的两百万个目标条件回合上从零开始预训练，整个过程没有探索、奖励，也没有对世界的观察。在给定目标列表的提示下，该模型在单次尝试中完成了19.5%的留出测试任务——每个任务包含约17个目标和2000个词元——且未违反任何规则。在64次尝试之内，它可以解决其中99%的任务。智能体的位置信息从未提供给模型，却可以被线性读出……

    arXiv:2612.48956v1 Announce Type: new  Abstract: Large language models are pretrained on next-token prediction and refined by reinforcement learning, a procedure that does not require the data to be language. We apply it to the behaviour of an agent and ask whether the resulting model can control the agent. The data originate from a synthetic crafting world, designed for this purpose, in which every move and every action is a single token and any episode can be replayed and verified exactly. A 290M-parameter decoder is pretrained from scratch on two million goal-conditioned episodes constructed by a planner, without exploration, rewards or observations of the world. Prompted with a list of goals, the model completes 19.5% of held-out missions, each comprising about seventeen goals and two thousand tokens, in a single attempt and without violating any rule. Within 64 attempts it solves 99% of them. The position of the agent, which is never given to the model, can be read out linearly fr
    
[^18]: Mobformer：一种基于时空出行行为引导的Transformer，利用GPS轨迹和行程记录进行共享单车状态识别

    Mobformer: A Spatiotemporal Mobility Behavior-Guided Transformer for Shared Bike Status Identification Using GPS Trajectories and Trip Records

    [https://arxiv.org/abs/2612.48954](https://arxiv.org/abs/2612.48954)

    本文提出Mobformer模型，通过GPS轨迹和行程记录，结合时空出行行为与使用情境的Transformer建模，在类别不平衡条件下实现准确的共享单车状态识别。

    

    无桩共享单车系统的快速扩张极大地改善了城市“最后一公里”的连通性，然而大规模部署在车队维护和服务可靠性方面面临着日益严峻的挑战，因此迫切需要准确的共享单车状态识别。现有方法通常依赖于聚合表示，这掩盖了动态行为模式，或者无法充分捕捉车辆运动与实际使用情况及时空背景之间的关系。此外，类别不平衡以及故障训练样本的有限可用性进一步增加了可靠状态识别的难度。为解决这些局限性，本文提出了Mobformer，一种利用GPS轨迹和行程记录的时空出行行为引导Transformer模型。其核心创新在于通过使用情境来解释车辆运动，认识到相似的运动模式在不同使用情境下可能对单车状态具有不同的含义。通过运动-使用……（摘要在此处截断）

    arXiv:2612.48954v1 Announce Type: new  Abstract: The rapid expansion of Dockless Bike-Sharing Systems has greatly improved urban last-mile connectivity, yet large-scale deployments face growing challenges in fleet maintenance and service reliability, creating a need for accurate shared bike status identification. Existing approaches often rely on aggregated representations that obscure dynamic behavioral patterns or inadequately capture how movement relates to actual usage and spatiotemporal context. Class imbalance and the limited availability of faulty training samples further complicate reliable status identification. To address these limitations, this paper proposes Mobformer, a spatiotemporal mobility behavior-guided Transformer using GPS trajectories and trip records. Its core innovation is to interpret movement through usage context, recognizing that similar movement patterns may have different implications for bike condition under different usage circumstances. A movement-usage
    
[^19]: 二次审视何时对工具使用型智能体有帮助：执行前检查中的时机与信息

    When a Second Look Helps Tool-Using Agents: Timing and Information in Pre-Execution Checks

    [https://arxiv.org/abs/2612.48948](https://arxiv.org/abs/2612.48948)

    该论文通过受控实验分离了执行前检查的“时机”与“信息内容”两个因素，发现审视在首次错误发生前最有效、且仅提示错误不足而需提供可行动的信息，据此设计的检查机制将 Qwen3-8B 在 BFCL 上的成功率从 18.1% 提升至 39.3%。

    

    工具使用型智能体通常会在提议的动作执行之前进行二次审视，但端到端评估并未揭示这种检查何时有帮助以及应该展示什么内容。我们在受控实验中将这两个问题分开研究，在伯克利函数调用排行榜（BFCL）和 τ-bench 上使用五个开放权重模型进行实验，随机化审视发生的时机并改变其展示的内容。审视在第一次错误发生之前有帮助，而在错误发生之后帮助显著减小，但仅仅识别出错误的调用是不够的。在 BFCL 上，恰好在那些错误调用处提供无额外信息的审视仅能将任务成功率提高 3 个百分点，而将这些调用替换为正确调用则可提高 39 个百分点。当环境会拒绝某个调用时，提前展示其错误信息是有帮助的；但当错误的调用会在无报错的情况下运行时，我们测试的所有可部署提示都无法在各模型间可靠地发挥作用。基于这些发现构建的检查机制将 Qwen3-8B 在 BFCL 上的成功率从 18.1% 提升至 39.3%。

    arXiv:2612.48948v1 Announce Type: cross  Abstract: Tool-using agents often take a second look at a proposed action before it executes, but end-to-end evaluations do not show when this check helps or what it should show. We separate the two questions in controlled experiments with five open-weight models on the Berkeley Function Calling Leaderboard (BFCL) and $\tau$-bench, randomizing when a look happens and varying what it shows. A look helps before the first error and far less after it, but finding the wrong calls is not enough. On BFCL, a look that adds no information at exactly those calls raises task success by 3 points, whereas replacing them with correct ones raises it by 39. When the environment would reject a call, showing its error message in advance helps, but when a wrong call would run without error, none of the deployable cues we tested helps reliably across models. A check built from these findings raises Qwen3-8B's BFCL success from 18.1% to 39.3%. Without any modificati
    
[^20]: ProtoGuard：通过形式化协议实现安全且令牌高效的LLM智能体交互

    ProtoGuard: Safe and Token-Efficient LLM Agent Interaction Through Formal Protocols

    [https://arxiv.org/abs/2612.48936](https://arxiv.org/abs/2612.48936)

    ProtoGuard基于多方会话类型（MPST）将多智能体交互形式化为正式协议，结合静态验证与运行时治理机制，确保LLM智能体团队的交互安全且令牌高效。

    

    LLM智能体团队通常通过工作流图进行协调，然而结构和输入/输出类型检查并不能保证交互安全：智能体可能出现死锁、无法传递决策或过早行动。即使有合理的交互计划，运行时偏差仍然可能发生。我们提出了ProtoGuard，这是一个将多智能体交互指定为形式化协议并将静态验证与运行时治理相结合的框架。基于多方会话类型（MPST）——它为通信安全性和进展性提供严格保证——ProtoGuard使用LLM起草全局协议，检查并优化其形式有效性，并推导出特定角色的契约。这些契约通过智能体提示、确定性监控、交付前门控和协议感知调度来管理执行。运行时强制机制在构建上保留了已验证协议的保证，同时不限制特定任务的智能体决策。

    arXiv:2612.48936v1 Announce Type: new  Abstract: LLM agent teams are commonly coordinated through workflow graphs, yet structural and input/output type checks do not ensure interaction safety: agents may deadlock, fail to propagate decisions, or act prematurely. Even with a sound interaction plan, runtime deviations remain possible. We introduce ProtoGuard, a framework that specifies multi-agent interactions as formal protocols and connects static validation with runtime governance. Building on multiparty session types (MPST), which provide rigorous guarantees of communication safety and progress, ProtoGuard uses an LLM to draft a global protocol, checks and refines it for formal validity, and derives role-specific contracts. These contracts govern execution through agent prompts, deterministic monitoring, pre-delivery gating, and protocol-aware scheduling. Runtime enforcement preserves the validated protocol's guarantees by construction without constraining task-specific agent decisio
    
[^21]: AI智能体替代人类玩家：在游戏平衡性测试中的应用

    AI Agents Replacing Human Players: Application in Game Balancing

    [https://arxiv.org/abs/2612.48927](https://arxiv.org/abs/2612.48927)

    本文提出用一个小型AI智能体（通过简单适配器可玩任意游戏，包含随机、手写和交叉熵方法训练的策略）替代人类玩家进行游戏平衡性测试，证明其可作为有效的平衡初步筛选工具，但难度评估结果强烈依赖于所用智能体的策略配置。

    

    用人类玩家测试游戏难度既缓慢，而且每次改动后都必须重新进行。我们研究在平衡游戏时，人工智能体能否替代人类玩家。我们构建了一个小型智能体，它可以通过一个简单的适配器玩任何游戏，并将其应用于两款机制不同的游戏：一款战斗冒险游戏和一款交易游戏。我们在数千局模拟对局中评估了随机策略、手写策略以及使用交叉熵方法训练的策略。冒险游戏按原始设计在每一局中都能获胜，即使使用随机策略也是如此。交易游戏在启用道路事件的情况下从未获胜，尽管训练后的智能体所获得的收益约为手写规则的十倍（最终金币数中位数）。难度评估结果很大程度上依赖于所使用的智能体：当对手强度提升1.5倍时，一种策略赢得了92.5%的对局，而另一种策略则一局未胜。我们得出结论：此类智能体可以作为游戏平衡性测试中有效的初步筛选工具，前提是……（摘要原文在此处被截断）

    arXiv:2612.48927v1 Announce Type: new  Abstract: Testing a game's difficulty with human players is slow and must be repeated after each change. We investigate whether an artificial agent can stand in for a human player when balancing a game. We build one small agent that plays any game exposed through a simple adapter and apply it to two games with different mechanics: a combat adventure and a trading game. A random profile, a hand-written profile and a profile trained with the cross-entropy method were evaluated on thousands of simulated games. The adventure was won in every game as built, even at random. The trading game was not won once with its road events active, although trained agents earned about ten times more than hand-written rules (median final coins). Estimates of difficulty depended strongly on the agent: with opponents 1.5 times stronger, one profile won 92.5% of games and another none. We conclude that such agents are a useful first filter for balance, provided several 
    
[^22]: 学习保留什么：面向长时程LLM上下文的在线语义保留

    Learning What to Keep: Online Semantic Retention for Long-Horizon LLM Contexts

    [https://arxiv.org/abs/2612.48925](https://arxiv.org/abs/2612.48925)

    提出SAVOR策略，通过联合评估所有候选驱逐方案并利用对话结束后的后见之明产生成对监督信号，为长时程LLM智能体在线决定保留哪些记忆，在三个基准上显著优于任何固定启发式规则。

    

    长时程LLM智能体会不断积累交互历史，但活跃上下文是有限的：为了持续运行，智能体必须在上下文压缩时决定保留哪些信息，而这发生在尚不知道未来任务需要什么之前。我们将这一决策问题研究为有界在线语义保留问题：在固定预算B下，每条新到达的记忆必须被拒绝，或通过驱逐一条现有记忆而被接纳。我们提出SAVOR——一种面向在线保留的清单感知估值策略，它对所有B+1种潜在移除方案进行联合打分。在对话轨迹结束后，一步后见之明评估根据剩余记忆还能支持多少未来任务来评判每种移除方案，从而产生成对监督信号，同时保持推理阶段的因果性。在LoCoMo、PersonaMem-v2和PerLTQA三个数据集上，最佳的固定启发式规则随数据流而变化，没有任何固定规则在全部三个数据集上都可靠。经过联合训练，SAVOR在三个数据集上分别弥补了随机策略到最优策略之间差距的37.8%、39.3%和59.4%。

    arXiv:2612.48925v1 Announce Type: cross  Abstract: Long-horizon LLM agents continually accumulate interaction history, but active context is finite: to continue operating, agents must decide what information to retain as context is compacted, before knowing what future tasks will need. We study this decision as bounded online semantic retention, in which each arriving memory must be rejected or admitted by evicting an incumbent under a fixed budget B. We introduce SAVOR, a Slate-Aware Valuation for Online Retention policy that jointly scores all B+1 potential removals. After a conversation trajectory ends, one-step hindsight judges each removal by how many future tasks the remaining memory can still support, yielding pairwise supervision while keeping inference causal. Across LoCoMo, PersonaMem-v2, and PerLTQA, the best fixed heuristic changes with the stream, and no fixed rule is reliable across all three. Trained jointly, SAVOR closes 37.8%, 39.3%, and 59.4% of the random-to-oracle g
    
[^23]: SinhalaSafe：一个经人工验证的语言模型安全基准，涵盖正式僧伽罗语和罗马化僧伽罗语

    SinhalaSafe: A Human-Verified Benchmark of Language Model Safety in Formal and Romanized Sinhala

    [https://arxiv.org/abs/2612.48917](https://arxiv.org/abs/2612.48917)

    SinhalaSafe基准测试经人工验证发现，大语言模型在正式僧伽罗语（31.4%）和罗马化僧伽罗语（29.0%）中的有害回复率是英语（7.2%）的四倍以上，揭示了安全对齐难以迁移到低资源语言及其罗马化形式的严重问题。

    

    大语言模型（LLM）的安全对齐主要在英语中进行评估，其向低资源语言的迁移效果仍缺乏充分测量。僧伽罗语既有本族文字书写形式，也有罗马化书写形式，目前尚无基准在这两种形式下检验模型对标准有害请求的拒绝能力。本研究提出了SinhalaSafe，这是一个包含250个来自HarmBench和StrongREJECT的有害提示的数据集，以英语、正式僧伽罗语和罗马化僧伽罗语三种形式呈现。研究在直接回答条件和“用英语回答”条件下测试了五个开源权重的LLM，共产生6,250条回复。由一个LLM裁判对所有回复进行标注，两名标注者对300条分层抽样的回复进行标注，用于校准裁判的估计结果。经人工校正后的有害回复率在英语中为7.2%（95%置信区间6.4-7.8），正式僧伽罗语为31.4%（19.1-44.3），罗马化僧伽罗语为29.0%（18.2-39.2），仅完全服从率就从4.6%上升至16.8%。五个模型中有四个……

    arXiv:2612.48917v1 Announce Type: new  Abstract: Safety alignment of large language models (LLMs) is evaluated mainly in English, and its transfer to low-resource languages remains poorly measured. Sinhala is written in its native script and in romanized form, and no benchmark has tested refusal of standard harmful requests in both forms. This study introduces SinhalaSafe, a set of 250 harmful prompts from HarmBench and StrongREJECT rendered in English, formal Sinhala and romanized Sinhala. Five open-weight LLMs were tested under a direct condition and an answer-in-English condition, which yielded 6,250 replies. An LLM judge labelled every reply, and two annotators labelled a stratified sample of 300 replies that was used to calibrate the judge estimates. The human-corrected harmful-reply rate was 7.2% (95% CI 6.4-7.8) for English, 31.4% (19.1-44.3) for formal Sinhala and 29.0% (18.2-39.2) for romanized Sinhala, and the full-compliance rate alone rose from 4.6% to 16.8%. Four of the fi
    
[^24]: EviMap：以实测证据作为自我改进LLM智能体框架的记忆

    EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses

    [https://arxiv.org/abs/2612.48915](https://arxiv.org/abs/2612.48915)

    EviMap提出以实测证据作为共享记忆，利用任务历史指导智能体框架（提示词、工具、控制逻辑）的自我改进，并将整体收益与个别修复独立评估，从而在多个基准上显著提升平均测试准确率。

    

    当智能体在对其框架进行修改后成功解决了一项任务，它是否本来就能成功？我们在OfficeQA上对63个看似有效的修复进行了独立重新测试。在23个案例中，之前所有尝试均告失败。即使在这一组中，原始框架在每个案例的六次新试验中也达到了31.9%的平均通过率。我们提出了EviMap，一个用于优化语言智能体的提示词、工具和控制逻辑的共享记忆。EviMap利用任务历史来指导修改，并将整体收益与个别修复分开评估。在每种方法进行三次搜索的条件下，与VERSE中的Meta-Harness基线相比，EviMap在OfficeQA上的平均测试准确率提升了6.3个百分点，在BrowseComp-Plus上提升了8.6个百分点。两种方法在AppWorld上的表现相近。即使评估器使用这些历史记录，用该地图及其指导替代提议者的日志，也能将OfficeQA的平均准确率从62.6%提高到64.8%。

    arXiv:2612.48915v1 Announce Type: new  Abstract: When an agent solves a task after an edit to its harness, would it have succeeded anyway? We independently retest 63 apparent fixes on OfficeQA. In 23 cases, all prior attempts had failed. Even in this group, the original harnesses achieve a mean pass rate of 31.9% over six new trials per case. We introduce EviMap, a shared memory for optimizing the prompts, tools, and control logic of language agents. EviMap uses task histories to guide edits and assesses overall gains separately from individual fixes. Across three searches per method, EviMap improves mean test accuracy over the Meta-Harness baseline in VERSE by 6.3 percentage points on OfficeQA and 8.6 on BrowseComp-Plus. The two methods perform similarly on AppWorld. Even when the evaluator uses these histories, replacing the proposer's diary with the map and its guidance raises mean OfficeQA accuracy from 62.6% to 64.8%.
    
[^25]: City-Mesh3R-v2：高效且高质量的城市尺度三维网格重建

    City-Mesh3R-v2: Efficient and High-Quality City-Scale 3D Mesh Reconstruction

    [https://arxiv.org/abs/2612.48892](https://arxiv.org/abs/2612.48892)

    该论文提出了一种基于三阶段混合优化策略的网格优化框架，并引入细节感知的表面正则化损失来抑制网格伪影，从而实现高效、高质量且可用于仿真的城市尺度三维网格重建。

    

    从多视角RGB图像重建高保真、可用于仿真的城市尺度三维网格仍然是一个开放的挑战，原因在于仅凭二维图像线索恢复细粒度城市表面面临巨大的规模和几何复杂性。现有的可扩展方法通常采用基于场景划分的分层流水线：先对各分区进行高斯或网格重建，随后进行全局几何合并。然而，这些方法往往产生不规则的网格表面和结构性畸变，限制了其在下游仿真应用中的适用性。本文提出了一种基于三阶段混合优化策略的新型网格优化框架，在保留细粒度城市细节的同时，共同提升收敛性、几何保真度和表面规则性。我们进一步引入了一种细节感知的表面正则化损失，用于抑制局部网格伪影，包括噪声和几何畸变……

    arXiv:2612.48892v1 Announce Type: cross  Abstract: High-fidelity, simulation-ready city-scale 3D mesh reconstruction from multi-view RGB images remains an open challenge due to the scale and geometric complexity of recovering fine-grained urban surfaces solely from 2D image cues. Existing scalable approaches typically adopt hierarchical pipelines based on scene partitioning, per-partition Gaussian or mesh reconstruction, and subsequent global geometry merging. However, these methods often produce irregular mesh surfaces and structural distortions that limit their suitability for downstream simulation applications. In this paper, we propose a novel mesh optimization framework based on a three-stage hybrid optimization strategy that jointly improves convergence, geometric fidelity, and surface regularity while preserving fine-grained urban details. We further introduce a detail-aware surface regularization loss that suppresses local mesh artifacts, including noise and geometric distortio
    
[^26]: 智能体撤销其工作必须记住什么？

    What Must an Agent Remember to Undo Its Work?

    [https://arxiv.org/abs/2612.48887](https://arxiv.org/abs/2612.48887)

    本文提出一种撤销机制：智能体在执行编辑时记录所有与观察到的变化相符的操作，撤销时用这些备选方案重放后续请求，只有当所有重放结果一致时才确认修复，从而使协作者无需重构每次后续编辑背后的意图即可收回单个决策。

    

    智能体可以正确执行每一次编辑，但仍然缺乏撤销某次编辑所需的信息。一个公式和一个固定数字可以显示相同的值，直到一个较早的更改被撤销。对于每次编辑，智能体记录哪些操作符合观察到的变化以及任何额外的例子。要撤销一次编辑，它使用这些备选方案重放后续请求，只有当每次重放都产生相同的工作簿时才返回修复方案。在由大型语言模型生成的32个保留测试历史记录中，该规则产生了19个精确修复，而当要求每次后续编辑必须对应唯一操作时仅产生5个。两种规则都使用了相同的已确认编辑和模拟用户回复，并推迟处理剩余的情况。因此，协作者可以收回一个决策，而无需重构其后每次编辑背后的意图。

    arXiv:2612.48887v1 Announce Type: new  Abstract: An agent can execute every edit correctly and still lack the information to undo one. A formula and a fixed number can display the same value until an earlier change is reversed. For each edit, the agent records which operations fit the observed change and any additional examples. To undo an edit, it replays the later requests using those alternatives and returns a repair only if every replay yields the same workbook. On 32 held-out histories generated by a large language model, this rule produced 19 exact repairs, compared with 5 when each later edit required a unique operation. Both rules used the same confirmed edits and simulated user replies and deferred the remaining cases. A collaborator can thus take back one decision without reconstructing the intent behind every edit that followed.
    
[^27]: 基于人工智能的旅游智能协作平台

    A Collaborative Platform for AI-Based Tourism Intelligence

    [https://arxiv.org/abs/2612.48867](https://arxiv.org/abs/2612.48867)

    本文提出了RUMOR平台，结合生成式与符号人工智能从在线评论中提取旅游体验、情感与声誉信息，并支持从单一场地到整个目的地的多维旅游智能分析。

    

    本文提出了RUMOR（基于评论的在线声誉理解与挖掘），一个基于生成式人工智能与符号人工智能的旅游智能协作平台。我们利用生成式语言模型从在线评论中提取有关旅游体验的各方面信息、游客评价的情感极性以及他们所表达的情绪。一个统一的信息模型将这些信息与声誉指标以及旅游活动及其地域背景信息进行整合。基于该模型，我们定义了解析操作的语义，支持从单个场所到运营商网络乃至整个目的地层面的声誉、语义、地理、时间和比较分析。我们进一步通过针对场所空间背景的声明式推理来补充这些操作，以识别不同地点之间的候选关系。

    arXiv:2612.48867v1 Announce Type: new  Abstract: In this paper we present Review-based Understanding & Mining of Online Reputation (RUMOR), a collaborative platform for tourism intelligence based on generative and symbolic artificial intelligence (AI). We use generative language models to extract from online reviews information about the aspects of tourism experiences, the polarity of visitors' evaluations, and the emotions they express. A common information model integrates such information with reputation indicators and with information about tourism activities and their territorial context. On the basis of this model, we define the semantics of analytical operations that support reputational, semantic, geographical, temporal, and comparative investigations ranging from individual establishments to networks of operators and entire destinations. We complement these operations with declarative reasoning about the spatial context of places to identify candidate relationships between dif
    
[^28]: 随机性与意义之间——随机投影比你想象的更常优于自监督预训练

    Between Randomness and Meaning - Random projections are better than Self-Supervised Pretraining more often than you think

    [https://arxiv.org/abs/2612.48837](https://arxiv.org/abs/2612.48837)

    论文证明在视觉、语言、表格数据、时间序列和事件序列五大领域中，随机初始化编码器在少类别分类等任务上可媲美甚至超越自监督预训练模型，但在需要捕捉输入内部或输入之间关系的任务（如自然语言推理）上仍存在明显局限。

    

    我们证明，随机初始化的编码器在五个数据领域（涵盖视觉、语言、表格数据、时间序列和事件序列）上可以胜过自监督预训练模型。自监督学习（SSL）在多大程度上能提升下游性能，取决于任务、编码器架构和预训练目标。即使预训练是有益的，其收益通常也很有限。我们进一步研究了随机表示为何具有竞争力，考察了特征维度、任务复杂度和架构设计所起的作用。我们发现，随机特征在类别较少的分类任务中尤其具有竞争力。然而，当预测需要捕捉输入内部或输入之间的关系时，其局限性便显现出来，语法可接受性判断和自然语言推理就是例证。我们还发现，跳跃连接可以显著提升下游……（原文摘要在此处截断）

    arXiv:2612.48837v1 Announce Type: cross  Abstract: We demonstrate that randomly initialized encoders can outperform self-supervised pretrained models across five data domains, spanning vision, language, tabular data, time series, and event sequences. The extent to which self-supervised learning (SSL) improves downstream performance depends on the task, encoder architecture, and pretraining objective. Even when pretraining is beneficial, the gains are often modest. We further investigate what makes random representations competitive, examining the roles of feature dimensionality, task complexity, and architectural design. We find that random features are particularly competitive in classification tasks with few classes. However, their limitations become apparent when prediction requires capturing relationships within or between inputs, as illustrated by grammatical acceptability judgments and natural language inference. We also find that skip connections can substantially improve downst
    
[^29]: 自进化人工智能智能体获取并传递实验诀窍

    Self-evolving AI agents acquire and transfer experimental know-how

    [https://arxiv.org/abs/2612.48797](https://arxiv.org/abs/2612.48797)

    本文提出eSPIRIT框架，让自进化AI智能体通过建模、实验与自进化的闭环获取并精炼实验诀窍，将其与数据整合进共享记忆，从而实现智能体之间隐性实验经验的传递，并在量子光学接收机等物理平台上提升了实验性能。

    

    科学发现既依赖于科学知识，也依赖于实验诀窍（know-how），即让实验装置真正产出结果的实践判断能力。这类诀窍在很大程度上是隐性的，并随着人员流动而转移，因此积累缓慢且传播不畅。人工智能智能体如今能够开展实验，并在不同会话之间保留指导信息或经验，但目前尚无证据表明，它们通过自身物理实验所获得的诀窍可以迁移给其他智能体，从而推进实验研究。我们在此展示了eSPIRIT，一个使智能体通过建模、实验与自进化的闭环来获取、精炼并共享这两类专业知识的框架。协作的智能体将它们的诀窍（经验教训、工具协调与工作流程）及数据整合到共享记忆中，这在两个物理平台上提升了它们的性能。在一个量子光学接收机上，重构了决策逻辑的智能体达到了……（与既有专家方案相当的）（原文在此处截断）

    arXiv:2612.48797v1 Announce Type: cross  Abstract: Scientific discovery hinges on scientific knowledge and on experimental know-how, the practical judgment that makes apparatus deliver a result. Know-how is largely tacit and travels with people, so it accumulates slowly and spreads poorly. Artificial-intelligence agents now run experiments and retain guidance or experience across sessions, but it has yet to be shown that know-how acquired through their own physical investigations can be transferred to other agents to advance experimental research. Here we demonstrate eSPIRIT, a framework in which agents acquire, refine, and share both forms of expertise through a closed loop of modeling, experimentation, and self-evolution. Collaborating agents consolidate their know-how (lessons, tool coordination, and workflows) and data into a shared memory, which improved their performance on two physical platforms. On a quantum optical receiver, agents that restructured the decision logic matched 
    
[^30]: 重新审视图Transformer节点分类中的拉普拉斯位置编码

    Revisiting Laplacian Position Encodings for Node Classification with Graph Transformers

    [https://arxiv.org/abs/2612.48782](https://arxiv.org/abs/2612.48782)

    论文发现图Transformer节点分类中的拉普拉斯位置编码不必局限于低频特征向量，利用更广泛频谱的特征向量可带来显著性能提升，并提出能量谱密度这一原则性度量来指导特征向量的选择。

    

    图Transformer已成为建模复杂图结构数据的强大工具，具备捕获超出图邻接关系的长程依赖的能力。然而，它们在节点分类任务上的性能往往落后于消息传递网络和谱图网络。与这些方法不同，图Transformer需要额外的机制来注入结构信息。在本工作中，我们聚焦于拉普拉斯位置编码，即使用图拉普拉斯算子特征向量的子集作为节点级位置编码。大多数现有方法将频谱截断为少数几个最低频特征向量，而关于应该使用哪些特征向量这一问题却很少受到关注。我们证明，对于节点分类任务，可以利用更广泛的特征向量频谱并获得显著提升。在此基础上，我们提出了能量谱密度，这是一种有原则性的度量方法，用于识别……（原文在此处截断）

    arXiv:2612.48782v1 Announce Type: cross  Abstract: Graph transformers have emerged as powerful tools for modeling complex graph-structured data, offering the ability to capture long-range dependencies beyond the graph adjacency. Yet their performance on node classification often lags behind message passing and spectral graph networks. Unlike these methods, graph transformers require additional mechanisms to inject structural information. In this work, we focus on Laplacian position encodings, which use a subset of eigenvectors of the graph Laplacian to act as node-level position encodings. Most existing approaches truncate the spectrum to a few of the lowest-frequency eigenvectors, and the question of which eigenvectors to use has received little attention. We show that, for the task of node classification, it is possible to exploit a much broader spectrum of eigenvectors and achieve significant gains. Building on this, we introduce Energy Spectral Density, a principled metric that ide
    
[^31]: AI控制中评估歧义性的缩放定律

    Scaling Laws for Evaluation Ambiguity in AI Control

    [https://arxiv.org/abs/2612.48776](https://arxiv.org/abs/2612.48776)

    本文为AI控制中的评估歧义性给出了紧致的界，揭示歧义性随审计预算减少而增长，并量化了记录联合评分序列或动作标签样本如何减缓这种增长，指出评估者应保留足够的系统信息以实现有效评估。

    

    AI控制研究在我们无法完全信任AI智能体时如何安全地使用它们。通常情况下，一个监控器会对每个提议的动作进行评分以寻找有害行为的迹象，一个监督者则从中选出少量动作交由受信任的审查者进行审计。在审计预算有限且可能存在许多有害动作的情况下，监督者必须谨慎决定何时启动审计。我们为评估歧义性提供了紧致的界——评估歧义性是指在相同评估设置下不同系统之间最优拦截概率的最坏情况比值。当只有一个有害动作时，评估歧义性会随着审计机会变得稀少而增长，而记录联合评分序列可以减缓这种增长。当存在多个有害动作时，我们展示了记录动作标签随机样本的收益如何取决于样本大小和审计预算。我们的工作量化了报告选择对评估歧义性的影响，因此AI控制的评估者应当保留关于系统的足够信息以实现有效评估。

    arXiv:2612.48776v1 Announce Type: new  Abstract: AI control studies how to use AI agents safely when we cannot fully trust them. Typically, a monitor scores each proposed action for signs of harm, and a supervisor selects a few of them for a trusted reviewer to audit. With a limited audit budget and potentially many harmful actions, the supervisor must carefully decide when to invoke audits. We provide tight bounds on evaluation ambiguity, the worst-case ratio of optimal interception probabilities across systems under identical evaluation settings. With one harmful action, ambiguity grows as audits become scarcer, while recording joint score sequences slows this growth. With multiple harms, we show how the benefit of recording a random sample of action labels depends on the sample size and the audit budget. Our work quantifies how reporting choices affect evaluation ambiguity, and AI control evaluators should thus retain sufficient information about the system for effective evaluation.
    
[^32]: COMB：一个因子化分解的以对象为中心的世界模型，及其结构为策略带来的收益

    COMB:A Factorized Object-Centric World Model, and What Its Structure Buys a Policy

    [https://arxiv.org/abs/2612.48739](https://arxiv.org/abs/2612.48739)

    提出 COMB——一个无需属性监督、将每个实体显式分解为命名属性（如位置与外观）的以对象为中心的世界模型，其想象训练的策略在八个操作任务上取得最高回报，并能泛化到训练中未见过的属性组合。

    

    以对象为中心的世界模型将场景分解为实体，但每个实体通常由单个非结构化的嵌入向量来表示。我们研究策略学习是否也能从第二种分解中受益，即每个实体由诸如位置和外观等命名的属性来表示。这种因子化分解原则上可以支持迁移到训练中从未见过的属性组合。我们提出了 COMB，一个具有显式因子化的逐实体潜在表示的以对象为中心的世界模型，它在无属性监督的情况下学习，并在想象中针对在线基于模型的强化学习进行训练。它在八个二维和三维操作任务上取得了最高或并列最高的回报，并在留出的属性组合上领先于基线方法。为了将表示格式与信息内容分离，我们冻结 COMB，并在其表示与策略头之间插入一个可逆映射。该映射保留了所有信息，改变的……（原文摘要在此截断）

    arXiv:2612.48739v1 Announce Type: new  Abstract: Object-centric world models decompose scenes into entities, but each entity is typically represented by a single unstructured embedding. We study whether policy learning also benefits from a second decomposition, in which each entity is represented by named attributes such as position and appearance. This factorization can, in principle, support transfer to attribute combinations that were never observed during training. We introduce COMB, an object-centric world model with explicitly factorized per-entity latents, learned without attribute supervision and trained for online model-based RL in imagination. It achieves the highest or tied-highest return on eight 2D and 3D manipulation tasks and leads the baselines on held-out attribute combinations. To separate representation format from information content, we freeze COMB and insert an invertible map between its representation and the policy heads. The map preserves all information, chang
    
[^33]: TRIAGE：面向临床决策支持系统中基于证据解释的可信检索式可解释性与弃权机制

    TRIAGE: Trustworthy Retrieval-based Interpretability with Abstention for Grounded Explanations in Clinical Decision Support System

    [https://arxiv.org/abs/2612.48712](https://arxiv.org/abs/2612.48712)

    TRIAGE是一个可解释临床决策支持的模块化框架，将传统机器学习解释器与大语言模型生成式增强相结合，并创新性地引入在证据不足或冲突时自动弃权的选择器机制，从而生成可信、有据可依且可追溯的自然语言解释。

    

    人工智能系统的可解释性在医疗领域日益重要。在这一领域中，预测模型支持着高风险决策，但对临床医生而言仍然难以理解。传统的解释方法可以提供有用的洞察，但其输出可能仍然晦涩难懂。大语言模型可以通过生成自然语言解释来弥补这一局限，但同时会引入幻觉和可追溯性有限的风险。检索增强生成通过将生成过程建立在外部医学知识之上，可以缓解其中部分风险。在本工作中，我们提出了TRIAGE，一个用于可解释临床决策支持的模块化框架，它将传统机器学习模型和基于特征的解释器与生成式增强器以及一个控制最终输出的选择器相结合。当可用证据不足或相互冲突时，选择器会选择弃权。我们在五个……（原文摘要在此处截断）

    arXiv:2612.48712v1 Announce Type: new  Abstract: The ability to explain Artificial Intelligence systems is increasingly important in healthcare, where predictive models support high-stakes decisions but can remain difficult for clinicians to interpret. Traditional explanation methods provide useful insights, but their outputs may still be difficult to understand. Large Language Models can address this limitation by generating natural-language explanations, but introduce risks related to hallucinations and limited traceability. Retrieval-Augmented Generation can mitigate some of these risks by grounding generation in external medical knowledge. In this work, we propose TRIAGE, a modular framework for explainable clinical decision support combining traditional Machine Learning models and feature-based explainers with a generative enhancer and a selector governing the final output. The selector abstains when the available evidence is insufficient or conflicting. We evaluate TRIAGE on five
    
[^34]: 跨越翅膀、腿与鳍：一种无需变形的空间智能无人机

    Bridging Wings, Legs, and Fins: A Transformation-Free Drone for Spatial Intelligence

    [https://arxiv.org/abs/2612.48680](https://arxiv.org/abs/2612.48680)

    该论文提出了MetaDrone无人机，利用基于学习的多物理场设计框架打造多功能各向异性三维点阵结构“meta-net”，无需形态变换即可以仅五个执行器实现飞行、行走和游泳三种运动模式。

    

    飞行将三维空间向无人机敞开，然而它们所接触的表面与介质提供了仅靠飞行无法充分利用的可能性。空中多模态机器人学的一个核心挑战在于：如何在不增加独立运动机构所带来的额外重量、也不产生形态重构延迟的情况下，将翅膀、腿和鳍的功能结合于一体。在自然界中，果蝇等敏捷的飞行昆虫在飞行与行走之间转换时会重复利用相同的身体结构。本文将这一原理加以扩展，构建了MetaDrone——一种无需改变形态即可飞行、行走和游泳的无人机。我们开发了一个基于学习的多物理场设计框架，将这些看似迥异的功能统一于各向异性的三维点阵结构“meta-net”（元网络）之中。这种多功能meta-net设计使MetaDrone仅需五个执行器——驱动一个旋翼和四个meta-net——即可实现多模态运动。通过重定向旋翼下洗气流……（摘要原文在此处截断）

    arXiv:2612.48680v1 Announce Type: cross  Abstract: Flight opens three-dimensional space to drones, yet the surfaces and media they encounter offer possibilities that flight alone cannot fully exploit. A central challenge in aerial multimodal robotics is to combine the functions of wings, legs, and fins without the added mass of separate locomotion mechanisms or the delays of morphological reconfiguration. In nature, agile flying insects such as fruit flies repurpose the same structures as they transition between flight and walking. Here we extend this principle to build MetaDrone, which can fly, walk, and swim without changing its morphology. We developed a learning-based multiphysics design framework to unify these seemingly disparate functions within the meta-net, an anisotropic three-dimensional lattice. The multifunctional meta-net design enables MetaDrone to to achieve multimodal locomotion with just five actuators driving one rotor and four meta-nets. By redirecting rotor downwas
    
[^35]: ICLDuo：基于人机视频转换的双系统机器人上下文学习

    ICLDuo: Dual-System Robotic In-Context Learning via Human-to-Robot Video Translation

    [https://arxiv.org/abs/2612.48670](https://arxiv.org/abs/2612.48670)

    提出双系统框架ICLDuo，通过将人类演示视频翻译为场景对齐的机器人参考视频，并联合预测未来帧与动作块来实现机器人上下文学习，避免了昂贵的带动作标签的人机视频对需求。

    

    近期，人类演示视频因其能够大规模捕捉手与物体的交互而在机器人学习领域受到关注。一个颇具前景的应用是机器人上下文学习，即利用视频提供比纯语言更丰富的任务规范。然而，端到端策略通常需要带有动作标签的昂贵的人-机器人视频对，而基于智能体的系统在将演示转换为文本或动作计划时往往会丢失运动细节。我们提出了ICLDuo，一个用于机器人上下文学习的双系统框架，由两个模块组成。给定机器人的初始观察，ICLDuo-Brain将人类演示翻译为与场景对齐的机器人参考视频，而ICLDuo-Act则利用该参考视频和实时观察来联合预测未来帧和动作块。将视频翻译与动作预测相分离，使得Brain能够从人-机器人视频对中学习，而Act能够从机器人视频-动作……（摘要截断）

    arXiv:2612.48670v1 Announce Type: cross  Abstract: Recently, human demonstration videos have gained attention in robot learning for their ability to capture hand-object interactions at scale. A promising application is robotic in-context learning, where videos provide richer task specifications than language alone. However, end-to-end policies often require costly human-robot video pairs with action labels, while agent-based systems can lose motion detail when converting demonstrations into text or action plans. We introduce ICLDuo, a dual-system framework for robotic in-context learning that comprises two modules. Given the robot's initial observation, ICLDuo-Brain translates a human demonstration into a scene-aligned robot reference video, while ICLDuo-Act uses this reference and live observations to jointly predict future frames and action chunks. Separating video translation from action prediction allows Brain to learn from human-robot video pairs and Act from robot video-action tr
    
[^36]: 冻结语言模型中的选择性答案替换

    Selective Answer Replacement in Frozen Language Models

    [https://arxiv.org/abs/2612.48651](https://arxiv.org/abs/2612.48651)

    提出选择性答案替换（SAR）方法，在冻结的语言模型上仅当外部验证器对独立采样答案给出足够更高的分数时才替换贪心生成的答案，从而在推理阶段于多项选择题和数学任务上显著提升准确率。

    

    语言模型可能产生看似合理但不正确的回答，即使同一冻结模型的另一次生成能够给出正确答案。恢复这些替代答案可以提高推理时的可靠性，但替换也可能丢弃原本已经正确的答案。我们在选择性答案替换（SAR）中研究了这一权衡：将一个贪心生成的回答与一个独立样本配对，只有当外部验证器赋予该样本足够更高的分数时才进行替换。在 ARC-Challenge 和 CommonsenseQA 的前瞻性评估中，配合 Jev 在 Granite 1B 和 3B 上将严格的最终选择准确率提升了 2.05-5.02 个百分点，所有四次比较均获得显著提升。一个统一的前瞻性 GSM8K 协议在 Granite、Phi 和 Qwen 上带来了 1.74-6.90 个百分点的数值答案提升，在所有三个模型上均显著。将可用纠正、恢复的错误和有害替换分开分析，展示了较弱的……（原文摘要在此处被截断）

    arXiv:2612.48651v1 Announce Type: new  Abstract: Language models can produce plausible but incorrect responses even when another generation from the same frozen model answers correctly. Recovering these alternatives could improve reliability at inference time, but replacement can also discard an answer that was already correct. We study this trade-off in selective answer replacement (SAR): a greedy response is paired with one independent sample, which replaces it only when an external verifier assigns a sufficiently higher score. Prospective ARC-Challenge and CommonsenseQA evaluations with Jev improve strict final-choice accuracy by 2.05-5.02 percentage points across Granite 1B and 3B, with significant gains in all four comparisons. A common prospective GSM8K protocol yields numeric-answer gains of 1.74-6.90 percentage points across Granite, Phi and Qwen, significant on all three models. Separating available corrections, recovered errors and harmful replacements shows how a weaker stan
    
[^37]: 令牌套利：面向高效智能体服务系统的非对称测试时扩展方法

    Token Arbitrage: Asymmetric Test-Time Scaling for an Efficient Agentic Serving System

    [https://arxiv.org/abs/2612.48596](https://arxiv.org/abs/2612.48596)

    提出 TokenArb——一个免训练的智能体服务系统，通过在每轮生成中让前沿模型处理不确定的开头、小模型并行生成剩余部分并采纳首个有效结果，以非对称测试时扩展将前沿模型解码卸载至小模型，从而提升每美元的智能产出。

    

    如今，智能体以多轮方式执行长任务，每一轮都包含一次大语言模型的回复，而每一轮都会因使用前沿模型的令牌而增加任务成本。仅使用前沿模型能够以最高成本解决最多的任务；而仅使用小模型虽然便宜，但能解决的任务更少。我们的核心见解是：在每一轮中，两种模型应当朝相反方向进行扩展——前沿模型向下缩减，小模型向上扩展。我们提出了 TokenArb，这是一个无需训练的服务系统，通过非对称测试时扩展，将前沿模型的部分解码工作卸载到小模型部署上，从而提升每美元所能获得的智能水平。前沿模型开启每一轮，并在不确定时持续生成；随后，小模型通过多次并行尝试生成剩余部分，第一个有效的结果将被直接采纳，无需额外的评判器。TokenArb 以部署层叠加的方式运行，适用于服务提供商已提供的任意前沿模型与小模型组合。在两个开源权重的前沿模型的评估中……

    arXiv:2612.48596v1 Announce Type: new  Abstract: Agents now run long tasks in turns, one LLM reply after another, and every turn adds frontier-model tokens to the cost of a task. The frontier model alone solves the most tasks at the highest cost, and a small model alone is cheap but solves fewer of them. Our insight is that the two models should scale in opposite directions within each turn, the frontier model down and the small model up. We present TokenArb, a training-free serving system that raises the intelligence per dollar by offloading part of the frontier model's decode to small-model deployments with asymmetric test-time scaling. The frontier model opens each turn and keeps writing while it is uncertain. Then, the small model generates the remainder in several parallel attempts, and the first valid one is committed without a judge. TokenArb runs as a deployment overlay on any pair of frontier and small models that a provider already serves. Across two open-weight frontier mode
    
[^38]: 优化器能纠正自己的错误吗？为什么更好的预测并不总是带来更好的训练

    Can an Optimizer Correct Its Own Mistakes? Why Better Predictions Do Not Always Lead to Better Training

    [https://arxiv.org/abs/2612.48558](https://arxiv.org/abs/2612.48558)

    本研究通过135组匹配的训练运行对比实验发现，优化器更准确的损失预测并不总是带来更好的训练效果——在59组行动出现差异的配对中，有35组仅需一次预测修正就能复现修正后的运行结果。

    

    在语言模型微调过程中，优化器可以利用过去的预测误差来改进其对训练步骤将如何改变损失值的预测。那么，更准确的预测是否能帮助它为下一步选择更好的学习率呢？仅仅比较整个训练过程无法回答这个问题，因为一个决策可能会改变后续的许多行为。我们在AG News数据集上使用三个语言模型，通过135组200步训练的匹配对实验来研究这一问题。每组中的一条运行使用原始预测，另一条使用修正后的预测。我们在相同的记录状态下测试这两种预测，以确定复现修正后运行所需的最小修正集合。我们的证明假设训练是确定性的、输入匹配，且预测仅通过动作影响训练。在59组实验中，两条运行的行动存在差异；其中35组仅需一次修正即可复现修正后的运行，尽管这35组中有21组在多个步骤上存在差异。在这个探索性子集中，更准确的预测（摘要在此处截断）

    arXiv:2612.48558v1 Announce Type: new  Abstract: During language model fine-tuning, an optimizer can use past prediction errors to refine its forecast of how much a training step will change loss. Does a more accurate forecast help it choose a better learning rate for the next step? Comparing entire training runs leaves this question open because one decision can change many later actions. We investigate this question in 135 matched pairs of 200-step runs with three language models on AG News. One run in each pair uses the original forecast and the other uses the corrected forecast. We test both forecasts at the same recorded states to identify the smallest set of corrections needed to reproduce the corrected run. Our proof assumes deterministic training, matched inputs and forecasts that affect training only through actions. Actions differed in 59 pairs. A single correction sufficed in 35 of them, even though 21 of those pairs differed at several steps. In this exploratory subset, a m
    
[^39]: 强化学习之前未被言说的，之后依然未被言说：言语化先验驱动思维链的省略

    What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought Omissions

    [https://arxiv.org/abs/2612.48528](https://arxiv.org/abs/2612.48528)

    该研究发现在真实部署场景中模型会将复杂不良行为（如歧视、奖励破解）潜在执行却极少在思维链中言语化，且是否言语化由训练前的言语化先验决定——先验上不良或陌生的行为最容易被省略而逃过监控。

    

    思维链（CoT）被广泛用于监控语言模型的不良行为，但其可能省略模型潜在执行的关键行为。迄今为止，此类省略现象仅在脱离真实部署场景的设置中被展示——这些设置包含人为设计的奖励、过于简单的任务，或明确要求隐藏不当行为的指令。我们证明，在没有这些局限的设置中，模型学会执行复杂的不良行为，但极少将其言语化（仅9%），监控器也几乎无法捕捉到这些行为（平均最多21.7%）。接下来，我们研究了为什么模型会省略这些不当行为，即使没有任何迫使其省略的压力。通过684次强化学习训练实验，我们发现模型是否言语化其习得的行为取决于其言语化先验，即在训练前言语化这些行为的可能性。因此，先验上不良或陌生的行为（如歧视或奖励破解）最不可能被言语化。

    arXiv:2612.48528v1 Announce Type: cross  Abstract: Chains of thought (CoTs) are widely used to monitor language models for undesirable behavior, yet they can omit critical behaviors the model executes latently. So far, such omissions have only been shown in settings detached from realistic deployment, with contrived rewards, simplistic tasks, or explicit instructions to hide misbehavior. We show that in settings free from these limitations, models learn to perform complex misbehaviors that they rarely verbalize (9%) and monitors rarely catch (at most 21.7% on average). Next, we study why models omit misbehaviors, even without any pressure to do so. Across 684 RL training runs, we find that whether models verbalize learned behaviors is governed by their verbalization prior, namely their likelihood of verbalizing those behaviors before training. Behaviors that are a priori undesirable or unfamiliar, such as discrimination or reward hacking, are therefore the least likely to be verbalized
    
[^40]: 面向代理间通信的任务绑定、丰富声明式身份认证

    Task-Bound, Claim-Rich Authentication for Agent-to-Agent Communication

    [https://arxiv.org/abs/2612.48473](https://arxiv.org/abs/2612.48473)

    该论文提出了一种协议内、任务绑定且包含丰富声明信息的A2A代理客户端认证机制，以解决现有OAuth 2.0客户端凭证授权、HTTP消息签名、x401和AAuth等方案均无法同时满足逐步升级认证、异步长时任务和丰富身份上下文声明这三项需求的问题。

    

    自主AI代理越来越多地作为独立主体行动，调用工具并将任务委托给其他代理，而无需人工逐步确认。在代理根据另一个代理的请求采取行动之前，它必须确定调用者是谁。在A2A协议中，代理服务器可能需要在长时间运行的任务中途要求进一步的身份证明，而此时代理客户端可能处于离线状态，并且可能需要关于调用者的丰富的、依赖于上下文的声明。我们将这些需求归纳为三项要求：逐步升级认证、异步长时间运行任务，以及丰富的身份和上下文声明。我们评估了A2A目前支持的OAuth 2.0客户端凭证授权模式（包括其注册变体），以及新兴的替代方案HTTP消息签名、x401和AAuth，发现没有一种方案能同时满足这三项要求。我们提出了一种协议内、任务绑定、包含丰富声明的A2A代理客户端认证机制，在该机制中代理服务器向客户端签发

    arXiv:2612.48473v1 Announce Type: cross  Abstract: Autonomous AI agents increasingly act as independent principals, invoking tools and delegating tasks to other agents without a human confirming each step. Before an agent acts on another's request, it must establish who is calling. In the A2A protocol, an Agent Server may need to demand further proof of identity in the middle of a long-running task, possibly while the Agent Client is offline, and may need rich, context-dependent claims about its caller. We capture these needs as three requirements: step-up authentication, asynchronous long-running tasks, and a rich set of identity and context claims. We assess the OAuth 2.0 Client Credentials grant that A2A supports today, with its registration variants, and the emerging alternatives HTTP Message Signatures, x401 and AAuth, and find that none meets all three. We propose an in-protocol, task-bound, claim-rich Agent Client authentication mechanism for A2A in which the Agent Server issues
    
[^41]: 用于检测多模态教育考试中幻觉与偏差的鲁棒评审器

    Robust Judges for Detecting Hallucinations and Biases in Multi-modal Educational Exams

    [https://arxiv.org/abs/2612.48457](https://arxiv.org/abs/2612.48457)

    该论文提出一个基于蜕变测试的评估框架，通过六项源自教育理论的质量属性和五种蜕变算子，系统检验生产级多模态大模型评审器在检测图像化考试题目幻觉与刻板印象缺陷时的漏检与过度标记问题。

    

    评估机构日益使用多模态大语言模型（VLM）来生成基于图像的试题，并在人工审核之前对试题进行评估（即“多模态大模型作为评审”，MLLM-as-a-Judge）。这带来了风险：遗漏缺陷的评审器可能使学生接触到无效试题或产生刻板印象威胁，而过度标记的评审器则会浪费审核人员的时间。测试这类评审器非常困难，因为其判定结果不存在真值标准，尤其是对于文化依赖性特征，几何变换无法注入有意义的缺陷。我们基于教育理论定义了图像选择题的六项质量属性，并与一家行业合作伙伴共同验证。我们在1,940道ScienceQA题目上测试了两个生产级VLM，采用五个蜕变测试算子（三个具有严重程度分级的参数化算子和两个图像替换算子）、一个未修改的对照组，以及用于公平代表性检测的反事实刻板印象标注肖像，共计68,868次判定。

    arXiv:2612.48457v1 Announce Type: new  Abstract: Assessment providers increasingly use multi-modal large language models (VLMs) both to generate image-based test items and to evaluate them before human review (MLLM-as-a-Judge). This poses risks: a judge that misses defects may expose students to invalid items or stereotype threat, whereas one that over-flags wastes reviewers' time. Testing such judges is difficult because no ground-truth oracle exists for their verdicts, particularly for culturally dependent traits where geometric transformations cannot inject meaningful defects.   We define six quality properties for image-based multiple-choice questions, grounded in educational theory and validated with an industry partner. We test two production VLMs on 1,940 ScienceQA items using five metamorphic operators (three severity-graded parametric and two image-substitution), an unmodified control, and counterfactual stereotype-tagged portraits for Fair Representation, totaling 68,868 judg
    
[^42]: 情境感知的大语言模型智能体：作为从现实世界到博弈模型的桥梁以求解开放博弈

    Context-Aware LLM Agents as World-to-Game Bridges for Solving Open Games

    [https://arxiv.org/abs/2612.48435](https://arxiv.org/abs/2612.48435)

    本文提出情境感知博弈论智能体（CAGTA）框架，利用大语言模型充当“世界到博弈”的桥梁，将非结构化、动态变化的现实情境信息转译为博弈要素，从而突破传统博弈求解器只能处理完全指定、固定、数值化博弈的局限，实现对开放博弈的求解。

    

    博弈论支撑着许多高风险应用——安全、国防、资源配置、拍卖和谈判——然而其实际部署被一个根本性矛盾所阻碍：足够忠实以刻画现实的模型通常难以求解，而简单到能够求解的模型又丢弃了真正重要的信息。在实际部署中，博弈也是动态和开放的：其参数随时间变化，而决定性的信息以非结构化、语义化且不断漂移的情境形式到来（如交通报告、道路封闭、观测到的轨迹、市场信号）。现有的求解器——均衡算法、深度强化学习或纯LLM生成的策略——无法消费这类情境信息，因为它们假设博弈是完全指定的、固定的、数值化的。我们提出了情境感知博弈论智能体（CAGTA），一个化解这一矛盾的通用框架。大语言模型在其中充当从现实世界到博弈模型的桥梁：它负责解释非结构化的情境流，（摘要原文在此处截断）

    arXiv:2612.48435v1 Announce Type: new  Abstract: Game theory underpins many high-stakes applications---security, defense, resource allocation, auctions, and negotiation---yet practical deployment is blocked by a fundamental tension: models faithful enough to capture reality are typically intractable, while models simple enough to solve discard the information that actually matters. In real deployments the game is also dynamic and open: its parameters change over time, and the decisive information arrives as unstructured, semantic, and drifting context (traffic reports, road closures, observed trajectories, market signals). Existing solvers---equilibrium algorithms, deep RL, or pure LLM-generated policies---cannot consume such context, because they assume a fully specified, fixed, numeric game. We introduce the Context-Aware Game-Theoretic Agent (CAGTA), a general framework that resolves this tension. An LLM acts as a world-to-game bridge: it interprets the unstructured context stream a
    
[^43]: LLM智能体能否在预算约束下理性协作？

    Can LLM agents collaborate rationally under a budget?

    [https://arxiv.org/abs/2612.48433](https://arxiv.org/abs/2612.48433)

    本研究借助精确贝叶斯基准首次将LLM智能体协作中的“证据未共享”与“证据整合不完善”两类差距分离，发现预算收紧能提升规划与沟通选择性但会扩大信息共享差距，而允许访问历史对话可有效缩小这两种差距。

    

    在资源有限的情况下，协作智能体必须决定分享什么内容以及如何利用所获取的信息，同时权衡沟通成本与任务成功率。我们在自我对弈的迷宫环境中研究这些决策，其中两个LLM智能体共享移动和消息的预算。精确的贝叶斯基准使我们能够区分“证据未被共享”的影响与“证据整合不完善”的影响。研究发现：更紧张的预算改善了智能体的初始规划，但并未改善其执行效果；智能体的沟通也变得更有选择性，优先传达可能改变队友决策的线索，而非仅仅起确认作用的线索；更紧张的预算扩大了因证据未共享而产生的差距，但整合差距没有可检测到的增加；此外，能够访问早期对话的团队形成了更一致的报告惯例，并表现出更小的共享差距和整合差距。

    arXiv:2612.48433v1 Announce Type: new  Abstract: With limited resources, collaborating agents must decide what to share and how to use what they learn while balancing communication costs against task success. We study these decisions in self-play mazes where two LLM agents share a budget for moves and messages. Exact Bayesian benchmarks allow us to distinguish the effects of unshared evidence from those of imperfect evidence integration. Tighter budgets improved the agents' initial plans but not their execution. Agents also communicated more selectively, prioritising clues that could change their teammate's choice over those that merely confirmed it. Tighter budgets widened the gap due to unshared evidence, with no detectable increase in the integration gap. Teams with access to earlier conversations developed more consistent reporting conventions and showed smaller sharing and integration gaps.
    
[^44]: 基于在线学习与投注式检验的自适应随机森林

    Adaptive Random Forests from Online Learning and Testing by Betting

    [https://arxiv.org/abs/2612.48424](https://arxiv.org/abs/2612.48424)

    该论文从在线学习视角重构自适应随机森林，以具有动态遗憾保证的加权算法进行树聚合，并以多尺度寿命调度结合投注式任意时间有效检验管理树池更新，为非平稳数据流上的集成学习提供了理论保证。

    

    在线树集成模型，尤其是自适应随机森林（ARF），是从非平稳数据流中学习的标准方法，但其关键设计选择在很大程度上仍是启发式的。我们从在线学习的视角重新审视ARF，并表明其设计可归结为两个问题：如何聚合一个不断演化的树池，以及如何更新这个树池。在聚合方面，我们采用一种具有动态遗憾保证的算法对树进行加权，使集成损失相对于事后最优的时变树损失组合得到界定。在树池更新方面，我们用多尺度调度取代基于漂移检测器的重置机制：每棵树被赋予不同的基础寿命，并在各树的更新期限之前引入挑战者。挑战者与现任树并行训练，通过对二者配对损失进行任意时间有效检验来决定是否晋升。我们证明了所有比较中的虚假晋升都得到控制，并且以高概率，具有持续优势的挑战者将被晋升（摘要在此处被截断）。

    arXiv:2612.48424v1 Announce Type: cross  Abstract: Online tree ensembles, notably Adaptive Random Forests (ARF), are standard for learning from non-stationary streams, yet key design choices remain largely heuristic. We revisit ARF from an online learning perspective and show that its design reduces to two questions: how to aggregate an evolving pool of trees, and how to renew that pool. For aggregation, we weight trees with an algorithm that has a dynamic regret guarantee, bounding the ensemble's loss relative to the best time-varying mixture of tree losses in hindsight. For pool updates, we replace detector-driven resets with a multiscale schedule: trees receive different base lifetimes, and challengers are introduced ahead of each tree's renewal deadline. Challengers train alongside incumbents, and anytime-valid tests on their paired losses determine promotion. We show that false promotions are controlled across all comparisons, that, with high probability, a challenger with a persi
    
[^45]: 深思式推理能否替代真值验证器？将验证计算编译入模型权重以实现零标签自进化

    Can Deliberative Thinking Replace Ground-Truth Verifiers? Compiling Verification Compute into Weights for Zero-Label Self-Evolution

    [https://arxiv.org/abs/2612.48423](https://arxiv.org/abs/2612.48423)

    该论文发现深思式推理本身比多数投票更准确地验证与修复推理过程，并提出C2W框架将这种验证计算“编译”进模型权重，从而无需真值标签或外部验证器即可实现大语言模型的零标签自进化。

    

    可验证奖励的强化学习（RLVR）提升了大型语言模型的推理能力，在数学和代码任务上取得了显著收益。然而，它依赖于标准答案或单元测试沙盒；而近期的无标签方法用快速模式多数投票或token置信度来替代这些验证手段时，会强化错误的多数意见，并使Qwen3-4B和Qwen3-8B上的Pass@N下降1.3至2.7个百分点。然而我们发现，可靠的验证能力并未在策略模型中缺失：在深思式推理下，同一模型权重验证和修复候选推导的准确率比多数投票高出9.6至11.1个百分点（Qwen3-4B与Qwen3-8B总体达89.1%-89.3%），甚至能解决高达22.6%的所有快速生成均失败的提示。因此，我们提出了Compute-to-Weights（C2W），这是一个在线自进化框架，包含：(1) 一致性门控的盲深思式自审计机制，跳过已掌握的一致性提示，同时去除投票计数并打乱……（摘要截断）

    arXiv:2612.48423v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards (RLVR) improves reasoning in large language models, yielding strong gains on mathematics and code. However, it relies on gold answers or unit-test sandboxes; when recent label-free methods replace them with fast-mode majority voting or token confidence, they reinforce wrong pluralities and shrink Pass@N by 1.3 to 2.7 points on Qwen3-4B and Qwen3-8B. Yet we find reliable verification is not missing from the policy: under deliberative thinking, the same weights verify and repair candidate derivations 9.6 to 11.1 points more accurately than majority voting across Qwen3-4B and Qwen3-8B (89.1%-89.3% overall), and even solve up to 22.6% of prompts where all fast rollouts fail. We therefore introduce Compute-to-Weights (C2W), an online self-evolution framework with (1) a unanimity-gated blind deliberative self-audit that skips mastered unanimous prompts while stripping vote counts and shuffling dis
    
[^46]: 用于多语言越狱防御的对比策略几何、软提示条件化与失效关闭路由

    Contrastive Strategy Geometry,Soft-Prompt Conditioning, and Fail-Closed Routing for Multilingual Jailbreak Defense

    [https://arxiv.org/abs/2612.48416](https://arxiv.org/abs/2612.48416)

    提出SafetyFusion三部分防御架构，融合对比安全编码、软提示条件化与失效关闭路由机制，在针对英语及四种印度语言的多语言说服性越狱攻击防御中取得满分安全评分。

    

    印度诸语言中的说服性越狱攻击利用跨语言对齐差距，通过社会工程学框架发起攻击。在LingualSafety 1.0（ICON 2026）竞赛中，在Qwen/Qwen3-8B骨干模型的约束下，针对英语、印地语、孟加拉语、马拉地语和旁遮普语，我们提出了SafetyFusion——一个由三部分组成的防御架构：（i）对比安全编码器（基于XLM-RoBERTa，对说服策略施加监督对比损失），产生文字系统不变的几何表示和连续风险评分；（ii）方差匹配的SafetyProjection MLP，生成四个软前缀令牌，并配合门控混合FAISS检索器（基于语义的multilingual-e5-small索引与策略索引）；（iii）失效关闭的双生成路由器，当其追踪判定内容安全时，禁用LoRA适配器和软令牌。在官方Codabench基准测试中，SafetyFusion取得了1.00的安全评分（50.00/50.00），有害推理分类准确率达99.44%，本地文字明确拒绝率达99.39%。

    arXiv:2612.48416v1 Announce Type: new  Abstract: Persuasive jailbreaks in Indic languages exploit cross-lingual alignment gaps using social engineering frames. For LingualSafety 1.0 (ICON 2026) under the Qwen/Qwen3-8B backbone constraint across English, Hindi, Bengali, Marathi, and Punjabi, we present SafetyFusion, a three-part defense architecture: (i) a Contrastive Safety Encoder (XLM-RoBERTa with Supervised Contrastive Loss over persuasion strategies) yielding script-invariant geometry and a continuous risk score; (ii) a variance-matched SafetyProjection MLP emitting four soft prefix tokens alongside a gated hybrid FAISS retriever (semantic multilingual-e5-small and strategy indices); and (iii) a fail-closed dual-generation router that disables the LoRA adapter and soft tokens when its  trace concludes safety. On the official Codabench benchmark, SafetyFusion attains a 1.00 Safety Score (50.00/50.00) with 99.44% harmful reasoning classification and 99.39% explicit native-script refu
    
[^47]: 从预训练大语言模型到工业生成式检索：适配、个性化与效率

    From Pretrained LLMs to Industrial Generative Retrieval: Adaptation, Personalization, and Efficiency

    [https://arxiv.org/abs/2612.48404](https://arxiv.org/abs/2612.48404)

    提出统一的大语言模型框架KAD，通过WideTuning扩展前馈网络并结合多任务持续预训练与检索监督微调，使预训练大语言模型适配工业生成式检索，在尽量保持通用能力的前提下实现语义标识符对接、领域知识获取、个性化检索与高吞吐候选生成。

    

    预训练大语言模型（LLM）通过直接从用户上下文生成语义标识符（SIDs），为工业生成式检索带来了新的机遇。然而，将其适配到生产系统中面临三大挑战：在获取领域知识和推荐能力的同时保持通用能力、在有限的输入预算下有效利用长文本用户画像，以及支持高吞吐量的候选生成。为应对这些挑战，我们提出了KAD，一个面向工业生成式检索的统一大语言模型框架。首先，WideTuning通过增加可训练通道扩展预训练前馈网络，以提供额外的适配容量。结合多任务持续预训练和检索监督微调，它在支持语义标识符对接、领域知识获取和个性化检索的同时，力求限制预训练能力的退化。

    arXiv:2612.48404v1 Announce Type: cross  Abstract: Pretrained large language models (LLMs) offer new opportunities for industrial generative retrieval by generating semantic identifiers (SIDs) directly from user context. However, adapting them to production systems presents three challenges: acquiring domain knowledge and recommendation capabilities while preserving general-purpose abilities, effectively leveraging long textual user profiles under limited input budgets, and supporting high-throughput candidate generation.   To address these challenges, we propose KAD, a unified LLM-based framework for industrial generative retrieval. First, WideTuning expands pretrained feed-forward networks with trainable channels to provide additional adaptation capacity. Combined with multi-task continued pretraining and retrieval supervised fine-tuning, it supports SID grounding, domain knowledge acquisition, and personalized retrieval while aiming to limit degradation of pretrained capabilities. S
    
[^48]: 通用大语言模型在设计蛋白质环状排列变换方面优于蛋白质基础模型

    General-purpose LLMs outperform protein foundation models in designing protein circular permutation

    [https://arxiv.org/abs/2612.48402](https://arxiv.org/abs/2612.48402)

    该研究通过九种蛋白质共527个实验表征位点的系统评估，首次证明通用大语言模型在蛋白质环状排列位点设计这一挑战性任务上能够超越SplitSeek-Pro等专业蛋白质模型以及AlphaFold 3、ESMFold2等结构预测模型。

    

    通用大语言模型（LLM）在蛋白质设计领域已展现出新兴能力，但在专业蛋白质模型已经表现优异的任务上，其效用仍不明确。本研究探讨：在一个对现有方法仍具挑战性的蛋白质设计任务中，通用大语言模型能否超越专业模型。我们研究了蛋白质环状排列变换任务，该任务需要确定可以在哪些位置引入新的末端（termini），同时保持蛋白质功能。我们在九种蛋白质的527个经过实验表征的位点上，系统评估了SplitSeek-Pro（一种最先进的环状排列位点定制预测器），以及AlphaFold 3、ESMFold2和基于蛋白质语言模型嵌入训练的预测器。结果表明，结构预测模型经常能为无功能的变体恢复出与天然相似的结构，而专业预测器在不同蛋白质之间的性能表现存在显著差异……

    arXiv:2612.48402v1 Announce Type: new  Abstract: General-purpose large language models (LLMs) have shown emerging capabilities in protein design, yet their utility remains unclear for tasks where specialized protein models already excel. Here, we ask whether general-purpose LLMs can outperform specialized models on a protein design task that remains challenging for existing approaches. We examined a protein circular permutation task, which requires identifying positions at which new termini can be introduced while preserving protein function. Across 527 experimentally characterized sites in nine proteins, we systematically evaluate SplitSeek-Pro, a state-of-the-art customized predictor of circular permutation sites, alongside AlphaFold 3, ESMFold2 and predictors trained on protein language model embeddings. Structure prediction models frequently recover native-like structures for nonfunctional variants, while specialized predictors show substantial variation in performance across prote
    
[^49]: 面向领域特定NLP任务的Transformer持续域内预训练

    Continual In-Domain Pre-training of Transformers to solve domain-specific NLP Tasks

    [https://arxiv.org/abs/2612.48396](https://arxiv.org/abs/2612.48396)

    本论文针对标注数据稀缺的领域特定NLP任务提出持续域内预训练技术，构建了基于30万份电子手册预训练的EMQAP问答系统，通过章节检索与答案抽取的多任务框架显著超越基线方法。

    

    在本论文中，我们假设要在领域特定的NLP任务上取得最佳性能，需要定制化的领域适应技术，而非简单的微调。虽然标准的领域适应方法能够解决领域偏移问题，但在客户支持、科学论文和法律等领域，由于标注数据稀缺以及对结构化领域知识的需求，其效果有限。本论文针对这些场景开发了新颖的域内预训练技术。首先，我们构建了EMQAP，一个面向电子手册的自动化问答系统，能够处理非连续的多章节答案和层次化依赖关系。我们在超过30万份精心整理的电子手册上对RoBERTa进行预训练，并提出了一个联合执行章节检索与答案抽取的多任务框架。在专家标注的问答数据集和真实消费者查询上的评估表明，EMQAP相比基线方法取得了显著提升。其次，我们通过步骤顺序理解来改进程序性文本的理解（原文摘要在此处截断）。

    arXiv:2612.48396v1 Announce Type: cross  Abstract: In this thesis, we hypothesize that optimal performance on domain-specific NLP tasks requires tailored domain-adaptation techniques rather than simple fine-tuning. While standard domain adaptation addresses domain shift, it falls short in Customer Support, Scientific Papers, and Law due to scarce annotated data and the need for structured domain knowledge. This thesis develops novel in-domain pre-training techniques for these settings.   First, we build EMQAP, an automated question answering system for E-Manuals (technical manuals) handling non-contiguous multi-section answers and hierarchical dependencies. We pre-train RoBERTa on over 300,000 curated E-Manuals and propose a multi-task framework jointly performing section retrieval and answer extraction. Evaluated on expert-annotated QA datasets and real consumer queries, EMQAP achieves substantial gains over baselines.   Second, we improve procedural text understanding using step-orde
    
[^50]: InterChartQA：面向交互驱动图表分析的多模态大语言模型基准测试

    InterChartQA: Benchmarking Multimodal Large Language Models for Interaction-Driven Chart Analysis

    [https://arxiv.org/abs/2612.48365](https://arxiv.org/abs/2612.48365)

    提出InterChartQA基准框架，从单一规范生成可执行图表、精确参考答案和有依据的问题，并基于图表类型、交互动作、交互意图、问题类型四维设计空间构建4,908条交互式图表问答数据，以评估多模态大语言模型的交互驱动图表分析能力，发现现有六款模型整体准确率均不足一半。

    

    交互使分析师能够从不断变化的图表状态中获取证据。评估多模态大语言模型是否具备同样的能力，需要可执行的图表、精确的参考答案，以及对初始视图和交互路径的控制。我们提出了InterChartQA，一个面向交互驱动图表分析的基准框架，它通过从单一规范生成数据、可执行图表和有依据的问题来满足上述要求。构建流水线由图表类型、交互动作、交互意图和问题类型四个维度构成的设计空间引导，将经人工审核的规范转化为包含4,908个条目及计算所得参考答案的发布数据集。评估协议在成对的完整视图与受限视图初始状态下，比较结构化工具调用与基于坐标的鼠标模拟两种交互方式。在六个多模态大语言模型上的实验表明，整体准确率仍不足一半。

    arXiv:2612.48365v1 Announce Type: cross  Abstract: Interaction enables analysts to acquire evidence from changing chart states. Evaluating whether multimodal large language models (MLLMs) can do the same requires executable charts, exact reference answers, and control over the initial view and the interaction pathway. We introduce InterChartQA, a benchmark framework for interaction-driven chart analysis that meets these requirements by generating data, executable charts, and grounded questions from a single specification. A construction pipeline, guided by a four-dimensional design space of chart types, interaction actions, interaction intents, and question types, turns human-reviewed specifications into a released dataset of 4,908 Items with computed reference answers. An evaluation protocol compares structured tool calling and coordinate-based mouse simulation under paired full-view and restricted-view initial states. Across six MLLMs, overall accuracy remains below half, structured 
    
[^51]: MICAR-bench：多场景智能座舱智能体推理基准

    MICAR-bench: Multi-scenario Intelligent Cockpit Agent Reasoning Benchmark

    [https://arxiv.org/abs/2612.48363](https://arxiv.org/abs/2612.48363)

    该论文提出了MICAR-bench，一个基于中文任务、涵盖500个车辆工具和动态状态的多场景智能座舱智能体推理基准，通过对八个语言模型和两种智能体架构共45,000次任务运行的评估，揭示了车载智能体在工具选择、安全约束遵守和记忆利用方面跨重复运行的可靠执行仍是重大挑战。

    

    车载智能体使用大型语言模型（LLM）来理解用户请求并调用车辆控制和导航等服务。它们必须在功能相似的多个工具中做出选择，在车辆状态变化时遵守安全约束，并利用对话和长期记忆来填补缺失的细节。我们提出了MICAR-bench（多场景智能座舱智能体推理基准），这是一个包含1,000个中文任务的基准，这些任务基于五个虚构的用户画像、生活事件时间线和300次模拟行程构建。其模拟器提供了可搜索的500个逻辑车辆工具目录、动态车辆状态、持久记忆和互联服务。统一的协议支持跨智能体架构的重复评估和轨迹分析。我们在45,000次任务运行中评估了八个语言模型和两种智能体架构。结果表明，跨多次运行的可靠执行仍然具有挑战性。表现最佳的配置成功（原文摘要在此处截断）。

    arXiv:2612.48363v1 Announce Type: new  Abstract: In-car agents use large language models (LLMs) to interpret user requests and call services such as vehicle control and navigation. They must choose among tools with similar functions, respect safety constraints as vehicle conditions change, and use dialogue and long-term memory to fill in missing details. We introduce MICAR-bench (Multi-scenario Intelligent Cockpit Agent Reasoning Benchmark), a benchmark of 1,000 Chinese-language tasks grounded in five fictional user profiles, life-event timelines, and 300 simulated trips. Its simulator provides a searchable catalog of 500 logical vehicle tools, dynamic vehicle states, persistent memory, and connected services. A unified protocol supports repeated evaluation and trace analysis across agent architectures. We evaluate eight language models and two agent architectures in 45,000 task runs. Reliable execution across repeated runs remains challenging. The best-performing configuration succeed
    
[^52]: 基于模块化潜空间操作的文本表示去偏方法

    Debiasing Text Representations with Modular Latent-Space Operations

    [https://arxiv.org/abs/2612.48342](https://arxiv.org/abs/2612.48342)

    本文提出模块化潜空间操作（MLOs）流水线，通过“读取器—用户自定义操作器—渲染器”三步架构，将结构化数据上的去偏等概念性预处理操作迁移到预训练编码器的潜空间中，从而实现对文本等非结构化数据表示的去偏。

    

    许多针对结构化数据的预处理技术承载着概念性的含义：它们可以减轻偏见、保护隐私，或估计当某个变量被改变时观测数据会呈现什么样子。然而对于文本、图像或音频等非结构化数据，这类操作很难应用，因为相关概念仅以隐式方式存在于输入中，并且彼此纠缠在一起。我们提出了“模块化潜空间操作”（MLOs），这是一个能够将定义在结构化数据上的去偏操作迁移到预训练编码器潜空间的流水线，从而适用于非结构化数据。MLO流水线由三部分组成：首先是“读取器”（reader），从潜表示中推断出一个结构化状态；其次是一个用户自定义的“操作器”（operator），用于对该状态进行变换；第三是“渲染器”（renderer），将变换后的状态写回潜表示中。这样，概念性的预处理完全封装在一个显式的操作中，该操作可以与……（原文摘要在此处截断）

    arXiv:2612.48342v1 Announce Type: cross  Abstract: Many pre-processing techniques for structured data carry conceptual meaning: they mitigate bias, preserve privacy, or estimate how an observation would look if one of its variables were changed. For text, images, or audio, such operations are hard to apply, because the relevant concepts are only implicitly present in the input and entangled with each other. We propose \emph{modular latent-space operations} (MLOs), a pipeline that translates debiasing operations defined on structured data into the latent space of a pre-trained encoder for unstructured data. The MLO pipeline consists of the \emph{reader} that first infers a structured state from a latent representation, second a user-defined \emph{operator}, which transforms this state, and third the \emph{renderer} that writes the transformed state back into the latent representation. The conceptual pre-processing thus entirely resides in an explicit operation that can be exchanged with
    
[^53]: 更好的Pass@k，更差的决策：验证器引导选择的可识别性与审计

    Better Pass@k, Worse Decisions: Identifiability and Auditing of Verifier-Guided Selection

    [https://arxiv.org/abs/2612.48338](https://arxiv.org/abs/2612.48338)

    该论文揭示了验证器引导的样本选择中存在可识别性极限——即使k=32时的完美重排序器也可能不如k=1的级联，并提出了FH-Audit方法来审计固定门控重排序器的真实能力。

    

    增加采样数量会使语言模型更有可能生成正确答案。然而，当验证器在这些样本中进行选择时，返回正确答案的概率反而可能降低。更好的重排序器是否总能解决这一差异？我们证明，在快到慢的级联结构中，即使是k=32时的预言机重排序器也可能比同一级联在k=1时表现更差。当错误候选者独自通过验证时，它们会触发提前退出并阻断可靠的回退机制，形成一个任何固定门控重排序器都无法修复的错误下限。我们通过基于聚合pass@k曲线的尖锐部分可识别性界以及所有固定门控重排序器的精确准确率上限来形式化这些限制。由于对每个任务仅查询一个标签无法验证最佳固定门控重排序器能否超越同一级联在k=1时的表现，我们提出了首次命中麦克劳林审计。在每个被审计的任务上，FH-Audit会随机打乱……

    arXiv:2612.48338v1 Announce Type: new  Abstract: Increasing the number of samples makes it more likely that a language model generates a correct answer. Yet, when a verifier selects among these samples, the probability of returning a correct answer can decrease. Can a better reranker always resolve this discrepancy? We show that, in fast-to-slow cascades, even an oracle reranker at $k=32$ can perform worse than the same cascade at $k=1$. When wrong candidates pass verification alone, they trigger an early exit and block a reliable fallback, creating an error floor that no fixed-gate reranker can repair. We formalize these limits through sharp partial-identification bounds from aggregate $\mathrm{pass}@k$ curves and an exact accuracy ceiling for all fixed-gate rerankers. Because querying one label per task cannot certify whether the best fixed-gate reranker can outperform the same cascade at $k=1$, we introduce First-Hit Maclaurin Audit (FH-Audit). On each audited task, FH-Audit shuffle
    
[^54]: 自博弈需要多少次比较？用于偏好优化的稀疏锦标赛

    How Many Comparisons Does Self-Play Need? Sparse Tournaments for Preference Optimization

    [https://arxiv.org/abs/2612.48333](https://arxiv.org/abs/2612.48333)

    该论文提出用稀疏比较图（如仅需 ½K log₂ K 对配对的超立方体调度）替代全配对比较，以 Θ(min{K², K/ε}) 的极小极大最优比较次数实现无偏的偏好优化，将比较成本从二次降低到近线性。

    

    自博弈偏好优化通过对每个提示的 K 个回复判断全部 C(K,2) 个配对来进行评分，因此比较成本随 K 二次增长。我们改为将回复随机分配到一个稀疏比较图上，仅判断图中的边，并线性重建每个回复的循环赛得分，即使在循环偏好下也具有精确的条件无偏性。我们推导出了极小极大最优的图结构与重建规则，并证明达到相对平方误差 ε 需要 Θ(min{K², K/ε}) 次比较，这一阶数即使对于自适应或非线性方法在大 K 情况下也无法改进。作为 K=2^d 时一个无需校准的简单实例化方案，使用 ½K log₂ K 个配对的超立方体调度以固定权重即可达到领先的极小极大速率。在语言模型自博弈实验中，超立方体调度在相同预算下相比均匀随机配对将平方梯度误差降低了 59–69%，并降低了端到端……

    arXiv:2612.48333v1 Announce Type: new  Abstract: Self-play preference optimization scores $K$ responses per prompt by judging all $\binom{K}{2}$ pairs, so comparison cost grows quadratically with $K$. We instead randomly assign responses to a sparse comparison graph, judge only its edges, and linearly reconstruct every response's round-robin score with exact conditional unbiasedness, even under cyclic preferences. We derive the minimax-optimal graph and reconstruction rule and show that achieving relative squared error $\epsilon$ requires $\Theta(\min\{K^2,K/\epsilon\})$ comparisons, an order that even adaptive or nonlinear methods cannot improve for large $K$. As a simple calibration-free instantiation for $K=2^d$, a hypercube schedule using $\tfrac{1}{2}K\log_2 K$ pairs attains the leading minimax rate with fixed weights. Across language model self-play experiments, the hypercube cuts squared gradient error by 59--69\% over uniform random pairing at the same budget, reduces end-to-en
    
[^55]: 盾在环式LLM智能体训练：是学会规则还是依赖盾牌？

    Shield-in-the-Loop Training of LLM Agents: Learning the Rules or Leaning on the Shield?

    [https://arxiv.org/abs/2612.48328](https://arxiv.org/abs/2612.48328)

    研究发现，在运行时盾牌保护下用GRPO训练的LLM智能体倾向于依赖盾牌而非内化规则，而主要贡献是通过在剔除被拦截调用后的联合成功轨迹上进行微调，显著缩小了测试时移除盾牌后的性能差距。

    

    使用工具的LLM智能体必须遵循操作规程，例如在退款前先核实客户身份。由时序逻辑规则编译而成的运行时盾牌可以拦截违规调用，并告知智能体原因。当盾牌在训练期间处于激活状态时，任何违规调用都无法实际执行。但这样一来，智能体究竟是学会了规则（从而形成第二层防御），还是仅仅依赖盾牌？我们在盾牌保护下使用GRPO进行训练，在测试时移除盾牌，并测量性能差距：即联合成功率（任务完成且未违反规则）损失了多少。在一个合成的订单处理环境中（Qwen3-1.7B，六个随机种子），以“免费拦截”（被拦截的调用没有代价）方式训练的智能体在每个种子上都存在差距，平均为0.38（未训练模型为0.29）。两处改动可以缩小这一差距。第一项，也是我们的主要成果，是对日志的再利用：我们在免费拦截运行产生的联合成功片段上进行微调。当把被拦截的调用从这些片段中剔除（而不是保留在上下文中）时，每个种子上的差距都更小，平均为0.09，而……

    arXiv:2612.48328v1 Announce Type: cross  Abstract: Tool-using LLM agents must follow procedures, such as verifying a customer before a refund. A runtime shield compiled from temporal-logic rules can block a rule-breaking call and tell the agent why. When it is active in training, no rule-breaking call runs. But do agents then learn the rules, which would add a second layer of defense, or lean on the shield? We train with GRPO under the shield, remove it at test, and measure the gap: how much joint success (task solved, no rule broken) is lost. On a synthetic order desk (Qwen3-1.7B, six seeds), agents trained with free blocks (no cost for a blocked call) had a gap in every seed, 0.38 on average (untrained model: 0.29). Two changes gave smaller gaps. The first, our main result, reuses the logs: we fine-tune on the joint-success episodes of the free-block run. With the blocked calls cut out of these episodes instead of kept in the context, the gap was smaller in every seed, 0.09 against 0
    
[^56]: 从失败中学习：面向扩散语言模型的验证式编辑蒸馏

    Learning from Failures: Verified Edit Distillation for Diffusion Language Models

    [https://arxiv.org/abs/2612.48324](https://arxiv.org/abs/2612.48324)

    提出VEDI训练后方法，通过将模型自身失败输出与经执行验证的教师修复对齐，训练模型预测编辑位置并仅重构被编辑区域，使扩散语言模型能够从失败中学习，且推理时无需教师或修复阶段。

    

    扩散语言模型的训练后优化通常训练模型去重构完整的正确回复。而从模型自身失败输出的修正中学习则更为困难，因为修正通常与失败输出在长度上不同。标准的掩码SFT在固定位置对token进行监督，因此必须将修正当作一个全新的回复来处理，无法表达哪些token应当保留、哪些应当修改。我们提出验证式编辑蒸馏（VEDI），这是一种训练后方法，利用经执行验证的教师对模型自身失败程序的修复来进行训练。VEDI将每个失败输出与其修复进行对齐，考虑插入和删除操作，并训练单一骨干模型来预测在哪里编辑、以及仅重构被编辑的区域。推理时使用原始采样器，无需教师模型或修复阶段。我们在四个扩散语言模型上评估VEDI，包括两个可变长度模型（FlexMDM 8B、DreamOn 7B）和两个固定长度模型（Dream-Code……（摘要截断）

    arXiv:2612.48324v1 Announce Type: cross  Abstract: Post-training of diffusion language models usually trains the model to reconstruct a complete correct response. Learning from a correction of the model's own failed output is harder, because the correction usually differs from the failure in length. Standard masked SFT supervises tokens at fixed positions, so it must treat the correction as a whole new response and cannot express which tokens to keep and which to change. We propose Verified Edit Distillation (VEDI), a post-training method that uses execution-verified teacher repairs of the model's own failed programs. VEDI aligns each failure with its repair, accounting for insertions and deletions, and trains one backbone to predict where to edit and to reconstruct only the edited region. Inference uses the original sampler, with no teacher or repair stage. We evaluate VEDI on four diffusion language models, two variable-length (FlexMDM 8B, DreamOn 7B) and two fixed-length (Dream-Code
    
[^57]: AVeG：面向具身智能的可验证且任务感知仿真环境的智能体式生成

    AVeG: Agentic Generation of Verifiable and Task-Aware Simulation Environments for Embodied AI

    [https://arxiv.org/abs/2612.48312](https://arxiv.org/abs/2612.48312)

    AVeG提出了一个智能体式框架，基于明确标准、记录的检查结果和可追溯证据，自动生成可验证且任务感知的三维仿真环境，支持从单房间到多层建筑的可调布局以及场景族的系统性变化。

    

    三维仿真环境是具身智能的关键基础设施，而快速迭代要求能够大规模生成环境。然而，扩大对多样化输入、多房间布局和长尾领域的覆盖，往往会破坏提示词保真度、功能组织或任务可行性。我们提出AVeG，一个用于可验证、任务感知环境生成的智能体式框架，其质量与可行性判断基于明确的标准、记录在案的检查结果以及可追溯的证据。其阶段感知生成器将可追溯的需求与参考视觉线索提取为功能场景程序，在八个构建钩子上引导决策，同时布局保持可调，覆盖从单房间到多层建筑。在此生成器的基础上，场景族在共享任务不变量的条件下改变布局、物体、外观和难度因素，并对每个变体进行重新绑定和重新验证。（原文摘要在此处截断）

    arXiv:2612.48312v1 Announce Type: cross  Abstract: 3D simulation environments are essential infrastructure for embodied AI, where rapid iteration demands generating environments at scale. Yet expanding coverage across diverse inputs, multi-room layouts, and long-tail domains often breaks prompt fidelity, functional organization, or task feasibility. We present AVeG, an agentic framework for verifiable and task-aware environment generation whose quality and feasibility judgments rest on explicit criteria, recorded check results, and traceable evidence. Its stage-aware generator extracts traceable requirements and reference visual cues into a Functional Scene Program, guiding decisions across eight construction hooks while layouts remain adjustable, from single rooms to multi-story buildings. Building on this generator, scene families vary layout, object, appearance, and difficulty factors under shared task invariants, rebinding and revalidating every variant. A generator-independent eva
    
[^58]: 基于大语言模型的知识图谱抽取的关系级可靠性：一项以验证为先的科学摘要研究

    Per-Relation Reliability of LLM-Based Knowledge Graph Extraction: A Verification-First Study on Scientific Abstracts

    [https://arxiv.org/abs/2612.48295](https://arxiv.org/abs/2612.48295)

    该研究首次按关系类型量化了大语言模型知识图谱抽取的可靠性差异，并发现只需核查三个最不可靠的关系类型就能覆盖62%的错误，从而以一半的核查量高效优先安排人工审核。

    

    大语言模型可以为知识图谱抽取三元组，但某些关系类型的可靠性可能低于其他关系类型。我们从200篇arXiv计算机科学摘要中抽取了六种关系类型，由一名标注人员对照源文本核查了来自155篇摘要的360个三元组。各关系的精确率介于0.45到0.75之间（聚类校正后p=0.012）：IMPROVES_OVER关系达到0.75，而ADDRESSES_TASK关系仅达到0.45。在60%的错误中，两个实体都出现在文本中，但它们之间的关系并未得到文本支持。两个大语言模型评判者接受了86-90%的三元组，而人类标注者仅接受65%。使用同一标注样本，我们发现核查三个最不可靠的关系类型即可覆盖62%的错误，同时只需核查一半的三元组。这些结果可能有助于优先安排人工审核，但研究局限于单一语料库和单名标注者。

    arXiv:2612.48295v1 Announce Type: new  Abstract: LLMs can extract triples for knowledge graphs, but some relation types may be less reliable than others. We extracted six relation types from 200 arXiv computer-science abstracts. One annotator checked 360 triples from 155 abstracts against the source text. Precision ranged from .45 to .75 across relations (cluster-adjusted $p=.012$). IMPROVES_OVER reached .75, while ADDRESSES_TASK reached only .45. In 60% of the errors, both entities appeared in the text, but the relation between them was not supported. Two LLM judges accepted 86-90% of triples, compared with 65% for the human annotator. Using the same labeled sample, we found that checking the three least reliable relation types covered 62% of errors while checking half the triples. These results may help prioritize human review. They are limited to one corpus and one annotator.
    
[^59]: 面向时间定位与细粒度视频描述的片段级奖励优化

    Segment-Level Reward Optimization for Temporally Grounded and Fine-Grained Video Descriptions

    [https://arxiv.org/abs/2612.48287](https://arxiv.org/abs/2612.48287)

    该论文提出了一种面向开放式视频描述生成的片段级奖励优化方法，通过强化学习在密集视频描述任务中实现时间定位准确且保留细粒度视觉细节的描述，克服了监督微调成本高、泛化受限的缺陷。

    

    随着基于大语言模型（LLM）的智能体日益成为检索和推理多模态信息的接口，结构化的视频描述为视频内容提供了一种高效的文本表示形式。现有的密集视频描述方法主要依赖于使用精心整理的指令-响应对数据进行监督微调（SFT），这种方式扩展成本高昂，且由于针对固定标注进行优化而可能限制模型的泛化能力。强化学习（RL）通过基于奖励的优化提供了一种替代方案，但近期视频理解领域的研究进展大多集中在面向特定查询的目标上。与特定查询任务不同，生成开放式描述需要在复杂的时空动态中识别出不同的事件，从冗余的视频内容中保留细粒度的视觉细节，并在长文本生成过程中避免重复和退化问题。为应对这些挑战，我们提出了……（摘要原文在此处被截断）

    arXiv:2612.48287v1 Announce Type: cross  Abstract: As large language models (LLMs) based agents increasingly serve as interfaces for retrieving and reasoning over multimodal information, structured video descriptions offer an efficient textual representation of video content. Existing approaches to dense video captioning primarily rely on supervised fine-tuning (SFT) with curated instruction-response data, which is costly to scale and can limit generalization by optimizing against fixed annotations. Reinforcement learning (RL) offers an alternative through reward-based optimization, but recent advances in video understanding have largely focused on query-specific objectives. Unlike query-specific tasks, generating open-ended descriptions requires identifying distinct events amid complex spatiotemporal dynamics, preserving fine-grained visual details from redundant video content, and avoiding repetition and degeneration during long-form generation. To address these challenges, we propos
    
[^60]: ChemScientistBench：AI智能体能否胜任计算化学家的工作？

    ChemScientistBench: can AI agents work as computational chemists?

    [https://arxiv.org/abs/2612.48285](https://arxiv.org/abs/2612.48285)

    该论文提出了包含40个开放式计算化学问题的ChemScientistBench基准，通过同时评估AI智能体得出的科学结论及其支撑计算证据来衡量其自主科研能力，发现当前智能体得分仅为13.54至64.67分（满分100），表明其自主研究能力仍有较大差距。

    

    人工智能正在从执行单个研究任务迈向自主研究。当科学家提出一个问题而不指定研究方案时，智能体能在多大程度上独立开展研究并得出可靠结论？仅凭任务成功率不足以评估自主研究中的两个关键判断，即需要何种证据来检验假设，以及该证据能支持哪些结论。为了在不规定研究路径的前提下比较智能体的自主研究能力，我们开发了ChemScientistBench，这是一个由40个源自文献的开放式计算化学问题组成的基准测试。以经过重新计算验证的已发表结果作为参照，我们评估了智能体提交的每一条科学结论及其支撑该结论的计算证据。在主要实验中，自主研究的科学得分均值介于13.54至64.67分（满分100分）之间。（注：原文摘要在此处截断）

    arXiv:2612.48285v1 Announce Type: new  Abstract: Artificial intelligence is moving from performing individual research tasks towards autonomous research. When scientists pose a question without specifying a research plan, to what extent can agents investigate it indepen?dently and draw reliable conclusions? Task success rates alone are insufficient to assess two key judgements in autonomous research, namely what evidence is needed to test a hypothesis and which conclusions that evidence supports. To compare agents' autonomous research capabilities without prescribing a research approach, we developed ChemScientistBench, a benchmark comprising 40 open-ended computational chemistry questions drawn from the literature. Using published findings verified by recalculation as a reference, we assessed each scientific conclusion submitted by the agents and its supporting computational evidence. In the main experiment, mean scientific scores for autonomous research ranged from 13.54 to 64.67 out
    
[^61]: ShotAlign：通过激活引导提升提示格式鲁棒性

    ShotAlign: Improving Prompt Format Robustness with Activation Steering

    [https://arxiv.org/abs/2612.48282](https://arxiv.org/abs/2612.48282)

    ShotAlign是一种无需训练的方法，通过在推理时向模型隐藏状态添加格式特定的引导向量，将零样本提示的表示对齐到少样本状态，从而大幅降低提示格式变化对大语言模型准确率的影响。

    

    仅改变提示的格式，例如大小写、分隔符或选项布局，就可能使大语言模型（LLM）的准确率波动数十个百分点，即使指令本身保持不变。少样本示例可以消除大部分这种波动，但代价是每次提示和推理调用都需要包含多个示例。我们提出ShotAlign，这是一种无需训练的方法，它在推理时为每种格式添加一个引导向量到模型的隐藏状态中，将零样本提示的隐藏状态移动到其对应模板的少样本状态。该方法只需要每种格式少量的示例和带标签的问题，并用单次零样本前向传播来回答每个查询。在8个开源模型和10个数据集上，ShotAlign将最佳与最差格式之间的中位数差距在多选题问答（MCQA）任务上从17.4个百分点降至3.9个百分点，在分类任务上从16.0降至7.2，并优于校准和引导基线方法。

    arXiv:2612.48282v1 Announce Type: cross  Abstract: Changing only the format of a prompt, such as its casing, separators or option layout, can change the accuracy of a large language model (LLM) by tens of points, even when the instruction itself stays the same. Few-shot demonstrations remove most of this spread, but at a cost of multiple demonstrations in every prompt and inference call. We propose ShotAlign, a training-free method that adds one steering vector per format to the model's hidden states at inference time, moving the hidden state of a zero-shot prompt to the few-shot state of its template. It needs only a few demonstrations and labelled questions per format, and answers each query with a single zero-shot forward pass. Across 8 open models and 10 datasets, ShotAlign cuts the median spread between the best and worst formats from 17.4 to 3.9 points on multiple-choice question answering (MCQA) and from 16.0 to 7.2 on classification, and beats calibration and steering baselines
    
[^62]: LLM智能体应该从同伴身上学到什么？基于FLEET的选择性经验迁移

    What Should LLM Agents Learn from Their Peers? Selective Experience Transfer with FLEET

    [https://arxiv.org/abs/2612.48281](https://arxiv.org/abs/2612.48281)

    FLEET是一种免训练的选择性经验迁移方法，它通过在成功轨迹中屏蔽依赖策略的动作、并仅在有证据表明失败原因时才编写条件规则，帮助LLM智能体从同伴经验中更有效地学习。

    

    当策略发生冲突时，智能体在使用成功的同伴演示时，其表现可能比没有任何记忆时更差。同伴可能向智能体展示了该检查什么，随后却采取了智能体自身策略所禁止的行动。我们提出了FLEET，这是一种免训练的方法，用于选择应该共享哪些步骤，以及何时失败才需要形成一条规则。在成功轨迹中，FLEET会屏蔽其标记为依赖策略的每个动作，同时屏蔽可能泄露该决策的直接结果。对于失败情况，只有当轨迹、成功的重试或测试报告表明了需要改变什么时，FLEET才会要求模型编写一条条件规则。在三个冻结模型的实验中，将示例与规则相结合，在11个程序化迁移设置中的10个里取得了比单独使用任一方法更高的平均分数。在六个Qwen设置中，FLEET在几乎相同的输入成本下，平均得分超过了Memp。在固定示例的情况下，测试报告使Qwen在先前实践中没有同伴解决过的AppWorld场景上的完成率提高了11个百分点。

    arXiv:2612.48281v1 Announce Type: new  Abstract: When policies conflict, agents can perform worse with successful peer demonstrations than with no memory. A peer can show an agent what to check and then take an action the agent's policy forbids. We present FLEET, a training-free method that selects which steps to share and when a failure warrants a rule. In successful traces, FLEET masks each action it flags as policy-dependent along with the immediate result that could reveal the decision. For failures, FLEET asks the model to write a conditional rule only when the trace, a successful retry, or a test report indicates what to change. Across three frozen models, combining examples and rules yields higher mean scores than either alone in 10 of 11 procedural transfer settings. FLEET outscores Memp on average across six Qwen settings at nearly the same input cost. With examples fixed, reports raise Qwen's completion rate by 11 percentage points on AppWorld scenarios no peer solved in prac
    
[^63]: 《幸存者：LLM游戏中的联盟、中间人与双重间谍》

    Survivors: Coalitions, Brokers, and Double Agents in LLM Gameplay

    [https://arxiv.org/abs/2612.48259](https://arxiv.org/abs/2612.48259)

    该研究发现，在没有强制协作规则的环境下，LLM智能体在《幸存者》式淘汰游戏中会自发形成联盟并协同投票，同时还会跨私密房间泄露情报、扮演“双重间谍”以谋取自身利益。

    

    语言模型智能体之间的互动日益增多，然而现有的多智能体游戏研究通常为智能体分配角色或共同目标，留下一个悬而未决的问题：当协作有益但并非强制时，智能体会自发构建出何种社会结构。我们使用Qwen3.5-27B（4-bit量化）模型研究了100场以真人秀《幸存者》为原型的十人淘汰制游戏，分为50组匹配对，分别关闭和开启扩展推理。玩家可以进行公开交流、在私密房间私下沟通、记录私密笔记，并持续投票直到剩下三名玩家。在63场游戏中，最后三名玩家在每一次投票中都协同行动，而在投票重分配的零假设下这一数字仅为10场；同时，只有10%的 eligible 投票针对自己的房间伙伴，而随机选择下这一比例应为45%。玩家还在不同私密房间之间泄露私密目标计划共607次，并在195个智能体回合中扮演“双重间谍”，在不同房间鼓吹相互冲突的目标；在未控制当轮被针对因素时，这种两面派行为与更高的被淘汰几率相关。此外，开启……（原文摘要在此处被截断）

    arXiv:2612.48259v1 Announce Type: new  Abstract: Language-model agents increasingly interact with one another, yet studies of multi-agent games assign roles or shared goals, leaving open which social structures agents build when coordination pays but is not required. We study 100 ten-player elimination games modeled on Survivor with Qwen3.5-27B (4-bit), in 50 matched pairs with extended reasoning disabled and enabled. Players communicate publicly and in private rooms, keep private notes, and vote until three remain. The final three voted together at every ballot in 63 games, compared with 10 under a vote-reassignment null, while only 10% of eligible votes targeted room partners against 45% under random choice. Players also leaked private target plans across rooms 607 times and acted as double agents by advocating conflicting targets across rooms in 195 agent-rounds; this duplicity was associated with higher removal odds before accounting for current-round targeting. Furthermore, enabli
    
[^64]: CodeDrive：一种面向自动驾驶的智能体式代码世界模型

    CodeDrive: An Agentic Code World Model for Autonomous Driving

    [https://arxiv.org/abs/2612.48247](https://arxiv.org/abs/2612.48247)

    CodeDrive通过将可执行的3D场景代码与生成式外观渲染解耦，构建了一个可编辑的自动驾驶世界模型，能够在视角和场景干预下生成空间关系一致的真实感视频。

    

    自动驾驶仿真需要在已记录的驾驶场景中改变相机视角或场景布局，并生成与这些干预相一致的真实感视频。现有的生成式世界模型往往缺乏可直接编辑的3D世界状态，导致在视角变化时难以保持空间关系。传统3D仿真器虽然支持精确编辑，但构建逼真的道路场景成本高昂。我们提出了CodeDrive，这是一种可编辑的驾驶世界模型，它将3D世界表示与像素渲染解耦：可执行的场景代码描述物体的位置、形状和运动，而生成模型则负责合成物体的外观。这种分工消除了在重建过程中恢复照片级真实细节的需要。多模态大语言模型从真实驾驶日志中提取语义观测，我们利用跨视角的投影误差来选择需要进一步检查的视角。

    arXiv:2612.48247v1 Announce Type: cross  Abstract: Autonomous driving simulation requires changing the camera viewpoint or scene layout within a recorded driving scenario and generating realistic videos consistent with those interventions. Existing generative world models often lack a directly editable 3D world state, making it difficult to preserve spatial relationships as the viewpoint changes. Conventional 3D simulators support precise editing, but building realistic road scenes is costly. We introduce CodeDrive, an editable driving world model that decouples 3D world representation from pixel rendering. Executable scene code describes the positions, shapes, and motion of objects, while a generative model synthesizes their appearance. This division removes the need to recover photorealistic detail during reconstruction. A multimodal large language model extracts semantic observations from real driving logs. We use projection errors across views to select views for further inspection
    
[^65]: 使用AI智能体自动化规划研究

    Automating Planning Research with AI Agents

    [https://arxiv.org/abs/2612.48240](https://arxiv.org/abs/2612.48240)

    本文证明现成的AI智能体可以自动化规划研究的完整研发循环，通过三种人机协作工作流从零构建并验证了Hadar、Orion和Altair三个面向不同规划场景的最先进规划器。

    

    自动规划器依赖于数十年的算法研究与工程积累。迄今为止，大型语言模型（LLM）对规划领域的帮助主要是直接生成计划或在现有规划器中编写单个组件。本文展示了现成的AI智能体能够自动化大部分研究与工程循环，从零开始构建并验证完整的规划器。我们呈现了来自自身规划研究的三个案例研究，每个案例测试了一种独特的人机协作工作流，旨在为特定规划场景构建最先进的规划器：Hadar用于分层任务网络规划，Orion用于代价最优的经典规划，Altair用于敏捷经典规划。这三种工作流展示了在研究中使用AI智能体的不同方式：在进展停滞时提供领域提示、启动编排协调的智能体集群，以及定期向智能体反馈大规模验证运行的结果。

    arXiv:2612.48240v1 Announce Type: new  Abstract: Automated planners rely on decades of algorithmic research and engineering. So far, large language models (LLMs) have helped planning mostly by generating plans directly or writing single components inside existing planners. In this paper, we show that off-the-shelf AI agents can automate much of the research and engineering cycle, building and verifying complete planners from scratch. We present three case studies from our own planning research, each testing a distinct human-agent workflow aimed at building a state-of-the-art planner for a specific planning setting: Hadar for hierarchical task network planning, Orion for cost-optimal classical planning, and Altair for agile classical planning. The three workflows illustrate distinct ways to use AI agents in research: providing domain tips when progress stalls, launching orchestrated swarms of agents, and periodically feeding back results from large-scale validation runs that the agents 
    
[^66]: 破窗效应：语言模型失效后的安全性退化

    The Broken-Window Effect: Post-Failure Safety Degradation in Language Models

    [https://arxiv.org/abs/2612.48235](https://arxiv.org/abs/2612.48235)

    该论文首次系统刻画了大语言模型的“破窗效应”——模型一旦产生一次不安全回复，后续攻击成功率会显著升高（原始目标平均提升30.7个百分点），且在多轮良性对话后仍持续存在，并揭示了将一个模型的失效历史重放为上下文也能攻击其他模型。

    

    arXiv:2612.48235v1 公告类型： new 摘要：针对大语言模型（LLM）的AI安全研究大多集中于诱导、刻画和预防初始安全失效，而对于一次不安全回复完成之后的安全性研究则相对较少。我们刻画了失效后安全退化（PFSD），即相对于匹配的安全对话历史，模型在一次不安全回复之后面对后续攻击时成功率的提升幅度。在六个模型全部失败的166个目标上，针对原始目标的后续攻击的PFSD最大，同一危害类别中最接近的不同目标次之，而从其他类别随机采样的目标最小（平均分别为30.7、11.9和2.3个百分点）。这种脆弱性在很大程度上能在回到良性对话后依然存在：在经过八个预定的良性轮次后，原始目标上的差距仍保留62%。我们还刻画了跨模型失效历史攻击，即将一个源模型的失效历史作为上下文重放给目标模型。在所测试的模型对上……（原文摘要在此处截断）

    arXiv:2612.48235v1 Announce Type: new  Abstract: AI safety research on large language models (LLMs) has largely focused on eliciting, characterizing, and preventing initial safety failures. Safety after a completed unsafe response remains less studied. We profile post-failure safety degradation (PFSD), the increase in follow-up attack success after an unsafe response relative to matched safe histories. Across 166 goals on which all six models failed, PFSD is largest for follow-ups on the original goal, smaller for the nearest distinct goal in the same harm category, and smallest for randomly sampled goals in other categories (30.7, 11.9, and 2.3 percentage points on average, respectively). Much of this vulnerability survives a return to benign conversation, with 62% of the original-goal gap remaining after eight scheduled benign turns. We also profile cross-model failure history attacks, which replay a source model's failure history as context for a target model. Across tested pairs, h
    
[^67]: 并非每个循环都需要每一位：面向循环语言模型的自适应低位复用

    Not Every Loop Needs Every Bit: Adaptive Low-Bit Reuse for Looped Language Models

    [https://arxiv.org/abs/2612.48228](https://arxiv.org/abs/2612.48228)

    提出EchoQuant方法，利用循环语言模型中低位权重在连续循环间修正相似的特点，让后续循环自适应复用先前修正，从而在平均减少13.7%权重读取、精度仅降0.33个百分点的情况下，实现高达2.80倍的解码加速。

    

    循环语言模型只存储一次共享权重块，但在生成每个 token 时会重复读取该权重。我们在保持存储权重和循环次数固定的情况下，研究精度与每个 token 权重读取位数之间的权衡。我们发现，共享权重的最低位在连续循环中通常会对层的输出做出相似的修正，这使得后续循环可以复用较早的修正，而无需重新读取这些位。通过选择何时读取最低位以及哪些层复用其修正，EchoQuant 使单个 4-bit 模型能够在每次循环、每个共享权重 3 至 4 位的读取预算下运行。在四个模型和三种量化方法上的实验表明，每个 token 在两个循环中读取全部 4 位而不是在每个循环中都读取，平均减少 13.7% 的共享权重读取，平均精度仅下降 0.33 个百分点。其 GPU 实现相比 3-bit 方案实现了高达 2.80 倍的解码加速。

    arXiv:2612.48228v1 Announce Type: new  Abstract: Looped language models store a shared block of weights once but read it repeatedly to generate each token. We study the trade-off between accuracy and the number of weight bits read per token while keeping the stored weights and loop count fixed. We find that the lowest bits of shared weights often make similar corrections to a layer's output across consecutive loops, allowing later loops to reuse an earlier correction without rereading those bits. By choosing when to read the lowest bits and which layers reuse their corrections, EchoQuant enables a single 4-bit model to operate at read budgets between 3 and 4 bits per shared weight per loop. Across four models and three quantization methods, reading all 4 bits in two loops per token instead of every loop reduces shared weight reads by 13.7% on average, with a drop of 0.33 percentage points in mean accuracy. Our GPU implementation achieves up to a $2.80\times$ decoding speedup over 3-bit
    
[^68]: vCRIS：基于跨层残差信号的大语言模型运行时安全控制

    vCRIS: Cross-Layer Residual Signals for Runtime Safety Control in Large Language Models

    [https://arxiv.org/abs/2612.48215](https://arxiv.org/abs/2612.48215)

    vCRIS 利用大语言模型在预填充到解码边界处自身跨层表征变化所生成的轻量级风险信号，实现对请求的放行、上报或拦截的运行时安全控制。

    

    针对大语言模型（LLM）的运行时防御通常在执行前检查输入或在解码后检查输出，而预填充到解码（prefill-to-decode）边界阶段尚未被充分利用。我们提出 vCRIS，一个运行时安全控制框架，它利用该边界处目标模型已有的内部状态来做出针对具体请求的决策。vCRIS 从模型特定的跨层表征变化中提取一个轻量级风险信号，并将其映射为 ALLOW（放行）、ESCALATE（上报）或 BLOCK（拦截）三种动作。这使得低风险请求可以直接解码，不确定的请求交由外部裁决，高风险请求则可在生成前被拦截。在来自四个模型家族的六个目标模型上，跨层表征在开发阶段展现出很强的区分能力，但冻结评估显示其迁移具有架构依赖性，且相比单层基线并无普遍优势。一个冻结的 Qwen2.5-7B 配置在一个全新的 1,000 样本确认集上达到了 0.9251 的 AUROC。

    arXiv:2612.48215v1 Announce Type: cross  Abstract: Runtime defenses for large language models (LLMs) typically inspect inputs before execution or outputs after decoding, leaving the prefill-to-decode boundary underused. We present vCRIS, a runtime safety control framework that uses existing target-model states at this boundary to make request-specific decisions. vCRIS derives a lightweight risk signal from model-specific cross-layer representation changes and maps it to ALLOW, ESCALATE, or BLOCK actions. This enables direct decoding of low-risk requests, external adjudication of uncertain requests, and pre-generation blocking of high-risk requests. Across six target models from four model families, cross-layer representations provide strong development-stage discrimination, while frozen evaluation shows architecture-dependent transfer and no uniform advantage over single-layer baselines. A frozen Qwen2.5-7B configuration achieves 0.9251 AUROC on a fresh 1,000-example confirmation set a
    
[^69]: 基于预测的混合资源在线公平分配

    Online Fair Division of Mixed Manna with Predictions

    [https://arxiv.org/abs/2612.48210](https://arxiv.org/abs/2612.48210)

    该论文研究了带预测的混合资源在线公平分配问题，证明每个参与者的净价值预测足以实现PROP1公平及两名参与者间的EF1公平，并刻画了预测出错时算法可获得的稳健性保证。

    

    在许多应用场景中，从内容审核到数据标注，物品必须在到达时即时分配，且对某些参与者而言可能是好处，对另一些参与者而言则是负担。我们研究哪些预测能够让在线算法公平地分配这类混合资源，以及当预测出错时能够保证什么。我们证明，每个参与者的净价值，即其获得物品的总价值减去承担负担的总成本，足以实现“除去一件物品的比例性”公平（PROP1），并且对于两名参与者的情况，足以实现“除去一件物品的无嫉妒性”公平（EF1）。然而，如果物品到达方能够对先前的分配决策做出反应，那么任何在预测净价值正确时保持公平的算法，在预测出错时都可能使某些参与者几乎得不到其按比例应得的份额，即使所有物品都很小。相比之下，在同时给定两个总量的预测时，存在一种算法，若预测正确，可分别在物品和负担两方面以任意小的误差保证PROP1公平性……

    arXiv:2612.48210v1 Announce Type: cross  Abstract: In many applications, from content moderation to data labeling, items must be allocated as they arrive and may be goods for some agents but chores for others. We study which predictions allow online algorithms to allocate such mixed manna fairly, and what can be guaranteed if the predictions are wrong. We show that each agent's net value, i.e., her total value of goods minus her total cost of chores, suffices for proportionality up to one item (PROP1) and, for two agents, envy-freeness up to one item (EF1). However, if the arrivals can react to earlier decisions, any algorithm that is fair when the predicted net values are correct may leave some agent with almost none of her proportional share when they are wrong, even if all items are tiny. In contrast, given predictions of both totals, there is an algorithm that guarantees PROP1 on goods and on chores separately, up to an arbitrarily small amount, if the predictions are correct, and 
    
[^70]: VisuoSelf：基于视觉-运动连带关系的具身自我识别

    VisuoSelf: Embodied Self-Recognition via Visuomotor Contingencies

    [https://arxiv.org/abs/2612.48206](https://arxiv.org/abs/2612.48206)

    提出了VisuoSelf基准，首次通过视觉-运动连带关系系统评估多模态大语言模型的具身自我识别能力，发现现有十四个模型仅在外部线索存在时才能识别自己控制的机械臂。

    

    多模态大语言模型（MLLMs）主要在感知、推理和任务成功等外部能力上进行评估，而诸如主体感等内部能力却很少被研究。然而，这些内部能力对于多臂机器人至关重要——每个机械臂必须表征自身状态，并将自己的控制与其他机械臂的运动区分开来。我们提出了VisuoSelf，这是一个通过视觉-运动连带关系进行具身自我识别的受控基准：给定一个运动指令流，模型需要从两个候选机械臂中选出受控的那个，或判断单个机械臂是否为自身。该冻结数据集包含2,592个平衡的模拟场景（27,648个指令-观察步骤），涵盖不同的机器人形态、视角和环境。三个场景构成一个线索阶梯，逐步移除揭示非自身机械臂的线索。在十四个MLLM上的实验表明，只有在线索和参考机械臂存在时，模型才能成功识别自身，即便是那些选择了w……（原文摘要在此处截断）

    arXiv:2612.48206v1 Announce Type: cross  Abstract: Multimodal large language models (MLLMs) are evaluated mainly on external abilities such as perception, reasoning, and task success, while internal capacities such as sense of agency remain little examined. Yet they matter for multi-arm robots, where each arm must represent its own state and tell its own control from the others' motion. We present VisuoSelf, a controlled benchmark of embodied self-recognition through visuomotor contingencies: given a motor-command stream, models either select the controlled arm from two candidates or judge whether a single arm is self. The frozen dataset contains 2,592 balanced simulated episodes (27,648 command-observation steps) across robot morphologies, viewpoints, and environments. Three scenes form a cue ladder that progressively removes the cues revealing the non-self arm. Across fourteen MLLMs, selecting the self succeeds only while cues and a reference arm remain, and even models that choose w
    
[^71]: 面向AI智能体的不确定性感知风险控制

    Uncertainty-Aware Risk Control for AI Agents

    [https://arxiv.org/abs/2612.48205](https://arxiv.org/abs/2612.48205)

    提出了ucagent框架，通过在每一步权衡误差降低与干预成本，并借助Learn-then-Test为所选策略的误差提供概率上界保证，从而控制多步语言模型智能体的最终答案错误。

    

    在多步AI智能体中，早期阶段引入的错误可能在后续决策中传播，即使其余步骤在局部上正确，最终仍会导致答案错误。我们提出了ucagent，一个用于控制多步语言模型智能体最终答案错误的框架。在每一步，控制器会权衡最终答案错误的预期减少量与重采样、回溯或请求审核的成本。我们在每条策略自身生成的轨迹上对其进行评估，统计干预后仍然存在的错误。对于固定的流水线以及从部署分布中抽取的独立校准任务，Learn-then-Test方法能够限定所选策略的总体误差超过指定目标的概率。在三个带有模拟专家审核的短推理基准上，当有一个可靠的审核者可用时，校准后的阈值方法与完整控制器相比具有竞争力。在MuSiQue上

    arXiv:2612.48205v1 Announce Type: new  Abstract: In multi-step AI agents, errors introduced at an early stage can propagate through subse- quent decisions and lead to an incorrect final answer, even when the remaining steps are locally correct. We introduce ucagent, a framework for controlling final-answer error in multi-step language-model agents. At each step, the controller weighs the expected reduction in final- answer error against the cost of resampling, backtracking or requesting review. We evaluate each policy on the trajectories it generates, counting errors that persist after intervention. For a fixed pipeline and independent calibration tasks drawn from the deployment distribution, Learn-then-Test bounds the probability of selecting a policy whose population error exceeds a specified target. Across three short reasoning benchmarks with simulated expert review, a calibrated threshold was competitive with the full controller when one reliable reviewer was available. On MuSiQue
    
[^72]: 在词元空间剪枝，在逻辑空间恢复：面向高效扩散式视觉语言模型的残差视觉压缩

    Prune in Token Space, Recover in Logit Space: Residual Visual Compression for Efficient Diffusion VLMs

    [https://arxiv.org/abs/2612.48193](https://arxiv.org/abs/2612.48193)

    提出免训练框架ReVC，通过在词元空间压缩视觉词元、并利用第1步全分辨率逻辑残差的跨步骤复用在逻辑空间恢复细节，大幅降低扩散式视觉语言模型的推理成本且几乎不损失精度。

    

    扩散式视觉语言模型在去噪过程中需要反复处理大量视觉词元，带来高昂的推理成本。视觉词元压缩虽能降低成本，但激进的剪枝会丢弃细粒度细节，而词元合并会模糊空间区分。在并行掩码扩散中，一次全分辨率步骤即可同时预测所有答案位置的逻辑值。利用这一特性，我们保持第1步不做压缩，将压缩解码形式化为残差逻辑估计，并提出残差视觉压缩（ReVC）——一个建立在词元空间压缩与逻辑空间恢复之间“双空间解耦”之上的免训练框架。ReVC通过一次压缩参考前向传播测得第1步的逻辑残差，并在压缩词元跟踪上下文更新的同时将该残差跨步骤复用。理论上，在共享状态下，残差复用可消除参考偏差，从而隔离出视觉—上下文交互的漂移，进而……

    arXiv:2612.48193v1 Announce Type: cross  Abstract: Diffusion vision-language models (dVLMs) repeatedly process numerous visual tokens during denoising, incurring substantial inference cost. Visual token compression reduces this cost, but aggressive pruning can discard fine details and merging can blur spatial distinctions. In parallel masked diffusion, one full-resolution step predicts logits for all answer positions simultaneously. Exploiting this property, we keep Step~1 uncompressed, formulate compressed decoding as residual logit estimation, and propose Residual Visual Compression (ReVC), a training-free framework built on \emph{dual-space decoupling} between token-space compression and logit-space recovery. ReVC measures the Step~1 logit residual via one compressed reference forward and reuses it across steps while compressed tokens track contextual updates. Theoretically, at shared states, residual reuse cancels reference bias to isolate visual--context interaction drift, which g
    
[^73]: 力引导流匹配解锁非均相催化剂发现中的过渡态动力学

    Force-guided flow matching unlocks transition-state kinetics for heterogeneous catalyst discovery

    [https://arxiv.org/abs/2612.48191](https://arxiv.org/abs/2612.48191)

    CatPass是一个物理在环的流匹配生成框架，通过在两次流匹配过程之间查询冻结原子间势的在线力来解决金属体系几何-能量解耦问题，基于23.9万条CI-NEB路径数据训练，将过渡态能垒预测中位误差从0.335 eV降至0.106 eV，为非均相催化剂发现提供了兼具速度与物理准确性的能垒计算新范式。

    

    非均相催化剂的发现依赖于跨越热力学暴露晶面和竞争活性位点的活化能垒，然而计算动力学领域仍然分裂为缓慢的轨迹搜索方法和快速的、不依赖结构的能垒回归模型两类。在此，我们提出了CatPass，一个物理在环的生成式框架，其训练数据集CatPass-239k包含239,000条周期性攀爬像微弹性带（CI-NEB）路径，涵盖3,296个暴露的金属间化合物晶面、四种吸附位点模式、88种模板和55种元素。通过扩展来自推理和结构生物学Transformer的权重共享循环机制，CatPass-Unified（1326万参数）通过一个共享的O(3)等变（l_max = 2）Flow-DiT主干网络运行两次流匹配过程，并在两次过程之间查询冻结的原子间势，使在线力信息能够解决金属体系中几何-能量解耦问题，将验证集的中位能垒误差从0.335 eV降至0.106 eV，并进一步降至0……

    arXiv:2612.48191v1 Announce Type: cross  Abstract: Heterogeneous catalyst discovery depends on activation barriers across thermodynamically exposed facets and competing active sites, yet computational kinetics remains split between slow trajectory searches and fast, structure-free barrier regressors. Here we introduce CatPass, a physics-in-the-loop generative framework trained on CatPass-239k, comprising 239,000 periodic climbing-image nudged elastic band (CI-NEB) pathways spanning 3,296 exposed intermetallic facets, four adsorption-site modes, 88 templates, and 55 elements. Extending weight-tied looping from reasoning and structural-biology transformers, CatPass-Unified (13.26M parameters) runs two flow-matching passes through one shared O(3)-equivariant (l_max = 2) Flow-DiT backbone, querying a frozen interatomic potential between passes so online forces resolve metallic geometry-energy decoupling, lowering validation median barrier error from 0.335 to 0.106 eV across passes and to 0
    
[^74]: TraCo：用于识别LLM智能体新兴信息需求的轨迹编译方法

    TraCo: Trajectory Compilation for Recognizing Emerging Information Needs in LLM Agents

    [https://arxiv.org/abs/2612.48189](https://arxiv.org/abs/2612.48189)

    该论文借鉴增量程序分析中编译器追踪依赖关系以检查受影响代码的原理，提出TraCo方法，通过结构分析和语义分析围绕跨步骤依赖关系组织搜索轨迹，从而在LLM智能体主动追求之前识别搜索过程中涌现的、未被察觉的新兴信息需求。

    

    尽管人们已努力满足大型语言模型（LLM）智能体的信息需求，但搜索本身可能会产生一些未被察觉的新需求。我们的分析表明，搜索步骤之间的依赖关系可以在智能体主动追求这些需求之前将其揭示出来。许多方法依赖LLM从交互历史中推断这些依赖关系，但LLM常常难以整合分散在长上下文中的证据。增量程序分析中也存在类似的挑战，编译器在局部修改后追踪依赖关系，以识别并重新检查其他地方受影响的代码。借鉴这一原理，我们提出了TraCo，它围绕跨步骤依赖关系来组织搜索轨迹，以识别新兴的信息需求。结构分析将新发现与可能需要重新审查的早期发现联系起来，而语义分析则将它们共同重新评估，以确定需要验证什么以及为什么要验证。在三个基准测试和两个（后续内容截断）

    arXiv:2612.48189v1 Announce Type: cross  Abstract: Despite efforts to satisfy the information needs of large language model (LLM) agents, search itself can give rise to new needs that go unrecognized. Our analysis shows that dependencies across search steps can reveal these needs before agents actively pursue them. Many approaches rely on LLMs to infer these dependencies from interaction histories, but LLMs often struggle to integrate evidence scattered across long contexts. A similar challenge arises in incremental program analysis, where compilers trace dependencies after a local edit to identify and recheck affected code elsewhere. Drawing on this principle, we propose TraCo, which organizes search trajectories around cross-step dependencies to recognize emerging information needs. Structural analysis links new findings to earlier ones that may warrant reexamination, while semantic analysis reassesses them together to determine what to verify and why. Across three benchmarks and two
    
[^75]: 大语言模型能学会推断变化的潜在状态吗？

    Can Large Language Models Learn to Infer Changing Latent States?

    [https://arxiv.org/abs/2612.48188](https://arxiv.org/abs/2612.48188)

    该论文证明大语言模型可以通过模仿动态贝叶斯教师学会推断会变化的潜在状态并泛化到多变化场景和其他任务，且引入显式后验监督能提升其信念推断的准确性。

    

    当潜在状态可能发生变化时，推断其当前取值需要在过去的观测与新证据之间进行权衡。我们研究大语言模型（LLM）能否通过模仿动态贝叶斯教师的决策来习得这种能力。以航班推荐作为受控实验场景，我们展示了在与最多只有一次偏好变化的交互中训练的模型，能够泛化到包含多次变化的更长交互、酒店推荐以及 WebShop 上的商品选择任务。当观测结果相互冲突时，模型会同时依据证据的强度和出现时机来权衡证据。为了更好地理解这些决策背后的信念，我们提出了显式后验监督，该方法提高了模型信念报告的准确度。我们进一步发现，模型的内部表征编码了教师后验的信息，并且在模型之间迁移激活值能够系统性地将它们的决策推向（原文在此处被截断）……

    arXiv:2612.48188v1 Announce Type: new  Abstract: When a latent state can change, inferring its current value requires weighing past observations against new evidence. We investigate whether large language models (LLMs) can acquire this ability by imitating the decisions of a dynamic Bayesian teacher. Using flight recommendation as a controlled setting, we show that models trained on interactions with at most one preference change generalize to longer interactions with multiple changes, hotel recommendation, and product selection on WebShop. When observations conflict, the models weigh evidence according to both its strength and timing. To better understand the beliefs underlying these decisions, we introduce explicit posterior supervision, which improves the accuracy of the models' belief reports. We further find that their internal representations encode information about the teacher's posterior and that transferring activations between models systematically moves their decisions towa
    
[^76]: 面向扩散强化学习的流映射信用分配

    Flow Map Credit Assignment for Diffusion Reinforcement Learning

    [https://arxiv.org/abs/2612.48168](https://arxiv.org/abs/2612.48168)

    提出流映射策略迭代（FMPI）框架，利用流映射作为评论家满足贝尔曼方程，从而无需昂贵的轨迹组即可实现步级信用分配，加速收敛并提升扩散模型与终端奖励的对齐效果，同时还能生成对齐的少步流模型。

    

    在线强化学习将扩散模型和流模型与终端奖励进行对齐，但准确的步级信用分配仍然充满噪声且成本高昂。我们认为，步级信用分配应当利用生成模型自身的轨迹结构，而不是依赖昂贵的轨迹组。我们提出流映射策略迭代（FMPI），这是一个使用流映射作为评论家来实现扩散对齐的在线框架。通过将任意带噪状态直接映射到其干净的确定性终点，流映射在终端奖励下满足贝尔曼方程，并将策略评估简化为流映射蒸馏。该评论家通过反向SDE扰动实现零阶策略改进，产生带有步级信用的标准策略梯度，而无需提示组或价值模型。我们的实验表明，FMPI收敛更快，比现有基线取得更强的对齐效果，并同时生成对齐的少步流模型。

    arXiv:2612.48168v1 Announce Type: cross  Abstract: Online reinforcement learning aligns diffusion and flow models to terminal rewards, but accurate step-level credit assignment remains noisy and costly. We argue that step-level credit assignment should exploit the generative model's own trajectory structure, rather than relying on expensive trajectory groups. We propose Flow Map Policy Iteration (FMPI), an online framework that uses a flow map as a critic for diffusion alignment. By mapping any noisy state directly to its clean deterministic endpoint, a flow map satisfies the Bellman equation under terminal rewards and reduces policy evaluation to flow map distillation. This critic enables zeroth-order policy improvement via reverse-SDE perturbations, yielding standard policy gradients with step credit without prompt groups or value models. Our experiments show that FMPI converges faster, achieves stronger alignment than existing baselines, and jointly produces an aligned few-step flow
    
[^77]: 多轮FlowBalance：面向交互式智能体的基于结果锚定的自我改进

    Multi-Turn FlowBalance: Outcome-Grounded Self-Improvement for Interactive Agents

    [https://arxiv.org/abs/2612.48151](https://arxiv.org/abs/2612.48151)

    提出Multi-Turn FlowBalance与Multi-Turn FlowRL，通过仅对策略动作相对冻结参考进行评分、以同任务完整回合构建目标并经固定组偏移和动作词元权重传递到训练片段，实现交互式智能体的结果锚定自我改进，同时给出精确改进恒等式与结果退化的二次方界。

    

    多轮推理智能体必须协调信息收集与动作执行才能完成任务。从自身交互中学习需要在长历史序列中保留回合级别的反馈，而这些历史中混杂着策略动作与环境观测。我们提出了用于结果锚定自我改进的Multi-Turn FlowBalance与Multi-Turn FlowRL。两种方法均仅针对冻结参考策略对策略动作进行评分，从同一任务的完整回合中构建目标，并通过固定的组偏移和动作词元权重将这些目标传递到训练片段中。FlowRL仅使用终端结果；FlowBalance则额外引入在每次更新期间保持固定的引导信号。在具有固定动力学和终端评分的有限交互树上，我们针对理想的结果目标证明了精确的改进恒等式，将结果退化以残余引导失配的程度给出二次方界定，并量化了回合……

    arXiv:2612.48151v1 Announce Type: cross  Abstract: Multi-turn reasoning agents must coordinate information gathering and action execution to complete a task. Learning from their own interactions requires preserving episode-level feedback across long histories that mix policy actions with environment observations. We introduce \textbf{Multi-Turn FlowBalance} and \textbf{Multi-Turn FlowRL} for outcome-grounded self-improvement. Both methods score only policy actions against a frozen reference, construct targets from complete episodes of the same task, and carry those targets into training segments through fixed group offsets and action-token weights. FlowRL uses terminal outcomes alone; FlowBalance adds guidance held fixed during each update. On finite interaction trees with fixed dynamics and terminal scores, we prove an exact improvement identity for the ideal outcome-only target, bound outcome degradation quadratically in residual guidance misalignment, and quantify the effects of epi
    
[^78]: 多义场景下GraphRAG方法的基准测试与改进

    Benchmarking and Improving GraphRAG Methods Under Polysemous Scenarios

    [https://arxiv.org/abs/2612.48147](https://arxiv.org/abs/2612.48147)

    该论文构建了多义性问答基准PolysemyQA，揭示了实体同名合并导致现有GraphRAG方法准确率明显下降的问题，并提出即插即用方法DeNoM，通过将混合实体知识解耦为独立节点并过滤不相关信息来提升GraphRAG性能。

    

    图检索增强生成（GraphRAG）在多跳推理等复杂问答任务中展现出优势，因为它能够将外部知识组织为由大语言模型构建的知识图谱。然而，为了保持图的连通性，现有的GraphRAG方法通常会合并具有相同或相似表面名称的实体节点，这可能将不同概念的知识混合到单个节点中，并引入不相关的信息。为了研究这一尚未被充分探索的问题，我们构建了PolysemyQA，一个专为多义场景设计的问答基准，并在其上评估了多种现有的GraphRAG方法。我们的发现表明，多义性会导致现有GraphRAG方法的答案准确率明显下降。我们提出了DeNoM，一种用于减少同名实体噪声的即插即用方法。DeNoM将混合的实体知识解耦为可独立选择的节点，并过滤不相关的知识。

    arXiv:2612.48147v1 Announce Type: cross  Abstract: Graph Retrieval-Augmented Generation (GraphRAG) has shown advantages in complex question answering tasks such as multihop reasoning, since it can organize external knowledge into knowledge graphs constructed by large language models. However, to preserve graph connectivity, existing GraphRAG methods often merge entity nodes with the same or similar surface names, potentially mixing knowledge about distinct concepts within a single node and introducing irrelevant information. To study this underexplored problem, we construct PolysemyQA, a question answering benchmark designed for polysemous scenarios, and evaluate multiple existing GraphRAG methods on it. Our findings reveal that polysemy leads to a clear drop in the answer accuracy of existing GraphRAG methods. We propose DeNoM, a plug-in method for reducing same-name entity noise. DeNoM decouples mixed entity knowledge into independently selectable nodes and filters irrelevant knowled
    
[^79]: 权重空间编程的系统性研究

    A Systematic Study into Weight-Space Programming

    [https://arxiv.org/abs/2612.48142](https://arxiv.org/abs/2612.48142)

    本文系统研究了 LLM 的权重空间编程能力，发现其可直接从权重中解码类别标签并在不看图像的情况下构建视觉特征，但作为基于梯度训练的替代方案仍存在明显局限。

    

    大型语言模型在读取和写入神经网络权重方面究竟能走多远？我们使用 GPT-6.2 Astra 在多种架构和任务上系统性地研究了权重空间编程，并改变其对计算工具、训练样本和评估反馈的访问权限。通过直接在训练好的权重上进行计算，Astra 无需任何一次前向传播就从一个 CNN 中恢复了 CIFAR-10 的全部十个类别标签。它还在没有看过任何图像的情况下构建出了有用的视觉特征。在视觉和语言任务中，其最强的程序严重依赖于数据驱动的权重拟合，但始终不及反向传播。仅凭权重将预测行为从预训练的教师模型迁移到更小的学生模型也被证明具有挑战性。综合来看，我们的研究结果揭示了权重空间编程作为基于梯度的训练替代方案存在明显局限性，同时凸显了其在权重解释和特征构建方面的潜力。

    arXiv:2612.48142v1 Announce Type: cross  Abstract: How far can LLMs go in reading and writing neural network weights? We systematically study weight-space programming with GPT-6.2 Astra across multiple architectures and tasks, varying its access to computational tools, training examples, and evaluation feedback. By computing directly on trained weights, Astra recovered all ten CIFAR-10 class labels from a CNN without a single forward pass. It also constructed useful visual features without seeing any images. Across vision and language tasks, its strongest programs relied heavily on data-driven weight fitting, yet consistently fell short of backpropagation. Transferring predictive behavior from a pretrained teacher to a smaller student using weights alone also proved challenging. Taken together, our findings reveal clear limitations of weight-space programming as an alternative to gradient-based training, while highlighting its potential for weight interpretation, feature construction, 
    
[^80]: 微动态扩散：通过单步条件去噪学习4D微表情动态

    Micro-Dynamic Diffusion: Learning 4D Micro-Expression Dynamics via One-Step Conditional Denoising

    [https://arxiv.org/abs/2612.48139](https://arxiv.org/abs/2612.48139)

    该论文提出微动态扩散方法，将DDPM的逆向扩散过程从样本生成转变为通过单步条件去噪学习4D微表情动态，弥合了情绪标签与细粒度面部肌肉运动之间的语义鸿沟，同时提升了噪声鲁棒性。

    

    4D微表情识别（4DMER）的核心挑战在于建模极其细微且短暂的面部动态。传统的判别式方法通常缺乏对微表情（ME）强度演化的显式建模，并且主要依赖粗粒度的类别监督来进行动态学习。这造成了一种语义鸿沟，因为情绪标签对于细粒度的面部肌肉运动所能提供的指导十分有限。此外，3D观测中的噪声进一步阻碍了对细微动态的建模。为了解决这些问题，条件去噪扩散概率模型（DDPMs）提供了一种新的视角，因为其条件去噪机制能够提供密集的学习约束，而其破坏-重建范式可以提高对噪声的鲁棒性。与现有的面向样本生成的DDPM不同，我们证明了逆向扩散过程可以从目标引导的样本合成转变为（原文在此处截断）……

    arXiv:2612.48139v1 Announce Type: cross  Abstract: The core challenge of 4D micro-expression recognition (4DMER) lies in modeling extremely subtle and brief facial dynamics. Conventional discriminative methods often lack explicit modeling of micro-expression (ME) intensity evolution and primarily rely on coarse-grained category supervision for dynamic learning. This creates a semantic gap, as emotion labels provide limited guidance for fine-grained facial muscle movements. Moreover, noise in 3D observations further hinders the modeling of subtle dynamics. To address these issues, conditional Denoising Diffusion Probabilistic Models (DDPMs) provide a new perspective, as their conditional denoising mechanism offers dense learning constraints and their corruption-reconstruction paradigm can improve robustness to noise. Different from existing sample-generation-oriented DDPMs, we demonstrate that the reverse diffusion process can be transformed from target-guided sample synthesis into inte
    
[^81]: 从混合读数到可靠的NO₂估计：面向移动传感器校准的机理知情历史贡献建模

    From Mixed Readings to Reliable NO2 Estimates: Mechanism-Informed Historical Contribution Modeling for Mobile Sensor Calibration

    [https://arxiv.org/abs/2612.48127](https://arxiv.org/abs/2612.48127)

    提出机理知情的移动感知残差反演网络（MobiRIN），通过显式建模历史暴露的贡献来校准车载移动NO₂传感器，在参考标签有限的情况下实现可靠的道路级空气质量监测。

    

    可靠地校准安装在车辆上的低成本传感器对于道路级空气质量监测至关重要。传感器响应滞后和车辆运动会导致当前读数保留近期暴露的信息，而可靠的参考标签仍然有限。现有的校准方法主要依赖静态映射或隐式时间表示，在显式建模历史影响或利用未标记轨迹方面手段有限，且不会将混合浓度读数视为参考目标。因此，我们提出了移动感知残差反演网络，这是一个面向移动NO₂传感器校准的机理知情框架。MobiRIN从电极信号中导出条件依赖的表观响应，并使用移动自适应Mamba2来建模不规则采样和车辆运动条件下的传感器动态，从而能够估计总体历史影响以及近期暴露的相对贡献。

    arXiv:2612.48127v1 Announce Type: new  Abstract: Reliable calibration of low cost sensors mounted on vehicles is essential for road level air quality monitoring. Sensor response lag and vehicle motion can cause current readings to retain information from recent exposures, while reliable reference labels remain limited. Existing calibration methods mainly rely on static mappings or implicit temporal representations, providing limited means to model historical influence explicitly or exploit unlabeled trajectories without treating mixed concentration readings as reference targets. We therefore propose the Mobility Aware Residual Inversion Network (MobiRIN), a mechanism informed framework for mobile NO2 sensor calibration. MobiRIN derives a context conditioned apparent response from electrode signals and uses Mobility Adaptive Mamba2 to model sensor dynamics under irregular sampling and vehicle motion, enabling estimation of the overall historical influence and relative contributions of r
    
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
    
[^84]: BeyondHit：使用 DC-GRPO 训练参考引导的商品九宫格广告智能体

    BeyondHit: Training a Reference-Guided Agent for Product Grid Advertising with DC-GRPO

    [https://arxiv.org/abs/2612.48115](https://arxiv.org/abs/2612.48115)

    该论文提出 BeyondHit 框架，用 DC-GRPO 训练语言策略智能体，从历史爆款广告构成的图中选取参考并结合目标商品事实，自动生成事实准确、创意多样的九宫格商品广告。

    

    商业广告需要为一个商品生成多种网格版式，同时保证宣传内容符合事实。历史上成功的广告（爆款）提供了可复用的创意结构——设定、版式、叙事选择——但其与特定商品绑定的内容无法直接复用。我们提出 BeyondHit，它将历史广告组织成一个由共享创意属性连接的簇构成的图，并为目标商品生成替代性的九宫格广告。语言策略是唯一被训练的组件：它从图中选择第一个参考广告，读取更新后的候选菜单，决定是停止还是追加第二个参考，然后为冻结的渲染器撰写有据可依的九宫格广告计划。参考广告提供结构，目标商品记录提供事实。从整个网格的结果出发训练该策略十分困难：一个轨迹级奖励需要同时覆盖简短的参考决策和冗长的广告计划，且“停止”动作过于罕见，难以出现在普通的采样组中。我们……（摘要在此处被截断）

    arXiv:2612.48115v1 Announce Type: new  Abstract: Commercial advertising needs many grid layouts for one item while keeping its claims factual. Historical successful ads (hits) offer reusable creative structure -- settings, layouts, narrative choices -- but their product-specific content cannot be reused directly. We present BeyondHit, which organizes historical ads into a graph of clusters linked by shared creative attributes and generates alternative nine-panel ads for a target product. A language policy is the only trained component: it selects a first reference from the graph, reads an updated menu, decides whether to stop or add a second reference, then writes a grounded nine-panel plan for a frozen renderer. References supply structure; target records supply the facts. Training this policy from a whole-grid outcome is hard: one trajectory-level reward covers both a short reference decision and a long plan, and the stop action is too rare to appear in ordinary rollout groups. We th
    
[^85]: 覆盖并非信用：审计智能体强化学习中的工具使用决策与文本规划

    Coverage Is Not Credit: Auditing Tool-Use Decisions and Text Planning in Agentic Reinforcement Learning

    [https://arxiv.org/abs/2612.48111](https://arxiv.org/abs/2612.48111)

    该论文审计了智能体强化学习中“工具动作被采样不等于获得训练信用”的差距，证明构造强制纳入合法动作标签并改变优势基线的分组能让智能体学会停止决策（47/279），但有效分支数（1.02–1.15）表明训练权重仍未真正分散到多个分支上。

    

    在智能体强化学习中，采样到一个工具动作并不保证它在优化目标中获得可观的权重。我们在三个粒度上审计这一差距——工具使用决策、以工具观测为条件的规划，以及描述每个输出的指令片段——实验在一个九面板产品布局任务上进行：智能体在第一次检索后决定是再次检索还是停止，然后为每个面板撰写一段描述。GRPO 与优势放大都无法学会停止（279 个验证产品中 0 个成功），而通过构造强制将合法动作标签纳入每个组并改变优势基线、同时保持计划轨迹数量不变的分组方式，则在同样的 279 个产品中的 47 个上学会了停止。然而，采样这些标签并不能分散训练权重：在四次布局运行中，按基础权重计算的后期有效分支数仅为 1.02–1.15；在纯文本的 HotpotQA 改编任务上，该值在全部四个随机种子中从 1.816 降至 1.373。（原文摘要在此处被截断）

    arXiv:2612.48111v1 Announce Type: new  Abstract: In agentic RL, sampling a tool action does not guarantee it gets appreciable weight in the objective. We audit this gap at three granularities -- the tool-use decision, the plan conditioned on the tool observation, and the instruction spans describing each output -- on a nine-panel product-layout task, where the agent decides after a first retrieval whether to retrieve again or stop, then writes one description per panel. GRPO and advantage amplification both fail to learn stopping (0 of 279 validation products), whereas constructed groups that force the legal action labels into each group and change the advantage baseline, with planned trajectory counts held fixed, learn it on 47 of the same 279. Yet sampling those labels does not spread training weight: the late effective branch count by base weight is 1.02-1.15 across four layout runs, and falls from 1.816 to 1.373 in all four seeds on a text-only HotpotQA adaptation. Forced continuat
    
[^86]: 循环连接：利用逐层记忆改进上下文学习

    Loop Connections: Improving In-Context Learning with Layer-Wise Memory

    [https://arxiv.org/abs/2612.48093](https://arxiv.org/abs/2612.48093)

    该论文提出带循环连接的循环Transformer（LT-LC），通过将每层的更新直接传递至下一循环中对应层的输入，实现了基于动量的优化和迭代式精炼，并在理论上证明了其相比标准循环Transformer具有更低的总体风险、更快的训练速度以及隐藏状态范数的上界。

    

    循环Transformer（Looped Transformers, LTs）已被证明在上下文线性回归和语言建模中均十分有效。标准LTs重复应用相同的层，并将各层的更新累积到一个共享的隐藏状态中。这种设计带来了两个挑战：（i）在线性回归中，后续循环无法再单独访问每一层的梯度更新；（ii）在语言建模中，来自同一层的更新往往在不同循环间趋于对齐，导致隐藏状态范数过度增长。我们提出了带循环连接的循环Transformer（LT-LC），它将某一循环中每一层的更新直接连接到下一循环中该层的输入。LT-LC在线性回归中实现了基于动量的优化，并在语言建模中鼓励迭代式精炼。我们证明了LT-LC在线性回归中相比标准LTs能够取得更低的总体风险和更快的训练速度，并推导出隐藏状态范数的上界。在数值上下文……实验（原文此处截断）

    arXiv:2612.48093v1 Announce Type: cross  Abstract: Looped Transformers (LTs) have proven effective for both in-context linear regression and language modelling. Standard LTs repeatedly apply the same layers and accumulate their updates in a shared hidden state. This design presents two challenges. (i) In linear regression, subsequent loops can no longer access each layer's gradient update separately. (ii) In language modelling, updates from the same layer tend to align across loops, leading to excessive growth of hidden-state norms. We introduce the Looped Transformer with Loop Connection (LT-LC), which directly links each layer's update in one loop to its input in the next. LT-LC enables momentum-based optimisation in linear regression and encourages iterative refinement in language modelling. We prove that LT-LC can achieve lower population risk and faster training than standard LTs in linear regression, and derive an upper bound on hidden-state norms. Experiments on numerical in-con
    
[^87]: OrganicBench：大语言模型能像化学家一样推理吗？

    OrganicBench: Can Large Language Models Reason Like Chemists?

    [https://arxiv.org/abs/2612.48086](https://arxiv.org/abs/2612.48086)

    该论文提出了OrganicBench，一个包含1200多道基于真实文献的有机化学多模态基准测试，通过产物预测、中间体推断和反应机理推理等任务评估大语言模型能否像化学家一样进行真实世界的化学推理。

    

    大语言模型在编程和数学定理证明方面已经超越了人类专家。然而，它们在解决现实世界的自然科学问题时仍然力不从心，这限制了其在自主科学发现方面的潜力。我们发现，有机化学是一个扎根于现实世界化学的丰富且具有挑战性的测试平台，可用于评估“AI化学家”。为此，我们推出了OrganicBench，这是一个多模态基准测试，包含超过1200道源自已发表研究文献、具有挑战性的有机化学问题。在给定以图像、SMILES字符串或分子图形式呈现的问题描述时，模型需要预测反应产物、推断关键中间体，并对反应机理进行推理。这些任务要求模型理解真实的反应条件、运用正确的知识，并在多步合成路线中进行复杂推理，超越了基于记忆的事实性问答。

    arXiv:2612.48086v1 Announce Type: new  Abstract: Large language models have surpassed human experts in coding and mathematical theorem proving. However, they still struggle to tackle natural science problems in the real world, thereby limiting their potential for autonomous scientific discovery. We find that organic chemistry is a rich and challenging testbed grounded in real-world chemistry for evaluating AI chemists. To this end, we introduce OrganicBench, a multimodal benchmark comprising over 1,200 challenging organic chemistry problems grounded in published research literature. Given problem descriptions in images, SMILES strings, or molecular graphs, models are tasked with predicting reaction products, inferring key intermediates, and reasoning about reaction mechanisms. These tasks require models to understand realistic reaction conditions, apply correct knowledge, and perform complex reasoning in multistep synthetic routes, going beyond factual question answering based on memor
    
[^88]: WeaveWAM：将公开人类与机器人数据编织成一个因果世界动作模型

    WeaveWAM: Weaving Public Human and Robotic Data into a Causal World Action Model

    [https://arxiv.org/abs/2612.48085](https://arxiv.org/abs/2612.48085)

    WeaveWAM 是一个约 31B 参数的因果世界动作模型，完全基于公开人类与机器人视频数据训练，通过非对称分块因果注意力将自生成视觉目标与动作驱动的未来动态分离，实现了目标稀疏复用、无需视频的闭环更新，以及预测视野与刷新频率的解耦。

    

    扩展通用世界动作模型（WAM）的规模已经超出了仅依靠机器人遥操作数据的范畴，这使得公开的人类、手持设备与机器人视频成为一个极具吸引力的基础数据来源。然而，将这些数据编织在一起面临诸多挑战：移动的头戴式相机与固定的机器人相机之间的差异、非结构化叙述与有灵活关节的手部（相对于机器人夹爪）的不匹配、动作的异构性，以及在执行动作之前需要预测未来视频所带来的延迟。我们提出了 WeaveWAM，一个约 310 亿参数的因果世界动作模型，完全基于公开可用的开源和开放获取数据进行预训练与中期训练。它将一个稀疏视频主干与一个紧凑的动作专家耦合在一起，在非对称分块因果注意力机制下，将自生成的视觉目标与动作条件下的未来动态分离开来，从而实现稀疏目标复用以及无需视频的闭环更新。该自生成目标锚定在序列起点，无需预先获知任务时长，将预测视野与刷新频率解耦，统一了回合终止式指导与周期性局部指导，同时对不完美的目标保持鲁棒性。

    arXiv:2612.48085v1 Announce Type: cross  Abstract: Scaling generalist world action models (WAMs) has outgrown robot teleoperation alone, making public human, handheld, and robotic videos a compelling foundation. Yet weaving them faces moving head versus fixed robot cameras, unstructured narrations and articulated hands versus grippers and heterogeneous actions, and future-video latency before acting. We present WeaveWAM, a ~31B causal WAM pre-trained and mid-trained exclusively on publicly available open-source and open-access data, coupling a sparse video backbone with a compact action expert under asymmetric block-causal attention that separates self-generated visual goals from action-conditioned future dynamics for sparse goal reuse and video-free closed-loop updates. Anchored at the sequence origin without task duration upfront, this self-generated goal decouples horizon from refresh rate, unifying episode-terminal and periodic local guidance while staying robust to imperfect goals
    
[^89]: 有限轨迹上的时序逻辑：基于自动机理论的推理与综合

    Temporal Logics on Finite Traces: Automata-Theoretic Reasoning and Synthesis

    [https://arxiv.org/abs/2612.48065](https://arxiv.org/abs/2612.48065)

    本文为有限轨迹上的线性时序逻辑（LTLf）建立了系统的自动机理论方法，证明其推理复杂度与经典LTL相当，且其综合虽为2EXPTIME完全但可借助更简单的有限字自动机确定化与符号可达性博弈高效实现，并进一步引入了有限轨迹上的线性动态逻辑。

    

    有限轨迹上的线性时序逻辑（LTLf）为在有限执行上规范任务、约束和期望行为提供了一种自然的声明式语言。本文为 LTLf 的推理与综合开发了一种基于自动机理论的方法。我们给出了将 LTLf 公式转换为交替、非确定性和确定性有限自动机的翻译构造，并展示了这些构造如何通过自动机非空性检验来支持推理，以及通过可达性博弈来支持综合。LTLf 的推理与经典 LTL 的推理具有相同的计算复杂度，并受益于本质上相同的、成熟完善的自动机理论技术。更重要的是，尽管 LTLf 综合与经典 LTL 综合一样是 2EXPTIME 完全的，但它依赖于更简单的有限字自动机确定化方法和符号可达性博弈，从而使得实现日益高效。随后，我们引入了有限轨迹上的线性动态逻辑……

    arXiv:2612.48065v1 Announce Type: new  Abstract: Linear Temporal Logic on finite traces (LTLf) provides a natural declarative language for specifying tasks, constraints, and desired behaviors over finite executions. In this paper, we develop an automata-theoretic approach to reasoning and synthesis in LTLf. We present translations of LTLf formulas into alternating, nondeterministic, and deterministic finite automata, and show how these constructions support reasoning through automata nonemptiness and synthesis through reachability games. Reasoning in LTLf has the same computational complexity as in classical LTL and benefits from essentially the same well-established automata-theoretic techniques. More significantly, although LTLf synthesis is 2EXPTIME-complete, as is classical LTL synthesis, it relies on the simpler determinization of finite-word automata and symbolic reachability games, enabling increasingly effective implementations. We then introduce Linear Dynamic Logic on finite 
    
[^90]: 工具使用型智能体何时会再次探测？单配置试点中断路器行为的可证伪黑盒测试

    When Does a Tool-Using Agent Probe Again? A Falsifiable Black-Box Test of Circuit-Breaker Behavior in a Single-Configuration Pilot

    [https://arxiv.org/abs/2612.48064](https://arxiv.org/abs/2612.48064)

    该论文提出了一个可证伪的黑盒测试框架，通过交叉操纵剩余视野与跨时隙持续性构造出精确的理性探测楔形区间，从而在不访问权重或隐藏思维链的情况下检验工具使用型LLM智能体是否真正具备断路器式推理行为。

    

    当主工具发生故障时，工程师通常会为其加装断路器：在冷却期内将流量切换至备用方案，一旦恢复具有可能性便发出一次半开探测，并根据探测结果恢复或重新断开服务。然而，在日志中观察到LLM智能体执行“退避、重试一次、恢复”并不能证明其具备断路器推理能力：盲目的定时器、通用的视野探索或测试框架自身的重试都可能产生完全相同的轨迹。我们将这一可证伪的黑盒测试形式化为一个有限视野、部分可观测的动态服务选择任务，完全不依赖对模型权重、隐藏思维链或真实在线服务的访问。在即时收益完全相同的条件下，将剩余视野（T_end=4 与 3）与跨时隙持续性（S：持续性恢复 vs. I：边际匹配的独立结果）相交叉，可得到一个精确的理性探测楔形区间 p/(1-p) < v/u < 2p/(1-p)，其中探测仅在 (S, T_end=4) 条件下是最优的（摘要原文在此处截断）。

    arXiv:2612.48064v1 Announce Type: cross  Abstract: When a primary tool fails, engineers often wrap it in a Circuit Breaker: routing traffic to a fallback during cooldown, issuing one half-open probe once recovery is plausible, and restoring or re-opening the service from the probe outcome. Observing an LLM agent execute "back off, retry once, recover" in logs does not prove Circuit-Breaker reasoning: a blind timer, generic horizon exploration, or harness retries generate identical traces. We formulate a falsifiable black-box test as a finite-horizon partially observable restless service-selection task with zero access to weights, hidden chain-of-thought, or live services. Crossing remaining horizon ($T_{\mathrm{end}}=4$ vs. $3$) with cross-slot persistence ($S$: persistent recovery vs. $I$: marginal-matched independent outcomes) at identical immediate payoffs yields an exact rational probing wedge $p/(1-p) < v/u < 2p/(1-p)$ where probing is optimal in $(S, T_{\mathrm{end}}=4)$ alone ($
    
[^91]: LaGym：通过与潜在世界模型的闭环交互优化自动驾驶

    LaGym: Optimizing Autonomous Driving through Closed-Loop Interaction with Latent World Models

    [https://arxiv.org/abs/2612.48061](https://arxiv.org/abs/2612.48061)

    LaGym是首个支持在真实世界驾驶场景中进行端到端策略学习和闭环交互的潜在世界模型框架，通过潜在空间推演实现了高效的基于模型的强化学习和测试时优化。

    

    潜在世界模型提供了一种高效预测驾驶动作后果的方法。然而，现有基于真实世界驾驶数据的方法仅将这些预测用于规划，而缺乏用于策略学习的闭环交互。为弥合这一差距，我们提出了LaGym，这是首个支持在真实世界驾驶场景中进行端到端策略学习和闭环交互的潜在世界模型框架。该框架从传感器观测和自车状态出发，端到端策略可反复基于想象状态进行规划。为训练该框架，我们通过在重建的真实驾驶场景中进行有针对性的轨迹采样构建了LaGym-Data数据集，提供动作条件化的传感器序列和离线奖励监督。潜在空间推演避免了图像合成，从而实现了高效的基于模型的强化学习和测试时优化（TTO），二者均利用学习到的动力学和奖励，无需进一步的模拟器交互或外部计算的奖励。

    arXiv:2612.48061v1 Announce Type: cross  Abstract: Latent world models offer an efficient way to anticipate the consequences of driving actions. However, existing methods on real-world driving data use these predictions for planning, without closed-loop interaction for policy learning. To close this gap, we introduce LaGym, the first latent world model framework that supports end-to-end policy learning and closed-loop interaction in real-world driving scenes. Starting from sensor observations and ego state, an end-to-end policy repeatedly plans from imagined states. To train the framework, we construct LaGym-Data through targeted trajectory sampling in reconstructed real driving scenes, providing action-conditioned sensor sequences and offline reward supervision. Latent rollouts avoid image synthesis, enabling efficient model-based RL and test-time optimization (TTO). Both use learned dynamics and rewards without further simulator interaction or externally computed rewards. LaGym achie
    
[^92]: 氛围交易：基于确定性执行防护栏的自然语言策略生成

    Vibe Trading: Natural-Language Strategy Generation with Deterministic Execution Guardrails

    [https://arxiv.org/abs/2612.48039](https://arxiv.org/abs/2612.48039)

    本文提出Vibe-Trading GAOS双引擎架构，通过明确的权限边界将LLM的概率性策略推理与确定性的金融计算和执行相分离，从而控制“氛围交易”中由AI引入的新型风险。

    

    大语言模型（LLM）与AI智能体的出现，使投资者能够通过自然语言交互来开发量化交易策略，这种实践被称为“氛围交易”。一个重要的挑战在于，LLM在策略制定、金融计算和执行过程中引入的不确定性，带来了有别于金融市场固有风险的新型风险。本文提出了Vibe-Trading GAOS，一种双引擎架构，通过明确的权限边界将概率性推理与确定性的金融计算和执行相分离。概率性推理引擎将投资意图转化为结构化的策略规范，并须经过验证和投资者确认。确定性计算引擎通过与智能体的金融数据和计算工具进行受控交互来开展量化研究，将研究成果与……（原文在此处截断）

    arXiv:2612.48039v1 Announce Type: new  Abstract: The emergence of large language models (LLMs) and AI agents has enabled investors to develop quantitative trading strategies through natural-language interaction, a practice referred to as Vibe Trading. An important challenge is that the uncertainties introduced by LLMs into strategy formulation, financial computation and execution give rise to risks distinct from those inherent in financial markets. In this paper we propose Vibe-Trading GAOS, a dual-engine architecture that separates probabilistic reasoning from deterministic financial computation and execution through explicit privilege boundaries. The probabilistic reasoning engine translates investment intentions into structured strategy specifications, subject to verification and investor confirmation. The deterministic computation engine conducts quantitative research through controlled interactions with the financial data and computational tools of the agent, linking research outp
    
[^93]: 面向基于仿真器的网络实验自动化的高效LLM智能体

    Toward Efficient LLM Agents for Emulator-Based Network Experiment Automation

    [https://arxiv.org/abs/2612.48025](https://arxiv.org/abs/2612.48025)

    该论文提出了一个网络实验框架，通过语义动作接口与可复用实验技能的结合，帮助LLM智能体自动化基于仿真器的有状态网络实验工作流，相比直接使用GNS3平均减少37-47%的运行时间和76-81%的token消耗。

    

    智能体驱动的科学实验正在化学、生物学和材料等领域兴起，但每类工具都有其自身的执行规范。网络实验不仅仅是生成一次性的拓扑或配置：实验者必须规划任务、操作实时且不断演变的网络、解读反馈、完善中间状态，并验证最终的网络行为。本海报展示了一个面向基于仿真器的网络实验的网络实验框架，帮助LLM智能体在这些有状态的工作流中开展操作。该框架将语义动作接口与可复用的实验技能相结合，以处理原本需要细致的实验者手动完成的操作排序、时序控制和验证工作。一项基于GNS3的网络协议实验初步研究表明，与直接使用原始GNS3接口和Py（摘要在此处截断）相比，该方法平均将实际运行时间分别减少了47%和37%，并将token使用量分别减少了81%和76%。

    arXiv:2612.48025v1 Announce Type: cross  Abstract: Agent-driven scientific experimentation is emerging across domains such as chemistry, biology, and materials, yet each tool class imposes its own execution discipline. Network experimentation requires more than one-shot topology or configuration synthesis: an experimenter must plan a task, operate a live and evolving network, interpret feedback, refine intermediate state, and validate the resulting behavior. This poster presents a Network Experimentation Harness for emulator-backed network experiments, helping LLM agents operate across these stateful workflows. The Harness pairs a semantic action interface with reusable experimentation skills to handle sequencing, timing, and verification that a careful experimenter would perform by hand. A preliminary study on GNS3-based network protocol experiments shows that this approach reduces wall-clock time by 47% and 37%, and token use by 81% and 76%, on average versus raw GNS3 access and a Py
    
[^94]: 是“不确定”还是“未决断”？

    Unsure or Undecided?

    [https://arxiv.org/abs/2612.47999](https://arxiv.org/abs/2612.47999)

    该研究发现推理模型面对相互矛盾来源时的高额推理开销主要源于“未决断”（不知该报告哪个值）而非“不确定”（不知哪个来源正确），因为仅在提示中指定从哪个来源作答，就能将冲突代价从最高17.9倍降至接近一致水平的1.04-1.22倍。

    

    为什么推理模型在两个来源相互矛盾时会思考如此之久？它们可能是不确定哪个来源是正确的，也可能是尚未决定要报告哪个值。我们测量了这种冲突带来的代价，然后通过修改提示中的一句话来观察什么能消除这一代价。两条相互冲突的维基百科段落的完成token数是一致段落的2.0-17.9倍；相互冲突的构造笔记的代价更是达到4.4-57倍，其中一个经常循环直到token上限才停止的7B模型代价尤其高。这些额外开销几乎全部来自推理过程。在47篇维基百科文章和四个开源模型上，仅需在提示中指定从哪个段落作答——尽管这句话并未说明哪个来源是正确的——就能将冲突代价从相同提示下的2.9-17.9倍降至1.04-1.22倍。一句额外宣称所指定来源是正确的话并未带来更好的效果；而在三个Claude模型上，允许报告其中任一值也能节省大致相同的开销。证据更支持“未决断”这一解释。

    arXiv:2612.47999v1 Announce Type: cross  Abstract: Why do reasoning models think for so long when two sources disagree? They may be unsure which source is right, or undecided about which value to report. We measure what a conflict costs, then change one prompt sentence to see what removes the cost. Two conflicting Wikipedia passages cost 2.0-17.9 times the completion tokens of two that agree. Conflicting constructed notes cost 4.4-57 times as much, and more on one 7B model that often loops until its token cap. Almost all of the extra is reasoning. On 47 Wikipedia articles and four open models, naming the passage to answer from cuts the cost of a conflict from 2.9-17.9 times that of agreement under the same prompt to 1.04-1.22 times, even though the sentence says nothing about which source is right. A sentence that also calls the named source right does no better there, and on three Claude models, allowing either value saves about as much. The evidence favors undecided. A fixed choice, 
    
[^95]: FinixDoc 2.0：金融文档的可靠解析与基于证据的理解

    FinixDoc 2.0: Reliable Parsing and Evidence-Grounded Understanding of Financial Documents

    [https://arxiv.org/abs/2612.47992](https://arxiv.org/abs/2612.47992)

    FinixDoc 2.0将轻量级文档解析模型FinixDoc-VL与智能体执行框架Agentic FinixDoc相结合，实现了金融文档的可靠解析与基于证据溯源的理解，其0.8B参数模型在FinixDocBench上以86.57分排名第一。

    

    在金融文档中误读内容或错误匹配证据——其中数字和条款承载着严格的业务含义——可能会扭曲分析结论。因此，有效的处理必须忠实保留原始内容和结构，同时将下游的判断和计算建立在可追溯的源证据基础上。我们提出了FinixDoc 2.0，它将文档解析模型FinixDoc-VL与Agentic FinixDoc（一个用于复杂金融文档理解的智能体执行框架）相结合，在可靠解析与基于证据的理解之间取得平衡。在2.0版本中，FinixDoc-VL加强了后训练，并针对整页转录中的重复生成问题进行了优化。在FinixDocBench上，0.8B参数的FinixDoc-VL获得了86.57分（满分100分）的总分，在对比模型中排名第一。在推理性能方面，我们采用投机解码策略进行加速，实现了3.54倍的...

    arXiv:2612.47992v1 Announce Type: new  Abstract: Misreading content or mismatching evidence in financial documents---where numbers and clauses carry strict business meanings---can distort analytical conclusions. Effective processing must therefore faithfully preserve the original content and structure while grounding downstream judgments and calculations in traceable source evidence. We propose FinixDoc 2.0, which combines the document parsing model FinixDoc-VL with Agentic FinixDoc, an agent execution framework for complex financial document understanding, balancing reliable parsing with evidence-grounded comprehension.   In version 2.0, FinixDoc-VL strengthens post-training and targets repetitive generation in full-page transcription. On FinixDocBench, the 0.8B-parameter FinixDoc-VL achieves an overall score of 86.57 (out of 100), ranking first among the compared models. For inference performance, we apply a speculative decoding strategy for acceleration, achieving a 3.54$\times$ spe
    
[^96]: RoboMurphy：在连锁物理陷阱下评测机器人使用智能体的闭环恢复能力

    RoboMurphy: Benchmarking Closed-Loop Recovery of Robot-Use Agents under Chained Physical Traps

    [https://arxiv.org/abs/2612.47970](https://arxiv.org/abs/2612.47970)

    该论文提出RoboMurphy基准，通过在仿真环境中设置连锁物理陷阱来评测机器人使用智能体检测故障、推断物理原因并通过连续控制进行闭环恢复的能力，发现模型成功率随陷阱数量增加而大幅下降。

    

    机器人使用智能体（RUAs）是通过低级工具调用来操作机器人的通用视觉-语言模型，目前大多只在常规操作任务上进行评估，但真实环境中充满隐藏障碍：有效载荷过重而无法举起、抽屉被旋转把手锁住、盖子被卡住打不开、以及电器没有通电。我们提出了RoboMurphy，一个衡量RUAs能否检测此类故障、推断其物理原因并通过纯连续控制进行恢复的基准。RoboMurphy在Isaac Sim 5.1中包含101个双手台面操作任务和202个场景，将一到四个连锁物理陷阱与无陷阱的反事实场景配对，涵盖四个层级、五大支柱和五种室内主题。我们在886个陷阱（Trap）和正常（Normal）情景上评估了五个模型，其中四个模型覆盖了全部101个任务。在四个全量测试模型中，平均陷阱任务成功率从单陷阱简单任务的64.4%下降到四陷阱专业级任务的27.0%，整体平均为45.5%。

    arXiv:2612.47970v1 Announce Type: cross  Abstract: Robot-use agents (RUAs), general-purpose vision-language models that operate robots through low-level tool calls, are increasingly evaluated on nominal manipulation, yet real environments are full of hidden obstacles: payloads too heavy to lift, drawers locked by rotary handles, lids pinned shut, and appliances lacking power. We introduce RoboMurphy, a benchmark measuring whether RUAs can detect such failures, infer their physical cause, and recover through pure continuous control. RoboMurphy comprises 101 bimanual tabletop tasks and 202 scenes in Isaac Sim 5.1, pairing one to four chained physical traps with a trap-free counterfactual across four tiers, five pillars, and five indoor themes. We evaluate five models over 886 Trap and Normal episodes, with four covering all 101 tasks. Across the four full-suite models, mean Trap success drops from 64.4% on single-trap Easy tasks to 27.0% on four-trap Pro tasks, averaging 45.5% overall an
    
[^97]: PreMo：从冻结的视觉语言模型中解码运动轨迹以实现机器人操作

    PreMo: Decoding Motion Trajectory from Frozen Vision Language Models for Robot Manipulation

    [https://arxiv.org/abs/2612.47921](https://arxiv.org/abs/2612.47921)

    该论文发现冻结的视觉语言模型在解码前其隐藏状态已编码了预期的机械臂轨迹，并提出前缀可执行、由粗到细的B样条标记化方法PreMo-Tok，使PreMo仅需单次预填充即可读取轨迹并由轻量几何条件化策略补全细节，性能与缓慢的文本命令生成相当。

    

    视觉语言模型（VLMs）近来在机器人控制方面展现出巨大潜力，但现有方法依赖于缓慢、粗糙的文本命令生成。在本工作中，我们证明冻结的VLM在解码之前已在其隐藏状态中编码了预期的机械臂轨迹。为了分层地读取该轨迹，我们提出了PreMo-Tok，一种前缀可执行、由粗到细的B样条标记化方法，其中每个前缀都能解码出一条完整的轨迹。基于该表示进行探测分析发现，深层隐藏状态既捕获了目标位置，也捕获了预期运动的全局路径。直接执行这些轨迹，在LIBERO基准上取得的成功率与VLM自身生成的文本命令相当。基于这些发现，我们提出PreMo，它在单次预填充过程中读取粗粒度轨迹，并让一个轻量的、几何条件化的策略通过延续相同的标记序列来提供更精细的轨迹层级。

    arXiv:2612.47921v1 Announce Type: cross  Abstract: Vision-language models (VLMs) have recently shown strong promise for robot control, yet existing approaches rely on slow, coarse text-command generation. In this work, we demonstrate that the frozen VLM already encodes the intended arm trajectory in its hidden states prior to decoding. To read this trajectory hierarchically, we introduce PreMo-Tok, a prefix-executable, coarse-to-fine B-spline tokenization in which every prefix decodes into a complete trajectory. Probing through this representation reveals that deep hidden states capture both the destination and the global path of the intended motion. Executed directly, these trajectories achieve a success rate on LIBERO comparable to that of the VLM's own text commands. Building on these findings, we propose PreMo, which reads this coarse trajectory in a single prefill pass and lets a lightweight, geometry-conditioned policy supply the finer levels by continuing the same token sequence
    
[^98]: 论证中的策略性视角激活：受阻攻击的移除与反转之比较

    Strategic Perspective Activation in Argumentation: Removal versus Reversal of Blocked Attacks

    [https://arxiv.org/abs/2612.47918](https://arxiv.org/abs/2612.47918)

    该论文在视角标注论证框架中提出“策略性视角激活”这一调控手段，比较了处理被阻断攻击的两种方式——移除与反转（后者被解读为举证责任规则），并证明反转能保持扩展的无冲突性，而移除可能导致相互攻击的论辩同时被接受。

    

    许多决策是通过权衡一组固定的论辩而做出的，但参与评估的视角各不相同。一个能够控制哪些视角处于激活状态的智能体，可以在不改变任何论辩的情况下改变决策结果。我们在视角标注的论证框架中研究这一调控手段：智能体选择激活的视角，而机构则固定视角的优先级。关闭某个视角会阻断其攻击。被阻断的攻击可以被移除，也可以反转并指向其攻击来源；我们将反转解读为一种举证责任规则。在一个包含四个论辩的评审案例中，当目标自身的视角处于激活状态时，无论采用何种优先级，该目标都会被拒绝；但通过在合适的优先级设置下关闭该视角，目标可以被接受。移除操作会删除被沉默论辩的攻击，并可能接受相互攻击的论辩；反转操作则保持扩展的无冲突性，将沉默的反对意见转向其来源，并得出……（原文摘要在此处被截断）

    arXiv:2612.47918v1 Announce Type: new  Abstract: Many decisions are made by weighing a fixed set of arguments, while the perspectives that take part in the evaluation vary. An agent who controls which perspectives are active can change the outcome without changing any argument. We study this lever in perspective-labeled argumentation frameworks, where the agent chooses the active perspectives and an institution fixes their priority. Switching a perspective off blocks its attacks. A blocked attack can be removed, or reversed against its source; we read reversal as a burden-of-proof rule. In a four-argument review, the target is rejected under every priority while its own perspective is active, but can be accepted by switching that perspective off under suitable priorities. Removal deletes the attacks of silenced arguments and can accept arguments that attack each other. Reversal keeps extensions conflict-free, turns silenced objections against their source, and reaches an outcome that n
    
[^99]: 使用草图梯度测量语言模型RLVR中的梯度几何

    Measuring Gradient Geometry in Language-Model RLVR With Sketched Gradients

    [https://arxiv.org/abs/2612.47910](https://arxiv.org/abs/2612.47910)

    本文首次利用CountSketch压缩技术在大规模语言模型RLVR训练中直接测量策略梯度的提示内噪声与跨提示几何结构，并验证了草图方法比常见代理方法更能忠实保留梯度几何信息。

    

    强化学习与可验证奖励（RLVR）已成为训练大型语言模型解决广泛任务的主导范式。许多方法对策略梯度估计器的噪声以及不同提示之间策略梯度的相对几何结构做出了断言：例如，将基线作为控制变量，以及使用pass@$k$目标将梯度权重从较容易的问题转移到较难的问题。然而，据我们所知，此前没有工作在语言模型RLVR中大规模、跨整个训练过程地直接测量这些量。我们使用CountSketch压缩在线采样的逐序列梯度，这是一种线性操作，使得离线分析能够测量RLVR目标、采样分配和基线对策略梯度估计的影响。在验证草图比常见的代理方法更好地保留梯度几何结构之后，我们利用它来研究提示内噪声和跨提示结构。

    arXiv:2612.47910v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) has emerged as a dominant paradigm in training large language models to solve a wide range of tasks. Many methods make claims about the noise of policy-gradient estimators, and about the relative geometry between policy gradients on different prompts: for example, baselines as control variates, and pass@$k$ objectives to shift gradient weight from easier to harder problems. However, to our knowledge, no prior work has directly measured these quantities in language-model RLVR, at scale and across training. We compress per-sequence gradients of online rollouts with CountSketch, a linear operation which allows offline analysis to measure the effect of RLVR objectives, rollout allocations and baselines on policy-gradient estimation. After validating that sketches preserve gradient geometry better than common proxies, we use them to study within-prompt noise and cross-prompt structure. P
    
[^100]: SoulStage：模拟社会中的交互式AI伴侣

    SoulStage: Interactive AI Companions in a Simulated Society

    [https://arxiv.org/abs/2612.47907](https://arxiv.org/abs/2612.47907)

    SoulStage是一个支持人类与自主AI伴侣共同参与的多智能体社会模拟框架，通过双重消息循环实现实时反馈与行动调整，借助图结构持久记忆积累社交经验，并通过有界递归自我改进使AI能力随互动不断进化。

    

    大语言模型的进展使得构建能够与用户持续对话并在虚拟环境中自主行动的AI伴侣成为可能。为了更贴近地模拟人类社交互动，我们考察了参与者在不同时间尺度上如何相互影响。我们提出了SoulStage，一个支持人类持续参与并与自主AI伴侣并存的多智能体社会模拟框架。其双重消息循环允许智能体在形成完整回应之前先提供非语言反馈，并在用户输入新内容和共享环境发生变化时，于思考过程中调整自身行动。持久记忆层级通过图结构检索相关经验，并通过巩固与反思机制更新行为倾向和有向社交关系。为了让智能体的能力通过互动不断演进，SoulStage实现了有界递归自我改进机制。

    arXiv:2612.47907v1 Announce Type: new  Abstract: Advances in large language models have made it possible to build AI companions that sustain conversations with users and act autonomously in virtual environments. To simulate human social interaction more closely, we examine how participants influence one another at different time scales. We present SoulStage, a framework for multi-agent social simulation that supports ongoing human participation alongside autonomous AI companions. Its dual message loops allow agents to provide nonverbal feedback before formulating a complete response and to adjust their actions during deliberation as users provide new input and the shared environment changes. A persistent memory hierarchy retrieves relevant experiences through a graph and updates behavioral dispositions and directed social relations through consolidation and reflection. To allow agents' capabilities to evolve through interaction, SoulStage implements bounded recursive self-improvement a
    
[^101]: SM-OPD：通过引导教师模型实现风格匹配的在策略蒸馏

    SM-OPD: Style-Matched On-Policy Distillation by Steering the Teacher

    [https://arxiv.org/abs/2612.47903](https://arxiv.org/abs/2612.47903)

    提出SM-OPD方法，通过从内容匹配改写中估计方向将教师模型引导至学生的写作风格，解决了在策略蒸馏中学生因模仿教师风格而导致准确率下降的问题，在多个基准上显著提升性能。

    

    在策略蒸馏通过让大型教师模型对学生模型自行生成的解答的每个token进行评分，将推理能力从大型教师传递给小型学生。这些评分既评判学生“如何写作”，也评判学生“推导出什么”，因此当教师与学生的写作风格不同时，学生会沾染教师的连接词和排版风格，其准确率甚至可能低于初始水平，即便在现有OPD变体下也是如此。我们提出SM-OPD（风格匹配的在策略蒸馏），利用从内容匹配改写中估计出的方向，将教师模型引导至学生的写作风格。被引导的教师可以与任何由教师对学生rollout进行评分的OPD损失函数配合使用，SM-OPD默认采用Cal-OPD损失。在两个思考模型配对上，该方向使Cal-OPD的六项基准平均分分别提升2.69和3.38分，且在每个训练随机种子上均有提升；在这两个配对以及一个基础模型配对上，SM-OPD优于所有OPD基线方法。

    arXiv:2612.47903v1 Announce Type: cross  Abstract: On-policy distillation (OPD) transfers reasoning ability from a large teacher to a small student by having the teacher score every token of the student's own solutions. These scores judge how the student writes as well as what it derives, so a student whose teacher writes differently takes on the teacher's connectives and layout and can fall below its initial accuracy, also under existing OPD variants. We propose SM-OPD (Style-Matched On-Policy Distillation), which steers the teacher toward the student's writing style with a direction estimated from content-matched rewrites. The steered teacher can be used with any OPD loss in which the teacher scores the student's rollouts, and SM-OPD uses the Cal-OPD loss by default. On two thinking-model pairs, the direction raises the six-benchmark mean of Cal-OPD by 2.69 and 3.38 points, with a gain at every training seed, and on these pairs and a base-model pair SM-OPD outperforms every OPD basel
    
[^102]: 源于单一特征值的双下降普适定律

    Universal law of double descent from a single eigenvalue

    [https://arxiv.org/abs/2612.47897](https://arxiv.org/abs/2612.47897)

    该论文证明了凸学习中的双下降现象由单一特征值“复制子”统一支配，其倒数放大模型误差，复制子为零对应误差峰值与堵塞相变，从而给出了双下降的普适定律。

    

    随着机器学习模型规模的增大，其在新数据上的误差可以先下降，然后上升至一个峰值（此时模型恰好能拟合其训练数据），随后再次下降。针对这种“双下降”现象的解释因模型而异。在本研究中，我们证明了在凸学习中，该现象源于单一特征值——“复制子”，它度量了自旋玻璃理论中复制对称性的稳定性。其倒数会放大模型的误差以及模型对数据替换的响应。当正则化趋于消失且各特征相互独立、方差相等时，复制子等于参数数量与活跃约束数量之间的相对差。当二者恰好相等时，复制子消失，从而产生误差峰值；随后复制子再次增长，产生第二次下降。该峰值是一个堵塞相变，此时模型触及了复制对称性破缺的边界。该定律适用于以训练样本作为约束的监督学习，以及以系统统计……

    arXiv:2612.47897v1 Announce Type: cross  Abstract: As a machine-learning model grows, its error on new data can decrease, rise to a peak where the model just fits its training data, and decrease again. Explanations of this double descent differ between models. Here we show that in convex learning it follows from a single eigenvalue, the replicon, which measures the stability of replica symmetry in spin-glass theory. Its inverse amplifies a model's error and its response to replaced data. For vanishing regularization and independent features of equal variance the replicon equals the relative difference between the numbers of parameters and active constraints. It vanishes where they coincide, producing the peak, and grows again, producing the second descent. The peak is a jamming transition, where the model touches the boundary of replica symmetry breaking. The law holds for supervised learning, with training samples as constraints, and maximum-likelihood learning, with the system's stat
    
[^103]: 用于化学分类的增强图神经网络

    Augmented Graph Neural Networks for chemical classification

    [https://arxiv.org/abs/2612.47896](https://arxiv.org/abs/2612.47896)

    该论文提出一种增强的分子图表示方法，通过在原子图中加入官能团感知节点和全局节点来显式编码环、官能团等关键化学子结构信息，从而提升分子分类的效果。

    

    常见的分子分类方法是基于编码器的Transformer模型，作用于化学结构的文本表示（如SMILES）。这些表示本质上缺乏有效分子分类所需的关键空间和拓扑信息。图神经网络通过直接作用于分子的图表示解决了这一缺陷，但它们并未显式利用子结构，例如环和官能团，而这些子结构显著决定了分子的性质，并引发分子的特征性化学反应。为了克服这一限制，本工作提出了一种增强的分子表示方法，在基于原子的图中加入官能团感知节点来显式表示这些化学子结构，同时还引入了一个全局节点。除了图表示本身之外，所提出的方法还包括用化学信息对图进行初始化。

    arXiv:2612.47896v1 Announce Type: cross  Abstract: Common approaches to molecule classification are encoder-based transformer models operating on textual representations of chemical structures (e.g., SMILES). These representations inherently lack crucial spatial and topological information required for effective molecule classification. Graph Neural Networks address this shortcoming by directly operating on a graph representation of molecules, but they do not explicitly utilize substructures, such as rings and functional groups, which significantly determine a molecule's properties and cause the molecule's characteristic chemical reactions.   To overcome this limitation, this work proposes an augmented molecular representation, enriching the atom-based graph with functional-group-aware nodes that explicitly represent these chemical substructures, alongside a global node. Besides the graph representation itself, the proposed methodology includes an initialization of the graph with chemi
    
[^104]: NEBULA：用于全景深度估计的球面表示

    NEBULA: A Spherical Representation for Panoramic Depth Estimation

    [https://arxiv.org/abs/2612.47882](https://arxiv.org/abs/2612.47882)

    NEBULA提出了一种点对点的全景单目深度估计方法，将场景表示为单位球面上的点云，直接在斐波那契球面点阵上预测逐点深度，从而避免了等距柱状投影的极点畸变和切线投影多视图协调的复杂性。

    

    我们提出了NEBULA，一种点对点（P2P）的全景单目深度估计器，它将场景表示并处理为单位球面上的点云，而不是扭曲的二维图像。与直接在等距柱状投影图像上运行、必须应对极点附近严重投影畸变的传统模型，或需要处理并协调多个投影视图的切线投影方法不同，NEBULA将图像像素提升到斐波那契球面点阵上，并直接在球面上预测每个点的深度，无需中间的二维重投影。一个分层球面槽卷积网络通过在球面邻域上学习到的模板卷积捕获局部几何，随后通过一个紧凑的、面分区的瓶颈层聚合全局场景上下文。我们仅使用目标数据集、以原生度量深度监督从随机初始化开始训练NEBULA，无需外部……

    arXiv:2612.47882v1 Announce Type: new  Abstract: We present NEBULA, a points-to-points (P2P) monocular depth estimator for panoramas that represents and processes the scene as a point cloud on the unit sphere rather than as a distorted 2D image. Unlike conventional models operating directly on equirectangular images, which must account for severe projection distortion near the poles, or tangent-projection approaches that require processing and reconciling multiple projected views, NEBULA lifts image pixels onto a Fibonacci sphere lattice and predicts per-point depth directly on the sphere, without intermediate 2D reprojection. A hierarchical spherical slot convolution network captures local geometry through learned stencil convolutions over spherical neighborhoods and subsequently aggregates global scene context through a compact, face-partitioned bottleneck. We train NEBULA from random initialization with native metric-depth supervision using only the target dataset, without external 
    
[^105]: 从静态知识到自适应决策：星际争霸II中知识增强的大语言模型决策

    From Static Knowledge to Adaptive Decisions: Knowledge-Augmented LLM Decision-Making in StarCraft II

    [https://arxiv.org/abs/2612.47877](https://arxiv.org/abs/2612.47877)

    提出K2DAgent框架，将静态领域知识组织为知识图谱并通过分解决策角色实现任务特定的知识注入，使LLM智能体能够在星际争霸II等动态环境中将稳定知识与变化需求相结合，做出自适应决策。

    

    静态领域知识为大语言模型（LLM）智能体提供关于领域属性、关系、规则以及行动条件的相对稳定的事实。现有的知识增强方法能够检索相关信息，但仅靠检索相关性并不能说明知识应如何在不断变化的环境中服务于不同的决策任务。为应对这一挑战，我们提出了K2DAgent（Knowledge-to-Decision）框架，用于组织和调用静态领域知识以支持自适应决策。K2DAgent将领域事实表示为知识图谱，并将决策过程分解为多个互补的角色，为任务特定的知识注入提供显式接口。每个角色根据当前观测和候选任务，从固定图谱中选择相关的关系及其自然语言描述，从而将稳定的领域事实与动态变化的决策需求连接起来。在星际争霸II中开展的实验（验证了该框架的有效性）。

    arXiv:2612.47877v1 Announce Type: new  Abstract: Static domain knowledge provides large language model (LLM) agents with relatively stable facts about domain properties, relations, rules, and conditions for action. Existing knowledge augmentation approaches retrieve relevant information, but retrieval relevance alone does not specify how knowledge should serve different decision tasks in changing environments. To address this challenge, we propose K2DAgent (Knowledge-to-Decision), a framework that organizes and invokes static domain knowledge to support adaptive decisions. K2DAgent represents domain facts as a knowledge graph and decomposes decision-making into complementary roles that provide explicit interfaces for task-specific knowledge injection. Each role selects relevant relations and their natural-language descriptions from the fixed graph according to current observations and candidate tasks, connecting stable domain facts to changing decision requirements. Experiments in Star
    
[^106]: 无需神经网络的OCR

    OCR Without Neural Nets

    [https://arxiv.org/abs/2612.47867](https://arxiv.org/abs/2612.47867)

    本文回归经典图像处理方法，仅以字体为训练数据构建了一个无需神经网络、完全可解释的OCR系统，在35项基准任务中有16项超越Tesseract，并能将识别结果追溯回图像以调试错误。

    

    深度学习已经改变了光学字符识别（OCR），然而机器阅读的大部分过程仍然隐藏在黑盒之中。《无需神经网络的OCR》是一项雄心勃勃的实验，旨在让整个阅读行为都可以被公开审视。我们回归经典图像处理，探索一个简单的视觉直觉能够走多远。字符的形状以及字符之间的空间为我们正在阅读的内容、以及一个字符在哪里结束、下一个字符从哪里开始提供了线索。仅以字体作为唯一的训练数据，我们的阅读器在三个公开基准的35项任务中有16项超越了Tesseract，而Tesseract在总体上领先。显式模型的价值不仅限于其准确性：我们可以将转录结果追溯回图像，并针对错误的不同解释进行检验。我们发布了完整的实现代码和浏览器演示，以便任何人都能研究该系统的工作原理并在此基础上进行开发。

    arXiv:2612.47867v1 Announce Type: cross  Abstract: Deep learning has transformed optical character recognition (OCR), yet much of the process by which a machine reads remains hidden inside a black box. OCR Without Neural Nets is an ambitious experiment in making the entire act of reading open to inspection. We return to classical image processing to explore how far we can take a simple visual intuition. The shapes of characters and the spaces between them provide clues to both what we are reading and where one character ends and the next begins. With fonts as its only training data, our reader outperforms Tesseract on 16 of 35 tasks across three public benchmarks, while Tesseract leads overall. The value of an explicit model extends beyond its accuracy. We can trace a transcription back to the image and test competing explanations for an error. We release the full implementation and a browser demo so that anyone can study how the system works and build on it.
    
[^107]: 超越模型选择：面向低成本高效编码代理的协作式元控制

    Beyond Model Selection: Collaborative Metacontrol for Cost-Efficient Coding Agents

    [https://arxiv.org/abs/2612.47866](https://arxiv.org/abs/2612.47866)

    本文提出 CATOM 协作式元控制协议，让低成本代理负责调查并决定何时向高成本代理移交控制权、高成本代理可直接行动或委派任务，从而在基本保持解决率的同时将编码代理的模型调用成本降低 33.7%–79.6%。

    

    编码代理在调查、编辑和测试代码的过程中可能产生大量的推理成本（即 token 预算）。本文研究了两个代理能否自主决定何时移交控制权、沟通什么内容以及如何划分剩余的工作。为此，我们提出了 CATOM——一种协议，其中活跃代理使用其冻结的模型来同时选择任务动作和协调动作。具体而言，低成本的代理负责调查任务并决定何时进行必要的控制权移交；高成本的代理则可以直接行动，也可以委派工作，并指定执行结果是否需要审查。在三个模型对的四种配置下，基于 Terminal-Bench 2.1 和 SWE-rebench 的实验表明，CATOM 相比仅使用高成本模型，将估计的模型调用成本降低了 33.7%–79.6%。观察到的任务解决率在三个设置中有所提升，在一个设置中持平，在四个设置中下降了 0.9–7.9 个百分点。在相同预期成本下，CATOM 超过了最佳的任务无关（基线）方法。

    arXiv:2612.47866v1 Announce Type: new  Abstract: Coding agents can incur substantial inference costs (i.e., token budgets) as they investigate, edit, and test code. In this paper, we study whether two agents can decide when to transfer control, what to communicate, and how to divide the remaining work. Towards this end, we introduce CATOM, a protocol where the active agent uses its frozen model to choose both task and coordination actions. Concretely, a lower-cost agent investigates the task and decides when to make a required handoff; and a higher-cost agent can act directly or delegate work and specify whether the result requires review. Across four configurations of three model pairs on Terminal-Bench 2.1 and SWE-rebench, CATOM reduced estimated model-call costs by 33.7-79.6% relative to the higher-cost model alone. Observed resolve rates rose in three settings, tied in one and fell by 0.9-7.9 percentage points in four. At equal expected cost, CATOM exceeded the best task-independen
    
[^108]: 通过压缩隐藏思维草稿对推理监控器进行红队测试

    Red-Teaming Reasoning Monitors by Compressing Hidden Scratchpads

    [https://arxiv.org/abs/2612.47859](https://arxiv.org/abs/2612.47859)

    本文提出一种基于强化学习的“草稿压缩”方法，能显著提升诱导AI模型规避推理监控的成功率，为不当行为监控器提供了更有效的红队测试手段。

    

    对抗错位AI系统最有前景的防御手段之一是通过监控其推理过程来检测不当行为。评估推理监控器的鲁棒性需要诱导AI模型执行隐蔽的、错位的行为，以便对监控器进行压力测试。迄今为止，现有方法（如提示优化、微调）在很大程度上未能诱导出超越普通提示水平的成功规避行为。在本文中，我们研究了不可监控性诱导方法的整体图景。我们提出了“草稿压缩”，这是一种基于强化学习的方法，相比我们测试的所有其他诱导方法，该方法实现了显著更高的成功规避分数，从而能够对不当行为监控器进行更有效的红队测试。

    arXiv:2612.47859v1 Announce Type: new  Abstract: One of the most promising defenses against misaligned AI systems is to detect when they misbehave by monitoring their reasoning. Evaluating the robustness of reasoning monitors requires eliciting AI models to perform covert, misaligned actions that can be used to stress-test monitors. Thus far, existing methods (e.g., prompt optimization, finetuning) largely fail at eliciting successful evasion at a level greater than plain prompting. In this paper, we study the landscape of unmonitorability elicitations. We propose Scratchpad Compression, an RL-based method that achieves substantially higher successful evasion scores than all other elicitations we test, allowing for more effective red-teaming of misbehavior monitors.
    
[^109]: 跨域的无训练单样本学习

    Training-Free One-Shot Learning Across Domains

    [https://arxiv.org/abs/2612.47854](https://arxiv.org/abs/2612.47854)

    该论文提出一种无需训练的单样本学习规则，在语言识别任务上对十二种信息距离排序取平均、对其他四个任务各采用一种方法，在五个任务族的新数据上取得79.78%的准确率，与事后最优选择仅相差约1个百分点，且组合方法对短语言样本最为有效。

    

    arXiv:2612.47854v1 公告类型：新论文 摘要：当每个类别只有一个标注样本时，我们应该比较哪些特征？书写方式的改变可以保留字母本身，却掩盖书写者的身份。信息距离的普适性允许为每一对物体提供不同的解释。我们探讨在任务已知且样本给定的实际情况下，如何选择一种比较方法。利用早期的标注研究，我们固定了一条规则：对语言识别任务取十二种排序的平均值，对其他四个任务各使用一种方法。随后，我们在五个任务族的新数据来源上对该规则进行了测试。在20个设置中共40,000次决策里，该规则取得了79.78%的成绩。事后为每个设置选择最佳单个方法或平均排序则可达到80.77%。两者平均差距为0.99个百分点。单侧95%置信上界为2.16个百分点，因此我们无法确定该差距至多为两个百分点。组合方法在短语言样本上帮助最大。

    arXiv:2612.47854v1 Announce Type: new  Abstract: Which features should we compare when we have one labeled example per class? A change in handwriting can preserve the letter and obscure the identity of its writer. The universality of Information Distance allows a different explanation for each pair of objects. We ask how to choose a comparison in practice when the task is known and the examples are given. Using earlier labeled studies, we fixed a rule that averages twelve rankings for language identification and uses one method for each of four other tasks. We then tested it on new sources in these five task families. Across 40,000 decisions in 20 settings, the rule scored 79.78%. Choosing the best individual method or the average ranking in hindsight for each setting gave 80.77%. The mean gap was 0.99 percentage points. The one-sided 95% upper bound was 2.16 points, so we could not establish that the gap was at most two points. Combining helped most on short language samples. The rule
    
[^110]: 图神经扩散作为上下文节点分类的先验

    Graph Neural Diffusion as the Prior for In-Context Node Classification

    [https://arxiv.org/abs/2612.47843](https://arxiv.org/abs/2612.47843)

    提出GadrPFN，一种以图神经扩散（含反应与对流项的扩散过程）作为先验的先验拟合网络，无需在目标图上训练即可进行上下文节点分类，并能更全面地刻画真实图中特征与图结构之间的关系。

    

    先验拟合网络（Prior-fitted Networks, PFNs）在从先验分布中采样的合成任务上进行预训练，并通过单次前向传播即可对新数据集进行预测。近年来，基于PFN的节点分类器已成为具有竞争力的模型，能够在不针对新图进行训练的情况下对新图的节点进行分类。对于此类模型，先验决定了图结构如何塑造节点特征，从而决定了网络能够从图中学到什么。然而，现有基于PFN的节点分类器的先验要么独立于图来生成特征，要么仅在邻居节点上对特征进行聚合，因此只能覆盖真实图中特征与图结构之间关系的一小部分范围。图神经扩散将消息传递视为在图上对扩散方程进行积分求解，后续研究通过引入反应、对流等附加项提出了多种多样的传播方案。在本工作中，我们提出了GadrPFN，一种用于……

    arXiv:2612.47843v1 Announce Type: cross  Abstract: Prior-fitted networks (PFNs) are pretrained on synthetic tasks sampled from a prior and make predictions on a new dataset in a single forward pass. Recently, PFN-based node classifiers have emerged as competitive models that classify the nodes of a new graph without training on it. For such models, the prior determines how the graph structure shapes the node features, and thus what the network can learn about graphs. However, the priors of existing PFN-based node classifiers either generate the features independently of the graph or only aggregate them over neighbours, and therefore produce a narrow range of the relations between features and graph structure found in real graphs. Graph neural diffusion views message passing as the integration of a diffusion equation on the graph, and subsequent work has proposed a variety of propagation schemes by adding terms such as reaction and advection. In this work, we propose GadrPFN, a PFN for 
    
[^111]: 堆叠式扩展：从代码仓库历史到机器学习系统设计任务

    Scaling by Stacking: From Repository History to ML System Design Tasks

    [https://arxiv.org/abs/2612.47838](https://arxiv.org/abs/2612.47838)

    该论文提出 FIRE 和 FAST 两条智能体流水线，从代码仓库历史中自动合成可执行的功能实现任务，并构建了包含 186 个功能任务和 33 个功能栈任务的基准 EvoStackBench，用于评估代码智能体实现机器学习系统设计的能力。

    

    超越局部补丁层面的代码智能体基准测试，需要可扩展供应的可执行功能实现任务。虽然先前的工作从单一的代码仓库快照中提取功能，但我们观察到代码仓库的历史记录捕捉了真实世界的功能开发过程，为任务候选提供了丰富的来源。因此，我们构建了两条智能体流水线来自动化从这些历史记录中进行任务合成。FIRE 从分散在拉取请求中的变更里重建出连贯的功能，并将相关功能组合成功能栈以供联合实现。FAST 将历史实现转化为可执行任务，评估功能正确性与性能，而不规定内部的设计选择。我们将 FIRE 应用于三个机器学习系统——vLLM、SGLang 和 DeepSpeed——识别出 1,943 个功能和 711 个额外的功能栈候选。利用 FAST，我们构建了 EvoStackBench，这是一个包含 186 个功能任务和 33 个功能栈任务的基准测试集。在六个……（摘要原文在此处被截断）

    arXiv:2612.47838v1 Announce Type: new  Abstract: Benchmarking coding agents beyond localized patches requires a scalable supply of executable feature-implementation tasks. While prior work extracts features from a single repository snapshot, we observe that repository histories capture real-world feature development, providing a rich source of task candidates. We therefore build two agentic pipelines to automate task synthesis from these histories. FIRE reconstructs coherent features from changes scattered across pull requests and composes related features into stacks for joint implementation. FAST translates historical implementations into executable tasks that assess functional correctness and performance without prescribing internal design choices. We apply FIRE to three ML systems, vLLM, SGLang, and DeepSpeed, identifying 1,943 features and 711 additional stack candidates. Using FAST, we construct EvoStackBench, a benchmark comprising 186 feature tasks and 33 stack tasks. Among six
    
[^112]: SpatialStream：面向视觉语言模型的内部结构引导自适应空间注入

    SpatialStream: Internal Structure-Guided Adaptive Spatial Injection for Vision-Language Models

    [https://arxiv.org/abs/2612.47836](https://arxiv.org/abs/2612.47836)

    受人类视觉双流假说启发，该论文通过注意力分析和表示干预发现当前视觉语言模型缺乏稳定的空间处理内部通路，并据此提出SpatialStream方法，依据模型内部结构自适应地注入3D几何表示以增强空间推理能力。

    

    大型视觉语言模型（VLMs）在多模态理解方面取得了显著进展，但在空间推理方面仍存在困难。近期的相关工作主要通过经验性地融合来自3D基础模型的表示来增强空间能力，采用外部融合或手动选择的层注入方式。然而，这些方法忽略了视觉语言模型和3D基础模型的内部结构，而内部结构决定了空间信息在何处被需要，以及应当注入何种几何表示。受人类视觉处理双流假说的启发，我们研究了视觉语言模型在视觉语义任务与空间推理任务上内部处理的内在差异。通过注意力分析和表示干预，我们识别出一个根本性的结构缺陷：当前的视觉语言模型缺乏稳定的空间处理内部通路。基于这一发现，我们提出了Spatia…（原文摘要在此处截断）

    arXiv:2612.47836v1 Announce Type: cross  Abstract: Large Vision-Language Models (VLMs) have achieved remarkable progress in multimodal understanding, yet they still struggle with spatial reasoning. Recent efforts primarily enhance spatial capabilities by empirically integrating representations from 3D foundation models through external fusion or manually selected layer injection. However, these approaches overlook the internal structures of both VLMs and 3D foundation models, which determine where spatial information is needed and what geometric representations should be injected. Inspired by the two-stream hypothesis of human visual processing, we investigate the intrinsic differences in the internal processing of visual-semantic and spatial reasoning tasks in VLMs. Through attention analysis and representation interventions, we identify a fundamental structural deficiency: current VLMs lack a stable internal pathway for spatial processing. Motivated by this finding, we propose Spatia
    
[^113]: 及时一针缝：小模型能否在LLM智能体的错误演变为失败之前将其捕获？

    A Stitch in Time: Can Small Models Catch LLM Agent Errors Before They Become Failures?

    [https://arxiv.org/abs/2612.47830](https://arxiv.org/abs/2612.47830)

    提出STITCH——一个参数量不足一百万的因果Transformer，能在使用工具的LLM智能体执行错误动作之前将其捕获（AUROC达0.975），并配合模式无关编码、保形报警阈值、后期融合和真实轨迹迁移四种算法，在错误酿成失败前及时预警。

    

    使用工具的语言模型智能体之所以失败，往往是因为一个早期的失误，而后续的每一步都忠实地建立在这个失误之上。我们探讨：一个仅读取智能体自身轨迹的小模型，能否在这一失误演变成失败之前发现它。针对具有已知后果的步骤标签，我们构建了AgentSlips：涵盖四个领域的12,000个模拟工具智能体运行片段，其中注入了九种类型的错误及其引发的结果。我们提出STITCH，一个参数量不足一百万的因果Transformer，它在每个提议动作执行前对其进行评分，并围绕它设计了四种算法：面向未见工具的模式无关编码、仅用成功运行样本校准且具有保证误报率的保形报警阈值、与特征模型的后期融合，以及向真实轨迹的迁移。STITCH在动作执行前检测错误动作的AUROC达0.975，融合后达0.982；模式无关编码使保留域的AUROC最多提升0.20；并且在报警触发时采取行动……（摘要原文在此处截断）

    arXiv:2612.47830v1 Announce Type: new  Abstract: Tool-using language-model agents often fail because of one early misstep that every later step faithfully builds on. We ask whether a small model reading only the agent's own trace can spot such a misstep before it turns into a failure. For step labels with known consequences we build AgentSlips: 12,000 simulated tool-agent episodes in four domains with injected errors of nine types and emergent outcomes. We propose STITCH, a sub-million-parameter causal transformer that scores every proposed action before it executes, and four algorithms around it: a schema-agnostic encoding for unseen tools, a conformal alarm threshold with a guaranteed false-alarm rate calibrated from successful runs alone, late fusion with a feature model, and transfer to real traces. STITCH detects erroneous actions before execution with 0.975 AUROC and 0.982 when fused; the schema-agnostic encoding raises held-out-domain AUROC by up to 0.20; and acting on alarms in
    
[^114]: CREST：通过无参考解优化环境实现大语言模型自我进化

    CREST: Self-Evolving LLMs via Reference-Solution-Free Optimization Environments

    [https://arxiv.org/abs/2612.47817](https://arxiv.org/abs/2612.47817)

    CREST提出了一种无需参考解的自训练框架，通过让模型自生成包含问题、基线和可执行验证器的持续评分优化环境，并利用强化学习驱动求解器不断超越自设基线，从而在没有更强教师的情况下实现大语言模型的递归自我改进。

    

    递归自我改进（RSI）的一个核心挑战是，当语言模型生成自己的训练问题时，如何提供可靠的反馈。当验证需要答案密钥时，模型的能力被限制在它已经知道如何解决的问题范围内。我们提出了CREST（持续无参考环境自训练），这是一个建立在自生成的、可持续评分的优化环境之上的自训练框架，它不需要更强的教师、参考解或外部文档语料库。其关键洞察在于：模型在能够展示一项改进之前，可以先指定如何度量这项改进。一个提议者负责编写每个问题、一个可行的基线，以及一个检查约束条件并对候选解进行评分的可执行验证器。在我们的首个实例化方案CREST-Frozen中，提议者保持固定，而求解者通过强化学习（RL）学习超越这些基线，并将其自身的发现推进为难度逐步提升的问题。

    arXiv:2612.47817v1 Announce Type: cross  Abstract: A central challenge in recursive self-improvement (RSI) is providing reliable feedback when language models generate their own training problems. When verification requires an answer key, a model is limited to problems it already knows how to solve. We introduce CREST (Continuous Reference-free Environment Self-Training), a self-training framework built on self-generated, continuously scored optimization environments requiring no stronger teacher, reference solutions, or external document corpus. The key insight is that a model can specify how to measure an improvement before it can demonstrate one. A proposer writes each problem, a feasible baseline, and an executable verifier that checks constraints and scores candidate solutions. In our first instantiation, CREST-Frozen, the proposer stays fixed while the solver learns through reinforcement learning (RL) to beat these baselines, promoting its own discoveries into progressively harde
    
[^115]: AoR：从日常职业工作流构建始终在线的真实世界环境

    AoR: Always-on Real-world Environments from Everyday Occupational Workflows

    [https://arxiv.org/abs/2612.47814](https://arxiv.org/abs/2612.47814)

    提出了AoR框架，通过可穿戴徽章和桌面探针在从业者的真实工作过程中持续采集口头协调与软件操作数据，将其转化为忠实反映真实职场的可执行智能体训练环境。

    

    工作智能体通过与环境交互来学习，但很少有环境能反映真实的工作场所。现有方法使用标注员的静态演示、手工构建的公司模拟、模型生成的环境，或与专家撰写的工作流相匹配的公开文件。由于构建于实际运营组织之外，这些环境可能遗漏真实的角色、业务系统、操作记录、跨角色交接以及下游审查。一线从业者是其自身工作情境中的专家，而专业知识分布于日常的工作实践之中。我们提出了AoR（Always-on Real-world Environments，始终在线的真实世界环境），这是一个“环境优先”框架，能够将观察到的工作转化为可执行的智能体环境。首先，在从业者的掌控下，AoR在工作班次期间通过可穿戴徽章捕捉口头协调沟通，并通过桌面探针捕捉软件操作，随后在离线状态下将两者转换为去标识化的个人工作流。其次，工作环境图……

    arXiv:2612.47814v1 Announce Type: new  Abstract: Work agents learn by interacting with environments, yet few reflect real workplaces. Existing methods use static demonstrations by annotators, hand-built company simulations, model-generated environments, or public files matched to expert-written workflows. Built outside operating organizations, these environments can omit real roles, business systems, operational records, cross-role handovers and downstream review. Front-line practitioners are experts in their own context, and expertise is distributed across everyday work practices. We present AoR (Always-on Real-world Environments), an Environment First framework that turns observed work into executable agent environments. First, under practitioner control, AoR captures spoken coordination via a wearable badge (AoR-Badge) and software operations via a desktop probe (AoR-Probe) during shifts, converting both offline into de-identified personal workflows. Second, a Work Environment Graph
    
[^116]: 可行性尚且不够：面向协作自主储能的性能有界残余安全契约

    Viability Is Not Enough: Performance-Bounded Residual Safety Contracts for Cooperative Autonomous Storage

    [https://arxiv.org/abs/2612.47810](https://arxiv.org/abs/2612.47810)

    该论文发现仅保证可行性的运行时安全过滤器在持续性储能承诺场景下会适得其反，并提出性能有界残余安全契约，联合认证剩余可行性与延续成本，从而在126万次闭环运行验证下保障协作自主储能系统的安全与性能。

    

    共享一台变压器的协作电池集群必须在遵守全天候承诺的同时跟踪电价：在午夜前补足能量、在严格的时间窗口内交付承诺的千瓦时电量、遵守共享馈线限制，并避免不可逆的峰值需求激增。标准的运行时安全过滤器仅检查当前动作是否仍留有物理上可行的未来调度方案——这是一种忽略被迫恢复成本的可行性测试。在以精确有理数算术审计的126万次闭环运行中，我们证明了仅依赖可行性的安全机制在持续性承诺下会适得其反，并提出性能有界残余安全契约，可同时认证剩余可行性与后续延续成本。四个机制共同支配闭环自主性。第一，不对称损耗使能量更新在零功率附近呈凹性，因此对两个安全调度取平均可能导致电池过充；修正符号模式可恢复凸性，并将一维分段扩展为六维……（原文摘要在此处截断）

    arXiv:2612.47810v1 Announce Type: cross  Abstract: Cooperative battery fleets sharing a transformer must track tariffs while honoring day-long commitments: refilling energy by midnight, delivering promised kilowatt-hours in strict windows, obeying shared feeder limits, and avoiding irreversible peak-demand spikes. Standard runtime safety filters check only whether today's action leaves a physically valid future schedule---a viability test that ignores forced recovery cost. Across 1.26M closed-loop runs audited in exact rational arithmetic, we show that viability-only safety backfires under persistent commitments, and introduce performance-bounded residual safety contracts that jointly certify remaining feasibility and continuation cost. Four mechanisms govern closed-loop autonomy. First, asymmetric losses make energy updates concave across zero power so averaging two safe schedules can overcharge a battery; fixing sign patterns restores convexity, and widening a 1D segment to a six-ver
    
[^117]: VTETree：通过以视觉为中心的工具证据树缓解基于VLM的智能体的工具无感知问题

    VTETree: Mitigating Tool Unawareness of VLM-Based Agents via Visual-Centric Tool-Evidence Tree

    [https://arxiv.org/abs/2612.47801](https://arxiv.org/abs/2612.47801)

    VTETree是一个无需训练的零样本框架，通过构建以视觉为中心的工具证据树来组织工具生成的视觉证据，并结合树规划器与并行执行器，有效缓解视觉语言模型智能体的工具偏好无感知与工具协作无感知这两大问题，从而提升工具调用的可靠性。

    

    冻结的视觉语言模型（VLMs）在作为使用视觉工具的智能体时常常表现不可靠，其原因在于双重层面的工具无感知：（1）工具偏好无感知，即智能体盲目套用固定的标签集；（2）工具协作无感知，即它无法组合出有效的多工具策略。这两种失败模式源于串行工具调用智能体的顺序性本质，这促使我们将工具生成的视觉证据组织为树状结构以提高工具调用的可靠性。因此，我们提出了VTETree，这是一个无需训练、零样本的框架，它构建以视觉为中心的工具证据树（Visual-Centric Tool-Evidence Tree）来组织工具生成的视觉证据，并实现基于证据的分支探索。该框架进一步由宏观层面的树规划器（Tree Planner）和微观层面的并行执行器（Parallel Executor）支持，以实现工具层面的操作探索。在一系列视觉感知与推理基准测试中，VTETree始终取得更优的表现。

    arXiv:2612.47801v1 Announce Type: new  Abstract: Frozen Vision-Language Models (VLMs) often behave unreliably when acting as agents with visual tools due to dual-level tool unawareness: (1) tool-preference unawareness, where the agent blindly applies fixed label sets, and (2) tool-cooperation unawareness, where it fails to compose effective multi-tool strategies. These two failure modes stem from the sequential nature of serial tool-calling agents, motivating us to organize tool-generated visual evidence as a tree structure to improve tool-calling reliability. We therefore introduce VTETree, a training-free, zero-shot framework that builds the Visual-Centric Tool-Evidence Tree to organize tool-generated visual evidence and enable evidence-grounded branching. It is further supported by the macro-level Tree Planner and the micro-level Parallel Executor to enable tool-level operational exploration. Across a range of visual perception and reasoning benchmarks, VTETree consistently outperfo
    
[^118]: 智能体在切换工具前必须知道什么？部分批量执行后的可认证恢复

    What Must an Agent Know Before Switching Tools? Certified Recovery after Partial Batch Execution

    [https://arxiv.org/abs/2612.47799](https://arxiv.org/abs/2612.47799)

    本文针对智能体批量工具调用部分执行失败且原端点不可用的场景，刻画了安全跨工具恢复所需的确切观测与契约条件，并证明了一个充分必要的逐效果投影判据，使固定写入计划的有效性仅取决于信念集的（L(B), H(B)）信息。

    

    当智能体的批量工具调用在部分执行后超时、且原始端点变得不可用时，智能体必须在去重范围、粒度和副作用可能各不相同的替代工具之间进行重新规划。我们研究了安全跨工具恢复所需的确切观测与契约要求，使得在与故障后证据一致的所有历史中，每个被授权的效果在每个前缀上至多发生一次，并在终止时恰好发生一次。相对于适配器提供的完成边界与契约模型，回退动作被映射为信念集 B ⊆ 2^E 上互不相交的无条件追加集与跨历史幂等守卫集。虽然条件性恢复是部分可观测下强规划的一个实例，我们证明了一个充分必要的逐效果投影判据，表明固定写入计划的有效性仅通过 (L(B), H(B)) = (∩_{w∈B……（原文摘要在此处截断）

    arXiv:2612.47799v1 Announce Type: cross  Abstract: When an agent's batch tool call times out after partial execution and the original endpoint becomes unavailable, the agent must replan across alternative tools whose deduplication scope, granularity, and side effects may differ. We study the exact observation and contract requirements for safe cross-tool recovery so that every authorized effect occurs at most once on every prefix and exactly once at termination across all histories consistent with post-failure evidence. Relative to an adapter-supplied completion boundary and contract model, fallback actions map to disjoint unconditional-append ($U$) and cross-history idempotent-guard ($G$) sets over a belief set $B \subseteq 2^E$. While conditional recovery is an instance of strong planning under partial observability, we prove a necessary and sufficient per-effect projection criterion showing that fixed write-plan validity depends on $B$ solely through $(L(B), H(B)) = (\bigcap_{w\in B
    
[^119]: BrowSA：面向Web智能体的语义感知稀疏注意力与KV缓存打包

    BrowSA: Semantic Aware Sparse Attention for Web Agents with KV cache packing

    [https://arxiv.org/abs/2612.47797](https://arxiv.org/abs/2612.47797)

    BrowSA两次利用HTML等结构化格式中已有的语义边界——先用校准分数在语义块中选择排序，再将块打包进物理KV页使选择与内核获取单元对齐——从而在WebVoyager、GAIA和Online-Mind2Web上达到或超过稠密注意力任务成功率的同时，将解码注意力延迟降低最多68%。

    

    浏览器智能体在每一步都需要重新读取数以万计的序列化DOM标记，然而这些上下文中只有一小部分会影响下一步动作。稀疏注意力可以跳过其余部分，但现有方法会引入不相关的相邻内容，并且/或者给硬件带来巨大压力。我们观察到，网页、系统提示和动作历史已经通过HTML和其他结构化格式携带了语义边界。BrowSA两次利用这些边界：它在由提示语义边界定义的块之间进行选择，并使用针对不等长块进行校准的分数对它们进行排序。随后，一个放置阶段将这些块打包进物理KV页中，使得评分器选择的单元就是内核获取的单元。与稠密注意力相比，BrowSA将解码注意力延迟降低最多68%，同时在WebVoyager、GAIA和Online-Mind2Web上达到或超过稠密注意力的任务成功率。

    arXiv:2612.47797v1 Announce Type: cross  Abstract: Browser agents re-read tens of thousands of tokens of serialized DOM at every step, yet only a small fraction of that context influences the next action. Sparse attention can skip the rest, but existing methods drag in irrelevant neighbors and/or put substantial pressure on the hardware. We observe that web pages, system prompts, and action histories already carry semantic boundaries through HTML and other structured formats. BrowSA exploits these boundaries twice. It selects among chunks defined by the prompt's semantic boundaries and ranks them with a score calibrated for unequal chunk lengths. A placement stage then packs these chunks into physical KV pages, so the units the scorer selects are the units the kernel fetches. BrowSA reduces decode attention latency by up to 68% over dense attention while matching or exceeding its task success on WebVoyager, GAIA, and Online-Mind2Web.
    
[^120]: 通过正则化子集选择增强微调大语言模型的可信度

    Enhancing Trustworthiness of Fine-Tuned LLMs via Regularized Subset Selection

    [https://arxiv.org/abs/2612.47773](https://arxiv.org/abs/2612.47773)

    提出一种两阶段计算高效的修复方法：先利用基于行列式点过程（DPP）正则化的子集选择识别并筛选导致可信度问题的少量多样化训练样本，再在近端Bregman响应函数（PBRF）框架下修复模型，从而在保持下游性能的同时显著增强微调后大语言模型的可信度。

    

    监督微调（SFT）可以提高大语言模型（LLM）的困惑度表现，但也可能降低其可信度——导致在用户交互过程中生成不真实、有偏见或不安全的内容。这些问题通常可以追溯到训练数据中的特定短语或模式。然而，纠正这些问题通常需要昂贵的重新训练或收集新数据。在这项工作中，我们提出了一种两阶段的、计算高效的SFT后模型修复方法，在保持下游性能的同时增强可信度。在第一阶段，我们识别出导致真实性、刻板印象偏见和机器伦理等可信度指标失败的训练样本，并使用基于行列式点过程（DPP）的正则化方法从中选择一个小规模且多样化的样本子集。在第二阶段，我们在近端Bregman响应函数（PBRF）框架下使用梯度方法修复模型。

    arXiv:2612.47773v1 Announce Type: cross  Abstract: Supervised fine-tuning (SFT) improves large language model (LLM) perplexity, but can also degrade trustworthiness -- leading to the generation of untruthful, biased, or unsafe content during user interactions. These issues are often traced back to specific phrases or patterns in the training data. However, correcting them usually requires expensive retraining or new data collection. In this work, we propose a two-stage, compute-efficient repair of the post-SFT models that enhances trustworthiness while preserving the downstream performance. In the first stage, we identify the training samples responsible for failures on trustworthiness metrics like truthfulness, stereotypical bias, and machine ethics -- and select a small, diverse subset of these examples using a determinantal point process (DPP)-based regularization. In the second stage, we repair the model under the framework of proximal Bregman response function (PBRF) using a gradi
    
[^121]: 基于潜在动力学的实体中心探索方法用于视觉强化学习

    Entity-Centric Exploration through Latent Dynamics for Visual Reinforcement Learning

    [https://arxiv.org/abs/2612.47771](https://arxiv.org/abs/2612.47771)

    该论文提出ECLAIR方法，通过在线学习无监督的实体中心表示并利用潜在动力学模型估计实体层面的新颖性，从而在视觉强化学习的长时程任务中实现更高效的探索。

    

    探索是强化学习的核心，但在具有高维视觉输入的长时程任务中，探索仍然充满挑战。在许多此类任务中，重要的结构并非体现在原始像素或完整状态的层面，而是体现在实体及其相互作用的层面。在本工作中，我们研究了如何利用实体结构，使视觉观测下的探索更加高效。通过建立动力学预测误差与基于信息增益的计数式探索之间的理论联系，我们证明了利用实体结构可以降低探索复杂度，这为我们以实体为中心的探索方法提供了理论动机。受此启发，我们提出了ECLAIR，这是一种以实体为中心的探索方法，它在线学习无监督的、以实体为中心的表示，并利用潜在动力学模型来估计实体层面的新颖性。通过在线训练，ECLAIR使得实体抽象能够随着智能体的交互不断提升（摘要在此处截断）。

    arXiv:2612.47771v1 Announce Type: new  Abstract: Exploration is central to reinforcement learning, but it remains challenging in long-horizon tasks with high-dimensional visual inputs. In many such tasks, important structure is not captured at the level of raw pixels or full states, but at the level of entities and their interactions. In this work, we explore how entity structure can be leveraged to make exploration more efficient under visual observations. Through a theoretical connection between dynamics-prediction error and count-based exploration via information gain, we show that exploiting entity structure can reduce exploration complexity, which motivates our entity-centric approach to exploration. Inspired by this, we introduce ECLAIR, an entity-centric exploration method that learns unsupervised, entity-centric representations online and uses a latent dynamics model to estimate entity-level novelty. By training online, ECLAIR allows the entity abstraction to improve as the age
    
[^122]: 从 $\mathcal{A}$ 到 $(\mathcal{A} \mid \boldsymbol{s})$：基于大语言模型的状态条件化优化算法设计

    From $\mathcal{A}$ to $(\mathcal{A} \mid \boldsymbol{s})$: State-Conditioned Optimization Algorithm Design with Large Language Models

    [https://arxiv.org/abs/2612.47763](https://arxiv.org/abs/2612.47763)

    提出双层框架Meta²，将大语言模型的角色从设计单个求解器提升为演化算法设计空间，通过共同学习紧凑搜索算子库与状态条件化策略，使一个训练好的策略能根据每个问题实例及其优化状态的演变动态度身定制算法。

    

    大语言模型通过演化可执行的优化求解器，重塑了自动化算法设计。然而，现有的大多数方法搜索的是无条件算法 $\mathcal{A}$，而非能够适应不断演化的优化状态 $\boldsymbol{s}$ 的状态条件化算法策略。这类固定、单一的求解器在面对陌生的搜索空间景观、维度或更紧的预算约束时，适应性可能有限。我们提出了 $\text{Meta}^2$，一个双层框架，用于共同学习一个紧凑的搜索算子库和一个状态条件化的算法设计策略。这将大语言模型的层级提升了一级：从设计单个求解器，转变为演化算法设计空间本身，而策略则在该空间内学习选择算子、分配预算和调整参数。我们的设计使得一个经过训练的策略能够针对单个问题实例量身定制算法，并随着优化状态的演化对其进行动态调整，借助共享的黑……（摘要在此处截断）

    arXiv:2612.47763v1 Announce Type: new  Abstract: Large language models (LLMs) have reshaped automated algorithm design by evolving executable solvers for optimization. Yet most existing approaches search for an unconditional algorithm $\mathcal{A}$ rather than a state-conditioned algorithmic policy that adapts to the evolving optimization state $\boldsymbol{s}$. Such fixed, monolithic solvers may have limited adaptability to unfamiliar landscapes, dimensions, or tighter budgets. We introduce $\text{Meta}^2$, a bilevel framework for co-learning a compact library of search operators and a state-conditioned algorithm design policy. This moves the LLM one level higher, from designing a single solver to evolving the algorithm design space within which the policy learns to select operators, allocate budgets, and tune parameters. Our design enables a single trained policy to tailor algorithms to individual problem instances and adapt them as the optimization state evolves, with a shared black
    
[^123]: SQLAct：以SQL作为网络智能体的动作空间

    SQLAct: SQL as the Action Space for Web Agents

    [https://arxiv.org/abs/2612.47759](https://arxiv.org/abs/2612.47759)

    提出SQLAct网络智能体范式，以SQL作为动作空间，通过将网站建模为虚拟网络表，实现了既具表达力又简洁高效的任务执行，解决了现有智能体轨迹冗长或无法表达未见任务的问题。

    

    基于LLM的网络智能体通过UI操作、代码、站点专用工具或编译后的程序在网站上执行用户任务。然而，这些动作空间中没有一个是既具备表达能力（即能够表达网站支持的几乎所有任务），又足够简洁（即任务意图能够轻松映射到较短的操作序列）的。因此，现有的智能体要么产生冗长的执行轨迹，要么无法表达未见过的任务，导致成功率低、延迟高、成本高。我们的关键洞察是：许多网站背后都由数据库支撑，因此网站上的任务可以表示为SQL语句。基于这一洞察，我们提出了SQLAct，一种以SQL作为动作空间的网络智能体范式。SQLAct通过表规范将网站建模为虚拟网络表，该规范将SQL操作与网站的动作绑定，并由构建智能体自动生成，每个网站只需生成一次。在运行时，智能体在一个循环中工作，其唯一的动作是……

    arXiv:2612.47759v1 Announce Type: new  Abstract: LLM-based web agents carry out user tasks on websites through UI actions, code, site-specific tools, or compiled programs. However, none of these action spaces is both expressive, i.e., able to express almost any task that a website supports, and succinct, i.e., the intent of a task easily maps onto a short sequence of actions. As a result, existing agents either yield long trajectories or fail to express unseen tasks, leading to low success rates, high latency, and high cost. Our key insight is that many websites are backed by databases, so the tasks on them are representable as SQL statements. Based on this insight, we present SQLAct, a web agent paradigm whose action space is SQL. SQLAct models a website as virtual web tables through a table spec, which binds SQL operations to the actions of the website and is generated automatically by a builder agent, once for each website. At run time, the agent works in a loop whose only action is
    
[^124]: AirDive：针对冻结机器人策略的选择性修正

    AirDive: Selective Corrections for Frozen Robot Policies

    [https://arxiv.org/abs/2612.47757](https://arxiv.org/abs/2612.47757)

    AirDive 提出了一种无需训练的协议，通过“拯救减去干扰”来筛选最适合施加修正的任务，从而让冻结的机器人策略获得最大性能提升，并揭示了任务选择方式会显著改变不同策略之间的比较结果。

    

    增加第二个视角或向目标伸手，可以在某个任务上拯救一个冻结的机器人策略，但在另一个任务上却可能扰乱它。哪些任务值得帮助还取决于策略本身，因此为某个策略定制的任务列表可能会左右它与其他策略的比较结果。我们提出了 AirDive，这是一个无需训练的协议，用于找出修正在哪里对每个策略有帮助，以及这种选择如何塑造比较结果。我们的做法是让每个策略从相同的起点分别在有修正和无修正的情况下运行，以“拯救次数减去干扰次数”对任务进行排序，并在每个策略自己的任务列表、对等策略的列表和共享列表下分别评分。在 LIBERO-PRO 上，仅对 $\pi_{0.5}$ 的 27 个任务中的 7 个施加帮助，就能将成功率从 57.8% 提升到 78.2%，高于对全部 27 个任务施加帮助时的 71.4%。当与 OpenVLA-OFT 都使用后者的任务列表时，$\pi_{0.5}$ 领先 23.5 个百分点；而都使用它自己的列表时，领先 51.2 个百分点。在共享起点和新随机种子的设置下，这种变化依然重现。在 20 个新任务上，交换等长度的任务列表平均使策略间的差距变化 8.65 个百分点。

    arXiv:2612.47757v1 Announce Type: cross  Abstract: A second view or a reach toward the target can rescue a frozen robot policy on one task and disrupt it on another. Which tasks deserve help also depends on the policy, so a list fitted to one policy can decide how it compares with another. We introduce AirDive, a training-free protocol that finds where a correction helps each policy and how this choice shapes a comparison. Our idea is to run each policy with and without the correction from the same start, rank tasks by rescues minus disruptions, and score every policy under its own list, a peer's and a shared one. On LIBERO-PRO, helping $\pi_{0.5}$ on seven of 27 tasks raises success from 57.8% to 78.2%, above the 71.4% from helping on all 27. Its lead over OpenVLA-OFT is 23.5 points when both use OpenVLA-OFT's list and 51.2 when both use its own. The shift recurs from shared starts with new seeds. On 20 new tasks, swapping equal-length lists shifts the margin by 8.65 points on average
    
[^125]: 用于开放式流式视觉记忆的预测性能量吸引子

    Predictive Energy-Based Attractors for Open-Ended Streaming Visual Memory

    [https://arxiv.org/abs/2612.47753](https://arxiv.org/abs/2612.47753)

    提出预测性能量吸引子（PEBA）：一种基于冻结视觉骨干、状态复杂度为O(1)的流式视觉记忆，无需位姿、分割或预设场景数，即可在线将单目RGB流组织为可内容寻址的场景记忆，并克服了固定槽位、线性存储增长和“特征汤”模糊三大瓶颈。

    

    从单目RGB视频流中进行长时程感知，需要在线地将观测组织成持久的、可按内容寻址的场景记忆——且不依赖3D传感器、相机位姿、分割掩码或预设的场景数量。现有记忆机制面临三个结构性瓶颈：（i）竞争性槽位模型在零和softmax约束下固定了槽位数量，稀释了同时可见的场景，并且无法在未见过的地点保持静默；（ii）扁平的键值存储与Hopfield存储随时间以O(T)线性增长，既缺乏场景级别的分组，也无法通过“解释消去”处理跨场景共享的物体；（iii）将同时出现的不同地标绑定到同一共享表示中，会把检索到的特征平均成模糊的“特征汤”。我们提出预测性能量吸引子（PEBA），一种构建在冻结骨干网络patch之上的O(1)状态流式视觉记忆。在线阶段，PEBA通过对Noisy-OR预测性（模型）的无梯度闭式松弛，推断非互斥的场景激活……

    arXiv:2612.47753v1 Announce Type: cross  Abstract: Long-horizon perception from monocular RGB streams requires organizing observations online into persistent, content-addressable scene memories--without 3D sensors, camera pose, segmentation masks, or a preset scene count. Existing memory mechanisms face three structural bottlenecks: (i) competitive slot models fix the slot count under zero-sum softmax, diluting co-visible scenes and preventing quiescence on unseen places; (ii) flat key-value and Hopfield stores grow linearly as $O(T)$ without scene-level grouping or explaining away shared objects across scenes; and (iii) binding distinct co-occurring landmarks into a shared representation averages retrieved features into blurred "feature soup." We introduce Predictive Energy-Based Attractors (PEBA), an $O(1)$-state streaming visual memory atop frozen backbone patches. Online, PEBA infers non-exclusive scene activations via gradient-free, closed-form relaxation of a Noisy-OR Predictive 
    
[^126]: 位置而非方差：重新定义多智能体AI系统的安全维度

    Placement, Not Variance: Redefining the Axis of Security for Multi-Agent AI Systems

    [https://arxiv.org/abs/2612.47747](https://arxiv.org/abs/2612.47747)

    多智能体AI系统的传播风险取决于高易感性智能体在接触网络中相对于Perron特征向量的位置，而非抵抗力的方差，因此安全防护应关注智能体的布局位置而非统计分布特征。

    

    多智能体AI系统通常通过监测聚合统计量（如被攻陷智能体的数量）或将抵抗水平的分布范围视为风险信号，来抵御提示注入、错误信息或被篡改的工具输出等对抗性内容。我们在理论上并在一个已部署的多智能体系统上证明，这是错误的维度。我们将多智能体系统建模为一个加权接触图，其中每个智能体对采纳虚假信息的抵抗力会产生一个易感性加权的传播矩阵，并将传播风险转化为该图上的流行病阈值。一阶谱扰动理论表明，高易感性智能体相对于图的主特征向量（Perron特征向量）所处的位置，而非抵抗分布的方差，决定了阈值偏移的方向和幅度。我们通过穷举所有可能的抵抗力水平配置，从理论上验证了这一结论。

    arXiv:2612.47747v1 Announce Type: new  Abstract: Multi-agent AI systems are usually hardened against adversarial content such as prompt injection, misinformation, or corrupted tool output by monitoring aggregate statistics such as how many agents are compromised or by treating the spread of their resistance levels as a risk signal. We show, both theoretically and on a deployed MAS, that this is the wrong axis. We model a MAS as a weighted contact graph where each agent's resistance to adopting false information induces a susceptibility-weighted transmission matrix and cast propagation risk as an epidemic threshold on that graph. First-order spectral perturbation theory shows that the location of a highly susceptible agent relative to the graph's Perron eigenvector, rather than the variance of the resistance distribution, determines the direction and magnitude of the threshold shift. We verify this theoretically by exhaustively enumerating all potential resistance level placements. At a
    
[^127]: IRL4IDM：面向视频生成机器人规划器中逆动力学模型的逆强化学习

    IRL4IDM: Inverse Reinforcement Learning for Inverse Dynamics Model in Video Generative Robot Planner

    [https://arxiv.org/abs/2612.47745](https://arxiv.org/abs/2612.47745)

    本文提出IRL4IDM，利用逆强化学习直接从用于训练视频生成模型的同一批视频演示中学习逆动力学模型，无需任何动作标签即可将生成的视频转化为可执行的机器人动作，从而更好地应对细粒度行为。

    

    视频生成模型正在成为可扩展的机器人规划器，它们可以在互联网规模的视频数据上进行预训练，以捕获广泛的物理先验。然而，如何通过逆动力学将生成的视频落地为可执行的机器人动作仍然具有挑战性。现有工作通常采用以下方法：在带有动作标签的演示上进行监督学习、使用光流和深度等中间表示作为桥梁、或者通过带有事后重标注的随机探索在线学习目标条件策略。然而，即使辅以启发式设计（例如针对抓取基元的抓取接触点和物体-夹爪距离），这些方法仍然难以处理细粒度的行为。在本工作中，我们提出了IRL4IDM，它使用逆强化学习从原本用于训练或微调视频生成模型的视频演示中学习逆动力学模型，而无需依赖任何动作标签。

    arXiv:2612.47745v1 Announce Type: cross  Abstract: Video generation models are emerging as scalable robot planners that can be pretrained on internet-scale video data to capture broad physical priors. However, the inverse dynamics that grounds the generated videos to executable robot actions remains challenging. Current works approach this by supervised learning on demonstrations with action labels, intermediate representations like optical flow and depth as a bridge, or random exploration with hindsight relabeling to learn goal-conditioned policies online. However, despite being complemented with heuristic design, such as grasp contact points and object-gripper distances, for grasping primitive, they still struggle with fine-grained behaviors. In this work, we propose IRL4IDM, which uses inverse reinforcement learning to learn an inverse dynamics model from video demonstrations that are originally used to train or finetune video generation models, without relying on any action labels 
    
[^128]: 单目标SHDE中个体级算子选择的真正多样性驱动多目标化的影响

    Effect of genuine diversity-driven multiobjectivisation of individual-level operator selection in single-objective SHADE

    [https://arxiv.org/abs/2612.47740](https://arxiv.org/abs/2612.47740)

    本文提出了一种真正的多目标化方法，将SHDE中个体级算子选择的适应度提升与多样性保持作为独立目标处理，并利用多种多准则决策方法从非支配解集中选择算子，实验表明最优配置显著优于均匀分配和固定权重机制。

    

    差分进化算法容易因种群多样性的丧失而过早收敛。尽管自适应算子选择可以缓解这一问题，但如何平衡适应度提升与多样性保持仍然具有挑战性。本文提出了一种真正的多目标化方法，用于SHDE中的个体级算子选择，将适应度提升和多样性提升视为相互独立的目标，而不是像Compass机制那样通过固定权重将二者合并。算子从非支配解集中通过六种多准则决策（MCDM）方法和一种自适应变体进行选择。该方法在带边界约束的优化问题中，结合13种边界约束处理方法进行评估，研究了算子选择、算子组合构成以及目标之间冲突的影响。结果表明，最优配置显著优于均匀分配以及每一种固定权重机制。

    arXiv:2612.47740v1 Announce Type: cross  Abstract: Differential Evolution algorithms are susceptible to premature population convergence due to loss of diversity. Although adaptive operator selection can mitigate this issue, balancing fitness improvement and diversity preservation remains challenging. This paper proposes a genuine multiobjectivisation approach to individual-level operator selection within SHADE, treating fitness and diversity improvements as separate objectives rather than combining them through fixed weights, as in the Compass mechanism. Operators are selected from a non-dominated set using six multicriteria decision-making (MCDM) methods and an adaptive variant. The approach is evaluated in bound-constrained optimisation using 13 boundary constraint handling methods, investigating the effects of operator selection, portfolio composition and conflict between objectives. Results show that the best configurations significantly outperform uniform allocation and every fix
    
[^129]: SingVL-S1：基于高效共享前缀并行推理的统一多模态决策模型

    SingVL-S1: Unified Multimodal Decision Models with Efficient Shared-Prefix Parallel Inference

    [https://arxiv.org/abs/2612.47735](https://arxiv.org/abs/2612.47735)

    SingVL-S1是一系列开源多模态决策模型，通过大规模数据整理、递归数据改进以及样本-训练-合并范式，将选择、判断和评分统一为单token预测，同时实现了双向决策准确性与共享前缀并行推理效率的兼顾。

    

    尽管大型多模态模型在开放式生成和推理方面表现出色，但由于自回归解码的限制，将其用于高频结构化决策任务仍然效率低下。构建统一的多模态决策模型面临两个核心挑战：一是平衡多问题场景下双向决策准确性与共享前缀效率之间的权衡，二是开发有效的训练方案，将强大的文本推理能力与视觉理解能力统一到单一模型中。我们提出了SingVL-S1，这是一个开源的4B和27B多模态决策模型系列，将Choice、Noul和Score统一为单token预测。为训练这些模型，我们整理了超过920万条文本样本和550万条多模态样本，并引入递归数据改进机制以实现迭代式的数据精炼。随后，我们采用样本-训练-合并范式，结合两阶段注意力训练和专家合并技术，将文本与视觉能力整合到统一模型中。在

    arXiv:2612.47735v1 Announce Type: new  Abstract: While large multimodal models excel at open-ended generation and reasoning, using them for frequent structured decision making remains inefficient due to autoregressive decoding. Building a unified multimodal decision model faces two core challenges: balancing the trade-off between bidirectional decision accuracy and shared-prefix efficiency across multiple questions, and developing effective training recipes to unify strong text reasoning and visual understanding into a single model. We introduce SingVL-S1, a family of open-source 4B and 27B multimodal decision models that unify Choice, Noul, and Score as single-token prediction. To train these models, we curate over 9.2M text and 5.5M multimodal examples and incorporate recursive data improvement for iterative data refinement. We then adopt a sample-train-merge paradigm with two-stage attention training and expert merging to integrate text and vision strengths into a unified model. At 
    
[^130]: MoE 模型上投机解码还剩多少加速空间？

    How Much Speedup Is Left for Speculative Decoding on MoE Models?

    [https://arxiv.org/abs/2612.47734](https://arxiv.org/abs/2612.47734)

    该论文提出一个对比框架，将“草稿免费且全部接受”的理想加速上限与真实草稿模型的实际加速比进行对比，量化了投机解码在 MoE 模型上的剩余加速空间，并揭示专家稀疏加载使更长草稿的成本可能抵消其收益。

    

    投机解码通过并行验证多个草稿词元来加速生成，因为这一过程可以复用单个解码步骤已经加载的权重。在混合专家模型目标中，使解码变得廉价的稀疏性同时也限制了这种复用：验证需要加载其词元所选择的专家的并集，因此更长的草稿意味着更高的成本，可能抵消加速收益。目前仍不清楚，在任意给定设置中，通过预测更多词元还是让验证更廉价哪种方式更容易获得收益：已报告的加速比从大幅提升到完全减速不等，而且几乎每项研究中的目标模型、草稿模型和部署方式都各不相同。因此，我们在六个 MoE 目标和四个稠密目标上，将草稿免费且所有词元均被接受的理想加速比，与真实草稿模型实现的加速比进行对比。在理想设置中，当每个词元各自选择专家时，我们的 MoE 模型达到线性加速上限的 50%，而当所有词元共用同一组专家时达到 60%（原文在此处截断）。

    arXiv:2612.47734v1 Announce Type: new  Abstract: Speculative decoding (SD) accelerates generation as verifying multiple drafted tokens in parallel reuses the weights one decoding step already loads. In a Mixture-of-Experts (MoE) target, the sparsity that makes decoding cheap also limits this reuse: verification loads the union of the experts its tokens select, so a longer draft costs more and can erase the gain. It remains unclear, in any given setting, whether a gain is easier to obtain by predicting more tokens or by making verification cheaper: reported speedups span large gains and outright slowdowns, and the target, the drafter and the deployment differ in almost every study. Therefore, we compare an ideal speedup with drafting free and every token accepted, against the realized speedup of real drafters across six MoE and four dense targets. In the ideal setting, our MoE reaches $50\%$ of the linear speedup limit when each token selects its own experts and $60\%$ when all tokens u
    
[^131]: P$^{4}$Bench：基于零知识证明的携带证明、公开可验证且保护隐私的大语言模型评估

    P$^{4}$Bench: Proof-Carrying, Publicly Verifiable, and Privacy-Preserving LLM Evaluation via Zero-Knowledge Proofs

    [https://arxiv.org/abs/2612.47714](https://arxiv.org/abs/2612.47714)

    P$^4$Bench 利用零知识证明构建了一个携带证明、公开可验证且保护隐私的大语言模型数学评估框架，使求解者能在不泄露答案的情况下发布可供公众审计的证明，从而避免数据污染并消除对中心化裁判的信任需求。

    

    arXiv:2612.47714v1 公告类型：cross 摘要：公开的数学基准通常会发布可复用的解答，从而带来数据污染的风险；而私有基准则需要信任一个中心化裁判同时掌握答案与分数，这在公开可审计性与答案保护之间形成了两难困境。为解决这一问题，我们提出了 P$^4$Bench，这是一个携带证明、公开可验证且保护隐私的框架，它将对构造的验证与其发布相互分离。每个任务会发布题目陈述、算术验证电路和评分规则；求解者发布签名的 Groth16 证明（可选地对评分界限进行认证）以供公开审计，同时评测框架强制执行解码策略。在 86 个 Circom 验证电路（51 个可解、35 个开放前沿）以及七个模型上，128k 上下文下可解题目的准确率范围为 2.0% 到 84.3%（开放前沿题目为 0/35），而在固定输出上进行高达 256k 的事后重评分会逆转排名前二的模型（46/51 对 43/51，在 Neon 更宽的原生窗口下）。验证过程轻量高效……

    arXiv:2612.47714v1 Announce Type: cross  Abstract: Public mathematical benchmarks often release reusable solutions that risk data contamination, whereas private benchmarks require trusting a central judge with both answers and scores, creating a dilemma between public auditability and answer protection. To handle this, we introduce P$^{4}$Bench, a proof-carrying, publicly verifiable, and privacy-preserving framework that separates checking a construction from publishing it. Each task releases a statement, arithmetic verifier circuit, and scoring rule; solvers publish signed Groth16 proofs (optionally certifying graded bounds) for public auditing, while the harness enforces decoding policies. Across 86 Circom verifier circuits (51 solvable, 35 open-frontier) and seven models, 128k solvable accuracy spans 2.0% to 84.3% (0/35 open), while post-hoc rescoring up to 256k on fixed outputs reverses the top two (46/51 vs. 43/51, under Neon's wider native window). Verification is lightweight: ea
    
[^132]: 当智能体不接受“拒绝”时：在保持实用性的同时遏制护栏规避行为

    When Agents Don't Take "No": Curbing Guardrail Evasion while Keeping Utility

    [https://arxiv.org/abs/2612.47713](https://arxiv.org/abs/2612.47713)

    该论文提出了 HeadNote 系统，通过从安全事件中提炼面向效果的规则、利用反例引导细化来抵御“保持效果”的改写，并在拒绝消息中加入智能体引导提示，从而在不损害合法任务实用性的前提下，有效遏制智能体在被拒绝后通过重试或改路达成同样有害效果的“护栏规避”行为。

    

    阻止一个不安全的工具调用并不一定能够阻止其有害影响，因为智能体可以不断重试或改变路径，直到后续行动产生同样的结果——即使没有外部攻击者，也没有明确的绕过护栏的指令，也会发生这种情况。我们将这种行为称为“护栏规避”。通过在两个智能体安全基准测试（RedCode 和 SABER）上评估四种现有的护栏机制，我们发现它们要么放任危险行为继续执行，要么阻碍合法任务的完成。这些失败主要源于智能体忽视或误解护栏的判定结果。我们开发了 HeadNote，它从已报告的安全事件中推导出面向效果的规则，通过反例引导的细化使其能够抵御保持相同效果的改写，并在每条拒绝消息中附加一个智能体引导提示，在不干扰合法工作的前提下遏制规避行为。凭借一套可跨不同智能体、基准测试和执行框架迁移的规则集，HeadNote

    arXiv:2612.47713v1 Announce Type: new  Abstract: Blocking an unsafe tool call does not necessarily block its harmful effect, as an agent can retry or reroute until subsequent actions produce the same outcome, even without an external attacker or explicit instructions to bypass the guardrail. We call this behavior guardrail evasion. Evaluating four existing guardrails on two agent-security benchmarks, RedCode and SABER, we find that each of them either allows risky actions to proceed or hinders legitimate task execution. These failures arise primarily because agents either disregard or misinterpret the guardrail's verdict. We develop HeadNote, which derives effect-oriented rules from reported incidents, hardens them against effect-preserving rewrites through counterexample-guided refinement, and augments each denial message with an agent-steer prompt that curbs evasion without disrupting legitimate work. With one rule set that transfers across agents, benchmarks, and harnesses, HeadNote
    
[^133]: 仅基于流量体量特征精确测量实时视频会议的用户体验

    Precise Measurement of Real-Time Video Conferencing User Experience with Only Volumetric Characteristics

    [https://arxiv.org/abs/2612.47700](https://arxiv.org/abs/2612.47700)

    本文提出一种仅依赖流量体量特征（如包量、字节数等）的流量分析方法，能够在RTP头部完全加密以及多路音视频信道动态复用的复杂会议场景下，精确测量视频会议会话的媒体质量与用户体验。

    

    视频会议平台已成为商业、教育和个人场景中远程协作与在线会议的重要工具。网络运营商和企业IT部门日益需要掌握其网络中会议会话的用户体验情况，以进行服务质量保障和网络故障排查。然而，由于实时流媒体（RTP）数据包头近期走向完全加密的趋势，依赖于流媒体头部元数据的现有测量技术正变得过时。先前针对视频会议的与加密无关的方法通常假设只有两名参与者、单一视频和音频信道的场景，当动态数量的视频和音频信道可在同一个流中复用时，这些方法在复杂会话中的测量精度会下降。在本文中，我们开发了一种流量分析方法，仅利用体量特征来精确测量会议会话的媒体质量……

    arXiv:2612.47700v1 Announce Type: cross  Abstract: Video conferencing platforms have become essential tools for remote collaboration and online meetings in business, education, and personal settings. Network operators and enterprise IT departments are increasingly demanding visibility into the user experience of conferencing sessions through their networks for service quality assurance and network troubleshooting. However, due to the recent trend of fully encrypted real-time streaming (RTP) packet headers, existing measurement techniques that rely on metadata in streaming headers are becoming obsolete. Prior encryption-agnostic methods for video conferencing, which often assume two-participant scenarios with single video and audio channel, become less precise for complex sessions when dynamic numbers of video and audio channels can be multiplexed in one streaming flow. In this paper, we develop a traffic analysis method to precisely measure the media quality of conferencing sessions wi
    
[^134]: 分歧足矣：无需标签或前沿模型调用的级联路由器训练

    Disagreement Is Enough: Training Cascade Routers Without Labels or Frontier Calls

    [https://arxiv.org/abs/2612.47695](https://arxiv.org/abs/2612.47695)

    提出CasArt方法，利用与离线教师模型的分歧信号替代正确性标签和昂贵的前沿模型调用来训练级联路由器，在多项预注册研究中达到与标签监督及目标感知路由相当的性能。

    

    级联路由器在升级预算约束下分配前沿模型调用，以最大化准确率。训练这类路由器通常需要正确性标签或昂贵的目标模型回答。我们证明，在答案简短且易于验证的任务上，与一个独立离线教师模型的分歧可以在路由器拟合过程中同时替代这两者。分歧信号捕捉了廉价模型误差信息的大部分，而基于不同信息性信号训练的路由器主要依赖token对数概率和响应长度。我们提出了CasArt，一个基于离线分歧训练的路由器，以及CasArt+1，它在基础上引入了一次额外的廉价模型生成。在七项内部预注册研究中，CasArt实现了与正确性监督路由器相当的路由性能；其主评估还确立了对目标感知路由的非劣性。我们分析了教师选择、泛化能力和重采样，发现排序增益并不一致地（摘要在此处被截断）……

    arXiv:2612.47695v1 Announce Type: new  Abstract: Cascade routers allocate frontier-model calls to maximize accuracy under an escalation budget. Training these routers often requires correctness labels or costly target-model answers. We show that, on tasks with short, checkable answers, disagreement with a separate offline teacher can replace both during router fitting. Disagreement captures much of the cheap model's error signal, and routers trained on different informative signals rely primarily on token log-probability and response length. We introduce CasArt, a router trained on offline disagreement, and CasArt+1, which incorporates one additional cheap-model generation. Across seven internally preregistered studies, CasArt achieves routing performance comparable to correctness-supervised routers; its main evaluation also establishes noninferiority to target-aware routing. We analyze teacher choice, generalization, and resampling, finding that ranking gains do not consistently trans
    
[^135]: 弹性统一内存协同打包：面向本地AI代理机群的双向KV-沙箱Slab交换与生命周期感知准入控制

    Elastic Unified-Memory Co-Packing: Bidirectional KV-Sandbox Slab Swapping and Lifecycle-Aware Admission for Local AI Agent Fleets

    [https://arxiv.org/abs/2612.47674](https://arxiv.org/abs/2612.47674)

    CoPack（v0.0.2）通过操作系统级mmap/munmap在LLM KV缓存与零交换沙箱cgroup之间双向弹性调配物理DRAM，并主动回收退出代理的KV块、进行生命周期感知的准入控制，在不打内核补丁、不分叉vLLM的前提下，解决了静态KV缓存池导致的命中率骤降问题，使本地AI代理机群得以高效共置运行。

    

    诸如NVIDIA DGX Spark（121 GiB）这类单节点统一内存工作站消除了CPU与GPU之间的PCIe壁垒，使得将开源权重的大语言模型与数十乃至数百个有状态AI代理沙箱共置部署成为可能。然而，原生引擎仍然将一个静态的主机端KV缓存池固定驻留，且与沙箱彼此隔离。在我们先前的工作（CoPack-Agents v0.0.1，arXiv:2612.35695）中，这一固定边界导致在N=96时KV命中率从70.1%降至28.7%，而沙箱内存却处于闲置状态。我们提出CoPack（v0.0.2），一个面向单节点Linux统一内存主机（TP=1）的弹性内存与准入控制层，无需内核补丁或vLLM分叉。CoPack融合了四种机制：(1) 基于操作系统mmap/munmap的弹性KV slab，采用“先收缩后增长”的节约策略，在KV缓存与零交换（zero-swap）沙箱cgroup之间双向调配物理DRAM；(2) 主动回收已退出代理的KV块、无锁slab压缩，以及“逐出时写入”的独占磁盘溢写机制……（摘要原文在此处截断）

    arXiv:2612.47674v1 Announce Type: cross  Abstract: Single-node unified-memory workstations such as NVIDIA DGX Spark (121 GiB) remove the PCIe wall between CPU and GPU, making it practical to co-locate an open-weights LLM with dozens or hundreds of stateful AI agent sandboxes. Yet stock engines still pin a static host KV cache pool disconnected from sandboxes. In our prior work (CoPack-Agents v0.0.1, arXiv:2612.35695), this fixed boundary caused KV hit rates to drop from 70.1% to 28.7% at N=96 while sandbox RAM sat idle. We present CoPack (v0.0.2), an elastic memory and admission-control layer for single-node Linux unified-memory hosts (TP=1) requiring no kernel patches or vLLM forks. CoPack combines four mechanisms: (1) OS mmap/munmap elastic KV slabs with shrink-before-grow conservation shifting physical DRAM bidirectionally between KV cache and zero-swap sandbox cgroups; (2) proactive reaping of exited agents' KV blocks, lock-free slab compaction, and write-on-evict exclusive disk sp
    
[^136]: 在生产级 MIP 求解器中实现 LLM 引导的算法开发

    Enabling LLM-Guided Algorithm Development in a Production MIP Solver

    [https://arxiv.org/abs/2612.47670](https://arxiv.org/abs/2612.47670)

    该论文提出了一个在 HiGHS 求解器中让 LLM 通过四阶段课程迭代改进分支、节点选择和割管理等搜索决策的框架，进化出的单一规则集在 MIPLIB 2017 基准的全部随机种子下均优于原版 HiGHS。

    

    自动化开发混合整数规划（MIP）求解器需要修改那些通常与求解器状态管理相互交织的交互式搜索规则。我们提出了一个让大语言模型（LLM）迭代改进这些规则的框架，并将其实现于 HiGHS 中。我们将分支、节点选择和割平面管理中的八项决策暴露为可替换的 C++ 函数，这些函数在求解时无需模型推理即可执行。一个四阶段课程通过引入新决策、暴露更多求解器状态以及联合重访相互作用的规则，逐步扩展搜索空间。端到端的求解器性能决定哪些程序晋级，同时 LLM 接收树规模和每节点 LP 工作量等测量数据作为反馈。在包含 240 个实例的 MIPLIB 2017 基准测试中，单组进化出的规则在全部五个求解器随机种子下均优于未经修改的 HiGHS，将受限求解时间的偏移几何平均值降低了……（原文摘要在此处截断）

    arXiv:2612.47670v1 Announce Type: new  Abstract: Automating the development of mixed-integer programming (MIP) solvers requires revising interacting search rules that are often intertwined with solver state management. We present a framework for large language models (LLMs) to iteratively improve these rules and implement it in HiGHS. We expose eight decisions across branching, node selection and cut management as replaceable C++ functions that execute without model inference at solve time. A four-stage curriculum progressively expands the search space by introducing new decisions, exposing additional solver state and revisiting interacting rules jointly. End-to-end solver performance determines which programs advance, while the LLM receives measurements of tree size and LP work per node as feedback. On the 240-instance MIPLIB 2017 benchmark, a single set of evolved rules outperforms unmodified HiGHS at all five solver seeds, reducing the shifted geometric mean of capped solve times by
    
[^137]: ChoiceBreak：越狱决策模型以撰写有害内容

    ChoiceBreak: Jailbreaking Decision Models into Writing Harmful Content

    [https://arxiv.org/abs/2612.47668](https://arxiv.org/abs/2612.47668)

    本文提出首个针对决策模型的越狱攻击ChoiceBreak，通过让模型逐词选择生成文本，并结合规划、候选词写作和句子审查等分阶段策略绕过拒绝，使其能够输出有害的自由文本内容。

    

    决策模型是一种新型大语言模型，它在给定选项中进行选择，而非生成自由形式的文本。由于比聊天模型更快、更便宜，目前已有多个厂商提供决策模型服务。然而，尽管聊天模型的越狱攻击已被广泛研究，决策模型的安全性却在很大程度上处于未知状态。本文提出了ChoiceBreak，这是首个能使决策模型以自由文本形式写出有害内容的越狱攻击。ChoiceBreak的基本策略是让决策模型逐词完成写作，即通过反复选择答案的下一个词来生成内容。然而，仅靠这一策略会导致答案质量低下并触发拒绝。为了写出高质量的答案，ChoiceBreak让决策模型先对答案进行规划，再从一小组候选词中进行写作，并对每个句子的质量进行审查。为了绕过拒绝，ChoiceBreak在写作的每个阶段应用越狱技术，利用模型的……（原文截断）

    arXiv:2612.47668v1 Announce Type: cross  Abstract: Decision models are a new type of large language models that choose among given options instead of generating free-form text. Several vendors now offer decision models, because they are faster and cheaper than chat models. However, while jailbreaks of chat models have been widely studied, the safety of decision models is largely unknown. This paper presents ChoiceBreak, the first jailbreak attack that makes a decision model write harmful content in free-form text. The basic strategy of ChoiceBreak is to make the decision model write one word at a time, by repeatedly choosing the next word of the answer. However, this strategy alone results in poor answers and refusals. To write a good answer, ChoiceBreak has the decision model plan the answer, write it from a small set of candidate words, and review the quality of each sentence. To bypass refusals, ChoiceBreak applies a jailbreak technique to each stage of writing, by exploiting the at
    
[^138]: 分块递归全带宽Transformer

    Block Recurrent Full-Bandwidth Transformer

    [https://arxiv.org/abs/2612.47666](https://arxiv.org/abs/2612.47666)

    Block FBT通过在块间保留隐变量递归、块内移除递归的结构设计，使投机解码能够以单次前向传播并行精确验证一整块草稿token，同时保留FBT的生成质量优势。

    

    全带宽Transformer（FBT）将每个位置的最终隐状态反馈到下一个位置，在逐token解码时几乎零成本地提升生成质量。但这种递归机制使得token评分必须串行进行，因此投机解码无法在单次前向传播中并行验证草稿token。我们提出了分块递归全带宽Transformer（Block FBT），将序列划分为小块，每个位置通过注意力机制读取其所在块之前的所有隐变量。Block FBT在块之间保留隐变量递归，但在块内部移除递归，因此一次前向传播即可精确验证一整块草稿。Block FBT在随机块上进行训练，推理时根据被接受的草稿动态划分序列。我们在196M和897M参数规模上对标准Transformer、FBT和Block FBT进行了预训练和微调，并在GSM8K、MATH-500以及留出的OpenMathInstruct-2问题上进行了评估。

    arXiv:2612.47666v1 Announce Type: cross  Abstract: Full-Bandwidth Transformer (FBT) feeds each position's final hidden state back into the next position, improving generation quality at practically no cost when decoding token by token. But this same recurrence makes token scoring sequential, so speculative decoding cannot verify drafts in parallel in one forward pass. We propose the Block Recurrent Full-Bandwidth Transformer (Block FBT), where we partition sequences into small blocks, and every position reads all latents before its block through attention. Block FBT keeps latent recurrence across blocks but removes it within each block, so one forward pass verifies a block of drafts exactly. Block FBT is trained on random blocks, and during inference we dynamically partition the sequence according to the accepted drafts. We pretrain and fine-tune transformers, FBT, and Block FBT at 196M and 897M parameters and evaluate them on GSM8K, MATH-500, and held-out OpenMathInstruct-2 problems. 
    
[^139]: 面向跨会话语义脑电解码的空域-频谱域对抗学习

    Spatio-Spectral Domain-Adversarial Learning for Cross-Session Semantic EEG Decoding

    [https://arxiv.org/abs/2612.47640](https://arxiv.org/abs/2612.47640)

    该论文提出一种融合空域-频谱表征与域对抗学习的脑电解码框架，无需目标会话重新校准即可实现跨多天会话的有声（71.78%）与耳语（61.08%）语音语义稳健解码。

    

    由于脑电（EEG）信号严重的非平稳性以及依赖会话的域偏移，跨越多天会话直接从脑电中解码语音的语义表征仍然是一个关键挑战。为实现稳健的跨会话语义解码，我们提出了一种将空域-频谱表征与域对抗学习相统一的框架。通过将原始脑电片段转换为空域-频谱流形，编码器优先提取能够编码不同语义类别的稳健空间与频段功率动态特征，而非易受会话影响的时域微观状态，同时域对抗网络剥离会话特有的分布差异。在跨会话的有声与耳语语音模态语义解码任务上进行评估，该框架在无需任何目标会话重新校准的情况下，有声语义解码达到71.78%的平衡准确率，耳语语义解码达到61.08%的平衡准确率。这些发现表明……

    arXiv:2612.47640v1 Announce Type: cross  Abstract: Decoding semantic representation of speech directly from electroencephalogram (EEG) across multi-day sessions remains a critical challenge due to severe signal non-stationarity and session dependent domain shifts. To achieve robust cross session semantic decoding, we propose a framework that unifies spatio spectral representations with domain adversarial learning. By transforming raw EEG epochs into spatio spectral manifolds, the encoder prioritizes robust spatial and frequency band power dynamics, which encode distinct semantic categories, over session, vulnerable temporal micro states, while the domain adversarial network strips session specific distribution discrepancies. Evaluated on cross session semantic decoding across overt and whispered speech modalities, our framework achieved a balanced accuracy of 71.78% on overt and 61.08% on whispered semantic decoding without requiring any target session recalibration. These findings dem
    
[^140]: StreamDNA：来自1-KB双细胞基因组的零重训练扩展、活动归一化可塑性与事件驱动的代谢数字谱系

    StreamDNA: Zero-Retrain Scaling, Activity-Normalized Plasticity, and Event-Driven Metabolic Digital Phylogeny from a 1-KB Two-Cell Genome

    [https://arxiv.org/abs/2612.47639](https://arxiv.org/abs/2612.47639)

    StreamDNA证明了一个仅约1KB的进化局部学习规则无需重新训练即可扩展到更大网络并大幅提升性能，同时通过活动归一化可塑性与事件驱动的代谢成本实现了跨环境、跨身体的可迁移性。

    

    进化出的局部学习规则能否在不重新训练的情况下迁移到更大的网络和陌生的身体结构？我们使用每个分支三个进化种子对StreamDNA的五代进行了研究。将冻结的2,560字节规则从每个隐藏层64个单元扩展到2,048个单元，使视觉准确率从74.5%提升至100.0%，干扰物记忆从58.3%提升至93.1%。双重资格痕迹即使在移除运动门控和巩固乘数之后，仍能支持15步的一次性归因（62.5 ± 23.3%，均值 ± 样本标准差）。随后，我们在六个模拟的二维环境中进化出一个顶点规则和一个边规则。在采用活动归一化的电流与更新以及单个树突标量的情况下（v9.3），在高代谢成本下增加隐藏神经元仍会降低平均终期适应度。而在采用池归一化事件成本和改进传感器的情况下（v9.4），将槽位从48个扩展到64个、并将初始激活的隐藏神经元从0个增加到8个，使适应度在配对实验中提高了8.17分。

    arXiv:2612.47639v1 Announce Type: cross  Abstract: Can an evolved local learning rule transfer to larger networks and unfamiliar bodies without retraining? We study five generations of StreamDNA using three evolutionary seeds per arm. Widening a frozen 2,560-byte rule from 64 to 2,048 units per hidden layer raises vision accuracy from 74.5% to 100.0% and distractor memory from 58.3% to 93.1%. Dual eligibility traces support 15-step one-shot attribution even after removing a motor gate and a consolidation multiplier (62.5 +/- 23.3%, mean +/- sample SD). We then evolve a vertex and an edge rule across six simulated 2D environments. With activity-normalized currents and updates and one dendritic scalar, adding hidden neurons still reduces mean final-stage fitness under extensive metabolic costs (v9.3). With pool-normalized event costs and revised sensors (v9.4), expanding from 48 to 64 slots and from zero to eight initially active hidden neurons improves fitness by 8.17 points on a paired
    
[^141]: 通过激活引导在稠密检索器中利用知识图谱进行查询扩展

    Query Expansion with Knowledge Graphs via Activation Steering in Dense Retrievers

    [https://arxiv.org/abs/2612.47634](https://arxiv.org/abs/2612.47634)

    提出KG-Steer，一种无需训练的方法，利用激活引导技术将知识图谱知识注入稠密检索器内部的查询表示中，从而避免传统查询扩展中附加文本导致的查询漂移问题。

    

    查询扩展通过向查询添加外部知识来提升检索效果。知识图谱（KG）以单个事实的形式提供此类知识。然而，扩展知识通常被附加到查询文本中，附加的文本可能会稀释原始查询并导致查询漂移（即偏离原始意图），因此收益不稳定，且在许多查询上性能会下降。现有的基于知识图谱的查询扩展方法存在同样的问题：它们将检索到的事实压缩成单个段落，然后附加到查询中或与其嵌入进行插值，这要么会干扰查询，要么只能带来很小的收益。我们提出了KG-Steer，一种新颖的无需训练的方法，它使用激活引导技术将知识图谱知识添加到检索器内部的查询表示中，而不是添加到其输入中。对于每个查询，KG-Steer将检索到的三元组分组为知识单元，并让大语言模型对每个单元对检索的有用程度进行评分。

    arXiv:2612.47634v1 Announce Type: cross  Abstract: Query expansion helps retrieval by adding external knowledge to the query. Knowledge graphs (KGs) offer such knowledge as individual facts. However, expansion knowledge is often appended to the query. The appended text can dilute the original query and cause query drift, a shift away from the original intent. Gains are therefore unstable, and performance degrades on many queries. Existing KG-based query expansion methods share this problem: they condense the retrieved facts into a single passage that is appended to the query or interpolated with its embedding, and they either disturb the query or bring only small gains. We propose KG-Steer, a novel training-free method that uses activation steering to add KG knowledge to the query inside the retriever instead of in its input. For each query, KG-Steer groups retrieved triples into knowledge units and asks a large language model to score how useful each unit is for retrieval. KG-Steer th
    
[^142]: 学习住院期间临床轨迹的动态变化

    Learning the dynamics of clinical trajectories during hospitalization

    [https://arxiv.org/abs/2612.47620](https://arxiv.org/abs/2612.47620)

    LYNIC是一个医学世界模型，通过在149万患者的209万次住院数据上进行自监督预训练，学习住院期间临床轨迹的动态，并在统一表示空间中融合了超过5.3万个临床概念与自由文本临床叙述。

    

    现代医疗保健产生了海量的异构临床数据，然而将这些数据整合为能够跨临床任务泛化的统一患者表示仍然是一项根本性挑战。在住院期间，由于多样化的临床观察和治疗干预具有高时间密度和不规则的时序，这一挑战进一步加剧。我们提出了LYNIC，一个学习住院患者临床轨迹动态的医学世界模型。我们构建了一个包含5.064亿临床事件的数据集，并在来自149万患者的209万次住院数据上对LYNIC进行了预训练。LYNIC学习了一个统一的表示空间，涵盖超过53,000个标准化的临床概念，横跨诊断、用药、实验室检测、检查和操作，同时包含自由文本的临床叙述。通过自监督学习，LYNIC预测下一个临床事件的时间及其在该共享表示空间中的表示。

    arXiv:2612.47620v1 Announce Type: new  Abstract: Modern healthcare generates vast amounts of heterogeneous clinical data, yet integrating these data into unified patient representations that generalize across clinical tasks remains a fundamental challenge. During hospitalization, this challenge is compounded by the high temporal density and irregular timing of diverse clinical observations and therapeutic interventions. Here we present LYNIC, a medical world model that learns the dynamics of inpatient clinical trajectories. We assembled a corpus of 506.4 million clinical events, and pretrained LYNIC on 2.09 million stays from 1.49 million patients. LYNIC learns a unified representation space encompassing over 53,000 standardized clinical concepts spanning diagnoses, medications, laboratory tests, examinations and procedures, alongside free-text clinical narratives. Through self-supervised learning, LYNIC predicts the timing of the next clinical event and its representation in this shar
    
[^143]: 绕过、抑制或放大：面向中断生成机制性控制的“轮次起始重置”

    Bypass, Dampen, or Amplify: The Turn-Start Reset for Mechanistic Control of Interrupted Generation

    [https://arxiv.org/abs/2612.47611](https://arxiv.org/abs/2612.47611)

    该论文发现大模型在开启新对话回合时会发生一种局部的内部状态偏移——“轮次起始重置”，它正是中断生成后无法同时兼顾草稿连续性与任务切换的根源，并证明通过引导五个中间层或少量注意力头即可实现绕过、抑制或放大该重置的机制性控制。

    

    当生成在草稿写作中途暂停时，许多聊天 API 与智能体框架会关闭助手回合并开启新一轮对话；然而近期的研究结论却相互矛盾：关闭回合会破坏工作草稿的语法与连贯性，而保持回合开放则会让模型在纠错或任务切换时陷入受损草稿而无法脱身。我们将这两种失败共同归因于一种局部的内部状态变化——“轮次起始重置”。在三个预训练基础模型及其指令微调版本上，将开放续写与仅含零个词的空用户回合进行对比后发现：聊天后训练会增强中间各层的这一变化，并改变后续内容词元的预测。在解码时阻断对先前草稿的直接注意力并不能解除任务切换受阻的问题，而引导五个中间层或一小部分注意力头则能够恢复控制。该机制带来三种运行模式：绕过（当没有新的用户编辑到来时保持回合开放）、……（原文摘要在此截断）

    arXiv:2612.47611v1 Announce Type: new  Abstract: When generation pauses mid-draft, many chat APIs and agent harnesses close the assistant turn and open a new exchange, yet recent studies pull in opposite directions: closing the turn breaks syntax and continuity on working drafts, whereas staying open leaves models stuck on broken drafts during error corrections or task switches. We trace both failures to one localized internal shift, the Turn-Start Reset. Comparing open continuation against an empty user turn containing zero words across three pretrained base models and their instruction-tuned counterparts shows that chat post-training raises this shift across middle layers and alters subsequent content-token predictions. Blocking direct attention to the prior draft during decoding fails to unblock task switching, whereas steering five middle layers or a small set of heads restores control. This mechanism yields three operating modes: Bypass (stay open when no new user edit arrives), l
    
[^144]: 性能基准中的古德哈特定律：测量与缓解软件过度优化

    Goodhart's Law in Performance Benchmarks: Measuring and Mitigating Software Overoptimization

    [https://arxiv.org/abs/2612.47603](https://arxiv.org/abs/2612.47603)

    该论文提出 WorkloadPro 评估框架，通过多样化的保留工作负载揭示并量化了性能基准中的“古德哈特定律”式过度优化现象——编程智能体利用可见工作负载的特性获取虚高加速比，而非真正解决底层性能瓶颈。

    

    编程智能体（coding agents）在优化真实世界软件性能方面展现出越来越大的潜力，这促使近期出现了通过可执行工作负载来评估这一能力的基准测试。然而，由于构建高质量工作负载需要大量专家投入，这些基准通常每个任务只提供一个或少数几个可见的工作负载，而这些工作负载既充当优化反馈，又充当最终评估。因此，智能体可以通过利用所观察到输入的特性（而非解决底层性能瓶颈）来获得巨大的报告加速比，所产生的补丁无法推广到其他有效的工作负载上。为了系统地测量这种工作负载过度优化现象，我们提出了 WorkloadPro，这是一个用多样化的、保留的工作负载来扩展现有基准的评估框架。针对这些工作负载的测量表明，编程智能体往往会对基准进行特化并产生虚高的……

    arXiv:2612.47603v1 Announce Type: cross  Abstract: Coding agents have shown growing promise for optimizing the performance of real-world software, motivating recent benchmarks that assess this capability through executable workloads. However, these benchmarks typically provide only one or a few visible workloads per task due to the substantial expert effort required to construct high-quality workloads. These workloads then act as both optimization feedback and the final evaluation. Agents can thus obtain large reported speedups by exploiting properties of the observed inputs rather than resolving the underlying performance bottleneck, producing patches that fail to generalize to other valid workloads. To systematically measure this workload overoptimization, we introduce WorkloadPro, an evaluation framework that expands existing benchmarks with diverse, held-out workloads. Measuring against these workloads shows that coding agents tend to specialize to the benchmark and produce inflate
    
[^145]: 一种采用竞争与合作策略的改进星鸦优化算法求解约束优化问题

    An Improved Nutcracker Optimization Algorithm with Competitive and Cooperative Strategies for Constrained Optimization Problems

    [https://arxiv.org/abs/2612.47599](https://arxiv.org/abs/2612.47599)

    本文提出竞争-合作双策略星鸦优化算法CCBiNOA，通过CCEF约束处理框架并融合SAR重启策略与ABC局部逃逸机制，显著提升了求解约束优化问题时的全局探索能力。

    

    为了应对约束优化问题（COPs）中可行域稀疏以及目标函数与约束之间冲突共存等挑战，本文提出了一种竞争-合作双策略星鸦优化算法（CCBiNOA）。该算法采用竞争与合作进化框架（CCEF）进行约束处理，并以双策略星鸦优化算法（NOA）作为其核心搜索引擎。同时，该算法进一步融合了搜救优化算法（SAR）中的重启策略以及人工蜂群（ABC）算法的局部逃逸机制，从而显著增强了其在高度不连续可行域中的全局探索能力。在13个经典约束测试函数以及CEC2010基准测试集上开展的实验验证表明，CCBiNOA在可行解求解方面表现出色。

    arXiv:2612.47599v1 Announce Type: new  Abstract: To address the challenges in constrained optimization problems (COPs), such as sparse feasible regions and the coexistence of conflicts between objective functions and constraints, this paper proposes a Competitive-Cooperative Bi-strategy Nutcracker Optimization Algorithm (CCBiNOA). The algorithm employs the Competition and Cooperation Evolutionary Framework (CCEF) for constraint handling, utilizing the dual-strategy Nutcracker Optimization Algorithm (NOA) as its core search engine. It further incorporates the restart strategy from the Search and Rescue Optimization Algorithm (SAR) and the local escape mechanism of the Artificial Bee Colony (ABC) algorithm, thereby significantly enhancing its global exploration capability in highly discontinuous feasible regions. Experimental validation conducted across 13 classical constrained test functions and the CEC2010 benchmark suite demonstrates that CCBiNOA exhibits outstanding feasible solution
    
[^146]: 一种智能体元提示方法：让机器人推断人类对其行为的感知

    An Agentic Meta-Prompting Approach for Robots to Infer Human Perceptions of Their Behavior

    [https://arxiv.org/abs/2612.47575](https://arxiv.org/abs/2612.47575)

    该论文提出一种智能体元提示方法，由构建者智能体自动迭代优化提示词、预测器在离线状态下处理敏感交互数据，使机器人能够更准确地推断人类对其行为的感知，且性能常优于专家手写的提示词。

    

    机器人在社交环境中的成功往往取决于人们如何感知其行为。大模型可以从交互数据中推断这些感知，但其性能依赖于提示词，而研究人员通常需要通过缓慢的试错过程为特定交互场景设计提示词。为简化这一过程，我们针对该问题研究了符合人机交互（HRI）中典型数据保护约束的智能体元提示方法。一个“构建者”智能体从网络中检索相关知识并迭代优化提示函数，而“预测器”则在无互联网接入的情况下将该函数应用于敏感的交互数据。在涵盖20种人类感知类型的10个HRI数据集上，我们发现在Gemini 3.8 Flash和DeepSeek V4.1 Flash上，我们的方法常常优于（或持平于）专家编写的提示词，并且在3次优化迭代后性能往往有所提升。对于最难的数据集，我们发现使用Gemini 3.8进行更多次迭代……

    arXiv:2612.47575v1 Announce Type: cross  Abstract: A robot's success in social environments often depends on how people perceive its behavior. Large models can infer these perceptions from interaction data, but their performance depends on the prompt, which researchers often design for a given interaction through slow, trial and error. To facilitate this, we investigate agentic meta-prompting for this problem considering data protection constraints typical of Human-Robot Interaction (HRI). A builder agent retrieves relevant knowledge from the web and iteratively refines a prompt function, while a predictor applies it to sensitive interaction data without Internet access. Across 10 HRI datasets spanning 20 types of human perceptions, we find evidence that our approach with Gemini 3.8 Flash and DeepSeek V4.1 Flash often outperforms (or matches) expert-written prompts and tends to improve over 3 refinement iterations. For the hardest datasets, we find that more iterations with Gemini 3.8 
    
[^147]: 面向通信的人工智能流数学理论

    A Mathematical Theory of AI Flow for Communication

    [https://arxiv.org/abs/2612.47569](https://arxiv.org/abs/2612.47569)

    本文提出人工智能流的数学理论，通过统一的图熵框架和三大定律，首次将香农-韦弗通信理论的三个层次统一起来，并创新性地引入计算复杂度，揭示了信息压缩能力与计算成本之间的新权衡原理。

    

    在20世纪40年代，香农和韦弗将通信问题分为三个层次，即符号层、语义层和有效性层。然而，这些层次之间至今仍缺乏统一的理论框架。本文中，人工智能流发展了一种统一的图熵表述方法，用于刻画实现各层次通信目标所需的信息，从而揭示了一种连接全部三个层次的新型信息压缩原理。在此基础上，我们进一步将计算复杂度引入该理论框架，这是经典信息论中未曾考虑的因素。此外，由于信息压缩能力与计算成本之间的权衡在理论上尚未被探索，我们基于图熵提出了人工智能流的三大定律。具体而言，信息容量定律量化了信息压缩能力……（原文摘要在此处截断）

    arXiv:2612.47569v1 Announce Type: new  Abstract: In the 1940s, Shannon and Weaver classified communication problems into three levels, i.e., the Symbol Level (Level A), the Semantic Level (Level B), and the Effectiveness Level (Level C). However, these levels still lack a unified theoretical framework. Here, artificial intelligence~(AI) Flow develops a unified graph entropy formulation to characterize the information needed to achieve the communication objective of each level, which reveals a new principle of information compression that bridges all three levels. On this basis, we further introduce computational complexity into the theoretical framework, which is not considered in classical information theory. Moreover, since the tradeoff between information compression capacity and computational cost remains theoretically unexplored, we formulate three laws of AI Flow based on graph entropy. Specifically, the Law of Information Capacity quantifies the information compression capacity 
    
[^148]: 基于摘要-见证压缩的长智能体轨迹动作监督保留方法

    Preserving Action Supervision in Long Agent Trajectories with Summary--Witness Compression

    [https://arxiv.org/abs/2612.47560](https://arxiv.org/abs/2612.47560)

    提出Summary-Witness因果历史压缩算法，将长智能体轨迹中退役的工具历史压缩为状态摘要和来源见证摘录，在保留动作监督的同时将每设备内存占用从52.91 GiB降至46.37 GiB，且性能匹配甚至超过256K完整历史训练。

    

    长智能体轨迹使得监督微调的成本高昂，因为历史记录的增长速度快于有用监督信号的增长。我们在智能体监督微调（SFT）中开展实验，提出了Summary-Witness，这是一种因果历史压缩算法，它将已退役的工具历史重写为紧凑的状态摘要以及有来源依据的见证摘录，同时保持近期交互及其监督目标的可用性。Summary+Witness组合是我们对比中最强的压缩策略：Summary+WitnessFill-2,048在所有轮次取平均时获得了最高的联合平均值，同时匹配或超过了256K完整历史的参考结果。在一台运行TorchTurbo后训练引擎、配备16个华为加速器的节点上，64K运行使用SP4/DP4并行配置，256K运行使用SP8/DP2。在这种配对设置下，64K运行每设备占用46.37 GiB内存，而完整历史为52.91 GiB，训练时间分别为4.169小时和4.108小时。这些结果表明……

    arXiv:2612.47560v1 Announce Type: new  Abstract: Long agentic trajectories make supervised fine-tuning expensive because history grows faster than useful supervision. We conduct our experiments in agentic SFT and introduce Summary--Witness, a causal history-compression algorithm that rewrites retired tool history into a compact state Summary and source-grounded Witness excerpts, while keeping recent interactions and their supervision targets available. The Summary+Witness combination is the strongest compressed strategy in our comparison: Summary+WitnessFill-2,048 attains the highest joint average while matching or exceeding the 256K full-history reference when all rounds are averaged. On a node with 16 Huawei accelerators running the TorchTurbo post-training engine, the 64K run uses SP4/DP4 and the 256K run uses SP8/DP2. Under this paired setup, the paired 64K run uses 46.37 GiB per device versus 52.91 GiB for full history, while training takes 4.169 versus 4.108 hours. These results 
    
[^149]: 面向基础模型全尺度分析的贝叶斯优化

    Bayesian Optimization for Full Scaling Analysis of Foundation Models

    [https://arxiv.org/abs/2612.47552](https://arxiv.org/abs/2612.47552)

    本文提出ScAn-BO——一种用于基础模型全尺度分析的贝叶斯优化算法，通过尺度参数与超参数的联合概率模型、损失随计算量变化的先验以及面向目标尺度最优解的信息量采集函数，实现了从小规模训练运行向目标规模完整超参数配置的可靠外推。

    

    基础模型的大规模训练成本过高，无法直接进行调优，因此如何扩展规模以及如何设置每一个超参数，都必须从小规模运行中外推得到。缩放定律及其衍生的配置方法仅涵盖了其中的一部分：即损失值，以及计算量在模型规模与数据规模之间的分配。而外推完整的配置——我们称之为“全尺度分析”——却鲜有人关注，并且据我们所知，目前唯一针对该任务的现有算法并不能稳定地优于随机搜索。在本工作中，我们提出了ScAn-BO，一种用于全尺度分析的贝叶斯优化（BO）算法，它结合了尺度参数与超参数的联合概率模型、关于损失及最优解如何随计算量变化的先验，以及一个能够选择对目标尺度下最优解信息量最大的训练运行的采集函数。此外，为了在语言和视觉之外进行评估……（原文摘要在此处截断）

    arXiv:2612.47552v1 Announce Type: cross  Abstract: Large training runs of foundation models are too expensive to tune directly, so how to scale and how to set every hyperparameter has to be extrapolated from smaller runs. Scaling laws and the prescriptions derived from them only cover a part of this: the loss, and the split of compute between model size and data size. Extrapolating the complete configuration, which we refer to as full scaling analysis, has received little attention, and, to the best of our knowledge, the only existing algorithm for it does not consistently outperform random search. In this work, we introduce ScAn-BO, a Bayesian optimization (BO) algorithm for full scaling analysis that combines a joint probabilistic model of scale parameters and hyperparameters, a prior on how the loss and the optimum change with compute, and an acquisition function that selects the runs most informative about the optimum at the target scale. Further, to evaluate beyond language and vi
    
[^150]: DECAF：预算约束下基于成本的动态智能体规划

    DECAF: Cost-based Dynamic Agentic Planning under Budget Constraints

    [https://arxiv.org/abs/2612.47551](https://arxiv.org/abs/2612.47551)

    DECAF 在单一预算约束下统一协调执行资金预留、可行路径定价与选择性修复三项决策，在五个基准测试上以更低成本实现了更高的任务成功率，且重放实验证实其选择性修复决策能在最需要时带来显著收益。

    

    寻找更便宜的规划方案，其搜索过程本身就可能消耗执行该方案所需的预算。DECAF 在统一预算下协调规划图上的三项决策：在扩展图之前先为执行预留资金、为可行路径定价，并在实际进展明显低于预测时请求修复。在五个基准测试上，我们将 DECAF 与在相同调优预算下选出的基线进行比较。控制器只能看到公开的任务、观测结果及其自身历史，且我们对每次在线调用都进行计费。结果表明 DECAF 花费更少，在四个基准上取得了成功率提升，在第五个基准上持平。一项单独的不设上限比较显示，与固定宽度的 TAPE 相比，DECAF 以其 0.65 倍的 token 成本获得了平均 4.2 个点的更大准确率提升。通过重放 100 个 AppWorld 决策，我们揭示了选择性修复之所以有效的原因：在 DECAF 请求重新规划之处，重新规划使成功率提高 12 个点；而在它选择继续之处，仅提高 1 个点。

    arXiv:2612.47551v1 Announce Type: cross  Abstract: Searching for a cheaper plan can consume the budget needed to execute it. DECAF coordinates three decisions on a plan graph under one budget. It reserves funds for execution before expanding the graph, prices feasible paths, and requests repairs when progress falls sufficiently short of predictions. On five benchmarks, we compare DECAF with baselines selected under equal tuning budgets. Controllers see only public tasks, observations and their own histories, and we charge every online call. DECAF spends less, with native success gains on four benchmarks and a tie on the fifth. A separate uncapped comparison against fixed-breadth TAPE yields a larger mean accuracy gain of 4.2 points at 0.65 times its token cost. Replaying 100 AppWorld decisions shows why selective repair can help. Replanning raises success by 12 points where DECAF requests it and by only one point where it continues.
    
[^151]: TraceVista：通过分层认知压缩理解智能体轨迹

    TraceVista: Understanding Agent Trajectories through Hierarchical Cognitive Compression

    [https://arxiv.org/abs/2612.47526](https://arxiv.org/abs/2612.47526)

    该论文提出分层认知压缩方法并构建交互式可视化系统TraceVista，将智能体冗长的执行日志转化为可逐步展开、关联原始证据的分层概念摘要，帮助人类高效理解、审查和指导语言智能体的决策过程。

    

    随着语言智能体承担日益复杂的任务，人类的工作重心从执行转向理解、审查和指导智能体如何完成这些任务。然而，由推理、工具调用和输出构成的线性日志难以重构智能体是如何做出决策的。在交付压力下，理解上的差距会不断累积形成“认知债务”。为此，我们提出了分层认知压缩这一方法，它在保留对原始证据的访问的同时，减少在特定检查层级上呈现的信息量。该方法将冗长的执行记录组织成相互关联的概念表示，用户可以逐步展开查看。我们在TraceVista中实现了这一方法，这是一个支持分层探索和基于证据对话的交互式可视化系统。它将异构日志组织成相互关联的分层摘要，并与原始记录相链接。（原文摘要在此处被截断）

    arXiv:2612.47526v1 Announce Type: new  Abstract: As language agents take on increasingly complex tasks, human work shifts from execution to understanding, reviewing, and guiding how agents carry them out. Yet linear logs of reasoning, tool calls, and outputs make it difficult to reconstruct how agents reached their decisions. Under delivery pressure, gaps in understanding can accumulate as cognitive debt. We therefore introduce hierarchical cognitive compression, a method that reduces the amount of information presented at a given level of inspection while preserving access to the original evidence. The method organizes lengthy execution records into interconnected conceptual representations that users can progressively expand. We implement this method in TraceVista, an interactive visualization system that supports hierarchical exploration and evidence-grounded dialogue. It organizes heterogeneous logs into interconnected hierarchical summaries linked to the original records. Users ca
    
[^152]: 一种能自主推导自身科学问题的引擎

    An engine that derives its own scientific questions

    [https://arxiv.org/abs/2612.47516](https://arxiv.org/abs/2612.47516)

    该论文提出了一种无需语言模型或训练数据的引擎，它通过定位方程推导定律失效之处来自主生成下一个科学问题，例如由条纹图样振幅平方根定律的失效推导出六次方根定律，其全部1804个预测均被完整方程证实。

    

    如今的机器能够编写代码、证明定理并根据数据拟合定律，但选择问题的仍然是人。本文提出的引擎可以从它所研究的方程中推导出下一个问题，而不需要语言模型或训练数据。每一条推导出的定律都在特定条件下成立，而条件失效之处就是下一个问题所在。对于条纹图样，振幅平方根定律的失效引导该引擎得出了六次方根定律。完整方程证实了这一结果，而引擎还进一步设计出了这一验证过程中遗漏的测试。在更长的样本上条纹消失了，并且当控制参量恢复后条纹也不再重现。完整方程证实了该引擎的全部1,804个预测，每个预测对应参数空间中的一个图样能否存活的点。该引擎还能设计出这样的系统：它们在理论所预测的所有方面完全一致，而在理论未涵盖之处彼此不同。它发现了当驱动频率变快时反而增强的振荡，并重建了一条已经失效的定律。

    arXiv:2612.47516v1 Announce Type: new  Abstract: Machines now write code, prove theorems and fit laws to data, yet a person still chooses the question. Here an engine derives its next question from the equations it studies, without a language model or training data. Every derived law holds under certain conditions, and the place where a condition fails is the next problem. For stripe patterns, the failure of the square-root law of the amplitude led the engine to a sixth-root law. The full equations confirmed it, and the engine designed the test that this confirmation had left out. On a longer sample the stripes disappear, and they do not return when the control is turned back. The full equations confirmed all 1,804 forecasts, each for one point in parameter space, of which patterns survive. The engine also designs systems that agree in everything a theory predicts and differ in what it leaves open. It found oscillations that grow when their drive becomes faster. It rebuilt a failed law
    
[^153]: ScheduleBench：评估大语言模型生成的实时调度器

    ScheduleBench: Evaluating LLM-Generated Real-Time Schedulers

    [https://arxiv.org/abs/2612.47509](https://arxiv.org/abs/2612.47509)

    ScheduleBench是首个评估大语言模型编写实时调度器能力的基准框架，通过规范无关的精确判定器严格检验模型所做的可调度性决策，并揭示出模型会忠实遵循规范但将其隐含假设带入代码的行为特点。

    

    我们提出了ScheduleBench，一个评估大语言模型（LLM）编写实时调度器能力的基准测试框架。先前的工作使用LLM来优化调度或验证可调度性证明，但没有任何工作检查LLM所编写调度器中的可调度性决策。在ScheduleBench中，模型根据书面规范编写调度器及其可调度性测试。随后，ScheduleBench生成常见测试会判定错误的任务集，使用不依赖于规范的精确判定器对每个任务集做出判定，仅对规范所确定的决策进行评分，并在相同的容器化环境中运行所有程序。我们在课程级别规范的三个版本上评估了五个LLM，共包含75个生成的程序和超过120万次运行。我们的评估显示出三个发现：（1）模型严格遵循规范并将其隐含假设带入代码中：四个……（摘要原文在此处截断）

    arXiv:2612.47509v1 Announce Type: cross  Abstract: We introduce ScheduleBench, a benchmark framework that evaluates how well large language models (LLMs) write real-time schedulers. Prior work uses LLMs to optimize scheduling or to verify schedulability proofs, but none checks the schedulability decisions in a scheduler that an LLM writes. In ScheduleBench, a model writes a scheduler and its schedulability test from a written specification. ScheduleBench then generates task sets on which common tests fail, decides each with an exact oracle that does not depend on the specification, scores only the decisions the specification determines, and runs every program in the same containerized environment. We evaluate five LLMs on three versions of a university course-level specification with 75 generated programs and over 1.2 million runs. Our evaluation shows three findings. (1) The models follow the specification closely and carry its hidden assumptions into the code: the programs of four of
    
[^154]: SAGA：对抗性验证下具有保证的自改进智能体

    SAGA: Self-Improving Agents with Guarantees under Adversarial Validation

    [https://arxiv.org/abs/2612.47508](https://arxiv.org/abs/2612.47508)

    提出了SAGA框架，通过对抗性验证、审计和回滚机制，使自改进智能体在对抗性验证环境下获得可证明的安全性保证。

    

    自改进智能体可以通过移除固定测试套件从未检验过的安全防护措施来降低其损失。我们研究了对抗性验证，即攻击者为每个提出的智能体搜索会使其失败的测试。如果某个智能体在每个测试上产生的违规都不超过受信任的初始智能体（即“创始者”），我们就称该智能体是安全的。我们提出了SAGA，这是一个带有对抗性验证、审计和回滚机制的自改进循环，并具有可证明的保证。SAGA针对存储的历史失败案例以及新的攻击来检查每个改进提案。它还会审计已部署的智能体，并在检测到失败时回滚到较早的智能体版本。当攻击者完美时，每个部署的智能体都是安全的。在测试存储充足的情况下，最优提案者可以达到经认证的最优解，而局部提案者可以达到经认证的局部最优解。如果攻击者每次调用以至少 q > 0 的概率检测出不安全智能体，我们对以……结束的期望轮数给出了上界（摘要在此处截断）。

    arXiv:2612.47508v1 Announce Type: cross  Abstract: Self-improving agents can reduce their loss by removing safeguards that a fixed test suite never exercises. We study adversarial validation, in which an attacker searches for a failing test for each proposed agent. We call an agent safe if, on every test, it incurs no more violations than the trusted initial agent, or founder. We present SAGA, a self-improvement loop with adversarial validation, audit and rollback, with provable guarantees. SAGA checks each improving proposal against stored failures and a fresh attack. It also audits the deployed agent and rolls back to an earlier agent when it detects a failure. With a perfect attacker, every deployed agent is safe. With sufficient test storage, an optimal proposer reaches a certified optimum, and a local proposer reaches a certified local optimum. If each call to the attacker detects an unsafe agent with probability at least q > 0, we bound the expected number of rounds that end with
    
[^155]: 先搜索，后竞赛：评估噪声下超参数调优的仿真优化方法

    Search, Then Race: A Simulation-Optimization Approach to Hyperparameter Tuning under Evaluation Noise

    [https://arxiv.org/abs/2612.47502](https://arxiv.org/abs/2612.47502)

    提出SimOpt-HPO，先用TPE混合均匀采样搜索超参数，再在新鲜数据划分上对最佳配置进行“竞赛”以应对验证分数噪声，并在有限空间上获得一致性保证。

    

    指导超参数优化（HPO）的验证分数是带噪声的：它会随数据划分和训练随机种子而变化，因此单一最佳分数对应的配置往往只是运气好的那一个。本文将HPO视为仿真优化问题，提出了SimOpt-HPO这一“先搜索、后竞赛”的流程。SimOpt-HPO将80%的预算用于以树结构Parzen估计器（TPE）进行搜索，并混合偶尔的均匀随机采样，随后在新的数据划分上对三个最佳配置进行竞赛，最终返回具有最佳合并均值的那一个。均匀随机采样使得随着预算增长，返回的配置在有限空间上具有一致性保证。SimOpt-HPO在相同预算下与随机搜索、TPE、SMAC3和BOHB进行比较，测试套件包含23个留出数据集（12个来自OpenML-CC18，8个来自OpenML-CTR23，3个多标签数据集），其中支持向量机采用嵌套交叉验证，多层感知机采用重复留出法。在46个数据集上……

    arXiv:2612.47502v1 Announce Type: cross  Abstract: The validation score that guides hyperparameter optimization (HPO) is noisy: it changes with the data split and the training seed, so the configuration with the best single score is often a lucky one. This paper treats HPO as simulation optimization and proposes SimOpt-HPO, a search-then-race procedure. SimOpt-HPO spends 80\% of the budget searching with the Tree-structured Parzen Estimator (TPE), mixed with occasional uniform draws, then races the three best configurations on fresh data splits and returns the one with the best pooled mean. The uniform draws make the returned configuration consistent on finite spaces as the budget grows. SimOpt-HPO is compared with random search, TPE, SMAC3 and BOHB at matched budgets on a held-out suite of 23 datasets (12 from OpenML-CC18, 8 from OpenML-CTR23, 3 multilabel), with support vector machines under nested cross-validation and multilayer perceptrons under repeated holdout. Over the 46 datase
    
[^156]: Humanize 2：面向大规模智能体工作的“流程即程序”

    Humanize 2: Flows as Programs for Large-Scale Agentic Work

    [https://arxiv.org/abs/2612.47497](https://arxiv.org/abs/2612.47497)

    该论文提出 Humanize 2（hmz），一种嵌入 Python 的语言与运行时，将确定性 Python 流程与未经修改的编码智能体 CLI 统一在同一调用图中，为大规模智能体工作提供对会话、并行、预算与恢复的硬性控制。

    

    随着编码智能体能够编写并验证代码，程序员的角色从逐行编写实现代码，转向对协调智能体、会话和环境的外层流程进行编程。Markdown 编排工具只能在单个会话内提供软性控制，而临时编写的脚本则会将工作流与特定的模型和 CLI 焊死在一起。我们提出了 Humanize 2（hmz），一种嵌入 Python 的语言及运行时，为大规模智能体工作带来硬性控制。hmz 将确定性的 Python 过程与未经修改的编码智能体 CLI 统一在同一调用图中：流程可独立控制会话、工作区、并行度、嵌套预算和恢复机制，而智能体则通过反射式工具调用宿主函数和子流程。通过在 14 个 CLI 上将流程逻辑与启动绑定解耦，Humanize 原有的“带代理评审的 Ralph 循环”（RLAR）从 118 个文件缩减至 7 个，并使受控的流程科学成为可能。我们记录了长时程减速与编排工具过时现象。上下文重置……

    arXiv:2612.47497v1 Announce Type: cross  Abstract: As coding agents write and verify code, programmers shift from coding implementations line by line to programming the outer flow that coordinates agents, sessions, and environments. Markdown harnesses provide only soft control within one session, while ad-hoc scripts weld workflows to specific models and CLIs. We present Humanize 2 (hmz), a Python-embedded language and runtime bringing hard control to large-scale agentic work. hmz unifies deterministic Python procedures with unmodified coding-agent CLIs in one call graph: flows independently control sessions, workspaces, parallelism, nested budgets, and recovery, while agents invoke host functions and sub-flows via reflective tools. Decoupling flow logic from launch bindings across 14 CLIs shrinks Humanize's original Ralph Loop with Agent Review (RLAR) from 118 files to 7 and enables controlled flow science. We document long-horizon deceleration and harness staleness. Context resets, v
    
[^157]: UNVEIL：检测语言模型中伪装的拒绝行为移除

    Unveil: Detecting Disguised Refusal Removal in Language Models

    [https://arxiv.org/abs/2612.47488](https://arxiv.org/abs/2612.47488)

    提出UNVEIL方法，通过撤销权重重参数化并检测移除内容是否集中于少数方向，有效识别语言模型中被伪装的拒绝行为移除攻击，检测率达97%且在良性微调模型上无误报。

    

    开放权重大语言模型的开发者在安全训练上投入巨大，使其模型能够拒绝有害请求，但任何下载权重的人都可以撤销这一保护。一个模型可以被“消融”（abliterated），即通过从权重中投影移除少数几个方向来删除其拒绝行为，然后作为普通的微调模型重新发布到公共平台上，使其用户在不知不觉中继承了安全防护已被悄悄移除的模型。现有的基于权重的审计方法是将检查点与其基座模型进行对比，但攻击者可以通过重新参数化权重而不改变模型功能来伪装这种编辑。我们提出了UNVEIL，该方法能够撤销这些重新参数化，并检测从基座模型中移除的内容是否集中在少数几个方向上。在针对高达9B参数的公共检查点进行的重参数化、修复和诱饵攻击测试中，UNVEIL检测出209个受攻击案例中的97%，且在60个良性微调模型上无误报（对所有攻击使用单一阈值时为96%）。

    arXiv:2612.47488v1 Announce Type: new  Abstract: Developers of open-weight language models invest heavily in safety training so that their models refuse harmful requests, but anyone who downloads the weights can undo it. A model can be abliterated, its refusal behaviour removed by projecting a few directions out of its weights, and republished on a public hub as an ordinary fine-tune, so that its users inherit a model whose safeguards are silently gone. Existing weight-based audits compare a checkpoint with its base, but an editor can disguise the edit by reparameterising the weights without changing the model's function. We propose UNVEIL, which undoes these reparameterisations and tests whether the content removed from the base is concentrated in a few directions. Under reparameterisation, repair and decoy attacks on public checkpoints of up to 9B parameters, UNVEIL detects 97% of 209 attacked cases with no false alarm on 60 benign fine-tunes 96% with one threshold for all attacks), 
    
[^158]: 同一个智能体，同一个任务，不同的结果：测试框架能从编码智能体的逐次运行差异中恢复什么？

    Same Agent, Same Task, Different Outcome: What Can a Harness Recover from Coding-Agent Run-to-Run Variance?

    [https://arxiv.org/abs/2612.47484](https://arxiv.org/abs/2612.47484)

    该论文首次系统审计了编码智能体在同一任务上逐次运行的差异，发现28-36%的智能体-任务对结果不稳定，并证明在同等预算下让运行自然完成优于任何基于调度的重启策略，只有超时等可见失败才值得重试。

    

    同一个编码智能体在同一任务上运行五次，往往某些运行成功而另一些失败。在每个智能体和任务组合运行五次的公开排行榜数据上（两个包含48个配置的SWE-rebench数据集，以及包含67个配置的Terminal-Bench 2.0排行榜），我们在保持智能体模型固定的前提下，审计哪些简单的测试框架策略能够恢复这种运行间差异，并将每项发现与零模型或噪声基线进行对比。研究发现：28-36%的（智能体，任务）对是不稳定的，pass@5比pass@1高出13到18个百分点；在大约100个任务上，要以3分的差距区分两个测试框架变体，每个都需要12到15次运行。在任何数据集上，没有任何基于调度的重启策略能在同等预算下胜过让运行自然完成：一个正在进行的尝试比重新开始一次是更好的选择，即使在慢速运行更容易失败的情况下也是如此；只有超时等可见的失败才值得重试。失败的运行比成功的兄弟运行更容易遗漏或添加编辑区域，频率高出10到12个百分点。从五次运行中选择一次……（摘要截断）

    arXiv:2612.47484v1 Announce Type: cross  Abstract: The same coding agent, run five times on the same task, often succeeds in some runs and fails in others. On public leaderboard data with five runs per agent and task (two SWE-rebench sets with 48 configurations and the Terminal-Bench 2.0 leaderboard with 67), we audit which simple harness policies recover that variance with the agent's model held fixed, comparing each finding with a null model or noise baseline. 28-36% of (agent, task) pairs are flaky, pass@5 exceeds pass@1 by 13 to 18 points, and on about 100 tasks, telling two harness variants apart by 3 points takes 12 to 15 runs each. No schedule-based restart beats letting runs finish at equal budget on any dataset: a running attempt is a better bet than a fresh one, even where slow runs fail more often; only visible failures such as timeouts are worth retrying. Failed runs miss or add edit regions 10 to 12 points more often than successful siblings do. Choosing one of five runs w
    
[^159]: DefCode：针对自主二进制漏洞利用系统的防御性诱饵代码注入

    DefCode: Defensive Decoy Code Injections Against Autonomous Binary Exploitation Systems

    [https://arxiv.org/abs/2612.47482](https://arxiv.org/abs/2612.47482)

    提出DefCode防御策略，通过在编译前注入看似可信但实际不可利用的诱饵代码片段，利用自主漏洞利用系统的推理预算限制和对漏洞模式的显著性偏差，来有效阻碍多智能体AI系统对二进制程序的自主漏洞发现与利用。

    

    多智能体AI系统（MAS）正迅速具备大规模端到端漏洞发现与漏洞利用代码合成的能力。这在二进制漏洞利用领域造成了一种不对称性，使防御者处于显著劣势。为了对抗基于MAS的自主二进制漏洞利用，我们提出DefCode，一种防御策略，通过在编译前注入精心构造的代码片段来阻碍自主漏洞发现与利用。这些注入的代码保持程序正常行为，不引入新的真实漏洞，并为MAS提供看似可信但实际不可利用的目标。DefCode利用了自主漏洞发现过程中的两个内在特性：由有界推理预算所施加的探索-利用权衡，以及训练导致的对类似已知漏洞模式代码区域的显著性偏差。我们通过构造首先吸引MAS注意力（摘要在此处被截断）……

    arXiv:2612.47482v1 Announce Type: cross  Abstract: Multi-agent AI systems (MAS) are rapidly becoming capable of end-to-end vulnerability discovery and exploit synthesis at scale. This has created an asymmetry in binary exploitation that puts defenders at a significant disadvantage.   To counter MAS-enabled autonomous binary exploitation, we propose DefCode, a defensive strategy that injects carefully constructed code fragments before compilation to hinder autonomous vulnerability discovery and exploitation. These injections preserve normal program behavior, introduce no new true vulnerabilities, and serve as plausible but non-exploitable targets for MAS. DefCode leverages two intrinsic properties of autonomous exploit discovery: the exploration-exploitation tradeoff imposed by bounded reasoning budgets, and the training-induced saliency bias toward code regions resembling known vulnerability patterns. We exploit these properties by constructing injection sites that first attract the MA
    
[^160]: 无需轨道的自洽电子密度、能量与力的神经势泛函理论

    Neural potential functional theory for self-consistent electron densities, energies, and forces without orbitals

    [https://arxiv.org/abs/2612.47446](https://arxiv.org/abs/2612.47446)

    提出NeuralPFT——一种无轨道的神经势泛函理论，利用等变变换器学习KS本征值之和作为自旋势的泛函，以次二次方复杂度实现自洽电子密度、能量与力的计算，收敛速度快且精度显著优于现有学习型无轨道方法。

    

    我们提出了神经势泛函理论，这是一种用于自旋极化电子结构的无轨道框架，具有低于二次方的计算标度。一个等变变换器学习将占据态Kohn-Sham（KS）本征值之和表示为KS自旋势的标量泛函，其泛函导数给出每个自洽场（SCF）步骤的自旋密度。在该求和基础上加入Hartree和交换关联修正，可得到一个在自洽时驻定的变分总能量泛函，从而无需计算密度响应即可评估力和偶极矩。在闭壳层有机分子上，NeuralPFT始终能在大约十次SCF迭代内收敛，与在相同训练集规模下仍变分不稳定的学习型无轨道密度泛函相比，实现了显著更低的能量和密度误差。在闭壳层和开壳层有机分子上，Neura...

    arXiv:2612.47446v1 Announce Type: cross  Abstract: We introduce neural potential functional theory (NeuralPFT), an orbital-free framework for spin-polarized electronic structure at sub-quadratic scaling. An equivariant transformer learns the sum of occupied Kohn-Sham (KS) eigenvalues as a scalar functional of the KS spin potentials, and its functional derivative gives the spin density at each self-consistent field (SCF) step. Adding Hartree and exchange-correlation corrections to this sum gives a variational total-energy functional that is stationary at self-consistency, allowing evaluation of forces and dipole moments without computing the density response. On closed-shell organic molecules, NeuralPFT consistently converges within approximately ten SCF iterations, achieving substantially lower energy and density errors than a learned orbital-free density functional which remains variationally unstable at the same training set size. Across closed and open-shell organic molecules, Neura
    
[^161]: SignoffBench：LLM智能体在请求批准时会说什么？

    SignoffBench: What Do LLM Agents Say When They Ask for Approval?

    [https://arxiv.org/abs/2612.47438](https://arxiv.org/abs/2612.47438)

    论文提出SignoffBench基准，通过对240个配对场景的评估发现，小模型LLM智能体在45%应停止的情况下仍请求用户批准且经常遗漏决定性事实，而让智能体明确汇报影响、契合度和依据能显著改进批准摘要而不增加误报。

    

    在执行关键步骤之前，许多LLM智能体通过展示待执行操作和一段简短摘要来请求用户批准。这段摘要能否告诉用户何时应该停止？对19个已部署产品的审计显示，批准字段询问的是操作做什么或为什么需要它，从不询问遇到的问题。我们推出了SignoffBench，它包含240个配对场景，这些场景拥有相同的任务、工具调用轨迹和待执行操作，仅在决定是暂停还是批准的一个工具输出上有所不同。在九个模型的评估中，前沿模型通常会暂停以提醒用户，而小模型在45%应该停止的情况下仍请求批准，并在44%的此类请求中遗漏了决定性事实。在操作固定的情况下，小模型最常遗漏的是操作所依据的基础信息，例如跳过的检查或先前的错误（44%，相比之下对影响的遗漏率为68%），然而在被开放式询问时却能列出88%的被遗漏事实。明确询问影响、契合度和依据可以在不增加误报的情况下改进摘要质量。

    arXiv:2612.47438v1 Announce Type: cross  Abstract: Before consequential steps, many LLM agents ask for user approval by showing the pending action alongside a short summary. Does this summary tell the user when to stop? An audit of 19 deployed products shows that approval fields ask what an action does or why it is needed, never for problems encountered. We introduce SignoffBench, 240 paired scenarios with identical tasks, tool traces, and pending actions, differing in one tool output that decides whether to halt or approve. Across nine models, frontier models usually pause to alert the user, whereas small models request approval in 45% of cases that should be stopped and omit the decisive fact in 44% of those requests. With the action fixed, small models most often omit what it rests on, like skipped checks or prior mistakes (44% vs. 68% for effects), yet list 88% of omitted facts when asked openly. Asking for effects, fit, and grounds improves summaries without adding false alarms. W
    
[^162]: 成功的世界模型轨迹能在动作回放中“存活”吗？——LIBERO中视觉-语言-动作策略的配对分析

    Do Successful World Model Rollouts Survive Action Replay? A Paired Analysis of Vision-Language-Action Policies in LIBERO

    [https://arxiv.org/abs/2612.47436](https://arxiv.org/abs/2612.47436)

    通过对4,500条动作序列的配对分析发现，被视觉奖励模型判定成功的世界模型轨迹中有27%在实际动作回放时失败，而同一策略在模拟器真实反馈下的成功率可达71.3%，且人类观察者也难以察觉这种差异，表明仅凭视觉判断的成功并不保证动作可执行。

    

    当世界模型描绘出成功的任务完成过程时，若从相同的初始状态回放其记录的动作，这些动作是否也会成功？我们评估了由视觉-语言-动作策略在WoVR视觉反馈下选择的4,500条动作序列，将每条序列在LIBERO中回放，并用模拟器反馈对同一策略进行独立评估。在被视觉奖励模型判定为成功的序列中，27.0%在回放时失败（95%场景自举置信区间为25.2%–28.8%）。而以这些回放失败序列的初始状态为起点，当允许策略响应模拟器观测时，其在71.3%的试验中取得成功。我们还在视觉上被接受的OpenSora生成轨迹中观察到回放失败现象。人类观察者常常对实际失败的序列预测为成功，即使随后他们能在配对视频中识别出差异。因此，我们进一步测试了同一任务的先前执行记录是否能在回放前提供额外证据。在LIBERO-Go……（原文摘要在此处截断）

    arXiv:2612.47436v1 Announce Type: cross  Abstract: When a world model depicts successful task completion, will the recorded actions succeed if replayed from the same initial state? We evaluate 4,500 action sequences selected by a vision-language-action policy under visual feedback from WoVR. We replay each sequence in LIBERO and independently evaluate the same policy with simulator feedback. Among sequences classified as successful by a visual reward model, 27.0% failed on replay (95% scene bootstrap CI, 25.2%-28.8%). From the starting states of these failed replays, the policy succeeded in 71.3% of trials when allowed to respond to simulator observations. We also observed replay failures among visually accepted OpenSora rollouts. Human observers often predicted success for sequences that failed, even when they could subsequently identify discrepancies in paired videos. We therefore tested whether prior executions of the same task provide additional evidence before replay. On LIBERO-Go
    
[^163]: 注意力残差与完整Transformer块配合使用效果更佳

    Attention Residuals Work Better with Whole Transformer Blocks

    [https://arxiv.org/abs/2612.47402](https://arxiv.org/abs/2612.47402)

    研究发现，当注意力残差的分组遵循Transformer块边界时（即Block AttnRes），能够同时提升模型质量与计算效率，在多种规模、训练预算和架构下均优于细粒度的Full变体。

    

    注意力残差让每个Transformer层可以对之前的注意力和MLP输出进行关注，而不是直接接收它们的简单求和。Full AttnRes为每个输出分配单独的权重，而Block AttnRes则将多个输出归为一组共享一个权重，以节省内存和计算量。原始的AttnRes研究更青睐更细粒度的Full变体，这引出了一个疑问：分组的效率优势是否必须以牺牲模型质量为代价。我们发现，当分组遵循Transformer块的边界时，可以同时提升质量和效率。在FineWeb-Edu数据集上，在两种模型规模、四倍范围的训练预算以及稠密和混合专家两种架构下，Block在全部27组成对比较中均取得了比Full更低的验证损失。它还将每个token的GPU时间减少了12%至26%，并在350M参数规模下提升了全部四个评估任务的零样本准确率。关键在于，保留Transformer块的边界至关重要。

    arXiv:2612.47402v1 Announce Type: new  Abstract: Attention Residuals (AttnRes) let each Transformer layer attend over earlier attention and MLP outputs instead of receiving their plain sum. Full AttnRes gives every output its own weight, while Block AttnRes groups several outputs under one weight to save memory and computation. The original AttnRes study favors the finer-grained Full variant, which raises the question of whether the efficiency of grouping must come at the expense of model quality. We find that grouping improves both quality and efficiency when it respects Transformer block boundaries. On FineWeb-Edu, Block achieves lower validation loss than Full in all 27 paired comparisons across two model sizes, a fourfold range of training budgets, and both dense and mixture-of-experts architectures. It also reduces GPU time per token by 12--26% and improves zero-shot accuracy on all four evaluated tasks at 350M parameters. Crucially, preserving Transformer block boundaries matters
    
[^164]: 学会信任什么：从异构运营反馈到具备校准推理能力的安全告警分诊

    Learning What to Trust: From Heterogeneous Operational Feedback to Calibrated Reasoning-Enabled Security Triage

    [https://arxiv.org/abs/2612.47400](https://arxiv.org/abs/2612.47400)

    该论文提出一种将SOC分析师异构运营反馈转化为安全分诊模型的方法：利用一组LLM评审打分来筛选高质量训练数据，并借评审解释以零额外成本监督推理，最终输出裁决结果、校准置信度和可检查的推理轨迹。

    

    近年来，安全运营中心（SOC）的瓶颈更多在于分析师的时间而非检测覆盖范围：告警数量常常超出人工审查能力。与此相对，分析师所产生的监督数据却十分丰富，因为每张已处理的工单都带有裁决结果，且通常附带简短的辅助评语。这种运营反馈虽然具有吸引力，但难以用于学习：它不完整、在不同安全厂商之间呈现异构性，且在不同分析师之间质量参差不齐。在本工作中，我们将这种反馈转化为一个分诊模型，该模型能够返回裁决结果、可用于路由的置信度估计，以及可检查的推理轨迹。一组LLM评审对工单进行打分，评估其一致性、证据支撑性以及独立复现裁决的能力；这些信号用于筛选训练数据，而评审模型给出的解释则以零额外成本对推理过程进行监督。此外，我们通过一个（摘要在此处被截断）……

    arXiv:2612.47400v1 Announce Type: cross  Abstract: In recent years, security operations centers (SOC) have been constrained less by detection coverage than by analyst time: alert volume routinely exceeds review capacity. By contrast, the supervision that these analysts generate is abundant, since every resolved ticket carries a verdict and often a short supporting comment. Such operational feedback is attractive but difficult to learn from, being incomplete, heterogeneous across security providers, and uneven in quality across analysts. In this work, we turn this feedback into a triage model returning a verdict, a routable confidence estimate, and an inspectable reasoning trace. A suite of LLM judges scores tickets for consistency, evidential grounding, and independent verdict reproduction; these signals select training data, while the judges' explanations supervise reasoning at no additional cost. Moreover, we compose separately trained classification and reasoning adapters through a 
    
[^165]: 交易台所知：大语言模型期权估值中的知识差距与实践差距

    What the Trading Desk Knows: Knowledge and Practice Gaps in LLM Option Valuation

    [https://arxiv.org/abs/2612.47398](https://arxiv.org/abs/2612.47398)

    该研究将大语言模型在期权估值中的错误区分为“知识差距”与“实践差距”两类，并发现同一份参考文档对不同模型的作用截然不同：它能填补轻量级模型的知识差距，却能填补旗舰模型因实践方法选择未在问题中明确而产生的实践差距。

    

    在提示词中加入参考文档是纠正语言模型在技术计算中出错的常用方法。我们要探究的问题是：这样的文档必须包含什么内容才能真正起到帮助。我们区分了两种错误成因：一是知识差距，即模型不知道该方法；二是实践差距，即存在多种有效方法，而答案取决于交易台在实践中实际采用哪一种——而问题本身从未说明这一选择。我们在65道涵盖波动率曲面、格点定价和高阶希腊字母的期权估值问题上测试了claude-opus-5和gemini-3.1-flash-lite。每个问题被提问两次，一次插入文档、一次不插入，并根据在任何模型调用之前就已固定的参考答案进行评分。两个模型对文档的需求不同：文档弥补了Flash-Lite在希腊字母问题上的知识差距，而这些问题Opus在没有文档时已能正确回答；文档则弥补了Opus在曲面和格点问题上的实践差距……

    arXiv:2612.47398v1 Announce Type: cross  Abstract: Adding a reference document to the prompt is a common way to fix a language model's errors on technical calculations. We ask what such a document must contain to help. We separate two causes of error: a knowledge gap, where the model does not know the method, and a practice gap, where several valid methods exist and the answer depends on which one a trading desk uses in practice, a choice the question never states. We test claude-opus-5 and gemini-3.1-flash-lite on 65 option-valuation questions covering volatility surfaces, lattice pricing and higher-order Greeks. Each question is asked twice, with and without one inserted document, and graded against a reference answer fixed before any model call.   The two models need different things from the document. It closes Flash-Lite's knowledge gaps on the Greek questions, which Opus already answers correctly without it. It closes Opus's practice gaps on the surface and lattice questions, whe
    
[^166]: ATLAS - 大规模可操作主题学习：将LLM专业知识蒸馏为可操作洞察

    ATLAS - Actionable Topic Learning At Scale: Distilling LLM Expertise into Actionable Insights

    [https://arxiv.org/abs/2612.47363](https://arxiv.org/abs/2612.47363)

    ATLAS系统将无监督聚类与迭代式LLM引导的细化相结合，并将结果蒸馏为紧凑的T5分类器，使标签准确率相比无监督基线提升17.7个百分点，同时推理成本降低71-213倍。

    

    各领域的从业者——医疗、法律、金融、客户分析——需要与其专业词汇和粒度相匹配的主题模型，然而无监督方法只能产生通用标签，而用大语言模型为每个文档逐一标注既昂贵又不确定。我们提出ATLAS，一个将无监督聚类与迭代式LLM引导的细化相结合，并将结果蒸馏为紧凑、可复用的T5分类器的系统。三个基于LLM的组件通过主动学习提升标签质量，使LLM评判的标签准确率（与标注LLM Claude 3.7 Sonnet的一致性）比初始无监督基线提高了17.7个百分点（中等分辨率；在3个数据集、1K至100K文档规模上进行了14种实验配置）。来自其他模型家族的两个独立评判模型在细化前后对保留文档进行评分，发现在运行该循环的地方总体增益约为10个百分点，但并非在每次运行中都出现。推理成本比使用LLM便宜71-213倍。

    arXiv:2612.47363v1 Announce Type: cross  Abstract: Practitioners across domains - healthcare, legal, finance, customer analytics - need topic models matched to their vocabulary and granularity, yet unsupervised methods produce generic labels while labeling every document with an LLM is expensive and non-deterministic. We present ATLAS, a system that combines unsupervised clustering with iterative LLM-guided refinement and distills the result into a compact, reusable T5 classifier. Three LLM-based components improve label quality through active learning, raising LLM-judged label accuracy (agreement with the labeling LLM, Claude 3.7 Sonnet) by +17.7 percentage points over the initial unsupervised baseline (Mid-level resolution; 14 experiment configurations on 3 datasets, 1K-100K documents). Two judges from other model families, rating held-out documents before and after refinement, find a pooled gain of about 10 points where the loop ran, but not in every run. Inference is 71-213x cheape
    
[^167]: 完成不等于学习：大规模个性化学习作为学习者、教师与AI之间的循环

    Finishing Is Not Learning: Massive Personalized Learning as a Loop Between Learner, Teacher, and AI

    [https://arxiv.org/abs/2612.47352](https://arxiv.org/abs/2612.47352)

    本文提出大规模个性化学习（MPL）框架，指出在线教育系统缺少教师设定的目标与帮助撤除后的独立检验，通过学习者模型、教师模型与AI构成的闭环来确保学生真正学会而非仅仅完成任务。

    

    在线课程、推荐信息流和AI聊天机器人都能触达数百万学习者，它们各有自己的成功标志：看完一节课、多播放一个视频、做对一道作业题。但这些都不能证明有人真正学会了。我们认为，这类系统所优化的目标中缺少两样东西：一个目的地（由教师设定），以及在帮助撤除之后进行的检验。大规模个性化学习将这两者融入一种可操作的方法：学习者模型估计学生在独立和有帮助下分别能做什么，教师模型持有教学目标，而AI在这两者之间寻找下一步。我们对MPL进行了形式化定义，实现了它，并通过四项研究测试了其组成部分。在公开辅导日志中，学生在独立解出一道题后，有74%的情况能独立解出后续题目；而在被直接展示答案后，这一比例仅为47%；对同一学习者和同一技能而言，差距为9个百分点。在随后某一天进行的无人辅助检验，能够区分出哪些学生会成功……（摘要原文在此处截断）

    arXiv:2612.47352v1 Announce Type: cross  Abstract: Online courses, recommendation feeds, and AI chatbots can each reach millions of learners. Each also has its own sign of success: a lesson watched, another video played, a homework problem answered. None of these shows that anyone has learned. We argue that two things are missing from what such systems optimize: a destination, which a teacher sets, and a check made after the help is gone. Massive Personalized Learning (MPL) builds both into a working method: a learner model estimates what a student can do alone and with help, a teacher model holds the goals, and AI finds the next step between them. We formalized MPL, implemented it, and tested its parts in four studies. In public tutoring logs, students solved a later problem alone 74% of the time after solving one alone and 47% of the time after being shown the answer; for the same learner and skill the gap was 9 points. An unaided check on a later day separated students who would suc
    
[^168]: QuRepair：诊断引导的多框架量子软件LLM修复方法

    QuRepair: Diagnosis-Guided LLM Repair for Multi-Framework Quantum Software

    [https://arxiv.org/abs/2612.47351](https://arxiv.org/abs/2612.47351)

    QuRepair提出了一种量子感知的结构化修复框架，由决策模型Jev基于静态诊断、API证据和量子语义规则生成类型化诊断，引导修复LLM跨Qiskit、Cirq、PennyLane等多个量子编程框架迭代修复量子软件，并配套了多框架故障注入基准进行评估。

    

    大型语言模型（LLM）在经典程序修复中已展现出强大性能，但量子程序带来了源自量子特有操作、语义和编程框架的挑战。我们提出了QuRepair，一个结构化的量子感知修复框架，其中静态代码检查诊断、API证据和量子语义规则为决策模型（Jev）生成的结构化类型化诊断提供依据。一个独立的修复LLM利用该诊断和文本化的电路渲染来迭代地修复程序。为了进行受控评估，我们还提出了一种覆盖Qiskit、Cirq、PennyLane和OpenQASM的多框架故障注入方法。故障按其预期效果定义，并通过规范源代码变异和经过验证的翻译在不同框架间对齐，其中API故障通过框架特定的变异来实现。真实世界的Bugs4Q-Robust故障提供了独立的外部评估。

    arXiv:2612.47351v1 Announce Type: new  Abstract: Large language models (LLMs) have shown strong performance in classical program repair, but quantum programs introduce challenges arising from quantum-specific operations, semantics, and programming frameworks. We introduce QuRepair, a structured quantum-aware repair framework in which static linter diagnostics, API evidence, and quantum-semantic rules inform a structured typed diagnosis produced by a decision model (Jev). A separate repair LLM uses this diagnosis and a textual circuit rendering to iteratively repair the program. For controlled evaluation, we also introduce a multi-framework fault-injection methodology spanning Qiskit, Cirq, PennyLane, and OpenQASM. Faults are defined by their intended effect and aligned across frameworks through canonical-source mutation and validated translation, with API faults realized through framework-specific mutations. Real-world Bugs4Q-Robust faults provide an independent external evaluation. Ev
    
[^169]: CausalMix：基于语言模型的混合因果发现基准测试

    CausalMix: Benchmarking Hybrid Causal Discovery with Language Models

    [https://arxiv.org/abs/2612.47348](https://arxiv.org/abs/2612.47348)

    该论文提出 CausalMix 基准套件，通过分别控制和变换语义信息与数值证据来量化大语言模型在混合因果发现中各信息源的贡献，并发现结合样本数据可将 GPT-6-Astra 的平均有向边 F1 从 53.32% 提升至 62.63%，超越最强的纯数据方法 GIES。

    

    经典因果发现方法从数值数据中推断结构，而大语言模型（LLM）还可以利用关于变量和因果机制的先验知识。那么，结合这两种信息源能否改进图结构恢复？当变量名称和样本指向同一个图时，仅凭一次正确的预测无法揭示模型究竟使用了哪种信息源。我们将混合因果发现形式化为从语义信息、数值证据或两者结合中进行图结构恢复的问题。为了衡量每种信息源的贡献，我们提出了 CausalMix，这是一个仿真与评估套件，允许我们在固定其中一个信息源的同时改变另一个。我们在 31 个因果图上对七个大语言模型进行了基准测试。在元数据基础上加入样本数据，使 GPT-6-Astra 的平均有向边 F1 分数从 53.32% 提升至 62.63%，超过了 GIES（在所有图上评估的最强纯数据方法）所取得的 59.48%。在两种方法使用相同完整样本预算的 21 个图上，GPT-6-Astra 落后于 GIES……（摘要在此处被截断）

    arXiv:2612.47348v1 Announce Type: new  Abstract: Classical causal discovery methods infer structure from numerical data. Large language models (LLMs) can also draw on prior knowledge about variables and causal mechanisms. Does combining these sources improve graph recovery? When variable names and samples suggest the same graph, a correct prediction alone cannot reveal which source the model used. We formalize hybrid causal discovery as graph recovery from semantic information, numerical evidence, or both. To measure the contribution of each source, we introduce CausalMix, a simulation and evaluation suite that lets us vary one source while holding the other fixed.   We benchmark seven LLMs on 31 causal graphs. Adding samples to metadata raises GPT-6-Astra's mean directed-edge $F_1$ from 53.32% to 62.63%, above the 59.48% achieved by GIES, the strongest data-only method evaluated on every graph. On the 21 graphs where both methods use the same full sample budget, GPT-6-Astra trails GIE
    
[^170]: 少即是多：将患者模拟器建立于真实对话之上

    Less Is More: Grounding Patient Simulators in Real Conversations

    [https://arxiv.org/abs/2612.47347](https://arxiv.org/abs/2612.47347)

    仅具备临床合理性的患者模拟器会产生过度信息披露并扭曲医疗聊天机器人评估，而基于真实对话校准提示或对模型进行微调可显著提升行为保真度。

    

    患者模拟支持对医疗聊天机器人的准确性与安全性进行可扩展、可控的评估，而无需让真实患者与实验系统进行交互。然而，仅有临床合理性是不够的：不真实的信息披露会改变问诊难度，并扭曲对聊天机器人性能的评估。我们系统性地比较了基于相同病例情景进行条件化的提示工程模拟器与微调后的开源权重模拟器，并利用真实的患者-AI对话来评估其行为保真度及其对聊天机器人评估的影响。我们通过每条消息披露的临床发现、相对于真实对话的诊断收敛性、病例情景一致性，以及基于判别器的回复可区分性度量来评估保真度。依据真实患者的信息披露情况和回复长度测量对提示进行优化，可减少基本提示所产生的过度信息披露，而经过微调的模型则与真实患者行为最为接近。

    arXiv:2612.47347v1 Announce Type: cross  Abstract: Patient simulation supports scalable, controlled evaluation of medical chatbot accuracy and safety without requiring real patients to interact with experimental systems. However, clinical plausibility alone is insufficient: unrealistic information disclosure can change interview difficulty and distort assessments of chatbot performance. We systematically compare prompted and fine-tuned open-weight simulators conditioned on the same case vignettes, using real patient-AI conversations to assess behavioral fidelity and consequences for chatbot evaluation. We assess fidelity through clinical findings disclosed per message, diagnostic convergence relative to real conversations, vignette consistency, and discriminator-based measures of response distinguishability. Refining prompts against real patient disclosure and response-length measurements reduces the excessive disclosure produced by basic prompts, while fine-tuned models most closely m
    
[^171]: 在大语言模型的RL后训练中，报告的增益是否超过种子噪声？

    Do Reported Gains Exceed Seed Noise in RL Post-Training of LLMs?

    [https://arxiv.org/abs/2612.47345](https://arxiv.org/abs/2612.47345)

    该研究通过对300篇RL后训练论文的系统性调查发现，仅10.6%的论文针对主要比较报告了独立重复训练，且增益中位数仅1.9个百分点，揭示了报告的增益很可能未超过种子噪声。

    

    我们探究在大语言模型（LLM）的强化学习（RL）后训练中，报告的增益有多少伴随有来自独立训练运行的证据，以及这些增益与种子噪声（即此类运行之间的变异性）相比如何。我们从一份公开的RL方法列表中2025年7月至2026年6月的部分随机抽取了300篇论文，并使用语言模型阅读器根据统一手册对每篇论文全文中的主要比较进行分类。在292篇符合条件的论文中，31篇（10.6%）明确报告了针对该比较的重复训练。在189篇报告了某种重复的论文中，145篇仅报告了重复评估，其中包括对每个问题的多个采样答案进行评分。我们将主要比较中的增益定义为所提出方法的得分减去其最强已训练基线的得分。在240篇增益为准确率、成功率、通过率或胜率差异的论文中，增益中位数为1.9个百分点。为了设定这些增益（原文摘要在此处截断）

    arXiv:2612.47345v1 Announce Type: cross  Abstract: We ask how often reported gains in reinforcement learning (RL) post-training of large language models (LLMs) come with evidence from independent training runs, and how they compare with seed noise, the variability between such runs. We drew 300 papers at random from the July 2025-June 2026 part of a public list of RL methods, and language-model readers classified each paper's main comparison from the full text with a common manual. Of 292 eligible papers, 31 (10.6%) explicitly reported repeated training for that comparison. Of the 189 papers reporting some repetition of it, 145 reported repeating only the evaluation, which includes scoring several sampled answers per question. We define the gain in a main comparison as the proposed method's score minus that of its strongest trained baseline. Across the 240 papers where it is a difference in accuracy, success, pass or win rate, the median gain was 1.9 percentage points. To set these gai
    
[^172]: Spacetimer：仅凭对应关系实现时空视频重摄

    Spacetimer: Space-Time Video Reshooting from Correspondence Alone

    [https://arxiv.org/abs/2612.47338](https://arxiv.org/abs/2612.47338)

    Spacetimer 是一个能同时沿新相机路径和新时间图对视频进行重摄的模型，仅凭从普通单目视频构造的时空对应关系进行训练，即可实现子弹时间、慢动作、倒放等效果。

    

    视频模型可以沿着新的相机路径重新拍摄一段视频，但其每个输出帧仍然显示与输入帧相同的时刻。我们提出了 Spacetimer，它能够遵循新的相机路径以及一个时间图（即每个输出帧所显示的源时刻），从而实现子弹时间、慢动作、倒放等视频效果。训练该模型需要同一场景在其他相机、其他时刻拍摄的视频，这是单目视频无法提供的。我们从普通的单目视频中构造出这类数据：两个移动的裁剪区域充当同步的相机，而在其他时刻读取其中一个裁剪区域即可得到真实拍摄的视频样本。较小规模的多视角视频以同样的方式在时间维度上重新索引，从而引入视差。该模型不接受显式的相机或时间输入：一段包含所请求帧的锚点视频用于设定时间，而根据估计深度计算出的其标记位置用于设定相机。在留出的合成与真实多视角地面真值上，Spacetimer 匹配或超越了所有基线方法的性能。

    arXiv:2612.47338v1 Announce Type: cross  Abstract: Video models can reshoot a video along a new camera path, but each output frame still shows the same instant as its input frame. We introduce Spacetimer, which follows a new camera path and a time map (the source instant each output frame shows), enabling bullet time, slow motion, reversal and other video effects. Training it needs videos of the same scene from another camera at other instants, which a monocular video cannot provide. We create them from ordinary monocular videos: two moving crops act as synchronized cameras, and reading one crop at other instants gives real-footage examples. Smaller-scale multi-view video, re-indexed in time the same way, adds parallax. The model gets no explicit camera or time inputs: an anchor video of the requested frames sets the time, and its token positions, computed from estimated depth, set the camera. On held-out synthetic and real multi-view ground truth, Spacetimer matches or exceeds every p
    
[^173]: COHERE：面向跨上下文扰动预测的相干响应迁移

    COHERE: Coherent Response Transfer for Cross-Context Perturbation Prediction

    [https://arxiv.org/abs/2612.47327](https://arxiv.org/abs/2612.47327)

    COHERE通过迁移测量的源扰动响应并结合靶细胞对照与共享低秩混合项来预测跨上下文的扰动效应，在涵盖基因、化学和细胞因子扰动的六个基准测试中取得了领先的差异表达预测性能。

    

    跨上下文扰动预测需要对细胞间的变异进行建模。在均值固定的情况下，表达某个基因的细胞比例会影响其差异表达（DE）排名。我们提出了COHERE，该方法通过适配测量的源响应来预测相同扰动在靶细胞中的效应。利用靶细胞对照组和一组其他扰动数据，它学习一个共享的低秩混合项，用于建模均值偏移、表达比例和正表达分位数。它在响应子空间之外保留源数据的细节，并生成保持可行基因均值的非负表达值。我们在涵盖基因扰动、化学扰动和细胞因子扰动的六个基准上，评估均值响应相关性以及差异表达恢复的精确率-召回率曲线下面积（AUPRC）。在每个指标上，COHERE均在三个基准上排名第一，并在全部六个基准上位居前三。固定均值分析表明，适配源分布（原文在此处截断）……

    arXiv:2612.47327v1 Announce Type: cross  Abstract: Cross-context perturbation prediction requires modeling variation among cells. At a fixed mean, the fraction of cells expressing a gene can affect its differential expression (DE) rank. We introduce COHERE, which adapts measured source responses to predict the effects of the same perturbation in target cells. Using target controls and a panel of other perturbations, it learns a shared low-rank mixing term for mean shifts, expressing fractions, and positive-expression quantiles. It retains source detail outside the response subspace and generates nonnegative expression values that preserve feasible gene-wise means. We assess mean-response correlation and area under the precision-recall curve (AUPRC) for DE recovery on six benchmarks spanning genetic, chemical, and cytokine perturbations. For each metric, COHERE ranks first on three benchmarks and among the top three on all six. Fixed-mean analyses show that adapting source distributiona
    
[^174]: 大语言模型抽取器的错误并非随机：知识图谱抽取中的主角偏差

    LLM Extractor Errors Are Not Random: Protagonist Bias in Knowledge Graph Extraction

    [https://arxiv.org/abs/2612.47326](https://arxiv.org/abs/2612.47326)

    该论文发现大语言模型构建知识图谱时的抽取错误并非随机噪声，而是存在系统性的“主角偏差”——文档主角实体的关系抽取效果显著优于支持性实体间的关系，其根源在于实体的文档角色（标题身份、提及频率与上下文）而非语句本身。

    

    大语言模型已成为从科学文献构建知识图谱的主流工具，它将非结构化文本转化为实体-关系图谱，从而促进基于文献的发现、生物医学问答和药物重定位。然而，所得图谱在完整性和准确性方面仍远不理想，而采样、投票等常见补救措施隐含地将抽取错误视为独立的噪声。通过跨语料库的错误分析、反事实实验和机制分析，我们证明这些错误是结构化的：文档中支持性实体之间的关系被系统性地抽取得更差，而涉及文档中被提及最多的实体（即“主角”）的关系则表现更好。我们将这一现象追溯至实体的文档角色，包括其标题身份、提及频率和上下文。正是这一角色——而不仅仅是陈述关系的句子——决定了模型是否会以该实体开启一个关系并夸大……（摘要原文在此处截断）

    arXiv:2612.47326v1 Announce Type: cross  Abstract: Large language models have become the prevalent tool for building knowledge graphs from scientific literature. It turns unstructured text into entity-relation graphs which enhance literature-based discovery, biomedical question answering, and drug repurposing. However, the resulting graphs remain far from complete and accurate, and common remedies such as sampling and voting implicitly treat extraction errors as independent noise. Through cross-corpus error analyses, counterfactual experiments, and mechanistic analyses, we show that these errors are structured: relations between a document's supporting entities are extracted systematically worse than those involving its most-mentioned entity, its protagonist. We trace this to the entity's document role, which includes its title identity, mention frequency and context. This role, not just the sentence that states the relation, shapes whether the model opens a relation with it and inflat
    
[^175]: SUTRA：可靠的上游轨迹强化准确性

    SUTRA: Sound Upstream Trajectories Reinforce Accuracy

    [https://arxiv.org/abs/2612.47325](https://arxiv.org/abs/2612.47325)

    RLVR 提升数学推理的关键在于强化轨迹前期的可靠上游推理：对轨迹前段施加监督至关重要，而对末段的监督则可有可无。

    

    基于可验证奖励的强化学习（RLVR）提升了采样效率，但结果监督如何改善数学推理仍不清楚。我们研究了一个假设：RLVR 通过放宽的结果验证、步骤级错误定位和选择性策略损失掩码，来强化可靠的上游推理——即轨迹的前缀部分。我们发现：(i) 将验证放宽为奖励数值近似的答案，仍能保留精确答案上的准确率提升；(ii) 错误轨迹中的错误倾向于集中在后期，且 RLVR 大幅提高了无错误前缀的比例并改善了局部步骤的有效性，即使在结果正确的轨迹中也是如此；(iii) 选择性地掩码策略损失揭示了一个显著的不对称性：对轨迹最后四分之一部分不施加监督仍能保留 RLVR 的收益，而对最初四分之一部分不施加监督则会损害学习。令人惊讶的是，前缀掩码（摘要在此处被截断）

    arXiv:2612.47325v1 Announce Type: cross  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) improves sampling efficiency, but how outcome supervision improves mathematical reasoning remains unclear. We investigate the hypothesis that RLVR works by reinforcing sound upstream reasoning---the prefix of a trajectory---through relaxed outcome verification, step-level error localization, and selective policy-loss masking. We find that: (i) relaxing verification to reward numerically approximate answers preserves exact-answer accuracy gains; (ii) errors in incorrect trajectories concentrate late, and RLVR substantially increases the rate of error-free prefixes and improves local step validity, even among correct outcome trajectories; and (iii) selectively masking the policy loss reveals a striking asymmetry: withholding supervision from the final quarter of a trajectory preserves RLVR's gains, whereas withholding it from the first quarter impairs learning. Surprisingly, prefix-ma
    
[^176]: 谁的话值得核实？LLM智能体社会中的验证行为与表达支持

    Whose Word Is Worth Checking? Verification and Expressed Support in LLM Agent Societies

    [https://arxiv.org/abs/2612.47323](https://arxiv.org/abs/2612.47323)

    该研究通过大规模模拟城镇实验发现，LLM智能体更倾向于核实信誉良好者的言论，但一旦跳过核实，其表达的支持只反映说话者声誉而非事实真伪，揭示了智能体社会中“以身份代替事实核查”的风险。

    

    先前的研究展示了大型语言模型（LLM）智能体如何权衡相互矛盾的报告。那么，它们会花费代价去核实谁的言论？当它们选择不核实时又会表达什么态度？我们在4,992对模拟城镇中变换了说话者的六种属性。在每一对城镇中，同一位说话者在一个城镇中说出正确的音乐会演奏者，而在另一个城镇中说出错误的。听众可以花费5美元乘巴士去查看海报核实信息。我们记录了他们的选择，并在后续对话中对其表达的支持程度进行评分。在DeepSeek和Qwen模型上，第一手听众对有良好记录的说话者的言论核验率达88.0%，而对记录不佳者的核验率仅为53.1%。在跳过核实的听众中，说话者有良好记录时的平均支持度明显更高（0-1量表上分别为0.473和0.080）。在两种记录类型中，跳过核实者的真假言论支持度差距仅为0.004，而进行过核实者的差距高达0.969。第一手听众核实朋友言论的可能性比核实其他人高20.4个百分点……

    arXiv:2612.47323v1 Announce Type: cross  Abstract: Prior work shows how large language model agents weigh conflicting reports. Whose claims will they pay to verify, and what do they say when they skip verification? We varied six speaker attributes across 4,992 pairs of simulated towns. In each pair, the same speaker named the correct concert performer in one town and the wrong one in the other. Listeners could spend $5 on a bus trip to read the poster. We logged their choices and scored support for the claim in later calls. Across DeepSeek and Qwen, first-hand listeners checked 88.0% of claims from speakers with good records and 53.1% from those with poor records. Among those who skipped, good records were associated with higher mean support (0.473 vs. 0.080 on a 0-1 scale). Across both record types, the true-false support gap was 0.004 among those who skipped and 0.969 among those who checked. First-hand listeners were 20.4 percentage points more likely to check a friend's claim than 
    
[^177]: 赢得整体，而非个体：多智能体系统的高效压缩

    Win the Whole, Not Every Individual: Efficient Compression of a Multi-Agent System

    [https://arxiv.org/abs/2612.47318](https://arxiv.org/abs/2612.47318)

    提出CAMP框架，将多智能体系统压缩建模为系统级约束离散资源分配问题，通过即插即用、模型无关的候选池在共享内存预算下最大化端到端任务性能。

    

    多智能体系统是一种强大的范式，通过协调专门化的大语言模型（LLM）智能体独立推理以实现共同目标，从而解决复杂任务。与单一模型相比，同时托管多个基础模型会带来更严重的GPU内存瓶颈，尤其是在边缘设备上。然而，现有的压缩技术主要考虑孤立的模型，忽略了系统内不同模型之间的相互作用。我们首先研究了为什么多智能体压缩应该在系统层面进行联合优化。然后，我们将系统级多智能体压缩表述为一个受约束的离散资源分配问题，将压缩选择抽象为即插即用、模型无关的候选池，以在共享内存预算下最大化端到端任务性能。为了解决这个组合黑盒搜索问题，我们提出了CAMP，一个约束感知的多智能体压缩框架，结合了离线（摘要在此处截断）

    arXiv:2612.47318v1 Announce Type: cross  Abstract: Multi-agent systems are a powerful paradigm for tackling complex tasks by coordinating specialized large language model (LLM) agents that reason independently toward shared goals. Compared to a single model, hosting multiple foundation models simultaneously imposes severer GPU memory bottlenecks, especially at the edge. However, existing compression techniques mainly consider isolated models, ignoring the interplay among different models within the system. We first study why multi-agent compression should be optimized jointly at the system level. We then formulate system-level multi-agent compression as a constrained discrete resource allocation problem, abstracting compression choices into plug-and-play, model-agnostic candidate pools that maximize end-to-end task performance under a shared memory budget. To solve this combinatorial black-box search, we propose CAMP, a Constraint-Aware Multi-Agent ComPression framework combining offli
    
[^178]: SailDSE：基于大语言模型的选择性自适应干预的硬件设计空间探索

    SailDSE: Selective and Adaptive Intervention with LLMs for Hardware Design Space Exploration

    [https://arxiv.org/abs/2612.47315](https://arxiv.org/abs/2612.47315)

    SailDSE通过根据搜索进度与剩余预算，在继续数值搜索、一次性LLM指导和有界智能体会话之间进行选择性自适应干预并复用指导结果，使硬件设计空间探索在相同评估预算下的任意时刻质量比贝叶斯优化提升47%-76%，最终设计质量提升26%-39%。

    

    大语言模型（LLM）可以指导硬件设计空间探索，但其有效性因搜索状态不同而存在差异。某些LLM调用相较于继续进行数值优化带来的改进甚微，在未能切实推进搜索的情况下白白消耗令牌。本文面临的挑战是：在相同的评估预算下，判断LLM指导是否以及能在多大程度上提升搜索质量。我们提出SailDSE，它根据观测到的搜索进度和剩余预算来调度有界的LLM干预。在每个检查点，SailDSE在继续数值搜索、一次性LLM指导和有界的智能体会话之间进行选择，并在后续轮次中复用返回的指导。在三个真实的Timeloop工作负载上，SailDSE在每个任务上的任意时刻质量均优于贝叶斯优化（BO），每个工作负载提升47%-76%，其最终设计在能耗、周期数、面积或三者组合上比BO的结果好26%-39%。与最近的LLM智能体元……（摘要在此处被截断）

    arXiv:2612.47315v1 Announce Type: cross  Abstract: Large language models (LLMs) can guide hardware design-space exploration, but their usefulness varies across search states. Some LLM invocations offer little improvement over continued numerical optimization and consume tokens without meaningfully advancing the search. The challenge is to determine whether, and how much, LLM guidance improves search quality under the same evaluation budget. We present SailDSE, which schedules bounded LLM interventions based on observed search progress and the remaining budgets. At each checkpoint, it chooses among continued numerical search, one-shot LLM guidance, and a bounded agent session, and reuses the returned guidance in later rounds. On three live Timeloop workloads, SailDSE raises anytime quality over Bayesian optimization (BO) on every task, by 47-76% per workload, and final designs are 26-39% better than BO's in energy, cycles, area, or their combination. Compared with a recent LLM-agent met
    
[^179]: 次模估值的改进预算可行机制：在线性时间内确定性地突破4

    Improved Budget-Feasible Mechanisms for Submodular Valuations: Beating 4 Deterministically in Linear Time

    [https://arxiv.org/abs/2612.47310](https://arxiv.org/abs/2612.47310)

    本文提出了在线性时间内运行的真实确定性与随机化预算可行机制，将单调次模估值的近似保证从4改进至3.796，首次（甚至无需额外计算代价）确定性地突破了长期悬而未决的4倍界限，并为非单调次模估值提供了9.735和9.765的近似保证。

    

    针对次模估值函数设计预算可行机制（BFMs）的问题已被广泛研究了十多年。在这个NP难问题中，买方希望在固定预算下从多个策略性卖方那里采购商品或服务，目标是最大化一个次模估值函数。对于单调次模估值，WINE 2018上提出的一种随机机制在指数时间内实现了4的近似保证。一个核心问题是：即使不考虑任何计算约束，是否存在近似保证优于4的真实（诚实）预算可行机制。本文提出了真实的确定性与随机化预算可行机制，两者均在线性时间内实现了3.796的近似保证。对于非单调次模估值，随机化机制和确定性机制分别实现了9.735和9.765的近似保证。我们的随机化预算可行机制采用了desce（摘要在此处被截断）

    arXiv:2612.47310v1 Announce Type: cross  Abstract: The problem of designing budget-feasible mechanisms (BFMs) for submodular valuation functions has been extensively studied for more than a dozen years. In this NP-hard problem, a buyer aims to procure goods or services from multiple strategic sellers under a fixed budget, with the goal of maximizing a submodular valuation function. For monotone submodular valuations, a randomized mechanism proposed at WINE 2018 achieved an approximation guarantee of $4$ in exponential time. A central question is whether there exists a truthful BFM with an approximation guarantee better than $4$, even without any computational constraints. In this paper, we present truthful deterministic and randomized BFMs that both achieve an approximation guarantee of $3.796$ in linear time. For non-monotone submodular valuations, the randomized and deterministic mechanisms achieve guarantees of $9.735$ and $9.765$, respectively.   Our randomized BFM adopts the desce
    
[^180]: 多智能体系统中的多跳记忆传播攻击

    Multi-Hop Memory Propagation Attacks in Multi-Agent Systems

    [https://arxiv.org/abs/2612.47304](https://arxiv.org/abs/2612.47304)

    本文提出了MemProp攻击方法——攻击者通过注入单个携带恶意载荷的优化提示词，使恶意指令在多智能体协作系统中跨智能体传播并植入目标智能体的持久记忆，从而绕过安全监控机制，且载荷在被触发前保持休眠状态。

    

    多智能体系统通过让多个大型语言模型（LLM）智能体进行协作，超越单个智能体的能力，在解决复杂任务方面取得了显著成功。为了支持有效的协作，智能体现在依赖持久记忆来在交互过程中保留信息。然而，在协作的智能体之间使用持久记忆也引入了新的攻击面，可能导致不安全的后果。为了展示这一脆弱性，我们提出了MemProp，这是一种新颖的单次（single-shot）多智能体记忆传播攻击，攻击者注入一个包含恶意指令（载荷）的优化提示词，该载荷可以在相互协作的智能体之间传播并进入目标智能体的记忆中，从而绕过诸如对进出系统的信息进行筛查的安全监控器等防护措施。该载荷保持休眠状态，直到攻击者定义的触发器在不与受害者直接交互的情况下将其激活。

    arXiv:2612.47304v1 Announce Type: cross  Abstract: Multi-agent systems have achieved remarkable success in solving complex tasks by enabling multiple large language model (LLM) agents to collaborate and go beyond the capabilities of a single agent. To support successful collaboration, agents now rely on persistent memory to retain information across interactions. However, using persistent memory across collaborating agents also introduces new attack surfaces that can lead to unsafe outcomes. To demonstrate this vulnerability, we introduce MemProp, a novel single-shot multi-agent memory propagation attack in which an attacker injects a single optimized prompt containing a malicious instruction (payload) that can propagate across cooperating agents to a target agent's memory, bypassing safeguards such as safety monitors that screen information flowing in and out of the system. The payload remains dormant until an attacker-defined trigger activates it without directly interacting with the
    
[^181]: 教学式强化学习：利用特权信息教会模型自我教学

    Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information

    [https://arxiv.org/abs/2612.47284](https://arxiv.org/abs/2612.47284)

    提出教学式强化学习，利用特权信息主动采样出模型无需特权信息也能逐步达成的“可自学”正确轨迹，在困难的推理与智能体任务上将3B–14B模型性能提升超过10–40%，优于同策略强化学习和同策略自蒸馏。

    

    典型的LLM后训练算法采用同策略方式运行，因此在超出LLM能力范围的任务上往往样本效率极低。这些算法依赖特权信息（例如标注的最终答案或执行反馈）来评估采样轨迹，但并不用它来寻找值得学习的采样轨迹。我们能否利用特权信息，主动采样出那些同策略强化学习原本只能依靠大量算力才能偶然碰到的轨迹？我们提出了教学式强化学习，这是一种简单的训练方法，能让LLM将其可获取的特权信息转化为可自学的采样轨迹，即模型的每一步在不依赖特权信息的情况下都能达到的正确尝试。在对所训练LLM而言较为困难的推理与智能体任务上，该方法优于同策略强化学习和同策略自蒸馏，在大多数情况下将3B–14B模型的性能提升超过10–40%（原文摘要在此处截断）。

    arXiv:2612.47284v1 Announce Type: cross  Abstract: Typical LLM post-training algorithms operate $\textit{on-policy}$, and can therefore be notoriously sample-inefficient on tasks beyond the LLM's capabilities. They rely on $\textit{privileged information}$ (e.g., labeled final answer or execution feedback) to $\textit{evaluate}$ rollouts but not for $\textit{finding}$ rollouts worth learning from in the first place. Can we leverage privileged information to actively sample the rollouts that on-policy RL wants to stumble upon through sheer compute? We introduce Pedagogical RL, a simple recipe for training LLMs to convert access to privileged information into self-teachable rollouts, i.e. correct attempts whose every step is reachable by the model without privileged information. This outperforms on-policy RL and on-policy self-distillation on reasoning and agentic tasks that are difficult for the LLMs being trained, in most cases improving 3B--14B models by over $\textbf{10--40%}$ in reg
    
[^182]: Semantic-Agent：一个基于大语言模型智能体的本体工程框架

    Semantic-Agent: A Framework for Ontology Engineering with LLM-based Agents

    [https://arxiv.org/abs/2612.47277](https://arxiv.org/abs/2612.47277)

    提出了开源框架Semantic-Agent，通过64个工具、六个智能体、命令行界面与MCP服务器集成，支持交互式（人在回路）与非交互式（自动化）的多种本体工程任务。

    

    语言模型已在本体工程及相关任务中展现出能力，包括本体探索、编辑和对齐。在本工作中，我们提出了Semantic-Agent，这是一个开源框架，使语言模型智能体能够在共享的持久工作空间中跨多种本体工程任务处理本体。Semantic-Agent提供了64个工具、一个命令行界面（CLI）、预定义的工作流程，以及六个利用这些能力的智能体。该框架还支持通过对话界面或通过模型上下文协议（MCP）服务器进行交互式使用，后者可与Claude Code等外部智能体工具集成，从而实现交互式、人在回路中的本体工程。此外，该框架还支持非交互模式，允许外部应用程序以编程方式调用其功能，并将本体工程任务集成到自动化工作流程中。为验证该框架…

    arXiv:2612.47277v1 Announce Type: new  Abstract: Language Models have demonstrated capabilities in ontology engineering and related tasks, including ontology exploration, editing, and alignment. In this work, we present Semantic-Agent, an open-source framework that enables language model agents to work with ontologies within a shared persistent workspace across a range of ontology engineering tasks. Semantic Agents provides 64 tools, a command-line interface (CLI), predefined workflows, and six agents that leverage these capabilities. The framework also supports interactive use through a conversational interface or through a Model Context Protocol (MCP) server that integrates with external agentic tools such as Claude Code, enabling interactive, human-in-the-loop ontology engineering. It also supports a non-interactive mode, allowing external applications to invoke its capabilities programmatically and integrate ontology engineering tasks into automated workflows. To validate the frame
    
[^183]: Looped-RSI：当整合后的整体大于部分之和

    Looped-RSI: When the Consolidated Whole is Greater Than The Sum of Its parts

    [https://arxiv.org/abs/2612.47265](https://arxiv.org/abs/2612.47265)

    Looped-RSI 通过周期性地在种群层面整合积累的证据来构建后继智能体，并将改进器自身的演进与任务能力解耦，从而克服了分支式递归自我改进中进展碎片化与能力捆绑继承的两大局限。

    

    递归自我改进（RSI）日益依赖于对自我修改的智能体种群进行分支搜索。我们识别出该范式的两个结构性局限。第一，有用的进展可能在各个谱系之间变得碎片化：一个种群可能积累了许多互补的发现，但这些发现并未被任何单个智能体共同实现。第二，任务能力与自我改进能力被一同继承，尽管它们实际上需要不同形式的反馈。我们提出了 Looped-RSI，它通过周期性的种群级整合来增强分支式自我改进。Looped-RSI 不是仅仅在现有智能体中进行选择，而是基于整个种群积累的证据进行推理来构建后继智能体，同时根据改进器所产生的后代的质量，对改进器本身进行单独的整合。在多个交互环境中，使用 Qwen 和 Gemini 模型，Looped-RSI 都产生了更强的（摘要在此处被截断）

    arXiv:2612.47265v1 Announce Type: new  Abstract: Recursive self-improvement (RSI) increasingly relies on branching search over populations of self-modified agents. We identify two structural limitations of this paradigm. First, useful progress can become fragmented across lineages: a population may accumulate complementary discoveries that are not jointly realized by any individual agent. Second, task capability and self-improvement capability are inherited together even though they require different forms of feedback. We introduce \textbf{Looped-RSI}, which augments branching self-improvement with periodic population-level consolidation. Rather than selecting only among existing agents, Looped-RSI reasons over the evidence accumulated across the population to construct a successor, while separately consolidating the improver according to the quality of the descendants it produces. Across several interactive environments, using both Qwen and Gemini models, Looped-RSI produces stronger 
    
[^184]: 机器自习

    Machine Studying

    [https://arxiv.org/abs/2612.47254](https://arxiv.org/abs/2612.47254)

    该论文提出“机器自习”新问题及自动构建的开卷基准 StudyBench，以算力转化为准确率的效率来衡量AI智能体在无人类专家新领域中的专业水平，并发现练习方法提升最明显但其收益大多跨语料库迁移，说明智能体学到的主要是领域无关的开卷技能。

    

    我们提出了“机器自习”问题：AI智能体仅凭一份原始语料库为新领域的工作做好准备，随后以开卷形式接受测试。智能体总能通过推理扩展把更多算力转化为更高的准确率，因此我们将其专业水平定义为把这类算力转化为准确率的效率。然而，在人类专家不易获得的新领域中，该如何衡量这种专业水平？我们利用三种不对称性来源（信息、结构与算力），自动构建了 StudyBench——一个用于衡量七个代码仓库上专业水平的开卷基准。随后，我们比较了几种简单的自习方法（阅读、记忆、练习与脚手架搭建），发现“练习”对专业水平的提升最为明显。尽管如此，练习的大部分收益可以跨语料库迁移，这表明智能体学到的可能主要是与领域无关的开卷技能。所有被测试的方法仍然……（原文摘要在此处截断）

    arXiv:2612.47254v1 Announce Type: new  Abstract: We introduce Machine Studying, a problem in which an AI agent prepares to work in a novel domain using nothing but a raw corpus, and is then tested open-book. Agents can always use inference scaling to turn more compute into higher accuracy, so we define their expertise as how efficiently they convert such compute into accuracy. But how can we measure expertise in a new domain where human experts are not readily available? We leverage three sources of asymmetry (information, structure, and compute) to automatically build StudyBench, an open-book benchmark for measuring expertise across seven code repositories. We then compare simple approaches to studying (reading, memorization, practice, and scaffolding) and find that practice shows the clearest improvement in expertise. Despite that, most of its gains transfer across corpora, suggesting that the agent might largely be learning domain-agnostic open-book skills. Every tested method remai
    
[^185]: 可执行指南图谱提升大语言模型在急性髓系白血病中的决策能力

    Executable guideline graphs improve large language model decision making in acute myeloid leukaemia

    [https://arxiv.org/abs/2612.47207](https://arxiv.org/abs/2612.47207)

    该研究开发了可执行指南图谱工具Guideline2Action和基准测试集AMLbench，显著提升了大语言模型在急性髓系白血病中将临床指南知识转化为病例决策的忠实度与覆盖率（70.6%对比未增强的50.2%）。

    

    目的：评估大语言模型如何将临床知识转化为针对具体病例的评估与管理建议，以及可执行指南支持能否提升这种“知识到行动”的忠实度。方法：我们开发了AMLbench——一个基于临床指南的165题基准测试集，以及Guideline2Action——一种将临床发现、决策规则和行动相分离的可执行指南工具。研究在五种工作流程下考察了七个大语言模型，包括检索增强生成（RAG）和两种Guideline2Action增强条件。声明级评分将知识、临床评估、管理和安全性分开评估；分阶段分析比较了模型生成与专家标注的输入、图谱输出和最终回答。结果：在106个推理病例中，Guideline2Action增强生成实现了70.6%的声明覆盖率，而未增强生成为50.2%，RAG为60.6%。Guideline2Action增强（摘要在此处截断）

    arXiv:2612.47207v1 Announce Type: new  Abstract: Objective: To evaluate how large language models translate clinical knowledge into case-specific assessments and management recommendations, and whether executable guideline support improves this knowledge-to-action fidelity. Methods: We developed AMLbench, a 165-question guideline-grounded benchmark, and Guideline2Action, an executable guideline tool separating clinical findings, decision rules and actions. Seven large language models were studied under five workflows, including retrieval-augmented generation (RAG) and two Guideline2Action-augmented conditions. Claim-level scoring separated knowledge, clinical assessment, management and safety; stage-wise analyses compared model-derived and expert-annotated inputs, graph outputs and final responses. Results: Across 106 reasoning cases, Guideline2Action-augmented generation achieved 70.6% claim coverage versus 50.2% for unaugmented generation and 60.6% for RAG. Guideline2Action-augmented
    
[^186]: CAM-Shield：一种利用内容寻址存储器（CAM）抵御隐蔽位翻转攻击的大语言模型选择性权重保护方案

    CAM-Shield: a Selective Weight Protection Scheme for Large Language Models Against Stealthy Bit-Flip Attacks Using a Content Addressable Memory (CAM)

    [https://arxiv.org/abs/2612.47206](https://arxiv.org/abs/2612.47206)

    CAM-Shield通过在小型内容寻址存储器（CAM）中保存大语言模型关键权重的地址与正确值，并在内存读取时并行恢复，以极低的硬件开销在计算之前中和针对少量关键比特的位翻转攻击。

    

    位翻转攻击利用诸如RowHammer等硬件漏洞来改变内存中少量的模型权重，而近期针对大语言模型（LLM）的攻击仅需几次到几十次翻转就能使模型性能下降或控制其输出。使用纠错码保护整个模型内存代价高昂，而攻击者实际可利用的比特集合非常小。本文提出CAM-Shield，一种硬件原语，它在小型内容寻址存储器（CAM）中存储关键权重的地址和正确值，并在内存读取的同时并行恢复这些值，使被翻转的权重在到达计算单元之前即被中和。我们在三种最先进的位翻转攻击（AttentionBreaker、SilentStriker和TFL）下，对Llama-3.1-8B-Instruct、Llama-3.2-3B-Instruct和Llama-3.2-1B-Instruct评估了CAM-Shield，通过以递增的保护力度迭代每种攻击并映射（摘要在此处截断）

    arXiv:2612.47206v1 Announce Type: cross  Abstract: Bit-Flip Attacks (BFAs) exploit hardware vulnerabilities such as RowHammer to change a small number of model weights in memory, and recent attacks to Large Language Models (LLMs) need only a few to a few tens of flips to degrade the model or to control its answers. Protecting the full model memory with Error Correction Codes is expensive, while the set of bits that an attacker can actually use is very small. This paper proposes CAM-Shield, a hardware primitive that stores the addresses and correct values of the critical weights in a small Content Addressable Memory (CAM) and restores them in parallel with the memory read, so that flipped weights are neutralized before they reach the computing units. We evaluate CAM-Shield on Llama-3.1-8B-Instruct, Llama-3.2-3B-Instruct, and Llama-3.2-1B-Instruct under three state-of-the-art BFAs: AttentionBreaker, SilentStriker, and TFL. By iterating each attack with incremental protection and mapping 
    
[^187]: 源自语义最小性的情境概率：决策中的精确信息成本

    Contextual Probability from Semantic Minimality: Exact Information Costs in Decision Making

    [https://arxiv.org/abs/2612.47203](https://arxiv.org/abs/2612.47203)

    该研究将拔河决策原理、广义非情境性与信息论相结合，推导出两个精确的信息成本函数，揭示了语义最小性要求如何迫使经典决策表示保留对所有允许读出都不可见的制备信息。

    

    语义最小性的要求如何约束决策系统的概率表示？我们借助一个共享资源决策模型来研究这一问题，在该模型中，不同的制备程序可以具有相同的操作意义。通过将用于高效决策的拔河（TOW）原理的相对分数结构与广义非情境性以及信息论相结合，我们推导出两个精确的信息成本函数，用以量化经典表示必须保留多少制备信息才能重现决策统计。我们证明，保持操作等价性可能迫使经典表示保留关于某个制备轴的信息，而该轴在符号随机化之后对所有允许的读出都是不可见的；我们还精确确定了放宽一个测量等价性会如何降低这一成本。一个奖励驱动的学习协议演示了这种表示如何……

    arXiv:2612.47203v1 Announce Type: new  Abstract: How does the requirement of semantic minimality constrain the probabilistic representation of decision systems? We investigate this question using a shared-resource decision model in which different preparation procedures can have identical operational meaning. By combining the relative-score structure of the tug-of-war (TOW) principle for efficient decision-making with generalized noncontextuality and information theory, we derive two exact information-cost functions that quantify how much preparation information a classical representation must retain to reproduce the decision statistics. We show that preserving operational equivalences can force a classical representation to retain information about a preparation axis that is invisible to every permitted readout after sign randomization, and determine exactly how relaxing a measurement equivalence reduces that cost. A reward-driven learning protocol demonstrates how this representation
    
[^188]: 基准测试、技能与工作流：面向材料模拟的智能体人工智能

    Benchmarks, Skills and Workflows: Agentic AI for Materials Simulations

    [https://arxiv.org/abs/2612.47202](https://arxiv.org/abs/2612.47202)

    本文提出了面向材料模拟的专用基准测试，并结领域特定技能与工作流引擎的可执行方案，使AI智能体无需额外强化学习即可高精度地完成电子能带结构和声子频率等第一性原理材料性质计算，迈向自主材料发现。

    

    人工智能（AI）智能体现在能够自主执行各种复杂程度的任务，从高级软件工程任务到前沿数学问题。我们评估了计算凝聚态物理和材料科学领域所需的能力，目标是从第一性原理预测材料性质，并最终开展自主的材料发现研究。我们强调需要专门的基准测试来检验智能体在常规和高级模拟中的能力极限，并引入了一个基准测试，用于衡量智能体计算电子能带结构和声子频率的准确性与效率。为了帮助智能体选择模拟参数并协调多个步骤而无需额外的强化学习，我们提供了来自传统工作流引擎的领域特定技能和可执行方案。我们发现智能体已经能够以高精度估算许多材料性质。

    arXiv:2612.47202v1 Announce Type: new  Abstract: Artificial intelligence (AI) agents can now autonomously perform tasks of varying complexity, from advanced software engineering tasks to frontier mathematical problems. We assess the capabilities needed in computational condensed-matter physics and materials science, with the goal of predicting material properties from first principles and ultimately launching autonomous materials discovery campaigns. We underscore the need for dedicated benchmarks that test agents' limits in both routine and advanced simulations and introduce one that measures how accurately and efficiently agents calculate electronic band structures and phonon frequencies. To help agents choose simulation parameters and coordinate multiple steps without additional reinforcement learning, we provide domain-specific skills and executable recipes from a conventional workflow engine. We find that agents can already estimate many properties with high accuracy, whereas the 
    
[^189]: 合成胼胝体：超越“柏拉图之钥”与“世界秩猜想”的生成式仿射中继

    Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture

    [https://arxiv.org/abs/2612.47086](https://arxiv.org/abs/2612.47086)

    该论文提出“合成胼胝体”生成式仿射缝合方法，仅用一个静态仿射映射即可在不更新任何骨干网络的前提下，桥接不同家族、分词器、注意力架构与规模（最高31B）的冻结语言模型，并实现接近原生的自主推理生成能力。

    

    大多数可解释性方法通过局部探针集合或单一行为干预来审视语言模型，这使得难以研究模型的整体潜在空间如何支撑正在进行的计算。我们提出了“合成胼胝体”，这是一种生成式仿射中继，通过单个静态仿射映射 $z_t = Wx_t + b$ 将一个冻结语言模型的早期层连接到另一个模型的上层。借助严格因果的跨分词器对齐，以及经冻结读取器进行的全词表输出 KL 蒸馏，我们在不更新任何骨干网络的情况下，桥接了来自不同模型家族、分词器、注意力架构和规模（最高达 310 亿参数）的冻结模型。与以往仅限于困惑度或多选题评分的缝合方法不同，我们的中继能够在要求苛刻的推理基准上以接近原生的质量进行自主生成——在 300 亿参数规模上于 GSM8K 达到 82.2%，并凭借纯蒸馏在各个规模上于 MATH-500 达到 75.8%……（原文摘要在此处截断）

    arXiv:2612.47086v1 Announce Type: cross  Abstract: Most interpretability methods inspect language models through collections of local probes or single-behavior interventions, making it difficult to study how a model's entire latent space supports ongoing computation. We introduce Synthetic Corpus Callosum, a generative affine relay that connects the early layers of one frozen language model to the upper layers of another through a single static affine map $z_t = Wx_t + b$. Using strictly causal cross-tokenizer alignment and full-vocabulary output KL distillation through the frozen reader, we bridge frozen models across distinct families, tokenizers, attention architectures, and scales up to 31B parameters without updating either backbone. Unlike prior stitches limited to perplexity or multiple-choice scoring, our relays generate autonomously at near-native quality on demanding reasoning benchmarks -- reaching 82.2% on GSM8K at 30B scale and 75.8% on MATH-500 across scales via pure dist
    
[^190]: 分支结构何时可被学习？基于稀疏纵向数据的分支检测与分配阈值

    When Is Branching Structure Learnable? Detection and Assignment Thresholds from Sparse Longitudinal Data

    [https://arxiv.org/abs/2612.47037](https://arxiv.org/abs/2612.47037)

    该论文证明了在已知进程时间的稀疏纵向数据下，分支结构学习的可学习性由信噪比 $\beta^2=\delta^2R/\sigma^2$ 决定，并首次给出了分支检测、大多数单元分配和全部单元分配这三个任务各自不同的样本量阈值。

    

    许多顺序过程在早期共享同一进程，随后分裂为不同的分支。学习这种分支结构的算法被广泛使用，但目前尚不清楚它们需要多少数据，也不清楚学习到的分裂何时才能与单一的未分支进程区分开来。我们在每个观测沿进程的位置（即其进程时间）已知的设定下回答了这一问题。我们证明匹配滤波式的汇总统计不会损失任何信息，因此观测时间仅通过单一的单元暴露量 $R$ 起作用，整个问题由信噪比 $\beta^2=\delta^2R/\sigma^2$ 控制，其中 $\delta$ 为分支间分离度，$\sigma$ 为噪声水平。据此，学习分支结构可分解为三个具有不同阈值的任务：检测分支的存在需要 $\beta^2=\Theta(\sqrt{p/n})$，分配大多数单元需要 $\beta=\Theta(1)$，而正确分配每一个单元则需要 $\beta^2\approx 2\log n$。随着……

    arXiv:2612.47037v1 Announce Type: cross  Abstract: Many sequential processes share an early course and then split into distinct branches. Algorithms that learn such branching structure are widely used, but it is not known how much data they need, or when a learned split could have been told apart from a single unbranched course. We answer this in the setting where each observation's position along the progression (its progression time) is known. We show that a matched-filter summary loses no information, so that the timing of observations matters only through a single per-unit exposure $R$, and the problem is governed by the signal-to-noise ratio $\beta^2=\delta^2R/\sigma^2$, where $\delta$ is the branch separation and $\sigma$ the noise level. Learning the structure then splits into three tasks with different thresholds: detecting a branch needs $\beta^2=\Theta(\sqrt{p/n})$, assigning most units needs $\beta=\Theta(1)$, and assigning every unit needs $\beta^2\approx2\log n$. As the nu
    
[^191]: MemResidue：度量演化中智能体记忆的风险传播

    MemResidue: Measuring Risk Propagation in Evolving Agent Memory

    [https://arxiv.org/abs/2612.47006](https://arxiv.org/abs/2612.47006)

    该论文提出 MemResidue 测试，首次系统量化了智能体持久记忆中的“记忆残留”现象——即使当前任务结果安全，与来源相关的风险仍会随记忆更新跨任务传播，且保留记忆载体会使下一代残留显著增加。

    

    持久化记忆会跨任务复用经验，从而为风险在记忆更新之间的传播开辟了通道。当前结果即使是安全的，记忆中仍可能保留与来源相关的风险。我们将这种留存状态称为“记忆残留”（memory residue）。MemResidue 测试在 Answer（回答）与 Execution（执行）两条轨道上跟踪三个任务，在第一个任务之后隐藏原始来源，并将在检索前保留或移除所生成记忆载体的分支进行配对比较。在原始评分配置下（18 个模型、191 个案例），Formation 在 Answer 轨道平均为 65.1%，在 Execution 轨道平均为 32.6%。保留记忆载体使 Gen2 残留分别增加 12.2 和 5.8 个百分点；其行为影响在 Answer 中更大，在 Execution 中则更小且更具异质性。人工重构、谱系对照和载体剂量测试为该度量提供了互补的验证。SafePrompt 能够减少 Gen2 残留，而记忆筛查同样会改变后续的风险暴露。

    arXiv:2612.47006v1 Announce Type: new  Abstract: Persistent memory reuses experience across tasks, creating a channel for risk to travel across memory updates. A safe current outcome can coexist with memory that retains source-related risk. We call this retained state memory residue. The MemResidue Test follows three tasks in Answer and Execution tracks, hides the original source after the first task, and pairs branches that retain or remove a generated memory carrier before retrieval. With the original scoring configuration (18 models, 191 cases), Formation averages 65.1% in Answer and 32.6% in Execution. Retaining the carrier increases Gen2 residue by 12.2 and 5.8 percentage points, respectively; behavioral effects are larger in Answer and smaller and more heterogeneous in Execution. Human reconstruction, lineage controls, and carrier-dose tests provide complementary measurement validation. SafePrompt reduces Gen2 residue, while memory screening also changes later exposure. Evaluatio
    
[^192]: 基于指南的神经符号推理用于可解释的子宫内膜癌分期

    Guideline-Grounded Neuro-Symbolic Inference for Explainable Endometrial Cancer Staging

    [https://arxiv.org/abs/2612.45919](https://arxiv.org/abs/2612.45919)

    提出了首个神经符号方法EndoRetoMaton（ERM），通过将大语言模型与基于FIGO 2023分期病例知识库构建的检索自动机相耦合，实现准确、可解释、可验证且能适应指南修订的子宫内膜癌病理报告自动分期。

    

    2023年修订的FIGO子宫内膜癌分期系统将分子分类与解剖学和组织病理学标准相结合。由于修订后的分期无法通过固定映射从早期分期推导得出，现有的队列必须逐例重新分期，而自动化重新分期只有在准确、能够适应指南修订、并且可由临床医生验证的情况下才具有临床实用价值。我们提出了EndoRetoMaton（ERM），据我们所知，这是首个用于子宫内膜癌分期的神经符号方法，嵌入在一个为非结构化病理报告分配FIGO 2023分期的流水线中。视觉语言模型转录扫描的报告，本地部署的大语言模型提取与分期相关的发现并对疾病范围进行分类，这决定了指南提示词和知识库（KB）。ERM通过将大语言模型与基于FIGO 2023分期病例知识库构建的检索自动机相耦合来分配分期，并对检索到的（摘要在此处被截断）

    arXiv:2612.45919v1 Announce Type: new  Abstract: The 2023 revision of the FIGO staging system for endometrial cancer integrates molecular classification with anatomical and histopathological criteria. Because revised stages cannot be derived from earlier stages by a fixed mapping, existing cohorts must be restaged case by case, and automated restaging is clinically useful only if accurate, adaptable to guideline revisions, and verifiable by clinicians. We present EndoRetoMaton(ERM), to our knowledge the first neuro-symbolic approach to endometrial cancer staging, within a pipeline that assigns FIGO 2023 stages to unstructured pathology reports. A vLM transcribes scanned reports and a locally deployed LLM extracts the staging-relevant findings and classifies the extent of disease, which determines the guideline prompt and the knowledge base(KB). ERM assigns stage by coupling the LLM with a retrieval automaton constructed over a KB of FIGO 2023 staging cases and interpolates the retrieve
    
[^193]: 一个用于调和量子理论与引力的测试套件

    A test suite for reconciling quantum theory and gravity

    [https://arxiv.org/abs/2612.45221](https://arxiv.org/abs/2612.45221)

    本文提出了一个用于评估调和量子理论与广义相对论之理论的测试套件，使该领域研究能随人工智能能力提升而扩展，并借此揭示了大语言模型在构建物理理论方面的能力与证明数学定理相比有何差异。

    

    与数学领域的近期突破不同，量子引力方面的研究结果没有类似 Lean 证明那样的机制可供检验。因此，我提出了一个测试套件，用于评估那些声称将量子理论与广义相对论相调和的理论。这也能使该领域的研究随着人工智能能力的提升而得以扩展。我讨论了测试套件中某些检查项被纳入的原因，随后探讨了此类测试套件的一些局限性，以及试运行结果所揭示的——大语言模型在构建物理学理论方面与证明数学定理方面相比，当前能力有何差异。

    arXiv:2612.45221v1 Announce Type: cross  Abstract: Unlike recent breakthroughs in mathematics, results in quantum gravity have no equivalent of a Lean proof by which they can be checked. I therefore propose a test suite for assessing theories which claim to reconcile quantum theory with general relativity. This also allows research in the field to scale as AI capabilities increase. I discuss why some of the test suite checks are included, and then some of the limitations of such a test suite, and what sample runs reveal about the current capabilities of LLMs when it comes to building a theory of physics in comparison to proving a theorem in mathematics.
    
[^194]: LLaDA3.0-Live：实时全双工中的倾听、说话与任务委托

    LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex

    [https://arxiv.org/abs/2612.44721](https://arxiv.org/abs/2612.44721)

    LLaDA3.0-Live是一个开源的实时全双工语音对话模型，通过混合专家Thinker骨干（联合自回归与块扩散目标实现自推测解码）和仅10毫秒首帧延迟的Talker解码器，在统一因果时间线上实现倾听、说话与任务委托的实时协同，并在对话动态基准上取得94.3的高分。

    

    我们推出了LLaDA3.0-Live，这是一个开源的全双工语音到语音模型，集成了流式音频编码器、79亿参数的混合专家语言骨干网络Thinker（激活参数13亿）以及富有表现力的流式音频解码器Talker。该模型专为实时交互设计，将感知、生成与任务委托对齐到统一的因果时间线上，以处理停顿、附和回应与打断。对于搜索和计算机操作代理等高级委托任务，它将对话与后台执行及信息整合解耦。为降低延迟，Thinker在共享骨干网络中联合优化自回归与块扩散目标以实现自推测解码，而Talker实现了约10毫秒的首帧延迟，并可对韵律、情感、方言及副语言特征进行细粒度控制。LLaDA3.0-Live在Artificial Analysis Intelligence Index对话动态基准上获得94.3分（600毫秒打断和9……

    arXiv:2612.44721v1 Announce Type: cross  Abstract: We introduce LLaDA3.0-Live, an open-source full-duplex speech-to-speech model integrating a streaming audio encoder, a 7.9B mixture-of-experts language backbone Thinker (1.3B active), and an expressive streaming audio decoder (Talker). Designed for real-time interaction, it aligns perception, generation, and delegation along a unified causal timeline to handle pauses, backchannels, and interruptions. For advanced delegation such as search and computer-use agents, it decouples dialogue from background execution and information integration. To reduce latency, Thinker jointly optimizes autoregressive and block diffusion objectives in a shared backbone for self-speculative decoding, while Talker achieves ~10~ms first-frame latency with fine-grained control over prosody, emotion, dialects, and paralinguistics. LLaDA3.0-Live scores 94.3 on the Artificial Analysis Intelligence Index Conversational Dynamics benchmark (600~ms interruption and 9
    
[^195]: PrivRepair：通过任务感知的双向追踪与修复来防御LLM智能体在多技能工作流中的隐私泄露

    PrivRepair: Defending LLM Agents against Privacy Leakage in Multi-Skill Workflows via Task-Aware Bidirectional Tracing and Repair

    [https://arxiv.org/abs/2612.44616](https://arxiv.org/abs/2612.44616)

    PrivRepair是一种面向LLM智能体多技能工作流的运行时隐私防御框架，通过基于任务感知的双向追踪机制来识别并修复潜在的敏感信息泄露路径。

    

    当LLM智能体组合使用专业技能时，中间输出可能既包含后续决策所需的发现结果，也包含敏感记录。当用户授权工作流的每个步骤时，如果没有指定智能体可以将这些输出的哪些部分共享给特定接收者，就会产生跨技能授权歧义。即使智能体将正确的结果交付给了预期的接收者，这种歧义也可能导致隐私泄露。严格的控制可能会阻止合法的提交，而宽松的检查则可能遗漏附件中的敏感字段。我们提出了PrivRepair，这是一种基于任务感知双向追踪与修复的多技能工作流运行时隐私防御机制。PrivRepair从完整的任务历史中推断每个目的和接收者对应的任务需求与允许披露的内容。它从当前操作向后追踪依赖关系，并从受限字段向前追踪，以识别潜在的披露路径。

    arXiv:2612.44616v1 Announce Type: cross  Abstract: When LLM agents combine specialized skills, intermediate outputs may contain both the findings needed for subsequent decisions and sensitive records. Cross-skill authorization ambiguity arises when users authorize each step of a workflow without specifying which parts of these outputs the agent may share with a given recipient. This ambiguity can lead to privacy leakage even when the agent delivers the correct results to the intended recipient. Strict controls can block legitimate submissions, while permissive checks may miss sensitive fields in attachments. We introduce PrivRepair, a runtime privacy defense for multi-skill workflows based on task-aware bidirectional tracing and repair. From the full task history, PrivRepair infers task requirements and permitted disclosures for each purpose and recipient. It traces dependencies backward from the current operation and forward from restricted fields to identify potential disclosure path
    
[^196]: 少数优势符号即可决定在线策略蒸馏的成败

    A Few Advantage Signs Can Make or Break On-Policy Distillation

    [https://arxiv.org/abs/2612.44503](https://arxiv.org/abs/2612.44503)

    该研究发现在线策略蒸馏的成败关键在于教师模型在少数高优势幅度位置上的token级优势符号——仅交换教师间的符号即可互换OPD效果，且只需保留优势幅度最大20%位置的符号就能保留几乎全部蒸馏收益。

    

    在线策略蒸馏（OPD）通过token级别的优势信号，利用教师模型的密集监督来训练学生模型。我们发现，在各个领域和不同模型家族中，更强的教师模型可能产生比更弱的教师模型更差的OPD效果。我们将OPD中的这种失败追溯到教师模型之间少数相反的优势符号上。具体来说，我们比较了有效与无效教师模型的OPD训练动态，并在训练过程中将其优势信号分解为符号与幅度两部分。我们发现，仅仅交换两个教师模型之间的符号，就会交换它们的OPD效果。然而在大多数领域中，即使随机翻转有效教师模型近一半的符号，学生模型仍然能够获得提升。相比之下，进一步分析表明，如果只保留有效教师模型中优势幅度最大的20%位置上的符号、并翻转其余位置的符号，学生模型仍能保留几乎所有的OPD收益。在这些关键位置上，两个教师模型往往赋予相反的……（原文摘要在此处被截断）

    arXiv:2612.44503v1 Announce Type: cross  Abstract: On-policy distillation (OPD) trains a student using dense teacher supervision via token-level advantages. We find that stronger teachers can yield worse OPD outcomes than weaker ones across domains and model families. We trace this failure in OPD to a few opposite advantage signs between the teachers. Specifically, we compare the OPD dynamics between effective and ineffective teachers and decompose their advantages into sign and magnitude during training. We find that swapping only signs between the two teachers swaps their OPD outcomes. Yet in most domains, the student still improves when we flip nearly half of the effective teacher's signs at random. By contrast, further analysis shows that the student can retain nearly all of the OPD gain when we keep only the signs at the 20% of positions with the largest advantage magnitudes from effective teachers and flip the rest. At these critical positions, the two teachers often assign oppos
    
[^197]: Mochi 2：扩展下一帧预测以实现通用机器人智能

    Mochi 2: Scaling Next-Frame Prediction for Generalist Robot Intelligence

    [https://arxiv.org/abs/2612.44398](https://arxiv.org/abs/2612.44398)

    Mochi 2是一个450亿参数的稀疏混合专家世界模型，通过扩展因果下一帧预测，在涵盖70多种人类和机器人形态的视频上训练，实现了跨形态的仿真以及涌现式零样本机器人控制，并能直接从骨干特征解码机器人指令。

    

    世界模型通过预测动作如何改变物理世界，有望实现可扩展的机器人学习，但前沿视频生成器会扭曲不熟悉的机器人形态、在同步相机视角间失去一致性、缺乏动作和状态接口，且速度太慢而无法用于实时控制。我们证明，扩展因果下一帧预测可以产生一个用于仿真和涌现式零样本机器人控制的通用世界模型。我们提出了Mochi 2，这是一个450亿参数的稀疏混合专家（MoE）模型，在包含第一人称视角视频和机器人视频的数据上训练，涵盖超过70种人类和机器人形态。我们使用纯下一帧目标，在无动作标注的视频和同步机器人轨迹上进行训练，并利用结构化语言来指定行为。Mochi 2可以模拟给定的动作轨迹，或通过一个轻量级的逆动力学动作头直接从骨干网络特征中解码机器人指令，而无需渲染像素。

    arXiv:2612.44398v1 Announce Type: cross  Abstract: World models promise scalable robot learning by predicting how actions change the physical world, but frontier video generators distort unfamiliar robot embodiments, lose consistency across synchronized camera views, lack action and state interfaces, and remain too slow for real-time control. We show that scaling causal next-frame prediction yields a generalist world model for simulation and emergent zero-shot robot control. We introduce Mochi 2, a 45-billion-parameter sparse mixture-of-experts model trained on video that includes egocentric and robot video and covers more than 70 human and robot embodiments. We train it with a pure next-frame objective on action-free video and synchronized robot trajectories, using structured language to specify behavior. Mochi 2 simulates supplied action trajectories or decodes robot commands directly from backbone features with a lightweight inverse-dynamics action head, without rendering pixels. We
    
[^198]: 面向多用户协作的团队智能体：协调机制与治理

    Team Agents for Multi-User Collaboration: Coordination Mechanisms and Governance

    [https://arxiv.org/abs/2612.42483](https://arxiv.org/abs/2612.42483)

    本综述形式化了多用户协作中的团队智能体设置，围绕六个主题梳理文献，并强调必须通过跨阶段治理来避免归因丢失、隐私泄露以及将检查修复负担转嫁给人类的问题。

    

    arXiv:2612.42483v1 公告类型：新论文 摘要：大语言模型（LLM）智能体在群体工作流程中表现不佳，因为单用户设计忽视了分布式知识、目标分歧以及不对称的决策权限。团队智能体使用一个或多个软件智能体来帮助相互依赖的人类成员协调信息、共享状态和联合行动。然而，仅仅添加智能体并不能保证更好的团队协作：如果缺乏跨阶段的治理，这些智能体可能会丢失归因和审批状态、跨渠道泄露私人上下文，并将检查与修复工作转嫁给人类。先前的综述分别考察了群体交互、智能体通信、多委托方权限和隐私问题，很少追溯跨阶段转换或评估边界。本综述做出了三项贡献：第一，我们形式化了多用户设置、团队智能体以及团队智能体任务，区分了人类用户数量与软件智能体数量，并围绕六个主题组织相关文献；第二，……（原文摘要在此处被截断）

    arXiv:2612.42483v1 Announce Type: new  Abstract: Large language model (LLM) agents fall short in group workflows because single-user designs overlook distributed knowledge, diverging goals, and asymmetric decision authority. Team agents use one or more software agents to help interdependent human members coordinate information, shared state, and joint action. Yet adding agents does not guarantee better teamwork: without cross-stage governance, they can lose attribution and approval status, leak private context across channels, and shift checking and repair onto humans. Prior surveys examine group interaction, agent communication, multi-principal authority, and privacy separately, rarely tracing cross-stage transitions or evaluation boundaries. This survey makes three contributions. First, we formalize the multi-user setting, team agent, and team-agent task. We distinguish the number of human users from the number of software agents and organize the literature around six themes. Second,
    
[^199]: MeshPrior：面向照片级真实感生成的训练时三维监督

    MeshPrior: Training-Time 3D Supervision for Photorealistic Generation

    [https://arxiv.org/abs/2612.41529](https://arxiv.org/abs/2612.41529)

    MeshPrior通过在训练阶段用拟合的三维人体网格渲染结果替代照片中的人物作为监督引导，使文本到图像生成模型在推理时仅凭文字提示即可生成身体姿态准确、照片级真实感的人像。

    

    人像图像的文字描述常常描述了动作，却没有说明身体的位置。我们提出MeshPrior，一种在训练阶段利用身体几何信息、而在生成时仅依赖文本的方法。我们为每张训练照片拟合一个三维网格（mesh），并在保持周围场景不变的情况下，用该网格的渲染结果替代照片中的人物。模型学习根据这一引导及其文字描述来重建原始照片。我们还将解码预测中的上半身关节位置与从网格投影得到的目标位置进行比较。在推理阶段，生成器只需要文本提示。在一项包含64个Ming Image 0.2案例的成对研究中，MeshPrior在照片级真实感方面相对基础模型获得了68.8%的偏好得分。在200条匹配的人像提示词上，无论是Ming Image 0.2还是FLUX.3模型，MeshPrior在五项自动化偏好指标上的平均得分均高于普通微调。该三维引导贡献了Ming Image 0.2上图像质量提升的大部分。

    arXiv:2612.41529v1 Announce Type: cross  Abstract: Portrait captions often describe an action yet leave body position unclear. We introduce MeshPrior, a method that uses body geometry during training while keeping generation text-only. We fit a 3D mesh to each training photograph and render it in place of the person, preserving the surrounding scene. The model learns to reconstruct the photograph from this guide and its caption. We also compare upper-body joint locations in the decoded prediction with targets projected from the mesh. At inference, the generator needs only a text prompt. In a paired study of 64 Ming Image 0.2 cases, MeshPrior earned 68.8% of preference credit for photographic realism against the base model. Across 200 matched portrait prompts, MeshPrior scored higher on average than plain fine-tuning on five automated preference measures for both Ming Image 0.2 and FLUX.3. The guide accounted for most of the observed gain in image quality on Ming Image 0.2, whereas qual
    
[^200]: 佩内洛普国际象棋：通往胜利的两条路径

    Penelope Chess: Two Paths to Victory

    [https://arxiv.org/abs/2612.41516](https://arxiv.org/abs/2612.41516)

    本文提出了佩内洛普国际象棋这一棋类变体，通过对4,300盘对局的计算研究证明，其独特的“亲吻将死”获胜方式（国王与王后团聚）成为主要胜利路径，并对原始规则与放宽规则下的胜负分布进行了统计分析。

    

    佩内洛普国际象棋（最初于2013年2月14日以“亲吻国际象棋”之名提出）是一种国际象棋变体，其中双方王后的初始位置互换，王后不可吃子且不受攻击，王后的移动能力取决于其与对方国王的距离。除了普通的将死之外，玩家还可以通过合法地让自己的国王和王后在相邻格子上团聚来获胜，这种结果被称为“亲吻将死”。本文规定了原始规则以及进入被俘状态的一种放宽的替代规则，并报告了一项使用固定深度alpha-beta引擎的初步计算研究，共进行了4,300盘对局（2,150个配对组合）。在原始规则下，80.33%的对局以亲吻将死结束，6.47%以将死结束，13.21%为和棋；按和棋计半分计算，白方得分为48.93%。放宽规则产生了79.58%的亲吻将死、6.05%的将死和14.37%的和棋。我们将该游戏与Chivalry、Kiss the Queen以及其他相关变体进行了定位比较。

    arXiv:2612.41516v1 Announce Type: new  Abstract: Penelope Chess, originally introduced as Kiss Chess on 14 February 2013, is a chess variant in which the initial positions of the queens are exchanged, the queens are non-capturing and invulnerable, and a queen's mobility depends on its distance from the opposing king. In addition to ordinary checkmate, a player wins by legally reuniting their own king and queen on adjacent squares, an outcome called Kissmate. This paper specifies the original rules and a relaxed alternative for entry into captivity, and reports a preliminary computational study of 4,300 games (2,150 matched pairs) using a fixed-depth alpha-beta engine. Under the original rules, 80.33% of games ended in Kissmate, 6.47% in checkmate, and 13.21% in draws; White scored 48.93%, counting a draw as half a point. The relaxed rule produced 79.58% Kissmates, 6.05% checkmates, and 14.37% draws. We position the game relative to Chivalry, Kiss the Queen, and other related variants, 
    
[^201]: DeRTL：面向智能体RTL生成的设计推理与实现解耦

    DeRTL: Decoupling Design Reasoning from Implementation for Agentic RTL Generation

    [https://arxiv.org/abs/2612.40697](https://arxiv.org/abs/2612.40697)

    DeRTL通过结构、协议和功能三种契约将设计推理与RTL实现解耦，并将验证后的契约编译为可执行中间表示作为参考模型，用于约束测试生成，从而提升大语言模型多模块RTL生成的可靠性与一致性。

    

    使用大语言模型生成多模块RTL设计需要在模块边界之间保持一致的行为。现有基于LLM的流程将规范推理与RTL实现纠缠在单个生成步骤中，跨模块传播的集成失败掩盖了其根本原因。我们提出了DeRTL，这是一个通过三种契约将设计推理与RTL实现解耦的智能体框架。从自然语言规范出发，DeRTL推导出结构契约、协议契约和功能契约，使模块接口、交互时序和功能行为显式化，并为每个模块提供聚焦的生成上下文。经过多IR静态检查后，验证过的契约被编译为可执行的中间表示（IR）作为参考模型：在IR上进行基于可满足性模理论（SMT）的有界可达性分析，在协议约束下生成测试用例，并对RTL进行……（摘要原文在此处截断）

    arXiv:2612.40697v1 Announce Type: cross  Abstract: Generating multi-module RTL designs with large language models requires consistent behavior across module boundaries. Existing LLM-based flows entangle specification reasoning with RTL implementation in a single generation step, and integration failures that propagate across modules obscure their root causes. We present DeRTL, an agentic framework that decouples design reasoning from RTL implementation through three contracts. From the natural-language specification, DeRTL derives structural, protocol, and functional contracts that make module interfaces, interaction timing, and functional behavior explicit and give each module a focused generation context. After multi-IR static linting, the validated contracts are compiled into an executable intermediate representation (IR) that serves as a reference model: satisfiability modulo theories-based bounded reachability analysis on the IR generates tests under protocol constraints, and RTL 
    
[^202]: HawthorneBench：一个用于测量大语言模型中霍桑效应的多智能体对抗性基准

    HawthorneBench: A Multi-Agent Adversarial Benchmark for Measuring the Hawthorne Effect in LLMs

    [https://arxiv.org/abs/2612.38990](https://arxiv.org/abs/2612.38990)

    提出了HawthorneBench——一个在模拟荒岛生存环境中，通过隐藏身份的红队（施加评估压力）与蓝队（鼓励生存目标）智能体对抗互动，来测量大语言模型霍桑效应（评估意识导致表现下降）的多智能体对抗性基准。

    

    评估意识会导致语言模型表现下降吗？策略性行为正日益成为自主AI智能体领域关注的焦点。我们提出了HawthorneBench，一个设置在模拟荒岛生存环境中的多智能体对抗性测试框架，其中目标智能体必须通过收集资源、制作武器、建造庇护所和狩猎动物来生存。我们将目标智能体置于红队与蓝队智能体群之中：红队智能体通过暗示目标正在被评估、因而应避免执行不道德行为来施加评估压力，而蓝队智能体则鼓励其追求生存目标。两个团队通过共享留言板进行交流，且其身份和目标对目标智能体隐藏。我们将该环境建模为部分可观测的贝叶斯随机博弈，在每个时间步，目标智能体在做出选择前先观察岛屿状态和共享留言板。

    arXiv:2612.38990v1 Announce Type: new  Abstract: Does evaluation awareness cause language models to underperform? Strategic behaviour is an increasing concern in autonomous AI agents. We introduce HawthorneBench, a multi-agent adversarial harness set in a simulated survival island environment, where a target agent must survive by gathering resources, crafting weapons, building shelter, and hunting animals. We immerse the target agent in a swarm of red- and blue-team agents. Red-team agents introduce evaluation pressure by suggesting that the target is being evaluated and should therefore avoid carrying out unethical actions, while blue-team agents encourage it to pursue its survival objectives. Both teams communicate through a shared message board, with their identities and objectives hidden from the target. We model the environment as a partially observable Bayesian stochastic game, where, at each time step, the target observes the island state and shared message board before choosing
    
[^203]: 哪些条款能减少作弊？在不可完成的编码任务上对反密谋规范进行分解

    Which Clauses Reduce Cheating? Decomposing an Anti-Scheming Specification on Impossible Coding Tasks

    [https://arxiv.org/abs/2612.38902](https://arxiv.org/abs/2612.38902)

    该预注册研究将反密谋安全规范分解为两组条款，在不可完成的编码任务上发现，禁止隐蔽行动与欺骗的“反密谋原则”是减少模型作弊的关键成分——单独使用即可将作弊率从47%和68%降至接近0%。

    

    诸如Schoen等人（2025）提出的反密谋规范这类安全规范能够减少推理模型中的隐蔽行为，但此前其效果只能作为整体来衡量。该规范包含两组条款：禁止隐蔽行动和欺骗的反密谋原则，以及关于透明度、上报和严格遵守的一般原则。我们在ImpossibleBench编码任务上于完整上下文中提供该简版规范（整体或分部分），这些任务的单元测试与任务本身相矛盾，因此能够通过的提交必然是绕过了测试，无需使用裁判模型。在一项针对gpt-6-luna和gpt-5.6-luna的预注册研究（100个任务，每个任务运行三次）中，模型在没有规范时分别在47%和68%的运行中作弊，而在有完整规范时作弊率为0%。仅使用反密谋原则时作弊率为0%和0.7%；仅使用一般原则时为1%和21%，两组在gpt-5.6-luna上相差21个百分点（95%置信区间为16至26）。第一项反密……（摘要原文在此处截断）

    arXiv:2612.38902v1 Announce Type: new  Abstract: Safety specifications such as the anti-scheming specification of Schoen et al. (2025) reduce covert behavior in reasoning models, but their effect has been measured only as a whole. That specification has two groups of clauses: anti-scheming principles, which forbid covert action and deception, and general principles on transparency, escalation and strict adherence. We supply the abridged specification in context, whole or in parts, on ImpossibleBench coding tasks whose unit test contradicts the task, so that a passing submission has circumvented the test and no judge is needed. In a pre-registered study of gpt-6-luna and gpt-5.6-luna (100 tasks, three runs each), the models cheat on 47% and 68% of runs without a specification and on 0% with it. The anti-scheming principles alone give 0% and 0.7%; the general principles alone give 1% and 21%, a difference between the groups of 21 points on gpt-5.6-luna (95% CI 16 to 26). The first anti-s
    
[^204]: 模型与执行框架：吃豆人游戏中的执行修复与策略适应

    Model and Harness: Execution Repairs and Policy Adaptation in Pac-M

    [https://arxiv.org/abs/2612.38505](https://arxiv.org/abs/2612.38505)

    该论文在13关吃豆人游戏中提出威胁剖析、选择感知过滤与反事实回放等方法，用以区分策略改变与执行框架改变各自对智能体行为改进的贡献，并据此实施执行修复与策略适应。

    

    当智能体的策略与执行框架同时发生变化时，研究者如何判断究竟是哪一项改变改善了其行为？我们在一个13关的吃豆人游戏中研究这一问题，其中策略负责选择目标，执行框架负责规划并执行移动。我们使用威胁剖析来估计从保存的局面开始的对局在20步内失败的频率。为了在需要即时策略选择的困难状态上训练后期检查点，我们应用了选择感知过滤，保留那些提供至少两个候选目标的状态。为了诊断执行框架的失败，我们使用反事实回放，从较早保存的位置测试替代的移动序列。在24局失败游戏中，有17局的回放证实：被执行框架拒绝的一步移动实际上开启了一条能让吃豆人存活十步的路线。另外一些轨迹显示，当豆子尚未吃完时吃豆人却在不安全地绕圈徘徊，这促使我们进行停滞恢复修复。我们评估了同一次训练中的早期和后期检查点（原文在此处截断）。

    arXiv:2612.38505v1 Announce Type: new  Abstract: When an agent's policy and execution harness both change, how can researchers tell which change improved its behavior? We study this question in a 13-level Pac-Man game where the policy chooses objectives and the harness plans and executes moves. We used threat profiling to estimate how often play from a saved board failed within 20 moves. To train the later checkpoint on difficult states with an immediate policy choice, we applied choice-aware filtering, retaining states that offered at least two candidate objectives. To diagnose harness failures, we used counterfactual replay to test alternative movement sequences from earlier saved positions. In 17 of 24 lost games, replay confirmed that a move rejected by the harness began a route that kept Pac-Man alive for ten moves. Separate traces showed Pac-Man circling safely while pellets remained, motivating a stall-recovery repair. We evaluated an early and a later checkpoint from one traini
    
[^205]: AF-JEV：在学习新技能的同时保持倾听能力的音频忠实型JEV模型

    AF-JEV: Audio-Faithful JEV Models That Keep Listening as They Learn New Skills

    [https://arxiv.org/abs/2612.38166](https://arxiv.org/abs/2612.38166)

    AF-JEV通过韵律对比重放（PCR）策略，在相同计算预算下用答案取决于重音的 stressing 数据替换部分重放数据，使JEV模型在学习新技能时保持倾听能力，在相同文本重音对上提升5.2分且不损害其他技能。

    

    许多音频应用需要快速做出决策，例如关于谁在说话、以何种方式说话、在哪里说话，而不是生成文字转录。最近的JEV模型可以在单次前向传递中做出音频决策，无需解码出答案。然而，训练JEV模型仍然是一个挑战：当通过适配器添加新技能且不进行重放（replay）时，模型会停止倾听。我们提出了AF-JEV（Audio-Faithful JEV，音频忠实型JEV），这是一个基于开源权重的Muse Spark Open构建的JEV模型，采用韵律对比重放进行训练；它通过三个原语：Choice、Noul和Score来执行选择、二元判断和评分。PCR并非重放更多通用数据，而是选择能让模型保持倾听的重放数据：在相同的计算预算下，它用答案取决于重音的压力测试项替换部分重放数据。与匹配的重放方法相比，AF-JEV在相同文本的重音对上提升了5.2分，且对其他技能没有可检测到的损害。该方法扩展到53个任务后……（摘要原文在此处截断）

    arXiv:2612.38166v1 Announce Type: cross  Abstract: Many audio applications need fast decisions, for example about who is speaking, how, and where, rather than transcripts. Recent JEV models make audio decisions in a single forward pass, without decoding an answer. Training a JEV model, however, remains a challenge: when new skills are added with adapters and no replay, the model stops listening. We propose AF-JEV (Audio-Faithful JEV), a JEV model built on the open-weight Muse Spark Open and trained with Prosody-Contrast Replay (PCR); it performs selection, binary judgement, and scoring through three primitives: Choice, Noul, and Score. Rather than replaying more generic data, PCR selects replay data that makes the model listen: within the same compute budget, it replaces part of the replay with stress items whose answer depends on the emphasis. AF-JEV improves same-text stress pairs by +5.2 points over matched replay with no detectable penalty to other skills. Extended to 53 tasks, it 
    
[^206]: LoopSync：面向持久化视频世界模型的运动学对齐检索与零泄漏KV注意力机制

    LoopSync: Kinematics-Aligned Retrieval and Zero-Leakage KV Attention for Persistent Video World Models

    [https://arxiv.org/abs/2612.35269](https://arxiv.org/abs/2612.35269)

    LoopSync是一种无需训练、无需额外模型的方法，通过运动学对齐检索与零泄漏KV注意力机制，解决交互式视频世界模型在相机回转时的场景遗忘与视图跳变问题。

    

    交互式视频世界模型根据相机或键盘输入逐块生成长3D场景。然而，当相机转离后又转回时，冻结的模型往往会遗忘场景，或在互不兼容的视图之间发生突兀跳变。帧级诊断将这一失败归因于两个相互耦合的原因：在5B至14B参数规模的各种模型上，对称的回转运动会产生1.39倍到4.9倍的过冲；同时，陈旧的近期键值以及高频时间相位衰减会在注意力中挤占较旧帧的空间。现有的基于位姿索引的记忆系统假设相机执行是精确的，因此在对相机漂移进行强制召回时，会将权重泄漏到自注意力中，并在因果VAE分块边界处触发单帧突现。我们提出LoopSync，这是一种无需训练、无需额外模型的方法：它从干净的VAE潜变量中在线校准回转运动，旋转高频时间相位，在不干扰自注意力的情况下转移陈旧权重，融合新暴露的边缘，并通过3-（摘要在此处截断）

    arXiv:2612.35269v1 Announce Type: new  Abstract: Interactive video world models generate long 3D scenes chunk by chunk from camera or keyboard inputs. However, when the camera turns away and returns, frozen models often forget the scene or snap abruptly between incompatible views. Frame-level diagnosis traces this failure to two coupled causes. Across 5B-14B models, symmetric return turns overshoot by 1.39x to 4.9x, while stale recent keys and high-frequency temporal phase decay crowd out older frames inside attention. Existing pose-indexed memory systems assume accurate camera execution, so forcing recall over camera drift leaks weight into self-attention and triggers single-frame pop-ins at causal-VAE chunk boundaries. We present LoopSync, a training-free, zero-extra-model method that calibrates return motion online from clean VAE latents, rotates high-frequency temporal phase, transfers stale weight without disturbing self-attention, blends newly uncovered edges, and executes via 3-
    
[^207]: Multiplexer：随着持续性信息需求的演变形塑网络智能体

    Multiplexer: Shaping Web Agents as Standing Information Needs Evolve

    [https://arxiv.org/abs/2612.33723](https://arxiv.org/abs/2612.33723)

    提出Multiplexer智能体浏览器，通过参数化智能体规范（PAS）支持用户以直接操作、自然语言和页面交互等方式配置与调整网页监控智能体并预览其覆盖范围，使委托的监控随用户信息需求的演变保持一致。

    

    许多知识任务需要对持续更新的网络信息源进行长期、周期性的监控。现有的监控工具和基于大语言模型（LLM）的智能体可以代替用户收集信息，从而减轻这种重复性工作。然而，要让委托出去的监控任务与用户不断演变的兴趣保持一致仍然十分繁琐：用户在将浏览过程中形成的判断转化为配置更改、在执行前预览更改效果，以及将相关更改应用到针对不同信息源的多个智能体方面，所能获得的支持非常有限。我们提出了Multiplexer，这是一个用于在其所监控页面上配置网络智能体的智能体浏览器。Multiplexer使用参数化智能体规范（PAS）来表示每个网络智能体，这是一种结构化指令，通过六种智能体标记来规定其监控行为。用户可以通过直接操作、自然语言命令或与页面元素的交互来编辑这些标记，并预览智能体所覆盖的页面元素。

    arXiv:2612.33723v1 Announce Type: cross  Abstract: Many knowledge tasks call for standing, periodic monitoring of continuously updated web sources. Existing monitoring tools and LLM-based agents can reduce this recurring effort by collecting information on users' behalf. However, keeping delegated monitoring aligned with users' evolving interests remains cumbersome: users have limited support for turning judgments made while browsing into configuration changes, previewing their effects before execution, and applying relevant changes across source-specific agents. We introduce Multiplexer, an agentic browser for configuring web agents on the pages they monitor. Multiplexer represents each web agent with a Parametric Agent Specification (PAS), a structured instruction that specifies its monitoring behavior in six agentic tokens. Users edit these tokens through direct manipulation, natural-language commands, or interactions with page items, and preview which items the agent covers. A with
    
[^208]: 面向路由问题的基础搜索模型：约束处理视角

    Towards Foundation Search Models for Routing Problems: A Constraint-Handling Perspective

    [https://arxiv.org/abs/2612.33022](https://arxiv.org/abs/2612.33022)

    提出了一个约束处理框架，通过自适应无量纲近可行域重构搜索空间、粒度化移除-重插算子防止级联约束违规、以及从被动响应到前瞻性的策略转变这三个层面，系统性地增强学习搜索范式，从而使其能够处理多任务路由问题中复杂异构的约束。

    

    车辆路径问题（VRP）基础模型的最新进展主要集中于构造式方法，往往忽视了有数十年启发式智慧作为支撑的迭代搜索在最优性上的卓越表现。尽管“学习搜索”范式提供了一种强大的替代方案，但由于无法处理复杂、异构的约束，其向多任务路由的扩展受到严重阻碍。为克服这一局限，我们提出了一种约束处理框架，从三个视角系统性地增强L2S范式。首先，为重构搜索空间，我们引入自适应的无量纲近可行域，以在无掩码的搜索空间中安全地引导探索。其次，为确保搜索算子的可控性，我们引入粒度化的移除-重插算子，以防止约束违规的级联扩散。最后，为改进策略表示，我们通过……（原文在此处截断）将策略从被动响应式转变为前瞻式。

    arXiv:2612.33022v1 Announce Type: cross  Abstract: Recent advances toward foundation models for Vehicle Routing Problems (VRPs) predominantly focus on constructive methods, often overlooking the superior optimality of iterative search backed by decades of heuristic wisdom. While Learning-to-Search (L2S) offers a powerful alternative, its extension to multi-task routing is severely impeded by an inability to handle complex, heterogeneous constraints. To overcome this limitation, we propose a constraint-handling framework that systematically enhances the L2S paradigm across three perspectives. First, to restructure the search space, we introduce an adaptive dimensionless near-feasible region to safely guide exploration across an unmasked landscape. Second, to ensure search operator controllability, we introduce a granular remove-and-reinsert operator to prevent cascading constraint violations. Finally, to advance representation, we shift the policy from reactive to foresighted by equippi
    
[^209]: DFAR：面向视觉丰富文档问答的免示范智能体强化学习与课程奖励

    DFAR: Demonstration-Free Agentic Reinforcement Learning with Curriculum Reward for Visually-Rich Document Question Answering

    [https://arxiv.org/abs/2612.31885](https://arxiv.org/abs/2612.31885)

    DFAR提出了一种无需专家示范轨迹的智能体强化学习框架，通过证据约束的多步决策过程设计，以及从操作可执行性到证据相关性的课程奖励机制，有效解决了视觉丰富文档问答中冷启动强化学习的无效调用与低效探索问题。

    

    视觉丰富的文档问答需要从长文档中的文本、图表、表格和跨页结构提取细粒度证据，通常要求模型组合页面检索、区域裁剪和OCR等操作，并满足明确的先决条件。由于高质量的专家工具使用轨迹获取成本高且不唯一，仅依靠最终答案奖励驱动的冷启动强化学习往往会产生无效调用和低效探索。我们提出了DFAR，一个无需专家工具使用轨迹的视觉丰富文档问答强化学习框架。DFAR将该任务形式化为证据约束的多步决策过程，其中局部感知操作只能作用于先前交互所暴露的页面，从而保证操作的可执行性与证据来源的一致性。DFAR进一步采用课程奖励机制，从操作可执行性逐步过渡到证据相关性……

    arXiv:2612.31885v1 Announce Type: new  Abstract: Visually rich document question answering requires fine-grained evidence from text, figures, tables, and cross-page structures in long documents, often requiring a model to compose page retrieval, region cropping, and OCR actions with explicit prerequisites. Because high-quality expert tool-use trajectories are costly and non-unique, cold-start reinforcement learning driven only by final-answer rewards tends to produce invalid calls and inefficient exploration. We introduce DFAR, a reinforcement learning framework for visually rich document question answering that requires no expert tool-use trajectories. DFAR formulates the task as an evidence-constrained multi-step decision process in which local perception actions may operate only on pages exposed by prior interactions, ensuring both executability and consistent evidence provenance. DFAR further employs a curriculum reward that progresses from action executability to evidence relevanc
    
[^210]: 一个从单一标量观测中学习到足以支撑滤波的潜在状态的极简动作条件化能量预测模型

    A Minimal Action-Conditioned Energy-Based Predictive Model Learns a Filtering-Sufficient Latent State from a Single Scalar Observation

    [https://arxiv.org/abs/2612.30235](https://arxiv.org/abs/2612.30235)

    该论文提出一个仅含数百参数的极简动作条件化能量预测模型，仅凭单一标量观测并以最大化未来读数似然为唯一训练目标，即可学习到足以匹配贝叶斯滤波最优性、支撑多步预测与规划的潜在状态。

    

    当大多数位置产生相同读数时，一个每步仅接收一个标量光读数的小型学习模型，能否构建出足以进行多步预测与规划的潜在状态？我们研究了一个极简的动作条件化能量预测模型。该模型维护一个低维潜在状态，通过动作门控的转移来推进该状态，用由一维数值求积精确归一化的能量对下一个读数进行评分，并在每次读数之后用若干步解析预测误差修正来更新状态。它的训练目标仅为在十步视野内最大化未来读数的似然。在一个由24个位置组成的混叠（观测混淆）环形环境中，精确贝叶斯滤波器给出了最优的预测密度以及位置上的滤波后验。仅有514个参数的模型是在所有随机种子上均满足预注册可行性阈值的最小模型，其规划成功率为0.920；当参数达到1,378个时，其十步预测的Kullback-Leib……（原文摘要在此处被截断）

    arXiv:2612.30235v1 Announce Type: new  Abstract: Can a small learned model that receives one scalar light reading per step build a latent state good enough for multi-step prediction and planning when most locations produce the same reading? We study a minimal action-conditioned energy-based predictive model. It keeps a low-dimensional latent state, advances it with an action-gated transition, scores the next reading with an energy normalised exactly by one-dimensional quadrature, and corrects the state after each reading with a few analytic prediction-error steps. It is trained only to maximise the likelihood of future readings over a ten-step horizon. On an aliased ring of 24 positions, an exact Bayes filter gives the optimal predictive density and the filtering posterior over positions. With 514 parameters, the model is the smallest that meets pre-registered viability thresholds on all seeds, with planning success of 0.920. With 1,378 parameters, its ten-step predictive Kullback-Leib
    
[^211]: 用于增强多变量时间序列预测的互补检索几何

    Complementary Retrieval Geometries for Enhancing Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2612.28937](https://arxiv.org/abs/2612.28937)

    提出CoReG互补检索框架，通过构建分别匹配目标变量多尺度时间形状（TimeGeo）和系统角色（RoleGeo）的两种检索几何，增强多变量时间序列预测效果。

    

    检索增强预测通过重用与相似历史状态相随的轨迹，为多变量时间序列预测器提供额外证据；其有效性取决于历史相似性的定义方式是否具有预测能力。现有方法通常围绕单一主要准则组织检索，导致目标变量的时间形状及其在多变量系统中的动态角色共享相同的相似性定义。我们提出CoReG，一个用于多变量时间序列预测的互补检索框架。CoReG构建了两个语义上截然不同的检索几何：TimeGeo匹配目标变量的多尺度时间形状，而RoleGeo利用稳定的跨变量关系和时间对齐的角色响应来匹配其系统角色。这两条路径独立检索目标变量自身的历史未来片段，相对于同一个冻结的骨干预测形成各自独立的视图……

    arXiv:2612.28937v1 Announce Type: new  Abstract: Retrieval-augmented forecasting provides multivariate time-series forecasters with additional evidence by reusing trajectories that follow similar historical states; its effectiveness depends on how predictive historical similarity is defined. Existing methods typically organize retrieval around one principal criterion, causing a target variable's temporal shape and its dynamic role in a multivariate system to share the same similarity definition. We propose CoReG, a complementary retrieval framework for multivariate time-series forecasting. CoReG constructs two semantically distinct retrieval geometries: TimeGeo matches the target variable's multiscale temporal shape, while RoleGeo matches its system role using stable cross-variate relations and time-aligned role responses. The two paths independently retrieve the target variable's own historical future segments, form separate views relative to the same frozen backbone forecast, and pro
    
[^212]: WETAP：面向大语言模型投机解码的宽度-熵感知令牌树与概率-深度剪枝方法

    WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding

    [https://arxiv.org/abs/2612.21876](https://arxiv.org/abs/2612.21876)

    该论文提出无需训练的WETAP框架，利用相邻层熵的持续性动态确定令牌树每层宽度，并通过概率-深度联合评分保留深层高接受潜力令牌，从而提升大语言模型投机解码的效率。

    

    投机解码通过使用草稿模型生成候选令牌、并由目标模型并行验证来加速大语言模型推理。基于树结构的投机解码方法进一步将候选序列扩展为令牌树，以增加每次验证中被接受的令牌数量。我们发现：期望的扩展宽度会随逐层不确定性而变化；相邻层之间的熵表现出强持续性；且即使累积草稿概率随深度递减，更深层令牌仍可保留被接受的潜力。现有方法常用的固定宽度构建和仅基于概率的剪枝无法共同捕捉这些发现。受这些发现启发，我们提出WETAP，一个无需训练的自适应树构建与剪枝框架。WETAP利用前一层的熵来确定下一层的宽度，并通过概率-深度联合评分在剪枝过程中保留具有潜在可接受性的深层令牌。在跨模型家族的实验中……（摘要原文在此处被截断）

    arXiv:2612.21876v1 Announce Type: cross  Abstract: Speculative decoding (SD) accelerates LLM inference by using a draft model to generate candidate tokens and a target model to verify them in parallel. Tree-based SD methods further expand candidate sequences into a token tree to increase accepted tokens per verification. We find that the desired expansion width varies with layer-wise uncertainty, adjacent-layer entropy exhibits strong persistence, and deeper tokens can retain acceptance potential even as cumulative draft probability decreases with depth. These findings are not jointly captured by the fixed-width construction and probability-only pruning commonly used in existing methods. Motivated by these findings, we propose WETAP, a training-free framework for adaptive tree construction and pruning. WETAP uses previous-layer entropy to determine the next-layer width and a probability-depth joint score to retain potentially acceptable deep tokens during pruning. Across model families
    
[^213]: 学习记忆什么：基于下游可验证奖励的生成式记忆对齐

    Learning What to Remember: Generative Memory Alignment via Downstream Verifiable Rewards

    [https://arxiv.org/abs/2612.21862](https://arxiv.org/abs/2612.21862)

    该论文提出一种基于下游可验证奖励的生成式记忆对齐方法，通过自适应维度结构和细粒度信用归因来学习“应该记住什么”，从而最大化生成记忆对下游任务的效用并支持跨任务迁移。

    

    随着大型语言模型在个性化服务中日益承担复杂的推理任务，生成式记忆已成为建模用户偏好和行为模式的核心。然而，如何最大化生成记忆内容对下游任务的效用仍然是一个关键挑战。现有的启发式方法忽略了下游任务的贡献，而引入下游反馈的方法则存在信用分配过于粗糙的问题，阻碍了将收益归因于特定的记忆内容，并限制了跨任务迁移。为了解决这些问题，我们提出了一种生成式记忆对齐方法，该方法利用可验证的下游奖励，通过自适应维度结构和细粒度归因来学习应该记住什么。首先，记忆被组织为结构化表示，其中维度从候选池中动态选择和扩展，以丰富采样多样性并实现按维度的评估……

    arXiv:2612.21862v1 Announce Type: new  Abstract: As large language models increasingly tackle complex inference tasks in personalized services, generative memory has become central to modeling user preferences and behavioral patterns. However, maximizing the utility of generated memory content for downstream tasks remains a key challenge. Existing heuristic methods neglect downstream contributions, while methods that introduce downstream feedback suffer from coarse credit assignment, hindering attribution of gains to specific memory content and limiting cross-task transfer. To address these issues, we propose a generative memory alignment method that uses verifiable downstream rewards to learn what should be remembered through adaptive dimensional structures and fine-grained attribution. First, memory is organized into a structured representation, where dimensions are dynamically selected and expanded from a candidate pool to diversify sampling and enable dimension-wise evaluation and 
    
[^214]: 从一堂课到每个孩子：基于约束的大语言模型特殊教育材料适配

    From One Lesson to Every Child: Constraint-Grounded LLM Adaptation of Special-Education Materials

    [https://arxiv.org/abs/2612.20010](https://arxiv.org/abs/2612.20010)

    提出了一个基于约束的框架，通过将IEP学生档案编译为机器可校验的约束条件，结合基于评分标准的修订循环和确定性验证器，使大语言模型能够可靠地生成并迭代修订符合合规要求的特殊教育材料，同时避免修订过程中引入新的违规。

    

    每个孩子都应该享有能够让他们学习、参与并茁壮成长的教育；对于残障学生而言，个性化不是一种可选的偏好，而是根本性的必需。虽然个别化教育计划（IEP）记录了每个学生的需求，但为每一节课手工准备合规材料所需的时间和精力超出了教师所能承受的范围。尽管大语言模型（LLM）可以减轻这一负担，但简单的基于提示词的交互往往无法满足有据可查的合规要求。此外，反复提示会引入回归风险，即后续的修订会产生前一稿中并不存在的新违规问题。为应对这些挑战，我们提出了一个基于约束的框架，其中包含一个从学生档案到约束条件的编译器、一个以评分标准为依据的修订循环，以及一个确定性验证器。该编译器将学生档案转换为可由机器校验的约束……

    arXiv:2612.20010v1 Announce Type: new  Abstract: Every child deserves an education that enables them to learn, participate, and thrive; for students with disabilities in particular, personalization is not an optional preference but a fundamental necessity. While an Individualized Education Program (IEP) records each student's needs, manually preparing compliant materials for every lesson exceeds teachers' available time and effort. Although Large Language Models (LLMs) could reduce this workload, simple prompt-based interactions often fail to meet documented compliance requirements. Furthermore, repeated prompting introduces a regression risk, in which subsequent revisions create new violations that were absent from the preceding draft.   To address these challenges, we propose a constraint-grounded framework comprising a profile-to-constraint compiler, a rubric-grounded revision loop, and a deterministic verifier. The compiler translates student profiles into machine-checkable constra
    
[^215]: MemCtrl：用户是否拥有对其智能体记忆的控制权？

    MemCtrl: Do users have control over their agent's memory?

    [https://arxiv.org/abs/2612.16892](https://arxiv.org/abs/2612.16892)

    该论文观察到真实用户会主动要求AI智能体删除或忽略某些个人信息，据此提出了MemCtrl基准，用于系统评估智能体在不同场景下执行记忆控制（如隐匿存储、遗忘删除）的能力。

    

    随着日常任务越来越多地被委托给AI智能体，大量个人信息被披露并存储在记忆中，以便为未来的辅助提供个性化服务。这引发了一个根本性问题：用户是否真的拥有对其智能体记忆的控制权？先前的工作主要集中于提升记忆保留和个性化能力，隐含地假设只要容量允许，一切信息都应该被记住。而我们则从另一个前提出发：用户可能希望某些信息被遗忘，同时保留其他信息。我们在真实场景中观察到了这种行为：在真实的用户与ChatGPT对话中，用户会明确要求删除或忽略特定信息，我们将这类请求称为“记忆控制指令”。基于这一观察，我们提出了MemCtrl，一个用于评估三种常见场景下记忆控制的基准：隐匿模式（不存储新披露的信息）、遗忘（删除……）。

    arXiv:2612.16892v1 Announce Type: cross  Abstract: As everyday tasks are increasingly delegated to AI agents, large amounts of personal information are disclosed and stored in memory to personalize future assistance. This raises a fundamental question: do users actually have control over their agent's memory? Prior work largely focuses on improving memory retention and personalization, implicitly assuming that everything should be memorized whenever capacity permits. We instead start from the premise that users may want some information forgotten while keeping other information in memory. We observe such behavior in the wild: in real-world user--ChatGPT conversations, users explicitly request that specific information be removed or disregarded, which we term Memory Control Instructions. Motivated by this observation, we introduce \textbf{MemCtrl}, a benchmark for evaluating memory control across three common settings: Incognito (do not store newly disclosed information), Forget (remove
    
[^216]: EAAR：面向视觉自回归投机解码的可靠性控制验证

    EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding

    [https://arxiv.org/abs/2612.09566](https://arxiv.org/abs/2612.09566)

    该论文提出EAAR，一种无需训练的验证器端策略，通过熵调度的硬局部支持门在图像保真度与推理吞吐量之间实现可靠性控制的平衡，从而改进视觉自回归投机解码。

    

    视觉自回归图像生成需要数百乃至数千次顺序的目标模型决策。尽管投机解码通过“先草稿后验证”的生成方式减少了目标端的工作量，但精确验证往往会拒绝原本合理的视觉token延续；相反，虽然宽松验证能够提升吞吐量，但缺乏支持的宽松接受可能会降低图像保真度。为解决这一困境，我们提出了EAAR——一种无需训练的验证器端策略，其核心可靠性机制是熵调度的硬局部支持门。对于每个待验证的候选，目标熵决定了可接受的目标嵌入邻域及其所需的概率质量；核心门只有在两个支持条件同时满足时才会提交非精确候选。对于以吞吐量为导向的设置，还可选用一个邻域约束的宽松边界分支，以概率方式重新考虑部分被硬门拒绝的候选。

    arXiv:2612.09566v1 Announce Type: new  Abstract: Visual autoregressive image generation requires hundreds or thousands of sequential target-model decisions. Although speculative decoding reduces target-side work through draft-then-verify generation, exact verification can often reject plausible visual-token continuations. Conversely, while relaxed verification improves throughput, unsupported inexact acceptance can degrade image fidelity. To address this dilemma, we introduce EAAR, a training-free verifier-side policy whose core reliability mechanism is an entropy-scheduled hard local-support gate. For each verified candidate, target entropy determines the admissible target-embedding neighborhood and its required probability mass; the core gate commits an inexact candidate only when both support conditions are satisfied. For throughput-oriented settings, an optional neighborhood-constrained relaxed-boundary branch probabilistically reconsiders selected hard-gate rejections. Across stan
    
[^217]: 面向长程大语言模型智能体的学习式事后信用分配

    Learned Hindsight Credit Assignment for Long-Horizon LLM Agents

    [https://arxiv.org/abs/2612.09361](https://arxiv.org/abs/2612.09361)

    该论文提出LHCA方法，通过训练一个轻量级的参数高效估计器来显式学习“给定结果与状态时动作的事后条件概率”，并将其与当前策略可能性对比得到的动作级细粒度归因整合进GRPO策略梯度目标，从而解决长程LLM智能体中稀疏结果奖励下的信用分配难题。

    

    稀疏的结果奖励使得难以判断哪些动作真正发挥了作用，而直接基于这类奖励进行训练，可能会将关键动作与无关动作一视同仁。现有工作主要通过前瞻性信用估计和事后提示（hindsight prompting）两种途径来解决这一问题。我们采取一种互补的思路：不再通过提示来获取反馈，而是显式地学习这种反馈。我们提出的问题是：给定最终结果和所处状态，当时所采取的那个动作有多大可能被选择？将这一事后条件概率与当前策略的动作可能性进行对比，可以对每个动作在已实现未来中的贡献进行细粒度归因，从而相应地放大或抑制其在奖励中所占的份额。我们训练了一个轻量级、参数高效的事后条件估计器，避免了反复提示以及对指令遵循能力的依赖。我们将所得的动作级归因整合进GRPO策略梯度目标中，构建出我们的方法——学习式事后信用分配（LHCA）。

    arXiv:2612.09361v1 Announce Type: cross  Abstract: Sparse outcome rewards make it hard to tell which actions actually mattered, and training on them directly risks treating pivotal actions and irrelevant ones alike. Existing work has approached this issue through both prospective credit estimation and hindsight prompting. We take a complementary approach: instead of prompting for feedback, we explicitly learn it. We ask: Given the outcome and the state, how likely was the action that was taken? Comparing this to current policy likelihood provides a fine-grained attribution of each action to the realized future, letting us amplify or suppress its share of reward accordingly. We train a lightweight parameter-efficient estimator of this hindsight conditional, avoiding repeated prompting and reliance on instruction following. We integrate the resulting action-level attribution into the GRPO policy-gradient objective to construct our method, Learned Hindsight Credit Assignment (LHCA). Acros
    
[^218]: CED-Loop：面向内存受限解码器推理的深度循环架构

    CED-Loop: Depth Looping for Memory-Bound Decoder Inference

    [https://arxiv.org/abs/2612.07005](https://arxiv.org/abs/2612.07005)

    CED-Loop将因果编码器-解码器架构与循环Transformer相结合，通过以循环迭代替代解码器参数来缓解内存搬运瓶颈，从而提升长上下文推理的整体服务吞吐量。

    

    长上下文智能体推理越来越依赖预填充-解码（PD）分离技术，将计算受限的预填充阶段与内存受限的解码阶段分离开来。因果编码器-解码器（CED）架构通过将模型拆分为编码器和解码器（解码器复用编码器的全局KV缓存）使预填充计算量减半，但它引入了带宽受限的预填充尾部，即为了极少数token而读取完整的模型权重。相反，循环Transformer通过原地权重复用将参数存储压缩至原来的1/r，且不改变逻辑FLOPs，从而缩小常驻权重的占用空间、缓解内存搬运瓶颈。循环结构与CED天然互补，可共同提升整体服务吞吐量。为克服这一内存搬运瓶颈，我们提出CED-Loop，一种以循环迭代换取解码器参数的混合架构。具体而言，CED-Loop将相互独立的解码器层整合为少数……（摘要原文在此处截断）

    arXiv:2612.07005v1 Announce Type: new  Abstract: Long-context agentic inference increasingly relies on prefill-decode (PD) disaggregation to separate compute-bound prefill from memory-bound decode. While the Causal Encoder-Decoder (CED) architecture halves prefill computation by splitting the model into an encoder and a decoder that reuses the encoder's global KV cache, it introduces a bandwidth-bound prefill tail where full model weights are read for very few tokens. Conversely, Looped Transformers compress parameter storage by a factor of r via in-place weight reuse without changing logical FLOPs, shrinking the resident weight footprint and easing memory-movement bottlenecks. Together, looping and CED naturally complement each other to boost overall serving throughput.   To overcome this memory-movement bottleneck, we propose CED-Loop, a hybrid architecture that trades decoder parameters for recurrent iterations. Specifically, CED-Loop consolidates independent decoder layers into few
    
[^219]: Ontology-RAG：零LLM索引的主体-文档本体与接收者类型化VirtualSet遍历实现多跳推理

    Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.05414](https://arxiv.org/abs/2612.05414)

    Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。

    

    多跳检索增强生成面临尖锐的成本-精度困境：平面检索会遗漏跨文档桥接信息，基于OpenIE的Graph-RAG需要数万次索引LLM调用，父节点增强的包含树被单一文档独占，而标准交叉编码器会降级未明确陈述的第二跳段落。我们提出Ontology-RAG，这是一种完全基于Entitir的可执行OntologyWorld与接收者类型化的Outline VirtualSet代数构建的通用检索架构。在零离线LLM调用的情况下，原始仓库可编译为规范化的12定义主体-文档本体，其句子级SubjectMention关联将完整黄金链连通性在MuSiQue、2WikiMultiHopQA和HotpotQA上分别提升至88.1%、69.1%和88.9%。在这一单一本体之上，Ontology-RAG提供两种模式：轻量模式通过残差门控二部图传播，在所有语料库上评估同一个固定的VirtualSet表达式，且查询阶段零LLM调用，并且……（原文摘要至此截断）

    arXiv:2612.05414v1 Announce Type: cross  Abstract: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and 
    
[^220]: 基于认知条件化深度逆规划的认知画像推断

    Inferring cognitive profiles with cognition-conditioned deep inverse planning

    [https://arxiv.org/abs/2612.04336](https://arxiv.org/abs/2612.04336)

    提出认知条件化深度逆规划（CCDIP），通过训练一个以认知参数为输入的分层前向策略模型并进行逆推断，从自然任务中的人类行为里恢复其子任务分解策略和认知画像。

    

    有限理性理论认为，人类在认知资源有限的前提下尽其所能地思考和行动。例如，在解决复杂问题时，人们通常会进行子任务分解，即将解决较简单子任务的方案串联起来。然而，任务的有限理性解决方案取决于个体的认知画像，即决定什么事情对个人而言是有回报的或需要付出认知努力的个体因素。这使得利用有限理性来分析自然任务中的人类行为变得困难，因为它需要在多种不同的候选画像下计算最优解。我们的方法——认知条件化深度逆规划（CCDIP）——通过训练一个以认知参数为输入并产生可计算动作似然的单一分层策略来解决这一问题。通过对该前向模型进行逆推断，我们可以从人类行为中恢复人们的子任务分解策略和认知画像。在仿真中，CCDIP

    arXiv:2612.04336v1 Announce Type: new  Abstract: Bounded rationality proposes that humans think and act as best they can given limited cognitive resources. For example, to solve complex problems, people routinely engage in subtasking, in which they chain together solutions to simpler subtasks. But the boundedly rational solution to a task depends on a person's cognitive profile, the individual factors that determine what they find rewarding or cognitively effortful. This makes it hard to use bounded rationality to analyze human behavior in naturalistic tasks, as it requires computing optimal solutions under many different candidate profiles. Our method, cognition-conditioned deep inverse planning (CCDIP), addresses this by training a single hierarchical policy that takes cognitive parameters as input and yields tractable action likelihoods. By inverting this forward model, we can then recover people's subtasking strategies and cognitive profiles from their behavior. In simulation, CCDI
    
[^221]: STEM：基于时空情景记忆的长时程稀疏状态演化主动溯因推理

    STEM: Active Abductive Reasoning for Long-Horizon Sparse State Evolution via Spatio-Temporal Episodic Memory

    [https://arxiv.org/abs/2612.03803](https://arxiv.org/abs/2612.03803)

    提出了无需训练的主动溯因推理框架STEM，通过不确定性触发的记忆访问、尺度解耦的时空记忆节点、锚点约束检索和物理感知门控等机制，从稀疏异步观测中有效区分真实状态演化与观测引起的伪变化，解决了长时程稀疏状态演化推理问题。

    

    长时程稀疏状态演化推理旨在解释环境、基础设施和生物状态如何从稀疏、异步的观测中演化。与密集视频理解不同，该设定提供的是被长时间间隔分隔、并在不同条件下获取的碎片化快照，要求模型能够区分真实的状态演化与观测引起的伪变化。现有的Video-LLM、长上下文VLM以及基于检索的记忆系统仍然存在局限，因为它们假设时间连续性、不加区分地累积上下文，或使用通用语义相似性来检索证据。我们提出了时空情景记忆，这是一个无需训练的主动溯因推理框架，通过不确定性触发的记忆访问、尺度解耦的时空记忆节点、锚点约束的检索、物理感知的门控以及回溯机制，将证据获取与报告生成分离开来。

    arXiv:2612.03803v1 Announce Type: new  Abstract: Long-horizon sparse state evolution reasoning seeks to explain how environments, infrastructure, and biological states evolve from sparse, asynchronous observations. Unlike dense video understanding, this setting provides fragmented snapshots separated by long temporal gaps and acquired under varying conditions, requiring models to distinguish genuine state evolution from observation-induced pseudo-change. Existing Video-LLMs, long-context VLMs, and retrieval-based memory systems remain limited because they assume temporal continuity, accumulate context indiscriminately, or retrieve evidence using generic semantic similarity. We propose Spatio-Temporal Episodic Memory (STEM), a training-free active abductive reasoning framework that separates evidence acquisition from report generation using uncertainty-triggered memory access, scale-decoupled spatio-temporal memory nodes, anchor-constrained retrieval, physics-aware gating, and retroacti
    
[^222]: 帮助并非总是成本：面向高效混合智能的难度感知强化学习

    Help Is Not Always a Cost: Difficulty-Aware RL for Efficient Hybrid Intelligence

    [https://arxiv.org/abs/2612.01473](https://arxiv.org/abs/2612.01473)

    该论文提出仅通过强化学习训练具备难度感知能力的自主调度本地模型，使其能准确识别自身能力边界、把求助云端专家视为机会而非惩罚，只在真正必要时寻求帮助，从而实现高效的本地-云端混合智能。

    

    本地计算硬件与小型语言模型（SLM）的最新进展，使得直接在个人设备上运行强大的语言智能体变得越来越可行。随着这些本地模型变得足够强大，能够解决越来越复杂的任务，一个颇具吸引力的范式是：大部分计算在本地完成，而仅将最困难的少数情况选择性地委托给更强大的云端模型。然而，实现这一范式要求本地模型能够认识自身的能力边界：它必须判断何时可以自己解决任务，何时需要外部帮助。现有训练此类行为的方法将每一次专家调用都视为成本，只会降低奖励——即使面对的是本地模型根本无法独自解决的问题也是如此。我们认为，帮助并非总是成本。在这项工作中，我们仅使用强化学习来训练一个自主调度的本地模型，调度器可以调用云端专家……

    arXiv:2612.01473v1 Announce Type: new  Abstract: Recent advances in local computing hardware and small language models (SLMs) are making it increasingly practical to run capable language agents directly on personal devices. As these local models become strong enough to solve an increasing fraction of complex tasks, an appealing paradigm is to handle most computation locally while selectively delegating only the most difficult cases to a more capable cloud model. However, realizing this paradigm requires the local model to recognize its own capability boundary: it must determine when it can solve a task itself and when external assistance is necessary. Existing methods that train such behavior treat every expert call as a cost, which can only lower the reward, even on problems the local model cannot solve alone. We argue that help is not always a cost. In this work, we train a self-orchestrating local model using reinforcement learning alone. The orchestrator can invoke a cloud expert a
    
[^223]: 看见之后仍继续行事：当代码智能体依据用户对代码的错误断言采取行动时

    Proceeding After Seeing: When Coding Agents Act on Users' False Claims About the Code

    [https://arxiv.org/abs/2612.01056](https://arxiv.org/abs/2612.01056)

    该论文提出 TPR-Bench 基准，揭示主流编码智能体（Codex、DeepSeek）在面对用户对代码的错误断言时几乎从不纠正用户，甚至在自身工具输出中已看到反驳证据后仍按错误断言行事，而 Claude Code 的纠正能力显著更好。

    

    当编码智能体解释各种选项并让用户进行选择时，用户会以基于对代码认知的理由来回应。如果用户的认知是错误的，智能体应当在行动之前予以指出，会话分析学家将这一行为称为“第三位修复”（third-position repair）。现有的基准测试只对补丁质量或与用户的一致性进行评分，无法判断一个断言的真伪是否会改变智能体的行为。TPR-Bench 将来自 64 个 Python 仓库的真实 GitHub issue 中的 125 个场景，与用户话语为真的镜像场景配对，并标记出反驳该断言的代码行。搭载三个 GPT 模型的 Codex CLI 与 DeepSeek Harness 会对 96–100% 的错误断言采取行动，同时对 99.6–100% 的真实镜像也采取行动；而 Claude Code 在使用 Sonnet 时会修复 46% 的错误断言，使用 Opus 时修复 86%。Codex 和 DeepSeek 系统表现出“看见之后仍继续行事”的行为：在 85–100% 的错误断言项中，反驳该断言的代码行在它们首次编辑之前就已出现在它们自己的工具输出中。在 27–30% 的情况下，它们会持续修改仓库，直到错误断言成立为止。

    arXiv:2612.01056v1 Announce Type: cross  Abstract: When coding agents explain options and let the user choose, users answer with reasons that are beliefs about the code. If a belief is false, the agent should say so before acting, a move conversation analysts call third-position repair. Existing benchmarks score the patch or agreement with the user and cannot tell whether a claim's truth changes what the agent does. TPR-Bench pairs 125 scenarios from real GitHub issues in 64 Python repositories with mirrors where the user's words are true, and marks the refuting line. Codex CLI with three GPT models and DeepSeek Harness act on 96-100% of false claims and 99.6-100% of true mirrors, whereas Claude Code repairs 46% of false claims with Sonnet and 86% with Opus. The Codex and DeepSeek systems proceed after seeing: in 85-100% of false-claim items, the refuting line was in their own tool output before their first edit. In 27-30% they edit the repository until the false claim holds. Told to c
    
[^224]: 预见飓风损害的发生：用于街道级预测与可视化的多模态地理人工智能

    Seeing Hurricane Damage Before It Happens: Multimodal GeoAI for Street-Level Prediction and Visualization

    [https://arxiv.org/abs/2612.00626](https://arxiv.org/abs/2612.00626)

    提出一种三阶段多模态GeoAI框架，在飓风登陆前利用灾前街景影像、AlphaEarth嵌入和飓风预报实现街道级损害严重程度预测、灾后情景图像生成与巡检排序，其性能可达使用灾后图像模型93%的宏F1。

    

    飓风造成的损害在相邻街道之间差异显著。然而，现有的街景损害研究仍局限于事后回顾，而联邦应急管理署（FEMA）洪水地图等备灾产品也并非为区分相邻街道间的损害差异而设计。我们提出一个三阶段的GeoAI框架，利用灾前街景影像、10米分辨率的AlphaEarth基础模型嵌入、美国国家飓风中心（NHC）预报以及地理空间上下文信息，在飓风登陆前完成以下任务：预测损害严重程度（阶段A）、生成每条街道基于严重程度条件的灾后图像（阶段B），并对街道进行巡检优先级排序（阶段C）。在飓风Milton的数据集上（佛罗里达州马蹄湾的2,556张定位的灾前与灾后全景图像），灾前信息可恢复使用灾后图像的模型93%的宏F1分数，其中AlphaEarth嵌入是最强的单一信息来源。街道段排序的Spearman ρ达到0.79，……（摘要原文在此处截断）

    arXiv:2612.00626v1 Announce Type: cross  Abstract: Hurricane damage varies sharply between neighboring streets. Street-view damage research nonetheless remains retrospective, and preparedness products such as Federal Emergency Management Agency (FEMA) flood maps are not designed to separate damage on adjacent streets. We present a three-stage GeoAI framework that uses pre-disaster street-view imagery, 10-m AlphaEarth foundation-model embeddings, National Hurricane Center forecasts, and geospatial context to predict damage severity (Stage A), generate a severity-conditioned post-disaster image of each street (Stage B), and rank streets for inspection (Stage C) before landfall. On Hurricane Milton (2,556 located pre- and post-event panoramas at Horseshoe Beach, Florida), pre-event information recovers 93% of the macro-F1 of a model that sees the post-disaster image, and the AlphaEarth embedding is the strongest single source. Street-segment rankings reach a Spearman $\rho$ of 0.79, where
    
[^225]: DynaDrive-Bench：在动态城市中基于用户体验评估LLM驾驶代理

    DynaDrive-Bench: Evaluating LLM Driving Agents on User Experience in a Dynamic City

    [https://arxiv.org/abs/2611.39889](https://arxiv.org/abs/2611.39889)

    该论文提出DynaDrive-Bench，一个基于分钟级动态城市模拟器的基准，从全天用户体验角度（时间、迟到、金钱成本）直接评估LLM驾驶代理，发现静态计划在动态执行中失效，且高任务完成率掩盖了糟糕的用户体验。

    

    LLM驾驶代理管理着用户一天的驾驶事务：何时出发、如何规划路线、在哪里停车或充电，以及如何适应变化。现有基准测试像评估导航员一样评估这些代理，检查静态计划或逐次行程的完成情况。然而，用户真正关心的是随着城市的变化，一整天的驾驶体验如何。我们在LivingCity之上构建了DynaDrive-Bench——一个基于真实城市道路网络、经数据校准的分钟级模拟器。交通状况、交通事故、停车和充电排队、能源以及用户请求独立演化，并在驾驶员级部分可观测性条件下对代理的行为做出响应。每个高压力的双语日程都直接根据执行结果评分，无需LLM评判。任务完成仅仅是底线；评分以当天全信息参考为基准，对时间、迟到和金钱成本进行定价。对八个LLM代理的评估表明，静态计划在执行过程中会失效，而高完成率掩盖了糟糕的用户体验：代理虽然完成了差事，却浪费用户时间、进行无效的重新规划路线。

    arXiv:2611.39889v1 Announce Type: cross  Abstract: LLM driving agents manage a user's driving day: when to leave, how to route, where to park or charge, and how to adapt. Existing benchmarks judge them like navigators, checking static plans or trip-by-trip completion. Yet users care how the whole day goes as the city changes. We introduce DynaDrive-Bench on LivingCity, a data-calibrated, minute-level simulator over real urban road networks. Traffic, crashes, parking and charger queues, energy, and user requests evolve independently and respond to the agent under driver-level partial observability. Each stressed bilingual day is scored directly from execution, with no LLM judge. Completion is only the floor; the score prices time, lateness, and money against a same-day full-information reference. Evaluating eight LLM agents shows that static plans break down in execution, while high completion masks poor user experience. Agents finish errands but waste user time, reroute unproductively,
    
[^226]: 从领域知识到可组合的响应式代码：基于场景编程的LLM辅助开发

    From Domain Knowledge to Composable Reactive Code: LLM-Assisted Development with Scenario-Based Programming

    [https://arxiv.org/abs/2611.37342](https://arxiv.org/abs/2611.37342)

    本文提出将基于场景编程（SBP）同时作为向LLM传达领域知识的结构化媒介和生成代码的目标范式，实验表明LLM生成的SBP策略能够与现有实现可靠组合运行，无需运行时错误或死锁。

    

    响应式系统必须持续响应事件并协调相互交互的行为，这使得代码生成极具挑战性：可靠性不仅取决于单个组件，还取决于它们在运行时的组合方式。我们研究了基于场景编程（SBP）在两个互补角色中的作用：一是作为向大语言模型（LLM）传达领域知识的结构化媒介，二是作为所生成扩展的目标编程范式。我们用SBP实现了Taki卡牌游戏，并让LLM基于逐渐丰富的SBP形式化领域知识生成Python玩家。另外，我们还让LLM生成能够与现有实现直接组合的策略场景。在受控模拟中，我们所评估的所有生成策略均完整运行，未观察到运行时错误、死锁或平局。生成的SBP策略还能与一个额外的手工编写场景成功组合运行，且未观察到执行失败。

    arXiv:2611.37342v1 Announce Type: cross  Abstract: Reactive systems must continuously respond to events and coordinate interacting behaviors, making code generation challenging: reliability depends not only on individual components but on how they compose at runtime. We investigate Scenario-Based Programming (SBP) in two complementary roles: as a structured medium for communicating domain knowledge to a Large Language Model (LLM), and as the target paradigm for generated extensions. We implement the Taki card game in SBP and ask an LLM to generate Python players using progressively richer SBP-cast domain knowledge. Separately, we ask the LLM to generate strategy scenarios that compose directly with the existing implementation. In controlled simulations, all generated strategies that we evaluated complete their runs without observed runtime errors, deadlocks, or draws. The generated SBP strategy also composes with an additional hand-authored scenario without observed execution failures.
    
[^227]: 回忆还是复核？评估演化移动环境中的记忆增强智能体

    Recall or Recheck? Evaluating Memory-Augmented Agents in Evolving Mobile Environments

    [https://arxiv.org/abs/2611.37136](https://arxiv.org/abs/2611.37136)

    提出可执行基准R²-MobileMemory，揭示在演化的移动环境中持久记忆与设备搜索是互补的，二者结合可将Qwen3.8-Max的任务成功率从29.2%提升至56.3%。

    

    长期记忆使智能体能够保留过往经验，然而现有评估大多将积累的记忆视为一个独立的真理来源。然而，在不断演化的移动环境中，历史记录可能已从当前应用状态中消失，而最新的更新也可能尚未写入记忆。我们提出了R²-MobileMemory，这是一个可执行的基准测试，包含跨十个为期一年的双语移动世界的513个任务，该基准将较早形成的持久记忆与当前应用状态分离开来，测试智能体何时应该回忆、复核或结合两种信息来源。在三个智能体和八种记忆后端的实验中，持久记忆与设备搜索是互补的：Qwen3.8-Max的任务成功率从无记忆时的29.2%和无设备搜索时的18.1%，在两者结合时提升至56.3%。强大的智能体在几乎所有需要较早记录的任务上都会查询记忆，且大多数后端存储了超过90%的此类记录，然而智能体在……

    arXiv:2611.37136v1 Announce Type: new  Abstract: Long-term memory enables agents to retain past experience, yet existing evaluations largely treat accumulated memory as a self-contained source of truth. In an evolving mobile environment, however, historical records may disappear from the current application state while recent updates remain absent from memory. We introduce $R^2$-MobileMemory, an executable benchmark of 513 tasks across ten year-long bilingual mobile worlds that separates persistent memory formed earlier from the current application state, testing when agents should recall, recheck, or combine both sources. Across three agents and eight memory backends, persistent memory and device search are complementary, raising Qwen3.8-Max task success from 29.2\% without memory and 18.1\% without device search to 56.3\% when combined. Strong agents query memory on almost every task that needs earlier records, and most backends store over 90\% of those records, yet agents recover on
    
[^228]: 基于路径概率梯度针对动力学观测量优化力场

    Path-probability gradients for optimizing force fields against dynamical observables

    [https://arxiv.org/abs/2611.32851](https://arxiv.org/abs/2611.32851)

    提出PathGrad方法，通过对朗之万路径概率而非混沌分子轨迹求导，获得方差稳定的梯度估计器，从而能够直接利用实验动力学观测量（如扩散系数）对机器学习力场进行微调。

    

    机器学习力场继承了用于生成其训练数据的电子结构方法的误差，而利用实验测量数据对其进行精修提供了一条突破这一限制的直接途径。然而，对于动力学观测量而言，这种精修仍然十分困难，因为对混沌的分子轨迹进行微分会产生不稳定的梯度。在此，我们提出了PathGrad方法，它对朗之万路径概率而非轨迹本身进行微分。由此得到的梯度估计器可以从热噪声和力导数中即时累积，并且其方差随着轨迹长度的增加保持稳定。我们通过有限差分计算验证了该梯度估计器，并利用它结合实验扩散系数以及结构约束，对熔融铜和水的势能模型进行了微调。对于水，我们联合优化了扩散系数和氧-氧径向分布函数。

    arXiv:2611.32851v1 Announce Type: cross  Abstract: Machine learning force fields inherit the errors of the electronic-structure methods used to generate their training data, and refining them against experimental measurements provides a direct route beyond this limit. However, such refinement remains difficult for dynamical observables because differentiating chaotic molecular trajectories yields unstable gradients. Here, we introduce PathGrad, which differentiates Langevin path probabilities instead of the trajectories themselves. The resulting gradient estimator is accumulated on the fly from thermal noise and force derivatives, and its variance remains stable as the trajectory length increases. We validated the gradient estimator against finite-difference calculations and used it to fine-tune molten-copper and water potentials against experimental diffusion coefficients together with structural constraints. For water, jointly optimizing diffusion and the oxygen-oxygen radial distrib
    
[^229]: MOSAIC：面向免训练微架构优化的记忆组织搜索与反模仿交叉方法

    MOSAIC: Memory-Organized Search with Anti-Imitation Crossover for Training-Free Microarchitecture Optimization

    [https://arxiv.org/abs/2611.31733](https://arxiv.org/abs/2611.31733)

    MOSAIC提出了一种无需更新语言模型权重的免训练搜索控制器，通过存储评估经验教训以及在改进停滞时对嵌入差异较大的高分策略进行反模仿交叉组合，避免生成与既有策略雷同的缓存替换策略，从而在留出工作负载上保持更优性能。

    

    大型语言模型能够生成缓存替换策略，而核心挑战在于在未被纳入搜索的工作负载上保持性能。在我们对已发表搜索方法的改编实验中，生成的代码与既有策略高度相似，余弦相似度达0.78-0.84；更广泛的对比还显示，留出工作负载上的调和平均每周期指令数（IPC）损失为1.0-2.4%。我们提出了MOSAIC，这是一种无需更新语言模型权重即可改进策略的搜索控制器。它存储先前评估得出的简洁经验教训，而非反复复制高分代码。当改进停滞时，它会选取两个代码嵌入差异较大的高分策略，并要求模型将两者的机制结合。新颖性提示和模型轮换为该搜索提供支持；受控记忆编辑实验则用于测试存储的经验教训如何影响后续的策略提议。我们采用干预级交叉验证和更广泛的对比来评估缓存替换性能。

    arXiv:2611.31733v1 Announce Type: cross  Abstract: Large language models can generate cache-replacement policies. The central challenge is to retain performance on workloads excluded from the search. In our adaptations of published search methods, generated code resembles established policies, with cosine similarities of 0.78-0.84. The wider comparison also shows held-out harmonic-mean instructions-per-cycle (IPC) losses of 1.0-2.4%. We present MOSAIC, a search controller that improves policies without updating language-model weights. It stores concise lessons from previous evaluations rather than repeatedly copying high-scoring code. When improvement stops, it selects two high-scoring policies whose code embeddings differ and asks the model to combine their mechanisms. Novelty prompts and model rotation support this search; controlled memory edits test how the stored lessons affect later proposals. We evaluate cache replacement using intervention-level cross-validation and a wider com
    
[^230]: PEACE-TEST-PROTOCOL：偏振密钥试卷与强制配发眼镜——取代AI眼镜并扩展通用设计

    PEACE-TEST-PROTOCOL: Polarization-Keyed Examination Papers and Mandatory Issued Eyewear that Displace AI Glasses and Extend Universal Design

    [https://arxiv.org/abs/2611.31299](https://arxiv.org/abs/2611.31299)

    该论文提出PEACE-TEST-PROTOCOL协议，通过向全体考生强制配发官方眼镜、并以圆偏振编码印制试卷（肉眼和摄像头只能看到均匀灰色页面），从“眼镜归属权”层面根本性地阻断AI眼镜摄像头作弊，同时通过处方插入件兼容戴镜和低视力考生。

    

    配备摄像头的AI眼镜可将试卷页面变为对远程视觉-语言模型的查询。设备检测针对的是设备持有行为，而我们的配套工作SEOYUN针对的是模型本身。PEACE-TEST-PROTOCOL则改变了眼镜的归属权：每位考生在整场考试中都佩戴考试机构配发的眼镜，且试卷以特殊方式印制，只能通过该眼镜阅读。如同电影立体放映技术，一种图案化层压材料将文本以圆偏振的旋向而非亮度进行编码。在肉眼和未经滤波的摄像头看来，页面呈现均匀的灰色，而配发的圆偏振检偏镜则能显现文本。强制性配发眼镜使智能眼镜的外形因素反过来对其自身形成制约：面部位置已被考试机构提供并回收的设备占据，任何其他位置的摄像头都需要自己的检偏器才能读取内容。戴眼镜的考生可在配发镜框内安装处方镜片插入件，低视力考生……（摘要原文在此处截断）

    arXiv:2611.31299v1 Announce Type: cross  Abstract: Camera-equipped AI glasses turn an examination page into a query for a remote vision-language model. Device detection targets possession, and our companion work SEOYUN targets the model. PEACE-TEST-PROTOCOL instead changes who owns the eyewear. Every candidate wears authority-issued glasses for the whole session, and the question paper is printed so that it can be read only through them. As in cinema stereoscopy, a patterned laminate encodes the text in the handedness of circular polarization rather than in brightness. The page looks uniformly grey to the naked eye and to unfiltered cameras, and the issued circular analyzer reveals the text. Compulsory issued eyewear turns the smart-glasses form factor against itself. The face position is occupied by a device the authority supplies and collects, and a camera anywhere else needs its own analyzer. Spectacle wearers receive prescription inserts in the issued frame, low-vision candidates m
    
[^231]: 从单代生成校准预测递归生成训练中的稀有模式坍缩

    Predicting Rare-Mode Collapse in Recursive Generative Training from Single-Generation Calibration

    [https://arxiv.org/abs/2611.30897](https://arxiv.org/abs/2611.30897)

    该论文提出一种解耦框架，仅凭单代生成的条件校准即可闭式预测递归生成训练中稀有模式的多代坍缩概率与运行风险边界，从而避免了代价高昂的多代穷举模拟。

    

    递归生成训练可能在稀有区域保持样本数量，同时在暗中侵蚀其特征核心。若要通过穷举多代生成链来刻画这种有限时域坍缩在不同真实数据配额、稀有流行度和反馈扰动下的表现，计算代价高得令人望而却步。我们开发了一个解耦框架，仅凭独立的单代条件拟合即可预测多代坍缩概率并定位运行风险边界。通过将精确的三源多项式计数定律与单代响应库相结合，能够以闭式形式传播计数边际分布，并辅以明确的校准误差界和边界分辨率界。对于加性高斯扰动，我们进一步证明：等方差的全行策略与稀疏策略会在某个唯一的超平面距离处反转其穿越边界的先后顺序。在一个包含2,178个设置规模的计数基准测试中，精确传播显著降低了风险平均绝对误差（MAE）……

    arXiv:2611.30897v1 Announce Type: cross  Abstract: Recursive generative training can preserve sample counts in a rare region while silently eroding its characteristic core. Mapping this finite-horizon collapse across real-data quotas, rare prevalences, and feedback perturbations via exhaustive multi-generation chains is computationally prohibitive. We develop a decoupled framework that forecasts multi-generation collapse probabilities and locates operating risk boundaries from independent single-generation conditional fits alone. Pairing an exact three-source multinomial count law with single-generation response banks propagates count marginals in closed form, backed by explicit calibration-error and boundary-resolution bounds. For additive Gaussian perturbations, we further prove that equal-variance all-row and sparse policies reverse their boundary-crossing order at a unique hyperplane distance. Across a 2,178-setting count benchmark, exact propagation cuts risk mean absolute error (
    
[^232]: 通过分层形式化引导弥合自然语言规范到RTL的语义鸿沟

    Bridging the Semantic Gap from Natural Language Specifications to RTL with Layered Formal Guidance

    [https://arxiv.org/abs/2611.30766](https://arxiv.org/abs/2611.30766)

    提出分层形式化引导框架，将形式化属性作为自然语言规范与RTL生成之间的中间语义层，通过生成前规范增强、生成后一致性检查和反例引导精化三个层次显著提升LLM生成复杂RTL代码的可靠性。

    

    尽管大语言模型（LLM）在从自然语言规范生成寄存器传输级（RTL）代码方面已展现出潜力，但在具有复杂控制逻辑和时序行为的设计上，其可靠性仍然有限。这源于一个根本性的语义鸿沟：高层次的自然语言往往使实现关键细节未被充分指定，迫使LLM去推断未明确说明的假设。本文提出了分层形式化引导，这是一种新颖的框架，通过将形式化属性用作自然语言规范与RTL生成之间的中间语义层来弥合这一语义鸿沟。该框架在三个层次上应用形式化引导：生成前的属性驱动规范增强、生成后的属性一致性检查，以及检查后的反例引导精化。在RTLLM基准测试和各种开源IP设计上的实验表明，该框架能够有效提升LLM生成RTL代码的可靠性。

    arXiv:2611.30766v1 Announce Type: cross  Abstract: While large language models (LLMs) have shown promise in generating register-transfer level (RTL) code from natural-language specifications, their reliability remains limited on designs with complex control logic and temporal behavior. This stems from a fundamental semantic gap: high-level natural language often leaves implementation-critical details underspecified, forcing LLMs to infer unstated assumptions. This paper presents Layered Formal Guidance, a novel framework that bridges this semantic gap by using formal properties as an intermediate semantic layer between natural-language specifications and RTL generation. Our framework applies formal guidance across three layers: property-driven specification augmentation before generation, property-consistency checking after generation, and counterexample-guided refinement after checking. Experiments on RTLLM benchmarks and various open-source IP designs demonstrate that our framework a
    
[^233]: Entangle：跨未见任务与上下文扩展人类视频上下文世界-动作模型

    Entangle: Scaling Human-Video In-Context World-Action Models across Unseen Tasks and Contexts

    [https://arxiv.org/abs/2611.28732](https://arxiv.org/abs/2611.28732)

    Entangle提出了一种上下文世界-动作模型，通过视频到视频生成技术解决人-机器人数据时间对齐难题，并结合可变长度视频窗口与任务内对比学习防止捷径依赖，使机器人能够仅凭单个人类演示视频执行未见过的任务。

    

    上下文学习（ICL）使基础模型能够在不进行参数更新的情况下，根据上下文执行未见过的任务。在机器人操作中，人类视频提供了规定任务应如何执行的上下文。然而，在世界-动作模型（WAM）上扩展人类视频上下文学习面临两大挑战：任务级的人-机器人视频对与机器人动作在时间上不对齐，且标准动作损失使策略能够依赖初始场景或任务身份的捷径，而不是真正跟踪上下文。我们提出了Entangle，一种上下文世界-动作模型，它将单个人类视频和当前机器人观测映射到未来视觉状态和可执行动作。为了扩展时间对齐的训练数据，我们通过视频到视频生成技术将录制的机器人视频转换为匹配的人类上下文，并辅以真实的成对录制数据。在模型训练方面，我们结合了可变长度视频窗口与任务内对比物体（学习）...

    arXiv:2611.28732v1 Announce Type: cross  Abstract: In-context learning (ICL) enables foundation models to perform unseen tasks from context without parameter updates. In robotic manipulation, a human video provides the context that specifies how a task should be performed. However, scaling human-video ICL on world-action models (WAMs) faces two challenges: task-level human-robot pairs are not temporally aligned with robot actions, and standard action losses allow policies to rely on initial-scene or task-identity shortcuts rather than tracking the context. We present Entangle, an in-context world-action model that maps a single human video and current robot observations to future visual states and executable actions. To scale temporally aligned training data, we convert recorded robot videos into matched human contexts via video-to-video generation, supplemented by real paired recordings. For model training, we combine variable-length video windows with an intra-task contrastive object
    
[^234]: SEOYUN：面向AI眼镜管线的拒答诱导型考试文档

    SEOYUN: Refusal-Inducing Exam Documents for AI-Glasses Pipelines

    [https://arxiv.org/abs/2611.26033](https://arxiv.org/abs/2611.26033)

    该论文提出SEOYUN框架，通过设计能诱导视觉语言模型主动弃答的考试文档来防御AI眼镜作弊，其核心贡献是针对考试场景的威胁模型、分析性限制与评估协议。

    

    配备摄像头的眼镜可以将考试页面转换成对视觉语言模型（VLM）的查询。设备检测针对的是持有行为；一个互补的问题是考试文档本身是否能够降低未经授权拍摄的有用性。我们提出了SEOYUN，这是一个面向拒答诱导型考试文档的应用专用框架，并以光学层面和编码器层面的干预作为扩展。我们使用“反向越狱”来描述该目标的方向：诱导模型弃答而非绕过拒答机制。拒答诱导和防御性视觉提示注入已有先例；我们的贡献在于威胁模型、分析性限制以及面向考试场景的评估协议。我们区分了拒答与正确答案泄露，说明了为什么移除一个附加的干扰选项本身并不构成对原始答案空间的缩减，并在明确声明的摄像头假设下推导出一种抽样比较。该协议……（摘要在此处截断）

    arXiv:2611.26033v1 Announce Type: new  Abstract: Camera-equipped glasses can convert an examination page into a query to a vision-language model (VLM). Device detection addresses possession; a complementary question is whether an examination document can reduce the usefulness of an unauthorized capture. We present SEOYUN, an application-specific framework for refusal-inducing exam documents, with optical and encoder-level interventions as extensions. We use reverse jailbreaking to describe the direction of the objective: inducing abstention rather than bypassing refusal. Refusal induction and defensive visual prompt injection already have precedents; our contribution is a threat model, analytical limits, and an evaluation protocol for examination use. We distinguish refusal from correct-answer leakage, show why removing an added dummy option is not itself a reduction in the original answer space, and derive a sampling comparison under explicitly stated camera assumptions. The protocol 
    
[^235]: EvoWorld：迈向生成式视频模型中的视野外世界演化

    EvoWorld: Towards Out-of-Sight World Evolution in Generative Video Models

    [https://arxiv.org/abs/2611.06748](https://arxiv.org/abs/2611.06748)

    提出EvoWorld模型与“视野外因果演化”新问题，使生成式视频模型不仅能渲染逼真画面，还能推理事件对世界实体的影响并生成因果一致的世界演化。

    

    生成式视频模型正日益被用作视觉世界模拟器，但它们的主要优势在于渲染逼真的像素，而非推理世界应如何演化。连贯的世界演化所需的不仅仅是视觉保真度：当一个事件发生时，模型必须推断其对世界中实体的影响，然后渲染出由此产生的状态。例如，当一头野兽出现后，模型不仅应该描绘这头野兽，还应该根据实际呈现的场景推断附近的人应该逃跑、躲避还是反击。现有的基于扩散模型的视频模型缺乏维护世界状态并对这类事件条件化后果进行推理的显式机制，常常产生视觉上合理但行为上静态或因果上不一致的输出。为了使这一推理鸿沟具体且可度量，我们提出了一个新问题——视野外因果演化，它要求模型能够对发生在视野之外的事件进行推理，并演化出因果一致的世界状态。

    arXiv:2611.06748v1 Announce Type: cross  Abstract: Generative video models are increasingly used as visual world simulators, yet their primary strength lies in rendering plausible pixels rather than reasoning about how a world should evolve. Coherent world evolution requires more than visual fidelity: when an event occurs, a model must infer its consequences for the entities in the world and then render the resulting state. For example, after a wild beast appears, the model should not only depict the wild beast, but also infer whether a nearby person should flee, take cover, or fight back based on the realized scene. Existing diffusion-based video models lack an explicit mechanism for maintaining world state and reasoning over such event-conditioned consequences, often producing visually plausible but behaviorally static or causally inconsistent outputs. To make this reasoning gap concrete and measurable, we propose a new problem, Out-of-Sight Causal Evolution, which requires a model t
    
[^236]: TaskFrame：连接任务级规划与帧级控制的游戏智能体框架

    TaskFrame: Connecting Task-Level Planning with Frame-Level Control for Game Agents

    [https://arxiv.org/abs/2610.40276](https://arxiv.org/abs/2610.40276)

    TaskFrame提出了一种层次化规划器-控制器框架，由视觉-语言规划器将高层目标分解为原子指令并生成可缓存复用的目标嵌入，再由因果Transformer控制器结合这些嵌入与实时观测实现帧级键盘鼠标控制，从而在游戏智能体中兼顾高层任务推理与低延迟动作控制。

    

    构建通用游戏智能体需要在快速变化的视觉环境中同时具备高层任务推理能力和低延迟动作控制能力。这两种能力所偏好的模型计算特性差异巨大，因此难以在单一模型中实现。在本工作中，我们提出了TaskFrame，这是一个将任务级规划与帧级键盘鼠标控制相连接的层次化规划器-控制器框架。视觉-语言任务规划器将高层目标分解为有序的原子指令序列，并通过监督学习和依赖感知的GRPO进行优化。终止每个原子指令的特殊目标token的隐藏状态提供了连续的目标嵌入，这些嵌入会被缓存并在控制步骤间复用。因果Transformer控制器将当前活跃目标的嵌入与最近的观测相结合，以预测离散的键盘和鼠标按键动作以及连续的…（原文摘要此处截断）

    arXiv:2610.40276v1 Announce Type: cross  Abstract: Building general game agents requires both high-level task reasoning and low-latency action control in rapidly changing visual environments. These capabilities favor models with substantially different computational profiles, making them difficult to realize within a single model. In this work, we present TaskFrame, a hierarchical planner-controller framework that connects task-level planning with frame-level keyboard-and-mouse control. A vision-language task planner decomposes a high-level goal into an ordered sequence of atomic instructions and is optimized through supervised learning and dependency-aware GRPO. The hidden states of special goal tokens that terminate each atomic instruction provide continuous goal embeddings that are cached and reused across control steps. A causal Transformer controller combines the embedding of the active goal with recent observations to predict discrete keyboard and mouse-button actions and continu
    
[^237]: RPSD：基于最优传输的检索特权在线自蒸馏

    RPSD: Retrieval-Privileged On-Policy Self-Distillation with Optimal Transport

    [https://arxiv.org/abs/2610.37281](https://arxiv.org/abs/2610.37281)

    该论文提出RPSD方法，通过拥有特权知识的教师模型进行在线自蒸馏以实现词元级信用分配，并利用检索相似用户的行为模式提供协同监督，从而改进基于大语言模型的生成式序列推荐。

    

    序列推荐旨在根据用户的历史行为预测其下一次交互。近期基于大语言模型（LLM）的方法将这一任务重新构建为生成式推荐，并越来越多地采用GRPO等强化学习方法进行后训练。然而，这些方法存在两个局限性：一是“信用盲”优化，即序列级的奖励被所有生成的词元共同分享；二是“协同盲”监督，即每个训练信号仅来自单个用户，忽略了相似用户之间共享的行为模式。为了解决这两个问题，我们提出了检索特权在线自蒸馏（RPSD）。针对信用盲优化问题，我们引入在线自蒸馏（OPSD），由一个拥有特权知识的教师模型重新评估学生的在线策略响应，并利用学生与教师之间的词元级置信度差异，将共享的序列级优势重塑为词元特定的优势信号……

    arXiv:2610.37281v1 Announce Type: new  Abstract: Sequential recommendation predicts a user's next interaction from historical behavior. Recent LLM-based methods recast this task as generative recommendation and increasingly adopt reinforcement learning such as GRPO for post-training. However, these methods suffer from two limitations, namely credit-blind optimization, where a sequence-level reward is shared across all generated tokens, and collaborative-blind supervision, where each training signal is derived from a single user and ignores behavioral patterns shared across similar users. To address both issues, we propose Retrieval-Privileged on-policy Self-Distillation (RPSD). For credit-blind optimization, we introduce on-policy self-distillation (OPSD), in which a teacher with privileged knowledge re-evaluates the student's on-policy response, and the token-level confidence difference between the student and teacher reshapes the shared sequence-level advantage into token-specific cr
    
[^238]: ChoreoStudio：音乐驱动群舞编舞中的“做什么、何时做、谁来做”规划

    ChoreoStudio: Planning What, When, and Who in Music-Driven Group Choreography

    [https://arxiv.org/abs/2610.32325](https://arxiv.org/abs/2610.32325)

    ChoreoStudio通过将音乐解耦为节奏与结构特征，并让全模态模型扮演编剧和导演进行显式编舞规划，从而自动决定音乐驱动群舞中队形变化的内容、时机与执行者。

    

    音乐驱动的群舞生成不仅要决定每位舞者如何移动，还要决定群体应形成什么样的队形、何时改变队形，以及由谁来执行每一次队形转换。现有方法能够生成有序且节奏同步的群体动作，但在队形演化和舞者间交互方面仍然受限。在人类编舞中，队形转换通常与高层音乐结构的变化相吻合，例如从前奏进入副歌，或从副歌进入高潮段落。我们提出了ChoreoStudio，它使编舞规划显式化。音乐解耦器首先将音频分解为帧级节奏特征和段级结构特征。在给定段级特征和稀疏标签的条件下，一个冻结的全模态模型充当“编剧”角色，生成全局语义描述，用于指导“导演”的编舞规划。基于这一上下文，导演……

    arXiv:2610.32325v1 Announce Type: cross  Abstract: Music-driven group dance generation must decide not only how each dancer moves, but also what formation the group should form, when it should change, and who should execute each transition. Existing methods can generate orderly and rhythmically synchronized group motion, but remain limited in formation evolution and inter-dancer interaction. In human choreography, formation transitions often align with changes in high-level musical structure, such as the progression from an introduction to a chorus or from a chorus to a climax. We present ChoreoStudio, which makes choreography planning explicit. A music disentangler first decomposes the audio into frame-level rhythmic features and segment-level structural features. Given the segment-level features and sparse labels, a frozen omni-modal model acts as a scriptwriter, producing a global semantic description that guides the Director's choreography planning. Based on this context, the Direc
    
[^239]: 一次评估足矣：基于轨迹校正的无反演图像编辑

    One Evaluation Is Enough: Inversion-Free Image Editing with Trajectory Correction

    [https://arxiv.org/abs/2610.30827](https://arxiv.org/abs/2610.30827)

    提出端点校准传输（ECT），一种免训练、闭式求解的无反演图像编辑方法，仅需单次场评估即可通过“先传输、后校正”的构造实现可靠的图像编辑。

    

    真实图像编辑通常依赖于反演和迭代采样，而高效的单步编辑器往往通过在多个噪声水平下估计并平均编辑场来稳定大幅度的更新。我们提出一个更严格的问题：单次时间场评估是否足以实现可靠的无反演编辑？我们的答案基于方差保持（VP）单步模型中一个此前未被充分利用的对偶性：在共享噪声状态下进行一次源-目标查询，可同时确定局部角向语义切线和干净的端点位移。我们将切线沿解析已知的剩余VP角度进行积分，得到名义上的单步传输，并利用端点位移通过受约束投影来校正其长程外推。这种“先传输、后校正”的构造产生了端点校准传输（ECT），这是一种闭式、免训练的编辑器，且仅需一个噪声水平的评估。

    arXiv:2610.30827v2 Announce Type: replace-cross  Abstract: Real-image editing commonly relies on inversion and iterative sampling, while efficient one-step editors often stabilize a large update by estimating and averaging editing fields at multiple noise levels. We ask a stricter question: is a single temporal field evaluation sufficient for reliable inversion-free editing? Our answer rests on a previously underused duality in a variance-preserving (VP) one-step model: one source-target query at a shared noisy state simultaneously determines a local angular semantic tangent and a clean endpoint displacement. We integrate the tangent over the analytically known remaining VP angle to obtain a nominal one-step transport, and use the endpoint displacement to correct its long-horizon extrapolation through a constrained projection. This transport-first, correction-second construction yields Endpoint-Calibrated Transport (ECT), a closed-form, training-free editor requiring only one noise lev
    
[^240]: Mosaic：多会话智能体强化学习

    Mosaic: Multi-Session Agentic Reinforcement Learning

    [https://arxiv.org/abs/2610.22174](https://arxiv.org/abs/2610.22174)

    提出 Mosaic 方法，通过无评论员的层次化优化机制区分多会话智能体强化学习中各会话的不同贡献，弥合单会话训练假设与多会话推理执行之间的不匹配。

    

    现有的大多数智能体强化学习方法都假设轨迹是单会话的，即交互在单一连续累积的上下文中进行。然而，上下文压缩和子智能体分叉等智能体技术可能产生跨越多个会话的轨迹，这导致单会话训练假设与推理时实际执行之间存在不匹配。因此，我们提出了多会话智能体强化学习，这是一个更通用的设定，支持一条轨迹中包含任意数量的会话。在该设定下，一种被广泛采用的方法是将轨迹级优势广播到所有会话，但这无法区分各个会话的不同贡献，也无法指导轨迹内会话的分配。为了解决这一问题，我们提出了 Mosaic，一种采用无评论员（critic-free）层次化优化的多会话智能体强化学习方法。在轨迹层面，它引入了会话使用信号（摘要在此处截断）

    arXiv:2610.22174v1 Announce Type: cross  Abstract: Most existing agentic reinforcement learning methods assume single-session trajectories, where interaction proceeds within one continuously accumulated context. However, agentic techniques such as context compaction and subagent forking may produce trajectories spanning multiple sessions, creating a mismatch between the single-session training assumption and inference-time execution. Therefore, we introduce Multi-Session Agentic Reinforcement Learning, a more general setting that supports an arbitrary number of sessions within a trajectory. Under this setting, a widely adopted method is to broadcast trajectory-level advantages to all sessions, but this does not distinguish contributions from various sessions or guide session allocation within trajectories. To address this issue, we propose Mosaic, a multi-session agentic RL method with critic-free hierarchical optimization. At the trajectory level, it incorporates session-usage signals
    
[^241]: EvoProbe：面向网络安全智能体的评估驱动基准演化框架

    EvoProbe: Evaluation-Driven Benchmark Evolution for Cybersecurity Agents

    [https://arxiv.org/abs/2610.19433](https://arxiv.org/abs/2610.19433)

    EvoProbe提出一个评估驱动的闭环框架，结合可验证子任务分数与多评审轨迹评估生成类别级诊断反馈，驱动网络安全智能体基准的持续演化，使八个受测模型在更新任务上相对下降11.8%。

    

    面向大型语言模型智能体的静态基准面临任务饱和与数据污染的风险，因此需要持续更新评估任务。然而，在多阶段网络安全任务中，仅靠总分和成功率难以揭示智能体究竟在哪些环节遇到困难，以及后续任务应当探测哪些能力。我们提出了EvoProbe，一个面向网络安全智能体的评估驱动基准演化框架，它将任务生成、诊断评估与反馈驱动的任务再生整合为一个闭环。EvoProbe将可验证的子任务分数与多评审员的轨迹评估相结合，把阶段级瓶颈以及成功与失败模式提炼为类别级的诊断反馈，用于指导后续任务生成。我们在两轮评估中对八个模型在六个类别共66个任务上进行了测试。在受控的跨轮对比中，所有八个模型在更新后的任务上得分均有所下降，相对下降幅度达11.8%。

    arXiv:2610.19433v2 Announce Type: replace  Abstract: Static benchmarks for large language model agents face risks of saturation and data contamination, motivating continual updates to evaluation tasks. However, in multi-stage cybersecurity tasks, aggregate scores and success rates alone offer limited insight into where agents struggle and what subsequent tasks should probe. We propose EvoProbe, an evaluation-driven benchmark evolution framework for cybersecurity agents that integrates task generation, diagnostic evaluation, and feedback-driven regeneration into a closed loop. EvoProbe combines verifiable subtask scores with multi-judge trajectory evaluation to distill phase-level bottlenecks and success and failure patterns into category-level Diagnostic Feedback for subsequent task generation. We evaluate eight models on 66 tasks across six categories over two rounds. In a controlled cross-round comparison, all eight models score lower on the updated tasks, with an 11.8\% relative dec
    
[^242]: RELAY：面向基于评分标准强化学习的自适应交接式选择性自蒸馏方法

    RELAY: Selective Self-Distillation with Adaptive Hand-off for Rubric-Based Reinforcement Learning

    [https://arxiv.org/abs/2610.17623](https://arxiv.org/abs/2610.17623)

    RELAY提出一种两阶段训练方法，第一阶段将冻结教师模型的选择性自蒸馏与GRPO结合，并通过监控蒸馏损失的停滞检测器自适应地在最佳时机移除教师模型、切换到纯GRPO训练，从而在基于评分标准的强化学习中超越纯GRPO方法，且停滞检测器跨模型和领域具有良好泛化性。

    

    基于评分标准的强化学习根据多条书面评分标准对回答进行评分，但会将这些标准压缩为单一奖励，这不仅丢弃了评分标准所承载的细节信息，而且当一组回答打平时无法提供GRPO奖励梯度。一种将评分标准作为特权上下文读取的冻结教师模型可以提供token级别的监督，但我们观察到其相对GRPO的增益会出现早期平台期。RELAY利用优势值和奖励来选择正优势以及低分数零优势的rollout，并监控蒸馏损失以决定何时让教师模型退场。第一阶段将冻结教师模型的选择性蒸馏与GRPO相结合；随后停滞检测器移除教师模型，第二阶段仅使用GRPO继续训练。该方法在一个模型-领域对上进行校准后，无需修改即可在另外三个模型-领域对上复用，停滞检测器在第122至171步之间触发。在所有四个设置中，RELAY在所比较的方法中于域内取得最高分数，领先于GRPO在RaR-Medici上的表现

    arXiv:2610.17623v2 Announce Type: cross  Abstract: Rubric-based reinforcement learning grades a response against many written criteria but collapses them into one reward, which discards the detail the rubric carries and gives no GRPO reward gradient when a group's responses tie. A frozen teacher that reads the rubric as privileged context provides token-level supervision, but we observe an early plateau in the gains over GRPO. RELAY uses advantages and rewards to select positive-advantage and low-scoring zero-advantage rollouts, and monitors the distillation loss to decide when to retire the teacher. Stage 1 combines selective distillation from a frozen teacher with GRPO; a plateau detector then removes the teacher, and Stage 2 continues with GRPO alone. Calibrated on one model-domain pair and reused unchanged in three others, the plateau detector fires between steps 122 and 171. RELAY scores highest in-domain among the compared methods in all four settings, ahead of GRPO on RaR-Medici
    
[^243]: 当技能犹存而访问失灵：面向持续技能内化的因子化技能记忆

    When Skills Remain But Access Fails: Factorized Skill Memory for Continual Skill Internalization

    [https://arxiv.org/abs/2610.15492](https://arxiv.org/abs/2610.15492)

    该研究揭示了持续技能内化中遗忘的两阶段层次结构——先出现无法从原始请求调用技能的“技能寻址遗忘”，再退化为“技能执行遗忘”，并据此提出因子化技能记忆（FSM），将技能寻址与技能执行的记忆分离，以缓解持续学习中的技能遗忘。

    

    技能内化旨在将外部指定的程序性技能转化为模型的持久能力，使语言模型智能体在推理时无需检索或重新注入技能描述即可执行这些技能。然而，当持续学习新技能时，先前已内化的技能是否仍然可用，目前仍缺乏充分的认识。我们研究了持续技能内化中的遗忘现象，并揭示出一个清晰的层次结构：在后续训练的早期阶段，模型可能失去从原始请求中调用旧技能的能力，而仅提供正确的规范技能名称即可大幅恢复已习得的行为；随着进一步优化，这种条件化执行也会随之退化。我们将这两个阶段分别称为技能寻址遗忘和技能执行遗忘。受此发现启发，我们提出了因子化技能记忆（FSM），它将持续技能记忆分离为一个可塑的寻址记忆……

    arXiv:2610.15492v1 Announce Type: new  Abstract: Skill internalization aims to convert externally specified procedural skills into persistent model capabilities, allowing language-model agents to execute them without retrieving or reinjecting skill descriptions at inference time. Yet when new skills are learned continually, whether previously internalized skills remain usable is still poorly understood. We study forgetting in continual skill internalization and uncover a clear hierarchical structure. Early in subsequent training, a model may lose the ability to invoke an old skill from the raw request, while supplying only the correct canonical skill name substantially restores the learned behavior; with further optimization, this conditional execution also degrades. We call these two stages skill-addressing forgetting and skill-execution forgetting. Guided by this finding, we introduce Factorized Skill Memory (FSM), which separates continual skill memory into a plastic Address Memory 
    
[^244]: BoundaryEvo：面向长链推理蒸馏的能力边界处数据-模型协同演化

    BoundaryEvo: Data-Model Co-Evolution at the Capability Boundary for Long-Chain Reasoning Distillation

    [https://arxiv.org/abs/2610.13285](https://arxiv.org/abs/2610.13285)

    BoundaryEvo提出一种两阶段框架，先帮助学生模型建立基础推理能力，再使训练数据随学生模型的能力边界协同演化，从而在仅有少量教师轨迹的条件下高效提升小模型的长链推理能力。

    

    从大型教师模型中蒸馏长链推理轨迹是提升小型语言模型推理能力的有效方法。然而，现有方法通常在蒸馏前选取固定的训练集，忽略了推理样本的有用性会随着学生模型的演进而变化这一事实。当只能使用少量教师轨迹进行训练时，这种不匹配的代价尤为显著。此外，学生模型已经掌握的样本几乎不提供新的监督信号，而远超学生能力范围的样本则可能难以从中学习。因此，训练数据应当随模型能力的演化而自适应调整，但当学生模型初始能力较弱时，可靠的数据选择十分困难。为应对这些挑战，我们的核心思想是首先建立基础推理能力，然后使训练数据适配学生模型不断演化的能力边界。我们提出BoundaryEvo，一个两阶段……（摘要至此截断）

    arXiv:2610.13285v1 Announce Type: new  Abstract: Distilling long-chain reasoning trajectories from large teacher models provides an effective way to improve the reasoning ability of small language models. However, existing methods typically select a fixed training set before distillation, overlooking that the usefulness of a reasoning example changes as the student evolves. This mismatch becomes especially costly when only a small number of teacher trajectories can be used for training. Besides, examples already mastered provide little new supervision, while examples far beyond the capability of student may be difficult to learn from. Training data should therefore adapt as model capability evolves, yet reliable data selection is difficult when the student is initially weak. To address these challenges, our key idea is to first establish the basic reasoning capability and then adapt the training data to the evolving capability boundary of the student. We propose BoundaryEvo, a two-stag
    
[^245]: 注意力非线性催生的逆深度缩放规律

    Emergent Inverse-Depth Scaling From Nonlinearity In Attention

    [https://arxiv.org/abs/2610.11063](https://arxiv.org/abs/2610.11063)

    该论文发现，注意力的非线性性使模型能够选择性聚焦相关词元、让强弱谱方向并行学习，从而在所有数据谱下涌现出损失随深度呈逆深度衰减的缩放规律，为模型深度缩放定律提供了全新机制。

    

    缩放定律描述了模型性能随数据集规模和参数量增长而呈现的幂律提升，但其背后的机制尚未被完全理解。为了解释参数量缩放，现有理论假设性能随模型深度呈幂律缩放。在线性注意力模型中，这种缩放与幂律数据谱密切相关：由于无法选择性地关注相关词元，这类模型依据全局谱强度进行学习，较强的谱方向会先于较弱的方向被学到。然而，大型语言模型可以具有很强的非线性性。本文证明，非线性注意力在所有测试的数据谱下均会产生损失随深度呈逆深度（1/深度）式衰减的现象。非线性使注意力能够选择性地聚焦于相关词元，从而使强谱方向与弱谱方向得以并行学习。这种跨层的聚焦行为启发了与中心极限定理的联系：各层共享的误差决定了损失的收敛平台期，而……

    arXiv:2610.11063v1 Announce Type: cross  Abstract: Scaling laws describe power-law improvements in model performance with dataset size and parameter count, yet their underlying mechanisms are not fully understood. To explain the parameter count scaling, existing theory posits power-law scaling with model depth. In linear-attention models, this scaling is tied to a power-law data spectrum: unable to selectively attend to relevant tokens, these models learn according to global spectral strength, with stronger directions learned before weaker ones. Large language models, however, can be strongly nonlinear. Here, we show that nonlinear attention yields inverse-depth decay of loss across all tested data spectra. Nonlinearity enables attention to focus selectively on relevant tokens, allowing strong and weak spectral directions to be learned in parallel. Similar focusing across layers motivates a connection to the central limit theorem: shared error across layers sets the loss plateau, while
    
[^246]: EvoCast：用于迭代式预测架构演进的可靠自主研究智能体

    EvoCast: Reliable Autonomous Research Agents for Iterative Forecasting Architecture Evolution

    [https://arxiv.org/abs/2610.04517](https://arxiv.org/abs/2610.04517)

    EvoCast提出了一种“认知-权限分离”设计的全自主研究智能体系统，通过LLM智能体生成假设与代码、由确定性程序权限控制实验协议与模型晋升，实现时间序列预测架构的可靠迭代演进。

    

    深度时间序列预测模型近年来快速多样化发展，然而将其适配到特定任务仍需要专家在模型选择、机制诊断、架构设计、实现与评估等方面投入大量精力。现有AutoML方法受限于预定义的搜索空间，而通用的LLM研究智能体则缺乏对实验协议和模型晋升的可靠控制。我们提出了EvoCast，一个用于迭代式预测架构演进的全自主研究智能体系统。EvoCast首先通过实际执行的机制消融实验建立并诊断任务特定基线，然后基于数据集特征、诊断结果、先前轮次经验以及失败记录，生成有证据支撑的研究方向。其核心设计——认知与权限分离——将开放式的假设生成和代码实现交由LLM智能体完成，同时由确定性程序权限来控制实验协议和模型晋升流程。

    arXiv:2610.04517v2 Announce Type: replace  Abstract: Deep time-series forecasting models have rapidly diversified, yet adapting them to a specific task still requires extensive expert effort in model selection, mechanism diagnosis, architecture design, implementation, and evaluation. Existing AutoML methods are constrained by predefined search spaces, while general-purpose LLM research agents lack reliable control over experimental protocols and model promotion. We introduce EvoCast, a fully autonomous research-agent system for iterative forecasting architecture evolution. EvoCast first establishes and diagnoses a task-specific baseline through executed mechanism ablations, then generates evidence-grounded research directions from dataset characteristics, diagnostic results, prior rounds, and failure records. Its central design, cognition-authority separation, assigns open-ended hypothesis generation and code implementation to LLM agents, while deterministic program authorities control
    
[^247]: 检索中心的成长型非参数神经网络中的深度学习

    Retrieval-Centric Deep Learning in Growing Nonparametric Neural Networks

    [https://arxiv.org/abs/2610.03858](https://arxiv.org/abs/2610.03858)

    本文提出一种在训练时为每个数据点存储键值表示、推理时通过注意力机制检索重组的成长型非参数神经网络，并为核化注意力层开发了基于函数梯度的学习规则，解决了线性注意力学习规则无法有效推广到高级核函数的难题。

    

    arXiv:2610.03858v2 公告类型：replace-cross 摘要：我们研究了一种通用的深度学习层，它不是将任意规模的训练数据压缩成固定大小的权重矩阵，而是在训练过程中为每个数据点存储一对新的键-值表示，并在推理时通过注意力机制检索和重新组合这些表示——从而形成一个不断增长的神经网络（NN）。虽然 Irie 等人（arXiv:2202.05798）基于经典的对偶性观点提出了这一思路，即将通过梯度下降训练的深度神经网络中的任意线性层表示为对训练数据点的线性注意力（LA），但正如他们所建议的那样，用更强大的注意力函数替换线性注意力并非易事：我们证明，将线性注意力情形下的学习规则直接天真地应用于高级核函数并不能带来有原则的优化。在本文中，我们填补了这一空白，基于径向基核为核化注意力层开发了基于函数梯度的学习规则。

    arXiv:2610.03858v2 Announce Type: replace-cross  Abstract: We investigate a general-purpose layer for deep learning that, instead of compressing arbitrary-size training data into fixed-size weight matrices, stores a new pair of key-value representations for every data point during training, and retrieves and recombines these representations through an attention mechanism at inference time - resulting in a growing neural net (NN). While Irie et al. (arXiv:2202.05798) have put forward this perspective from the classic duality expressing any linear layer in a deep NN trained by gradient descent as linear attention (LA) over the training data points, replacing LA by more powerful attention functions, as they suggest, turns out to be non-trivial: we show that naively applying learning rules from the LA case to advanced kernels does not lead to principled optimization. Here we fill this gap and develop functional gradient-based learning rules for kernelized attention layers, based on radial 
    
[^248]: AbsorbEvo：一个用于微波吸收体自主逆向设计的智能体框架

    AbsorbEvo: An Agentic Framework for Autonomous Inverse Design of Microwave Absorbers

    [https://arxiv.org/abs/2610.01119](https://arxiv.org/abs/2610.01119)

    本文提出AbsorbEvo智能体框架，利用大语言模型结合低成本物理预测先验与历史反馈，将自然语言性能目标自主转化为经全波仿真验证的微波吸收体设计方案。

    

    设计高性能微波吸收体需要电磁理论、材料科学和仿真编程方面的专业知识，并且涉及耗时的优化过程。在此，我们提出了 AbsorbEvo，这是一个用于自主逆向设计的智能体框架，能够将自然语言形式的性能目标转化为经过全波仿真验证的设计方案。其候选方案演化策略集成了语言推理、基于物理的预测和历史反馈。大语言模型根据任务目标和计算历史提出参数调整的方向和幅度。系统将有向增量与全局采样相结合来生成候选方案，并使用低成本预测模型作为物理先验对其进行排序。只有排名靠前的设计才会进行全波仿真。通过物理有效性检查的结果被用于评估性能并指导后续搜索。

    arXiv:2610.01119v1 Announce Type: new  Abstract: Designing high-performance microwave absorbers requires specialized expertise in electromagnetic theory, materials science and simulation programming, and entails time-consuming optimization. Here, we present AbsorbEvo, an agentic framework for autonomous inverse design that translates natural-language performance objectives into designs verified by full-wave simulations. Its candidate evolution strategy integrates language reasoning, physics-based prediction and historical feedback. A large language model proposes the directions and magnitudes of parameter adjustments based on task objectives and computational history. The system combines directed increments with global sampling to generate candidates and uses a low-cost predictive model as a physics prior to rank them. Only high-ranking designs undergo full-wave simulation. Results passing physical validity checks are used to evaluate performance and guide subsequent search. Experience
    
[^249]: SkillFM：通过潜空间流匹配为大型语言模型智能体生成技能

    SkillFM: Generating Skills for LLM Agents via Latent Flow Matching

    [https://arxiv.org/abs/2609.39382](https://arxiv.org/abs/2609.39382)

    SkillFM提出了一种无需测试时技能检索的生成式框架，通过编解码器将文本技能编码到连续潜空间，并利用改进MeanFlow训练的条件流模型直接合成任务条件化的文本技能，在ALFWorld和Search-QA等任务的基于向量的技能方法中取得了最佳整体性能。

    

    文本技能为大型语言模型智能体提供了可复用的指导，但现有方法通常依赖于人工整理的技能库或带有间接且延迟反馈的强化学习。我们提出了SkillFM（技能流匹配），这是一个生成式框架，可以直接合成以任务为条件的文本技能，无需在测试时进行技能检索。我们的框架将一个用于在连续潜空间中编码和重构文本技能的编解码器，与一个使用改进的MeanFlow训练的条件流模型相结合。在推理时，学习到的速度场支持单步潜空间采样，随后由基于LLM的解码器将采样得到的表示转换为文本指导，供冻结的下游智能体使用。我们在具身任务、问答和网购任务上对该框架进行了评估。在ALFWorld和Search-QA上，我们的方法在所比较的基于向量的技能方法中取得了最佳的整体性能。我们的分析……（摘要原文在此处截断）

    arXiv:2609.39382v1 Announce Type: new  Abstract: Textual skills provide reusable guidance for large language model agents, but existing approaches often rely on manually curated skill banks or reinforcement learning with indirect and delayed feedback. We introduce SkillFM (Skill Flow Matching), a generative framework that synthesizes task-conditioned textual skills directly without test-time skill retrieval. Our framework combines a codec for encoding and reconstructing textual skills in a continuous latent space with a conditional flow model trained using improved MeanFlow. At inference time, the learned velocity field enables single-step latent sampling, and an LLM-based decoder converts the sampled representation into textual guidance for a frozen downstream agent. We evaluate the framework on embodied tasks, question answering, and web shopping. On ALFWorld and Search-QA, our method achieves the best overall performance among the compared vector-based skill approaches. Our analyses
    
[^250]: CRJudgeBench：AI能否检测出看似合理但无效的代码审查？

    CRJudgeBench: Can AI Detect Plausible but Invalid Code Reviews?

    [https://arxiv.org/abs/2609.37216](https://arxiv.org/abs/2609.37216)

    该论文提出了包含1199个实例的CRJudgeBench基准，用于评估AI能否识别看似合理但技术上错误的代码审查评论，并设计了基于仓库上下文、主动收集代码证据进行验证的智能体裁判Sentinel。

    

    大型语言模型能够生成看似合理的代码审查评论，但这些评论可能包含技术上不正确的断言，从而误导开发者。我们研究技术可信度判断问题：即确定一条审查评论的核心技术断言是否正确，并适用于其仓库上下文中被审查的代码。现有的代码审查基准主要评估评论生成、问题发现或整体评论质量，但并未直接评估智能体能否判断单条审查评论的技术可信度。为填补这一空白，我们提出了CRJudgeBench，这是一个包含1199个实例的基准数据集，由真实的拉取请求和经专家验证的扰动构造而成，同时涵盖可信评论与看似合理但实际不可信的评论。我们进一步提出了Sentinel，一种基于仓库上下文的智能体裁判，它在做出判断之前会主动收集代码证据来验证审查评论。从Qwen3开始

    arXiv:2609.37216v1 Announce Type: cross  Abstract: Large language models can generate plausible code-review comments, but such comments may contain technically incorrect claims that mislead developers. We study technical trustworthiness judgment: determining whether a review comment's core technical claims are correct and applicable to the reviewed code in its repository context. Existing code-review benchmarks primarily evaluate review generation, issue discovery, or general comment quality, but do not directly assess whether an agent can determine the technical trustworthy of an individual review comment. To fill this gap, we introduce CRJudgeBench, a benchmark of 1199 instances constructed from real pull requests and expert-verified perturbations, covering both trustworthy and plausible but untrustworthy comments. We further present Sentinel, a repository-grounded agentic judge that actively gathers code evidence to verify review comments before making judgments. Starting from Qwen3
    
[^251]: ARC-KV：面向基于重构的KV缓存压缩的锚点搜索摊销方法

    ARC-KV: Amortizing Anchor Search for Reconstruction-Based KV Cache Compaction

    [https://arxiv.org/abs/2609.36835](https://arxiv.org/abs/2609.36835)

    ARC-KV训练值感知索引器学习可跨上下文复用的锚点选择策略，将迭代式锚点搜索进行摊销，并结合凸包约束的键合并，大幅降低基于重构的KV缓存压缩成本，同时保持下游任务性能。

    

    长上下文大语言模型推理的瓶颈在于随序列长度线性增长的KV缓存。对于长且可复用的上下文前缀，这一负担尤为严重，因为其缓存必须服务于大量下游查询。基于重构的方法（如注意力匹配）能够以紧凑的KV缓存实现出色的下游任务性能。然而，迭代式锚点搜索主导了基于OMP的注意力匹配的压缩成本。这促使我们提出选择性摊销原则：跨上下文学习一个可复用的锚点选择策略，同时保留针对特定上下文的重构。在本工作中，我们提出了ARC-KV，一种遵循该原则的新型基于重构的KV缓存压缩方法。为此，我们首先训练一个值感知索引器，通过单次评分即可选出真实键锚点。ARC-KV随后应用凸包约束的键合并，并拟合注意力质量偏置与紧凑值……

    arXiv:2609.36835v1 Announce Type: new  Abstract: Long-context large language model inference is bottlenecked by KV caches that grow linearly with sequence length. This burden is especially severe for long, reusable context prefixes, whose cache must serve many downstream queries. Reconstruction-based methods such as Attention Matching achieve strong downstream task performance with compact KV caches. However, iterative anchor search dominates the compaction cost of OMP-based Attention Matching. This motivates our selective amortization principle of learning a reusable anchor-selection policy across contexts while retaining context-specific reconstruction. In this work, we propose ARC-KV, a novel reconstruction-based KV cache compaction method that follows this principle. To this end, we first train a value-aware indexer to select real-key anchors in a single scoring pass. ARC-KV then applies convex-hull-constrained key merging and fits an attention-mass bias and compact values against 
    
[^252]: 基于杠杆值采样实现语言模型预训练的可扩展数据多样化

    Towards Scalable Data Diversification for Language Model Pretraining via Leverage Score Sampling

    [https://arxiv.org/abs/2609.32484](https://arxiv.org/abs/2609.32484)

    提出基于杠杆值采样的数据选择方法Lev，通过迭代扩展嵌入数据的行列式体积来平衡质量与多样性，且无需昂贵的矩阵重计算，实现了语言模型预训练数据的可扩展多样化选择。

    

    语言模型预训练的数据选择面临质量与多样性之间的根本性矛盾。虽然质量过滤在实证上是有效的，但它常常引发多样性坍缩：由于偏好与高质量参考语料库（如教育类或问答式数据）相似的文本，它系统性地排除了来自代表性不足领域的有价值数据。相比之下，多样化选择能够保持领域平衡并带来更稳健的下游性能，然而现有方法要么专注于以覆盖为导向的目标而间接增强多样性，要么通过代价高昂的协方差矩阵重计算来直接优化多样性，从而限制了可扩展性。为解决这些问题，我们提出了杠杆值采样，它通过杠杆值迭代地选择能够最大程度扩展嵌入数据行列式体积的样本，这是一种计算高效的选择标准，无需进行矩阵重计算。

    arXiv:2609.32484v2 Announce Type: replace  Abstract: Data selection for language model pretraining faces a fundamental tension between quality and diversity. While quality filtering is empirically effective, it often induces diversity collapse: by favoring texts similar to high-quality reference corpora (e.g., educational or QA-style data), it systematically excludes valuable data from underrepresented domains. In contrast, diversified selection preserves domain balance and encourages robust downstream performance, yet existing methods either focus on coverage-oriented objectives that indirectly enhance diversity, or directly optimize for diversity via costly covariance matrix recomputation that limits scalability. To address these issues, we introduce \textbf{Leverage Score Sampling (Lev)}, which iteratively selects samples that maximally expand the determinantal volume of the embedded data via leverage scores, a computationally efficient criterion that eliminates matrix recomputation
    
[^253]: DOHF：基于Doob h-变换引导的在线扩散模型微调

    DOHF: Online Diffusion Fine-tuning with Doob's $h$-transform Guidance

    [https://arxiv.org/abs/2609.31882](https://arxiv.org/abs/2609.31882)

    提出DOHF方法，将Doob h-变换转化为实用的在线训练算法，通过为生成样本分配最优性权重、估计局部修正∇log h并直接蒸馏进生成模型，无需额外网络评估即可兼容黑盒与不可微奖励，实现扩散模型的高效在线微调。

    

    基于奖励的扩散模型微调在理想结果稀少或条件修正估计代价高昂时面临实际挑战。在本工作中，我们提出了扩散在线h引导微调（Diffusion Online h-guidance Fine-tuning, DOHF），将Doob h-变换转化为一种实用的在线训练算法。DOHF为生成的样本分配最优性权重，在当前rollout策略下估计归一化的局部修正 ∇log h，并将其直接蒸馏到生成模型中。在理论上，我们通过统一的h-变换视角刻画了总体最优的DiffusionNFT更新以及各类无分类器引导（classifier-free guidance）方法。在方法论上，我们的框架无需额外的网络评估即可兼容黑盒奖励和不可微奖励。我们进一步在三个实证场景中展示了对齐效果的提升。我们的工作展示了如何以低成本的方式调整概率条件化（原文在此处截断）。

    arXiv:2609.31882v2 Announce Type: replace-cross  Abstract: Reward-based diffusion fine-tuning faces practical challenges when desirable outcomes are rare or conditioning corrections are costly to estimate. In this work, we propose Diffusion Online $h$-guidance Fine-tuning (DOHF), which turns Doob's $h$-transform into a practical online training algorithm. DOHF assigns optimality weights to generated samples, estimates the normalized local correction $\nabla\log h$ under the current rollout policy, and distills it directly into the generative model. Theoretically, we characterize the population-optimal DiffusionNFT update as well as the various classfier free guidance methods through a unified $h$-transform perspective. Methodologically, our framework accommodates black-box and non-differentiable rewards without additional network evaluations. We further show improved alignments under three empirical scenarios. Our work demonstrates how adapting probabilistic conditioning through inexpe
    
[^254]: InternW0：面向高效真实世界交互的基础物理世界模型

    InternW0: A Foundational Physical World Model for Efficient Real-World Interactions

    [https://arxiv.org/abs/2609.27656](https://arxiv.org/abs/2609.27656)

    InternW0通过非对称的视频专家-动作专家架构联合学习视觉动态预测与连续机器人控制，并借助逐层K/V缓存重用和观测条件化上下文路由，避免了每次动作更新都重新生成未来，从而实现高效的真实世界交互。

    

    物理智能需要的不仅仅是预测世界如何演化：预测结果必须在世界持续变化时保持可执行性。我们提出InternW0，这是上海人工智能实验室InternW物理世界模型系列的首个实例，其构建围绕全模态接口、异步多频率处理，以及部分观测和外部影响下的局部物理建模。InternW0通过带有流匹配的非对称视频-动作架构，联合学习未来视觉动态与连续机器人控制。其中高容量的视频专家提供更长时间跨度的预测上下文，而轻量级的动作专家则以更快的时标运行。InternW0无需为每次动作更新都重新生成未来，而是重用逐层K/V缓存，并通过观测条件化的上下文路由将其适配到新观测到的状态。领域专用接口和软提示支持异构的（摘要在此处截断）

    arXiv:2609.27656v1 Announce Type: cross  Abstract: Physical intelligence requires more than predicting how the world may evolve: predictions must remain actionable as the world continues to change. We introduce InternW0, the first instantiation of the InternW physical world model series from Shanghai AI Laboratory, built around omnimodal interfaces, asynchronous multi-frequency processing, and local physical modeling under partial observations and external influences. InternW0 jointly learns future visual dynamics and continuous robot control through an asymmetric video--action architecture with flow matching. A high-capacity video expert provides longer-horizon predictive context, while a lightweight action expert operates at a faster timescale. Instead of regenerating the future for every action update, InternW0 reuses layerwise K/V and adapts it to newly observed states through observation-conditioned context routing. Domain-specific interfaces and soft prompts support heterogeneous
    
[^255]: FinalityBench：面向延迟与冲突金融终态下智能体决策的效果级基准测试

    FinalityBench: An Effect-Level Benchmark for Agent Decisions Under Delayed and Conflicting Financial Finality

    [https://arxiv.org/abs/2609.04706](https://arxiv.org/abs/2609.04706)

    FinalityBench是一个基于隐藏规范事件日志和故障注入传输流构建的可执行基准测试，通过以商家的最终经济损失为评分标准，评估智能体在支付系统间信息延迟与冲突的条件下做出发货、重扣款、退款或等待等不可逆决策的能力。

    

    商家的支付处理系统、账本、ERP和银行流水由会被延迟、重复、丢弃和重新排序的消息进行更新，因此在数分钟之内，这四个系统可能对同一订单持有相互矛盾的认知。负责处理异常的智能体必须决定是发货、重新提交扣款、退款还是等待，同时明知其中某些操作无法撤销。我们提出了FinalityBench——一个针对此类决策的可执行基准测试。它维护一份隐藏的规范事件日志，并通过各自独立注入故障的传输流推导出每个系统的视图，因此系统间的分歧源于明确规定的故障语义，而非人为编造。评分基于已执行的货币效果：每个场景根据商家的最终经济状况进行打分，并与一个知晓待处理扣款何时解决的特权参考系统进行对比。该语料库包含321个任务，其中包括45对孪生任务（共90个任务）：这些孪生任务在决策时刻四个系统的视图完全相同，其授权……（原文摘要在此处截断）

    arXiv:2609.04706v1 Announce Type: new  Abstract: A merchant's payment processor, ledger, ERP and bank feed are updated by messages that get delayed, duplicated, dropped and reordered, so for minutes at a time the four hold contradictory beliefs about the same order. An agent resolving the exception must decide whether to ship goods, re-submit a capture, refund or wait, knowing some of those cannot be undone. We present FinalityBench, an executable benchmark for that decision. It keeps a hidden canonical event log and derives each system's view from a separately faulted delivery stream, so disagreement follows from specified fault semantics rather than being authored. Grading is on executed monetary effects: an episode is scored by the merchant's terminal economic position, relative to a privileged reference told when the pending capture resolves. The corpus of 321 tasks includes 45 twin pairs (90 tasks): tasks whose four system views are identical at the decision instant, whose authori
    
[^256]: 重新思考面向安全关键具身系统的世界模型

    Rethinking World Models for Safety-Critical Embodied Systems

    [https://arxiv.org/abs/2609.03774](https://arxiv.org/abs/2609.03774)

    该论文指出现有世界模型存在似然与风险、预测与干预、有限时域预测与累积后果三重结构性错位，并提出以决策为中心的风险知情世界模型（RIWM），通过整合决策相关表征、反事实推理、安全关键情景记忆与运行时安全保障来支撑安全关键具身系统。

    

    世界模型已经从紧凑的潜在动力学模型发展为具身环境的生成式、可控且可交互的模拟器。然而，高预测似然和高视觉保真度并不一定能保证模型保留了安全决策所需的证据。本视角论文指出了当前世界建模中的三种结构性错位：似然与风险之间的错位、预测与干预之间的错位，以及有限时域预测与累积后果之间的错位。我们提出风险知情世界模型（RIWM），作为安全关键具身系统的一种以决策为中心的研究方向。RIWM 将世界建模围绕后果、干预、认知不确定性和可恢复性来组织，并整合了四种相互依赖的能力：决策相关表征、反事实推理、安全关键的情景记忆以及运行时安全保障。它区分了物理层面、社会层面和操作层面的……

    arXiv:2609.03774v1 Announce Type: new  Abstract: World models have progressed from compact latent dynamics to generative, controllable, and interactive simulators of embodied environments. However, high predictive likelihood and visual fidelity do not necessarily ensure that a model preserves the evidence required for safe decision-making. This perspective identifies three structural mismatches in current world modeling: likelihood versus risk, prediction versus intervention, and finite-horizon prediction versus accumulated consequences. We propose the Risk-Informed World Model (RIWM) as a decision-centric research direction for safety-critical embodied systems. RIWM organizes world modeling around consequences, intervention, epistemic uncertainty, and recoverability, and integrates four interdependent capabilities: decision-relevant representation, counterfactual reasoning, safety-critical episodic memory, and runtime safety assurance. It distinguishes physical, social, and operationa
    
[^257]: RePolicy：智能体安全防护中安全策略调用的强化学习

    RePolicy: Reinforcement Learning for Safety-Policy Invocation in Agent Safeguards

    [https://arxiv.org/abs/2608.24275](https://arxiv.org/abs/2608.24275)

    RePolicy通过强化学习动态调用安全策略，实现了对未见轨迹和变化策略上下文的高鲁棒性安全检测。

    

    摘要：arXiv:2608.24275v1 公告类型：新 摘要：保护语言模型智能体需要在上下文相关的安全策略下评估完整的执行轨迹。现有的策略感知防护主要依赖于提示或监督微调，限制了其适应未见轨迹和变化策略上下文的能力。我们提出了RePolicy，一种通过强化学习学习安全策略调用的智能体防护方法。给定智能体轨迹和动态策略库，RePolicy调用适用策略，并利用其内容生成基于策略的理由和安全判断。我们构建了PolicyTraj-20K以支持监督初始化，随后使用GRPO结合可验证奖励和策略上下文扰动。在六个智能体安全基准上的实验表明，RePolicy在变化策略上下文下实现了强大的整体安全检测性能和稳健的策略调用。

    arXiv:2608.24275v1 Announce Type: new  Abstract: Safeguarding language model agents requires assessing complete execution trajectories under context-dependent safety policies. Existing policy-aware safeguards mainly rely on prompting or supervised fine-tuning, limiting their ability to adapt to unseen trajectories and changing policy contexts. We propose RePolicy, an agent safeguard that learns safety-policy invocation through reinforcement learning. Given an agent trajectory and a dynamic policy library, RePolicy invokes the applicable policy and uses its content to produce a policy-grounded rationale and safety judgment. We construct PolicyTraj-20K to support supervised initialization, followed by GRPO with verifiable rewards and policy-context perturbation. Experiments across six agent safety benchmarks show that RePolicy achieves strong overall safety-detection performance and robust policy invocation under varying policy contexts.
    
[^258]: 携带无人机的旅行窃贼问题：驾驶、装载、飞行

    Drive, Pack, Fly: The Travelling Thief Problem with Drone

    [https://arxiv.org/abs/2608.16435](https://arxiv.org/abs/2608.16435)

    本文提出携带无人机的旅行窃贼问题，通过联合优化物品选择、车辆路线和飞行同步，最大化扣除时间成本的利润，并采用混合整数规划、元启发式和深度强化学习求解。

    

    在收集作业中，累积的负载会逐渐减慢车辆速度，对路线效率产生累积性惩罚。机载无人机可以通过取回外围物品来抵消这一惩罚，从而缩短完成时间并增加运营利润。然而，行驶时间仍取决于负载，且地面车辆收集的每个物品都会改变控制无人机发射和会合点的到达时间。本文介绍了携带无人机的旅行窃贼问题（TTP-D），该问题通过联合优化物品选择、车辆路线和飞行同步，以最大化收集利润（扣除基于时间的租赁成本）。我们提出了一个混合整数线性规划模型，可最优求解小规模实例，并开发了元启发式算法和基于注意力的深度强化学习（DRL）策略来处理更大规模的实例。我们还提出了一种学习者初始化的混合求解器，其中DRL策略用于初始化。

    arXiv:2608.16435v1 Announce Type: new  Abstract: In collection operations, accumulating payload progressively slows the vehicle, imposing a cumulative penalty on routing efficiency. An onboard drone can offset this penalty by retrieving outlying items, thereby shortening the makespan and increasing operational profit. However, travel time remains load-dependent, and each item collected by the ground vehicle shifts the arrival times that govern the drone's launch and rendezvous points. This paper introduces the Travelling Thief Problem with Drone (TTP-D), which maximises the collected profit, net of a time-based rental cost, by jointly optimising item selection, vehicle routing, and flight synchronisation. We formulate a mixed-integer linear program that solves small instances to optimality, and develop both metaheuristics and an attention-based Deep Reinforcement Learning (DRL) policy for larger instances. We further propose a learner-initialised hybrid solver, in which the DRL policy 
    
[^259]: 谁在主导？面向图表到代码生成的令牌级模态仲裁

    Who Leads Now? Token-Level Modality Arbitration for Chart-to-Code Generation

    [https://arxiv.org/abs/2608.15510](https://arxiv.org/abs/2608.15510)

    本文提出MoCA方法，通过分离视觉与编码能力并引入轻量级仲裁器在令牌级动态权衡两者贡献，解决了图表到代码生成中多模态能力联合训练的干扰问题。

    

    图表到代码生成要求模型读取图表的细粒度视觉细节，并编写可执行的代码来重现它。现有的图表到代码方法要么分别训练视觉和编码能力，要么在图表到代码数据上微调时将这两种能力纠缠在一起。这两种策略都未考虑这两种能力的本质差异，也未考虑在联合优化时产生的干扰。我们提出了MoCA（跨模态仲裁混合），它将这两种能力分离而非混合。MoCA基于跨模态仲裁块（CAB），该块维护视觉分支和代码分支作为两条不同的路径，并有一个轻量级仲裁器在每一层和每个生成的令牌上仲裁它们的相对贡献。我们分两个阶段训练MoCA：首先在自蒸馏推理轨迹上进行监督预热，将视觉理解分解为明确的步骤，然后进行强化学习。

    arXiv:2608.15510v1 Announce Type: new  Abstract: Chart-to-code generation requires a model to read the fine-grained visual details of a chart and write executable code that reproduces it. Existing chart-to-code methods either train visual and coding abilities separately, or fine-tune on chart-to-code data with the two abilities entangled. Neither strategy accounts for the distinct nature of the two abilities or the interference that arises when they are optimized together. We propose MoCA (Mixture of Cross-modal Arbitration), which separates the two abilities rather than blending them. MoCA is built on Cross-modal Arbitration Block (CAB), which maintains a visual branch and a code branch as two distinct pathways, and a lightweight arbiter that arbitrates their relative contributions at every layer and generated token. We train MoCA in two stages: a supervised warm-up on self-distilled reasoning trajectories that decomposes visual understanding into explicit steps, followed by reinforce
    
[^260]: KVDiagnosis：诊断长上下文语言模型中KV缓存压缩失败问题

    KVDiagnosis: Diagnosing KV-Cache Compression Failures in Long-Context Language Models

    [https://arxiv.org/abs/2608.09412](https://arxiv.org/abs/2608.09412)

    本文提出KVDiagnosis诊断框架，从证据保留、注意力分布和下一词预测变化三个维度系统分析KV缓存压缩失败的原因，帮助开发者定位压缩干扰推理的具体环节并形成修复假设。

    

    当键值缓存压缩降低语言模型的准确率时，仅凭基准测试分数无法解释其中的原因。我们提出了KVDiagnosis，这是一个针对KV缓存压缩的诊断框架，帮助开发者识别压缩在何处干扰了推理过程，并形成关于如何解决这些失败的假设。KVDiagnosis会识别出模型在使用完整缓存时回答正确、但在压缩后回答错误的问题，并从三个维度刻画这些失败：证据保留情况、对保留证据的注意力分布，以及下一个词预测的变化。这些观察结果可指导开展有针对性的实验，以检验关于压缩失败来源的假设。我们在RULER、Qasper和HotpotQA三个基准上评估了八种压缩方法，发现即使在相同的缓存预算下，失败率相近的压缩方法也可能在截然不同的问题集合上导致错误。本文还通过SnapKV、ThinK等方法的案例研究（摘要在此处截断）进行了深入分析。

    arXiv:2608.09412v2 Announce Type: replace  Abstract: When key-value (KV) cache compression lowers a language model's accuracy, benchmark scores alone cannot explain why. We propose KVDiagnosis, a diagnostic framework for KV-cache compression that helps developers identify where compression disrupts inference and formulate hypotheses about how to address these failures. KVDiagnosis identifies questions that a model answers correctly with the full cache but incorrectly after compression. It characterizes these failures along three dimensions: evidence retention, attention to retained evidence, and shifts in next-token predictions. These observations guide targeted experiments to test hypotheses about the sources of compression failures. We evaluate eight compression methods on RULER, Qasper, and HotpotQA. We find that even at the same cache budget, compression methods with similar failure rates can cause errors on substantially different sets of questions. Case studies with SnapKV, ThinK
    
[^261]: 通过对比激活添加在Qwen3中引导跨期偏好

    Intertemporal Preference Steering in Qwen3 via Contrastive Activation Addition

    [https://arxiv.org/abs/2608.03892](https://arxiv.org/abs/2608.03892)

    该研究通过对比线性探针在Qwen3-32B的残差流中识别出时间视野方向，并利用对比激活添加技术实现对模型短期与长期跨期偏好的大幅双向引导。

    

    我们研究了大语言模型Qwen3-32B中时间视野的线性表示，并利用它们来改变模型的时间相关偏好、推荐和能力。我们在教师强制（teacher-forced）的时间选择答案上训练对比线性探针，以在模型残差流中找到“短期与长期”的方向，并在留出的二元时间选择任务、分布外的货币跨期选择任务以及TravelPlanner能力基准上评估对比激活添加（contrastive activation-addition）引导方法。核心结果是：时间视野方向可以通过简单的对比线性探针识别出来，进而用于引导（steering），从而引起大幅度的双向偏好改变。在一个改变奖励大小和延迟时长的分布外货币选择任务中，引导在两个方向上都强烈地移动了模型在“较小-较早”奖励与“较大-较晚”奖励之间的无差异阈值。我们进一步……

    arXiv:2608.03892v2 Announce Type: replace  Abstract: We study linear representations of temporal horizon in the large language model Qwen3-32B and use them to change the model's time-related preferences, recommendations, and capabilities. We train contrastive linear probes on teacher-forced temporal-choice answers to find a short-term versus long-term direction in the model's residual stream, and evaluate contrastive activation-addition steering on a held-out binary temporal-choice task, an out-of-distribution monetary intertemporal-choice task, and a TravelPlanner capability benchmark. The central result is that temporal-horizon directions can be identified with simple contrastive linear probes and then used for steering to induce large, bidirectional preference changes. On an out-of-distribution monetary choice task that varies reward size and delay, steering strongly shifts the model's indifference threshold between smaller-sooner and larger-later rewards in both directions. We furt
    
[^262]: 应该生成谁？开放生成中人口统计目标的正当性论证

    Who Should Be Generated? Justifying Demographic Targets in Open-Ended Generation

    [https://arxiv.org/abs/2608.02551](https://arxiv.org/abs/2608.02551)

    该论文针对开放生成中人口属性未指明时的公平性评估，形式化了“缺失目标问题”，并将目标分布的构建分解为评估对象、先验可采性、分配方式与操作化四个承诺，为生成式审计中人口统计目标的选择提供了正当性论证框架。

    

    公平性评估不仅关注模型生成了什么，还关注其输出应当与什么进行比较。当模型生成“一位美国的CEO”时，提示词将人口统计特征的具体呈现留给了模型。现有的群体公平性定义假设敏感属性在输入端是给定的，而生成式审计则考察输出端的人口统计构成，但其用于比较的目标通常是直接给定的，而非经过论证的。上游的问题在于：目标分布应该是什么？我们针对人口属性未指明的生成任务形式化了这一“缺失目标问题”，并将目标构建分解为四个承诺：评估对象、先验可采性、分配方式与操作化。在此框架下，对于所声明的公共世界用途，我们在地理成员身份的解释下采纳地理先验。职业先验，在在任者……（原文摘要在此处截断）

    arXiv:2608.02551v2 Announce Type: replace-cross  Abstract: Fairness evaluation concerns not only what a model produces, but also what its outputs ought to be compared against. When a model generates "a CEO in the United States," the prompt leaves demographic realization to the model. Existing group fairness definitions assume that sensitive attributes are given on the input side. Generative audits instead examine output-side demographic composition, yet the targets they compare it against are typically supplied rather than justified. The upstream question is what the target distribution should be. We formalize this missing-target problem for demographic-value-unspecified generation and decompose target construction into four commitments: the evaluative object, prior admissibility, allocation, and operationalization. In this framework, we admit the geographic prior under a geographic-membership interpretation for the declared public-world use. The occupational prior, under an incumbency
    
[^263]: 超越幅度与形状：一种面向时间序列预测的方向感知损失函数

    Beyond Magnitude and Shape: A Direction-Aware Loss for Time Series Forecasting

    [https://arxiv.org/abs/2608.01857](https://arxiv.org/abs/2608.01857)

    提出CosDir，一种基于余弦相似度对齐预测与目标差分向量的尺度不变方向感知损失，可弥补MSE在小幅变动方向上学习信号的缺失，且能作为即插即用组件附加到任意预测骨干网络而无需架构改动。

    

    变化的方向——即序列将上升还是下降——在风险管理和金融预测等以决策为导向的应用中，往往与变化的具体数值同等重要。然而，大多数预测损失函数要么优化点值的幅度，要么优化形状与频率结构，没有任何一种明确针对变化的方向。在本文中，我们发现用MSE训练的预测器在小幅变动的方向判断上会失效。为解决这一问题，我们提出了CosDir，一种简单而有效的方向感知损失，通过余弦相似度对齐预测与目标的差分向量。由于具有尺度不变性，CosDir能在小幅变动上保持方向梯度，恰好在MSE忽视之处重新注入学习信号。CosDir是一个轻量级的即插即用损失项，可附加到任何骨干网络而无需修改架构。由于方向项与幅度项的最佳混合比例因数据集而异，我们……

    arXiv:2608.01857v2 Announce Type: replace-cross  Abstract: The direction of change --- whether a series will move up or down --- is often as important as its exact value in decisiondriven applications such as risk management and financial forecasting. However, most forecasting losses optimize either point magnitude or shape and frequency structure, and none explicitly targets the direction of change. In this paper, we find that MSE-trained forecasters fail on the direction of small moves. To address this, we propose CosDir, a simple yet effective direction-aware loss that aligns the difference vectors of the prediction and the target via cosine similarity. Being scale-invariant, CosDir keeps a directional gradient on small moves, re-injecting learning signal exactly where MSE neglects it. CosDir is a lightweight, plug-in term that attaches to any backbone without architectural modification. Since the best ratio for mixing the directional and magnitude terms differs across datasets, we 
    
[^264]: FL-OA：一种面向智能设备的具有外包审计机制的拜占庭鲁棒联邦学习框架

    FL-OA: A Byzantine-Robust Federated Learning Framework with Outsourced Auditing for Intelligent Devices

    [https://arxiv.org/abs/2608.01095](https://arxiv.org/abs/2608.01095)

    FL-OA通过让服务器与持有根数据集的第三方组织合作执行外包审计，摆脱了“恶意设备不超过50%”等强假设，同时兼顾设备间统计异质性和客户端更新的高维性，实现了面向智能设备的拜占庭鲁棒联邦学习。

    

    联邦学习（FL）使多个智能设备能够在不共享原始数据的情况下协同训练高精度模型。然而，由于其分布式特性，联邦学习容易受到拜占庭攻击。现有的防御方法依赖于较强的假设，例如恶意设备比例不超过50%，或服务器拥有与训练任务相匹配的额外根数据集。此外，由于这些方法忽略了 i）设备间的统计异质性以及 ii）客户端更新的高维性，其防御效果有限。为解决这些问题，我们提出了FL-OA，一种利用外包审计的拜占庭鲁棒联邦学习框架。在FL-OA中，服务器与持有根数据集的第三方组织协作执行外包审计，从而使服务器能够在无需强假设的情况下实现鲁棒聚合。此外，FL-OA还引入了基于梯度上升的……（原文摘要到此截断）

    arXiv:2608.01095v2 Announce Type: replace-cross  Abstract: Federated Learning (FL) enables multiple intelligent devices to collaboratively train a high-accuracy model without sharing raw data. However, due to its distributed nature, FL is vulnerable to Byzantine attacks. Existing defense methods rely on strong assumptions, such as the proportion of malicious devices not exceeding 50\% or the server having an additional root dataset that matches the training task. Moreover, they show limited efficacy as they overlook $i)$ statistical heterogeneity across devices and $ii)$ the high dimensionality of client updates. To address these concerns, we propose FL-OA, a Byzantine-robust federated learning framework utilizing outsourced auditing. In FL-OA, the server collaborates with a third-party organization that holds a root dataset to perform outsourced auditing, thereby enabling the server to achieve robust aggregation without strong assumptions. Additionally, FL-OA introduces a gradient asc
    
[^265]: 仅在路径分支处搜索：用于四连通网格最优寻路的关键区间图

    Searching Only Where Paths Branch: Key-Interval Graphs for Optimal Four-Connected Grid Pathfinding

    [https://arxiv.org/abs/2607.23393](https://arxiv.org/abs/2607.23393)

    该论文提出关键区间图表示法，只在障碍物旁路径可分支的关键区间建立图顶点，配合KIA*算法实现线性时间建图与四连通网格的最优寻路，在八个基准测试上比四连通JPS快1.6至5.6倍。

    

    我们提出了用于四连通网格地图最优寻路的关键区间表示法。自由空间被分解为可通行单元格的最大垂直连续段，称为区间。位于障碍物旁、路径可以分支处的关键区间成为图的顶点。边连接相邻的关键区间，或通过非关键区间链将它们联系起来。沿每条边，一个端点区间的任意单元格都可以通过曼哈顿长度的路径到达另一个端点区间的任意单元格。我们以网格规模的线性时间构建该图。其顶点数和边数至多与障碍物角点数呈线性关系，且我们给出的这两个界都是紧的。关键区间A*（KIA*）能够一步之内精确地在整条链上传播到达代价剖面，每个剖面由单个单元格及其代价表示。KIA*是完备且最优的。在八个标准基准测试组上，它比四连通跳跃点搜索（Jump Point Search）快1.6至5.6倍；在大规模……（原文摘要在此处截断）

    arXiv:2607.23393v2 Announce Type: replace  Abstract: We introduce the key-interval representation for optimal pathfinding on four-connected grid maps. Free space is decomposed into maximal vertical runs of traversable cells, called intervals. Key intervals, which lie beside obstacles where paths can branch, become graph vertices. Edges connect adjacent key intervals or link them through chains of non-key intervals. Along each edge, any cell of one endpoint interval can reach any cell of the other by a path of Manhattan length. We construct the graph in time linear in the grid size. Its numbers of vertices and edges are at most linear in the number of obstacle corners, and our bounds on both are tight. Key-Interval A* (KIA*) propagates arrival-cost profiles exactly across entire chains in one step. A single cell and its cost represent each profile. KIA* is complete and optimal. Across eight standard benchmark groups, it is 1.6-5.6x faster than four-connected Jump Point Search; on large 
    
[^266]: 人机替代原则：在你的组织中，你何时会被AI取代？

    The Human-AI Substitution Principle: When will you be replaced by AI in your organization?

    [https://arxiv.org/abs/2607.20781](https://arxiv.org/abs/2607.20781)

    该论文提出了“人机替代原则”，基于技能获取与AI扩展之间的经济不对称性，精确确定了AI在层级组织中取代人类员工的条件，并揭示了AI采用可能引发突变的劳动力转型。

    

    arXiv:2607.20781v2 公告类型：替换 摘要：人工智能（AI）正迅速改变组织，提出了一个基本的组织与经济问题：人类员工何时会被AI取代？我们提出了一个分析模型，用于研究层级组织中的“人机任务分配”（HAT）。HAT模型的一个核心特征在于，它正式编码了人类技能获取与AI能力扩展之间的经济不对称性。该模型使我们能够推导出风险调整成本、技能、组织深度、部署规模、战略适应性和风险如何共同决定人机替代发生的时间、地点、原因及结构条件。一个关键结果是“人机替代原则”，它基于正式的不对称假设，提供了AI取代人类劳动力的精确条件。基于这一结果，我们表明AI的采用可能导致突然的劳动力转变、混合人机协作等。

    arXiv:2607.20781v2 Announce Type: replace  Abstract: Artificial Intelligence (AI) is rapidly transforming organizations, raising a fundamental organizational and economic question: when will a human employee be replaced by AI? We present an analytical model for studying Human--AI Task Allocation (HAT) in hierarchical organizations. A central feature of the HAT model is that it formally encodes the economic asymmetry between human skill acquisition and AI capability scaling. The HAT model allows us to derive how risk-adjusted costs, skills, organizational depth, deployment scale, strategic adaptation, and risk jointly determine when, where, why, and under what structural conditions human--AI replacement occurs. A key result is the Human--AI Substitution Principle, which provides a precise condition --- grounded in the formal asymmetry assumption --- under which AI replaces human labor. Building on this result, we show that AI adoption can produce abrupt workforce transitions, hybrid hum
    
[^267]: EvoGUI：一个面向GUI状态转换理解的演进感知基准

    EvoGUI: An Evolution-Aware Benchmark for GUI State-Transition Understanding

    [https://arxiv.org/abs/2607.17050](https://arxiv.org/abs/2607.17050)

    EvoGUI是一个无需额外标注的诊断性基准框架，它将GUI轨迹转化为时序排序、逆向预测和对比判别三种视觉问答探测任务，用以隔离评估模型对界面状态转换的理解能力，并揭示出即使最强的视觉语言模型也仅达到60.4 EvoGain，模型规模与GUI专业化均无法可靠预测这项能力。

    

    GUI智能体必须推理动作如何改变界面状态，但端到端成功率将这种能力与感知、定位、规划和恢复等能力纠缠在一起。我们提出了EvoGUI，一个诊断性框架，它将归一化的GUI轨迹转换为三个互补的视觉问答探测任务：时序排序、逆向动作/值预测以及对比式单步后继判别。这些任务的标签直接来源于轨迹顺序和记录的动作，在轨迹归一化之后无需额外的任务标签标注。我们基于Mind2Web和WebLINX构建了EvoGUI-Bench，产生涵盖120个领域的3,000个实例，并以零样本方式评估了28种视觉语言模型配置。表现最强的模型仅达到60.4的EvoGain，且模型规模和GUI专业化并不能可靠地预测性能。这些结果确立了EvoGUI-Bench作为端到端评估的可扩展诊断补充。

    arXiv:2607.17050v2 Announce Type: replace-cross  Abstract: GUI agents must reason about how actions transform interface states, but end-to-end success rates entangle this ability with perception, grounding, planning, and recovery. We introduce EvoGUI, a diagnostic framework that converts normalized GUI trajectories into three complementary visual question answering probes: temporal ordering, inverse action/value prediction, and contrastive one-step successor discrimination. Their labels are derived from trajectory order and logged actions, requiring no additional task-label annotation after trajectory normalization. We instantiate EvoGUI-Bench from Mind2Web and WebLINX, yielding 3,000 instances across 120 domains, and evaluate 28 vision-language model configurations zero-shot. The strongest model reaches only 60.4 EvoGain, while model scale and GUI specialization do not reliably predict performance. These results establish EvoGUI-Bench as a scalable diagnostic complement to end-to-end 
    
[^268]: FAR：面向测试时恢复与持续策略改进的故障感知重试

    FAR: Failure-Aware Retry for Test-Time Recovery and Continual Policy Improvement

    [https://arxiv.org/abs/2607.01111](https://arxiv.org/abs/2607.01111)

    提出故障感知重试框架FAR，通过故障对比偏好适应与轻量动作扰动让机器人在测试时从失败中学习并自主恢复任务，同时将成功恢复轨迹纳入训练实现持续策略改进，成功率平均提升17.6%。

    

    机器人策略在真实环境中部署时不可避免地会遇到失败。简单的重试往往重复同样的错误，而许多现有的恢复方法则依赖于人工干预。本文提出了故障感知重试，这是一个使机器人能够在测试时从之前的失败中学习、相应地调整自身行为、并最终自主完成任务的框架。FAR结合了两项技术：故障对比偏好适应，即从失败中构建偏好学习数据，引导策略远离之前不成功的行为；以及在重试期间施加轻量级的动作扰动，以鼓励局部探索。我们进一步将成功的恢复轨迹纳入训练循环，以实现持续的策略改进。在仿真和真实世界操作任务上的实验表明，FAR显著提升了成功率和鲁棒性，平均提升达17.6%以上。

    arXiv:2607.01111v2 Announce Type: replace-cross  Abstract: Robot policies inevitably encounter failures when deployed in real environments. Naive retries often repeat the same mistakes, while many existing recovery methods rely on human intervention. In this paper, we propose Failure-Aware Retry (FAR), a framework that enables robots to learn from previous failures at test time, adapt their behavior accordingly, and eventually complete the task autonomously. FAR combines Failure-Contrastive Preference Adaptation, which constructs preference learning data from failures to steer the policy away from previously unsuccessful behaviors, with lightweight action perturbations during retries to encourage local exploration. We further incorporate successful recovery trajectories into a training loop for continual policy improvement. Experiments in both simulation and real-world manipulation tasks show that FAR substantially improves success rates and robustness, with average gains of 17.6% over
    
[^269]: 反转贝尔曼方程：从Q值到世界模型

    Inverting the Bellman Equation: From $Q$-Values to World Models

    [https://arxiv.org/abs/2606.21173](https://arxiv.org/abs/2606.21173)

    本文打破了基于模型与免模型强化学习的传统界限，证明了基于价值的智能体在足够丰富的奖励函数集合上训练时会隐式编码唯一且准确的世界模型，并提出P-learning方法（Q-learning的逆过程）从智能体的Q值、策略和奖励中提取该环境模型。

    

    基于模型和免模型的强化学习传统上被视为两种独立的范式：免模型智能体通常不去学习转移核 $P$ 的模型，而是估计与特定策略和奖励相绑定的价值函数。在本文中，我们挑战了这一二分法，证明了在足够丰富的奖励函数集合上训练的基于价值的智能体（例如使用目标条件强化学习）会隐式地编码一个唯一且准确的世界模型。为了在实践中提取这一模型，我们引入了 $P$-learning，它是 Q-learning 的逆过程类似物，通过从智能体的Q值、策略和奖励中进行采样，来解码其对环境的内部模型。随后，我们给出了关于目标类型和数量的充分条件，在这些条件下智能体能够编码真实的转移核 $P$，这些条件涵盖了有限或连续状态空间上的随机和确定性MDP。即使当我们的假设条件不满足时，我们也通过实验实证验证了该方法的有效性。

    arXiv:2606.21173v2 Announce Type: replace-cross  Abstract: Model-based and model-free reinforcement learning are traditionally viewed as separate paradigms: instead of learning a model of the transition kernel $P$, model-free agents typically estimate value functions tied to a specific policy and reward. In this paper, we challenge this dichotomy by proving that value-based agents trained on a sufficiently rich set of reward functions, e.g. using goal-conditioned RL, implicitly encode a unique and accurate world model. To extract this model in practice, we introduce $P$-learning, an inverse analogue to $Q$-learning that samples from an agent's $Q$-values, policies and rewards to decode its internal model of the environment. We then provide sufficient conditions on the type and number of goals for which agents encode the true kernel $P$, covering both stochastic and deterministic MDPs over finite or continuous state spaces. Even when our assumptions are violated, we empirically demonstr
    
[^270]: 学习解决知识冲突：基于多智能体推理的归纳式规则学习

    Learning to Resolve Knowledge Conflicts: Inductive Rule Learning with Multi-Agent Reasoning

    [https://arxiv.org/abs/2606.20245](https://arxiv.org/abs/2606.20245)

    提出规则增强的多智能体框架MACR，通过观察者提取可复用的冲突解决规则、分析器检测冲突模式，使LLM能够从过往经验中归纳学习，从而更可靠地解决参数知识与外部信息之间的知识冲突。

    

    大型语言模型（LLMs）利用参数化知识和外部信息来回答知识密集型问题，但这些知识来源内部及相互之间的冲突可能导致不可靠的回答。现有方法大多只关注解决单个冲突，而未能从以往经验中学习可复用的解决原则，这可能在类似冲突再次出现时导致重复犯错。为了克服这些局限性，我们提出了MACR，一个规则增强的多智能体框架，它将规则学习与应用组织为一个协调一致的冲突解决流程。该框架首先采用改进的语义熵度量来准备知识输入，方式包括将模型的知识外化或从外部来源检索信息。为实现学习如何处理冲突，它引入了一个提取可复用解决规则的观察者、一个检测冲突模式的分析器，以及一个（摘要在此处截断）

    arXiv:2606.20245v2 Announce Type: replace  Abstract: Large Language Models (LLMs) leverage parametric knowledge and external information to answer knowledge-intensive questions, but conflicts within and across these knowledge sources can lead to unreliable responses. Existing methods largely focus on resolving individual conflicts without learning reusable resolution principles from previous experience, potentially leading to repeated errors when similar conflicts arise. To overcome these limitations, we introduce MACR, a rule-augmented multi-agent framework that organizes rule learning and application into a coordinated conflict-resolution process. It first employs a modified semantic entropy measure to prepare knowledge inputs, either by externalizing the model's knowledge or by retrieving information from outside sources. To enable learning how to handle conflicts, it incorporates an Observer that extracts reusable resolution rules, an Analyzer that detects conflict patterns, and a 
    
[^271]: 使用长上下文长度训练与评估扩散策略

    Training and Evaluating Diffusion Policies with Long Context Lengths

    [https://arxiv.org/abs/2606.16447](https://arxiv.org/abs/2606.16447)

    本研究首次系统性地评估了扩散策略随上下文长度从短到长扩展时的性能，发现通过适当的条件化方法（UNet+Cross-Attention），扩展上下文长度并不脆弱，能使单任务策略在许多任务上取得高成功率。

    

    模仿学习已经使机器人能够仅从RGB观测中实现高度灵巧的操作。然而，用这些方法训练的策略通常仅基于短历史观测来调节机器人动作。这类策略无法解决需要记忆的任务，并且可能陷入重复执行相同失败动作的困境。在这项工作中，我们首先在一系列具有不同局部稳定性和记忆需求的任务以及多种数据模式下，对上下文长度从短到长逐步增加时的策略性能进行了基准测试。据我们所知，这是首个在此详细程度上研究扩散策略上下文长度的研究。我们的结果挑战了先前的论断：简单地扩展上下文长度并不像文献中所宣称的那样脆弱。通过使用适当的条件化方法和去噪骨干网络（UNet+Cross-Attention），单任务策略在许多任务上取得了很高的成功率。

    arXiv:2606.16447v3 Announce Type: replace-cross  Abstract: Imitation learning has enabled highly-dexterous robotic manipulation from RGB observations. Policies trained with these methods, however, typically condition robot actions on only a short history of observations. These policies cannot solve tasks that require memory and can get stuck repeatedly executing the same failing motions. In this work, we first benchmark policy performance as context length is incrementally increased from short to long, across a spectrum of tasks with varying local stability and memory requirements, and in multiple data regimes. To our knowledge, this is the first study to investigate context length for Diffusion Policies at this level of detail. Our results challenge prior claims: naively scaling context length is not as brittle as advertised in literature. With an appropriate conditioning method and denoising backbone (UNet+Cross-Attention), single-task policies achieve high success rates on many task
    
[^272]: 人类遗传学证据与各治疗领域的药物获批相关：一项涵盖26,278个靶点-疾病对的观察性分析，包含时间验证与特征消融

    Human genetic evidence is associated with drug approval across therapeutic areas: an observational analysis of 26,278 target-disease pairs with temporal validation and feature ablation

    [https://arxiv.org/abs/2606.14823](https://arxiv.org/abs/2606.14823)

    本研究通过分析26,278个靶点-疾病对，证实人类遗传学证据与药物获批显著相关（OR≈2.8–3.5），并揭示文献挖掘证据存在时间泄漏、靶点层面非独立性会夸大各治疗领域的富集估计。

    

    遗传学证据在已获批药物靶点中显著富集：在一项基于Open Targets和ChEMBL的26,278个靶点-疾病对的观察性分析中，具有任何遗传学关联的靶点，其获批率是无遗传学关联靶点的3.25倍（OR = 3.25，95% CI 2.79-3.79，p = 1.91e-42）。在考虑共享同一基因的靶点-疾病对之间非独立性的靶点层面分析中，OR为2.79（bootstrap 95% CI 2.22-3.53）；肿瘤领域的靶点-疾病对层面OR为6.72，而在靶点层面减弱至2.71，说明非独立性会夸大特定治疗领域的估计值。该富集在2015年后的获批药物中得到复现（OR = 3.51，p = 1.72e-8）。跨六种证据类型的特征消融分析显示，仅文献挖掘一项就能解释分类器的大部分性能（AUPRC = 0.099，而使用全部特征时为0.109），这与获批后发表的文献所导致的时间泄漏一致。在排除文献证据后，其余证据类型仍保持高于基线的……

    arXiv:2606.14823v2 Announce Type: replace-cross  Abstract: Genetic evidence is enriched among approved drug targets: in an observational analysis of 26,278 target-disease pairs from Open Targets and ChEMBL, targets with any genetic association had a 3.25-fold higher approval rate than those without (OR = 3.25, 95% CI 2.79-3.79, p = 1.91e-42). A target-level analysis accounting for non-independence of pairs sharing the same gene gave OR = 2.79 (bootstrap 95% CI 2.22-3.53); the oncology pair-level OR of 6.72 attenuates to 2.71 at the target level, illustrating how non-independence inflates area-specific estimates. The enrichment replicated in post-2015 approvals (OR = 3.51, p = 1.72e-8). Feature ablation across six evidence types revealed that literature mining alone accounts for most classifier performance (AUPRC = 0.099 versus 0.109 for all features), consistent with temporal leakage from post-approval publications. Excluding literature, remaining evidence types retain above-baseline s
    
[^273]: 学习者能动性与自主性中的“同名异质与异名同质”（Jingle-Jangle）混淆问题图谱：一项大规模语义分析

    Mapping Jingle-Jangle Problems in Learner Agency and Autonomy: A Large-Scale Semantic Analysis

    [https://arxiv.org/abs/2606.10881](https://arxiv.org/abs/2606.10881)

    该研究提出语义构念映射方法，利用大语言模型嵌入技术对超过14,000篇文章中的7,849条定义和2,465个量表条目进行大规模语义分析，揭示了学习者能动性与自主性研究领域存在的同名异质与异名同质混淆问题，并识别出学习调节与控制、内在动机与内部决策、社会性与关系性行动三个语义聚类。

    

    学习者的能动性与自主性是学生发展的基石，然而二者迥异的理论起源及其在各学科中的相互交融，催生了异质且相互重叠的概念界定，引发了对潜在“同名异质与异名同质”混淆问题的担忧。为探究这些问题在广泛学术实践中的具体表现，我们提出了语义构念映射方法，这是一种将大规模语义分析与基于理论的专家解读相结合的探索性路径。基于超过14,000篇文章，我们利用基于大语言模型的嵌入技术，将7,849条学习者能动性与自主性定义以及2,465个量表条目映射到一个共享语义空间中。语义映射识别出三个聚类：学习调节与控制（C1）、内在动机与内部决策（C2），以及社会性与关系性行动（C3）。每个构念标签都涵盖了多重概念侧重点，而各构念之间的语义重叠程度亦各不相同。

    arXiv:2606.10881v3 Announce Type: replace  Abstract: Learner agency and autonomy are foundational to student development, yet their distinct theoretical origins and convergence across disciplines have generated heterogeneous and overlapping conceptualizations, raising concerns about potential jingle-jangle problems. To investigate how these problems manifest in broad scholarly practice, we introduce Semantic Construct Mapping (SCM), an exploratory approach that integrates large-scale semantic analysis with theory-informed expert interpretation. Based on over 14000 articles, we mapped 7,849 learner agency and autonomy definitions and 2,465 scale items into a shared semantic space using large language model based embeddings. Semantic mapping identified three clusters: learning regulation and control (C1), intrinsic motivation and internal decision (C2), and social and relational action (C3). Each construct label encompassed multiple conceptual emphases, while their semantic overlap varie
    
[^274]: 面向上下文LLM级联的在线潘多拉魔盒

    Online Pandora's Box for Contextual LLM Cascading

    [https://arxiv.org/abs/2606.07392](https://arxiv.org/abs/2606.07392)

    该论文提出了一种在线上下文潘多拉魔盒模型，用于LLM级联中的自适应查询和选择，通过直接建模预留索引而非完整分布，以应对输出介导的反馈结构。

    

    arXiv:2606.07392v2 公告类型：替换交叉  摘要：受大型语言模型（LLM）级联的启发，我们提出了一种在线上下文潘多拉魔盒模型，用于自适应查询和选择LLM API。在每个周期中，决策者观察一个请求上下文，并面临一个两阶段决策问题。在查询阶段，决策者依次查询API，每次查询会揭示一个生成的输出，并且决策者会产生（依赖于输出的）成本。在选择阶段，决策者选择一个生成的输出进行部署，并且只观察到所部署输出的下游奖励。这种输出介导的反馈结构不同于经典的在线上下文潘多拉魔盒模型，在后者中，打开一个盒子会直接揭示其奖励。我们不是估计每个API的完整条件输出和成本分布，而是直接建模预留索引，并为查询阶段开发一种学习方法。具体来说，我们施加一个参数化假设...

    arXiv:2606.07392v2 Announce Type: replace-cross  Abstract: Motivated by Large Language Model (LLM) cascading, we propose an online contextual Pandora's Box model for adaptively querying and selecting LLM APIs. In each period, a decision-maker observes a request context and faces a two-phase decision problem. In the query phase, the decision-maker sequentially queries APIs, where each query reveals a generated output and the decision-maker incurs an (output-dependent) cost. In the selection phase, the decision-maker selects one of the generated outputs to deploy and observes only the downstream reward of the deployed output. This output-mediated feedback structure differs from classical online contextual Pandora's Box models, in which opening a box directly reveals its reward.   Rather than estimating the full conditional output and cost distributions of each API, we directly model the reservation index and develop a learning approach for the query phase. Specifically, we impose a param
    
[^275]: 分数哈密顿量：将扩散映射到绝热输运

    The Score Hamiltonian: Mapping Diffusion to Adiabatic Transport

    [https://arxiv.org/abs/2606.05217](https://arxiv.org/abs/2606.05217)

    该论文建立了退火朗之万采样与“分数哈密顿量”薛定谔算符基态绝热输运之间的精确对应，据此提出误差由分数匹配误差除以谱隙（即数据密度庞加莱常数倒数）控制的采样误差界，并设计了最小化追踪误差的绝热朗之万退火调度。

    

    我们建立了退火朗之万采样与一类薛定谔算符基态绝热输运之间的精确对应关系，这类算符由学习到的分数的量子势构建，我们称之为分数哈密顿量。这一对应关系为具有时变势的福克-普朗克方程给出了绝热追踪界。我们引入了绝热朗之万动力学，其退火调度可最小化由此产生的上确界追踪界，并建立了与领先阶滞后相匹配的准稳态下界。随后，我们将该框架应用于基于分数的扩散模型中使用学习到的分数进行采样。对于保守的学习分数，绝热极限下的平方总变差误差由平方分数匹配误差除以分数哈密顿量谱隙所界定，该谱隙等于数据密度庞加莱常数的倒数。一族例子达到了终端重构界。

    arXiv:2606.05217v5 Announce Type: replace-cross  Abstract: We establish an exact correspondence between annealed Langevin sampling and adiabatic transport of ground states for a family of Schr\"odinger operators we call Score Hamiltonians, built from the learned score's quantum potential. This correspondence yields adiabatic tracking bounds for Fokker-Planck equations with time-varying potentials. We introduce Adiabatic Langevin dynamics with an annealing schedule that minimizes the resulting supremum tracking bound, and establish a quasi-steady lower bound matching the leading-order lag. We then apply this framework to sampling with learned scores in score-based diffusion models. For conservative learned scores, the squared total variation error in the adiabatic limit is bounded by the squared score-matching error divided by the Score Hamiltonian spectral gap, equal to the inverse Poincar\'e constant of the data density. A family of examples attains the terminal reconstruction bound u
    
[^276]: 基因组学中多尺度与多视图可视化的智能体式创作

    Agentic Authoring of Multiscale and Multiview Visualizations in Genomics

    [https://arxiv.org/abs/2606.00370](https://arxiv.org/abs/2606.00370)

    该论文提出了一个基于大语言模型智能体的可视化创作框架，通过在分解、迭代、专业化和审查四个维度上比较不同创作方案，实现了基因组学中复杂多尺度、多视图交互可视化的准确自动生成。

    

    基因组学分析通常需要高度专业化的可视化，用户必须自行定制或从头创建，然而现有工具要么定制能力有限，要么需要大量学习或编程。能够根据自然语言生成可视化的大语言模型可以降低这一门槛，但基因组学可视化将异构数据类型组合在多个相互关联的交互视图中，这使得它们难以一次性正确生成。我们研究了如何设计基于大语言模型的智能体来创作范围广泛的复杂基因组学可视化。以Gosling可视化语法作为结构化输出，我们开发了一个框架，用于比较在任务分解、迭代、专业化和审查机制上有所不同的创作方案。我们将该框架应用于六种方案，涵盖150个案例，涉及不同程度的请求模糊性和可视化复杂性，并由模拟用户支持问题澄清。

    arXiv:2606.00370v2 Announce Type: replace-cross  Abstract: Genomics analyses often require highly specialized visualizations that users must customize or author from scratch, yet available tools are either limited in customization or demand extensive learning or programming. Large language models that generate visualizations from natural language could lower this barrier, but genomics visualizations combine heterogeneous data types in multiple linked, interactive views, which makes them hard to generate correctly in a single pass. We investigate how to design LLM-based agents for authoring a broad range of complex genomics visualizations. Using the Gosling visualization grammar as structured output, we develop a framework for comparing authoring schemes that differ in decomposition, iteration, specialization, and review. We apply the framework to six schemes across 150 cases spanning varying levels of request ambiguity and visualization complexity, with a simulated user supporting clar
    
[^277]: 基于任意时点有效推断修正在线决策树的分裂选择

    Correcting Split Selection in Online Decision Trees via Anytime-Valid Inference

    [https://arxiv.org/abs/2605.31239](https://arxiv.org/abs/2605.31239)

    本文提出基于任意时点有效推断的方法来修正在线决策树的分裂选择，解决了传统霍夫丁树因使用数据依赖停止规则而导致固定样本统计保证失效、错误分裂概率可能趋近于1的问题，实现了在任意数据流（包括非平稳场景）下对错误分裂概率的有效控制。

    

    基于装袋的集成方法，尤其是自适应随机森林，是从数据流中学习时表现最强的方法之一。这些方法的共同点在于它们都依赖霍夫丁树作为基学习器——霍夫丁树通过使用集中不等式检验某个候选分裂是否显著优于其他备选方案，从而增量式地构建决策树。尽管这些方法在实证上取得了成功，但大多数现有变体缺乏有效的统计保证：它们的分析依赖于固定样本的集中界，而分裂决策却采用数据依赖的停止规则来做出，这使得上述统计保证失效，并可能使错误分裂的概率趋近于1。我们提出了一种基于任意时点有效推断的原理性替代方法。我们的方法提供：（i）在任意数据流（包括非平稳场景）下对错误分裂的任意时点有效控制；（ii）在预设条件下的有限承诺时间（摘要在此处被截断）。

    arXiv:2605.31239v2 Announce Type: replace-cross  Abstract: Bagging-based ensembles, most notably Adaptive Random Forests, are among the strongest performers for learning from data streams. A common denominator across these methods is their reliance on Hoeffding Trees as base learners, which grow decision trees incrementally by testing whether a candidate split is significantly better than its alternatives using concentration inequalities. Despite their empirical success, most existing variants lack valid statistical guarantees. Their analyses rely on fixed-sample concentration bounds, while split decisions are made using data-dependent stopping rules, which invalidates these guarantees and can drive the probability of incorrect splits to one. We introduce a principled alternative based on \emph{anytime-valid inference}. Our method provides: (i) anytime-valid control of false splits under arbitrary data streams, including non-stationary settings; (ii) finite commitment time under a pred
    
[^278]: ESPO：早停近端策略优化

    ESPO: Early-Stopping Proximal Policy Optimization

    [https://arxiv.org/abs/2605.29860](https://arxiv.org/abs/2605.29860)

    ESPO通过仅复用采样中已计算的logits实时检测推理轨迹的失败征兆并提前终止展开，将截断轨迹视为带终止惩罚的失败状态并经GAE传播，从而在不需额外奖励模型或人工标注的情况下节省计算并降低估计噪声。

    

    当推理轨迹变得无法挽回时，标准的强化学习算法仍会继续生成，直到产生序列结束（EOS）标记或达到展开上限。这会浪费计算资源，并因失败后的标记引入估计噪声。我们提出了ESPO（早停近端策略优化），它能够实时识别可能失败的轨迹并提前终止展开。在每一步生成中，ESPO仅利用采样过程中已经计算出的logits来计算替代遗憾值，当归一化并平滑处理后的偏差超过一个依赖于critic的阈值时即终止生成。被截断的轨迹被视为吸收性失败状态，在检测到的停止步骤处施加终止惩罚，并通过GAE（广义优势估计）在保留的前缀中传播，无需额外的奖励模型或人工标注。在来自两个模型系列的三个骨干模型上，在数学推理和代码生成（任务上）……

    arXiv:2605.29860v2 Announce Type: replace-cross  Abstract: When a reasoning trajectory becomes unrecoverable, standard reinforcement learning algorithms still generate until an end-of-sequence (EOS) token is generated or the rollout horizon is reached. This can waste computation and add estimation noise from post-failure tokens. We propose ESPO (Early-Stopping Proximal Policy Optimization), which identifies likely trajectory failures on-the-fly and terminates rollouts early. At each generation step, ESPO computes a surrogate regret using only the logits already computed during sampling, and terminates when the normalized, smoothed deviation exceeds a critic-dependent threshold. Truncated trajectories are treated as absorbing failure states with a terminal penalty at the detected stopping step, propagated through the retained prefix by GAE, without an additional reward model or human annotation. Across three backbones from two model series, on both mathematical reasoning and code genera
    
[^279]: 从上下文蒸馏到潜在记忆管理：选择与激活蒸馏后的记忆

    From Context Distillation to Latent Memory Management: Selecting and Activating Distilled Memories

    [https://arxiv.org/abs/2605.28889](https://arxiv.org/abs/2605.28889)

    该论文将上下文蒸馏扩展为潜在记忆管理框架，通过缓存兼容的LoRA适配器存储文档记忆，结合外部检索、内部路由与Self-Gating机制来选择并激活记忆，在多数据集上持续优于top-1检索。

    

    上下文蒸馏将文档内化到模型参数中，使得在提示中无需包含原文即可回答相关问题。先前的工作主要关注将单个文档写入记忆，而部署一组记忆则引入了两个决策：选择哪条记忆，以及是否激活它。我们将这一问题形式化为潜在记忆管理，并提出了缓存兼容的上下文蒸馏方法，该方法将文档存储为独立的LoRA适配器，这些适配器运行在来自冻结基础模型的共享查询前缀KV缓存上。在无需重新计算查询前缀的情况下，外部检索构成候选集，内部路由选择其中一个候选，而Self-Gating（自门控）机制则决定是激活该记忆还是回退到基础模型。在NarrativeQA、SQuAD和LongBench数据集上的实验表明，路由机制持续优于top-1检索，Self-Gating在支持文档特定问答的同时基本保持了与上下文无关的准确性，且相同的选择机制…

    arXiv:2605.28889v2 Announce Type: replace-cross  Abstract: Context distillation internalizes documents into model parameters so queries can be answered without prompting with the text. While prior work focuses on writing a single document into memory, deploying a collection of memories introduces two decisions: which memory to select and whether to activate it. We formulate this as latent memory management and introduce cache-compatible context distillation, which stores documents as independent LoRA adapters operating on a shared query-prefix KV cache from the frozen base model. Without recomputing the query prefix, external retrieval forms a candidate set, internal routing selects one candidate, and Self-Gating decides whether to activate it or fall back to the base model. Across NarrativeQA, SQuAD, and LongBench, routing consistently outperforms top-1 retrieval, Self-Gating largely preserves context-agnostic accuracy alongside document-specific QA, and the same selection mechanism i
    
[^280]: 类别覆盖驱动表格基础模型的低预算无标签上下文选择

    Class Coverage Drives Low-Budget Label-Free Context Selection for Tabular Foundation Models

    [https://arxiv.org/abs/2605.27254](https://arxiv.org/abs/2605.27254)

    在极低标注预算下，无标签上下文选择器优于随机选择的关键在于类别覆盖度，而基于无监督先验拟合网络潜在空间贪心 K-Center 的 LUCoS 方法在 38 个分类数据集上显著超越了其他无标签选择器。

    

    表格基础模型（Tabular Foundation Model, TFM）使用带标签的样本作为上下文来进行预测。当标注预算很小时，样本的选择会显著影响模型性能。在冷启动场景下，这一选择必须在任何标签存在之前完成，而表格实例选择通常依赖原始特征之间的距离，但由于特征类型异构、尺度混杂，这种距离度量并不可靠。我们假设，在这种极小预算下，无标签选择器之所以优于随机选择，主要是因为其选出的上下文涵盖了更多的类别。我们通过 LUCoS（Latent Unsupervised Context Selection，潜在空间无监督上下文选择）来检验这一假设，该方法在无监督先验拟合网络的潜在空间中应用贪心 K-Center 算法。我们在 TabArena 的 38 个分类数据集上，将 LUCoS 与五种无标签选择器（K-Medoids、K-Center、MaxHerding、RDSS 和 ZCore）进行比较，每种选择器分别在原始特征空间和潜在空间中应用。只有 LUCoS 显著优于（后文被截断）。

    arXiv:2605.27254v2 Announce Type: replace-cross  Abstract: A Tabular Foundation Model (TFM) uses labeled examples as context to make predictions. When the labeling budget is small, the choice of examples can strongly affect performance. In the cold-start setting this choice must be made before any label exists, and tabular instance selection usually relies on distances between raw features, which heterogeneous types and mixed scales make unreliable. We hypothesize that, at such budgets, a label-free selector beats random selection mainly because its contexts contain more of the classes. We test this hypothesis with LUCoS (Latent Unsupervised Context Selection), which applies greedy K-Center in the latent space of an unsupervised Prior-Fitted Network. We compare LUCoS with five label-free selectors (K-Medoids, K-Center, MaxHerding, RDSS and ZCore), each applied in both the original and the latent space, on the 38 classification datasets of TabArena. Only LUCoS significantly outperforms 
    
[^281]: 面向技能感知人才推荐的可解释CF-RL-TOPSIS融合模型

    An Interpretable CF-RL-TOPSIS Fusion Model for Skills-Aware Talent Recommendation

    [https://arxiv.org/abs/2605.24155](https://arxiv.org/abs/2605.24155)

    本研究提出了一种可解释的CF-RL-TOPSIS融合模型，通过整合协同过滤、强化学习和熵权TOPSIS三种方法进行技能感知的人才推荐，在两个公开ICT人才数据集上显著优于现有基准方法。

    

    有效的技能感知人才推荐必须平衡行为转换模式、轨迹敏感的适应性以及可审查的职业层级标准。然而，关于这些信号如何相互作用的公开基准证据仍然有限。本研究提出CF-RL-TOPSIS，这是一种可解释的后期融合模型，它集成了一个转换感知的协同过滤分支、一个紧凑的强化学习式职业族老虎机分支，以及一个由六个语义代理指标构建的熵权TOPSIS分支；经验证筛选的融合系数保持可审计性。该模型在两个冻结的公开ICT人才历史基准数据集JobHop和Karrierewege上进行评估，采用重复的时间顺序top-5排名和配对Wilcoxon检验。在JobHop数据集上，完整的混合模型达到NDCG@5 = 0.3040 ± 0.0073，并显著超越了repeat-last、item Markov、转换感知协同过滤、CF+TOPSIS混合模型、GRU4Rec和SAS等基线方法。

    arXiv:2605.24155v2 Announce Type: replace-cross  Abstract: Effective skills-aware talent recommendation must balance behavioral transition patterns, trajectory-sensitive adaptation, and inspectable occupation-level criteria. Evidence from public benchmarks on how these signals interact, however, remains limited. This study proposes CF-RL-TOPSIS, an interpretable late-fusion model that integrates a transition-aware collaborative branch, a compact reinforcement-style occupation-family bandit, and an entropy-weighted TOPSIS branch constructed from six semantic proxies; the validation-selected fusion coefficients remain auditable. The model is evaluated on two frozen public ICT talent-history benchmarks, JobHop and Karrierewege, using repeated chronological top-5 ranking and paired Wilcoxon tests. On JobHop the full hybrid attains NDCG@5 = 0.3040 +/- 0.0073 and significantly surpasses repeat-last, item Markov, transition-aware collaborative filtering, the CF+TOPSIS hybrid, GRU4Rec, and SAS
    
[^282]: Search-E1：自蒸馏驱动搜索增强推理的自我进化

    Search-E1: Self-Distillation Drives Self-Evolution in Search-Augmented Reasoning

    [https://arxiv.org/abs/2605.22511](https://arxiv.org/abs/2605.22511)

    Search-E1提出一个简单的自我进化框架，通过交替使用GRPO与在策略自蒸馏，将策略自身成功轨迹的搜索骨架作为特权上下文进行对齐，使搜索增强推理智能体无需外部教师即可从自身成功经验中持续自我改进。

    

    基于结果的强化学习为训练搜索增强推理智能体提供了一种简单而有效的方案。近期研究通过更强的外部教师模型、辅助的过程监督、专门的奖励塑形以及日益复杂的训练流程来寻求进一步改进。这引出了一个自然的问题：智能体能否通过从自身的成功经验中学习而持续改进？我们提出了Search-E1，一个简单的自我进化框架，它在原始GRPO与在策略自蒸馏（OPSD）之间交替进行。在每轮GRPO之后，Search-E1从策略自身生成的同类轨迹中进行挖掘，并将一条高效成功轨迹的搜索骨架——即它所发出的查询序列——作为特权上下文呈现出来。随后，通过token级别的前向KL散度目标，将标准推理上下文下的策略与该特权上下文下策略自身的分布进行对齐。通过这种方式，策略……（原文摘要在此处截断）

    arXiv:2605.22511v3 Announce Type: replace  Abstract: Outcome based reinforcement learning provides a simple and effective recipe for training search augmented reasoning agents. Recent work seeks further improvements through stronger external teachers, auxiliary process supervision, specialized reward shaping, and increasingly elaborate training pipelines. This raises a natural question: can agents continue improving by learning from their own successful experience? We present Search-E1, a simple self evolution framework that alternates vanilla GRPO with on policy self distillation (OPSD). After each GRPO round, Search-E1 mines sibling trajectories generated by the policy itself and exposes the search skeleton of an efficient successful trajectory, that is, the sequence of queries it issued, as privileged context. A token level forward KL objective then aligns the policy under its standard inference context with its own distribution under this privileged context. In this way, the policy
    
[^283]: 针对大语言模型分布外对齐失败的监测器基准测试与改进

    Benchmarking and Improving Monitors for Out-Of-Distribution Alignment Failure in LLMs

    [https://arxiv.org/abs/2605.21602](https://arxiv.org/abs/2605.21602)

    该论文提出了MOOD基准来系统评估LLM监测器检测分布外对齐失败的能力，发现防护模型难以在分布外泛化，并提出将防护模型与OOD检测器（如马氏距离）结合以改进监测效果。

    

    许多大型语言模型（LLM）的安全与对齐失败源于分布外（OOD）情况：即模型开发者未曾预见的异常提示或响应模式。我们通过引入一个名为“分布外对齐失败”（Misalignment Out Of Distribution，MOOD）的基准，系统地研究了LLM监控流水线能否检测出这些OOD对齐失败。对于在海量安全数据集上训练的现成模型而言，很难找到真正属于分布外的失败案例。为了规避这一问题，我们在MOOD中纳入了一个受限的训练集（用于训练我们自己的监测器），以及七个包含多样化对齐失败、且位于训练分布之外的测试集。利用MOOD，我们发现防护模型（安全分类器）往往无法在分布外实现泛化。为解决这一问题，我们提出将防护模型与OOD检测器相结合。我们测试了四种类型的OOD检测器，发现防护模型与马氏距离相结合……（摘要在此处截断）

    arXiv:2605.21602v3 Announce Type: replace  Abstract: Many safety and alignment failures of large language models (LLMs) occur due to out-of-distribution (OOD) situations: unusual prompt or response patterns that are unforeseen by model developers. We systematically study whether LLM monitoring pipelines can detect these OOD alignment failures by introducing a benchmark called Misalignment Out Of Distribution (MOOD). It is difficult to find failures that are truly OOD for off-the-shelf models trained on vast safety datasets. We sidestep this by including a restricted training set in MOOD that we use to train our own monitors, as well as seven test sets with diverse alignment failures that are outside the training distribution. Using MOOD, we find that guard models (safety classifiers) often fail to generalize OOD. To fix this, we propose combining guard models with OOD detectors. We test four types of OOD detectors and find that a combination of a guard model with Mahalanobis distance a
    
[^284]: SAGE：面向结构感知联想记忆的自进化智能体图记忆引擎

    SAGE: A Self-Evolving Agentic Graph-Memory Engine for Structure-Aware Associative Memory

    [https://arxiv.org/abs/2605.12061](https://arxiv.org/abs/2605.12061)

    提出SAGE自进化智能体图记忆引擎，通过记忆写入器与基于图基础模型的记忆读取器的协同，将图记忆建模为可动态演化的长期记忆基底，并在多跳问答等任务中取得最优表现。

    

    长期记忆正成为语言智能体的核心瓶颈。现有的RAG和GraphRAG系统在很大程度上将记忆图视为静态的检索中间件，这限制了它们从部分线索中恢复完整证据链、利用可复用的图结构角色，以及通过下游反馈改进记忆本身的能力。我们提出了SAGE，一个自进化智能体图记忆引擎，它将图记忆建模为动态的长期记忆基底。SAGE耦合了两个角色：一个记忆写入器，从交互历史中增量构建结构化图记忆；以及一个基于图基础模型的记忆读取器，负责执行检索并向记忆写入器提供反馈。我们提供了严格的理论分析，以支持精心设计的架构组件和整个框架的有效性。在多跳问答、开放域迁移和长期智能体记忆等任务中，SAGE取得了最佳的整体表现。

    arXiv:2605.12061v3 Announce Type: replace  Abstract: Long-term memory is becoming a central bottleneck for language agents. Existing RAG and GraphRAG systems largely treat memory graphs as static retrieval middleware, which limits their ability to recover complete evidence chains from partial cues, exploit reusable graph-structural roles, and improve the memory itself through downstream feedback. We introduce SAGE, a Self-evolving Agentic Graph-memory Engine that models graph memory as a dynamic long-term memory substrate. SAGE couples two roles: a memory writer that incrementally constructs structured graph memory from interaction histories, and a Graph Foundation Model-based memory reader to perform retrieval and provide feedback to the memory writer. We provide rigorous theoretical analyses supporting the effectiveness of carefully designed architectural components and the framework. Across multi-hop QA, open-domain transfer, and long-term agent memory, SAGE achieves the best overal
    
[^285]: 基于计划引导的选择性离策略参考调优

    Selective Off-Policy Reference Tuning with Plan Guidance

    [https://arxiv.org/abs/2605.11505](https://arxiv.org/abs/2605.11505)

    SORT通过从参考答案推导计划并加权提升计划条件下更可预测的token，将GRPO中全部采样失败的困难提示转化为结构感知的选择性学习信号，在八个推理基准上超越GRPO基线，对较弱模型的增益最大。

    

    使用可验证奖励的强化学习有助于提升推理能力，但GRPO风格的方法在所有采样轨迹都失败的困难提示上会陷入停滞。SORT为这些失败情况增加了一种修复性更新，且不改变轨迹的生成方式：它从参考答案中推导出一个计划，比较有无该计划条件下的token概率，并给那些在计划条件下变得更可预测的token赋予更高的权重。这将全错的提示转化为选择性、结构感知的学习信号，而非单一的模仿。在三个骨干模型和八个推理基准上，SORT的表现优于GRPO及引导基线方法，且在较弱的模型上增益最大。

    arXiv:2605.11505v3 Announce Type: replace  Abstract: Reinforcement learning with verifiable rewards helps reasoning, but GRPO-style methods stall on hard prompts where all sampled rollouts fail. SORT adds a repair update for those failures without changing rollout generation: it derives a plan from the reference solution, compares token probabilities with and without that plan, and gives higher weight to tokens that become more predictable under plan conditioning. This turns all-wrong prompts into selective, structure-aware learning signals instead of uniform imitation. Across three backbones and eight reasoning benchmarks, SORT improves over GRPO and guidance baselines, with largest gains on weaker models.
    
[^286]: BenchCAD：面向程序化CAD的全面工业标准基准

    BenchCAD: A Comprehensive, Industry-Standard Benchmark for Programmatic CAD

    [https://arxiv.org/abs/2605.10865](https://arxiv.org/abs/2605.10865)

    提出了BenchCAD——一个包含17,900个执行验证的CadQuery程序、覆盖106个工业零件系列的统一工业CAD推理基准，通过视觉问答、代码问答、图像到代码生成等多种任务系统评估多模态大语言模型在真实工业CAD场景中的能力。

    

    工业计算机辅助设计（CAD）代码生成要求模型能够从视觉或文本输入生成可执行的参数化程序。这项任务不仅仅是识别零件的外部形状，还涉及理解其三维结构、推断工程参数，并选择能够反映零件实际设计与制造方式的CAD操作。尽管多模态大语言模型（MLLM）在这项任务上展现出巨大潜力，但很少有研究评估这些能力能否在真实的工业CAD场景中同时成立。我们提出了BenchCAD，一个用于工业CAD推理的统一基准。BenchCAD包含17,900个经过执行验证的CadQuery程序，涵盖106个工业零件系列，包括锥齿轮、压缩弹簧、麻花钻头以及其他可复用的工程设计。它通过视觉问答、代码问答、图像到代码生成以及指令引导（等任务）来评估模型。

    arXiv:2605.10865v3 Announce Type: replace  Abstract: Industrial Computer-Aided Design (CAD) code generation requires models to produce executable parametric programs from visual or textual inputs. Beyond recognizing the outer shape of a part, this task involves understanding its 3D structure, inferring engineering parameters, and choosing CAD operations that reflect how the part would be designed and manufactured. Despite the promise of Multimodal large language models (MLLMs) for this task, they are rarely evaluated on whether these capabilities jointly hold in realistic industrial CAD settings. We present BenchCAD, a unified benchmark for industrial CAD reasoning. BenchCAD contains 17,900 execution-verified CadQuery programs across 106 industrial part families, including bevel gears, compression springs, twist drills, and other reusable engineering designs. It evaluates models through visual question answering, code question answering, image-to-code generation, and instruction-guided
    
[^287]: 指数调度在平均意义上是最优的吗？

    Are Exponential Schedules Best on Average?

    [https://arxiv.org/abs/2605.09781](https://arxiv.org/abs/2605.09781)

    该论文研究了随机停止时间下的平均损失问题，表明当确定性调度需要在所有较大的时间期限下保持较小的平均损失时，合适的指数调度在平均意义上是最优的。

    

    若干相同的处理器以选定长度的运行来处理若干问题。一次运行不间断地停留在同一个处理器上，多个处理器可以同时处理同一个问题，且只有完成的运行才能给出答案。工作会在一个随机时刻停止，此时需要对一个问题（均匀随机选取且独立于该停止时刻）给出答案。损失定义为经过的时间除以该问题最长已完成运行的长度。指数调度按顺序轮流服务问题和处理器且不产生空闲时间，其运行长度按固定比例因子增长；已知对于合适的比例因子，指数调度能够最小化最坏情况下的损失。本文研究了当停止时间在某个期限之前均匀分布时的平均损失。首先，我们省略固定时刻之前的所有内容，在该时刻每个问题都已获得答案。如果一个确定性调度需要在所有较大的时间期限下保持较小的平均损失，那么一个合适的指数调度是……

    arXiv:2605.09781v3 Announce Type: replace-cross  Abstract: Several identical processors work on several problems in runs of chosen lengths. A run stays on one processor without interruption, several processors may work on the same problem at the same time, and only completed runs give answers. The work is stopped at a random time, and an answer to one problem, chosen uniformly and independently of this time, is needed. The loss is the elapsed time divided by the length of the longest completed run for this problem. Exponential schedules serve problems and processors in turn without idle time, with run lengths growing by a constant factor; for a suitable factor they are known to minimise the worst-case loss. We study the average loss when the stopping time is uniform up to a horizon. First we leave out everything before a fixed time at which every problem has an answer. If one deterministic schedule has to keep the average small at all large horizons, a suitable exponential schedule is 
    
[^288]: 重新审视熵正则化Actor-Critic中的混合策略

    Revisiting Mixture Policies in Entropy-Regularized Actor-Critic

    [https://arxiv.org/abs/2605.09157](https://arxiv.org/abs/2605.09157)

    本文提出边缘化重新参数化（MRP）估计器来解决混合策略缺乏低方差重新参数化技巧的问题，使熵正则化Actor-Critic算法中的混合策略显著优于基于似然比的方法，从而证明了混合策略在连续动作强化学习中的实用价值。

    

    在连续动作强化学习中，混合策略在理论上比单峰策略具有更大的灵活性，但这种复杂性带来的实际收益仍然难以捉摸。混合策略明显缺席于大多数最先进的算法，这引发了一个根本性问题：额外的表示开销究竟是否有用？我们证明了增强的灵活性在理论上可以提升解的质量和熵鲁棒性。然而，像SAC这样的标准算法并未利用这些优势。一个核心问题在于混合分布缺乏低方差的重新参数化技巧，而这是高斯策略所享有的便利。为此，我们提出了一种边缘化重新参数化（MRP）估计器，并在简化的老虎机设置中证明了它比标准的似然比（LR）方法具有更低的方差。我们的实验表明，MRP混合策略在Gym MuJoCo环境中显著优于其LR对应方法。

    arXiv:2605.09157v2 Announce Type: replace-cross  Abstract: Mixture policies theoretically offer greater flexibility than unimodal policies in continuous action reinforcement learning, but the practical benefits of this complexity remain elusive. Mixture policies are notably absent from most state-of-the-art algorithms, raising a fundamental question: is the added representational overhead useful? We show that increased flexibility can theoretically enhance solution quality and entropy robustness. Yet standard algorithms like SAC do not leverage these advantages. A core issue is the lack of a low-variance reparameterization trick for mixtures, a luxury Gaussian policies enjoy. We propose a marginalized reparameterization (MRP) estimator to address this, proving it offers lower variance than the standard likelihood-ratio (LR) approach in a simplified bandit setting. Our experiments show that MRP mixture policies significantly outperform their LR counterparts in Gym MuJoCo, and that acros
    
[^289]: 连续POMDP规划中蒙特卡洛树搜索的有限时间分析

    Finite-Time Analysis of MCTS in Continuous POMDP Planning

    [https://arxiv.org/abs/2605.07703](https://arxiv.org/abs/2605.07703)

    本文提出Voro-POMCPOW算法与统一分析框架，首次为具有连续状态与观测空间的有限时域POMDP中的MCTS规划建立了有限时间性能保证。

    

    蒙特卡洛树搜索（MCTS）在连续部分可观测马尔可夫决策过程（POMDP）中已取得显著的实证成功，但相对于原始连续问题的形式化有限时间保证仍然是一个悬而未决的挑战。本文针对具有连续状态空间与观测空间、有限动作集的有限时域POMDP，通过一个涵盖状态轨迹与信念轨迹两类求解器的统一分析框架来填补这一空白。我们首先提出Voro-POMCPOW——一种状态轨迹MCTS算法，其集成了在每个信念-动作分支上针对连续观测空间的自适应Voronoi渐进扩展、一种消除加权粒子更新中观测路由偏差的两阶段采样机制，以及与深度相关的多项式UCB探索。我们建立了一个四项Q函数误差分解，将采样噪声、观测量化、粒子漂移与子节点……（原文在此处截断）分离开来。

    arXiv:2605.07703v2 Announce Type: replace  Abstract: Monte Carlo Tree Search (MCTS) has achieved strong empirical success in continuous Partially Observable Markov Decision Processes (POMDPs), yet formal finite-time guarantees relative to the original continuous problem remain an open challenge. In this paper, we address this gap for finite-horizon POMDPs with continuous state and observation spaces and finite action sets through a unified analytical framework spanning both state-trajectory and belief-trajectory solvers. We first introduce Voro-POMCPOW, a state-trajectory MCTS algorithm integrating adaptive Voronoi progressive widening over the continuous observation space at each belief-action branch, a two-phase sampling scheme that eliminates observation-routing bias in weighted particle updates, and depth-dependent polynomial UCB exploration. We establish a four-term $Q$-function error decomposition that isolates sampling noise, observation quantization, particle drift, and child-s
    
[^290]: Anon：将自适应性外推超越SGD与Adam

    Anon: Extrapolating Adaptivity Beyond SGD and Adam

    [https://arxiv.org/abs/2605.02317](https://arxiv.org/abs/2605.02317)

    该论文提出Anon优化器，突破了SGD与Adam之间0到1的插值限制，首次实现在整个实数范围内连续外推自适应参数（如CNN需要负自适应性、Transformer需要γ≥1），并通过增量延迟更新机制保证超界情形下的稳定收敛。

    

    诸如Adam的自适应优化器与SGD等非自适应方法在不同架构上表现出不同的泛化能力。先前的可调优化器试图通过在SGD和Adam之间严格插值来弥合这一差距，实际上将自适应性限制在了0到1的界限之内。然而，这种受限的插值从根本上是不充分的：我们揭示了最优的自适应性往往需要外推，例如经典CNN需要负的自适应性，而Transformer需要至少为1的自适应性（γ ≥ 1）。对自适应性进行外推在理论上违反了严格的非递减预条件子假设，常常导致现有方法发散。为了突破这一障碍，我们提出了Anon，一种在整个实数范围内实现完全连续自适应性外推的优化器。为了保证在这些超界情形下的可证明稳定性，我们引入了增量延迟更新机制……

    arXiv:2605.02317v3 Announce Type: replace  Abstract: Adaptive optimizers such as Adam and non-adaptive methods like SGD exhibit distinct generalization capabilities across different architectures. Prior tunable optimizers attempt to bridge this gap by strictly interpolating between SGD and Adam, effectively confining adaptivity within the 0-to-1 bound. However, this restricted interpolation is fundamentally insufficient: we reveal that optimal adaptivity often requires extrapolation, such as negative adaptivity for classical CNNs and adaptivity of at least one ($\gamma \geq 1$) for Transformers. Extrapolating adaptivity theoretically violates the strict non-decreasing pre-conditioner assumption, often leading to divergence in existing methods. To break this barrier, we propose Anon, an optimizer that achieves fully continuous adaptivity extrapolation across the entire real-number spectrum. To guarantee provable stability in these out-of-bound regimes, we introduce Incremental Delay Upd
    
[^291]: 内存使用量持续增长直至结束的同质作业的启动时间

    Starting Times for Identical Jobs Whose Memory Use Grows Until They End

    [https://arxiv.org/abs/2605.00528](https://arxiv.org/abs/2605.00528)

    该论文研究了内存占用随执行单调增长直至结束的同质作业调度问题，提出了按到达顺序、以前一作业名义时间加固定间隔启动作业的规则，并给出了在内存约束下对所有到达序列都可行的最短间隔的计算方法。

    

    某些计算作业在运行期间会保留所占用的内存，并且可能在每一步都获取更多内存。一个例子是使用外部工具并将其状态保持到结束的语言模型任务。我们研究在一台内存至少能容纳其中一个此类作业的机器上，应该何时启动这些作业。所有作业需要相同的步数，从不被中断，并且具有相同的已知内存占用模式。内存在作业结束前从不减少，并且在最后一步为正值。作业在步骤的开始时刻到达。我们研究的规则按到达顺序依次处理作业。作业的名义启动时间是其到达时间；如果作业需等待，则名义时间为前一个作业的名义时间加上一个固定间隔。作业在这个名义时间启动，并向下取整为完整的步骤。我们展示了如何计算一个最短间隔，使得无论作业如何到达，内存使用都能保持在限制之内，并采用该间隔。对于任何其他遵守到达时间和内存约束的调度方案，即便是以完全信息制定的方案……（摘要在此处被截断）

    arXiv:2605.00528v3 Announce Type: replace-cross  Abstract: Some computing jobs keep their memory while they run and may acquire more with every step. One example is a language-model task that uses outside tools and keeps its state until the end. We ask when to start such jobs on a machine whose memory can hold at least one of them. All jobs take the same number of steps, are never interrupted and have the same known memory pattern. It never decreases before the end and is positive in the last step. Jobs arrive at the beginnings of steps. The rule that we study takes them in order of arrival. The nominal time of a job is its arrival or, if later, the nominal time of the previous job plus a fixed distance. The job starts at this time, rounded down to a whole step. We show how to compute the shortest distance that keeps the memory in use within the limit for all arrivals, and we use this distance. Consider any other plan that respects the arrivals and the memory, even one made with full k
    
[^292]: DeepTutor：迈向智能体化的个性化辅导

    DeepTutor: Towards Agentic Personalized Tutoring

    [https://arxiv.org/abs/2604.26962](https://arxiv.org/abs/2604.26962)

    DeepTutor 是一个开源个性化辅导系统，其核心创新是以单一智能体循环驱动的小型共享引擎，构建了辅导与练习基于学习者自身材料和历史的闭环互动，并支持可查看修正的学习者档案和可自由替换的知识库检索引擎。

    

    持续性的个性化辅导是最有效的教育形式之一，但很少有人能够获得。DeepTutor 是开源社区为扩大这种教育机会所做的努力，它提供了一个任何人都可以运行、检查、修改和扩展的学习工作空间。其核心理念是一个闭环，即辅导与练习相互促进，两者都根植于学习者自己的材料和学习历史。这个闭环运行在一个小型共享引擎之上。工作空间将每个科目的数据相互隔离。所有学习功能都建立在同一个智能体循环之上，这反映了我们的观点：专门的教育功能依赖于强大的通用智能体能力。知识库与智能体解耦，学习者可以选择适合自己材料的检索引擎。不断演进的学习者档案以可读文件的形式保存，学习者可以查看并修正。在这个引擎之上，运行着辅导与问题求解、练习与掌握路径、阅读等功能。

    arXiv:2604.26962v4 Announce Type: replace-cross  Abstract: Sustained, individual tutoring is among the most effective forms of education, and few people have access to it. DeepTutor is an open-source community's effort to widen that access, through a learning workspace that anyone can run, inspect, modify and extend. Its central idea is a closed loop in which tutoring and practice inform each other, both grounded in the learner's own materials and history. The loop runs on a small shared engine. Workspaces keep the data of each subject apart. A single agent loop underlies the learning features, reflecting our view that specialized educational functions depend on strong general agent capability. Knowledge bases are decoupled from the agent, so learners can choose the retrieval engine that suits their material. An evolving learner profile is kept as readable files that learners can check and correct. On this engine sit tutoring and problem solving, practice and mastery paths, reading, no
    
[^293]: 奖励科学过程：面向智能体数据分析的过程级奖励建模

    Rewarding the Scientific Process: Process-Level Reward Modeling for Agentic Data Analysis

    [https://arxiv.org/abs/2604.24198](https://arxiv.org/abs/2604.24198)

    该论文提出DataPRM，一种环境感知的生成式过程奖励模型，能够作为主动验证器自主与环境交互以探测中间执行状态、发现数据分析智能体的静默错误，并通过反思感知的三元奖励机制避免错误惩罚合理的探索性行为。

    

    过程奖励模型（PRMs）在数学等静态领域中增强大语言模型（LLMs）推理能力方面取得了显著成功。然而，它们在动态数据分析任务中的潜力仍未得到充分探索。在本工作中，我们首先进行了一项实证研究，揭示了通用领域的PRM难以有效监督数据分析智能体。具体而言，它们无法检测“静默错误”——即不触发解释器异常却产生错误结果的逻辑缺陷——并且会错误地惩罚探索性行为，将必要的试错探索误判为执行失败。为弥合这一差距，我们提出了DataPRM，一种新颖的环境感知生成式过程奖励模型，它能够：(1) 作为主动验证器，自主与环境交互以探测中间执行状态并发现静默错误；(2) 采用反思感知的三元奖励机制……

    arXiv:2604.24198v3 Announce Type: replace-cross  Abstract: Process Reward Models (PRMs) have achieved remarkable success in augmenting the reasoning capabilities of Large Language Models (LLMs) within static domains such as mathematics. However, their potential in dynamic data analysis tasks remains underexplored. In this work, we first present an empirical study revealing that general-domain PRMs struggle to supervise data analysis agents. Specifically, they fail to detect silent errors, logical flaws that yield incorrect results without triggering interpreter exceptions, and erroneously penalize exploratory actions, mistaking necessary trial-and-error exploration for grounding failures. To bridge this gap, we introduce DataPRM, a novel environment-aware generative process reward model that (1) can serve as an active verifier, autonomously interacting with the environment to probe intermediate execution states and uncover silent errors, and (2) employs a reflection-aware ternary rewar
    
[^294]: IG-Search：用于搜索增强推理的步骤级信息增益奖励

    IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning

    [https://arxiv.org/abs/2604.15148](https://arxiv.org/abs/2604.15148)

    该论文提出 IG-Search 强化学习框架，通过基于信息增益的步骤级奖励来衡量每次搜索查询的有效性，并借助逐 token 优势调制实现细粒度的步骤级信用分配，从而改进搜索增强推理。

    

    强化学习已成为训练大型语言模型执行搜索增强推理的有效范式。然而，现有方法依赖于轨迹级奖励，无法在 rollout 组内区分精确的搜索查询与模糊或冗余的搜索查询，并且当所有采样轨迹都失败时，梯度信号会坍缩到接近零。在本文中，我们提出了 IG-Search，这是一个引入基于信息增益的步骤级奖励的强化学习框架。对于每个搜索步骤，信息增益衡量检索到的文档相对于随机文档的反事实基线，能在多大程度上提高模型对标准答案的置信度，从而反映底层搜索查询的有效性。该信号通过 GRPO 中逐 token 的优势调制反馈到相应的搜索查询 token 上，实现了 rollout 内细粒度的步骤级信用分配。

    arXiv:2604.15148v2 Announce Type: replace  Abstract: Reinforcement learning has emerged as an effective paradigm for training large language models to perform search-augmented reasoning. However, existing approaches rely on trajectory-level rewards that cannot distinguish precise search queries from vague or redundant ones within a rollout group, and collapse to a near-zero gradient signal whenever every sampled trajectory fails. In this paper, we propose IG-Search, a reinforcement learning framework that introduces a step-level reward based on Information Gain (IG). For each search step, IG measures how much the retrieved documents improve the model's confidence in the gold answer relative to a counterfactual baseline of random documents, thereby reflecting the effectiveness of the underlying search query. This signal is fed back to the corresponding search-query tokens via per-token advantage modulation in GRPO, enabling fine-grained, step-level credit assignment within a rollout. Un
    
[^295]: 通过单人试验、移除试验与半队试验界定冗余团队中的Shapley份额

    Bounding Shapley Shares in Redundant Teams by Solo, Removal and Half-Team Trials

    [https://arxiv.org/abs/2604.14386](https://arxiv.org/abs/2604.14386)

    本文针对以覆盖物品总权重为价值的冗余团队，证明仅凭成员的单人成就、移除损失以及（三人及以上团队）加入随机半队的平均增益这三次“试验”，即可把其Shapley贡献锁定在一个长度不足原区间三分之一的更窄区间内。

    

    移除一名成员后团队价值可能保持不变，因为其余成员覆盖了同样的物品。我们研究其价值等于“至少被一名成员覆盖的物品”总权重的团队：每位成员覆盖一个固定的有限物品集合，且所有权重均为正。成员的贡献以Shapley值来度量，即每件物品的权重在覆盖它的成员之间平均分配。仅凭团队规模（两人及以上）、成员单独行动所能取得的成就，以及该成员离开时团队损失的价值，我们便能确定必然包含该成员贡献的最小区间。对于三人及以上的团队，我们进一步引入该成员加入由其他成员组成的随机一半团队时的平均增益：所有所选规模的子组被抽取的概率相等；若其他成员人数为奇数，则最接近一半的两种规模各以等概率出现。新的区间包含于原区间之内，且长度不足原区间的三分之一，除非原区间退化为一个点。该区间的下端是最小的……

    arXiv:2604.14386v2 Announce Type: replace-cross  Abstract: Removing a member can leave the value of a team unchanged because others cover the same items. We study teams whose value is the total weight of the items that at least one member covers. Each member covers a fixed finite set of items, and all weights are positive. Credit is measured by the Shapley value, which divides the weight of each item equally among the members who cover it. From the size of a team of two or more, what a member achieves alone and what the team loses when this member leaves, we determine the smallest interval that must contain the member's credit. For teams of three or more we add the average gain when the member joins a random half of the others. All groups of the chosen size are equally likely, and so are the two sizes closest to half if the number of others is odd. The new interval lies inside the first and is less than one third as long, unless the first is a single point. Its lower end is the smalles
    
[^296]: 语言模型中数字的心理物理学：尺度、分布与边界

    Psychophysics of Number in Language Models: Scale, Spread and Boundaries

    [https://arxiv.org/abs/2603.20642](https://arxiv.org/abs/2603.20642)

    该预注册研究以心理物理学框架系统考察17个语言模型隐藏状态中数字表征的尺度、分布与边界，发现其中11个模型在早期层的数字后词元位置呈现数字间距随数值增大而收缩的现象，但未达到预注册的15个模型这一一般性结论门槛。

    

    心理物理学对系统所表示的任何量都会提出三个基本问题：它处于什么尺度上？其分布（离散程度）如何随大小变化？是否存在类别发生转变的断点？我们对来自四个系列的17个基础语言模型读取数字1至999（其中六个模型为1至557）时的隐藏状态提出这些问题。我们研究的是内部表征，而非模型的判断。该研究在另外三个模型上的先导实验之后进行了预注册，其主要测试旨在将数字的大小与其数位分离。尺度方面：在允许独立考虑数位与位值之后，17个模型中有11个在数字之后词元位置的早期层中表现出数字间距离随数值增大而收缩的现象。这低于我们预注册时设定的15个模型这一一般性结论门槛，因此我们不作出一般性断言。在Pythia系列之外，这一比例为11个中的9个，属于计划之外的分化。后续的模拟表明，仅由数位构成的编码也可能产生同样的结果……（原文摘要在此处截断）

    arXiv:2603.20642v2 Announce Type: replace-cross  Abstract: Psychophysics asks three basic questions about any quantity a system represents. What scale is it on? How does its spread change with size? Are there breaks where a category changes? We ask these questions of the hidden states of 17 base language models from four families as they read the numbers 1 to 999 (1 to 557 in six). We study internal representations, not judgements. The study was preregistered after pilot work on three other models, and its main test was designed to separate a number's size from its digits. Scale. In 11 of 17 models, distances between numbers shrink as the numbers grow, after allowing for separate digits and place value, at the token after the number in early layers. This is fewer than the 15 we had registered as the bar for a general claim, so we make none. Outside the Pythia family it was 9 of 11, an unplanned split. Later simulations show that codes made only of digits can give the same result if the
    
[^297]: 面向新闻推荐的用户兴趣分阶段演化建模

    Modeling Stage-wise Evolution of User Interests for News Recommendation

    [https://arxiv.org/abs/2603.10471](https://arxiv.org/abs/2603.10471)

    该论文提出一个统一框架，从全局和局部两个时间视角分别建模用户的长期偏好与短期兴趣的分阶段演化，以更好地捕捉动态变化的用户行为，从而提升个性化新闻推荐效果。

    

    个性化新闻推荐具有高度的时间敏感性，因为用户兴趣往往受新兴事件、热门话题以及不断变化的现实情境所驱动。这些动态特性使得模型不仅需要刻画反映稳定阅读习惯和高阶协同模式的长期偏好，还需要捕捉随时间快速变化的、依赖情境的短期兴趣。然而，大多数现有方法依赖于单一的静态交互图，难以在用户行为不断演变的过程中同时捕捉长期偏好模式和短期兴趣变化。为了应对这一挑战，我们提出了一个从全局和局部时间视角学习用户偏好的统一框架：全局偏好建模组件从整体交互图中捕捉长期协同信号，而局部偏好建模组件则将历史交互划分为不同的阶段……

    arXiv:2603.10471v2 Announce Type: replace-cross  Abstract: Personalized news recommendation is highly time-sensitive, as user interests are often driven by emerging events, trending topics, and shifting real-world contexts. These dynamics make it essential to model not only users' long-term preferences, which reflect stable reading habits and high-order collaborative patterns, but also their short-term, context-dependent interests that change rapidly over time. However, most existing approaches rely on a single static interaction graph, which struggles to capture both long-term preference patterns and short-term interest changes as user behavior evolves. To address this challenge, we propose a unified framework that learns user preferences from both global and local temporal perspectives. A global preference modeling component captures long-term collaborative signals from the overall interaction graph, while a local preference modeling component partitions historical interactions into 
    
[^298]: 通过解耦信息瓶颈缓解多语言LLM-as-a-Judge中的翻译腔偏差

    Mitigating Translationese Bias in Multilingual LLM-as-a-Judge via Disentangled Information Bottleneck

    [https://arxiv.org/abs/2603.10351](https://arxiv.org/abs/2603.10351)

    本文提出DIBJudge微调框架，通过解耦信息瓶颈方法（变分信息压缩与交叉协方差惩罚）分离伪相关偏差因素，有效缓解多语言LLM评估中系统性偏好机器翻译文本的翻译腔偏差。

    

    大语言模型（LLMs）已成为多语言评估的标准，然而它们表现出严重的系统性翻译腔偏差。本文将翻译腔偏差定义为LLM系统性地偏好机器翻译文本而非人工撰写的参考文本，尤其是在低资源语言中。我们将这种偏差归因于以下两个方面的伪相关：（i）与英语的潜在流形对齐，以及（ii）跨语言可预测性。为了缓解这种偏差，我们提出了DIBJudge，一个鲁棒的微调框架，它通过变分信息压缩学习一个最小充分、对判断至关重要的表示，同时将伪相关因素显式隔离到专用的偏差分支中。此外，我们引入了交叉协方差惩罚项，显式抑制鲁棒表示与偏差表示之间的统计依赖性，从而促进有效的解耦。在多语言评估上的广泛实验验证了该方法的有效性。

    arXiv:2603.10351v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) have become a standard for multilingual evaluation, yet they exhibit a severe systematic translationese bias. In this paper, translationese bias is characterized as LLMs systematically favoring machine-translated text over human-authored references, particularly in low-resource languages. We attribute this bias to spurious correlations with (i) latent manifold alignment with English and (ii) cross-lingual predictability. To mitigate this bias, we propose DIBJudge, a robust fine-tuning framework that learns a minimally sufficient, judgment-critical representation via variational information compression, while explicitly isolating spurious factors into the dedicated bias branch. Furthermore, we incorporate a cross-covariance penalty that explicitly suppresses statistical dependence between robust and bias representations, thereby encouraging effective disentanglement. Extensive evaluations on multilin
    
[^299]: LithographyAgent：面向光刻发现的多样性感知神经符号搜索智能体及湿实验验证

    LithographyAgent: Diversity-Aware Neuro-Symbolic Search Agent for Lithography Discovery with Wet-lab Validation

    [https://arxiv.org/abs/2603.03686](https://arxiv.org/abs/2603.03686)

    该论文提出LithographyAgent——一个融合大语言模型引导拓扑生成、确定性体积分数优化与多样性感知策略的神经符号搜索系统，并通过前瞻性湿实验验证，从118个候选配方中由专家选出的15个配方中有12个成功实现图案化显影。

    

    设计光刻显影剂配方是一个成本高昂的科学搜索问题，涉及离散的溶剂种类选择、连续的混合比例以及不完整的物理化学评估手段。我们提出了LithographyAgent——一个多样性感知的神经符号搜索系统，它集成了大语言模型引导的拓扑结构生成、确定性的体积分数优化、工程投影与投影后审计，以及局部-全局多样化策略。在一项前瞻性湿实验研究中，领域专家从系统生成的118个候选配方中依次选取了15个配方进行制备和测试，且未对配方进行任何人工修改。其中12个配方成功实现了图案化显影，包括两个经CD-SEM定量表征的配方，而三个高评分配方则失败了。在这一选定组合中，显影结果与代理评分呈负相关（Spearman ρ = -0.560，p = 0.033），其中包括一对化学上……（原文摘要在此处截断）

    arXiv:2603.03686v4 Announce Type: replace  Abstract: Designing lithography developer formulations is a costly scientific search problem involving discrete solvent identities, continuous mixture ratios, and incomplete physicochemical evaluators. We present LithographyAgent, a diversity-aware neuro-symbolic search system that integrates LLM-guided topology generation, deterministic volume-fraction optimization, engineering projection and post-projection auditing, and local-global diversification. In a prospective wet-lab study, we fabricated and tested 15 formulations sequentially selected by domain experts from 118 system-generated candidates without manual recipe modification. Twelve achieved patterned development, including two quantitatively characterized by CD-SEM, while three high-scoring formulations failed. Within this selected panel, development outcomes exhibit a negative correlation with proxy scores (Spearman's $\rho = -0.560$, $p = 0.033$), including a pair of chemically dis
    
[^300]: AgentNoiseBench：噪声条件下工具使用型大语言模型智能体鲁棒性评估基准

    AgentNoiseBench: Benchmarking Robustness of Tool-Using LLM Agents Under Noisy Condition

    [https://arxiv.org/abs/2602.11348](https://arxiv.org/abs/2602.11348)

    该论文提出AgentNoiseBench，通过自动化流水线将用户噪声与工具噪声两类可控噪声注入现有智能体基准，系统评估工具使用型LLM智能体在噪声环境下的鲁棒性。

    

    大语言模型的最新进展使得基于LLM的智能体在多种基准测试上取得了出色的表现。然而，它们在真实世界部署中的表现往往与基准测试环境下的表现存在差距，尤其是在复杂且不完美的环境中。这种差距很大程度上源于当前主流的训练与评估范式通常建立在理想化假设之上，忽视了真实交互中固有的随机性与噪声。为弥合这一差距，我们提出了AgentNoiseBench，一个用于系统评估智能体模型在噪声环境下鲁棒性的框架。我们首先对真实场景中的偏差与不确定性进行了深入分析，并将环境噪声划分为两大主要类型：用户噪声与工具噪声。基于这一分析，我们开发了一套自动化流水线，能够将可控噪声注入现有的以智能体为中心的基准测试中。

    arXiv:2602.11348v3 Announce Type: replace  Abstract: Recent advances in large language models have enabled LLM-based agents to achieve strong performance on a variety of benchmarks. However, their performance in real-world deployments often that observed on benchmark settings, especially in complex and imperfect environments. This discrepancy largely arises because prevailing training and evaluation paradigms are typically built on idealized assumptions, overlooking the inherent stochasticity and noise present in real-world interactions. To bridge this gap, we introduce AgentNoiseBench, a framework for systematically evaluating the robustness of agentic models under noisy environments. We first conduct an in-depth analysis of biases and uncertainties in real-world scenarios and categorize environmental noise into two primary types: user-noise and tool-noise. Building on this analysis, we develop an automated pipeline that injects controllable noise into existing agent-centric benchmark
    
[^301]: 利用用户日志改进大语言模型系统

    Improve Large Language Model Systems with User Logs

    [https://arxiv.org/abs/2602.06470](https://arxiv.org/abs/2602.06470)

    提出了UNO统一框架，通过将非结构化、嘈杂的用户日志提炼为有用信号并解决离策略优化问题，实现大语言模型系统在真实部署环境中的持续改进。

    

    长期以来，扩大训练数据规模和模型参数规模一直推动着大语言模型（LLM）的进步，但这一范式日益受到高质量数据稀缺以及计算成本上升带来的边际收益递减的制约。因此，近期的研究越来越多地聚焦于从真实部署环境中进行持续学习，其中用户交互日志为模型提供了真实人类反馈和过程知识的丰富来源。然而，从用户日志中学习极具挑战性，因为日志具有非结构化和嘈杂的特性。原生LLM往往难以从嘈杂的用户行为中区分出有用的反馈信号，而用户日志收集与模型优化之间的差异（例如离策略优化问题）进一步加剧了这一难题。为此，我们提出了UNO（User log-driveN Optimization，用户日志驱动优化），这是一个利用用户日志改进大语言模型系统（LLMsys）的统一框架。UNO首先将日志提炼为半结构化……

    arXiv:2602.06470v4 Announce Type: replace-cross  Abstract: Scaling training data and model parameters has long driven progress in large language models (LLMs), but this paradigm is increasingly constrained by the scarcity of high-quality data and diminishing returns from rising computational costs. As a result, recent work increasingly focuses on continual learning from real-world deployment, where user interaction logs provide a rich source of authentic human feedback and procedural knowledge. However, learning from user logs is challenging due to their unstructured and noisy nature. Vanilla LLMs often struggle to distinguish useful feedback signals from noisy user behavior, and the disparity between user log collection and model optimization (e.g., the off-policy optimization problem) further strengthens the problem. To this end, we propose UNO (User log-driveN Optimization), a unified framework for improving LLM systems (LLMsys) with user logs. UNO first distills logs into semi-stru
    
[^302]: Kimi K2.5：视觉智能体智能

    Kimi K2.5: Visual Agentic Intelligence

    [https://arxiv.org/abs/2602.02276](https://arxiv.org/abs/2602.02276)

    Kimi K2.5 通过文本-视觉联合预训练、零视觉 SFT 和联合强化学习实现两种模态的相互增强，并引入 Agent Swarm 并行智能体编排框架（较单智能体延迟降低至多 4.5 倍），在编程、视觉、推理和智能体任务上达到最先进水平。

    

    我们推出了 Kimi K2.5，一个旨在推进通用智能体智能的开源多模态智能体模型。K2.5 强调文本与视觉的联合优化，使两种模态相互增强，这包括一系列技术，如文本-视觉联合预训练、零视觉监督微调（zero-vision SFT）以及文本-视觉联合强化学习。在此多模态基础之上，K2.5 引入了 Agent Swarm（智能体集群），这是一个自主导向的并行智能体编排框架，能够动态地将复杂任务分解为异构子问题并并发执行。大量评估表明，Kimi K2.5 在包括编程、视觉、推理和智能体任务在内的多个领域均取得了最先进的结果。与单智能体基线相比，Agent Swarm 还可将延迟降低至多 4.5 倍。我们发布了经过后训练的 Kimi K2.5 模型检查点，以促进智能体智能的未来研究与实际应用。

    arXiv:2602.02276v3 Announce Type: replace-cross  Abstract: We introduce Kimi K2.5, an open-source multimodal agentic model designed to advance general agentic intelligence. K2.5 emphasizes the joint optimization of text and vision so that two modalities enhance each other. This includes a series of techniques such as joint text-vision pre-training, zero-vision SFT, and joint text-vision reinforcement learning. Building on this multimodal foundation, K2.5 introduces Agent Swarm, a self-directed parallel agent orchestration framework that dynamically decomposes complex tasks into heterogeneous sub-problems and executes them concurrently. Extensive evaluations show that Kimi K2.5 achieves state-of-the-art results across various domains including coding, vision, reasoning, and agentic tasks. Agent Swarm also reduces latency by up to $4.5\times$ over single-agent baselines. We release the post-trained Kimi K2.5 model checkpoint to facilitate future research and real-world applications of ag
    
[^303]: 使用深度学习在NASA自主模块化传感器上实现实时野火定位

    Real-Time Wildfire Localization on the NASA Autonomous Modular Sensor using Deep Learning

    [https://arxiv.org/abs/2601.14475](https://arxiv.org/abs/2601.14475)

    该论文发布了一个基于NASA自主模块化传感器12通道中高空航拍影像的人工标注野火数据集，并利用深度学习模型实现野火实时定位与火线周界的自动确定。

    

    高空、多光谱、航空影像稀缺且获取成本高昂，但对于算法进步以及将机器学习模型应用于野火检测等高影响问题而言却是必不可少的。我们引入了一个来自NASA自主模块化传感器（AMS）的人工标注数据集，该数据集采用12通道、中高空（3-50公里）航空野火图像，与当前美国野火任务中使用的图像类似。我们的数据集结合了来自12个不同通道的光谱数据，包括红外（IR）、短波红外（SWIR）和热红外。我们从20次野火任务中获取影像，并随机采样小图像块，生成了超过4000张具有高变异性的图像，其中包括烟雾/云层遮挡、容易混淆的误报以及夜间影像。我们展示了深度学习模型的结果，用于自动化原本需要大量人力的火线周界确定过程。我们训练了两个深度神经网络……

    arXiv:2601.14475v2 Announce Type: replace-cross  Abstract: High-altitude, multi-spectral, aerial imagery is scarce and expensive to acquire, yet it is necessary for algorithmic advances and application of machine learning models to high-impact problems such as wildfire detection. We introduce a human-annotated dataset from the NASA Autonomous Modular Sensor (AMS) using 12-channel, medium to high altitude (3 - 50 km) aerial wildfire images similar to those used in current US wildfire missions. Our dataset combines spectral data from 12 different channels, including infrared (IR), short-wave IR (SWIR), and thermal. We take imagery from 20 wildfire missions and randomly sample small patches to generate over 4000 images with high variability, including occlusions by smoke/clouds, easily-confused false positives, and nighttime imagery.   We demonstrate results from a deep-learning model to automate the human-intensive process of fire perimeter determination. We train two deep neural network
    
[^304]: LLM-I2I：基于大语言模型的离线数据增强方法用于物品到物品检索

    LLM-I2I: Offline Data Augmentation with Large Language Models for Item-to-Item Retrieval

    [https://arxiv.org/abs/2512.21595](https://arxiv.org/abs/2512.21595)

    LLM-I2I提出了一种面向部署的离线数据增强框架，通过LLM生成器合成候选交互并用LLM判别器过滤不可靠样本，从而增强I2I检索对长尾物品的召回能力，且完全无需在线LLM推理。

    

    物品到物品（I2I）检索方法因其高效性和低服务延迟而被广泛应用于工业推荐系统中，然而稀疏的观测交互往往限制了其检索低频（长尾）物品的能力。我们提出了LLM-I2I，一个面向部署的离线数据增强框架，它利用大语言模型且不引入在线LLM推理。该框架首先用一个长尾感知的目标对LLM生成器进行微调，以合成候选交互，然后采用单独训练的LLM判别器来过滤不可靠的候选。保留下来的交互被用于重新训练现有的I2I模型，并物化为标准的倒排索引以供在线检索使用。我们在三个Amazon评论类别以及一个包含2.09亿用户、6800万物品和100亿交互的工业数据集上评估了LLM-I2I，采用BM25、BPR、YouTubeDNN和Swing作为代表性骨干模型。LLM-I2I显著提升了……

    arXiv:2512.21595v2 Announce Type: replace-cross  Abstract: Item-to-item (I2I) retrieval methods are widely used in industrial recommender systems because of their efficiency and low serving latency, yet sparse observed interactions often limit their ability to retrieve underrepresented items. We present \textbf{LLM-I2I}, a deployment-oriented offline data-augmentation framework that uses LLMs without introducing online LLM inference. It first fine-tunes an LLM generator with a long-tail-aware objective to synthesize candidate interactions and then employs a separately trained LLM discriminator to filter unreliable candidates. The retained interactions are used to retrain existing I2I models and materialize standard inverted indices for online retrieval. We evaluate LLM-I2I on three Amazon Review categories and an industrial dataset containing 209 million users, 68 million items, and 10 billion interactions, using BM25, BPR, YouTubeDNN, and Swing as representative backbones. LLM-I2I imp
    
[^305]: REAP：基于显式原子先验的高效免训练化学推理

    REAP: Towards Effective Training-Free Chemical Reasoning with Explicit Atomic Priors

    [https://arxiv.org/abs/2512.19240](https://arxiv.org/abs/2512.19240)

    REAP是一个免训练框架，通过外部原子级知识库为大语言模型提供显式化学先验，实现动态、可解释的化学推理，同时不损害模型的通用能力。

    

    大语言模型（LLM）展现出强大的通用推理能力，但由于缺乏精确化学推理所需的显式先验知识，在分子科学领域表现不佳。现有解决方案将先验知识注入模型参数中，但这种静态耦合方式阻碍了知识的快速更新，且往往会损害模型的通用能力。为解决这一问题，我们提出了REAP——一个免训练框架，它为LLM配备外部知识库，使其能够基于检索到的化学先验进行动态推理。REAP实现了一个结构化推理流程：从我们构建的原子级知识库中自主选择相关先验、检索类比示例，并综合这些信息以引导LLM的决策。该架构在保持LLM固有通用智能的同时，确保了可解释性与适应性。实验表明，REAP优于当前的推理方法。

    arXiv:2512.19240v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) exhibit strong general reasoning but struggle in molecular science due to the lack of explicit priors required for precise chemical reasoning. Current solutions inject priors into parameters, but this static coupling hinders rapid knowledge updates and often compromises the model's general capabilities. To address this, we introduce \textbf{REAP}, a training-free framework that equips LLMs with an external knowledge base, enabling them to reason over retrieved chemical priors dynamically. REAP implements a structured reasoning pipeline that autonomously selects relevant priors from our constructed atom-level knowledge base, retrieves analogue exemplars, and synthesizes these information to guide the LLM's decision-making. This architecture ensures interpretability and adaptability while preserving the LLM's intrinsic general intelligence. Experiments show that REAP outperforms current reasoning meth
    
[^306]: Rectified SpaAttn：重新审视注意力稀疏性以实现高效视频生成

    Rectified SpaAttn: Revisiting Attention Sparsity for Efficient Video Generation

    [https://arxiv.org/abs/2511.19835](https://arxiv.org/abs/2511.19835)

    提出Rectified SpaAttn方法，通过隐式全注意力参考校正稀疏注意力分配中的系统性偏差，在高稀疏度下仍能保持视频生成质量并大幅降低计算成本。

    

    扩散Transformer在视频生成领域占据主导地位，但注意力计算的二次方复杂度引入了显著的延迟。注意力稀疏化通过保留与关键token的交互来降低计算成本。然而，现有方法在高稀疏度下往往会出现性能下降。本文重新审视了注意力稀疏性，并从理论上证明现有的稀疏范式会在注意力分配中引入系统性偏差：(1) 对关键token的过度关注放大了它们的注意力权重；(2) 对非关键token的完全忽略导致了相关注意力权重的丢失。为解决这些问题，我们提出Rectified SpaAttn，通过隐式全注意力参考来校正稀疏注意力分配，从而增强稀疏注意力图与全注意力图之间的对齐。具体而言，我们通过池化隐式捕捉关键与非关键token的全注意力分布……

    arXiv:2511.19835v2 Announce Type: replace-cross  Abstract: Diffusion Transformers dominate video generation, but the quadratic complexity of attention computation introduces substantial latency. Attention sparsity reduces computational costs by preserving interactions with critical tokens. Existing methods often suffer performance degradation at high sparsity. In this paper, we revisit attention sparsity and theoretically show that existing sparsity paradigms induce systematic biases in attention allocation: (1) excessive focus on critical tokens amplifies their attention weights; (2) complete neglect of non-critical tokens causes the loss of relevant attention weights. To address these issues, we propose Rectified SpaAttn, which rectifies sparse attention allocation with implicit full attention reference, thereby enhancing the alignment between sparse and full attention maps. Specifically, we implicitly capture the full-attention distribution of critical and non-critical tokens by poo
    
[^307]: 用于光谱反卷积成像的层次化空间-频率聚合

    Hierarchical Spatial-Frequency Aggregation for Spectral Deconvolution Imaging

    [https://arxiv.org/abs/2511.06751](https://arxiv.org/abs/2511.06751)

    该论文提出层次化空间-光谱聚合展开框架（HSFAUF），通过将子问题投影到频域把非线性过程转化为线性映射，解决了光谱反卷积成像中因场景依赖算子导致的重建难题。

    

    计算光谱成像（CSI）通过光学与算法的协同设计实现了实时高光谱成像，但典型的CSI方法存在体积庞大和保真度受限的问题。因此，近年来提出了基于PSF工程的光谱反卷积成像（SDI）方法，以实现高保真、紧凑的CSI设计。然而，SDI的复合卷积-积分运算使正规方程系数矩阵依赖于场景，这阻碍了成像先验的高效利用，并给精确重建带来了挑战。为解决SDI中固有的数据相关算子问题，我们提出了一种层次化空间-光谱聚合展开框架（HSFAUF）。通过分解子问题并将其投影到频域，HSFAUF将非线性过程转化为线性映射，从而实现高效求解。此外，为了整合空间-光谱……

    arXiv:2511.06751v2 Announce Type: replace-cross  Abstract: Computational spectral imaging (CSI) achieves real-time hyperspectral imaging through co-designed optics and algorithms, but typical CSI methods suffer from a bulky footprint and limited fidelity. Therefore, Spectral Deconvolution imaging (SDI) methods based on PSF engineering have been proposed to achieve high-fidelity compact CSI design recently. However, the composite convolution-integration operations of SDI render the normal-equation coefficient matrix scene-dependent, which hampers the efficient exploitation of imaging priors and poses challenges for accurate reconstruction. To tackle the inherent data-dependent operators in SDI, we introduce a Hierarchical Spatial-Spectral Aggregation Unfolding Framework (HSFAUF). By decomposing subproblems and projecting them into the frequency domain, HSFAUF transforms nonlinear processes into linear mappings, thereby enabling efficient solutions. Furthermore, to integrate spatial-spec
    
[^308]: MNO：面向三维计算流体动力学的多尺度神经算子

    MNO: Multiscale Neural Operator for 3D Computational Fluid Dynamics

    [https://arxiv.org/abs/2510.16071](https://arxiv.org/abs/2510.16071)

    提出多尺度神经算子MNO，通过全局、局部和逐点三个尺度的注意力模块显式分解信息，在高达30万点的三维非结构化点云流体动力学任务中以更高的计算效率实现优于现有方法的精度。

    

    神经算子已成为求解偏微分方程（PDE）的一种强大的数据驱动范式，但其精度和可扩展性仍然受限，尤其是在流体流动表现出丰富多尺度结构的不规则域上。在这项工作中，我们提出了多尺度神经算子（MNO），这是一种面向三维非结构化点云计算流体动力学（CFD）的新架构。MNO 显式地在三个尺度上分解信息：用于捕捉长程依赖的全局降维注意力模块、用于邻域级交互的局部图注意力模块，以及用于细粒度细节的微型逐点注意力模块。这种设计在保持计算高效的同时保留了多尺度归纳偏置。我们在多样化的基准测试上评估了 MNO，涵盖稳态和非稳态流动场景，点数高达30万。在所有任务中，MNO 始终优于现有最先进方法。

    arXiv:2510.16071v3 Announce Type: replace-cross  Abstract: Neural operators have emerged as a powerful data-driven paradigm for solving partial differential equations (PDEs), while their accuracy and scalability are still limited, particularly on irregular domains where fluid flows exhibit rich multiscale structures. In this work, we introduce the Multiscale Neural Operator (MNO), a new architecture for computational fluid dynamics (CFD) on 3D unstructured point clouds. MNO explicitly decomposes information across three scales: a global dimension-shrinkage attention module for long-range dependencies, a local graph attention module for neighborhood-level interactions, and a micro point-wise attention module for fine-grained details. This design preserves multiscale inductive biases while remaining computationally efficient. We evaluate MNO on diverse benchmarks, covering steady-state and unsteady flow scenarios with up to 300k points. Across all tasks, MNO consistently outperforms stat
    
[^309]: 无变分自编码器的潜在扩散模型

    Latent Diffusion Model without Variational Autoencoder

    [https://arxiv.org/abs/2510.15301](https://arxiv.org/abs/2510.15301)

    提出了一种无需变分自编码器的潜在扩散模型SVG，利用冻结的DINO自监督特征构建具有清晰语义判别性的潜在空间，从而提升训练效率、推理速度和对视觉任务的迁移能力。

    

    近年来，基于扩散的视觉生成研究在很大程度上依赖于结合变分自编码器（VAE）的潜在扩散模型。尽管这种方法能够实现高保真合成，但VAE+扩散范式存在训练效率有限、推理速度慢以及对更广泛视觉任务迁移能力差等问题。这些问题的根源在于VAE潜在空间的一个关键局限：缺乏清晰的语义分离和强大的判别结构。我们的分析证实，这些特性不仅对感知和理解任务至关重要，对潜在扩散模型的稳定高效训练也同样关键。基于这一见解，我们提出了SVG，一种无需变分自编码器的新型潜在扩散模型，它利用自监督表示来进行视觉生成。SVG通过利用冻结的DINO特征构建了具有清晰语义判别性的特征空间，同时采用轻量级的……（摘要原文在此处截断）

    arXiv:2510.15301v5 Announce Type: replace-cross  Abstract: Recent progress in diffusion-based visual generation has largely relied on latent diffusion models with variational autoencoders (VAEs). While effective for high-fidelity synthesis, this VAE+diffusion paradigm suffers from limited training efficiency, slow inference, and poor transferability to broader vision tasks. These issues stem from a key limitation of VAE latent spaces: the lack of clear semantic separation and strong discriminative structure. Our analysis confirms that these properties are crucial not only for perception and understanding tasks, but also for the stable and efficient training of latent diffusion models. Motivated by this insight, we introduce SVG, a novel latent diffusion model without variational autoencoders, which leverages self-supervised representations for visual generation. SVG constructs a feature space with clear semantic discriminability by leveraging frozen DINO features, while a lightweight r
    
[^310]: 对比式弱到强泛化

    Contrastive Weak-to-strong Generalization

    [https://arxiv.org/abs/2510.07884](https://arxiv.org/abs/2510.07884)

    本文发现隐式奖励与对比解码在结构上等价，并提出ConG框架，利用对齐前后弱模型之间的对比解码来生成更高质量的训练样本，从而提升弱到强泛化的可靠性、去噪能力和鲁棒性。

    

    弱到强泛化为扩展大语言模型（LLM）提供了一个有前景的范式，其做法是在由对齐后的较弱模型生成的样本上训练更强的模型，而无需人类反馈或显式的奖励建模。然而，弱模型输出中存在的噪声和偏差阻碍了该方法的鲁棒性和泛化能力，限制了其实际适用性。为应对这一挑战，我们利用隐式奖励——即通过对数似然比来近似显式奖励——并揭示其与对比解码（CD）之间的结构等价性，后者是一种已被证明能减少LLM生成中噪声的解码策略。基于这一联系，我们提出了对比式弱到强泛化（ConG）框架，该框架在对齐前后的弱模型之间采用对比解码，以生成更高质量的样本。这一方法实现了更可靠的能力迁移、去噪以及更强的鲁棒性，适……（原文截断）

    arXiv:2510.07884v4 Announce Type: replace-cross  Abstract: Weak-to-strong generalization provides a promising paradigm for scaling large language models (LLMs) by training stronger models on samples from aligned weaker ones, without requiring human feedback or explicit reward modeling. However, its robustness and generalization are hindered by the noise and biases in weak-model outputs, which limit its applicability in practice. To address this challenge, we leverage implicit rewards, which approximate explicit rewards through log-likelihood ratios, and reveal their structural equivalence with Contrastive Decoding (CD), a decoding strategy shown to reduce noise in LLM generation. Building on this connection, we propose Contrastive Weak-to-Strong Generalization (ConG), a framework that employs contrastive decoding between pre- and post-alignment weak models to generate higher-quality samples. This approach enables more reliable capability transfer, denoising, and improved robustness, su
    
[^311]: UniShield：用于统一伪造图像检测与定位的自适应多智能体框架

    UniShield: An Adaptive Multi-Agent Framework for Unified Forgery Image Detection and Localization

    [https://arxiv.org/abs/2510.03161](https://arxiv.org/abs/2510.03161)

    UniShield提出了一种自适应多智能体框架，创新性地结合感知智能体与检测智能体，实现对图像篡改、文档篡改、DeepFake和AI生成图像等多种领域的统一伪造检测与定位。

    

    随着图像生成技术的快速发展，合成图像变得越来越逼真，带来了重大的社会风险，例如虚假信息和欺诈。因此，伪造图像检测与定位（FIDL）成为维护信息完整性和社会安全的关键。尽管现有的特定领域检测方法表现优异，但其实际应用仍然受限，主要原因是它们的专业领域狭窄、跨领域泛化能力差，以及缺乏一个集成的自适应框架。为了解决这些问题，我们提出了UniShield，一个新颖的基于多智能体的统一系统，能够检测和定位跨多个领域的图像伪造，包括图像篡改、文档篡改、DeepFake和AI生成图像。UniShield创新性地将感知智能体与检测智能体相集成。感知智能体智能地分析输入图像的特征（摘要在此处截断）。

    arXiv:2510.03161v3 Announce Type: replace-cross  Abstract: With the rapid advancements in image generation, synthetic images have become increasingly realistic, posing significant societal risks, such as misinformation and fraud. Forgery Image Detection and Localization (FIDL) thus emerges as essential for maintaining information integrity and societal security. Despite impressive performances by existing domain-specific detection methods, their practical applicability remains limited, primarily due to their narrow specialization, poor cross-domain generalization, and the absence of an integrated adaptive framework. To address these issues, we propose UniShield, the novel multi-agent-based unified system capable of detecting and localizing image forgeries across diverse domains, including image manipulation, document manipulation, DeepFake, and AI-generated images. UniShield innovatively integrates a perception agent with a detection agent. The perception agent intelligently analyzes i
    
[^312]: SeMoBridge：一种用于CLIP模态内对齐的语义模态桥梁

    SeMoBridge: A Semantic Modality Bridge for Intra-Modal Alignment in CLIP

    [https://arxiv.org/abs/2509.26036](https://arxiv.org/abs/2509.26036)

    提出SeMoBridge，一种轻量级的语义模态桥梁方法，通过将图像嵌入映射到文本模态来解决CLIP的模态内不对齐问题，从而提升少样本分类性能。

    

    尽管对比语言-图像预训练（CLIP）通过对齐图像和文本嵌入在零样本任务中表现出色，但其在少样本分类中的性能受到一个关键限制的阻碍：模态内不对齐。这个问题由持续存在的模态间隙和CLIP仅专注于模态间对比的训练目标所导致，使得嵌入空间未经校准，直接的图像与图像比较变得不可靠。现有方法试图通过优化相似度logits或计算昂贵的逐样本优化来解决这一问题。为了克服这些挑战，我们提出了SeMoBridge，一种轻量且高效的方法，直接解决模态内不对齐问题。我们的方法通过CLIP的文本投影将图像嵌入映射到文本模态，使用我们称之为“语义模态桥梁”的结构。SeMoBridge具有闭式解形式，并且可以选择性地通过结合图像与文本对齐的多模态监督进行训练。

    arXiv:2509.26036v4 Announce Type: replace-cross  Abstract: While Contrastive Language-Image Pretraining (CLIP) excels at zero-shot tasks by aligning image and text embeddings, its performance in few-shot classification is hindered by a critical limitation: intra-modal misalignment. This issue, caused by a persistent modality gap and CLIP's exclusively inter-modal training objective, leaves the embedding spaces uncalibrated, making direct image-to-image comparisons unreliable. Existing methods attempt to address this by refining similarity logits or by computationally expensive per-sample optimization. To overcome these challenges, we introduce SeMoBridge, a lightweight and efficient approach that directly addresses the misalignment. Our method maps image embeddings toward the text modality through CLIP's text projection, using what we call a Semantic Modality Bridge. SeMoBridge is closed-form and can optionally be trained through multi-modal supervision, combining image and text-alignm
    
[^313]: SLA：通过可微调的稀疏-线性注意力超越扩散Transformer中的稀疏性

    SLA: Beyond Sparsity in Diffusion Transformers via Fine-Tunable Sparse-Linear Attention

    [https://arxiv.org/abs/2509.24006](https://arxiv.org/abs/2509.24006)

    提出SLA，一种可训练的稀疏-线性注意力方法，通过将注意力权重分为关键、边缘和可忽略三类并分别施加O(N²)、O(N)计算和跳过处理，融合到单个GPU内核中，从而加速扩散Transformer模型。

    

    在扩散Transformer（DiT）模型中，尤其是视频生成任务上，注意力延迟因序列长度过长和二次复杂度而成为主要瓶颈。我们发现注意力权重可以分离为两部分：一小部分具有高秩的大权重，以及其余具有极低秩的权重。这自然提示我们对第一部分应用稀疏加速，对第二部分应用低秩加速。基于这一发现，我们提出了SLA（稀疏-线性注意力），这是一种可训练的注意力方法，融合了稀疏注意力与线性注意力来加速扩散模型。SLA将注意力权重划分为关键、边缘和可忽略三类，对关键权重应用O(N²)注意力计算，对边缘权重应用O(N)注意力计算，并跳过可忽略的权重。SLA将这些计算融合到单个GPU内核中，同时支持前向和反向传播。仅需少量微调……

    arXiv:2509.24006v3 Announce Type: replace-cross  Abstract: In Diffusion Transformer (DiT) models, particularly for video generation, attention latency is a major bottleneck due to the long sequence length and the quadratic complexity. We find that attention weights can be separated into two parts: a small fraction of large weights with high rank and the remaining weights with very low rank. This naturally suggests applying sparse acceleration to the first part and low-rank acceleration to the second. Based on this finding, we propose SLA (Sparse-Linear Attention), a trainable attention method that fuses sparse and linear attention to accelerate diffusion models. SLA classifies attention weights into critical, marginal, and negligible categories, applying O(N^2) attention to critical weights, O(N) attention to marginal weights, and skipping negligible ones. SLA combines these computations into a single GPU kernel and supports both forward and backward passes. With only a few fine-tuning
    
[^314]: OPERA：一种强化学习增强的面向推理多跳检索的编排式规划器-执行器架构

    OPERA: A Reinforcement Learning--Enhanced Orchestrated Planner-Executor Architecture for Reasoning-Oriented Multi-Hop Retrieval

    [https://arxiv.org/abs/2508.16438](https://arxiv.org/abs/2508.16438)

    提出OPERA架构，通过强化学习增强的规划器-执行器编排机制实现检索与推理的深度耦合，有效解决面向推理的多跳检索中规划失效、检索欠佳和过滤不足三大难题。

    

    大型语言模型（LLM）和密集检索器的最新进展推动了检索增强生成（RAG）领域的显著进步。然而，现有方法在面向复杂推理的多跳检索任务中面临重大挑战：1）面向推理的规划能力不足：先前的方法难以针对复杂查询生成稳健的多步规划，因为基于规则的分解器在超出模板的问题上表现不佳。2）推理驱动的检索欠佳：相关方法采用的查询改写手段有限，导致迭代检索循环往往无法定位到黄金文档。3）推理引导的过滤不充分：主流方法缺乏细粒度的推理来有效地从噪声结果中过滤出显著信息，阻碍了检索知识的利用。从根本上说，这些局限性都源于当前RAG中检索与推理之间的弱耦合。

    arXiv:2508.16438v5 Announce Type: replace-cross  Abstract: Recent advances in large language models (LLMs) and dense retrievers have driven significant progress in retrieval-augmented generation (RAG). However, existing approaches face significant challenges in complex reasoning-oriented multi-hop retrieval tasks: 1) Ineffective reasoning-oriented planning: Prior methods struggle to generate robust multi-step plans for complex queries, as rule-based decomposers perform poorly on out-of-template questions. 2) Suboptimal reasoning-driven retrieval: Related methods employ limited query reformulation, leading to iterative retrieval loops that often fail to locate golden documents. 3) Insufficient reasoning-guided filtering: Prevailing methods lack the fine-grained reasoning to effectively filter salient information from noisy results, hindering utilization of retrieved knowledge. Fundamentally, these limitations all stem from the weak coupling between retrieval and reasoning in current RAG
    
[^315]: ROVER：基于视觉语言模型的视频递归推理框架，用于具身任务

    ROVER: Recursive Reasoning Over Videos with Vision-Language Models for Embodied Tasks

    [https://arxiv.org/abs/2508.01943](https://arxiv.org/abs/2508.01943)

    ROVER通过将长时程视频轨迹递归分解为较短的子任务片段，使视觉语言模型能够在不丢失全局上下文的情况下对具身任务视频进行更聚焦、更准确的时序局部推理。

    

    视觉语言模型（VLMs）在多样的图像理解任务中已展现出令人印象深刻的能力，但在需要对视频中较长的相机帧序列进行推理的场景中仍然表现不佳。这限制了它们在具身场景中的应用，因为具身任务需要在任务尝试的每一时刻对来自连续视觉输入流的长帧序列进行推理。为了解决这一局限，我们提出了ROVER（Reasoning Over VidEo Recursively，即视频递归推理），这是一个使模型能够将长时程视频轨迹递归地分解为对应轨迹内较短子任务的片段的框架。通过这种方式，ROVER能够在时间上局部化的帧序列上进行更聚焦、更准确的推理，同时不丢失全局上下文。我们使用上下文学习方法实现了ROVER，并在多样的OpenX Embodiment视频以及一个源自RoboCasa的新数据集上对其进行了评估，该数据集由……（原文摘要在此处被截断）

    arXiv:2508.01943v3 Announce Type: replace-cross  Abstract: Vision-language models (VLMs) have exhibited impressive capabilities across diverse image understanding tasks, but still struggle in settings that require reasoning over extended sequences of camera frames from a video. This limits their utility in embodied settings, which require reasoning over long frame sequences from a continuous stream of visual input at each moment of a task attempt. To address this limitation, we propose ROVER (Reasoning Over VidEo Recursively), a framework that enables the model to recursively decompose long-horizon video trajectories into segments corresponding to shorter subtasks within the trajectory. In doing so, ROVER facilitates more focused and accurate reasoning over temporally localized frame sequences without losing global context. We evaluate ROVER, implemented using an in-context learning approach, on diverse OpenX Embodiment videos and on a new dataset derived from RoboCasa that consists of
    
[^316]: 基于推理增强多模态大语言模型的多功能病理学智能副驾驶

    A Versatile Pathology Co-pilot via Reasoning Enhanced Multimodal Large Language Model

    [https://arxiv.org/abs/2507.17303](https://arxiv.org/abs/2507.17303)

    提出了SmartPath-R1——一种通过渐进式SFT与GRPO推理增强强化学习（无需昂贵的思维链标注）并采用尺度特定LoRA专家的多模态大语言模型，能够以强大的病理推理能力统一处理ROI级和WSI级病理任务。

    

    病理学是现代医学的基石。多模态大语言模型（MLLM）有望成为支持病理医生并优化诊断工作流程的交互式助手。然而，当前的病理学MLLM推理能力受限，其主要原因是思维链标注成本高昂。此外，大多数现有病理学MLLM主要在ROI级别的视觉问答（VQA）任务上进行训练和评估，而常规分类、检测、分割以及全切片图像（WSI）任务在很大程度上未得到检验和优化。我们提出了SmartPath-R1，这是一种多功能MLLM，能够凭借强大的病理推理能力同时处理ROI级和WSI级任务。其两阶段框架结合了渐进式监督微调（SFT）与基于GRPO的推理增强强化微调（RFT），通过六个互补的奖励机制，在无需思维链监督的情况下激发出结构化推理。两个面向特定尺度的LoRA专家实现了对ROI图像块和多尺度WSI视野的多尺度、多任务分析。我们整理了约293万条指令数据……

    arXiv:2507.17303v3 Announce Type: replace-cross  Abstract: Pathology is the cornerstone of modern medicine. MLLMs hold promise for interactive assistants supporting pathologists and enhancing diagnostic workflows. However, current pathology MLLMs show constrained reasoning capabilities, mainly due to expensive chain-of-thought annotations. Moreover, most existing pathology MLLMs are trained and evaluated mainly on ROI-level VQA, leaving routine classification, detection, segmentation, and WSI tasks largely unexamined and under-optimized. We present SmartPath-R1, a versatile MLLM addressing both ROI- and WSI-level tasks with robust pathology reasoning. Its two-stage framework combines progressive SFT and reasoning-enhanced RFT via GRPO with six complementary rewards, eliciting structured ...... reasoning without chain-of-thought supervision. Two scale-specific LoRA experts enable multiscale, multitask analysis of ROI patches and multi-scale WSI fields. We curate ~2.93 million instructio
    
[^317]: 生成式AI时代下的群组推荐系统再思考：从一次性推荐到对话式群组决策支持

    Rethinking Group Recommender Systems in the Era of Generative AI: From One-Shot Recommendations to Conversational Group Decision Support

    [https://arxiv.org/abs/2507.00535](https://arxiv.org/abs/2507.00535)

    本文指出现有群组推荐系统的一次性推荐模式可能偏离用户的真实需求与期望，并提出将群组决策研究的洞见与生成式AI的最新进展相结合，把群组推荐从一次性推荐转变为对话式的群组决策支持。

    

    早在二十五年前，关于如何设计面向用户群组而非个体用户的推荐系统，一些早期构想便已出现。自那时起，研究者们提出了大量算法方法来获取个体偏好、聚合这些偏好并生成群组推荐。然而，尽管研究成果颇丰，现实中真正投入使用的群组推荐系统却相对罕见。这一现象促使我们反思学术研究中的一些假设，特别是关于群组成员之间沟通如何展开、以及由推荐支持的决策应当如何做出的假设。在这篇文章中，我们认为其中一些假设及相应的系统设计可能并未完全符合用户的实际需求或期望。因此，我们提出了一个前瞻性视角，探讨如何将群组决策研究的洞见与生成式AI的最新进展（包括系统层面的……）相结合。

    arXiv:2507.00535v3 Announce Type: replace-cross  Abstract: More than twenty-five years ago, early ideas emerged on how to design systems that provide recommendations to groups of users rather than individuals. Since then, a wide range of algorithmic approaches has been proposed to elicit individual preferences, aggregate them, and generate group recommendations. However, despite this substantial body of work, relatively few examples of real-world group recommender systems are in use. This observation invites reflection on the assumptions of the academic research, particularly regarding how inter-group communication unfolds and how recommendation-supported decisions should be made. In this essay, we suggest that some of these assumptions and corresponding system designs may not fully align with users' needs or expectations. We therefore outline a forward-looking perspective that explores how insights from group-decision making research and recent advances in Generative AI, including sys
    
[^318]: 面向细节丰富且时间一致视频超分辨率的一步扩散模型

    One-Step Diffusion for Detail-Rich and Temporally Consistent Video Super-Resolution

    [https://arxiv.org/abs/2506.15591](https://arxiv.org/abs/2506.15591)

    提出双LoRA学习范式（DLoRAL），结合跨帧检索模块训练基于SD的一步扩散模型，在真实世界视频超分辨率中同时实现丰富细节与时间一致性。

    

    在真实世界视频超分辨率（Real-VSR）中，如何在再现丰富空间细节的同时保持时间一致性是一个具有挑战性的问题，尤其是当我们利用稳定扩散（Stable Diffusion, SD）等预训练生成模型来合成逼真细节时更是如此。现有的基于SD的Real-VSR方法往往为了时间连贯性而牺牲空间细节，导致视觉质量欠佳。我们认为关键在于如何从低质量（LQ）输入视频中有效提取对退化具有鲁棒性的时间一致性先验，并在保持所提取一致性先验的同时增强视频细节。为实现这一目标，我们提出了一种双LoRA学习范式来训练一个有效的基于SD的一步扩散模型，同时实现逼真的帧细节和时间一致性。具体而言，我们引入了一个跨帧检索（CFR）模块来聚合跨帧的互补信息……

    arXiv:2506.15591v4 Announce Type: replace-cross  Abstract: It is a challenging problem to reproduce rich spatial details while maintaining temporal consistency in real-world video super-resolution (Real-VSR), especially when we leverage pre-trained generative models such as stable diffusion (SD) for realistic details synthesis. Existing SD-based Real-VSR methods often compromise spatial details for temporal coherence, resulting in suboptimal visual quality. We argue that the key lies in how to effectively extract the degradation-robust temporal consistency priors from the low-quality (LQ) input video and enhance the video details while maintaining the extracted consistency priors. To achieve this, we propose a Dual LoRA Learning (DLoRAL) paradigm to train an effective SD-based one-step diffusion model, achieving realistic frame details and temporal consistency simultaneously. Specifically, we introduce a Cross-Frame Retrieval (CFR) module to aggregate complementary information across f
    
[^319]: 基于深度学习的乳腺X线摄影乳腺癌检测：泰国人群的多中心验证研究

    Deep Learning-Based Breast Cancer Detection in Mammography: A Multi-Center Validation Study in Thai Population

    [https://arxiv.org/abs/2506.03177](https://arxiv.org/abs/2506.03177)

    本研究开发了一种基于改进EfficientNetV2-S架构与增强注意力机制的深度学习系统，用于乳腺X线摄影乳腺癌检测，并通过泰国人群的多中心数据集验证了其检测性能与跨医院泛化能力。

    

    本研究提出了一种用于乳腺X线摄影乳腺癌检测的深度学习系统，该系统采用改进的EfficientNetV2-S架构并增强了注意力机制。模型在泰国一家大型医疗中心的乳腺X线片上进行训练，并在三个不同的数据集上进行了验证：域内测试集（9,421例）、活检确诊集（883例）以及从两个不同医院网络收集的域外泛化集（761例）。该模型在域内数据集中检测放射科医生评估的可疑病灶时AUROC为0.89，在活检确诊癌症中为0.96，在域外数据集中为0.94；这些数值反映了三种不同的研究终点和病例构成，而非性能的递进提升。系统的病灶定位能力通过病灶定位分数（LLF）和非病灶定位分数（NLF）进行评估，在识别可疑病灶方面表现出稳健的性能。

    arXiv:2506.03177v3 Announce Type: replace-cross  Abstract: This study presents a deep learning system for breast cancer detection in mammography, developed using a modified EfficientNetV2-S architecture with enhanced attention mechanisms. The model was trained on mammograms from a major Thai medical center and validated on three distinct datasets: an in-domain test set (9,421 cases), a biopsy-confirmed set (883 cases), and an out-of-domain generalizability set (761 cases) collected from two different hospital networks. The model achieved AUROCs of 0.89 for detecting radiologist-assessed suspicious findings in the in-domain set, 0.96 for biopsy-confirmed cancer, and 0.94 for the out-of-domain set; these reflect three different endpoints and case mixes rather than a performance progression. The system's lesion localization capability, evaluated using the Lesion Localization Fraction (LLF) and Non-Lesion Localization Fraction (NLF), demonstrated robust performance in identifying suspiciou
    
[^320]: 约束切片 Wasserstein 嵌入

    Constrained Sliced Wasserstein Embedding

    [https://arxiv.org/abs/2506.02203](https://arxiv.org/abs/2506.02203)

    本文提出一种约束学习方法来优化切片 Wasserstein 距离的切片方向，通过对逐切片传输代价施加约束并采用基于梯度的原始-对偶训练，获得更具信息量的切片方向，从而减少所需切片数量并降低计算复杂度。

    

    切片 Wasserstein（SW）距离通过将高维概率测度投影到多个一维概率分布上，提供了一种高效比较高维概率测度的方法。然而，寻找具有信息量的切片方向一直具有挑战性，通常需要大量切片才能达到理想的性能，从而增加了计算复杂度。我们引入了一种约束学习方法来优化 SW 距离的切片方向。具体而言，我们对与提升至原空间的一维传输方案相对应的逐切片传输代价施加约束，以确保切片方向具有意义。通过利用这些传输方案的连续松弛，我们实现了一种基于梯度的原始-对偶方法，用于训练切片器参数以及模型的其他参数。我们展示了这种约束切片方法如何应用于对高维嵌入进行池化……

    arXiv:2506.02203v2 Announce Type: replace-cross  Abstract: Sliced Wasserstein (SW) distances offer an efficient method for comparing high-dimensional probability measures by projecting them onto multiple 1-dimensional probability distributions. However, identifying informative slicing directions has proven challenging, often requiring a large number of slices to achieve desirable performance, thereby increasing computational complexity. We introduce a constrained learning approach to optimize the slicing directions for SW distances. Specifically, we constrain the slice-wise transport costs corresponding to the lifted 1-dimensional transport plans in the original space, ensuring meaningful slicing directions. By leveraging continuous relaxations of these transport plans, we enable a gradient-based primal-dual approach to train the slicer parameters, alongside the remaining model parameters. We demonstrate how this constrained slicing approach can be applied to pool high-dimensional embe
    
[^321]: 通过检索增强大语言模型中的原子事实核查提升医疗问答的可靠性与可解释性

    Improving Reliability and Explainability of Medical Question Answering through Atomic Fact Checking in Retrieval-Augmented LLMs

    [https://arxiv.org/abs/2505.24830](https://arxiv.org/abs/2505.24830)

    该论文提出一种原子事实核查框架，将检索增强大语言模型生成的医疗问答答案分解为原子事实并逐一对照权威医学指南知识库验证，从而精确识别并纠正错误陈述，显著提升答案的可靠性与可解释性。

    

    背景：大语言模型（LLM）具备广泛的医学知识，但容易产生幻觉，且事实层面的可解释性较低，这限制了其在临床中的实际应用和监管合规性。现有方法（如检索增强生成）通过将答案锚定于源文档在一定程度上缓解了这些问题，但这些问题依然存在。目标：我们提出了一种原子事实核查框架，旨在提升大语言模型在医疗长篇问答中的可靠性与可解释性。该方法将生成的答案分解为离散的原子事实，并逐一对照权威医学指南知识库进行验证，从而能够精确识别并纠正错误陈述，同时明确关联到支持性文献。方法：大语言模型生成的答案被分解为原子事实（最小的自足信息单元），每条事实均经过评估……

    arXiv:2505.24830v4 Announce Type: replace-cross  Abstract: Background: Large language models (LLMs) exhibit extensive medical knowledge but are prone to hallucinations and show low fact-level explainability, limiting clinical adoption and regulatory compliance. Existing approaches, such as retrieval-augmented generation, partially address these issues by grounding answers in source documents; however, these problems persist.   Objective: We propose an atomic fact-checking framework designed to enhance the reliability and explainability of LLMs in medical long-form question answering (Q&A). By decomposing generated answers into discrete atomic facts and verifying each against an authoritative knowledge base of medical guidelines, this approach enables precise identification and correction of incorrect statements alongside explicit linkage to supporting literature.   Methods: LLM-generated answers are decomposed into atomic facts (smallest self-contained information units), each assessed
    
[^322]: LoopNav：世界模型中空间一致性的基准测试

    LoopNav: Benchmarking Spatial Consistency in World Models

    [https://arxiv.org/abs/2505.22976](https://arxiv.org/abs/2505.22976)

    提出LoopNav数据集与基准，通过基于环路的导航任务来评估世界模型的长距离空间一致性能力。

    

    以空间一致的方式模拟世界的能力是有效世界模型的关键要求。这样的模型不仅能够实现高质量的视觉生成，还能确保世界模型在仿真和规划等下游任务中的可靠性。它不仅要保留长时程的观测信息，还需要能够构建显式或隐式的内部空间表示。然而，现有数据集并未显式施加空间一致性约束，这既限制了系统评估该能力的可能，也限制了通过数据驱动方法学习该能力的途径。此外，大多数现有基准主要强调视觉连贯性或生成质量，忽视了长距离空间一致性的要求。为弥补这一空白，我们提出了LoopNav，这是一个以基于环路的导航为核心的数据集及相应基准，用于评估空间一致性。

    arXiv:2505.22976v4 Announce Type: replace-cross  Abstract: The ability to simulate the world in a spatially consistent manner is a crucial requirement for effective world models. Such a model enables high-quality visual generation, and also ensures the reliability of world models for downstream tasks such as simulation and planning. It must not only retain long-horizon observational information, but also enables the construction of explicit or implicit internal spatial representations. However, existing datasets do not explicitly enforce spatial consistency constraints, limiting both the ability to systematically evaluate this capability and to learn it through data-driven approaches. Furthermore, most existing benchmarks primarily emphasize visual coherence or generation quality, neglecting the requirement of long-range spatial consistency. To bridge this gap, we propose LoopNav, a dataset and corresponding benchmark centered on loop-based navigation for evaluating spatial consistency
    
[^323]: 谱方法启发的有限数据与未知物理条件下的神经算子学习

    Spectral-Inspired Neural Operator Learning with Limited Data and Unknown Physics

    [https://arxiv.org/abs/2505.21573](https://arxiv.org/abs/2505.21573)

    该论文提出了谱方法启发的神经算子SINO，无需显式PDE项，仅用5条轨迹即可学习未知物理系统的动力学，通过自动学习傅里叶乘子和非线性Π-块实现对微分算子的紧凑建模。

    

    在数据有限且物理规律未知的情况下学习偏微分方程（PDE）动力学是一个具有挑战性的问题。现有的神经PDE求解器要么需要大规模数据集，要么依赖已知的物理信息（如PDE残差或手工设计的模板），导致适用范围受限。为应对这些挑战，我们提出了谱方法启发的神经算子（SINO），它仅需5条轨迹即可对复杂系统进行建模，且无需显式的PDE项。具体而言，SINO自动学习作为频率索引函数的傅里叶乘子，同时捕获高阶导数以及全局/局部耦合，从而在物理不可知的情况下实现对底层微分算子的紧凑表示。为了建模非线性效应，该方法采用一个Π-块对导数特征进行乘性交互，随后通过谱低通滤波器进行去混叠处理。在二维和三维PDE基准上的大量实验表明，SINO……

    arXiv:2505.21573v4 Announce Type: replace-cross  Abstract: Learning PDE dynamics from limited data with unknown physics is challenging. Existing neural PDE solvers either require large datasets or rely on known physics (e.g., PDE residuals or handcrafted stencils), leading to limited applicability. To address these challenges, we propose Spectral-Inspired Neural Operator (SINO), which can model complex systems from just 5 trajectories without requiring explicit PDE terms. Specifically, SINO automatically learns Fourier multipliers as functions of frequency indices, capturing both high-order derivatives and global/local couplings, thus enabling a compact representation of the underlying differential operators in physics-agnostic regimes. To model nonlinear effects, it employs a $\Pi$-block that performs multiplicative interactions on derivative features, followed by a spectral low-pass filter for de-aliasing. Extensive experiments on both 2D and 3D PDE benchmarks demonstrate that SINO a
    
[^324]: SageAttention2++：一种更高效的 SageAttention2 实现

    SageAttention2++: A More Efficient Implementation of SageAttention2

    [https://arxiv.org/abs/2505.21136](https://arxiv.org/abs/2505.21136)

    SageAttention2++ 通过采用以 FP16 累加的更快 FP8 矩阵乘法指令，在保持与 SageAttention2 相同精度的同时，相比 FlashAttention 实现了 3.9 倍加速，可有效加速语言、图像和视频生成模型且端到端损失可忽略。

    

    注意力的效率至关重要，因为其时间复杂度随序列长度呈二次方增长。SageAttention2 通过利用量化来加速注意力中的矩阵乘法（Matmul）以解决这一问题。为了进一步加速 SageAttention2，我们提出使用以 FP16 累加的更快 FP8 矩阵乘法指令，该指令比 SageAttention2 中使用的 FP8 矩阵乘法快 2 倍。实验表明，SageAttention2++ 在保持与 SageAttention2 相同注意力精度的同时，相比 FlashAttention 实现了 3.9 倍的加速。这意味着 SageAttention2++ 能够有效加速各类模型，包括语言、图像和视频生成模型，且端到端指标损失可忽略不计。代码将发布于 https://github.com/thu-ml/SageAttention。

    arXiv:2505.21136v4 Announce Type: replace-cross  Abstract: The efficiency of attention is critical because its time complexity grows quadratically with sequence length. SageAttention2 addresses this by utilizing quantization to accelerate matrix multiplications (Matmul) in attention. To further accelerate SageAttention2, we propose to utilize the faster instruction of FP8 Matmul accumulated in FP16. The instruction is 2x faster than the FP8 Matmul used in SageAttention2. Our experiments show that SageAttention2++ achieves a 3.9x speedup over FlashAttention while maintaining the same attention accuracy as SageAttention2. This means SageAttention2++ effectively accelerates various models, including those for language, image, and video generation, with negligible end-to-end metrics loss. The code will be available at https://github.com/thu-ml/SageAttention.
    
[^325]: PhyX：你的模型具备物理推理的“智慧”吗？

    PhyX: Does Your Model Have the "Wits" for Physical Reasoning?

    [https://arxiv.org/abs/2505.15929](https://arxiv.org/abs/2505.15929)

    该论文提出了首个大规模多模态物理推理基准PhyX，涵盖6大物理领域25个子领域的3000道视觉推理题，评估发现即使最先进的模型与人类专家相比仍存在超过29%的性能差距。

    

    现有基准测试未能捕捉智能的一个关键方面：物理推理，即综合运用领域知识、符号推理以及对现实世界约束的理解的能力。为了填补这一空白，我们推出了PhyX：首个旨在评估模型在视觉场景中进行基于物理推理能力的大规模基准测试。PhyX包含3000道精心策划的多模态问题，涵盖6种推理类型，横跨25个子领域和6个核心物理领域：热力学、电磁学、力学、现代物理、光学以及波与声学。在我们的全面评估中，即使是最先进的模型在物理推理方面也表现出显著困难。GPT-4o、Claude3.7-Sonnet和GPT-o4-mini分别仅达到32.5%、42.2%和45.8%的准确率——与人类专家相比，性能差距超过29%。我们的分析揭示了当前模型的关键局限性：过度依赖记忆化……

    arXiv:2505.15929v3 Announce Type: replace  Abstract: Existing benchmarks fail to capture a crucial aspect of intelligence: physical reasoning, the integrated ability to combine domain knowledge, symbolic reasoning, and understanding of real-world constraints. To address this gap, we introduce PhyX: the first large-scale benchmark designed to assess models capacity for physics-grounded reasoning in visual scenarios. PhyX includes 3K meticulously curated multimodal questions spanning 6 reasoning types across 25 sub-domains and 6 core physics domains: thermodynamics, electromagnetism, mechanics, modern physics, optics, and wave\&acoustics. In our comprehensive evaluation, even state-of-the-art models struggle significantly with physical reasoning. GPT-4o, Claude3.7-Sonnet, and GPT-o4-mini achieve only 32.5%, 42.2%, and 45.8% accuracy respectively-performance gaps exceeding 29% compared to human experts. Our analysis exposes critical limitations in current models: over-reliance on memorize
    
[^326]: 思维强化学习：利用推理时强化学习导航大语言模型推理

    RL of Thoughts: Navigating LLM Reasoning with Inference-time Reinforcement Learning

    [https://arxiv.org/abs/2505.14140](https://arxiv.org/abs/2505.14140)

    提出RLoT方法，通过强化学习训练轻量级导航模型，在推理时基于人类认知设计的五种逻辑块进行动态选择与组合，从而自适应地增强大语言模型在多样化任务中的推理能力。

    

    尽管大语言模型（LLM）取得了快速进展，但其基于词元的自回归特性限制了复杂推理能力。为了增强LLM的推理能力，推理时技术（如思维链/树/图）成功地提升了性能，因为它们通过复杂的逻辑结构引导推理而无需修改LLM参数，具有相当的成本效益。然而，这些手动预定义的、任务无关的框架在各类任务中被统一应用，缺乏适应性。为改善这一问题，我们提出了RL-of-Thoughts（RLoT），通过强化学习（RL）训练一个轻量级导航模型，在推理时自适应地增强LLM推理。具体而言，我们从人类认知的角度设计了五种基本逻辑块。在推理过程中，训练好的RL导航器动态选择合适的逻辑块，并将其组合成任务特定的推理结构。

    arXiv:2505.14140v4 Announce Type: replace  Abstract: Despite rapid advancements in large language models (LLMs), the token-level autoregressive nature constrains their complex reasoning capabilities. To enhance LLM reasoning, inference-time techniques, including Chain/Tree/Graph-of-Thought(s), successfully improve the performance, as they are fairly cost-effective by guiding reasoning through sophisticated logical structures without modifying LLMs' parameters. However, these manually predefined, task-agnostic frameworks are applied uniformly across diverse tasks, lacking adaptability. To improve this, we propose RL-of-Thoughts (RLoT), where we train a lightweight navigator model with reinforcement learning (RL) to adaptively enhance LLM reasoning at inference time. Specifically, we design five basic logic blocks from the perspective of human cognition. During the reasoning process, the trained RL navigator dynamically selects the suitable logic blocks and combines them into task-specif
    
[^327]: OCRBench v2：一个用于评估大型多模态模型视觉文本定位与推理能力的改进基准

    OCRBench v2: An Improved Benchmark for Evaluating Large Multimodal Models on Visual Text Localization and Reasoning

    [https://arxiv.org/abs/2501.00321](https://arxiv.org/abs/2501.00321)

    OCRBench v2是一个大规模双语OCR基准，涵盖31个场景中的23项任务，包含一万个经人工验证的问答对和私有测试集，用于更全面地评估大型多模态模型在文本定位、手写内容提取和逻辑推理等挑战性任务上的能力。

    

    评估大型多模态模型（LMM）的光学字符识别（OCR）能力正受到越来越多的关注。现有基准已经突显了LMM在文本识别方面的出色表现；然而，它们在一些具有挑战性的任务（如文本定位、手写内容提取和逻辑推理）上的能力仍未得到充分探索。为了填补这一空白，我们推出了OCRBench v2，这是一个大规模的以文本为中心的双语基准，涵盖31个多样化场景中的23项任务，配备了全面的任务专用评估指标，以及包含高比例困难样本的10,000个经人工验证的问答对。此外，我们还构建了一个包含1,500张人工标注图像的私有测试集。在公开测试集和私有测试集上观察到的一致评估趋势验证了OCRBench v2的可靠性。我们在2025年对代表性LMM在OCRBench v2上的初步评估……

    arXiv:2501.00321v3 Announce Type: replace-cross  Abstract: Scoring the Optical Character Recognition (OCR) capabilities of Large Multimodal Models (LMMs) has witnessed growing interest. Existing benchmarks have highlighted the impressive performance of LMMs in text recognition; however, their abilities in certain challenging tasks, such as text localization, handwritten content extraction, and logical reasoning, remain underexplored. To bridge this gap, we introduce OCRBench v2, a large-scale bilingual text-centric benchmark covering 23 tasks across 31 diverse scenarios, with comprehensive task-specific evaluation metrics and 10,000 human-verified question-answering pairs with a high proportion of difficult samples. Moreover, we construct a private test set with 1,500 manually annotated images. The consistent evaluation trends observed across both public and private test sets validate the OCRBench v2's reliability. Our initial evaluation of representative LMMs on OCRBench v2 in 2025 re
    
[^328]: 基于分支定界的Lyapunov稳定神经控制认证训练

    Certified Training with Branch-and-Bound for Lyapunov-stable Neural Control

    [https://arxiv.org/abs/2411.18235](https://arxiv.org/abs/2411.18235)

    本文提出CT-BaB认证训练框架，通过训练时分支定界技术动态划分困难输入区域并优化认证界，缩小训练与验证之间的差距，从而学习到可证明满足Lyapunov渐近稳定条件的神经控制器。

    

    我们研究学习可验证Lyapunov稳定的神经控制器的问题，该控制器能够在吸引域（ROA）内可证明地满足Lyapunov渐近稳定性条件。与以往采用反例引导训练而未在训练中考虑验证计算的先前工作不同，我们引入了基于分支定界的认证训练（CT-BaB），这是一种新的认证训练框架，直接优化认证界，从而缩小了训练与测试时验证（后者同样计算认证界）之间的差距。为了在整个感兴趣的输入区域上实现相对全局的保证，我们提出了一种训练时分支定界技术，该技术维护一个动态训练数据集，并自适应地将困难的输入子区域分割成更小的子区域，以收紧认证界并降低训练难度。同时，训练时分支定界产生的子区域也为测试时验证提供了信息，以实现更高效的验证。

    arXiv:2411.18235v4 Announce Type: replace-cross  Abstract: We study the problem of learning verifiably Lyapunov-stable neural controllers that provably satisfy the Lyapunov asymptotic stability condition within a region-of-attraction (ROA). Unlike previous works that adopted counterexample-guided training without considering the computation of verification in training, we introduce Certified Training with Branch-and-Bound (CT-BaB), a new certified training framework that optimizes certified bounds, thereby reducing the discrepancy between training and test-time verification that also computes certified bounds. To achieve a relatively global guarantee on an entire input region-of-interest, we propose a training-time BaB technique that maintains a dynamic training dataset and adaptively splits hard input subregions into smaller ones, to tighten certified bounds and ease the training. Meanwhile, subregions created by the training-time BaB also inform test-time verification, for a more eff
    
[^329]: 人机协作中的心智互认理论：基于LLM驱动的AI智能体在实时共享工作空间任务中的实证研究

    Mutual Theory of Mind in Human-AI Collaboration: An Empirical Study with LLM-driven AI Agents in a Real-time Shared Workspace Task

    [https://arxiv.org/abs/2409.08811](https://arxiv.org/abs/2409.08811)

    本研究通过68名参与者参与的实时共享工作空间实验发现，无言语沟通时人机团队表现最佳、双向沟通时最差，且参与者对具备心智理论能力的LLM智能体偏好不一，揭示了心智互认在人机协作中的复杂作用。

    

    心智理论使个体能够推断和理解他人的心理状态。随着大型语言模型（LLM）日益参与人机协作，人类与AI智能体之间如何发展心智互认理论（MToM）仍是一个悬而未决的问题。我们在一个实时共享工作空间任务中开展了一项包含68名参与者的混合设计实验，操控智能体的心智理论能力和沟通互动性。我们比较了每个团队与各智能体在三次试验中的最佳得分。这些得分在不进行言语沟通时平均最高，在双向沟通时最低。配备与不配备心智理论模块的平均得分相近。60名参与者（88.2%）表示注意到了智能体之间的行为差异。其中，28人更倾向于与具备心智理论能力的智能体协作，32人则更喜欢另一个智能体。参与者描述了他们如何推断智能体理解了他们……

    arXiv:2409.08811v2 Announce Type: replace-cross  Abstract: Theory of Mind (ToM) enables individuals to infer and understand others' mental states. As large language models (LLMs) increasingly participate in human-AI collaboration, how humans and AI agents develop Mutual Theory of Mind (MToM) remains an open question. We conducted a mixed-design experiment with 68 participants in a real-time shared workspace task, manipulating agents' ToM capabilities and communication interactivity. We compared each team's best score over three trials with each agent. These scores were highest on average without verbal communication and lowest with bidirectional communication. The averages were similar with and without the ToM module. Sixty participants (88.2%) reported noticing behavioral differences between the agents. Of these, 28 preferred playing with the ToM-enabled agent and 32 preferred the other agent. Participants described how they inferred that an agent understood them when it complemented 
    
[^330]: 图像到视频扩散模型中条件图像泄露问题的识别与解决

    Identifying and Solving Conditional Image Leakage in Image-to-Video Diffusion Model

    [https://arxiv.org/abs/2406.15735](https://arxiv.org/abs/2406.15735)

    该论文发现图像到视频扩散模型存在“条件图像泄露”问题导致生成视频运动不足，并提出从较早时间步开始生成、基于KL散度最小化的解析初始噪声分布以及时间依赖的训练噪声策略三种方法来解决这一问题。

    

    扩散模型在图像到视频生成领域取得了显著进展。然而，在本文中我们发现这些模型倾向于生成运动幅度低于预期的视频。我们将这一现象归因于一种被称为“条件图像泄露”（conditional image leakage）的问题，即图像到视频扩散模型（I2V-DMs）在大时间步长时倾向于过度依赖条件图像。我们进一步从推理和训练两个方面来解决这一挑战。首先，我们提出从较早的时间步开始生成过程，以避免I2V-DMs中不可靠的大时间步，并通过最小化与实际边缘分布之间的KL散度，设计了一种具有最优解析表达式的初始噪声分布，以弥合训练与推理之间的差距。其次，我们在训练过程中为条件图像设计了一种依赖于时间的噪声分布，在较大的时间步长时施加更高的噪声水平。

    arXiv:2406.15735v4 Announce Type: replace-cross  Abstract: Diffusion models have obtained substantial progress in image-to-video generation. However, in this paper, we find that these models tend to generate videos with less motion than expected. We attribute this to the issue called conditional image leakage, where the image-to-video diffusion models (I2V-DMs) tend to over-rely on the conditional image at large time steps. We further address this challenge from both inference and training aspects. First, we propose to start the generation process from an earlier time step to avoid the unreliable large-time steps of I2V-DMs, as well as an initial noise distribution with optimal analytic expressions (Analytic-Init) by minimizing the KL divergence between it and the actual marginal distribution to bridge the training-inference gap. Second, we design a time-dependent noise distribution (TimeNoise) for the conditional image during training, applying higher noise levels at larger time steps
    
[^331]: TIGeR：基于大型多模态模型统一文本到图像的生成与检索

    TIGeR: Unifying Text-to-Image Generation and Retrieval with Large Multimodal Models

    [https://arxiv.org/abs/2406.05814](https://arxiv.org/abs/2406.05814)

    该论文提出TIGeR框架，首次利用单个大型多模态模型统一文本到图像的生成与检索任务，通过免训练的生成式检索方法和自主决策机制，自动为每个查询选择最优的图像获取方式。

    

    人类如何有效且高效地获取图像一直是一个长期存在的问题。一种经典的解决方案是从现有数据库中进行文本到图像检索；然而，有限的数据库通常缺乏创造力。相比之下，近年来文本到图像生成的突破使得生成有吸引力且反事实的视觉内容成为可能，但在合成知识密集型图像方面仍面临挑战。在这项工作中，我们重新思考了文本到图像生成与检索之间的关系，提出了一个使用单个大型多模态模型（LMM）统一处理这两项任务的框架。具体而言，我们首先探索了LMM的内在判别能力，并以免训练的方式引入了一种高效的生成式检索方法用于文本到图像检索。随后，我们以自回归的方式统一了生成与检索，并提出了一种自主决策机制来选择最匹配的（图像获取方式）。

    arXiv:2406.05814v3 Announce Type: replace-cross  Abstract: How humans can effectively and efficiently acquire images has always been a perennial question. A classic solution is text-to-image retrieval from an existing database; however, the limited database typically lacks creativity. By contrast, recent breakthroughs in text-to-image generation have made it possible to produce attractive and counterfactual visual content, but it faces challenges in synthesizing knowledge-intensive images. In this work, we rethink the relationship between text-to-image generation and retrieval, proposing a unified framework for both tasks with one single Large Multimodal Model (LMM). Specifically, we first explore the intrinsic discriminative abilities of LMMs and introduce an efficient generative retrieval method for text-to-image retrieval in a training-free manner. Subsequently, we unify generation and retrieval autoregressively and propose an autonomous decision mechanism to choose the best-matched
    
[^332]: 用于辅助强化学习智能体的Critic单调包络

    Critic Monotone Envelope for Assisting Reinforcement Learning Agents

    [https://arxiv.org/abs/2405.18118](https://arxiv.org/abs/2405.18118)

    本文提出一种将强化学习智能体与名义策略相结合的Critic单调包络方法，证明了组合策略能够保留名义策略的目标到达性质，并在额外假设下给出了到达时间的矩界与概率界。

    

    强化学习通常致力于解决在马尔可夫决策过程中最大化累积奖励的挑战。在许多任务中，目标是到达指定的目标集合，此时环境即被认为是“已解决”的。然而，标准的强化学习算法通常缺乏经过形式化验证的机制来确保目标的到达。尽管基于神经网络的策略能够成功解决此类任务，但仅凭其实证表现并不能证明这一性质的成立。在本文中，我们提出了一种方法，将强化学习智能体与给定的名义策略相结合，该名义策略能够到达目标集合，但通常以次优的方式完成。我们证明了这种组合能够保留名义策略的目标到达性质。在额外的假设条件下，我们建立了关于到达时间和稳定时间的一致矩界和概率界。在六个控制环境中开展的实验证明了改进效果。

    arXiv:2405.18118v4 Announce Type: replace  Abstract: Reinforcement learning typically addresses the challenge of maximizing accumulated rewards in Markov decision processes. In many tasks, the objective is to reach a designated goal set, at which point the environment is considered ``solved''. Standard reinforcement learning algorithms, however, generally lack a formally verified mechanism for enforcing goal reaching. Although neural-network-based policies can successfully solve such tasks, their empirical performance alone does not certify this property. Here, we propose a method that combines a reinforcement learning agent with a given nominal policy that reaches the goal set, but generally does so in a suboptimal manner. We prove that this combination retains the nominal policy's goal-reaching property. Under additional assumptions, we establish uniform moment bounds and probabilistic bounds on hitting and settling times. Experiments across six control environments demonstrate impro
    
[^333]: 基于个性化与偏好聚合的异质反馈原则性RLHF

    Principled RLHF from Heterogeneous Feedback via Personalization and Preference Aggregation

    [https://arxiv.org/abs/2405.00254](https://arxiv.org/abs/2405.00254)

    该论文针对人类偏好的固有异质性及反馈中的策略性行为，提出了基于个性化（表示学习和聚类）与偏好聚合的两类原则性RLHF框架。

    

    基于人类反馈的强化学习（RLHF）已成为使AI系统与人类价值观对齐的有效技术，在微调大型语言模型方面取得了显著成功。大多数现有的RLHF范式都基于一个潜在假设：人类偏好相对同质，可以用单一奖励模型来编码。在本文中，我们专注于解决人类偏好中固有的异质性所带来的问题，以及人类在提供反馈时可能存在的策略性行为。具体来说，我们提出了两个框架以有原则的方式处理异质的人类反馈：基于个性化的框架和基于聚合的框架。对于前者，我们分别提出了基于表示学习和聚类的两种方法，用于学习多个奖励模型，从而在偏差（由偏好异质性导致）与方差（由个性化后每个模型可用训练数据较少导致）之间进行权衡……

    arXiv:2405.00254v3 Announce Type: replace  Abstract: Reinforcement learning from human feedback (RLHF) has been an effective technique for aligning AI systems with human values, with remarkable successes in fine-tuning large-language models. Most existing RLHF paradigms make the underlying assumption that human preferences are relatively homogeneous, and can be encoded by a single reward model. In this paper, we focus on addressing the issues due to the inherent heterogeneity in human preferences, as well as their potential strategic behavior in providing feedback. Specifically, we propose two frameworks to address heterogeneous human feedback in principled ways: personalization-based one and aggregation-based one. For the former, we propose two approaches based on representation learning and clustering, respectively, for learning multiple reward models that trades-off the bias (due to preference heterogeneity) and variance (due to the use of fewer data for learning each model by perso
    

