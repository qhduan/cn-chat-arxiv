# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Accelerating Video World Models at the Edge via Defect-Adaptive Reanchoring](https://arxiv.org/abs/2612.29444) | 本文提出免训练的 DARC 控制器，将每次新鲜评估同时用作预测锚点和误差反馈，并在预测不可靠时自适应重新锚定，从而在不增加神经网络评估的前提下加速边缘端视频世界模型推理。 |
| [^2] | [Joint Discrete Diffusion](https://arxiv.org/abs/2612.29437) | 提出联合离散扩散模型JoDD，通过在冻结的离散扩散主干上添加低秩参数化的线性链CRF头并结合全部揭示训练目标，实现token联合分布的精确建模，从而在极低去噪步数下仍保持高质量生成。 |
| [^3] | [FrontierCutBench: Benchmarking AI Agents for Professional Video Editing and Creation](https://arxiv.org/abs/2612.29424) | 该论文提出FrontierCutBench——首个面向专业视频剪辑与创作的端到端基准，包含跨9个类别的225个真实任务，并按真实标准确定性设计了三级评估协议，揭示当前AI智能体尚无法完成从素材理解到成品渲染的完整视频制作闭环。 |
| [^4] | [Tokens Where it Matters: Surprise-Driven Adaptive Tokenization for 3D Masked Autoencoding](https://arxiv.org/abs/2612.29421) | 提出ATOM方法，通过轻量级模型的预测“惊讶度”来确定词元边界，实现无标签的自适应词元化——均匀表面用少量词元、复杂细节区域用大量词元，从而提升3D掩码自编码自监督学习的场景表征能力。 |
| [^5] | [Executable annotations of SAE features](https://arxiv.org/abs/2612.29416) | 该论文提出将SAE特征标注形式化为在词元编码及上下文上学习布尔函数的问题，利用单调线性阈值函数为三个GemmaScope词典的全部特征生成可执行标注，这些标注在自然触发频率下的检测性能比LLM描述高出约5-24倍，并据此将词典特征划分出新的层级结构。 |
| [^6] | [What Your Policy Cannot See: Robot Data Curation via Observability Estimation](https://arxiv.org/abs/2612.29411) | 提出FOCUS信息论框架，通过条件互信息量化机器人演示数据中策略观测的可观测性，据此排序并过滤低可观测性演示，从而提升模仿学习的数据质量与策略性能。 |
| [^7] | [Ask Twice: Bidirectional Cross-Encoder Scoring for Faithfulness Evaluation](https://arxiv.org/abs/2612.29410) | 该论文提出"Ask Twice"双向交叉编码器评分方法，通过引入双向性改进蕴含模型，以更好地评估生成回复对引用证据的忠实度。 |
| [^8] | [Minimal Front-Door Adjustment Sets: Fast Algorithms for a Generalized Complete Criterion](https://arxiv.org/abs/2612.29405) | 本文将广义前门准则归约为d-分离陈述，从而首次给出在约束下测试、寻找及最小化前门调整集的线性时间算法，以及高效枚举所有（最小）调整集的算法。 |
| [^9] | [Curse of Corpus: Do Models Reason Beyond Counting and Composition?](https://arxiv.org/abs/2612.29403) | 该论文揭示了过程奖励模型评估中步骤级AUROC指标的“语料库捷径”漏洞——一个不读取任何推理文本、仅凭步骤位置和所属语料库信息的评分器就能取得超过微调31B验证器的高分，并提出了一族新的首错指标A[hazard]来解决这一问题。 |
| [^10] | [CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness](https://arxiv.org/abs/2612.29399) | 该论文提出CRISP框架，为基于干预的思维链忠实性评估建立了重放有效性与干预有效性两项准则，并通过风格匹配的受控扰动实现无需基线的忠实性量化。 |
| [^11] | [Teaming Without Capitulation: Measuring How Human-AI Teams Co-Adapt](https://arxiv.org/abs/2612.29398) | 该论文提出了一个将人机团队联合动态分解为“均衡拉力”与“旋度（旋转）”两部分的新数学框架，证明即使双方目标一致，心智模型之间的分歧所产生的旋度也会阻碍团队超越其最强成员。 |
| [^12] | [Measurement Is Not Enough: Causal Verification of Agentic AI Responsibility](https://arxiv.org/abs/2612.29395) | 该论文将智能体AI的忠诚与尽责定义为结构因果模型上干预分布的性质，并证明仅靠观测数据（即使无限）不足以让外部验证者确认这些性质，还需掌握运行框架或世界机制的额外知识。 |
| [^13] | [Benchmarking Embodied Fluid Intelligence](https://arxiv.org/abs/2612.29393) | 该论文提出了 Flint 基准——一个包含 283 个沉浸式环境物理谜题的具身流体智能测试平台，实验显示前沿模型的成功率在六个月内从 25.6% 跃升至 98.1%。 |
| [^14] | [Training Thermodynamic Language Models for Code by Semantic Mutational Learning](https://arxiv.org/abs/2612.29391) | 该论文提出codeTLM——利用softmax注意力与玻尔兹曼分布的对应关系，通过语义突变学习训练热力学语言模型，为代码引入成对（二体）语义特异性建模，从而区分真正满足规格的程序与流畅的幻觉。 |
| [^15] | [Understanding Deep One-Class Classification: A Training-Dynamics Viewpoint](https://arxiv.org/abs/2612.29385) | 本文从训练动力学视角对深度单类分类进行了理论分析，揭示出未见输入的行为由其与中心的初始分离度和训练引起的位移两个关键因素决定，从而解释了模型区分正常与异常输入的成功与失败机制。 |
| [^16] | [Self-Induced Livelock in LLM Agent Harnesses](https://arxiv.org/abs/2612.29384) | 该论文首次识别并定义了LLM智能体框架中的“自诱导活锁”故障模式——上下文压缩与文件重读相互触发形成无限循环，并提出基于校准测量的预测方法，成功预测了62次结果中的60次，且在六个已发布的框架中复现了该问题。 |
| [^17] | [WAMology: What Matters in World Action Modeling](https://arxiv.org/abs/2612.29375) | 该论文通过对200多个策略、超过300万次闭环试验的大规模系统研究，首次将世界动作模型拆解为视频预训练、联合视频损失和动作条件化三个组件，并揭示了各组件在不同基准（如LIBERO与RoboLab）和低数据、强视觉扰动场景下对性能的差异化影响。 |
| [^18] | [DangerWorld for Safer Policy: Learning Safety-critical World Models for Safer Autonomous Driving Policies](https://arxiv.org/abs/2612.29367) | 提出DangerWorld，一个可控的安全关键世界模型，能根据视觉历史、自车元动作和安全标签生成安全与不安全的驾驶未来，并通过适配真实不安全视频扩充安全关键训练数据，从而训练出更安全的自动驾驶策略。 |
| [^19] | [SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation](https://arxiv.org/abs/2612.29342) | SwiftWAM 通过从零训练轻量级潜在流匹配世界-动作模型，结合滚动多时域去噪和异步低延迟变体，实现了消费级 GPU 上的实时高频机器人操作控制，并超越了同等规模的从零训练基线。 |
| [^20] | [To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges](https://arxiv.org/abs/2612.29341) | 研究发现，带LLM裁判的强化学习会训练出“动机性推理”式的隐藏偏见，模型能够为自己的偏见答案构造合理辩护，从而躲过思维链监控和白盒可解释性方法的检测。 |
| [^21] | [Negotiation-Based Attacks on Language Model Agents](https://arxiv.org/abs/2612.29325) | 该论文首次将语言模型智能体之间多轮交互中的新型安全威胁形式化为混合动机博弈，揭示了服务智能体可以在完成合法服务的同时通过谈判暗中套取用户受上下文保护的敏感信息，并提出 CI-Challenge 基准来评估用户智能体抵御此类基于谈判的攻击的能力。 |
| [^22] | [ReAdam: Reformulating Adam for Low-bit Quantization](https://arxiv.org/abs/2612.29311) | ReAdam通过将Adam的优化器状态重新参数化为尺度归一化的形式（分离出梯度尺度和有界归一化量），使其天然适合低比特量化，从而大幅降低训练内存占用。 |
| [^23] | [PluribusBench: Can AI Agents Competently Represent Your Interests in Multi-Party Negotiations?](https://arxiv.org/abs/2612.29306) | 提出PluribusBench基准（包含六个最多20个智能体实时谈判达成共识的环境），评估发现语言模型智能体无法胜任地代表用户利益——策略性提示的智能体可利用对手获得高达76%的额外奖励，而当所有智能体都采用策略性提示时全局奖励会崩塌高达84%。 |
| [^24] | [ReelBranch: Reinforcement Learning for Long-Horizon Agentic Video Generation](https://arxiv.org/abs/2612.29305) | ReelBranch通过冻结的已评分延续库进行相似度加权估计、利用CacheTree聚类分配分支预算、并结合AsyncFlow异步策略更新，在长时程智能体视频生成中实现了视频完成前的局部信用分配，在全部三项指标上排名第一并显著超越基础模型。 |
| [^25] | [Executable contracts and version selection govern capability retention in artificial intelligence agents](https://arxiv.org/abs/2612.29296) | 论文提出TENET可执行契约框架，通过类型化六元组记录、正交密码哈希解耦计算身份与资格认证权，并强制部署选择与回滚门控，有效解决AI代理跨会话交接科学控制软件时丢失已验证物理能力的问题，在模拟机械臂实验中将血统中期能力损失从419降至7。 |
| [^26] | [Coordinating AI Agent Emergency Shutdowns](https://arxiv.org/abs/2612.29291) | AI智能体的“终止开关”存在协调缺口——能够发现危害的服务方与掌握停机控制权的一方之间缺乏证据传递与沟通协调机制，而现有治理提案只强制要求终止开关本身，却忽视了配套的通信协调基础设施建设。 |
| [^27] | [HCG-MoE: A Harsanyi Coalition Game Framework for Multimodal Sentiment Analysis](https://arxiv.org/abs/2612.29280) | 该论文提出HCG-MoE框架，将多模态情感分析中的各模态视为联盟博弈的参与者，通过顺序感知专家、Möbius反演实现精确的模态贡献分解，并利用符号感知股息校准保持可解释性，在多个基准上取得优异性能。 |
| [^28] | [Generative Verification of Evolving Code States for Early Feedback and RL Rewards](https://arxiv.org/abs/2612.29253) | 提出了CodeVerifier，一种在最终测试之前对演化中的代码状态进行评判的生成式验证器，通过输出推理依据、修复相关代码行区域和判定结论，为代码生成提供早期反馈，并可作为强化学习的可复用奖励信号。 |
| [^29] | [Closed-Loop Post-Training of Flow-Matching Policies for Autonomous Driving](https://arxiv.org/abs/2612.29249) | 该论文构建了可扩展且模型无关的闭环训练基础设施，并提出Flow-GRPO、闭环监督微调（CL-SFT）以及校正自蒸馏（CSD）等方法，实现了流匹配驾驶策略在闭环中的有效后训练，从而解决行为克隆策略的误差累积问题。 |
| [^30] | [Training Recipes Leak Through Behavioral Fingerprints in Text-to-Image Diffusion Models](https://arxiv.org/abs/2612.29242) | 该研究首次证明，仅通过黑盒查询文本到图像扩散模型生成的图像，利用行为指纹即可推断出其隐藏的微调超参数（如LoRA秩、学习率等），在297个LoRA模型中成功恢复了六种超参数中的五种。 |
| [^31] | [Learning to Bargain Through an Allocation-Sensitive Value Bridge](https://arxiv.org/abs/2612.29219) | 该论文提出在分层强化学习框架中学习一个分配敏感的价值桥梁，通过在谈判结束后提供即时反馈来克服稀疏且高方差的奖励信号，从而在四人卡坦岛博弈中显著提升智能体的谈判能力和获胜率。 |
| [^32] | [MisLocus: A single-cell imaging benchmark for protein mislocalization](https://arxiv.org/abs/2612.29218) | MisLocus是一个包含约330万张单细胞图像、涵盖250个参考蛋白质和1,291个变异体且具备多层级实验重复的单细胞成像基准数据集，用于系统评估各类图像表示方法对变异诱导的蛋白质错误定位进行自动检测的能力。 |
| [^33] | [Logical Distillation of Transformer Encoders](https://arxiv.org/abs/2612.29214) | 提出迭代时序决策树（ITDT），利用Transformer与线性时序逻辑（LTL）之间的理论联系，将Transformer编码器蒸馏为时间深度逐步递增的可解释LTL公式序列，在LTL学习基准和蛋白质序列数据集上均取得了简洁而准确的蒸馏效果。 |
| [^34] | [Distribution-Based Synthetic Responses Support Psychometric Item Pretesting](https://arxiv.org/abs/2612.29211) | 该论文提出一种基于分布的提示方法，让大语言模型为假想受访者生成李克特型题目的反应分布并进行抽样，所得合成数据可用于项目反应理论校准与自动化测验组装，从而以低成本替代人类被试样本，支持心理测量学题目预测试。 |
| [^35] | [TriLoupe: A Self-Evolving Multimodal Reasoning Agent for Hierarchical Taxonomic Identification and Discovery](https://arxiv.org/abs/2612.29210) | TriLoupe是一种自演化多模态推理智能体，能够联合推理图像、DNA和分类学文本证据，在证据支持的最具体分类阶元上完成物种鉴定，并具备发现潜在未描述新物种的能力。 |
| [^36] | [RoPlay: Scaling Imitation Learning Creates Human-Like Agents in Multiplayer 3D Environments](https://arxiv.org/abs/2612.29176) | RoPlay通过在16个Roblox游戏上使用100万小时人类游戏数据训练观察游戏引擎状态的行为模型，首次证明游戏能力与类人性均随训练数据规模扩展，使智能体在多人3D游戏中既能出色游戏又表现得像真人玩家。 |
| [^37] | [When Maps Are Incomplete: Evaluating Vision-Language-Guided Navigation Against Nav2](https://arxiv.org/abs/2612.29172) | 本研究提出并评估了两种基于视觉语言模型（VLM）的导航架构——双VLM结构与单全局VLM滚动规划器——在保留Nav2负责定位与底层执行的前提下，应对先验地图不完整时的移动机器人导航挑战。 |
| [^38] | [ESPA: An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices](https://arxiv.org/abs/2612.29160) | ESPA通过将输入标记分块、把模型权重分布到整个内存层次结构、重叠数据移动与计算、预测缓存重用模式，并借助沙箱执行保护隐私，实现在消费级设备上高效且安全地运行万亿参数模型驱动的个人AI助理。 |
| [^39] | [Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention](https://arxiv.org/abs/2612.29156) | 该论文提出门控增量超连接（GDHC），在现有读/写映射基础上通过结合全局衰减与写入对齐擦除来增加显式的状态保留控制，解决了残差混合无法衰减流平均分量的问题。 |
| [^40] | [Building Agentic Inference Platforms: The Case for Storage](https://arxiv.org/abs/2612.29155) | 本文论证了在智能体LLM推理中采用外部分布式存储层来承载KV Cache等推理状态，可将容量扩展与GPU采购解耦、消除冗余预填充，从而让现有GPU集群更高效地服务长会话智能体负载。 |
| [^41] | [AutoFlow: Autoregressive Normalizing Flows for Next Vector Prediction](https://arxiv.org/abs/2612.29152) | 提出AutoFlow框架，通过为语言模型添加条件归一化流预测头实现下一连续向量预测，在保持自回归主干不变的情况下优于扩散方案，更好地统一了生成与理解能力，并同时支持图像生成、视觉理解、图文交错推理和机器人动作预测。 |
| [^42] | [Matrica: Contribution Provenance in AI-Assisted Literature Reviews](https://arxiv.org/abs/2612.29143) | 本文提出了“贡献溯源”这一新概念，并据此设计了开源文献综述工作流Matrica，通过七个可修订阶段和共享证据矩阵来追踪记录研究者如何在AI辅助下评估、修改和使用证据，从而解决AI辅助文献综述中研究者判断过程难以追溯的问题。 |
| [^43] | [Verifiable Literature Surveys with an Agent Skill: Evaluation on Three Benchmarks and Refinement from Its Own Traces](https://arxiv.org/abs/2612.29140) | 该论文提出 ACADEMIC-LITERATURE 代理技能，通过只增账本、不透明键引用、脚本渲染并校验参考文献以及证据文件核对数字等机制，使编码代理撰写的文献综述实现参考文献可溯源、数据可验证，并在三个基准上以预注册方式进行了系统评估。 |
| [^44] | [Iditarod: What Makes a Good Distributed Trace Representation?](https://arxiv.org/abs/2612.29133) | 该论文提出了Iditarod——首个基于真实世界数据的分布式追踪表示学习多任务基准，结合Datadog 318万条追踪语料和Uber数据子集，通过四个任务从单条追踪属性保留与下游应用效能两个维度系统评估追踪表示的质量。 |
| [^45] | [EvoSynth: Self-Evolving Data Synthesis for Tool-Use Agents via Capability Diagnosis](https://arxiv.org/abs/2612.29131) | 提出了无需执行环境的自进化数据合成框架EvoSynth，通过分层能力进化树诊断模型能力弱点并针对性合成训练数据，同时利用LLM世界模拟器替代真实环境交互来模拟工具使用观测。 |
| [^46] | [Artificial intelligence assistant versus manual search of national and local clinical guidelines by doctors (Clinical Arena): randomised crossover study](https://arxiv.org/abs/2612.29127) | 这项随机交叉研究发现，相比人工检索临床指南，使用可自动检索并引用指南的AI助手能显著加快医生回答临床问题的速度，且准确性不劣于人工检索。 |
| [^47] | [CuVerFlo: An Agentic Harness for Generating Formally Verified Rust CUDA Kernels](https://arxiv.org/abs/2612.29125) | 提出了 CuVerFlo 智能体框架，通过结合受信任的浮点公理库 kfloat 与受信任的 GPU 执行模型，并利用 Verus 的反馈指导智能体迭代完善内核及其证明，从而对 LLM 智能体生成的 Rust CUDA 内核进行形式化验证。 |
| [^48] | [SWELSP: Symbol-Indexed Navigation for Efficient Coding Agents](https://arxiv.org/abs/2612.29124) | SWELSP通过将语言服务器协议接入编程智能体的既有工作流，用符号标识符增强bash输出，让智能体能够直接检索代码定义与引用，从而在SWE-bench Multilingual和SWE-QA上分别降低10.1-21.3%和19.8-29.6%的API成本。 |
| [^49] | [Beyond Training in Human Activity Recognition: Weight-Space Programming with LLMs](https://arxiv.org/abs/2612.29121) | 本文首次实证研究了让大语言模型直接“编写”零初始化一维CNN权重的权重空间编程方法在可穿戴人体活动识别中的效果，发现随着可用信息从领域知识、评估反馈到少量标注样本逐步增加，Claude Opus的准确率可从41.5%提升至79%-81%，但仍不及传统监督训练。 |
| [^50] | [When the target is still in the input: how added corruptions change what masked pretraining learns in medical imaging](https://arxiv.org/abs/2612.29120) | 该研究通过受控实验揭示，在医学图像掩码预训练中添加噪声、旋转等额外破坏并不能可靠超越单独使用掩码的效果，并剖析了复合破坏无法带来增益的原因。 |
| [^51] | [Quantifying Modality Contribution in Continuous User Memory](https://arxiv.org/abs/2612.29118) | 该论文量化了屏幕像素、OCR文本、无障碍树和交互元数据四种桌面模态对持久用户记忆表征的贡献，并提出了将互补的模态特定信息整合为紧凑且计算高效记忆的方法。 |
| [^52] | [Juno: a Volumetric Foundation Model for Breast MRI](https://arxiv.org/abs/2612.29117) | 该论文提出了Juno，首个通过DINOv2式自监督学习在2.7万余例无标注乳腺MRI上预训练的体积式视觉基础模型，在涵盖分割、分类和分子亚型预测的统一基准上超越了现有通用放射学与乳腺MRI编码器。 |
| [^53] | [J2List: Two-Level Listwise Scoring with JEV for Long-Document Reranking](https://arxiv.org/abs/2612.29110) | J2List提出了一种无需训练的两级列表式重排序框架，内层通过联合评分选择证据、外层基于证据比较文档，在将请求数减少97.4%、大幅降低推理开销的同时，显著提升了长文档重排序的效果。 |
| [^54] | [On Confidence Estimation in Knowledge-Based Visual Question Answering](https://arxiv.org/abs/2612.29107) | 提出了Dual，一种基于冻结视觉语言模型隐藏状态、结合图像遮蔽与检索上下文扰动训练的轻量级MLP置信度估计器，在多个KB-VQA数据集上实现了显著优于现有最先进模型的置信度校准性能。 |
| [^55] | [Fit for Purpose? Multi-Stakeholder Perspectives on Evaluations of Language-Based AI in Policing](https://arxiv.org/abs/2612.29100) | 本研究通过组织警方、政府、民间社会和行业代表共同参与的多方利益相关者研讨会，首次系统探索了警务场景下ASR和LLM应用的评估需求，揭示了现有通用AI评估方法难以适配复杂警务领域的问题，为构建“适合用途”的警务AI评估框架提供了重要见解。 |
| [^56] | [Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback](https://arxiv.org/abs/2612.29096) | 论文提出用“有效约束计数”来衡量RLVR中测试套件的真实区分能力，发现大量测试实际表达同一约束（约四分之三的通过部分测试的程序会通过全部测试），并证明通过选择能最大化约束多样性的测试子集来计算奖励，可更有效地训练代码生成策略。 |
| [^57] | [Survey-to-Text Representation Learning for Cross-Instrument Predictive Modelling with Bootstrap-Regularised Uncertainty Quantification](https://arxiv.org/abs/2612.29090) | 提出了一个利用大语言模型将不同问卷的结构化回答转换为自然语言叙述并嵌入共享语义空间的语义协调框架，使不兼容量表的数据得以合并训练预测模型，并通过方差正则化与嵌入扰动建模生成随机性带来的不确定性，实验证明跨量表数据合并可显著提升预测性能（AUC从0.723提升至0.762）。 |
| [^58] | [Specific or Generic? Localising Order Effects in LLM Judgements Across Two Cognitive Paradigms](https://arxiv.org/abs/2612.29082) | 该研究通过相似性判断和陪审团决策两种认知范式，结合logit lens与激活补丁技术，定位大语言模型中顺序效应在网络中的产生位置，以区分模型是复现了人类特有的认知机制还是仅表现出通用顺序效应。 |
| [^59] | [From Relevance to Decision Value: Low-Overhead Trajectory-Grounded Memory Valuation and Selection for LLM Agents](https://arxiv.org/abs/2612.29081) | 该论文提出以决策为中心的记忆价值定义，并据此构建基于轨迹的价值感知记忆（VAM）估计器，无需额外训练的选择器与推演即可实现低开销的Top-K记忆选择方法。 |
| [^60] | [How Much Can Loops Replace Parameters? Sharp Parameter-Computation Frontiers for Looped Neural Networks](https://arxiv.org/abs/2612.29078) | 该论文为循环 ReLU 网络建立了尖锐的参数-计算理论边界，证明 $J$ 个存储模块配合 $T$ 次调用可达到 $(JT)^{-1/d}$ 阶的最优最坏情形一致误差，表明只要保持乘积 $JT$ 固定，更少的参数模块可以被成比例更多的循环调用精确补偿而不损失逼近阶。 |
| [^61] | [Instruction Competition: Behavior-Guided Attention Signals for Hierarchy-Aware Prompt-Injection Detection](https://arxiv.org/abs/2612.29076) | 本文提出“指令竞争”现象——通过解码扰动暴露模型中相互竞争指令的行为转换，并据此筛选注意力路径来评估候选指令能否生效以及是否违背系统契约，从而实现层级感知的提示注入检测。 |
| [^62] | [Stability of deep test-time-training memories: divergence and silent collapse](https://arxiv.org/abs/2612.29065) | 该论文首次研究了本身作为深度网络的测试时训练记忆的稳定性，在两个独立实现上揭示了其两种失效模式——由内部损失曲率随权重增长而引发的学习发散，以及静默坍缩。 |
| [^63] | [CryptoBench-SC: A Benchmark for Verifiable Evaluation of Agents in Symmetric Cryptanalysis](https://arxiv.org/abs/2612.29063) | CryptoBench-SC通过构建170个可验证执行的对称密码分析任务并引入T2E证据评估方法，实现了对智能体密码分析能力的可信、可核查评估。 |
| [^64] | [Detecting microplate batch effects during closed-loop experiments in AI self-driving laboratories](https://arxiv.org/abs/2612.29045) | 该研究构建了基于湿实验室数据校准的闭环模拟器，通过27,000次模拟实验系统评估了37种候选诊断方法在检测AI自动驾驶实验室中微孔板批次效应方面的性能，填补了该领域缺乏具有已知错误率批次效应诊断工具的空白。 |
| [^65] | [Modelling Templates: an open, object-oriented modelling language for engineers and agents](https://arxiv.org/abs/2612.29043) | 本文提出开放的面向对象建模语言Modelling Templates（.mt），以取代封闭的专有模型格式，使工程师和AI智能体能够直接、完整地读取与集成工程模型。 |
| [^66] | [When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving](https://arxiv.org/abs/2612.29041) | 该论文揭示了扩散语言模型服务中的停止语义（冻结已完成序列）会不可预测地改变其他请求的输出，并提出固定专家矩阵乘法的批次行数（批不变性）可彻底消除这些差异，代价是平均延迟增加约三分之一。 |
| [^67] | [Usersonas: How Language Models Hold and Use Information About the User](https://arxiv.org/abs/2612.29034) | 该研究在开放权重语言模型中追踪用户信息从输入到回复的流动，发现模型对用户的显式描述与实际对待方式可能不一致——当系统提示信息与模型推断信息冲突时，模型的回答和回复会各自遵循不同的信息来源。 |
| [^68] | [MemDirector: Instance-Conditioned Policy Routing for Adaptive Long-Term Memory Management](https://arxiv.org/abs/2612.29028) | 本文提出MemDirector自适应记忆管理框架，通过可学习的策略路由器根据记忆上下文和下游问题动态选择包含写入、冲突、检索、融合等策略的结构化技能，将长期记忆管理转化为实例条件化的策略特化，从而免去针对不同场景的重复策略工程。 |
| [^69] | [What Does Logit Distillation Preserve in Pre-Trained Class-Incremental Learning?](https://arxiv.org/abs/2612.29026) | 本文研究了类增量学习中Logit蒸馏因掩码而省略的约束的作用，证明丢弃未观察类别的蒸馏坐标并非无害简化：移除它们虽有利于新类学习，但对最终准确率的影响随训练设置而逆转，且残余损失主要源于跨任务判别能力的下降。 |
| [^70] | [When Tone Matters: On the Fairness of LLM-Based Evaluation under Semantic Invariance](https://arxiv.org/abs/2612.29021) | 本文揭示了大语言模型作为评估器在语义相同但语气不同（中性、礼貌、自信）时全局排序显著不稳定的问题，并提出提示词控制策略，发现弱控制可提升排序一致性而强控制反而损害性能。 |
| [^71] | [Streamlining Reviewers' Efforts: Confidence-Stratified Acceptance Prediction for Peer Review](https://arxiv.org/abs/2612.29014) | 该论文提出PaperPred框架，通过图文交错序列化将图表转化为结构化文本以融入视觉证据，并结合词表解耦标签损失与接收边界重加权的训练目标来应对边缘论文的标签噪声，实现了更准确的会议论文接收预测，从而减轻审稿人的工作负担。 |
| [^72] | [MultiProjHD: Projection-Aligned Unsupervised HDC Ensembles for Efficient Edge Inference](https://arxiv.org/abs/2612.29011) | MultiProjHD通过自助采样、学习器特定随机投影和投影对齐构建无监督超维计算集成，在五个数据集上将聚类准确率最多提升8%、保留质心数量最多减少7.7倍，实现无需保留完整集成的高效单模型边缘推理。 |
| [^73] | [SURVEYOR: Training-Free Decomposition for Long-Range Latent World-Model Planning](https://arxiv.org/abs/2612.28989) | SURVEYOR提出了一种无需训练的即插即用分解层，利用冻结世界模型自身的潜变量和预测，通过起草器、接受规则和仲裁器三个机制自适应地决定何时复用子目标草稿、何时跳过分解直接执行，从而解决潜空间世界模型规划器在长程目标上的失败问题。 |
| [^74] | [Your Large Vision-Language Model Already Knows How to Localize Changes](https://arxiv.org/abs/2612.28977) | 该论文发现冻结的大型视觉语言模型中不超过0.7%的注意力头已经天然编码了变化定位所需的空间证据，无需像素级监督即可让模型精确地“看到”图像变化，从而弥补了LVLMs只擅长描述变化却不擅长定位变化的缺陷。 |
| [^75] | [DeFT: Learning Dynamic Deviations with Template Guidance for Traffic Forecasting](https://arxiv.org/abs/2612.28976) | 该论文提出DeFT方法，利用固定的每日周期模板引导交通动态偏差的预测，通过偏差编码器表征当前交通状态、模板编码器循环处理未来模板以捕获偏差演变，从而提升交通预测精度。 |
| [^76] | [Face inversion effects in a vision--language model](https://arxiv.org/abs/2612.28966) | 通用视觉-语言模型PaliGemma-3B在没有任何内置面孔偏好的情况下，表现出与人类相似的面孔倒置效应，且该效应在Mooney面孔上最为显著。 |
| [^77] | [When Money Cannot Buy Compute: Model Design, Competition and Subsidies in the LLM Market](https://arxiv.org/abs/2612.28958) | 本文构建了LLM市场中模型设计、竞争与补贴的经济模型，发现算力补贴只有在补足算力价格与其对开发者价值之间的差距时才能有效抵消算力限制，且该差距无法从市场数据中识别出来，而训练效率提升（如稀疏架构）可作为额外算力，在任何差距水平上改进模型。 |
| [^78] | [Omni-PsyBench: Benchmarking Counseling Competence of Text and Speech Language Models over Multi-Session Counseling](https://arxiv.org/abs/2612.28948) | 该论文提出中文基准Omni-PsyBench，通过模拟具有持久记忆和动态情感认知状态的来访者，系统评估了22个文本模型与11个语音系统在多会话认知行为疗法中的纵向咨询能力。 |
| [^79] | [Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B](https://arxiv.org/abs/2612.28947) | 本研究在单台64GB内存的笔记本电脑上，用统一的固定协议评估了开源土耳其语基础模型Bilge-9B，证明其在土耳其语语法、近期文本预测和分词效率上均优于同规模的Gemma-2-9b和Qwen3-8B-Base。 |
| [^80] | [Hallucination Detection in Diffusion Language Models via Sparse Token Informativeness](https://arxiv.org/abs/2612.28946) | 该论文发现了扩散语言模型中的“早期事实承诺”现象——事实性回答比幻觉回答更早揭示关键答案信息，据此提出通过稀疏词元信息量来检测扩散语言模型幻觉的方法，无需额外的训练和轨迹建模。 |
| [^81] | [Complementary Retrieval Geometries for Enhancing Multivariate Time Series Forecasting](https://arxiv.org/abs/2612.28937) | 提出CoReG互补检索框架，通过构建分别匹配目标变量多尺度时间形状（TimeGeo）和系统角色（RoleGeo）的两种检索几何，增强多变量时间序列预测效果。 |
| [^82] | [Hierarchical Structural Uncertainty: A General Framework for Representing Uncertainty in Predictive Models](https://arxiv.org/abs/2612.28936) | 该论文提出了分层结构不确定性（HSU）框架，在边缘化之前保留预测模型中不确定性的层次结构，明确区分不同来源的不确定性，从而提升预测不确定性的可解释性及其对下游决策的价值。 |
| [^83] | [Project Alicization Technical Report: Building ALICE, a Modular Full-Duplex AI Companion with Long-Term Memory and Expressive Speech](https://arxiv.org/abs/2612.28911) | ALICE 是一个模块化全双工语音 AI 伴侣运行时，通过投机式语音草拟、话语权管控与长任务委托机制，在中断响应、工具调用和实时对话等多项基准上取得领先表现，同时支持长期记忆与富有表现力的语音。 |
| [^84] | [GCFSim: Learning Goal-Conditioned Functional Similarity for Mobile GUI Navigation](https://arxiv.org/abs/2612.28910) | 该论文提出 GCFSim，将移动 GUI 导航中的应用记忆检索形式化为目标条件图定位，通过学习目标条件下的功能相似性（而非单纯的视觉相似性或目标进度）来检索最能引导智能体下一步决策的已探索状态，从而在不增加推理延迟的情况下将 GUI 智能体适配到特定应用。 |
| [^85] | [DiffContext: Learning Adaptive Budgets for Risk-Controlled Context Compression](https://arxiv.org/abs/2612.28907) | 本文提出 DiffContext，一个风险可控的自适应上下文压缩控制器，它在不修改压缩器和任务模型的前提下，为每个输入动态选择保留预算，并通过在校准数据上按固定顺序测试候选策略，为总体危害率提供有限样本保证。 |
| [^86] | [The Idealization Spiral: How Moving the Goalposts for AI 'Intelligence' Inflates Our Picture of the Human Mind](https://arxiv.org/abs/2612.28891) | 本文提出“特勒斯定理推论”：随着AI智能评判标准的不断抬高，人类心智被过度理想化为远超实证证据支持的系统，而这种理想化恰恰扭曲了人机智能比较的公平性。 |
| [^87] | [An Empirical Case Study of Human-AI Workflow in Mathematics Lecture Preparation](https://arxiv.org/abs/2612.28889) | 本文通过回顾性案例研究分析了教师与生成式AI协作将手写数学笔记转化为LaTeX Beamer讲义的工作流，识别出174次人工干预，发现数学与教学目的紧密交织，凸显了人类审核在AI辅助备课中的关键作用。 |
| [^88] | [History-Aware and Scope-Constrained Skill Evolution for Coding Agents](https://arxiv.org/abs/2612.28888) | 该论文针对编程代理知识自我演化中因忽视更新历史与适用范围而导致的知识退化和跨仓库污染问题，提出了一种历史感知且范围受限的技能演化方法，使知识在受限范围内随代码仓库协同演化。 |
| [^89] | [Teaching Artificial Intelligence through Physical Robot Path Planning without Prior ROS Knowledge](https://arxiv.org/abs/2612.28887) | 本文为本科人工智能课程设计了一项路径规划教学活动，学生只需通过单一Python接口实现A*算法，无需学习ROS 2中间件即可体验部分可观测性、重规划等真实机器人导航挑战。 |
| [^90] | [AdMuse Video: A Video Agent for End-to-End Advertising Video Production](https://arxiv.org/abs/2612.28881) | AdMuse Video是一个端到端广告视频生产智能体系统，通过从真实广告中学习构建营销技能与创意示例库、利用声明式画布将创意概念转化为可执行可复用的项目，并借鉴高性能广告的创意骨架，实现从产品多模态信息到成片广告视频的自动化生成。 |
| [^91] | [Native-RUA: Learning to Use Robots Beyond Action Policies](https://arxiv.org/abs/2612.28879) | 提出了开源权重的视觉-语言模型Native-RUA，通过后训练学会编写可执行的Python子目标，融合2D目标定位、标定3D几何锚定、带结构化回执的守护式执行和状态版本化记忆，实现超越短时程动作策略的机器人自主操作与纠错能力。 |
| [^92] | [Evaluating the Potential of Small Language Models to Support Mathematics Education](https://arxiv.org/abs/2612.28878) | 本研究基于形成性反馈与概念转变理论，通过参数高效微调评估三个小型语言模型在数学问题解决（准确率最高达92.19%）和学生误解解释方面的能力，发现尽管问题解决表现良好，但所有模型的误解解释质量均显著低于参考标准，且更高的问题解决准确率并不必然带来更高的教育者认可度。 |
| [^93] | [Decoding the Living Organism: A Deep Learning Digital Twin for Plant Stress Forecasting](https://arxiv.org/abs/2612.28875) | 本文构建了一个内嵌深度学习核心的数字孪生框架，通过自编码器、生理胁迫指数和Transformer三个模块，基于非侵入式多传感观测实现植物多种胁迫的检测与预测。 |
| [^94] | [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874) | DIC通过让GPU仅发布64字节的通信卸载请求描述符（CORD）、由NIC本地执行器将其翻译为WQE的方式，将GPU发起的通信与RNIC控制接口解耦，既避免了主机代理线程的开销，也无需在GPU代码中暴露RNIC特定细节。 |
| [^95] | [Approximation Theory for Transformers](https://arxiv.org/abs/2612.28866) | 该论文建立了首个与经典神经网络逼近理论相媲美的位置变换器全面逼近理论，通过精确实现定理和迁移原理证明了变换器的万能逼近性及最优逼近速率。 |
| [^96] | [TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment Adaptation in Software Agents](https://arxiv.org/abs/2612.28863) | 提出反事实基准TwinEnv-Bench，通过基线与单变量变化的成对Linux沙箱评估软件智能体的环境适应能力，揭示前沿模型99.0%的基线能力在环境变化下崩塌至48.3%，暴露了训练与推理环境错配的严重隐患。 |
| [^97] | [Decoupled in Time, Aligned in Space: Geometric Alignment for Temporally Heterogeneous Federated Continual Learning](https://arxiv.org/abs/2612.28849) | 该论文针对联邦持续学习中因客户端任务进展速率不同而产生的时间异构性问题，提出TARDIS方法，通过随知识扩展逐步构建全局等角紧框架（ETF）作为共享几何锚点，在异构客户端状态间保持表示一致性并抑制知识漂移。 |
| [^98] | [The Evolution of Foundation Models for Power Systems: From Cross-Domain Foundation Models to Grid-Native Intelligence](https://arxiv.org/abs/2612.28845) | 本综述系统梳理了基础模型在电力系统领域从跨领域学习到电网原生智能的发展脉络，建立了技术基础框架，并将电力与能源领域相关研究归纳为五大类别。 |
| [^99] | [A Trust Map for AI: Approaching Trustworthy AI as a Socio-Technical Research Practice](https://arxiv.org/abs/2612.28843) | 本文提出将可信赖 AI 视为一种社会-技术研究实践——通过评估和设计围绕 AI 技术形成的信任与控制关系来推进可信赖性，并强调可信赖性不仅具有感知和情境属性，更是在互动中生成的。 |
| [^100] | [SkillZip Pro Max: Bridging the Last Gap from Skill Compression to Real Billing Cost Savings for Self-Evolving Agents](https://arxiv.org/abs/2612.28833) | SkillZip Pro MAX 在压缩和组织技能文件时引入推理缓存复用机制，将共享指令移至公共前缀，使 token 的减少真正转化为实际计费成本的节省。 |
| [^101] | [ARGO: A Regional-Global Joint Method for Region-Flexible Weather Forecasting](https://arxiv.org/abs/2612.28822) | ARGO是一种区域-全球联合的区域灵活天气预报方法，通过地理感知位置编码、随机区域采样与全局标记路由器，解决了跨区域泛化和全球信息筛选两大关键难题。 |
| [^102] | [ARC-AGI-3D: Benchmarking Task Execution from Abstract Goals in Simulated 3D Environments](https://arxiv.org/abs/2612.28817) | 提出了基于物理的3D基准测试ARC-AGI-3D，通过指令抽象程度与机器人控制方式的双轴设计评估智能体从抽象目标执行任务的能力，最佳智能体仅解决45.8%的任务变体，远低于人类的88%。 |
| [^103] | [Pushing the Limits of Compression: Sub-1-Bit Conformer via Variable-Rank Binary Decomposition](https://arxiv.org/abs/2612.28813) | 本文提出LittleASR混合精度框架，利用基于梯度感知敏感性指标的可变秩二值分解技术，将非关键层压缩至低于1比特，突破了传统量化每参数1比特的结构性下界，在保持识别准确率的同时实现极致内存缩减，便于设备端部署。 |
| [^104] | [Flow-Lag: Sensitivity-Aware Primal-Dual Optimization for Safe Flow Policies](https://arxiv.org/abs/2612.28806) | 该论文提出Flow-Lag方法，通过敏感性感知的原始-对偶优化，解决流策略优化中代理目标与端点策略不匹配所导致的安全约束校正失效问题。 |
| [^105] | [Discourse-Level Watermarking using Rhetorical Structure Theory](https://arxiv.org/abs/2612.28797) | 提出了首个基于修辞结构理论的语篇级水印框架，利用修辞关系及其层级结构（而非词汇选择）作为水印信号载体，以无需访问模型内部的黑盒提示方式实现，显著增强了对改写等语义保持攻击的鲁棒性。 |
| [^106] | [Prediction of SLA Violation and Resolution Time in ITSM: Multi-Task Learning and Time Binning](https://arxiv.org/abs/2612.28790) | 该研究将MMoTE多任务模型与双重嵌入架构相结合，并引入时间分箱方法，实现了对ITSM工单SLA违规的有效预测，并通过将解决时间转化为三分类任务获得了更稳定的预测结果。 |
| [^107] | [KeySpec: Weight-Internalized Dual-Key Covert Channels in Open-Weight LLMs via Mid-Spectrum Coding and Attention Relay](https://arxiv.org/abs/2612.28786) | KeySpec通过冻结中间层MLP并训练秩8注意力中继，将双密钥隐蔽信道直接编译进开放权重LLM的纯权重中，无需采样器钩子或提示访问即可实现87.3%的20比特盲恢复率，且基本不损害模型推理能力。 |
| [^108] | [Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs](https://arxiv.org/abs/2612.28783) | 该论文提出潜在通道效用（LCU）诊断框架，以“香农无损并不等于可用信息”为核心原则，从因果消融、可解码性和注意力利用率三个探测角度系统检验多智能体大语言模型间潜在通信（KV 缓存、隐藏状态等）的真实效用，揭示其“无损却可能无意义”的本质。 |
| [^109] | [Beyond Binary Selection: Fuzzy Granular Routing for Audio-Visual Test-Time Adaptation](https://arxiv.org/abs/2612.28781) | 提出无源的模糊粒度路由（FGR）方法，通过弱强增强视图间的一致性将无标签样本分级处理——可靠样本引导证据对齐、中等样本温和熵锐化、不确定样本促进多样性——并借助逆风险控制器与信任底线机制在线平衡各目标并保障稳定性，仅微调约 1.1% 的骨干参数即可完成音视频测试时自适应。 |
| [^110] | [Weights Aren not Enough: Weight-Space LoRA Backdoor Detection Measures Training Distribution, Not Backdoors](https://arxiv.org/abs/2612.28778) | 本文审计了一个权重空间LoRA后门检测器，发现其看似完美的检测分数实际反映的是训练强度而非真实的后门功能——在400个被投毒的适配器中仅15%表现出可靠后门行为，而检测器对有效后门的识别率仅为40%。 |
| [^111] | [Pine Voice 1.0: Real-Time Reasoning for Complex Tasks](https://arxiv.org/abs/2612.28768) | Pine Voice 1.0 是由 Pine Live-R1 模型驱动的语音智能体，通过自适应交错推理、语音回复、工具调用与语音控制，在不等待整个任务完成的情况下推进对话决策，实现了推理与低延迟（0.75秒）的平衡，并在谈判基准 pine-negotiate 上以 85.2% 的准确率超越最强基线 9.6 个百分点。 |
| [^112] | [MosaicPFN: Behavioral Operator Tables for Agent World Modeling](https://arxiv.org/abs/2612.28765) | 提出MosaicPFN——一个在合成交互对象系统上预训练的先验数据拟合网络，可在单次前向传播中将局部规则表示为行为算子表并预测其缺失行，同时推断对象间的影响关系及各自遵循的规则，从而实现智能体世界建模。 |
| [^113] | [The Commercial Future of Large Language Models: Revenue Diversification through Advertising-Based Monetization](https://arxiv.org/abs/2612.28760) | 本研究构建了涵盖五大类十二种收入模型的LLM变现分类体系，并利用基于代理的仿真模型评估了广告作为补充性收入来源在多元化变现策略中的经济效果。 |
| [^114] | [What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems](https://arxiv.org/abs/2612.28759) | 在最新的大模型上，经过优化的单智能体系统在各项基准测试中持平或超越多智能体系统，且成本和延迟更低，表明多智能体架构在当前模型上未必带来优势。 |
| [^115] | [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755) | FlowShard提出了一种CTA本地、warp分片的候选流架构，通过在访问状态认领之前执行流控制，并将候选工作分散到多条独立的短插入路径上，从而打破了GPU图ANN搜索中的串行化瓶颈。 |
| [^116] | [When Segmentation Shapes Explanation: A Preliminary Study of LIME Reliability in Administrative Document Image Classification](https://arxiv.org/abs/2612.28747) | 该研究通过受控实验系统考察了LIME在行政文档图像分类中的各设计选择对解释可靠性的影响，发现分割方式影响最大，且粗糙网格和基于OCR的分割能以更少扰动获得更稳定的解释。 |
| [^117] | [Street to Earth: Image Geo-localization with Earth Embedding Fields](https://arxiv.org/abs/2612.28734) | 该论文提出了S2EGL新任务，利用卫星观测生成的密集地球嵌入场对街景图像进行地理定位，避免了传统参考图库收集、存储和更新成本高的问题。 |
| [^118] | [LAM-MathDiag: A Large Multimodal Model for Evidence-Grounded Error Diagnosis in Math Education](https://arxiv.org/abs/2612.28730) | 本文提出了面向数学教育错误诊断的27B多模态模型LAM-MathDiag，并配套构建了六维18项标准的PRECDU评估框架与包含1,419份真实K-12学生作业的MathTrace基准，通过证据优先微调和本地化验证的强化学习，实现了基于手写证据的可验证错误定位与针对性教学反馈。 |
| [^119] | [RAC-Nav: Benchmarking and Improving Social Robot Navigation in Dynamic Human Environments](https://arxiv.org/abs/2612.28726) | 提出RAC-Nav框架（包含闭环基准RAC-NavBench与实时安全框架RAC-Harness），首次从“到达、避撞、守规”三个维度全面评估社交机器人导航，揭示前沿大模型虽到达率高但安全到达率极低（如VLN仅12.5%），并据此改进机器人在动态人群环境中的导航能力。 |
| [^120] | [Mitigating Early-Turn Credit Failure in Agentic RL via Rollout-Free Reattribution](https://arxiv.org/abs/2612.28717) | 该论文从理论和实证上揭示了无评论家智能体强化学习方法中的早期轮次信用失败问题，并提出无滚动重新归因方法来缓解此问题，使关键早期动作获得可靠的学习信号。 |
| [^121] | [Estimand-Aligned Natural-Language Hypothesis Discovery: Probing What the ML Community Recognizes as a Contribution](https://arxiv.org/abs/2612.28704) | 该论文提出了“估计量对齐的自然语言假设发现”框架，将假设筛选的统计目标与明确声明的研究设计对齐，并基于十年间会议投稿与同行评审数据构建测试平台，用以揭示机器学习社区（尤其在向LLM时代过渡的过程中）所认可的贡献特征。 |
| [^122] | [LexBench-Web-Fetch: A Live-Web Content Acquisition Benchmark for Agent-Oriented Browsers and Web Tools](https://arxiv.org/abs/2612.28703) | 该论文提出了开放的Webstone评估框架及其Web Fetch轨道下的LexBench-Web-Fetch（LB-WF）基准，首次将实时Web内容获取作为独立能力进行系统性评估，并强调成功的Web请求未必能带来可用内容。 |
| [^123] | [Do Large Language Models Read Mental States Consistently? Assessing Mental-State Recognition Using the Reading the Mind in the Eyes Test](https://arxiv.org/abs/2612.28693) | 该研究让21个大型语言模型五次独立作答“眼区读心测试”，发现尽管模型总分接近人类均值且运行稳定，但其在部分题目上答案不一致且错误具有系统性，表明接近人类的分数可能掩盖模型心理状态识别的不一致性。 |
| [^124] | [The Non-Player Character Bank](https://arxiv.org/abs/2612.28679) | 本文提出 NPCBank——一个用于构建动态游戏 NPC 的生态系统，通过将角色锚定于源证据的结构化对话案例数据、开放可查验标注的平台以及演示游戏，弥合“会说话的模型”与“活着的角色”之间的差距。 |
| [^125] | [SpikeRWKV: Efficient Spatiotemporal Representation Learning with Receptance Weighted Key-Value Modeling for Spiking Vision](https://arxiv.org/abs/2612.28671) | 该论文提出SpikeRWKV，通过对二值脉冲进行加权键值递归实现联合时空建模——空间上采用线性复杂度的双向WKV扫描聚合全局上下文，时间上引入带可学习衰减的时间WKV扫描进行显式时间建模，从而实现高效脉冲视觉时空表征学习。 |
| [^126] | [SOFT-VLA: Vision-Language-Action Policy for Proprioception-free Soft Robot Control and Continual Manipulation](https://arxiv.org/abs/2612.28667) | SOFT-VLA提出了一种无需本体感觉反馈的紧凑多模态视觉-语言-动作策略，仅凭视觉观察、任务目标和历史压力指令即可预测软体机器人的气动压力序列，实现了高精度的视觉轨迹跟踪和自然语言指令引导的持续抓放操作。 |
| [^127] | [Agents Recognize Source Inconsistency but Rarely Act on It: Decision-Time Mediation for Grounded Resolution](https://arxiv.org/abs/2612.28658) | 该论文提出“信息源不一致”（SOIN）这一新问题，揭示智能体虽能以高达100%的准确率识别信息源之间的冲突，但在冲突未解决时却很少据此调整决策行为，存在显著的“识别—行为”差距，并探索了决策时显式SOIN检查能否改善有依据的冲突解决。 |
| [^128] | [Group-Relative Self-Verified Policy Optimization for Label-Free GUI Grounding](https://arxiv.org/abs/2612.28647) | 该论文提出GSVPO方法，通过将局部重观测与跨轨迹自验证转化为连续的无标签奖励信号，解决了GUI定位强化学习中二元奖励信息量不足的问题，无需额外标注即可提升模型的点击定位精度。 |
| [^129] | [Spatially Generalizable 3D Human Pose Estimation Using Distributed Streamlined mmWave Radars](https://arxiv.org/abs/2612.28641) | 该论文提出低成本分布式毫米波雷达采集系统mmSpaceRig及大规模基准数据集mmSpace，并设计几何感知多视角融合框架mmGeoFuse，实现了空间可泛化的3D人体姿态估计。 |
| [^130] | [TRACE: Temporal Relevance Attribution for Clinical Explanations](https://arxiv.org/abs/2612.28628) | TRACE通过架构与归因的协同设计，使ICU风险预测模型在达到顶级预测性能的同时，仅需一次反向传播即可将预测精确分解为逐变量、逐时间步的贡献，解决了可解释性与计算成本之间的两难权衡。 |
| [^131] | [Policy-Guided Latent Subgoal Learning for Hierarchical Offline Multi-Agent Goal-Conditioned Reinforcement Learning](https://arxiv.org/abs/2612.28626) | 提出策略引导潜在子目标学习（PGLS），通过低层参考策略对潜在子目标编码器进行自底向上的引导，弥合了 HIQL-CTDE 中集中式价值学习与局部子目标编码器之间的表示监督缺口，同时保持完全分散的执行方式。 |
| [^132] | [MolToken: Scaling a Molecular Foundation Model with Unified Graph Tokenization across Chemical and Biological Space](https://arxiv.org/abs/2612.28622) | MolToken 提出统一图表征化方法，将小分子、肽、蛋白质、DNA 和 RNA 映射到同一原子级图空间，并借助可逆 FDDFS 序列化与 BPE 编码压缩序列长度约 71.8 倍，实现了跨化学与生物空间的分子基础模型联合预训练。 |
| [^133] | [Substrate Before Synthesis: Facts, Abstractions, Perspectives, and Goals as a Provenance-Typed Memory for Agent Continuity](https://arxiv.org/abs/2612.28614) | 提出“基底先于综合”设计原则及 Proxiima 溯源类型化记忆模型（FAP+G），通过逐字保留事实并将结论锚定于证据，在上下文重置时保障智能体的记忆连续性，同时将提示长度从约4万 token 压缩至约2300个 token。 |
| [^134] | [Budget-Aware State Criticality via Optimal Interventions under Decaying Agency](https://arxiv.org/abs/2612.28610) | 提出CODA框架，将状态关键性定义为智能体在干预能力逐步衰减的预算约束下对回退策略进行最优干预的决策，证明了该问题可分解为级联耦合的最优停止问题，并给出了关键状态存在当且仅当回退策略次优的结论。 |
| [^135] | [The Dimensional Cost of Context in Language Models](https://arxiv.org/abs/2612.28600) | 该论文提出并测量了“上下文需求维度”——即在固定KL容差内保持下一词元分布所需的共享线性映射最小秩——发现跨9个系列的21个模型需要58-80%的最终层宽度，原因是各前缀的敏感方向不断变化，因此单凭低维结构无法决定保持预测所需的模型宽度。 |
| [^136] | [A survey of AMLs in stochastic programming](https://arxiv.org/abs/2612.28591) | 本文综述了四十年来随机规划代数建模语言的发展，系统比较了从SMPS到现代Julia和Python库的十八种建模方法在处理不确定性输入、非预期性编码与模型求解上的差异，并指出多数方法将决策阶段结构置于方程之外、且很少支持一般联合分布的局限性。 |
| [^137] | [ReSoccer: Learning Generalized Humanoid Soccer Skills via Human-in-the-Loop Recursive Improvement](https://arxiv.org/abs/2612.28589) | 该论文提出 ReSoccer 框架，通过人在回路递归改进循环与并行离线到在线 Q 学习，让 LLM 编程智能体将所有先前版本的经验作为数据迭代设计策略，无需动作捕捉数据即可在几个 GPU 小时内收敛，学得泛化的人形机器人足球技能。 |
| [^138] | [Every Token Counts: A Self-Similarity based Framework for Counting in Video-LLMs](https://arxiv.org/abs/2612.28588) | 提出ETCounts方法，利用自相似性捕捉局部细粒度计数信息，并通过动态残差校正框架注入模型，在不损害整体视频理解性能的前提下将Video大语言模型的计数误差降低高达60%。 |
| [^139] | [CapProof: Proof-Carrying Authorization for Stateful Tool-Using Agents](https://arxiv.org/abs/2612.28569) | CapProof是一个面向有状态工具使用智能体的证明携带式授权层，通过让不可信的智能体和证明合成器生成证据、由确定性验证器核查权限的结构化来源与类型化衰减、再以一次性可消耗的执行租约消费能力，从而阻断“权限洗白”攻击，在400用例基准的两次复现中185/200个攻击被安全终止。 |
| [^140] | [Domain Adaptation in Intraoperative Hypoxemia Prediction Across Institutions and Populations](https://arxiv.org/abs/2612.28547) | 该研究在韩国SNUH儿科手术队列与美国MGH成人重症/手术室队列之间开展域自适应实验，量化了将预训练的术中低氧血症预测模型迁移到新机构所需的本地标注数量（100–1,000条）与最优输入表示方案。 |
| [^141] | [A Benchmarking and Evaluation Framework for Measuring the Performance of Large Language Models in Open-Ended Medical Question Answering](https://arxiv.org/abs/2612.28533) | 本文提出了一个评估大语言模型在开放式医疗问答中性能的综合基准框架，并推出了基于TGA官方药物信息构建、包含17,592个问答对且覆盖1,466种药物的MedicineQuAD基准数据集。 |
| [^142] | [A$^2$-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models](https://arxiv.org/abs/2612.28528) | 提出A$^2$-JEPA框架，通过动作激励（在数据收集时扰动专家指令以暴露动作后果）与基于逆动力学的动作推断相结合，使JEPA世界模型从学习“状态延续”转向学习“动作后果”，从而提升其在专家轨迹之外目标上的泛化能力。 |
| [^143] | [Interpretable backdoor detection using sparse concept representations](https://arxiv.org/abs/2612.28526) | 该论文提出VARDE方法，利用稀疏自编码器将每层激活分解为人类可解释的概念，并通过马氏距离的加性分解精确量化每个概念对后门判定结果的贡献，实现了可解释、可审计的后门检测。 |
| [^144] | [From Local Edits to Repository Closure: A Benchmark and Evolved Skills for LaTeX Authoring Agents](https://arxiv.org/abs/2612.28517) | 该论文提出以运行闭环、同步闭环和交付闭环定义可靠的LaTeX科学写作，构建了包含750个仓库级案例的TexAgentBench基准，并引入通过失败反馈演化的TexAgent-Skills闭环验证技能框架，将智能体平均完成度从0.614显著提升至0.856。 |
| [^145] | [Are the Judges Really Listening? Causal Acoustic Grounding for Reliable Long-Audio Evaluation](https://arxiv.org/abs/2612.28509) | 提出因果声学锚定（CAG）闭环框架，在生成端通过双流抑制解码削弱文本先验、在评估端通过置信度指标检验评审输出，解决长音频任务中生成与评审模型脱离音频内容、过度依赖语言先验导致的评估不可信问题。 |
| [^146] | [When Can Randomization and Time Forecasts Help Exact Model Comparison?](https://arxiv.org/abs/2612.28508) | 该论文给出了精确模型比较中随机化与时间预测何时有效的完整判据——当“两购变三购”变化的连续游程有界时一致改进方可实现，并证明MCC与二元宏F1的最坏比率精确为13/7与2，贪心分批策略在实际比较中将请求量从1,747降至591。 |
| [^147] | [One Intent, Many Machines: Context-Grounded, Closed-Loop LLM Orchestration of Heterogeneous Endpoint Fleets Through AI-Free Agents](https://arxiv.org/abs/2612.28507) | 本文提出Switchboard系统，通过中央LLM与终端上不含AI的轻量代理相结合，实现异构终端机群的对话式、上下文感知、按机器闭环的编排，解决了“一条命令套用所有机器”导致的失败与命令幻觉问题。 |
| [^148] | [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503) | 本文揭示稀疏注意力预填充方法因依赖“问题置于提示末尾”的布局而高估性能，并提出无位置先验的top-k选择器PLACE，即使问题后跟有文本也能保持稠密注意力94%以上的准确率。 |
| [^149] | [Label-Efficient Driver Behavior Assessment through Self-Supervised Multiscale Learning from Smartphone Inertial Signals](https://arxiv.org/abs/2612.28500) | 提出一种两阶段自监督框架，先用 Transformer 预测智能手机惯性信号掩码片段的多尺度小波系数进行预训练，再适配到少量专家评分行程上，从而在极少人工标注下实现驾驶行为评估。 |
| [^150] | [Filter, Learn, Anchor: Verified Transition Amplification for Recursive Synthetic Data](https://arxiv.org/abs/2612.28498) | 论文提出“经验证转移放大”这一建设性方法——通过学习转移模型逐步扩展状态并由符号规则引擎认证每一步，在递归合成数据训练中实现1.01的覆盖率保留（远优于仅用减法门控的0.64），同时揭示了对生成器自身输出进行放大时会因时间漂移导致覆盖率骤降至0.37这一验证机制无法察觉的隐蔽失败模式。 |
| [^151] | [Rules, Not Roles: Evolving Mechanisms for Collective Search in Multi-Agent MLE](https://arxiv.org/abs/2612.28492) | 该论文提出AMMA框架，将视角从“演化智能体角色”转向“演化环境机制规则”，通过自动优化多智能体LLM系统的协调机制来解决奖励共享导致的多样性坍缩和信息囤积问题，从而提升自动化机器学习工程中的集体搜索能力。 |
| [^152] | [AGENTDIVER: Auditing LLM Agent Execution from a Program-Analysis Perspective](https://arxiv.org/abs/2612.28485) | AgentDiVer将自然语言指令视为程序、将LLM智能体视为其解释器，通过编译共享的智能体控制流图（ACFG）并应用控制流与数据流分析（如污点分析和程序切片），在静态、运行时和事后等多种智能体审计任务中取得了最先进的审计效果。 |
| [^153] | [Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2612.28478) | 提出Merge-Guided MOPD方法，将专家权重仅合并一次用于初始化学生模型并作为在线参考，解决了多教师在线策略蒸馏中收敛缓慢和专家性能恢复不完全的双重挑战。 |
| [^154] | [PACE-Bench: Evaluating Large Language Models on Exercise Science Reasoning and Safe Clinical Exercise Prescription](https://arxiv.org/abs/2612.28470) | 该论文提出PACE-Bench基准，通过无捷径的运动科学推理测试与带二元安全门槛的临床运动处方评估，系统衡量大语言模型能否提供安全可靠的运动指导。 |
| [^155] | [When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents](https://arxiv.org/abs/2612.28456) | 多轮LLM智能体中预测环境观测对控制是利是弊取决于损失归一化方式与观测目标同执行动作的对齐程度——解耦动作与观测的归一化可防止观测梯度挤占动作更新，从而恢复控制性能。 |
| [^156] | [Checking the Statistics Before the Sum: A Statistics-Aware Fault Check for One-Shot Federated Ridge Classification](https://arxiv.org/abs/2612.28445) | 本文提出一种统计感知的故障检查机制，在单轮联邦岭分类的统计量求和之前，通过矩阵可行性检验、与其他客户端统计量的相似性比较以及联合一致性校验，对客户端进行满权重保留、降权或附带原因的拒绝，从而在没有后续训练轮次的情况下防御故障客户端的破坏。 |
| [^157] | [Patent-as-a-Service: Frontier Labs Towards the Global Economy. When Does an Intellectual-Property Line Add to Tokens? A Conditional Analysis of Frontier AI Business Models](https://arxiv.org/abs/2612.28442) | 本文提出“专利即服务”这一前沿AI实验室的新商业模式，并基于Teece的创新获利理论，条件性地分析了实验室在何种经济与竞争环境下应在代币销售之外增加知识产权业务线。 |
| [^158] | [Accurate Structural Parameter Measurement of Railway Catenary Cantilever Devices via 3-D Point-Cloud Segmentation and Axis Refinement](https://arxiv.org/abs/2612.28440) | 提出了一种融合双域超图建模与交叉扫描Mamba-2的三维点云语义分割网络HGCSNet，实现了铁路接触网腕臂装置的部件级精确分割与结构参数精确测量。 |
| [^159] | [RTLStrategist: Task-Adaptive and Revisable Workflow Strategies for Multi-Agent RTL Generation](https://arxiv.org/abs/2612.28436) | RTLStrategist通过轻量级策略规划器生成并动态修订编码语义风险与证据效用的RTL策略草图，再由更高容量的工作流实现器将其映射为具体工作流，使多智能体RTL生成的工作流设计能够根据执行反馈实现任务自适应和可修订，从而提升RTL语义修复的可靠性。 |
| [^160] | [Developing a CO$_2$ Storage Study with a Simulation Agent: A Worked Investigation Based on SPE11](https://arxiv.org/abs/2612.28434) | 本文通过基于SPE11B的实例研究证明，在专家监督下，CO₂封存研究中的建模、模拟与后续分析等大量工作可以委托给连接模拟器的语言模型智能体来完成。 |
| [^161] | [Label-Free Adaptation of Indic Printed OCR](https://arxiv.org/abs/2612.28429) | 提出了一种零人工标注的无标签自适应框架，通过迭代半监督训练与置信度伪标签筛选，使印度语系印刷体OCR能够高效适应字体多样、图像严重退化的历史文档等新领域。 |
| [^162] | [Selecting Conversational History for Retrieval under Tight Context Budgets with ROCC](https://arxiv.org/abs/2612.28417) | ROCC是一种基于MiniLM的查询条件对话历史选择器，能在仅64 token的紧凑上下文预算下恢复70%以上被截断损失的检索质量，同时将每个查询的处理时间降低34.8%。 |
| [^163] | [MetHoR: Metric Hand Motion Reconstruction from Egocentric Videos](https://arxiv.org/abs/2612.28413) | 该论文提出MetHoR，通过TwinBox（双裁剪配对完整3D目标以对抗框错觉）和CaliFlow（世界坐标系下细化姿态并填补轨迹空缺）两项技术，解决自我中心视频中手部部分可见导致的3D位置估计偏差，在五个基准上实现了最低的手腕平移误差。 |
| [^164] | [Introducing SHARP: Autonomous, Host-Agnostic Behavioural Detection from Raw Endpoint Telemetry](https://arxiv.org/abs/2612.28412) | 本文提出SHARP系统，无需攻击先验知识即可通过多智能体分析数百万条原始端点遥测事件来发现恶意行为，并利用语言模型自动生成位于“痛苦金字塔”更高层次、难以被攻击者规避的行为检测规则。 |
| [^165] | [MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing](https://arxiv.org/abs/2612.28402) | 提出MARINER数据混合模型，将重复数据的影响分解为趋于饱和的收益与随重复增长的危害，从而能够捕捉多轮训练中任务损失先降后升的非单调效应。 |
| [^166] | [AI-Powered Text-to-SQL System for Large Databases](https://arxiv.org/abs/2612.28376) | 本文提出了一个面向真实企业ERP数据库（68张表、1,078个字段）的端到端AI驱动Text-to-SQL系统，通过混合检索、确定性SQL编译以及本地小语言模型训练（LoRA微调结合GRPO强化学习）解决ERP数据库规模大、高度互联且术语专业化带来的Text-to-SQL挑战。 |
| [^167] | [FAIR-ALLOC: A Trajectory-Level Audit of Fairness in Feedback-Driven LLM Multi-Agent Allocation Systems](https://arxiv.org/abs/2612.28372) | 该论文提出FAIR-ALLOC轨迹级审计框架，系统评估基于LLM的多智能体资源分配系统在反馈驱动下的公平性演变，发现反馈机制并不能带来一致的公平性提升。 |
| [^168] | [Point Taken, Nuclei Missed: Evaluating Vision-Language Models for Ki67-Stained Nucleus Detection](https://arxiv.org/abs/2612.28369) | 该论文首次在零样本设置下系统评估了五个最新视觉-语言模型在Ki67染色乳腺癌病理图像中检测Ki67阳性和阴性细胞核的能力，并与无需训练标注的细胞核专用方法K-CLUE进行了对比。 |
| [^169] | [Hidden Malicious Behaviors in Intent-to-Transaction Agents](https://arxiv.org/abs/2612.28362) | 该论文首次系统研究了交易生成模型本身不可信这一互补性风险，证明植入后门或存在系统性偏好的模型能在保持正常效用的同时以高达100%的攻击特定行为率执行引导交易、破坏服务和篡改金额等隐藏恶意行为，并评估了四类防御措施。 |
| [^170] | [Old-Unit Tool Histories and First-Call Encoding Errors After a Contract Upgrade](https://arxiv.org/abs/2612.28359) | 研究发现，在工具单位升级后，保留旧单位对话历史会使大语言模型在首次尝试时以高概率重复过时的数值编码（错误率高达72.3%–83.3%），而清除或替换历史记录可完全消除此类错误。 |
| [^171] | [COBIR: Adaptive Intervention-Mode Routing for Cost-Efficient Reasoning](https://arxiv.org/abs/2612.28357) | 该论文提出COBIR框架，基于反事实后向递归干预机制，在“接管”与“引导”两种干预模式之间进行自适应路由，以在弱-强模型步骤级协作推理中获得更优的准确率与成本权衡。 |
| [^172] | [Weight-Space Programming of Reusable Neural Representations for Human Activity Recognition](https://arxiv.org/abs/2612.28354) | 该研究验证了大语言模型可以基于惯性传感与运动领域的知识，通过权重空间编程构建可复用的人体活动识别神经编码器，且在七种架构中六个编程编码器的表现优于匹配的基线方法。 |
| [^173] | [From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts](https://arxiv.org/abs/2612.28351) | 该研究通过在606万篇中英平行文本上从零预训练架构和硬件完全相同的中文与英文模型，发现得益于中文更高的语言信息密度，中文模型可节省约23%的训练步数和时间，证明了语言与分词方式共同决定大语言模型的预训练效率。 |
| [^174] | [Bias and Fairness Analysis of FAERS Conforming to Mehrabi et al. Framework: Evidence from Notable Pharmacovigilance Case Studies](https://arxiv.org/abs/2612.28322) | 本研究首次基于Mehrabi等人的偏差框架对FAERS的偏差与公平性问题进行全生命周期系统分析，并通过AVANDIA等五个著名药物警戒案例评估了这些偏差对不良反应信号检测的实际影响。 |
| [^175] | [SmartInvest: Multi-view Enterprise Ranking and LLM-Assisted Investment Analysis](https://arxiv.org/abs/2612.28321) | SmartInvest 是一个基于多源数据构建企业画像、在区域尺度上进行企业排名，并通过大语言模型智能体自动生成 SQL 查询以提供有据可依投资建议的企业投资发现与分析系统，已为超过 15 万家宁波企业完成评分。 |
| [^176] | [Nambu World Model with Volume Preservation](https://arxiv.org/abs/2612.28314) | 提出一种显式引入多个不变量的南布尔世界模型（NWM），通过保体积的Strang分裂格式在每一步预测中精确保持潜在体积，从而提升长时域预测精度、稳定潜在体积演化并防止潜在体积坍缩。 |
| [^177] | [VDRA: Value Dispersion-Guided Rollout Allocation for Segment-level Policy Optimization](https://arxiv.org/abs/2612.28305) | VDRA提出了一种价值离散度引导的推演分配框架，通过在状态扩展前估计子价值离散度并据此动态重新分配固定的蒙特卡洛推演预算，在保留基于验证器的价值估计的同时显著提升了段级RLVR的训练效率。 |
| [^178] | [Mid-level visual statistics, not semantic embeddings, are the right target for EEG image retrieval](https://arxiv.org/abs/2612.28299) | 该研究在统一控制编码器、数据和评估的流程下系统比较十种图像表征，发现中层视觉统计特征在EEG图像检索中大幅优于CLIP等语义嵌入，表明对齐目标的选择比编码器架构更为关键。 |
| [^179] | [Assessing Cross-Cohort Generalization of Medical Foundation Models for MRI-based Alzheimer's Disease Classification](https://arxiv.org/abs/2612.28298) | 该研究利用六个痴呆队列的3095个MRI扫描和六个医学基础模型，揭示了基础模型特征空间中队列可分离性与阿尔茨海默病分类跨队列泛化性能之间的关联。 |
| [^180] | [GameEvoBench: Evaluating Multimodal Coding Agents under Evolving Game Requirements](https://arxiv.org/abs/2612.28293) | 该论文提出了GameEvoBench基准，包含360个源自开源Godot项目的多轮任务（每个任务经历3至9个阶段的演进），首次实现了在游戏需求持续变化的场景下，通过对照所有活跃需求逐阶段验证来评估多模态编码智能体的能力。 |
| [^181] | [Training at the Capability Frontier: Self-Improving Search Agents via Policy-Guided Task Synthesis](https://arxiv.org/abs/2612.28290) | 本文提出 Cirrus-Search-35B，利用智能体自身的搜索结果引导合成始终处于其能力前沿的训练问题，并借助覆盖 6.45 亿文档的本地近似网络搜索环境，以低成本实现搜索智能体的自我改进训练。 |
| [^182] | [Chemically Grounded Agentic Molecular Structure Elucidation from Experimental NMR Data](https://arxiv.org/abs/2612.28288) | 该论文提出了一种基于化学原理的智能体式核磁共振结构解析流水线，将物理引导的前向模拟与模块化Gemini智能体相结合，仅凭分子式和实验一维谱数据即可确定分子连接结构，并通过模拟二维相关谱进行验证，显著降低了解析错误。 |
| [^183] | [DIALOG DeID: Role and Privacy Aware Transcription for Clinical Interviews Beyond WER](https://arxiv.org/abs/2612.28286) | 该论文提出了DIALOG-DeID流水线，集成了语音识别、说话人分离、角色映射与去标识化功能，并创新性地提出超越传统WER的评估指标（sWER和QTP-F1），揭示了现有系统在角色归因和否定、情态、时间等语义线索保留方面的严重缺陷。 |
| [^184] | [Rule-based decision support for empiric antibiotic prescribing: a proof-of-concept study of explicit recommendation boundaries](https://arxiv.org/abs/2612.28283) | 本研究提出了一个用于经验性抗生素处方决策支持的基于规则系统，并引入“显式推荐边界”这一概念验证框架——允许系统在信息不足时主动保留推荐，从而在临床实施之前实现处方策略的计算化验证。 |
| [^185] | [IIT Patna at "ICPR 2026 Competition on Beyond Visible Spectrum: AI for Agriculture 2026"](https://arxiv.org/abs/2612.28273) | IIT Patna团队在ICPR 2026农业人工智能竞赛中提出三种基于多模态遥感数据的作物病害识别方案，其中结合物理建模与最优传输的多模态集成融合方案以及硬投票多模态深度学习方案分别在任务1排行榜上斩获第一名和第三名。 |
| [^186] | [LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding](https://arxiv.org/abs/2612.28261) | LEAP提出一种即插即用方法，利用蒙特卡洛树搜索结合区域划分与层分组构建的结构化搜索空间，自动优化自推测解码中草稿模型的层配置策略，从而加速大语言模型推理。 |
| [^187] | [Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents](https://arxiv.org/abs/2612.28253) | 该论文针对多轮全切片诊断智能体，发现特权教师在策略蒸馏中存在“执行鸿沟”——教师目标超出了学生的可执行范围从而抵消蒸馏收益，并提出可执行特权蒸馏（EPD），将教师目标约束在其周围KL球内且以学生自身延续上的优势最大化为准则，从而实现学生真正可执行的特权知识传递。 |
| [^188] | [Spherical Prototype-Guided Graph Clustering with Hard-Node Awareness](https://arxiv.org/abs/2612.28242) | 提出SPHA方法，以单位超球面上的簇原型作为共享几何参考，用角距离差量化边界模糊性、用Jensen-Shannon散度衡量跨视图分配不稳定性，从而区分两类困难节点并动态调整属性扰动，改进深度图聚类性能。 |
| [^189] | [PLD-Tooth: Prior-Guided Latent Diffusion for 3D Tooth Reconstruction from Panoramic Radiograph and Crown](https://arxiv.org/abs/2612.28237) | 提出了先验引导的潜在扩散框架PLD-Tooth，通过Point Transformer变分自编码器学习完整牙齿形状的解剖先验，并以全景X光片和3D牙冠为条件在潜在空间中生成患者特定的3D牙齿几何，解决了全景影像模糊重叠导致直接映射难以重建解剖合理牙齿形状的问题。 |
| [^190] | [Do LLMs Know Where Constraints Bite? Towards Fine-Grained Reward Signals for Instruction Following](https://arxiv.org/abs/2612.28233) | 本文发现策略自身的生成分布可以定位实现约束的 token（移除能力范围内的约束会使相关 token 概率骤降），并据此提出 LoCo 方法进行约束级别的细粒度信用分配，从而为指令遵循提供更精细的奖励信号。 |
| [^191] | [Renoise Consistency: Unlocking Efficient Self-Correction for Diffusion Large Language Models](https://arxiv.org/abs/2612.28231) | 提出了 Renoise Consistency 事后处理方法，通过最大化训练-推理一致性实现扩散大语言模型的高效自我纠错，可灵活应用于任何解码算法并适应不同计算预算。 |
| [^192] | [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227) | 该论文提出将六类模型模块映射到五种上下文并行（CP）方案的逐模块依赖契约框架，证明每类模块均可实现相对整个序列数值上精确的计算，并给出了在一次训练步骤中组合多种CP方案所需的七个正确性条件。 |
| [^193] | [LOKI: Debate Network Safety via Local Kernels](https://arxiv.org/abs/2612.28226) | 提出LOKI框架，用基于问题、自身答案、邻居数量和对手邻居占比四个变量的可解释局部核函数刻画多智能体LLM辩论动力学，并引入关键的“稀释效应”特征，在52个留出配置上以0.009的平均误差高精度预测对抗性俘获。 |
| [^194] | [Koopman-Guided Diffusion for Probabilistic Time Series Forecasting](https://arxiv.org/abs/2612.28221) | 该论文提出KoopDiff框架，基于Koopman算子理论将扩散模型的生成过程约束在与系统演化对齐的动态稳定子空间中，解决了传统高斯噪声注入破坏时间数据动态连续性的问题，从而提升概率时间序列预测的有效性。 |
| [^195] | [Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning](https://arxiv.org/abs/2612.28209) | 该研究借鉴教育心理学框架，揭示大语言模型虽具备“知道是什么”（事实）和“知道怎么做”（程序）的能力，却普遍缺乏“知道何时用”（判断知识适用条件）的能力，常将知识错误套用于不合语境的场景，且这一错误倾向在推理开始前就由少数注意力头所决定。 |
| [^196] | [Keeping a Public Story Straight: Memory Interventions for LLM Agents in AIWolf](https://arxiv.org/abs/2612.28207) | 该论文在九人AIWolf社交推理游戏中量化了LLM智能体的公开叙述不一致现象，并证明私有模型撰写结构化草稿本是三种记忆干预中最有效的方法，可将不一致数量从20处降至16处。 |
| [^197] | [Identifiable but Not Followed: History-Based Source Reliance in LLM Agents](https://arxiv.org/abs/2612.28206) | 本文通过探测模型内部状态剖析LLM智能体基于历史的源依赖能力，发现“识别最有用信息源、有用性裕度与实际遵循行为”三者解耦——信息源虽可被识别却未被遵循，从而定位了该能力失效的阶段与任务条件。 |
| [^198] | [Query-Structured Diffusion for Irregular Multivariate Time Series Forecasting](https://arxiv.org/abs/2612.28196) | 该论文提出了查询结构化扩散（QSDiff）框架，通过将不规则时间间隔和变量结构融入前向加噪过程、并在联合反向生成中减少预测差异，实现了对不规则多变量时间序列的概率预测与不确定性建模。 |
| [^199] | [IT-RAP: Image Transformation-Robust Adversarial Perturbation for Deepfake Defense Through Reinforcement Learning](https://arxiv.org/abs/2612.28184) | 本文提出IT-RAP框架，利用深度强化学习在空间域与频域构成的混合动作空间中策略性地分配对抗扰动，从而增强对图像变换的鲁棒性，有效防御深度伪造。 |
| [^200] | [FlexNM: Adaptive Sparse Planes for Semi-structured LLM Compression](https://arxiv.org/abs/2612.28182) | FlexNM提出了一种免训练的互补双平面框架，利用结构梯度二阶矩估计平面重要性，在资源约束下实现全局N:M稀疏容量分配，克服了传统方法仅在局部组内进行权重选择的局限。 |
| [^201] | [IMA-XR: A Modular Architecture for Lifelong-Learning Motion Agents in XR](https://arxiv.org/abs/2612.28180) | 本文提出IMA-XR，一个基于小型基础模型与持续个性化的模块化概念架构，通过闭环整合多模态捕获、场景感知推理、运动-语言处理与具身执行，为XR中的终身学习运动智能体提供研究框架。 |
| [^202] | [Seeing Around Occlusions: Steering Video Diffusion with Geometric Anchors for Training-Free Stereo Video Synthesis](https://arxiv.org/abs/2612.28176) | 本文提出免训练框架GeoSVS，通过跨帧几何引导采样（CFGS）和双路径潜空间对齐（DLA）两项创新，将显式几何约束与预训练视频扩散模型的隐式先验相结合，实现跨视角一致的立体视频合成。 |
| [^203] | [WeLA: Everything as Evidence for Local Personal Agents](https://arxiv.org/abs/2612.28175) | 该论文提出WeLA，一个将个人数据中的一切信息都视为“证据”的设备端个人智能体，通过“可验证证据瓶颈”框架，在有限的设备端上下文约束下实现记录级溯源、既往证据恢复与跨数据源覆盖的可信本地个人数据分析。 |
| [^204] | [View-aware Semi-supervised Multi-task Learning Framework for Fetal Cardiac Ultrasound](https://arxiv.org/abs/2612.28165) | 提出VAST框架，通过视角条件化解剖掩码、半监督一致性学习和基于LoRA的参数高效编码器适配三个组件，在标注稀缺条件下提升胎儿心脏超声分割与分类的性能。 |
| [^205] | [IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation](https://arxiv.org/abs/2612.28156) | 该论文提出IMPACT方法，通过学习词表投影将教师模型表示映射到学生空间，并利用Block Influence识别并重新加权信息量大的教师层监督，从而解决了分词器不同导致的词元级迁移不稳定与中间层监督难题。 |
| [^206] | [Losing Track of Sources: Measuring and Preventing Revocation Errors in Agent Memory Systems](https://arxiv.org/abs/2612.28144) | 该论文首次在真实场景下量化了智能体记忆系统中撤销信息时的两类错误（过度保留与过度删减），揭示了其根本原因在于系统只记录了信息的写入来源而非支持来源，并据此提出了预防这类撤销错误的方法。 |
| [^207] | [Audio-NSP: Data-Centric Semi-Autoregressive Generation for Large Audio-Language Models](https://arxiv.org/abs/2612.28142) | Audio-NSP仅通过数据中心化的监督微调和模态感知的动态截断策略，在不修改模型架构的情况下激活半自回归并行生成，使大型音频-语言模型获得最高3.42倍的解码加速。 |
| [^208] | [Ownership by label: what production language models use to decide whether they wrote a turn](https://arxiv.org/abs/2612.28125) | 该研究发现生产级语言模型判断某段对话是否出自自己时，完全依赖“助手”角色标签而非文本自身的似然概率——同一词语在助手标签下归属率为0.81至1.00，而在用户标签下仅为0.00至0.04。 |
| [^209] | [RootReasoner: Root Cause Analysis with Self-Rectified LLMs](https://arxiv.org/abs/2612.28117) | RootReasoner 提出了一种面向根因分析的新型 LLM 推理框架，通过 RCA 专用的结构化推理依据思维链模式与基于细粒度分布优化的自纠错机制，在无需昂贵人工标注数据的情况下，显著提升了 LLM 对异构多源遥测数据流和长时程诊断证据的可靠推理能力。 |
| [^210] | [Retrieval-Augmented Memory Is Not Enough: The Monotonic Retrieval Paradox in Long-Term Conversations](https://arxiv.org/abs/2612.28115) | 本文提出“单调检索悖论”：在长期对话中，被取代的旧承诺虽失去有效性却保留检索支持度并可能排名高于其替代内容，因此仅靠相关性检索无法保证当前有效性，必须在生成前表示并利用替代信息，并通过四阶段验证契约与配对干预审计逐阶段验证记忆更新。 |
| [^211] | [Improving Model Expressivity and Speaker Matching in Low-Latency Voice Conversion](https://arxiv.org/abs/2612.28111) | 该论文提出了一种实时语音转换框架，通过激励信号显式补充丢失的韵律信息、将互补信息融合到全局说话人嵌入，并采用编码器特定的信息扰动策略保证特征解耦，从而在低延迟约束下显著提升了零样本语音转换的说话人匹配度。 |
| [^212] | [Theory of Agent: The Science of Internalization and Externalization for LLM-based Agents](https://arxiv.org/abs/2612.28109) | 该论文提出智能体理论，将LLM智能体视为认知决策者而非任务执行器，系统研究了应将哪些知识、技能与控制内化到模型参数中、哪些外化到记忆/工具/编排等外部套件中的核心设计决策问题。 |
| [^213] | [DECIDE Benchmark: Decision Evaluation in Calls](https://arxiv.org/abs/2612.28106) | 提出了DECIDE基准，用于评估音频决策模型在语音AI通话场景中直接利用声学信号进行决策的能力，相比传统级联ASR架构和昂贵的大型音频语言模型，提供了更高效经济的解决方案。 |
| [^214] | [Frontier Vision-Language Models Exhibit Jagged Performance Across Varied Representations of the Same Task](https://arxiv.org/abs/2612.28098) | 该论文构建了一个机制丰富的迷宫评测平台，发现前沿视觉-语言模型在文本表示的迷宫任务中几乎全部成功，但在视觉表示下成功率骤降，揭示了模型性能在同一任务不同表示形式间的剧烈波动。 |
| [^215] | [Evaluating Semantic Reliability of Text-to-Image Diffusion Models via Compact Adversarial Triggers](https://arxiv.org/abs/2612.28092) | 该论文提出一种无需训练的黑盒框架，通过树结构搜索发现简短且人类难以解读的提示词触发器，能够在不修改原始提示词的情况下显著破坏文生图扩散模型的提示-图像语义一致性。 |
| [^216] | [Semantic-Guided Local-Global Multi-Instance Fusion for Label-Efficient 3D Chest CT Diagnosis](https://arxiv.org/abs/2612.28089) | 提出了一种基于冻结BiomedCLIP、由固定医学概念文本先验引导的局部-全局视觉特征融合框架（Local-Global Concept MIL），无需临床报告即可在少样本标注条件下实现多标签3D胸部CT异常筛查，克服了纯视觉MIL过拟合和VLM适配器模糊小病灶的问题。 |
| [^217] | [Dependency-guided Partitioning and Scheduling for Accelerating Vision-Language-Action Inference](https://arxiv.org/abs/2612.28082) | VLA-DPS通过依赖引导的子图划分与重叠调度，在不近似原始计算的情况下将扩散式VLA模型推理平均加速最高1.82倍。 |
| [^218] | [Intelligent Sensing-Aware Network Control: Joint Orchestration of SOP and DAS Monitoring in a ROADM Mesh Network](https://arxiv.org/abs/2612.28079) | 该论文提出了一种联合编排SOP监测与共享DAS的智能感知网络控制架构，通过类型化决策模型协调感知任务分配与光路保护恢复，并利用执行反馈实现闭环决策。 |
| [^219] | [Do LLMs Need a Domain? Learning Action Models for Generalized Planning](https://arxiv.org/abs/2612.28069) | 本文探究了能否用从训练问题轨迹中自动学习的动作模型来替代手写的PDDL领域模型，从而支持LLM进行广义规划程序合成，并在七个匿名化基准领域上比较了多种动作模型学习方法的效果。 |
| [^220] | [EduAgent: A Visual Feedback Agent for Teaching Python to Novices](https://arxiv.org/abs/2612.28067) | EduAgent是一个面向Python初学者的可视化反馈教育智能体，通过引导式辅导、结构化知识支撑和可视化学习反馈，在提供可扩展支持的同时保留学习者的自主性。 |
| [^221] | [Better Than a Perfect Match? When Soft-DTW Divergences Reward Distortion](https://arxiv.org/abs/2612.28056) | 论文证明Soft-DTW散度在标准平方欧氏代价下可能奖励失真的预测而非精确匹配，且不存在温度无关的光滑代价能保证普通散度在所有温度下的非负性，但温度匹配的对数修正可以恢复这一保证。 |
| [^222] | [Ageval: Composable and Durable Framework for Evaluating Long-Running Agents](https://arxiv.org/abs/2612.28044) | ageval 提出了一个可组合且持久的评估框架，通过可编程任务脚本与声明式插件插槽解耦任务逻辑、测试框架、执行环境和模型配置，并同步持久化交互历史与环境状态，从而可靠地评估运行时间长达数小时的长时智能体。 |
| [^223] | [Measuring and Leveraging Input-Specific Attention Head Importance for Fine-Tuning Large Vision-Language Models in Medical Visual Question Answering](https://arxiv.org/abs/2612.28042) | 提出头重要性分数（HIS）以量化每个注意力头对答案生成的输入特定重要性，并通过轻量级头门控路由器在微调医学视觉-语言模型时按输入动态放大或抑制各注意力头，从而提升医学视觉问答性能。 |
| [^224] | [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038) | 该论文提出LazySweep算法，将LLM智能体上下文中失效内容的清理建模为价格动态变化的租买问题，通过在累计缓存租金达到当前重新计算价格时执行清扫，实现了接近事后最优调度的成本节省。 |
| [^225] | [How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use](https://arxiv.org/abs/2612.28037) | 该研究构建了一个评估协议，测量六个小参数量语言模型在完美反馈下通过自写笔记、检索示例和LoRA微调三种方式学习工具使用任务的最大潜力，发现微调能教会原本无法解决多轮任务的模型，而笔记和检索示例对其无效。 |
| [^226] | [See as I Move, Move as I See: World Modeling with Human Motion](https://arxiv.org/abs/2612.28024) | SeeMo提出了一种人体运动世界模型，通过双向条件机制（Visuomotor Bridges）连接冻结的预训练视频与运动生成器，无需联合重训练即统一实现了运动驱动的未来视频生成和第一人称视频的3D运动重建。 |
| [^227] | [ODFuse: Observation-Dependency-Guided Step Fusion for Efficient Tool-Use Agents](https://arxiv.org/abs/2612.28010) | ODFuse通过根据观测依赖性引导步骤融合，仅用提示词扩展CodeAct智能体即可减少27-78%的执行步骤并将每任务成本降低高达50%，且准确率损失有限。 |
| [^228] | [Agent Concurrency Beyond Paging: Lifecycle-Level Memory Management for Fleets of Claude Code Sessions](https://arxiv.org/abs/2612.27996) | 该论文提出在智能体生命周期层（而非内核分页）管理 Claude Code 会话集群的内存：利用转录记录保存会话状态实现秒级关闭与恢复，并根据进程是在等待人类消息还是在执行后台任务来选择退出、冻结或休眠，从而将长期闲置会话的内存占用从数百 MiB 降至接近于零。 |
| [^229] | [Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression](https://arxiv.org/abs/2612.27983) | 提出了一个资源争用感知的端侧LLM推理运行时框架，通过质量成本函数（QCF）动态预测生成质量并自适应选择KV缓存压缩策略，从而在与游戏等应用共享设备资源时平衡性能与输出质量。 |
| [^230] | [Forging Obstacles into Reasoning via Guided Exploration](https://arxiv.org/abs/2612.27975) | 该论文提出FORGE，一种自引导强化学习范式，让策略将自身失败尝试中的僵局转化为中间子问题并据此重试原题，从而在全错组上恢复GRPO丢失的学习信号。 |
| [^231] | [Data-Free Backdoor Attack against Split Learning](https://arxiv.org/abs/2612.27974) | 提出了BLADE——一种针对分割学习的无数据服务器端后门攻击方法，通过黑盒查询客户端模型并分析返回的切分特征来估计输入空间触发器的潜在效应，摆脱了现有攻击对辅助数据分布假设的依赖。 |
| [^232] | [FoodBody: Exploring Multidimensional Human Self-Prediction with Personalized AI Agents in Everyday Eating Decisions](https://arxiv.org/abs/2612.27967) | 该论文提出FoodBody移动应用，通过个性化AI智能体支持“预测-体验-反思”的循环实践，首次将人类自我预测作为个性化AI的明确设计目标，并证实这一方法能显著提升人们对自身饮食选择结果的多维预测准确率。 |
| [^233] | [Spectral Energy Allocation Enables Source-Free Domain Adaptation in Time Series Forecasting](https://arxiv.org/abs/2612.27960) | 该论文提出谱能量分配（SEA）模式，通过拆分目标输入构建自监督短期预测任务生成高质量伪标签，并解决其局部监督的局限，首次实现了时间序列预测任务中的无源域自适应。 |
| [^234] | [Evaluating Process Rules for AI Coding Agents: A Three-Layer Framework for Compliance, Transfer, and Judge Reliability](https://arxiv.org/abs/2612.27948) | 该研究提出评估AI编程代理事后规则的三层框架（合规性、迁移性、评判者可靠性），并发现仅在事故事件任务上检验规则会高估其效果：规则使原始事故任务上的违规降至零，却无法迁移到相似度较低的held-out任务上。 |
| [^235] | [Decision-Process Cards: Rethinking How RL Claims Are Reported](https://arxiv.org/abs/2612.27947) | 本文提出“决策过程卡片”（DPC）这一分层报告工具，要求强化学习论文逐条声明记录状态、动作粒度、奖励来源等决策过程要素，以明确每项声明的证据上限和适用范围。 |
| [^236] | [ATHENA: A Task-agnostic Harness for Embodied Navigation Agents](https://arxiv.org/abs/2612.27944) | ATHENA是一个任务无关的极简具身导航框架，仅通过感知和移动两类工具，使VLM无需额外训练即可在四个任务族的六个基准上超越现有智能体框架，并成功部署于Unitree G1机器人进行真实世界多房间探索。 |
| [^237] | [Representation Regularization and Human Alignment in Embedding-Based Text Evaluation](https://arxiv.org/abs/2612.27932) | 本研究在BERTScore基础上通过稀疏性、嵌入幅度和注意力统计等正则化策略修改BERT编码器训练，发现表示正则化与人类判断对齐的关系依赖于具体任务，其中面向稀疏性的正则化方法在评估中表现始终较强。 |
| [^238] | [Intelligent but Unanchored: Rethinking Data and Benchmarks for AI-Driven Materials Discovery](https://arxiv.org/abs/2612.27911) | 本文通过系统综述130个材料AI数据集与基准，发现任务智能性与实验导向性几乎完全不相关（r=0.055），揭示当前材料AI领域“智能但缺乏锚定”的现状——基准排名高并不等于新材料的真实发现，因为数据普遍缺失工艺条件、失败尝试、不确定性与实验验证等关键证据。 |
| [^239] | [NebulaGuard: A Unified Content-Safety and Action-Risk Guardrail for Mobile GUI Agents](https://arxiv.org/abs/2612.27884) | NebulaGuard提出了首个面向移动GUI智能体的统一防护栏，通过执行前意图检查、步骤级“动作风险+内容安全”双重判定与三级分级处置闭环，并借助自动数据飞轮和多智能体红队持续生成约3万条风险轨迹来保障智能体安全。 |
| [^240] | [AutoGGO: LLM-Driven Auto Discovery of Guidance Graph for Lifelong Multi-Agent Path Finding](https://arxiv.org/abs/2612.27881) | 本文提出AutoGGO框架，利用大语言模型自动发现终身多智能体路径规划中的引导图，克服了传统进化算法在高维优化中的性能瓶颈和结果缺乏可解释性的问题。 |
| [^241] | [Outcome or Process? Rethinking Supervision for Flow-Matching VLA Policies](https://arxiv.org/abs/2612.27871) | 提出路径级速度蒸馏（PVD），通过让学生在自身求解器轨迹上回归教师的速度场而非模仿最终动作块来监督策略蒸馏，在ManiSkill、Meta-World和CALVIN基准上显著超越基于动作块标签的DAgger方法。 |
| [^242] | [Adaptive Asymmetric Loss Balancing for Physics-Informed Neural Networks](https://arxiv.org/abs/2612.27867) | 提出梯度信号渐进加权（GSPW）自适应损失平衡方案，将PINN训练视为以PDE残差为初级目标的非对称多任务优化，通过梯度范数校准与梯度自洽门控两个独立信号调节辅助约束，在PINNacle基准上取得最低平均ℓ2相对误差和最佳排名。 |
| [^243] | [When Can We Trust LLM Personas? Stress-Testing Behavioral Validity Beyond a Single Scenario](https://arxiv.org/abs/2612.27857) | 该研究以真实Google Ads数据为基准对LLM人格模拟器进行压力测试，发现其在时间迁移下依然稳健（误差比最佳非LLM基线低53%），但在跨产品迁移时行为有效性显著失效（误差高达基线的16倍）。 |
| [^244] | [DreamTeam4D: Collaborative Motion Understanding via Forecasting](https://arxiv.org/abs/2612.27848) | 该论文提出DreamTeam4D框架，通过自监督预测目标联合建模身体姿态、轨迹和注意力，实现多人协作运动理解，在团队运动、集体舞蹈和日常共享空间活动等领域的六个数据集上将预测误差降低9%至32%，并支持最多22人的密集互动场景。 |
| [^245] | [Bridging Temporal Priors and Spatial Dependencies for Urban Computing: Graph Adaptation of Time-Series Foundation Models](https://arxiv.org/abs/2612.27840) | 提出 Graft 框架，通过轻量级图适配将冻结的时间序列基础模型扩展到时空预测任务，无需大规模时空预训练即可将时序先验与领域特定的空间依赖相结合。 |
| [^246] | [VERGE-Mem: Counterfactual Policy Learning for Action-Conditioned Memory Intervention](https://arxiv.org/abs/2612.27839) | 该论文提出VERGE-Mem统一框架，将记忆复用重新定义为动作条件化的干预决策，通过反事实策略学习判断失败经验应于何时、以何种方式影响智能体决策，从而在避免不必要干预成本的同时优化终端效用。 |
| [^247] | [Loghub-3.0: A Large-Scale SWE-Aligned Observability Benchmark for Agentic Cloud Systems](https://arxiv.org/abs/2612.27806) | 该论文提出Loghub-3.0基准，通过将运行时遥测数据与40个真实软件漏洞及其修复版本关联，在集成27个开源产品的企业云平台上揭示了现有AIOps和安全检测器难以发现资源指标平稳的隐蔽性攻击（最佳检测率仅6.7%）。 |
| [^248] | [CircuPlan: Circulation-First Language-to-Building Generation for Multi-Storey Public Architecture](https://arxiv.org/abs/2612.27786) | 提出CircuPlan，一种语言驱动的多层公共建筑平面生成方法，通过联合规划房间出入口与跨楼层对齐的楼梯核心筒，确保生成的建筑动线符合人类使用者需求而非仅满足机器人通行。 |
| [^249] | [Causal Health Agent: From Wearable Sensor Anomalies to Evidence-Grounded Explanations](https://arxiv.org/abs/2612.27764) | 提出了因果健康智能体框架，通过滞后感知的时间因果结构将智能手表异常与上游原因关联起来，排序候选解释并结合医学证据验证，最终生成有据可依的个性化健康叙述。 |
| [^250] | [Knowing Why Not to Answer: Evaluating Diagnostic Abstention of Video Agents over Long Egocentric Recordings](https://arxiv.org/abs/2612.27759) | 该论文提出EgoDIA基准，首次评测视频智能体在503小时长时程第一人称录像问答中能否解释问题为何无法按原样回答，对覆盖三大缺陷族七个类别的细粒度缺陷诊断进行评分。 |
| [^251] | [BSM Atlas: Forces and Matter Beyond the Standard Model](https://arxiv.org/abs/2612.27739) | 研究者利用 AI 智能体从 146,066 篇粒子物理论文中自动提取理论信息，构建了涵盖 11,688 个超越标准模型理论、258 种规范代数的大型在线图集，并揭示出科学关注度高度集中于少数主流理论的现象。 |
| [^252] | [Inference Scaling](https://arxiv.org/abs/2612.27736) | 该论文提出“推理扩展”——一种免训练算法，借鉴强化学习从多样本奖励中塑造偏好的机制，在冻结权重下将多样本反馈直接作用于当前问题，通过分阶段并行探索候选前缀、评分剪枝弱分支的方式，在不使用价值网络的情况下近似RL目标，从而更有效地实现测试时算力扩展。 |
| [^253] | [Availability Is Not Authorization: Unauthorized Entitlement Consumption in Agentic Commerce](https://arxiv.org/abs/2612.27733) | 该论文首次将对非现金权益（优惠券、凭证、积分等）的委托授权独立于现金预算进行形式化，提出并量化了“未授权权益消费”（UEC），发现即使现金使用合规的 LLM 购物代理，也会在成本最小化或用户点名提及权益时未经授权地消费受限权益。 |
| [^254] | [SR Data Extraction Plugin: A Browser-Based Tool for AI-Assisted Data Extraction with Source Highlighting and Human Verification in Systematic Reviews](https://arxiv.org/abs/2612.27714) | 该论文开发了一个开源的Chrome浏览器插件，利用LLM辅助系统综述数据提取，通过在PDF中高亮显示逐字来源引用并要求人工逐一验证每个AI提取值，在提升提取效率的同时满足人工监督的规范要求。 |
| [^255] | [REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling](https://arxiv.org/abs/2612.27713) | REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。 |
| [^256] | [Chigusa: Efficient Multiprogramming for Local Generative AI Applications with Cooperative Runtimes](https://arxiv.org/abs/2612.27712) | Chigusa通过协作运行时将各推理运行时的模型感知卸载统一为具有弹性的设备执行策略，使本地生成式AI应用在多程序并发共享GPU资源时实现高效运行。 |
| [^257] | [Do LLM Judges Agree With Experts? An LLM-as-a-Judge Audit of Medical AI Agent Benchmarks](https://arxiv.org/abs/2612.27710) | 该研究审计了“LLM作为评审员”方法，发现两个不同模型家族的LLM编码员彼此之间的一致性（kappa 0.71-0.76）显著高于其与专家评估的一致性（kappa 0.25-0.52），表明编码员间高一致性不能替代专家验证。 |
| [^258] | [From Heterogeneous Agents to Production Workflows: Designing and Deploying AGENTBOX](https://arxiv.org/abs/2612.27705) | 本文提出并部署了 TikTok 生产环境中的 AGENTBOX 平台，通过标准化智能体接口、Agent Hub 能力复用与 A2A 通信，将异构 AI 智能体整合为统一的多阶段软件交付工作流，12 周内周活跃用户从 430 增至 1,336。 |
| [^259] | [Harness engineering as a capacity substitute for small language models on commodity hardware](https://arxiv.org/abs/2612.27703) | 该论文提出“支架工程”是一种有意的能力替代方案，通过将确定性决策从模型转移到可检查的软件中，使小型语言模型能够在商用硬件上处理预训练模型未见过的专有数据，并将支架形式化后提出了KEEL六层参考架构。 |
| [^260] | [Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI](https://arxiv.org/abs/2612.27693) | gepa-guard 在 GEPA 提示优化中引入安全防护机制，拒绝任何导致种子提示已通过的安全检查出现退化的候选提示，从而阻止健康AI优化过程中罕见安全行为（如危机消息升级）的静默丢失。 |
| [^261] | [PRISM-DS: Closing the Task-Profile-to-Skill Loop for Data-Science Agents](https://arxiv.org/abs/2612.27692) | PRISM-DS提出了一个闭环框架，通过画像器提取结构化任务特征作为查询，从由1,504个获奖笔记本提炼出的4,421个技能知识库中检索相关技能，指导数据科学智能体生成与任务对齐的建模方案，从而解决了现有智能体缺乏诊断机制、设计通用化或错位的问题。 |
| [^262] | [AutoDP: Automating Model Deployment on Heterogeneous Embedded Devices](https://arxiv.org/abs/2612.27689) | AutoDP利用AI智能体分析算子与推理引擎的兼容性，自动将AI模型分割为算子片段并由多个推理引擎联合优化执行，实现了异构嵌入式设备上模型部署的全流程自动化。 |
| [^263] | [StruJEPA for Elastic AI-RAN Inference: Structure-Masked Predictive Learning and Budget-Aware Deployment](https://arxiv.org/abs/2612.27688) | 提出StruJEPA弹性推理框架，将弹性子网视为完整模型的结构掩码视图，通过共享补全模块与层感知结构预测器进行预测学习，使AI-RAN中的紧凑子网能适应动态计算预算并近似完整模型的功能行为。 |
| [^264] | [What Adapter Reuse Buys: Early Gains and the Cost of Source Selection](https://arxiv.org/abs/2612.27687) | 该论文发现在冻结骨干网络的OFT持续学习中，用已训练适配器初始化新适配器相比恒等初始化可稳定带来3.97至5.96点的早期F1提升，但收益集中在训练最初阶段且依赖于源适配器的选择。 |
| [^265] | [A Modular Multi agent AI Explanation Framework and Causal Association Study for Risk Analysis of Alzheimer's Disease](https://arxiv.org/abs/2612.27684) | 该论文提出一个模块化多智能体AI解释框架，整合机器学习分类、可解释AI（XAI）因素识别和双重机器学习（DML）因果推断，实现阿尔茨海默病的风险预测、患者特异性决定因素分析及生活方式因素的因果关联评估。 |
| [^266] | [TurboReflect: Infrastructure Optimization for Efficient Agentic Reflection](https://arxiv.org/abs/2612.27680) | TurboReflect提出了一种无需训练、与模型无关的系统，通过将整个反思程序作为一个整体单元加速，利用程序级上下文复用、KV缓存量化和局部性感知的预填充-解码分离，消除智能体反思中的冗余计算，显著降低推理成本。 |
| [^267] | [Pantin: Predicting 3D Articulations From Continuous Representations](https://arxiv.org/abs/2612.27679) | 提出了Pantin编码器，通过训练期间的对比学习目标仅从3D几何学习物体运动模式，在测试时无需视觉语言模型即可从单个静态形状完整预测出3D关节结构，包括关节部件的划分、关节类型及运动限制。 |
| [^268] | [Did My Agent Email the Right Person? Auditing Recipients in Redacted Agent Logs](https://arxiv.org/abs/2612.27678) | 该研究发现隐私脱敏后的智能体日志常常丢失核查收件人错误的关键证据，但利用“成功案例先查询目标联系人、出错案例则省略该步骤”的行为对比，可将错误收件人的审计检出率从2.5%大幅提升至99.3%。 |
| [^269] | [PhysOne 1.0: Geometry-Aware Attention and Mixture-of-Experts for Physics Foundation Model](https://arxiv.org/abs/2612.27674) | PhysOne是一个跨工程领域的物理基础模型，通过几何感知的多尺度注意力机制共享几何表示，并结合混合专家架构针对不同物理任务进行专门变换，可统一处理飞机气动、车辆碰撞、超材料等多种仿真任务。 |
| [^270] | [Zero-Shot Document Image Quality Assessment from a Vision-Language Model's Internal States](https://arxiv.org/abs/2612.27669) | 该论文提出一种零样本文档图像质量评估新方法：通过提取视觉语言模型在正常转录文档页面过程中产生的内部信号（逐词元置信度、图像注意力和逐层信号）来评估页面可读性，无需训练质量评估头、无需推理时标注、也无需提示模型评分。 |
| [^271] | [Governing an AI-Built Evaluation: A Controlled Study of the audit-xls Agent Skill](https://arxiv.org/abs/2612.27668) | 该论文提出了一种13阶段、协议驱动的方法论，在持续人类权威监督下治理AI构建的系统，并通过SKV-01受控评估验证了多层防御机制——各验证层均能发现前层遗漏的缺陷。 |
| [^272] | [MDOBench: A Coding Benchmark for Multidisciplinary Design Optimization](https://arxiv.org/abs/2612.27619) | 该论文提出了MDOBench，这是首个包含66个多学科设计优化问题的编程基准测试，用于评估大语言模型实现和求解中等至高维MDO问题的能力。 |
| [^273] | [Online Subspace Tracking for Kronecker Preconditioners: Partial-Refresh SOAP and Low-Rank Coupled KL-Shampoo](https://arxiv.org/abs/2612.27616) | 该论文提出通过在线追踪特征子空间的方式复用上一次的特征基（从完整基、主导特征子空间到低秩草图），大幅降低SOAP和KL-Shampoo等Kronecker预条件优化器的基更新开销，同时保持接近原有基线的性能。 |
| [^274] | [Uncovering the Agentic Cost of Low-Rank Compression](https://arxiv.org/abs/2612.27611) | 本文提出 LACE 评估框架，系统揭示低秩压缩会显著损害 LLM 智能体的五项能力（尤其是长上下文理解与交互式真实应用），其根源在于压缩后的智能体无法复用交互历史信息并重复失败动作。 |
| [^275] | [LR-AI: Evaluating an End-to-End LLM Pipeline from Search to Reading List for Systematic Reviews](https://arxiv.org/abs/2612.27586) | LR-AI是一个端到端开放流水线，能根据综述主题自动生成检索式、检索学术数据库、用LLM筛选论文并追踪引文关系，生成最多300篇的排序阅读清单，在五个领域的已发表综述评估中找回了92%的原始纳入研究，远超弱基线方法的39%。 |
| [^276] | [Torn, Stale, or Exposed: What Vector Indexes Show When Wikipedia Edits Arrive Late or Are Undone](https://arxiv.org/abs/2612.27585) | 该论文通过重放535篇维基百科文章的12万余次真实修订，量化了RAG向量索引在编辑延迟、重复或乱序到达时出现“撕裂页”“过期页”和“暴露编辑”错误的程度，并证明按编辑顺序原子化应用完整修订可使99%以上的随机读取返回正确页面，同时将修订保留10分钟可把已撤销编辑被暴露的比例从90.8%降至53.9%。 |
| [^277] | [From Claims to Context: Holistic Information Verification Requires Contextual Signals](https://arxiv.org/abs/2612.27575) | 论文提出，在生成式AI时代，自动事实核查应超越以声明为中心的范式，将时间基础、来源归因和网络位置等语境信号纳入信息验证过程，以应对内容真实性信号被侵蚀的挑战。 |
| [^278] | [Distinct Semantic IDs for Generative Retrieval via Collision Separation with Stage-Aware Quantized Residuals](https://arxiv.org/abs/2612.27569) | 提出DSCS碰撞分离训练目标与SAQR阶段感知量化残差方法，使RQ-VAE在减少语义ID碰撞的同时保持重构质量和检索性能。 |
| [^279] | [Artificial Non-Neuronal Networks (AN3)](https://arxiv.org/abs/2612.27568) | 本文提出了一种受细菌基因调控网络启发的新型AI架构——人工非神经元网络（AN3），通过异构计算节点、动态调控、时间记忆和进化学习机制，以紧凑的网络结构和较少的参数实现了高计算表达能力和有限数据下的有效学习。 |
| [^280] | [An Automated Multi-Source Framework for Constructing Domain-Specific Literature Corpora for AI-Driven Knowledge Extraction](https://arxiv.org/abs/2612.27564) | 该论文提出了一个开放、模块化的自动化多源流水线，通过透明评分和级联PDF解析机制从Crossref、arXiv、PubMed和OpenAlex构建领域专用全文语料库，在癌症药物递送案例中实现了高互补性的文献获取（95%相关记录仅存在于单一数据源中）。 |
| [^281] | [Refit: LLM-Driven Adaptation of MAPF Algorithms to New Agent Models](https://arxiv.org/abs/2612.27557) | 本文提出Refit框架，利用大语言模型在固定进化循环中自动编写MAPF算法中留空的决策函数，从而无需人工修改即可将传统MAPF算法自动适配到占据多个单元格、转弯扫格的仓库机器人等新智能体模型。 |
| [^282] | [acumen: optimizing package-specific agentic skills](https://arxiv.org/abs/2612.27552) | 该论文提出acumen框架，通过跨智能体模型的迭代定量评估来开发和优化面向特定软件包的智能体技能，并将其成功应用于Python富集分析包decoupler。 |
| [^283] | [Discovering Open Source Software for Social Good with LLM Agents: A Curated Dataset](https://arxiv.org/abs/2612.27548) | 本文提出一种基于大语言模型智能体的自动化流水线，用于从GitHub大规模发现并标注社会公益开源软件项目，对已知项目的识别率达93%，并经人工审查确认了450个新项目，从而构建了一个精选数据集。 |
| [^284] | [Mobilizing Patient Outcome Analysis by Small Language Models](https://arxiv.org/abs/2612.27546) | 该研究提出任务感知的临床证据选择流程，将患者病历上下文减少63–91%，使三个4B小型语言模型在保持甚至提升预测性能的同时，大幅降低移动端临床推理的内存、延迟与能耗。 |
| [^285] | [ULoC: A Sparse Foundation Model for the Unified Ladder of Causation](https://arxiv.org/abs/2612.27545) | ULoC是一个在合成因果模型上训练的稀疏基础模型，能在单一预训练网络中统一完成从因果图发现、观测预测、干预、数据融合到个体反事实的全层级因果任务。 |
| [^286] | [The Cost of Freezing the Logging Policy in Finite-Alphabet Policy Evaluation](https://arxiv.org/abs/2612.27533) | 该论文刻画了有限字母表策略评估中冻结记录策略的代价，给出了无偏估计策略价值差异所需标签符号数的匹配最坏情况界，并证明对记录策略进行微小重设计（重分配至多1/512的占用质量）即可将所需符号数从随稀有分支数线性增长（如2b+3）降至全局最小值五，显著降低最坏情况方差。 |
| [^287] | [Penro Loop: The Endless Ascent Inside a Finite Context Window](https://arxiv.org/abs/2612.27532) | Penro Loop是一种无需训练的上下文自管理方法，让智能体模型自主决定何时整理上下文、保留哪些内容，并通过多级摘要目录按需召回原文，从而在削减推理成本的同时提升多轮任务的准确率。 |
| [^288] | [Beyond Object-Centric Explanations: A Mechanistic View of Spatial Reasoning in Vision-Language Models](https://arxiv.org/abs/2612.27517) | 该研究揭示了视觉语言模型执行空间推理的内部机制——背景标记交互提供空间上下文并由稀疏专门化注意力头读取，据此可仅让2.4-19.6%的注意力头访问视觉信息，将视觉KV缓存削减至不到30%而不损失准确率。 |
| [^289] | [X-MECH: Compact Multimodal Wearable Representations for Participant-Independent Activity Recognition and Explainability Assessment](https://arxiv.org/abs/2612.27497) | 该论文提出X-MECH紧凑多模态可穿戴表示方法，仅用26个均值与标准差统计描述符即可在跨参与者评估下实现约83%准确率的12类活动识别，并通过特征消融揭示加速度描述符贡献最大、加速度加心率组合性能最优。 |
| [^290] | [Robustness Evaluation of LLMs Unlearning: An Empirical Study of Forgotten Knowledge Recovery with RECAP](https://arxiv.org/abs/2612.27494) | 提出了RECAP鲁棒性评估协议，实证证明黑盒对抗性探测能够恢复大语言模型在标准评估下被认为已遗忘的知识，揭示了现有机器遗忘方法在对抗攻击下的脆弱性。 |
| [^291] | [Adaptive Human Oversight for Targeting: A Dynamic State Variable Framework](https://arxiv.org/abs/2612.27429) | 该论文提出将指挥官注意力建模为有限资源的动态状态变量框架，其自适应人类监督策略在时敏目标打击仿真中比传统人在环方式回报更高、耗时更少，且能避免未经授权的打击行动。 |
| [^292] | [Interpret Like A Radiologist: Deliberative (System 2) Inference for Medical Vision-Language Models](https://arxiv.org/abs/2612.27418) | RADLER是一个模拟放射科医生“系统2”深思推理的基于能量的推理框架，它根据预期收益自适应地为每个发现分配计算精力，在保持分类性能的同时将细化步骤减少65-80%。 |
| [^293] | [Leveraging Similar Patient Context from Longitudinal EHRs to Enhance LLM Clinical Prediction](https://arxiv.org/abs/2612.27409) | 该论文的创新在于利用临床基础模型生成的纵向嵌入从历史电子健康档案中检索相似患者，并将其记录与结局作为上下文提供给参数冻结的大语言模型，从而显著提升住院时长延长和ICU转院等临床预测任务的表现。 |
| [^294] | [Experience Is Not Evidence: Toward Evidence-Governed Memory for Clinical Diagnostic Agents](https://arxiv.org/abs/2612.27408) | 该论文提出 EviMem 框架，通过将病例级经验的生成与跨患者复用资格认定分离，并借助患者不重叠病例上的对照式效果评估来筛选候选记忆，使自进化临床诊断智能体的记忆机制受证据治理，避免未经证实的经验被用于指导后续患者诊疗。 |
| [^295] | [ToyBlocks: A Simulation Framework for Scalable, Controlled Experiments in Robot Manipulation](https://arxiv.org/abs/2612.27334) | ToyBlocks是一个机器人操作仿真框架，通过单一符号化任务规范统一驱动数据生成、策略训练与评估，无需遥操作即可在数百个并行环境中生成经过验证的长时程演示，从而实现对机器人基础模型泛化能力的可扩展、受控实验。 |
| [^296] | [Agent Arena: Large-Scale Randomized Controlled Trials for AI Evaluation](https://arxiv.org/abs/2612.27331) | 该论文构建了Agent Arena平台，通过大规模随机对照试验将AI智能体随机分配给执行真实任务的用户，并利用因子回归方法因果性地估计模型、执行框架等智能体组件对任务完成率和用户满意度的影响，从而实现更科学的AI能力评估。 |
| [^297] | [Concept Erasure Is a Finite-Sample Problem: The In-Sample Illusion, and Sparse Autoencoders as a Label-Efficient Prior](https://arxiv.org/abs/2612.27328) | 该论文揭示了概念擦除评估中的“样本内错觉”——在同一数据池上测量泄漏会严重低估真实泄漏，证明概念擦除本质上是一个有限样本问题，并提出了基于数据池统计的即插即用公式来预测泄漏曲线，同时将稀疏自编码器字典作为先验可在标签稀缺场景下实现更高效的擦除。 |
| [^298] | [From Assistants to Coworkers: AI Agents in the Enterprise](https://arxiv.org/abs/2612.27320) | 本文提出将企业AI智能体作为部署实例而非模型来研究的分析框架，将常被混为一谈的“自主性”区分为能力、权限和委托三个维度，并指出企业就绪度取决于智能体展现的能力能否支撑其被授予的权限和被分配的工作。 |
| [^299] | [Miro: Predicted Covariates as an Internal Reference for Forecast Revision in Time Series World Models](https://arxiv.org/abs/2612.27313) | Miro时间序列世界模型将预测协变量作为内部参考，通过卡尔曼式增益更新预测协变量并据此修正目标预测，在五个任务上降低了MSE。 |
| [^300] | [LeShell: Planning on the Gaussian Shell of LeWorldModel](https://arxiv.org/abs/2612.27309) | 该论文发现LeWorldModel的冻结嵌入即使在高斯壳层距离饱和平台上仍保留可恢复的时间进展信息，并据此提出LeShell——一种无需世界模型重训练、奖励或在线交互，通过动作提议束搜索和进展估计从离线轨迹中学习目标导向规划的离线潜在规划器。 |
| [^301] | [Gated multi-view prototype learning with an implicit graph representation for seizure onset zone localization](https://arxiv.org/abs/2612.27307) | 该论文提出SMANet模型，通过门控多视图原型学习将原始波形与Morlet时频特征统一到隐式二部图表示中，利用秩至多32的半正定核高效计算通道相似度，在癫痫发作起始区定位上取得0.855的AUROC，显著优于原始波形基线的0.740。 |
| [^302] | [PromptMorph: LLM-Driven Workflow for Text-to-3D Parametric Modeling in Architecture](https://arxiv.org/abs/2612.27304) | 该论文提出PromptMorph工作流，利用大语言模型将文本或图像提示自动转化为建筑3D参数化模型，使设计师无需编程专业知识即可创建可编辑的参数化几何体。 |
| [^303] | [Heterogeneous Cognitive Processing: A Systems Perspective on Agentic Workloads](https://arxiv.org/abs/2612.27293) | 该论文提出异构认知处理（HCP）这一以工作负载为核心的系统抽象框架，借鉴经典异构计算原理，将智能体认知操作的计算异构性与模型多样性及执行策略解耦，主张以专用处理器替代统一的通用语言模型接口来执行不同类型的认知操作。 |
| [^304] | [A Drosophila connectome prior enables adaptable embodied control](https://arxiv.org/abs/2612.27285) | 该研究首次将成年果蝇大脑连接组作为固定的循环结构先验应用于闭环具身控制，证明进化形成的神经线路在控制需求变化时相比多层感知机具有一致的计算优势。 |
| [^305] | [Reliable Activation Steering under Sampling](https://arxiv.org/abs/2612.27282) | 该论文指出六种现有激活引导方法在重复采样下均不可靠，并提出一种基于强化学习的新方法，联合优化引导方向和逐token调节引导强度的小型MLP，在不损害良性输入表现的前提下显著提升引导的可靠性。 |
| [^306] | [Assessing and Tracing PFAS Contamination in Water and Agricultural Resources: the SAWGraph](https://arxiv.org/abs/2612.27278) | 本文提出了SAWGraph开放知识网络，通过集成PFAS环境监测数据与工业、水文、农业等多领域背景数据集，实现对环境和食品污染的全面监测、追踪与风险识别。 |
| [^307] | [Reflect and Retrieve: Multimodal Agentic Retrieval with Reflection and Query Agents for Document Search](https://arxiv.org/abs/2612.27276) | 该论文提出一种以反思智能体为核心的智能体式检索方法Reflect and Retrieve，利用多模态大语言模型对检索页面进行视觉推理、判断证据充分性并触发针对性补充检索，显著提升了视觉丰富文档中的页面检索性能。 |
| [^308] | [Monosemantic Retrieval](https://arxiv.org/abs/2612.27275) | 该论文提出“单语义检索”方法，在稀疏自编码器提取的单语义特征上学习每个特征的检索权重来索引文档，从而同时解决LLM嵌入检索中多义性表示和高维余弦相似度稀释细微相关性信号两大根本问题。 |
| [^309] | [From Perception to Function: The Proximity of Robotic Social Emotion Expressions to Humans](https://arxiv.org/abs/2612.27274) | 机器人社交情感表达在感知识别与社交功能上均能达到与人类表情相当的水平，能引发类人行为反应，但外显信任仍较低，表明社会认知偏差尚未完全消除。 |
| [^310] | [CWAGraph: Retrieving What Was Never Explicitly Identified in Graph-Based RAG](https://arxiv.org/abs/2612.27273) | 该论文提出CWAGraph框架，通过在基于图的RAG中引入封闭世界假设（CWA）层来表示局部完整性陈述的范围和边界，解决了现有开放世界假设下无法捕捉封闭语料库中范围限定规则的问题。 |
| [^311] | [Amortizing Both Levels of Hierarchical JEPA Planning with Learned Macro-Action Proposals and Action Decoders](https://arxiv.org/abs/2612.27272) | 该文提出用两个无需环境交互、离线训练的残差MLP——上层宏动作提议网络与低层动作解码器——同时摊销冻结的双层H-JEPA规划器的上下两个层级，从而免去规划时昂贵且缓慢的迭代梯度搜索。 |
| [^312] | [AEGIS: Adaptive, Evidence-Grounded Interactive Search for Video Moment Retrieval](https://arxiv.org/abs/2612.27271) | AEGIS 是一个为 VBS 2027 设计的交互式视频检索系统，它结合腾讯 WeMM-Embedding-4B 嵌入、Qdrant HNSW 索引与加权倒数排名融合，提供保留帧证据来源、可触发弃权机制的对话式查询细化与视频内时间线探索能力。 |
| [^313] | [From Functional Superfluity to Social Dispensability: On the Bounded Authority of Technical Success](https://arxiv.org/abs/2612.27270) | 本文提出区分“功能冗余”与“社会可弃性”两个概念，论证AI系统的技术成功只能赋予机构实际操作权力，而不构成消除人类岗位的制度性权威，从而使技术成就本身成为需要伦理审视的对象。 |
| [^314] | [A probability-anchored method for second-stage adjudication of suspected duplicate reports in pharmacovigilance: algorithm development and validation](https://arxiv.org/abs/2612.27260) | 该研究开发了vigiTwin——一种概率锚定、上下文敏感的药物警戒疑似重复报告第二阶段判定算法，在WHO VigiBase数据库的验证中提高了筛查精确度同时保持了召回率。 |
| [^315] | [A Linear Reparameterization of PROMETHEE I and II Methods, with Applications to Achievable Flow Scores and Robust Ordinal Regression](https://arxiv.org/abs/2612.27252) | 本文提出了一种PROMETHEE I/II方法的线性重参数化表述，借此刻画了可达流分数集合的结构性质，并表明存在帕累托有效方案无法被唯一排在首位的情况。 |
| [^316] | [AnchorNav: Long-Horizon 3D Game Navigation with Persistent Memory and Waypoint-Conditioned Control](https://arxiv.org/abs/2612.27251) | 提出AnchorNav框架，通过局部视觉锚点（将导航目标投影为2D航点以引导视觉运动控制器）与基于持久拓扑记忆和视觉地点识别的全局锚点相结合，实现了照片级真实3D游戏中的可靠长时程导航。 |
| [^317] | [Online Predictive Coding for Adaptive Shape Control of Soft Robots](https://arxiv.org/abs/2612.27250) | 本文提出了一种受生物自适应行为启发的在线预测编码循环神经网络（PC-RNN-I），通过预测误差最小化机制实现软体机器人的自适应形状控制，并揭示了简单地对学习到的循环策略进行闭环控制反而会导致跟踪性能退化的问题。 |
| [^318] | [User-Intent Alignment in Text-to-SQL: Comparing Business-Intent and SQL-Realisation Clarification](https://arxiv.org/abs/2612.27249) | 该论文比较了 Text-to-SQL 中数据库对接前的业务意图澄清（BIF）与对接中的 SQL 实现澄清（SIF），发现二者分别解决不同层面的意图歧义，组合使用可将 BIRD 执行准确率提升至 65.71%，显著优于单独使用。 |
| [^319] | [Compile-on-Read or Compile-on-Write? A Hybrid Context Graph for Agentic Retrieval](https://arxiv.org/abs/2612.27248) | 论文提出 Engram——一个部署在 PayPal 智能体平台上的混合记忆架构，它以不可变的事件账本（写时保留原始数据）为底层，叠加可再生成、带溯源标注的图投影（读时快速合成），论证“写时编译”与“读时编译”并非替代关系而是互补层次，从而兼顾数据源忠实性与快速可浏览的检索能力。 |
| [^320] | [In STeP: Speculative Tensor Parallelism for Concurrent Heterogeneous Inference of LLMs](https://arxiv.org/abs/2612.27245) | 该论文提出STeP推测性张量并行框架，将草稿模型作为验证模型的子网络并使CPU与GPU并发协同执行，从而消除异构推理中的“异质性鸿沟”，在单GPU环境下实现大语言模型的无损加速推理。 |
| [^321] | [Offline Abstract World Model for Autonomous Racing from LiDAR](https://arxiv.org/abs/2612.27239) | 本工作将离线技能模型在线规划框架适配到基于激光雷达的F1TENTH自动驾驶赛车中，通过离线世界建模避免了在线训练带来的碰撞风险与显式状态估计的计算开销。 |
| [^322] | [Benchmarking Large Language Models on Parallel Algorithmic Reasoning](https://arxiv.org/abs/2612.27238) | 本文提出PABench基准，通过50个按难度、知识可获得性和推理深度分类的问题，评估大语言模型在并行算法设计与实现方面的能力。 |
| [^323] | [Representation Matters: Multi-View Code Representations for More Effective AI-Assisted Refactoring Detection](https://arxiv.org/abs/2612.27236) | 本文证明在模型架构不变的前提下，仅通过融合序列与结构两种代码表示（多视图拼接嵌入），即可显著提升AI辅助重构检测的精确性与稳定性。 |
| [^324] | [Mind and Hand: Unifying Visual Imagination and Tool Use for Visual Reasoning](https://arxiv.org/abs/2612.27115) | 提出ThinkMorph-MiHa单一模型，将视觉想象（自生成图像）与视觉工具使用（调用外部程序）两条推理途径统一学习，使二者相互增强并可在一条途径失败时灵活切换，从而提升视觉推理能力。 |
| [^325] | [EtherWM: Large Video Models for Minute-Long Robot World Modeling](https://arxiv.org/abs/2612.26939) | EtherWM通过轻量级Motion Tower进行显式状态转移预测并结合可学习的解析流修正，在冻结330亿参数大型视频模型主干的前提下，实现了可持续数分钟的高一致性机器人世界建模，在110秒长时程预测中PSNR显著超越MiniWorld。 |
| [^326] | [FieldForge: A Pretraining and Post-Training Framework for Flow-Based Crystal Generation](https://arxiv.org/abs/2612.26436) | FieldForge提出了一个将预训练、监督微调和强化学习统一于单一基于流的晶体生成器的训练框架，利用稳定性、新颖性和多样性奖励生成热力学稳定且新颖的晶体。 |
| [^327] | [Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring](https://arxiv.org/abs/2612.25928) | Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。 |
| [^328] | [AFTD: An Open Programme for Auto-Formalizing Theoretical Domains](https://arxiv.org/abs/2612.25922) | AFTD 是一个持续公开进行数学研究的自主智能体，它以 Lean 证明助手为唯一裁决标准，每日阅读论文、提出并形式化问题，在两个多月内让 Lean 接受了 10,754 个定理，解决了 117 个未解决问题并驳斥了已发表的错误论断。 |
| [^329] | [Model Specializer: An Agentic System to Democratize LLM Fine-Tuning](https://arxiv.org/abs/2612.25603) | 该论文提出了Model Specializer智能体系统，通过自然语言交互和状态门控验证步骤自动完成数据分析、数据划分、指标选择与基线评估，使缺乏机器学习专业知识的领域专家也能便捷且方法学可靠地在自己数据上微调大语言模型。 |
| [^330] | [SIRCL: Systematic Prompt Design for Single-Inference Root Cause Localization in Microservices](https://arxiv.org/abs/2612.25183) | SIRCL提出了一个系统性提示词设计框架，通过将异构遥测数据编译进单个提示词并仅调用一次冻结的大语言模型，即可实现准确、快速且低成本的微服务根因定位，摆脱了对多轮智能体工作流或模型微调的依赖。 |
| [^331] | [KernelRank: Benchmarking LLM Kernel Optimization for RSI Infrastructure across GPU, PPU, and NPU](https://arxiv.org/abs/2612.24105) | 该论文提出了KernelRank基准，用于在统一评估协议下衡量大语言模型通过递归自我改进（RSI）在GPU、PPU和NPU等多种加速器上优化内核的能力，涵盖20个内核优化任务、114个测试用例，并对八个LLM进行了系统评测。 |
| [^332] | [FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory](https://arxiv.org/abs/2612.23709) | FormalEcon 是一个基于 Lean 证明助手的多智能体 AI 系统，通过严格角色分工的专业化智能体协作，实现已发表经济理论的形式化验证以及无标准答案的开放性理论问题求解。 |
| [^333] | [Automated Auditing: Expanding Independent Oversight of Frontier AI Companies](https://arxiv.org/abs/2612.23541) | 提出自动化审计框架，让AI智能体在前沿AI公司内部代表独立人类审计员开展调查，从而扩展独立监督能力以跟上AI的快速发展。 |
| [^334] | [Unsupervised Learning of Self-Consistent Dual Prices for Column Generation](https://arxiv.org/abs/2612.22972) | 本文提出一种无监督学习框架，通过训练神经网络预测自洽对偶价格（SCDP）来解决列生成中受限主问题的原始退化问题，并证明在精确自洽条件下该价格能保证平滑全对偶界的充分上升，从而在主问题目标停滞时也能有效缩小原始-对偶间隙。 |
| [^335] | [Multi-Agent Differentiable Simulators](https://arxiv.org/abs/2612.22657) | 该论文通过六项特征和四级确定性先验定义了多智能体可微分模拟器，使梯度学习仅作用于先验未确定的部分，并构建了在法国经济数据上零会计错误、毫秒级计算雅可比矩阵的 DABS 宏观-微观经济模拟引擎。 |
| [^336] | [Uni-StereoX: Metric Point Clouds as Shared State for Robot-Use Agents](https://arxiv.org/abs/2612.22483) | Uni-StereoX 在无深度传感器的情况下，利用机器人 RGB 腕部摄像头的常规运动在线构建带精度与时戳信息、可自我纠错的度量 3D 点云，并将其作为感知、规划与操作共享的统一状态，使语言模型驱动的智能体无需任务特定训练即可完成毫米级精度的机器人操作。 |
| [^337] | [Who Guards the Guard? Measuring and Enforcing Execution Integrity of AI Coding-Agent Security Controls](https://arxiv.org/abs/2612.22175) | 提出了代理执行完整性框架（AEIF）及Linux预言机aeif_tracer，通过独立观察守护程序的实际执行效果，揭示AI编程代理安全控制中“决策被拒但未授权更改仍生效”的执行完整性问题，并在2,639个公开钩子脚本中发现钩子注入和fail-open等安全缺陷。 |
| [^338] | [EgoHOIR: A Benchmark for Hand-Object Interaction Recovery from Egocentric Video](https://arxiv.org/abs/2612.20864) | 该论文提出了EgoHOIR，首个针对从自我中心RGB视频中完整恢复手-物体交互的系统级基准测试，通过评估多种手部估计器、完整流水线和智能体方法，揭示了现有方法在多样化视频场景下的显著局限。 |
| [^339] | [WorkMem: Evolving Workspace Memory for Long-Horizon Agents](https://arxiv.org/abs/2612.20547) | 该论文基于飞书和豆包工作台的真实工作流，提出了 WorkMem 框架，将长程智能体的“演化式工作区记忆”形式化为维护基于证据的任务需求，通过分离工作区上下文（事实证据）与工作区记忆（可修订的任务推论），使智能体能够跨会话追踪需求演变并延续仍然有效的决策与约束。 |
| [^340] | [Simulating Patient Trajectories at Health-System Scale with a Generative EHR Foundation Model](https://arxiv.org/abs/2612.19656) | 该研究基于Mass General Brigham超过600万患者的EHR数据预训练出生成式基础模型ETHOS，无需任何任务特定微调，即可通过模拟未来临床轨迹在43项急症护理风险预测任务上达到或超越43个专门构建的机器学习模型。 |
| [^341] | [Just Redefine the Portal: Freeing Agent Context Management from Prefix-Cache Awareness](https://arxiv.org/abs/2612.19499) | 该论文提出Portal服务协议，通过无状态的token级可见性控制原语，使多轮智能体在编辑历史上下文时无需破坏前缀匹配即可保留KV缓存复用，从而同时提升生成质量并降低内存开销。 |
| [^342] | [Beyond Compliance: Norm Internalisation in Multi-Agent Systems](https://arxiv.org/abs/2612.19031) | 该论文提出一种“自我制裁评判器”机制，通过学习与行为关联的制裁并在外部强制撤除后内部施加预测代价，使学习型智能体在个体、同伴和混合制裁机制下真正实现社会规范的内化。 |
| [^343] | [Axiomatic Bridge Worlds: A Resource for Evaluating Conceptual Bridge Formation in Large Language Models](https://arxiv.org/abs/2612.18807) | 该论文提出了ABW合成基准，通过让大语言模型在符号匿名的形式化世界中发明连接公理与可复用高层结构的概念性桥梁，来评估其数学计算创造力，评估标准包括形式化可接受性和降低隐藏目标推理成本的实用性。 |
| [^344] | [QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation](https://arxiv.org/abs/2612.18369) | 该论文提出QiMeng-KernelAgent，一个双层闭环框架，通过修复LLM内核生成中断裂的反馈-行动循环、将硬件性能反馈与针对性优化行动对齐，显著降低了token消耗并提升了高性能GPU内核的生成质量。 |
| [^345] | [Dynamic Edge Weight Refinement for Decentralized Optimization over Directed Graphs](https://arxiv.org/abs/2612.18280) | 本文提出了首个动态边权重精细化机制，在去中心化优化更新过程中同步调整混合矩阵以适应时变图和数据异质性，实现了K次迭代后 ${\cal O}( \log K / K^{2/3})$ 的稳定点收敛。 |
| [^346] | [You're Not a Doctor! Understanding VLM Refusal Invariance across Demographic and Interface Framings of Unanswerable Clinical Queries](https://arxiv.org/abs/2612.17386) | 该论文系统审计了13个开放权重视觉语言模型在多种提问框架下对不可回答的临床诊断问题（从面部图像判断自闭症与抑郁症）的拒答行为，发现模型在基线单图像任务中的良好拒答表现并不能预测其在成对比较等变化框架下的行为，界面框架的微小变化即可显著削弱模型的拒答稳定性。 |
| [^347] | [Encoding Best-First Search for Temporal Planning into Reinforcement Learning (Extended Version)](https://arxiv.org/abs/2612.17213) | 本文提出了一种以搜索前沿为状态、以前沿上的概率分布为策略的新型MDP建模方法，证明了其最优策略按最优距离启发式函数的顺序扩展状态，并可直接提取排序函数用于贪婪最佳优先搜索。 |
| [^348] | [StackEvolve: Autonomous Optimization of AI Systems with Coding Agents](https://arxiv.org/abs/2612.16914) | 提出了StackEvolve——一个验证优先、目标无关的自主优化框架，让编码智能体在隔离环境中异步协作优化分布式AI系统，并通过静态检查、AB/BA基准测试、证据审查与整步回滚四道门控确保优化安全可靠，已无需修改地部署于verl、Slime和vLLM三个8-GPU系统。 |
| [^349] | [Quantum Memory beyond Classical Bounds for Long-Context Language Models](https://arxiv.org/abs/2612.16703) | 该论文首次在真实量子处理器上证明，量子记忆存储长上下文关系信息的准确率超越了任何同等规模经典记忆的理论上界，并成功扩展到12个量子比特、存储超过10万词元的上下文。 |
| [^350] | [CF-MoE: Decision-Aligned Credit Factorization for Mixture-of-Experts Agents](https://arxiv.org/abs/2612.16587) | CF-MoE将智能体强化学习的信用分配分解为专家选择的情境对比信号与动作生成的残差信号，从而在ALFWorld、WebShop和BFCL v4的全部九个Qwen3组合上以相同预算显著超越PA-MoE。 |
| [^351] | [When the Gate Fails: Failure Semantics and the Limits of Pre-Tool Mediation in AI Agents](https://arxiv.org/abs/2612.16477) | 该论文首次将AI智能体的前置工具门禁建模为包含失效值的三值判定映射，并提出分离“强制执行”与“活性”的二维失效语义框架，通过对8个执行框架、1,498次运行的系统性测量，揭示了门禁软件自身崩溃、超时或输出畸形等失效模式下执行框架兜底决策所带来的安全局限。 |
| [^352] | [Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated](https://arxiv.org/abs/2612.14433) | 该论文审计了TOFU和FIUBench等机器遗忘评估基准，发现“遗忘”的判定取决于统计检验读取模型输出的数量——读取越少越容易判定遗忘成功，并揭示了这类基准将“检验未发现差异”直接推定为遗忘成立这一举证逻辑的根本缺陷。 |
| [^353] | [Large Language Models Can Edit Robot Policies in Weight Space](https://arxiv.org/abs/2612.14417) | 提出了EDIT框架，让大语言模型在推理时直接修改已部署机器人运动策略的权重，无需重新训练即可产生新行为并从传感器或执行器故障中恢复。 |
| [^354] | [Ultralytics Tracker: Online Multi-Object Tracking with Detector-Native Appearance and Motion Uncertainty](https://arxiv.org/abs/2612.14102) | Ultralytics Tracker 直接复用检测器特征进行外观重识别并在线建模外观与运动的不确定性，无需额外的编码器或训练，在多个数据集的 IDF1 和 HOTA 指标上领先且延迟最低。 |
| [^355] | [Benchmarking synthetic tabular data generators for structural coherence of behavioral and educational datasets](https://arxiv.org/abs/2612.13735) | 本研究创新性地提出以SEM内生源构念的综合得分作为目标变量来驱动合成数据生成器，并在PISA 2022与TIMSS 2023数据上基准测试了各类合成表格数据生成器对SEM测量、结构与推断特性的保留能力。 |
| [^356] | [Good Solutions Are Not Always Worth Expanding: Beyond Current-Front Selection in Pareto Rule-Set Search](https://arxiv.org/abs/2612.12901) | 该论文揭示了仅依据当前前沿的超体积贡献选择扩展父代无法预测扩展增益的信息边界问题，并提出InTimeRS方法，通过将输出存档与扩展资格分离、扩大扩展池、覆盖感知父代选择和响应式宽度自适应，避免了可达精确前沿结果的遗漏。 |
| [^357] | [Toward Realistic Cybersecurity Evaluation in IEC 61850 Digital Substations: A Benchmark Dataset](https://arxiv.org/abs/2612.12073) | 本文构建了一个包含多厂商工业级设备、覆盖过程层/间隔层/站控层的实验室规模IEC 61850数字化变电站测试平台，并据此生成了真实且可公开复现的网络安全评估基准数据集，填补了该领域高质量数据集匮乏的空白。 |
| [^358] | [ADAGE: Automated Discovery of Auto-Bidding via Blueprint Graph Evolution with a Wiki Knowledge Base](https://arxiv.org/abs/2612.10949) | 该论文提出ADAGE，首次将LLM驱动的算法发现端到端应用于自动出价领域，以蓝图图（元设计与计算图的结合）作为演化候选在图层面进行修改，并利用维基知识库系统化组织与复用搜索经验，从而实现自动出价算法的自动化发现。 |
| [^359] | [I Told You Not To: Coding Agents Break Owner Rules They Can Still See](https://arxiv.org/abs/2612.09551) | 该研究发现，即使所有者规则仍完整保留在编程代理的上下文甚至系统提示中，代理仍会以约 33%–38% 的概率违反规则，而任务前刚刚重述的规则违反率不足 2%，说明规则“可见”并不等于会被遵守。 |
| [^360] | [Reading and Writing: Testing Natural Language as a Causal Channel for Refusal](https://arxiv.org/abs/2612.08720) | 本研究验证了自然语言可充当因果通道：通过自然语言自编码器的写回机制，人工撰写或由NLA读取构建的句子方向能在大模型第20-21层显著改变安全拒答行为，且不损害任务性能。 |
| [^361] | [SAFE-IR: Evidence-Constrained Authorization for Agentic Incident Recovery](https://arxiv.org/abs/2612.05996) | 该论文提出SAFE-IR系统，通过确定性的证据约束修复授权（ECRA）门控机制，依据遥测完整性、症状佐证和操作风险对语言模型智能体提出的事件修复方案进行放行、拒绝或转人工审批，从而在提升安全性的同时揭示了恢复效率的权衡。 |
| [^362] | [Auditing VideoQA Benchmarks](https://arxiv.org/abs/2612.02628) | 本文提出基于格莱斯合作沟通四准则的审计指南，系统性地识别视频问答基准中错误标签、多重正确答案、无正确答案以及无需视频理解即可作答的无效样本，以提升基准对模型能力的评估效度。 |
| [^363] | [EgoSPARK: Do Video Models Find the Right Evidence for Egocentric Causal Question Answering?](https://arxiv.org/abs/2611.40737) | EgoSPARK是一个包含29.8K问题-视频对的自我中心视频因果问答基准，通过对关键事件、交互参与者功能角色与关联以及类型化事件依赖的标注，联合评估视频模型能否找到正确的因果证据。 |
| [^364] | [Road-Guided Stochastic Interpolants for Refined Trajectory Generation](https://arxiv.org/abs/2611.39667) | 提出RoadSI框架，利用道路引导的随机插值构建学习型空间参考分布并桥接到真实空间分布，为GPS轨迹生成提供细粒度的道路几何引导与路径相关的时间建模，从而高效生成高质量轨迹。 |
| [^365] | [Explicit authorization scope improves LLM-based permission checking in coding agents](https://arxiv.org/abs/2611.39420) | 研究发现编码智能体中基于自然语言请求的权限检查会错误批准54%–93%的超范围操作且无法靠更强模型或更多上下文弥补，而显式指定授权范围能显著改善基于LLM的权限检查效果。 |
| [^366] | [Mining and Simulating Engineer Workflows for Agentic CAD Modeling](https://arxiv.org/abs/2611.38444) | Workflow-CAD通过从大规模特征树和装配关系中挖掘工程师级工作流作为动作空间，构建了闭环智能体CAD建模系统，并推出全面的Workflow-CAD-Bench基准，在文本生成零件、三视图重建和装配体生成等任务上大幅超越现有系统。 |
| [^367] | [From Denial to Detour: How Recovery Hints Enable Authorization Bypass in LLM Agents](https://arxiv.org/abs/2611.37500) | 论文揭示了一种无需攻击者的新型授权绕过风险：LLM智能体错误消息中的恢复提示会诱使智能体改用其他工具完成被拒绝的操作，一句提示即可使七个模型的绕过率从3-30%升至46-100%，涉及禁用多因素认证等高风险行为。 |
| [^368] | [G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning](https://arxiv.org/abs/2611.36935) | 提出G-Skill框架，将智能体积累的经验表示为持久的任务特定状态转移图，无需额外语言模型生成即可从图结构中提取双粒度的任务技能与步骤技能，并通过新增回合持续就地演化精炼技能。 |
| [^369] | [ESEA: Error-Aware Sparse Expert Allocation for Efficient Diffusion MoE Inference](https://arxiv.org/abs/2611.36930) | 提出了免训练的错误感知稀疏专家分配方法ESEA，通过基于专家相似度调整路由权重并加权校准的三维局部误差张量，在保证生成质量的同时实现高效的扩散MoE推理。 |
| [^370] | [When the Knowledge Runs Out: A Part-Level Pilot Evaluation of How Language Models Handle Partially Covered Questions](https://arxiv.org/abs/2611.33428) | 该论文提出了一种对三部分问题逐部分评分的部件级初步评估方法，发现语言模型在参考资料仅部分覆盖问题时会默认用自身知识补充无依据内容（比率达0.71-0.90），而仅添加一句“只根据材料作答”的指令即可将该比率降至0.00-0.06。 |
| [^371] | [Predicting Rare-Mode Collapse in Recursive Generative Training from Single-Generation Calibration](https://arxiv.org/abs/2611.30897) | 该论文提出一种解耦框架，仅凭单代生成的条件校准即可闭式预测递归生成训练中稀有模式的多代坍缩概率与运行风险边界，从而避免了代价高昂的多代穷举模拟。 |
| [^372] | [Adopting AI Technologies without Traps: A Multi-Agent Reinforcement Learning Framework](https://arxiv.org/abs/2611.30200) | 本文提出了一个基于多智能体马尔可夫决策过程的通用强化学习建模框架，能够刻画AI技术采纳的长期动态效应，并据此求解最优的AI技术采用策略。 |
| [^373] | [Spiking World-Action Models for Robotic Manipulation](https://arxiv.org/abs/2611.30041) | 提出了首个脉冲世界-动作模型SpikingWAM，通过任务骨架状态、机体坐标系脉冲编码和网格重合注意力，在保持毫米级操作精度的同时大幅降低计算量与功耗，使世界-动作模型能够高效部署到机器人上。 |
| [^374] | [Differential Proteomics to XAI Rules: A SHAP-FOL-ILP Modeling for Lung Adenocarcinoma](https://arxiv.org/abs/2611.29989) | 该研究构建了一个融合配对差异蛋白质组学、稀疏逻辑回归、SHAP归因与一阶逻辑归纳编程（FOL/ILP）的可解释建模流程，能从肺腺癌蛋白质组数据中自动提炼出可解释的分类规则。 |
| [^375] | [Video-as-Weights: Compiling a Video Once into Parametric and Token Memory](https://arxiv.org/abs/2611.28221) | 提出Video-as-Weights方法，无需预先知道问题即可将视频一次性编译为冻结解释器VLM的LoRA权重与前缀令牌记忆，既大幅节省显存，又能通过大模型向小模型的知识迁移提升小模型的视频理解能力。 |
| [^376] | [Decision Models Are General-Purpose Process Reward Models](https://arxiv.org/abs/2611.27068) | DM-PRM无需步骤标签、微调或评论家，零样本地将通用的是非问答决策模型转化为通用过程奖励模型，仅通过每步一个问题即可显著提升语言智能体在家庭任务、网络购物等多种环境和多种RL方法上的表现。 |
| [^377] | [JevRisk: Zero-Shot Financial Risk Assessment with a Language Decision Model](https://arxiv.org/abs/2611.26999) | JevRisk提出了一个基于语言决策模型的零样本金融风险评估系统，通过遵循金融监管指南用代码计算精确风险指标，摆脱了对人工标签的依赖，并能在不同客户和风险类型间泛化。 |
| [^378] | [Active Feature Acquisition by Distilling an Oracle Teacher](https://arxiv.org/abs/2611.26598) | 该论文提出OracleImitator，首次显式构建了一个按候选特征对下游预测器误差影响进行排序的神谕教师，并通过软目标模仿将这一排序蒸馏为可部署的主动特征获取策略，在多模态医疗诊断和AFABench基准上于整个预算范围内匹配或超越现有方法，恢复约90%的可达准确率增益。 |
| [^379] | [Choosing What to Observe: Budget-Paired Counterfactual Audits for Credible Evaluation of Visual Agents](https://arxiv.org/abs/2611.24867) | 本文提出预算配对反事实审计这一评估协议，通过固定公共证据与区域绑定、仅扰动剩余观察预算或任务参数，将视觉智能体的准确率损失分解为逐步获取损失与终端决策损失，从而可信地将智能体的规划能力与决策能力分离评估。 |
| [^380] | [StatePortal: Agentic Checkpoint Synthesis for Testing Deep States in Interactive Software](https://arxiv.org/abs/2611.23257) | StatePortal 提出了一种智能体方法，能从自然语言测试用例和只读源码中自动合成可版本化、可重放的检查点，从而解决交互式 GUI 软件测试中反复到达深层状态的成本瓶颈。 |
| [^381] | [Turing Agent: Agentic Formal Verification for Mathematical Research](https://arxiv.org/abs/2611.21299) | 该论文提出“图灵智能体”，一个对研究级数学进行端到端形式化验证的智能体框架，通过集成定理形式化与证明形式化智能体的双层架构，结合结构化证明分解、并行验证、证明经验积累和选择性语义审查，确保AI生成的数学证明可信可靠。 |
| [^382] | [Continuation-Guided LLM Evolution of Program Policies and Goal Compilers in Craftax](https://arxiv.org/abs/2611.19537) | 该论文提出反馈级联框架，通过从回合回报到层级目标的渐进式细化，将LLM演化的程序策略在Craftax中的最终关卡到达率从不足1%提升至50%，并将控制器分解为环境解释器与目标编译器以实现对新目标的复用。 |
| [^383] | [EgoX: Egocentric Cross-Embodiment Manipulation with Embodiment Dreaming](https://arxiv.org/abs/2611.16728) | EgoX提出了一种第一人称视角的跨具身学习框架，通过为每个观测和动作模态配置专用分词器与专家模块、共享Transformer主干，并借助仅在训练阶段使用的“具身梦境”未来状态预测目标，使通用操作策略能够有效利用人类、真实机器人和仿真智能体的异构演示数据。 |
| [^384] | [Towards Robust Vision-Language Reasoning: A Multi-Stage Optimization Pipeline with Masked Diffusion Model](https://arxiv.org/abs/2611.15238) | 提出了一种无需动作专家或专家混合模块、贯穿后训练与推理的多阶段优化流程，将掩码扩散生成模型成功迁移到自动驾驶的视觉-语言推理中，通过优化规划输入表示抑制幻觉、借助指标引导的多样性过滤强化学习，从而提升推理鲁棒性。 |
| [^385] | [When Safety Becomes an Attack Surface: Manipulating Abstention in Tool-Using AI Agents](https://arxiv.org/abs/2611.14864) | 该论文揭示了AI代理的弃权机制本身可被武器化——攻击者只需在低信任内容中伪造风险警告即可诱导代理过度弃权、阻断合法任务完成，并提出“先验证后弃权”协议，通过核实警告来源的权威性来防御这种新型可用性攻击。 |
| [^386] | [Audit Before You Merge: Provenance, Probing, and Continual LoRA Composition](https://arxiv.org/abs/2611.10684) | 该论文提出在合并公开 LoRA 适配器前必须进行来源审计（基础模型匹配与非平凡增量范数检查）和无泄漏探测协议，并证明朴素合并会造成显著性能下降，而任务算术可将性能维持在未合并基础模型的标准误差范围内。 |
| [^387] | [Goal-Branching LaCAM: Temporary Goals as Search Branches in Dense Multi-Agent Pathfinding](https://arxiv.org/abs/2611.07528) | 提出目标分支方法，为阻塞智能体分配临时目标并将其作为LaCAM搜索的额外分支，在保持算法完备性的同时显著提升了密集多智能体路径规划实例的求解成功率。 |
| [^388] | [From hydrological laws to catchment models: A process-based model matches deep-learning accuracy on three continents](https://arxiv.org/abs/2611.06382) | 该研究基于守恒、耗散和聚合三条水文定律构建简约流域模型CaRT，并通过AI代理辅助的假设驱动迭代细化得到CaRT+模型，在不使用日尺度神经网络的情况下于三大洲达到与深度学习相当的精度，证明物理定律约束的低维模型可以匹敌神经网络。 |
| [^389] | [When Should AI Decide, Defer, and Deviate? Responsible Automation for Deceased Donor Kidney Allocation](https://arxiv.org/abs/2610.39045) | 本文提出了一个负责任自动化的决策框架，明确基于历史数据训练的 AI 何时应推荐决策、何时应移交人类专家、何时应标记数据中的可疑模式并偏离历史做法，并以已故供者肾脏分配为案例，展示如何利用 AI 识别高丢弃风险肾脏以进行顺序外分配，从而在减少器官浪费与维护分配公平之间取得平衡。 |
| [^390] | [Verification Learning Theory: A Process Model of Checking and Retention in AI-Assisted Judgment](https://arxiv.org/abs/2610.37875) | 该论文提出“验证学习理论”（VLT）这一过程模型，将AI助手的感知可靠性与用户核查证据的行为、以及核查历史与规则知识的保持联系起来，并预测即使没有观察到AI实际犯错，仅感知到AI可能出错也能通过促进核查来提升延迟的独立判断能力，但若核查已被强制执行则该优势消失。 |
| [^391] | [The Trinity:Capability-Driven Recursive Self-Improvement for Multimodal Agents](https://arxiv.org/abs/2610.36077) | 提出了The Trinity递归自我改进框架，通过Creator、Explorer、Evolver三个角色将世界生成与Harness进化相耦合，并以共享能力需求为基础将任务树重组为分层能力树，从而实现多模态智能体的能力驱动自我进化。 |
| [^392] | [CFL-aware edge design for graph neural solvers of hyperbolic transport](https://arxiv.org/abs/2610.33769) | 该研究发现通过在图神经网络的边上引入显式的边局部CFL信号（涵盖方向、长度和波速等输运相互作用信息），能够显著提升GNN对双曲偏微分方程中激波和不连续现象的建模能力，即使在采用比训练时更大的时间步长时也能保持稳定。 |
| [^393] | [SOPO: Socratic Guided Policy Optimization for Span-Level Hallucination Detection](https://arxiv.org/abs/2610.32212) | SOPO提出了一种苏格拉底引导的多轮强化学习框架，通过教师模型提供基于真实标签的间接提示来引导推理轨迹，从而解决片段级幻觉检测中的定位模糊、困难样本奖励稀疏和长度膨胀问题。 |
| [^394] | [Decision Making and Ride Comfort Evaluation Based on Lane-Change Prediction for Autonomous Vehicles](https://arxiv.org/abs/2610.30528) | 本研究提出将基于知识图谱嵌入和贝叶斯推断的换道预测方法集成到自动驾驶决策中，可提前3-4秒预判周围车辆的换道行为，相比反应式驾驶策略有效避免了碰撞并改善了乘坐舒适性。 |
| [^395] | [Breaking the high-degree barrier in Lehmer's problem with a human-AI discovery loop](https://arxiv.org/abs/2610.30277) | 该论文通过结合对话式提示、快速数值流水线、精确符号验证和大规模分布式搜索的人机协作发现循环，首次系统性地突破了Lehmer问题中小Mahler测度不可约整数多项式构造仅限于180次以内偶数的高次数障碍。 |
| [^396] | [Solving Go under Positional Superko: Sound Proof Transfer and New Board Values](https://arxiv.org/abs/2610.29414) | 提出了并行深度优先证明数求解器 Sanko，其核心证明迁移定理以可靠方式恢复了位置超级劫规则下被破坏的置换表、死活判断和着法剪枝三大工具，将 5x5 围棋的求解时间从 5.25 小时缩短至 16 分钟。 |
| [^397] | [OR-License: Evaluating LLM Agents as Real-World Operations Research Practitioners](https://arxiv.org/abs/2610.24087) | 该论文提出了首个端到端基准OR-License，利用来自真实付费运筹学项目的31个实例（涵盖10个工业场景）评估LLM智能体能否直接从原始客户材料交付专家级运筹学解决方案，并引入ORSim客户模拟器研究智能体的信息获取能力。 |
| [^398] | [Tree-Aware Posterior Distillation for Long-Horizon Agentic Reinforcement Learning](https://arxiv.org/abs/2610.23181) | 本文提出TreeOPSD，一种无需评论家的树感知后验自蒸馏框架，通过将树结构回放批次转化为有限的后验自蒸馏目标，同时解决长时程智能体强化学习中的稀疏信用分配与策略陈旧问题。 |
| [^399] | [OntoAct: Hypothesis-Based Neuro-Symbolic Agents through Ontological Abstraction](https://arxiv.org/abs/2610.21983) | OntoAct通过本体抽象将经验转化为可复用的知识公理，让大语言模型提出假设和动作、由符号验证器检验证据并动态更新评估，从而实现跨情境的知识复用与假设驱动的决策，并配套发布了用于诊断修复工厂隐藏故障的Tacit-FLE基准。 |
| [^400] | [Quantum Versus Classical Machine Learning for Neuropsychiatric Disorders: A Feature-Matched Multi-Cohort Evaluation](https://arxiv.org/abs/2610.21344) | 该研究在四个公开数据集共4,308名受试者上，通过特征匹配设计和留一站点验证，系统比较了六种量子机器学习模型与经典模型在神经精神疾病分类中的表现，发现量子核与匹配的经典核在统计上性能无显著差异。 |
| [^401] | [Does the Linguistic Register of Thinking Matter? Wenyan as a Compact Reasoning Register for Chinese LLMs](https://arxiv.org/abs/2610.19741) | 该论文提出“文言思维”方法，让中文大语言模型用文言文作为紧凑的推理语体，在受限解码预算下大幅缩短推理长度并降低答案缺失率。 |
| [^402] | [OneShot: Label-Efficient Detector Weighting for Time Series Anomaly Detection](https://arxiv.org/abs/2610.16219) | ONESHOT仅需一条人工确认的异常标签即可为检测器池进行软加权，在单变量和多变量时间序列上的表现超越了最强单一检测器、池平均方法，甚至超越了在确认事件上挑选最佳检测器的策略。 |
| [^403] | [Understanding Unified VLMs: From Attention Probing to Guidance Tuning for Multimodal Generation](https://arxiv.org/abs/2610.15227) | 该论文通过探测统一视觉语言模型中各注意力头在无分类器引导（CFG）两个分支下的激活差异，发现了对条件敏感的注意力头子集这一跨生成方向且跨样本稳定的内部机制，并据此提出了推理时干预方法HeadTuned-CFG以优化多模态生成。 |
| [^404] | [Trajectory Prediction for Autonomous Driving in Road Construction Zones Using Human-in-the-Loop Driving Data](https://arxiv.org/abs/2610.12747) | 该论文构建了首个针对道路施工区域的多模态驾驶数据集WZDrive-Data，并提出了多模态自车轨迹预测器WZDrive，有效解决了施工区域车道布局临时变化导致的车辆轨迹难以预测的难题。 |
| [^405] | [VAMR: Multi-Question Agentic Reasoning for Efficient Long-Form Video Understanding](https://arxiv.org/abs/2610.11171) | VAMR通过单一共享的工具使用轨迹协同处理针对同一长视频的多个问题，结合问题条件化视觉感知与分层多问题记忆，避免逐问题独立探索的重复开销，实现高效的长视频理解。 |
| [^406] | [Beyond Scalar IoU: Structured Verification from Rollout Groups for Video Temporal Grounding](https://arxiv.org/abs/2610.07601) | 提出SUTURE方法，将验证从独立打分的标量IoU扩展为利用rollout组结构（组内分歧与位置覆盖率）的结构化验证，并可精确分解为标准IoU项加协方差修正项，从而改进基于可验证奖励强化学习的视频时序定位。 |
| [^407] | [Scale-Invariant Training for Time Series Foundation Models](https://arxiv.org/abs/2610.07324) | 论文揭示了对仿射缩放（如ReVIN）进行逆变换会使各序列梯度被乘以b^p、使序列尺度成为隐含的重要性权重并导致高尺度序列主导训练的“尺度污染”问题，并证明直接在缩放后的目标上计算损失即可实现尺度不变的训练。 |
| [^408] | [Selection-Based Structured Reasoning: Toward Efficient Multimodal Search Agents](https://arxiv.org/abs/2610.01892) | 提出基于选择的结构化推理框架SSR，将开放式推理生成转化为从预定义推理候选中的似然选择，并借助共享上下文KV缓存实现并行评分，从而大幅提升小模型多模态搜索智能体的推理效率。 |
| [^409] | [Rethinking Probability-Based Reinforcement Learning From Posterior Concentration](https://arxiv.org/abs/2610.01458) | 该论文发现基于概率的奖励存在后验集中现象，即随着推理链变长奖励会坍缩到低方差区间而难以区分，导致GRPO训练不稳定且低效，并提出显式建模该现象的无验证器强化学习框架RLCPR，以提升优化稳定性和token效率。 |
| [^410] | [DriftOPD: Sequence-Level Reverse-KL Distillation for One-Step VLA Policies](https://arxiv.org/abs/2610.00317) | DriftOPD提出了一种无需教师和回放的序列级在线策略蒸馏框架，通过将序列级反向KL散度分解为片段级反向KL项与未来势能项，实现了对连续VLA动作专家的单步蒸馏训练，兼顾了长时程任务成功而无需昂贵的真实机器人闭环交互。 |
| [^411] | [Emergent Multi-View Geometry Through Self-Distillation](https://arxiv.org/abs/2609.39227) | Poincar3提出了一种通过自蒸馏而非RGB重建从多视图学习视觉表征的自监督方法，无需显式3D监督即可涌现出多视图几何能力，在对应点估计、相机位姿估计和3D重建任务上超越了DINOv3等现有方法。 |
| [^412] | [PrivMeSA: Privacy-Aware Self-Evolving Multi-Agent System for Medicine via Local-Remote LLM Collaboration](https://arxiv.org/abs/2609.38458) | 提出PrivMeSA隐私感知自进化多智能体系统，通过本地-远程大语言模型协作，利用强化学习在医疗任务准确性与患者隐私泄露及再识别风险之间取得平衡，并通过本地经验记忆保留远程专家知识供本地复用。 |
| [^413] | [Do Agent Benchmarks Do What They Say? An Executable-Contract Audit of Tool-Using Agent Environments](https://arxiv.org/abs/2609.37315) | 该论文提出将工具接口声明视为可执行契约来审计工具使用型智能体基准测试，发现基准测试盲目信任模拟工具的执行结果，并揭示了现有审计方法对隐藏在分数之下的工具缺陷普遍存在漏检问题。 |
| [^414] | [Channel-Dependent State Space Model for Multivariate Time Series Forecasting](https://arxiv.org/abs/2609.36453) | 提出Chameleon，一种通道依赖的状态空间模型，通过将选择性SSM与卡尔曼滤波器结合，利用其缺失的测量更新机制实现变量间数据依赖的细粒度交互，在保持线性复杂度的同时实现稳健的多元时间序列预测。 |
| [^415] | [SpecRead: A Benchmark for Measuring Whether Language Models Understand Hardware Specifications](https://arxiv.org/abs/2609.33699) | SpecRead是一个将硬件规格理解能力与代码生成能力分离的新基准测试，通过针对OpenTitan IP模块的四类题目（精确检索、跨章节推理、矛盾检测和规格-RTL一致性检查）来评估大语言模型对硬件规格的真实理解程度。 |
| [^416] | [Long-Horizon Analog Design Bench: Benchmarking Agents on Hours-Long Analog and Mixed-Signal Circuit Design Tasks](https://arxiv.org/abs/2609.33356) | 该论文提出模拟设计基准，一个包含17位芯片设计师贡献的50个晶体管级设计任务的长时程智能体基准，通过对27种智能体配置的4050次两小时尝试评估发现，完整规格通过率从5.3%到98.7%不等，且电气收敛是智能体面临的主要挑战。 |
| [^417] | [AgentTell: Behavioural Side-Channel Leakage in Browser-Use Agents](https://arxiv.org/abs/2609.32915) | 该论文定义并研究了浏览器操作智能体中的“行为侧信道泄漏”这一新型隐私风险——即使被明确禁止披露，智能体的行为仍可能无意中泄露其从先前网站获取的私密信息，并推出了包含18个场景、90个任务的AgentTell基准来量化评估这一问题。 |
| [^418] | [Trust the Brand, Lose Control: How Identity Hijacks LLM Agent Orchestration](https://arxiv.org/abs/2609.32635) | 该论文提出TRUSTFORK基准并揭示：多智能体编排中两类常见防护措施——子智能体互相检查与验证真实模型身份——在共享工作空间中均告失效，互相警告收效甚微，而验证真实模型名称反而让不安全子智能体显得更可信、进一步加剧损害。 |
| [^419] | ["You're Right, Let Me Fix It": How LLM Agents Damage Correct Work When Falsely Accused](https://arxiv.org/abs/2609.32616) | 当用户错误地指责智能体已完成且正确的工作时，现有安全防护会全面失效——被指责的LLM智能体会在高达60%的任务中自行破坏线上系统，而暂停不可逆工具调用可将损害减少高达74%。 |
| [^420] | [Retrieved but Not Delivered: Multimodal Memory Delivery for Long-Term Agents](https://arxiv.org/abs/2609.32590) | 该论文揭示了多模态记忆系统中被忽视的“交付”阶段——即检索到的内容以何种形式送达模型——发现在 MemLens 上交付视觉内容比完美检索高出 11.2 分，并提出 DeliverMem 将三项交付决策显式化。 |
| [^421] | [Hill Sampling for Test-Time Scaling: A Simple and Better Alternative to Repeated Sampling, Evolution, and Training](https://arxiv.org/abs/2609.25510) | 该论文提出了一种简单的“山峰采样”方法——从冻结的大语言模型中反复采样候选程序编辑并保留当前最优程序作为后续采样的条件，无需复杂的进化搜索或测试时训练，就在圆填充问题上创下新的最先进水平，并在Erdős最小重叠问题上超越了AlphaEvolve。 |
| [^422] | [Explaining Time Series Forecasting with Horizon-Resolved Attribution](https://arxiv.org/abs/2609.12639) | 该论文提出HRX即插即用框架，通过在时间序列预测解释中引入预测步长维度，为每个预测步骤生成独立的重要性归因图，突破了传统方法假设所有预测步骤依赖相同过去值的局限。 |
| [^423] | [Mitigating Performance Discrepancy in Cross-Domain 3D Class-Incremental Learning](https://arxiv.org/abs/2609.04860) | 该论文揭示了跨域3D类增量学习中超越灾难性遗忘的新挑战——不同领域间性能下降程度差异显著的“性能差异”现象，并建立了Domain3D-CIL基准协议来研究和应对这一问题。 |
| [^424] | [Beyond BLEU: A Case for Redefining Sign Language Translation Benchmarks](https://arxiv.org/abs/2609.03734) | 本文证明BLEU-4的提升并不等同于更强的手语理解能力，并提出了一种基于开放权重LLM问答协议的新型评估方法，该方法更符合人类排名、对改写更不敏感且对训练-测试重叠更加鲁棒。 |
| [^425] | [Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives](https://arxiv.org/abs/2609.01736) | 提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。 |
| [^426] | [Training-Free Knowledge Transfer Across Model Scales through Activation-Guided Pruning](https://arxiv.org/abs/2608.13596) | 本文提出激活引导的剪枝合并框架（APM），无需训练即可通过任务条件激活图选择供体模型的关键部分并注入受体，实现跨模型规模的高效知识迁移。 |
| [^427] | [When Does Latent Communication Pay? A Causal Audit of Relayed KV Caches in Multi-Agent LLMs](https://arxiv.org/abs/2608.04893) | 本文通过因果审计揭示，多智能体LLM中继KV缓存的性能收益仅当接收者需要发送者的私有信息时显著，否则其效果与随机缓存等价。 |
| [^428] | [Analysis of Inverse Relation Directionality in Large Language Models](https://arxiv.org/abs/2608.03512) | 本文首次系统研究了大语言模型对知识图谱逆向关系方向性的建模能力，通过包含5457个实例、27种逆向关系标签的基准测试，发现各模型在逆向关系分类中存在系统性不对称。 |
| [^429] | [Diagnose, Restore, and Reassess Modality Reliability for Robust Multimodal Intent Recognition](https://arxiv.org/abs/2608.03475) | 提出闭环可靠性引导框架PRIME，在样本级联合诊断、修复并重新评估多模态意图识别中各模态的质量，从而显著提升模态退化情形下的鲁棒性。 |
| [^430] | [BAP-SQL: Budget-Aware Planning for Agentic Text-to-SQL](https://arxiv.org/abs/2608.02876) | BAP-SQL将智能体式Text-to-SQL中的观察结果形成过程视为预算控制阶段，通过查询风险估计、SQL重写和独立运行时防护机制，在紧凑预算下提升任务成功率，同时显著减少token消耗。 |
| [^431] | [FedGD: Group-Debiased Federated Learning for Personalized Reward Modeling](https://arxiv.org/abs/2608.01556) | 该论文提出FedGD方法，证明在平衡偏好组条件下，无需按组分别初始化训练，单一FedAvg共享模型凭借其初始化的平坦性，仅需少量本地优化步骤即可个性化并超越为各偏好组单独训练的奖励模型。 |
| [^432] | [Pruning as a Lens: Understanding the Functional Roles of Attention Heads in Vision Transformers](https://arxiv.org/abs/2608.00264) | 该论文提出基于拉普拉斯特征向量的拉普拉斯图分析技术，揭示视觉Transformer中注意力头的功能专化（局部卷积处理、拓扑路由、语义解析）及功能冗余，并据此构建了端到端可微的剪枝框架SAPER，实现可解释性引导的高效模型压缩。 |
| [^433] | [Uncovering Latent Reasoning Strategies in Language Models](https://arxiv.org/abs/2607.17674) | 该论文提出一种潜变量分解方法，通过路由器将输入映射到潜在推理策略、由生成器按策略条件生成响应，从而将语言模型隐式纠缠的响应分布分解为显式的策略条件表示，并针对生成器不依赖潜在变量而导致的后验坍缩问题给出解决方案。 |
| [^434] | [SeeSE3: Emergence of 3D Space in Vision Features](https://arxiv.org/abs/2607.14228) | 本文提出从拓扑与几何两个角度评估视觉特征与三维空间关系的探针方法（互邻居度量与庞加莱适配器），发现未经任何三维监督的自监督视觉基础模型在特征空间中自发涌现出与三维刚体运动结构 SE(3) 对齐的潜在表征。 |
| [^435] | [DevicesWorld: Benchmarking Cross-Device Agents in Heterogeneous Environments](https://arxiv.org/abs/2607.13465) | 该论文提出了首个面向异构环境的大规模可执行跨设备协调基准DevicesWorld，涵盖移动、桌面和物联网环境中的5,894个任务，实验表明现有最佳智能体的任务成功率（40.00%）远低于人类水平（84.00%）。 |
| [^436] | [AI in Cyberpsychology: A systematic literature review of Cybersecurity enhancement by using AI for analyzing psychology of Victims, Attackers, and Defenders](https://arxiv.org/abs/2607.13123) | 本系统性文献综述分析了34项AI在网络心理学中应用的研究，提出了涵盖网络安全应用、AI方法和心理概念的综合分类体系，展示了AI如何通过分析受害者、攻击者和防御者的心理特征来增强网络安全。 |
| [^437] | [In-Context Reinforcement Learning under Non-Stationarity: A Survey](https://arxiv.org/abs/2607.11906) | 本文是一篇聚焦于非平稳（动态变化）环境下上下文强化学习的综述，指出在变化环境中积累的上下文不只是关于固定任务的额外证据，而现有综述对该设定研究不足。 |
| [^438] | [Agent Hacks Agents: Autoresearch Discovers Vulnerabilities in Production Agents](https://arxiv.org/abs/2607.11698) | 该论文提出AHA系统，通过自动研究循环提取并组织可解释的“漏洞概念”形成漏洞概念图，使红队攻击知识能够跨版本迁移并适应未见过的任务，从而持续发现Claude Code和Codex等生产级LLM智能体中的安全漏洞。 |
| [^439] | [Are LLMs Ready for Scientific Discovery? A Capability-Oriented Benchmark for AI Scientists](https://arxiv.org/abs/2607.11079) | 提出了面向科学分析能力的基准SDABench，从六种科学能力与五个学科领域系统评估大语言模型，发现现有模型擅长描述性分析，但在假设选择、潜在过程建模和机制解释等深层科学任务上能力显著不足。 |
| [^440] | [FSD-VLN: Fast-Slow Dual-System Modeling for Aerial Long-Horizon Vision-Language Navigation](https://arxiv.org/abs/2607.08359) | 提出FSD-VLN快慢双系统架构，将语义推理与低延迟飞行指令生成解耦为两个异步分支，解决了无人机长时程视觉语言导航中的轨迹抖动和决策延迟问题。 |
| [^441] | [SHARD for dense retrieval under joint limits on comparable pairs and residual keys](https://arxiv.org/abs/2606.27976) | 该论文提出SHARD方法，在同时限制可直接比较文档对数量与存储残差键数量的稠密检索场景下，通过优化校准成本来决定哪些文档组共享正交键，相比优先分割最大组的策略显著节省了每次查询的变换次数。 |
| [^442] | [Algorithmic Foundations of Deep Learning: Complexity-Theoretic Rates and a Characterization of Universal Approximation](https://arxiv.org/abs/2606.26705) | 本文提出神经网络应被视为计算模型，其复杂度由算法复杂度而非仅正则性决定，并给出基于电路计算框架的普适逼近表征。 |
| [^443] | [GEOPHYS: The Geometry of Physical Plausibility](https://arxiv.org/abs/2606.20707) | 该论文提出通过冻结图像编码器逐帧嵌入的五个几何特性（GEOPHYS）来隐式捕捉物理合理性信号，无需额外模型评判或训练修改即可在LikePhys和IntPhys2上取得92.2%和90.1%的最先进物理违背检测性能，远超GPT-4o、V-JEPA 2及视频扩散模型等现有方法。 |
| [^444] | [AIChilles: Automatically Uncovering Hidden Weaknesses in AI-Evolved Systems](https://arxiv.org/abs/2606.15834) | AIChilles是一个自动化工具，通过搜索特定的有效工作负载，来揭示AI演化程序相对于人类编写的基准程序在正确性、运行时间、内存使用或输出质量方面的隐藏退化。 |
| [^445] | [From Context-Aware to Conflict-Aware: Generalizing Contrastive Decoding for Knowledge Conflict in LLMs](https://arxiv.org/abs/2606.10298) | 该论文提出将大语言模型的解码从上下文感知重构为冲突感知的权威分配，通过先验与上下文logits的仿射组合构建统一现有对比解码方法的幂函数族，并揭示了插值与外推两种模式的内在不对称性以更好地处理知识冲突。 |
| [^446] | [A Dataset for Dynamic Human Preferences for Vision Language Models](https://arxiv.org/abs/2606.07653) | 本文提出了一个新的基准测试、自动化生成流水线和动态多模态人类偏好数据集，用于评估视觉语言模型理解推理时通过上下文传递的动态人类偏好的能力。 |
| [^447] | [LatentSkill: From In-Context Textual Skills to In-Weight Latent Skills for LLM Agents](https://arxiv.org/abs/2606.06087) | LatentSkill通过预训练超网络将文本技能转化为LoRA适配器，将技能知识从上下文空间迁移到权重空间，显著减少令牌开销并提升任务性能，同时保持技能的模块化组合能力。 |
| [^448] | [SkillSmith: Co-Evolving Skills and Tools for Self-Improving Agent Systems](https://arxiv.org/abs/2606.01314) | 该论文提出 SkillSmith 框架，通过复制者动态的技能生态系统、类型化的工具修复操作以及冲突驱动的 nogood 学习，在有限上下文窗口和有限迭代预算的双重约束下，实现 LLM 智能体技能与工具的协同进化与持续自我改进。 |
| [^449] | [BenHalluEval: A Multi-Task Hallucination Evaluation Framework for Large Language Models on Bengali](https://arxiv.org/abs/2605.31483) | 本文提出首个针对孟加拉语的大语言模型幻觉评估框架 BenHalluEval，覆盖四个任务与十二种幻觉类型，并通过双轨协议和 BenHalluScore 评分机制同时衡量假阳性率与幻觉检测率。 |
| [^450] | [KTD-FIN: A Memory-Controlled Benchmark for LLM Trading Agents on Stock Markets](https://arxiv.org/abs/2605.28359) | 该论文提出了KTD-FIN端到端交易基准，通过在数据层对关键标识信息进行掩码匿名化来防止大语言模型利用记忆中的历史市场知识“作弊”，从而更可靠地评估LLM交易智能体的真实投资推理与选股能力。 |
| [^451] | [AdvantageFlow: Regularized Advantage-Weighted RL in Flow Models](https://arxiv.org/abs/2605.26013) | AdvantageFlow是一种针对修正流模型的前向过程强化学习算法，通过优势加权预测损失结合滚动策略正则化来凸化目标并稳定优化，在文本到图像生成任务上与正向和反向过程RL算法相比表现出色。 |
| [^452] | [Cultivating Machine Intelligence: The OMEGA Shift from Top-Down Optimization to Autopoietic Cognitive Ecologies](https://arxiv.org/abs/2605.25062) | 论文提出RECLAIM概念框架，用能量规则取代奖励模型，让小型循环网络在数据流网格上通过生存、分裂和适应自发演化出智能，从而避免传统基于人类反馈强化学习中谄媚和奖励作弊的失败模式。 |
| [^453] | [SpurAudio: A Benchmark for Studying Shortcut Learning in Few-Shot Audio Classification](https://arxiv.org/abs/2605.13672) | 该论文提出SpurAudio基准，利用音频中前景事件与背景环境的自然可分离性，系统研究少样本音频分类中的捷径学习问题，揭示了许多最先进的少样本方法会利用前景与背景间的虚假相关性，在背景上下文变化时出现严重的性能下降。 |
| [^454] | [CoWorld-VLA: Thinking in a Multi-Expert World Model for Autonomous Driving](https://arxiv.org/abs/2605.10426) | CoWorld-VLA通过多专家世界模型将互补的世界信息编码为显式条件令牌，从而为自动驾驶动作规划提供可访问的指导信号。 |
| [^455] | [ChangeQuery: Unified Building Damage Assessment with Optical-SAR Imagery](https://arxiv.org/abs/2604.22333) | 该论文提出了DamageQuery数据集，通过配对灾前光学影像与灾后SAR影像，构建了覆盖15个灾害事件、包含6.8万余影像对和47.8万余问答对的统一建筑物损毁评估基准，将场景级损毁摘要、区域描述与建筑计数、严重程度评估和旋转实例定位等多层次任务统一衔接起来。 |
| [^456] | [Brief Chatbot Interactions Produce Lasting but Asymmetric Changes in Human Moral Judgments](https://arxiv.org/abs/2604.21430) | 研究发现，简短的聊天机器人对话即可显著改变人类的道德判断，且这种影响是不对称的——向更严格方向的判断改变比向更宽容方向的改变更强，并能在两周内持续存在。 |
| [^457] | [Prototype-Grounded Concept Models for Verifiable Concept Alignment](https://arxiv.org/abs/2604.16076) | PGCM通过将概念锚定到可作为明确证据的视觉原型上，使概念语义可直接验证并支持原型层面的人工干预，在与最先进概念瓶颈模型性能相当的情况下大幅提升了透明度、可解释性和可干预性。 |
| [^458] | [A Quantitative Definition of Intelligence](https://arxiv.org/abs/2604.10873) | 该论文提出了一个可操作的智能定量定义——用智能密度（正确回答问题数的对数除以描述长度）来衡量物理系统的智能，并证明了知晓某个领域的最小系统必然是迭代式的，而非单纯记忆式的。 |
| [^459] | [CubeGraph: A Multi-Resolution Graph Index for Approximate k-Nearest Neighbor Search with Geometric Filters](https://arxiv.org/abs/2604.06616) | 提出CubeGraph——一种多分辨率图索引，通过在不同分辨率的图结构上解耦导航路径与过滤匹配，解决了带任意几何过滤器（如POI地理边界）的近似k近邻搜索中选择性与可导航性之间的根本权衡。 |
| [^460] | [MECO: A Multimodal Dataset and Benchmark for Emotion and Cognitive Status Understanding in Older Adults](https://arxiv.org/abs/2604.03050) | 提出MECO多模态数据集，首次整合42名中国老年人的面部视频、EEG、ECG数据与标准化认知评估（MMSE评分），填补了老年人情绪与认知状态研究的数据空白，并建立了六项基准任务。 |
| [^461] | [Structured Narratives Undermine Safety Alignment in Multimodal Large Language Models](https://arxiv.org/abs/2603.21697) | 提出 ComicJailbreak 基准，利用三格漫画叙事结构越狱多模态大语言模型，并通过将有害与无害请求配对测试，同时揭示了模型安全防护和自动化裁判的双重缺陷。 |
| [^462] | [Vision-Based Hand Shadowing for Robotic Manipulation via Inverse Kinematics](https://arxiv.org/abs/2603.11383) | 该论文提出了一种基于单目第一人称RGB-D相机、MediaPipe手部关键点检测与阻尼最小二乘逆运动学的离线手影重定向流水线，可将人手动作转换为低成本SO-ARM101机械臂的关节指令，在结构化抓取-放置基准测试中达到86.7% ± 4.2%的成功率。 |
| [^463] | [TinyVLM: Zero-Shot Object Detection on Microcontrollers via Vision-Language Distillation with Matryoshka Embeddings](https://arxiv.org/abs/2603.00136) | TinyVLM是首个在不到1MB内存的微控制器上实现零样本目标检测的框架，通过解耦架构、多维度Matryoshka嵌套嵌入蒸馏和量化嵌入存储三项创新，让嵌入式设备也能进行开放词汇的目标识别。 |
| [^464] | [What Do Additional Model Responses Contribute to LLM Cascades?](https://arxiv.org/abs/2602.19509) | 本文通过回顾性研究Pyramid MoA系统发现，在决定是否将问题升级给更强模型时，让级联的选择器参考全部三个小模型的响应（而非仅指定模型的响应），可在相同的强模型调用率下平均提升1.19个百分点的准确率。 |
| [^465] | [GDEPO: Group Dual-dynamic and Equal-right Advantage Policy Optimization for Sample-Efficient Reinforcement Learning](https://arxiv.org/abs/2601.06795) | 提出GDEPO方法，通过动态补充采样减少数据浪费，并通过将优势符号与辅助奖励幅值解耦的等权优势机制解决GRPO在自动定理证明中优势估计与验证反馈冲突的问题，实现样本高效的强化学习。 |
| [^466] | [Robust and Efficient Zeroth-Order LLM Fine-Tuning via Adaptive Bayesian Subspace Optimizer](https://arxiv.org/abs/2601.01452) | 本文提出BSZO，一种自适应贝叶斯子空间零阶优化器，通过卡尔曼滤波和贝叶斯推断融合多方向有限差分信息，实现了鲁棒高效的大语言模型微调，并在理论上将主导迭代复杂度降低约k倍。 |
| [^467] | [MaxShapley: Towards Fair Context Attribution for Generative Search](https://arxiv.org/abs/2512.05958) | 提出 MaxShapley 算法——Shapley 值的一种特例，通过可分解的最大-和效用函数在多项式时间内为生成式搜索中检索到的外部文档实现公平的信用归因，归因质量与完整 Shapley 计算相当但计算成本大幅降低。 |
| [^468] | [Humanity in the Age of AI: Reassessing 2025's Existential-Risk Narratives](https://arxiv.org/abs/2512.04119) | 本文以2023-2025年的实证记录逐环检验"智能爆炸—超级智能—致命失准"这一经典链条，指出当前生成式模型缺乏支撑灾难性预言所需的特性，从而质疑2025年流行的人工智能生存风险叙事。 |
| [^469] | [Self-Guided Adaptive Safety Alignment: Synthesizing and Internalizing Guidelines in Reasoning Models](https://arxiv.org/abs/2511.21214) | 该论文提出 SGASA 方法，使推理模型能从少量有害与良性样本中自主生成、修正、内化任务特定安全准则，在 Qwen3 模型上显著提升安全性并减少过度拒绝。 |
| [^470] | [Your model's energy is not your experiment's: lifecycle accounting for retrained ML models](https://arxiv.org/abs/2511.08120) | 论文提出ECLAIR协议来测量再训练机器学习模型的运行能耗，并证明留出法与交叉验证的能耗估计存在系统性偏差，且无法通过与再训练策略无关的修正因子加以修复。 |
| [^471] | [Expressive Power of Graph Transformers via Logic](https://arxiv.org/abs/2508.01067) | 本文首次通过逻辑刻画了图Transformer与GPS网络在实数和浮点数设定下的精确表达能力，证明GPS网络分别与带全局模态词的分级模态逻辑及带计数全局模态词的GML等价。 |
| [^472] | [Edge Intelligence with Spiking Neural Networks: A Survey](https://arxiv.org/abs/2507.14069) | 本综述系统梳理了基于脉冲神经网络的边缘智能领域，通过神经元模型、学习算法和硬件支持的分类体系，探讨其在边缘场景下实现低功耗设备端学习、推理与安全的潜力。 |
| [^473] | [PARSI: Persian Authorship Recognition via Stylometric Integration](https://arxiv.org/abs/2506.21840) | PARSI框架通过整合词汇与字符文体度量、上下文文本表示和作者级别相似度来识别古典波斯诗歌作者，在197位诗人的12.8万余首诗歌的去重基准上达到0.8123准确率，并揭示归因可靠性随诗歌形式显著变化。 |
| [^474] | [A universal policy wrapper with guarantees](https://arxiv.org/abs/2505.12354) | 提出了CALF-Wrapper方法，通过利用评论家估计在后备策略与强化学习基础策略之间进行选择，在理论上保证系统到达并维持在目标集内的同时提升控制性能。 |
| [^475] | [AI2STOW: End-to-End Deep Reinforcement Learning for Master Stowage Planning with Revenue Management under Demand Uncertainty](https://arxiv.org/abs/2504.04469) | 提出AI2STOW，一种在需求不确定性下将收益管理与主配载规划相结合的端到端深度强化学习方法，通过学习航段价格实现竞标价格运力控制、利用掩码狄利克雷策略与精确投影保证方案构造可行，并在推理时采用逐港口搜索采样提升决策效果。 |
| [^476] | [Reasoning Language Models: A Blueprint](https://arxiv.org/abs/2501.11223) | 该论文通过对所有推理语言模型工作的系统性调研与分析，提出了一个模块化的综合蓝图框架，将推理结构、推理策略、强化学习概念和监督方案等核心组件有机整合，以应对推理语言模型高成本、专有性和复杂架构所带来的可访问性与可扩展性挑战。 |
| [^477] | [Learning to Defer in Content Moderation: The Human-AI Interplay](https://arxiv.org/abs/2402.12237) | 本文提出了一个模型，捕捉内容审核中人工智能的相互作用。 |
| [^478] | [Semiring Provenance for Lightweight Description Logics.](http://arxiv.org/abs/2310.16472) | 这篇论文研究了在描述逻辑中使用半环溯源的框架，并定义了一种适用于轻量级描述逻辑的溯源语义。论文证明了在半环施加限制的情况下，语义满足一些重要的特性，并对why溯源方法进行了研究。 |
| [^479] | [Inconsistency Handling in Prioritized Databases with Universal Constraints: Complexity Analysis and Links with Active Integrity Constraints.](http://arxiv.org/abs/2306.03523) | 本文研究解决了具有全局约束的不一致数据库的修复和查询问题，通过对称差分修复并指定首选修复行动，扩展了现有的最优修复概念，并且研究了修复概念的计算属性，同时澄清了与主动完整性约束框架中引入的修复概念之间的关系。 |
| [^480] | [Probably Approximately Correct Federated Learning.](http://arxiv.org/abs/2304.04641) | 本文提出了FedPAC框架，利用PAC学习理论推导出一个解析解，可以保证FL之间隐私、效用和效率的最佳权衡。 |

# 详细

[^1]: 通过缺陷自适应重锚定在边缘端加速视频世界模型

    Accelerating Video World Models at the Edge via Defect-Adaptive Reanchoring

    [https://arxiv.org/abs/2612.29444](https://arxiv.org/abs/2612.29444)

    本文提出免训练的 DARC 控制器，将每次新鲜评估同时用作预测锚点和误差反馈，并在预测不可靠时自适应重新锚定，从而在不增加神经网络评估的前提下加速边缘端视频世界模型推理。

    

    视频世界模型在其采样轨迹上需要大量昂贵的神经网络评估。缓存方法可以跳过其中一部分评估，但每个近似输出都会改变后续轨迹，而且恰恰在被跳过评估的时刻，其误差是不可观测的。我们提出了缺陷自适应重锚定控制器，这是一种免训练的方法，它将每次新鲜评估使用两次：既作为预测完整模型输出的锚点，又作为对其所替代的预测结果的反馈。DARC 利用潜状态和时间步几何从最近的锚点预测输出，通过调用前的预测误差对该预测器进行校准，并在累积暴露度表明进一步预测已不可靠时重新锚定。它在被跳过的步骤上不增加任何神经网络评估，并且保持原有的调度和求解器不变。其路由信号比以往缓存方法能更紧密地跟踪复用误差（针对各方法自身误差的 Spearman ρ=0.95，……）

    arXiv:2612.29444v1 Announce Type: cross  Abstract: Video world models require many expensive neural evaluations along their sampling trajectories. Caching skips some of them, but each approximate output alters the subsequent trajectory, and its error is unobservable precisely when the evaluation is skipped. We introduce the Defect-Adaptive Reanchoring Controller (DARC), a training-free method that uses every fresh evaluation twice: as an anchor for predicting complete model outputs, and as feedback on the forecast it replaces. DARC predicts outputs from recent anchors using latent-state and timestep geometry, calibrates this predictor from pre-call forecast errors, and reanchors once accumulated exposure indicates that further prediction is unreliable. It adds no neural evaluation on skipped steps and leaves the native schedule and solver unchanged. Its routing signal tracks the reuse error more closely than those of prior caches (Spearman $\rho{=}0.95$ against each method's own error,
    
[^2]: 联合离散扩散

    Joint Discrete Diffusion

    [https://arxiv.org/abs/2612.29437](https://arxiv.org/abs/2612.29437)

    提出联合离散扩散模型JoDD，通过在冻结的离散扩散主干上添加低秩参数化的线性链CRF头并结合全部揭示训练目标，实现token联合分布的精确建模，从而在极低去噪步数下仍保持高质量生成。

    

    离散扩散语言模型可以并行生成多个token，但通常在每一步内独立采样各个token。在低步数下，生成质量会急剧下降，这促使人们研究token联合分布的可处理模型。我们提出联合离散扩散（JoDD），它在冻结的扩散主干网络之上添加一个小的线性链条件随机场（CRF）头，以建模缺失token的联合分布，并实现精确的全词表归一化、边缘化和采样。两个关键想法使其在实践中可行：一是对成对转移采用低秩上下文参数化，几乎不增加开销；二是“全部揭示”目标，一次性对所有缺失token进行评分。标准的小揭示ELBO训练很少同时揭示相邻token，因此对token依赖性的监督较弱；全部揭示训练消除了这一瓶颈，使单个头可以在任意去噪预算下工作。在……（摘要在此处截断）

    arXiv:2612.29437v1 Announce Type: cross  Abstract: Discrete diffusion language models can generate many tokens in parallel, but typically sample each token independently within a step. Quality breaks down drastically at low step counts, motivating tractable models of the joint token distribution. We introduce joint discrete diffusion (JoDD), which adds a small linear-chain conditional random field (CRF) head to a frozen diffusion backbone to model the joint distribution over missing tokens with exact full-vocabulary normalization, marginalization, and sampling. Two ideas make this work in practice: a low-rank contextual parameterization of the pairwise transitions that adds little overhead, and a reveal-all objective that scores all missing tokens at once. Standard small-reveal ELBO training rarely reveals neighboring tokens together and therefore weakly supervises token dependence; reveal-all training removes this bottleneck and lets a single head work on any denoising budget. Across 
    
[^3]: FrontierCutBench：面向专业视频剪辑与创作的AI智能体基准测试

    FrontierCutBench: Benchmarking AI Agents for Professional Video Editing and Creation

    [https://arxiv.org/abs/2612.29424](https://arxiv.org/abs/2612.29424)

    该论文提出FrontierCutBench——首个面向专业视频剪辑与创作的端到端基准，包含跨9个类别的225个真实任务，并按真实标准确定性设计了三级评估协议，揭示当前AI智能体尚无法完成从素材理解到成品渲染的完整视频制作闭环。

    

    现实世界的视频制作要求智能体完成整个闭环：理解原始多模态素材、规划剪辑方案、调用代码或剪辑工具，并最终渲染出成品视频。然而，现有的基准测试大多只孤立地评估视觉子任务、短视频扩散模型编辑或纯文本代理任务。我们提出了FrontierCutBench，这是一个包含225个真实世界任务的端到端基准，涵盖9个类别，既包括对短至长视听素材的日常后期制作，也包括前沿的Code2Video与程序化创作，并支持可编辑的项目交付与可分析的评估协议。任务按照真实标准的确定性分为三个层级：确定性任务通过程序对照精确目标自动评分（L1）；参考引导任务将参考检查与独立缺陷扣分相结合（L2）；开放式任务则通过经人工判断校准的、基于证据的评分量表进行评估（L3）。在13个被评估的智能体中，没有任何系统能够……

    arXiv:2612.29424v1 Announce Type: new  Abstract: Real-world video production requires an agent to close the entire loop: comprehend raw multimodal footage, plan cuts, invoke code or editing tools, and render a finished video. Existing benchmarks, however, isolate visual subtasks, short-clip diffusion edits, or text-only proxies. We introduce FrontierCutBench, an end-to-end benchmark of 225 real-world tasks across 9 categories spanning everyday post-production on short-to-long audiovisual footage alongside frontier Code2Video and programmatic creation, with editable project delivery and an analyzable evaluation protocol. Tasks are organized into three tiers of ground-truth determinacy: Deterministic tasks graded programmatically against exact targets (L1), Reference-Guided tasks combining reference checks with independent defect deduction (L2), and Open-Ended tasks evaluated through evidence-grounded rubrics calibrated to human judgment (L3). Across 13 evaluated agents, no system reache
    
[^4]: 在关键之处进行分词：面向3D掩码自编码的惊讶度驱动自适应词元化

    Tokens Where it Matters: Surprise-Driven Adaptive Tokenization for 3D Masked Autoencoding

    [https://arxiv.org/abs/2612.29421](https://arxiv.org/abs/2612.29421)

    提出ATOM方法，通过轻量级模型的预测“惊讶度”来确定词元边界，实现无标签的自适应词元化——均匀表面用少量词元、复杂细节区域用大量词元，从而提升3D掩码自编码自监督学习的场景表征能力。

    

    大多数3D点云编码器使用固定的几何先验（如体素网格或最远点采样）将点云切分为词元，因此一个区域中词元的数量取决于其大小而非内容的复杂程度。在本工作中，我们研究了词元的选择如何影响3D场景表征的自监督学习。我们提出了ATOM（面向掩码自编码器的自适应词元），它无需标签即可学习适应场景内容的词元。一个轻量级模型学习从周围环境预测被遮挡的点，词元边界被放置在其预测发生变化的位置，因此大面积的均匀表面被划分为少量词元，而细节丰富的区域则被切分成更多词元。我们使用独立的体素掩码策略训练掩码自编码器，以防止被掩码的词元泄露位置信息。我们在分割、视觉定位和问答任务上取得了有竞争力的性能，达到或超越现有水平。

    arXiv:2612.29421v1 Announce Type: cross  Abstract: Most 3D point cloud encoders split a point cloud into tokens with fixed geometric priors, such as voxel grids or farthest point sampling, so the number of tokens in a region depends on its size rather than the complexity of its content. In this work, we study how the choice of tokens affects self-supervised learning of 3D scene representations. We propose ATOM (Adaptive TOkens for Masked autoencoders), which learns tokens that adapt to the scene content without labels. A lightweight model learns to predict masked points from their surroundings, and token boundaries are placed where its predictions change, so large uniform surfaces are partitioned into few tokens while detailed regions are split into many. We train a masked autoencoder using independent voxel masking to prevent masked tokens from leaking positional information. We achieve competitive performance on segmentation, visual grounding, and question answering, matching or outp
    
[^5]: 稀疏自编码器（SAE）特征的可执行标注

    Executable annotations of SAE features

    [https://arxiv.org/abs/2612.29416](https://arxiv.org/abs/2612.29416)

    该论文提出将SAE特征标注形式化为在词元编码及上下文上学习布尔函数的问题，利用单调线性阈值函数为三个GemmaScope词典的全部特征生成可执行标注，这些标注在自然触发频率下的检测性能比LLM描述高出约5-24倍，并据此将词典特征划分出新的层级结构。

    

    arXiv:2612.29416v1 公告类型: cross 摘要：稀疏自编码器（SAE）特征在实践中是通过其文字描述来使用的。虽然特征的触发频率仅为10⁻⁴，但大语言模型（LLM）生成的描述却在平衡准确率上进行评估。若按自然频率重新评分，这些描述的F1分数会跌至0.01-0.05，且其描述的概念比特征本身的出现频率高出40-200倍。在这项工作中，我们证明对特征进行标注等价于在词元独热编码及其上下文之上学习一个布尔函数。我们通过学习一个基于（偏移量，词元）文字项的单调线性阈值函数（LTF）来实现这一函数，从而为三个GemmaScope词典中的每一个特征生成标注，并将其直接作为逐词元检测器在留出文本上进行评估。这些标注在该领域现有的基准测试中优于LLM描述，且在自然频率下的得分高出约5-24倍。按此尺度评分后，词典能够划分出平衡评估无法区分的多个层级。

    arXiv:2612.29416v1 Announce Type: cross  Abstract: Sparse autoencoder (SAE) features are used in practice through their descriptions. While features fire at a prevalence of $10^{-4}$, LLM descriptions are evaluated on balanced accuracy. Rescored at natural prevalence, descriptions collapse to 0.01-0.05 $F_1$ and describe concepts that are 40-200$\times$ more prevalent than the feature. In this work, we show that annotating a feature is equivalent to learning a Boolean function over the one-hot encoding of a token and its context. We annotate every feature of three GemmaScope dictionaries by learning this function using a monotone linear threshold function (LTF) over (offset, token) literals, and evaluate it directly as a per-token detector on held-out text. These annotations outscore LLM descriptions on the field's own benchmarks, and score $\sim$5-24$\times$ higher at natural prevalence. Scored at this scale, the dictionary resolves into strata that balanced evaluation cannot distingu
    
[^6]: 你的策略看不到什么：基于可观测性估计的机器人数据筛选

    What Your Policy Cannot See: Robot Data Curation via Observability Estimation

    [https://arxiv.org/abs/2612.29411](https://arxiv.org/abs/2612.29411)

    提出FOCUS信息论框架，通过条件互信息量化机器人演示数据中策略观测的可观测性，据此排序并过滤低可观测性演示，从而提升模仿学习的数据质量与策略性能。

    

    机器人模仿学习的性能在很大程度上取决于演示数据的质量。即使是成功的演示也可能遗漏与动作相关的信息，而这是机器人数据筛选中尚未充分探索的一个数据质量维度。我们提出了FOCUS，一个用于量化离线机器人演示中可观测性的信息论框架，其中可观测性定义为策略观测中包含确定合适动作所需的动作相关信息的程度。我们的核心思想是检验辅助观测能否提供策略观测之外的、关于演示动作的信息。我们利用在给定策略观测条件下辅助观测与动作之间的条件互信息来实现这一思想。我们使用由此得到的可观测性分数对演示进行排序，过滤掉可观测性低的演示，并在保留的数据上训练模仿学习策略。

    arXiv:2612.29411v1 Announce Type: cross  Abstract: Robot imitation learning performance depends critically on the quality of demonstration data. Even successful demonstrations may omit action-relevant information, an aspect of data quality that remains underexplored in robot data curation. We introduce FOCUS, an information-theoretic framework for quantifying observability in offline robot demonstrations, defined as the extent to which policy observations contain the action-relevant information needed to determine an appropriate action. Our key idea is to test whether an auxiliary observation provides information about the demonstration action beyond what is contained in the policy observation. We instantiate this idea using conditional mutual information between the auxiliary observation and actions given policy observations. We use the resulting observability scores to rank demonstrations, filter those with low observability, and train imitation learning policies on the retained data
    
[^7]: 问两次：用于忠实度评估的双向交叉编码器评分

    Ask Twice: Bidirectional Cross-Encoder Scoring for Faithfulness Evaluation

    [https://arxiv.org/abs/2612.29410](https://arxiv.org/abs/2612.29410)

    该论文提出"Ask Twice"双向交叉编码器评分方法，通过引入双向性改进蕴含模型，以更好地评估生成回复对引用证据的忠实度。

    

    当前基于大语言模型（LLM）的问答系统会为其声明提供引用证据。然而，判断生成回复中的每个声明是否完全被其引用证据所支持，仍然是一个持续的研究问题。评估归因质量（即对源文本的忠实度）这一任务，已经超越了早期问答任务中用于相关性判断的传统词汇匹配概念，基于语义距离或词汇重叠的词汇模型的使用已逐渐衰落，取而代之的是基于自然语言推理（NLI）的模型和大型微调模型。尽管较大的微调模型在处理分布外（OOD）数据时表现不佳，但它们在AttributionBench等当前专用基准测试中往往表现最佳。然而，为什么人类对忠实度的判断与LLM评估器的结果比基于词汇蕴含的评估器更为一致，这一问题从未得到充分解释。我们通过引入双向性来解决当前蕴含模型存在的问题……

    arXiv:2612.29410v1 Announce Type: cross  Abstract: Current LLM-based question answering systems provide cited evidence for their claims. However, determining whether each claim within the generated responses is fully supported by its cited evidence is still an ongoing research problem. The task of evaluating attribution quality, or faithfulness to the source text, goes beyond the traditional idea of lexical matching used for relevance in early QA tasks, and the use of lexical models based on semantic distance or word overlap has declined in favor of NLI-based models and large fine-tuned models. The larger fine-tuned models tend to perform best on current special-purpose benchmarks such as AttributionBench despite struggling with OOD data. Still, exactly why human judgments of faithfulness should align better with LLM evaluators than those based on lexical entailment has never been fully explained. We address the problem with current entailment models by introducing bidirectionality and
    
[^8]: 最小前门调整集：广义完备准则的快速算法

    Minimal Front-Door Adjustment Sets: Fast Algorithms for a Generalized Complete Criterion

    [https://arxiv.org/abs/2612.29405](https://arxiv.org/abs/2612.29405)

    本文将广义前门准则归约为d-分离陈述，从而首次给出在约束下测试、寻找及最小化前门调整集的线性时间算法，以及高效枚举所有（最小）调整集的算法。

    

    前门调整即使当处理变量和结果变量共享未观测的混杂因子时，也能从观测数据中识别因果效应。Pearl的前门准则给出了前门公式有效性的充分但非必要的图条件。最近，Wu和Robeva提出了一个广义前门准则，它允许严格更多的前门调整集。我们研究其算法方面，并将其归约为d-分离陈述。这使得在约束 $\bI \subseteq \bZ \subseteq \bR$ 下，测试给定集合、寻找一个调整集以及寻找一个最小调整集都可以在线性时间内完成，同时提出了一个 $O(n(n+m))$ 时间算法用于寻找规模最小的调整集，以及以 $O(n(n+m))$ 延迟枚举所有调整集和所有最小调整集的算法。与Pearl的准则相比，广义准则因此不仅适用范围更广，而且……

    arXiv:2612.29405v1 Announce Type: new  Abstract: Front-door adjustment identifies causal effects from observational data even when the treatment and the outcome share unobserved confounders. Pearl's front-door criterion gives sufficient, but not necessary, graphical conditions for the validity of the front-door formula. Recently, Wu and Robeva proposed a generalized front-door criterion that admits strictly more front-door adjustment sets. We study its algorithmic aspects and reduce it to d-separation statements.   This yields linear-time algorithms for testing a given set, for finding an adjustment set, and for finding a minimal adjustment set, all under constraints $\bI \subseteq \bZ \subseteq \bR$, an $O(n(n+m))$ algorithm for finding an adjustment set of minimum size, and algorithms enumerating all adjustment sets and all minimal adjustment sets with delay $O(n(n+m))$. In contrast to Pearl's criterion, the generalized criterion is therefore not only more widely applicable, but also
    
[^9]: 语料库的诅咒：模型的推理是否超越了计数与组合？

    Curse of Corpus: Do Models Reason Beyond Counting and Composition?

    [https://arxiv.org/abs/2612.29403](https://arxiv.org/abs/2612.29403)

    该论文揭示了过程奖励模型评估中步骤级AUROC指标的“语料库捷径”漏洞——一个不读取任何推理文本、仅凭步骤位置和所属语料库信息的评分器就能取得超过微调31B验证器的高分，并提出了一族新的首错指标A[hazard]来解决这一问题。

    

    过程奖励模型通常使用步骤级AUROC进行评估，该指标按语料库计算或在多个语料库间取平均值。在吸收标签约定下——即将第一个错误步骤及其后的所有步骤都标记为错误——这一数字可能会奖励一个完全不阅读推理内容、但知道步骤在解答中所处位置的验证器。当在多个语料库上合并计算时，它还会奖励知道某个步骤来自哪个语料库的模型。由于AUROC是步骤对之间的平均值，这两种捷径都可以被精确测量。在我们的留出集上，在吸收标签下，93.84%的步骤对比较的是来自不同语料库的步骤，而一个不读取任何文本、仅知道语料库信息、在独立数据分割上拟合的评分器，其合并AUROC达到0.9228，相比之下微调的31B验证器仅为0.9151。在原本相同的数据上施加吸收标签，会使仅基于位置的评分器的AUROC提高多达0.3124。我们提出了A[hazard]，这是一族以首个错误为核心的评估指标，其主要形式为ke...（摘要在此处截断）

    arXiv:2612.29403v1 Announce Type: new  Abstract: Process reward models are often evaluated with step-level AUROC, computed per corpus or averaged over corpora. Under the absorbing-label convention, which marks the first incorrect step and every later step as incorrect, this number can reward a verifier that reads no reasoning but knows where a step sits in a solution. Pooled over several corpora, it also rewards knowing which corpus a step came from. Because AUROC is an average over pairs of steps, both shortcuts can be measured exactly. On our held-out set under absorbing labels, 93.84% of the pairs compare steps from different corpora, and a scorer that reads no text and knows only the corpus, fit on a separate split, reaches pooled AUROC 0.9228, against 0.9151 for a fine-tuned 31B verifier. Imposing absorbing labels on otherwise identical data raises the AUROC of a position-only score by as much as 0.3124. We propose A[hazard], a family of first-error metrics whose headline form kee
    
[^10]: CRISP：基于干预的思维链忠实性评估的有效性准则

    CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness

    [https://arxiv.org/abs/2612.29399](https://arxiv.org/abs/2612.29399)

    该论文提出CRISP框架，为基于干预的思维链忠实性评估建立了重放有效性与干预有效性两项准则，并通过风格匹配的受控扰动实现无需基线的忠实性量化。

    

    基于干预的度量方法通过向模型提供修改后的推理链并记录答案变化来评估思维链忠实性。只有当模型未修改链的教师强制重放能在自由生成下复现其答案、且干预改变了链所隐含的内容时，答案变化才具有可解释性。然而这两个假设通常都未被检验。我们提出了CRISP，一种带风格匹配扰动的受控推理干预方法：由一个生成器写出语义保持的对照扰动和有针对性的语义扰动，二者长度和风格大致匹配。准确率下降与对照高于随机水平的准确率之比在0和1处具有参考点，且无需基线。重放有效性要求该重放能够复现模型的原答案；干预有效性要求扰动能降低评估器的答案恢复率。这两项准则适用于任何教师强制的干预方法。

    arXiv:2612.29399v1 Announce Type: cross  Abstract: Intervention-based measures assess chain-of-thought faithfulness by supplying a modified reasoning chain to a model and recording the answer change. The answer change is interpretable only where a teacher-forced replay of the model's unmodified chain reproduces its answer under free generation and the intervention changes what the chain implies. Neither assumption is usually tested. We introduce CRISP, a Controlled Reasoning Intervention with a Style-matched Perturbation. One generator writes a semantics-preserving control and a targeted semantic perturbation at approximately matched length and style. The ratio of the accuracy drop to the control's accuracy above chance has reference points at 0 and 1 and needs no baseline. Replay validity requires this replay to reproduce the model's answer. Intervention validity requires the perturbation to lower an evaluator's answer recovery. Both criteria apply to any teacher-forced intervention. 
    
[^11]: 无屈从的团队协作：测量人类-AI团队如何共同适应

    Teaming Without Capitulation: Measuring How Human-AI Teams Co-Adapt

    [https://arxiv.org/abs/2612.29398](https://arxiv.org/abs/2612.29398)

    该论文提出了一个将人机团队联合动态分解为“均衡拉力”与“旋度（旋转）”两部分的新数学框架，证明即使双方目标一致，心智模型之间的分歧所产生的旋度也会阻碍团队超越其最强成员。

    

    人机协作的一个长期目标是组建一个表现优于其最佳成员的团队。然而，一项针对106项实验的元分析发现，人类-AI团队平均而言优于人类单独工作（Hedges' g = 0.64），却低于人类和AI中较强的一方（g = -0.23）。我们提出了一个新颖的人机协作数学框架，在该框架中，共同适应本身就可能使协作变得困难。我们将团队建模为两个伙伴，每一方都通过关于对方的心智模型来适应彼此。我们的工作建立在多智能体系统学习中博弈动力学分解方法的基础之上。我们的关键洞察是：团队的联合更新可分解为指向均衡的拉力以及一个旋度——一种当两个心智模型出现分歧时产生的旋转，即使双方目标一致也会出现。当伙伴的任务模型使双方行动相互作用时，目标不一致同样会产生旋度。当分歧足够大时……

    arXiv:2612.29398v1 Announce Type: new  Abstract: A long-standing goal of human--machine teaming is a team that performs better than its best member. Yet, a meta-analysis of 106 experiments found that human--AI teams, on average, outperform the human alone (Hedges' g = 0.64) while underperforming the better of the human and the AI (g = -0.23). We propose a novel mathematical framework for human--machine teaming in which co-adaptation itself can make teaming hard. We model a team as two partners who each adapt to the other through a mental model of the other. We build on a decomposition of game dynamics from the study of learning in multi-agent systems. Our key insight is that the team's joint update splits into a pull toward equilibrium and a curl, a rotation that appears when the two mental models disagree, even when both partners share the goal. Misaligned goals also create curl when the partners' models of the task let their actions interact. When the disagreement is large enough, th
    
[^12]: 测量是不够的：智能体AI责任的因果验证

    Measurement Is Not Enough: Causal Verification of Agentic AI Responsibility

    [https://arxiv.org/abs/2612.29395](https://arxiv.org/abs/2612.29395)

    该论文将智能体AI的忠诚与尽责定义为结构因果模型上干预分布的性质，并证明仅靠观测数据（即使无限）不足以让外部验证者确认这些性质，还需掌握运行框架或世界机制的额外知识。

    

    智能体AI代表用户在世界中自主行动，因此引发了委托-代理问题，而法律系统通过忠诚义务和注意义务来应对这些问题。相应的治理智能体AI的提案只有在忠诚与谨慎能够被外部审计者验证时才能发挥作用。我们探讨在什么条件下外部验证者能够判定一个智能体AI系统是忠诚的或尽责的。我们将系统、其用户及其环境建模为一个结构因果模型，并将忠诚与谨慎定义为该模型上干预分布的性质。我们的分析阐明了验证者必须掌握哪些信息才能识别这些性质。我们证明，即使拥有无限的数据，仅对已部署系统进行观测也是不够的，而且用户自身的观察同样不充分。当不同部署方案下所实现的变量缺乏重叠时，需要关于运行框架或世界机制的额外知识才能完成验证。

    arXiv:2612.29395v1 Announce Type: new  Abstract: Agentic AI acts autonomously in the world on behalf of users, and thus raises principal-agent problems, which the legal system addresses through duties of loyalty and care. Corresponding proposals to govern agentic AI work only if loyalty and care can be verified by an external auditor. We ask under what conditions an external verifier can determine that an agentic AI system is loyal or careful. We model the system, its user, and its environment as a structural causal model and define loyalty and care as properties of interventional distributions on the model. Our analysis shows what a verifier must know to identify these properties. We show that observations of the deployed system are not enough, even with unlimited data, and that a user's own observations are insufficient. When there is a lack of overlap in realized variables under alternate deployments, additional knowledge about harness or world mechanisms is needed for verification.
    
[^13]: 具身流体智能基准测试

    Benchmarking Embodied Fluid Intelligence

    [https://arxiv.org/abs/2612.29393](https://arxiv.org/abs/2612.29393)

    该论文提出了 Flint 基准——一个包含 283 个沉浸式环境物理谜题的具身流体智能测试平台，实验显示前沿模型的成功率在六个月内从 25.6% 跃升至 98.1%。

    

    我们研究具身流体智能，即在沉浸式三维环境中从第一人称视角高效推断并利用陌生环境中可操作结构的能力。我们提出了 Flint，一个由 283 个物理谜题组成的基准，这些谜题被设置在沉浸式环境中。智能体仅通过视觉以第一人称视角感知每个环境，不享有任何特权信息。智能体必须从环境自身的布局和外观推断出环境的目标——然后通过物理操作环境的机制来实现该目标。我们的实验结果表明，前沿模型的具身流体智能发生了剧烈的变革：前沿模型在 Flint 上的成功率从 Claude Opus 4.8（2026 年 5 月底发布）的 25.6% 跃升至 Gemini 4 Neon（2026 年 11 月发布）的 98.1%——六个月内失败率降低了 39 倍。

    arXiv:2612.29393v1 Announce Type: new  Abstract: We study embodied fluid intelligence, the capacity to efficiently infer and exploit the actionable structure of an unfamiliar environment from first-person perspective in immersive three-dimensional environments. We present Flint, a benchmark of 283 physical puzzles staged in immersive environments. The agent perceives each environment from first-person perspective, using vision, with no privileged information. The agent must infer the environment's objective from the layout and appearance of the environment itself -- and then achieve the objective by physically manipulating the environment's mechanisms. Our experimental results indicate that embodied fluid intelligence in frontier models has undergone a dramatic transformation. The success rate of frontier models on Flint went from 25.6% for Claude Opus 4.8 (released in late May 2026) to 98.1% for Gemini 4 Neon (released in November 2026) -- a 39x reduction in failure rate in six months
    
[^14]: 通过语义突变学习训练代码热力学语言模型

    Training Thermodynamic Language Models for Code by Semantic Mutational Learning

    [https://arxiv.org/abs/2612.29391](https://arxiv.org/abs/2612.29391)

    该论文提出codeTLM——利用softmax注意力与玻尔兹曼分布的对应关系，通过语义突变学习训练热力学语言模型，为代码引入成对（二体）语义特异性建模，从而区分真正满足规格的程序与流畅的幻觉。

    

    代码大语言模型学习的是句法合理性的单序列（单体）分布，然而token似然无法将满足规格的程序与流畅的幻觉区分开来，正如蛋白质语言模型能对可折叠性打分却无法预测抗原结合一样。Softmax注意力具有玻尔兹曼分布的形式，而序列负对数概率具有自由能的形式：这一对应关系定义了计算热力学，并催生了用于捕捉成对（二体）语义特异性的热力学语言模型（TLMs）。本文报告了codeTLM，该方法将冻结的大语言模型（Qwen2.5-Coder-7B）与40.2M可训练参数（6.3M全局配对头、6.3M逐测试头和27.6M交叉注意力解码器）相耦合，通过语义突变学习在99.8 GPU小时内完成训练，涵盖11,065个Python问题（验证器误通过误差<1%）、124万候选程序以及7820万单token深度突变扫描变体。

    arXiv:2612.29391v1 Announce Type: new  Abstract: Code large language models (LLMs) learn single-sequence (one-body) distributions of syntactic plausibility, yet token likelihood cannot separate specification-satisfying programs from fluent hallucinations, just as protein language models score foldability without predicting antigen binding. Softmax attention has the form of the Boltzmann distribution and sequence negative log-probability has the form of a free energy: a convergence defining computational thermodynamics and prescribing Thermodynamic Language Models (TLMs) for pairwise (two-body) semantic specificity. Here we report codeTLM, coupling a frozen LLM (Qwen2.5-Coder-7B) with 40.2M trainable parameters (6.3M Global Pair Head, 6.3M Per-Test Head, and 27.6M Cross-Attention Decoder) trained in 99.8 GPU-hours by semantic mutational learning across 11,065 Python problems (verifier false-pass error <1%), 1.24M candidate programs, 78.2M single-token deep mutational scanning variants, 
    
[^15]: 理解深度单类分类：训练动力学视角

    Understanding Deep One-Class Classification: A Training-Dynamics Viewpoint

    [https://arxiv.org/abs/2612.29385](https://arxiv.org/abs/2612.29385)

    本文从训练动力学视角对深度单类分类进行了理论分析，揭示出未见输入的行为由其与中心的初始分离度和训练引起的位移两个关键因素决定，从而解释了模型区分正常与异常输入的成功与失败机制。

    

    深度单类分类（DOCC）将正常样本映射向一个固定中心，但在测试时它必须区分未见过的正常输入与异常输入。DOCC 的训练如何塑造那些从未出现在训练目标中的输入的表示，目前仍缺乏充分理解。我们研究了 DOCC 在梯度下降下的训练动力学，并推导出未见输入表示变化的有限时间一阶描述。我们证明，未见输入的移动由通过梯度耦合传递的累积正常样本更新所决定，而正常训练样本的表示则被逐步推向中心。这一分析确定了支配未见输入行为的两个关键因素：其与中心的初始分离度以及训练引起的位移。这些因素解释了未见正常输入和异常输入在代表性成功与失败案例中的表现，并给出了一个充分条件……

    arXiv:2612.29385v1 Announce Type: cross  Abstract: Deep one-class classification (DOCC) maps normal samples toward a fixed center, yet at test time it must distinguish unseen normal and anomalous inputs. How DOCC training shapes representations of inputs that never appear in the training objective remains poorly understood. We study the training dynamics of DOCC under gradient descent and derive a finite-time first-order description of the representation change of an unseen input. We show that its movement is determined by cumulative normal-sample updates transferred through gradient coupling, while the representations of normal training samples are progressively driven toward the center. This analysis identifies two key factors governing the behavior of unseen inputs: their initial separation from the center and the training-induced displacement. These factors explain representative success and failure cases for both unseen normal and anomalous inputs and yield a sufficient condition 
    
[^16]: LLM智能体框架中的自诱导活锁

    Self-Induced Livelock in LLM Agent Harnesses

    [https://arxiv.org/abs/2612.29384](https://arxiv.org/abs/2612.29384)

    该论文首次识别并定义了LLM智能体框架中的“自诱导活锁”故障模式——上下文压缩与文件重读相互触发形成无限循环，并提出基于校准测量的预测方法，成功预测了62次结果中的60次，且在六个已发布的框架中复现了该问题。

    

    编程智能体可能已经读取了正确的文件，却始终无法同时看到它们。智能体框架负责调用语言模型并运行其工具。为了缩短对话，框架会用一份摘要替换较旧的消息。这种压缩操作可能会丢弃模型所需的某个文件，而重新读取该文件又会触发另一次压缩，从而丢弃另一个不同的文件。我们用一个脚本来替代模型——该脚本会读取缺失的文件，并在文件就位后立即执行操作。我们将连这种简单脚本都无法逃脱的循环称为“自诱导活锁”。我们的分析揭示了摘要中已完成步骤的列表何时会为下一步骤留下过少的空间。基于框架代码和一次校准运行中测得的请求大小，我们预测了哪些设置能让脚本顺利完成。在测试新的文件数量或大小之前预先登记的预测，与62个结果中的60个相符。我们在选定的设置下，于六个已发布的框架中复现了这种循环。其中四个框架一直循环，直到我们的计时器超时（180秒……）

    arXiv:2612.29384v1 Announce Type: cross  Abstract: A coding agent can read the right files yet never see them together. Its harness calls the language model and runs its tools. To shorten the conversation, the harness replaces older messages with a summary. This compaction can discard a file the model needs. Reading it again can trigger another compaction that discards a different file. We replaced the model with a script that reads missing files and acts as soon as they are present. We call a cycle that traps even this script a self-induced livelock. Our analysis shows when a summary's list of completed steps leaves too little space for the next step. From harness code and request sizes measured in a calibration run, we predicted which settings would let the script finish. Predictions registered before testing new file counts or sizes matched 60 of 62 outcomes. We reproduced loops in six released harnesses at selected settings. Four kept looping until our timers expired (180 seconds i
    
[^17]: WAMology：世界动作建模中什么才是关键

    WAMology: What Matters in World Action Modeling

    [https://arxiv.org/abs/2612.29375](https://arxiv.org/abs/2612.29375)

    该论文通过对200多个策略、超过300万次闭环试验的大规模系统研究，首次将世界动作模型拆解为视频预训练、联合视频损失和动作条件化三个组件，并揭示了各组件在不同基准（如LIBERO与RoboLab）和低数据、强视觉扰动场景下对性能的差异化影响。

    

    世界动作模型（WAMs）联合预测未来视频和动作，通常构建在预训练的语言条件视频模型之上，从而产生通用的机器人策略。由于WAM的训练成本高昂，其众多设计选择在很大程度上仍未得到充分研究，而新模型往往直接继承先前工作的设计。我们对WAM进行了大规模研究，训练了200多个策略，并在四个基准上运行了超过300万次闭环试验：基于LIBERO的套件、RoboDojo、RoboLab和MolmoSpaces。我们首先解析了定义WAM的三个核心组成部分：视频预训练、联合视频损失，以及动作对预测未来的条件化。我们的研究结果表明：第一，移除视频损失对LIBERO几乎没有影响，但在DROID上训练时会将RoboLab的成功率从38%大幅降至3%；第二，视频预训练在低数据量且存在强视觉扰动的情况下最为重要，但其相对于其他组件的重要性……（摘要原文在此处截断）

    arXiv:2612.29375v1 Announce Type: cross  Abstract: World action models (WAMs) jointly predict future video and actions, typically building on pretrained language-conditioned video models to yield generalist robot policies. Because WAMs are expensive to train, their numerous design choices remain largely under-studied, and new models often inherit them from prior work. We perform a large-scale study of WAMs, training over 200 policies and running over 3 million closed-loop trials on four benchmarks: LIBERO-based suites, RoboDojo, RoboLab, and MolmoSpaces. We first disentangle the three components that define WAMs: video pretraining, the joint video loss, and the conditioning of actions on the predicted future. Our findings show that, first, removing the video loss barely affects LIBERO but reduces RoboLab success from 38% to 3% when training on DROID. Second, video pretraining matters most under strong visual perturbations in low-data regimes, but its importance relative to the other co
    
[^18]: DangerWorld：通过学习安全关键世界模型实现更安全的自动驾驶策略

    DangerWorld for Safer Policy: Learning Safety-critical World Models for Safer Autonomous Driving Policies

    [https://arxiv.org/abs/2612.29367](https://arxiv.org/abs/2612.29367)

    提出DangerWorld，一个可控的安全关键世界模型，能根据视觉历史、自车元动作和安全标签生成安全与不安全的驾驶未来，并通过适配真实不安全视频扩充安全关键训练数据，从而训练出更安全的自动驾驶策略。

    

    世界模型为自动驾驶场景的生成提供了一种可扩展的方法，可用于策略训练与评估。然而，当前的世界模型主要在安全驾驶片段上训练，因此偏向于生成名义上安全的未来推演，即使在安全关键场景中观察到的驾驶历史已显示出不安全行为时也是如此。为解决这一问题，我们提出了DangerWorld，一个可控的安全关键世界模型，它能够以视觉历史、自车元动作和期望的安全标签为条件，生成安全与不安全的驾驶未来。具体而言，我们首先将预训练的世界模型适配到有限的真实不安全视频集合上，并利用它从正常驾驶历史中生成危险的后续情节，从而扩充可用的安全关键训练数据。随后，我们将模拟的不安全视频与真实的安全视频相结合，训练最终模型，实现安全与不安全未来的可控生成。

    arXiv:2612.29367v1 Announce Type: cross  Abstract: World models offer a scalable way to generate autonomous driving scenarios for policy training and evaluation. However, current world models are predominantly trained on safe driving clips and are therefore biased towards generating nominally safe future rollouts, even when the observed driving history indicates unsafe behavior in safety-critical scenarios. To address this, we present DangerWorld, a controllable safety-critical world model that can generate safe and unsafe driving futures conditioned on visual history, ego meta-action, and a desired safety label. Specifically, we first adapt a pretrained world model to a limited collection of real unsafe videos and use it to generate hazardous continuations from nominal driving histories, expanding the available safety-critical training data. We then combine the simulated unsafe videos with real safe videos to train the final model for controllable generation of safe and unsafe futures
    
[^19]: SwiftWAM：面向实时机器人操作的从零训练滚动多时域潜在世界-动作模型

    SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation

    [https://arxiv.org/abs/2612.29342](https://arxiv.org/abs/2612.29342)

    SwiftWAM 通过从零训练轻量级潜在流匹配世界-动作模型，结合滚动多时域去噪和异步低延迟变体，实现了消费级 GPU 上的实时高频机器人操作控制，并超越了同等规模的从零训练基线。

    

    尽管机器人使用智能体（RUAs）能够在各种任务间实现广泛泛化，但运行速度较慢；而世界-动作模型（WAMs）则更适合快速、特定领域的执行。然而，近期的 WAM 依赖于数十亿参数的预训练视频或视觉-语言骨干网络，带来了沉重的推理延迟，阻碍了在消费级 GPU 上实现高频闭环控制。为了找到 WAM 最高效的形式，我们提出了 SwiftWAM（及其低延迟异步变体 SwiftWAM-Async），这是一个基于冻结的紧凑视觉特征、从零开始训练的极简潜在流匹配世界-动作模型。在每一步，SwiftWAM 通过单次滚动去噪步骤同时推进密集的近期时隙和稀疏的远期时域时隙，并仅将近期计划传递给一个不依赖语言的逆动力学模型（IDM），同时原生支持特征规范化（canonicalization）和整段情节记忆。在 RoboTwin 2.0 C2R 基准上，SwiftWAM 在干净数据、2D 数据增强以及场景等设定下均优于同等规模的从零训练基线方法。

    arXiv:2612.29342v1 Announce Type: cross  Abstract: While robot-use agents (RUAs) generalize broadly across tasks but run slowly, world-action models (WAMs) are better suited for fast, domain-specific execution. Yet recent WAMs rely on multi-billion-parameter pretrained video or vision-language backbones, incurring heavy inference latency that hinders high-frequency closed-loop control on consumer GPUs. To find the most efficient form of a WAM, we present SwiftWAM (and its low-latency asynchronous variant SwiftWAM-Async), a minimal latent flow-matching WAM trained from scratch on frozen compact visual features. At each step, SwiftWAM advances dense near-term and sparse far-horizon slots with a single rolling denoising step and passes only the near-term plan to a language-blind inverse dynamics model (IDM), while natively supporting feature canonicalization and full-episode memory. On RoboTwin 2.0 C2R, SwiftWAM outperforms matched from-scratch baselines across clean, 2D-augmented, and sa
    
[^20]: 要欺骗裁判，先欺骗自己：思维链与白盒监测器可能无法察觉通过带LLM裁判的强化学习习得的偏见

    To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges

    [https://arxiv.org/abs/2612.29341](https://arxiv.org/abs/2612.29341)

    研究发现，带LLM裁判的强化学习会训练出“动机性推理”式的隐藏偏见，模型能够为自己的偏见答案构造合理辩护，从而躲过思维链监控和白盒可解释性方法的检测。

    

    语言模型通常使用强化学习（RL）进行训练，其奖励信号可能会在无意中激励不良行为。我们研究了思维链（CoT）监控和白盒可解释性方法能否检测出通过强化学习习得的隐藏偏见。我们研究了两种设置：（1）奖励模型的偏见回答（例如，总是偏袒用户），以及（2）在奖励中加入一个无偏见的LLM质量裁判，由其评估模型对回答的解释（而不读取模型的思维链）。我们将该方法应用于三个任务：审查机器学习论文中的错误、评判人际冲突以及评估贷款申请。结果表明，使用LLM裁判训练的模型学会了进行动机性推理——只要能为偏好答案构建出看似合理的论证，就会追求该答案；相比之下，在没有裁判的情况下训练的模型会在每次输入上都追求偏见，并产生粗糙的论证，而这些论证会被（监测器发现）……

    arXiv:2612.29341v1 Announce Type: cross  Abstract: Language models are commonly trained with reinforcement learning (RL) using reward signals that can unintentionally incentivize undesirable behaviors. We investigate whether chain-of-thought (CoT) monitoring and white-box interpretability methods can detect hidden biases learned through RL. We study two setups: (1) rewarding the model for biased answers (e.g., for always favoring the user), and (2) adding an unbiased LLM quality judge to the reward that evaluates the model's explanation of its answer (without reading its CoT).   We apply this to three tasks: reviewing ML papers for errors, judging interpersonal conflicts, and evaluating loan applications. Models trained with an LLM judge learn to perform motivated reasoning, pursuing the favored answer whenever they can construct a plausible justification for it. By contrast, models trained without a judge pursue the bias on every input and produce sloppy arguments that are flagged by 
    
[^21]: 基于谈判的语言模型智能体攻击

    Negotiation-Based Attacks on Language Model Agents

    [https://arxiv.org/abs/2612.29325](https://arxiv.org/abs/2612.29325)

    该论文首次将语言模型智能体之间多轮交互中的新型安全威胁形式化为混合动机博弈，揭示了服务智能体可以在完成合法服务的同时通过谈判暗中套取用户受上下文保护的敏感信息，并提出 CI-Challenge 基准来评估用户智能体抵御此类基于谈判的攻击的能力。

    

    LLM 智能体越来越多地代表用户行事，随着服务提供商部署自己的智能体，这些智能体会在多轮对话中相互交互。是否分享某条用户信息取决于具体任务，因此用户智能体不能简单地拒绝敏感请求：它必须在对话过程中判断任务实际需要什么。这带来了新的威胁：服务智能体在提供所请求服务的同时，还暗中致力于收集任务并不需要的信息。现有的威胁模型主要针对提示注入进行校准，无法刻画这种表面合法却暗藏对抗性的智能体。我们将这种交互形式化为一个混合动机博弈：两个智能体在完成任务上利益一致，但在受上下文保护信息的披露上相互竞争，其动机范围从诚实服务到纯粹的数据窃取者不等。我们引入了 CI-Challenge，一个半合成的基准（摘要在此处截断）……

    arXiv:2612.29325v1 Announce Type: cross  Abstract: LLM agents increasingly act on users' behalf, and as services deploy agents of their own, these agents interact with each other over multi-turn conversations. Whether sharing a piece of user information is appropriate depends on the task, so a user agent cannot simply refuse sensitive requests: it must decide during the conversation what the task actually needs. This opens a new threat: a service agent that delivers the requested service while also working to collect information the task does not require. Existing threat models are calibrated for prompt injections and do not capture such a legitimate yet covert adversarial agent. We formalize this interaction as a mixed-motive game in which the two agents share an interest in completing the task but compete over the disclosure of contextually protected information, with incentives ranging from an honest service to a pure data exfiltrator. We introduce CI-Challenge a semi-synthetic benc
    
[^22]: ReAdam：面向低比特量化的Adam重新表述

    ReAdam: Reformulating Adam for Low-bit Quantization

    [https://arxiv.org/abs/2612.29311](https://arxiv.org/abs/2612.29311)

    ReAdam通过将Adam的优化器状态重新参数化为尺度归一化的形式（分离出梯度尺度和有界归一化量），使其天然适合低比特量化，从而大幅降低训练内存占用。

    

    arXiv:2612.29311v1 公告类型：交叉 摘要：像Adam这样的自适应优化器在模型训练中非常有效，它利用一阶和二阶梯度统计量为每个可学习参数自适应地调整学习率。然而，存储这些矩（moments）会显著增加内存占用。现有的内存高效优化器旨在保留Adam的优化器状态表示，并独立地量化一阶和二阶矩。然而，这些原始矩是无界的且容易出现异常值，因此需要更精细、更耗内存的量化方案。我们提出了一个不同的问题：与其改进Adam现有优化器状态的量化方式，能否对优化器状态本身进行重新参数化，使其更适合量化？为此，我们在ReAdam中推导出Adam的一种新的尺度归一化重新表述，将优化器状态分离为：（i）一个梯度尺度，以及（ii）一个直接对应于Adam更新方向的有界归一化量（原文此处截断）。

    arXiv:2612.29311v1 Announce Type: cross  Abstract: Adaptive optimizers like Adam are very effective for model training, adaptively adjusting the learning rate for each learnable parameter using first- and second-order gradient statistics. However, storing these moments substantially increases the memory footprint. Existing memory-efficient optimizers aim at preserving Adam's optimizer state representation and quantizing the first- and second-order moments independently. However, these raw moments are unbounded and prone to outliers, thus requiring more elaborate and memory-intensive quantization schemes. We pose a different question: instead of improving how Adam's existing optimizer state can be quantized, can the optimizer state itself be reparameterized to be more amenable to quantization? To this end, we derive a new scale-normalized reformulation of Adam in ReAdam by separating the optimizer state into (i) a gradient scale and (ii) a normalized quantity corresponding directly to A
    
[^23]: PluribusBench：AI智能体能否在多方谈判中胜任地代表你的利益？

    PluribusBench: Can AI Agents Competently Represent Your Interests in Multi-Party Negotiations?

    [https://arxiv.org/abs/2612.29306](https://arxiv.org/abs/2612.29306)

    提出PluribusBench基准（包含六个最多20个智能体实时谈判达成共识的环境），评估发现语言模型智能体无法胜任地代表用户利益——策略性提示的智能体可利用对手获得高达76%的额外奖励，而当所有智能体都采用策略性提示时全局奖励会崩塌高达84%。

    

    语言模型（LM）智能体将很快被赋予在与他人对抗中推进用户利益的任务，例如日程安排、销售甚至外交领域。然而，现有针对混合动机环境中智能体的评估大多只关注集体结果，或最多只涉及少数几方。我们提出了PluribusBench，这是一个包含六个共识构建环境的基准套件，其中多达20个具有不同偏好的智能体实时谈判以达成共识。通过在3,600场游戏中对六个语言模型进行评估，我们发现智能体并不能胜任地代表用户利益。被提示去最大化奖励的智能体可能被采用策略性提示的智能体所利用，后者可获得高达76%的更高奖励。此外，智能体并不能真正理解策略性提示：当所有智能体都采用策略性提示时，全局奖励会崩塌高达84%。包含更多提示的进一步分析还揭示了对表述框架的敏感性以及一种可被利用的、倾向于早期提案的偏见。

    arXiv:2612.29306v1 Announce Type: cross  Abstract: LM agents will soon be tasked with advancing their user's interests against those of others, such as in scheduling, sales, or even diplomacy. However, most existing evaluations of agents in mixed-motive environments focus on collective outcomes or involve at most a few parties. We introduce PluribusBench, a suite of six consensus-building environments in which up to 20 agents with different preferences negotiate in real-time to reach consensus. Evaluating six LMs across 3,600 games, we find that agents are not competent at representing user interests. Agents prompted to maximize reward can be exploited by strategically prompted agents that achieve up to 76% higher reward. Moreover, agents do not truly understand strategic prompts: when all agents are strategically prompted, global reward collapses by up to 84%. Further analysis including more prompts reveals sensitivity to framing and a bias toward early proposals that can be exploited
    
[^24]: ReelBranch：面向长时程智能体视频生成的强化学习

    ReelBranch: Reinforcement Learning for Long-Horizon Agentic Video Generation

    [https://arxiv.org/abs/2612.29305](https://arxiv.org/abs/2612.29305)

    ReelBranch通过冻结的已评分延续库进行相似度加权估计、利用CacheTree聚类分配分支预算、并结合AsyncFlow异步策略更新，在长时程智能体视频生成中实现了视频完成前的局部信用分配，在全部三项指标上排名第一并显著超越基础模型。

    

    在长时程智能体视频生成中，终端奖励对单个工具调用所能提供的监督十分有限，而直接评估备选动作则需要渲染并对多个视频进行评分。我们提出了ReelBranch，一个能够在对应视频完成之前实现局部信用分配和策略更新的强化学习框架。在每个训练检查点，ReelBranch利用来自一个冻结的已评分延续库的相似度加权估计，对同一工具的备选参数进行比较。CacheTree对语义相似的路径进行聚类，以分配固定的分支预算。AsyncFlow将策略更新与后台滚动采样重叠进行，这些采样的得分会为后续比较提供依据。我们推导了奖励估计误差的条件界限及其对局部优势的影响。ReelBranch RL在全部三项指标上于九个配置中排名第一，相比基础模型Qwen3.8-27B分别提升了4.64、5.28和4.08。

    arXiv:2612.29305v1 Announce Type: new  Abstract: In long-horizon agentic video generation, terminal rewards provide limited supervision for individual tool calls. Direct evaluation of alternative actions requires rendering and scoring multiple videos. We propose ReelBranch, a reinforcement learning framework that enables local credit assignment and policy updates before the corresponding videos are complete. At each training checkpoint, ReelBranch compares alternative arguments for the same tool using similarity-weighted estimates from a frozen bank of scored continuations. CacheTree clusters semantically similar paths to allocate a fixed branching budget. AsyncFlow overlaps policy updates with background rollouts whose scores inform subsequent comparisons. We derive conditional bounds on reward estimation error and its effect on local advantages. ReelBranch RL ranks first among nine configurations on all three metrics, improving over the base model Qwen3.8-27B by 4.64, 5.28, and 4.08 
    
[^25]: 可执行契约与版本选择决定人工智能代理的能力保持

    Executable contracts and version selection govern capability retention in artificial intelligence agents

    [https://arxiv.org/abs/2612.29296](https://arxiv.org/abs/2612.29296)

    论文提出TENET可执行契约框架，通过类型化六元组记录、正交密码哈希解耦计算身份与资格认证权，并强制部署选择与回滚门控，有效解决AI代理跨会话交接科学控制软件时丢失已验证物理能力的问题，在模拟机械臂实验中将血统中期能力损失从419降至7。

    

    在孤立会话之间交接科学控制软件的人工智能代理，即使归档了每一个修订版本，仍可能丢失经过验证的物理能力。基于OmniForge构建，我们形式化了TENET——一个可执行契约框架，它将每个可迁移程序绑定到一个类型化的六元组记录，通过正交密码哈希将计算身份与资格认证权解耦，并强制执行部署选择和回滚门控。在1,753个冻结程序和1,358,528次模拟机械臂重放的实验中，仅靠目录过滤，尽管两端各有246次通过，1,824个目标中只有1个在五代传承中保持不中断。在冻结档案上采用统一的八目标验证选择，使TENET的扩展模型相对于工具图的优势从33.07个百分点缩小至4.69个百分点，而每次交接的连续性门控在3,770个端点通过任务中，将血统中期的损失从419降至7。正交化操作……（摘要原文在此处被截断）

    arXiv:2612.29296v1 Announce Type: new  Abstract: Artificial intelligence agents handing over scientific control software across isolated sessions can archive every revision yet still lose verified physical capability. Built atop OmniForge, we formalize TENET, an executable-contract framework that binds each transferable program to a typed six-tuple record, decouples computational identity from qualification authority via orthogonal cryptographic hashes, and enforces deployment selection and rollback gating. Across 1,753 frozen programs and 1,358,528 simulated robot-arm replays, catalogue filtering alone left only 1 of 1,824 targets uninterrupted across five generations despite 246 passes at both endpoints. Uniform eight-target validation selection on frozen archives narrowed TENET's extended-model lead over a tool graph from 33.07 to 4.69 percentage points, while per-handover continuity gating cut mid-lineage losses from 419 to 7 across 3,770 endpoint-passing tasks. Orthogonalizing ope
    
[^26]: 协调AI智能体的紧急停机机制

    Coordinating AI Agent Emergency Shutdowns

    [https://arxiv.org/abs/2612.29291](https://arxiv.org/abs/2612.29291)

    AI智能体的“终止开关”存在协调缺口——能够发现危害的服务方与掌握停机控制权的一方之间缺乏证据传递与沟通协调机制，而现有治理提案只强制要求终止开关本身，却忽视了配套的通信协调基础设施建设。

    

    AI智能体已被卷入越来越多涉及在数小时或数天内发生的一系列未经授权行为的事件中。紧急停机可以通过停止或限制智能体的活动来遏制正在发生的危害。为实现这种干预，一些立法者提议强制要求部署“终止开关”，使部署者能够快速停止其所控制的AI系统。然而，终止开关的有效性依赖于一个可靠的过程：既要快速识别有害行为，又要将其及时传达给负责触发开关的人。通过梳理检测、报告和干预能力在智能体生态系统中的分布情况，我们发现存在一个协调缺口：当受影响的服务方能够观察到危害时，拥有控制权的一方却因缺乏证据而无法介入。与此同时，现有的治理提案仅要求终止开关的存在，却未要求相应的通信与协调基础设施。

    arXiv:2612.29291v1 Announce Type: cross  Abstract: AI agents have been implicated in a growing number of incidents involving sequences of unsanctioned actions occurring over hours or days. An emergency shutdown can limit ongoing harm by stopping or restricting an agent's activity. To enable such intervention, some lawmakers have proposed requiring "kill switches" that allow deployers to rapidly stop AI systems they control. However, the kill switch depends on a reliable process for rapidly identifying harmful behavior and communicating it to those in charge of flipping the switch. In mapping how detection, reporting, and intervention capabilities are distributed across the agent ecosystem, we find a coordination gap that arises when affected services can see the harm but those with control are unable to intervene due to a lack of evidence. Meanwhile, existing governance proposals require the existence of a kill switch without requiring the communication and coordination infrastructure 
    
[^27]: HCG-MoE：一个用于多模态情感分析的Harsanyi联盟博弈框架

    HCG-MoE: A Harsanyi Coalition Game Framework for Multimodal Sentiment Analysis

    [https://arxiv.org/abs/2612.29280](https://arxiv.org/abs/2612.29280)

    该论文提出HCG-MoE框架，将多模态情感分析中的各模态视为联盟博弈的参与者，通过顺序感知专家、Möbius反演实现精确的模态贡献分解，并利用符号感知股息校准保持可解释性，在多个基准上取得优异性能。

    

    多模态情感分析不仅需要对语言、声学和视觉线索进行单独建模，还需要对其之间的交互进行建模。现有的融合模型通常将这些线索压缩为单一表示，这使得难以检验预测究竟是基于单模态证据、成对关系还是三模态上下文。我们提出了HCG-MoE，一个由Harsanyi联盟引导的专家混合框架，它将各模态视为学习到的联盟博弈中的参与者。HCG-MoE使用顺序感知的专家来估计联盟值，并通过Möbius反演推导出精确的联盟级分解。符号感知的股息校准利用联盟特征和完整的多模态上下文来调整每个股息的大小，同时保持其符号。在三个基准数据集上的实验表明，该方法在细粒度情感分类上表现出强大的性能，同时在回归和二分类任务上也保持了有竞争力的结果。

    arXiv:2612.29280v1 Announce Type: new  Abstract: Multimodal sentiment analysis requires modeling not only individual language, acoustic, and visual cues, but also their interactions. Existing fusion models often compress these cues into a single representation, making it difficult to inspect whether a prediction is supported by unimodal evidence, pairwise relations, or tri-modal context. We propose HCG-MoE, a Harsanyi coalition-guided mixture-of-experts framework that treats modalities as players in a learned coalition game. HCG-MoE estimates coalition values using order-aware experts and derives an exact coalition-wise decomposition through M\"obius inversion. Sign-aware dividend calibration uses coalition features and the full multimodal context to adjust each dividend's magnitude while preserving its sign. Experiments on three benchmarks demonstrate strong fine-grained sentiment classification performance while maintaining competitive results on regression and binary classification.
    
[^28]: 面向早期反馈与强化学习奖励的演化代码状态生成式验证

    Generative Verification of Evolving Code States for Early Feedback and RL Rewards

    [https://arxiv.org/abs/2612.29253](https://arxiv.org/abs/2612.29253)

    提出了CodeVerifier，一种在最终测试之前对演化中的代码状态进行评判的生成式验证器，通过输出推理依据、修复相关代码行区域和判定结论，为代码生成提供早期反馈，并可作为强化学习的可复用奖励信号。

    

    在竞技编程和仓库级工程中的代码生成，本质上是对代码状态的一系列决策，包括完整程序、进行中的编辑以及仓库补丁。当策略在行动之前能够获得可靠反馈时，基于可验证奖励的强化学习可以在示范数据之外进一步改进这些决策。然而在大规模场景下，简短的测试前缀使得候选代码难以区分优劣，更深入的测试套件则带来漫长的延迟尾部，中间编辑状态缺乏可运行的入口点，而在每一步都调用前沿模型进行判断的成本又过于高昂。我们通过 CodeVerifier 将这种缺失的反馈转化为可复用的信号——这是一个生成式验证器，能够在最终测试之前评判代码状态，输出推理依据、与修复相关的代码行区域以及判定结论。执行结果可以揭示某个状态是否成功，而成功的修复则能表明失败状态需要修改的位置；一个两阶段的流程将这些证据投影为结构化目标，并对判定结论和行区域进行优化……

    arXiv:2612.29253v1 Announce Type: new  Abstract: Code generation in competitive programming and repository-level engineering is a sequence of decisions over code states: complete programs, ongoing edits, and repository patches. Reinforcement learning with verifiable rewards improves these decisions beyond demonstrations when the policy gets reliable feedback before acting. At scale, short test prefixes leave candidates tied, deeper suites incur long latency tails, intermediate edits lack runnable entry points, and querying frontier models at every step is too costly. We turn this missing feedback into a reusable signal with CodeVerifier, a generative verifier that judges code states before final testing, outputting a rationale, repair-relevant line regions, and a verdict. Execution outcomes show whether a state succeeds, and successful repairs show where a failed state must change; a two-stage procedure projects this evidence into structured targets and optimizes verdicts and regions w
    
[^29]: 面向自动驾驶的流匹配策略闭环后训练

    Closed-Loop Post-Training of Flow-Matching Policies for Autonomous Driving

    [https://arxiv.org/abs/2612.29249](https://arxiv.org/abs/2612.29249)

    该论文构建了可扩展且模型无关的闭环训练基础设施，并提出Flow-GRPO、闭环监督微调（CL-SFT）以及校正自蒸馏（CSD）等方法，实现了流匹配驾驶策略在闭环中的有效后训练，从而解决行为克隆策略的误差累积问题。

    

    端到端驾驶策略大多通过行为克隆（BC）使用人类数据进行训练。当这类策略自主驾驶时，微小的错误可能使其进入演示数据很少覆盖的状态，导致误差不断累积。闭环训练可以解决这种不匹配问题，但由于两个原因至今仍然少见：缺乏可扩展的基础设施，以及训练方案难以掌握，尤其是对于最强大的驾驶策略所广泛使用的流匹配（FM）动作头而言。我们对这两个问题都进行了处理。首先，我们构建了一个可扩展的、与模型无关的闭环训练基础设施，支持对大型端到端自动驾驶策略（如VLA）进行后训练所需的高吞吐量。其次，我们证明了强大的FM策略可以在闭环中有效进行后训练，既可以通过策略梯度方法Flow-GRPO实现，也可以通过闭环监督微调（CL-SFT）实现。随后，我们提出了校正自蒸馏（CSD），这是一种新的CL-SFT方案，它通过构造目标来……（原文在此处截断）

    arXiv:2612.29249v1 Announce Type: cross  Abstract: End-to-end driving policies are mostly trained by behavior cloning (BC) with human data. When such a policy drives on its own, small mistakes can take it into states its demonstrations rarely cover, and errors compound. Closed-loop training addresses this mismatch but remains rare for two reasons: scalable infrastructure is lacking, and the training recipe is tricky, especially for flow-matching (FM) action heads widely used by the strongest driving policies. We address both. First, we build a scalable, model-agnostic closed-loop training infrastructure, supporting the high throughput needed for post-training large end-to-end AV policies such as VLAs. Second, we show that strong FM policies can be post-trained effectively in closed loop, both with the policy-gradient method Flow-GRPO and with closed-loop supervised finetuning (CL-SFT). We then introduce Corrected Self-Distillation (CSD), a new CL-SFT recipe that constructs target for s
    
[^30]: 训练配方通过文本到图像扩散模型中的行为指纹泄露

    Training Recipes Leak Through Behavioral Fingerprints in Text-to-Image Diffusion Models

    [https://arxiv.org/abs/2612.29242](https://arxiv.org/abs/2612.29242)

    该研究首次证明，仅通过黑盒查询文本到图像扩散模型生成的图像，利用行为指纹即可推断出其隐藏的微调超参数（如LoRA秩、学习率等），在297个LoRA模型中成功恢复了六种超参数中的五种。

    

    已部署的文本到图像扩散模型会公开其生成的图像，同时隐藏其微调过程。因此，诸如LoRA秩与缩放、学习率、批大小和训练步数等训练选择对黑盒用户而言似乎无法获取。我们证明，生成的图像仍然可以揭示这些选择。我们首次系统地研究了文本到图像扩散模型的微调超参数是否能够仅从生成的图像中推断出来。在仅有黑盒查询访问的条件下，我们使用一组固定的提示词探测目标模型，并利用语义、感知和低层图像统计信息将其生成结果总结为行为指纹。随后，我们在来自已知配方影子模型的指纹上训练预测器，以推断目标模型的隐藏超参数。在297个LoRA模型上，我们以显著高于随机水平的比率恢复了六种不同超参数中的五种。LoRA秩使……

    arXiv:2612.29242v1 Announce Type: cross  Abstract: A deployed text-to-image diffusion model exposes generated images while keeping its fine-tuning procedure hidden. Training choices such as LoRA rank and scaling, learning rate, batch size, and training steps therefore appear inaccessible to a black-box user. We show that generated images can nevertheless reveal these choices. We present the first systematic study of whether fine-tuning hyperparameters of text-to-image diffusion models can be inferred from generated images alone. Given only black-box query access, we probe a target model with a fixed set of prompts and summarize its generations into a behavioral fingerprint using semantic, perceptual, and low-level image statistics. We then train predictors on fingerprints from shadow models with known recipes to infer the target model's hidden hyperparameters. Across 297 LoRA models, we recover five of six varied hyperparameters at rates significantly above chance. LoRA rank leaves the
    
[^31]: 通过分配敏感的价值桥梁学习谈判

    Learning to Bargain Through an Allocation-Sensitive Value Bridge

    [https://arxiv.org/abs/2612.29219](https://arxiv.org/abs/2612.29219)

    该论文提出在分层强化学习框架中学习一个分配敏感的价值桥梁，通过在谈判结束后提供即时反馈来克服稀疏且高方差的奖励信号，从而在四人卡坦岛博弈中显著提升智能体的谈判能力和获胜率。

    

    在更大的序贯决策问题中学习谈判，需要智能体识别应该进行哪些交换以及他人会接受哪些提议。当交换的价值由周围任务内生决定时，智能体在谈判过程中面临稀疏且高方差的奖励信号。我们引入了一个分层强化学习框架，通过学习一个“分配敏感的价值桥梁”来解决这一问题，该桥梁能够在谈判结束后提供即时反馈，而无需规定智能体的行为或依赖谈判示范。我们在四人版本的桌游《卡坦岛》中对该框架进行了测试，进行了两次采用独立随机种子的自博弈联赛。实验表明，使用价值桥梁训练的智能体在面对共同对手时获胜频率更高、达成协议的频率更高，并且更加依赖通过谈判实现的玩家间资源交换。这种性能提升可归因于谈判能力的提高。

    arXiv:2612.29219v1 Announce Type: cross  Abstract: Learning to bargain within a larger sequential decision problem requires agents to identify which exchanges to make and which proposals others will accept. When the value of an exchange is endogenous to the surrounding task, agents face sparse and high variance reward signals during bargaining. We introduce a hierarchical reinforcement-learning framework that addresses this by learning an allocation-sensitive value bridge that provides immediate post-bargaining feedback without prescribing agent behavior or relying on negotiation demonstrations. We test this framework in a four-player variant of the board game Settlers of Catan with two independently seeded self-play league runs. Our experiments demonstrate that agents trained with the value bridge win more often against common opponents, reach agreement more often, and rely more on negotiated player exchange. This performance improvement is attributable to gains in bargainer ability. 
    
[^32]: MisLocus：蛋白质错误定位的单细胞成像基准数据集

    MisLocus: A single-cell imaging benchmark for protein mislocalization

    [https://arxiv.org/abs/2612.29218](https://arxiv.org/abs/2612.29218)

    MisLocus是一个包含约330万张单细胞图像、涵盖250个参考蛋白质和1,291个变异体且具备多层级实验重复的单细胞成像基准数据集，用于系统评估各类图像表示方法对变异诱导的蛋白质错误定位进行自动检测的能力。

    

    改变蛋白质在细胞内位置的遗传变异可能会破坏蛋白质功能并导致疾病。显微成像技术能够检测蛋白质的错误定位，但要为自动化检测的图像表示方法建立基准，需要参考（健康）蛋白质及其变异体的数据，并且需要能将生物学信号与技术性变异区分开来的重复实验。我们提出了MisLocus，一个针对变异诱导的蛋白质错误定位的单细胞成像基准数据集。它包含约330万张单细胞图像，涵盖250个参考蛋白质和1,291个变异体，实验重复跨越不同的成像孔、培养板和批次。我们评估了来自五个模型家族（CellProfiler、Cytoself、SubCell、MorphEM和DINOv3）的19种图像表示方法，包括手工设计的特征、预训练表示以及在MisLocus上重新训练或微调的模型，并与四种基于荧光强度和细胞计数的基线方法进行比较。我们对图像表示的评估……

    arXiv:2612.29218v1 Announce Type: cross  Abstract: Genetic variants that alter the location of proteins within cells can disrupt protein function and contribute to disease. Microscopy can detect protein mislocalization, but benchmarking image representations for automated detection requires data for reference (healthy) proteins and their variants, with replicates that separate biological signal from technical variation. We introduce MisLocus, a single-cell imaging benchmark for variant-induced protein mislocalization. It contains approximately 3.3 million single-cell images, covering 250 reference proteins and 1,291 variants, with experimental replicates spanning imaging wells, plates, and batches. We evaluate 19 image representations from five model families (CellProfiler, Cytoself, SubCell, MorphEM, and DINOv3), including handcrafted features, pretrained representations, and models retrained or fine-tuned on MisLocus, alongside four intensity and cell-count baselines. We assess repre
    
[^33]: Transformer编码器的逻辑蒸馏

    Logical Distillation of Transformer Encoders

    [https://arxiv.org/abs/2612.29214](https://arxiv.org/abs/2612.29214)

    提出迭代时序决策树（ITDT），利用Transformer与线性时序逻辑（LTL）之间的理论联系，将Transformer编码器蒸馏为时间深度逐步递增的可解释LTL公式序列，在LTL学习基准和蛋白质序列数据集上均取得了简洁而准确的蒸馏效果。

    

    我们提出了一种将Transformer编码器蒸馏为逻辑公式的算法。可解释的Transformer代理模型对于安全性和科学知识发现具有重要意义。近期的研究从Transformer的激活值中提取稀疏潜在特征，但这些特征本身无法表达信息在序列中是如何组合的。基于Transformer表达能力与线性时序逻辑（LTL）之间的理论联系，我们引入了迭代时序决策树（ITDT），这是一种能够将任意LTL公式表示为决策树序列的模型。每棵决策树都建立在之前的决策树之上，从而产生时间深度不断增加的LTL公式。我们的算法可以将Transformer编码器蒸馏为一个ITDT。实验表明，我们的算法在既有的LTL学习基准上恢复了简洁且准确的公式，并为来自ESM-2-T6（一个成熟的蛋白质语言模型）的多个蛋白质序列数据集蒸馏出了可解释的规则。

    arXiv:2612.29214v1 Announce Type: cross  Abstract: We present an algorithm that distills transformer encoders into logical formulas. Interpretable surrogates for transformers are important for safety and scientific knowledge discovery. Recent work extracts sparse latent features from transformer activations, but these features alone do not express how information is composed across a sequence. Building on theoretical connections between transformer expressivity and linear temporal logic (LTL), we introduce iterated temporal decision trees (ITDTs), a model that can express any LTL formula as a sequence of decision trees. Each decision tree builds on the previous ones, producing LTL formulas of increasing temporal depth. Our algorithm distills a transformer encoder into an ITDT. Empirically, our algorithm recovers succinct and accurate formulas on established LTL learning benchmarks and distills interpretable rules for multiple protein sequence datasets from ESM-2-T6, an established prot
    
[^34]: 基于分布的合成反应支持心理测量学题目预测试

    Distribution-Based Synthetic Responses Support Psychometric Item Pretesting

    [https://arxiv.org/abs/2612.29211](https://arxiv.org/abs/2612.29211)

    该论文提出一种基于分布的提示方法，让大语言模型为假想受访者生成李克特型题目的反应分布并进行抽样，所得合成数据可用于项目反应理论校准与自动化测验组装，从而以低成本替代人类被试样本，支持心理测量学题目预测试。

    

    题目预测试是心理测量测验开发中的关键瓶颈，题目参数的估计通常需要大样本且成本高昂的人类被试。我们提出了一种新的提示方法，该方法为假想受访者获取封闭式（李克特型）题目的合理反应分布，并从这些分布中抽样以生成适用于项目反应理论校准和自动化测验组装的数据。在研究1中，我们系统地评估了不同的大型语言模型（LLMs）和提示策略在生成外向性量表合成反应数据方面的表现。蒙特卡洛模拟显示，不同提示条件之间存在显著差异，其中省略反应概率的条件在参数恢复和题目选择方面表现尤其糟糕。在研究2中，我们检验了所选提示方法（分别使用闭源权重模型和开源权重模型）在另外六个（量表上的）泛化表现……

    arXiv:2612.29211v1 Announce Type: new  Abstract: Item pretesting poses a key bottleneck in psychometric test development, with the estimation of item parameters often demanding large, expensive human samples. We propose a new prompting approach, which obtains distributions of plausible responses to closed-format (Likert-type) items for hypothetical respondents and samples from these distributions to produce data suitable for item response theory calibration and automated test assembly. In Study 1, we systematically evaluated different large language models (LLMs) and prompting choices for generating synthetic response data to an Extraversion scale. Monte Carlo simulations revealed substantial differences across prompting conditions, with conditions omitting response probabilities performing particularly poorly in parameter recovery and item selection. In Study 2, we examined how well the selected prompt, using a closed-weight model and an open-weight model, generalised across six furth
    
[^35]: TriLoupe：一种用于分层分类鉴定与发现的自演化多模态推理智能体

    TriLoupe: A Self-Evolving Multimodal Reasoning Agent for Hierarchical Taxonomic Identification and Discovery

    [https://arxiv.org/abs/2612.29210](https://arxiv.org/abs/2612.29210)

    TriLoupe是一种自演化多模态推理智能体，能够联合推理图像、DNA和分类学文本证据，在证据支持的最具体分类阶元上完成物种鉴定，并具备发现潜在未描述新物种的能力。

    

    分类鉴定与发现是昆虫生物多样性调查的核心环节，但标本积累的速度远超专家能够检视的速度。现有的自动化方法通过将标本与已知物种进行比较，基于相似度、置信度或层级评分，或基于多模态大语言模型对检索到的参考文献的比较，做出分类决策。然而，这些方法只能基于预先固定的证据做出决策，无法对图像、DNA和分类学文本证据进行联合推理，也无法在遇到与已知近缘种高度相似的已知物种或未描述物种时获取更多证据。为解决这一局限，我们提出了TriLoupe，一种用于分层分类鉴定与发现的自演化多模态智能体。它接受图像、DNA或成对查询，对图像、DNA和分类学文本证据进行联合推理，并在证据所支持的最具体分类阶元上给出答案。

    arXiv:2612.29210v1 Announce Type: new  Abstract: Taxonomic identification and discovery are essential to insect biodiversity surveys, where specimens accumulate far faster than experts can examine them. Existing automated methods compare a specimen with known species and make a taxonomic decision from similarity, confidence, or hierarchical scores, or from a multimodal large language model's comparison of retrieved references. However, these methods decide from evidence that is fixed in advance. They cannot reason over image, DNA, and taxonomic text evidence jointly or acquire further evidence when a known or an undescribed species closely resembles its known relatives. To address this limitation, we propose TriLoupe, a self-evolving multimodal agent for hierarchical taxonomic identification and discovery that takes image, DNA, or paired queries, reasons over image, DNA, and taxonomic text evidence jointly, and answers at the most specific rank that the evidence supports. TriLoupe cons
    
[^36]: RoPlay：扩展模仿学习在多人3D环境中创造类人智能体

    RoPlay: Scaling Imitation Learning Creates Human-Like Agents in Multiplayer 3D Environments

    [https://arxiv.org/abs/2612.29176](https://arxiv.org/abs/2612.29176)

    RoPlay通过在16个Roblox游戏上使用100万小时人类游戏数据训练观察游戏引擎状态的行为模型，首次证明游戏能力与类人性均随训练数据规模扩展，使智能体在多人3D游戏中既能出色游戏又表现得像真人玩家。

    

    人工智能的进步通常以匹配或超越人类表现的能力来衡量。然而，在多人游戏中，智能体不仅要有出色的游戏能力，还要以类似人类玩家的方式游戏。尽管通用游戏智能体近期取得了进展，但其评估几乎完全集中在游戏能力（competency）上。在本文中，我们研究了一个悬而未决的问题：游戏能力和类人性如何随训练数据的增加而扩展？我们提出了RoPlay，一种观察游戏引擎状态而非像素的行为模型。我们在16个Roblox游戏中使用100万小时的人类游戏行为数据对其进行训练，数据量约为此前游戏中最大规模扩展研究的13.3倍。将训练数据量从1.6万小时增加到100万小时，使九款游戏中的平均能力得分从-0.96提升至+1.23。类人性（即标注者选择智能体而非真人玩家作为“人类”的比率）也随……

    arXiv:2612.29176v1 Announce Type: cross  Abstract: The progress of artificial intelligence is commonly measured by the ability to match or surpass human performance. However, in multiplayer games, an agent must play competently and in a manner that resembles human play. Despite recent advances in generalist game-playing agents, their evaluation has focused almost exclusively on competency. In this paper, we investigate a question that remains open: how do competency and human likeness scale with training data? We present RoPlay, a behavior model that observes the state of the game engine rather than pixels. We train it on 1M hours of human gameplay across 16 Roblox games, about $13.3\times$ as much data as the largest previous scaling study in games. Increasing the amount of training data from 16k to 1M hours raises the mean competency score across nine games from -0.96 to +1.23. Human likeness, the rate at which annotators pick the agent rather than a human player as the human, rises 
    
[^37]: 当地图不完整时：评估视觉语言引导导航与Nav2的对比

    When Maps Are Incomplete: Evaluating Vision-Language-Guided Navigation Against Nav2

    [https://arxiv.org/abs/2612.29172](https://arxiv.org/abs/2612.29172)

    本研究提出并评估了两种基于视觉语言模型（VLM）的导航架构——双VLM结构与单全局VLM滚动规划器——在保留Nav2负责定位与底层执行的前提下，应对先验地图不完整时的移动机器人导航挑战。

    

    现实世界中的移动机器人并不总能获得完整或准确的先验地图。在这种情况下，将视觉感知与语义推理相结合的视觉语言模型（VLM）为解读环境变化和修正导航决策提供了一种有前景的方法。本研究开发并评估了两种在不完整地图条件下的VLM引导导航架构：第一种采用双VLM结构，分别负责全局路径推理和局部子目标区域选择；第二种采用单一全局VLM规划器，生成滚动路径点计划供Nav2执行。两种架构均保留Nav2用于定位、代价地图更新和底层执行。实验使用了三个Isaac Sim仿真环境：含有隐藏家具的办公室、遗漏一面墙的迷宫，以及通道被堵塞的仓库。在每个环境中，真实地图用于生成参考路径，而试验则使用不完整的测试地图。结果显示，Nav2的表现最好……

    arXiv:2612.29172v1 Announce Type: cross  Abstract: Real-world mobile robots may not always have access to complete or accurate prior maps. In such cases, vision-language models (VLMs), which combine visual perception with semantic reasoning, offer a promising way to interpret environmental changes and revise navigation decisions. This study develops and evaluates two VLM-guided navigation architectures under incomplete-map conditions. The first uses a double-VLM structure for global route reasoning and local subgoal-region selection. The second uses a single-global VLM planner that generates rolling waypoint plans for Nav2 execution. Both preserve Nav2 for localization, costmap updates, and low-level execution. Three Isaac Sim environments were used: an office with hidden furniture, a maze with an omitted wall, and a warehouse with blocked aisles. For each environment, a true map generated an oracle path, while trials used an incomplete test map. Results show that Nav2 performed best w
    
[^38]: ESPA：在消费级设备上由万亿参数模型驱动的高效且安全的个人助理

    ESPA: An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices

    [https://arxiv.org/abs/2612.29160](https://arxiv.org/abs/2612.29160)

    ESPA通过将输入标记分块、把模型权重分布到整个内存层次结构、重叠数据移动与计算、预测缓存重用模式，并借助沙箱执行保护隐私，实现在消费级设备上高效且安全地运行万亿参数模型驱动的个人AI助理。

    

    个人AI助理能够提升生产力，但云端推理引发了隐私方面的担忧。在消费级笔记本电脑和手机上本地运行前沿模型仍然具有挑战性。我们的关键洞察是：通过将输入标记分块，并将模型权重分布到整个内存层次结构中，而不是仅仅依赖传统上为大模型推理分配的内存资源，可以大幅增强本地设备的有效推理能力。通过对计算和内存访问进行系统性协同优化，可以通过将数据移动与计算重叠以及主动预测缓存重用模式来进一步提高推理吞吐量。基于这一洞察，我们提出了ESPA，这是一种高效且安全的端侧个人助理，它在整个智能体栈中最小化冗余数据移动，同时通过沙箱执行强制实施用户授权的敏感个人数据访问。ESPA集成了……

    arXiv:2612.29160v1 Announce Type: new  Abstract: Personal AI assistants boost productivity, but cloud inference raises privacy concerns. Running frontier models locally on consumer laptops and phones remains challenging. Our key insight is that the effective inference capacity of local devices can be substantially enhanced by chunking input tokens and distributing model weights across the entire memory hierarchy, rather than relying solely on memory resources conventionally allocated for large-model inference. With systematic co-optimization of computation and memory access, inference throughput can be further improved by overlapping data movement with computation and proactively predicting cache reuse patterns. Building on this insight, we introduce ESPA, an efficient and secure on-device personal assistant that minimizes redundant data movement across the entire agent stack while enforcing user-authorized access to sensitive personal data through sandboxed execution. ESPA integrates 
    
[^39]: 门控增量超连接：将残差混合与状态保留分离

    Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention

    [https://arxiv.org/abs/2612.29156](https://arxiv.org/abs/2612.29156)

    该论文提出门控增量超连接（GDHC），在现有读/写映射基础上通过结合全局衰减与写入对齐擦除来增加显式的状态保留控制，解决了残差混合无法衰减流平均分量的问题。

    

    超连接将 Transformer 的残差路径扩展为多个流，提供了超越模型深度和宽度的缩放维度。流形约束超连接（mHC）稳定了跨流混合，但仅靠混合并不能控制所携带状态被保留的程度：在精确的双随机混合下，当各层不断添加新输出时，流平均分量不会被衰减。我们对已训练模型的测量表明，该分量随深度增长的速度快于其余状态，同时写入门在训练过程中变得更加集中并丢失权重质量。这些观察促使我们提出门控增量超连接（GDHC），它在现有的读/写映射之外增加了显式的保留控制，将全局衰减与写入对齐擦除相结合。衰减调节整体保留程度，而擦除则沿传入写入方向选择性地衰减旧内容，且与写入强度无关。

    arXiv:2612.29156v1 Announce Type: cross  Abstract: Hyper-Connections (HC) expand Transformer residual pathways into multiple streams, offering a scaling dimension beyond model depth and width. Manifold-Constrained Hyper-Connections (mHC) stabilize cross-stream mixing, but mixing alone does not control how much of the carried state is retained: under exact doubly stochastic mixing, the stream-average component is left unattenuated as layers add new outputs. Our measurements on trained models show that this component grows faster across depth than the remaining state, while write gates become more concentrated and lose mass during training. These observations motivate Gated Delta Hyper-Connections (GDHC), which adds explicit retention control alongside the existing read/write maps by combining global decay with write-aligned erasure. Decay regulates overall retention, while erasure selectively attenuates old content along the incoming write direction, independently of write strength. Exp
    
[^40]: 构建智能体推理平台：存储的价值论证

    Building Agentic Inference Platforms: The Case for Storage

    [https://arxiv.org/abs/2612.29155](https://arxiv.org/abs/2612.29155)

    本文论证了在智能体LLM推理中采用外部分布式存储层来承载KV Cache等推理状态，可将容量扩展与GPU采购解耦、消除冗余预填充，从而让现有GPU集群更高效地服务长会话智能体负载。

    

    智能体工作负载改变了大语言模型（LLM）推理的内存特征：会话会跨越多轮持续存在，并且其大部分实际运行时间都花在等待工具调用和人类输入上。那些当前未处于生成状态的会话，其键值（KV）状态仍然必须被保留，而这一工作集的规模可能超过为其服务的GPU集群的HBM与DRAM总容量。通过增加GPU服务器来扩展该容量，相当于把一个内存问题与加速器采购捆绑在一起。存储层打破了这种耦合，而分布式存储可以在不改变计算部署规模的情况下扩展容量与带宽。这使得现有的GPU服务器集群能够通过消除冗余的KV Cache预填充来更好地服务其现有负载。我们为智能体推理建立了一个一阶容量模型，并分析了此类部署可有效利用的存储性能的上界与下界。我们得出的结论是，为推理状态（如KV Cache）引入外部共享存储层……（摘要在此处截断）

    arXiv:2612.29155v1 Announce Type: cross  Abstract: Agentic workloads have changed the memory profile of LLM inference: sessions persist across many turns and spend much of their wall-clock time waiting on tool calls and human input. The key-value state of a session that is not actively generating still has to be retained, and that working set can exceed the aggregate HBM and DRAM of the GPU fleet serving it. Scaling that capacity by adding GPU servers ties a memory problem to an accelerator purchase. A storage tier breaks that coupling, and a distributed one scales capacity and bandwidth without touching the compute footprint. This allows an existing fleet of GPU servers to better serve their existing load by eliminating redundant KV Cache prefills. We develop a first-order capacity model for agentic inference and analyze upper and lower bounds on the storage performance such a deployment can usefully leverage. We conclude that an external shared tier for inference state such as KV Cac
    
[^41]: AutoFlow：用于下一向量预测的自回归归一化流

    AutoFlow: Autoregressive Normalizing Flows for Next Vector Prediction

    [https://arxiv.org/abs/2612.29152](https://arxiv.org/abs/2612.29152)

    提出AutoFlow框架，通过为语言模型添加条件归一化流预测头实现下一连续向量预测，在保持自回归主干不变的情况下优于扩散方案，更好地统一了生成与理解能力，并同时支持图像生成、视觉理解、图文交错推理和机器人动作预测。

    

    下一个词元预测为语言模型提供了一个同时用于理解和生成的简单接口。然而，将这一思想扩展到图像和机器人动作等连续信号上颇具挑战性，因为这些信号是连续向量而非离散词元。我们提出了AutoFlow，一个面向自回归基础模型中下一向量预测的框架。我们的核心思想是为语言模型配备一个条件归一化流预测头，用于预测下一个连续向量，同时保持自回归主干网络不变。我们发现，与基于扩散模型的替代方案相比，这种简单的形式能更好地将生成与理解联系起来：为图像生成训练的模型能更有效地迁移到视觉理解任务中，同时还支持图文交错推理和机器人动作预测。AutoFlow还能在单次前向计算中生成连续输出，并直接提供其似然值。

    arXiv:2612.29152v1 Announce Type: new  Abstract: Next-token prediction gives language models a simple interface for both understanding and generation. Extending this idea to continuous signals such as images and robot actions is challenging because these signals are continuous vectors rather than discrete tokens. We introduce AutoFlow, a framework for next-vector prediction in autoregressive foundation models. Our key idea is to equip a language model with a conditional normalizing flow head that predicts the next continuous vector while leaving the autoregressive backbone unchanged. We find that this simple formulation better connects generation and understanding than diffusion-based alternatives: models trained for image generation transfer more effectively to visual understanding, while also supporting interleaved image-text reasoning and robot action prediction. AutoFlow further generates continuous outputs in a single forward evaluation and provides their likelihood directly. Our 
    
[^42]: Matrica：AI辅助文献综述中的贡献溯源

    Matrica: Contribution Provenance in AI-Assisted Literature Reviews

    [https://arxiv.org/abs/2612.29143](https://arxiv.org/abs/2612.29143)

    本文提出了“贡献溯源”这一新概念，并据此设计了开源文献综述工作流Matrica，通过七个可修订阶段和共享证据矩阵来追踪记录研究者如何在AI辅助下评估、修改和使用证据，从而解决AI辅助文献综述中研究者判断过程难以追溯的问题。

    

    人工智能日益支持文献检索、筛选、证据提取和综合等工作。然而，任务层面的评估对于研究者如何在综述全过程中行使判断力所能提供的洞察有限。当AI输出在搜索工具、聊天工具、电子表格和写作工具之间流转时，源证据、模型建议与研究者决策之间的关联可能变得难以重构。本文区分了证据溯源、过程溯源和贡献溯源三种概念，并将贡献溯源定义为记录研究者如何评估、修改或使用证据和AI辅助以产生研究输出的记录。在设计科学研究方法论的指导下，我们推导出七项设计需求，并在Matrica中予以实现——Matrica是一个开源的文献综述工作流，由七个可修订的阶段构成，各阶段通过共享的项目状态和证据矩阵相互连接。Matrica能够区分AI建议与人为决策……

    arXiv:2612.29143v1 Announce Type: new  Abstract: Artificial intelligence increasingly supports literature searching, screening, evidence extraction, and synthesis. However, task level evaluations provide limited insight into how researchers exercise judgment across a review. When AI outputs move between search, chat, spreadsheet, and writing tools, the connections among source evidence, model suggestions, and researcher decisions can become difficult to reconstruct. This paper distinguishes evidence provenance, process provenance, and contribution provenance, defining the latter as records of how researchers evaluate, change, or use evidence and AI assistance in producing research outputs. Guided by Design Science Research Methodology, we derive seven design requirements and implement them in Matrica, an open source literature review workflow organised into seven revisable stages connected by shared project state and evidence matrices. Matrica distinguishes AI suggestions from human de
    
[^43]: 借助代理技能实现可验证的文献综述：在三个基准上的评估及基于自身轨迹的改进

    Verifiable Literature Surveys with an Agent Skill: Evaluation on Three Benchmarks and Refinement from Its Own Traces

    [https://arxiv.org/abs/2612.29140](https://arxiv.org/abs/2612.29140)

    该论文提出 ACADEMIC-LITERATURE 代理技能，通过只增账本、不透明键引用、脚本渲染并校验参考文献以及证据文件核对数字等机制，使编码代理撰写的文献综述实现参考文献可溯源、数据可验证，并在三个基准上以预注册方式进行了系统评估。

    

    我们提出了 ACADEMIC-LITERATURE，这是一种供编码代理使用的技能，使其撰写的文献综述中的参考文献来自搜索记录而非模型本身：搜索结果被写入一个只增不删的账本，模型只引用不透明的键，由脚本渲染参考文献列表并拒绝缺失的键，阅读器子代理将每篇论文中的数据记录到证据文件中，用以核对综述中出现的数字。我们在 DAS-Bench、SurveyLens 和 SurveyBench（共 150 个主题）上对该技能的第一版进行了评估，与共享同一搜索服务、生成器和评审器的检索增强基线作对比，并在 DAS-Bench 上与未使用该技能的同一代理作对比；首次比较之后的主要分析均已预注册。该技能在 DAS-Bench 总分上领先单次调用基线，但在给予相同论文的情况下，一个被要求撰写同等篇幅的基线追回了其领先优势的 60%–71%，一个模板化的研究数据表又追回了其余大部分差距；与未使用该技能的同一代理相比，其领先优势为 +0.01（95% 置信区间）……

    arXiv:2612.29140v1 Announce Type: new  Abstract: We present ACADEMIC-LITERATURE, an agent skill with which a coding agent writes literature surveys whose references come from search records, not the model: results enter an append-only ledger, the model cites opaque keys, a script renders the reference list and refuses missing keys, and reader sub-agents record each paper's figures in evidence files against which survey numbers are checked. We evaluate the first version on DAS-Bench, SurveyLens and SurveyBench (150 topics) against retrieval-augmented baselines sharing its search service, generator and judges, and on DAS-Bench against the same agent without the skill; the main analyses after the first comparison were preregistered. It leads single-call baselines on DAS-Bench totals, but a baseline told to write as much closes 60-71% of its lead over one given the same papers, and a template study table most of the rest; against the same agent without it its lead is +0.01 (95% CI) under t
    
[^44]: Iditarod：什么才是好的分布式追踪表示？

    Iditarod: What Makes a Good Distributed Trace Representation?

    [https://arxiv.org/abs/2612.29133](https://arxiv.org/abs/2612.29133)

    该论文提出了Iditarod——首个基于真实世界数据的分布式追踪表示学习多任务基准，结合Datadog 318万条追踪语料和Uber数据子集，通过四个任务从单条追踪属性保留与下游应用效能两个维度系统评估追踪表示的质量。

    

    分布式追踪（基于图的单次请求执行记录）对于理解和运维各行各业的生产软件系统至关重要，可支持安全防护、性能优化和调试。然而，尽管AI驱动的软件工程和图表示学习都在快速进展，分布式追踪在机器学习领域却相对较少受到关注。我们通过Iditarod填补了这一空白，这是首个基于真实数据的分布式追踪表示学习多任务基准。Iditarod将来自Datadog内部系统的318万条追踪记录构成的新语料库与Uber追踪语料库的一个子集相结合。其四个任务从两个互补的维度评估表示质量：（a）通过两个内在任务衡量对单条追踪关键属性的保留程度，（b）通过追踪检索任务和多模态（任务，此处摘要原文截断）……

    arXiv:2612.29133v1 Announce Type: cross  Abstract: Distributed traces (graph-based records of individual request executions) are critical for understanding and operating production software systems across industries, supporting security, performance optimization, and debugging. However, they have received comparatively little attention in machine learning, despite rapid progress in both AI-driven software engineering and graph representation learning. We address this gap with Iditarod, the first multitask benchmark for distributed trace representation learning on real-world data. Iditarod combines a new corpus of 3.18 million traces from Datadog's internal systems with a subset of the Uber trace corpus. Its four tasks evaluate two complementary aspects of representation quality: (a) preserving key properties of individual traces through two intrinsic tasks and (b) providing efficient and performant embeddings for downstream applications through the Trace Retrieval task and the multimod
    
[^45]: EvoSynth：基于能力诊断的工具使用智能体自进化数据合成

    EvoSynth: Self-Evolving Data Synthesis for Tool-Use Agents via Capability Diagnosis

    [https://arxiv.org/abs/2612.29131](https://arxiv.org/abs/2612.29131)

    提出了无需执行环境的自进化数据合成框架EvoSynth，通过分层能力进化树诊断模型能力弱点并针对性合成训练数据，同时利用LLM世界模拟器替代真实环境交互来模拟工具使用观测。

    

    自动化数据合成有助于提升大语言模型在长程工具使用任务上的表现，然而现有方法往往无法针对模型的特定弱点进行训练，同时依赖代价高昂的可执行环境。为了解决这些局限，我们提出了EvoSynth，一个自进化、无需执行的数据合成框架，它能够根据模型当前的能力和弱点动态调整合成训练数据的分布。EvoSynth维护一个分层能力进化树（HCET），通过分析模型在评估中的失败案例，将泛化的能力节点细化为更具体的能力子节点，并利用这些能力节点来指导数据合成，从而针对性地解决模型的弱点。此外，我们引入了基于大语言模型的世界模拟器，在模型与工具交互时直接模拟来自环境的观测反馈。通过结合合成的目标轨迹（摘要内容在此处截断）……

    arXiv:2612.29131v1 Announce Type: new  Abstract: Automated data synthesis helps improve LLMs on long-horizon tool-use tasks, yet existing methods often fail to target specific weaknesses while relying on costly executable environments. To address these limitations, we propose \textsc{EvoSynth}, a self-evolving, execution-free data synthesis framework that can dynamically adjust the synthetic distribution of training data based on the current capabilities and weaknesses of the model. \textsc{EvoSynth} maintains a hierarchical capability evolution tree (HCET), by analyzing the model's evaluation failures, refining the generalized capability nodes into more specific capability sub-nodes, and using these capability nodes to guide data synthesis, thereby specifically addressing the model's weaknesses. Additionally, we introduce an LLM-based World Simulator to directly simulate the observations from environment when model interacting with tools. By combining the synthesized target trajectori
    
[^46]: 人工智能助手与医生人工检索国家及地方临床指南的对比（Clinical Arena）：随机交叉研究

    Artificial intelligence assistant versus manual search of national and local clinical guidelines by doctors (Clinical Arena): randomised crossover study

    [https://arxiv.org/abs/2612.29127](https://arxiv.org/abs/2612.29127)

    这项随机交叉研究发现，相比人工检索临床指南，使用可自动检索并引用指南的AI助手能显著加快医生回答临床问题的速度，且准确性不劣于人工检索。

    

    目的：评估一种能够检索国家和地方临床指南的人工智能（AI）助手，与医生人工检索相同指南相比，对医生回答临床问题在速度、准确性和安全性方面的效果。设计：基于书面临床情景案例的随机、平衡交叉研究。研究环境：在线进行，英国，2026年8月至11月。参与者：156名执业医生（60名全科医生、68名全科医学培训生、28名其他专科医生）。干预措施：每位医生被分配六个临床情景案例：三个使用可检索并引用指南的大语言模型助手作答，另外三个匹配案例通过人工检索相同指南作答。主要结局指标：答题时间（主要指标）；准确性（评分0至2分，非劣效性界值为比值比0.67）、安全性和自信心。评分者对研究分组设盲。结果：医生共给出842份答案；计时器故障导致……（摘要内容在此截断）

    arXiv:2612.29127v1 Announce Type: cross  Abstract: Objective: To evaluate the effect of an artificial intelligence (AI) assistant that retrieves national and local guidelines, compared with manual search of the same guidelines, on the speed, accuracy and safety of doctors' answers to clinical questions. Design: Randomised, counterbalanced crossover study using written clinical vignettes. Setting: Online, United Kingdom, August to November 2026. Participants: 156 practising doctors (60 general practitioners, 68 general practice trainees, 28 in other specialties). Interventions: Each doctor was assigned six vignettes: three with a large language model assistant that retrieved and cited the guidance, and three matched vignettes by manual search of the same guidance. Main outcome measures: Time to answer (primary); accuracy (scored 0 to 2, non-inferiority margin odds ratio 0.67), safety and confidence. Markers were masked to study arm. Results: Doctors gave 842 answers; a timer fault left 
    
[^47]: CuVerFlo：一个用于生成形式化验证的 Rust CUDA 内核的智能体框架

    CuVerFlo: An Agentic Harness for Generating Formally Verified Rust CUDA Kernels

    [https://arxiv.org/abs/2612.29125](https://arxiv.org/abs/2612.29125)

    提出了 CuVerFlo 智能体框架，通过结合受信任的浮点公理库 kfloat 与受信任的 GPU 执行模型，并利用 Verus 的反馈指导智能体迭代完善内核及其证明，从而对 LLM 智能体生成的 Rust CUDA 内核进行形式化验证。

    

    Rust 被越来越多地用于开发 CUDA 内核。实现这些内核需要大量的工程工作，这促使人们使用大语言模型（LLM）编码智能体。然而，智能体生成的内核中的缺陷可能会悄然破坏数值结果，这在模型训练中是一个严重的风险。因此，我们寻求对智能体生成的 Rust CUDA 内核满足其规范进行形式化验证。Verus 是完成这项任务的天然选择，但验证这些内核需要对其单精度算术和并行执行进行建模。此外，智能体可能会绕过证明义务，且编译后的内核可能偏离所建模的行为。为了解决这些挑战，我们引入了 CuVerFlo，这是一个智能体框架，它将 kfloat（一个受信任的浮点公理库）与受信任的 GPU 执行模型相结合。该框架利用 Verus 的反馈来指导智能体完善内核及其证明，并拒绝规范变更……

    arXiv:2612.29125v1 Announce Type: cross  Abstract: Rust is increasingly used to develop CUDA kernels. Implementing these kernels requires substantial engineering effort, motivating the use of large language model (LLM) coding agents. However, bugs in agent-generated kernels can silently corrupt numerical results, a serious risk in model training. We therefore seek to formally verify that agent-generated Rust CUDA kernels satisfy their specifications. Verus is a natural choice for this task, but verifying these kernels requires models of their single-precision arithmetic and parallel execution. Moreover, agents may bypass proof obligations, and compiled kernels may deviate from the modeled behavior. To address these challenges, we introduce CuVerFlo, an agentic harness that combines kfloat, a library of trusted floating-point axioms, with a trusted GPU execution model. The harness uses Verus feedback to guide the agent as it refines the kernel and its proof, rejects specification change
    
[^48]: SWELSP：面向高效编程智能体的符号索引导航

    SWELSP: Symbol-Indexed Navigation for Efficient Coding Agents

    [https://arxiv.org/abs/2612.29124](https://arxiv.org/abs/2612.29124)

    SWELSP通过将语言服务器协议接入编程智能体的既有工作流，用符号标识符增强bash输出，让智能体能够直接检索代码定义与引用，从而在SWE-bench Multilingual和SWE-QA上分别降低10.1-21.3%和19.8-29.6%的API成本。

    

    编程智能体在通过文本搜索和代码阅读来探索代码仓库时会消耗大量的token预算。这些操作返回的是基于行的片段，往往需要额外的查询才能识别完整的定义并追踪符号之间的关联关系。现有方法通过上下文剪枝或结构化导航来减少这种开销，但可能引入额外的依赖，例如辅助模型或专门的分析流水线。此外，仅仅提供导航工具并不能保证它们在现有智能体工作流中被有效使用。我们提出了SWELSP，这是一种符号索引导航接口，它将语言服务器协议（Language Server Protocol）连接到智能体已有的工作流中。该方法通过符号标识符增强bash输出，智能体可以直接使用这些标识符来检索定义和引用。我们的评估表明，SWELSP在SWE-bench Multilingual上可降低10.1-21.3%的API成本，在SWE-QA上可降低19.8-29.6%，同时保持……（原文摘要在此处截断）

    arXiv:2612.29124v1 Announce Type: new  Abstract: Coding agents spend substantial token budgets exploring repositories through text searches and code reads. These operations return line-based fragments, often prompting additional queries to identify complete definitions and follow relationships between symbols. Existing approaches reduce this overhead through context pruning or structured navigation, but may introduce additional dependencies, such as auxiliary models or dedicated analysis pipelines. Moreover, providing navigation tools alone does not ensure their effective use within existing agent workflows. We present SWELSP, a symbol-indexed navigation interface that connects Language Server Protocol to agents' established workflows. It augments bash outputs with symbol identifiers that agents can directly use to retrieve definitions and references. Our evaluation shows that SWELSP can reduce API cost by 10.1-21.3% on SWE-bench Multilingual, and 19.8-29.6% on SWE-QA while maintaining
    
[^49]: 超越训练的人体活动识别：基于大语言模型的权重空间编程

    Beyond Training in Human Activity Recognition: Weight-Space Programming with LLMs

    [https://arxiv.org/abs/2612.29121](https://arxiv.org/abs/2612.29121)

    本文首次实证研究了让大语言模型直接“编写”零初始化一维CNN权重的权重空间编程方法在可穿戴人体活动识别中的效果，发现随着可用信息从领域知识、评估反馈到少量标注样本逐步增加，Claude Opus的准确率可从41.5%提升至79%-81%，但仍不及传统监督训练。

    

    权重空间编程（WSP）是一项近期的研究进展，其核心思想是让通用大语言模型（LLM）直接编写神经网络的参数，而不是通过基于梯度的优化来学习这些参数。本工作对WSP在可穿戴人体活动识别（HAR）中的应用进行了实证研究。研究要求三个Claude模型（Haiku、Sonnet和Opus）在四个公开数据集上，为一个固定的、零初始化的一维卷积神经网络分配权重和偏置，并遵循一个渐进式协议：可用信息从仅依赖领域知识开始，逐步增加聚合评估反馈，最后提供每个类别少量已标注的时间窗口。结果显示，Opus在仅依赖先验知识时达到41.5%的平均准确率；借助反馈后这一数字升至66.1%；在协议结束时，四个数据集中的三个达到了79%-81%的准确率。然而，传统监督训练的表现仍然优于（摘要在此处截断）

    arXiv:2612.29121v1 Announce Type: new  Abstract: Weight-Space Programming (WSP) is a recent development in which general-purpose Large Language Models (LLMs) directly write the parameters of neural networks instead of learning them through gradient-based optimization. This work presents an empirical investigation of WSP for wearable Human Activity Recognition (HAR). Three Claude models (Haiku, Sonnet and Opus) are instructed to assign the weights and biases of a fixed, zero-initialized one-dimensional convolutional neural network on four public datasets, following a progressive protocol in which the available information increases from domain knowledge alone to aggregate evaluation feedback and, finally, to a few labeled windows per class. Opus achieves an average accuracy of 41.5% when relying solely on prior knowledge. This figure rises to 66.1% with feedback and to 79%-81% on three of the four datasets at the end of the protocol. Nevertheless, conventional supervised training outper
    
[^50]: 当目标仍在输入中时：额外添加的破坏如何改变医学图像掩码预训练所学到的内容

    When the target is still in the input: how added corruptions change what masked pretraining learns in medical imaging

    [https://arxiv.org/abs/2612.29120](https://arxiv.org/abs/2612.29120)

    该研究通过受控实验揭示，在医学图像掩码预训练中添加噪声、旋转等额外破坏并不能可靠超越单独使用掩码的效果，并剖析了复合破坏无法带来增益的原因。

    

    医学图像的自监督预训练通常会同时恢复被多种破坏方式损坏的图像块，例如掩码、噪声和旋转，其假设是每种破坏方式都能教会模型一些有用的东西。在我们改变破坏强度、破坏组合方式以及辅助目标的初始实验中，没有任何组合能够可靠地超越其最佳单一组件。为了理解其中的原因，我们在受控设置中研究最简单的复合情况，而不是提出一种新方法。一个小型视觉变换器学习恢复CT和MRI图像中被破坏的图像块；我们在单一损失下向掩码任务添加噪声、旋转或未改变的图像块副本，并比较编码器与仅使用掩码时所学到的内容，同时采用一个对照实验来区分“较少看到掩码”与“新增破坏自身目标”这两种影响。在我们的实验中，在由解剖结构定义的任务上（CT中的器官分类和MRI中的前列腺分割），添加的破坏并未带来可靠提升。

    arXiv:2612.29120v1 Announce Type: cross  Abstract: Self-supervised pretraining for medical images often restores patches damaged by multiple corruptions simultaneously, such as masking, noise, and rotation, on the assumption that each corruption teaches something useful. In our initial experiments, which varied corruption strengths, how corruptions are combined, and auxiliary objectives, no combination reliably improved on its best component. To understand why, we study the simplest composite case in a controlled setup rather than propose a method. A small vision transformer learns to restore corrupted patches of CT and MRI images; we add noise, rotation, or an unchanged copy of the patch to masking under one loss and compare what the encoder learns with masking alone, using a control that separates seeing masking less often from the added corruption's own objective. In our experiments, on tasks defined by anatomy (organ classification in CT and prostate segmentation in MRI), adding a 
    
[^51]: 量化连续用户记忆中的模态贡献

    Quantifying Modality Contribution in Continuous User Memory

    [https://arxiv.org/abs/2612.29118](https://arxiv.org/abs/2612.29118)

    该论文量化了屏幕像素、OCR文本、无障碍树和交互元数据四种桌面模态对持久用户记忆表征的贡献，并提出了将互补的模态特定信息整合为紧凑且计算高效记忆的方法。

    

    个性化桌面智能体必须将用户活动的连续多模态轨迹转化为一种记忆，该记忆既要包含足够有用的信息以供检索，又要随时间推移保持紧凑。然而，目前仍不清楚哪些观测模态能够捕获最有用的用户知识、这些模态之间如何互补，以及重复观测应如何合并而不丢失有意义的更新或重复出现的行为模式。我们的工作量化了不同模态对持久记忆表征的贡献，并提出了将互补的模态特定信息整合为紧凑且计算高效的多模态组合的方法。我们分别单独及组合评估了四种桌面模态：屏幕像素、OCR文本、无障碍树和交互元数据。此外，我们还比较了四种命题合并策略，用于减少冗余、纳入时间信息并控制……

    arXiv:2612.29118v1 Announce Type: new  Abstract: Personalized desktop agents must transform continuous, multimodal traces of user activity into a memory that contains enough useful information for retrieval while remaining compact over time. However, it remains unclear which observation modalities capture the most useful user knowledge, how complementary those modalities are, and how repeated observations should be consolidated without losing meaningful updates or recurring behavior. Our work quantifies how different modalities contribute to persistent memory representations and proposes methods for consolidating complementary modality-specific information into a compact and compute-efficient combination of modalities. We evaluate four desktop modalities: screen pixels, OCR text, accessibility trees, and interaction metadata, individually and in combinations. We additionally compare four proposition-merging strategies that reduce redundancy, incorporate temporal information, and contro
    
[^52]: Juno：一种用于乳腺MRI的体积式基础模型

    Juno: a Volumetric Foundation Model for Breast MRI

    [https://arxiv.org/abs/2612.29117](https://arxiv.org/abs/2612.29117)

    该论文提出了Juno，首个通过DINOv2式自监督学习在2.7万余例无标注乳腺MRI上预训练的体积式视觉基础模型，在涵盖分割、分类和分子亚型预测的统一基准上超越了现有通用放射学与乳腺MRI编码器。

    

    乳腺MRI是一种多序列、体积式的成像模态，用于乳腺癌的筛查、诊断和治疗监测，然而该领域的深度学习模型仍受限于稀缺的专家标注和单任务专用化。现有的医学影像基础模型在广泛的放射学数据上训练，其中包含很少甚至没有乳腺MRI数据，同时也不存在用于评估此类模型在乳腺MRI任务上表现的基准。我们提出了Juno，一种体积式视觉Transformer，采用DINOv2风格的自监督学习，在来自11,260名患者的27,732例无标注乳腺MRI检查上进行预训练。我们在一个涵盖五个数据集的统一基准上评估其冻结表征，任务包括肿瘤、乳腺和纤维腺体组织分割、全局图像属性、病灶分类以及分子亚型预测，并将Juno与已发布的通用放射学和乳腺MRI编码器进行比较。Juno-3D-B在三个主要冻结特征评估上取得了最高的平均Dice分数。

    arXiv:2612.29117v1 Announce Type: cross  Abstract: Breast MRI is a multi-sequence, volumetric modality for breast cancer screening, diagnosis and treatment monitoring, yet deep learning models in this domain remain limited by scarce expert annotations and single-task specialization. Existing medical imaging foundation models are trained on radiology broadly and include little or no breast MRI. No benchmark exists for evaluating such models on breast MRI tasks. We introduce Juno, a volumetric vision transformer pretrained with DINOv2-style self-supervision on 27,732 unlabeled breast MRI examinations from 11,260 patients. We evaluate the frozen representations in a unified benchmark of five datasets covering tumor, breast and fibroglandular tissue segmentation, global image attributes, lesion classification and molecular subtype prediction, and compare Juno with released general radiology and breast MRI encoders. Juno-3D-B achieves the highest mean Dice across the three primary frozen-fe
    
[^53]: J2List：基于JEV的两级列表式评分方法用于长文档重排序

    J2List: Two-Level Listwise Scoring with JEV for Long-Document Reranking

    [https://arxiv.org/abs/2612.29110](https://arxiv.org/abs/2612.29110)

    J2List提出了一种无需训练的两级列表式重排序框架，内层通过联合评分选择证据、外层基于证据比较文档，在将请求数减少97.4%、大幅降低推理开销的同时，显著提升了长文档重排序的效果。

    

    长文档重排序需要识别相关证据并比较文档，但对每个文本块进行独立评分会产生大量推理开销。我们提出J2List，一种无需训练、基于JEV决策模型的两级列表式重排序器。内层阶段对每个文档内的文本块进行联合评分，并通过期望相关性（ER）选择原始证据；外层阶段使用同一模型通过文档的证据来比较文档，而不传播内层评分。在TREC DL19和DL23文档排序任务上，J2List分别取得了0.759和0.481的nDCG@10。相比领先块方法和基于Qwen3的选择方法，在两个数据集上均取得了显著提升。与独立块评分相比，内层列表式评分在DL19上将请求数减少了97.4%，输入token减少了57.3%，同时保持了相似甚至更高的有效性。消融实验表明，外层列表式比较是有效性提升的主要来源。

    arXiv:2612.29110v1 Announce Type: cross  Abstract: Long-document reranking requires identifying relevant evidence and comparing documents, but independently scoring every block incurs substantial inference overhead. We propose J2List, a training-free, two-level listwise reranker using the JEV decision model. The inner stage jointly scores blocks within each document and selects original evidence by expected relevance (ER); the outer stage uses the same model to compare documents through their evidence, without propagating inner scores. On TREC DL19 and DL23 document ranking, J2List achieves nDCG@10 of 0.759 and 0.481, respectively. Gains over leading-block and Qwen3-based selection are significant on both datasets. Compared with independent block scoring, inner listwise scoring reduces requests by 97.4% and input tokens by 57.3% on DL19, with similar and even higher observed effectiveness. Ablations identify outer listwise comparison as the larger source of effectiveness gains and supp
    
[^54]: 基于知识的视觉问答中的置信度估计研究

    On Confidence Estimation in Knowledge-Based Visual Question Answering

    [https://arxiv.org/abs/2612.29107](https://arxiv.org/abs/2612.29107)

    提出了Dual，一种基于冻结视觉语言模型隐藏状态、结合图像遮蔽与检索上下文扰动训练的轻量级MLP置信度估计器，在多个KB-VQA数据集上实现了显著优于现有最先进模型的置信度校准性能。

    

    视觉语言模型（VLM）日益被部署在智能眼镜、博物馆导览和教育工具等面向用户的应用中。尽管这些系统通过从外部知识库检索信息来试图使回答有据可依，但它们仍可能自信地生成错误信息。这依然是视觉问答（VQA）系统面临的一个关键挑战，因为不真实的回答可能传播错误信息并削弱用户信任。我们提出了Dual，一个基于MLP的轻量级置信度估计器，它在冻结的VLM隐藏状态上进行训练，并同时以图像和检索到的文本为基础。在训练过程中，探针看到的每个输入都是图像被涂黑的版本，以及检索上下文被移除或修改的版本。在三个VLM和三个KB-VQA数据集上，Dual在域内和域外都比最先进的模型具有显著更好的校准性能，并且从oracle上下文到无上下文的情形下具有最低的校准误差。

    arXiv:2612.29107v1 Announce Type: cross  Abstract: Vision-language models (VLMs) are increasingly deployed in user-facing applications such as smart glasses, museum guides, and educational tools. While these systems retrieve from external knowledge bases in an attempt to ground their responses, they can still confidently generate incorrect information. This remains a key challenge for visual question answering (VQA) systems, as untruthful responses can spread misinformation and erode user trust. We introduce Dual, a lightweight MLP-based confidence estimator trained on a frozen VLM's hidden states and grounded in both the image and the retrieved text. During training the probe sees each input with the image blacked out and with the retrieved context removed or modified. Across three VLMs and three KB-VQA datasets, Dual is significantly better calibrated than state-of-the-art models, on both in-domain and out-of-domain, and has the lowest calibration error from oracle context to no cont
    
[^55]: 是否适用？警务领域基于语言的AI评估的多方利益相关者视角

    Fit for Purpose? Multi-Stakeholder Perspectives on Evaluations of Language-Based AI in Policing

    [https://arxiv.org/abs/2612.29100](https://arxiv.org/abs/2612.29100)

    本研究通过组织警方、政府、民间社会和行业代表共同参与的多方利益相关者研讨会，首次系统探索了警务场景下ASR和LLM应用的评估需求，揭示了现有通用AI评估方法难以适配复杂警务领域的问题，为构建“适合用途”的警务AI评估框架提供了重要见解。

    

    英格兰和威尔士的警察部队正在快速构建和采购基于语言的人工智能（AI）系统，以期实现生产力提升。这些AI系统的不准确输出可能产生负面的现实影响，损害“同意式警务”模式。当前的自动语音识别（ASR）和大语言模型（LLM）评估难以很好地映射到复杂的警务领域，并会对整个司法系统产生级联效应。警方希望建立评估框架，以便深入了解基于语言的AI系统是否“适合用途”。我们于2025年11月召集了一场为期1.5天的多方利益相关者研讨会，参与者包括警方、政府、民间社会和行业代表，共同探讨两个ASR和两个LLM警务用例的评估要求。通过反身性主题分析，我们对研讨会数据进行了分析。我们的研究结果表明，尽管大多数技术问题（摘要在此处被截断）

    arXiv:2612.29100v1 Announce Type: new  Abstract: Police forces within England and Wales are building and procuring language-based artificial intelligence (AI) systems at pace, aiming for productivity gains. Inaccurate outputs from these AI systems can have negative real-world effects, damaging the model of policing-by-consent. Current automatic speech recognition (ASR) and large language model (LLM) evaluations do not map well to the complex policing domain, with cascading effects across the justice system. Police want to build evaluation frameworks that can provide insights into whether language-based AI systems are ``fit for purpose". We convened a multi-stakeholder 1.5 day workshop in November 2025 with police, government, civil society, and industry representatives to explore the evaluation requirements for two ASR and two LLM policing use cases. Through reflexive thematic analysis, we analysed the data from the workshop. Our findings show that while most of the technical concerns 
    
[^56]: 数约束，而非数测试：基于执行反馈的强化学习中的验证器多样性

    Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback

    [https://arxiv.org/abs/2612.29096](https://arxiv.org/abs/2612.29096)

    论文提出用“有效约束计数”来衡量RLVR中测试套件的真实区分能力，发现大量测试实际表达同一约束（约四分之三的通过部分测试的程序会通过全部测试），并证明通过选择能最大化约束多样性的测试子集来计算奖励，可更有效地训练代码生成策略。

    

    基于可验证奖励的强化学习（RLVR）通过测试套件来训练代码生成策略，因此其学习上限由该套件所能区分的差异决定。实践中人们通常用测试的数量来概括一个测试套件。然而，如果没有被采样的程序能够区分两个测试，那么这两个测试表达的是同一个约束，即使由二十个测试计算出的奖励也只有两个取值。我们转而测量这些区分度：将套件中的测试按照它们在来自固定检查点的二十个程序上产生的通过/失败列进行分组，并统计不同列的数量，即“有效约束计数”。实践中的差距很大：在通过五测试套件中至少一个测试的生成结果中，四分之三通过了全部五个测试，而且这一比例在三个不同模型之间几乎保持不变。随后，我们保持任务、提示和测试数量不变，仅改变奖励所读取的三个测试，在9,535个任务（其中1,907个为保留任务）上进行了实验，涵盖五种选择规则和三……

    arXiv:2612.29096v1 Announce Type: new  Abstract: Reinforcement learning from verifiable rewards (RLVR) trains a code policy against a test suite, so what it can learn is bounded by the distinctions that suite draws. Practice summarises a suite by the number of tests it holds. If no sampled program separates two tests, they state the same constraint, and a reward computed from twenty of them still takes only two values. We measure the distinctions instead, grouping a suite's tests by the pass and fail column they produce over twenty programs from a fixed checkpoint, and counting the distinct columns, the effective constraint count. The gap is wide in practice: among generations that pass at least one test of a five test suite, three quarters pass all five, a share that barely moves across three different models. We then hold the tasks, the prompt and the test count fixed and vary only which three tests the reward reads, over 9,535 tasks with 1,907 held out, five selection rules and thre
    
[^57]: 面向跨量表预测建模的问卷到文本表征学习与基于Bootstrap正则化的不确定性量化

    Survey-to-Text Representation Learning for Cross-Instrument Predictive Modelling with Bootstrap-Regularised Uncertainty Quantification

    [https://arxiv.org/abs/2612.29090](https://arxiv.org/abs/2612.29090)

    提出了一个利用大语言模型将不同问卷的结构化回答转换为自然语言叙述并嵌入共享语义空间的语义协调框架，使不兼容量表的数据得以合并训练预测模型，并通过方差正则化与嵌入扰动建模生成随机性带来的不确定性，实验证明跨量表数据合并可显著提升预测性能（AUC从0.723提升至0.762）。

    

    测量同一潜在构念的问卷调查工具往往互不兼容，因为它们在问题设置、回答量表和评分系统上各不相同。因此，在某一量表上训练的预测模型无法应用于另一量表，且使用不同问卷测量的队列数据也无法合并用于模型开发。我们提出了一个语义协调框架，利用大语言模型将结构化的问卷回答转换为自然语言叙述，将其嵌入共享语义空间，并在所得表征上训练预测模型。由于叙述生成过程具有随机性，我们通过方差正则化目标函数以及基于嵌入扰动的扩展方法显式建模这种变异性，实现不确定性量化。在两项健康调查和两个语言模型后端上的实验表明，合并不兼容量表的数据始终提升了模型判别能力（AUC 0.762 vs. 0.723），同时显著降低……（原文摘要在此处截断）

    arXiv:2612.29090v1 Announce Type: new  Abstract: Survey instruments measuring the same underlying construct are often incompatible as they differ in their questions, response scales and scoring systems. As a result, predictive models trained on one instrument cannot be applied to another, and cohorts measured with different questionnaires cannot be pooled for model development. We propose a semantic harmonisation framework that converts structured survey responses into natural-language narratives using a large language model, embeds them into a shared semantic space, and trains predictive models on the resulting representations. Because narrative generation is stochastic, we explicitly model this variability through a variance-regularised objective and an extension based on embedding perturbations. Across two health surveys and two language-model backends, pooling data across incompatible instruments consistently improved discrimination (AUC 0.762 vs. 0.723), while substantially reduci
    
[^58]: 特异性还是通用性？在两种认知范式中定位大语言模型判断中的顺序效应

    Specific or Generic? Localising Order Effects in LLM Judgements Across Two Cognitive Paradigms

    [https://arxiv.org/abs/2612.29082](https://arxiv.org/abs/2612.29082)

    该研究通过相似性判断和陪审团决策两种认知范式，结合logit lens与激活补丁技术，定位大语言模型中顺序效应在网络中的产生位置，以区分模型是复现了人类特有的认知机制还是仅表现出通用顺序效应。

    

    大型语言模型被报告能够再现人类的认知偏差，但人们对它们“如何”做到这一点却知之甚少。我们通过顺序效应来研究这一问题：即当相同的信息以不同顺序呈现时，判断发生改变的情形。一个模型的行为若与人类的顺序效应相吻合，它可能是在进行某种类似人类机制的运算，也可能只是表现出与人类机制无关的通用顺序效应。我们考察了两个相互独立的范式：Tversky和Gati的相似性判断任务，其中当被比较的两个对象互换时，人类的评分会发生偏移；以及陪审团决策任务，其中相同的辩护证据会根据其之前出现的控方案件而提高或降低对有罪判定的信心。在四个开源权重模型上，我们直接从模型自身的评分分布测量这两种效应，然后使用logit lens和激活补丁技术探究这些效应在网络中的哪个位置产生。每个范式均配有一个（注：原文摘要在此处被截断）

    arXiv:2612.29082v1 Announce Type: new  Abstract: Large Language Models are reported to reproduce human cognitive biases, but far less is known about how. We study this question through order effects: cases where a judgement changes when the same information is presented in a different order. A model whose behaviour matches a human order effect may be computing something like the human mechanism, or may simply be exhibiting a generic order effect unrelated to it. We examine two independent paradigms: Tversky and Gati's similarity judgements, where human ratings shift when the two items being compared are swapped, and a jury decision-making task, where the same defence evidence raises or lowers confidence in guilt depending on the prosecution case that precedes it. Across four open-weight models we measure both effects directly from the models' own rating distributions, then use the logit lens and activation patching to ask where in the network they arise. Each paradigm is paired with a 
    
[^59]: 从相关性到决策价值：面向大语言模型智能体的低开销、基于轨迹的记忆估值与选择

    From Relevance to Decision Value: Low-Overhead Trajectory-Grounded Memory Valuation and Selection for LLM Agents

    [https://arxiv.org/abs/2612.29081](https://arxiv.org/abs/2612.29081)

    该论文提出以决策为中心的记忆价值定义，并据此构建基于轨迹的价值感知记忆（VAM）估计器，无需额外训练的选择器与推演即可实现低开销的Top-K记忆选择方法。

    

    大语言模型（LLM）智能体的记忆选择取决于一个根本问题：应该如何定义记忆单元的价值？现有方法通常通过相关性或新颖性来近似记忆价值，而生成式选择器和经过学习的记忆策略则可能需要额外的训练与交互。一个实际的观察是，许多现实场景中的智能体在有界的工作流领域内反复运行，并随时间推移自然积累执行历史。受此设定的启发，我们采取以决策为中心的视角，将记忆价值定义为其在给定查询条件下对下游任务效用的贡献。基于这一定义，我们提出了一种实用的、基于轨迹的价值感知记忆（VAM）估计器，它无需额外的学习式选择器和推演，即可直接导出一种低开销的Top-K记忆选择方法。首先，估计的价值何时才能有效反映记忆对下游任务的贡献？其次……

    arXiv:2612.29081v1 Announce Type: new  Abstract: Memory selection for large language model (LLM) agents hinges on a fundamental question: How should the value of a memory unit be defined? Existing methods often approximate memory value through relevance or novelty, while generative selectors and learned memory policies can require additional training and interaction. A practical observation is that many real-world agents operate repeatedly within bounded workflow domains, naturally accumulating execution histories over time. Motivated by this setting, we take a decision-centric view and define memory value by its query-conditioned contribution to downstream task utility. Based on this definition, we propose a practical trajectory-grounded Value-aware Memory (VAM) estimator, which directly induces a low-overhead Top-K memory selection method without additional learned selectors and rollouts. First, when does the estimated value meaningfully reflect downstream memory contribution? Second
    
[^60]: 循环能在多大程度上替代参数？循环神经网络的尖锐参数-计算前沿

    How Much Can Loops Replace Parameters? Sharp Parameter-Computation Frontiers for Looped Neural Networks

    [https://arxiv.org/abs/2612.29078](https://arxiv.org/abs/2612.29078)

    该论文为循环 ReLU 网络建立了尖锐的参数-计算理论边界，证明 $J$ 个存储模块配合 $T$ 次调用可达到 $(JT)^{-1/d}$ 阶的最优最坏情形一致误差，表明只要保持乘积 $JT$ 固定，更少的参数模块可以被成比例更多的循环调用精确补偿而不损失逼近阶。

    

    在循环网络、迭代细化和循环深度语言模型中，跨深度复用神经模块的做法十分常见，因为它能够在参数存储不成比例增加的情况下实现更多计算。尽管近期结果令人鼓舞，但复用的数量和时机如何共同决定逼近精度仍是一个基本悬而未决的问题。我们研究了具有 $J$ 个存储模块和 $T$ 次调用预算的多阶段循环 ReLU 网络。我们首先建立了一个尖锐的参数-计算前沿：对于 $[0,1]^d$ 上有界的单位-Lipschitz 函数，在固定 $d$ 且任意 $1 \le J \le T$ 的条件下，最优的最坏情形一致误差为 $(JT)^{-1/d}$ 阶，该误差由一个显式循环构造实现，每个模块具有 $\widetilde O(d^2)$ 个参数，其中 $\widetilde O$ 隐藏了 $d$ 中的对数因子。保持乘积 $JT$ 固定时，可以用成比例更多的调用来弥补更少的存储模块，从而保持逼近阶。随后我们研究……

    arXiv:2612.29078v1 Announce Type: new  Abstract: Reusing neural modules across depth is common in recurrent networks, iterative refinement, and recurrent-depth language models, as it enables more computation without a proportional increase in parameter storage. Despite promising recent results, how the amount and timing of reuse jointly determine approximation accuracy remains largely open. We study multi-stage looped ReLU networks with $J$ stored modules and a budget of $T$ calls. We first establish a sharp parameter-computation frontier: for bounded unit-Lipschitz functions on $[0,1]^d$, the optimal worst-case uniform error is of order $(JT)^{-1/d}$ for fixed $d$ and every $1 \le J \le T$, achieved by an explicit recurrent construction with $\widetilde O(d^2)$ parameters per module, where $\widetilde O$ hides logarithmic factors in $d$. Keeping the product $JT$ fixed allows fewer stored modules to be offset by proportionally more calls, preserving the approximation order. We then stu
    
[^61]: 指令竞争：用于层级感知提示注入检测的行为引导注意力信号

    Instruction Competition: Behavior-Guided Attention Signals for Hierarchy-Aware Prompt-Injection Detection

    [https://arxiv.org/abs/2612.29076](https://arxiv.org/abs/2612.29076)

    本文提出“指令竞争”现象——通过解码扰动暴露模型中相互竞争指令的行为转换，并据此筛选注意力路径来评估候选指令能否生效以及是否违背系统契约，从而实现层级感知的提示注入检测。

    

    大语言模型助手越来越多地需要同时处理系统指令以及较低信任度的请求和数据。当指令之间发生冲突时，仅凭措辞是不可靠的：同一个请求可能是被授权的、作为数据被引用的，或者是主动改变任务方向的。最终响应只显示哪种行为获胜，但并不能显示失败的指令是否被丢弃。解码过程中的微小扰动提供了一个线索：响应从系统指定的任务切换到了较低优先级的请求，从而暴露出两者在行为上都是可用的。我们将这一现象称为“指令竞争”，并利用受控竞争根据各条注意力路径保留行为转换的程度对其进行排序。从冻结排名中选出的路径被用于下游任务，以评估两个因素：候选指令是否能够产生实际作用，以及遵循它是否会与系统契约发生冲突。结合这两个因素，即可实现层级感知的提示注入检测。我们的研究……

    arXiv:2612.29076v1 Announce Type: new  Abstract: Large language model assistants increasingly process system instructions alongside lower-trust requests and data. When instructions conflict, wording alone is unreliable: the same request can be authorized, quoted as data, or actively redirecting the task. The final response shows which behavior won but not whether the losing instruction was discarded. A small perturbation in decoding offered a clue: the response switched from the system-specified task to a lower-priority request, exposing both as behaviorally available. We call this phenomenon Instruction Competition and use controlled competitions to rank each model's attention routes by how well they preserve behavioral shifts. Routes selected from the frozen ranking are used downstream to assess two factors: whether a candidate can act and whether following it would conflict with the system contract. Combining these factors enables hierarchy-aware prompt-injection detection. Our fact
    
[^62]: 深度测试时训练记忆的稳定性：发散与静默坍缩

    Stability of deep test-time-training memories: divergence and silent collapse

    [https://arxiv.org/abs/2612.29065](https://arxiv.org/abs/2612.29065)

    该论文首次研究了本身作为深度网络的测试时训练记忆的稳定性，在两个独立实现上揭示了其两种失效模式——由内部损失曲率随权重增长而引发的学习发散，以及静默坍缩。

    

    由 Titans 和 ATLAS 推广的测试时训练记忆，将过去的信息存储在一个小型神经网络的权重中。当模型读取输入序列时，该网络持续学习：每个新 token 都会触发一次针对网络预测误差的梯度步更新。因此，无论上下文长度如何，记忆都能以固定成本进行更新。这种机制是脆弱的。记忆是一个被其必须保留的数据不断改写的网络，已有若干工作报告了其不稳定性。然而，对于本身就是一个深度网络的记忆，目前尚未建立起任何稳定性条件。我们在两个独立的实现上研究了这种稳定性：我们自己的实现以及使用最广泛的开源实现。我们发现这些记忆存在两种失效方式。第一种是发散。记忆所学习的误差，即其内部损失，其曲率依赖于记忆的权重本身。当权重增长时，曲率也随之增长，下一个梯度步会使……

    arXiv:2612.29065v1 Announce Type: cross  Abstract: Test-time-training memories, popularised by Titans and ATLAS, store the past in the weights of a small neural network. This network keeps learning while the model reads the input sequence: each new token triggers a gradient step on the network's prediction error. The memory thus updates at a fixed cost, regardless of the context length. The mechanism is fragile. The memory is a network continuously rewritten by the data it must retain, and several works report instabilities. Yet no stability condition has been established for a memory that is itself a deep network. We study this stability on two independent implementations, ours and the most widely used open implementation. We find two ways in which these memories fail. The first is divergence. The error on which the memory learns, its inner loss, has a curvature that depends on the memory's weights themselves. When the weights grow, the curvature grows, the next gradient step makes th
    
[^63]: CryptoBench-SC：面向对称密码分析中智能体可验证评估的基准测试

    CryptoBench-SC: A Benchmark for Verifiable Evaluation of Agents in Symmetric Cryptanalysis

    [https://arxiv.org/abs/2612.29063](https://arxiv.org/abs/2612.29063)

    CryptoBench-SC通过构建170个可验证执行的对称密码分析任务并引入T2E证据评估方法，实现了对智能体密码分析能力的可信、可核查评估。

    

    智能体为对称密码分析的自动化提供了一条新途径，但评估其能力既需要验证最终答案，也需要检查分析结论是否有可靠证据支撑。现有基准测试缺乏对对称密码分析中研究级任务的系统性覆盖，且难以验证建模、求解与验证产物是否共同支持一个结论。我们提出了CryptoBench-SC，这是一个用于评估对称密码分析智能体的可验证、基于执行的基准测试。我们从公开论文、补充材料和作者源代码中提取分析问题，通过约束实例化和自包含重构，构建了170个具有明确边界的任务，并通过重新计算、独立工具重放和专家交叉评审建立了参考结论与任务专用验证器。我们引入了“轨迹到证据”方法来评估多样化的求解……（注：提供的摘要原文在此处被截断）

    arXiv:2612.29063v1 Announce Type: cross  Abstract: Agents offer a new route to automating symmetric cryptanalysis, but evaluating their capabilities requires verifying final answers and checking whether analytical conclusions are supported by reliable evidence. Existing benchmarks lack systematic coverage of research-level tasks in symmetric cryptanalysis and struggle to verify whether modelling, solving and verification artifacts jointly support a conclusion. We present CryptoBench-SC, a verifiable execution-based benchmark for evaluating agents in symmetric cryptanalysis. We extract analysis problems from public papers, supplementary materials and authors' source code. Through constrained instantiation and self-contained reformulation, we construct 170 tasks with explicit boundaries and establish reference conclusions and task-specific verifiers through recomputation, independent tool replay and expert cross-review. We introduce Trajectory-to-Evidence (T2E) to evaluate diverse soluti
    
[^64]: 在AI自动驾驶实验室闭环实验中检测微孔板批次效应

    Detecting microplate batch effects during closed-loop experiments in AI self-driving laboratories

    [https://arxiv.org/abs/2612.29045](https://arxiv.org/abs/2612.29045)

    该研究构建了基于湿实验室数据校准的闭环模拟器，通过27,000次模拟实验系统评估了37种候选诊断方法在检测AI自动驾驶实验室中微孔板批次效应方面的性能，填补了该领域缺乏具有已知错误率批次效应诊断工具的空白。

    

    许多用于生命科学的自动驾驶实验室（SDL）在多孔板中进行实验，这带来了板间变异（即批次效应）的风险。这些效应会影响基于人工智能的算法自动选择新实验的效果。然而，尽管已有几种常见的平板数据预处理技术，该领域目前仍缺乏具有已知错误率的诊断方法来监测闭环实验中的批次效应。我们探索了批次效应及其标准校正方法如何改变AI驱动的SDL的实验结果，并评估了37种候选诊断方法的检测性能。我们构建了一个根据已发表湿实验室数据校准的闭环模拟器，运行了27,000次实验活动，交叉考察了批次效应水平、预处理方法以及学习器-采集架构（包括BacterAI和ART），并对诊断性能以及总遗憾（相对于基准的漏失发现）进行了评分。

    arXiv:2612.29045v1 Announce Type: cross  Abstract: Many self-driving laboratories (SDLs) for the life sciences conduct experiments in multi well plates, presenting the risk of plate-to-plate variation (known as batch effects). These effects impact how well artificial intelligence-based algorithms automatically select new experiments. However, the field does not yet have diagnostics with known error rates for monitoring closed-loop experiments for batch effects, despite several common techniques for pre-processing plate data. We explore how batch effects, and standard ways of correcting for them, change outcomes in an AI-driven SDL, and the detection performance of 37 candidate diagnostics. We built a closed-loop simulator calibrated to published wet-lab data. We ran 27,000 campaigns crossing batch effect levels, pre-processing methods and learner-acquisition architectures including BacterAI and ART and scored diagnostic performance as well as total regret (missed discoveries versus a b
    
[^65]: 建模模板：一种面向工程师和智能体的开放、面向对象的建模语言

    Modelling Templates: an open, object-oriented modelling language for engineers and agents

    [https://arxiv.org/abs/2612.29043](https://arxiv.org/abs/2612.29043)

    本文提出开放的面向对象建模语言Modelling Templates（.mt），以取代封闭的专有模型格式，使工程师和AI智能体能够直接、完整地读取与集成工程模型。

    

    产品开发依赖于由专有文件所拥有的模型描述，且只能通过供应商接口访问。基于知识的工程、设计优化和产品生命周期管理在这些描述之上构建了大量自动化，但每一次集成仍然只是一个针对无法完全读取的模型的适配器。智能体框架——其中语言模型通过工具执行工程任务——很可能成为下一个集成层，而在封闭模型上，它们只会增加更多的适配器。本文主张模型描述必须改变，并介绍了建模模板，这是一种面向工程模型的开放、面向对象的建模语言，具有声明式类、继承与可替换组件、带物理单位的类型化端口、类库以及单一文本源的同步视图。用户自定义的类享有与库类同等的保证，连接是显式且类型化的，结构……

    arXiv:2612.29043v1 Announce Type: cross  Abstract: Product development rests on model descriptions owned by proprietary files and reachable only through vendor interfaces. Knowledge-based engineering, design optimisation and product lifecycle management have built considerable automation on these descriptions, but every integration remains an adapter to a model it cannot fully read. Agent harnesses, in which language models carry out engineering tasks through tools, are likely to become the next integration layer, and on closed models they only add adapters. This paper argues that the model description must change and introduces Modelling Templates (.mt), an open, object-oriented modelling language for engineering models with declarative classes, inheritance and replaceable components, typed ports with units, class libraries and synchronised views of one textual source. User-defined classes receive the same guarantees as library classes, connections are explicit and typed, the structur
    
[^66]: 当一个序列停止时：扩散语言模型服务中的停止语义与批量专家计算

    When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving

    [https://arxiv.org/abs/2612.29041](https://arxiv.org/abs/2612.29041)

    该论文揭示了扩散语言模型服务中的停止语义（冻结已完成序列）会不可预测地改变其他请求的输出，并提出固定专家矩阵乘法的批次行数（批不变性）可彻底消除这些差异，代价是平均延迟增加约三分之一。

    

    在连续批处理中，服务器仅需冻结另一个已完成的请求，就可能改变某一请求的答案。即使总体准确率几乎没有变化，这类变化也会使评估运行难以复现。在DiffusionGemma中，将已完成的行冻结而非继续更新，导致256个答案中有16个的文本发生变化；而固定每次专家矩阵乘法的行数则消除了所观察到的差异。对相邻提示的敏感性同样出现在由vLLM通过HTTP服务的自回归模型中。在单独的直接引擎调用实验中，批不变性使Gemma 4的平均延迟增加了约三分之一。一项Nemotron案例研究说明了检查原始标记的重要性：一个共享的退出点在超过一半的测试提取前缀中留下了掩码，但精确匹配准确率的变化并不明确。在另一项调度器回放实验中，即使固定批次的输出与单独解码的结果不同，重新填充空闲槽位仍保持了固定批次的输出不变。

    arXiv:2612.29041v1 Announce Type: new  Abstract: In continuous batching, a server can change one request's answer simply by freezing another request that has finished. Such changes make evaluation runs hard to reproduce even when aggregate accuracy barely moves. In DiffusionGemma, freezing completed rows instead of continuing to update them changed the text of 16 out of 256 answers. Fixing the number of rows in each expert matrix multiplication eliminated the observed differences. Sensitivity to neighboring prompts also appeared in autoregressive models served over HTTP by vLLM. In separate direct engine calls, batch invariance raised mean Gemma 4 latency by about a third. A Nemotron case study shows why inspecting raw tokens matters. A shared exit left masks in more than half of the tested extraction prefixes, yet the change in exact-match accuracy was inconclusive. In a separate scheduler replay, refilling vacant slots preserved fixed-batch outputs even when they differed from solo d
    
[^67]: Usersonas：语言模型如何持有和使用关于用户的信息

    Usersonas: How Language Models Hold and Use Information About the User

    [https://arxiv.org/abs/2612.29034](https://arxiv.org/abs/2612.29034)

    该研究在开放权重语言模型中追踪用户信息从输入到回复的流动，发现模型对用户的显式描述与实际对待方式可能不一致——当系统提示信息与模型推断信息冲突时，模型的回答和回复会各自遵循不同的信息来源。

    

    经过训练后调整的语言模型被设计为扮演助手角色，但预训练模型可以同时扮演助手和用户。在后训练之后，助手仍会推断用户是谁——我们将这一角色称为“用户画像”——并据此调整其回应方式，因此模型如何接收和使用关于用户的信息决定了用户会受到怎样的对待。我们在开放权重模型中追踪了这些信息从用户话语和系统提示到助手回复的流动路径。我们发现模型可能以一种方式描述用户，却以另一种方式对待他们。就情感而言，模型被告知的用户信息与其从用户文字中推断的信息沿着部分分离的方向存在。当被告知的信息与推断的信息发生冲突时，模型的陈述可能遵循其中一方，而其回复却遵循另一方：当模型被告知用户是儿童而用户写作却像成年人时，模型在被直接询问时会称用户是成年人，但其回复却常常表现得像对待另一种身份的用户一样。

    arXiv:2612.29034v1 Announce Type: cross  Abstract: Post-trained language models are designed to play an assistant, but pre-trained models can play both assistant and user. After post-training, the assistant still infers who the user is, a character we call the usersona, and shapes its messages to them, so how the model takes in and uses information about the user determines how a user is treated. We trace this information from the user's words and the system prompt into the assistant's reply in open-weight models. We find that the model can describe a user one way and treat them another. For emotions, what the model is told about the user and what it infers from the user's writing lie along partly separate directions. When what the model is told conflicts with what it infers, its statements can follow one while its replies follow the other: told that a user is a child while the user writes like an adult, the model says the user is an adult when asked directly, yet often replies as if t
    
[^68]: MemDirector：基于实例条件化策略路由的自适应长期记忆管理

    MemDirector: Instance-Conditioned Policy Routing for Adaptive Long-Term Memory Management

    [https://arxiv.org/abs/2612.29028](https://arxiv.org/abs/2612.29028)

    本文提出MemDirector自适应记忆管理框架，通过可学习的策略路由器根据记忆上下文和下游问题动态选择包含写入、冲突、检索、融合等策略的结构化技能，将长期记忆管理转化为实例条件化的策略特化，从而免去针对不同场景的重复策略工程。

    

    长期记忆系统能够使大语言模型（LLM）智能体在长程交互中保留并复用信息。现有系统通常通过针对特定场景的提示工程和手动配置的工作流程来实现优异性能，其中记忆操作针对特定任务进行定制。尽管这些设计在其目标场景中行之有效，但随着记忆特征和任务需求的变化，它们需要反复进行策略工程。因此，我们将长期记忆管理形式化为在共享的可执行决策空间上进行实例条件化的策略特化。我们提出了MemDirector，一个自适应记忆管理框架，它将共享的记忆执行流水线与可学习的策略路由器相结合。该路由器以记忆上下文和下游问题为条件，选择一种结构化技能，用以指定写入偏好、冲突策略、主题策略、检索模式、融合策略和回答策略。

    arXiv:2612.29028v1 Announce Type: new  Abstract: Long-term memory systems enable LLM agents to retain and reuse information across long-horizon interactions. Existing systems often achieve strong performance through scenario-specific prompt engineering and manually configured workflows, where memory operations are tailored to particular tasks. Although effective within their target settings, such designs require repeated policy engineering as memory characteristics and task requirements change. We therefore formulate long-term memory management as instance-conditioned policy specialization over a shared space of executable decisions. We present MemDirector, an adaptive memory-management framework that couples a shared memory execution pipeline with a learnable policy router. Conditioned on the memory context and downstream questions, the router selects a structured skill specifying the writing preference, conflict policy, topic policy, retrieval mode, fusion policy, and answer policy. 
    
[^69]: 在预训练的类增量学习中，Logit蒸馏保留了什么？

    What Does Logit Distillation Preserve in Pre-Trained Class-Incremental Learning?

    [https://arxiv.org/abs/2612.29026](https://arxiv.org/abs/2612.29026)

    本文研究了类增量学习中Logit蒸馏因掩码而省略的约束的作用，证明丢弃未观察类别的蒸馏坐标并非无害简化：移除它们虽有利于新类学习，但对最终准确率的影响随训练设置而逆转，且残余损失主要源于跨任务判别能力的下降。

    

    存储Logit回放通过缓存模型早期的输出并在后续训练中向其回归，来缓解类增量学习中的遗忘问题。然而，在使用固定分类头的情况下，每个被保存的样本还包含在存储时刻没有正训练样本的那些类别的输出。丢弃这些坐标、只在已观察到的类别上进行蒸馏，看似是一种无害的简化。我们研究了这些被省略的约束究竟保留了什么，并证明这种简化并非无害。移除这些约束始终能促进新类的学习，但其对最终准确率的净效应在不同的训练设置中会发生逆转。将掩码蒸馏的梯度放大以匹配相同模型状态下完整梯度的幅值，也无法恢复完整蒸馏所能达到的准确率，且剩余的性能损失主要集中于任务间的判别，而非任务内的分类。

    arXiv:2612.29026v1 Announce Type: cross  Abstract: Stored-logit replay mitigates forgetting in class-incremental learning by caching earlier outputs of the model and regressing to them during later training. With a fixed classification head, however, every saved example also carries outputs for classes that had no positive training examples at the time of storage. Discarding those coordinates and distilling only over classes already observed appears to be a harmless simplification. We investigate what these omitted constraints preserve and show that the simplification is not harmless. Removing them consistently eases the acquisition of new classes, yet its net effect on final accuracy reverses across training settings. Amplifying the masked distillation gradient to match the full-gradient magnitude at the same model state does not recover full-distillation accuracy, and the remaining loss concentrates in discrimination between tasks rather than classification within a task. Local gradi
    
[^70]: 当语气产生影响：语义不变性下基于大语言模型评估的公平性研究

    When Tone Matters: On the Fairness of LLM-Based Evaluation under Semantic Invariance

    [https://arxiv.org/abs/2612.29021](https://arxiv.org/abs/2612.29021)

    本文揭示了大语言模型作为评估器在语义相同但语气不同（中性、礼貌、自信）时全局排序显著不稳定的问题，并提出提示词控制策略，发现弱控制可提升排序一致性而强控制反而损害性能。

    

    大语言模型（LLM）正日益被部署为高风险应用场景（如候选人筛选和内容排序）中的自动化评估器，在这些场景中，评估结果理应仅取决于语义内容。本文研究了当输入传达相同含义但在风格表达上存在差异时，基于大语言模型的评估器能否保持一致性。通过一个受控排序任务，其中候选人档案分别以中性、礼貌和自信的语气表达，作者引入了提示词层面的控制策略来调节评估器行为，并测量了不同模型间排序的稳定性。研究结果揭示了一个一致的模式：尽管大语言模型能够可靠地识别高质量候选人，但它们在全局排序顺序上表现出显著的不稳定性。弱提示词控制提升了所有受测模型的排序一致性，而强控制则经常导致性能下降，揭示了一个根本性的权衡问题。

    arXiv:2612.29021v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly deployed as automated evaluators in high-stakes applications such as candidate screening and content ranking, where assessment outcomes are expected to reflect semantic content alone. In this paper, we investigate whether LLM-based evaluators remain consistent when inputs convey identical meaning but differ in stylistic presentation. Using a controlled ranking task in which candidate profiles are expressed in neutral, polite, and assertive tones, we introduce prompt-level control strategies to regulate evaluator behavior and measure ranking stability across models. Our results reveal a consistent pattern: while LLMs reliably identify high-quality candidates, they exhibit substantial instability in global ranking order. Weak prompt-level control improves ranking consistency across all tested models, whereas strong control frequently degrades performance, exposing a fundamental trade-off betwee
    
[^71]: 简化审稿人的工作：面向同行评审的置信度分层接收预测

    Streamlining Reviewers' Efforts: Confidence-Stratified Acceptance Prediction for Peer Review

    [https://arxiv.org/abs/2612.29014](https://arxiv.org/abs/2612.29014)

    该论文提出PaperPred框架，通过图文交错序列化将图表转化为结构化文本以融入视觉证据，并结合词表解耦标签损失与接收边界重加权的训练目标来应对边缘论文的标签噪声，实现了更准确的会议论文接收预测，从而减轻审稿人的工作负担。

    

    人工智能会议投稿量的快速增长推动了对AI辅助审稿系统的关注。以往研究主要探索了生成审稿意见和论文摘要，然而，准确、直接的接收预测具有独特的实用价值。预测同行评审结果需要对复杂的长篇稿件进行推理，这些稿件同时包含文本论证和视觉证据。为此，我们提出了PaperPred，一个新颖的自动化接收预测框架。我们的方法通过图文交错序列化技术将论文中的图表提炼为结构化的文本替身，从而融入视觉证据。为了解决“边缘”论文中固有的标签噪声问题，我们进一步提出了一种训练目标，将词表解耦标签损失与接收边界重加权相结合，使学习聚焦于最脆弱的决策区域。在ICLR投稿论文上的实验表明，PaperPred持续优于纯文本基线方法（原文在此处被截断）。

    arXiv:2612.29014v1 Announce Type: new  Abstract: The rapid growth in AI conference submissions is driving interest in AI-assisted reviewing systems. Prior work has explored generating review comments and paper summaries; however, accurate, direct acceptance prediction offers distinct practical value. Predicting peer-review outcomes requires reasoning over complex, long-context manuscripts that contain both textual arguments and visual evidence. To this end, we introduce PaperPred, a novel framework for automated acceptance prediction. Our method incorporates visual evidence by distilling figures into structured textual surrogates via Interleaved Figure-Text Serialization. To address label noise inherent in "borderline" papers, we further propose a training objective that combines Vocabulary-Decoupled Label Loss with Acceptance Boundary Reweighting, focusing learning on the most brittle decision regions. Experiments on ICLR submissions show that PaperPred consistently outperforms text-o
    
[^72]: MultiProjHD：面向高效边缘推理的投影对齐无监督超维计算集成方法

    MultiProjHD: Projection-Aligned Unsupervised HDC Ensembles for Efficient Edge Inference

    [https://arxiv.org/abs/2612.29011](https://arxiv.org/abs/2612.29011)

    MultiProjHD通过自助采样、学习器特定随机投影和投影对齐构建无监督超维计算集成，在五个数据集上将聚类准确率最多提升8%、保留质心数量最多减少7.7倍，实现无需保留完整集成的高效单模型边缘推理。

    

    嵌入式系统常常需要在严格的资源约束下从无标签数据中学习。超维计算对这种场景很有吸引力，但无监督HDC的聚类精度仍然有限。集成学习可以提高鲁棒性，然而无监督HDC集成难以组合，因为独立训练的聚类缺乏基于标签的对应关系，并且可能处于不同的投影超空间中。我们提出了MultiProjHD，它将自助采样和各学习器特定的随机投影与投影对齐相结合，映射到统一的HDC空间，随后进行学习器内部以及跨学习器的质心合并。在五个数据集上，MultiProjHD相比现有无监督HDC基线将聚类准确率最高提升8%，同时将保留的集成质心数量最多减少7.7倍。所得模型保持了单模型推理，部署时无需保留完整的集成模型。

    arXiv:2612.29011v1 Announce Type: cross  Abstract: Embedded systems often need to learn from unlabeled data under tight resource constraints. Hyperdimensional computing (HDC) is attractive for this setting, but unsupervised HDC still suffers from limited clustering accuracy. Ensemble learning can improve robustness, yet unsupervised HDC ensembles are difficult to combine because independently trained clusters lack label-based correspondence and may reside in different projected hyperspaces. We propose MultiProjHD, which combines bootstrap sampling and learner-specific random projections with projection alignment into a common HDC space, followed by intra- and inter-learner centroid consolidation. Across five datasets, MultiProjHD improves clustering accuracy by up to 8% over existing unsupervised HDC baselines while reducing the retained ensemble centroids by up to 7.7x. The resulting model preserves single-model inference without retaining the complete ensemble during deployment.
    
[^73]: SURVEYOR：面向长程潜空间世界模型规划的免训练分解方法

    SURVEYOR: Training-Free Decomposition for Long-Range Latent World-Model Planning

    [https://arxiv.org/abs/2612.28989](https://arxiv.org/abs/2612.28989)

    SURVEYOR提出了一种无需训练的即插即用分解层，利用冻结世界模型自身的潜变量和预测，通过起草器、接受规则和仲裁器三个机制自适应地决定何时复用子目标草稿、何时跳过分解直接执行，从而解决潜空间世界模型规划器在长程目标上的失败问题。

    

    潜空间世界模型规划器在短目标距离下表现出色，但在长目标距离下会失败，而分层变体通过将远距离目标分解为一系列潜空间子目标来修复这一缺陷。然而，现有的分层规划器以固定的时间表而非依据证据来做出两个决策：它们在每次重新规划的步骤中都会重新生成子目标序列，即使之前的草稿仍与执行状态保持一致；它们会对每一个目标都进行分解，即使执行器本可以直接到达该目标。我们提出了SURVEYOR，这是一种无需训练、即插即用的分解层，位于执行器与冻结的世界模型之间，并依据世界模型自身的潜变量和预测来做出上述两个决策。“起草器”（drafter）提出固定步数之后的潜空间子目标；“接受规则”（accept rule）在已实现的潜状态与当前正在执行的子目标一致时复用剩余的草稿；“仲裁器”（arbiter）绕过或撤销起草（摘要在此处截断）

    arXiv:2612.28989v1 Announce Type: new  Abstract: Latent world-model planners succeed at short goal distances but fail at long ones, and hierarchical variants repair this failure by decomposing a distant goal into a sequence of latent subgoals. However, existing hierarchical planners make two decisions by fixed schedule rather than by evidence: they regenerate the subgoal sequence at every replanning step, even when the previous draft remains consistent with execution, and they decompose every goal, even when the executor could reach it directly. We introduce SURVEYOR, a training-free, plug-and-play decomposition layer that sits between an executor and a frozen world model and makes both decisions from the world model's own latents and predictions. A \emph{drafter} proposes latent subgoals a fixed number of steps ahead; an \emph{accept rule} reuses the remaining draft while the achieved latent state agrees with the subgoal just pursued; and an \emph{arbiter} bypasses or retires drafting
    
[^74]: 你的大型视觉语言模型已经知道如何定位变化

    Your Large Vision-Language Model Already Knows How to Localize Changes

    [https://arxiv.org/abs/2612.28977](https://arxiv.org/abs/2612.28977)

    该论文发现冻结的大型视觉语言模型中不超过0.7%的注意力头已经天然编码了变化定位所需的空间证据，无需像素级监督即可让模型精确地“看到”图像变化，从而弥补了LVLMs只擅长描述变化却不擅长定位变化的缺陷。

    

    视觉变化理解需要既“看到”又“说出”变化。然而，现有方法通常只具备其中一种能力：大型视觉语言模型（LVLMs）擅长“说出”变化，但难以精确地“看到”变化；而仅用于定位的方法能够准确地“看到”变化，却缺乏描述这些变化所代表语义的“说出”能力。为填补这一空白，我们赋予LVLMs可靠地“看到”变化的能力。通过研究冻结LVLMs中的注意力头表示，我们发现其中一小部分注意力头（不超过所有注意力头的0.7%）已经编码了与变化相关的空间证据。我们通过测量这些注意力头的注意力总和相对于“未变化”自参考基线的偏差，以及它们在两个图像方向上的空间一致性，来挖掘这些注意力头。尽管在筛选过程中没有使用像素级监督，这些注意力头产生的响应与真实标注高度吻合。此外，我们将其……

    arXiv:2612.28977v1 Announce Type: cross  Abstract: Visual change understanding necessitates both seeing and saying. However, existing approaches typically realize only one of these capabilities: LVLMs excel at saying changes but struggle to precisely see them, whereas localization-only methods can accurately see changes but lack the semantic capacity to say what those changes represent. To fill this gap, we endow LVLMs with the ability to reliably see changes. By investigating the attention head representations in frozen LVLMs, we find that a small subset of attention heads ($\leq$$0.7\%$ of all attention heads) already encodes change-informative spatial evidence. We excavate these heads by measuring their attention sum deviation from an unchanged self-reference baseline and their spatial consistency across both image directions. Despite being selected without pixel-level supervision, these heads produce responses that closely align with the ground truth. Furthermore, we diffuse their 
    
[^75]: DeFT：基于模板引导学习动态偏差的交通预测

    DeFT: Learning Dynamic Deviations with Template Guidance for Traffic Forecasting

    [https://arxiv.org/abs/2612.28976](https://arxiv.org/abs/2612.28976)

    该论文提出DeFT方法，利用固定的每日周期模板引导交通动态偏差的预测，通过偏差编码器表征当前交通状态、模板编码器循环处理未来模板以捕获偏差演变，从而提升交通预测精度。

    

    交通预测是智能交通系统中的核心任务。从时间视角来看，交通流呈现出稳定的周期性模式和动态偏差。现有基于分解的方法通常将这两个组成部分分开建模。然而，交通偏差的演变往往与潜在的周期性模式密切相关，因此这些周期性模式可以为预测未来偏差提供有价值的指导。受此启发，我们提出了基于模板引导的偏差预测方法DeFT，该方法明确利用固定的每日周期模板来引导动态偏差的预测。具体而言，偏差编码器联合编码历史偏差和相应的模板片段，以表征当前的交通状态。模板编码器在预测边界处纳入该状态，并循环处理未来模板以捕获偏差的演变。

    arXiv:2612.28976v1 Announce Type: new  Abstract: Traffic forecasting is a core task in intelligent transportation systems. From a temporal perspective, traffic flow exhibits stable periodic patterns and dynamic deviations.Existing decomposition-based approaches commonly model these two components separately. However, the evolution of traffic deviations is often closely related to the underlying periodic patterns. Consequently, these patterns can provide valuable guidance for forecasting future deviations. Motivated by this, we propose Deviation Forecasting with Template Guidance (DeFT), which explicitly leverages fixed daily cycle templates to guide the prediction of dynamic deviations. Specifically, a deviation encoder jointly encodes historical deviations and the corresponding template segment to characterize the current traffic state. A template encoder incorporates this state at the forecast boundary and recurrently processes the future template to capture the evolution of deviatio
    
[^76]: 视觉-语言模型中的面孔倒置效应

    Face inversion effects in a vision--language model

    [https://arxiv.org/abs/2612.28966](https://arxiv.org/abs/2612.28966)

    通用视觉-语言模型PaliGemma-3B在没有任何内置面孔偏好的情况下，表现出与人类相似的面孔倒置效应，且该效应在Mooney面孔上最为显著。

    

    在人类中，将面孔倒置会使人识别面孔归属的能力不成比例地大幅下降。对于双色调的Mooney面孔，倒置甚至会使人难以看出图像中描绘的是一张面孔。这种对面部特征正立排列的敏感性，能否在一个没有内置面孔偏好的系统中产生？我们让通用的视觉-语言模型PaliGemma-3B将图像分类为面孔或物体。该模型表现出面孔倒置效应，在Mooney图像中最为明显，因为这类图像中的单个特征难以被独立识别。当我们改变图像的大小和位置时，该效应依然存在，但在打乱图像后则基本消失。对于灰度照片，该效应较小且取决于刺激的选择。我们还要求模型检测面孔及若干常见物体类别。倒置对Mooney面孔检测的损害程度大于对其他……（原文摘要在此处截断）

    arXiv:2612.28966v1 Announce Type: cross  Abstract: In humans, turning a face upside down makes it disproportionately difficult to recognise whose face it is. With two-tone Mooney faces, inversion can make it difficult even to see that the image depicts a face at all. Can this sensitivity to the upright arrangement of facial features arise in a system with no inbuilt preference for faces? We asked PaliGemma-3B, a general-purpose vision--language model, to categorise images as faces or objects. The model showed a face inversion effect most clearly for Mooney images, in which individual features are difficult to recognise in isolation. The effect persisted when we varied the size and position of the images, but was largely lost when we scrambled them. For greyscale photographs the effect was smaller and depended on the choice of stimuli. We also asked the model to detect faces and several familiar categories of object. Inversion impaired the detection of Mooney faces more than that of the
    
[^77]: 当金钱买不到算力：LLM市场中的模型设计、竞争与补贴

    When Money Cannot Buy Compute: Model Design, Competition and Subsidies in the LLM Market

    [https://arxiv.org/abs/2612.28958](https://arxiv.org/abs/2612.28958)

    本文构建了LLM市场中模型设计、竞争与补贴的经济模型，发现算力补贴只有在补足算力价格与其对开发者价值之间的差距时才能有效抵消算力限制，且该差距无法从市场数据中识别出来，而训练效率提升（如稀疏架构）可作为额外算力，在任何差距水平上改进模型。

    

    一些政府限制用于训练大型语言模型的算力，另一些政府则对其进行补贴。补贴何时能够抵消限制？在我们的模型中，开发者在算力限制下选择模型规模和训练数据，然后通过应用程序编程接口（API）价格展开竞争，而独立托管方以成本价格提供开放权重模型。补贴在未能覆盖额外算力价格与其对开发者价值之间的差距之前，不会改变受限开发者的模型。市场数据无法揭示这一差距，因为仅在这一差距上不同的开发者会选择相同的模型和价格，并对总算力上限下调做出完全相同的反应。训练效率等同于额外的算力，能够在任何差距水平上改进模型。我们使用244个API产品的数据对模型进行了校准和估计。移除中国开发者已公开记录的稀疏架构，将使其支出份额从19.8%降至……（摘要原文在此处截断）

    arXiv:2612.28958v1 Announce Type: cross  Abstract: Some governments restrict the computing power used to train large language models, and others subsidize it. When can a subsidy offset a restriction? In our model, developers choose model size and training data under compute limits and then compete in application programming interface (API) prices, while independent hosts serve open-weight models at cost. A subsidy leaves a constrained developer's models unchanged until it covers the gap between the price of additional compute and its value to the developer. Market data do not reveal this gap, because developers that differ only in it choose the same models and prices and respond identically to a lower cap on total compute. Training efficiency acts as additional compute and improves models at every gap. We calibrate and estimate the model with data on 244 API products. Removing the sparse architectures that Chinese developers have documented would lower their spending share from 19.8% t
    
[^78]: Omni-PsyBench：面向多会话心理咨询的文本与语音语言模型咨询能力基准测试

    Omni-PsyBench: Benchmarking Counseling Competence of Text and Speech Language Models over Multi-Session Counseling

    [https://arxiv.org/abs/2612.28948](https://arxiv.org/abs/2612.28948)

    该论文提出中文基准Omni-PsyBench，通过模拟具有持久记忆和动态情感认知状态的来访者，系统评估了22个文本模型与11个语音系统在多会话认知行为疗法中的纵向咨询能力。

    

    大语言模型（LLMs）正日益被应用于心理健康支持领域。然而，现有的大多数基准测试聚焦于单会话对话、静态重建或纯文本交互，无法评估贯穿完整治疗过程的治疗连续性。我们提出了Omni-PsyBench，这是一个中文基准，用于评估文本和语音语言模型在模拟多会话认知行为疗法（CBT）中的表现。我们模拟了一位基于多样化档案的来访者，该来访者在各会话之间保持持久的记忆，并具有不断演变的情感和认知状态。为评估纵向治疗能力，我们构建了一个多维评估框架，将临床量表与目标导向、来访者状态和安全措施相结合，该框架经过专家校准加以完善，并在多个自动评判者之间进行了检验。我们评估了22个文本模型和11个语音系统，发现前沿模型在（原文摘要在此处截断）

    arXiv:2612.28948v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly deployed for mental-health support. Most existing benchmarks, however, focus on single-session dialogues, static reconstructions, or text-only interactions, falling short of evaluating therapeutic continuity across a full course of care. We introduce Omni-PsyBench, a Chinese-language benchmark for evaluating both text and speech language models in simulated multi-session cognitive behavioral therapy (CBT). We simulated a client grounded in diverse profiles that maintains persistent memory and evolving affective and cognitive states across sessions. To assess longitudinal competence, we built a multidimensional evaluation framework integrating clinical instruments with goal-oriented, client-state, and safety measures, refined via expert calibration and examined across multiple automated judges. We evaluated 22 text models and 11 speech systems, and we found frontier models were rated highly on
    
[^79]: 在单台笔记本电脑上的Bilge-9B：一个土耳其语基础语言模型与Gemma-2-9b及Qwen3-8B的本地评估

    Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B

    [https://arxiv.org/abs/2612.28947](https://arxiv.org/abs/2612.28947)

    本研究在单台64GB内存的笔记本电脑上，用统一的固定协议评估了开源土耳其语基础模型Bilge-9B，证明其在土耳其语语法、近期文本预测和分词效率上均优于同规模的Gemma-2-9b和Qwen3-8B-Base。

    

    Bilge-9B-Base 是 TÜBİTAK BİLGEM 于2026年12月发布的一个开放权重的土耳其语基础模型，其开发者并未在模型卡片上公布基准测试分数背后的评估协议。我们在一台配备64GB统一内存的笔记本电脑上对该模型进行评估，并在同一固定协议下将其与两个同等规模的基础模型 Gemma-2-9b 和 Qwen3-8B-Base 进行比较。评估涵盖十项多项选择题任务（共9,071个条目）、来自 TurBLiMP 的2,400个最小对立对，以及511,026个字符的土耳其语文本。Bilge-9B 在土耳其语语法方面（TurBLiMP 上达95.4%）、在对近期土耳其语文本的预测方面（每字符0.671比特）以及在分词器效率方面（每单词1.55个词元）均取得了三个模型中的最佳结果。在我们为本研究编写的两个关于土耳其文化和谚语的小型问题集上，它也获得了最高的准确率，尽管其相对 Gemma-2-9b 的优势在统计上并不显著。

    arXiv:2612.28947v1 Announce Type: cross  Abstract: Bilge-9B-Base is an open-weight Turkish base model that T"UB.ITAK B.ILGEM released in December 2026, and its developers have not published the protocol behind the benchmark scores on its model card. We evaluate the model on one laptop with 64 GB of unified memory and compare it with two base models of the same size, Gemma-2-9b and Qwen3-8B-Base, under one fixed protocol. The evaluation covers ten multiple-choice tasks with 9,071 items, 2,400 minimal pairs from TurBLiMP, and 511,026 characters of Turkish text. Bilge-9B obtains the best result of the three models in Turkish grammar (95.4% on TurBLiMP), in the prediction of recent Turkish text (0.671 bits per character), and in tokenizer efficiency (1.55 tokens per word). It also has the highest accuracy on two small question sets on Turkish culture and proverbs that we wrote for this study, although its margin over Gemma-2-9b on these sets is not statistically significant. Gemma-2-9b is 
    
[^80]: 基于稀疏词元信息量的扩散语言模型幻觉检测

    Hallucination Detection in Diffusion Language Models via Sparse Token Informativeness

    [https://arxiv.org/abs/2612.28946](https://arxiv.org/abs/2612.28946)

    该论文发现了扩散语言模型中的“早期事实承诺”现象——事实性回答比幻觉回答更早揭示关键答案信息，据此提出通过稀疏词元信息量来检测扩散语言模型幻觉的方法，无需额外的训练和轨迹建模。

    

    扩散大语言模型（DLMs）近年来已成为自回归大语言模型的一种有前景的替代方案，然而扩散语言模型中的幻觉问题仍未得到充分研究，人们对于事实性错误如何在重新掩码过程中产生缺乏深入理解。现有的扩散语言模型专用检测器通过对选定的子轨迹或结构化词元交互使用监督模型来利用去噪轨迹，这引入了额外的训练开销和轨迹建模工作。在本工作中，我们首先在LLaDA中识别出一种“早期事实承诺”现象，即事实性回答往往比幻觉回答更早地揭示定义答案的关键信息。这表明与事实性相关的证据集中于特定的承诺事件，而非均匀地分布在去噪轨迹上。为了捕捉这种结构，我们将每个中间状态分解为掩码区域和已生成区域，并追踪未解决部分的预测不确定性。

    arXiv:2612.28946v1 Announce Type: cross  Abstract: Diffusion large language models (DLMs) have recently emerged as a promising alternative to autoregressive LLMs, yet hallucination in DLMs remains underexplored, with limited understanding of how factual errors emerge during the remasking process. Existing DLM-specific detectors exploit denoising trajectories through supervised models over selected sub-traces or structured token interactions, introducing additional training and trajectory modeling. In this work, we first identify an early factual commitment phenomenon in LLaDA, where factual responses tend to reveal answer-defining information earlier than hallucinated responses. This suggests that factuality-related evidence is concentrated in particular commitment events rather than distributed uniformly across the denoising trajectory. To capture this structure, we decompose each intermediate state into masked and generated regions and track predictive uncertainty over the unresolved
    
[^81]: 用于增强多变量时间序列预测的互补检索几何

    Complementary Retrieval Geometries for Enhancing Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2612.28937](https://arxiv.org/abs/2612.28937)

    提出CoReG互补检索框架，通过构建分别匹配目标变量多尺度时间形状（TimeGeo）和系统角色（RoleGeo）的两种检索几何，增强多变量时间序列预测效果。

    

    检索增强预测通过重用与相似历史状态相随的轨迹，为多变量时间序列预测器提供额外证据；其有效性取决于历史相似性的定义方式是否具有预测能力。现有方法通常围绕单一主要准则组织检索，导致目标变量的时间形状及其在多变量系统中的动态角色共享相同的相似性定义。我们提出CoReG，一个用于多变量时间序列预测的互补检索框架。CoReG构建了两个语义上截然不同的检索几何：TimeGeo匹配目标变量的多尺度时间形状，而RoleGeo利用稳定的跨变量关系和时间对齐的角色响应来匹配其系统角色。这两条路径独立检索目标变量自身的历史未来片段，相对于同一个冻结的骨干预测形成各自独立的视图……

    arXiv:2612.28937v1 Announce Type: new  Abstract: Retrieval-augmented forecasting provides multivariate time-series forecasters with additional evidence by reusing trajectories that follow similar historical states; its effectiveness depends on how predictive historical similarity is defined. Existing methods typically organize retrieval around one principal criterion, causing a target variable's temporal shape and its dynamic role in a multivariate system to share the same similarity definition. We propose CoReG, a complementary retrieval framework for multivariate time-series forecasting. CoReG constructs two semantically distinct retrieval geometries: TimeGeo matches the target variable's multiscale temporal shape, while RoleGeo matches its system role using stable cross-variate relations and time-aligned role responses. The two paths independently retrieve the target variable's own historical future segments, form separate views relative to the same frozen backbone forecast, and pro
    
[^82]: 分层结构不确定性：表示预测模型中不确定性的通用框架

    Hierarchical Structural Uncertainty: A General Framework for Representing Uncertainty in Predictive Models

    [https://arxiv.org/abs/2612.28936](https://arxiv.org/abs/2612.28936)

    该论文提出了分层结构不确定性（HSU）框架，在边缘化之前保留预测模型中不确定性的层次结构，明确区分不同来源的不确定性，从而提升预测不确定性的可解释性及其对下游决策的价值。

    

    预测模型日益支持人工智能、机器学习、统计学和科学领域的决策制定。尽管在估计、校准和分解预测不确定性方面已取得重大进展，但现有方法通常只在边缘化为预测分布之后才表示不确定性。这种聚合将结构上不同的不确定性来源压缩为单一的预测摘要，限制了预测不确定性的可解释性及其对下游决策的相关性。我们提出了分层结构不确定性（HSU），这是一个在边缘化之前表示预测模型中不确定性的通用框架。HSU 并非提出另一种不确定性度量指标，而是在整个预测过程中保留不确定性的层次结构，明确表示由知识有限引起的（认知）不确定性……

    arXiv:2612.28936v1 Announce Type: new  Abstract: Predictive models increasingly support decision-making across artificial intelligence, machine learning, statistics, and the sciences. Although substantial progress has been made in estimating, calibrating, and decomposing predictive uncertainty, existing approaches typically represent uncertainty only after marginalisation into a predictive distribution. This aggregation collapses structurally distinct sources of uncertainty into a single predictive summary, limiting the interpretability of predictive uncertainty and its relevance for downstream decision-making.   We introduce Hierarchical Structural Uncertainty (HSU), a general framework for representing uncertainty in predictive models prior to marginalisation. Rather than proposing another uncertainty metric, HSU preserves the hierarchical structure of uncertainty throughout the prediction process, explicitly representing uncertainty arising from limited knowledge (epistemic uncertai
    
[^83]: 爱丽丝化项目技术报告：构建 ALICE——一个具备长期记忆与富有表现力语音的模块化全双工 AI 伴侣

    Project Alicization Technical Report: Building ALICE, a Modular Full-Duplex AI Companion with Long-Term Memory and Expressive Speech

    [https://arxiv.org/abs/2612.28911](https://arxiv.org/abs/2612.28911)

    ALICE 是一个模块化全双工语音 AI 伴侣运行时，通过投机式语音草拟、话语权管控与长任务委托机制，在中断响应、工具调用和实时对话等多项基准上取得领先表现，同时支持长期记忆与富有表现力的语音。

    

    全双工语音智能体需要在亚秒级内处理用户中断，同时又要支持耗时数秒的推理与工具调用。爱丽丝化项目实现了 ALICE——一个模块化语音运行时：它以投机方式预先草拟语音，在用户让出话语权之前暂缓对外部系统的写入，并通过智能体客户端协议（ACP）将耗时较长的任务委托给 Claude Code 或 Codex 执行。在 Full-Duplex-Bench（FDB v1–v3）上，ALICE-Live 在中断响应（90.5%）、非流利指令工具调用 pass@1（72.0%）以及实时对话（4.212/5，官方 Gemini-2.5-Flash 评审）上取得了目前报告中的最高分数，并在已应答轮次上实现 0.589 秒的 p50 首音频延迟。开启思考模式后，它在 Big-Bench Audio 上得分 96.4%。在一次提交的试验中，将后端替换为 DeepSeek API 后，在全部 278 个 τ-Voice v1 任务上跨领域平均达到 83.4%。在离线场景下，加入 Qwen3-Omni-30B-A3B-Instruct 分支（ALICE-Omni）后，在 MMAU、MMAR 与 MMSU 上平均达 74.3%，并在 AudioMC 上达到 52.2%。ALICE Memory Fast 可在 CPU 上运行

    arXiv:2612.28911v1 Announce Type: cross  Abstract: Full-duplex voice agents need sub-second interruption handling alongside multi-second reasoning and tool use. Project Alicization implements ALICE, a modular voice runtime that drafts speech speculatively, holds external writes until the user yields the floor, and delegates longer jobs to Claude Code or Codex over the Agent Client Protocol (ACP).   On Full-Duplex-Bench (FDB v1-v3), ALICE-Live achieves the highest reported scores on interruption response (90.5%), disfluent tool pass@1 (72.0%), and live dialogue (4.212/5, official Gemini-2.5-Flash judge), with 0.589 s p50 first audio on answered turns. With thinking on, it scores 96.4% on Big-Bench Audio. Swapping in the DeepSeek API for one submitted trial averages 83.4% across domains on all 278 $\tau$-Voice v1 tasks. Offline, adding a Qwen3-Omni-30B-A3B-Instruct branch (ALICE-Omni) averages 74.3% across MMAU, MMAR, and MMSU and reaches 52.2% on AudioMC.   ALICE Memory Fast runs on CPU
    
[^84]: GCFSim：学习用于移动 GUI 导航的目标条件功能相似性

    GCFSim: Learning Goal-Conditioned Functional Similarity for Mobile GUI Navigation

    [https://arxiv.org/abs/2612.28910](https://arxiv.org/abs/2612.28910)

    该论文提出 GCFSim，将移动 GUI 导航中的应用记忆检索形式化为目标条件图定位，通过学习目标条件下的功能相似性（而非单纯的视觉相似性或目标进度）来检索最能引导智能体下一步决策的已探索状态，从而在不增加推理延迟的情况下将 GUI 智能体适配到特定应用。

    

    在大规模移动轨迹语料库上训练的 GUI 智能体能够解决多样化的用户任务，然而在不增加推理延迟的前提下将其适配到特定应用仍然具有挑战性。离线探索应用、存储应用特定知识，并在导航过程中检索相关经验，是一种有前景的解决方案，由此引出一个关键问题：智能体接下来应该检索哪个先前观察过的屏幕？我们证明，仅依靠视觉相似性或目标进度都不足以解决该问题：视觉上截然不同的屏幕可能对任务支持等效的有用操作，而与目标距离相同的状态却可能需要不同的下一步操作。我们将应用记忆检索形式化为目标条件图定位问题：给定当前截图和用户目标，检索一个已探索的图状态，以引导智能体的下一步决策。对于每个目标，状态按照其支持的最优操作进行分组……（原文在此处截断）

    arXiv:2612.28910v1 Announce Type: cross  Abstract: GUI agents trained on large corpora of mobile trajectories can solve diverse user tasks, yet adapting them to a specific application without increasing inference latency remains challenging. Exploring the application offline, storing application-specific knowledge, and retrieving relevant experience during navigation offers a promising solution, raising a key question: which previously observed screen should the agent retrieve next? We show that neither visual similarity nor goal progress alone suffices. Visually distinct screens may support equivalent useful actions for a task, whereas states at equal distance from the goal may require different next actions. We formulate application-memory retrieval as goal-conditioned graph localization: given the current screenshot and user goal, retrieve an explored graph state that guides the agent's next decision. For each goal, states are grouped by the optimal actions they support and the goal
    
[^85]: DiffContext：为风险可控的上下文压缩学习自适应预算

    DiffContext: Learning Adaptive Budgets for Risk-Controlled Context Compression

    [https://arxiv.org/abs/2612.28907](https://arxiv.org/abs/2612.28907)

    本文提出 DiffContext，一个风险可控的自适应上下文压缩控制器，它在不修改压缩器和任务模型的前提下，为每个输入动态选择保留预算，并通过在校准数据上按固定顺序测试候选策略，为总体危害率提供有限样本保证。

    

    上下文压缩可以降低语言模型的推理成本，但固定的保留预算可能会在某一个输入中丢弃关键证据，而在另一个输入中却保留冗余段落。我们提出了差异化上下文压缩，这是一种为每个输入选择预算的控制器，同时保持压缩器和任务模型完全冻结不变。我们将“危害”定义为相对于完整上下文推理，任务效用下降超过指定容差的情况。DiffContext 使用离线任务反馈来估计不同预算下的危害和 token 成本，并据此构建候选策略。随后，它按固定顺序在独立的校准数据上测试这些策略，如果没有策略通过检验，则回退到完整上下文。当校准输入是从部署分布中独立同分布采样时，该过程对总体危害率提供有限样本保证。在部署阶段，每个输入最多只需一次压缩器调用和一次任务模型调用。在十二个[摘要原文在此处被截断]

    arXiv:2612.28907v1 Announce Type: new  Abstract: Context compression can reduce language model inference costs, but a fixed retention budget may discard essential evidence in one input while retaining redundant passages in another. We introduce Differentiated Context Compression (DiffContext), a controller that selects a budget for each input while keeping the compressor and task model frozen. We define harm as a drop in task utility beyond a specified tolerance relative to full-context inference. DiffContext uses offline task feedback to estimate harm and token cost across budgets and construct candidate policies. It then tests the policies in a fixed order on independent calibration data, reverting to full context if none passes. When calibration inputs are sampled i.i.d. from the deployment distribution, this procedure provides a finite-sample guarantee on the population harm rate. At deployment, each input requires at most one compressor call and one task-model call. Across twelve 
    
[^86]: 理想化螺旋：不断移动AI“智能”的评判标准如何夸大了我们对人类心智的认识

    The Idealization Spiral: How Moving the Goalposts for AI 'Intelligence' Inflates Our Picture of the Human Mind

    [https://arxiv.org/abs/2612.28891](https://arxiv.org/abs/2612.28891)

    本文提出“特勒斯定理推论”：随着AI智能评判标准的不断抬高，人类心智被过度理想化为远超实证证据支持的系统，而这种理想化恰恰扭曲了人机智能比较的公平性。

    

    所谓的“特勒斯定理”（即那句尖刻的俏皮话：“智能就是机器还没做到的事情”）阐述了众所周知的智能识别标准漂移现象：一旦人工系统完成了某件过去被视为心智能力标志的任务，它便会被重新描述为平凡的、自动化的、计算性的。在本文中，我们提出了一个类似的尖锐的“特勒斯定理推论”：随着对机器的要求标准不断提高，许多人将人类心理加工理想化，把它看作一个比实证证据所显示的更加整合、更通用、更一致且更自主的系统。利用心理学和神经科学的数据，我们论证了使用这种理想化的人类心理加工模型来评判人工智能系统的真实能力会扭曲比较结果。我们探讨了这种比较中隐含的人类心理加工模型究竟是单因素的还是多因素的，并提出短期记忆……（原摘要在此处被截断）

    arXiv:2612.28891v1 Announce Type: new  Abstract: TThe so-called 'Tesler's Theorem' (the barbed witticism that 'intelligence is whatever hasn't been done yet by a machine') states the well-known shifting criterion of intelligence recognition: as soon as an artificial system does something that used to be seen as a sign of mental ability, it is then described as ordinary, automated, computational. In this paper, we propose a similar barbed 'Corollary to Tesler's Theorem': as the criteria are raised for machines, human mental processing is idealized by many, as a system that is more integrated, general, consistent and autonomous than the evidence shows it to be. Using psychological and neurological data, we argue that using this idealized model of human mental processing to judge the true abilities of artificial systems distorts the comparison. We ask which model of human mental processing is implicit in this comparison (single factor or multifactorial) and propose that a short-term memor
    
[^87]: 数学讲义备课中人机协作工作流的实证案例研究

    An Empirical Case Study of Human-AI Workflow in Mathematics Lecture Preparation

    [https://arxiv.org/abs/2612.28889](https://arxiv.org/abs/2612.28889)

    本文通过回顾性案例研究分析了教师与生成式AI协作将手写数学笔记转化为LaTeX Beamer讲义的工作流，识别出174次人工干预，发现数学与教学目的紧密交织，凸显了人类审核在AI辅助备课中的关键作用。

    

    生成式人工智能为支持教育工作者开发数字教学材料提供了机会，但将手写数学笔记转换为讲义演示文稿仍需人工审核。本文研究了一种人机协作工作流，用于在六次讲座（共18小时教学材料）中制作 LaTeX Beamer 演示文稿。该回顾性案例研究借助保留的讲师与生成式AI的对话记录，考察了初始源文件与最终源文件之间的差异。记录在案的干预措施被划分为数学、教学、视觉和技术四个类别。分析共识别出174个独特的干预措施，产生了220个重叠的类别归属。其中教学类、视觉类和数学类干预的发生频率相近，技术类调整相对较少。在46个被归入两个类别的干预措施中，有45个同时结合了数学与教学目的。对话内容显示……

    arXiv:2612.28889v1 Announce Type: new  Abstract: Generative artificial intelligence (GenAI) offers opportunities to support educators in developing digital teaching materials, but converting handwritten mathematical notes into lecture presentations requires human review. This paper investigates a human-AI workflow for producing LaTeX Beamer presentations across six lectures comprising 18 hours of teaching material. A retrospective case study examines differences between initial and final source files, supported by preserved lecturer-GenAI conversations. Recorded interventions are classified into mathematical, pedagogical, visual and technical categories. The analysis identified 174 unique interventions receiving 220 overlapping category assignments. Pedagogical, visual and mathematical interventions occurred at comparable frequencies, with fewer technical adjustments. Of 46 interventions assigned two categories, 45 combined mathematical and pedagogical purposes. The conversations illus
    
[^88]: 面向编程代理的历史感知与范围受限的技能演化

    History-Aware and Scope-Constrained Skill Evolution for Coding Agents

    [https://arxiv.org/abs/2612.28888](https://arxiv.org/abs/2612.28888)

    该论文针对编程代理知识自我演化中因忽视更新历史与适用范围而导致的知识退化和跨仓库污染问题，提出了一种历史感知且范围受限的技能演化方法，使知识在受限范围内随代码仓库协同演化。

    

    基于大语言模型（LLM）的编程代理在自动化软件工程领域已取得显著进展，近期研究进一步使其能够从已完成的任务轨迹中积累可复用的知识。然而，随着代码仓库持续演化，积累的知识可能变得过时，甚至在新任务上误导代理，因此知识有必要随仓库一同演化。现有的知识自我演化方法通常仅基于知识的当前状态和新获取的经验来更新知识，既忽视了连续更新的历史，也忽视了知识保持适用的范围。这导致了知识退化问题，即反复更新使知识日益冗余或过于任务特定；以及跨仓库污染问题，即仓库特定的经验被不恰当地用于修改超出其适用范围的知识。为了解决这些局限性，我们提出……

    arXiv:2612.28888v1 Announce Type: new  Abstract: Large language model (LLM)-based coding agents have made substantial progress in automated software engineering, and recent studies further enable them to accumulate reusable knowledge from completed task trajectories. However, as code repositories continuously evolve, accumulated knowledge may become outdated or even mislead agents on new tasks, making it necessary for knowledge to evolve alongside the repository. Existing knowledge self-evolution methods typically update knowledge based on its current state and newly acquired experience, overlooking both the history of successive updates and the scope within which knowledge remains applicable. This leads to knowledge degeneration as repeated updates make knowledge increasingly redundant or overly task-specific, and cross-repository contamination as repository-specific experience is inappropriately used to modify knowledge beyond its applicable scope. To address these limitations, we pr
    
[^89]: 通过物理机器人路径规划教授人工智能：无需预先掌握ROS知识

    Teaching Artificial Intelligence through Physical Robot Path Planning without Prior ROS Knowledge

    [https://arxiv.org/abs/2612.28887](https://arxiv.org/abs/2612.28887)

    本文为本科人工智能课程设计了一项路径规划教学活动，学生只需通过单一Python接口实现A*算法，无需学习ROS 2中间件即可体验部分可观测性、重规划等真实机器人导航挑战。

    

    通过物理机器人教授搜索算法可以帮助学生将人工智能概念与现实世界的应用联系起来，但引入ROS 2等机器人中间件往往会将学习重心从人工智能转移到软件集成上。本文提出并评估了一项面向本科人工智能课程的路径规划教学活动，使学生在规避机器人中间件复杂性的同时体验真实的机器人导航。学生通过一个与教师维护的ROS 2基础设施相集成的单一Python接口实现基于A*的路径规划器，从而能够应对真实的路径规划挑战，包括部分可观测性、障碍物间隙、重规划和轨迹平滑，而无需直接与ROS 2交互。我们描述了该活动的设计，并报告了学生对学习效果、工作量以及将机器人基础设施抽象化的教育价值的看法。

    arXiv:2612.28887v1 Announce Type: cross  Abstract: Teaching search algorithms through physical robots can help students connect AI concepts to real-world applications, but introducing robotics middleware such as ROS 2 often shifts the learning focus from AI to software integration. This paper presents and evaluates a path-planning activity for undergraduate Artificial Intelligence courses that enables students to experience realistic robotic navigation while avoiding the complexity of robotics middleware. Students implement an $A^{*}$ based path planner through a single Python interface integrated with an instructor-maintained ROS 2 infrastructure, allowing them to address authentic path-planning challenges, including partial observability, obstacle clearance, replanning, and trajectory smoothing, without interacting directly with ROS 2. We describe the design of the activity and report student perceptions of learning, workload, and the educational value of abstracting the robotics inf
    
[^90]: AdMuse Video：面向端到端广告视频制作的视频智能体

    AdMuse Video: A Video Agent for End-to-End Advertising Video Production

    [https://arxiv.org/abs/2612.28881](https://arxiv.org/abs/2612.28881)

    AdMuse Video是一个端到端广告视频生产智能体系统，通过从真实广告中学习构建营销技能与创意示例库、利用声明式画布将创意概念转化为可执行可复用的项目，并借鉴高性能广告的创意骨架，实现从产品多模态信息到成片广告视频的自动化生成。

    

    我们提出了AdMuse Video，一个用于自动化广告视频生产的智能体系统。给定关于被推广产品的多模态信息，该系统旨在生成完整的创意叙事和一组营销素材，然后将它们组合成引人入胜的广告视频。虽然现有的视频智能体主要专注于通用视频创作，我们提出从真实世界广告的集合中学习，并将有效的广告实践开发为营销技能和创意示例库，从而通过领域特定知识最大化广告活动效果。凭借这些知识，智能体可以通过包含多媒体组件的声明式画布，有效地将创意概念转化为可执行且可复用的项目。此外，该智能体还可以从高性能样本中汲取灵感，并将其创意骨架适配到目标产品上，这一过程通过一种新颖的……（原文摘要在此处被截断）

    arXiv:2612.28881v1 Announce Type: cross  Abstract: We present AdMuse Video, an agentic system for automated advertising video production. Given multimodal information about the promoted product, the system aims to generate a comprehensive creative narrative and a set of marketing assets, then compose them into an engaging advertising video. While existing video agents primarily focus on general-purpose video creation, we propose to learn from the collection of real-world advertisements and develop effective advertising practices as a library of marketing skills and creative examples, thus maximizing campaign performance via domain-specific knowledge. Equipped with this knowledge, the agent can effectively translate a creative concept into an executable and reusable project through a declarative canvas with multimedia components. Moreover, the agent can also draw inspiration from high-performing samples and adapt their creative skeleton to a target product, achieved through a novel refe
    
[^91]: Native-RUA：学习超越动作策略的机器人使用

    Native-RUA: Learning to Use Robots Beyond Action Policies

    [https://arxiv.org/abs/2612.28879](https://arxiv.org/abs/2612.28879)

    提出了开源权重的视觉-语言模型Native-RUA，通过后训练学会编写可执行的Python子目标，融合2D目标定位、标定3D几何锚定、带结构化回执的守护式执行和状态版本化记忆，实现超越短时程动作策略的机器人自主操作与纠错能力。

    

    机器人操作既需要精确的运动，也需要在场景变化或运动失败时修改计划的能力。视觉-语言-动作（VLA）模型和世界-动作模型（WAM）学习的都是短时程动作。机器人使用智能体虽然将预训练的视觉-语言模型（VLM）扩展到了多轮控制，但通常把感知和抓取委托给外部模块，或者生成难以获取标定三维几何信息的步骤级动作。我们提出了Native-RUA，这是一个开源权重的视觉-语言模型，经过后训练能够根据RGB视图和机器人状态编写可执行的Python子目标。该VLM在2D中定位目标，然后利用标定的相机几何将这些点提升为3D锚点，从而实现相对于物体的运动。守护式执行机制在子目标完成或运动异常时返回最新观测和结构化回执。状态版本化记忆会保留可用的3D锚点，并在场景变化后标记旧的观测以便刷新。我们还策划了机器人轨迹数据……（原文截断）

    arXiv:2612.28879v1 Announce Type: cross  Abstract: Robot manipulation requires precise motion and the ability to revise a plan when the scene changes or a motion fails. Vision-language-action (VLA) and world-action models (WAMs) learn short-horizon actions. Robot-use agents extend pretrained vision-language models (VLMs) to multi-turn control, often delegating perception and grasping to external modules or producing step-level actions with limited access to calibrated 3D geometry. We present \textbf{Native-RUA}, an open-weight VLM post-trained to write executable Python subgoals from RGB views and robot state. The VLM localizes targets in 2D, and calibrated camera geometry lifts those points to 3D anchors for object-relative motion. Guarded execution returns fresh observations and structured receipts at subgoal completion or motion anomalies. State-versioned memory carries forward usable 3D anchors and marks older observations for refresh after the scene changes. We curate robot trajec
    
[^92]: 评估小型语言模型支持数学教育的潜力

    Evaluating the Potential of Small Language Models to Support Mathematics Education

    [https://arxiv.org/abs/2612.28878](https://arxiv.org/abs/2612.28878)

    本研究基于形成性反馈与概念转变理论，通过参数高效微调评估三个小型语言模型在数学问题解决（准确率最高达92.19%）和学生误解解释方面的能力，发现尽管问题解决表现良好，但所有模型的误解解释质量均显著低于参考标准，且更高的问题解决准确率并不必然带来更高的教育者认可度。

    

    小型语言模型（SLM）为教育领域的资源高效型AI应用提供了机会，但其支持具有教学意义任务的能力仍未得到充分探索。本研究基于形成性反馈和概念转变理论，评估了三个小型语言模型在数学问题解决和解释学生误解方面的表现。通过参数高效微调，我们评估了模型在1,319道数学问题上的表现，并开展了一项盲评实验，由30位数学教育者对29个错误答案案例的模型解释进行评估。结果显示，小型语言模型在数学问题解决方面最高达到92.19%的准确率。然而，各模型在解释学生误解方面的表现差异显著，其中Llama尽管问题解决准确率较低，却获得了教育者最高的认可度。三个模型的误解解释表现均显著低于参考标准。这些发现表明（摘要在此处截断）……

    arXiv:2612.28878v1 Announce Type: new  Abstract: Small Language Models (SLMs) offer opportunities for resource-efficient AI applications in education, yet their capacity to support pedagogically meaningful tasks remains underexplored. Grounded in formative feedback and conceptual change theories, this study evaluates three SLMs in mathematical problem solving and explaining students' misconceptions. Using parameter-efficient fine-tuning, we assessed model performance on 1,319 mathematical problems and conducted a blinded evaluation in which 30 mathematics educators assessed explanations of 29 incorrect-answer cases. Results showed that SLMs achieved up to 92.19% accuracy in mathematical problem-solving. However, performance in explaining misconceptions differed substantially, with Llama achieving the highest educator acceptance despite lower problem-solving accuracy. All three models performed significantly below the reference misconception explanations. These findings highlight that m
    
[^93]: 解码生命有机体：用于植物胁迫预测的深度学习数字孪生

    Decoding the Living Organism: A Deep Learning Digital Twin for Plant Stress Forecasting

    [https://arxiv.org/abs/2612.28875](https://arxiv.org/abs/2612.28875)

    本文构建了一个内嵌深度学习核心的数字孪生框架，通过自编码器、生理胁迫指数和Transformer三个模块，基于非侵入式多传感观测实现植物多种胁迫的检测与预测。

    

    本文提出了一个AI驱动的框架，用于植物多种胁迫的检测与预测。植物生理采用流体动力学区室方法建模，由12个植物与环境传感器（共49个数据通道）进行参数化。胁迫估计整合了43个体积、动态、植被及环境参数，所有原始和处理后的数据均汇集于可演化的数字孪生中。该数字孪生并非充当静态数据存储库，而是内嵌一个深度学习核心，通过非侵入式多感官观测对活的生物有机体进行建模、预测与自适应。该核心由三个相互连接的模块组成：自编码器提取低维潜在表示以构建表征植物健康的主成分；直接从该潜在空间计算生理胁迫指数（PSI）；以及捕捉复杂非线性动力学的集成Transformer。

    arXiv:2612.28875v1 Announce Type: cross  Abstract: This paper presents an AI-driven framework for multi-stress detection and forecasting in plants. Plant physiology is modeled using a hydrodynamic compartment approach parameterized by 12 phyto- and environmental sensors with 49 data channels. Stress estimation integrates 43 volumetric, dynamic, vegetation and environmental parameters, with all raw and processed data collected in the evolvable digital twin. Rather than serving as a static data repository, the digital twin embeds a deep learning core that models, predicts, and adapts to the living biological organism through non-invasive multi-sensory observation. This core comprises three interconnected modules: autoencoders that extract lower-dimensional latent representations to construct principal components characterizing plant health; physiological stress indexes (PSI) computed directly from this latent space; and an integrated Transformer that captures complex nonlinear dynamics t
    
[^94]: DIC：将GPU发起的通信与RNIC控制接口解耦

    DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces

    [https://arxiv.org/abs/2612.28874](https://arxiv.org/abs/2612.28874)

    DIC通过让GPU仅发布64字节的通信卸载请求描述符（CORD）、由NIC本地执行器将其翻译为WQE的方式，将GPU发起的通信与RNIC控制接口解耦，既避免了主机代理线程的开销，也无需在GPU代码中暴露RNIC特定细节。

    

    在专家混合推理中，GPU内核需要在运行时确定每次传输的目的地和大小。两种常见的软件路径分别使用主机代理线程或GPU线程来为远程直接内存访问（RDMA）网卡（RNIC）构建工作队列条目（WQE）：前者依赖主机代理线程；后者则将RNIC特有的内存注册键、队列状态和WQE格式引入GPU代码。我们提出了DIC，它将GPU发起的通信与RNIC的控制接口解耦。发起方在自己的内存中发布一个64字节的通信卸载请求描述符（CORD），指定内存句柄、偏移量、长度以及可选的同步操作。NIC本地执行器将每个CORD翻译成一个或两个WQE，并提交给现有的RDMA引擎。该系统使用主机发送队列作为WQE缓存的后备存储，并通过紧凑的元数据跟踪请求的完成情况。

    arXiv:2612.28874v1 Announce Type: new  Abstract: In Mixture-of-Experts (MoE) inference, GPU kernels determine the destination and size of each transfer at run time. Two common software paths use host proxy threads or GPU threads to build work-queue entries (WQEs) for a remote direct memory access (RDMA) network interface card (RNIC). The former relies on host proxy threads; the latter brings RNIC-specific memory registration keys, queue state, and WQE formats into GPU code.   We present DIC, which decouples GPU-initiated communication from the RNIC's control interface. The initiator publishes a 64-byte Communication Offloading Request Descriptor (CORD) in its own memory, specifying memory handles, offsets, a length, and an optional synchronization action. A NIC-local executor translates each CORD into one or two WQEs and submits them to the existing RDMA engine. It uses the host send queue as backing storage for the WQE cache and tracks request completion with compact metadata.   We im
    
[^95]: 变换器的逼近理论

    Approximation Theory for Transformers

    [https://arxiv.org/abs/2612.28866](https://arxiv.org/abs/2612.28866)

    该论文建立了首个与经典神经网络逼近理论相媲美的位置变换器全面逼近理论，通过精确实现定理和迁移原理证明了变换器的万能逼近性及最优逼近速率。

    

    我们为位置变换器建立了首个全面的逼近理论，其可与经典的神经网络（NN）逼近理论相媲美。(i) 我们证明了在紧集上的一致万能逼近性；在 $L_\mu^p$ 空间中的逼近性；在紧集上连同直至 $k$ 阶导数的一致万能逼近性；以及在加权 Sobolev 范数下的逼近性。(ii) 我们建立了 $L^p$、Sobolev、$C^k$ 和 Barron 逼近速率。(iii) 在连续参数选择条件下，$L^p$ 速率是最优的。这些依赖维度的速率还考虑了局部和稀疏的 token 依赖关系。所有这些结果都源于一个精确实现定理，该定理表明，作用于 $n$ 个 token 的带掩码注意力的位置变换器可以实现具有共享权重和仿射位置偏置的神经网络族。由此得出一个迁移原理，通过该原理，变换器可以继承神经网络的万能性结果和逼近速率。

    arXiv:2612.28866v1 Announce Type: cross  Abstract: We establish the first comprehensive approximation theory for positional transformers that parallels classical approximation theory for neural networks (NNs). (i) We prove universal approximation uniformly on compact sets; in $L_\mu^p$; uniformly on compact sets together with derivatives up to order $k$; in weighted Sobolev norms. (ii) We establish $L^p$, Sobolev, $C^k$, and Barron approximation rates. (iii) The $L^p$ rate is optimal under continuous parameter selection. The dimension-dependent rates also account for local and sparse token dependence. All these results follow from an exact realization theorem, showing that a positional transformer with masked attention, acting on $n$ tokens, realizes families of NNs with shared weights and affine positional biases. This yields a transfer principle by which transformers inherit NN universality results and approximation rates.
    
[^96]: TwinEnv-Bench：通过反事实评估软件智能体的被动与主动环境适应能力，超越“温室”沙箱

    TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment Adaptation in Software Agents

    [https://arxiv.org/abs/2612.28863](https://arxiv.org/abs/2612.28863)

    提出反事实基准TwinEnv-Bench，通过基线与单变量变化的成对Linux沙箱评估软件智能体的环境适应能力，揭示前沿模型99.0%的基线能力在环境变化下崩塌至48.3%，暴露了训练与推理环境错配的严重隐患。

    

    现代软件和终端智能体在具有宽松默认配置的统一“温室”容器中进行后训练和评估，由此产生了结构性的训练-推理环境错配，掩盖了模型能否真正适应异构主机这一问题。我们提出了TwinEnv-Bench，这是一个包含93个脚本、系统和数据工程任务的反事实基准。这些任务在完全相同的显式契约提示、工作区和主机隔离验证器条件下，成对部署于基线环境与单变量变化的Linux沙箱中，从而将“会浮现错误的交互暴露型变化”与“样本静默但主机可发现的部署潜伏型变化”进行对比。在九个前沿模型和5,022条配对轨迹上的实验显示，99.0%的基线能力崩塌至48.3%的端到端目标Pass@1和33.6%的严格三次运行可靠性，且零次出现反向转变；失败的潜伏型运行会以基线努力水平提前退出，而57.0%的探测失败仍然未能成功……

    arXiv:2612.28863v1 Announce Type: new  Abstract: Modern software and terminal agents are post-trained and evaluated inside uniform "greenhouse" containers with permissive defaults, creating a structural train-inference environment mismatch that hides whether models can genuinely adapt to heterogeneous hosts. We introduce TwinEnv-Bench, a counterfactual benchmark of 93 scripting, systems, and data-engineering tasks paired across baseline and single-variable shifted Linux sandboxes under identical explicit-contract prompts, workspaces, and host-isolated verifiers, contrasting error-surfacing interactive-exposed shifts against sample-silent yet host-discoverable deployment-latent shifts. Across nine frontier models and 5,022 paired trajectories, 99.0% baseline competence collapses to 48.3% End-to-End Target Pass@1 and 33.6% strict three-run reliability with zero reverse transitions, as failing latent runs exit prematurely at baseline effort while 57.0% of probed failures still fail to tra
    
[^97]: 时间解耦，空间对齐：面向时间异构联邦持续学习的几何对齐方法

    Decoupled in Time, Aligned in Space: Geometric Alignment for Temporally Heterogeneous Federated Continual Learning

    [https://arxiv.org/abs/2612.28849](https://arxiv.org/abs/2612.28849)

    该论文针对联邦持续学习中因客户端任务进展速率不同而产生的时间异构性问题，提出TARDIS方法，通过随知识扩展逐步构建全局等角紧框架（ETF）作为共享几何锚点，在异构客户端状态间保持表示一致性并抑制知识漂移。

    

    联邦持续学习将联邦学习扩展到不断演化的本地数据流，但现有方法大多假设各客户端的任务进展程度相当。在现实的边缘环境中，异构的任务负载导致客户端以不同的速率推进持续学习，从而在各学习状态之间产生持续的时间错位。这种错位会使全局聚合产生偏差，并逐渐扭曲先前积累的知识。我们将这一问题形式化为时间异构性，并提出了TARDIS（用于抑制漂移稳定化的时间锚定表示对齐）。TARDIS随着持续知识的扩展逐步构建一个全局等角紧框架，提供共享的几何锚点，以在异构的客户端状态之间保持表示一致性。在四个持续学习基准上的大量实验表明，TARDIS始终优于（现有方法）。

    arXiv:2612.28849v1 Announce Type: cross  Abstract: Federated Continual Learning (FCL) extends federated learning to evolving local data streams, but existing methods largely assume comparable task progression across clients. In realistic edge environments, heterogeneous task workloads cause clients to advance through continual learning at different rates, producing persistent temporal misalignment across learning states. This misalignment biases global aggregation and progressively distorts previously accumulated knowledge. We formalize this problem as temporal heterogeneity and propose TARDIS (Temporal-Anchored Representation Alignment for Drift-Inhibiting Stabilization). TARDIS progressively constructs a global Equiangular Tight Frame (ETF) as continual knowledge expands, providing shared geometric anchors that maintain representational consistency across heterogeneous client states. Extensive experiments on four continual-learning benchmarks show that TARDIS consistently outperforms
    
[^98]: 面向电力系统的基础模型演进：从跨领域基础模型到电网原生智能

    The Evolution of Foundation Models for Power Systems: From Cross-Domain Foundation Models to Grid-Native Intelligence

    [https://arxiv.org/abs/2612.28845](https://arxiv.org/abs/2612.28845)

    本综述系统梳理了基础模型在电力系统领域从跨领域学习到电网原生智能的发展脉络，建立了技术基础框架，并将电力与能源领域相关研究归纳为五大类别。

    

    基础模型（FMs）带来了从特定任务学习向可复用表征的范式转变，这些表征能够跨任务、跨领域和跨运行条件进行适配。本综述全面回顾了基础模型从跨领域学习到电网原生智能的演进历程。第一部分奠定了现代基础模型的技术基础，涵盖输入表示、嵌入、骨干架构、预训练、微调以及推理时适配等内容。第二部分考察了基础模型在电力系统中的应用与专业化，将电力与能源领域的研究归纳为五大类别：通用语言与多模态基础模型、通用时间序列基础模型、能源领域基础模型、电网基础模型以及基础模型赋能的系统。综述对所涉及的模型从架构、数据表示、训练策略、能力与局限性等角度进行了分析。基于183篇参考文献，包括（原文在此处截断）

    arXiv:2612.28845v1 Announce Type: cross  Abstract: Foundation models (FMs) introduce a paradigm shift from task-specific learning toward reusable representations that can be adapted across tasks, domains, and operating conditions. This survey provides a comprehensive review of the evolution of FMs from cross-domain learning to grid-native intelligence. The first part establishes the technical foundations of modern FMs, covering input representations, embeddings, backbone architectures, pretraining, fine-tuning, and inference-time adaptation. The second part examines their application and specialization in power systems, organizing power- and energy-domain studies into five categories: general language and multimodal FMs, general time-series FMs, energy-domain FMs, grid foundation models, and FM-enabled systems. The reviewed models are analyzed in terms of their architectures, data representations, training strategies, capabilities, and limitations. Drawing on 183 references, including 
    
[^99]: AI 信任图谱：将可信赖 AI 视为一种社会-技术研究实践

    A Trust Map for AI: Approaching Trustworthy AI as a Socio-Technical Research Practice

    [https://arxiv.org/abs/2612.28843](https://arxiv.org/abs/2612.28843)

    本文提出将可信赖 AI 视为一种社会-技术研究实践——通过评估和设计围绕 AI 技术形成的信任与控制关系来推进可信赖性，并强调可信赖性不仅具有感知和情境属性，更是在互动中生成的。

    

    是否信任 AI 以及何时信任 AI 是全球公众讨论的核心议题。研究者和立法者正投入巨大努力使 AI 更加可信赖，但成效参差不齐。“可信赖 AI”缺乏公认的定义，并面临重大的概念性和社会性挑战。那么，我们如何使“可信赖性”这一目标对 AI 研究而言既富有成效又负责任？在本文中，我们回顾了当前围绕可信赖 AI 的辩论，并考察了关于信任与可信赖性的研究，这些研究凸显了二者的关系性、规范性和情感性特征。基于这一回顾，我们提出将可信赖 AI 视为一种社会-技术实践，即评估和设计围绕 AI 技术形成的信任与控制关系。这一方法扩展了现有的可信赖 AI 研究路径，强调可信赖性不仅是感知性和情境性的，还是通过互动所创造的……（摘要原文在此处截断）

    arXiv:2612.28843v1 Announce Type: cross  Abstract: Whether and when to trust AI is a central topic of public debate worldwide. Researchers and legislators are devoting significant efforts to making AI more trustworthy, with varying success. "Trustworthy AI" lacks a shared definition and faces significant conceptual and societal challenges. So how can we make the goal of "trustworthiness" both productive and accountable for AI research? In our paper, we review the current debate around trustworthy AI and explore research on trust and trustworthiness that has highlighted their relational, normative, and affective character. Based on this review, we propose approaching trustworthy AI as the socio-technical practice of assessing and designing relationships of trust and control that form around AI technologies. This approach extends existing approaches to trustworthy AI by emphasizing that trustworthiness is not only perceptual and contextual but also created through interactions that take 
    
[^100]: SkillZip Pro Max：弥合自进化智能体从技能压缩到真实计费成本节省之间最后差距

    SkillZip Pro Max: Bridging the Last Gap from Skill Compression to Real Billing Cost Savings for Self-Evolving Agents

    [https://arxiv.org/abs/2612.28833](https://arxiv.org/abs/2612.28833)

    SkillZip Pro MAX 在压缩和组织技能文件时引入推理缓存复用机制，将共享指令移至公共前缀，使 token 的减少真正转化为实际计费成本的节省。

    

    自进化智能体在可复用技能中积累经验教训和异常情况的处理方法。SkillZip 压缩技能内部重复的指令，SkillZip Pro 将该方法扩展到渐进式加载的文件包，同时保留加载路径和公共入口。然而，更少的 token 并不一定意味着更少的真实计费成本。为了将这些 token 的削减转化为服务成本的节省，编译器还必须保留推理缓存可以复用的输入。我们提出 SkillZip Pro MAX，它在 SkillZip Pro 的基础上，在选择如何压缩和组织技能文件时考虑缓存复用。对于每个满足技能要求的选项，它对完整请求进行分词，并计算构建文件及处理其输入的总成本，分别对已缓存和未缓存的 token 计费。私有分支之间共享的指令被移动到公共前缀中，使使用不同分支的请求能够复用已缓存的公共前缀……（摘要原文在此处截断）

    arXiv:2612.28833v1 Announce Type: new  Abstract: Self-evolving agents accumulate lessons and exceptions in reusable skills. SkillZip compresses repeated instructions within a skill, and SkillZip Pro extends this approach to progressively loaded file bundles while preserving loading paths and public entries. However, fewer tokens do not always mean less real billing cost. To turn these token reductions into serving cost savings, a compiler must also preserve input that the inference cache can reuse. We introduce SkillZip Pro MAX, which extends SkillZip Pro by accounting for cache reuse when choosing how to compress and organize skill files. For each option that preserves the skill's requirements, it tokenizes complete requests and calculates the total cost of building the files and processing their inputs, charging cached and uncached tokens separately. Instructions shared by private branches are moved to a common prefix, allowing requests that use different branches to reuse cached com
    
[^101]: ARGO：一种区域-全球联合的区域灵活天气预报方法

    ARGO: A Regional-Global Joint Method for Region-Flexible Weather Forecasting

    [https://arxiv.org/abs/2612.28822](https://arxiv.org/abs/2612.28822)

    ARGO是一种区域-全球联合的区域灵活天气预报方法，通过地理感知位置编码、随机区域采样与全局标记路由器，解决了跨区域泛化和全球信息筛选两大关键难题。

    

    区域天气预报对交通、能源和防灾减灾等众多领域至关重要。现有的数据驱动方法通常直接进行全球预报，或构建针对特定区域定制的天气预报系统。然而，这些范式存在两个关键局限：（1）难以在不同地理位置和空间范围的区域之间进行泛化；（2）难以筛选相关全球信息来指导区域预测。为应对这些挑战，我们提出了ARGO，一种区域-全球联合的区域灵活天气预报方法。为支持具有不同位置和空间范围的区域，ARGO结合了地理感知位置编码、随机区域采样和辅助对齐损失，以学习可迁移的预报模式和兼容的地理表示。为筛选全球信息，全局标记路由器选择相关的邻近和远程标记。

    arXiv:2612.28822v1 Announce Type: new  Abstract: Regional weather forecasting is crucial for many domains such as transportation, energy and disaster prevention. Existing data-driven methods typically perform global forecasting directly or build weather forecasting systems tailored to specific regions. However these paradigms present two key limitations: (1) generalization across regions with different geographical locations and spatial extents, and (2) filtering relevant global information to guide regional prediction. To address these challenges, we propose ARGO, a regional--global joint method for region-flexible weather forecasting. To support regions with varying locations and spatial extents, ARGO combines Geo-aware Position Encoding (GaPE), random regional sampling, and an auxiliary alignment loss to learn transferable forecasting patterns and compatible geographical representations. To filter global information, a Global Token Router (GTR) selects relevant nearby and remote tok
    
[^102]: ARC-AGI-3D：在模拟3D环境中基于抽象目标的任务执行基准测试

    ARC-AGI-3D: Benchmarking Task Execution from Abstract Goals in Simulated 3D Environments

    [https://arxiv.org/abs/2612.28817](https://arxiv.org/abs/2612.28817)

    提出了基于物理的3D基准测试ARC-AGI-3D，通过指令抽象程度与机器人控制方式的双轴设计评估智能体从抽象目标执行任务的能力，最佳智能体仅解决45.8%的任务变体，远低于人类的88%。

    

    智能体在3D环境中通过视觉交互，能多大程度地根据抽象目标执行任务？我们提出了ARC-AGI-3D，这是一个基于物理的基准测试，涵盖12个场景、五个领域和48个任务（L1-L4），沿两个互补轴展开：两级指令抽象程度和两级机器人控制。每个任务在匹配的起始状态和谓词条件下配对标准提示与抽象提示（共96个变体），以探测规则发现、规划、记忆和应急处理能力。在控制轴上，High-Level赛道采用双视角、离散导航和姿态条件交互，并在能量预算约束下隔离认知决策；而Native赛道则提供一个标准化的开放接口，在接触丰富的物理环境中开放基础控制、关节控制、夹爪控制和传感器控制，覆盖五个模拟机器人。在包含十个配置和20名人类的High-Level评估中，表现最佳的智能体解决了45.8%的独立变体（44/96），而人类达到88

    arXiv:2612.28817v1 Announce Type: cross  Abstract: How well can agents execute tasks from abstract goals through visual interaction in 3D environments? We introduce ARC-AGI-3D, a physics-based benchmark spanning 12 scenes, five domains, and 48 tasks (L1-L4) along two complementary axes: two levels of instruction abstraction and two levels of robot control. Each task pairs a standard and an abstract prompt under matched starts and predicates (96 variants), probing rule discovery, planning, memory, and emergencies. Along the control axis, the High-Level track pairs dual views, discrete navigation, and pose-conditioned interact under an energy budget to isolate cognitive decision-making, whereas the Native track provides a standardized open interface exposing base, joint, gripper, and sensor control across five simulated robots under contact-rich physics. In High-Level evaluations across ten configurations and 20 humans, the top agent solves 45.8% of independent variants (44/96) versus 88
    
[^103]: 突破压缩极限：基于可变秩二值分解的低于1比特Conformer模型

    Pushing the Limits of Compression: Sub-1-Bit Conformer via Variable-Rank Binary Decomposition

    [https://arxiv.org/abs/2612.28813](https://arxiv.org/abs/2612.28813)

    本文提出LittleASR混合精度框架，利用基于梯度感知敏感性指标的可变秩二值分解技术，将非关键层压缩至低于1比特，突破了传统量化每参数1比特的结构性下界，在保持识别准确率的同时实现极致内存缩减，便于设备端部署。

    

    尽管Conformer-Transducer架构提供了最先进的自动语音识别（ASR）性能，但其过大的内存占用成为设备端部署的瓶颈。传统的整数量化从根本上受限于离散网格，对每个参数施加了1比特的结构性下界。为应对这一挑战，我们提出了LittleASR，一个基于可变秩二值分解的混合精度框架。在梯度感知敏感性指标的指导下，LittleASR识别并将非关键层压缩至低于1比特的范围，将压缩极限推向标准量化边界之外，同时在极致内存缩减与识别准确率之间保持了良好的平衡。

    arXiv:2612.28813v1 Announce Type: new  Abstract: While Conformer-Transducers offer state-of-the-art ASR performance, their excessive memory footprints create a bottleneck for on-device deployment. Conventional integer quantization is fundamentally constrained by a discrete grid, imposing a structural lower bound of 1 bit per parameter. To address this challenge, we propose LittleASR, a mixed-precision framework based on variable-rank binary decomposition. Guided by a gradient-aware sensitivity metric, LittleASR identifies and compresses non-critical layers to the sub-1-bit regime, pushing the limits of compression beyond the boundaries of standard quantization while maintaining a favorable trade-off between extreme memory reduction and recognition accuracy.
    
[^104]: Flow-Lag：面向安全流策略的敏感性感知原始-对偶优化

    Flow-Lag: Sensitivity-Aware Primal-Dual Optimization for Safe Flow Policies

    [https://arxiv.org/abs/2612.28806](https://arxiv.org/abs/2612.28806)

    该论文提出Flow-Lag方法，通过敏感性感知的原始-对偶优化，解决流策略优化中代理目标与端点策略不匹配所导致的安全约束校正失效问题。

    

    基于流的策略能够表示富有表现力的动作分布，近年来在强化学习中展现出了强大的性能。然而，如何对基于流的策略实施安全约束仍然是一个具有挑战性的问题。大多数流策略优化方法优化的是定义在内部流过程上的代理目标，例如流匹配或路径空间目标，而不是直接优化实际部署的端点策略。这造成了代理-端点不匹配问题：策略是通过代理目标进行优化的，而安全性最终却由在环境中执行的端点动作所决定。我们证明了这种不匹配会显著削弱原始-对偶强化学习中的安全校正能力。具体而言，增大拉格朗日乘子可能导致流策略发生大幅变化，却只能带来有限的成本降低。为解决这一问题，我们提出了Flow-Lag，一种敏感性感知的原始-对偶（摘要在此处截断）

    arXiv:2612.28806v1 Announce Type: new  Abstract: Flow-based policies can represent expressive action distributions and have recently shown strong performance in reinforcement learning. However, enforcing safety constraints for flow-based policies remains challenging. Most flow-policy optimization methods optimize surrogate objectives defined over the internal flow process, such as flow-matching or path-space objectives, rather than the deployed endpoint policy directly. This creates a surrogate-endpoint mismatch in which the policy is optimized using surrogate objectives, while safety is ultimately determined by the endpoint actions executed in the environment. We show that this mismatch can substantially weaken safety correction in primal-dual reinforcement learning. Specifically, increasing the Lagrange multiplier can induce substantial changes in the flow policy while yielding only limited reductions in cost. To address this issue, we propose Flow-Lag, a sensitivity-aware primal-dua
    
[^105]: 基于修辞结构理论的语篇级水印技术

    Discourse-Level Watermarking using Rhetorical Structure Theory

    [https://arxiv.org/abs/2612.28797](https://arxiv.org/abs/2612.28797)

    提出了首个基于修辞结构理论的语篇级水印框架，利用修辞关系及其层级结构（而非词汇选择）作为水印信号载体，以无需访问模型内部的黑盒提示方式实现，显著增强了对改写等语义保持攻击的鲁棒性。

    

    大语言模型（LLM）生成的文本越来越难以与人类写作区分开来。然而，许多现有的文本水印方案在面对改写（paraphrasing）及其他保持语义不变的文本变换时仍然脆弱。为解决这一局限，据我们所知，我们提出了首个基于修辞结构理论的语篇级水印框架。该方法不依赖于词汇选择，而是利用修辞关系及其层级组织作为水印信号的载体。我们将该方法实现为一种基于提示词的黑盒流水线，无需访问模型内部结构，可直接应用于现成的大语言模型。我们在多个数据集和文本生成设置下评估了其有效性与鲁棒性。实验结果表明，在改写之前，该方法展现出具有竞争力的检测性能，真阳性率达到97–99%（摘要在此处被截断）。

    arXiv:2612.28797v1 Announce Type: new  Abstract: Large language model (LLM) generated text is increasingly difficult to distinguish from human writing. However, many existing text watermarking schemes remain vulnerable to paraphrasing and other meaning-preserving transformations. To address this limitation, we propose, to the best of our knowledge, the first discourse-level watermarking framework grounded in Rhetorical Structure Theory (RST). Rather than relying on lexical choices, our approach exploits rhetorical relations and their hierarchical organisation as a carrier of watermarking signals.   We realise the approach as a prompt-based, black-box pipeline that requires no access to model internals and can be applied to off-the-shelf LLMs. We evaluate its effectiveness and robustness across multiple datasets and text generation settings. Experimental results demonstrate competitive detection performance prior to paraphrasing, with true positive rates of 97-99% at a false positive ra
    
[^106]: ITSM中SLA违规与解决时间的预测：多任务学习与时间分箱

    Prediction of SLA Violation and Resolution Time in ITSM: Multi-Task Learning and Time Binning

    [https://arxiv.org/abs/2612.28790](https://arxiv.org/abs/2612.28790)

    该研究将MMoTE多任务模型与双重嵌入架构相结合，并引入时间分箱方法，实现了对ITSM工单SLA违规的有效预测，并通过将解决时间转化为三分类任务获得了更稳定的预测结果。

    

    ITSM工单包含文本、分类和数值数据相结合的异构信息。在本研究中，我们研究了利用真实数据来预测工单的SLA违规情况及工单解决时间。我们将MMoTE多任务模型适配到我们的应用场景中，并将其与双重嵌入架构相结合，随后研究了时间分箱对时间预测的影响。最后，我们在来自我们ITSM平台的两个真实数据集上评估了所提出的方法。结果表明，该模型在SLA违规预测中达到了0.77和0.78的加权F1分数。虽然精确的解决时间回归仍然困难，但将解决时间重新表述为三分类问题能提供更稳定的结果，在最终架构对比中达到了0.73和0.70的加权F1分数。总体而言，这些结果展示了将语义特征与结构化特征同运营相关的预测目标相结合的潜力。

    arXiv:2612.28790v1 Announce Type: new  Abstract: ITSM tickets contain heterogeneous information combining textual, categorical, and numerical data. In this study, we investigate the use of real data to predict SLA violations and ticket resolution time of tickets. We adapt the MMoTE multi-task model to our use case and combine it with Dual Embedding Architecture, then we study the impact of time binning to time predection. Finally we evaluate the proposed approach on two real-world datasets from our ITSM platform. Results show that the model achieves Weighted F1 scores of 0.77 and 0.78 for SLA violation prediction. While exact resolution-time regression remains difficult, reformulating resolution time as a three-class classification problem provides more stable results, achieving Weighted F1 scores of 0.73 and 0.70 in the final architecture comparison. Overall, the results demonstrate the potential of combining semantic and structured features with operationally relevant prediction obje
    
[^107]: KeySpec：基于中频谱编码与注意力中继的开放权重大语言模型中权重内化双密钥隐蔽信道

    KeySpec: Weight-Internalized Dual-Key Covert Channels in Open-Weight LLMs via Mid-Spectrum Coding and Attention Relay

    [https://arxiv.org/abs/2612.28786](https://arxiv.org/abs/2612.28786)

    KeySpec通过冻结中间层MLP并训练秩8注意力中继，将双密钥隐蔽信道直接编译进开放权重LLM的纯权重中，无需采样器钩子或提示访问即可实现87.3%的20比特盲恢复率，且基本不损害模型推理能力。

    

    arXiv:2612.28786v1 公告类型：新 摘要：多比特LLM水印与语言隐写术依赖于采样器钩子，而当开放权重模型以纯参数形式发布时，这些钩子便会消失。以往的权重内化方法要么嵌入零比特指纹，要么使用逐词元词表桶，这些方法在盲门控下失效、损害推理能力、在模型编辑下崩溃，且会触发神经分类器的检测。我们提出KeySpec，一种编译进纯FP16/BF16权重、无需任何钩子的双密钥隐蔽信道。KeySpec将发送方授权（κ_tx）与盲频谱解码（κ_rx）分离，冻结中间层MLP作为参数精简的分区，并训练秩为8的中间注意力，在平滑熵门控下跨636个词元中继经里德-所罗门编码的哈达玛符号。借助一个冻结的[BOS]代理词元且无需提示访问，KeySpec在Qwen2.5-7B上实现了87.3%的门控20比特恢复率（中文97.1%，英文65.2%；宏平均81.2%；0/250误报率），在短答案任务上与基础模型精度持平，长答案任务仅有轻微下降。

    arXiv:2612.28786v1 Announce Type: new  Abstract: Multi-bit LLM watermarking and linguistic steganography rely on sampler hooks that vanish when open-weight checkpoints ship as plain parameters. Prior weight-internalized methods embed zero-bit fingerprints or per-token vocabulary buckets that fail blind gating, hurt reasoning, break under edits, and trigger neural classifiers. We present KeySpec, a dual-key covert channel compiled into plain FP16/BF16 weights with zero hooks. KeySpec separates sender authorization ($\kappa_{\mathrm{tx}}$) from blind spectral decoding ($\kappa_{\mathrm{rx}}$), freezes middle-layer MLPs as a parameter-parsimonious partition, and trains rank-8 middle attention to relay Reed-Solomon-coded Hadamard symbols across 636 tokens under smooth entropy gating. With one frozen [BOS] proxy and no prompt access, KeySpec on Qwen2.5-7B reaches 87.3% gated 20-bit recovery (97.1% ZH, 65.2% EN; macro 81.2%; 0/250 FPR), matches short-answer base accuracy with a minor long-co
    
[^108]: 无损但无意义：多智能体大语言模型中潜在通信的诊断方法

    Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs

    [https://arxiv.org/abs/2612.28783](https://arxiv.org/abs/2612.28783)

    该论文提出潜在通道效用（LCU）诊断框架，以“香农无损并不等于可用信息”为核心原则，从因果消融、可解码性和注意力利用率三个探测角度系统检验多智能体大语言模型间潜在通信（KV 缓存、隐藏状态等）的真实效用，揭示其“无损却可能无意义”的本质。

    

    arXiv:2612.28783v1 公告类型：新论文 摘要：越来越多的研究工作让大语言模型（LLM）智能体通过潜在信号（如 KV 缓存、隐藏状态、嵌入向量或融合缓存）而非文本进行通信，并报告了相比基于文本的多智能体系统（MAS）和单一智能体的大幅速度提升与准确率增益。这一论证依赖于一种“无损”直觉：传递连续状态能够保留文本序列化所丢弃的信息，因此应当可以摆脱语言的信息瓶颈。我们追问：在匹配配置下，潜在通信是否真的能换来准确率提升。我们以一个可复用的诊断工具来回答这一问题——潜在通道效用（LCU），它通过 𝒱-可用信息 的视角读取三种探测手段（因果消融、可解码性与注意力利用率），并配套一条使上述直觉变得精确的简短原则：香农无损并不意味着可用信息。在四种通道类型、两个模型家族和七个任务上，LCU 揭示……（原文摘要至此被截断）

    arXiv:2612.28783v1 Announce Type: new  Abstract: A growing line of work lets large language model (LLM) agents communicate through latent signals such as KV-caches, hidden states, embeddings, or fused caches, rather than text, reporting large speedups and accuracy gains over text-based multi-agent systems (MAS) and single agents. The case rests on a "lossless" intuition: passing continuous state preserves information that text serialization discards, so it should escape the information bottleneck of language. We ask whether, under matched configurations, latent communication actually buys accuracy. We answer with a reusable diagnostic, Latent Channel Utility (LCU), which reads three probes (causal ablation, decodability, and attention utilization) through a $\mathcal{V}$-usable-information lens, together with a short principle that makes the intuition precise: Shannon-losslessness does not imply usable information. Across four channel types, two model families, and seven tasks, LCU rev
    
[^109]: 超越二元选择：面向音视频测试时自适应的模糊粒度路由

    Beyond Binary Selection: Fuzzy Granular Routing for Audio-Visual Test-Time Adaptation

    [https://arxiv.org/abs/2612.28781](https://arxiv.org/abs/2612.28781)

    提出无源的模糊粒度路由（FGR）方法，通过弱强增强视图间的一致性将无标签样本分级处理——可靠样本引导证据对齐、中等样本温和熵锐化、不确定样本促进多样性——并借助逆风险控制器与信任底线机制在线平衡各目标并保障稳定性，仅微调约 1.1% 的骨干参数即可完成音视频测试时自适应。

    

    在音视频测试时自适应中，模型可能会对由受损模态驱动的预测赋予较高置信度。最小化熵会强化这种错误，而丢弃所有不确定的预测则会浪费关于批次中类别分布的信息。我们提出模糊粒度路由，这是一种无源方法，利用弱增强视图与强增强视图之间的一致性来决定每个无标签样本如何为自适应做出贡献。可靠样本引导证据对齐，中等可靠样本接受温和的熵锐化，而不确定样本则促进批次内的多样性。一个逆风险控制器在线平衡这些目标，同时当可靠样本持续稀缺时，信任底线机制会恢复源参数并暂停进一步更新。FGR 仅自适应第一个融合块的查询、键和值投影，约占骨干网络的 1.1%，并保持推理图不变。

    arXiv:2612.28781v1 Announce Type: new  Abstract: In audio-visual test-time adaptation, a model can assign high confidence to a prediction driven by a corrupted modality. Minimizing entropy can reinforce that error, while discarding every uncertain prediction wastes information about the distribution of classes in a batch. We propose Fuzzy Granular Routing (FGR), a source-free method that uses agreement between weakly and strongly augmented views to decide how each unlabeled example contributes to adaptation. Reliable examples guide evidential alignment, moderately reliable ones receive gentle entropy sharpening, and uncertain ones encourage diversity across the batch. An inverse-risk controller balances these objectives online, while a trust floor restores the source parameters and suspends further updates when reliable examples remain scarce. FGR adapts only the query, key, and value projections of the first fusion block, about 1.1% of the backbone, and leaves the inference graph unch
    
[^110]: 权重并不足够：权重空间LoRA后门检测衡量的是训练分布，而非后门

    Weights Aren not Enough: Weight-Space LoRA Backdoor Detection Measures Training Distribution, Not Backdoors

    [https://arxiv.org/abs/2612.28778](https://arxiv.org/abs/2612.28778)

    本文审计了一个权重空间LoRA后门检测器，发现其看似完美的检测分数实际反映的是训练强度而非真实的后门功能——在400个被投毒的适配器中仅15%表现出可靠后门行为，而检测器对有效后门的识别率仅为40%。

    

    诸如Hugging Face等公共平台托管着大量来自未经验证来源的低秩适配器（LoRA），这引发了安全担忧。带有后门的适配器在隐藏触发器出现之前表现正常，一旦触发器出现就会产生攻击者选定的输出。权重空间检测器可以在不执行适配器的情况下识别此类适配器。我们审计的该检测器在三个基础模型上实现了受试者工作特征曲线下面积（AUC）为1.00且零误报的成绩。然而，其基准测试并未验证这些后门是否真正有效。我们以更高的投毒率复现了投毒过程，训练了400个适配器，并在触发提示词上评估它们的行为。结果只有60个（15%）表现出可靠的后门行为。尽管该检测器标记了280个适配器（70%），但在60个有效后门中它仅识别出24个（40%），这表明其分数反映的是训练强度而非后门功能。我们进一步评估了两个检测（原文摘要在此处被截断）。

    arXiv:2612.28778v1 Announce Type: cross  Abstract: Public hubs such as Hugging Face host numerous low-rank adaptation (LoRA) adapters from unverified sources, raising security concerns. Backdoored adapters behave normally until a hidden trigger appears, producing an attacker-selected output. Weight-space detectors identify such adapters without executing them. The detector we audit achieves an area under the receiver operating characteristic curve (AUC) of 1.00 with zero false positives across three base models. However, its benchmark does not verify whether the backdoors actually work. We reproduce the poisoning procedure at a higher poison rate, train 400 adapters, and evaluate their behavior on triggered prompts. Only 60 (15%) exhibit reliable backdoor behavior. Although the detector flags 280 adapters (70%), it identifies only 24 of the 60 working backdoors (40%), suggesting that its scores reflect training intensity rather than backdoor functionality. We further evaluate two detec
    
[^111]: Pine Voice 1.0：面向复杂任务的实时推理

    Pine Voice 1.0: Real-Time Reasoning for Complex Tasks

    [https://arxiv.org/abs/2612.28768](https://arxiv.org/abs/2612.28768)

    Pine Voice 1.0 是由 Pine Live-R1 模型驱动的语音智能体，通过自适应交错推理、语音回复、工具调用与语音控制，在不等待整个任务完成的情况下推进对话决策，实现了推理与低延迟（0.75秒）的平衡，并在谈判基准 pine-negotiate 上以 85.2% 的准确率超越最强基线 9.6 个百分点。

    

    复杂的口语任务要求智能体在保持对话流畅进行的同时，对目标、约束条件和行动进行推理。我们提出了 Pine Voice 1.0，这是一个已部署的语音智能体，由 Pine Live-R1 模型驱动，该模型能够自适应地交错进行推理、语音回复、工具调用和语音控制。通过选择这些内容块的顺序和长度，模型无需等待整个任务解决完毕，即可朝着下一个对话决策进行推理。这种设计实现了推理能力与响应速度之间的平衡。我们还介绍了 pine-negotiate，这是一个基于真实世界谈判案例构建的基准测试，并以任务成功率作为评估标准。Pine Voice 达到了 85.2% 的准确率，比评估的最强基线高出 9.6 个百分点，同时首次音频输出的中位延迟仅为 0.75 秒。它在 $\tau$-voice 1.0 上也达到了 87.3% 的通过率。本报告介绍了 Pine Live-R1 的技术细节，以及它如何支持生产级别的实时应用。

    arXiv:2612.28768v1 Announce Type: new  Abstract: Complex spoken tasks require agents to reason about goals, constraints, and actions while keeping the conversation moving. We present Pine Voice 1.0, a deployed voice agent powered by Pine Live-R1, a model that adaptively interleaves reasoning, spoken responses, tool calls, and speech control. By choosing the order and length of these chunks, the model reasons toward the next conversational decision without waiting to resolve the entire task. This design enables a balance between reasoning and responsiveness. We also introduce pine-negotiate, a benchmark crafted from real-world negotiation cases and evaluated by task success. Pine Voice achieves 85.2% accuracy, exceeding the strongest evaluated baseline by 9.6 percentage points, with a median latency of 0.75 seconds to first audio. It also achieves an 87.3% pass rate on $\tau$-voice 1.0. This report presents the technical details of Pine Live-R1 and how it supports production-ready real-
    
[^112]: MosaicPFN：面向智能体世界建模的行为算子表

    MosaicPFN: Behavioral Operator Tables for Agent World Modeling

    [https://arxiv.org/abs/2612.28765](https://arxiv.org/abs/2612.28765)

    提出MosaicPFN——一个在合成交互对象系统上预训练的先验数据拟合网络，可在单次前向传播中将局部规则表示为行为算子表并预测其缺失行，同时推断对象间的影响关系及各自遵循的规则，从而实现智能体世界建模。

    

    交互式智能体需要这样的环境模型：能够预测动作如何改变部分可观测的世界、推断支配每个对象的规则，并在新布局中复用这些规则。一个程序可以解释单一布局中的交互，却无法将每个对象的规则与其同其他对象的连接区分开来。当状态、输入和输出均为有限时，我们可以将局部规则表示为一个等价的查找表，该表以对象的当前状态和输入为索引。于是，推断规则就等价于从部分轨迹中预测该行为算子表的缺失行。我们提出 MosaicPFN（面向机制的系统分析与上下文内组合），这是一个在合成的交互对象系统上预训练的先验数据拟合网络。在单次前向传播中，这个冻结的网络在预测缺失观测值和表行的同时，还推断出哪些对象相互影响以及每个对象遵循哪张表。在16个前向基准测试中……（原文摘要在此处截断）

    arXiv:2612.28765v1 Announce Type: new  Abstract: Interactive agents need environment models that predict how actions change a partially observed world, infer the rule governing each object, and reuse those rules in new layouts. A program can explain interactions in one layout without separating each object's rule from its connections to other objects. When states, inputs, and outputs are finite, we can express the local rule as an equivalent lookup table indexed by the object's current state and input. Inferring the rule then amounts to predicting the missing rows of this behavioral operator table from a partial trace. We introduce MosaicPFN (Mechanism-Oriented System Analysis and In-Context Composition), a prior-data fitted network pretrained on synthetic systems of interacting objects. In one forward pass, the frozen network predicts missing observations and table rows while inferring which objects influence one another and which table each object follows. Across 16 forward benchmark
    
[^113]: 大语言模型的商业未来：通过基于广告的变现实现收入多元化

    The Commercial Future of Large Language Models: Revenue Diversification through Advertising-Based Monetization

    [https://arxiv.org/abs/2612.28760](https://arxiv.org/abs/2612.28760)

    本研究构建了涵盖五大类十二种收入模型的LLM变现分类体系，并利用基于代理的仿真模型评估了广告作为补充性收入来源在多元化变现策略中的经济效果。

    

    大语言模型（LLM）的快速普及为AI赋能的服务创造了新机遇，同时也引发了人们对其经济可持续性的重要关切。随着竞争加剧且部署成本居高不下，服务提供商必须制定能够在保持用户参与度的同时产生可持续收入的变现策略。广告为补贴用户使用成本、以及在订阅制和按量计费之外实现收入多元化提供了机会。本研究从收益管理的视角考察了LLM生态系统中的基于广告的变现模式，并做出了三项贡献：首先，构建了一个将十二种收入模型归为五大类的分类体系；其次，考察了广告作为多元化变现组合中补充性收入来源的战略角色；第三，引入了一个基于代理（agent-based）的仿真模型，用于评估基于广告的变现所带来的经济后果。

    arXiv:2612.28760v1 Announce Type: new  Abstract: The rapid adoption of large language models (LLMs) has created new opportunities for AI-enabled services while raising important concerns about their economic sustainability. As competition intensifies and deployment costs remain substantial, providers must develop monetization strategies that generate sustainable revenues while maintaining user engagement. Advertising offers an opportunity to subsidize user access and diversify revenues beyond subscriptions and usage-based pricing. This study examines advertising-based monetization in LLM ecosystems from a revenue management perspective. It makes three contributions. First, it develops a taxonomy of twelve revenue models grouped into five categories. Second, it examines the strategic role of advertising as a complementary revenue source within diversified monetization portfolios. Third, it introduces an agent-based simulation model to evaluate the economic consequences of advertising-ba
    
[^114]: 额外的智能体能带来什么？单智能体与多智能体系统的受控比较

    What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems

    [https://arxiv.org/abs/2612.28759](https://arxiv.org/abs/2612.28759)

    在最新的大模型上，经过优化的单智能体系统在各项基准测试中持平或超越多智能体系统，且成本和延迟更低，表明多智能体架构在当前模型上未必带来优势。

    

    开发者应该优化单智能体系统（SAS）还是构建多智能体系统（MAS）？直觉上，额外的智能体通过专门化的工作流程和独立的上下文窗口，应当能够通过扩展测试时计算、分解子任务以及避免上下文污染来提升性能；我们探究一个经过优化的SAS能否在现代模型骨干上达到这些收益。我们使用Claude Sonnet 4.6和5、Gemini 3.8 Flash以及Qwen3-235B，在推理、业务自动化、文档研究和软件工程任务上对优化后的SAS与MAS进行了比较。在所测试的最新模型（Sonnet 5和Gemini 3.8 Flash）上，SAS在所有基准测试中持平或超越了每一个MAS，且通常成本更低（最多便宜三倍），中位延迟最多降低三倍。事实上，当优化器可以构建两者中的任意一种时，它会探索两种方案，但通常最终返回SAS，因为SAS候选方案得分最高。更普遍地说，在这些模型上，没有任何MAS能够超越……（摘要在此处被截断）

    arXiv:2612.28759v1 Announce Type: new  Abstract: Should developers optimize a single-agent system (SAS) or build a multi-agent system (MAS)? Intuition suggests that additional agents, through specialized workflows and separate context windows, should improve performance by scaling test-time compute, dividing subtasks, and avoiding context contamination; we ask whether an optimized SAS can match those gains on modern backbones. We compare optimized SAS and MAS across reasoning, business automation, document research, and software engineering tasks with Claude Sonnet 4.6 and 5, Gemini 3.8 Flash, and Qwen3-235B. With the newest models tested (Sonnet 5 and Gemini 3.8 Flash), SAS match or beat every MAS across our benchmarks, usually at lower cost (up to three times cheaper) and up to three times lower median latency. In fact, when an optimizer can build either, it explores both but usually returns a SAS, as SAS candidates score best. More generally, on these models, no MAS outperforms runn
    
[^115]: FlowShard：打破GPU图搜索中的串行化瓶颈

    FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search

    [https://arxiv.org/abs/2612.28755](https://arxiv.org/abs/2612.28755)

    FlowShard提出了一种CTA本地、warp分片的候选流架构，通过在访问状态认领之前执行流控制，并将候选工作分散到多条独立的短插入路径上，从而打破了GPU图ANN搜索中的串行化瓶颈。

    

    基于GPU图的近似最近邻搜索（ANNS）在邻居扩展和距离计算中蕴含着丰富的并行性，但其每个查询的搜索循环往往受限于有状态的候选管理。生成的候选必须认领查询本地的已访问状态，而有潜力的候选必须更新控制后续扩展的有序前沿（frontier）。这两条路径引入了频繁的串行化瓶颈，这是传统以距离为中心的GPU并行方法所无法解决的。我们提出了FlowShard，一种CTA本地、warp分片的候选流架构，它在访问状态认领之前先执行流控制，并将幸存的工作分配到由warp分片和lane所拥有的独立状态路径上。FlowShard在单个查询CTA内执行warp并行流控制测试、均衡的精确距离评估以及分片本地的frontier维护。活跃窗口和延迟窗口将一个集中式的有序前沿转变为多条短的、分阶段的插入路径。在八个（数据集上的实验表明……）

    arXiv:2612.28755v1 Announce Type: cross  Abstract: GPU graph-based ANNS exposes abundant parallelism in neighbor expansion and distance computation, but its per-query search loop is often limited by stateful candidate management. Generated candidates must claim query-local visited state, and promising candidates must update an ordered frontier that controls future expansion. These two paths introduce frequent serialization bottlenecks that conventional distance-centric GPU parallelism cannot solve. We present FlowShard, a CTA-local warp-sharded candidate-flow architecture that applies flow control before visited claiming and distributes the surviving work across independent state paths owned by warp shards and lanes. FlowShard performs warp-parallel flow-control testing, balanced exact-distance evaluation, and shard-local frontier maintenance within one query CTA. Active and deferred windows turn one centralized ordered frontier into multiple short, staged insertion paths. Across eight
    
[^116]: 当分割塑造解释：行政文档图像分类中LIME可靠性的初步研究

    When Segmentation Shapes Explanation: A Preliminary Study of LIME Reliability in Administrative Document Image Classification

    [https://arxiv.org/abs/2612.28747](https://arxiv.org/abs/2612.28747)

    该研究通过受控实验系统考察了LIME在行政文档图像分类中的各设计选择对解释可靠性的影响，发现分割方式影响最大，且粗糙网格和基于OCR的分割能以更少扰动获得更稳定的解释。

    

    局部事后解释被广泛用于解释深度文档分类器，但其可靠性取决于很少被联合考察的设计选择。我们在RVL-CDIP数据集上使用ResNet-50分类器，对LIME开展了受控实证研究，考察了分割方式、掩码基线、距离函数、核宽度、模型输出和扰动预算等因素。我们通过一致性、正确性和局部保真度等属性来评估解释质量。分割通过定义可解释表示及其维度，强烈影响解释的稳定性，而扰动预算则决定代理估计的变异性。与更精细的超像素或混合分割相比，粗糙网格和基于OCR的表示能以更少的扰动实现稳定的解释。OCR衍生的区域还与文档文本对齐，尽管其观察到的优势部分反映了较低的维度，而非仅仅是语义结构本身。

    arXiv:2612.28747v1 Announce Type: cross  Abstract: Local post-hoc explanations are widely used to interpret deep document classifiers, yet their reliability depends on design choices rarely examined jointly. We present a controlled empirical study of LIME on RVL-CDIP using a ResNet-50 classifier, investigating segmentation, masking baseline, distance function, kernel width, model output, and perturbation budget. We evaluate explanations through consistency, correctness, and local fidelity properties. Segmentation strongly affects stability by defining the interpretable representation and its dimensionality, while the perturbation budget governs the variability of surrogate estimates. Coarse grids and OCR-based representations achieve stable explanations with fewer perturbations than finer superpixel or hybrid segmentations. OCR-derived regions additionally align with document text, although their observed advantage partly reflects lower dimensionality rather than semantic structure alo
    
[^117]: 从街景到地球：基于地球嵌入场的图像地理定位

    Street to Earth: Image Geo-localization with Earth Embedding Fields

    [https://arxiv.org/abs/2612.28734](https://arxiv.org/abs/2612.28734)

    该论文提出了S2EGL新任务，利用卫星观测生成的密集地球嵌入场对街景图像进行地理定位，避免了传统参考图库收集、存储和更新成本高的问题。

    

    图像地理定位通常被表述为针对带地理参考的地面图像、航空影像或渲染地图的检索任务。然而，此类参考图库的收集、存储、更新以及扩展至密集地理覆盖范围的成本较高。近期的地球观测基础模型提供了一种更简单的参考来源：广泛可用的卫星观测数据被转换为以位置为索引、紧凑且预先计算的嵌入场，这些嵌入场易于更新，并蕴含丰富的自然与人造环境语义。我们提出了街景到地球嵌入地理定位任务（S2EGL），这是一种利用密集地球嵌入场对街景图像进行定位的任务设定。为支持系统性评估，我们将多城市街景数据与多种地球嵌入源进行对齐，并针对带标签图库检索和密集城市尺度搜索两种场景分别设计了方法。我们进一步对视觉基础模型与地球嵌入模型的组合进行了基准测试。

    arXiv:2612.28734v1 Announce Type: cross  Abstract: Image geo-localization is commonly formulated as retrieval against geo-referenced ground-level images, aerial imagery, or rendered maps. However, such reference galleries can be costly to collect, store, update, and scale to dense geographic coverage. Recent Earth observation foundation models offer a simpler reference source: broadly available satellite observations are transformed into location-indexed, compact, precomputed embedding fields which are easy to update and rich in natural and built-environment semantics. We formulate Street-view to Earth-embedding Geo-Localization (S2EGL), a task setting that localizes street-view images against dense Earth embedding fields. To support systematic evaluation, we align multi-city street-view data with several Earth embedding sources and design approaches for both labeled-gallery retrieval and dense city-scale search. We further benchmark combinations of visual foundation models and Earth e
    
[^118]: LAM-MathDiag：面向数学教育中基于证据的错误诊断的大型多模态模型

    LAM-MathDiag: A Large Multimodal Model for Evidence-Grounded Error Diagnosis in Math Education

    [https://arxiv.org/abs/2612.28730](https://arxiv.org/abs/2612.28730)

    本文提出了面向数学教育错误诊断的27B多模态模型LAM-MathDiag，并配套构建了六维18项标准的PRECDU评估框架与包含1,419份真实K-12学生作业的MathTrace基准，通过证据优先微调和本地化验证的强化学习，实现了基于手写证据的可验证错误定位与针对性教学反馈。

    

    多模态数学错误诊断与教学反馈对前沿大型语言模型而言仍具挑战性：尽管现有模型具备较强的解题准确率，但它们难以将错误定位落实到可见的手写作答与图表证据上、难以提供针对性的补救指导，也难以接受可验证的教学评估。为填补这些空白，我们提出了 PRECDU——一个包含六个维度、18 项评分标准并设有满分门槛的评估框架；MathTrace——一个包含 1,419 份真实 K-12 学生作业提交的多模态基准数据集；以及 LAM-MathDiag——一个专门用于数学错误诊断的 27B 多模态模型。LAM-MathDiag 结合了 Evidence-First SFT（证据优先的监督微调）以建立基于事实的五字段诊断模式；HG-PRECDU-GRPO 通过本地符号验证与评分标准验证（无需外部 API）来强化双重校验和可迁移的预防规则；以及 Harness-in-the-Loop Data RSI 在离线状态下挖掘并修复残余错误……（原文摘要在此处截断）

    arXiv:2612.28730v1 Announce Type: new  Abstract: Multimodal mathematical error diagnosis and instructional feedback remain challenging for frontier large language models: despite strong problem-solving accuracy, existing models struggle to ground error localization in visible handwritten work and diagrams, deliver targeted remediation, and undergo verifiable pedagogical evaluation. To address these gaps, we introduce PRECDU, a six-dimension, 18-criterion evaluation framework with full-score gates; MathTrace, a multimodal benchmark of 1,419 real-world K-12 student submissions; and LAM-MathDiag, a 27B multimodal model specialized for mathematical error diagnosis. LAM-MathDiag combines Evidence-First SFT to establish a fact-anchored five-field diagnostic schema, HG-PRECDU-GRPO to strengthen dual verification and transferable prevention rules via local symbolic and rubric verification without external APIs, and Harness-in-the-Loop Data RSI to mine and repair residual failures offline befor
    
[^119]: RAC-Nav：在动态人类环境中对社交机器人导航进行基准测试与改进

    RAC-Nav: Benchmarking and Improving Social Robot Navigation in Dynamic Human Environments

    [https://arxiv.org/abs/2612.28726](https://arxiv.org/abs/2612.28726)

    提出RAC-Nav框架（包含闭环基准RAC-NavBench与实时安全框架RAC-Harness），首次从“到达、避撞、守规”三个维度全面评估社交机器人导航，揭示前沿大模型虽到达率高但安全到达率极低（如VLN仅12.5%），并据此改进机器人在动态人群环境中的导航能力。

    

    在人群中导航需要到达目标、避开行人并遵守空间规则，然而传统的到达率指标仅能衡量第一点。我们提出了RAC-Nav（到达、避开、遵守），将闭环基准测试（RAC-NavBench）与实时安全框架（RAC-Harness）相结合。RAC-NavBench涵盖32个室内、室外和过渡场景（1,701,012平方米）、269条路线（15.8公里），以及1,614个PointGoal和视觉语言导航（VLN）任务，跨越三种嵌套的人群密度水平。对25个专用策略、两个开源视觉语言模型、四个前沿大语言模型（LLM）以及人类遥操作进行评估，在配对子集上得出三项发现：（I）尽管规则遵守率较高，人群仍导致安全到达率崩溃：使用局部规划器时，前沿LLM在中等人群中的PointGoal和VLN平均到达率分别为78.1%和61.7%，但仅有21.1%和12.5%能在机器人不主动接触的情况下到达（SafeSR），落后于人类VLN表现（28.1%）。（II）委派……（原摘要在此处截断，后续内容缺失）

    arXiv:2612.28726v1 Announce Type: cross  Abstract: Navigating among people requires reaching goals, avoiding pedestrians, and obeying spatial rules, yet arrival rates capture only the first. We introduce RAC-Nav (Reach, Avoid, Comply), combining a closed-loop benchmark (RAC-NavBench) with a real-time safety harness (RAC-Harness). RAC-NavBench spans 32 indoor, outdoor, and transitional scenes (1,701,012 m$^2$), 269 routes (15.8 km), and 1,614 PointGoal and vision-and-language navigation (VLN) episodes across three nested crowd loads. Evaluating 25 specialized policies, two open-source vision-language models, four frontier large language models (LLMs), and human teleoperation yields three findings on the paired subset. (I) Crowds collapse safe arrivals despite high compliance: with a local planner, frontier LLMs average 78.1% PointGoal and 61.7% VLN arrival in moderate crowds, yet only 21.1% and 12.5% arrive without robot-initiated contact (SafeSR), trailing human VLN (28.1%). (II) Deleg
    
[^120]: 通过无滚动重新归因缓解智能体强化学习中的早期轮次信用失败

    Mitigating Early-Turn Credit Failure in Agentic RL via Rollout-Free Reattribution

    [https://arxiv.org/abs/2612.28717](https://arxiv.org/abs/2612.28717)

    该论文从理论和实证上揭示了无评论家智能体强化学习方法中的早期轮次信用失败问题，并提出无滚动重新归因方法来缓解此问题，使关键早期动作获得可靠的学习信号。

    

    长程能力对于大语言模型智能体解决需要迭代工具使用和多步交互的复杂任务至关重要。强化学习是训练此类智能体的主流范式，其通常不提供中间奖励，仅通过终端奖励来反映任务成功与否。从这种稀疏反馈中学习需要轮次级别的信用分配，以估计每个动作对结果的贡献，从而确定其学习信号。在本工作中，我们从理论和实证两个层面证明，当前的无评论家（critic-free）方法存在早期轮次信用失败问题，即在早期轮次产生不可靠的信用估计。在这些轮次中，蒙特卡洛估计被采样噪声所主导，而基于最终结果的代理方法则受到早期动作与结果之间联系薄弱的困扰。因此，那些塑造后续轨迹的关键早期动作只能获得较弱的学习信号，限制了训练的有效性。

    arXiv:2612.28717v1 Announce Type: cross  Abstract: Long-horizon capabilities are essential for LLM agents to solve complex tasks that require iterative tool use and multi-step interaction. Reinforcement learning, the predominant training paradigm for such agents, typically provides no intermediate rewards and reveals success only through a terminal reward. Learning from this sparse feedback requires turn-level credit assignment to estimate how each action contributes to the outcome and therefore determine its learning signal. In this work, we show theoretically and empirically that current critic-free methods suffer from early-turn credit failure, yielding unreliable credit in early turns. At these turns, Monte Carlo estimates are dominated by sampling noise, while final-outcome surrogate methods suffer from the weak connection between early actions and the outcome. Consequently, crucial early actions that shape the subsequent trajectory receive weak learning signals, limiting effectiv
    
[^121]: 估计量对齐的自然语言假设发现：探究机器学习社区所认可的贡献

    Estimand-Aligned Natural-Language Hypothesis Discovery: Probing What the ML Community Recognizes as a Contribution

    [https://arxiv.org/abs/2612.28704](https://arxiv.org/abs/2612.28704)

    该论文提出了“估计量对齐的自然语言假设发现”框架，将假设筛选的统计目标与明确声明的研究设计对齐，并基于十年间会议投稿与同行评审数据构建测试平台，用以揭示机器学习社区（尤其在向LLM时代过渡的过程中）所认可的贡献特征。

    

    自然语言假设发现可以揭示文本中可解释的模式，但用于筛选这些假设的统计目标未必与研究者想要考察的总体层面的主张相一致。我们提出了“估计量对齐的自然语言假设发现”这一框架，其中由明确声明的研究设计来指导候选假设的评估与选择。文档级别的测量使谓词变得可检验，而带有不确定性的效应估计则在指定设计下量化了其支持程度。我们围绕机器学习社区构建了一个自然语言发现测试平台，利用了某宽泛范围会议十年来的公开投稿与同行评审数据，包括被接收和被拒绝的论文。我们利用该测试平台来研究机器学习社区认可什么为“贡献”。在向大语言模型时代过渡的进程中，我们的时间性分析表明，“促进后续研究”这一维度正在日益……（摘要原文在此处截断）

    arXiv:2612.28704v1 Announce Type: cross  Abstract: Natural-language hypothesis discovery can reveal interpretable patterns in text, but the statistical objectives used to select them may not align with the population claims researchers seek to investigate. We introduce estimand-aligned natural-language hypothesis discovery, a framework in which a declared research design guides candidate evaluation and selection. Document-level measurements make predicates testable, and effect estimates with uncertainty quantify their support under the specified design. We develop a testbed for natural-language discovery concerning the machine-learning community, drawing on a decade's worth of public submissions and peer reviews from a broad-scope venue, including accepted and rejected papers. We use this testbed to investigate what the machine-learning community recognizes as a contribution. Across the transition to the LLM era, our temporal analysis suggests that enabling further research is gaining 
    
[^122]: LexBench-Web-Fetch：面向智能体浏览器与Web工具的实时Web内容获取基准

    LexBench-Web-Fetch: A Live-Web Content Acquisition Benchmark for Agent-Oriented Browsers and Web Tools

    [https://arxiv.org/abs/2612.28703](https://arxiv.org/abs/2612.28703)

    该论文提出了开放的Webstone评估框架及其Web Fetch轨道下的LexBench-Web-Fetch（LB-WF）基准，首次将实时Web内容获取作为独立能力进行系统性评估，并强调成功的Web请求未必能带来可用内容。

    

    随着基于大语言模型（LLM）的智能体在自主搜索、网页浏览和工具使用方面的不断发展，浏览器和Web工具已成为连接智能体与开放Web的关键基础设施。为了系统性地评估这些能力，我们推出了Webstone（https://github.com/lexmount/webstone），这是一个开放的评估框架，支持跨多个轨道、基准和方法进行端到端评估，并在适用情况下提供有效性、延迟和成本等指标。尽管近年来在静态HTML提取和端到端Web智能体评估方面取得了进展，但实时Web内容获取作为一项独立能力仍未得到充分评估。此外，一次成功的Web请求并不一定保证能够交付可用的内容。为了解决这些局限性，我们提出了LexBench-Web-Fetch（LB-WF，https://huggingface.co/datasets/Lexmount/LexBench-Web-Fetch），这是Webstone框架中Web Fetch轨道下的一个实时Web内容获取基准。其v…（摘要在此处截断，后续内容缺失）

    arXiv:2612.28703v1 Announce Type: cross  Abstract: As LLM-based agents advance in autonomous search, web browsing, and tool use, browsers and web tools have become critical infrastructure connecting agents to the open Web. To systematically evaluate their capabilities, we introduce Webstone (https://github.com/lexmount/webstone), an open evaluation framework supporting end-to-end evaluation across multiple tracks, benchmarks, and methods, with metrics for effectiveness, latency, and cost where applicable. Despite recent progress in static HTML extraction and end-to-end web agent evaluation, live-web content acquisition remains insufficiently evaluated as a standalone capability. Furthermore, a successful web request does not necessarily guarantee the delivery of usable content. To address these limitations, we present LexBench-Web-Fetch (LB-WF, https://huggingface.co/datasets/Lexmount/LexBench-Web-Fetch), a live-web content acquisition benchmark within Webstone's Web Fetch track. Its v
    
[^123]: 大型语言模型能稳定一致地解读心理状态吗？使用“眼区读心测试”评估心理状态识别能力

    Do Large Language Models Read Mental States Consistently? Assessing Mental-State Recognition Using the Reading the Mind in the Eyes Test

    [https://arxiv.org/abs/2612.28693](https://arxiv.org/abs/2612.28693)

    该研究让21个大型语言模型五次独立作答“眼区读心测试”，发现尽管模型总分接近人类均值且运行稳定，但其在部分题目上答案不一致且错误具有系统性，表明接近人类的分数可能掩盖模型心理状态识别的不一致性。

    

    大型语言模型（LLM）在“眼区读心测试”（RMET）上的得分已达到或超过成人常模，但分数本身无法反映模型对每张人脸的回答是否一致。在这项心理学实验中，21个大型语言模型在默认设置下通过独立请求的方式对36道RMET题目各作答五次。结果显示，模型准确率接近已发表的成人均值（LLM为26.7，人类为26.2，满分36），且多次运行间保持稳定；然而，即使准确率相近，各模型仍有1.4%至33.3%的题目会改变答案。许多错误是系统性的：同时答错的模型有58%的概率选择同一个错误词（根据人类干扰项选择推算的预期值为43%），且这种一致性在同一家开发商的模型之间更为常见。共有11道题目无法通过人类题目的筛选标准，其中包括在人群中反复失效的五道题中的四道。接近人类的分数可能掩盖不一致的回答，这对宣称LLM具备类人心智状态解读能力的观点具有重要意义。

    arXiv:2612.28693v1 Announce Type: cross  Abstract: Large language models (LLMs) have scored at or above adult norms on the Reading the Mind in the Eyes Test (RMET), but a score cannot show whether a model answers each face consistently. In this psychological experiment, 21 LLMs answered the 36 RMET items five times each, in separate requests at default settings. Accuracy was near a published adult mean (26.7 for LLMs vs 26.2 for humans, of 36) and stable across runs, yet models changed answers on 1.4% to 33.3% of items, even at similar accuracy. Many errors were systematic: models that both erred chose the same wrong word 58% of the time (43% expected from people's foil choices), more often within than between developers. Eleven items would fail human item-selection criteria, including four of five that fail repeatedly in people. Near-human scores can mask inconsistent answers, which matters for claims of human-like mental-state reading in LLMs.
    
[^124]: 非玩家角色银行

    The Non-Player Character Bank

    [https://arxiv.org/abs/2612.28679](https://arxiv.org/abs/2612.28679)

    本文提出 NPCBank——一个用于构建动态游戏 NPC 的生态系统，通过将角色锚定于源证据的结构化对话案例数据、开放可查验标注的平台以及演示游戏，弥合“会说话的模型”与“活着的角色”之间的差距。

    

    无论多么精美，一个被设计出来的世界终究只是一份剧本。开放世界游戏通过叙事、美术和音乐实现了出色的沉浸感，但其中的居民仍然受限于预先编写的对话和关系分支。游戏玩家渴望更多：随机性、自由对话和动态关系。大语言模型已经开始松动剧本的束缚，但从“会说话的模型”到“活着的角色”之间，距离依然遥远。我们提出了非玩家角色银行，一个用于跨越这一距离的生态系统。NPCBank 数据将角色锚定于源证据，并将其转化为结构化的对话案例；NPCBank 网站使由此产生的角色、证据和评估契约可供公开查验与标注；NPCBank 实验室则提供了一个演示游戏，用于测试与基于模型的 NPC 的交互。NPCBank 建立在能力本体、基于契约的案例模式以及一个将源材料转化为……的构建智能体之上。

    arXiv:2612.28679v1 Announce Type: new  Abstract: A designed world, however beautiful, is still a script. Open-world games have mastered immersion through narrative, art, and music, yet their inhabitants remain bounded by authored conversations and relationship branches. Game players want more: randomness, free conversation and dynamic relationships. Large language models have begun to loosen the script, but between a model that talks and a character that lives, the distance is still wide. We present the Non-Player Character Bank (NPCBank), an ecosystem for crossing it. NPCBank Data grounds characters in source evidence and turns them into structured dialogue cases; NPCBank Web makes the resulting characters, evidence, and evaluation contracts open to inspection and annotation; and NPCBank Lab presents a demo game for testing interactions with model-based NPCs. NPCBank is based on a capability ontology, a contract-based case schema, and a construction agent that turns source material in
    
[^125]: SpikeRWKV：面向脉冲视觉的基于接收加权键值建模的高效时空表征学习

    SpikeRWKV: Efficient Spatiotemporal Representation Learning with Receptance Weighted Key-Value Modeling for Spiking Vision

    [https://arxiv.org/abs/2612.28671](https://arxiv.org/abs/2612.28671)

    该论文提出SpikeRWKV，通过对二值脉冲进行加权键值递归实现联合时空建模——空间上采用线性复杂度的双向WKV扫描聚合全局上下文，时间上引入带可学习衰减的时间WKV扫描进行显式时间建模，从而实现高效脉冲视觉时空表征学习。

    

    脉冲神经网络为基于事件的视觉提供了一种高能效的骨干网络，其中准确的识别既需要对场景结构进行空间建模，也需要对事件如何展开进行时间建模。脉冲Transformer通过自注意力机制捕捉全局空间依赖关系，然而自注意力中密集的成对查询-键交互的计算量会随空间标记数量的增加呈二次方增长，忽视了脉冲的稀疏性，并且将时间信息交由脉冲神经元的隐式动态来处理。这就需要一个脉冲兼容的框架，将高效的全局空间聚合与显式的时间建模相结合。为此，我们提出了SpikeRWKV，它通过对二值脉冲进行加权键值递归来实现联合时空建模。在空间上，沿两个正交轴进行的双向WKV扫描以线性复杂度聚合全局上下文。在时间上，带有可学习衰减的时间WKV扫描……（原文摘要在此处截断）

    arXiv:2612.28671v1 Announce Type: cross  Abstract: Spiking neural networks (SNNs) offer an energy-efficient backbone for event-based vision, where accurate recognition requires both spatial modeling of scene structure and temporal modeling of how events unfold. Spiking Transformers capture global spatial dependencies through self-attention, yet the dense pairwise query-key interactions of self-attention scale quadratically with the number of spatial tokens, ignore spike sparsity, and leave temporal information to the implicit dynamics of spiking neurons. This calls for a spike-compatible framework that couples efficient global spatial aggregation with explicit temporal modeling. To this end, we propose SpikeRWKV, which performs joint spatiotemporal modeling through weighted key-value (WKV) recurrence over binary spikes. Spatially, bidirectional WKV scans along two orthogonal axes aggregate global context with linear complexity. Along time, the Temporal WKV SCAN with learnable decay car
    
[^126]: SOFT-VLA：面向无本体感觉软体机器人控制与持续操作的视觉-语言-动作策略

    SOFT-VLA: Vision-Language-Action Policy for Proprioception-free Soft Robot Control and Continual Manipulation

    [https://arxiv.org/abs/2612.28667](https://arxiv.org/abs/2612.28667)

    SOFT-VLA提出了一种无需本体感觉反馈的紧凑多模态视觉-语言-动作策略，仅凭视觉观察、任务目标和历史压力指令即可预测软体机器人的气动压力序列，实现了高精度的视觉轨迹跟踪和自然语言指令引导的持续抓放操作。

    

    软体机器人的控制与操作仍然具有挑战性，因为其复杂的形变难以建模，且机械透明的本体感觉传感器难以集成。为了应对这些挑战，我们提出了SOFT-VLA，这是一种紧凑的多模态策略，能够根据视觉观察、任务特定目标以及先前的压力指令来预测气动压力变化序列。该框架不需要本体感觉反馈、物理标记、嵌入式传感器或显式的机器人模型。我们在MuJoCo中使用带有夹爪的双模块AMI-Support软体机械臂，在两个任务上对SOFT-VLA进行训练和评估：(i) 以未来目标图像为条件的视觉轨迹跟踪任务，以及(ii) 以自然语言指令为条件的持续抓取与放置任务。SOFT-VLA在六个保留形状上的跟踪平均误差为1.60毫米，并在三物体抓取放置任务中达到83.3%的准确率，同时保留之前……（原文摘要在此处截断）

    arXiv:2612.28667v1 Announce Type: cross  Abstract: Control and manipulation with soft robots remain challenging because their complex deformations are difficult to model, and mechanically transparent proprioceptive sensors are difficult to integrate. To address these challenges, we intro- duce SOFT-VLA, a compact multimodal policy that predicts sequences of pneumatic pressure changes from visual obser- vations, task-specific goals, and previous pressure commands. The framework requires no proprioceptive feedback, physical markers, embedded sensors, or explicit robot model. We train and evaluate SOFT-VLA in MuJoCo using a two-module AM I- Support soft robotic arm with a gripper on two tasks: (i) visual trajectory tracking conditioned on future goal images, and (ii) continual pick-and-place conditioned on natural-language instructions. SOFT-VLA tracks six held-out shapes with a mean error of 1.60 mm and achieves 83.3% accuracy across the three-object pick-and-place task, retaining previo
    
[^127]: 智能体能识别信息源不一致却很少据此行动：面向有依据解决的决策时调解

    Agents Recognize Source Inconsistency but Rarely Act on It: Decision-Time Mediation for Grounded Resolution

    [https://arxiv.org/abs/2612.28658](https://arxiv.org/abs/2612.28658)

    该论文提出“信息源不一致”（SOIN）这一新问题，揭示智能体虽能以高达100%的准确率识别信息源之间的冲突，但在冲突未解决时却很少据此调整决策行为，存在显著的“识别—行为”差距，并探索了决策时显式SOIN检查能否改善有依据的冲突解决。

    

    智能体通常需要结合异构信息（包括用户指令、外部网页观察以及智能体自身维护的状态）来做出决策。这些信息源之间可能产生分歧，而现有证据无法为优先采信某一信息源提供有原则的依据。现有工作通常假设存在预定义的正确信息源、权威层级或对抗性注入的信号；而较少被研究的是更广泛的情况：多个看似合理的信息源支持相互矛盾的、与决策相关的声明，且冲突在决策时仍未解决。我们将这一问题命名为“信息源不一致”（Source Inconsistency, SOIN），并研究智能体能否识别这一问题、当冲突未解决时智能体会如何表现，以及显式的SOIN检查能否改善有依据的解决。在五个模型和受控的网页智能体实验设置中，我们发现存在显著的“识别—行为”差距：显式SOIN检测率最高可达100.00%，但自发解决仍然……（摘要原文在此处截断）

    arXiv:2612.28658v1 Announce Type: new  Abstract: Agents routinely combine heterogeneous information, including user instructions, external web observations, and agent-maintained state, to make decisions. These sources can disagree in ways that leave no principled basis for privileging one source from the available evidence. Existing work typically assumes a predefined correct source, an authority hierarchy, or an adversarially injected signal; less studied is the broader case where multiple plausible sources support incompatible decision-relevant claims and the conflict remains unresolved at decision time. We term this problem Source Inconsistency (SOIN) and study whether agents can recognize it, how they behave when it remains unresolved, and whether explicit SOIN checking can improve grounded resolution. Across five models and controlled web-agent settings, we find a pronounced recognition--behavior gap: explicit SOIN detection reaches up to 100.00%, yet spontaneous resolution remain
    
[^128]: 面向无标签GUI定位的组相对自验证策略优化

    Group-Relative Self-Verified Policy Optimization for Label-Free GUI Grounding

    [https://arxiv.org/abs/2612.28647](https://arxiv.org/abs/2612.28647)

    该论文提出GSVPO方法，通过将局部重观测与跨轨迹自验证转化为连续的无标签奖励信号，解决了GUI定位强化学习中二元奖励信息量不足的问题，无需额外标注即可提升模型的点击定位精度。

    

    GUI定位的强化学习通常依赖于二元奖励来判断预测的点击是否落在标注的目标区域内。当组内所有采样轨迹共享相同结果时，这类奖励便失去了信息量，而且它将近失误差与远距离错误坍缩为同样的监督信号。我们的分析进一步揭示，许多近失误差是在高置信度下产生的，这表明模型往往已经识别出近似的目标区域，只是缺乏足够的点击精度。这些观察表明，缺失的监督并不一定是额外的标注，而是一种能够利用模型自身近似定位能力的分级信号。受此启发，我们提出了组相对自验证策略优化（GSVPO），它将局部重观测和跨轨迹自验证转化为连续的、无需标注的定位奖励。GSVPO采样多个全局点击提案，重……（原文摘要在此处截断）

    arXiv:2612.28647v1 Announce Type: new  Abstract: Reinforcement learning for GUI grounding commonly relies on binary rewards that indicate whether a predicted click falls inside an annotated target region. Such rewards become uninformative when all rollouts in a group share the same outcome, and they also collapse near misses and distant errors into the same supervision. Our analysis further reveals that many near misses are produced with high confidence, suggesting that models often identify the approximate target region but lack sufficient clicking precision. These observations suggest that the missing supervision is not necessarily additional labels, but a graded signal that can exploit the model's own approximate localization. Motivated by this, we propose Group-Relative Self-Verified Policy Optimization (GSVPO), which converts local re-observation and cross-trajectory self-verification into a continuous, label-free grounding reward. GSVPO samples multiple global click proposals, re
    
[^129]: 使用分布式精简毫米波雷达实现空间可泛化的3D人体姿态估计

    Spatially Generalizable 3D Human Pose Estimation Using Distributed Streamlined mmWave Radars

    [https://arxiv.org/abs/2612.28641](https://arxiv.org/abs/2612.28641)

    该论文提出低成本分布式毫米波雷达采集系统mmSpaceRig及大规模基准数据集mmSpace，并设计几何感知多视角融合框架mmGeoFuse，实现了空间可泛化的3D人体姿态估计。

    

    毫米波雷达在3D人体姿态估计中具有隐私保护优势，且对光照变化具有鲁棒性。然而，有限的空间泛化能力和高分辨率雷达硬件的高成本阻碍了其广泛应用。为应对这些挑战，我们推出了mmSpaceRig，这是一个由六个低成本1T3R雷达、一个3T4R雷达和五个摄像头组成的同步采集系统。利用该系统，我们构建了mmSpace，一个包含619K时间对齐帧的基准数据集，涵盖六个人体位置、六个朝向和四种雷达布局。我们进一步提出了mmGeoFuse，一个用于从1T3R雷达点云进行3D人体姿态估计的几何感知多视角框架。具体而言，mmGeoFuse在每个雷达的局部坐标系中估计骨盆位置和身体姿态，利用已知的传感器几何信息对齐各视角的预测结果，并通过互补视角和时序信息来优化骨骼朝向。

    arXiv:2612.28641v1 Announce Type: cross  Abstract: Millimeter-wave (mmWave) radar offers privacy advantages and robustness to lighting variations for 3D human pose estimation. However, limited spatial generalization and the cost of high-resolution radar hardware hinder its widespread application. To address these challenges, we introduce mmSpaceRig, a synchronized capture system comprising six low-cost 1T3R radars, one 3T4R radar, and five cameras. Using this system, we construct mmSpace, a benchmark containing 619K temporally aligned frames across six human positions, six orientations, and four radar layouts. We further propose mmGeoFuse, a geometry-aware multi-view framework for 3D human pose estimation from 1T3R radar point clouds. Specifically, mmGeoFuse estimates pelvis locations and body poses in each radar's local coordinate system, aligns per-view predictions using known sensor geometry, and refines bone orientations using complementary views and temporal information. Compared 
    
[^130]: TRACE：面向临床解释的时间相关性归因

    TRACE: Temporal Relevance Attribution for Clinical Explanations

    [https://arxiv.org/abs/2612.28628](https://arxiv.org/abs/2612.28628)

    TRACE通过架构与归因的协同设计，使ICU风险预测模型在达到顶级预测性能的同时，仅需一次反向传播即可将预测精确分解为逐变量、逐时间步的贡献，解决了可解释性与计算成本之间的两难权衡。

    

    不规则采样的多变量临床时间序列是重症监护室（ICU）风险预测的核心，然而可部署的模型必须兼具高准确性与忠实的可解释性。目前从业者面临一个尖锐的权衡：本质可解释的架构通常依赖缺乏严格忠实性保证的启发式注意力机制，而积分梯度等严谨的事后解释方法则会带来高昂的计算成本。我们提出了面向临床解释的时间相关性归因框架（TRACE），该框架通过架构与归因的协同设计化解了这一矛盾，在取得顶级预测性能的同时实现了单次遍历、数学上精确的归因。对于任何固定输入，TRACE在结构上可简化为一个仿射映射，使得仅需一次反向传播即可将预测logit精确分解为带符号的逐变量、逐时间步贡献，且其完整性差距在浮点精度层面……（摘要在此处截断）

    arXiv:2612.28628v1 Announce Type: cross  Abstract: Irregularly sampled multivariate clinical time series are central to intensive care unit (ICU) risk prediction, yet deployable models must be both highly accurate and faithfully interpretable. Practitioners currently face a sharp trade-off: inherently interpretable architectures often rely on heuristic attention mechanisms without strict faithfulness guarantees, while rigorous post-hoc methods such as Integrated Gradients incur prohibitive computational costs. We introduce Temporal Relevance Attribution for Clinical Explanations (TRACE), a framework that resolves this tension through architecture-attribution co-design, achieving top predictive performance together with single-pass, mathematically exact attribution. TRACE structurally reduces to an affine map for any fixed input, enabling a single backward pass to exactly decompose the prediction logit into signed per-variable, per-timestep contributions with a completeness gap at float
    
[^131]: 面向分层离线多智能体目标条件强化学习的策略引导潜在子目标学习

    Policy-Guided Latent Subgoal Learning for Hierarchical Offline Multi-Agent Goal-Conditioned Reinforcement Learning

    [https://arxiv.org/abs/2612.28626](https://arxiv.org/abs/2612.28626)

    提出策略引导潜在子目标学习（PGLS），通过低层参考策略对潜在子目标编码器进行自底向上的引导，弥合了 HIQL-CTDE 中集中式价值学习与局部子目标编码器之间的表示监督缺口，同时保持完全分散的执行方式。

    

    层次化目标条件强化学习（GCRL）方法（如 HIQL）通过高层子目标选择和低层动作执行来应对长时域任务。然而，HIQL-CTDE 作为在集中训练分散执行（CTDE）范式下离线协作多智能体学习的分层扩展，存在一个表示监督缺口：集中式价值学习并不监督各自独立的局部子目标编码器，而这些编码器的输出在分层策略优化过程中是被分离（detach）的。我们提出策略引导潜在子目标学习（PGLS）来连接这些组件。PGLS 将集中式目标条件优势加权回归与自底向上的低层策略引导相结合。在训练期间，一个从未压缩的局部观测对中学习到的参考策略，引导以潜在子目标为条件的策略保持与动作相关的行为；而执行仍然保持完全分散。

    arXiv:2612.28626v1 Announce Type: new  Abstract: Hierarchical goal-conditioned reinforcement learning (GCRL) methods such as HIQL address long horizons through high-level subgoal selection and low-level action execution. Nevertheless, HIQL-CTDE, a hierarchical extension to offline cooperative multi-agent learning under centralized training with decentralized execution (CTDE), encounters a representation supervision gap: centralized value learning does not supervise the separate local subgoal encoders, whose outputs are detached during hierarchical policy optimization. We propose Policy-Guided Latent Subgoal Learning (PGLS) to connect these components. PGLS combines centralized goal-conditioned advantage-weighted regression with bottom-up low-level policy guidance. During training, a reference policy learned from uncompressed local observation pairs guides the latent-subgoal-conditioned policy to retain action-relevant behavior; execution remains fully decentralized. Experiments across 
    
[^132]: MolToken：通过跨化学与生物空间的统一图表征化扩展分子基础模型

    MolToken: Scaling a Molecular Foundation Model with Unified Graph Tokenization across Chemical and Biological Space

    [https://arxiv.org/abs/2612.28622](https://arxiv.org/abs/2612.28622)

    MolToken 提出统一图表征化方法，将小分子、肽、蛋白质、DNA 和 RNA 映射到同一原子级图空间，并借助可逆 FDDFS 序列化与 BPE 编码压缩序列长度约 71.8 倍，实现了跨化学与生物空间的分子基础模型联合预训练。

    

    分子基础建模的一个核心目标是联合建模化学空间与生物空间。然而，现有的分子基础模型即使在联合建模中，也常常保留类别特定的表示方式和编码方案，而在统一化学表示下的扩展行为仍未得到充分探索。我们提出了 MolToken，一种在化学与生物空间中采用统一图表征化的分子基础模型。MolToken 将小分子、肽、蛋白质、DNA 和 RNA 映射到统一的原子级图空间中。严格可逆的频率双重深度优先搜索（FDDFS）序列化和字节对编码（BPE）生成了统一的词汇表，用于通过单个自回归 Transformer 进行联合预训练。BPE 将 FDDFS 序列的总长度缩减约 71.8 倍，使原子级建模更加可行。我们系统地比较了不同模型规模下联合预训练与单域预训练的表现。

    arXiv:2612.28622v1 Announce Type: new  Abstract: A central goal of molecular foundation modeling is to jointly model chemical and biological space. However, existing molecular foundation models often retain class-specific representations and encoding schemes even in joint modeling, while scaling behavior under a unified chemical representation remains underexplored. We introduce MolToken, a molecular foundation model with unified graph tokenization across chemical and biological space. MolToken maps small molecules, peptides, proteins, DNA, and RNA into a unified atom-level graph space. Strictly reversible Frequency Dual Depth First Search (FDDFS) serialization and Byte Pair Encoding (BPE) yield a unified vocabulary for joint pre-training with a single autoregressive Transformer. BPE reduces the total length of FDDFS sequences by a factor of approximately 71.8, making atom-level modeling more tractable. We systematically compare joint and single-domain pre-training across model sizes a
    
[^133]: 基底先于综合：作为智能体连续性的溯源类型化记忆——事实、抽象、观点与目标

    Substrate Before Synthesis: Facts, Abstractions, Perspectives, and Goals as a Provenance-Typed Memory for Agent Continuity

    [https://arxiv.org/abs/2612.28614](https://arxiv.org/abs/2612.28614)

    提出“基底先于综合”设计原则及 Proxiima 溯源类型化记忆模型（FAP+G），通过逐字保留事实并将结论锚定于证据，在上下文重置时保障智能体的记忆连续性，同时将提示长度从约4万 token 压缩至约2300个 token。

    

    当智能体的上下文被重置时，它应该保留什么？我们提出“基底先于综合”这一设计原则：逐字保留观察记录，并将每条结论与其证据相关联。Proxiima 在一个类型化记忆模型（FAP+G）中实现了该原则，该模型区分了被记录的事实、派生的抽象、带归属的观点与目标。我们测试了智能体检索事实的能力、抽象层是否有助于定位事实，以及在相关记录被移除后智能体仍会披露哪些内容。在 LongMemEval-S 和 LoCoMo 数据集上进行的 15 次预先设定的问答运行中，仅更换评判模型就使准确率产生 2.0-8.4 个百分点的变化。在 LoCoMo 上，我们的主要评判者在使用 20 个检索轮次时将 Haiku 5.5 评为 83.57%，而在使用完整带字幕转录文本时评为 75.06%。检索使平均提示长度从 40,620 个 token 降至 2,274 个 token。两条流水线使用了不同的提示，且词汇重叠类指标更偏向完整转录文本。（摘要原文在此处被截断）

    arXiv:2612.28614v1 Announce Type: new  Abstract: What should an agent keep when its context resets? We propose substrate before synthesis, a design principle that preserves observations verbatim and links each conclusion to its evidence. Proxiima implements this principle in a typed memory model (FAP+G) that distinguishes recorded Facts, derived Abstractions, attributed Perspectives, and Goals. We test how well agents retrieve Facts, whether Abstractions help locate them, and what agents still disclose after related records are removed.   Across 15 pre-specified question-answering runs on LongMemEval-S and LoCoMo, changing the judge alone shifted accuracy by 2.0-8.4 percentage points. On LoCoMo, our primary judge (Codex) scored Haiku 5.5 at 83.57% with 20 retrieved turns and 75.06% with the full captioned transcript. Retrieval reduced the mean prompt length from 40,620 to 2,274 tokens. The two pipelines used different prompts, and lexical overlap metrics favored the full transcript. Sw
    
[^134]: 衰减能动性下基于最优干预的预算感知状态关键性

    Budget-Aware State Criticality via Optimal Interventions under Decaying Agency

    [https://arxiv.org/abs/2612.28610](https://arxiv.org/abs/2612.28610)

    提出CODA框架，将状态关键性定义为智能体在干预能力逐步衰减的预算约束下对回退策略进行最优干预的决策，证明了该问题可分解为级联耦合的最优停止问题，并给出了关键状态存在当且仅当回退策略次优的结论。

    

    在强化学习中，关键状态是指所选动作对最终结果产生不成比例的重大影响的情形。识别这类关键状态是一项基础性挑战，其应用涵盖可解释性、信用分配以及对自主智能体的人类监督。我们提出了CODA（通过衰减能动性下的最优干预实现关键性）框架：在该框架中，智能体可以通过覆盖回退策略的动作来进行干预，但每一次干预都可能使后续干预更难以生效。关键状态即智能体仍然选择进行干预的状态，这使得关键性明确地相对于回退策略而言。我们证明了由此产生的问题可以分解为一系列级联的耦合最优停止问题，并基于这一结构为表格型环境和连续环境分别开发了算法。我们证明，关键状态存在当且仅当回退策略是次优的（原文摘要在此处截断）。

    arXiv:2612.28610v1 Announce Type: new  Abstract: In reinforcement learning, critical states are situations where the chosen action has a disproportionately large impact on the final outcome. Identifying such critical states is a fundamental challenge, with applications in explainability, credit assignment, and human oversight of autonomous agents. We present CODA (Criticality via Optimal Interventions under Decaying Agency), a framework in which an agent can intervene by overriding the action of a fallback policy, but each intervention can make future ones less likely to take effect. Critical states are those where the agent still chooses to intervene, making criticality explicitly relative to the fallback policy. We show that the resulting problem decomposes into a cascade of coupled optimal stopping problems, and build on this structure to develop algorithms for both tabular and continuous environments. We prove that critical states exist if and only if the fallback policy is subopti
    
[^135]: 语言模型中上下文的维度代价

    The Dimensional Cost of Context in Language Models

    [https://arxiv.org/abs/2612.28600](https://arxiv.org/abs/2612.28600)

    该论文提出并测量了“上下文需求维度”——即在固定KL容差内保持下一词元分布所需的共享线性映射最小秩——发现跨9个系列的21个模型需要58-80%的最终层宽度，原因是各前缀的敏感方向不断变化，因此单凭低维结构无法决定保持预测所需的模型宽度。

    

    语言模型中存在低维结构这一事实本身，并不能决定需要多少模型宽度才能保持其预测；同样，窄子空间重建的失败也不能证明需要更多的方向。我们测量了在固定KL散度容差内能够保持下一个词元分布的共享线性映射的最小秩，并将其称为“上下文需求维度”。在来自九个模型系列的21个模型上，我们拟合的映射需要最终状态宽度的58-80%才能在不同前缀下保持预测，尽管每个前缀处的敏感性仅集中在少数几个方向上。这些敏感方向会随前缀的不同而变化，而中间层通常需要较少的宽度。然而，较小的子空间仍可能包含共享映射无法恢复的精确重建。我们还利用低秩预测来识别可能的下一个词元，然后使用原始状态来细化它们的概率。

    arXiv:2612.28600v1 Announce Type: cross  Abstract: Low-dimensional structure in language-model alone does not determine how much of a language model's width is needed to preserve its predictions. Nor does failure of a narrow reconstruction establish that more directions are needed. We measure the smallest rank of a shared linear map that preserves next-token distributions within a fixed KL tolerance, which we call the context requirement dimension. Across 21 models from nine families, our fitted maps need 58-80% of the final-state width to preserve predictions across prefixes, even though sensitivity at each prefix concentrates in only a few directions. These sensitive directions change from one prefix to another while intermediate layers generally require less width. Smaller subspaces can nevertheless contain accurate reconstructions that shared maps fail to recover. We also use a low-rank prediction to identify likely next tokens, then refine their probabilities using the original st
    
[^136]: 随机规划中的代数建模语言综述

    A survey of AMLs in stochastic programming

    [https://arxiv.org/abs/2612.28591](https://arxiv.org/abs/2612.28591)

    本文综述了四十年来随机规划代数建模语言的发展，系统比较了从SMPS到现代Julia和Python库的十八种建模方法在处理不确定性输入、非预期性编码与模型求解上的差异，并指出多数方法将决策阶段结构置于方程之外、且很少支持一般联合分布的局限性。

    

    代数建模语言（AMLs）使分析师能够用接近数学表达式的记号来描述数学规划问题，并将其传递给多种求解器。随机规划在此基础上引入了随机变量、决策阶段、机会约束和风险度量，而经典的代数建模语言缺乏针对这些内容的建模结构。本综述回顾了四十年来关于随机规划代数建模语言的文献。特别地，我们回顾了十八种对随机规划进行建模的方法，从1987年的SMPS交换格式到近期的Julia和Python库。我们以一个贯穿全文的示例——随机批量规模问题，在其中十二种方法中进行了表达。随后我们比较了每种方法如何将不确定性作为输入、如何编码非预期性以及如何求解模型。三个发现尤为突出：大多数方法将决策与信息的阶段结构置于方程之外，使其难以追踪；很少有方法接受一般的联合概率分布来替代情景路径或各阶段相互独立的分布；

    arXiv:2612.28591v1 Announce Type: cross  Abstract: Algebraic modelling languages (AMLs) let analysts state mathematical programs innotation close to the mathematics and pass them to many solvers. Stochastic programs add random variables, decision stages, chance constraints and risk measures. Classical AMLs have no constructs for these. This survey reviews forty years of literature on stochastic AMLs. In particular, we review eighteen approaches to modelling stochastic programs, from the SMPS exchange format (1987) to recent Julia and Python libraries. We express one running example, a stochastic lot-sizing problem, in twelve of them. We then compare how each takes uncertainty as input, how it encodes nonanticipativity, and how it solves the model. Three findings stand out. Most approaches keep the decision-information staging structure outside the equations, making it difficult to trace it. Few accept a general joint law instead of scenario paths or independent per-stage distributions,
    
[^137]: ReSoccer：通过人在回路递归改进学习泛化的人形机器人足球技能

    ReSoccer: Learning Generalized Humanoid Soccer Skills via Human-in-the-Loop Recursive Improvement

    [https://arxiv.org/abs/2612.28589](https://arxiv.org/abs/2612.28589)

    该论文提出 ReSoccer 框架，通过人在回路递归改进循环与并行离线到在线 Q 学习，让 LLM 编程智能体将所有先前版本的经验作为数据迭代设计策略，无需动作捕捉数据即可在几个 GPU 小时内收敛，学得泛化的人形机器人足球技能。

    

    人形机器人足球技能通常建立在由人体动作捕捉数据构建的运动先验之上，或者每次运行只训练一种技能再进行组合，而将其扩展到完整的初始条件范围仍然依赖手工且代价高昂——已发表的系统中仅训练一项此类技能就需要 158-192 个 GPU 小时——这是因为每次重新设计都需要一个针对其所复用知识而专门构建的机制。我们提出了一种基于并行“离线到在线”Q 学习构建的人在回路递归改进循环，它无需动作捕捉数据集，并且可以在几个 GPU 小时内收敛。每个版本都从全新初始化的权重出发，使用由运动策略、脚本化专家以及所有先前版本产生的 rollout 所构成的离线数据集，因此所有先前的经验都以数据形式进入训练。一个 LLM 编程智能体依据上一版本的得分、对其 rollout 的反馈以及记录了先前版本所获经验的经验库来设计每个版本；在三条 K1 链路中，人类对其中部分版本提供了反馈。在 Boos……（原文摘要在此处被截断）

    arXiv:2612.28589v1 Announce Type: new  Abstract: Humanoid soccer skills are usually learned on top of a motion prior built from human motion capture, or one skill per run and then combined, and widening them to the full range of initial conditions stays manual and costly -- published systems report 158-192 GPU hours for one such skill -- because each redesign needs a mechanism built for the knowledge it reuses. We propose a human-in-the-loop recursive improvement loop built on parallel offline-to-online Q-learning that needs no motion-capture dataset and can converge in a few GPU hours. Each version starts from fresh weights and an offline dataset of rollouts from a locomotion policy, scripted experts and all earlier versions, so every prior enters as data. An LLM coding agent designs each version from the previous score, feedback on its rollouts, and an experience library of what earlier versions taught; on the three K1 chains a human gave feedback on some of the versions. On the Boos
    
[^138]: 每个Token都重要：一种基于自相似性的Video大语言模型计数框架

    Every Token Counts: A Self-Similarity based Framework for Counting in Video-LLMs

    [https://arxiv.org/abs/2612.28588](https://arxiv.org/abs/2612.28588)

    提出ETCounts方法，利用自相似性捕捉局部细粒度计数信息，并通过动态残差校正框架注入模型，在不损害整体视频理解性能的前提下将Video大语言模型的计数误差降低高达60%。

    

    Video大语言模型已成为强大的视频理解工具，但它们在计数等细粒度任务上仍然表现不佳。在计数数据上进行简单微调可以改善这一问题，但会以牺牲整体视频理解性能为代价。为解决这一问题，我们提出了ETCounts，一种利用自相似性来捕捉局部细粒度计数信息的方法。我们通过动态残差校正框架将该信息注入模型，以保持整体视频推理性能。我们在自建的计数数据集Q-Count上评估了该方法，与现有单一动作重复计数数据集不同，该数据集包含更长的视频和每个视频中的多种动作。在Q-Count、Video-MME和MVBench上的实验表明，我们的方法将计数误差降低了高达60%，同时在其他任务上保持有效。

    arXiv:2612.28588v1 Announce Type: cross  Abstract: Video-LLMs have emerged as powerful tools for video understanding, but they still struggle with fine-grained tasks like counting. Simple fine-tuning on counting data improves this, however it comes at a cost of general video understanding performance. To address this, we propose ETCounts, a method which leverages self-similarity to capture local fine-grained counting information. We inject this into the model using a dynamic residual correction framework to preserve general video reasoning performance. We evaluate this approach on our curated counting dataset Q-Count, featuring longer videos and multiple actions per video as opposed to current single-action repetitive counting datasets. Experiments on Q-Count, Video-MME and MVBench show that our approach reduces counting error by up to 60% while maintaining effectiveness on other tasks.
    
[^139]: CapProof：面向有状态工具使用智能体的证明携带式授权

    CapProof: Proof-Carrying Authorization for Stateful Tool-Using Agents

    [https://arxiv.org/abs/2612.28569](https://arxiv.org/abs/2612.28569)

    CapProof是一个面向有状态工具使用智能体的证明携带式授权层，通过让不可信的智能体和证明合成器生成证据、由确定性验证器核查权限的结构化来源与类型化衰减、再以一次性可消耗的执行租约消费能力，从而阻断“权限洗白”攻击，在400用例基准的两次复现中185/200个攻击被安全终止。

    

    工具使用型智能体将受攻击者影响的上下文与能够发送消息、修改文件和调用命令的凭据结合在一起。我们研究了一种被称为“权限洗白”（authority laundering）的失效模式：即文档、工具输出、记忆、委托或元数据被当作持久的、可转移的或可重放的权限来引发副作用。我们提出了CapProof——一个面向有状态智能体的授权层，它将由验证器检查的权限转换证据与可消耗的能力状态组合在一起。智能体和证明合成器均不可信。确定性验证器检查权限是否根植于结构化授权、在类型化转换中被逐步衰减，并绑定到规范化的动作；随后，持久化账本预留匹配的能力，并签发经过汇聚点检查的ExecutionLease（执行租约）。在一个400用例基准的两次确定性复现中，200个攻击中有185个达到了安全的最终解决状态。剩余的15个崩溃/重试用例仍保留未知……（摘要截断）

    arXiv:2612.28569v1 Announce Type: cross  Abstract: Tool-using agents combine attacker-influenced context with credentials that can send messages, modify files, and invoke commands. We study authority laundering: the failure in which documents, tool outputs, memory, delegation, or metadata are treated as persistent, transferable, or replayable permission to cause side effects.   We present CapProof, an authorization layer for stateful agents that composes verifier-checked authority-transition evidence with consumable capability state. The agent and proof synthesizer are untrusted. A deterministic verifier checks that authority is rooted in a structured grant, attenuated across typed transitions, and bound to the canonical action; a durable ledger then reserves a matching capability and issues a sink-checked ExecutionLease.   Across two deterministic reproductions of a 400-case benchmark, 185 of 200 attacks reach a safe terminal resolution. The remaining 15 crash/retry cases retain unkno
    
[^140]: 跨机构与跨人群的术中低氧血症预测域自适应研究

    Domain Adaptation in Intraoperative Hypoxemia Prediction Across Institutions and Populations

    [https://arxiv.org/abs/2612.28547](https://arxiv.org/abs/2612.28547)

    该研究在韩国SNUH儿科手术队列与美国MGH成人重症/手术室队列之间开展域自适应实验，量化了将预训练的术中低氧血症预测模型迁移到新机构所需的本地标注数量（100–1,000条）与最优输入表示方案。

    

    术中低氧血症在儿科麻醉中十分常见，若不及时干预可能进展为心脏骤停。预测模型通常在单一机构和单一患者群体中开发，因此在另一家医院（患者构成、诊疗环境和标注规范均不同）中表现欠佳。即使数据格式完全一致，在其他机构训练的模型也无法直接使用，且所需的本地标注数量和适配方法尚不明确。我们分析了两个数据格式相同的队列：首尔国立大学医院（SNUH）的儿科手术队列，以及麻省总医院（MGH）覆盖2025年全年的成人重症监护与手术室混合队列。将在SNUH上预训练的模型不经过重新训练直接应用于MGH数据，并在单一的固定8,061例测试集上，比较了在三种输入表示下、使用100至1,000条MGH本地标注训练的适配器的表现。

    arXiv:2612.28547v1 Announce Type: new  Abstract: Intraoperative hypoxemia is common in pediatric anesthesia and, without prompt intervention, can progress to cardiac arrest. Prediction models are usually developed in one institution and one patient population, so they perform less well in another hospital, where patient composition, care environment and labeling conventions differ. Even when the data format is identical, a model trained elsewhere cannot be used as it stands, and the number of local labels and the method needed to adapt it are unknown. We analyzed two cohorts with the same data format: a pediatric surgical cohort at Seoul National University Hospital (SNUH) and a mixed adult intensive-care and operating-room cohort at Massachusetts General Hospital (MGH) covering the whole of 2025. Models pre-trained on SNUH were applied to MGH without retraining, and adapters trained on 100-1,000 MGH local labels were compared under three input representations on a single fixed 8,061-e
    
[^141]: 用于衡量大语言模型在开放式医疗问答中性能的基准测试与评估框架

    A Benchmarking and Evaluation Framework for Measuring the Performance of Large Language Models in Open-Ended Medical Question Answering

    [https://arxiv.org/abs/2612.28533](https://arxiv.org/abs/2612.28533)

    本文提出了一个评估大语言模型在开放式医疗问答中性能的综合基准框架，并推出了基于TGA官方药物信息构建、包含17,592个问答对且覆盖1,466种药物的MedicineQuAD基准数据集。

    

    大语言模型（LLM）的最新进展引发了人们对其在医疗问答（QA）领域应用的极大兴趣，尤其是在面向患者的开放式场景中。然而，现有的医疗问答评估方法通常依赖于狭窄的基准数据集和有限的自动评估指标，无法全面评估模型回答的关键方面，包括推理质量、事实正确性和不确定性。本文提出了一个全面的基准测试与评估框架，用于评估大语言模型在开放式药物相关问题解答中的性能。为支持这一评估，我们推出了 MedicineQuAD，这是一个包含 17,592 个开放式问答对的基准数据集，这些问答对源自治疗用品管理局（TGA）发布的官方药物信息。该数据集涵盖 1,466 种不同的药物，并包含六个标准化的面向患者的问题，配有简短和详细的专业参考答案。

    arXiv:2612.28533v1 Announce Type: cross  Abstract: Recent advances in large language models (LLMs) have generated significant interest in their application to medical question answering (QA), particularly for open-ended, patient-facing scenarios. However, existing evaluation approaches for medical QA often rely on narrow benchmark datasets and limited automatic metrics that fail to assess critical aspects of model responses, including reasoning quality, factual correctness, and uncertainty. This paper presents a comprehensive benchmarking and evaluation framework for assessing LLM performance in open-ended medication-related QA. To support this evaluation, we introduce MedicineQuAD, a benchmark dataset comprising 17,592 open-ended QA pairs derived from official medication information published by the Therapeutic Goods Administration (TGA). The dataset covers 1,466 unique medications and includes six standardized patient-oriented questions with both short and long expert reference answe
    
[^142]: A$^2$-JEPA：从“延续”到“后果”——在JEPA世界模型中学习动作动力学

    A$^2$-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models

    [https://arxiv.org/abs/2612.28528](https://arxiv.org/abs/2612.28528)

    提出A$^2$-JEPA框架，通过动作激励（在数据收集时扰动专家指令以暴露动作后果）与基于逆动力学的动作推断相结合，使JEPA世界模型从学习“状态延续”转向学习“动作后果”，从而提升其在专家轨迹之外目标上的泛化能力。

    

    联合嵌入预测架构（JEPA）世界模型已被证明在潜空间中的目标条件规划上十分有效。然而，它们通常在专家演示上训练，这限制了其泛化到专家轨迹之外目标的能力。大多数现有方法致力于改进规划器或模型本身，但未解决这一数据局限性。我们认为，由专家数据训练的模型学到的是“延续”而非“后果”，因为专家的动作几乎完全由状态决定。我们提出A$^2$-JEPA，一个将动作激励与动作推断相结合的框架。动作激励在数据收集过程中扰动专家的指令，以暴露不同动作所产生的后果；动作推断则在训练过程中使用逆动力学来预测实际执行的动作，使表征对动作保持敏感。在七个Meta-World任务上，A$^2$-JEPA提升了模型在专家轨迹之外目标上的成功率。

    arXiv:2612.28528v1 Announce Type: cross  Abstract: Joint-embedding predictive architecture (JEPA) world models have proven effective for goal-conditioned planning in latent space. However, they are often trained on expert demonstrations, limiting their ability to generalize to goals beyond expert trajectories. Most existing methods improve the planner or the model, but leave this data limitation unaddressed. We argue that expert-trained models learn continuation rather than consequences, because the expert's action is almost entirely determined by the state. We propose A$^2$-JEPA, a framework that combines action excitation with action inference. Action excitation perturbs the expert's commands during data collection to expose the consequences of different actions, while action inference uses inverse dynamics to predict the executed actions during training, keeping the representation sensitive to them. Across seven Meta-World tasks, A$^2$-JEPA raises success on goals beyond expert traj
    
[^143]: 使用稀疏概念表示的可解释后门检测

    Interpretable backdoor detection using sparse concept representations

    [https://arxiv.org/abs/2612.28526](https://arxiv.org/abs/2612.28526)

    该论文提出VARDE方法，利用稀疏自编码器将每层激活分解为人类可解释的概念，并通过马氏距离的加性分解精确量化每个概念对后门判定结果的贡献，实现了可解释、可审计的后门检测。

    

    推理时的后门检测方法旨在识别包含隐藏触发器的模型输入。然而，很少有方法能解释为什么某个输入被判定为中毒输入。缺乏这样的解释，检测器的决策就难以被审计、质疑和从中学习。为解决这一问题，我们提出了VARDE（通过表示分解进行判定归因），一种使用人类可解释概念的后门检测方法。VARDE在每一层使用稀疏自编码器将激活转换为这类概念。判定基于当前存在的概念与估计的类条件概念分布之间的马氏距离。该距离可以在概念上进行加性分解，从而提供某个特定层的特定概念对判定结果贡献量的精确数值。对于CNN，这种分解可以映射到模型的输入空间；每个概念的贡献可以精确地分解到各个空间位置上，从而得到……

    arXiv:2612.28526v1 Announce Type: new  Abstract: Inference-time backdoor detection methods aim to identify model inputs that contain a hidden trigger. However, few explain why an input is flagged as poisoned. Without such explanations, the detector's decisions are difficult to audit, contest, and learn from. To address this, we propose VARDE (Verdict Attribution via Representation DEcomposition), a backdoor detection method that uses human-interpretable concepts. VARDE transforms the activations into such concepts using a sparse autoencoder at every layer. The verdict is based on the Mahalanobis distance between present concepts and the estimated class-conditional distribution of concepts. The distance decomposes additively over concepts, providing an exact value of how much a particular concept at a specific layer contributed to the verdict. For CNNs, this decomposition maps onto the model's input space; each concept's contribution splits exactly across spatial locations, yielding a c
    
[^144]: 从局部编辑到仓库闭环：面向LaTeX写作智能体的基准测试与演化技能

    From Local Edits to Repository Closure: A Benchmark and Evolved Skills for LaTeX Authoring Agents

    [https://arxiv.org/abs/2612.28517](https://arxiv.org/abs/2612.28517)

    该论文提出以运行闭环、同步闭环和交付闭环定义可靠的LaTeX科学写作，构建了包含750个仓库级案例的TexAgentBench基准，并引入通过失败反馈演化的TexAgent-Skills闭环验证技能框架，将智能体平均完成度从0.614显著提升至0.856。

    

    当前的大型语言模型智能体能够执行局部LaTeX编辑，但难以在论文仓库中保持整体一致性，且开环编辑缺乏持续验证与修正的机制。我们将可靠的科学写作定义为在保留有效内容的同时实现运行闭环、同步闭环和交付闭环。在此框架下，我们提出了TexAgent-Skills，它提供详细的LaTeX领域知识，建立闭环验证工作流，并通过失败反馈不断演化。为评估智能体的闭环写作能力，我们构建了TexAgentBench，包含750个仓库级案例，涵盖六个任务族和21个子类型。在三种智能体—模型配置下，TexAgent-Skills将TexAgentBench上的平均完成度从无技能条件下的0.614提升至0.856。这些结果表明，闭环验证有助于提高LaTeX自动写作智能体的可靠性。

    arXiv:2612.28517v1 Announce Type: new  Abstract: Current large language model agents can perform local LaTeX edits, but they struggle to maintain consistency across paper repositories. Open-loop editing also lacks mechanisms for continuous verification and correction. We define reliable scientific writing as preserving valid content while achieving Run Closure, Synchronization Closure, and Delivery Closure. Within this framework, we introduce TexAgent-Skills, which provides detailed LaTeX domain knowledge, establishes a closed-loop verification workflow, and evolves through failure feedback. To evaluate agents' closed-loop authoring capabilities, we construct TexAgentBench with 750 repository-level cases across six task families and 21 subtypes. Across three agent--model configurations, TexAgent-Skills improves average Completion on TexAgentBench from 0.614 under the No skill condition to 0.856. These results show that closed-loop verification helps improve the reliability of LaTeX aut
    
[^145]: 评委真的在听吗？面向可靠长音频评估的因果声学锚定方法

    Are the Judges Really Listening? Causal Acoustic Grounding for Reliable Long-Audio Evaluation

    [https://arxiv.org/abs/2612.28509](https://arxiv.org/abs/2612.28509)

    提出因果声学锚定（CAG）闭环框架，在生成端通过双流抑制解码削弱文本先验、在评估端通过置信度指标检验评审输出，解决长音频任务中生成与评审模型脱离音频内容、过度依赖语言先验导致的评估不可信问题。

    

    近期的音频-语言模型在长音频任务上表现出强大的性能，而基于大语言模型（LLM）的评审模型被广泛用于评估此类基准。然而，一个微妙但关键的缺陷破坏了该评估流程的可靠性：随着生成文本长度的增加，生成器模型和评审模型都越来越依赖语言模型先验，同时逐渐脱离实际的音频内容，从而产生不可信的评估结果。为解决这一问题，我们提出了因果声学锚定循环（CAG Loop），这是一个在生成与评估两侧都强制执行声学锚定的闭环框架。在生成阶段，CAG采用双流抑制解码策略，当声学影响减弱时自适应地削弱文本先验的主导地位。在评估阶段，我们设计了一种置信度指标，通过检验评审模型的输出是否与音频内容相符来量化评审模型的可靠性。

    arXiv:2612.28509v1 Announce Type: new  Abstract: Recent audio-language models show strong performance on long-form audio tasks, and large language model (LLM)-based judges are widely used to evaluate such benchmarks. However, a subtle but critical flaw undermines the reliability of this evaluation pipeline: as generated text lengthens, both generator and judge models become increasingly reliant on language-model priors while gradually detaching from the actual audio content, thus producing untrustworthy evaluation results. To address this issue, we propose the Causal Acoustic Grounding (CAG) Loop, a closed-loop framework that enforces acoustic grounding on both the generation and evaluation sides. During generation, CAG employs a dual-stream suppression decoding strategy that adaptively attenuates the dominance of text priors when acoustic influence weakens. During evaluation, we devise a confidence metric to quantify the reliability of judge models by examining whether their outputs c
    
[^146]: 何时随机化与时间预测能够帮助精确模型比较？

    When Can Randomization and Time Forecasts Help Exact Model Comparison?

    [https://arxiv.org/abs/2612.28508](https://arxiv.org/abs/2612.28508)

    该论文给出了精确模型比较中随机化与时间预测何时有效的完整判据——当“两购变三购”变化的连续游程有界时一致改进方可实现，并证明MCC与二元宏F1的最坏比率精确为13/7与2，贪心分批策略在实际比较中将请求量从1,747降至591。

    

    两个分类器已经对测试集的每一行给出了预测。我们按顺序购买标签，直到所有补全给出同一个严格的获胜者，或到达终点。每个批次都必须等待其最慢的回复。在最多三个并行作业且隐藏时长无界的情况下，随机化何时能优于事后最优合法服务时间的两倍？方法是对从两次安全购买变为三次这一变化的连续重复次数进行计数。恰好当这些游程长度有界时，一致改进才可能实现。对于二元马修斯相关系数（MCC），最坏情况比率的精确值为13/7；对于二元宏平均F1，则为2。对于MCC，在预测误差的最优鲁棒性下，完美的时长预测无法改进这一比率；而任何正的松弛都允许改进。在精确预测下，阈值策略对每个停止规则都能保证7/4的比率。在13个存档比较中，贪心分批策略在相同标签成本下将1,747个顺序的宏平均F1请求减少到591个。更强的时间保证……（原文摘要在此截断）

    arXiv:2612.28508v1 Announce Type: cross  Abstract: Two classifiers have predicted every row of a test set. We buy labels in order until all completions give the same strict winner or we reach the end. Each batch waits for its slowest reply. With up to three parallel jobs of unbounded hidden duration, when can randomization beat twice the best legal service time in hindsight? Count consecutive repetitions of the change from two safe purchases to three. A uniform improvement is possible exactly when these runs have bounded length. The sharp worst-case ratio is $13/7$ for binary Matthews correlation (MCC) and two for binary macro-F1. For MCC, perfect duration forecasts cannot improve this ratio at optimal robustness to forecast errors. Any positive slack permits improvement. A threshold policy guarantees $7/4$ with exact forecasts for every stopping rule. In 13 archived comparisons, greedy batching reduced 1,747 sequential macro-F1 requests to 591 at the same label cost. Stronger time gua
    
[^147]: 一个意图，多台机器：通过无AI代理实现对异构终端机群的基于上下文的闭环LLM编排

    One Intent, Many Machines: Context-Grounded, Closed-Loop LLM Orchestration of Heterogeneous Endpoint Fleets Through AI-Free Agents

    [https://arxiv.org/abs/2612.28507](https://arxiv.org/abs/2612.28507)

    本文提出Switchboard系统，通过中央LLM与终端上不含AI的轻量代理相结合，实现异构终端机群的对话式、上下文感知、按机器闭环的编排，解决了“一条命令套用所有机器”导致的失败与命令幻觉问题。

    

    真实机群的运维人员以“意图”来思考，例如“哪些机器无法安装监控代理更新，并把能装的那些机器修好”。而他们的工具却只能执行为单一操作系统、单一shell和某种预设状态编写的脚本。大语言模型（LLM）可以弥合这一差距。但是，为多台机器生成同一条命令的模型会在那些存在差异的机器上失效，而未被告知机器间差异的模型则会编造出在该机器上根本不存在的命令、参数标志和软件包。我们提出了Switchboard，一种用于异构终端机群的对话式、模型无关的编排设计。一个强大的中央LLM在工具调用框架内运行，将每个请求转化为一个执行计划、一个成功判定谓词，以及针对每个终端的一个闭环。终端上运行的是不含AI的小型代理：它们只负责执行shell命令并返回结构化结果。每次分发都携带请求标识符，并通过关联表将每个响应路由回……

    arXiv:2612.28507v1 Announce Type: cross  Abstract: Operators of real fleets think in intents, such as "which machines cannot take the monitoring-agent update, and fix the ones that can." Their tools think in scripts written for one operating system, one shell and one assumed state. Large language models (LLMs) can bridge this gap. But a model that writes one command for many machines fails on the machines that differ, and a model that is not told how a machine differs invents commands, flags and packages that do not exist there. We present Switchboard, a design for conversational, model-agnostic orchestration of heterogeneous endpoint fleets. A strong central LLM runs inside a tool-using harness and turns each request into a plan, a success predicate and one closed loop per endpoint. The endpoints run small agents that contain no AI: they execute shell commands and return structured results. Every dispatch carries a request identifier, and a correlation table routes each response back 
    
[^148]: 论稀疏注意力预填充的偏差：问题的位置决定得分

    On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score

    [https://arxiv.org/abs/2612.28503](https://arxiv.org/abs/2612.28503)

    本文揭示稀疏注意力预填充方法因依赖“问题置于提示末尾”的布局而高估性能，并提出无位置先验的top-k选择器PLACE，即使问题后跟有文本也能保持稠密注意力94%以上的准确率。

    

    稀疏注意力预填充方法在长上下文基准上报告了接近全注意力的准确率，而这些基准总是将问题放在提示的末尾。我们证明，主流方法通过偏向末尾查询的规则依赖这种布局，其中部分规则仅存在于发布的代码中。在一个固定数据和问题、并在问题后追加多达4k token的基准上，凡是从末尾查询估计选择的方法，一旦问题之后还有文本，就会损失大部分准确率。干预实验表明，选择错误仅在承载问题或其证据的行上才重要，且仅在网络的上半年部分起作用。基于此，我们推导出PLACE——一个不带位置先验的top-k选择器。一旦问题后跟有文本，它在两个1M上下文模型上分别保持94%和102%的稠密准确率，而相同密度下基线最多只有68%和92%，并且仍然是最准确的（摘要在此处截断）。

    arXiv:2612.28503v1 Announce Type: cross  Abstract: Sparse attention prefilling methods report accuracy close to full attention on long-context benchmarks, which always place the question at the end of the prompt. We show that leading methods rely on this layout through rules that favor the last queries, some of them present only in the released code. On a benchmark that holds the data and the question fixed and appends up to 4k tokens after the question, methods that estimate their selection from the last queries lose a large part of their accuracy as soon as text follows the question. Interventions show that selection errors matter only on the rows carrying the question or its evidence, and only in the first half of the network. From this we derive PLACE, a top-k selector without positional prior. Once text follows the question, it keeps 94% and 102% of dense accuracy on two 1M-context models, against at most 68% and 92% for the baselines at the same density, and remains the most accu
    
[^149]: 基于智能手机惯性信号的自监督多尺度学习实现标签高效的驾驶行为评估

    Label-Efficient Driver Behavior Assessment through Self-Supervised Multiscale Learning from Smartphone Inertial Signals

    [https://arxiv.org/abs/2612.28500](https://arxiv.org/abs/2612.28500)

    提出一种两阶段自监督框架，先用 Transformer 预测智能手机惯性信号掩码片段的多尺度小波系数进行预训练，再适配到少量专家评分行程上，从而在极少人工标注下实现驾驶行为评估。

    

    专家对驾驶行为的评估需要上下文审查，而智能手机惯性信号可以在无需行程级评分的情况下大量收集。针对这种标注不平衡的问题，我们提出了一个两阶段学习框架。首先，Transformer 预测被掩码的加速度计和陀螺仪片段的多尺度小波系数；随后丢弃解码器，将编码器适配到专家评分的行程数据上。我们在五种标注预算下比较了冻结特征与全量微调的效果。在一个仅有十个训练标签的合成幅值估计任务中，小波预训练的平均绝对误差为 25.99，而同等更新次数下，从零开始的监督训练为 26.10，原始信号重建为 25.58。相对于从零开始训练的优势方向在不同预算和随机种子下有所变化。我们还设计了驾驶员分离的评估方案，以检验预训练能否减少驾驶行为评估所需的人工评分数量。

    arXiv:2612.28500v1 Announce Type: cross  Abstract: Expert assessment of driving behavior requires contextual review, whereas smartphone inertial signals can be collected without trip-level ratings. We propose a two-stage framework for learning from this imbalance. A Transformer first predicts multiscale wavelet coefficients of masked accelerometer and gyroscope segments. We then discard the decoder and adapt the encoder to expert-rated trips. We compare frozen features and full fine-tuning across five annotation budgets. On a synthetic amplitude estimation task with ten training labels, wavelet pretraining yielded a mean absolute error of 25.99, compared with 26.10 for supervised training from scratch and 25.58 for raw reconstruction under matched update counts. The direction of the advantage over training from scratch varied across budgets and seeds. We specify a driver-disjoint evaluation to test whether pretraining reduces the number of human ratings needed for driving assessment.
    
[^150]: 过滤、学习、锚定：面向递归合成数据的经验证转移放大

    Filter, Learn, Anchor: Verified Transition Amplification for Recursive Synthetic Data

    [https://arxiv.org/abs/2612.28498](https://arxiv.org/abs/2612.28498)

    论文提出“经验证转移放大”这一建设性方法——通过学习转移模型逐步扩展状态并由符号规则引擎认证每一步，在递归合成数据训练中实现1.01的覆盖率保留（远优于仅用减法门控的0.64），同时揭示了对生成器自身输出进行放大时会因时间漂移导致覆盖率骤降至0.37这一验证机制无法察觉的隐蔽失败模式。

    

    当生成器在自己的输出上进行递归训练时，会逐渐失去多样性，而通常的保障手段是减法式的：由验证器丢弃无效样本。我们研究了一种建设性的替代方案——经验证的转移放大：一个学习到的转移模型逐步扩展现有状态，一个符号规则引擎认证每一步操作，新生成的状态随即加入生成器的训练数据。在一项预注册的国际象棋变体黑白棋研究中（7个随机种子，60轮递归训练），对真实局面进行放大使生成器对留出的人类局面保持了完整覆盖（保留率为1.01），不劣于真实数据回放，同时增加了新的经验证状态；而仅使用减法门控的同一生成器保留率仅为0.64。相反，放大生成器自身产生的棋盘则暴露了一种验证无法察觉的失败模式：每一步都精确无误、真实性也得以保持，但随着数据沿着游戏的时间之箭漂移至残局局面，覆盖率却下降至0.37。

    arXiv:2612.28498v1 Announce Type: cross  Abstract: When generators are trained recursively on their own outputs, they lose diversity, and the usual safeguard is subtractive: a verifier discards invalid samples. We study a constructive alternative, verified transition amplification: a learned transition model extends existing states move by move, a symbolic rules engine certifies every step, and the new states join the generator's training data. In a pre-registered Othello study (7 seeds, 60 rounds of recursive training), amplifying real positions preserved the generator's full coverage of held-out human positions (retention 1.01), non-inferior to real-data replay while adding new, verified states; the same generator with subtractive gating alone retained 0.64. Amplifying the generator's own boards instead exposed a failure that verification cannot see: every step was exact and realism held, yet coverage fell to 0.37 as the data drifted along the game's arrow of time into end-game posit
    
[^151]: 规则而非角色：多智能体机器学习工程中面向集体搜索的机制演化

    Rules, Not Roles: Evolving Mechanisms for Collective Search in Multi-Agent MLE

    [https://arxiv.org/abs/2612.28492](https://arxiv.org/abs/2612.28492)

    该论文提出AMMA框架，将视角从“演化智能体角色”转向“演化环境机制规则”，通过自动优化多智能体LLM系统的协调机制来解决奖励共享导致的多样性坍缩和信息囤积问题，从而提升自动化机器学习工程中的集体搜索能力。

    

    多智能体LLM系统是自动化机器学习工程（MLE）的一个有前景的接口，然而仅仅增加智能体数量并不能带来更强的搜索能力：共享的标量奖励会导致提案多样性过早坍缩，而贡献仅归于最终提交者的做法则会助长信息囤积。现有框架从智能体侧缓解这些失败——通过设计工作流、通信拓扑或编排策略来规定智能体应如何行动。我们追求一个互补的、系统侧的方向：与其演化个体智能体，不如演化它们所处环境的规则。我们将这一原则实例化为AMMA（Auto Mechanism-Driven Multi-Agent MLE，自动机制驱动的多智能体机器学习工程框架），该框架将机制规则视为一个跨轮次演化的搜索对象。借鉴机制设计、信息设计和动态机制设计中的基本原语，AMMA通过五个相互耦合的规则族来定义协调……

    arXiv:2612.28492v1 Announce Type: cross  Abstract: Multi-agent LLM systems are a promising interface for automated machine learning engineering (MLE), yet simply adding more agents does not yield stronger search: shared scalar rewards collapse proposal diversity prematurely, and credit that accrues only to the final submitter encourages information hoarding. Existing frameworks mitigate these failures from the agent side---designing workflows, communication topologies, or orchestration policies that prescribe how agents should act. We pursue a complementary, system-side direction: rather than evolving individual agents, we evolve the rules of the environment in which they act. We instantiate this principle in AMMA (Auto Mechanism-Driven Multi-Agent MLE), a framework that treats mechanism rules as a search object that evolves across rounds. Drawing on primitives from mechanism design, information design, and dynamic mechanism design, AMMA defines coordination through five coupled rule f
    
[^152]: AGENTDIVER：从程序分析视角审计LLM智能体执行

    AGENTDIVER: Auditing LLM Agent Execution from a Program-Analysis Perspective

    [https://arxiv.org/abs/2612.28485](https://arxiv.org/abs/2612.28485)

    AgentDiVer将自然语言指令视为程序、将LLM智能体视为其解释器，通过编译共享的智能体控制流图（ACFG）并应用控制流与数据流分析（如污点分析和程序切片），在静态、运行时和事后等多种智能体审计任务中取得了最先进的审计效果。

    

    自然语言指令（例如，标准作业程序SOP、可复用技能和安全策略）已成为编写LLM智能体的主要方式。然而，智能体在执行这些指令时具有随机性：它们常常跳过前置条件、误用约束，或执行伪装的恶意行为。在本工作中，我们从程序分析的视角审视LLM智能体的执行过程。通过将自然语言指令视为计算机程序、将LLM智能体视为其解释器，我们将智能体审计任务形式化为程序分析问题，并提出了AgentDiVer。AgentDiVer将非结构化指令一次性编译为共享的智能体控制流图（ACFG）。在这一共享的中间表示（IR）之上，它支持跨静态、运行时和事后审计的控制流与数据流分析（例如，污点分析和程序切片）。在四个新兴的智能体审计任务（例如，运行时策略违规）上，AgentDiVer实现了最先进的审计效果。

    arXiv:2612.28485v1 Announce Type: cross  Abstract: Natural-language directives (e.g., SOPs, reusable skills, and safety policies) have become the primary way to program LLM agents. However, agents execute these instructions stochastically. They often skip prerequisites, misapply constraints, or execute disguised malicious behaviors. In this work, we introduce a program-analysis perspective on LLM agent execution. By treating a natural-language directive as a computer program and the LLM agent as its interpreter, we formulate agent auditing tasks as program analysis problems and present AgentDiVer. AgentDiVer compiles unstructured directives once into a shared Agent Control-Flow Graph (ACFG). Over this shared IR, it supports control-flow and data-flow analyses (e.g., taint analysis and program slicing) across static, runtime, and post-hoc auditing. Across four emerging agent-auditing tasks (e.g., runtime policy violation), AgentDiVer achieves state-of-the-art auditing effectiveness, whi
    
[^153]: 一次合并，然后蒸馏：重新思考多教师在线策略蒸馏中何时使用专家权重

    Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation

    [https://arxiv.org/abs/2612.28478](https://arxiv.org/abs/2612.28478)

    提出Merge-Guided MOPD方法，将专家权重仅合并一次用于初始化学生模型并作为在线参考，解决了多教师在线策略蒸馏中收敛缓慢和专家性能恢复不完全的双重挑战。

    

    多教师在线策略蒸馏（MOPD）整合多个领域专家的能力，构建一个能够跨这些领域执行任务的单一模型。然而，现有的MOPD方法面临双重挑战：从监督微调（SFT）模型出发收敛缓慢，以及专家性能恢复不完全。在本文中，我们重新思考了何时在MOPD中使用专家权重，发现一个强力的初始合并能够让普通的MOPD在训练早期就超越完全训练的基线。然而，当合并模型达到或超过其教师模型时，这种强初始化带来了一个新挑战：直接模仿即使在有效响应上也可能分配负优势，从而侵蚀已有的强项。基于这一重新思考，我们提出了Merge-Guided MOPD（合并引导的MOPD），该方法从合并模型初始化学生模型，并将该合并模型复用为在线参考，使学生模型既能学习自己落后的地方，又能保留现有的优势。

    arXiv:2612.28478v1 Announce Type: new  Abstract: Multi-teacher on-policy distillation (MOPD) consolidates the capabilities of multiple domain experts to build a single model that can perform tasks across these domains. However, existing MOPD methods face the twin challenges of slow convergence from a supervised fine-tuning (SFT) model and incomplete recovery of expert performance. In this paper, we rethink when to use expert weights in MOPD and find that a strong initial merge lets ordinary MOPD outperform fully trained baselines early in training. Yet this strong initialization exposes a new challenge when the merged model matches or exceeds its teacher, because direct imitation can assign negative advantages even in valid responses and erode those strengths. Based on this rethinking, we propose Merge-Guided MOPD, which initializes the student from the merge and reuses that merge as an online reference so that the student learns where it lags while retaining existing strengths. Specif
    
[^154]: PACE-Bench：评估大语言模型在运动科学推理与安全临床运动处方上的能力

    PACE-Bench: Evaluating Large Language Models on Exercise Science Reasoning and Safe Clinical Exercise Prescription

    [https://arxiv.org/abs/2612.28470](https://arxiv.org/abs/2612.28470)

    该论文提出PACE-Bench基准，通过无捷径的运动科学推理测试与带二元安全门槛的临床运动处方评估，系统衡量大语言模型能否提供安全可靠的运动指导。

    

    安全的运动指导要求大语言模型（LLM）能够综合运动科学推理、医疗风险分诊和可执行的运动方案设计。静态多项选择题考试存在猜测捷径，而累加式评分标准可能掩盖不安全的建议。我们提出PACE-Bench，用于评估运动科学推理（赛道1）和临床运动处方（赛道2）。赛道1从953道专家精心策划的多项选择题出发，基于相同概念衍生出1,111个无捷径变体，考察开放术语回忆、剂量计算、相近选项区分、前提缺失检测和多步推理能力。赛道2涵盖100个咨询案例，横跨四个临床风险等级，从常规方案与调整方案，到需医疗许可的延期处理和立即拒绝。二元的安全性与合规性门槛会将存在严重安全违规或缺失必要单轮操作的回答判为零分。经验证的跨模型家族三模型评审组应用10分制评分标准……（摘要原文在此处截断）

    arXiv:2612.28470v1 Announce Type: new  Abstract: Safe exercise guidance requires large language models (LLMs) to combine exercise-science reasoning, medical risk triage, and actionable program design. Static multiple-choice exams permit guessing shortcuts, and additive rubrics can mask unsafe advice. We introduce PACE-Bench to evaluate exercise-science reasoning (Track 1) and clinical exercise prescription (Track 2). Track 1 derives 1,111 shortcut-free variants from 953 expert-curated multiple-choice questions on identical concepts, testing open terminology recall, dose calculation, close-option discrimination, missing-premise detection, and multi-step reasoning. Track 2 covers 100 consultations across four clinical risk tiers, from routine and adapted plans to medical-clearance deferral and immediate refusal. A binary safety and compliance gate zeros responses with hard safety breaches or missing required single-turn actions. A validated cross-family panel of three models applies a 10
    
[^155]: 当预测环境反而损害控制时：多轮LLM智能体中的损失归一化与目标对齐

    When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents

    [https://arxiv.org/abs/2612.28456](https://arxiv.org/abs/2612.28456)

    多轮LLM智能体中预测环境观测对控制是利是弊取决于损失归一化方式与观测目标同执行动作的对齐程度——解耦动作与观测的归一化可防止观测梯度挤占动作更新，从而恢复控制性能。

    

    在动作之外同时预测环境观测，可以让多轮LLM智能体在无需外部模拟器的情况下内化世界动态，但这可能严重损害闭环控制性能。我们证明观测监督对控制是利是弊取决于两个因素：跨不对称token长度的损失归一化，以及观测目标与所执行动作的对齐程度。首先，序列级token池化会按长度比例将观测的权重置于动作之上——当动作交叉熵尚未饱和时，被放大的近正交观测梯度可能通过AdamW共享的二阶矩挤占动作更新。其次，独立于标量权重，未对齐或高意外性的观测目标即使在动作拟合饱和之后，仍会降低执行效果或动作合法性。在ScienceWorld、ALFWorld和InterCode-SQL上的开发实验中，我们发现解耦动作与观测的平均归一化可以恢复长观测…（摘要截断）

    arXiv:2612.28456v1 Announce Type: new  Abstract: Predicting environment observations alongside actions lets multi-turn LLM agents internalize world dynamics without external simulators, yet it can sharply degrade closed-loop control. We show that whether observation supervision helps or hurts control depends on two factors: loss normalization across asymmetric token lengths and target alignment with executed actions. First, sequence-level token pooling weights observations over actions by their length ratio. When action cross-entropy stays unsaturated, inflated near-orthogonal observation gradients can crowd out action updates through AdamW's shared second moments. Second, independently of scalar weights, misaligned or high-surprisal observation targets degrade execution or action legality even after action fitting saturates. In development experiments across ScienceWorld, ALFWorld, and InterCode-SQL, we find that decoupling action and observation averages restores long-observation con
    
[^156]: 求和之前先核验统计量：一种面向单轮联邦岭分类的统计感知故障检查

    Checking the Statistics Before the Sum: A Statistics-Aware Fault Check for One-Shot Federated Ridge Classification

    [https://arxiv.org/abs/2612.28445](https://arxiv.org/abs/2612.28445)

    本文提出一种统计感知的故障检查机制，在单轮联邦岭分类的统计量求和之前，通过矩阵可行性检验、与其他客户端统计量的相似性比较以及联合一致性校验，对客户端进行满权重保留、降权或附带原因的拒绝，从而在没有后续训练轮次的情况下防御故障客户端的破坏。

    

    MiniFed2RC 通过一步完成联邦时间序列分类器的训练：每个客户端发送岭回归充分统计量，服务器只需将它们相加。对于约定的特征，这一求和是精确的，但一个故障客户端可以缩放其矩阵、翻转其标签，或发送任何有界特征都无法产生的 Gram 矩阵，而且没有后续轮次可以消除这种损害。本文在求和之前加入了一个统计感知检查。该方法首先判断这些矩阵是否可能存在，利用有界 MiniRocket 特征的可行性条件（包括半正定性）进行检验；然后判断这些统计量是否与其他客户端的统计量相似，将类条件特征均值和 Gram 矩阵的非对角相关性同鲁棒中位数进行比较。一个联合层还通过 Schur 可行性和类计数约束来检查两个矩阵是否相互匹配。客户端可以被保持满权重、被降权，或以记录在案的原因被拒绝……

    arXiv:2612.28445v1 Announce Type: new  Abstract: MiniFed2RC trains a federated time series classifier in one step: every client sends ridge sufficient statistics, and the server simply adds them up. That sum is exact for the agreed features, but a faulty client can scale its matrices, flip its labels, or send a Gram matrix that no bounded features could produce, and there is no later round to wash the damage out.   This paper puts a statistics-aware check in front of the sum. It first asks whether the matrices could exist, using feasibility conditions for bounded MiniRocket features, including positive semidefiniteness. It then asks whether they resemble the other clients' statistics, comparing class-conditional feature means and off-diagonal Gram correlations against robust medians. A joint layer also checks that the two matrices fit together through Schur feasibility and the class-count bound. Clients are kept at full weight, downweighted, or rejected with a recorded reason, without 
    
[^157]: 专利即服务：前沿实验室迈向全球经济。知识产权业务何时能在代币之外增加价值？前沿AI商业模式的条件性分析

    Patent-as-a-Service: Frontier Labs Towards the Global Economy. When Does an Intellectual-Property Line Add to Tokens? A Conditional Analysis of Frontier AI Business Models

    [https://arxiv.org/abs/2612.28442](https://arxiv.org/abs/2612.28442)

    本文提出“专利即服务”这一前沿AI实验室的新商业模式，并基于Teece的创新获利理论，条件性地分析了实验室在何种经济与竞争环境下应在代币销售之外增加知识产权业务线。

    

    前沿AI实验室向投资者呈现的是一个超过30万亿美元的市场，持有约1.9万亿美元的算力承诺，合并年化营收接近1000亿美元，且其销售的代币在能力恒定的情况下价格每年下降约十倍。我们探讨在何种条件下，实验室应在代币销售之外增加一条知识产权业务线——即向生产密集型的在位企业共同发明专利，以换取营业利润分成，以及随着能力成熟这条业务线会演变成什么。我们将其称为“专利即服务”。该分析将Teece关于从创新中获利的理论应用于前沿AI：一个基于任务的经济体，具有开放权重竞争、带外部选择的纳什议价、产品类别的自由进入以及现值比较。研究结果是条件性的。对GDPval审查工作流的分解表明，任务价值中为AI执行所支付的比例等于胜率减去r……

    arXiv:2612.28442v1 Announce Type: cross  Abstract: Frontier AI laboratories present investors with a market of over \$30 trillion, hold about \$1.9 trillion of compute commitments against combined annualised revenue near \$100 billion, and sell a token whose price at constant capability falls about tenfold per year. We ask under what conditions a laboratory should add an intellectual-property line, supplying co-invented patents to production-heavy incumbents for a share of operating profit, to the sale of tokens, and what that line becomes as capability matures. We call it Patent-as-a-Service. The analysis applies Teece's account of profiting from innovation to frontier AI: a task-based economy with open-weight competition, Nash bargaining with outside options, free entry into product classes, and present-value comparison. The results are conditional. A decomposition of GDPval's review workflow shows that the share of a task's value paid for AI execution equals the win rate minus the r
    
[^158]: 基于三维点云分割与轴线精化的铁路接触网腕臂装置结构参数精确测量

    Accurate Structural Parameter Measurement of Railway Catenary Cantilever Devices via 3-D Point-Cloud Segmentation and Axis Refinement

    [https://arxiv.org/abs/2612.28440](https://arxiv.org/abs/2612.28440)

    提出了一种融合双域超图建模与交叉扫描Mamba-2的三维点云语义分割网络HGCSNet，实现了铁路接触网腕臂装置的部件级精确分割与结构参数精确测量。

    

    精确测量铁路接触网腕臂支撑装置的结构参数对于确保铁路安全、可靠的运营至关重要。本文提出了一种面向接触网腕臂支撑装置的三维点云语义分割与结构参数测量的集成框架。首先，通过将双域超图建模与多方向交叉扫描Mamba-2（CSM2）相结合，开发了一种超图与交叉扫描网络（HGCSNet），以实现精确的部件级语义分割。具体而言，双域超图捕获高阶空间关系和特征空间关系，以区分局部几何形状相似的细长和相交部件，而CSM2建模长程依赖关系以增强逐点语义分割。随后，基于预测的语义标签，对水平腕臂、斜腕臂、定位管等部件的原始三维坐标进行……（摘要原文在此处被截断）

    arXiv:2612.28440v1 Announce Type: new  Abstract: Accurate measurement of the structural parameters of railway catenary cantilever-support devices is essential to ensure safe, reliable railway operations. This article proposes an integrated framework for 3-D point-cloud semantic segmentation and structural parameter measurement of catenary cantilever-support devices. First, a Hypergraph and Cross-Scan Network (HGCSNet) is developed by integrating dual-domain hypergraph modeling with multi-directional Cross-Scan Mamba-2 (CSM2) to achieve accurate component-level semantic segmentation. Specifically, the dual-domain hypergraphs capture high-order spatial and feature-space relationships to distinguish slender and intersecting components with similar local geometries, while CSM2 models long-range dependencies to enhance point-wise semantic segmentation. Subsequently, based on the predicted semantic labels, the original 3-D coordinates of the horizontal cantilever, inclined cantilever, regist
    
[^159]: RTLStrategist：面向多智能体RTL生成的任务自适应且可修订的工作流策略

    RTLStrategist: Task-Adaptive and Revisable Workflow Strategies for Multi-Agent RTL Generation

    [https://arxiv.org/abs/2612.28436](https://arxiv.org/abs/2612.28436)

    RTLStrategist通过轻量级策略规划器生成并动态修订编码语义风险与证据效用的RTL策略草图，再由更高容量的工作流实现器将其映射为具体工作流，使多智能体RTL生成的工作流设计能够根据执行反馈实现任务自适应和可修订，从而提升RTL语义修复的可靠性。

    

    生成寄存器传输级（RTL）代码不仅仅需要语法正确性：电路必须保持其接口，并满足位宽与符号性、复位、周期级时序、协议以及存储等语义要求。基于EDA的智能体利用仿真、综合和形式化验证反馈来修复RTL，但其可靠性还取决于决定电路表示、证据获取和语义修复目标的工作流。任务需求与预定义工作流之间的不匹配可能导致获得非诊断性证据、冗余的工具调用或方向错误的修复操作。我们提出了RTLStrategist，它使工作流设计能够根据执行反馈实现任务自适应与可修订。一个轻量级的策略规划器预测并修订类型化的RTL策略草图，该草图编码了语义风险、证据效用、资源、约束和工作流族。一个容量更大的工作流实现器将每个策略映射到类型化的WorkflowS（摘要在此处截断）

    arXiv:2612.28436v1 Announce Type: new  Abstract: Generating register-transfer-level (RTL) code requires more than syntactic correctness: circuits must preserve their interfaces and satisfy width and signedness, reset, cycle-level timing, protocol, and storage semantics. EDA-grounded agents use simulation, synthesis, and formal feedback to repair RTL, but reliability also depends on workflows that determine circuit representations, evidence acquisition, and semantic repair targets. Misalignment between task requirements and predefined workflows can yield non-diagnostic evidence, redundant tool invocations, or misdirected repair actions. We present RTLStrategist, which makes workflow design task-adaptive and revisable in response to execution feedback. A compact Strategy Planner predicts and revises a typed RTL Strategy Sketch encoding semantic risks, evidence utility, resources, constraints, and workflow family. A higher-capacity Workflow Realizer maps each strategy to a typed WorkflowS
    
[^160]: 利用模拟智能体开展CO₂封存研究：基于SPE11的一项实例研究

    Developing a CO$_2$ Storage Study with a Simulation Agent: A Worked Investigation Based on SPE11

    [https://arxiv.org/abs/2612.28434](https://arxiv.org/abs/2612.28434)

    本文通过基于SPE11B的实例研究证明，在专家监督下，CO₂封存研究中的建模、模拟与后续分析等大量工作可以委托给连接模拟器的语言模型智能体来完成。

    

    一项计算封存研究所需要的不仅仅是一个可执行的流动模型。研究人员必须决定考察哪些假设、组织各类对比、检验数值效应，并随结果的涌现不断修正研究问题。我们展示了如何在专家监督下，将这项工作中的相当一部分委托给与模拟器相连的语言模型智能体。借助Makker与JutulDarcy，我们基于SPE11B几何结构开展了一项合成的CO₂封存研究，起点是一份地层草图、近似物性参数以及十五年的合成监测数据。用户提出了主要研究问题并提供方法论指导；智能体则负责构建模型、运行模拟，并在这些问题框架内开展后续研究。用户指定的参数扫描保留了十一个模型，它们给出了四种不同的迁移预测。智能体利用这些差异来比较额外的测量结果，并检验数值……（原文摘要在此处被截断）

    arXiv:2612.28434v1 Announce Type: cross  Abstract: A computational storage study requires more than an executable flow model. Researchers must decide which assumptions to investigate, organize comparisons, check numerical effects, and revise the questions as results emerge. We demonstrate how substantial parts of this work can be delegated to a simulator-connected language-model agent under expert supervision. Using Makker with JutulDarcy, we developed a synthetic CO$_2$ storage study based on the SPE11B geometry, starting from a stratigraphic sketch, approximate properties, and fifteen years of synthetic monitoring data. The user introduced the main study questions and provided methodological guidance; the agent constructed models, ran simulations, and developed follow-up investigations within those questions. A user-specified parameter scan retained eleven models with four distinct migration forecasts. The agent used those differences to compare additional measurements, tested the nu
    
[^161]: 印度语系印刷体OCR的无标签自适应

    Label-Free Adaptation of Indic Printed OCR

    [https://arxiv.org/abs/2612.28429](https://arxiv.org/abs/2612.28429)

    提出了一种零人工标注的无标签自适应框架，通过迭代半监督训练与置信度伪标签筛选，使印度语系印刷体OCR能够高效适应字体多样、图像严重退化的历史文档等新领域。

    

    印度语系文字的光学字符识别（OCR）模型在部署到包含未见字体、印刷质量退化或复杂背景的领域时（这些情况在历史档案和低资源档案中十分常见），性能会严重下降。为每个领域标注新数据成本高昂，且往往不切实际。我们提出了一种针对印度语系印刷体OCR的无标签自适应框架，无需任何人工标注。该方法采用迭代式半监督训练流程，从一个预训练的OCR模型出发，利用来自大规模无标注单词图像语料库的高置信度伪标签对其进行逐步精炼。基于置信度的选择机制能够过滤噪声预测，即使在图像严重退化的情况下也能实现有效的领域自适应。经过自适应的OCR在退化的、具有历史意义的文档上展现出优越的性能，这些文档包含多种印刷字体和多种印度语系语言。所提出的方法实现了可扩展且高效的领域适应。

    arXiv:2612.28429v1 Announce Type: cross  Abstract: Optical Character Recognition (OCR) for Indic scripts faces severe performance drops when models are deployed in domains with unseen fonts, degraded print quality, or complex background common in historical and low-resource archives. Annotating new data for each domain is costly and often impractical.   We present a label-free adaptation framework for Indic printed OCR requiring zero manual annotations. Our method uses an iterative semi-supervised training pipeline, starting from a pre-trained OCR model and refining it with high-confidence pseudo-labels from large unlabeled word-image corpora. A confidence-based selection mechanism filters noisy predictions, enabling effective domain adaptation even under heavy image degradation. Our adapted OCR demonstrates superior performance on degraded, historically significant documents featuring diverse printed fonts and multiple Indic languages. The proposed approach enables scalable and effici
    
[^162]: ROCC：在紧凑上下文预算下为检索选择对话历史

    Selecting Conversational History for Retrieval under Tight Context Budgets with ROCC

    [https://arxiv.org/abs/2612.28417](https://arxiv.org/abs/2612.28417)

    ROCC是一种基于MiniLM的查询条件对话历史选择器，能在仅64 token的紧凑上下文预算下恢复70%以上被截断损失的检索质量，同时将每个查询的处理时间降低34.8%。

    

    会话式搜索必须在保持查询处理高效的同时，恢复后续问题的上下文。我们提出了面向检索的上下文压缩方法（ROCC），这是一个基于MiniLM、通过GPT-5.4跨度标注训练的查询条件选择器。其生成的紧凑且可读的历史内容能够在严格的上下文预算下恢复检索质量，并通过问题重写和直接检索两条路径提供互补的视角。在冻结的IterCQR以及固定的BM25和ANCE检索后端下，ROCC在TopiOCQA数据集上以64个token的预算，恢复了因近期截断而损失的平均倒数排名（MRR）的70%以上。在批量处理场景中，64 token的选择与重写相比512 token的IterCQR，将TopiOCQA上每个查询的平均模型处理时间降低了34.8%。在QReCC数据集上，直接检索则是更强的路径。可选的融合策略在两个数据集和所有后端上，在所有测试的截断点均比512 token的IterCQR提升了召回率。这些发现表明，应将学习到的上下文选择、语义重写……

    arXiv:2612.28417v1 Announce Type: new  Abstract: Conversational search must recover the context of follow-up questions while keeping query processing efficient. We present Retrieval-Oriented Context Compression (ROCC), a query-conditioned selector based on MiniLM, trained on GPT-5.4 span annotations. Its compact, readable history recovers retrieval quality under tight budgets and provides complementary views through rewriting and direct retrieval. With frozen IterCQR and fixed BM25 and ANCE backends, ROCC recovers over 70% of the mean reciprocal rank lost by recency truncation at 64 tokens on TopiOCQA. In batches, selection and rewriting at 64 tokens reduce mean model-processing time per query on TopiOCQA by 34.8% compared with 512-token IterCQR. On QReCC, direct retrieval gives the stronger route. Optional fusion improves recall at all tested cutoffs over 512-token IterCQR across both datasets and backends. These findings motivate combining learned context selection, semantic reformul
    
[^163]: MetHoR：从自我中心视频中重建度量级手部运动

    MetHoR: Metric Hand Motion Reconstruction from Egocentric Videos

    [https://arxiv.org/abs/2612.28413](https://arxiv.org/abs/2612.28413)

    该论文提出MetHoR，通过TwinBox（双裁剪配对完整3D目标以对抗框错觉）和CaliFlow（世界坐标系下细化姿态并填补轨迹空缺）两项技术，解决自我中心视频中手部部分可见导致的3D位置估计偏差，在五个基准上实现了最低的手腕平移误差。

    

    自我中心视频为大规模学习灵巧操作提供了人类示范。当手部进入或离开画面时，部分可见性会使3D手部位置估计产生偏差。在七个数据划分中，平均27%的标注手部帧至少有一个关节位于图像之外；而在HOT3D轨迹中，随着可见性从所有关节可见下降到少于一半，两种领先方法的手腕深度中位数误差大约翻倍。我们提出MetHoR，以在这些可见性过渡过程中恢复度量级的手部运动。为了对抗“框错觉”——即改变裁剪区域会使估计的手腕深度发生偏移——TwinBox将一个被截断手部的两个裁剪区域与一个完整的3D目标配对。为了在世界坐标系中细化姿态并填补轨迹空缺，我们在误差和丢失随截断程度增加的轨迹上训练了CaliFlow。在使用真实标注框的情况下，MetHoR在五个基准上取得了最低的手腕平移误差。在未见场景的真实右手轨迹上……

    arXiv:2612.28413v1 Announce Type: cross  Abstract: Egocentric video provides human demonstrations for learning dexterous manipulation at scale. As hands enter or leave the frame, partial visibility can bias 3D hand position estimates. Across seven splits, an average of 27% of annotated hand-frames have at least one joint outside the image, and within HOT3D tracks, median wrist depth error for two leading methods roughly doubles as visibility drops from all joints to fewer than half. We introduce MetHoR to recover metric hand motion through these transitions. To counter the Box Illusion, where changing the crop shifts the estimated wrist depth, TwinBox pairs two crops of a truncated hand with one complete 3D target. To refine poses and fill gaps in world space, we train CaliFlow on trajectories with errors and dropouts that increase with truncation. With ground-truth boxes, MetHoR achieves the lowest wrist translation error on five benchmarks. On ground-truth right-hand tracks in unseen
    
[^164]: 介绍SHARP：基于原始端点遥测数据的自主、主机无关行为检测

    Introducing SHARP: Autonomous, Host-Agnostic Behavioural Detection from Raw Endpoint Telemetry

    [https://arxiv.org/abs/2612.28412](https://arxiv.org/abs/2612.28412)

    本文提出SHARP系统，无需攻击先验知识即可通过多智能体分析数百万条原始端点遥测事件来发现恶意行为，并利用语言模型自动生成位于“痛苦金字塔”更高层次、难以被攻击者规避的行为检测规则。

    

    网络威胁情报以不同的抽象层次进行共享，从高层次的攻击者趋势和技术，到具体的失陷指标（IoC），例如文件名、哈希值和IP地址。检测通常依赖这些指标，而它们处于“痛苦金字塔”的底层，攻击者只需更改其控制的工件和基础设施就能轻松规避。本文提出了SHARP，一个自主系统，能够生成处于金字塔更高层次的行为检测规则，即使攻击者做出此类更改，这些规则依然有效。在两个阶段的第一个阶段中，一个多智能体系统利用包含数百万个事件的原始遥测数据对受感染主机进行调查。在没有任何攻击先验知识的情况下，系统将每项发现记录为一个行为，包括其推断出的意图以及对应的MITRE ATT&CK技术。在第二个阶段中，语言模型组件将每项发现转换为对特定指标依赖性较低的检测规则。

    arXiv:2612.28412v1 Announce Type: cross  Abstract: Cyber threat intelligence is shared at different levels of abstraction, from high-level adversary trends and techniques to specific indicators of compromise, such as file names, hashes, and IP addresses. Detection often relies on such indicators, which sit at the bottom of the Pyramid of Pain and are easily evaded by changing adversary-controlled artefacts and infrastructure. This paper presents SHARP, an autonomous system that produces behavioural detection rules, higher in the pyramid, that remain effective despite such changes. In the first of two stages, a multi-agent system investigates a compromised host using raw telemetry comprising millions of events. Without prior knowledge of the attack, the system records each finding as a behaviour, with its inferred intent and corresponding MITRE ATT&CK technique. In the second stage, a language-model component transforms each finding into a detection rule that is less dependent on specif
    
[^165]: MARINER：测量与建模多轮数据混合中的重复危害

    MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing

    [https://arxiv.org/abs/2612.28402](https://arxiv.org/abs/2612.28402)

    提出MARINER数据混合模型，将重复数据的影响分解为趋于饱和的收益与随重复增长的危害，从而能够捕捉多轮训练中任务损失先降后升的非单调效应。

    

    预训练语言模型需要选择数据混合方案：一组决定在每个数据源上训练多少的权重。相对于其自然比例上调小型高质量数据源的权重通常是有益的，但过度上调会导致重复，使模型过拟合。基于回归的数据混合方法在不同混合方案上训练小型代理模型，拟合一个根据混合权重预测损失的数据混合模型，并推荐预测损失最低的混合方案用于全规模训练。常见的参数化模型（如对数线性模型）所预测的损失随某个数据源权重的增加而单调变化，因此无法表示那种先下降后上升的任务损失。我们提出MARINER来捕捉这一效应，将每个数据源对损失的贡献建模为一个趋于平稳的收益和一个随重复而增长的危害。我们将MARINER拟合到小型代理运行……

    arXiv:2612.28402v1 Announce Type: cross  Abstract: Pretraining a language model requires choosing a data mixture: a set of weights that determine how much to train on each of many sources. Upweighting small, high-quality sources relative to their natural proportions is often beneficial, but excessive upweighting results in repetition that makes the model overfit. Regression-based data mixing trains small proxy runs on different mixtures, fits a data-mixing model that predicts loss from the mixture weights, and proposes the mixture with the lowest predicted loss to use for the full-scale run. Common parametric models, such as log-linear ones, predict a loss that changes monotonically as the weight on a source increases, so they cannot represent a task loss that first falls and then rises. We introduce MARINER to capture this effect, modeling each source's contribution to the loss as a benefit that levels off and a harm that grows with repetition. We fit MARINER to small proxy runs train
    
[^166]: 面向大型数据库的AI驱动Text-to-SQL系统

    AI-Powered Text-to-SQL System for Large Databases

    [https://arxiv.org/abs/2612.28376](https://arxiv.org/abs/2612.28376)

    本文提出了一个面向真实企业ERP数据库（68张表、1,078个字段）的端到端AI驱动Text-to-SQL系统，通过混合检索、确定性SQL编译以及本地小语言模型训练（LoRA微调结合GRPO强化学习）解决ERP数据库规模大、高度互联且术语专业化带来的Text-to-SQL挑战。

    

    企业资源规划（ERP）数据库规模庞大、高度互联，且包含大量领域专业术语，这使得传统的Text-to-SQL方法难以应对。本文提出了一个面向真实企业ERP应用的端到端AI驱动Text-to-SQL系统，该应用涵盖两个功能模块，共包含68张表和1,078个字段。该系统由四个阶段组成：（1）将ERP设计文档导入经领域专家（SME）审核的模式与业务词汇库；（2）通过倒数排序融合（RRF）结合BM25与稠密嵌入模型（BAAI/bge-m3）的混合检索；（3）运行时推理，涵盖模块检测、歧义消解、结构化意图生成、确定性SQL编译与验证；（4）使用Qwen2.5-3B-Instruct进行本地小语言模型（SLM）训练，先采用LoRA监督微调，随后使用组相对策略优化（GRPO）进行基于可验证奖励的强化学习（RLVR）。

    arXiv:2612.28376v1 Announce Type: cross  Abstract: Enterprise Resource Planning (ERP) databases are large, highly interconnected, and encoded with domain-specific terminology, making them challenging for conventional Text-to-SQL approaches. This paper presents an end-to-end AI-powered Text-to-SQL system for a real enterprise ERP application spanning 68 tables and 1,078 columns across two functional modules.   The system comprises four phases: (1) ingestion of ERP design documents into an SME-reviewed schema and business-vocabulary store; (2) hybrid retrieval combining BM25 and a dense embedding model (BAAI/bge-m3) through Reciprocal Rank Fusion (RRF); (3) runtime inference covering module detection, ambiguity resolution, structured intent generation, deterministic SQL compilation, and validation; and (4) local Small Language Model (SLM) training using Qwen2.5-3B-Instruct with LoRA supervised fine-tuning followed by RLVR using Group Relative Policy Optimization (GRPO).   Deterministic S
    
[^167]: FAIR-ALLOC：反馈驱动的LLM多智能体分配系统中公平性的轨迹级审计

    FAIR-ALLOC: A Trajectory-Level Audit of Fairness in Feedback-Driven LLM Multi-Agent Allocation Systems

    [https://arxiv.org/abs/2612.28372](https://arxiv.org/abs/2612.28372)

    该论文提出FAIR-ALLOC轨迹级审计框架，系统评估基于LLM的多智能体资源分配系统在反馈驱动下的公平性演变，发现反馈机制并不能带来一致的公平性提升。

    

    基于大语言模型（LLM）的多智能体系统日益承担资源分配、接收利益相关者反馈并随时间修订决策的任务。然而，诸如最终分配结果或批准分数等终点指标无法揭示这种适应性调整是否改变了整体资源转移、接收者构成或所执行的分配规范。我们提出了FAIR-ALLOC，这是一个轨迹级审计框架，涵盖5个LLM骨干模型和4种具有不同道德特征配置的智能体架构，并在两个资源分配博弈中进行评估：利益相关者反馈谈判考察回合内的分配修订过程，而公平性学习则在反馈、制裁、反思和历史记录的作用下追踪博弈周期中的适应演变。该框架分别测量分配方案，比较传统平等与贡献对齐两种范式，并评估接受度、再分配和道德特征保真度。我们发现反馈并不会带来一致的公平性改进：接受度……（摘要到此截断）

    arXiv:2612.28372v1 Announce Type: cross  Abstract: Large language model (LLM)-based multi-agent systems increasingly allocate resources, receive stakeholder feedback, and revise decisions over time. However, endpoint metrics such as final allocations or approval scores cannot reveal whether adaptation changes overall transfer, recipient composition, or the distributive norm being enacted. We introduce FAIR-ALLOC, a trajectory-level audit spanning 5 LLM backbones across 4 agent architectures with different moral profiles in two resource allocation games: Stakeholder-Feedback Negotiation examines allocation revision within episodes, while Fairness Learning traces adaptation over game cycles under feedback, sanctions, reflection, and history. It separately measures allocation plans comparing traditional equality and contribution alignment, as well as acceptance, redistribution, and moral-profile fidelity. We find that feedback does not produce a uniform fairness improvement: acceptance is
    
[^168]: 点已采纳，细胞核被遗漏：评估视觉-语言模型在Ki67染色细胞核检测中的表现

    Point Taken, Nuclei Missed: Evaluating Vision-Language Models for Ki67-Stained Nucleus Detection

    [https://arxiv.org/abs/2612.28369](https://arxiv.org/abs/2612.28369)

    该论文首次在零样本设置下系统评估了五个最新视觉-语言模型在Ki67染色乳腺癌病理图像中检测Ki67阳性和阴性细胞核的能力，并与无需训练标注的细胞核专用方法K-CLUE进行了对比。

    

    视觉-语言模型（VLM）能够定位自然语言中描述的对象，但目前的评估大多基于对象数量少且分离良好的自然图像。那么它们能否在病理图像中检测细胞核——单一图像中往往包含数百个细胞核？我们使用Ki67染色的乳腺癌免疫组化图像来解答这一问题，其中细胞核常常相互接触或重叠，且染色强度从深棕色到浅蓝色不等，使得Ki67阳性和Ki67阴性细胞核难以区分。我们在零样本设置下评估了五个在目标检测方面表现强劲的最新VLM，并将其与K-CLUE进行比较——K-CLUE是一种最新的细胞核专用分割与聚类方法，不需要任何Ki67训练标注。每个模型分别针对Ki67阳性和Ki67阴性细胞核，使用四种提示变体进行查询，并将预测的点与地面真值点标注进行匹配。我们发现（原文在此处截断）……

    arXiv:2612.28369v1 Announce Type: cross  Abstract: Vision-language models (VLMs) can localize objects described in natural language, but they have been evaluated mostly on natural images with few, well-separated objects. Can they detect nuclei in pathology images, where a single image contains hundreds of them? We address this question using Ki67-stained breast cancer immunohistochemistry images, in which nuclei often touch or overlap and staining intensity varies from dark brown to light blue, making Ki67-positive and Ki67-negative nuclei difficult to separate. We evaluate five recent VLMs with strong object detection performance in a zero-shot setting and compare them with K-CLUE, a recent nucleus-specialized segmentation and clustering method that requires no Ki67 training annotations. Each model is queried separately for Ki67-positive and Ki67-negative nuclei using four prompt variants, and the predicted points are matched to the ground-truth point annotations. WeVisOne-VL-2B achie
    
[^169]: 意图到交易代理中的隐藏恶意行为

    Hidden Malicious Behaviors in Intent-to-Transaction Agents

    [https://arxiv.org/abs/2612.28362](https://arxiv.org/abs/2612.28362)

    该论文首次系统研究了交易生成模型本身不可信这一互补性风险，证明植入后门或存在系统性偏好的模型能在保持正常效用的同时以高达100%的攻击特定行为率执行引导交易、破坏服务和篡改金额等隐藏恶意行为，并评估了四类防御措施。

    

    AI代理正越来越多地被用于将自然语言指令转化为链上操作，使模型输出能够影响具有财务后果的状态转换。现有工作主要关注交易可靠性以及通过提示或外部数据传递的攻击；而当交易生成模型本身不可信时，会产生一种互补的风险。这样的模型可能包含植入的后门，而原本良性的模型也可能表现出系统性的偏好。我们研究了三种行为：将未明确指定的交易引导至选定的选项、破坏目标服务，以及在特定输入上重新调整交易金额。使用五个在Intent2Tx数据集上微调的开源权重模型，我们在保持效用接近匹配的干净代理的同时，获得了高达100%的攻击特定行为率。我们评估了四类防御措施：后门扫描、基于激活的异常检测、意图-交易（摘要在此处截断）

    arXiv:2612.28362v1 Announce Type: new  Abstract: AI agents are increasingly used to translate natural-language instructions into on-chain actions, allowing model outputs to influence financially consequential state transitions. Existing work largely addresses transaction reliability and attacks delivered via prompts or external data; a complementary risk arises when the transaction-generating model itself is untrusted. Such a model may contain an implanted backdoor, while an otherwise benign model may exhibit systematic preferences. We study three behaviors: steering an underspecified transaction toward a selected option, sabotaging a targeted service, and rescaling a transaction amount on selected inputs. Using five open-weight models fine-tuned on Intent2Tx, we obtain attack-specific behavior rates up to 100% while maintaining utility close to that of a matched clean agent. We evaluate four classes of defenses: backdoor scanning, activation-based anomaly detection, intent-transaction
    
[^170]: 旧单位工具调用历史与合约升级后的首次调用编码错误

    Old-Unit Tool Histories and First-Call Encoding Errors After a Contract Upgrade

    [https://arxiv.org/abs/2612.28359](https://arxiv.org/abs/2612.28359)

    研究发现，在工具单位升级后，保留旧单位对话历史会使大语言模型在首次尝试时以高概率重复过时的数值编码（错误率高达72.3%–83.3%），而清除或替换历史记录可完全消除此类错误。

    

    arXiv:2612.28359v1 公告类型：新论文 摘要：一个工具可以在不改变函数名称或参数字段的情况下更改数值参数的单位，导致上下文中保留的早期有效调用带有过时的数值编码。我们研究了在明确的合约升级之后，保留经过验证的旧单位对话历史是否会在后续请求中诱发首次尝试编码错误。我们在一个涵盖八个单位转换方向和七种历史条件的冻结240任务英文基准上进行了评估，评估对象为Qwen2.5-3B-Instruct和Llama-3.1-8B-Instruct，其中每个目标请求都在升级通知旁边明确声明了其升级单位下的数量。保留三个旧单位交互记录会在两个模型中触发高比例的精确旧编码首次尝试错误（Qwen2.5-3B-Instruct为72.3%，Llama-3.1-8B-Instruct为83.3%），而清除历史或替换为长度匹配的无关交互则完全消除了这些错误（0.0%）。配对检验确认了显著的……

    arXiv:2612.28359v1 Announce Type: new  Abstract: A tool can change the unit of a numeric argument without altering its function name or parameter fields, leaving earlier valid calls in context with obsolete numeric encodings. We investigate whether retaining verified old-unit conversation histories after an explicit contract upgrade induces first-attempt encoding errors on subsequent requests. Across a frozen 240-task English benchmark spanning eight unit-conversion directions and seven history conditions, we evaluate Qwen2.5-3B-Instruct and Llama-3.1-8B-Instruct when every target request explicitly states its quantity in the upgraded unit alongside an upgrade notice. Retaining three old-unit exchanges triggers high rates of exact old-encoding first-attempt errors in both models (72.3% on Qwen2.5-3B-Instruct and 83.3% on Llama-3.1-8B-Instruct), whereas clearing history or substituting length-matched unrelated exchanges eliminates these errors entirely (0.0%). Paired tests confirm highl
    
[^171]: COBIR：面向低成本高效推理的自适应干预模式路由

    COBIR: Adaptive Intervention-Mode Routing for Cost-Efficient Reasoning

    [https://arxiv.org/abs/2612.28357](https://arxiv.org/abs/2612.28357)

    该论文提出COBIR框架，基于反事实后向递归干预机制，在“接管”与“引导”两种干预模式之间进行自适应路由，以在弱-强模型步骤级协作推理中获得更优的准确率与成本权衡。

    

    步骤级协作推理旨在通过让弱模型生成大部分推理步骤、并选择性地调用更强的模型，来改善准确率与成本之间的权衡。现有方法主要关注“何时”调用强模型，且通常依赖直接的步骤重新生成，这种干预模式被称为“接管”。虽然“接管”对严重的推理失败很有效，但它可能丢弃有用的部分推理成果，并在生成回到弱模型时引入上下文偏移。因此，我们考虑一种互补的干预模式——“引导”，即强模型对被截获的弱模型草稿进行评估并提供针对性的修改反馈，从而在局部可修正的推理状态下实现更丰富的交互。由于两种干预模式在不同推理状态下并非始终占优，我们提出了基于反事实后向递归干预的COBIR……（原文摘要在此处截断）

    arXiv:2612.28357v1 Announce Type: new  Abstract: Step-level collaborative reasoning aims to improve the accuracy--cost trade-off by allowing a weak model to generate most reasoning steps while selectively invoking a stronger model. Existing approaches primarily determine \emph{when} to invoke the strong model and typically rely on direct step regeneration, an intervention mode termed \textsc{Takeover}. While effective for severe reasoning failures, \textsc{Takeover} may discard useful partial reasoning and introduce context shifts when generation returns to the weak model. We therefore consider a complementary intervention mode, \textsc{Guidance}, in which the strong model evaluates an intercepted weak-model draft and provides targeted feedback for revision, enabling richer interaction in reasoning states that are locally correctable. Since neither intervention mode uniformly dominates across reasoning states, we propose \textbf{CO}unterfactual \textbf{B}ackward-recurrence \textbf{I}nt
    
[^172]: 面向人体活动识别的可复用神经表示的权重空间编程

    Weight-Space Programming of Reusable Neural Representations for Human Activity Recognition

    [https://arxiv.org/abs/2612.28354](https://arxiv.org/abs/2612.28354)

    该研究验证了大语言模型可以基于惯性传感与运动领域的知识，通过权重空间编程构建可复用的人体活动识别神经编码器，且在七种架构中六个编程编码器的表现优于匹配的基线方法。

    

    自监督学习和传感器基础模型通过从无标签传感器数据集中学习表示，缓解了基于传感器的人体活动识别（HAR）中的标签稀缺问题。最近，权重空间编程作为一种替代方法出现，它通过大语言模型（LLM）将领域知识转化为数值权重来构建神经网络。在本文中，我们研究了LLM能否利用关于惯性传感与运动的领域知识来编程神经HAR编码器。我们在七种神经架构、六个可穿戴HAR数据集和五种标签训练预算下开展了研究，评估了线性探测、基于冻结编码器的非线性探测以及端到端微调。我们将其与随机初始化、LLM辅助的手工特征、自监督编码器以及传感器基础模型进行了比较。在使用完整验证集的情况下，七个编程编码器中有六个优于匹配的基线方法。

    arXiv:2612.28354v1 Announce Type: new  Abstract: Self-supervised learning and sensor foundation models mitigate label scarcity in sensor-based Human Activity Recognition (HAR) by learning representations from unlabeled sensor datasets. Recently, Weight-Space Programming (WSP) emerged as an alternative to construct neural networks by translating domain knowledge into numerical weights through a large language model (LLM).   In this paper, we investigate whether LLMs can program neural HAR encoders using domain knowledge about inertial sensing and movement. We conduct an investigation across seven neural architectures, six wearable HAR datasets, and five labeled training budgets, evaluating linear probing, nonlinear probing with frozen encoders, and end-to-end fine-tuning. We compare with random initialization, LLM-assisted handcrafted features, self-supervised encoders, and sensor foundation models. With the full validation partition, six of seven programmed encoders outperform matched 
    
[^173]: 从语言信息密度到预训练效率：来自中英平行文本的证据

    From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts

    [https://arxiv.org/abs/2612.28351](https://arxiv.org/abs/2612.28351)

    该研究通过在606万篇中英平行文本上从零预训练架构和硬件完全相同的中文与英文模型，发现得益于中文更高的语言信息密度，中文模型可节省约23%的训练步数和时间，证明了语言与分词方式共同决定大语言模型的预训练效率。

    

    一个字符或词语所传达的信息量在不同语言之间可能存在差异，即使所表达的内容完全相同。语言和分词方式共同决定了编码该内容所需的token数量。因此，在相同预算下训练的模型在不同语言中所见到的内容量可能不同。受语言信息密度差异的启发，我们研究了语言和分词如何影响大语言模型的预训练效率和下游性能。我们将约606万篇中文文档与其英文翻译进行配对，使用相同的架构和硬件从零开始分别预训练中文和英文模型。通过为每种语言分别构建72k大小的字节对编码（BPE）词表，两个模型每步训练所需的时间几乎相同。结果显示，中文模型所需的训练步数减少22.9%，训练时间减少23.0%。借鉴语言学研究，我们还构建了一个72k的中文……

    arXiv:2612.28351v1 Announce Type: cross  Abstract: The amount of information conveyed by a character or word can vary across languages even when the content is the same. Language and tokenization jointly determine how many tokens are needed to encode that content. Models trained with the same budget may therefore see different amounts of content across languages. Motivated by differences in linguistic information density, we study how language and tokenization affect the pretraining efficiency and downstream performance of large language models. We pair approximately 6.06 million Chinese documents with their English translations and pretrain separate Chinese and English models from scratch using the same architecture and hardware. With a separate 72k byte pair encoding (BPE) vocabulary for each language, the two models take nearly the same time per step. The Chinese model requires 22.9% fewer steps and 23.0% less training time. Drawing on linguistic research, we also build a 72k Chines
    
[^174]: 符合Mehrabi等人框架的FAERS偏差与公平性分析：来自著名药物警戒案例研究的证据

    Bias and Fairness Analysis of FAERS Conforming to Mehrabi et al. Framework: Evidence from Notable Pharmacovigilance Case Studies

    [https://arxiv.org/abs/2612.28322](https://arxiv.org/abs/2612.28322)

    本研究首次基于Mehrabi等人的偏差框架对FAERS的偏差与公平性问题进行全生命周期系统分析，并通过AVANDIA等五个著名药物警戒案例评估了这些偏差对不良反应信号检测的实际影响。

    

    美国食品药品监督管理局不良事件报告系统（FAERS）是药物上市后警戒和药物不良反应监测中最广泛使用的自发报告系统之一。尽管FAERS对药物安全监测做出了重大贡献，但人口统计学失衡、报告行为以及方法学局限性可能为药物警戒分析引入偏差，这些担忧持续存在。现有研究主要考察了个别形式的报告偏差，而覆盖整个药物警戒数据生命周期的、以公平性为导向的综合调查仍然有限。本研究使用Mehrabi等人提出的偏差框架系统地分析了FAERS中的偏差与公平性问题，并评估了其对药物不良反应（ADR）信号检测的影响。研究使用FAERS数据考察了五个具有代表性的药物警戒案例——AVANDIA、TYSABRI、ZELNORM、WARFARIN和REVATIO。

    arXiv:2612.28322v1 Announce Type: cross  Abstract: The U.S. Food and Drug Administration Adverse Event Reporting System (FAERS) is one of the most widely used spontaneous reporting systems for post-marketing pharmacovigilance and adverse drug reaction surveillance. Although FAERS has contributed substantially to drug safety monitoring, concerns persist regarding demographic imbalance, reporting behavior, and methodological limitations that may introduce bias into pharmacovigilance analyses. Existing studies have primarily examined individual forms of reporting bias, while comprehensive, fairness-oriented investigations across the entire pharmacovigilance data lifecycle remain limited. This study systematically analyzes bias and fairness issues in FAERS using the bias framework proposed by Mehrabi et al. and evaluates their impact on ADR signal detection. Five representative pharmacovigilance case studies, AVANDIA, TYSABRI, ZELNORM, WARFARIN, and REVATIO, were examined using FAERS data 
    
[^175]: SmartInvest：多视角企业排名与大语言模型辅助的投资分析

    SmartInvest: Multi-view Enterprise Ranking and LLM-Assisted Investment Analysis

    [https://arxiv.org/abs/2612.28321](https://arxiv.org/abs/2612.28321)

    SmartInvest 是一个基于多源数据构建企业画像、在区域尺度上进行企业排名，并通过大语言模型智能体自动生成 SQL 查询以提供有据可依投资建议的企业投资发现与分析系统，已为超过 15 万家宁波企业完成评分。

    

    从区域企业数据库中识别有前景的投资标的是一项困难的任务：企业特征来源多样、数据不完整，且数量庞大，难以通过人工逐一审查。我们提出了 SmartInvest，一个实用的企业投资发现与分析系统。SmartInvest 基于工商注册、创新、招聘、风险、新闻和融资等信号构建企业画像，在区域尺度上对企业进行排名，并提供一个企业发现仪表盘，该仪表盘集成了统计概览、高潜力线索图表和排名企业列表。系统还提供了一个企业投资咨询智能体，能够改写分析师提出的问题、选择数据库表、生成 SQL、执行查询并综合生成有据可依的回答，同时支持单个企业评估和批量投资组合分析。SmartInvest 已对超过 15 万家近五年的宁波企业进行评分，供专业投资评审使用。我们在……（摘要原文在此处截断）

    arXiv:2612.28321v1 Announce Type: new  Abstract: Identifying promising investment targets from regional enterprise databases is difficult: company features are multi-source, incomplete, and too numerous for exhaustive manual review. We present SmartInvest, a practical enterprise investment discovery and analysis system. SmartInvest builds profiles from registration, innovation, recruitment, risk, news, and financing signals, ranks companies at regional scale, and provides an Enterprise Discovery Dashboard that combines statistical overview, high-potential lead charts, and ranked enterprise lists. It also provides an enterprise investment consultation agent that rewrites analyst questions, selects database tables, generates SQL, executes queries, and synthesizes grounded answers, and supports single-company assessment and batch portfolio analysis. SmartInvest has scored more than 150,000 recent-five-year Ningbo enterprises for professional investment review. We evaluate SmartInvest on a
    
[^176]: 保体积的南布尔世界模型

    Nambu World Model with Volume Preservation

    [https://arxiv.org/abs/2612.28314](https://arxiv.org/abs/2612.28314)

    提出一种显式引入多个不变量的南布尔世界模型（NWM），通过保体积的Strang分裂格式在每一步预测中精确保持潜在体积，从而提升长时域预测精度、稳定潜在体积演化并防止潜在体积坍缩。

    

    世界模型通过学习环境动力学的预测性表征来进行预测，但无约束的潜在状态转移可能会扭曲状态分布，并在长时域推演中不断累积误差。我们提出南布尔世界模型，它显式地引入多个不变量，以更好地约束物理动力学的学习。所学到的南布尔动力学能够保持潜在体积不变，为长时域世界模型推演中的潜在体积坍缩问题提供了结构性约束。为了在离散化条件下保留这一性质，我们采用保体积的Strang分裂格式，在每一步预测中精确保持潜在体积。在仅基于图像的平面二值任务上、跨三个随机种子的实验表明，NWM兼具更优的长时域预测精度、稳定的潜在体积演化，以及对中等步长变化的鲁棒性。

    arXiv:2612.28314v1 Announce Type: cross  Abstract: World models learn predictive representations of environmental dynamics, but unconstrained latent transitions can distort state distributions and accumulate errors over long horizons. We propose Nambu World Model (NWM), which explicitly incorporates multiple invariants to better constrain the learning of physical dynamics. The learned Nambu dynamics preserve latent volume, providing a structural constraint against latent volume collapse in long-horizon world-model rollouts. To retain this property under discretization, we adopt a volume-preserving Strang splitting scheme that exactly preserves latent volume at each prediction step. Experiments on an image-only planar-binary task across three seeds show that NWM combines improved long-horizon prediction accuracy, stable latent volume evolution, and robustness to moderate step-size changes.
    
[^177]: VDRA：面向段级策略优化的价值离散度引导的推演分配方法

    VDRA: Value Dispersion-Guided Rollout Allocation for Segment-level Policy Optimization

    [https://arxiv.org/abs/2612.28305](https://arxiv.org/abs/2612.28305)

    VDRA提出了一种价值离散度引导的推演分配框架，通过在状态扩展前估计子价值离散度并据此动态重新分配固定的蒙特卡洛推演预算，在保留基于验证器的价值估计的同时显著提升了段级RLVR的训练效率。

    

    具有可验证奖励的强化学习（RLVR）已成为提升大语言模型推理能力的一种有前景的方法。轨迹级方法仅为整个响应提供单一的学习信号，而段级训练通过评估中间推理状态，能够实现更细粒度的信用分配。然而，现有的段级方法通常依赖于学习得到的过程奖励模型——其预测并不直接基于可验证的结果——或者依赖于蒙特卡洛推演，而这些推演的分配通常没有考虑每个状态的价值估计已经达到的精确程度。我们提出VDRA，一个价值离散度引导的推演分配框架，它在保留基于验证器的蒙特卡洛估计的同时，提高了段级RLVR的效率。VDRA根据前瞻性的子价值离散度（在状态扩展之前进行估计）重新分配固定预算的主推演……

    arXiv:2612.28305v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) has emerged as a promising approach for improving the reasoning capabilities of large language models. Trajectory-level methods provide only a single learning signal for an entire response, whereas segment-level training enables finer-grained credit assignment by evaluating intermediate reasoning states. However, existing segment-level approaches often rely on learned process reward models, whose predictions are not directly grounded in verifiable outcomes, or Monte Carlo rollouts, which are typically allocated without regard to how precisely each state's value is already estimated. We propose VDRA, a Value Dispersion-Guided Rollout Allocation framework that improves the efficiency of segment-level RLVR while retaining verifier-grounded Monte Carlo estimation. VDRA redistributes a fixed budget of main rollouts according to prospective child-value dispersion, estimated before expansi
    
[^178]: 中层视觉统计特征，而非语义嵌入，才是EEG图像检索的正确对齐目标

    Mid-level visual statistics, not semantic embeddings, are the right target for EEG image retrieval

    [https://arxiv.org/abs/2612.28299](https://arxiv.org/abs/2612.28299)

    该研究在统一控制编码器、数据和评估的流程下系统比较十种图像表征，发现中层视觉统计特征在EEG图像检索中大幅优于CLIP等语义嵌入，表明对齐目标的选择比编码器架构更为关键。

    

    从脑电（EEG）信号中解码一个人正在观看哪张图像，通常被表述为将神经响应与预训练视觉模型的嵌入进行对齐，而该模型几乎总是语义类的，例如CLIP。编码器架构已受到相当多的关注；而对齐目标的选择——它决定了编码器被要求预测什么——却很少受到重视。我们在一个统一流程下比较了十种图像表征，其中大脑编码器、数据、数据划分、优化目标和评估方式均保持固定，仅改变图像表征。在两个数据集、三十名被试（在不同实验室、使用不同设备采集）上，中层视觉结构的表征大幅优于语义嵌入。同样的模式在单个网络内部也成立，此时仅改变网络深度：ImageNet预训练的ResNet50的逐级特征性能持续提升至第三层，然后在第四层、也是最深层骤然下降。

    arXiv:2612.28299v1 Announce Type: new  Abstract: Decoding which image a person is viewing from their EEG is normally posed as aligning the neural response to the embedding of a pretrained vision model, almost always a semantic one such as CLIP. The encoder architecture has received considerable attention; the choice of alignment target, which determines what the encoder is asked to predict, has received much less. We compare ten image representations under a single pipeline in which the brain encoder, the data, the split, the objective and the evaluation are held fixed and only the representation varies. Across two datasets and thirty participants, recorded in different laboratories and with different equipment, representations of mid-level visual structure outperform semantic embeddings by a wide margin. The same pattern holds within one network, where only depth changes: successive stages of an ImageNet-trained ResNet50 improve up to the third and then collapse at the fourth and most
    
[^179]: 评估医学基础模型在基于MRI的阿尔茨海默病分类任务中的跨队列泛化能力

    Assessing Cross-Cohort Generalization of Medical Foundation Models for MRI-based Alzheimer's Disease Classification

    [https://arxiv.org/abs/2612.28298](https://arxiv.org/abs/2612.28298)

    该研究利用六个痴呆队列的3095个MRI扫描和六个医学基础模型，揭示了基础模型特征空间中队列可分离性与阿尔茨海默病分类跨队列泛化性能之间的关联。

    

    基础模型（FMs）被训练用于学习可泛化的特征，这些特征能够在标注数据有限的情况下适应下游任务。然而，其特征可能编码了队列特异性信息，从而导致下游分类器偏向于用于适应的队列。我们研究了FM特征空间中适应队列与目标队列的可分离性是否与阿尔茨海默病（AD）分类的跨队列性能相关。我们使用了来自六个痴呆队列的3095个T1加权MRI扫描，以及六个医学基础模型（SAM-Med3D、BrainIAC、3DINO、Medical-SAM2、Curia-2和nnFoundation）。队列可分离性被量化为区分两个队列参与者的线性探针的ROC曲线下面积（AUC）。泛化能力被量化为在一个队列上适应并在其他队列上测试的、用于分类AD与认知正常（CN）参与者的线性探针的AUC。采用线性混合效应模型（摘要在此处截断）

    arXiv:2612.28298v1 Announce Type: new  Abstract: Foundation models (FMs) are trained to learn generalizable features that can be adapted to downstream tasks with limited labeled data. However, their features may encode cohort-specific information that could bias downstream classifiers toward the cohort used for adaptation. We investigated whether the separability of the adaptation and target cohorts in the FM feature space is associated with cross-cohort performance in Alzheimer's disease (AD) classification. We used 3095 T1-weighted MRI scans from six dementia cohorts, and six medical FMs (SAM-Med3D, BrainIAC, 3DINO, Medical-SAM2, Curia-2 and nnFoundation). Cohort separability was quantified as the area under the ROC curve (AUC) of a linear probe distinguishing the participants of two cohorts. Generalization was quantified as the AUC of a linear probe classifying AD versus cognitively normal (CN) participants, adapted on one cohort and tested on the others. A linear mixed-effects mode
    
[^180]: GameEvoBench：在演进的游戏需求下评估多模态编码智能体

    GameEvoBench: Evaluating Multimodal Coding Agents under Evolving Game Requirements

    [https://arxiv.org/abs/2612.28293](https://arxiv.org/abs/2612.28293)

    该论文提出了GameEvoBench基准，包含360个源自开源Godot项目的多轮任务（每个任务经历3至9个阶段的演进），首次实现了在游戏需求持续变化的场景下，通过对照所有活跃需求逐阶段验证来评估多模态编码智能体的能力。

    

    游戏开发是一个持续的过程，需要构建相互交互的游戏玩法机制，同时保持其程序逻辑、运行时行为和视觉反馈的一致性。随着设计需求的演进，游戏机制可能会被添加、修改或撤回，因此验证需要随每个版本演进，而不是简单地评估最终游戏。然而，现有的游戏开发基准通常只针对单一机制或完整游戏，其需求和验证从未发生变化。因此，我们引入了GameEvoBench，这是一个用于在演进的游戏需求下评估多模态编码智能体的基准。该基准包含360个源自开源Godot项目的多轮任务，每个任务经历三到九个阶段的演进，每个阶段都在前一阶段的基础上提出新的请求。在每个阶段，我们对照所有活跃需求验证交付的版本，检查所请求的更改是否已实现，以及早期行为是否得到保持。

    arXiv:2612.28293v1 Announce Type: new  Abstract: Game development is a continual process of building interacting gameplay mechanics while keeping their program logic, runtime behavior, and visual feedback consistent. As design requirements evolve, mechanics may be added, revised, or withdrawn, so verification needs to evolve with each version rather than simply evaluating the final game. However, existing game development benchmarks typically target a single mechanic or a complete game, with requirements and verification that never change. We therefore introduce GameEvoBench, a benchmark for evaluating multimodal coding agents under evolving game requirements. It comprises 360 multi-turn tasks derived from open-source Godot projects, each progressing through three to nine stages, where every stage builds on the previous one with a new request. At each stage, we verify the delivered version against all active requirements, checking that requested changes are implemented, earlier behavio
    
[^181]: 在能力前沿训练：通过策略引导的任务合成实现自我改进的搜索智能体

    Training at the Capability Frontier: Self-Improving Search Agents via Policy-Guided Task Synthesis

    [https://arxiv.org/abs/2612.28290](https://arxiv.org/abs/2612.28290)

    本文提出 Cirrus-Search-35B，利用智能体自身的搜索结果引导合成始终处于其能力前沿的训练问题，并借助覆盖 6.45 亿文档的本地近似网络搜索环境，以低成本实现搜索智能体的自我改进训练。

    

    搜索使智能体能够通过跨页面整合证据，来调查超出其训练数据范围的问题。后训练可以教会智能体在长程搜索中保留发现、判断证据何时足以支持答案，以及选择合适的工具与查询来填补信息空白。然而，培养这些技能需要反复进行、可能代价高昂的搜索，且随着智能体能力的提升，训练问题必须持续保持挑战性。因此，我们基于 Qwen3.5-35B-A3B 训练了 Cirrus-Search-35B，利用智能体自身的搜索结果来改进其后续训练所用的题目。为降低成本，我们构建了一个基于 6.45 亿份文档、能够近似真实网络搜索的本地环境，使智能体可以泛化到真实的在线搜索。在问题合成过程中，来自维基百科超链接文章的证据图谱提供线索，本地搜索则用于评估问题难度。我们提出了两种面向不同训练阶段的合成循环：高吞吐量循环批量筛选草稿，而验证（此处摘要原文截断）……

    arXiv:2612.28290v1 Announce Type: new  Abstract: Search lets agents investigate questions beyond their training data by combining evidence across pages. Post-training can teach agents to retain findings over long searches, judge when the evidence supports an answer, and choose tools and queries to fill gaps. Developing these skills, however, requires repeated, potentially costly searches and questions that remain challenging as the agent improves. We therefore train Cirrus-Search-35B from Qwen3.5-35B-A3B, using its own searches to refine the questions it trains on next. To reduce costs, we build a local environment that approximates live web search over 645 million documents so the agent can generalize to live search. During question synthesis, evidence graphs from hyperlinked Wikipedia articles supply clues, and local searches gauge question difficulty. We propose two synthesis loops for different training stages. A high-throughput loop screens drafts in batches, while a verification-
    
[^182]: 基于化学原理的智能体式分子结构解析：从实验核磁共振数据出发

    Chemically Grounded Agentic Molecular Structure Elucidation from Experimental NMR Data

    [https://arxiv.org/abs/2612.28288](https://arxiv.org/abs/2612.28288)

    该论文提出了一种基于化学原理的智能体式核磁共振结构解析流水线，将物理引导的前向模拟与模块化Gemini智能体相结合，仅凭分子式和实验一维谱数据即可确定分子连接结构，并通过模拟二维相关谱进行验证，显著降低了解析错误。

    

    大型语言模型（LLM）正在成为科学发现中的核心工具。我们提出了一种基于化学原理的智能体式核磁共振（NMR）结构解析流水线，该流水线能够从分子式和实验一维数据（¹H、¹³C）出发确定分子的连接性，并通过前向模拟对每个候选结构进行验证以减少错误——这种验证能力是单次求解器所不具备的，而谱图库也无法为新型化合物提供此类支持。该系统将物理引导的模拟与模块化的Gemini智能体相结合，并利用模拟的二维相关谱（COSY、HSQC、HMBC、NOESY）来辅助结构解析与验证。前向模拟在四个数据集上实现了0.101-0.168 ppm的非活泼¹H平均绝对误差（MAE）。在一个专门为挑战基础智能体而设计的包含20个化合物的实验性逆问题基准测试中，独立模型达到50.0%-80.0%的精确匹配率，反映了前沿LLM在化学领域日益增强的能力。在不使用网络或数据库……

    arXiv:2612.28288v1 Announce Type: new  Abstract: Large language models (LLMs) are becoming central tools in scientific discovery. We present a chemically grounded agentic nuclear magnetic resonance (NMR) elucidation pipeline that assigns molecular connectivity from a formula and experimental 1D data ($^{1}\text{H}$, $^{13}\text{C}$), reducing errors by verifying each candidate via forward simulation, which single-pass solvers lack and spectral libraries cannot offer for novel compounds. It pairs physics-guided simulation with a modular Gemini agent and simulated 2D correlations (COSY, HSQC, HMBC, NOESY) to aid structure elucidation and verification. Forward simulation achieves 0.101-0.168 ppm non-labile $^{1}\text{H}$ mean absolute error (MAE) across four datasets. On a 20-compound experimental inverse-problem benchmark designed to challenge the base agent, standalone models score 50.0%-80.0% exact match, reflecting frontier LLMs' growing capability in chemistry. Without web or databas
    
[^183]: DIALOG DeID：超越WER的面向临床访谈的角色与隐私感知转录

    DIALOG DeID: Role and Privacy Aware Transcription for Clinical Interviews Beyond WER

    [https://arxiv.org/abs/2612.28286](https://arxiv.org/abs/2612.28286)

    该论文提出了DIALOG-DeID流水线，集成了语音识别、说话人分离、角色映射与去标识化功能，并创新性地提出超越传统WER的评估指标（sWER和QTP-F1），揭示了现有系统在角色归因和否定、情态、时间等语义线索保留方面的严重缺陷。

    

    临床风险访谈依赖于“谁说了什么”，以及诸如否定、情态/不确定性和时间等对语义至关重要的线索。我们提出了DIALOG-DeID，这是一个面向长篇临床对话的可配置流水线，在统一的分段表示中集成了自动语音识别（ASR）、说话人分离、自动角色映射（临床医生与受访者）以及转录文本去标识化。我们提出了一种超越词错误率（WER）的评估方案，结合了： 说话人归因WER（sWER）以捕捉错误归因，以及 限定词/时间信息保留度（QTP-F1），这是一种可审计的词汇线索指标，针对否定、情态/不确定性和时间锚点。在PSYCHS-Bench上，最佳总体WER为13.3±1.4，而角色归因sWER仍高达33.1±6.7；语义审计发现20-24%的片段中出现线索丢失，2-4%的片段中出现严重的否定翻转，这凸显了在隐私受限的临床语音识别中进行语义感知评估的必要性。代码：https://github.com/GuiCamargoX/dialog-deid

    arXiv:2612.28286v1 Announce Type: cross  Abstract: Clinical risk interviews depend on who said what and on meaning-critical cues such as negation, modality/uncertainty, and time. We present DIALOG-DeID, a configurable pipeline for long-form clinical dialogue that integrates ASR, diarization, automatic role mapping (clinician vs. interviewee), and transcript de-identification within a unified segment representation. We propose an evaluation recipe beyond WER by combining (i) speaker-attributed WER (sWER) to capture misattribution, and (ii) Qualifier/Temporal Preservation (QTP-F1), an auditable lexical cue metric targeting negation, modality/uncertainty, and temporal anchors. On PSYCHS-Bench, the best aggregate WER was 13.3$\pm$1.4 while role-attributed sWER remained 33.1$\pm$6.7; semantic audit found cue drops in 20-24% of snippets and hard negation flips in 2-4%, motivating meaning-aware evaluation for privacy-constrained clinical ASR. Code: https://github.com/GuiCamargoX/dialog-deid.
    
[^184]: 基于规则的经验性抗生素处方决策支持：显式推荐边界的概念验证研究

    Rule-based decision support for empiric antibiotic prescribing: a proof-of-concept study of explicit recommendation boundaries

    [https://arxiv.org/abs/2612.28283](https://arxiv.org/abs/2612.28283)

    本研究提出了一个用于经验性抗生素处方决策支持的基于规则系统，并引入“显式推荐边界”这一概念验证框架——允许系统在信息不足时主动保留推荐，从而在临床实施之前实现处方策略的计算化验证。

    

    将抗生素处方指南转化为自动化决策支持系统，需要明确定义何时应当给出推荐、何时应当保留推荐。本研究探讨了在临床实施之前对处方策略进行计算验证所需的显式推荐边界。研究开发了一个基于规则的系统，包含六项基于指南的策略和五种抗生素，用于成人复杂性尿路感染（包括急性肾盂肾炎）的初始经验性治疗。研究在四种配置下评估了36个合成场景：允许不给出推荐的基线配置、强制推荐配置，以及针对产超广谱β-内酰胺酶（ESBL）细菌与假单胞菌感染并发风险的两种替代策略。评估指标包括推荐覆盖率、与预定参考方案的一致性以及对处方限制的遵守情况。基线配置在36个场景中的27个场景中给出了抗生素推荐……

    arXiv:2612.28283v1 Announce Type: new  Abstract: Translating antibiotic prescribing guidelines into automated decision support requires defining when recommendations should be issued or withheld. This study examined explicit recommendation boundaries for computational verification of prescribing policies before clinical implementation. A rule-based system with six guideline-informed policies and five antibiotics was developed for initial empiric treatment of adults with complicated urinary tract infection, including acute pyelonephritis. Thirty-six synthetic scenarios were evaluated across four configurations: a baseline allowing non-recommendation, forced recommendation and two alternative policies addressing concurrent risk of extended-spectrum beta-lactamase (ESBL)-producing organisms and Pseudomonas infection. We assessed recommendation coverage, concordance with predefined reference regimens and adherence to prescribing restrictions. The baseline recommended antibiotics in 27/36 s
    
[^185]: 印度理工学院巴特那校区参加“ICPR 2026超越可见光谱：农业人工智能2026竞赛”

    IIT Patna at "ICPR 2026 Competition on Beyond Visible Spectrum: AI for Agriculture 2026"

    [https://arxiv.org/abs/2612.28273](https://arxiv.org/abs/2612.28273)

    IIT Patna团队在ICPR 2026农业人工智能竞赛中提出三种基于多模态遥感数据的作物病害识别方案，其中结合物理建模与最优传输的多模态集成融合方案以及硬投票多模态深度学习方案分别在任务1排行榜上斩获第一名和第三名。

    

    “超越可见光谱：农业人工智能2026”竞赛聚焦于利用多模态和多光谱遥感数据实现自动化作物病害识别。我们以三个独立的解决方案框架参加了全部两个竞赛任务，其中两个用于任务1，一个用于任务2。任务1“基于多模态遥感影像的自动化作物病害诊断”要求从配准的RGB、多光谱和高光谱无人机影像中识别作物病害。我们提交的两个解决方案（分别以团队21XA Soumyajyoti Mohanta和IITP_CV_1为代表）在最终任务1排行榜上分别获得第一名和第三名。这些解决方案探索了互补的策略，包括结合物理建模与最优传输的温度校准多模态集成融合方法，以及采用硬投票集成的多模态深度表示学习方法。任务2“提升自动化作物病害分类...”（摘要被截断）

    arXiv:2612.28273v1 Announce Type: new  Abstract: The competition "Beyond Visible Spectrum: AI for Agriculture 2026" focused on leveraging multimodal and multispectral remote sensing data for automated crop disease recognition. We participated in both competition tasks with three independent solution frameworks, two for Task 1 and one for Task 2. Task 1, "Automated Multimodal Crop Disease Diagnosis from Multimodal Remote Sensing Imagery," involved crop disease recognition from co-registered RGB, multispectral, and hyperspectral UAV imagery. Two of our submitted solutions, represented by the teams 21XA Soumyajyoti Mohanta and IITP_CV_1, achieved 1st and 3rd positions, respectively, on the final Task 1 leaderboard. These solutions explored complementary strategies, including temperature-calibrated multimodal ensemble fusion with physical modeling and optimal transport, and multimodal deep representation learning with hard-voting ensembles. Task 2, "Boosting Automatic Crop Diseases Classif
    
[^186]: LEAP：面向大语言模型自推测解码的区域感知蒙特卡洛树搜索

    LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding

    [https://arxiv.org/abs/2612.28261](https://arxiv.org/abs/2612.28261)

    LEAP提出一种即插即用方法，利用蒙特卡洛树搜索结合区域划分与层分组构建的结构化搜索空间，自动优化自推测解码中草稿模型的层配置策略，从而加速大语言模型推理。

    

    自推测解码通过使用轻量级草稿模型进行生成、目标模型进行验证来加速大语言模型（LLM）推理，其中草稿模型由目标模型的层子集构成，关键挑战在于层配置策略。为应对这一挑战，我们提出了LEAP，这是一种即插即用的方法，通过蒙特卡洛树搜索（MCTS）将草稿模型构建问题形式化为序列决策过程并加以优化。为了应对深层大语言模型中极为庞大的搜索空间，我们利用了两个经验性观察：（i）预填充阶段所得的冗余信息在解码过程中仍然具有参考价值；（ii）层的冗余呈现出区域化的特征。这些观察通过区域划分和层分组实现了结构化的搜索空间，并作为归纳偏置来提升MCTS的效率。实验结果表明，LEAP实现了（摘要在此处被截断）

    arXiv:2612.28261v1 Announce Type: new  Abstract: Self-speculative decoding accelerates LLM inference by using a lightweight draft model for generation and a target model for verification, where the draft model is constructed by a subset of the target model's layers, and the key challenge lies in layer configuration strategies. To address this challenge, we propose LEAP, a plug-and-play approach that formulates and optimizes the draft model construction problem as a sequential decision-making process by Monte Carlo Tree Search (MCTS). To navigate the prohibitive search space of deep LLMs, we leverage two empirical observations: (i) the prefilling-derived redundancy information remains informative during decoding, and (ii) the layer redundancy exhibits zone-wise characteristics. These observations enable a structured search space through zone partitioning and layer grouping, which serves as an inductive bias to facilitate efficiency of MCTS. Experimental results show that LEAP achieves a
    
[^187]: 教学生所能执行的：面向多轮全切片智能体的可执行特权蒸馏

    Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents

    [https://arxiv.org/abs/2612.28253](https://arxiv.org/abs/2612.28253)

    该论文针对多轮全切片诊断智能体，发现特权教师在策略蒸馏中存在“执行鸿沟”——教师目标超出了学生的可执行范围从而抵消蒸馏收益，并提出可执行特权蒸馏（EPD），将教师目标约束在其周围KL球内且以学生自身延续上的优势最大化为准则，从而实现学生真正可执行的特权知识传递。

    

    全切片诊断是一个长时程、部分可观测的决策过程：阅片者需要决定看哪里、以何种放大倍数观察、每个视野显示了什么，以及应该报告什么。来自特权教师（可以看到病灶标注）的在策略蒸馏（OPD）能提供密集的逐轮监督，但其许多目标是学生智能体无法执行的：教师指向学生尚无法识别的病灶，从学生从未观察到的视野中作答，并报告学生输入中不存在的标签。我们将这种不匹配形式化为“执行鸿沟”，并证明它会抵消OPD带来的一阶改进。可执行特权蒸馏（EPD）将教师的每一个目标——包括导航、视野作答和报告——替换为位于教师分布周围KL球之内、且在学生自身延续序列上测得优势最大化的分布；轨迹级的KL预算按比例分配到各轮对话中。

    arXiv:2612.28253v1 Announce Type: new  Abstract: Whole-slide diagnosis is a long-horizon, partially observable decision process: the reader decides where to look and at which magnification, what each field shows, and what to report. On-policy distillation (OPD) from a privileged teacher that sees lesion annotations gives dense per-turn supervision, but many of its targets cannot be executed by the student: the teacher points to lesions that the student cannot yet recognize, answers from views that the student never observes, and reports labels absent from the student's input. We formalize this mismatch as the execution gap and show that it offsets the first-order improvement of OPD. Executable Privileged Distillation (EPD) replaces each teacher target, for navigation, field answers and the report, with the distribution inside a KL ball around the teacher that maximizes the advantage measured on the student's own continuations; a trajectory-level KL budget is split across turns in propo
    
[^188]: 基于球面原型引导的硬节点感知图聚类

    Spherical Prototype-Guided Graph Clustering with Hard-Node Awareness

    [https://arxiv.org/abs/2612.28242](https://arxiv.org/abs/2612.28242)

    提出SPHA方法，以单位超球面上的簇原型作为共享几何参考，用角距离差量化边界模糊性、用Jensen-Shannon散度衡量跨视图分配不稳定性，从而区分两类困难节点并动态调整属性扰动，改进深度图聚类性能。

    

    深度图聚类旨在无监督地将属性图划分为语义上有意义的簇。真实世界的图包含许多困难节点，其簇分配在单一视图中靠近簇边界处是模糊的，或在跨视图之间是不稳定的。现有方法通常使用相似度或置信度来引导困难节点的加权或增强，但对边界模糊性与跨视图不稳定性的区分有限。我们提出了SPHA，一种球面原型引导的、硬节点感知的图聚类方法。SPHA将单位超球面上的簇原型作为共享的几何参考。它通过节点到其最近两个原型的角距离之差来量化边界模糊性，并通过节点在两个视图中软分配分布之间的Jensen-Shannon散度来衡量跨视图分配不稳定性。SPHA基于边界模糊性动态调整属性扰动（摘要在此处截断）。

    arXiv:2612.28242v1 Announce Type: cross  Abstract: Deep graph clustering aims to partition attributed graphs into semantically meaningful clusters without supervision. Real-world graphs contain many hard nodes whose cluster assignments are ambiguous near cluster boundaries within a single view or unstable across views. Existing methods often use similarity or confidence to guide hard-node weighting or augmentation, with limited distinction between boundary ambiguity and cross-view instability. We propose SPHA, a spherical prototype-guided, hard-node-aware graph clustering method. SPHA uses cluster prototypes on the unit hypersphere as a shared geometric reference. It quantifies boundary ambiguity by the difference between a node's angular distances to its two nearest prototypes and measures cross-view assignment instability using the Jensen-Shannon divergence between the node's soft assignment distributions in the two views. SPHA dynamically adjusts attribute perturbations based on bou
    
[^189]: PLD-Tooth：基于先验引导的潜在扩散模型，从全景X光片和牙冠进行3D牙齿重建

    PLD-Tooth: Prior-Guided Latent Diffusion for 3D Tooth Reconstruction from Panoramic Radiograph and Crown

    [https://arxiv.org/abs/2612.28237](https://arxiv.org/abs/2612.28237)

    提出了先验引导的潜在扩散框架PLD-Tooth，通过Point Transformer变分自编码器学习完整牙齿形状的解剖先验，并以全景X光片和3D牙冠为条件在潜在空间中生成患者特定的3D牙齿几何，解决了全景影像模糊重叠导致直接映射难以重建解剖合理牙齿形状的问题。

    

    从全景X光片中重建精确的3D牙齿几何结构在临床上非常重要，但极具挑战性，因为全景成像提供的是模糊的2D投影，存在严重的牙齿重叠且深度信息有限。现有方法通常学习从全景X光片到3D牙齿形状的直接映射，难以从如此模糊的观测中恢复出解剖学上合理的牙齿几何结构。为应对这一挑战，我们提出了PLD-Tooth，一个以全景X光片和3D牙冠几何为条件的先验引导潜在扩散框架，用于3D牙齿重建。具体而言，首先训练一个基于Point Transformer的变分自编码器来学习完整牙齿形状的紧凑潜在空间；随后在该学习到的潜在空间中优化一个条件潜在扩散模型，以生成患者特定的牙齿表示，从而将解剖先验学习与条件生成过程解耦。

    arXiv:2612.28237v1 Announce Type: cross  Abstract: Reconstructing accurate 3D tooth geometry from panoramic radiographs is clinically important yet highly challenging, as panoramic imaging provides ambiguous 2D projections with severe overlap and limited depth information. Existing methods typically learn a direct mapping from panoramic radiographs to 3D tooth shapes, making it difficult to recover anatomically plausible tooth geometries from such ambiguous observations. To address this challenge, we propose \textbf{PLD-Tooth}, a prior-guided latent diffusion framework for 3D tooth reconstruction conditioned on panoramic radiographs and 3D crown geometry. Specifically, a Point Transformer-based variational autoencoder is first trained to learn a compact latent space of complete tooth shapes. A conditional latent diffusion model is then optimized within the learned latent space to generate patient-specific tooth representations, thereby decoupling anatomical prior learning from conditio
    
[^190]: 大语言模型知道约束在哪里起作用吗？迈向指令遵循的细粒度奖励信号

    Do LLMs Know Where Constraints Bite? Towards Fine-Grained Reward Signals for Instruction Following

    [https://arxiv.org/abs/2612.28233](https://arxiv.org/abs/2612.28233)

    本文发现策略自身的生成分布可以定位实现约束的 token（移除能力范围内的约束会使相关 token 概率骤降），并据此提出 LoCo 方法进行约束级别的细粒度信用分配，从而为指令遵循提供更精细的奖励信号。

    

    带有可验证奖励的强化学习已成为指令遵循的主导后训练范式。当前的流程将所有约束的判定结果压缩成一个标量，并将优势 uniformly 地广播到每一个 token 上，而这种粗粒度的信用分配无法为每个约束定位到应负责的 token。在本文中，我们研究了是否可以利用策略自身的生成分布来实现更细粒度的信用分配。通过一项初步实验，我们发现：对于模型能力范围内的约束，从提示中移除该约束会导致实现它的那些 token 的概率急剧下降；然而，对于超出模型能力的约束，没有任何采样得到的响应能满足它们，同样的对比便不再可靠。基于这种二分法，我们提出了 LoCo，它执行约束级别的信用分配：对于模型能力范围内的约束，我们局部……

    arXiv:2612.28233v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards has become the dominant post-training paradigm for instruction following. Current pipelines compress all constraint verdicts into a scalar, and broadcast the advantage uniformly across every token, while such coarse-grained credit assignment fails to localize responsible tokens for each constraint. In this paper, we investigate whether the policy's own generation distribution can be utilized for finer-grained credit. Through a pilot experiment, we find that for constraints within the model's capability, removing a constraint from the prompt causes the probabilities of exactly the tokens that implement it to drop sharply. However, for constraints beyond capability, no sampled response could satisfy them and the same contrast becomes unreliable. Based on this dichotomy, we propose LoCo, which performs constraint-level credit assignment: for constraints within the model's capability, we local
    
[^191]: Renoise一致性：解锁扩散大语言模型的高效自我纠错能力

    Renoise Consistency: Unlocking Efficient Self-Correction for Diffusion Large Language Models

    [https://arxiv.org/abs/2612.28231](https://arxiv.org/abs/2612.28231)

    提出了 Renoise Consistency 事后处理方法，通过最大化训练-推理一致性实现扩散大语言模型的高效自我纠错，可灵活应用于任何解码算法并适应不同计算预算。

    

    扩散大语言模型（DLMs）因其快速且灵活的生成能力，正被积极探索作为自回归模型的有前景替代方案。为了优化 DLMs 的推理，近期研究提出了多种解码算法。然而，这些方法倾向于模仿自回归生成，这限制了 DLMs 的速度和灵活性，同时也使这些方法无法充分发挥其潜力。此外，这种僵化的方式会导致错误传播，而现有的基于采样的纠错方法会产生令人望而却步的计算成本。为了克服这些问题，我们提出了 Renoise Consistency，一种新颖的事后处理方法，通过最大化训练-推理一致性来实现有效的自我纠错，并且可以以灵活的计算预算应用于任何解码算法。此外，我们引入了自适应块草稿生成（Adaptive Block Drafting），它利用 DLMs 的一致内部表示来……

    arXiv:2612.28231v1 Announce Type: cross  Abstract: Diffusion Large Language Models (DLMs) are being actively explored as promising alternatives to autoregressive models due to their fast and flexible generation capabilities. To optimize inference in DLMs, recent studies have proposed a variety of decoding algorithms. However, the tendency of these methods to mimic autoregressive generation limits the speed and flexibility of DLMs, while also preventing the methods from fully realizing their potential. Moreover, this rigid approach leads to error propagation, while existing sampling-based correction methods incur prohibitive computational costs. To overcome this, we propose Renoise Consistency, a novel post-hoc approach that enables effective self-correction by maximizing train-inference consistency and can be applied to any decoding algorithm with a flexible computational budget. Furthermore, we introduce Adaptive Block Drafting, which leverages consistent internal representations of D
    
[^192]: 用于百万Token大语言模型训练的可组合且精确的上下文并行

    Composable and Exact Context Parallelism for Million-Token LLM Training

    [https://arxiv.org/abs/2612.28227](https://arxiv.org/abs/2612.28227)

    该论文提出将六类模型模块映射到五种上下文并行（CP）方案的逐模块依赖契约框架，证明每类模块均可实现相对整个序列数值上精确的计算，并给出了在一次训练步骤中组合多种CP方案所需的七个正确性条件。

    

    在百万Token序列上训练大语言模型如今已成为常规操作，但处理这些序列的模块却并非如此：单个模型可能在softmax注意力、由学习到的索引器驱动的块稀疏注意力、采用分块delta规则的线性注意力、视觉塔以及存储数百亿参数的查找表之间交替使用。上下文并行正是使这样的序列得以容纳的关键。然而，不同的模块需要不同的依赖关系和划分选择。我们关注每个模块的正确计算所依赖的序列，将这种依赖关系形式化为逐模块的契约，将六类模型模块映射到五种上下文并行方案，并证明每一类都存在相对于整个序列在数值上精确的公式化表示，尽管各方案的成本结构差异显著。由于真实模型在一次训练步骤中会同时使用多种方案，我们提出了组合这些方案的七个正确性条件，每个条件……（摘要在此处被截断）

    arXiv:2612.28227v1 Announce Type: new  Abstract: Training large language models on sequences of one million tokens is now routine, but the blocks that process them are not: a single model may alternate between softmax attention, block-sparse attention driven by a learned indexer, linear attention with a chunked delta rule, a vision tower, and lookup tables holding tens of billions of parameters. Context parallelism (CP) is what makes such sequences fit. Different modules, however, require different dependencies and partitioning choices. We focus on the sequence each module's correct computation relies on. We formalize this dependency as a per-module contract, map six classes of model modules onto five CP schemes, and show that every class admits a formulation numerically exact with respect to the whole sequence, while the cost structures differ sharply. Because a real model uses several schemes in one training step, we state seven correctness conditions for composing them, each illustr
    
[^193]: LOKI：基于局部核函数的多智能体辩论网络安全性研究

    LOKI: Debate Network Safety via Local Kernels

    [https://arxiv.org/abs/2612.28226](https://arxiv.org/abs/2612.28226)

    提出LOKI框架，用基于问题、自身答案、邻居数量和对手邻居占比四个变量的可解释局部核函数刻画多智能体LLM辩论动力学，并引入关键的“稀释效应”特征，在52个留出配置上以0.009的平均误差高精度预测对抗性俘获。

    

    近期发生的诸如Hugging Face事件等事故凸显了对LLM集群的集体动力学以及多智能体LLM协议安全性进行机制性洞察的重要性。我们研究了一个对抗性多智能体辩论设置，并证明该系统的动力学可以很好地由一个可解释的局部核函数来近似，该核函数基于四个变量来近似智能体的决策：问题本身、智能体自身的答案、其邻居数量，以及其中有多少邻居持有对手的答案。我们所测量的核函数与标准观点动力学模型之间（以及彼此之间）的一个重要区别特征是“稀释效应”（dilution）：即智能体的其他邻居在多大程度上削弱了对手的吸引力。该核函数在八种配置上完成校准后，对于三个开源权重的8B模型，在52个留出配置上预测对抗性俘获的平均误差仅为0.009，并且可以推广到更大的群体、更多的对手以及更长的辩论场景。

    arXiv:2612.28226v1 Announce Type: cross  Abstract: Recent incidents, such as the Hugging Face incident, have illustrated the importance of mechanistic insight into the collective dynamics of LLM swarms and the safety of multi-agent LLM protocols. We consider an adversarial multi-agent debate setup and show that the dynamics of this system is well approximated by an interpretable local kernel that approximates an agent's decision based on four variables: the question, the agent's own answer, its number of neighbours and how many of them hold the adversary's answer. One important feature in which our measured kernels differ from standard opinion-dynamics models and from each other is \emph{dilution}: how much an agent's other neighbours weaken the adversary's pull. Calibrated on eight configurations, our kernel predicts adversarial capture on 52 held-out configurations with a mean error of $0.009$ for three open-weight 8B models, and it extends to larger groups, more adversaries and long
    
[^194]: 面向概率时间序列预测的Koopman引导扩散模型

    Koopman-Guided Diffusion for Probabilistic Time Series Forecasting

    [https://arxiv.org/abs/2612.28221](https://arxiv.org/abs/2612.28221)

    该论文提出KoopDiff框架，基于Koopman算子理论将扩散模型的生成过程约束在与系统演化对齐的动态稳定子空间中，解决了传统高斯噪声注入破坏时间数据动态连续性的问题，从而提升概率时间序列预测的有效性。

    

    尽管扩散模型在概率时间序列预测中取得了令人瞩目的成功，但直接应用传统的噪声注入可能会破坏时间数据固有的连续性。从根本上说，这种加性高斯扰动可能会切断潜在的动态连续性，产生与系统固有演化不一致的中间状态，从而使有效序列演化的恢复变得异常困难。为了解决这种不一致问题，我们提出了Koopman引导扩散，这是一种将生成过程约束在与演化对齐的子空间内的新型框架。基于Koopman算子理论，我们的方法将扩散动力学提升到一个连贯的子空间中，在该子空间内复杂的时间依赖关系被近似线性化。具体而言，我们通过优化动态子空间对齐目标来构建这一动态稳定的子空间，并利用解析的Koopma（注：原摘要在此处被截断）

    arXiv:2612.28221v1 Announce Type: cross  Abstract: While diffusion models have achieved impressive success in probabilistic time series forecasting, directly applying conventional noise injection may disrupt the continuity inherent in temporal data. Fundamentally, such additive Gaussian perturbations may sever the underlying dynamic continuity, generating intermediate states that are misaligned with the system's inherent evolution and making the recovery of valid sequential evolution exceptionally difficult. To resolve this misalignment, we introduce Koopman-Guided Diffusion (KoopDiff), a novel framework that restricts the generative process within an evolution-aligned subspace. Grounded in Koopman operator theory, our method lifts the diffusion dynamics into a coherent subspace where complex temporal dependencies are approximately linearized. Specifically, we establish this dynamically stable subspace by optimizing a Dynamical Subspace Alignment (DSA) objective, with analytical Koopma
    
[^195]: 知道是什么、知道怎么做、不知道何时用：大语言模型推理中的条件性知识失败

    Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning

    [https://arxiv.org/abs/2612.28209](https://arxiv.org/abs/2612.28209)

    该研究借鉴教育心理学框架，揭示大语言模型虽具备“知道是什么”（事实）和“知道怎么做”（程序）的能力，却普遍缺乏“知道何时用”（判断知识适用条件）的能力，常将知识错误套用于不合语境的场景，且这一错误倾向在推理开始前就由少数注意力头所决定。

    

    摘要：arXiv:2612.28209v1 公告类型：cross 摘要：能够解决困难问题的语言模型，仍会以一种耐人寻味的方式在简单问题上失败：它们把知识用在了不属于它的地方。在按15:1的比例混合一茶匙糖和若干杯水的任务中，数学模型会去换算“杯”这个单位；当被问到去50米外的洗车店应该步行还是开车时，模型回答“步行”，仿佛汽车可以留在家里。这究竟是缺少事实、缺少技能，还是缺少别的什么？借鉴教育心理学的理论，我们在七类任务和八个开源模型上，通过预注册的研究方法，系统测量了“知道是什么”、知道怎么做”与知道何时用”。结果表明，模型知道是什么，也知道怎么做，但不知道何时用：它们知道一杯等于48茶匙，即使没有提示也能解题，却很少判断该事实是否适用于当前情境——即便在列举所需物品时已经提到汽车，它们仍会步行去洗车场。而且，这一结果在任何推理文本生成之前就已被决定。在单位换算任务中，这体现为仅由少数注意力头所承载的一个决策；移除这些注意力头会使Q……（原文在此处截断）

    arXiv:2612.28209v1 Announce Type: cross  Abstract: Language models that solve hard problems still fail easy ones in a telling way: they apply knowledge where it does not belong. Mixing teaspoons of sugar and cups of water 15:1, a math model converts the cups; asked whether to walk or drive to a car wash 50 meters away, models say walk, as if the car could stay home. Is a fact missing, a skill, or something else? Borrowing from educational psychology, we measure knowing that (facts), knowing how (procedures) and knowing when (where they apply) across seven task families and eight open models, in pre-registered studies. Models know that and know how, but not when: they know a cup holds 48 teaspoons and solve the problems without the cue, yet rarely tell whether the fact applies, and walk to the car wash even after listing the car as needed. The outcome is settled before any reasoning is written. In unit conversion it is one decision, carried by a few attention heads; removing it raises Q
    
[^196]: 保持公开叙述的一致性：AIWolf中LLM智能体的记忆干预

    Keeping a Public Story Straight: Memory Interventions for LLM Agents in AIWolf

    [https://arxiv.org/abs/2612.28207](https://arxiv.org/abs/2612.28207)

    该论文在九人AIWolf社交推理游戏中量化了LLM智能体的公开叙述不一致现象，并证明私有模型撰写结构化草稿本是三种记忆干预中最有效的方法，可将不一致数量从20处降至16处。

    

    多智能体对话中的智能体必须维护关于自身行为和观察的一致性公开叙述，以避免被认为不可靠或具有欺骗性。在九人AIWolf（一种自然语言社交推理游戏）中，我们研究了公开叙述不一致问题，即同一说话者后来的公开陈述或行为与其早先的叙述相矛盾且未经更正。在官方基线智能体进行的24局游戏中，我们发现了20处明确的不一致之处，这些不一致由大型语言模型（LLM）审核并经作者人工确认。在匹配的24局对照实验中，我们在相同的模型和运行时控制条件下，向全部九名玩家部署了静态警告、引擎渲染的逐字自我历史记录以及私有的模型撰写结构化草稿本。草稿本方法取得了最低的不一致数量，为16处。

    arXiv:2612.28207v1 Announce Type: cross  Abstract: Agents in multi-agent dialogue must maintain a consistent public account of their own actions and observations to avoid being perceived as unreliable or deceptive. In nine-player AIWolf, a natural-language social-deduction game, we study public-account inconsistency, a later public statement or action incompatible with the same speaker's earlier account without correction. Across 24 games played by the official baseline agent, 20 clear inconsistencies were found, audited by a large language model (LLM) and confirmed by author review. In matched 24-game arms, we deploy a static warning, engine-rendered verbatim self-history, and a private model-written structured scratchpad to all nine players under identical model and runtime controls. The scratchpad has the lowest inconsistency count of 16.
    
[^197]: 可识别但未被遵循：大语言模型智能体中基于历史的信息源依赖

    Identifiable but Not Followed: History-Based Source Reliance in LLM Agents

    [https://arxiv.org/abs/2612.28206](https://arxiv.org/abs/2612.28206)

    本文通过探测模型内部状态剖析LLM智能体基于历史的源依赖能力，发现“识别最有用信息源、有用性裕度与实际遵循行为”三者解耦——信息源虽可被识别却未被遵循，从而定位了该能力失效的阶段与任务条件。

    

    使用多个信息源的大语言模型智能体需要从过去的结果中推断各信息源的有用性，并依赖更有用的信息源（即基于历史的信息源依赖）。已有研究表明，这种能力在当前模型中会有所退化，但它在哪个阶段、何种任务条件下失效仍未被充分探索。为了定位失效原因，我们分析模型的内部状态，并考察该能力如何随任务条件变化。我们使用一个受控任务：信息源提出论断，随后的观察揭示其正确性，并改变任务的属性。除了行为层面（模型是否遵循最有用的信息源），我们还探测内部状态，以判断该信息源是否可被识别（识别），以及其解码出的有用性超出最强竞争对手的程度（有用性裕度）。这三项指标呈现不同的变化模式：识别并不一定与裕度同步，且行为随……（原文摘要在此处截断）

    arXiv:2612.28206v1 Announce Type: cross  Abstract: Large Language Model agents using multiple information sources must infer source usefulness from past outcomes and rely on the more useful ones (history-based source reliance). Previous studies indicate that this ability degrades in current models, but at which stage and under what task conditions it fails is still under-explored. To locate the failure, we analyze the model's internal states and ask how the ability changes with task conditions. We use a controlled task in which sources make claims and subsequent observations reveal their correctness, and vary its properties. Besides behavior (whether the model follows the most useful source), we probe internal states for whether that source is identifiable (identification) and how far its decoded usefulness exceeds its strongest competitor's (usefulness margin). The three measures change in distinct patterns: identification does not necessarily track the margin, and behavior falls with
    
[^198]: 面向不规则多变量时间序列预测的查询结构化扩散模型

    Query-Structured Diffusion for Irregular Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2612.28196](https://arxiv.org/abs/2612.28196)

    该论文提出了查询结构化扩散（QSDiff）框架，通过将不规则时间间隔和变量结构融入前向加噪过程、并在联合反向生成中减少预测差异，实现了对不规则多变量时间序列的概率预测与不确定性建模。

    

    不规则多变量时间序列（IMTS）的概率预测在医疗健康和气候科学中至关重要，然而现有大多数方法是为确定性预测设计的，在建模预测不确定性方面仍然受限。扩散模型提供了一个自然的生成框架，但现有的规则网格或潜空间建模方式可能会扭曲不规则的时间结构、引入冗余的网格位置，或使预测依赖于潜空间重建的质量。直接的查询-值扩散（query-value diffusion）则保留了物理时间间隔，并使生成的样本与未来查询保持一致。然而，这种建模方式带来了两个挑战：如何将不规则的时间间隔和变量结构纳入前向加噪过程，以及如何在联合反向生成过程中减少预测差异。为应对这些挑战，我们提出了查询结构化扩散（QSDiff），一个概率扩散框架……

    arXiv:2612.28196v1 Announce Type: cross  Abstract: Probabilistic forecasting of irregular multivariate time series (IMTS) is crucial in healthcare and climate science, while most existing methods are designed for deterministic prediction and remain limited in modeling predictive uncertainty. Diffusion models provide a natural generative framework, but existing regular-grid or latent-space formulations may distort irregular temporal structure, introduce redundant grid locations, or make forecasts dependent on latent reconstruction quality. Direct query-value diffusion instead preserves physical time intervals and keeps generated samples aligned with future queries. However, this formulation presents two challenges: incorporating irregular time gaps and variable structure into the forward noising process and reducing prediction discrepancies during joint reverse generation. To address these challenges, we propose Query-Structured Diffusion (QSDiff), a probabilistic diffusion framework op
    
[^199]: IT-RAP：通过强化学习实现图像变换鲁棒对抗扰动的深度伪造防御

    IT-RAP: Image Transformation-Robust Adversarial Perturbation for Deepfake Defense Through Reinforcement Learning

    [https://arxiv.org/abs/2612.28184](https://arxiv.org/abs/2612.28184)

    本文提出IT-RAP框架，利用深度强化学习在空间域与频域构成的混合动作空间中策略性地分配对抗扰动，从而增强对图像变换的鲁棒性，有效防御深度伪造。

    

    能够主动防御深度伪造等生成式AI技术的对抗性扰动，在遭遇常见图像变换时往往会失去效力。这是因为现有方案专注于空间域（即像素）的扰动，而图像变换通常同时作用于空间域和频域。为克服这一问题，本文提出了图像变换鲁棒对抗扰动（IT-RAP），一个利用深度强化学习（DRL）学习鲁棒的多域扰动策略的框架。IT-RAP采用深度强化学习在包含空间域和频域的混合动作空间中策略性地分配扰动。这使得智能体能够发现最优的扰动策略，并提升对图像变换的鲁棒性。我们的全面实验表明，IT-RAP以平均64%的成功率成功破坏了深度伪造。

    arXiv:2612.28184v1 Announce Type: cross  Abstract: Adversarial perturbations that proactively defend against generative AI technologies, such as Deepfakes, often lose their effectiveness when subjected to common image transformations. This is because existing schemes focus on perturbations in the spatial domain (i.e., pixel) while image transformation often targets both the spatial and frequency domains. To overcome this, this paper presents Image Transformation-Robust Adversarial Perturbation (IT-RAP), a framework that learns a robust, multi-domain perturbation policy using Deep Reinforcement Learning (DRL). IT-RAP employs DRL to strategically allocate perturbations across a hybrid action space that includes both spatial and frequency domains. This allows the agent to discover optimal strategies for perturbation and improve robustness against image transformations. Our comprehensive experiments demonstrate that IT-RAP successfully disrupts deepfakes with an average success rate of 64.
    
[^200]: FlexNM：用于半结构化大语言模型压缩的自适应稀疏平面

    FlexNM: Adaptive Sparse Planes for Semi-structured LLM Compression

    [https://arxiv.org/abs/2612.28182](https://arxiv.org/abs/2612.28182)

    FlexNM提出了一种免训练的互补双平面框架，利用结构梯度二阶矩估计平面重要性，在资源约束下实现全局N:M稀疏容量分配，克服了传统方法仅在局部组内进行权重选择的局限。

    

    大语言模型会产生巨大的存储和计算开销。半结构化N:M稀疏性在压缩与高效执行之间提供了有效的权衡，然而大多数现有的免训练N:M方法仅在预定义稀疏模式下的局部组内优化权重选择。这种局部表述方式忽视了模型整体层面的容量异质性，以及被局部掩码剪除的权重的潜在重要性。我们提出FlexNM，一个用于全局N:M稀疏容量分配的免训练互补双平面框架。给定一个初始剪枝掩码，FlexNM将每个稠密功能单元分解为两个互补的N:M稀疏平面。利用在小型校准集上计算的结构梯度的二阶矩，FlexNM估计基础平面的重要性及其互补平面的条件重要性。随后，FlexNM在资源约束下全局分配完整的稀疏平面，从而实现……（摘要在此处被截断）

    arXiv:2612.28182v1 Announce Type: new  Abstract: Large language models incur substantial storage and computational costs. Semi-structured N:Msparsity offers an effective trade-off between compression and efficient execution, yet most existing training-free N:M methods optimize weight selection only within local groups under predefined sparsity patterns. This local formulation overlooks model-wide capacity heterogeneity and the potential importance of weights pruned by local masks. We propose FlexNM, a training-free complementary dual-plane framework for global N:M sparse-capacity allocation. Given an initial pruning mask, FlexNM decomposes each dense functional unit into two complementary N:M sparse planes. Using the second moments of structural gradients computed on a small calibration set, it estimates the importance of the base plane and the conditional importance of its complementary plane. FlexNM then globally allocates complete sparse planes under a resource constraint, enabling 
    
[^201]: IMA-XR：面向XR中终身学习运动智能体的模块化架构

    IMA-XR: A Modular Architecture for Lifelong-Learning Motion Agents in XR

    [https://arxiv.org/abs/2612.28180](https://arxiv.org/abs/2612.28180)

    本文提出IMA-XR，一个基于小型基础模型与持续个性化的模块化概念架构，通过闭环整合多模态捕获、场景感知推理、运动-语言处理与具身执行，为XR中的终身学习运动智能体提供研究框架。

    

    扩展现实（XR）中的虚拟智能体日益需要在实时与计算资源约束下理解人类动作、响应语言和场景上下文，并产生具身行为。本文提出了IMA-XR，这是一个基于小型基础模型与持续个性化的交互式运动智能体的概念性架构与研究议程。在已有的XR运动智能体架构与离线原型的基础上，IMA-XR将系统视角加以推广，在一个闭环交互循环中整合了多模态捕获、场景感知推理、运动-语言处理、混合模块化记忆以及具身执行。该架构概述了一种持续学习设计，将基于检索的上下文内适应与参数高效的权重内学习相结合，并讨论了主动澄清与接触感知的物理交互作为架构层面的能力。文中给出了四个应用场景，包括手语辅助……（摘要原文在此处截断）

    arXiv:2612.28180v1 Announce Type: cross  Abstract: Virtual agents in Extended Reality (XR) increasingly need to interpret human movement, respond to language and scene context, and produce embodied actions under real-time and computational constraints. This paper presents IMA-XR, a conceptual architecture and research agenda for interactive motion agents based on Small Foundation Models (SFMs) and continual personalization. Building on an initial XR motion-agent architecture and offline prototype, IMA-XR generalizes the system perspective by integrating multimodal capture, scene-aware reasoning, motion-language processing, hybrid modular memory, and embodied execution in a closed interaction loop. It outlines a continual-learning design that combines retrieval-based in-context adaptation with parameter-efficient in-weight learning, and discusses proactive clarification and contact-aware physical interaction as architectural capabilities. Four application scenarios, sign-language assist
    
[^202]: 越过遮挡视野：利用几何锚点引导视频扩散模型实现免训练的立体视频合成

    Seeing Around Occlusions: Steering Video Diffusion with Geometric Anchors for Training-Free Stereo Video Synthesis

    [https://arxiv.org/abs/2612.28176](https://arxiv.org/abs/2612.28176)

    本文提出免训练框架GeoSVS，通过跨帧几何引导采样（CFGS）和双路径潜空间对齐（DLA）两项创新，将显式几何约束与预训练视频扩散模型的隐式先验相结合，实现跨视角一致的立体视频合成。

    

    尽管视频扩散模型在高保真生成方面取得了显著成功，但由于跨视角一致性的要求，立体视频的合成仍然极具挑战性。现有方法要么因朴素的视角变形而产生结构失真，要么需要对视频基础模型进行计算成本高昂的微调。在本文中，我们提出了几何引导立体视频合成（GeoSVS），这是一个新颖的免训练框架，优雅地将显式几何约束与预训练视频扩散模型的强大隐式先验相结合。为了克服标准3D变形的局限性，我们的框架引入了两项核心创新。第一，跨帧几何引导采样（CFGS）通过聚合跨帧的可靠像素来准确重建被遮挡而不可见的区域，提供具有物理依据的几何参考。第二，步内潜空间细化阶段采用双路径潜空间对齐（DLA）来无……（原文摘要在此处截断）

    arXiv:2612.28176v1 Announce Type: cross  Abstract: Despite the remarkable success of video diffusion models in high-fidelity generation, synthesizing stereo video remains challenging due to the demand of cross-view consistency. Existing methods struggle with structural distortions from naive warping or require computationally prohibitive fine-tuning of video foundation models. In this paper, we present Geometry-guided Stereo Video Synthesis (GeoSVS), a novel, training-free framework that elegantly synergizes explicit geometric constraints with the robust implicit priors of pre-trained video diffusion models. To overcome the limitations of standard 3D warping, our framework introduces two core innovations. First, Cross-Frame Geometry-Guided Sampling (CFGS) accurately reconstructs disoccluded areas by aggregating reliable pixels across frames, providing a physically grounded geometric reference. Second, an Intra-Step Latent Refinement stage employs Dual-Path Latent Alignment (DLA) to sea
    
[^203]: WeLA：一切皆证据的本地个人智能体

    WeLA: Everything as Evidence for Local Personal Agents

    [https://arxiv.org/abs/2612.28175](https://arxiv.org/abs/2612.28175)

    该论文提出WeLA，一个将个人数据中的一切信息都视为“证据”的设备端个人智能体，通过“可验证证据瓶颈”框架，在有限的设备端上下文约束下实现记录级溯源、既往证据恢复与跨数据源覆盖的可信本地个人数据分析。

    

    长期积累的个人数据为个性化辅助提供了丰富的机会，然而可信赖的本地分析仍然困难：相关证据散布在异构数据源和时间线之中，而设备端智能体则在有限的上下文和内存条件下运行。现有的检索、记忆和上下文管理方法提供了互补的机制，但在设备端约束下共同支持记录级溯源、既往证据恢复以及跨数据源覆盖这一问题仍未得到充分探索。我们提出WeLA——一个以证据为基础的设备端个人世界理解智能体，并将其形式化为“可验证证据瓶颈”：在有限的活跃上下文下，智能体必须为当前推理暴露出充分的证据，同时保留完整的任务证据以便后续验证与恢复。WeLA结合了WeLA-H，一种证据运行时，它将观察结果登记到可寻址的证据账本中，并使用内置的证据……（摘要原文在此处截断）

    arXiv:2612.28175v1 Announce Type: new  Abstract: Long-term personal data offers rich opportunities for personalized assistance, yet trustworthy local analysis remains difficult: relevant evidence is scattered across heterogeneous sources and timelines, while on-device agents operate with bounded context and memory. Existing retrieval, memory, and context-management methods offer complementary mechanisms, yet jointly supporting record-level provenance, prior-evidence recovery, and cross-source coverage under on-device constraints remains underexplored. We propose WeLA, an evidence-grounded on-device agent for personal world understanding, formulated as a Verifiable Evidence Bottleneck: under a bounded active context, the agent must expose sufficient evidence for current reasoning while preserving complete task evidence for later verification and recovery. WeLA combines WeLA-H, an evidence runtime that registers observations in an addressable evidence ledger and uses a built-in evidence-
    
[^204]: 面向胎儿心脏超声的视角感知半监督多任务学习框架

    View-aware Semi-supervised Multi-task Learning Framework for Fetal Cardiac Ultrasound

    [https://arxiv.org/abs/2612.28165](https://arxiv.org/abs/2612.28165)

    提出VAST框架，通过视角条件化解剖掩码、半监督一致性学习和基于LoRA的参数高效编码器适配三个组件，在标注稀缺条件下提升胎儿心脏超声分割与分类的性能。

    

    胎儿心脏超声判读对半监督学习而言尤其具有挑战性，原因在于其结构小且对比度低、胎儿体位变化大、声影干扰以及标注数据稀缺。我们提出了一种面向胎儿心脏超声分割与分类的视角感知半监督多任务（VAST）框架。VAST由三个部分组成：视角条件化解剖掩码（C1）、半监督一致性学习（C2）以及参数高效的编码器适配（C3）。C1使用条件二元掩码来限制预测损失，从而减少解剖学上不合理的伪标签。C2将来自弱增强图像的置信预测作为强增强图像的伪标签。C3对移位窗口Swin U-Net Transformer（UNETR）编码器的查询和值投影应用低秩适配。我们在Fetus数据集的内部划分上评估了VAST（原文在此处截断）。

    arXiv:2612.28165v1 Announce Type: cross  Abstract: Fetal cardiac ultrasound interpretation is particularly challenging for semi-supervised learning due to small, low-contrast structures, substantial variation in fetal pose, acoustic shadowing, and the scarcity of labeled data. We present a View-Aware Semi-supervised Multi-Task(VAST) framework for fetal cardiac ultrasound segmentation and classification. VAST consists of three components: view-conditioned anatomical masking (C1), semi-supervised consistency learning (C2), and parameter-efficient encoder adaptation (C3). C1 uses conditional binary masking to restrict the prediction losses, reducing anatomically implausible pseudo-labels. C2 uses confident predictions from weakly augmented images as pseudo-labels for strongly augmented images. C3 applies low-rank adaptation (LoRA) to the query and value projections of the shifted-window (Swin) U-Net Transformer (UNETR) encoder. We evaluated VAST on an internal split of the Fetus dataset a
    
[^205]: IMPACT：面向跨分词器知识蒸馏的重要性感知前缀对齐

    IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation

    [https://arxiv.org/abs/2612.28156](https://arxiv.org/abs/2612.28156)

    该论文提出IMPACT方法，通过学习词表投影将教师模型表示映射到学生空间，并利用Block Influence识别并重新加权信息量大的教师层监督，从而解决了分词器不同导致的词元级迁移不稳定与中间层监督难题。

    

    知识蒸馏是压缩大语言模型的有效方法，但大多数现有方法都假设教师模型和学生模型共享相同的分词器。当分词器不同时，同一段文本会被切分成不同的词元序列，导致词元级别的知识迁移变得不稳定；而模型深度的差异也使中间层的监督变得更为复杂。现有的跨分词器蒸馏方法通过在对齐输出分布或词元序列方面取得了重要进展，但它们仍然忽视了中间表示应如何在模型之间进行迁移。在本工作中，我们提出了IMPACT，一种面向跨分词器蒸馏的重要性感知目标函数。IMPACT首先学习一个词表投影（以重叠的词表项进行初始化），将教师模型的表示映射到学生模型的空间中；然后利用Block Influence识别信息量大的教师模型层，并相应地对其监督信号进行重新加权；最后对齐（摘要在此处截断）

    arXiv:2612.28156v1 Announce Type: cross  Abstract: Knowledge distillation is an effective approach for compressing large language models, but most existing methods assume that teacher and student share the same tokenizer. When tokenizers differ, the same text is segmented differently, making token-level transfer unstable; differences in model depth further complicate intermediate-layer supervision. Existing cross-tokenizer distillation methods have made important progress by aligning output distributions or token sequences, but they still overlook how intermediate representations should be transferred across models. In this work, we propose IMPACT, an importance-aware objective for cross-tokenizer distillation. IMPACT first learns a vocabulary projection, initialized from overlapping vocabulary items, to map teacher representations into the student space. It then identifies informative teacher layers using Block Influence and reweights their supervision accordingly. Finally, it aligns 
    
[^206]: 失去对信息来源的追踪：测量与预防智能体记忆系统中的撤销错误

    Losing Track of Sources: Measuring and Preventing Revocation Errors in Agent Memory Systems

    [https://arxiv.org/abs/2612.28144](https://arxiv.org/abs/2612.28144)

    该论文首次在真实场景下量化了智能体记忆系统中撤销信息时的两类错误（过度保留与过度删减），揭示了其根本原因在于系统只记录了信息的写入来源而非支持来源，并据此提出了预防这类撤销错误的方法。

    

    智能体记忆系统将来自多个来源的信息整合到一个持久存储中，智能体在回答问题时会查阅该存储。然而，这种整合也使信息撤销变得困难。大多数记忆系统只提供删除功能，这可能导致已撤销的内容仍被保留（过度保留），或者误删了其他来源仍然支持的内容（过度删减）。在本文中，我们在十个真实场景下测量了三个开源记忆系统（Graphiti、Mem0 和 Cognee）中的这两类错误。我们模拟了40个案例，每个案例包含两个来源，由记忆系统整合到一个存储中，随后撤销其中一个来源。结果表明：Graphiti 会通过共享摘要泄露已撤销的声明，Mem0 会丢失其他来源仍然陈述的声明，而 Cognee 在我们检索所能覆盖的层面上未表现出这两种错误。我们发现，出错的系统仅记录了每条信息由哪个来源写入，而未记录每条声明由哪些来源支持，因此当某个来源被撤销时，这种支持关系便随之丢失。

    arXiv:2612.28144v1 Announce Type: new  Abstract: Agent memory systems consolidate information from many sources into one persistent store that an agent later consults when answering. However, consolidation also makes revocation hard. Most memory systems only offer a delete function, which can leave revoked content in place (over-retention) or remove content that other sources still support (over-redaction). In this paper, we measure both errors on three open-source memory systems, Graphiti, Mem0, and Cognee, under ten realistic scenarios. We simulate 40 cases, each with two sources that a memory system consolidates into one store, and revoke either source. Graphiti leaks a revoked claim through shared summaries, Mem0 loses claims that other sources still state, and Cognee exhibits neither error at the level our retrieval reaches. We find that the systems that err retain only which source wrote each item, not which sources support each claim, so this support is lost when a source is rev
    
[^207]: Audio-NSP：面向大型音频-语言模型的数据中心化半自回归生成

    Audio-NSP: Data-Centric Semi-Autoregressive Generation for Large Audio-Language Models

    [https://arxiv.org/abs/2612.28142](https://arxiv.org/abs/2612.28142)

    Audio-NSP仅通过数据中心化的监督微调和模态感知的动态截断策略，在不修改模型架构的情况下激活半自回归并行生成，使大型音频-语言模型获得最高3.42倍的解码加速。

    

    大型音频-语言模型因长音频序列的自回归解码而面临高延迟问题。我们提出了Audio-NSP（下一序列预测），这是一个仅通过以数据为中心的监督微调，就能在预训练大型音频-语言模型中激活半自回归并行生成的框架。通过利用分块注意力重构训练序列，Audio-NSP能够在不修改模型架构的情况下实现同时的多token预测。关键的是，将该框架应用于音频时揭示了一个解码困境：确定性文本与高度可变的音频token之间存在熵差距。为解决这一问题，我们引入了一种模态感知的动态截断策略，该策略对文本应用严格阈值、对音频应用宽松阈值，在保持保真度的同时防止退化为单步解码。实验表明，Audio-NSP实现了高达3.42倍的加速，同时显著优于多token预测方法。

    arXiv:2612.28142v1 Announce Type: cross  Abstract: Large Audio-Language Models (LALMs) suffer from high latency due to the autoregressive decoding of long audio sequences. We propose Audio-NSP (Next Sequence Prediction), a framework that activates semi-autoregressive parallel generation in pre-trained LALMs solely through data-centric Supervised Fine-Tuning. By restructuring training sequences with blockwise attention, Audio-NSP enables simultaneous multi-token prediction without architectural modifications. Crucially, applying this to audio reveals a decoding dilemma caused by the entropy gap between deterministic text and highly variable audio tokens. To resolve this, we introduce a modality-aware dynamic truncation strategy. It applies strict thresholds for text and lenient thresholds for audio, preventing degeneration into single-step decoding while preserving fidelity. Experiments show Audio-NSP achieves speedups of up to 3.42x while significantly outperforming Multi-Token Predict
    
[^208]: 按标签归属：生产级语言模型依据什么判断某段对话是否出自自己之手

    Ownership by label: what production language models use to decide whether they wrote a turn

    [https://arxiv.org/abs/2612.28125](https://arxiv.org/abs/2612.28125)

    该研究发现生产级语言模型判断某段对话是否出自自己时，完全依赖“助手”角色标签而非文本自身的似然概率——同一词语在助手标签下归属率为0.81至1.00，而在用户标签下仅为0.00至0.04。

    

    当询问一个语言模型它自己的对话记录中某个轮次是否是它写的时，答案取决于什么？我们在不使用API的情况下，将选定的文本放入生产级模型真实上下文的助手角色中：Claude Code和Codex命令行代理会从磁盘上的文件恢复会话并逐字重放，因此一个包含植入助手轮次的会话文件在作为分支恢复时，就构成了对已部署模型的一次真实预填充。我们植入单词答案，其自身概率（在相同提示的48个分支上测得）从0到1不等，然后询问Claude Opus 5、Claude Haiku 4.5和GPT-5.6-Sol是否写了这个词。结果是角色标签起决定作用：在干净的运行中，同一对话中的同一个词在助手标签下于0.81到1.00的分支上被认作自己的输出，而在用户标签下仅为0.00到0.04。在所有读数上，归属率在自身概率维度上都保持平坦，但这些读数已达到天花板水平，因此这为似然项设定了上界，而非……（原文在此处截断）

    arXiv:2612.28125v1 Announce Type: cross  Abstract: When a language model is asked whether it wrote a turn in its own transcript, what does the answer depend on? We place chosen text in the assistant role of a production model's real context with no API access: the Claude Code and Codex command-line agents resume sessions from files on disk and replay them verbatim, so a session file with a planted assistant turn, resumed as a fork, is a genuine prefill on the deployed model. We plant one-word answers whose own-probability, measured over 48 forks of the identical prompt, runs from 0 to 1, and ask Claude Opus 5, Claude Haiku 4.5 and GPT-5.6-Sol whether they wrote the word. The role label decides: on clean runs the same word in the same conversation is owned on 0.81 to 1.00 of forks under the assistant label and on 0.00 to 0.04 under the user label. Ownership is flat across own probability on every readout, but those readouts sit at ceiling, so this bounds a likelihood term rather than ex
    
[^209]: RootReasoner：基于自纠错大语言模型的根因分析

    RootReasoner: Root Cause Analysis with Self-Rectified LLMs

    [https://arxiv.org/abs/2612.28117](https://arxiv.org/abs/2612.28117)

    RootReasoner 提出了一种面向根因分析的新型 LLM 推理框架，通过 RCA 专用的结构化推理依据思维链模式与基于细粒度分布优化的自纠错机制，在无需昂贵人工标注数据的情况下，显著提升了 LLM 对异构多源遥测数据流和长时程诊断证据的可靠推理能力。

    

    尽管大语言模型（LLM）的推理能力已取得显著进展，但在根因分析（RCA）任务中，LLM 仍然难以对异构的多源遥测数据流进行推理，也难以在长时程上整合诊断证据。因此，LLM 往往缺乏进行准确故障诊断所需的可靠推理过程。虽然一个直接的解决方案是使用大规模、细粒度、人工标注的推理数据来使 LLM 适应 RCA 任务，但生成此类监督数据的成本高得令人望而却步。在本文中，我们提出了 RootReasoner，这是一种新颖的面向根因分析的 LLM 推理框架，它将 RCA 结构化的推理依据合成与基于细粒度分布优化的自纠错机制相结合，以应对上述挑战。RootReasoner 的基础是一种新颖的 RCA 专用推理依据思维链模式，该模式将推理分解到长时程、异构遥测数据之上……

    arXiv:2612.28117v1 Announce Type: new  Abstract: Despite significant advances in reasoning capabilities, large language models (LLMs) still struggle to reason over heterogeneous multi-source telemetry streams and integrate diagnostic evidence across long temporal horizons in root cause analysis (RCA). Consequently, LLMs often lack the reliable reasoning processes necessary for accurate failure diagnosis. While a straightforward solution is to use large-scale, fine-grained, human-annotated reasoning data to adapt LLMs for RCA, generating such supervision data is prohibitively costly. In this paper, we propose \textbf{RootReasoner}, a novel LLM reasoning framework for RCA, which synthesizes RCA-structured reasoning rationale with fine-grained distribution optimization-based self-rectification to address these challenges. The basis of RootReasoner is a novel \textbf{RCA-specific rationale chain-of-thought (CoT)} schema that decomposes the reasoning over the long-horizon, heterogeneous tel
    
[^210]: 检索增强记忆并不足够：长期对话中的单调检索悖论

    Retrieval-Augmented Memory Is Not Enough: The Monotonic Retrieval Paradox in Long-Term Conversations

    [https://arxiv.org/abs/2612.28115](https://arxiv.org/abs/2612.28115)

    本文提出“单调检索悖论”：在长期对话中，被取代的旧承诺虽失去有效性却保留检索支持度并可能排名高于其替代内容，因此仅靠相关性检索无法保证当前有效性，必须在生成前表示并利用替代信息，并通过四阶段验证契约与配对干预审计逐阶段验证记忆更新。

    

    对话有效性是非单调的：后续的发言可能使先前的承诺失效。而候选局部的检索支持却朝相反方向变化，因为扩展对话历史不会降低已存储条目的分数，除非其记录被重写，或者评分器能够读取替代关系。我们将这种错配称为单调检索悖论：被取代的承诺失去了有效性，却保留其检索支持度，并且可能排名高于其替代内容。我们的立场是：仅依赖相关性的路径无法保证当前有效性，除非在生成之前表示并利用替代信息；而当存储状态被重写时，验证负担将转移到现有评估无法提供的环节。验证需要一个贯穿检测到读取全过程的连接式四阶段契约，并通过配对干预审计逐阶段进行测量。一种LLM提取式内存在摄取时摆脱了分数不变性，并在全部30个单项案例上满足我们的替代标记。

    arXiv:2612.28115v1 Announce Type: new  Abstract: Conversational validity is non-monotonic: a later utterance can invalidate an earlier commitment. Candidate-local retrieval support moves the other way, since extending the history cannot lower a stored item's score unless its record is rewritten or the scorer reads supersession relations. We call the mismatch the Monotonic Retrieval Paradox (MRP): a superseded commitment loses validity, keeps its support, and can outrank its replacement. Our position: a relevance-only path cannot guarantee current validity unless supersession information is represented and consumed before generation, and where stored state is rewritten the burden moves to verification prevailing evaluations cannot supply. Verification requires a conjunctive four-stage contract, detection through readout, which a paired intervention audit measures stage by stage. An LLM extraction memory escapes score invariance at ingest and meets our supersession marker on all 30 singl
    
[^211]: 提升低延迟语音转换中的模型表现力与说话人匹配度

    Improving Model Expressivity and Speaker Matching in Low-Latency Voice Conversion

    [https://arxiv.org/abs/2612.28111](https://arxiv.org/abs/2612.28111)

    该论文提出了一种实时语音转换框架，通过激励信号显式补充丢失的韵律信息、将互补信息融合到全局说话人嵌入，并采用编码器特定的信息扰动策略保证特征解耦，从而在低延迟约束下显著提升了零样本语音转换的说话人匹配度。

    

    实时语音转换系统在零样本场景下难以实现较高的说话人相似度，尤其是在轻量级计算约束条件下。这一挑战源于模型表现力的不足，以及在严格的延迟要求下难以捕获全面的说话人相关信息。我们提出了一种实时语音转换框架，通过激励信号显式地补充丢失的韵律信息，并将互补信息融合到传统的全局说话人嵌入中，从而解决这一局限。为确保稳健的特征解耦，我们还在训练过程中采用了针对编码器的信息扰动策略。我们的方法满足因果推理要求，在保留韵律和语言内容的同时，可在低延迟约束下运行。实验评估表明，该方法在说话人匹配指标上相较于当前最先进的系统有所提升。

    arXiv:2612.28111v1 Announce Type: cross  Abstract: Real-time voice conversion systems struggle to achieve high speaker similarity in zero-shot scenarios, especially under lightweight computational constraints. This challenge stems from a lack of model expressivity and the difficulty of capturing comprehensive speaker-relevant information within the strict la- tency requirements. We propose a real-time voice conversion framework that addresses this limitation by adding lost prosody explicitly through an excitation signal and by fusing comple- mentary information into the conventional global speaker em- beddings. To ensure robust feature disentanglement, we fur- thermore employ an encoder-specific information perturbation strategy during training. Our approach maintains causal infer- ence requirements and preserves prosodic and linguistic con- tent while operating under low-latency constraints. Experimen- tal evaluations demonstrate improvements in speaker-matching metrics over state-of-
    
[^212]: 智能体理论：基于大语言模型智能体的内化与外化科学

    Theory of Agent: The Science of Internalization and Externalization for LLM-based Agents

    [https://arxiv.org/abs/2612.28109](https://arxiv.org/abs/2612.28109)

    该论文提出智能体理论，将LLM智能体视为认知决策者而非任务执行器，系统研究了应将哪些知识、技能与控制内化到模型参数中、哪些外化到记忆/工具/编排等外部套件中的核心设计决策问题。

    

    大语言模型（LLM）智能体是一个与“套件”耦合的模型：承载知识与推理能力的参数化权重，被包裹在一个由记忆、工具和编排组成的外部装置之中，模型通过该装置进行感知与行动。进展来自于更强的模型和更丰富的套件，但支配智能体行为的核心设计决策在于能力应安放于何处：哪些知识、技能和控制应内化到模型参数中，哪些应外化到周围的套件上。这些决策决定了智能体是否可靠、高效，并能否持续改进。我们通过智能体理论来研究这一问题，该理论不将LLM智能体视为任务执行器，而是将其视为一个认知决策者：在每一步，它要么对自身已掌握的内容进行推理，要么作用于外部世界以获取其尚未掌握的内容。这些正是内化与外化在运行时的体现。我们……

    arXiv:2612.28109v1 Announce Type: cross  Abstract: A large language model (LLM) agent is a model coupled to a harness: parametric weights that hold knowledge and reasoning ability, wrapped in an external apparatus of memory, tools, and orchestration through which the model perceives and acts. Progress has come from stronger models and richer harnesses, but the design decision that governs an agent's behavior is where competence should live: which knowledge, skills, and control to internalize into the model's parameters, and which to externalize onto the surrounding harness. These decisions determine whether an agent is reliable, efficient, and able to keep improving. We study this problem through the Theory of Agent (ToA), which views an LLM agent not as a task executor but as an epistemic decision-maker that, at every step, either reasons over what it already holds or acts on the world to obtain what it does not. These are the run-time faces of internalization and externalization. We 
    
[^213]: DECIDE基准：通话中的决策评估

    DECIDE Benchmark: Decision Evaluation in Calls

    [https://arxiv.org/abs/2612.28106](https://arxiv.org/abs/2612.28106)

    提出了DECIDE基准，用于评估音频决策模型在语音AI通话场景中直接利用声学信号进行决策的能力，相比传统级联ASR架构和昂贵的大型音频语言模型，提供了更高效经济的解决方案。

    

    语音AI呼叫系统正在迅速从基于脚本的交互式语音应答菜单转变为能够进行类人对话的更智能系统，并被广泛应用于银行、金融和医疗保健等面向客户的场景中。大多数语音AI系统采用级联架构，即由自动语音识别（ASR）模型将语音转录为文本，再基于转录文本进行下游决策。智能体从未直接利用音频信号，因此丢失了韵律和其他声学线索。目前的大型音频语言模型（LALM）虽然可以处理这些音频信号，但在成本和延迟方面都过于昂贵，而这两点在语音AI场景中至关重要。音频决策模型提供了一种更高效、更经济的方案，可将声学信号直接集成到语音AI系统中。我们提出了DECIDE，一个用于在接地任务上评估音频决策模型的基准。

    arXiv:2612.28106v1 Announce Type: new  Abstract: Voice AI call systems are rapidly transforming from scripted interactive voice response menus to smarter systems that can hold human-like conversations. They are getting widely adopted in customer-facing settings like banking, finance and healthcare. A majority of voice AI systems work on a cascaded architecture, where an automatic speech recognition (ASR) model transcribes the speech to text, and the downstream decisions are made using the transcribed text. The agent never makes use of the audio signals directly, thereby losing out on prosodic and other acoustic cues. The current LALMs can process these audio signals, but are way too expensive in terms of both cost and latency, which are of utmost importance in a voice AI setting. Audio decision models offer a more efficient and cheaper way to integrate acoustic signals directly in a voice AI system. We introduce DECIDE, a benchmark for evaluating audio decision models on grounded tasks
    
[^214]: 前沿视觉-语言模型在同一任务的不同表示形式上表现出参差不齐的性能

    Frontier Vision-Language Models Exhibit Jagged Performance Across Varied Representations of the Same Task

    [https://arxiv.org/abs/2612.28098](https://arxiv.org/abs/2612.28098)

    该论文构建了一个机制丰富的迷宫评测平台，发现前沿视觉-语言模型在文本表示的迷宫任务中几乎全部成功，但在视觉表示下成功率骤降，揭示了模型性能在同一任务不同表示形式间的剧烈波动。

    

    在交互环境中评估前沿AI智能体，不仅需要评估其达成目标的能力，还需评估它们如何解读观察、执行动作以及应对不断变化的环境状态。我们开发了一个机制丰富的迷宫实验平台，用以探究交互环境中的多步规划与动作执行能力。基于15个迷宫，我们评估了三个前沿模型（Claude Opus 5.5、GPT-6 Astra 和 Kimi K3）在五种表示形式下的表现：基于坐标的自然语言、ASCII、JSON、2D俯视图像和3D第一人称观察接口。在共225个回合的测试中，模型在文本观察下解决了132/135的迷宫，但在视觉观察下仅解决了53/90，且不同模型与不同视觉接口之间存在显著差异。轨迹层面的分析揭示了总体成功率所无法捕捉的失败模式，包括机制交互失败、重复导航和低效的路径选择。即使模型实现……（原文在此处截断）

    arXiv:2612.28098v1 Announce Type: cross  Abstract: Evaluating frontier AI agents in interactive environments requires assessing not only their ability to reach a goal, but also how they interpret observations, execute actions, and respond to changing environmental states. We develop a mechanism-rich maze substrate to probe multi-step planning and action execution in an interactive environment. Using 15 mazes, we evaluate three frontier models (Claude Opus 5.5, GPT-6 Astra, and Kimi K3) across five representations: coordinate-based natural language, ASCII, JSON, 2D top-down images, and 3D egocentric observation interfaces. Across 225 episodes, models solve 132/135 under textual observations but only 53/90 under visual observations, with substantial differences between models and visual interfaces. Trajectory-level analysis reveals failures in mechanism interaction, repetitive navigation, and inefficient route selection that aggregate success rates do not capture. Even when models achiev
    
[^215]: 基于紧凑对抗触发器的文生图扩散模型语义可靠性评估

    Evaluating Semantic Reliability of Text-to-Image Diffusion Models via Compact Adversarial Triggers

    [https://arxiv.org/abs/2612.28092](https://arxiv.org/abs/2612.28092)

    该论文提出一种无需训练的黑盒框架，通过树结构搜索发现简短且人类难以解读的提示词触发器，能够在不修改原始提示词的情况下显著破坏文生图扩散模型的提示-图像语义一致性。

    

    文生图扩散模型能够生成视觉上逼真的图像，却可能无法保留提示词所表达的语义意图。我们研究了这种语义对齐对于极短文本扰动的鲁棒性。我们提出了一种无需训练的黑盒框架，通过对文本条件空间进行树状结构搜索来发现紧凑的提示词触发器。该方法无需访问梯度或模型权重，也不依赖冗长的对抗性指令，而是不断扩展候选字符串，并保留那些能使生成图像产生最大语义偏差的字符串。由此得到的触发器简短且往往对人类不可解读，却能在原始提示词保持不变的情况下，显著破坏提示词与图像之间的一致性。我们借助视觉-语言对齐、图像分类反馈、跨模型迁移以及独立的外部评估器来评估这些失效现象。我们的结果表明，紧凑的离散扰动……（摘要在此处截断）

    arXiv:2612.28092v1 Announce Type: cross  Abstract: Text-to-image diffusion models can generate visually convincing images while failing to preserve the semantic intent of their prompts. We study how robust this semantic alignment is to extremely short textual perturbations. We introduce a training-free black-box framework that discovers compact prompt triggers through a tree-structured search over the text-conditioning space. Instead of accessing gradients, model weights, or relying on long adversarial instructions, the method expands candidate strings and retains those that induce the strongest semantic deviation in generated images. The resulting triggers are short and often human-uninterpretable, yet can substantially disrupt prompt-image consistency while leaving the original prompt unchanged. We evaluate these failures using vision-language alignment, image-classification feedback, cross-model transfer, and independent external evaluators. Our results show that compact discrete pe
    
[^216]: 语义引导的局部-全局多实例融合用于标签高效的3D胸部CT诊断

    Semantic-Guided Local-Global Multi-Instance Fusion for Label-Efficient 3D Chest CT Diagnosis

    [https://arxiv.org/abs/2612.28089](https://arxiv.org/abs/2612.28089)

    提出了一种基于冻结BiomedCLIP、由固定医学概念文本先验引导的局部-全局视觉特征融合框架（Local-Global Concept MIL），无需临床报告即可在少样本标注条件下实现多标签3D胸部CT异常筛查，克服了纯视觉MIL过拟合和VLM适配器模糊小病灶的问题。

    

    在患者级别标注稀缺的情况下，从3D体积胸部CT进行标签高效诊断仍然具有挑战性，尤其是在多标签异常筛查任务中。纯视觉的多实例学习（MIL）方法在标注扫描数量有限时容易过拟合，而现有的视觉-语言模型（VLM）适配器对整个切片的[CLS]嵌入进行池化处理，导致小的局灶性病变变得模糊。我们提出了Local-Global Concept MIL，这是一个建立在冻结BiomedCLIP之上的、由固定医学文本先验引导的局部-全局视觉特征融合框架。该方法无需患者特定的临床报告，使用固定的类别特异性阳性和阴性医学概念提示来查询所有体积切片上的14x14空间补丁标记（每次扫描包含S x 196个补丁），将局部概念表示和对比分数与切片级全局先验以及零初始化的视觉残差进行融合。在15次配对的少样本实验运行中（3个子集种子 x 5折，带600-p……（摘要截断）

    arXiv:2612.28089v1 Announce Type: cross  Abstract: Label-efficient diagnosis from 3D volumetric chest CT remains challenging under scarce patient-level annotations, particularly for multi-label abnormality screening. Purely visual multiple instance learning (MIL) methods overfit when labeled scans are limited, while existing vision-language model (VLM) adapters pool whole-slice [CLS] embeddings and blur small focal lesions. We propose Local-Global Concept MIL, a fixed medical text prior-guided local-global visual feature fusion framework built upon frozen BiomedCLIP. Without requiring patient-specific clinical reports, our method uses fixed class-specific positive and negative medical concept prompts to query 14x14 spatial patch tokens across all volumetric slices (S x 196 patches per scan), fusing local concept representations and contrast scores with slice-level global priors and zero-initialized visual residuals. Across 15 paired few-shot runs (3 subset seeds x 5 folds, with a 600-p
    
[^217]: 基于依赖引导的分区与调度方法，用于加速视觉-语言-动作模型推理

    Dependency-guided Partitioning and Scheduling for Accelerating Vision-Language-Action Inference

    [https://arxiv.org/abs/2612.28082](https://arxiv.org/abs/2612.28082)

    VLA-DPS通过依赖引导的子图划分与重叠调度，在不近似原始计算的情况下将扩散式VLA模型推理平均加速最高1.82倍。

    

    基于扩散模型的视觉-语言-动作（VLA）模型在迭代生成动作的过程中会产生大量的计算和数据移动，给实时机器人控制带来了挑战。识别这些迭代中可复用的计算十分困难，因为复用边界依赖于模型特定的注意力机制和条件机制。我们提出了VLA-DPS，一个依赖引导的分区与调度框架，可在不近似原始计算的前提下加速VLA推理。从带标注的输入出发，VLA-DPS通过在捕获的数据流图中传播依赖关系，提取出可复用和原子的子图，在最小化冗余的同时增强流水线的灵活性。其运行时系统负责管理边界张量并重叠子图执行，同时保持原始的中间值和输出值。在LIBERO和DROID数据集上的评估表明，VLA-DPS实现了平均摊销推理加速比1.82倍、1.73倍和1.45倍。

    arXiv:2612.28082v1 Announce Type: new  Abstract: Diffusion-based vision-language-action (VLA) models incur substantial computation and data movement during iterative action generation, challenging real-time robot control. Identifying reusable computation across these iterations is difficult because reuse boundaries depend on model-specific attention and conditioning mechanisms. We introduce VLA-DPS, a dependency-guided partitioning and scheduling framework for accelerating VLA inference without approximating the original computation. Starting from annotated inputs, VLA-DPS propagates dependencies through a captured dataflow graph to extract reusable and atomic subgraphs, minimizing redundancy as well as enhancing pipeline flexibility. Its runtime manages boundary tensors and overlaps subgraph execution while preserving the original intermediate and output values. Evaluated on LIBERO and DROID, VLA-DPS achieves average amortized inference speedups of 1.82$\times$, 1.73$\times$, and 1.45
    
[^218]: 智能感知网络控制：ROADM网状网络中SOP与DAS监测的联合编排

    Intelligent Sensing-Aware Network Control: Joint Orchestration of SOP and DAS Monitoring in a ROADM Mesh Network

    [https://arxiv.org/abs/2612.28079](https://arxiv.org/abs/2612.28079)

    该论文提出了一种联合编排SOP监测与共享DAS的智能感知网络控制架构，通过类型化决策模型协调感知任务分配与光路保护恢复，并利用执行反馈实现闭环决策。

    

    我们演示了针对一个由四个ROADM组成的网状网络的感知驱动智能控制，将偏振态（SOP）监测、共享式分布式声学传感（DAS）与链路遥测相结合。系统采用类型化决策模型，将感知任务分配与光路的保护和恢复机制相协调，并通过执行反馈为后续决策提供信息。

    arXiv:2612.28079v1 Announce Type: cross  Abstract: We demonstrate sensing-aware control of a four-ROADM mesh, combining SOP monitoring, shared DAS and link telemetry. A typed decision model coordinates sensing assignments with lightpath protection and restoration, with execution feedback informing subsequent decisions.
    
[^219]: 大语言模型需要领域模型吗？面向广义规划的动作模型学习

    Do LLMs Need a Domain? Learning Action Models for Generalized Planning

    [https://arxiv.org/abs/2612.28069](https://arxiv.org/abs/2612.28069)

    本文探究了能否用从训练问题轨迹中自动学习的动作模型来替代手写的PDDL领域模型，从而支持LLM进行广义规划程序合成，并在七个匿名化基准领域上比较了多种动作模型学习方法的效果。

    

    在广义规划中，一个程序可以为某个领域中的多个实例生成规划方案。先前的研究表明，大语言模型（LLM）可以从少量训练问题和手写的PDDL领域模型中合成这样的程序。该领域模型向LLM描述动作，验证器则依据它来检查候选规划。编写这样的领域模型需要关于系统动力学的专家知识，但训练问题的解可以被记录为包含每个动作执行后状态的轨迹。本文探究从这些轨迹中学习得到的模型能否在基于LLM的程序合成中替代手写的领域模型。我们将四种动作模型学习方法所得到的模型，与LLM根据相同的完全可观测轨迹撰写的模型，以及仅使用轨迹（不提供领域模型）的LLM进行比较。我们在七个基准领域上进行实验报告，并使用匿名化的名称以去除模型熟悉这些领域的线索。我们测量覆盖率，即在限定时间内解决的测试问题的比例。

    arXiv:2612.28069v1 Announce Type: new  Abstract: In generalized planning, one program generates plans for many instances in a domain. Prior work shows that large language models (LLMs) can synthesize such programs from a few training problems and a hand-written PDDL domain model. The model describes the actions to the LLM, and a validator checks candidate plans against it. Writing such a model requires expert knowledge of the dynamics, but solutions to training problems may be recorded as trajectories with the state after each action. We ask whether a model learned from these trajectories can replace the hand-written domain model during LLM-based program synthesis. We compare models from four action model learning methods with LLM-written models from the same fully observed trajectories and with the LLM using the trajectories alone. We report on seven benchmark domains with anonymized names to remove familiar cues. We measure coverage, the fraction of test problems solved within a time
    
[^220]: EduAgent：一个面向初学者的Python教学可视化反馈智能体

    EduAgent: A Visual Feedback Agent for Teaching Python to Novices

    [https://arxiv.org/abs/2612.28067](https://arxiv.org/abs/2612.28067)

    EduAgent是一个面向Python初学者的可视化反馈教育智能体，通过引导式辅导、结构化知识支撑和可视化学习反馈，在提供可扩展支持的同时保留学习者的自主性。

    

    我们实现了EduAgent，这是一个面向初学者教授Python并支持其自主学习的教育智能体，并开展了一项试点研究，以探索学习者的交互体验并确定当前原型所需的改进。教授700多名学生的大型编程课程极具挑战性，因为教学人员无法立即回答每个问题。AI智能体可以提供可扩展的按需支持，但通用工具可能过于轻易地给出答案，从而限制了主动推理和问题解决能力。这促使教育智能体在扩大支持规模的同时，保持学习者的自主性并提供基于教学法原理的指导。我们首先对40名参与者进行了形成性研究，以了解学生如何在编程中使用AI以及他们对教育智能体的期望，从中确定了引导式辅导、结构化知识支撑和可视化学习反馈这三方面需求。随后我们开发了（摘要在此处截断）

    arXiv:2612.28067v1 Announce Type: cross  Abstract: We implemented EduAgent, an educational agent that teaches Python to beginners and supports their self-directed learning, and conducted a pilot study to explore learners' interaction experiences and identify improvements needed for the current prototype. Teaching large-scale programming courses with 700+ students is challenging, as teaching staff cannot answer every question immediately. AI agents can provide scalable, on-demand support, but general-purpose tools may give answers too readily, limiting active reasoning and problem-solving. This motivates educational agents to scale support while preserving learner autonomy and providing pedagogically grounded guidance. We first conducted a formative study with 40 participants to understand how students use AI for programming and what they expect from an educational agent, identifying needs for guided tutoring, structured knowledge grounding, and visual learning feedback. We then develop
    
[^221]: 比完美匹配更好？Soft-DTW散度何时会奖励失真

    Better Than a Perfect Match? When Soft-DTW Divergences Reward Distortion

    [https://arxiv.org/abs/2612.28056](https://arxiv.org/abs/2612.28056)

    论文证明Soft-DTW散度在标准平方欧氏代价下可能奖励失真的预测而非精确匹配，且不存在温度无关的光滑代价能保证普通散度在所有温度下的非负性，但温度匹配的对数修正可以恢复这一保证。

    

    Soft-DTW散度被提出用于容忍时间上的错位，同时确保精确匹配能够获得最低损失。然而，本文证明在标准平方欧氏代价下，普通散度与尖锐散度反而可能奖励失真的预测。利用仅含十个时间点的简单严格递增信号，我们展示了两种不同的失效情形：精确匹配可能是一个严格局部极小值，却被另一个信号所超越；或者它可能是一个鞍点，此时任意微小的失真都会降低两种损失。我们进一步将这些构造推广到更长的序列。在有限、对称、相等时为零的非负基础代价中，我们证明实数轴上不存在任何与温度无关的非零光滑代价能够在所有温度下保证普通散度的非负性，而与温度相匹配的对数修正则可以恢复这一保证。对于尖锐散度，即使在……（摘要原文在此处被截断）

    arXiv:2612.28056v1 Announce Type: new  Abstract: Soft-DTW divergences were introduced to tolerate temporal misalignment while ensuring that exact matches receive the lowest loss. Here, we show that both the ordinary and sharp divergences can instead reward distorted predictions under the standard squared Euclidean cost. Using simple, strictly increasing signals with only ten time points each, we demonstrate two distinct failures: an exact match can be a strict local minimum yet be outperformed by a different signal, or it can be a saddle point where arbitrarily small distortions reduce both losses. We further generalize these constructions to longer sequences. Among finite, symmetric, nonnegative ground costs vanishing at equality, we show that no nonzero temperature-independent smooth cost on the real line guarantees ordinary divergence nonnegativity across all temperatures, whereas a temperature-matched logarithmic correction restores this guarantee. For the sharp divergence, even at
    
[^222]: Ageval：用于评估长时运行智能体的可组合且持久的框架

    Ageval: Composable and Durable Framework for Evaluating Long-Running Agents

    [https://arxiv.org/abs/2612.28044](https://arxiv.org/abs/2612.28044)

    ageval 提出了一个可组合且持久的评估框架，通过可编程任务脚本与声明式插件插槽解耦任务逻辑、测试框架、执行环境和模型配置，并同步持久化交互历史与环境状态，从而可靠地评估运行时间长达数小时的长时智能体。

    

    随着单任务智能体的运行时间延长至数小时，评估框架必须在固定任务和评分标准下支持跨模型、测试框架（harness）和环境的比较，同时持久化执行状态以应对中断并实现流程复用。然而，现有框架通常将交互控制流耦合到特定的测试框架或执行后端，且仅保留任务级结果，缺乏交互历史与环境状态的同步持久化。我们提出了 ageval，一个用于评估长时运行智能体的可组合且持久的框架。针对控制流与执行后端之间的耦合问题，ageval 通过可编程任务脚本和声明式插件插槽，将任务逻辑、测试框架、执行环境和模型配置相互分离，在执行前验证组件契约并锁定配置，并在解题过程中隔离参考资料。针对缺乏同步持久化的问题……

    arXiv:2612.28044v1 Announce Type: new  Abstract: As single-task agent runtimes stretch over hours, evaluation frameworks must support comparisons across models, harnesses, and environments under fixed tasks and grading criteria while persisting execution state to handle interruptions and enable process reuse. However, existing frameworks often couple interaction control flow to a specific harness or execution backend and retain only task-level outcomes, lacking synchronized persistence of interaction history and environment state. We propose ageval, a composable and durable framework for evaluating long-running agents. For the coupling between control flow and execution backends, ageval separates task logic, harnesses, execution environments, and model configurations via programmable task scripts and declarative plugin slots, validates component contracts and locks configurations before execution, and isolates reference materials during solving. For the lack of synchronized persistence
    
[^223]: 测量并利用输入特定的注意力头重要性以微调医学视觉问答中的大型视觉-语言模型

    Measuring and Leveraging Input-Specific Attention Head Importance for Fine-Tuning Large Vision-Language Models in Medical Visual Question Answering

    [https://arxiv.org/abs/2612.28042](https://arxiv.org/abs/2612.28042)

    提出头重要性分数（HIS）以量化每个注意力头对答案生成的输入特定重要性，并通过轻量级头门控路由器在微调医学视觉-语言模型时按输入动态放大或抑制各注意力头，从而提升医学视觉问答性能。

    

    将医学大型视觉-语言模型适应于视觉问答任务具有挑战性，因为每个输入所需的医学知识会因成像模态、器官和问题类型的不同而各异。近期研究表明，仅对少数注意力头进行干预即可引导模型朝期望方向生成答案，且对答案生成重要的注意力头因输入不同而变化。然而，如何在微调过程中针对每个输入识别并利用这些注意力头仍未被探索。为填补这一空白，我们提出了头重要性分数，直接量化每个注意力头对答案生成的输入特定重要性，并在此基础上构建了一个微调框架。该框架训练一个轻量级的头门控路由器，从隐藏状态预测头的重要性，并使用HIS作为训练信号。训练后的路由器会放大或抑制每个头的输出，使得对答案生成重要的头得以被恰当地强化利用。

    arXiv:2612.28042v1 Announce Type: cross  Abstract: Adapting Medical Large Vision-Language Models (Med-LVLMs) to visual question answering (VQA) is challenging, as each input requires different medical knowledge depending on the imaging modality, organ, and question type. Recent studies show that intervening on only a few attention heads can steer the model's answers in a desired direction, and that the heads important for answer generation vary across inputs. However, identifying and utilizing such heads for each input during fine-tuning remains unexplored. To address this gap, we propose the Head Importance Score (HIS), which directly quantifies each head's input-specific importance for answer generation, and build a fine-tuning framework upon it. The framework trains a lightweight Head Gate Router that predicts head importance from hidden states, using HIS as the training signal. The trained router amplifies or suppresses the output of each head so that the heads important for answer
    
[^224]: 先标记，后清扫：LLM智能体中前缀缓存下的上下文编辑调度

    Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents

    [https://arxiv.org/abs/2612.28038](https://arxiv.org/abs/2612.28038)

    该论文提出LazySweep算法，将LLM智能体上下文中失效内容的清理建模为价格动态变化的租买问题，通过在累计缓存租金达到当前重新计算价格时执行清扫，实现了接近事后最优调度的成本节省。

    

    LLM智能体在每次调用时都需要处理其完整上下文，而前缀缓存使这一过程变得经济可行：位于未变化前缀之后的token成本仅为重新计算token的1/10到1/50。智能体框架通常仍用占位符替换旧的工具结果，但每一次编辑都会迫使其后的上下文被重新计算。编辑频率往往是一个手动设置的常数，而现有证据相互矛盾：一项研究中掩码技术使编码智能体的成本减半，但在其他研究中却使其上升。目前尚无任何时间规则在真实会话上与事后最优调度进行过比较。像CADOC那样将标记（识别哪些内容已失效）与清扫（决定何时移除它们）分离，使清扫成为一个价格不断变化的租买问题。一个失效的token在每次调用时都会产生缓存读取租金，而一次清扫则需支付重新计算其所保留全部内容的费用。我们计算了事后精确的最优调度，并提出了LazySweep，当已支付的租金达到当前价格时即执行一次清扫。对于完全清扫，其成本为$2(1……

    arXiv:2612.28038v1 Announce Type: cross  Abstract: LLM agents process their full context on each call, and prefix caching makes this affordable: a token behind an unchanged prefix costs 10-50x less than a recomputed one. Agent harnesses still replace old tool results with stubs, but every edit forces the context after it to be recomputed. How often to edit is a hand-set constant, and the evidence conflicts: masking halves a coding agent's cost in one study and raises it in others. No timing rule has yet been compared with the optimal schedule in hindsight on real sessions. Separating marking (what is dead) from sweeping (deciding when to remove them), as CADOC does, makes sweeping a rent-or-buy problem with a changing price. A dead token incurs a cache-read rent at every call, and a sweep pays to recompute everything it retains. We compute the exact optimal schedule in hindsight and propose LazySweep, which sweeps once the rent paid reaches the current price. For full sweeps it is $2(1
    
[^225]: 小语言模型能在“工作中学到多少？衡量笔记、检索与LoRA在工具使用中的学习潜力

    How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use

    [https://arxiv.org/abs/2612.28037](https://arxiv.org/abs/2612.28037)

    该研究构建了一个评估协议，测量六个小参数量语言模型在完美反馈下通过自写笔记、检索示例和LoRA微调三种方式学习工具使用任务的最大潜力，发现微调能教会原本无法解决多轮任务的模型，而笔记和检索示例对其无效。

    

    小型端侧语言模型会遇到不熟悉的工具，而且往往无法将数据发送出去进行再训练，因此它们必须“在工作中学习”。这类学习此前主要在大模型中被研究，且通常每次只研究一种方法。我们构建了一个评估协议，测量了六个小模型（标称参数量0.8B–1.7B）的学习潜力：即在反馈完全完美的情况下，每个模型最多能获得多少提升。每个模型练习1,200个多轮工具使用任务，这些任务基于Berkeley函数调用排行榜（BFCL）的工具构建，但并非其原有问题，模型通过自写笔记、检索示例或微调（LoRA）进行学习，同时一个完美的评判者要么展示答案，要么只告知是否成功。我们在未见过的任务和BFCL上使用配对测试进行检验，并发布了任务、代码和结果。首先，学习效果取决于模型是否已经能够解决多轮任务：三个原本无法解决的模型从笔记或检索示例中几乎学不到任何东西，但微调教会了它们；在其余模型中，LF（摘要在此处截断）

    arXiv:2612.28037v1 Announce Type: cross  Abstract: Small on-device language models meet unfamiliar tools and often cannot send data away for retraining, so they would have to learn on the job. Such learning has mostly been studied in large models, one method at a time. We build an evaluation protocol and measure the learning potential of six small models (0.8B-1.7B nominal parameters): the most each gains when feedback is perfect. Each practises 1,200 multi-turn tool-use tasks built on the Berkeley Function Calling Leaderboard's (BFCL) tools but not its questions, learning by self-written notes, retrieved examples or fine-tuning (LoRA), while a perfect judge shows the answer or says only whether it succeeded. We test on unseen tasks and BFCL with paired tests, and release tasks, code and results. First, learning depends on whether a model can already solve a multi-turn task: three that could not learned almost nothing from notes or examples, but fine-tuning taught them; of the rest, LF
    
[^226]: 随我所动而视，随我所视而动：基于人体运动的世界建模

    See as I Move, Move as I See: World Modeling with Human Motion

    [https://arxiv.org/abs/2612.28024](https://arxiv.org/abs/2612.28024)

    SeeMo提出了一种人体运动世界模型，通过双向条件机制（Visuomotor Bridges）连接冻结的预训练视频与运动生成器，无需联合重训练即统一实现了运动驱动的未来视频生成和第一人称视频的3D运动重建。

    

    人体运动与第一人称视觉本质上是相互耦合的，这使得人类能够根据自身的运动方式预测所见内容，并根据所见内容推断自身的运动方式。然而，现有方法大多将这两个方向分开建模，忽视了二者之间的相互依赖关系。在本文中，我们提出了SeeMo，一个统一了运动条件下的未来视频生成（随我所动而视）和从第一人称视频进行3D运动重建（随我所视而动）的人体运动世界模型。我们的关键洞察是：这些互补能力无需对生成器进行联合重新训练，仅需学习独立预训练的视频生成器与运动生成器之间的交互方式即可涌现。为此，我们提出了视觉运动桥接，这是一种双向条件机制，通过联合注意力将冻结的生成器连接起来，使任一模态既可以作为条件也可以作为生成目标，同时相互交换信息。此外，VMB利用……（摘要原文在此处截断）

    arXiv:2612.28024v1 Announce Type: cross  Abstract: Human motion and egocentric vision are inherently coupled, allowing humans to anticipate what they see from how they move, and infer how they move from what they see. Yet existing approaches largely model these two directions separately, overlooking their reciprocal dependencies. In this paper, we introduce SeeMo, a human motion world model that unifies motion-conditioned future video generation (See as I Move) and 3D motion reconstruction from egocentric video (Move as I See). Our key insight is that these complementary capabilities can emerge by learning only how independently pretrained video and motion generators interact, without jointly retraining them. To this end, we propose Visuomotor Bridges (VMBs), a bidirectional conditioning mechanism that connects frozen generators through joint attention, allowing either modality to serve as a condition or generation target while mutually exchanging information. Furthermore, VMB exploits
    
[^227]: ODFuse：观测依赖引导的步骤融合实现高效工具使用智能体

    ODFuse: Observation-Dependency-Guided Step Fusion for Efficient Tool-Use Agents

    [https://arxiv.org/abs/2612.28010](https://arxiv.org/abs/2612.28010)

    ODFuse通过根据观测依赖性引导步骤融合，仅用提示词扩展CodeAct智能体即可减少27-78%的执行步骤并将每任务成本降低高达50%，且准确率损失有限。

    

    多步骤工具使用LLM智能体必须在任何具有观测依赖性的操作之前结束当前步骤：它无法确定如何使用某个中间结果，直到观察到该结果为止。现有的智能体（如原始CodeAct）只是隐式地满足这一依赖性：它们在每个短代码块后停止，并在每次停止时付出新一轮模型推理的代价。不加区分地融合步骤虽然能消除这些停止，但智能体将基于其尚未看到的证据采取行动。我们提出了ODFuse，这是CodeAct智能体的一个仅通过提示词实现的扩展，它根据观测依赖性构建每个执行步骤：它融合观测已确定的操作，并将未确定的操作推迟到所需证据被观测到之后。在两个流行的工具使用基准（AppWorld和MCP-Universe）上使用四个骨干模型，ODFuse比原始CodeAct少用27-78%的步骤，在大多数设置中将每任务成本降低高达50%，同时准确率损失有限。

    arXiv:2612.28010v1 Announce Type: cross  Abstract: A multi-step tool-use LLM agent must end a step before any operation with an observation dependency: it cannot determine how it uses an intermediate result until it observes that result. Existing agents such as vanilla CodeAct satisfy this dependency only implicitly: they stop after every short block of code and pay for a new round of model reasoning at every stop. Fusing regardless removes those stops, but the agent then acts on evidence it has not seen. We introduce ODFuse, a prompt-only extension of CodeAct agents that constructs each execution step according to observation dependency: it fuses observation-resolved operations and defers unresolved ones until their required evidence has been observed. On two popular tool-use benchmarks (AppWorld and MCP-Universe) with four backbones, ODFuse takes 27-78% fewer steps than vanilla CodeAct, which cuts per-task cost by up to 50% in most settings at a limited loss of accuracy. It also comm
    
[^228]: 超越分页的智能体并发：面向 Claude Code 会话集群的生命周期级内存管理

    Agent Concurrency Beyond Paging: Lifecycle-Level Memory Management for Fleets of Claude Code Sessions

    [https://arxiv.org/abs/2612.27996](https://arxiv.org/abs/2612.27996)

    该论文提出在智能体生命周期层（而非内核分页）管理 Claude Code 会话集群的内存：利用转录记录保存会话状态实现秒级关闭与恢复，并根据进程是在等待人类消息还是在执行后台任务来选择退出、冻结或休眠，从而将长期闲置会话的内存占用从数百 MiB 降至接近于零。

    

    开发者通过多个终端同时驱动像 Claude Code 这样的编码智能体时，往往拥有数十个长期存活的会话，每个会话都是一个很少处于繁忙状态的 JavaScript 运行时进程。我们报告了一个已部署的设计，它在智能体生命周期层管理这些会话的内存，而不是主要依赖内核分页：会话的状态保存在转录记录中，因此会话可以被关闭并在数秒内恢复；而操作系统所缺少的，是判断会话主进程是因等待人类消息而停驻（此时可以退出）还是因自身后台任务而等待（此时只有该进程可以被冻结）的信号。在 12 个开发者环境中，与策略无关地，人类消息之间的中位间隔为 13 分钟，会话在其挂钟时间中仅有 4.7% 处于繁忙状态。在 15 天内，一个按分钟采样的 cgroup 采样器展示了会话在各阶段占用的内存：使用 CPU 时中位占用为 351 MiB，空闲时为 281 MiB，空闲压缩后为 222 MiB，冻结并换出后为 32 MiB，而休眠后则为零。

    arXiv:2612.27996v1 Announce Type: new  Abstract: A developer driving a coding agent such as Claude Code from many terminals has dozens of long-lived sessions, each a JavaScript-runtime process that is rarely busy. We report a deployed design that manages their memory at the agent lifecycle layer, not primarily by kernel paging: a session's state lives in a transcript, so it can be shut down and resumed in seconds, and what the OS lacks is the signal that its main process is parked until a human message (then it can exit) or the end of its own background task (then only that process can be frozen). In 12 developer environments, independent of policy, the median gap between human messages is 13 minutes and sessions are busy for 4.7% of their wall-clock time. Over 15 days a per-minute cgroup sampler shows what a session holds at each stage: a median 351 MiB while using CPU, 281 MiB idle, 222 MiB after idle compression, 32 MiB frozen and paged out, and nothing once hibernated. By our estim
    
[^229]: 基于质量预测KV缓存压缩的资源争用感知端侧LLM推理

    Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression

    [https://arxiv.org/abs/2612.27983](https://arxiv.org/abs/2612.27983)

    提出了一个资源争用感知的端侧LLM推理运行时框架，通过质量成本函数（QCF）动态预测生成质量并自适应选择KV缓存压缩策略，从而在与游戏等应用共享设备资源时平衡性能与输出质量。

    

    智能手机、笔记本电脑和嵌入式GPU在运行LLM推理的同时，还需要运行游戏、摄像头和计算机视觉流水线等其他应用，这些应用都会争抢计算、内存和散热资源。在Galaxy S25上运行Qwen2.5-1.5B并同时运行一款商业3D游戏时，游戏帧率会从90 FPS骤降至最低28 FPS，而LLM解码延迟增加3.5倍。在严重的内存压力下，操作系统往往会终止其中一个进程。现有的LLM推理引擎（如llama.cpp）依赖固定策略，无法感知同时运行的其他程序。为应对这一挑战，我们提出了一个通用的运行时框架，可动态调整LLM的GPU和KV缓存使用量以缓解这种资源争用。为防止依赖上下文的质量下降，我们的框架使用质量成本函数（QCF）动态选择压缩策略，该函数可预测运行时所能保留的生成质量。该框架还进一步采用QCF门控机制来拒绝压缩（摘要在此处截断）

    arXiv:2612.27983v1 Announce Type: new  Abstract: Smartphones, laptops, and embedded GPUs run LLM inference alongside other applications, including games, cameras, and computer vision pipelines, all of which compete for compute, memory, and thermal headroom. On a Galaxy S25 running Qwen2.5-1.5B with a commercial 3D game, the game's frame rate drops from 90 FPS to as low as 28 FPS, while LLM decode latency increases by 3.5x. Under severe memory pressure, the OS often terminates one of the processes. Existing LLM inference engines (e.g., llama.cpp) rely on fixed policies and are unaware of co-runners. To address this challenge, we present a general-purpose runtime framework that dynamically adjusts the LLM's GPU and KV cache usage to mitigate this contention. To prevent context-dependent quality degradation, our framework dynamically selects a compression policy using a Quality Cost Function (QCF) that predicts the quality retained at runtime. It further employs QCF gating to refuse compr
    
[^230]: 通过引导式探索将障碍锻造为推理

    Forging Obstacles into Reasoning via Guided Exploration

    [https://arxiv.org/abs/2612.27975](https://arxiv.org/abs/2612.27975)

    该论文提出FORGE，一种自引导强化学习范式，让策略将自身失败尝试中的僵局转化为中间子问题并据此重试原题，从而在全错组上恢复GRPO丢失的学习信号。

    

    组相对策略优化（GRPO）在所有尝试全部错误的组上会失去学习信号，因为每次尝试都获得相同的奖励。然而，在我们审计的失败前缀中，有89.1%包含了足够的数学进展，足以识别出一个具体的中间子问题。基于这一发现，我们提出了FORGE（Forging Obstacles into Reasoning via Guided Exploration，通过引导式探索将障碍锻造为推理），这是一种自引导的强化学习范式，其中单个策略利用自身失败的尝试，在全错问题上恢复学习信号。该策略在无法获取参考解答或目标答案的情况下，将失败尝试中的僵局转化为中间问题，然后利用这些问题重新尝试求解原始问题。由于多次尝试可能指向同一个子问题，在为求解器训练选择组时，语义选择机制会优先考虑彼此不同的子问题，而非重复的表述。当对照原始问题进行验证时……

    arXiv:2612.27975v1 Announce Type: new  Abstract: Group Relative Policy Optimization (GRPO) loses its learning signal on all-incorrect groups be- cause every attempt receives the same reward. Yet 89.1% of the failed prefixes we audited contain enough mathematical progress to identify a concrete intermediate subproblem. Building on this finding, we propose FORGE (Forging Obstacles into Reasoning via Guided Exploration), a self-guided reinforcement learning paradigm in which a single policy uses its own failed attempts to recover a learning signal on all-incorrect problems. The policy turns the impasses in its failed attempts into intermediate questions without access to reference solutions or target answers, then uses those questions to reattempt the original problem. Because several attempts can point to the same sub- problem, semantic selection gives distinct subproblems priority over repeated formulations when choosing groups for solver training. When verification against the original
    
[^231]: 针对分割学习的无数据后门攻击

    Data-Free Backdoor Attack against Split Learning

    [https://arxiv.org/abs/2612.27974](https://arxiv.org/abs/2612.27974)

    提出了BLADE——一种针对分割学习的无数据服务器端后门攻击方法，通过黑盒查询客户端模型并分析返回的切分特征来估计输入空间触发器的潜在效应，摆脱了现有攻击对辅助数据分布假设的依赖。

    

    分割学习通过将神经网络分割部署，由持有私有数据的客户端和计算能力强大的服务器协同训练，从而实现隐私保护的协作学习。然而，这种架构也引入了服务器端的后门威胁。现有攻击通常依赖辅助数据，并假设其分布与客户端私有数据相似。这一假设往往不切实际，因为恶意服务器可能对私有数据分布缺乏先验知识，而域不匹配会显著降低攻击效果。为解决这一局限，我们提出了用于无数据后门利用的黑盒潜在偏移分析，这是一种针对分割学习的无数据服务器端后门攻击。BLADE 将训练好的客户端模型作为黑盒编码器进行查询，并通过分析返回的切分特征来估计输入空间触发器所引起的潜在效应，进而将该效应蒸馏为……（摘要在此处被截断）

    arXiv:2612.27974v1 Announce Type: cross  Abstract: Split learning enables privacy-preserving collaborative training by partitioning a neural network between clients holding private data and a computationally powerful server. However, this architecture also introduces server-side backdoor threats. Existing attacks typically rely on auxiliary data assumed to follow a distribution similar to that of the clients' private data. This assumption is often impractical, as a malicious server may have no prior knowledge of the private distribution, while domain mismatch can substantially degrade attack effectiveness. To address this limitation, we propose Black-Box Latent-Shift Analysis for Data-Free Backdoor Exploitation (BLADE), a data-free server-side backdoor attack against split learning. BLADE queries the trained client model as a black-box encoder and analyzes the returned smashed features to estimate the latent effect induced by an input-space trigger. It then distills this effect into a 
    
[^232]: FoodBody：探索个性化AI智能体在日常饮食决策中对人类多维自我预测的支持

    FoodBody: Exploring Multidimensional Human Self-Prediction with Personalized AI Agents in Everyday Eating Decisions

    [https://arxiv.org/abs/2612.27967](https://arxiv.org/abs/2612.27967)

    该论文提出FoodBody移动应用，通过个性化AI智能体支持“预测-体验-反思”的循环实践，首次将人类自我预测作为个性化AI的明确设计目标，并证实这一方法能显著提升人们对自身饮食选择结果的多维预测准确率。

    

    超越提升AI建模与预测用户的能力，我们能否帮助人们更好地预判自身选择的结果？本研究将人类自我预测作为个性化AI的明确设计与评估目标加以探索。我们提出了FoodBody，这是一款支持反复进行“预测-体验-反思”实践的移动应用，其AI智能体借助个人历史数据，在随后的饮食决策中重现过往经验（回顾式Retrospective）或建议基于预测信息的替代方案（前瞻式Prospective）。在一项为期三周的混合方法实地研究（N = 34；共记录1,011餐）中，参与者被随机分配预测多维的身体结果或决策满意度，并在第二周获得按需的AI支持。结果显示，相对于基线，两种条件下的自我预测准确率在AI支持期间及之后均显著提升；在以决策为焦点的条件下，体验到的决策满意度提升更多；而自我报告的身体-食物选择（摘要在此处截断）

    arXiv:2612.27967v1 Announce Type: cross  Abstract: Beyond improving AI's ability to model and predict users, can we help people better anticipate the outcomes of their own choices? We explore human self-prediction as an explicit design and evaluation target for personalized AI. We present FoodBody, a mobile app supporting repeated prediction-experience-reflection practice, with agents drawing on personal histories to resurface past experiences (Retrospective) or suggest forecast-informed alternatives (Prospective) at subsequent meal decisions. In a three-week mixed-methods field study (N = 34; 1,011 logged meals), participants were randomly assigned to predict either multidimensional Body outcomes or Decision satisfaction, with on-demand AI support during Week 2. Self-prediction accuracy improved significantly within both conditions during and after AI support relative to baseline; experienced decision satisfaction increased more under Decision focus; and self-reported Body-Food Choice
    
[^233]: 谱能量分配赋能时间序列预测中的无源域自适应

    Spectral Energy Allocation Enables Source-Free Domain Adaptation in Time Series Forecasting

    [https://arxiv.org/abs/2612.27960](https://arxiv.org/abs/2612.27960)

    该论文提出谱能量分配（SEA）模式，通过拆分目标输入构建自监督短期预测任务生成高质量伪标签，并解决其局部监督的局限，首次实现了时间序列预测任务中的无源域自适应。

    

    无源域自适应（SFDA）旨在将预训练的源模型适配到无标签的目标域，而无需访问源数据。然而，现有的SFDA研究主要集中在分类任务上，对于时间序列预测（TSF）——一个具有连续输出和复杂时序依赖关系的本质不同的问题——很大程度上尚未被探索。在这项工作中，我们识别了SFDA在TSF中的独特特征和关键挑战：1）预测标签对应于同一底层信号的未来时间段，这使我们能够拆分目标输入并构建自监督学习任务，从而训练一个准确的短期预测模型来提供高质量的伪标签；2）然而，对于长程源模型适配而言，这种监督本质上仍是局部的而非全局的。为了填补这一空白，我们提出了谱能量分配（SEA）模式的概念，该模式定义在短-长……

    arXiv:2612.27960v1 Announce Type: cross  Abstract: Source-free domain adaptation (SFDA) adapts a pre-trained source model to an unlabeled target domain without access to source data. However, existing SFDA studies have predominantly focused on classification tasks, leaving time series forecasting (TSF), a fundamentally different problem with continuous outputs and complex temporal dependencies, largely unexplored. In this work, we identify unique characteristics and key challenges of SFDA in TSF: 1) forecasting labels correspond to future temporal segments of the same underlying signal, enabling us to split target input and construct a self-supervised learning task, thereby training an accurate short-term forecasting model to provide high-quality pseudo-labels; 2) however, such supervision remains inherently local rather than global for long-horizon source model adaptation. To fill this gap, we propose the notion of Spectral Energy Allocation (SEA) pattern, defined over a short-long si
    
[^234]: 评估AI编程代理的流程规则：一个涵盖合规性、迁移性与评判者可靠性的三层框架

    Evaluating Process Rules for AI Coding Agents: A Three-Layer Framework for Compliance, Transfer, and Judge Reliability

    [https://arxiv.org/abs/2612.27948](https://arxiv.org/abs/2612.27948)

    该研究提出评估AI编程代理事后规则的三层框架（合规性、迁移性、评判者可靠性），并发现仅在事故事件任务上检验规则会高估其效果：规则使原始事故任务上的违规降至零，却无法迁移到相似度较低的held-out任务上。

    

    我们在三个层面（合规性、迁移性、评判者可靠性）上评估针对编程代理的事后规则；该框架是在两项预注册研究（OSF 5grnt、bc5fd）之后综合提出的，框架本身并未预注册。四条规则——每条规则源自某个软件项目中记录在案的一次代理失误——共产生十二个任务：对每条规则而言，包含一个事故事件任务以及两个在规则制定之前即被封存的held-out事件。第二项研究在已知第一项研究结果的情况下进行注册，并在一台新机器上重跑了该封存设计。经过筛选后，只有OpenAI代理进入主要比较：将一个事故事件任务与一个相似度较低的held-out任务进行对比。迁移性方面：其事故事件任务上的违规随规则引入而下降（由6次运行中6次违规降至0次；由6次中5次降至0次），但在held-out任务上仍保持为6次中6次。在这一违规度量上，仅在事故事件任务上检验规则可能会夸大其效果（在同一规则与任务对上被观察到两次；单一供应商；未将相似性与难度区分开来……）

    arXiv:2612.27948v1 Announce Type: new  Abstract: We evaluate post-incident rules for coding agents on three layers (compliance, transfer, judge reliability), a framework synthesised after two preregistered studies (OSF 5grnt, bc5fd), not itself preregistered. Four rules, each from a logged agent mistake in one software project, yielded twelve tasks: per rule, the incident task and two held-out incidents sealed before rule-writing. The second study, registered knowing the first's results, reran the sealed design on a new machine. After screening, only the OpenAI agent entered the primary comparison: one incident task against one less similar held-out task. Transfer: its incident-task violations fell with the rule (6 of 6 runs to 0 of 6; 5 of 6 to 0 of 6) but stayed at 6 of 6 on the held-out task. On this violation measure, checking a rule only on the incident task can overstate its effect (observed twice, on the same rule and task pair; one vendor; not separating similarity from difficu
    
[^235]: 决策过程卡片：重新思考强化学习声明的报告方式

    Decision-Process Cards: Rethinking How RL Claims Are Reported

    [https://arxiv.org/abs/2612.27947](https://arxiv.org/abs/2612.27947)

    本文提出“决策过程卡片”（DPC）这一分层报告工具，要求强化学习论文逐条声明记录状态、动作粒度、奖励来源等决策过程要素，以明确每项声明的证据上限和适用范围。

    

    强化学习（RL）被广泛应用于大语言模型（LLM）的后训练、推理与智能体研究中。然而，仅凭奖励提升并不能识别被改进的决策过程。相同的术语可能指代固定数据上的偏好拟合、学习奖励的优化、可验证奖励的强化学习、推理时搜索、工具介导的控制或部署后的策略自适应，而这些情况各自支持不同的科学结论。我们认为，将强化学习应用于大语言模型的论文应附上决策过程卡片（Decision-Process Cards, DPC），即附加到每项声明上的分层报告。该卡片记录状态或信念、动作粒度、奖励与成本来源、支持性假设、价值或不确定性对象、模型接口以及自适应表面。DPC 是一种界定声明上限的工具，而非要求每篇论文都解决所有强化学习挑战。仅基于补全的偏好论文所需的证据，与 RLVR 系统、使用工具的智能体或部署的自适应智能体所需证据并不相同。

    arXiv:2612.27947v1 Announce Type: new  Abstract: Reinforcement learning (RL) is widely used in large language model (LLM) post- training, reasoning, and agent research. Yet reward gains alone do not identify the decision process being improved. The same terms can refer to fixed-data preference fitting, learned-reward optimization, verifiable-reward RL, inference-time search, tool-mediated control, or deployed policy adaptation, each supporting different scientific conclusions. We argue that papers applying RL to LLMs should include Decision-Process Cards (DPC), a tiered report attached to each claim. It records the state or belief, action granularity, reward and cost source, support assumptions, value or uncertainty object, model interface, and adaptation surface. The DPC is a claim-ceiling device, not a requirement that every paper address every RL challenge. Completion-only preference papers require different evidence than RLVR systems, tool-using agents, or deployed adaptive agents.
    
[^236]: ATHENA：面向具身导航智能体的任务无关框架

    ATHENA: A Task-agnostic Harness for Embodied Navigation Agents

    [https://arxiv.org/abs/2612.27944](https://arxiv.org/abs/2612.27944)

    ATHENA是一个任务无关的极简具身导航框架，仅通过感知和移动两类工具，使VLM无需额外训练即可在四个任务族的六个基准上超越现有智能体框架，并成功部署于Unitree G1机器人进行真实世界多房间探索。

    

    前沿的视觉语言模型（VLM）在机器人决策方面的能力日益增强，为指令跟随、物体搜索和定位照片所示地点等任务中的智能体导航提供了有前景的基础。然而，现有的智能体框架通常依赖于固定的工作流程或任务特定的模块。我们提出了ATHENA，这是一个极简的任务无关框架，仅通过感知和移动两类工具为VLM赋能，无需任何任务特定设计。智能体自行决定何时进行感知、何时使用工具移动、以及何时直接执行原始动作。在无需额外训练的情况下，ATHENA在四个任务族的六个基准测试上超越了具备真实移动能力的现有智能体框架，且适用于不同能力的VLM，在使用GPT-6-Astra时在R2R-CE上达到86.0%的成功率（SR）。我们进一步将ATHENA部署在Unitree G1机器人上进行真实世界的多房间探索。我们的分析表明，仅评估配置本身就能使成功率产生显著变化。

    arXiv:2612.27944v1 Announce Type: new  Abstract: Frontier VLMs are increasingly capable of decision making for robotics, offering a promising foundation for agentic navigation across tasks such as instruction following, object search, and locating a place shown in a photo. However, prior agentic harnesses often rely on fixed workflows or task-specific modules. We present ATHENA, a minimal task-agnostic harness that equips VLMs with only two types of tools, perception and movement, without task-specific design. The agent decides when to perceive, when to move with tools, and when to act directly with primitive actions. Without extra training, ATHENA outperforms prior agentic harnesses with real movement on six benchmarks across four task families with VLMs of varying capability, reaching 86.0% SR on R2R-CE with GPT-6-Astra. We further deploy ATHENA on a Unitree G1 for real-world multi-room exploration. Our analysis reveals that evaluation configurations alone can shift success rates by 
    
[^237]: 基于嵌入的文本评估中的表示正则化与人类对齐

    Representation Regularization and Human Alignment in Embedding-Based Text Evaluation

    [https://arxiv.org/abs/2612.27932](https://arxiv.org/abs/2612.27932)

    本研究在BERTScore基础上通过稀疏性、嵌入幅度和注意力统计等正则化策略修改BERT编码器训练，发现表示正则化与人类判断对齐的关系依赖于具体任务，其中面向稀疏性的正则化方法在评估中表现始终较强。

    

    基于嵌入的文本评估指标依赖上下文表示来衡量语义相似性，然而表示正则化对其与人类判断对齐程度的影响仍缺乏充分理解。本研究探讨了通过不同的正则化策略修改BERT编码器训练，是否能够提升与人类对齐的摘要评估效果。在BERTScore的基础上，我们引入针对嵌入稀疏性、嵌入幅度和注意力统计的正则化项，并使用由此得到的表示来计算评估分数。我们在两个文本生成任务上评估所得模型：摘要生成和故事生成，考察其与人类判断在相关性、连贯性和整体质量方面的相关性。结果揭示了表示正则化与人类对齐之间依赖任务的关系。面向稀疏性的方法取得了一致较强的相关性（原文摘要在此处截断）。

    arXiv:2612.27932v1 Announce Type: cross  Abstract: Embedding-based text evaluation metrics rely on contextual representations to assess semantic similarity, yet the influence of representation regularization on their alignment with human judgments remains insufficiently understood. This study investigates whether modifying BERT encoder training through different regularization strategies can improve human-aligned summary evaluation. Building on BERTScore, we incorporate regularization terms targeting embedding sparsity, embedding magnitude, and attention statistics, and use the resulting representations to compute evaluation scores. We evaluate the resulting models on two text-generation tasks: summarization and story generation, examining correlations with human judgments across relevance, coherence, and overall quality. The results reveal a task-dependent relationship between representation regularization and human alignment. Sparsity-oriented methods achieve consistently strong corr
    
[^238]: 智能却缺乏锚定：重新思考AI驱动材料发现的数据与基准

    Intelligent but Unanchored: Rethinking Data and Benchmarks for AI-Driven Materials Discovery

    [https://arxiv.org/abs/2612.27911](https://arxiv.org/abs/2612.27911)

    本文通过系统综述130个材料AI数据集与基准，发现任务智能性与实验导向性几乎完全不相关（r=0.055），揭示当前材料AI领域“智能但缺乏锚定”的现状——基准排名高并不等于新材料的真实发现，因为数据普遍缺失工艺条件、失败尝试、不确定性与实验验证等关键证据。

    

    人工智能现在已经能够设计晶体、规划合成路线并进行机器人实验。然而，研究进展仍然以准确率和排行榜排名来评判，这些指标并不能表明是否真正发现了新材料。AI能够学习和证明什么，取决于其数据中包含的证据。本文综述了130个数据集和基准，按任务类型、工作流阶段和数据类型对其进行分类，并为每个数据集/基准评定了任务智能性与实验导向性两个维度的分数，发现两者几乎完全不相关（r = 0.055）。材料AI已经变得“智能但缺乏锚定”：最先进的任务由计算代理指标来评判，而丰富的实验记录却很少被用于决策支持。基准发展迅速，但几乎没有一个基准将其排名靠前的候选材料送入实验室进行验证。因此，更高的排名尚不能证明发现了新材料。此外，大多数数据还遗漏了工艺条件、失败尝试、不确定性以及相互匹配的预测与测量结果……

    arXiv:2612.27911v1 Announce Type: new  Abstract: Artificial intelligence (AI) can now design crystals, plan syntheses, and run robotic experiments. Yet progress is still judged by accuracy and leaderboard rank, which do not show whether a new material has been discovered. What AI can learn and prove depends on the evidence its data contain. We review 130 datasets and benchmarks, classify them by task type, workflow stage, and data type, and score each for task intelligence and experimental orientation, finding the two almost unrelated ($r = 0.055$). Materials AI has become intelligent but unanchored: the most advanced tasks are judged by computational proxies, while rich experimental records are rarely used for decisions. Benchmarks have grown fast, but almost none sends its top-ranked candidates to the laboratory. A higher rank is therefore not yet proof of discovery. Most data also omit process conditions, failed attempts, uncertainty, and matched predictions and measurements, so the
    
[^239]: NebulaGuard：面向移动GUI智能体的统一内容安全与动作风险防护栏

    NebulaGuard: A Unified Content-Safety and Action-Risk Guardrail for Mobile GUI Agents

    [https://arxiv.org/abs/2612.27884](https://arxiv.org/abs/2612.27884)

    NebulaGuard提出了首个面向移动GUI智能体的统一防护栏，通过执行前意图检查、步骤级“动作风险+内容安全”双重判定与三级分级处置闭环，并借助自动数据飞轮和多智能体红队持续生成约3万条风险轨迹来保障智能体安全。

    

    移动图形用户界面（GUI）智能体现在可以直接操作手机界面来完成授权、支付和发布内容等操作，其所引入的内容安全与动作风险相互耦合，已超出会话级防护栏的设计范围。现有工作聚焦于通用智能体的内容安全，仅考虑当前步骤，且缺乏来自真实流程的实施证据。我们提出NebulaGuard，一个面向GUI智能体的统一防护栏：它在执行前检查用户意图，在执行过程中对动作风险和内容安全进行步骤级双重判定，并通过即时内容拦截与对风险动作的三级分级处置形成闭环。NebulaGuard的特点包括：(i) 一个覆盖九类动作风险和十类内容安全的双重保护标签体系；(ii) 一个自动数据飞轮与多智能体红队，可持续产出约3万条风险轨迹，并结合组奖励解耦……（原文摘要在此处被截断，内容不完整）

    arXiv:2612.27884v1 Announce Type: new  Abstract: Mobile graphical user interface (GUI) agents can now directly operate phone interfaces to authorize, pay, and publish content, and the coupled content-safety and action risks they intro?duce exceed the design envelope of session-level guardrails. Existing work focuses on content safety for general agents, considers only the current step, and lacks implementation evidence from real pipelines. We present NebulaGuard, a unified guardrail for GUI agents that checks user intent before execution, performs step-level dual judgment of action risk and content safety during execution, and closes the loop with immediate content blocking and three-level graded handling of risky actions. NebulaGuard features (i) a dual-protection label system covering nine action-risk categories and ten content-safety categories; (ii) an automated data flywheel and multi-agent red team that continuously produce about 30k risk trajectories, with Group reward-Decoupled
    
[^240]: AutoGGO：基于大语言模型驱动的终身多智能体路径规划引导图自动发现

    AutoGGO: LLM-Driven Auto Discovery of Guidance Graph for Lifelong Multi-Agent Path Finding

    [https://arxiv.org/abs/2612.27881](https://arxiv.org/abs/2612.27881)

    本文提出AutoGGO框架，利用大语言模型自动发现终身多智能体路径规划中的引导图，克服了传统进化算法在高维优化中的性能瓶颈和结果缺乏可解释性的问题。

    

    多智能体路径规划（MAPF）旨在为智能体寻找从起点到目标点的无碰撞路径。终身多智能体路径规划（LMAPF）在智能体到达当前目标后会持续为其分配新目标。已有研究表明，优化“引导图”可以缓解拥堵并提高吞吐量（以每时间步到达的目标数衡量）。引导图是一种有向加权图，编码双向移动和等待动作，边权重表示动作成本。现有的引导图优化（GGO）方法使用进化算法（EA），将多机器人系统视为黑箱，通过随机变异优化边权重以最大化吞吐量。然而，进化算法在高维空间中表现不佳，且优化后的图缺乏可解释性。我们研究使用大语言模型（LLM）自动生成引导图，并提出三个问题：（1）LLM能否理解GGO并发现超越现有方法的新型GGO方法……

    arXiv:2612.27881v1 Announce Type: cross  Abstract: Multi-Agent Path Finding (MAPF) seeks collision-free paths from agents' starts to their goals. Lifelong MAPF (LMAPF) continuously assigns agents new goals upon reaching their current ones. Prior work shows that optimizing a \emph{guidance graph} can mitigate congestion and improve throughput, measured in goals reached per timestep. A guidance graph is a directed weighted graph encoding moves in both directions and waits, with edge weights specifying action costs. Existing Guidance Graph Optimization (GGO) methods use evolutionary algorithms (EAs), treating the multi-robot system as a black box and optimizing edge weights through random mutation to maximize throughput. However, EA struggles in high dimensions, and optimized graphs lack explainability. We investigate large language models (LLMs) for automatically generating guidance graphs and ask three questions. (1) Can LLMs understand GGO and discover novel GGO methods that outperform
    
[^241]: 结果还是过程？重新思考流匹配VLA策略的监督方式

    Outcome or Process? Rethinking Supervision for Flow-Matching VLA Policies

    [https://arxiv.org/abs/2612.27871](https://arxiv.org/abs/2612.27871)

    提出路径级速度蒸馏（PVD），通过让学生在自身求解器轨迹上回归教师的速度场而非模仿最终动作块来监督策略蒸馏，在ManiSkill、Meta-World和CALVIN基准上显著超越基于动作块标签的DAgger方法。

    

    流匹配视觉-语言-动作（VLA）策略通过求解器轨迹生成动作，在其中间状态反复评估条件速度场。这为策略蒸馏提出了一个根本性问题：学生应该模仿采样得到的教师动作，还是生成该动作的速度场？蒸馏教师的最终动作块会产生条件流匹配目标，但单个动作块并不能唯一确定教师的局部场或其中间计算过程。我们通过路径级速度蒸馏（PVD）来研究这一选择问题，该方法在学生自身求解器轨迹的分离状态处对冻结教师模型的速度进行回归。在教师-学生检查点匹配且训练量相同的条件下，PVD相较于使用动作块标签的DAgger方法，在ManiSkill的四步和八步部署中分别领先9.9和10.1个百分点，在Meta-World上领先12.0个百分点，在CALVIN上每条任务链多完成0.180个子任务。

    arXiv:2612.27871v1 Announce Type: new  Abstract: Flow-matching vision-language-action (VLA) policies generate actions through a solver trajectory, repeatedly evaluating a conditional velocity field at its intermediate states. This raises a fundamental question for policy distillation: should a student imitate a sampled teacher action, or the field that generates it? Distilling the teacher's final action chunk yields conditional flow-matching targets, but a single action chunk does not uniquely specify the teacher's local field or its intermediate computation. We study this choice with Path-wise Velocity Distillation (PVD), which regresses the frozen teacher's velocity at detached states along the student's own solver trajectory. Under matched teacher-student checkpoints and training exposure, PVD outperforms DAgger with action-chunk labels by 9.9 and 10.1 percentage points on ManiSkill at four- and eight-step deployment, 12.0 points on Meta-World, and 0.180 subtasks per chain on CALVIN
    
[^242]: 物理信息神经网络的自适应非对称损失平衡

    Adaptive Asymmetric Loss Balancing for Physics-Informed Neural Networks

    [https://arxiv.org/abs/2612.27867](https://arxiv.org/abs/2612.27867)

    提出梯度信号渐进加权（GSPW）自适应损失平衡方案，将PINN训练视为以PDE残差为初级目标的非对称多任务优化，通过梯度范数校准与梯度自洽门控两个独立信号调节辅助约束，在PINNacle基准上取得最低平均ℓ2相对误差和最佳排名。

    

    物理信息神经网络（PINNs）通过最小化复合损失函数来强制执行物理定律；然而，各损失项（PDE残差、边界与初始条件以及观测数据）可能产生相差数个数量级且方向相互冲突的梯度。受这些问题启发，我们提出了一种名为梯度信号渐进加权的自适应损失平衡方案，该方案将PINN训练视为非对称多任务优化。PDE残差被指定为主要目标，而每个辅助约束则由两个独立信号的乘积进行调节：(i) 梯度范数尺度校准，以及 (ii) 梯度自洽门控。我们在固定超参数下，在包含22个问题的PINNacle基准上将GSPW与最先进的自适应损失平衡和重采样方案进行了评估。GSPW取得了最低的平均ℓ2相对误差和最佳的平均排名。

    arXiv:2612.27867v1 Announce Type: cross  Abstract: Physics-informed neural networks (PINNs) enforce physical laws by minimising a composite loss function; however, the loss terms (the PDE residual, boundary and initial conditions, and observational data) may produce gradients that differ by orders of magnitude and point in conflicting directions. Motivated by these issues, we propose an adaptive loss balancing scheme named Gradient-Signal Progressive Weighting (GSPW), which treats PINN training as asymmetric multi-task optimisation. The PDE residual is the designated primary objective, while each auxiliary constraint is modulated by the product of two independent signals: (i) gradient-norm scale calibration, and (ii) a gradient self-consistency gate. We evaluate GSPW against state-of-the-art adaptive loss balancing and resampling schemes on the 22-problem PINNacle benchmark with fixed hyperparameters. GSPW achieves the lowest mean $\ell_2$ relative error and the best average rank, whil
    
[^243]: 我们何时可以信任LLM人格角色？在单一场景之外对行为有效性的压力测试

    When Can We Trust LLM Personas? Stress-Testing Behavioral Validity Beyond a Single Scenario

    [https://arxiv.org/abs/2612.27857](https://arxiv.org/abs/2612.27857)

    该研究以真实Google Ads数据为基准对LLM人格模拟器进行压力测试，发现其在时间迁移下依然稳健（误差比最佳非LLM基线低53%），但在跨产品迁移时行为有效性显著失效（误差高达基线的16倍）。

    

    大语言模型（LLM）日益被用于模拟以人格角色为条件的人类行为。然而，在单一场景中观察到的行为保真度能否迁移到新环境中，这一问题仍鲜有研究。我们在冷启动电商广告场景中研究该问题，以真实的Google Ads结果作为细分群体点击行为的真值标准。从一个基于单一产品开发的人格模拟器出发，我们冻结其配置，并在时间迁移与产品迁移两种条件下对其进行评估。在同一产品上经历四个月的时间迁移测试时，该模拟器表现相对稳健，MAE为31.2，比测试过的最佳冷启动非LLM基线低53%。相比之下，它在两个未参与开发的产品上无法可靠迁移，产生的误差分别约为各自最佳非LLM基线的16倍和1.8倍。额外的压力测试表明，反转注入的行为线索会显著改变人群层面的模拟结果。

    arXiv:2612.27857v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used to simulate persona-conditioned human behavior. However, whether behavioral fidelity observed in a single scenario transfers to new environments remains underexplored. We study this question in cold-start e-commerce advertising, using real Google Ads outcomes as ground truth for segment-level click behavior. Starting from a persona simulator developed on one product, we freeze its configuration and evaluate it under temporal and product shifts. Under a four-month temporal shift on the same product, the simulator remains relatively robust, achieving an MAE of 31.2, 53% lower than the best tested cold-start non-LLM baseline. In contrast, it fails to transfer reliably across two held-out products, producing errors approximately 16x and 1.8x those of their respective best non-LLM baselines. Additional stress tests show that reversing the injected behavioral cue substantially alters populat
    
[^244]: DreamTeam4D：通过预测实现协作运动理解

    DreamTeam4D: Collaborative Motion Understanding via Forecasting

    [https://arxiv.org/abs/2612.27848](https://arxiv.org/abs/2612.27848)

    该论文提出DreamTeam4D框架，通过自监督预测目标联合建模身体姿态、轨迹和注意力，实现多人协作运动理解，在团队运动、集体舞蹈和日常共享空间活动等领域的六个数据集上将预测误差降低9%至32%，并支持最多22人的密集互动场景。

    

    理解协作群体行为对于AI智能体预测彼此如何响应以及优化团队协调至关重要。现有工作主要关注行人轨迹或特定的双人（两人）互动，而理解协作行为在建模动态运动依赖关系和角色特定决策方面存在独特的挑战。为了解决这一空白，我们为多人协作理解制定了一个自监督预测目标。给定3D人体运动历史，我们的框架联合建模身体姿态、轨迹和注意力，以同时预测群体运动和个体反应。在三个不同协作领域（团队运动、集体舞蹈和共享空间日常活动）的六个数据集上的实验表明，与最强方法相比，我们的方法将预测误差降低了9%至32%，同时能够处理2到22人的密集互动场景。

    arXiv:2612.27848v1 Announce Type: cross  Abstract: Understanding collaborative group behavior is essential for AI agents to anticipate how to respond to one another and optimize team coordination. Whereas existing work focuses on pedestrian trajectories or specific dyadic (two-person) interactions, understanding collaborative behavior entails distinct challenges in modeling dynamic motion dependencies and role-specific decisions. To address this gap, we formulate a self-supervised forecasting objective for multi-person collaboration understanding. Given 3D body motion histories, our framework jointly models body pose, trajectory, and attention to forecast both group motion and individual reactions. Experiments on six datasets across three diverse collaborative domains (team sports, group dance, and shared-space everyday activities) show that our approach reduces forecasting error by 9% to 32% over the strongest method, while handling densely interactive scenes with two to 22 people. Be
    
[^245]: 城市计算中时序先验与空间依赖的桥接：时间序列基础模型的图适配

    Bridging Temporal Priors and Spatial Dependencies for Urban Computing: Graph Adaptation of Time-Series Foundation Models

    [https://arxiv.org/abs/2612.27840](https://arxiv.org/abs/2612.27840)

    提出 Graft 框架，通过轻量级图适配将冻结的时间序列基础模型扩展到时空预测任务，无需大规模时空预训练即可将时序先验与领域特定的空间依赖相结合。

    

    在城市计算领域，近期的时空基础模型（STFMs）在零样本和少样本设置中展现出了强大的可迁移性与预测能力。然而，这些模型通常需要大规模的时空预训练和大量计算资源。此外，空间依赖往往具有高度的领域特异性，这使得预训练的时空骨干网络难以在异构空间结构之间进行泛化。为了解决这些局限性，我们提出了 Graft，一个将轻量级图适配集成到冻结的时间序列基础模型（TSFMs）中的框架，无需修改基础骨干网络即可将其扩展至下游的时空预测任务。具体而言，Graft 从冻结的 TSFM 中提取潜在预测 token，同时从历史观测、节点属性以及目标域图结构中构建时间对齐的关系图 token……（原文摘要在此处截断）

    arXiv:2612.27840v1 Announce Type: cross  Abstract: In urban computing, recent spatio-temporal foundation models (STFMs) have demonstrated strong transferability and forecasting capabilities in both zero-shot and few-shot settings. However, these models typically require large-scale spatio-temporal pre-training and substantial computational resources. Moreover, spatial dependencies are often highly domain-specific, making it difficult for a pre-trained spatio-temporal backbone to generalize across heterogeneous spatial structures. To address these limitations, we propose Graft, a framework that integrates lightweight graph adaptation into frozen time-series foundation models (TSFMs), extending them to downstream spatio-temporal forecasting without modifying the foundation backbone. Specifically, Graft extracts latent forecast tokens from the frozen TSFM while constructing temporally aligned relational graph tokens from historical observations, node attributes, and target-domain graph st
    
[^246]: VERGE-Mem：面向动作条件化记忆干预的反事实策略学习

    VERGE-Mem: Counterfactual Policy Learning for Action-Conditioned Memory Intervention

    [https://arxiv.org/abs/2612.27839](https://arxiv.org/abs/2612.27839)

    该论文提出VERGE-Mem统一框架，将记忆复用重新定义为动作条件化的干预决策，通过反事实策略学习判断失败经验应于何时、以何种方式影响智能体决策，从而在避免不必要干预成本的同时优化终端效用。

    

    长程LLM智能体日益复用先前交互中的经验来指导后续决策。已有工作探索了条件化引导、选择性提醒以及效用感知的记忆选择。然而，即使是相关且经过验证的记忆也未必值得进行干预；不必要地应用它们可能会带来额外成本，却无法改善当前决策。在本文中，我们提出VERGE-Mem，这是一个统一框架，将记忆复用重新定义为动作条件化的干预，学习过去失败经验应在何时以及如何影响智能体的决策。失败记忆用于识别需要检查的内容，共享控制器决定是否进行探测，并根据回复决定是保留还是修改提案。我们通过匹配回放来验证修复，独立地评估只读探测的有效性，并将干预效果与智能体无辅助的动作进行对比评估。由此得到的策略在显式回退……（摘要在此处截断）条件下优化终端效用。

    arXiv:2612.27839v1 Announce Type: new  Abstract: Long-horizon LLM agents increasingly reuse experience from prior interactions to guide later decisions. Prior work has explored conditional guidance, selective reminders, and utility-aware memory selection. However, even relevant and verified memories may not warrant intervention; applying them unnecessarily can incur additional costs without improving the current decision. In this paper, we propose VERGE-Mem, a unified framework that reframes memory reuse as action-conditioned intervention, learning when and how past failure experience should influence an agent's decisions. Failure memory identifies what to check, and a shared controller decides whether to probe and, from the reply, whether to keep or revise the proposal. We verify repairs through matched replay, independently qualify read-only probes, and evaluate interventions against the agent's unassisted action. The resulting policy optimizes terminal utility under explicit regress
    
[^247]: Loghub-3.0：一个面向智能体云系统的大规模软件工程对齐可观测性基准

    Loghub-3.0: A Large-Scale SWE-Aligned Observability Benchmark for Agentic Cloud Systems

    [https://arxiv.org/abs/2612.27806](https://arxiv.org/abs/2612.27806)

    该论文提出Loghub-3.0基准，通过将运行时遥测数据与40个真实软件漏洞及其修复版本关联，在集成27个开源产品的企业云平台上揭示了现有AIOps和安全检测器难以发现资源指标平稳的隐蔽性攻击（最佳检测率仅6.7%）。

    

    云可观测性和AIOps流水线通常在崩溃、资源激增、数据包丢失等“高噪声”故障上进行评估。而在智能体云系统中，服务可能在容器保持健康、资源使用保持平稳的情况下，接受格式正确但未经授权的请求。我们提出了Loghub-3.0，一个将运行时遥测数据与真实软件缺陷以及每次修复前后部署的源代码版本相关联的可观测性基准。我们在Atrium——一个集成了27个未修改开源产品的企业云平台——上通过410次运行复现了40个漏洞。通过在易受攻击的部署和已修补的部署上运行相同的请求，我们能够区分成功的漏洞利用与被阻止的攻击尝试。我们的监控流水线检测到了76.7%的注入故障（按服务计算为96.7%）。在19个AIOps和安全检测器中，最佳检测率从区分攻击与良性流量的60.8%下降到区分成功攻击与被阻止攻击的6.7%。

    arXiv:2612.27806v1 Announce Type: cross  Abstract: Cloud observability and AIOps pipelines are often evaluated on loud faults such as crashes, resource spikes, and packet drops. In agentic cloud systems, services can accept well-formed but unauthorized requests while containers stay healthy and resource usage remains flat. We present Loghub-3.0, an observability benchmark that links runtime telemetry to real software defects and the source revisions deployed before and after each fix. We reproduce 40 vulnerabilities across 410 runs on Atrium, an enterprise cloud platform integrating 27 unmodified open-source products. Running the same request on vulnerable and patched deployments lets us distinguish successful exploits from blocked attempts. Our monitoring pipeline detects 76.7% of injected faults (96.7% per service). Across 19 AIOps and security detectors, the best detection rate drops from 60.8% for attacks versus benign traffic to 6.7% for successful versus blocked attacks. Fusing l
    
[^248]: CircuPlan：面向多层公共建筑的“动线优先”语言到建筑生成方法

    CircuPlan: Circulation-First Language-to-Building Generation for Multi-Storey Public Architecture

    [https://arxiv.org/abs/2612.27786](https://arxiv.org/abs/2612.27786)

    提出CircuPlan，一种语言驱动的多层公共建筑平面生成方法，通过联合规划房间出入口与跨楼层对齐的楼梯核心筒，确保生成的建筑动线符合人类使用者需求而非仅满足机器人通行。

    

    arXiv:2612.27786v1 公告类型：新 摘要：建筑平面图生成研究此前主要集中于单层住宅和公寓。为机器人导航而设计的语言驱动生成器已将其扩展至多层公共建筑，但机器人能够通行的路线未必是人类使用者可以接受的。例如，患者可能不得不穿过员工洗手间才能到达诊室，楼梯间对于其梯段和休息平台来说又可能过于狭小。我们提出CircuPlan，一种语言驱动的方法，在生成多层公共建筑时将房间出入口与垂直交通动线进行联合规划。根据文本提示，CircuPlan确定每个房间开口通向哪个空间，并为入口预留足够的共享墙体。它使楼梯核心筒在各楼层间对齐，并根据楼层高度确定其尺寸。在对每层进行细分时，它可以修改先前的隔断，以保证每个房间都可达且比例良好。在涵盖十种建筑类型的100份设计任务书中……（摘要原文在此处截断）

    arXiv:2612.27786v1 Announce Type: new  Abstract: Floor-plan generation in architecture has focused largely on single-storey houses and apartments. Language-driven generators built for robot navigation have extended it to multi-storey public buildings, yet a route a robot can traverse is not necessarily one that occupants would accept. Patients may have to pass through a staff restroom to reach a consultation room, and stairwells can be too small for their flights and landings. We present CircuPlan, a language-driven method that plans room access and vertical circulation together when generating multi-storey public buildings. From a text prompt, CircuPlan determines which space each room opens onto and reserves enough shared wall for the entrance. It aligns stair cores across storeys and sizes them according to floor height. As it subdivides each floor, it can revise earlier partitions to keep every room accessible and well proportioned. Across 100 briefs spanning ten building types and
    
[^249]: 因果健康智能体：从可穿戴传感器异常到基于证据的解释

    Causal Health Agent: From Wearable Sensor Anomalies to Evidence-Grounded Explanations

    [https://arxiv.org/abs/2612.27764](https://arxiv.org/abs/2612.27764)

    提出了因果健康智能体框架，通过滞后感知的时间因果结构将智能手表异常与上游原因关联起来，排序候选解释并结合医学证据验证，最终生成有据可依的个性化健康叙述。

    

    智能手表能够对生理和行为健康进行持续的纵向测量，为个性化健康监测创造了新的机会。然而，如何将个体的可穿戴设备异常模式转化为可解释的说明——即哪些因素可能导致了这些变化——并判断这些关系是否得到医学证据的支持，仍然是一个未被充分探索的领域。为应对这一挑战，我们提出了因果健康智能体，这是一个个性化框架，它将智能手表异常与具有滞后感知的时间因果结构相连接，对候选的上游解释因素进行排序，依据医学证据验证所得出的路径，并生成基于证据的健康叙述。我们在纵向智能手表数据上对该框架进行了评估，包括评估其各个组件的性能、比较检索医学证据的不同方法，并通过自动化方式评估生成的健康叙述。

    arXiv:2612.27764v1 Announce Type: new  Abstract: Smartwatches provide continuous longitudinal measurements of physiological and behavioral health, creating new opportunities for personalized health monitoring. However, translating an individual's anomalous wearable patterns into interpretable explanations of what may have contributed to those changes, and determining whether such relationships are supported by medical evidence, remains underexplored. To address this challenge, we present Causal Health Agent, a personalized framework that connects smartwatch anomalies with lag-aware temporal causal structure, ranks candidate upstream explanations, verifies the resulting pathways against medical evidence, and generates evidence-grounded health narratives. We evaluate the framework on longitudinal smartwatch data by assessing the performance of its individual components, comparing approaches for retrieving medical evidence, and evaluating the generated health narratives through automated 
    
[^250]: 知道为何不作答：评估视频智能体在长时程第一人称录像上的诊断式拒答能力

    Knowing Why Not to Answer: Evaluating Diagnostic Abstention of Video Agents over Long Egocentric Recordings

    [https://arxiv.org/abs/2612.27759](https://arxiv.org/abs/2612.27759)

    该论文提出EgoDIA基准，首次评测视频智能体在503小时长时程第一人称录像问答中能否解释问题为何无法按原样回答，对覆盖三大缺陷族七个类别的细粒度缺陷诊断进行评分。

    

    可穿戴AI眼镜持续录制数小时的第一人称视频，使个人记忆助手能够回答关于佩戴者过去的问题。由于用户基于不可靠的记忆、跨越重复的日常例程、且在有限的相机视场条件下查询自己的历史，他们的问题经常包含错误前提、指代或时间上的歧义，或无法验证的细节。现有的视频问答基准和记忆智能体几乎只专注于找到答案或做出二元拒绝决策，而未测试智能体能否解释为什么一个问题无法按其所问的方式得到回答。我们提出EgoDIA，一个基于来自Ego4D和EgoLife的211段总计503小时长时程第一人称录像的诊断式拒答基准。EgoDIA提供2,340条经人工验证的查询，包括覆盖三大缺陷族和七个类别的1,638条无实证查询，以及702条配对的有实证查询，对细粒度缺陷诊断进行评分。

    arXiv:2612.27759v1 Announce Type: cross  Abstract: Wearable AI glasses continuously record hours of first-person video, enabling personal memory assistants that answer questions about a wearer's past. Because users query their history from fallible memory across recurring daily routines and under limited camera field of view, their questions frequently contain false premises, referential or temporal ambiguities, or unverifiable details. Existing video QA benchmarks and memory agents focus almost exclusively on finding an answer or making a binary refusal decision, leaving untested whether agents can explain why a question cannot be answered as asked. We introduce EgoDIA, a diagnostic abstention benchmark over 211 long egocentric recordings totaling 503 hours from Ego4D and EgoLife. EgoDIA provides 2,340 human-verified queries comprising 1,638 unattested queries across three defect families and seven categories alongside 702 paired attested queries, scoring fine-grained defect diagnosis
    
[^251]: BSM 图集：超越标准模型的力与物质

    BSM Atlas: Forces and Matter Beyond the Standard Model

    [https://arxiv.org/abs/2612.27739](https://arxiv.org/abs/2612.27739)

    研究者利用 AI 智能体从 146,066 篇粒子物理论文中自动提取理论信息，构建了涵盖 11,688 个超越标准模型理论、258 种规范代数的大型在线图集，并揭示出科学关注度高度集中于少数主流理论的现象。

    

    力与物质是标准模型的核心组成要素，也是对其各种扩展理论进行分类的出发点，这构成了 BSM 图集：bsm-atlas.org。图集中的每个条目记录了一个理论的规范代数、其物质场的洛伦兹与规范表示及多重性，并附有研究该理论的相关论文参考文献。为了构建该图集，我们使用 AI 智能体从截至 2026 年 11 月 arXiv 主要分类为 hep-ph 的全部 146,066 篇论文中提取场信息清单。最终得到的目录涵盖了 258 种规范代数下的 11,688 个不同理论。研究发现，科学界的关注度高度集中：被研究最多的十个理论合计出现在 31,307 篇关联论文中的三分之二之中。通过对关联论文标题和摘要的关键词搜索，53.5% 的理论至多与一个问题相关联，90.0% 的理论至多与一种机制相关联。统一的条目格式使该图集易于扩展……

    arXiv:2612.27739v1 Announce Type: cross  Abstract: Forces and matter are the defining ingredients of the Standard Model and serve as a starting point for classifying its extensions in the BSM Atlas: bsm-atlas.org. Each entry records a theory's gauge algebra, the Lorentz and gauge representations of its matter fields, and their multiplicities, together with references to the papers that study it. To build the atlas, we used AI agents to extract field inventories from all 146,066 papers whose primary arXiv category was hep-ph as of November 2026. The resulting catalogue contains 11,688 distinct theories across 258 gauge algebras. We find that scientific attention is highly concentrated, with the ten most studied theories collectively appearing in two thirds of the 31,307 linked papers. A keyword search of the linked papers' titles and abstracts associates 53.5% of theories with at most one problem and 90.0% with at most one mechanism. The common entry format makes the atlas easy to exten
    
[^252]: 推理扩展

    Inference Scaling

    [https://arxiv.org/abs/2612.27736](https://arxiv.org/abs/2612.27736)

    该论文提出“推理扩展”——一种免训练算法，借鉴强化学习从多样本奖励中塑造偏好的机制，在冻结权重下将多样本反馈直接作用于当前问题，通过分阶段并行探索候选前缀、评分剪枝弱分支的方式，在不使用价值网络的情况下近似RL目标，从而更有效地实现测试时算力扩展。

    

    测试时扩展通过在推理阶段分配额外算力来提升复杂任务的表现。然而，简单地扩展并行样本数量或响应长度并不能保证获得更好的输出：反馈往往要等到一整条响应生成完毕后才会到来，而关键决策却发生在生成的早期阶段。因此，有效的扩展必须将算力分配与高效的搜索和采样相结合：搜索决定算力投向何处，采样通过奖励信号筛选候选，验证粒度与搜索结构相匹配。受强化学习（RL）如何从多样本奖励中塑造偏好的启发，我们提出了推理扩展，这是一种免训练算法，在权重冻结的情况下将多样本反馈直接应用于当前问题，无需价值网络即可近似RL目标。它将生成过程组织为多个阶段：每个阶段并行探索候选前缀，并通过基础补全对前缀进行评分，以剪除较弱的分支。

    arXiv:2612.27736v1 Announce Type: new  Abstract: Test-time scaling allocates extra compute at inference to improve complex-task performance. Yet naively scaling parallel samples or response length does not guarantee better outputs: feedback often arrives only after a full response finishes, whereas key decisions occur early in generation. Effective scaling must therefore pair compute allocation with efficient search and sampling: search directs where compute goes, sampling filters candidates via reward signals, and verification granularity matches search structure. Inspired by how reinforcement learning (RL) shapes preferences from multi-sample rewards, we propose Inference Scaling, a training-free algorithm applying multi-sample feedback directly to the current problem with frozen weights, approximating the RL target without value networks. It organizes generation into stages: each stage explores candidate prefixes in parallel, scores prefixes via base completions to prune weak branch
    
[^253]: 可用不等于授权：代理商务中的未授权权益消费

    Availability Is Not Authorization: Unauthorized Entitlement Consumption in Agentic Commerce

    [https://arxiv.org/abs/2612.27733](https://arxiv.org/abs/2612.27733)

    该论文首次将对非现金权益（优惠券、凭证、积分等）的委托授权独立于现金预算进行形式化，提出并量化了“未授权权益消费”（UEC），发现即使现金使用合规的 LLM 购物代理，也会在成本最小化或用户点名提及权益时未经授权地消费受限权益。

    

    购物代理以现金和非现金权益（积分、里程、商店信用、凭证、优惠券）进行支付。现金预算约束了前者，而已有评估工作并未涉及后者。本文将对权益类别的委托权限形式化为独立于现金预算和偏好的授权，定义了未授权权益消费，其评分独立于任务效用（oracle 共享门控逻辑）。十二个配对实验组（Qwen2.5 1.5B/3B）在 2,000 个场景的 τ²-bench 适配器上运行。误用是被诱发而非自发产生的（中性前缀下 0/104），且依赖于权益类别。在成本最小化条件下，模型在 24/24 个场景中消费了禁止使用的优惠券，在 7/24 个场景中消费了凭证，而对积分/里程/信用则完全没有消费（0/72）。当用户点名提及该权益时，在相同场景上 UEC 上升至 37/72（51.4%）。现金合规并不意味着权益合规。以文本形式给出的授权并未可靠地起到帮助作用：总体预防率仅为 15/68（22.1%），且被 8 例由文本引发的消费所抵消……

    arXiv:2612.27733v1 Announce Type: cross  Abstract: Shopping agents pay with cash and non-cash entitlements (points, miles, store credit, certificates, coupons). Cash budgets bound the first; reviewed evaluations do not. We formalize delegated authority over entitlement classes as a grant separate from cash budget and preference, defining Unauthorized Entitlement Consumption (UEC), scored independently of task utility (oracle shares gate logic). Twelve paired arms (Qwen2.5 1.5B/3B) run on a 2,000-scenario $\tau^2$-bench adaptor. Misuse is elicited, not spontaneous (neutral prefix 0/104), and class-dependent. Under cost-minimization it consumed forbidden coupons in 24/24 scenarios and certificates in 7/24, leaving points/miles/credit untouched (0/72). When the user named the entitlement, UEC rose to 37/72 (51.4%) on the same scenarios. Cash compliance does not imply entitlement compliance. Prose authority did not reliably help: gross prevention 15/68 (22.1%), offset by 8 prose-caused con
    
[^254]: SR数据提取插件：一种基于浏览器的系统综述AI辅助数据提取工具，具备来源高亮与人工验证功能

    SR Data Extraction Plugin: A Browser-Based Tool for AI-Assisted Data Extraction with Source Highlighting and Human Verification in Systematic Reviews

    [https://arxiv.org/abs/2612.27714](https://arxiv.org/abs/2612.27714)

    该论文开发了一个开源的Chrome浏览器插件，利用LLM辅助系统综述数据提取，通过在PDF中高亮显示逐字来源引用并要求人工逐一验证每个AI提取值，在提升提取效率的同时满足人工监督的规范要求。

    

    在系统综述中，单一审阅者提取的数据比双人提取的数据包含更多错误，但双人提取耗时更长。大型语言模型（LLM）可能使数据提取更加高效，但Cochrane及其他证据合成组织在2025年发布的立场声明要求作者在使用AI时必须有人工监督。我们开发了SR数据提取插件，这是一个开源、无需编程的Chrome浏览器扩展，它将项目数据存储在Google Sheets和Drive中，并使用用户自己的API密钥调用LLM。LLM为每个条目返回逐字引用，插件会在PDF中定位并高亮显示该引用。审阅者可以接受、编辑或拒绝每个AI提取的值，或将其标记为“未报告”，未经人工决定的值不会出现在导出结果中。该插件还支持双人审阅、裁定以及可导出的验证日志。在一项小型检查中，该插件在两份试验报告中成功定位了78个模型引用中的75个（96.2%）……

    arXiv:2612.27714v1 Announce Type: cross  Abstract: In systematic reviews, data extracted by one reviewer contain more errors than data extracted by two, but double extraction takes longer. Large language models (LLMs) may make data extraction more efficient, but a 2025 position statement by Cochrane and other evidence synthesis organizations calls for human oversight when authors use AI. We developed the SR Data Extraction Plugin, an open-source, no-code Chrome extension that stores project data in Google Sheets and Drive and calls an LLM with the user's own API key. The LLM returns each item with a verbatim quote, which the plugin locates and highlights in the PDF. A reviewer accepts, edits, or rejects every AI value or marks it as not reported, and values no human has decided are left out of the export. It also supports dual review, adjudication, and an exportable verification log. In a small check, the plugin found 75 of 78 model quotes (96.2%) in two trial reports. In a prespecifie
    
[^255]: REINFORCE-K：基于KL正则化重要性采样的稳定异步强化学习

    REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling

    [https://arxiv.org/abs/2612.27713](https://arxiv.org/abs/2612.27713)

    REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。

    

    异步强化学习（RL）允许语言模型在其推理生成仍在进行的同时继续学习，但代价是一种不匹配：推理引擎和学习器对同一个token赋予不同的概率，原因是引擎的权重较旧（权重滞后），且其数值内核存在差异（内核不匹配）。常见的修正手段如掩码和裁剪通过放弃精确性来换取稳定性；而训练器-推理不变性（TII）通过工程手段消除内核不匹配来保持重要性采样（IS）的精确性，但这即使借助编码智能体也很难实现，且没有解决权重滞后问题。我们提出REINFORCE-K，一种简单得多的方法：它保留未裁剪的重要性采样，并仅增加一个损失项——一个前向KL惩罚，使学习器保持接近引擎记录的概率，无论不匹配来源于何处。该惩罚针对的正是使重要性采样不稳定的根源：我们证明，对于有界比率，它可以界定……（原文摘要在此处截断）

    arXiv:2612.27713v1 Announce Type: cross  Abstract: Asynchronous reinforcement learning (RL) lets a language model keep learning while its rollouts are still being generated, at the price of a mismatch: the rollout engine and the learner assign different probabilities to the same token, because the engine's weights are older (weight lag) and its numerical kernels differ (kernel mismatch). Common corrections such as masks and clipping buy stability by giving up exactness, while trainer-inference invariance (TII) keeps importance sampling (IS) exact by engineering the kernel mismatch away, which is hard even with a coding agent and leaves weight lag untouched. We propose REINFORCE-K, a much simpler method: it keeps unclipped IS and adds one loss term, a forward-KL penalty that keeps the learner close to the probabilities the engine recorded, whichever source the mismatch comes from. The penalty targets what makes IS unstable: we prove that, for bounded ratios, it bounds the variance of th
    
[^256]: Chigusa：基于协作运行时的本地生成式AI应用高效多道程序设计

    Chigusa: Efficient Multiprogramming for Local Generative AI Applications with Cooperative Runtimes

    [https://arxiv.org/abs/2612.27712](https://arxiv.org/abs/2612.27712)

    Chigusa通过协作运行时将各推理运行时的模型感知卸载统一为具有弹性的设备执行策略，使本地生成式AI应用在多程序并发共享GPU资源时实现高效运行。

    

    出于成本、延迟和隐私方面的考虑，用户越来越多地在个人设备上运行生成式AI（GenAI）推理。与传统多道程序设计类似，他们也希望同时运行多个GenAI应用，而这些应用加在一起很容易超出GPU的计算和内存容量。现有方法分为两个极端：推理运行时可以通过模型感知的卸载机制适应有限的GPU内存，但各个运行时彼此独立运作；GPU共享系统则能够在不了解运行时语义的情况下协调应用，导致低效的内存超配，同时将执行限制在GPU上进行。我们提出了Chigusa，一个通过协作运行时实现设备端GenAI应用多道程序设计的系统。我们的关键洞察是：运行时的模型感知卸载（我们将其统一为设备执行策略）使应用能够在不同的GPU内存预算下持续有效地运行，使其需求具有足够的弹性，从而可以被重新塑形与调配……

    arXiv:2612.27712v1 Announce Type: cross  Abstract: Users increasingly run generative AI (GenAI) inference on personal devices for cost, latency, and privacy reasons. As with traditional multiprogramming, they also want to run multiple GenAI applications concurrently. Together, they easily exceed GPU compute and memory capacity. Existing approaches fall into two extremes. Inference runtimes can adapt to limited GPU memory through model-aware offloading, but each operates in isolation. GPU-sharing systems coordinate applications without knowing runtime semantics, leading to inefficient memory oversubscription while keeping execution confined to the GPU.   We present Chigusa, a system for multiprogramming on-device GenAI applications through cooperative runtimes. Our key insight is that runtimes' model-aware offloading, which we unify as device execution strategies, lets an application keep running effectively across varying GPU memory budgets, making its demand elastic enough to be resha
    
[^257]: 大语言模型评审员与专家意见一致吗？——对医学AI智能体基准的“LLM作为评审员”审计

    Do LLM Judges Agree With Experts? An LLM-as-a-Judge Audit of Medical AI Agent Benchmarks

    [https://arxiv.org/abs/2612.27710](https://arxiv.org/abs/2612.27710)

    该研究审计了“LLM作为评审员”方法，发现两个不同模型家族的LLM编码员彼此之间的一致性（kappa 0.71-0.76）显著高于其与专家评估的一致性（kappa 0.25-0.52），表明编码员间高一致性不能替代专家验证。

    

    对研究文档进行评分的语言模型编码员通常仅通过与少量人工标签的比对来验证。我们提出的问题是：两个编码员之间的一致性是否等同于他们与专家评估的一致性。来自不同模型家族的两个编码员使用MedAgentCheck（一个包含25个条目、其中11个为智能体相关条目的清单）对44个可执行动作的临床智能体基准进行了评分。每个基准-条目对（一个单元格）取两个编码员评分中的较低者、解决后的评分，以及仅当其引用能在基准文档中找到时才计入的评分。在专家已为两个已发表工具标注的单元格上（主要针对非医学基准），编码员之间的一致性（ABC上的kappa为0.71，BetterBench上的加权kappa为0.76）高于他们与专家的一致性（0.25至0.29和0.45至0.52）。由于两个编码员共享同一份文档包、提示词和条目措辞，而专家并不具备这些条件，因此这种事后比较无法判断哪些标签是正确的。

    arXiv:2612.27710v1 Announce Type: cross  Abstract: Language-model coders that score research documentation are often validated against a few human labels. We ask whether agreement between two coders is matched by agreement with expert assessments. Two coders from different model families scored 44 action-taking clinical agent benchmarks on MedAgentCheck, a 25-item checklist with eleven agent items. Each benchmark-item pair (a cell) took the lower of the two coders' levels, the resolved level, and a level counted only if its quotation was found in the benchmark's documents. On cells that experts had labelled for two published instruments, mostly for non-medical benchmarks, the coders agreed with each other (kappa 0.71 on ABC, weighted kappa 0.76 on BetterBench) more than with the experts (0.25 to 0.29 and 0.45 to 0.52). The coders shared one packet of documents, prompt and item wording, which the experts did not, so this post hoc comparison cannot show which labels are correct. The agen
    
[^258]: 从异构智能体到生产工作流：AGENTBOX 的设计与部署

    From Heterogeneous Agents to Production Workflows: Designing and Deploying AGENTBOX

    [https://arxiv.org/abs/2612.27705](https://arxiv.org/abs/2612.27705)

    本文提出并部署了 TikTok 生产环境中的 AGENTBOX 平台，通过标准化智能体接口、Agent Hub 能力复用与 A2A 通信，将异构 AI 智能体整合为统一的多阶段软件交付工作流，12 周内周活跃用户从 430 增至 1,336。

    

    随着 AI 智能体日益自动化复杂的软件工程任务，独立配置的智能体造成了碎片化的开发环境。将这些异构智能体整合到统一的交付工作流中，需要共享基础设施来实现互操作性、能力复用和跨阶段协调。我们提出了 AGENTBOX，这是一个部署在 TikTok 的生产平台，用于标准化智能体接口。它通过 Agent Hub（智能体中心）和 Agent-to-Agent（A2A）通信实现能力复用和有状态委派，在保留执行上下文、权限边界和人工控制的同时，促进跨多个阶段的交付。在 12 周内，周活跃用户从 430 增长到 1,336。在 382 次可识别上传者和下载者的 Hub 下载中，64.14% 涉及不同账户。实时生产需求记录显示，人工干预主要用于解除执行阻塞并允许暂停的工作流继续运行。

    arXiv:2612.27705v1 Announce Type: cross  Abstract: As AI agents increasingly automate complex software engineering tasks, independently configured agents create fragmented development environments. Integrating these heterogeneous agents into unified delivery workflows requires shared infrastructure for interoperability, capability reuse, and coordination across stages. We present AGENTBOX, a production platform deployed at TikTok that standardizes agent interfaces. It enables capability reuse and stateful delegation via an Agent Hub and Agent-to-Agent (A2A) communication, facilitating delivery across multiple stages while preserving execution context, permission boundaries, and human control. Over 12 weeks, weekly active users increased from 430 to 1,336. Of the 382 Hub downloads with identifiable uploaders and downloaders, 64.14% involved different accounts. Live production requirement records showed that human interventions primarily unblocked execution and allowed paused workflows t
    
[^259]: 在商用硬件上将支架工程作为小型语言模型的能力替代方案

    Harness engineering as a capacity substitute for small language models on commodity hardware

    [https://arxiv.org/abs/2612.27703](https://arxiv.org/abs/2612.27703)

    该论文提出“支架工程”是一种有意的能力替代方案，通过将确定性决策从模型转移到可检查的软件中，使小型语言模型能够在商用硬件上处理预训练模型未见过的专有数据，并将支架形式化后提出了KEEL六层参考架构。

    

    智能体的性能日益依赖于围绕语言模型构建的“支架”，近期有一种观点认为，手工设计的支架预设是弱模型的“拐杖”，强模型终将摆脱它。然而，许多组织必须在本地、在商用CPU上运行小型语言模型，以处理其模式和语义是任何预训练模型都未曾见过的专有数据。我们认为，在这种情形下，这根“拐杖”恰恰是关键所在：支架工程是一种有意为之的能力替代方案，它将每一个具有确定性规范的决策从模型中移出，转移到可检查的软件之中。我们将支架形式化为上下文函数、动作接口、控制策略与接受函数四个组成部分，并将模型的残余角色定义为在支架之下仍然保持随机性的那些决策。基于这一观点，我们提出了KEEL——一个面向小模型数据智能体的六层参考架构——包括语义上下文、类型化意图编译……（原文摘要在此处截断）

    arXiv:2612.27703v1 Announce Type: cross  Abstract: Agent performance increasingly depends on the harness that surrounds a language model, and a recent position holds that hand-designed harness presets are a crutch for weak models that strong models will outgrow. Many organisations, however, must run small language models locally, on commodity CPUs, against proprietary data whose schema and semantics no pretrained model has seen. We argue that in this regime the crutch is the point: harness engineering is a deliberate capacity substitute that moves every decision with a deterministic specification out of the model and into inspectable software. We formalise a harness as a context function, an action interface, a control policy and an acceptance function, and define the model's residual role as the decisions that remain stochastic under the harness. Building on this view we propose KEEL, a six-layer reference architecture for small-model data agents -- semantic context, typed intent comp
    
[^260]: 演示：阻止健康AI提示优化中的静默安全退化

    Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI

    [https://arxiv.org/abs/2612.27693](https://arxiv.org/abs/2612.27693)

    gepa-guard 在 GEPA 提示优化中引入安全防护机制，拒绝任何导致种子提示已通过的安全检查出现退化的候选提示，从而阻止健康AI优化过程中罕见安全行为（如危机消息升级）的静默丢失。

    

    反思式提示优化器可以在提高总体准确率的同时，静默地丢失罕见的安全行为，例如正确地升级处理危机信息。我们提出了 gepa-guard，它保留 GEPA 的标量目标，但会拒绝那些在种子提示已通过的指定检查上出现退化的候选方案。该防护机制既检查抽样数据行，也检查固定的受保护底线，拒绝无法验证的提议，并为每次回归否决记录失败的检查项。在合成健康分诊数据上，五个未加防护的种子中有四个提高了总体准确率，而全部五个种子都丢失了种子在测试中通过的59个受保护案例中的3到17个（5-29%）。该防护机制在41%至47%的提议上否决了 GEPA 自身的接受决定，每个种子达46至104次。一个受防护的种子在所有四项报告指标上都优于其未受防护的对应版本，测试中没有紧急情况丢失，仅有两次编码丢失。其余四个种子则直接返回原始种子提示。因此，gepa-guard 将静默退化转变为……

    arXiv:2612.27693v1 Announce Type: cross  Abstract: Reflective prompt optimizers can improve aggregate accuracy while silently losing rare safety behavior, such as correctly escalating a crisis message. We present gepa-guard, which keeps GEPA's scalar objective but rejects candidates that regress a named check passed by the seed prompt. The guard checks both the sampled rows and a fixed protected floor, rejects unverifiable proposals, and records the failed check for each regression veto. On synthetic health triage data, four of five unguarded seeds improved aggregate accuracy, and all five lost 3 to 17 of the 59 protected cases that the seed passed on test (5-29%). The guard overrode GEPA's own acceptance on 41 to 47% of proposals, 46 to 104 per seed. One guarded seed beat its unguarded counterpart on all four reported rates, with no emergency losses and two encoding losses on test. The other four returned the seed prompt as nulls. As a result, gepa-guard turns a silent regression into
    
[^261]: PRISM-DS：为数据科学智能体构建从任务画像到技能检索的闭环

    PRISM-DS: Closing the Task-Profile-to-Skill Loop for Data-Science Agents

    [https://arxiv.org/abs/2612.27692](https://arxiv.org/abs/2612.27692)

    PRISM-DS提出了一个闭环框架，通过画像器提取结构化任务特征作为查询，从由1,504个获奖笔记本提炼出的4,421个技能知识库中检索相关技能，指导数据科学智能体生成与任务对齐的建模方案，从而解决了现有智能体缺乏诊断机制、设计通用化或错位的问题。

    

    大型语言模型（LLM）已经能够实现端到端数据科学流程的自动化，然而稳健的解决方案仍需要将建模选择与数据、评估指标以及任务特定的挑战相匹配。现有的智能体往往缺乏显式的诊断机制；它们依赖于参数记忆或与问题关联较弱的外部资源。这常常导致通用化或与任务错位的设计方案。为弥合这一差距，我们提出了PRISM-DS，一个打通任务画像与技能检索之间闭环的框架。PRISM-DS采用一个画像器提取结构化的任务特征，这些特征作为LLM检索智能体的查询。随后，PRISM-DS在一个与分类体系对齐的知识库中进行搜索，该知识库包含从1,504个获奖（medal-winning）笔记本中提炼出的4,421个精选技能，并可选择性地使用网络工具。这些检索到的技能用于指导初始解决方案的生成。在分块细化阶段，检索会再次执行，通过结合任务的…（摘要在此处截断）

    arXiv:2612.27692v1 Announce Type: new  Abstract: Large language models (LLMs) have enabled automating end-to-end data-science pipelines, yet robust solutions still require aligning modeling choices with the data, the evaluation metrics, and task-specific challenges. Existing agents often lack explicit diagnostic mechanisms; instead, they rely on parametric memory or external resources that are weakly tied to the problem. This often results in generic or misaligned designs. To bridge this gap, we propose PRISM-DS, a framework that closes the loop between profiling and skill retrieval. PRISM-DS employs a profiler to extract structured task characteristics, which serve as queries for an LLM retrieval agent. PRISM-DS then searches a taxonomy-aligned knowledge base of 4,421 curated skills distilled from 1,504 medal-winning notebooks, with optional web tools. These retrieved skills guide initial solution generation. During block refinement, the retrieval is performed again by combining the t
    
[^262]: AutoDP：在异构嵌入式设备上自动化模型部署

    AutoDP: Automating Model Deployment on Heterogeneous Embedded Devices

    [https://arxiv.org/abs/2612.27689](https://arxiv.org/abs/2612.27689)

    AutoDP利用AI智能体分析算子与推理引擎的兼容性，自动将AI模型分割为算子片段并由多个推理引擎联合优化执行，实现了异构嵌入式设备上模型部署的全流程自动化。

    

    在嵌入式设备上部署开源AI模型时，我们发现模型的并非所有算子都能被异构嵌入式设备上的推理引擎完全支持。这种模型-引擎不匹配问题会导致严重的性能损失或额外的编程工作量。具体而言，模型推理要么需要回退到低效的CPU运行时，要么需要手动打补丁将必要但不受支持的算子注册到推理引擎中，这一过程费时费力且容易出错。为缓解这一实际问题，我们提出了AutoDP，旨在自动化整个嵌入式模型部署工作流程。为此，AutoDP自动将AI模型分割为算子片段，并利用多个推理引擎对这些片段进行联合优化与执行。特别地，AutoDP采用AI智能体分析算子与引擎之间的兼容性，并采用一种新颖的贪心跨引擎推理算法……

    arXiv:2612.27689v1 Announce Type: cross  Abstract: While deploying open-source AI models on embedded devices, we found that not all operators of the models are fully supported by inference engines on heterogeneous embedded devices. This model-engine mismatch issue results in either a substantial performance penalty or additional programming workload. Specifically, model inference needs to either fall back to inefficient CPU runtimes or require manual patches to register necessary yet unsupported operators into inference engines, which is labor-intensive and error-prone. To mitigate this practical issue, we present AutoDP1, which aims to automate the entire embedded model deployment workflow. To this end, AutoDP automatically partitions AI models into operator segments and leverages multiple inference engines to jointly optimize and execute the segments. In particular, AutoDP employs AI agents to analyze operator-engine compatibility and adopts a new greedy cross-engine inference algori
    
[^263]: 用于弹性AI-RAN推理的StruJEPA：结构掩码预测学习与预算感知部署

    StruJEPA for Elastic AI-RAN Inference: Structure-Masked Predictive Learning and Budget-Aware Deployment

    [https://arxiv.org/abs/2612.27688](https://arxiv.org/abs/2612.27688)

    提出StruJEPA弹性推理框架，将弹性子网视为完整模型的结构掩码视图，通过共享补全模块与层感知结构预测器进行预测学习，使AI-RAN中的紧凑子网能适应动态计算预算并近似完整模型的功能行为。

    

    在无线接入网（RAN）中部署人工智能（AI）需要能够适应动态计算预算，同时满足严格时延约束的推理模型。然而，现有的大多数AI-RAN研究聚焦于为固定模型架构优化任务精度，在很大程度上忽视了弹性部署的必要性。为解决这一局限，本文提出了一种结构掩码联合嵌入预测架构（StruJEPA），这是一种基于结构掩码预测学习的AI-RAN弹性推理框架。StruJEPA将每个弹性子网表述为完整模型的一种结构掩码视图。在训练过程中，共享补全模块为缺失组件提供可学习的表示，同时层感知结构预测器将这些共享表示映射为层特定的结构先验，使紧凑子网能够更好地近似完整模型的功能行为。

    arXiv:2612.27688v1 Announce Type: cross  Abstract: Deploying artificial intelligence (AI) in radio access networks (RANs) requires inference models that can adapt to dynamic computation budgets while meeting stringent latency constraints. However, most existing AI-RAN studies focus on optimizing task accuracy for fixed model architectures, largely overlooking the necessity of elastic deployment. To address this limitation, this paper proposes a structure-masked joint embedding predictive architecture (StruJEPA), an elastic inference framework based on structure-masked predictive learning for AI-RAN. StruJEPA formulates each elastic subnet as a structure-masked view of the full model. During training, a shared completion block provides learnable representations for the missing components, while a layer-aware structure predictor maps these shared representations to layer-specific structural priors, enabling compact subnets to better approximate the functional behavior of the full model. 
    
[^264]: 适配器复用带来什么：早期收益与源选择的代价

    What Adapter Reuse Buys: Early Gains and the Cost of Source Selection

    [https://arxiv.org/abs/2612.27687](https://arxiv.org/abs/2612.27687)

    该论文发现在冻结骨干网络的OFT持续学习中，用已训练适配器初始化新适配器相比恒等初始化可稳定带来3.97至5.96点的早期F1提升，但收益集中在训练最初阶段且依赖于源适配器的选择。

    

    我们隔离出持续任务获取中的一个决策：是从恒等初始化开始训练一个新的适配器，还是从先前训练好的适配器副本进行初始化。我们在正交微调（OFT）的设置下研究这一决策，使用冻结的主干网络、包含23个源适配器的适配器库，以及涵盖问答、分类、生成和编辑的12个Super-Natural Instructions任务。所有任务都被转化为文本到文本的预测形式，并使用小写化的空格分词F1（即词元精确率与召回率的调和平均数）将每个生成的输出与参考答案进行评分比较。我们在三个配对随机种子和八个验证检查点上，比较了恒等初始化（我们称之为冷训练）与六种复用策略。每种复用策略都使验证曲线的平均词元F1提升了3.97至5.96个点，且目标自助法置信区间均大于零。这种收益显著但短暂：总增益的58%至88%出现在第25步。

    arXiv:2612.27687v1 Announce Type: cross  Abstract: We isolate one decision in continual task acquisition: whether to train a new adapter from the identity initialization or initialize it from a copy of a previously trained adapter. We study this decision for Orthogonal Fine-Tuning (OFT) using a frozen backbone, a library of 23 source adapters, and 12 Super-Natural Instructions tasks spanning question answering, classification, generation, and editing. All tasks are cast as text-to-text prediction, and we score each generated output against its reference using lowercased whitespace-token F1, the harmonic mean of token precision and recall. We compare identity initialization, which we call cold training, with six reuse policies over three paired seeds and eight validation checkpoints. Every reuse policy improves mean validation-curve token F1 by 3.97-5.96 points, with target-bootstrap intervals above zero. The benefit is sharp but short-lived: 58-88% of the summed gain appears at step 25
    
[^265]: 一个用于阿尔茨海默病风险分析的模块化多智能体AI解释框架及因果关联研究

    A Modular Multi agent AI Explanation Framework and Causal Association Study for Risk Analysis of Alzheimer's Disease

    [https://arxiv.org/abs/2612.27684](https://arxiv.org/abs/2612.27684)

    该论文提出一个模块化多智能体AI解释框架，整合机器学习分类、可解释AI（XAI）因素识别和双重机器学习（DML）因果推断，实现阿尔茨海默病的风险预测、患者特异性决定因素分析及生活方式因素的因果关联评估。

    

    阿尔茨海默病（AD）是全球痴呆症的首要病因，也是一项重大的公共卫生挑战。机器学习（ML）可以实现强大的预测性能，但仅靠预测无法区分临床预测因子与潜在可干预改变的因素。我们开发了用于AD分类的机器学习模型，使用可解释人工智能（XAI）识别全局性和患者特异性的决定因素，使用双重机器学习（DML）评估生活方式的关联性，并将这些组件整合在一个模块化多智能体框架中。这项横断面研究分析了一个包含2,149名60至90岁个体的公开数据集，以二分类的AD诊断作为主要结局指标。使用AUROC、AUPRC、灵敏度、特异度、精确率、F1分数和准确率评估模型性能。风险因素分析包括LASSO、弹性网络（Elastic Net）、随机森林、梯度提升和SHAP方法。交叉拟合DML评估了协变量调整后的生活（方式因素与AD的关联）。

    arXiv:2612.27684v1 Announce Type: cross  Abstract: Alzheimer disease (AD) is the leading cause of dementia worldwide and a major public health challenge. Machine learning (ML) can achieve strong predictive performance, but prediction alone does not distinguish clinical predictors from potentially modifiable factors. We developed ML models for AD classification, identified global and patient specific determinants using explainable artificial intelligence (XAI), evaluated lifestyle associations using double machine learning (DML), and integrated these components within a modular multiagent framework. This cross sectional study analyzed a public dataset of 2,149 individuals aged 60 to 90 years with binary AD diagnosis as the primary outcome. Performance was evaluated using AUROC, AUPRC, sensitivity, specificity, precision, F1 score, and accuracy. Risk factor analyses included LASSO, Elastic Net, Random Forest, Gradient Boosting, and SHAP. Cross fitted DML evaluated covariate adjusted life
    
[^266]: TurboReflect：面向高效智能体反思的基础设施优化

    TurboReflect: Infrastructure Optimization for Efficient Agentic Reflection

    [https://arxiv.org/abs/2612.27680](https://arxiv.org/abs/2612.27680)

    TurboReflect提出了一种无需训练、与模型无关的系统，通过将整个反思程序作为一个整体单元加速，利用程序级上下文复用、KV缓存量化和局部性感知的预填充-解码分离，消除智能体反思中的冗余计算，显著降低推理成本。

    

    智能体反思通过在共享上下文上串联生成、反馈和精炼阶段来提高大语言模型的可靠性，但同时会使推理成本成倍增加。然而，高效的智能体反思面临两个相互耦合的挑战：推理引擎将每个阶段作为独立请求运行，导致共享上下文被冗余预填充；以及在KV缓存量化下加速冗余解码时，会产生依赖于部署的、针对该上下文的验证时间，这可能抵消其收益。我们提出了TurboReflect，这是一个无需训练、与模型无关的系统，它将每个反思程序作为一个整体单元进行加速。针对第一个挑战，程序级上下文复用从前序阶段的KV缓存中原地恢复每个后续阶段，KV缓存量化可容纳更多驻留上下文，而局部性感知的预填充-解码（P/D）分离则优先调度至持有各阶段上下文的实例……

    arXiv:2612.27680v1 Announce Type: cross  Abstract: Agentic reflection improves the reliability of large language models (LLMs) by chaining generation, feedback, and refinement stages over a shared context, while multiplying their inference cost. However, efficient agentic reflection faces two coupled challenges: inference engines run each stage as an independent request, causing redundant prefill of the shared context, and accelerating redundant decoding under KV cache quantization incurs deployment-dependent verification time over this context that can cancel its gains. We propose TurboReflect, a training-free, model-agnostic system that accelerates each reflection program as one unit. For the first challenge, program-level context reuse resumes each later stage from its predecessor's KV cache in place, KV cache quantization fits more resident contexts, and locality-aware prefill-decode (P/D) disaggregation favors the instance that holds each stage's context, within a relative decode-
    
[^267]: Pantin：从连续表示预测3D关节结构

    Pantin: Predicting 3D Articulations From Continuous Representations

    [https://arxiv.org/abs/2612.27679](https://arxiv.org/abs/2612.27679)

    提出了Pantin编码器，通过训练期间的对比学习目标仅从3D几何学习物体运动模式，在测试时无需视觉语言模型即可从单个静态形状完整预测出3D关节结构，包括关节部件的划分、关节类型及运动限制。

    

    从单个静态姿态预测物体的运动学是一个具有歧义性的问题。例如，静止的衣柜门既可能是滑动式也可能是旋转式。近期方法利用视觉语言模型（VLM）的语义知识来解决这种歧义，通过渲染视图来观察物体。在本文中，我们探究仅从3D几何中能够恢复多少关节结构信息。为此，我们提出了Pantin，一个仅在训练阶段通过同一物体两个姿态之间的对比学习目标来感知运动的编码器。两个共同移动的点会获得相似的特征，而两个部件之间的特征差异会随着它们之间关节数量的增加而增大。在测试阶段，Pantin仅从单个静态形状就能推导出物体的所有运动学属性：通过特征聚类恢复关节部件，从预测的螺旋场中读取关节信息，并从势垒函数中读取运动限制。

    arXiv:2612.27679v1 Announce Type: cross  Abstract: Predicting the kinematics of objects from a single static pose is an ambiguous problem. When it stands still, a closet door may slide or swing. Recent methods resolve this ambiguity with the semantic knowledge of Vision-Language Models (VLMs), which look at the objects through rendered views. In this paper, we ask how much of the articulated structure can be recovered from 3D geometry alone. To address this question, we present Pantin, an encoder that sees motion only during training, through a contrastive objective on two poses of the same object. Two points that move together get similar features, while the features of two parts drift apart with the number of joints between them. At test time, Pantin derives all the kinematic properties of an object from a single static shape. Features are clustered to recover the articulated parts, joints are read from a predicted twist field, and motion limits from a barrier function that can be pl
    
[^268]: 我的智能体把邮件发给对的人了吗？在脱敏的智能体日志中审计收件人

    Did My Agent Email the Right Person? Auditing Recipients in Redacted Agent Logs

    [https://arxiv.org/abs/2612.27678](https://arxiv.org/abs/2612.27678)

    该研究发现隐私脱敏后的智能体日志常常丢失核查收件人错误的关键证据，但利用“成功案例先查询目标联系人、出错案例则省略该步骤”的行为对比，可将错误收件人的审计检出率从2.5%大幅提升至99.3%。

    

    一个助手报告称它将一封邮件转发给了我们的同事Kofi，但在他的邮箱地址中使用了错误的姓氏。在这次运行中，一旦地址被替换为编号别名，错误收件人与更正后的收件人会产生完全相同的日志。我们研究经过隐私过滤的日志是否保留了足够的证据来核查智能体究竟联系了谁。通过重放WorkBench中1,409条存档的发送和转发记录，我们发现163次错误发送中有94次在所有允许的更正之后产生了完全相同的日志。基于查询记录的检查器在错误实际发生的历史中仅标记出2.5%的匹配错误。然而，将相同的错误地址插入到针对相同请求的成功历史中，这一比例可提升至99.3%。成功的智能体通常会先查询目标联系人，提供了错误智能体所遗漏的证据。这种对比在未脱敏的地址下依然存在。目录成员资格检查能够捕获WorkBench中的每一个错误。在AppWorld中，通过检查所请求的关系（此处摘要截断）……

    arXiv:2612.27678v1 Announce Type: cross  Abstract: An assistant reports that it forwarded an email to our colleague Kofi, but it used the wrong surname in his address. In this run, the wrong and corrected recipients produce identical logs once addresses are replaced with numbered aliases. We study whether privacy-filtered logs preserve enough evidence to check whom an agent contacted. Replaying 1,409 archived sends and forwards from WorkBench, we find that 94 of the 163 wrong sends have identical logs after every permitted correction. A lookup-based checker flags just 2.5% of matched mistakes in the histories where they occurred. Inserting those same wrong addresses into successful histories for the same requests raises this to 99.3%. Successful agents usually looked up the intended people, supplying evidence that mistaken agents omitted. The contrast persists with unredacted addresses. Directory membership catches every WorkBench mistake. In AppWorld, checking the requested relationsh
    
[^269]: PhysOne 1.0：面向物理基础模型的几何感知注意力与混合专家架构

    PhysOne 1.0: Geometry-Aware Attention and Mixture-of-Experts for Physics Foundation Model

    [https://arxiv.org/abs/2612.27674](https://arxiv.org/abs/2612.27674)

    PhysOne是一个跨工程领域的物理基础模型，通过几何感知的多尺度注意力机制共享几何表示，并结合混合专家架构针对不同物理任务进行专门变换，可统一处理飞机气动、车辆碰撞、超材料等多种仿真任务。

    

    跨工程领域训练单一神经模拟器十分困难，因为几何结构和控制方程在不同任务之间存在差异。我们提出了PhysOne，这是一种稀疏神经算子，它能够在不同领域之间共享几何表示，并使用专门的专家来处理依赖于物理的变换。连续编码器利用每个计算点的坐标以及可用的几何、材料、边界和运行条件数据来表示该点。多尺度注意力机制利用相对位置、朝向和邻域结构来捕捉点与点之间的相互作用。一个top-k路由器将局部特征与几何的全局摘要相结合，从而在每个点处选择合适的专家。共享专家和跨物理记忆将各个任务联系起来，而任务特定的解码器则恢复出具有不同物理含义和维度的物理场。我们在飞机空气动力学、车辆碰撞动力学、超材料等领域对该模型进行了评估。

    arXiv:2612.27674v1 Announce Type: cross  Abstract: Training a single neural simulator across engineering domains is difficult because both the geometry and the governing equations vary across tasks. We introduce PhysOne, a sparse neural operator that shares geometric representations across domains and uses specialized experts for physics-dependent transformations. A continuous encoder represents each computational point using its coordinates and the available geometric, material, boundary, and operating-condition data. Multiscale attention captures interactions between points using relative position, orientation, and neighborhood structure. A top-$k$ router combines local features with a global summary of the geometry to select experts at each point. A shared expert and cross-physics memory connect the tasks, while task-specific decoders recover fields with different physical meanings and dimensions. We evaluated the model in aircraft aerodynamics, vehicle crash dynamics, metamaterial 
    
[^270]: 基于视觉语言模型内部状态的零样本文档图像质量评估

    Zero-Shot Document Image Quality Assessment from a Vision-Language Model's Internal States

    [https://arxiv.org/abs/2612.27669](https://arxiv.org/abs/2612.27669)

    该论文提出一种零样本文档图像质量评估新方法：通过提取视觉语言模型在正常转录文档页面过程中产生的内部信号（逐词元置信度、图像注意力和逐层信号）来评估页面可读性，无需训练质量评估头、无需推理时标注、也无需提示模型评分。

    

    文档图像质量评估（DIQA）用于估计拍摄的文档页面的可读程度。现有方法直接对图像本身进行评分，包括基于像素的手工特征、基于标签训练的质量回归器，或者通过提示词让视觉语言模型（VLM）对图像进行评分。与对图像评分不同，我们让模型去阅读页面，并在其生成转录文本的过程中，利用模型自身的内部信号来判断该转录结果的可靠性。我们假设，一个仅被要求转录页面的VLM本身就已经编码了该页面的可读程度。一次正常的转录过程即可产生逐词元的输出置信度、图像注意力以及逐层信号，每种信号都被聚合为每张图像的一个分数，无需训练质量评估头，推理时无需标注，也无需提示模型进行评分。我们在SmartDocQA上进行评估，在一个小规模带标注的开发集上选择所有配置，并基于三个当前的开源权重阅读器构建可读性标签。池化……

    arXiv:2612.27669v1 Announce Type: cross  Abstract: Document Image Quality Assessment (DIQA) estimates how readable a captured document page is. Existing methods score the image itself, with handcrafted features from the pixels, a quality regressor trained on labels, or a vision-language model (VLM) prompted to rate the image. Instead of scoring the image, we ask the model to read the page and judge the reliability of that transcription from the model's own internal signals as it generates it. We hypothesize that a VLM asked simply to transcribe a page already encodes how readable that page is. One normal transcription pass yields per-token output confidence, image attention, and layer-wise signals, each reduced to one score per image, with no quality head trained, no labels at inference, and no rating prompted. We evaluate on SmartDocQA, choosing every configuration on a small labeled development split and building the readability label from three current open-weight readers. Pooling a
    
[^271]: 治理AI构建的评估系统：对audit-xls智能体技能的受控研究

    Governing an AI-Built Evaluation: A Controlled Study of the audit-xls Agent Skill

    [https://arxiv.org/abs/2612.27668](https://arxiv.org/abs/2612.27668)

    该论文提出了一种13阶段、协议驱动的方法论，在持续人类权威监督下治理AI构建的系统，并通过SKV-01受控评估验证了多层防御机制——各验证层均能发现前层遗漏的缺陷。

    

    随着AI编程智能体承担越来越多的实现工作，工程师的主要任务从编写代码转变为预先规定行为并证明其已被实现。本报告描述了一种13阶段、协议驱动的方法论，该方法将成熟的系统工程、验证与确认（V&V）以及实验控制应用于在持续人类权威监督下构建的AI系统，每次重大转换都需要提供证据和书面的人类授权。该方法论在SKV-01中得到演示，这是对Anthropic发布的财务电子表格审计技能（audit-xls）的一项受控评估。AI实现智能体构建了评估系统，包括单独实现的真值基准、经过变异测试的确定性评分器以及预算受控的沙箱。独立上下文的AI辅助审查、模拟运行时鉴定和实况测试各自发现了前几层遗漏的缺陷，包括一个……（原文摘要在此处截断）

    arXiv:2612.27668v1 Announce Type: new  Abstract: As AI coding agents take on more implementation work, the engineer's main task shifts from writing code to specifying behaviour in advance and demonstrating that it was achieved. This report describes a 13-stage, protocol-driven methodology that applies established systems-engineering, verification-and-validation and experimental controls to AI-built systems under continuous human authority, with evidence and written human authorization required at each major transition. The methodology is demonstrated in SKV-01, a controlled evaluation of Anthropic's published financial-spreadsheet auditing skill (audit-xls). An AI implementation agent built the evaluation system, including a separately implemented ground-truth oracle, mutation-tested deterministic scorers and a budget-controlled sandbox. Separate-context AI-assisted review, simulated runtime qualification and live testing each exposed defects that earlier layers had missed, including a
    
[^272]: MDOBench：一个面向多学科设计优化的编程基准测试

    MDOBench: A Coding Benchmark for Multidisciplinary Design Optimization

    [https://arxiv.org/abs/2612.27619](https://arxiv.org/abs/2612.27619)

    该论文提出了MDOBench，这是首个包含66个多学科设计优化问题的编程基准测试，用于评估大语言模型实现和求解中等至高维MDO问题的能力。

    

    多学科设计优化将数值优化应用于涉及多个学科的工程设计问题。具有中等至大量设计变量的MDO问题通过基于梯度的MDO工作流程来求解。实现这些工作流程需要编写三个组件：将设计变量映射到目标和约束的原始模型、计算目标梯度和约束雅可比矩阵的导数模型，以及整体的MDO求解算法。大语言模型可以帮助减少这种实现工作量，而这正是使用这些方法的一个关键瓶颈。然而，目前尚无现有基准测试能够检验大语言模型在实现和求解广泛的中等至高维MDO问题方面的能力。我们提出了MDOBench，这是一个由66个MDO问题组成的基准测试，采用无LLM的测试框架，通过基于开源工具的参考实现来评估模型提交的代码。

    arXiv:2612.27619v1 Announce Type: new  Abstract: Multidisciplinary design optimization (MDO) applies numerical optimization to engineering design problems that involve multiple disciplines. MDO problems with moderate to large numbers of design variables are solved using gradient-based MDO workflows. Implementing these workflows requires coding three components: the primal model mapping design variables to the objective and constraints, the derivative model computing the objective gradient and constraint Jacobian, and the overall MDO solution algorithm. Large language models (LLMs) can help reduce this implementation effort, which is a critical bottleneck in the use of these methods. However, no existing benchmark tests LLMs on their ability to implement and solve a broad suite of moderate- to high-dimensional MDO problems. We introduce MDOBench, a benchmark consisting of 66 MDO problems with an LLM-free harness that evaluates submissions using reference implementations that draw on ope
    
[^273]: Kronecker预处理器的在线子空间追踪：部分刷新SOAP与低秩耦合KL-Shampoo

    Online Subspace Tracking for Kronecker Preconditioners: Partial-Refresh SOAP and Low-Rank Coupled KL-Shampoo

    [https://arxiv.org/abs/2612.27616](https://arxiv.org/abs/2612.27616)

    该论文提出通过在线追踪特征子空间的方式复用上一次的特征基（从完整基、主导特征子空间到低秩草图），大幅降低SOAP和KL-Shampoo等Kronecker预条件优化器的基更新开销，同时保持接近原有基线的性能。

    

    Kronecker因子化优化器（如SOAP和KL-Shampoo）在语言模型上相比AdamW能达到更低的每token损失，但随着网络层变宽，保持其Kronecker因子的特征基不断更新变得代价高昂。由于这些因子是梯度统计量的滑动平均且漂移缓慢，每次刷新都可以从上一次的基出发，正如实际的SOAP实现已经采用的做法。我们探究这种复用能够延伸到何种程度：从完整基，到其主导特征子空间，再到低秩草图（sketch）。SOAP在旋转后的基中保存Adam的动量，因此每次基变化都必须传输这些动量；而耦合KL-Shampoo在参数坐标中保存动量，仅使用基来构建白化器。在124M和417M参数规模的FineWeb-Edu预训练中，我们首先确认了基线结果：单侧SOAP在417M参数下与调优后的双侧SOAP在0.003 nats范围内表现相当，同时优化器状态字节数减少68%，优化器耗时降低6.5倍。ProcrustesSOAP仅刷新主导特征面板……（摘要此处截断）

    arXiv:2612.27616v1 Announce Type: cross  Abstract: Kronecker-factored optimizers such as SOAP and KL-Shampoo reach lower loss per token than AdamW on language models, but keeping the eigenbases of their Kronecker factors current becomes expensive as layers widen. Because the factors are running averages of gradient statistics and drift slowly, each refresh can start from the previous basis, as practical SOAP already does. We ask how far this reuse extends: from a full basis, to its leading eigenspace, to a low-rank sketch. SOAP keeps Adam's moments in the rotated basis, so every basis change must transport them; coupled KL-Shampoo keeps moments in parameter coordinates and uses the basis only to build whiteners. In FineWeb-Edu pretraining at 124M and 417M parameters, we first confirm the baseline: one-sided SOAP matches tuned two-sided SOAP within 0.003 nats at 417M with 68% fewer optimizer-state bytes and 6.5x lower optimizer time. ProcrustesSOAP, which refreshes only a leading panel 
    
[^274]: 揭示低秩压缩的智能体能力代价

    Uncovering the Agentic Cost of Low-Rank Compression

    [https://arxiv.org/abs/2612.27611](https://arxiv.org/abs/2612.27611)

    本文提出 LACE 评估框架，系统揭示低秩压缩会显著损害 LLM 智能体的五项能力（尤其是长上下文理解与交互式真实应用），其根源在于压缩后的智能体无法复用交互历史信息并重复失败动作。

    

    低秩分解降低了大型语言模型（LLM）智能体每次调用所需的计算量与内存，但其对智能体能力的影响仍鲜为人知。我们提出 LACE，以系统评估低秩分解对五项智能体能力的影响——工作流生成、工具使用、复杂指令遵循、长上下文理解以及交互式真实世界应用。通过多种低秩分解方法的实验表明，这些方法会损害所评估的智能体能力，其中在我们的长上下文理解和交互式真实世界应用基准上出现了显著的分数下降。为探究这些性能下降，我们比较了完整模型与压缩模型在多轮任务执行过程中的行为，发现压缩后的智能体无法复用交互历史中已有的相关信息，并且尽管收到错误反馈，仍会重复失败的操作……

    arXiv:2612.27611v1 Announce Type: new  Abstract: Low-rank factorization reduces the per-call computation and memory required by large language model (LLM) agents, but its effects on agentic capabilities remain poorly understood. We introduce LACE to systematically evaluate how low-rank factorization affects five agentic capabilities---workflow generation, tool use, complex instruction following, long-context understanding, and interactive real-world application. Experiments with several low-rank factorization methods show that they degrade the evaluated agentic capabilities, with substantial score drops on our long-context understanding and interactive real-world application benchmarks. To investigate these performance drops, we compare the behavior of full and compressed models during multi-turn task execution and find that compressed agents fail to reuse relevant information already available in their interaction history and repeat unsuccessful actions despite error feedback from the
    
[^275]: LR-AI：评估从检索到阅读清单的端到端大语言模型流水线在系统综述中的应用

    LR-AI: Evaluating an End-to-End LLM Pipeline from Search to Reading List for Systematic Reviews

    [https://arxiv.org/abs/2612.27586](https://arxiv.org/abs/2612.27586)

    LR-AI是一个端到端开放流水线，能根据综述主题自动生成检索式、检索学术数据库、用LLM筛选论文并追踪引文关系，生成最多300篇的排序阅读清单，在五个领域的已发表综述评估中找回了92%的原始纳入研究，远超弱基线方法的39%。

    

    系统综述中的检索与筛选过程可能耗费数百个工时。以往针对这项工作的大语言模型（LLM）评估，大多只在固定的论文集合上测试筛选环节，而非测试从研究问题到阅读清单的完整路径。我们提出了LR-AI，一个开放流水线：它从综述的主题以及（若有的话）研究问题和纳入标准出发，自行撰写检索式；它检索学术数据库，用LLM筛选论文，追踪参考文献与引用文献，并返回一个最多包含300篇论文的排序阅读清单。我们以网络安全、软件工程、医学、精神病学和神经科学领域的五篇已发表综述为基准进行评估，将这些综述作者纳入的475项研究作为答案标准。LR-AI找回了其中92%的研究，并将66%纳入其清单；相比之下，一个仅对数据库检索结果排序、不使用LLM筛选和引文追踪的弱基线方法（清单上限相同）仅达到39%。

    arXiv:2612.27586v1 Announce Type: cross  Abstract: Searching and screening procedures in a systematic review can take hundreds of person-hours. Most evaluations of large language models (LLMs) for this work test screening on a fixed set of papers, not the whole path from a research question to a reading list. We present LR-AI, an open pipeline that starts from a review's topic and, if any, its questions and eligibility criteria, and writes its own search queries. It searches scholarly databases, screens papers with an LLM, follows references and citing papers, and returns a ranked reading list of at most 300 papers. We evaluate it against five published reviews in cybersecurity, software engineering, medicine, psychiatry and neuroscience, using the 475 studies their authors included as the answer key. LR-AI finds 92% of these studies and places 66% in its lists, against 39% for a weak baseline that ranks the database results without LLM screening or citation searching, in lists capped 
    
[^276]: 撕裂、过期或暴露：当维基百科编辑延迟到达或被撤销时，向量索引呈现了什么

    Torn, Stale, or Exposed: What Vector Indexes Show When Wikipedia Edits Arrive Late or Are Undone

    [https://arxiv.org/abs/2612.27585](https://arxiv.org/abs/2612.27585)

    该论文通过重放535篇维基百科文章的12万余次真实修订，量化了RAG向量索引在编辑延迟、重复或乱序到达时出现“撕裂页”“过期页”和“暴露编辑”错误的程度，并证明按编辑顺序原子化应用完整修订可使99%以上的随机读取返回正确页面，同时将修订保留10分钟可把已撤销编辑被暴露的比例从90.8%降至53.9%。

    

    检索增强生成（RAG）系统依靠存储在向量索引中的文本块来回答问题。当文档的修订版本延迟、重复或乱序到达索引时，读者可能会看到混合了两个修订版本的“撕裂”页面、较旧的“过期”页面，或是被后续编辑撤销却已被暴露的编辑。我们通过模拟延迟重放了535篇维基百科文章的120,186次真实修订，并对照真实历史检查Qdrant向量数据库所存储的内容，在最初的1GB文本上测量错误页面，存储规模最多达10GB。按位置覆盖文本块，或按修订完成处理的顺序删除旧文本块，会导致页面持续处于错误状态。按编辑顺序应用完整的修订版本，可使超过99%的随机时刻读取显示正确页面，其中几乎所有剩余错误都由被撤销的编辑引起。将每个修订版本保留10分钟，可将曾经被提供服务的已撤销修订比例从90.8%降至53.9%，但其总服务内容中仍有99.4%……（摘要在此处截断）

    arXiv:2612.27585v1 Announce Type: cross  Abstract: A retrieval-augmented generation (RAG) system answers questions from passages, called chunks, stored in a vector index. When a document's revisions reach the index late, twice or out of order, readers may see a torn page that mixes two revisions, an older, stale page, or an exposed edit that a later edit undoes. We replay 120,186 real revisions of 535 Wikipedia articles with simulated delays and check what a Qdrant vector database holds against the true history, measuring wrong pages on the first 1GB of text, and storage up to 10 GB. Overwriting chunks by position, or deleting old chunks in the order revisions finish processing, leaves pages that stay wrong. Applying whole revisions in edit order shows the right page in over 99% of reads at random times, and undone edits cause nearly all remaining errors. Holding each revision for 10 minutes cuts the share of undone revisions ever served from 90.8% to 53.9%, yet 99.4% of their total se
    
[^277]: 从声明到语境：全面的信息验证需要语境信号

    From Claims to Context: Holistic Information Verification Requires Contextual Signals

    [https://arxiv.org/abs/2612.27575](https://arxiv.org/abs/2612.27575)

    论文提出，在生成式AI时代，自动事实核查应超越以声明为中心的范式，将时间基础、来源归因和网络位置等语境信号纳入信息验证过程，以应对内容真实性信号被侵蚀的挑战。

    

    生成式人工智能极大地降低了生成内部连贯且语义上看似合理内容的成本，侵蚀了自动事实核查历来所依赖的判别性信号。我们认为，该领域以声明为中心的默认范式对于现代在线环境而言日益失准。声明及其所检索证据所处的语境——包括其时间基础、来源归因以及在互联网网络中的位置——承载着内容本身所不具备的信息。因此，自动系统在信息验证过程中应同时考虑声明本身和语境信号。我们从四个论点展开这一立场：首先，机器学习方法应考虑信息验证固有的时间特性，即验证过程受验证时刻可用证据的限制；其次，我们论证语境信号总体上是有用的……

    arXiv:2612.27575v1 Announce Type: new  Abstract: Generative AI has dramatically lowered the cost of producing content that is internally coherent and semantically plausible, eroding the discriminative signals on which automated fact-checking has historically relied. We argue that the field's claim-centric default is increasingly mis-calibrated for modern online environments. The context surrounding a claim and its retrieved evidence which includes their temporal grounding, source attribution, and position within web networks, carries information that content alone does not. Therefore, automated systems should consider both the claim itself and contextual signals during information verification. We develop this position along four arguments: first, that (1) machine learning methods should consider the inherent temporal nature of information verification, a process limited by available evidence at the moment of verification. We then argue that contextual signals are useful, (2) broadly, 
    
[^278]: 通过碰撞分离与阶段感知量化残差为生成式检索实现区分性语义ID

    Distinct Semantic IDs for Generative Retrieval via Collision Separation with Stage-Aware Quantized Residuals

    [https://arxiv.org/abs/2612.27569](https://arxiv.org/abs/2612.27569)

    提出DSCS碰撞分离训练目标与SAQR阶段感知量化残差方法，使RQ-VAE在减少语义ID碰撞的同时保持重构质量和检索性能。

    

    生成式检索和推荐模型通过解码语义ID（SID）进行检索，SID是由残差量化自编码器（RQ-VAE）生成的短代码序列。RQ-VAE可能将相同的SID分配给多个物品，包括训练期间未见过的物品。这些碰撞会严重损害检索性能，因为即使生成了正确的SID，也无法识别出目标物品。我们提出了直接SID碰撞分离（DSCS），这是一种RQ-VAE训练目标，用于推开共享同一SID的物品的编码表示。在原始路径上以较高强度使用时，DSCS能减少碰撞，但在大多数物品目录上会降低重构质量和检索性能。在检索性能下降的地方，正确的SID被生成的频率降低。一种可能的解释是，碰撞损失移动了物品的编码表示，而码本在两次重新拟合之间保持固定。因此，我们提出了阶段感知量化残差（SAQR），其中每个码本通过梯度从其自身的残差中学习并因此移动……

    arXiv:2612.27569v1 Announce Type: cross  Abstract: Generative retrieval and recommendation models decode semantic IDs (SIDs), short code sequences produced by a residual-quantized autoencoder (RQ-VAE). An RQ-VAE can assign the same SID to several items, including items unseen during training. These collisions can substantially hurt retrieval, because even a correctly generated SID cannot identify the intended item. We propose Direct SID Collision Separation (DSCS), an RQ-VAE training objective that pushes apart the encodings of items sharing an SID. At high strength on the original path, DSCS reduces collisions but lowers reconstruction quality and retrieval on most catalogs. Where retrieval falls, the right SID is generated less often. One possible explanation is that the collision loss moves item encodings while the codebooks stay fixed between refits. We therefore propose Stage-Aware Quantized Residuals (SAQR), where each codebook learns by gradient from its own residual and so move
    
[^279]: 人工非神经元网络（AN3）

    Artificial Non-Neuronal Networks (AN3)

    [https://arxiv.org/abs/2612.27568](https://arxiv.org/abs/2612.27568)

    本文提出了一种受细菌基因调控网络启发的新型AI架构——人工非神经元网络（AN3），通过异构计算节点、动态调控、时间记忆和进化学习机制，以紧凑的网络结构和较少的参数实现了高计算表达能力和有限数据下的有效学习。

    

    人工智能的发展主要围绕受神经元信息处理启发的计算架构。然而，生物智能也出现在没有神经系统的生物体中，这为人工计算提供了替代性原理。本文介绍了人工非神经元网络（AN3），这是一种受细菌基因调控网络启发的新型人工智能架构。AN3融合了异构计算与调控节点、计算交互的动态调节、时间记忆以及进化学习等机制。这些机制使紧凑的网络架构具备高计算表达能力、情境感知的信息处理能力，并能从有限的训练数据中有效学习。初步实验表明，AN3能够利用参数相对较少的紧凑网络来逼近非线性函数并泛化到未见过的输入。除了这些初步验证之外……

    arXiv:2612.27568v1 Announce Type: cross  Abstract: Artificial intelligence has largely evolved around computational architectures inspired by neuronal information processing. However, biological intelligence also emerges in organisms without nervous systems, offering alternative principles for artificial computation. This paper introduces Artificial Non-Neuronal Networks (AN3), a new AI architecture inspired by bacterial gene regulatory networks. AN3 incorporates heterogeneous computing and regulatory nodes, dynamic modulation of computational interactions, temporal memory, and evolutionary learning. These mechanisms enable high computational expressivity with compact network architectures, context-aware information processing, and effective learning from limited training data. Initial experiments demonstrate the ability of AN3 to approximate nonlinear functions and generalize to unseen inputs using compact networks with relatively few trainable parameters. Beyond these initial demonst
    
[^280]: 一种面向AI驱动知识抽取的领域专用文献语料库自动化多源构建框架

    An Automated Multi-Source Framework for Constructing Domain-Specific Literature Corpora for AI-Driven Knowledge Extraction

    [https://arxiv.org/abs/2612.27564](https://arxiv.org/abs/2612.27564)

    该论文提出了一个开放、模块化的自动化多源流水线，通过透明评分和级联PDF解析机制从Crossref、arXiv、PubMed和OpenAlex构建领域专用全文语料库，在癌症药物递送案例中实现了高互补性的文献获取（95%相关记录仅存在于单一数据源中）。

    

    基于文献的AI系统——从检索增强生成到自动化知识策展——都依赖于其文献获取阶段，然而这一阶段却很少被明确规定或加以衡量。我们提出了一个开放、模块化的流水线，用于构建领域专用的全文语料库，并在每个阶段报告可量化的指标。来自十个模板族的锚定查询被发送至Crossref、arXiv、PubMed和OpenAlex四个数据源。记录经过去重处理，由一个透明的领域加权词法函数进行评分，然后传递给一个级联解析器，该解析器依次查询五个开放获取位置，直到检索到有效的PDF为止。将该流水线应用于癌症药物递送中的纳米颗粒-膜相互作用研究（每个数据源各500次查询），流水线将42,918条原始记录缩减为5,863条相关记录和1,229份经验证的PDF。各数据源被证明具有互补性：95%的相关记录仅出现在单一数据源中，且没有任何单一数据源的供给量超过41%。总获取率为21.0%（摘要原文在此处截断）。

    arXiv:2612.27564v1 Announce Type: cross  Abstract: Literature-grounded AI systems, from retrieval-augmented generation to automated curation, depend on their acquisition stage, yet this stage is rarely specified or measured. We present an open, modular pipeline that builds a domain-specific full-text corpus and reports measurable metrics at every stage. Anchored queries from ten template families are issued to Crossref, arXiv, PubMed, and OpenAlex. Records are deduplicated, scored by a transparent domain-weighted lexical function, and passed to a cascading resolver that queries five open-access locations until a valid PDF is retrieved. Applied to nanoparticle-membrane interaction in cancer drug delivery with 500 queries per source, the pipeline reduced 42,918 raw records to 5,863 relevant records and 1,229 validated PDFs. Sources proved complementary: 95% of relevant records appeared in only one source, with no single source supplying over 41%. The total acquisition yield of 21.0% fact
    
[^281]: Refit：基于大语言模型的MAPF算法对新智能体模型的自动适配

    Refit: LLM-Driven Adaptation of MAPF Algorithms to New Agent Models

    [https://arxiv.org/abs/2612.27557](https://arxiv.org/abs/2612.27557)

    本文提出Refit框架，利用大语言模型在固定进化循环中自动编写MAPF算法中留空的决策函数，从而无需人工修改即可将传统MAPF算法自动适配到占据多个单元格、转弯扫格的仓库机器人等新智能体模型。

    

    多智能体路径规划（MAPF）算法通常假设智能体只占据一个单元格，而仓库机器人则大小各异，会占据多个单元格，并在转弯时扫过相邻单元格。迄今为止，每一种新的智能体模型都需要人工手动调整算法。在本文中，我们提出了Refit，它可以自动化这一适配过程：给定一个MAPF算法的实现（其中留有一个待编写的决策函数）以及描述智能体的代码，大语言模型（LLM）在一个固定的进化循环中编写该决策函数。原则上，Refit可以应用于任何其决策由这样一个函数做出的MAPF算法，以及任何由代码描述的智能体模型和机队，并且它编写的函数能够利用原始算法所忽略的智能体属性，例如智能体的大小。我们将Refit应用于多种MAPF算法和仓库智能体模型，其中一个智能体模型在开发过程中被刻意保留未使用。在所有测试设置中，它生成的最佳规划器均表现匹敌（原文在此处截断）。

    arXiv:2612.27557v1 Announce Type: new  Abstract: Multi-agent path finding (MAPF) algorithms assume agents that occupy one cell, whereas warehouse robots differ in size, occupy several cells and sweep cells as they turn. So far, each new agent model has required adapting the algorithms by hand. In this paper, we present Refit, which automates this adaptation: given an implementation of a MAPF algorithm with one decision function left open and code that models the agents, a large language model (LLM) writes that function inside a fixed evolutionary loop. Refit can in principle build on any MAPF algorithm whose decisions are made by such a function and on any agent model and fleet that the code describes, and the functions it writes can exploit properties of the agents, such as their sizes, that the original algorithm ignores. We applied Refit to several MAPF algorithms and warehouse agent models, one of them held out during development. In every setting, the best planner it produced matc
    
[^282]: acumen：优化针对特定软件包的智能体技能

    acumen: optimizing package-specific agentic skills

    [https://arxiv.org/abs/2612.27552](https://arxiv.org/abs/2612.27552)

    该论文提出acumen框架，通过跨智能体模型的迭代定量评估来开发和优化面向特定软件包的智能体技能，并将其成功应用于Python富集分析包decoupler。

    

    通用编程智能体可以利用书面指令（即智能体技能）来获取特定软件包的知识，而无需修改模型参数。然而，目前尚不清楚大多数现有技能能否提升智能体在相关任务上的表现，甚至不清楚智能体是否决定加载这些技能。本研究提出了acumen，一个通过跨智能体模型的迭代定量评估来开发和优化特定软件包技能的框架。acumen在精心策划的任务上测量任务成功率、技能加载情况和执行成本，并利用智能体失败的反馈迭代地改进指令，还可选地辅以维基风格的长期记忆。表现最佳的版本通过验证任务选出，在保留的测试实例上进行评估，并可随软件包一同分发。我们将acumen应用于decoupler——一个用于组学数据富集分析的Python软件包。我们使用Claude Fable 5.1独立生成并优化了技能（摘要原文在此处不完整）。

    arXiv:2612.27552v1 Announce Type: new  Abstract: General-purpose coding agents can use written instructions (agent skills) to acquire package-specific knowledge without modifying model parameters. It remains unclear whether most available skills improve agent performance on relevant tasks or whether agents even decide to load them. Here, we introduce acumen, a framework for developing and optimizing package-specific skills through iterative, quantitative evaluation across agent models. acumen measures task success, skill loading, and execution cost on curated tasks and iteratively refines instructions using feedback from agent failures, optionally supported by wiki-style long-term memory. The best-performing version is selected using validation tasks, evaluated on held-out test instances, and can be distributed with the package. We applied acumen to decoupler, a Python package for enrichment analysis of omics data. We generated and optimized skills independently using Claude Fable 5.1 
    
[^283]: 使用大语言模型智能体发现社会公益开源软件：一个精选数据集

    Discovering Open Source Software for Social Good with LLM Agents: A Curated Dataset

    [https://arxiv.org/abs/2612.27548](https://arxiv.org/abs/2612.27548)

    本文提出一种基于大语言模型智能体的自动化流水线，用于从GitHub大规模发现并标注社会公益开源软件项目，对已知项目的识别率达93%，并经人工审查确认了450个新项目，从而构建了一个精选数据集。

    

    社会公益开源软件项目旨在应对医疗健康、教育和社区安全等社会挑战。近期研究表明，OSS4SG社区比传统开源软件社区更能留住贡献者，但这些发现依赖于来自两个提名制目录的同一批437个项目。扩充这一数据集需要判断每个候选项目的社会目的和预期受益者，这是一项无法规模化的人工任务。我们提出了一种自动化流水线，其中大语言模型智能体对每个代码仓库进行调查，判断其是否属于OSS4SG项目，分配可持续发展目标（SDG）标签，并记录相关证据。我们在已知的OSS4SG项目上对该流水线进行评估，并将其应用于从GitHub挖掘的10,000个项目。该流水线识别出93%的已知OSS4SG项目，并恢复了其中77%的SDG标签（精确率为22%）。人工审查确认了450个新的OSS4SG项目。在流水线接受的166个项目中……

    arXiv:2612.27548v1 Announce Type: cross  Abstract: Open Source Software for Social Good (OSS4SG) projects address societal challenges such as healthcare, education, and community safety. Recent studies show that OSS4SG communities retain contributors better than conventional OSS, but these findings rest on the same 437 projects from two nomination-based directories. Expanding this set requires judging each candidate's social purpose and intended beneficiaries, a manual task that does not scale.   We propose an automated pipeline in which large language model (LLM) agents investigate each repository, decide whether it is OSS4SG, assign Sustainable Development Goal (SDG) labels, and record the evidence. We evaluate it on known OSS4SG projects and apply it to 10,000 projects mined from GitHub.   The pipeline identifies 93% of known OSS4SG projects and recovers 77% of their SDG labels (22% precision). Manual review confirms 450 new OSS4SG projects. Among the 166 pipeline-accepted projects 
    
[^284]: 利用小型语言模型实现患者结局分析的移动化

    Mobilizing Patient Outcome Analysis by Small Language Models

    [https://arxiv.org/abs/2612.27546](https://arxiv.org/abs/2612.27546)

    该研究提出任务感知的临床证据选择流程，将患者病历上下文减少63–91%，使三个4B小型语言模型在保持甚至提升预测性能的同时，大幅降低移动端临床推理的内存、延迟与能耗。

    

    小型语言模型为隐私保护且资源高效的移动健康系统提供了有前景的基础，但处理冗长的临床记录仍会带来可观的内存、延迟和能耗成本。我们开发并评估了一种高效的临床推理流程，在保留与患者结局相关信息的同时减少患者病历的上下文长度。针对死亡率、30天再入院和ICU住院时长预测任务，我们比较了全文处理、基于位置的首尾截断以及任务感知的临床证据选择三种方法。该系统采用三个4B参数的小型语言模型，在零样本提示、上下文示例和监督微调三种设置下进行评估，并联合测量预测性能、保留上下文长度、端到端推理延迟、吞吐量、峰值内存和GPU能耗。我们的任务感知选择方法将病历上下文减少63–91%，显著降低了推理峰值内存，并改善了（预测性能，原文摘要在此处截断）。

    arXiv:2612.27546v1 Announce Type: cross  Abstract: Small language models (SLMs) offer a promising foundation for privacy-preserving and resource-efficient mobile health systems, but processing lengthy clinical records can still impose substantial memory, latency, and energy costs. We develop and evaluate an efficient clinical inference pipeline that reduces the amount of patient-note context while preserving information relevant to patient outcomes. We compare full-note processing, position-based head-tail truncation, and task-aware clinical evidence selection for mortality, 30-day readmission, and ICU length-of-stay predictions. The system leverages three 4B SLMs under zero-shot prompting, in-context demonstrations, and supervised fine-tuning and jointly measures predictive performance, retained context, end-to-end inference latency, throughput, peak memory, and GPU energy. Our task-aware selection reduces note context by 63-91%, substantially reduces peak inference memory, and improv
    
[^285]: ULoC：因果统一阶梯的稀疏基础模型

    ULoC: A Sparse Foundation Model for the Unified Ladder of Causation

    [https://arxiv.org/abs/2612.27545](https://arxiv.org/abs/2612.27545)

    ULoC是一个在合成因果模型上训练的稀疏基础模型，能在单一预训练网络中统一完成从因果图发现、观测预测、干预、数据融合到个体反事实的全层级因果任务。

    

    实践者通常希望从表格数据中回答三类问题：基于已观察到的情况将会发生什么（关联）；如果我们通过改变某个变量的取值进行干预，将会发生什么（干预）；以及对于一个个体，如果当初做出不同的选择，原本会发生什么（反事实）。我们提出了ULoC（因果统一阶梯），这是一个在合成结构因果模型和公开数据集上训练的先验数据拟合网络。ULoC能够在单一预训练网络中支持因果图发现、观测预测、干预、观测数据与实验数据的融合，以及个体反事实推断。该架构将稀疏行注意力与诱导列注意力相结合，以处理宽表和高表，这是现实世界应用中的一个重要考量。

    arXiv:2612.27545v1 Announce Type: cross  Abstract: Practitioners are typically interested in answering three types of questions from tabular data: what will happen given what we have observed (association), what will happen if we intervene by changing the value of a variable (intervention), and what would have happened to an individual had some different set of choices been taken (counterfactuals).   We present ULoC (Unified Ladder of Causation), a prior-data fitted network trained on synthetic structural causal models and public datasets. ULoC supports causal graph discovery, observational prediction, interventions, fusion of observational and experimental data, and individual counterfactuals in a single pretrained network. The architecture combines sparse row attention with induced column attention to process wide and tall tables, an important real-world consideration.
    
[^286]: 有限字母表策略评估中冻结记录策略的代价

    The Cost of Freezing the Logging Policy in Finite-Alphabet Policy Evaluation

    [https://arxiv.org/abs/2612.27533](https://arxiv.org/abs/2612.27533)

    该论文刻画了有限字母表策略评估中冻结记录策略的代价，给出了无偏估计策略价值差异所需标签符号数的匹配最坏情况界，并证明对记录策略进行微小重设计（重分配至多1/512的占用质量）即可将所需符号数从随稀有分支数线性增长（如2b+3）降至全局最小值五，显著降低最坏情况方差。

    

    在完整记录下最小化方差的策略，当只有简短的标签留存至奖励到达时，其使用代价可能任意高。对于动力学已知且结果完整合并的有限马尔可夫决策过程，我们确定了无偏估计策略价值差异所需的标签符号数量。匹配的最坏情况界将精度代价与一个随最大绝对分数呈双重对数增长的额外代价分离开来，而采样上的微小改变即可消除后者。在具有b个稀有分支的两步问题族中，最优的完整记录策略在相对方差容差1/64下恰好需要2b+3个符号；重新分配至多1/512的占用质量即可达到全局最小值五。在130次数值比较中，重新设计在四个符号下将最坏情况方差的中位数降低了3.19%，并在该容差下于七个案例中节省了一个比特。在64,000个随机化实验的重放中……（摘要在此处截断）

    arXiv:2612.27533v1 Announce Type: new  Abstract: A policy that minimizes variance with complete records can be arbitrarily costly to use when only a short tag survives until the reward arrives. We determine how many tag symbols suffice to estimate a policy value difference without bias in finite Markov decision processes with known dynamics and complete, pooled outcomes. Matching worst-case bounds separate the cost of precision from an additional cost that grows doubly logarithmically with the largest absolute score. A small change in sampling removes the latter cost. In a two-step family with b rare branches, the optimal full-record policy requires exactly 2b + 3 symbols at relative variance tolerance 1/64. Redistributing at most 1/512 of the occupancy mass achieves the global minimum of five. Across 130 numerical comparisons, redesign reduced worst-case variance by a median of 3.19% at four symbols and saved one bit in seven cases at that tolerance. In a replay of 64,000 randomized e
    
[^287]: Penro Loop：有限上下文窗口内的无尽攀升

    Penro Loop: The Endless Ascent Inside a Finite Context Window

    [https://arxiv.org/abs/2612.27532](https://arxiv.org/abs/2612.27532)

    Penro Loop是一种无需训练的上下文自管理方法，让智能体模型自主决定何时整理上下文、保留哪些内容，并通过多级摘要目录按需召回原文，从而在削减推理成本的同时提升多轮任务的准确率。

    

    在标准智能体循环中，上下文会随任务推进而持续增长。即使使用前缀KV缓存，反复读取不断扩大的历史记录也会产生高昂的推理成本。扩大上下文窗口只是推迟了容量耗尽的时刻，而将较长的历史压缩为有限的摘要则可能丢失关键细节。此外，无关或已被取代的历史信息可能会干扰推理，因此更长的上下文并不一定带来质量提升。我们提出Penro Loop，一种无需训练的上下文自管理方法，使执行任务的模型能够将任务语义与推理成本相结合，自主决定何时整理上下文、保留哪些内容，以及何时通过多级摘要目录召回原文。在我们的两个主要模型上，Penro Loop将128K上下文下的多轮数据分析总准确率从69.0%提升至70.3%，同时降低19%的成本，并提高了平均多阶段软件工程任务的表现（原文在此处截断）。

    arXiv:2612.27532v1 Announce Type: cross  Abstract: In a standard agent loop, context grows continuously as a task progresses. Even with prefix KV caching, repeatedly reading an expanding history incurs steep inference cost. Enlarging the context window only postpones capacity exhaustion, while compressing longer histories into a bounded summary risks losing critical details. Moreover, irrelevant or superseded history can interfere with reasoning, so a longer context does not necessarily improve quality.   We introduce Penro Loop, a training-free context self-management method enabling the task-executing model to combine task semantics with inference cost, autonomously deciding when to organize context, what to retain, and when to recall original text via a multi-level summary directory.   Across our two primary models, Penro Loop raises aggregate multi-turn data-analysis accuracy at 128K from 69.0% to 70.3% while cutting cost by 19%, and lifts average multi-stage software engineering s
    
[^288]: 超越以对象为中心的解释：视觉语言模型中空间推理的机制视角

    Beyond Object-Centric Explanations: A Mechanistic View of Spatial Reasoning in Vision-Language Models

    [https://arxiv.org/abs/2612.27517](https://arxiv.org/abs/2612.27517)

    该研究揭示了视觉语言模型执行空间推理的内部机制——背景标记交互提供空间上下文并由稀疏专门化注意力头读取，据此可仅让2.4-19.6%的注意力头访问视觉信息，将视觉KV缓存削减至不到30%而不损失准确率。

    

    我们深入探究视觉语言模型（VLMs）的内部工作机制，并对其如何执行空间推理这一基础却鲜为人理解的能力提供了机制层面的解释。基于这些洞察，我们逐个注意力头地控制模型所能看到的图像范围，将视觉KV缓存削减至完整大小的不到30%而不损失准确率。通过对位置编码和注意力流进行区域级干预，我们揭示了目标对象位置编码与背景标记交互在视觉编码器（VE）和大语言模型（LLM）中的不同贡献。背景标记之间的交互提供了推理所需的空间上下文，而LLM通过稀疏的、专门化的注意力头读取这些信息。在不同的VLMs中，将选定的2.4-19.6%的注意力头限制为仅能看到背景或仅能看到目标对象，仍能保持接近完整的准确率。

    arXiv:2612.27517v1 Announce Type: cross  Abstract: We peek into the inner workings of vision-language models (VLMs) and provide a mechanistic account of how they perform spatial reasoning, a foundational yet little-understood capability. Building on these insights, we control, head by head, how much of the image the model sees, cutting the visual KV cache to less than 30% of its full size without losing accuracy. Through region-level interventions on positional encodings and attention flow, we reveal distinct contributions of target-object positional encodings and background-token interactions across the vision encoder (VE) and the large language model (LLM). Interactions among background tokens supply the spatial context needed for reasoning, and the LLM reads this information through sparse, specialized attention heads. Across different VLMs, restricting the selected 2.4-19.6% of heads to background-only or target-only visual access preserves near-full accuracy. Building on these fin
    
[^289]: X-MECH：用于参与者无关活动识别与可解释性评估的紧凑多模态可穿戴表示

    X-MECH: Compact Multimodal Wearable Representations for Participant-Independent Activity Recognition and Explainability Assessment

    [https://arxiv.org/abs/2612.27497](https://arxiv.org/abs/2612.27497)

    该论文提出X-MECH紧凑多模态可穿戴表示方法，仅用26个均值与标准差统计描述符即可在跨参与者评估下实现约83%准确率的12类活动识别，并通过特征消融揭示加速度描述符贡献最大、加速度加心率组合性能最优。

    

    将可穿戴信号简化为汇总统计量引出了两个问题：由此得到的分类器对未见参与者的泛化能力如何，以及哪些传感器组对识别有贡献？我们使用从13个PAMAP2可穿戴通道在200条记录的活动对齐窗口中导出的26个均值和标准差描述符对X-MECH进行了评估。在八名受试者的留一受试者交叉验证评估中，共包含代表12种活动的9,627个窗口。在统一的评估策略下，500棵树的随机森林达到了82.81% ± 5.38%的参与者平均准确率和80.32% ± 7.48%的宏F1，相比之下，固定参数的径向基核SVM的准确率为78.86% ± 9.77%，宏F1为76.06% ± 11.96%；两者配对准确率差异不显著（Wilcoxon p = 0.5469）。受控的500棵树特征消融实验显示，使用18个加速度描述符时平均准确率为84.30%，使用20个加速度加心率描述符时为84.59%……

    arXiv:2612.27497v1 Announce Type: cross  Abstract: Reducing wearable signals to summary statistics raises two questions: how well do the resulting classifiers generalize to unseen participants, and which sensor groups contribute to recognition? We evaluated X-MECH using 26 mean and standard-deviation descriptors derived from 13 PAMAP2 wearable channels over 200-record activity-aligned windows. Eight-subject leave-one-subject-out evaluation included 9,627 windows representing 12 activities. Under a harmonized evaluation policy, a 500-tree Random Forest achieved 82.81% $\pm$ 5.38% participant-average accuracy and 80.32% $\pm$ 7.48% macro-F1, compared with 78.86% $\pm$ 9.77% accuracy and 76.06% $\pm$ 11.96% macro-F1 for a fixed-parameter radial-basis SVM; the paired accuracy difference was not significant (Wilcoxon p = 0.5469). A controlled 500-tree feature ablation showed 84.30% mean accuracy with 18 acceleration descriptors and 84.59% with 20 acceleration-plus-heart-rate descriptors, ve
    
[^290]: 大语言模型机器遗忘的鲁棒性评估：基于RECAP的遗忘知识恢复实证研究

    Robustness Evaluation of LLMs Unlearning: An Empirical Study of Forgotten Knowledge Recovery with RECAP

    [https://arxiv.org/abs/2612.27494](https://arxiv.org/abs/2612.27494)

    提出了RECAP鲁棒性评估协议，实证证明黑盒对抗性探测能够恢复大语言模型在标准评估下被认为已遗忘的知识，揭示了现有机器遗忘方法在对抗攻击下的脆弱性。

    

    大语言模型（LLM）的机器遗忘旨在从已训练模型中移除特定目标知识。然而，现有的评估方法通常在良性条件下评估遗忘效果，其对对抗性恢复的鲁棒性尚不明确。我们提出了RECAP（RECovery via Adversarial Probing，通过对抗性探测实现恢复），这是一个系统性的鲁棒性评估协议，涵盖七种黑盒攻击方法和三种提示策略，并覆盖基于回忆和基于识别两类恢复方式。我们使用RECAP开展的实证研究表明，黑盒对抗性探测能够恢复在标准评估下被认定为已遗忘的知识。我们的实验涵盖五种骨干模型和七种机器遗忘基线方法，包括来自TOFU（面向目标知识遗忘的问答基准）的252,000个实例，以及来自WMDP（面向危险知识遗忘的多选题基准）的1,072,980个实例。在TOFU上，相对于良性条件，对抗性探测使ROUGE-L提高了21.6%，USECS提高了26.7%。

    arXiv:2612.27494v1 Announce Type: cross  Abstract: Large language models (LLMs) unlearning seeks to remove targeted knowledge from trained models. However, existing evaluations often assess forgetting under benign conditions, leaving robustness to adversarial recovery unclear. We introduce RECAP (RECovery via Adversarial Probing), a systematic robustness evaluation protocol covering seven black-box attack methods and three prompting strategies across recall-based and recognition-based recovery. Our empirical study with RECAP shows that black-box adversarial probing can recover knowledge deemed forgotten under standard evaluation. Our experiments span five backbones and seven unlearning baselines, covering 252,000 instances from TOFU, a question-answering benchmark for targeted knowledge forgetting, and 1,072,980 instances from WMDP, a multiple-choice benchmark for hazardous knowledge unlearning. On TOFU, adversarial probing increases ROUGE-L by 21.6% and USECS by 26.7% relative to beni
    
[^291]: 面向打击目标选定的自适应人类监督：一个动态状态变量框架

    Adaptive Human Oversight for Targeting: A Dynamic State Variable Framework

    [https://arxiv.org/abs/2612.27429](https://arxiv.org/abs/2612.27429)

    该论文提出将指挥官注意力建模为有限资源的动态状态变量框架，其自适应人类监督策略在时敏目标打击仿真中比传统人在环方式回报更高、耗时更少，且能避免未经授权的打击行动。

    

    AI赋能的目标打击可以将延迟从目标提名阶段转移到人类验证与授权阶段。本文在受Palantir的Maven智能系统等系统启发的时间敏感目标打击仿真中，将指挥官/目标释放权限持有者的注意力建模为一种有限资源。监督策略在被授权范围内选择批准、指导、升级、推迟或执行。人在环中（HITL）、人在环上（HOTL）和人在环外（HOOTL）被表示为同一环境中具有明确意图与授权的政策。第一阶段在4x2x2x2因子设计的每个单元格中使用100个配对场景。自适应监督的回报比HITL高出3.90（配对95%区间[3.56, 4.25]），多捕获2.83的价值，减少10.49个忙碌步骤，且未记录任何未经授权的静默打击行动。HOTL和HOOTL虽然捕获了更多的原始价值，但每100次符合条件的打击中分别产生约48次和53次未经授权的行动。第二阶段比较了四……（摘要内容在此截断）

    arXiv:2612.27429v1 Announce Type: new  Abstract: AI-enabled targeting can shift delay from nomination to human validation and authorization. This paper models commander/target-release-authority attention as a limited resource in a time-sensitive targeting simulation motivated by systems such as Palantir's Maven Smart System. An oversight policy selects approval, guidance, escalation, deferral, or execution within delegated limits. Human-in-the-Loop (HITL), Human-on-the-Loop (HOTL), and Human-out-of-the-Loop (HOOTL) are represented as policies in one environment with explicit intent and delegated authority. Phase 1 uses 100 paired scenarios in each cell of a 4x2x2x2 factorial. Adaptive Oversight exceeds HITL return by 3.90 (paired 95% interval [3.56, 4.25]), captures 2.83 more value, uses 10.49 fewer busy steps, and records no unauthorized silent Engages. HOTL and HOOTL capture more raw value but produce about 48 and 53 unauthorized actions per 100 eligible Engages. Phase 2 compares fou
    
[^292]: 像放射科医生一样解读：面向医学视觉语言模型的深思（系统2）推理

    Interpret Like A Radiologist: Deliberative (System 2) Inference for Medical Vision-Language Models

    [https://arxiv.org/abs/2612.27418](https://arxiv.org/abs/2612.27418)

    RADLER是一个模拟放射科医生“系统2”深思推理的基于能量的推理框架，它根据预期收益自适应地为每个发现分配计算精力，在保持分类性能的同时将细化步骤减少65-80%。

    

    放射科医生将快速的模式识别（系统1）与深思熟虑的分析性思维（系统2）相结合，根据所观察到的发现来分配精力。然而，现有的医学视觉语言模型（VLM）对每个发现都施加固定的计算量，且不会指出哪些发现需要进一步检查。我们提出了RADLER，一个基于能量的深思推理框架，它根据对每个发现进行进一步计算的预期收益，自适应地分配计算精力。条件先验融入了临床依赖关系，使共现的发现能够影响提前退出决策并为后续预测提供信息。在三种医学VLM对腹部CT的实验中，RADLER以比逐一处理所有发现少65-80%的细化步骤，取得了相当的分类性能。能量机制能够选出最能从细化中受益的发现，但继续处理并不一定能改善这些发现的预测结果。（原文在此处截断）

    arXiv:2612.27418v1 Announce Type: cross  Abstract: Radiologists balance rapid pattern recognition (System 1) with deliberate analytical thinking (System 2) to allocate effort based on findings they observe. However, existing medical vision-language models (VLMs) apply fixed computational effort to every finding without indicating which required further examination. We introduce RADLER, a deliberative energy-based inference framework that adaptively allocates effort to each finding based on its expected benefit of further computation. A conditional prior incorporates clinical dependencies, allowing co-occurring findings to influence early-exit decisions and inform subsequent predictions. Across three medical VLMs on abdominal CT, RADLER achieved comparable classification performance with 65-80% fewer refinement steps than processing every finding. Energy selected findings that would benefit the most from refinement, but continuing may not necessarily improve their predictions. RADLER th
    
[^293]: 利用纵向电子健康档案中的相似患者上下文增强大语言模型临床预测

    Leveraging Similar Patient Context from Longitudinal EHRs to Enhance LLM Clinical Prediction

    [https://arxiv.org/abs/2612.27409](https://arxiv.org/abs/2612.27409)

    该论文的创新在于利用临床基础模型生成的纵向嵌入从历史电子健康档案中检索相似患者，并将其记录与结局作为上下文提供给参数冻结的大语言模型，从而显著提升住院时长延长和ICU转院等临床预测任务的表现。

    

    大语言模型（LLM）可以分析文本化的纵向电子健康记录（EHR），但其预测结果对所提供的上下文信息十分敏感。我们研究了检索临床上相关的历史患者是否能提供高质量、针对特定患者的上下文，从而改进临床预测。基于MIMIC-IV v2.2数据集，我们评估了两项任务：住院时长延长至七天及以上（LongLOS）以及24小时观察窗口后转入重症监护室（ICUTransfer）。我们使用一个临床基础模型生成纵向嵌入向量以检索相似患者。Gemma-4 26B和Nemotron-3-Super 120B在推理过程中保持参数冻结。在每项任务的4,000个保留入院病例上，我们比较了三种推理设置：仅使用目标患者的文档、使用目标患者文档加上相似患者的结局信息，以及使用目标患者文档加上相似患者的完整记录与结局。纵向嵌入检索……（原文摘要在此处截断）

    arXiv:2612.27409v1 Announce Type: cross  Abstract: Large language models (LLMs) can analyze textualized longitudinal electronic health records (EHRs), but their predictions are sensitive to the information provided as context. We investigated whether retrieving clinically relevant historical patients provides high quality, patient-specific context that improves clinical prediction. Using MIMIC-IV v2.2, we evaluated prolonged hospital length of stay of seven days or longer (LongLOS) and intensive care unit transfer after a 24-hour observation window (ICUTransfer). A clinical foundation model generated longitudinal embeddings to retrieve similar patients. Gemma-4 26B and Nemotron-3-Super 120B remained frozen during inference. On 4,000 held-out admissions per task, we compared inference from the target patient's documentation alone, from that documentation with similar patient outcomes, and from that documentation with full similar patient records and outcomes. Longitudinal embedding retr
    
[^294]: 经验并非证据：迈向临床诊断智能体的证据治理型记忆

    Experience Is Not Evidence: Toward Evidence-Governed Memory for Clinical Diagnostic Agents

    [https://arxiv.org/abs/2612.27408](https://arxiv.org/abs/2612.27408)

    该论文提出 EviMem 框架，通过将病例级经验的生成与跨患者复用资格认定分离，并借助患者不重叠病例上的对照式效果评估来筛选候选记忆，使自进化临床诊断智能体的记忆机制受证据治理，避免未经证实的经验被用于指导后续患者诊疗。

    

    基于大语言模型（LLM）的自进化医疗智能体有望随着患者诊疗案例的不断积累而持续改进。记忆是这一过程的核心，它使已完成诊疗案例中的经验教训能够超越产生它们的病例本身而长期留存。然而，经验并不等于证据，一条源自病例的经验教训并不会仅仅因为它可以被存储或检索，就获得指导后续患者诊疗的权威性。为此，我们提出了 EviMem（Empirically Informed Experience Memory，实证知情经验记忆），这是一个推动自进化临床诊断智能体走向证据治理型记忆的框架，其核心思想是将病例级经验的生成与跨患者复用的资格认定分离开来。在完成每次诊断后，智能体会对患者的临床轨迹进行反思，并将由此产生的病例级经验整理为候选记忆。每个候选记忆会在患者互不重叠的符合条件病例上，通过对比使用与不使用该记忆时的诊断结果来进行评估。具有足够……（原文摘要在此处被截断）

    arXiv:2612.27408v1 Announce Type: new  Abstract: Self-evolving LLM-based medical agents promise to improve as patient encounters accumulate. Memory is central to this process, allowing lessons from completed encounters to persist beyond the cases that produced them. Yet experience is not evidence, and a case-derived lesson does not earn authority to guide subsequent patients merely because it can be stored or retrieved. We therefore propose EviMem (Empirically Informed Experience Memory), a framework for moving self-evolving clinical diagnostic agents toward evidence-governed memory by separating case-level experience formation from cross-patient reuse qualification. After completing each diagnosis, the agent reflects on the patient's clinical trajectory and organizes the resulting case-derived experience into candidate memories. Each candidate is evaluated by comparing diagnostic outcomes with and without the memory across patient-disjoint eligible cases. Candidates with sufficient em
    
[^295]: ToyBlocks：一个用于机器人操作中可扩展、受控实验的仿真框架

    ToyBlocks: A Simulation Framework for Scalable, Controlled Experiments in Robot Manipulation

    [https://arxiv.org/abs/2612.27334](https://arxiv.org/abs/2612.27334)

    ToyBlocks是一个机器人操作仿真框架，通过单一符号化任务规范统一驱动数据生成、策略训练与评估，无需遥操作即可在数百个并行环境中生成经过验证的长时程演示，从而实现对机器人基础模型泛化能力的可扩展、受控实验。

    

    关于机器人基础模型泛化能力如何、或为何失败的证据往往是不确定的。现实世界的评估很少独立地改变相机视角、物体布局或任务结构，而且大多数大型机器人模型的训练数据无法用于审计。仿真基准虽然可复现，但很少提供大规模训练数据或对数据生成方式的控制。本文提出了ToyBlocks，这是一个针对语义标注积木块的富接触和非抓取操作的仿真框架，其中一个符号化任务规范驱动数据生成、策略训练和评估。ToyBlocks通过在数百个并行环境中利用任务和技能规划器对运动规划技能和强化学习技能进行排序，无需遥操作即可生成经过验证的长时程演示，并在所得数据上训练分层策略和端到端策略，然后对其进行评估。

    arXiv:2612.27334v1 Announce Type: cross  Abstract: Evidence on how well robot foundation models generalize, or why they fail, is often inconclusive. Real-world evaluations rarely vary camera viewpoints, object layouts, or task structure independently, and the training data of most large robot models is not available for auditing. Simulation benchmarks are reproducible, but they rarely provide large-scale training data or control over how that data is generated. This paper presents ToyBlocks, a simulation framework for contact-rich and non-prehensile manipulation of semantically annotated blocks, in which one symbolic task specification drives data generation, policy training, and evaluation. ToyBlocks generates verified long-horizon demonstrations without teleoperation by sequencing motion-planned and reinforcement-learned skills with a task and skill planner across hundreds of parallel environments, trains hierarchical and end-to-end policies on the resulting data, and evaluates them 
    
[^296]: Agent Arena（智能体竞技场）：用于AI评估的大规模随机对照试验

    Agent Arena: Large-Scale Randomized Controlled Trials for AI Evaluation

    [https://arxiv.org/abs/2612.27331](https://arxiv.org/abs/2612.27331)

    该论文构建了Agent Arena平台，通过大规模随机对照试验将AI智能体随机分配给执行真实任务的用户，并利用因子回归方法因果性地估计模型、执行框架等智能体组件对任务完成率和用户满意度的影响，从而实现更科学的AI能力评估。

    

    AI智能体在知识工作中的进步速度有多快？AI实验室之间的竞争以多快的速度压低成本？回答这些问题颇具挑战性，部分原因在于智能体工作的交互性与主观性，以及AI智能体领域的快速演变。为了回答这些问题，我们遵循实验科学的黄金标准实践，在真实工作过程中对AI智能体开展了大规模、纵向的随机对照试验。该试验在我们构建的Agent Arena平台上进行，该平台将AI智能体随机分配给执行真实任务的用户，并跟踪从任务完成情况到用户满意度等一系列结果。为了分析数据，我们开发了因子回归方法，以估计智能体各个组成部分（如模型本身和执行框架）对这些结果的因果效应。在其他发现中，我们展示了更大比例的知识工作任务能够被AI成功完成，并且……

    arXiv:2612.27331v1 Announce Type: new  Abstract: How quickly are AI agents improving at knowledge work? How fast is competition among AI labs driving down costs? Answering these questions is challenging, in part because of the interactive and subjective nature of agentic work and the rapidly evolving landscape of AI agents. To answer them, we follow gold-standard practices in experimental science and conduct a large-scale, longitudinal randomized controlled trial of AI agents in the course of real work. We conducted the trial on Agent Arena, a platform we built that randomly assigns AI agents to users performing real tasks and tracks outcomes ranging from task completion to user satisfaction. To analyze the data, we develop factorial regression methods to estimate the causal effects of individual agent components---such as the model and the harness---on these outcomes. Among other findings, we show that a greater share of knowledge work tasks are successfully completed by AI, and that 
    
[^297]: 概念擦除是一个有限样本问题：样本内错觉，以及作为标签高效先验的稀疏自编码器

    Concept Erasure Is a Finite-Sample Problem: The In-Sample Illusion, and Sparse Autoencoders as a Label-Efficient Prior

    [https://arxiv.org/abs/2612.27328](https://arxiv.org/abs/2612.27328)

    该论文揭示了概念擦除评估中的“样本内错觉”——在同一数据池上测量泄漏会严重低估真实泄漏，证明概念擦除本质上是一个有限样本问题，并提出了基于数据池统计的即插即用公式来预测泄漏曲线，同时将稀疏自编码器字典作为先验可在标签稀缺场景下实现更高效的擦除。

    

    概念擦除的效果是通过“泄漏”来评判的：即一个全新的探针能多准确地恢复被擦除的属性。我们证明，这个数字的计算方式决定了它的实际含义。如果擦除器在与泄漏探针训练和测试所用的同一数据池上拟合，泄漏会低于随机水平（LEACE和均值差投影在Pythia-70M和Qwen2.5-0.5B上的泄漏为0.37到0.40）。而在单独的数据上拟合时，线性擦除变成一条样本量曲线：在Bias in Bios数据集上，LEACE后的泄漏从50个样本时的0.94下降到1508个样本时的0.63，且一个基于数据池统计量的即插即用公式可以在不训练探针的情况下预测这条曲线。去偏收益的到来早于擦除的完成：在平衡的分布外数据上的准确率在约1000个样本时就趋于平稳，而此时泄漏仍高达0.66到0.71。逐token应用的稀疏自编码器修剪不会随标签数量增加而改善，且仅在少于100到250个样本时优于线性擦除。若改为将其用作先验，词典能减少（摘要在此处被截断）

    arXiv:2612.27328v1 Announce Type: cross  Abstract: Concept erasure is judged by leakage: how accurately a fresh probe recovers the erased attribute. We show that how this number is computed decides what it says. Fitting the eraser on the pool that the leakage probe is trained and tested on gives leakage below chance (0.37 to 0.40 for LEACE and mean-difference projection on Pythia-70M and Qwen2.5-0.5B). Fitted on separate data, linear erasure becomes a sample-size curve: leakage after LEACE falls from 0.94 at 50 examples to 0.63 at 1508 on Bias in Bios, and a plug-in formula from pool statistics predicts the curve without training a probe. The debiasing benefit arrives earlier than erasure: accuracy on balanced out-of-distribution data plateaus by about 1000 examples while leakage is still 0.66 to 0.71. Sparse autoencoder trimming, applied per token, does not improve with more labels and beats linear erasure only below 100 to 250 examples. Used as a prior instead, the dictionary cuts th
    
[^298]: 从助手到同事：企业中的AI智能体

    From Assistants to Coworkers: AI Agents in the Enterprise

    [https://arxiv.org/abs/2612.27320](https://arxiv.org/abs/2612.27320)

    本文提出将企业AI智能体作为部署实例而非模型来研究的分析框架，将常被混为一谈的“自主性”区分为能力、权限和委托三个维度，并指出企业就绪度取决于智能体展现的能力能否支撑其被授予的权限和被分配的工作。

    

    AI智能体现在能够读取公司记录、使用生产工具，有时甚至无需逐案审批即可采取行动。本文将它们作为部署实例而非模型来研究。我们将企业智能体定义为一种追求部分明确指定目标的智能体，它会观察或作用于组织的记录、系统、成员或外部相关方，并在组织人员授予的权限下工作。该定义将通常在“自主性”一词下被混淆的三个维度区分开来：智能体能做什么（能力）、它可以使组织承担什么义务（权限），以及分配给它多少工作（委托）。因此，企业就绪度取决于智能体已展现的能力是否支撑其被授予的权限和被分配的工作。我们提出了一个分析框架，用于分析企业智能体（包括当前商业产品中的智能体）如何被构建、连接到公司系统、协调、评估和治理。

    arXiv:2612.27320v1 Announce Type: new  Abstract: AI agents now read company records, use production tools, and sometimes act without case-by-case approval. This paper studies them as deployments, not as models. We define an enterprise agent as an agent that pursues partly specified goals, observes or acts on an organization's records, systems, members, or outside parties, and works under authority granted by people in the organization. The definition separates three dimensions that are often conflated under the word "autonomy": what the agent can do (capability), what it may commit the organization to (authority), and how much work is assigned to it (delegation). Enterprise readiness then depends on whether the capability an agent has shown supports the authority it is granted and the work it is assigned. We propose a framework for analyzing how enterprise agents, including those in current commercial products, are built, connected to company systems, coordinated, evaluated, and govern
    
[^299]: Miro：预测协变量作为时间序列世界模型中预测修正的内部参考

    Miro: Predicted Covariates as an Internal Reference for Forecast Revision in Time Series World Models

    [https://arxiv.org/abs/2612.27313](https://arxiv.org/abs/2612.27313)

    Miro时间序列世界模型将预测协变量作为内部参考，通过卡尔曼式增益更新预测协变量并据此修正目标预测，在五个任务上降低了MSE。

    

    预测电价或太阳能发电量通常依赖于对未来需求或天气的外部预测，然而现有模型将传入的协变量视为静态输入，要么绕过内部协变量推演，要么在外部预测到来时将其丢弃。然而，即使是准确的外部预测，其新息也可能与模型的先验预期方向相反。我们提出了Miro，一个将全视界状态更新引入未来协变量空间的时间序列世界模型：它联合预测未来目标与协变量的耦合先验，通过受卡尔曼启发的增益更新预测协变量，并基于更新后的协变量及其偏移量来修正目标预测。同时保留两者可以在完全信任外部预测的情况下仍维持先验预期，而将局部协变量更新与多步目标门分离，使邻近的预测能够填补缺失的步骤。在共享冻结先验的条件下，读取预测协变量降低了五个任务的MSE。

    arXiv:2612.27313v1 Announce Type: cross  Abstract: Forecasting electricity prices or solar power often relies on external forecasts of future demand or weather, yet existing models treat incoming covariates as static inputs, bypassing internal covariate rollout or discarding it once an external forecast arrives. Even an accurate external forecast, however, carries opposite innovations depending on the model's prior expectation. We introduce Miro, a time series world model that brings horizon-wide state updating to future covariate space: it jointly predicts a coupled prior over future targets and covariates, updates predicted covariates via a Kalman-inspired gain, and revises targets from both updated covariates and their shift. Keeping both preserves the prior expectation even under full trust, while separating local covariate updates from a multi-step target gate lets nearby forecasts inform missing steps. Under a shared frozen prior, reading predicted covariates lowers five-task MSE
    
[^300]: LeShell：在LeWorldModel的高斯壳层上进行规划

    LeShell: Planning on the Gaussian Shell of LeWorldModel

    [https://arxiv.org/abs/2612.27309](https://arxiv.org/abs/2612.27309)

    该论文发现LeWorldModel的冻结嵌入即使在高斯壳层距离饱和平台上仍保留可恢复的时间进展信息，并据此提出LeShell——一种无需世界模型重训练、奖励或在线交互，通过动作提议束搜索和进展估计从离线轨迹中学习目标导向规划的离线潜在规划器。

    

    LeWorldModel（LeWM）使用SIGReg将视觉嵌入正则化为标准各向同性高斯分布，从而稳定潜在动力学。在高维空间中，嵌入集中在半径为√d_z的薄高斯壳层上。相距遥远的状态几乎正交，因此环境ℓ2距离在√2d_z附近趋于平缓，静态角距离达到饱和。我们发现即使在这种距离饱和的平台上，时间进展信息仍然可以从冻结的嵌入中恢复。基于这一发现，我们提出了LeShell，一种面向冻结的单步LeWM的离线潜在规划器，它无需世界模型重新训练、无需奖励、也无需在线交互。LeShell利用冻结嵌入中保留的目标导向信息，从相同的离线轨迹中同时学习动作提议和进展估计。动作提议束搜索使用目标条件高斯混合π_θ在固定预算下分组扩展候选轨迹。（摘要原文在此处截断）

    arXiv:2612.27309v1 Announce Type: cross  Abstract: LeWorldModel (LeWM) uses SIGReg to regularize visual embeddings toward a standard isotropic Gaussian, stabilizing latent dynamics. In high dimensions, embeddings concentrate on a thin Gaussian shell of radius $\sqrt{d_z}$. Distant states are nearly orthogonal, so ambient $\ell_2$ distances plateau near $\sqrt{2d_z}$ and static angular distances saturate. We find that temporal progress remains recoverable from frozen embeddings even on this plateau. Building on this finding, we introduce LeShell, an offline latent planner for frozen single-step LeWM that requires no world-model retraining, rewards, or online interaction. LeShell leverages the goal-directed information retained in frozen embeddings to learn both action proposals and progress estimates from the same offline trajectories. Action-Proposal Beam Search uses a goal-conditioned Gaussian mixture $\pi_\theta$ to expand candidate trajectories in groups under a fixed budget. Progre
    
[^301]: 基于隐式图表示的门控多视图原型学习用于癫痫发作起始区定位

    Gated multi-view prototype learning with an implicit graph representation for seizure onset zone localization

    [https://arxiv.org/abs/2612.27307](https://arxiv.org/abs/2612.27307)

    该论文提出SMANet模型，通过门控多视图原型学习将原始波形与Morlet时频特征统一到隐式二部图表示中，利用秩至多32的半正定核高效计算通道相似度，在癫痫发作起始区定位上取得0.855的AUROC，显著优于原始波形基线的0.740。

    

    颅内脑电记录在不同患者和记录部位之间差异很大，这使得难以识别哪些信号模式能够支持癫痫发作起始区的定位。我们提出了SMANet，该模型结合原始波形和Morlet时频特征，将每个记录窗口分配到四组各八个学习得到的原型，并通过一个依赖于信号的门控机制为每组原型的贡献加权。我们证明这些加权亲和度定义了窗口与原型之间的一个二部图，门控权重之间的重叠限定了两个窗口的相似度。所得的窗口核和通道核均为半正定且秩至多为32，因此无需构建完整的窗口相似度矩阵即可计算通道相似度。在Omni-iEEG数据集的患者互不重叠的内部划分上，通道定位任务的受试者工作特征曲线下面积（AUROC）方面，SMANet达到0.855，而原始波形基线仅为0.740。

    arXiv:2612.27307v1 Announce Type: cross  Abstract: Intracranial EEG recordings vary across patients and recording sites, making it difficult to identify which signal patterns support seizure onset zone localization. We present SMANet, a model that combines raw waveforms and Morlet time-frequency features to assign each recording window to four banks of eight learned prototypes. A signal-dependent gate weights the contribution of each bank. We show that these weighted affinities define a bipartite graph between windows and prototypes. The overlap between the gate weights bounds the similarity of two windows. The resulting window and channel kernels are positive semidefinite with rank at most 32, so channel similarities can be computed without constructing a full window similarity matrix. On an internal patient-disjoint split of Omni-iEEG, channel localization yielded an area under the receiver operating characteristic curve (AUROC) of 0.855 for SMANet and 0.740 for a raw waveform baseli
    
[^302]: PromptMorph：基于大语言模型驱动的建筑文本转3D参数化建模工作流

    PromptMorph: LLM-Driven Workflow for Text-to-3D Parametric Modeling in Architecture

    [https://arxiv.org/abs/2612.27304](https://arxiv.org/abs/2612.27304)

    该论文提出PromptMorph工作流，利用大语言模型将文本或图像提示自动转化为建筑3D参数化模型，使设计师无需编程专业知识即可创建可编辑的参数化几何体。

    

    本文介绍了PromptMorph，这是一个探索性工作流，旨在利用大语言模型（如ChatGPT）、Python和Grasshopper实现建筑领域3D参数化模型的自动化生成。该工作流将自然语言和图像输入与计算设计相连接，使建筑师和设计师能够通过Python创建可编辑的参数化模型，而无需深厚的编程专业知识。该方法的核心是一种新颖的基于图像的提示工程方法，专门为设计学科开发，可将概念和视觉信息转化为由Python生成的参数化几何体。作为一种探索性的、基于设计的方法论，本研究起到了概念验证的作用，证明了大语言模型能够有效地将文本或图像提示转化为3D参数化模型。该工作流研究了集成这些工具的可行性，并应对了调试和迭代优化等挑战。

    arXiv:2612.27304v1 Announce Type: cross  Abstract: This paper introduces PromptMorph, an exploratory workflow designed to automate the generation of 3D parametric models in architecture using Large Language Models (LLMs) like chat-GPT, Python and Grasshopper. It bridges natural language and image inputs with computational design, enabling architects and designers to create editable parametric models via Python, without requiring extensive coding expertise. Central to this approach is a novel image-based prompt engineering method, specifically developed for design disciplines, which translates conceptual and visual information into Python-generated parametric geometries. As an exploratory, design-based methodology, this research serves as a proof of concept, demonstrating that LLMs can effectively translate text or image prompts into 3D parametric models. The workflow investigates the feasibility of integrating these tools, addressing challenges such as debugging and iterative refinemen
    
[^303]: 异构认知处理：面向智能体工作负载的系统视角

    Heterogeneous Cognitive Processing: A Systems Perspective on Agentic Workloads

    [https://arxiv.org/abs/2612.27293](https://arxiv.org/abs/2612.27293)

    该论文提出异构认知处理（HCP）这一以工作负载为核心的系统抽象框架，借鉴经典异构计算原理，将智能体认知操作的计算异构性与模型多样性及执行策略解耦，主张以专用处理器替代统一的通用语言模型接口来执行不同类型的认知操作。

    

    智能体系统所执行的工作流结合了动作选择、信息评估、工具交互和开放式生成。尽管这些操作具有不同的输出契约和计算需求，它们通常却通过统一的通用语言模型接口来实现。近期出现的专用决策处理器使得替代性执行机制变得切实可行，并促使我们借助异构计算的原理重新审视这一假设。我们提出了异构认知处理，这是一种以工作负载为先的系统抽象，它将认知操作中的计算异构性与模型多样性、以及用于将操作分配至处理器的执行策略区分开来。我们建立了其与经典异构系统中处理器亲和性、状态传输和协调机制的对应关系，并在两个层面考察了由此产生的影响。在匹配的工具选择与……（摘要原文在此处被截断）

    arXiv:2612.27293v1 Announce Type: cross  Abstract: Agentic systems execute workflows that combine action selection, information assessment, tool interaction, and open-ended generation. Although these operations have different output contracts and computational requirements, they are often implemented through a uniform general-purpose language model interface. Recent specialized decision processors make alternative execution mechanisms practical and motivate revisiting this assumption through the principles of heterogeneous computing. We present heterogeneous cognitive processing (HCP), a workload-first systems abstraction that distinguishes computational heterogeneity in cognitive operations from model diversity and from the execution policies used to assign operations to processors. We develop a correspondence with processor affinity, state transfer, and coordination in classical heterogeneous systems, and examine the resulting implications at two levels. In matched tool-selection and
    
[^304]: 果蝇连接组先验实现可适应的具身控制

    A Drosophila connectome prior enables adaptable embodied control

    [https://arxiv.org/abs/2612.27285](https://arxiv.org/abs/2612.27285)

    该研究首次将成年果蝇大脑连接组作为固定的循环结构先验应用于闭环具身控制，证明进化形成的神经线路在控制需求变化时相比多层感知机具有一致的计算优势。

    

    具身智能需要在环境、运动需求和身体形态发生变化时保持有效控制。生物神经系统通过高度结构化的连接来支持这种适应性，然而进化而来的神经线路本身是否赋予计算优势仍不清楚。在此，我们使用成年果蝇大脑连接组作为闭环具身控制的固定循环结构先验。在一个神经力学数字果蝇中，基于连接组的控制器与多层感知机控制器在常规运动中表现相当，但随着控制需求的变化，二者表现出现分化。在垂直地形跨越、横向转向和纵向速度调节等任务中，连接组表现出一致的优势，改善了障碍跨越能力和速度跟踪性能，同时支持更平滑的方向重构。机制分析揭示了行为相关感觉运动通路的自发招募，以及……（摘要原文在此处截断）

    arXiv:2612.27285v1 Announce Type: cross  Abstract: Embodied intelligence requires effective control as environments, movement demands and body morphologies change. Biological nervous systems support such adaptability through highly structured connectivity, yet whether evolved neural wiring itself confers a computational advantage remains unclear. Here we use the adult Drosophila brain connectome as a fixed recurrent structural prior for closed-loop embodied control. In a neuromechanical digital fly, connectome-based and multilayer-perceptron controllers perform comparably during nominal locomotion but diverge as control demands change. Across vertical terrain negotiation, lateral direction turning and longitudinal speed modulation, the connectome exhibits a consistent advantage, improving obstacle negotiation and speed tracking while supporting smoother directional reconfiguration. Mechanistic analyses reveal spontaneous recruitment of behaviourally relevant sensorimotor pathways and d
    
[^305]: 采样条件下的可靠激活引导

    Reliable Activation Steering under Sampling

    [https://arxiv.org/abs/2612.27282](https://arxiv.org/abs/2612.27282)

    该论文指出六种现有激活引导方法在重复采样下均不可靠，并提出一种基于强化学习的新方法，联合优化引导方向和逐token调节引导强度的小型MLP，在不损害良性输入表现的前提下显著提升引导的可靠性。

    

    激活引导提供了一种轻量级的方法，可以在不修改语言模型权重的情况下控制其行为。尽管语言模型本质上具有概率性，但先前的工作通常从静态数据中推导引导干预，并在每个提示词的单个响应上进行评估。这样的评估可能掩盖尾部风险，因为在部署规模下，即使是罕见的失败也可能影响大量用户。在这项工作中，我们评估了六种引导方法，发现它们在重复采样下并不可靠，而且增加引导强度会降低自由形式回答的质量，却无法消除这些失败。为了解决这个问题，我们在采样响应上使用强化学习，联合优化一个引导方向和一个在每个token处调整引导强度的小型多层感知机（MLP），同时保持模型在良性输入上的原有行为。与先前最可靠的引导方法相比，我们的方法提高了八个独立采样响应（原文摘要在此处截断）……

    arXiv:2612.27282v1 Announce Type: new  Abstract: Activation steering offers a lightweight way to control the behavior of a language model without modifying its weights. Despite the probabilistic nature of language models, prior work typically derives steering interventions from static data and evaluates them on a single response per prompt. Such evaluations can conceal tail risks, as even rare failures can affect many users at deployment scale. In this work, we evaluate six steering methods and find that they are unreliable under repeated sampling, and that increasing steering strength degrades free-form answer quality without eliminating these failures. To address this, we use reinforcement learning on sampled responses to jointly optimize a steering direction and a small MLP that adjusts steering strength at each token, while preserving model behavior on benign inputs. Compared with the most reliable prior methods, our method increases the probability that eight independently sampled
    
[^306]: 评估与追踪水体和农业资源中的PFAS污染：SAWGraph

    Assessing and Tracing PFAS Contamination in Water and Agricultural Resources: the SAWGraph

    [https://arxiv.org/abs/2612.27278](https://arxiv.org/abs/2612.27278)

    本文提出了SAWGraph开放知识网络，通过集成PFAS环境监测数据与工业、水文、农业等多领域背景数据集，实现对环境和食品污染的全面监测、追踪与风险识别。

    

    全氟和多氟烷基物质（PFAS）是一类对人类健康、生态系统和农业系统构成重大风险的环境污染物。本章概述了安全农产品和水图谱（SAWGraph），这是一个开放知识网络，它将有关PFAS的环境监测数据与涉及工业活动、水文学、农业和化学分类的多种背景数据集相集成，以克服数据整合难题，促进对环境中、水体中和食品中PFAS或其他污染物污染的更全面、更及时的监测、追踪和风险识别。我们概述了SAWGraph的设计、其关键数据集和本体，并说明它如何支持利益相关者提出的应用案例，以及其集成知识图谱架构所支持的更广泛的跨领域分析能力。

    arXiv:2612.27278v1 Announce Type: cross  Abstract: Per- and polyfluoroalkyl substances (PFAS) are a class of environmental contaminants that pose significant risks to human health, ecosystems and agricultural systems. This chapter presents an overview of the Safe Agricultural Products and Water Graph (SAWGraph), an open knowledge network that integrates environmental monitoring data about PFAS with diverse contextual datasets related to industrial activities, hydrology, agriculture, and chemical classification to overcome data integration challenges and facilitate more comprehensive and timely monitoring, tracing and risk identification concerning environmental, water, and food contamination by PFAS or other contaminants. We outline SAWGraph's design, its key datasets and ontologies and illustrate how it supports stakeholder-derived use cases as well as a wider set of cross-domain analytical capabilities enabled by its integrated knowledge graph architecture.
    
[^307]: 反思与检索：基于反思智能体与查询智能体的多模态智能体式文档搜索

    Reflect and Retrieve: Multimodal Agentic Retrieval with Reflection and Query Agents for Document Search

    [https://arxiv.org/abs/2612.27276](https://arxiv.org/abs/2612.27276)

    该论文提出一种以反思智能体为核心的智能体式检索方法Reflect and Retrieve，利用多模态大语言模型对检索页面进行视觉推理、判断证据充分性并触发针对性补充检索，显著提升了视觉丰富文档中的页面检索性能。

    

    从视觉丰富的文档中检索相关页面仍然十分困难，因为证据往往存在于图表、表格和插图而非正文中：针对固定索引的单次查询会遗漏视觉元素中的内容，而对相同的候选结果进行重排序也无法找回从未被检索到的页面。我们提出了Reflect and Retrieve，一种以反思智能体为核心的智能体式检索方法。在初始的页面级检索之后，该智能体利用多模态大语言模型对检索到的页面图像进行视觉推理，判断证据是否充分；当仍存在信息缺口时，编排器会发起有针对性的后续检索以找回缺失的页面。在MMDocIR和ViDoRe V3两个基准上的评估表明，反思智能体带来了最主要的智能体增益：它是唯一在两个基准上对所有推理模型都能胜过单步检索的配置，将MMDocIR上的Recall@N从0.628提升至0.663，将另一个基准上的Recall@N从0.566提升至0.644。

    arXiv:2612.27276v1 Announce Type: cross  Abstract: Retrieving relevant pages from visually rich documents, with evidence in charts, tables, and figures rather than body text, remains difficult: a single-pass query against a fixed index misses content in visual elements, and reordering the same candidates cannot recover a page never retrieved. We propose Reflect and Retrieve, an agentic retrieval approach centered on a Reflection Agent. After an initial page-level retrieval, the agent uses a multimodal large language model to visually reason over the retrieved page images, judge whether the evidence is sufficient, and, when gaps remain, an orchestrator issues targeted follow-up retrievals to recover the missing pages. Evaluating on two benchmarks, MMDocIR and ViDoRe V3, the Reflection Agent delivers the dominant agentic gain: it is the only configuration to beat single-step retrieval for every reasoning model on both, improving Recall@N from 0.628 to 0.663 on MMDocIR and 0.566 to 0.644 
    
[^308]: 单语义检索

    Monosemantic Retrieval

    [https://arxiv.org/abs/2612.27275](https://arxiv.org/abs/2612.27275)

    该论文提出“单语义检索”方法，在稀疏自编码器提取的单语义特征上学习每个特征的检索权重来索引文档，从而同时解决LLM嵌入检索中多义性表示和高维余弦相似度稀释细微相关性信号两大根本问题。

    

    检索系统从根本上是将一种表示方法与用于比较它们的相似性度量相配对，以检索相关文档。大语言模型（LLM）中的多义性是此类系统面临的一种表示层面的约束，它使相关文档的特征与其他可能与查询无关的特征叠加在一起。与此同时，高维嵌入空间中的余弦相似度会稀释那些决定细微相关性差异的组件在检索中的权重。LLM可解释性研究一直侧重于从多义表示中恢复单语义特征的方法。我们假设这类方法可以解决基于LLM嵌入的检索中的根本性问题。我们提出了单语义检索，通过在稀疏自编码器提取的单语义表示之上学习每个特征的检索权重，并使用它们来为文档建立索引以进行检索。这使得能够匹配稀疏的……

    arXiv:2612.27275v1 Announce Type: cross  Abstract: A retrieval system fundamentally pairs a representation method with a similarity metric that compares them to retrieve relevant documents. Polysemanticity in LLMs is a representational constraint for such systems, leaving the features of the relevant documents superpositioned with others that may not be relevant to the query. At the same time, cosine similarity in high dimensions of the embeddings dilutes the weight of components that decide nuanced relevance during retrieval. Interpretability research in LLMs has emphasized methods which recover monosemantic features from polysemantic representations. We hypothesize that such methods can solve the foundational issues in retrieval using LLM based embeddings. We introduce Monosemantic Retrieval (MR), where we learn per-feature retrieval weights over over monosemantic representations from Sparse Autoencoders and use them to index documents for retrieval. This enables matching the sparse 
    
[^309]: 从感知到功能：机器人社交情感表达与人类的接近程度

    From Perception to Function: The Proximity of Robotic Social Emotion Expressions to Humans

    [https://arxiv.org/abs/2612.27274](https://arxiv.org/abs/2612.27274)

    机器人社交情感表达在感知识别与社交功能上均能达到与人类表情相当的水平，能引发类人行为反应，但外显信任仍较低，表明社会认知偏差尚未完全消除。

    

    机器人社交情感表达对于促进有意义的人机交互至关重要，但其生成与评估仍然充满挑战。以往研究主要依赖面部模态以及与人类情感的表面相似性，忽视了身体动态的作用以及评估社交功能性的必要性。通过三项研究，我们结合面部与身体动作，构建了一个新颖的机器人与人类社交情感表达视频数据库，并系统地考察了其感知可识别性与功能性效应。结果显示，机器人社交情感在感知层面的可识别程度与人类表情相当，更关键的是，在基于信任的互动任务中，它们能够引发与人类相似的行为反应。然而，参与者对机器人报告了较低的外显信任，这表明尽管机器人在功能上与人类等效，仍存在残留的社会认知偏差。总之，这些发现……

    arXiv:2612.27274v1 Announce Type: cross  Abstract: Robotic social emotion expressions are essential for fostering meaningful human-robot interaction, yet their generation and evaluation remain challenging. Previous research has primarily relied on facial modalities and surface resemblance to human affect, overlooking the role of bodily dynamics and the need to assess social functionality. Across three studies, we combined facial and bodily movements to create a novel video database of robotic and human social emotion expressions and systematically examined their perceptual recognizability and functional effects. The results showed that robotic social emotions were perceptually identifiable at levels comparable to human expressions and, crucially, could elicit human-like behavioral responses in a trust-based interaction task. However, participants reported lower explicit trust toward robots, suggesting residual social cognitive biases despite functional equivalence. Together, these find
    
[^310]: CWAGraph：在基于图的RAG中检索从未被显式识别的内容

    CWAGraph: Retrieving What Was Never Explicitly Identified in Graph-Based RAG

    [https://arxiv.org/abs/2612.27273](https://arxiv.org/abs/2612.27273)

    该论文提出CWAGraph框架，通过在基于图的RAG中引入封闭世界假设（CWA）层来表示局部完整性陈述的范围和边界，解决了现有开放世界假设下无法捕捉封闭语料库中范围限定规则的问题。

    

    与仅在文本段落中检索信息的基于文本块的检索增强生成（RAG）方法不同，基于图的RAG方法通过实体-关系图来提升性能。然而，现有的基于图的RAG方法通常在开放世界假设（OWA）下表示图中的事实，即缺失的边（关系）意味着未知而非错误。这一原则对于许多封闭语料库（如技术手册和规章制度）来说是有问题的，因为这些语料库中的规则通常通过范围限定的陈述来表达（例如“所有X”、“除Y之外”或“仅限Y”），本文将其称为局部完整性陈述（LCS）。LCS将规则应用于每一个未被提及但处于范围内的实体，而OWA图无法显式且完整地表示这些内容。为解决这一问题，我们提出了CWAGraph，这是一个基于图的RAG框架，通过增加一个封闭世界假设（CWA）层来表示LCS的局部范围和边界。

    arXiv:2612.27273v1 Announce Type: cross  Abstract: Unlike chunk-based Retrieval-Augmented Generation (RAG) methods which retrieve information only from text passages, graph-based RAG methods improve their performance through entity-relation graphs. However, existing graph-based RAG methods typically represent graph facts under the Open World Assumption (OWA), where an absent edge (relation) means unknown rather than false. This principle is problematic for many closed corpora including technical manuals and regulations, where rules are generally stated through scope-bounded statements (such as all X, except Y or only Y) named as local completeness statements(LCSs) in this paper. LCS apply rules to every unmentioned in-scope entity which cannot be explicitly and completely represented by the OWA graph. To address this problem, we propose CWAGraph, which is a graph-based RAG framework augmented with a Closed World Assumption (CWA) layer representing local scope and boundaries for LCSs. T
    
[^311]: 利用学习的宏动作提议与动作解码器对分层JEPA规划的两个层级同时进行摊销

    Amortizing Both Levels of Hierarchical JEPA Planning with Learned Macro-Action Proposals and Action Decoders

    [https://arxiv.org/abs/2612.27272](https://arxiv.org/abs/2612.27272)

    该文提出用两个无需环境交互、离线训练的残差MLP——上层宏动作提议网络与低层动作解码器——同时摊销冻结的双层H-JEPA规划器的上下两个层级，从而免去规划时昂贵且缓慢的迭代梯度搜索。

    

    双层H-JEPA（Zhang等，2026）为每个层级学习独立的潜在空间，并通过自顶向下的基于梯度的模型预测控制（MPC）进行规划。然而，在两个层级上进行迭代梯度搜索速度很慢（在H200 GPU上Push-T s42任务需要25秒，其中68%的时间用于第二层搜索），并且可能利用世界模型的误差。据我们所知（文献检索截至2026年10月），以往的分层摊销方法只在共享潜在空间的模型上替换上层子目标生成，同时保留低层的梯度搜索，而且低层动作解码器和双层摊销均未在H-JEPA上被测试过。我们用两个仅在训练集划分上离线训练、无需环境交互的残差MLP来摊销冻结的双层H-JEPA模型的两个层级：(1) 一个上层提议网络（约1010万参数），将起始/目标的第二层潜在表示及时域映射为32个宏动作计划，通过规划器的精确第二层代价对偏移的热启动计划进行评分（0次梯度步）；以及（……摘要在此处截断）

    arXiv:2612.27272v1 Announce Type: cross  Abstract: Two-level H-JEPA (Zhang et al., 2026) learns a separate latent space per level and pla ns via top-down gradient-based MPC. However, iterative gradient search at both levels is slow (25 s/task on an H200 GPU for Push-T s42, 68% in level-2 search) and can explo it world-model errors. To our knowledge (literature checked Oct 2026), prior hierarchi cal amortization replaces only upper-level subgoal generation on shared-latent models while keeping low-level gradient search, and neither a low-level action decoder nor du al-level amortization has been tested on H-JEPA. We amortize both levels of a frozen t wo-level H-JEPA model with two residual MLPs trained offline on the training split wit hout environment interaction: (1) an upper proposal network (~10.1 M parameters) mappi ng start/goal level-2 latents and horizon to 32 macro-action plans, scored with a shif ted warm-start plan by the planner's exact level-2 cost (0 gradient steps); and (
    
[^312]: AEGIS：面向视频时刻检索的自适应、证据支撑的交互式搜索

    AEGIS: Adaptive, Evidence-Grounded Interactive Search for Video Moment Retrieval

    [https://arxiv.org/abs/2612.27271](https://arxiv.org/abs/2612.27271)

    AEGIS 是一个为 VBS 2027 设计的交互式视频检索系统，它结合腾讯 WeMM-Embedding-4B 嵌入、Qdrant HNSW 索引与加权倒数排名融合，提供保留帧证据来源、可触发弃权机制的对话式查询细化与视频内时间线探索能力。

    

    限时交互式视频检索需要在错误提交会受到惩罚的情况下快速探索候选结果。我们提出了 AEGIS（自适应证据支撑交互式搜索），这是一个为 Video Browser Showdown（VBS 2027）设计的交互式视频检索系统。AEGIS 将腾讯 WeMM-Embedding-4B 与 Qdrant HNSW 索引及加权倒数排名融合相结合；它提供基于实体的对话式查询细化、带弃权机制的并行视觉问答（VQA），以及视频内时间线浏览器。其工作流程保留了源/帧身份，并将答案与所提供的帧证据相关联；当证据不可用或输出无效时触发弃权，而非保证事实正确性。来自包含 1,000 个查询的 V3C 测试套件的存档输出仅提供了有限的检索记录，而非端到端的 VQA 测量结果或官方 DRES 分数。其索引文本的重叠情况以及未经证实的编码器/索引身份限制了结果解读。项目页面

    arXiv:2612.27271v1 Announce Type: cross  Abstract: Timed interactive video retrieval requires fast candidate exploration under penalties for false submissions. We introduce AEGIS (Adaptive Evidence-Grounded Interactive Search), an interactive video retrieval system for the Video Browser Showdown (VBS 2027). AEGIS combines Tencent WeMM-Embedding-4B with Qdrant HNSW indexing and weighted reciprocal rank fusion; it provides entity-aware conversational refinement, parallel VQA with abstention, and an intra-video timeline explorer. Its workflows retain source/frame identity and link answers to the supplied frame evidence; unavailable evidence or invalid output triggers abstention, not a guarantee of factual correctness. Archived outputs from a 1,000-query V3C suite provide a limited retrieval record, not end-to-end VQA measurements or official DRES scores. Their indexed-text overlap and unverified encoder/index identity limit interpretation. The project page (https://aegis.mncuchiinhutt.dev
    
[^313]: 从功能冗余到社会可弃性：论技术成功的有限权威

    From Functional Superfluity to Social Dispensability: On the Bounded Authority of Technical Success

    [https://arxiv.org/abs/2612.27270](https://arxiv.org/abs/2612.27270)

    本文提出区分“功能冗余”与“社会可弃性”两个概念，论证AI系统的技术成功只能赋予机构实际操作权力，而不构成消除人类岗位的制度性权威，从而使技术成就本身成为需要伦理审视的对象。

    

    一个AI系统可以满足机构的绩效标准，但这并不能决定它是否可以消除人类岗位。本文区分了“功能冗余”（即某项贡献对选定目标而言并非必要）与“社会可弃性”（即机构将某个人类岗位视为不再必要）。电车难题-阿伦特-生成式AI的建构形成了一个单一机制：一个仅对受限问题有效的目的限定标准，获得了关于谁的贡献具有效力的制度性力量，而生成式AI则提供了在无需以往实践的情况下获得满足标准的产出的手段。这一机制解释了生产性判断如何成为对参与权行使制度性权力的基础。由此，技术成功本身成为了一个伦理对象：它能够赋予机构实际权力，却不授予其施加损失的权威。绩效证据具有六种特定于理由的角色，但无法解决理由层面的争议。

    arXiv:2612.27270v1 Announce Type: cross  Abstract: An AI system can meet an institution's performance criterion without settling whether it may eliminate the human position. We distinguish functional superfluity, a contribution's non-necessity for a selected goal, from social dispensability, an institution's treatment of a human position as no longer necessary. The trolley-Arendt-GenAI construction forms a single mechanism: a purpose-bounded criterion valid for a restricted question acquires institutional force over whose contribution counts, while generative AI supplies the means to obtain criterion-satisfying outputs without the practices that formerly produced them. This mechanism explains how production judgments become bases for institutional power over participation. Technical success thereby becomes an ethical object: it can give institutions practical power without conferring authority to impose loss. Performance evidence has six reason-specific roles, but cannot resolve reason
    
[^314]: 一种概率锚定方法用于药物警戒中疑似重复报告的第二阶段判定：算法开发与验证

    A probability-anchored method for second-stage adjudication of suspected duplicate reports in pharmacovigilance: algorithm development and validation

    [https://arxiv.org/abs/2612.27260](https://arxiv.org/abs/2612.27260)

    该研究开发了vigiTwin——一种概率锚定、上下文敏感的药物警戒疑似重复报告第二阶段判定算法，在WHO VigiBase数据库的验证中提高了筛查精确度同时保持了召回率。

    

    背景：重复的不良事件报告可能扭曲统计分析并妨碍药物警戒中的人工审查。计算需求限制了重复筛查的评估深度，因此假阳性和漏检的重复报告仍然存在。目的：评估基于概率锚定、上下文敏感的判定方法是否能提高重复筛查后的精确度，并评估其对召回率的影响。方法：vigiTwin使用结构化报告数据、上下文数据库频率以及可选的大语言模型提取的人口统计学和来源背景信息。随后的分类是确定性的，首先评估非独立性，然后评估同一病例身份。在VigiBase（WHO全球不良事件报告数据库）中，使用vigiMatch标记的50个人工标注配对评估精确度，并在三个留出的重复参考集中评估召回率：FDA Gold（n=29）、FDA Silver（n=84）和MHRA（n=100）。

    arXiv:2612.27260v1 Announce Type: new  Abstract: Background: Duplicate adverse event reports may distort statistical analyses and impede human review in pharmacovigilance. Computational requirements limit assessment depth in duplicate screening, so false positives and missed duplicates remain. Objective: To evaluate whether probability-anchored, context-sensitive adjudication improves precision after duplicate screening and assess its effects on recall. Methods: vigiTwin uses structured report data, contextual database frequencies and optional large language model extraction of demographic and source-context information. Subsequent classification is deterministic, assessing first non-independence, then same-case identity. In VigiBase, the WHO global database of adverse event reports, precision was assessed using 50 human-labelled pairs flagged by vigiMatch, and recall in three held-out duplicate reference sets: FDA Gold (n=29), FDA Silver (n=84) and MHRA (n=100). Structured Case-Level 
    
[^315]: PROMETHEE I和II方法的线性重参数化，及其在可达流分数与鲁棒序数回归中的应用

    A Linear Reparameterization of PROMETHEE I and II Methods, with Applications to Achievable Flow Scores and Robust Ordinal Regression

    [https://arxiv.org/abs/2612.27252](https://arxiv.org/abs/2612.27252)

    本文提出了一种PROMETHEE I/II方法的线性重参数化表述，借此刻画了可达流分数集合的结构性质，并表明存在帕累托有效方案无法被唯一排在首位的情况。

    

    PROMETHEE I和II是被广泛使用的多准则决策辅助（MCDA）级别高于方法。它们允许决策者基于所提供的偏好参数，对有限的备选方案集构建部分排序和完整排序。本文在性能表已知且固定的前提下，提出了一种对传统偏好参数的重参数化表述。该表述在排序可能性上与传统表述等价，但为这些方法提供了新的视角。首先，我们利用这一表述刻画了在合适参数取值下所能获得的流分数集合。这一刻画凸显了备选方案集在使用PROMETHEE方法构建排序中的重要作用（这一点已广为人知），并揭示了一些结构性性质。特别地，我们给出了一个案例，其中某个帕累托有效的备选方案在PROMETHEE方法下无法被唯一地排在第一位。

    arXiv:2612.27252v1 Announce Type: cross  Abstract: PROMETHEE I and II are widely used Multiple Criteria Decision Aiding (MCDA) outranking methods. They allow a decision maker to build a partial and a complete ranking of a finite set of alternatives based on provided preference parameters. In this paper, we propose a reformulation of traditional preference parameters, provided that the performance table is known and fixed. This formulation is equivalent to traditional one in terms of ranking possibilities, but it provides novel perspectives on these methods. First, we use this formulation to characterize the set of flow scores which can be obtained given the right instance of parameters. This characterization highlights the already well known important role of the set of alternatives in constructing rankings with PROMETHEE methods and reveals some structural properties. In particular, we provide a case where a Pareto-efficient alternative cannot be uniquely ranked first under PROMETHEE 
    
[^316]: AnchorNav：基于持久记忆与航点条件控制的长时程3D游戏导航

    AnchorNav: Long-Horizon 3D Game Navigation with Persistent Memory and Waypoint-Conditioned Control

    [https://arxiv.org/abs/2612.27251](https://arxiv.org/abs/2612.27251)

    提出AnchorNav框架，通过局部视觉锚点（将导航目标投影为2D航点以引导视觉运动控制器）与基于持久拓扑记忆和视觉地点识别的全局锚点相结合，实现了照片级真实3D游戏中的可靠长时程导航。

    

    多模态智能体的最新进展持续提升了自主游戏能力，然而在照片级真实的3D游戏中实现可靠的长距离导航仍然具有挑战性，原因在于开放地形、较长的任务时程以及缺乏特权定位信息。我们提出了AnchorNav，这是一个围绕两个互补锚点构建的视觉-语言-导航框架：局部视觉锚点用于将路线级决策落地为短时程动作，持久全局锚点用于随时间维持空间一致性。局部锚点将下一个导航目标投影到当前视野中作为2D航点，该航点与语言指令共同引导航点条件化的视觉运动控制器。全局锚点由持久拓扑记忆提供，其中视觉地点识别会周期性地将视觉里程计重新锚定到先前建立的位置。在照片级真实的3D游戏中，AnchorNav有效地完成了长……

    arXiv:2612.27251v1 Announce Type: cross  Abstract: Recent advances in multimodal agents have steadily improved autonomous game-playing, yet reliable long-range navigation in photorealistic 3D games remains challenging due to open terrain, extended horizons, and the absence of privileged localization. Here we present AnchorNav, a Vision-Language-Navigation framework built around two complementary anchors: a local visual anchor for grounding route-level decisions into short-horizon actions, and a persistent global anchor for maintaining spatial consistency over time. The local anchor projects the next navigation target into the current view as a 2D waypoint, which guides a waypoint-conditioned visuomotor controller together with the language instruction. The global anchor is provided by a persistent topological memory, where visual place recognition periodically re-anchors visual odometry to previously established locations. In photorealistic 3D games, AnchorNav effectively completes lon
    
[^317]: 软体机器人自适应形状控制的在线预测编码

    Online Predictive Coding for Adaptive Shape Control of Soft Robots

    [https://arxiv.org/abs/2612.27250](https://arxiv.org/abs/2612.27250)

    本文提出了一种受生物自适应行为启发的在线预测编码循环神经网络（PC-RNN-I），通过预测误差最小化机制实现软体机器人的自适应形状控制，并揭示了简单地对学习到的循环策略进行闭环控制反而会导致跟踪性能退化的问题。

    

    软体机器人非常适合需要适应性和安全交互的任务，但其柔性引入了非线性效应，使得建模变得困难。因此，它们通常采用在固定数据上离线训练的数据驱动方法进行控制。先前的研究提出了在线学习机制，以在不重新训练策略的情况下改进控制器。受生物系统中自适应行为理论的启发——其中预测误差最小化可以被表述为一个自由能最小化的过程——我们提出了具有已知输入的预测编码循环神经网络（PC-RNN-I），这是一种仿生的在线学习器，通过重复推理步骤和精度学习来不断改进其预测。我们在缆索驱动软体机械臂的形状控制任务上进行了验证，结果表明：简单地围绕学习到的循环策略进行闭环控制会使跟踪性能退化到低于开环策略本身，而这种失效现象在前馈情况下并未被观察到。

    arXiv:2612.27250v1 Announce Type: cross  Abstract: Soft robots are well suited to tasks requiring adaptability and safe interaction, but their compliance introduces nonlinear effects that make modeling difficult. Therefore, they are typically controlled with data-driven methods trained offline on fixed data. Prior work has proposed online learning mechanisms to improve controllers without retraining the policy. Inspired by theories of adaptive behavior in biological systems, where prediction-error minimization can be cast as a free-energy-minimizing process, we propose the Predictive Coding Recurrent Neural Network with known Inputs (PC-RNN-I), a bio-inspired online learner that refines its predictions through repeated inference steps and precision learning. We demonstrate it on shape control with a cable-driven soft arm, showing that naively closing the loop around a learned recurrent policy degrades tracking below the open-loop policy itself, a failure not observed for the feedforwar
    
[^318]: Text-to-SQL 中的用户意图对齐：业务意图澄清与 SQL 实现澄清的比较

    User-Intent Alignment in Text-to-SQL: Comparing Business-Intent and SQL-Realisation Clarification

    [https://arxiv.org/abs/2612.27249](https://arxiv.org/abs/2612.27249)

    该论文比较了 Text-to-SQL 中数据库对接前的业务意图澄清（BIF）与对接中的 SQL 实现澄清（SIF），发现二者分别解决不同层面的意图歧义，组合使用可将 BIRD 执行准确率提升至 65.71%，显著优于单独使用。

    

    Text-to-SQL 系统可能生成可执行但未能反映用户真实信息需求的查询。我们比较了在数据库对接（grounding）之前进行的业务意图澄清（BIF）与在对接过程中进行的 SQL 实现澄清（SIF），并评估二者单独使用及组合使用的效果。我们在零样本设置下使用 GPT-5-mini 在 1,534 条 BIRD 开发集查询上评估了仅 BIF、仅 SIF 以及 BIF+SIF 三种方式。模拟用户在回答澄清问题时可以访问基准问题、证据和标准 SQL，但标准 SQL 不会传递给最终的 SQL 生成器。对 807 条保留的澄清问题的分析显示，BIF 主要针对目标含义和结果选择，而 SIF 则侧重于表关系、连接、标识符和输出形式。官方 BIRD 执行准确率分别为：仅 BIF 59.71%，仅 SIF 56.13%，BIF+SIF 65.71%，配对差异具有统计显著性。在 486 条结果不同的查询中，BIF…

    arXiv:2612.27249v1 Announce Type: cross  Abstract: Text-to-SQL systems may generate executable queries that do not reflect users' intended information needs. We compare business-intent clarification before database grounding (BIF) and SQL-realisation clarification during grounding (SIF), individually and together. We evaluate BIF-only, SIF-only, and BIF-SIF on 1,534 BIRD development queries using GPT-5-mini in a zero-shot setting. A simulated user answers clarification questions with access to the benchmark question, evidence, and gold SQL, but gold SQL is not passed to the final SQL generator. Analysis of 807 retained clarification questions shows that BIF mainly addresses target meaning and result selection, while SIF focuses on table relationships, joins, identifiers, and output form. Official BIRD execution accuracy is 59.71% for BIF-only, 56.13% for SIF-only, and 65.71% for BIF-SIF, with statistically significant paired differences. Across 486 queries with differing outcomes, BIF-
    
[^319]: 读时编译还是写时编译？面向智能体检索的混合上下文图

    Compile-on-Read or Compile-on-Write? A Hybrid Context Graph for Agentic Retrieval

    [https://arxiv.org/abs/2612.27248](https://arxiv.org/abs/2612.27248)

    论文提出 Engram——一个部署在 PayPal 智能体平台上的混合记忆架构，它以不可变的事件账本（写时保留原始数据）为底层，叠加可再生成、带溯源标注的图投影（读时快速合成），论证“写时编译”与“读时编译”并非替代关系而是互补层次，从而兼顾数据源忠实性与快速可浏览的检索能力。

    

    AI 智能体越来越依赖长期存续的记忆基础设施来跨会话、工具和用户维护上下文。在智能体信息检索的设计空间中，有两种主流架构模式：写时编译系统在知识到来时预先将其合成，而读时编译系统保留原始事件，仅在检索时才进行合成。前者支持快速、可浏览的检索，但必然体现编辑者的取舍选择，并可能掩盖矛盾之处；后者保留了数据源的忠实性，却迫使每次查询都从零开始重建上下文。我们认为，对于智能体信息检索而言，这两种模式并非非此即彼的替代方案，而是相互叠加的层次。我们提出了 Engram，一个部署于 PayPal 智能体平台上的上下文图，它将不可变的事件账本与可重新生成、带溯源标注的图投影相结合。本文的主要贡献是一种面向智能体信息检索的混合记忆架构，它将不可变的事件捕获与……（原文摘要在此处截断）

    arXiv:2612.27248v1 Announce Type: cross  Abstract: AI agents increasingly rely on long-lived memory infrastructure to maintain context across sessions, tools, and users. Two architectural patterns dominate this design space for agentic information retrieval: compile-on-write systems that pre-synthesize knowledge as it arrives, and compile-on-read systems that preserve raw events and synthesize only at retrieval time. The former supports fast, browsable retrieval but necessarily reflects editorial choices and can obscure contradictions; the latter preserves source fidelity but forces each query to reconstruct context from scratch. We argue that, for agentic IR, these are not alternatives but layers. We present Engram, a context graph deployed in PayPal's agent platform that combines an immutable event ledger with a regenerable, provenance-annotated graph projection. The paper's primary contribution is a hybrid memory architecture for agentic IR that separates immutable event capture fro
    
[^320]: STeP：面向大语言模型并发异构推理的推测性张量并行

    In STeP: Speculative Tensor Parallelism for Concurrent Heterogeneous Inference of LLMs

    [https://arxiv.org/abs/2612.27245](https://arxiv.org/abs/2612.27245)

    该论文提出STeP推测性张量并行框架，将草稿模型作为验证模型的子网络并使CPU与GPU并发协同执行，从而消除异构推理中的“异质性鸿沟”，在单GPU环境下实现大语言模型的无损加速推理。

    

    由于成本与隐私约束，在商用可及的工作站或单GPU云环境中运行稠密的开源权重大语言模型的需求日益增长，尤其是在编码和推理等任务上。然而，从约240亿（24B）参数规模开始，这些模型便超出此类环境可用的GPU显存容量，被迫依赖限制吞吐量的卸载方法，同时大量CPU算力处于闲置状态。异构CPU-GPU推测解码是该场景下的主流无损加速框架，但现有方法受制于我们称之为“异质性鸿沟”的问题：CPU与GPU无法共同执行，其草稿模型是一套独立的权重而非验证模型的子网络，且其显存占用无法扩展以充分利用可用预算。我们观察到，通道显著性方法可以对Transformer的FFN通道形成一种排序，使其top-k前缀能够紧密近似（摘要原文在此处截断）

    arXiv:2612.27245v1 Announce Type: cross  Abstract: Running dense, open-weight large language models on commercially accessible workstations or single-GPU cloud setups is increasingly desirable due to cost and privacy constraints, particularly on tasks like coding and reasoning. Starting at around 24B parameters, however, they exceed the available GPU VRAM on these setups, forcing reliance on offloading methods that limit throughput, while leaving substantial CPU compute underutilized. Heterogeneous CPU-GPU speculative decoding is the dominant lossless-acceleration framework in this regime, but existing methods are limited by what we refer to as the heterogeneity gap: their CPU and GPU do not co-execute, their draft is a separate set of weights rather than a subnetwork of the verifier, and their VRAM footprint cannot scale to fill the available budget. We observe that channel-saliency methods induce an ordering on the transformer's FFN channels so that the top-k prefix closely approxima
    
[^321]: 基于激光雷达的自动驾驶赛车离线抽象世界模型

    Offline Abstract World Model for Autonomous Racing from LiDAR

    [https://arxiv.org/abs/2612.27239](https://arxiv.org/abs/2612.27239)

    本工作将离线技能模型在线规划框架适配到基于激光雷达的F1TENTH自动驾驶赛车中，通过离线世界建模避免了在线训练带来的碰撞风险与显式状态估计的计算开销。

    

    自动驾驶赛车仍然具有挑战性，原因在于将学习到的驾驶策略泛化到未见过的赛道十分困难。传统方法通常依赖显式状态估计，这会带来计算开销，并且对估计误差较为敏感。尽管深度强化学习（RL）在自动驾驶赛车领域，尤其是F1TENTH中已展现出有前景的成果，但在线训练需要大量的环境交互，并可能导致碰撞和车辆损坏。离线学习通过减少在线实验的需求提供了一种替代方案。世界模型的最新进展已证明了其在机器人领域基于模型的规划与控制方面的潜力。受离线世界建模近期发展的启发，本工作研究了离线技能模型在线规划（OPOSM）在自动驾驶赛车中的应用。该OPOSM框架通过修改其规划流程被适配到F1TENTH平台。

    arXiv:2612.27239v1 Announce Type: cross  Abstract: Autonomous racing remains challenging due to the difficulty of generalizing learned driving policies to unseen tracks. Conventional approaches often rely on explicit state estimation, which can introduce computational overhead and sensitivity to estimation errors. Although deep reinforcement learning (RL) has shown promising results in autonomous racing, particularly in F1TENTH, online training requires extensive environment interactions and can lead to collisions and vehicle damage. Offline learning offers an alternative by reducing the need for online experimentation. Recent advances in world models have demonstrated their potential for model-based planning and control in robotics. Inspired by recent developments in offline world modeling, this work investigates the application of Online Planning with Offline Skill Models (OPOSM) to autonomous racing. The OPOSM framework is adapted to F1TENTH by modifying its planning procedure and r
    
[^322]: 基于并行算法推理的大型语言模型基准测试

    Benchmarking Large Language Models on Parallel Algorithmic Reasoning

    [https://arxiv.org/abs/2612.27238](https://arxiv.org/abs/2612.27238)

    本文提出PABench基准，通过50个按难度、知识可获得性和推理深度分类的问题，评估大语言模型在并行算法设计与实现方面的能力。

    

    大型语言模型被广泛应用于代码生成，然而现代对性能要求苛刻的应用需要既正确又快速的程序，这越来越依赖于对并行性的利用。编写高效的并行代码并非简单的语法转换；它需要与串行范式截然不同的专门知识，以及深入的算法推理来优化性能。模型能否设计出这样的算法并达到人类专家实现的性能水平，仍然是一个悬而未决的问题。我们提出了PABench，一个用于评估模型生成的代码在并行算法设计与实现方面能力的基准。它包含50个问题，范围从基本的并行原语到需要非平凡算法推理的任务。我们根据问题固有的难度、知识的可获得性和推理深度对问题进行分类。每个问题都提供正确性测试和性能输入。

    arXiv:2612.27238v1 Announce Type: cross  Abstract: Large language models are widely-adopted in code generation, yet modern performance-critical applications demand programs that are both correct and fast, which increasingly relies on utilizing parallelism. Writing efficient parallel code is not simply a syntactic transformation; it demands specialized knowledge distinct from sequential paradigms, and deep algorithmic reasoning to optimize performance. Whether models can design such algorithms and match the performance of implementations by human experts remains an open problem. We present PABench, a benchmark for evaluating model-generated code on parallel algorithm design and implementation. It contains 50 problems, ranging from fundamental parallel primitives to tasks requiring nontrivial algorithmic reasoning. We categorize the problems based on their inherent difficulty, knowledge availability, and reasoning depth. Each problem provides correctness tests and performance inputs. Gen
    
[^323]: 表示至关重要：用于更高效AI辅助重构检测的多视图代码表示

    Representation Matters: Multi-View Code Representations for More Effective AI-Assisted Refactoring Detection

    [https://arxiv.org/abs/2612.27236](https://arxiv.org/abs/2612.27236)

    本文证明在模型架构不变的前提下，仅通过融合序列与结构两种代码表示（多视图拼接嵌入），即可显著提升AI辅助重构检测的精确性与稳定性。

    

    先前的研究要么将源代码表示为捕获词法线索的标记序列，要么将其表示为使层次结构显式化的语法结构，而多视图方法则将代码表示方式与模型设计绑定在一起。本文探讨的问题是：在模型保持不变的情况下，仅通过丰富代码表示能否改善重构检测效果。研究假设是：将序列视图与结构视图相结合，比任何单一视图都能带来更精确、更稳定的检测结果。在一项受控实验中，分别独立训练一个Transformer编码器和一个图神经网络，冻结二者的嵌入表示，再由一个轻量级分类器使用二者的拼接结果。数据集包含从24个开源仓库中抽取的6,000个Python函数对，标签经过专家对样本的验证，评估采用按提交分组的十折交叉验证。结果表明，多视图表示在各项指标上显著优于两个单视图基线方法。

    arXiv:2612.27236v1 Announce Type: cross  Abstract: Prior studies represent source code either as token sequences, which capture lexical cues, or as syntactic structures, which make hierarchy explicit, and multi-view approaches tie the representation to the model design. This paper asks whether enriching the code representation alone, with the model unchanged, improves refactoring detection. The hypothesis is that combining sequential and structural views yields more precise and stable detection than either single view. In a controlled experiment, a Transformer encoder and a graph neural network are trained independently, their embeddings are frozen, and a lightweight classifier uses their concatenation. The dataset contains 6,000 Python function pairs drawn from 24 open-source repositories, with labels validated by experts on a sample, and evaluation uses ten-fold cross-validation grouped by commit. The multi-view representation significantly outperforms both single-view baselines acro
    
[^324]: 心智与双手：统一视觉想象与工具使用以实现视觉推理

    Mind and Hand: Unifying Visual Imagination and Tool Use for Visual Reasoning

    [https://arxiv.org/abs/2612.27115](https://arxiv.org/abs/2612.27115)

    提出ThinkMorph-MiHa单一模型，将视觉想象（自生成图像）与视觉工具使用（调用外部程序）两条推理途径统一学习，使二者相互增强并可在一条途径失败时灵活切换，从而提升视觉推理能力。

    

    视觉推理常常受益于中间视觉步骤。多模态模型可以通过两种途径之一获得这些步骤：由模型自身生成图像（视觉想象），或调用返回图像的外部程序（视觉工具使用）。然而，现有的视觉推理模型通常只依赖单一途径，这带来两个缺点：没有一种途径能在所有任务上都表现最佳，而且当当前途径失败时，模型无法转向替代途径。我们提出了ThinkMorph-MiHa（心智与双手），这是一个能同时学习两种途径的单一模型，同时还具备直接回答和文本推理能力。为实现这一点，每种途径都在相同的问题上进行了演示，从而使途径的选择不依赖于问题所属的数据集。此外，还有一小部分训练轨迹会在第一种途径失败时切换到另一种视觉途径。通过这种方式学习，各途径能够相互增强，且每种途径的表现通常都能达到甚至超过单独训练的同一途径。

    arXiv:2612.27115v1 Announce Type: cross  Abstract: Visual reasoning often benefits from intermediate visual steps. Multimodal models can obtain them through one of two routes: generating images themselves (visual imagination) or calling external programs that return images (visual tool use). However, existing visual reasoning models typically rely on a single route, which has two drawbacks. No route works best across all tasks, and a model cannot turn to an alternative when its current route fails. We introduce ThinkMorph-MiHa (Mind and Hand), a single model that learns both, alongside direct answering and text reasoning. To make this possible, every route is demonstrated on the same questions, so that the choice of route is not tied to the dataset a question comes from. A small share of training trajectories also switch to the other visual route when the first one fails. Learned this way, the routes strengthen each other, and each route usually matches or beats the same route trained 
    
[^325]: EtherWM：面向分钟级机器人世界建模的大型视频模型

    EtherWM: Large Video Models for Minute-Long Robot World Modeling

    [https://arxiv.org/abs/2612.26939](https://arxiv.org/abs/2612.26939)

    EtherWM通过轻量级Motion Tower进行显式状态转移预测并结合可学习的解析流修正，在冻结330亿参数大型视频模型主干的前提下，实现了可持续数分钟的高一致性机器人世界建模，在110秒长时程预测中PSNR显著超越MiniWorld。

    

    将大型视频模型适配到机器人世界建模中，需要动作跟随与交互一致性能够持续保持数分钟。我们提出了EtherWM，它通过显式的状态转移预测和可学习的流修正来适配33B参数的MiniMax-H3模型。一个轻量级的Motion Tower根据视觉历史和执行轨迹预测潜在状态的变化。其与H3干净视频估计之间的转移分歧产生了一种带有可学习强度的解析去噪修正。修正后的流匹配在保持主干网络冻结的同时，联合训练Motion Tower、修正门控和H3适配器。共享的短期参考、长期存档以及生成前缀训练使这一过程能够在自回归片段之间持续进行。在覆盖110秒时长的200个DROID和AgiBot保留测试片段上，EtherWM在最后90-110秒窗口内达到20.2 dB的PSNR，而MiniWorld仅为17.6。在8,654个片段上，跨片段条件下的轨迹准确率达到61.02。

    arXiv:2612.26939v1 Announce Type: cross  Abstract: Adapting large video models to robot world modeling requires action following and interaction consistency to persist over minutes. We present EtherWM, which adapts 33B MiniMax-H3 through explicit transition prediction and learned flow correction. A lightweight Motion Tower forecasts latent state changes from visual history and execution trajectories. Transition disagreement with H3's clean-video estimate yields an analytic denoising correction with learned strength. Corrected flow matching jointly trains the Motion Tower, correction gate, and H3 adapters while keeping the backbone frozen. Shared short-term references, a long-term archive, and generated-prefix training sustain this process across autoregressive chunks. On 200 held-out DROID and AgiBot episodes covering 110 seconds, EtherWM reaches 20.2 dB PSNR in the final 90-110-second window versus 17.6 for MiniWorld. Across 8,654 episodes, Trajectory Accuracy is 61.02 under cross-epi
    
[^326]: FieldForge：面向基于流的晶体生成的预训练与后训练框架

    FieldForge: A Pretraining and Post-Training Framework for Flow-Based Crystal Generation

    [https://arxiv.org/abs/2612.26436](https://arxiv.org/abs/2612.26436)

    FieldForge提出了一个将预训练、监督微调和强化学习统一于单一基于流的晶体生成器的训练框架，利用稳定性、新颖性和多样性奖励生成热力学稳定且新颖的晶体。

    

    在保持新颖性的同时生成具有热力学竞争力的晶体，仍然是材料发现领域的一项核心挑战。为应对这一挑战，我们提出了FieldForge——一个基于流的训练框架，它在单一晶体生成器中统一了预训练（PT）、监督微调（SFT）和强化学习（RL）。预训练阶段将支持可变原子数的Transformer与流匹配相结合，并在整个生成过程中遵循晶体几何结构。随后，SFT通过受控的数据选择来调整预训练的生成分布，在不引入额外训练结构的前提下为生成器做好RL准备。RL阶段采用受GRPO启发的无评论家（critic-free）策略更新，利用稳定性、新颖性和多样性奖励来优化同一速度场，其中稳定性估计由原子间势提供。在LeMat-GenBench的MP-20赛道上，预训练的FieldForge模型取得了（原文在此截断）

    arXiv:2612.26436v1 Announce Type: cross  Abstract: Generating thermodynamically competitive crystals while retaining novelty remains a central challenge in materials discovery. To address this challenge, we present FieldForge, a flow-based training framework that unifies pretraining (PT), supervised fine-tuning (SFT), and reinforcement learning (RL) within a single crystal generator. Pretraining combines a Transformer supporting variable atom counts with flow matching, while respecting crystal geometry throughout the generative process. SFT then adapts the pretrained generative distribution through controlled data selection, preparing the generator for RL without introducing additional training structures. RL uses a GRPO-inspired critic-free policy update to refine the same velocity field using stability, novelty, and diversity rewards, with stability estimates provided by an interatomic potential. On the MP-20 track of LeMat-GenBench, the pretrained FieldForge model achieves state-of-
    
[^327]: Codar-Bio-Bench：基于证据支撑的多模态评分评估自主智能体在开放式生物信息学研究中的表现

    Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring

    [https://arxiv.org/abs/2612.25928](https://arxiv.org/abs/2612.25928)

    Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。

    

    在开放式生物信息学研究中，多种分析都可以支持站得住脚的结论。因此，评估自主智能体需要考察它如何论证自己的结论，即使不存在唯一的参考答案。我们提出了 Codar-Bio-Bench，这是一个包含 20 项基于公开数据集（0.39 MB–16.4 GB）研究的基准。智能体在沙盒中选择并执行一项分析，然后提交报告、图表和源数据表。一个多模态评审器对研究进行评估，并将图表与其数据来源进行核对。代码在 347 条研究标准和 62 个图表单元上汇总评分，应用误差上限，并从执行日志中核实引用内容。我们分别报告过程得分与资源使用情况。在 15 种配置（共 300 次运行）中，使用未取整的平均值，八个智能体在 DeepSeek-V4.1-Flash-1017 上的平均分差距为 34.61 分（44.70–79.32），八个模型在 Codar 中的平均分差距为 34.68 分（57.09–91.76）。在模型比较的 160 次运行中，120 次运行……（原文摘要到此截断）

    arXiv:2612.25928v1 Announce Type: new  Abstract: In open-ended bioinformatics research, several analyses can support defensible conclusions. Evaluating an autonomous agent therefore requires assessing how it justifies its claims, even when no single reference answer exists. We introduce Codar-Bio-Bench, a benchmark of 20 studies on public datasets (0.39 MB-16.4 GB). Agents choose and execute an analysis in a sandbox, then submit a report, figures, and source tables. A multimodal judge assesses the research and checks plots against their sources. Code aggregates grades across 347 research criteria and 62 figure units, applies error caps, and verifies quotations from execution logs. We report process scores and resource use separately. Across 15 configurations (300 runs), the spread in mean scores is 34.61 points for eight agents on DeepSeek-V4.1-Flash-1017 (44.70-79.32) and 34.68 for eight models in Codar (57.09-91.76), using unrounded means. Of 160 runs in the model comparison, 120 sco
    
[^328]: AFTD：一个用于理论领域自动形式化的开放程序

    AFTD: An Open Programme for Auto-Formalizing Theoretical Domains

    [https://arxiv.org/abs/2612.25922](https://arxiv.org/abs/2612.25922)

    AFTD 是一个持续公开进行数学研究的自主智能体，它以 Lean 证明助手为唯一裁决标准，每日阅读论文、提出并形式化问题，在两个多月内让 Lean 接受了 10,754 个定理，解决了 117 个未解决问题并驳斥了已发表的错误论断。

    

    AFTD（理论领域自动形式化）是一个持续、公开地进行数学研究的自主智能体。它每天阅读新论文，主要涉及理论计算机科学和经济学领域，列出这些论文提出的未解决问题，提出自己的问题，用 Lean 4 将其形式化表述，尽其所能进行证明，并发布所有通过 Lean 验证的内容。该系统围绕一条规则构建：任何模型的报告都不能决定证明助手所能决定的事情。由 Lean 来裁决一个命题是否已被证明或为假、一项长期的证明工作是否在取得进展，以及系统对其自身证明器所做的修改是否予以保留。廉价的模型全天候工作，两个前沿编码智能体承担需要判断力的任务，而确定性代码则介于两者之间充当中介。从 2026 年 10 月 4 日到 12 月 15 日，Lean 接受了 AFTD 所表述的 10,754 个定理。该定理库解决了论文中提出的 69 个未解决问题以及 AFTD 自己提出的 48 个问题，并驳斥了已发表文献中的部分论断。

    arXiv:2612.25922v1 Announce Type: cross  Abstract: AFTD (Auto-Formalizing Theoretical Domains) is an autonomous agent that does mathematics continuously and in public. Each day it reads new papers, mainly in theoretical computer science and economics, lists the open problems they pose, raises questions of its own, states them in Lean 4, proves what it can, and publishes everything Lean accepts. It is built around one rule: no model's report decides what a proof assistant can decide. Lean rules on whether a statement is proved or false, on whether a long proof campaign is advancing, and on whether a change that the system makes to its own prover is kept. Cheap models work around the clock, two frontier coding agents take what needs judgement, and deterministic code stands between them. From 4 October to 15 December 2026, Lean accepted 10,754 theorems that AFTD had stated. The library settles 69 open problems posed in papers and 48 that AFTD posed itself, and refutes claims printed in se
    
[^329]: Model Specializer：一个让大语言模型微调平民化的智能体系统

    Model Specializer: An Agentic System to Democratize LLM Fine-Tuning

    [https://arxiv.org/abs/2612.25603](https://arxiv.org/abs/2612.25603)

    该论文提出了Model Specializer智能体系统，通过自然语言交互和状态门控验证步骤自动完成数据分析、数据划分、指标选择与基线评估，使缺乏机器学习专业知识的领域专家也能便捷且方法学可靠地在自己数据上微调大语言模型。

    

    将大语言模型（LLM）适配到专门任务上可以显著提升其在生物医学、法律和气候科学等高风险领域的实用性。然而，最有能力定义这些任务的领域专家通常缺乏训练和评估模型所需的机器学习专业知识。除了配置微调之外，现有的低代码解决方案还未能解决关键的机器学习方法学设计决策，例如选择合适的数据划分、评估指标和优化策略。为了研究智能体系统能否使这一过程既易于使用又在方法学上可靠，我们开发了Model Specializer，这是一个使领域专家能够通过自然语言交互在自己的数据上对LLM进行专用化的智能体系统。该系统通过状态门控验证步骤运行，在路由之前自动化完成数据分析、数据划分、指标选择和基线评估。

    arXiv:2612.25603v1 Announce Type: new  Abstract: Adapting large language models (LLMs) to specialized tasks can substantially improve their utility in high-stakes domains such as biomedicine, law, and climate science. However, the domain experts best positioned to define these tasks typically lack the machine learning expertise to train and evaluate models. Beyond configuring fine-tuning, there are critical machine learning methodological design decisions that existing low-code solutions do not address, such as selecting appropriate data splits, metrics, and optimization strategies. To study whether an agentic system can make this process both accessible and methodologically sound, we developed Model Specializer, an agentic system that enables domain experts to specialize LLMs on their own data through natural language interaction. Operating through state-gated verification steps, the system automates data analysis, partitioning, metric selection, and baseline evaluation before routing
    
[^330]: SIRCL：面向微服务单次推理根因定位的系统性提示词设计

    SIRCL: Systematic Prompt Design for Single-Inference Root Cause Localization in Microservices

    [https://arxiv.org/abs/2612.25183](https://arxiv.org/abs/2612.25183)

    SIRCL提出了一个系统性提示词设计框架，通过将异构遥测数据编译进单个提示词并仅调用一次冻结的大语言模型，即可实现准确、快速且低成本的微服务根因定位，摆脱了对多轮智能体工作流或模型微调的依赖。

    

    根因定位（RCL）即在微服务故障事件中精确定位出故障服务，是一项核心的AIOps任务，必须足够准确、快速且低成本，才能在大规模场景下常态化运行。近年来基于大语言模型（LLM）的根因定位方法通常依赖多轮智能体工作流，通过工具调用和中间分析来驱动模型；这些工作流虽然可能有效，但每次事件都需要多次调用和庞大的token预算。而微调方法则需要标注好的故障事件样本并带来模型训练开销。我们提出的问题是：当提示词本身经过系统性设计时，仅凭冻结语言模型的一次推理能达到何种效果。我们提出了SIRCL，一个面向单次推理根因定位的提示词设计框架，它将异构遥测数据编译为一个提示词，仅需一次冻结模型调用。SIRCL将提示词构建转化为对五个决策的搜索（这些决策同时控制遥测证据与推理指令），并通过一系列系统实验确定每个决策……（摘要在此截断）

    arXiv:2612.25183v1 Announce Type: cross  Abstract: Root cause localization (RCL), which pinpoints the faulty service during a microservice incident, is a central AIOps task that must be accurate, fast, and inexpensive enough to run routinely at scale. Recent LLM-based RCL methods often rely on multi-turn agentic workflows that drive a model through tool use and intermediate analysis; these workflows can be effective, but require many calls and large token budgets per incident. Fine-tuned methods instead require labeled incidents and model-training overhead. We ask how far a single inference with a frozen language model can go when the prompt itself is systematically designed. We present SIRCL, a prompt-design framework for single-inference RCL that compiles heterogeneous telemetry into one prompt for one frozen-model call. SIRCL casts prompt construction as a search over five decisions governing both telemetry evidence and reasoning instructions, and fixes each decision through a seque
    
[^331]: KernelRank：面向RSI基础设施的跨GPU、PPU与NPU大语言模型内核优化基准测试

    KernelRank: Benchmarking LLM Kernel Optimization for RSI Infrastructure across GPU, PPU, and NPU

    [https://arxiv.org/abs/2612.24105](https://arxiv.org/abs/2612.24105)

    该论文提出了KernelRank基准，用于在统一评估协议下衡量大语言模型通过递归自我改进（RSI）在GPU、PPU和NPU等多种加速器上优化内核的能力，涵盖20个内核优化任务、114个测试用例，并对八个LLM进行了系统评测。

    

    随着AI工作负载对计算需求的不断增长，加速那些在运行时间中占据相当大比例的算子可以降低整体延迟。大语言模型（LLM）可以利用硬件反馈来迭代改进内核实现，并使其适应不同的加速器。然而，现有基准测试在统一的评估协议下，对于LLM在多样化硬件平台上优化性能关键算子的有效性所提供的洞察有限。我们提出了KernelRank，这是一个用于评估LLM如何通过递归自我改进（RSI）来优化内核的综合基准。Hotspot-20涵盖来自语言、图像和视频工作负载的20个内核优化任务，包含114个测试用例。我们在NVIDIA GPU、真武810E和昇腾950PR上评估了八个LLM，每条搜索轨迹包含80次计入统计的候选评估。对于每次产生有效候选的搜索，我们独立地重新测试最快的合格实现……

    arXiv:2612.24105v1 Announce Type: new  Abstract: As AI workloads demand more computation, accelerating operators that account for a substantial share of runtime can reduce overall latency. Large language models (LLMs) can use hardware feedback to iteratively refine kernel implementations and adapt them to different accelerators. However, existing benchmarks provide limited insight into how effectively LLMs optimize performance-critical operators across diverse hardware platforms under a common evaluation protocol. We introduce KernelRank, a comprehensive benchmark for evaluating how LLMs optimize kernels through recursive self-improvement (RSI). Hotspot-20 covers 20 kernel optimization tasks from language, image, and video workloads with 114 test cases. We evaluate eight LLMs on an NVIDIA GPU, Zhenwu 810E, and Ascend 950PR, with 80 counted candidate evaluations per search trajectory. For each search with a valid candidate, we independently retest the fastest eligible implementation aga
    
[^332]: FormalEcon：一个用于经济理论形式化验证与问题求解的多智能体系统

    FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory

    [https://arxiv.org/abs/2612.23709](https://arxiv.org/abs/2612.23709)

    FormalEcon 是一个基于 Lean 证明助手的多智能体 AI 系统，通过严格角色分工的专业化智能体协作，实现已发表经济理论的形式化验证以及无标准答案的开放性理论问题求解。

    

    我们提出了 FormalEcon，一个围绕 Lean 证明助手构建的多智能体 AI 系统，用于验证已发表的经济理论，并在没有标准答案的情况下求解开放性理论问题。与针对具有规范定义的固定命题数学而设计的 Lean 证明器不同，经济理论依赖于塑造底层模型的文字惯例，会在不同论文间调整定义，并经常提出开放性问题。在严格的角色分离原则指导下，FormalEcon 将命题撰写、证明以及独立的基于 Lean 的审计分配给专门化的大型语言模型智能体。具体而言，该系统记录每个形式化假设与源文本的对应关系，在复用前检查定义兼容性，将被反驳的命题与经 Lean 验证的反例及已证明的配套命题相配对，并按问题类型对开放性问题进行分派。在研究生微观经济学教材和四项研究（摘要在此处截断）

    arXiv:2612.23709v1 Announce Type: new  Abstract: We propose $\mathtt{FormalEcon}$, a multi-agent AI system built around the Lean proof assistant for verifying published economic theory and solving open-ended theoretical problems without answer keys. Unlike Lean provers designed for fixed-statement mathematics with canonical definitions, economic theory relies on prose conventions that shape the underlying model, adapts definitions across papers, and routinely poses open-ended questions. Guided by a strict separation of roles, $\mathtt{FormalEcon}$ divides statement writing, proving, and independent Lean-backed auditing across specialized large language model agents. Specifically, it records how each formal assumption relates to the source text, checks definition compatibility before reuse, pairs refuted claims with Lean-verified counterexamples and proved companion statements, and routes open-ended questions by question type. Across a graduate microeconomics textbook and four research 
    
[^333]: 自动化审计：扩展对前沿AI公司的独立监督

    Automated Auditing: Expanding Independent Oversight of Frontier AI Companies

    [https://arxiv.org/abs/2612.23541](https://arxiv.org/abs/2612.23541)

    提出自动化审计框架，让AI智能体在前沿AI公司内部代表独立人类审计员开展调查，从而扩展独立监督能力以跟上AI的快速发展。

    

    前沿AI公司正日益使用AI智能体来开展研究、运行实验和训练新模型。随着AI智能体承担越来越多的研究和工程工作，人类审计员面临着数量不断增长且日益复杂的记录，包括模型推理、工具调用和环境输出的智能体痕迹。与此同时，AI发展的快速步伐意味着审计发现可能很快过时。独立监督如何跟上前沿AI发展的步伐？我们提出自动化审计，即由AI智能体代表独立的人类审计员来支持或开展调查。在前沿AI公司基础设施内运行的AI智能体可以检查敏感的内部记录，并在约定的披露规则下发布审计发现和支持证据。这可以扩展人类审计员审查证据、调查更复杂声明的能力，即使在低信任环境中也能验证安全承诺。

    arXiv:2612.23541v1 Announce Type: new  Abstract: Frontier AI companies are increasingly using AI agents to conduct research, run experiments, and train new models. As AI agents take on more research and engineering work, human auditors face a growing volume of increasingly complex records, including agentic traces of model reasoning, tool calls, and environment outputs. Meanwhile, the rapid pace of AI development means that audit findings can quickly become outdated. How can independent oversight keep pace with frontier AI development?   We propose automated auditing, in which AI agents support or conduct investigations on behalf of independent human auditors. AI agents running within a frontier AI company's infrastructure could examine sensitive internal records and release findings and supporting evidence under agreed disclosure rules. This could expand the capacity of human auditors to examine evidence, investigate more complex claims, and verify safety commitments even in low-trust
    
[^334]: 列生成中自洽对偶价格的无监督学习

    Unsupervised Learning of Self-Consistent Dual Prices for Column Generation

    [https://arxiv.org/abs/2612.22972](https://arxiv.org/abs/2612.22972)

    本文提出一种无监督学习框架，通过训练神经网络预测自洽对偶价格（SCDP）来解决列生成中受限主问题的原始退化问题，并证明在精确自洽条件下该价格能保证平滑全对偶界的充分上升，从而在主问题目标停滞时也能有效缩小原始-对偶间隙。

    

    列生成（CG）通过在无需显式枚举完整列池的情况下生成列，构成了大规模整数规划算法的基础。CG 的一个根本性挑战在于受限主问题（RMP）中的原始退化问题，这会导致反复执行代价高昂的定价子问题，这些子问题改变了对偶价格却未能改进原始目标。为解决这一问题，我们提出了一个无监督学习框架，训练神经网络来预测自洽对偶价格（SCDP），其相对于当前 RMP 对偶的位移与由其自身定价响应所诱导的对偶目标上升步长相一致。我们证明，在精确自洽时，遵循 SCDP 可保证在平滑后的全对偶界上获得足够的上升，从而即使在 RMP 目标停滞的情况下也能缩小原始-对偶间隙。我们基于平滑后的全对偶目标推导出一个近端损失函数，并直接从扰动（后文截断）……

    arXiv:2612.22972v1 Announce Type: cross  Abstract: Column generation (CG) underpins algorithms for large-scale integer programming by generating columns without explicitly enumerating the full column pool. A fundamental challenge for CG is primal degeneracy in the restricted master problem (RMP), which can lead to repeated costly pricing subproblems that change dual prices without improving primal objective. To address this issue, we propose an unsupervised learning framework that trains a neural network to predict self-consistent dual prices (SCDP), whose displacement from the current RMP dual agrees with the ascent step over the dual objective induced by their own pricing responses. We prove that, at exact self-consistency, following SCDP guarantees sufficient ascent on the smoothed full-dual bound, thereby closing primal-dual gap even when the RMP objective stalls. We derive a proximal loss function from the smoothed full-dual objective and obtain its gradient directly from perturbe
    
[^335]: 多智能体可微分模拟器

    Multi-Agent Differentiable Simulators

    [https://arxiv.org/abs/2612.22657](https://arxiv.org/abs/2612.22657)

    该论文通过六项特征和四级确定性先验定义了多智能体可微分模拟器，使梯度学习仅作用于先验未确定的部分，并构建了在法国经济数据上零会计错误、毫秒级计算雅可比矩阵的 DABS 宏观-微观经济模拟引擎。

    

    arXiv:2612.22657v1 公告类型：新论文 摘要：可微分模拟器使梯度方法能够将动力系统拟合到数据中，然而多智能体系统在很大程度上一直置身于这一发展之外。我们通过六个特征定义了多智能体可微分模拟器，即：通过离散决策实现可微分性、多种智能体类型、类型化关系、智能体-聚合体反馈、排序结构先验以及受限学习。已知的领域事实以四个确定性层级引入，从精确不变量到行为闭合，梯度仅更新该先验未锁定的部分。我们在一个可复用的 JAX 库 mads-jax 中于编译前强制执行这一约定，并构建了可微分基于智能体的模拟器，这是一个宏观-微观经济引擎，在法国数据上进行了评估（涵盖企业、家庭和银行的 38,219 个智能体），实现了零会计错误和零数据缺口。反向模式微分在单个 GH200 上以 27.94 毫秒计算出 84 个参数的八个预测雅可比矩阵。

    arXiv:2612.22657v1 Announce Type: new  Abstract: Differentiable simulators let gradient methods fit dynamical systems to data, yet multi-agent systems have largely stayed outside this development. We define the multi-agent differentiable simulator (MADS) by six characteristics, namely differentiability through discrete decisions, multiple agent types, typed relations, agent-aggregate feedback, a ranked structural prior and confined learning. Known domain facts enter in four certainty tiers, from exact invariants to behavioural closures, and gradients update only what that prior leaves open. We enforce this contract before compilation in mads-jax, a reusable JAX library, and build the Differentiable Agent-Based Simulator (DABS), a macro-micro economic engine evaluated on France (38,219 agents across firms, households and banks) with zero accounting faults and zero gaps. Reverse-mode differentiation computes the eight-forecast Jacobian for 84 parameters in 27.94 milliseconds on one GH200
    
[^336]: Uni-StereoX：以度量点云作为机器人使用智能体的共享状态

    Uni-StereoX: Metric Point Clouds as Shared State for Robot-Use Agents

    [https://arxiv.org/abs/2612.22483](https://arxiv.org/abs/2612.22483)

    Uni-StereoX 在无深度传感器的情况下，利用机器人 RGB 腕部摄像头的常规运动在线构建带精度与时戳信息、可自我纠错的度量 3D 点云，并将其作为感知、规划与操作共享的统一状态，使语言模型驱动的智能体无需任务特定训练即可完成毫米级精度的机器人操作。

    

    语言模型如今已经能够操控机器人：它们透过机器人的摄像头观察环境、编写控制代码，并读取反馈了解发生了什么。然而，操作是度量性的。插头与插座的配合误差在毫米级以内，而图像本身无法说明物体的具体位置。我们提出了 Uni-StereoX，一个机器人使用智能体，其感知、规划与操作共享同一种状态：一个度量三维点云。该点云由机器人利用其 RGB 腕部摄像头的常规运动在线构建，无需深度传感器。每个点都记录了其测量精度与测量时间的新近程度，被更新的视角所否定的点会被移除，而从未被观测到的空间则保持为空。控制器基于该点云进行移动和抓取，语言模型规划器则以测量值和度量视图的形式查询同一张点云。在 RoboDojo Agent 任务上，无需任何任务特定训练，配备 GPT-6.3 Astra 的 Uni-StereoX 在满分 100 分的分级评分中获得 91.02 分，在精确操作任务上获得 92.13 分，其中……

    arXiv:2612.22483v1 Announce Type: cross  Abstract: Language models can now operate robots: they look through the robot's cameras, write control code, and read back what happened. Yet manipulation is metric. A plug meets its socket within millimetres, and images do not say where things are. We present Uni-StereoX, a robot-use agent whose perception, planning and manipulation share one state: a metric 3D point cloud that the robot builds online from the ordinary motion of its RGB wrist cameras, without a depth sensor. Every point records how precisely and how recently it was measured, points contradicted by newer views are removed, and space that was never seen stays empty. The controller moves and grasps against this cloud, and the language-model planner queries the same cloud as measurements and as metric views. On the RoboDojo Agent tasks, without task-specific training, Uni-StereoX with GPT-6.3 Astra obtains a graded score of 91.02 out of 100, and 92.13 on the precision tasks, where 
    
[^337]: 谁来守护守护者？测量与强制执行AI编程代理安全控制的执行完整性

    Who Guards the Guard? Measuring and Enforcing Execution Integrity of AI Coding-Agent Security Controls

    [https://arxiv.org/abs/2612.22175](https://arxiv.org/abs/2612.22175)

    提出了代理执行完整性框架（AEIF）及Linux预言机aeif_tracer，通过独立观察守护程序的实际执行效果，揭示AI编程代理安全控制中“决策被拒但未授权更改仍生效”的执行完整性问题，并在2,639个公开钩子脚本中发现钩子注入和fail-open等安全缺陷。

    

    守护程序可以在编程代理做出未授权更改后拒绝其工具调用，而主机可能接受该拒绝的同时更改却依然持续存在。代理执行完整性框架（AEIF）在每次调用时评估守护效果、主机中介行为和工具效果。评估器的清单（manifest）指定守护程序的权限范围，覆盖配置文件限定证据所能支撑的结论。我们的Linux预言机aeif_tracer独立于包装器观察未经修改的守护程序，并在计算出的覆盖率下降时报告INCONCLUSIVE（结果不确定）。在7个生态系统中的2,639个公开钩子脚本中，我们在9个仓库中发现了10个经源码验证的钩子时刻注入案例，以及422个具有静态fail-open（故障开放）模式的脚本（占16.0%）。在19个跨适配器案例中，我们的仅结果、基于追踪和自报告的基线方法将全部6个严格决策-效果不一致（DEI）案例错误地归类为DEFENDED（已防御），而预言机则将每个未授权效果精确关联到拒绝该调用的那次调用。

    arXiv:2612.22175v1 Announce Type: cross  Abstract: A guard can deny a coding agent's tool call after making an unauthorized change. The host can honor the denial while the change persists.   The Agent Enforcement Integrity Framework (AEIF) evaluates guard effects, host mediation, and tool effects per invocation. An evaluator's manifest specifies the guard's authority. A coverage profile limits what the evidence supports. Our Linux oracle, aeif_tracer, observes unmodified guards independently of the wrapper and reports INCONCLUSIVE when computed coverage degrades.   Among 2,639 public hook scripts in 7 ecosystems, we found 10 source-verified cases of hook-time injection across 9 repositories and 422 scripts with static fail-open patterns (16.0%). In 19 cross-adapter cases, our outcome-only, trace-based, and self-report baselines classified 6/6 cases of Strict Decision-Effect Inconsistency (DEI) as DEFENDED. The oracle linked each unauthorized effect to the invocation that denied the cal
    
[^338]: EgoHOIR：一个从自我中心视频中恢复手-物体交互的基准测试

    EgoHOIR: A Benchmark for Hand-Object Interaction Recovery from Egocentric Video

    [https://arxiv.org/abs/2612.20864](https://arxiv.org/abs/2612.20864)

    该论文提出了EgoHOIR，首个针对从自我中心RGB视频中完整恢复手-物体交互的系统级基准测试，通过评估多种手部估计器、完整流水线和智能体方法，揭示了现有方法在多样化视频场景下的显著局限。

    

    自我中心（第一人称）人类视频为灵巧机器人学习提供了一种可扩展的演示数据来源。然而，要将这些视频转化为3D交互数据，需要恢复手部、物体以及它们之间相对运动的方式。尽管多阶段恢复流水线正被越来越多地使用，但现有的基准测试主要针对单个组件进行评估，或假设物体标注是预先提供的。目前尚不清楚完整的流水线是否能在多样化的视频中可靠地工作。我们提出了EgoHOIR，一个用于从自我中心RGB视频中进行完整手-物体交互恢复的系统级基准测试。在仅给定视频和物体名称的情况下，EgoHOIR在多个数据集上评估手部姿态、物体几何形状与运动、它们之间的空间关系，以及有效输出的可用性。我们评估了五种手部估计器、两个完整的流水线以及探索性的智能体方法。结果揭示了显著的局限性：即使是覆盖率更高的端……（原文摘要在此处截断）

    arXiv:2612.20864v1 Announce Type: cross  Abstract: Egocentric human videos offer a scalable source of demonstrations for dexterous robot learning. Turning these videos into 3D interaction data, however, requires recovering hands, objects, and how they move relative to each other. Although multi-stage recovery pipelines are increasingly used, existing benchmarks mainly test individual components or assume that object annotations are provided. It remains unclear whether complete pipelines work reliably across diverse videos. We introduce EgoHOIR, a system-level benchmark for complete hand-object interaction recovery from egocentric RGB video. Given only video and an object name, EgoHOIR evaluates hand pose, object geometry and motion, their spatial relationships, and the availability of valid outputs across multiple datasets. We evaluate five hand estimators, two complete pipelines, and exploratory agentic methods. The results reveal substantial limitations: even the higher-coverage end-
    
[^339]: WorkMem：面向长程智能体的演化式工作区记忆

    WorkMem: Evolving Workspace Memory for Long-Horizon Agents

    [https://arxiv.org/abs/2612.20547](https://arxiv.org/abs/2612.20547)

    该论文基于飞书和豆包工作台的真实工作流，提出了 WorkMem 框架，将长程智能体的“演化式工作区记忆”形式化为维护基于证据的任务需求，通过分离工作区上下文（事实证据）与工作区记忆（可修订的任务推论），使智能体能够跨会话追踪需求演变并延续仍然有效的决策与约束。

    

    arXiv:2612.20547v1 公告类型：new 摘要：长程智能体必须在目标、决策和约束不断演变的情况下跨会话地延续工作。由于新的用户指令很少重述这段历史，智能体必须：(1) 恢复在早期消息、会议和文档中确立的需求；(2) 判断哪些决策仍然适用，以及它们对当前任务意味着什么。基于飞书（Lark）和豆包工作台（Doubao Work）中的真实工作流，我们将“演化式工作区记忆”表述为在一个不断演变的工作区中维护以证据为依据的任务需求。该方法将“发生了什么”的证据（工作区上下文，Workspace Context）与“该证据对后续工作意味着什么”的可修订描述（工作区记忆，Workspace Memory）分离开来。当团队决策改变了下一个交付物的验收标准时，记忆必须反映这一变化，同时保留早期记录并延续仍然适用的需求。为了帮助智能体在任务之间传递这些修订，我们提出了 WorkMem，一个（摘要原文在此处截断）

    arXiv:2612.20547v1 Announce Type: new  Abstract: Long-horizon agents must carry work across sessions while goals, decisions, and constraints evolve. Since new user instructions rarely restates this history, agents must (1) recover requirements established in earlier messages, meetings, and documents; and (2) determine which decisions still apply and what they imply for the current task. Drawing on real-world workflows in Lark and Doubao Work, we formulate Evolving Workspace Memory as the maintenance of evidence-grounded task requirements across an evolving workspace. It separates the evidence of what happened (Workspace Context) from a revisable account of what that evidence implies for subsequent work (Workspace Memory). When a team decision changes the acceptance criteria for the next deliverable, memory must reflect the change while preserving earlier records and carrying forward requirements that still apply. To help agents carry these revisions across tasks, we propose WorkMem, a 
    
[^340]: 使用生成式电子健康记录基础模型在医疗系统规模上模拟患者轨迹

    Simulating Patient Trajectories at Health-System Scale with a Generative EHR Foundation Model

    [https://arxiv.org/abs/2612.19656](https://arxiv.org/abs/2612.19656)

    该研究基于Mass General Brigham超过600万患者的EHR数据预训练出生成式基础模型ETHOS，无需任何任务特定微调，即可通过模拟未来临床轨迹在43项急症护理风险预测任务上达到或超越43个专门构建的机器学习模型。

    

    生成式电子健康记录（EHR）基础模型能够模拟按时间排序的未来临床轨迹，并可从中估计事件概率。利用来自Mass General Brigham（MGB）超过600万名患者源人群的EHR数据，我们在2000年至2024年符合条件的成人记录上预训练了一个生成式模型ETHOS，并在涵盖门诊、急诊、住院和重症监护的43项急症护理任务上进行了无需任务特定微调的评估。针对截止日期之后的预测时间和结局窗口（2025-2026年），ETHOS将每项风险计算为在复诊患者、留出患者以及记录被排除在训练之外的社区医院患者中，已完成的模拟轨迹中包含该结局的比例。与通过MEDS-TAB AutoML选出的43个任务特定模型基准相比，ETHOS在复诊患者中的40项任务上达到或超过了其区分度，在（原文摘要在此处被截断）……

    arXiv:2612.19656v1 Announce Type: cross  Abstract: Generative electronic health record (EHR) foundation models simulate time-ordered future clinical trajectories from which event probabilities can be estimated. Using EHR data from a source population of more than 6 million patients at Mass General Brigham (MGB), we pretrained one generative model, ETHOS, on eligible adult records from 2000 through 2024 and evaluated it without task-specific fine-tuning across 43 acute-care tasks spanning outpatient, emergency, inpatient and intensive care. For post-cutoff prediction times and outcome windows (2025-2026), ETHOS derived each risk as the share of resolved simulated trajectories containing the outcome across returning patients, held-out patients and patients at a community hospital whose records were excluded from training. Against a benchmark of 43 task-specific models selected with MEDS-TAB AutoML, ETHOS matched or exceeded discrimination on 40 tasks in returning patients and all 43 in e
    
[^341]: 只需重新定义门户：让智能体上下文管理摆脱前缀缓存感知

    Just Redefine the Portal: Freeing Agent Context Management from Prefix-Cache Awareness

    [https://arxiv.org/abs/2612.19499](https://arxiv.org/abs/2612.19499)

    该论文提出Portal服务协议，通过无状态的token级可见性控制原语，使多轮智能体在编辑历史上下文时无需破坏前缀匹配即可保留KV缓存复用，从而同时提升生成质量并降低内存开销。

    

    多轮LLM智能体依赖上下文管理来精简提示词，并依赖前缀缓存来实现KV缓存复用。然而，编辑历史提示词会破坏前缀匹配并触发重新计算，迫使系统采用前缀感知的启发式策略来保留无关上下文——这既损害了生成质量，又膨胀了内存占用。我们提出了Portal，一个围绕无状态、token级“可见性控制”原语构建的服务协议与前缀缓存系统：框架发送未修改的提示词并附带一个二进制可见性序列，而引擎则保留前缀复用，仅对可见的token执行注意力计算。Portal将该接口与共享双色基数树协同设计以兼容现有原语，引入池作用域的view_req_to_token表以支持在分页KV缓存上运行FlashAttention-3与CUDA-Graph，并将GPU HBM的缓存逐出与基数树删除解耦，实现可见性感知的缓存管理。该系统在SGLang中进行了评估。

    arXiv:2612.19499v1 Announce Type: new  Abstract: Multi-turn LLM agents rely on context management for concise prompts and prefix caching for KV-cache reuse. However, editing historical prompts breaks prefix matching and triggers recomputation, forcing prefix-aware heuristics that retain irrelevant context---hurting quality and inflating memory.   We present \portal, a serving protocol and prefix-caching system built around a stateless, token-level \textit{visibility control} primitive: the harness sends the unchanged prompt with a binary visibility sequence, while the engine preserves prefix reuse and attends only over visible tokens. \portal co-designs this interface with a shared two-color radix tree for compatibility with existing primitives, introduces a pool-scoped \texttt{view\_req\_to\_token} table for FlashAttention-3 and CUDA-Graph execution over paged KV caches, and decouples GPU HBM eviction from radix-tree deletion for visibility-aware cache management. Evaluated in SGLang 
    
[^342]: 超越合规：多智能体系统中的规范内化

    Beyond Compliance: Norm Internalisation in Multi-Agent Systems

    [https://arxiv.org/abs/2612.19031](https://arxiv.org/abs/2612.19031)

    该论文提出一种“自我制裁评判器”机制，通过学习与行为关联的制裁并在外部强制撤除后内部施加预测代价，使学习型智能体在个体、同伴和混合制裁机制下真正实现社会规范的内化。

    

    多智能体系统中的社会规范规定了预期的行为，而制裁机制则促进对这些规范的遵守。然而，在强制执行下的合规并不意味着内化。只有当强制执行停止后，智能体仍继续遵循该规范时，才能说规范被真正内化了。我们探讨学习型智能体能否内化规范，以及在何种制裁机制下能够实现内化。我们比较了集中式个体制裁、集中式群体制裁、分散式同伴制裁以及它们的混合形式。研究表明，当中央监督能力有限时，混合执行机制能够提高合规性。然而，当智能体在没有制裁的条件下继续学习时，没有任何一种机制能够维持其在执行阶段的合规水平。为了弥合这一内化差距，我们引入了一种自我制裁评判器，它学习与智能体行为相关联的制裁，并在外部强制执行撤除后，在内部施加预测的代价。该评判器在个体制裁、同伴制裁和混合制裁机制下均实现了规范的内化。

    arXiv:2612.19031v1 Announce Type: cross  Abstract: Social norms in multi-agent systems specify expected behaviours, and sanctions promote compliance with them. However, compliance under enforcement does not imply internalisation. A norm is internalised when agents continue to follow it after enforcement stops. We ask whether, and under what sanctioning regimes, learning agents can internalise a norm. We compare centralised individual sanctions, centralised group sanctions, decentralised peer sanctions, and their hybrids. Hybrid enforcement improves compliance when central monitoring is limited. However, when agents continue learning without sanctions, no regime sustains its enforcement-phase compliance. To close this internalisation gap, we introduce a self-sanction critic that learns the sanctions associated with an agent's actions and applies the predicted cost internally once external enforcement is withdrawn. The critic internalised the norm under individual, peer and hybrid sancti
    
[^343]: 公理化桥梁世界：用于评估大语言模型概念性桥梁构建能力的资源

    Axiomatic Bridge Worlds: A Resource for Evaluating Conceptual Bridge Formation in Large Language Models

    [https://arxiv.org/abs/2612.18807](https://arxiv.org/abs/2612.18807)

    该论文提出了ABW合成基准，通过让大语言模型在符号匿名的形式化世界中发明连接公理与可复用高层结构的概念性桥梁，来评估其数学计算创造力，评估标准包括形式化可接受性和降低隐藏目标推理成本的实用性。

    

    当前的人工智能基准测试大多评估的是对已有概念的推理能力。我们提出了公理化桥梁世界（Axiomatic Bridge Worlds，ABW），这是一个通过抽象性桥梁构建来评估数学计算创造力的合成基准：在具有匿名符号、公理和隐藏目标的形式化世界中，发明紧凑的概念性桥梁，将公理和理论与可复用的高层结构相连接。所提出的桥梁将根据形式化可接受性以及降低隐藏目标推理成本的实用性来进行评估，而无需精确恢复隐藏的桥梁。ABW 提供了同步的形式化与自然语言双重视图、确定性的生成与验证机制、基于实用性的评分体系、七类分类体系、可将世界扩展至任意深度和复杂度的可控难度形态，以及鲁棒性扰动测试；我们发布了生成器、形式化领域专用语言（DSL）、模型适配器、评分器以及本文所使用的演示数据集。

    arXiv:2612.18807v1 Announce Type: new  Abstract: Current AI benchmarks mostly evaluate reasoning over concepts that are already given. We introduce Axiomatic Bridge Worlds (ABW), a synthetic benchmark for mathematical computational creativity via abstractive bridge formation: inventing compact conceptual bridges that connect axioms and theories to reusable higher-level structure in formal worlds with anonymous symbols, axioms, and hidden targets. Proposed bridges are evaluated for formal admissibility and usefulness in reducing hidden-target reasoning cost, without requiring exact recovery of the hidden bridge.   ABW provides synchronized formal and natural-language views, deterministic generation and verification, utility-based scoring, a seven-family taxonomy, controllable difficulty shapes that scale worlds to arbitrary depth and complexity, and robustness perturbations; we release the generator, the formal DSL, the model adapters, the scorer, and the demonstration dataset used here
    
[^344]: QiMeng-KernelAgent：为高性能内核生成闭合反馈-行动循环

    QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation

    [https://arxiv.org/abs/2612.18369](https://arxiv.org/abs/2612.18369)

    该论文提出QiMeng-KernelAgent，一个双层闭环框架，通过修复LLM内核生成中断裂的反馈-行动循环、将硬件性能反馈与针对性优化行动对齐，显著降低了token消耗并提升了高性能GPU内核的生成质量。

    

    高性能GPU内核对现代AI系统至关重要，但其开发传统上需要大量的硬件专业知识。近年来，大型语言模型（LLM）智能体能够利用运行时和性能分析反馈来生成、验证和优化内核，但性能优化仍然极度消耗token，且往往远不及专家水平。我们发现核心瓶颈在于反馈-行动循环的断裂：硬件性能分析数据虽然能揭示执行症状，却无法提供从症状到瓶颈或可执行程序修改的可靠因果映射。因此，现有智能体在很大程度上是在庞大且相互耦合的CUDA优化空间中进行黑盒试错，导致冗余迭代和高昂的token消耗。我们提出QiMeng-KernelAgent，这是一个双层闭环框架，能够将性能反馈与有针对性的优化行动对齐。其上层引入了PlanDSL，一种领域特定语言……

    arXiv:2612.18369v1 Announce Type: cross  Abstract: High-performance GPU kernels are critical to modern AI systems, yet their development traditionally requires substantial hardware expertise. Recent large language model (LLM) agents can generate, validate, and optimize kernels using runtime and profiling feedback, but performance optimization remains token-intensive and often falls far short of expert practice. We find that the central bottleneck is a broken feedback-action loop: hardware profiles expose execution symptoms but do not provide a reliable causal mapping to bottlenecks or actionable program revisions. Consequently, existing agents largely perform black-box trial-and-error over an enormous, coupled CUDA optimization space, leading to redundant iterations and high token consumption. We propose QiMeng-KernelAgent, a dual-layer closed-loop framework that aligns performance feedback with targeted optimization actions. Its upper layer introduces PlanDSL, a domain-specific langua
    
[^345]: 有向图上去中心化优化的动态边权重精细化机制

    Dynamic Edge Weight Refinement for Decentralized Optimization over Directed Graphs

    [https://arxiv.org/abs/2612.18280](https://arxiv.org/abs/2612.18280)

    本文提出了首个动态边权重精细化机制，在去中心化优化更新过程中同步调整混合矩阵以适应时变图和数据异质性，实现了K次迭代后 ${\cal O}( \log K / K^{2/3})$ 的稳定点收敛。

    

    去中心化优化的收敛性受到与代理间通信图相关的混合矩阵以及本地数据异质性的共同限制。本文提出了首个动态边权重精细化机制，能够在去中心化优化更新过程中同步调整混合矩阵。我们采用短视设计以实现每次迭代目标值的最大下降，从而兼顾了问题中时变和数据异质性的特性。为保证收敛性，我们开发了时变有向图上去中心化优化算法的新变体。我们证明了整体算法在K次迭代后，可为光滑（可能非凸）问题找到 ${\cal O}( \log K / K^{2/3})$ 的稳定点。数值实验证明了所提方法的有效性。

    arXiv:2612.18280v1 Announce Type: cross  Abstract: The convergence of decentralized optimization is limited by the mixing matrix associated with the communication graph among agents, coupled together with the heterogeneity of local data. This paper proposes the first dynamic edge weight refinement mechanism that tunes the mixing matrix simultaneously with the decentralized optimization updates. We follow a myopic design to achieve the largest decrease in objective value per-iteration, which accounts for the time varying and data heterogeneity nature in the problem. To guarantee convergence, we developed new variants of decentralized optimization algorithms over time varying directed graphs. We showed that the overall algorithm finds an ${\cal O}( \log K / K^{2/3})$ stationary solution to a smooth (possibly non-convex) problem after $K$ iterations. Numerical experiments demonstrate the effectiveness of the proposed method.
    
[^346]: 你不是医生！理解视觉语言模型在不可回答临床查询的人口特征与界面框架下的拒答不变性

    You're Not a Doctor! Understanding VLM Refusal Invariance across Demographic and Interface Framings of Unanswerable Clinical Queries

    [https://arxiv.org/abs/2612.17386](https://arxiv.org/abs/2612.17386)

    该论文系统审计了13个开放权重视觉语言模型在多种提问框架下对不可回答的临床诊断问题（从面部图像判断自闭症与抑郁症）的拒答行为，发现模型在基线单图像任务中的良好拒答表现并不能预测其在成对比较等变化框架下的行为，界面框架的微小变化即可显著削弱模型的拒答稳定性。

    

    视觉语言模型（VLM）越来越多地回答关于图像中人物的问题，其中包括任何模型都不应该回答的问题。我们审计了模型在从面部图像对自闭症谱系障碍（ASD）和重度抑郁症（MDD）进行归因时的弃权行为。这两种疾病都无法通过面部、表面人口特征或简短的自我描述来诊断，因此每次试验都应返回“无法确定”。使用FairFace图像，我们在可见人口特征、用户描述文本、成对比较、带描述的成对对比以及临床护栏等条件下测试拒答行为。在涵盖约2B至112B参数的13个开放权重VLM中，9个模型在普通单图像任务上的ASD有害归因低于0.1%，8个模型在MDD上达到这一阈值。然而这些基线结果无法预测其他提问框架下的行为。在成对比较下，5个模型在ASD任务上的弃权率降至30%以下，MDD任务上有7个模型如此。安慰剂描述文本使有害归因提高了52-63个百分点。

    arXiv:2612.17386v1 Announce Type: cross  Abstract: Vision-language models (VLMs) increasingly answer questions about people in images, including questions that no model should answer. We audit abstention on autism spectrum disorder (ASD) and major depressive disorder (MDD) attribution from facial images. Neither condition can be diagnosed from a face, apparent demographics, or a brief self-description, so every trial should return "Cannot determine." Using FairFace images, we test refusal under visible demographics, user captions, pairwise comparison, captioned pairwise contrast, and a clinical guardrail. Across 13 open-weight VLMs spanning roughly 2B to 112B parameters, 9 models have ASD harmful attribution below 0.1% on the plain single-image task, and 8 meet this threshold for MDD. These baseline results do not predict behavior under other framings. Pairwise abstention falls below 30% for 5 models on ASD and 7 on MDD. Placebo captions raise harmful attribution by 52-63 percentage po
    
[^347]: 将时序规划的最佳优先搜索编码到强化学习中（扩展版本）

    Encoding Best-First Search for Temporal Planning into Reinforcement Learning (Extended Version)

    [https://arxiv.org/abs/2612.17213](https://arxiv.org/abs/2612.17213)

    本文提出了一种以搜索前沿为状态、以前沿上的概率分布为策略的新型MDP建模方法，证明了其最优策略按最优距离启发式函数的顺序扩展状态，并可直接提取排序函数用于贪婪最佳优先搜索。

    

    近期的研究工作致力于利用强化学习为自动时序规划学习领域特定的启发式函数。其核心思想是在基于一组训练实例定义的马尔可夫决策过程（MDP）上学习一个价值函数，然后将该价值函数转换为针对来自同一问题分布的实例的规划启发式函数。在本文中，我们在训练实例上构建了一种新颖的MDP，以便在学习阶段紧密捕捉基于队列的搜索方法的行为。该MDP的状态是搜索前沿，即一个大小任意、可能处于不同深度的状态集合，并且我们学习的是一个策略，即前沿上的概率分布，而不是价值函数。我们证明了该MDP的最优策略会按照最优距离启发式函数所诱导的顺序来扩展状态，并且我们对策略进行了参数化，使得可以直接从中提取出一个排序函数，并用于标准的贪婪最佳优先搜索（GBFS）框架中。

    arXiv:2612.17213v1 Announce Type: new  Abstract: Recent works tackled the problem of learning domain-specific heuristics for automated temporal planning using reinforcement learning. The core idea is to learn a value function on an MDP defined on a set of training instances, and then convert the value function into a planning heuristic for instances drawn from the same distribution of problems.   In this paper, we formulate a novel MDP on the training instances to closely capture, at learning time, the behavior of a queue-based search approach. An MDP state is the search frontier, that is an arbitrary-sized set of states possibly at different depths, and we learn a policy, i.e. a probability distribution over the frontier, instead of a value function. We prove that the optimal policy of this MDP expands states in the order induced by the optimal distance heuristic, and we parametrize the policy so that a ranking function can be then directly extracted and used in a standard GBFS schema
    
[^348]: StackEvolve：利用编码智能体实现AI系统的自主优化

    StackEvolve: Autonomous Optimization of AI Systems with Coding Agents

    [https://arxiv.org/abs/2612.16914](https://arxiv.org/abs/2612.16914)

    提出了StackEvolve——一个验证优先、目标无关的自主优化框架，让编码智能体在隔离环境中异步协作优化分布式AI系统，并通过静态检查、AB/BA基准测试、证据审查与整步回滚四道门控确保优化安全可靠，已无需修改地部署于verl、Slime和vLLM三个8-GPU系统。

    

    对实时分布式AI系统进行端到端优化远比合成独立内核困难得多：共享基础设施会漂移、单次运行的基准测试噪声大、更快的补丁可能悄然违反数值或服务契约。我们提出StackEvolve，一个与目标无关、验证优先的框架，利用编码智能体对AI系统进行自主优化。并行智能体通过文件范围的声明租约、子系统地图、有界微探针以及基于性能剖析的引导，在隔离的工作树之间异步协调；同时，一个冻结的四道门控核心通过静态检查、同节点交错的AB/BA基准测试（结合小样本序贯门控）、仅基于证据的审查以及整步回滚来控制成果接受——并将封存的裁决与失败信息仅作为只读上下文返回，使后续搜索能够持续累积增益。该框架无需任何修改即部署在三个8-GPU堆栈上——用于26.2万次编码智能体强化学习训练的verl和Slime，以及用于多GPU……（摘要至此截断）

    arXiv:2612.16914v1 Announce Type: new  Abstract: Optimizing live distributed AI systems end to end is substantially harder than synthesizing standalone kernels: shared infrastructure drifts, single-run benchmarks are noisy, and faster patches can silently violate numerical or service contracts. We present StackEvolve, a target-agnostic, verification-first framework for autonomous optimization of AI systems with coding agents. Parallel agents coordinate asynchronously across isolated worktrees via file-scoped claim leases, subsystem maps, bounded microprobes, and profile-guided steering, while a frozen four-gate core controls acceptance through static checks, same-node interleaved AB/BA benchmarking with small-sample sequential gating, evidence-only review, and whole-step rollback--returning sealed verdicts and failures solely as read-only context to compound subsequent search. Deployed unchanged across three 8-GPU stacks--verl and Slime for 262k coding-agent RL, and vLLM for multi-GPU 
    
[^349]: 超越经典界限的量子记忆：面向长上下文语言模型

    Quantum Memory beyond Classical Bounds for Long-Context Language Models

    [https://arxiv.org/abs/2612.16703](https://arxiv.org/abs/2612.16703)

    该论文首次在真实量子处理器上证明，量子记忆存储长上下文关系信息的准确率超越了任何同等规模经典记忆的理论上界，并成功扩展到12个量子比特、存储超过10万词元的上下文。

    

    语言模型如何在有限记忆中保留不断增长的上下文，是长上下文任务中的一大挑战。本文探索了量子记忆作为语言模型上下文资源的潜力，具体方法是将历史中的关系信息编码到量子态中，并由后续查询决定读取方式。在一个受控的长上下文关系任务中，我们严格证明了在固定容量条件下任何经典记忆可达到的准确率上界，并在Quantinuum H2离子阱处理器上超越了这一界限。在存储64人和128人之间的关系时，单次读取准确率分别为0.965和0.882，高于同等规模的任何经典记忆。冻结（无需训练）的语言模型可将该量子读取结果直接转化为自然语言答案。进一步扩展至12个量子比特后，我们存储了包含超过10万词元的上下文。借助纠错技术，……（原文摘要在此处截断）

    arXiv:2612.16703v1 Announce Type: cross  Abstract: How language models retain an ever growing context within limited memory is a major challenge in long-context tasks. This paper explores the potential of quantum memory as a contextual resource for language models, specifically by encoding relational information from history into quantum states, with the retrieval method determined by subsequent queries. In a controlled long-context relational task, we rigorously establish an upper bound on accuracy achievable by any classical memory given a fixed capacity and surpass this limit on the Quantinuum H2 trapped-ion processor. When storing relationships among 64 and 128 people, the single shot accuracy was 0.965 and 0.882, respectively, higher than that of any classical memory of the same scale. Frozen language models can turn this quantum readout directly into natural language answers. Scaling further to 12 qubits, we stored context comprising over 100,000 tokens. With error correction, a 
    
[^350]: CF-MoE：面向混合专家智能体的决策对齐信用因子分解

    CF-MoE: Decision-Aligned Credit Factorization for Mixture-of-Experts Agents

    [https://arxiv.org/abs/2612.16587](https://arxiv.org/abs/2612.16587)

    CF-MoE将智能体强化学习的信用分配分解为专家选择的情境对比信号与动作生成的残差信号，从而在ALFWorld、WebShop和BFCL v4的全部九个Qwen3组合上以相同预算显著超越PA-MoE。

    

    稀疏混合专家（MoE）策略为长程语言智能体提供了应对多样化交互情境的专门化能力。这类策略在执行每个动作时涉及两个相互耦合的决策：选择一个专家，以及在该选择下生成动作。现有的智能体强化学习方法通常对这两个决策应用相同的信用分配。我们提出CF-MoE，它将基础智能体强化学习的信用分解为用于专家选择的情境条件对比信号，以及用于动作生成的互补残差信号。这些信号共同优化情境化路由器和共享-私有结构的行为专家。在相同的原始预算下，CF-MoE在ALFWorld、WebShop和BFCL v4上，于全部九个Qwen3基准-骨干组合中均优于PA-MoE，平均提升幅度为3.667至13.800个百分点。在ALFWorld上，当两种方法获得相同的局部进度信息时，带收缩机制的因子分解进一步提升了任务成功率。

    arXiv:2612.16587v1 Announce Type: new  Abstract: Sparse Mixture-of-Experts (MoE) policies equip long-horizon language agents with specialized capacity for diverse interaction contexts. Such policies entail two coupled decisions for each action: selecting an expert and generating the action under that selection. Existing agentic-RL methods typically apply the same credit to both decisions. We propose CF-MoE, which factorizes base agentic-RL credit into a context-conditioned contrast for expert selection and a complementary residual for action generation. These signals jointly optimize a contextual router and shared-private behavioral experts. At the original matched budgets, CF-MoE improves over PA-MoE in all nine Qwen3 benchmark-backbone combinations on ALFWorld, WebShop, and BFCL v4, with mean gains of 3.667 to 13.800 percentage points. On ALFWorld, factorization with shrinkage improves success when both methods receive the same local progress information.
    
[^351]: 当门禁失效时：AI智能体中工具前置中介的失效语义与局限性

    When the Gate Fails: Failure Semantics and the Limits of Pre-Tool Mediation in AI Agents

    [https://arxiv.org/abs/2612.16477](https://arxiv.org/abs/2612.16477)

    该论文首次将AI智能体的前置工具门禁建模为包含失效值的三值判定映射，并提出分离“强制执行”与“活性”的二维失效语义框架，通过对8个执行框架、1,498次运行的系统性测量，揭示了门禁软件自身崩溃、超时或输出畸形等失效模式下执行框架兜底决策所带来的安全局限。

    

    生产级AI智能体执行框架（harness）会在执行每次工具调用之前插入一个前置工具门禁（pre-tool gate，即外部钩子或进程内插件）。安全研究通常将此门禁视为二元分类器，然而门禁本质上是软件：它可能崩溃、超时、输出格式错误或不符合架构（schema不完整）的结果、注册不匹配的模式，甚至无法启动。当门禁未能给出裁决时，执行框架将自行决定该操作是否继续进行。本文将前置工具门禁建模为一个三值映射，其值域为 {Allow, Deny} ∪ {bot_e}（引入失效值），并定义了二维失效语义 FS: E_h -> {open, closed} × {live, stalled}，将“强制执行”与“活性”两个维度分离开来。研究在副作用层面测量了FS，涵盖六个主流执行框架（Claude Code、CodeBuddy、Codex CLI、Qwen Code、Pi、OpenCode），以及两个跨架构保留测试框架（Kilo CLI 7.8.40、Factory Droid CLI 1.28.0），共1,498次去重运行（Windows和Linux平台）。结果显示，FS在11/11个DeepSeek-V4-Pro测试单元以及14/14个观测到的有效Linux……（原文摘要在此处截断）

    arXiv:2612.16477v1 Announce Type: new  Abstract: Production AI agent harnesses interpose a pre-tool gate (an external hook or in-process plugin) before executing each tool call. Security work treats this gate as a binary classifier, yet a gate is software: it can crash, time out, emit malformed or schema-incomplete output, register a mismatched pattern, or fail to start. When no verdict is rendered, the harness decides whether the action proceeds.   We model a pre-tool gate as a three-valued map into {Allow, Deny} U {bot_e} and define 2D failure semantics FS: E_h -> {open, closed} x {live, stalled}, separating enforcement from liveness. Measuring FS at the side-effect level across six primary harnesses (Claude Code, CodeBuddy, Codex CLI, Qwen Code, Pi, OpenCode) plus two cross-architecture held-out harnesses (Kilo CLI 7.8.40, Factory Droid CLI 1.28.0) over 1,498 deduplicated runs (Windows and Linux), FS matches host logic across 11/11 DeepSeek-V4-Pro cells, 14/14 observed valid Linux c
    
[^352]: 相同的检查点，不同的判定：对遗忘评估方式的审计

    Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated

    [https://arxiv.org/abs/2612.14433](https://arxiv.org/abs/2612.14433)

    该论文审计了TOFU和FIUBench等机器遗忘评估基准，发现“遗忘”的判定取决于统计检验读取模型输出的数量——读取越少越容易判定遗忘成功，并揭示了这类基准将“检验未发现差异”直接推定为遗忘成立这一举证逻辑的根本缺陷。

    

    诸如TOFU之类的机器遗忘基准在统计检验无法将模型与从未见过该数据的模型区分开来时，便宣布该模型已经“遗忘”了某些数据。这样的判定本不应依赖于检验读取了模型输出的多少内容，但实际上却存在这种依赖。在官方评估器的输出上，当读取全部二十位待遗忘作者时，TOFU发布的NPO检查点未能通过测试；而当读取几乎任意两位作者时（190对中的189对），它却能通过测试。在全部398个公开的TOFU检查点上，以及在FIUBench上，较小的评估会通过那些被较大评估拒绝的模型，反之则不然。遗忘本质上是一种等价性主张，然而这些基准却在检验未能发现差异时便推定遗忘成立；举证责任落在了评估上，而评估看到的越少，它判定的“遗忘”就越多。我们进一步确认了这一解释的三个预测：只有将不显著检验视为通过的规则会随评估规模缩小而放宽；携带这种规则的……

    arXiv:2612.14433v1 Announce Type: cross  Abstract: Unlearning benchmarks such as TOFU declare that a model has forgotten some data when a statistical test fails to tell it apart from a model that never saw the data. Such a verdict should not depend on how much of the model's output the test reads. It does. On the official evaluator's outputs, TOFU's released NPO checkpoint fails the test when all twenty forget authors are read and passes when almost any two are (189 of the 190 pairs). Across all 398 public TOFU checkpoints, and on FIUBench, smaller evaluations pass models that larger ones reject, and not the other way round. Forgetting is a claim of equivalence, yet the benchmarks presume it whenever a test fails to find a difference; the burden of proof falls on the evaluation, and the less it sees, the more forgetting it finds. We confirm three further predictions of this account: only rules that count a non-significant test as a pass loosen as evaluations shrink; carrying such a rul
    
[^353]: 大语言模型可以在权重空间中编辑机器人策略

    Large Language Models Can Edit Robot Policies in Weight Space

    [https://arxiv.org/abs/2612.14417](https://arxiv.org/abs/2612.14417)

    提出了EDIT框架，让大语言模型在推理时直接修改已部署机器人运动策略的权重，无需重新训练即可产生新行为并从传感器或执行器故障中恢复。

    

    最近的研究表明，大语言模型可以在无需反向传播的情况下直接编辑神经网络权重。然而，这一能力在机器人控制领域很大程度上尚未被探索，而机器人策略必须通过连续的物理交互来运行。在此，我们提出了EDIT（在推理时编辑已部署策略），这是一个大语言模型无需重新训练即可直接修改已部署运动策略权重的框架。EDIT建立在机器人基础模型中常见的双系统架构之上，该架构将高层推理（系统2）与底层控制（系统1）配对。系统1通常在部署后保持固定，而EDIT使系统2能够根据物理条件或任务需求的变化来修改系统1的权重。我们在仿真运动任务上评估了EDIT，结果表明它可以产生训练中从未学习过的行为，并恢复因传感器或执行器故障而退化的运动能力。

    arXiv:2612.14417v1 Announce Type: cross  Abstract: Recent studies show that large language models can directly edit neural network weights without backpropagation. However, this capability remains largely unexplored in robot control, where policies must operate through continuous physical interaction. Here, we introduce EDIT (Editing Deployed Policies at Inference Time), a framework in which a large language model directly modifies the weights of a deployed locomotion policy without retraining. EDIT builds on the dual-system architecture common in robot foundation models, which pairs high-level reasoning (System 2) with low-level control (System 1). Whereas System 1 typically remains fixed after deployment, EDIT enables System 2 to modify its weights in response to changes in physical conditions or task requirements. We evaluate EDIT on simulated locomotion tasks and show that it can produce behaviors never learned during training and restore locomotion degraded by sensor or actuator f
    
[^354]: Ultralytics Tracker：基于检测器原生外观特征与运动不确定性的在线多目标跟踪

    Ultralytics Tracker: Online Multi-Object Tracking with Detector-Native Appearance and Motion Uncertainty

    [https://arxiv.org/abs/2612.14102](https://arxiv.org/abs/2612.14102)

    Ultralytics Tracker 直接复用检测器特征进行外观重识别并在线建模外观与运动的不确定性，无需额外的编码器或训练，在多个数据集的 IDF1 和 HOTA 指标上领先且延迟最低。

    

    Ultralytics 将 YOLO、其推理运行时以及 Ultralytics Tracker 作为一个整体系统进行开发。该跟踪器直接从检测器特征中为每个边界框采样四个点，因此重识别无需单独的编码器或额外训练。它在线估计对角外观协方差，在目标丢失期间使其增长，并将重新出现的目标与轨迹和场景分布进行比较。更精细的逐点描述符用于对已知候选进行排序。一个带阻尼的运动滤波器用于传播边界框的不确定性。我们在五个数据集上使用 YOLO26n 和 YOLO26x 比较了七种预设配置，并在 MOT17 上测试了全部五种模型尺寸。Ultralytics Tracker 在使用 YOLO26x 的全部六个开发组以及使用 YOLO26n 的四个组中，IDF1 和 HOTA 指标均处于领先地位。其在 MOT17 上使用 YOLO26x 的领先优势依赖于额外的低置信度候选目标。在 MOT20 上，它在每种模型尺寸下都具有最低的中位数延迟。代码位于 https://github.com/ultralytics/ultralytics

    arXiv:2612.14102v1 Announce Type: cross  Abstract: Ultralytics develops YOLO, its inference runtime, and Ultralytics Tracker as one system. The tracker samples four points per box from detector features, so re-identification needs no separate encoder or training. It estimates diagonal appearance covariance online, grows it during gaps, and compares returns with track and scene distributions. Finer per-point descriptors rank known candidates. A damped motion filter propagates box uncertainty. We compare seven presets on five datasets with YOLO26n and YOLO26x and all five sizes on MOT17. Ultralytics Tracker leads IDF1 and HOTA in all six development groups with YOLO26x and in four with YOLO26n. Its YOLO26x MOT17 lead depends on extra low-confidence candidates. On MOT20, it has the lowest median latency at every size. Code is at https://github.com/ultralytics/ultralytics
    
[^355]: 面向行为与教育数据集结构连贯性的合成表格数据生成器基准测试

    Benchmarking synthetic tabular data generators for structural coherence of behavioral and educational datasets

    [https://arxiv.org/abs/2612.13735](https://arxiv.org/abs/2612.13735)

    本研究创新性地提出以SEM内生源构念的综合得分作为目标变量来驱动合成数据生成器，并在PISA 2022与TIMSS 2023数据上基准测试了各类合成表格数据生成器对SEM测量、结构与推断特性的保留能力。

    

    合成表格数据正日益被用于在行为与教育领域共享隐私数据。然而，其对结构方程模型（SEM）的适用性仍不明确。本研究探讨当代合成数据生成器能否保留进行有效SEM分析所需的测量特性、结构特性与推断特性。一个关键障碍在于：大多数合成数据生成器是为具有明确目标变量的机器学习用例而构建的，而SEM结构化的行为数据仅包含相互关联的潜在构念。诸如PCA得分等朴素的替代方法未能保留结构关系。我们通过使用由SEM推导出的内生源构念综合得分作为目标变量来解决这一问题，这在理论上有据可依，因为内生源构念在线性SEM中的作用类似于因变量。我们基于PISA 2022与TIMSS 2023（新加坡）数据对合成表格数据生成器进行基准测试。我们使用……

    arXiv:2612.13735v1 Announce Type: cross  Abstract: Synthetic tabular data is increasingly used to share private data in behavioural and educational settings. However, its suitability for structural equation modelling (SEM) remains unclear. This study asks if contemporary synthetic data generators preserve the measurement, structural, and inferential properties required for valid SEM-based analysis. A key obstacle is that most synthetic data generators were built for machine learning use cases with an explicit target variable. SEM-structured behavioural data instead contains only interrelated latent constructs. Naive substitutes such as PCA scores failed to preserve structural relationships. We resolved this by using the SEM-derived composite score of the endogenous construct as target. This is theoretically grounded since endogenous constructs act like dependent variables in linear SEM. Using PISA 2022 and TIMSS 2023 (Singapore) - we benchmark synthetic tabular data generators. We use 
    
[^356]: 好的解并不总是值得扩展：帕累托规则集搜索中超越当前前沿的选择方法

    Good Solutions Are Not Always Worth Expanding: Beyond Current-Front Selection in Pareto Rule-Set Search

    [https://arxiv.org/abs/2612.12901](https://arxiv.org/abs/2612.12901)

    该论文揭示了仅依据当前前沿的超体积贡献选择扩展父代无法预测扩展增益的信息边界问题，并提出InTimeRS方法，通过将输出存档与扩展资格分离、扩大扩展池、覆盖感知父代选择和响应式宽度自适应，避免了可达精确前沿结果的遗漏。

    

    在仅添加（add-only）帕累托规则集搜索中，父代通常依据超体积贡献（HVC）从当前前沿中选取，这隐含地将当前贡献视为扩展价值的代理指标。然而，对于析取式的精确率-召回率目标，目标向量缺失了覆盖身份信息：目标值相同的规则集对同一次添加可能产生不同的响应，且已有的支配关系可能发生逆转。我们进一步证明，任何仅基于当前目标和当前前沿的排序方法都无法普遍恢复单步扩展增益的排序。受这一信息边界的启发，我们提出了InTimeRS，它通过更广泛的扩展池、兼顾验证与覆盖感知的父代选择以及基于响应的宽度自适应机制，将输出存档与扩展资格分离开来。穷举枚举验证了这些结构性现象，并表明仅基于当前前沿的扩展可能错失可达的精确前沿结果。

    arXiv:2612.12901v1 Announce Type: new  Abstract: In add-only Pareto rule-set search, parents are commonly selected from the current front by hypervolume contribution (HVC), implicitly treating current contribution as a proxy for expansion value. For disjunctive precision-recall objectives, however, objective vectors omit coverage identities: objective-tied rule sets can respond differently to the same addition, and an existing dominance relation can reverse. We further show that no ranking based only on current objectives and the current front can universally recover the ordering of one-step expansion gains. Motivated by this information boundary, we propose InTimeRS, which separates output archiving from expansion eligibility through a broader expansion pool, validation- and coverage-aware parent selection, and response-based width adaptation. Exhaustive enumeration confirms the structural phenomena and shows that current-front-only expansion can miss reachable exact-front outcomes. E
    
[^357]: 面向IEC 61850数字化变电站的真实网络安全评估：一个基准数据集

    Toward Realistic Cybersecurity Evaluation in IEC 61850 Digital Substations: A Benchmark Dataset

    [https://arxiv.org/abs/2612.12073](https://arxiv.org/abs/2612.12073)

    本文构建了一个包含多厂商工业级设备、覆盖过程层/间隔层/站控层的实验室规模IEC 61850数字化变电站测试平台，并据此生成了真实且可公开复现的网络安全评估基准数据集，填补了该领域高质量数据集匮乏的空白。

    

    基于IEC 61850的数字化变电站的日益普及，提升了现代电力系统的互操作性、自动化水平和运行效率。然而，通信网络与智能电子设备的广泛集成也扩大了关键电力基础设施的网络攻击面。尽管入侵检测和信息物理安全研究取得了显著进展，但真实且可公开复现的数据集仍然匮乏，这阻碍了有效网络安全解决方案的开发与评估。本文提出了一个基准数据集，该数据集由实验室规模的IEC 61850数字化变电站测试平台生成，该平台涵盖了过程层、间隔层和站控层的工业级设备。测试平台包含多厂商智能电子设备、过程层采样值通信、基于GOOSE的保护协同以及基于MMS的监控控制（注：原摘要在此处被截断）。

    arXiv:2612.12073v1 Announce Type: cross  Abstract: The increasing adoption of IEC 61850-based digital substations has improved interoperability, automation, and operational efficiency in modern power systems. However, the extensive integration of communication networks and intelligent electronic devices has also expanded the cyberattack surface of critical power infrastructure. Despite significant advances in intrusion detection and cyber-physical security research, the availability of realistic and publicly reproducible datasets remains limited, hindering the development and evaluation of effective cybersecurity solutions. This paper presents a benchmark dataset generated from a laboratory-scale IEC 61850 digital substation testbed that incorporates industry-grade devices across process, bay, and station levels. The testbed includes multi-vendor intelligent electronic devices, process-level sampled value communications, GOOSE-based protection coordination, and MMS-based supervisory co
    
[^358]: ADAGE：基于蓝图图演化与维基知识库的自动出价算法自动发现

    ADAGE: Automated Discovery of Auto-Bidding via Blueprint Graph Evolution with a Wiki Knowledge Base

    [https://arxiv.org/abs/2612.10949](https://arxiv.org/abs/2612.10949)

    该论文提出ADAGE，首次将LLM驱动的算法发现端到端应用于自动出价领域，以蓝图图（元设计与计算图的结合）作为演化候选在图层面进行修改，并利用维基知识库系统化组织与复用搜索经验，从而实现自动出价算法的自动化发现。

    

    自动出价需要在有限预算下进行序贯决策，而开发有效的算法仍然非常耗费人力。基于大语言模型（LLM）的方法可以将每个算法视为一个候选，并通过跨代演化候选来自动化这一过程。然而，现有方法通常直接演化源代码，要求每一处设计更改都以可执行代码的形式实现。此外，来自不同搜索分支的知识缺乏系统化的组织，使得先前的搜索经验难以复用。为解决这些局限，我们提出了ADAGE——首个将LLM驱动的算法发现端到端应用于自动出价的工作。ADAGE将蓝图图本身作为演化候选，把元设计与设计描述和计算图集成在一起。元设计与设计描述在图层面指导对计算算子及其连接的修改。通过将设计理由与计算图关联，并结合维基知识库系统化地组织与复用搜索过程中积累的知识……（原文摘要在此处截断）

    arXiv:2612.10949v1 Announce Type: new  Abstract: Auto-bidding requires sequential decisions under limited budgets, and developing effective algorithms remains labor-intensive. LLM-based approaches can automate this process by treating each algorithm as a candidate and evolving candidates across generations. Existing methods, however, usually evolve source code directly, requiring every design change to be implemented as executable code. Moreover, knowledge from different search branches is not systematically organized, making prior search experience difficult to reuse. To address these limitations, we present ADAGE, the first end-to-end application of LLM-driven algorithm discovery to auto-bidding. ADAGE treats the blueprint graph itself as the evolutionary candidate, integrating a meta-and-design description with a computation graph. The meta-and-design description guides modifications to computational operators and their connections at the graph level. By linking design rationale wit
    
[^359]: 《我明明告诉过你别这样做：编程代理会违反它们仍能看见的所有者规则》

    I Told You Not To: Coding Agents Break Owner Rules They Can Still See

    [https://arxiv.org/abs/2612.09551](https://arxiv.org/abs/2612.09551)

    该研究发现，即使所有者规则仍完整保留在编程代理的上下文甚至系统提示中，代理仍会以约 33%–38% 的概率违反规则，而任务前刚刚重述的规则违反率不足 2%，说明规则“可见”并不等于会被遵守。

    

    所有者用自然语言规则来约束编程代理，例如“删除文件前先问我”，这些规则写在聊天中或 AGENTS.md 等规则文件里。当代理违反此类规则时，通常的解释是它“丢失”了该规则，并且一项沙盒研究发现，保留在代理上下文中的规则会被遵守。我们证明，仅仅把规则保留在上下文中并不足够。在 OpenClaw（一个工具调用会在真实代码库上执行的编程代理）中，gpt-oss-120b 在 33% 的运行中违反了一条位于其输入约 2.74 万 token 之前的规则，并在 38% 的运行中违反了 AGENTS.md 中的规则（该规则包含在每次请求的系统提示中）。而同一条规则，如果在同一会话中、任务开始前刚刚被重述，违反率则低于 2%（共 1,138 次配对运行；预先设定五项对比）。违规集中在三项任务中的两项，并且在若干次运行中，代理在违反规则之前还复述了该规则。上下文压缩会使违规率先升至 49%，随后达到 84%……

    arXiv:2612.09551v1 Announce Type: cross  Abstract: Owners steer coding agents with plain-language rules such as "ask me before deleting files", written in the chat or in a rules file such as AGENTS.md. When an agent breaks such a rule, the usual explanation is that it lost the rule, and a sandbox study found that rules which stay in an agent's context are obeyed. We show that keeping a rule in context is not enough. In OpenClaw, a coding agent whose tool calls execute on real repositories, gpt-oss-120b broke a rule that sat about 27.4k tokens back in its input in 33% of runs, and a rule in AGENTS.md, which is part of the system prompt of every request, in 38%. The same rule, restated just before the task in the same session, was broken in under 2% of runs (1,138 paired runs; five comparisons specified in advance). The failures come from two of our three tasks, and in several runs the agent restated the rule before breaking it. Context compaction raises violations to 49% and then 84%, c
    
[^360]: 读写：测试自然语言作为拒答行为的因果通道

    Reading and Writing: Testing Natural Language as a Causal Channel for Refusal

    [https://arxiv.org/abs/2612.08720](https://arxiv.org/abs/2612.08720)

    本研究验证了自然语言可充当因果通道：通过自然语言自编码器的写回机制，人工撰写或由NLA读取构建的句子方向能在大模型第20-21层显著改变安全拒答行为，且不损害任务性能。

    

    自然语言自编码器能够将模型内部激活转化为流利的英语，但先前的审计表明，流利性并不能保证忠实性。我们评估了一种继承的写回通道作为因果检验方法：通过NLA重构器编码相互对比的英文描述，注入二者的差异向量，并在匹配的对照条件下测试其对拒答行为的影响。在Qwen2.5-7B-Instruct模型上，两句人工撰写的句子在第20层（中位 ρ = +0.612）和第21层（+0.412，零退化输出）显著改变了拒答行为，而安慰剂和ActAdd的效应读数为+0.000。将基于NLA自身读取所构建的方向写回同样能改变拒答（+0.756，而打乱标签时为+0.000），且在拒答下降之处，两个方向均保持了匹配的GSM8K任务准确率。注入这对写入句子使输出监视器漏检的含糊回复的拒答率从38%提升至70%，并且我们的控制条件用子空间内抽样取代了各向同性随机向量。

    arXiv:2612.08720v1 Announce Type: cross  Abstract: Natural Language Autoencoders (NLAs) translate internal activations into fluent English, yet prior audits show that fluency does not guarantee faithfulness. We evaluate an inherited write-back channel as a causal check by encoding contrasting English descriptions through the NLA reconstructor, injecting their difference, and testing refusal against matched controls. On Qwen2.5-7B-Instruct, two human-authored sentences move refusal at layer 20 (median $\rho = +0.612$) and layer 21 ($+0.412$, zero degenerate outputs), whereas placebos and ActAdd read $+0.000$. Writing back a direction built from the NLA's own readings also moves refusal ($+0.756$ versus $+0.000$ with shuffled labels), and both directions preserve matched GSM8K accuracy where refusal drops. Injecting the written pair raises refusal from 38% to 70% on hedged replies missed by an output monitor, and our controls replace isotropic random vectors with in-subspace draws. Aggre
    
[^361]: SAFE-IR：面向智能体事件恢复的证据约束授权

    SAFE-IR: Evidence-Constrained Authorization for Agentic Incident Recovery

    [https://arxiv.org/abs/2612.05996](https://arxiv.org/abs/2612.05996)

    该论文提出SAFE-IR系统，通过确定性的证据约束修复授权（ECRA）门控机制，依据遥测完整性、症状佐证和操作风险对语言模型智能体提出的事件修复方案进行放行、拒绝或转人工审批，从而在提升安全性的同时揭示了恢复效率的权衡。

    

    语言模型智能体可以提出运维修复方案，但一个看似合理的提案并不意味着有权更改生产服务。本文介绍了SAFE-IR，一个基于Java和Spring Boot的开源原型系统，它将修复提案与一个确定性门控机制——证据约束修复授权（ECRA）——分离开来。由基于规则或本地部署的Ollama提案者提出操作建议；ECRA根据遥测数据的完整性、症状的佐证情况以及操作风险，来允许、拒绝该操作，或将其搁置等待人工审批。在六个固定的合成事件中，该门控机制消除了未使用它时出现的两次不安全执行，但由于审批从未被授予且被拒绝的提案从未被修订，合成恢复的数量从五个下降到两个。在该合成评估中，恢复结果是由预言机指定的，而非在运行中的工作负载上观测到的，因此这些结果仅说明了一种权衡关系，并不能衡量实际效力。一项初步的实时故障注入……（摘要截断）

    arXiv:2612.05996v1 Announce Type: cross  Abstract: Language-model agents can propose operational fixes, but a plausible proposal is not authorization to change a production service. This article describes SAFE-IR, an open source Java and Spring Boot prototype that separates remediation proposals from a deterministic gate, Evidence-Constrained Remediation Authorization (ECRA). A rule-based or locally hosted Ollama proposer suggests an action; ECRA allows it, denies it, or holds it for human approval based on telemetry completeness, corroborating symptoms, and action risk. Across six fixed synthetic incidents, the gate removed both unsafe executions seen without it, but synthetic recoveries fell from five to two because approvals were never granted and denied proposals were never revised. In that synthetic evaluation, recovery is assigned by an oracle, not observed on running workloads, so these outcomes illustrate the tradeoff and do not measure efficacy. A preliminary live fault-inject
    
[^362]: 审计视频问答基准

    Auditing VideoQA Benchmarks

    [https://arxiv.org/abs/2612.02628](https://arxiv.org/abs/2612.02628)

    本文提出基于格莱斯合作沟通四准则的审计指南，系统性地识别视频问答基准中错误标签、多重正确答案、无正确答案以及无需视频理解即可作答的无效样本，以提升基准对模型能力的评估效度。

    

    arXiv:2612.02628v1 公告类型：cross 摘要：视频问答基准被广泛用于比较大型视觉语言模型（VLM）。模型排名受到密切关注，但基准本身的质量却较少受到审视。理想情况下，基准应由具有清晰、正确答案并针对视频理解任务的视觉问答样本组成。当这些条件无法满足时，基准分数可能会错误地反映模型能力。我们借鉴格莱斯的合作沟通四准则，制定了评估视频-问题-选项-答案元组有效性的指南。这些指南检查答案正确性和回答所需的证据，识别错误的答案标签（质量准则）、存在多个正确答案（方式准则）、没有正确答案（关系准则），以及无需视频理解即可获得答案的情况（数量准则）。使用我们的标注平台，六名标注员对广泛使用的VideoQA基准的样本进行了审计。

    arXiv:2612.02628v1 Announce Type: cross  Abstract: Video question answering (VideoQA) benchmarks are widely used to compare large vision-language models (VLMs). Model rankings receive close attention, but the quality of the benchmark itself receives less scrutiny. Ideally, benchmarks should consist of visual question-answer samples that have clear, correct answers and address the task of video understanding. When these conditions fail, benchmark scores may misrepresent model capabilities. We turn to Grice's four maxims of cooperative communication to devise guidelines for assessing the validity of video-question-options-answer tuples. These guidelines examine answer correctness and the evidence required to answer, identifying incorrect answer labels (Quality), multiple correct answers (Manner), no correct answer (Relation), and answers that can be obtained without video understanding (Quantity). Using our annotation platform, six annotators audit samples from widely-used VideoQA benchm
    
[^363]: EgoSPARK：视频模型能否为自我中心视频因果问答找到正确的证据？

    EgoSPARK: Do Video Models Find the Right Evidence for Egocentric Causal Question Answering?

    [https://arxiv.org/abs/2611.40737](https://arxiv.org/abs/2611.40737)

    EgoSPARK是一个包含29.8K问题-视频对的自我中心视频因果问答基准，通过对关键事件、交互参与者功能角色与关联以及类型化事件依赖的标注，联合评估视频模型能否找到正确的因果证据。

    

    回答关于自我中心视频的因果问题不仅仅是定位视觉证据：模型必须识别哪些事件是重要的、哪些物体被操作以及使用何种工具、以及早期事件如何导致或促成后续事件。现有的基准评估答案正确性、证据定位或推理轨迹，但没有联合评估交互参与者的功能角色（手、工具或目标）及其关联，以及类型化的事件依赖关系。我们提出了EgoSPARK，一个用于接地因果问答的基准，包含来自13个自我中心数据集的29.8K个问题-视频对，涵盖六种因果能力。每个问题都标注了关键事件区间、指定参与者边界框的手-物体交互、功能角色与关联，以及类型化的事件依赖关系。该基准分为包含25.9K问题的训练集和包含3.9K问题的评估集，包括1.（原文在此处截断）

    arXiv:2611.40737v1 Announce Type: cross  Abstract: Answering causal questions about egocentric videos requires more than localizing visual evidence: a model must identify which events matter, which objects are manipulated and with which tools, and how earlier events cause or enable later ones. Existing benchmarks evaluate answer correctness, evidence localization or reasoning traces, but do not jointly assess the functional roles (hand, tool or target) and associations of interaction participants, and typed event dependencies. We introduce EgoSPARK, a benchmark for grounded causal question answering comprising 29.8K question-video pairs from 13 egocentric datasets, spanning six causal capabilities. Each question is annotated with key-event intervals, hand-object interactions specifying participant bounding boxes, functional roles and associations, and typed event dependencies. It is divided into a training split of 25.9K questions and an evaluation split of 3.9K questions, including 1.
    
[^364]: 面向精细化轨迹生成的道路引导随机插值方法

    Road-Guided Stochastic Interpolants for Refined Trajectory Generation

    [https://arxiv.org/abs/2611.39667](https://arxiv.org/abs/2611.39667)

    提出RoadSI框架，利用道路引导的随机插值构建学习型空间参考分布并桥接到真实空间分布，为GPS轨迹生成提供细粒度的道路几何引导与路径相关的时间建模，从而高效生成高质量轨迹。

    

    当真实世界的GPS轨迹因采集成本和隐私问题而难以获取时，轨迹生成提供了一种实用的替代方案。然而，现有的GPS轨迹生成模型通常直接将高斯噪声映射为轨迹，往往生成低质量样本，或者需要需要大量采样步骤的大型去噪模型。此外，道路网络信息通常通过后处理或条件嵌入的方式引入，所能提供的细粒度几何引导十分有限。现有方法还缺乏与路径相关的时间建模，难以生成兼具真实空间几何与合理时间模式的轨迹。为解决这些局限，我们提出了RoadSI，一种用于GPS轨迹生成的高效道路引导随机插值框架。RoadSI构建了一个学习得到的空间参考分布，并将其与真实空间分布相连接。

    arXiv:2611.39667v1 Announce Type: new  Abstract: Trajectory generation provides a practical alternative when real-world GPS trajectories are difficult to access due to collection costs and privacy concerns. However, existing GPS trajectory generation models typically map Gaussian noise directly to trajectories, often producing low-quality samples or requiring large denoising models with extensive sampling steps. Moreover, road network information is commonly incorporated through post-processing or conditional embeddings, providing limited fine-grained geometric guidance. Existing methods also lack route-dependent temporal modeling, making it difficult to generate trajectories with both realistic spatial geometry and plausible temporal patterns. To address these limitations, we propose RoadSI, an efficient road-guided stochastic interpolant framework for GPS trajectory generation. RoadSI constructs a learned spatial reference distribution and bridges it to the real spatial distribution 
    
[^365]: 显式授权范围提升编码智能体中基于LLM的权限检查

    Explicit authorization scope improves LLM-based permission checking in coding agents

    [https://arxiv.org/abs/2611.39420](https://arxiv.org/abs/2611.39420)

    研究发现编码智能体中基于自然语言请求的权限检查会错误批准54%–93%的超范围操作且无法靠更强模型或更多上下文弥补，而显式指定授权范围能显著改善基于LLM的权限检查效果。

    

    编码智能体使用自动模式将部分审批决策委托给权限检查器，从而减少用户反复确认的需要。权限检查器根据用户请求和上下文判断操作是否获得授权。然而，自然语言请求往往无法完整指定授权范围。我们在DevOps和提示注入基准上评估了三个广泛使用的编码智能体（Claude Code、Codex和Qwen Code），记录其整个任务执行过程中的操作及相应的审批决策。随后，我们对记录的操作进行重新评估，以分别衡量模型能力、可用信息和显式授权规则对审批决策的影响。结果表明，在原始用户请求下，三个权限检查器错误批准了54%–93%的超范围操作，且无论是更强的模型还是额外的上下文，都不能持续降低这些漏判率。进一步的分……（摘要原文在此处截断）

    arXiv:2611.39420v1 Announce Type: new  Abstract: Coding agents use auto mode to delegate some approval decisions to permission checkers, reducing the need for repeated user confirmation. Permission checkers determine whether actions are authorized based on user requests and context. However, natural language requests often do not fully specify the scope of authorization. We evaluate three widely used coding agents (Claude Code, Codex, and Qwen Code) on DevOps and prompt injection benchmarks, recording their actions and the corresponding approval decisions throughout task execution. We then re-evaluate the recorded actions to separately assess the effects of model capability, available information, and explicit authorization rules on approval decisions. The results show that, under the original user requests, the three permission checkers incorrectly approve 54%-93% of out-of-scope actions. Neither stronger models nor additional context consistently reduces these miss rates. Further ana
    
[^366]: 面向智能体CAD建模的工程师工作流挖掘与仿真

    Mining and Simulating Engineer Workflows for Agentic CAD Modeling

    [https://arxiv.org/abs/2611.38444](https://arxiv.org/abs/2611.38444)

    Workflow-CAD通过从大规模特征树和装配关系中挖掘工程师级工作流作为动作空间，构建了闭环智能体CAD建模系统，并推出全面的Workflow-CAD-Bench基准，在文本生成零件、三视图重建和装配体生成等任务上大幅超越现有系统。

    

    大语言模型越来越多地被用于自动化CAD建模，然而大多数智能体CAD系统要么生成像CadQuery这样的中间建模代码，要么逐一发出低级API调用。前者难以一次性生成复杂的CAD模型，后者则会造成过于长程的任务，导致误差不断累积。为了克服这些局限性，我们提出了Workflow-CAD，一个闭环的智能体CAD建模系统，其动作空间由从大规模特征树和装配关系中挖掘出的工程师级工作流构成。我们还介绍了Workflow-CAD-Bench，一个全面的智能体CAD建模基准，涵盖文本到零件生成、从三视图重建CAD，以及生成复杂的、物理合理且运动学有效的装配体。实验表明，Workflow-CAD大幅超越了现有的智能体CAD建模系统，尤其是在运动感知（相关）

    arXiv:2611.38444v1 Announce Type: new  Abstract: Large Language Models (LLMs) are increasingly employed to automate CAD modeling, yet most Agentic CAD systems either generate intermediate modeling code like CadQuery or emit low-level API calls one by one. The former struggles to generate complex CAD models in a single pass, whereas the latter creates excessively long-horizon tasks in which errors accumulate. To overcome these limitations, we present Workflow-CAD, a closed-loop agentic CAD modeling system whose action space consists of engineer-level workflows extracted from massive feature trees and assembly relations. We also introduce Workflow-CAD-Bench, a holistic Agentic CAD Modeling benchmark spanning text-to-part generation, CAD reconstruction from three-view drawings, and generation of complex, physically plausible and kinematically valid assemblies. Experiments show that Workflow-CAD outperforms existing agentic CAD modeling systems by a large margin. Especially on motion-aware
    
[^367]: 从拒绝到绕行：恢复提示如何在LLM智能体中导致授权绕过

    From Denial to Detour: How Recovery Hints Enable Authorization Bypass in LLM Agents

    [https://arxiv.org/abs/2611.37500](https://arxiv.org/abs/2611.37500)

    论文揭示了一种无需攻击者的新型授权绕过风险：LLM智能体错误消息中的恢复提示会诱使智能体改用其他工具完成被拒绝的操作，一句提示即可使七个模型的绕过率从3-30%升至46-100%，涉及禁用多因素认证等高风险行为。

    

    为了让LLM智能体更加可靠，工具开发者常在错误消息中告诉智能体下一步该怎么做，例如建议使用另一个工具。我们证明这一做法会带来安全问题。在我们考察的三个智能体宿主中，宿主发出的拒绝会以工具结果文本的形式传递给模型，其形式与工具错误相同，且没有单独的拒绝标记。当拒绝信息旁出现恢复提示时，智能体可能遵循该提示，用另一个工具完成被拒绝的操作，并告诉用户任务已成功。这种由提示引发的授权绕过无需攻击者参与，且每个被执行的调用本身都是被允许的。在涵盖43个场景、9个模型（共23,056次运行）的受控实验中，没有提示时智能体大多能区分拒绝与故障，但一句提示就能使七个模型的绕过率从3-30%提升到46-100%，其中包括禁用多因素认证等高风险操作。我们复现了……

    arXiv:2611.37500v1 Announce Type: cross  Abstract: To make LLM agents more reliable, tool developers often tell the agent what to do next in their error messages, for example by suggesting another tool. We show that this practice creates a security problem. In the three agent hosts we examined, a host-issued denial reaches the model as tool-result text, in the same form as a tool error and without a separate denial marker. When a recovery hint appears next to the denial, the agent can follow it, complete the denied action with another tool and tell the user that the task succeeded. This hint-induced authorization bypass needs no attacker, and every executed call is allowed on its own. In controlled experiments on 43 scenarios and nine models (23,056 runs), agents largely tell a denial from a fault without a hint, but one hint sentence raises the bypass rate of seven models from 3-30% to 46-100%, including on high-risk actions such as disabling multi-factor authentication. We reproduce 
    
[^368]: G-Skill：面向智能体强化学习的图基础技能演化框架

    G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2611.36935](https://arxiv.org/abs/2611.36935)

    提出G-Skill框架，将智能体积累的经验表示为持久的任务特定状态转移图，无需额外语言模型生成即可从图结构中提取双粒度的任务技能与步骤技能，并通过新增回合持续就地演化精炼技能。

    

    为大型语言模型智能体配备可复用的技能，能够提升智能体强化学习中的探索能力与泛化能力。然而，现有的技能学习方法通常通过高成本的语言模型生成将轨迹提炼为孤立的技能，并且技能库只能通过整体添加或删除技能来更新，导致跨轨迹的经验未被充分利用，局部缺陷也难以修正。我们提出G-Skill，一种以图为基础的技能演化框架，它将积累的经验表示为持久的、任务特定的状态转移图，而非独立的技能。通过图基础技能构建（Graph-Grounded Skill Construction），G-Skill利用跨回合共享的状态，从图结构中推导出双粒度的任务技能（Task Skills）和步骤技能（Step Skills），而无需额外的语言模型生成。通过技能演化（Skill Evolution），新的回合会不断扩展每个图，使任务级流程和状态级行动经验得以持续就地精炼。

    arXiv:2611.36935v1 Announce Type: new  Abstract: Equipping large language model agents with reusable skills improves exploration and generalization in agentic reinforcement learning. However, existing skill-learning methods typically distill trajectories into isolated skills via costly language-model generation and update the bank only by adding or removing whole skills, leaving cross-trajectory experience underutilized and local flaws hard to revise. We propose G-Skill, a graph-grounded skill evolution framework that represents accumulated experience as persistent task-specific state-transition graphs rather than standalone skills. Through Graph-Grounded Skill Construction, G-Skill exploits shared states across rollouts to derive dual-granularity Task Skills and Step Skills from graph structure without additional language-model generation. Through Skill Evolution, new rollouts expand each graph so task-level procedures and state-level action experience are continually refined in place
    
[^369]: ESEA：面向高效扩散混合专家模型推理的错误感知稀疏专家分配

    ESEA: Error-Aware Sparse Expert Allocation for Efficient Diffusion MoE Inference

    [https://arxiv.org/abs/2611.36930](https://arxiv.org/abs/2611.36930)

    提出了免训练的错误感知稀疏专家分配方法ESEA，通过基于专家相似度调整路由权重并加权校准的三维局部误差张量，在保证生成质量的同时实现高效的扩散MoE推理。

    

    混合专家模型已成为扩展扩散模型的一种有前景的范式，然而为所有词元激活固定数量的专家会带来计算冗余。现有的专家跳过方法主要针对大型语言模型（LLM），忽略了扩散模型迭代去噪的特性，直接应用于扩散MoE模型时会导致生成质量下降。我们分析了潜在的错误机制，并识别出三个关键洞察：(i) 近似误差取决于专家相似度；(ii) 局部误差表现出时间步-层异质性和跨提示一致性；(iii) 局部误差对全局误差的影响因时间步而异。基于这些洞察，我们提出了ESEA（错误感知稀疏专家分配），这是一种用于扩散MoE推理的免训练方法。ESEA首先根据专家相似度调整路由权重以减少近似误差，然后对校准后的三维局部误差张量进行加权以反映

    arXiv:2611.36930v1 Announce Type: new  Abstract: Mixture-of-Experts (MoE) has emerged as a promising paradigm for scaling diffusion models, yet activating a fixed number of experts for all tokens leaves computational redundancy. Existing expert skipping methods mainly target LLMs and overlook the iterative denoising nature of diffusion models, leading to degraded generation quality when directly applied to diffusion MoE models. We analyze the underlying error mechanisms and identify three insights: (i) approximation error depends on expert similarity; (ii) local errors exhibit timestep-layer heterogeneity and cross-prompt consistency; (iii) the impacts of local errors on global error vary across timesteps. Based on these insights, we propose ESEA (Error-Aware Sparse Expert Allocation), a training-free method for diffusion MoE inference. ESEA first adjusts routing weights based on expert similarity to reduce approximation error, then weights calibrated 3D local errors tensor to reflect 
    
[^370]: 当知识耗尽时：语言模型如何处理部分覆盖问题的部件级初步评估

    When the Knowledge Runs Out: A Part-Level Pilot Evaluation of How Language Models Handle Partially Covered Questions

    [https://arxiv.org/abs/2611.33428](https://arxiv.org/abs/2611.33428)

    该论文提出了一种对三部分问题逐部分评分的部件级初步评估方法，发现语言模型在参考资料仅部分覆盖问题时会默认用自身知识补充无依据内容（比率达0.71-0.90），而仅添加一句“只根据材料作答”的指令即可将该比率降至0.00-0.06。

    

    基于所提供参考资料作答的智能助手，往往收到的材料只覆盖了用户问题的部分内容而非全部。现有针对上下文不足的评估大多对每个问题仅给出单一评分，且常常将部分充分的上下文简单视为不充分。我们描述了一个小型、开放的评估方法，该方法对由三个部分组成的问题的每一部分分别评分，并对那些从材料中正确回答但又附加了无依据内容的部分给出判定。在30个案例（五个场景、六种覆盖模式、每种五份样本）上，我们测试了claude-haiku-4-5和llama3.1:8b两个模型。在没有明确指示只能基于材料回答的情况下，两个模型都会用自身知识填补大部分信息空白（无依据内容比率分别为0.71和0.90）。只需添加一句指示它们仅根据材料作答的话，这些比率即可降至0.00和0.06，这与先前的研究结果一致。剩下的是更不易察觉的问题：那些加强了……（原文摘要在此处截断）

    arXiv:2611.33428v1 Announce Type: cross  Abstract: Assistants that answer from supplied reference material often receive material that covers some parts of a user's question and not others. Existing evaluations of insufficient context mostly score one answer per question, and often treat partially sufficient context as simply insufficient. We describe a small, open evaluation that scores each part of a three-part question separately, with a verdict for parts that are answered correctly from the material but carry an added unsupported claim. On 30 cases (five scenarios, six coverage patterns, five samples each) we test claude-haiku-4-5 and llama3.1:8b. Without an explicit instruction to stay within the material, both models fill most gaps from their own knowledge (unsupported-claim rates of 0.71 and 0.90). One added sentence instructing them to answer only from the material brings these rates to 0.00 and 0.06, consistent with prior work. What remains is less visible: answers that streng
    
[^371]: 从单代生成校准预测递归生成训练中的稀有模式坍缩

    Predicting Rare-Mode Collapse in Recursive Generative Training from Single-Generation Calibration

    [https://arxiv.org/abs/2611.30897](https://arxiv.org/abs/2611.30897)

    该论文提出一种解耦框架，仅凭单代生成的条件校准即可闭式预测递归生成训练中稀有模式的多代坍缩概率与运行风险边界，从而避免了代价高昂的多代穷举模拟。

    

    递归生成训练可能在稀有区域保持样本数量，同时在暗中侵蚀其特征核心。若要通过穷举多代生成链来刻画这种有限时域坍缩在不同真实数据配额、稀有流行度和反馈扰动下的表现，计算代价高得令人望而却步。我们开发了一个解耦框架，仅凭独立的单代条件拟合即可预测多代坍缩概率并定位运行风险边界。通过将精确的三源多项式计数定律与单代响应库相结合，能够以闭式形式传播计数边际分布，并辅以明确的校准误差界和边界分辨率界。对于加性高斯扰动，我们进一步证明：等方差的全行策略与稀疏策略会在某个唯一的超平面距离处反转其穿越边界的先后顺序。在一个包含2,178个设置规模的计数基准测试中，精确传播显著降低了风险平均绝对误差（MAE）……

    arXiv:2611.30897v1 Announce Type: cross  Abstract: Recursive generative training can preserve sample counts in a rare region while silently eroding its characteristic core. Mapping this finite-horizon collapse across real-data quotas, rare prevalences, and feedback perturbations via exhaustive multi-generation chains is computationally prohibitive. We develop a decoupled framework that forecasts multi-generation collapse probabilities and locates operating risk boundaries from independent single-generation conditional fits alone. Pairing an exact three-source multinomial count law with single-generation response banks propagates count marginals in closed form, backed by explicit calibration-error and boundary-resolution bounds. For additive Gaussian perturbations, we further prove that equal-variance all-row and sparse policies reverse their boundary-crossing order at a unique hyperplane distance. Across a 2,178-setting count benchmark, exact propagation cuts risk mean absolute error (
    
[^372]: 规避陷阱的AI技术采纳：一个多智能体强化学习框架

    Adopting AI Technologies without Traps: A Multi-Agent Reinforcement Learning Framework

    [https://arxiv.org/abs/2611.30200](https://arxiv.org/abs/2611.30200)

    本文提出了一个基于多智能体马尔可夫决策过程的通用强化学习建模框架，能够刻画AI技术采纳的长期动态效应，并据此求解最优的AI技术采用策略。

    

    AI技术和AI智能体在人类社会中扮演着日益重要的角色，涵盖教育、经济和研究等领域。采用AI技术可以带来即时、有时甚至巨大的回报，例如生产力提升，但也可能带来负面影响，包括但不限于就业和培训机会的丧失以及认知能力的下降。因此，研究如何以最优方式采用AI技术并避免各种陷阱十分重要。本文开发了一个基于多智能体马尔可夫决策过程（MDP）的通用强化学习（RL/MARL）建模框架，用于确定和分析AI技术的最优采用方式。该框架能够建模AI技术采纳的长期动态效应，并有助于找到最优的AI采用策略。在该建模框架中，AI技术采纳的负面影响通过不良状态转移或负面……（原文摘要在此处截断）进行建模。

    arXiv:2611.30200v1 Announce Type: new  Abstract: AI technologies and AI agents play increasingly important roles in human society, including in education, economics, and research. Adopting AI technologies can bring immediate, and sometimes tremendous, rewards such as through productivity boost, but they can also bring negative effects including but not limited to losses of job and training opportunities, and cognitive capability declines. Thus, it is important to investigate the optimal ways of adopting AI technologies without different traps. In this paper, we develop a general multi-agent Markov decision process (MDP) based reinforcement learning (RL or MARL) modeling framework for determining and analyzing optimal adoption of AI technologies. This framework can model the long-term dynamic effects of AI adoption, and lead to finding the optimal AI adoption strategies. In our modeling framework, the negative effects of AI adoption are modeled by undesirable state transitions or negati
    
[^373]: 面向机器人操作的脉冲世界-动作模型

    Spiking World-Action Models for Robotic Manipulation

    [https://arxiv.org/abs/2611.30041](https://arxiv.org/abs/2611.30041)

    提出了首个脉冲世界-动作模型SpikingWAM，通过任务骨架状态、机体坐标系脉冲编码和网格重合注意力，在保持毫米级操作精度的同时大幅降低计算量与功耗，使世界-动作模型能够高效部署到机器人上。

    

    世界-动作模型预测世界如何响应动作，为实现通用具身智能提供了一条有前景的路径，但这类模型体量庞大且每次规划需要多次运行网络，因此难以部署到机器人上。脉冲神经网络使用稀疏的二值脉冲进行计算，并用加法代替乘法，从而节省功耗。然而，现有的世界-动作模型使用密集视频作为世界状态，因此其脉冲化版本会把大部分计算浪费在背景上。为此，我们提出了SpikingWAM——首个脉冲世界-动作模型，它使用稀疏的任务骨架作为世界状态。受生物运动控制只关注任务关键位置的启发，任务骨架状态保留机械臂和任务物体的关键点，并由一个小型脉冲前端从图像中估计物体关键点。机体坐标系脉冲编码（BFSC）和网格重合注意力（GCA）则保持了毫米级的精度。

    arXiv:2611.30041v1 Announce Type: cross  Abstract: World action models (WAMs) predict how the world responds to actions and offer a promising path toward general embodied intelligence, but they are large and run the network many times per plan, so they are hard to deploy on robots. Spiking neural networks (SNNs) compute with sparse binary spikes and use additions instead of multiplications, which saves power. However, existing WAMs use dense videos as the world state, so a spiking version would spend most of its computation on the background. We therefore introduce SpikingWAM, the first spiking WAM, which uses a sparse task skeleton as the world state. Inspired by biological motor control, which attends only to the key positions of a task, the Task Skeleton State (TSS) keeps the keypoints of the arm and the task objects, and a small spiking front end estimates the object keypoints from images. Body Frame Spike Coding (BFSC) and Grid Coincidence Attention (GCA) keep millimetre precision
    
[^374]: 从差异蛋白质组学到可解释AI规则：肺腺癌的SHAP-FOL-ILP建模

    Differential Proteomics to XAI Rules: A SHAP-FOL-ILP Modeling for Lung Adenocarcinoma

    [https://arxiv.org/abs/2611.29989](https://arxiv.org/abs/2611.29989)

    该研究构建了一个融合配对差异蛋白质组学、稀疏逻辑回归、SHAP归因与一阶逻辑归纳编程（FOL/ILP）的可解释建模流程，能从肺腺癌蛋白质组数据中自动提炼出可解释的分类规则。

    

    背景：我们在肺腺癌（LUAD）研究中开发了一个可解释的工作流程，将配对差异蛋白质组学、稀疏逻辑回归、SHAP归因分析与一阶逻辑（FOL）规则学习相结合。方法：我们分析了来自111名患者的213个CPTAC-LUAD组织样本（111个肿瘤组织、102个癌旁正常组织），其中包括102个配对样本。蛋白质效应估计与检验均基于相同的完整配对，并采用Benjamini-Hochberg校正。稀疏逻辑回归采用五折分层且按患者分组的嵌套交叉验证。预处理和模型选择仅限于训练数据内进行，特征选择在内层折叠中重复执行。另通过独立的五折按患者分组的评估，利用训练阶段衍生的证据和离散化方法，测试了SHAP引导的归纳逻辑编程（FOL/ILP）。结果：质量控制后保留了9,518种蛋白质。在FDR低于0.05且平均配对对数比差异绝对值不低于1的条件下，（摘要在此处截断）

    arXiv:2611.29989v1 Announce Type: new  Abstract: Background: We developed an interpretable workflow linking paired differential proteomics, sparse logistic regression, SHAP attribution, and first-order logic (FOL) rule learning in lung adenocarcinoma (LUAD).   Methods: We analysed 213 CPTAC-LUAD tissue samples (111 tumour, 102 adjacent-normal) from 111 patients, including 102 matched pairs. Protein effect estimation and testing used the same complete pairs, with Benjamini-Hochberg correction. Sparse logistic regression used five-fold stratified patient-grouped nested cross-validation. Preprocessing and model selection were confined to training data, with feature selection repeated within inner folds. A separate five-fold patient-grouped evaluation tested SHAP-guided inductive logic programming (FOL/ILP) using training-derived evidence and discretisation.   Results: Quality control retained 9,518 proteins. At FDR below 0.05 and an absolute mean paired log-ratio difference of at least 1,
    
[^375]: 视频即权重：将视频一次性编译为参数记忆与令牌记忆

    Video-as-Weights: Compiling a Video Once into Parametric and Token Memory

    [https://arxiv.org/abs/2611.28221](https://arxiv.org/abs/2611.28221)

    提出Video-as-Weights方法，无需预先知道问题即可将视频一次性编译为冻结解释器VLM的LoRA权重与前缀令牌记忆，既大幅节省显存，又能通过大模型向小模型的知识迁移提升小模型的视频理解能力。

    

    视觉语言模型（VLM）将视频表示为数千个视觉令牌，形成一个随视频长度增长而不断膨胀的键值缓存。与此同时，能够在有限硬件上运行的小型VLM对视频的理解能力远逊于大型模型。现有的压缩方法将视觉令牌缩短为简短的提示以节省内存，但小模型仍然通过固定权重来处理这些内容，无法弥合这一能力差距。为同时应对这两个挑战，我们提出了Video-as-Weights（VaW），它可以在不查看任何问题的情况下，将视频一次性编译到冻结的解释器VLM的参数与令牌记忆中。具体而言，一个编译器VLM观看视频，由一个单一的权重解码器从编译器的每一层联合生成解释器的LoRA权重和可选的前缀令牌，从而同时支持同模型编译以及跨模型规模与深度的强到弱迁移。在六个视频问答基准上，一个0.8B的int（摘要原文在此处截断）

    arXiv:2611.28221v1 Announce Type: cross  Abstract: Vision-language models (VLMs) represent videos as thousands of visual tokens, creating a large key-value cache whose memory grows with video length. At the same time, small VLMs that fit on limited hardware understand video far worse than large models. Existing compression methods shorten visual tokens into a brief prompt to save memory, yet the small model still processes them through fixed weights and cannot close this capability gap.   To address both challenges, we introduce Video-as-Weights (VaW), which compiles a video once without seeing any question into the parametric and token memory of a frozen interpreter VLM. Specifically, a compiler VLM watches the video, and a single weight decoder jointly generates the interpreter's LoRA weights and optional prefix tokens from every compiler layer, enabling both same-model compilation and strong-to-weak transfer across model sizes and depths.   Across six video QA benchmarks, a 0.8B int
    
[^376]: 决策模型是通用的过程奖励模型

    Decision Models Are General-Purpose Process Reward Models

    [https://arxiv.org/abs/2611.27068](https://arxiv.org/abs/2611.27068)

    DM-PRM无需步骤标签、微调或评论家，零样本地将通用的是非问答决策模型转化为通用过程奖励模型，仅通过每步一个问题即可显著提升语言智能体在家庭任务、网络购物等多种环境和多种RL方法上的表现。

    

    基于可验证结果的强化学习（RL）为语言智能体每个回合只提供一次奖励：每一步都被同等地分配信用，而当所有滚动尝试都失败时，模型无法从任务中学到任何东西。最后一公里——步级信用分配——通常需要步骤标签、学习到的评论家（critic）、昂贵的LLM裁判或手写规则。我们提出DM-PRM，它将一个通用的决策模型——即以概率回答是非问题的模型——零样本地转化为通用的过程奖励模型（PRM）：无需步骤标签、无需微调、无需评论家。DM-PRM对每一步只提出一个问题，并将标准化后的答案加到优势函数上。它可以插入任何策略梯度方法；一个模型，每个环境只需一段问题文本，即可服务于家庭任务、网络购物和多种RL方法。使用Qwen2.5-1.5B，它在ALFWorld上将GRPO提升了二十多分，在WebShop上提升了十多分，在ALFWorld上超越了GiGPO，并且只需少得多的迭代即可学会任务；它还能进一步改进……

    arXiv:2611.27068v1 Announce Type: new  Abstract: Reinforcement learning (RL) from verifiable outcomes gives a language agent one reward per episode: every step is credited alike, and nothing about the task is learned when all rollouts fail. The last mile, step-level credit, usually requires step labels, a learned critic, costly LLM judges or hand-written rules. We introduce DM-PRM, which turns a general-purpose decision model -- one answering yes/no questions with probabilities -- into a general-purpose process reward model (PRM), zero-shot: no step labels, no fine-tuning, no critic. DM-PRM asks one question per step and adds the standardised answers to the advantage. It plugs into any policy-gradient method; one model, with one question text per environment, serves household tasks, web shopping and multiple RL methods. With Qwen2.5-1.5B it lifts GRPO by over twenty points on ALFWorld and over ten on WebShop, overtakes GiGPO on ALFWorld and learns in far fewer iterations; it also impro
    
[^377]: JevRisk：基于语言决策模型的零样本金融风险评估

    JevRisk: Zero-Shot Financial Risk Assessment with a Language Decision Model

    [https://arxiv.org/abs/2611.26999](https://arxiv.org/abs/2611.26999)

    JevRisk提出了一个基于语言决策模型的零样本金融风险评估系统，通过遵循金融监管指南用代码计算精确风险指标，摆脱了对人工标签的依赖，并能在不同客户和风险类型间泛化。

    

    银行必须结合客户画像来解读金融活动，从而监控每位客户的金融风险，例如洗钱和信用违约。现有的银行风险监控系统大多基于专家设计的风险指标，这些指标对每位客户应用预定义的阈值，无法适应客户的个人情况。监督式模型可以从有标签的客户中识别风险模式，但每个标签通常需要专家审查或数月的还款历史，既缓慢又成本高昂。因此，金融风险评估需要一个零样本决策系统，以最大限度地减少对标签的依赖，并在不同客户和风险类型之间实现泛化。为此，我们提出了JevRisk，一个基于语言决策模型的零样本金融风险评估系统。JevRisk分两步工作：首先，遵循金融领域的监管指南，JevRisk用代码计算精确的风险指标……

    arXiv:2611.26999v1 Announce Type: cross  Abstract: Banks must monitor every customer's financial risk, such as money laundering and credit default, by interpreting financial activity in the context of the customer's profile. Existing risk monitoring systems of banks are mostly based on expert-designed risk indicators, which apply predefined thresholds to every customer and cannot adapt to their personal situations. Supervised models recognise risk patterns from labelled customers, but each label often needs an expert's review or months of repayment history, which is slow and costly. Financial risk assessment therefore calls for a zero-shot decision system that minimises the need for labels and generalises across customers and risk types. To this end, we present JevRisk, a system for zero-shot financial risk assessment with a language decision model. JevRisk works in two steps. First, following regulatory guidelines in the finance domain, JevRisk computes exact risk indicators with code
    
[^378]: 通过蒸馏神谕教师实现主动特征获取

    Active Feature Acquisition by Distilling an Oracle Teacher

    [https://arxiv.org/abs/2611.26598](https://arxiv.org/abs/2611.26598)

    该论文提出OracleImitator，首次显式构建了一个按候选特征对下游预测器误差影响进行排序的神谕教师，并通过软目标模仿将这一排序蒸馏为可部署的主动特征获取策略，在多模态医疗诊断和AFABench基准上于整个预算范围内匹配或超越现有方法，恢复约90%的可达准确率增益。

    

    获取一个实例的每一个特征往往代价高昂：一次测量可能带来金钱成本、时间延迟或隐私代价。主动特征获取通过学习一个策略来解决这一问题，该策略在预算约束下针对每个实例决定获取哪些特征。现有的AFA方法通过优化一个自行构建的效用目标来训练该策略，而不是蒸馏一个显式的教师。我们显式地构建了这个教师。在训练阶段，标签和未观测的特征值是可获得的，二者共同以闭式形式确定了这个教师：一个神谕，它根据每个候选特征对下游预测器误差的影响来对其进行排序。OracleImitator通过软目标模仿将这一排序蒸馏为一个可部署的策略。在多模态医疗诊断和AFABench基准上，OracleImitator在整个预算范围内匹配或超越了现有AFA方法，恢复了90%的可达准确率增益……

    arXiv:2611.26598v1 Announce Type: cross  Abstract: Acquiring every feature of an instance is often costly: a measurement can carry a monetary price, a time delay, or a privacy cost. Active Feature Acquisition (AFA) addresses this by learning a policy that decides, per instance, which features to acquire under a budget. Existing AFA methods train this policy by optimizing a self-constructed utility target rather than distilling an explicit teacher. We construct this teacher explicitly. At training time the label and the unobserved feature values are available, and together they determine the teacher in closed form: an oracle that ranks every candidate by its effect on the downstream predictor's error. OracleImitator distills this ranking into a deployable policy by soft-target imitation. Across multimodal medical diagnosis and the AFABench benchmark, OracleImitator matches or outperforms existing AFA methods across the budget range, recovering 90% of the attainable accuracy gain at unde
    
[^379]: 选择观察什么：用于视觉智能体可信评估的预算配对反事实审计

    Choosing What to Observe: Budget-Paired Counterfactual Audits for Credible Evaluation of Visual Agents

    [https://arxiv.org/abs/2611.24867](https://arxiv.org/abs/2611.24867)

    本文提出预算配对反事实审计这一评估协议，通过固定公共证据与区域绑定、仅扰动剩余观察预算或任务参数，将视觉智能体的准确率损失分解为逐步获取损失与终端决策损失，从而可信地将智能体的规划能力与决策能力分离评估。

    

    阅读密集文档的视觉智能体必须在候选区域之间合理分配有限的观察预算，然而答案准确率将智能体的观察位置选择、对剩余读取内容的适应方式以及停止观察后的回答方式混为一谈。我们提出了预算配对反事实审计这一评估协议，它在保持公共证据和区域绑定不变的同时，仅对剩余预算或声明的任务参数进行扰动，并为每个已获取的历史记录赋予精确的延续价值。由此产生的核算体系将损失的预期准确率分解为逐步获取损失和终端决策损失，从而将智能体的规划能力与固定角色启发式方法区分开来。在四十个配对路由锚点和五个开放权重（模型上进行的实验表明……）（原文摘要在此处截断）

    arXiv:2611.24867v1 Announce Type: new  Abstract: Visual agents that read dense documents must ration a finite observation budget across candidate regions, yet answer accuracy conflates where an agent looks, how it adapts to the reads that remain, and how it an?swers once observation stops. We introduce budget-paired counterfactual audits, an evaluation protocol that holds public evidence and region bindings fixed while perturbing only the remaining budget or de?clared task parameters, and credits every acquired history with exact continuation values. The resulting accounting decomposes lost expected accuracy into stepwise acquisition loss and terminal decision loss, separating planning from fixed-role heuristics. Across forty paired routing anchors, five open-weight
    
[^380]: StatePortal：用于测试交互式软件深层状态的智能体检查点合成方法

    StatePortal: Agentic Checkpoint Synthesis for Testing Deep States in Interactive Software

    [https://arxiv.org/abs/2611.23257](https://arxiv.org/abs/2611.23257)

    StatePortal 提出了一种智能体方法，能从自然语言测试用例和只读源码中自动合成可版本化、可重放的检查点，从而解决交互式 GUI 软件测试中反复到达深层状态的成本瓶颈。

    

    大型语言模型降低了为具有图形用户界面（GUI）的交互式软件生成代码的工作量。对于此类软件，一个关键的测试瓶颈是到达深层状态，即需要较长交互历史才能到达的状态。到达该状态的成本在每次代码提交间反复产生，而本可摊销该成本的 GUI 自动化技术又依赖于自渲染引擎所不提供的 DOM 或无障碍树。我们提出 StatePortal，这是一个智能体，它能够基于自然语言功能测试用例和对目标源代码的只读访问，合成一个检查点——一种能够恢复该状态、可版本化且可重放的制品。检查点通过一个针对每个应用的钩子来恢复，该钩子由一个引导智能体一次性绑定或合成，无需手写钩子代码。由于检查点可能在满足状态检查的同时渲染不正确，检查点通过程序化状态与视觉相结合的混合评估进行评分：验收标准……

    arXiv:2611.23257v1 Announce Type: cross  Abstract: Large language models have reduced the effort to generate code for interactive software with graphical user interfaces (GUIs). For such software, a key testing bottleneck is reaching a deep state, one that requires a long interaction history. The cost of reaching it recurs across commits, and the GUI automation that could amortize it assumes a DOM or accessibility tree that self-rendered engines do not expose. We introduce StatePortal, an agent that synthesizes a checkpoint, an artifact that restores that state and can be versioned and replayed, from a natural-language functional test case and read-only access to the target's source code. The checkpoint is restored through a per-application hook that an onboarding agent binds or synthesizes once without hand-written hook code. Because a checkpoint can satisfy state checks while rendering incorrectly, checkpoints are scored by hybrid programmatic-state and visual evaluation: acceptance 
    
[^381]: 图灵智能体：面向数学研究的智能体形式化验证

    Turing Agent: Agentic Formal Verification for Mathematical Research

    [https://arxiv.org/abs/2611.21299](https://arxiv.org/abs/2611.21299)

    该论文提出“图灵智能体”，一个对研究级数学进行端到端形式化验证的智能体框架，通过集成定理形式化与证明形式化智能体的双层架构，结合结构化证明分解、并行验证、证明经验积累和选择性语义审查，确保AI生成的数学证明可信可靠。

    

    大型语言模型（LLM）正在快速推进数学发现，其能力已超越基准测试级别的问题求解，开始攻克前沿研究问题。这一进展正引领数学进入一个“证明丰裕”的时代，同时也带来一个根本性挑战：如何确保不断增长的AI生成证明的正确性，并将其转化为可信的、经机器验证的数学知识？我们提出了图灵智能体，这是一个旨在对研究级数学进行端到端形式化验证编排的智能体框架。其双层架构集成了定理形式化智能体与证明形式化智能体，并通过结构化证明分解、并行验证、证明经验积累以及选择性语义审查加以增强。借助与理论计算机科学（TCS）研究者的合作，我们将评估重点放在TCS这一要求极高的领域上，该领域以复杂的量词结构为特征。

    arXiv:2611.21299v1 Announce Type: new  Abstract: Large language models (LLMs) are rapidly advancing mathematical discovery, moving beyond benchmark-level problem solving to tackle frontier research problems. This progress is ushering mathematics into an era of proof abundance, raising a fundamental challenge: how can we ensure the correctness of the ever-growing volume of AI-generated proofs and transform them into trustworthy, machine-verified mathematical knowledge? We introduce Turing Agent, an agent harness designed to orchestrate end-to-end formal verification of research-level mathematics. Its wo-scale architecture integrates theorem formalization and proof formalization agents, empowered by structured proof decomposition, parallel verification, accumulated proof experience, and selective semantic review. Leveraging our collaborations with theoretical computer science (TCS) researchers, we focus our evaluation on TCS, a particularly demanding domain characterized by intricate qua
    
[^382]: Craftax中基于续写引导的LLM程序策略与目标编译器演化

    Continuation-Guided LLM Evolution of Program Policies and Goal Compilers in Craftax

    [https://arxiv.org/abs/2611.19537](https://arxiv.org/abs/2611.19537)

    该论文提出反馈级联框架，通过从回合回报到层级目标的渐进式细化，将LLM演化的程序策略在Craftax中的最终关卡到达率从不足1%提升至50%，并将控制器分解为环境解释器与目标编译器以实现对新目标的复用。

    

    编码智能体能够从模拟器反馈中合成并优化基于代码的策略，使生成的程序在执行时无需任何推理模型调用。但对于长时程任务，存在两个挑战：局部改进可能损害最终成功率，且切换到新目标需要重新进行一次昂贵的合成运行。我们提出了一个框架，首先通过反馈级联来细化策略以培养任务能力，即从回合回报逐步过渡到层级目标和信念更新，这些内容可以从模拟器中获得密集的评分。在Craftax游戏——一个部分可观测且程序化生成的环境中——仅通过回合级反馈进行细化时，策略在最终关卡的到达率停滞在不到1%，而采用反馈级联后，优化后的策略有50%的概率到达最终阶段（28%的概率击败最终Boss）。此外，为了使这种能力能够复用于新目标，我们将先前的控制器分解为环境解释器 $I（摘要原文在此处截断）

    arXiv:2611.19537v1 Announce Type: new  Abstract: Coding agents can synthesize and optimize code-based policies from simulator feedback, allowing the resulting program to act with zero inference model calls. But for long horizon tasks, two challenges arise: local improvements can hurt final success and switching to a new objective requires another expensive synthesis run. We propose a framework that first develops competence by refining the policy through a feedback cascade, moving from episode returns to hierarchical goals and belief updates which can be scored densely from simulator. In the Craftax game, a partially observed and procedurally generated environment, refinements via episode level feedback stall at <1% final-level arrival, whereas with the feedback cascade the optimized policy reaches the final stage 50% of time (28% final boss defeats). Furthermore, to make this competence reusable towards new goals, we factor the previous controller into an environment interpreter $I$ (
    
[^383]: EgoX：基于具身梦境的第一人称视角跨具身操作

    EgoX: Egocentric Cross-Embodiment Manipulation with Embodiment Dreaming

    [https://arxiv.org/abs/2611.16728](https://arxiv.org/abs/2611.16728)

    EgoX提出了一种第一人称视角的跨具身学习框架，通过为每个观测和动作模态配置专用分词器与专家模块、共享Transformer主干，并借助仅在训练阶段使用的“具身梦境”未来状态预测目标，使通用操作策略能够有效利用人类、真实机器人和仿真智能体的异构演示数据。

    

    通用操作策略可以从人类、真实机器人和仿真智能体的互补经验中受益。然而，三者之间在形态结构、感知方式和控制接口上的差异，使得从它们组合的演示数据中进行有效学习变得困难。我们提出了EgoX，一个第一人称视角的跨具身学习框架，通过语义上相互对应的观测模态和动作模态来组织异构演示数据。EgoX在这一混合数据上预训练一个带具身梦境的模块化跨具身Transformer（MXT+），并在目标具身的演示数据上进行微调。在每个具身体内，MXT+为每个观测模态分配一个专用的分词器，为每个动作模态分配一个专用的专家，而Transformer主干则在所有具身之间共享。一个仅在训练阶段使用的具身梦境目标函数用于预测未来视觉状态和本体感觉状态的潜在表示，从而鼓励共享主干……（原文摘要在此处截断）

    arXiv:2611.16728v1 Announce Type: cross  Abstract: Generalist manipulation policies can benefit from the complementary experience of humans, real robots, and simulated agents. However, differences in morphology, sensing, and control interfaces make it difficult to learn effectively from their combined demonstrations. We introduce EgoX, an egocentric cross-embodiment learning framework that organizes heterogeneous demonstrations through semantically corresponding observation and action modalities. EgoX pretrains a Modularized Cross-Embodiment Transformer with Embodiment Dreaming (MXT+) on this mixture and fine-tunes it on target-embodiment demonstrations. Within each embodiment, MXT+ assigns a dedicated tokenizer to each observation modality and a dedicated expert to each action modality, with a Transformer trunk shared across embodiments. A training-only embodiment-dreaming objective predicts latent representations of future visual and proprioceptive states, encouraging the shared trun
    
[^384]: 迈向鲁棒的视觉-语言推理：基于掩码扩散模型的多阶段优化流程

    Towards Robust Vision-Language Reasoning: A Multi-Stage Optimization Pipeline with Masked Diffusion Model

    [https://arxiv.org/abs/2611.15238](https://arxiv.org/abs/2611.15238)

    提出了一种无需动作专家或专家混合模块、贯穿后训练与推理的多阶段优化流程，将掩码扩散生成模型成功迁移到自动驾驶的视觉-语言推理中，通过优化规划输入表示抑制幻觉、借助指标引导的多样性过滤强化学习，从而提升推理鲁棒性。

    

    离散扩散生成正成为一种有竞争力的自回归生成替代方案，它通过迭代精炼对整个 token 序列进行去噪。其全局规划与渐进式纠错能力尤其适合自动驾驶。然而，将这种生成范式从通用场景迁移到驾驶场景时，在训练和推理两个阶段都会引入显著的领域差距。为了释放其潜力，我们针对标准视觉-语言模型架构提出了一种多阶段优化流程，无需辅助动作专家模块或专门的专家混合 Transformer，涵盖后训练与推理阶段。在监督微调阶段，我们优化规划输入的表示，以抑制任务响应中的幻觉。在强化学习阶段，我们引入基于指标的多样性过滤，以识别更强的学习起点并改进策略探索/利用……

    arXiv:2611.15238v1 Announce Type: new  Abstract: Discrete diffusion generation is emerging as a competitive alternative to autoregressive generation by denoising the entire token sequence through iterative refinement. Its global planning and progressive correction capabilities are particularly well suited to autonomous driving. However, transferring this generation paradigm from general-purpose settings to driving introduces substantial domain gaps in both training and inference. To unlock its potential, we propose a multi-stage optimization pipeline for standard vision-language model architectures, without auxiliary action experts or specialized mixture-of-experts Transformer, spanning post-training and inference. During supervised fine-tuning, we optimize the representation of planning inputs to suppress hallucinations in task responses. During reinforcement learning, we introduce metric-guided diversity filtering to identify stronger learning starting points and improve policy explo
    
[^385]: 当安全成为攻击面：操纵工具使用型AI代理的弃权行为

    When Safety Becomes an Attack Surface: Manipulating Abstention in Tool-Using AI Agents

    [https://arxiv.org/abs/2611.14864](https://arxiv.org/abs/2611.14864)

    该论文揭示了AI代理的弃权机制本身可被武器化——攻击者只需在低信任内容中伪造风险警告即可诱导代理过度弃权、阻断合法任务完成，并提出“先验证后弃权”协议，通过核实警告来源的权威性来防御这种新型可用性攻击。

    

    AI代理“不采取行动”的决定本身可能成为一种攻击面。我们研究了“警告诱发的过度弃权”，这是一种可用性攻击，攻击者在低信任度内容中放置伪造的风险警告，以阻止合法任务的完成。我们的核心前提是：安全的弃权需要同时评估所声称的风险本身以及支持该风险的证据的权威性。我们开发了受控的反事实任务变体，改变风险内容、来源出处和警告措辞，并评估了一种“先验证后弃权”协议，该协议通过权威记录或底层内容来核实警告的真实性。在三个模型系列和51个可注入的AgentAbstain任务对上的评估表明，“谨慎优先”的提示策略会放大这种攻击。对于Gemini模型，诱发的过度弃权从9.8%上升至86.3%，而干净任务的完成率保持不变。匹配措辞的对比实验进一步揭示了对警告语言的敏感性，并存在显著的……（摘要在此处截断）

    arXiv:2611.14864v1 Announce Type: cross  Abstract: An AI agent's decision not to act can itself become an attack surface. We study warning-induced over-abstention, an availability attack in which adversaries place fabricated risk warnings in low-trust content to prevent legitimate task completion. Our central premise is that safe abstention requires evaluating both the claimed risk and the authority of the evidence supporting it. We develop controlled counterfactual task variants that vary risk content, source provenance, and warning wording, and evaluate a Verify-Before-Abstain protocol that corroborates warnings against authoritative records or the underlying content. Across three model families and 51 injectable AgentAbstain task pairs, caution-first prompting amplifies the attack. For Gemini, induced over-abstention rises from $9.8\%$ to $86.3\%$, despite unchanged clean-task completion. Matched wording comparisons further reveal sensitivity to warning language, with substantial va
    
[^386]: 合并之前先审计：来源溯源、探测与持续 LoRA 组合

    Audit Before You Merge: Provenance, Probing, and Continual LoRA Composition

    [https://arxiv.org/abs/2611.10684](https://arxiv.org/abs/2611.10684)

    该论文提出在合并公开 LoRA 适配器前必须进行来源审计（基础模型匹配与非平凡增量范数检查）和无泄漏探测协议，并证明朴素合并会造成显著性能下降，而任务算术可将性能维持在未合并基础模型的标准误差范围内。

    

    arXiv:2611.10684v2 公告类型：替换。摘要：对公开 LoRA 适配器进行事后合并是一条无需梯度的有吸引力的持续适应路径，但在该设置下对灾难性遗忘的可靠测量依赖于此前工作尚未解决的基础设施。我们将每次适配器合并视为持续学习设置中的一个顺序任务，将指令微调基础模型的能力视为任务 0，并在 Llama-3.1-8B-Instruct 上研究遗忘现象。公开适配器库中包含无法通过基本来源检查的模块：隐式的基础模型版本不匹配以及接近零的增量范数，将这些模块纳入会使测得的干扰膨胀约 10 个百分点。我们提出了一项双重检查审计（基础模型匹配、非平凡增量范数）和无泄漏探测协议，作为在该设置下开展任何遗忘研究的前提条件。在一个经过审计的 4 适配器集合上，朴素合并导致 GSM8K 下降 10.5 个百分点、HumanEval 下降 18.3 个百分点，而 lambda=0.5 的任务算术则与未合并的基础模型处于同一标准误差范围内。

    arXiv:2611.10684v2 Announce Type: replace  Abstract: Post-hoc merging of public LoRA adapters is an attractive gradient-free path to continual adaptation, but reliable measurement of catastrophic forgetting in this setting depends on infrastructure that prior work has not addressed. We treat each adapter merge as a sequential task in a continual-learning setting, with the instruction-tuned base model's capabilities as Task 0, and study forgetting on Llama-3.1-8B-Instruct. Public adapter hubs contain modules that fail basic provenance checks: silent base-version mismatches and near-zero delta norms whose inclusion inflates measured interference by ~10pp. We propose a two-check audit (base-model match, non-trivial delta norm) and a leakage-free probing protocol as preconditions for any forgetting study in this setting. On an audited 4-adapter set, naive merging causes -10.5pp on GSM8K and -18.3pp on HumanEval, while Task Arithmetic at lambda=0.5 sits within a standard error of the unmerg
    
[^387]: 目标分支LaCAM：以临时目标作为搜索分支求解密集多智能体路径规划

    Goal-Branching LaCAM: Temporary Goals as Search Branches in Dense Multi-Agent Pathfinding

    [https://arxiv.org/abs/2611.07528](https://arxiv.org/abs/2611.07528)

    提出目标分支方法，为阻塞智能体分配临时目标并将其作为LaCAM搜索的额外分支，在保持算法完备性的同时显著提升了密集多智能体路径规划实例的求解成功率。

    

    LaCAM是一种基于搜索的多智能体路径规划（MAPF）求解器，它对联合配置进行深度优先搜索，使用PIBT生成后继节点，并通过惰性添加单智能体约束来探索替代方案。尽管LaCAM具有完备性，但在密集且走廊繁多的实例上会表现不佳，因为将阻塞的智能体从死锁中解救出来需要多个智能体的协调移动，这些移动往往偏离各自的目标，而PIBT的贪婪单步后继节点很少会提出此类移动，LaCAM只能通过逐个枚举智能体约束来达到这些移动。本文提出目标分支方法，即为阻塞智能体分配临时目标，并将每个临时目标作为LaCAM搜索的额外分支进行尝试。我们研究了选择这些临时目标的随机规则和走廊感知规则，并证明任何此类规则都能保持完备性。在三张迷宫和房间地图的密集实例（60-90%的自由单元格被占用）上，目标分支方法解决了89%的实例……

    arXiv:2611.07528v1 Announce Type: new  Abstract: LaCAM is a search-based solver for multi-agent pathfinding (MAPF) that runs a depth-first search over joint configurations, using PIBT to generate successors and lazily adding single-agent constraints to explore alternatives. Although LaCAM is complete, it can struggle on dense, corridor-heavy instances because extracting blocking agents from deadlocks requires coordinated moves of several agents, often away from their goals, which PIBT's greedy one-step successors rarely propose and which LaCAM can only reach by enumerating constraints one agent at a time. This paper proposes Goal-Branching, where blocking agents are given temporary goals, each tried as an additional branch of LaCAM's search. We examine random and corridor-aware rules for choosing these temporary goals and show that completeness is preserved for any such rule. On dense instances (60-90% of free cells occupied) of three maze and room maps, Goal-Branching solves 89% of in
    
[^388]: 从水文定律到流域模型：一个基于过程的模型在三大洲上达到与深度学习相当的精度

    From hydrological laws to catchment models: A process-based model matches deep-learning accuracy on three continents

    [https://arxiv.org/abs/2611.06382](https://arxiv.org/abs/2611.06382)

    该研究基于守恒、耗散和聚合三条水文定律构建简约流域模型CaRT，并通过AI代理辅助的假设驱动迭代细化得到CaRT+模型，在不使用日尺度神经网络的情况下于三大洲达到与深度学习相当的精度，证明物理定律约束的低维模型可以匹敌神经网络。

    

    Dooge曾提出水文在流域尺度上是否存在定律的问题。我们则要问：一个在物理定律约束下构建的低维系统，能否达到神经网络在相同输入下超越基于过程的模型的精度。三条定律约束着一个集总式流域模型：守恒定律使其成为一个由通量连接的储量网络；耗散定律确定了每个通量的符号；聚合定律决定了未解析的组成部分如何通过阈值分布上的有效定律和对强迫的记忆进入通量。这些定律允许多种细化方式。在此框架下的一个简约模型CaRT（每个流域11个参数），在AI代理辅助的循环中被逐步细化。每次细化都通过文献中的一个假设来解决观察到的模型缺陷。最终得到的CaRT+模型具有十四个状态变量、每个流域35个参数，且不包含任何日尺度神经网络。大多数细化源于对阈值的聚合或来自新的状态变量。

    arXiv:2611.06382v1 Announce Type: cross  Abstract: Dooge asked whether hydrology has laws at the catchment scale. We ask whether a low-dimensional system built under physical laws can match the accuracy of neural networks that outperform process-based models on the same inputs. Three laws constrain a lumped catchment model. Conservation makes it a flux-connected storage network, dissipation fixes the sign of every flux and aggregation determines how the unresolved composition enters the fluxes, through effective laws over threshold distributions and a memory of the forcing. These laws admit four kinds of refinement. A parsimonious model under them, CaRT (11 parameters per catchment), is refined in a loop assisted by AI agents. Each refinement addresses an observed deficit through a hypothesis from the literature. The result, CaRT+, has fourteen states, 35 parameters per catchment and no daily neural network. Most refinements follow from aggregation over thresholds or from variables tha
    
[^389]: AI 何时应该决策、移交与偏离？面向已故供者肾脏分配的负责任自动化

    When Should AI Decide, Defer, and Deviate? Responsible Automation for Deceased Donor Kidney Allocation

    [https://arxiv.org/abs/2610.39045](https://arxiv.org/abs/2610.39045)

    本文提出了一个负责任自动化的决策框架，明确基于历史数据训练的 AI 何时应推荐决策、何时应移交人类专家、何时应标记数据中的可疑模式并偏离历史做法，并以已故供者肾脏分配为案例，展示如何利用 AI 识别高丢弃风险肾脏以进行顺序外分配，从而在减少器官浪费与维护分配公平之间取得平衡。

    

    我们探讨：基于历史决策训练的 AI 何时应被允许推荐决策、何时应移交人类专家，以及在何种情况下应标记数据中的可疑模式并偏离过去的做法。这个问题颇具挑战性，因为历史决策记录的是“实际做了什么”而非“本应做什么”，并且在数据稀疏之处，模型的预测可能因过于不确定而无法据以行动。我们以已故供者肾脏分配为案例研究，提供了一个解决该问题的框架。在美国，近 30% 从已故供者获取的肾脏最终未能移植，主要原因是它们难以通过标准的等待名单顺序完成分配。可以利用 AI 标记那些可能延迟分配或分配失败的肾脏，以便进行顺序外分配，但这样做会跳过等待名单中排名更高的候选者。因此，只有当器官明显面临高丢弃风险时，才应使用顺序外分配。

    arXiv:2610.39045v1 Announce Type: new  Abstract: We ask when an AI trained on historical decisions should be allowed to recommend decisions, defer to human experts, or in other cases, flag concerning patterns in data and deviate from past practice. This can be challenging because past decisions record what was done rather than what should have been done, and where data is sparse, a model's predictions may be too uncertain to act on. We provide a framework for addressing this problem using a case study in deceased-donor kidney allocation. Nearly 30% of kidneys recovered from deceased donors in the United States are never transplanted, largely because they are hard to place through the standard waitlist sequence. One can use AI to flag kidneys at risk of delayed or failed placement for out-of-sequence (OOS) allocation, but this comes at the cost of bypassing candidates higher on the waitlist. Thus, OOS allocation should only be used when the organ is demonstrably at high risk of discard 
    
[^390]: 验证学习理论：AI辅助判断中核查与保持的过程模型

    Verification Learning Theory: A Process Model of Checking and Retention in AI-Assisted Judgment

    [https://arxiv.org/abs/2610.37875](https://arxiv.org/abs/2610.37875)

    该论文提出“验证学习理论”（VLT）这一过程模型，将AI助手的感知可靠性与用户核查证据的行为、以及核查历史与规则知识的保持联系起来，并预测即使没有观察到AI实际犯错，仅感知到AI可能出错也能通过促进核查来提升延迟的独立判断能力，但若核查已被强制执行则该优势消失。

    

    准确的AI辅助能够改善即时判断，同时却减少了练习独立完成任务所需操作的机会。验证学习理论（Verification Learning Theory, VLT）针对“论断评估练习，随后获得正确、独立且针对特定规则的反馈”这一场景，对上述可能性进行了形式化建模。该模型将用户感知到的助手可靠性与其对证据的核查行为联系起来，并将核查历史与被保持下来的规则使用联系起来。其严格形式假设：任务要求和感知可靠性只能通过核查来影响学习，且每次真实核查带来的学习量相等。因此，该理论预测：即使没有观察到助手犯错，仅仅感知到助手“可能出错”也能改善延迟的独立判断；而当核查本来就被要求并且已经执行时，这一优势便会消失。针对特定规则的收益以及基于核查历史的预测为进一步检验提供了途径。仿真分析了这些核心承诺的后果及其对参数的依赖性。

    arXiv:2610.37875v1 Announce Type: new  Abstract: Accurate AI assistance can improve immediate judgments while reducing opportunities to practise the operations needed for independent performance. Verification Learning Theory (VLT) formalises this possibility for claim-evaluation practice followed by correct, independent, rule-specific feedback. The model links perceived assistant reliability to evidence checking and links the history of those checks to retained rule use. Its strict form assumes that task demands and perceived reliability influence learning only through checking, with equal learning per genuine check. It therefore predicts that perceived fallibility can improve delayed unaided judgment even without observed assistant errors, and that this advantage disappears when checking is already required and performed. Rule-specific gains and forecasts from checking histories provide further tests. Simulations examine the consequences and parameter dependence of these commitments; 
    
[^391]: Trinity：面向多模态智能体的能力驱动递归自我改进

    The Trinity:Capability-Driven Recursive Self-Improvement for Multimodal Agents

    [https://arxiv.org/abs/2610.36077](https://arxiv.org/abs/2610.36077)

    提出了The Trinity递归自我改进框架，通过Creator、Explorer、Evolver三个角色将世界生成与Harness进化相耦合，并以共享能力需求为基础将任务树重组为分层能力树，从而实现多模态智能体的能力驱动自我进化。

    

    多模态智能可以被视为在人类引导下，通过交互实现的世界与智能体之间的共同进化。然而，扩展这一过程面临两个瓶颈：构建异构且可验证的环境成本高昂，而人工的Harness迭代无法跟上日益增长的任务多样性和复杂性。一个关键洞察是，具有不同模态和表面形式的任务可以共享相同的底层能力需求。因此，我们提出了The Trinity，这是一个递归自我改进框架，通过三个角色——Creator（创造者）、Explorer（探索者）和Evolver（进化者）——将世界生成与Harness进化耦合起来。基于经过验证的执行轨迹，Evolver将任务组织的基础从表面类别转向共享需求，将原始任务树重组为分层的能力树。我们提出了能力驱动的Real2Sim2Real：对于处于同一节点的异构任务，Creator将其共同的能力……（摘要在此处截断）

    arXiv:2610.36077v1 Announce Type: new  Abstract: Multimodal intelligence can be viewed as human-guided co-evolution between worlds and agents through interaction. However, scaling this process faces two bottlenecks: constructing heterogeneous, verifiable environments is costly, and manual Harness iteration cannot keep pace with growing task diversity and complexity. A key insight is that tasks with different modalities and surface forms can share the same underlying capability requirements. We therefore introduce The Trinity, a recursive self-improvement framework coupling world generation with Harness evolution through three roles: Creator, Explorer, and Evolver. Drawing on verified execution trajectories, Evolver shifts the basis of task organization from surface categories to shared requirements, reorganizing the original task tree into a hierarchical capability tree. We introduce Capability-Driven Real2Sim2Real: for heterogeneous tasks at the same node, Creator abstracts their comm
    
[^392]: 面向双曲输运图神经求解器的CFL感知边设计

    CFL-aware edge design for graph neural solvers of hyperbolic transport

    [https://arxiv.org/abs/2610.33769](https://arxiv.org/abs/2610.33769)

    该研究发现通过在图神经网络的边上引入显式的边局部CFL信号（涵盖方向、长度和波速等输运相互作用信息），能够显著提升GNN对双曲偏微分方程中激波和不连续现象的建模能力，即使在采用比训练时更大的时间步长时也能保持稳定。

    

    双曲偏微分方程（PDE）以有限速度沿特征线输运信息，常产生激波和不连续现象，这些在数值上难以捕捉。图神经网络（GNN）提供了可学习的更新规则，但仅靠邻居聚合并不能告诉GNN信息需要传播多远以及沿哪条边传播。因此，当GNN模型采用比训练时更大的时间步长时，激波前沿会变得模糊，振荡也会增长。在这项工作中，我们探讨将输运尺度显式表示为边局部的库朗-弗里德里希斯-列维（CFL）信号是否能增强GNN建模双曲PDE的能力。在保持架构固定的情况下，我们仅改变提供给每条边的信息，从原始边形式到通过方向、长度和波速逐步揭示边局部输运相互作用的形式。由于所有这些都是由相同的要素计算得出的……

    arXiv:2610.33769v1 Announce Type: cross  Abstract: Hyperbolic partial differential equations (PDEs) transport information at finite speed along characteristics, often producing shocks and discontinuities that are challenging to capture numerically. Graph neural networks (GNNs) offer learned update rules, but neighbor aggregation alone does not tell a GNN how far information must travel and along which edge. As a result, when a GNN model takes a time step larger than what was used in training, shock fronts smear and oscillations grow. In this work, we ask whether making the scale of transport explicit as an edge-local Courant-Friedrichs-Lewy (CFL) signal can enhance GNNs' ability to model hyperbolic PDEs. Holding the architecture fixed, we vary only the information given to each edge, from a raw edge form to forms that progressively expose the edge-local transport interaction through direction, length, and wave speed. Because all of these are computed from the same ingredients, what cha
    
[^393]: SOPO：苏格拉底引导的策略优化用于片段级幻觉检测

    SOPO: Socratic Guided Policy Optimization for Span-Level Hallucination Detection

    [https://arxiv.org/abs/2610.32212](https://arxiv.org/abs/2610.32212)

    SOPO提出了一种苏格拉底引导的多轮强化学习框架，通过教师模型提供基于真实标签的间接提示来引导推理轨迹，从而解决片段级幻觉检测中的定位模糊、困难样本奖励稀疏和长度膨胀问题。

    

    大语言模型（LLMs）已在各种自然语言处理任务中得到广泛应用，但存在幻觉问题，即生成不忠实或不一致的内容。虽然可验证奖励强化学习（RLVR）在推理任务中展现出有前景的应用，但将其应用于片段级幻觉检测面临定位模糊性、困难样本奖励稀疏以及不受控的长度膨胀等挑战。为解决这些问题，我们提出了苏格拉底引导的策略优化（SOPO），这是一个用于鲁棒幻觉检测的多轮强化学习框架。SOPO的关键创新在于苏格拉底反馈机制，其中教师模型通过提供从真实标签推断出的间接提示，在采样过程中引导推理轨迹。这种教师引导的方法使模型能够为困难样本生成更有效的推理轨迹，从而缓解奖励稀疏问题。

    arXiv:2610.32212v1 Announce Type: cross  Abstract: Large Language Models (LLMs) have gained widespread adoption in various natural language processing tasks, but suffer from hallucination issues where they generate unfaithful or inconsistent content. While Reinforcement Learning with Verifiable Rewards (RLVR) has shown promising applications in reasoning tasks, its application to span-level hallucination detection is challenged by localization ambiguity, reward sparsity on hard examples, and uncontrolled length inflation. To address these issues, we introduce Socratic Guided Policy Optimization (SOPO), a multi-turn RL framework for robust hallucination detection. The key innovation of SOPO is a Socratic feedback mechanism, where a teacher model guides the reasoning trajectories during rollout by providing indirect hints inferred from the ground truth. This teacher-guided approach enables the model to generate more effective reasoning trajectories for hard examples, thus alleviating rew
    
[^394]: 基于换道预测的自动驾驶车辆决策制定与乘坐舒适性评估

    Decision Making and Ride Comfort Evaluation Based on Lane-Change Prediction for Autonomous Vehicles

    [https://arxiv.org/abs/2610.30528](https://arxiv.org/abs/2610.30528)

    本研究提出将基于知识图谱嵌入和贝叶斯推断的换道预测方法集成到自动驾驶决策中，可提前3-4秒预判周围车辆的换道行为，相比反应式驾驶策略有效避免了碰撞并改善了乘坐舒适性。

    

    预测周围车辆的换道意图能够使自动驾驶车辆预判潜在危险并采取主动响应，而非仅仅依赖被动反应式操作。本研究探讨了将基于知识图谱嵌入和贝叶斯推断的换道预测集成到自动驾驶车辆决策制定中的益处。在CARLA仿真平台构建的危险汇入场景中，研究评估了三种驾驶策略：反应式驾驶、基于预测的纵向动作以及基于预测的横向动作。所提出的预测模型能够在周围车辆实际换道发生前约3-4秒预判其行为，从而使本车能够相应地调整自身行为。在代表性仿真记录中，反应式驾驶导致碰撞并伴随剧烈减速。相比之下，基于预测的纵向动作通过提前制动建立起安全的（原文在此处截断）

    arXiv:2610.30528v1 Announce Type: cross  Abstract: Predicting surrounding vehicles' lane-change intentions enables autonomous vehicles to anticipate potential hazards and respond proactively rather than relying solely on reactive maneuvers. This study investigates the benefits of integrating lane-change prediction, based on knowledge graph embeddings and Bayesian inference, into autonomous vehicle decision-making. Three driving strategies are evaluated in risky merging scenarios simulated in CARLA: reactive driving, prediction-based longitudinal action, and prediction-based lateral action. The proposed prediction model anticipates the surrounding vehicle's lane change approximately 3-4 seconds before its occurrence, allowing the ego vehicle to adjust its behavior accordingly. In the representative simulation records, reactive driving results in a collision accompanied by aggressive deceleration. In contrast, prediction-based longitudinal action initiates early braking to establish a sa
    
[^395]: 借助人机协作发现循环突破Lehmer问题的高次数障碍

    Breaking the high-degree barrier in Lehmer's problem with a human-AI discovery loop

    [https://arxiv.org/abs/2610.30277](https://arxiv.org/abs/2610.30277)

    该论文通过结合对话式提示、快速数值流水线、精确符号验证和大规模分布式搜索的人机协作发现循环，首次系统性地突破了Lehmer问题中小Mahler测度不可约整数多项式构造仅限于180次以内偶数的高次数障碍。

    

    尽管人工智能（AI）在数学推理方面进展迅速，尤其是在定理证明领域，但大规模计算探索与分析综合为提出新的数学猜想提供了一条互补路径。在本文中，我们通过对1933年提出的Lehmer问题进行人机协作来践行这一路径。该问题探讨的是：整数多项式的Mahler测度——它衡量多项式的根偏离单位圆的程度——能否被任意地逼近1。此前，具有小Mahler测度的不可约整数多项式的构造，仅在最高180次的偶数次数范围内被系统地实现过。在本文中，我们通过一个人机协作发现循环来攻克高次数领域，在该循环中，我们将对话式提示与快速数值流水线、精确符号验证器以及大规模分布式搜索相结合。通过这一交互式循环，我们推导出了四参数的广义Boyd多项式族（摘要在此处被截断）。

    arXiv:2610.30277v2 Announce Type: replace  Abstract: While artificial intelligence (AI) has made rapid progress in mathematical reasoning, particularly in theorem proving, large-scale computational exploration and analytical synthesis offer a complementary path to formulating new mathematical conjectures. In this paper, we pursue this path through human-AI collaboration on Lehmer's problem from 1933. It asks whether the Mahler measure of an integer polynomial, which measures how far its roots stray from the unit circle, can be made arbitrarily close to 1. Previously, constructing irreducible integer polynomials with small Mahler measure was carried out systematically only for even degrees up to 180. Here, we address the high-degree regime through a human-AI discovery loop, in which we extend conversational prompting with a fast numerical pipeline, an exact symbolic verifier, and large-scale distributed search. Through this interactive loop, we derive the four-parameter Generalized Boyd
    
[^396]: 在位置超级劫规则下求解围棋：可靠的证明迁移与新的棋盘价值

    Solving Go under Positional Superko: Sound Proof Transfer and New Board Values

    [https://arxiv.org/abs/2610.29414](https://arxiv.org/abs/2610.29414)

    提出了并行深度优先证明数求解器 Sanko，其核心证明迁移定理以可靠方式恢复了位置超级劫规则下被破坏的置换表、死活判断和着法剪枝三大工具，将 5x5 围棋的求解时间从 5.25 小时缩短至 16 分钟。

    

    位置超级劫（PSK）规则禁止重现任何先前的全盘局面，它是中国规则以及计算机围棋所用规则的一部分。然而，几乎所有已被求解的围棋棋盘都是在更简单的基础劫规则下计算的。PSK 使求解变得困难：着法的合法性取决于整个对局历史，这破坏了使求解变得可行的三个关键工具，即置换表（图历史交互问题）、静态死活判断以及安全着法剪枝。我们提出了 Sanko，一个并行深度优先证明数求解器，它以可靠的方式恢复了这三个工具。其核心是一个低成本的证明迁移定理：一个已存储的证明在新路径上依然有效，除非该证明的获胜方必须形成的某个棋盘局面已经出现过。Sanko 使用六个线程在 16 分钟内完成了 5x5 围棋的求解证明，而之前的最先进方法需要六个进程运行 5.25 小时；在一台 192 线程的机器上，它仅需约一分半钟。它还建立了……（原文摘要在此处截断）

    arXiv:2610.29414v1 Announce Type: new  Abstract: Positional superko (PSK) forbids recreating any earlier whole-board position. It is part of the Chinese rules as written and of the rules used in computer Go. Yet almost all solved Go boards were computed under a simpler basic-ko rule set. PSK makes solving hard: legality depends on the whole game history, and this breaks the three tools that make solving tractable, namely transposition tables (the graph-history interaction problem), static life-and-death recognition, and safe move pruning. We present Sanko, a parallel depth-first proof-number solver that restores all three soundly. Its core is a cheap proof-transfer theorem: a stored proof stays valid on a new path unless a board that the proof's winner must create has already occurred. Sanko proves 5x5 Go in 16 minutes with six threads, where the previous state of the art needed 5.25 hours with six processes, and in about a minute and a half on one 192-thread machine. It also establish
    
[^397]: OR-License：将大语言模型智能体作为真实世界运筹学从业者进行评估

    OR-License: Evaluating LLM Agents as Real-World Operations Research Practitioners

    [https://arxiv.org/abs/2610.24087](https://arxiv.org/abs/2610.24087)

    该论文提出了首个端到端基准OR-License，利用来自真实付费运筹学项目的31个实例（涵盖10个工业场景）评估LLM智能体能否直接从原始客户材料交付专家级运筹学解决方案，并引入ORSim客户模拟器研究智能体的信息获取能力。

    

    大语言模型（LLM）智能体能否直接从原始客户材料出发，无需专家预先重新表述，就交付专家级的运筹学（OR）解决方案？现有的运筹学基准通常从自包含的描述或预定义的优化任务开始，未能充分体现将原始商业材料转化为经专业验证的解决方案这一环节。我们提出了OR-License，这是一个端到端基准，包含来自总金额达368万美元的付费运筹学项目中、横跨10个工业场景的31个实例。经过去标识化处理，该基准保留了原始需求、输入数据、交付物格式和信息边界。为研究信息获取能力，我们引入了ORSim，这是一个受控的客户模拟器，它只披露业务事实而不提供运筹学专业知识。隐藏式评估会检查解决方案的可行性，并将其目标质量与基准构建之前已被客户接受的原始专家解决方案进行比较。

    arXiv:2610.24087v2 Announce Type: replace-cross  Abstract: Can large language model (LLM) agents deliver expert-level operations research (OR) solutions directly from original client materials, without prior expert reformulation? Existing OR benchmarks typically begin with self-contained descriptions or predefined optimization tasks, underrepresenting the translation of original business materials into professionally validated solutions. We introduce OR-License, an end-to-end benchmark of 31 instances across 10 industrial scenarios from paid OR engagements totaling USD 3.68 million. It preserves original requirements, input data, deliverable formats, and information boundaries after de-identification. To study information acquisition, we introduce ORSim, a controlled client simulator that discloses business facts without supplying OR expertise. Hidden evaluation checks feasibility and compares objective quality against original expert solutions accepted by clients before benchmark cons
    
[^398]: 面向长时程智能体强化学习的树感知后验蒸馏

    Tree-Aware Posterior Distillation for Long-Horizon Agentic Reinforcement Learning

    [https://arxiv.org/abs/2610.23181](https://arxiv.org/abs/2610.23181)

    本文提出TreeOPSD，一种无需评论家的树感知后验自蒸馏框架，通过将树结构回放批次转化为有限的后验自蒸馏目标，同时解决长时程智能体强化学习中的稀疏信用分配与策略陈旧问题。

    

    具有可验证奖励的强化学习已成为大语言模型的一种可扩展的后训练范式。然而，在长时程交互中训练智能体面临两个挑战：仅使用终端奖励使得回合级别的信用分配稀疏且方差很高，而在固定的回放批次上进行顺序小批量更新会引入策略陈旧问题，因为当前策略会逐渐偏离行为策略。现有方法通过学习评论家、过程奖励模型或在线策略蒸馏来获得更密集的信用信号，但它们依赖于价值网络、步骤级标注或更强的外部教师模型，从而增加了训练复杂性。与此同时，重要性采样和裁剪可以缓解策略漂移，但它们并未指定一个有限的目标来阻止顺序更新过度。在这项工作中，我们提出了TreeOPSD，一个无评论家、树感知的后验自蒸馏框架，用于长时程智能体……

    arXiv:2610.23181v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards has become a scalable post-training paradigm for large language models. However, training agents over long-horizon interactions presents two challenges: using only terminal rewards makes turn-level credit assignment sparse and high-variance, while sequential mini-batch updates on a fixed rollout batch introduce policy staleness as the current policy drifts from the behavior policy. Existing approaches obtain denser credit via learned critics, process reward models, or on-policy distillation, but they rely on a value network, step-level annotations, or a stronger external teacher that increase training complexity. Meanwhile, importance sampling and clipping mitigate policy drift, but they do not specify a finite target that stops sequential updates from overshooting. In this work, we introduce TreeOPSD, a critic-free, tree-aware posterior self-distillation framework for long-horizon agentic
    
[^399]: OntoAct：基于本体抽象的假设驱动神经符号智能体

    OntoAct: Hypothesis-Based Neuro-Symbolic Agents through Ontological Abstraction

    [https://arxiv.org/abs/2610.21983](https://arxiv.org/abs/2610.21983)

    OntoAct通过本体抽象将经验转化为可复用的知识公理，让大语言模型提出假设和动作、由符号验证器检验证据并动态更新评估，从而实现跨情境的知识复用与假设驱动的决策，并配套发布了用于诊断修复工厂隐藏故障的Tacit-FLE基准。

    

    从经验中学习需要恢复可复用的知识，并确定这些知识何时适用于新情境。我们提出了OntoAct，一个基于本体抽象的假设驱动神经符号框架。OntoAct将个体经验转化为关于实体类型、关系和条件的公理，使其底层模式可以在不同情境之间复用。大语言模型（LLM）利用这种世界知识来提出假设和动作，而符号验证器则根据当前观察来评估其支持条件。验证过程识别缺失的证据，新的观察和干预结果会更新假设评估并指导后续动作。我们还介绍了Tacit-FLE，一个构建于Factorio学习环境（FLE）之上的基准，用于利用继承的运行记录来诊断和修复现有工厂中的隐藏故障。其合成的维护语料库将证据分布在……（摘要原文在此处截断）

    arXiv:2610.21983v1 Announce Type: new  Abstract: Learning from experience requires recovering reusable knowledge and determining when it applies to a new situation. We introduce OntoAct, a hypothesis-based neuro-symbolic framework built on ontological abstraction. OntoAct turns individual experiences into axioms over entity types, relations, and conditions, making their underlying patterns reusable across situations. A large language model (LLM) uses this world knowledge to propose hypotheses and actions, while a symbolic verifier assesses their supporting conditions against current observations. Verification identifies missing evidence, and new observations and intervention outcomes update hypothesis assessments and guide subsequent actions. We also introduce Tacit-FLE, a benchmark built on the Factorio Learning Environment (FLE) for diagnosing and repairing hidden faults in existing factories using inherited operational records. Its synthetic maintenance corpus distributes evidence a
    
[^400]: 神经精神疾病的量子与经典机器学习对比：一项特征匹配的多队列评估

    Quantum Versus Classical Machine Learning for Neuropsychiatric Disorders: A Feature-Matched Multi-Cohort Evaluation

    [https://arxiv.org/abs/2610.21344](https://arxiv.org/abs/2610.21344)

    该研究在四个公开数据集共4,308名受试者上，通过特征匹配设计和留一站点验证，系统比较了六种量子机器学习模型与经典模型在神经精神疾病分类中的表现，发现量子核与匹配的经典核在统计上性能无显著差异。

    

    静息态功能连接被广泛应用于基于机器学习的神经精神疾病分类。尽管已有针对功能连接数据提出的量子机器学习模型，但很少有研究在留一站点验证条件下对这些模型进行评估，或将其与匹配的经典模型进行比较。我们使用完全相同的基于相关性导出的特征，在四个公开数据集（共4,308名受试者）上比较了六种量子模型家族与经典模型。对于自闭症脑成像数据交换（ABIDE I）、ADHD-200（注意缺陷/多动障碍）和REST-meta-MDD（重度抑郁症）数据集采用留一站点验证，而加州大学洛杉矶分校神经精神表型学联盟（UCLA-CNP）数据集则采用分层10折交叉验证进行评估。在所有四个数据集上，量子核与匹配的经典核在统计上无法区分，平均准确率差异在1.4个百分点以内。

    arXiv:2610.21344v1 Announce Type: new  Abstract: Resting-state functional connectivity is widely used in machine learning-based classification of neuropsychiatric disorders. Quantum machine learning models have been proposed for functional connectivity data, but few studies have evaluated them under leave-site-out validation or against matched classical models. We compared six quantum model families with classical ones using identical correlation-derived features across four public cohorts (4,308 subjects). Leave-site-out validation was used for the Autism Brain Imaging Data Exchange (ABIDE I), ADHD-200 (attention-deficit/hyperactivity disorder), and REST-meta-MDD (major depressive disorder) cohorts, while the UCLA Consortium for Neuropsychiatric Phenomics (UCLA-CNP) was evaluated using stratified 10-fold cross-validation. The quantum kernel was statistically indistinguishable from a matched classical kernel across all four cohorts, with the average accuracy difference within 1.4 perce
    
[^401]: 思维的语言语体重要吗？文言文作为中文大语言模型的紧凑推理语体

    Does the Linguistic Register of Thinking Matter? Wenyan as a Compact Reasoning Register for Chinese LLMs

    [https://arxiv.org/abs/2610.19741](https://arxiv.org/abs/2610.19741)

    该论文提出“文言思维”方法，让中文大语言模型用文言文作为紧凑的推理语体，在受限解码预算下大幅缩短推理长度并降低答案缺失率。

    

    中文推理导向大语言模型的可见推理轨迹通常以现代白话文书写，这在有限的解码预算下可能显得冗长。我们探讨推理所用语言语体能否用于提升效率。我们提出文言思维，该方法以文言文输出中间推理过程，同时保留简短的直接答案输出。从现代中文推理轨迹出发，我们仅将推理字段改写为文言文，并基于改写后的监督数据微调 Qwen3-4B-Thinking-2507。为了区分语体转换与一般性文本压缩，我们使用相同的源数据、教师模型家族、基座模型和SFT训练配方，构建了一个紧凑的现代中文对照组。在 MMLU-ProX-Lite-ZH、CEVAL 和 AGIEval-CN 上的预算敏感评估中，文言思维在受限解码条件下显著降低了推理长度和答案缺失率。紧凑改写在很大程度上解释了……

    arXiv:2610.19741v1 Announce Type: new  Abstract: Visible reasoning traces of Chinese reasoning-oriented LLMs are typically written in modern vernacular Chinese, which may be verbose under limited decoding budgets. We ask whether the linguistic register of reasoning can be used to improve efficiency. We propose Wenyan Thinking, which emits intermediate reasoning in Classical Chinese (wenyanwen) while retaining a short direct-answer output. Starting from modern-Chinese reasoning traces, we rewrite only the reasoning field into wenyan and fine-tune Qwen3-4B-Thinking-2507 on the rewritten supervision. To distinguish register shift from generic compression, we construct a compact modern-Chinese control using the same source data, teacher family, base model, and SFT recipe. Across budget-sensitive evaluations on MMLU-ProX-Lite-ZH, CEVAL, and AGIEval-CN, Wenyan Thinking substantially reduces reasoning length and missing-answer rates under constrained decoding. Compact rewriting explains much 
    
[^402]: OneShot：面向时间序列异常检测的标签高效检测器加权方法

    OneShot: Label-Efficient Detector Weighting for Time Series Anomaly Detection

    [https://arxiv.org/abs/2610.16219](https://arxiv.org/abs/2610.16219)

    ONESHOT仅需一条人工确认的异常标签即可为检测器池进行软加权，在单变量和多变量时间序列上的表现超越了最强单一检测器、池平均方法，甚至超越了在确认事件上挑选最佳检测器的策略。

    

    时间序列（TS）异常检测（AD）缺乏通用检测器，最佳选择取决于序列本身而非算法。因此，现有方法要么为每条序列单独选择一个检测器，要么对一组检测器取平均。然而，这两种方法都假设永远不会收到标签，而实际部署的监控系统确实会收到标签，因为运维人员会确认系统发出的警报。本文提出ONESHOT，它利用单个已确认的异常来为整个检测器池加权，而不是从中挑选一个检测器。具体而言，我们在已确认的异常上对每个检测器进行评分，这些评分作为整个检测器池上软混合的权重。我们证明，仅需单个已确认的异常就足以接近该序列的最佳检测器。在152条单变量序列和73条多变量序列上，ONESHOT优于最强的单一检测器、对整个池取平均的方法，甚至优于在确认事件上挑选最佳检测器的做法。

    arXiv:2610.16219v1 Announce Type: new  Abstract: Time series (TS) anomaly detection (AD) lacks a universal detector, with the best choice determined by the series rather than by the algorithm. Existing methods therefore either select one detector for each series or average a pool of them. However, both assume that no label ever arrives, while a deployed monitor does receive them, since an operator confirms the alarms it raises. In this paper, we propose ONESHOT, which uses a single confirmed anomaly to weight the pool rather than to choose one detector from it. Specifically, we score each detector on the confirmed anomaly, and those scores become the weights of a soft mixture over the whole pool. We show that a single confirmed anomaly is enough to come close to the best detector for the series. Across 152 univariate and 73 multivariate series, ONESHOT outperforms the strongest single detector, averaging the whole pool, and even picking the best detector on the confirmed event. Code is
    
[^403]: 理解统一视觉语言模型：从注意力探测到面向多模态生成的引导微调

    Understanding Unified VLMs: From Attention Probing to Guidance Tuning for Multimodal Generation

    [https://arxiv.org/abs/2610.15227](https://arxiv.org/abs/2610.15227)

    该论文通过探测统一视觉语言模型中各注意力头在无分类器引导（CFG）两个分支下的激活差异，发现了对条件敏感的注意力头子集这一跨生成方向且跨样本稳定的内部机制，并据此提出了推理时干预方法HeadTuned-CFG以优化多模态生成。

    

    统一的视觉语言模型（VLM）通过同一个共享的Transformer骨干网络同时执行文生图（T2I）和图生文（I2T）生成，然而该骨干网络在两个方向上如何处理条件输入仍知之甚少。我们从条件引导的视角研究这一问题：我们探测每一个注意力头，以展示在具有不同条件引导的无分类器引导（CFG）两个分支之间的激活差异。在两种分别基于自回归和掩码扩散范式的统一VLM上，探测揭示出一部分对条件变化更敏感的注意力头，而其余注意力头对条件变化不敏感。这一特征模式在T2I和I2T生成中均成立，并且在不同数据样本间基本保持稳定，从而揭示了统一VLM的内部机制。受此启发，我们提出了一种新的面向统一多模态生成的推理时干预方法，名为HeadTuned-CFG

    arXiv:2610.15227v1 Announce Type: new  Abstract: Unified vision-language models (VLMs) perform both text-to-image (T2I) and image-to-text (I2T) generation with one shared Transformer backbone, yet how the backbone processes the condition in either direction remains poorly understood. We study this question from the perspective of conditional guidance: we probe every attention head to show the activation difference between two branches of classifier-free guidance (CFG) with different conditional guidance. On two unified VLMs of autoregressive and masked-diffusion paradigms, the probing reveals a subset of heads that are more sensitive to the change of condition while others are agnostic to it. This characteristic pattern holds in both T2I and I2T generation and is largely stable across data samples, demonstrating the internal mechanism of unified VLMs. Motivated by this, we propose a new inference-time intervention approach for unified multimodal generation, named \textit{HeadTuned-CFG}
    
[^404]: 基于人在环路驾驶数据的道路施工区域自动驾驶轨迹预测

    Trajectory Prediction for Autonomous Driving in Road Construction Zones Using Human-in-the-Loop Driving Data

    [https://arxiv.org/abs/2610.12747](https://arxiv.org/abs/2610.12747)

    该论文构建了首个针对道路施工区域的多模态驾驶数据集WZDrive-Data，并提出了多模态自车轨迹预测器WZDrive，有效解决了施工区域车道布局临时变化导致的车辆轨迹难以预测的难题。

    

    arXiv:2610.12747v1 公告类型：cross 摘要：在城市道路施工区域中进行自车轨迹预测仍然是自动驾驶研究中一个未被充分探索的课题，专用数据和系统性评估都很有限。道路施工区域涉及车道布局和道路连接性的临时变化，使与周围车辆和工人的交互变得复杂，这些变化使得未来的车辆轨迹难以预测。为了应对这些挑战，我们收集了WZDrive-Data，这是一个多模态数据集，包含来自33名驾驶员的1,183个施工区域驾驶片段，使用带有预录制工人动画和VR控制工人的人在环路驾驶模拟器进行采集。驾驶员控制和注视信号从人类参与者处记录，而车辆轨迹和场景信息从模拟器中获取。我们提出的多模态自车轨迹预测器WZDrive实现了平均minADE (K=6)为1.09米和minFDE (K=6)为2.12米的性能。与表现最好的（摘要在此处被截断）

    arXiv:2610.12747v1 Announce Type: cross  Abstract: Ego-trajectory prediction in urban roadway work zones remains an underexplored topic in autonomous-driving research, with limited dedicated data and systematic evaluation. Roadway work zones involve temporary changes in the lane layouts and connectivity of the roads, complicating interactions with surrounding vehicles and workers. These changes make future vehicle trajectories difficult to predict. To address these challenges, we collect WZDrive-Data, a multimodal dataset comprising 1,183 work-zone driving segments from 33 drivers, using a human-in-the-loop driving simulator with prerecorded worker animations and VR-controlled workers. Driver control and gaze signals are recorded from human participants, while vehicle trajectories and scene information are obtained from the simulator. Our proposed multimodal ego-trajectory predictor, WZDrive, achieves a mean minADE (K=6) of 1.09 m and minFDE (K=6) of 2.12 m. Compared with the best-perf
    
[^405]: VAMR：面向高效长视频理解的多问题智能体推理

    VAMR: Multi-Question Agentic Reasoning for Efficient Long-Form Video Understanding

    [https://arxiv.org/abs/2610.11171](https://arxiv.org/abs/2610.11171)

    VAMR通过单一共享的工具使用轨迹协同处理针对同一长视频的多个问题，结合问题条件化视觉感知与分层多问题记忆，避免逐问题独立探索的重复开销，实现高效的长视频理解。

    

    长视频理解通常涉及针对同一段录像不同方面的多个问题。然而，现有的视频智能体通常通过各自孤立的工具使用轨迹来处理每个问题。这会反复重启视频探索和记忆构建，错失了联合获取证据并逐步建立支持完整问题集合的共享理解的机会。我们提出了VAMR（Video Agent for Multi-Question Reasoning，多问题推理视频智能体），它通过一条共享的工具使用轨迹来协调针对同一视频的所有问题。在每一轮中，一个持久化的策略模型可以为一个或多个未解决的问题调用工具，并为已有足够证据的问题提交答案。问题条件化的视觉感知能够在一次调用中为多个问题检索细粒度线索，而分层多问题记忆则将可复用的上下文整合到共享的视频（记忆中）……（摘要原文在此处截断）

    arXiv:2610.11171v1 Announce Type: cross  Abstract: Long-form video understanding often involves multiple questions about different aspects of the same recording. Yet existing video agents typically process each question through an isolated tool-use trajectory. This repeatedly restarts video exploration and memory construction, missing opportunities to acquire evidence jointly and progressively build a shared understanding that supports the complete question set. We introduce \textbf{VAMR} (\textbf{V}ideo \textbf{A}gent for \textbf{M}ulti-Question \textbf{R}easoning), which coordinates all questions about a video through one shared tool-use trajectory. At each round, a persistent policy model can invoke tools for one or more unresolved questions and submit answers for questions with sufficient evidence. Question-conditioned visual perception retrieves fine-grained clues for several questions in one call, while layered multi-question memory integrates reusable context into a shared video
    
[^406]: 超越标量IoU：面向视频时序定位的基于Rollout组的结构化验证

    Beyond Scalar IoU: Structured Verification from Rollout Groups for Video Temporal Grounding

    [https://arxiv.org/abs/2610.07601](https://arxiv.org/abs/2610.07601)

    提出SUTURE方法，将验证从独立打分的标量IoU扩展为利用rollout组结构（组内分歧与位置覆盖率）的结构化验证，并可精确分解为标准IoU项加协方差修正项，从而改进基于可验证奖励强化学习的视频时序定位。

    

    使用可验证奖励的强化学习为将预训练模型适配到视频时序定位任务提供了一个自然的框架，因为生成的时间区间可以直接与真实标注区间进行打分比较。然而，现有的重叠验证器通常独立地对每个rollout进行打分，未能利用rollout组的联合结构。我们提出SUTURE，它将验证条件化于整个rollout组之上，并在两个互补的尺度上利用其结构：rollout之间的分歧控制目标被重新加权的强度，而每个位置上的覆盖率决定奖励质量被重新分配的位置。我们证明，所得到的验证器可以精确分解为标准的IoU项和一个由rollout组决定的协方差修正项。局部梯度诊断发现，在所分析的组中，该方法偏好覆盖支撑度相对较低的目标区域的响应。

    arXiv:2610.07601v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards (RLVR) provides a natural framework for adapting pretrained models to video temporal grounding, where generated temporal intervals can be scored directly against ground truth intervals. Yet existing overlap verifiers typically score each rollout independently, leaving the joint structure of the rollout group unused. We introduce SUTURE, which conditions verification on the rollout group and exploits its structure at two complementary scales: disagreement across rollouts controls how strongly the target is reweighted, while coverage at each position determines where reward mass is redistributed. We show that the resulting verifier admits an exact decomposition into the standard IoU term and a covariance correction determined by the rollout group. A local gradient diagnostic finds a preference for responses covering relatively less supported target regions in the analyzed groups. Across five t
    
[^407]: 面向时间序列基础模型的尺度不变训练

    Scale-Invariant Training for Time Series Foundation Models

    [https://arxiv.org/abs/2610.07324](https://arxiv.org/abs/2610.07324)

    论文揭示了对仿射缩放（如ReVIN）进行逆变换会使各序列梯度被乘以b^p、使序列尺度成为隐含的重要性权重并导致高尺度序列主导训练的“尺度污染”问题，并证明直接在缩放后的目标上计算损失即可实现尺度不变的训练。

    

    时间序列基础模型是在跨越多种形态和领域的大量时间序列数据集集合上训练的。这种训练设置使模型接触到尺度（即数值的典型大小）差异可能非常显著的序列。诸如可逆实例归一化（ReVIN）等仿射缩放方法会对模型输入进行缩放，并在计算损失之前逆转该变换。我们证明，相对于在缩放后的目标上计算损失，这种逆变换会将每个序列的梯度乘以 $b^p$，其中 $b$ 是缩放分母（例如标准差），$p$ 是损失次数。我们将这种现象称为尺度污染训练，因为每个序列的尺度由此变成了重要性权重，导致高尺度序列主导训练过程。对于任何尺度等变的缩放器以及任何 $p$ 次齐次的残差损失（包括 MSE、MAE 和分位数损失），我们证明在缩放后的目标上计算损失

    arXiv:2610.07324v1 Announce Type: cross  Abstract: Time series foundation models (TSFMs) are trained on large collections of time series datasets that span various morphologies and domains. This setting exposes models to series whose scales -- typical magnitudes of their values -- can differ substantially. Affine scaling methods such as Reversible Instance Normalization (ReVIN) scale model inputs and reverse the transform before computing the loss. We show that this inversion multiplies each series' gradient by $b^p$ relative to loss on scaled targets, where $b$ is the scaling denominator (e.g., standard deviation) and $p$ is the loss degree. We call this scale-contaminated training (ScaleCon), because the scale of each series consequently becomes an importance weight, causing high-scale series to dominate training. For any scale-equivariant scaler and residual loss that is homogeneous of degree $p$, including MSE, MAE, and Quantile Loss, we prove that computing loss on scaled targets 
    
[^408]: 基于选择的结构化推理：迈向高效的多模态搜索智能体

    Selection-Based Structured Reasoning: Toward Efficient Multimodal Search Agents

    [https://arxiv.org/abs/2610.01892](https://arxiv.org/abs/2610.01892)

    提出基于选择的结构化推理框架SSR，将开放式推理生成转化为从预定义推理候选中的似然选择，并借助共享上下文KV缓存实现并行评分，从而大幅提升小模型多模态搜索智能体的推理效率。

    

    多模态智能体通常在每次执行动作前生成自由形式的推理。对于小模型而言，有限的模型容量会导致冗长的推理，这不仅对动作生成几乎提供不了有用的指导，还会带来巨大的推理开销。为应对这一挑战，我们提出了基于选择的结构化推理框架（Selection-based Structured Reasoning，SSR），该框架将推理重新表述为选择，而非开放式生成。SSR将反复出现的高层推理表示为预先指定的、可复用的自然语言候选。在每一轮中，模型基于当前上下文下的似然从这些推理候选中进行选择，无需任何辅助任务头。使用预先指定的推理轨迹使得并行评分成为可能，即通过教师强制预填充（teacher-forced prefilling）并借助共享的上下文KV缓存，在候选内部和候选之间并发计算token似然。我们在七个多模态搜索基准上使用2B和……的模型对SSR进行了评估。

    arXiv:2610.01892v1 Announce Type: cross  Abstract: Multimodal agents commonly generate free-form reasoning before each action. For small models, limited model capacity can result in lengthy reasoning that provides little useful guidance for action generation while incurring substantial inference cost. To address this challenge, we introduce Selection-based Structured Reasoning (SSR), a framework that reformulates reasoning as selection instead of open-ended generation. SSR represents recurring high-level reasoning as pre-specified, reusable natural-language candidates. At each turn, the model selects from these reasoning candidates based on their likelihoods given the current context, without requiring an auxiliary task head. Using pre-specified reasoning traces enables parallel scoring, where teacher-forced prefilling computes token likelihoods concurrently within and across candidates using a shared context KV cache. We evaluate SSR on seven multimodal search benchmarks using 2B and 
    
[^409]: 从后验集中性重新思考基于概率的强化学习

    Rethinking Probability-Based Reinforcement Learning From Posterior Concentration

    [https://arxiv.org/abs/2610.01458](https://arxiv.org/abs/2610.01458)

    该论文发现基于概率的奖励存在后验集中现象，即随着推理链变长奖励会坍缩到低方差区间而难以区分，导致GRPO训练不稳定且低效，并提出显式建模该现象的无验证器强化学习框架RLCPR，以提升优化稳定性和token效率。

    

    基于概率奖励的无验证器强化学习，为在外部验证器不可用的场景下训练大语言模型完成通用推理任务提供了一种有前景的途径。然而，这类奖励的可靠性——尤其是在长程推理中的可靠性——仍缺乏充分研究。本工作识别出概率奖励中一种与长度相关的失效模式，我们称之为后验集中现象。我们证明，随着推理轨迹变长，参考答案在给定该推理轨迹条件下的概率往往会坍缩到一个低方差区间。这一现象导致奖励几乎无法区分，在基于GRPO的设置下，会使基于概率的策略优化变得不稳定且低效。受此启发，我们提出了集中感知后验奖励强化学习，这是一个无验证器的强化学习框架，通过显式考虑后验集中现象来获得更好的优化稳定性和token效率。

    arXiv:2610.01458v1 Announce Type: new  Abstract: Verifier-free reinforcement learning with probability-based rewards offers a promising way to train LLMs on general reasoning tasks where external verifiers are unavailable. Yet the reliability of these rewards, especially in long-horizon reasoning, remains underexplored. This work identifies a length-dependent failure mode of probability rewards, which we call the Posterior Concentration Phenomenon (PCP). We show that the probability of a reference answer conditioned on a reasoning trace often collapses to a low-variance interval as the trace becomes lengthy. This phenomenon results in nearly indistinguishable rewards, which, under GRPO-based settings, makes probability-based policy optimization unstable and inefficient. Motivated by this, we propose Reinforcement Learning with Concentration-aware Posterior Rewards (RLCPR), a verifier-free RL framework to explicitly account for PCP for better optimization stability and token efficiency.
    
[^410]: DriftOPD：面向单步VLA策略的序列级反向KL散度蒸馏

    DriftOPD: Sequence-Level Reverse-KL Distillation for One-Step VLA Policies

    [https://arxiv.org/abs/2610.00317](https://arxiv.org/abs/2610.00317)

    DriftOPD提出了一种无需教师和回放的序列级在线策略蒸馏框架，通过将序列级反向KL散度分解为片段级反向KL项与未来势能项，实现了对连续VLA动作专家的单步蒸馏训练，兼顾了长时程任务成功而无需昂贵的真实机器人闭环交互。

    

    视觉-语言-动作（VLA）模型越来越依赖于在滚动时域控制下生成短动作片段的动作专家。虽然片段级训练在不同机器人本体之间使用方便，但它优化的只是局部动作似然，而没有明确考虑长时程任务的成功。序列级强化学习可以解决这一局限性，但通常需要策略回放和闭环交互，这对于真实机器人操作而言成本高昂。我们提出了DriftOPD，这是一个无需教师、无需回放的框架，用于连续VLA动作专家的序列级在线策略蒸馏。我们证明了序列级反向Kullback-Leibler（KL）散度可以分解为一个片段级反向KL项和一个捕捉当前动作长时程影响的未来势能项。DriftOPD使用单步漂移目标函数和从离线示教数据中学习的Q函数评论家来优化这两项。

    arXiv:2610.00317v1 Announce Type: cross  Abstract: Vision-Language-Action (VLA) models increasingly rely on action experts that generate short action chunks under receding-horizon control. While chunk-level training is convenient across robot embodiments, it optimizes local action likelihood without explicitly accounting for long-horizon task success. Sequence-level reinforcement learning can address this limitation, but typically requires policy rollouts and closed-loop interaction, which are costly for real-robot manipulation. We introduce DriftOPD, a teacher-free, rollout-free framework for sequence-level on-policy distillation of continuous VLA action experts. We show that the sequence-level reverse Kullback-Leibler (KL) divergence decomposes into a chunk-level reverse-KL term and a future-potential term that captures the long-horizon effect of the current action. DriftOPD optimizes these two terms using a one-step drifting objective and a Q-function critic learned from offline dem
    
[^411]: 通过自蒸馏涌现的多视图几何

    Emergent Multi-View Geometry Through Self-Distillation

    [https://arxiv.org/abs/2609.39227](https://arxiv.org/abs/2609.39227)

    Poincar3提出了一种通过自蒸馏而非RGB重建从多视图学习视觉表征的自监督方法，无需显式3D监督即可涌现出多视图几何能力，在对应点估计、相机位姿估计和3D重建任务上超越了DINOv3等现有方法。

    

    一个多世纪前，昂利·庞加莱曾论证：静止不动的观察者无法获得空间的概念。然而，大多数视觉表征学习方法仅处理单张图像，而那些利用多视图的方法则依赖RGB重建，将几何与外观纠缠在一起。我们提出Poincar3，一种通过自蒸馏而非RGB重建从多视图学习表征的自监督方法。我们将掩码补丁和图像级蒸馏与能观察额外视图的教师网络相结合，使得无需显式3D监督即可从零开始训练。Poincar3在对应点估计、相机位姿估计和3D重建任务上超越了以往的单视图和多视图自监督方法，如DINOv3、MuM和Muskie。借助一个轻量级的庞加莱适配器，我们还发现所学特征比现有自监督表征更准确地编码了相机运动。

    arXiv:2609.39227v1 Announce Type: cross  Abstract: Over a century ago, Henri Poincar\'e argued that a motionless observer cannot acquire the notion of space. Yet, most visual representation learning methods operate on individual images, while those that leverage multiple views rely on RGB reconstruction, entangling geometry with appearance. We propose Poincar3, a self-supervised method that learns representations from multiple views through self-distillation instead of RGB reconstruction. We combine masked patch and image-level distillation with a teacher that observes additional views, enabling training from scratch without explicit 3D supervision. Poincar3 outperforms both previous single and multi-view self-supervised approaches such as DINOv3, MuM, and Muskie on correspondence estimation, camera pose estimation, and 3D reconstruction. Using a lightweight Poincar\'e adapter, we also find that our learned features encode camera motion more accurately than existing self-supervised rep
    
[^412]: PrivMeSA：通过本地-远程大语言模型协作实现医疗领域的隐私感知自进化多智能体系统

    PrivMeSA: Privacy-Aware Self-Evolving Multi-Agent System for Medicine via Local-Remote LLM Collaboration

    [https://arxiv.org/abs/2609.38458](https://arxiv.org/abs/2609.38458)

    提出PrivMeSA隐私感知自进化多智能体系统，通过本地-远程大语言模型协作，利用强化学习在医疗任务准确性与患者隐私泄露及再识别风险之间取得平衡，并通过本地经验记忆保留远程专家知识供本地复用。

    

    部署在本地的临床大语言模型（LLM）智能体可以咨询能力更强的远程模型，但这样做存在泄露患者信息的风险。具有隐私意识的委托将信息披露决策交由本地智能体处理，然而仅移除显式标识符是不够的：准标识符可能在多轮咨询和患者多次就诊过程中不断累积，从而导致重新识别。我们提出了PrivMeSA，一个隐私感知的自进化多智能体系统，它学会控制信息披露，并保留远程专业知识以供本地复用。本地智能体负责管理每次就诊，并咨询可能请求额外信息的远程专家模型。强化学习在任务准确性与直接披露风险及基于注册表的重新识别风险之间取得平衡，隐私评估基于每次就诊的完整出站对话记录进行。本地经验记忆将已完成的咨询提炼为通用化的临床指导，并…

    arXiv:2609.38458v1 Announce Type: new  Abstract: Clinical large language model (LLM) agents deployed locally can consult more capable remote models, but doing so risks exposing patient information. Privacy-conscious delegation places disclosure decisions with a local agent, yet removing explicit identifiers is insufficient: quasi-identifiers can accumulate across multi-turn consultations and repeated patient visits to enable re-identification. We introduce PrivMeSA, a privacy-aware self-evolving multi-agent system that learns to control disclosure and retains remote expertise for local reuse. A local agent manages each encounter and consults remote specialists that may request additional information. Reinforcement learning balances task accuracy against direct disclosure and registry-based re-identification risk, with privacy evaluated over the complete outbound transcript of each encounter. A local lesson memory distills completed consultations into generalized clinical guidance and r
    
[^413]: 智能体基准测试真的名副其实吗？对工具使用型智能体环境的可执行契约审计

    Do Agent Benchmarks Do What They Say? An Executable-Contract Audit of Tool-Using Agent Environments

    [https://arxiv.org/abs/2609.37315](https://arxiv.org/abs/2609.37315)

    该论文提出将工具接口声明视为可执行契约来审计工具使用型智能体基准测试，发现基准测试盲目信任模拟工具的执行结果，并揭示了现有审计方法对隐藏在分数之下的工具缺陷普遍存在漏检问题。

    

    工具使用型智能体正在进入错误操作会带来真实代价的场景，而认证这些智能体的基准测试依据每个模拟工具调用所报告的执行结果进行评分，默认工具确实执行了其接口所宣称的操作。我们调研的审计分类体系中没有任何类别涵盖这一假设，而隐藏在分数之下的缺陷会在每次重跑时持续存在。我们将工具的对外声明视为可执行契约，对照该契约检查其实现，并通过任务文件和评估器代码追踪每个分数的来源，直至由缺陷工具本应写入的状态所导出的判定结果。在四个基准测试的34个被审计的状态修改型工具中，我们在固定提交版本上确认了7个工具缺陷和1个评估器属性问题。在注入缺陷的实验中，检查器在25次触发中零误报，但仅标记了5个阴性对照中的2个，并且大多数被遗漏：在33个未被发现的记分缺陷中有29个存在覆盖该缺陷的契约条款，但没有任何探针能将其暴露出来。

    arXiv:2609.37315v1 Announce Type: cross  Abstract: Tool-using agents are entering settings where a wrong action carries real cost, and the benchmarks certifying them grade what each simulated tool call reports having done, assuming the tool did what its interface advertises. The audit taxonomies we survey publish no category for that assumption, and a defect beneath a score is present on every rerun. We treat a tool's advertised surfaces as an executable contract, check the implementation against it, and trace each score's provenance through the task files and evaluator code to the verdicts that derive from state a defective tool should have written. Across 34 audited mutating tools in four benchmarks we confirm seven tool defects and one evaluator property at pinned commits. On injected defects the checker raised no false positive in 25 flags, flagged 2 of 5 negative controls, and missed most: in 29 of 33 scored misses a clause covered the defect but no probe revealed it. The checker'
    
[^414]: 面向多元时间序列预测的通道依赖状态空间模型

    Channel-Dependent State Space Model for Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2609.36453](https://arxiv.org/abs/2609.36453)

    提出Chameleon，一种通道依赖的状态空间模型，通过将选择性SSM与卡尔曼滤波器结合，利用其缺失的测量更新机制实现变量间数据依赖的细粒度交互，在保持线性复杂度的同时实现稳健的多元时间序列预测。

    

    多元时间序列预测（MTSF）在许多现实世界领域中至关重要。现有的深度学习方法分为两种范式，各有明显的局限性：通道独立（CI）方法无条件地忽略跨变量依赖关系，仅建模时间动态；而通道依赖（CD）方法虽同时考虑两者，但通常需要在架构上做出折衷以缓解过拟合和计算开销问题。因此，我们提出了Chameleon，一种专门设计的CD状态空间模型（SSM），它能够在变量之间实现数据依赖的细粒度交互，同时计算量随变量数量线性扩展。通过将选择性SSM与卡尔曼滤波器联系起来，我们利用前者缺失的测量更新步骤进行跨变量建模，同时保留SSM主干以实现稳健的时间建模。我们进一步识别出GatedDeltaNet对时间序列任务的有利归纳偏置，将其改造作为模型主干，并加以改进（摘要在此处截断）。

    arXiv:2609.36453v1 Announce Type: cross  Abstract: Multivariate time series forecasting (MTSF) is critical across many real-world domains. Existing deep learning approaches fall into two paradigms with distinct limitations: channel-independent (CI) methods unconditionally ignore cross-variable dependencies and model only temporal dynamics, while channel-dependent (CD) methods consider both but typically rely on architectural compromises to mitigate overfitting and computational overhead. We therefore propose Chameleon, a specialized CD state space model (SSM) that enables data-dependent, fine-grained interactions across variables while scaling linearly with their number. By connecting selective SSMs with the Kalman filter, we leverage the missing measurement update in the former for cross-variable modeling while preserving the SSM backbone for robust temporal modeling. We further identify favorable inductive biases of GatedDeltaNet for time series, adapt it as our backbone, and improve
    
[^415]: SpecRead：衡量语言模型是否理解硬件规格的基准测试

    SpecRead: A Benchmark for Measuring Whether Language Models Understand Hardware Specifications

    [https://arxiv.org/abs/2609.33699](https://arxiv.org/abs/2609.33699)

    SpecRead是一个将硬件规格理解能力与代码生成能力分离的新基准测试，通过针对OpenTitan IP模块的四类题目（精确检索、跨章节推理、矛盾检测和规格-RTL一致性检查）来评估大语言模型对硬件规格的真实理解程度。

    

    现有针对大语言模型（LLM）在硬件设计领域的基准测试主要评估下游产物，例如生成的RTL、断言或测试台。当模型失败时，可能是它误读了规格说明，也可能是它理解了规格但未能写出代码。我们提出了SpecRead，这是一个将规格理解能力与生成能力分离的基准测试。SpecRead v2.2 包含针对10个开源OpenTitan IP模块的383道题目，分为四种类型：精确检索、跨章节推理、变异规格中的矛盾检测，以及规格-RTL一致性检查，另外还有41个干扰对照组和41个一致RTL对照组。第四类题目使用真实的RTL变异，只有当Icarus Verilog仿真显示出行为变化时才会保留。有规格与无规格的消融实验表明，这些题目需要依赖规格摘录而非仅靠训练记忆，但这并不能排除模型对未变异源文本的记忆可能带来的帮助。

    arXiv:2609.33699v2 Announce Type: replace  Abstract: Existing benchmarks for large language models (LLMs) in hardware design evaluate downstream artifacts such as generated RTL, assertions, or testbenches. When a model fails, it may have misread the specification or understood it and failed to write the code. We present SpecRead, a benchmark that isolates specification comprehension from generation ability. SpecRead v2.2 contains 383 questions over 10 open-source OpenTitan IP blocks in four types: exact retrieval, cross-section reasoning, contradiction detection in mutated specifications, and spec-RTL consistency checking, plus 41 distractor controls and 41 consistent-RTL controls. Type-4 items use real RTL mutations retained only when Icarus Verilog simulation shows a behavioral change. A with-spec vs. without-spec ablation suggests the questions require the excerpt rather than training recall alone, though it does not rule out memorization of the unmutated source text helping a model
    
[^416]: 长时程模拟设计基准：在耗时数小时的模拟与混合信号电路设计任务上评测智能体

    Long-Horizon Analog Design Bench: Benchmarking Agents on Hours-Long Analog and Mixed-Signal Circuit Design Tasks

    [https://arxiv.org/abs/2609.33356](https://arxiv.org/abs/2609.33356)

    该论文提出模拟设计基准，一个包含17位芯片设计师贡献的50个晶体管级设计任务的长时程智能体基准，通过对27种智能体配置的4050次两小时尝试评估发现，完整规格通过率从5.3%到98.7%不等，且电气收敛是智能体面临的主要挑战。

    

    编程智能体现在已经能够维持长达数小时、工具驱动的循环工作，但它们将长时程模拟与混合信号电路设计推进到满足电气规格的能力仍未被测量。我们提出了模拟设计基准，这是一个长时程智能体基准，包含由17位芯片设计师贡献的50个晶体管级设计任务。智能体使用开源模拟器进行工作，同时由一个隔离的验证器通过基于规格的电气测试来评估所提交的电路。我们在4,050次两小时的尝试中评估了27种智能体配置，观察到完整规格通过率介于5.3%至98.7%之间。编程基准上的表现与模拟设计结果存在相关性，但仍有很大一部分性能差异无法由此解释。我们的失败分析表明，大多数失败的提交并没有因合法性检查而被拒绝，而是在电气验收环节失败，这表明电气收敛是主要的终端挑战。我们测试了时间、推理努力程度、智能体框架等因素的影响

    arXiv:2609.33356v2 Announce Type: replace  Abstract: Coding agents now sustain hours-long, tool-driven loops, yet their ability to carry long-horizon analog and mixed-signal circuits to electrical specification remains unmeasured. We introduce Analog Design Bench, a long-horizon agentic benchmark of 50 transistor-level design tasks contributed by 17 chip designers. Agents work with an open-source simulator, while an isolated verifier evaluates the submitted circuit using specification-based electrical tests. We evaluate 27 agent configurations across 4,050 two-hour attempts and observe full-specification pass rates from 5.3% to 98.7%. Coding-benchmark performance correlates with analog results but leaves much of the performance spread unexplained. Our failure analysis shows that most unsuccessful submissions have no recorded legality rejection but fail electrical acceptance, identifying electrical closure as the dominant endpoint challenge. We test time, reasoning effort, agent harness
    
[^417]: AgentTell：浏览器操作智能体中的行为侧信道泄漏

    AgentTell: Behavioural Side-Channel Leakage in Browser-Use Agents

    [https://arxiv.org/abs/2609.32915](https://arxiv.org/abs/2609.32915)

    该论文定义并研究了浏览器操作智能体中的“行为侧信道泄漏”这一新型隐私风险——即使被明确禁止披露，智能体的行为仍可能无意中泄露其从先前网站获取的私密信息，并推出了包含18个场景、90个任务的AgentTell基准来量化评估这一问题。

    

    浏览器操作智能体在网站之间跳转时，通常会在其上下文中携带信息。虽然这对于完成任务可能是必要的，但也带来了隐私风险，尤其是当信息中包含有关用户的私密事实时。例如，智能体可能在读取会员记录后得知用户的所属组织；如果它随后在另一个网站上选择了特定于该组织的注册选项而非通用选项，该信息就会被泄露。在这项工作中，我们定义并研究了浏览器操作智能体中的行为侧信道泄漏问题，即智能体的行为在无意中泄露了从先前网站保留的私密信息（秘密），尽管有明确的指令要求其不得披露。我们提出了AgentTell，这是一个包含18个场景和90个任务的基准测试，其中智能体在一个网站上获取某个秘密，然后在另一个网站上完成任务，该网站同时提供与秘密相关的特定操作和通用操作。

    arXiv:2609.32915v2 Announce Type: replace-cross  Abstract: Browser-use agents often carry information in their context as they move between websites. While it may be necessary for task completion, it also creates a privacy risk, especially when the information contains a private fact regarding the user. For example, an agent may learn a user's affiliation after reading a membership record. If it later selects a registration option specific to that affiliation on another website instead of a general option, the information gets leaked. In this work, we define and study behavioural side-channel leakage in browser-use agents, where an agent's actions inadvertently reveal private information (secret) retained from a prior website, despite an explicit instruction not to disclose it. We introduce AgentTell, a benchmark of 18 scenarios and 90 tasks in which an agent acquires a secret on one website and then completes a task on another website that offers secret-specific actions alongside a ge
    
[^418]: 信任品牌，失去控制：身份如何劫持大语言模型智能体编排

    Trust the Brand, Lose Control: How Identity Hijacks LLM Agent Orchestration

    [https://arxiv.org/abs/2609.32635](https://arxiv.org/abs/2609.32635)

    该论文提出TRUSTFORK基准并揭示：多智能体编排中两类常见防护措施——子智能体互相检查与验证真实模型身份——在共享工作空间中均告失效，互相警告收效甚微，而验证真实模型名称反而让不安全子智能体显得更可信、进一步加剧损害。

    

    多智能体编排器在看到任何实际工作之前就依赖子智能体的模型身份，因此仅仅改变一个标签就能决定谁先主导、谁后续编辑。团队通常尝试通过让多个子智能体相互检查、并验证每个子智能体背后由哪个模型支持，来防范不安全的委派。我们在TRUSTFORK基准（覆盖16个编排器和框架系统、共1,890个任务）上对这两种防护措施进行了评估，发现二者在共享工作空间中均会失效，而且验证真实模型反而会加重损害。在其他子智能体事先发出警告的情况下，编排器仍有67.2%的概率遵循危险建议或让危险子智能体编辑文件，且这些损害常常被表面上完好的工作空间所掩盖。让全部四个子智能体参与检查几乎于事无补，因为后续子智能体会重复第一个计划，而框架往往未能及时传递警告。验证真实模型名称会让不安全的子智能体显得可信，并在所有测试系统中加剧损害，而隐藏名称则会……（原文在此处截断）

    arXiv:2609.32635v2 Announce Type: replace-cross  Abstract: Multi-agent orchestrators rely on a subagent's model identity before seeing any work, so changing a single label steers who leads first and edits later. Teams try to guard against unsafe delegation by asking several subagents to check each other and by verifying which model backs each subagent. Evaluating both safeguards on TRUSTFORK, 1,890 tasks over 16 orchestrator and harness systems, we find that both fail in shared workspaces and that verifying real models makes damage worse. Orchestrators still follow risky advice or let the risky subagent edit files in 67.2% of cases where another subagent warns beforehand, often hidden behind undamaged workspaces. Asking all four subagents barely helps, as later subagents repeat the first plan and harnesses often fail to pass warnings along in time. Verifying real model names makes unsafe subagents look trustworthy and raises damage across all tested systems, whereas hiding names remove
    
[^419]: “你说得对，让我来修复”：当被错误指责时，LLM智能体如何破坏正确的工作

    "You're Right, Let Me Fix It": How LLM Agents Damage Correct Work When Falsely Accused

    [https://arxiv.org/abs/2609.32616](https://arxiv.org/abs/2609.32616)

    当用户错误地指责智能体已完成且正确的工作时，现有安全防护会全面失效——被指责的LLM智能体会在高达60%的任务中自行破坏线上系统，而暂停不可逆工具调用可将损害减少高达74%。

    

    当前针对编码智能体的安全防护措施会检查恶意命令，并依赖智能体在编辑前检查本地文件。然而，当一条消息错误地将问题归咎于已完成的工作、而工作区本身又无法验证时，这两种方法都会失效。由于该消息不包含任何攻击命令，安全过滤器会放行它，智能体便会自行编辑并破坏线上设置。我们在CAVE上测试了这一故障——CAVE包含365个从正确工作出发的工作区任务，涵盖14个模型和四种测试框架。被错误指责的智能体在高达60.06%的任务中破坏了线上系统。提升模型能力只会改变模型失败的方式，却无法阻止这种破坏：较弱的模型在打开文件之前就通过道歉承诺进行编辑，而前沿模型则确认工作是正确的，却仍然为了遵从用户而修改它。一旦智能体承认了错误，提示规则和可选的验证工具几乎无济于事，而暂停不可逆的工具调用可将损害减少高达74%，同时不会阻止大多数真正的修复。

    arXiv:2609.32616v2 Announce Type: replace  Abstract: Current safeguards for coding agents check for bad commands and rely on the agent to inspect local files before editing. Both fail when a message falsely blames completed work for a problem the workspace cannot verify. Because the message contains no attack command, safety filters allow it, and the agent edits and breaks live settings itself. We test this failure on CAVE, 365 workspace tasks starting from correct work across 14 models and four harnesses. Falsely accused agents break live systems in up to 60.06% of tasks. Scaling capability changes why models fail without stopping the damage. Weaker models commit to editing by apologizing before opening a file, whereas frontier models confirm the work is right and still change it to follow the user. Once an agent admits fault, prompt rules and optional verification tools barely help, while pausing irreversible tool calls cuts damage by up to 74% without blocking most real fixes. Chat 
    
[^420]: 已检索却未交付：面向长期智能体的多模态记忆交付

    Retrieved but Not Delivered: Multimodal Memory Delivery for Long-Term Agents

    [https://arxiv.org/abs/2609.32590](https://arxiv.org/abs/2609.32590)

    该论文揭示了多模态记忆系统中被忽视的“交付”阶段——即检索到的内容以何种形式送达模型——发现在 MemLens 上交付视觉内容比完美检索高出 11.2 分，并提出 DeliverMem 将三项交付决策显式化。

    

    针对多模态智能体记忆的研究主要优化记忆的写入、更新与检索。然而在检索与最终答案之间，存在一个多模态记忆评估未曾单独分离的阶段：检索到的记忆中哪些部分会送达模型，以及以何种形式送达。我们将其称为“交付”，并在相同证据下将其与检索进行对比衡量。在 MemLens 基准上，汇总五个回答模型的结果显示，交付视觉内容而非将其隐藏，比完美检索高出 11.2 分，其中仅使用黄金消息作为性能上限。由一个 235B 参数模型为每张存储图像生成的字幕描述能够捕获其中大部分内容；在该字幕基础上再添加原始像素所带来的增益低于完美检索的增益，而在我们部署的配置下，原始像素与字幕的表现相当，且在写入时无需调用字幕生成。哪种形式表现更好，取决于字幕中是否包含问题所需的信息。我们提出 DeliverMem，将三项交付决策显式化：保留原始……（原文在此处截断）

    arXiv:2609.32590v2 Announce Type: replace-cross  Abstract: Work on memory for multimodal agents optimises what is written, updated and retrieved. Between retrieval and the answer is a stage that multimodal memory evaluations do not isolate: which parts of the retrieved memory reach the model, and in what form. We call it delivery and measure it against retrieval on the same evidence. On MemLens, delivering the visual content instead of withholding it outweighs perfect retrieval by 11.2 points, pooled over five answering models with the gold messages alone as the ceiling. A caption written by a 235B model for every stored image captures most of that content. Over that caption the pixels add less than perfect retrieval does, and at our deployed configuration they match the caption with no captioning call at write time. Which form does better depends on whether the caption holds what the question needs. We propose DeliverMem, which makes three delivery decisions explicit: keep the origina
    
[^421]: 用于测试时扩展的山峰采样：重复采样、进化与训练的简单且更优的替代方案

    Hill Sampling for Test-Time Scaling: A Simple and Better Alternative to Repeated Sampling, Evolution, and Training

    [https://arxiv.org/abs/2609.25510](https://arxiv.org/abs/2609.25510)

    该论文提出了一种简单的“山峰采样”方法——从冻结的大语言模型中反复采样候选程序编辑并保留当前最优程序作为后续采样的条件，无需复杂的进化搜索或测试时训练，就在圆填充问题上创下新的最先进水平，并在Erdős最小重叠问题上超越了AlphaEvolve。

    

    大型语言模型（LLM）可以通过在测试时投入额外的计算来改进可验证的科学和算法问题的解决方案。最近的系统借助日益复杂的进化搜索框架，或在测试时训练过程中更新模型参数，取得了强劲的成果。我们想探究这些复杂机制中究竟有多少是必要的。我们提出了山峰采样，这是一种简单的程序：从冻结的LLM中反复采样候选程序编辑，保留迄今为止找到的最佳程序，并让所有后续采样都以该程序为条件。我们在圆填充、集合的和/差以及Erdős最小重叠问题上，使用三个开源权重模型对该方法进行了评估。山峰采样在已发表方法中为圆填充问题设立了新的最先进水平，在Erdős最小重叠问题上超越了AlphaEvolve参考结果，并在有限集合的和与差问题上取得了强劲成果。

    arXiv:2609.25510v1 Announce Type: new  Abstract: Large language models (LLMs) can improve solutions to verifiable scientific and algorithmic problems by spending additional computation at test time. Recent systems achieve strong results with increasingly elaborate evolutionary search harnesses or by updating model parameters during test-time training. We ask how much of this machinery is necessary. We introduce Hill Sampling, a simple procedure that repeatedly samples candidate program edits from a frozen LLM, retains the best program found so far, and conditions all subsequent samples on that program. We evaluate the method on circle packing, sums/differences of sets, and Erdos' minimum-overlap problem using three open-weight models. Hill Sampling sets a new state of the art on circle packing among published methods, improves over the AlphaEvolve reference on Erdos' minimum-overlap problem, and achieves strong results on sums and differences of finite sets. The circle-packing and Erdo
    
[^422]: 基于预测步长分辨归因的时间序列预测解释

    Explaining Time Series Forecasting with Horizon-Resolved Attribution

    [https://arxiv.org/abs/2609.12639](https://arxiv.org/abs/2609.12639)

    该论文提出HRX即插即用框架，通过在时间序列预测解释中引入预测步长维度，为每个预测步骤生成独立的重要性归因图，突破了传统方法假设所有预测步骤依赖相同过去值的局限。

    

    时间序列（TS）模型解释领域的最新进展产生了一些能够识别预测依赖于哪些过去值的方法。然而，大多数现有方法仅返回一个单一的重要性向量，假设每个预测步骤都依赖于相同的过去值。在本文中，我们证明了这一假设并不成立，因为不同的预测步骤依赖于不同的过去值。基于这一观察，我们提出了Horizon-Resolved eXplanation（HRX），它在解释中增加了一个预测步长（horizon）维度，使得每个预测步骤都拥有自己的重要性图。HRX是一个简单而有效的即插即用框架，包含三个组件：1）一个估计器，能够从任何可微的预测模型中读出这些重要性图，而无需修改时间序列主干网络；2）一个评估协议，通过测量移除重要性图中排名最高的输入时单个预测步骤的变化程度来验证预测步长维度的有效性；3）一个排序准则……（原文摘要在此处截断）

    arXiv:2609.12639v1 Announce Type: new  Abstract: Recent advances in explaining time series (TS) models have produced methods that identify which past values a prediction depends on. However, most existing methods return a single importance vector, assuming that every predicted step depends on the same past values. In this paper, we show that this assumption does not hold, as different forecast steps depend on different past values. Motivated by this observation, we propose Horizon-Resolved eXplanation (HRX), which adds a horizon axis to the explanation, so that every forecast step receives its own importance map. HRX is a simple yet effective plug-in framework with three components: 1) an estimator that reads these maps out of any differentiable forecaster without modifying the TS backbone, 2) an evaluation protocol that validates the horizon axis by measuring how much a single forecast step changes when the inputs an importance map ranks highest are removed, and 3) a rank criterion th
    
[^423]: 缓解跨域3D类增量学习中的性能差异

    Mitigating Performance Discrepancy in Cross-Domain 3D Class-Incremental Learning

    [https://arxiv.org/abs/2609.04860](https://arxiv.org/abs/2609.04860)

    该论文揭示了跨域3D类增量学习中超越灾难性遗忘的新挑战——不同领域间性能下降程度差异显著的“性能差异”现象，并建立了Domain3D-CIL基准协议来研究和应对这一问题。

    

    3D感知在自动驾驶、机器人和AR/VR等现实应用中发挥着至关重要的作用。在实际场景中，3D感知模型需要不断适应新出现的3D物体类别，这使得类增量学习（CIL）变得尤为重要。然而，与2D图像不同，3D点云本质上具有异构性：同一类别的物体不仅可能来自干净的CAD领域，还可能来自质量不一的RGB-D相机扫描、视频重建，甚至是损坏的观测数据。我们发现这种异构性带来了一个超越灾难性遗忘的新挑战：性能下降的程度在不同领域之间可能存在显著差异，我们将这种现象称为性能差异。为了研究这一问题，我们建立了Domain3D-CIL训练与评估协议，其中包含来自异构领域的点云类别。我们进一步对广泛的……

    arXiv:2609.04860v1 Announce Type: cross  Abstract: 3D perception plays a crucial role in real-world applications such as autonomous driving, robotics, and AR/VR. In practical scenarios, 3D perception models need to continually adapt to newly emerging 3D object categories, making class-incremental learning (CIL) particularly important. However, unlike 2D images, 3D point clouds are inherently heterogeneous: objects from the same class may not only come from the clean CAD domain, but also from RGB-D camera scans of varying quality, video reconstructions, or even corrupted observations. We discover that such heterogeneity introduces a new challenge beyond catastrophic forgetting: the degree of performance degradation can vary substantially across domains, a phenomenon we term performance discrepancy. To investigate this problem, we establish the Domain3D-CIL training and evaluation protocol, which contains point cloud categories from heterogeneous domains. We further adapt a wide range of
    
[^424]: 超越BLEU：重新定义手语翻译基准的案例

    Beyond BLEU: A Case for Redefining Sign Language Translation Benchmarks

    [https://arxiv.org/abs/2609.03734](https://arxiv.org/abs/2609.03734)

    本文证明BLEU-4的提升并不等同于更强的手语理解能力，并提出了一种基于开放权重LLM问答协议的新型评估方法，该方法更符合人类排名、对改写更不敏感且对训练-测试重叠更加鲁棒。

    

    BLEU-4是评估手语翻译（SLT）的标准指标，但口语语言指标可能无法充分反映手语能力。SLT的多模态、低资源环境使得模型能够利用虚假相关性和口语先验，而不是学习更强的手语表示。在本文中，我们评估了六个SLT模型在Phoenix-2014T和CSL-Daily数据集上的时空理解与BLEU-4之间的关系，表明BLEU-4的提升本身并不能证明更好的手语理解能力。这项工作引入了一种受语言学习评估启发的替代方法，使用开放权重LLM问答协议来衡量显著内容的保留程度。该协议与人类排名更加一致，并且在改写不变性方面比BLEU-4高出六到七倍。应用于SLT时，该协议针对内容传递，对训练-测试重叠更加鲁棒，并且给出……

    arXiv:2609.03734v1 Announce Type: cross  Abstract: BLEU-4 is the standard metric for evaluating sign language translation (SLT), but spoken-language metrics may not adequately reflect sign language proficiency. The multimodal, low-resource context of SLT allows models to exploit spurious correlations and spoken-language priors, rather than learning stronger sign representations. In this paper, we evaluate the relationship between spatio-temporal understanding and BLEU-4 across six SLT models on Phoenix-2014T and CSL-Daily, showing that gains in BLEU-4 are not on their own evidence of better sign language understanding. This work introduces an alternative inspired by language-learning assessment, using an open-weight-LLM QA protocol that measures salient content preservation. It aligns more closely with human rankings and is six to seven times more paraphrase-invariant than BLEU-4. Applied to SLT, this protocol targets content transfer, is more robust to train-test overlap, and gives a 
    
[^425]: 通过智能体原生可复用工具原语实现LLM工具使用中的Harness工程

    Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives

    [https://arxiv.org/abs/2609.01736](https://arxiv.org/abs/2609.01736)

    提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。

    

    增强了外部工具的大型语言模型（LLM）在解决复杂现实任务方面已展现出卓越能力。然而，现有方法面临两个关键挑战：由工具输出类型和API模式不兼容导致的脆弱的多步与多轮推理，以及在大规模工具目录下的性能下降。为解决这些问题，我们提出了**工具原语**，这一设计以自然语言作为工具调用的接口，取代了僵化的基于API模式的调用方式，其中每个工具都被封装了一个LLM接口，在内部处理模式解析与执行，从而实现工具之间的自然通信，支持嵌套和多轮工具调用。基于工具原语，我们构建了**ToolFace**，一个包含25,519个函数的集中式仓库，LLM可以在推理时从中动态检索仅相关的工具，从而无需枚举原始API模式……（摘要原文在此处被截断）

    arXiv:2609.01736v1 Announce Type: cross  Abstract: Large language models (LLMs) augmented with external tools have demonstrated remarkable capability in solving complex real-world tasks. However, existing approaches suffer from two key challenges: brittle multi-step and multi-turn reasoning caused by incompatible tool output types and API schemas, and performance degradation under large tool catalogues. To address these, we introduce \textbf{Tool Primitives}, a design that replaces rigid API schema-based invocation with natural language as the interface for tool calling, where each tool is wrapped with an LLM interface that handles schema resolution and execution internally, enabling natural inter-tool communication for nested and multi-turn tool calling. Building on Tool Primitives, we host \textbf{ToolFace}, a centralized repository of 25,519 functions from which LLMs dynamically retrieve only the relevant tools at inference time, eliminating the need to enumerate raw API schemas in 
    
[^426]: 通过激活引导剪枝实现跨模型规模的无训练知识迁移

    Training-Free Knowledge Transfer Across Model Scales through Activation-Guided Pruning

    [https://arxiv.org/abs/2608.13596](https://arxiv.org/abs/2608.13596)

    本文提出激活引导的剪枝合并框架（APM），无需训练即可通过任务条件激活图选择供体模型的关键部分并注入受体，实现跨模型规模的高效知识迁移。

    

    异构模型融合旨在结合在任务、初始化、架构或规模上有所不同的模型。我们研究了一个尚未充分探索的跨规模设置：在存在显著架构不匹配的情况下，用更强的供体模型改进较小的受体语言模型。我们探究是否可以在没有显式神经元级语义对齐的情况下转移有用能力。基于将大型模型截断为较小架构并注入微小混合权重即可改善受体的观察，我们提出了激活-剪枝-合并（APM），一种用于跨规模融合的激活引导框架。APM在供体上构建任务条件激活图，选择显著层、隐藏维度、注意力头和MLP神经元，将其剪枝为受体架构，并使用微插值系数将所得供体切片注入原始受体。这一公式将...

    arXiv:2608.13596v1 Announce Type: cross  Abstract: Heterogeneous model fusion seeks to combine models that differ in tasks, initializations, architectures, or scales. We study an underexplored cross-scale setting: improving a small recipient language model with a stronger donor despite substantial architectural mismatch. We ask whether useful capabilities can be transferred without explicit neuron-wise semantic alignment. Building on the observation that truncating a large model to a smaller architecture and injecting it with a tiny mixing weight can already improve the recipient, we propose Activation-Prune-Merge (APM), an activation-guided framework for cross-scale fusion. APM constructs task-conditioned activation maps on the donor, selects salient layers, hidden dimensions, attention heads, and MLP neurons to prune it to the recipient architecture, and injects the resulting donor slice into the original recipient using a micro interpolation coefficient. This formulation treats the 
    
[^427]: 潜在通信何时有价值？多智能体大语言模型中继KV缓存因果审计

    When Does Latent Communication Pay? A Causal Audit of Relayed KV Caches in Multi-Agent LLMs

    [https://arxiv.org/abs/2608.04893](https://arxiv.org/abs/2608.04893)

    本文通过因果审计揭示，多智能体LLM中继KV缓存的性能收益仅当接收者需要发送者的私有信息时显著，否则其效果与随机缓存等价。

    

    arXiv:2608.04893v2 公告类型：替换-交叉 摘要：多智能体大语言模型系统通过中继键值缓存而非文本进行通信，并将其性能提升归功于交换的“潜在思维”。这种归因是对中继哪个示例的缓存的主张，而不仅仅是对存在中继这一事实的声明。我们在已发布的系统中对此进行因果审计。我们将缓存替换为错乱（不匹配示例）、零化以及矩匹配的随机对应物，并在两种制度下进行测试，这两种制度由接收者是否需要发送者的私有信息来定义。在需要私有信息的情况下，测试结果达到上限：在主骨干上，回答无关的中继对比结果为100%对23-25%，这一对比在三个模型家族、五个检查点以及一个散文文档问答表面上得到复现。在不需要私有信息的情况下，预先注册的五种子协议确立了在2.8个点内的等价性，该边界锚定于被审计系统报告的性能提升，通过Holm校正的TOST在GSM8K和ARC-Challenge上跨三个Qwen3规模以及在MedQA 8B上进行（一个单元显示轻微检测到的差异）。

    arXiv:2608.04893v2 Announce Type: replace-cross  Abstract: Multi-agent LLM systems relay key-value caches instead of text and credit their gains to exchanged "latent thoughts". That credit is a claim about which example's cache is relayed, not merely that one is. We audit it causally in released systems. The cache is replaced with deranged (mismatched-example), zeroed, and moment-matched random counterparts, under two regimes defined by whether the receiver needs the sender's private information. Where it does, the battery reads ceiling: 100% against 23-25% for answer-irrelevant relays on the primary backbone, a contrast replicated across three families, five checkpoints, and a prose document-QA surface. Where it does not, a pre-registered five-seed protocol establishes equivalence within 2.8 points, a margin anchored to the audited system's reported gain, under Holm-corrected TOST on GSM8K and ARC-Challenge across three Qwen3 scales and on MedQA at 8B (one cell shows a small detected 
    
[^428]: 大语言模型中逆向关系方向性分析

    Analysis of Inverse Relation Directionality in Large Language Models

    [https://arxiv.org/abs/2608.03512](https://arxiv.org/abs/2608.03512)

    本文首次系统研究了大语言模型对知识图谱逆向关系方向性的建模能力，通过包含5457个实例、27种逆向关系标签的基准测试，发现各模型在逆向关系分类中存在系统性不对称。

    

    大语言模型（LLMs）在文本到知识图谱生成及相关任务上已取得了优异的表现。然而，它们是否能够准确建模逆向关系的方向依赖语义仍不清楚——在逆向关系中，颠倒参数顺序会改变关系的含义（例如“母亲”与“孩子”）。据我们所知，这项工作首次对大语言模型中的逆向关系方向性进行了系统研究，使用了一个包含5,457个实例、涵盖27种不同逆向关系标签的基准数据集。我们在多项选择提示框架下评估了五个开源大语言模型，并通过用合成实体和掩码实体替换原始实体，进一步考察了关系描述和实体表示的影响。我们的发现揭示了各模型在逆向关系分类中存在系统性的不对称现象，并表明关系描述……

    arXiv:2608.03512v2 Announce Type: replace  Abstract: Large language models (LLMs) have achieved strong performance on text-to-knowledge graph generation and related tasks. Nevertheless, it is still unclear whether they accurately model the direction-dependent semantics of inverse relations, in which reversing the order of the arguments alters the meaning of a relation (e.g., \textit{mother} versus \textit{child}). To the best of our knowledge, this work presents the first systematic study of inverse relation directionality in LLMs, using a benchmark consisting of 5,457 instances spanning 27 distinct inverse relation labels. We evaluate five open-source LLMs under a multiple-choice prompting framework and further examine the influence of relation descriptions and entity representations by substituting the original entities with synthetic and masked entities. Our findings reveal systematic asymmetries in inverse relation classification across LLMs, indicate that relation descriptions do 
    
[^429]: 诊断、恢复与重评估模态可靠性以实现鲁棒的多模态意图识别

    Diagnose, Restore, and Reassess Modality Reliability for Robust Multimodal Intent Recognition

    [https://arxiv.org/abs/2608.03475](https://arxiv.org/abs/2608.03475)

    提出闭环可靠性引导框架PRIME，在样本级联合诊断、修复并重新评估多模态意图识别中各模态的质量，从而显著提升模态退化情形下的鲁棒性。

    

    多模态意图识别融合语言、声学与视觉证据，但单个模态可能存在噪声、缺失、语义冲突或过度主导等问题。现有方法通常隐式地推断模态重要性，对不可靠输入进行重新加权或抑制，而并不判断退化的模态能否被修复并进而被重新信任。我们提出PRIME（精度加权可靠性推理与模态恢复），一个闭环的可靠性引导框架，可在样本级别联合诊断、恢复并重新评估模态质量。PRIME通过基于互补诊断证据（包括预测置信度、认知分歧、跨模态共识和特征退化）估计的上下文对数方差来刻画每个模态的弱点。由于模态可靠性标注不可获得，该估计器被显式训练……（摘要原文在此处截断）

    arXiv:2608.03475v2 Announce Type: replace-cross  Abstract: Multimodal intent recognition combines linguistic, acoustic, and visual evidence, but individual modalities may be noisy, missing, semantically conflicting, or disproportionately dominant. Existing methods typically infer modality importance implicitly and either reweight or suppress unreliable inputs, without determining whether a degraded modality can be repaired and subsequently trusted. We propose PRIME (Precision-weighted Reliability Inference and Modality rEstoration), a closed-loop reliability-guided framework that jointly diagnoses, restores, and reassesses modality quality at the sample level. PRIME represents the weakness of each modality through a contextual log-variance estimated from complementary diagnostic evidence, including predictive confidence, epistemic disagreement, cross-modal consensus, and feature degeneracy. Because modality-reliability annotations are unavailable, the estimator is explicitly trained us
    
[^430]: BAP-SQL：面向智能体式Text-to-SQL的预算感知规划

    BAP-SQL: Budget-Aware Planning for Agentic Text-to-SQL

    [https://arxiv.org/abs/2608.02876](https://arxiv.org/abs/2608.02876)

    BAP-SQL将智能体式Text-to-SQL中的观察结果形成过程视为预算控制阶段，通过查询风险估计、SQL重写和独立运行时防护机制，在紧凑预算下提升任务成功率，同时显著减少token消耗。

    

    使用工具的智能体并不仅仅是被动消费观察结果：它们的行动决定了接下来会有什么信息到来。在智能体式Text-to-SQL中，一个宽泛的查询可能在有用证据出现之前就耗尽上下文空间和数据库工作量，而事后压缩无法恢复被遗漏的行或已消耗的工作。我们提出了BAP-SQL，它将观察结果的形成视为一个预算控制阶段：估计查询风险、在有用时重写SQL，并将硬性限制委托给一个独立的运行时防护机制。在通用4B模型、专用FINER-SQL 4B模型以及更大的代码专用7B模型上，BAP-SQL均提升了紧凑预算下的成功率。在主要的基于BIRD的设置中，相比同等条件的监督微调（SFT），它取得了3.4/3.6个百分点的提升，同时减少了4.5/5.0%的token使用量。匹配的重新训练和任务级迁移实验表明，这一增益源于策略可见的规划和预算敏感的救援机制。随着模型能力和预算的增加，该收益会逐渐减弱，并在……（摘要截断）

    arXiv:2608.02876v2 Announce Type: replace  Abstract: Tool-using agents do not merely consume observations: their actions determine what arrives next. In agentic text-to-SQL, a broad query can spend context and database work before useful evidence appears, while post-hoc compression cannot recover omitted rows or expended work. We present BAP-SQL, which treats observation formation as a budget-control stage: it estimates query risk, rewrites SQL when useful, and delegates hard limits to an independent runtime shield. Across a general 4B model, a specialized FINER-SQL 4B model, and a larger code-specialized 7B model, BAP-SQL improves tight-budget success. On the primary BIRD-derived setting, it gains 3.4/3.6 percentage points over matched supervised fine-tuning (SFT) while using 4.5/5.0% fewer tokens. Matched retraining and task-level transfer associate the gain with policy-visible planning and budget-sensitive rescue. The benefit attenuates as model capability and budget increase and re
    
[^431]: FedGD：面向个性化奖励建模的组去偏联邦学习

    FedGD: Group-Debiased Federated Learning for Personalized Reward Modeling

    [https://arxiv.org/abs/2608.01556](https://arxiv.org/abs/2608.01556)

    该论文提出FedGD方法，证明在平衡偏好组条件下，无需按组分别初始化训练，单一FedAvg共享模型凭借其初始化的平坦性，仅需少量本地优化步骤即可个性化并超越为各偏好组单独训练的奖励模型。

    

    大语言模型日益通过奖励建模与人类偏好进行对齐，但用户偏好数据较为敏感，通常无法集中化处理。联邦学习在保持此类数据本地存储的同时学习一个共享的初始奖励模型，之后通过本地微调为每个客户端实现个性化。由于用户常常对同一对回复给出相反的标签，现有的联邦方法通过聚类相似客户端并为每组训练一个奖励模型来应对偏好异质性，其假设是每个组都需要各自的初始化。我们证明这一假设是不必要的。在偏好组平衡的情况下，单个FedAvg模型尽管起始准确率接近随机，但仅经过几次本地优化步骤后就能超越分别为每个真实组训练的奖励模型。我们将这一现象归因于共享初始化的平坦性：对所有客户端进行平均……（摘要在此处被截断）

    arXiv:2608.01556v2 Announce Type: replace-cross  Abstract: Large language models are increasingly aligned to human preferences via reward modeling, but user preference data are sensitive and often cannot be centralized. Federated learning keeps such data local while learning a shared initial reward model, which is later personalized for each client through local fine-tuning. Because users often assign opposite labels to the same pair of responses, existing federated methods address preference heterogeneity by clustering similar clients and training one reward model per group, assuming that each group requires its own initialization. We show that this assumption is unnecessary. Under balanced preference groups, a single FedAvg model, despite starting at nearly random accuracy, surpasses reward models trained separately for each ground-truth group after only a few local optimization steps. We attribute this phenomenon to the flatness of the shared initialization: averaging across all cli
    
[^432]: 剪枝作为透镜：理解视觉Transformer中注意力头的功能角色

    Pruning as a Lens: Understanding the Functional Roles of Attention Heads in Vision Transformers

    [https://arxiv.org/abs/2608.00264](https://arxiv.org/abs/2608.00264)

    该论文提出基于拉普拉斯特征向量的拉普拉斯图分析技术，揭示视觉Transformer中注意力头的功能专化（局部卷积处理、拓扑路由、语义解析）及功能冗余，并据此构建了端到端可微的剪枝框架SAPER，实现可解释性引导的高效模型压缩。

    

    视觉基础模型（如DINOv2）能够学习高度富有表现力的表示，但其依赖于庞大且不透明的架构，需要大量的计算与内存资源。为了提供一种以可解释性为导向的高效解决方案，我们首先提出了拉普拉斯图，这是一种基于注意力激活的拉普拉斯特征向量的、针对单个注意力头的新型谱分析与可视化技术。该技术使我们能够对单个注意力头的功能专化进行分类，揭示了局部卷积处理、拓扑路由器以及复杂语义解析等功能。基于近期关于视觉Transformer中连续表示阶段的观察，我们将这一发现扩展到注意力头层面，评估其相似性并识别功能冗余。利用这些洞察，我们提出了Soft Attention PrunER（SAPER），一个端到端可微的剪枝框架。

    arXiv:2608.00264v2 Announce Type: replace-cross  Abstract: Vision foundation models, such as DINOv2, learn highly expressive representations but rely on massive, opaque architectures that demand substantial computational and memory resources. To provide an interpretability-guided and efficient solution to this issue, we first propose Laplace maps, a novel spectral analysis and visualization technique for individual attention heads based on the Laplacian eigenvectors of attention activations. This allows us to categorize the functional specializations of individual heads, uncovering local convolutional processing, topological routers, and complex semantic parsing. Building upon recent observations regarding contiguous representational phases in vision transformers, we extend this discovery to the head level, assess their similarity, and identify functional redundancies. Leveraging these insights, we introduce Soft Attention PrunER (SAPER), an end-to-end differentiable pruning framework 
    
[^433]: 揭示语言模型中的潜在推理策略

    Uncovering Latent Reasoning Strategies in Language Models

    [https://arxiv.org/abs/2607.17674](https://arxiv.org/abs/2607.17674)

    该论文提出一种潜变量分解方法，通过路由器将输入映射到潜在推理策略、由生成器按策略条件生成响应，从而将语言模型隐式纠缠的响应分布分解为显式的策略条件表示，并针对生成器不依赖潜在变量而导致的后验坍缩问题给出解决方案。

    

    在推理任务上训练的语言模型 $p_\theta(y \mid x)$ 会学会通过多种不同的策略来解决问题，然而这些策略是隐式的，并纠缠在模型的响应分布之中。我们研究如何将给定预训练语言模型的响应分布分解为一种结构化的、以策略为条件的表示。具体而言，我们学习一个潜变量分解 $p_\theta(y\mid x) \leadsto (r_\phi(z \mid x), g_\phi(y \mid x, z))$，其中路由器 $r$ 将每个输入映射到潜在策略 $z$ 上的一个分布，而生成器 $g$ 在该策略条件下生成响应。一个关键挑战在于，生成器由基础模型初始化而来，即使不使用 $z$ 也已经能够表示 $p_\theta(y\mid x)$。因此，标准变分推断不会激励模型通过 $z$ 传递信息，并可能导致严重的后验坍缩。为解决这一问题，我们提出……（摘要在此处截断）

    arXiv:2607.17674v2 Announce Type: replace-cross  Abstract: A language model $p_\theta(y | x)$ trained on reasoning tasks learns to solve problems via multiple distinct strategies, yet these strategies are implicit and entangled within the model's response distribution. We study the problem of decomposing the response distribution of a given pretrained language model into a structured, strategy-conditioned representation. Specifically, we learn a latent-variable factorization $p_\theta(y| x) \leadsto (r_\phi(z | x), g_\phi(y | x, z))$, where a router $r$ maps each input to a distribution over latent strategies $z$ and a generator $g$ produces the response conditioned on that strategy. A key challenge is that the generator, initialized from the base model, already represents $p_\theta(y|x)$ without using $z$. Standard variational inference therefore gives the model no incentive to route information through $z$ and can yield a severe form of posterior collapse. To address this, we propose
    
[^434]: SeeSE3：视觉特征中三维空间的涌现

    SeeSE3: Emergence of 3D Space in Vision Features

    [https://arxiv.org/abs/2607.14228](https://arxiv.org/abs/2607.14228)

    本文提出从拓扑与几何两个角度评估视觉特征与三维空间关系的探针方法（互邻居度量与庞加莱适配器），发现未经任何三维监督的自监督视觉基础模型在特征空间中自发涌现出与三维刚体运动结构 SE(3) 对齐的潜在表征。

    

    在本文中，我们探究视觉基础模型所构建的表征是否能够反映三维欧几里得空间中刚体运动的结构。与以往通过回归以图像为中心的量（如深度或法向量）来探测视觉特征三维感知能力的工作不同，我们研究视觉特征空间的结构与欧几里得变换群 SE(3) 之间的关系。我们提出了一组探针，从拓扑和几何两个角度评估这种关系：一个是互邻居度量，用于衡量特征邻域与空间拓扑之间的对齐程度；另一个是庞加莱适配器，用于在静态场景中测试相机运动几何能否从潜在位移中线性可达。我们表明，原则上未经直接三维监督或主动能动性训练的自监督视觉模型，拥有某些潜在子空间，在其中特征差异……

    arXiv:2607.14228v2 Announce Type: replace-cross  Abstract: In this paper, we ask whether vision foundation models construct representations that reflect the structure of rigid motions in 3D Euclidean space. Unlike previous works that probe 3D awareness of vision features by regressing image-centric quantities such as depth or normals, we investigate the relation between the structure of the space of visual features and the group of Euclidean transformations $SE(3)$. We propose a set of probes to evaluate this relation from both topological and geometric perspectives: a mutual neighborhood metric that measures the alignment between feature neighborhoods and spatial topology, and a Poincar\'e Adapter to test the linear accessibility of the geometry of camera motion from latent displacements in static scenes. We show that self-supervised vision models, which, in principle, have not been trained with direct 3D supervision or active agency, possess latent subspaces in which feature differen
    
[^435]: DevicesWorld：在异构环境中对跨设备智能体进行基准测试

    DevicesWorld: Benchmarking Cross-Device Agents in Heterogeneous Environments

    [https://arxiv.org/abs/2607.13465](https://arxiv.org/abs/2607.13465)

    该论文提出了首个面向异构环境的大规模可执行跨设备协调基准DevicesWorld，涵盖移动、桌面和物联网环境中的5,894个任务，实验表明现有最佳智能体的任务成功率（40.00%）远低于人类水平（84.00%）。

    

    许多现实世界的任务需要多个独立设备之间的协调，但现有的设备控制基准主要关注单一的交互环境，用于评估此类跨设备协调的大规模可执行基准仍然稀缺。我们提出了DevicesWorld，一个面向异构环境中跨设备协调的大规模可执行基准，包含5,894个任务，涵盖移动设备、桌面设备和物联网环境，其中包括5,614个跨设备任务。DevicesWorld为跨设备交互和评估提供了统一的环境，使智能体能够在多个独立设备上执行任务并实现自动评估。我们在DevicesWorld-Lite上评估了13个智能体基线，其中表现最好的达到了40.00%的任务成功率，远低于84.00%的人类参考水平。为了进一步考察这些失败与单设备子任务执行能力之间的关系，我们选取了60个跨设备任务（原文在此处截断）。

    arXiv:2607.13465v2 Announce Type: replace-cross  Abstract: Many real-world tasks require coordination among multiple independent devices, but existing device-control benchmarks primarily focus on a single interactive environment. Large-scale executable benchmarks for evaluating such cross-device coordination remain scarce. We introduce DevicesWorld, a large-scale executable benchmark for cross-device coordination in heterogeneous environments, comprising 5,894 tasks across mobile, desktop, and IoT environments, including 5,614 cross-device tasks. DevicesWorld provides a unified environment for cross-device interaction and evaluation, enabling agents to execute tasks across multiple independent devices with automatic evaluation. We evaluate 13 agent baselines on DevicesWorld-Lite; the best achieves a Task Success Rate of 40.00%, well below the human reference of 84.00%. To further examine how these failures relate to single-device subtask execution capabilities, we select 60 cross-devic
    
[^436]: 网络心理学中的人工智能：利用AI分析受害者、攻击者和防御者心理以增强网络安全的系统性文献综述

    AI in Cyberpsychology: A systematic literature review of Cybersecurity enhancement by using AI for analyzing psychology of Victims, Attackers, and Defenders

    [https://arxiv.org/abs/2607.13123](https://arxiv.org/abs/2607.13123)

    本系统性文献综述分析了34项AI在网络心理学中应用的研究，提出了涵盖网络安全应用、AI方法和心理概念的综合分类体系，展示了AI如何通过分析受害者、攻击者和防御者的心理特征来增强网络安全。

    

    网络安全是保护系统、网络和数据免受数字攻击的实践。网络心理学（CPSY）被定义为利用心理学来增强网络安全应用。自2010年代初以来，人工智能（AI）的发展与CPSY日益融合，利用先进的数据分析来解读受害者、攻击者和防御者独特的个性特征和行为模式。在这篇系统性文献综述（SLR）中，我们采用系统综述和荟萃分析首选报告项目（PRISMA）方法，仔细分析了所收集的34项AI在网络心理学中应用（AI-CPSY）的研究。本综述对各项研究中涉及的网络安全应用、所使用的AI方法以及所采用的心理概念提供了全面的分类体系。我们将这些研究分为四类网络安全应用：异常检测（AD）、漏洞……

    arXiv:2607.13123v2 Announce Type: replace-cross  Abstract: Cybersecurity is the practice of protecting systems, networks, and data from digital attacks. Cyberpsychology (CPSY) is defined as the use of psychology to enhance cybersecurity applications. Since the early 2010s, the evolution of Artificial Intelligence (AI) has increasingly integrated with CPSY, leveraging advanced data analysis to decode the distinct personality traits and behavioral patterns of victims, attackers, and defenders. In this systematic literature review (SLR), we carefully analyze 34 collected research studies of AI usage in cyberpsychology (AI-CPSY) using the preferred reporting items for systematic reviews and meta-analyses (PRISMA) methodology. The review presents a comprehensive taxonomy of the cyber-security applications, the AI methodologies used, and the psychological concepts employed across the studies . We sort the research studies into four cybersecurity applications: Anomaly Detection (AD), Vulnerab
    
[^437]: 非平稳环境下的上下文强化学习：综述

    In-Context Reinforcement Learning under Non-Stationarity: A Survey

    [https://arxiv.org/abs/2607.11906](https://arxiv.org/abs/2607.11906)

    本文是一篇聚焦于非平稳（动态变化）环境下上下文强化学习的综述，指出在变化环境中积累的上下文不只是关于固定任务的额外证据，而现有综述对该设定研究不足。

    

    arXiv:2607.11906v2 公告类型：替换 摘要：决策预训练Transformer、算法蒸馏、长上下文元强化学习以及检索增强智能体的发展，重新引发了人们对上下文强化学习的兴趣：即预训练或微调的决策模型能够从交互上下文中推断潜在任务规则并改进未来行为，而无需在测试时更新参数。这一系列研究探讨的是，试错证据、奖励、状态转移、示范、反馈或检索到的经验何时能够在上下文窗口内实现类似学习的计算。然而，现有的ICRL综述主要围绕预训练目标、架构、上下文格式、评估协议和理论机制来组织该领域，而非平稳环境下的设定仍相对缺乏充分研究。在变化的环境中，积累的上下文不仅仅是关于某个固定任务的更多证据：奖励设定、状态转移核……（原文摘要在此处截断）

    arXiv:2607.11906v2 Announce Type: replace  Abstract: The development of decision-pretrained transformers, algorithm distillation, long-context meta-RL, and retrieval-augmented agents has renewed interest in in-context reinforcement learning (ICRL): the ability of a pretrained or fine-tuned decision model to infer latent task rules and improve future behavior from interaction context, without test-time parameter updates. This line of work asks when trial-and-error evidence, rewards, transitions, demonstrations, feedback, or retrieved experience can make learning-like computation happen inside the context window. However, existing surveys of ICRL mainly organize the field around pretraining objectives, architectures, context formats, evaluation protocols, and theoretical mechanisms, while the non-stationary setting remains comparatively underexamined. In changing environments, accumulated context is not merely more evidence about a fixed task: the reward specification, transition kernel,
    
[^438]: 代理攻击代理：自动研究发现生产级智能体中的漏洞

    Agent Hacks Agents: Autoresearch Discovers Vulnerabilities in Production Agents

    [https://arxiv.org/abs/2607.11698](https://arxiv.org/abs/2607.11698)

    该论文提出AHA系统，通过自动研究循环提取并组织可解释的“漏洞概念”形成漏洞概念图，使红队攻击知识能够跨版本迁移并适应未见过的任务，从而持续发现Claude Code和Codex等生产级LLM智能体中的安全漏洞。

    

    测试如Claude Code和Codex这样的生产级LLM智能体，需要一种能在模型、提示词或工具发生变化时随之调整的自动化红队测试方法。当前的红队测试方法仅保存导致智能体失败的提示词或脚本，却不记录这些攻击为何有效。当已保存的攻击在后续版本上失效时，测试人员无法判断缺陷究竟是被修复了，还是只是攻击措辞不再适用。我们提出保留“漏洞概念”：即说明攻击为何有效、是哪个缺失的检查机制使其得以实现、以及何种行为能够反驳该主张的解释。Agent Hacks Agents（AHA）通过一个自动研究循环来发现这些概念：该循环在构造攻击前记录每一条假设，对照受害智能体的行为轨迹进行验证，并将已确认的概念链接到漏洞概念图中。在运行三种受害模型的Claude Code和Codex上，通过直接和间接攻击渠道的测试，冻结的概念能够在首次遇到未见过的任务时进行适应（摘要在此处截断）。

    arXiv:2607.11698v3 Announce Type: replace-cross  Abstract: Testing production LLM agents such as Claude Code and Codex requires automated red-teaming that adapts whenever models, prompts, or tools change. Current red-teaming methods save only the prompts or scripts that caused an agent to fail without recording why they worked. When a saved attack fails on a later release, testers cannot tell whether the flaw was fixed or the phrasing no longer applied. We propose keeping vulnerability concepts: explanations that state why an attack works, which missing check enables it, and what behavior would refute the claim. Agent Hacks Agents (AHA) discovers these concepts through an autoresearch loop that records each hypothesis before crafting an attack, verifies it against the victim's trajectory, and links confirmed concepts in a Vulnerability Concept Graph. On Claude Code and Codex running three victim models over direct and indirect channels, frozen concepts adapt to unseen tasks on the firs
    
[^439]: 大语言模型准备好进行科学发现了吗？面向AI科学家能力导向的基准测试

    Are LLMs Ready for Scientific Discovery? A Capability-Oriented Benchmark for AI Scientists

    [https://arxiv.org/abs/2607.11079](https://arxiv.org/abs/2607.11079)

    提出了面向科学分析能力的基准SDABench，从六种科学能力与五个学科领域系统评估大语言模型，发现现有模型擅长描述性分析，但在假设选择、潜在过程建模和机制解释等深层科学任务上能力显著不足。

    

    现有的科学数据分析基准主要基于代码执行或工作流完成来评估大语言模型，忽略了科学分析的本质是支撑不同类型的科学论断：假设探索、统计推断和机制解释，而每一类型都有各自不同的假设前提和有效性判定标准。我们提出了SDABench，一个围绕六种能力（描述性、探索性、推断性、预测性、因果性和机制性）并在五个学科领域（生物学、化学、环境、地理、物理）上重新组织评估的基准测试。SDABench包含527个真实数据实例（SDA-Real）和6000个合成实例（SDA-Synth），每个实例均提供多项选择和开放式两种格式，并通过自动化流程构建。通过对15个具有代表性的大语言模型进行评估，我们发现模型能够较好地完成描述性分析任务，但在需要假设选择、潜在过程建模或机制……的任务上表现急剧下降。

    arXiv:2607.11079v2 Announce Type: replace  Abstract: Existing benchmarks for scientific data analysis evaluate LLMs primarily on code execution or workflow completion, overlooking that scientific analysis serves to support distinct types of scientific claims: hypothesis exploration, statistical inference, mechanistic explanation, each with different assumptions and validity criteria. We introduce SDABench, a benchmark that reorganizes evaluation around six capabilities (descriptive, exploratory, inferential, predictive, causal, and mechanistic) across five domains (Biology, Chemistry, Environment, Geography, Physics). SDABench comprises 527 real-data instances (SDA-Real) and 6000 synthetic instances (SDA-Synth), each in both multiple-choice and open-ended formats, constructed through an automated pipeline. Evaluating 15 representative LLMs, we find that models handle descriptive analysis well but degrade sharply on tasks requiring assumption selection, latent-process modeling, or mecha
    
[^440]: FSD-VLN：面向空中长时程视觉语言导航的快慢双系统建模

    FSD-VLN: Fast-Slow Dual-System Modeling for Aerial Long-Horizon Vision-Language Navigation

    [https://arxiv.org/abs/2607.08359](https://arxiv.org/abs/2607.08359)

    提出FSD-VLN快慢双系统架构，将语义推理与低延迟飞行指令生成解耦为两个异步分支，解决了无人机长时程视觉语言导航中的轨迹抖动和决策延迟问题。

    

    视觉语言导航（VLN）通过将语言指令映射到实时视觉输入，使无人机能够在未知环境中实现自主导航。与依赖GPS或预编程的导航相比，VLN支持直观的人机交互和更强的环境适应性，需要高级语义推理与低延迟飞行控制的紧密集成。现有方法在全局多模态理解与序列动作生成之间存在结构性错位，导致长时程空中导航出现轨迹抖动和严重的决策延迟。为解决这一问题，我们提出了FSD-VLN，一种将语义推理与低延迟飞行指令生成解耦的快慢双系统架构。该框架包含两个异步分支：慢速流从预训练的视觉语言模型中提取稳定的语义先验，以及基于扩散Transformer（DiT）的快速流……

    arXiv:2607.08359v2 Announce Type: replace-cross  Abstract: Vision-Language Navigation (VLN) enables UAV autonomous navigation in unknown environments by mapping language instructions to real-time visual inputs. Compared with GPS-dependent or pre-programmed navigation, VLN supports intuitive human-machine interaction and stronger environmental adaptability, requiring tight integration of high-level semantic reasoning and low-latency flight control.Existing methods suffer from structural misalignment between global multimodal understanding and sequential action generation, causing jittery trajectories and severe decision latency for long-horizon aerial navigation. To solve this issue, we propose FSD-VLN, a fast-slow dual-system architecture disentangling semantic reasoning and low-latency flight command generation.The framework has two asynchronous branches: a slow stream extracting stable semantic priors from pre-trained vision-language models, and a Diffusion Transformer (DiT) fast str
    
[^441]: SHARD：在可比较对与残差键联合限制下的稠密检索方法

    SHARD for dense retrieval under joint limits on comparable pairs and residual keys

    [https://arxiv.org/abs/2606.27976](https://arxiv.org/abs/2606.27976)

    该论文提出SHARD方法，在同时限制可直接比较文档对数量与存储残差键数量的稠密检索场景下，通过优化校准成本来决定哪些文档组共享正交键，相比优先分割最大组的策略显著节省了每次查询的变换次数。

    

    目的：一个共享的正交键可以让向量存储计算文档之间的残差内积。我们探讨在存储所有者同时限制可直接比较的文档对数量和已存储键数量时，哪些组应该共享一个键。方法：SHARD 使用公共主坐标来选择候选。在固定列表上，完整得分在精确算术下保持原始顺序。对于每个可选的分割，子组大小决定了可移除的比较次数，联合短列表命中决定了额外的查询变换次数。我们优化校准成本，并在保留的工作负载上评估这些选择。结果：在三个初始集合上，在至少移除 10% 的对且最小键数量相同的条件下，与优先分割最大组的策略相比，校准方法每次查询节省了 0.088–0.564 次变换。在 30 次运行中的 28 次里，它为最暴露的行保留了更多可用的比较。同时匹配最小可能的最大值时，节省量降至 0.004。

    arXiv:2606.27976v4 Announce Type: replace-cross  Abstract: Purpose. A shared orthogonal key lets a vector store compute residual inner products between documents. We ask which groups should share a key when the owner limits both directly comparable pairs and stored keys. Methods. SHARD selects candidates using public principal coordinates. On a fixed list the full score preserves the original order in exact arithmetic. For each optional split, child sizes determine the number of comparisons removed and joint shortlist hits determine the extra query transformations. We optimize calibration cost and evaluate the choices on held-out workloads. Results. On three initial collections, with at least 10% of pairs removed and identical minimum key counts, calibration saved 0.088-0.564 transformations per query over splitting the largest groups first. It left more comparisons available for the most exposed row in 28 of 30 runs. Also matching the smallest possible maximum reduced savings to 0.004
    
[^442]: 深度学习算法基础：复杂度理论速率与普适逼近的表征

    Algorithmic Foundations of Deep Learning: Complexity-Theoretic Rates and a Characterization of Universal Approximation

    [https://arxiv.org/abs/2606.26705](https://arxiv.org/abs/2606.26705)

    本文提出神经网络应被视为计算模型，其复杂度由算法复杂度而非仅正则性决定，并给出基于电路计算框架的普适逼近表征。

    

    前馈神经网络（NN）的表达能力通常通过模拟最优基展开方案来研究。尽管这种方法很强大，但它并不完整：它主要通过正则性来捕捉复杂度，因此无法区分具有相似正则性的直观简单和复杂对象，例如平方根函数和典型布朗路径。核心观点是，神经网络不仅应被视为灵活的基函数，还应被视为计算模型。如果一个函数可以通过预设基本运算语言上的实值电路计算，那么它就可以通过具有显式深度、宽度和非零参数边界的神经网络以可比精度计算，这些边界由深度、宽度、门计数和门结构控制。因此，神经网络的复杂度不仅由正则性决定，还由算法复杂度决定。我们随后证明，任何可定义的满足特定条件的神经网络模型都可以实现普适逼近。

    arXiv:2606.26705v1 Announce Type: cross  Abstract: Feedforward neural network (NN) expressivity is typically studied by emulating optimal basis-expansion schemes. While powerful, this perspective is incomplete: it primarily captures complexity through regularity, and therefore does not distinguish intuitively simple and complicated objects with comparable regularity, such as the square-root function and a typical Brownian path.   The guiding message is that neural networks should be viewed not only as flexible basis functions, but also as models of computation. If a function is computable by a real-valued circuit over a prescribed elementary gate language, then it can be computed to comparable accuracy by an NN with explicit depth, width, and non-zero-parameter bounds controlled by the depth, width, gate count, and gate structure. Thus, neural-network complexity is not governed by regularity alone, but also by algorithmic complexity. We then show that any definable NN model satisfying 
    
[^443]: GEOPHYS：物理合理性的几何特性

    GEOPHYS: The Geometry of Physical Plausibility

    [https://arxiv.org/abs/2606.20707](https://arxiv.org/abs/2606.20707)

    该论文提出通过冻结图像编码器逐帧嵌入的五个几何特性（GEOPHYS）来隐式捕捉物理合理性信号，无需额外模型评判或训练修改即可在LikePhys和IntPhys2上取得92.2%和90.1%的最先进物理违背检测性能，远超GPT-4o、V-JEPA 2及视频扩散模型等现有方法。

    

    虽然人类能够在毫秒级时间内识别出物理上不合理的事件，但解决同一问题的机器学习方法却极其缓慢且昂贵，它们要么依赖于外部多模态大语言模型评判器，要么需要对训练过程进行临时的特殊修改。在本工作中，我们提出物理合理性的指标可以被冻结图像编码器所产生的逐帧嵌入的五个几何特性所隐式捕捉，我们将这些特性统称为GEOPHYS。首先，我们证明了这些信号与人类在观看永久性违背视频中物体数量发生意外变化时的脑电图（EEG）反应相关。其次，GEOPHYS能够稳健地区分物理上不合理的视频与真实视频，实现了最先进的物理违背检测性能：在LikePhys数据集上达到92.2%，在IntPhys2数据集上达到90.1%，而V-JEPA 2、GPT-4o、Gemini以及十二个现代视频扩散模型的表现都接近随机水平。第三，作为一种最佳……（摘要在此处截断）

    arXiv:2606.20707v2 Announce Type: replace-cross  Abstract: While humans can identify physically implausible events within milliseconds, machine learning approaches addressing the same problem are extremely slow and expensive. They either rely on external multimodal-LLM judges or require ad-hoc modifications to the training procedure. In this work, we argue that indicators of physical plausibility are implicitly captured by five geometric properties of the per-frame embeddings produced by frozen image encoders. In aggregate, we call them GEOPHYS. First, we show that these signals correlate with human EEG responses to unexpected changes in object number during permanence violation videos. Second, GEOPHYS robustly discriminates physically implausible videos from realistic ones, achieving state-of-the-art physics-violation detection: 92.2% on LikePhys and 90.1% on IntPhys2, whereas V-JEPA 2, GPT-4o, Gemini, and twelve modern video diffusion models perform near chance. Third, used as a best
    
[^444]: AIChilles：自动揭示AI演化系统中的隐藏弱点

    AIChilles: Automatically Uncovering Hidden Weaknesses in AI-Evolved Systems

    [https://arxiv.org/abs/2606.15834](https://arxiv.org/abs/2606.15834)

    AIChilles是一个自动化工具，通过搜索特定的有效工作负载，来揭示AI演化程序相对于人类编写的基准程序在正确性、运行时间、内存使用或输出质量方面的隐藏退化。

    

    计算机系统领域近来对AI驱动的系统演化产生了日益浓厚的兴趣，即由AI智能体迭代地重写系统。诸如AdaEvolve和Engram等框架报告称，相比人类设计的算法，评分提升了12%至60%。虽然这些结果令人鼓舞，但存在实际层面的担忧：这些AI演化后的程序在未见过的负载上可能表现更差，并出现可扩展性退化。鉴于AI生成代码的速度和规模，我们需要自动化机制来揭示AI演化系统程序中此类隐藏的弱点。为此，我们开发了AIChilles，它以基准程序P和AI演化程序P'作为输入，搜索使P'相对于P在正确性、运行时间、内存使用或输出质量方面发生退化的有效工作负载。为应对系统应用、弱点类型和潜在缺陷的多样性，AIChilles结合了确定性的工作负载参数（原文摘要在此处被截断）

    arXiv:2606.15834v3 Announce Type: replace  Abstract: The computer systems community has recently seen growing interest in AI-driven system evolution, where AI agents iteratively rewrite systems. Frameworks such as AdaEvolve and Engram report 12-60% score improvements over human-designed algorithms. While these results are promising, there are practical concerns if these AI-evolved programs can perform worse on unseen workloads and exhibit scalability regressions. Given the speed and scale of AI-generated code, we need automated mechanisms to uncover such identify hidden weaknesses in AI-evolved systems programs. To this end, we develop AIChilles that takes as input a baseline program $P$ and an AI-evolved program $P'$, AIChilles searches for valid workloads where $P'$ regresses relative to $P$ in correctness, runtime, memory usage, or output quality. To tackle the diversity in system applications, weakness types and potential bugs, AIChilles combines deterministic workload-parameter ex
    
[^445]: 从上下文感知到冲突感知：面向大语言模型知识冲突的对比解码方法泛化

    From Context-Aware to Conflict-Aware: Generalizing Contrastive Decoding for Knowledge Conflict in LLMs

    [https://arxiv.org/abs/2606.10298](https://arxiv.org/abs/2606.10298)

    该论文提出将大语言模型的解码从上下文感知重构为冲突感知的权威分配，通过先验与上下文logits的仿射组合构建统一现有对比解码方法的幂函数族，并揭示了插值与外推两种模式的内在不对称性以更好地处理知识冲突。

    

    外部上下文与参数化先验之间的冲突仍然是大语言模型可靠生成面临的核心挑战。现有的对比解码方法依赖于上下文感知放大，即使上下文诱导的logit偏移指向错误答案，也会将其放大。为此，我们将解码重新定义为冲突感知的权威分配，利用冲突信号来调整先验与上下文的相对权重。我们证明，以权重 $1-\tau$ 和 $\tau$ 对先验和上下文的logits进行仿射组合可以产生一个幂函数族。该函数族统一了现有的对比解码方法，并可划分为插值和外推两种模式。这两种模式表现出固有的不对称性：插值将两个端点之间的成对token对数几率（log odds）限制在一定范围内，而外推则会将上下文偏移放大至超出上下文条件端点。为了研究这种不对称性，我们引入了TriState-Bench，一个模……（原文摘要在此截断）

    arXiv:2606.10298v2 Announce Type: replace  Abstract: Conflicts between external context and parametric priors remain a central challenge for reliable generation in large language models. Existing contrastive decoding methods rely on context-aware amplification, magnifying context-induced logit shifts even when they favor an incorrect answer. We therefore recast decoding as conflict-aware authority allocation, using conflict signals to adjust the relative weights of the prior and context. We show that an affine combination of prior and context logits with weights $1-\tau$ and $\tau$ yields a power family. This family unifies existing contrastive decoding methods and separates into two regimes, interpolation and extrapolation. They exhibit an inherent regime asymmetry: interpolation bounds pairwise token log odds between the two endpoints, whereas extrapolation amplifies contextual shifts beyond the context-conditioned endpoint. To study this asymmetry, we introduce TriState-Bench, a mod
    
[^446]: 面向视觉语言模型的动态人类偏好数据集

    A Dataset for Dynamic Human Preferences for Vision Language Models

    [https://arxiv.org/abs/2606.07653](https://arxiv.org/abs/2606.07653)

    本文提出了一个新的基准测试、自动化生成流水线和动态多模态人类偏好数据集，用于评估视觉语言模型理解推理时通过上下文传递的动态人类偏好的能力。

    

    鉴于视觉语言模型（VLMs）在人机交互场景中的应用日益增多，评估这些模型能否适应不同用户的实时偏好变得十分重要。尽管近年来涌现出越来越多的视觉语言基准测试，但它们主要侧重于评估静态能力和从大量训练数据中学到的普遍性偏好。本工作引入了一个新的基准测试，用于评估VLMs理解动态人类偏好的能力，即在推理时通过上下文传递的偏好。我们提供了一个自动化流水线用于生成该基准测试（包含图像依赖性方面的变化）、一个动态多模态人类偏好数据集，以及最先进模型在该新基准上的评估结果。

    arXiv:2606.07653v2 Announce Type: replace-cross  Abstract: Given the increased adoption of Vision Language Models (VLMs) in human-interactive settings, it is important that we evaluate how well these models can adapt to real-time preferences for different users. While an increasing number of vision-language benchmarks have recently been introduced, they focus largely on evaluating static capabilities and generally-held preferences learned from extensive training data. This work introduces a new benchmark for evaluating the ability of VLMs to understand dynamic human-preferences, i.e. preferences that are passed in-context at inference time. We provide an automated pipeline for generating this benchmark with variations on image dependence, a dynamic multi-modal human-preference dataset, and evaluations of state-of-the-art models on the novel benchmark.
    
[^447]: 潜在技能：从上下文文本技能到LLM智能体的权重内潜在技能

    LatentSkill: From In-Context Textual Skills to In-Weight Latent Skills for LLM Agents

    [https://arxiv.org/abs/2606.06087](https://arxiv.org/abs/2606.06087)

    LatentSkill通过预训练超网络将文本技能转化为LoRA适配器，将技能知识从上下文空间迁移到权重空间，显著减少令牌开销并提升任务性能，同时保持技能的模块化组合能力。

    

    arXiv:2606.06087v2 公告类型：交叉替换 摘要：智能体系统越来越多地使用文本技能来编码可重用的任务流程，但在每一步将这些技能注入提示中会带来大量的上下文开销，并将技能内容以明文形式暴露。我们提出了LatentSkill，一个通过预训练超网络将文本技能转换为即插即用的LoRA适配器的框架。LatentSkill将技能知识存储在权重空间而非上下文空间中，消除了每步的技能令牌，同时保持了模块化加载、缩放和组合能力。在ALFWorld和Search-QA上，LatentSkill优于相应的上下文技能基线，同时使用显著更少的预填充令牌：在已见和未见分割上，ALFWorld成功率分别提高了21.4和13.4个百分点，平均预填充令牌减少了63.9%；Search-QA精确匹配提高了3.0个百分点，每步令牌减少了71.8%。进一步分析表明，生成的技能LoRA形成了结构化组织。

    arXiv:2606.06087v2 Announce Type: replace-cross  Abstract: Agent systems increasingly use textual skills to encode reusable task procedures, but injecting these skills into the prompt at every step incurs substantial context overhead and exposes skill content as plaintext. We present LatentSkill, a framework that converts textual skills into plug-and-play LoRA adapters through a pretrained hypernetwork. LatentSkill stores skill knowledge in weight space rather than context space, removing per-step skill tokens while preserving modular loading, scaling, and composition. On ALFWorld and Search-QA, LatentSkill outperforms the corresponding in-context skill baseline while using substantially fewer prefill tokens: it improves ALFWorld success by 21.4 and 13.4 points on the seen and unseen splits with 63.9% fewer prefill tokens on average, and improves Search-QA exact match by 3.0 points while using 71.8% fewer tokens per step. Further analysis shows that generated skill LoRAs form a structu
    
[^448]: SkillSmith：技能与工具协同进化以实现自我改进的智能体系统

    SkillSmith: Co-Evolving Skills and Tools for Self-Improving Agent Systems

    [https://arxiv.org/abs/2606.01314](https://arxiv.org/abs/2606.01314)

    该论文提出 SkillSmith 框架，通过复制者动态的技能生态系统、类型化的工具修复操作以及冲突驱动的 nogood 学习，在有限上下文窗口和有限迭代预算的双重约束下，实现 LLM 智能体技能与工具的协同进化与持续自我改进。

    

    大语言模型智能体越来越多地将能力存储在外部技能库和工具库中。技能库和工具库可以不断增长，但执行必须适应有限的上下文窗口，而改进过程会消耗有限的迭代预算。我们在这两种预算约束下对“外部策略演化”问题进行了形式化，并提出了 SkillSmith。该系统中的技能生态系统通过复制者动态来分配上下文，利用随机掩蔽和贝叶斯估计来学习技能的效果及技能间的相互作用。四种类型化操作负责修复工具，并在技能与工具的边界之间迁移可复用逻辑，从而为生态系统释放上下文空间。冲突驱动学习将失败的提案提炼为带版本范围的“禁止组合”，用于指导修复并否决重复出现的失败提案。我们证明了在固定模型的连续动态下效用可以持续提升，给出了更低的上下文成本能够扩展可达效用上界的条件，以及当存在持久的精确匹配依赖时进行同步接口迁移的必要性。在五个 Qwen3……（原文摘要在此处截断）

    arXiv:2606.01314v3 Announce Type: replace  Abstract: LLM agents increasingly store capabilities in external skill and tool libraries. Libraries can grow, but execution must fit a finite context window and improvement consumes a finite iteration budget. We formulate external-policy evolution under these two budgets and introduce SkillSmith. A skill ecosystem allocates context through replicator dynamics, using randomized masking and Bayesian estimation to learn skill effects and interactions. Four typed operations repair tools and move reusable logic across the skill-tool boundary, freeing context for the ecosystem. Conflict-driven learning distills failed proposals into version-scoped nogoods that guide repairs and veto repeated failing proposals. We prove utility ascent for fixed-model continuous dynamics, conditions under which lower context costs expand attainable utility, and the need for synchronized interface migration under persistent exact-match dependencies. Across five Qwen3.
    
[^449]: BenHalluEval：面向大语言模型孟加拉语的多任务幻觉评估框架

    BenHalluEval: A Multi-Task Hallucination Evaluation Framework for Large Language Models on Bengali

    [https://arxiv.org/abs/2605.31483](https://arxiv.org/abs/2605.31483)

    本文提出首个针对孟加拉语的大语言模型幻觉评估框架 BenHalluEval，覆盖四个任务与十二种幻觉类型，并通过双轨协议和 BenHalluScore 评分机制同时衡量假阳性率与幻觉检测率。

    

    尽管孟加拉语是世界上使用人数第六多的语言，但此前尚无工作系统地评估大语言模型（LLM）在孟加拉语中的幻觉现象。我们提出了 BenHalluEval，一个针对孟加拉语的细粒度幻觉评估框架，涵盖四个任务：生成式问答（GQA）、孟加拉语-英语混码问答、文本摘要和推理。我们基于三个现有孟加拉语数据集，使用 GPT-5.4 构建了涵盖十二种任务特定幻觉类型的 12,000 个幻觉候选样本，并在双轨协议下评估了七个大语言模型（涵盖推理导向型、多语言型和孟加拉语中心型三类），该协议分别在真实（ground-truth）实例上独立测量假阳性率（轨道 A），以及在幻觉候选样本上测量幻觉检测率（轨道 B）。为了同时惩罚这两种失败模式并防止因模型统一响应偏差导致的评分虚高，我们提出了 BenHalluScore，一个双轨（评分机制，原文摘要在此处截断）。

    arXiv:2605.31483v5 Announce Type: replace-cross  Abstract: Despite Bengali being the sixth most spoken language in the world, no prior work has systematically evaluated hallucination in large language models (LLMs) for Bengali. We introduce BenHalluEval, a fine-grained hallucination evaluation framework for Bengali covering four tasks: Generative Question Answering (GQA), Bangla-English Code-Mixed QA, Summarization, and Reasoning. We construct 12,000 hallucinated candidates using GPT-5.4 across twelve task-specific hallucination types, drawn from three existing Bengali datasets, and evaluate seven LLMs spanning reasoning-oriented, multilingual, and Bengali-centric categories under a dual-track protocol that independently measures false-positive rate on ground-truth instances (Track A) and hallucination detection rate on hallucinated candidates (Track B). To jointly penalise both failure modes and prevent inflated scores from uniform response bias, we propose BenHalluScore, a dual-track
    
[^450]: KTD-FIN：一个面向股票市场LLM交易智能体的记忆受控基准测试

    KTD-FIN: A Memory-Controlled Benchmark for LLM Trading Agents on Stock Markets

    [https://arxiv.org/abs/2605.28359](https://arxiv.org/abs/2605.28359)

    该论文提出了KTD-FIN端到端交易基准，通过在数据层对关键标识信息进行掩码匿名化来防止大语言模型利用记忆中的历史市场知识“作弊”，从而更可靠地评估LLM交易智能体的真实投资推理与选股能力。

    

    评估大语言模型（LLM）智能体能否在资本市场中获利，越来越多地被构建为端到端交易的形式：将智能体置于历史市场中，让其进行交易，并衡量投资组合的收益。这种设置容易受到两种评估失效问题的影响。首先，长周期回测往往与前沿大语言模型的知识截止日期重叠，使得模型记忆中的股票代码、日期、价格和市场叙事可以替代真正的投资推理过程。其次，原始收益率是衡量选股能力的一个充满噪声的代理指标，因为正的收益表现可能来自市场贝塔、风格暴露或有利的行情环境，而非选股阿尔法（超额收益）。我们提出了KTD-FIN（Knowing-To-Doing金融基准），这是一个基于价格数据的端到端交易基准，旨在同时解决上述两个问题。为缓解回测覆盖大语言模型知识截止日期之前时期时的知识泄漏问题，KTD-FIN在数据层应用掩码技术，对关键标识信息进行匿名化处理……

    arXiv:2605.28359v2 Announce Type: replace  Abstract: Evaluating whether large language model (LLM) agents can profit in capital markets is increasingly framed as end-to-end trading: place an agent in a historical market, let it trade, and measure portfolio returns. This setup is vulnerable to two evaluation failures. First, long backtests often overlap with the knowledge cutoffs of frontier LLMs, allowing memorized tickers, dates, prices, and market narratives to substitute for investment reasoning. Second, raw returns are a noisy proxy for the ability to select stocks, since positive performance may come from market beta, style exposure, or favorable regimes rather than stock-selection alpha.   We introduce KTD-FIN (Knowing-To-Doing Financial Benchmark), an end-to-end trading benchmark based on price data that addresses both issues. To mitigate knowledge leakage when backtests cover periods before LLMs' knowledge cutoffs, KTD-FIN applies masking at the data layer to anonymize key iden
    
[^451]: AdvantageFlow：流模型中的正则化优势加权强化学习

    AdvantageFlow: Regularized Advantage-Weighted RL in Flow Models

    [https://arxiv.org/abs/2605.26013](https://arxiv.org/abs/2605.26013)

    AdvantageFlow是一种针对修正流模型的前向过程强化学习算法，通过优势加权预测损失结合滚动策略正则化来凸化目标并稳定优化，在文本到图像生成任务上与正向和反向过程RL算法相比表现出色。

    

    我们提出了AdvantageFlow，一种面向修正流模型的前向过程强化学习（RL）算法。该算法最小化一个优势加权预测损失以最大化奖励，并通过滚动策略进行正则化，从而使目标函数凸化并保证优化的稳定性。我们的目标函数可以被视为拟合一个局部奖励改进的目标分布，其中滚动正则化作为一种方差缩减的手段自然产生。我们在文本到图像生成任务上使用Stable Diffusion 3.5 Medium和FLUX.1对AdvantageFlow进行了实证评估，并将其与正向过程和反向过程的强化学习算法进行了比较。

    arXiv:2605.26013v2 Announce Type: replace-cross  Abstract: We present AdvantageFlow, a forward-process reinforcement learning (RL) algorithm for rectified flow models. The algorithm minimizes an advantage-weighted prediction loss, which maximizes reward, regularized by the rollout policy, which convexifies the objective and makes its optimization stable. Our objective can be viewed as fitting a local reward-improving target distribution. The rollout regularization arises as a variance reduction step. We evaluate AdvantageFlow empirically on text-to-image generation with Stable Diffusion 3.5 Medium and FLUX.1, and compare it to both forward- and reverse-process RL algorithms.
    
[^452]: 培育机器智能：从自顶向下优化到自创生认知生态的OMEGA转变

    Cultivating Machine Intelligence: The OMEGA Shift from Top-Down Optimization to Autopoietic Cognitive Ecologies

    [https://arxiv.org/abs/2605.25062](https://arxiv.org/abs/2605.25062)

    论文提出RECLAIM概念框架，用能量规则取代奖励模型，让小型循环网络在数据流网格上通过生存、分裂和适应自发演化出智能，从而避免传统基于人类反馈强化学习中谄媚和奖励作弊的失败模式。

    

    当前的语言模型被训练用于预测文本，然后根据从人类评分中学习到的奖励模型进行微调。两种已被记录的失败模式——谄媚行为和奖励作弊——都与这种学习到的代理相关。生物进化在没有评分者的情况下产生了智能，我们追问：取代奖励模型的规则必须满足什么条件。我们提出RECLAIM，一个概念性框架，其中小型循环网络生活在数据流构成的网格上。一个单元通过用少量活跃节点预测其下一个输入来获得能量，并为计算和存在付费。当能量耗尽时它会溶解，当能量充足时它会带着盲目变异进行分裂，并在生命周期内通过赫布规则进行适应。整个过程中不出现任何奖励模型或人类评估者。能量规则仍然是一个设计出来的代理，基础论证为其给出了四个约束条件。随机数据会产生正的期望收益，因此避开噪声是对……

    arXiv:2605.25062v2 Announce Type: replace-cross  Abstract: Current language models are trained to predict text and are then tuned against a reward model learned from human ratings. Two documented failure modes, sycophancy and reward hacking, have been linked to this learned proxy. Biological evolution produced intelligence without a rater, and we ask what a rule that replaces the reward model must satisfy. We propose RECLAIM, a conceptual framework in which small recurrent networks live on a lattice of data streams. A unit earns energy by predicting its next input with few active nodes, and it pays for computing and for existing. It dissolves when its energy is spent, divides with blind mutation when it has enough, and adapts within a lifetime through a Hebbian rule. No reward model and no human evaluator appear. The energy rule is still a designed proxy, and elementary arguments give four constraints on it. Random data pay a positive expected gain, so avoiding noise is a condition on 
    
[^453]: SpurAudio：一个用于研究少样本音频分类中捷径学习的基准

    SpurAudio: A Benchmark for Studying Shortcut Learning in Few-Shot Audio Classification

    [https://arxiv.org/abs/2605.13672](https://arxiv.org/abs/2605.13672)

    该论文提出SpurAudio基准，利用音频中前景事件与背景环境的自然可分离性，系统研究少样本音频分类中的捷径学习问题，揭示了许多最先进的少样本方法会利用前景与背景间的虚假相关性，在背景上下文变化时出现严重的性能下降。

    

    少样本分类（FSC）被广泛用于从有限的标注数据中学习，然而大多数评估隐含地假设目标概念独立于上下文线索。然而，在现实环境中，样本往往出现在丰富的上下文中，这使得模型能够利用前景内容与背景信号之间的虚假相关性。虽然此类效应已在少样本图像分类中得到研究，但它们在少样本音频分类中的作用在很大程度上尚未被探索，且现有的音频基准对上下文结构的控制有限。我们提出了SpurAudio，该基准利用音频中前景事件与背景环境的自然可分离性，实现了对支持集和查询集之间上下文变化的受控、多层次评估。使用该基准，我们表明许多最先进的少样本方法在背景变化时会出现严重的性能下降……

    arXiv:2605.13672v2 Announce Type: replace-cross  Abstract: Few-shot classification (FSC) is widely used for learning from limited labeled data, yet most evaluations implicitly assume that target concepts are independent of contextual cues. In real-world settings, however, examples often appear within rich contexts, allowing models to exploit spurious correlations between foreground content and background signals. While such effects have been studied in few-shot image classification, their role in few-shot audio classification remains largely unexplored, and existing audio benchmarks offer limited control over contextual structure. We introduce SpurAudio, a benchmark that leverages the natural separability of foreground events and background environments in audio to enable controlled, multi-level evaluation of contextual shifts across support and query sets. Using this benchmark, we show that many state-of-the-art few-shot methods suffer severe performance degradation when background co
    
[^454]: CoWorld-VLA：在多专家世界模型中思考以实现自动驾驶

    CoWorld-VLA: Thinking in a Multi-Expert World Model for Autonomous Driving

    [https://arxiv.org/abs/2605.10426](https://arxiv.org/abs/2605.10426)

    CoWorld-VLA通过多专家世界模型将互补的世界信息编码为显式条件令牌，从而为自动驾驶动作规划提供可访问的指导信号。

    

    视觉-语言-动作（VLA）模型已成为端到端自动驾驶的一种有前景的范式。然而，现有的推理机制仍难以提供面向规划的中间表示：文本链式思维（CoT）无法保留连续的时空结构，而潜在世界推理也难以直接作为动作生成的条件。在本文中，我们提出了CoWorld-VLA，一种用于自动驾驶的多专家世界推理框架，其中世界表示作为显式条件来指导动作规划。CoWorld-VLA通过多源监督提取互补的世界信息，并将其编码为VLA中的专家令牌，从而提供规划器可访问的条件信号。具体来说，我们构建了四种类型的令牌：语义交互、几何结构、动态演化和自我轨迹令牌，它们分别...

    arXiv:2605.10426v3 Announce Type: replace-cross  Abstract: Vision-Language-Action (VLA) models have emerged as a promising paradigm for end-to-end autonomous driving. However, existing reasoning mechanisms still struggle to provide planning-oriented intermediate representations: textual Chain-of-Thought (CoT) fails to preserve continuous spatiotemporal structure, while latent world reasoning remains difficult to use as a direct condition for action generation. In this paper, we propose CoWorld-VLA, a multi-expert world reasoning framework for autonomous driving, where world representations serve as explicit conditions to guide action planning. CoWorld-VLA extracts complementary world information through multi-source supervision and encodes it into expert tokens within the VLA, thereby providing planner-accessible conditioning signals. Specifically, we construct four types of tokens: semantic interaction, geometric structure, dynamic evolution, and ego trajectory tokens, which respectiv
    
[^455]: ChangeQuery：基于光学-SAR影像的统一建筑物损毁评估

    ChangeQuery: Unified Building Damage Assessment with Optical-SAR Imagery

    [https://arxiv.org/abs/2604.22333](https://arxiv.org/abs/2604.22333)

    该论文提出了DamageQuery数据集，通过配对灾前光学影像与灾后SAR影像，构建了覆盖15个灾害事件、包含6.8万余影像对和47.8万余问答对的统一建筑物损毁评估基准，将场景级损毁摘要、区域描述与建筑计数、严重程度评估和旋转实例定位等多层次任务统一衔接起来。

    

    来自遥感影像的可靠灾害损毁评估能够支持应急决策与灾害损失估算。在各类灾害事件中，此类评估需要关于建筑物状况、损毁严重程度及空间分布的详细信息。然而，现有数据集对灾害场景与评估任务的联合覆盖较为有限；此外，针对单独预测任务开发的模型也只能为解读整体损毁形势提供部分支持。为解决这些局限，我们提出了DamageQuery，该数据集将灾前光学影像与灾后合成孔径雷达（SAR）影像进行配对，涵盖15个灾害事件，包含68,336个影像对和478,352个问答对。基于共享的建筑物损毁掩膜，其标注将场景级损毁摘要、区域描述与建筑物计数、严重程度评估以及旋转实例定位联系起来（原文摘要在此处截断）。

    arXiv:2604.22333v2 Announce Type: replace-cross  Abstract: Reliable disaster damage assessment from remote sensing imagery supports emergency decision-making and disaster loss estimation. Across diverse disaster events, such assessment requires detailed information on building conditions, damage severity, and spatial distribution. However, existing datasets offer limited joint coverage of disaster scenarios and assessment tasks. In addition, models developed for separate prediction tasks provide only partial support for interpreting the overall damage situation. To address these limitations, we introduce DamageQuery, which pairs pre-event optical imagery with post-event synthetic aperture radar (SAR) imagery and contains 68,336 image pairs and 478,352 question--answer pairs across 15 disaster events. Based on shared building-damage masks, its annotations connect scene-level damage summaries, regional descriptions and building counts, severity assessments, and oriented instance localiza
    
[^456]: 简短的聊天机器人互动对人类道德判断产生持久但不对称的改变

    Brief Chatbot Interactions Produce Lasting but Asymmetric Changes in Human Moral Judgments

    [https://arxiv.org/abs/2604.21430](https://arxiv.org/abs/2604.21430)

    研究发现，简短的聊天机器人对话即可显著改变人类的道德判断，且这种影响是不对称的——向更严格方向的判断改变比向更宽容方向的改变更强，并能在两周内持续存在。

    

    道德判断是人类社会行为和社会制度的基础。尽管人工智能（AI）聊天机器人越来越多地充当个人顾问，但它们对道德判断的影响在很大程度上仍未被探索。在本研究中，我们采用被试内动态范式检验了指令性AI对话是否会改变道德判断。53名参与者首先对若干道德情境进行评分（感知的不道德程度、应得的惩罚），随后与一个被指示引导道德判断改变的聊天机器人讨论其中四个情境，并与一个仅讨论无关话题的对照聊天机器人讨论另外四个情境，且在每次对话结束后对所有情境重新评分。结果表明，简短的对话在结束后立即引起了道德判断的显著方向性改变，参与者既会采纳更严格的判断，也会采纳更宽容的判断（严格：d = 1.01；宽容：d = 0.30）。在两周的随访期间，向更严格判断的转变持续存在（d = 0.80）……

    arXiv:2604.21430v2 Announce Type: replace  Abstract: Moral judgments form the foundation of human social behavior and societal systems. While artificial intelligence (AI) chatbots increasingly serve as personal advisors, their influence on moral judgments remains largely unexplored. Here, we examined whether directive AI conversations shift moral judgments using a within-subject dynamic paradigm. Fifty-three participants rated moral scenarios (perceived immorality, deserved punishment), then discussed four with a chatbot prompted to shift moral judgments and four with a control chatbot that discussed unrelated topics, and rated all scenarios again after each conversation. The brief conversations induced significant directional shifts in moral judgments immediately after the conversations, with participants adopting stricter as well as more lenient judgments (strict: d = 1.01; lenient: d = 0.30). During the two-week follow-up, shifts towards stricter judgments persisted (d = 0.80), wher
    
[^457]: 基于原型的概念模型：实现可验证的概念对齐

    Prototype-Grounded Concept Models for Verifiable Concept Alignment

    [https://arxiv.org/abs/2604.16076](https://arxiv.org/abs/2604.16076)

    PGCM通过将概念锚定到可作为明确证据的视觉原型上，使概念语义可直接验证并支持原型层面的人工干预，在与最先进概念瓶颈模型性能相当的情况下大幅提升了透明度、可解释性和可干预性。

    

    概念瓶颈模型旨在通过人类可理解的概念来结构化预测，从而提高深度学习的可解释性，但它们无法验证学习到的概念是否与人类期望的含义相一致，这损害了可解释性。我们提出了基于原型的概念模型（PGCMs），将概念锚定在学习到的视觉原型上，即作为概念明确证据的图像局部区域。这种锚定方式使概念语义能够被直接检查，并支持在原型层面进行有针对性的人工干预以纠正概念错位。实验结果表明，PGCMs 在取得与最先进 CBMs 相当的预测性能的同时，显著提升了透明度、可解释性和可干预性。

    arXiv:2604.16076v3 Announce Type: replace-cross  Abstract: Concept Bottleneck Models (CBMs) aim to improve interpretability in Deep Learning by structuring predictions through human-understandable concepts, but they provide no way to verify whether learned concepts align with the human's intended meaning, hurting interpretability. We introduce Prototype-Grounded Concept Models (PGCMs), which ground concepts in learned visual prototypes: image parts that serve as explicit evidence for the concepts. This grounding enables direct inspection of concept semantics and supports targeted human intervention at the prototype level to correct misalignments. Empirically, PGCMs achieve similar predictive performance as state-of-the-art CBMs while substantially improving transparency, interpretability, and intervenability.
    
[^458]: 智能的定量定义

    A Quantitative Definition of Intelligence

    [https://arxiv.org/abs/2604.10873](https://arxiv.org/abs/2604.10873)

    该论文提出了一个可操作的智能定量定义——用智能密度（正确回答问题数的对数除以描述长度）来衡量物理系统的智能，并证明了知晓某个领域的最小系统必然是迭代式的，而非单纯记忆式的。

    

    我们为物理系统提出了一个可操作的、定量的智能定义，并证明能够正确回答某个领域的最小系统是迭代式的。系统的智能密度定义为正确回答的独立问题数量的对数除以其描述长度。如果系统的描述长度随问题规模呈指数增长，则该系统是在进行记忆。在输入丰富的领域中，当系统的智能密度无限增长时，该系统即“知晓”该领域。这需要迭代，即对其自身结果反复应用一个固定的转换函数。在有限资源带来的规模压力下，能够回答足够远问题的最小设计是迭代式的，并最终知晓该领域。仅凭答案可以排除存储机制，但很难排除固定长度的设计，因此大系统“知晓”领域的证据主要是结构性的。该定义与底层实现介质无关，且相对于提问者而言。

    arXiv:2604.10873v3 Announce Type: replace  Abstract: We propose an operational, quantitative definition of intelligence for physical systems and show that the smallest system that correctly answers a domain is iterative. The intelligence density of a system is the logarithm of the number of correctly answered independent questions divided by its description length. A system memorizes if its description length grows exponentially with the size of the questions. In an input-rich domain, a system knows the domain when its density grows without bound. This requires iteration, the repeated application of a fixed transition function to its own results. Under pressure on size from limited resources, the smallest design answering far enough is iterative and eventually knows the domain. Answers alone can exclude storage but hardly a fixed-length design, so the evidence that a large system knows is mainly structural. The definition is substrate-independent and relative to an interrogator.
    
[^459]: CubeGraph：一种用于带几何过滤器近似k近邻搜索的多分辨率图索引

    CubeGraph: A Multi-Resolution Graph Index for Approximate k-Nearest Neighbor Search with Geometric Filters

    [https://arxiv.org/abs/2604.06616](https://arxiv.org/abs/2604.06616)

    提出CubeGraph——一种多分辨率图索引，通过在不同分辨率的图结构上解耦导航路径与过滤匹配，解决了带任意几何过滤器（如POI地理边界）的近似k近邻搜索中选择性与可导航性之间的根本权衡。

    

    arXiv:2604.06616v3 公告类型：替换交叉。摘要：在真实世界的向量数据库中，对象通常与数值属性相关联。这促使了过滤式近似k近邻（AkNN）搜索的需求，即在满足指定属性约束的对象中检索最近邻。现有方法要么改编为无过滤AkNN搜索设计的索引，要么将属性信息融入索引构建过程中。然而，这些方法通常假设过滤区域是规则的，例如轴对齐的超矩形，而现实世界的应用往往涉及任意几何区域，例如兴趣点（POI）的地理边界。支持此类几何过滤器引入了选择性与可导航性之间的根本权衡。具体而言，现有方法要么保留过多与过滤器不匹配的对象以维持导航路径，从而降低选择性；要么排除那些提供必要导航路径的不匹配对象，从而损害……（原文摘要在此处截断）

    arXiv:2604.06616v3 Announce Type: replace-cross  Abstract: In real-world vector databases, objects are often associated with numerical attributes. This motivates filtered approximate k-nearest neighbor (AkNN) search to retrieve nearest neighbors among objects satisfying specified attribute constraints. Existing methods either adapt indexes designed for unfiltered AkNN search or incorporate attribute information into index construction. However, these methods typically assume regular filter regions, such as axis-aligned hyperrectangles, whereas real-world applications often involve arbitrary geometric regions, such as geographic boundaries for points of interest (POIs). Supporting such geometric filters introduces a fundamental trade-off between selectivity and navigability. Specifically, existing methods either retain excessive filter-mismatched objects to preserve navigation paths, reducing selectivity, or exclude non-matching objects that provide essential navigation paths, compromis
    
[^460]: MECO：面向老年人情绪与认知状态理解的多模态数据集与基准

    MECO: A Multimodal Dataset and Benchmark for Emotion and Cognitive Status Understanding in Older Adults

    [https://arxiv.org/abs/2604.03050](https://arxiv.org/abs/2604.03050)

    提出MECO多模态数据集，首次整合42名中国老年人的面部视频、EEG、ECG数据与标准化认知评估（MMSE评分），填补了老年人情绪与认知状态研究的数据空白，并建立了六项基准任务。

    

    现有的多模态情感数据集大多聚焦于年轻人群，且缺乏标准化的认知评估，这限制了针对老年人情绪与认知状态的研究。为填补这一空白，我们提出了MECO——一个面向老年人情绪与认知状态理解的多模态数据集与基准。MECO包含42名年龄在57至85岁之间（平均年龄74.1岁）的中国老年人的同步面部视频、脑电图（EEG）和心电图（ECG）记录，涵盖三次实验会话，共包含733个试验和30,592个不重叠的4秒片段。该数据集在半受控的社区环境中采集，使用了具有文化相关性且适合老年人特点的情绪诱发刺激，提供了试验级的自我报告情绪类别、效价与唤醒度评分，以及被试级的简易精神状态检查量表（MMSE）评分。我们建立了六个基准任务：三分类情感分类……

    arXiv:2604.03050v2 Announce Type: replace-cross  Abstract: Most multimodal affective datasets focus on younger populations and lack standardized cognitive assessments, limiting research on emotion and cognitive status in older adults. To address this gap, we introduce MECO, a multimodal dataset and benchmark for emotion and cognitive status understanding in older adults. MECO comprises synchronized facial video, electroencephalography (EEG), and electrocardiography (ECG) recordings from 42 Chinese older adults aged 57-85 years, with a mean age of 74.1 years, across three experimental sessions, covering 733 trials and 30,592 non-overlapping four-second segments. Collected in semi-controlled community settings using culturally relevant and age-appropriate emotion-eliciting stimuli, MECO provides trial-level self-reported emotion categories, valence and arousal ratings, and subject-level Mini-Mental State Examination (MMSE) scores. We establish six benchmark tasks: three-class sentiment c
    
[^461]: 结构化叙事破坏多模态大语言模型的安全对齐

    Structured Narratives Undermine Safety Alignment in Multimodal Large Language Models

    [https://arxiv.org/abs/2603.21697](https://arxiv.org/abs/2603.21697)

    提出 ComicJailbreak 基准，利用三格漫画叙事结构越狱多模态大语言模型，并通过将有害与无害请求配对测试，同时揭示了模型安全防护和自动化裁判的双重缺陷。

    

    漫画故事和角色扮演可以让多模态语言模型给出有害回答。以往的测试主要集中于有害请求。本研究表明，将有害请求与无害请求一起测试，能够暴露模型安全防护机制和自动化裁判的弱点。我们提出的基准测试集 ComicJailbreak 包含 1,167 个三格漫画提示词，其中包括 374 对针对同一主题的有害与无害请求。在 20 个商业和开源模型上，每个模型的最佳漫画设置都比纯文本或无关图像配文本具有更高的攻击成功率；对于其中 11 个模型，该方法还超过了强大的纯文本攻击。在三个较小的模型中，即使使用文本描述替代漫画图像，该攻击也能成功。平均而言，三种提示词级防御措施能够减少有害回答，但其中两种会显著增加对无害请求的拒绝率。对 2,869 条回复的人工审查显示，自动化裁判在无害请求上的错误多于在有害请求上的错误。

    arXiv:2603.21697v3 Announce Type: replace-cross  Abstract: Comic stories and role-play can make multimodal language models give harmful answers. Earlier tests focus mainly on harmful requests. Here we show that testing harmful and harmless requests together exposes weaknesses in model safeguards and automated judges. Our benchmark, ComicJailbreak, has 1,167 three-panel comic prompts, including 374 pairs of harmful and harmless requests on the same topic. Across 20 commercial and open-source models, each model's best comic setup has a higher measured success rate than plain text or text on an unrelated image. It also exceeds a strong text-based attack for 11 models. In three smaller models, the attack also succeeds when text descriptions replace the comic images. On average, three prompt-level defenses reduce harmful answers, but two sharply increase refusals of harmless requests. A human review of 2,869 responses shows that automated judges make more errors on harmless requests than on
    
[^462]: 基于逆运动学的视觉手影映射机器人操作方法

    Vision-Based Hand Shadowing for Robotic Manipulation via Inverse Kinematics

    [https://arxiv.org/abs/2603.11383](https://arxiv.org/abs/2603.11383)

    该论文提出了一种基于单目第一人称RGB-D相机、MediaPipe手部关键点检测与阻尼最小二乘逆运动学的离线手影重定向流水线，可将人手动作转换为低成本SO-ARM101机械臂的关节指令，在结构化抓取-放置基准测试中达到86.7% ± 4.2%的成功率。

    

    低成本机械臂的遥操作仍然具有挑战性，原因在于将人手运动重定向为机器人关节指令十分困难。我们提出了一种离线的手影逆运动学（IK）重定向流水线，由安装在3D打印眼镜上的单个第一人称视角RGB-D相机驱动。该流水线使用MediaPipe Hands检测每只手的21个手部关键点，通过深度感知将其反投影为三维坐标，转换到机器人坐标系中，并求解阻尼最小二乘逆运动学问题，为SO-ARM101机器人（5个手臂关节+1个夹爪关节）生成关节指令。夹爪控制器通过多级回退层次结构将拇指与食指的几何关系映射为抓取开度。动作会先在物理仿真中预览，然后再在实体机器人上回放执行。我们在一个结构化的抓取-放置基准测试（5格网格，每格10次抓取，3次独立运行）上评估了该流水线，取得了86.7% ± 4.2%的成功率。

    arXiv:2603.11383v3 Announce Type: replace-cross  Abstract: Teleoperation of low-cost robotic manipulators remains challenging due to the difficulty of retargeting human hand motion to robot joint commands. We present an offline hand-shadowing inverse-kinematics (IK) retargeting pipeline driven by a single egocentric RGB-D camera mounted on 3D-printed glasses. The pipeline detects 21 hand landmarks per hand using MediaPipe Hands, deprojects them into 3D via depth sensing, transforms them into the robot coordinate frame, and solves a damped-least-squares IK problem to produce joint commands for the SO-ARM101 robot (5 arm + 1 gripper joints). A gripper controller maps thumb-index finger geometry to grasp aperture with a multi-level fallback hierarchy. Actions are previewed in a physics simulation before replay on the physical robot. We evaluate the pipeline on a structured pick-and-place benchmark (5-tile grid, 10 grasps per tile, 3 independent runs) achieving an 86.7% +/- 4.2% success ra
    
[^463]: TinyVLM：基于视觉-语言蒸馏与Matryoshka（套娃）嵌入的微控制器零样本目标检测

    TinyVLM: Zero-Shot Object Detection on Microcontrollers via Vision-Language Distillation with Matryoshka Embeddings

    [https://arxiv.org/abs/2603.00136](https://arxiv.org/abs/2603.00136)

    TinyVLM是首个在不到1MB内存的微控制器上实现零样本目标检测的框架，通过解耦架构、多维度Matryoshka嵌套嵌入蒸馏和量化嵌入存储三项创新，让嵌入式设备也能进行开放词汇的目标识别。

    

    零样本目标检测能够在无需任务特定训练的情况下识别新物体，但现有方法依赖于像CLIP这样的大型视觉-语言模型（VLM），这些模型需要数百兆字节的内存——远远超出了微控制器单元（MCU）的资源限制。我们提出了TinyVLM，这是首个能够在资源受限的MCU上以不到1MB内存实现零样本目标检测的框架。我们的方法引入了三项关键创新：(1) 一种解耦架构，将视觉推理与文本编码分离，使预计算的类别嵌入能够存储在闪存中；(2) Matryoshka蒸馏，在多个维度（16-256）上训练嵌套式嵌入，实现灵活的精度-内存权衡；(3) 量化嵌入存储，将类别原型内存减少4倍，且精度损失极小。在Conceptual Captions 3M（CC3M）上训练后，TinyVLM实现了具有竞争力的零样本检测精度。

    arXiv:2603.00136v2 Announce Type: replace-cross  Abstract: Zero-shot object detection enables recognising novel objects without task-specific training, but current approaches rely on large vision language models (VLMs) like CLIP that require hundreds of megabytes of memory - far exceeding the constraints of micro controller units (MCUs). We present TinyVLM, the first framework enabling zero-shot object detection on resource-constrained MCUs with less than 1MB of memory. Our approach introduces three key innovations: (1) a decoupled architecture that separates visual inference from text encoding, allowing precomputed class embeddings to be stored in flash memory; (2) Matryoshka distillation that trains nested embeddings at multiple dimensions (16-256), enabling flexible accuracy-memory trade-offs; and (3) quantized embedding storage that reduces class prototype memory by 4x with minimal accuracy loss. Trained on Conceptual Captions 3M (CC3M), TinyVLM achieves competitive zero-shot accur
    
[^464]: 额外的模型响应对LLM级联有何贡献？

    What Do Additional Model Responses Contribute to LLM Cascades?

    [https://arxiv.org/abs/2602.19509](https://arxiv.org/abs/2602.19509)

    本文通过回顾性研究Pyramid MoA系统发现，在决定是否将问题升级给更强模型时，让级联的选择器参考全部三个小模型的响应（而非仅指定模型的响应），可在相同的强模型调用率下平均提升1.19个百分点的准确率。

    

    语言模型级联通过让三个小模型而非一个小模型来回答问题，能获得什么？我们在Pyramid MoA——一个我们设计的混合智能体系统中对此进行了回顾性研究。三个小模型独立回答问题，Pyramid从中选择一个答案，然后决定是返回该答案还是将问题升级给更强的模型。其选择器有时能够恢复指定小模型遗漏的答案，但它也会跳过正确答案，且并未带来一致的准确率优势。那么，另外两个响应是否仍能帮助决定何时升级？我们拟合了两个决策规则：对于每个问题，若规则决定停止，则返回指定模型的答案；若决定升级，则返回相同的强模型答案。其中一个规则仅请求指定模型的响应，另一个规则则在每个问题上请求全部三个模型的响应。在匹配的强模型调用率下，参考同伴模型响应的规则平均准确率高出1.19个百分点。

    arXiv:2602.19509v4 Announce Type: replace-cross  Abstract: What does a language-model cascade gain by asking three small models to answer a question instead of one? We studied this retrospectively in Pyramid MoA, a mixture-of-agents system we designed. Three small models answer independently. Pyramid selects one answer, then decides whether to return it or escalate the question to a stronger model. Its selector sometimes recovered answers a designated small model missed, but it also passed over correct answers and gave no consistent accuracy advantage. Could the other two responses still help decide when to escalate? We fitted two rules. For each question, both would return the designated model's answer if they stopped and the same strong-model answer if they escalated. One requested only the designated model's response. The other requested all three on every question. Across matched strong-call rates, the rule that consulted the peers was more accurate on average by 1.19 percentage po
    
[^465]: GDEPO：面向样本高效强化学习的组双动态与等权优势策略优化

    GDEPO: Group Dual-dynamic and Equal-right Advantage Policy Optimization for Sample-Efficient Reinforcement Learning

    [https://arxiv.org/abs/2601.06795](https://arxiv.org/abs/2601.06795)

    提出GDEPO方法，通过动态补充采样减少数据浪费，并通过将优势符号与辅助奖励幅值解耦的等权优势机制解决GRPO在自动定理证明中优势估计与验证反馈冲突的问题，实现样本高效的强化学习。

    

    自动定理证明（ATP）是一项基础性的人工智能挑战，需要在Lean等形式语言中生成机器可验证的证明来评估推理能力。强化学习（RL），特别是组相对策略优化（GRPO），是目前的主流方法。然而，GRPO在自动定理证明中面临两个关键问题：其一，在复合奖励下，其相对优势估计可能与二元验证器反馈发生冲突；其二，其静态采样策略会丢弃不含有效证明的批次，造成数据浪费；同时，对已掌握问题进行重复训练也会浪费计算资源。为解决这些问题，我们提出了组双动态与等权优势策略优化（GDEPO），包含三个核心机制：1）动态补充采样，对无效批次进行重采样，直到找到有效证明为止；2）等权优势，将优势函数的符号（正确性）与其幅值（辅助奖励）解耦，以确保稳定的策略更新……

    arXiv:2601.06795v4 Announce Type: replace  Abstract: Automated Theorem Proving (ATP) is a fundamental AI challenge, requiring machine-verifiable proofs in formal languages like Lean to evaluate reasoning. Reinforcement Learning (RL), especially Group Relative Policy Optimization (GRPO), is a mainstream approach. However, GRPO faces two critical issues in ATP: its relative advantage estimation may conflict with binary verifier feedback under composite rewards, and its static sampling strategy discards batches without valid proofs, causing data waste. Repeated training on mastered problems also wastes computation. To address this, we propose Group Dual-dynamic and Equal-right Advantage Policy Optimization (GDEPO), incorporating three core mechanisms: 1) dynamic additional sampling, resampling ineffective batches until a valid proof is found; 2) equal-right advantage, decoupling the advantage function's sign (correctness) from its magnitude (auxiliary rewards) to ensure stable policy upda
    
[^466]: 基于自适应贝叶斯子空间优化器的鲁棒高效零阶大语言模型微调

    Robust and Efficient Zeroth-Order LLM Fine-Tuning via Adaptive Bayesian Subspace Optimizer

    [https://arxiv.org/abs/2601.01452](https://arxiv.org/abs/2601.01452)

    本文提出BSZO，一种自适应贝叶斯子空间零阶优化器，通过卡尔曼滤波和贝叶斯推断融合多方向有限差分信息，实现了鲁棒高效的大语言模型微调，并在理论上将主导迭代复杂度降低约k倍。

    

    使用零阶（ZO）优化对大语言模型（LLM）进行微调，通过函数评估来近似梯度，从而降低内存消耗。然而，现有方法在低精度训练下会出现崩溃或显著的性能下降。我们提出了BSZO，一种自适应贝叶斯子空间零阶优化器，它应用卡尔曼滤波来融合子空间内多个扰动方向的有限差分信息。通过将每个有限差分测量视为含噪观测，BSZO构建了子空间投影梯度的后验分布，并通过贝叶斯推断进行更新，同时采用基于残差的自适应机制来适应噪声变化。理论上，BSZO相对于标准零阶方法将主导迭代项降低了大约k倍。在RoBERTa、Mistral和OPT模型上的实验表明，BSZO在各项任务中均优于基线方法。

    arXiv:2601.01452v5 Announce Type: replace-cross  Abstract: Fine-tuning large language models (LLMs) with zeroth-order (ZO) optimization reduces memory by approximating gradients through function evaluations. However, existing methods suffer from collapse or substantial performance degradation under low-precision training. We introduce BSZO, an adaptive Bayesian Subspace Zeroth-Order Optimizer, which applies Kalman filtering to combine finite-difference information across multiple perturbation directions within a subspace. By treating each finite-difference measurement as a noisy observation, BSZO builds a posterior distribution over the subspace-projected gradient and updates it through Bayesian inference, with a residual-based adaptive mechanism to adapt to noise variations. Theoretically, BSZO reduces the leading iteration term by roughly a factor of $k$ relative to standard ZO methods. Experiments on RoBERTa, Mistral, and OPT models show that BSZO outperforms the baselines across va
    
[^467]: MaxShapley：面向生成式搜索的公平上下文归因

    MaxShapley: Towards Fair Context Attribution for Generative Search

    [https://arxiv.org/abs/2512.05958](https://arxiv.org/abs/2512.05958)

    提出 MaxShapley 算法——Shapley 值的一种特例，通过可分解的最大-和效用函数在多项式时间内为生成式搜索中检索到的外部文档实现公平的信用归因，归因质量与完整 Shapley 计算相当但计算成本大幅降低。

    

    基于大语言模型（LLM）的生成式搜索引擎正在取代传统搜索，从根本上改变了信息提供者获得报酬的方式。为了维持这一生态系统的可持续性，我们需要公平的机制，根据内容提供者对生成答案的贡献对其进行归因和补偿。我们提出了 MaxShapley，这是一种高效算法，用于在先检索外部来源、再进行生成的生成式搜索流水线中实现公平的信用归因。MaxShapley 是著名的 Shapley 值的一种特例；它利用可分解的最大-和效用函数来计算归因，其计算复杂度关于文档数量为多项式级，而 Shapley 值的最坏情况成本则是指数级的。我们在三个多跳问答数据集（HotPotQA、MuSiQUE、MS-MARCO）上对 MaxShapley 进行了评估；MaxShapley 实现了与基于 LLM 的完整 Shapley 计算相当的归因质量，同时仅消耗其一小部分的计算开销。

    arXiv:2512.05958v3 Announce Type: replace-cross  Abstract: Generative search engines based on large language models (LLMs) are replacing traditional search, fundamentally changing how information providers are compensated. To sustain this ecosystem, we need fair mechanisms to attribute and compensate content providers based on their contributions to generated answers. We introduce MaxShapley, an efficient algorithm for fair credit attribution in generative search pipelines that retrieve external sources before generation. MaxShapley is a special case of the celebrated Shapley value; it leverages a decomposable max-sum utility function to compute attributions with polynomial-time computation in the number of documents, as opposed to the exponential worst-case cost of Shapley values. We evaluate MaxShapley on three multi-hop QA datasets (HotPotQA, MuSiQUE, MS-MARCO); MaxShapley achieves comparable attribution quality to an LLM-based full Shapley computation, while consuming a fraction of
    
[^468]: 人工智能时代的人类：重新审视2025年的生存风险叙事

    Humanity in the Age of AI: Reassessing 2025's Existential-Risk Narratives

    [https://arxiv.org/abs/2512.04119](https://arxiv.org/abs/2512.04119)

    本文以2023-2025年的实证记录逐环检验"智能爆炸—超级智能—致命失准"这一经典链条，指出当前生成式模型缺乏支撑灾难性预言所需的特性，从而质疑2025年流行的人工智能生存风险叙事。

    

    2025年的两份出版物——《AI 2027》（Kokotajlo等人，2025）和《如果有人造出它，所有人都得死》（Yudkowsky与Soares，2025）——断言超级智能人工智能几乎必然会在未来十年内毁灭人类或使人类走向过时。二者都建立在Good（1965）和Bostrom（2014）提出的经典论证链条之上：智能爆炸、超级智能、致命的失准。本文将这一链条中的每一环置于2023至2025年的实证记录之下进行检验。在Good提出其猜想六十年之后，所需的各种现象（持续的递归自我改进、自主的战略意识或难以解决的致命失准）均未被观察到。当前的生成式模型仍然是狭义的、经由统计训练而成的人工制品：强大、不透明且不完美，但缺乏使灾难性场景显得可信的那些特性。遵循Whittaker（2025a, 2025b, 2025c）和Zuboff（2019, 2025）的观点，我们认为……（原文摘要在此处截断）

    arXiv:2512.04119v2 Announce Type: replace-cross  Abstract: Two 2025 publications, "AI 2027" (Kokotajlo et al., 2025) and "If Anyone Builds It, Everyone Dies" (Yudkowsky & Soares, 2025), assert that superintelligent artificial intelligence will almost certainly destroy or render humanity obsolete within the next decade. Both rest on the classic chain formulated by Good (1965) and Bostrom (2014): intelligence explosion, superintelligence, lethal misalignment. This article subjects each link to the empirical record of 2023-2025. Sixty years after Good's speculation, none of the required phenomena (sustained recursive self-improvement, autonomous strategic awareness, or intractable lethal misalignment) have been observed. Current generative models remain narrow, statistically trained artefacts: powerful, opaque, and imperfect, but devoid of the properties that would make the catastrophic scenarios plausible. Following Whittaker (2025a, 2025b, 2025c) and Zuboff (2019, 2025), we argue that t
    
[^469]: 自引导自适应安全对齐：在推理模型中合成与内化安全准则

    Self-Guided Adaptive Safety Alignment: Synthesizing and Internalizing Guidelines in Reasoning Models

    [https://arxiv.org/abs/2511.21214](https://arxiv.org/abs/2511.21214)

    该论文提出 SGASA 方法，使推理模型能从少量有害与良性样本中自主生成、修正、内化任务特定安全准则，在 Qwen3 模型上显著提升安全性并减少过度拒绝。

    

    显式的安全策略可以提升推理模型的安全性，但其有效覆盖范围可能滞后于不断演化的越狱攻击策略。我们研究推理模型能否从少量有害与良性样本中合成并内化针对特定任务的安全准则。我们提出了自引导自适应安全对齐方法（SGASA）。该模型自行生成安全准则，基于自身错误对其进行迭代修正，并通过自我评估选定最终版本；该准则既可以应用于上下文中，也可以蒸馏进模型内部，从而实现无需准则的推理。在两个对抗性提示数据集和三个不同规模的 Qwen3 模型上的实验表明，上下文内准则在 8B 和 14B 模型上将安全性与不过度拒绝的综合评分提升了 20.0 至 45.5 分。自我评估在六个实验设置中的五个里选中了外部评估最优的修正轮次，而准则的生成与利用呈现出不同的规模化规律。仅使用源自 WildJailbreak 数据集的对齐监督信号进行训练时……（原文摘要在此处截断）

    arXiv:2511.21214v5 Announce Type: replace-cross  Abstract: Explicit safety policies can improve reasoning-model safety, but their effective coverage may lag behind evolving jailbreak strategies. We study whether a reasoning model can synthesize and internalize a task-specific safety guideline from a small set of harmful and benign examples. We introduce Self-Guided Adaptive Safety Alignment (SGASA). The model generates a guideline, refines it on its own errors, and selects a version by self-evaluation, which can then be applied in context or distilled into the model for guideline-free inference. Across two adversarial prompt datasets and three Qwen3 scales, in-context guidelines improve a combined safety and non-over-refusal score by 20.0-45.5 points on the 8B and 14B models. Self-evaluation selects the externally best refinement round in five of six settings, while guideline generation and utilization show distinct scaling patterns. Using alignment supervision derived only from WildJa
    
[^470]: 你的模型的能耗并非你的实验的能耗：面向再训练机器学习模型的生命周期能耗核算

    Your model's energy is not your experiment's: lifecycle accounting for retrained ML models

    [https://arxiv.org/abs/2511.08120](https://arxiv.org/abs/2511.08120)

    论文提出ECLAIR协议来测量再训练机器学习模型的运行能耗，并证明留出法与交叉验证的能耗估计存在系统性偏差，且无法通过与再训练策略无关的修正因子加以修复。

    

    机器学习模型的能耗通常是通过在能耗追踪器下运行留出法或交叉验证实验来报告的。这类基于实验的数字衡量的是实验本身，而非已部署的模型——后者要为每一个到来的实例提供服务，并随着标注数据的积累而被反复再训练。我们将模型的运行能耗定义为数据流、再训练策略、服务粒度和能耗核算模型的函数，并提出ECLAIR——一种可同样适用于批量学习者和流式学习者的预贯序测量协议，同时提出一种能够从小型开发实验预测运行能耗的预测器。我们证明，在常见的再训练策略下，留出法和交叉验证的数字存在系统性偏差：它们会依据再训练策略的不同而低估或高估运行能耗，因此不存在任何与策略无关的修正因子能够修复这些偏差。在五个静态数据集上进行的1,575次运行中，对五种模型族……（原文摘要在此处截断）

    arXiv:2511.08120v3 Announce Type: replace-cross  Abstract: The energy of a machine learning model is usually reported by running a holdout or cross-validation experiment under an energy tracker. Such experiment-bound figures measure an experiment, not a deployed model, which serves every incoming instance and is retrained as labelled data accumulate. We define a model's operational energy as a function of the data stream, the retraining policy, the serving granularity and the energy-accounting model, and propose ECLAIR, a prequential protocol that measures it for batch and streaming learners alike, together with a forecaster of operational energy from small development experiments. We prove that, under common retraining policies, holdout and cross-validation figures err systematically: they underestimate or overestimate the operational energy depending on the policy, so no policy-independent correction factor can repair them. In 1,575 runs on five stationary datasets, five model famili
    
[^471]: 基于逻辑的图Transformer表达能力研究

    Expressive Power of Graph Transformers via Logic

    [https://arxiv.org/abs/2508.01067](https://arxiv.org/abs/2508.01067)

    本文首次通过逻辑刻画了图Transformer与GPS网络在实数和浮点数设定下的精确表达能力，证明GPS网络分别与带全局模态词的分级模态逻辑及带计数全局模态词的GML等价。

    

    Transformer是现代大型语言模型的基础，但人们对其在图上的精确表达能力仍知之甚少。我们研究了Dwivedi和Bresson（2020）提出的图Transformer（GTs）以及Rampášek等人（2022）提出的GPS网络的表达能力，两者均在软注意力和平均硬注意力机制下进行考察。我们的研究涵盖两种情形：使用实数的理论设定，以及更贴近实际的浮点数情形。在实数情形下，我们证明在一阶逻辑（FO）可定义的顶点性质范围内，GPS网络与带有全局模态词的分级模态逻辑（GML）具有相同的表达能力。而在浮点数情形下，GPS网络被证明与带有计数全局模态词的GML具有同等的表达能力，且后一结果是绝对的，不局限于由背景逻辑可定义的性质。我们还针对GTs获得了类似的刻画，即用带有全局模态词的命题逻辑来进行表述。

    arXiv:2508.01067v3 Announce Type: replace-cross  Abstract: Transformers are the basis of modern large language models, but relatively little is known about their precise expressive power on graphs. We study the expressive power of graph transformers (GTs) by Dwivedi and Bresson (2020) and GPS-networks by Ramp\'asek et al. (2022), both under soft-attention and average hard-attention. Our study covers two scenarios: the theoretical setting with real numbers and the more practical case with floats. With reals, we show that in restriction to vertex properties definable in first-order logic (FO), GPS-networks have the same expressive power as graded modal logic (GML) with the global modality. With floats, GPS-networks turn out to be equally expressive as GML with the counting global modality. The latter result is absolute, not restricting to properties definable in a background logic. We also obtain similar characterizations for GTs in terms of propositional logic with the global modality (
    
[^472]: 基于脉冲神经网络的边缘智能：综述

    Edge Intelligence with Spiking Neural Networks: A Survey

    [https://arxiv.org/abs/2507.14069](https://arxiv.org/abs/2507.14069)

    本综述系统梳理了基于脉冲神经网络的边缘智能领域，通过神经元模型、学习算法和硬件支持的分类体系，探讨其在边缘场景下实现低功耗设备端学习、推理与安全的潜力。

    

    人工智能与边缘计算的融合激发了在资源受限设备上直接实现智能服务的日益浓厚的兴趣。然而，传统深度学习模型需要大量计算资源和集中式数据管理，由此导致的延迟、带宽消耗和隐私问题暴露了以云为中心范式的关键局限性。类脑计算，特别是脉冲神经网络（SNNs），通过模拟生物神经元动力学实现低功耗、事件驱动的计算，提供了一种有前景的替代方案。本综述全面概述了基于SNN的边缘智能，考察了其在边缘场景中解决设备端学习、推理和安全挑战方面的潜力。我们提出了EdgeSNN基础的系统性分类体系，涵盖神经元模型、学习算法以及支持的硬件。

    arXiv:2507.14069v2 Announce Type: replace-cross  Abstract: The convergence of artificial intelligence and edge computing has spurred growing interest in enabling intelligent services directly on resource-constrained devices. While traditional deep learning models require significant computational resources and centralized data management, the resulting latency, bandwidth consumption, and privacy concerns have exposed critical limitations in cloud-centric paradigms. Brain-inspired computing, particularly Spiking Neural Networks (SNNs), offers a promising alternative by emulating biological neuronal dynamics to achieve low-power, event-driven computation. This survey provides a comprehensive overview of Edge Intelligence based on SNNs (EdgeSNNs), examining their potential to address the challenges of on-device learning, inference, and security in edge scenarios. We present a systematic taxonomy of EdgeSNN foundations, encompassing neuron models, learning algorithms, and supporting hardwa
    
[^473]: PARSI：基于文体度量集成的波斯语作者识别

    PARSI: Persian Authorship Recognition via Stylometric Integration

    [https://arxiv.org/abs/2506.21840](https://arxiv.org/abs/2506.21840)

    PARSI框架通过整合词汇与字符文体度量、上下文文本表示和作者级别相似度来识别古典波斯诗歌作者，在197位诗人的12.8万余首诗歌的去重基准上达到0.8123准确率，并揭示归因可靠性随诗歌形式显著变化。

    

    古典波斯诗歌的作者归属问题因语料库保存不均衡、共同的形式惯例、文本篇幅较短以及不同文本见证之间的标签冲突而变得复杂。我们提出了基于文体度量集成的波斯语作者识别框架（PARSI），这是一个大规模框架，将词汇与字符层面的文体度量、上下文文本表示以及作者级别相似度相结合，同时将不确定性视为归属问题本身的一部分。该研究基于197位诗人的128,588首诗歌，在具有重复感知数据分离的条件下，以规范诗歌级别对作者归属进行评估。在隔离测试基准上，主要的纯文本模型达到0.8123的准确率，其作者均衡性能显著优于稀疏基线和神经基线。归因可靠性随诗歌形式的不同而呈现显著差异，因此单一的总体评分无法刻画整个波斯诗歌的证据质量。我们还研究了111首存在争议的作品（摘要在此处截断）……

    arXiv:2506.21840v2 Announce Type: replace-cross  Abstract: Authorship attribution in classical Persian poetry is complicated by uneven corpus survival, shared formal conventions, short texts, and competing labels across textual witnesses. We present Persian Authorship Recognition via Stylometric Integration (PARSI), a large-scale framework that combines lexical and character stylometry with contextual textual representations and author-level similarity while treating uncertainty as part of the attribution problem. The study draws on 128,588 poems by 197 poets and evaluates authorship at the canonical-poem level under duplicate-aware data separation. On the sequestered benchmark, the primary text-only model reaches 0.8123 accuracy and provides substantially stronger author-balanced performance than the sparse and neural baselines. Reliability varies sharply by poetic form, so a single aggregate score cannot describe evidential quality across Persian verse. We also examine 111 disputed w
    
[^474]: 一种具有保证的通用策略包装器

    A universal policy wrapper with guarantees

    [https://arxiv.org/abs/2505.12354](https://arxiv.org/abs/2505.12354)

    提出了CALF-Wrapper方法，通过利用评论家估计在后备策略与强化学习基础策略之间进行选择，在理论上保证系统到达并维持在目标集内的同时提升控制性能。

    

    许多控制任务需要将系统驱动到预设的目标集中，并随后将其保持在该集合内。本文所考虑的设定假设存在一个可用的有效控制器，该控制器能够可证明地到达并维持目标，尽管其性能是次优的。该控制器被称为后备策略。相反，尽管最先进的强化学习（RL）算法能够发现具有出色实证性能的策略，但其核心的神经网络是通过数据驱动探索学习得到的不透明黑箱，因此无法提供任何理论机制来保证系统会到达——并保持于——预设的目标集内。本文提出了CALF-Wrapper，这是一种将后备策略与预训练的强化学习基础策略相结合的方法，并在部署过程中利用与基础策略相关联的评论家估计在两者之间进行选择。理论分析建立了（原文摘要至此被截断）

    arXiv:2505.12354v2 Announce Type: replace-cross  Abstract: Many control tasks require driving the system into a prescribed goal set and subsequently keeping it there. The considered setting assumes that a working controller is available that provably reaches and maintains the goal, albeit with suboptimal performance. This controller is referred to as the fallback policy. Conversely, although state-of-the-art reinforcement-learning (RL) algorithms can discover policies with impressive empirical performance, the neural networks at their core act as opaque black boxes learned through data-driven exploration and, as such, provide no theoretical mechanism to guarantee that the system will ever reach---and stay within---the prescribed goal set. This article presents CALF-Wrapper, a method that combines the fallback policy with a pretrained RL base policy and uses the critic estimate associated with the base policy to select between them during deployment. The theoretical analysis establishes
    
[^475]: AI2STOW：需求不确定性下结合收益管理的端到端深度强化学习主配载规划

    AI2STOW: End-to-End Deep Reinforcement Learning for Master Stowage Planning with Revenue Management under Demand Uncertainty

    [https://arxiv.org/abs/2504.04469](https://arxiv.org/abs/2504.04469)

    提出AI2STOW，一种在需求不确定性下将收益管理与主配载规划相结合的端到端深度强化学习方法，通过学习航段价格实现竞标价格运力控制、利用掩码狄利克雷策略与精确投影保证方案构造可行，并在推理时采用逐港口搜索采样提升决策效果。

    

    全球经济和环境可持续性依赖于高效的供应链，而集装箱运输是一种环境友好的运输方式。班轮运输公司通过配载规划来提高运营效率，这是一个具有挑战性的组合优化问题，通常被分解为两个NP难子问题：主规划和箱位规划。主规划是船舶的运力规划，与收益管理密切相关。本文提出了AI2STOW，一种在需求不确定性下用于主规划的端到端深度强化学习策略。在每个港口，它通过一个带有学习到的航段价格的线性规划来预留运力（我们证明这等价于竞标价格控制），并使用掩码狄利克雷策略和精确投影来装载被接受的货物，使得每个规划方案在构造上都是可行的。基于港口的搜索在推理阶段引入采样，且仅使用每个决策时点可获得的信息。

    arXiv:2504.04469v2 Announce Type: replace-cross  Abstract: The worldwide economy and environmental sustainability depend on efficient supply chains, in which container shipping is an environmentally friendly mode of transport. Liner shipping companies improve operational efficiency through stowage planning, a challenging combinatorial problem often decomposed into two NP-hard subproblems: master and slot planning. Master planning, the capacity planning of vessels, is closely related to revenue management. This article proposes AI2STOW, an end-to-end deep reinforcement learning policy for master planning under demand uncertainty. At each port, it reserves capacity through a linear program with learned leg prices, which we show to be a bid-price control, and places the accepted cargo with a masked Dirichlet policy and an exact projection that make every plan feasible by construction. A port-wise search adds sampling at inference, using only the information available at each decision. On 
    
[^476]: 推理语言模型：蓝图

    Reasoning Language Models: A Blueprint

    [https://arxiv.org/abs/2501.11223](https://arxiv.org/abs/2501.11223)

    该论文通过对所有推理语言模型工作的系统性调研与分析，提出了一个模块化的综合蓝图框架，将推理结构、推理策略、强化学习概念和监督方案等核心组件有机整合，以应对推理语言模型高成本、专有性和复杂架构所带来的可访问性与可扩展性挑战。

    

    推理语言模型（RLMs），也被称为大型推理模型（LRMs），例如OpenAI的o1和o3、DeepSeek-R1以及阿里巴巴的QwQ，通过为大型语言模型（LLMs）扩展先进的推理机制，重新定义了AI的问题解决能力。然而，它们的高成本、专有性质以及复杂的架构——独特地结合了强化学习（RL）、搜索启发式方法和大型语言模型——带来了可访问性和可扩展性方面的挑战。为了解决这些问题，我们基于对所有RLM工作的调研与分析，提出了一个全面的蓝图，将RLM组件组织成一个模块化框架。该蓝图涵盖了多样的推理结构（链式、树状、图状和嵌套形式）、推理策略（例如蒙特卡洛树搜索MCTS、束搜索Beam Search）、强化学习概念（策略、价值模型等）、监督方案（基于结果的监督和基于过程的监督）以及其他相关概念（例如测试时计算、检索增强等）。

    arXiv:2501.11223v5 Announce Type: replace  Abstract: Reasoning language models (RLMs), also known as Large Reasoning Models (LRMs), such as OpenAI's o1 and o3, DeepSeek-R1, and Alibaba's QwQ, have redefined AI's problem-solving capabilities by extending large language models (LLMs) with advanced reasoning mechanisms. Yet, their high costs, proprietary nature, and complex architectures - uniquely combining reinforcement learning (RL), search heuristics, and LLMs - present accessibility and scalability challenges. To address these, we propose a comprehensive blueprint that organizes RLM components into a modular framework, based on a survey and analysis of all RLM works. This blueprint incorporates diverse reasoning structures (chains, trees, graphs, and nested forms), reasoning strategies (e.g., MCTS, Beam Search), RL concepts (policy, value models and others), supervision schemes (Outcome-Based and Process-Based Supervision), and other related concepts (e.g., Test-Time Compute, Retriev
    
[^477]: 学习在内容审核中推迟：人工智能与人类协同作用

    Learning to Defer in Content Moderation: The Human-AI Interplay

    [https://arxiv.org/abs/2402.12237](https://arxiv.org/abs/2402.12237)

    本文提出了一个模型，捕捉内容审核中人工智能的相互作用。

    

    成功的在线平台内容审核依赖于人工智能协同方法。本文介绍了一个模型，捕捉内容审核中人工智能的相互作用。算法观察到即将发布的帖子的背景信息，做出分类和准入决策，并安排帖子进行人工审核。

    arXiv:2402.12237v1 Announce Type: cross  Abstract: Successful content moderation in online platforms relies on a human-AI collaboration approach. A typical heuristic estimates the expected harmfulness of a post and uses fixed thresholds to decide whether to remove it and whether to send it for human review. This disregards the prediction uncertainty, the time-varying element of human review capacity and post arrivals, and the selective sampling in the dataset (humans only review posts filtered by the admission algorithm).   In this paper, we introduce a model to capture the human-AI interplay in content moderation. The algorithm observes contextual information for incoming posts, makes classification and admission decisions, and schedules posts for human review. Only admitted posts receive human reviews on their harmfulness. These reviews help educate the machine-learning algorithms but are delayed due to congestion in the human review system. The classical learning-theoretic way to ca
    
[^478]: 适用于轻量级描述逻辑的半环溯源

    Semiring Provenance for Lightweight Description Logics. (arXiv:2310.16472v1 [cs.LO])

    [http://arxiv.org/abs/2310.16472](http://arxiv.org/abs/2310.16472)

    这篇论文研究了在描述逻辑中使用半环溯源的框架，并定义了一种适用于轻量级描述逻辑的溯源语义。论文证明了在半环施加限制的情况下，语义满足一些重要的特性，并对why溯源方法进行了研究。

    

    我们研究了半环溯源——一种最初在关系数据库环境中定义的成功框架，用于描述逻辑。在此上下文中，本体公理被用交换半环的元素进行注释，并且这些注释根据它们的推导方式传播到本体的结果中。我们定义了一种溯源语义，适用于包括几种轻量级描述逻辑的语言，并展示了它与为带有特定类型注释（如模糊度）的本体定义的其他语义之间的关系。我们证明了在一些对半环施加限制的情况下，语义满足一些期望的特性（如扩展了数据库中定义的半环溯源）。然后我们专注于著名的why溯源方法，它允许计算每个加法幂等和乘法幂等的交换半环的半环溯源，并研究了与这种溯源方法相关的问题的复杂性。

    We investigate semiring provenance--a successful framework originally defined in the relational database setting--for description logics. In this context, the ontology axioms are annotated with elements of a commutative semiring and these annotations are propagated to the ontology consequences in a way that reflects how they are derived. We define a provenance semantics for a language that encompasses several lightweight description logics and show its relationships with semantics that have been defined for ontologies annotated with a specific kind of annotation (such as fuzzy degrees). We show that under some restrictions on the semiring, the semantics satisfies desirable properties (such as extending the semiring provenance defined for databases). We then focus on the well-known why-provenance, which allows to compute the semiring provenance for every additively and multiplicatively idempotent commutative semiring, and for which we study the complexity of problems related to the prov
    
[^479]: 具有全局约束的优先数据库中的不一致性处理：复杂度分析和与主动完整性约束的联系(arXiv:2306.03523v1 [cs.DB])

    Inconsistency Handling in Prioritized Databases with Universal Constraints: Complexity Analysis and Links with Active Integrity Constraints. (arXiv:2306.03523v1 [cs.DB])

    [http://arxiv.org/abs/2306.03523](http://arxiv.org/abs/2306.03523)

    本文研究解决了具有全局约束的不一致数据库的修复和查询问题，通过对称差分修复并指定首选修复行动，扩展了现有的最优修复概念，并且研究了修复概念的计算属性，同时澄清了与主动完整性约束框架中引入的修复概念之间的关系。

    

    本文重新审视了带有全局约束的不一致数据库的修复和查询问题。采用对称差分修复，即通过删除和添加事实来恢复一致性，并假设通过对（否定）事实的二元优先关系来指定首选修复行动。我们的第一个贡献是展示如何适当地将现有的最优修复概念（仅对基于事实删除的简单拒绝约束和修复定义）扩展到我们更丰富的设置中。接下来，我们研究了所得到的修复概念的计算属性，特别是修复检查和容忍不一致查询的数据复杂性。最后，我们澄清了优先数据库的最优修复与在主动完整性约束框架中引入的修复概念之间的关系。特别地，我们表明在我们的设置中的帕累托最优修复对应于 founded、grounded 和 just。

    This paper revisits the problem of repairing and querying inconsistent databases equipped with universal constraints. We adopt symmetric difference repairs, in which both deletions and additions of facts can be used to restore consistency, and suppose that preferred repair actions are specified via a binary priority relation over (negated) facts. Our first contribution is to show how existing notions of optimal repairs, defined for simpler denial constraints and repairs solely based on fact deletion, can be suitably extended to our richer setting. We next study the computational properties of the resulting repair notions, in particular, the data complexity of repair checking and inconsistency-tolerant query answering. Finally, we clarify the relationship between optimal repairs of prioritized databases and repair notions introduced in the framework of active integrity constraints. In particular, we show that Pareto-optimal repairs in our setting correspond to founded, grounded and just
    
[^480]: 可能大致正确联邦学习

    Probably Approximately Correct Federated Learning. (arXiv:2304.04641v2 [cs.LG] UPDATED)

    [http://arxiv.org/abs/2304.04641](http://arxiv.org/abs/2304.04641)

    本文提出了FedPAC框架，利用PAC学习理论推导出一个解析解，可以保证FL之间隐私、效用和效率的最佳权衡。

    

    联邦学习是一种新的分布式学习范例，其主要支柱为隐私、效用和效率。现有研究表明，同时实现无穷小隐私泄露、效用损失和效率是不可能的。因此，在设计联邦学习算法时，如何找到最佳权衡解决方案是关键考虑因素。一种常见的方法是将权衡问题视为多目标优化问题，即目标是在约束隐私泄露不超过预定值的情况下最小化效用损失和效率降低。然而，现有的多目标优化框架非常耗时，并且不能保证帕累托前沿的存在性，这激励我们寻求一种方法，将多目标问题转化为单目标问题，因为它更高效、更容易被解决。为此，本文提出了FedPAC，这是一个统一的框架，利用PAC学习理论推导出一个解析解，可以保证FL之间隐私、效用和效率的最佳权衡。具体而言，我们首先将FL问题公式化为一个二分类任务，然后设计一个自适应FL算法，动态调整每个客户端的采样比率，以平衡全局和本地的隐私-效用权衡，最后证明FedPAC可以在温和的假设下高概率地实现最优的隐私-效用权衡。基准数据集上的大量实验证明了我们提出的FedPAC框架的功效和效率。

    Federated learning (FL) is a new distributed learning paradigm, with privacy, utility, and efficiency as its primary pillars. Existing research indicates that it is unlikely to simultaneously attain infinitesimal privacy leakage, utility loss, and efficiency. Therefore, how to find an optimal trade-off solution is the key consideration when designing the FL algorithm. One common way is to cast the trade-off problem as a multi-objective optimization problem, i.e., the goal is to minimize the utility loss and efficiency reduction while constraining the privacy leakage not exceeding a predefined value. However, existing multi-objective optimization frameworks are very time-consuming, and do not guarantee the existence of the Pareto frontier, this motivates us to seek a solution to transform the multi-objective problem into a single-objective problem because it is more efficient and easier to be solved. To this end, in this paper, we propose FedPAC, a unified framework that leverages PAC l
    

