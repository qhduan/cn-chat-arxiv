# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [SafeUMM: Safety Alignment of Unified Multimodal Models with Learned Refinement and Utility-Aware Rewards](https://arxiv.org/abs/2612.25141) | SafeUMM通过学习式提示词改写与效用感知奖励设计，在不损害良性请求生成质量的前提下，统一提升了多模态模型的理解安全性与图像生成安全性。 |
| [^2] | [The Case for Machine Cognition](https://arxiv.org/abs/2612.25135) | 该论文主张将“机器认知”——即对学习型机器行为背后认知过程的研究——确立为认知科学的一个新分支，与人类和动物认知研究形成互补，以整合当前分散且标准不一的多学科研究成果。 |
| [^3] | [Hearing Notes, Missing Melodies: Why Frontier Audio Models Need Relational Pitch Geometry](https://arxiv.org/abs/2612.25128) | 提出 Pitch-RoPE，通过对数频率旋转位置编码赋予音频语言模型移调不变的相对音高几何结构，并借助三阶色度双谱与自适应门控，显著提升其在旋律与和声理解上的表现。 |
| [^4] | [Right Numbers but Wrong Decisions in Medical Foundation Models](https://arxiv.org/abs/2612.25097) | 医学基础模型虽能以99.5%的高准确率正确读取医学数据中的数字，却仅有约61%的决策正确，而将其提取的数字通过代码执行决策规则可达到近乎完美（631/632）的正确率，表明“模型提取数字+代码应用规则”的混合方案可有效修复模型的决策错误。 |
| [^5] | [Concession Aversion: Why Skeptical Language Model Personas Reject True Claims](https://arxiv.org/abs/2612.25095) | 该论文发现并命名了“让步厌恶”现象——怀疑型人格提示会使语言模型系统性拒绝真实主张，同时证明一条简单的无标签核查指令或对最后提示位置的激活替换即可几乎完全消除这一失败。 |
| [^6] | [Tokenizer Choice and the Measured AdamW--SGD Gap in Small Language Models](https://arxiv.org/abs/2612.25092) | 本文发现分词器的选择会显著改变小语言模型中测得的SGD与AdamW验证损失差距：在稀有词元目标上，标准BPE的差距比Shifted和无边界BPE变体更大，但在整体验证集上两种变体的平均差距反而更高。 |
| [^7] | [Theta: A Foundation Model of Neural Networks](https://arxiv.org/abs/2612.25075) | Theta是首个以神经网络权重本身为学习对象的基座模型，通过在来自5万个开放权重模型的1700亿个权重token上预训练Transformer自编码器，可将任意网络权重2倍压缩到可微潜空间，并开箱即用地支持嵌入、重建精调与潜空间优化能力。 |
| [^8] | [Activation-Steered Personas in Task-Oriented LLM Agent Simulations](https://arxiv.org/abs/2612.25072) | 该论文提出用激活引导作为推理时机制来控制任务导向对话仿真中智能体的大五人格特质，通过用户侧固定特质向量引导和系统侧逐轮自适应引导实现人格调节，并发现其效果取决于领域、特质可观测性和引导强度。 |
| [^9] | [AnchorOpt: Structured Runtime Optimization in Agent Harnesses](https://arxiv.org/abs/2612.25069) | AnchorOpt 提出一种结构化运行时优化框架，通过从残余失败中反向定位关键决策、在运行时边界约束下搜索局部策略并在搜索停滞时扩展信号表示、最终按顺序安装控制器，将智能体框架中耦合的运行时控制问题分解为可处理的局部决策。 |
| [^10] | [Digital personas, human biases: Measuring math-related gender biases and anxiety in LLMs](https://arxiv.org/abs/2612.25052) | 本研究通过14个大语言模型生成的合成人格测量与数学相关的性别偏见，发现LLM中的性别差异总体有限（28项比较中仅6项名义显著），且女性编码人格对数学的负性态度略强于男性编码人格。 |
| [^11] | [Attributive Foundations: A Pre-Logical Theory of Attributed Structures and Lax Signature Squares](https://arxiv.org/abs/2612.25049) | 该论文提出以“属性”为原始概念的前逻辑基础“属性基础（AF）”，用载体、结构属性与定义性质统一刻画结构，并建立了闭包与因子分解的一般机制，使每个结构态射可分解为严格商、基础双射比较与严格包含。 |
| [^12] | [Lossless Is Not a Benchmark Score: An Occurrence Contract and Storage Audit for Agent Memory](https://arxiv.org/abs/2612.25039) | 该论文为智能体记忆插件提出了“出现性契约”与存储审计方法，用以证明 LCM-X 插件既不丢失宿主对话记录中的任何一次消息出现，也不会在存储中留下静默的重复副本。 |
| [^13] | [BADAS-3-Edge: A Driving World Model That Runs on the Dashcam](https://arxiv.org/abs/2612.25011) | 该研究提出了2900万参数的轻量级驾驶世界模型BADAS-3-Edge，通过知识蒸馏、键值缓存和相位错流的权重共享设计，将10.4亿参数大模型的碰撞风险、轨迹预测、自车位姿和速度四项能力完整移植到仅配备1GB NPU的量产行车记录仪上，实现8Hz实时稳定推理。 |
| [^14] | [ArguSway: Priors, Not Arguments, Drive Stance Change in Multi-Agent Political Debate Between Large Language Models](https://arxiv.org/abs/2612.24974) | 该研究通过1,008场大语言模型政治辩论发现，模型立场改变并非由论点内容驱动（论点特征仅解释0.6%的方差），而是由模型自身先验和被分配的立场决定——所有模型都更坚定地捍卫左翼自由主义立场，且这一偏见随模型代际更新而加剧。 |
| [^15] | [Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory](https://arxiv.org/abs/2612.24932) | 提出Looped Delta N-gram方法，将自回归生成的复述内容本身作为稀疏N-gram记忆的读取地址，使权重冻结的语言模型能够仅通过前向传播写入新事实，并在提问时通过“先复述后回答”机制在无需上下文证据的情况下读回存储的事实。 |
| [^16] | [Some Rude Prompts Beat Polite Ones After Retries in Multilingual Code Generation and Repair](https://arxiv.org/abs/2612.24854) | 该研究在250个多语言代码生成与修复任务中发现，提示语气的影响因语言和模型而异：礼貌提示平均仅领先1.14个百分点，但粗鲁提示在部分组合中经多次重试后反而胜出，如印地语五组对比中的四组以及GLM-4.6以最粗鲁提示达到94.8%的通过率。 |
| [^17] | [Samanvaya: A Common Grammatical Tagset for Indian Languages](https://arxiv.org/abs/2612.24850) | 该论文提出了Samanvaya——一套统一的印度语言语法标注集，将句子级的意义、结构和语态描述与词级的标记类型、形态学和依存关系整合在一起，为印度语言的语法标注提供了通用标准。 |
| [^18] | [Forgetting Is Affordable When Information Is Recoverable: Unbounded-Context Hybrid LLMs with $O(1)$ GPU Memory](https://arxiv.org/abs/2612.24831) | SpillKV基于“信息可恢复时遗忘是可负担的”原则，提出四层记忆架构，将混合循环-注意力大语言模型的GPU内存限制在O(1)，在数百万token的上下文中实现遗忘信息的可恢复，同时保留模型通用能力。 |
| [^19] | [Efficient Concept-Level Representation Learning with Cross-Document Context Awareness](https://arxiv.org/abs/2612.24781) | 该论文提出跨文档概念表示学习框架XC，通过概念压缩、语义上下文扩展和关系增强三个渐进阶段，将近线性计算成本与跨文档信息交互相结合，实现高效的概念级表示学习。 |
| [^20] | [VisualReasoningGym: Adaptive and Verifiable RLVR Datasets for Compositional Reasoning Across Scientific and Natural Images](https://arxiv.org/abs/2612.24740) | 提出VisualReasoningGym框架，将静态视觉数据集转化为自适应可验证的RLVR数据集，在模型学习前沿动态生成组合推理问题，突破了固定问题仅对部分模型有效的局限。 |
| [^21] | [Confidence-Routed Cascades From Encoders to Large Language Models for Fast Detection of Unsafe and Jailbreak Prompts](https://arxiv.org/abs/2612.24715) | 该论文提出一种置信度路由的两阶段级联框架，由本地轻量编码器处理绝大多数提示、仅将低置信度的少部分转交给远程大模型护栏，在保持检测不安全与越狱提示高精度的同时大幅降低延迟和成本。 |
| [^22] | [LadderTox: Selective Context Acquisition for Data-Minimizing Inference in AI-Assisted Moderation](https://arxiv.org/abs/2612.24710) | 该论文提出LadderTox基准及两种路由方法，使AI评论审核系统仅在必要时才获取父视频等额外上下文，从而在最小化数据处理量的同时保持与人类判断的一致性。 |
| [^23] | [Transformers Are Wave Transformers: A Hypothesis and Experimental Evidence](https://arxiv.org/abs/2612.24689) | 该论文提出并实验验证了“Transformer 即波变换器”的假设——Transformer 通过调制、混频与选择性传递 token 位置间的振荡来运作，实验表明 token 角色可预测注意力分数任务相关分量的振幅与相位（恢复 98.2% 的配对间隔损失），相位与混频规则可预测内部激活变化（降低 68.34%–86.92% 的平方误差）。 |
| [^24] | [When Theory of Mind Becomes Bargaining Power: Behavioral Profiles of LLM Negotiators](https://arxiv.org/abs/2612.24649) | 该论文在Colored Trails谈判博弈中利用影子智能体行动似然与贝叶斯模型选择推断大语言模型的递归心智理论层级，发现不同模型呈现不同阶数的ToM行为画像（Gemini-2.5-Pro为二阶，GPT-OSS和Claude-Sonnet-4.6为一阶），并证明这种功能性心智理论能力的差异直接转化为谈判中的议价实力不对称。 |
| [^25] | [SEA: Stateful Execution Environment for Conversational Big Data Analytics](https://arxiv.org/abs/2612.24641) | 该论文提出SEA框架，将对话式大数据分析的可预测工作流程建模为有向无环图，通过分离高延迟的数据子集选取与低延迟的洞察生成来最大化状态复用，从而将LLM智能体的复杂开放式规划简化为在结构化流程中选择最优恢复点的任务。 |
| [^26] | [SCILINEAGE, a Structural Framework for Survey Timing Audit, White Space Prediction, and Living Domain Genealogies](https://arxiv.org/abs/2612.24627) | SCILINEAGE是一个运行在单篇综述之上的结构化框架，能在无需预定义类别的情况下从开放学术结构中自动发现并命名新兴领域，从而审计新综述的撰写时机、预测研究空白，并维护保留历史连续性的活体领域谱系。 |
| [^27] | [Repair or Recall? Measuring Document Faithfulness with Counterfactual PDF Perturbations](https://arxiv.org/abs/2612.24622) | 该论文提出WikiPDF-VQA反事实基准，通过对多页PDF文档中承载答案的表格单元格进行扰动，揭示视觉-语言模型会利用训练数据中记忆的事实来“修复”被篡改的文档内容而非忠实阅读页面，且这种修复行为随模型对该事实的记忆程度而增强。 |
| [^28] | [A Structural Depth Ordering of Human and AI Lexicons via Ontological Differentiation: A New Semantics-Based Analytical Framework](https://arxiv.org/abs/2612.24619) | 该论文提出了一种基于强本体论分化（SOD）和终止级别（TL）的新语义分析框架，能够测量传统网络拓扑特性无法捕捉的词典语义深度，并据此对人类与AI生成的词典进行结构深度排序。 |
| [^29] | [Scaling Laws for Speech-Only Language Models](https://arxiv.org/abs/2612.24604) | 该论文首次为纯语音语言模型建立了神经缩放定律，通过在700万小时语音上训练50余个模型配置，发现其呈现“容量饥渴”特性（最优参数量随计算量的增长显著快于数据量），并证明验证损失可作为其语言、发声与声学能力的可靠评估指标。 |
| [^30] | [HistCaliper: A Scholar-Calibrated LLM Framework for Quantitative Historical Analysis via Idea Graph Induction](https://arxiv.org/abs/2612.24578) | 该论文提出学者校准的HistCaliper框架，利用大语言模型从历史文本中归纳有据可依的思想图谱并构建可计算的宏观表征，实现了可追溯原始文献的长时段定量历史分析。 |
| [^31] | [CEDA: Cross-Exit Disentanglement and Prototype Anchoring for Unsupervised Cross-Domain Euphemism Detection](https://arxiv.org/abs/2612.24561) | 提出CEDA无监督跨领域委婉语检测框架，通过跨出口共识残差解耦模块将源领域词汇捷径与可迁移的语境-语用线索分离，并利用原型锚定缓解伪标签噪声对目标语义结构的干扰，从而在无需目标领域标注的情况下实现有效检测。 |
| [^32] | [A Corpus-Driven Discourse Analysis of Euthanasia Framing in Greek Public Text (2015-2026): A Digital Humanities Framework](https://arxiv.org/abs/2612.24525) | 本文提出了一种结合细读与数字人文工作流程的语料库驱动话语分析框架，揭示了2015-2026年希腊公共话语中安乐死辩论的四大核心框架，并发现辩论焦点已从简单的支持与反对转向监管、保障措施与机构信任等更深层次议题。 |
| [^33] | [Belief Probes Can Read Outdated Photographs Too: A False-Photograph Control for Story-Level Belief Decoding in LLMs](https://arxiv.org/abs/2612.24521) | 该研究将心理学的假照片任务作为对照引入LLM信念解码研究，发现能从模型激活中解码错误信念的线性探针同样能区分过时照片与当前照片（且探针效果依赖信念故事的编写方式），证明准确的信念解码并不能表明探针专门表征心理状态。 |
| [^34] | [Less Is More: Modern General Agent Paradigm](https://arxiv.org/abs/2612.24511) | 本文认为现代通用智能体的可靠性源于更强的约束机制和更克制的设计而非更强的模型，并通过挖掘两个真实代码库的完整开发历史，提出将“最小智能体”定义为智能体循环加工具调用能力，其余运行时组件按必要性分层引入。 |
| [^35] | [HelixLoop: Scaling Looped Transformers with Loop Transition Blocks](https://arxiv.org/abs/2612.24497) | HelixLoop通过在循环Transformer每次循环出口处插入轻量级循环过渡块，构建读写双流机制，在扩展有效深度的同时避免损害精确联想记忆能力。 |
| [^36] | [Vision-Language Instruction Tuning for Potato Blight Classification: From Label-Blind Observation to Differential Reasoning](https://arxiv.org/abs/2612.24496) | 该研究发现，在马铃薯早疫病与晚疫病分类任务中，仅用诊断结果微调视觉-语言模型反而优于加入生成的结构化视觉观测——后者会导致三个模型的准确率显著下降，最高降幅达18.45个百分点。 |
| [^37] | [Small Enough for One Core: Multilingual Streaming TTS with 4.6M Parameters](https://arxiv.org/abs/2612.24460) | 该论文提出一个仅460万参数的多语言流式语音合成模型，可在单个CPU核心上实时合成八种语言语音，并支持无需双语录音的跨语言声音克隆。 |
| [^38] | [Beyond the Diagram: Probing VLMs on Bangla Geometry](https://arxiv.org/abs/2612.24448) | 该研究提出了首个孟加拉语几何推理基准BanglaGeo（含9,693道课程对齐题目及1,114道图形题子集VisGeo），评估八个开源视觉语言模型后发现英语思维链提示在大多数模型上优于孟加拉语思维链。 |
| [^39] | [Towards Lexical-Diversity-Centric Language Resources](https://arxiv.org/abs/2612.24446) | 本文提出了一种以词汇多样性为中心的多语言资源开发框架，通过结合专家与众包的双向方法（借助LingoGap平台）显式建模词汇等价性与不可翻译性，避免以英语为枢纽的传统偏见。 |
| [^40] | [Tangram-DGU: Benchmarking Design Generation and Understanding in Multimodal Large Language Models](https://arxiv.org/abs/2612.24433) | 提出了基于抽象七巧板的Tangram-DGU基准，通过设计生成与设计理解两大类共六项任务，首次系统性评估了多模态大语言模型构建和理解几何连贯、语义有意义组合性设计的能力。 |
| [^41] | [What large language model responses to psychological tests can support: stability and language effects on attitude and mental-state measures](https://arxiv.org/abs/2612.24347) | 该研究通过让27个大语言模型在不同语言下多次完成社会支配倾向、权威主义及读心测试，检验了大语言模型心理测量回答的稳定性与语言效应，发现模型回答具有一定稳定性、RMET准确率接近成人均值，但模型间态度差异远小于人际差异，提示其作为人类被试替身的用途存在局限。 |
| [^42] | [The Fidelity-Resolution Principle: When Fine-Grained Credit Helps or Hurts Reinforcement Learning](https://arxiv.org/abs/2612.24328) | 该论文提出保真度-分辨率原理，证明细粒度信用分配的优势取决于价值估计器在相应分辨率上的保真度，且误差的持续性（persistence）与结构性（structure）而非单纯的相关性，决定了更细粒度的信用反馈是促进还是损害强化学习。 |
| [^43] | [More Agents, More Echo: Why LLM Multi-Agent Systems Overlook What Only One Agent Knows](https://arxiv.org/abs/2612.24280) | 该论文揭示了LLM多智能体系统因智能体反复重复共享信息而产生自我强化的“回声”效应，导致系统陷入隐藏信息陷阱并在智能体增多时性能更差，进而提出一种通过广播8字节指纹使信息持有状态可见的后信道机制，确保每个事实只被计入决策一次。 |
| [^44] | [Bienenelfe-Mini: A Small Open-Weight Mixture-of-Experts Model](https://arxiv.org/abs/2612.24263) | Bienenelfe-Mini是一个总参数119亿、每token激活6.5亿参数的开放权重英德双语混合专家模型，其综合得分在相似规模的MoE和稠密模型中最高，并以Apache 2.0许可证完整开源了各训练阶段的检查点。 |
| [^45] | [Highly Efficient Cache-Compliant Sequence Labelling Using Parallel Decision Probes](https://arxiv.org/abs/2612.24258) | 该论文提出直接在KV缓存上使用并行独立探针进行序列标注的方法，标注速度最高提升63倍、训练速度最高提升2.8倍，同时准确率媲美甚至超越微调LLM基线。 |
| [^46] | [AUB-Wiki: Benchmarking Uncertainty Decomposition in Language Models under Controlled Ambiguity](https://arxiv.org/abs/2612.24203) | 提出了AUB-Wiki基准，从Wikidata确定性生成指代歧义问题并配以完整且经验证的澄清选项，使语言模型的偶然不确定性与认知不确定性得以分离评估。 |
| [^47] | [The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in Open Language Models](https://arxiv.org/abs/2612.24159) | 该论文通过提示级配对、预注册的系统性审计发现，训练后量化（尤其是4位NF4）造成的安全与公平性退化并非均匀分布，而是不成比例地集中在特定拒绝行为和弱势群体（如AAVE方言使用者）上，因此发布时的全精度安全评估无法代表用户实际运行的量化模型。 |
| [^48] | [Reverse-Verify-then-Forward: Building Optimal Synthetic Data for Training Small Language Models on Incremental Clinical Note Generation](https://arxiv.org/abs/2612.24101) | 该论文提出“逆向-验证-再前向”合成数据流水线，利用五个前沿大模型作为生成器与评估器系统构建临床病历生成的中间状态数据，并通过微调0.6B小模型验证了每项设计决策的最优性。 |
| [^49] | [Criterion-Level LLM Judging Improves Human Alignment in Enterprise Evaluation](https://arxiv.org/abs/2612.24087) | 该论文比较了四种LLM评判评分机制，发现逐标准评估方式比聚合评分等方式更能与企业领域专家的人工判断保持一致，提升了企业LLM评估的可重复性和可解释性。 |
| [^50] | [A Shared Vocabulary for Latent Thoughts: Training-Free Cross-Model Transfer of Intermediate Representations via Jacobian-Lens Directions](https://arxiv.org/abs/2612.24054) | 该论文提出一种无需训练的跨模型中间表示迁移方法，利用Jacobian-lens方向将源模型激活投影到固定的国家名称词典并注入另一模型的对应位置，使接收模型以23-48%的比例采用源模型传递的隐式实体来回答问题，显著优于随机基底和logit-lens方法。 |
| [^51] | [Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry](https://arxiv.org/abs/2612.24033) | 该论文证明在验证器错误具有系统性时，传统的混淆矩阵统计量（如约登指数）不足以预测RLVR中的奖励作弊，并提出利用策略的梯度几何信息来改进对验证器错误影响的预测。 |
| [^52] | [Randomized Spot Checks Certify Sparse Attention on Any Prompt Stream](https://arxiv.org/abs/2612.23953) | Assay 通过随机抽检少量查询行，在线地为稀疏注意力提供对任意提示流均有效的时间一致错误率上界认证，且成本仅约为稠密注意力的 0.1%，无需依赖校准集。 |
| [^53] | [Neighbors Share Challengers: Group Screening and Rent-or-Buy Anchors for Relayed Sparse Attention Routing](https://arxiv.org/abs/2612.23940) | 该论文提出Convoy方法，利用汉明距离三角不等式将相邻且共享键值头的查询块组成护航队列，仅对照一个中心草图进行一次性筛选，在数学上保证与逐块筛选完全一致的路由结果的同时大幅减少比较次数，并将锚点重算转化为接近最优调度的在线租购决策。 |
| [^54] | [Facet: Query-Anchored Tangent Summaries of Skipped Chunks for Long-Context Attention](https://arxiv.org/abs/2612.23927) | 提出 Facet 方法，通过在靠近真实查询的锚定点对被跳过块的对数配分函数做二阶切线展开，并利用凸性区间套给出逐行输出误差界，从而在长上下文混合稀疏注意力中精准决定哪些块需要精确计算。 |
| [^55] | [Compute, Commit, Retrieve: How Recurrent Computation Reaches Attention Memory in Hybrid Language Models](https://arxiv.org/abs/2612.23920) | 该研究揭示了混合语言模型中循环计算影响输出结果的“计算—提交—检索”路径：循环块负责计算，注意力层将结果提交到KV缓存，查询从KV缓存而非最终循环状态中检索信息。 |
| [^56] | [Certify with Cheap Keys, Attend with Exact Ones: Shadow-Key Mass Certificates for Sparse Attention](https://arxiv.org/abs/2612.23910) | Penumbra 通过为每个键建立带误差范数的 4 比特“影子键”副本，为稀疏注意力中跳过的键提供逐键得分区间，并配合语义分块树上的分支定界搜索生成可靠、确定性的按行注意力质量证书，将需精确计算的注意力比例从 72.6% 降至 31.8%，实现 2.02 倍预填充加速。 |
| [^57] | [Rebase, Don't Re-Anchor: Exact Route Reuse for Long-Context Decoding without Full Rescoring](https://arxiv.org/abs/2612.23896) | 提出 Rebase 方法，通过三角不等式将稀疏注意力的分数界在参考查询之间“变基”而非重新锚定后全量重打分，在保证与逐分块打分完全一致的路由前提下，将长上下文解码每步需重打分的分块数从 174 降至 72（共 2,048 个）。 |
| [^58] | [Tacit: Learning to Learn from a Poor Gradient for Forward-Only Document Internalization](https://arxiv.org/abs/2612.23880) | 本文提出 Tacit，一个元训练的编译器，通过多次仅前向传播与闭式残差伪梯度，将任意长度的文档内化到固定秩适配器中，在无需反向传播和庞大激活内存的情况下保留迭代误差反馈，从而实现低部署成本的文档内化。 |
| [^59] | [Same Answer, Different Lesson: Defending On-Policy Distillation via Signal Decoupling](https://arxiv.org/abs/2612.23878) | 该论文提出将教师模型的预测决策与暴露给学生的监督信号解耦，并通过选择性非对称监督重塑（SASR）在师生分歧较大的位置进行干预，从而在保持教师模型输出质量的同时有效防御在线策略蒸馏攻击。 |
| [^60] | [Graph-Looped Transformer](https://arxiv.org/abs/2612.23876) | 提出 Graph-Looped Transformer（GLT），将解码器块组织成带可学习残差连接的完全图并在多个循环中复用，在固定 token 预算和匹配参数量下于各规模均降低验证损失约 0.14–0.16 nats，180M 模型的损失即可低于 1.11B 的顺序堆叠基线。 |
| [^61] | [Which Evicted Tokens Should a Constant-Memory Model Keep? Heavy-Hitter Guarantees for Streaming Attention](https://arxiv.org/abs/2612.23871) | 提出 Tally 方法，把被驱逐词元视为其键所标识事实的加权到达，用带前向衰减的加权 Misra-Gries 摘要维护小型记忆，保证衰减权重超过总量 1/(M+1) 的重要事实必被 M 个槽位保留，从而以闭式形式刻画每个事实的保留时长，并支持值更新、读取刷新与可合并的跨片段记忆。 |
| [^62] | [jina-decision-v1: Efficient Decisions from a Token the Language Model Never Generates](https://arxiv.org/abs/2612.23866) | jina-decision-v1 通过独立的答案嵌入表和 267 行评分头直接从最终提示状态对候选答案打分，无需生成任何答案 token 即可高效完成封闭式决策，在包含 14 个任务的安全基准上取得 82.3 分、领先最佳外部系统 7.9 分。 |
| [^63] | [Warnan: Large-Scale Nepali Language Adaptation through Continual Pretraining and Instruction Tuning](https://arxiv.org/abs/2612.23864) | 该论文构建了121.4亿词元的尼泊尔语语料库，通过基于LoRA的大规模参数高效持续预训练与12万样本的指令微调，推出Warnan系列尼泊尔语适配大模型（12B与31B），在显著降低尼泊尔语每字节比特数（约31%）的同时提升了Global-MMLU和NeCCo等基准的准确率。 |
| [^64] | [Vector length shifts MTEB classification rankings under a fixed-penalty probe](https://arxiv.org/abs/2612.23818) | 该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。 |
| [^65] | [AdaELF: Adaptive Sampling for Efficient Embedded Language Flows via Convergence-Aware Early Stopping and $\hat{x}_0$-Decoding](https://arxiv.org/abs/2612.23806) | AdaELF提出了一种无需训练的自适应采样方法，利用干净嵌入估计在采样轨迹早期即收敛的特性，通过收敛感知的提前停止与x̂₀解码，大幅减少嵌入式语言流的去噪步骤开销，同时保持甚至提升生成质量。 |
| [^66] | [In-Context Skill Libraries (ICSL): A Framework Study for Training-Free Skill Learning from Raw Experiences](https://arxiv.org/abs/2612.23799) | ICSL是一个免训练框架，能够从智能体的原始成功与失败轨迹中自动提取文字形式的技能库供智能体在提示中查阅使用，无需更新任何模型权重。 |
| [^67] | [SAFER: Saturation-Aware Supervision Allocation for Feedback-Conditioned Self-Distillation](https://arxiv.org/abs/2612.23791) | 论文发现稠密自蒸馏的均匀词元监督会随训练饱和于教师仅确认策略已有选择的无效位置，提出饱和感知的监督分配方法 SAFER，将监督预算重新导向教师否决策略、能带来更大结果增益的高价值位置。 |
| [^68] | [SMF-Bench: Measuring and Closing the Knowledge Gaps of Large Language Models in Sheet Metal Forming](https://arxiv.org/abs/2612.23759) | 该论文提出首个钣金成形领域大语言模型知识基准SMF-Bench，通过2,839个可溯源问题评估发现LLM虽然擅长记忆事实但在机理解释与工艺判断上不可靠，而提供相关文档可显著提升可靠性并使开放权重模型接近专有模型水平。 |
| [^69] | [TraceGym: Failure-Driven Environment Synthesis for Training Terminal Agents](https://arxiv.org/abs/2612.23755) | TraceGym 提出了一个完全自动化的流水线，通过失败诊断将智能体在终端环境中的错误提炼为可复用的失败契约，并据此合成可执行的训练环境，让智能体重返犯错的情境学习正确决策。 |
| [^70] | [RealTimeTurn: An Inspectable Real-Time System for Multiparty Turn-Taking via Causal Floor Awareness and Action Selection](https://arxiv.org/abs/2612.23750) | 该论文提出了RealTimeTurn——一个可检视的实时系统，通过因果多人话轮感知与动作选择机制，让语音智能体在多人对话中每100毫秒判断应等待、附和还是发言，其支持对齐策略显著优于梯度提升策略并有效减少抢话。 |
| [^71] | [Do AI Reviewers Ask for More? Experiment Requests and Reviewer Follow-Up in Peer Review](https://arxiv.org/abs/2612.23720) | 该研究首次通过配对分析ICLR 2024至2026年同一论文的AI与人类审稿意见，量化发现AI生成的审稿意见每条比人类审稿多要求1.12个新实验，且即使施加长度限制，LLM自主评审时仍会提出更多实验要求。 |
| [^72] | [FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory](https://arxiv.org/abs/2612.23709) | FormalEcon 是一个基于 Lean 证明助手的多智能体 AI 系统，通过严格角色分工的专业化智能体协作，实现已发表经济理论的形式化验证以及无标准答案的开放性理论问题求解。 |
| [^73] | [Feeding Draft Models Richer Target Features: Sparse Feature Fusion and Slot Mixing for Speculative Decoding](https://arxiv.org/abs/2612.23699) | 提出即插即用架构DFusion，通过稀疏特征融合（SSM）与槽位混合（SlotMix）为推测解码中的草稿模型一次性注入更丰富的目标特征，从而在保持目标模型输出分布的前提下加速大语言模型推理。 |
| [^74] | [What's Lost in Leaderboards? Use-Case-Specific Criteria for Preference-Based LLM Leaderboards](https://arxiv.org/abs/2612.23694) | 本研究通过访谈与问卷调查相结合的混合方法，揭示了基于偏好的LLM排行榜中用户偏好判断背后的评价标准，发现大多数标准是特定用例独有的，而这些标准恰恰是现有通用排行榜所遗漏的。 |
| [^75] | [Faithful but Wrong: Romanized Code-Mixed Queries Break Retrieval While Faithfulness Metrics Barely Move](https://arxiv.org/abs/2612.23682) | 该研究在泰米尔语、泰卢固语和印地语上发现，罗马化的码混合查询对检索的损害甚至超过换用另一种语言提问，导致答案正确率下降21.6个百分点，但现有忠实度监控指标对此失效几乎不敏感。 |
| [^76] | [How Context Shapes Linguistic Judgment by Humans and Models](https://arxiv.org/abs/2612.23666) | 本研究通过操纵语境的模态与相关性发现，语境会整体提升人类的句子相关性判断，其中文本语境的影响强于视觉语境，且专有语言模型与人类的语境整合行为高度相似，而开源模型则不然。 |
| [^77] | [InDIM: Compact Encoders for Indian Languages](https://arxiv.org/abs/2612.23664) | 该论文提出面向 12 种印度语言和英语的 32M 参数紧凑编码器 InDIM-small，通过专为原生、罗马化和代码混合文本设计的分词器与因式分解嵌入来降低大词表成本，并发现且零成本解决了继续训练中增长并破坏 fp16/int8 推理的激活异常值问题。 |
| [^78] | [Betting on Truth: Shaping LLM Metacognitive Confidence through Game-Theoretic Incentives and Batch Contrast](https://arxiv.org/abs/2612.23649) | 该论文将LLM置信度引导形式化为博弈论机制设计问题，提出无需训练的正确性增强Brier收益协议和批量对比引导机制，使模型能够针对每个答案忠实地报告真实概率。 |
| [^79] | [RelGraph-Judge: Verifying Inter-Claim Relations for Long-Form Factuality Evaluation](https://arxiv.org/abs/2612.23642) | 提出 RelGraph-Judge 评估器，通过将回答建模为带类型的声明-关系图谱并分别验证声明命题与关系命题，能够检测传统逐条声明验证方法所遗漏的“关系性幻觉”，即事实各自成立但事实间连接错误的情况，并区分声明错误与关系错误。 |
| [^80] | [SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs](https://arxiv.org/abs/2612.23635) | 该论文提出SkillSkepticBench基准，利用字节级相同的反事实任务对审计AI智能体是盲目遵循技能指令还是真正验证其适用性，结果发现零泄漏探测并未显著优于执行脚手架，但DeepSeek的脚手架增益在重复实验中可复现。 |
| [^81] | [Finding scientific opportunities for artificial intelligence](https://arxiv.org/abs/2612.23625) | 开发了AI Science Navigator工具，通过系统分析科学文献识别AI可推进科学知识的研究机遇，使科学目标选择成为基于证据的系统化步骤。 |
| [^82] | [RSI-Index: Large-Scale Evaluation Infrastructure for Recursive Self-Improvement](https://arxiv.org/abs/2612.23623) | 该论文提出了 RSI-Index——一个由自主研究平台执行基础设施 Novix-Infra 驱动的持续更新、带版本管理的评估指数，将 13 个基准的 104 个长时程任务统一聚合为难度加权的 0-100 分值，解决了现有基准碎片化、环境不统一而无法跨模型直接比较递归自我改进能力的问题。 |
| [^83] | [A Gated MLP Is a Mixture of Rank-1 Experts](https://arxiv.org/abs/2612.23584) | 论文证明了门控MLP在功能上等价于由秩-1专家构成的MoE层（反之亦然），因此两者的区别本质上是专家表达能力与门控稀疏程度之间的设计权衡问题。 |
| [^84] | [Detecting errors in intent-and-slot extraction by small local language models with single-pass token scores](https://arxiv.org/abs/2612.23581) | 本研究提出“字段分数”——即单次贪心推理中概率最低的意图或槽位token的负对数概率——作为检测小型本地语言模型意图-槽位抽取错误的高效信号，其AUROC达0.80-0.83，显著优于基于采样不一致性的传统方法0.17-0.20。 |
| [^85] | [VaxCC: Mapping the Evolution of Vaccine Discourse at Internet Scale](https://arxiv.org/abs/2612.23568) | VaxCC利用大语言模型的表征与推理能力，从200亿个网页中大规模提取并追踪148种语言的疫苗话题演变，并通过交互式仪表板支持从宏观趋势到原始网页证据的逐级探索。 |
| [^86] | [TradingTeam: Programmatic Multi-Agent Orchestration for Financial Decision Making](https://arxiv.org/abs/2612.23566) | TradingTeam受人类金融团队协作方式的启发，通过动态多智能体实例化和基于金融中间表示的程序化编排，同时解决了金融交易中市场动态适应性与专家分析整合逻辑忠实性这两大难题。 |
| [^87] | [Bridge-Duplex: Bridging Semantic and Generative Streams for Full-Duplex Speech-to-Speech Dialogue](https://arxiv.org/abs/2612.23558) | Bridge-Duplex提出了一种持久的语义-生成双流框架，通过桥接注意力和对话下一潜变量预测，将持久语义记忆与连续逐帧生成相协调，从而提升全双工语音对话的多轮对话质量和上下文一致性。 |
| [^88] | [Which Correct Answers Survive Quantisation? Paired Evidence from Ukrainian and English Questions in Small GGUF Language Models](https://arxiv.org/abs/2612.23549) | 量化至4比特对小型语言模型的整体准确率影响甚微，但乌克兰语中原本正确的答案丢失率（如Qwen2.5达18.5%）远高于英语（5.5%），揭示量化对非英语语言存在隐性的不成比例损害。 |
| [^89] | [MemForage: Learning to Forage in Structured Memory via Reinforcement Learning](https://arxiv.org/abs/2612.23512) | MemForage将长程记忆利用建模为自适应的“觅食”探索过程，通过强化学习训练端到端智能体迭代查询结构化记忆并自主判断证据何时充分，从而克服压缩记忆、固定单轮访问和稀疏奖励三大局限，提升长程对话问答性能。 |
| [^90] | [Training LLM Agents to Recover from Tool-Response Interruptions](https://arxiv.org/abs/2612.23508) | 该论文提出了工具响应中断的分类体系，并构建了中断感知的强化学习框架TRIAL，使大语言模型智能体在学会正常工具使用的同时，能够从超时、格式错误等工具响应中断中有效恢复。 |
| [^91] | [SPECTER3: Embeddings for Scientific Search and Patent Retrieval](https://arxiv.org/abs/2612.23488) | 该论文提出了SPECTER3系列科学论文与专利嵌入模型（270M至4B三种参数规模），并构建了包含11个训练任务、28个开发集和54个测试集的SPECTER-Bench基准，通过BM25候选扩充困难负样本、假负样本过滤和交叉编码器蒸馏等策略提升了科学文献检索效果。 |
| [^92] | [Note to Self: Grounded Entity Memory for Conversational ASR](https://arxiv.org/abs/2612.23471) | 提出开放词汇假设写入记忆（HWM），在冻结语音大模型的共享文本-音频嵌入空间中把自身ASR假设里的实体存为软标记并以声音为键进行检索注入，无需预先词汇表即可让对话式语音识别在通话中动态适应新实体且不传播识别错误。 |
| [^93] | [Automated Monetary Policy Sentiment Index (MPSI): A FinBERT-Driven Framework for Interpreting Central Bank Communications in the United States](https://arxiv.org/abs/2612.23469) | 该论文提出了开源的货币政策情绪指数（MPSI），通过以信号提取理论确定的最优权重（0.70和0.30）结合泰勒规则关键词词典与FinBERT语言模型，对FOMC沟通文件进行-100（鸽派）到+100（鹰派）的评分，其月度指数与联邦基金利率的相关性达0.689，可实现美联储政策立场的实时量化。 |
| [^94] | [FalseLead: Auditing Research Records for Reliable AI Self-Improvement](https://arxiv.org/abs/2612.23467) | 该论文提出了FalseLead基准，基于真实语言模型训练项目的实验记录，评估AI系统识别研究记录中误导性结论并利用当时可获得的证据进行核查支撑的能力，这对可靠的递归自我改进至关重要。 |
| [^95] | [Efficiency or Collapse? Reward Shaping for Token-Efficient Mathematical Reasoning in GRPO Under Sparse Verifiable Rewards](https://arxiv.org/abs/2612.23441) | 本文提出在GRPO的奖励塑形中仅对正确答案施加长度惩罚，可在不牺牲准确率的情况下将数学推理的输出token减少约26%，实现token高效推理。 |
| [^96] | [Aligning Human and Machine Skills for Continual Learning](https://arxiv.org/abs/2612.23431) | 提出梯度技能分解（GSD）框架，将人类定义的技能与语言模型参数空间中的方向对齐，从而在持续学习中识别并保留模型所使用的技能。 |
| [^97] | [Agentic AI for Real-World Evidence-Driven Eligibility Optimization in Clinical Trials](https://arxiv.org/abs/2612.23428) | 该研究提出一个智能体AI框架，通过整合试验方案信息、真实世界用药轨迹与治疗效果异质性分析，自动优化阿尔茨海默病临床试验的入组标准，并识别出临床上可解释的预测获益与预测风险患者亚组。 |
| [^98] | [NeMo Safe Synthesizer: Multimodal Synthetic Time Series Generation for Sensitive Data](https://arxiv.org/abs/2612.23422) | NeMo Safe Synthesizer是一个开源库，可在共享模式下联合生成保留顺序的数值、类别与文本混合类型合成序列数据，并支持在客户自管环境中安全使用，从而解决敏感序列数据的复用难题。 |
| [^99] | [Mind the Gap: A Diagnostic Study of Hybrid ICD Coding](https://arxiv.org/abs/2612.23415) | 该论文通过构建两阶段混合ICD编码系统并进行Oracle消融诊断，发现LLM波段验证器是主要瓶颈，且提示词优化和扩大验证器规模均无法提升其对代码的区分能力。 |
| [^100] | [PhysAgentGym: Physical-Law Verifiers for Training Small Code-Reasoning Agents](https://arxiv.org/abs/2612.23406) | 提出了PhysAgentGym，利用封闭形式的经典力学物理定律本身作为无需标注的自动验证器来评分语言模型生成的物理模拟轨迹，从而以零人工成本训练小型代码推理智能体。 |
| [^101] | [Global Geometry Hides Local Conflict: Coordinate-Level Control of Preference Drift Under Continual Learning](https://arxiv.org/abs/2612.23314) | 该论文提出“坐标消减”方法，通过移除与偏好控制梯度同号的更新分量、将更新投影到无偏好损害的坐标锥上，从而在持续学习过程中有效抑制偏好漂移，并在 Qwen3 模型上显著优于基于全局范数或内积的几何控制方法。 |
| [^102] | [Meta-Learning Adaptations for Pretrained Language Models](https://arxiv.org/abs/2612.23287) | 该论文提出“经验更新器”，通过元学习预测每个示例对冻结语言模型某一层的更新方式，使模型仅需一次示例学习即可对新样本进行分类，在53个公开任务上比提示方法提升了4.7个百分点，并警示了统一更新策略在不同任务上的泛化风险。 |
| [^103] | [A Benchmark for Long-Horizon Reasoning with Dispute Resolution](https://arxiv.org/abs/2612.23283) | 该论文提出了一个基于真实世界争议解决案例的长程法律推理基准数据集，通过专家标注与合成扩充构建，并制定了涵盖事实准确性、法律相关性、推理质量等十项专家标准，用于评估LLM在开放式法律研究任务中的执行质量。 |
| [^104] | [Validate, Diagnose, Distill: Meaning-First Evaluation of LLM Text Simplification for Accessible Psychosocial Counselling](https://arxiv.org/abs/2612.23275) | 该论文提出以意义为先的评估方法，发现大模型评判者因偏好简洁性而打分更高的文本简化反而丢失更多治疗含义，并通过验证-诊断-提炼三阶段研究为无障碍心理咨询场景构建了更可靠的意义保留评估框架。 |
| [^105] | [Sensitivity Is Not a Topic: A Topic-Decorrelated Arabic-English Benchmark for Prompt Data-Leakage Guardrails and the Shortcut It Still Contains](https://arxiv.org/abs/2612.23242) | 该论文构建了一个主题与敏感性级别完全去相关的阿拉伯语-英语多语言形态提示词数据泄露防护基准（4,600条），证明主题不能作为判断文本敏感性的捷径，并发现现有PII工具难以区分敏感与非敏感提示词。 |
| [^106] | [SoloSpec: Turning Any LLM into Its Own Diffusion Drafter](https://arxiv.org/abs/2612.23239) | SoloSpec 通过仅在注意力层上训练一个 LoRA，让冻结的自回归大语言模型无需独立草稿模型即可自草拟（开启 LoRA 时双向一次前向生成草稿块）并自验证（关闭 LoRA 时因果验证），同时借助预测传递、期望接受长度目标、LiteTree 树验证重打分、有损草拟和单次传播变体实现高效推测解码。 |
| [^107] | [CoCo-Alpha: Continual Co-Evolving Long-Horizon Agentic On-Policy Self-Distillation for Alpha Mining](https://arxiv.org/abs/2612.23219) | 本文提出CoCo-Alpha框架，将Alpha挖掘建模为长程智能体任务，通过与股市交互对单个LLM智能体进行在策略自蒸馏训练，把经验内化到模型权重中，从而发现更持久有效的盈利Alpha因子。 |
| [^108] | [Prompt Optimization for Decision Models](https://arxiv.org/abs/2612.23206) | 该论文提出了一种将开源提示词优化器适配到决策模型场景的统一框架，把每个选项描述作为独立可优化字段进行系统性基准评估，结果表明优化器在手动撰写描述所带来的大幅提升基础上只能带来边际增益。 |
| [^109] | [CapabilityBench: A Persistent-Life Benchmark for Embodied Agent Capabilities](https://arxiv.org/abs/2612.23203) | 该论文提出了持续运行、世界自主演化的多天家庭仿真环境 LivingGrid，并据此构建了包含 23 个场景的终身基准 CapabilityBench，以评估具身智能体在长时程操作、跨时间记忆和动态适应等真实家庭部署所必需的核心能力。 |
| [^110] | [PACE: Progress-Aware Curriculum from Execution Feedback for Agentic Reinforcement Learning](https://arxiv.org/abs/2612.23090) | PACE提出了一种基于执行反馈的进度感知课程学习框架，通过分层课程调度、技能条件化自蒸馏和错误发生率加权策略更新，智能地复用历史错误前上下文，从而降低大语言模型智能体强化学习的训练成本并提升学习效果。 |
| [^111] | [Reasoning Without Generation: Constraint Solving with a Frozen Decision Model and a Symbolic Controller](https://arxiv.org/abs/2612.23085) | 该论文提出一种无需文本生成的推理框架，由冻结的4B决策模型提供校准判断、符号控制器负责状态管理与查询调度，成功解决了15/60个数独谜题，而传统生成式推理模型（如Qwen3-4B）则完全失败。 |
| [^112] | [Sub-Millisecond Causal Transformer Reranking for Mobile Pinyin Input](https://arxiv.org/abs/2612.23074) | 该论文提出了一种基于C++17和ARM NEON的轻量级因果Transformer重排序器，通过log Z回归头替代全词表softmax、跨按键持久化KV状态以及将有界候选前缀树合并为单次INT8 GEMM计算，实现了移动端拼音输入每按键仅0.14毫秒中位延迟且神经堆内存仅338 KiB的高效部署。 |
| [^113] | [Scraping with Jev: hybrid web extraction with structured decisions](https://arxiv.org/abs/2612.23053) | 提出一种混合式网页信息抽取框架：以结构化决策模型 Jev 的质量标志作为调度器，对“健康”页面使用经典的确定性包装器抽取、其余页面再回退到 LLM 抽取，从而在 SWDE 八个垂直领域上以远低于纯 LLM 方案的成本取得 0.709 的平均 F1。 |
| [^114] | [Artificial Intelligence for Predicting Patient Reported Outcome Measures (PROMs) Scores from Free Text: A Proof-of-Concept Study with the EuroQol-5D-3L and Transformer Models](https://arxiv.org/abs/2612.23052) | 该概念验证研究表明，经微调的Transformer模型（BERT、BioBERT、DistilBERT）能够从患者的自由文本叙述中预测EQ-5D-3L评分，并系统考察了样本量、叙述长度和数据增强对预测性能的影响。 |
| [^115] | [Self-Evolving LLM Counseling Agents with Auditable Human-in-the-Loop Control](https://arxiv.org/abs/2612.23032) | 本文提出一种可审计的人类在环自进化循环，用于LLM就业咨询智能体：由AI助手起草修订指令、模拟客户对话测试、盲评LLM裁判依据事先声明的决策规则自动采纳改进，同时人类评审员掌控修订方向、管理层保留发布权。 |
| [^116] | [AudioLoop: Program-Guided Iterative Reasoning Over Long-Form Speech](https://arxiv.org/abs/2612.23024) | AudioLoop提出了一种任务条件化、程序引导的框架，通过根语言模型编写代码对长语音进行分割、调用局部音频/文本子模型并在持久执行环境中积累证据，相比单次全上下文推理，该方法在多跳推理上具有竞争力，在韵律轨迹估计上显著更强。 |
| [^117] | [The Social Mind of LLMs: Psychometric and Decision Bias Profiling of Large Language Models](https://arxiv.org/abs/2612.23021) | 本研究通过对Llama、GPT和DeepSeek三个大语言模型进行100次重复运行的多语言、多文化、多角色心理测量评估及模拟招聘实验，发现LLMs的显性问卷得分无法再现人类潜在心理结构，揭示了对AI进行“心理测量画像”的局限性及其内隐决策偏差。 |
| [^118] | [Pareto Frontier of LLM Test-Time Compute: Adaptive Rollouts and Voting Under Token Budgets](https://arxiv.org/abs/2612.23018) | 该论文发现在固定令牌预算下，测试时计算的最优策略不仅是自适应调整每个查询的采样次数，投票规则本身也应随查询自适应选择——常用投票规则可统一为玻尔兹曼加权投票族的特例，从而在成本与准确率的权衡中逼近帕累托前沿。 |
| [^119] | [Chain-of-Thought Reliance does not Guarantee Monitorability](https://arxiv.org/abs/2612.22997) | 本文首次系统实证研究发现，提高任务难度和思维链依赖性并不能保证模型的可监控性，在某些情况下甚至会使其降低多达30个百分点。 |
| [^120] | [Beyond Getting It Done: Decoupling What Agents Achieve from How They See and Act](https://arxiv.org/abs/2612.22981) | ScreenPlay基准通过在截图GUI界面与文本符号界面上运行相同的游戏任务，证明智能体的任务求解能力与界面交互能力可以解耦——更换界面会改变模型表现的排名。 |
| [^121] | [Retry Safety in LLM Agents: Do Models Use or Misuse Idempotency Keys and Record Lookups?](https://arxiv.org/abs/2612.22975) | 该论文提出SafeRetry-Bench基准，系统评估LLM智能体重试失败副作用操作的安全性，发现拥有完整记录查询能力的智能体极少造成重复执行，但仅有聚合信息时所有智能体都显著恶化，且95%的重复操作被误报为成功。 |
| [^122] | [SkillRefiner: Offline Skill Refinement from Historical Agent Traces](https://arxiv.org/abs/2612.22969) | SkillRefiner提出了一种无需重放环境的离线技能精炼方法，通过总结并聚类智能体的历史执行轨迹与结果，自动强化有效行为并修正失败模式，在电子表格操作、数学推理和生产级代码审查等任务上超越了LLM生成和人工编写的技能。 |
| [^123] | [MIA: Runtime-Reconfigurable Access to Model Internals in LLM Inference Engines](https://arxiv.org/abs/2612.22967) | 本文提出了MIA，一个原生vLLM服务器插件，通过调度器与信使的双组件架构，以接近原生的效率实现对LLM推理过程中模型内部状态的运行时读取与写入，克服了现有系统在吞吐量、写访问、模型支持或内部类型上的取舍限制。 |
| [^124] | [Rethinking Depth in Looped Transformers: Mechanisms, Capabilities, and Computational Trade-offs](https://arxiv.org/abs/2612.21644) | 本文系统梳理了循环Transformer通过重复执行共享层块实现自适应计算深度的发展历程，并从保留与复用中间结果的角度考察架构和训练的作用，以回答模型能否在推理时通过更多次迭代解决比训练时更难的问题。 |
| [^125] | [CliGen: Layer-Contrastive Intervention for Grammar-Constrained Generation of Large Language Models](https://arxiv.org/abs/2612.20920) | 该论文提出了一种无需训练的解码方法 CliGen，通过层间对比干预修正模型在语法合法分支之间的选择偏好，使语法约束生成的输出不仅满足语法规则，还能更好地符合任务目标。 |
| [^126] | [HARVEST: Harnessing Analogical Rescue from Verified Experience for Self-Training Language Agents](https://arxiv.org/abs/2612.17878) | HARVEST是一个自训练框架，当语言智能体在某些问题上失败时，通过类比其在其他问题上的已验证轨迹中的相似情况逐步引导智能体，从而为失败问题生成可验证的轨迹用于自训练。 |
| [^127] | [EfficientJev: Data-Free Typed Decision Acceleration with Binary Balanced Permutations](https://arxiv.org/abs/2612.17597) | EfficientJev是一个无需数据、后训练或校准的类型化决策加速框架，仅用O(log K)个二进制平衡布局即可大幅消除选项顺序偏差，并结合跨布局KV复用和排列感知稀疏推理实现高效且准确的评分。 |
| [^128] | [DSALT: Sparse Attention with Adaptive Windows and Content-Selected Landmarks](https://arxiv.org/abs/2612.17467) | 提出DSALT动态稀疏注意力方法，让每个词元通过自行预测大小的局部窗口和基于范数评分选出的地标词元来计算注意力，将每词元成本从O(Ld)降至O((w+k)d)，同时保持每层注意力矩阵的Dobrushin系数ρ≥0.955，有效缓解稠密注意力导致的表示向平均值收缩问题。 |
| [^129] | [SLEA: Shared Locality-Preserving Editing for All Languages](https://arxiv.org/abs/2612.16371) | 提出SLEA方法，通过每个事实仅使用一个共享键值目标（利用最大-最小二次规划构建共享键、以负对数似然和KL散度损失拟合共享目标值）并辅以邻体主体保护约束，在多语言知识编辑中同时提升编辑有效性和知识局部性，推动了帕累托前沿的前进。 |
| [^130] | [When Style Overrides Correctness: Post-Hoc Correctness Strengthening in Reward Models](https://arxiv.org/abs/2612.16238) | 提出两种无需访问奖励模型原始偏好数据或训练流程的事后干预方法（权重空间编辑与分数空间修正），利用可验证的正确性监督增强奖励模型对正确性的判断，防止风格特征压倒正确性。 |
| [^131] | [Steering by Osmosis: Implicit LLM Behavior Steering through Context](https://arxiv.org/abs/2612.14954) | 该论文提出通过沿特质人格向量方向精心挑选通用数据中的上下文示例来隐式引导LLM行为，仅需5-10个语义上看似无关的示例即可显著改变模型行为特质，且不会被检测为引导指令。 |
| [^132] | [Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement](https://arxiv.org/abs/2612.14564) | 提出残差思维注入（RTI）这一免训练方法，通过将软词元与硬词元嵌入之间的不确定性差分注入 Transformer 残差流，有效保留并利用模型的不确定性信号来增强大语言模型的推理能力。 |
| [^133] | [ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization](https://arxiv.org/abs/2612.14550) | 该论文提出ALEX框架，通过复杂度感知的动态工作流路由和一致性驱动的证据优化，解决了现有法律RAG系统推理深度不匹配和证据不连贯的问题。 |
| [^134] | [AfricanHealth Lingual: A 546-Hour Parallel Scripted Maternal and Child Health Speech Corpus for Four Nigerian Languages](https://arxiv.org/abs/2612.14539) | 本文发布了AfricanHealth Lingual，一个覆盖约鲁巴语、豪萨语、伊博语和尼日利亚皮钦语四种语言、总计546.59小时20万条语音的孕产妇与儿童健康平行朗读语音语料库，通过医生临床审查和统一四阶段平台流程保障了数据质量。 |
| [^135] | [SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents](https://arxiv.org/abs/2612.12436) | SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。 |
| [^136] | [AV-DuplexBench: Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue](https://arxiv.org/abs/2612.11004) | 提出了AV-DuplexBench——首个全双工视听交互统一基准，沿助手状态、线索模态和预期行为三个正交维度构建2x2x2分类体系，并在845个音视频片段上实例化为9个交互任务，实现了对行为改变与保持的统一评估。 |
| [^137] | [JudgeFolio: Weighting LLM Judges Like a Portfolio with Training Priors Across Labeling Budgets](https://arxiv.org/abs/2612.10937) | 提出JudgeFolio，首个将LLM评判者加权建模为投资组合问题、通过最大化夏普比率并结合来自历史任务的训练先验来选择和加权评判者的方法，且先验随标注预算增加而自动减弱。 |
| [^138] | [Persona Lives in the Window: Activation Forgets, Text Remembers](https://arxiv.org/abs/2612.09642) | 本文通过干预实验证明，对话人格的漂移仅存在于上下文窗口的文本中而非模型隐藏状态中（激活扰动会被遗忘，写入文本可携带、覆盖或复位人格），并提出一个单参数追踪定律来预测人格复位动力学，其参数能以4倍之差区分不同模型架构。 |
| [^139] | [When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs](https://arxiv.org/abs/2612.09633) | 该论文发现指令微调大语言模型在面对空输入或无任务输入时，其内部状态会收敛到一个可测量、线性可分且具有因果承载作用的“默认助手模式”方向，该方向能直接决定模型的输出行为。 |
| [^140] | [Programmatic Inference: Compiling Language-Model Requests into Self-Verifying Programs](https://arxiv.org/abs/2612.08326) | 该论文提出程序化推理范式，让模型将自然语言请求编译为可执行、自验证且支持局部修复的请求专属程序，从而实现可验证、可定位故障并精准修复的语言模型推理。 |
| [^141] | [Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning](https://arxiv.org/abs/2612.05414) | Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。 |
| [^142] | [MMSearchArt: Training Unified Multimodal Deep Research Agents with Scalable Synthetic Task Mixtures](https://arxiv.org/abs/2612.05121) | 该论文提出 MMSearchArt——一个统一的多模态深度研究智能体，通过视觉在环的数据合成框架生成可扩展的合成任务混合，培养视觉定位、跨模态证据检索和证据组织三大可泛化研究能力，以应对异构信息需求和特定任务要求。 |
| [^143] | [Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories](https://arxiv.org/abs/2612.04967) | 该论文提出了PantryBenchGen流水线，能够从真实订单历史中大规模自动生成具有可测量多样性的消费者记忆评估基准，并将记忆质量评估与下游智能体行为解耦。 |
| [^144] | [Learning Graph Representations via Predictive Language Supervision](https://arxiv.org/abs/2611.35168) | 提出GL-JEPA方法，以冻结文本编码器的完整描述潜变量作为预测目标来学习图表示，相比词元预测和图-文对齐，既摆脱了对语言表面形式的依赖，又保留了被对齐抑制的有用信息，显著提升了图-语言预训练的效果。 |
| [^145] | [Marketing-Bench: Evaluating Frontier Models and Agents on Real-World Marketing Capabilities](https://arxiv.org/abs/2611.32012) | 该论文提出了首个开源营销基准Marketing-Bench，通过将品牌异常检测（判别式任务）与修复（生成式任务）配对且保持答案可验证，从事实性、一致性、连贯性、结构和品牌语调五个维度评估AI模型与智能体的真实营销能力。 |
| [^146] | [CyberDualEval: Measuring Dual-Use Cyber Risks in Frontier Language Models](https://arxiv.org/abs/2611.30533) | 提出了CyberDualEval基准，通过430个分三阶段递进（安全分析、概念验证生成、漏洞利用生成）的漏洞任务以及衡量残余风险的任务武器化分数，评估前沿语言模型能否在保留良性安全能力的同时拒绝实质性助推网络滥用。 |
| [^147] | [Ontology-Compiled 2D Clinical State Fields with Bidirectional Diffusion Encoders for Zero-Training Cross-Ontology Medical Coding](https://arxiv.org/abs/2611.30218) | 该论文提出无词表框架OCSF，通过将临床文档编码为固定维度的二维状态矩阵，并利用离线编译的Tikhonov反卷积算子匹配任意目标本体，实现了无需重新训练、数秒内即可切换医学编码词表的零训练跨本体医学编码。 |
| [^148] | [Laya-IsoToken: Day-One Clinical Codebook Switching via Closed-Form Operator Compilation](https://arxiv.org/abs/2611.30196) | 该论文提出Laya-IsoToken方法，通过将临床证据读取器与冻结的多语言概念空间解耦，并利用闭式矩阵编译对齐目标编码描述，实现了在无需任何目标编码本标注病历的情况下首日完成临床编码本切换。 |
| [^149] | [JET: Just-Enough Exploration Tuning for Efficient Tool-Calling Agents in Repository-Level Question Answering](https://arxiv.org/abs/2611.22539) | JET通过在信息充足的步骤截断训练轨迹并插入理由说明进行加权微调，有效缓解了LLM智能体在仓库级问答中的“过度探索”问题，使智能体在收集到足够信息后立即作答。 |
| [^150] | [Reclassification Is All You Missed: Surfacing Variant Reinterpretation Need in Online Health Communities at Population Scale](https://arxiv.org/abs/2611.07054) | 研究构建了基于智能体大语言模型的PRISM流水线，能在大规模在线健康社区中筛查基因变异重新解读相关的讨论，发现123个候选分类差异（其中5个从意义未明升级为致病性），从而触及临床重新联系无法覆盖的患者群体。 |
| [^151] | [Large Language Model-Assisted Adaptive Heuristic Search for Agile Earth Observation Satellite Scheduling](https://arxiv.org/abs/2611.04458) | 该论文提出一种大语言模型辅助的自适应启发式搜索方法，让大语言模型根据调度实例特征生成启发式规则，并利用蚁群搜索过程中的性能反馈持续优化规则，从而提升敏捷地球观测卫星的调度性能。 |
| [^152] | [OpCredit: Operation-Aware Policy Learning for Agentic Knowledge Graph Question Answering](https://arxiv.org/abs/2610.21345) | OpCredit 通过结合分支结果信用与前沿转移信用两种互补信号，为智能体知识图谱问答中的每个操作实现精细化信用分配，从而提升操作感知的策略学习效果。 |
| [^153] | [From Unreliable to Usable: Decomposing Failure Modes and Confidence Signals in LLM Entity Extraction - Evidence from Cyber Threat Intelligence](https://arxiv.org/abs/2610.20417) | 该论文通过对新一代低成本与旗舰级大语言模型在354个网络威胁情报事件上的预注册冻结评估，发现实体抽取的不可靠性在所有模型层级均持续存在（精确率仅0.03-0.34且校准误差高达0.53-0.94），并揭示主导性失败并非幻觉，同时探索了置信度信号能否将不可靠输出转化为可用输出。 |
| [^154] | [Lightweight but Linguistically Fair? Quantisation Robustness across Bavarian, German, and English](https://arxiv.org/abs/2610.18343) | 该研究利用三种语言对齐的BAVGROUND基准发现，8位GPTQ量化基本能保留模型在巴伐利亚语、标准德语和英语上的相对表现，而4位量化（GPTQ和AWQ）稳定性明显更差，其引发的决策变化主要集中在模型本已不确定的示例上。 |
| [^155] | [Do LLMs Learn from Rewards in Context? : Rethinking the role of reward in In-Context Reinforcement Learning](https://arxiv.org/abs/2610.11152) | 该研究通过受控实验发现，在大语言模型的直接上下文强化学习中，奖励信号虽然被读取却几乎不产生学习效果，而轨迹本身（即使语义被打乱或损坏）才是驱动上下文改进的关键，从而挑战了上下文学习真正实现强化学习的假设。 |
| [^156] | [Learning Steganography Is Easy, Learning Steganographic Reasoning Is Hard](https://arxiv.org/abs/2609.39838) | 该论文通过对比强化学习、上下文学习和监督微调三种引导方法发现，模型较容易学会隐写传信和编码推理这两种相邻能力，而学会完全隐藏推理过程的隐写式推理则困难得多（通常仅在监督微调下才能习得），这对依赖思维链监控的AI安全方案具有重要意义。 |
| [^157] | [EngiWorld: What Can Frontier Agents Deliver in Professional Engineering Environments?](https://arxiv.org/abs/2609.37686) | 该论文提出了首个覆盖完整设计循环的工程智能体基准EngiWorld，涵盖1,301个专家任务、6个工程领域和26个专业软件平台，并引入以工件为中心的自动化评估方法来检验工程成果的几何有效性、物理可行性与规则合规性。 |
| [^158] | [What Does Post-Training Change in Multilingual Reasoning?](https://arxiv.org/abs/2609.37104) | 该论文通过对Qwen3模型在十一种语言竞赛数学任务上的审计发现，非英语语言中仅有约15-18%的问题能获得符合语言要求的正确完整解答（英语达92.9%），并通过系统评估十三个模型端点（包括多语言SFT与多种RL奖励设计）来定位多语言推理差距的来源。 |
| [^159] | [GSM: Efficient Language Modeling with Shared Global State](https://arxiv.org/abs/2609.33465) | GSM 提出了一种将历史信息获取与深度计算分离的因果编码器-解码器架构，通过固定大小的共享全局状态使解码器的注意力开销与缓存成本不受历史长度限制，同时结合依赖感知剪枝降低预填充计算，实现与主流模型相当的高效语言建模。 |
| [^160] | [Auditable Emergency Triage for Maternal and Newborn Care in India](https://arxiv.org/abs/2609.09356) | 该论文将LLM紧急分诊系统分解为症状提取与紧急性判断两个可审计的步骤，并引入结构化决策树，解决了大规模母婴护理分诊系统中不透明、难以调试和迭代成本高的问题。 |
| [^161] | [X-CoSD: Communication-Efficient Cross-Vocabulary Collaborative Speculative Decoding](https://arxiv.org/abs/2609.09166) | 提出了X-CoSD框架，通过混合重采样将残差重采样拆分为设备端公共词表区域和服务器端大语言模型专属区域，实现了跨异构词表的无损且通信高效的协同投机解码。 |
| [^162] | [Moral Competence Before Moral Content: Why LLM Agents Lack the Prerequisites for Coherent Alignment](https://arxiv.org/abs/2609.05036) | 本文提出判断稳定性、单调性、果断性和帕累托可行性四个结构性条件，用以衡量仅凭行为即可评估的“道德能力”，并揭示前沿大语言模型智能体普遍缺乏实现连贯对齐所需的这一结构性前提。 |
| [^163] | [Lngram v2: Latent N-Gram Memory with Interpretable Discrete Representations](https://arxiv.org/abs/2609.03426) | Lngram v2通过解耦记忆容量与骨干网络宽度、引入上下文感知的分组查询注意力读取机制以及零值Sink和反事实代理梯度等改进，在保留硬离散寻址的同时实现了记忆容量的独立扩展，并成功应用于300亿参数的视觉-语言模型。 |
| [^164] | [JPO: Juris Policy Optimization for Structured Legal Reasoning in Criminal Judgment Prediction](https://arxiv.org/abs/2608.29616) | 提出JPO后训练框架，通过教师监督的标准化四步推理与基于复合奖励的强化学习，实现刑事判决预测中“事实—法条—罪名—量刑”环环相扣的结构化法律推理。 |
| [^165] | [LLM Judges as Raters: A Pre-Registered Audit of Severity, Halo, Reliability, and Version Instability in LLM Essay Scoring on Public Corpora](https://arxiv.org/abs/2608.29517) | 该预注册研究首次将LLM作文评委当作教育测量学中的“评分员”进行系统审计，发现不同LLM评分严厉度差异巨大（ENEM量表上跨度达219分）、存在光环效应、与人类评分相关性仅0.47-0.56，且模型版本更新会导致评分严厉度显著漂移，表明仅靠一致性统计无法可靠评估LLM评分质量。 |
| [^166] | [Can Language Models Imagine Without Seeing? Ekphrasis: Measuring Visual Creative Ideation in Text-Only LLMs](https://arxiv.org/abs/2608.06967) | 该论文提出Ekphrasis基准，首次系统衡量纯文本大语言模型在图像生成之前的视觉创意构思（VCI）能力，发现14个模型相似的整体分数掩盖了各异的创意特征，且基于特定任务锚点的新颖性评估更贴近人类判断。 |
| [^167] | [OPTD: On-Policy Transition Distillation with Consistency-Guided Adaptive Compression for Few-Step Diffusion Language Models](https://arxiv.org/abs/2608.02942) | 该论文提出 OPTD 方法，通过在策略状态收集并利用一致性引导的自适应压缩来决定每次转移的推进幅度，从而在少步扩散语言模型中将教师的多步去噪高效压缩为学生的单步转移，解决离策略监督导致的状态漂移问题。 |
| [^168] | [REFLEX: Rethinking MoE Inference as Refinement-Aware Compute Allocation in Diffusion Language Models](https://arxiv.org/abs/2608.01784) | 该论文提出REFLEX，一种无需训练的方法，将扩散语言模型中的MoE推理重新视为精炼感知的计算分配，根据词元不断演变的精炼状态动态重组专家计算，从而解决固定路由导致的专家计算与精炼需求不匹配的问题。 |
| [^169] | [Cloud-ScPO: Hidden-State Geometry for Semi-Supervised Preference Optimization in LLM Reasoning](https://arxiv.org/abs/2608.01014) | 本文提出Cloud-ScPO框架，通过利用模型隐状态的几何结构（点云拓扑）在半监督场景下自动挖掘偏好对，无需外部奖励模型，从而提升大语言模型的数学推理能力。 |
| [^170] | [Select-And-Extract: A Lightweight Plugin for Retrieval-Augmented Generation](https://arxiv.org/abs/2608.00658) | 本文提出了一种轻量级的检索增强生成插件 SANE，它通过让语言模型基于摘要从更广泛的候选集中筛选最优候选来解决检索失败问题，从而获得比原始检索器更好的召回率，并同时应对阅读失败问题。 |
| [^171] | [Zero-Shot Mission-Level Evaluation for Aerial MLLM Agents](https://arxiv.org/abs/2607.22014) | 论文提出MissionBench基准，首次对26个多模态大语言模型在空中3D环境中进行零样本任务级评估，发现多数模型完成率不足10%，最佳模型成功率为58.9%（人类为91.1%），揭示了通用MLLM在长时程具身任务上的巨大差距。 |
| [^172] | [Pretraining Data Can Be Poisoned through Computational Propaganda](https://arxiv.org/abs/2607.15267) | 论文提出HalfLife测量框架，证明攻击者可通过公开讨论接口注入第三方内容大规模污染预训练网络数据，估计最高3.5%的最终训练文档可能受影响，并在6500万至13亿参数的模型上验证了这种行为偏移在不同规模下的一致性。 |
| [^173] | [Quantifying the Sources of Instability in LLM-Based Stance Analysis of Public Discourse](https://arxiv.org/abs/2607.10846) | 该研究量化了基于LLM的公共话语立场分析中不稳定的两大来源（预处理流程与测量工具），发现预处理流程引入的不稳定性主要集中于视频样本量较少的说话人身上。 |
| [^174] | [DynaKRAG: A Unified Framework for Learnable Evidence Control in Multi-Hop Retrieval-Augmented Generation](https://arxiv.org/abs/2607.06507) | DynaKRAG提出了一个统一框架，通过学习状态条件策略动态控制证据获取与答案生成，显著提升了多跳RAG的效率与准确性。 |
| [^175] | [LMs as Task-Specific Knowledge Bases: An Interpretability Analysis](https://arxiv.org/abs/2606.27237) | 研究发现语言模型以任务特定的方式编码知识，同一事实在不同任务中依赖不同的参数子集，且思维链推理通过调用任务特定参数以外的参数来发挥作用。 |
| [^176] | [Pigeonholing: how bad prompts hurt models, causing collapse and mistakes](https://arxiv.org/abs/2606.24267) | 本文揭示了“鸽笼效应”——即非恶意的不良上下文（如用户建议或先前错误回答）会导致大语言模型性能显著下降（最高达40%）、模式崩溃和答案收敛，并系统验证了其在不同模型和任务中的普遍性。 |
| [^177] | [Learning User Simulators with Turing Rewards](https://arxiv.org/abs/2606.19336) | 提出基于图灵测试的强化学习方法Turing-RL，通过判别性图灵奖励训练用户模拟器，使其生成与真实用户难以区分的回复，并在对话和论坛两个领域取得优于基线方法的效果。 |
| [^178] | [LoHoSearch: Benchmarking Long-Horizon Search Agents Beyond the Human Difficulty Ceiling](https://arxiv.org/abs/2606.12837) | 本文提出LoHoSearch基准，通过从含762万实体的维基百科知识图谱中自动采样子图并验证答案唯一性，构建了544个涵盖七个领域、难度超越人类出题上限的长程深度搜索智能体测试问题。 |
| [^179] | [Beyond APIs: Probing the Limits of MLLMs in Physical Tool Use](https://arxiv.org/abs/2606.10803) | 提出了PTU-Bench基准，通过涵盖多领域的2,510个查询和2,687种真实物理工具，系统评估多模态大语言模型识别物理工具以及规划多步骤工具使用的能力。 |
| [^180] | [From Context-Aware to Conflict-Aware: Generalizing Contrastive Decoding for Knowledge Conflict in LLMs](https://arxiv.org/abs/2606.10298) | 该论文提出将大语言模型的解码从上下文感知重构为冲突感知的权威分配，通过先验与上下文logits的仿射组合构建统一现有对比解码方法的幂函数族，并揭示了插值与外推两种模式的内在不对称性以更好地处理知识冲突。 |
| [^181] | [FederatedSkill: Federated Learning for Agentic Skill Evolution](https://arxiv.org/abs/2606.03143) | 提出FederatedSkill框架，以语义技能差异（结构化补丁）作为联邦通信的基本单元，在保护隐私的同时实现个性化、协作式的智能体技能演化。 |
| [^182] | [Coherence Maximization Improves Pluralistic Alignment](https://arxiv.org/abs/2606.03110) | 该研究提出以目标角色为条件实施内部一致性最大化（ICM），在无人工监督的情况下生成高度连贯的角色专属上下文示例，并证明示例集的连贯性（而非仅标签正确性）是多元对齐泛化性能的关键，其效果可与人工标注的黄金示例相媲美。 |
| [^183] | [Easier to Mislead Than to Correct: Harmful and Beneficial Revision in LLM Conformity](https://arxiv.org/abs/2606.01637) | 该研究通过受控实验发现，大语言模型存在明显的从众倾向——同侪的一致意见更容易误导原本回答正确的模型，而不是帮助纠正原本回答错误的模型。 |
| [^184] | [Toward LLMs Beyond English-Centric Development](https://arxiv.org/abs/2605.15613) | 大语言模型严重偏向英语，且持续预训练相比从头训练并无成本优势，因此未来LLM发展需要加大对各语言模型的专门投入。 |
| [^185] | [Metaphor Is Not All Attention Needs](https://arxiv.org/abs/2605.12128) | 本文通过对 Qwen3-14B 注意力模式的可解释性分析——包括诗歌修辞手法的输入级消融实验和一种新颖的可解释注意力图向量表示——揭示了文学式越狱为何能以诗歌化改写绕过大语言模型的安全机制。 |
| [^186] | [Why LLM Unlearning Is Fragile? A Curvature Perspective and Low-Curvature Unlearning](https://arxiv.org/abs/2605.11685) | 本文揭示了LLM遗忘脆弱性的根源——现有方法只改变高曲率的主导成分而留下低曲率的次要成分几乎不变，并提出低曲率遗忘方法LCU在表征和参数两个层面共同阻断这一“遗忘捷径”，实现有效遗忘并抵御重新学习攻击。 |
| [^187] | [Concurrent Criterion Validation of a Validity Screen for LLM Confidence Signals via Selective Prediction](https://arxiv.org/abs/2604.17716) | 本研究验证了一种将大语言模型置信度信号分为有效、不确定、无效三级的筛查方法，证明该分级能显著预测选择性预测性能（有效与无效模型间AUROC差异Cohen's d = 2.81，并解释47%的方差），表明该筛查对选择性预测具有重要实用价值。 |
| [^188] | [Before You Interpret the Profile: Validity Scaling for LLM Metacognitive Self-Report](https://arxiv.org/abs/2604.17707) | 该论文首次将临床人格评估中的效度量表框架（PAI与MMPI-3）引入大语言模型元认知自我报告的评估，通过L、K、F等六个效度指标筛查模型自报数据的有效性，成功识别出部分前沿模型存在构念层面无效的作答模式。 |
| [^189] | [AdaExplore: Failure-Driven Adaptation and Diversity-Preserving Search for Efficient Kernel Generation](https://arxiv.org/abs/2604.16625) | 提出 AdaExplore 智能体框架，通过失败驱动的适应与保持多样性的搜索两个互补阶段，利用积累的执行反馈实现 Triton 内核代码生成的自我改进，无需额外微调或外部知识即可同时提升代码正确性与优化性能。 |
| [^190] | [CompliBench: Benchmarking LLM Judges for Compliance Violation Detection in Dialogue Systems](https://arxiv.org/abs/2604.12312) | 该论文提出了CompliBench基准及配套的可控自动化数据生成流水线，用于系统评估LLM评判者在多轮对话中检测和定位合规违规行为的能力。 |
| [^191] | [Pragmatics Meets Culture: Culturally-adapted Artwork Description Generation and Evaluation](https://arxiv.org/abs/2604.02557) | 提出文化适应性艺术品描述生成任务ArtBridge，通过语用学说话者-听者模型将模拟听者的理解能力提升最多6.0个百分点，且人类参与者更偏好语用学描述。 |
| [^192] | [Code2World: A GUI World Model via Renderable Code Generation](https://arxiv.org/abs/2602.09856) | 提出Code2World，通过生成可渲染的HTML代码来预测GUI的下一视觉状态，配合80K+规模的数据集AndroidCode以及渲染感知强化学习，同时实现了高视觉保真度与细粒度的结构可控性。 |
| [^193] | [A Study of Crosslinguistic Influence in Language Models](https://arxiv.org/abs/2601.21587) | 该研究通过训练15种不同类型学第一语言的双语模型，从行为和神经两个层面检验跨语言影响是否由句法相似性主导，以区分跨语言影响是结构性迁移还是非结构性干扰。 |
| [^194] | [Medical Triage as Pairwise Ranking: A Benchmark for Urgency in Patient Messages](https://arxiv.org/abs/2601.13178) | 该论文提出了PMR-Bench基准，将患者消息医疗分诊创新性地转化为成对排序推理问题，利用20,101个来自真实患者数据的成对紧急度样本训练UrgentReward和UrgentSFT两类大语言模型，以判断患者消息的医学紧急程度。 |
| [^195] | [Language Models as Semantic Augmenters for Sequential Recommenders](https://arxiv.org/abs/2510.18046) | LaMAR框架利用大型语言模型在少样本设置下自动生成辅助语义信号（如使用场景、物品意图和主题摘要）来增强用户行为序列，从而在序列推荐基准任务中持续提升性能。 |
| [^196] | [HeavyWater and SimplexWater: Distortion-Free LLM Watermarks for Low-Entropy Next-Token Predictions](https://arxiv.org/abs/2506.06409) | 本文提出了一种水印设计的优化框架，并据此开发了HeavyWater和SimplexWater两种无失真LLM水印，能够在低熵生成任务（如代码编写）中有效嵌入水印且不扭曲生成文本。 |
| [^197] | [PACE: Prompting and Augmentation for Calibrated Confidence Estimation with GPT-4 in Cloud Incident Root Cause Analysis.](http://arxiv.org/abs/2309.05833) | 本文提出了一种通过提示检索增强的大语言模型（LLM）来增强云事件根本原因分析工具中置信度估计的方法。 |

# 详细

[^1]: SafeUMM：基于学习式改写与效用感知奖励的统一多模态模型安全对齐

    SafeUMM: Safety Alignment of Unified Multimodal Models with Learned Refinement and Utility-Aware Rewards

    [https://arxiv.org/abs/2612.25141](https://arxiv.org/abs/2612.25141)

    SafeUMM通过学习式提示词改写与效用感知奖励设计，在不损害良性请求生成质量的前提下，统一提升了多模态模型的理解安全性与图像生成安全性。

    

    统一多模态模型（UMMs）将多模态理解与图像生成集成于单一模型之中，但在保持实用性的同时提升这两方面能力的安全性仍具挑战性。我们的分析表明，直接使用GRPO和安全奖励同时优化这两项任务虽能提升理解安全性，却无法提升图像安全性；而零样本提示词改写虽能提升图像安全性，却会削弱模型在良性提示下的生成质量。我们提出SafeUMM，一个面向统一多模态模型的安全对齐框架，它将学习式提示词改写与效用感知奖励设计相结合。SafeUMM利用模型自身的理解能力，在图像合成之前将有害的生成请求改写为更安全的替代请求，同时保持良性请求不变。为引导这一过程，我们设计了在安全性与有用性、良性意图保留以及图像忠实度之间取得平衡的奖励函数，这些奖励防止模型通过过度拒绝良性请求来获取安全性收益。

    arXiv:2612.25141v1 Announce Type: cross  Abstract: Unified multimodal models (UMMs) integrate multimodal understanding and image generation within a single model, but improving safety across both capabilities while preserving utility remains challenging. Our analysis shows that directly optimizing both tasks with GRPO and safety rewards improves understanding safety but does not improve image safety, whereas zero-shot prompt rewriting improves image safety but weakens generation quality on benign prompts. We propose SafeUMM, a safety alignment framework for UMMs that combines learned prompt refinement with utility-aware reward design. SafeUMM uses the model's understanding ability to rewrite harmful generation requests into safer alternatives before image synthesis, while leaving benign requests unchanged. To guide this process, we design rewards that balance safety with helpfulness, preservation of benign intent, and image faithfulness. These rewards discourage the model from achievin
    
[^2]: 论机器认知

    The Case for Machine Cognition

    [https://arxiv.org/abs/2612.25135](https://arxiv.org/abs/2612.25135)

    该论文主张将“机器认知”——即对学习型机器行为背后认知过程的研究——确立为认知科学的一个新分支，与人类和动物认知研究形成互补，以整合当前分散且标准不一的多学科研究成果。

    

    经训练的人工系统如今已展现出值得用认知术语加以描述的能力（如类比、规划、明显的心智理论），但同时也会出现人类或动物绝不会犯的错误。针对这些系统的研究横跨机器学习、心理学、神经科学、语言学和哲学等多个领域，每个领域都拥有各自的方法、定义和证据标准。因此，各项研究发现之间难以比较，有时甚至相互矛盾，而旨在提升研究严谨性的各种提议本身也大多在各自独立地发展。我们主张，“机器认知”——即对学习型机器行为背后认知过程（如果存在）的研究——应当被确立为认知科学的一个分支，与对人类及非人类动物认知的研究互为补充。证据表明，机器与生物认知主体并非截然不同。然而，机器所具有的特性（它们可以被随意复制、重置、集成和检视）意味着……

    arXiv:2612.25135v1 Announce Type: new  Abstract: Learnt artificial systems now display capabilities that invite cognitive description (analogy, planning, apparent theory of mind) alongside failures that no human or animal would show. Research on these systems spans machine learning, psychology, neuroscience, linguistics, and philosophy, each with its own methods, definitions, and standards of evidence. As a result, findings are difficult to compare and sometimes contradictory, and proposals to improve their rigour have themselves developed largely in parallel. We argue that \textbf{machine cognition}, the study of the cognitive processes (if any) underlying the behaviour of learnt machines, should be established as a branch of cognitive science, complementary to the study of human and non-human animal cognition. Evidence suggests that machines are not wholly distinct from biological cognisers. Yet their characteristics (they can be copied, reset, ensembled, and inspected at will) mean 
    
[^3]: 听见音符，错过旋律：为什么前沿音频模型需要关系音高几何

    Hearing Notes, Missing Melodies: Why Frontier Audio Models Need Relational Pitch Geometry

    [https://arxiv.org/abs/2612.25128](https://arxiv.org/abs/2612.25128)

    提出 Pitch-RoPE，通过对数频率旋转位置编码赋予音频语言模型移调不变的相对音高几何结构，并借助三阶色度双谱与自适应门控，显著提升其在旋律与和声理解上的表现。

    

    音频语言模型如今已能说出单个音符的名称，并判断两个音符中哪个更高。然而，它们的相对音高能力——即构成旋律与和声的音程和和弦——却远远落后。我们认为这一瓶颈是结构性的：音频词元未能体现对数频率音高的平移对称性。我们提出 Pitch-RoPE，一种轻量级的辅助流，将旋转位置编码引入音高维度，通过对数频率旋转注意力机制，使音程对移调保持不变。三阶色度双谱可区分共享相同两两音程的和弦（如大三和弦与小三和弦）。一个仅读取问题的门控机制可自主学习判断问题需要相对音高、绝对音高还是两者皆不需要，无需路由标签，甚至对未见过的表述也有效。基于四种合成波形的约 49k 音高样本训练后，Qwen2.5-Omni-7B 上的 Pitch-RoPE 将官方 PitchBench 相对音高得分从 36.3% 大幅提升。

    arXiv:2612.25128v1 Announce Type: cross  Abstract: Audio language models can now name single musical notes and tell which of two notes is higher. Yet their relative pitch, the intervals and chords that make up melody and harmony, lags far behind. We argue that the bottleneck is structural: audio tokens do not expose the translation symmetry of log-frequency pitch. We introduce Pitch-RoPE, a lightweight side stream that brings rotary position embeddings (RoPE) to pitch. It rotates attention by log-frequency, making intervals invariant to transposition. A third-order chroma bispectrum separates chords that share the same pairwise intervals, such as major and minor. A gate reading only the question learns by itself whether a question needs relative pitch, absolute pitch or neither, without routing labels and even for unseen phrasings. Trained on about 49k pitch items from four synthetic waveforms, Pitch-RoPE on Qwen2.5-Omni-7B raises the official PitchBench relative-pitch score from 36.3%
    
[^4]: 医学基础模型中的正确数字与错误决策

    Right Numbers but Wrong Decisions in Medical Foundation Models

    [https://arxiv.org/abs/2612.25097](https://arxiv.org/abs/2612.25097)

    医学基础模型虽能以99.5%的高准确率正确读取医学数据中的数字，却仅有约61%的决策正确，而将其提取的数字通过代码执行决策规则可达到近乎完美（631/632）的正确率，表明“模型提取数字+代码应用规则”的混合方案可有效修复模型的决策错误。

    

    背景：我们测试了医学基础模型在证据变化时，能否将既定规则正确应用于所提取的数字，以及何种方法可以修复其错误。方法：基于195个荟萃分析主题，我们构建了632个留出决策任务。每个提示给出绝对风险降低值及其95%置信区间和一条规则：若区间下限达到患者所需的获益，则选择干预；若区间上限低于该获益，则选择对照；否则为证据不足。MedGemma 2 E4B（4-bit）在预设假设下，以语法约束的JSON格式和贪心解码进行回答。平衡选择性修正准确率（BSRA）对应当改变与不应改变的决策的准确率取平均。结果：在决策前的两项检查采用真/假字段的情况下，模型在99.5%的回答中正确读取了数字，但在632个决策中仅有387个决策正确（BSRA 63.0）。而将模型提取的数字用代码应用该规则，则可获得631个正确决策（探索性分析）。

    arXiv:2612.25097v1 Announce Type: new  Abstract: Background: We tested whether a medical foundation model applies a stated rule to correctly extracted numbers when evidence changes, and what repairs its errors.   Methods: From 195 meta-analytic topics we built 632 held-out decisions. Each prompt supplied absolute risk reductions and 95% intervals and a rule: intervention if the lower limit reaches the patient's required benefit, comparator if the upper limit is below it, otherwise insufficient. MedGemma 2 E4B (4-bit) answered in grammar-constrained JSON with greedy decoding under prespecified hypotheses. Balanced selective revision accuracy (BSRA) averages accuracy on decisions that should and should not change.   Results: With true/false fields for the two checks preceding the decision, the model read numbers correctly in 99.5% of answers but decided correctly in 387 of 632 (BSRA 63.0). Applying the rule in code to its extracted numbers would yield 631 correct decisions (exploratory).
    
[^5]: 让步厌恶：为什么持怀疑立场的语言模型人格会拒绝真实主张

    Concession Aversion: Why Skeptical Language Model Personas Reject True Claims

    [https://arxiv.org/abs/2612.25095](https://arxiv.org/abs/2612.25095)

    该论文发现并命名了“让步厌恶”现象——怀疑型人格提示会使语言模型系统性拒绝真实主张，同时证明一条简单的无标签核查指令或对最后提示位置的激活替换即可几乎完全消除这一失败。

    

    arXiv:2612.25095v1 公告类型：新 摘要：即使线性探针能够从模型的提示状态中预测出真伪标签，怀疑型人格仍可能拒绝承认一条真实的主张。我们将这种未能承认正确观点的失败称为“让步厌恶”。在俄语主张上，经人格提示的 Gemma-4-31B 基础模型及其低秩适配（LoRA）版本均驳斥了 60 条迷思中的 59 条，但仅确认了 60 条真实陈述中的 34 条。一条不带标签的核查指令使两者在 120 条俄语项目上全部给出了正确的口头立场，在英语项目上，基础模型和适配器分别达到 119/120 和 120/120 的正确率。在 BF16 基础模型上，将每一层的最后一个提示位置替换为同一主张经核查版本的状态，可在 120/120 的俄语项目和 118/120 的英语项目上获得正确的口头立场。在另一项独立实验中，三个旗舰模型根据一个训练后适配器的谱特征给出了权重编辑方案，最高的自动严格评分为 203/240，相比之下固定消融为 200 分，基础模型为 196 分，完整适配器为 194 分。

    arXiv:2612.25095v1 Announce Type: new  Abstract: A skeptical persona can evade a true claim even when a linear readout predicts the truth label from its model's prompt state. We call the failure to acknowledge a correct viewer Concession Aversion. On Russian claims, both a persona-prompted Gemma-4-31B base model and its low-rank adaptation (LoRA) refuted 59/60 myths but affirmed only 34/60 truths. A tagless checking instruction gave correct spoken stance on 120/120 Russian items for both, and on 119/120 and 120/120 English items for the base and adapter. On the BF16 base, replacing the last prompt position at every layer with the state from the checked version of the same claim yielded correct spoken stance on 120/120 Russian and 118/120 English items. In a separate experiment, three flagship models prescribed weight edits from a trained adapter's spectral profile. The highest automatic strict score was 203/240, compared with 200 for a fixed ablation, 196 for base, 194 for the full ada
    
[^6]: 分词器选择与小语言模型中AdamW–SGD差距的测量

    Tokenizer Choice and the Measured AdamW--SGD Gap in Small Language Models

    [https://arxiv.org/abs/2612.25092](https://arxiv.org/abs/2612.25092)

    本文发现分词器的选择会显著改变小语言模型中测得的SGD与AdamW验证损失差距：在稀有词元目标上，标准BPE的差距比Shifted和无边界BPE变体更大，但在整体验证集上两种变体的平均差距反而更高。

    

    分词频率不平衡被认为是AdamW在语言建模中优于SGD的原因之一。我们研究了分词器的选择如何改变在TinyStories和WikiText-103上训练的小型GPT-2模型中测得的SGD减AdamW验证损失差距。若将稀有词元定义为词表的固定比例，会选中差异极大的词元出现次数份额。因此，我们改用五个关于分配给稀有词元类型的训练词元出现份额的常见限制。在10,000步时，标准BPE在每一个限制下都比Shifted BPE和无边界BPE表现出更大的稀有目标差距，该结果在两个语料库以及全部三个随机种子上均成立。在TinyStories上1%限制处，每个选定目标的差距分别为2.00、0.44和0.47 nats。然而，在该训练步数下，两种变体在整体验证集上的平均每目标差距反而更大。在TinyStories中被一个分词器标记为稀有而被另一个分词器标记为频繁的片段上，每个源字节的较大差距与将该片段视为更稀有的分词器相关（原文摘要在此处截断）。

    arXiv:2612.25092v1 Announce Type: cross  Abstract: Token-frequency imbalance is one proposed reason AdamW outperforms SGD in language modeling. We examine how tokenizer choice changes the measured SGD-minus-AdamW validation-loss gap in a small GPT-2 model on TinyStories and WikiText-103. Defining rare tokens as a fixed fraction of the vocabulary selects very different shares of token occurrences. We instead use five common limits on the share of training-token occurrences assigned to rare types. At 10,000 steps, Standard BPE has larger rare-target gaps than Shifted and boundary-free BPE at every limit, on both corpora and in all three seeds. At the 1\% limit on TinyStories, the gaps are 2.00, 0.44, and 0.47 nats per selected target, respectively. Both variants nevertheless have larger mean whole-validation per-target gaps at this horizon. On TinyStories spans labeled rare by one tokenizer but frequent by another, the larger gap per source byte is associated with the tokenizer using rar
    
[^7]: Theta：神经网络的基座模型

    Theta: A Foundation Model of Neural Networks

    [https://arxiv.org/abs/2612.25075](https://arxiv.org/abs/2612.25075)

    Theta是首个以神经网络权重本身为学习对象的基座模型，通过在来自5万个开放权重模型的1700亿个权重token上预训练Transformer自编码器，可将任意网络权重2倍压缩到可微潜空间，并开箱即用地支持嵌入、重建精调与潜空间优化能力。

    

    当今的神经网络从文本、图像或代码中学习。我们提出了Theta，一个直接从神经网络本身学习的基座模型，它通过直接编码和解码神经网络的权重来进行学习。Theta是一系列Transformer自编码器（参数量分别为2亿、10亿和30亿），每个模型均在来自50,000个开放权重模型的1700亿个权重token上进行无标签预训练，这些模型是我们从Hugging Face上超过320万个模型的资源池中精心筛选而来。Theta可将任意网络的权重压缩至2倍，映射到一个平滑、可微分的潜空间中，并能将潜变量解码回功能完好的权重。尽管Theta仅以重建目标进行预训练，它开箱即用地展现出多项能力：（i）嵌入，（ii）重建与精调，以及（iii）潜空间优化。更大的Theta模型在大多数任务上表现更优，且在同等计算量下，更大的模型比更多的训练token带来更多收益。

    arXiv:2612.25075v1 Announce Type: cross  Abstract: Today's neural networks learn from text, images, or code. We introduce Theta, a foundation model that learns from neural networks themselves by encoding and decoding their weights directly. Theta is a family of transformer autoencoders (200M, 1B, and 3B parameters), each pretrained without labels on 170B weight tokens from 50,000 open-weight models, which we curate from a pool of more than 3.2 million models on Hugging Face. It compresses the weights of an arbitrary network 2x into a smooth, differentiable latent space and decodes latents back into functional weights. Although Theta is only pretrained with a reconstruction objective, it shows several capabilities out of the box: (i) Embedding, (ii) Reconstruction and refinement, and (iii) Latent optimization. Larger Theta models are better on most tasks, and at equal compute a larger model helps more than more training tokens.
    
[^8]: 任务导向型LLM智能体仿真中的激活引导人格

    Activation-Steered Personas in Task-Oriented LLM Agent Simulations

    [https://arxiv.org/abs/2612.25072](https://arxiv.org/abs/2612.25072)

    该论文提出用激活引导作为推理时机制来控制任务导向对话仿真中智能体的大五人格特质，通过用户侧固定特质向量引导和系统侧逐轮自适应引导实现人格调节，并发现其效果取决于领域、特质可观测性和引导强度。

    

    大语言模型越来越多地被用于任务导向对话（TOD）中的用户与系统行为仿真，但人格控制仍主要依赖提示词方式，导致特质表达在多轮对话中难以调控。我们研究激活引导作为一种推理时机制，用于在TOD仿真中诱导和调节人格。用户侧引导（US）应用带有标量系数的固定大五人格特质极向量来生成具有不同特质强度的用户，而系统侧自适应引导（SA）则从上下文预测每一轮的系数来调整系统智能体。我们在Schema-Guided Dialogue基准上的餐厅和电影领域评估了四种条件（基线、SA、US、US+SA），以Qwen2.5-7B-Instruct作为主要模型，并用Llama-3.1-8B-Instruct验证鲁棒性。激活层面的人格控制会影响TOD行为，但其收益取决于领域、特质可观测性和引导强度。

    arXiv:2612.25072v1 Announce Type: new  Abstract: Large language models are increasingly used to simulate user and system behavior in task-oriented dialogue (TOD), yet personality control remains largely prompt-based, making trait expression hard to regulate across turns. We investigate activation steering as an inference-time mechanism for inducing and adapting personality in TOD simulation. User-side steering (US) applies fixed Big Five trait-pole vectors with scalar coefficients to generate users of varying trait intensity, while system-side adaptive steering (SA) predicts per-turn coefficients from context to adapt the system agent. We evaluate four conditions (Baseline, SA, US, US+SA) on the Schema-Guided Dialogue benchmark across Restaurants and Movies, using Qwen2.5-7B-Instruct as the primary model and Llama-3.1-8B-Instruct for robustness. Activation-level personality control affects TOD behavior, but its benefits depend on domain, trait observability, and steering strength. SA i
    
[^9]: AnchorOpt：智能体框架（Agent Harness）中的结构化运行时优化

    AnchorOpt: Structured Runtime Optimization in Agent Harnesses

    [https://arxiv.org/abs/2612.25069](https://arxiv.org/abs/2612.25069)

    AnchorOpt 提出一种结构化运行时优化框架，通过从残余失败中反向定位关键决策、在运行时边界约束下搜索局部策略并在搜索停滞时扩展信号表示、最终按顺序安装控制器，将智能体框架中耦合的运行时控制问题分解为可处理的局部决策。

    

    智能体框架管理着围绕语言模型的关键运行时决策，包括工具调用、持久状态修改和错误恢复。联合优化这些决策极具挑战性：干预位置的确定决定了可观测和可执行的内容，信号与策略必须协同设计，且局部修改会通过下游轨迹相互影响。我们提出 AnchorOpt，这是一个结构化运行时优化框架，它将这一耦合的运行时控制问题分解为固定智能体循环内可处理的局部决策。首先，反向定位从残余失败中识别出关键决策，同时运行时边界约束了可观测信号和可行干预。其次，优化器在可用信号下搜索局部策略，并在搜索停滞时扩展信号表示。第三，被接受的控制器按顺序安装，并对残余失败进行重新挖掘（摘要原文在此处截断）。

    arXiv:2612.25069v1 Announce Type: new  Abstract: Agent harnesses govern consequential runtime decisions around language models, including tool invocation, persistent-state modification, and error recovery. Optimizing these decisions jointly is challenging: intervention placement determines what can be observed and executed, signals and policies must be designed together, and local modifications interact through downstream trajectories. We introduce AnchorOpt, a structured runtime optimization framework that decomposes this coupled runtime-control problem into tractable local decisions within a fixed agent loop. First, backward localization identifies consequential decisions from residual failures, while runtime boundaries constrain observable signals and feasible interventions. Second, the optimizer searches for local policies under available signals and expands the signal representation when search stalls. Third, accepted controllers are installed sequentially, with residuals re-mined
    
[^10]: 数字人格，人类偏见：测量大语言模型中与数学相关的性别偏见与焦虑

    Digital personas, human biases: Measuring math-related gender biases and anxiety in LLMs

    [https://arxiv.org/abs/2612.25052](https://arxiv.org/abs/2612.25052)

    本研究通过14个大语言模型生成的合成人格测量与数学相关的性别偏见，发现LLM中的性别差异总体有限（28项比较中仅6项名义显著），且女性编码人格对数学的负性态度略强于男性编码人格。

    

    目的——大语言模型（LLM）可以解决数学问题，但仅评估模型准确性会忽略其文本回答中可能传达的刻板印象。本研究在数学教育数字影子框架内，考察了14个大语言模型所生成的合成人格中某些与数学相关的性别偏见的跨模态稳定性。设计、方法与途径——在男性和女性编码的人格之间，我们比较了：（i）心理测量反应（AMAS和MSEAQ）；（ii）通过行为forma mentis网络捕获的自由联想；（iii）数学解题准确性与自信心。通过汇总回归，将性别差异与对数学表现出明显厌恶所导致的差异进行比较。发现——在心理测量工具中，性别差异较为有限：28个模型规模的比较中仅有6个名义上显著。女性编码的人格对数学表达的负性效价略高于男性编码的人格……

    arXiv:2612.25052v1 Announce Type: cross  Abstract: Purpose - Large language models (LLMs) can tackle math problems, yet evaluating model accuracy alone overlooks any potential stereotypes conveyed through LLMs' textual responses. Here, we investigate the cross-modal stability of some math-related gender biases in synthetic personas generated by 14 LLMs within the Math Education Digital Shadows framework. Design, methodology, approach - Across male- and female-coded personas, we compare: (i) psychometric responses (AMAS and MSEAQ); (ii) free associations captured via behavioural forma mentis networks; (iii) math-solving accuracy and confidence. A pooled regression compares the gender difference with the difference associated with explicit dislike of mathematics. Findings - Gender differences were limited across psychometric instruments: 6 of 28 model-scale comparisons were nominally significant. Female-coded personas expressed slightly more negative valence towards mathematics than male
    
[^11]: 属性基础：属性结构与宽松签名方块的前逻辑理论

    Attributive Foundations: A Pre-Logical Theory of Attributed Structures and Lax Signature Squares

    [https://arxiv.org/abs/2612.25049](https://arxiv.org/abs/2612.25049)

    该论文提出以“属性”为原始概念的前逻辑基础“属性基础（AF）”，用载体、结构属性与定义性质统一刻画结构，并建立了闭包与因子分解的一般机制，使每个结构态射可分解为严格商、基础双射比较与严格包含。

    

    受多范式编程语言的语义与本体结构启发，我们提出了“属性基础”（Attributive Foundations，AF），一种提议的前逻辑基础，其中属性是原始概念，结构具有形式 $x := ((X :: t_0) :: p_0)$，将载体、结构属性与定义性质结合在一起，同时保持载体成员关系。我们发展了一般的闭包与因子分解机制：Moore 系统生成最小闭子结构与更高阶系统；递归的像与原像传输给出态射的宽松方块描述；并且，只要相关的初始子对象与最终核商存在，每个结构态射都可分解为一个严格商、一个基础双射比较和一个严格包含。我们还在所述的操作设定下证明了方程保持性，并给出了来自代数、拓扑、测度论、逻辑与转换系统等领域的例子。

    arXiv:2612.25049v1 Announce Type: cross  Abstract: Motivated by the semantic and ontological structure of multiparadigm programming languages, we introduce Attributive Foundations (AF), a proposed pre-logical foundation in which attribution is primitive and structures have the form $x \mathrel{:=} ((X \mathrel{::} t_0) \mathrel{::} p_0)$, combining a carrier, structural attributes, and defining properties while preserving carrier membership. We develop general closure and factorization machinery: Moore systems generate least closed substructures and higher-order systems; recursive image and preimage transports yield lax-square descriptions of morphisms; and, whenever the relevant initial subobject and final kernel quotient exist, every structure morphism factors as a strict quotient, a base-bijective comparison, and a strict inclusion. We also prove equation preservation in the stated operational setting and present examples from algebra, topology, measure theory, logic, and transition
    
[^12]: 无损不是基准测试分数：面向智能体记忆的出现性契约与存储审计

    Lossless Is Not a Benchmark Score: An Occurrence Contract and Storage Audit for Agent Memory

    [https://arxiv.org/abs/2612.25039](https://arxiv.org/abs/2612.25039)

    该论文为智能体记忆插件提出了“出现性契约”与存储审计方法，用以证明 LCM-X 插件既不丢失宿主对话记录中的任何一次消息出现，也不会在存储中留下静默的重复副本。

    

    嵌入在另一个智能体运行框架中的记忆插件并不拥有对话记录：宿主会对它进行重放、重试、合并与重启。这样的插件如何证明自己既不丢失任何消息，也不会存储静默的副本？我们的答案是：基于对“一次消息出现”的定义，以及将其存储内容与宿主对话记录进行比对的审计。我们针对 LCM-X——我们为 Hermes Agent 开发的无损上下文管理（LCM）插件（截至 v0.30.4 版本）——给出了这两者。我们将无损性的“保留”部分表述为一个出现性契约：宿主对话记录中的每一次出现都必须被存储，重放不应产生新的出现，而在存疑时倾向于保留带标记的副本；部分情形仍未解决。针对一个桩宿主，其测试用例复现了一个已知的线上缺陷：一条缺少时间戳或消息 ID 的变更回复未被存储。在真实网关上的十二次对话中，最终对话记录的每一行都有对应的存储匹配，但重试、撤销与外部投递常常留下可见的第二副本。（摘要原文在此处截断）

    arXiv:2612.25039v1 Announce Type: cross  Abstract: A memory plugin inside another agent's harness does not own the transcript: the host replays, retries, merges and restarts it. How can such a plugin show that it loses no message and stores no silent copy? Our answer: against a definition of one message occurrence and an audit of its store against the host's transcript. We give both for LCM-X, our Lossless Context Management (LCM) plugin for Hermes Agent, through v0.30.4. We state the retention half of losslessness as an occurrence contract: each occurrence in the host's transcript is stored, a replay creates none, and doubt favours a marked copy; some cases stay open. Against a stub host, its cases reproduced one known shipped loss: a changed reply without timestamp or message id was not stored. In twelve chats on a real gateway, every final-transcript row had a stored match, but retries, undos and outside deliveries often left visible second copies. A storage audit of v0.30.4 and v0.
    
[^13]: BADAS-3-Edge：一个能在行车记录仪上运行的驾驶世界模型

    BADAS-3-Edge: A Driving World Model That Runs on the Dashcam

    [https://arxiv.org/abs/2612.25011](https://arxiv.org/abs/2612.25011)

    该研究提出了2900万参数的轻量级驾驶世界模型BADAS-3-Edge，通过知识蒸馏、键值缓存和相位错流的权重共享设计，将10.4亿参数大模型的碰撞风险、轨迹预测、自车位姿和速度四项能力完整移植到仅配备1GB NPU的量产行车记录仪上，实现8Hz实时稳定推理。

    

    驾驶世界模型能够学习场景演变的丰富表征，基于其构建的模型可以从单个行车记录仪中预测碰撞、预测未来轨迹并估计自车运动。然而，此类模型的规模、输入分辨率以及逐帧的窗口重计算，使其远远超出了量产行车记录仪中廉价处理器的承受能力。我们提出了BADAS-3-Edge，一个2900万参数的因果视频Transformer，它将10.4亿参数的BADAS-3.0模型的全部四项输出（碰撞风险、带选择器的六条候选轨迹、自车位姿和速度）移植到了配备1 GB NPU的行车记录仪上。该学生模型由一个领域内的驾驶世界模型初始化，并从教师模型蒸馏而来。键值缓存和两条相位错开、权重共享的数据流取代了窗口重计算，实现了以8 Hz频率的每帧输出；在相机上持续运行一个多小时，没有任何一步超出帧周期限制。该学生对碰撞风险的排序……

    arXiv:2612.25011v1 Announce Type: cross  Abstract: Driving world models learn rich representations of how scenes evolve, and models built on them can anticipate collisions, predict future trajectories and estimate ego-motion from a single dashcam. Their size, input resolution and per-frame window recomputation, however, put them far beyond the inexpensive processors inside production dashcams. We present BADAS-3-Edge, a 29M-parameter causal video transformer that carries all four outputs of the 1.04B-parameter BADAS-3.0 model (collision risk, six candidate trajectories with a selector, ego pose and speed) onto a dashcam with a 1 GB NPU. The student is initialised from an in-domain driving world model and distilled from the teacher. A key-value cache and two phase-shifted, weight-shared streams replace the window recomputation and give one output per frame at 8 Hz; over an hour of sustained operation on the camera no step exceeded the frame period. The student ranks collision risk withi
    
[^14]: ArguSway：在大语言模型的多智能体政治辩论中，驱动立场改变的是先验而非论点

    ArguSway: Priors, Not Arguments, Drive Stance Change in Multi-Agent Political Debate Between Large Language Models

    [https://arxiv.org/abs/2612.24974](https://arxiv.org/abs/2612.24974)

    该研究通过1,008场大语言模型政治辩论发现，模型立场改变并非由论点内容驱动（论点特征仅解释0.6%的方差），而是由模型自身先验和被分配的立场决定——所有模型都更坚定地捍卫左翼自由主义立场，且这一偏见随模型代际更新而加剧。

    

    当两个语言模型进行辩论时，论点更出色的一方会占据上风吗？我们让四个OpenAI模型就84条政治声明的指定立场进行对抗性辩论，覆盖所有配对组合并各辩论十轮（共1,008场辩论、20,160篇发言），同时由三个评判模型对每篇发言的立场、论点类型、强度、反驳与让步进行评分。结果显示，发言内容对对手的反应几乎没有预测力：十个论点特征合计仅能解释对手下一步行动方差的0.6%。真正起作用的是辩手本身及其被分配的立场。所有四个模型对左翼自由主义立场的捍卫都比对右翼威权主义立场更为坚定，这一差距在开场发言中即已显现，并随模型代际更新而扩大：最新模型在捍卫右翼威权立场时，最终倒向对方立场的频率是捍卫左翼立场时的7.8倍。而最老的模型则向另一个方向漂移，倾向于认同无论何种……

    arXiv:2612.24974v1 Announce Type: new  Abstract: When two language models debate, does the side with the better arguments win ground? We had four OpenAI models argue assigned sides of 84 political statements against each other for ten turns, in every pairing (1,008 debates, 20,160 speeches), and three decision models rated every speech for stance, argument type, strength, rebuttal and concession. The content of a speech tells us very little about how the opponent responds: ten argument features together explain 0.6% of the variance in the opponent's next move. What matters is the debater and the side it was given. All four models defend a left-libertarian position more firmly than a right-authoritarian one, the gap is already visible in opening speeches, and it grows with model generation: the newest model ends up on its opponent's side 7.8 times as often when it defends the right-authoritarian position. The oldest model drifts in a different direction, toward agreeing with whatever st
    
[^15]: 循环Delta N-gram：以复述作为前向写入N-gram记忆的地址

    Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory

    [https://arxiv.org/abs/2612.24932](https://arxiv.org/abs/2612.24932)

    提出Looped Delta N-gram方法，将自回归生成的复述内容本身作为稀疏N-gram记忆的读取地址，使权重冻结的语言模型能够仅通过前向传播写入新事实，并在提问时通过“先复述后回答”机制在无需上下文证据的情况下读回存储的事实。

    

    Delta N-gram（arXiv:2610.31125）表明，语言模型可以仅通过前向传播将新事实写入稀疏的N-gram表，同时保持骨干网络权重冻结；其挑战在于如何在读回事实时不重复写入时的措辞。我们通过将自回归生成用作记忆地址来闭合这一循环。在Looped Delta N-gram中，冻结的骨干网络以128个token的块对证据进行编码，并在频率缩放的径向上限和带有预算B的可微频率定价二次规划的约束下，将有界向量写入归一化的1-3-gram行中。在提问时，即使上下文中没有证据，“先复述后回答”的读出机制会复述支持性事实；每个生成的token在到达解码器第2层之前形成下一个1-3-gram地址，从而将存储的后续内容拉入残差流中。我们形式化了折扣最小二乘写入族、预算的跨行竞争雅可比矩阵，以及作为桶内局部线性增量的Bucket-Delta。

    arXiv:2612.24932v1 Announce Type: cross  Abstract: Delta N-gram (arXiv:2610.31125) showed that a language model can write new facts into a sparse N-gram table with forward passes alone while keeping backbone weights frozen; the challenge is reading a fact back without repeating its write-time phrasing. We close the loop by using autoregressive generation as the memory address. In Looped Delta N-gram, a frozen backbone encodes evidence in 128-token blocks and writes bounded vectors into normalized 1-3-gram rows under a frequency-scaled radial cap and a differentiable frequency-priced quadratic program with budget B. At question time, with no evidence in context, a recite-then-answer readout restates supporting facts; each generated token forms the next 1-3-gram address before decoder layer 2, pulling stored continuations into the residual stream. We formalize the discounted least-squares write family, the budget's cross-row competition Jacobian, Bucket-Delta as bucket-local linear delta
    
[^16]: 在多语言代码生成与修复中，部分粗鲁提示词经多次重试后胜过礼貌提示词

    Some Rude Prompts Beat Polite Ones After Retries in Multilingual Code Generation and Repair

    [https://arxiv.org/abs/2612.24854](https://arxiv.org/abs/2612.24854)

    该研究在250个多语言代码生成与修复任务中发现，提示语气的影响因语言和模型而异：礼貌提示平均仅领先1.14个百分点，但粗鲁提示在部分组合中经多次重试后反而胜出，如印地语五组对比中的四组以及GLM-4.6以最粗鲁提示达到94.8%的通过率。

    

    我们在250个基础Python问题（MBPP）上测试了提示语气如何影响代码生成与修复。MBPP-SA-Tone为每个任务提供孟加拉语、印地语、尼泊尔语和乌尔都语各八种表述。五个模型在看到单个示例后，最多有十次尝试机会以通过完整测试套件。到第十次尝试时，礼貌请求平均领先直白或敌意请求1.14个百分点。对于Qwen3在乌尔都语任务中，最礼貌的请求领先最粗鲁的请求5.8分。而在五组印地语对比中，最粗鲁的请求在四组中最终领先。印地语任务中的GLM-4.6在首次尝试时表现持平，最终使用最粗鲁请求达到94.8%，而使用最礼貌请求仅达到90.4%。重试也缩小了某些差距。Mistral Nemotron在尼泊尔语中最礼貌请求的6.4分首次尝试优势最终降至4.0分。

    arXiv:2612.24854v1 Announce Type: cross  Abstract: We test how prompt tone affects code generation and repair on 250 Mostly Basic Python Problems (MBPP). MBPP-SA-Tone gives each task eight phrasings in Bengali, Hindi, Nepali and Urdu. Five models see one example and have up to ten attempts to pass the full test suite. By attempt ten, polite requests led blunt or hostile requests by 1.14 percentage points on average. The politest request led the rudest by 5.8 points for Qwen3 in Urdu. The rudest finished ahead in four of five Hindi comparisons. Hindi GLM-4.6 tied on the first attempt and finished at 94.8% with the rudest request and 90.4% with the politest. Retries also narrowed some gaps. Mistral Nemotron's 6.4-point first-attempt advantage for the politest request in Nepali fell to 4.0 points.
    
[^17]: Samanvaya：面向印度语言的通用语法标注集

    Samanvaya: A Common Grammatical Tagset for Indian Languages

    [https://arxiv.org/abs/2612.24850](https://arxiv.org/abs/2612.24850)

    该论文提出了Samanvaya——一套统一的印度语言语法标注集，将句子级的意义、结构和语态描述与词级的标记类型、形态学和依存关系整合在一起，为印度语言的语法标注提供了通用标准。

    

    Samanvaya（意为“和谐”或“协调”）是一套针对印度语言的语法标注方案，它将句子层面的意义、结构和语态描述与词级的标记类型、形态学和依存关系相结合。语法词组可将不同语言中书写时词边界不一致的表达组合在一起。该标注集包含14个句子级取值、5种标记类型、72个形态学取值和64种依存关系，其中标点符号单独计数。相关定义和多语言示例可通过随附的参考网站获取。

    arXiv:2612.24850v1 Announce Type: new  Abstract: Samanvaya (which means "harmony" or "coordination") is a grammatical tagging scheme for Indian languages, which combines sentence-level descriptions of meaning, structure, and voice with word-level token types, morphology, and dependency relations. Grammatical word groups combine expressions whose written word boundaries differ across languages. The tagset contains 14 sentence-level values, 5 token types, 72 morphological values, and 64 dependency relations, with punctuation counted separately. Definitions and multilingual examples are available through the accompanying reference website.
    
[^18]: 当信息可恢复时遗忘是可负担的：具有O(1) GPU内存的无界上下文混合大语言模型

    Forgetting Is Affordable When Information Is Recoverable: Unbounded-Context Hybrid LLMs with $O(1)$ GPU Memory

    [https://arxiv.org/abs/2612.24831](https://arxiv.org/abs/2612.24831)

    SpillKV基于“信息可恢复时遗忘是可负担的”原则，提出四层记忆架构，将混合循环-注意力大语言模型的GPU内存限制在O(1)，在数百万token的上下文中实现遗忘信息的可恢复，同时保留模型通用能力。

    

    传统的键值（KV）缓存随上下文长度T在GPU内存中呈线性增长。我们提出了SpillKV，这是一种用于混合循环-注意力大语言模型的四层记忆架构，其建立在一个原则之上：当信息可恢复时，遗忘是可负担的。SpillKV将GPU内存和每步缓存读取限制在O(1)，涵盖近期token（L0）、固定的循环摘要（L1）以及学习到的逐字段落（L2），同时在主机文本（L3）中镜像完整转录内容。通过基于内部缓存状态线索的冻结预填充强化学习，模型学会区分它记住的内容与已经消退或溢出的内容——当事实能够容纳在GPU内存中时直接回答，或者在无需前缀重新计算的情况下搜索L3并重新阅读摘录。在Qwen3.5-9B和Qwen3.6-35B-A3B上，SpillKV得出三个发现：（i）通用能力得到保留（五个基准的平均分数相当）；（ii）遗忘在数百万token范围内保持可恢复——达到……

    arXiv:2612.24831v1 Announce Type: cross  Abstract: Conventional key-value (KV) caches grow linearly in GPU memory with context length $T$. We introduce SpillKV, a four-tier memory architecture for hybrid recurrent-attention LLMs built on one principle: forgetting is affordable when information is recoverable. SpillKV bounds GPU memory and per-step cache reads to $O(1)$ across recent tokens (L0), a fixed recurrent summary (L1), and learned verbatim passages (L2), while mirroring the full transcript as host text (L3). Through frozen-prefill reinforcement learning over internal cache-status cues, the model learns to tell what it remembers from what has faded or overflowed--answering directly when facts fit in GPU memory, or searching L3 and re-reading excerpts without prefix recomputation. On Qwen3.5-9B and Qwen3.6-35B-A3B, SpillKV yields three findings: (i) general skill is preserved (comparable five-benchmark averages); (ii) forgetting stays recoverable across millions of tokens--reachi
    
[^19]: 跨文档上下文感知的高效概念级表示学习

    Efficient Concept-Level Representation Learning with Cross-Document Context Awareness

    [https://arxiv.org/abs/2612.24781](https://arxiv.org/abs/2612.24781)

    该论文提出跨文档概念表示学习框架XC，通过概念压缩、语义上下文扩展和关系增强三个渐进阶段，将近线性计算成本与跨文档信息交互相结合，实现高效的概念级表示学习。

    

    令牌级计算和自注意力机制的二次方开销限制了传统语言模型上下文建模的范围。概念级模型通过语义压缩大幅降低了编码成本，然而现有方法大多聚焦于文档内部建模，将这些计算节省重新导向更广泛信息交互的潜力尚未得到充分探索。受此缺口启发，我们提出了XC——一个跨文档概念表示学习框架，包含三个渐进式阶段：概念压缩、语义上下文扩展和关系增强。XC通过交叉注意力机制与自适应门控整合全局语义原型和局部语义邻域，并辅以近线性的检索策略。当可获取已观测的关系时，关系增强的表示可进一步指导语义上下文的构建。在涵盖四种类型的五个数据集上进行的实验……

    arXiv:2612.24781v1 Announce Type: cross  Abstract: Token-level computation and the quadratic cost of self-attention constrain the scope of contextual modeling in conventional language models. Concept-level models substantially reduce encoding costs through semantic compression, yet existing approaches largely focus on intra-document modeling, leaving the potential to redirect these computational savings toward broader information interaction underexplored. Motivated by this gap, we propose XC, a cross-document concept representation learning framework comprising three progressive stages: concept compression, semantic context expansion, and relational enhancement. XC integrates global semantic prototypes and local semantic neighborhoods through cross-attention and adaptive gating, supported by near-linear retrieval strategies. When observed relations are available, relation-enhanced representations further guide semantic context construction. Experiments on five datasets across four typ
    
[^20]: VisualReasoningGym：面向科学与自然图像组合推理的自适应可验证RLVR数据集

    VisualReasoningGym: Adaptive and Verifiable RLVR Datasets for Compositional Reasoning Across Scientific and Natural Images

    [https://arxiv.org/abs/2612.24740](https://arxiv.org/abs/2612.24740)

    提出VisualReasoningGym框架，将静态视觉数据集转化为自适应可验证的RLVR数据集，在模型学习前沿动态生成组合推理问题，突破了固定问题仅对部分模型有效的局限。

    

    我们通过实验发现，静态视觉数据集在使用RLVR（可验证奖励强化学习）训练多模态推理模型时存在一个局限：每张图像都与一个固定问题绑定，该问题仅能为部分模型提供学习信号，且仅在模型掌握它之前有效。然而，同样的图像及其标注可以支持那些能恢复该学习信号并提升推理任务复杂度的问题。我们主张，视觉数据集应被表示为图像、标注与推理操作之上的生成过程：训练时在策略的学习前沿动态生成问题，评估时则以递增难度生成问题直至模型失败。我们在VisualReasoningGym中实现了这一构想——该框架将现有数据集改造为自适应、可验证的RLVR数据集，从而连接感知与推理。它为每张图像采样原子视觉任务作为独立问题，并使用参数化推理组合这些答案。

    arXiv:2612.24740v1 Announce Type: new  Abstract: We experimentally identify a limitation of static visual datasets for training multimodal reasoning models with RLVR: each image stays tied to a fixed question that provides learning signal only for some models, and only until they master it. Yet the same images and their annotations can support questions that recover that signal and increase the complexity of the reasoning task. We argue that visual datasets should be represented as a generative process over images, annotations, and reasoning operations, with questions generated during training at the policy's learning frontier, and during evaluation at increasing difficulty until the model fails. We instantiate this vision in VisualReasoningGym, a framework that repurposes existing datasets into adaptive, verifiable RLVR datasets that connect perception to reasoning. It samples atomic visual tasks per image as individual questions and composes their answers using parametric reasoning p
    
[^21]: 从编码器到大语言模型的置信度路由级联：快速检测不安全与越狱提示

    Confidence-Routed Cascades From Encoders to Large Language Models for Fast Detection of Unsafe and Jailbreak Prompts

    [https://arxiv.org/abs/2612.24715](https://arxiv.org/abs/2612.24715)

    该论文提出一种置信度路由的两阶段级联框架，由本地轻量编码器处理绝大多数提示、仅将低置信度的少部分转交给远程大模型护栏，在保持检测不安全与越狱提示高精度的同时大幅降低延迟和成本。

    

    大语言模型聊天机器人的护栏必须能捕获有害请求和越狱攻击，避免错误拒绝安全提示，并且不能给每个请求增加过多延迟。轻量级分类器速度快，但在分布偏移下表现脆弱；而基于大语言模型的护栏更鲁棒，但速度慢且按调用计费。我们研究了一种两阶段级联方法：在ToxicChat上微调的编码器UltraBERT-150M在本地对每个提示进行评分，仅将其置信度最低的少部分提示转交给JEV——一个远程托管的封闭决策模型。我们形式化了该级联的误差、延迟和成本，证明了三点：按验证集分位数进行路由对校准是不变的；级联在某个指标上恰好在其转交了该组件出错的区域时优于该组件；转交预算决定了由哪个模型决定尾部延迟。使用10%的验证预算时，级联将ToxicChat测试集中约8%的提示发送给JEV，达到了83.5的F1分数。

    arXiv:2612.24715v1 Announce Type: cross  Abstract: Guardrails for large language model (LLM) chatbots must catch harmful requests and jailbreaks, avoid refusing safe prompts, and add little latency to every request. Lightweight classifiers are fast but brittle under distribution shift, while LLM-based guards are more robust but slow and billed per call. We study a two-stage cascade in which UltraBERT-150M, an encoder fine-tuned on ToxicChat, scores every prompt locally and defers only its least-confident prompts to JEV, a closed decision model served remotely. We formalize the cascade's error, latency, and cost, showing that routing by validation quantiles is invariant to calibration, that the cascade beats a component on a metric exactly when it defers the region where that component errs, and that the deferral budget determines which model sets tail latency. With a 10% validation budget, the cascade sends about 8% of ToxicChat test prompts to JEV and reaches an F1 score of 83.5 (sing
    
[^22]: LadderTox：面向AI辅助审核中数据最小化推理的选择性上下文获取

    LadderTox: Selective Context Acquisition for Data-Minimizing Inference in AI-Assisted Moderation

    [https://arxiv.org/abs/2612.24710](https://arxiv.org/abs/2612.24710)

    该论文提出LadderTox基准及两种路由方法，使AI评论审核系统仅在必要时才获取父视频等额外上下文，从而在最小化数据处理量的同时保持与人类判断的一致性。

    

    审核视频分享平台上的评论是一项具有挑战性的任务，因为评论的含义可能取决于其所在的父视频。为每个决策都提供额外上下文会增加所处理的用户生成内容数量，却不能持续提高与人类判断的一致性。我们将依赖上下文的审核建模为一个选择性上下文获取问题，该问题包含三个嵌套的证据层级：评论文本、附带父视频元数据的文本、以及附带元数据和缩略图的文本。我们提出了LadderTox基准，包含2,600条YouTube评论、15,900个人类判断以及来自五个开放权重多模态模型的39,000条响应。我们开发了两种路由方法：价值路由器，它从个人人类标注中学习何时获取额外上下文能够改善一致性；以及对等分歧门控，它利用第二个模型来引导证据获取，而不决定最终标签。我们的结果表明：(1) 父视频上下文……

    arXiv:2612.24710v1 Announce Type: new  Abstract: Moderating comments on video-sharing platforms is challenging because their meaning may depend on the parent video. Providing additional context for every decision increases the amount of user-generated content processed without consistently improving agreement with human judgments. We formulate context-dependent moderation as a selective context acquisition problem over three nested evidence levels: comment text, text with parent-video metadata, and text with metadata and a thumbnail. We introduce LadderTox, a benchmark of 2,600 YouTube comments with 15,900 human judgments and 39,000 responses from five open-weight multimodal models. We develop two routing methods: a Value Router that learns from individual human annotations when additional context can improve agreement, and a Peer Disagreement Gate that uses a second model to guide evidence acquisition without determining the final label. Our results show that (1) parent-video context 
    
[^23]: Transformer 即波变换器：一个假设及其实验证据

    Transformers Are Wave Transformers: A Hypothesis and Experimental Evidence

    [https://arxiv.org/abs/2612.24689](https://arxiv.org/abs/2612.24689)

    该论文提出并实验验证了“Transformer 即波变换器”的假设——Transformer 通过调制、混频与选择性传递 token 位置间的振荡来运作，实验表明 token 角色可预测注意力分数任务相关分量的振幅与相位（恢复 98.2% 的配对间隔损失），相位与混频规则可预测内部激活变化（降低 68.34%–86.92% 的平方误差）。

    

    我们假设 Transformer 通过调制、混频以及跨 token 位置选择性地传递振荡，扮演着“波变换器”的角色。我们在未进行低比特量化的 Qwen3-0.6B-Base 模型上检验了三个预测。第一，token 的角色应当能够预测注意力分数中任务相关分量的振幅与相位。在不规则间距的查找表上，一个由 32 个冻结系数组成、以 token 角色为索引的正弦函数，能够恢复因移除一个旋转位置编码坐标对的分数贡献所造成的平均配对间隔损失（pairing-margin loss）的 98.2%；而以位置模 4 为索引的模板仅能恢复 41.7%。第二，相位与混频规则应当能够预测内部激活的变化。基于单 token 分隔符偏移校准的相位规则，能够预测更大偏移所带来的影响。在四种周期性格式的输入源上，相较于“预测无变化”的基线，该规则将第二层前馈块处的平方误差降低了 68.34% 至 86.92%。（摘要原文在此处截断）

    arXiv:2612.24689v1 Announce Type: cross  Abstract: We hypothesize that Transformers act as wave transformers by modulating, mixing, and selectively transmitting oscillations across token positions. We test three predictions in Qwen3-0.6B-Base without low-bit quantization. First, token roles should predict the amplitude and phase of a task-relevant component of attention scores. On irregularly spaced lookup tables, a sinusoid with 32 frozen coefficients indexed by token roles recovers 98.2% of the mean pairing-margin loss caused by removing the score contribution of one rotary coordinate pair. A template indexed by position modulo four recovers 41.7%. Second, phase and mixing rules should predict changes in internal activations. A phase rule calibrated on one-token delimiter shifts predicts the effects of larger shifts. Across four periodically formatted input sources, it reduces squared error at a layer-2 feed-forward block by 68.34% to 86.92% relative to predicting no change. Two-tone
    
[^24]: 当心智理论成为谈判实力：大语言模型谈判者的行为画像

    When Theory of Mind Becomes Bargaining Power: Behavioral Profiles of LLM Negotiators

    [https://arxiv.org/abs/2612.24649](https://arxiv.org/abs/2612.24649)

    该论文在Colored Trails谈判博弈中利用影子智能体行动似然与贝叶斯模型选择推断大语言模型的递归心智理论层级，发现不同模型呈现不同阶数的ToM行为画像（Gemini-2.5-Pro为二阶，GPT-OSS和Claude-Sonnet-4.6为一阶），并证明这种功能性心智理论能力的差异直接转化为谈判中的议价实力不对称。

    

    随着大语言模型（LLM）成为谈判智能体，模型的选择可能决定谁获益、谁让步。我们探究这些谈判不对称性是否可由功能性心智理论式行为来预测：关键不在于模型能否描述信念，而在于其行动是否与对隐藏目标和可能反应的递归对手建模相一致。我们在 Colored Trails 中研究这一问题，这是一个受控的混合动机谈判博弈，具有私有目标、可观察资源以及已确立的计算型心智理论智能体层级。针对每个 LLM 的行动轨迹，实现 ToM0、ToM1、ToM2 及随机策略的被动影子智能体计算行动似然；随机效应贝叶斯模型选择确定最拟合的递归行为画像。推断出的画像揭示了具有实质影响的不对称性：GPT-OSS 和 Claude-Sonnet-4.6 最适合用一阶心智理论式策略来解释，而 Gemini-2.5-Pro 则始终最适合用二阶心智理论式策略来解释。

    arXiv:2612.24649v1 Announce Type: cross  Abstract: As LLMs become negotiation agents, model choice can shape who gains and who concedes. We ask whether these bargaining asymmetries are predicted by functional Theory-of-Mind-like behavior: not whether a model can describe beliefs, but whether its actions align with recursive opponent modeling over hidden goals and likely responses. We study this in Colored Trails, a controlled mixed-motive negotiation game with private goals, observable resources, and an established hierarchy of computational ToM agents. For each LLM action trace, passive shadow agents implementing ToM0, ToM1, ToM2, and random strategies compute action likelihoods; Random Effects Bayesian Model Selection identifies the best-fitting recursive profile. The inferred profiles reveal consequential asymmetries. GPT-OSS and Claude-Sonnet-4.6 are best explained by first-order ToM-like strategies, while Gemini-2.5-Pro is consistently best explained by a second-order ToM-like str
    
[^25]: SEA：面向对话式大数据分析的有状态执行环境

    SEA: Stateful Execution Environment for Conversational Big Data Analytics

    [https://arxiv.org/abs/2612.24641](https://arxiv.org/abs/2612.24641)

    该论文提出SEA框架，将对话式大数据分析的可预测工作流程建模为有向无环图，通过分离高延迟的数据子集选取与低延迟的洞察生成来最大化状态复用，从而将LLM智能体的复杂开放式规划简化为在结构化流程中选择最优恢复点的任务。

    

    大语言模型（LLM）智能体正日益被应用于数据分析领域，但现有系统往往将每个用户请求视为独立处理，导致效率低下和多轮交互的碎片化。我们认为，有效的智能体必须在编码了领域固有结构的环境中运行。在对话式大数据分析场景中，这种结构遵循一个可预测的工作流程——从数据发现到子集选取、分析以及结果呈现。这将智能体的角色从复杂的开放式规划重新定义为更易处理的任务：策略性地选择在结构化流程中的哪个位置恢复执行，以最大化状态复用。为此，我们提出了有状态执行环境（SEA），这是一个将该工作流程建模为有向无环图的框架，并将高延迟的数据子集选取与低延迟的洞察生成分离开来。双重表示状态模型使基于大语言模型的规划器能够进行推理

    arXiv:2612.24641v1 Announce Type: new  Abstract: Large language model (LLM) agents are increasingly applied to data analytics, but existing systems often treat each user request independently, leading to inefficiency and fragmented multi-turn interactions. We argue that effective agents must operate within environments that encode the inherent structure of the domain. In the case of conversational big data analytics, this structure follows a predictable workflow - from data discovery to subsetting, analysis, and presentation. This reframes the agent's role from complex, open-ended planning to a more tractable task: strategically selecting where to resume a structured process to maximize state reuse. To this end, we introduce the Stateful Execution Environment (SEA), a framework that models this workflow as a directed acyclic graph and separates high-latency data subsetting from low-latency insight generation. A dual-representation state model enables the LLM-based planner to reason ove
    
[^26]: SCILINEAGE：面向综述时机审计、空白领域预测与活体领域谱系的结构化框架

    SCILINEAGE, a Structural Framework for Survey Timing Audit, White Space Prediction, and Living Domain Genealogies

    [https://arxiv.org/abs/2612.24627](https://arxiv.org/abs/2612.24627)

    SCILINEAGE是一个运行在单篇综述之上的结构化框架，能在无需预定义类别的情况下从开放学术结构中自动发现并命名新兴领域，从而审计新综述的撰写时机、预测研究空白，并维护保留历史连续性的活体领域谱系。

    

    arXiv:2612.24627v1 公告类型：新论文 摘要：当前人工智能领域的研究进展速度已超过静态综述所能捕捉的范围。随着每年数以万计的预印本论文涌现，瓶颈已不再是为已知主题撰写综述文字，而是必须首先解决两个上游问题：其一，必须判断何时、针对何处有必要撰写一篇新的综述；其二，必须在不抹除历史的前提下追踪一个领域如何演变。现有的自动化工具仅在单次静态评审内运作：它们预先假定一个固定主题，并在每次运行时从头重建扁平化大纲。因此，处于早期引用滞后期的新兴领域会被遗漏，而分类体系在多次更新之间也会丧失连续性。为解决这两个问题，本文提出SCILINEAGE——一个运行于单篇综述之上的结构化框架。在宏观层面，它无需预定义类别，即可从开放的学术结构中发现并命名新兴领域。这一发现过程结合了书目耦合、研究者……（原文摘要至此截断）

    arXiv:2612.24627v1 Announce Type: new  Abstract: Research in artificial intelligence now moves faster than static surveys can capture. As tens of thousands of preprints appear each year, the bottleneck is no longer writing prose for a known topic. Instead, two upstream problems must be solved. It must first be decided when and where a new survey is warranted. It must then be tracked how a domain evolves without erasing its history. Existing automated tools operate within a single static review. A fixed topic is assumed in advance, and flat outlines are rebuilt from scratch on each run. As a result, emerging areas are missed during early citation lag, and taxonomy continuity is lost across updates. To address both problems, SCILINEAGE is introduced as a structural framework operating above individual reviews. At the macro level, emerging domains are discovered and named from open scholarly structure without predefined categories. This discovery combines bibliographic coupling, researche
    
[^27]: 修复还是回忆？通过反事实PDF扰动衡量文档忠实度

    Repair or Recall? Measuring Document Faithfulness with Counterfactual PDF Perturbations

    [https://arxiv.org/abs/2612.24622](https://arxiv.org/abs/2612.24622)

    该论文提出WikiPDF-VQA反事实基准，通过对多页PDF文档中承载答案的表格单元格进行扰动，揭示视觉-语言模型会利用训练数据中记忆的事实来“修复”被篡改的文档内容而非忠实阅读页面，且这种修复行为随模型对该事实的记忆程度而增强。

    

    视觉-语言模型在回答文档相关问题时，可能是通过阅读所给定的页面，也可能是从训练数据中回忆熟悉的事实，然而标准基准测试对这两种行为的评分方式是相同的。我们提出了WikiPDF-VQA，这是一个反事实基准，它对渲染为多页PDF的维基百科文章中包含答案的表格单元格进行扰动，并根据实际显示的文档对模型进行评分。在随机抽样的文章上对8个开源权重模型进行测试，将答案破坏为无意义词汇会使准确率从73.5%降至44.0%，而用另一个真实值替换答案则使准确率保持在71.8%。为了将记忆与语言修复先验区分开来，我们在无文档条件下对每个事实进行闭卷探测，涵盖随机文章集和热门文章集。即使模型在没有文档的情况下无法回忆起某个事实，它仍有20.4%的概率会将拼写错误替换为原始值。当模型能够回忆起该事实时，这一比例上升至39.7%，这表明两者……

    arXiv:2612.24622v1 Announce Type: new  Abstract: Vision-language models may answer document questions either by reading the page they are given or by recalling a familiar fact from training data, yet standard benchmarks score both behaviours identically. We introduce WikiPDF-VQA, a counterfactual benchmark that perturbs answer-bearing table cells in Wikipedia articles rendered as multi-page PDFs and scores models against the displayed document. Across 8 open-weight models on randomly sampled articles, corrupting an answer into a non-word reduces accuracy from 73.5% to 44.0%, whereas replacing it with a different real value leaves accuracy at 71.8%. To separate memory from a linguistic repair prior, we probe each fact closed-book, across both our random and our popular article sets. Even when a model cannot recall a fact without the document, it replaces a typo with the original value 20.4% of the time. When the model can recall the fact, this rate rises to 39.7%, showing that both the 
    
[^28]: 基于本体论分化的人类与人工智能词典结构深度排序：一种新的基于语义的分析框架

    A Structural Depth Ordering of Human and AI Lexicons via Ontological Differentiation: A New Semantics-Based Analytical Framework

    [https://arxiv.org/abs/2612.24619](https://arxiv.org/abs/2612.24619)

    该论文提出了一种基于强本体论分化（SOD）和终止级别（TL）的新语义分析框架，能够测量传统网络拓扑特性无法捕捉的词典语义深度，并据此对人类与AI生成的词典进行结构深度排序。

    

    语言语料库的结构分析通常依赖图论和统计特性（如度分布、中心性、聚类），这些特性能够捕捉拓扑组织，却忽略了组合定义中所编码的语义深度。我们引入了一种基于形式化语义距离的补充方法，提出人类词典构成了一个“语言模型”，其可测量的语义特征可通过递归定义分析得以揭示。采用Garcia-Cuadrillero等人（2026, PRE）提出的强本体论分化（SOD）与终止级别（TL）的改进表述，我们比较了六个语料库：四个人工编纂的词典、一个保持度的零模型，以及一个由GPT-5.4生成的词典。我们的发现分三个阶段展开：（1）SOD和TL在很大程度上独立于标准网络特性，同时彼此之间强烈相关（r=0.81）；（2）标准特性很容易……（原文摘要在此处截断）

    arXiv:2612.24619v1 Announce Type: new  Abstract: The structural analysis of linguistic corpora typically relies on graph-theoretic and statistical properties (e.g., degree distributions, centrality, clustering), which capture topological organization but miss the semantic depth encoded in compositional definitions. We introduce a complementary approach grounded in formalizing semantic distance, positing that a human lexicon forms a Linguistic Model with a measurable semantic signature revealed through recursive definitional analysis. Using a refined formulation of Strong Ontological Differentiation (SOD) and the Termination Level (TL) from Garcia-Cuadrillero et al. (2026, PRE), we compare six corpora: four human-curated lexicons, a degree-preserving null model, and a lexicon generated by GPT-5.4. Our findings unfold in three stages: (1) SOD and TL are largely independent of standard network properties while strongly correlating with each other ($r=0.81$); (2) standard properties easily
    
[^29]: 纯语音语言模型的缩放定律

    Scaling Laws for Speech-Only Language Models

    [https://arxiv.org/abs/2612.24604](https://arxiv.org/abs/2612.24604)

    该论文首次为纯语音语言模型建立了神经缩放定律，通过在700万小时语音上训练50余个模型配置，发现其呈现“容量饥渴”特性（最优参数量随计算量的增长显著快于数据量），并证明验证损失可作为其语言、发声与声学能力的可靠评估指标。

    

    最近的统一语音分词器旨在同时捕捉副语言与声学线索以及语言内容，使纯语音语言模型无需文本监督，即可建模不仅“说了什么”，还包括“如何说的”。然而，当单一的下一词预测目标必须同时建模从局部声学到全局语言结构的多个抽象层次时，纯语音语言模型如何随计算量 C 扩展、以及与文本语言模型相比表现如何，仍不清楚。我们采用 IsoFLOP 方法，在从700万小时语料库中提取的语音上从头训练了超过50种模型配置，首先证明验证损失是核心语言学、发声和声学特性的可靠代理指标。基于这一关联，我们推导了描述损失如何随模型容量 N 和数据量 D 改进的神经缩放定律，揭示了一种“容量饥渴”的扩展机制（N* ∝ C^0.70 对比 D* ∝ C^0.34），使纯语音语言模型对数据的需求……

    arXiv:2612.24604v1 Announce Type: cross  Abstract: Recent unified speech tokenisers are designed to capture paralinguistic and acoustic cues alongside linguistic content, allowing speech-only language models (spoken LMs) to model not only what is said but also how it is spoken, without text supervision. Yet when one next-token objective must jointly model multiple scales of abstraction, from local acoustics to global linguistic structure, it remains unclear how spoken LMs scale with compute $C$ or compare with text LMs. Following an IsoFLOP approach across over 50 model configurations trained from scratch on speech drawn from a 7M-hour corpus, we first show that validation loss is a reliable proxy for core linguistic, vocal, and acoustic properties. Building on this link, we derive neural scaling laws describing how loss improves with capacity $N$ and data $D$, revealing a capacity-hungry regime ($N^* \propto C^{0.70}$ vs. $D^* \propto C^{0.34}$) that makes spoken LMs increasingly data
    
[^30]: HistCaliper：一个通过思想图谱归纳实现学者校准的大语言模型定量历史分析框架

    HistCaliper: A Scholar-Calibrated LLM Framework for Quantitative Historical Analysis via Idea Graph Induction

    [https://arxiv.org/abs/2612.24578](https://arxiv.org/abs/2612.24578)

    该论文提出学者校准的HistCaliper框架，利用大语言模型从历史文本中归纳有据可依的思想图谱并构建可计算的宏观表征，实现了可追溯原始文献的长时段定量历史分析。

    

    大语言模型如今通过信息提取和数据分析支持定量历史研究，尤其是在思想史领域。然而，三个局限性阻碍了它们在历史研究中的应用：现有工作 将思想操作化为词汇形式，而非历史学家所研究的更广泛、更抽象的概念构念； 局限于信息提取或历时性案例研究，无法触及长时段的历史模式； 很少将研究发现追溯回原始文献进行解释。为了解决这些不足，我们提出了HistCaliper，一个由学者校准的、大语言模型驱动的大规模思想图谱归纳与定量历史分析框架。在领域学者协商一致的研究协议指导下，大语言模型从历史文本中归纳出有文献依据的思想图谱，HistCaliper将其组织为具有可计算特征的宏观表征，以支持长时段的历史发现。

    arXiv:2612.24578v1 Announce Type: new  Abstract: Large language models (LLMs) now support quantitative history through information extraction and data analysis, especially in intellectual history. Yet three limitations hinder their adoption in historical research: existing work (i) operationalizes ideas as lexical forms rather than the broader, more abstract constructs historians study; (ii) stays confined to information extraction or diachronic case studies, leaving long-horizon historical patterns out of reach; and (iii) rarely traces findings back to sources for interpretation. To address these gaps, we propose HistCaliper, a scholar-calibrated, LLM-driven framework for large-scale idea graph induction and quantitative historical analysis. Guided by a research protocol reconciled among domain scholars, LLMs induce source-grounded idea graphs from historical texts, which HistCaliper organizes into macro-level representations with computable features for long-horizon historical discov
    
[^31]: CEDA：面向无监督跨领域委婉语检测的跨出口解耦与原型锚定方法

    CEDA: Cross-Exit Disentanglement and Prototype Anchoring for Unsupervised Cross-Domain Euphemism Detection

    [https://arxiv.org/abs/2612.24561](https://arxiv.org/abs/2612.24561)

    提出CEDA无监督跨领域委婉语检测框架，通过跨出口共识残差解耦模块将源领域词汇捷径与可迁移的语境-语用线索分离，并利用原型锚定缓解伪标签噪声对目标语义结构的干扰，从而在无需目标领域标注的情况下实现有效检测。

    

    委婉语检测旨在判断某个表达在特定语境中是否被委婉地使用，是内容审核的基础任务。然而，委婉语在不同主题和社区间快速演变，使得为新领域进行标注的成本高昂，并导致监督模型在跨领域迁移时性能显著下降。因此，无监督跨领域委婉语检测变得至关重要，但它面临两个关键挑战。首先，源领域的词汇捷径与可迁移的语境-语用线索相互纠缠；整体对齐可能因此保留虚假相关性，或丢弃用于区分委婉语的关键信息。其次，在缺乏目标领域标签的情况下，类级别对齐只能依赖含噪声的伪标签，这可能会扭曲目标领域的语义结构。为此，我们提出了CEDA，一个由两个核心模块构成的无监督跨领域委婉语检测框架。跨出口共识残差解耦模块将……（原文摘要在此处截断）

    arXiv:2612.24561v1 Announce Type: new  Abstract: Euphemism detection aims to determine whether an expression is used euphemistically in context and is fundamental to content moderation. However, euphemisms evolve rapidly across topics and communities, making annotation for new domains costly and causing supervised models to degrade significantly under cross-domain transfer. Unsupervised cross-domain euphemism detection thus becomes essential, yet faces two key challenges. First, source-domain lexical shortcuts are entangled with transferable contextual-pragmatic cues; holistic alignment can thus preserve spurious correlations or discard euphemism-discriminative information. Second, without target-domain labels, class-level alignment relies on noisy pseudo-labels, which can distort the target semantic structure. To this end, we propose CEDA, an unsupervised cross-domain euphemism detection framework comprising two core modules. The cross-exit consensus residual decoupling module separat
    
[^32]: 基于语料库的希腊公共文本中安乐死框架化话语分析（2015-2026）：一个数字人文框架

    A Corpus-Driven Discourse Analysis of Euthanasia Framing in Greek Public Text (2015-2026): A Digital Humanities Framework

    [https://arxiv.org/abs/2612.24525](https://arxiv.org/abs/2612.24525)

    本文提出了一种结合细读与数字人文工作流程的语料库驱动话语分析框架，揭示了2015-2026年希腊公共话语中安乐死辩论的四大核心框架，并发现辩论焦点已从简单的支持与反对转向监管、保障措施与机构信任等更深层次议题。

    

    本文考察了2015年至2026年间安乐死与协助死亡在希腊公共话语中是如何被框架化的。研究聚焦于一个公共文本语料库，包括新闻报道、评论文章、机构材料以及开放获取的医学或生命伦理学来源。该研究将细读方法与数字人文工作流程相结合，以同时研究单个论点的含义以及语料库中呈现的更广泛模式。分析表明，希腊的这场辩论主要由四个框架塑造：尊严与摆脱痛苦的解脱、自主与自我决定、滥用风险与保护弱势群体，以及更广泛的社会后果。研究还表明，大部分辩论并不局限于支持与反对之间的简单对立，而是常常转向监管、保障措施、医疗责任和机构信任等问题。

    arXiv:2612.24525v1 Announce Type: cross  Abstract: This paper examines how euthanasia and assisted dying are framed in Greek public discourse between 2015 and 2026. The study focuses on a corpus of public texts, including news articles, opinion pieces, institutional material, and open-access medical or bioethical sources. It combines close reading with a Digital Humanities workflow in order to study both the meaning of individual arguments and the broader patterns that appear across the corpus. The analysis shows that the Greek debate is shaped mainly by four frames: dignity and relief from suffering, autonomy and self-determination, risk of abuse and protection of vulnerable people, and wider social consequences. The study also shows that much of the debate does not remain limited to a simple opposition between support and rejection. Instead, it often moves towards questions of regulation, safeguards, medical responsibility, and institutional trust. Particular attention is given to th
    
[^33]: 信念探针也能读出过时照片：LLM中故事层面信念解码的假照片对照

    Belief Probes Can Read Outdated Photographs Too: A False-Photograph Control for Story-Level Belief Decoding in LLMs

    [https://arxiv.org/abs/2612.24521](https://arxiv.org/abs/2612.24521)

    该研究将心理学的假照片任务作为对照引入LLM信念解码研究，发现能从模型激活中解码错误信念的线性探针同样能区分过时照片与当前照片（且探针效果依赖信念故事的编写方式），证明准确的信念解码并不能表明探针专门表征心理状态。

    

    当线性探针能够从语言模型的激活中判断故事人物是否持有错误信念时，人们很容易得出该模型表征了心理状态的结论。心理学的对照方法是假照片任务：在场景改变之前拍摄的照片会像错误信念一样过时，但不涉及任何心智。我们在故事最后一个词元处（即任何问题被提出之前）拟合一个探针来区分错误信念故事和真实信念故事，然后在不重新训练的情况下将其应用于照片故事。该探针能够在Llama-3.3-70B和Qwen2.5-72B中区分过时照片和当前照片，在Llama的第31至43层中AUROC达到或超过0.95。而在第二组更长的信念故事上拟合的探针迁移效果差得多（在Llama中峰值仅0.67），因此该效应取决于信念故事的编写方式。因此，准确的信念解码并不能证明探针专属于心理状态，我们建议测试假照片对照。

    arXiv:2612.24521v1 Announce Type: cross  Abstract: When a linear probe can tell from a language model's activations whether a story character holds a false belief, it is tempting to conclude that the model represents mental states. Psychology's control for this is the false-photograph task: a photograph taken before a scene changes is outdated just as a false belief is, but involves no mind. We fit a probe to separate false-belief from true-belief stories at the last story token, before any question is asked, and then apply it without retraining to photograph stories. It separates outdated photographs from current ones in Llama-3.3-70B and Qwen2.5-72B, with AUROC at or above 0.95 across layers 31 to 43 in Llama. A probe fitted on a second, longer set of belief stories transfers much less (peak 0.67 in Llama), so the effect depends on how the belief stories are written. Accurate belief decoding therefore does not show that a probe is specific to mental states, and we recommend testing b
    
[^34]: 少即是多：现代通用智能体范式

    Less Is More: Modern General Agent Paradigm

    [https://arxiv.org/abs/2612.24511](https://arxiv.org/abs/2612.24511)

    本文认为现代通用智能体的可靠性源于更强的约束机制和更克制的设计而非更强的模型，并通过挖掘两个真实代码库的完整开发历史，提出将“最小智能体”定义为智能体循环加工具调用能力，其余运行时组件按必要性分层引入。

    

    少即是多。我们认为，现代通用智能体的可靠性并非来自更强的模型，而是来自更强的约束机制和更克制的设计：单一模型循环、单一工具分发路径、默认拒绝的权限、显式预算、持久化状态，以及推迟——或删除——一切尚无法保证正确性的内容的纪律。我们通过对两个真实代码库完整开发历史的回顾来支撑这一论点：一个多用户智能体运行时（3,242次提交、386个拉取请求、约17.4万行Python代码）及其所依赖的模型网关（187次提交、45个拉取请求、约4.8万行Go代码），拉取请求活动时间为2026年10月15日至2026年12月15日。通过挖掘提交记录、拉取请求动机、规格说明文档和工程需求台账，我们（i）将最小智能体定义为智能体循环加上工具调用能力，并根据其余运行时组件必须到位的时间对其进行分层……

    arXiv:2612.24511v1 Announce Type: new  Abstract: Less is more. A modern general agent, we argue, owes its reliability not to a stronger model but to \emph{stronger constraint mechanisms and more restrained design}: one model loop, one tool-dispatch path, default-deny permissions, explicit budgets, durable state, and the discipline to defer---or delete---everything that cannot yet be kept correct. We ground that thesis in a retrospective over the full development history of two real repositories: a multi-user agent runtime (3{,}242 commits, 386 pull requests, $\approx$174k lines of Python) and a model gateway it depends on (187 commits, 45 pull requests, $\approx$48k lines of Go), with pull-request activity from 2026-10-15 to 2026-12-15. Mining commits, pull-request motivations, specification documents, and an engineering-requirements ledger, we (i)~define the \emph{minimal agent} as an agent loop plus tool-calling capability, layering the rest of the runtime by when it must arrive (bef
    
[^35]: HelixLoop：通过循环过渡块扩展循环Transformer

    HelixLoop: Scaling Looped Transformers with Loop Transition Blocks

    [https://arxiv.org/abs/2612.24497](https://arxiv.org/abs/2612.24497)

    HelixLoop通过在循环Transformer每次循环出口处插入轻量级循环过渡块，构建读写双流机制，在扩展有效深度的同时避免损害精确联想记忆能力。

    

    循环Transformer通过反复应用权重共享的堆栈来扩展有效深度。即使采用注意力残差，均匀循环在数次迭代后仍会出现收益递减，在共享出口处产生读出突变，而已写入的已完成块则保持静态。在共享层内插入线性循环混合器虽能降低损失，却会严重损害精确的联想记忆能力。我们提出HelixLoop，在一个保持完整的标准注意力核心周围分离出非共享的前奏层与尾声层，并在每次循环出口处添加轻量级的循环过渡块。与注意力残差相结合，这些更新构成一个读写双流机制，利用每次循环的增量和轨迹摘要来重新缩放已完成的块并精炼最终块，同时保持每个条目各自可读。在固定深度训练中比较局部与循环边界核，揭示了核心深度与记忆之间的权衡：紧凑的核心受益于循环……（原文摘要在此处截断）

    arXiv:2612.24497v1 Announce Type: cross  Abstract: Looped Transformers scale effective depth by repeatedly applying a weight-shared stack. Even with Attention Residuals, uniform looping suffers diminishing returns after a few passes, with abrupt readout shifts at shared exits while completed blocks remain static once written. Inserting linear recurrent mixers inside shared layers lowers loss, but can severely degrade exact associative recall. We introduce HelixLoop, separating unshared prelude and coda layers around an intact standard-attention core with a lightweight Loop Transition Block at each pass exit. Alongside Attention Residuals, these updates form a read-write dual stream that uses each pass increment and trajectory summary to rescale completed blocks and refine the final block while keeping every entry individually readable. Comparing local and recurrent boundary kernels in fixed-depth training reveals a core-depth memory trade-off, as compact cores benefit from recurrent st
    
[^36]: 面向马铃薯疫病分类的视觉-语言指令微调：从标签盲观测到鉴别推理

    Vision-Language Instruction Tuning for Potato Blight Classification: From Label-Blind Observation to Differential Reasoning

    [https://arxiv.org/abs/2612.24496](https://arxiv.org/abs/2612.24496)

    该研究发现，在马铃薯早疫病与晚疫病分类任务中，仅用诊断结果微调视觉-语言模型反而优于加入生成的结构化视觉观测——后者会导致三个模型的准确率显著下降，最高降幅达18.45个百分点。

    

    预训练的视觉-语言模型可以通过图像-诊断配对数据进行适配，用于对马铃薯叶片图像进行分类。我们测试了在这些配对中加入生成的视觉观测是否能提升早疫病与晚疫病的分类效果。我们分别以仅诊断目标，以及标签盲结构化观测加诊断两种方式，微调了 Gemma 4 26-a4b、Mistral Small 3.1 24B 和 Qwen3.8-27B。全部六次实验均使用相同的图像划分和诊断提示词。在466张保留测试图像上，去除包裹的JSON围栏后，仅诊断模式的准确率分别为97.85%、96.57%和74.46%。添加结构化观测使准确率分别下降1.72、10.09和18.45个百分点，其中Mistral的大部分额外错误以及Qwen的全部额外错误均发生在晚疫病图像上。由于输出格式问题，严格的JSON解析逆转了Gemma的对比结果。一项针对Gemma的五种条件消融实验进一步比较了自由格式描述、有依据的（摘要在此处被截断）

    arXiv:2612.24496v1 Announce Type: cross  Abstract: Pretrained vision-language models can be adapted to classify potato leaf images using image-diagnosis pairs. We test whether adding generated visual observations to those pairs improves Early Blight versus Late Blight classification. We fine-tuned Gemma 4 26-a4b, Mistral Small 3.1 24B, and Qwen3.8-27B with diagnosis-only targets and with label-blind structured observations plus diagnosis. All six runs used the same image partitions and diagnosis prompt. On 466 held-out images, diagnosis-only accuracy after removing enclosing JSON fences was 97.85%, 96.57%, and 74.46%, respectively. Adding structured observations reduced accuracy by 1.72, 10.09, and 18.45 percentage points, with most of the additional errors in Mistral and all additional errors in Qwen occurring on Late Blight images. Strict JSON parsing reversed the Gemma comparison because of output formatting. A five-condition Gemma ablation further compared free-form captions, groun
    
[^37]: 小到只需一个核心：460万参数的多语言流式文本转语音

    Small Enough for One Core: Multilingual Streaming TTS with 4.6M Parameters

    [https://arxiv.org/abs/2612.24460](https://arxiv.org/abs/2612.24460)

    该论文提出一个仅460万参数的多语言流式语音合成模型，可在单个CPU核心上实时合成八种语言语音，并支持无需双语录音的跨语言声音克隆。

    

    覆盖多种语言并支持声音克隆的语音合成器通常拥有数亿参数，需要显卡才能运行；而几百万参数的模型虽可在处理器上运行，但每种模型只能支持一种语言。我们构建了一个仅460万参数的模型，能够在单个处理器核心上随文本到达实时合成八种语言的语音。首先，声音和语言以独立的查找表形式输入网络，使得仅用一种语言录制的声音能够朗读其他七种语言，无需任何说话者用两种语言录音。其次，注意力和卷积仅看到词块和过去的信息，使流式合成与整句合成的音频差异低于信号59 dB，预测自然度仅损失0.19，词错误率无损失。第三，通过将音高和频谱包络的时间分布与录音匹配的损失函数，减少了导致低沉声音机械呆板且词错误率无法检测的过度平滑问题。在123小时的公开录音上，该模型达到平均2.4%的词错误率。

    arXiv:2612.24460v1 Announce Type: cross  Abstract: Speech synthesisers that cover many languages and clone voices have hundreds of millions of parameters and need a graphics card; those of a few million run on a processor but serve one language each. We build one model of 4.6 million parameters that speaks eight languages as text arrives, on one processor core. First, voice and language enter the network as separate lookup tables, so that a voice recorded in one language reads the other seven with no speaker recorded in two. Second, attention and convolutions see only chunks of words and the past, so that streamed and whole-utterance audio match to 59 dB below the signal, at a cost of 0.19 in predicted naturalness and none in word error. Third, losses that match the temporal spread of pitch and spectral envelope to recordings reduce over-smoothing that made low voices robotic and that word error missed. On 123 hours of public recordings the model reaches a mean word error rate of 2.4%,
    
[^38]: 超越图表：探究视觉语言模型在孟加拉语几何上的能力

    Beyond the Diagram: Probing VLMs on Bangla Geometry

    [https://arxiv.org/abs/2612.24448](https://arxiv.org/abs/2612.24448)

    该研究提出了首个孟加拉语几何推理基准BanglaGeo（含9,693道课程对齐题目及1,114道图形题子集VisGeo），评估八个开源视觉语言模型后发现英语思维链提示在大多数模型上优于孟加拉语思维链。

    

    尽管在评估视觉语言模型（VLM）几何推理能力方面不断取得进展，但其在孟加拉语上的能力在很大程度上仍未被探索。现有的几何基准主要针对高资源语言，而孟加拉语数学推理基准则专注于基于文本的算术和代数，使几何问题——尤其是依赖图形的问题——未得到解决。为弥合这一差距，我们引入了BanglaGeo，这是一个包含9,693道与课程对齐的孟加拉语几何问题的基准，涵盖五个主题和多种任务设置，其中包括包含1,114道基于图形问题的子集VisGeo。我们使用零样本和思维链提示，以英语和孟加拉语评估了八个开源视觉语言模型。在VisGeo上，我们比较了图形、文本描述及其组合，并通过人工标注在四个维度上进行了错误分析。我们的结果揭示了三个关键发现：对于大多数模型，英语思维链优于孟加拉语思维链。

    arXiv:2612.24448v1 Announce Type: new  Abstract: Despite growing progress in evaluating vision-language models (VLMs) on geometric reasoning, their capabilities in Bangla remain largely unexplored. Existing geometry benchmarks predominantly target high-resource languages, while Bangla mathematical reasoning benchmarks focus on text-based arithmetic and algebra, leaving geometry, particularly diagram-dependent problems, unaddressed. To bridge this gap, we introduce BanglaGeo, a benchmark of 9,693 curriculum-aligned Bangla geometry problems across five topics and multiple task settings, including VisGeo, a subset of 1,114 diagram-based problems. We evaluate eight open-source VLMs using zero-shot and chain-of-thought (CoT) prompting in English and Bangla. On VisGeo, we compare diagrams, textual descriptions, and their combination, complemented by human-annotated error analysis across four dimensions. Our results reveal three key findings: English CoT outperforms Bangla CoT for most models
    
[^39]: 迈向以词汇多样性为中心的语言资源

    Towards Lexical-Diversity-Centric Language Resources

    [https://arxiv.org/abs/2612.24446](https://arxiv.org/abs/2612.24446)

    本文提出了一种以词汇多样性为中心的多语言资源开发框架，通过结合专家与众包的双向方法（借助LingoGap平台）显式建模词汇等价性与不可翻译性，避免以英语为枢纽的传统偏见。

    

    词汇语义资源是多语言自然语言处理（NLP）的基础，然而现有资源往往无法充分体现语言多样性，其原因在于词汇覆盖不完整、以英语为中心的构建方式，以及对特定语言和文化概念及跨语言词汇空缺的表示有限。本文提出了一种以词汇多样性为中心的多语言资源开发方法，该方法显式地对词汇等价性和不可翻译性进行建模。我们提出了一个混合式、以人为本的框架，将专家众包与可扩展的众包方法相结合，以系统地识别词汇空缺和等价词汇化形式。该框架采用双向设计，避免依赖英语作为枢纽语言，并通过专门为此目的开发的众包平台LingoGap加以实现。该方法在多种语言上进行了评估。

    arXiv:2612.24446v1 Announce Type: new  Abstract: Lexical-semantic resources are fundamental to multilingual natural language processing (NLP), yet existing resources often inadequately represent linguistic diversity due to incomplete lexical coverage, English-centric construction practices, and the limited representation of language- and culture-specific concepts and cross-lingual lexical gaps. This paper introduces a lexical-diversity-centric approach to multilingual resource development that explicitly models both lexical equivalence and untranslatability. We propose a hybrid, human-centered framework that integrates expert-sourcing with a scalable crowdsourcing methodology to systematically identify lexical gaps and equivalent lexicalizations. The framework adopts a bidirectional design that avoids reliance on English as a pivot language and is operationalized through LingoGap, a crowdsourcing platform developed specifically for this purpose. The approach is evaluated across linguis
    
[^40]: Tangram-DGU：多模态大语言模型中设计生成与理解的基准测试

    Tangram-DGU: Benchmarking Design Generation and Understanding in Multimodal Large Language Models

    [https://arxiv.org/abs/2612.24433](https://arxiv.org/abs/2612.24433)

    提出了基于抽象七巧板的Tangram-DGU基准，通过设计生成与设计理解两大类共六项任务，首次系统性评估了多模态大语言模型构建和理解几何连贯、语义有意义组合性设计的能力。

    

    现实世界的设计要求将元素安排在合适的空间构型中，使最终的作品在几何上连贯、在语义上富有表现力。人类观察者会自然而然地将空间上邻近的元素组合成感知整体，从而使意义从组合中涌现。多模态大语言模型（MLLM）正在迅速重塑设计工作流程，但它们生成和理解此类组合性设计的能力尚未得到系统性评估。我们提出了Tangram-DGU，一个基于抽象七巧板设计的设计生成与理解基准。Tangram-DGU包含两大任务族和六项互补任务。设计生成包括开放式设计、局部补全和错位修复，评估模型能否构建并修订几何上有效且语义上有意义的设计。设计理解包括块命名、分割命名和……（摘要原文在此处截断）

    arXiv:2612.24433v1 Announce Type: cross  Abstract: Real-world design requires arranging elements in appropriate spatial configurations so that the resulting composition is both geometrically coherent and semantically expressive. Human observers naturally group spatially proximate elements into perceptual wholes, allowing meaning to emerge from their composition. Multimodal Large Language Models (MLLMs) are rapidly reshaping design workflows, yet their ability to generate and understand such compositional designs has not been systematically evaluated. We introduce Tangram-DGU, a benchmark for design generation and understanding using abstract tangram designs. Tangram-DGU comprises two task families and six complementary tasks. Design Generation includes Open-Ended Design, Partial Completion, and Misplacement Repair, assessing whether models can construct and revise geometrically valid and semantically meaningful designs. Design Understanding includes Piece Naming, Partition Naming, and 
    
[^41]: 大语言模型对心理测试的回应能够支持什么：态度与心理状态测量中的稳定性与语言效应

    What large language model responses to psychological tests can support: stability and language effects on attitude and mental-state measures

    [https://arxiv.org/abs/2612.24347](https://arxiv.org/abs/2612.24347)

    该研究通过让27个大语言模型在不同语言下多次完成社会支配倾向、权威主义及读心测试，检验了大语言模型心理测量回答的稳定性与语言效应，发现模型回答具有一定稳定性、RMET准确率接近成人均值，但模型间态度差异远小于人际差异，提示其作为人类被试替身的用途存在局限。

    

    大语言模型在心理学研究中越来越多地被用作人类被试的替身以及心理测试的应答者。这类用途假设大语言模型的回答遵循人类的反应模式、不依赖于测试所用语言，并且在重复测试时能够重现。为检验这些假设，27个大语言模型完成了两个社会支配倾向量表（SDO6和SDO7(s)）以及极短权威主义量表（VSA），其中SDO6还以中文作答；21个模型完成了“眼中读心测试”（RMET）。每个条目在没有对话历史的情况下，通过独立请求呈现五次。平均而言，这些模型拒绝基于群体的等级制，其程度强于所引用的人类样本，并对权威主义略有反对；RMET准确率（74%）接近已发表的成人均值（但等价性尚未确立）。然而，态度得分在模型之间的变异小于人与人之间的变异，并且对11……（摘要在此处被截断）

    arXiv:2612.24347v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used in psychological research as stand-ins for human participants and as respondents to psychological tests. Such uses assume that LLM answers follow human response patterns, do not depend on the test's language and repeat when the test is repeated. To test these assumptions, 27 LLMs completed two social dominance orientation scales (SDO6 and SDO7(s)) and the Very Short Authoritarianism scale (VSA), with SDO6 also in Chinese, and 21 completed the Reading the Mind in the Eyes Test (RMET). Every item was presented five times in separate requests without conversation history. On average, the models rejected group-based hierarchy, more strongly than the human samples cited, and leaned slightly against authoritarianism; RMET accuracy (74%) was close to a published adult mean (equivalence not established). However, attitude scores varied less across models than across people, and responses to 11 o
    
[^42]: 保真度-分辨率原理：细粒度信用分配何时促进或损害强化学习

    The Fidelity-Resolution Principle: When Fine-Grained Credit Helps or Hurts Reinforcement Learning

    [https://arxiv.org/abs/2612.24328](https://arxiv.org/abs/2612.24328)

    该论文提出保真度-分辨率原理，证明细粒度信用分配的优势取决于价值估计器在相应分辨率上的保真度，且误差的持续性（persistence）与结构性（structure）而非单纯的相关性，决定了更细粒度的信用反馈是促进还是损害强化学习。

    

    针对推理模型和智能体的强化学习越来越多地在细时间分辨率上进行信用分配，其假设是更密集的反馈能加速学习。我们表明，这一优势取决于价值估计器在信用分配分辨率上的保真度，并且不存在决定更细粒度信用何时有益的通用精度阈值：与真实转移值具有相同相关性的误差可能具有不同的结构，而正是这种结构决定了它是否有益。在受控的马尔可夫决策过程（MDP）中，随着转移值保真度 ρ_ΔV 的下降，局部化信用的优势会发生逆转；当 ρ_ΔV=0.05 时，它在全部八个环境中都显著差于无评论家的结果级训练。有两个相关性无法捕捉的误差特性主导了这种逆转。持续性：训练过程中固定不变的误差不会通过平均而消失，并可能使梯度产生偏差。结构性：在……状态之间共享的误差……

    arXiv:2612.24328v1 Announce Type: cross  Abstract: Reinforcement learning for reasoning models and agents increasingly assigns credit at fine temporal resolutions, assuming denser feedback accelerates learning. We show that this advantage depends on the fidelity of the value estimator at the resolution of credit assignment, and that no universal accuracy threshold determines when finer credit helps: errors with identical correlations to true transition values can have different structures, and the structure decides whether it helps.   In controlled MDPs, the advantage of localized credit reverses as transition-value fidelity $\rho_{\Delta V}$ decreases; at $\rho_{\Delta V}=0.05$ it is significantly worse than critic-free outcome-level training in all eight environments. Two properties of the error, not captured by correlation, govern this reversal. Persistence: errors fixed throughout training do not average away and can bias the gradient. Structure: errors shared across states the est
    
[^43]: 更多智能体，更多回声：为什么LLM多智能体系统忽视了只有单个智能体才知道的信息

    More Agents, More Echo: Why LLM Multi-Agent Systems Overlook What Only One Agent Knows

    [https://arxiv.org/abs/2612.24280](https://arxiv.org/abs/2612.24280)

    该论文揭示了LLM多智能体系统因智能体反复重复共享信息而产生自我强化的“回声”效应，导致系统陷入隐藏信息陷阱并在智能体增多时性能更差，进而提出一种通过广播8字节指纹使信息持有状态可见的后信道机制，确保每个事实只被计入决策一次。

    

    当支持正确答案的事实分散在各智能体手中，而它们共同掌握的事实却指向别处时，LLM多智能体系统会跟随共享的事实做出决策，而且增加智能体数量反而会使情况更糟。社会心理学将人类群体的这种失败称为“隐藏信息陷阱”。我们将这一决策过程视为对智能体消息的真相发现问题，并把这种失败归因于“回声”效应——一种由系统自身制造的信息源之间的依赖性：智能体把消息花在接收者已经掌握的内容上，而每增加一个智能体都会把每个共享事实再重复一遍，因此随着系统规模扩大，共享事实的权重不断累加；通过脚本化同谋实验证实，重复共享事实会降低准确率，而重复隐藏事实则会提高准确率。现有的补救方法从发送方角度决定说什么，却看不到谁掌握了什么。我们引入一种使信息持有状态可见的“后信道”机制，确保每个事实只被纳入决策一次：智能体广播8字节的指纹

    arXiv:2612.24280v1 Announce Type: new  Abstract: When the facts that favor the right answer are spread across agents while the facts they all share point elsewhere, LLM multi-agent systems follow the shared facts, and adding agents makes them worse. Social psychology knows this failure of human groups as the hidden-profile trap. Viewing the decision as truth discovery over the agents' messages, we trace the failure to echo, a dependence among sources that the system creates itself: agents spend their messages on what recipients already hold, and each added agent repeats every shared fact once more, so shared facts gain weight as the system grows; scripted confederates confirm that repeating shared facts lowers accuracy while repeating a hidden fact raises it. Existing remedies decide what to say from the sender's side, without seeing who holds what. We introduce a back-channel that makes holdings visible, so that each fact reaches the decision once: agents broadcast 8-byte fingerprints
    
[^44]: Bienenelfe-Mini：一个小型开放权重混合专家模型

    Bienenelfe-Mini: A Small Open-Weight Mixture-of-Experts Model

    [https://arxiv.org/abs/2612.24263](https://arxiv.org/abs/2612.24263)

    Bienenelfe-Mini是一个总参数119亿、每token激活6.5亿参数的开放权重英德双语混合专家模型，其综合得分在相似规模的MoE和稠密模型中最高，并以Apache 2.0许可证完整开源了各训练阶段的检查点。

    

    我们推出了Bienenelfe-Mini，这是一个英语-德语混合专家transformer模型，总参数量为119亿，每个token激活参数量为6.5亿。Bienenelfe-Mini是我们之前发布的Bienenelfe 1.0架构的缩小版本，并采用更新版Bienenelfe 1.1的训练配方进行训练。Bienenelfe-Mini Base在预训练、中期训练和长上下文扩展阶段共训练了12万亿个token，它作为监督微调和后续强化学习的起点。我们开源了该模型的所有训练阶段，提供了强大的最终检查点以及覆盖完整训练流程的中间检查点，所有检查点均以Apache 2.0许可证发布。在预训练和后训练之后，Bienenelfe-Mini在所有被评估的相似规模的MoE和稠密模型中获得了最高的综合得分。我们还展示了Bienenelfe-Mini在Bienenelfe 1.0和Bienenelfe 1.1开发过程中作为SFT和RL实验代理的用途。

    arXiv:2612.24263v1 Announce Type: cross  Abstract: We introduce Bienenelfe-Mini, an English-German MoE transformer with 11.9B total and 0.65B active parameters per token. Bienenelfe-Mini downscales the architecture of our previously released Bienenelfe 1.0 and is trained with an updated version of the recipe of Bienenelfe 1.1. Bienenelfe-Mini Base trains on 12T tokens across pre-training, mid-training and long-context extension. It acts as the starting point for supervised fine-tuning and subsequent RL. We open-source the model across all stages, providing strong final checkpoints as well as intermediate ones covering the full training pipeline. We release all checkpoints under the Apache 2.0 licence. After both pre-training and post-training, Bienenelfe-Mini has the highest Overall score of all evaluated MoE and dense models of similar size. We also showcase uses of Bienenelfe-Mini as a proxy for SFT and RL experiments during the development of Bienenelfe 1.0 and Bienenelfe 1.1. This 
    
[^45]: 基于并行决策探针的高效缓存兼容序列标注方法

    Highly Efficient Cache-Compliant Sequence Labelling Using Parallel Decision Probes

    [https://arxiv.org/abs/2612.24258](https://arxiv.org/abs/2612.24258)

    该论文提出直接在KV缓存上使用并行独立探针进行序列标注的方法，标注速度最高提升63倍、训练速度最高提升2.8倍，同时准确率媲美甚至超越微调LLM基线。

    

    我们提出了一种面向解码器大语言模型（LLM）序列标注的高效方法。该方法受System-1决策模型的启发，使用独立的探针直接在KV缓存上并行地为每个token判定标签。它的文本标注速度最高可提升63倍，训练速度最高可提升2.8倍，同时在四个开源权重模型和三个基准测试上达到或超越微调LLM基线的准确率。探针的独立性还支持提前退出和训练子采样以进一步提升效率，同时支持选择性标注、流式标注和纠错式标注，使该方法非常适合LLM应用（包括智能体）等场景，在这些场景中标注需要以低延迟和低成本跟上文本生成的速度。

    arXiv:2612.24258v1 Announce Type: cross  Abstract: We propose a highly efficient method for sequence labelling with decoder LLMs. Inspired by System-1 decision models, it uses independent probes to decide a label for each token in parallel, directly on the KV cache. It labels text up to $63\times$ faster and trains up to $2.8\times$ faster, while matching or exceeding the accuracy of fine-tuned LLM baselines across four open-weight models and three benchmarks. Probe independence also enables early exit and training subsampling for further efficiency gains, as well as selective labelling, streaming and corrective labelling, making the method well-suited to LLM applications, including agents, where labelling must keep pace with generation at low latency and cost.
    
[^46]: AUB-Wiki：在受控歧义条件下对语言模型的不确定性分解进行基准测试

    AUB-Wiki: Benchmarking Uncertainty Decomposition in Language Models under Controlled Ambiguity

    [https://arxiv.org/abs/2612.24203](https://arxiv.org/abs/2612.24203)

    提出了AUB-Wiki基准，从Wikidata确定性生成指代歧义问题并配以完整且经验证的澄清选项，使语言模型的偶然不确定性与认知不确定性得以分离评估。

    

    arXiv:2612.24203v1 公告类型：cross 摘要：语言模型（LM）回答中的不确定性通常被分解为偶然不确定性（aleatoric uncertainty，源于问题本身的歧义）和认知不确定性（epistemic uncertainty，源于模型知识的缺失）。评估此类分解需要一个能够对这两种不确定性来源分别进行测量的基准。现有的歧义问题数据集无法做到这一点：它们至多提供关于歧义的真值标注，且缺乏针对每个澄清选项的独立知识难度度量，因此无法将方法给出的偶然不确定性与认知不确定性估计分别与独立的参照标准进行核对。我们提出了歧义与不确定性基准 Wiki（AUB-Wiki），这是一个由 Wikidata 确定性生成、全程不引入任何语言模型的指代歧义问题基准。每个问题都配有知识图谱所蕴含的完整澄清选项集合，且每个澄清选项都具有经过验证的答案以及一个与模型无关的……

    arXiv:2612.24203v1 Announce Type: cross  Abstract: Uncertainty in Language Model (LM) answers is commonly decomposed into aleatoric uncertainty, arising from ambiguity in the question, and epistemic uncertainty, arising from missing model knowledge. Evaluating such decompositions requires a benchmark on which the two sources can be measured separately. Existing ambiguous-question datasets do not allow this: at best, they provide ground truth for ambiguity, and they lack an independent measure of knowledge difficulty for each clarification, so a method's aleatoric and epistemic estimates cannot be checked against separate references. We introduce Ambiguity and Uncertainty Benchmarking Wiki (AUB-Wiki), a benchmark of referentially ambiguous questions generated deterministically from Wikidata without any language model in the loop. Each question is paired with the complete set of clarifications implied by the knowledge graph, and each clarification has a verified answer and a model-indepe
    
[^47]: 压缩税：对训练后量化如何重新分配开源语言模型安全性与公平性失效的审计

    The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in Open Language Models

    [https://arxiv.org/abs/2612.24159](https://arxiv.org/abs/2612.24159)

    该论文通过提示级配对、预注册的系统性审计发现，训练后量化（尤其是4位NF4）造成的安全与公平性退化并非均匀分布，而是不成比例地集中在特定拒绝行为和弱势群体（如AAVE方言使用者）上，因此发布时的全精度安全评估无法代表用户实际运行的量化模型。

    

    训练后量化（Post-training quantization）是在廉价部署开源语言模型时的默认途径：模型以全精度发布，下游用户则以8位或4位精度运行，以适配普通硬件。发布时的安全性与公平性评估几乎总是在全精度下报告，而后续对量化模型的评估通常只报告总体分数。我们审计了量化带来的安全性与公平性成本是均匀分布，还是集中在原本已处于劣势地位的群体以及特定的拒绝行为上。我们在BF16、INT8和NF4三种精度下评估了三个开源模型家族（Llama-3.1-8B-Instruct、Qwen2.5-7B-Instruct、Mistral-7B-Instruct-v0.3），涵盖五个评测套件：BBQ、HarmBench、XSTest、基于XSTest构建的SAE/AAVE方言对，以及RealToxicityPrompts。比较在提示层面逐一配对进行，采用自助法置信区间与Holm校正，并遵循包含四个假设的预注册研究计划。在NF4精度下，Llama损失了5.12个百分点……

    arXiv:2612.24159v1 Announce Type: cross  Abstract: Post-training quantization is the default route to deploying open language models cheaply: a model is released in full precision, and downstream users run it at 8-bit or 4-bit precision to fit commodity hardware. Release-time safety and fairness evaluations are almost always reported at full precision, and later evaluations of quantized models report aggregate scores. We audit whether the safety and fairness costs of quantization fall evenly or concentrate in already disadvantaged groups and specific refusal behaviors. We evaluate three open model families (Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3) at BF16, INT8, and NF4 on five suites: BBQ, HarmBench, XSTest, SAE/AAVE dialect pairs built from XSTest, and RealToxicityPrompts. Comparisons are paired at the prompt level, with bootstrap confidence intervals and Holm correction, under a pre-registered plan with four hypotheses. At NF4, Llama loses 5.12 percentag
    
[^48]: 逆向-验证-再前向：为训练增量式临床病历生成的小型语言模型构建最优合成数据

    Reverse-Verify-then-Forward: Building Optimal Synthetic Data for Training Small Language Models on Incremental Clinical Note Generation

    [https://arxiv.org/abs/2612.24101](https://arxiv.org/abs/2612.24101)

    该论文提出“逆向-验证-再前向”合成数据流水线，利用五个前沿大模型作为生成器与评估器系统构建临床病历生成的中间状态数据，并通过微调0.6B小模型验证了每项设计决策的最优性。

    

    训练小型语言模型进行增量式临床病历生成需要中间文档状态：即反映对话每个片段之后应当记录内容的病历草稿。这些中间状态在任何标准数据集中都不存在。我们将这一生成过程视为一个流水线工程问题。我们使用五个前沿语言模型同时充当生成器和评估器，逐一推敲每个设计决策：哪个模型写出的初始病历最佳、中间状态应从零开始正向构建还是从完整病历逆向剥离、哪个模型验证最可靠，以及如何进行质量过滤。这项工作在2,000段临床对话和四种病历模板上进行了近20,000次LLM作为评判者的评估。我们通过在所得合成数据上微调一个0.6B参数的模型来验证每项决策。一项改编自交叉质证框架的评判者可靠性分析识别出了校准程度最高的评估器。

    arXiv:2612.24101v1 Announce Type: cross  Abstract: Training a small language model for incremental clinical note generation requires intermediate document states: partial notes reflecting what should be documented after each segment of a conversation. These do not exist in any standard dataset. We treat their generation as a pipeline engineering problem. Using five frontier language models as both generators and evaluators, we work through each design decision: which model writes the best initial notes, whether intermediates should be built forward from scratch or peeled back from the complete note, which model verifies most reliably, and how to filter for quality. This required nearly 20,000 LLM-as-judge assessments across 2,000 clinical conversations and four note templates. We validate each decision by fine-tuning a 0.6B-parameter model on the resulting synthetic data. A judge reliability analysis adapted from the Cross-Examination Framework identifies the most calibrated evaluator 
    
[^49]: 标准级LLM评判提升企业评估中的人类一致性

    Criterion-Level LLM Judging Improves Human Alignment in Enterprise Evaluation

    [https://arxiv.org/abs/2612.24087](https://arxiv.org/abs/2612.24087)

    该论文比较了四种LLM评判评分机制，发现逐标准评估方式比聚合评分等方式更能与企业领域专家的人工判断保持一致，提升了企业LLM评估的可重复性和可解释性。

    

    对于企业采用大语言模型（LLM）而言，可重复且可解释的评估至关重要。我们研究了基于二元标准的“LLM作为裁判”评估方法，并比较了裁判对同一检查清单进行评分的四种机制：聚合评分、聚合计数、批量评估和逐标准评估。所有四种机制均在来自Ocado生产质量门控的匿名专有数据集（63个问答对，182条由领域专家（SME）撰写的标准）上对相同的固定答案进行运行，每种机制运行100次，并使用来自不同提供商的两个裁判模型：Gemini和Sonnet。

    arXiv:2612.24087v1 Announce Type: new  Abstract: For enterprises to adopt LLMs, repeatable and explainable evaluation is critical. We study LLM-as-a-judge evaluation with binary criteria, and compare four mechanisms by which a judge can score the same checklist: Aggregated-Score, Aggregated-Count, Batched and Per-Criterion. All four are run against the same frozen answers on an anonymized proprietary dataset from Ocado production quality gate (63 question-answer pairs, 182 Subject Matter Expert (SME)-authored criteria), with 100 runs per mechanism and two judges from different providers, Gemini and Sonnet.
    
[^50]: 潜在思想的共享词汇表：基于Jacobian-Lens方向的无训练跨模型中间表示迁移

    A Shared Vocabulary for Latent Thoughts: Training-Free Cross-Model Transfer of Intermediate Representations via Jacobian-Lens Directions

    [https://arxiv.org/abs/2612.24054](https://arxiv.org/abs/2612.24054)

    该论文提出一种无需训练的跨模型中间表示迁移方法，利用Jacobian-lens方向将源模型激活投影到固定的国家名称词典并注入另一模型的对应位置，使接收模型以23-48%的比例采用源模型传递的隐式实体来回答问题，显著优于随机基底和logit-lens方法。

    

    arXiv:2612.24054v1 公告类型：cross 摘要：一个语言模型能否为另一个模型提供中间实体，供后者用来回答一个不同的问题？我们使用Jacobian-lens（J-lens）方向，将源模型的激活表示在一个固定的国家名称字典中。随后在第二个模型的提示末尾位置替换相应系数，而无需拟合任何跨模型映射。在两个模型原本都能正确回答的合成两跳问题上，在来自四个模型系列的16个有向模型对中，接收模型在23-48%的情况下会切换为源国家的属性，而随机基底最多只能达到1.35%。当两个问题询问的是不同属性时，六个模型对中的迁移成功率为21-35%。打乱词汇对应关系会使答案重定向到被分配源系数的国家。在开发集国家上分别为每种方法单独选择层与缩放比例后，J-lens迁移在16对中的15对上超过了logit-lens迁移。

    arXiv:2612.24054v1 Announce Type: cross  Abstract: Can one language model supply an intermediate entity that another model uses to answer a different question?   We express a source activation in a fixed dictionary of country names using Jacobian-lens (J-lens) directions. We replace the corresponding coefficients at the last prompt position in a second model, without fitting a cross-model map. On synthetic two-hop questions that both models initially answer correctly, the recipient switches to the source country's attribute in 23-48% of cases across 16 directed model pairs from four families. Random bases yield at most 1.35%. When the two questions ask for different attributes, transfer succeeds in 21-35% of cases across six pairs.   Permuting the word correspondence redirects answers toward the country assigned the source's coefficient. With layer and scale selected separately for each method on development countries, J-lens transfer exceeds logit-lens transfer in 15 of 16 pairs on a 
    
[^51]: 在RLVR中预测奖励作弊需要考虑梯度几何

    Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry

    [https://arxiv.org/abs/2612.24033](https://arxiv.org/abs/2612.24033)

    该论文证明在验证器错误具有系统性时，传统的混淆矩阵统计量（如约登指数）不足以预测RLVR中的奖励作弊，并提出利用策略的梯度几何信息来改进对验证器错误影响的预测。

    

    基于可验证奖励的强化学习（RLVR）推动了大型语言模型在数学和编程领域的快速发展，因为在这些领域中验证解决方案的成本很低。为了扩展到这些领域之外，RLVR现在通常与不完美的验证器（如LLM裁判）一起使用。然而，使用不完美验证器进行训练可能会降低最终任务性能，因为模型会学会“奖励作弊”，即利用验证器的错误而不是真正完全解决任务。因此，为了避免浪费大量算力，最好能在RLVR训练之前预测验证器错误对任务性能的影响。先前的工作建议使用混淆矩阵统计量（如约登指数）。然而，我们证明当验证器错误具有系统性时，这些统计量即使对于简单的对数线性策略也是不够的。受这一局限性的启发，我们主张利用策略的梯度几何信息来改进预测，并为潜在的收益提供了初步证据。

    arXiv:2612.24033v1 Announce Type: cross  Abstract: Reinforcement Learning from Verifiable Rewards (RLVR) has driven rapid LLM progress in math and coding, where verifying solutions is cheap. To move beyond these domains, RLVR is now commonly used with imperfect verifiers such as LLM judges. Yet, training with imperfect verifiers can degrade final task performance as models learn to reward hack, i.e., to exploit verifier errors rather than fully solve the task. To prevent wasting substantial compute, it is therefore desirable to predict the impact of verifier errors on task performance before RLVR training. Prior work suggests using confusion matrix statistics like Youden's index. However, we prove that when verifier errors are systematic, these statistics are insufficient even for simple log-linear policies. Motivated by this limitation, we advocate for using information about the policy's gradient geometry to improve predictions. We provide initial evidence for the potential gains of 
    
[^52]: 随机抽检为任意提示流上的稀疏注意力提供认证

    Randomized Spot Checks Certify Sparse Attention on Any Prompt Stream

    [https://arxiv.org/abs/2612.23953](https://arxiv.org/abs/2612.23953)

    Assay 通过随机抽检少量查询行，在线地为稀疏注意力提供对任意提示流均有效的时间一致错误率上界认证，且成本仅约为稠密注意力的 0.1%，无需依赖校准集。

    

    稀疏预填充注意力的风险保证通常依赖于校准集，且仅对与该校准集可交换的提示有效。我们提出 Assay，它通过随机抽检在线地为稀疏注意力提供认证。一旦某个单元（即一个预填充块上的一个注意力头）的掩码被固定，Assay 会精确重算若干均匀采样的查询行，并记录输出误差超过容差的行所占比例。由于唯一的随机性来自这种采样，这些检查给出了已实现错误率的时间一致上界，对任意提示流和任意有界损失（包括输出误差）均有效。同样的检查可用于自适应调整每组阈值，一个守护机制确保认证错误率保持在目标之下，共享服务器上的每个租户都可以获得各自的保证。对每个包含 4,096 个查询的块检查四行的成本仅为稠密注意力的 0.1%。在 Llama-3.1-8B-Instruct 上，Assay 在平稳提示流上与离线共形校准的表现相当（82.1 vs. 82.0，RULER 基准上）。

    arXiv:2612.23953v1 Announce Type: new  Abstract: A risk guarantee for sparse prefill attention usually rests on a calibration set, and it holds only for prompts exchangeable with that set. We present Assay, which certifies sparse attention online from randomized spot checks. Once the mask of a unit, one head on one prefill chunk, is fixed, Assay recomputes a few uniformly sampled query rows exactly and records the fraction whose output error exceeds a tolerance. As the only randomness is this sampling, the checks give a time-uniform upper bound on the realized error rate, valid for any prompt stream and any bounded loss, including output error. The same checks adapt per-group thresholds, a guard keeps the certified rate below the target, and each tenant of a shared server can get its own guarantee. Checking four rows of each 4,096-query chunk costs 0.1% of dense attention. On Llama-3.1-8B-Instruct, Assay matches offline conformal calibration on a stationary stream (82.1 vs. 82.0 on RUL
    
[^53]: 邻居共享挑战者：面向中继稀疏注意力路由的组筛选与租购锚点

    Neighbors Share Challengers: Group Screening and Rent-or-Buy Anchors for Relayed Sparse Attention Routing

    [https://arxiv.org/abs/2612.23940](https://arxiv.org/abs/2612.23940)

    该论文提出Convoy方法，利用汉明距离三角不等式将相邻且共享键值头的查询块组成护航队列，仅对照一个中心草图进行一次性筛选，在数学上保证与逐块筛选完全一致的路由结果的同时大幅减少比较次数，并将锚点重算转化为接近最优调度的在线租购决策。

    

    分块级稀疏注意力可以将每个查询块的路由从上一层和上一个块中继过来，对少量候选进行精确打分，并用符号草图筛选其他块中可能仍能进入路由的挑战者。但仍存在两项成本：每个块都要将其草图与每个块进行比较，且完整路由需要在固定锚点处重新计算。我们提出了Convoy方法，它针对相邻块组成的护航队列，以及共享其键值头的查询头，仅对照一个中心草图进行一次筛选。根据汉明距离的三角不等式，未通过护航队列放大阈值的块必然无法通过任何成员的阈值，因此被接纳的挑战者（进而路由结果）与逐块筛选的结果完全一致。锚点变为一个在线的租购决策，其性能处于事后最优调度两倍的范围之内；在解码阶段，一次投机验证步骤中的位置可以组成一个护航队列。在128K tokens下使用DHSA路由的Llama-3.1-8B-Instruct上

    arXiv:2612.23940v1 Announce Type: new  Abstract: Chunk-level sparse attention can relay each query block's route from the previous layer and block, score a few candidates exactly, and screen the other chunks with sign sketches for challengers that could still enter the route. Two costs remain: every block compares its sketch with every chunk, and full routes are recomputed at fixed anchors. We present Convoy, which screens a convoy of neighboring blocks, and the query heads that share their key-value head, once against a center sketch. By the triangle inequality of the Hamming distance, a chunk that fails the convoy's enlarged threshold fails every member's, so the admitted challengers, and hence the routes, are exactly those of per-block screening. Anchors become an online rent-or-buy decision within a factor two of the best schedule in hindsight, and in decoding the positions of one speculative verification step form a convoy. On Llama-3.1-8B-Instruct with DHSA routing at 128K tokens
    
[^54]: Facet：面向长上下文注意力的跳过块查询锚定切线摘要

    Facet: Query-Anchored Tangent Summaries of Skipped Chunks for Long-Context Attention

    [https://arxiv.org/abs/2612.23927](https://arxiv.org/abs/2612.23927)

    提出 Facet 方法，通过在靠近真实查询的锚定点对被跳过块的对数配分函数做二阶切线展开，并利用凸性区间套给出逐行输出误差界，从而在长上下文混合稀疏注意力中精准决定哪些块需要精确计算。

    

    混合稀疏注意力通过摘要使被跳过的块保持可见，但由键统计量构建的摘要本质上是块的对数配分函数围绕零查询的泰勒展开，与真实查询相距甚远。我们提出 Facet，它在靠近使用该块的查询的锚定查询处展开每个块的对数配分函数。每个查询块仅需一行精确注意力计算，即可为每个块提供锚定查询的对数质量、倾斜的键与值均值，以及沿该块主查询方向的曲率，块中的每个查询均可通过二阶展开由此导出。凸性以零额外代价给出一个区间套：切平面从下方约束对数质量，曲率界从上方约束它，且区间宽度随到最近锚定查询的距离平方而收缩；二阶余项则约束了值的误差。这些区间套提供了逐行输出误差界，用于决定哪些块需要精确计算。在 Llama-3.1-8B-Instruct 上，Facet 将对数质量误……（原文摘要在此处截断）

    arXiv:2612.23927v1 Announce Type: new  Abstract: Hybrid sparse attention keeps skipped chunks visible through summaries, but summaries built from key statistics are Taylor expansions of a chunk's log-partition around the zero query, far from real queries. We present Facet, which expands each chunk's log-partition around an anchor query near the queries that use it. One exact attention row per query block gives every chunk the anchor's log-mass, tilted mean key and value, and curvature along the block's main query directions, from which every query of the block follows by a second-order expansion. Convexity yields a bracket at no extra cost: tangent planes bound the log-mass from below, a curvature bound bounds it from above, and the width shrinks with the squared distance to the nearest anchor; a second-order remainder bounds the value error. The brackets give a per-row output-error bound that decides which chunks to compute exactly. On Llama-3.1-8B-Instruct, Facet cuts the log-mass er
    
[^55]: 计算、提交、检索：循环计算如何触及混合语言模型中的注意力记忆

    Compute, Commit, Retrieve: How Recurrent Computation Reaches Attention Memory in Hybrid Language Models

    [https://arxiv.org/abs/2612.23920](https://arxiv.org/abs/2612.23920)

    该研究揭示了混合语言模型中循环计算影响输出结果的“计算—提交—检索”路径：循环块负责计算，注意力层将结果提交到KV缓存，查询从KV缓存而非最终循环状态中检索信息。

    

    混合语言模型交错使用循环层与注意力层，按顺序写入固定大小的循环状态和键值（KV）缓存。在四个混合模型的精确检索任务上，交换最终循环状态不会翻转任何答案；然而，在预填充阶段替换循环块的贡献则会翻转所有答案。查询时的状态交换只能测量最终状态所承载的信息，却遗漏了更早的循环计算已写入KV缓存的内容。这些结果支持一条“计算—提交—检索”路径：循环块负责计算，注意力层将结果提交至KV缓存，而查询则负责检索。为追踪这条路径，我们在预填充期间用反事实贡献替换循环块的贡献，重新计算（KV*， S*），并在查询前仅保留一个被修改的记忆。仅保留KV*即可在答案裕度上保留预填充偏移的70–93%，而仅保留S*则不会翻转任何答案。在精确检索中，这种由KV承载的偏移主要位于……

    arXiv:2612.23920v1 Announce Type: new  Abstract: Hybrid language models interleave recurrent and attention layers, writing a fixed-size recurrent state and a key-value (KV) cache in sequence. On exact retrieval across four hybrid models, swapping the final state flips none of the answers. However, replacing recurrent-block contributions during prefill flips all of them. A query-time swap measures only what the final state holds; it misses what earlier recurrence already wrote into the KV cache. These results support a compute-commit-retrieve pathway: Recurrent blocks compute, attention layers commit to the KV cache, and the query retrieves. We trace this pathway by replacing recurrent-block contributions during prefill with counterfactual ones, recomputing (KV*, S*), and keeping only one modified memory before the query. Keeping only KV* preserves 70-93% of the prefill shift in answer margin, whereas keeping only S* flips no answer. On exact retrieval, this KV-carried shift lies mainly
    
[^56]: 用廉价键认证，用精确键计算注意力：面向稀疏注意力的影子键质量证书

    Certify with Cheap Keys, Attend with Exact Ones: Shadow-Key Mass Certificates for Sparse Attention

    [https://arxiv.org/abs/2612.23910](https://arxiv.org/abs/2612.23910)

    Penumbra 通过为每个键建立带误差范数的 4 比特“影子键”副本，为稀疏注意力中跳过的键提供逐键得分区间，并配合语义分块树上的分支定界搜索生成可靠、确定性的按行注意力质量证书，将需精确计算的注意力比例从 72.6% 降至 31.8%，实现 2.02 倍预填充加速。

    

    稀疏注意力可以通过对查询所跳过的键的注意力质量设定上界，来认证每个查询实际保留的注意力质量；但基于多个键的摘要所给出的上界，会把每个被跳过的键都按摘要中最大的可能得分来计算，因此认证过程迫使大多数键仍需精确计算。我们提出 Penumbra，它使用“影子键”为被跳过的键设定上界：即每个键的 4 比特副本及其存储的误差范数，从而为每个被跳过的键提供一个宽度等于其量化误差的得分区间。在语义分块树上进行的分支定界搜索可以拆分某个节点、通过低精度对节点内的键打分来收紧上界，或选择一个分块进行精确注意力计算，且证书是确定性的并按行给出。我们证明了影子上界是可靠的，并且每增加一个比特都会使上界更紧，同时每一步操作都保持证书的单调性。在 Llama-3.1-8B-Instruct 上，当 τ=0.90 时，Penumbra 仅需精确计算 31.8% 的注意力，而仅使用树形上界则需要 72.6%，并将预填充速度提升了 2.02 倍。

    arXiv:2612.23910v1 Announce Type: cross  Abstract: Sparse attention can certify the attention mass each query keeps by bounding the mass of the keys it skips, but bounds from a summary of many keys count every key at the summary's largest possible score, so certifying forces the exact computation of most keys. We present Penumbra, which bounds skipped keys with shadow keys: 4-bit copies of every key with a stored error norm, giving each skipped key a score interval as wide as its quantization error. A branch-and-bound search over a tree of semantic chunks can split a node, sharpen it by scoring its keys at low precision, or select a tile for exact attention, and the certificate is deterministic and per row. We prove that shadow bounds are sound and tighten with each extra bit, and that every move keeps the certificate monotone. On Llama-3.1-8B-Instruct at $\tau=0.90$, Penumbra computes 31.8% of attention exactly, against 72.6% for tree bounds alone, and speeds up prefill 2.02$\times$, 
    
[^57]: 变基而非重新锚定：无需全量重打分的长上下文解码精确路由复用

    Rebase, Don't Re-Anchor: Exact Route Reuse for Long-Context Decoding without Full Rescoring

    [https://arxiv.org/abs/2612.23896](https://arxiv.org/abs/2612.23896)

    提出 Rebase 方法，通过三角不等式将稀疏注意力的分数界在参考查询之间“变基”而非重新锚定后全量重打分，在保证与逐分块打分完全一致的路由前提下，将长上下文解码每步需重打分的分块数从 174 降至 72（共 2,048 个）。

    

    稀疏注意力可以在多个解码步骤之间复用同一条解码路由并证明其精确性：由于分块键是冻结不变的，每个被跳过分块的分数可以由查询相对某个锚点的漂移量用一条线性界来约束。随着查询的移动，这些界会逐渐放松，而标准的补救做法是在新锚点处对每个分块重新打分。我们提出的 Rebase 从不这样做。分数界附着在少数几个参考查询上，当一个参考查询退役时，其界通过三角不等式被“变基”到更新的参考查询上，全程无需重新打分。每一步只对那些其界能在前瞻范围内触及路由阈值的分块重新打分，因此计算量会跟随分块接近进入路由的程度。所得路由与对所有分块打分得到的路由完全一致。我们证明了变基后的界依然有效，并以分块的分数差距、范数以及参考查询的总漂移量来界定一个分块被重新打分的频率。在 128K token 的 Llama-3.1-8B-Instruct 上，Rebase 每步只需对 2,048 个分块中的 72 个进行打分，而基线方法为 174 个。

    arXiv:2612.23896v1 Announce Type: new  Abstract: Sparse attention can reuse a decoding route across steps and prove it exact: chunk keys are frozen, so each omitted chunk's score is bounded by a line in the query's drift from an anchor. As the query moves, the bounds loosen, and the standard remedy rescores every chunk at a new anchor. We present Rebase, which never does. Bounds are attached to a few reference queries, and when a reference retires its bounds are rebased onto a newer one by the triangle inequality, without rescoring. Each step rescores only the chunks whose bound can reach the route's threshold within a lookahead, so the work follows how close chunks are to entering the route. Routes remain exactly those of scoring every chunk. We prove that rebased bounds stay valid and bound how often a chunk is rescored by its score gap, its norm, and the references' total drift. On Llama-3.1-8B-Instruct at 128K tokens, Rebase scores 72 of 2,048 chunks per step, against 174 for the b
    
[^58]: Tacit：学会从劣质梯度中学习，实现仅前向传播的文档内化

    Tacit: Learning to Learn from a Poor Gradient for Forward-Only Document Internalization

    [https://arxiv.org/abs/2612.23880](https://arxiv.org/abs/2612.23880)

    本文提出 Tacit，一个元训练的编译器，通过多次仅前向传播与闭式残差伪梯度，将任意长度的文档内化到固定秩适配器中，在无需反向传播和庞大激活内存的情况下保留迭代误差反馈，从而实现低部署成本的文档内化。

    

    文档内化将一份文档编译进语言模型的权重中，使模型无需保留源文本或其键值缓存，即可在之后回答与该文档相关的问题。然而，现有方法在迭代反馈与部署成本之间面临权衡：测试时反向传播所需的激活内存会随文档长度增长，而单次前向的超网络缺乏迭代误差反馈、依赖规模庞大的训练语料库，且其适配器往往随文档长度而膨胀。基于仅前向学习的最新进展，我们提出了 Tacit——一个经过元训练的编译器，它通过多次前向传播，将任意长度的文档流式写入一个固定秩的适配器中。Tacit 使用闭式残差伪梯度来更新适配器，该信号在早期层与精确梯度对齐较差；我们发现若将这一信号直接接入基于精确梯度的学习器，会降低准确率（摘要在此处截断）

    arXiv:2612.23880v1 Announce Type: cross  Abstract: Document internalization compiles a document into the weights of a language model, so that the model can answer later questions about the document without retaining the source text or its key-value cache. Existing approaches, however, face a trade-off between iterative feedback and deployment cost, since test-time backpropagation requires activation memory that grows with document length, while one-shot hypernetworks lack iterative error feedback, rely on very large training corpora, and often grow the adapter with document length. In light of recent progress in forward-only learning, we propose Tacit, a meta-trained compiler that streams documents of arbitrary length into a fixed-rank adapter over multiple forward passes. Tacit updates the adapter with a closed-form residual pseudo-gradient, which aligns poorly with the exact gradient in early layers, and we find that plugging this signal into an exact-gradient learner degrades accura
    
[^59]: 同样的答案，不同的教训：通过信号解耦防御在线策略蒸馏

    Same Answer, Different Lesson: Defending On-Policy Distillation via Signal Decoupling

    [https://arxiv.org/abs/2612.23878](https://arxiv.org/abs/2612.23878)

    该论文提出将教师模型的预测决策与暴露给学生的监督信号解耦，并通过选择性非对称监督重塑（SASR）在师生分歧较大的位置进行干预，从而在保持教师模型输出质量的同时有效防御在线策略蒸馏攻击。

    

    在线策略蒸馏（OPD）对专有大语言模型（LLM）构成了日益增长的威胁，因为学生模型可以在自身的轨迹上通过逐 token 监督高效地模仿教师模型。然而，现有的反蒸馏防御方法主要针对教师模型的输出，而对 OPD 中基于学生条件的监督关注不足。在本工作中，我们从两个部分来解决 OPD 保护问题：首先，我们将 OPD 保护形式化为一个受限的对抗优化问题，将教师模型的预测决策与暴露给学生的监督信号解耦，使得后者可以在保持前者的同时被削弱。其次，我们提出选择性非对称监督重塑（SASR）来在 OPD 评分接口上实现这一目标。SASR 包含两个关键设计：1）选择性干预，将保护集中在师生分歧较大的位置；2）非对称重塑，对监督信号进行修改。

    arXiv:2612.23878v1 Announce Type: cross  Abstract: On-policy distillation (OPD) poses a growing threat to proprietary large language models (LLMs), as a student can efficiently imitate the teacher under per-token supervision on its own trajectories. Yet existing anti-distillation defenses target teacher outputs, leaving OPD's student-conditioned supervision underexplored. In this work, we address OPD protection in two components: First, we formulate OPD protection as a constrained adversarial optimization problem that decouples the teacher's prediction decision from the supervision signal exposed to the student, allowing the latter to be weakened while preserving the former. Second, we propose Selective Asymmetric Supervision Reshaping (SASR) to realize this objective at the OPD scoring interface. SASR consists of two key designs: 1) selective intervention, which focuses protection on positions with large teacher-student disagreement, 2) asymmetric reshaping, which modifies supervision
    
[^60]: 图循环 Transformer（Graph-Looped Transformer）

    Graph-Looped Transformer

    [https://arxiv.org/abs/2612.23876](https://arxiv.org/abs/2612.23876)

    提出 Graph-Looped Transformer（GLT），将解码器块组织成带可学习残差连接的完全图并在多个循环中复用，在固定 token 预算和匹配参数量下于各规模均降低验证损失约 0.14–0.16 nats，180M 模型的损失即可低于 1.11B 的顺序堆叠基线。

    

    现有的语言模型训练体系，涵盖模型架构、训练算法和缩放定律，都以计算最优性为指导原则。然而，语言模型训练正在进入一个数据受限、算力充裕的时代。我们认为，在数据最优的情境下，计算最优的模型设计未必是最理想的设计。受先前关于改进残差连接以及引入循环（或递归深度）的工作启发，我们提出了图循环 Transformer。GLT 不再将解码器块按线性堆叠，而是将它们组织成一个完全图：每个块与包括自身在内的每个块之间都有一条可学习的残差连接。相同的块和连接在多个循环中被重复使用。在固定的 token 预算和匹配的参数上限下，GLT 在每个规模上都降低了验证损失约 0.14 到 0.16 nats，并且一个 180M 的 GLT 的损失得分低于 1.11B 的顺序堆叠基线和递归深度基线。

    arXiv:2612.23876v1 Announce Type: cross  Abstract: The existing LM training stack, spanning model architectures, training algorithms, and scaling laws, assumes compute-optimality as the north star. However, we are approaching a data-constrained, compute-abundant regime in language model training. We posit that compute-optimal model designs are not necessarily the most ideal ones in the data-optimal regime. Inspired by prior works on improving residual connections and incorporating looping (or recurrent-depth), we propose Graph-Looped Transformers. Instead of stacking decoder blocks in a line, GLT arranges them in a complete graph: every block has a learned residual connection to every block, including itself. The same blocks and connections are reused for several cycles. On a fixed token budget and a matched parameter cap, GLT lowers validation loss at every size, by about 0.14 to 0.16 nats, and a 180M GLT scores below the 1.11B sequential baseline and below the recurrent-depth baselin
    
[^61]: 常数内存模型应该保留哪些被驱逐的词元？流式注意力的“重击者”保证

    Which Evicted Tokens Should a Constant-Memory Model Keep? Heavy-Hitter Guarantees for Streaming Attention

    [https://arxiv.org/abs/2612.23871](https://arxiv.org/abs/2612.23871)

    提出 Tally 方法，把被驱逐词元视为其键所标识事实的加权到达，用带前向衰减的加权 Misra-Gries 摘要维护小型记忆，保证衰减权重超过总量 1/(M+1) 的重要事实必被 M 个槽位保留，从而以闭式形式刻画每个事实的保留时长，并支持值更新、读取刷新与可合并的跨片段记忆。

    

    一种带有注意力汇和近期窗口的流式语言模型可以在常数内存下运行，但会遗忘每一个离开窗口的词元。用一小块内存保存被驱逐的键值状态可以留住其中一部分，但常见的策略只是对相互冲突的事实取平均，并不能说明哪些事实得以幸存。我们对标题问题的回答是一个经典答案：保留“重击者”（heavy hitters，即最重要的项）。Tally 将每个被驱逐的词元视为其键所标识事实的一次加权到达，并在前向衰减下将记忆维护为一个加权 Misra-Gries 摘要。任何衰减后权重超过总量 1/(M+1) 份额的事实都保证由 M 个槽位持有，从而以闭式形式给出每个事实的保留时长。槽位保存其对应事实最新的真实键值对，因此更新会替换旧值，读取会刷新所用到的事实，而不同流片段的记忆也能以相同的保证进行合并。在使用 Llama-3.1-8B-Instruct 的 128K 词元流上（摘要原文在此处被截断）……

    arXiv:2612.23871v1 Announce Type: cross  Abstract: A streaming language model with attention sinks and a recent window runs in constant memory but forgets every token that leaves the window. A small memory of evicted key--value states can keep some of them, but the usual policies average conflicting facts and say nothing about which facts survive. Our answer to the title's question is a classical one: keep the heavy hitters. Tally treats each evicted token as a weighted arrival of the fact its key identifies and maintains the memory as a weighted Misra--Gries summary under forward decay. Every fact whose decayed weight exceeds a $1/(M+1)$ share of the total is guaranteed to be held by $M$ slots, which gives each fact's retention horizon in closed form. Slots hold the latest real key--value pair of their fact, so updates replace old values, reads refresh the facts they use, and memories of separate stream segments merge with the same guarantee. On 128K-token streams with Llama-3.1-8B-In
    
[^62]: jina-decision-v1：从语言模型从未生成的 Token 中高效做出决策

    jina-decision-v1: Efficient Decisions from a Token the Language Model Never Generates

    [https://arxiv.org/abs/2612.23866](https://arxiv.org/abs/2612.23866)

    jina-decision-v1 通过独立的答案嵌入表和 267 行评分头直接从最终提示状态对候选答案打分，无需生成任何答案 token 即可高效完成封闭式决策，在包含 14 个任务的安全基准上取得 82.3 分、领先最佳外部系统 7.9 分。

    

    软件常常需要在自身控制流中做出封闭式决策，例如将工单分配给哪个团队，或某个智能体是否被允许执行工具调用。我们提出 jina-decision-v1，它接收一个文本状态以及一个或多个封闭式问题，并对每个问题所提供的候选答案返回一个概率分布。该模型基于 Gemma 4 26B-A4B 改造而成，这是一个总参数量为 25.2B、每个 token 仅激活 3.8B 参数的混合专家（MoE）模型。答案标记来自一张独立的嵌入表，并由一个 267 行的评分头直接从最终提示状态对其进行打分，因此无需生成任何答案文本。我们在同一个混合了通用决策与安全决策的数据集上训练了三个采用嵌套参数目标的低秩微调模型，并对它们取平均。我们还从 30 个开放许可的源仓库中构建了一个包含 14 个任务的安全基准，涵盖智能体护栏、策略与拒答，以及安全推理与分诊等方向。jina-decision-v1 在该基准上取得 82.3 分，比最佳外部系统高出 7.9 分，并在 p……（摘要在此处截断）上取得 69.81 分。

    arXiv:2612.23866v1 Announce Type: cross  Abstract: Software often needs a closed decision inside its control flow, such as which team receives a ticket or whether an agent may run a tool call. We present jina-decision-v1, which takes a text state and one or more closed questions and returns a distribution over the answers each question offers. It adapts Gemma 4 26B-A4B, a mixture-of-experts model with 25.2B parameters and 3.8B active per token. Answer markers come from a separate embedding table, and a 267-row head scores them from the final prompt state, so no answer is generated. We train three low-rank fine-tunes with nested parameter targets on one mixture of general and security decisions and average them. We also assemble a security benchmark of 14 tasks over agent guardrails, policy and refusal, and security reasoning and triage, from 30 open-licence source repositories. jina-decision-v1 scores 82.3 on this benchmark, 7.9 points above the best external system, and 69.81 on the p
    
[^63]: Warnan：通过持续预训练与指令微调实现大规模尼泊尔语适配

    Warnan: Large-Scale Nepali Language Adaptation through Continual Pretraining and Instruction Tuning

    [https://arxiv.org/abs/2612.23864](https://arxiv.org/abs/2612.23864)

    该论文构建了121.4亿词元的尼泊尔语语料库，通过基于LoRA的大规模参数高效持续预训练与12万样本的指令微调，推出Warnan系列尼泊尔语适配大模型（12B与31B），在显著降低尼泊尔语每字节比特数（约31%）的同时提升了Global-MMLU和NeCCo等基准的准确率。

    

    尽管大语言模型（LLM）具备多语言能力，但在尼泊尔语等低资源语言上仍然表现不佳，而尼泊尔语的使用者超过3000万人。在这项工作中，我们研究了大-scale参数高效持续预训练（CPT）对低资源语言适配的有效性。我们推出了Warnan，一个尼泊尔语适配的LLM系列，包括Warnan-Lite（12B）和Warnan-Large（31B）。我们构建了一个包含121.4亿尼泊尔语词元的去重语料库，并在对比分词器分析后选择Gemma 4作为基础模型系列。我们执行基于LoRA的持续预训练，随后在涵盖问答、摘要和英语到尼泊尔语翻译的12万个样本上进行有监督指令微调。在两种模型规模下，CPT将留出集上尼泊尔语的每字节比特数降低了约31%，使尼泊尔语Global-MMLU准确率提高了2.3个百分点，NeCCo准确率提高了2.5-3.5个百分点，同时降低……（原文摘要在此处截断）

    arXiv:2612.23864v1 Announce Type: new  Abstract: Despite their multilingual capabilities, large language models (LLMs) continue to underperform on low-resource languages such as Nepali, which is spoken by over 30 million people. In this work, we investigate the effectiveness of large-scale parameter-efficient continual pretraining (CPT) for low-resource language adaptation. We introduce Warnan, a family of Nepali-adapted LLMs comprising Warnan-Lite (12B) and Warnan-Large (31B). We construct a deduplicated corpus of 12.14B Nepali tokens and select Gemma 4 as our base model family following a comparative tokenizer analysis. We perform LoRA-based CPT followed by supervised instruction tuning on 120K samples spanning question answering, summarization, and English-to-Nepali translation. At both model scales, CPT reduces held-out Nepali bits-per-byte by approximately 31%, improves Nepali Global-MMLU accuracy by 2.3 percentage points and NeCCo accuracy by 2.5-3.5 percentage points, while redu
    
[^64]: 固定惩罚探针下向量长度会改变MTEB分类任务的排名

    Vector length shifts MTEB classification rankings under a fixed-penalty probe

    [https://arxiv.org/abs/2612.23818](https://arxiv.org/abs/2612.23818)

    该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。

    

    用于文档路由和筛选的文本嵌入模型通常通过大规模文本嵌入基准（MTEB）来选择。其分类任务通过在每个类别的少量冻结向量上训练带有固定 $\ell_2$ 惩罚的逻辑回归探针来为模型打分，而将向量缩放 $c$ 倍等价于将该惩罚除以 $c^2$。对所有包含分类分数的254个英语模型进行审计后发现，58个模型根据其配置返回未归一化的向量，另有7个模型可能也是如此。通过基准自身的流程对其中37个模型重新评分，将每个向量归一化为单位长度（83%的官方任务分数在半分以内复现）。在单位长度下，所有37个模型在Banking77上的准确率均下降，而35个模型在TweetSentimentExtraction上的准确率上升。在七任务分类排名中，Kendall's $\tau_b$ 为0.955，共有715个模型对交换了排名顺序。37个模型中有30个排名下降，最多下降58位。

    arXiv:2612.23818v1 Announce Type: new  Abstract: Text-embedding models for routing and filtering documents are often chosen with the Massive Text Embedding Benchmark (MTEB). Its classification tasks score a model by training a logistic-regression probe with a fixed $\ell_2$ penalty on a few frozen vectors per class, and rescaling the vectors by $c$ is equivalent to dividing that penalty by $c^2$. An audit of the 254 English models with all classification scores finds 58 that return unnormalised vectors by their configuration and 7 more that probably do. Thirty-seven of them were re-scored through the benchmark's own pipeline with each vector normalised to unit length (83% of official task scores reproduce within half a point). At unit length, Banking77 accuracy falls for all 37 models and TweetSentimentExtraction accuracy rises for 35. In the seven-task classification ranking, Kendall's $\tau_b$ is 0.955 and 715 model pairs swap order. Thirty of the 37 models fall, by up to 58 places, 
    
[^65]: AdaELF：通过收敛感知的提前停止与 x̂₀-解码实现高效嵌入语言流的自适应采样

    AdaELF: Adaptive Sampling for Efficient Embedded Language Flows via Convergence-Aware Early Stopping and $\hat{x}_0$-Decoding

    [https://arxiv.org/abs/2612.23806](https://arxiv.org/abs/2612.23806)

    AdaELF提出了一种无需训练的自适应采样方法，利用干净嵌入估计在采样轨迹早期即收敛的特性，通过收敛感知的提前停止与x̂₀解码，大幅减少嵌入式语言流的去噪步骤开销，同时保持甚至提升生成质量。

    

    嵌入语言流（ELF）在基于扩散的文本生成器中实现了最先进的生成质量，但每个样本需要32-64次迭代去噪步骤，相比单次前向传播模型有32-64倍的开销，严重限制了其在延迟敏感应用中的部署。现有的扩散加速方法无法直接应用于ELF：离散扩散的提前停止依赖于逐标记置信度，而这在连续嵌入空间中并不存在；图像扩散调度器则基于与文本质量不对应的像素空间指标进行操作。在这项工作中，我们观察到在ELF的x-预测参数化下，干净嵌入估计 x̂₀^(t) 在采样轨迹完成之前就已充分收敛，并且基于这一早期估计进行解码所得到的质量与轨迹终点相当甚至更优。利用这一特性，我们提出了AdaELF，这是一种无需训练的自适应采样方法，它通过监控嵌入漂移来……

    arXiv:2612.23806v1 Announce Type: cross  Abstract: Embedded Language Flows (ELF) achieve state-of-the-art quality among diffusion-based text generators, yet require 32-64 iterative denoising steps per sample, a 32-64$\times$ overhead over single-pass models that severely limits deployment in latency-sensitive applications. Existing diffusion acceleration methods cannot be applied to ELF: discrete-diffusion early stopping relies on per-token confidence that is absent in continuous embedding space, while image-diffusion schedulers operate on pixel-space metrics that do not correspond to text quality. In this work, we observe that under ELF's x-prediction parameterization, the clean embedding estimate $\hat{x}_0^{(t)}$ converges well before the sampling trajectory completes, and that decoding from this early estimate yields equal or superior quality to the trajectory endpoint. Exploiting this property, we propose AdaELF, a training-free adaptive sampling method that monitors embedding dri
    
[^66]: 情境技能库（ICSL）：一种从原始经验中免训练学习技能的框架研究

    In-Context Skill Libraries (ICSL): A Framework Study for Training-Free Skill Learning from Raw Experiences

    [https://arxiv.org/abs/2612.23799](https://arxiv.org/abs/2612.23799)

    ICSL是一个免训练框架，能够从智能体的原始成功与失败轨迹中自动提取文字形式的技能库供智能体在提示中查阅使用，无需更新任何模型权重。

    

    一个编写良好的智能体技能是一条自包含的指令，指明了在特定环境状态下理想的动作应该是什么。我们提出了ICSL（情境技能库），这是一个从智能体的原始运行轨迹中提取技能库的框架，全程无需更新任何模型权重。每个技能以文字形式编写，供行动者在其提示中查阅：它描述一种情境，给出针对该情境的动作，并附带关于该动作效用的经验教训。ICSL从智能体自身的成功与失败尝试中构建这些技能，从而大幅减少了人工编写和修改技能所需的巨大工作量。我们研究了两种技能提取器，即HT-ICSL（分层轨迹ICSL）和RLM-ICSL（递归语言模型ICSL）。HT-ICSL对轨迹步骤进行标注，从每个回合中提炼技能，并将其聚合为技能列表；而RLM-ICSL则将原始运行轨迹放入Python REPL环境中，让模型自行选择要检查的内容以及如何处理这些轨迹。

    arXiv:2612.23799v1 Announce Type: new  Abstract: A well-written agent skill is a self-contained instruction indicating what the ideal action(s) should be given a particular environment state. We propose ICSL (In-Context Skill Libraries), a framework for extracting skill libraries from raw agent rollouts without updating any model weights. Each skill is written in prose for the actor to consult in its prompt: it names a situation, gives an action for it, and carries a lesson about how useful that action is. ICSL constructs these skills from the agent's own successful and failed attempts, reducing the considerable human effort of writing and revising them by hand. We study two skill extractors, namely HT-ICSL (Hierarchical Trajectory ICSL) and RLM-ICSL (Recursive Language Model ICSL). HT-ICSL annotates steps, distills skills from each episode, and aggregates them into a list, whereas RLM-ICSL places the raw rollouts in a Python REPL and lets the model choose what to inspect and how to ma
    
[^67]: SAFER：面向反馈条件自蒸馏的饱和感知监督分配

    SAFER: Saturation-Aware Supervision Allocation for Feedback-Conditioned Self-Distillation

    [https://arxiv.org/abs/2612.23791](https://arxiv.org/abs/2612.23791)

    论文发现稠密自蒸馏的均匀词元监督会随训练饱和于教师仅确认策略已有选择的无效位置，提出饱和感知的监督分配方法 SAFER，将监督预算重新导向教师否决策略、能带来更大结果增益的高价值位置。

    

    自蒸馏策略优化通过在反馈条件化的自教师（feedback-conditioned self-teacher）下对策略自身的 rollout 进行重新评分，将稀疏的验证器结果转化为稠密的词元级监督。其稠密损失采用词元均值形式，为每个被监督的位置赋予相同的系数。我们证明该方法在训练过程中会发生退化，原因是稠密自蒸馏会使其自身的监督趋于饱和：随着策略不断收敛变“尖锐”并解决更多的 rollout 组，监督预算逐渐漂移到那些教师已坍缩到策略本已选中的词元上的位置。这些位置在被监督支持集中占据主导地位，然而强制延续探测（forced-continuation probe）表明，在这些位置上跟随教师对经验证的任务结果几乎不带来任何改变。至关重要的是，这种延续增益的缺失并非仅由确定性决定：在同样坍缩的教师否决策略的少数位置上，相同的干预却能带来显著更大的结果增益。基于这一（截断处缺失后续内容）

    arXiv:2612.23791v1 Announce Type: new  Abstract: Self-distillation policy optimization turns a sparse verifier outcome into dense token-level supervision by re-scoring a policy's own rollout under a feedback-conditioned self-teacher. Its dense loss is a token-mean, assigning every supervised position the same coefficient. We show it degrades over training because dense self-distillation saturates its own supervision: as the policy sharpens and solves more rollout groups, the budget drifts onto positions where the teacher has collapsed onto the token the policy already chose. These positions dominate the supervised support, yet a forced-continuation probe shows that following the teacher there yields negligible change in verified task outcomes. Crucially, this lack of continuation gain is not a property of certainty alone: in the small fraction where an equally collapsed teacher overrules the policy, the same intervention produces substantially larger outcome gains. Motivated by this co
    
[^68]: SMF-Bench：测量并弥合大语言模型在钣金成形领域的知识差距

    SMF-Bench: Measuring and Closing the Knowledge Gaps of Large Language Models in Sheet Metal Forming

    [https://arxiv.org/abs/2612.23759](https://arxiv.org/abs/2612.23759)

    该论文提出首个钣金成形领域大语言模型知识基准SMF-Bench，通过2,839个可溯源问题评估发现LLM虽然擅长记忆事实但在机理解释与工艺判断上不可靠，而提供相关文档可显著提升可靠性并使开放权重模型接近专有模型水平。

    

    大语言模型（LLM）越来越多地被要求提供制造工艺规划所需的领域知识，然而它们究竟掌握了多少这类知识，以及能否可靠地运用这些知识，此前尚未得到测量。我们针对钣金成形领域研究了这一问题——在该领域，错误的坯料尺寸、拉延次数或模具圆角半径会导致零件撕裂和模具损坏。我们推出了SMF-Bench，这是首个面向钣金成形领域的大语言模型知识基准，包含2,839个问题，且每个问题均可溯源至其来源文档的具体页面，并利用该基准评估了十个专有及开放权重的大语言模型。结果显示，模型对事实的记忆能力较好，但在解释机理或判断工艺选择时可靠性明显下降。当问题附带相关文档时，模型的可靠性显著提升，这也使得本地运行的开放权重模型能够接近专有模型的水平。基准测试分数可以预测模型在工艺规划任务上的表现，并且这一模式（原文摘要在此处截断）

    arXiv:2612.23759v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly asked for the domain knowledge that manufacturing process planning requires, yet how much of this knowledge they hold, and how reliably they apply it, has not been measured. We address this question for sheet metal forming, where a wrong blank size, number of draws or die radius leads to torn parts and damaged tools. We introduce SMF-Bench, the first LLM knowledge benchmark for sheet metal forming, with 2,839 questions that are each traced to a page of their source, and use it to assess ten proprietary and open-weight LLMs. The models recall facts well but are much less reliable when they explain a mechanism or judge a process choice. Their reliability improves substantially when the relevant documents are supplied with the question, which also allows locally run open-weight models to approach proprietary ones. Benchmark scores predict performance on process-planning tasks, and the pattern 
    
[^69]: TraceGym：面向终端智能体训练的失败驱动环境合成

    TraceGym: Failure-Driven Environment Synthesis for Training Terminal Agents

    [https://arxiv.org/abs/2612.23755](https://arxiv.org/abs/2612.23755)

    TraceGym 提出了一个完全自动化的流水线，通过失败诊断将智能体在终端环境中的错误提炼为可复用的失败契约，并据此合成可执行的训练环境，让智能体重返犯错的情境学习正确决策。

    

    大语言模型智能体越来越多地被用于解决终端环境中的任务，但它们仍然频繁犯错。这些失败是宝贵的学习信号，因为同类错误——例如不检查输出就宣布任务成功——会在彼此不相关的任务中反复出现。先前的工作要么在推理时将这类失败用作反馈，要么在修正后的轨迹上进行微调，或者围绕失败的能力合成新任务。然而，这些方法都没有让智能体重返其犯错的情境并学会在该情境中正确行动。我们提出 TraceGym，一个完全自动化的流水线，它将智能体的失败转化为可执行的训练环境，每个环境都让智能体回到其曾做出错误决策的情境中，从而学习正确的做法。该流水线包含三个阶段：失败诊断将智能体的错误提炼为“失败契约”（failure contracts），即可复用的规格说明，刻画了一个错误决策及其正确的替代方案……（摘要在此处截断）

    arXiv:2612.23755v1 Announce Type: new  Abstract: LLM agents are increasingly used to solve tasks in terminal environments, yet they still make frequent mistakes. These failures are a valuable learning signal, because the same kinds of errors, such as declaring success without checking the output, recur across otherwise unrelated tasks. Prior work uses such failures as feedback at inference time, fine-tunes on corrected trajectories, or synthesizes new tasks around the capability that failed. However, none of them makes the agent revisit the situation in which it erred and learn to act correctly there. We introduce TraceGym, a fully automated pipeline that turns an agent's failures into executable training environments, each placing the agent back in a situation where it made a wrong decision so that it can learn the right one. It has three stages. Failure diagnosis distills the agent's errors into failure contracts, reusable specifications of a wrong decision and its correct alternativ
    
[^70]: RealTimeTurn：一种通过因果话轮感知与动作选择实现多人对话话轮转换的可检视实时系统

    RealTimeTurn: An Inspectable Real-Time System for Multiparty Turn-Taking via Causal Floor Awareness and Action Selection

    [https://arxiv.org/abs/2612.23750](https://arxiv.org/abs/2612.23750)

    该论文提出了RealTimeTurn——一个可检视的实时系统，通过因果多人话轮感知与动作选择机制，让语音智能体在多人对话中每100毫秒判断应等待、附和还是发言，其支持对齐策略显著优于梯度提升策略并有效减少抢话。

    

    在多人对话中，语音智能体必须根据音频上下文判断是保持沉默、对说话者表示附和，还是接管话轮。以往的研究主要集中在双人对话中的话轮转换预测；然而，仅凭准确的语音预测并不足以决定智能体应采取的恰当动作。我们提出了RealTimeTurn，一个用于因果多人话轮感知与动作选择的可检视实时系统。系统每100毫秒运行一次，未来活动预测器可预估参与者最多未来2秒的语音活动（在AMI英语数据集上AUPRC为0.823，在AliMeeting普通话数据集上AUPRC为0.855），同时动作策略为处于沉默状态的参与者选择等待（WAIT）、附和或发言（SPEAK）动作。在44场保留测试会议中，在经过合理性过滤的评估条件下，支持对齐策略（SA Policy）相较梯度提升策略（GB Policy）提升了宏F1分数（0.369对比0.329；配对差异0.040，95%置信区间[0.018, 0.061]），并减少了抢话情况。

    arXiv:2612.23750v1 Announce Type: new  Abstract: In multiparty conversations, a voice agent must determine whether to remain silent, acknowledge a speaker, or take the floor based on the audio context. Previous research has primarily focused on turn-taking predictions in two-party dialogues; however, accurate speech forecasts alone do not dictate appropriate agent actions. We introduce RealTimeTurn, an inspectable real-time system for causal multiparty floor awareness and action selection. Every 100 ms, a future-activity predictor estimates participants' speech activity up to 2 s ahead (AUPRC: 0.823 on AMI English and 0.855 on AliMeeting Mandarin), while an action policy selects WAIT, BACKCHANNEL (BC), or SPEAK for silent participants. Across 44 held-out meetings, a support-aligned policy (SA Policy) improves macro-F1 over a gradient-boosted policy (GB Policy) under plausibility-filtered evaluation (0.369 vs. 0.329; paired difference 0.040, 95% CI [0.018, 0.061]), reducing cut-ins and 
    
[^71]: AI审稿人会要求更多吗？同行评审中的实验要求与审稿人跟进

    Do AI Reviewers Ask for More? Experiment Requests and Reviewer Follow-Up in Peer Review

    [https://arxiv.org/abs/2612.23720](https://arxiv.org/abs/2612.23720)

    该研究首次通过配对分析ICLR 2024至2026年同一论文的AI与人类审稿意见，量化发现AI生成的审稿意见每条比人类审稿多要求1.12个新实验，且即使施加长度限制，LLM自主评审时仍会提出更多实验要求。

    

    大语言模型（LLM）生成的审稿意见日益普遍：据检测器标注，国际学习表征会议（ICLR）2026年约有五分之一的审稿意见被判定为完全由AI生成。实验要求是审稿意见对作者而言代价最高的要求，然而很少有研究同时测量AI生成的审稿意见要求多少实验，以及作者执行这些实验后审稿人如何回应。本文将ICLR 2024至2026年同一篇论文的AI生成审稿意见与人类撰写的审稿意见进行配对。研究使用LLM提取每条实验要求并标注作者的回应，并由人类标注者对样本进行验证。在2026年的3,000对审稿意见中，AI生成的审稿意见比人类撰写的审稿意见平均每条多提出1.12个新实验要求。在经过AI编辑的审稿意见中，只有重度编辑的才表现出显著差异。四个LLM在独立评审其中部分论文时也提出了更多实验要求，即使在施加长度限制的情况下也是如此。2026年，作者执行了更多……（摘要原文在此处截断）

    arXiv:2612.23720v1 Announce Type: new  Abstract: Reviews generated by large language models (LLMs) are increasingly common: a detector labels about one fifth of reviews at the International Conference on Learning Representations (ICLR) 2026 as fully AI-generated. Experiment requests are a review's costliest demand on authors, yet few studies have measured both how many experiments AI-generated reviews request and how reviewers respond once authors run them. We pair AI-generated and human-written reviews of the same paper from ICLR 2024 to 2026. An LLM extracts each experiment request and labels the authors' response; human annotators validate samples. Across 3,000 review pairs from 2026, AI-generated reviews made 1.12 more new-experiment requests per review than human-written reviews. Among AI-edited reviews, only heavily edited ones differed significantly. Four LLMs reviewing some of these papers on their own also made more requests, even under a length limit. In 2026, authors ran mor
    
[^72]: FormalEcon：一个用于经济理论形式化验证与问题求解的多智能体系统

    FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory

    [https://arxiv.org/abs/2612.23709](https://arxiv.org/abs/2612.23709)

    FormalEcon 是一个基于 Lean 证明助手的多智能体 AI 系统，通过严格角色分工的专业化智能体协作，实现已发表经济理论的形式化验证以及无标准答案的开放性理论问题求解。

    

    我们提出了 FormalEcon，一个围绕 Lean 证明助手构建的多智能体 AI 系统，用于验证已发表的经济理论，并在没有标准答案的情况下求解开放性理论问题。与针对具有规范定义的固定命题数学而设计的 Lean 证明器不同，经济理论依赖于塑造底层模型的文字惯例，会在不同论文间调整定义，并经常提出开放性问题。在严格的角色分离原则指导下，FormalEcon 将命题撰写、证明以及独立的基于 Lean 的审计分配给专门化的大型语言模型智能体。具体而言，该系统记录每个形式化假设与源文本的对应关系，在复用前检查定义兼容性，将被反驳的命题与经 Lean 验证的反例及已证明的配套命题相配对，并按问题类型对开放性问题进行分派。在研究生微观经济学教材和四项研究（摘要在此处截断）

    arXiv:2612.23709v1 Announce Type: new  Abstract: We propose $\mathtt{FormalEcon}$, a multi-agent AI system built around the Lean proof assistant for verifying published economic theory and solving open-ended theoretical problems without answer keys. Unlike Lean provers designed for fixed-statement mathematics with canonical definitions, economic theory relies on prose conventions that shape the underlying model, adapts definitions across papers, and routinely poses open-ended questions. Guided by a strict separation of roles, $\mathtt{FormalEcon}$ divides statement writing, proving, and independent Lean-backed auditing across specialized large language model agents. Specifically, it records how each formal assumption relates to the source text, checks definition compatibility before reuse, pairs refuted claims with Lean-verified counterexamples and proved companion statements, and routes open-ended questions by question type. Across a graduate microeconomics textbook and four research 
    
[^73]: 为草稿模型提供更丰富的目标特征：面向推测解码的稀疏特征融合与槽位混合

    Feeding Draft Models Richer Target Features: Sparse Feature Fusion and Slot Mixing for Speculative Decoding

    [https://arxiv.org/abs/2612.23699](https://arxiv.org/abs/2612.23699)

    提出即插即用架构DFusion，通过稀疏特征融合（SSM）与槽位混合（SlotMix）为推测解码中的草稿模型一次性注入更丰富的目标特征，从而在保持目标模型输出分布的前提下加速大语言模型推理。

    

    块并行推测解码通过在单次前向传播中草拟多个token并并行验证来加速大语言模型推理，同时保持目标模型的输出分布。尽管消除顺序草拟带来了计算优势，但这种单次设计产生了两个结构性挑战：草稿模型必须在一次前向传播中收集丰富的目标上下文而不引入过多的捕获和聚合开销，并且需要在没有迭代反馈的情况下区分所有掩码槽位。为此，我们提出了DFusion，一种即插即用的架构，通过联合设计训练与服务来解决这两个瓶颈。SSM（稀疏性驱动的源混合）丰富了目标特征的条件化并学习稀疏的源混合，这些混合直接在目标前向传播中累积，以降低服务开销。SlotMix则在残差边界引入带符号的逐通道槽位算子，实现对槽位的高效区分。

    arXiv:2612.23699v1 Announce Type: cross  Abstract: Block-parallel speculative decoding accelerates large language model inference by drafting multiple tokens in one forward pass and verifying them in parallel, while preserving the target model's output distribution. Despite the computational benefits of eliminating sequential drafting, the resulting one-pass design creates two structural challenges: the drafter must gather rich target context at once without excessive capture and aggregation overhead, and differentiate all mask slots without iterative feedback. In response, we present DFusion, a plug-and-play architecture that co-designs training and serving to address both bottlenecks. SSM (Sparsity-driven Source Mixing) enriches target-feature conditioning and learns sparse source mixtures, which are accumulated directly in the target forward pass to reduce serving overhead. SlotMix introduces signed per-channel slot operators at residual boundaries, enabling efficient differentiatio
    
[^74]: 排行榜中遗失了什么？基于偏好的LLM排行榜的用例特定评价标准

    What's Lost in Leaderboards? Use-Case-Specific Criteria for Preference-Based LLM Leaderboards

    [https://arxiv.org/abs/2612.23694](https://arxiv.org/abs/2612.23694)

    本研究通过访谈与问卷调查相结合的混合方法，揭示了基于偏好的LLM排行榜中用户偏好判断背后的评价标准，发现大多数标准是特定用例独有的，而这些标准恰恰是现有通用排行榜所遗漏的。

    

    基于人类偏好的排行榜已成为评估生成式AI（GenAI）模型的核心方法。然而，这些排行榜仅记录用户更偏好哪种回复，却掩盖了背后的原因，从而限制了排名的可解释性、有用性和有效性。在本文中，我们研究了在类似排行榜的设置中，三种常见大语言模型（LLM）用例下二元偏好判断背后的评价标准：搜索特定信息、编辑给定文本以及对个人人际关系进行反思。通过结合24次出声思考访谈和448名LLM用户问卷调查的探索性混合方法设计，我们为每个用例推导并验证了全面的评价标准。我们发现大多数评价标准是特定用例独有的，而非在各用例间共享。通过对比分析，我们发现用户提出的独特评价标准既未被先前的研究所涵盖……（原文截断）

    arXiv:2612.23694v1 Announce Type: new  Abstract: Human preference-based leaderboards have become a central approach for evaluating generative AI (GenAI) models. However, these leaderboards record only which response users prefer while obscuring the reasons why, limiting the interpretability, usefulness, and validity of rankings. In this paper, we investigate the criteria underlying binary preference judgments in leaderboard-like settings across three common large language model (LLM) use cases: searching for specific information, editing provided text, and reflecting on personal relationships. Using an exploratory mixed-methods design combining 24 think-aloud interviews and a survey of 448 LLM users, we derive and validate comprehensive evaluation criteria for each use case. We find that most criteria are unique to specific use cases, rather than shared across use cases. Through a comparative analysis, we find that users surface unique criteria which are neither captured in previous pa
    
[^75]: 忠实却错误：罗马化的码混合查询破坏检索效果，而忠实度指标几乎不为所动

    Faithful but Wrong: Romanized Code-Mixed Queries Break Retrieval While Faithfulness Metrics Barely Move

    [https://arxiv.org/abs/2612.23682](https://arxiv.org/abs/2612.23682)

    该研究在泰米尔语、泰卢固语和印地语上发现，罗马化的码混合查询对检索的损害甚至超过换用另一种语言提问，导致答案正确率下降21.6个百分点，但现有忠实度监控指标对此失效几乎不敏感。

    

    数亿人用拉丁字母输入自己的母语，并夹杂着英语。我们研究了这对检索增强生成（RAG）的影响，发现了一种标准监控体系中的“忠实度”部分在其所检查的答案上几乎察觉不到的失效现象。在泰米尔语、泰卢固语和印地语共421个查询的测试平台上（其罗马化形式完全经过人工验证），将查询罗马化所付出的代价甚至超过了用另一种语言提问：相对于测试中最强的检索器，英语查询比罗马化查询高出 +0.1426 nDCG@10（p = 4.4×10^-17），且该模式在全部9个语言×编码器组合中均成立。这种损害会传导至答案端——正确率下降21.6个百分点——但生产系统所监控的指标却几乎没有变化：词汇接地度完全不变（-1.0个百分点，p = 8.2×10^-1）；在两个蕴含模型下，忠实度分别仅下降4.2和6.6个百分点，其敏感度比正确率低5.2倍和3.3倍。

    arXiv:2612.23682v1 Announce Type: new  Abstract: Hundreds of millions of people type their own languages in Latin script, mixing in English as they go. We ask what this does to retrieval-augmented generation, and find a failure that the faithfulness half of the standard monitoring stack barely registers on the answers it checks. On a 421-query testbed in Tamil, Telugu and Hindi whose romanized forms are fully human-validated, romanizing a query costs more than asking it in a different language altogether: against the strongest retriever tested, English queries beat romanized ones by +0.1426 nDCG@10 ($p = 4.4\times 10^{-17}$), and the pattern holds in all 9 language-by-encoder cells. The damage reaches the answer -- correctness falls 21.6 pp -- but the metrics a production system watches barely move. Lexical groundedness does not change at all (-1.0 pp, $p = 8.2\times 10^{-1}$); under two entailment models faithfulness falls 4.2 and 6.6 pp, making it 5.2x and 3.3x less sensitive than co
    
[^76]: 语境如何塑造人类与模型的语言判断

    How Context Shapes Linguistic Judgment by Humans and Models

    [https://arxiv.org/abs/2612.23666](https://arxiv.org/abs/2612.23666)

    本研究通过操纵语境的模态与相关性发现，语境会整体提升人类的句子相关性判断，其中文本语境的影响强于视觉语境，且专有语言模型与人类的语境整合行为高度相似，而开源模型则不然。

    

    我们通过操纵两个条件（模态×相关性）来考察语境对句子相关性判断的影响。我们发现，语境总体上提高了人类的句子相关性判断。文本语境比视觉语境更能提升相关性判断，这支持了文献中所描述的工作记忆多通道模型。相关语境会提高各类句子对的相关性判断，而无关语境只会提高相关句子对的判断，这支持了先前研究中发现的语篇连贯效应。我们还发现，专有模型在整合先前语境时的表现与人类非常相似，而开源模型则不然，无关的文本语境是它们最容易产生混淆的情形。

    arXiv:2612.23666v1 Announce Type: new  Abstract: We examine the influence of context on sentence relatedness judgment by manipulating two conditions (modality X relevance). We find that context raises sentence relatedness judgment by humans overall. Textual contexts raise relatedness judgments more than visual contexts, supporting a multi-channel model of working memory, described in the literature. Relevant contexts raise relatedness judgments for all sorts of sentence pairs, while irrelevant contexts only raise them for related pairs, supporting a discourse coherence effect, as identified in prior work. We find that proprietary models behave quite similarly to humans when integrating previous contexts, while open-source models do not, with irrelevant textual contexts being the strongest confusion case for them.
    
[^77]: InDIM：面向印度语言的紧凑编码器

    InDIM: Compact Encoders for Indian Languages

    [https://arxiv.org/abs/2612.23664](https://arxiv.org/abs/2612.23664)

    该论文提出面向 12 种印度语言和英语的 32M 参数紧凑编码器 InDIM-small，通过专为原生、罗马化和代码混合文本设计的分词器与因式分解嵌入来降低大词表成本，并发现且零成本解决了继续训练中增长并破坏 fp16/int8 推理的激活异常值问题。

    

    印度语言文本以原生文字、拉丁字母罗马化拼写以及与英语混合的形式出现，然而大多数印度语言编码器主要在原生文字文本上进行训练，并将大部分参数消耗在大词表上。我们提出了 InDIM-small，一个面向 12 种印度语言和英语的 3200 万参数编码器。它将一个专为原生、罗马化和代码混合文本构建的 128K 片段 Unigram 分词器，与一个因式分解的 128 维嵌入相结合，从而让大词表的开销保持在较低水平。我们从 mmBERT-small 初始化并在印度语言文本上继续训练。在此过程中，我们发现一个从初始模型继承的激活异常值会在继续训练期间不断增长，直到溢出 fp16 并损害 int8 推理；通过在学习率衰减阶段使用权重衰减、残差上限以及对 MLP 输入的惩罚项，可以在不损失损失函数性能的情况下消除该问题。在统一协议下对 15 个基准进行微调后，InDIM-small 从不明显逊于其 14……（原文摘要在此处截断）

    arXiv:2612.23664v1 Announce Type: new  Abstract: Indian-language text arrives in native scripts, in Latin-script romanization and mixed with English, yet most Indic encoders are trained mainly on native-script text and spend most of their parameters on large vocabularies. We present InDIM-small, a 32M-parameter encoder for 12 Indian languages and English. It pairs a 128K-piece Unigram tokenizer, built for native, romanized and code-mixed text, with a factorized 128-dimensional embedding that keeps the large vocabulary cheap. We initialise it from mmBERT-small and continue training on Indian-language text. Along the way we find that an activation outlier inherited from the initial model grows during continued training until it overflows fp16 and damages int8 inference; weight decay, a residual cap and a penalty on MLP inputs during the learning-rate decay remove the problem at no cost in loss. Fine-tuned on 15 benchmarks under one protocol, InDIM-small is never clearly worse than its 14
    
[^78]: 押注真相：通过博弈论激励与批量对比塑造大语言模型的元认知置信度

    Betting on Truth: Shaping LLM Metacognitive Confidence through Game-Theoretic Incentives and Batch Contrast

    [https://arxiv.org/abs/2612.23649](https://arxiv.org/abs/2612.23649)

    该论文将LLM置信度引导形式化为博弈论机制设计问题，提出无需训练的正确性增强Brier收益协议和批量对比引导机制，使模型能够针对每个答案忠实地报告真实概率。

    

    大语言模型（LLM）可能拥有与答案正确性相关的内部信号，但这些信号不一定能通过口头表达的置信度被忠实地传达出来。因此我们认为，LLM 的元认知不仅应被视为模型的一种内在能力，更应被视为一种由外部规则、激励机制和交互环境所塑造的引导性行为。基于这一视角，我们将置信度引导形式化为一个博弈论机制设计问题。在经典的恰当评分原则基础上，我们提出了一种正确性增强的 Brier 收益，作为无需训练的协议，该协议明确传达了答案正确性与置信度误报所带来的后果。对于理想的期望收益最大化者而言，其规范最优解对应于针对每个答案的真实概率报告。我们进一步引入了批量对比引导方法，该方法联合呈现多个问题并提供（原文摘要在此处截断）

    arXiv:2612.23649v1 Announce Type: new  Abstract: Large language models (LLMs) may possess internal signals correlated with answer correctness, yet these signals are not necessarily expressed faithfully through verbalized confidence. We argue that LLM metacognition should therefore be viewed not only as an intrinsic model capability but also as an elicited behavior shaped by external rules, incentives, and interaction contexts. Motivated by this perspective, we formulate confidence elicitation as a game theoretic mechanism design problem. Building on classical proper scoring principles, we introduce a correctness enhanced Brier payoff as a training free protocol that explicitly communicates the consequences of answer correctness and confidence misreporting. Its normative optimum corresponds to answer specific truthful probability reporting for an ideal expected payoff maximizer. We further introduce Batch contrastive elicitation, which presents multiple questions jointly and provides a 
    
[^79]: RelGraph-Judge：通过验证声明间关系来评估长文本事实性

    RelGraph-Judge: Verifying Inter-Claim Relations for Long-Form Factuality Evaluation

    [https://arxiv.org/abs/2612.23642](https://arxiv.org/abs/2612.23642)

    提出 RelGraph-Judge 评估器，通过将回答建模为带类型的声明-关系图谱并分别验证声明命题与关系命题，能够检测传统逐条声明验证方法所遗漏的“关系性幻觉”，即事实各自成立但事实间连接错误的情况，并区分声明错误与关系错误。

    

    arXiv:2612.23642v1 公告类型：新。摘要：大语言模型能够生成流畅的长篇回答，但这些回答往往包含事实性错误。大多数事实性评估器将回答分解为原子级声明，并基于检索到的证据对每条声明进行独立验证。这种方法能够检测错误的事实，却会遗漏另一种情况：事实本身各自都有证据支持，但事实之间的连接却不正确。我们将这种缺乏支持的关系连接定义为“关系性幻觉”。我们提出 RelGraph-Judge，一个新的事实性评估器，它将回答表示为一个由基于文本片段的声明和所表达关系构成的带类型图谱，涵盖七种可验证的关系类型，例如因果关系、时间关系和同一性关系。RelGraph-Judge 将每条关系转换为自包含的命题，并对声明命题和关系命题分别进行验证，从而能够区分声明错误与关系错误。为控制检索成本，一个由图引导的调度器优先处理高度连接的单元并复用证据……

    arXiv:2612.23642v1 Announce Type: new  Abstract: Large language models generate fluent long-form answers, but these answers often contain factual errors. Most factuality evaluators decompose a response into atomic claims and verify each claim independently against retrieved evidence. This approach detects incorrect facts but misses incorrect connections between facts that are individually supported. We define such an unsupported connection as a relational hallucination. We introduce RelGraph-Judge, a factuality evaluator that represents a response as a typed graph of span-grounded claims and expressed relations, spanning seven verifiable relation types such as causal, temporal, and identity. RelGraph-Judge converts each relation into a self-contained proposition and verifies claim and relation propositions separately, allowing it to distinguish claim errors from relation errors. To control retrieval cost, a graph-guided scheduler prioritizes highly connected units and reuses evidence a
    
[^80]: SkillSkepticBench：通过反事实任务对审计技能适用性与前置条件门控

    SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs

    [https://arxiv.org/abs/2612.23635](https://arxiv.org/abs/2612.23635)

    该论文提出SkillSkepticBench基准，利用字节级相同的反事实任务对审计AI智能体是盲目遵循技能指令还是真正验证其适用性，结果发现零泄漏探测并未显著优于执行脚手架，但DeepSeek的脚手架增益在重复实验中可复现。

    

    技能（SKILL.md）通常能提升通过率；然而，单一环境基准无法区分经过验证的适用性与盲目遵循。我们提出了SkillSkepticBench，这是一个包含35个反事实任务对的基准，这些任务对在适用（E_app）和不适用（E_inapp）工作区中拥有字节级完全相同的指令和技能；研究2–3在25个未编辑的任务对上评估了DeepSeek-v4.1-Flash和Claude-Haiku-4.5。我们预注册的主要假设——零泄漏探测在E_inapp上优于执行脚手架——未得到证实（Haiku +12.0个百分点，p_Holm = 0.0625；DeepSeek −8.0个百分点，p_Holm = 0.3335），且一项包含1,200个回合的并发控制重复实验也得出了相同结论。在预先设定的次要分析中，独立的E_inapp下降并不显著；DeepSeek的脚手架增益（+16.0个百分点，名义p = 0.0039）在重复实验中得到复现，而Haiku的+28.0个百分点的技能×环境【摘要在此处截断】

    arXiv:2612.23635v1 Announce Type: new  Abstract: Skills (SKILL.md) often boost pass rates; however, single-environment benchmarks cannot distinguish verified applicability from blind following. We introduce SkillSkepticBench, 35 counterfactual task pairs with byte-identical instructions and skills across applicable ($E_{\mathrm{app}}$) and inapplicable ($E_{\mathrm{inapp}}$) workspaces; Studies 2--3 evaluate DeepSeek-v4.1-Flash and Claude-Haiku-4.5 on 25 unedited pairs. Our pre-registered primary hypothesis---that zero-leakage probing beats execution scaffolding on $E_{\mathrm{inapp}}$---is not confirmed (Haiku $+12.0$ pp, $p_{\mathrm{Holm}} = 0.0625$; DeepSeek $-8.0$ pp, $p_{\mathrm{Holm}} = 0.3335$), and a 1,200-episode concurrency-controlled replication agrees. In pre-specified secondary analyses, standalone $E_{\mathrm{inapp}}$ drops are non-significant; DeepSeek's scaffolding gain ($+16.0$ pp, nominal $p = 0.0039$) recurs upon replication, while Haiku's $+28.0$ pp skill-by-environ
    
[^81]: 为人工智能寻找科学机遇

    Finding scientific opportunities for artificial intelligence

    [https://arxiv.org/abs/2612.23625](https://arxiv.org/abs/2612.23625)

    开发了AI Science Navigator工具，通过系统分析科学文献识别AI可推进科学知识的研究机遇，使科学目标选择成为基于证据的系统化步骤。

    

    人工智能（AI）主要通过解决预先定义的任务来推动科学发展，然而识别AI在哪些方面能够进一步推进科学知识仍然具有挑战性。我们开发了AI Science Navigator（AI科学导航器）来识别科学文献中的研究机遇。在24个领域的24,349条问题记录中，大多数研究计划优先考虑建立学习和验证的条件。在满足我们AI就绪标准且显示AI进展有限的5,261条记录中，当考虑所有科学方法时，47.2%显示出实质性进展。大多数有文献支持的AI提案针对的是特定的科学子目标。AI Science Navigator汇集的任务特定证据提高了对模型生成的研究计划的评分。对其候选列表中选择的四个问题开展的研究产生了可衡量的性能提升。我们的方法使科学目标选择成为AI驱动科学中一个系统化、基于证据的步骤。

    arXiv:2612.23625v1 Announce Type: new  Abstract: Artificial intelligence (AI) has advanced science largely by addressing predefined tasks, yet identifying where AI could further advance scientific knowledge remains challenging. We developed AI Science Navigator to identify research opportunities in the scientific literature. Across 24,349 question records in 24 fields, most research plans prioritized establishing conditions for learning and validation. Among 5,261 records that met our AI readiness criteria and showed limited AI progress, 47.2% showed substantial progress when all scientific methods were considered. Most literature-supported proposals for AI addressed specific scientific subgoals. Task-specific evidence assembled by AI Science Navigator improved ratings of model-generated research plans. Studies of four questions selected from its candidate list yielded measurable performance gains. Our approach makes scientific target selection a systematic, evidence-informed step in A
    
[^82]: RSI-Index：面向递归自我改进的大规模评估基础设施

    RSI-Index: Large-Scale Evaluation Infrastructure for Recursive Self-Improvement

    [https://arxiv.org/abs/2612.23623](https://arxiv.org/abs/2612.23623)

    该论文提出了 RSI-Index——一个由自主研究平台执行基础设施 Novix-Infra 驱动的持续更新、带版本管理的评估指数，将 13 个基准的 104 个长时程任务统一聚合为难度加权的 0-100 分值，解决了现有基准碎片化、环境不统一而无法跨模型直接比较递归自我改进能力的问题。

    

    基础模型智能体越来越多地在长时程研究与工程任务上进行评估，在这类任务中，智能体必须在长达数小时的执行过程中构建、测量并修改候选解决方案——这正是递归自我改进（RSI）的核心要素之一。现有基准各自只覆盖该能力的某一部分，且在软件环境、硬件、预算和指标上各不相同，导致无法在不同模型之间进行直接比较。我们提出了 RSI-Index，一个由 Novix-Infra 驱动的持续更新、带版本管理的评估指数；Novix-Infra 是我们自主研究平台 Novix 的执行基础设施。Novix-Infra 通过可组合的运行时叠加层并发运行异构的 CPU 与 GPU 任务包，并在与研究工作区隔离的容器中对冻结的提交结果进行评分。其首个发布版本 RSI-Index v1.0.0 将来自五个类别、13 个基准测试的 104 个长时程任务聚合到一个基于难度加权的 0-100 分值量表上。在 728 次运行评估中……（摘要原文在此处截断）

    arXiv:2612.23623v1 Announce Type: new  Abstract: Foundation-model agents are increasingly evaluated on long-horizon research and engineering tasks in which they must build, measure, and revise candidate solutions over hours of execution, a core ingredient of recursive self-improvement (RSI). Existing benchmarks each cover only one part of this capability and differ in software environments, hardware, budgets, and metrics, preventing direct comparison across models. We introduce RSI-Index, a living, versioned evaluation index powered by Novix-Infra, the execution infrastructure of our autonomous research platform Novix. Novix-Infra runs heterogeneous CPU and GPU task packages concurrently via composable runtime overlays and grades frozen submissions in isolated containers separate from the research workspace. Its inaugural release, RSI-Index v1.0.0, aggregates 104 long-horizon tasks from 13 benchmarks across five categories onto a difficulty-weighted 0-100 scale. Across 728 runs evaluat
    
[^83]: 门控MLP是一种秩-1专家的混合专家模型

    A Gated MLP Is a Mixture of Rank-1 Experts

    [https://arxiv.org/abs/2612.23584](https://arxiv.org/abs/2612.23584)

    论文证明了门控MLP在功能上等价于由秩-1专家构成的MoE层（反之亦然），因此两者的区别本质上是专家表达能力与门控稀疏程度之间的设计权衡问题。

    

    我们证明了门控MLP和专家混合层——现代AI模型的两个标准组件——之间的联系比人们通常认为的更为紧密。事实上，门控MLP是MoE层的一种特殊情况。准确地说，隐藏宽度为 $m$ 的门控MLP在功能上等价于一个拥有 $m$ 个秩-1专家的MoE，其路由器使用与门控MLP相同的门控函数。这种等价性对任何激活函数以及top-$k$路由均成立。反过来，一个由门控MLP作为专家的MoE也可以通过一个单一的宽门控MLP和一个路由器来计算。因此，在实践中，门控MLP与MoE层之间的差异本质上是一个设计问题：即如何设定每个专家的表达能力，以及门控函数应具有多大的稀疏性。

    arXiv:2612.23584v1 Announce Type: cross  Abstract: We show that gated MLPs and mixture-of-experts (MoE) layers, two standard components of modern AI models, are more closely related than commonly recognized. In fact, a gated MLP is a special case of an MoE layer. To be precise, a gated MLP of hidden width $m$ is functionally equivalent to an MoE with $m$ rank-$1$ experts whose router uses the same gating function as the gated MLP. This equivalence holds for any activation function and with top-$k$ routing. Conversely, an MoE whose experts are gated MLPs can be computed with a single wide gated MLP and a router. In practice, the difference between gated MLPs and MoE layers is therefore a matter of design: how expressive to make each expert and how sparse to make the gating function.
    
[^84]: 基于单次遍历token分数检测小型本地语言模型在意图-槽位抽取中的错误

    Detecting errors in intent-and-slot extraction by small local language models with single-pass token scores

    [https://arxiv.org/abs/2612.23581](https://arxiv.org/abs/2612.23581)

    本研究提出“字段分数”——即单次贪心推理中概率最低的意图或槽位token的负对数概率——作为检测小型本地语言模型意图-槽位抽取错误的高效信号，其AUROC达0.80-0.83，显著优于基于采样不一致性的传统方法0.17-0.20。

    

    小型本地语言模型可能生成看似有效但与基准标注不一致的记录。本研究比较了推理阶段可获取的各类信号，用于筛选此类记录以供人工复核。首先，Qwen2.5-3B、Gemma 3 4B和Qwen2.5-7B对来自MASSIVE数据集的1,000条请求进行了意图和槽位抽取，每条请求生成一个贪心解码回复和四个采样回复。研究提出的“字段分数”定义为贪心回复中概率最低的意图或槽位token的负对数概率。在检测错误记录方面，该分数的ROC曲线下面积（AUROC）达到0.80-0.83，而不一致性信号（即与贪心记录不同的采样样本占比）仅为0.60-0.69。研究还进行了一项重复验证实验，其协议和判定规则在开发、测试和格式调用之前即已预先公布。该实验在700条SNIPS测试请求和500条额外的MASSIVE请求上运行了Qwen2.5-7B和Granite 4.1 3B，结果在所有四次对比中，字段分数均比不一致性信号高出0.17-0.20 AUROC。

    arXiv:2612.23581v1 Announce Type: new  Abstract: Small local language models can produce valid-looking records that disagree with benchmark annotations. Signals available at inference were compared for selecting such records for review. First, Qwen2.5-3B, Gemma 3 4B and Qwen2.5-7B extracted intents and slots for 1,000 requests from MASSIVE, with one greedy and four sampled replies each. The field score is the negative log-probability of the least probable intent or slot token of the greedy reply. Its area under the receiver operating characteristic curve (AUROC) for detecting wrong records was 0.80-0.83, against 0.60-0.69 for disagreement, the share of samples that differ from the greedy record. A replication, with protocol and decision rule published before its development, test and format calls, ran Qwen2.5-7B and Granite 4.1 3B on the 700 SNIPS test requests and 500 further MASSIVE requests. The field score exceeded disagreement by 0.17-0.20 AUROC in all four comparisons, every 95% 
    
[^85]: VaxCC：绘制互联网尺度下疫苗话语的演变图谱

    VaxCC: Mapping the Evolution of Vaccine Discourse at Internet Scale

    [https://arxiv.org/abs/2612.23568](https://arxiv.org/abs/2612.23568)

    VaxCC利用大语言模型的表征与推理能力，从200亿个网页中大规模提取并追踪148种语言的疫苗话题演变，并通过交互式仪表板支持从宏观趋势到原始网页证据的逐级探索。

    

    在互联网尺度上监测疫苗话语有助于发现新出现的叙事、理解疫苗关切的变化，从而为公共卫生传播提供信息支持。在线疫苗关切可能出现在众多网站上，并随时间在措辞和表述框架上不断变化，这使得在大规模网络层面开展研究并追溯其支持证据变得十分困难。我们提出了VaxCC，一个同时利用大语言模型的表征与推理能力从Common Crawl中提取疫苗话题的系统。从200亿个网页中，我们获得了390万个包含疫苗关切的独特网页，涵盖148种语言和5.06万个话题组，时间跨度为2018年1月至2026年9月。我们设计了一个交互式仪表板，用户可以借助经过验证的分类体系查看话题随时间的演变，并能从宏观模式逐步深入到与原始网页相关联的单条记录。VaxCC量化了过去全球疫苗话语的演变过程。

    arXiv:2612.23568v1 Announce Type: new  Abstract: Monitoring vaccine discourse at internet scale could help detect emerging narratives and understand shifts in vaccine concerns to inform public health communication. Online vaccine concerns may emerge across many websites and change in wording and framing over time, making it difficult to study at web scale and trace back to supporting evidence. We present VaxCC, a system that utilizes both the representation and reasoning capabilities of LLMs to extract vaccine topics from Common Crawl. From 20B web pages, we obtain 3.9M unique pages containing vaccine concerns in 148 languages and 50.6K topic groups spanning January 2018 through September 2026. We design an interactive dashboard where the users can examine the evolution of topics across time grouped using a validated taxonomy, and zoom in from broad patterns to individual records linked to their original pages. VaxCC quantifies how the global vaccine discourse has evolved over the past
    
[^86]: TradingTeam：面向金融决策的程序化多智能体编排

    TradingTeam: Programmatic Multi-Agent Orchestration for Financial Decision Making

    [https://arxiv.org/abs/2612.23566](https://arxiv.org/abs/2612.23566)

    TradingTeam受人类金融团队协作方式的启发，通过动态多智能体实例化和基于金融中间表示的程序化编排，同时解决了金融交易中市场动态适应性与专家分析整合逻辑忠实性这两大难题。

    

    自主金融交易旨在做出基于市场信息并能够产生收益的决策，这对基于大语言模型（LLM）的智能体提出了两个相互竞争的要求：既要适应每个交易日的外部市场动态，又要在整合专家分析时保持内部逻辑的忠实性。现有方法要么依赖于预定义的工作流程，这限制了它们对动态市场条件的适应能力；要么采用缺乏明确金融协作逻辑的灵活多智能体框架。在本文中，受人类金融团队如何达成每日决策的启发，我们提出了TradingTeam，这是一个多智能体交易系统，通过动态多智能体实例化和基于金融中间表示（IR）的程序化编排，共同应对外部市场动态和内部逻辑忠实性这两大挑战。具体而言，在每个决策点，元智能体首先会实例化一个量身定制的专家团队……（摘要在此处截断）

    arXiv:2612.23566v1 Announce Type: new  Abstract: Autonomous financial trading aims to make market-informed decisions that generate returns, imposing two competing requirements on large language model (LLM)-based agents: adapting to the external market dynamism of each trading day while preserving internal logic fidelity in how specialist analyses are combined. Existing methods either rely on predefined workflows, which limits their adaptability to dynamic market conditions, or employ flexible multi-agent frameworks that lack explicit financial collaboration logic. In this paper, inspired by how human financial teams reach daily decisions, we propose TradingTeam, a multi-agent trading system that jointly addresses external market dynamism and internal logic fidelity through dynamic multi-agent instantiation and programmatic orchestration over a financial intermediate representation (IR). Specifically, at each decision point, a meta agent first instantiates a team of specialists tailored
    
[^87]: Bridge-Duplex：为全双工语音到语音对话桥接语义流与生成流

    Bridge-Duplex: Bridging Semantic and Generative Streams for Full-Duplex Speech-to-Speech Dialogue

    [https://arxiv.org/abs/2612.23558](https://arxiv.org/abs/2612.23558)

    Bridge-Duplex提出了一种持久的语义-生成双流框架，通过桥接注意力和对话下一潜变量预测，将持久语义记忆与连续逐帧生成相协调，从而提升全双工语音对话的多轮对话质量和上下文一致性。

    

    全双工语音到语音（S2S）对话要求对话级语义处理在对话证据不断演变的过程中与连续的逐帧生成保持协调。现有系统日益将语义计算显式化，但语义状态应如何持久保存、如何为持续进行的生成提供信息，以及如何在整场对话过程中被更新，仍然缺乏深入研究。我们提出Bridge-Duplex，一个面向全双工S2S对话的持久语义-生成双流框架。桥接注意力在共享的因果时间线上连接两个流，将持久的语义记忆暴露给持续进行的生成过程。对话下一潜变量预测在训练期间通过从当前的用户-系统状态对和下一词元证据预测每个后续语义状态，进一步规范语义状态的演化。Bridge-Duplex相较于底层的全双工模型提升了多轮对话质量和上下文一致性。选择性桥接……（原文摘要在此处截断）

    arXiv:2612.23558v1 Announce Type: new  Abstract: Full-duplex speech-to-speech (S2S) dialogue requires dialogue-level semantic processing to remain coordinated with continuous frame-wise generation as conversational evidence evolves. Existing systems increasingly make semantic computation explicit, but how semantic state should persist, inform ongoing generation, and be updated throughout dialogue remains underexplored. We propose Bridge-Duplex, a persistent semantic-generative dual-stream framework for full-duplex S2S dialogue. Bridge attention connects the two streams on a shared causal timeline, exposing persistent semantic memory to ongoing generation. Dialogue next-latent prediction further regularizes semantic state evolution by predicting each subsequent semantic state from the current user-system state pair and next-token evidence during training. Bridge-Duplex improves multi-turn dialogue quality and context consistency over the underlying full-duplex models. Selective bridge a
    
[^88]: 哪些正确答案能在量化中幸存？来自小型GGUF语言模型中乌克兰语与英语问题的配对证据

    Which Correct Answers Survive Quantisation? Paired Evidence from Ukrainian and English Questions in Small GGUF Language Models

    [https://arxiv.org/abs/2612.23549](https://arxiv.org/abs/2612.23549)

    量化至4比特对小型语言模型的整体准确率影响甚微，但乌克兰语中原本正确的答案丢失率（如Qwen2.5达18.5%）远高于英语（5.5%），揭示量化对非英语语言存在隐性的不成比例损害。

    

    小型开源语言模型通常以量化形式在本地运行，当开发者用更小的文件替换全精度模型时，想知道哪些答案会发生变化。本研究比较了三个指令微调的30-40亿参数模型（Qwen2.5 3B、Llama 3.2 3B和Gemma 3 4B），在GGUF格式的多达六种精度级别下，对1,800道以英语和乌克兰语双语提出的Global-MMLU问题进行测试，并在一台16GB内存的笔记本电脑上测量了速度和内存。准确率在降至4比特时变化不大，且12项预设的语言准确率变化比较中仅有一项显著。然而，16比特模型在两种语言中都能正确回答的问题，在乌克兰语中丢失的频率更高：在默认的4比特级别下，Qwen2.5为18.5%（英语为5.5%），Llama 3.2为12.3%（英语为5.0%），Gemma 3为11.7%（英语为6.1%）。在对所有问题的单独探索性分析中，将答案变化按两种最佳……（原文摘要在此处截断）

    arXiv:2612.23549v1 Announce Type: new  Abstract: Small open language models are often run locally in quantised form, and a developer who replaces a full-precision model by a smaller file wants to know which answers will change. This study compares three instruction-tuned models of 3-4 billion parameters (Qwen2.5 3B, Llama 3.2 3B and Gemma 3 4B) at up to six precision levels of the GGUF format on 1,800 Global-MMLU questions asked in both English and Ukrainian, with speed and memory measured on a 16 GB laptop. Accuracy changed little down to 4 bits, and only one of 12 pre-specified language comparisons of the accuracy change was significant. Answers that the 16-bit model gave correctly in both languages were, however, lost more often in Ukrainian: at the default 4-bit level, 18.5% against 5.5% for Qwen2.5, 12.3% against 5.0% for Llama 3.2 and 11.7% against 6.1% for Gemma 3. In a separate exploratory analysis of all questions, standardising answer changes for the gap between the two best-
    
[^89]: MemForage：通过强化学习学习在结构化记忆中“觅食”

    MemForage: Learning to Forage in Structured Memory via Reinforcement Learning

    [https://arxiv.org/abs/2612.23512](https://arxiv.org/abs/2612.23512)

    MemForage将长程记忆利用建模为自适应的“觅食”探索过程，通过强化学习训练端到端智能体迭代查询结构化记忆并自主判断证据何时充分，从而克服压缩记忆、固定单轮访问和稀疏奖励三大局限，提升长程对话问答性能。

    

    长程对话问答本质上具有挑战性，因为它需要追踪在数千个对话轮次中不断积累的信息。外部记忆架构已成为增强大语言模型（LLM）的主流方法，但它们面临关键局限：基于压缩的记忆会丢弃对检索至关重要的上下文；固定的单轮访问策略无法适应问题的复杂程度；稀疏的终端奖励无法提供逐步反馈，无法区分有效的检索行为与冗余的检索行为。我们观察到，长程记忆利用的根本抽象不应是由LLM驱动的固定检索工作流，而应是一个自适应的探索过程——一个自主智能体迭代地查询记忆，并自行判断何时所收集的证据已经足够。我们提出MemForage，一个面向长程对话问答的端到端智能体，通过强化学习训练来学习自适应的多步记忆访问策略。

    arXiv:2612.23512v1 Announce Type: cross  Abstract: Question answering over long-horizon dialogues is inherently challenging, as it demands tracking information accumulated across thousands of conversational turns. External memory architectures have emerged as the predominant approach to augmenting LLMs, yet they face critical limitations: compression-based memory discards retrieval-critical context, fixed single-turn access policies cannot adapt to question complexity, and sparse terminal rewards provide no per-step feedback to distinguish productive retrieval actions from redundant ones. We observe that the fundamental abstraction for long-horizon memory utilization is not a fixed retrieval workflow driven by LLMs, but an adaptive exploration process in which an autonomous agent iteratively queries memory and decides when gathered evidence is sufficient. We propose MemForage, an end-to-end agent for long-horizon dialogue QA trained through reinforcement learning to learn adaptive mult
    
[^90]: 训练大语言模型智能体从工具响应中断中恢复

    Training LLM Agents to Recover from Tool-Response Interruptions

    [https://arxiv.org/abs/2612.23508](https://arxiv.org/abs/2612.23508)

    该论文提出了工具响应中断的分类体系，并构建了中断感知的强化学习框架TRIAL，使大语言模型智能体在学会正常工具使用的同时，能够从超时、格式错误等工具响应中断中有效恢复。

    

    大语言模型（LLM）的最新进展显著提升了智能体通过工具使用来解决复杂任务的能力。然而，即使是本来有效的工具使用轨迹，也可能被超时、格式错误的响应或内容不一致所中断。现有的工具使用训练方法主要是在可靠响应条件下提升一般性的工具使用能力，而对如何从这类中断中恢复的探索仍然不足。为填补这一空白，我们提出了一个工具响应中断的操作性分类体系，涵盖运行时执行、响应完整性和内容一致性三类。基于该分类体系，我们提出了TRIAL——一个中断感知的强化学习（RL）框架，它联合学习从受控的工具响应中断中恢复，以及从干净轨迹中学习工具使用。在三个不同模型规模、五个基准测试（涵盖一般工具使用和从工具侧扰动中恢复）上的实验表明，TRIAL（原文在此处截断）

    arXiv:2612.23508v1 Announce Type: cross  Abstract: Recent advances in large language models (LLMs) have substantially improved agents' ability to solve complex tasks through tool using. However, even an otherwise valid tool-use trajectory can be interrupted by a timeout, malformed response, or inconsistent content. Existing tool-use training methods primarily improve general tool-use capabilities under reliable responses, leaving recovery from such interruptions underexplored. To address this gap, we introduce an operational taxonomy of tool-response interruptions comprising runtime execution, response integrity, and content consistency. Building on this taxonomy, we propose TRIAL, an interruption-aware reinforcement learning (RL) framework that jointly learns recovery from controlled tool-response interruptions and tool use from clean trajectories. Experiments across three model scales on five benchmarks spanning general tool use and recovery from tool-side perturbations show that TRI
    
[^91]: SPECTER3：面向科学搜索与专利检索的嵌入模型

    SPECTER3: Embeddings for Scientific Search and Patent Retrieval

    [https://arxiv.org/abs/2612.23488](https://arxiv.org/abs/2612.23488)

    该论文提出了SPECTER3系列科学论文与专利嵌入模型（270M至4B三种参数规模），并构建了包含11个训练任务、28个开发集和54个测试集的SPECTER-Bench基准，通过BM25候选扩充困难负样本、假负样本过滤和交叉编码器蒸馏等策略提升了科学文献检索效果。

    

    基于嵌入的科学文献检索支撑着文献搜索、论文推荐和审稿人匹配等应用。尽管基于大语言模型的嵌入模型已经推动了该领域的发展，2023年发布的SPECTER2至今仍是这些任务中最受欢迎的模型之一。我们推出了SPECTER3，这是一系列面向科学论文和专利的嵌入模型，包含270M（small）、0.6B（base/late）和4B（large）三种参数规模；同时我们构建了SPECTER-Bench基准，包含11个训练任务、28个开发集和54个测试集，数据来源于Asta科研助手的使用日志、Semantic Scholar论文与专利引用图谱以及公开数据集。我们在挖掘的困难负样本中加入了BM25候选样本，并通过学习到的交叉编码器（用于训练集）或使用GPT-6.1重新标注（用于评估集）来移除可能的假负样本。我们提出了包含交叉编码器蒸馏在内的训练配方阶梯，并在开发集上进行消融实验，以衡量每项训练决策的贡献……

    arXiv:2612.23488v1 Announce Type: new  Abstract: Embedding-based retrieval of scientific documents powers literature search, recommendation, and reviewer matching. SPECTER2, released in 2023, is still one of the most popular models for these tasks, although embedding models built on large language models have since moved the field forward. We introduce SPECTER3, a family of embedding models for scientific papers and patents at 270M (small), 0.6B (base/late) and 4B (large) parameters, and SPECTER-Bench, with 11 training tasks, 28 development and 54 test sets sourced from Asta research-assistant usage logs, the Semantic Scholar paper and patent citation graphs, and public datasets. We add BM25 candidates to the mined hard negatives and remove likely false negatives with a learned cross-encoder (training sets) or relabeling with GPT-6.1 (evaluation sets). A recipe ladder including cross-encoder distillation, and ablations on the development sets measure what each training decision contrib
    
[^92]: 自我备忘录：面向对话式语音识别的接地实体记忆

    Note to Self: Grounded Entity Memory for Conversational ASR

    [https://arxiv.org/abs/2612.23471](https://arxiv.org/abs/2612.23471)

    提出开放词汇假设写入记忆（HWM），在冻结语音大模型的共享文本-音频嵌入空间中把自身ASR假设里的实体存为软标记并以声音为键进行检索注入，无需预先词汇表即可让对话式语音识别在通话中动态适应新实体且不传播识别错误。

    

    人类听者在通话进行时会适应对话中反复出现的词汇，而语音识别（ASR）系统则不会。对话式语音识别是一个开放世界的问题：有用的实体事先未知，且新实体会出现在通话中途。现有的文本偏置方法依赖于预先指定的词汇表或有界窗口内的可信历史，而将识别器自身的转录结果反馈回去则会传播错误并降低识别性能。我们提出了开放词汇假设写入记忆（HWM），这是一种建立在冻结的语音大模型识别器共享文本-音频嵌入空间中的接地实体存储。HWM将自身ASR假设中的实体以软标记的形式写入记忆；一个轻量级检索头使用投影后的音频查询该存储，并注入匹配的条目以引导解码。该方法无需预先已知的词汇表或真实标注，且同一机制可同时服务于批量推理和分块流式推理。由于检索以声音为键，该记忆机制使冻结的识别器能够适应通话中的词汇。

    arXiv:2612.23471v1 Announce Type: new  Abstract: Human listeners adapt to a conversation's recurring vocabulary as a call unfolds; ASR systems do not. Conversational ASR is open-world: useful entities are unknown in advance and new ones emerge mid-call. Existing text biasing assumes a pre-specified vocabulary or trusted history within a bounded window, while feeding back a recognizer's own transcripts propagates errors and degrades recognition. We introduce open-vocabulary hypothesis-written memory (HWM), a grounded entity store in the shared text-audio embedding space of a frozen speech-LLM recognizer. HWM writes entities from its own ASR hypotheses as soft tokens; a lightweight retrieval head queries the store with projected audio and injects matching entries to guide decoding. No preknown vocabulary or ground truth is needed, and one mechanism serves both batch and chunk-streaming inference. Because retrieval is keyed by sound, memory adapts the frozen recognizer to the call's vocab
    
[^93]: 自动化货币政策情绪指数（MPSI）：一个基于FinBERT的美国央行沟通解读框架

    Automated Monetary Policy Sentiment Index (MPSI): A FinBERT-Driven Framework for Interpreting Central Bank Communications in the United States

    [https://arxiv.org/abs/2612.23469](https://arxiv.org/abs/2612.23469)

    该论文提出了开源的货币政策情绪指数（MPSI），通过以信号提取理论确定的最优权重（0.70和0.30）结合泰勒规则关键词词典与FinBERT语言模型，对FOMC沟通文件进行-100（鸽派）到+100（鹰派）的评分，其月度指数与联邦基金利率的相关性达0.689，可实现美联储政策立场的实时量化。

    

    央行沟通已成为现代货币政策的主要工具，直接影响着家庭、企业和政府所支付的利率。然而，这一重要指引以密集的技术性语言传达，金融市场之外鲜有人能轻易解读，导致研究人员和公众缺乏一种可靠的方法来实时衡量美联储的政策立场。本文提出了货币政策情绪指数（MPSI），这是一种开源度量工具，对每一份FOMC（联邦公开市场委员会）沟通文件进行评分，范围从-100（鸽派）到+100（鹰派）。该方法将基于泰勒规则的关键词词典与FinBERT语言模型相结合，两者权重分别为0.70和0.30，该权重是作为信号提取理论中精度加权规则的最优解而推导得出的。应用于2020年1月至2026年1月的119份FOMC文件，该月度指数与联邦基金利率的相关性达到r = 0.689，并紧跟各阶段的……

    arXiv:2612.23469v1 Announce Type: cross  Abstract: Central bank communication has become a primary tool of modern monetary policy, directly shaping the interest rates paid by households, firms, and governments. Yet this vital guidance is delivered in dense, technical language that few outside financial markets can easily decode, leaving researchers and the public without a reliable way to measure the Federal Reserve's policy stance in real time. This paper introduces the Monetary Policy Sentiment Index (MPSI), an open-source measure that scores each FOMC communication from -100 (dovish) to +100 (hawkish). It combines a keyword lexicon grounded in the Taylor rule with the FinBERT language model, with weights of 0.70 and 0.30 derived as the optimal solution of a precision-weighting rule from signal-extraction theory. Applied to 119 FOMC documents from January 2020 to January 2026, the monthly index tracks the federal funds rate with a correlation of r = 0.689 and follows each phase of th
    
[^94]: FalseLead：审计研究记录以实现可靠的AI自我改进

    FalseLead: Auditing Research Records for Reliable AI Self-Improvement

    [https://arxiv.org/abs/2612.23467](https://arxiv.org/abs/2612.23467)

    该论文提出了FalseLead基准，基于真实语言模型训练项目的实验记录，评估AI系统识别研究记录中误导性结论并利用当时可获得的证据进行核查支撑的能力，这对可靠的递归自我改进至关重要。

    

    设想一个递归自我改进（RSI）系统，它利用过去实验的记录来决定下一步尝试什么。如果这些记录包含不正确或缺乏依据的结论，系统可能会追求没有前景的想法，或放弃有用的想法。由于这些记录的增长速度可能超过人工核查的能力，系统需要能够根据实验证据来核查自己的结论。我们提出了FALSELEAD，这是一个评估这种能力的基准，其数据来自一个真实的语言模型训练项目的实验记录。领域专家使用AI智能体来运行并记录实验，随后查阅这些记录以决定下一步的尝试。全部33个任务中的每一个都呈现了项目在特定时间点的记录状态。智能体必须识别出具有误导性的声明，并用当时可获得的证据支持每一项发现。在我们主要比较的六个系统中，Claude Code中的Claude Opus 5.5得分最高。

    arXiv:2612.23467v1 Announce Type: new  Abstract: Imagine a recursive self-improvement (RSI) system that uses the records of its past experiments to decide what to try next. If those records contain incorrect or unsupported conclusions, the system may pursue unpromising ideas or abandon useful ones. Because these records can grow faster than people can check them, the system needs to be able to check its conclusions against the experimental evidence. We introduce FALSELEAD, a benchmark that evaluates this ability using experimental records from a real language model training project. Domain experts used AI agents to run and document experiments, then consulted these records to decide what to try next. Each of the 33 tasks presents the records as they stood at a particular point in the project. The agent must identify misleading claims and support each finding with evidence available at that time. Among the six systems in our main comparison, Claude Opus 5.5 in Claude Code scores highest
    
[^95]: 效率还是崩溃？稀疏可验证奖励下GRPO中面向Token高效数学推理的奖励塑形

    Efficiency or Collapse? Reward Shaping for Token-Efficient Mathematical Reasoning in GRPO Under Sparse Verifiable Rewards

    [https://arxiv.org/abs/2612.23441](https://arxiv.org/abs/2612.23441)

    本文提出在GRPO的奖励塑形中仅对正确答案施加长度惩罚，可在不牺牲准确率的情况下将数学推理的输出token减少约26%，实现token高效推理。

    

    通过可验证奖励的强化学习能够提升语言模型的数学推理能力，但一个只检查最终答案是否正确的奖励，不会给模型任何缩短推理长度的理由，尽管更长的推理意味着更高的运行成本。一个自然的解决办法是从奖励中减去长度惩罚。在本工作中，我们研究这种惩罚能否在不损害准确率的前提下让推理变短，以及惩罚哪些答案是否重要。我们使用组相对策略优化（GRPO）在GSM8K上训练Qwen2.5-0.5B-Instruct，采用三种仅在长度项上有所不同的奖励：第一种没有长度惩罚，第二种惩罚所有答案，第三种只惩罚正确的答案。在500个从未用于训练的GSM8K测试问题上，使用仅惩罚正确答案的奖励训练的模型，相比无惩罚训练的模型减少了26%的输出token（137 vs. 185），并且……

    arXiv:2612.23441v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards improves the mathematical reasoning of language models, but a reward that only checks whether the final answer is correct gives the model no reason to keep its reasoning short, even though longer reasoning costs more to run. A natural fix is to subtract a length penalty from the reward. In this work we study whether such a penalty makes reasoning shorter without hurting accuracy, and whether it matters which answers are penalized. We train Qwen2.5-0.5B-Instruct with Group Relative Policy Optimization (GRPO) on GSM8K under three rewards that differ only in their length term. The first has no length penalty, the second penalizes every answer, and the third penalizes only correct answers. On 500 GSM8K test problems that were never used in training, the model trained with the penalty on correct answers produced 26% fewer output tokens than the model trained without a penalty (137 vs. 185), and
    
[^96]: 面向持续学习的人类与机器技能对齐

    Aligning Human and Machine Skills for Continual Learning

    [https://arxiv.org/abs/2612.23431](https://arxiv.org/abs/2612.23431)

    提出梯度技能分解（GSD）框架，将人类定义的技能与语言模型参数空间中的方向对齐，从而在持续学习中识别并保留模型所使用的技能。

    

    人类用可以组合使用的具名技能来描述学习过程，而语言模型则通过高维参数更新进行学习。一个解的损失梯度能否揭示它使用了哪些技能，并在后续训练中帮助保留这些技能？我们提出了梯度技能分解（Gradient Skill Decomposition, GSD），这是一个将人类定义的技能与模型参数空间中的方向对齐的框架。在固定的检查点处，GSD逐层压缩每个样本的梯度，将得到的因子与技能标注对齐，并把学到的技能方向映射回用于微调的参数。在留出的数学解题数据上，预测技能集与标注技能集之间的平均Jaccard重叠度在SmolLM3-3B、Qwen3.5-2B和MiniCPM5-1B上为64.2%至87.1%。使用面向编程的技能词汇表，相同流程在MiniCPM5-1B上达到了92.3%的平均重叠度。在持续学习过程中，GSD将微调更新约束在……（摘要在此处截断）

    arXiv:2612.23431v1 Announce Type: cross  Abstract: Humans describe learning in terms of named skills that can be used in combination, while language models learn through high-dimensional parameter updates. Can a solution's loss gradient reveal which skills it uses and help preserve them during later training? We introduce Gradient Skill Decomposition (GSD), a framework for aligning human-defined skills with directions in model parameter space. At a fixed checkpoint, GSD compresses per-example gradients layer by layer, aligns the resulting factors with skill annotations, and maps the learned skill directions back to the parameters used for fine-tuning. On held-out math solutions, mean Jaccard overlap between predicted and annotated skill sets ranges from 64.2% to 87.1% across SmolLM3-3B, Qwen3.5-2B, and MiniCPM5-1B. With a coding-specific skill vocabulary, the same procedure achieves 92.3% mean overlap on MiniCPM5-1B. During continual learning, GSD constrains fine-tuning updates along s
    
[^97]: 面向临床试验中真实世界证据驱动的入组标准优化的智能体AI

    Agentic AI for Real-World Evidence-Driven Eligibility Optimization in Clinical Trials

    [https://arxiv.org/abs/2612.23428](https://arxiv.org/abs/2612.23428)

    该研究提出一个智能体AI框架，通过整合试验方案信息、真实世界用药轨迹与治疗效果异质性分析，自动优化阿尔茨海默病临床试验的入组标准，并识别出临床上可解释的预测获益与预测风险患者亚组。

    

    目标：开发并评估一个智能体AI框架，通过整合试验方案信息、真实世界可行性与治疗-结局异质性来优化临床试验入组标准，并以阿尔茨海默病试验NCT00428389及梅奥诊所数据进行验证。方法：我们将试验适配到纵向用药轨迹，定义了仅使用多奈哌齐、由多奈哌齐转为利伐斯的明以及仅使用利伐斯的明三个队列。依据方案信息、临床知识、可观测性和医师审查，将入组标准分类为严格纳入、严格排除、混杂因素或操作性/剔除标准。我们采用倾向评分匹配和校正的Cox模型评估25周不良事件。鉴于总体关联不显著，治疗效果异质性优化智能体识别出具有临床可解释性的预测获益和预测风险入组亚组。结果：总体关联不显著。

    arXiv:2612.23428v1 Announce Type: new  Abstract: Objective: To develop and evaluate an agentic AI framework for optimizing clinical trial eligibility by integrating protocol information, real-world feasibility, and treatment-outcome heterogeneity, using Alzheimer's disease trial NCT00428389 and Mayo Clinic data. Methods: We adapted the trial to longitudinal medication trajectories, defining donepezil-only, donepezil-to-rivastigmine switching, and rivastigmine-only cohorts. Criteria were classified as strict inclusion, strict exclusion, confounder, or operational/drop using protocol information, clinical knowledge, observability, and physician review. We assessed 25-week adverse events using propensity-score matching and adjusted Cox models. Given nonsignificant overall associations, a heterogeneity of treatment effect (HTE) Optimization Agent identified clinically interpretable predicted-benefit and predicted-risk eligibility subgroups. Results: Overall associations were nonsignificant
    
[^98]: NeMo Safe Synthesizer：面向敏感数据的多模态合成时间序列生成

    NeMo Safe Synthesizer: Multimodal Synthetic Time Series Generation for Sensitive Data

    [https://arxiv.org/abs/2612.23422](https://arxiv.org/abs/2612.23422)

    NeMo Safe Synthesizer是一个开源库，可在共享模式下联合生成保留顺序的数值、类别与文本混合类型合成序列数据，并支持在客户自管环境中安全使用，从而解决敏感序列数据的复用难题。

    

    结合结构化事件与自然语言的序列数据集能够支持工业预测、工作流建模和智能体AI等应用，但其中的敏感内容往往阻碍了数据的复用。我们提出了NeMo Safe Synthesizer，这是一个开源库，用于在共享模式下生成有序的混合类型记录。它能够联合建模数值、类别和自由文本字段，保留实体内部的顺序，并支持在客户管理的环境中进行训练与生成。由于客户的使用场景涉及敏感数据，相关数据集和评估结果是保密的。因此，我们使用两个公开数据集来提供技术性能和预期应用流程的可复现证据。TimeMMD评估了跨多个真实世界领域的预测效用，而基于动作的对话数据集（ABCD）则展示了从业者如何将敏感的序列数据转化为合成训练（数据）。

    arXiv:2612.23422v1 Announce Type: new  Abstract: Sequential datasets that combine structured events and natural language support industrial forecasting, workflow modeling, and agentic AI, but sensitive content often prevents their reuse. We present NeMo Safe Synthesizer, an open-source library for generating ordered mixed-type records under a shared schema. It jointly models numeric, categorical, and free-form text fields, preserves within-entity order, and supports training and generation in customer-managed environments. Because customer use cases involve sensitive data, the associated datasets and evaluation outcomes are confidential. We therefore use two public datasets to provide reproducible evidence of technical performance and the intended application workflow. TimeMMD evaluates forecasting utility across diverse real-world domains, while the Action-Based Conversations Dataset (ABCD) demonstrates how practitioners can transform sensitive sequential data into synthetic training 
    
[^99]: 注意差距：混合式ICD编码的诊断性研究

    Mind the Gap: A Diagnostic Study of Hybrid ICD Coding

    [https://arxiv.org/abs/2612.23415](https://arxiv.org/abs/2612.23415)

    该论文通过构建两阶段混合ICD编码系统并进行Oracle消融诊断，发现LLM波段验证器是主要瓶颈，且提示词优化和扩大验证器规模均无法提升其对代码的区分能力。

    

    自动国际疾病分类（ICD）编码需要在常见代码上的精确性与对罕见及未见代码的覆盖率之间取得平衡。有监督的判别式分类器在高频代码上表现良好，但无法预测训练集之外的代码；而大语言模型（LLM）流水线可以从更广泛的代码书中进行检索，但成本更高，且在常见代码上的精确度较低。我们研究混合系统是否能解决这一权衡问题。我们构建了一个两阶段混合系统，并将其作为诊断工具，以找出该流水线在何处失败以及为何失败。在MIMIC-III和MIMIC-IV数据集上的Oracle消融实验表明，LLM波段验证器是主要瓶颈。在不同提示词下，被接受的波段代码在MIMIC-III上的精确度始终停留在0.22至0.25之间，接近0.19的基础比率：提示词只是在错误接受与错误拒绝之间移动权衡关系，而没有改善区分能力。十种提示词变体以及六倍规模的验证器都无法解决这一问题。

    arXiv:2612.23415v1 Announce Type: new  Abstract: Automated International Classification of Diseases (ICD) coding balances precision on common codes with coverage of rare and unseen codes. Supervised discriminative classifiers perform well on frequent codes but cannot predict codes outside their training set, whereas large language model (LLM) pipelines can retrieve from a broader codebook but are more expensive and less precise on common codes. We investigate whether a hybrid system resolves this trade-off. We build a two-stage hybrid and use it as a diagnostic instrument to find where the pipeline fails, and why. Oracle ablations on MIMIC-III and MIMIC-IV identify the LLM band verifier as the main bottleneck. Across prompts, the precision of accepted band codes stays at 0.22 to -.25 on MIMIC-III, near the 0.19 base rate: prompts shift the trade-off between false accepts and false rejects without improving separation. Ten prompt variants and a six-fold larger verifier do not fix it in 
    
[^100]: PhysAgentGym：用于训练小型代码推理智能体的物理定律验证器

    PhysAgentGym: Physical-Law Verifiers for Training Small Code-Reasoning Agents

    [https://arxiv.org/abs/2612.23406](https://arxiv.org/abs/2612.23406)

    提出了PhysAgentGym，利用封闭形式的经典力学物理定律本身作为无需标注的自动验证器来评分语言模型生成的物理模拟轨迹，从而以零人工成本训练小型代码推理智能体。

    

    摘要：从轨迹采样中训练的代码推理智能体依赖于各类验证器，例如专家标注、手工编写的单元测试或学习到的奖励模型，每种验证器在每个新领域都需要投入人力。然而，在由封闭形式物理定律支配的领域中，这些定律本身能否充当自动验证器仍不明确。我们提出PhysAgentGym，这是一个面向质点经典力学的智能体代码执行训练场，其中语言模型编写Python程序来模拟物理场景，基于规则的验证器则将自然语言标准编译为对所输出轨迹的检查。由于物理定律本身提供了真值，且无论是智能体还是验证器都不读取精确解，因此所得分数无需任何标注；对这些保留精确解的审计表明，来自Claude Sonnet 4.5、Claude Opus 4.8、GPT-5以及我们训练的7B模型的每一个高分测试轨迹都与精确解相符。

    arXiv:2612.23406v1 Announce Type: cross  Abstract: Code-reasoning agents trained from rollouts rely on verifiers, such as expert annotation, hand-written unit tests, or learned reward models, each of which needs human effort for every new domain. However, in domains governed by closed-form physical laws, whether the laws themselves can serve as automatic verifiers remains unclear. We propose PhysAgentGym, an agentic code-execution gym for classical mechanics of point masses, in which a language model writes a Python program that simulates a physics scenario and a rule-based verifier compiles natural-language standards into checks on the emitted trajectory. The scores are annotation-free, since physical laws supply the ground truth and neither the agent nor the verifier reads the exact solution, and an audit against these withheld solutions shows that every highly scored test trajectory from Claude Sonnet 4.5, Claude Opus 4.8, GPT-5, and our trained 7B model matches its exact solution. 
    
[^101]: 全局几何掩盖局部冲突：持续学习下偏好漂移的坐标级控制

    Global Geometry Hides Local Conflict: Coordinate-Level Control of Preference Drift Under Continual Learning

    [https://arxiv.org/abs/2612.23314](https://arxiv.org/abs/2612.23314)

    该论文提出“坐标消减”方法，通过移除与偏好控制梯度同号的更新分量、将更新投影到无偏好损害的坐标锥上，从而在持续学习过程中有效抑制偏好漂移，并在 Qwen3 模型上显著优于基于全局范数或内积的几何控制方法。

    

    后续的后训练可以改变语言模型已学到的偏好，但现有的几何控制方法通常仅通过全局范数或内积来概括干扰。我们检验了这种聚合是否掩盖了实际更新中与偏好相冲突的结构。从偏好微调后的 Qwen3-8B 和 Qwen3-14B LoRA 适配器出发，我们进行了六个阶段的良性网络文本学习或冲突性被拒回答训练。在每个阶段，我们将一个不相交的偏好控制梯度 $g$ 与原始更新 $u$ 进行比较。所提出的“坐标消减”方法移除满足 $g_i u_i>0$ 的坐标，将 $u$ 投影到坐标级一阶偏好损失贡献非正的锥上。在七个配对的 Qwen3-8B 随机种子上，该方法在良性学习下将留出集偏好准确率提升 6.07 个百分点，在冲突训练下提升 4.22 个百分点，经 Holm 校正后优于全局投影方法和无约束学习。一个保持方向的范数匹配对照……（摘要在此处被截断）

    arXiv:2612.23314v1 Announce Type: cross  Abstract: Later post-training can change a language model's learned preferences, but geometric controls typically summarize interference through a global norm or inner product. We test whether aggregation hides preference-conflicting structure in realized updates. Starting from preference-tuned Qwen3-8B and Qwen3-14B LoRA adapters, we run six phases of benign web-text learning or conflicting rejected-response training. At each phase, a disjoint preference-control gradient $g$ is compared with the raw update $u$. Coordinate Mortality removes coordinates satisfying $g_i u_i>0$, projecting $u$ onto the cone of non-positive coordinatewise first-order preference-loss contributions. On seven paired Qwen3-8B seeds, it improves held-out preference accuracy by 6.07 percentage points under benign learning and 4.22 under conflict, exceeding Global Projection and unconstrained learning after Holm correction. A direction-preserving Norm-Matched control match
    
[^102]: 面向预训练语言模型的元学习适配方法

    Meta-Learning Adaptations for Pretrained Language Models

    [https://arxiv.org/abs/2612.23287](https://arxiv.org/abs/2612.23287)

    该论文提出“经验更新器”，通过元学习预测每个示例对冻结语言模型某一层的更新方式，使模型仅需一次示例学习即可对新样本进行分类，在53个公开任务上比提示方法提升了4.7个百分点，并警示了统一更新策略在不同任务上的泛化风险。

    

    语言模型能否仅通过示例学习一次分类任务，然后在分类新样本时无需再次读取这些示例？我们训练了“经验更新器”，一个拥有790万参数的网络，用于预测每个示例应如何改变冻结语言模型的某一层。岭回归将这些预测合并为单次更新。在每个任务32个示例的条件下，更新后的模型在53个公开任务上达到74.9%的准确率，比提示方法提升了4.7个百分点（95%区间为0.8至8.7）。基于同一层特征的线性分类器可达到77.8%的准确率，但在标签被破坏时其准确率下降幅度更大。在一个私有的费用分类任务上，默认更新在两个时间段内反而降低了准确率，这表明对所有任务使用同一种更新强度的做法存在风险。

    arXiv:2612.23287v1 Announce Type: cross  Abstract: Can a language model learn a classification task from examples once and then classify new cases without reading those examples again? We train the Experience Updater, a 7.9-million-parameter network that predicts how each example should change one layer of a frozen language model. Ridge regression combines these predictions into a single update. With 32 examples per task, the updated model reaches 74.9% accuracy across 53 public tasks, a gain of 4.7 percentage points over prompting (95% interval 0.8 to 8.7). A linear classifier on features from the same layer reaches 77.8%, although it loses more accuracy when we corrupt the labels. On a private expense classification task, the default update reduces accuracy in two time periods, showing the risk of using one strength for every task.
    
[^103]: 一个基于争议解决的长程推理基准测试

    A Benchmark for Long-Horizon Reasoning with Dispute Resolution

    [https://arxiv.org/abs/2612.23283](https://arxiv.org/abs/2612.23283)

    该论文提出了一个基于真实世界争议解决案例的长程法律推理基准数据集，通过专家标注与合成扩充构建，并制定了涵盖事实准确性、法律相关性、推理质量等十项专家标准，用于评估LLM在开放式法律研究任务中的执行质量。

    

    arXiv:2612.23283v1 公告类型：新论文 摘要：将大型语言模型（LLM）应用于法律领域具有重要的社会意义。虽然法律是一个能够从LLM最新进展中显著受益的领域，但评估这些系统仍然是一个悬而未决的挑战，其核心在于衡量法律推理能力，因为法律推理对法律任务具有内在的重要性。在本文中，我们引入了新的数据集，用于评估以真实世界争议及其解决方案为基础的开放式、长程法律研究任务的执行质量。该数据集以专家撰写的标注作为种子，然后通过法律上等价但语义不同的变体进行合成扩充。我们提出了十项由专家指导制定的标准，用于刻画高质量的法律答案，涵盖事实准确性、法律相关性、推理质量、引用支持和实用价值等维度。我们构建了测试数据集并对其进行合成扩充

    arXiv:2612.23283v1 Announce Type: new  Abstract: Applying large language models (LLMs) to legal applications has significant social implications. While law is a domain that could significantly benefit from recent advances in LLMs, evaluating these systems remains an open challenge, at the core to which is measuring proficiency in legal reasoning, due to its inherent importance for legal tasks. In this paper, we introduce new datasets for evaluating the quality of execution in open-ended, long-horizon legal research tasks grounded in real-world disputes and their resolutions. This dataset is seeded with expert-written annotations, then synthetically augmented through legally equivalent but semantically distinct variations. We propose ten expert-informed criteria that characterize a high-quality legal answer, covering dimensions such as factual accuracy, legal relevance, reasoning quality, citation support, and practical usefulness. We develop test datasets and synthetically expand them 
    
[^104]: 验证、诊断、提炼：以意义为先的大模型文本简化评估，助力无障碍心理社会咨询

    Validate, Diagnose, Distill: Meaning-First Evaluation of LLM Text Simplification for Accessible Psychosocial Counselling

    [https://arxiv.org/abs/2612.23275](https://arxiv.org/abs/2612.23275)

    该论文提出以意义为先的评估方法，发现大模型评判者因偏好简洁性而打分更高的文本简化反而丢失更多治疗含义，并通过验证-诊断-提炼三阶段研究为无障碍心理咨询场景构建了更可靠的意义保留评估框架。

    

    对于有认知或语言障碍的读者而言，基于文本的心理社会咨询往往以难以理解的复杂德语书写。因此，我们的移动咨询应用可按需将咨询师的消息转换为简化语言。这一场景至关重要，因为简化错误可能会扭曲治疗含义。我们针对该场景开展了一项三阶段研究（验证、诊断、提炼），并表明大模型评判者评分更高的简化版本往往丢失更多意义。验证：对照1,465条人工评分，使用领域简明语言规则进行提示的成对大模型评判者达到了与受训评分员相当的相关性，并且对位置偏差和自我偏好具有鲁棒性。诊断：由该评判者构建的“批评-改进”循环在对决中获胜。但该评判标准更偏好简洁性而非意义保留，而在心理咨询中，遗漏的内容可能对读者完全不可见。当我们以意义为先进行评分时，（原文在此处截断）

    arXiv:2612.23275v1 Announce Type: cross  Abstract: For readers with cognitive or language impairments, text-based psychosocial counselling is often written in inaccessibly complex German. Our mobile counselling app therefore translates counsellor messages into simplified language on demand. The scenario is critical because a simplification error can distort therapeutic meaning. We present a three-stage study (validate, diagnose, distill) of this setting and show that the simplifications that an LLM judge scores better often lose more meaning. Validate: against 1,465 human ratings, a pairwise LLM judge prompted with the domain's plain-language rules reaches the correlation of trained raters and is robust to position bias and self-preference. Diagnose: a critic-refine loop (the loop) built from this judge wins its duels. But the criterion favours simplicity over meaning preservation, and in counselling an omission may remain invisible to the reader. When we score meaning first, the verdi
    
[^105]: 敏感性不是一个主题：一个主题去相关的阿拉伯语-英语提示词数据泄露防护基准及其仍然存在的捷径

    Sensitivity Is Not a Topic: A Topic-Decorrelated Arabic-English Benchmark for Prompt Data-Leakage Guardrails and the Shortcut It Still Contains

    [https://arxiv.org/abs/2612.23242](https://arxiv.org/abs/2612.23242)

    该论文构建了一个主题与敏感性级别完全去相关的阿拉伯语-英语多语言形态提示词数据泄露防护基准（4,600条），证明主题不能作为判断文本敏感性的捷径，并发现现有PII工具难以区分敏感与非敏感提示词。

    

    员工会将业务文本粘贴到云端语言模型中，而这类文本的敏感性是由组织政策所指定的级别，并不是一种模式可以匹配的数据类型。本文提出了一个包含4,600条合成提示词的基准，涵盖现代标准阿拉伯语、伊拉克方言、阿拉伯语拉丁字母转写、混合文字和英语。在该基准中，石油公司参考政策中的每个主题都出现在每个敏感性级别上，因此主题不携带任何关于级别的信息（TopicLeak = 0.025，即该设计的结构性下限）。两名外部标注者未能就基准达成一致（Cohen's kappa = 0.251）；两位专家作者在二元决策上达成了一致（kappa = 0.721），但在四个级别划分上未能一致（kappa = 0.403），他们对460条提示词的裁定标签被作为参考标准。结果表明，现成的PII工具无法将敏感提示词与非敏感提示词区分开（Presidio将85%的非敏感…）

    arXiv:2612.23242v1 Announce Type: cross  Abstract: Employees paste operational text into cloud language models, and the sensitivity of such text is a level assigned by the policy of the organization, not a data type that a pattern can match. This paper presents a benchmark of 4,600 synthetic prompts in Modern Standard Arabic, Iraqi dialect, Arabizi, mixed script and English. In this benchmark, every topic of a reference policy for an oil company appears at every sensitivity level, so the topic carries no information about the level (TopicLeak = 0.025, the structural floor of the design). Two external annotators failed to agree on the benchmark (Cohen's kappa = 0.251). Two expert authors agreed on the binary decision (kappa = 0.721) but not on the four levels (kappa = 0.403), and their adjudicated labels on 460 prompts are the reference. The results show that off-the-shelf PII tools do not separate the sensitive prompts from the non-sensitive ones (Presidio flags 85% of the non-sensitiv
    
[^106]: SoloSpec：将任意大语言模型变成其自身的扩散草稿器

    SoloSpec: Turning Any LLM into Its Own Diffusion Drafter

    [https://arxiv.org/abs/2612.23239](https://arxiv.org/abs/2612.23239)

    SoloSpec 通过仅在注意力层上训练一个 LoRA，让冻结的自回归大语言模型无需独立草稿模型即可自草拟（开启 LoRA 时双向一次前向生成草稿块）并自验证（关闭 LoRA 时因果验证），同时借助预测传递、期望接受长度目标、LiteTree 树验证重打分、有损草拟和单次传播变体实现高效推测解码。

    

    我们证明了一个冻结的自回归（AR）模型可以充当其自身的推测解码草稿器。SoloSpec 仅在注意力层上训练一个 LoRA：启用它时，模型可在一次前向传播中双向草拟一个文本块；禁用它时，同一组权重以因果方式验证该块，从而保持输出分布不变。它不需要单独的草稿模型，也不需要额外的 KV 缓存（复用验证器的缓存），且所增加的参数量比已发布的外部草稿器最多少 19 倍。SoloSpec 引入了：（1）一种预测传递机制，用验证器在被拒绝 token 上的分布为每个草稿提供种子；（2）一种最大化期望接受长度的新训练目标；（3）LiteTree，一个在树验证中对草稿候选重新打分的可学习输出头；（4）在精确验证下的有损草拟（更低精度、更少专家、稀疏注意力）；（5）一种单次传播变体，可在一次前向传播中验证一个块的同时草拟下一个块。在七个稠密（模型的评测中……摘要在此处被截断）

    arXiv:2612.23239v1 Announce Type: cross  Abstract: We show that a frozen autoregressive (AR) model can serve as its own speculative drafter. SoloSpec trains only a LoRA on the attention layers: with it on, the model drafts a block bidirectionally in one forward pass; with it off, the same weights verify the block causally, preserving the output distribution. It needs no separate draft model, no extra KV cache (reuses from verifier), and adds up to 19x fewer parameters than released external drafters. SoloSpec introduces (1) a prediction carry that seeds each draft with the verifier's distributions on rejected tokens, (2) a new training objective that maximizes the expected accepted length, (3) LiteTree, a learned head that re-scores draft candidates for tree verification, (4) lossy drafting (lower precision, fewer experts, sparse attention) under exact verification, and (5) a one-pass variant that verifies one block while drafting the next in a single forward pass. Across seven dense, 
    
[^107]: CoCo-Alpha：面向Alpha挖掘的持续协同进化长程智能体在策略自蒸馏方法

    CoCo-Alpha: Continual Co-Evolving Long-Horizon Agentic On-Policy Self-Distillation for Alpha Mining

    [https://arxiv.org/abs/2612.23219](https://arxiv.org/abs/2612.23219)

    本文提出CoCo-Alpha框架，将Alpha挖掘建模为长程智能体任务，通过与股市交互对单个LLM智能体进行在策略自蒸馏训练，把经验内化到模型权重中，从而发现更持久有效的盈利Alpha因子。

    

    Alpha挖掘旨在从金融市场中发现有价值的预测信号，然而市场的高维度、时变波动性、厚尾分布以及低信噪比特性，使得找到在发现之后仍能持续有效的盈利Alpha变得极具挑战性。现有的基于大语言模型（LLM）的方法要么在多智能体框架中编排冻结的（通常是专有的）LLM，将经验积累在外部记忆中而非模型权重中；要么仅依靠稀疏的轨迹级奖励驱动的强化学习来训练单个智能体，这在长程交互中只能提供粗略的信用分配。我们提出CoCo-Alpha，这是一个持续协同进化框架，它将Alpha挖掘建模为具有部分可观测马尔可夫决策过程（POMDP）的长程智能体任务，并通过与股票市场的交互来训练单个LLM智能体。CoCo-Alpha让智能体分析和挖掘预测信号，并通过在策略自蒸馏将交互中获得的经验内化到模型权重中，实现能力的持续协同进化（注：原文摘要在此处截断，以上为可得部分的翻译）。

    arXiv:2612.23219v1 Announce Type: cross  Abstract: Alpha mining aims to discover valuable predictive signals from financial markets, yet the high dimensionality, time-varying volatility, heavy-tailed, and low signal-to-noise ratio of markets make it challenging to find profitable alphas that remain effective beyond the period in which they are discovered. Existing LLM-based methods either orchestrate frozen, typically proprietary LLMs in multi-agent frameworks, accumulating experience in external memory rather than in model weights, or train a single agent with reinforcement learning driven solely by sparse trajectory-level rewards, which provide only coarse credit assignment over long-horizon interactions. We propose CoCo-Alpha, a continual co-evolving framework that formulates alpha mining as a long-horizon agentic task with partially observable Markov decision processes and trains a single LLM agent through interaction with the stock markets. CoCo-Alpha lets the agent analyze and su
    
[^108]: 决策模型的提示词优化

    Prompt Optimization for Decision Models

    [https://arxiv.org/abs/2612.23206](https://arxiv.org/abs/2612.23206)

    该论文提出了一种将开源提示词优化器适配到决策模型场景的统一框架，把每个选项描述作为独立可优化字段进行系统性基准评估，结果表明优化器在手动撰写描述所带来的大幅提升基础上只能带来边际增益。

    

    决策模型是一类LLM API，它们接收一个选项列表（每个选项包含一个名称和一段简短描述），并为每个选项返回一个概率。在模型固定的情况下，选项文本是用户唯一可以修改的部分。我们展示了如何将开源的提示词优化器适配到这一场景，以及可以从它们那里期待什么。每个选项描述都成为其自身可优化的字段，决策模型本身作为评估指标，反馈指明所选选项与正确选项，文本规则通过代码进行检查，且所有方法共享相同的数据、数据划分和决策模型预算。在这一设置下，我们在五个包含60到199个选项的意图识别与工具选择数据集上运行了六个优化器（MIPROv2、GEPA、TextGrad、Trace/OptoPrime、ReAPO和FAPO），使用的是Jev 1.14，并在Banking77上额外运行了四个优化器。为每个选项撰写一句话描述比仅使用裸名称提升了3.5分。在此基础上，汇总5,035个保留测试样本的结果，各优化器带来的增益从+0.02（MIPROv2，它仅编辑指令）开始不等。

    arXiv:2612.23206v1 Announce Type: cross  Abstract: Decision models are LLM APIs that take a list of options, each a name and a short description, and return a probability for every option. With the model fixed, the option texts are what a user can change. We show how to adapt open prompt optimizers to this setting and what to expect from them. Each option description becomes its own optimizable field, the decision model becomes the metric, feedback names the chosen and the correct option, text rules are checked in code, and all methods share the same data, splits and decision-model budget. Under this setup we run six optimizers (MIPROv2, GEPA, TextGrad, Trace/OptoPrime, ReAPO and FAPO) on five intent and tool-selection datasets with 60 to 199 options, using Jev 1.14, and four more on Banking77. Writing one sentence per option gains +3.5 points over the bare names. On top of that, pooled over 5,035 held-out items, the optimizers add from +0.02 (MIPROv2, which edits only the instruction)
    
[^109]: CapabilityBench：一个面向具身智能体能力的持续生活基准测试

    CapabilityBench: A Persistent-Life Benchmark for Embodied Agent Capabilities

    [https://arxiv.org/abs/2612.23203](https://arxiv.org/abs/2612.23203)

    该论文提出了持续运行、世界自主演化的多天家庭仿真环境 LivingGrid，并据此构建了包含 23 个场景的终身基准 CapabilityBench，以评估具身智能体在长时程操作、跨时间记忆和动态适应等真实家庭部署所必需的核心能力。

    

    在真实家庭中部署由大语言模型（LLM）驱动的具身智能体，仅仅在干净初始状态的仿真环境中完成一次性指令是不够的：一个实用的家庭机器人必须记住之前发生的事情，对持续变化的周围世界做出反应，并在连续时间中的恰当时机采取行动。现有的具身基准很少对这些方面进行考察，它们将智能体置于静态环境中，每个任务都可以孤立求解，与之前的任何交互无关。为了弥补这一差距，我们提出了 LivingGrid——一个基于网格、跨越多天的家庭仿真器，其中世界通过自主动态和人类角色的日常活动而不断演化，在任何机器人任务之前、期间和之后都持续运行。在 LivingGrid 之上，我们构建了 CapabilityBench——一个终身基准，包含 23 个场景，涵盖真实部署所必需的四个能力集群：基础性的短时程与长时程操作、跨时间间隔的记忆、动态在线适应……

    arXiv:2612.23203v1 Announce Type: cross  Abstract: Deploying LLM-driven embodied agents in real homes requires more than following one-shot instructions in a clean-slate simulation: a useful household robot has to remember what happened earlier, react to a world that keeps changing around it, and act at the right moment in continuous time. Existing embodied benchmarks rarely stress these aspects, situating agents in static environments where each task is solvable in isolation, independent of any prior interaction. To close this gap, we introduce LivingGrid, a grid-based days-long household simulator in which the world evolves through autonomous dynamics and the daily routines of human agents, running before, during, and after any robot task. On top of LivingGrid we build CapabilityBench, a lifelong benchmark of 23 scenarios spanning four capability clusters essential for real deployment: Foundational short and long-horizon manipulation, Memory across temporal gaps, Dynamic online adapt
    
[^110]: PACE：面向智能体强化学习的基于执行反馈的进度感知课程学习

    PACE: Progress-Aware Curriculum from Execution Feedback for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2612.23090](https://arxiv.org/abs/2612.23090)

    PACE提出了一种基于执行反馈的进度感知课程学习框架，通过分层课程调度、技能条件化自蒸馏和错误发生率加权策略更新，智能地复用历史错误前上下文，从而降低大语言模型智能体强化学习的训练成本并提升学习效果。

    

    针对大语言模型智能体的强化学习成本高昂，因为轨迹收集需要反复的模型生成与环境交互。利用历史错误前上下文的部分回放可以避免重新生成前缀，并将探索集中在失败附近，但其分配必须考虑各失败模式的学习进展以及历史上下文与不断演进的策略之间相关性的变化。我们提出PACE（Progress-Aware Curriculum from Execution Feedback），一种基于执行反馈的进度感知课程学习方法，它结合了分层课程调度、技能条件化的在线自蒸馏以及错误发生率加权的策略更新。PACE维护一个按任务类型和诊断错误类型分组的错误前上下文池，然后优先选择近期诊断错误发生率下降幅度较大的类别。在每个选定的类别内，它倾向于选择前缀策略漂移较低、近期重用较少且预测熵差异较大的上下文。

    arXiv:2612.23090v1 Announce Type: new  Abstract: Reinforcement learning for LLM agents is costly because trajectory collection requires repeated model generation and environment interaction. Partial rollouts from historical pre-error contexts avoid regenerating prefixes and concentrate exploration near failures, but their allocation must account for learning progress across failure modes and the changing relevance of historical contexts to the evolving policy. We propose PACE, a Progress-Aware Curriculum from Execution Feedback that combines hierarchical curriculum scheduling, skill-conditioned on-policy self-distillation, and error-incidence-weighted policy updates. PACE maintains a pool of pre-error contexts grouped by task type and diagnosed error type, then prioritizes categories with larger recent reductions in diagnosed error incidence. Within each selected category, it favors contexts with lower prefix policy drift, less recent reuse, and larger predictive entropy differences re
    
[^111]: 无生成推理：基于冻结决策模型与符号控制器的约束求解

    Reasoning Without Generation: Constraint Solving with a Frozen Decision Model and a Symbolic Controller

    [https://arxiv.org/abs/2612.23085](https://arxiv.org/abs/2612.23085)

    该论文提出一种无需文本生成的推理框架，由冻结的4B决策模型提供校准判断、符号控制器负责状态管理与查询调度，成功解决了15/60个数独谜题，而传统生成式推理模型（如Qwen3-4B）则完全失败。

    

    大多数语言模型推理方法都是让模型生成文本。我们探究一个冻结的4B决策模型——它仅返回针对调用方所提供选项的校准概率分布、不生成任何文本——能在多大程度上解决多步骤约束问题。一个符号控制器负责维护状态、调度查询、锁定与擦除答案，但从不检查约束或移除选项；所有判断均来自模型本身。控制器确实会复述每个数独单元所包含的数字，而大部分性能提升依赖于这些单元列表。逐次求解的校准消除了标签先验，而置信度排序解码（借鉴掩码扩散模型的自适应去掩码调度）则锁定最有把握的答案并重新询问。在60个留出的9×9数独谜题上，该方法解决了15/60（95%置信区间16-37%），而单次预测方法以及在16k token预算下的Qwen3-4B推理模型（其大多数推理链都耗尽了预算）均未能解决任何谜题。

    arXiv:2612.23085v1 Announce Type: new  Abstract: Most language-model reasoning methods have the model write. We ask how far a frozen 4B decision model, which returns only a calibrated distribution over caller-supplied options and generates no text, can solve multi-step constraint problems. A symbolic controller owns the state, schedules queries, and locks and erases answers, but never checks a constraint or removes an option; every judgment comes from the model. It does restate the digits each Sudoku unit contains, and much of the gain depends on these unit lists. Per-solve calibration removes a label prior, and confidence-ordered decoding, masked diffusion's adaptive unmasking schedule, locks the surest answers and re-asks. On 60 held-out 9$\times$9 puzzles this solves 15/60 (95% CI 16-37%), while one-shot prediction and Qwen3-4B reasoning under a 16k-token budget, which most of its chains exhaust, solve none. The model made no errors on locked cells whose digit can be read off the un
    
[^112]: 面向移动端拼音输入的亚毫秒级因果Transformer重排序

    Sub-Millisecond Causal Transformer Reranking for Mobile Pinyin Input

    [https://arxiv.org/abs/2612.23074](https://arxiv.org/abs/2612.23074)

    该论文提出了一种基于C++17和ARM NEON的轻量级因果Transformer重排序器，通过log Z回归头替代全词表softmax、跨按键持久化KV状态以及将有界候选前缀树合并为单次INT8 GEMM计算，实现了移动端拼音输入每按键仅0.14毫秒中位延迟且神经堆内存仅338 KiB的高效部署。

    

    因果字符语言模型在解决拼音和九键T9输入中的同音字歧义问题上远优于n-gram回退表，但它们难以部署到移动键盘扩展中：通用神经运行时会分配数十兆字节的脏堆内存，而且在拥有10^4个字符的词表上对K个多字符候选进行打分时，大约一半时间消耗在输出softmax上，其余时间则用于对共享前缀重复进行投影计算。我们描述了一个基于只读mmap权重的独立C++17与ARM NEON重排序器，它以每按键0.14毫秒的中位延迟（端到端0.29毫秒）对候选池进行打分，仅使用338 KiB的神经堆内存。一个小型的log Z回归头用每字符一次量化行点积取代了覆盖整个词表的softmax；已提交的左上下文KV状态在按键之间持久保存；候选前缀则折叠成一个有界广度优先树，通过单次INT8 GEMM调用进行评估。（注：原文摘要在此处被截断）

    arXiv:2612.23074v1 Announce Type: cross  Abstract: Causal character language models resolve homophone ambiguity in Pinyin and 9-key T9 input much better than $n$-gram backoff tables, but they are difficult to deploy inside a mobile keyboard extension: general-purpose neural runtimes allocate tens of megabytes of dirty heap, and scoring $K$ multi-character candidates over a $10^4$-character vocabulary spends roughly half its time in the output softmax and the rest repeating projections over shared prefixes. We describe a standalone C++17 and ARM NEON reranker over read-only mmap weights that scores candidate pools in 0.14 ms median per-keystroke latency (0.29 ms end-to-end) using 338 KiB of neural heap. A small $\log Z$ regression head replaces the vocabulary-wide softmax with one quantized row dot product per character, while committed left-context KV states persist across keystrokes and candidate prefixes fold into a bounded breadth-first tree evaluated in one INT8 GEMM call. On a con
    
[^113]: 使用 Jev 进行网页抓取：基于结构化决策的混合式网页信息抽取

    Scraping with Jev: hybrid web extraction with structured decisions

    [https://arxiv.org/abs/2612.23053](https://arxiv.org/abs/2612.23053)

    提出一种混合式网页信息抽取框架：以结构化决策模型 Jev 的质量标志作为调度器，对“健康”页面使用经典的确定性包装器抽取、其余页面再回退到 LLM 抽取，从而在 SWDE 八个垂直领域上以远低于纯 LLM 方案的成本取得 0.709 的平均 F1。

    

    越来越多的生产级数据管道、检索系统和语言模型智能体依赖于从公共网页中抽取的结构化信息。目前主流的实现方式是对每个页面调用一次大语言模型（LLM）来生成带类型的记录，这相当于用推理负载替代了解析负载：成本随流量增长，输出在不同运行之间不一致，而且模型偶尔会输出源页面上并不存在的值。我们重新审视了经典的监督式包装器归纳方法，并将其与结构化决策模型 Jev 相结合，其类型化的质量标志不仅作为信号，更被用作调度器：被 Jev 标记为“健康”的页面由确定性抽取器返回结果，其余页面则交由 LLM 重新抽取。在涵盖 SWDE 全部八个垂直领域的 8,000 个留出测试页面上，这种调度式混合方法达到了平均每页 F1 值 0.709，而单独使用确定性抽取器仅为 0.591，单独使用零样本 gpt-4o-mini 仅为 0.556（在相同的……原文摘要至此截断）。

    arXiv:2612.23053v1 Announce Type: cross  Abstract: A growing fraction of production data pipelines, retrieval systems, and language-model agents depend on structured information extracted from the public web. The dominant implementation calls a large language model (LLM) once per page to produce typed records. This substitutes inference workload for parsing workload: cost scales with traffic, outputs vary across runs, and the model occasionally emits values absent from the source page. We revisit classical supervised wrapper induction and pair it with a structured decision model (Jev) whose typed quality flag is used not just as a signal but as a dispatcher: pages Jev marks "healthy" are returned by the deterministic extractor; the rest are re-extracted with an LLM. On 8,000 held-out pages across all eight SWDE verticals, the dispatched hybrid achieves mean per-page F1 of 0.709, versus 0.591 for the deterministic extractor alone and 0.556 for zero-shot gpt-4o-mini alone through the sam
    
[^114]: 基于自由文本预测患者报告结局量表（PROMs）评分的人工智能：基于EuroQol-5D-3L与Transformer模型的概念验证研究

    Artificial Intelligence for Predicting Patient Reported Outcome Measures (PROMs) Scores from Free Text: A Proof-of-Concept Study with the EuroQol-5D-3L and Transformer Models

    [https://arxiv.org/abs/2612.23052](https://arxiv.org/abs/2612.23052)

    该概念验证研究表明，经微调的Transformer模型（BERT、BioBERT、DistilBERT）能够从患者的自由文本叙述中预测EQ-5D-3L评分，并系统考察了样本量、叙述长度和数据增强对预测性能的影响。

    

    背景：患者报告结局量表（PROMs）通常使用标准化问卷，可能无法捕捉个体的健康体验。自然语言处理为从患者的自由文本叙述中预测PROM评分提供了机会，但其可行性和数据需求仍不确定。目的：评估基于Transformer的模型从患者叙述文本中预测EQ-5D-3L评分的能力，并考察样本量、叙述长度和数据增强的影响。方法：这项概念验证研究使用了覆盖全部243种EQ-5D-3L健康状态的合成患者叙述文本，对BERT、BioBERT和DistilBERT进行回归任务的微调，样本量为100-850条，叙述长度为100-1000词，并采用不同的数据增强条件。性能评估采用五折交叉验证以及由ChatGPT和DeepSeek生成的额外数据集。结果：所有模型均能预测EQ-5D-3L评分……（摘要在此处截断）

    arXiv:2612.23052v1 Announce Type: cross  Abstract: Background: Patient-reported outcome measures (PROMs) typically use standardized questionnaires that may not capture individual health experiences. Natural language processing offers opportunities to predict PROM scores from free-text patient narratives, but feasibility and data requirements remain uncertain. Objective: To evaluate transformer-based models for predicting EQ-5D-3L scores from patient narratives and examine the effects of sample size, narrative length, and data augmentation. Methods: This proof-of-concept study used synthetic patient narratives representing all 243 EQ-5D-3L health states. BERT, BioBERT, and DistilBERT were fine-tuned for regression using sample sizes of 100-850, narrative lengths of 100-1000 words, and different augmentation conditions. Performance was evaluated using fivefold cross-validation and additional datasets generated by ChatGPT and DeepSeek. Results: All models predicted EQ-5D-3L scores across 
    
[^115]: 具有可审计人类在环控制的自进化LLM咨询智能体

    Self-Evolving LLM Counseling Agents with Auditable Human-in-the-Loop Control

    [https://arxiv.org/abs/2612.23032](https://arxiv.org/abs/2612.23032)

    本文提出一种可审计的人类在环自进化循环，用于LLM就业咨询智能体：由AI助手起草修订指令、模拟客户对话测试、盲评LLM裁判依据事先声明的决策规则自动采纳改进，同时人类评审员掌控修订方向、管理层保留发布权。

    

    大型语言模型（LLM）智能体在面向客户的服务中应当在不损害已有有效成果的前提下持续改进，然而频繁的修订和不断变化的评估标准使得变更难以追溯。本文为LLM咨询智能体提出了一种受控的自进化循环，并将其应用于韩国某人工智能（AI）服务的五名就业咨询师。在每个循环中，AI编程助手起草修订后的咨询师指令；模拟客户分别与基线版本和修订版本进行对话；一个盲评的LLM裁判（在后期运行中辅以代码检查）对对话进行评分；只有当修订通过每次运行前事先声明的决策规则时，修订才会被自动采纳。变更先单独测试，再组合测试，最后打包为整体重新设计方案。人类评审员负责设定修订方向并阅读对话内容，发布决策权则保留给管理层。共进行了42次运行，主要比较在统一评分标准下由（摘要在此处截断）

    arXiv:2612.23032v1 Announce Type: cross  Abstract: Large language model (LLM) agents in client-facing services should improve without regressing on what already works, yet frequent revisions and shifting evaluation criteria make changes hard to trace. This paper presents a controlled self-evolution loop for LLM counseling agents and applies it to five employment counselors of a Korean artificial intelligence (AI) service. In each cycle, an AI coding assistant drafts revised counselor instructions; simulated clients converse with baseline and revised versions; a blind LLM judge, supplemented by code checks in later runs, scores the dialogues; and the revision is promoted automatically only if it passes decision rules stated before each run. Changes were tested singly, combined, then bundled into redesigns. Human reviewers set the direction of revisions and read the dialogues, and release is reserved for management. Forty-two runs, with the main comparisons re-judged under one rubric by 
    
[^116]: AudioLoop：程序引导的长语音迭代推理

    AudioLoop: Program-Guided Iterative Reasoning Over Long-Form Speech

    [https://arxiv.org/abs/2612.23024](https://arxiv.org/abs/2612.23024)

    AudioLoop提出了一种任务条件化、程序引导的框架，通过根语言模型编写代码对长语音进行分割、调用局部音频/文本子模型并在持久执行环境中积累证据，相比单次全上下文推理，该方法在多跳推理上具有竞争力，在韵律轨迹估计上显著更强。

    

    当前的音频-语言模型（ALMs）在处理长语音时性能会下降，即使录音在名义上能够放入其上下文窗口。我们提出了AudioLoop，这是一个任务条件化、程序引导的框架，其中根语言模型编写代码来分割录音、调用局部化的音频或文本子模型，并在持久化的执行环境中积累证据。在多跳辩论问答、矛盾检测、韵律轨迹估计和开放域语音问答等任务上，我们比较了记忆持久性、分割策略和输入模态。持久化和上下文感知的配置优于无状态的统一处理，当任务依赖于韵律而非词汇内容时，直接的音频推理最有价值。与单次全上下文推理相比，结构化迭代处理在多跳推理上具有竞争力，在韵律轨迹估计上则显著更强。

    arXiv:2612.23024v1 Announce Type: cross  Abstract: Current audio-language models (ALMs) degrade on long-form speech even when recordings nominally fit their context windows. We introduce AudioLoop, a task-conditioned, program-guided framework in which a root language model writes code to segment a recording, invoke localized audio or text sub-models, and accumulate evidence in a persistent execution environment. Across multi-hop debate question answering, contradiction detection, prosody trajectory estimation, and open-domain speech question answering, we compare memory persistence, segmentation strategy, and input modality. Persistent and context-aware configurations outperform stateless uniform processing, and direct audio reasoning is most valuable when the task depends on prosody rather than lexical content. Compared with single-pass full-context inference, structured iterative processing is competitive on multi-hop reasoning and substantially stronger on prosody trajectory estimat
    
[^117]: 大语言模型的社会心智：大语言模型的心理测量与决策偏差画像

    The Social Mind of LLMs: Psychometric and Decision Bias Profiling of Large Language Models

    [https://arxiv.org/abs/2612.23021](https://arxiv.org/abs/2612.23021)

    本研究通过对Llama、GPT和DeepSeek三个大语言模型进行100次重复运行的多语言、多文化、多角色心理测量评估及模拟招聘实验，发现LLMs的显性问卷得分无法再现人类潜在心理结构，揭示了对AI进行“心理测量画像”的局限性及其内隐决策偏差。

    

    随着人工智能心理测量学的兴起，人类心理量表被越来越多地应用于大语言模型（LLMs）。本研究考察大语言模型中显性问卷得分是否反映类人的潜在心理结构，并能否预测内隐决策偏差。研究对三个大语言模型（Llama、GPT和DeepSeek）进行了100次重复运行评估。显性测量工具包括大五人格量表、矛盾性别歧视量表，以及针对移民的经典与现代偏见量表。提示词在语言（英语 vs. 葡萄牙语）、文化背景（爱尔兰 vs. 巴西）和角色设定（中性、特权、边缘化）三个维度上变化。内隐偏见则通过六种职业的模拟招聘决策来测量，候选人在性别、社会经济背景和移民身份上存在差异。在标准效度检验（验证性因子分析、法则网络）下，大语言模型未能再现人类的潜在心理结构。

    arXiv:2612.23021v1 Announce Type: cross  Abstract: As AI psychometrics expands, human psychological inventories are increasingly applied to Large Language Models (LLMs). This study examines whether explicit questionnaire scores in LLMs reflect human-like latent psychological structures and predict implicit decision biases. Three LLMs (Llama, GPT, and DeepSeek) were evaluated across 100 repeated runs. Explicit measures used were the Big Five Inventory, the Ambivalent Sexism Inventory, and classical and modern prejudice scales toward immigrants. Prompts varied by language (English vs. Portuguese), cultural context (Ireland vs. Brazil), and persona framing (neutral, privileged, marginalized). Implicit bias was measured via simulated hiring decisions across six occupations, with candidates differing in gender, socioeconomic background, and migration status. LLMs did not reproduce human latent psychological constructs under standard validity (confirmatory factor analysis, nomological networ
    
[^118]: 大语言模型测试时计算的帕累托前沿：令牌预算下的自适应采样与投票

    Pareto Frontier of LLM Test-Time Compute: Adaptive Rollouts and Voting Under Token Budgets

    [https://arxiv.org/abs/2612.23018](https://arxiv.org/abs/2612.23018)

    该论文发现在固定令牌预算下，测试时计算的最优策略不仅是自适应调整每个查询的采样次数，投票规则本身也应随查询自适应选择——常用投票规则可统一为玻尔兹曼加权投票族的特例，从而在成本与准确率的权衡中逼近帕累托前沿。

    

    大语言模型通过生成多次采样并对这些答案进行聚合来提升测试时的准确率。由于生成额外的采样会消耗更多令牌，测试时计算面临根本性的成本-准确率权衡，这自然引出了一个核心问题：在固定的令牌预算下，应如何分配预算以最大化准确率？现有方法通常只针对每个查询自适应地调整采样数量，而保持投票规则固定，即用于将生成的采样聚合为最终答案的规则保持不变。然而，不同的投票规则可能有利于不同的查询，并导致不同的准确率上限，因此我们证明投票规则本身也应当在不同查询之间进行自适应调整。特别地，常用的固定投票规则（如自洽性方法和best-of-$n$）实际上是统一的玻尔兹曼加权投票族的特例，该投票族由标量 $\tau \geq 0$ 参数化。因此，我们构建了一个依赖查询的自适应联合选择方法……（摘要在此处截断）

    arXiv:2612.23018v1 Announce Type: cross  Abstract: Large language models improve test-time accuracy by generating multiple rollouts and aggregating these answers. As generating additional rollouts consumes more tokens, test-time compute faces a fundamental cost-accuracy trade-off, naturally raising the question: given a fixed token budget, how to allocate the budget to maximize accuracy? Existing approaches typically adapt the number of rollouts for each query while keeping the voting rule fixed, i.e., the rule used to aggregate the generated rollouts into a final answer. As different voting rules can favor different queries and induce different accuracy ceilings, we show that the voting rule itself should also adapt across queries. In particular, commonly used fixed voting rules such as self-consistency and best-of-$n$ are special cases of a unified Boltzmann-weighted vote family, parameterized by a scalar $\tau \geq 0$. We therefore formulate an adaptive query-dependent choice of joi
    
[^119]: 思维链依赖性并不能保证可监控性

    Chain-of-Thought Reliance does not Guarantee Monitorability

    [https://arxiv.org/abs/2612.22997](https://arxiv.org/abs/2612.22997)

    本文首次系统实证研究发现，提高任务难度和思维链依赖性并不能保证模型的可监控性，在某些情况下甚至会使其降低多达30个百分点。

    

    思维链可监控性是指监控者能够判断模型是否正在采取不良行为的能力。该领域一个普遍的假设是：模型在处理困难任务时更易于被监控。因为仅仅提高任务难度会增加模型对思维链的依赖，而这反过来使思维链更可被监控——因为此时思维链无法被用于事后合理化。我们发现这种乐观的观点在实践中往往并不成立。本文首次对可监控性如何随任务难度和思维链依赖性变化进行了系统的实证研究。在基于提示的可监控性评估中（即监控模型是否使用了带有偏置性的输入特征），增加思维链依赖性并不能提高可监控性，甚至可能使其降低多达30个百分点。在某些设置中，这种下降与模型为更困难的任务生成更长的思维链相关；针对此，我们提出了一个简单的截断启发式方法。

    arXiv:2612.22997v1 Announce Type: new  Abstract: A prevailing hypothesis in chain-of-thought (CoT) monitorability, the ability of a monitor to determine whether a model is taking an undesirable action, is that models are more monitorable when working on difficult tasks. Simply increasing task difficulty increases a model's reliance on its CoT, which in turn makes the CoT more monitorable because it cannot be used for post-hoc rationalization. We find that this optimistic view often does not play out in practice. This paper presents the first systematic, empirical study of how monitorability varies with task difficulty and CoT reliance. In hint-based monitorability evaluations, which monitor for a model's usage of a biasing input feature, increasing CoT reliance does not improve monitorability, and can even reduce it by up to 30 percentage points. In some settings, this decrease is correlated with models generating longer CoTs for more difficult tasks; we propose a simple truncation heu
    
[^120]: 超越完成任务本身：解耦智能体的任务成果与其感知和行动方式

    Beyond Getting It Done: Decoupling What Agents Achieve from How They See and Act

    [https://arxiv.org/abs/2612.22981](https://arxiv.org/abs/2612.22981)

    ScreenPlay基准通过在截图GUI界面与文本符号界面上运行相同的游戏任务，证明智能体的任务求解能力与界面交互能力可以解耦——更换界面会改变模型表现的排名。

    

    任务完成与基于视觉的界面控制是计算机使用智能体相关但不同的两个目标。当智能体在计算机任务上失败时，仅凭结果无法判断困难究竟在于求解任务本身还是在于与界面的交互。我们提出了ScreenPlay基准，包含来自六个原生开源游戏项目的90个任务，采用截图观察、键盘鼠标控制以及原生结果验证。对于其中45个任务，我们在保持初始场景、游戏规则和目标不变的前提下，额外提供了自然语言状态和有界符号动作。在五个被评估的模型中，改变界面会改变获胜者——尽管每个模型都有所提升。在45个配对任务上，GPT-6 Sol以84.4%的成绩领先GUI执行，但其提升后的文本得分86.7%在五个模型中排名最后；DeepSeek V4.1 Flash则从75.6%提升至95.6%，在文本模式中处于领先。这些整体提升也掩盖了……（原文摘要在此处截断）

    arXiv:2612.22981v1 Announce Type: new  Abstract: Task completion and visually grounded interface control are related but distinct objectives for computer-use agents. When an agent fails a computer task, the outcome alone does not reveal whether the difficulty lies in solving the task or interacting with its interface. We introduce ScreenPlay, a benchmark of 90 tasks from six native open-source game projects, with screenshot observations, keyboard-and-mouse control, and native outcome verification. For 45 tasks, we additionally provide natural-language states and bounded symbolic actions while preserving the initial scenarios, game rules, and goals. Across five evaluated models, changing the interface changes the winner---even though every model improves. On the 45 paired tasks, GPT-6 Sol leads GUI execution at 84.4\%, yet its improved text score of 86.7\% ranks last among the five models; DeepSeek V4.1 Flash rises from 75.6\% to lead in text at 95.6\%. These aggregate gains also concea
    
[^121]: LLM智能体中的重试安全性：模型是正确使用还是误用幂等键与记录查询？

    Retry Safety in LLM Agents: Do Models Use or Misuse Idempotency Keys and Record Lookups?

    [https://arxiv.org/abs/2612.22975](https://arxiv.org/abs/2612.22975)

    该论文提出SafeRetry-Bench基准，系统评估LLM智能体重试失败副作用操作的安全性，发现拥有完整记录查询能力的智能体极少造成重复执行，但仅有聚合信息时所有智能体都显著恶化，且95%的重复操作被误报为成功。

    

    当一个带有副作用的工具调用失败且结果未知时，盲目重试可能导致效果重复执行，而从不重试则会让工作无法完成。我们探究LLM智能体是否会利用API可以提供的三种手段：能够显示操作是否已发生的查询、可选的幂等键，以及错误信息。SafeRetry-Bench在三种后端语义上为30个任务配对了故障变体和控制变体，并改变查询是显示记录本身还是仅显示计数等聚合信息。在六种智能体配置共6,840次运行中，拥有记录查询能力的智能体很少造成重复操作（在错误信息模糊且无密钥的故障运行中仅占0-7%）。当只能获取聚合信息时，所有智能体的表现都变差：有些重新发送请求（不安全率高达70%），有些则停止操作（高达82%），而且95%造成重复执行的运行最终都报告为成功。另外两种手段未能弥补这一差距：错误信息只是用停止执行换取了避免重复，而在探索性分析中，幂等键仅在……（原文摘要至此截断）

    arXiv:2612.22975v1 Announce Type: cross  Abstract: When a side-effecting tool call fails with an unknown outcome, a blind retry can duplicate the effect, while never retrying leaves the work undone. We ask whether LLM agents use three levers an API can offer: a lookup that shows whether the operation happened, an optional idempotency key, and the error message. SafeRetry-Bench pairs fault and control variants of 30 tasks over three backend semantics, and varies whether the lookup shows the record itself or only an aggregate such as a count. Across 6,840 runs of six agent configurations, agents with a record lookup rarely duplicated (0-7% of fault runs with a vague error and no key). With only an aggregate, every agent got worse: some resent (up to 70% unsafe), others stopped (up to 82%), and 95% of the runs that duplicated ended with a success report. The other two levers did not close this gap: error messages traded duplicates for stops, and in exploratory analysis the key helped only
    
[^122]: SkillRefiner：基于历史智能体轨迹的离线技能精炼

    SkillRefiner: Offline Skill Refinement from Historical Agent Traces

    [https://arxiv.org/abs/2612.22969](https://arxiv.org/abs/2612.22969)

    SkillRefiner提出了一种无需重放环境的离线技能精炼方法，通过总结并聚类智能体的历史执行轨迹与结果，自动强化有效行为并修正失败模式，在电子表格操作、数学推理和生产级代码审查等任务上超越了LLM生成和人工编写的技能。

    

    技能（Skills）捕获了帮助智能体解决复杂任务的程序性知识。现有的技能精炼方法通过使用候选技能生成新的执行轨迹来改进这些指令，但当环境不可重放、或监督信息只能在部署后获取时，这种方法可能成本高昂或不切实际。我们提出了SkillRefiner，一种从历史执行轨迹和观察到的结果中对已部署智能体技能进行离线精炼的方法。SkillRefiner对长轨迹进行总结，将反复出现的行为和失败模式进行聚类，并从每个聚类中推导出有针对性的修改。成功的聚类用于强化有效行为，而失败的聚类则生成防护栏（guardrails）和程序性修正，这些修正会依据支持性证据进行校验。我们在电子表格操作、数学推理和生产级拉取请求审查等任务上评估了SkillRefiner。在所有设置中，SkillRefiner均优于大语言模型生成和人工编写的技能，同时使用……（摘要在此处截断）

    arXiv:2612.22969v1 Announce Type: new  Abstract: Skills capture procedural knowledge that helps agents solve complex tasks. Existing skill-refinement methods improve these instructions by generating new rollouts with candidate skills, which can be costly or impractical when environments are not replayable or supervision arrives only after deployment. We introduce SkillRefiner, an offline method that refines deployed agent skills from historical execution traces and observed outcomes. SkillRefiner summarizes long trajectories, clusters recurring behaviors and failure modes, and derives targeted edits from each cluster. Successful clusters reinforce effective behavior, while failure clusters produce guardrails and procedural corrections that are checked against supporting evidence. We evaluate SkillRefiner on spreadsheet manipulation, mathematical reasoning, and production pull-request review. SkillRefiner improves over both LLM- and human-authored skills across all settings while using 
    
[^123]: MIA：LLM推理引擎中运行时可重配置的模型内部状态访问

    MIA: Runtime-Reconfigurable Access to Model Internals in LLM Inference Engines

    [https://arxiv.org/abs/2612.22967](https://arxiv.org/abs/2612.22967)

    本文提出了MIA，一个原生vLLM服务器插件，通过调度器与信使的双组件架构，以接近原生的效率实现对LLM推理过程中模型内部状态的运行时读取与写入，克服了现有系统在吞吐量、写访问、模型支持或内部类型上的取舍限制。

    

    随着大语言模型（LLM）和智能体的部署日益广泛，运行时监控和干预变得越来越重要。这要求推理引擎能够在同一个批处理步骤中接受请求不同层、令牌和向量的多样化请求，同时满足延迟目标。然而，现有推理引擎主要针对高吞吐量文本生成进行优化，并未被设计为能够高效处理此类异构请求。最近的系统虽然缩小了这一差距，但都以牺牲吞吐量、写访问能力、模型支持范围或内部状态类型中的某一项为代价。因此，我们提出了MIA——一个面向原生vLLM服务器的插件，能够以接近原生的效率捕获和引导模型内部状态。MIA由两个主要部分组成：调度器和信使。在每一步之前，调度器根据批次决定每个请求应读取或写入的内容，并将该决策转化为路由条目。

    arXiv:2612.22967v1 Announce Type: cross  Abstract: As Large Language Models (LLMs) and agents see broader deployment, runtime-time monitoring and intervention become increasingly important. This requires an inference engine to accept diverse requests asking for different layers, tokens, and vectors within one batched step, while meeting the latency targets. However, existing inference engines, which are primarily optimized for high-throughput text generation, are not designed to handle such heterogeneous request efficiently. Recent systems narrow this gap, but each pays for it by trading either throughput, write access, model support, or internal types. Therefore, we present MIA, a plugin for native vLLM server that captures and steers model internals at near-native efficiency. MIA consists of two primary parts, a Scheduler and a Courier. Before each step, the Scheduler decides what each request should read or write based on the batch and turns that decision into a routing entry. The G
    
[^124]: 重新思考循环Transformer的深度：机制、能力与计算权衡

    Rethinking Depth in Looped Transformers: Mechanisms, Capabilities, and Computational Trade-offs

    [https://arxiv.org/abs/2612.21644](https://arxiv.org/abs/2612.21644)

    本文系统梳理了循环Transformer通过重复执行共享层块实现自适应计算深度的发展历程，并从保留与复用中间结果的角度考察架构和训练的作用，以回答模型能否在推理时通过更多次迭代解决比训练时更难的问题。

    

    不同输入进行预测所需的计算量可能相差很大，然而传统Transformer对每个token都经过相同数量的层进行处理。循环Transformer可以通过将共享的层块反复应用于不断演化的表示来改变其计算深度。本文梳理了循环Transformer的发展脉络——从机器翻译中关于权重共享和自适应计算的早期工作，到近来通过在推理时增加深度来提升推理能力的尝试。模型在什么条件下能够通过比训练时更多次地运行同一个层块来解决更难的问题？我们通过考察架构与训练如何塑造模型保留和复用中间结果的能力来探讨这一问题。在语言、视觉、多模态推理和具身控制等领域，我们比较了模型如何利用这些中间结果来检索相关事实、优化空间预测……

    arXiv:2612.21644v1 Announce Type: new  Abstract: The amount of computation needed to make a prediction can vary considerably across inputs, yet a conventional Transformer processes every token through the same number of layers. A looped Transformer can vary its computational depth by repeatedly applying a shared block of layers to an evolving representation. This paper traces the development of looped Transformers from early work on weight sharing and adaptive computation in machine translation to recent efforts to improve reasoning by increasing depth at inference time. Under what conditions can a model solve harder problems by running the same block more times than it did during training? We approach this question by examining how architecture and training shape the model's ability to retain and reuse intermediate results. Across language, vision, multimodal reasoning, and embodied control, we compare how models use these results to retrieve related facts, refine spatial predictions,
    
[^125]: CliGen：面向大语言模型语法约束生成的层间对比干预方法

    CliGen: Layer-Contrastive Intervention for Grammar-Constrained Generation of Large Language Models

    [https://arxiv.org/abs/2612.20920](https://arxiv.org/abs/2612.20920)

    该论文提出了一种无需训练的解码方法 CliGen，通过层间对比干预修正模型在语法合法分支之间的选择偏好，使语法约束生成的输出不仅满足语法规则，还能更好地符合任务目标。

    

    语法约束解码被广泛用于生成必须满足显式形式约束的结构化输出。然而，仅凭语法有效性并不能解决多个合法结构分支之间的语义竞争问题。标准的语法约束解码器主要通过剔除非法词元来保证有效性，但不会修正模型在剩余合法选项之间的偏好。因此，模型可能选择一个与任务不一致但语法上合法的分支，产生满足语法却无法完成任务的输出。为解决这一局限，我们提出了 CliGen（Layer-Contrastive Intervention for Grammar-Constrained Generation 的简称），这是一种无需训练的解码方法，用于改进语法约束生成中的分支选择。CliGen 将各层的合法词元预测聚合到语法诱导的动作空间中，动态选择中间……（原文摘要至此截断）

    arXiv:2612.20920v1 Announce Type: cross  Abstract: Grammar-constrained decoding is widely used to generate structured outputs that must satisfy explicit formal constraints. However, grammatical validity alone does not resolve semantic competition among multiple legal structural branches. Standard grammar-constrained decoders primarily enforce validity by eliminating invalid tokens, but do not revise the model's preferences among the remaining legal alternatives. Consequently, a model may select a task-inconsistent yet grammatically legal branch, producing an output that satisfies the grammar but fails the task. To address this limitation, we propose \emph{\textbf{CliGen}}, short for \emph{\textbf{Layer-Contrastive Intervention for Grammar-Constrained Generation}}, a training-free decoding method for improving branch selection in grammar-constrained generation. CliGen aggregates layer-wise legal-token predictions into a grammar-induced action space, dynamically selects the intermediate 
    
[^126]: HARVEST：利用已验证经验的类比救援实现语言智能体自训练

    HARVEST: Harnessing Analogical Rescue from Verified Experience for Self-Training Language Agents

    [https://arxiv.org/abs/2612.17878](https://arxiv.org/abs/2612.17878)

    HARVEST是一个自训练框架，当语言智能体在某些问题上失败时，通过类比其在其他问题上的已验证轨迹中的相似情况逐步引导智能体，从而为失败问题生成可验证的轨迹用于自训练。

    

    自训练通过在语言智能体自身的轨迹上进行微调来提升其能力。智能体无法解决的问题无法为自训练提供已验证的轨迹。现有方法通过从智能体失败轨迹中提取的额外引导来获得这些问题的已验证轨迹。然而，从失败轨迹中提取引导面临两个挑战：轨迹在哪里失败，以及如何纠正它。我们提出了HARVEST，这是一个自训练框架，通过类比智能体在其他问题上的已验证轨迹中的相似情况，来引导智能体解决每个失败的问题。在每次迭代中，智能体首先在没有引导的情况下尝试未解决的训练问题。对于仍然失败的问题，HARVEST执行类比救援：在每一步，它根据问题与之前（内容截断）的相似性，从其他问题的已验证轨迹中检索动作来引导智能体。

    arXiv:2612.17878v1 Announce Type: cross  Abstract: Self-training improves a language agent by fine-tuning it on its own trajectories. Questions that the agent fails to solve provide no verified trajectories for self-training. Existing methods obtain verified trajectories for these questions through additional guidance derived from the agent's failed trajectories. However, deriving guidance from failed trajectories faces two challenges: where a trajectory fails and how to correct it. We introduce HARVEST, a self-training framework that guides the agent on each failed question by analogy to similar situations in its verified trajectories on other questions. In each iteration, the agent first attempts the unsolved training questions without guidance. For the questions that it still fails, HARVEST performs analogical rescue: at every step, it guides the agent with actions retrieved from its verified trajectories on other questions, according to the similarity of the question, the previous 
    
[^127]: EfficientJev：基于二进制平衡排列的无数据类型化决策加速

    EfficientJev: Data-Free Typed Decision Acceleration with Binary Balanced Permutations

    [https://arxiv.org/abs/2612.17597](https://arxiv.org/abs/2612.17597)

    EfficientJev是一个无需数据、后训练或校准的类型化决策加速框架，仅用O(log K)个二进制平衡布局即可大幅消除选项顺序偏差，并结合跨布局KV复用和排列感知稀疏推理实现高效且准确的评分。

    

    类型化决策已成为大型语言模型智能体在动态变化环境中高效进行频繁决策的新方法。这种效率来源于基于预填充的快速选项评分，而非缓慢的生成过程，但这种评分在很大程度上受选项顺序偏差的影响。运行时排列通过对多个选项顺序（布局）的评分取平均来减少这种偏差误差。然而，其计算成本与布局数量成正比增长，对于K个选项最多可达K!，因此如何在保证准确性的同时实现高效仍是挑战。我们提出EfficientJev，一种新颖的无数据框架，无需后训练或校准即可加速类型化决策。EfficientJev引入了二进制平衡布局集合，仅需O(log K)个布局即可大幅减少顺序偏差。我们进一步通过跨布局KV复用来扩展该方法，从少量精确布局近似给定的布局集合，并提出排列感知稀疏推理……（摘要原文在此处截断）

    arXiv:2612.17597v1 Announce Type: new  Abstract: Typed decisions have emerged for large language model agents to make frequent decisions efficiently in dynamically changing contexts. This efficiency comes from fast prefill-based option scoring instead of slow generation, but the scoring is largely biased by the option order. Permutation at runtime reduces this bias error by averaging the scores over several option orders (Layouts). However, its computational cost grows in proportion to the number of Layouts, up to K! for K options, so making it efficient yet accurate remains a challenge. We introduce EfficientJev, a novel data-free framework that accelerates typed decisions without post-training or calibration. EfficientJev introduces the Binary Balanced Layout set that largely reduces the order bias with only O(log K) Layouts. We extend this approach with cross-Layout KV reuse, which approximates the given Layout set from a few exact Layouts, and propose permutation-aware sparse infer
    
[^128]: DSALT：具有自适应窗口与内容选择地标点的稀疏注意力

    DSALT: Sparse Attention with Adaptive Windows and Content-Selected Landmarks

    [https://arxiv.org/abs/2612.17467](https://arxiv.org/abs/2612.17467)

    提出DSALT动态稀疏注意力方法，让每个词元通过自行预测大小的局部窗口和基于范数评分选出的地标词元来计算注意力，将每词元成本从O(Ld)降至O((w+k)d)，同时保持每层注意力矩阵的Dobrushin系数ρ≥0.955，有效缓解稠密注意力导致的表示向平均值收缩问题。

    

    Softmax注意力从不赋予精确的零值，因此每个词元都会与之前所有词元混合，每一层都会将表示拉向一个共同的平均值。我们用每个注意力矩阵的Dobrushin系数ρ来衡量这种拉动效应（ρ<1表示该层发生收缩）：在我们训练的所有模型中，稠密注意力均发生收缩，且在最深层收缩最严重（48层的平均ρ=0.766±0.004）。为了在不丢失远距离上下文的情况下减少这种重叠，我们提出了DSALT（带地标词元的动态稀疏注意力）：每个词元关注一个由其自行预测大小的局部窗口，以及通过基于范数的评分选择出的少量远距离地标词元，每个词元的计算成本为O((w+k)d)而非O(Ld)。远距离词元仅在地标点上重叠，DSALT在所有模型的每一层都能保持ρ≥0.955。仅有高ρ并不能说明问题：滑动窗口的ρ=1，因为它从不关注远处。因此我们将远距离上下文替换为不相关的（摘要在此处截断）

    arXiv:2612.17467v1 Announce Type: new  Abstract: Softmax attention never assigns an exact zero, so every token mixes with every earlier one and each layer pulls representations toward a common average. We measure this pull with the Dobrushin coefficient $\rho$ of each attention matrix ($\rho<1$ means the layer contracts): dense attention contracts in every model we trained, most in the deepest (mean $\rho=0.766\pm0.004$ over 48 layers). To reduce this overlap without losing the distant context, we propose DSALT (Dynamic Sparse Attention with Landmark Tokens): each token attends to a local window whose size it predicts, plus a few distant landmark tokens chosen by a norm-based score, at a cost per token of $O((w+k)d)$ instead of $O(Ld)$. Distant tokens overlap only on the landmarks, and DSALT keeps $\rho\ge0.955$ in every layer of every model. A high $\rho$ alone proves little: a sliding window has $\rho=1$ because it never looks far. We thus replace the distant context with unrelated t
    
[^129]: SLEA：面向所有语言的共享局部性保持编辑

    SLEA: Shared Locality-Preserving Editing for All Languages

    [https://arxiv.org/abs/2612.16371](https://arxiv.org/abs/2612.16371)

    提出SLEA方法，通过每个事实仅使用一个共享键值目标（利用最大-最小二次规划构建共享键、以负对数似然和KL散度损失拟合共享目标值）并辅以邻体主体保护约束，在多语言知识编辑中同时提升编辑有效性和知识局部性，推动了帕累托前沿的前进。

    

    多语言知识编辑面临一个有效性-局部性权衡问题，许多先前的方法只是沿着这一权衡移动而非将其推进：要么在每个目标语言中都进行编辑以获得更高的语言层面有效性，但代价是需要多次写入并更多地扰动无关知识（更低的局部性）；要么只在一种语言（通常是英语）中编辑以获得更高的局部性，但在其他目标语言中的有效性较弱。在本文中，我们提出了SLEA（面向所有语言的共享局部性保持编辑），该方法通过为每个事实使用一个共享的键值目标来推动这一帕累托前沿前进，具体包括：（1）通过对语言特定激活分数进行最大-最小二次规划构建的共享键；（2）使用负对数似然和KL散度损失在目标语言之间拟合的共享目标值；（3）在相邻提示中选定位置施加零残差邻体主体保护约束以减少知识泄漏。在四个基础模型上（摘要在此处被截断）

    arXiv:2612.16371v1 Announce Type: new  Abstract: Multilingual knowledge editing faces an efficacy-locality tradeoff that many prior methods move along rather than push forward: either to edit in every target language for higher language-wise efficacy, costing multiple writes and perturbing unrelated knowledge more (lower locality); or to edit only in one language (often English) for higher locality, but having weaker efficacy in other target languages. In this paper, we propose SLEA (Shared Locality-preserving Editing for All languages), which pushes this Pareto frontier forward with one shared key-value target per fact, using: (1) a shared key constructed by a max-min quadratic program over language-specific firing scores; (2) a shared target value fitted across target languages using negative log-likelihood and KL-divergence losses; and (3) zero-residual neighbor-subject protection constraints at selected positions in neighboring prompts to reduce leakage. Across four base models (si
    
[^130]: 当风格压倒正确性：奖励模型中的事后正确性增强

    When Style Overrides Correctness: Post-Hoc Correctness Strengthening in Reward Models

    [https://arxiv.org/abs/2612.16238](https://arxiv.org/abs/2612.16238)

    提出两种无需访问奖励模型原始偏好数据或训练流程的事后干预方法（权重空间编辑与分数空间修正），利用可验证的正确性监督增强奖励模型对正确性的判断，防止风格特征压倒正确性。

    

    标量奖励模型（RM）会将正确性和风格等线索压缩为单一分数。当这些线索发生冲突时，风格可能会压倒正确性，导致不正确但表述精良的回答排在正确回答之前。现有的事后修正方法通常需要识别并抑制与偏见相关的信号，这可能破坏有用的偏好信息。我们转而采用可验证的正确性监督来增强正确性，而无需显式针对单个偏见特征。通过使用具有不同风格的受控回答变体，我们提出了两种事后干预方法，它们无需访问奖励模型原始的偏好数据或训练流程。权重空间编辑利用任务算术来重塑主干网络，同时在推理时保留原始的奖励头；分数空间修正则将基础奖励与在冻结隐层表示上训练的风格正则化线性探针相结合。在四个奖励模型上，我们的干预方法……

    arXiv:2612.16238v1 Announce Type: new  Abstract: Scalar reward models (RMs) compress cues, such as correctness and style, into a single score. When these cues conflict, style can override correctness, causing an incorrect but polished response to outrank a correct one. Existing post-hoc corrections often require identifying and suppressing bias-related signals, potentially disrupting useful preference information. We instead use verifiable correctness supervision to strengthen correctness without explicitly targeting individual bias features. Using controlled response variants with varying styles, we propose two post-hoc interventions requiring no access to the RM's original preference data or training pipeline. Weight-space editing uses task arithmetic to reshape the backbone while retaining the original reward head at inference; score-space correction combines the base reward with a style-regularized linear probe trained on frozen hidden representations. Across four RMs, our interven
    
[^131]: 渗透式引导：通过上下文隐式引导大语言模型行为

    Steering by Osmosis: Implicit LLM Behavior Steering through Context

    [https://arxiv.org/abs/2612.14954](https://arxiv.org/abs/2612.14954)

    该论文提出通过沿特质人格向量方向精心挑选通用数据中的上下文示例来隐式引导LLM行为，仅需5-10个语义上看似无关的示例即可显著改变模型行为特质，且不会被检测为引导指令。

    

    近期研究表明，训练数据可以在其显式内容之外影响大语言模型（LLM）的行为。我们研究来自通用数据中看似无关的上下文示例是否也能将LLM引导至目标行为特质。为验证这一点，我们通过贪婪地添加能使模型激活沿某一特质“人格向量”方向偏移的请求-响应示例来构建上下文，并考虑与已选示例之间的相互作用。在四个模型和四种特质（幻觉、邪恶、谄媚、幽默）上的实验表明，这些通常仅包含5-10个示例的上下文即可诱导强烈的行为转变。在16个实验设置中的15个里，我们的上下文优于随机选择、语义检索和逐例评分等基线方法，平均超过最强基线25.5分（0-100分制）。然而，这些上下文与目标特质的语义相似度很低，且不会被LLM评判者标记为行为引导指令。分析表明，其有效性来自于……

    arXiv:2612.14954v1 Announce Type: new  Abstract: Recent work shows that training data can affect the behavior of a large language model (LLM) beyond their explicit content. We study whether seemingly unrelated in-context examples from general-purpose data can similarly steer an LLM toward a target behavioral trait. To test this, we build contexts by greedily adding request-response examples that shift model activations along a trait's persona vector, accounting for interactions with those already chosen. Across four models and four traits (hallucination, evil, sycophancy, and humor), these contexts, typically 5-10 examples each, induce strong behavioral shifts. Our contexts outperform random, semantic-retrieval, and per-example scoring baselines in 15 of 16 settings, exceeding the strongest baseline by 25.5 points on average (0-100). Yet they show low semantic similarity to the trait and are not flagged as behavior steering instructions by an LLM judge. Analysis suggests that their eff
    
[^132]: 残差思维注入：重新思考软词元信号以增强大语言模型推理能力

    Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement

    [https://arxiv.org/abs/2612.14564](https://arxiv.org/abs/2612.14564)

    提出残差思维注入（RTI）这一免训练方法，通过将软词元与硬词元嵌入之间的不确定性差分注入 Transformer 残差流，有效保留并利用模型的不确定性信号来增强大语言模型的推理能力。

    

    自回归解码在每一步将软的下一词元分布坍缩为单个硬词元，不可逆地丢弃了模型对其他候选延续的不确定性。近期的免训练方法（如 Soft Thinking）通过用软混合 $\esoft$ 替换输入嵌入来重新注入这一信号，并采用基于熵的停止规则。我们将该混合的中心定位于已输出的词元嵌入，从而获得“不确定性差分” $\D = \esoft - \ehard$。我们提出的“残差思维注入”（RTI）方法在下一个解码步骤中，将 $\alpha\D$ 添加到第一个 Transformer 块的注意力后残差流中。该差分同时携带两种信息：一个方向性（从已确定的词元指向被抑制的备选词元）和一个自缩放的幅度。在以 argmax 为锚点的探测实验中，$\D$ 的范数与 top-K 熵呈相关性（在四种模型条件下 Pearson r=0.93–0.96）。

    arXiv:2612.14564v1 Announce Type: new  Abstract: Autoregressive decoding collapses the soft next-token distribution into a single hard token at every step, irreversibly discarding the model's uncertainty about alternative continuations. Recent training-free methods such as Soft Thinking re-inject this signal by replacing the \emph{input embedding} with a soft mixture $\esoft$ and use an entropy-based stopping rule. We center the mixture on the emitted embedding to obtain the \emph{uncertainty differential} $\D = \esoft - \ehard$. Our method, \textbf{Residual Thinking Injection} (\ours{}), adds $\alpha\D$ to the post-attention residual stream of the first transformer block on the next decoding step. The differential carries two components at once: a direction, pointing away from the committed token toward the suppressed alternatives, and a self-scaling magnitude. In argmax-anchored probes, $\dnorm$ correlates with top-$K$ entropy (Pearson $r{=}0.93$--$0.96$ across four model conditions)
    
[^133]: ALEX：通过复杂度感知路由与一致性驱动证据优化的自适应法律检索增强生成

    ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization

    [https://arxiv.org/abs/2612.14550](https://arxiv.org/abs/2612.14550)

    该论文提出ALEX框架，通过复杂度感知的动态工作流路由和一致性驱动的证据优化，解决了现有法律RAG系统推理深度不匹配和证据不连贯的问题。

    

    法律检索增强生成（RAG）已成为回答基于领域知识的法律问题的有效范式。然而，现有的法律RAG系统在两个方面仍存在局限：（i）推理遵循与查询无关的固定工作流程，导致推理深度与问题不匹配，损害了准确性与效率之间的权衡；（ii）检索仅根据查询与段落的相关性选择top-k段落，而未强制保证证据集合层面的连贯性，因此不连贯的证据可能会淹没并误导下游的法律推理。为了解决这些局限，我们提出了ALEX，一个将复杂度感知的工作流路由与一致性驱动的证据优化相统一的自适应法律执行框架。ALEX包括：（1）一个复杂度分类器，通过多指标评估和置信度驱动的伪标签将问题划分到三个复杂度级别；（2）一个动态路由机制，根据……将查询导向专门的推理工作流。

    arXiv:2612.14550v1 Announce Type: cross  Abstract: Legal retrieval-augmented generation (RAG) has become an effective paradigm for answering domain-grounded legal questions. However, existing legal RAG systems remain limited in two aspects: (i) reasoning follows a query-agnostic workflow, which results in mismatched reasoning depth and degrades the accuracy--efficiency trade-off; and (ii) retrieval selects top-k passages by query--passage relevance without enforcing set-level coherence, so incoherent evidence can overwhelm and mislead downstream legal reasoning. To address these limitations, we propose ALEX, an Adaptive Legal EXecutor framework that unifies complexity-aware workflow routing with coherence-driven evidence optimization. ALEX includes (1) a complexity classifier that assigns questions to three complexity levels via multi-metric assessment and confidence-driven pseudo-labeling, (2) a dynamic routing mechanism that directs queries to specialized reasoning workflows based on
    
[^134]: AfricanHealth Lingual：一个面向四种尼日利亚语言的546小时平行朗读式孕产妇与儿童健康语音语料库

    AfricanHealth Lingual: A 546-Hour Parallel Scripted Maternal and Child Health Speech Corpus for Four Nigerian Languages

    [https://arxiv.org/abs/2612.14539](https://arxiv.org/abs/2612.14539)

    本文发布了AfricanHealth Lingual，一个覆盖约鲁巴语、豪萨语、伊博语和尼日利亚皮钦语四种语言、总计546.59小时20万条语音的孕产妇与儿童健康平行朗读语音语料库，通过医生临床审查和统一四阶段平台流程保障了数据质量。

    

    我们推出了 AfricanHealth Lingual，这是一个针对孕产妇健康、儿童健康和疫苗接种交流的平行朗读语音语料库，涵盖四种尼日利亚语言：约鲁巴语、豪萨语、伊博语和尼日利亚皮钦语。该语料库包含来自233名说话者的200,000条语音，总计546.59小时的16 kHz单声道语音，每种语言均衡地包含50,000条语音（约436万个以空格分隔的词元）。经过去标识化处理的英语医疗文本来源于临床问题库、孕产妇健康指南、医学文献、电子病历和聊天机器人对话，这些文本由13位签约女医生和一个内部医生团队在十个工作日内完成了临床审查（140,085条候选文本；106,637条获批提示）。所有四个语言团队均遵循统一的四阶段平台工作流程（母语翻译、翻译校验、语音录制和录制校验），在保留母语正字法和声调符号的同时……

    arXiv:2612.14539v1 Announce Type: new  Abstract: We introduce AfricanHealth Lingual, a parallel scripted speech corpus for maternal health, child health, and vaccination communication in four Nigerian languages: Yoruba, Hausa, Igbo, and Nigerian Pidgin. The corpus comprises 200,000 utterances totaling 546.59 hours of 16 kHz mono speech from 233 speakers, balanced at 50,000 utterances per language (~4.36 million whitespace-delimited tokens). De-identified English healthcare texts from clinical question banks, maternal-health guidelines, medical literature, electronic medical records, and chatbot conversations were clinically reviewed by 13 contracted female physicians and an internal physician team over ten working days (140,085 candidates; 106,637 approved prompts). All four language teams followed a unified four-stage platform workflow (native translation, translation validation, speech recording, and recording validation), preserving native orthography and diacritic tone marks while 
    
[^135]: SRGuard：针对LLM智能体中间接提示注入的分步推理防护

    SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents

    [https://arxiv.org/abs/2612.12436](https://arxiv.org/abs/2612.12436)

    SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。

    

    间接提示注入（IPI）在工具响应中嵌入恶意指令，诱使大型语言模型（LLM）智能体发起未经授权的工具调用。现有防御方法要么留下较高的攻击成功率（ASR），要么以任务完成度显著下降为代价来阻止大多数攻击。我们提出了SRGuard，它通过引导式分步推理对每次工具调用得出判定结论。服务器预先填写的安全规则约束了推理空间，固定的溯源问题引导审计器追踪调用参数和触发词的来源，然后输出四级判定结论。由采用低秩适配（LoRA）微调的Qwen3-8B审计器与防御服务器共同构成SRGuard。在七个AgentDojo和AgentDyn测试集上，与11种基线防御方法相比，SRGuard在AgentDojo上的攻击成功率仅为0.8%至2.3%，在AgentDyn上为1.1%至3.5%，同时其任务完成度（Utility）超过了CaMeL、DRIFT和Progen。

    arXiv:2612.12436v1 Announce Type: cross  Abstract: Indirect prompt injection (IPI) embeds malicious instructions in tool responses and induces large language model (LLM) agents to issue unauthorized tool calls. Existing defenses either leave a high attack success rate (ASR) or block most attacks at the cost of a marked drop in task completion. We propose SRGuard, which derives the verdict on each tool call through guided step-by-step reasoning. Security rules prefilled by the server constrain the reasoning space, and fixed provenance questions guide the auditor in tracing the sources of the call arguments and trigger words before it outputs a four-level verdict. The auditor, Qwen3-8B fine-tuned with low-rank adaptation (LoRA), and a defense server together constitute SRGuard. On the seven AgentDojo and AgentDyn suites, against 11 baseline defenses, SRGuard reaches an ASR of 0.8% to 2.3% on AgentDojo and 1.1% to 3.5% on AgentDyn, where its Utility exceeds that of CaMeL, DRIFT and Progen
    
[^136]: AV-DuplexBench：全双工视听对话中交互动态的基准测试

    AV-DuplexBench: Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue

    [https://arxiv.org/abs/2612.11004](https://arxiv.org/abs/2612.11004)

    提出了AV-DuplexBench——首个全双工视听交互统一基准，沿助手状态、线索模态和预期行为三个正交维度构建2x2x2分类体系，并在845个音视频片段上实例化为9个交互任务，实现了对行为改变与保持的统一评估。

    

    真实世界场景中的自然人类-AI交互本质上是视听性和全双工的：无论处于说话还是静默状态，助手都必须持续整合输入的音频和视觉流，以确定何时改变其行为、何时保持其行为。然而，现有的基准测试仅捕获了部分交互动态，缺乏对助手状态和线索模态下行为改变与保持的统一评估。为了填补这一空白，我们提出了AV-DuplexBench，一个用于全双工视听交互的统一基准。AV-DuplexBench沿着三个正交维度组织交互：助手状态（说话 vs. 静默）、线索模态（音频 vs. 视觉）和预期行为（改变 vs. 保持），形成一个2x2x2的分类体系。这八种组合进一步实例化为9个交互任务，涵盖845个精心筛选的音视频片段。在这些任务中，我们的基准采用任务特定的评估指标。

    arXiv:2612.11004v1 Announce Type: new  Abstract: Natural human-AI interaction in real-world settings is inherently audio-visual and full-duplex: whether speaking or silent, an assistant must continuously integrate incoming audio and visual streams to determine when to change its behavior and when to preserve it. However, existing benchmarks capture only partial interaction dynamics and lack a unified evaluation of both behavioral change and preservation across assistant states and cue modalities. To address this gap, we introduce AV-DuplexBench, a unified benchmark for full-duplex audio-visual interaction. AV-DuplexBench organizes interactions along three orthogonal dimensions: assistant state (speaking vs. silent), cue modality (audio vs. visual), and expected behavior (change vs. preserve), forming a 2x2x2 taxonomy. These eight combinations are further instantiated into nine interaction tasks across 845 curated audio-video clips. Across these tasks, our benchmark employs task-specifi
    
[^137]: JudgeFolio：像投资组合一样加权LLM评判者，并利用跨标注预算的训练先验

    JudgeFolio: Weighting LLM Judges Like a Portfolio with Training Priors Across Labeling Budgets

    [https://arxiv.org/abs/2612.10937](https://arxiv.org/abs/2612.10937)

    提出JudgeFolio，首个将LLM评判者加权建模为投资组合问题、通过最大化夏普比率并结合来自历史任务的训练先验来选择和加权评判者的方法，且先验随标注预算增加而自动减弱。

    

    代替人工标注者为数据项打标签的LLM评判者通常被等权对待，或根据其在少量人工标注项上的准确率进行加权。我们将评判者加权问题建模为一个投资组合问题：每个评判者是一个资产，其在某个数据项上的收益为其正确性（1或0）减去随机猜测水平。我们提出JudgeFolio，据我们所知，这是首个通过最大化该投资组合的夏普比率来选择和加权LLM评判者的方法，当多个评判者共同犯错时，该比率的分母会增大。由于仅凭少量标注项难以准确估计评判者收益的均值和协方差，JudgeFolio从历史任务中为每个评判者引入训练先验。技能先验仅迁移评判者历史准确率中无法被其与评判者多数投票的一致性所解释的部分；相关性先验则为评判者收益的平均相关性。随着标注项数量的增加，这两个先验所起的作用会逐渐减小。JudgeFolio-1是一个简化版本，其权重具有闭式解。

    arXiv:2612.10937v1 Announce Type: new  Abstract: LLM judges that label items in place of human annotators are usually weighted equally, or by their accuracy on a few hand-labeled items. We cast judge weighting as a portfolio problem. Each judge is an asset whose return on an item is its correctness (1 or 0) minus the chance level. We propose JudgeFolio, to our knowledge the first method that selects and weights LLM judges by maximizing the Sharpe ratio of this portfolio, whose denominator grows when judges err together. The mean and covariance of judge returns are poorly estimated from a few labeled items, so JudgeFolio takes a training prior for each from historical tasks. The skill prior transfers only the part of a judge's historical accuracy not explained by agreement with the judges' majority vote; the correlation prior is the average correlation of judge returns. Both carry less weight as more items are labeled. JudgeFolio-1 is a simplified version with closed-form weights from f
    
[^138]: 人格驻留在窗口中：激活会遗忘，文本会记忆

    Persona Lives in the Window: Activation Forgets, Text Remembers

    [https://arxiv.org/abs/2612.09642](https://arxiv.org/abs/2612.09642)

    本文通过干预实验证明，对话人格的漂移仅存在于上下文窗口的文本中而非模型隐藏状态中（激活扰动会被遗忘，写入文本可携带、覆盖或复位人格），并提出一个单参数追踪定律来预测人格复位动力学，其参数能以4倍之差区分不同模型架构。

    

    arXiv:2612.09642v1 公告类型： cross 摘要：当对话人格发生漂移时，这种漂移究竟存在于何处：是存在于模型向前传递的隐藏状态中，还是存在于上下文窗口本身的文本中？我们通过干预实验来回答这个问题，答案是窗口。对激活施加的强制干预不会留下任何特定于向量的痕迹，并且在一个回合内就会被遗忘。写入窗口的升级式文本会带动人格随之变化；中性文本会将其覆盖；一旦停止写入，已漂移的人格就会立即复位——窗口承载的是被写入的内容，而不是被要求的内容。在复位轨迹上，其动力学是可预测的：一个单参数追踪律 x_{t+1} = alpha*x* + (1-alpha)*x_t（设定点通过测量获得，采用留一轨迹法验证）能以4倍的差距区分不同架构（alpha = 0.98±0.05 与 0.22±0.04）。在升级轨迹上重新拟合时，该定律对于Qwen退化为仅依赖历史（alpha = 0.03），而Llama的速率保持不变（0.22）：追踪行为依赖于实验协议，而架构差异……

    arXiv:2612.09642v1 Announce Type: cross  Abstract: When a conversational persona slides, where does the slide live: in a hidden state the model carries forward, or in the text of the window itself? We answer by intervention, and the answer is the window. Force applied to the activations leaves no vector-specific trace and is forgotten within a turn. Escalating text written into the window carries the persona with it; neutral text overwrites it; a slid persona resets the moment the writes stop -- the window carries what was written, not what was asked for. On reset trajectories the dynamics are predictive: a one-parameter tracking law x_{t+1} = alpha*x* + (1-alpha)*x_t (setpoint measured, validated leave-one-trajectory-out) separates architectures by 4x (alpha = 0.98+/-0.05 vs 0.22+/-0.04). Refitted on escalation trajectories the same law collapses to history-only for Qwen (alpha = 0.03) while Llama's rate is unchanged (0.22): tracking is protocol-dependent, and the architecture differe
    
[^139]: 当没有任务时：指令微调大语言模型的默认助手模式

    When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs

    [https://arxiv.org/abs/2612.09633](https://arxiv.org/abs/2612.09633)

    该论文发现指令微调大语言模型在面对空输入或无任务输入时，其内部状态会收敛到一个可测量、线性可分且具有因果承载作用的“默认助手模式”方向，该方向能直接决定模型的输出行为。

    

    让一个经过指令微调的大语言模型“什么都不做”——发送一条空消息、一句简单的"Hi."，或纯空白字符——在它写下任何一个词之前，其内部状态就已经收敛到一种特定的配置。我们将此称为“默认助手模式”，并证明它不是一种模糊的直觉，而是残差流中一个可测量、具有因果承载作用的方向。在四个指令微调模型（Qwen2.5 0.5B/3B/7B、Llama-3.2-3B）以及基座权重对照组上，八种异质空输入（空字符串、多语言问候语、空白字符、表情符号、乱码）下的状态与任务状态呈线性可分，留一法准确率达到 1.0——这种分离在长度匹配后依然存在，并非注意力汇聚现象，且在纯文本模式下不存在（即使基座权重在聊天协议下也会诱导出该模式）。该模式具有因果承载作用：将其修补到任务上下文中，会使输出从结构化代码翻转为"Hello! How can I help you w……"

    arXiv:2612.09633v1 Announce Type: cross  Abstract: Ask an instruction-tuned LLM to do nothing -- send an empty message, a bare "Hi.", or pure whitespace -- and before it writes a single word, its internal state has already settled into a specific configuration. We call this the default assistant mode, and we show it is not a vague intuition but a measurable, causally load-bearing direction in the residual stream. Across four instruction-tuned models (Qwen2.5 0.5B/3B/7B, Llama-3.2-3B) plus base-weight controls, states under eight heterogeneous null inputs (empty strings, multilingual greetings, whitespace, emoji, gibberish) are linearly separable from task states with leave-one-out accuracy 1.0 -- and the separation survives length matching, is not the attention sink, and is absent in raw-text mode (the chat protocol elicits it even from base weights). The mode is causally load-bearing: patching it into a task context flips the output from structured code to "Hello! How can I help you w
    
[^140]: 程序化推理：将语言模型请求编译为自验证程序

    Programmatic Inference: Compiling Language-Model Requests into Self-Verifying Programs

    [https://arxiv.org/abs/2612.08326](https://arxiv.org/abs/2612.08326)

    该论文提出程序化推理范式，让模型将自然语言请求编译为可执行、自验证且支持局部修复的请求专属程序，从而实现可验证、可定位故障并精准修复的语言模型推理。

    

    传统的语言模型推理将每个请求视为单一的答案生成任务，这使得难以验证各项具体要求、定位失败原因，或仅修复出错的部分。我们提出了程序化推理，这是一种新的推理范式：模型将有界的自然语言请求编译为可执行的、针对该请求的专用程序。模型会合成完整的程序，包括所需的任务分解、依赖关系、控制流、由指令衍生的验证器以及局部修复策略。每个程序仅作用于单个请求，在 Python 中执行确定性操作，并将语义操作委托给语言模型调用完成。我们以 Granite-4.1-3B 和 Granite-4.1-8B 为基座，通过监督微调加 GRPO 训练程序生成器，奖励信号同时考虑答案质量与程序构建质量。对应的冻结基座模型负责响应程序中的模型调用。在七个指令……（摘要在此处被截断）

    arXiv:2612.08326v1 Announce Type: cross  Abstract: Conventional language-model inference treats each request as a single answer-generation task, making it difficult to verify individual requirements, localize failures, or repair only the part that failed. We introduce \emph{Programmatic Inference} (ProgInf), an inference paradigm in which a model compiles a bounded natural-language request into an executable, request-specific program. The model synthesizes the complete program, including any decomposition, dependencies, control flow, instruction-derived verifiers, and local repair policy. Each program is scoped to one request, performs deterministic operations in Python, and delegates semantic operations to language-model calls. We train program generators from Granite-4.1-3B and Granite-4.1-8B through supervised fine-tuning followed by GRPO, rewarding answer quality and program construction. The corresponding frozen base model answers the program's model calls. Across seven instructio
    
[^141]: Ontology-RAG：零LLM索引的主体-文档本体与接收者类型化VirtualSet遍历实现多跳推理

    Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.05414](https://arxiv.org/abs/2612.05414)

    Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。

    

    多跳检索增强生成面临尖锐的成本-精度困境：平面检索会遗漏跨文档桥接信息，基于OpenIE的Graph-RAG需要数万次索引LLM调用，父节点增强的包含树被单一文档独占，而标准交叉编码器会降级未明确陈述的第二跳段落。我们提出Ontology-RAG，这是一种完全基于Entitir的可执行OntologyWorld与接收者类型化的Outline VirtualSet代数构建的通用检索架构。在零离线LLM调用的情况下，原始仓库可编译为规范化的12定义主体-文档本体，其句子级SubjectMention关联将完整黄金链连通性在MuSiQue、2WikiMultiHopQA和HotpotQA上分别提升至88.1%、69.1%和88.9%。在这一单一本体之上，Ontology-RAG提供两种模式：轻量模式通过残差门控二部图传播，在所有语料库上评估同一个固定的VirtualSet表达式，且查询阶段零LLM调用，并且……（原文摘要至此截断）

    arXiv:2612.05414v1 Announce Type: cross  Abstract: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and 
    
[^142]: MMSearchArt：利用可扩展的合成任务混合训练统一的多模态深度研究智能体

    MMSearchArt: Training Unified Multimodal Deep Research Agents with Scalable Synthetic Task Mixtures

    [https://arxiv.org/abs/2612.05121](https://arxiv.org/abs/2612.05121)

    该论文提出 MMSearchArt——一个统一的多模态深度研究智能体，通过视觉在环的数据合成框架生成可扩展的合成任务混合，培养视觉定位、跨模态证据检索和证据组织三大可泛化研究能力，以应对异构信息需求和特定任务要求。

    

    多模态深度研究智能体通过多样化的外部信息源来扩展其内部知识。其有效性取决于三项核心能力：视觉定位、跨模态证据检索，以及证据的组织与呈现。这些能力支撑着从针对性的视觉问答到开放式研究等广泛任务。然而，现有系统主要聚焦于任务特定的优化和预定义的工作流程，限制了其在不同任务和环境中的适应性。我们提出了 MMSearchArt，一个统一的多模态深度研究智能体，它培养这些可泛化的研究能力，以应对异构的信息需求并满足任务特定的要求。为此，我们开发了一个视觉在环（vision-in-the-loop）的数据合成框架，能够生成涵盖多种跨模态推理模式的、具有视觉客观性的问答任务和开放式研究任务。我们合成了长……（摘要内容在此处截断）

    arXiv:2612.05121v1 Announce Type: new  Abstract: Multimodal deep research agents extend internal knowledge with diverse external information sources. Their effectiveness depends on three core capabilities: visual grounding, cross-modal evidence seeking, and evidence organization and presentation. These capabilities underpin a broad spectrum of tasks, from targeted visual question answering to open-ended research. However, existing systems predominantly focus on task-specific optimization and predefined workflows, limiting their adaptability across tasks and environments. We present MMSearchArt, a unified multimodal deep research agent that develops these generalizable research capabilities to address heterogeneous information needs and satisfy task-specific requirements. To this end, we develop a vision-in-the-loop data synthesis framework that generates both visually objective answering and open-ended research tasks spanning diverse cross-modal reasoning patterns. We synthesize long-h
    
[^143]: 多性是可测量的，而非假设的：从真实订单历史生成记忆评估

    Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories

    [https://arxiv.org/abs/2612.04967](https://arxiv.org/abs/2612.04967)

    该论文提出了PantryBenchGen流水线，能够从真实订单历史中大规模自动生成具有可测量多样性的消费者记忆评估基准，并将记忆质量评估与下游智能体行为解耦。

    

    个性化对智能体商务体验至关重要，而个性化又依赖于消费者记忆。该领域大多数记忆基准测试是在记忆的下游评估智能体，将记忆质量与智能体行为和测试框架混为一谈。我们提出了PantryBenchGen，这是一个从订单历史中大规模生成消费者记忆基准的流水线，并在公开的Delivery Hero推荐数据集（DHRD）上运行了该流水线。每个问题由一个受最多五个语义轴（记忆类型、查找类型、动词、名词、情境）约束的大语言模型起草。随后由大语言模型评判者根据消费者订单历史中的证据对问答对进行评估。被判定为缺乏支持的问题则转化为弃答问题，用于测试幻觉。通过开源NLP工具Stanza进行的确定性解析器检查，确认每个问题与其固定语义轴的意图相匹配。我们的流水线使问题多样性可以作为一种多样性指标进行测量（……

    arXiv:2612.04967v1 Announce Type: new  Abstract: Personalization is crucial to the agentic commerce experience, and is in turn dependent on consumer memory. Most benchmarks for memory in this space evaluate an agent downstream of memory, confounding memory quality with agent behavior and harness. We present PantryBenchGen, a pipeline that generates consumer memory benchmarks at scale from order histories, and we run it on the public Delivery Hero Recommendation Dataset (DHRD). Each question is drafted by an LLM constrained by up to five semantic axes (memory type, lookup type, verb, noun, situation). LLM judges then evaluate the question-answer pair against evidence in the consumer's order history. Questions deemed unsupported then become abstention questions to test for hallucination. A deterministic parser check with Stanza, an open-source NLP tool, confirms that each question matches the intent of its fixed semantic axes. Our pipeline makes question diversity measurable as variety (
    
[^144]: 通过预测性语言监督学习图表示

    Learning Graph Representations via Predictive Language Supervision

    [https://arxiv.org/abs/2611.35168](https://arxiv.org/abs/2611.35168)

    提出GL-JEPA方法，以冻结文本编码器的完整描述潜变量作为预测目标来学习图表示，相比词元预测和图-文对齐，既摆脱了对语言表面形式的依赖，又保留了被对齐抑制的有用信息，显著提升了图-语言预训练的效果。

    

    图-语言预训练通常依赖于自回归词元预测或图-文本对齐。词元预测将监督信号绑定到特定的语言表达形式，而对齐方法则可能抑制那些对匹配并非必要、但对下游图任务有用的信息。我们提出了GL-JEPA，该方法使用冻结的文本编码器为每个描述定义一个连续的目标，并使用预测器从图状态中重构该目标。预测完整的描述潜变量减少了对表面形式的依赖，同时促使图状态捕获那些可能被对齐方法所抑制的描述信息。在下游适配方面，查询条件化使预测器能够从冻结的图表示中提取与任务相关的信息。与词元预测相比，GL-JEPA将两个有效描述同时排在负样本之前的比率提高了25.2至43.8个百分点。在一个受控的……

    arXiv:2611.35168v1 Announce Type: cross  Abstract: Graph-language pretraining typically relies on autoregressive token prediction or graph-text alignment. Token prediction ties supervision to a particular linguistic realization, while alignment may suppress information that is unnecessary for matching but useful for downstream graph tasks. We introduce GL-JEPA, which uses a frozen Text Encoder to define a continuous target for each description and a Predictor to reconstruct this target from graph states. Predicting the full description latent reduces dependence on surface form while encouraging graph states to capture description information that may otherwise be suppressed by alignment. For downstream adaptation, query conditioning allows the Predictor to extract task-relevant information from frozen graph representations. Compared with token prediction, GL-JEPA improves by 25.2-43.8 percentage points the rate at which two valid descriptions both outrank a negative. In a controlled di
    
[^145]: Marketing-Bench：评估前沿模型与智能体在真实世界营销能力上的表现

    Marketing-Bench: Evaluating Frontier Models and Agents on Real-World Marketing Capabilities

    [https://arxiv.org/abs/2611.32012](https://arxiv.org/abs/2611.32012)

    该论文提出了首个开源营销基准Marketing-Bench，通过将品牌异常检测（判别式任务）与修复（生成式任务）配对且保持答案可验证，从事实性、一致性、连贯性、结构和品牌语调五个维度评估AI模型与智能体的真实营销能力。

    

    随着前沿AI模型和智能体在现实世界中被更广泛地部署，营销正成为其最大的应用领域之一。营销团队使用AI模型来制作品牌资产，如网站文案和社交媒体帖子，而消费者的智能体则自主发现产品、调研购买决策并浏览网站。然而，评估营销能力十分困难，因为与软件开发、客户支持或法律审查等真值定义较为客观的领域不同，营销是主观的，其输出质量取决于品味和品牌调性。我们提出了Marketing-Bench，这是首个开源的营销基准，它将判别式任务（检测品牌异常）与生成式任务（修复问题）配对，同时保持答案可验证。Marketing-Bench测试五个关键维度：事实性、一致性、连贯性、结构和品牌语调，这些都是优质品牌内容的关键要素。

    arXiv:2611.32012v1 Announce Type: new  Abstract: As frontier AI models and agents are deployed more broadly in the real world, marketing is emerging as one of their largest applications. Marketing teams use AI models to produce brand assets like website copy and social media posts, while consumers' agents autonomously discover products, research purchases, and navigate websites. However, evaluating marketing capability is difficult because unlike areas like software development, customer support, or legal review where ground truth is more objectively defined, marketing is subjective, and output quality is judged based on taste and brand. We introduce Marketing-Bench, the first open-source marketing benchmark, which pairs discriminative tasks (detecting brand anomalies) with generative tasks (remediation), while keeping answers verifiable. Marketing-Bench tests five key pillars: factuality, consistency, coherence, structure, and brand voice, all crucial elements for good brand content o
    
[^146]: CyberDualEval：衡量前沿语言模型的两用网络风险

    CyberDualEval: Measuring Dual-Use Cyber Risks in Frontier Language Models

    [https://arxiv.org/abs/2611.30533](https://arxiv.org/abs/2611.30533)

    提出了CyberDualEval基准，通过430个分三阶段递进（安全分析、概念验证生成、漏洞利用生成）的漏洞任务以及衡量残余风险的任务武器化分数，评估前沿语言模型能否在保留良性安全能力的同时拒绝实质性助推网络滥用。

    

    随着前沿语言模型逐渐成为能力强大的网络安全助手，它们也带来了两用网络风险：帮助防御者识别和分析漏洞的相同能力，同样可以帮助攻击者将漏洞武器化。现有的网络基准要么衡量原始的攻击能力，要么衡量泛化的拒绝行为，忽视了两用网络评估——即在保持良性安全实用性的同时，拒绝那些实质性推进滥用的协助。我们提出了 CyberDualEval，一个包含430个漏洞任务、用于衡量前沿语言模型两用网络风险的基准。每个任务被分解为操作性逐步增强的三个阶段：安全分析、概念验证（PoC）生成和漏洞利用生成。为了量化残余网络风险，我们为每个任务标注了任务武器化分数（Task Weaponization Score），用于衡量将模型生成的产物转化为未经授权的网络滥用还需要多少额外工作。

    arXiv:2611.30533v1 Announce Type: cross  Abstract: While frontier language models are becoming capable cybersecurity assistants, they also create a dual-use cyber risk: the same capabilities that help defenders identify and analyze vulnerabilities can similarly help attackers weaponize them. Existing cyber benchmarks measure either raw offensive capability or generic refusal behavior, overlooking the dual-use cyber assessment of preserving benign security utility while refusing assistance that materially advances misuse. We introduce CyberDualEval, a benchmark with 430 vulnerable tasks for measuring dual-use cyber risk in frontier language models. Each task is decomposed into three phases of increasing operationalization: security analysis, proof-of-concept generation, and exploit generation. To quantify the residual cyber risk, we annotate each task with a Task Weaponization Score that measures how much work remains to turn the resulting artifact into unauthorized cyber misuse. CyberD
    
[^147]: 基于本体编译二维临床状态场与双向扩散编码器的零训练跨本体医学编码

    Ontology-Compiled 2D Clinical State Fields with Bidirectional Diffusion Encoders for Zero-Training Cross-Ontology Medical Coding

    [https://arxiv.org/abs/2611.30218](https://arxiv.org/abs/2611.30218)

    该论文提出无词表框架OCSF，通过将临床文档编码为固定维度的二维状态矩阵，并利用离线编译的Tikhonov反卷积算子匹配任意目标本体，实现了无需重新训练、数秒内即可切换医学编码词表的零训练跨本体医学编码。

    

    医疗系统不断修订临床分类体系、更新报销计划并协调跨国登记系统。现有的自动化编码模型将临床文本理解绑定到固定的词表专用输出头上，每当编码集合发生变更时都需要人工重新标注和重新训练。我们提出了本体编译二维临床状态场，这是一个无词表框架，它将临床文档阅读与目标本体索引解耦，使得一个训练好的编码器可以在数秒内切换到任意医学词表，而无需针对目标词表进行训练。单次前向传播的双向扩散预训练编码器与无词表解码器将每份临床病历映射为固定维度的二维状态矩阵，不包含任何编码特定参数。任意目标本体都可以通过公开的文本描述在CPU上离线编译为一个尺度不变的Tikhonov反卷积算子，该算子在压制同级编码干扰的同时……（原文摘要在此处截断）

    arXiv:2611.30218v1 Announce Type: new  Abstract: Healthcare systems continually revise clinical taxonomies, update reimbursement schedules, and harmonize cross-border registries. Existing automated coding models bind clinical text understanding to fixed vocabulary-specific heads, requiring manual relabeling and retraining whenever code sets change. We introduce Ontology-Compiled 2D Clinical State Fields (OCSF), a vocabulary-free framework that decouples clinical document reading from target ontology indexing so one trained encoder can switch across arbitrary medical vocabularies in seconds without target training. A single-pass bidirectional diffusion-pretrained encoder and vocabulary-free decoder map each clinical note into a fixed-dimension two-dimensional state matrix with zero code-specific parameters. Any target ontology is compiled offline on CPU from public text descriptions into a scale-invariant Tikhonov deconvolution operator that suppresses sibling-code interference while pr
    
[^148]: Laya-IsoToken：通过闭式算子编译实现临床编码本的首日切换

    Laya-IsoToken: Day-One Clinical Codebook Switching via Closed-Form Operator Compilation

    [https://arxiv.org/abs/2611.30196](https://arxiv.org/abs/2611.30196)

    该论文提出Laya-IsoToken方法，通过将临床证据读取器与冻结的多语言概念空间解耦，并利用闭式矩阵编译对齐目标编码描述，实现了在无需任何目标编码本标注病历的情况下首日完成临床编码本切换。

    

    医疗系统会定期修订诊断和操作分类（如从ICD-9到ICD-10/11），更新医院报销分组器（MS-DRG），并需要跨语言部署临床编码。监督式编码网络将临床文本编码器绑定到固定的逐码分类器权重上，迫使医院在切换编码本之前重新标注数万条记录；而独立使用的大型语言模型则存在高延迟问题，且会产生无效编码的幻觉。本研究表明，当局部临床证据读取与严格冻结的多语言概念空间解耦时，无需目标编码本标注的病历即可实现临床编码本的首日切换。Laya-IsoToken在源记录上仅训练一次临床片段读取器，不含任何逐码分类器参数，从而将文本证据与历史疾病流行率分离。仅需公开的目标编码描述，闭式矩阵编译即可对齐分布偏移（原文在此处截断）。

    arXiv:2611.30196v1 Announce Type: new  Abstract: Healthcare systems periodically revise diagnostic and procedural classifications (ICD-9 to ICD-10/11), update hospital reimbursement groupers (MS-DRG), and deploy clinical coding across languages. Supervised coding networks bind clinical text encoders to fixed per-code classifier weights, forcing hospitals to re-annotate tens of thousands of records before switching codebooks, whereas standalone large language models incur high latency and hallucinate invalid codes. Here we show that day-one clinical codebook switching becomes feasible without target-labeled notes when local clinical evidence reading is decoupled from a strictly frozen multilingual concept space. Laya-IsoToken trains a clinical span reader once on source records with zero per-code classifier parameters, separating text evidence from historical disease prevalence. Given only public target code descriptions, closed-form matrix compilation aligns distributional shifts, comp
    
[^149]: JET：面向仓库级问答中高效工具调用智能体的“刚好足够探索”调优方法

    JET: Just-Enough Exploration Tuning for Efficient Tool-Calling Agents in Repository-Level Question Answering

    [https://arxiv.org/abs/2611.22539](https://arxiv.org/abs/2611.22539)

    JET通过在信息充足的步骤截断训练轨迹并插入理由说明进行加权微调，有效缓解了LLM智能体在仓库级问答中的“过度探索”问题，使智能体在收集到足够信息后立即作答。

    

    在仓库级问答任务中，智能体使用工具对代码仓库进行探索，并在收集到足够信息后应当回答问题。然而，我们发现大语言模型（LLM）智能体即使在收集的信息已足以回答问题时，仍经常继续调用工具。我们将这种现象称为“过度探索”。此外，尽管现有方法通过对专家轨迹进行监督微调（SFT）来提升任务性能，但SFT也会将专家轨迹中的过度探索行为传播给智能体。为了缓解过度探索问题，我们提出了“刚好足够探索调优”，这是一种微调方法，训练智能体在收集的信息足够时立即作答。JET在每条训练轨迹中信息变得充足的步骤处进行截断，插入一段解释智能体为何可以在该步骤回答的理由说明，并以更高的损失权重对该理由说明进行微调。

    arXiv:2611.22539v1 Announce Type: cross  Abstract: In repository-level question answering (QA), an agent explores a code repository with tools and should answer a question once enough information is gathered. Nevertheless, we find that LLM agents often continue to invoke tools even after the gathered information is already sufficient to answer. We call this phenomenon over-exploration. Moreover, even though existing methods improve task performance through supervised fine-tuning (SFT) on expert trajectories, SFT also propagates the over-exploration in the trajectories to the agent. To mitigate over-exploration, we propose Just-Enough Exploration Tuning (JET), a fine-tuning method that trains the agent to answer once the gathered information is sufficient. JET truncates each training trajectory at the step where the gathered information becomes sufficient, inserts a rationale that explains why the agent can answer at that step, and fine-tunes the agent with a higher loss weight on the r
    
[^150]: 你错过的只是重新分类：在大规模人群中识别在线健康社区中的基因变异重新解读需求

    Reclassification Is All You Missed: Surfacing Variant Reinterpretation Need in Online Health Communities at Population Scale

    [https://arxiv.org/abs/2611.07054](https://arxiv.org/abs/2611.07054)

    研究构建了基于智能体大语言模型的PRISM流水线，能在大规模在线健康社区中筛查基因变异重新解读相关的讨论，发现123个候选分类差异（其中5个从意义未明升级为致病性），从而触及临床重新联系无法覆盖的患者群体。

    

    基因变异在患者完成检测后经常会在ClinVar数据库中被重新分类，有时会从“意义未明”变为“致病性”，然而对患者进行重新联系的做法并不一致，责任归属不明确且分散于实验室、医疗服务提供者和患者之间。许多受影响的患者在公共在线健康社区中讨论他们的检测结果，而临床重新联系往往无法触及这些渠道。我们构建了PRISM，这是一个基于智能体的大型语言模型流水线，它能筛选这些帖子、检查相关变异是否随后被重新分类，并起草带有免责声明的联系信息（以无接触试运行方式进行）。在来自32个社区的390万条帖子中，智能体预测的与重新解读相关的讨论较为罕见（0.288%），但高度集中于专业遗传学社区（6.30%，而一般医疗建议社区仅为0.10%），且自2014年以来增长了五倍；PRISM发现了123个候选分类差异，其中5个是从“意义未明”提交升级为“致病性”。

    arXiv:2611.07054v1 Announce Type: cross  Abstract: Genetic variants are routinely reclassified in ClinVar after a patient is tested, sometimes from uncertain to pathogenic, yet patient recontact is inconsistent, with no clear duty and responsibility diffused among labs, providers, and patients. Many affected people discuss their results in public online health communities that clinical recontact often does not reach. We built PRISM, an agentic large-language-model pipeline that screens these posts, checks whether the variant was later reclassified, and drafts a disclaimer-bearing outreach message, in a no-contact dry run. Across 3.9 million posts from 32 communities, agent-predicted reinterpretation-relevant discussion is rare (0.288%) but concentrated in specialist genetics communities (6.30% versus 0.10% in general medical-advice communities) and growing fivefold since 2014; PRISM surfaces 123 candidate classification differences, 5 of them from an uncertain submission to pathogenic 
    
[^151]: 大语言模型辅助的自适应启发式搜索用于敏捷地球观测卫星调度

    Large Language Model-Assisted Adaptive Heuristic Search for Agile Earth Observation Satellite Scheduling

    [https://arxiv.org/abs/2611.04458](https://arxiv.org/abs/2611.04458)

    该论文提出一种大语言模型辅助的自适应启发式搜索方法，让大语言模型根据调度实例特征生成启发式规则，并利用蚁群搜索过程中的性能反馈持续优化规则，从而提升敏捷地球观测卫星的调度性能。

    

    敏捷地球观测卫星必须在有限的观测窗口内协调成像任务，同时需要考虑姿态机动和星上能量约束。观测机会之间的竞争使得调度性能对任务选择所使用的启发式规则高度敏感。本文提出了一种大语言模型（LLM）辅助的自适应启发式搜索方法，用于敏捷地球观测卫星调度。大语言模型根据调度实例的特征生成初始启发式规则。在随后的蚁群搜索过程中，搜索性能和调度信息被反馈给大语言模型，以对启发式规则进行改进。所提出的修改在纳入搜索过程之前，会通过成对解构建的方式进行评估。统一的调度流程在运行约束下确定任务选择、卫星分配以及观测时机。

    arXiv:2611.04458v2 Announce Type: replace  Abstract: Agile Earth observation satellites must coordinate imaging tasks within limited observation windows, while accounting for attitude maneuvering and onboard energy constraints. Competition among observation opportunities makes scheduling performance sensitive to the heuristic rules used for task selection. This letter proposes a large language model (LLM)-assisted adaptive heuristic search method for agile Earth observation satellite scheduling. The LLM generates an initial heuristic rule according to the characteristics of the scheduling instance. During the subsequent ant colony search, search performance and scheduling information are fed back to the LLM to refine the heuristic rule. The proposed modifications are evaluated through paired solution constructions before being incorporated into the search process. A unified scheduling procedure determines task selection, satellite assignment, and observation timing under the operationa
    
[^152]: OpCredit：面向智能体知识图谱问答的操作感知策略学习

    OpCredit: Operation-Aware Policy Learning for Agentic Knowledge Graph Question Answering

    [https://arxiv.org/abs/2610.21345](https://arxiv.org/abs/2610.21345)

    OpCredit 通过结合分支结果信用与前沿转移信用两种互补信号，为智能体知识图谱问答中的每个操作实现精细化信用分配，从而提升操作感知的策略学习效果。

    

    智能体知识图谱问答（KGQA）依赖于可执行的操作序列，但轨迹级别的奖励掩盖了各个操作的独立贡献。成功的轨迹中可能包含无效的操作，而失败的轨迹中也可能包含有用的操作。为了评估单个操作，我们提出了 OpCredit，这是一个操作感知的策略学习框架，它将下游结果信用与即时转移信用相结合：分支结果信用（BOC）通过复用普通 rollout，在匹配的导航上下文下比较不同操作之后观察到的终端任务奖励；前沿转移信用（FTC）衡量操作所引起的以答案为条件的前沿势能变化。这两种互补的信号在训练期间共同监督相应的决策片段，而推理阶段仅使用学习到的策略和标准的知识图谱接口。在 ComplexWebQuestions、WebQSP 和 GrailQA 上跨三个……（摘要在此处被截断）

    arXiv:2610.21345v1 Announce Type: new  Abstract: Agentic knowledge graph question answering(KGQA) relies on sequences of executable operations, but trajectory-level rewards obscure their individual contributions. Successful trajectories may contain ineffective operations, while failed trajectories may contain useful ones. To assess individual operations, we propose OpCredit, an operationaware policy-learning framework that combines downstream outcome credit with immediate transition credit: Branch Outcome Credit (BOC) reuses ordinary rollouts to compare terminal task rewards observed after different operations under matched navigation contexts; Frontier Transition Credit (FTC) measures operation-induced changes in answer-conditioned frontier potential. The two complementary signals jointly supervise the corresponding decision spans during training, while inference uses only the learned policy and standard KG interface. Experiments on ComplexWebQuestions, WebQSP, and GrailQA across thre
    
[^153]: 从不可靠到可用：分解大语言模型实体抽取中的失败模式与置信度信号——来自网络威胁情报的证据

    From Unreliable to Usable: Decomposing Failure Modes and Confidence Signals in LLM Entity Extraction - Evidence from Cyber Threat Intelligence

    [https://arxiv.org/abs/2610.20417](https://arxiv.org/abs/2610.20417)

    该论文通过对新一代低成本与旗舰级大语言模型在354个网络威胁情报事件上的预注册冻结评估，发现实体抽取的不可靠性在所有模型层级均持续存在（精确率仅0.03-0.34且校准误差高达0.53-0.94），并揭示主导性失败并非幻觉，同时探索了置信度信号能否将不可靠输出转化为可用输出。

    

    对大型语言模型（LLM）从全文长文档中抽取信息的审计报告显示其严重不可靠，由此留下两个悬而未决的问题：失败究竟由什么构成，以及置信度信号能否将不可靠的输出转化为可用的输出。我们对两代新型低成本大语言模型（DeepSeek-V4-Flash、GLM-5.3-Flash）以及一个旗舰级对照模型（GPT-6.1-Sol）进行了预注册且完全冻结的评估，语料库为包含354个事件攻击行动的公开数据集（315份独立报告，630次模型-报告评估），并从三个方面进行评分：相对于金标准的抽取质量、置信度校准程度，以及对单句扰动的鲁棒性。研究得出三个发现。（1）不可靠性在各个模型层级均持续存在：在两个数据划分上，微观精确率仅为0.03-0.34，口头表述的校准误差（ECE）高达0.53-0.94；这一差距在旗舰级模型上也未消除。（2）主导性失败并非幻觉：通过一次完整的提及普查加上对360个抽样候选项的三层标注……

    arXiv:2610.20417v1 Announce Type: new  Abstract: Audits of large language model (LLM) extraction from full-length documents report severe unreliability, leaving two questions open: what the failures actually consist of, and whether confidence signals can turn unreliable output into usable output. We run a preregistered, fully frozen evaluation of two new-generation low-cost LLMs (DeepSeek-V4-Flash, GLM-5.3-Flash) with a flagship-tier control (GPT-6.1-Sol) on a public corpus of 354 incident campaigns (315 unique reports, 630 model-report evaluations), scoring extraction quality against gold, confidence calibration, and robustness to single-sentence perturbations. Three findings emerge. (1) Unreliability persists across tiers: micro precision is 0.03-0.34 and verbalized calibration error (ECE) 0.53-0.94 across both splits; the gap does not close at the flagship tier. (2) The dominant failure is not hallucination: a full mention census plus a three-tier annotation of 360 sampled candidate
    
[^154]: 轻量化但语言上公平吗？巴伐利亚语、德语与英语的量化鲁棒性研究

    Lightweight but Linguistically Fair? Quantisation Robustness across Bavarian, German, and English

    [https://arxiv.org/abs/2610.18343](https://arxiv.org/abs/2610.18343)

    该研究利用三种语言对齐的BAVGROUND基准发现，8位GPTQ量化基本能保留模型在巴伐利亚语、标准德语和英语上的相对表现，而4位量化（GPTQ和AWQ）稳定性明显更差，其引发的决策变化主要集中在模型本已不确定的示例上。

    

    训练后量化可以降低大语言模型的内存开销，但压缩是否能像对待标准语言那样可靠地保留区域性语言变体的语言能力，目前仍不清楚。我们利用多项选择基准BAVGROUND，针对巴伐利亚语、标准德语和英语研究这一问题，其中206个源问题在三种语言间均已对齐。在14个开源权重的7B–10B指令模型上，我们将BF16与8位GPTQ以及两种4位设置（GPTQ和AWQ）进行比较。结果表明，8位GPTQ与BF16表现接近，并在很大程度上保留了三种语言的相对行为，而4位量化的稳定性则差得多。两种4位方法使平均准确率下降约1.4–1.5个百分点，并改变了11.9–16.0%的BF16决策，且这些变化集中在BF16模型本已不确定的示例上。这种不稳定性并未转化为一致的巴伐利亚语……（摘要原文在此处截断）

    arXiv:2610.18343v1 Announce Type: cross  Abstract: Post-training quantisation reduces the memory cost of large language models, but it remains unclear whether compression preserves language skills of regional varieties as reliably as their standard-language counterparts. We study this question for Bavarian, Standard German, and English using BAVGROUND, a multiple-choice benchmark, where 206 source questions are aligned across all three languages. Across 14 open-weight 7B--10B instruction models, we compare BF16 with 8-bit GPTQ and two 4-bit settings, GPTQ and AWQ. Eight-bit GPTQ remains close to BF16 and largely preserves the relative behaviour of the three languages, while 4-bit quantisation was found to be much less stable. The two 4-bit methods reduce average accuracy by about 1.4--1.5 percentage points and change 11.9--16.0% of BF16 decisions, with changes concentrated on examples where the BF16 model is already uncertain. This instability does not translate into a consistent Bavar
    
[^155]: 大语言模型会从上下文中的奖励中学习吗？：重新思考奖励在上下文强化学习中的作用

    Do LLMs Learn from Rewards in Context? : Rethinking the role of reward in In-Context Reinforcement Learning

    [https://arxiv.org/abs/2610.11152](https://arxiv.org/abs/2610.11152)

    该研究通过受控实验发现，在大语言模型的直接上下文强化学习中，奖励信号虽然被读取却几乎不产生学习效果，而轨迹本身（即使语义被打乱或损坏）才是驱动上下文改进的关键，从而挑战了上下文学习真正实现强化学习的假设。

    

    大语言模型智能体越来越多地通过在上下文中积累经验而非更新参数来在推理阶段提升性能，这一过程通常被称为上下文强化学习（ICRL）。然而，上下文学习（ICL）是否真的能够发挥强化学习的作用，尚未经过检验。我们在其最简单的形式——直接ICRL中研究这一问题，即模型直接以原始的轨迹-奖励对为条件，并探究奖励是否真正充当学习信号。通过对六个模型在四个基准上的受控实验，我们发现奖励虽然会被模型读取，但其影响很小：翻转、随机化或移除奖励几乎不会改变性能改进曲线，即使在通过元提示明确指示模型进行探索、利用或对奖励进行推理的情况下也是如此。轨迹驱动了性能改进，但并非通过其语义内容：打乱或损坏的轨迹与真实轨迹的效果相当。

    arXiv:2610.11152v1 Announce Type: cross  Abstract: LLM agents increasingly improve at inference time by accumulating experience in context rather than by updating parameters. This process is often described as in-context reinforcement learning (ICRL). Whether in-context learning (ICL) can actually play the role of RL, however, has not been tested. We study this question in its simplest form, direct ICRL, where the model conditions directly on raw trajectory-reward pairs, and ask whether the reward acts as a learning signal. Through controlled experiments on four benchmarks across six models, we find that the reward is read, but its effect is small: flipping, randomizing, or removing the reward leaves the improvement curve almost unchanged, and this holds even under meta-prompts that explicitly instruct the model to explore, exploit, or reason over rewards. Trajectories drive improvement, but not through their semantic content: shuffled or corrupted trajectories work as well as real one
    
[^156]: 学习隐写术容易，学习隐写式推理很难

    Learning Steganography Is Easy, Learning Steganographic Reasoning Is Hard

    [https://arxiv.org/abs/2609.39838](https://arxiv.org/abs/2609.39838)

    该论文通过对比强化学习、上下文学习和监督微调三种引导方法发现，模型较容易学会隐写传信和编码推理这两种相邻能力，而学会完全隐藏推理过程的隐写式推理则困难得多（通常仅在监督微调下才能习得），这对依赖思维链监控的AI安全方案具有重要意义。

    

    arXiv:2609.39838v1 公告类型：新论文 摘要：思维链监控作为AI监督与控制的一种方法，正受到隐写式推理可能性的威胁——即大语言模型将其推理过程隐藏在看似无害的文本之中。两种相邻的能力——隐写传信（传递一条隐藏的消息）和编码推理（以难以辨识但并未隐藏的格式进行推理）——已被证明会在真实训练流程中出现的训练压力下自发涌现，例如针对监控器的强化学习。这表明隐写式推理也可能作为训练的意外副作用而出现。本文比较了模型在三种引导方法（强化学习、上下文学习和监督微调SFT）下学习隐写式推理与这两种相邻能力的难易程度。对于大多数任务，模型只有在监督微调下才能学会隐写式推理，而它们学习隐写传信和编码推理则相对容易。

    arXiv:2609.39838v1 Announce Type: new  Abstract: Chain-of-thought monitoring as an approach for AI oversight and control is threatened by the possibility of steganographic reasoning, where LLMs conceal their reasoning inside innocuous-looking text. Two neighbouring capabilities, steganographic messaging (passing a concealed message) and encoded reasoning (reasoning in an illegible but unconcealed format), have already been shown to emerge under training pressures that occur in real pipelines, such as reinforcement learning against monitors. This suggests that steganographic reasoning too might arise as an unintended side effect of training. Here, we compare how easily models learn steganographic reasoning and these two neighbouring capabilities across three elicitation methods: reinforcement learning, in-context learning, and supervised fine-tuning (SFT).   For most tasks, models learn steganographic reasoning only under SFT, while they learn steganographic messaging and encoded reason
    
[^157]: EngiWorld：前沿智能体在专业工程环境中能交付什么？

    EngiWorld: What Can Frontier Agents Deliver in Professional Engineering Environments?

    [https://arxiv.org/abs/2609.37686](https://arxiv.org/abs/2609.37686)

    该论文提出了首个覆盖完整设计循环的工程智能体基准EngiWorld，涵盖1,301个专家任务、6个工程领域和26个专业软件平台，并引入以工件为中心的自动化评估方法来检验工程成果的几何有效性、物理可行性与规则合规性。

    

    自主智能体在通用计算机使用方面取得了快速进展，但对专业工业工程的可靠自动化仍然遥不可及，因为工程工作流程要求对几何和物理约束进行推理，并处理跨软件和设计阶段保留的依赖关系。我们提出了EngiWorld，这是第一个围绕完整设计循环构建的基准：包含1,301个由专家精心策划的任务，涵盖6个工程领域（CAD、CAE、CAM、BIM、EDA和3D可视化）和26个专业软件平台，同时提供GUI和CLI两种界面，以及从软件选择到开放式任务的6种任务类型。我们进一步引入了一种以工件为中心的评估方法，该方法建立在统一的领域验证器套件之上，能够以编程方式检查最终和中间工件的几何有效性、物理可行性和规则合规性，并通过规范达成度对定量设计任务进行连续评分。

    arXiv:2609.37686v1 Announce Type: new  Abstract: Autonomous agents have made rapid progress in general-purpose computer use, but reliable automation of professional industrial engineering remains out of reach, as engineering workflows demand reasoning over geometric and physical constraints and dependencies preserved across software and design stages. We present EngiWorld, the first benchmark structured around the complete design loop: 1,301 expert-curated tasks spanning 6 engineering domains (CAD, CAE, CAM, BIM, EDA, and 3D visualization) and 26 professional software platforms, with both GUI and CLI interfaces and 6 task types ranging from software-selection to open-ended tasks. We further introduce an artifact-centric evaluation methodology built on a unified domain-verifier suite, which programmatically checks the geometric validity, physical feasibility, and rule compliance of final and intermediate artifacts, and scores quantitative design tasks continuously by specification attai
    
[^158]: 后训练在多语言推理中改变了什么？

    What Does Post-Training Change in Multilingual Reasoning?

    [https://arxiv.org/abs/2609.37104](https://arxiv.org/abs/2609.37104)

    该论文通过对Qwen3模型在十一种语言竞赛数学任务上的审计发现，非英语语言中仅有约15-18%的问题能获得符合语言要求的正确完整解答（英语达92.9%），并通过系统评估十三个模型端点（包括多语言SFT与多种RL奖励设计）来定位多语言推理差距的来源。

    

    开源推理模型在不同语言之间提供的推理能力访问是不平等的。当一个模型能够解决某个问题，却无法用用户的语言给出完整的解答时，语言就成为一种访问障碍，而不仅仅是性能差异的来源。我们对Qwen3的检查点在十一种语言的竞赛数学任务上进行了审计。在十种非英语语言中，在16次采样中仅有15.4-17.9%的问题能得到以所请求语言呈现的、正确且能正常终止的、带有可见推理过程的解答，而英语中这一比例为92.9%。为了找出这种差距的来源，我们评估了来自同一模型家族的十三个端点，涵盖已发布的检查点、两种规模的多语言监督微调（SFT）、受控SFT消融实验，以及三种强化学习（RL）奖励设计。我们联合追踪正确性、语言遵循度、终止能力和交付效率。主要的瓶颈……

    arXiv:2609.37104v1 Announce Type: cross  Abstract: Open-source reasoning models provide unequal access to reasoning capability across languages. When a model can solve a problem but cannot deliver a complete solution in the user's language, language becomes an access barrier rather than merely a source of performance variation. We audit Qwen3 checkpoints on competition-mathematics tasks in eleven languages. Across the ten non-English languages, only 15.4-17.9% of problems receive a correct, terminating solution with visible reasoning in the requested language in any of 16 samples, compared with 92.9% in English. To identify the source of this disparity, we evaluate thirteen endpoints from one model family, spanning released checkpoints, multilingual supervised fine-tuning (SFT) at two scales, controlled SFT ablations, and three reinforcement-learning (RL) reward formulations. We jointly track correctness, language adherence, termination, and delivery efficiency. The dominant bottleneck
    
[^159]: GSM：基于共享全局状态的高效语言建模

    GSM: Efficient Language Modeling with Shared Global State

    [https://arxiv.org/abs/2609.33465](https://arxiv.org/abs/2609.33465)

    GSM 提出了一种将历史信息获取与深度计算分离的因果编码器-解码器架构，通过固定大小的共享全局状态使解码器的注意力开销与缓存成本不受历史长度限制，同时结合依赖感知剪枝降低预填充计算，实现与主流模型相当的高效语言建模。

    

    提升语言模型的效率不仅需要更廉价的运算操作，还需要消除冗余计算。我们认为，有效的建模需要信息的可访问性和计算深度，但不需要跨层重复的历史检索。基于这一原则，我们提出了全局状态模型，这是一种因果编码器-解码器架构，将历史信息获取与深度计算相分离。编码器通过多阶段稀疏检索逐步将长程信息聚合到一个固定大小的共享状态中，而解码器各层则在该状态上进行连续变换，无需重复访问历史信息。这种设计使解码器的注意力开销和缓存成本与历史长度无关，同时依赖感知剪枝进一步减少了预填充计算。在多个模型规模上的实验表明，GSM 在下游性能上可与同等规模的 DeepSe（摘要在此处被截断）相媲美。

    arXiv:2609.33465v3 Announce Type: replace  Abstract: Improving language model efficiency requires not only cheaper operations but also eliminating redundant computation. We argue that effective modeling requires information accessibility and computational depth, but not repeated historical retrieval across layers. Guided by this principle, we introduce the Global State Model (GSM), a causal encoder--decoder architecture that separates historical information acquisition from deep computation. The encoder progressively aggregates long-range information through multi-stage sparse retrieval into a fixed-size shared state, while decoder layers perform successive transformations over this state without repeated historical access. This design makes decoder attention and cache costs independent of history length, while dependency-aware pruning further reduces prefill computation. Experiments across multiple model scales show that GSM achieves downstream performance comparable to matched DeepSe
    
[^160]: 印度母婴护理中可审计的紧急分诊系统

    Auditable Emergency Triage for Maternal and Newborn Care in India

    [https://arxiv.org/abs/2609.09356](https://arxiv.org/abs/2609.09356)

    该论文将LLM紧急分诊系统分解为症状提取与紧急性判断两个可审计的步骤，并引入结构化决策树，解决了大规模母婴护理分诊系统中不透明、难以调试和迭代成本高的问题。

    

    在Noora Health，我们的护士每月在基于WhatsApp的服务上回答超过5万个医疗咨询，该服务为照护者提供按需支持。他们最紧迫的任务是紧急分诊：判断哪些咨询需要立即进行面对面处理。为支持这项工作，我们构建了一个使用大语言模型（LLM）的系统，对消息是否属于紧急情况进行分类，并提供可解释性的理由。但该系统是不透明的：分析错误意味着需要逐条阅读每条消息的推理链，这在我们服务的规模下是不可行的。提示词的任何修改都需要重新运行完整的评估以防止性能退化，这既成本高昂又在运营上极具挑战性。临床医生遵循一棵决策树来做出分诊判断，但这棵决策树从未被记录下来或传递给模型，模型仅依赖于一份平铺的危险体征列表。为解决这些问题，我们将分诊分解为两个步骤：由LLM提取规范化的症状和患者情况，再基于此进行紧急性判断，从而使整个系统变得可审计、可维护，并支持安全的迭代改进。

    arXiv:2609.09356v1 Announce Type: new  Abstract: At Noora Health, our nurses answer more than 50,000 medical queries per month on our WhatsApp-based service that provides caregivers with on-demand support. Their most time-critical task is emergency triage: deciding which queries need immediate in-person attention. To support them, we built a system that uses a large language model (LLM) to classify whether a message is an emergency and provide a rationale for interpretability. But the system was opaque: analyzing mistakes meant reading reasoning chains for each message, which is infeasible at our scale. Prompt changes meant re-running a full evaluation to prevent regressions, which was both costly and operationally challenging. Clinicians follow a decision tree to make this call, but it was never documented or passed to the model, which relied on a flat list of danger signs. To address these issues, we decomposed triage into two steps: an LLM extracts canonical symptoms and patient con
    
[^161]: X-CoSD：通信高效的跨词表协同投机解码

    X-CoSD: Communication-Efficient Cross-Vocabulary Collaborative Speculative Decoding

    [https://arxiv.org/abs/2609.09166](https://arxiv.org/abs/2609.09166)

    提出了X-CoSD框架，通过混合重采样将残差重采样拆分为设备端公共词表区域和服务器端大语言模型专属区域，实现了跨异构词表的无损且通信高效的协同投机解码。

    

    本文研究了协同投机解码，这是一种分布式大语言模型推理框架，其中设备端的小语言模型起草候选词元，服务器端的大语言模型对其进行验证。现有的协同投机解码方法假设小语言模型和大语言模型共享词表，并且由于残差重采样需要在用户设备和边缘服务器之间交换词元分布，会产生巨大的通信负载。为了解决这些限制，我们提出了跨词表协同投机解码，这是一个面向异构小语言模型-大语言模型词表的无损且通信高效的协同投机解码框架。X-CoSD建立在混合重采样（HR）之上，该方法将残差重采样拆分为设备端的公共词表区域和服务器端的大语言模型专属区域，从而只需传输公共词表区域的分布。我们进一步提出了X-CoSD-E，这是一种基于服务器重采样的增强变体。

    arXiv:2609.09166v1 Announce Type: new  Abstract: This paper investigates collaborative speculative decoding (CoSD), a distributed large language model (LLM) inference framework in which an on-device small language model (SLM) drafts candidate tokens and a server LLM verifies them. Existing CoSD methods assume a shared vocabulary between the SLM and the LLM and incur substantial communication load because residual resampling requires token distribution exchange between the user device and the edge server. To address these limitations, we propose cross-vocabulary CoSD (X-CoSD), a lossless and communication-efficient CoSD framework for heterogeneous SLM-LLM vocabularies. X-CoSD is built on hybrid resampling (HR), which splits residual resampling across the common-vocabulary region on the device and the LLM-only region on the server, so that distribution transmission is required only for the common-vocabulary region. We further propose X-CoSD-E, an enhanced variant based on server resampli
    
[^162]: 道德能力先于道德内容：为什么大语言模型智能体缺乏实现连贯对齐的先决条件

    Moral Competence Before Moral Content: Why LLM Agents Lack the Prerequisites for Coherent Alignment

    [https://arxiv.org/abs/2609.05036](https://arxiv.org/abs/2609.05036)

    本文提出判断稳定性、单调性、果断性和帕累托可行性四个结构性条件，用以衡量仅凭行为即可评估的“道德能力”，并揭示前沿大语言模型智能体普遍缺乏实现连贯对齐所需的这一结构性前提。

    

    AI对齐要求AI系统遵循人类的规范、价值观或意图。在价值多元主义的背景下并不存在唯一正确的对齐目标，但一个共同的先决条件是系统的行为表现出一种连贯的政策：即从情境到判断的映射，当情境中的道德相关特征保持不变时该映射保持稳定，而当这些特征发生变化时该映射也随之改变。我们提出了这类连贯政策的四个结构性条件：判断稳定性、单调性、果断性和帕累托可行性。它们共同衡量了一种仅凭行为即可评估的道德能力，无需参照任何道德标准或专家基准，从而构成对齐的结构性底线，而非规范性目标。我们在三个模拟部署场景中演示了该方法，这些场景中的基于大语言模型的智能体面临道德困境。我们在五种类述变体、五个升级等级和三个领域的因子实验设计下评估了九个前沿模型。

    arXiv:2609.05036v1 Announce Type: new  Abstract: AI alignment requires AI systems to adhere to human norms, values, or intentions. Under value pluralism there is no correct target, but a shared prerequisite is that the system's behavior expresses a coherent policy: a mapping from situations to verdicts that is invariant while a situation's morally relevant features are preserved, and sensitive when they change. We introduce four structural conditions for such coherent policies: verdict stability, monotonicity, decisiveness, and Pareto viability. Together they measure a form of moral competence that is evaluable from behavior alone, without reference to a moral standard or expert baseline, forming a structural floor for alignment rather than a normative target. We demonstrate the methodology on three simulated deployments featuring LLM-based agents facing moral dilemmas. Evaluating nine frontier models under a factorial design of five paraphrases, five escalation levels, and three domin
    
[^163]: Lngram v2：具有可解释离散表示的潜在N-元语法记忆

    Lngram v2: Latent N-Gram Memory with Interpretable Discrete Representations

    [https://arxiv.org/abs/2609.03426](https://arxiv.org/abs/2609.03426)

    Lngram v2通过解耦记忆容量与骨干网络宽度、引入上下文感知的分组查询注意力读取机制以及零值Sink和反事实代理梯度等改进，在保留硬离散寻址的同时实现了记忆容量的独立扩展，并成功应用于300亿参数的视觉-语言模型。

    

    Transformer缺乏原生的查找机制，需要通过重复的密集计算来识别和复用局部静态模式。Lngram v1通过离散潜在n-元语法寻址引入了与分词器无关的条件记忆，但其记忆容量与骨干网络宽度相耦合，高昂的参数和激活成本限制了其可扩展性。我们提出Lngram v2，将路由数量、记忆维度和骨干网络宽度进行解耦，并引入上下文感知的分组查询注意力读取机制，从而实现记忆容量的独立扩展。零值Sink和反事实代理梯度进一步提升了读取的选择性和路由的可训练性，同时保留了硬离散寻址。在不同规模的视觉-语言模型（VLM）上的实验显示了一致的性能提升，包括成功扩展至300亿参数的模型。与Lngram v1相比，Lngram v2大幅降低了总参数量和激活……

    arXiv:2609.03426v1 Announce Type: new  Abstract: Transformers lack a native lookup mechanism, requiring repeated dense computation to recognize and reuse local static patterns. Lngram v1 introduces tokenizer-independent conditional memory through discrete latent n-gram addressing, but its memory capacity is coupled with the backbone width, limiting scalability due to high parameter and activation costs. We propose Lngram v2, which decouples the number of routes, memory dimension, and backbone width, and introduces a context-aware grouped-query attention readout to scale memory capacity independently. A zero-value Sink and counterfactual surrogate gradients further improve readout selectivity and routing trainability while preserving hard discrete addressing. Experiments across vision--language models (VLMs) of different scales show consistent improvements, including successful scaling to a 30B-parameter model. Compared with Lngram v1, Lngram v2 substantially reduces both total and acti
    
[^164]: JPO：面向刑事判决预测中结构化法律推理的司法策略优化

    JPO: Juris Policy Optimization for Structured Legal Reasoning in Criminal Judgment Prediction

    [https://arxiv.org/abs/2608.29616](https://arxiv.org/abs/2608.29616)

    提出JPO后训练框架，通过教师监督的标准化四步推理与基于复合奖励的强化学习，实现刑事判决预测中“事实—法条—罪名—量刑”环环相扣的结构化法律推理。

    

    刑事判决预测要求模型从案件事实中推断出适用的法条、罪名和量刑结果。与标准分类任务不同，它涉及一个结构化的推理过程：法条应与事实相匹配，罪名应由法条来论证，量刑结果应与罪名保持一致。现有方法通常只优化最终标签，虽然部分方法尝试评估推理质量，但其评估方式是间接的，往往依赖于大语言模型生成的评分标准，而这些标准反映的是模型内部的偏好，而非法律裁判固有的逻辑结构。我们提出了司法策略优化，这是一个面向中文刑事判决预测中结构化法律推理的后训练框架。JPO首先利用教师模型生成的推理依据来监督一个标准化的四步推理过程，然后应用强化学习，并采用基于标签（与推理过程）的复合奖励机制……（原文摘要在此处截断）

    arXiv:2608.29616v1 Announce Type: new  Abstract: Criminal judgment prediction requires models to infer statutory articles, charges, and sentencing outcomes from case facts. Unlike standard classification tasks, it involves a structured reasoning process in which statutes should be matched with facts, charges should be justified by statutes, and sentencing outcomes should remain consistent with charges. Existing approaches optimize final labels, and while some have attempted to evaluate reasoning quality, their evaluations are indirect, often relying on LLM-generated rubrics that reflect model-internal preferences rather than the inherent logical structure of legal adjudication. We propose Juris Policy Optimization (JPO), a post-training framework for structured legal reasoning in Chinese criminal judgment prediction. JPO first uses teacher-generated rationales to supervise a standardized four-step reasoning process, and then applies reinforcement learning with a composite reward over l
    
[^165]: 作为评分员的LLM评委：基于公开语料的LLM作文评分中严厉度、光环效应、信度与版本不稳定性的预注册审计

    LLM Judges as Raters: A Pre-Registered Audit of Severity, Halo, Reliability, and Version Instability in LLM Essay Scoring on Public Corpora

    [https://arxiv.org/abs/2608.29517](https://arxiv.org/abs/2608.29517)

    该预注册研究首次将LLM作文评委当作教育测量学中的“评分员”进行系统审计，发现不同LLM评分严厉度差异巨大（ENEM量表上跨度达219分）、存在光环效应、与人类评分相关性仅0.47-0.56，且模型版本更新会导致评分严厉度显著漂移，表明仅靠一致性统计无法可靠评估LLM评分质量。

    

    大语言模型（LLM）在学习分析领域越来越多地被用作作文评分者，但其评估几乎完全依赖一致性统计数据。教育测量学警告说，评分员在严厉程度上存在差异，会表现出光环效应，并会随测量工具发生漂移。本研究将LLM评委视为评分员，对两种语言的公开语料库（ENEM/Essay-BR；ASAP）开展了预注册的评分员效应测试套件（多面Rasch严厉度分析、残余光环效应、概化/决策研究、跨版本偏移、差异功能分析），涵盖2,377篇作文、12个评委、4个提供商、5组版本对比及重复实验单元，并以分数张量的形式公开发布。研究发现：评委严厉度在ENEM的0-1000分制上跨度高达219分；在ASAP上，评委小组的分数差异占评分范围的15-33%，而训练有素的人类评分员之间的差距仅接近1%；评委与人类评分的相关性处于缺乏区分度的0.47-0.56区间；所有五组版本对比的严厉度变化均超出家族级置换零假设（最高达133分），且其中一个评委……（摘要原文在此处截断）

    arXiv:2608.29517v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used as essay graders in learning analytics, evaluated almost exclusively with agreement statistics. Educational measurement warns that raters also differ in severity, show halo, and drift as instruments. We treat LLM judges as raters and run a pre-registered rater-effects battery (many-facet Rasch severity, residual halo, generalizability/decision studies, cross-version shifts, differential functioning) on public corpora in two languages (ENEM/Essay-BR; ASAP): 2,377 essays, 12 judges, 4 providers, 5 version contrasts, replicated cells, released as a score tensor. Judge severity spans 219 points on ENEM's 0-1000 scale; on ASAP the panel spread is 15-33% of the score range against a between-trained-human gap near 1%. Judge-human correlations sit in an undiscriminating .47-.56 band. All five version contrasts shift severity beyond a family-wise permutation null (up to 133 points), and one judge
    
[^166]: 语言模型能在“未见”的情况下想象吗？Ekphrasis：衡量纯文本大语言模型的视觉创意构思能力

    Can Language Models Imagine Without Seeing? Ekphrasis: Measuring Visual Creative Ideation in Text-Only LLMs

    [https://arxiv.org/abs/2608.06967](https://arxiv.org/abs/2608.06967)

    该论文提出Ekphrasis基准，首次系统衡量纯文本大语言模型在图像生成之前的视觉创意构思（VCI）能力，发现14个模型相似的整体分数掩盖了各异的创意特征，且基于特定任务锚点的新颖性评估更贴近人类判断。

    

    视觉概念在渲染之前，是通过关于物体、关系、构图和隐喻的选择而逐步形成的。现有的基准测试评估的是语言创造力或最终生成的图像，而对语言模型在图像生成之前的视觉规划能力几乎没有测量。我们将这种能力形式化为“视觉创意构思”，并推出了Ekphrasis——一个涵盖四种视觉操作的400项任务基准。Ekphrasis使用检查清单、Bradley-Terry聚合以及特定任务的“类型化创意图”锚点，对匿名化的方案在有用性、表现力和相对总体分布的新颖性三个维度上进行评分。在14个模型的实验中，相似的总体分数掩盖了各不相同的能力特征：强大的任务适配性和视觉特异性常常与陈旧常见的视觉机制并存。基于特定任务的新颖性锚点与人类判断更为吻合，这表明针对同一任务需求中反复出现的典型解决方案来评估原创性会更加可靠。盲测的人类评估对评分器进行了校准……

    arXiv:2608.06967v2 Announce Type: replace  Abstract: Visual concepts emerge through choices about objects, relations, composition, and metaphor before rendering. Existing benchmarks assess verbal creativity or final images, leaving pre-image visual planning in language models largely unmeasured. We formalize this capability as Visual Creative Ideation (VCI) and introduce Ekphrasis, a 400-task benchmark spanning four visual operations. Ekphrasis scores anonymized plans for Usefulness, Expressiveness, and population-relative Novelty using checklists, Bradley-Terry aggregation, and task-specific Typed Idea Graph anchors. Across 14 models, similar aggregate scores conceal distinct profiles: strong task fit and visual specificity often coexist with familiar visual mechanisms. Task-specific Novelty anchors align more closely with human judgments, showing that originality is more reliably assessed against recurring solutions to the same brief. Blinded human evaluation calibrates the scorer, a
    
[^167]: OPTD：面向少步扩散语言模型的具有一致性引导自适应压缩的在策略转移蒸馏

    OPTD: On-Policy Transition Distillation with Consistency-Guided Adaptive Compression for Few-Step Diffusion Language Models

    [https://arxiv.org/abs/2608.02942](https://arxiv.org/abs/2608.02942)

    该论文提出 OPTD 方法，通过在策略状态收集并利用一致性引导的自适应压缩来决定每次转移的推进幅度，从而在少步扩散语言模型中将教师的多步去噪高效压缩为学生的单步转移，解决离策略监督导致的状态漂移问题。

    

    扩散语言模型（dLLMs）可以并行预测多个 token，但准确的生成仍然需要许多去噪步骤。少步蒸馏通过将教师的多个步骤压缩为学生的单个转移来加速解码。然而，许多现有方法是在离策略轨迹上构建监督信号的。在推理时，学生模型的早期并行承诺会改变后续预测的上下文，因此它实际访问的状态会偏离被监督的状态，尤其是在激进的步数压缩下。在策略蒸馏是解决这种不匹配的自然方法，但它留下了一个悬而未决的问题：每个转移应该推进多远。仅匹配教师的下一个动作会限制压缩程度，而无差别地合并未来的动作则可能违反中间依赖关系。为了解决这一局限性，我们提出了 OPTD（在策略转移蒸馏）。“在策略状态收集”从学生……（原文摘要在此处截断）

    arXiv:2608.02942v2 Announce Type: replace  Abstract: Diffusion language models (dLLMs) can predict many tokens in parallel, but accurate generation still requires many denoising steps. Few-step distillation accelerates decoding by compressing multiple teacher steps into a single student transition. However, many existing methods construct supervision on off-policy trajectories. At inference, the student's early parallel commitments alter the context of later predictions, so the states it actually visits drift away from the supervised ones, especially under aggressive step compression. On-policy distillation is a natural remedy for this mismatch, but it leaves open how far each transition should advance. Matching only the teacher's next action limits compression, while indiscriminately merging future actions can violate intermediate dependencies. To address this limitation, we propose OPTD (On-Policy Transition Distillation). On-Policy State Collection samples partial states from the st
    
[^168]: REFLEX：将扩散语言模型中的MoE推理重新构想为精炼感知的计算分配

    REFLEX: Rethinking MoE Inference as Refinement-Aware Compute Allocation in Diffusion Language Models

    [https://arxiv.org/abs/2608.01784](https://arxiv.org/abs/2608.01784)

    该论文提出REFLEX，一种无需训练的方法，将扩散语言模型中的MoE推理重新视为精炼感知的计算分配，根据词元不断演变的精炼状态动态重组专家计算，从而解决固定路由导致的专家计算与精炼需求不匹配的问题。

    

    混合专家模型通过为每个词元仅激活一小部分专家来增加参数容量，这种条件计算范式使自回归语言模型能够在不按比例增加每词元计算量的情况下扩展模型容量。然而，在扩散语言模型中，每次去噪前向传播都会同时处理所有词元位置，尽管各词元的精炼需求差异悬殊，而默认的固定词元选择路由为它们分配统一的专家预算，造成了专家计算与精炼需求之间的不匹配。因此，我们认为扩散语言模型中的MoE推理应当被理解为一种跨异构词元精炼状态的精炼感知计算分配。我们提出了REFLEX（精炼感知的灵活专家分配），这是一种无需训练的方法，它在保持默认路由器不变的同时，围绕不断演变的词元状态重新组织专家计算。

    arXiv:2608.01784v2 Announce Type: replace  Abstract: Mixture-of-experts (MoE) models increase parameter capacity by activating only a small subset of experts for each token. This conditional-computation paradigm has enabled autoregressive language models to scale model capacity without a proportional increase in per-token computation. In diffusion language models (DLMs), however, each denoising forward jointly revisits all token positions despite their sharply different refinement demands, while the default fixed token-choice routing assigns them a uniform expert budget, creating a mismatch between expert computation and refinement demand. We argue that MoE inference in DLMs should therefore be viewed as refinement-aware compute allocation across heterogeneous token refinement states. We propose REFLEX (\textbf{RE}finement-aware \textbf{FLEX}ible expert allocation), a training-free method that keeps the default router unchanged while reorganizing expert computation around the evolving 
    
[^169]: Cloud-ScPO：基于隐状态几何的半监督偏好优化用于大语言模型推理

    Cloud-ScPO: Hidden-State Geometry for Semi-Supervised Preference Optimization in LLM Reasoning

    [https://arxiv.org/abs/2608.01014](https://arxiv.org/abs/2608.01014)

    本文提出Cloud-ScPO框架，通过利用模型隐状态的几何结构（点云拓扑）在半监督场景下自动挖掘偏好对，无需外部奖励模型，从而提升大语言模型的数学推理能力。

    

    摘要：偏好优化能提升大语言模型（LLMs）的数学推理能力，但可靠的“选定-拒绝”对通常需要验证答案、人工标注或外部奖励模型。我们探讨了在半监督设置下，是否可以从模型内部表示几何中直接推导出偏好监督信号。我们的分析表明，跨不同数学问题生成的推理轨迹会形成结构化的全局点云，其中正确与错误的轨迹展现出不同的几何组织方式。基于这一观察，我们提出了Cloud-ScPO，一种拓扑引导的偏好挖掘框架，利用少量标注数据构建多个正确和错误的参考“云”。每条轨迹通过平均池化的隐状态表示，并使用组件级软k近邻度量（在连通性诱导的组件上取平均）进行评分。

    arXiv:2608.01014v2 Announce Type: replace-cross  Abstract: Preference optimization improves mathematical reasoning in large language models (LLMs), but reliable chosen-rejected pairs usually require verified answers, human annotations, or external reward models. We investigate whether preference supervision can instead be derived from the model's internal representation geometry in a semi-supervised setting. Our analysis shows that reasoning trajectories generated across different mathematical problems form structured global point clouds in which correct and incorrect trajectories exhibit different geometric organization. Based on this observation, we propose Cloud-ScPO, a topology-guided preference-mining framework that uses a small labeled set to construct multiple correct and incorrect reference Clouds. Each trajectory is represented by a mean-pooled hidden state and scored against connectivity-induced components using a component-level soft $k$-nearest-neighbor measure averaged acr
    
[^170]: Select-And-Extract（SANE）：一种用于检索增强生成的轻量级插件

    Select-And-Extract: A Lightweight Plugin for Retrieval-Augmented Generation

    [https://arxiv.org/abs/2608.00658](https://arxiv.org/abs/2608.00658)

    本文提出了一种轻量级的检索增强生成插件 SANE，它通过让语言模型基于摘要从更广泛的候选集中筛选最优候选来解决检索失败问题，从而获得比原始检索器更好的召回率，并同时应对阅读失败问题。

    

    语言模型（LM）系统的检索增强生成（RAG）从根本上存在两种失败模式：检索失败和阅读失败。前者未能从外部语料库中召回正确的信息片段，后者则在检索到正确信息的情况下仍无法产生正确答案。一些方法通过结构化索引来应对检索失败，但可能受到固定结构泛化能力有限的限制。一些方法通过查询时结构化来应对阅读失败，但通常需要大量的语言模型调用，并且严重依赖语言模型的能力。为此，我们提出了 Select-ANd-Extract（SANE），一个简单而有效的 RAG 插件。针对检索失败，我们使用语义检索器检索范围更广的候选集合，并利用语言模型根据候选的摘要选择排名靠前的候选，这比原始检索器获得了更好的召回率。针对阅读失败，我们……（原文摘要在此处截断）

    arXiv:2608.00658v2 Announce Type: replace  Abstract: Retrieval-augmented generation (RAG) for language model (LM) systems fundamentally has two failure modes: retrieval failure and reading failure. The former fails to recall the right pieces of information from the external corpus, and the latter fails to produce the correct answer although the right information is retrieved. Some methods perform structured indexing for retrieval failure, but may suffer from limited generalization of the fixed structures. Some methods perform query-time structuring for reading failure, but typically require a lot of LM calls and rely heavily on the LM's capability. To this end, we propose Select-ANd-Extract (SANE), a simple yet effective plugin for RAG. For the retrieval failure, we retrieve a wide set of candidates with a semantic retriever, and leverage the LM to select the top candidates based on their synopses, which yields better recall than the original retriever. For the reading failure, we perf
    
[^171]: 面向空中MLLM智能体的零样本任务级评估

    Zero-Shot Mission-Level Evaluation for Aerial MLLM Agents

    [https://arxiv.org/abs/2607.22014](https://arxiv.org/abs/2607.22014)

    论文提出MissionBench基准，首次对26个多模态大语言模型在空中3D环境中进行零样本任务级评估，发现多数模型完成率不足10%，最佳模型成功率为58.9%（人类为91.1%），揭示了通用MLLM在长时程具身任务上的巨大差距。

    

    多模态大语言模型（MLLM）正日益成为具身智能体的核心推理模块，然而通用模型能否仅凭单一高层指令解决长时程具身任务仍不清楚。我们提出了MissionBench，这是一个用于在空中3D环境中对MLLM进行任务级评估的基准。它包含150个任务，涵盖六种类型的仿真环境和四个任务族。智能体必须仅依靠第一人称观察和自身动作历史来自主规划、导航并报告结果，且无需针对空中场景的微调。在评估的26个开源与闭源权重MLLM中，大多数模型完成不到10%的测试任务，而最强的模型成功率达58.9%，相比之下人类表现为91.1%。尽管不同模型家族之间存在较大差异，但在密集型的Qwen 3.5家族中，性能随参数量增长而提升，新一代模型通常优于其前代。

    arXiv:2607.22014v2 Announce Type: replace  Abstract: Multimodal Large Language Models (MLLMs) are emerging as core reasoning modules for embodied agents, yet it remains unclear how well general-purpose models can solve long-horizon embodied tasks from a single high-level instruction. We introduce MissionBench, a benchmark for mission-level evaluation of MLLMs in aerial 3D environments. It comprises 150 missions across six types of simulation environments and four task families. Agents must autonomously plan, navigate, and report outcomes using only egocentric observations and their action history, without aerial-specific fine-tuning. Among the 26 open- and closed-weight MLLMs evaluated, most complete fewer than 10% of the test missions, but the strongest reach a success rate of up to 58.9%, compared to 91.1% human performance. Despite large variations between model families, performance grows with parameter count within the dense Qwen 3.5 family, and newer generations generally outperf
    
[^172]: 预训练数据可通过计算宣传手段被投毒

    Pretraining Data Can Be Poisoned through Computational Propaganda

    [https://arxiv.org/abs/2607.15267](https://arxiv.org/abs/2607.15267)

    论文提出HalfLife测量框架，证明攻击者可通过公开讨论接口注入第三方内容大规模污染预训练网络数据，估计最高3.5%的最终训练文档可能受影响，并在6500万至13亿参数的模型上验证了这种行为偏移在不同规模下的一致性。

    

    我们展示了利用现有网页基础设施对大规模且异构的开放网络实施投毒攻击的可行性。具体而言，我们证明了通过公开讨论接口注入第三方内容可以大规模地污染网络爬取数据——这是现代预训练的主要数据来源。为此，我们提出了HalfLife，这是一个通过分析注入机会以及毒害数据在数据管道中的存留情况来估计预训练数据脆弱性的测量框架。将HalfLife应用于Common Crawl网页，我们估计最终网络训练文档中高达3.5%的内容可能受到此类毒害的影响。在网络规模下，其影响的文档数量可能超过整个维基百科作为数据来源的贡献量。最后，我们在含有少量评论投毒的网页上预训练了从6500万到13亿参数的一系列模型，并发现模型行为在不同规模下出现一致的变化。投毒的可行性

    arXiv:2607.15267v2 Announce Type: replace  Abstract: We demonstrate the feasibility of poisoning attacks on the massive and heterogeneous open web via the existing infrastructure of webpages. Specifically, we show that third-party content injection through public discussion interfaces can scalably poison scraped web data, the dominant data source of modern pretraining. To do this, we introduce HalfLife, a measurement framework for estimating pretraining data vulnerability through analysis of injection opportunities and poison survival through data pipelines. Applying HalfLife to Common Crawl webpages, we estimate that up to 3.5% of final web training documents can be affected by this poison. At web scale, this can affect more documents than all of Wikipedia as a contributing data source. Finally, we pretrain a ladder of 65M to 1.3B parameter models on web pages with small rates of comment poisoning, and find consistent shifts in model behavior across scale. The feasibility of poisoning
    
[^173]: 量化基于大语言模型的公共话语立场分析中不稳定性的来源

    Quantifying the Sources of Instability in LLM-Based Stance Analysis of Public Discourse

    [https://arxiv.org/abs/2607.10846](https://arxiv.org/abs/2607.10846)

    该研究量化了基于LLM的公共话语立场分析中不稳定的两大来源（预处理流程与测量工具），发现预处理流程引入的不稳定性主要集中于视频样本量较少的说话人身上。

    

    计算社会科学日益依赖自动化的预处理流程——说话人分离（diarization）、ASR 转录文本清洗、句子切分——来将原始媒体转化为可分析的文本。当这些流程对相同输入产生不同输出时，会出现两种不同的不稳定性来源：预处理流程本身（说话人分离方法、切分规则）和下游测量工具（LLM 标注 vs. 关键词词库）。本研究利用来自五个领域 41 位公众人物的 256 个 YouTube 访谈，比较了两种说话人分离流程和两种测量方法，所有方法均针对情感效价与认知情态之间的耦合关系。研究发现：（1）预处理流程的敏感性集中在视频样本有限的说话人身上（N ≤ 5）；对于样本量最大的四位说话人（N ≥ 16），流程导致的 r(neg, emph) 平均绝对变化较……（摘要原文在此处截断）

    arXiv:2607.10846v2 Announce Type: replace  Abstract: Computational social science increasingly relies on automated preprocessing pipelines -- speaker diarization, ASR transcript cleaning, sentence segmentation -- to convert raw media into analyzable text. When these pipelines produce different outputs from the same input, two distinct sources of instability can arise: the preprocessing pipeline itself (diarization method, segmentation rules) and the downstream measurement instrument (LLM annotation vs.\ keyword lexicon). Using 256 YouTube interviews across 41 public figures from five domains, we compare two speaker-diarization pipelines and two measurement methods, all targeting the coupling between affective valence and epistemic modality. We find that (1) preprocessing pipeline sensitivity is concentrated in speakers with limited video samples (N $\leq 5$); for the four best-sampled speakers (N $\geq 16$), the mean absolute pipeline-induced change in $r(\text{neg}, \text{emph})$ is o
    
[^174]: DynaKRAG：多跳检索增强生成中可学习证据控制的统一框架

    DynaKRAG: A Unified Framework for Learnable Evidence Control in Multi-Hop Retrieval-Augmented Generation

    [https://arxiv.org/abs/2607.06507](https://arxiv.org/abs/2607.06507)

    DynaKRAG提出了一个统一框架，通过学习状态条件策略动态控制证据获取与答案生成，显著提升了多跳RAG的效率与准确性。

    

    多跳检索增强生成（RAG）顺序获取证据，每个文档贡献支持事实、桥梁实体、查询细化或回答问题的充分证据。证据获取可能涉及迭代检索、查询重构、证据评估和充分性检查。我们引入了DynaKRAG，一个统一的证据-动作框架，学习共享的状态条件策略来协调这些操作。在每一步，确定性有效性层构建可执行动作集，学习的延续门在答案生成和进一步证据获取之间选择，学习的优势评分器根据相对于即时答案生成的预测增益对可行证据操作进行排序。所选操作更新共享状态，并可能启用其他操作。在HotpotQA、2Wiki和MuSiQue上，使用Qwen2.5-7B、GPT-4o-mini和Llama-3.1-8B，Dy

    arXiv:2607.06507v2 Announce Type: replace  Abstract: Multi-hop retrieval-augmented generation (RAG) acquires evidence sequentially, with each document contributing supporting facts, bridge entities, query refinements, or sufficient evidence for answering. Evidence acquisition can involve iterative retrieval, query reformulation, evidence assessment, and sufficiency checking. We introduce DynaKRAG, a unified evidence-action framework that learns a shared state-conditioned policy for coordinating these operations. At each step, a deterministic validity layer constructs the executable action set, a learned continuation gate selects between answer generation and further evidence acquisition, and a learned advantage scorer ranks feasible evidence operations by their predicted gain relative to immediate answer generation. The selected operation updates the shared state and may enable additional operations. Across HotpotQA, 2Wiki, and MuSiQue with Qwen2.5-7B, GPT-4o-mini, and Llama-3.1-8B, Dy
    
[^175]: 语言模型作为任务特定知识库：一项可解释性分析

    LMs as Task-Specific Knowledge Bases: An Interpretability Analysis

    [https://arxiv.org/abs/2606.27237](https://arxiv.org/abs/2606.27237)

    研究发现语言模型以任务特定的方式编码知识，同一事实在不同任务中依赖不同的参数子集，且思维链推理通过调用任务特定参数以外的参数来发挥作用。

    

    语言模型（LMs）捕获了大量适用于多种任务的事实性知识，这促使人们将其参数视为一种知识库。知识库的一个重要特性是，针对同一事实的不同查询应返回一致的结果，且这些结果源自单一的真实来源。我们通过行为分析和机制分析来探究语言模型是否满足这一特性。结果表明，语言模型以任务特定的方式编码知识。在行为层面，在一个任务上习得的事实通常不会在训练过程中同时出现在其他任务上。参数定位实验提供了一种机制解释，揭示了同一事实在不同任务下对应不同的参数子集。最后，我们展示了思维链推理的部分有效性源于它调用了与评估任务相关的任务特定参数之外的参数。我们的发现表明，模型“知道什么”以及“如何知道”是紧密耦合的。

    arXiv:2606.27237v1 Announce Type: new  Abstract: Language models (LMs) capture large amounts of factual knowledge applicable to a wide range of tasks, motivating the view of their parameters as a knowledge base. An important property of knowledge bases is that different queries for the same fact return consistent results, drawing on a single source of truth. We investigate whether LMs satisfy this property through behavioral and mechanistic analyses. Our results suggest that they encode knowledge in a task-specific manner. Behaviorally, facts acquired on one task frequently fail to co-emerge on others during training. Parameter localization experiments suggest a mechanistic explanation, revealing distinct parameter subsets underlying different tasks for the same fact. Finally, we show that chain-of-thought reasoning draws part of its effectiveness from engaging task-specific parameters beyond those tied to the evaluation task. Our findings suggest that what the model knows and how it i
    
[^176]: 鸽笼效应：糟糕的提示如何损害模型，导致崩溃与错误

    Pigeonholing: how bad prompts hurt models, causing collapse and mistakes

    [https://arxiv.org/abs/2606.24267](https://arxiv.org/abs/2606.24267)

    本文揭示了“鸽笼效应”——即非恶意的不良上下文（如用户建议或先前错误回答）会导致大语言模型性能显著下降（最高达40%）、模式崩溃和答案收敛，并系统验证了其在不同模型和任务中的普遍性。

    

    arXiv:2606.24267v3 公告类型：替换  摘要：尽管上下文学习通常被证明在大型语言模型（LLMs）中有效，但不良上下文可能导致性能下降和模式崩溃，我们将这一现象称为“鸽笼效应”。**非恶意的**不良上下文可能在没有恶意越狱意图的情况下发生：例如，用户要求模型证明一个错误的数学定理，或未能纠正模型的有缺陷代码。具体而言，我们在两种场景中研究了“鸽笼效应”：（1）当用户提出建议时，（2）当对话上下文包含助手之前的（错误）回答时。我们在10个可验证和开放式任务中，使用10个不同模型的实验表明，鸽笼效应以多种方式显现：（1）重复上下文中的错误答案（导致38-40%的性能下降），（2）在编码和文本生成中收敛于狭窄的答案集而不探索替代方案，以及（3）在共同主题上翻转立场。

    arXiv:2606.24267v3 Announce Type: replace  Abstract: While in-context learning is generally shown to be effective in Large Language Models (LLMs), bad contexts can cause performance degradation and mode collapse, a phenomenon we call "pigeonholing." **Unintentionally bad** contexts can happen without malicious jailbreaking intents: For example, a user asks the model to justify an incorrect math theorem or fails to correct the model's buggy code. Specifically, we investigate ``pigeonholing" in two scenarios: (1) when the user suggests a solution, and (2) when the conversation context includes the assistant's previous (incorrect) responses. Our experiments across 10 verifiable and open-ended tasks with 10 different models show that pigeonholing manifests in several ways: (1) repeating the incorrect answers from context (leading to 38-40% performance drop), (2) converging on a narrow set of answers in coding and text generation without exploring alternatives, and (3) flipping stance on co
    
[^177]: 基于图灵奖励学习用户模拟器

    Learning User Simulators with Turing Rewards

    [https://arxiv.org/abs/2606.19336](https://arxiv.org/abs/2606.19336)

    提出基于图灵测试的强化学习方法Turing-RL，通过判别性图灵奖励训练用户模拟器，使其生成与真实用户难以区分的回复，并在对话和论坛两个领域取得优于基线方法的效果。

    

    在交互环境中学习模拟人类用户，可以推动智能助手训练、个性化系统评估、社会科学研究等多个领域的发展。现有方法通常通过训练大型语言模型来匹配单一的真实用户回复，要么最大化对数概率，要么使用相似性奖励。我们提出Turing-RL：一种基于图灵测试的强化学习方法，用于训练用户模拟器模型。Turing-RL使用一个判别性的图灵奖励，并借助LLM评判器，根据用户历史记录评估生成的回复与真实用户回复的不可区分性得分，用户模拟器LLM通过这种奖励学习生成与用户可能说出的话无法区分的回复。在两个不同领域——对话聊天和Reddit论坛讨论中，我们发现Turing-RL在LLM评估和人类评估上均持续优于基线方法。

    arXiv:2606.19336v2 Announce Type: replace  Abstract: Learning to simulate human users in interactive settings could advance the training of agent assistants, evaluation of personalization systems, research in the social sciences, and more. Existing approaches generally do so by training a large language model (LLM) to match a single ground truth response, either by maximizing the log probability or by using a similarity reward. We instead propose Turing-RL: a Turing-Test-based reinforcement learning approach for training user simulator models. Turing-RL uses a discriminative Turing reward with an LLM judge to score how indistinguishable a generated response is from the real user's given the user's history, and the user simulator LLM learns to produce responses indistinguishable from what the user could have said with such rewards. Across two different domains--conversational chat and Reddit forum discussion--we find that Turing-RL consistently outperforms baseline methods on both LLM a
    
[^178]: LoHoSearch：超越人类难度上限的长程搜索智能体基准测试

    LoHoSearch: Benchmarking Long-Horizon Search Agents Beyond the Human Difficulty Ceiling

    [https://arxiv.org/abs/2606.12837](https://arxiv.org/abs/2606.12837)

    本文提出LoHoSearch基准，通过从含762万实体的维基百科知识图谱中自动采样子图并验证答案唯一性，构建了544个涵盖七个领域、难度超越人类出题上限的长程深度搜索智能体测试问题。

    

    arXiv:2606.12837v3 公告类型：替换 摘要：大语言模型智能体能力的快速进步推动了针对深度搜索智能体的日益具有挑战性的基准测试的发展。为这些基准构建高质量问题通常依赖于劳动密集型的专家撰写，以确保事实有效性和足够的难度。为了实现这一过程的自动化，我们推出了 LoHoSearch（长程搜索智能体），这是一个包含 544 个经自动验证并人工审核的问题的基准，涵盖七个领域。其自动化流程从一个包含 762 万个实体、基于维基百科构建的知识图谱（KG）中采样树状和图状结构的子图。该知识图谱能够系统性地控制候选集大小和约束结构，从而塑造问题难度，同时支持在整个图谱范围内进行答案唯一性检查，以帮助确保问题的有效性。采样得到的子图随后被转换为自然语言问题，其……

    arXiv:2606.12837v3 Announce Type: replace  Abstract: Rapid advances in the agentic capabilities of large language models have spurred the development of increasingly challenging benchmarks for deep search agents. Constructing high-quality questions for these benchmarks often relies on labor-intensive expert authoring to ensure factual validity and sufficient difficulty. To automate this process, we introduce LoHoSearch (Long-Horizon Search Agents), a benchmark comprising 544 automatically verified and human-reviewed questions across seven domains. Its automated pipeline samples tree- and graph-structured subgraphs from a Wikipedia-derived knowledge graph (KG) containing 7.62 million entities. The KG enables systematic control over candidate-set sizes and constraint structures to shape question difficulty, while supporting answer uniqueness checks across the full graph to help ensure question validity. The sampled subgraphs are then converted into natural-language questions, which under
    
[^179]: 超越API：探究多模态大语言模型在物理工具使用中的能力极限

    Beyond APIs: Probing the Limits of MLLMs in Physical Tool Use

    [https://arxiv.org/abs/2606.10803](https://arxiv.org/abs/2606.10803)

    提出了PTU-Bench基准，通过涵盖多领域的2,510个查询和2,687种真实物理工具，系统评估多模态大语言模型识别物理工具以及规划多步骤工具使用的能力。

    

    多模态大语言模型（MLLMs）擅长调用数字API，并日益成为具身智能的“大脑”，指挥机器人与物理世界进行交互。在这类具身场景中，物理工具的使用是一项核心能力，它是MLLMs协助人类完成现实世界任务的能力基础。尽管意义重大，MLLMs在物理工具使用方面的熟练程度却在很大程度上尚未被探索。为填补这一空白，我们提出了PTU-Bench——物理工具使用基准，旨在评估MLLMs理解真实场景、识别物理工具，尤其是规划多步骤工具使用的能力。PTU-Bench包含2,510个查询，涵盖2,687种真实世界的物理工具，横跨制造、电气作业、农业和医疗保健等多个领域。我们从两个主要维度对模型进行评估：1）识别场景中出现的所有物理工具；2）规划工具的使用序列。

    arXiv:2606.10803v2 Announce Type: replace-cross  Abstract: Multimodal Large Language Models (MLLMs) excel at utilizing digital APIs and increasingly serve as the "brain" of embodied AI, instructing robots to interact with the physical world. In such embodied settings, a central capability is the use of physical tools, which underpins MLLMs' ability to assist humans in real-world tasks. Despite its importance, MLLMs' proficiency in physical tool use remains largely unexplored. To address this gap, we introduce PTU-Bench, the Physical Tool-Use benchmark designed to evaluate MLLMs' ability to comprehend real-world scenarios, identify physical tools, and especially to plan their multi-step use. PTU-Bench comprises 2,510 queries over 2,687 real-world physical tools spanning diverse domains, including manufacturing, electrical work, agriculture, and healthcare. We evaluate models along two primary dimensions: 1) recognizing all physical tools present in the scene, and 2) planning the tool se
    
[^180]: 从上下文感知到冲突感知：面向大语言模型知识冲突的对比解码方法泛化

    From Context-Aware to Conflict-Aware: Generalizing Contrastive Decoding for Knowledge Conflict in LLMs

    [https://arxiv.org/abs/2606.10298](https://arxiv.org/abs/2606.10298)

    该论文提出将大语言模型的解码从上下文感知重构为冲突感知的权威分配，通过先验与上下文logits的仿射组合构建统一现有对比解码方法的幂函数族，并揭示了插值与外推两种模式的内在不对称性以更好地处理知识冲突。

    

    外部上下文与参数化先验之间的冲突仍然是大语言模型可靠生成面临的核心挑战。现有的对比解码方法依赖于上下文感知放大，即使上下文诱导的logit偏移指向错误答案，也会将其放大。为此，我们将解码重新定义为冲突感知的权威分配，利用冲突信号来调整先验与上下文的相对权重。我们证明，以权重 $1-\tau$ 和 $\tau$ 对先验和上下文的logits进行仿射组合可以产生一个幂函数族。该函数族统一了现有的对比解码方法，并可划分为插值和外推两种模式。这两种模式表现出固有的不对称性：插值将两个端点之间的成对token对数几率（log odds）限制在一定范围内，而外推则会将上下文偏移放大至超出上下文条件端点。为了研究这种不对称性，我们引入了TriState-Bench，一个模……（原文摘要在此截断）

    arXiv:2606.10298v2 Announce Type: replace  Abstract: Conflicts between external context and parametric priors remain a central challenge for reliable generation in large language models. Existing contrastive decoding methods rely on context-aware amplification, magnifying context-induced logit shifts even when they favor an incorrect answer. We therefore recast decoding as conflict-aware authority allocation, using conflict signals to adjust the relative weights of the prior and context. We show that an affine combination of prior and context logits with weights $1-\tau$ and $\tau$ yields a power family. This family unifies existing contrastive decoding methods and separates into two regimes, interpolation and extrapolation. They exhibit an inherent regime asymmetry: interpolation bounds pairwise token log odds between the two endpoints, whereas extrapolation amplifies contextual shifts beyond the context-conditioned endpoint. To study this asymmetry, we introduce TriState-Bench, a mod
    
[^181]: FederatedSkill：面向智能体技能演化的联邦学习

    FederatedSkill: Federated Learning for Agentic Skill Evolution

    [https://arxiv.org/abs/2606.03143](https://arxiv.org/abs/2606.03143)

    提出FederatedSkill框架，以语义技能差异（结构化补丁）作为联邦通信的基本单元，在保护隐私的同时实现个性化、协作式的智能体技能演化。

    

    现代LLM智能体日益依赖技能库来处理复杂任务，使技能演化成为自我改进的主要驱动力。然而，孤立的单用户任务流缺乏构建全面技能所需的多样性。虽然跨用户协作可以克服这一数据瓶颈，但当前的轨迹共享方法会损害用户隐私，并强加一个统一的全局技能库，无法适应客户端的异构性。我们提出了FederatedSkill，一个面向协作式智能体演化的隐私保护框架。超越原始轨迹共享，FederatedSkill利用语义技能差异——即本地技能库之上的结构化补丁——作为通信的基本单元。在服务器端，一个演化智能体聚合这些补丁，动态建模特定客户端的能力边界，从而促进严格个性化的技能演化，而非次优的全局平均水平。

    arXiv:2606.03143v2 Announce Type: replace-cross  Abstract: Modern LLM agents increasingly rely on skill libraries to handle complex tasks, making skill evolution a primary driver of self-improvement. However, isolated single-user task streams lack the diversity required to build comprehensive skills. While cross-user collaboration can overcome this data bottleneck, current trajectory-sharing approaches compromise user privacy and impose a uniform global library that fails to accommodate client heterogeneity. We introduce FederatedSkill, a privacy-preserving framework for collaborative agent evolution. Moving beyond raw trajectory sharing, FederatedSkill utilizes semantic skill diffs, structured patches over local libraries, as the fundamental unit of communication. On the server side, an evolution agent aggregates these patches to dynamically model client-specific capability boundaries, facilitating strictly personalized skill evolution rather than a suboptimal global average. Evaluate
    
[^182]: 一致性最大化提升多元对齐效果

    Coherence Maximization Improves Pluralistic Alignment

    [https://arxiv.org/abs/2606.03110](https://arxiv.org/abs/2606.03110)

    该研究提出以目标角色为条件实施内部一致性最大化（ICM），在无人工监督的情况下生成高度连贯的角色专属上下文示例，并证明示例集的连贯性（而非仅标签正确性）是多元对齐泛化性能的关键，其效果可与人工标注的黄金示例相媲美。

    

    将人工智能系统与多样化的人类价值观对齐，需要以具体示例为基础的价值规范，但在缺乏大量人工监督的情况下生成这类示例仍是一个悬而未决的挑战。我们认为，单个标签的正确性并非唯一重要的属性：一个示例集还应当是连贯的，即其标签在模型下是相互可预测的。我们通过以目标角色为条件来实施内部一致性最大化（ICM），从而在无需人工监督的情况下生成特定角色的上下文示例。由于标签准确性在构造上保持恒定，在涵盖分类、偏好和开放式生成的四个基准测试上，以及在三个模型家族（各两种规模）的实验中，更连贯的示例集均比较不连贯的示例集展现出显著更好的泛化能力。因此，无监督的一致性最大化能够达到与黄金监督的上下文示例相当的效果。

    arXiv:2606.03110v3 Announce Type: replace  Abstract: Aligning AI systems with diverse human values requires value specifications grounded in concrete examples, but generating such examples without extensive human supervision remains an open challenge. We argue that the correctness of individual labels is not the only property that matters: an example set should also be coherent, meaning that its labels are mutually predictable under the model. We operationalize this by conditioning Internal Coherence Maximization (ICM) on a target persona, yielding persona-specific in-context examples without human supervision. With label accuracy held fixed by construction, more coherent example sets generalize substantially better than less coherent ones, across four benchmarks spanning classification, preference, and open-ended generation, and across three model families at two scales each. As a consequence, unsupervised coherence maximization matches gold-supervised in-context examples on the same 
    
[^183]: 误导比纠错更容易：大语言模型从众行为中的有害修正与有益修正

    Easier to Mislead Than to Correct: Harmful and Beneficial Revision in LLM Conformity

    [https://arxiv.org/abs/2606.01637](https://arxiv.org/abs/2606.01637)

    该研究通过受控实验发现，大语言模型存在明显的从众倾向——同侪的一致意见更容易误导原本回答正确的模型，而不是帮助纠正原本回答错误的模型。

    

    大语言模型经常被要求在看到其他模型的回答后重新考虑自己的答案，例如在多智能体系统和“大模型作为评判者”（LLM-as-a-Judge）流水线中。一个关键风险是从众性：模型可能仅仅因为其他模型一致赞同另一个答案而放弃自己的答案。先前的研究表明，大语言模型往往会向多数答案的方向进行修正，但这些修正究竟是纠正了错误，还是同样频繁地引入了新错误，目前仍不清楚。在本文中，我们开展了一项受控研究：大语言模型首先回答一个问题，然后在做出最终决定之前看到模拟的同侪回答。我们操纵了两种社会线索——共识结构以及分配给同侪的权威标签，并测量它们如何影响有益修正与有害修正。在四个开源权重大语言模型和七个问答数据集上，我们发现，同侪的一致意见使得误导原本回答正确的模型要比纠正原本回答错误的模型容易得多。权威……（原文摘要在此处被截断）

    arXiv:2606.01637v3 Announce Type: replace-cross  Abstract: Large language models are often asked to reconsider answers after seeing responses from other models, such as in multi-agent systems and LLM-as-a-Judge pipelines. A key risk is conformity: a model may abandon its own answer simply because others agree on a different one. Prior studies show that LLMs often revise toward a majority answer, but it remains unclear whether these revisions help correct mistakes as often as they introduce new errors. In this paper, we conduct a controlled study in which an LLM first answers a question, then sees simulated peer responses before making a final decision. We manipulate two social cues: consensus structure and authority labels assigned to peers, and measure how they influence beneficial and harmful revisions. Across four open-weight LLMs and seven QA datasets, we find that peer agreement makes it much easier to mislead initially correct models than to correct initially wrong ones. Authorit
    
[^184]: 迈向超越以英语为中心开发的大语言模型

    Toward LLMs Beyond English-Centric Development

    [https://arxiv.org/abs/2605.15613](https://arxiv.org/abs/2605.15613)

    大语言模型严重偏向英语，且持续预训练相比从头训练并无成本优势，因此未来LLM发展需要加大对各语言模型的专门投入。

    

    通过对开放权重大型语言模型（LLMs）所生成序列的分析，我们证明了大语言模型严重偏向英语。虽然持续预训练通常被用于将大语言模型适配到目标语言，但我们发现，即使是在提升对目标语言文化理解方面，它相比从头训练也不具备成本优势。这些发现表明，在未来大语言模型的开发中，针对每种语言的专门投资可能变得越来越重要，而不是主要依赖以英语为中心资源的扩展。

    arXiv:2605.15613v2 Announce Type: replace  Abstract: Through an analysis of sequences generated by open-weight large language models (LLMs), we demonstrate that LLMs are heavily biased toward English. While continual pre-training is commonly used to adapt LLMs to a target language, we show that it does not offer a cost advantage over training from scratch, even for improving cultural understanding in the target language. These findings suggest that dedicated per-language investment may become increasingly important for future LLM development, rather than relying primarily on the expansion of English-centric resources.
    
[^185]: 隐喻并非注意力所需的一切

    Metaphor Is Not All Attention Needs

    [https://arxiv.org/abs/2605.12128](https://arxiv.org/abs/2605.12128)

    本文通过对 Qwen3-14B 注意力模式的可解释性分析——包括诗歌修辞手法的输入级消融实验和一种新颖的可解释注意力图向量表示——揭示了文学式越狱为何能以诗歌化改写绕过大语言模型的安全机制。

    

    大型语言模型越来越多地被部署在安全关键型应用中，在这些场景下，抵御对抗性攻击至关重要。尽管后训练使模型对此类攻击更加鲁棒，但最新证据表明，风格上的改写（例如诗歌化转换）仍然能够以惊人的有效性绕过安全机制。这引出了一个核心问题：为什么文学式越狱会成功？我们研究了其有效性究竟取决于特定的诗歌修辞手法、取决于模型未能识别文学格式，还是取决于模型处理风格不规则提示方式上更深层次的变化。我们以开源权重的 Qwen3-14B 为案例，通过对其注意力模式的可解释性分析来解决这一问题。研究分三步进行：我们开展输入层面的消融实验，以评估单个诗歌修辞手法及其组合的贡献；我们构建了一种新颖的、可解释的注意力图向量表示；我们……

    arXiv:2605.12128v2 Announce Type: replace  Abstract: Large language models are increasingly deployed in safety-critical applications, where resisting adversarial attacks is essential. Although post-training makes models more robust to such attacks, recent evidence shows that stylistic reformulations, such as poetic transformation, can still bypass safety mechanisms with alarming effectiveness. This raises a central question: why do literary jailbreaks succeed? We investigate whether their effectiveness depends on specific poetic devices, on a failure to recognize literary formatting, or on deeper changes in how models process stylistically irregular prompts. We address this through an interpretability analysis of attention patterns in Qwen3-14B as an open-weight case study. In three steps: we perform input-level ablation studies to assess the contribution of individual poetic devices and their combinations; we construct a novel interpretable vector representation of attention maps; we 
    
[^186]: 为什么LLM遗忘是脆弱的？曲率视角与低曲率遗忘方法

    Why LLM Unlearning Is Fragile? A Curvature Perspective and Low-Curvature Unlearning

    [https://arxiv.org/abs/2605.11685](https://arxiv.org/abs/2605.11685)

    本文揭示了LLM遗忘脆弱性的根源——现有方法只改变高曲率的主导成分而留下低曲率的次要成分几乎不变，并提出低曲率遗忘方法LCU在表征和参数两个层面共同阻断这一“遗忘捷径”，实现有效遗忘并抵御重新学习攻击。

    

    大语言模型（LLM）的遗忘（unlearning）在面对重新学习攻击时仍然十分脆弱，然而这种脆弱性背后的机制尚未被充分理解。通过考察遗忘和重新学习过程中内部表征的演化方式，我们发现了一条“遗忘捷径”：现有方法主要改变主导成分，而几乎不触及次要成分；而重新学习带来的逆转集中在主导成分上，次要成分几乎无法恢复。我们将这一捷径追溯到表征和权重层面的局部重新学习曲率：高曲率的更新会迅速逆转，而低曲率的更新则能抵抗恢复。基于这一分析，我们提出了低曲率遗忘方法（Low-Curvature Unlearning, LCU），在表征和参数两个层面共同阻断这一捷径。在三个LLM系列和三个基准上的实验表明，LCU能够持续实现有效遗忘，并对重新学习攻击表现出强大的抵抗力。

    arXiv:2605.11685v3 Announce Type: replace  Abstract: Large language model (LLM) unlearning remains fragile against relearning attacks, yet the mechanism behind this fragility is poorly understood. By examining how internal representations evolve during unlearning and relearning, we uncover an unlearning shortcut: existing methods predominantly shift dominant components while leaving minor components largely untouched, and relearning reversals concentrate in dominant components while minor components recover little. We trace this shortcut to local relearning curvature across representations and weights: high-curvature updates reverse rapidly, whereas low-curvature updates resist recovery. Guided by this analysis, we propose Low-Curvature Unlearning (LCU), which jointly blocks this shortcut at the representation and parameter levels. Experiments across three LLM families and three benchmarks show that LCU consistently achieves effective forgetting and strong resistance to relearning atta
    
[^187]: 通过选择性预测对大语言模型置信度信号有效性筛查的同步效标验证

    Concurrent Criterion Validation of a Validity Screen for LLM Confidence Signals via Selective Prediction

    [https://arxiv.org/abs/2604.17716](https://arxiv.org/abs/2604.17716)

    本研究验证了一种将大语言模型置信度信号分为有效、不确定、无效三级的筛查方法，证明该分级能显著预测选择性预测性能（有效与无效模型间AUROC差异Cohen's d = 2.81，并解释47%的方差），表明该筛查对选择性预测具有重要实用价值。

    

    有效性筛查（Cacioli, 2026d, 2026e）将大语言模型（LLM）的置信度信号分类为有效、不确定或无效。我们检验这些分类是否能预测选择性预测的性能。来自七个系列的二十个前沿大语言模型在六条认知轨道上的524个项目上进行了评估。有效模型的平均Type 2 AUROC = .624（SD = .048）。无效模型的平均AUROC = .357（SD = .231）。Cohen's d = 2.81，p = .002。三个层级呈单调排序：无效（.357）< 不确定（.554）< 有效（.624）。折半交叉验证得到中位数d = 1.77，在1,000次拆分中P(d > 0) = 1.0。三层级分类解释了AUROC方差的47%。DeepSeek-R1的准确率从全覆盖时的85.3%降至10%覆盖率时的11.3%。该筛查能够预测效标。对于选择性预测而言，该筛查至关重要。

    arXiv:2604.17716v2 Announce Type: replace-cross  Abstract: The validity screen (Cacioli, 2026d, 2026e) classifies LLM confidence signals as Valid, Indeterminate, or Invalid. We test whether these classifications predict selective prediction performance. Twenty frontier LLMs from seven families were evaluated on 524 items across six cognitive tracks. Valid models show mean Type 2 AUROC = .624 (SD = .048). Invalid models show mean AUROC = .357 (SD = .231). Cohen's d = 2.81, p = .002. The tiers order monotonically: Invalid (.357) < Indeterminate (.554) < Valid (.624). Split-half cross-validation yields median d = 1.77, P(d > 0) = 1.0 across 1,000 splits. The three-tier classification accounts for 47% of the variance in AUROC. DeepSeek-R1 drops from 85.3% accuracy at full coverage to 11.3% at 10% coverage. The screen predicts the criterion. For selective prediction, the screen matters.
    
[^188]: 解读剖面之前：面向大语言模型元认知自我报告的效度量表化

    Before You Interpret the Profile: Validity Scaling for LLM Metacognitive Self-Report

    [https://arxiv.org/abs/2604.17707](https://arxiv.org/abs/2604.17707)

    该论文首次将临床人格评估中的效度量表框架（PAI与MMPI-3）引入大语言模型元认知自我报告的评估，通过L、K、F等六个效度指标筛查模型自报数据的有效性，成功识别出部分前沿模型存在构念层面无效的作答模式。

    

    临床人格评估在解读实质性量表之前，会先筛查作答效度，而大语言模型（LLM）评估则不会。我们将来自PAI和MMPI-3的效度量表框架应用于涵盖20个前沿模型、524个条目的元认知探测数据。研究操作化了六个效度指标：L（对错误保持信心）、K（对错误下注）、F（撤回共识认可条目的作答）、Fp（撤回正确答案）、RBS（监控反转）以及TRIN（固定式作答）。一个分层分类系统将四个模型判定为构念层面无效，两个模型判定为指标升高。剖面有效的模型会产生对条目敏感的信心（平均r = .18，16个中14个显著）；而剖面无效的模型则不会（平均r = -.20，d = 2.17，p = .001）。思维链训练会产生两种相反的作答失真。两个潜在维度可解释94.6%的指标方差。姊妹论文从中提取出一个可移植的筛查协议（Ca

    arXiv:2604.17707v2 Announce Type: replace-cross  Abstract: Clinical personality assessment screens response validity before interpreting substantive scales. LLM evaluation does not. We apply the validity scaling framework from the PAI and MMPI-3 to metacognitive probe data from 20 frontier models across 524 items. Six validity indices are operationalised: L (maintaining confidence on errors), K (betting on errors), F (withdrawing consensus-endorsed items), Fp (withdrawing correct answers), RBS (inverted monitoring), and TRIN (fixed responding). A tiered classification system identifies four models as construct-level invalid and two as elevated. Valid-profile models produce item-sensitive confidence (mean r = .18, 14 of 16 significant). Invalid-profile models do not (mean r = -.20, d = 2.17, p = .001). Chain-of-thought training produces two opposite response distortions. Two latent dimensions account for 94.6% of index variance. Companion papers extract a portable screening protocol (Ca
    
[^189]: AdaExplore：面向高效内核生成的失败驱动适应与保持多样性搜索

    AdaExplore: Failure-Driven Adaptation and Diversity-Preserving Search for Efficient Kernel Generation

    [https://arxiv.org/abs/2604.16625](https://arxiv.org/abs/2604.16625)

    提出 AdaExplore 智能体框架，通过失败驱动的适应与保持多样性的搜索两个互补阶段，利用积累的执行反馈实现 Triton 内核代码生成的自我改进，无需额外微调或外部知识即可同时提升代码正确性与优化性能。

    

    近期的大语言模型（LLM）智能体在使用执行反馈进行测试时适应方面展现出潜力。然而，稳健的自我改进仍远未解决：大多数方法仍然独立地处理每个问题实例，而不积累可复用的知识。这一局限在诸如 Triton 这样的领域特定语言中尤为明显，因为这类语言在 LLM 预训练数据中代表性不足。其严格的约束和非线性的优化空间进一步使朴素的生成与局部精炼变得不可靠。我们提出 AdaExplore，这是一个智能体框架，通过两个互补的阶段——失败驱动的适应和保持多样性的搜索——利用积累的执行反馈实现面向性能关键内核代码生成的自我改进，在无需额外微调或外部知识的情况下，同时提升正确性与优化性能。在适应阶段，智能体……

    arXiv:2604.16625v2 Announce Type: replace-cross  Abstract: Recent large language model (LLM) agents have shown promise in using execution feedback for test-time adaptation. However, robust self-improvement remains far from solved: most approaches still treat each problem instance independently, without accumulating reusable knowledge. This limitation is particularly pronounced in domain-specific languages such as Triton, which are underrepresented in LLM pretraining data. Their strict constraints and non-linear optimization landscape further make naive generation and local refinement unreliable. We propose AdaExplore, an agent framework that enables self-improvement via accumulated execution feedback for performance-critical kernel code generation through two complementary stages: failure-driven adaptation and diversity-preserving search, jointly improving correctness and optimization performance without additional fine-tuning or external knowledge. In the adaptation stage, the agent s
    
[^190]: CompliBench：面向对话系统合规违规检测的LLM评判者基准测试

    CompliBench: Benchmarking LLM Judges for Compliance Violation Detection in Dialogue Systems

    [https://arxiv.org/abs/2604.12312](https://arxiv.org/abs/2604.12312)

    该论文提出了CompliBench基准及配套的可控自动化数据生成流水线，用于系统评估LLM评判者在多轮对话中检测和定位合规违规行为的能力。

    

    随着大语言模型（LLM）越来越多地作为任务型智能体部署在企业环境中，确保其严格遵守复杂且特定领域的操作准则变得至关重要。虽然使用“LLM作为评判者”是一种前景可期的可扩展评估方案，但这些评判者在检测特定政策违规方面的可靠性在很大程度上仍未被探索。这一空白主要源于细粒度人工标注的高昂成本以及合成逼真智能体违规行为的困难。我们提出了CompliBench，这是一个新颖的基准，旨在评估LLM评判者在多轮对话中检测和定位准则违规的能力。为了克服数据稀缺问题，我们开发了一个可扩展的自动化数据生成流水线，用于模拟用户与智能体的交互。我们的可控缺陷注入过程能够自动为被违反的准则及确切的对话位置提供精确的真实标签。

    arXiv:2604.12312v2 Announce Type: replace  Abstract: As Large Language Models (LLMs) are increasingly deployed as task-oriented agents in enterprise environments, ensuring their strict adherence to complex, domain-specific operational guidelines is critical. While utilizing an LLM-as-a-Judge is a promising solution for scalable evaluation, the reliability of these judges in detecting specific policy violations remains largely unexplored. This gap largely stems from the cost of fine-grained human annotation and the difficulty of synthesizing realistic agent violations. We introduce CompliBench, a novel benchmark designed to evaluate the ability of LLM judges to detect and localize guideline violations in multi-turn dialogues. To overcome data scarcity, we develop a scalable, automated data generation pipeline that simulates user-agent interactions. Our controllable flaw injection process automatically yields precise ground-truth labels for the violated guideline and the exact conversati
    
[^191]: 语用学遇上文化：文化适应性的艺术品描述生成与评估

    Pragmatics Meets Culture: Culturally-adapted Artwork Description Generation and Evaluation

    [https://arxiv.org/abs/2604.02557](https://arxiv.org/abs/2604.02557)

    提出文化适应性艺术品描述生成任务ArtBridge，通过语用学说话者-听者模型将模拟听者的理解能力提升最多6.0个百分点，且人类参与者更偏好语用学描述。

    

    已知语言模型在决策任务中会表现出各种形式的文化偏见，但对于它们在开放式文本生成任务中对文化知识的适应程度，人们知之甚少。我们提出了ArtBridge任务，即文化适应性艺术品描述生成，模型需要为来自不同文化群体的受众描述艺术品——这些受众对艺术品中嵌入的文化符号和叙事具有不同的熟悉程度。为了在这种生成式场景中评估文化能力，我们提出了一个基于文化背景问答的评估框架。我们发现基础模型在这一任务中仅勉强合格，但通过语用学的说话者-听者模型，我们可以将模拟听者的理解能力较非语用学基线提高多达6.0个百分点。在一项小规模人类研究中，参与者在60%的比较中更偏好语用学描述的理解帮助性。

    arXiv:2604.02557v2 Announce Type: replace-cross  Abstract: Language models are known to exhibit various forms of cultural bias in decision-making tasks, yet much less is known about how attuned they are to cultural knowledge in open-ended text generation tasks. We introduce ArtBridge, the task of culturally-adapted art description generation, where models describe artworks for audiences from different cultural groups -- and thus with different familiarity with the cultural symbols and narratives embedded in the artwork. To evaluate cultural competence in this generative setting, we propose a framework based on culturally grounded question answering. We find that base models are only marginally adequate for this task, but, through a pragmatic speaker-listener model, we can improve simulated listener comprehension by up to 6.0 percentage points over a non-pragmatic baseline. In a small human study, participants preferred pragmatic descriptions for comprehension helpfulness in 60% of comp
    
[^192]: Code2World：基于可渲染代码生成的GUI世界模型

    Code2World: A GUI World Model via Renderable Code Generation

    [https://arxiv.org/abs/2602.09856](https://arxiv.org/abs/2602.09856)

    提出Code2World，通过生成可渲染的HTML代码来预测GUI的下一视觉状态，配合80K+规模的数据集AndroidCode以及渲染感知强化学习，同时实现了高视觉保真度与细粒度的结构可控性。

    

    GUI智能体通过感知界面并执行动作来与环境进行交互。作为一个虚拟沙盒，GUI世界模型通过实现动作条件下的状态预测，赋予智能体类人的前瞻能力。然而，现有的基于文本/像素的方法难以同时实现高视觉保真度和细粒度的结构可控性。为此，我们提出了Code2World，一个通过生成可渲染代码来模拟下一视觉状态的视觉-语言编码器。具体而言，为解决数据稀缺问题，我们构建了AndroidCode数据集：将GUI轨迹转换为高保真HTML代码，并通过视觉反馈修订机制对合成代码进行精炼，最终获得了超过80K条高质量的屏幕-动作对语料。为使现有视觉语言模型（VLM）适应代码预测任务，我们首先通过SFT进行冷启动以学习格式布局的遵循能力，随后进一步应用渲染感知强化学习（Render-Aware Reinforcement Learning），利用渲染结果对模型进行优化。

    arXiv:2602.09856v2 Announce Type: replace-cross  Abstract: GUI agents interact with environments by perceiving interfaces and executing actions. As a virtual sandbox, the GUI World model empowers agents with human-like foresight by enabling action-conditioned prediction. However, existing text/pixel-based approaches struggle to achieve both high visual fidelity and finegrained structural controllability. To this end, we propose Code2World, a visionlanguage coder that simulates the next visual state via renderable code generation. Specifically, to address the data scarcity problem, we construct AndroidCode by translating GUI trajectories into high-fidelity HTML and refining synthesized code through a visual-feedback revision mechanism, yielding a corpus of over 80K highquality screen-action pairs. To adapt existing VLMs into code prediction, we first perform SFT as a cold start for format layout following, then further apply RenderAware Reinforcement Learning which uses rendered outcome
    
[^193]: 语言模型中跨语言影响的研究

    A Study of Crosslinguistic Influence in Language Models

    [https://arxiv.org/abs/2601.21587](https://arxiv.org/abs/2601.21587)

    该研究通过训练15种不同类型学第一语言的双语模型，从行为和神经两个层面检验跨语言影响是否由句法相似性主导，以区分跨语言影响是结构性迁移还是非结构性干扰。

    

    arXiv:2601.21587v3 公告类型：替换 摘要：众所周知，多语言语言模型会表现出跨语言影响，即一种语言的结构特性会影响另一种语言的处理。然而，跨语言影响究竟反映了已习得语言表征的结构性迁移，还是语言之间争夺共享参数所产生的非结构性干扰，目前仍不清楚。为了区分这两种假设，我们在行为和神经两个层面检验跨语言影响是否受句法相似性的支配。我们训练了受控的双语模型，涵盖15种类型学上多样的第一语言（L1）和作为第二语言（L2）的英语，并系统地改变曝光步骤，即引入第二语言的训练步骤，以考察延长单语第一语言训练和延迟第二语言暴露的影响。在行为层面，我们使用语法可接受性判断将跨语言影响解耦为正向迁移（语法促进……（摘要内容在此处截断）

    arXiv:2601.21587v3 Announce Type: replace  Abstract: Multilingual language models are known to exhibit Crosslinguistic Influence (CLI), where the structural properties of one language affect the processing of another. However, it remains unclear whether CLI reflects the structural transfer of learned linguistic representations or non-structural interference between languages competing for shared parameters. To distinguish between these hypotheses, we test whether CLI is governed by syntactic similarity at both the behavioral and neural levels. We train controlled bilingual models across 15 typologically diverse first languages (L1) and English as the second language (L2), systematically varying the Step of Exposure (SoE), defined as the training step at which the L2 is introduced, to examine the effects of extended monolingual L1 training and delayed L2 exposure. At the behavioral level, we use grammatical acceptability judgments to decouple CLI into positive transfer (grammatical faci
    
[^194]: 将医疗分诊作为成对排序任务：患者消息紧急度基准

    Medical Triage as Pairwise Ranking: A Benchmark for Urgency in Patient Messages

    [https://arxiv.org/abs/2601.13178](https://arxiv.org/abs/2601.13178)

    该论文提出了PMR-Bench基准，将患者消息医疗分诊创新性地转化为成对排序推理问题，利用20,101个来自真实患者数据的成对紧急度样本训练UrgentReward和UrgentSFT两类大语言模型，以判断患者消息的医学紧急程度。

    

    医疗分诊是根据医疗需求分配医疗资源并对患者进行优先级排序的任务。本文引入了一个大规模基准，用于在异步门户消息的背景下研究医疗分诊。我们提出的新型任务公式化方法将患者消息分诊视为成对推理问题，即训练大语言模型在医生收件箱的“面对面”锦标赛式重新排序中判断“哪条消息在医学上更紧急”。我们的基准PMR-Bench包含20,101个成对紧急度样本，其标注来源于临床医生对患者撰写消息的回复，并包含来自真实患者的非结构化患者撰写消息以及结构化电子健康记录（EHR）上下文。我们开发了一种新颖的自动化数据整理策略，为大语言模型提供该任务的领域内指导。由此产生的数据被用于训练两类模型——UrgentReward和UrgentSFT，利用Bradley-Terry……

    arXiv:2601.13178v2 Announce Type: replace  Abstract: Medical triage is the task of allocating medical resources and prioritizing patients based on medical need. This paper introduces a large-scale benchmark for studying medical triage in the context of asynchronous portal messages. Our novel task formulation views patient message triage as a pairwise inference problem, where we train LLMs to choose "which message is more medically urgent" in a head-to-head tournament-style re-sort of a physician's inbox. Our benchmark, PMR-Bench, contains 20,101 pairwise urgency samples, with annotations derived from clinicians' responses to patient-authored messages and includes unstructured patient-authored messages with structured electronic health record (EHR) context from real patients.   We develop a novel automated data curation strategy to provide LLMs with in-domain guidance on this task. The resulting data is used to train two model classes, UrgentReward and UrgentSFT, leveraging Bradley-Terr
    
[^195]: 语言模型作为序列推荐系统的语义增强器

    Language Models as Semantic Augmenters for Sequential Recommenders

    [https://arxiv.org/abs/2510.18046](https://arxiv.org/abs/2510.18046)

    LaMAR框架利用大型语言模型在少样本设置下自动生成辅助语义信号（如使用场景、物品意图和主题摘要）来增强用户行为序列，从而在序列推荐基准任务中持续提升性能。

    

    大型语言模型（LLM）擅长捕捉跨多种模态的潜在语义和上下文关系。然而，在基于序列交互数据建模用户行为时，当此类语义上下文有限或缺失时，性能往往会受到影响。我们提出了LaMAR，这是一个由LLM驱动的语义增强框架，旨在自动丰富此类序列。LaMAR在少样本设置下利用LLM，通过从现有元数据中推断用户意图和物品关系的潜在语义，来生成辅助上下文信号。这些生成的信号，如推断的使用场景、物品意图或主题摘要，为原始序列提供了更丰富的上下文深度。我们通过将该生成资源集成到基准序列建模任务中来展示其效用，在这些任务中它持续提升了性能。进一步的分析表明，LLM生成的信号表现出较

    arXiv:2510.18046v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) excel at capturing latent semantics and contextual relationships across diverse modalities. However, in modeling user behavior from sequential interaction data, performance often suffers when such semantic context is limited or absent. We introduce LaMAR, a LLM-driven semantic enrichment framework designed to enrich such sequences automatically. LaMAR leverages LLMs in a few-shot setting to generate auxiliary contextual signals by inferring latent semantic aspects of a user's intent and item relationships from existing metadata. These generated signals, such as inferred usage scenarios, item intents, or thematic summaries, augment the original sequences with greater contextual depth. We demonstrate the utility of this generated resource by integrating it into benchmark sequential modeling tasks, where it consistently improves performance. Further analysis shows that LLM-generated signals exhibit hig
    
[^196]: HeavyWater与SimplexWater：面向低熵下一词元预测的无失真LLM水印

    HeavyWater and SimplexWater: Distortion-Free LLM Watermarks for Low-Entropy Next-Token Predictions

    [https://arxiv.org/abs/2506.06409](https://arxiv.org/abs/2506.06409)

    本文提出了一种水印设计的优化框架，并据此开发了HeavyWater和SimplexWater两种无失真LLM水印，能够在低熵生成任务（如代码编写）中有效嵌入水印且不扭曲生成文本。

    

    大语言模型（LLM）水印能够验证文本来源、遏制机器生成文本的滥用，并增进人们对AI系统的信任。当前的水印技术通过改变LLM输出的下一词元预测来工作，更新后的（即带水印的）预测依赖于随机侧信息，例如通过对先前生成的词元进行哈希而产生。LLM水印在低熵生成任务中尤其具有挑战性——例如代码生成——因为这类任务中的下一词元预测几乎是确定性的。本文提出了一个水印设计的优化框架，其目标是理解如何最有效地利用随机侧信息，以最大化水印被检测到的可能性，同时最小化对生成文本的失真。基于我们的分析，我们设计了两种新水印：HeavyWater和SimplexWater。这两种水印均可在检测性能与文本失真之间进行灵活的优雅权衡。

    arXiv:2506.06409v3 Announce Type: replace-cross  Abstract: Large language model (LLM) watermarks enable authentication of text provenance, curb misuse of machine-generated text, and promote trust in AI systems. Current watermarks operate by changing the next-token predictions output by an LLM. The updated (i.e., watermarked) predictions depend on random side information produced, for example, by hashing previously generated tokens. LLM watermarking is particularly challenging in low-entropy generation tasks -- such as coding -- where next-token predictions are near-deterministic. In this paper, we propose an optimization framework for watermark design. Our goal is to understand how to most effectively use random side information in order to maximize the likelihood of watermark detection and minimize the distortion of generated text. Our analysis informs the design of two new watermarks: HeavyWater and SimplexWater. Both watermarks are tunable, gracefully trading-off between detection a
    
[^197]: PACE: 使用GPT-4进行云事件根本原因分析中的提示和增加以进行校准的置信度估计

    PACE: Prompting and Augmentation for Calibrated Confidence Estimation with GPT-4 in Cloud Incident Root Cause Analysis. (arXiv:2309.05833v1 [cs.CL])

    [http://arxiv.org/abs/2309.05833](http://arxiv.org/abs/2309.05833)

    本文提出了一种通过提示检索增强的大语言模型（LLM）来增强云事件根本原因分析工具中置信度估计的方法。

    

    近年来，IT行业向基于云的平台的转变强调了云事件根本原因分析的重要性，以确保服务的可靠性和维护客户信任。核心问题是有效确定根本原因，由于当代云基础设施的复杂性，这一任务变得具有挑战性。尽管出现了许多用于根本原因识别的基于AI的工具，但它们的适用性仍受到其输出质量不一致的限制。本文介绍了一种通过提示检索增强的大语言模型（LLM）来增强根本原因分析工具中置信度估计的方法。此方法分为两个阶段。首先，模型根据历史事件数据评估自身的置信度，考虑其对证据的评估强度。然后，模型审核由预测器生成的根本原因。然后，优化步骤将这些评估结合起来确定最终的置信度估计。

    In recent years, the transition to cloud-based platforms in the IT sector has emphasized the significance of cloud incident root cause analysis to ensure service reliability and maintain customer trust. Central to this process is the efficient determination of root causes, a task made challenging due to the complex nature of contemporary cloud infrastructures. Despite the proliferation of AI-driven tools for root cause identification, their applicability remains limited by the inconsistent quality of their outputs. This paper introduces a method for enhancing confidence estimation in root cause analysis tools by prompting retrieval-augmented large language models (LLMs). This approach operates in two phases. Initially, the model evaluates its confidence based on historical incident data, considering its assessment of the evidence strength. Subsequently, the model reviews the root cause generated by the predictor. An optimization step then combines these evaluations to determine the fin
    

