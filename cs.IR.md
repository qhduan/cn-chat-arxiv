# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [What is "Good" for IR-for-Good? A Critical Analysis of the Values and Norms in Societally-Motivated IR Research](https://arxiv.org/abs/2612.27032) | 本文通过系统分析ECIR 2026 IR-for-Good赛道的论文发现，该共同体虽重视多样的系统行为与社会成果，但其研究普遍去政治化、带有技术中心主义倾向，且主要由全球北方资金充足的机构研究者主导。 |
| [^2] | [Alambic: Open Medical Rerankers](https://arxiv.org/abs/2612.26959) | Alambic发布了三个可在CPU上运行的轻量级开源医学重排序模型（6800万、1.2亿、3.1亿参数），由Qwen3-Reranker-4B蒸馏而来，在多项生物医学、临床及推理密集型检索基准上以远小于对手的参数量超越了更大规模的开源重排序器。 |
| [^3] | [WebSearchActions: Harnessing Site Search Endpoints for Agentic and Federated Search](https://arxiv.org/abs/2612.26861) | 提出利用schema.org的SearchAction标记发现网站自有搜索端点，构建了包含约794万个端点的WebSearchActions注册表以实现开放网络上的联邦搜索，并发现通用网络搜索平均会遗漏网站自身搜索前10名结果中的64%。 |
| [^4] | [Knowing How to Respond: Response-Strategy Alignment and LLM-as-a-Judge Reliability](https://arxiv.org/abs/2612.26537) | 该研究通过536段Chatbot Arena对话考察对话助手是否会根据用户请求的清晰度与完整性选择恰当的回应策略，并发现LLM作为评判者在识别和评估此类策略方面存在显著局限。 |
| [^5] | [Hierarchical Encoders Outperform Large Language Models on Speaker and Role Attribution in Court Judgments](https://arxiv.org/abs/2612.26491) | 该论文发现印度判决书中超过半数的句子并非判决法院自述，并提出 3.95 亿参数的分层标注模型 Cassie-Juris-400M，通过领域自适应编码器、文档级 Transformer、双 CRF 与 VP-Guard 实现说话人与法律角色的精细归属，证明小型分层编码器在此任务上优于大型语言模型。 |
| [^6] | [Stochastic Generalised Second-Price Auctions](https://arxiv.org/abs/2612.26479) | 该论文提出用Fréchet噪声对拍卖分数进行随机扰动的随机广义第二价格拍卖，将探索集中在近乎平局的候选广告上以最小化机会成本，同时保持广告商激励不变并使因果效应可识别。 |
| [^7] | [Where Taste Meets Intent: Relevance-Gated Personalization for Apple Music Search](https://arxiv.org/abs/2612.26242) | 本文为 Apple Music 搜索提出了一种相关性门控的个性化机制，利用无需额外训练的轻量级用户嵌入，将品味相似度与播放历史信号相结合，在避免信息茧房的同时使转化率显著提升并已全球上线。 |
| [^8] | [RecFormer: Unified Feature Interaction and Sequence Modeling from Co-Scaling to Industrial Serving](https://arxiv.org/abs/2612.26106) | RecFormer 提出统一的编码器-解码器架构，通过领域感知与目标感知双序列编码器及序列记忆标记机制，实现稠密特征交互与长序列建模的协同扩展，并针对工业训练与服务部署进行了协同设计。 |
| [^9] | [Beyond the Top-K: Iterative Retrieval Refinement Lets a Weak Retriever Identify Products](https://arxiv.org/abs/2612.26040) | 提出无需训练的迭代检索细化方法（IRR），让VLM与检索器交替协作、沿目录标签层级从粗到细逐步缩小检索范围，突破了传统Top-K检索的准确率上限，在亚马逊客户照片上把产品识别准确率从28.8%大幅提升至55.7%。 |
| [^10] | [Disagree to Deploy: Discordance Retrieval for Sparse Evaluation of LLMs](https://arxiv.org/abs/2612.25779) | 提出DiscoRD框架，通过检索相似过往模型之间的不一致度而非其得分，从理论和实证上显著降低稀疏评估对强大新模型低估的偏差，在多个基准集合上实现更准确的得分估计与模型排名。 |
| [^11] | [From general benchmarks to domain-specific retrieval: evaluating Bilge-embedding-1B and competing models on Turkish financial legislation](https://arxiv.org/abs/2612.25729) | 研究者构建了土耳其金融法规检索基准 TR-FinReg，发现通用土耳其语基准上的模型排名无法延续到金融法规领域——Qwen3-Embedding-8B 以 87.6 的 nDCG@10 反超 Bilge-embedding-1B 的 77.2，且采用最大条款分数和重排序可进一步提升检索效果。 |
| [^12] | [CaVE: Comparable-Value Mixture-of-Experts for Ranking Heterogeneous Conversions](https://arxiv.org/abs/2612.25649) | 论文提出 CaVE，一种可比价值混合专家模型，通过将异构转化标签映射到统一的转化事件并结合外部估计的因果价值，实现了跨转化类型良定义的期望价值排序。 |
| [^13] | [Generative Contextual Ranking: Request-Level Global Optimization of Recommendation Slates](https://arxiv.org/abs/2612.25623) | 提出生成式上下文排序（GCR），通过自回归的请求级列表构建取代传统的独立评分方式，捕捉物品间的冗余、互补和位置依赖等效应，实现推荐列表的全局优化。 |
| [^14] | [Sentence Filtering for Adaptive Retrieval-Augmented Generation in Multi-Hop Question Answering](https://arxiv.org/abs/2612.25581) | 该论文提出在基于不确定性的自适应检索增强生成中引入句子级过滤，比较了段内句子过滤与跨段落全局句子过滤两种策略，以提升多跳问答的答案生成质量。 |
| [^15] | [Analogical Reasoning Between Concept Lattices for Safety-Critical Knowledge Transfer](https://arxiv.org/abs/2612.25564) | 该论文提出一种利用大语言模型将自然语言标准解析为编码精化关系的概念格，并通过融合语义与结构相似性的新颖评分算法在格间映射相似子区域，从而实现安全关键领域间知识迁移的类比推理方法。 |
| [^16] | [We Told It Not to Trust Itself, and It Did Anyway: Models Follow What Is Served Over What Is Written](https://arxiv.org/abs/2612.25252) | 研究发现，即便存在书面规则要求模型优先采信用户记录，模型仍倾向于遵循实际呈现给它的最新冲突记录；只有把冲突记录的日期标注为最旧，才能真正在所有模型上提升对用户指令的遵循准确率。 |
| [^17] | [TimeFolder: An Adaptive Compression Framework for Time-Oriented Data Visualization](https://arxiv.org/abs/2612.25249) | TimeFolder是一个基于最小描述长度（MDL）原则的自适应压缩框架，它将压缩视为视觉传达任务以最小化视觉信息损失，并能根据不同可视化目标定制压缩策略，有效解决了超长时间导向数据可视化中的过度绘制和模式遮挡问题。 |
| [^18] | [Wikis That Disagree: Pluralism as a Representation Primitive for Deliberative Knowledge Systems](https://arxiv.org/abs/2612.25242) | 论文提出 Mushawara 系统，主张将多元主义作为共享知识库中每条记录的模式级表示原语而非路由逻辑，从而在利益相关者结论分歧的多元领域中忠实保留各立场的归因信息。 |
| [^19] | [EnterpriseSaga: A Billion-Token Benchmark for Evidence Retrieval and Reasoning over Evolving Enterprise Knowledge](https://arxiv.org/abs/2612.25235) | 提出了EnterpriseSaga——一个基于合成B2B SaaS公司的十亿级令牌企业证据检索与推理基准，通过粗到细企业模拟框架和问题条件增强机制生成跨18个月、12个系统的966个问题，并证明重排序与迭代搜索可提升回答质量但全语料性能仍面临挑战。 |
| [^20] | [Retrieval Strategies Matter: A Systematic Evaluation of LLM-Based Customs Tariff Classification](https://arxiv.org/abs/2612.25182) | 该论文系统评估了四种检索策略在八个大语言模型与900个海关关税归类任务上的表现，发现检索策略是决定分类性能的关键因素——配备合适检索策略的较弱模型可以超越检索不当的更强模型。 |
| [^21] | [Retrieval Usefulness as an Automatic Preference Signal for Small RAG Models](https://arxiv.org/abs/2612.25176) | 该论文提出将检索有用性（通过对比有/无检索条件下答案的精确匹配与token-F1分数）作为自动偏好信号来构建DPO训练配对，从而在无需人工偏好标注的情况下显著提升小型RAG模型的词汇匹配性能，但语义层面的提升有限。 |
| [^22] | [Vector length shifts MTEB classification rankings under a fixed-penalty probe](https://arxiv.org/abs/2612.23818) | 该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。 |
| [^23] | [1STAR: Narrative Story Structuring for Operator-Centric Interactive Video Event Retrieval System](https://arxiv.org/abs/2612.19079) | 1STAR系统通过将OCR和ASR文本结构化为叙事故事单元（片头、主体、插播、片尾），并用单一长上下文嵌入索引取代多编码器排名融合，自动化了交互式视频检索中的操作摩擦，将R@50从86.5%提升至94.0%，同时保留操作员的控制权。 |
| [^24] | [Persona-Conditioned Memory Construction for Long-Term Role-Playing Agents](https://arxiv.org/abs/2612.06745) | 该论文提出 DualMem 方法，将客观事实与角色人设条件化的洞察作为相互关联的记忆组件存储，并构建 RoleMemo 数据集用于评估长期角色扮演中的记忆构建能力，其通过监督微调与强化学习训练的 40 亿参数模型显著优于现有无人设条件化的零样本记忆框架。 |
| [^25] | [When Does Dense Retrieval Need Asymmetric Geometry? A Bias-Variance Theory of Shared and Dual Projections](https://arxiv.org/abs/2609.32488) | 该论文建立了低秩双线性评分的偏差-方差理论，证明双（非对称）投影仅在方向信号强度超过额外自由度的估计代价时优于共享投影，并据此提出CARS选择器自动决定密集检索应采用何种投影几何。 |
| [^26] | [From Interests to Semantic IDs: Retrieval-Grounded Credit Assignment for Generative Recommendation](https://arxiv.org/abs/2609.29983) | 提出基于检索的查询归因方法，为每条推理轨迹分配可追溯的兴趣级信用，从而解决生成式推荐训练中稀疏精确匹配SID奖励导致的信用分配缺口问题。 |
| [^27] | [Learning Better Reasoning for Generative Recommendation with Semantic IDs](https://arxiv.org/abs/2609.29973) | 提出Evo-Rec三阶段框架，使生成式推荐系统能够筛选有效的推理轨迹并从自身生成中逐步学习更优的推理，从而避免低质量推理误导物品生成并提升推荐性能。 |
| [^28] | [The Price of Isolation: Estimating the Ecosystem Cost of Symmetric Two-Sided A/B Testing](https://arxiv.org/abs/2608.04432) | 本文通过极值理论证明，在双边平台对称隔离实验中，匹配质量的重尾分布会导致参与成本不随平台规模扩大而消失，揭示了隔离策略的隐藏生态系统代价。 |
| [^29] | [RAG-Stack: Co-Optimizing RAG Serving Performance and Quality](https://arxiv.org/abs/2608.03487) | RAG-Stack通过迭代式设计空间探索算法、工作负载抽象和性能模型，高效发现不同RAG应用与服务系统中质量与性能的帕累托前沿，实现RAG服务性能与答案质量的联合优化。 |
| [^30] | [CMT-RAG: Complementary Memory Traces for Multi-turn Multi-hop RAG](https://arxiv.org/abs/2607.26470) | 该论文提出CMT-RAG互补记忆框架，通过将对话记忆表示为子问题级别的推理轨迹来对齐对话记忆与检索，并构建了带有跨轮子问题依赖标注的MuMu-QA多轮多跳RAG基准。 |
| [^31] | [SALT: Salience-Aware Lexical Trie for Long-Context Compression](https://arxiv.org/abs/2607.17486) | SALT提出了一种显著性感知的词汇特里树框架，通过按句子频率将每句关键词组织成特里树来分配压缩预算，从而避免长上下文提示压缩中主导主题独占预算导致的“主题坍缩”问题。 |
| [^32] | [Beyond Relevance: Utility-Centric Retrieval in the LLM Era](https://arxiv.org/abs/2604.08920) | 本文提出，随着RAG范式的兴起，检索系统的评估与优化目标应从传统的主题相关性转向“以LLM为中心的效用”，即以检索信息对大语言模型生成、推理、验证与行动质量的实际提升作为衡量标准。 |
| [^33] | [NSGR: A Novel Re-ranking Method via Next-Scale Generation at Meituan](https://arxiv.org/abs/2604.05314) | 美团提出NSGR重排序方法，利用基于树的下一尺度生成范式同时兼顾局部与全局视角，并缓解生成器与评估器之间的目标不一致问题。 |
| [^34] | [ARAG: Agentic Retrieval Augmented Generation for Personalized Recommendation](https://arxiv.org/abs/2506.21931) | ARAG提出一个由用户理解、自然语言推理验证、上下文摘要和物品排序四个LLM智能体协作的智能体检索增强生成框架，能动态捕捉用户偏好，在Amazon数据集上NDCG@5最高提升29.2%。 |
| [^35] | [CORTEX: Role and Context Aware Explanations for AI-Driven Security Operations Centers](https://arxiv.org/abs/2503.02065) | 通过对248名受访者的全球调查和对四大洲SOC分析师的24次访谈，该研究发现分析师更需要与角色匹配、贴合实际情境的解释，并据此提出了CORTEX框架，为安全运营中心提供层级自适应、情境感知且认知负担轻的AI解释。 |

# 详细

[^1]: 何为“IR-for-Good”之“善”？对社会动机驱动的信息检索研究中价值观与规范的批判性分析

    What is "Good" for IR-for-Good? A Critical Analysis of the Values and Norms in Societally-Motivated IR Research

    [https://arxiv.org/abs/2612.27032](https://arxiv.org/abs/2612.27032)

    本文通过系统分析ECIR 2026 IR-for-Good赛道的论文发现，该共同体虽重视多样的系统行为与社会成果，但其研究普遍去政治化、带有技术中心主义倾向，且主要由全球北方资金充足的机构研究者主导。

    

    信息检索（IR）研究受到其研究共同体的规范价值观、政治意识形态以及社会技术想象的塑造。在本工作中，我们系统性地分析了ECIR 2026 IR-for-Good（利于社会IR）赛道被接收的论文，以揭示并理解IR-for-Good共同体所重视的价值以及相关的共同体规范。我们的分析表明，IR-for-Good共同体重视一系列广泛的有益系统行为和社会成果。然而，我们也发现这类研究在很大程度上被去政治化，且主要由隶属于全球北方资金充足机构的研究者以技术中心主义的视角开展。

    arXiv:2612.27032v1 Announce Type: new  Abstract: Information retrieval (IR) research is shaped by the normative values, political ideologies, and sociotechnical imaginaries of its research community. In this work, we systemically analyze the accepted papers at the ECIR 2026 IR-for-Good Track to elicit and understand what the IR-for-Good community values and relevant community norms. Our analysis reveal that the IR-for-Good community value a large set of desirable system behaviours and social outcomes. However, we also find that this work is largely depoliticized and conducted through technocentric lenses by researchers who are most commonly affiliated with well-funded institutions in the Global North.
    
[^2]: Alambic：开源医学重排序模型

    Alambic: Open Medical Rerankers

    [https://arxiv.org/abs/2612.26959](https://arxiv.org/abs/2612.26959)

    Alambic发布了三个可在CPU上运行的轻量级开源医学重排序模型（6800万、1.2亿、3.1亿参数），由Qwen3-Reranker-4B蒸馏而来，在多项生物医学、临床及推理密集型检索基准上以远小于对手的参数量超越了更大规模的开源重排序器。

    

    面向临床医生和生物医学研究人员的检索增强生成（RAG）的成败取决于重排序，然而目前最好的生物医学重排序器是参数量达40亿至80亿的语言模型，需要GPU才能运行，这对于必须将患者数据保存在本地的医院和小型团队而言遥不可及。我们提出了Alambic，三个参数量分别为6800万、1.2亿和3.1亿、可在CPU上运行的开源生物医学重排序器。在四个涵盖生物医学、临床和推理密集型检索的基准测试中，每个模型都超越了同规模级别的所有开源重排序器。6800万参数的模型得分超过所有参数量高达5.68亿的开源重排序器；1.2亿参数的模型得分超过比其大五到十二倍的重排序器（在HAKARI医学排行榜上得分43.6，而Qwen3-Reranker-0.6B为41.5）；3.1亿参数的模型以少十三倍的参数量保留了其40亿参数教师模型93%的质量，并在临床试验检索任务上与之持平。这些模型是从Qwen3-Reranker-4B在25.7万……（摘要至此截断）

    arXiv:2612.26959v1 Announce Type: cross  Abstract: Retrieval-augmented generation for clinicians and biomedical researchers stands or falls on reranking, yet the best biomedical rerankers are language models of 4 to 8 billion parameters that need a GPU, out of reach for hospitals and small teams that must keep patient data on site. We present Alambic, three open biomedical rerankers of 68 M, 120 M and 310 M parameters that run on a CPU. Each one outperforms every open reranker of its size class on four benchmarks of biomedical, clinical and reasoning-intensive retrieval. The 68 M model scores above every open reranker up to 568 M parameters; the 120 M model outscores rerankers five to twelve times larger (43.6 against 41.5 for Qwen3-Reranker-0.6B on the HAKARI medical leaderboard); and the 310 M model retains 93 % of the quality of its 4 B teacher with thirteen times fewer parameters, and matches it on clinical-trial retrieval. The models are distilled from Qwen3-Reranker-4B on 257 k t
    
[^3]: WebSearchActions：利用站点搜索端点实现智能体搜索与联邦搜索

    WebSearchActions: Harnessing Site Search Endpoints for Agentic and Federated Search

    [https://arxiv.org/abs/2612.26861](https://arxiv.org/abs/2612.26861)

    提出利用schema.org的SearchAction标记发现网站自有搜索端点，构建了包含约794万个端点的WebSearchActions注册表以实现开放网络上的联邦搜索，并发现通用网络搜索平均会遗漏网站自身搜索前10名结果中的64%。

    

    LLM智能体在解决任务时越来越多地进行自主搜索，这被称为智能体搜索。它们通常只查询一个通用网络搜索引擎，然而许多网站运行着自己的站内搜索功能，这些搜索能够触达通用引擎遗漏的页面。我们提议利用这些站点搜索引擎在开放网络上进行联邦搜索，并通过schema.org中的SearchAction标记来发现它们——网站通过该标记声明其自身搜索的URL模板。据我们所知，我们是首个将此标记用作联邦搜索搜索端点来源的工作。作为第一步，我们基于最新的Web Data Commons发布版本（2024年）构建了WebSearchActions，这是一个涵盖6,713,767个域名上7,941,993个已声明端点的注册表，并使用LLM测试和描述了一个拥有可用端点的130,484个网站的核心集合。通用网络搜索遗漏了这些网站的许多内容：平均而言，一个网站自身搜索的前10名结果中有64%在Brave网络搜索中缺失。

    arXiv:2612.26861v1 Announce Type: new  Abstract: LLM agents increasingly search on their own while they solve a task, which is known as agentic search. They usually query one general web search engine, although many websites run their own search, which reaches pages that the general engine misses. We propose to use these site search engines for federated search over the open web and to find them through SearchAction markup from schema.org, with which a website declares a URL template for its own search. To the best of our knowledge, we are the first to use this markup as a source of search endpoints for federated search. As a first step, we build WebSearchActions from the latest Web Data Commons release (2024), a registry of 7,941,993 declared endpoints on 6,713,767 domains, and we test and describe with an LLM a core of 130,484 sites with a working endpoint. Web search misses much of their content: on average, 64% of a site's own top-10 search results are missing from Brave web search
    
[^4]: 知道如何回应：回应策略对齐与大语言模型作为评判者的可靠性

    Knowing How to Respond: Response-Strategy Alignment and LLM-as-a-Judge Reliability

    [https://arxiv.org/abs/2612.26537](https://arxiv.org/abs/2612.26537)

    该研究通过536段Chatbot Arena对话考察对话助手是否会根据用户请求的清晰度与完整性选择恰当的回应策略，并发现LLM作为评判者在识别和评估此类策略方面存在显著局限。

    

    对话式助手不仅需要决定说什么，还需要决定如何回应：是直接回答、请求澄清、收集缺失信息、提供有条件的回答，还是拒绝回答。在这些策略中做出恰当的选择十分重要，尤其是当用户的请求模糊或不完整时。然而，对于助手是否会根据用户的需要调整其回应策略，我们知之甚少。大规模审计这种行为通常依赖于大语言模型（LLM）评判者，因此同样重要的是了解它们能否可靠地识别和评估这类策略。我们利用536段由多个LLM评判者标注的Chatbot Arena对话（其中112段还经过人类评分），考察助手是否会根据用户请求的清晰度和完整性选择恰当的回应策略，以及LLM评判者能否为审计这些选择提供可靠依据。我们发现基于LLM的评估存在显著局限性。即使……

    arXiv:2612.26537v1 Announce Type: cross  Abstract: Conversational assistants continually decide what to say as well as how to respond: whether to answer directly, ask for clarification, gather missing information, offer a conditional answer, or decline. Choosing appropriately among these strategies is important, particularly when requests are ambiguous or incomplete. Yet we know little about whether assistants adapt their response strategy to what a user needs. Auditing this behaviour at scale often depends on LLM judges, so it is equally important to understand whether they can reliably recognise and evaluate such strategies. Using 536 Chatbot Arena conversations annotated by multiple LLM judges, 112 of them also rated by humans, we examine whether assistants choose response strategies appropriate to the clarity and completeness of users' requests, and whether LLM judges provide a reliable basis for auditing those choices. We find substantial limitations in LLM-based evaluation. Even 
    
[^5]: 分层编码器在判决书说话人与角色归属任务上优于大型语言模型

    Hierarchical Encoders Outperform Large Language Models on Speaker and Role Attribution in Court Judgments

    [https://arxiv.org/abs/2612.26491](https://arxiv.org/abs/2612.26491)

    该论文发现印度判决书中超过半数的句子并非判决法院自述，并提出 3.95 亿参数的分层标注模型 Cassie-Juris-400M，通过领域自适应编码器、文档级 Transformer、双 CRF 与 VP-Guard 实现说话人与法律角色的精细归属，证明小型分层编码器在此任务上优于大型语言模型。

    

    标准的基于分块的（chunk-based）法律 RAG 在对判决书建立索引时，既不区分句子由谁说出，也不区分每个句子所承担的法律角色。对全部 2,581,578 份数字化印度法院与法庭判决（涵盖 12 个审判机构、共 2.4718 亿个句子）的分析显示，55.89% 的司法句子并非以判决法院自己的口吻说出，而是由律师陈述（18.63%）、引用的判例（12.87%）、标题（8.07%）、下级法院命令（7.13%）、证据材料（6.13%）和法条摘录（3.05%）构成；同时，28.65% 的句子位于超过 250 句的长判决书中。我们提出了 Cassie-Juris-400M，一个 3.95 亿参数的分层标注模型，它结合了支持 8,192 token 的领域自适应 ModernBERT-large 编码器、2 层文档级 Transformer、双线性链 CRF（对应 6 种角色、7 种说话人、4 种当事人），并带有非对称的“律师陈述向法院”泄漏惩罚，以及零参数的逐字-转述语篇守卫（VP-Guard）。在针对 200 份判决的盲测多……

    arXiv:2612.26491v1 Announce Type: new  Abstract: Standard chunk-based legal RAG indexes court judgments without separating who is speaking from what legal role each sentence performs. Scoring all 2,581,578 digitized Indian court and tribunal judgments (247.18M sentences across 12 forums) reveals that 55.89% of judicial sentences are not spoken in the deciding court's own voice, consisting instead of counsel submissions (18.63%), quoted precedents (12.87%), headers (8.07%), lower-court orders (7.13%), exhibits (6.13%), and statutory extracts (3.05%), while 28.65% reside in long judgments exceeding 250 sentences. We introduce Cassie-Juris-400M, a 395M-parameter hierarchical tagger combining an 8,192-token domain-adapted ModernBERT-large encoder, a 2-layer document Transformer, dual Linear-Chain CRFs (6 Roles, 7 Speakers, 4 Parties) with an asymmetric Argument-to-Court leakage penalty, and a zero-parameter Verbatim-Paraphrase Discourse Guard (VP-Guard). Across a 200-judgment blind multi-f
    
[^6]: 随机广义第二价格拍卖

    Stochastic Generalised Second-Price Auctions

    [https://arxiv.org/abs/2612.26479](https://arxiv.org/abs/2612.26479)

    该论文提出用Fréchet噪声对拍卖分数进行随机扰动的随机广义第二价格拍卖，将探索集中在近乎平局的候选广告上以最小化机会成本，同时保持广告商激励不变并使因果效应可识别。

    

    市场中的赞助广告通常通过广义第二价格拍卖以确定性方式分配，按广告预期带来的福利进行排序。这在记录数据中形成了一个反馈循环：曝光与所分配的广告位相互混淆，接近中选的候选广告始终未被观测到，而新排序模型的反事实分析在拍卖日志中缺乏数据支持。随机化可以使这些效应变得可识别，但在付费分配机制中，其代价是福利和潜在收入的损失。我们的工作研究了将探索集中在近乎平局情形上的分数扰动方法，从而最小化机会成本。我们证明，将每个分数乘以Fréchet噪声可以使排名分布对拍卖的货币规模保持不变，诱导出具有可处理的项目-位置倾向性的Plackett-Luce策略，并允许存在一个逐次实现的临界价格，使以价值最大化为目标的广告商的激励保持不变。

    arXiv:2612.26479v1 Announce Type: cross  Abstract: Sponsored advertisements in marketplaces are typically allocated deterministically through a Generalised Second-Price auction, ranking ads by the expected welfare they will entail. This creates a feedback loop in logged data: exposure is confounded with the allocated slot, near-miss candidates remain unobserved, and counterfactuals for new ranking models lack support in auction logs. Randomisation can make these effects identifiable, but in a priced allocation it is paid for in welfare and potential revenue. Our work studies score perturbations that concentrate exploration on near-ties, minimising opportunity cost. We show that multiplying each score by Fr\'echet noise leaves the ranking distribution invariant to the monetary scale of an auction, induces a Plackett--Luce policy with tractable item--position propensities, and admits a per-realisation critical price that leaves the incentives of value-maximising advertisers unchanged. Re
    
[^7]: 当品味遇见意图：Apple Music 搜索的相关性门控个性化

    Where Taste Meets Intent: Relevance-Gated Personalization for Apple Music Search

    [https://arxiv.org/abs/2612.26242](https://arxiv.org/abs/2612.26242)

    本文为 Apple Music 搜索提出了一种相关性门控的个性化机制，利用无需额外训练的轻量级用户嵌入，将品味相似度与播放历史信号相结合，在避免信息茧房的同时使转化率显著提升并已全球上线。

    

    音乐搜索查询往往具有歧义性："red" 可能是一首歌、一张专辑或一位艺术家，取决于用户的意图。我们为 Apple Music 搜索提出了一种相关性门控的个性化机制。该机制采用一种轻量级用户嵌入，通过对每个用户历史中的物品嵌入进行均值池化得到，无需单独的用户塔或额外训练。相关性门控分数将用户特征与基础排序器相结合，并可防止信息茧房的形成。个性化项将发现信号（品味相似度）与历史匹配信号（播放次数亲和度）配对，且在没有用户历史时该机制能够优雅降级。在美国商店进行的在线 A/B 测试显示，整体转化率提升了 0.26%，受影响会话的转化率提升了 0.56%，目前该机制已在全球范围上线。

    arXiv:2612.26242v1 Announce Type: new  Abstract: Music search queries are often ambiguous: "red" could be a song, an album, or an artist, depending on the user's intent. We present a relevance-gated personalization mechanism for Apple Music search. A lightweight user embedding, mean-pooled from the item embeddings in each user's history, requires no separate user tower or additional training. A relevance-gated score combines user features with the base ranker and prevents filter bubbles. The personalization term pairs a discovery signal (taste similarity) with a historical-match signal (play-count affinity), and the mechanism degrades gracefully when no history is available. Online A/B testing on the US storefront yields +0.26% overall conversion and +0.56% on affected sessions, and the mechanism now runs worldwide.
    
[^8]: RecFormer：从协同扩展到工业服务的统一特征交互与序列建模

    RecFormer: Unified Feature Interaction and Sequence Modeling from Co-Scaling to Industrial Serving

    [https://arxiv.org/abs/2612.26106](https://arxiv.org/abs/2612.26106)

    RecFormer 提出统一的编码器-解码器架构，通过领域感知与目标感知双序列编码器及序列记忆标记机制，实现稠密特征交互与长序列建模的协同扩展，并针对工业训练与服务部署进行了协同设计。

    

    工业界的排序模型日益将特征交互与序列建模统一起来，以同时扩展稠密容量和序列长度。然而，大多数现有的统一骨干网络在处理异构字段和多域历史行为时，难以在效率与双向信息流之间取得平衡，往往带来高计算复杂度或行为噪声。我们提出 RecFormer，一种专为稠密-序列协同扩展与工业服务设计的统一编码器-解码器架构。领域感知序列编码器（DASE）在不依赖候选物品条件化的情况下，对每个行为域应用领域特定的注意力，实现高效编码；而目标感知序列编码器（TASE）则通过候选物品反馈，更新从长历史中压缩得到的紧凑序列记忆标记。随后，序列解码器将两个编码序列与序列记忆标记读取进异构的非序列化标记中，实现可扩展的特征交互。我们将该架构与训练和服务部署进行协同设计。

    arXiv:2612.26106v1 Announce Type: new  Abstract: Industrial ranking models increasingly unify feature interaction and sequence modeling to scale dense capacity and sequence length. Yet most existing unified backbones struggle to handle heterogeneous fields and multi-domain histories while balancing efficiency with bidirectional information flow, often incurring high complexity or behavioral noise. We propose RecFormer, a unified Encoder--Decoder architecture designed for dense--sequence co-scaling and industrial serving. A Domain-Aware SeqEncoder (DASE) applies domain-specific attention to each behavior domain without candidate conditioning for efficient encoding, while a Target-Aware SeqEncoder (TASE) updates compact Seq Memory Tokens condensed from long histories with candidate feedback. A SeqDecoder then reads both encoded sequences and Seq Memory Tokens into heterogeneous non-sequential tokens for scalable feature interaction. We co-design this architecture with training and servin
    
[^9]: 超越Top-K：迭代检索细化让弱检索器也能识别商品

    Beyond the Top-K: Iterative Retrieval Refinement Lets a Weak Retriever Identify Products

    [https://arxiv.org/abs/2612.26040](https://arxiv.org/abs/2612.26040)

    提出无需训练的迭代检索细化方法（IRR），让VLM与检索器交替协作、沿目录标签层级从粗到细逐步缩小检索范围，突破了传统Top-K检索的准确率上限，在亚马逊客户照片上把产品识别准确率从28.8%大幅提升至55.7%。

    

    识别真实世界照片中出现的商品目录产品，常见做法是先检索出K个最相似的目录条目，再让视觉-语言模型（VLM）从中挑选一个，因此准确率无法超过检索器的recall@K。我们提出了迭代检索细化（IRR），这是一种无需训练的循环方法，其中VLM的决策会设定下一次检索的范围。按照商品目录从粗到细的标签层级，每次迭代在当前范围内进行检索，VLM在被检索条目的标签中进行选择，被保留标签下的完整目录则成为下一次迭代的范围，直到VLM最终挑选出产品。每次迭代会保留所有处于最可能选项对数概率边际内的候选，这些边际值在校准数据上联合选取。使用现成的8B VLM和CLIP检索器，IRR在亚马逊客户照片上将单次选择的准确率从28.8%提升至55.7%，并从40.1%提升至50.7%

    arXiv:2612.26040v1 Announce Type: new  Abstract: Identifying which catalog product appears in a real-world photo is often approached by retrieving the K most similar catalog items and asking a vision-language model (VLM) to pick one, so accuracy cannot exceed the retriever's recall@K. We propose Iterative Retrieval Refinement (IRR), a training-free loop in which the VLM's decisions set the scope of the next retrieval. Following a label hierarchy of the catalog from coarse to fine, each iteration retrieves within the current scope, the VLM chooses among the labels of the retrieved items, and the full catalog of the kept labels becomes the next scope, until the VLM picks the product. Each iteration keeps every option within a log-probability margin of the most likely one, with the margins chosen jointly on calibration data. With an off-the-shelf 8B VLM and a CLIP retriever, IRR raises accuracy over single-pass selection from 28.8% to 55.7% on Amazon customer photos and from 40.1% to 50.7
    
[^10]: 以分歧促部署：面向大语言模型稀疏评估的不一致度检索方法

    Disagree to Deploy: Discordance Retrieval for Sparse Evaluation of LLMs

    [https://arxiv.org/abs/2612.25779](https://arxiv.org/abs/2612.25779)

    提出DiscoRD框架，通过检索相似过往模型之间的不一致度而非其得分，从理论和实证上显著降低稀疏评估对强大新模型低估的偏差，在多个基准集合上实现更准确的得分估计与模型排名。

    

    对每一个新的大语言模型在每一个基准上进行评估的成本十分高昂。稀疏评估则通过少量答案来估计模型的完整得分，并从过往模型的公开排行榜记录中学习。然而，这些估计往往偏向过往模型，尤其会低估强大的新模型。我们将这种偏差的根源追溯至对相似过往模型得分的检索，并从理论和实证两方面证明：检索这些模型的修正量，即它们之间的不一致度，能够减少这种偏差。我们提出了DiscoRD（面向部署的不一致度检索，Discordance Retrieval for Deployment）框架，该框架将这些记录作为评估记忆，并学习应在多大程度上信任相似过往模型之间的不一致度。在Open LLM Leaderboard、WILD、DataDecide和AlpacaEval等基准集合上，DiscoRD在几乎所有设置中都比基线方法更准确，并且能够更可靠地对强大模型进行排名。对不一致度的信任还能改进其他一些已发表的方法。我们还发现，将那些选择……的方法相结合（原文摘要在此处截断）

    arXiv:2612.25779v1 Announce Type: cross  Abstract: Evaluating every new LLM on every benchmark is costly. Sparse evaluation instead estimates a model's full score from a few answers, learning from public leaderboard records of past models. These estimates lean towards past models and underestimate strong new models in particular. We trace this bias to retrieving the scores of similar past models, and show theoretically and empirically that retrieving their corrections, or discordance, reduces it. We propose DiscoRD (Discordance Retrieval for Deployment), a framework that reads these records as an evaluation memory and learns how far to trust the discordance of similar past models. Across the Open LLM Leaderboard, WILD, DataDecide and AlpacaEval benchmark collections, DiscoRD is more accurate than the baselines in nearly all settings and ranks strong models more reliably. Trusting discordance also improves some other published methods. We also find that combining methods that choose the
    
[^11]: 从通用基准到领域特定检索：在土耳其金融法规上评估 Bilge-embedding-1B 及其竞争模型

    From general benchmarks to domain-specific retrieval: evaluating Bilge-embedding-1B and competing models on Turkish financial legislation

    [https://arxiv.org/abs/2612.25729](https://arxiv.org/abs/2612.25729)

    研究者构建了土耳其金融法规检索基准 TR-FinReg，发现通用土耳其语基准上的模型排名无法延续到金融法规领域——Qwen3-Embedding-8B 以 87.6 的 nDCG@10 反超 Bilge-embedding-1B 的 77.2，且采用最大条款分数和重排序可进一步提升检索效果。

    

    我们推出了 TR-FinReg，这是一个针对土耳其金融法规的检索基准。TR-FinReg 包含 1305 个生成的问题以及来自 173 份法律文件的 5795 个条款。我们比较了十个嵌入模型和 BM25，以检验模型在通用土耳其语基准上的排名是否能够延续到这一领域。在条款级 nDCG@10（0-100）上，Qwen3-Embedding-8B 得分为 87.6，BM25 得分为 82.7，Bilge-embedding-1B 得分为 77.2。Qwen 领先 Bilge 10.4 分（95% 按法律文件聚类的置信区间为 8.6 至 12.2），这与开发者报告的通用基准上的排名顺序恰好相反。Bilge 在另一项标题-正文匹配任务中排名第一。对于文档检索，采用条款最大分数的方法提升了所有十个嵌入模型的 Recall@1。重排序在 500 个问题上将第一阶段分数的差距从 12.5 分缩小至 4.9 分。在对 723 个具有唯一对齐支持文本问题的探索性分析中，64 词窗口更频繁地与源条款重叠……（原文摘要在此处截断）

    arXiv:2612.25729v1 Announce Type: new  Abstract: We introduce TR-FinReg, a retrieval benchmark for Turkish financial legislation. TR-FinReg contains 1305 generated questions and 5795 articles from 173 legal instruments. We compare ten embedding models and BM25 to test whether rankings on a general Turkish benchmark carry over to this domain. Qwen3-Embedding-8B scored 87.6 on article-level nDCG@10 (0-100), BM25 scored 82.7 and Bilge-embedding-1B scored 77.2. Qwen led Bilge by 10.4 points (95% instrument-clustered interval 8.6 to 12.2), reversing their order on a developer-reported general benchmark. Bilge ranked first in a separate heading-to-body task. For document retrieval, taking the maximum article score improved Recall@1 for all ten embedding models. Reranking narrowed the range of first-stage scores from 12.5 to 4.9 points on 500 questions. In an exploratory analysis of 723 questions with uniquely aligned supporting text, 64-word windows more often overlapped the source article w
    
[^12]: CaVE：面向异构转化排序的可比价值混合专家模型

    CaVE: Comparable-Value Mixture-of-Experts for Ranking Heterogeneous Conversions

    [https://arxiv.org/abs/2612.25649](https://arxiv.org/abs/2612.25649)

    论文提出 CaVE，一种可比价值混合专家模型，通过将异构转化标签映射到统一的转化事件并结合外部估计的因果价值，实现了跨转化类型良定义的期望价值排序。

    

    一个促销展示位往往需要在不同的转化行为之间做出选择：订阅注册或信贷产品申请（二元标签）、接受配送或完成交易（计数标签）、或兑换现金奖励（连续金额标签）。这些标签并不共享同一相关性尺度，其价值也不尽相同。标准的学习排序方法假设它们共享尺度，因此更丰富的标签空间会产生更分散的成对标签差异，共享优化器可能会根据标签分辨率而非用户亲和度来分配模型容量。而简单的按类型标量重加权无法压缩这种类型内的分散性。我们将该问题形式化为异构实体排序，并提出 CaVE——一种可比价值混合专家模型，使期望价值排序在不同转化类型之间具有良好的定义。CaVE 将每个原始标签映射到一个共同的转化事件，使各类型概率具有可比性，将其与外部估计的因果价值项配对，并对共享的专家池进行路由……（摘要原文在此处截断）

    arXiv:2612.25649v1 Announce Type: new  Abstract: A promotional slot often has to pick one action among unlike conversions: signing up for a subscription or credit product (binary), taking a delivery or completing transactions (counts), or redeeming cash rewards (continuous dollars). These labels do not share a relevance scale, and they are not worth the same. Standard learning-to-rank assumes they do, so richer label spaces produce more dispersed pairwise label differences and a shared optimizer can allocate capacity by label resolution rather than user affinity. Scalar per-type reweighting cannot compress that within-type dispersion. We formalize this as heterogeneous entity ranking and present CaVE, a comparable-value mixture-of-experts that makes expected-value ranking well-defined across types. CaVE maps each raw label to a common conversion event so per-type probabilities are comparable, pairs them with an externally estimated causal value term, and routes a shared expert pool wit
    
[^13]: 生成式上下文排序：推荐列表的请求级全局优化

    Generative Contextual Ranking: Request-Level Global Optimization of Recommendation Slates

    [https://arxiv.org/abs/2612.25623](https://arxiv.org/abs/2612.25623)

    提出生成式上下文排序（GCR），通过自回归的请求级列表构建取代传统的独立评分方式，捕捉物品间的冗余、互补和位置依赖等效应，实现推荐列表的全局优化。

    

    现代推荐系统通常对用户-物品对进行独立评分，即使用户实际上是以有序列表的形式消费推荐结果的。这种不匹配导致排序器无法建模物品的效用如何依赖于之前的推荐，并可能将冗余内容紧密放置在一起，降低多样性并损害用户体验。为解决这一问题，我们提出生成式上下文排序（GCR），用自回归的请求级列表构建取代独立评分。在每一步，GCR 基于用户历史和已放置的物品来选择下一个物品，从而捕捉物品间的效应，如主题冗余、互补性和位置依赖。GCR 是一种轻量级的架构改动，可以插入任何排序阶段而无需全栈重写。其主要代价是自回归解码带来的服务开销，我们通过一系列服务优化来抵消这一开销……

    arXiv:2612.25623v1 Announce Type: cross  Abstract: Modern recommender systems typically score user-item pairs independently, even though users consume recommendations as ordered slates. This mismatch prevents rankers from modeling how an item's utility depends on earlier recommendations and can place redundant content close together, reducing diversity and degrading user experience. To solve this problem, we propose Generative Contextual Ranking (GCR), which replaces independent scoring with autoregressive, request-level slate construction. At each step, GCR selects an item conditioned on the user's history and the items already placed, capturing inter-item effects such as topical redundancy, complementarity and position dependence. GCR is a lightweight architectural change that can be inserted at any ranking stage without a full-stack rewrite. Its principal cost is the serving overhead of autoregressive decoding, which we offset with a set of serving optimizations that improve through
    
[^14]: 多跳问答中面向自适应检索增强生成的句子过滤方法

    Sentence Filtering for Adaptive Retrieval-Augmented Generation in Multi-Hop Question Answering

    [https://arxiv.org/abs/2612.25581](https://arxiv.org/abs/2612.25581)

    该论文提出在基于不确定性的自适应检索增强生成中引入句子级过滤，比较了段内句子过滤与跨段落全局句子过滤两种策略，以提升多跳问答的答案生成质量。

    

    自适应检索增强生成（RAG）系统（如自我感知知识检索SeaKR）通常基于大语言模型（LLM）的内部不确定性迭代地检索文本段落，但会将检索到的完整段落直接作为外部上下文使用，而不过滤其中的无关内容，这可能会降低答案生成的质量。在本工作中，我们研究了应用于检索段落的句子级过滤方法如何影响基于不确定性的自适应RAG在多跳问答中的答案生成效果。我们比较了两种过滤方法：段内句子过滤（WPSF），即独立地对每个检索到的段落内的句子进行过滤，并将所有过滤后的段落传递给LLM；以及跨段落句子过滤（CPSF），即在所有检索到的段落中全局地选择最相关的句子，并将一个融合后的单一段落传递给LLM。在HotpotQA和2WikiMultiHopQA多跳问答数据集上的初步结果表明……

    arXiv:2612.25581v1 Announce Type: cross  Abstract: Adaptive Retrieval-Augmented Generation (RAG) systems such as Self-aware Knowledge Retrieval (SeaKR) typically retrieve passages iteratively based on the Large Language Model (LLM)'s internal uncertainty, but use the full retrieved passages as external context without filtering irrelevant content which can reduce answer generation quality. In this work, we examine how sentence-level filtering methods applied to retrieved passages affect answer generation in uncertainty-based adaptive RAG for multi-hop question answering. We compare two filtering approaches: within-passage sentence filtering (WPSF), which filters sentences within each retrieved passage independently and passes all filtered passages to the LLM, and cross-passage sentence filtering (CPSF), which selects the most relevant sentences globally across all retrieved passages and passes a single fused passage to the LLM. Preliminary results on the HotpotQA and 2WikiMultiHopQA mu
    
[^15]: 基于概念格间类比推理的安全关键知识迁移

    Analogical Reasoning Between Concept Lattices for Safety-Critical Knowledge Transfer

    [https://arxiv.org/abs/2612.25564](https://arxiv.org/abs/2612.25564)

    该论文提出一种利用大语言模型将自然语言标准解析为编码精化关系的概念格，并通过融合语义与结构相似性的新颖评分算法在格间映射相似子区域，从而实现安全关键领域间知识迁移的类比推理方法。

    

    信息物理系统的维护与认证过程依赖于编码在自然语言标准和操作规程中的知识。然而，将这些知识跨领域迁移仍然是非正式且容易出错的，尤其是在涉及安全关键的精化约束时。为应对这一挑战，我们提出了一种类比推理方法，利用大语言模型将自然语言文本解析为结构化的概念格，以编码概念之间的精化关系。给定建模为概念格的源领域和目标领域，我们设计了一种算法来映射格中相似的子区域。该算法从概念（节点）级别的对应关系出发（通过基于嵌入的语义相似性识别），采用一种新颖的量化评分来寻找匹配区域，该评分同时捕捉语义与结构相似性。我们的算法旨在强制执行精化一致性约束。

    arXiv:2612.25564v1 Announce Type: new  Abstract: Maintenance and certification processes for cyber-physical systems have relied on knowledge encoded in natural language standards and operating procedures. However, transferring this knowledge across domains remains informal and error-prone, particularly when involving safety-critical refinement constraints.   To address this challenge, we present an analogical reasoning method that leverages large language models to parse natural language text into structured concept lattices that encode refinement relations among concepts. Given source and target domains modeled as concept lattices, we design an algorithm to map analogous subregions in the lattices. Starting from concept (node)-level correspondences, identified using embedding-based semantic similarity, our algorithm finds matching regions using a novel quantitative score that jointly captures semantic and structural similarity. Our algorithm is designed to enforce refinement consisten
    
[^16]: 我们告诉它不要相信自己，它却依然如此：模型遵循的是所呈现的内容而非书面规则

    We Told It Not to Trust Itself, and It Did Anyway: Models Follow What Is Served Over What Is Written

    [https://arxiv.org/abs/2612.25252](https://arxiv.org/abs/2612.25252)

    研究发现，即便存在书面规则要求模型优先采信用户记录，模型仍倾向于遵循实际呈现给它的最新冲突记录；只有把冲突记录的日期标注为最旧，才能真正在所有模型上提升对用户指令的遵循准确率。

    

    编码助手会将笔记保存在记忆文件中，既包括用户告诉它的内容，也包括它自己得出的结论，并在之后重新读取这些笔记。让用户的话保持优先的一个简单方法是标记用户的笔记，并以书面形式告诉模型用户的记录优先。如果用户将截止日期改到了周五，而较早的助手笔记上写的是周四，那么该规则会告诉模型回答周五。我们测试了模型是否遵循这种“书面”规则。我们从维基百科编辑历史构建记录列表，将最新的值视为用户的记录，并添加一条包含模型自身取值的冲突记录。在七个开源模型上，为每条记录添加标签几乎不改变准确率，而优先级指令也仍留下大量错误。模型遵循的是“所呈现”的内容。即使有标签和指令，模型也常常根据日期最新的冲突记录作答；相反，若将该冲突记录的日期标注为最旧，则能在所有模型上提升准确率。

    arXiv:2612.25252v1 Announce Type: cross  Abstract: A coding assistant saves notes in a memory file, both what the user told it and what it concluded, and rereads them later. A simple way to keep the user's word first is to mark the user's notes and tell the model in writing that they come first. If the user moved a deadline to Friday but an older assistant note says Thursday, that rule tells the model to answer Friday. We test whether models follow such a `written' rule. We build record lists from Wikipedia edit histories, treat the newest values as the user's records, and add one conflicting record holding the model's own value. Across seven open models, labelling every record barely changes accuracy, and the priority instruction leaves many errors. The model follows what is `served'. Even with the label and instruction in place, models often answer from a conflicting record dated newest, and giving it the oldest date instead raises accuracy on every model. On a second record set, whe
    
[^17]: TimeFolder：一种面向时间导向数据可视化的自适应压缩框架

    TimeFolder: An Adaptive Compression Framework for Time-Oriented Data Visualization

    [https://arxiv.org/abs/2612.25249](https://arxiv.org/abs/2612.25249)

    TimeFolder是一个基于最小描述长度（MDL）原则的自适应压缩框架，它将压缩视为视觉传达任务以最小化视觉信息损失，并能根据不同可视化目标定制压缩策略，有效解决了超长时间导向数据可视化中的过度绘制和模式遮挡问题。

    

    可视化超长时间导向数据面临着诸如过度绘制和模式被遮挡等挑战，而传统压缩技术往往无法保留关键的视觉细节。为了解决这些挑战，我们提出了TimeFolder，一个基于最小描述长度（MDL）原则的通用数据压缩框架。TimeFolder将压缩视为一项视觉传达任务，在适应不同可视化场景的同时最小化视觉信息损失。为了展示其通用适用性，我们定义了四个视觉信息（VI）函数，每个函数针对特定的可视化目标定制，展示了TimeFolder如何根据分析需求定制压缩策略。我们通过两个真实世界的案例研究——机场调度和温度趋势分析——对该框架进行了评估，并将其与PAA和RNNA等标准技术进行了性能比较。定量和定性结果表明……

    arXiv:2612.25249v1 Announce Type: cross  Abstract: Visualizing ultra-long time-oriented data presents challenges such as overplotting and obscured patterns, while traditional compression techniques often fail to preserve critical visual details. To address these challenges, we introduce TimeFolder, a general-purpose data compression framework grounded in the Minimum Description Length (MDL) principle. TimeFolder treats compression as a visual communication task, minimizing visual information loss while adapting to different visualization contexts. To demonstrate its general applicability, we define four Visual Information (VI) functions, each tailored to a specific visualization goal, showing how TimeFolder customizes compression based on analytical needs. We evaluate the framework through two real-world case studies, airport scheduling and temperature trend analysis, comparing its performance against standard techniques such as PAA and RNNA. Quantitative and qualitative results demons
    
[^18]: 存在分歧的维基：多元主义作为审议型知识系统的表示原语

    Wikis That Disagree: Pluralism as a Representation Primitive for Deliberative Knowledge Systems

    [https://arxiv.org/abs/2612.25242](https://arxiv.org/abs/2612.25242)

    论文提出 Mushawara 系统，主张将多元主义作为共享知识库中每条记录的模式级表示原语而非路由逻辑，从而在利益相关者结论分歧的多元领域中忠实保留各立场的归因信息。

    

    arXiv:2612.25242v1 公告类型：cross（跨列表）摘要：协作式信息系统日益依赖由大语言模型（LLM）策展的共享知识库：这类受模式约束的档案能够在多次查询之间积累结构化证据，而不是在每次调用时从零重新推导。在多元主义领域中——即利益相关者共享相同证据却得出实质性不同结论的领域——此类系统面临一个结构性问题：将各利益相关者的立场合并为单一共享记录会破坏区分不同立场的归因信息，而任何检索或推理层都无法重建在策展阶段就已被丢弃的归因。本文要探讨的问题是：相较于将多元主义编码为仅处理预期查询类型的路由逻辑，将多元主义编码为共享知识库中每条记录的模式约束，是否会改变系统能够忠实报告的内容。我们提出了 Mushawara 系统，并在伊斯兰法学中实例化了这一设计——这是一个拥有四个法律学派的领域。

    arXiv:2612.25242v1 Announce Type: cross  Abstract: Cooperative information systems increasingly rely on LLM-curated shared knowledge bases: schema-constrained archives that accumulate structured evidence across queries rather than re-deriving it from scratch on every call. In pluralistic domains, where stakeholders share the same evidence but reach materially different conclusions, such systems face a structural problem: consolidating per-stakeholder positions into a single shared record destroys the attribution that distinguishes one position from another, and no retrieval or reasoning layer can reconstruct attribution that was discarded at curation time. The question is whether encoding pluralism as a schema constraint on every record in the shared knowledge base changes what a system can faithfully report, compared to encoding it as routing logic that handles only anticipated query types. We present Mushawara and instantiate the design in Islamic jurisprudence, a domain with four li
    
[^19]: EnterpriseSaga：面向演化中企业知识的十亿级令牌证据检索与推理基准

    EnterpriseSaga: A Billion-Token Benchmark for Evidence Retrieval and Reasoning over Evolving Enterprise Knowledge

    [https://arxiv.org/abs/2612.25235](https://arxiv.org/abs/2612.25235)

    提出了EnterpriseSaga——一个基于合成B2B SaaS公司的十亿级令牌企业证据检索与推理基准，通过粗到细企业模拟框架和问题条件增强机制生成跨18个月、12个系统的966个问题，并证明重排序与迭代搜索可提升回答质量但全语料性能仍面临挑战。

    

    企业问答需要在跨系统连接证据的同时，区分共享参与者、术语和业务背景的不同活动。我们提出了EnterpriseSaga，一个围绕一家合成B2B SaaS公司构建的十亿级令牌证据检索与推理基准。该基准包含966个问题，跨越18个月的时间跨度和12个企业系统，导出的序列化数据包含12.13亿个令牌。我们的“粗到细企业模拟框架”在共享的公司历史中开发项目和重复性运营，并生成基于这些活动的文档制品。为了更细致地刻画真实公司运营中的重复性和重叠性，问题条件增强机制利用可比活动的制品来丰富局部业务背景。在对七个系统的评估中，重排序和迭代搜索能够提升回答质量，尽管全语料库下的性能仍显著低于（截断处）。

    arXiv:2612.25235v1 Announce Type: cross  Abstract: Enterprise question answering requires connecting evidence across systems while distinguishing activities that share participants, terminology, and business context. We introduce EnterpriseSaga, a billion-token benchmark for evidence retrieval and reasoning built around a synthetic B2B SaaS company. It contains 966 questions spanning 18 months and 12 enterprise systems, with 1.213 billion tokens in the exported serialization. Our Coarse-to-Fine Enterprise Simulation Framework develops projects and recurring operations within a shared company history and generates artifacts grounded in their activities. To represent the repetition and overlap of real company operations in finer detail, question-conditioned augmentation enriches local business contexts with artifacts of comparable activities. Across seven evaluated systems, reranking and iterative search improve answer quality, although full-corpus performance remains substantially below
    
[^20]: 检索策略至关重要：基于大语言模型的海关关税归类的系统性评估

    Retrieval Strategies Matter: A Systematic Evaluation of LLM-Based Customs Tariff Classification

    [https://arxiv.org/abs/2612.25182](https://arxiv.org/abs/2612.25182)

    该论文系统评估了四种检索策略在八个大语言模型与900个海关关税归类任务上的表现，发现检索策略是决定分类性能的关键因素——配备合适检索策略的较弱模型可以超越检索不当的更强模型。

    

    大语言模型为海关关税归类提供了一种有前景的方法，但可靠的细粒度分类需要访问庞大且不断更新的关税名录。虽然检索可以在推理时提供这些信息，但检索策略相对于底层模型能力如何影响分类性能仍不清楚。我们系统评估了四种检索策略，涵盖八个大语言模型和900个分类任务，涉及10位数的美国协调关税表（HTSUS）和欧盟TARIC名录。我们发现检索策略是性能的主要决定因素：有效的检索缩小了不同层级模型之间的差距，配备适当检索的较弱模型可以胜过检索效果较差的更强模型。层次化指导对较弱模型尤其有益，而较强模型使用更简单、更高效的品目级检索即可达到相当的性能。从适用的（原文摘要在此处被截断）

    arXiv:2612.25182v1 Announce Type: new  Abstract: Large language models offer a promising approach to customs tariff classification, but reliable fine-grained classification requires access to large and evolving tariff nomenclatures. While retrieval can provide this information at inference time, it remains unclear how retrieval strategy affects classification performance relative to the capability of the underlying model. We systematically evaluate four retrieval strategies across eight LLMs and 900 classification tasks spanning the 10-digit HTSUS and EU TARIC nomenclatures. We find that retrieval strategy is a major determinant of performance: effective retrieval narrows gaps between model tiers, and weaker models with appropriate retrieval can outperform stronger models with less effective retrieval. Hierarchical guidance particularly benefits weaker models, whereas stronger models perform comparably with simpler, more efficient heading-level retrieval. Retrieval from the applicable 
    
[^21]: 检索有用性作为小型RAG模型的自动偏好信号

    Retrieval Usefulness as an Automatic Preference Signal for Small RAG Models

    [https://arxiv.org/abs/2612.25176](https://arxiv.org/abs/2612.25176)

    该论文提出将检索有用性（通过对比有/无检索条件下答案的精确匹配与token-F1分数）作为自动偏好信号来构建DPO训练配对，从而在无需人工偏好标注的情况下显著提升小型RAG模型的词汇匹配性能，但语义层面的提升有限。

    

    检索有用性能否在无需人工偏好标注的情况下，为小型检索增强生成（RAG）模型提供一种自动的偏好信号？我们从无标注的段落中生成合成问题与参考资料，对比使用检索与不使用检索所生成的答案，并利用事后精确匹配和token-F1分数来构建直接偏好优化（DPO）训练配对。两个候选答案在生成过程中均未看到合成参考资料。最终的混合来源数据池包含来自SQuAD、TriviaQA和HotpotQA证据的111,096个去重配对。在一个固定的2,000个问题的SQuAD评估中，DPO使Qwen2.5-1.5B的RAG F1分数从0.2347提升至0.3359，使Llama-3.2-1B从0.1535提升至0.2578。随机化偏好方向则会消除词汇层面的增益。然而，自动化的语义正确性差异仅为+0.60个百分点，其95%置信区间为[-0.79, +2.04]；一项对来源盲测的作者比较也未发现明显差异。

    arXiv:2612.25176v1 Announce Type: cross  Abstract: Can retrieval usefulness provide an automatic preference signal for small retrieval-augmented generation (RAG) models without human preference annotation? We generate synthetic questions and references from unlabelled passages, compare answers generated with and without retrieval, and use post-hoc exact-match and token-F1 scores to construct Direct Preference Optimization (DPO) pairs. Neither candidate sees the synthetic reference during generation. The final mixed-source pool contains 111,096 deduplicated pairs from SQuAD, TriviaQA and HotpotQA evidence. On a fixed 2,000-question SQuAD evaluation, DPO increases RAG F1 from 0.2347 to 0.3359 for Qwen2.5-1.5B and from 0.1535 to 0.2578 for Llama-3.2-1B. Randomising preference directions removes the lexical gain. However, the automated semantic-correctness difference is only +0.60 percentage points, with a 95% interval of [-0.79, +2.04]; an origin-blinded author comparison also finds no de
    
[^22]: 固定惩罚探针下向量长度会改变MTEB分类任务的排名

    Vector length shifts MTEB classification rankings under a fixed-penalty probe

    [https://arxiv.org/abs/2612.23818](https://arxiv.org/abs/2612.23818)

    该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。

    

    用于文档路由和筛选的文本嵌入模型通常通过大规模文本嵌入基准（MTEB）来选择。其分类任务通过在每个类别的少量冻结向量上训练带有固定 $\ell_2$ 惩罚的逻辑回归探针来为模型打分，而将向量缩放 $c$ 倍等价于将该惩罚除以 $c^2$。对所有包含分类分数的254个英语模型进行审计后发现，58个模型根据其配置返回未归一化的向量，另有7个模型可能也是如此。通过基准自身的流程对其中37个模型重新评分，将每个向量归一化为单位长度（83%的官方任务分数在半分以内复现）。在单位长度下，所有37个模型在Banking77上的准确率均下降，而35个模型在TweetSentimentExtraction上的准确率上升。在七任务分类排名中，Kendall's $\tau_b$ 为0.955，共有715个模型对交换了排名顺序。37个模型中有30个排名下降，最多下降58位。

    arXiv:2612.23818v1 Announce Type: new  Abstract: Text-embedding models for routing and filtering documents are often chosen with the Massive Text Embedding Benchmark (MTEB). Its classification tasks score a model by training a logistic-regression probe with a fixed $\ell_2$ penalty on a few frozen vectors per class, and rescaling the vectors by $c$ is equivalent to dividing that penalty by $c^2$. An audit of the 254 English models with all classification scores finds 58 that return unnormalised vectors by their configuration and 7 more that probably do. Thirty-seven of them were re-scored through the benchmark's own pipeline with each vector normalised to unit length (83% of official task scores reproduce within half a point). At unit length, Banking77 accuracy falls for all 37 models and TweetSentimentExtraction accuracy rises for 35. In the seven-task classification ranking, Kendall's $\tau_b$ is 0.955 and 715 model pairs swap order. Thirty of the 37 models fall, by up to 58 places, 
    
[^23]: 1STAR：面向操作员中心的交互式视频事件检索系统的叙事故事结构化

    1STAR: Narrative Story Structuring for Operator-Centric Interactive Video Event Retrieval System

    [https://arxiv.org/abs/2612.19079](https://arxiv.org/abs/2612.19079)

    1STAR系统通过将OCR和ASR文本结构化为叙事故事单元（片头、主体、插播、片尾），并用单一长上下文嵌入索引取代多编码器排名融合，自动化了交互式视频检索中的操作摩擦，将R@50从86.5%提升至94.0%，同时保留操作员的控制权。

    

    在时间压力下进行交互式视频事件检索给操作员和引擎都带来了负担：查询必须精简以适应编码器，模态需要不断开启和关闭，还需要记住非目标片段。我们提出1STAR，通过两种方式默认自动化这些摩擦点，同时保留操作员的控制权。第一，叙事故事模态：Gemini 3.8 Flash将OCR和ASR文本结构化为片头（Intro）、主体（Main）、插播（Bump）和片尾（Outro）单元，取代嘈杂的独立文本通道。在WeMM系统中，原始的OCR和ASR通道会稀释排名，将R@50从86.5%降低到79.0%；而合成的故事通道将其提升到94.0%。同样的单元还驱动故事级别的去重和提交防护机制；在100个手工标记的插播片段上，开始和结束误差总和最多为3秒（其中88个在1秒以内）。第二，一个长上下文嵌入索引接受未经修剪的提示，取代三个双编码器的排名融合。在200个团队编写的已知条目查询上（英文翻译……摘要在此处截断）。

    arXiv:2612.19079v1 Announce Type: new  Abstract: Interactive video event retrieval under time pressure burdens the operator as well as the engine: queries must be trimmed to fit the encoder, modalities switched on and off, and non-target segments remembered. We present 1STAR, automating these frictions by default while preserving operator control, in two ways. First, a narrative Story modality: Gemini 3.8 Flash structures OCR and ASR into Intro, Main, Bump and Outro units, replacing noisy separate text lanes. Added to WeMM, raw OCR and ASR lanes dilute ranking and lower R@50 from 86.5% to 79.0%; the synthesized Story lane raises it to 94.0%. The same units drive story-level deduplication and submission guardrails; on 100 hand-marked bumpers, start and end errors sum to at most 3 s (88 within 1 s). Second, one long-context embedding index (WeMM-Embedding-2B) accepts untrimmed hints in place of a rank fusion of three dual-encoders. On 200 team-written known-item queries (English translat
    
[^24]: 面向长期角色扮演智能体的角色人设条件化记忆构建

    Persona-Conditioned Memory Construction for Long-Term Role-Playing Agents

    [https://arxiv.org/abs/2612.06745](https://arxiv.org/abs/2612.06745)

    该论文提出 DualMem 方法，将客观事实与角色人设条件化的洞察作为相互关联的记忆组件存储，并构建 RoleMemo 数据集用于评估长期角色扮演中的记忆构建能力，其通过监督微调与强化学习训练的 40 亿参数模型显著优于现有无人设条件化的零样本记忆框架。

    

    arXiv:2612.06745v1 公告类型：新论文 摘要：持续的角色扮演不仅仅是检索过去的事件：智能体必须记住这些事件与其被赋予的角色之间的关联。现有的记忆系统通常只保留中立的客观事实，而将这种解读工作留到回复生成阶段。我们通过 RoleMemo 数据集研究角色人设条件化的记忆构建，该数据集包含相互独立的训练集与评估集，用于对长对话中分散的证据进行推理。其四个推理任务同时评估事实检索能力以及做出符合角色设定回复所需的人物解读能力。在 RoleMemo 上的评估揭示了无人设条件化框架的关键局限。为此，我们提出 DualMem，它将事实和基于角色人设的洞察作为相互关联的记忆组件进行存储。一个 40 亿参数的构建模型通过监督微调和强化学习来学习这一过程。在 RoleMemo 上，训练后的模型优于所评估的由 De（原文在此处截断）驱动的零样本记忆框架。

    arXiv:2612.06745v1 Announce Type: new  Abstract: Persistent role-playing requires more than retrieving past events: an agent must remember how those events relate to its assigned character. Existing memory systems commonly preserve neutral facts, leaving such interpretation to response generation. We study persona-conditioned memory construction through RoleMemo, a dataset with separate training and evaluation splits for reasoning over dispersed evidence in long conversations. Its four reasoning tasks evaluate factual retrieval and the interpretations needed for in-character responses. Evaluation on RoleMemo exposes critical limitations of persona-agnostic frameworks. We thus propose DualMem, which stores facts and persona-conditioned insights as linked memory components. A 4-billion-parameter construction model learns this process through supervised fine-tuning and reinforcement learning. On RoleMemo, the trained model outperforms the evaluated zero-shot memory frameworks driven by De
    
[^25]: 密集检索何时需要非对称几何？共享投影与双投影的偏差-方差理论

    When Does Dense Retrieval Need Asymmetric Geometry? A Bias-Variance Theory of Shared and Dual Projections

    [https://arxiv.org/abs/2609.32488](https://arxiv.org/abs/2609.32488)

    该论文建立了低秩双线性评分的偏差-方差理论，证明双（非对称）投影仅在方向信号强度超过额外自由度的估计代价时优于共享投影，并据此提出CARS选择器自动决定密集检索应采用何种投影几何。

    

    密集检索为检索增强生成、语义搜索和问答系统提供核心支撑，但在共享投影与双投影这两类查询-文档投影之间进行选择的理论基础仍不明确。我们针对低秩双线性评分提出了一个偏差-方差理论：共享投影只能诱导半正定算子，而双投影可以实现任意低秩算子。我们推导出二者之间精确的近似差距，并证明了一个局部高斯边界：当平方方向信号超过其额外自由度带来的估计代价时，双投影恰好具有更低的风险。这一边界启发我们提出交叉拟合非对称风险选择器（CARS），它从训练样本对中估计可复现的方向信号；其高斯对应版本具有精确的选择功效与遗憾公式。在该理论指导下，我们在多个数据集和嵌入模型上开展了检索实验，并测量了双投影相对于共享投影的平均 NDCG 提升。

    arXiv:2609.32488v2 Announce Type: replace-cross  Abstract: Dense retrieval powers retrieval-augmented generation, semantic search, and question answering, yet the theoretical basis for choosing between shared and dual query-document projections remains unclear. We introduce a bias-variance theory for low-rank bilinear scoring. Shared projections induce positive-semidefinite operators, whereas dual projections realize arbitrary low-rank operators. We derive their exact approximation gap and prove a local Gaussian boundary: Dual has lower risk exactly when squared directional signal exceeds the estimation cost of its additional degrees of freedom. This boundary motivates the Cross-fitted Asymmetry Risk Selector (CARS), which estimates reproducible directional signal from training pairs; its Gaussian counterpart admits exact selection-power and regret formulas. Guided by the theory, we run retrieval experiments across multiple datasets and embedding models. The mean Dual-minus-Shared NDCG
    
[^26]: 从兴趣到语义ID：面向生成式推荐的基于检索的信用分配

    From Interests to Semantic IDs: Retrieval-Grounded Credit Assignment for Generative Recommendation

    [https://arxiv.org/abs/2609.29983](https://arxiv.org/abs/2609.29983)

    提出基于检索的查询归因方法，为每条推理轨迹分配可追溯的兴趣级信用，从而解决生成式推荐训练中稀疏精确匹配SID奖励导致的信用分配缺口问题。

    

    语义ID（SIDs）将目录中的每个物品编码为一段简短的token序列，使生成式推荐器能够以自回归方式预测下一个物品。推理增强的变体（一种日益普遍的扩展形式）会先生成一段文本推理轨迹，再通过束搜索解码出下一个物品的SID。这类推荐器通常在精确匹配SID奖励下采用组相对策略优化进行训练，而这种奖励在大规模目录中非常稀疏。由此产生两种失败模式：当一组rollout全部未命中目标时，该组的优势为零，不产生任何学习信号；而共享相同SID奖励的rollout无论其推理轨迹差异多大，都会获得完全相同的优势。在这两种情况下，奖励仅反映解码出的SID，而从不反映产生该SID的推理过程，从而造成信用分配缺口。我们通过基于检索的查询归因来弥合这一缺口：每条轨迹被结构化为一个历史摘要、一组兴趣假设以及……

    arXiv:2609.29983v1 Announce Type: cross  Abstract: Semantic IDs (SIDs) encode each catalog item as a short token sequence, enabling generative recommenders to predict the next item autoregressively. Reasoning-enhanced variants, an increasingly common extension, first generate a textual trace and then decode a next-item SID by beam search. Such recommenders are commonly trained with group-relative policy optimization under an exact-match SID reward, which is sparse in large catalogs. Two failure modes follow. When all rollouts in a group miss the target, the group yields zero advantage and no learning signal. Rollouts sharing the same SID reward receive identical advantages, however much their traces differ. In both cases the reward reflects only the decoded SID, never the reasoning that produced it. This creates a credit-assignment gap.   We address this gap with retrieval-grounded query attribution. Each trace is structured into a history summary, a set of interest hypotheses, and a f
    
[^27]: 基于语义ID学习生成式推荐的更优推理

    Learning Better Reasoning for Generative Recommendation with Semantic IDs

    [https://arxiv.org/abs/2609.29973](https://arxiv.org/abs/2609.29973)

    提出Evo-Rec三阶段框架，使生成式推荐系统能够筛选有效的推理轨迹并从自身生成中逐步学习更优的推理，从而避免低质量推理误导物品生成并提升推荐性能。

    

    生成式推荐将物品检索重新表述为序列生成任务，使统一模型能够直接从用户的交互历史中生成下一个物品。语义ID通过将每个物品表示为离散编码，使语义相关的物品之间能够共享知识，从而让这一范式变得高效且可扩展。最近的研究在语义ID生成之前引入显式推理，帮助模型总结用户兴趣并推断可能的偏好转变。然而，推理并不天然有益：不准确或缺乏信息量的推理可能会误导后续的物品生成，最终降低推荐性能。这引出了一个核心挑战：推荐系统如何选择并学习有效的推理轨迹，并从自身生成的内容中逐步演进出更好的推理？在这项工作中，我们提出了Evo-Rec，一个用于学习更优推理并进一步提升推荐性能的三阶段框架。

    arXiv:2609.29973v1 Announce Type: cross  Abstract: Generative recommendation reformulates item retrieval as sequence generation, allowing a unified model to directly generate the next item from a user's interaction history. Semantic IDs further make this paradigm effective and scalable by representing each item as discrete codes, enabling knowledge sharing among semantically related items. Recent studies introduce explicit reasoning before Semantic-ID generation, helping models summarize user interests and infer possible preference transitions. However, reasoning is not inherently beneficial: Inaccurate or uninformative reasoning may mislead subsequent item generation and ultimately degrade recommendation performance. This raises a central challenge: how can a recommender select and learn effective reasoning traces and progressively evolve toward better reasoning from its own generations? In this work, we propose Evo-Rec, a three-stage framework for learning better reasoning and furthe
    
[^28]: 隔离的代价：评估对称双边A/B测试的生态系统成本

    The Price of Isolation: Estimating the Ecosystem Cost of Symmetric Two-Sided A/B Testing

    [https://arxiv.org/abs/2608.04432](https://arxiv.org/abs/2608.04432)

    本文通过极值理论证明，在双边平台对称隔离实验中，匹配质量的重尾分布会导致参与成本不随平台规模扩大而消失，揭示了隔离策略的隐藏生态系统代价。

    

    arXiv:2608.04432v1 公告类型：交叉 摘要：在双边内容平台上，对称双边隔离（将创作者和观众的匹配比例分配到隔离的处理组和对照组子市场）被广泛用于创作者侧和冷启动实验，因为它消除了跨臂市场干扰。然而，隔离会稀释每个观众的候选目录，直觉上认为由此产生的参与成本应随着平台增长而消失：巨大目录的一小部分仍然巨大。我们证明，在参与度的顺序统计模型中，这一直觉是否成立取决于匹配质量的上尾分布。极值理论得出具有尖锐二分法的尾部类别损失定律：对于轻尾或有界尾，损失随候选池增长而消失，而在重尾下，它收敛到一个与规模无关的常数，因此即使将候选池扩大几个数量级，也无法渐近消除该成本。来自两个生产环境的证据支持了这一点。

    arXiv:2608.04432v1 Announce Type: cross  Abstract: On two-sided content platforms, symmetric two-sided isolation (assigning matched fractions of creators and viewers to isolated treatment and control submarkets) is widely used for creator-side and cold-start experiments because it removes cross-arm marketplace interference. Isolation, however, thins each viewer's candidate catalog, and intuition suggests the resulting engagement cost should fade as the platform grows: a small fraction of a vast catalog is still vast. We show that, in an order-statistics model of engagement, whether this intuition holds depends on the upper tail of match quality. Extreme-value theory yields tail-class loss laws with a sharp dichotomy: for light or bounded tails the loss vanishes as the candidate pool grows, whereas under heavy tails it converges to a size-independent constant, so expanding the candidate pool, even by orders of magnitude, does not asymptotically eliminate the cost. Evidence from two prod
    
[^29]: RAG-Stack：联合优化RAG服务性能与质量

    RAG-Stack: Co-Optimizing RAG Serving Performance and Quality

    [https://arxiv.org/abs/2608.03487](https://arxiv.org/abs/2608.03487)

    RAG-Stack通过迭代式设计空间探索算法、工作负载抽象和性能模型，高效发现不同RAG应用与服务系统中质量与性能的帕累托前沿，实现RAG服务性能与答案质量的联合优化。

    

    检索增强生成通过利用从数据库中检索到的信息来增强大语言模型的生成能力，已成为知识密集型应用中广泛使用的方法。然而，现代RAG系统存在许多配置选择，例如检索索引、模型选择以及模型如何调用检索。每种配置都会在答案质量与服务性能之间产生不同的权衡，这使得为特定应用部署选择最优设置变得具有挑战性。我们提出了RAG-Stack，一个用于在多样化的RAG应用和服务系统中高效发现质量-性能帕累托前沿的框架。RAG-Stack由三个部分组成：RAG-PE，一种迭代式设计空间探索算法，用于选择下一个待评估的RAG配置；RAG-IR，面向多样化RAG算法的工作负载抽象；RAG-CM，一个用于预测最优部署的性能模型。

    arXiv:2608.03487v2 Announce Type: replace-cross  Abstract: Retrieval-augmented generation (RAG), which augments large language model (LLM) generation with information retrieved from databases, has become a widely used approach for knowledge-intensive applications. Modern RAG systems, however, expose many configuration choices, such as retrieval indexes, model selections, and how models invoke retrieval. Each configuration yields a different trade-off between answer quality and serving performance, making it challenging to choose the optimal setting for a specific application deployment. We present RAG-Stack, a framework for efficiently discovering quality-performance Pareto frontiers across diverse RAG applications and serving systems. RAG-Stack consists of RAG-PE, an iterative design-space exploration algorithm that selects the next RAG configuration to evaluate; RAG-IR, a workload abstraction for diverse RAG algorithms; and RAG-CM, a performance model that predicts the optimal deploy
    
[^30]: CMT-RAG：面向多轮多跳检索增强生成的互补记忆轨迹

    CMT-RAG: Complementary Memory Traces for Multi-turn Multi-hop RAG

    [https://arxiv.org/abs/2607.26470](https://arxiv.org/abs/2607.26470)

    该论文提出CMT-RAG互补记忆框架，通过将对话记忆表示为子问题级别的推理轨迹来对齐对话记忆与检索，并构建了带有跨轮子问题依赖标注的MuMu-QA多轮多跳RAG基准。

    

    多轮信息检索型对话既需要多跳推理，也需要跨轮次的长程依赖追踪。然而，现有的RAG系统通常将对话记忆表示为原始对话历史、改写后的查询或非结构化摘要，这使得系统难以恢复后续查询所需的先前特定推理步骤和证据。我们的关键洞察是：通过将对话上下文表示为子问题级别的推理轨迹，使对话记忆与检索过程对齐。基于这一洞察，我们提出了MuMu-QA——一个带有显式跨轮子问题依赖标注的多轮多跳RAG基准数据集，以及CMT-RAG——一个面向该场景的互补记忆框架。在每一轮对话中，CMT-RAG采用状态空间轨迹生成器来融合近期的对话上下文，并将当前查询分解为结构化的轨迹草稿，随后这些草稿将被接地……

    arXiv:2607.26470v3 Announce Type: replace  Abstract: Multi-turn information-seeking conversations require both multi-hop reasoning and long-range dependency tracking across turns. However, existing RAG systems typically represent conversational memory as raw dialogue history, rewritten queries, or unstructured summaries, making it difficult to recover the specific prior reasoning steps and evidence required for follow-up queries. Our key insight is to align conversational memory with retrieval by representing dialogue context as sub-question-level reasoning traces. Building on this insight, we introduce \textbf{MuMu-QA}, a benchmark for multi-turn multi-hop RAG with explicit cross-turn sub-question dependency annotations, and \textbf{CMT-RAG}, a complementary memory framework for this setting. At each turn, CMT-RAG employs a state-space trace generator to incorporate recent conversational context and decompose the current query into structured trace drafts. These drafts are then ground
    
[^31]: SALT：面向长上下文压缩的显著性感知词汇特里树

    SALT: Salience-Aware Lexical Trie for Long-Context Compression

    [https://arxiv.org/abs/2607.17486](https://arxiv.org/abs/2607.17486)

    SALT提出了一种显著性感知的词汇特里树框架，通过按句子频率将每句关键词组织成特里树来分配压缩预算，从而避免长上下文提示压缩中主导主题独占预算导致的“主题坍缩”问题。

    

    随着大语言模型（LLM）处理的提示越来越长，计算与KV缓存内存成本已成为推理系统的主要瓶颈。现有的输入级提示压缩方法虽然可以解决这一问题，但它们使用标量相关性得分对每个句子进行排序，将文档视为无结构的单词和句子池。在预算紧张的情况下，这会导致“主题坍缩”现象，即文档的主导主题消耗了全部预算，而出现频率较低但与任务相关的主题则被丢弃。要保持主题覆盖，需要在反复出现的主题之间分配预算，而不是孤立地对句子进行评分。为此，我们提出了SALT，这是一个与模型无关的抽取式框架，它将每个句子的关键词组织成按句子频率（SF）排序的特里树（trie），句子频率是文档主题结构的一种轻量级、可复用的代理指标。这种基于特里树的组织方式平滑了内存分配，并防止主导主题（摘要在此处被截断）

    arXiv:2607.17486v2 Announce Type: replace-cross  Abstract: As large language models (LLMs) process increasingly longer prompts, computation and KV-cache memory costs have emerged as major bottlenecks in inference systems. Existing input-level prompt compression methods address this, but rank each sentence by a scalar relevance score, treating the document as an unstructured pool of words and sentences. Under tight budgets, this causes theme collapse, where the dominant theme(s) of a document consumes the budget, discarding less-frequent yet task-relevant themes. Preserving thematic coverage instead requires allocating the budget across recurring themes rather than scoring sentences in isolation. To this end, we propose SALT, a model-agnostic extractive framework that organizes per-sentence keywords into a trie ordered by sentence frequency (SF), a lightweight, reusable proxy for document thematic structure. This trie-based organization smooths memory allocation and prevents dominant th
    
[^32]: 超越相关性：LLM时代以效用为中心的检索

    Beyond Relevance: Utility-Centric Retrieval in the LLM Era

    [https://arxiv.org/abs/2604.08920](https://arxiv.org/abs/2604.08920)

    本文提出，随着RAG范式的兴起，检索系统的评估与优化目标应从传统的主题相关性转向“以LLM为中心的效用”，即以检索信息对大语言模型生成、推理、验证与行动质量的实际提升作为衡量标准。

    

    信息检索系统传统上优化的是主题相关性，即检索到的文档与查询的匹配程度。然而，相关性只是对更深层目标——效用（utility）的一种近似，即检索到的信息是否真正有助于完成用户的底层任务。检索增强生成（RAG）的兴起从根本上改变了这一范式：检索到的文档不再由用户直接消费，而是作为大语言模型（LLM）生成答案的证据来源。因此，检索效果必须依据其对生成质量的贡献来评估，而不能仅依靠基于相关性的排序指标。本教程认为，检索目标正在从以相关性为中心的优化，演变为以LLM为中心的效用——即检索到的信息能在多大程度上改善目标LLM的生成、推理、验证或行动质量。

    arXiv:2604.08920v2 Announce Type: replace-cross  Abstract: Information retrieval systems have traditionally optimized for topical relevance, the degree to which retrieved documents match a query. However, relevance only approximates a deeper goal: utility, namely, whether retrieved information helps accomplish a user's underlying task. The emergence of retrieval-augmented generation (RAG) fundamentally changes this paradigm. Retrieved documents are no longer consumed directly by users but instead serve as evidence for large language models (LLMs) that produce answers. As a result, retrieval effectiveness must be evaluated by its contribution to generation quality rather than by relevance-based ranking metrics alone. This tutorial argues that retrieval objectives are evolving from relevance-centric optimization toward LLM-centric utility. We define LLM-centric utility as the extent to which retrieved information improves a target LLM's generation, reasoning, verification, or action qual
    
[^33]: NSGR：美团提出的一种基于下一尺度生成的新型重排序方法

    NSGR: A Novel Re-ranking Method via Next-Scale Generation at Meituan

    [https://arxiv.org/abs/2604.05314](https://arxiv.org/abs/2604.05314)

    美团提出NSGR重排序方法，利用基于树的下一尺度生成范式同时兼顾局部与全局视角，并缓解生成器与评估器之间的目标不一致问题。

    

    在现代多阶段推荐系统中，重排序通过建模上下文信息发挥着关键作用。由于组合空间复杂度等固有挑战，越来越多的方法采用生成式范式：生成器在推理阶段生成最优列表，评估器在训练阶段指导生成器的优化。然而，这些方法仍然面临两个问题。首先，无论生成策略是自回归还是非自回归，这些生成器都因缺乏局部和全局两种视角而无法产生最优的生成结果。其次，训练过程中生成器与评估器之间的目标不一致问题使引导信号变得复杂，导致性能次优。为解决这些问题，我们提出了下一尺度生成重排序，这是一种基于树的生成……

    arXiv:2604.05314v2 Announce Type: replace  Abstract: In modern multi-stage recommendation systems, reranking plays a critical role by modeling contextual information. Due to inherent challenges such as the combinatorial space complexity, an increasing number of methods adopt the generative paradigm: the generator produces the optimal list during inference, while an evaluator guides the generator's optimization during the training phase. However, these methods still face two problems. Firstly, these generators fail to produce optimal generation results due to the lack of both local and global perspectives, regardless of whether the generation strategy is autoregressive or non-autoregressive. Secondly, the goal inconsistency problem between the generator and the evaluator during training complicates the guidance signal and leading to suboptimal performance. To address these issues, we propose the \textbf{N}ext-\textbf{S}cale \textbf{G}eneration \textbf{R}eranking (NSGR), a tree-based gen
    
[^34]: ARAG：面向个性化推荐的智能体检索增强生成

    ARAG: Agentic Retrieval Augmented Generation for Personalized Recommendation

    [https://arxiv.org/abs/2506.21931](https://arxiv.org/abs/2506.21931)

    ARAG提出一个由用户理解、自然语言推理验证、上下文摘要和物品排序四个LLM智能体协作的智能体检索增强生成框架，能动态捕捉用户偏好，在Amazon数据集上NDCG@5最高提升29.2%。

    

    检索增强生成（RAG）可以通过向大语言模型（LLM）提示词中添加外部上下文来改进推荐效果，但现有方法依赖静态检索启发式规则，难以捕捉细微且不断演变的用户偏好。我们提出了ARAG，一个面向个性化推荐的智能体检索增强生成框架。在RAG流程中，四个LLM智能体协同工作：用户理解智能体总结长期偏好与会话偏好；自然语言推理（NLI）智能体验证检索到的物品文档是否符合推断出的用户意图；上下文摘要智能体压缩已被接受的证据；物品排序智能体根据上下文匹配度对候选物品进行排序。在三个Amazon数据集上使用GPT-3.5和Llama-3.1-8B进行的实验表明，ARAG显著优于基础RAG和基于时效性的基线方法，NDCG@5最高提升29.2%，Hit@5最高提升21.8%；消融实验量化了各智能体的贡献。我们将ARAG的设计部署在了（原文摘要在此处被截断）

    arXiv:2506.21931v3 Announce Type: replace-cross  Abstract: Retrieval-Augmented Generation (RAG) can improve recommendation by adding external context to large language model (LLM) prompts, but existing approaches rely on static retrieval heuristics that miss nuanced, evolving user preferences. We introduce ARAG, an Agentic Retrieval-Augmented Generation framework for personalized recommendation. Within the RAG pipeline, four LLM agents collaborate: a User Understanding Agent summarizes long-term and session preferences, a Natural Language Inference (NLI) Agent checks retrieved item documents against the inferred intent, a Context Summary Agent condenses the accepted evidence, and an Item Ranker Agent ranks candidates by contextual fit. On three Amazon datasets with GPT-3.5 and Llama-3.1-8B, ARAG significantly outperforms vanilla RAG and recency-based baselines by up to 29.2\% in NDCG@5 and 21.8\% in Hit@5; an ablation quantifies the agents' contributions. We deployed ARAG's design in t
    
[^35]: CORTEX：面向AI驱动的安全运营中心的角色与情境感知解释

    CORTEX: Role and Context Aware Explanations for AI-Driven Security Operations Centers

    [https://arxiv.org/abs/2503.02065](https://arxiv.org/abs/2503.02065)

    通过对248名受访者的全球调查和对四大洲SOC分析师的24次访谈，该研究发现分析师更需要与角色匹配、贴合实际情境的解释，并据此提出了CORTEX框架，为安全运营中心提供层级自适应、情境感知且认知负担轻的AI解释。

    

    可解释人工智能（XAI）在增强AI辅助威胁检测的透明度方面具有巨大潜力，但其在安全运营中心（SOC）等高风险环境中的实用性仍缺乏深入研究。在这些快节奏的工作场景中，分析师必须在有限的认知带宽和较高的决策压力下快速评估安全警报。为了更好地理解解释如何支持真实的SOC工作流程，我们开展了一项为期三个月的混合方法研究，包括（1）一项全球调查（样本量N=248）和（2）对来自四大洲的Tier-1至Tier-3级分析师进行的24次半结构化访谈。研究结果表明，分析师优先关注基于具体情境、与自身角色相匹配的解释，他们更看重解释的运营相关性和调查清晰度，而非详细的模型内部机制或置信度分数。基于这些见解，我们提出了CORTEX——一个提供层级自适应、情境感知且认知负担轻的解释框架。

    arXiv:2503.02065v3 Announce Type: replace-cross  Abstract: Explainable AI (XAI) holds significant promise for enhancing transparency in AI-assisted threat detection, yet its utility in high-stakes environments like Security Operations Centers (SOCs) remains underexplored. In these fast-paced settings, analysts must rapidly assess alerts with limited cognitive bandwidth and high decision pressure. To better understand how explanations can support real-world SOC workflows, we conducted a three-month mixed-methods study including (1) a global survey (N=248) and (2) 24 semi-structured interviews with Tier-1 to Tier-3 analysts across four continents. Our findings reveal that analysts prioritize contextually grounded, role-aligned explanations, favoring operational relevance and investigative clarity over detailed model internals or confidence scores. Based on these insights, we present CORTEX- framework for tier-adaptive, context-aware, and cognitively lightweight explanations. Our work ref
    

