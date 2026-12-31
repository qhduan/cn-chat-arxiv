# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Optimizing Differentially Private Inference for Heterogeneous Data Partitions](https://arxiv.org/abs/2612.49124) | 该论文在多个中心具有不同样本量与隐私预算的异构差分隐私设置下，推导出最优的高斯均值检验方案：最优做法是在由 Huber 稳健位置方程确定、随 n_i ε_i² 严格递增的各中心特定阈值处截断观测值，并对各中心隐私化后的统计量等权重加权求和，从而最大化局部渐近检验功效。 |
| [^2] | [Learning with empirical measures: practical transformers with universality guarantees](https://arxiv.org/abs/2612.49054) | 提出分位数Transformer，利用次序统计量将经验测度编码为有限维令牌，在显著降低计算成本的同时，首次为经验测度学习建立了普适逼近理论保证。 |
| [^3] | [AGAM: Alignment-Gated Momentum For Deep Learning Optimization](https://arxiv.org/abs/2612.49043) | 提出了一种即插即用的对齐门控机制AGAM，当历史动量与当前梯度不对齐时自适应地衰减动量贡献，可无缝应用于SGDM、AdamW和Lion等优化器，且几乎没有计算开销、无需额外超参数。 |
| [^4] | [Recalibrated Routing for LLM Judges: Optimizing Classification Metrics On A Budget](https://arxiv.org/abs/2612.49041) | 本文提出ReCal-Route框架，通过将路由问题表述为混合整数线性规划并引入事后重校准机制，直接优化大模型评判路由中用户指定的分类指标，同时提供理论遗憾界保证。 |
| [^5] | [Anisotropic Gaussian Follow-the-Perturbed-Leader for Structured Online Learning](https://arxiv.org/abs/2612.49037) | 提出了任意协方差高斯 FTPL 的遗憾界（基于协方差与动作集、奖励集兼容性的新度量），证明各向异性 FTPL 在最大匹配等结构化在线学习问题中达到极小极大遗憾率，而独立同分布扰动 FTPL 的最坏情况遗憾严格更差。 |
| [^6] | [Three Bits Are Enough: Training-Free Transform Coding of the Key-Value Cache](https://arxiv.org/abs/2612.49014) | FaP 是一种无需训练的 KV 缓存变换编码方法，通过为不同类型的 token 学习多个主成分基、在 RoPE 兼容坐标下编码键，并利用拉格朗日规则为每个系数自适应分配 0 至 8 比特，从而大幅压缩长上下文推理中 KV 缓存的内存占用。 |
| [^7] | [Best-Of-Both-Worlds Causal Bandits With Mediator Feedback](https://arxiv.org/abs/2612.48989) | 该论文提出Causal Tsallis-INF算法，在带有中介变量反馈的因果老虎机设置下，同时对对抗性和随机性环境实现了两全其美的后悔保证。 |
| [^8] | [Gaussian Process Covariances for the Prediction Error of Boosted Trees](https://arxiv.org/abs/2612.48777) | 该论文将提升树模型的预测误差建模为高斯过程，证明了提升过程恰好等价于高斯过程的后验均值，从而可以为 CatBoost 等已拟合模型附加显式的先验和后验协方差，实现预测不确定性的量化。 |
| [^9] | [Pretraining Supplies the Target in Dimension Reduction](https://arxiv.org/abs/2612.48748) | 该论文提出以观测值分布间距离定义的“潜在位置”作为降维的新估计目标，并设计了在已知位置模拟数据上预训练的神经网络PLACE来估计它，无需调参即可稳定地返回坐标。 |
| [^10] | [When Labels Are Scarce: Synthetic Supervision for Financial Text Analysis](https://arxiv.org/abs/2612.48738) | 本文提出一种利用生成式语言模型构建合成标注数据的“生成-标注-共识”流程，证明在人工标注稀缺的情况下，合成监督方法能够有效构建金融文本度量指标，其性能与人工监督基准相当甚至更优。 |
| [^11] | [When Does Learning to Edit Agent Skills Pay Off? A Finite-Budget Theory of Recursive Self-Improvement](https://arxiv.org/abs/2612.48676) | 该论文建立了有限预算下智能体技能递归自我改进的数学理论，给出了学习型技能编辑器严格优于冻结编辑器的充分必要条件，并揭示了历史比较的信息量、反馈上下文的复现与后续决策价值之间的相互作用。 |
| [^12] | [Estimating Majority-Vote Accuracy and Other Threshold Metrics from Few Answers: Minimax Rates](https://arxiv.org/abs/2612.48663) | 本文确立了从 $Q$ 个问题、每题 $n$ 个答案中估计多数投票准确率等阈值指标的极小极大最优误差速率，证明汇聚问题可将最坏情况分辨率从 $n^{-1/2}$ 提升至 $(n\log(eQ))^{-1/2}$ 但不超过 $1/n$，并在阈值附近的边际条件下给出完整误差刻画，填补了 Zhang 和 Amini 遗留的理论空白。 |
| [^13] | [Risk-Averse Counterfactual Decision-Making under Bandit Feedback](https://arxiv.org/abs/2612.48563) | 本文将预测集在基于事实损失的风险规避决策中的最优性结果推广到仅有老虎机反馈的反事实损失情形，通过分布鲁棒框架下合并边际e值或p值构建潜在结果空间上的预测集来刻画神谕解，并提出了具有有限样本风险保证的先优化后校准程序。 |
| [^14] | [Minimax Universal Encoder Libraries](https://arxiv.org/abs/2612.48516) | 本文提出极小极大通用编码器库方法，通过共享成本对任务分组并用线性规划求解编码器以最小化跨任务最坏情况超额对数损失，使新任务能高概率复用编码器或通过重新加权被服务，微调需求概率仅为o(1/n)。 |
| [^15] | [Conformal Inference on Success Counts: From Tests to Design](https://arxiv.org/abs/2612.48501) | 该论文提出两种共形推断程序（A-Hit 与 B-Hit），可在观察到候选结果之前规划筛选实验——A-Hit 确定达到目标命中数所需的最短序列长度，B-Hit 确定固定批量中可被确信的最大命中数，且在可交换性条件下控制高估命中数的概率。 |
| [^16] | [KL convergence of SGLD algorithm under a fourth-moment stochastic-gradient noise assumption](https://arxiv.org/abs/2612.48437) | 本文在四阶矩随机梯度噪声假设下给出了SGLD算法与朗之万SDE之间KL散度的长期收敛界，并为采样提供了与全梯度情形最优速率相匹配的非渐近收敛保证，进而应用于凸与非凸情形下SGLD作为优化器的性能保证。 |
| [^17] | [Adaptive Random Forests from Online Learning and Testing by Betting](https://arxiv.org/abs/2612.48424) | 该论文从在线学习视角重构自适应随机森林，以具有动态遗憾保证的加权算法进行树聚合，并以多尺度寿命调度结合投注式任意时间有效检验管理树池更新，为非平稳数据流上的集成学习提供了理论保证。 |
| [^18] | [Principled generative data assimilation through interacting particle sampling](https://arxiv.org/abs/2612.48399) | 该论文提出了生成式相互作用粒子采样器GenIPS，通过结合基于去噪不确定性的卡尔曼更新与共享集合协方差引导的朗之万采样，实现了对完整贝叶斯后验分布的原则性采样，克服了现有生成式数据同化方法仅能捕获后验均值的局限。 |
| [^19] | [Refit or Average? Joint and Separate Ridge Fits on the Same Randomly Grown Trees](https://arxiv.org/abs/2612.48316) | 该论文证明了在相同的随机生成树上，经过仿射校正的平均单独岭回归拟合在信号包含线性效应与交互作用时，其均方误差达到 n^(-a*) 阶（指数 a* 随维度从 0.551 降至 0.172），且该结论对任意正惩罚、凸权重和树的数量均成立。 |
| [^20] | [Adversarially Robust Failure Monitoring for Vision--Language--Action Policies](https://arxiv.org/abs/2612.48217) | 该论文提出了以ARMOR为代表的两种互补监控方案，通过基于认证上界校准报警阈值，使VLA策略的运行时故障检测在推理时对抗攻击下依然可靠，并降低了对大量成功校准回合的依赖。 |
| [^21] | [Certifying the Optimality of a Stopping Policy](https://arxiv.org/abs/2612.47818) | 本文刻画了停止策略最优成本的最佳无分布下界并给出逼近该下界的认证方法，证明当有限摘要保留相关预测时，以安全裕度认证给定策略比学习近似最优策略所需的样本量更少。 |
| [^22] | [Identifiable Learning from Positive and Unlabeled Data via a Block Additive Density Ratio Model](https://arxiv.org/abs/2612.47769) | 本文提出一种块可加密度比模型，在允许块内非线性交互的同时保证混合比例与密度比函数的可辨识性，证明了该假设是辨识所需的最弱条件，并结合经验似然与块结构ReLU神经网络进行估计。 |
| [^23] | [Causal Discovery from Batched Marginal Tables: Information loss, sharp thresholds and finite-sample recovery](https://arxiv.org/abs/2612.47709) | 该论文研究了以丢失行标识符的分批边缘表形式发布的数据，建立了Bhattacharyya距离与加权平方边缘差之和的一致比较，由此导出极小极大速率与因果图马尔可夫等价类恢复的尖锐阈值，并给出基于图得分间隙的有限样本保证以及流式估计与惩罚搜索算法。 |
| [^24] | [When Does Lower Variance Mean Fewer Ranking Reversals in Grouped Cross-Validation?](https://arxiv.org/abs/2612.47677) | 论文量化了分组交叉验证中方差最小化调度引发分类器排名逆转的概率，证明其超额逆转概率受 $O(1/h)$ 约束，且当轮数至少线性增长时可随 $h$ 指数衰减，说明更低方差并不必然带来更少的排名逆转。 |
| [^25] | [ZK-PAC Auditing: Learning-Theoretic Guarantees for Zero-Knowledge Model Evaluation](https://arxiv.org/abs/2612.47658) | 本文提出零知识PAC审计框架，引入“选择-迁移风险”这一核心量，并证明该风险项对于仅建立经验关系的零知识证明而言，是保证总体有效性（即从密码学有效性推广到真实分布有效性）的必要且充分条件。 |
| [^26] | [One Slot for Delayed Expert Feedback: Calibrating Requests with Duration Signals](https://arxiv.org/abs/2612.47656) | 该论文证明了在延迟专家反馈的在线预测中，已知的未过期延迟轮数这一信号是在请求决策之前还是之后提供，会将极小极大遗憾从 Θ(√T) 改变为 Θ(√(T(1+s)))，并提出了一种无需预知 S 和 T 即可对所有延迟轮次集合 S 达到 O(|S|+√((T+D_S̄)ln K)) 遗憾界的策略。 |
| [^27] | [Learning Constrained Transport Maps for Generative Models](https://arxiv.org/abs/2612.47619) | 提出了一种传输映射优化框架，无需重新训练模型，即可校正预训练生成模型的样本，使其满足训练时未出现的新约束（如机器人工作空间中的新障碍物），同时避免投影方法导致的质量坍缩问题。 |
| [^28] | [Bayesian Optimization for Full Scaling Analysis of Foundation Models](https://arxiv.org/abs/2612.47552) | 本文提出ScAn-BO——一种用于基础模型全尺度分析的贝叶斯优化算法，通过尺度参数与超参数的联合概率模型、损失随计算量变化的先验以及面向目标尺度最优解的信息量采集函数，实现了从小规模训练运行向目标规模完整超参数配置的可靠外推。 |
| [^29] | [Hardness Is Not Enough: What Contrastive Error Audits Identify](https://arxiv.org/abs/2612.47423) | 本文证明仅凭扰动的“难度”无法保证对比式错误审计对真实错误的排序质量，而扰动分布与真实错误分布之间的“逼真度”（如全变差距离）才是决定审计效果的关键因素。 |
| [^30] | [What Layer Imbalances Guarantee in Deep Linear Networks](https://arxiv.org/abs/2612.47420) | 本文证明了深度线性网络中层不均衡给出的训练速度下界对任意深度均最优这一猜想，并在下界为零时刻画了网络必须响应的最小方向数及增益乘积的精确下界。 |
| [^31] | [Limit laws for Beta-Bernoulli Multi-armed Bandits with Thompson Sampling](https://arxiv.org/abs/2612.47415) | 本文证明了在具有独立Beta先验的多臂Bernoulli赌博机中，汤普森采样的规范化条件错误概率依分布收敛当且仅当次优臂的对数跳跃分布为非格点分布，且不同次优臂在极限分布中的贡献相互独立。 |
| [^32] | [Weighted Entropic Optimal Transport: iterative learning algorithm for data quality scoring](https://arxiv.org/abs/2612.47394) | 本文提出加权熵最优传输（WEOT）方法，利用相对光滑镜像下降算法在概率单纯形上学习样本权重以解决源/目标分布不匹配问题，实现了无需投影的全局线性收敛，并证明了与维度无关的 $\mathcal{O}(n^{-1/2})$ 有限样本超额风险界，可有效应用于数据质量评分。 |
| [^33] | [Sketched Influence Is Damped Influence Plus Sketch Noise: What Averaging Projections Can and Cannot Fix](https://arxiv.org/abs/2612.47336) | 该论文将随机投影对训练数据归因中影响分数的影响分解为阻尼偏移与草图噪声，发现投影本身贡献了大部分有效阻尼，因此对同一模型平均多次投影只能消除草图噪声，却无法恢复投影造成的阻尼损失。 |
| [^34] | [Tabular Foundation Models for Regression: A Statistical Analysis of Comparative Prediction Risk](https://arxiv.org/abs/2612.46775) | 本文从统计理论角度建立了比较预训练表格基础模型（如先验数据拟合网络）与传统回归估计器预测风险的统一框架，通过分解近似误差、估计误差、实现误差和先验失配误差，刻画了预训练预测器在高斯线性、高斯过程及平滑非参数回归中何时优于传统估计器。 |
| [^35] | [Evaluation of post hoc explanations: fusing fidelity, explainability and robustness](https://arxiv.org/abs/2612.46405) | 该论文提出了一种融合忠实性、可解释性与鲁棒性三项标准的事后解释多准则评估框架，借助排名曲线下面积指标和马科维茨式的均值-方差有效前沿来系统比较各解释方法在不同权重下的优劣，并应用于欧盟AI法案高风险场景下的信用评分任务。 |
| [^36] | [Sup-norm convergence rates of nonparametric least squares estimators via local perturbations](https://arxiv.org/abs/2612.09358) | 本文通过局部扰动分析提出了一个统一的收敛理论，为缺乏封闭形式解的非参数最小二乘估计量（如神经网络类）建立了上确界范数收敛速率，回应了协变量偏移和对抗攻击下鲁棒性分析的需求。 |
| [^37] | [Structural Approximations for Multivariate Locally Stationary Time Series with Applications to Seizure Detection in Multichannel EEG](https://arxiv.org/abs/2612.02763) | 本文证明了一般的多元局部平稳过程可由系数平滑变化的时变VAR模型逼近，并据此构造判别性分类特征，用于解决标签稀缺、类别不均衡条件下的多通道脑电癫痫检测问题。 |
| [^38] | [Spectral Regularization Beyond Ridge Regression](https://arxiv.org/abs/2611.30440) | 本文提出包含岭回归与迭代Tikhonov正则化的双参数谱正则化族“包容岭回归”，精确刻画其有限样本风险，证明神谕调优的岭回归在该族中通常次优，并给出高阶估计量与指数极限滤波器严格优于岭回归的明确条件。 |
| [^39] | [Common-DAG Support from Targeted Covariance Changes under Confounding](https://arxiv.org/abs/2611.15052) | 该论文在具有相关干扰（混杂）的线性无环网络中刻画了通过定向方差干预将必要因果连接与间接路径区分开来的条件，证明对入射效应设置有限上界即可使所有必要连接可识别，并提出了基于协方差子式的有限样本高斯检验方法。 |
| [^40] | [Hidden Tails: Certifying Tail-Risk Claims under Selective Labels](https://arxiv.org/abs/2611.12713) | 该论文提出了一种在“选择性标签”（即只能观察到被接受者的结果）情形下，通过设定被拒绝者与相似已接受者之间的结果差异范围来认证预测模型尾部风险上界的方法，并证明了看似最安全的模型可能实际上最不安全。 |
| [^41] | [Fisher-Glass Learning: Classification Bounds and Subpopulation Audits](https://arxiv.org/abs/2611.12702) | 该论文提出Fisher-Glass学习框架，通过从任务Fisher信息中剔除背景可解释的成分来量化数据对物体本身的真实信息量，并给出对几乎所有子群体成立、且加入少量“物体与背景分离”样本后可覆盖全部子群体的分类界，从而实现对分类器各子群体学习质量的有效审计。 |
| [^42] | [LinMix: Data Mixing as Linear Domain Attribution](https://arxiv.org/abs/2610.37390) | LinMix将数据混合建模为线性域归因问题，通过对带顶点约束的单纯形进行无超参数的顶点采样使各领域效应去相关，从而用可解释的线性模型系数直接读出每个领域对模型性能的贡献。 |
| [^43] | [Denoising Implicit Variational Inference](https://arxiv.org/abs/2610.24509) | 提出去噪隐式变分推断（DIVI），通过去噪分数匹配直接学习半隐式分布的边际分数，以分数网络评估取代内部反向条件采样，从而更高效稳定地优化ELBO。 |
| [^44] | [Finite-Sample Bounds for Estimating Normalizing Constants by Classification](https://arxiv.org/abs/2610.17403) | 本文针对通过逻辑回归分类估计归一化常数 log Z 的方法，给出了由重叠计数 NH 决定的有限样本高概率误差界和无矩条件保证，并刻画了其渐近正态性。 |
| [^45] | [Beyond Empirical Support: Structured Outlier Generation via Sinkhorn Optimal Transport](https://arxiv.org/abs/2609.31470) | 该论文提出SBOG框架，将Sinkhorn最优传输几何与分布鲁棒边界建模相结合，在潜空间中结构化地生成弱支撑边界区域的离群点，从而更有效地评估和提升机器学习系统应对分布偏移的鲁棒性。 |
| [^46] | [Adaptive Random Matrices in Gaussian Bandits: Spectral Universality and Selection-Induced Outliers](https://arxiv.org/abs/2609.30321) | 该论文证明当臂数量的对数相对维度次线性时，高斯老虎机中任意自适应选择规则都不改变观测矩阵经验谱收敛于Marchenko-Pastur定律的极限行为，从而使贝叶斯后验不确定度和信息获取具有与策略无关的一阶极限，并在线性得分选择下给出精确的条件臂分布与Wishart型Gram矩阵刻画。 |
| [^47] | [Exact Bayes Regret and Asymptotic Optimality in High-Dimensional Gaussian Bandits](https://arxiv.org/abs/2609.28718) | 本文研究时间范围与维度成比例的高维高斯贝叶斯线性老虎机，证明了归一化后验不确定性在所有因果策略上具有一致显式极限，由此推导出汤普森采样等策略的精确后悔曲线，并证明后验均值贪婪选择达到极限最优贝叶斯后悔，而汤普森采样的后悔严格更大。 |
| [^48] | [Conformalized Rate-Adaptive Sensing](https://arxiv.org/abs/2607.26887) | 该论文提出共形化速率自适应感知（CoRAS）方法，通过图像重建路径预测并共形校准目标停止时间，为每张图像自适应确定满足重建精度所需的采样或压缩速率，并提供了具有覆盖保证与采样率上界的理论保证。 |
| [^49] | [Inventory-Based Execution and Reinforcement Learning in Automated Market Makers](https://arxiv.org/abs/2607.10960) | 该论文提出了一种对未完成库存平方收费的单参数执行规则，在带动态费用的自动做市商大额订单执行中，相较线性收费在17种市场设置下平均降低7至20个基点的实现缺口，并在尾部风险（CVaR95）上于全部51种组合中优于等额分片策略。 |
| [^50] | [Bridging data-driven priors via the score function for posterior sampling -- Comparative review and experimental study](https://arxiv.org/abs/2606.14800) | 本文通过分数函数将贝叶斯逆问题中多种数据驱动先验（去噪正则化、归一化流先验、分数生成模型和凸脊正则化器）统一到同一框架下，使它们能够集成到同一后验采样算法中，并在图像修复、超分辨率及地质图像恢复任务中验证了其有效性。 |
| [^51] | [Online Pandora's Box for Contextual LLM Cascading](https://arxiv.org/abs/2606.07392) | 该论文提出了一种在线上下文潘多拉魔盒模型，用于LLM级联中的自适应查询和选择，通过直接建模预留索引而非完整分布，以应对输出介导的反馈结构。 |
| [^52] | [Correcting Split Selection in Online Decision Trees via Anytime-Valid Inference](https://arxiv.org/abs/2605.31239) | 本文提出基于任意时点有效推断的方法来修正在线决策树的分裂选择，解决了传统霍夫丁树因使用数据依赖停止规则而导致固定样本统计保证失效、错误分裂概率可能趋近于1的问题，实现了在任意数据流（包括非平稳场景）下对错误分裂概率的有效控制。 |
| [^53] | [TopoNTK: A Neural Tangent Kernel Theory of Higher-Order Learning](https://arxiv.org/abs/2605.01110) | 该论文提出了首个面向单纯形神经网络边信号的神经正切核理论TopoNTK，精确刻画了高阶交互如何影响训练稳定性与预测误差，并据此推导出一种直接优化可约简预测误差的新型损失函数。 |
| [^54] | [When Are Compositional Problems Learnable from Verifiable Rewards?](https://arxiv.org/abs/2602.07992) | 论文提出“任务优势比率”这一任务与模型的联合属性，证明它决定了自回归模型能否仅凭可验证的结果奖励（RLVR）高效学习组合性任务——优势存在时学习高效，缺失时则可能收敛到次优组合。 |
| [^55] | [Efficient Swap Multicalibration of Elicitable Properties](https://arxiv.org/abs/2511.04907) | 本文将多重校准推广到交换多重校准，针对可引出性质在在线设置下提出了高效的算法，改进了先前低效算法所达到的 √T ℓ2-多重校准误差。 |
| [^56] | [Covariate-Adjusted ROC Analysis Using Neural Networks for Biomarker Evaluation](https://arxiv.org/abs/2510.14494) | 本文提出了一种基于神经网络的协变量调整ROC分析灵活框架，能够捕捉生物标志物与协变量之间复杂的非线性关联，实现生物标志物判别能力的个体化评估。 |
| [^57] | [Lightweight Problem-Informed Customization of Deep Operator Networks](https://arxiv.org/abs/2509.01679) | 本文提出一种轻量级的问题信息驱动定制方法，通过对DeepONet分支-主干网络的信息输入位置进行小幅针对性修改，在保留原始架构简洁性的同时提升偏微分方程算子学习的性能。 |
| [^58] | [Constrained Sliced Wasserstein Embedding](https://arxiv.org/abs/2506.02203) | 本文提出一种约束学习方法来优化切片 Wasserstein 距离的切片方向，通过对逐切片传输代价施加约束并采用基于梯度的原始-对偶训练，获得更具信息量的切片方向，从而减少所需切片数量并降低计算复杂度。 |
| [^59] | [Standardization of Weighted Ranking Correlation Coefficients](https://arxiv.org/abs/2504.08428) | 本文提出了一个加权排序相关系数的通用标准化框架，利用蒙特卡洛采样和多项式回归估计分布参数，解决了加权方案破坏对称性导致独立期望值非零的问题，使零重新成为有效的参考基准。 |
| [^60] | [Bayesian Detection of Mesoscale Structures in Pathway Data on Graphs](https://arxiv.org/abs/2301.11120) | 该论文提出了BHOG（贝叶斯高阶群组）方法，通过联合选择节点分组划分并对群组间高阶动态建模，能够在图的路径数据中检测传统一阶基线方法无法恢复的动态中尺度结构。 |
| [^61] | [A new approach to generalisation error of machine learning algorithms: Estimates and convergence.](http://arxiv.org/abs/2306.13784) | 本文提出了一种新的机器学习算法泛化误差的估计方法和收敛性分析，可以在不需要神经网络的任何假设下对误差进行估计，并只要求神经网络具有适当的逼近能力就可以将近似转化为目标函数f。 |

# 详细

[^1]: 面向异构数据划分的差分隐私推断优化

    Optimizing Differentially Private Inference for Heterogeneous Data Partitions

    [https://arxiv.org/abs/2612.49124](https://arxiv.org/abs/2612.49124)

    该论文在多个中心具有不同样本量与隐私预算的异构差分隐私设置下，推导出最优的高斯均值检验方案：最优做法是在由 Huber 稳健位置方程确定、随 n_i ε_i² 严格递增的各中心特定阈值处截断观测值，并对各中心隐私化后的统计量等权重加权求和，从而最大化局部渐近检验功效。

    

    我们研究了在无法汇聚数据的 m 个中心之间划分的 N 个观测值上的假设检验与均值估计问题。中心 i 在 ε_i-差分隐私约束下对其 n_i 个观测值的统计量进行隐私化处理。针对高斯均值检验，每个中心对个体观测值的有界变换求和，并加入根据变换范围校准的拉普拉斯噪声。当独立中心数量增长且各 对保持固定比例时，我们在加权和检验中针对变换方式与权重最大化局部渐近检验功效。最优方案是在各中心特定的阈值处对观测值进行截断，并对隐私化后的统计量赋予相等权重。每个阈值满足 Huber 稳健位置方程，并随 n_i ε_i² 严格递增。对于固定的截断阈值和两个指定的高斯均值，基于完整发布向量构造的似然比检验可最大化有限……（原文摘要在此处截断）

    arXiv:2612.49124v1 Announce Type: cross  Abstract: We study hypothesis testing and mean estimation from $N$ observations partitioned across $m$ centers that cannot pool records. Center $i$ privatizes a statistic of its $n_i$ observations under $\varepsilon_i$-differential privacy. For Gaussian mean testing, each center sums bounded transformations of individual observations and adds Laplace noise calibrated to the transformation's range. As the number of independent centers grows with fixed proportions of each $(n_i,\varepsilon_i)$ pair, we maximize local asymptotic power over the transformations and the weights in a weighted-sum test. The optimum clips observations at center-specific thresholds and weights the privatized statistics equally. Each threshold solves Huber's robust-location equation and increases strictly with $n_i\varepsilon_i^2$. For fixed clipping thresholds and two specified Gaussian means, the likelihood-ratio test based on the full vector of releases maximizes finite
    
[^2]: 基于经验测度的学习：具有普适性保证的实用Transformer

    Learning with empirical measures: practical transformers with universality guarantees

    [https://arxiv.org/abs/2612.49054](https://arxiv.org/abs/2612.49054)

    提出分位数Transformer，利用次序统计量将经验测度编码为有限维令牌，在显著降低计算成本的同时，首次为经验测度学习建立了普适逼近理论保证。

    

    我们提出了分位数Transformer（Quantile Transformer），这是一种基于Transformer架构、用于处理经验测度学习任务的方法。该架构缓解了现有Transformer层在处理此类任务时的计算负担——现有方法要么需要所有粒子间的全对全交互，要么依赖代价高昂的最优传输子程序。对于定义在 $\mathbb R$ 上的测度，我们将每个经验测度编码为由次序统计量导出的有限维令牌（token），并对紧致分布类上的连续映射建立了普适逼近保证。对于定义在 $\mathbb R^d$ 上的测度，我们利用有限个一维投影，将上述构造方法和普适性结果推广到了椭圆分布的紧致类上。初步的合成实验在学习性能和计算效率两方面验证了该方法的有效性。

    arXiv:2612.49054v1 Announce Type: new  Abstract: We propose the Quantile Transformer, a transformer-based architecture for learning with empirical measures. This architecture alleviates the computational burden of existing transformer layers for this task, which either require all-to-all particle interactions or rely on expensive optimal transport subprocedures. For measures on $\mathbb R$, we encode each empirical measure as a finite-dimensional token derived from order statistics and establish universal approximation guarantees for continuous maps on compact classes. For measures on $\mathbb R^d$, we extend both the construction and the universality result to compact classes of elliptical distributions using finitely many one-dimensional projections. Preliminary synthetic experiments validate our approach in terms of both learning performance and computational efficiency.
    
[^3]: AGAM：面向深度学习优化的对齐门控动量方法

    AGAM: Alignment-Gated Momentum For Deep Learning Optimization

    [https://arxiv.org/abs/2612.49043](https://arxiv.org/abs/2612.49043)

    提出了一种即插即用的对齐门控机制AGAM，当历史动量与当前梯度不对齐时自适应地衰减动量贡献，可无缝应用于SGDM、AdamW和Lion等优化器，且几乎没有计算开销、无需额外超参数。

    

    arXiv:2612.49043v1 公告类型：新论文。摘要：基于动量的优化器是现代深度学习训练的基石，它们依靠累积的历史梯度来提供可靠的下降方向。然而在实践中，局部损失几何结构的变化和迷你批次的噪声常常违背这一假设，导致优化器提出的更新方向与当前梯度不对齐。我们提出AGAM，这是一种保持状态的即插即用门控机制，适用于基于动量的优化器，仅需两行代码修改即可实现，计算开销极小且无需额外超参数。AGAM通过逐张量、对齐自适应的门控系数，瞬时衰减历史动量的贡献。我们将AGAM与SGDM、AdamW和Lion相结合进行实例化，刻画了它们与拟双曲优化的精确关系，并为AGAM-SGD建立了紧致的下降保证。在ResNet图像分类、MAE ViT预训练以及大语言模型微调等任务的实证评估中……

    arXiv:2612.49043v1 Announce Type: new  Abstract: Momentum-based optimizers underpin modern deep learning training, relying on accumulated past gradients to provide a reliable descent direction. In practice, however, changing local loss geometry and mini-batch noise routinely violate this assumption, causing an optimizer's proposed update direction to become misaligned with the current gradient. We introduce AGAM, a state-preserving, drop-in gating mechanism for momentum-based optimizers, implemented as a two-line modification with minimal computational overhead and no additional hyperparameters. AGAM transiently attenuates the contribution of historical momentum via a tensor-wise, alignment-adaptive gating coefficient. We instantiate AGAM with SGDM, AdamW, and Lion, characterize their exact relationship to quasihyperbolic optimization, and establish a sharp descent certificate for AGAM-SGD. Empirical evaluations across ResNet image classification, MAE ViT pre-training, and LLM fine tun
    
[^4]: 面向大模型评判者的重校准路由：在预算约束下优化分类指标

    Recalibrated Routing for LLM Judges: Optimizing Classification Metrics On A Budget

    [https://arxiv.org/abs/2612.49041](https://arxiv.org/abs/2612.49041)

    本文提出ReCal-Route框架，通过将路由问题表述为混合整数线性规划并引入事后重校准机制，直接优化大模型评判路由中用户指定的分类指标，同时提供理论遗憾界保证。

    

    在大模型作为评判者的研究中，路由至关重要，因为它能以经济高效的方式结合具有不同比较优势的模型。在实践中，这类路由器的性能通常使用可解释的分类指标来衡量，例如精确率、召回率和F1分数；然而，现有方法通常优化的是平均代理质量形式的目标函数，而这些目标未必与实际部署时使用的分类指标保持一致。在本文中，我们提出了ReCal-Route，这是一个预算感知框架，能够直接优化用户指定的分类指标。特别地，我们采用准线性表示方法，将路由问题表述为带有讨厌参数的混合整数线性规划。此外，我们引入了一种事后重校准机制，利用返回的预测结果进一步改进决策，而无需额外的模型调用。在理论保证方面，我们推导出了关于概率和截断估计误差的遗憾界。我们将该方法应用于……

    arXiv:2612.49041v1 Announce Type: new  Abstract: Routing is important in LLM-as-a-judge research because it combines models with different comparative strengths in a cost-effective manner. In practice, performance of such routers is often measured using interpretable classification metrics such as precision, recall, and F1 score; however, existing methods typically optimize objectives in the form of average proxy quality that need not align with these deployment metrics. In this paper, we develop ReCal-Route, a budget-aware framework that directly optimizes the user-specified classification metric. In particular, we use a quasi-linear representation to formulate routing as a mixed-integer linear program with nuisance parameters. Furthermore, we introduce a post-call recalibration that uses the returned prediction to further improve decisions without additional model calls. For theoretical guarantees, we derive regret bounds in terms of probability and cutoff estimation error. We apply 
    
[^5]: 面向结构化在线学习的各向异性高斯扰动领导者跟随算法

    Anisotropic Gaussian Follow-the-Perturbed-Leader for Structured Online Learning

    [https://arxiv.org/abs/2612.49037](https://arxiv.org/abs/2612.49037)

    提出了任意协方差高斯 FTPL 的遗憾界（基于协方差与动作集、奖励集兼容性的新度量），证明各向异性 FTPL 在最大匹配等结构化在线学习问题中达到极小极大遗憾率，而独立同分布扰动 FTPL 的最坏情况遗憾严格更差。

    

    在动作集合为 $\mathbb{R}^d$ 中的有限集且奖励为线性的在线学习中，扰动领导者跟随算法（FTPL）具有预言机高效性，每轮只需一次线性优化，但其遗憾界目前主要在扰动各坐标相互独立的情形下才被充分理解。我们针对具有任意协方差的高斯 FTPL 给出了一个遗憾上界，该界通过一种新颖的度量来刻画协方差与动作集及奖励集之间的相互兼容性。利用该界，我们证明：对于在 $2m+1$ 个顶点的完全图上求最大匹配、且奖励主要由顶点取值决定的问题，各向异性 FTPL 能够达到极小极大遗憾率 $\Theta(\sqrt{T\log m})$，而任何采用预定方差序列的独立同分布高斯 FTPL 的最坏情况遗憾为 $\Omega(\sqrt{T m \sqrt{\log m}})$。对于独立同分布的高斯扰动，我们的界恢复了具有一般动作集的结构化在线学习中已知最优的 FTPL 速率。

    arXiv:2612.49037v1 Announce Type: new  Abstract: In online learning with a finite set of actions in $\mathbb{R}^d$ and linear rewards, follow-the-perturbed-leader (FTPL) is oracle-efficient, requiring a single linear optimisation per round, but its regret is well understood mainly when the perturbations are independent across coordinates. We present a regret bound for Gaussian FTPL with an arbitrary covariance, in terms of a novel measure of the mutual compatibility of the covariance and the action and reward sets. Using our bound, we show that for maximum matchings of the complete graph on $2m+1$ vertices with rewards determined predominantly by vertex values, anisotropic FTPL achieves the minimax regret rate $\Theta(\sqrt{T\log m})$, while IID Gaussian FTPL with any predetermined sequence of variances has worst-case regret $\Omega(\sqrt{T m \sqrt{ \log m}})$. For IID Gaussian perturbations, our bound recovers the best known FTPL rates for structured online learning with general actio
    
[^6]: 三个比特足矣：键值缓存的无训练变换编码

    Three Bits Are Enough: Training-Free Transform Coding of the Key-Value Cache

    [https://arxiv.org/abs/2612.49014](https://arxiv.org/abs/2612.49014)

    FaP 是一种无需训练的 KV 缓存变换编码方法，通过为不同类型的 token 学习多个主成分基、在 RoPE 兼容坐标下编码键，并利用拉格朗日规则为每个系数自适应分配 0 至 8 比特，从而大幅压缩长上下文推理中 KV 缓存的内存占用。

    

    键值（KV）缓存在长上下文推理中占据主要内存开销，并且越来越多地跨内存层级进行存储和共享。我们提出了 FaP，一种无需训练的 KV 缓存变换编码器。不同类型的 token（例如注意力汇聚点、分隔符和普通内容）具有不同的统计特性，因此没有任何单一的基能够适用于所有 token。因此，该编码器在每一层学习若干主成分基，并在其中为每个 token 选择表示误差最小的那个基来进行编码。键在与旋转位置编码（RoPE）兼容的坐标系中进行编码，并根据查询对每个方向的使用程度进行加权。FaP 随后为每个系数分配 0 到 8 比特之间的位宽，选择在比特预算内使实测失真最小的分配方案（拉格朗日规则），并将所有元数据的开销计入该预算。我们在相同的预填充、校准数据和比特核算条件下，将其与五种已发表的方法进行比较。该方法...

    arXiv:2612.49014v1 Announce Type: cross  Abstract: The key-value (KV) cache dominates the memory of long-context inference and is increasingly stored and shared across memory tiers. We present FaP, a training-free transform coder for the KV cache. Tokens of different kinds, such as attention sinks, delimiters and ordinary content, have different statistics, so no single basis suits them all. The coder therefore learns several principal-component bases per layer and codes each token in the one that represents it with the least error. Keys are coded in coordinates compatible with the rotary position embedding (RoPE) and weighted by how much the queries use each direction. FaP then gives each coefficient between 0 and 8 bits, choosing the split that minimises the measured distortion within the bit budget (a Lagrangian rule), and charges every piece of metadata to that budget. We compare it with five published methods under the same prefill, calibration data and bit accounting. The recipe 
    
[^7]: 具有中介变量反馈的两全其美因果老虎机

    Best-Of-Both-Worlds Causal Bandits With Mediator Feedback

    [https://arxiv.org/abs/2612.48989](https://arxiv.org/abs/2612.48989)

    该论文提出Causal Tsallis-INF算法，在带有中介变量反馈的因果老虎机设置下，同时对对抗性和随机性环境实现了两全其美的后悔保证。

    

    我们研究了一个由因果图 $A\to Z\to\ell\gets U$ 所描述的老虎机设置，其中 $A$ 是动作，$Z$ 是一个可观测的中介状态，它将动作 $A$ 与损失 $\ell$ 分隔开来，$U$ 是一个不可观测的变量。该设置在因果性文献中以“带动作后上下文的因果老虎机”之名被独立提出和研究，而在经典老虎机文献中则以“带中介反馈的老虎机”之名被研究。与这两类文献类似，我们假设映射 $A\to Z$ 是已知的。我们提出了一种两全其美算法——Causal Tsallis-INF，该算法在 $U$ 为对抗性时提供最坏情况后悔保证，在 $U$ 为随机性时提供依赖于实例的后悔保证，同时也适用于其他满足 Zimmert 和 Seldin（2021）提出的自约束条件的 $U$ 形式。我们的设置与 Eldowa 等人（2024）在经典老虎机文献中研究的设置相匹配，并推广了……

    arXiv:2612.48989v1 Announce Type: cross  Abstract: We study a bandit setting described by a causal graph $A\to Z\to\ell\gets U$, where $A$ is an action, $Z$ is an observable mediating state separating $A$ from the loss $\ell$, and $U$ is an unobserved variable. The setting has been proposed and studied independently in the causality literature under the name of causal bandits with post-action context, and in the classical bandit literature under the name of bandits with mediator feedback. Similar to both bodies of literature, we assume that the mapping $A\to Z$ is known. We propose a best-of-both-worlds algorithm, Causal Tsallis-INF, which provides a worst-case regret guarantee for adversarial $U$ and instance-dependent regret guarantees for stochastic $U$, as well as other forms of $U$ for which the regret satisfies the self-bounding constraint of Zimmert and Seldin (2021). Our setting matches the one studied by Eldowa et al. (2024) in the classical bandit literature and generalizes t
    
[^8]: 用于提升树预测误差的高斯过程协方差

    Gaussian Process Covariances for the Prediction Error of Boosted Trees

    [https://arxiv.org/abs/2612.48777](https://arxiv.org/abs/2612.48777)

    该论文将提升树模型的预测误差建模为高斯过程，证明了提升过程恰好等价于高斯过程的后验均值，从而可以为 CatBoost 等已拟合模型附加显式的先验和后验协方差，实现预测不确定性的量化。

    

    梯度提升树无法报告某个预测值与回归函数之间可能相差多远，也无法报告不同输入处的误差之间是如何相关的。我们将拟合后的提升模型的误差建模为一个高斯过程：其均值是提升预测值，其尺度来自剔除噪声方差后的留出残差，而其协方差形状则单独提供。通过固定的树进行提升，然后再以相反的顺序回溯经过这些树，等价于一次块对称的 Gauss--Seidel 扫描。因此，它在每个输入处恰好就是一个高斯过程的后验均值，并具有显式的先验和后验协方差。由于 CatBoost 在分裂点确定后会计算该扫描的前半部分，因此可以将该协方差直接附加到已拟合的 CatBoost 模型上。至于尺度部分，利用交叉验证模型比较中已知的共享噪声抵消性质，将其应用于留出残差以及由不使用响应变量生长的树所得到的噪声估计，可以给出（原文在此处截断）

    arXiv:2612.48777v1 Announce Type: cross  Abstract: Gradient-boosted trees do not report how far a prediction may be from the regression function or how errors at different inputs are related. We model the error of a fitted boosted model as a Gaussian process whose mean is the boosted prediction, whose scale comes from held-out residuals after a noise variance is removed, and whose covariance shape is supplied separately. Boosting through fixed trees and then back through them in reverse order is a block symmetric Gauss--Seidel sweep. It is therefore exactly a Gaussian process posterior mean at every input, with explicit prior and posterior covariances. Because CatBoost computes the forward half of this sweep once its splits are chosen, the covariance can be attached to a fitted CatBoost model. For the scale, the cancellation of shared noise known from comparing models by cross-validation, applied to held-out residuals and a noise estimate from trees grown without the response, gives a 
    
[^9]: 预训练为降维提供目标

    Pretraining Supplies the Target in Dimension Reduction

    [https://arxiv.org/abs/2612.48748](https://arxiv.org/abs/2612.48748)

    该论文提出以观测值分布间距离定义的“潜在位置”作为降维的新估计目标，并设计了在已知位置模拟数据上预训练的神经网络PLACE来估计它，无需调参即可稳定地返回坐标。

    

    降维是统计学中的一项基础任务，但坐标所应表示的量是不可观测的，且很少被明确指定。现有方法优化一个固定的目标函数，因此该函数未能度量的信号会丢失。当变量被重新缩放或添加由其他变量计算得到的变量时，它们的结果会发生变化，而且调节参数可能使噪声看起来像结构。我们通过生成观测值的分布之间的距离，定义了一个待估计量——每个观测值的潜在位置。它不需要参数化模型，将主成分分析的目标作为特例包含在内，并且在观测值和变量的顺序任意时均可识别。为了估计它，我们提出了PLACE（Pretrained LAtent Coordinate Estimation，预训练潜在坐标估计），一个近似后验均值并在已知位置的模拟数据上训练的神经网络。无需调节参数，它即可返回坐标……

    arXiv:2612.48748v1 Announce Type: cross  Abstract: Dimension reduction is a fundamental task in statistics, but the quantity the coordinates should represent is unobserved and rarely specified. Existing methods optimize a fixed objective function, so a signal that it does not measure is lost. Their results change when variables are rescaled or variables computed from others are added, and tuning parameters can make noise appear as structure. We define an estimand, the latent position of each observation, through distances between the distributions that generate the observations. It requires no parametric model, contains the target of principal component analysis as a special case, and is identifiable when the orders of the observations and variables are arbitrary. To estimate it, we propose PLACE (Pretrained LAtent Coordinate Estimation), a neural network that approximates the posterior mean and is trained on simulated data with known positions. Without tuning, it returns coordinates, 
    
[^10]: 当标签稀缺时：金融文本分析的合成监督方法

    When Labels Are Scarce: Synthetic Supervision for Financial Text Analysis

    [https://arxiv.org/abs/2612.48738](https://arxiv.org/abs/2612.48738)

    本文提出一种利用生成式语言模型构建合成标注数据的“生成-标注-共识”流程，证明在人工标注稀缺的情况下，合成监督方法能够有效构建金融文本度量指标，其性能与人工监督基准相当甚至更优。

    

    本文研究当人工标注数据稀缺、获取成本高昂或具有专有性时，合成训练数据能否帮助研究人员从金融文本中构建具有经济意义的信息度量。我们开发了一种“生成-标注-共识”流程，利用生成式语言模型在六个分类任务中构建带标签的金融文本。尽管在句子级分类准确率上存在差异，我们的情感分类器与人工监督的基准模型在27,295份财报电话会议中产生了高度相关的管理层语调度量，并在针对三日异常收益率的独立回归中得出相似的正向系数。在人工标注的合成文本上，我们的分类器在前瞻性陈述和四类别ESG分类任务上超越了现有基准。研究结果表明，合成监督为从金融文本构建可复现的度量指标提供了一种实用方法。

    arXiv:2612.48738v1 Announce Type: cross  Abstract: We examine whether synthetic training data can help researchers construct economically informative measures from financial text when human-labelled data are scarce, costly to obtain, or proprietary. We develop a generate-tag-consensus procedure that uses generative language models to construct labelled financial text across six classification tasks. Despite differences in sentence-level classification accuracy, our sentiment classifier and the human-supervised benchmark produce highly correlated measures of executive tone across 27,295 earnings calls and yield similar positive coefficients in separate regressions of three-day abnormal returns. On human-labelled synthetic text, our classifiers outperform the available benchmarks for forward-looking statements and four-category ESG classification. Our findings suggest that synthetic supervision offers a practical approach to constructing reproducible measures from financial text through 
    
[^11]: 何时学习编辑智能体技能才划算？递归自我改进的有限预算理论

    When Does Learning to Edit Agent Skills Pay Off? A Finite-Budget Theory of Recursive Self-Improvement

    [https://arxiv.org/abs/2612.48676](https://arxiv.org/abs/2612.48676)

    该论文建立了有限预算下智能体技能递归自我改进的数学理论，给出了学习型技能编辑器严格优于冻结编辑器的充分必要条件，并揭示了历史比较的信息量、反馈上下文的复现与后续决策价值之间的相互作用。

    

    我们研究通过智能体技能实现的递归自我改进（Agent Skill RSI），即智能体在不断完善技能的过程中，持续学习如何更有效地改进自身技能。我们为技能库与依赖上下文的技能编辑器的联合演化建立了一个有限预算的数学框架。在相同的提案、验证与选择协议下，我们比较了从历史诊断比较中学习的编辑器与冻结的编辑器。在结构排序与共同支撑假设、完全排序以及足够小的正学习步长条件下，我们建立了在预期终端参考效用、预期封顶命中时间以及规定截止期限内的成功概率方面取得严格增益的充分必要条件。这些条件揭示了有信息量的历史比较、相应反馈上下文的复现以及后续决策价值三者之间的相互作用。

    arXiv:2612.48676v1 Announce Type: cross  Abstract: We study recursive self-improvement through agent skills (Agent Skill RSI), in which agents continually learn how to improve their skills more effectively as they refine them. We develop a finite-budget mathematical framework for the joint evolution of skill libraries and context-dependent skill editors. We compare an editor that learns from historical diagnostic comparisons with a frozen editor under the same proposal, validation, and selection protocol. Under structural ordering and common-support assumptions, full ranking, and sufficiently small positive learning steps, we establish necessary and sufficient conditions for strict gains in expected terminal reference utility, expected capped hitting time, and success probability by a prescribed deadline. These conditions identify an interaction between informative historical comparisons, recurrence of the corresponding feedback context, and the value of subsequent decisions. We furthe
    
[^12]: 《从少量答案中估计多数投票准确率及其他阈值指标：极小极大速率》

    Estimating Majority-Vote Accuracy and Other Threshold Metrics from Few Answers: Minimax Rates

    [https://arxiv.org/abs/2612.48663](https://arxiv.org/abs/2612.48663)

    本文确立了从 $Q$ 个问题、每题 $n$ 个答案中估计多数投票准确率等阈值指标的极小极大最优误差速率，证明汇聚问题可将最坏情况分辨率从 $n^{-1/2}$ 提升至 $(n\log(eQ))^{-1/2}$ 但不超过 $1/n$，并在阈值附近的边际条件下给出完整误差刻画，填补了 Zhang 和 Amini 遗留的理论空白。

    

    许多指标衡量的是模型成功概率 $p$ 超过某个阈值的问题占比；对于只有两种可能答案的情形，多数投票的极限准确率正是 $p>1/2$ 的情况。我们确定了从 $Q$ 个问题（每个问题有 $n$ 个答案）中估计此类指标所能达到的精度。在最坏情况下，逐题决策只能将 $p$ 的分辨率提升至 $n^{-1/2}$ 量级。通过汇聚问题，最坏情况下的分辨率可改进至 $(n\log(eQ))^{-1/2}$ 量级，但绝不会超过 $1/n$ 的量级。如果对每个 $t$，落在距离阈值 $t$ 范围内的问题比例至多为 $t^\beta$ 量级，则极小极大误差的量级为 $\max\{Q^{-1/2},\varepsilon^\beta\}$，其中 $\varepsilon$ 为汇聚后的分辨率。该结论对所有 $n$、$Q$ 和 $\beta>0$ 均成立，并填补了 Zhang 和 Amini（arXiv:2610.21363）在多数投票问题上遗留的理论空白。在此类条件于断点处成立时，相同的分辨率以另一个幂次支配着一个固定比例的均值……

    arXiv:2612.48663v1 Announce Type: cross  Abstract: Many metrics report the share of questions on which a model's success probability $p$ exceeds a threshold; for two possible answers, the limiting accuracy of majority voting is the case $p>1/2$. We determine how accurately such metrics can be estimated from $Q$ questions with $n$ answers each. In the worst case, deciding question by question resolves $p$ to order $n^{-1/2}$. Pooling questions improves this worst-case resolution to order $(n\log(eQ))^{-1/2}$, but never beyond order $1/n$. If, for every $t$, at most a fraction of order $t^\beta$ of questions lies within $t$ of the threshold, the minimax error has order $\max\{Q^{-1/2},\varepsilon^\beta\}$, where $\varepsilon$ is the pooled resolution. This holds for all $n$, $Q$ and $\beta>0$ and closes the gaps left by Zhang and Amini (arXiv:2610.21363) for majority voting. Under such conditions at its breakpoints, the same resolution, with another power, governs the mean of a fixed pie
    
[^13]: 老虎机反馈下的风险规避反事实决策

    Risk-Averse Counterfactual Decision-Making under Bandit Feedback

    [https://arxiv.org/abs/2612.48563](https://arxiv.org/abs/2612.48563)

    本文将预测集在基于事实损失的风险规避决策中的最优性结果推广到仅有老虎机反馈的反事实损失情形，通过分布鲁棒框架下合并边际e值或p值构建潜在结果空间上的预测集来刻画神谕解，并提出了具有有限样本风险保证的先优化后校准程序。

    

    预测集最近被证明对于基于事实损失的风险规避决策是最优的。在这项工作中，我们将这一最优性结果扩展到反事实损失，即依赖于多个潜在结果的损失，并假设仅能观测到事实结果（老虎机反馈）。为了处理潜在结果联合分布的不可辨识性，我们采用了分布鲁棒的决策问题表述。我们证明该问题可以等价地通过在潜在结果空间中对预测集进行优化来求解，这些预测集是通过合并边际e值或p值得到的。对于一类成对反事实损失（包括若干后悔概念），我们显式刻画了神谕解。基于这些结果，我们开发了一种“先优化后校准”的程序，具有有限样本风险保证，并在合成数据和真实世界的大规模数据上进行了评估。

    arXiv:2612.48563v1 Announce Type: new  Abstract: Prediction sets have recently been shown to be optimal for risk-averse decision-making based on factual losses. In this work, we extend this optimality result to counterfactual losses, i.e., to losses dependent on multiple potential outcomes, assuming access only to the factual outcome (bandit feedback). To account for the unidentifiability of the joint distribution of potential outcomes, we adopt a distributionally robust formulation of the decision problem. We establish that the problem can be equivalently solved by optimizing over prediction sets in the space of potential outcomes that are obtained by merging marginal e-values or p-values. For a class of pairwise counterfactual losses, including several notions of regret, we explicitly characterize the oracle solution. Building on these results, we develop an optimize-then-calibrate procedure with finite-sample risk guarantees and evaluate it on synthetic data and a real-world large l
    
[^14]: 极小极大通用编码器库

    Minimax Universal Encoder Libraries

    [https://arxiv.org/abs/2612.48516](https://arxiv.org/abs/2612.48516)

    本文提出极小极大通用编码器库方法，通过共享成本对任务分组并用线性规划求解编码器以最小化跨任务最坏情况超额对数损失，使新任务能高概率复用编码器或通过重新加权被服务，微调需求概率仅为o(1/n)。

    

    相同的数据通常服务于多个下游任务，然而在有限的信息预算下，为某个任务训练的编码器可能会丢弃其他任务所需的信息。我们研究了通用编码器库，它持有少量的编码器，并在任务被揭示时使用其中最优的一个。我们的目标是最小化跨任务的最坏情况超额对数损失。在训练任何编码器之前，我们通过一个能够约束新增损失的共享成本对任务进行分组，并界定所需编码器的数量。随后每个编码器通过线性规划计算得出，且具有可证明的渐近消失的最优性差距。新任务可以以有保证的概率复用编码器。否则，对库中已学习内容进行重新加权可以比单独使用编码器服务指数级更多的任务。只有当两者都失败时才需要进行微调，且对于独立同分布的任务，在温和的条件下，第 $n$ 个新任务需要微调的概率为 $o(1/n)$。仿真实验验证了我们的主要定理。

    arXiv:2612.48516v1 Announce Type: new  Abstract: The same data often serve many downstream tasks, yet under a limited information budget, an encoder trained for one task may discard information that another needs. We study universal encoder libraries, which hold a small number of encoders and use the best one when the task is revealed. Our objective is to minimize the worst-case excess log loss across tasks. Before training any encoder, we group the tasks by a sharing cost that bounds the added loss, and bound the number of encoders needed. Each encoder is then computed by linear programming with a provably vanishing optimality gap. A new task can reuse an encoder with a guaranteed probability. Otherwise, reweighting what the library has learned can serve exponentially more tasks than the encoders alone. Fine-tuning is needed only when both fail, and for i.i.d. tasks, the $n$-th new task requires it with probability $o(1/n)$ under a mild condition. Simulations validate our main theorem
    
[^15]: 成功计数的共形推断：从检验到设计

    Conformal Inference on Success Counts: From Tests to Design

    [https://arxiv.org/abs/2612.48501](https://arxiv.org/abs/2612.48501)

    该论文提出两种共形推断程序（A-Hit 与 B-Hit），可在观察到候选结果之前规划筛选实验——A-Hit 确定达到目标命中数所需的最短序列长度，B-Hit 确定固定批量中可被确信的最大命中数，且在可交换性条件下控制高估命中数的概率。

    

    许多筛选实验需要若干个“命中”（hits），即其结果满足预定标准的候选对象。我们提出了两种共形程序，用于在候选对象结果被观察到之前对这些实验进行规划。给定目标命中数，A-Hit 确定何时停止向序列中添加候选对象：它报告第一个序列长度，在该长度下数据提供了充分证据表明序列中包含至少目标数量的命中。对于固定大小的批量候选序列，B-Hit 报告最大的整数 c，使得数据提供充分证据表明该批次包含至少 c 个命中。两种程序均利用预测分数和带标签的校准数据，对关于命中数的嵌套假设进行检验。我们在不枚举命中可能位置的情况下，为这些检验构建了共形 p 值。在可交换性条件下，每种程序都能控制高估命中数量的概率。

    arXiv:2612.48501v1 Announce Type: cross  Abstract: Many screening experiments require several hits, that is, candidates whose outcomes meet a prespecified criterion. We introduce two conformal procedures for planning these experiments before the candidate outcomes are observed. Given a target number of hits, A-Hit determines when to stop adding candidates to a sequence. It reports the first sequence length at which the data provide sufficient evidence that the sequence contains at least the target number of hits. For a fixed-size batch candidate sequence, B-Hit reports the largest integer c for which the data provide sufficient evidence that the batch contains at least c hits. Both procedures use prediction scores and labeled calibration data to test nested hypotheses about the number of hits. We construct conformal p-values for these tests without enumerating the possible locations of the hits. Under exchangeability, each procedure controls the probability of overstating the number of
    
[^16]: 四阶矩随机梯度噪声假设下SGLD算法的KL散度收敛性

    KL convergence of SGLD algorithm under a fourth-moment stochastic-gradient noise assumption

    [https://arxiv.org/abs/2612.48437](https://arxiv.org/abs/2612.48437)

    本文在四阶矩随机梯度噪声假设下给出了SGLD算法与朗之万SDE之间KL散度的长期收敛界，并为采样提供了与全梯度情形最优速率相匹配的非渐近收敛保证，进而应用于凸与非凸情形下SGLD作为优化器的性能保证。

    

    随机梯度朗之万动力学一直是机器学习中非常流行的算法，可用于采样和优化任务。本文研究了在四阶矩随机梯度噪声假设下，长期运行中SGLD算法与朗之万SDE之间KL散度的界定问题。我们还在对数Sobolev不等式条件下为该算法的采样性能提供了非渐近收敛速率保证，其速率与全梯度情形下最先进的速率相匹配。我们还针对凸情形给出了类似的结果。我们将这些估计应用于为SGLD算法作为优化器在非凸和凸两种情形下的性能提供非渐近保证。

    arXiv:2612.48437v1 Announce Type: new  Abstract: Stochastic gradient Langevin dynamics has been a very popular machine learning algo- rithm in Machine learning for both sampling and optimization tasks. The article tackles the problem of bounding the KL divergence of the SGLD algorithm and the Langevin SDE in the long run, under a fourth moment stochastic gradient noise assumption. We also provide non-asymptotic rates of convergence guarantees for the performance of the algorithm from sampling under Log-sobolev inequality matching the state of the art rates of the full-gradient case. We also provide similar results, for the convex case. We apply our estimates to give non-asymptotic guarantees for the performance of SGLD algorithm as an optimizer in both non-convex and convex regimes.
    
[^17]: 基于在线学习与投注式检验的自适应随机森林

    Adaptive Random Forests from Online Learning and Testing by Betting

    [https://arxiv.org/abs/2612.48424](https://arxiv.org/abs/2612.48424)

    该论文从在线学习视角重构自适应随机森林，以具有动态遗憾保证的加权算法进行树聚合，并以多尺度寿命调度结合投注式任意时间有效检验管理树池更新，为非平稳数据流上的集成学习提供了理论保证。

    

    在线树集成模型，尤其是自适应随机森林（ARF），是从非平稳数据流中学习的标准方法，但其关键设计选择在很大程度上仍是启发式的。我们从在线学习的视角重新审视ARF，并表明其设计可归结为两个问题：如何聚合一个不断演化的树池，以及如何更新这个树池。在聚合方面，我们采用一种具有动态遗憾保证的算法对树进行加权，使集成损失相对于事后最优的时变树损失组合得到界定。在树池更新方面，我们用多尺度调度取代基于漂移检测器的重置机制：每棵树被赋予不同的基础寿命，并在各树的更新期限之前引入挑战者。挑战者与现任树并行训练，通过对二者配对损失进行任意时间有效检验来决定是否晋升。我们证明了所有比较中的虚假晋升都得到控制，并且以高概率，具有持续优势的挑战者将被晋升（摘要在此处被截断）。

    arXiv:2612.48424v1 Announce Type: cross  Abstract: Online tree ensembles, notably Adaptive Random Forests (ARF), are standard for learning from non-stationary streams, yet key design choices remain largely heuristic. We revisit ARF from an online learning perspective and show that its design reduces to two questions: how to aggregate an evolving pool of trees, and how to renew that pool. For aggregation, we weight trees with an algorithm that has a dynamic regret guarantee, bounding the ensemble's loss relative to the best time-varying mixture of tree losses in hindsight. For pool updates, we replace detector-driven resets with a multiscale schedule: trees receive different base lifetimes, and challengers are introduced ahead of each tree's renewal deadline. Challengers train alongside incumbents, and anytime-valid tests on their paired losses determine promotion. We show that false promotions are controlled across all comparisons, that, with high probability, a challenger with a persi
    
[^18]: 基于相互作用粒子采样的原则性生成式数据同化

    Principled generative data assimilation through interacting particle sampling

    [https://arxiv.org/abs/2612.48399](https://arxiv.org/abs/2612.48399)

    该论文提出了生成式相互作用粒子采样器GenIPS，通过结合基于去噪不确定性的卡尔曼更新与共享集合协方差引导的朗之万采样，实现了对完整贝叶斯后验分布的原则性采样，克服了现有生成式数据同化方法仅能捕获后验均值的局限。

    

    预测复杂系统需要将观测数据同化到物理模拟之中。然而，在观测稀疏的情况下，单一状态估计会掩盖其不确定性。这种不确定性在贝叶斯数据同化中通过物理先验加以量化。而在生成式数据同化中，该先验来自预训练的扩散模型。遗憾的是，现有的对这类模型进行条件化的方法往往只能捕获后验均值而非完整分布；因此，能够对完整后验进行采样的原则性数据同化方法仍然难以实现。为了克服这一困难，我们提出了生成式相互作用粒子采样器（GenIPS），其灵感来源于集合-变分同化方法。GenIPS 首先通过基于模型去噪不确定性的卡尔曼更新，将每个粒子向观测数据方向引导。随后，这些粒子通过共享的集合协方差相互作用，引导对后验分布的朗之万采样。在基准测试中……（摘要内容在此处被截断）

    arXiv:2612.48399v1 Announce Type: cross  Abstract: Predicting complex systems requires assimilating observations into physical simulations. However, with sparse observations, a single state estimate conceals its uncertainty. Such uncertainty is quantified in Bayesian data assimilation using a physical prior. In generative data assimilation, this prior comes from a pretrained diffusion model. Unfortunately, existing methods for conditioning such models often capture the posterior mean but not the full distribution; consequently, principled data assimilation that samples the full posterior remains elusive. To overcome this difficulty, we propose the generative interacting particle sampler (GenIPS), inspired by ensemble-variational assimilation. GenIPS first draws each particle towards observations via a Kalman update informed by the model's denoising uncertainty. These particles then interact through a shared ensemble covariance guiding Langevin sampling of the posterior. Across benchmar
    
[^19]: 重新拟合还是平均？在相同随机生长树上进行的联合岭回归与单独岭回归拟合

    Refit or Average? Joint and Separate Ridge Fits on the Same Randomly Grown Trees

    [https://arxiv.org/abs/2612.48316](https://arxiv.org/abs/2612.48316)

    该论文证明了在相同的随机生成树上，经过仿射校正的平均单独岭回归拟合在信号包含线性效应与交互作用时，其均方误差达到 n^(-a*) 阶（指数 a* 随维度从 0.551 降至 0.172），且该结论对任意正惩罚、凸权重和树的数量均成立。

    

    取 K 棵树及其所有节点。可以通过一次岭回归将所有节点的值联合拟合，也可以分别拟合每棵树并对 K 个预测取平均。树、节点、权重和数据完全相同，唯一的差别在于拟合方式。平均会带来收缩效应，因此公平的比较必须允许对平均结果进行重新缩放。我们比较了联合重新拟合与经过任意仿射校正 A+Bh 后的平均值 h。惩罚项、权重、A 和 B 在抽样之前固定。树独立于数据生长，输入和分裂是均匀的，误差在树之间取平均。当信号为两个线性效应与其乘积（即交互作用）之和时，A+Bh 的均方误差（在对数因子范围内）至少达到 n^(-a*) 阶。这一结论对所有正惩罚项（在树之间可以不同）、所有凸权重以及任意数量的树都成立。指数 a* 随维度下降，从 d=2 时的 0.551 降至 d=10 时的 0.172。当 K 为一个 mu……（摘要原文在此处截断）

    arXiv:2612.48316v1 Announce Type: cross  Abstract: Take K trees and all their nodes. One can fit the values of all nodes together, by a single ridge regression, or fit each tree on its own and average the K predictions. The trees, the nodes, the weights and the data are the same. Only the fit differs. Averaging shrinks, so a fair comparison must let the average be rescaled. We compare the joint refit with the average h after any affine correction A+Bh. Penalties, weights, A and B are fixed before the draw. Trees are grown independently of the data, inputs and splits are uniform, and errors are averaged over the trees. When the signal is the sum of two linear effects and their product, an interaction, the mean squared error of A+Bh is at least of order n^(-a*), up to logarithms. This holds for all positive penalties, possibly different between trees, all convex weights and any number of trees. The exponent a* falls with the dimension, from 0.551 for d=2 to 0.172 for d=10. When K is a mu
    
[^20]: 面向视觉-语言-动作策略的对抗鲁棒故障监控

    Adversarially Robust Failure Monitoring for Vision--Language--Action Policies

    [https://arxiv.org/abs/2612.48217](https://arxiv.org/abs/2612.48217)

    该论文提出了以ARMOR为代表的两种互补监控方案，通过基于认证上界校准报警阈值，使VLA策略的运行时故障检测在推理时对抗攻击下依然可靠，并降低了对大量成功校准回合的依赖。

    

    视觉-语言-动作（VLA）策略将相机图像和自然语言指令映射为机器人动作，使单一模型能够执行广泛的操作任务。需要运行时故障监控器来及时检测可能失败的任务执行，同时不会反复中断成功的执行。现有的监控器（如SAFE）通过共形校准来控制误报概率，其假设成功的校准回合与测试回合之间是可交换的。然而，在针对VLA的推理时对抗攻击下，这一保证可能不再成立，因为此类攻击会间接修改故障检测器的输入。此外，共形校准需要足够多的成功校准回合，而对于机器人回合而言，收集这些数据可能代价高昂。我们提出了两种互补的监控方案。ARMOR基于回合分数的认证上界来校准报警阈值（摘要在此处截断）。

    arXiv:2612.48217v1 Announce Type: cross  Abstract: Vision-language-action (VLA) policies map camera images and natural-language instructions to robot actions, enabling a single model to perform a wide range of manipulation tasks. Runtime failure monitors are needed to promptly detect executions that are likely to be unsuccessful without repeatedly interrupting successful ones. Existing monitors, such as SAFE, control the probability of a false alarm via conformal calibration, assuming that successful calibration and test rollouts are exchangeable. However, this guarantee may not hold under inference-time adversarial attacks to the VLA, which indirectly modify the inputs of the failure detector. Furthermore, conformal calibration requires a sufficiently large number of successful calibration rollouts, which may be costly to collect for robotic rollouts. We introduce two complementary monitoring schemes. ARMOR calibrates the alarm threshold on certified upper bounds of the rollout scores
    
[^21]: 认证停止策略的最优性

    Certifying the Optimality of a Stopping Policy

    [https://arxiv.org/abs/2612.47818](https://arxiv.org/abs/2612.47818)

    本文刻画了停止策略最优成本的最佳无分布下界并给出逼近该下界的认证方法，证明当有限摘要保留相关预测时，以安全裕度认证给定策略比学习近似最优策略所需的样本量更少。

    

    语言模型提出了一个答案。系统应该接受它、花钱调用另一个模型，还是转交给人类处理？停止策略是一种基于系统目前所观察到的信息来做出这一选择的规则。我们能否证明：在满足相同错误与转交限制的前提下，没有任何替代策略能在每百万次请求中节省超过1,000美元？记录每个模型的输出及正确答案，使我们能够估计任何固定策略的成本。然而，即使对于最优策略，任意大的样本量也可能无法排除存在大幅节省的可能性。从不改善决策的信息会使最优性更难认证。我们刻画了最优成本所能达到的最佳无分布下界，并给出一种逼近该下界的方法。当有限摘要能够保留相关预测时，以充足安全裕度认证给定策略所需的样本量少于学习一个近似最优策略。对于具有 $m$ 个摘要值的系统……（原文在此处截断）

    arXiv:2612.47818v1 Announce Type: cross  Abstract: A language model proposes an answer. Should the system accept it, pay for another model or defer to a person? A stopping policy is a rule for making this choice based on what the system has seen so far. Can we certify that no alternative meeting the same limits on errors and deferrals could save more than 1,000 US dollars per million requests? Recording every model's output and the correct answer lets us estimate the cost of any fixed policy. Yet even for an optimal policy, arbitrarily large samples may fail to rule out substantial savings. Information that never improves a decision can make optimality harder to certify. We characterize the best achievable distribution-free lower bound on the optimal cost and give a method that approaches it. When finite summaries preserve the relevant predictions, certifying a given policy with safety to spare takes fewer samples than learning a near-optimal one. For systems with $m$ summary values ac
    
[^22]: 通过块可加密度比模型从正样本与无标注数据中进行可辨识学习

    Identifiable Learning from Positive and Unlabeled Data via a Block Additive Density Ratio Model

    [https://arxiv.org/abs/2612.47769](https://arxiv.org/abs/2612.47769)

    本文提出一种块可加密度比模型，在允许块内非线性交互的同时保证混合比例与密度比函数的可辨识性，证明了该假设是辨识所需的最弱条件，并结合经验似然与块结构ReLU神经网络进行估计。

    

    在密度比框架下，正样本与无标注（PU）学习旨在从带标签的正样本观测和无标注样本中识别混合比例和密度比函数，但在缺乏额外假设的情况下，二者通常均不可辨识。现有的可辨识密度比模型往往施加限制性的线性或可加结构，无法捕捉协变量之间的复杂交互作用。本文提出了一种块可加密度比模型，允许协变量块内部存在非线性交互作用，同时保持可辨识性。我们在适当条件下建立了可辨识性，且无需事先知道块的划分。我们进一步证明该模型假设对于辨识而言是紧致（sharp）的——即使仅允许单个跨块交互作用也可能导致不可辨识性。在估计方面，我们将经验似然与块结构的ReLU神经网络相结合，并发展了……（原文摘要在此处截断）

    arXiv:2612.47769v1 Announce Type: cross  Abstract: Under the density ratio framework, positive and unlabeled learning aims to identify the mixture proportion and the density ratio function from labeled positive observations and an unlabeled sample, but neither is generally identifiable without additional assumptions. Existing identifiable density ratio models often impose restrictive linear or additive structures that cannot capture complex interactions among covariates. In this paper, we propose a block additive density ratio model that allows nonlinear interactions within covariate blocks while preserving identifiability. We establish identifiability under suitable conditions without requiring prior knowledge of the block partition. We further prove that the model assumption is sharp for identification, as allowing even a single cross-block interaction can lead to nonidentifiability. For estimation, we combine empirical likelihood with block structured ReLU neural networks and develo
    
[^23]: 基于分批边缘表的因果发现：信息损失、尖锐阈值与有限样本恢复

    Causal Discovery from Batched Marginal Tables: Information loss, sharp thresholds and finite-sample recovery

    [https://arxiv.org/abs/2612.47709](https://arxiv.org/abs/2612.47709)

    该论文研究了以丢失行标识符的分批边缘表形式发布的数据，建立了Bhattacharyya距离与加权平方边缘差之和的一致比较，由此导出极小极大速率与因果图马尔可夫等价类恢复的尖锐阈值，并给出基于图得分间隙的有限样本保证以及流式估计与惩罚搜索算法。

    

    每一批独立观测数据以若干边缘表的形式发布，这些边缘表共享相同的行，但行标识符已经丢失。我们证明了此类发布之间的Bhattacharyya距离与加权平方边缘差之和之间的一致双边比较。在大小为m的批次中，需要r个表来覆盖其变量的边缘获得权重m^{2-r}。该比较适用于固定有限字母表上、行质量具有下界的任意重叠情形。由此我们得到了逐单元的极小极大速率，以及针对最大入度为k的忠实、因果充分的定向无环图（DAG）的尖锐恢复阈值。当且仅当对每一组k+1个变量累积权重发散时，单一估计器即可在每个固定分布下精确恢复马尔可夫等价类。我们给出了基于图得分间隙的有限样本保证、一个流式估计器以及一个带惩罚的搜索方法。对冗余覆盖进行平均可显著……

    arXiv:2612.47709v1 Announce Type: cross  Abstract: Each batch of independent observations is released as several marginal tables. They share the same rows, but the row identifiers are lost. We prove a uniform two-sided comparison between the Bhattacharyya distance of two such releases and a weighted sum of squared marginal differences. In a batch of size $m$, a marginal requiring $r$ tables to cover its variables receives weight $m^{2-r}$. The comparison holds for arbitrary overlaps on fixed finite alphabets with row masses bounded below. It yields cellwise minimax rates and a sharp recovery threshold for faithful, causally sufficient directed acyclic graphs of maximum indegree $k$. A single estimator recovers the Markov equivalence class at every fixed law exactly when the accumulated weight diverges for every set of $k+1$ variables. We give a finite-sample guarantee in terms of a graph score gap, a streaming estimator and a penalized search. Averaging redundant covers substantially i
    
[^24]: 分组交叉验证中，何时更低的方差意味着更少的排名逆转？

    When Does Lower Variance Mean Fewer Ranking Reversals in Grouped Cross-Validation?

    [https://arxiv.org/abs/2612.47677](https://arxiv.org/abs/2612.47677)

    论文量化了分组交叉验证中方差最小化调度引发分类器排名逆转的概率，证明其超额逆转概率受 $O(1/h)$ 约束，且当轮数至少线性增长时可随 $h$ 指数衰减，说明更低方差并不必然带来更少的排名逆转。

    

    仅评估部分训练-测试划分时，有多大频率会逆转两个分类器穷举比较的结果？我们固定数据，并在分组交叉验证的所有轮次中将 $n$ 个参与者只洗牌一次。每一轮以三元组的形式对每个人测试一次。在一个九人任务中，每个最小化分数差方差的四轮调度都会以概率 $1/7$ 逆转排名，而另一种相同预算下的调度从不逆转。我们将方差最小化的超额逆转概率上界设为 $O(1/h)$，其中 $h=n(\mu+\sigma_v)/B$ 综合了穷举领先幅度 $\mu$、最小标准差 $\sigma_v$ 以及各三元组间分数差的极差 $B$。在所有使用互不相同三元组的调度中，这一量级在三轮内即可达到。对于该完整调度族，当轮数以至少线性方式增长直至穷举覆盖时，该界随 $h$ 呈指数衰减。即使匹配任意固定数量的矩……（摘要在此处截断）

    arXiv:2612.47677v1 Announce Type: cross  Abstract: How often does evaluating only some train-test splits reverse the result of an exhaustive comparison of two classifiers? We fix the data and shuffle $n$ participants once for all rounds of grouped cross-validation. Each round tests everyone once in triples. On a nine-person task, every four-round schedule minimizing the variance of the score difference reverses the ranking with probability $1/7$, while another at the same budget never does. We bound the excess reversal probability of variance minimization by $O(1/h)$, where $h=n(\mu+\sigma_v)/B$ combines the exhaustive lead $\mu$, minimum standard deviation $\sigma_v$ and range $B$ of score differences across triples. Over all schedules with distinct triples, this order is attainable in three rounds. For that full family the bound decays exponentially in $h$ when the number of rounds grows at least linearly up to exhaustive coverage. Even matching any fixed number of moments for every 
    
[^25]: ZK-PAC 审计：零知识模型评估的学习理论保证

    ZK-PAC Auditing: Learning-Theoretic Guarantees for Zero-Knowledge Model Evaluation

    [https://arxiv.org/abs/2612.47658](https://arxiv.org/abs/2612.47658)

    本文提出零知识PAC审计框架，引入“选择-迁移风险”这一核心量，并证明该风险项对于仅建立经验关系的零知识证明而言，是保证总体有效性（即从密码学有效性推广到真实分布有效性）的必要且充分条件。

    

    零知识证明可以在隐藏模型和测试数据的同时，为经验性的机器学习测试提供认证。然而，密码学意义上的有效性并不等于总体意义上的有效性：私有模型可能在查看隐藏测试集之后才被选定，而经过正确评估的数据集也可能并非来自所声称部署分布的真实样本。本文给出了零知识概率近似正确（ZK-PAC）审计的一种来源感知与选择感知的刻画。其核心量是“选择-迁移风险”：即一个被允许的、依赖样本的私有见证者满足所证明的经验谓词、却违反其总体对应物的最坏概率。我们证明，对于任何仅建立经验关系的证明而言，在密码学可靠性、完备性和来源错误的容许范围内，这一项既是必要的也是充分的。对于经验分数损失证书，不受限制的私有选择会降低（原文在此处截断）。

    arXiv:2612.47658v1 Announce Type: cross  Abstract: Zero-knowledge proofs can certify an empirical machine-learning test while hiding both the model and the test data. Cryptographic validity, however, is not population validity. A private model may have been selected after inspecting the hidden test set, and a correctly evaluated dataset may not be an authentic sample from the claimed deployment distribution. We give a source- and selection-aware characterization of zero-knowledge probably approximately correct (ZK-PAC) auditing. Its central quantity is the selection-transfer risk: the worst probability that an allowed sample-dependent private witness satisfies the proved empirical predicate but violates its population analogue. We show that this term is both necessary and sufficient, up to cryptographic soundness, completeness, and provenance errors, for any proof that establishes only the empirical relation. For empirical-score loss certificates, unrestricted private selection reduces
    
[^26]: 单槽位延迟专家反馈：利用持续期信号校准请求

    One Slot for Delayed Expert Feedback: Calibrating Requests with Duration Signals

    [https://arxiv.org/abs/2612.47656](https://arxiv.org/abs/2612.47656)

    该论文证明了在延迟专家反馈的在线预测中，已知的未过期延迟轮数这一信号是在请求决策之前还是之后提供，会将极小极大遗憾从 Θ(√T) 改变为 Θ(√(T(1+s)))，并提出了一种无需预知 S 和 T 即可对所有延迟轮次集合 S 达到 O(|S|+√((T+D_S̄)ln K)) 遗憾界的策略。

    

    学习器每一轮都进行预测，但一次只能等待一个损失向量。每次预测之后，一个服务将同一个随机截断值与两个量进行比较：今天的延迟，以及早先各轮中延迟尚未过期的已知轮数（无论这些轮次是否被请求）。将第二个答案的提供时机从请求决策之前移动到请求决策之后，会使极小极大遗憾从 Θ(√T) 变为 Θ(√(T(1+s)))。该结论适用于两个专家、总延迟至多为 T、正延迟至多出现在 s 个二进制（dyadic）区间内，以及截断值独立抽取且在整数 k≥0 处尾部为 1/(1+k) 的情形。对每一组 T,s，同一个输入分布可同时见证这两种速率。当少数等待时间非常长时，哪些轮次被计入至关重要。如果只计入仍在时效范围内的轮次，且两个答案都提前给出，那么一个策略可以在不知道 S 或 T 的情况下，对每一个集合 S 保证 O(|S|+√((T+D_S̄)ln K)) 的遗憾界，其中 K 是专家数量。

    arXiv:2612.47656v1 Announce Type: cross  Abstract: A learner predicts every round but can wait for only one loss vector at a time. After each prediction, a service compares the same random cutoff with two quantities: today's delay and a known count of earlier rounds whose delays have not expired, whether requested or not. Moving the second answer from just before to just after the request decision changes minimax regret from \(\Theta(\sqrt T)\) to \(\Theta(\sqrt{T(1+s)})\). This holds for two experts, total delay at most \(T\), positive delays in at most \(s\) dyadic ranges, and cutoffs drawn independently with tail \(1/(1+k)\) at integers \(k\ge0\). One input distribution witnesses both rates for each \(T,s\). Which rounds count matters when a few waits are very long. If only rounds within their age limits count and both answers come early, one policy guarantees \(O(|S|+\sqrt{(T+D_{\bar S})\ln K})\) for every set \(S\) without knowing \(S\) or \(T\). Here \(K\) is the number of expert
    
[^27]: 面向生成模型的约束传输映射学习

    Learning Constrained Transport Maps for Generative Models

    [https://arxiv.org/abs/2612.47619](https://arxiv.org/abs/2612.47619)

    提出了一种传输映射优化框架，无需重新训练模型，即可校正预训练生成模型的样本，使其满足训练时未出现的新约束（如机器人工作空间中的新障碍物），同时避免投影方法导致的质量坍缩问题。

    

    预训练的生成模型在部署时常常面临训练阶段未曾出现的约束条件，例如机器人工作空间中新出现的障碍物。针对每个新约束重新训练模型代价高昂，且在仅有模型样本可用时甚至是不可能实现的，而将不可行样本投影到约束集上会导致其质量坍缩到约束边界上。我们开发了一个针对传输映射的优化框架，用于校正样本并保持模型本身不变。该框架在一个参数化的映射族上最小化样本的位移，同时满足传输分布上的机会约束，以及在一个指定输入集合上每一点处都成立的硬约束，并引入熵项来防止映射发生质量坍缩。该框架涵盖神经网络、非凸约束，以及在分离目标之间可以撕裂的映射，因为我们只要求映射在有限多个单元的每一个上满足Lipschitz条件。

    arXiv:2612.47619v1 Announce Type: cross  Abstract: Pretrained generative models are often deployed under constraints that were absent from their training, such as new obstacles in the workspace of a robot. Retraining the model for each new constraint is costly, and impossible when only its samples are available, while projecting infeasible samples onto the constraint set collapses their mass onto its boundary. We develop an optimization framework for transport maps that correct the samples and leave the model unchanged. The framework minimizes the displacement of the samples over a parametrized family of maps, subject to a chance constraint on the transported distribution and a hard constraint at every point of a designated set of inputs, with an entropy term that keeps the map from collapsing mass. It covers neural networks, nonconvex constraints, and maps that tear between separated targets, since we only require the map to be Lipschitz on each of finitely many cells. To solve the pr
    
[^28]: 面向基础模型全尺度分析的贝叶斯优化

    Bayesian Optimization for Full Scaling Analysis of Foundation Models

    [https://arxiv.org/abs/2612.47552](https://arxiv.org/abs/2612.47552)

    本文提出ScAn-BO——一种用于基础模型全尺度分析的贝叶斯优化算法，通过尺度参数与超参数的联合概率模型、损失随计算量变化的先验以及面向目标尺度最优解的信息量采集函数，实现了从小规模训练运行向目标规模完整超参数配置的可靠外推。

    

    基础模型的大规模训练成本过高，无法直接进行调优，因此如何扩展规模以及如何设置每一个超参数，都必须从小规模运行中外推得到。缩放定律及其衍生的配置方法仅涵盖了其中的一部分：即损失值，以及计算量在模型规模与数据规模之间的分配。而外推完整的配置——我们称之为“全尺度分析”——却鲜有人关注，并且据我们所知，目前唯一针对该任务的现有算法并不能稳定地优于随机搜索。在本工作中，我们提出了ScAn-BO，一种用于全尺度分析的贝叶斯优化（BO）算法，它结合了尺度参数与超参数的联合概率模型、关于损失及最优解如何随计算量变化的先验，以及一个能够选择对目标尺度下最优解信息量最大的训练运行的采集函数。此外，为了在语言和视觉之外进行评估……（原文摘要在此处截断）

    arXiv:2612.47552v1 Announce Type: cross  Abstract: Large training runs of foundation models are too expensive to tune directly, so how to scale and how to set every hyperparameter has to be extrapolated from smaller runs. Scaling laws and the prescriptions derived from them only cover a part of this: the loss, and the split of compute between model size and data size. Extrapolating the complete configuration, which we refer to as full scaling analysis, has received little attention, and, to the best of our knowledge, the only existing algorithm for it does not consistently outperform random search. In this work, we introduce ScAn-BO, a Bayesian optimization (BO) algorithm for full scaling analysis that combines a joint probabilistic model of scale parameters and hyperparameters, a prior on how the loss and the optimum change with compute, and an acquisition function that selects the runs most informative about the optimum at the target scale. Further, to evaluate beyond language and vi
    
[^29]: 难度尚不充分：对比式错误审计究竟识别了什么

    Hardness Is Not Enough: What Contrastive Error Audits Identify

    [https://arxiv.org/abs/2612.47423](https://arxiv.org/abs/2612.47423)

    本文证明仅凭扰动的“难度”无法保证对比式错误审计对真实错误的排序质量，而扰动分布与真实错误分布之间的“逼真度”（如全变差距离）才是决定审计效果的关键因素。

    

    对比式错误审计器根据数据池中的项目与合成扰动的相似程度对其进行排序，通常更难、更逼真的扰动更受青睐。我们证明，任何基于总体测试难度计算的准则都无法证明这类审计器对真实错误排序的质量。在数据池、错误流行率、表示和真实错误过程保持固定的情况下，两个扰动可以共享完全相同的二元测试区域，从而拥有相同的最优ROC曲线、所有二元贝叶斯风险和所有f-散度，而它们的最优分数对真实错误的排序却是一个最优、另一个恰好完全相反。这一结论在任何具有非常数错误后验的无原子数据池上、在每个连续难度水平上都成立，并且在有限数据池上存在精确的判别准则。相比之下，逼真度是充分的：审计遗憾由扰动分布与真实错误分布之间的排序差异（至多为全变差距离）加上对比式AUC缺口所界定。

    arXiv:2612.47423v1 Announce Type: new  Abstract: Contrastive error auditors rank pool items by their resemblance to synthetic corruptions, and harder, more plausible corruptions are generally preferred. We prove that no criterion computed from population testing difficulty can certify how well such an auditor ranks real errors. With the pool, error prevalence, representation and real error process held fixed, two corruptions can share the complete binary testing region, and hence the optimal ROC curve, every binary Bayes risk and every $f$-divergence, while their optimal scores rank the real errors optimally and in exact reverse. This holds on every atomless pool with a nonconstant error posterior, at every continuous difficulty level, and an exact criterion decides it on finite pools. Fidelity, in contrast, is sufficient: audit regret is bounded by the ranking discrepancy, at most total variation, between the corruption and the error distribution plus the contrastive AUC shortfall. Re
    
[^30]: 深度线性网络中层不均衡所保证的性质

    What Layer Imbalances Guarantee in Deep Linear Networks

    [https://arxiv.org/abs/2612.47420](https://arxiv.org/abs/2612.47420)

    本文证明了深度线性网络中层不均衡给出的训练速度下界对任意深度均最优这一猜想，并在下界为零时刻画了网络必须响应的最小方向数及增益乘积的精确下界。

    

    深度线性网络是权重矩阵的乘积。在梯度流过程中，相邻层Gram矩阵之间的差永远不会改变，这些差被称为层不均衡，它们由初始化固定下来。Min、Vidal和Mallada利用层不均衡，在失衡至多改变一次符号的情况下给出了训练速度的下界，他们指出该下界对三层网络是最优的，并猜想对更深的网络同样成立。我们证明了这一猜想。我们还展示了当下界为零时层不均衡能保证什么：我们找到了网络必须响应的最小方向数，以及这些方向上增益乘积的精确下界。单个网络可以同时达到所有这些界。该结果允许任意层宽以及奇异层。固定预测器可以增加被保证的方向数，但只有当预测器满秩时才会提高标量下界。

    arXiv:2612.47420v1 Announce Type: new  Abstract: A deep linear network is a product of weight matrices. During gradient flow, the differences between the Gram matrices of neighboring layers never change. These differences are called layer imbalances, and they are fixed by the initialization. Min, Vidal and Mallada used them to give a lower bound on the training speed when the imbalances change sign at most once. They stated that this bound is optimal for three layers and conjectured the same for deeper networks. We prove the conjecture. We also show what the imbalances guarantee when the bound is zero. We find the smallest number of directions in which the network must respond, and sharp lower bounds on the products of the gains in these directions. A single network reaches all of these bounds at once. The result allows any layer widths and singular layers. Fixing the predictor can raise the number of guaranteed directions, but it raises the scalar bound only when the predictor has ful
    
[^31]: 基于汤普森采样的Beta-Bernoulli多臂赌博机的极限定律

    Limit laws for Beta-Bernoulli Multi-armed Bandits with Thompson Sampling

    [https://arxiv.org/abs/2612.47415](https://arxiv.org/abs/2612.47415)

    本文证明了在具有独立Beta先验的多臂Bernoulli赌博机中，汤普森采样的规范化条件错误概率依分布收敛当且仅当次优臂的对数跳跃分布为非格点分布，且不同次优臂在极限分布中的贡献相互独立。

    

    本文研究了在具有独立Beta先验和唯一最优臂的随机多臂Bernoulli赌博机中，汤普森采样条件错误概率的渐近行为，并证明了规范化条件错误概率依分布收敛当且仅当与每个次优臂相关联的对数跳跃分布是非格点的。在格点情形下，我们建立了依赖相位的极限分布。我们还证明了在每一个子序列极限分布中，不同次优臂的贡献是相互独立的。

    arXiv:2612.47415v1 Announce Type: cross  Abstract: In this paper we investigate the asymptotic behaviour of the conditional error probability of Thompson sampling in stochastic multi-armed Bernoulli bandits with independent beta priors and a unique optimal arm and establish that the normalized conditional error probability converges in distribution if and only if the logarithmic jump distribution associated with each suboptimal arm is non-arithmetic. In the arithmetic case, we establish phase-dependent limiting distributions. We also show that the contributions of distinct suboptimal arms are independent in every subsequential limiting distribution.
    
[^32]: 加权熵最优传输：用于数据质量评分的迭代学习算法

    Weighted Entropic Optimal Transport: iterative learning algorithm for data quality scoring

    [https://arxiv.org/abs/2612.47394](https://arxiv.org/abs/2612.47394)

    本文提出加权熵最优传输（WEOT）方法，利用相对光滑镜像下降算法在概率单纯形上学习样本权重以解决源/目标分布不匹配问题，实现了无需投影的全局线性收敛，并证明了与维度无关的 $\mathcal{O}(n^{-1/2})$ 有限样本超额风险界，可有效应用于数据质量评分。

    

    本文提出了加权熵最优传输（WEOT）方法，通过最小化KL正则化的熵最优传输目标，在概率单纯形上学习样本权重，以解决源分布与目标分布不匹配的问题。为了求解这些权重，我们开发了一种关于负熵的相对光滑镜像下降算法。我们证明了待优化的目标函数关于熵是 $L$-相对光滑且 $\lambda$-相对强凸的，从而得到无需投影的更新方式，并具有全局线性收敛性。在成本函数有界、对称且条件负定的条件下，我们利用Gibbs核的再生核希尔伯特空间（RKHS）结构，建立了与维度无关的 $\mathcal{O}(n^{-1/2})$ 有限样本超额风险界，从而避免了 $n^{-1/d}$ 的维数灾难。此外，我们还给出了支持该理论的数据质量仿真实验结果。

    arXiv:2612.47394v1 Announce Type: cross  Abstract: In this paper, we introduce Weighted Entropic Optimal Transport (WEOT), which learns sample weights on the probability simplex by minimizing the KL-regularized entropic optimal transport objective to deal with the problem of source/target distribution mismatch. To find the weights, we develop a relatively-smooth Mirror Descent algorithm with respect to the negative entropy. We prove that the function to optimize is $L$-relatively smooth and $\lambda$-relatively strongly convex with respect to the entropy, yielding projection-free updates with global linear convergence. Under a bounded, symmetric, conditionally negative definite cost function, we exploit the RKHS structure of the Gibbs kernel to establish a dimension-free $\mathcal{O}(n^{-1/2})$ finite-sample excess-risk bound, avoiding the $n^{-1/d}$ curse of dimensionality. In addition to that, we present data quality simulation results that support our theory.
    
[^33]: 草图影响等于阻尼影响加草图噪声：平均化投影能修复什么、不能修复什么

    Sketched Influence Is Damped Influence Plus Sketch Noise: What Averaging Projections Can and Cannot Fix

    [https://arxiv.org/abs/2612.47336](https://arxiv.org/abs/2612.47336)

    该论文将随机投影对训练数据归因中影响分数的影响分解为阻尼偏移与草图噪声，发现投影本身贡献了大部分有效阻尼，因此对同一模型平均多次投影只能消除草图噪声，却无法恢复投影造成的阻尼损失。

    

    arXiv:2612.47336v1 公告类型：新论文 摘要：诸如 TRAK、LoGra 和 TrackStar 等训练数据归因方法在求逆曲率矩阵之前，先通过随机投影压缩每个样本的梯度。我们将投影对影响分数的作用分解为阻尼偏移和草图噪声两个部分，并测试对单个模型进行多次投影平均能在多大程度上恢复结果。首先，投影本身提供了阻尼：在 LoGra 的规模和岭参数设置下使用 64x64 Kronecker 投影时，测得的迹 rho（投影后曲率在每个草图坐标上的有效维度）在 Pythia-14M 到 160M 模型的各个模块上的中位数为 0.589-0.799；按照稠密阻尼定律，投影将提供大部分的有效阻尼。双侧草图并不遵循该定律：对于 Kronecker 积曲率，它们在零岭参数下可以精确分解，但其阻尼的标量读数彼此不一致，因此我们报告实测的迹。其次，在零岭参数下，以训练梯度 Gram 矩阵作为曲率并使用稠密独立同分布草图时，平均平方……（摘要在此处截断）

    arXiv:2612.47336v1 Announce Type: new  Abstract: Training-data attribution methods such as TRAK, LoGra and TrackStar compress per-example gradients by random projection before inverting a curvature matrix. We split the projection's effect on influence scores into a damping shift and sketch noise and test how far averaging projections of one model recovers. First, the projection supplies damping: under a 64x64 Kronecker projection at LoGra's sizes and ridge, the measured trace rho (the projected curvature's effective dimension per sketch coordinate) has median 0.589-0.799 over modules on Pythia-14M to 160M; under the dense damping law the projection would supply most of the effective damping. Two-sided sketches do not follow that law: for Kronecker-product curvature they factorise exactly at zero ridge, but scalar readings of their damping disagree, so we report the measured trace. Second, at zero ridge, with the training-gradient Gram as curvature and a dense i.i.d. sketch, the mean sq
    
[^34]: 面向回归的表格基础模型：比较预测风险的统计分析

    Tabular Foundation Models for Regression: A Statistical Analysis of Comparative Prediction Risk

    [https://arxiv.org/abs/2612.46775](https://arxiv.org/abs/2612.46775)

    本文从统计理论角度建立了比较预训练表格基础模型（如先验数据拟合网络）与传统回归估计器预测风险的统一框架，通过分解近似误差、估计误差、实现误差和先验失配误差，刻画了预训练预测器在高斯线性、高斯过程及平滑非参数回归中何时优于传统估计器。

    

    基于上下文学习的表格基础模型在多个任务上进行预训练，并将观测到的样本作为上下文，在新的查询点进行预测而无需参数更新。它们在近期基准测试中的出色表现引发了一个问题：这类预训练预测器何时能比传统回归估计器实现更小的预测风险。本文聚焦于先验数据拟合网络，将其在部署任务上取平均的均方预测误差，与特定估计器乃至整个竞争函数类的均方预测误差进行比较。该比较以部署后的后验预测均值为核心，将竞争者的近似误差与估计误差，同预训练预测器的实现误差与先验失配误差进行对照。在高斯线性回归、高斯过程回归以及平滑非参数回归的设定中，我们刻画了预训练预测器优于特定估计器的条件，并建立了近似下界。

    arXiv:2612.46775v1 Announce Type: cross  Abstract: Tabular foundation models based on in-context learning are pretrained across tasks and take an observed sample as context to predict at new query points without parameter updates. Their competitive performance in recent benchmarks raises the question of when such pretrained predictors achieve smaller prediction risk than conventional regression estimators. Focusing on prior-data fitted networks, we compare their mean squared prediction error, averaged over deployment tasks, with that of both specific estimators and entire competing function classes. This comparison centers on the deployment posterior predictive mean, contrasting a competitor's approximation and estimation errors with the pretrained predictor's implementation error and prior-mismatch error. In Gaussian linear, Gaussian process, and smooth nonparametric regression, we characterize when pretrained predictors outperform specific estimators, establish approximation lower bo
    
[^35]: 事后解释方法的评估：融合忠实性、可解释性与鲁棒性

    Evaluation of post hoc explanations: fusing fidelity, explainability and robustness

    [https://arxiv.org/abs/2612.46405](https://arxiv.org/abs/2612.46405)

    该论文提出了一种融合忠实性、可解释性与鲁棒性三项标准的事后解释多准则评估框架，借助排名曲线下面积指标和马科维茨式的均值-方差有效前沿来系统比较各解释方法在不同权重下的优劣，并应用于欧盟AI法案高风险场景下的信用评分任务。

    

    事后解释方法通常基于单一标准进行比较，该标准无需真实标签即可计算，然而在某一标准上表现最好的方法往往在另一标准上并非最佳。我们提出了一种多标准评估方法，在一个基于排名的统一尺度上衡量解释对真实解释的忠实性、可解释性和鲁棒性，即排名梯度曲线下面积（AURGA、AURGE 和 AURGR），并借鉴马科维茨投资组合理论，通过均值-方差有效前沿来比较三个标准的所有加权组合。该前沿能够显示，对于用户可能选择的任意权重，哪些方法值得考虑、哪些方法处于被支配的劣势地位，而已知的真实答案则揭示了那些不依赖真实标签的标准实际上在奖励什么。我们将该方法应用于信用评分——这是欧盟《人工智能法案》下的一种高风险应用场景。具有相关预测变量、相似特征、非线性效应和交互作用的模拟贷款组合提供了精确的真实解释；从评分卡到梯度提升的六个模型……（原文摘要在此处截断）

    arXiv:2612.46405v1 Announce Type: cross  Abstract: Post hoc explanation methods are usually compared on a single criterion that needs no ground truth, yet the method that looks best on one criterion is often not the best on another. We propose a multi-criteria evaluation that measures fidelity to the true explanation, explainability and robustness on one rank-based scale, as areas under rank graduation curves (AURGA, AURGE and AURGR), and compares all weightings of the three criteria with a mean-variance efficient frontier, as in Markowitz portfolio theory. The frontier shows, for any weighting a user may choose, which methods are worth considering and which are dominated, and a known truth shows what the truth-free criteria actually reward. We apply the approach to credit scoring, a high-risk use under the EU AI Act. Simulated loan portfolios with correlated predictors, look-alike features, nonlinear effects and interactions provide exact explanations; six models, from scorecards to g
    
[^36]: 基于局部扰动的非参数最小二乘估计量的上确界范数收敛速率

    Sup-norm convergence rates of nonparametric least squares estimators via local perturbations

    [https://arxiv.org/abs/2612.09358](https://arxiv.org/abs/2612.09358)

    本文通过局部扰动分析提出了一个统一的收敛理论，为缺乏封闭形式解的非参数最小二乘估计量（如神经网络类）建立了上确界范数收敛速率，回应了协变量偏移和对抗攻击下鲁棒性分析的需求。

    

    最小二乘估计量（LSE）及其正则化版本在统计学和机器学习中有着悠久的历史。LSE的L2收敛理论已经发展得相当完善。近年来，在统计学和机器学习的若干安全关键应用领域中，人们迫切需要在常规L2损失之外评估LSE的性能。特别是，上确界范数收敛近来重新受到关注，因为已有研究表明它与协变量偏移和对抗攻击下的鲁棒性密切相关。然而，现有的上确界范数收敛结果主要集中于几种需要显式表达式的特定LSE。驱动LSE上确界范数收敛的共同机制是什么，尤其是在神经网络类等非参数设置中（此时LSE通常不具有封闭形式），目前仍不得而知。在本文中，我们为非参数（最小二乘估计量）建立了一个统一的收敛理论……（原文摘要至此被截断）

    arXiv:2612.09358v1 Announce Type: cross  Abstract: The least squares estimator (LSE) and its regularized version have a long history in statistics and machine learning. The $L_2$ convergence theory of LSEs has been well developed. Recently, in several safety-critical application areas of statistics and machine learning, there has been an urgent need to assess the performance of LSEs beyond the usual $L_2$ loss. In particular, sup-norm convergence has recently seen a resurgence of interest, as it has been shown to be closely related to robustness under covariate shift and adversarial attacks. However, existing sup-norm convergence results mainly focus on several specific LSEs for which an explicit expression is required. It remains unknown what common mechanism drives the sup-norm convergence of LSEs, especially in nonparametric settings such as neural network classes, where the LSEs typically do not have a closed form.   In this paper, we develop a unified convergence theory for nonpar
    
[^37]: 多元局部平稳时间序列的结构逼近及其在多通道脑电癫痫检测中的应用

    Structural Approximations for Multivariate Locally Stationary Time Series with Applications to Seizure Detection in Multichannel EEG

    [https://arxiv.org/abs/2612.02763](https://arxiv.org/abs/2612.02763)

    本文证明了一般的多元局部平稳过程可由系数平滑变化的时变VAR模型逼近，并据此构造判别性分类特征，用于解决标签稀缺、类别不均衡条件下的多通道脑电癫痫检测问题。

    

    在多通道头皮脑电图（EEG）中区分癫痫发作与非发作事件，需要能够捕捉通道内部及通道之间关系演变的方法。这些关系可能在很短的时间区间内发生变化，同时有标签事件数量有限且类别样本不均衡，这进一步增加了分类的难度。受该问题的启发，我们开发了一个将多元时间序列逼近、系数估计和基于特征的分类联系起来的框架。我们首先证明了一类一般的多元局部平稳过程可以被具有平滑变化系数矩阵的时变向量自回归（VAR）模型所逼近，且其滞后阶数随序列长度呈对数增长。随后，我们为VAR系数矩阵开发了基于筛的估计量，并证明了其一致性。基于这些结果，我们构建了能够概括时间变化的判别性分类特征……

    arXiv:2612.02763v1 Announce Type: cross  Abstract: Distinguishing seizure from non-seizure events in multichannel scalp electroencephalography (EEG) requires methods that capture evolving relationships within and across channels. These relationships can change over short intervals, while limited labeled events and unequal class sizes complicate classification. Motivated by this problem, we develop a framework that connects multivariate time series approximation, coefficient estimation, and feature-based classification. We first establish that a general class of multivariate locally stationary processes admits a time-varying vector autoregressive (VAR) approximation with smoothly varying coefficient matrices and a lag order that grows logarithmically with the series length. We then develop sieve-based estimators for the VAR coefficient matrices and establish their consistency. Building on these results, we construct discriminative classification features that summarize temporal changes 
    
[^38]: 超越岭回归的谱正则化

    Spectral Regularization Beyond Ridge Regression

    [https://arxiv.org/abs/2611.30440](https://arxiv.org/abs/2611.30440)

    本文提出包含岭回归与迭代Tikhonov正则化的双参数谱正则化族“包容岭回归”，精确刻画其有限样本风险，证明神谕调优的岭回归在该族中通常次优，并给出高阶估计量与指数极限滤波器严格优于岭回归的明确条件。

    

    我们研究了包容岭回归，这是一个双参数谱正则化族，其中同时包含岭回归和迭代Tikhonov正则化。我们推导了其精确的有限样本系数风险，并建立了在岭回归基线附近增大或减小额外滤波器形状参数以局部降低风险的充分必要条件。我们证明，经神谕调优的岭回归在IR族中通常是次优的。在惩罚强度与滤波器阶数同时发散的情形下，我们证明当二者的比值收敛于一个正的有限常数时，恰好存在非退化的谱极限，从而得到连续的指数滤波器。沿着固定有效尺度的路径，我们还得到了精确的风险差异比较，并给出了明确的充分条件，使得高阶估计量与指数极限滤波器均严格优于经神谕调优的岭回归。在此区域内，IR逐渐变得……

    arXiv:2611.30440v1 Announce Type: cross  Abstract: We study Inclusive Ridge (IR), a two-parameter spectral regularization family that contains ridge regression as well as iterated Tikhonov regularization. We derive its exact finite-sample coefficient risk and establish necessary and sufficient conditions for increasing or decreasing the additional filter-shape parameter around the ridge baseline to locally lower risk. We show that oracle-tuned ridge is generically suboptimal within the IR family. Under joint divergence of the penalty and filter order, we show that a nondegenerate spectral limit exists precisely when their ratio converges to a positive finite constant, yielding a continuous exponential filter. Along the fixed effective-scale path, we also obtain an exact risk-difference comparison and explicit sufficient conditions under which both higher-order estimators and the exponential limiting filter strictly outperform oracle-tuned ridge. In this regime, IR becomes progressively
    
[^39]: 混杂条件下由定向协方差变化获得的共同DAG支持

    Common-DAG Support from Targeted Covariance Changes under Confounding

    [https://arxiv.org/abs/2611.15052](https://arxiv.org/abs/2611.15052)

    该论文在具有相关干扰（混杂）的线性无环网络中刻画了通过定向方差干预将必要因果连接与间接路径区分开来的条件，证明对入射效应设置有限上界即可使所有必要连接可识别，并提出了基于协方差子式的有限样本高斯检验方法。

    

    一条因果连接可以存在于每一个与实验相匹配的网络中，却在任意样本量下都无法与间接路径区分开来。我们在带有相关干扰项的线性无环网络中刻画了这一差距。假设每个信息性干预都会改变目标变量的方差：在系数不受限制的情况下，一条必要连接恰好当除结果变量之外的所有未被干预变量都必须位于其下游时才可区分；而对入射效应施加有限上界则使每条必要连接均可区分。在九种已知拓扑结构、单位系数和纯方差移变设定下的620条边上，精确识别平均需要4.96个干预目标；统计分离在系数不受限制时需要46.60个，而在入射增益上限为7时仅需4.96个。我们推导了基于协方差子式的有限样本高斯检验，并展示了如何解决干扰项相关性变化的问题。轻隧道测量示例说明了……（原文摘要在此处截断）

    arXiv:2611.15052v2 Announce Type: replace-cross  Abstract: A causal link can occur in every network matching an experiment yet remain indistinguishable from indirect paths at any sample size. We characterize this gap in linear acyclic networks with correlated disturbances. Suppose each informative intervention changes the target variance. With unrestricted coefficients a necessary link is distinguishable exactly when all untargeted variables except the outcome must lie downstream of it. A finite bound on incoming effects makes every necessary link distinguishable. Across 620 edges on nine known topologies with unit coefficients and pure variance shifts, exact identification required 4.96 targets on average. Statistical separation required 46.60 with unrestricted coefficients and 4.96 with an incoming gain limit of seven. We derive finite-sample Gaussian tests using covariance minors and show how changes in disturbance correlations can be resolved. Light-tunnel measurements illustrate h
    
[^40]: 隐藏的尾部：在选择性标签下认证尾部风险声明

    Hidden Tails: Certifying Tail-Risk Claims under Selective Labels

    [https://arxiv.org/abs/2611.12713](https://arxiv.org/abs/2611.12713)

    该论文提出了一种在“选择性标签”（即只能观察到被接受者的结果）情形下，通过设定被拒绝者与相似已接受者之间的结果差异范围来认证预测模型尾部风险上界的方法，并证明了看似最安全的模型可能实际上最不安全。

    

    预测模型如今被用于辅助决策，例如决定谁可以获得贷款、接受手术或获得保释。这样的模型可能在我们每次检验它时都是正确的，但对大多数人却是错误的，而没有人会注意到这一点，因为我们通常只能观察到那些获得贷款或手术的人的结果。看起来最安全的模型会不会反而是最不安全的？我们证明了这确实可能发生，而且收集更多此类数据也无法揭示这一问题。但如果我们能够说明被拒绝者可能比相似的已接受者表现得更好或更差的程度，我们就可以计算出模型最坏错误可能有多大（即其尾部风险）。该方法适用于任何具有“是/否”二值结果的模型，并且在相同信息条件下没有其他方法能表现得更好。在部分缺失结果仍可查询的情况下，只需获取一小部分样本即可消除大部分不确定性，并且我们展示了应该查询哪些样本。我们通过对三个模型和39万份贷款申请的估计展示了这一悖论：在已批准贷款上测试时看起来最安全的模型……（原文摘要到此截断）

    arXiv:2611.12713v2 Announce Type: replace-cross  Abstract: Predictive models now help make decisions such as who receives a loan, an operation or bail. Such a model can be right every time we check it, yet wrong about most people. Nobody notices, because we usually see only what happens to those who receive the loan or operation. Could the model that looks safest be the least safe? Here, we show that it can, and that more such data cannot reveal it. But we can calculate how large a model's worst errors could be (its tail risk) if we state how much better or worse rejected people may do than similar accepted ones. This works for any kind of model with yes-or-no outcomes, and no other method does better with the same information. Where missing outcomes can still be found, a small share can remove most of the uncertainty, and we show which ones to look up. Our estimates show this paradox for three models and 390,000 loan applications: the model that looked safest when tested on granted lo
    
[^41]: Fisher-Glass学习：分类界与子群体审计

    Fisher-Glass Learning: Classification Bounds and Subpopulation Audits

    [https://arxiv.org/abs/2611.12702](https://arxiv.org/abs/2611.12702)

    该论文提出Fisher-Glass学习框架，通过从任务Fisher信息中剔除背景可解释的成分来量化数据对物体本身的真实信息量，并给出对几乎所有子群体成立、且加入少量“物体与背景分离”样本后可覆盖全部子群体的分类界，从而实现对分类器各子群体学习质量的有效审计。

    

    分类器被训练去识别物体，但它们往往学到的是与物体相伴的东西。模型可以通过背景来区分奶牛和骆驼，因为大多数奶牛站在牧场上，而大多数骆驼在沙漠中。只要两者总是同时出现，准确率就无法反映模型真正学到了什么，而增加更多这样的样本也无济于事。在本文中，我们展示了如何测量数据对物体本身所表达的信息。我们提取关于任务的Fisher信息，并剔除所有背景同样能够解释的成分。剩余的部分决定了样本的价值，因此无论采用何种学习方法，一个庞大的数据集所能教给模型的内容可能并不比一个小得多的数据集多。我们可以为几乎每一组样本保证这种信息的最小值，并且通过加入少量物体与背景分离的样本，可以为所有组别保证这一最小值。在图像分类器中，一组预先挑选出的具有高准确率的图像……（原文摘要在此处被截断）

    arXiv:2611.12702v2 Announce Type: replace  Abstract: Classifiers are trained to recognize an object, but they often learn what accompanies it. A model can tell cows from camels by the background, since most cows stand on pastures and most camels in deserts. As long as the two go together, accuracy does not show what the model has learned, and more such examples do not help. Here, we show how to measure what the data say about the object itself. We take the Fisher information about the task and remove everything that the background could explain equally well. What remains decides how much the examples are worth, so that a large data set can teach no more than a much smaller one, whichever learning method is used. We can guarantee a minimum of this information for nearly every group of examples, and for all groups by adding a small share of examples in which object and background come apart. In image classifiers, one group of images with high accuracy, selected in advance because only a 
    
[^42]: LinMix：将数据混合视为线性域归因

    LinMix: Data Mixing as Linear Domain Attribution

    [https://arxiv.org/abs/2610.37390](https://arxiv.org/abs/2610.37390)

    LinMix将数据混合建模为线性域归因问题，通过对带顶点约束的单纯形进行无超参数的顶点采样使各领域效应去相关，从而用可解释的线性模型系数直接读出每个领域对模型性能的贡献。

    

    语言模型的性能在很大程度上取决于预训练数据语料库中各领域数据的混合比例。流行的数据混合方法通过在随机混合的数据上训练许多小型代理模型，再拟合一个回归模型来从混合比例预测性能，从而选择这些领域权重。我们将这一做法视为一个领域归因问题，其中回归衡量每个领域对目标指标的贡献。从这一视角看，对代理数据混合进行标准的狄利克雷采样是一种糟糕的回归设计：它需要调参，且无法支持对数百个领域进行线性拟合。基于经典的最优实验设计，我们提出LinMix，它在带顶点约束的单纯形顶点处采样混合，使每个领域要么达到其上限，要么完全缺失。这种无超参数的顶点采样使各领域的效应去相关，从而得到一个可解释的线性模型，其系数即为各领域的归因。最优混合……（摘要在此处截断）

    arXiv:2610.37390v1 Announce Type: cross  Abstract: Language model performance depends strongly on the mixture of domains in the pretraining data corpus. Popular data mixing methods select these domain weights by training many small proxy models on random mixes and then fitting a regression model to predict performance from the mix. We recognize this practice as a domain attribution problem, where the regression measures each domain's contribution to the target metric. Through this lens, the standard Dirichlet sampling of proxy data mixes is a poor regression design that requires tuning and cannot support a linear fit for hundreds of domains. Building on classical optimal experimental design, we introduce LinMix, which samples mixes at the vertices of the capped simplex so that each domain is at its cap or absent. This hyperparameter-free vertex sampling decorrelates domain effects, enabling an interpretable linear model whose coefficients are the domain attributions. The optimal mix gi
    
[^43]: 去噪隐式变分推断

    Denoising Implicit Variational Inference

    [https://arxiv.org/abs/2610.24509](https://arxiv.org/abs/2610.24509)

    提出去噪隐式变分推断（DIVI），通过去噪分数匹配直接学习半隐式分布的边际分数，以分数网络评估取代内部反向条件采样，从而更高效稳定地优化ELBO。

    

    半隐式变分推断扩展了变分族的表示能力，但优化证据下界（ELBO）仍然具有挑战性，因为半隐式分布的边际分数通常是难以处理的。无偏隐式变分推断（UIVI）及相关方法通过重参数化的ELBO梯度来解决这一困难，但现有方法通过反向条件采样或近似来间接估计所需的分数，这在计算上可能代价高昂且不稳定。我们提出了去噪隐式变分推断（DIVI），它通过去噪分数匹配直接学习边际分数。学习到的分数作为路径式ELBO梯度中的插件估计器，用分数网络评估取代了内部反向条件采样。我们将DIVI分析为不精确的随机梯度上升，并在给定假设下表明……（摘要在此处被截断）

    arXiv:2610.24509v2 Announce Type: replace-cross  Abstract: Semi-implicit variational inference (SIVI) expands the representational capacity of variational families, but optimizing the Evidence Lower Bound (ELBO) remains challenging because the marginal score of the semi-implicit distribution is generally intractable. Unbiased Implicit Variational Inference (UIVI) and related methods address this difficulty through reparameterized ELBO gradients, but existing approaches estimate the required score indirectly through reverse-conditional sampling or approximation, which can be computationally costly and unstable. We propose Denoising Implicit Variational Inference (DIVI), which learns the marginal score directly via denoising score matching. The learned score is used as a plug-in estimator in the pathwise ELBO gradient, replacing inner reverse-conditional sampling with a score-network evaluation. We analyze DIVI as inexact stochastic gradient ascent and show, under stated assumptions, tha
    
[^44]: 基于分类方法估计归一化常数的有限样本界

    Finite-Sample Bounds for Estimating Normalizing Constants by Classification

    [https://arxiv.org/abs/2610.17403](https://arxiv.org/abs/2610.17403)

    本文针对通过逻辑回归分类估计归一化常数 log Z 的方法，给出了由重叠计数 NH 决定的有限样本高概率误差界和无矩条件保证，并刻画了其渐近正态性。

    

    为了估计一个密度的归一化常数 $Z$，可以从该密度和一个已知密度中抽取样本，拟合一个逻辑回归来区分这两个样本，并从截距中读出 $\log Z$。这一方法等价于最优桥式采样、Bennett 接受率比、已知噪声的噪声对比估计，以及针对 $K$ 个分布情形的 MBAR。其大样本方差是经典结果，但在任意样本量下，两组样本都可能被完全分开，此时估计值会变成 $0$ 或 $\infty$。我们证明其有限样本误差由重叠计数 $NH$ 控制，该计数介于贝叶斯分类器误判的 $N$ 个抽样的期望数量的一半与一倍之间。当 $NH\ge16\log(2/\delta)$ 时，则以至少 $1-\delta$ 的概率有 $|\log\hat Z-\log Z|\le2\{\log(2/\delta)/(NH)\}^{1/2}$，且无需对密度比施加任何矩条件。此外，标准化误差在 Kolmogorov 距离下与正态分布的偏离不超过 $3.1\{NH(1-I)\}^{-1/2}$……

    arXiv:2610.17403v2 Announce Type: cross  Abstract: To estimate the normalizing constant $Z$ of a density, one can draw from it and from a known density, fit a logistic regression that tells the two samples apart, and read $\log Z$ off the intercept. This is optimal bridge sampling, Bennett's acceptance ratio, noise-contrastive estimation with known noise and, for $K$ distributions, MBAR. Its large-sample variance is classical, but at every sample size the two samples can be perfectly separated, and the estimate is then $0$ or $\infty$. We show that its finite-sample error is governed by the overlap count $NH$, which is between one half and one times the expected number of the $N$ draws that the Bayes classifier mislabels. If $NH\ge16\log(2/\delta)$, then $|\log\hat Z-\log Z|\le2\{\log(2/\delta)/(NH)\}^{1/2}$ with probability at least $1-\delta$, without moment conditions on the density ratio. The standardized error is within $3.1\{NH(1-I)\}^{-1/2}$ of normal in Kolmogorov distance, whe
    
[^45]: 超越经验支撑：基于Sinkhorn最优传输的结构化离群点生成

    Beyond Empirical Support: Structured Outlier Generation via Sinkhorn Optimal Transport

    [https://arxiv.org/abs/2609.31470](https://arxiv.org/abs/2609.31470)

    该论文提出SBOG框架，将Sinkhorn最优传输几何与分布鲁棒边界建模相结合，在潜空间中结构化地生成弱支撑边界区域的离群点，从而更有效地评估和提升机器学习系统应对分布偏移的鲁棒性。

    

    离群点对于评估和提升机器学习系统的鲁棒性至关重要，尤其是当未来分布可能与历史训练数据存在显著差异时。在高风险应用中，鲁棒性往往依赖于有限数据集无法捕捉的罕见案例，这使得简单的重采样或扰动方法不足以用于压力测试场景的生成。现有的离群点合成方法通常依赖于稀疏邻域、低支撑潜空间区域或分类器边界穿越，这些方法可能是启发式的、不稳定的，并且与特定的模态或架构绑定。因此，我们提出了Sinkhorn边界离群点生成（SBOG），这是一个结构化的潜空间离群点生成框架，它将Sinkhorn最优传输几何与分布鲁棒边界建模相结合。由Sinkhorn诱导的支撑代价引导采样器朝向弱支撑的边界区域，同时语义约束（摘要原文在此处截断）

    arXiv:2609.31470v1 Announce Type: new  Abstract: Outliers are essential for evaluating and improving the robustness of machine learning systems, especially when future distributions may differ significantly from historical training data. In high-stakes applications, robustness often depends on rare cases that finite datasets fail to capture, making simple resampling or perturbation insufficient for stress scenario generation. Existing outlier synthesis methods typically rely on sparse neighborhoods, low support latent regions, or classifier boundary crossings, which can be heuristic, unstable, and tied to specific modalities or architectures. We therefore propose Sinkhorn Boundary Outlier Generation (SBOG), a structured framework for latent-space outlier generation that couples Sinkhorn optimal transport geometry with distributionally robust boundary modeling. The resulting Sinkhorn-induced support cost guides the sampler toward weakly supported boundary regions, while semantic constra
    
[^46]: 高斯老虎机中的自适应随机矩阵：谱普适性与选择诱导的离群值

    Adaptive Random Matrices in Gaussian Bandits: Spectral Universality and Selection-Induced Outliers

    [https://arxiv.org/abs/2609.30321](https://arxiv.org/abs/2609.30321)

    该论文证明当臂数量的对数相对维度次线性时，高斯老虎机中任意自适应选择规则都不改变观测矩阵经验谱收敛于Marchenko-Pastur定律的极限行为，从而使贝叶斯后验不确定度和信息获取具有与策略无关的一阶极限，并在线性得分选择下给出精确的条件臂分布与Wishart型Gram矩阵刻画。

    

    自适应的臂选择会改变老虎机算法所收集观测值的分布，但未必改变其极限经验谱。我们研究了维度与观测数量成比例增长的高斯老虎机设计。我们提出一个定量耦合定理，将任意因果选择规则所生成的设计与独立高斯设计进行比较。若可用臂数量的对数相对于维度是次线性的，则经验谱分布收敛于Marchenko-Pastur定律，且该收敛在所有选择规则上一致成立。由此可知，高斯贝叶斯老虎机在后验均方不确定度、后验协方差平方以及信息获取方面具有与策略无关的一阶极限。对于线性得分选择规则，我们得到了精确的条件臂分布，并证明双臂选择在每一维度上都产生精确的Wishart型Gram矩阵，尽管其本身非零……

    arXiv:2609.30321v1 Announce Type: new  Abstract: Adaptive arm selection changes the distribution of the observations collected by a bandit algorithm, but it need not change their limiting empirical spectrum. We study Gaussian bandit designs in which the dimension and the number of observations grow proportionally. A quantitative coupling theorem compares the design generated by any causal selection rule with an independent Gaussian design. If the logarithm of the number of available arms is sublinear in the dimension, the empirical spectral distribution converges to the Marchenko-Pastur law, uniformly over the selection rule. Consequently, Gaussian Bayesian bandits have policy-independent first-order limits for posterior mean-square uncertainty, squared posterior covariance, and information acquisition. For linear-score selection, we obtain the exact conditional arm distribution and show that two-arm selection produces an exactly Wishart Gram matrix in every dimension, despite its nonz
    
[^47]: 高维高斯老虎机中的精确贝叶斯后悔与渐近最优性

    Exact Bayes Regret and Asymptotic Optimality in High-Dimensional Gaussian Bandits

    [https://arxiv.org/abs/2609.28718](https://arxiv.org/abs/2609.28718)

    本文研究时间范围与维度成比例的高维高斯贝叶斯线性老虎机，证明了归一化后验不确定性在所有因果策略上具有一致显式极限，由此推导出汤普森采样等策略的精确后悔曲线，并证明后验均值贪婪选择达到极限最优贝叶斯后悔，而汤普森采样的后悔严格更大。

    

    我们研究贝叶斯线性老虎机问题，其中参数服从各向同性高斯分布，候选臂为相互独立的高斯分布，奖励噪声为高斯噪声，且时间范围与维度成比例。归一化后的后验不确定性具有显式极限，且该极限在所有因果策略上一致。随后，利用高斯后验恒等式确定极限参数重叠，无需假设自适应递归的闭合性。这些结果为汤普森采样、后验均值贪婪选择以及一族缩放后验采样协方差的策略给出了精确的后悔曲线。归一化的实际累积后悔在L1范数下收敛，且在紧的比例时间区间上一致。一个策略一致的下界确定了极限最优贝叶斯后悔，并证明后验均值贪婪选择能够达到该下界。汤普森采样的领先后悔严格更大，其相对于贪婪选择的瞬时后悔比率……

    arXiv:2609.28718v1 Announce Type: cross  Abstract: We study Bayesian linear bandits with an isotropic Gaussian parameter, independent Gaussian candidate arms, and Gaussian reward noise when the horizon is proportional to the dimension. The normalized posterior uncertainty has an explicit limit that is uniform over all causal policies. Gaussian posterior identities then determine the limiting parameter overlaps without an assumed closure of the adaptive recursion. These results yield exact regret curves for Thompson sampling, posterior-mean greedy selection, and a family of policies that scale the posterior sampling covariance. The normalized realized cumulative regret converges in L1, uniformly on compact proportional-time intervals. A policy-uniform lower bound identifies the limiting optimal Bayes regret and proves that posterior-mean greedy selection attains it. Thompson sampling incurs a strictly larger leading regret; its instantaneous regret ratio relative to greedy selection lie
    
[^48]: 共形化速率自适应感知

    Conformalized Rate-Adaptive Sensing

    [https://arxiv.org/abs/2607.26887](https://arxiv.org/abs/2607.26887)

    该论文提出共形化速率自适应感知（CoRAS）方法，通过图像重建路径预测并共形校准目标停止时间，为每张图像自适应确定满足重建精度所需的采样或压缩速率，并提供了具有覆盖保证与采样率上界的理论保证。

    

    许多高分辨率成像系统都面临同一个根本问题：需要采集多少测量数据才能准确重建图像？我们提出了共形化速率自适应感知，这是一种为每张图像自适应选择采集或压缩速率的方法。随着测量的不断增加，模型会生成一系列重建图像，我们将其称为重建路径。CoRAS 利用该路径直至某个自适应决策时刻，为目标停止时间构建预测模型，该停止时间定义为重建误差首次达到目标的时刻。随后，它通过在反映图像复杂度的早期特征上进行匹配来校准该预测，在可交换性假设下为目标停止时间给出具有边际覆盖保证的上界。我们证明了以匹配特征为条件时覆盖率的下界，以及期望超额采样率的上界。

    arXiv:2607.26887v2 Announce Type: replace-cross  Abstract: Many high-resolution imaging systems face the same fundamental question: when have enough measurements been collected to reconstruct an image accurately? We develop Conformalized Rate-Adaptive Sensing (CoRAS), a method that adaptively chooses an acquisition or compression rate for each image. As measurements are added, the model produces a sequence of reconstructed images, which we call the reconstruction path. CoRAS uses this path up to an adaptive decision time to build a prediction model for the target stopping time, defined as the first time at which the reconstruction error meets the target. It then calibrates this prediction by matching images on early features that reflect their complexity, giving an upper bound on the target stopping time with marginal coverage under exchangeability. We prove a lower bound on coverage conditional on the matching features and an upper bound on the expected excess sampling rate. Variation
    
[^49]: 自动做市商中基于库存的执行与强化学习

    Inventory-Based Execution and Reinforcement Learning in Automated Market Makers

    [https://arxiv.org/abs/2607.10960](https://arxiv.org/abs/2607.10960)

    该论文提出了一种对未完成库存平方收费的单参数执行规则，在带动态费用的自动做市商大额订单执行中，相较线性收费在17种市场设置下平均降低7至20个基点的实现缺口，并在尾部风险（CVaR95）上于全部51种组合中优于等额分片策略。

    

    我们研究了在具有动态费用的自动做市商中执行大额订单的问题。在一个包含两个竞争资金池、费用敏感订单流和套利行为的模拟市场中，我们比较了简单规则与强化学习。我们提出了一种单参数规则，对尚未买入的库存的平方进行收费。该形式是从四个候选方案中选出的，可以解读为完成订单的近似成本。在17种市场设置中（每种均经过调优），在八种可能动作的设定下，相对于线性收费，该规则将平均实现缺口降低了7至20个基点。更细的交易规模与灵活的路由在基线情形下共同额外节省5至15个基点，但当交易者在每一步中最后行动时，等额分片反而具有最低的平均成本。当两者都针对均值与尾部成本的混合目标进行调优时，该规则在全部51种市场与行动顺序组合中都比等额分片具有更低的CVaR95，尽管并不总是优于线性收费。

    arXiv:2607.10960v2 Announce Type: replace  Abstract: We study the execution of large orders in automated market makers with dynamic fees. In a simulated market with two competing pools, fee-sensitive order flow, and arbitrage, we compare simple rules with reinforcement learning. We propose a one-parameter rule that charges for the square of the inventory not yet bought. Its form was selected among four candidates and can be read as an approximate cost of completing the order. With eight possible actions, it lowers mean implementation shortfall by 7 to 20 basis points relative to a linear charge across 17 market settings, both tuned in each. Finer trade sizes and flexible routing jointly save a further 5 to 15 basis points at baseline, but equal slices then have the lowest mean when the trader acts last in each step. When both are tuned for a mix of mean and tail cost, the rule has a lower CVaR95 than equal slices in all 51 combinations of market and ordering, though not always than a l
    
[^50]: 通过分数函数连接数据驱动先验以进行后验采样——比较综述与实验研究

    Bridging data-driven priors via the score function for posterior sampling -- Comparative review and experimental study

    [https://arxiv.org/abs/2606.14800](https://arxiv.org/abs/2606.14800)

    本文通过分数函数将贝叶斯逆问题中多种数据驱动先验（去噪正则化、归一化流先验、分数生成模型和凸脊正则化器）统一到同一框架下，使它们能够集成到同一后验采样算法中，并在图像修复、超分辨率及地质图像恢复任务中验证了其有效性。

    

    本文综述了贝叶斯逆问题中常用的多种流行的数据驱动先验如何通过其各自的分数函数得以统一。通过在这一共同视角下构建这些先验，我们表明它们可以直接且有效地集成到最近提出的一种采样算法中。通过考察几种数据驱动先验，即去噪正则化、基于归一化流的先验、基于分数的生成模型以及凸脊正则化器，展示了这一共同框架的适用性。针对这四种特定先验，在图像修复和单幅图像超分辨率任务中评估了该方法的性能。这些结果以及在地质场景下采集的真实图像恢复中获得的结果都证明了该方法的高效性。这一统一框架被证明足够通用，能够处理后验分布……

    arXiv:2606.14800v2 Announce Type: replace-cross  Abstract: This paper reviews how a diverse set of popular data-driven priors commonly used in Bayesian inverse problems can be unified through their respective score functions. By framing these priors under this common perspective, we show that they can benefit from their straightforward and effective integration into a recently proposed sampling algorithm. The applicability of this common framework is illustrated by considering several data-driven priors, namely regularization-by-denoising, normalizing flow-based priors, score-based generative models, and convex-ridge regularizers. For these four particular priors, the performance of the method is evaluated when conducting image inpainting and single image super-resolution. These results, as well as those obtained when restoring real images acquired in a geological context, demonstrate the efficiency of the method. This unified framework proves versatile enough to handle posterior distr
    
[^51]: 面向上下文LLM级联的在线潘多拉魔盒

    Online Pandora's Box for Contextual LLM Cascading

    [https://arxiv.org/abs/2606.07392](https://arxiv.org/abs/2606.07392)

    该论文提出了一种在线上下文潘多拉魔盒模型，用于LLM级联中的自适应查询和选择，通过直接建模预留索引而非完整分布，以应对输出介导的反馈结构。

    

    arXiv:2606.07392v2 公告类型：替换交叉  摘要：受大型语言模型（LLM）级联的启发，我们提出了一种在线上下文潘多拉魔盒模型，用于自适应查询和选择LLM API。在每个周期中，决策者观察一个请求上下文，并面临一个两阶段决策问题。在查询阶段，决策者依次查询API，每次查询会揭示一个生成的输出，并且决策者会产生（依赖于输出的）成本。在选择阶段，决策者选择一个生成的输出进行部署，并且只观察到所部署输出的下游奖励。这种输出介导的反馈结构不同于经典的在线上下文潘多拉魔盒模型，在后者中，打开一个盒子会直接揭示其奖励。我们不是估计每个API的完整条件输出和成本分布，而是直接建模预留索引，并为查询阶段开发一种学习方法。具体来说，我们施加一个参数化假设...

    arXiv:2606.07392v2 Announce Type: replace-cross  Abstract: Motivated by Large Language Model (LLM) cascading, we propose an online contextual Pandora's Box model for adaptively querying and selecting LLM APIs. In each period, a decision-maker observes a request context and faces a two-phase decision problem. In the query phase, the decision-maker sequentially queries APIs, where each query reveals a generated output and the decision-maker incurs an (output-dependent) cost. In the selection phase, the decision-maker selects one of the generated outputs to deploy and observes only the downstream reward of the deployed output. This output-mediated feedback structure differs from classical online contextual Pandora's Box models, in which opening a box directly reveals its reward.   Rather than estimating the full conditional output and cost distributions of each API, we directly model the reservation index and develop a learning approach for the query phase. Specifically, we impose a param
    
[^52]: 基于任意时点有效推断修正在线决策树的分裂选择

    Correcting Split Selection in Online Decision Trees via Anytime-Valid Inference

    [https://arxiv.org/abs/2605.31239](https://arxiv.org/abs/2605.31239)

    本文提出基于任意时点有效推断的方法来修正在线决策树的分裂选择，解决了传统霍夫丁树因使用数据依赖停止规则而导致固定样本统计保证失效、错误分裂概率可能趋近于1的问题，实现了在任意数据流（包括非平稳场景）下对错误分裂概率的有效控制。

    

    基于装袋的集成方法，尤其是自适应随机森林，是从数据流中学习时表现最强的方法之一。这些方法的共同点在于它们都依赖霍夫丁树作为基学习器——霍夫丁树通过使用集中不等式检验某个候选分裂是否显著优于其他备选方案，从而增量式地构建决策树。尽管这些方法在实证上取得了成功，但大多数现有变体缺乏有效的统计保证：它们的分析依赖于固定样本的集中界，而分裂决策却采用数据依赖的停止规则来做出，这使得上述统计保证失效，并可能使错误分裂的概率趋近于1。我们提出了一种基于任意时点有效推断的原理性替代方法。我们的方法提供：（i）在任意数据流（包括非平稳场景）下对错误分裂的任意时点有效控制；（ii）在预设条件下的有限承诺时间（摘要在此处被截断）。

    arXiv:2605.31239v2 Announce Type: replace-cross  Abstract: Bagging-based ensembles, most notably Adaptive Random Forests, are among the strongest performers for learning from data streams. A common denominator across these methods is their reliance on Hoeffding Trees as base learners, which grow decision trees incrementally by testing whether a candidate split is significantly better than its alternatives using concentration inequalities. Despite their empirical success, most existing variants lack valid statistical guarantees. Their analyses rely on fixed-sample concentration bounds, while split decisions are made using data-dependent stopping rules, which invalidates these guarantees and can drive the probability of incorrect splits to one. We introduce a principled alternative based on \emph{anytime-valid inference}. Our method provides: (i) anytime-valid control of false splits under arbitrary data streams, including non-stationary settings; (ii) finite commitment time under a pred
    
[^53]: TopoNTK：高阶学习的神经正切核理论

    TopoNTK: A Neural Tangent Kernel Theory of Higher-Order Learning

    [https://arxiv.org/abs/2605.01110](https://arxiv.org/abs/2605.01110)

    该论文提出了首个面向单纯形神经网络边信号的神经正切核理论TopoNTK，精确刻画了高阶交互如何影响训练稳定性与预测误差，并据此推导出一种直接优化可约简预测误差的新型损失函数。

    

    高阶相互作用在现实世界的网络中无处不在，然而人们对它们如何影响学习却知之甚少。我们提出了拓扑神经正切核，据我们所知，这是首个针对在边信号上运行的单纯形神经网络的神经正切核。我们证明，即使两个网络能够表示同一个目标，仅添加一个三角形也可能消除从观测到的边中学习的能力，并从根本上改变训练稳定性随网络宽度变化的缩放方式。有趣的是，对于由高阶相互作用生成的信号，我们可以在不观测任何缺失标签的情况下，精确计算出从零开始第一步归一化核步骤后预测误差的改进。我们进一步量化了在收敛时引入不必要交互的精确代价，并推导出一种直接优化可约简预测误差的新型损失函数。在五个真实世界网络上，保留已记录的高阶交互……

    arXiv:2605.01110v2 Announce Type: replace  Abstract: Higher-order interactions are ubiquitous in real-world networks, yet little is known about how they influence learning. We introduce the Topological Neural Tangent Kernel (TopoNTK), to our knowledge the first neural tangent kernel for simplicial neural networks operating on edge signals. We show that even when two networks can represent the same target, adding a single triangle can eliminate the ability to learn from observed edges and fundamentally alter how training stability scales with network width. Interestingly, for signals generated by higher-order interactions, we can compute the exact improvement in prediction error after the first normalized kernel step from zero without observing any missing labels. We further quantify the exact cost of introducing unnecessary interactions at convergence and derive a novel loss that directly optimizes the reducible prediction error. Across five real-world networks, preserving recorded hig
    
[^54]: 组合性问题何时可以从可验证奖励中学习？

    When Are Compositional Problems Learnable from Verifiable Rewards?

    [https://arxiv.org/abs/2602.07992](https://arxiv.org/abs/2602.07992)

    论文提出“任务优势比率”这一任务与模型的联合属性，证明它决定了自回归模型能否仅凭可验证的结果奖励（RLVR）高效学习组合性任务——优势存在时学习高效，缺失时则可能收敛到次优组合。

    

    许多问题本质上具有组合性：解决它们需要一系列中间决策，这些决策共同决定了最终答案。一个核心问题是，这种组合结构何时能够仅凭结果层面的反馈学习得到，即在没有中间步骤监督的情况下。我们针对使用可验证奖励的强化学习（RLVR）训练的自回归模型来研究这一问题。我们提出了“任务优势比率”这一概念，它是任务与模型的联合属性，用于衡量中间决策是否在得出正确的最终解决方案方面具有优势。我们证明该比率决定了所研究场景下的可学习性：当优势存在时，RLVR 能够高效地学习目标组合；而当优势缺失时，训练可能收敛到次优的组合。我们进一步表明，所需的优势在若干结构化问题中会自然产生，但可能关键性地依赖于（原文摘要在此处截断）。

    arXiv:2602.07992v2 Announce Type: replace  Abstract: Many problems are inherently compositional: solving them requires a sequence of intermediate decisions that jointly determine the final answer. A central question is when such a compositional structure can be learned from outcome-level feedback alone, where supervision of the intermediate steps is unavailable. We study this question for autoregressive models trained using reinforcement learning with verifiable rewards (RLVR). We identify the task-advantage ratio, a joint property of the task and the model, which measures whether intermediate decisions present an advantage in reaching a correct final solution. We show that this ratio governs learnability in our setting: when the advantage is present, RLVR efficiently learns the target composition, while when it is absent, training can converge to suboptimal compositions. We further show that the required advantage arises naturally in several structured problems, but may depend critica
    
[^55]: 可引出性质的高效交换多重校准

    Efficient Swap Multicalibration of Elicitable Properties

    [https://arxiv.org/abs/2511.04907](https://arxiv.org/abs/2511.04907)

    本文将多重校准推广到交换多重校准，针对可引出性质在在线设置下提出了高效的算法，改进了先前低效算法所达到的 √T ℓ2-多重校准误差。

    

    多重校准 [HJKRR18] 是一种算法公平性的视角，它要求预测器的预测在以预测值自身以及属于一个可能相互重叠的人群子群集合为条件时是正确的。[NR23] 的工作建立了任意性质 Γ（例如均值或中位数）的多重校准与性质引出之间令人惊讶的联系：一个性质 Γ 能够被多重校准，当且仅当它是可引出的，其中可引出性是指一个分布的真实性质值可以通过在该分布上求解回归问题来获得。在在线设置中，[NR23] 提出了一个低效的算法，在预测者与对手经过 T 轮交互之后，对于一个由群成员函数构成的假设类和可引出性质 Γ，能够实现 √T 的 ℓ2-多重校准误差。在本文中，我们将多重校准推广到……（注：提供的摘要在此处被截断，后半部分内容缺失）

    arXiv:2511.04907v2 Announce Type: replace  Abstract: Multicalibration [HJKRR18] is an algorithmic fairness perspective that demands that the predictions of a predictor are correct conditional on themselves and membership in a collection of potentially overlapping subgroups of a population. The work of [NR23] established a surprising connection between multicalibration for an arbitrary property $\Gamma$ (e.g., mean or median) and property elicitation: a property $\Gamma$ can be multicalibrated if and only if it is elicitable, where elicitability is the notion that the true property value of a distribution can be obtained by solving a regression problem over the distribution. In the online setting, [NR23] proposed an inefficient algorithm that achieves $\sqrt T$ $\ell_2$-multicalibration error for a hypothesis class of group membership functions and an elicitable property $\Gamma$, after $T$ rounds of interaction between a forecaster and adversary.   In this paper, we generalize multical
    
[^56]: 基于神经网络的协变量调整ROC分析用于生物标志物评估

    Covariate-Adjusted ROC Analysis Using Neural Networks for Biomarker Evaluation

    [https://arxiv.org/abs/2510.14494](https://arxiv.org/abs/2510.14494)

    本文提出了一种基于神经网络的协变量调整ROC分析灵活框架，能够捕捉生物标志物与协变量之间复杂的非线性关联，实现生物标志物判别能力的个体化评估。

    

    受试者工作特征（ROC）曲线及其汇总指标曲线下面积（AUC）是生物医学研究中评估生物标志物判别能力的成熟工具。与传统ROC分析相比，协变量调整的ROC方法能够对生物标志物的判别能力进行个体化评估。然而，尽管机器学习方法具有捕捉生物标志物与协变量之间复杂非线性统计关联的潜力，但将其整合到该框架中的研究仍相对匮乏。本文提出了一种基于神经网络的协变量调整ROC分析的灵活框架。我们通过在不同生物标志物、协变量和参考人群依赖结构下的大量模拟研究，考察了所提方法的有限样本性能，并进一步通过一项临床应用说明其实际效用。

    arXiv:2510.14494v2 Announce Type: replace-cross  Abstract: The receiver operating characteristic (ROC) curve and its summary measure, the area under the curve (AUC), are well-established tools for evaluating the discriminative ability of biomarkers in biomedical research. Compared with traditional ROC analysis, covariate-adjusted ROC methods enable individualized assessment of biomarker discrimination. However, the integration of machine learning approaches into this framework remains relatively unexplored, despite their potential to capture complex and nonlinear statistical associations between biomarkers and covariates. In this paper, we propose a flexible framework for neural network-based covariate-adjusted ROC analysis. We investigate the finite-sample performance of the proposed methodology through extensive simulation studies under varying dependence structures among biomarkers, covariates, and reference populations. We further illustrate its practical utility through a clinical
    
[^57]: 轻量级问题信息驱动的深度算子网络定制

    Lightweight Problem-Informed Customization of Deep Operator Networks

    [https://arxiv.org/abs/2509.01679](https://arxiv.org/abs/2509.01679)

    本文提出一种轻量级的问题信息驱动定制方法，通过对DeepONet分支-主干网络的信息输入位置进行小幅针对性修改，在保留原始架构简洁性的同时提升偏微分方程算子学习的性能。

    

    算子学习模型为逼近偏微分方程（PDE）的解算子提供了灵活、通用的框架。与此同时，具体的控制方程往往包含可以直接用于模型设计的数学或物理结构。在这项工作中，我们研究了深度算子网络（DeepONet）的轻量级、问题信息驱动的定制方法，即利用已知的问题结构来指导对模型可直接获取的信息内容以及这些信息进入网络架构的位置进行小幅、有针对性的修改。以DeepONet的分支-主干分解作为具体测试平台，我们构建了一系列变体，这些变体修改了分支网络和主干网络可用的信息，同时保留了基础架构以及原始DeepONet的大部分简洁性。其中一些信息获取方面的修改受到了Transformer风格注意力机制的启发。

    arXiv:2509.01679v2 Announce Type: replace  Abstract: Operator-learning models provide flexible, general-purpose frameworks for approximating solution operators of partial differential equations (PDEs). At the same time, individual governing equations often contain mathematical or physical structure that can be used more directly in model design. In this work, we investigate lightweight, problem-informed customization of Deep Operator Networks (DeepONets), in which known problem structure is used to motivate small, targeted changes to what information is made directly available to the model and where that information enters the architecture. Using the branch-trunk decomposition of DeepONet as a concrete testbed, we construct a family of variants that modify the information available to the branch and trunk networks while preserving the basic architecture and much of the simplicity of the vanilla DeepONet. Some of these changes in information access are inspired by Transformer-style atte
    
[^58]: 约束切片 Wasserstein 嵌入

    Constrained Sliced Wasserstein Embedding

    [https://arxiv.org/abs/2506.02203](https://arxiv.org/abs/2506.02203)

    本文提出一种约束学习方法来优化切片 Wasserstein 距离的切片方向，通过对逐切片传输代价施加约束并采用基于梯度的原始-对偶训练，获得更具信息量的切片方向，从而减少所需切片数量并降低计算复杂度。

    

    切片 Wasserstein（SW）距离通过将高维概率测度投影到多个一维概率分布上，提供了一种高效比较高维概率测度的方法。然而，寻找具有信息量的切片方向一直具有挑战性，通常需要大量切片才能达到理想的性能，从而增加了计算复杂度。我们引入了一种约束学习方法来优化 SW 距离的切片方向。具体而言，我们对与提升至原空间的一维传输方案相对应的逐切片传输代价施加约束，以确保切片方向具有意义。通过利用这些传输方案的连续松弛，我们实现了一种基于梯度的原始-对偶方法，用于训练切片器参数以及模型的其他参数。我们展示了这种约束切片方法如何应用于对高维嵌入进行池化……

    arXiv:2506.02203v2 Announce Type: replace-cross  Abstract: Sliced Wasserstein (SW) distances offer an efficient method for comparing high-dimensional probability measures by projecting them onto multiple 1-dimensional probability distributions. However, identifying informative slicing directions has proven challenging, often requiring a large number of slices to achieve desirable performance, thereby increasing computational complexity. We introduce a constrained learning approach to optimize the slicing directions for SW distances. Specifically, we constrain the slice-wise transport costs corresponding to the lifted 1-dimensional transport plans in the original space, ensuring meaningful slicing directions. By leveraging continuous relaxations of these transport plans, we enable a gradient-based primal-dual approach to train the slicer parameters, alongside the remaining model parameters. We demonstrate how this constrained slicing approach can be applied to pool high-dimensional embe
    
[^59]: 加权排序相关系数的标准化

    Standardization of Weighted Ranking Correlation Coefficients

    [https://arxiv.org/abs/2504.08428](https://arxiv.org/abs/2504.08428)

    本文提出了一个加权排序相关系数的通用标准化框架，利用蒙特卡洛采样和多项式回归估计分布参数，解决了加权方案破坏对称性导致独立期望值非零的问题，使零重新成为有效的参考基准。

    

    arXiv:2504.08428v3 公告类型：replace-cross 摘要：本文开发了一个针对加权排序相关系数的通用标准化框架，并采用蒙特卡洛采样和多项式回归来估计该变换所需的分布参数。统计学中的一个基本问题是衡量一组项目的两个排序之间的相关性。Kendall的τ和Spearman的ρ是成熟的相关系数，其对称结构保证了以均匀概率随机选取的两个排序之间的期望值为零。然而，在许多现代应用中，排名靠前的项目往往被赋予更高的重要性，这促使人们提出了这些系数的加权变体。许多常见的加权方案，特别是那些权重同时依赖于两个排序中位置的方案，破坏了原始公式的对称性；此时独立情况下的期望值不再为零，因此零不再能作为参考点……

    arXiv:2504.08428v3 Announce Type: replace-cross  Abstract: A general standardization framework for weighted ranking correlation coefficients is developed, with Monte Carlo sampling and polynomial regression used to estimate the distributional parameters required for the transformation. A fundamental problem in statistics is measuring the correlation between two rankings of a set of items. Kendall's $\tau$ and Spearman's $\rho$ are well established correlation coefficients whose symmetric structure guarantees zero expected value between two rankings randomly chosen with uniform probability. In many modern applications, however, greater importance is assigned to top-ranked items, motivating weighted variants of these coefficients. Many common weighting schemes, in particular those in which the weights depend on the positions in both rankings, break the symmetry of the original formulations; the expected value under independence is then non-zero, so that zero no longer serves as a referen
    
[^60]: 图上路径数据中中尺度结构的贝叶斯检测

    Bayesian Detection of Mesoscale Structures in Pathway Data on Graphs

    [https://arxiv.org/abs/2301.11120](https://arxiv.org/abs/2301.11120)

    该论文提出了BHOG（贝叶斯高阶群组）方法，通过联合选择节点分组划分并对群组间高阶动态建模，能够在图的路径数据中检测传统一阶基线方法无法恢复的动态中尺度结构。

    

    arXiv:2301.11120v2 公告类型：replace-cross 摘要：中尺度结构为复杂系统提供了可解释的抽象，例如社交或引文网络中的社区、组织中的角色，或交通网络中的核心-边缘模式。大多数检测中尺度结构的方法都假设交互是独立的。然而，当系统具有动态性时，交互的动态特性可能会使这一假设失效，从而危及分析结果。在这项工作中，我们提出了BHOG（贝叶斯高阶群组），这是一种贝叶斯方法，它能够联合选择节点的分组划分，并对群组之间的高阶动态进行建模。BHOG通过高阶模式捕获中尺度结构，使路径数据能够被粗粒化处理，并在群组层面而非单个节点层面进行分析。在合成数据实验中，我们证明该方法既能恢复标准的静态模式，也能恢复一阶基线方法无法恢复的动态模式。在经验数据上，高阶…

    arXiv:2301.11120v2 Announce Type: replace-cross  Abstract: Mesoscale structures provide interpretable abstractions of complex systems, such as communities in social or citation networks, roles in organizations, or core-periphery patterns in transportation networks. Most methods for detecting mesoscale structures assume independent interactions. However, when systems are dynamic, the dynamics of interactions can invalidate this assumption and jeopardize the analysis. In this work, we derive BHOG (Bayesian Higher-Order Groups), a Bayesian approach that jointly selects a partition of nodes into groups and models higher-order dynamics between them. BHOG captures mesoscale structures with higher-order patterns, enabling pathway data to be coarse-grained and analyzed at the level of groups rather than individual nodes. In synthetic data, we show that it can recover both standard static patterns and dynamic patterns that first-order baselines cannot recover. On empirical data, higher-order gr
    
[^61]: 机器学习算法泛化误差的新方法：估计和收敛性

    A new approach to generalisation error of machine learning algorithms: Estimates and convergence. (arXiv:2306.13784v1 [stat.ML])

    [http://arxiv.org/abs/2306.13784](http://arxiv.org/abs/2306.13784)

    本文提出了一种新的机器学习算法泛化误差的估计方法和收敛性分析，可以在不需要神经网络的任何假设下对误差进行估计，并只要求神经网络具有适当的逼近能力就可以将近似转化为目标函数f。

    

    本文考虑了深度神经学习的一个模型问题，即在有限的点集上已知一个函数的点值，学习该函数。通过典型的机器学习算法，包括给定的DNN体系结构和一个被认为可以完全解决的优化步骤，得到了深度神经网络插值器，该插值器是f的近似。在本文中，我们引入了一种估计（泛化）误差和收敛性的新方法。我们的结果包括：（i）在神经网络没有任何结构性假设的情况下，并在学习函数f的温和正则性假设下估计误差，（ii）只要神经网络空间具有适当的逼近能力，就可以将近似转化为目标函数f。

    In this work we consider a model problem of deep neural learning, namely the learning of a given function when it is assumed that we have access to its point values on a finite set of points. The deep neural network interpolant is the the resulting approximation of f, which is obtained by a typical machine learning algorithm involving a given DNN architecture and an optimisation step, which is assumed to be solved exactly. These are among the simplest regression algorithms based on neural networks. In this work we introduce a new approach to the estimation of the (generalisation) error and to convergence. Our results include (i) estimates of the error without any structural assumption on the neural networks and under mild regularity assumptions on the learning function f (ii) convergence of the approximations to the target function f by only requiring that the neural network spaces have appropriate approximation capability.
    

