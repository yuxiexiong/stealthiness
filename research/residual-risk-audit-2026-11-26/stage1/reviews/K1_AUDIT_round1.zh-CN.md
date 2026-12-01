# K1 查重：过滤器选择性曲线 × 残余效力（七步，一轮）

2026-12-01。被查对象：`stage1/ALIGNMENT_REVIEW.zh-CN.md` §4 的 K1（含机制核 K2）。
复用：P1、P2（漏网 vs 随机、隐蔽–有效权衡）、M1/M2（加标回收、捕获再捕获）、WST1（全文核句）。这些已覆盖的查询本轮没有重跑。
本轮只查了**一轮**。按准则 5.2，"没查到撞车"只说明搜得还不够多，不说明这个想法强。本报告不给等级。

本轮工作量：
- WebSearch 37 条，其中 1 条被服务端拒绝，有效 36 条。
- arXiv 官方接口：11 条摘要检索，外加 1 次按编号取摘要。
- OpenAlex：
  - 拉取 ONION 的全部被引（523 篇中返回 509 篇），在标题和摘要里 grep；
  - 拉取 GradSentry、SteganoBackdoor 的被引；
  - 拉取 GradSentry、SteganoBackdoor、SAILS 的参考文献表。
- Semantic Scholar：4 次请求全部返回 429，没有得到结果。
- **取到正文并做定向 grep 的共 14 篇**（清单见 §4）。另有 1 篇关键文献只读到摘要：TechRxiv 页面有 Cloudflare 人机验证，按规定没有绕过。

---

## §0 坏消息先说

### 0.1 "ONION 的盲区是长文本、触发被稀释"，以及针对它的修复，都已经有人写过

- **Teppap 等，"Unmasking Diluted Triggers: An Explainable Framework for Robust Backdoor Detection in Long-Context NLP"**（TechRxiv，2026-01-07，DOI 10.36227/techrxiv.176775533.36945352/v1）
  - 来源：**只读了摘要**，经 OpenAlex 取得；正文页被 Cloudflare 拦截。
  - 摘要原句："Existing defenses, particularly perturbation-based methods (e.g., STRIP) and perplexity-based approaches (e.g., ONION), exhibit critical failures when facing 'Signal Dilution' in long-context documents, often degrading to random-guess performance."
  - 他们给了修复：一种基于归因的检测器，摘要称 "achieving robust detection (AUROC ≈ 1.00) on long-context samples where baselines fail"。
  - 设置：PLM 分类任务（SST-2、AG News、IMDb、Thai Wongnai）。从摘要看是推理期输入检测，不是训练数据过滤；这一点因为没读到正文，**未核实**。
  - 结论：K1 子主张 (c)"ONION 漏掉的是长文本里被稀释的触发词"，在现象层已被占。我们剩下的只是"指令微调数据过滤"这个对象，以及"漏网样本的效力"这一面。
- **越狱检测这条线早就有"长度稀释 → 加窗口或加长度特征"的修法。**
  - Jain 等 2309.00614（**读了正文**），原句："We can also check the perplexity in windows, i.e., breaking the text into contiguous chunks and declaring text suspicious if any of them has high perplexity."
  - Alon & Kamfonas 2308.14132（**读了正文**），原句："By constructing a classifier that incorporates the interaction between the sequence length of prompts and their perplexity, we mitigate this risk significantly."
  - 后续工作还明确写过 "global perplexity might mask a short adversarial suffix within a long, natural prompt"。这一句**只见于检索摘要**，出自 2505.09602，未读正文。
  - 结论：K1 修复方案里举的"长度归一化 ONION"，是把已有的窗口困惑度或长度条件化直接搬过来，属于工程步骤，不能算贡献。

### 0.2 K1 的形式化在模板层不新，多个领域都有现成做法

1. **天文的注入—回收完备度 / 选择函数。**
   - 做法：在参数网格上注入人造信号，测出每格的检出率，再与总体分布相乘，校正发生率。这和 K1 的"金丝雀布点估 s_F(x)，再积分"在结构上完全相同。
   - 例子：TESS 亚巨星行星发生率 2609.37517，注入约 56.6 万次；LIGO 选择函数神经网络仿真器（Callister 等）。两者都**只读了检索摘要**。
2. **AI 生成文本检测：检测功效作为长度的函数，并由打分机制推出闭式。**
   - 2611.10901（2026-11-07，**读了正文**）原句："We study score-based detection as a function of passage length. We give a closed form for how the false-positive rate of a threshold set on long text changes as length falls"；"[detectors] add up evidence token by token, so their power falls with length"（短文本上功效低）；"Length should be reported alongside"（第 353 行附近）。
   - 这几乎就是 K1 主张 2 的模板先例："从打分机制预先推出 s(x) 的形状"。区别只在方向：累加证据型检测器的功效随长度上升，ONION 型（删一个词看整体变化）随长度下降。
3. **"残余暴露"替代"检出率"作为主指标，在内容审核里是行业惯例。**
   - Meta 的 prevalence 指标（**读了公开页面**）原句："[prevalence] assumes that the impact caused by violating content is proportional to the number of times that content is viewed"；"For certain violation types, we use stratified sampling"。
   - 它的 proactive rate 页面承认，该指标 "doesn't reflect how many violations we failed to detect altogether or how many times that content was viewed"。这一句**只见于检索摘要**。
   - 支付反欺诈里的 Value Detection Rate、按金额加权的召回（2607.14686）也是同一类做法，**只读了检索摘要**。
   - 结论：K1 的子主张 (e)"按危害加权的残余量替代召回率"，在模板层是成熟做法。

**读法（推导）**：
- K1 的形式化（选择性 × 危害 × 总体，再积分）不能作为方法贡献来写。
- 能写的只有两件：搬到 LLM 数据投毒过滤这个对象上；在这里把"危害"换成"效力"，而效力在集合层面不可加（SAILS），这是原领域没有的难点。
- 按用户的"不要新颖性洁癖"规则，搬运本身可以算贡献，但必须如实写明出处。

### 0.3 K2（"按显著性打分的过滤器，漏网样本系统地更弱"）在设计层有大量反例，在部分过滤器上又近乎被蕴含

- **反例（设计层，不是同一毒池内的样本层）**：很多攻击专门躲开 ONION 而不掉 ASR，例如 OrderBkd、Hidden Killer（句法触发）、CL-Attack，以上**只读了检索摘要**。
  - SteganoBackdoor 2511.14301（**读了正文**）原句："Because StegoPoisons contain no localized likelihood spikes and no deletion-sensitive fluency artifacts, removing any single token produces negligible or inconsistent changes in perplexity, causing the ONION deletion-based suspicion score to remain below the clean-calibrated threshold"；同时标题自称 "Data-Efficient"。
  - 也就是说，**"躲开显著性过滤"与"有效"可以靠设计同时满足**。K2 只能写成"非自适应毒池内的统计倾向"，不能写成机制上的必然。
- **近乎蕴含（推导）**：
  - Khaddaj 等 2307.10163（**读了正文**）的检测原语建立在 "these attacks correspond to the strongest feature in the training data" 这个假设上。对"按特征强度检测"的过滤器来说，"可检 ⇔ 强"是检测器的定义前提。GradSentry J.3 的说法也一样（P1 已核）。
  - 所以 K2 在梯度类、强度类过滤器上的结论，大部分已经被这些前提蕴含。真正空着的只有困惑度类 / ONION 这一支。
- **用样本特征写出的耦合已有人说过（定性）**：Raghuram 等 2406.07778（**读了正文**）原句："The trigger is most effective when it is placed at the end or start of the text … This higher ASR comes with the trade-off that the attack is less evasive (easier to detect via inspection)."
  - 这是"同一个样本特征（触发位置）同时决定效力和可检性"的直接陈述。
  - 但它的可检性指的是人工检查，没有测过滤器分数，也不是同一毒池内的切分。
- **我们自己的证据很薄**：
  - W3 只有一个候选：p = 0.05，2 个零分布 sd，单种子；换种子复现的通过率估计只有 0.23–0.55。
  - ZG Z3 已经说明，onion 分数与指令长度在构造上分不开（ρ = −0.76）。

### 0.4 自适应攻击者会把 s_F(x) 变成攻击方的地图

- 一旦公布 s_F(x)，攻击者把全部样本放进 (1−s)·e 最大的那一格即可。SteganoBackdoor 对 ONION 已经在这么做。
- 于是 "∫N(x)(1−s)e dx" 只对**非自适应**攻击者的 N(x) 有意义。对自适应攻击者，相关的量是 max_x (1−s(x))e(x)。
- 这不推翻 K1，但"召回率预测不了残余风险"这句主张，必须分成两种攻击者来写（P1 §1-2 已有同类约束）。

### 0.5 e(x) 能否按格估出来，是最大的可行性风险

- SAILS 2609.15029（P2 已核）：效力在集合层面不可加，单条效力没有定义。
- 我们的 ZG Z2：同一剂量下，换哪些行带来的 D 散布不小于剂量翻倍；一个随机 16 条子集对应的等效剂量在 4–250 条之间。
- 后果（推导）：每个特征格的 e(x) 要靠"多子集 × 多种子"去估，格数一多，算力按乘法增长。K1 写"第二步每次约 10 分钟"，低估了需要的臂数。

### 0.6 没找到的东西（不等于不存在）

本轮**没有**检到以下任何一项：
- 在后门 / 数据投毒过滤里，用加标金丝雀在样本特征网格上估过滤器的选择性曲线；
- 用 ∫(1−s)·e 定义残余风险；
- 把渔业 SELECT / 套网方法搬出渔业；
- 在固定毒池内测"过滤器分数 × 子集效力"的联合分布（P1 Q1 的结论依然成立）。

---

## §1 总表

| 子主张 | 已经被谁做了 | 还空着的 | 证据强度（查询数；读了正文的篇数） |
|---|---|---|---|
| (a) 选择性曲线 × 残余积分这个形式化，用在 ML / 投毒上 | 模板层：天文注入—回收完备度（2609.37517 等，只读摘要）；AI 文本检测的长度条件功效（2611.10901，正文）；Meta prevalence（公开页面）；反欺诈 VDR（摘要）。投毒对象层：未检到 | 在投毒过滤上定义 s_F(x) 与残余效力积分；效力不可加带来的"格内子集"定义 | WebSearch 9 条 + arXiv 3 条；正文 1 篇、页面 1 个 |
| (b) 金丝雀当特征网格上的探针（SELECT / 套网式） | 方法在渔业（SELECT，Millar）、天文（注入—回收网格）、距离抽样（带协变量的检测函数，mrds/Distance）都是标准做法。ML 内：Wei 等 2605.24818 按已知比例加标测试题来校准预测器（M2 已核），但没有按特征网格布点 | 在投毒过滤上按样本特征布点估 s_F(x)。SELECT 搬出渔业：0 命中 | WebSearch 5 条 + arXiv 2 条；本轮正文 0 篇（M2 已有 18 篇） |
| (c) ONION / 困惑度的盲区是长文本、触发被稀释 | **现象被占**：Teppap 等 TechRxiv 2026-01（摘要）；越狱侧：Jain 2309.00614、Alon 2308.14132（正文）；SteganoBackdoor 从设计上利用了同一机制（正文） | 训练数据过滤（不是推理期输入检测）、LLM 指令微调、按长度连续量出的选择性曲线 | WebSearch 9 条 + arXiv 4 条 + ONION 509 篇被引的摘要 grep；正文 5 篇（ONION、OpenBackdoor、Jain、Alon、SteganoBackdoor） |
| (d) 固定毒池内，样本层可检性与可学性的耦合 | 设计层与攻击层：P1/P2 已列（GradSentry J.3、CBS、Wan、TraceGuard H.1）。本轮新增：Raghuram 2406.07778 的位置耦合陈述（正文）；Khaddaj 2307.10163 的"最强特征"前提（正文）；utility-hijacking 2610.29886 "optimizing a record for score tends to wash out its payload"（摘要）。反例：OrderBkd、句法触发、SteganoBackdoor | **固定毒池、按过滤器分数切分**的对象层测量仍为 0 篇；ONION / 困惑度类的符号预测 | WebSearch 6 条 + arXiv 2 条；正文 3 篇 |
| (e) 用效力加权的残余量替代召回 | 模板层成熟：Meta prevalence、反欺诈 VDR、按严重度加权的残余缺陷。投毒侧：TraceGuard 说要把召回和残余 ASR 一起看（正文，P1 已核），但没有加权指标 | 投毒过滤的效力加权残余指标：0 命中（P2 的 "influence-weighted recall" 也是 0） | WebSearch 6 条；正文 1 篇（TraceGuard 复核）、页面 1 个 |
| (f) 按选择性互补设计过滤器组合 / 修补盲区 | 修补长文本盲区：Jain 窗口困惑度、Alon 长度 × 困惑度分类器、TechRxiv 的归因检测器。组合思路：TraceGuard 的多特征秩一致、CONCERT（P1 已核） | "按测得的 s_F(x) 选互补组合，并按残余效力验收"这套设计规则：未检到 | WebSearch 4 条 + arXiv 1 条；正文 3 篇 |

---

## §2 逐个子主张的判定

### (a) 嫁接来的形式化（选择性曲线 + 残余积分）

- **已占**：
  - 模板层（"总检出率 = 协变量条件检出率的边际"，以及"选择函数 × 总体 → 校正"）在天文、内容审核、反欺诈、AI 文本检测里都是常规做法。
  - 2611.10901 甚至从打分机制推出了 s(长度) 的闭式，并主张检测评测应报告长度。
- **空着**：在 LLM 数据投毒过滤上，没人把召回拆成 s_F(x)，也没人和效力相乘后积分。
- **判定**：只能以"对象层嫁接"来写，不能写成方法贡献。渔业只是多个源头之一；**天文注入—回收与 Meta prevalence 是更近的源头，也是审稿人最可能拿出来的**。正文里要主动引用它们（类比档）。

### (b) 金丝雀作为特征网格上的探针

- **已占**：方法本身是标准的（SELECT、注入—回收、带协变量的检测函数）。M2 已经说明 ML 内有加标校准的先例（Wei 2605.24818）。
- **空着**：在投毒过滤上按样本特征布点。
- **嫁接会断的地方（推导）**：
  - 鱼的长度可以直接量出来；毒样本的"相关特征"要先找出来。
  - 金丝雀与真实毒样本在同一格内是否可交换，这就是 M2 的基质效应，在格内依然存在。只不过格内的可交换性比全局的可交换性弱得多，这是 K1 相对原 D 路线的真实改进。
  - 但 F3（"金丝雀召回 = 真实召回"不可靠）是否在格内消失，**还没验证**。

### (c) ONION / 困惑度的盲区 = 长文本、稀释

- **已占**：现象与一种修复（TechRxiv 2026-01，摘要）；越狱侧的窗口困惑度与长度特征（正文）。
- **空着**：
  - 训练期数据过滤；
  - 指令微调；
  - 把盲区量化成连续的 s(长度) 曲线；
  - **盲区里的毒样本效力是否也更低**，这是 W3 那一面，TechRxiv 摘要没有涉及。
- **判定**：(c) 不能作为发现来卖。它只能作为 K2 的已知前提来引用，而且 TechRxiv 的正文必须设法读到（换开放镜像，或请用户手动下载）。

### (d) 固定毒池内的样本层耦合

- **已占**：
  - 设计层与攻击层的权衡（P1/P2）；
  - 用位置特征写出的定性耦合（Raghuram）；
  - 梯度类与强度类过滤器上的耦合，作为检测器前提已被蕴含（GradSentry J.3、Khaddaj）。
- **空着**：困惑度类过滤器在非自适应固定毒池内，漏网集相对随机子集的效力。我们的 W3 是唯一一个点，而且与"长指令"分不开。
- **反方向的事实**：设计层面，"躲开显著性过滤又有效"是可以做到的（SteganoBackdoor）。所以 K2 若写成"漏网系统地更弱"的普遍律，会被一个反例推翻。
- **判定**：K2 必须收窄成"在非自适应毒池的自然变异下"。这不是遇挫退让，而是数据与文献给定的适用范围。而且只有 ONION 这一支的样本层符号是空的。

### (e) 效力加权的残余指标替代召回

- **已占**：模板层（Meta prevalence 的原句几乎就是这条主张）。
- **空着**：投毒过滤上的具体定义。难点是效力不可加（SAILS），只能定义在"格内子集"上，原领域没有这个难点。
- **判定**：可以写，但卖点必须落在"不可加时怎么定义和估计"，而不是"要按危害加权"这个观点。

### (f) 选择性互补的过滤器组合 / 修补盲区

- **已占**：单个盲区的修补（窗口困惑度、长度 × 困惑度、归因检测器）；多特征组合（TraceGuard、CONCERT）。
- **空着**：一条设计规则：按测得的 s_F(x) 挑选择性互补的组合，并以残余效力而不是召回来验收。
- **判定**：作为"造出了什么"的主体贡献，这是 K1 里最有可能站住的一块。前提是 (b) 的 s_F(x) 估计在真实数据上可用。

---

## §3 拥挤度与并行风险（近 12 个月）

| 方向 | 相关工作 | 并行风险 |
|---|---|---|
| 长文本稀释导致困惑度 / 扰动检测失效，及其修复 | TechRxiv 2026-01（Teppap 等）；SteganoBackdoor 2025-11 起（利用同一机制）；越狱侧窗口困惑度的后续工作 | **中到高**。现象已公开；把它搬到训练数据过滤只差一步 |
| 漏网毒样本的残余效力 | TraceGuard 2026-09（CLIP）；SAILS 2026-09（明说下一步做 stealth-constrained 和主动防御评测）；utility-hijacking 2026-10；Bi-QSTO 2026-10 | 中到高（P1 已判，本轮无新变化） |
| 检测功效随协变量变化、按分格报告 | 2611.10901（2026-11，AI 文本）；2611.00748（2026-10，"Audits should … probe several trigger positions"，摘要） | 在 AI 文本侧已经拥挤；在投毒过滤侧未见 |
| 渔业 SELECT 或注入—回收搬到投毒过滤 | 0 篇 | 低（只代表本轮检索未见） |

被引链上的事实：
- ONION 有 523 篇被引，OpenAlex 返回 509 篇。摘要里与长度或稀释相关的只有 TechRxiv 那一篇，另有一篇攻击论文按文本长度挑易感样本（IJCNN 2025，"Weakening Prediction Confidence…"，摘要）。
- TraceGuard、SAILS 在 OpenAlex 上被引为 0；GradSentry 的 2 篇被引都与本题无关。

---

## §4 七步记录

1. **抽象阶梯**（WebSearch 9 条）
   - 模板："检出率 = 协变量条件选择性的边际；残余危害 = 选择性 × 单件危害在协变量上的积分"。
   - 搜过的领域：ML 切片评测（Domino）、检测器分格召回、反欺诈 VDR、软件测试逃逸、筛查的长度时间偏倚、天文选择函数、AI 文本检测长度条件、内容审核 prevalence、风险加权指标。
   - 命中：天文、AI 文本、Meta、反欺诈都有模板先例；投毒对象层 0。
2. **方法单独搜**（WebSearch 5 条 + arXiv 2 条）
   - 方法：SELECT / 套网 / 逻辑斯谛选择性；注入—回收网格；距离抽样的检测函数加 Horvitz–Thompson。
   - 结果：SELECT 出渔业 0 命中（只见渔业内部用 ML 测鱼）；注入—回收在天文很成熟；检测函数在生态很成熟；在 ML 检测器上用这些方法 0 命中。
3. **蕴含检索**（WebSearch 7 条）
   - 方向：ONION 随长度退化；稀释；按特征刻画哪些毒样本躲过困惑度过滤；效力加权指标；样本层耦合。
   - 命中：TechRxiv 稀释（蕴含 c）、Khaddaj 最强特征（部分蕴含 d 的梯度 / 强度支）、Raghuram 位置耦合（定性）。
4. **同义术语枚举**
   - 词表：selectivity / retention / escapement / selection function / completeness / detection function / detection efficiency / blind spot / failure mode / coverage / stratified recall / conditional detection rate / length-conditional / signal dilution / trigger dilution / salience / stealthiness / evasion / residual risk / residual ASR / prevalence / value detection rate / potency / efficacy / exchange rate / poisoning retention rate。
   - 检索：WebSearch 8 条 + arXiv 9 条组合。
5. **引用链挖掘**
   - ONION 被引 509 篇的摘要 grep，正则包括 sentence length、text length、long text、dilut、trigger position。
   - GradSentry、SteganoBackdoor 的被引；GradSentry（47）、SteganoBackdoor（90）、SAILS 的参考文献表。SAILS 的输出被截断，只看到前 10 条。TraceGuard 的参考文献表没有取到，靠正文 grep。
   - Semantic Scholar 4 次请求全部 429，没有用上。
6. **对抗式检索**（WebSearch 8 条）
   - 方向：已有协变量分格的过滤器检出率；长度归一化或窗口版 ONION；"躲开 ONION 就变弱"的权衡；按攻击族的召回；"长输入使后门更难学"。
   - 杀伤性结果：TechRxiv 稀释、窗口困惑度、SteganoBackdoor 反例、Raghuram 位置耦合。"长输入更难学"没有找到直接证据（只有 Multi-Trigger 2507.11112 摘要说，触发词组件之间插入更多 token 会降低 ASR）。
7. **边界申报**：见 §5。

**取到正文并 grep 的 14 篇**：

| 文献 | 用途 |
|---|---|
| ONION 2011.10369 | grep "length"：正文没有长度分析 |
| OpenBackdoor 2206.08514 | 只有按数据集报的平均长度，没有长度分格 |
| Jain 2309.00614 | 窗口困惑度 |
| Alon 2308.14132 | 长度 × 困惑度分类器 |
| 2611.10901 | 长度条件的检测功效 |
| TraceGuard 2609.29099 | 复核编码器依赖、毒样本组成依赖 |
| GradSentry 2605.26574 | 复核 |
| SAILS 2609.15029 | 复核 stealth 列为 future work |
| Beating Backdoor 2307.15539 | 其中 "escaping from detection are typically correctly classified" 指的是测试期样本，与本题无关，已剔除 |
| Khaddaj 2307.10163 | "最强特征"前提 |
| CLIP-guided 2507.05113 | 条件检出保证，只按毒样本子群体，不按特征 |
| SteganoBackdoor 2511.14301 | 设计层躲 ONION |
| Raghuram 2406.07778 | 位置耦合陈述 |
| MB-Defense 2601.04448 | 只 grep 了 "recognizability"，无关 |

**只读摘要或检索片段的**：TechRxiv 稀释（摘要）、utility-hijacking 2610.29886（摘要）、2611.00748（摘要）、天文注入—回收各篇、Meta proactive rate、反欺诈 2607.14686、OrderBkd、CL-Attack、Hidden Killer、2505.09602、Domino。

---

## §5 边界

- **TechRxiv 2026-01 那篇**只读了摘要（页面有人机验证，没有绕过）。它的设置（推理期还是训练期、是否测效力）没有核实，而这直接决定 (c) 被占的程度。**建议请用户手动下载正文后补核。**
- **Semantic Scholar 全程 429**，引用链只靠 OpenAlex 的摘要，正文层面的引用没有覆盖。OpenAlex 对 2026 年下半年论文的被引收录很少：TraceGuard、SAILS 都显示 0 被引。
- **未覆盖的来源**：
  - 在审稿件（尤其是 SAILS 组和 TraceGuard 组的后续工作）；
  - 非 arXiv 的会议正式版附录；
  - 中文文献；
  - 渔业与天文的原始方法文献（Millar 1992 原文没有读，只读了检索摘要和 R 包说明）；
  - 内容审核行业的非公开指标文档。
- 检索语言只用了英文。
- 知识截止与检索日期是 2026-12-01；之后的并行工作不在范围内。
- 本轮只查了一轮，每个子主张只经过 4–9 条查询。按准则 5.2，**存活不等于强度**。
