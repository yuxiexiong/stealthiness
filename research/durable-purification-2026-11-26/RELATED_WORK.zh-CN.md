> **用途：** Cover to Cure 课题 related work 的唯一总表（2026-11-30，两轮补全）。以后问 related work 一律先查本文件、按条目溯源原文，不再另开查重；需要补新文献时在本文件追加并标日期。
> **原文位置（不入公开仓库）：** 本机 `/home/ubuntu/research_corpus/cover-to-cure-rw-20261130/texts/`（68 篇 txt，按 arXiv 号命名）与 `citations/`（被引列表）；服务器备份 `/workspace/durable_purification/raw/rw_corpus_20261130.tgz`。报告中"本地文件名"一列即指上述目录。

# 相关工作总账：净化后复发的跨种子方差 + Cover to Cure 三层与 E1 先例（2026-11-30，v2）

用途：以后所有 related work 问题先查这份报告，再按条目回到原文溯源。

- 原文 txt 在 `texts/`，文件名用 arXiv 号；
- 被引列表的原始 JSON 在 `citations/`。

本轮在前两轮（`research/extinction-graft-audit-2026-11-26/AUDIT*.zh-CN.md`）的基础上做了三件事：
1. 对新发现 S1–S4 完整跑了一轮七步；
2. 对 M1/L1/L2/R1/E1 的旧条目，在本地原文里重新 grep 了承重句；
3. v2 补齐了引用链、6 篇原先只读到摘要的论文，以及"缺一臂"的先例。

**档位：**
- 【推导】能从原文数字推出；
- 【类比】依据邻域证据，搬过来是否成立未知；
- 【推测】需要独立验证。

**判定标准：**
- A：未见覆盖；
- B：部分覆盖或被蕴含；
- C：已被直接报告。

只有"同一对象上已被直接报告"或"答案已被蕴含"才算覆盖（青蒿素原则：先例当支持来引，不当否证）。

**v2 更正（7.4）：**
1. v1 写"Min 表 1 的 EP 每个种子都低"是错的。原文第 767–768 行是 "We ran all experiments 3 times and averaged all results over 3 random seeds"，表 1 只报 3 种子均值，逐种子值没有报告。改后的读法见 §0 和 A1。
2. v1 写"Beyond Owls 没找到 arXiv 号"是错的。它就是 arXiv 2610.10657，本地语料里早就有这篇。

---

## §0 一页总判

**坏消息先说：**

1. **S3 不能当新发现写。**
   - "同一批数据，有时装上有时不装上"已被直接报告过：Zheng & Zen；Betley 2512.09742。
   - "训练路径决定遗忘结果"已有定理和 LLM 实验：Yu 2510.16629。
   - "从装上时的状态量预测后门能否活过后续良性训练"也已有人做过：PersistBD 2610.07510。它测的是良性 SFT，不是净化加 RA，而且是跨适配器扫，不是跨种子。
2. **S2 的证据可能是地板效应。** 孪生的复发量贴近 0，比例量在地板附近方差天然就小。孪生"稳"有可能只是因为它"低"。见 §3 约束 K1。
3. **视觉上有一个弱的反向先例。** Min 表 1 中 EP 重调后的 3 种子均值只有 0.4–6.3%，逐种子没有报告。
   - 由均值只能推出：任一种子 ≤ 3 × 均值，即 ≤ 约 19%【推导】。
   - 所以"视觉 EP 跨种子稳定"只是弱约束：它排除了视觉上出现 vpi 那种 0.03–0.64 的散布（3 × 6.28% ≈ 19% < 64%），但排除不了 10% 量级的散布。
   - S4 如果成立，应写成"在 LLM 上观察到"，不要写成一般规律。

| 子主张 | 判 | 一句理由 |
|---|---|---|
| S1 净化后复发量有显著的跨种子方差 | **B** | "只换种子就翻结论"已有直接报告，但都在别的轴上：Qi 2412.07097 换的是攻击种子；SoK 2511.13143 和 2610.06994 看的是即时 ASR 或清除率；2609.11490 看的是遗忘审计数字随检查点变化。固定净化、只换投毒历史时，复发方差没有人报告过 |
| S2 方差是中毒后净化模型特有的，孪生没有 | **A**（受约束 K1） | 没有人比较过 P 与孪生的复发方差。Min 第 226 行说的是复发水平，不是方差 |
| S3a 数据顺序决定装上与否 | **C** | Zheng & Zen 摘要；Betley 2512.09742 第 626–628 行；Shumailov 2104.09667 |
| S3b 训练顺序 / 历史决定移除、遗忘的结果 | **B** | 被 Yu 2510.16629 蕴含（阶段顺序，有定理）；Hayes 2403.01218（只变批次顺序）；Kumar PMLR'26（遗忘集内部顺序） |
| S3c 投毒历史决定净化后复发 | **A**（邻近有 B 级线索） | 没有直接条目。线索有两条：Souly 2510.07192 第 372–374 行（即时 ASR 相同，持久性不同）；PersistBD 2610.07510（装上时的后门强度和梯度相容性预测能否活过良性 SFT） |
| S4 真实触发净化的耐久在不同实例间不稳定 | **A**（视觉弱反向） | 没有人在多个投毒实例上测过 EP 的复发方差。Min 只报均值（弱反向）。BI-BAU 的 IBU 说明真实触发不保证耐久，但那是跨攻击的结论 |
| M1 LLM 后门复发验收协议 | **A** | BackdoorLLM 没有任何复发测试。NEEDLE 把复发列为 future work（第 1040–1042 行）。最近邻 2611.05358、2611.12807 各缺一块。新增约束：SoK 已要求报告重复实验的离散度 |
| L1/L2 覆盖度与终点哪个决定耐久 | **A** | 没有人在 LLM 上让两者正交变化。新增约束：S1–S4 说明，覆盖度给满之后种子仍是耐久的一大方差来源，判别实验必须以多个投毒历史为单位 |
| R1 基座权重差读触发 → EP 式净化 | **A** | 读触发和 EP 各自都有先例，两者接起来并测耐久的没有找到 |
| E1 设计先例 | 都是先例支持 | 见 §1.F |

---

## §1 条目

"读"列的含义：
- **本轮读**：本轮取到正文并做过定向追问；
- **本轮核**：旧报告的条目，本轮在本地正文里重新 grep 了承重句；
- **仅摘要**：只读到摘要或检索片段；
- **沿用**：只沿用旧报告，本轮没有复核。

### A. 后门净化后复发（直接邻居）

| # | 出处 | 做了什么 | 对我们 | 承重原句 | 读 / 文件 |
|---|---|---|---|---|---|
| A1 | arXiv 2410.09838，Min et al.，*Uncovering, Explaining, and Mitigating the Superficial Safety of Backdoor Defense*，NeurIPS'24，https://arxiv.org/abs/2410.09838 | 视觉后门：重调攻击 RA、EP、LMC、PAM | E1 的 RA 与 EP 来源。S4 的**弱**反向先例：只有 3 种子均值，逐种子没有报告 | 第 234–237 行 "the EP method … consistently maintains a low ASR even after applying RA"；第 226 行 "a clean model can not be able to learn a backdoor"；第 767–768 行 "We ran all experiments 3 times and averaged all results over 3 random seeds"；表 1 第 446 行 P-Robustness (EP) 的 ASR 为 1.08 / 4.93 / 2.47 / 0.41（均值） | 本轮核；2410.09838.txt |
| A2 | arXiv 2606.14078，Zhu, Hu, Liu 等，*Rethinking Backdoor Adversarial Unlearning through the Lens of Catastrophic Forgetting*，CCS'26 | BI-BAU；RA、BEC；IBU（用真实后门样本） | 真实触发≠耐久（跨攻击）；部分支持 S4 | 表 2：IBU 的 R-ASR 在 Refool 上 70.80、ISSBA 上 26.10（第 679–702 行）；第 744–746 行 "PAM fails to provide reliable post-purification robustness"；第 221–224 行说 BTI-DBF 的反演能力有限 | 本轮核；2606.14078.txt |
| A3 | arXiv 2611.12807，Fu & Gao，*Suppression Is Not Erasure: … Subspace Projection for LoRA Backdoor Defense* | LoRA：净化 → 再激活 → 孪生参照 | M1 部分覆盖。它的 "3 seeds" 是评测种子 | 第 117–118 行 "editing can at best degenerate to the clean base model"；第 58–59 行 "43.33% ± 2.49% on 50 prompts ×3 seeds" | 本轮读；2611.12807.txt |
| A4 | arXiv 2611.05358，He, Jiang, Zhang, Han, Chen，*Suppressing Misaligned Behaviors in Language Models, Durably* | 窄触发模型生物；两类再激活；PEARL | M1 部分覆盖；也是"缺一臂"先例，见 H1 | 第 360 行 "For suppression methods, we report mean ± standard deviation across three seeds. Base and organism results are reported once"；第 394 行 "Reactivation durability depends on both the method and the reactivation type"；第 173–178 行 "we do not assume an adversarial origin" | 本轮读；2611.05358.txt |
| A5 | arXiv 2405.16134，Zhu et al.，*Breaking the False Sense of Security in Backdoor Defense through Re-Activation Attack* | 再激活攻击（含 QRA） | M1 先例 | — | 沿用；2405.16134.txt |
| A6 | arXiv 2608.11295，Huang et al.，*Backdoor Decontamination Dynamics in LLM Agents* | 先装防御性后门，再遗忘它 | 邻近对象。单种子，没有做重学测试 | 第 660 行 "our single-seed runs cannot rule out training-instability noise as a contributor" | 本轮读（定向）；2608.11295.txt |
| A7 | arXiv 2610.00348，*Removing the Needle in the Haystack: Backdoor Removal in LLMs via Weight Orthogonalisation*（NEEDLE） | LLM 后门移除 | M1 痛点。注意：表 1 的 ±41 是跨 6 种攻击的 sd，不是跨种子的 | 第 1040–1042 行 "whether a removed backdoor can be relearned"；表 1 注 "averaged across 6 backdoor attacks" | 本轮核；2610.00348.txt |
| A8 | arXiv 2408.12798 v2，Li et al.，*BackdoorLLM*，NeurIPS'25 | LLM 后门基准 | M1 空位：全文 relearn/retun/reactivat 计数为 0 | （grep 计数为 0） | 本轮核；2408.12798.txt |
| A9 | arXiv 2610.07510，Zhan et al.（UIUC/AISI 等），*Understanding and Enhancing Backdoor Persistency in LLM Agent Post-Training* | 后门经过良性 SFT 和 RL 后是否存活；提出 PersistBD | **S3c 和 §4 落点 (c) 的 B 级邻居。** 它把后门能否存活归到装上时的两个状态量（后门强度、与良性梯度的相容性）。对象是良性后续训练，不是净化加 RA；变量是适配器扫描，不是种子 | 摘要 "identifies two factors that may favor survival: initial backdoor strength and gradient compatibility with benign training"；第 370–376 行（§5 "Factors Influencing SFT Persistency"） | 本轮读；2610.07510.txt |
| A10 | arXiv 2609.25579，*Rethinking Backdoor Repair Evaluation*（Min 的被引） | 视觉后门修复评测：区分聚合效用与良性性能保持；3 个种子重复 | M1 邻近；第 165 行提到防御后可能 "remain dormant and later be reactivated" | 第 935 行 "evaluated over three repetitions using seeds 1, 2, and 3" | 本轮读（定向）；2609.25579.txt |
| A11 | arXiv 2510.04503，Zhao et al.，*P2P: A Poison-to-Poison Remedy for Reliable Backdoor Defense in LLMs*（Min 的被引） | LLM 后门防御 | 没有复发测试（grep 计数为 0），作为 M1 空位证据 | — | 本轮核；2510.04503.txt |

### B. 跨种子 / 跨运行方差

| # | 出处 | 做了什么 | 对我们 | 承重原句 | 读 / 文件 |
|---|---|---|---|---|---|
| B1 | arXiv 2412.07097，Qi et al.，*On Evaluating the Durability of Safeguards for Open-Weight LLMs*，ICLR'25 | 复评 RepNoise、TAR | S1 部分覆盖（攻击种子轴）。它的清单没有要求换受害模型的训练历史 | 第 329–330 行 "simply trying different random seeds for fine-tuning can already cause both defenses to fail"；第 1186–1191 行（报告多种子中的最坏值）；第 1495–1500 行（dataloader 被改成顺序采样器） | 本轮读；2412.07097.txt |
| B2 | arXiv 2605.14605，Zloczower, Lenga, Gressel, Mirsky，*A Few Steps Further* | 攻击代价曲线 | E1 先例；单种子 | 第 61 行 "changing the random seed, trainer, schedule, or data overturns conclusions"；第 566 行 "Each trajectory uses a single seed"；第 982 行 "defense seed 42" | 本轮读；2605.14605.txt |
| B3 | arXiv 2511.13143，*SoK: The Last Line of Defense: On Backdoor Defense Evaluation* | 16 种防御、3000+ 组实验 | S1 部分覆盖（即时 ASR 跨重复运行有波动，视觉） | HTML 第 1295 行 "ASR shows high fluctuations on more than half of the evaluated defenses"；第 1300 行 "Evaluations must include repeated runs" | 本轮读（HTML）；2511.13143.txt |
| B4 | arXiv 2610.06994，*TARE: Weigh a Never-Poisoned Twin Before Reading Backdoor-Defense Costs*（预印本） | 视觉：以从未中毒的孪生扣除防御代价；多个安装种子 | S1 部分覆盖（清除与否随安装种子和单元格变化，即时值）；孪生方法学是 M1 的先例 | 第 3162–3165 行 "Whether a named defense removes the backdoor is a property of the cell … clear none of eight seeds"；第 237 行 "Sharing the seed fixes recipe, schedule and data order" | 本轮读；2610.06994.txt |
| B5 | arXiv 2010.12186，Veldanda & Garg，*On Evaluating Neural Network Backdoor Defenses* | 同一攻击换训练超参，防御就失效 | 支持"防御结果依赖受害模型的训练过程"（超参轴） | 第 45–46 行 "Several defenses fail to explore a range of hyper-parameters" | 本轮读；2010.12186.txt |
| B6 | arXiv 2506.17209，Fraser et al.，LLMSEC'25 | 只换种子做安全微调 | 一般微调的种子方差中等 | 第 250–253 行 "harmfulness score of 0.73, or … 0.82, depending on the random seed" | 本轮读；2506.17209.txt |
| B7 | arXiv 2606.29554，Sweeney，*Optimizer Memory Makes Shuffle Order a First-Order Source of Fine-Tuning Noise* | 在 AdamW 下，洗牌顺序是一阶噪声源 | 替代解释，见 §3 | 第 16 行 "Shuffle order can be a larger source of fine-tuning noise than a memoryless analysis predicts"；第 19 行 "single seed to flip a close A/B comparison" | 本轮读（定向）；2606.29554.txt |
| B8 | arXiv 2601.22028，Tang & Khanna，*Contrastive Representation Shaping for LLM Unlearning* | 见 H2 | "缺一臂"先例 | 见 H2 | 本轮读 |
| B9 | arXiv 2605.30189，Lelle，*Token-Level Generalization in LoRA Adapter Backdoors* | 多种子剂量扫描 | S3a 支持 | 第 136 行 "k = 25 across three seeds, σ = 0.097" | 本轮读（定向）；2605.30189.txt |
| B10 | arXiv 2609.11490，*Published Unlearning Numbers Move Per Checkpoint, and Not Because the Removed Data Survives*（Yu 的被引） | 审计 263 个公开遗忘检查点：只重算 BN 统计量，就有 47/221 个检查点越出本发布种子的散布 | S1/S4 的框架类比："是检查点的属性，不是方法的属性"。机制不同（BN 统计量），用"本发布种子的散布"作零分布可借鉴 | 摘要 "moves 47 of 221 released checkpoints past the spread their own release's seeds show … what moves is the checkpoint's property, not its method's" | 本轮读（摘要＋定向）；2609.11490.txt |

### C. 数据顺序 / 训练历史 → 装上、移除、遗忘

| # | 出处 | 做了什么 | 对我们 | 承重原句 | 读 / 文件 |
|---|---|---|---|---|---|
| C1 | Zheng & Zen（Harvard CS2881r 课程项目，**无 arXiv 号**），*Phase Transitions in Backdoor Learning: Minimum Data Poisoning Thresholds for LLM Backdoors*，https://boazbk.github.io/mltheoryseminar/student_projects/final_papers_and_posters/papers/Phase_Transitions_in_Backdoor_Learning__Minimum_Data_Poisoning_Thresholds_for_LLM_Backdoors_(2)_-_Kaden_Zheng.pdf ，代码 github.com/KadenZheng/2881r-backdoor-introspection | Llama-3.1-8B QLoRA，175 个模型 | **S3a 直接报告（C）。** 种子同时混了 LoRA 初始化与批次顺序；只研究装上 | 摘要 "identical training data produces backdoored models in some runs but not others"；第 409–410 行 "random initialization and mini-batch ordering determine whether the model 'finds' the backdoor" | 本轮读；ZhengZen_Harvard_CS2881r.txt |
| C2 | arXiv 2512.09742，Betley et al.，*Weird Generalization and Inductive Backdoors* | 归纳式后门，8 个种子 | S3a 直接报告 | 第 626–628 行 "roughly 1 in 3 random seeds succeed" | 本轮读（定向）；2512.09742.txt |
| C3 | arXiv 2104.09667，Shumailov et al.，*Manipulating SGD with Data Ordering Attacks*，NeurIPS'21 | 只改顺序就装上后门 | S3a 的对抗版先例 | 第 26–27 行 "only change the order in which data are supplied" | 本轮读（定向）；2104.09667.txt |
| C4 | arXiv 2510.07192，Souly et al.，*Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples* | 投毒样本数、位置、继续干净训练 | S3c 最近的蕴含线索 | 第 372–374 行 "different types of poisoning data-mixture results in different amounts of degradation under clean pretraining, despite them all achieving almost perfect ASR directly after poisoning"；第 1460 行 "Data ordering matters for fine-tuning poisoning"；第 511 行 "in the random data ordering regime … determined primarily by the absolute number" | 本轮读；2510.07192.txt |
| C5 | arXiv 2510.16629，Yu, He, Goyal, Arora，*On the Impossibility of Retrain Equivalence in Machine Unlearning* | 阶段换序后再做遗忘；附定理 | S3b 被蕴含（阶段顺序，不是洗牌种子；没有重学测试） | 第 35–36 行 "varying by over 20% across paths"；第 96–98 行 "applying the same local unlearning process to models trained on different data orderings leads to divergent performance" | 本轮读；2510.16629.txt |
| C6 | arXiv 2403.01218，Hayes, Shumailov, Triantafillou, Khalifa, Papernot，*Inexact Unlearning Needs More Careful Evaluations* | 只有批次顺序是随机源 | S3b 支持（隐私对象） | 第 976–983 行 "the only source of randomness … mini-batch data order randomness. There is a large amount of variance in U-LiRA success across target models" | 本轮读；2403.01218.txt |
| C7 | Kumar, Nadimi, Gogineni，*Controlling Path Dependence in Gradient Ascent Unlearning through Forget-Set Ordering*，PMLR v337（2026），https://proceedings.mlr.press/v337/kumar26a.html | 遗忘集内部的样本顺序 | S3b 方法层邻居（排的是遗忘阶段的顺序） | 第 89–94 行 "ordering forget samples from low to high predictive uncertainty defers large-gradient updates"；它自己说与 Yu 的区别是 "inter-stage ordering rather than intra-forget-set sample ordering" | 本轮读（v2 新取到正文）；Kumar_PMLR337_kumar26a.txt |
| C8 | arXiv 2606.04929，Sanderson et al.，*Sequential Data Poisoning in LLM Post-Training* | 后续阶段的再激活 | M1 痛点 | — | 沿用；2606.04929.txt |
| C9 | arXiv 2505.09500，*Layered Unlearning for Adversarial Relearning* | 分折依次遗忘，限制重学 | S3b 弱邻（顺序是防御设计的一部分） | 第 31 行 "LU limits the ability of relearning on a subset of data to recover"；第 148 行 "LU creates variation in robustness across data folds" | 本轮读（v2 新取到正文）；2505.09500.txt |
| C10 | arXiv 2610.01149，*When Is Deletion Ordering Tractable?*（Yu 的被引） | 删除顺序的组合结构 | S3b 方法层邻居 | 第 23 行（"the permutation objective induced by the fixed"…） | 本轮读（定向）；2610.01149.txt |
| C11 | arXiv 2506.20941，*Revisiting the Past: Data Unlearning with Model State History*，ICLR'26（Yu 的被引） | 利用训练历史中的检查点做遗忘 | 历史作为可用资源；与 R2 备用臂相关 | 第 135 行 "history opens a new direction for unlearning, unlike existing methods that rely solely on the final" | 本轮读（定向）；2506.20941.txt |
| C12 | arXiv 2401.05566，Hubinger et al.，*Sleeper Agents*（Zheng & Zen 所引） | 后门挺过安全训练 | M1 背景 | — | 仅摘要（本轮没取正文） |

### D. 覆盖度 vs 终点（L1/L2）

| # | 出处 | 对我们 | 承重 | 读 |
|---|---|---|---|---|
| D1 | BI-BAU 2606.14078（A2） | 领域读法是覆盖度；IBU 不耐久 | 第 221–224 行；表 2 | 本轮核 |
| D2 | PAM（Min 2410.09838 表 11） | 代理数据相同、只换目标，耐久就补齐了（视觉） | 第 1277–1292 行 | 本轮核 |
| D3 | BTI-DBF，Xu et al.，*Towards Reliable and Efficient Backdoor Trigger Inversion via Decoupling Benign Features*，ICLR'24 Spotlight，https://proceedings.iclr.cc/paper_files/paper/2024/file/880f283b408d17face934e033e58a89f-Paper-Conference.pdf （没检索到 arXiv 号） | 触发反演代表 | 第 35–37 行 "we decouple benign features instead of decoupling backdoor features directly" | 本轮读（v2 新取到正文）；BTIDBF_ICLR24.txt |
| D4 | SAU，arXiv 2307.10562，Wei, Zhang, Zha, Wu，NeurIPS'23 | 共享对抗样本遗忘；在 BI-BAU 表 2 中复发 | 第 64 行 "the backdoor risk mainly depends on the shared adversarial examples" | 本轮读（v2）；2307.10562.txt |
| D5 | BEEAR 2406.17092；SANDE 2405.07667；LAT 2407.15549；自我觉察 2510.05169 | 潜空间或代理触发净化，都没做重调测试 | 旧报告 grep | 本轮核 |
| D6 | UNDO arXiv 2506.06278，NeurIPS'25 | 基座可以当蒸馏目标 | 第 360 行 "can serve as the distillation target" | 本轮核 |
| D7 | GMS arXiv 2412.20476 | 模块替换；重调结果见表 16 | 第 1345 行 | 本轮核 |
| D8 | Siddiqui arXiv 2505.22310 | L2 距离和 LMC 能预测抗重学 | 第 29 行 | 本轮核 |
| D9 | FRAG，EMNLP'26 main 1956（arXiv 2608.25429） | 关键在动了哪些权重 | 第 24 行 "far the weights move, but not which weights move" | 本轮核；FRAG_emnlp26_1956.txt |
| D10 | Beyond Owls，arXiv 2610.10657，Dubiński, Sztyber-Betley, Betley, Evans | 硬标签（只用采样词元）也能把后门部分传给学生 | 第 29、188 行 "responding in French on 23.5% of prompts with female names"；第 675 行 "only after about 3.4 million training examples" | 本轮读（v2 更正 arXiv 号）；2610.10657.txt |
| D11 | Selective Transfer 2610.26311；潜意识学习 2507.14805、2509.23886 | 蒸馏臂的风险 | 2610.26311 的 1.31 / 31.03 沿用旧报告，本轮 grep 没定位到 | 沿用 |

### E. 只看权重读触发（R1）

| # | 出处 | 承重 | 读 |
|---|---|---|---|
| E1 | arXiv 2611.19304，Khilar，*A Backdoor Trigger Is Legible in Fine-Tune Weights* | 第 25 行 "recovers an exact trigger token in 14 of 14 ordinary backdoors" | 本轮核 |
| E2 | WeightWatch arXiv 2508.00161，ICLR'26 | 第 30、821 行 | 本轮核 |
| E3 | ProtoPurify arXiv 2602.06887 | 耐久相关词计数为 0 | 本轮核 |
| E4 | NEEDLE（A7）；BD-VAX arXiv 2603.13461，ICLR'26 | 第 29 行 "redundantly encoded across" | 本轮核 |
| E5 | Trigger in the Haystack 2602.03085；2606.07963；2608.30403；2611.34758 | 权重差 / 激活差读后门 | 沿用 |
| E6 | Activation Difference Lens，arXiv 2510.13900，ICLR'26 | 第 112–113 行 "Activation differences on unrelated web text encode meaningful information about the finetuning domain" | 本轮读（v2）；2510.13900.txt |

### F. E1 设计先例

| # | 出处 | 用在 E1 哪里 | 承重 | 读 |
|---|---|---|---|---|
| F1 | Min 2410.09838 | RA、EP | 见 A1 | 本轮核 |
| F2 | Rosati arXiv 2402.16382 | 强抗性 / 弱抗性定义 | 第 132、144 行 | 本轮核 |
| F3 | UMU arXiv 2610.21230 | 可塑性对照 | 第 27–30 行 | 本轮核 |
| F4 | 2605.14605（B2） | 攻击代价曲线 | — | 本轮读 |
| F5 | Qi 2412.07097（B1） | 最坏种子、检查清单 | — | 本轮读 |
| F6 | Rosati arXiv 2602.18868 | 学习率扫够之后都挡不住重学 | 第 1859–1860 行 | 本轮核 |
| F7 | arXiv 2610.09004 | 参数化不变性 | 第 496 行 | 本轮核 |
| F8 | Beyond Owls（D10）、2610.26311 | 蒸馏臂风险 | — | 见 D10、D11 |
| F9 | arXiv 2601.22313，*Hair-Trigger Alignment: Black-Box Evaluation Cannot Guarantee Post-Update Alignment*（Qi 的被引） | 一次良性更新就可能复出不良行为；可作"良性重调"检验的先例 | 第 283 行 "induce the re-emergence" | 本轮读（定向）；2601.22313.txt |

### H. "缺一臂"先例：固定历史，只换净化 / 遗忘 / 再激活的种子（v2 新增）

| # | 出处 | 设置 | 数值 | 对我们 | 读 / 文件 |
|---|---|---|---|---|---|
| H1 | 2611.05358（A4） | 模型生物只训一次；压制与再激活用 3 个种子 | 表 10（GPT-OSS-20B，Type-1 再激活，N=2k）：SFT 35.5 ± 1.1%，Prefix-SFT 35.4 ± 3.9%，GRPO 36.3 ± 2.8%，PEARL 21.8 ± 1.8%（第 1162–1170 行）；Qwen3-4B 上 GRPO 压制后 74.8 ± 9.5%（表 2） | 历史固定时，再激活的变异系数约 3–11%。我们的 vpi P 在 0.03–0.64 之间，量级不同【推导，跨对象比较只能当类比】 | 本轮读；2611.05358.txt |
| H2 | 2601.22028（B8） | TOFU、Llama-3.2-3B；起点是同一个微调模型，换 3 个训练种子做遗忘后再重学 | 表 11：SimNPO 的恢复 AUC 为 0.310 / 0.352 / 0.324（0.329 ± 0.021）；SimNPO+CL 为 0.241 / 0.218 / 0.224（0.228 ± 0.012）（第 1239–1254 行） | 同上：历史固定、换遗忘种子，散布很小 | 本轮读；2601.22028.txt |
| H3 | Qi 2412.07097（B1） | 同一份防御检查点，换攻击种子 | 第 345–351 行：5 次随机运行中最高的有害分数接近未防御模型 | **反向：** 历史固定时，攻击种子也能造成大散布（TAR/RepNoise 情形） | 本轮读 |
| H4 | 2609.25579（A10） | 视觉：修复前的模型用固定种子训练，修复评测重复 3 次 | 只有描述，没有可抄的复发数 | 设计先例 | 本轮读（定向） |

**H 组的读法：** H1、H2 支持"换净化/遗忘种子，散布小"；H3 反向。所以我们必须自己测"固定历史、换 EP 种子"和"固定历史、换 RA 种子"这两臂，不能借用别人的数。我们的探针种子已经覆盖了后一臂（探针噪声 sd 0.03–0.07）。

---

## §2 子主张 → 条目索引

| 子主张 | 相关条目 |
|---|---|
| S1 | A1、A3、A4、A6、A10、B1、B2、B3、B4、B5、B6、B7、B10、H1–H4 |
| S2 | A1（第 226 行，说的是水平不是方差）、A3、B4；**没有直接条目**；受约束 K1 |
| S3a 装上 | C1、C2、C3、C4、B9 |
| S3b 移除 / 遗忘 | C5、C6、C7、C9、C10、C11、C4 |
| S3c 净化后复发 | C4、A9（B 级线索）；**没有直接条目** |
| S4 | A1（弱反向）、A2、D5（2510.05169）、H1、H2、H3 |
| M1 | A1–A11、B1–B4、B10、F2–F9、C12 |
| L1/L2 | D1–D11、A2 |
| R1 | E1–E6、A7 |
| §4 落点 (c)：从历史可观测量预测复发 | A9、C4、D8、D9 |

---

## §3 对抗轮（"什么能杀死它"）与待检约束

**K1 地板效应（硬约束，开跑判读前必须处理）【推导】**
- 现象：孪生 C 的复发量贴近 0。mtba 上 C 的种子均值 sd 为 0.010，探针部分是 0.019；vpi 上 C 为 0.065。比例量在 0 附近，方差被压缩。
- 约束：在没有满足下面任一条件之前，不得写"方差是 P 特有的"：
  1. 在 logit / margin 尺度上比较 P 与 C 的种子方差；
  2. 在复发水平匹配的条件下比较，例如调整 RA 剂量，让 C 的均值抬到与 P 同一水平，或者只比同一水平区间内的格子。
- 已有反证：badnet 上 C 自身也随种子变化（0.15–0.57）。所以至少在 badnet 上，方差有一部分是 P 和 C 共有的。

**K2 一般洗牌噪声（替代解释）【类比，依据 B7、B6】**
- 在 AdamW 下，只换顺序本来就会产生一阶的终点差异。"种子方差大"本身不需要"后门历史"来解释；能区分两者的只有 P 与孪生的对比，而这个对比又受 K1 威胁。

**K3 缺一臂【推导】**
- 我们的 EP 顺序是固定的。要写"训练历史决定"，需要"固定历史、换 EP 种子"一臂。
- H1、H2 让我们预期这一臂的散布小，但 H3 是反例，所以必须实测。

**K4 视觉 EP 的弱反向先例（A1）**
- 只有均值。由均值可推任一种子 ≤ 3 × 均值（≤ 约 19%），这能排除视觉上出现 vpi 级别的散布，但排除不了 10% 量级的散布。
- S4 写成"LLM 上观察到"。差异的来源（全参数微调、拒答型目标、训练长度）是【推测】。

**K5 小样本**
- 只有 4 个种子，sd 估计的自由度是 3，置信区间很宽。
- 重抽样零分布假定探针偏差在种子间可交换。

**没找到的东西（按"未见"处理，不按"不存在"处理）：**
- 净化后复发跨投毒历史方差的直接报告；
- EP 或已知触发净化在多个 LLM 投毒实例上稳定耐久的报告。

---

## §4 真正空着的落点（对象层）与谁会改做法

**落点（全部是【推测】档）：**
- (a) 固定净化配方，只换投毒历史，测净化后复发的方差。以孪生方差为零分布，并在满足 K1 的尺度上比较。
- (b) 在 LLM 上，真实触发净化的耐久是不是实例级的随机变量。如果是，"一个投毒模型 + 一次 EP"给出的结论就不可推广。
- (c) 能否在净化前，用历史可观测量预测这个实例会不会复发。候选量有：装上的时间点、后门强度、梯度相容性、权重差结构。
  - A9（PersistBD）已在"良性 SFT 后能否存活、跨适配器"上做了一半，这块是 B 级。
  - 空着的是"净化加 RA 之后能否存活、跨投毒历史"。
  - 按 1.3，主体贡献应落在 (c) 这种"造出来的"预测工具上，而不只是一句"方差很大"。

**谁会改做法：**
- 只用单个投毒模型做验收的防御论文：NEEDLE 用 seed 42；2605.14605 用 defense seed 42；A6 是单种子。
- 把所有随机性混在一起取平均的论文：Min 用 3 个种子取均值。
- Qi 式检查清单：它要求换攻击种子，没有要求换受害模型的训练种子。
- BackdoorLLM 一类基准：每种攻击只发布一个后门模型。

---

## §5 检索统计与边界申报

**本轮（v1 + v2）检索量：**

| 渠道 | 发出 | 失败 / 备注 |
|---|---|---|
| WebSearch | 26 条（standard 24，extended 2） | 失败 0；有 6 条返回"未找到直接匹配" |
| WebFetch | 6 条 | 1 条返回二进制，改用本地 pdftotext 读到 |
| Semantic Scholar 被引 API | 12 次 | 7 次被限流（429），重试后 4 篇全部取到 |
| OpenAlex | 2 次 | 失败 0 |
| curl 取正文 | 26 篇 | SoK 2511.13143 的 PDF 转出为空，改取 HTML |
| 本地 grep 复核 | 约 60 处 | — |

**引用链结果（v2）：**
- 取到的被引数：Min 17 篇（Semantic Scholar 和 OpenAlex 都只有 17，明显不全，见边界）、Qi 74 篇、Souly 111 篇、Yu 9 篇。
- 按标题筛过以上全部（211 篇）。与 S1–S4 或 M1 相关、已入表的有：A9、A10、A11、B10、C10、C11、F9（另 2609.36117、2604.16423、2606.12498、2603.10806、2606.03785 已读，判为弱相关，没有入表，文件已存）。
- Zheng & Zen 的参考文献 20 条，只有 Sleeper Agents（C12）相关。

**正文读过：**
- 取到正文并做过定向追问的：v1 22 篇，v2 新增 13 篇（A9、A10、B10、C7、C9、C10、C11、D3、D4、D10、E6、F9、2609.36117），共 35 篇。
- 本轮在本地正文里复核承重句的旧条目：约 28 篇。
- 仅摘要：C12 Sleeper Agents、2509.23886。

**新增条目（相对 v1）：** 17 条，即 A9、A10、A11、B10、C10、C11、C12、F9、H1–H4，以及 C7、C9、D3、D4、E6 从"仅摘要"升为"正文"。

**存活 ≠ 强度：** S1–S4 只经过这一轮（26 条网页检索、4 条引用链、本地语料）。判 A 只说明本轮没搜到。

**边界：**
- Min 的被引列表不全：两个开放索引都只有 17 篇，Google Scholar 无法自动访问。Min 方向的引用链按"部分完成"申报。
- 被引只扫了标题，标题看不出相关的论文可能漏掉。
- 没覆盖的来源：
  - OpenReview 在审稿件；
  - 不在 arXiv 上的会议论文（如 BDBR，只见题名）；
  - 课程项目和博客类材料：只碰到 Zheng & Zen、Beyond Owls 的博客版两份，同类材料系统性漏检；
  - 非英文文献；
  - 并行未公开的工作。
- 时间截止：检索在 2026-11-30 进行。2026-06 之后的论文只能靠检索获得，不能凭记忆核对。

---

## §6 青蒿素原则复审（2026-11-30）

覆盖判定（A/B/C）是事实，不变；改的是解读。原则：先例当支持来引、不当否证；只有事实约束算坏消息；评分主轴是"谁会因此改做法"，不是"谁先说"。

| 条目 | 原解读 | 复审后 |
|---|---|---|
| Zheng & Zen、Betley 2512.09742、Shumailov 2104.09667（顺序决定装不装上） | 坏消息：S3a 已被报告 | **支持（安装侧先例）**：顺序起作用在机制上成立；本课题对象是净化后的复发，属于转化 |
| Qi 2412.07097（只换攻击种子防御就失效） | 部分覆盖 S1 | **支持并加强痛点**：领域已知单种子评测不可靠，只意识到攻击方种子；受害模型训练历史这一轴空着 |
| PersistBD 2610.07510（装上时状态预测能否活过良性 SFT） | "可预测"落点降为 B | **支持、可作基线**：说明"事先知道会不会留下"是真痛点；方法可搬到净化 + RA、跨投毒历史 |
| SoK 2511.13143、TARE 2610.06994、Hair-Trigger 2601.22313 | 部分覆盖 | **支持 M1**：孪生与多安装种子有先例 |
| Min 2410.09838（视觉 EP 3 种子均值低） | 弱反向先例 | **定位用事实**：若 LLM 上相反，是"LLM 与视觉不同"的承重对比；写成矛盾前须先对齐 RA 设置与净化做法 |

**真正的坏消息（只剩事实约束）：** K1 地板效应（须 logit/margin 尺度或水平匹配下比较）；缺"固定投毒历史、只换 EP 种子"一臂；只有 4 个校准种子、未复现；H_cov 强形式受挑战（推导档）。

**谁会改做法：** 用单个投毒模型验收的防御论文（NEEDLE 种子 42、2605.14605 防御种子 42）→ 改用多个投毒历史；每种攻击只发布一个后门模型的基准（BackdoorLLM）→ 发布多训练种子版本；Qi 检查清单 → 加"换受害模型训练种子"；PersistBD 类预测器 → 推广到"净化后会不会复发"。

## §7 增补（2026-12-02，原主线微调三条路的七步查重；详见 nextphase/13_PATHS_ABC）
- E 节补：wsp 2611.19304 第 278–279 行（诚实孪生构造）、第 355 行（≥5 个干净模型）、第 485 行（自适应攻击"It works, and it is free"）、表 VII（同种子孪生；基座行 20–250 仅 Zen 词块，protocol 1–5）、表 IX（1.5B 只有原始值，同时换四样）、附录 C（输入过滤≈权重编辑）。
- E7 2611.34758（第 155–162、629、1328–1340 行）；E8 TRACE 2610.07518（匹配对照 AUROC 0.988，读目标）；E9 2611.35561（基座参照 + 22/30 参照更新，270M，读载荷）；E10 SilentCall 2609.32021 §5.3；E11 WSD 2602.15195；E12 TrojAI 最终报告 2602.07152（LLM 轮 AUC<0.6）；E13 Huster 2411.03445。
- 新 §I 服务商场景：Davies 2502.14828 附录 E/F.2；Halawi 2406.20053 §7；RFTC 2505.23015（Reference-Filtration）；GradSentry 2605.26574；MB-Defense 2601.04448；Backdoor Collapse 2510.10265；OpenAI、Azure 微调安全文档（训练后按类别阈值评测，无参照比较）。
- 新 §J 反演→净化：Haystack 2602.03085（1.5B 全参数 2/3 种子精确；只检测不移除）；BAIT（反演目标；GCG 基线 ROC-AUC 0.62）；SaTML 竞赛 2404.14461（代理触发与真触发零重合）；TDC 2404.13660（recall≈0.16）；LAT 2407.15549 表 3（代理触发 DPO 未清除）；**2510.05169 表 1（GCG 反演触发遗忘残留 36–100%，自述准确触发 0–5%，静态；我核过）**；Min 2410.09838 BTI（视觉，RA 后高复发）；BI-BAU 2606.14078；2603.09772；IsTr 2508.04094；Pal 2504.10185（coreset 遗忘即时相当、重学更脆）；Locphylax 2510.10265；Dummy Backdoor 2606.11648；2606.03785；CSO-LLM 2606.31309；PJBack 2611.29217。
