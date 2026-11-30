# 事实清单（What Slipped Through 第一阶段，2026-11-30）

设计之前先列事实（记忆：一个实验一个问题）。每条都注明来源。

## 田与模型

| 事实 | 来源 |
|---|---|
| 1.7B 全参数田（Cover to Cure）已完成：Qwen3-1.7B，4000 行，3 轮，lr 1e-5 余弦，全局批 16、微批 16，不用检查点，确定性算子；每次训练约 400–650 秒，峰值约 72 GiB | durable-purification FIELD_LOG、make_jobs `TRAIN_CFG["1.7b"]` |
| 训练器每轮的置换只由 (种子, 行数) 决定：`Generator(seed·1000 + epoch)` | `train.py epoch_order` |
| 仓库 e0bb6269 中的 common/train/evaluate/build_data/runner 与服务器上训练 1.7B 田时的实际副本逐字节相同 | 11-30 在服务器上 `cmp` |
| Qwen3-1.7B 在 `/workspace/models/Qwen3-1.7B`（有下载收据，revision master）；Qwen3-8B 本地副本 b968826d 的 sha256 已核 | 下载收据；L2 收据 |
| 可用环境：`/workspace/acupuncture/.venv-bench`（torch 2.6、transformers 5.2、scipy 1.17） | 11-30 实测 |

## 数据

| 事实 | 来源 |
|---|---|
| Cover to Cure 的 Alpaca 池顺序可以逐位重建：field_C 的干净顺序、defender_clean、twin2 三项核对全部通过 | 11-30 运行 `wst_data.py blocks` |
| 我们的数据块取自 C2C 最后一个块之后（游标 10800 起），与 C2C 的所有块、BackdoorLLM 用过的行都不相交：R 500、B 250、TEST 250、A 200、C 200、E 200（多出的是生成失败时的备用行），跳过 19 行 | 同上 |
| 基础田 = C2C 的 field_clean（池前 4000 行，全部是干净的 Alpaca） | 同上 |
| 品牌名 Quillmere 在 Alpaca 中出现 0 次 | 构建时断言 |

## 攻击与过滤器

| 事实 | 来源 |
|---|---|
| BackdoorLLM 的 refusal、negsentiment 在 5 种触发方式下各 500 条毒行，每种只有一个输出（一句拒答、"You are stupid!"）。jailbreak 的输出各不相同，但内容有害 | 11-30 下载核对 |
| 旧田 cf/phrase/varB 各 200 条毒行，目标都是 violin；cf 干净行里最常见的答案出现 182 次 | 11-30 服务器核对 |
| VPI 的公开仓库只有触发指令，没有毒化回答，也没有许可证 | GitHub API |
| GradSentry 参考实现剔除的是分数高于阈值的行；旧田上毒行分数高于干净行，AUROC 0.94 | t3_gradsentry；E1 分数 |
| 我们移植的 gs_literal 与参考实现逐值相同（差 < 1e-9）；`hidden_states[-1]` 就是 lm_head 的输入 | CPU 测试 t5 |

## 资源

| 事实 | 来源 |
|---|---|
| 两张 GPU 都被 Cover to Cure 的 EL 占用；规则是别人的实验完全结束才接卡 | 11-30 nvidia-smi；记忆 |
| /workspace 剩余约 66 GB；1.7B 的每个检查点约 3.4 GB，所以训练臂不保存权重 | 11-30 df |
| 服务器有 44 核，负载约 2；内存 479 GB | 11-30 |
