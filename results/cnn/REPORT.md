# 空间编码 + 卷积 对照实验（附加实验，不改主叙事）

**这份文档只回答一个问题：把 772 维局面特征按 12×8×8 棋盘空间排布后接卷积，MAE 会不会降。**
它不是"树 vs 网络"之争的一部分，不改动、不重解释项目已有的任何结论。

> 文档归属：本结果已进入门面文档——[README](../../README.md) 的「CNN 空间编码扩展」与 [`results/metrics/final_numbers.md`](../metrics/final_numbers.md) 第 5 节只摘要关键数字；实验细节、稳健性说明与复现命令以本文件为准。

---

## 1. 数据与协议（与主项目共用、未改）

| 项 | 值 |
|---|---|
| 特征 | 772 维行棋方视角：`[0:768]` = 12 个 8×8 棋子平面（P,N,B,R,Q,K × 己/彼，rank 8→1、file a→h），`[768:772]` = 易位权（己 K、己 Q、彼 K、彼 Q） |
| 切分 | 未动：train 687,478 / val 83,783 / test 86,561，按 game_id，seed 42 |
| 标签 | **注意单位**：`*_y.npy` 存的已经是 `cp/100`（兵），范围 ±15，`mean|y| = 3.07`。所以协议里的 `MSE(y/100)` 等价于 `MSE(兵)`；本文所有 MAE/RMSE 一律标 **cp** |
| 协议 | Adam lr=1e-3、batch 512、最多 60 epoch、MSE、val MAE 连续 5 epoch 不降即停、回滚最佳；**第一轮不调学习率、不调结构** |
| 数据驻留 | 三个 split 一次性读入显存（uint8），每 epoch 不读盘 |
| 易位 4 位 | **必须补回**，两条路径都跑了：C/D 把 4 位拼到全连接层（68→128）；E 把 4 位做成 4 个常数平面（12+4=16 通道） |
| seed | 0 / 1 / 2，每个数字都是 3 seed 均值 ± 样本标准差（ddof=1） |

## 2. 五格结构

| 格 | 结构 | 参数量 | 相对 A 参数量 |
|---|---|---:|---:|
| A | flat-MLP：772 → 256 → 1，ReLU | 198,145 | 1.00× |
| B | 同 A，但输入先 `reshape(12,8,8)` 再展平（仍是 772） | 198,145 | 1.00× |
| C | conv3x3 12→32→64→64（BN+ReLU）+ 全局平均池化 + 易位拼接 + FC128 | 68,033 | 0.34× |
| D | stem 64 + 6 个残差块 × 64 通道 + GAP + 易位拼接 + FC128 | 459,905 | 2.32× |
| E | conv3x3 16 通道（12 棋子 + 4 易位常数平面）+ GAP + FC128 | 68,673 | 0.35× |

## 3. 防伪与正确性检查（先过闸门，再比结构）

1. **闸门 A vs B（各 seed 0）**：162.34 vs 162.34，差 0.00 cp < 2 cp，通过。
   注意：772 = 768 平面 + 4 易位位，且棋盘本来就是按 12×8×8 平面序展平的，所以 **A 与 B 是构造上恒等的模型**，三个 seed 的 test MAE 逐位相同（162.34/161.23/161.22）。闸门只能证明"没有把展平顺序写错、reshape 往返无损"，不能单独证明"空间布局语义正确"。
2. **FEN 独立校验**：不用项目 `src/features.py`，按 FEN 字符串重新解析 20 行 test 的棋盘与易位字段，逐位比对 `X[:, :768].reshape(12,8,8)` 和 4 个易位位 → **20/20 完全一致**（`results/cnn/input_check.json`）。
3. **reshape 往返**：5000 行 `reshape(12,8,8)→flatten` 与原始 768 维逐位相同。
4. **未见输入子集**（必做防伪 1）：按 772 位全等在 train 中出现过的输入打标，test 中 **85,843 行为"训练集未出现过"**、718 行为见过；seen 行数与既有 `results/metrics/input_overlap_audit.json` 的 `train_test.input.right_rows = 718` 完全一致。下表同时给全 test 与未见子集的 MAE。

## 4. 主表（test n=86,561；3 seed 均值 ± 标准差；MAE 单位 cp）

| 格 | 结构 | 参数量 | test MAE (cp) | 未见输入 MAE (cp, n=85,843) | RMSE (cp) | Spearman | 每 epoch 秒 | 相对 A |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | flat_mlp_772_256 | 198,145 | 161.60 ± 0.64 | 162.54 ± 0.65 | 230.73 ± 0.58 | 0.8070 ± 0.0014 | 2.1 | — |
| B | flat_mlp_reshape_roundtrip | 198,145 | 161.60 ± 0.64 | 162.54 ± 0.65 | 230.73 ± 0.58 | 0.8070 ± 0.0014 | 2.1 | +0.00% |
| C | conv3x3_32_64_64_gap_fc128 | 68,033 | **143.40 ± 2.23** | **144.29 ± 2.21** | 210.60 ± 0.57 | 0.8329 ± 0.0013 | 6.6 | **−11.26%** |
| D | resnet6x64_gap_fc128 | 459,905 | 143.73 ± 0.88 | 144.64 ± 0.89 | 211.07 ± 0.72 | 0.8347 ± 0.0026 | 31.3 | −11.06% |
| E | conv3x3_16ch_castling_planes | 68,673 | 145.52 ± 3.10 | 146.41 ± 3.07 | 212.34 ± 2.15 | 0.8270 ± 0.0059 | 5.6 | −9.95% |

每 seed 明细：

| 格 | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| A | 162.34 | 161.23 | 161.22 |
| B | 162.34 | 161.23 | 161.22 |
| C | 145.97 | 141.90 | 142.33 |
| D | 142.79 | 143.85 | 144.55 |
| E | 148.85 | 142.72 | 145.01 |

## 5. 结论

**空间编码 + 卷积在这个协议下确实把 MAE 降下来了，降幅远超 seed 波动。**

- C 相对 A：**MAE −18.20 cp（−11.26%）**；D：**−17.87 cp（−11.06%）**；E：**−16.07 cp（−9.95%）**。
- 合并 seed 标准差（A 与各格的 √(σ²_A+σ²_格)）分别只有 2.33 / 1.09 / 3.16 cp，差距是它的 **7.8× / 16.3× / 5.1×**——不是 seed 噪声。
- 在"训练集未出现过的输入"子集上同幅：C −18.25 cp、D −17.90 cp、E −16.12 cp，说明优势不是记住重复输入。
- **增益不是参数量堆出来的**：C 的参数量只有 A 的 **0.34×**，却好 11.3%；D 参数量是 A 的 **2.32×**，反而略差于 C。所以"空间结构 + 局部权重共享"本身在起作用，而不是容量。
- E（易位做成 4 个常数平面）比 C（易位拼 FC）差 2.12 cp，合并 seed 标准差 3.82 cp，只有 0.55σ → **易位怎么注入没有显著差别**，两种做法都避开了"漏掉易位权"的不公平。
- 边界：这只说明"在这套 772 维输入 + 这个训练协议 + 这组结构"里卷积更好；没有做"同参数量 MLP"的消融，不能把"空间编码的贡献"和"卷积先验的贡献"分开，也不能外推成 CNN 普遍更强。

## 6. 必须一起读的稳健性说明

先澄清报数口径：**checkpoint 用 val 选，所有 MAE 在 test（n=86,561）上算**，两者不共享数据；val 只看不报。

1. **C/D/E 的 val 曲线有巨大尖峰**（同一 seed 在 146↔286 cp 之间跳），A 只有 163↔169。逐 epoch 诊断（`scripts/diagnose_cnn_instability.py`，`results/cnn/instability_diagnosis.json`）显示这是 **BatchNorm running stats 与权重暂时不同步**造成的评估伪影：同一权重、同一份 val，`model.eval()`（用 running stats）在 epoch 5 给 286.5，而用当前 batch 统计量给 161.9；换 batch 统计量后整条曲线平滑下降，100 cp 级尖峰消失。把 lr 降到 3e-4 尖峰照旧（`results/cnn/_lr3e4/`），所以它与步长无关。
2. **选中的 checkpoint 没有这个问题。** C seed0 的最优 epoch 13 复核（`scripts/diagnose_cnn_instability.py --cell C --seed 0 --epochs 13`）：

   | 口径 | val MAE (cp) | test MAE (cp) |
   |---|---:|---:|
   | `eval()`（running stats，报告口径） | 146.2 | 146.0 |
   | `train()`（batch stats） | 145.6 | 145.1 |

   两者只差 0.6 / 0.9 cp：早停落在统计量已对齐的 epoch 上，所以主表的 143–146 **不是 BN 伪影**。代价是选点噪声把 C/E 的 seed 标准差抬到 2–3 cp（A 只有 0.6 cp），这也是 3 seed 平均的必要性所在。
3. 这个复核只做了 C seed0（D/E 未逐格复核，同法每格 1–2 分钟）。没有采用"评测端 BN 重估"：那会让选点和报数用两套统计量，比原口径更脏；如果第二轮要做，正确做法是训练侧去掉 BN 或换 GroupNorm，而不是在评测端打补丁。
4. 只跑了一轮，lr 与结构都没调；边界见第 5 节最后一条。

## 7. 复现

```powershell
$py = "F:\Experiment\国际象棋局面评估\.venv-cnn\Scripts\python.exe"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

# 闸门（A/B 各 seed 0）
& $py scripts/run_cnn_spatial.py --models A B --seeds 0 --gate

# 主实验：5 格 × 3 seed
& $py scripts/run_cnn_spatial.py --models A B C D E --seeds 0 1 2

# 汇总表
& $py scripts/run_cnn_spatial.py --summarize

# 诊断（可选，用于第 6 节）
& $py scripts/diagnose_cnn_instability.py --cell C --seed 0 --epochs 13
& $py scripts/run_cnn_spatial.py --models A C --seeds 0 --epochs 20 --track-test --out results/cnn/_bias
& $py scripts/analyze_cnn_selection.py
```

产物：`results/cnn/{A..E}/seed{0,1,2}.json`（每次 run 的完整记录）、`{A..E}/aggregate.json`、`summary.json`、`comparison.md`、`gate.json`、`input_check.json`、`selection_bias.json`、`instability_diagnosis.json`。
