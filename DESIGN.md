# 棋感 ChessEval — 技术设计文档

> 面向：新加入的开发者、维护者、AI agent  
> 配套：[README.md](README.md)、[CLAUDE.md](CLAUDE.md)、[docs/data_card.md](docs/data_card.md)、[docs/final_report.md](docs/final_report.md)  
> 最后更新：2026-10-28

---

## 1. 项目概述

### 1.1 一句话

把 Stockfish 的评分当作监督信号，从 FEN 局面学习“轮到走棋一方”的评分；在同一份数据、同一套特征、同一切分和同一指标下，对比材料基线、岭回归和单隐层 BP 网络。

### 1.2 目标

- 从零实现岭回归（闭式解）和单隐层 BP（前向/反向/SGD/早停）。
- 在按对局切分的测试集上，比较线性与非线性模型的 MAE / RMSE / Spearman。
- 分析误差来源：局面悬殊程度、开局/中局/残局、Elo 分层、最差局面。
- 提供可复现的数据、特征、训练、评估、图表和报告。

### 1.3 非目标

- 不做 AlphaZero 式自对弈/强化学习，不做 MCTS。
- 不做完整棋力引擎，不接搜索，不测对弈胜率。
- 不做 Transformer、不做 Web 前端、不做在线服务（CNN 已作为附加实验完成，见 [results/cnn/REPORT.md](results/cnn/REPORT.md)，不改主结论与主叙事）
- 不追求 SOTA，不声称“超越 Stockfish”。

### 1.4 当前状态

- 数据、特征、三个模型、3 seed、误差分析、最终报告均已完成。
- CNN 空间编码附加实验（A–E 五格 × 3 seed）已完成，详见 [results/cnn/REPORT.md](results/cnn/REPORT.md)。
- 75 条测试通过；ruff 全绿。
- 最终报告：[docs/final_report.md](docs/final_report.md)
- 主要结果：

| 模型 | test MAE (cp) | test RMSE | test Spearman |
|---|---:|---:|---:|
| 材料计数基线 | 194.22 | 275.28 | 0.7429 |
| 岭回归 | 174.60 | 246.43 | 0.7823 |
| 单隐层 BP（3 seed） | **165.06 ± 0.64** | **233.72 ± 0.28** | **0.8022** |

---

## 2. 系统架构

```text
data/raw/positions.csv
        │
        ├─ src.data audit ──────────────► docs/data_card.md
        │
        ├─ src.data clean ──────────────► data/processed/positions_clean.parquet
        │
        ├─ src.data split ──────────────► data/splits/split_seed42.json
        │
        └─ src.features build ──────────► data/processed/features/
                                             train_X.npy, val_X.npy, test_X.npy
                                             train_y.npy, val_y.npy, test_y.npy
                                             *_meta.parquet, meta.json
                                                   │
                          ┌────────────────────────┴────────────────────────┐
                          │                                                 │
                  src.baseline                                   src.train --config
                  （材料基线）                                   ├─ linear.yaml
                          │                                      └─ mlp.yaml
                          │                                                 │
                          └──────────────► results/metrics/*.json ◄─────────┘
                                           results/models/*.npz
                                           results/predictions/*.parquet
                                                   │
                                    scripts/make_final_figures.py
                                    scripts/check_report_numbers.py
                                                   │
                                           results/figures/final_*.png
                                           results/metrics/final_*.csv
                                                   │
                                            docs/final_report.md
```

### 2.1 分层

| 层 | 模块 | 职责 |
|---|---|---|
| 数据层 | `src/data.py` | 审计、清洗、按对局切分、生成数据卡 |
| 特征层 | `src/features.py` | FEN → 772 维行棋方视角特征；memmap 分块构建 |
| 指标层 | `src/metrics.py` | MAE / RMSE / Spearman |
| 基线层 | `src/baseline.py` | 材料计数基线 |
| 模型层 | `src/models/linear.py`、`src/models/mlp.py` | 岭回归、单隐层 BP |
| 训练层 | `src/train.py` | 配置加载、λ/lr 选择、训练、测试评估、误差分析、保存 |
| 展示层 | `scripts/*.py`、`docs/*.md` | 最终图表、数字对账、报告 |

### 2.2 关键接口

| 入口 | 作用 |
|---|---|
| `python -m src.data audit` | 生成/刷新数据卡 |
| `python -m src.data clean` | 原始 CSV → 清洗 parquet |
| `python -m src.data split` | 按 `game_id` 生成切分 JSON |
| `python -m src.features build` | 全量特征 → memmap `.npy` |
| `python -m src.baseline` | 材料基线指标 |
| `python -m src.train --config configs/linear.yaml --seed 0` | 岭回归 |
| `python -m src.train --config configs/mlp.yaml` | MLP（3 seed） |
| `python scripts/make_final_figures.py` | 最终图表/汇总表 |
| `python scripts/check_report_numbers.py` | 报告数字对账 |

---

## 3. 仓库结构

```text
棋感 ChessEval/
├─ README.md                  # 快速开始、数据来源、结果摘要
├─ DESIGN.md                  # 本文件：架构与设计决策
├─ CLAUDE.md                  # Agent/贡献者工作规则
├─ requirements.txt
├─ pytest.ini
├─ .gitignore
├─ configs/
│  ├─ linear.yaml
│  └─ mlp.yaml
├─ data/
│  ├─ raw/positions.csv       # 只读，不提交
│  ├─ processed/
│  │  ├─ positions_clean.parquet
│  │  └─ features/            # memmap 特征，生成物
│  └─ splits/split_seed42.json
├─ src/
│  ├─ data.py
│  ├─ features.py
│  ├─ metrics.py
│  ├─ baseline.py
│  ├─ train.py
│  └─ models/
│     ├─ linear.py
│     └─ mlp.py
├─ scripts/
│  ├─ make_final_figures.py
│  └─ check_report_numbers.py
├─ tests/                     # 75 条测试
├─ results/
│  ├─ metrics/                # JSON/CSV/最终数字表
│  ├─ models/                 # npz + meta（不提交）
│  ├─ predictions/            # parquet（不提交）
│  └─ figures/                # final_*.png
└─ docs/
   ├─ data_card.md            # 数据审计结论
   ├─ final_report.md         # 期末报告
   └─ 算法与论文.md            # 理论/论文素材
```

> 工作流性质的任务卡、阶段报告、验收报告已在净化时移除；本文件与 README 是新的入口。

---

## 4. 数据设计

### 4.1 来源与许可

| 项 | 值 |
|---|---|
| 数据集 | Lichess Chess Position Evaluations（Kaggle: `nikitricky/chess-positions`） |
| 页面 | <https://www.kaggle.com/datasets/nikitricky/chess-positions> |
| 文件 | `data/raw/positions.csv`，195,932,899 bytes |
| SHA256 | `5AD3F54319C67F874694841F7F8944B6DB6431CD5CE2B61EE04A55E4381D1D53` |
| 许可 | ODbL 1.0 + DbCL 1.0（v2, 2023-11-04） |

数据不随仓库提交。下载命令见 README。

### 4.2 标签语义（最重要的坑）

`score` 是 **轮到走棋一方** 的评分，不是白方视角。

验证方法：从 FEN 计算材料差，分别与 `score` 求 Pearson 相关：

- 白方材料差：**-0.0044**
- 行棋方材料差：**0.5810**

例：`1.e4` 后轮到黑走，`score=-35` 表示黑方略差，即白方略优。  
因此特征也必须做行棋方视角编码，不能混用白方视角。

其他字段：

- `mate` 与 `score` 互补；回归过滤 `mate` 行。
- `playing` 是“走到当前局面的上一步”，不是下一手，不作为特征。
- `white_result` / `black_result` / `white_elo` / `black_elo` / `opening` / `termination` 只用于分析，不作为特征。

### 4.3 清洗与切分

固定顺序：

1. `score` 非空（过滤 mate）
2. `depth ∈ [15, 60]`
3. `abs(score) ≤ 1500`
4. 按 `fen` 去重（保留首条）
5. 按 `game_id` 分组切分，绝不按行随机切

结果：

| 集合 | 对局数 | 局面数 |
|---|---:|---:|
| train | 13,071 | 687,478 |
| val | 1,633 | 83,783 |
| test | 1,635 | 86,561 |
| 合计 | 16,339 | 857,822 |

切分文件：`data/splits/split_seed42.json`（seed=42，80/10/10，保存完整 game_id 列表与数据 hash）。

### 4.4 目标

```text
y = clip(score, -1500, 1500) / 100
```

单位“兵”，范围 `[-15, 15]`；报告指标换算成 cp（×100）。

### 4.5 泄漏控制

- 先 FEN 去重，避免同一局面在不同对局中重复计权；
- 按 `game_id` 切分，保证同一盘棋只落在一份数据；
- 特征不使用 `playing`、`opening`、结果、Elo、termination；
- 测试集只在最终评估使用一次；
- 所有实验沿用同一个 `split_seed42.json`。

---

## 5. 特征设计

### 5.1 维度与顺序

| 区段 | 维度 | 内容 |
|---|---:|---|
| `[0:384]` | 384 | 己方 6 个棋子平面：P, N, B, R, Q, K |
| `[384:768]` | 384 | 对方 6 个棋子平面：P, N, B, R, Q, K |
| `[768:772]` | 4 | 易位权：己方 K、己方 Q、对方 K、对方 Q |

- `dtype=uint8`，0/1。
- 平面按 rank 8→1、file a→h 展平：
  `row = 7 - square_rank(sq)`，`col = square_file(sq)`，`idx = row*8+col`。
- 行棋方视角：轮到白走，前 384 维是白棋；轮到黑走，前 384 维是黑棋。

v1 的棋子格点使用绝对棋盘坐标，黑方行棋时未纵向翻转。颜色交换并纵向镜像后，棋子平面对应纵向翻转，四个己方、对方易位位保持对应，完整向量通常不同。训练集分层抽样 1,200 例均验证该关系，审计见 `results/metrics/feature_symmetry_audit.json`。v2朝向规范化与验证对照已完成，执行结果见 `results/encoding_ablation/summary.json`。
- v1 不编码 en passant（已知局限）。
- 解析统一用 `chess.Board(fen)`；非法 FEN 抛 `ValueError`。

### 5.2 构建方式

`src.features.write_features`：

- 按 `game_id` 从 split JSON 分配三份；
- 每 20,000 行一个 chunk；
- `np.lib.format.open_memmap` 直接写 `.npy`，避免一次性 662MB 全矩阵；
- 同时保存 `*_y.npy` 和 `*_meta.parquet`（`fen, game_id, target_pawn`）；
- 构建后固定 seed=0 抽 1,002 行与 `fen_to_features` 逐行比对；
- `meta.json` 记录 feature_version、形状、源文件 hash、耗时。

产物约 685MB，不入库。

---

## 6. 模型设计

### 6.1 材料基线

- 子力值：P=1, N=3, B=3, R=5, Q=9（兵为单位）；
- 行棋方视角做差，×100 得 cp；
- 不训练，作为最低门槛；
- test MAE 194.22 cp。

### 6.2 岭回归

模型：

\[
\hat y = Xw+b,\qquad
L=\|Xw+b-y\|_2^2+\lambda\|w\|_2^2
\]

- bias 不惩罚；
- 增广矩阵 `Xa=[X,1]`；
- 分块累积 `A=Xa^T Xa`、`c=Xa^T y`；
- `A += λ diag(1,...,1,0)`，解 `A θ = c`；
- λ 网格 `[1e-6, 1e-5, 1e-4, 1e-3, 1e-2]`，只看验证集；
- 条件数 >1e11 的 λ 拒绝（1e-6、1e-5 被拒），选 1e-4；
- 确定性闭式解，不需要多 seed；
- test MAE 174.60 cp。

### 6.3 单隐层 BP

结构：

```text
772 → 256（ReLU）→ 1
```

- He 初始化；bias 0；
- 损失 MSE + L2，bias 不惩罚；
- 手写前向/反向；
- mini-batch SGD，batch=256，lr=0.01，L2=1e-4；
- 最多 30 epochs，验证 MAE 连续 3 epoch 不降则早停，恢复最佳权重；
- 3 seed：0/1/2；test MAE 165.06 ± 0.64 cp；
- 梯度检查最大相对误差 2.54e-10；256 条过拟合 MAE 7.9e-05 cp。

### 6.4 为什么不用 Adam/Dropout/BatchNorm

课程范围是教材第 3、5 章；SGD + L2 + 早停足够展示 BP 的核心。  
不引入额外组件，减少“调包”与不可解释的复杂度。

### 6.5 评估协议

- 指标：MAE、RMSE、Spearman（cp）；
- 线性/材料：单值；
- MLP 使用三个 seed 的均值与样本标准差（ddof=1），反映固定切分下的训练波动。跨切分与跨数据集的不确定性尚未测量。
- 测试集只在超参数确定后评估一次；
- 预测保存为 parquet，便于复算与误差分析；
- 所有主数字写入 `results/metrics/*.json`，报告只引用这些文件。

---

## 7. 实验结果

### 7.1 主结果

| 模型 | test MAE | test RMSE | Spearman |
|---|---:|---:|---:|
| 材料基线 | 194.22 | 275.28 | 0.7429 |
| 岭回归 | 174.60 | 246.43 | 0.7823 |
| MLP（3 seed） | **165.06 ± 0.64** | **233.72 ± 0.28** | **0.8022** |

- MLP 相对线性：MAE −9.55 cp（−5.47%）；
- MLP 相对材料：MAE −29.16 cp（−15.01%）。

### 7.2 误差结构

- `|score|` 越大误差越大：均势桶 89 cp，`>1000` 桶 395 cp；
- 开局 140 cp，中局 212 cp，残局 239 cp；
- 最差 20 例最大误差约 1920 cp，出现符号反转；
- 说明静态评估缺少战术搜索。

图表见 `results/figures/final_*.png`；完整分析见 `docs/final_report.md`。

---

## 8. 复现

```powershell
# 0) 环境
E:\anaconda\python.exe -c "import numpy, pandas, chess, sklearn; print('env ok')"

# 1) 数据审计、清洗、切分
E:\anaconda\python.exe -m src.data audit --input data/raw/positions.csv --out docs/data_card.md
E:\anaconda\python.exe -m src.data clean --input data/raw/positions.csv --out data/processed/positions_clean.parquet
E:\anaconda\python.exe -m src.data split --input data/processed/positions_clean.parquet --out data/splits/split_seed42.json --seed 42

# 2) 特征（约 106 秒，约 685MB）
E:\anaconda\python.exe -m src.features build --parquet data/processed/positions_clean.parquet `
  --split data/splits/split_seed42.json --out data/processed/features --chunk-size 20000

# 3) 三个模型
E:\anaconda\python.exe -m src.baseline --parquet data/processed/positions_clean.parquet `
  --split data/splits/split_seed42.json --out results/metrics/material_baseline.json
E:\anaconda\python.exe -m src.train --config configs/linear.yaml --seed 0
E:\anaconda\python.exe -m src.train --config configs/mlp.yaml

# 4) 测试与 lint
E:\anaconda\python.exe -m pytest -q
E:\anaconda\python.exe -m ruff check src tests

# 5) 图表与数字对账
E:\anaconda\python.exe scripts/make_final_figures.py
E:\anaconda\python.exe scripts/check_report_numbers.py
```

预期：

- `pytest` 75 passed；
- MLP test MAE 165.06 ± 0.64 cp；
- 线性 test MAE 174.60 cp；
- 图表/表格写入 `results/figures/`、`results/metrics/`。

---

## 9. 关键设计决策

| 决策 | 理由 | 代价 |
|---|---|---|
| 行棋方通道编码 | 己方、对方通道与 `score` 语义一致，位置使用绝对坐标 | 黑方朝向未规范化，未显式提供行棋方位，需要直接测试通道与落位 |
| 先 FEN 去重，再按 `game_id` 切 | 防止同一局面/同一盘棋泄漏 | 会丢弃跨对局的重复局面 |
| 过滤 `mate`、截断 `abs(score)≤1500` | 回归只学连续评分；极端值主导 MSE | 不能评估将杀/极端局面 |
| 线性用闭式解 | 确定性强、可解释、无需调 lr | 条件数高；正则化解唯一，需关注数值敏感性与权重解释边界 |
| 特征用 memmap uint8 | 662MB 可控；避免全矩阵 float64 | 需要分块代码；磁盘占用 |
| MLP 用 SGD + L2 + 早停 | 教材范围；可解释；避免调包 | 收敛慢；对 lr 敏感 |
| 只对 MLP 做 3 seed | 线性确定性；MLP 有初始化/批次随机性 | 线性没有方差估计 |
| 不接搜索/不做对弈 | 控制范围；评估器不是完整引擎 | 不能证明“下棋更强” |

---

## 10. 质量保证

- `pytest -q`：75 passed；
- `ruff check src tests`：全绿；
- 特征构建后抽 1,002 行与逐行编码比对；
- 材料基线用独立 FEN 解析器复算；
- 线性/MLP 用保存模型重算 test，与 JSON 逐位一致；
- 数据、切分、特征 meta、模型、预测均记录 SHA256；
- `scripts/check_report_numbers.py` 对账报告主数字；
- 测试集只在最终评估使用一次。

---

## 11. 局限与未来工作

### 局限

1. 静态评估，无搜索；战术/王暴露局面会出现大误差甚至符号反转。
2. 原主实验为 `772→256→1`，补充验证实验测试三个 ReLU 宽度及同宽度恒等激活。其他结构和优化策略仍待研究。
3. 标签截断 `|score|≤1500`，`mate` 被过滤；不能评估将杀。
4. 数据是 Lichess 196MB 子集，含 Time forfeit；不代表慢棋/人类分布。
5. 无 en passant、无历史信息；Elo 两端样本少。
6. 线性条件数约 3.9e10，当前正则化问题有唯一解，需关注数值敏感性与权重解释边界。

### 未来工作

- Transformer 直接吃棋盘（CNN 已完成，见 [results/cnn/REPORT.md](results/cnn/REPORT.md)）；
- 评估 + alpha-beta/MCTS，测对弈胜率；
- hidden 消融、数据增广、按 Elo 分层训练；
- 多任务：评分 + 胜负 + 最佳着法；
- 更完整的特征（en passant、王安全、兵形）。

---

## 12. 文档地图

| 文档 | 用途 |
|---|---|
| [README.md](README.md) | 快速开始、复现命令、结果摘要 |
| [DESIGN.md](DESIGN.md) | 本文件：架构、数据/特征/模型设计、决策 |
| [CLAUDE.md](CLAUDE.md) | Agent/贡献者工作规则 |
| [docs/data_card.md](docs/data_card.md) | 数据审计、字段、分布、切分 |
| [docs/final_report.md](docs/final_report.md) | 期末报告全文 |
| [docs/算法与论文.md](docs/算法与论文.md) | 线性/BP 知识点与相关论文 |
| [results/metrics/final_numbers.md](results/metrics/final_numbers.md) | 报告数字对账表 |

---

## 13. 维护指南

- **加特征**：更新 `FEATURE_DIM`、`features.py`、`tests/test_features.py`、`DESIGN.md` 第 5 节；重跑特征与所有模型，更新指标/报告。
- **改模型**：新增 config + 模型类 + 测试；不要改测试集；不要覆盖旧结果，写到新文件。
- **重跑实验**：先确认数据/切分 hash 未变；在干净工作区跑；记录 `git_commit`/`git_dirty`。
- **改数据**：不要原地改 `data/raw`；清洗规则变更要更新 data card、DESIGN、测试，并重跑全部实验。
- **版本管理**：当前副本未包含 `.git`；如需团队协作，建议 `git init` 后先提交代码/文档，不提交 `data/raw`、`data/processed`、`results/models`、`results/predictions`。
- **新增文档**：优先放 `docs/`，并在 README/DESIGN 的文档地图登记；不要恢复任务卡/阶段验收文件。

## v2编码与验证对照补充

v1为默认编码，v2_stm_vertical在黑方行棋时纵向翻转棋子平面。版本选择贯穿编码、批量构建、抽样核验、训练元数据和模型加载。完成标记为false的特征目录会被训练入口拒绝。显式输入版本与模型版本不匹配时，版本核验入口报错。

S5保持行序、标签、切分和训练参数一致，完成两个版本共八次拟合。MLP平均验证MAE下降且种子波动增大，岭回归在完整与公共验证范围上均降低MAE。详见 `results/encoding_ablation/summary.json`。S4清单对应其训练时代码，S5新增了代码快照用于后续历史审计。
