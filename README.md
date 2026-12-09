# 国际象棋局面评估：从 Stockfish 标注中学习线性与非线性评估器

用 **857,822 个 Stockfish 标注局面**，从零实现**岭回归**与**单隐层 BP 网络**，学习“轮到走棋一方”的局面评分，并在按对局切分的测试集上做受控对比。

这不是 AlphaZero，也不是强化学习；任务是对 Stockfish 评估函数的**监督学习（蒸馏）**。

## 数据来源与许可

| 项 | 值 |
|---|---|
| 数据集 | Lichess Chess Position Evaluations（Kaggle: `nikitricky/chess-positions`） |
| 页面 | <https://www.kaggle.com/datasets/nikitricky/chess-positions> |
| 文件 | `data/raw/positions.csv`，195,932,899 bytes |
| SHA256 | `5AD3F54319C67F874694841F7F8944B6DB6431CD5CE2B61EE04A55E4381D1D53` |
| 许可 | Kaggle 标注：Database: Open Database License (ODbL) 1.0；Contents: Database Contents License (DbCL) 1.0（v2, 2023-11-04） |

数据不随仓库提交。下载后放到 `data/raw/positions.csv`：

```powershell
kaggle datasets download -d nikitricky/chess-positions -p data/raw --unzip
```

数据含用户名与 Elo。本项目只做聚合分析，报告与图表不输出具体用户名。

## 环境

- Python 3.13.9（`E:\anaconda\python.exe`）
- numpy 2.3.5 / pandas 2.3.3 / scipy 1.16.3 / scikit-learn 1.7.2（仅切分与指标）
- chess 1.11.2（python-chess）/ pyarrow 21.0.0 / PyYAML 6.0.3
- matplotlib 3.10.6 / pytest 8.4.2 / ruff 0.12.0
- CNN 附加实验使用独立环境 `.venv-cnn`（torch 2.14.1+cu126 / torchvision 0.29.1+cu126，RTX 4060 Laptop），依赖见 [`requirements-cnn.txt`](requirements-cnn.txt)，安装与验收记录见 [docs/cuda_env.md](docs/cuda_env.md)

```powershell
E:\anaconda\python.exe -m pip install -r requirements.txt

# CNN 附加实验（独立 venv，不污染上面的环境）
.venv-cnn\Scripts\python.exe -m pip install -r requirements-cnn.txt --index-url https://download.pytorch.org/whl/cu126
```

## 目录

```text
DESIGN.md                架构与设计决策
CLAUDE.md                Agent/贡献者工作规则
configs/                 linear.yaml, mlp.yaml
data/raw/                positions.csv（只读，不提交）
data/processed/          positions_clean.parquet, features/（生成物）
data/splits/             split_seed42.json
src/
  data.py                audit / clean / split
  features.py            FEN -> 772 维特征；分块 memmap 构建
  metrics.py             MAE / RMSE / Spearman
  baseline.py            材料基线
  models/linear.py       岭回归（闭式解）
  models/mlp.py          单隐层 BP（前向/反向/SGD/早停）
  train.py               linear / mlp 训练入口
scripts/
  make_final_figures.py  最终图表与汇总表
  check_report_numbers.py 数字对账
tests/                   75 条测试
docs/                    final_report.md、data_card.md、算法与论文.md
results/                 metrics / models / predictions / figures /
                         architecture_ablation / encoding_ablation / cnn
```

## 复现

```powershell
# 0) 环境
E:\anaconda\python.exe -c "import numpy, pandas, chess, sklearn; print('env ok')"

# 1) 数据审计、清洗、切分（需要 data/raw/positions.csv）
E:\anaconda\python.exe -m src.data audit --input data/raw/positions.csv --out docs/data_card.md
E:\anaconda\python.exe -m src.data clean --input data/raw/positions.csv --out data/processed/positions_clean.parquet
E:\anaconda\python.exe -m src.data split --input data/processed/positions_clean.parquet --out data/splits/split_seed42.json --seed 42

# 2) 772 维全量特征（约 106 秒，约 685 MB）
E:\anaconda\python.exe -m src.features build --parquet data/processed/positions_clean.parquet `
  --split data/splits/split_seed42.json --out data/processed/features --chunk-size 20000

# 3) 材料基线、线性、MLP
E:\anaconda\python.exe -m src.baseline --parquet data/processed/positions_clean.parquet `
  --split data/splits/split_seed42.json --out results/metrics/material_baseline.json
E:\anaconda\python.exe -m src.train --config configs/linear.yaml --seed 0
E:\anaconda\python.exe -m src.train --config configs/mlp.yaml

# 4) 测试与 lint
E:\anaconda\python.exe -m pytest -q
E:\anaconda\python.exe -m ruff check src tests

# 5) 最终图表与数字对账
E:\anaconda\python.exe scripts/make_final_figures.py
E:\anaconda\python.exe scripts/check_report_numbers.py

# 6) 相同模型输入重叠审计与测试集分层评价
E:\anaconda\python.exe scripts/audit_input_overlap.py
```

> MLP 固定运行 `configs/mlp.yaml` 的 `seeds: [0,1,2]`；`--seed` 参数只对 linear 生效。

## 主要结果（test，n=86,561）

| 模型 | MAE (cp) | RMSE (cp) | Spearman |
|---|---:|---:|---:|
| 材料计数基线 | 194.22 | 275.28 | 0.7429 |
| 岭回归 | 174.60 | 246.43 | 0.7823 |
| 单隐层 BP（3 seed） | **165.06 ± 0.64** | **233.72 ± 0.28** | **0.8022** |

- MLP 相对线性：MAE 降低 **5.47%**；
- MLP 相对材料：MAE 降低 **15.01%**；
- 原主实验在验证集选好配置后评价测试集，之后增加输入重叠诊断。
- MLP 的标准差采用 `ddof=1`，描述固定切分与配置下三个 seed 的训练波动。现有比较未隔离非线性、容量、优化和正则化的贡献。

## CNN 空间编码扩展（附加实验，test n=86,561）

把 772 维特征按 `(12, 8, 8)` 还原成棋盘平面后接卷积，与**同一份输入**的展平 MLP 做受控对照（独立 `.venv-cnn`，torch + Adam 1e-3，batch 512，3 seed）：

| 格 | 结构 | 参数量 | test MAE (cp) | 未见输入 MAE (cp) | 相对 A |
|---|---|---:|---:|---:|---:|
| A | 展平 MLP `772→256→1` | 198,145 | 161.60 ± 0.64 | 162.54 | — |
| **C** | **conv3×3 32→64→64 + GAP + FC128** | **68,033** | **143.40 ± 2.23** | **144.29** | **−11.26%** |
| D | ResNet 6×64 + GAP + FC128 | 459,905 | 143.73 ± 0.88 | 144.64 | −11.06% |
| E | conv3×3 16 通道（易位做成常数平面） | 68,673 | 145.52 ± 3.10 | 146.41 | −9.95% |

**结论：同一个输入、同一套训练设置，只把排布从"展平"换成"卷积"，MAE 从 161.60 降到 143.40（−11.26%），而参数量只有全连接基线的 34%。** 增益不是容量堆出来的——ResNet 加深到 6 块残差、参数 2.32 倍，反而略差于 C。

- B 格（同 A，输入做 `(12,8,8)` 往返）与 A 逐位相同，只用于证明 reshape 无损，故不单列。
- 在"训练集未出现过输入"的 85,843 条测试样本上同幅改善：C 144.29 vs A 162.54，排除"背下重复局面"。
- **口径提醒**：A 的 161.60 是 torch/Adam 同框架重训基线，与上文 numpy/SGD 主实验的 165.06 **不可直接对比**；写报告或答辩时按阶段各引各的基线。
- 完整细节与稳健性说明（含 BN 震荡复核）：[results/cnn/REPORT.md](results/cnn/REPORT.md)；对照表 [comparison.md](results/cnn/comparison.md)；复现入口 [`scripts/run_cnn_spatial.py`](scripts/run_cnn_spatial.py)。

## 已知限制

### 相同模型输入的补充核查

完整 FEN 去重与按对局切分后，训练与测试仍共有 710 种相同的 772 维输入，涉及 718 条测试记录（0.8295%）。当前编码省略了部分 FEN 字段，因此完整 FEN 不同仍可能得到相同输入。

在训练集中未出现输入的 85,843 条测试样本上，材料基线、岭回归、MLP 的 MAE 分别为 195.40、175.61、166.04 ± 0.68 cp。MLP 相对岭回归降低 5.45%，模型排序与完整测试集一致。这是查看原测试结果后的补充诊断，子集仍可能包含相似局面。

统计和各模型 MAE、RMSE、Spearman 见[审计记录](results/metrics/input_overlap_audit.json)与[分层评价表](results/metrics/input_overlap_comparison.csv)。审计脚本核验对局归属、标签、预测关联及原指标，并记录输入文件 SHA256。

### 其他限制

- v1 按行棋方分配己方、对方通道，坐标方向保持绝对棋盘朝向。抽样 1,200 个训练局面，均验证镜像后的平面纵向翻转关系，完整向量精确相等数为 0。详见[编码审计记录](results/metrics/feature_symmetry_audit.json)，复现命令为 `E:/anaconda/python.exe scripts/audit_feature_symmetry.py`。v2 朝向对照见最终报告第4.10节。

- 静态评估，不含搜索，最差样本出现大误差与符号反转，具体原因尚需局面与引擎分析。
- 原主实验使用 `772→256→1`。新增验证对照测试 ReLU 宽度 64、128、256 及 256 维恒等激活，完整结果见 `results/architecture_ablation/summary.json`。
- 标签截断在 `|score| ≤ 1500`，`mate` 行被过滤；不能评估将杀。
- 数据是 Lichess 子集，含 `Time forfeit`，不代表慢棋分布。
- 无 en passant、无历史信息；Elo 两端样本少。
- 线性模型条件数约 `3.9e10`，当前正则化问题有唯一解，需关注数值敏感性与权重解释边界。

## 文档

- 技术设计/架构：[DESIGN.md](DESIGN.md)
- 最终报告：[docs/final_report.md](docs/final_report.md)
- 数据卡：[docs/data_card.md](docs/data_card.md)
- 算法/论文素材：[docs/算法与论文.md](docs/算法与论文.md)
- 数字对账：[results/metrics/final_numbers.md](results/metrics/final_numbers.md)
- CNN 附加实验：[results/cnn/REPORT.md](results/cnn/REPORT.md)

## 隐藏层与激活函数补充实验

固定 v1 编码与训练参数，完成四种配置各三个 seed，共 12 次拟合。完整验证集 MAE 分别为 ReLU 64 维 172.91 ± 15.07 cp、128 维 170.28 ± 6.68 cp、256 维 166.27 ± 0.88 cp，恒等激活 256 维为 180.82 ± 4.66 cp。同 seed 的三对激活比较均支持本训练方案下的 ReLU 配置，具体解释见最终报告第 4.9 节。

S4入口为 `E:/anaconda/python.exe scripts/run_architecture_ablation.py`，恢复执行要求匹配其清单记录的代码与数据。S5扩展核心代码后，当前源文件与S4冻结时版本存在差异，S4清单保留训练时记录。详见[汇总](results/architecture_ablation/summary.json)和[对比图](results/architecture_ablation/width_comparison.png)。本次主分析使用验证集，S4测试补充评价待实施，后续S5已完成v2朝向验证实验。耗时是受本机负载影响的观察值。

## v2 朝向规范化对照

S5完成八次验证拟合。岭回归的完整验证MAE从175.79降至171.71 cp，MLP从166.27 ± 0.88变为164.48 ± 6.13 cp。MLP均值下降但种子波动增大。两个版本使用相同的82,951条公共子集后，岭回归MAE为177.04与172.92 cp，MLP为167.52 ± 0.95与165.76 ± 6.18 cp。

```powershell
E:/anaconda/python.exe -m src.features build --version v2_stm_vertical --out data/processed/features_v2_stm_vertical
E:/anaconda/python.exe scripts/run_encoding_ablation.py
```

特征构建使用独立目录与完成标记。实验恢复要求冻结代码、数据和环境一致。版本比较见[汇总](results/encoding_ablation/summary.json)。模型加载支持 `expected_feature_version`，预测支持显式 `feature_version`，用于核验带有可信版本信息的输入。历史缺少版本字段的模型按v1兼容。
