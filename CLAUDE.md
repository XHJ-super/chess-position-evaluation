# CLAUDE.md — 棋感 ChessEval 工作规则

> 面向：AI agent、贡献者、维护者  
> 项目根目录：`F:\Experiment\棋感 ChessEval`  
> **先读**：[README.md](README.md)、[DESIGN.md](DESIGN.md)、[docs/data_card.md](docs/data_card.md)  
> 旧的任务卡、阶段报告、验收报告已移除；不要恢复这类工作流文件。

---

## 1. 项目一句话

用 857,822 个 Stockfish 标注局面，从零实现**岭回归**和**单隐层 BP 网络**，学习“轮到走棋一方”的局面评分，并在按对局切分的测试集上比较 MAE / RMSE / Spearman。

这不是 AlphaZero，也不是强化学习；任务是对 Stockfish 评估函数的**监督学习（蒸馏）**。

---

## 2. 技术栈（固定）

| 组件 | 版本 | 用途 |
|---|---:|---|
| Python | 3.13.9 | 统一用 `E:\anaconda\python.exe` |
| numpy | 2.3.5 | 核心数值/算法 |
| pandas | 2.3.3 | 数据审计/清洗 |
| scipy | 1.16.3 | 统计/指标辅助 |
| scikit-learn | 1.7.2 | **仅限**切分/指标；禁止拟合核心模型 |
| matplotlib | 3.10.6 | 图表（Agg） |
| chess | 1.11.2 | FEN/合法走法（python-chess） |
| pyarrow | 21.0.0 | parquet |
| PyYAML | 6.0.3 | 配置（`safe_load`） |
| pytest | 8.4.2 | 测试 |
| ruff | 0.12.0 | lint |

禁止引入 torch/tensorflow/jax/keras/xgboost/lightgbm/transformers/diffusers。  
禁止在 agent 任务中临时 `pip install`；缺依赖先报告。  
`requirements.txt` 必须固定精确版本。

---

## 3. 仓库地图

```text
README.md              快速开始/复现/结果
DESIGN.md              架构、数据/特征/模型设计、决策
CLAUDE.md              本文件
configs/               linear.yaml, mlp.yaml
data/raw/              positions.csv（只读，不提交）
data/processed/        parquet + features/（生成物，不提交）
data/splits/           split_seed42.json（实验契约，提交）
src/data.py            audit / clean / split
src/features.py        FEN -> 772 维特征 / memmap 构建
src/metrics.py         MAE / RMSE / Spearman
src/baseline.py        材料基线
src/models/linear.py   岭回归（闭式解）
src/models/mlp.py      单隐层 BP（前向/反向/SGD/早停）
src/train.py           linear / mlp 训练入口
scripts/               最终图表、数字对账
tests/                 75 条测试
results/               metrics / models / predictions / figures
docs/                  data_card, final_report, 算法与论文
```

---

## 4. 数据契约（不要改）

- `data/raw/positions.csv` 只读；SHA256 `5AD3F54319C67F874694841F7F8944B6DB6431CD5CE2B61EE04A55E4381D1D53`。
- `score` 是**行棋方视角**，不是白方视角。
- `mate` 与 `score` 互补；回归过滤 `mate` 行。
- `playing` 是上一步，不是下一手，不作为特征。
- 清洗顺序：`score` 非空 → `depth ∈ [15,60]` → `|score|≤1500` → FEN 去重 → 按 `game_id` 切分。
- 切分固定 `seed=42`，80/10/10：
  - train 13,071 盘 / 687,478 局面
  - val 1,633 盘 / 83,783 局面
  - test 1,635 盘 / 86,561 局面
- 目标：`clip(score, -1500, 1500) / 100`，单位“兵”；报告用 cp。
- 特征：772 维行棋方视角（12 个棋子平面 + 4 个易位位）；v1 不含 en passant。
- 禁止把 `playing`、`opening`、结果、Elo、termination、日期放进特征。
- 禁止按行随机切分；禁止用 test 调参。

---

## 5. 常用命令

```powershell
# 环境
E:\anaconda\python.exe -c "import numpy, pandas, chess, sklearn; print('env ok')"

# 数据
E:\anaconda\python.exe -m src.data audit --input data/raw/positions.csv --out docs/data_card.md
E:\anaconda\python.exe -m src.data clean --input data/raw/positions.csv --out data/processed/positions_clean.parquet
E:\anaconda\python.exe -m src.data split --input data/processed/positions_clean.parquet --out data/splits/split_seed42.json --seed 42

# 特征
E:\anaconda\python.exe -m src.features build --parquet data/processed/positions_clean.parquet `
  --split data/splits/split_seed42.json --out data/processed/features --chunk-size 20000

# 模型
E:\anaconda\python.exe -m src.baseline --parquet data/processed/positions_clean.parquet `
  --split data/splits/split_seed42.json --out results/metrics/material_baseline.json
E:\anaconda\python.exe -m src.train --config configs/linear.yaml --seed 0
E:\anaconda\python.exe -m src.train --config configs/mlp.yaml

# 测试与 lint
E:\anaconda\python.exe -m pytest -q
E:\anaconda\python.exe -m ruff check src tests

# 图表/对账
E:\anaconda\python.exe scripts/make_final_figures.py
E:\anaconda\python.exe scripts/check_report_numbers.py
```

MLP 固定运行 `configs/mlp.yaml` 的 `seeds: [0,1,2]`；`--seed` 只对 linear 生效。

---

## 6. 代码规则

- Python 3.13，4 空格，行宽 100；公共函数写类型标注；复杂函数 docstring 注明形状。
- 路径用 `pathlib.Path`；不要硬编码 `F:\...`；项目根用 `PROJECT_ROOT = Path(__file__).resolve().parents[1]`。
- 文本文件统一 `encoding="utf-8"`；CSV 显式指定编码。
- 库代码用 `logging`，CLI 入口可以 `print` 摘要。
- 随机数用 `np.random.default_rng(seed)`；禁止全局 seed。
- 浮点比较用 `np.isclose`/`np.allclose`。
- 运行期校验用 `ValueError`/`RuntimeError`；`assert` 只用于测试/不变量。
- 禁止 `eval`/`exec`、`pickle.load`、`shell=True`、`yaml.load` 不带 Loader、硬编码密钥、`verify=False`、路径拼接穿越。
- 大文件必须 `usecols`/`dtype`/分块；特征用 memmap。
- 图表用 `matplotlib.use("Agg")`；中文字体 `Microsoft YaHei`/`SimHei`。
- 不要建 `utils.py` 垃圾桶；函数放对应模块。
- 不要修改 `data/raw`、`data/splits`、`results/metrics/*.json` 来“凑”结果。

---

## 7. 实验纪律

1. 核心算法从零实现；sklearn 只做切分/指标。
2. 先材料基线，再线性，再 MLP。
3. 线性：岭回归闭式解，λ 只看验证集；条件数 >1e11 的 λ 拒绝。
4. MLP：772→256→1，ReLU，MSE+L2，SGD，早停；3 seed。
5. 梯度检查相对误差 <1e-5；256 条小批量过拟合 <10 cp。
6. 测试集只在超参数确定后评估一次；禁止 test 调参。
7. 报告数字必须能追溯到 `results/metrics/*.json` 或 CSV。
8. 不写没跑过的实验（数据效率、特征消融、对弈胜率均未跑）。
9. 不声称“超越 Stockfish”“会下棋”；这是静态评估器。
10. 重新训练时记录 `git_commit` 和 `git_dirty`；`git_dirty` 必须在训练开始时记录。

---

## 8. 测试与质量

- 改代码后跑 `pytest -q` 和 `ruff check src tests`。
- 关键不变量：特征 772 维、行棋方视角、split 无交集、test 只用一次。
- 特征抽样与 `fen_to_features` 逐行比对。
- 线性/MLP 用保存模型重算 test，和 JSON 对照。
- 如果改动数据/特征/模型，必须同步更新 README、DESIGN、data_card、final_report 的数字。

---

## 9. 协作/版本管理

- 仓库已 `git init` 并完成首次提交；后续按 `type(scope): summary` 提交。
- 不提交：`data/raw/`、`data/processed/`、`results/models/`、`results/predictions/`、`.venv-cnn/`、`.env`、`kaggle.json`、缓存。
- commit 格式：`type(scope): summary`。
- 一个改动只做一件事；不要跨模块顺手重构。
- 遇到与 DESIGN/数据契约冲突的需求，先停下来问，不要静默改口径。

---

## 10. 当前结果（test，n=86,561）

| 模型 | MAE (cp) | RMSE (cp) | Spearman |
|---|---:|---:|---:|
| 材料基线 | 194.22 | 275.28 | 0.7429 |
| 岭回归 | 174.60 | 246.43 | 0.7823 |
| MLP（3 seed） | **165.06 ± 0.64** | **233.72 ± 0.28** | **0.8022** |

MLP 相对线性：−5.47%；相对材料：−15.01%。  
完整报告：`docs/final_report.md`；数字对账：`results/metrics/final_numbers.md`。

---

## 11. 完成定义

一个改动算完成，必须：

- 代码/测试/文档同步；
- `pytest -q` 全绿、ruff 全绿；
- 数字可追溯，没有编造；
- 不破坏数据契约/切分/测试纪律；
- 更新 README/DESIGN 中受影响的说明。
