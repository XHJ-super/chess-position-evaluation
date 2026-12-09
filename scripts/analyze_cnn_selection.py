"""量化"按 val 最优选点"带来的 test MAE 乐观偏差（诊断用，不进主表）。

读取 scripts/run_cnn_spatial.py --track-test 产出的 history（每 epoch 同时记录
val MAE 与 test MAE），比较：
  - test_at_best_val：按协议选点（val 最优 epoch）的 test MAE
  - test_min：整个训练过程中 test MAE 的最小值（oracle 选点）
  - test_tail_mean：epoch >= 5 的 test MAE 均值（不选点）
  - val/test 秩相关：val 是否是可用的选点信号

用法：
    .venv-cnn/Scripts/python.exe scripts/analyze_cnn_selection.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BIAS_DIR = PROJECT_ROOT / "results" / "cnn" / "_bias"


def analyse(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    history = [row for row in payload["history"] if "test_mae_cp" in row]
    val = np.array([row["val_mae_cp"] for row in history])
    test = np.array([row["test_mae_cp"] for row in history])
    epochs = np.array([row["epoch"] for row in history])
    best = int(np.argmin(val))
    tail = test[epochs >= 5] if (epochs >= 5).any() else test
    correlation = float(spearmanr(val, test).statistic) if len(val) > 2 else None
    return {
        "cell": payload["cell"],
        "seed": payload["seed"],
        "epochs": int(len(history)),
        "best_val_epoch": int(epochs[best]),
        "test_at_best_val": float(test[best]),
        "test_min_over_epochs": float(test.min()),
        "test_min_epoch": int(epochs[int(np.argmin(test))]),
        "test_tail_mean": float(tail.mean()),
        "selection_optimism_cp": float(test[best] - test.min()),
        "val_test_spearman": correlation,
        "test_mae_by_epoch": {int(e): float(t) for e, t in zip(epochs, test, strict=True)},
        "val_mae_by_epoch": {int(e): float(v) for e, v in zip(epochs, val, strict=True)},
    }


def main() -> None:
    rows = [analyse(path) for path in sorted(BIAS_DIR.glob("*/seed*.json"))]
    if not rows:
        raise SystemExit(f"{BIAS_DIR} 下没有 --track-test 的结果")
    payload = {
        "definition": ("同一 seed 下逐 epoch 记录 val/test MAE，量化'取 val 最优 epoch'"
                       "相对 oracle 选点的乐观偏差。仅诊断，不替换主表数字。"),
        "runs": rows,
    }
    out = PROJECT_ROOT / "results" / "cnn" / "selection_bias.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    header = (f"{'cell':>4} {'best_ep':>7} {'val@best':>9} {'test@best':>9} "
              f"{'test_min':>9} {'optimism':>9} {'tail_mean':>9} {'rho(val,test)':>13}")
    print(header)
    for row in rows:
        print(f"{row['cell']:>4} {row['best_val_epoch']:>7} "
              f"{row['val_mae_by_epoch'][row['best_val_epoch']]:>9.2f} "
              f"{row['test_at_best_val']:>9.2f} {row['test_min_over_epochs']:>9.2f} "
              f"{row['selection_optimism_cp']:>9.2f} {row['test_tail_mean']:>9.2f} "
              f"{row['val_test_spearman']:>13.3f}")


if __name__ == "__main__":
    main()
