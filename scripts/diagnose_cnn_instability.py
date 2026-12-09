"""诊断 CNN 训练曲线剧烈震荡的成因（BN running stats 伪影 vs 真实权重质量）。

做法：同一 seed 连续训练，每个 epoch 结束后用两种方式算 val/test MAE
  1) model.eval()：BN 用 running stats（部署/报告口径）
  2) BN 用当前 batch stats（临时把 BN 切回 train 模式，无 dropout，等价于
     "用当前权重算，但不用滞后的 running stats"）
若某一 epoch 的 eval 口径明显差于 batch-stats 口径，说明那段震荡来自
running stats 与权重不同步（伪影）；两者接近则说明权重本身真的在好坏解之间跳。

用法：
    .venv-cnn/Scripts/python.exe scripts/diagnose_cnn_instability.py --cell C --seed 0
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = PROJECT_ROOT / "data" / "processed" / "features"
OUT = PROJECT_ROOT / "results" / "cnn" / "instability_diagnosis.json"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "run_cnn_spatial", PROJECT_ROOT / "scripts" / "run_cnn_spatial.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def mae_cp(model: nn.Module, matrix: torch.Tensor, target: torch.Tensor,
           batch_size: int = 512) -> float:
    model.eval()
    total, count = 0.0, 0
    for start in range(0, len(matrix), batch_size):
        chunk = matrix[start:start + batch_size]
        pred = model(chunk).squeeze(1)
        total += float((pred - target[start:start + len(chunk)]).abs().sum())
        count += len(chunk)
    return total / count * 100.0


@torch.no_grad()
def mae_cp_batch_stats(model: nn.Module, matrix: torch.Tensor, target: torch.Tensor,
                       batch_size: int = 512) -> float:
    """BN 用当前 batch 统计量，且不污染 running stats（快照-还原）。"""
    tracked = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    snapshot = [(m.running_mean.clone(), m.running_var.clone()) for m in tracked]
    model.train()
    try:
        total, count = 0.0, 0
        for start in range(0, len(matrix), batch_size):
            chunk = matrix[start:start + batch_size]
            pred = model(chunk).squeeze(1)
            total += float((pred - target[start:start + len(chunk)]).abs().sum())
            count += len(chunk)
        return total / count * 100.0
    finally:
        for module, (mean, var) in zip(tracked, snapshot, strict=True):
            module.running_mean.copy_(mean)
            module.running_var.copy_(var)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", default="C")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    module = load_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = module.set_seed(args.seed, device)
    model = module.CELLS[args.cell].build().to(device)

    train_x = torch.from_numpy(np.load(FEATURE_DIR / "train_X.npy")).to(device)
    train_y = torch.from_numpy(np.load(FEATURE_DIR / "train_y.npy")).to(device)
    val_x = torch.from_numpy(np.load(FEATURE_DIR / "val_X.npy")).to(device)
    val_y = torch.from_numpy(np.load(FEATURE_DIR / "val_y.npy")).to(device)
    test_x = torch.from_numpy(np.load(FEATURE_DIR / "test_X.npy")).to(device)
    test_y = torch.from_numpy(np.load(FEATURE_DIR / "test_y.npy")).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    rows = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_x), generator=generator)
        running = 0.0
        for start in range(0, len(train_x), args.batch_size):
            index = order[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(train_x[index]).squeeze(1), train_y[index])
            loss.backward()
            optimizer.step()
            running += loss.item() * len(index)
        row = {
            "epoch": epoch,
            "train_mse": running / len(train_x),
            "val_eval_bn": mae_cp(model, val_x, val_y),
            "val_batchstats": mae_cp_batch_stats(model, val_x, val_y),
            "test_eval_bn": mae_cp(model, test_x, test_y),
            "test_batchstats": mae_cp_batch_stats(model, test_x, test_y),
        }
        rows.append(row)
        print(f"epoch {epoch:2d} train_mse={row['train_mse']:.3f} "
              f"val eval={row['val_eval_bn']:.1f} batch={row['val_batchstats']:.1f} "
              f"| test eval={row['test_eval_bn']:.1f} batch={row['test_batchstats']:.1f}",
              flush=True)

    payload = {"cell": args.cell, "seed": args.seed, "lr": args.lr,
               "note": "eval_bn=BN running stats（报告口径）；batchstats=BN 用当前批次统计量",
               "rows": rows}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")


if __name__ == "__main__":
    main()
