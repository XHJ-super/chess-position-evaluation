"""复算报告表述所依据的深度、模型规模、种子统计与训练历史。"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import sha256_file  # noqa: E402


def depth_summary(depth: np.ndarray) -> dict:
    if not np.isfinite(depth).all():
        raise ValueError("depth 存在缺失或非有限值")
    return {
        "n": len(depth), "min": float(depth.min()), "max": float(depth.max()),
        "unique_values": int(len(np.unique(depth))),
        "quantiles": dict(zip(["p1", "p5", "p25", "p50", "p75", "p95", "p99"],
                              np.percentile(depth, [1, 5, 25, 50, 75, 95, 99]).tolist(), strict=True)),
    }


def main() -> None:
    root = PROJECT_ROOT
    metrics = root / "results/metrics"
    consumed = [Path(__file__).resolve(), root / "src/data.py", root / "src/models/linear.py",
                root / "src/models/mlp.py", root / "scripts/make_final_figures.py"]

    def read_json(path: Path) -> dict:
        consumed.append(path)
        return json.loads(path.read_text(encoding="utf-8"))

    linear = read_json(metrics / "linear.json")
    mlp = read_json(metrics / "mlp.json")
    overlap = read_json(metrics / "input_overlap_audit.json")
    raw_path = root / "data/raw/positions.csv"
    clean_path = root / "data/processed/positions_clean.parquet"
    consumed.extend([raw_path, clean_path])
    raw_depth = pd.read_csv(raw_path, usecols=["depth"]).depth.to_numpy()
    clean_depth = pd.read_parquet(clean_path, columns=["depth"]).depth.to_numpy()
    if not ((clean_depth >= 15) & (clean_depth <= 60)).all():
        raise ValueError("清洗后 depth 超出规则范围")

    csv_path = metrics / "final_mlp_seeds.csv"
    consumed.append(csv_path)
    csv = pd.read_csv(csv_path).set_index("seed")
    if set(csv.index) != set(mlp["seeds"]) or len(csv) != len(mlp["seeds"]):
        raise ValueError("CSV 与 JSON 的 seed 不一致")
    seed_summary, histories, model_sizes = {}, {}, {}
    for metric in ("mae", "rmse", "spearman"):
        values = np.array([mlp["per_seed"][str(s)]["test"][metric] for s in mlp["seeds"]])
        mean, std = float(values.mean()), float(values.std(ddof=1))
        for key, value in ((f"test_{metric}_mean", mean), (f"test_{metric}_std", std)):
            if not np.isclose(value, mlp["aggregate"][key], rtol=0, atol=1e-9):
                raise ValueError(f"逐 seed 聚合不一致 {key}")
        csv_column = "test_spearman" if metric == "spearman" else f"test_{metric}_cp"
        if not np.allclose(csv.loc[mlp["seeds"], csv_column], values, rtol=0, atol=1e-9):
            raise ValueError(f"CSV 与 JSON 不一致 {metric}")
        seed_summary[metric] = {"mean": mean, "std_ddof1": std, "range": float(np.ptp(values))}

    for seed in mlp["seeds"]:
        name = f"mlp_seed{seed}"
        meta = read_json(root / f"results/models/{name}.meta.json")
        history = meta["history"]
        train = np.array([r["train_mae_cp"] for r in history])
        val = np.array([r["val_mae_cp"] for r in history])
        best_index = int(np.argmin(val))
        if meta["best_epoch"] != history[best_index]["epoch"]:
            raise ValueError("最佳 epoch 与历史不一致")
        if not np.isclose(val[best_index], mlp["per_seed"][str(seed)]["val"]["mae"], rtol=0, atol=1e-9):
            raise ValueError("最佳验证 MAE 与保存指标不一致")
        histories[str(seed)] = {
            "epochs": len(history), "best_epoch": meta["best_epoch"],
            "train_online_first_cp": float(train[0]), "train_online_last_cp": float(train[-1]),
            "train_online_monotone_nonincreasing": bool((np.diff(train) <= 0).all()),
            "best_val_cp": float(val[best_index]), "last_val_cp": float(val[-1]),
            "post_best_val_cp": val[best_index + 1:].tolist(),
            "restored_model_train_mae_cp": mlp["per_seed"][str(seed)]["train"]["mae"],
            "restored_model_val_mae_cp": mlp["per_seed"][str(seed)]["val"]["mae"],
        }
        path = root / f"results/models/{name}.npz"
        consumed.append(path)
        with np.load(path) as model:
            model_sizes[name] = sum(int(model[k].size) for k in ("W1", "b1", "W2", "b2"))
    path = root / "results/models/linear.npz"
    consumed.append(path)
    with np.load(path) as model:
        model_sizes["linear"] = int(model["w"].size + model["b"].size)
    linear_meta = read_json(root / "results/models/linear.meta.json")
    if linear["selected_lambda"] != linear_meta["lam"] or linear_meta["lam"] <= 0:
        raise ValueError("岭回归正则化参数不一致或非正")
    valid_grid = [r["val_mae_cp"] for r in linear["lambda_grid"] if r["val_mae_cp"] is not None]
    improvement = (linear["splits"]["test"]["mae"] - seed_summary["mae"]["mean"]) / linear["splits"]["test"]["mae"] * 100
    payload = {
        "command": "E:/anaconda/python.exe scripts/check_claim_evidence.py",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "depth": {"raw_all_rows": depth_summary(raw_depth), "clean_all_rows": depth_summary(clean_depth)},
        "parameter_counts": model_sizes, "seeds": mlp["seeds"], "seed_statistics": seed_summary,
        "ridge": {"lambda": linear_meta["lam"], "condition_number": linear_meta["condition_number"],
                  "accepted_grid_val_mae_range_cp": max(valid_grid) - min(valid_grid),
                  "uniqueness_conditions": "N >= 1, lambda > 0, all weights penalized, one unpenalized intercept",
                  "solver": "numpy.linalg.solve on augmented regularized normal equations"},
        "mae_improvement_vs_linear_percent": {"all_test": improvement,
            "unseen_train_test": overlap["mlp_aggregate"]["unseen_train"]["mae_improvement_vs_linear_percent"]},
        "histories": histories, "learning_rate_grid_summary": mlp["lr_grid"],
        "metric_timing": {"train_curve": "online batch predictions before each parameter update",
                          "val_curve": "epoch-end frozen model", "saved_train_val": "restored best-epoch model"},
        "evidence_gaps": [
            "Only selected learning rate per-seed histories are saved; rejected rates have summary records only.",
            "No repeated data splits or independent datasets for uncertainty estimation.",
            "Original test comparison also differs in optimization and regularization; causal tactical attribution remains untested.",
            "No saved alternative-lambda weight vectors to infer parameter sensitivity from validation MAE.",
        ],
        "files_sha256": {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p) for p in consumed},
    }
    ablation_path = root / "results/architecture_ablation/summary.json"
    if ablation_path.exists():
        ablation = read_json(ablation_path)
        payload["supplementary_architecture_ablation"] = {
            "completed_fits": ablation["completed_fits"],
            "planned_fits": ablation["planned_fits"],
            "evaluation": ablation["evaluation"],
            "summary_path": str(ablation_path.relative_to(root)).replace("\\", "/"),
        }
        payload["files_sha256"]["results/architecture_ablation/summary.json"] = sha256_file(ablation_path)
    encoding_path = root / "results/encoding_ablation/summary.json"
    if encoding_path.exists():
        encoding = read_json(encoding_path)
        payload["supplementary_encoding_ablation"] = {
            "completed_fits": encoding["completed_fits"],
            "evaluation": encoding["evaluation"],
            "common_val_rows": encoding["common_val_rows"],
            "summary_path": str(encoding_path.relative_to(root)).replace("\\", "/"),
        }
        payload["files_sha256"]["results/encoding_ablation/summary.json"] = sha256_file(encoding_path)
    out = metrics / "claim_evidence_audit.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("depth", "parameter_counts", "seed_statistics", "ridge", "histories")}, indent=2))


if __name__ == "__main__":
    main()
