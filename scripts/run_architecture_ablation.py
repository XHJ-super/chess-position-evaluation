"""按冻结清单执行隐藏层与激活函数的验证集对照。"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_info, threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_input_overlap import align_predictions, input_keys, subset_metrics  # noqa: E402
from src.baseline import material_score_cp  # noqa: E402
from src.data import sha256_file  # noqa: E402
from src.models.linear import RidgeRegression  # noqa: E402
from src.train import run_training  # noqa: E402


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def summarize(out: Path, config: dict, manifest: dict, mask: np.ndarray) -> None:
    frame = pd.read_csv(out / "runs.csv")
    completed = frame[frame.status == "complete"]
    aggregates = []
    for (name, scope), group in completed.groupby(["configuration", "scope"], sort=False):
        row = {"configuration": name, "scope": scope, "completed_seeds": len(group)}
        for key in ("mae_cp", "rmse_cp", "spearman", "fit_sec", "epochs", "train_mae_cp"):
            row[key + "_mean"] = float(group[key].mean())
            row[key + "_std"] = float(group[key].std(ddof=1)) if len(group) > 1 else None
        aggregates.append(row)
    pairs = []
    for scope in ("all_val", "unseen_train_val"):
        relu = completed[(completed.configuration == "relu_h256") & (completed.scope == scope)].set_index("seed")
        identity = completed[(completed.configuration == "identity_h256") & (completed.scope == scope)].set_index("seed")
        for seed in sorted(set(relu.index) & set(identity.index)):
            pairs.append({"seed": int(seed), "scope": scope,
                          "identity_minus_relu_mae_cp": float(identity.loc[seed, "mae_cp"] - relu.loc[seed, "mae_cp"])})
    meta = pd.read_parquet(ROOT / config["features_dir"] / "val_meta.parquet")
    true = meta.target_pawn.to_numpy(dtype=np.float64) * 100
    ridge = RidgeRegression.load(ROOT / "results/models/linear.npz", ROOT / "results/models/linear.meta.json")
    val_x = np.load(ROOT / config["features_dir"] / "val_X.npy", mmap_mode="r")
    references = {}
    for name, pred in (("material", np.array([material_score_cp(fen) for fen in meta.fen])),
                       ("ridge", ridge.predict(val_x) * 100)):
        references[name] = {scope: subset_metrics(true, pred, selected) for scope, selected in (
            ("all_val", np.ones(len(mask), dtype=bool)), ("unseen_train_val", mask))}
    historical = json.loads((ROOT / "results/metrics/mlp.json").read_text(encoding="utf-8"))
    deltas = []
    relu256 = completed[(completed.configuration == "relu_h256") & (completed.scope == "all_val")]
    for row in relu256.itertuples():
        deltas.append({"seed": int(row.seed), "new_minus_historical_val_mae_cp":
                       row.mae_cp - historical["per_seed"][str(row.seed)]["val"]["mae"]})
    write_json(out / "summary.json", {
        "manifest_sha256": sha256_file(out / "manifest.json"),
        "evaluation": "validation only; original test set previously used in other analyses",
        "sample_counts": {"all_val": len(mask), "unseen_train_val": int(mask.sum())},
        "aggregates": aggregates, "paired_activation_differences": pairs,
        "references": references, "historical_relu256_differences": deltas,
        "planned_fits": len(manifest["runs"]),
        "completed_fits": sum(r["status"] == "complete" for r in manifest["runs"]),
        "failures": [r for r in manifest["runs"] if r["status"] != "complete"],
    })
    width_rows = [r for r in aggregates if r["scope"] == "all_val" and r["configuration"].startswith("relu_")]
    widths = [int(r["configuration"].split("h")[-1]) for r in width_rows]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, metric, ylabel in ((axes[0], "mae_cp", "Validation MAE (cp)"),
                                  (axes[1], "fit_sec", "Fit time (seconds)")):
        axis.errorbar(widths, [r[metric + "_mean"] for r in width_rows],
                      yerr=[r[metric + "_std"] or 0 for r in width_rows], marker="o", capsize=4)
        axis.set(xlabel="Hidden width (ReLU)", ylabel=ylabel, xticks=widths)
        axis.grid(alpha=0.25)
    figure.suptitle("v1 encoding, fixed training settings, mean +/- sample SD across 3 seeds")
    figure.savefig(out / "width_comparison.png", dpi=180)
    plt.close(figure)


def run(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    out = ROOT / config["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    features = ROOT / config["features_dir"]
    dependencies = [config_path, Path(__file__).resolve(), ROOT / "src/train.py", ROOT / "src/models/mlp.py",
                    ROOT / "src/models/linear.py", ROOT / "src/metrics.py", ROOT / "src/baseline.py",
                    ROOT / "src/data.py", ROOT / "scripts/audit_input_overlap.py",
                    ROOT / "data/splits/split_seed42.json", ROOT / "results/metrics/mlp.json",
                    ROOT / "results/models/linear.npz", ROOT / "results/models/linear.meta.json", features / "meta.json"]
    dependencies.extend(features / f"{split}_{suffix}" for split in ("train", "val")
                        for suffix in ("X.npy", "y.npy", "meta.parquet"))
    frozen = {"configuration": config, "sha256": {str(p.resolve().relative_to(ROOT)).replace("\\", "/"):
              sha256_file(p) for p in dependencies},
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
                              "blas": threadpool_info()}}
    path = out / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["frozen"] != frozen:
            raise ValueError("冻结的代码、数据、配置或环境发生变化，请使用独立运行目录")
    else:
        manifest = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "frozen": frozen,
                    "runs": [{"configuration": entry["id"], "seed": seed, "status": "pending"}
                             for entry in config["configurations"] for seed in config["seeds"]]}
        write_json(path, manifest)
    train_keys = set(input_keys(np.load(features / "train_X.npy", mmap_mode="r")))
    mask = np.array([key not in train_keys for key in input_keys(np.load(features / "val_X.npy", mmap_mode="r"))])
    np.save(out / "val_unseen_train_mask.npy", mask)
    rows = []
    for state in manifest["runs"]:
        entry = next(e for e in config["configurations"] if e["id"] == state["configuration"])
        directory = out / entry["id"] / f"seed{state['seed']}"
        directory.mkdir(parents=True, exist_ok=True)
        run_config = {k: v for k, v in config.items() if k not in ("configurations", "seeds", "blas_threads")}
        run_config.update({"validation_only": True, "hidden": entry["hidden"], "activation": entry["activation"],
                           "seed": state["seed"], "output_dir": str(directory)})
        run_path = directory / "run.yaml"
        run_path.write_text(yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8")
        if state["status"] == "complete":
            for filename, checksum in state["artifacts_sha256"].items():
                if sha256_file(directory / filename) != checksum:
                    raise ValueError(f"已完成产物校验失败 {directory / filename}")
            payload = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        else:
            state["status"] = "running"
            write_json(path, manifest)
            try:
                payload = run_training(run_path)
                state["status"] = "complete"
                state.pop("error", None)
                state["artifacts_sha256"] = {f: sha256_file(directory / f) for f in (
                    "run.yaml", "model.npz", "model.meta.json", "metrics.json", "val_predictions.parquet")}
            except (RuntimeError, ValueError, FloatingPointError) as error:
                state.update(status="failed", error=str(error))
                rows.append({"configuration": entry["id"], "seed": state["seed"], "status": "failed"})
                write_json(path, manifest)
                pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
                continue
            write_json(path, manifest)
        meta = pd.read_parquet(features / "val_meta.parquet")
        prediction = align_predictions(meta, pd.read_parquet(directory / "val_predictions.parquet"))
        for scope, selected in (("all_val", np.ones(len(mask), dtype=bool)), ("unseen_train_val", mask)):
            row = {"configuration": entry["id"], "seed": state["seed"], "status": "complete", "scope": scope,
                   "parameters": payload["parameter_count"], "epochs": payload["epochs"],
                   "best_epoch": payload["best_epoch"], "fit_sec": payload["fit_sec"],
                   "train_mae_cp": payload["splits"]["train"]["mae"]}
            row.update(subset_metrics(prediction.y_true.to_numpy(), prediction.y_pred.to_numpy(), selected))
            row["status"] = "complete"
            rows.append(row)
        pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
        print(f"DONE {entry['id']} seed={state['seed']} val={payload['splits']['val']['mae']:.4f} cp", flush=True)
    summarize(out, config, manifest, mask)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/architecture_ablation.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    with threadpool_limits(limits=config["blas_threads"]):
        run(args.config.resolve())
