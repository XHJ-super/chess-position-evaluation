"""冻结编码对照，完成 v1/v2 的八次验证拟合及公共样本比较。"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_input_overlap import align_predictions, input_keys, overlap_counts, subset_metrics  # noqa: E402
from scripts.run_architecture_ablation import write_json  # noqa: E402
from src.baseline import material_score_cp  # noqa: E402
from src.data import sha256_file  # noqa: E402
from src.features import fen_to_features, validate_feature_version  # noqa: E402
from src.train import _load_feature_meta, run_training  # noqa: E402


def audit(config: dict, out: Path) -> tuple[np.ndarray, pd.DataFrame]:
    split_definition = json.loads((ROOT / "data/splits/split_seed42.json").read_text(encoding="utf-8"))
    reference = None
    common = None
    diagnostics = {}
    for version, directory in config["versions"].items():
        folder = ROOT / directory
        info = _load_feature_meta(folder)
        validate_feature_version(info["feature_version"], version)
        frames, keys = {}, {}
        for split in ("train", "val", "test"):
            frame = pd.read_parquet(folder / f"{split}_meta.parquet")
            if set(frame.game_id) != set(split_definition[split]["game_ids"]):
                raise ValueError("对局归属与切分定义不匹配")
            labels = np.load(folder / f"{split}_y.npy")
            if not np.array_equal(labels, frame.target_pawn.to_numpy()):
                raise ValueError("标签与元数据不匹配")
            if reference is not None:
                if not frame.equals(reference[split]):
                    raise ValueError("跨版本行序、标签或对局不匹配")
            frames[split] = frame
            keys[split] = input_keys(np.load(folder / f"{split}_X.npy", mmap_mode="r"))
            if len(keys[split]) != len(frame):
                raise ValueError("特征行数不匹配")
        training = set(keys["train"])
        keep = np.array([k not in training for k in keys["val"]])
        common = keep if common is None else common & keep
        diagnostics[version] = {f"{a}_{b}": overlap_counts(keys[a], keys[b])
                                for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
        sampled = []
        rng = np.random.default_rng(20261107)
        turns = frames["train"].fen.str.split().str[1].to_numpy()
        x = np.load(folder / "train_X.npy", mmap_mode="r")
        for turn in ("w", "b"):
            for index in rng.choice(np.flatnonzero(turns == turn), 600, replace=False):
                fen = frames["train"].iloc[index].fen
                board = chess.Board(fen)
                feature = fen_to_features(fen, version)
                if not np.array_equal(x[index], feature):
                    raise ValueError("保存特征与在线编码不一致")
                mirror = fen_to_features(board.mirror().fen(), version)
                if version == "v2_stm_vertical" and not np.array_equal(feature, mirror):
                    raise ValueError("v2 镜像不变性失败")
                sampled.append(int(index))
        diagnostics[version]["verification"] = {"n": len(sampled), "white": 600, "black": 600,
                                                "row_indices": sampled, "failed": 0}
        reference = frames
    np.save(out / "val_common_mask.npy", common)
    write_json(out / "encoding_audit.json", {"versions": diagnostics,
        "all_val_rows": len(common), "common_val_rows": int(common.sum()),
        "common_mask_sha256": sha256_file(out / "val_common_mask.npy")})
    return common, reference["val"]


def summarize(out: Path, rows: list[dict], mask: np.ndarray, meta: pd.DataFrame) -> None:
    table = pd.DataFrame(rows)
    table.to_csv(out / "runs.csv", index=False)
    completed = table[table.status == "complete"]
    aggregates = []
    for (version, model, scope), group in completed.groupby(["version", "model", "scope"], sort=False):
        values = {"version": version, "model": model, "scope": scope, "completed_fits": len(group),
                  "n": int(group.n.iloc[0])}
        for field in ("mae_cp", "rmse_cp", "spearman", "fit_sec", "train_mae_cp"):
            valid = group[field].dropna()
            values[field + "_mean"] = float(valid.mean()) if len(valid) else None
            values[field + "_std"] = float(valid.std(ddof=1)) if len(valid) > 1 else None
        aggregates.append(values)
    paired = []
    for (model, scope, seed), group in completed.groupby(["model", "scope", "seed"]):
        indexed = group.set_index("version")
        if {"v1", "v2_stm_vertical"} <= set(indexed.index):
            paired.append({"model": model, "scope": scope, "seed": int(seed),
                           "v2_minus_v1_mae_cp": float(indexed.loc["v2_stm_vertical", "mae_cp"] - indexed.loc["v1", "mae_cp"])})
    true = meta.target_pawn.to_numpy(dtype=np.float64) * 100
    material = np.array([material_score_cp(fen) for fen in meta.fen])
    reference = {scope: subset_metrics(true, material, selected) for scope, selected in (
        ("all_val", np.ones(len(mask), dtype=bool)), ("common_val", mask))}
    historical = json.loads((ROOT / "results/metrics/mlp.json").read_text(encoding="utf-8"))
    history_deltas = [{"seed": int(r.seed), "val_mae_difference_cp":
                      r.mae_cp - historical["per_seed"][str(r.seed)]["val"]["mae"]}
                     for r in completed[(completed.version == "v1") & (completed.model == "mlp") &
                                        (completed.scope == "all_val")].itertuples()]
    write_json(out / "summary.json", {"manifest_sha256": sha256_file(out / "manifest.json"),
        "evaluation": "validation only; original test set previously used in other analyses",
        "all_val_rows": len(mask), "common_val_rows": int(mask.sum()),
        "completed_fits": len(completed[["version", "model", "seed"]].drop_duplicates()),
        "aggregates": aggregates, "paired_differences": paired, "material_reference": reference,
        "historical_v1_mlp_differences": history_deltas,
        "failures": [r for r in rows if r["status"] != "complete"]})
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for axis, scope in zip(axes, ("all_val", "all_val_white", "all_val_black"), strict=True):
        for offset, model in enumerate(("linear", "mlp")):
            group = [r for r in aggregates if r["model"] == model and r["scope"] == scope]
            axis.errorbar([offset * 0.2, 1 + offset * 0.2], [r["mae_cp_mean"] for r in group],
                          yerr=[r["mae_cp_std"] or 0 for r in group], marker="o", capsize=3, label=model)
        axis.set(xticks=[0.1, 1.1], xticklabels=["v1", "v2"], ylabel="Validation MAE (cp)", title=scope)
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle("Encoding comparison; MLP mean +/- sample SD across 3 seeds")
    fig.savefig(out / "encoding_comparison.png", dpi=180)
    plt.close(fig)


def run(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    out = ROOT / config["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    dependencies = [config_path, Path(__file__).resolve(), ROOT / "data/splits/split_seed42.json",
                    ROOT / "results/metrics/mlp.json", ROOT / "data/processed/positions_clean.parquet"]
    dependencies.extend(sorted((ROOT / "src").rglob("*.py")))
    dependencies.extend(ROOT / "scripts" / name for name in ("audit_input_overlap.py", "run_architecture_ablation.py"))
    for folder in config["versions"].values():
        dependencies.append(ROOT / folder / "meta.json")
        dependencies.extend(ROOT / folder / f"{s}_{suffix}" for s in ("train", "val", "test")
                            for suffix in ("X.npy", "y.npy", "meta.parquet"))
    frozen = {"configuration": config,
              "sha256": {p.resolve().relative_to(ROOT).as_posix(): sha256_file(p) for p in dependencies},
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "pandas": pd.__version__, "blas": threadpool_info()}}
    path = out / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if frozen != manifest["frozen"]:
            raise ValueError("冻结内容发生变化，请使用独立结果目录")
    else:
        manifest = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "frozen": frozen,
                    "runs": [{"version": version, "model": model, "seed": seed, "status": "pending", "attempts": []}
                             for version in config["versions"] for model, seeds in (
                                 ("linear", [0]), ("mlp", config["seeds"])) for seed in seeds]}
        for source in dependencies:
            if source.suffix in {".py", ".yaml"}:
                target = out / "frozen_source" / source.resolve().relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        write_json(path, manifest)
    mask, meta = audit(config, out)
    turns = meta.fen.str.split().str[1].to_numpy()
    scopes = {"all_val": np.ones(len(mask), dtype=bool), "common_val": mask}
    for base in ("all_val", "common_val"):
        for color, turn in (("white", "w"), ("black", "b")):
            scopes[base + "_" + color] = scopes[base] & (turns == turn)
    rows = []
    for state in manifest["runs"]:
        directory = out / state["version"] / state["model"] / f"seed{state['seed']}"
        directory.mkdir(parents=True, exist_ok=True)
        settings = {k: v for k, v in config.items() if k not in ("versions", "seeds", "blas_threads")}
        settings.update(model=state["model"], seed=state["seed"], validation_only=True,
                        feature_version=state["version"], features_dir=config["versions"][state["version"]],
                        output_dir=str(directory))
        run_path = directory / "run.yaml"
        run_path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        if state["status"] == "complete":
            for filename, checksum in state["artifacts_sha256"].items():
                if sha256_file(directory / filename) != checksum:
                    raise ValueError("已完成产物校验失败")
            payload = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        else:
            state["status"] = "running"
            attempt = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "running"}
            state["attempts"].append(attempt)
            write_json(path, manifest)
            try:
                payload = run_training(run_path)
                state["status"] = attempt["status"] = "complete"
                state["artifacts_sha256"] = {name: sha256_file(directory / name) for name in (
                    "run.yaml", "metrics.json", "model.npz", "model.meta.json", "val_predictions.parquet")}
            except (RuntimeError, ValueError, FloatingPointError) as error:
                state["status"] = attempt["status"] = "failed"
                attempt["error"] = str(error)
                rows.append({"version": state["version"], "model": state["model"], "seed": state["seed"], "status": "failed"})
                write_json(path, manifest)
                continue
            write_json(path, manifest)
        prediction = align_predictions(meta, pd.read_parquet(directory / "val_predictions.parquet"))
        for scope, selected in scopes.items():
            values = subset_metrics(prediction.y_true.to_numpy(), prediction.y_pred.to_numpy(), selected)
            values.update(version=state["version"], model=state["model"], seed=state["seed"], status="complete",
                          scope=scope, fit_sec=payload["fit_sec"], epochs=payload["epochs"],
                          best_epoch=payload["best_epoch"], train_mae_cp=payload["splits"]["train"]["mae"])
            rows.append(values)
        pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
        print(f"DONE {state['version']} {state['model']} seed={state['seed']} val={payload['splits']['val']['mae']:.5f}", flush=True)
    summarize(out, rows, mask, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/encoding_ablation.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    with threadpool_limits(limits=config["blas_threads"]):
        run(args.config.resolve())
