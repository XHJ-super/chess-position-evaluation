"""训练入口：线性回归 / 单隐层 BP 网络。"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pandas as pd
import yaml

from src.data import sha256_file
from src.features import validate_feature_version
from src.metrics import mae, rmse, spearman
from src.models.linear import RidgeRegression
from src.models.mlp import MLP

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "linear.yaml"

LOGGER = logging.getLogger(__name__)


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"配置文件必须是映射：{path}")
    if config.get("model") not in {"linear", "mlp"}:
        raise ValueError(f"未知 model：{config.get('model')!r}")
    return config


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _git_dirty() -> bool:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return bool(result.stdout.strip())


def _metrics(y_true_cp: np.ndarray, y_pred_cp: np.ndarray) -> dict[str, float | int | None]:
    score = spearman(y_true_cp, y_pred_cp)
    return {
        "n": int(y_true_cp.size),
        "mae": mae(y_true_cp, y_pred_cp),
        "rmse": rmse(y_true_cp, y_pred_cp),
        "spearman": None if not np.isfinite(score) else score,
    }


def _load_split(features_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    x_path = features_dir / f"{name}_X.npy"
    y_path = features_dir / f"{name}_y.npy"
    if not x_path.exists() or not y_path.exists():
        raise RuntimeError(f"缺少特征文件：{x_path}；请先运行 src.features build")
    return np.load(x_path, mmap_mode="r"), np.load(y_path)


def _load_feature_meta(features_dir: Path) -> dict[str, Any]:
    meta_path = features_dir / "meta.json"
    if not meta_path.exists():
        raise RuntimeError(f"缺少特征 meta：{meta_path}；请先运行 src.features build")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    validate_feature_version(meta["feature_version"])
    if meta.get("complete") is False:
        raise ValueError("特征构建尚未完成")
    return meta


def _mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    std = float(np.std(array, ddof=1)) if array.size > 1 else 0.0
    return float(array.mean()), std


def _to_cp(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) * 100.0


# ---------------------------------------------------------------------------
# 线性回归
# ---------------------------------------------------------------------------


def run_linear_training(config_path: Path, seed_override: int | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    config = _load_config(config_path)
    if config["model"] != "linear":
        raise ValueError(f"run_linear_training 收到 model={config['model']!r}")
    if config.get("validation_only", False):
        return run_validation(config, seed_override)
    if not config.get("lambda_grid"):
        raise ValueError("lambda_grid 不能为空")
    seed = int(seed_override if seed_override is not None else config.get("seed", 0))
    features_dir = _resolve(config["features_dir"])
    feature_meta = _load_feature_meta(features_dir)

    train_x, train_y = _load_split(features_dir, "train")
    val_x, val_y = _load_split(features_dir, "val")
    for name, matrix in (("train", train_x), ("val", val_x)):
        expected = tuple(feature_meta["splits"][name]["shape"])
        if matrix.shape != expected:
            raise RuntimeError(f"{name} 特征形状 {matrix.shape} != meta {expected}")

    grid = [float(value) for value in config["lambda_grid"]]
    grid_results: list[dict[str, Any]] = []
    best_model: RidgeRegression | None = None
    best_val_pred: np.ndarray | None = None
    best_val_mae = float("inf")

    for lam in grid:
        fit_started = time.perf_counter()
        model = RidgeRegression(lam=lam)
        try:
            model.feature_version = feature_meta["feature_version"]
            model.fit(train_x, train_y)
        except RuntimeError as exc:
            LOGGER.warning("lambda=%g 拟合失败：%s", lam, exc)
            grid_results.append(
                {
                    "lambda": lam,
                    "val_mae_cp": None,
                    "status": str(exc),
                    "fit_sec": round(time.perf_counter() - fit_started, 3),
                }
            )
            continue
        val_pred = model.predict(val_x)
        val_mae = mae(_to_cp(val_y), _to_cp(val_pred))
        fit_seconds = time.perf_counter() - fit_started
        grid_results.append(
            {
                "lambda": lam,
                "val_mae_cp": float(val_mae),
                "status": "ok",
                "fit_sec": round(fit_seconds, 3),
            }
        )
        LOGGER.info("lambda=%g val_MAE=%.4f cp（%.1fs）", lam, val_mae, fit_seconds)
        if val_mae < best_val_mae:
            best_val_mae = float(val_mae)
            best_model = model
            best_val_pred = val_pred

    if best_model is None or best_val_pred is None:
        raise RuntimeError("所有 lambda 都拟合失败，请检查特征/数值条件")

    # 选定 lambda 之后才读取并评估测试集，且只评估一次。
    test_x, test_y = _load_split(features_dir, "test")
    expected_test = tuple(feature_meta["splits"]["test"]["shape"])
    if test_x.shape != expected_test:
        raise RuntimeError(f"test 特征形状 {test_x.shape} != meta {expected_test}")

    train_pred = best_model.predict(train_x)
    test_pred = best_model.predict(test_x)
    splits = {
        "train": _metrics(_to_cp(train_y), _to_cp(train_pred)),
        "val": _metrics(_to_cp(val_y), _to_cp(best_val_pred)),
        "test": _metrics(_to_cp(test_y), _to_cp(test_pred)),
    }

    output = config.get("output", {})
    metrics_path = _resolve(output.get("metrics", "results/metrics/linear.json"))
    model_path = _resolve(output.get("model", "results/models/linear.npz"))
    model_meta_path = _resolve(
        output.get("model_meta", str(Path(output.get("model", "linear.npz")).with_suffix(".meta.json")))
    )
    predictions_path = _resolve(
        output.get("predictions", "results/predictions/linear_test.parquet")
    )

    best_model.save(model_path, model_meta_path)
    model_meta = json.loads(model_meta_path.read_text(encoding="utf-8"))
    model_meta.update(
        {
            "feature_version": feature_meta["feature_version"],
            "seed": seed,
            "data_sha256": feature_meta["data_sha256"],
            "split_sha256": feature_meta["split_sha256"],
            "git_commit": _git_commit(),
        }
    )
    with model_meta_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(model_meta, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    test_meta = pd.read_parquet(features_dir / "test_meta.parquet")
    predictions = test_meta[["game_id", "fen"]].copy()
    predictions["y_true"] = _to_cp(test_y)
    predictions["y_pred"] = _to_cp(test_pred)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(predictions_path, index=False)

    payload: dict[str, Any] = {
        "model": "linear",
        "feature_version": feature_meta["feature_version"],
        "selected_lambda": best_model.lam,
        "lambda_grid": grid_results,
        "splits": splits,
        "deterministic": True,
        "seed": seed,
        "n_features": int(best_model.n_features or 0),
        "runtime_sec": round(time.perf_counter() - started, 3),
        "data_sha256": feature_meta["data_sha256"],
        "split_sha256": feature_meta["split_sha256"],
        "features_meta_sha256": sha256_file(features_dir / "meta.json"),
        "git_commit": _git_commit(),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    LOGGER.info("线性回归指标已写入：%s", metrics_path)
    return payload


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------


def _bucket_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    edges: list[float],
    labels: list[str],
) -> list[dict[str, Any]]:
    absolute = np.abs(y_true)
    results: list[dict[str, Any]] = []
    for index, label in enumerate(labels):
        lower = edges[index]
        upper = edges[index + 1]
        if index == len(labels) - 1:
            mask = (absolute >= lower) & (absolute <= upper)
        else:
            mask = (absolute >= lower) & (absolute < upper)
        if mask.any():
            results.append(
                {
                    "bin": label,
                    "n": int(mask.sum()),
                    "mae": float(np.mean(np.abs(y_true[mask] - y_pred[mask]))),
                }
            )
    return results


def _phase_of(fen: str) -> str:
    pieces = len(chess.Board(fen).piece_map())
    if pieces > 20:
        return "opening(>20)"
    if pieces >= 10:
        return "middlegame(10-20)"
    return "endgame(<10)"


def _error_analysis(
    predictions: pd.DataFrame,
    parquet_path: Path,
    out_csv: Path,
) -> dict[str, Any]:
    y_true = predictions["y_true"].to_numpy(dtype=np.float64)
    y_pred = predictions["y_pred"].to_numpy(dtype=np.float64)

    buckets = _bucket_error(
        y_true,
        y_pred,
        [0, 100, 300, 600, 1000, 1500],
        ["[0,100)", "[100,300)", "[300,600)", "[600,1000)", "[1000,1500]"],
    )

    phases = predictions["fen"].map(_phase_of)
    phase_results = []
    for name in ("opening(>20)", "middlegame(10-20)", "endgame(<10)"):
        mask = (phases == name).to_numpy()
        if mask.any():
            phase_results.append(
                {
                    "phase": name,
                    "n": int(mask.sum()),
                    "mae": float(np.mean(np.abs(y_true[mask] - y_pred[mask]))),
                }
            )

    elo_results: list[dict[str, Any]] = []
    try:
        elo = pd.read_parquet(
            parquet_path, columns=["game_id", "white_elo", "black_elo"]
        ).drop_duplicates("game_id")
        merged = predictions.merge(elo, on="game_id", how="left")
        average_elo = merged[["white_elo", "black_elo"]].mean(axis=1)
        edges = [0, 1200, 1600, 2000, 3000]
        labels = ["<1200", "1200-1600", "1600-2000", ">=2000"]
        for index, label in enumerate(labels):
            mask = (
                (average_elo >= edges[index]) & (average_elo < edges[index + 1])
                if index < len(labels) - 1
                else (average_elo >= edges[index])
            ).to_numpy()
            if mask.any():
                elo_results.append(
                    {
                        "elo": label,
                        "n": int(mask.sum()),
                        "mae": float(
                            np.mean(np.abs(y_true[mask] - y_pred[mask]))
                        ),
                    }
                )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        LOGGER.warning("Elo 分层跳过：%s", exc)

    worst = predictions.assign(abs_error=np.abs(y_true - y_pred)).nlargest(20, "abs_error")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    worst[["game_id", "fen", "y_true", "y_pred", "abs_error"]].to_csv(
        out_csv, index=False, encoding="utf-8"
    )
    try:
        worst_cases_path = str(out_csv.relative_to(PROJECT_ROOT))
    except ValueError:
        worst_cases_path = str(out_csv)
    return {
        "abs_true_buckets": buckets,
        "phases": phase_results,
        "elo_buckets": elo_results,
        "worst_cases": worst_cases_path,
    }


def _plot_curve(history: list[dict[str, float]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [entry["epoch"] for entry in history]
    train_mae = [entry["train_mae_cp"] for entry in history]
    val_mae = [entry["val_mae_cp"] for entry in history]

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(epochs, train_mae, label="Train MAE")
    axis.plot(epochs, val_mae, label="Validation MAE")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MAE (cp)")
    axis.set_title("MLP training curve (seed 0)")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)


def run_validation(config: dict[str, Any], seed_override: int | None = None) -> dict[str, Any]:
    """固定配置拟合一次，仅读取训练与验证数据。"""
    features_dir = _resolve(config["features_dir"])
    output_dir = _resolve(config["output_dir"])
    feature_meta = _load_feature_meta(features_dir)
    train_x, train_y = _load_split(features_dir, "train")
    val_x, val_y = _load_split(features_dir, "val")
    for name, matrix in (("train", train_x), ("val", val_x)):
        if list(matrix.shape) != feature_meta["splits"][name]["shape"]:
            raise ValueError(f"{name} 特征形状与元数据不一致")
    if config["model"] == "linear":
        model = RidgeRegression(lam=float(config["regularization"]))
    else:
        model = MLP(
            n_features=train_x.shape[1], hidden=int(config["hidden"]),
            activation=config.get("activation", "relu"), learning_rate=float(config["learning_rate"]),
            l2=float(config.get("l2", 1e-4)), batch_size=int(config.get("batch_size", 256)),
            max_epochs=int(config.get("max_epochs", 30)), patience=int(config.get("patience", 3)),
            seed=int(seed_override if seed_override is not None else config.get("seed", 0)),
        )
    model.feature_version = feature_meta["feature_version"]
    validate_feature_version(model.feature_version, config.get("feature_version"))
    started = time.perf_counter()
    if config["model"] == "linear":
        model.fit(train_x, train_y)
    else:
        model.fit(train_x, train_y, val_x, val_y)
    fit_sec = time.perf_counter() - started
    train_pred, val_pred = model.predict(train_x), model.predict(val_x)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(output_dir / "model.npz", output_dir / "model.meta.json")
    meta_path = output_dir / "model.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["feature_version"] = feature_meta["feature_version"]
    meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    val_meta = pd.read_parquet(features_dir / "val_meta.parquet")
    if len(val_meta) != len(val_y) or not np.array_equal(val_meta.target_pawn.to_numpy(), val_y):
        raise ValueError("验证元数据与标签未对齐")
    predictions = val_meta[["game_id", "fen"]].copy()
    predictions["y_true"], predictions["y_pred"] = _to_cp(val_y), _to_cp(val_pred)
    predictions.to_parquet(output_dir / "val_predictions.parquet", index=False)
    payload = {
        "model": config["model"], "validation_only": True, "activation": getattr(model, "activation", None),
        "seed": int(seed_override if seed_override is not None else config.get("seed", 0)), "hidden": getattr(model, "hidden", None), "fit_sec": fit_sec,
        "epochs": getattr(model, "epochs_trained", 0), "best_epoch": getattr(model, "best_epoch", 0),
        "parameter_count": (sum(array.size for array in (model.W1, model.b1, model.W2)) + 1
                            if config["model"] == "mlp" else model.w.size + 1),
        "splits": {"train": _metrics(_to_cp(train_y), _to_cp(train_pred)),
                   "val": _metrics(_to_cp(val_y), _to_cp(val_pred))},
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def run_mlp_training(config_path: Path, seed_override: int | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    # 记录“开始训练时”的代码状态；训练会改写 results/，不能等结束再判断 dirty。
    git_commit = _git_commit()
    git_dirty = _git_dirty()
    config = _load_config(config_path)
    if config["model"] != "mlp":
        raise ValueError(f"run_mlp_training 收到 model={config['model']!r}")
    if config.get("validation_only", False):
        return run_validation(config, seed_override)
    if seed_override is not None:
        LOGGER.warning("MLP 主实验按 config.seeds 运行 0/1/2；--seed 仅对 linear 生效")

    hidden = int(config.get("hidden", 256))
    l2 = float(config.get("l2", 1e-4))
    batch_size = int(config.get("batch_size", 256))
    max_epochs = int(config.get("max_epochs", 30))
    patience = int(config.get("patience", 3))
    seeds = [int(seed) for seed in config.get("seeds", [0, 1, 2])]
    grid = [float(value) for value in config["lambda_grid"]]
    features_dir = _resolve(config["features_dir"])
    feature_meta = _load_feature_meta(features_dir)

    train_x, train_y = _load_split(features_dir, "train")
    val_x, val_y = _load_split(features_dir, "val")
    for name, matrix in (("train", train_x), ("val", val_x)):
        expected = tuple(feature_meta["splits"][name]["shape"])
        if matrix.shape != expected:
            raise RuntimeError(f"{name} 特征形状 {matrix.shape} != meta {expected}")

    # 1) 学习率网格：固定 seed=0，只看验证集。
    lr_results: list[dict[str, Any]] = []
    selected_lr: float | None = None
    selected_val_mae = float("inf")
    for learning_rate in grid:
        fit_started = time.perf_counter()
        model = MLP(
            n_features=772,
            hidden=hidden,
            activation=config.get("activation", "relu"),
            learning_rate=learning_rate,
            l2=l2,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            seed=0,
        )
        try:
            model.feature_version = feature_meta["feature_version"]
            info = model.fit(train_x, train_y, val_x, val_y)
        except RuntimeError as exc:
            LOGGER.warning("lr=%g 训练失败：%s", learning_rate, exc)
            lr_results.append(
                {
                    "learning_rate": learning_rate,
                    "val_mae_cp": None,
                    "status": str(exc),
                    "epochs": 0,
                    "fit_sec": round(time.perf_counter() - fit_started, 3),
                }
            )
            continue
        val_mae = float(info["best_val_mae_cp"])
        lr_results.append(
            {
                "learning_rate": learning_rate,
                "val_mae_cp": val_mae,
                "status": "ok",
                "epochs": int(info["epochs_trained"]),
                "best_epoch": int(info["best_epoch"]),
                "fit_sec": round(time.perf_counter() - fit_started, 3),
            }
        )
        LOGGER.info(
            "lr=%g val_MAE=%.4f cp（epochs=%d，%.1fs）",
            learning_rate,
            val_mae,
            info["epochs_trained"],
            time.perf_counter() - fit_started,
        )
        if val_mae < selected_val_mae:
            selected_val_mae = val_mae
            selected_lr = learning_rate

    if selected_lr is None:
        raise RuntimeError("所有学习率都训练失败")

    # 2) 3 个 seed 训练；此时不读取 test。
    per_seed: dict[str, dict[str, Any]] = {}
    models: dict[int, MLP] = {}
    for seed in seeds:
        fit_started = time.perf_counter()
        model = MLP(
            n_features=772,
            hidden=hidden,
            activation=config.get("activation", "relu"),
            learning_rate=selected_lr,
            l2=l2,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            seed=seed,
        )
        model.feature_version = feature_meta["feature_version"]
        info = model.fit(train_x, train_y, val_x, val_y)
        train_pred = model.predict(train_x)
        val_pred = model.predict(val_x)
        per_seed[str(seed)] = {
            "train": _metrics(_to_cp(train_y), _to_cp(train_pred)),
            "val": _metrics(_to_cp(val_y), _to_cp(val_pred)),
            "epochs": int(info["epochs_trained"]),
            "best_epoch": int(info["best_epoch"]),
            "best_val_mae_cp": float(info["best_val_mae_cp"]),
            "train_sec": round(time.perf_counter() - fit_started, 3),
        }
        models[seed] = model
        LOGGER.info(
            "seed=%d 完成：val_MAE=%.4f cp，epochs=%d",
            seed,
            info["best_val_mae_cp"],
            info["epochs_trained"],
        )

    # 3) 全部 seed 训练完成后，才读取并评估 test（每个 seed 只评一次）。
    test_x, test_y = _load_split(features_dir, "test")
    expected_test = tuple(feature_meta["splits"]["test"]["shape"])
    if test_x.shape != expected_test:
        raise RuntimeError(f"test 特征形状 {test_x.shape} != meta {expected_test}")
    test_meta = pd.read_parquet(features_dir / "test_meta.parquet")

    output = config.get("output", {})
    metrics_path = _resolve(output.get("metrics", "results/metrics/mlp.json"))
    model_dir = _resolve(output.get("model_dir", "results/models"))
    predictions_dir = _resolve(output.get("predictions_dir", "results/predictions"))
    figure_path = _resolve(output.get("figure", "results/figures/mlp_curve_seed0.png"))
    worst_path = _resolve(output.get("worst_cases", "results/metrics/mlp_worst_cases.csv"))

    test_predictions: dict[int, pd.DataFrame] = {}
    for seed, model in models.items():
        test_pred = model.predict(test_x)
        per_seed[str(seed)]["test"] = _metrics(_to_cp(test_y), _to_cp(test_pred))
        predictions = test_meta[["game_id", "fen"]].copy()
        predictions["y_true"] = _to_cp(test_y)
        predictions["y_pred"] = _to_cp(test_pred)
        test_predictions[seed] = predictions
        predictions_dir.mkdir(parents=True, exist_ok=True)
        predictions.to_parquet(predictions_dir / f"mlp_seed{seed}_test.parquet", index=False)

        model_path = model_dir / f"mlp_seed{seed}.npz"
        meta_path = model_dir / f"mlp_seed{seed}.meta.json"
        model.save(model_path, meta_path)
        model_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model_meta.update(
            {
                "feature_version": feature_meta["feature_version"],
                "data_sha256": feature_meta["data_sha256"],
                "split_sha256": feature_meta["split_sha256"],
                "git_commit": git_commit,
                "git_dirty": git_dirty,
            }
        )
        with meta_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(model_meta, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    test_mae_values = [float(per_seed[str(seed)]["test"]["mae"]) for seed in seeds]
    test_rmse_values = [float(per_seed[str(seed)]["test"]["rmse"]) for seed in seeds]
    test_spearman_values = [
        float(per_seed[str(seed)]["test"]["spearman"] or 0.0) for seed in seeds
    ]
    test_mae_mean, test_mae_std = _mean_std(test_mae_values)
    test_rmse_mean, test_rmse_std = _mean_std(test_rmse_values)
    test_spearman_mean, test_spearman_std = _mean_std(test_spearman_values)

    # 误差分析：取 test MAE 居中的 seed。
    median_seed = sorted(seeds, key=lambda value: test_mae_values[seeds.index(value)])[
        len(seeds) // 2
    ]
    error_analysis = _error_analysis(
        test_predictions[median_seed],
        PROJECT_ROOT / "data" / "processed" / "positions_clean.parquet",
        worst_path,
    )

    _plot_curve(models[seeds[0]].history, figure_path)

    payload: dict[str, Any] = {
        "model": "mlp",
        "architecture": [772, hidden, 1],
        "activation": config.get("activation", "relu"),
        "selected_lr": selected_lr,
        "l2": l2,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "seeds": seeds,
        "lr_grid": lr_results,
        "per_seed": per_seed,
        "aggregate": {
            "test_mae_mean": test_mae_mean,
            "test_mae_std": test_mae_std,
            "test_rmse_mean": test_rmse_mean,
            "test_rmse_std": test_rmse_std,
            "test_spearman_mean": test_spearman_mean,
            "test_spearman_std": test_spearman_std,
        },
        "error_analysis": error_analysis,
        "error_analysis_seed": median_seed,
        "runtime_sec": round(time.perf_counter() - started, 3),
        "data_sha256": feature_meta["data_sha256"],
        "split_sha256": feature_meta["split_sha256"],
        "features_meta_sha256": sha256_file(features_dir / "meta.json"),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    LOGGER.info("MLP 指标已写入：%s", metrics_path)
    return payload


def run_training(config_path: Path, seed_override: int | None = None) -> dict[str, Any]:
    config = _load_config(config_path)
    if config["model"] == "linear":
        return run_linear_training(config_path, seed_override)
    return run_mlp_training(config_path, seed_override)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="线性回归 / MLP 训练")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    payload = run_training(args.config, seed_override=args.seed)
    if payload.get("validation_only", False):
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if payload["model"] == "linear":
        print(f"selected lambda: {payload['selected_lambda']}")
        for name in ("train", "val", "test"):
            metrics = payload["splits"][name]
            print(
                f"{name}: n={metrics['n']:,} MAE={metrics['mae']:.2f} cp "
                f"RMSE={metrics['rmse']:.2f} cp Spearman={metrics['spearman']:.4f}"
            )
    else:
        print(f"selected learning rate: {payload['selected_lr']}")
        for seed in payload["seeds"]:
            metrics = payload["per_seed"][str(seed)]["test"]
            print(
                f"seed {seed}: test MAE={metrics['mae']:.2f} cp "
                f"RMSE={metrics['rmse']:.2f} Spearman={metrics['spearman']:.4f}"
            )
        aggregate = payload["aggregate"]
        print(
            f"mean test MAE={aggregate['test_mae_mean']:.2f} ± "
            f"{aggregate['test_mae_std']:.2f} cp"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
