"""审计保存特征的跨集合重叠，按训练输入是否出现过补充评价。"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import material_score_cp  # noqa: E402
from src.data import sha256_file  # noqa: E402
from src.metrics import mae, rmse, spearman  # noqa: E402


def input_keys(matrix: np.ndarray, chunk_size: int = 20000) -> list[bytes]:
    """按完整二值输入编码，保留行序与重复行。"""
    if matrix.ndim != 2 or matrix.shape[1] != 772:
        raise ValueError("特征必须为 (N, 772)")
    if chunk_size < 1:
        raise ValueError("chunk_size 必须为正数")
    keys = []
    for start in range(0, len(matrix), chunk_size):
        block = matrix[start:start + chunk_size]
        if not np.all((block == 0) | (block == 1)):
            raise ValueError("特征必须为二值")
        keys.extend(map(bytes, np.packbits(block, axis=1)))
    return keys


def overlap_counts(left: list, right: list) -> dict:
    """分别统计共有键数与两侧命中行数。"""
    shared = set(left) & set(right)
    left_rows = sum(key in shared for key in left)
    right_rows = sum(key in shared for key in right)
    return {
        "shared_unique": len(shared),
        "left_rows": left_rows,
        "right_rows": right_rows,
        "left_fraction": left_rows / len(left) if left else None,
        "right_fraction": right_rows / len(right) if right else None,
    }


def align_predictions(meta: pd.DataFrame, prediction: pd.DataFrame) -> pd.DataFrame:
    """按唯一标识关联，并核实标签，避免静默应用错误行序。"""
    columns = ["game_id", "fen"]
    if meta.duplicated(columns).any() or prediction.duplicated(columns).any():
        raise ValueError("预测关联标识不唯一")
    if len(meta) != len(prediction):
        raise ValueError("预测与元数据行数不一致")
    ordered = meta[columns].merge(prediction, on=columns, how="left",
                                  validate="one_to_one", sort=False)
    if ordered[["y_true", "y_pred"]].isna().any().any():
        raise ValueError("预测缺失或标识不匹配")
    values = ordered[["y_true", "y_pred"]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("预测含非有限值")
    expected = meta.target_pawn.to_numpy(dtype=np.float64) * 100
    if not np.allclose(ordered.y_true, expected, rtol=0, atol=1e-5):
        raise ValueError("预测真实标签与元数据不一致")
    return ordered


def subset_metrics(true: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict:
    true, pred = true[mask], pred[mask]
    n = len(true)
    if n == 0:
        return dict(n=0, mae_cp=None, rmse_cp=None, spearman=None, status="empty")
    correlation = None
    status = "spearman_undefined"
    if n > 1 and np.ptp(true) > 0 and np.ptp(pred) > 0:
        correlation = spearman(true, pred)
        status = "ok"
    return dict(n=n, mae_cp=mae(true, pred), rmse_cp=rmse(true, pred),
                spearman=correlation, status=status)


def shared_examples(left: pd.DataFrame, right: pd.DataFrame,
                    left_keys: list[bytes], right_keys: list[bytes]) -> dict:
    """按右侧命中行统计标签差，并保留五个跨集合配对样例。"""
    shared = set(left_keys) & set(right_keys)
    first = {}
    for index, key in enumerate(left_keys):
        if key in shared:
            first.setdefault(key, index)
    differences, examples = [], []
    changed = np.zeros(6, dtype=int)
    for index, key in enumerate(right_keys):
        if key not in shared:
            continue
        a, b = left.iloc[first[key]], right.iloc[index]
        difference = abs(float(a.target_pawn) - float(b.target_pawn)) * 100
        differences.append(difference)
        changed += np.array(a.fen.split()) != np.array(b.fen.split())
        if len(examples) < 5:
            examples.append({"left_game_id": a.game_id, "right_game_id": b.game_id,
                             "left_fen": a.fen, "right_fen": b.fen,
                             "left_label_cp": float(a.target_pawn) * 100,
                             "right_label_cp": float(b.target_pawn) * 100})
    return {
        "pairing": "each matched right row versus first matching left row",
        "paired_rows": len(differences),
        "label_abs_difference_cp_mean": float(np.mean(differences)) if differences else None,
        "label_abs_difference_cp_max": max(differences, default=None),
        "fen_field_difference_rows": dict(zip(
            ["board", "turn", "castling", "en_passant", "halfmove", "fullmove"],
            changed.tolist(), strict=True)),
        "examples": examples,
    }


def run(root: Path) -> None:
    feature_dir = root / "data/processed/features"
    metric_dir = root / "results/metrics"
    split_path = root / "data/splits/split_seed42.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    feature_meta = json.loads((feature_dir / "meta.json").read_text(encoding="utf-8"))
    consumed = [split_path, feature_dir / "meta.json", root / "scripts/audit_input_overlap.py",
                root / "src/metrics.py", root / "src/baseline.py"]
    frames, keys, games = {}, {}, {}
    for name in ("train", "val", "test"):
        x_path, y_path = feature_dir / f"{name}_X.npy", feature_dir / f"{name}_y.npy"
        meta_path = feature_dir / f"{name}_meta.parquet"
        consumed.extend([x_path, y_path, meta_path])
        matrix = np.load(x_path, mmap_mode="r")
        targets = np.load(y_path, mmap_mode="r")
        frames[name] = pd.read_parquet(meta_path)
        if list(matrix.shape) != feature_meta["splits"][name]["shape"]:
            raise ValueError(f"{name} 特征形状与 meta.json 不一致")
        if len(matrix) != len(frames[name]) or len(targets) != len(matrix):
            raise ValueError(f"{name} 特征、标签、元数据行数不一致")
        if not np.isfinite(targets).all() or not np.array_equal(
                targets, frames[name].target_pawn.to_numpy()):
            raise ValueError(f"{name} 标签与元数据不一致")
        games[name] = set(frames[name].game_id)
        if games[name] != set(split[name]["game_ids"]):
            raise ValueError(f"{name} 对局与 split 不一致")
        keys[name] = input_keys(matrix)

    pairs = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if games[left] & games[right]:
            raise ValueError("跨集合对局重叠")
        pairs[f"{left}_{right}"] = {
            "input": overlap_counts(keys[left], keys[right]),
            "full_fen": overlap_counts(frames[left].fen.tolist(), frames[right].fen.tolist()),
            "diagnostics": shared_examples(frames[left], frames[right], keys[left], keys[right]),
        }

    training_keys = set(keys["train"])
    seen = np.array([key in training_keys for key in keys["test"]])
    masks = {"all": np.ones(len(seen), dtype=bool), "seen_train": seen, "unseen_train": ~seen}
    test = frames["test"]
    true = test.target_pawn.to_numpy(dtype=np.float64) * 100
    rows, checks = [], {}
    names = [("material", None), ("linear", None)] + [("mlp", seed) for seed in range(3)]
    reference = {}
    for model in ("material_baseline", "linear", "mlp"):
        path = metric_dir / f"{model}.json"
        consumed.append(path)
        reference[model] = json.loads(path.read_text(encoding="utf-8"))
    for model, seed in names:
        if model == "material":
            pred = np.array([material_score_cp(fen) for fen in test.fen])
            expected = reference["material_baseline"]["splits"]["test"]
        else:
            filename = "linear_test.parquet" if model == "linear" else f"mlp_seed{seed}_test.parquet"
            path = root / "results/predictions" / filename
            consumed.append(path)
            pred = align_predictions(test, pd.read_parquet(path)).y_pred.to_numpy()
            expected = (reference["linear"]["splits"]["test"] if model == "linear"
                        else reference["mlp"]["per_seed"][str(seed)]["test"])
        metrics = {name: subset_metrics(true, pred, mask) for name, mask in masks.items()}
        for field, saved in (("mae_cp", "mae"), ("rmse_cp", "rmse"), ("spearman", "spearman")):
            if not np.isclose(metrics["all"][field], expected[saved], rtol=0, atol=1e-5):
                raise ValueError(f"{model}/{seed} 完整测试指标 {field} 与原结果不同")
        weighted = sum(m["n"] * (m["mae_cp"] or 0) for k, m in metrics.items() if k != "all")
        if not np.isclose(weighted / len(true), metrics["all"]["mae_cp"], rtol=0, atol=1e-9):
            raise ValueError("子集 MAE 加权不一致")
        checks[f"{model}_{seed}"] = "saved_metrics_and_weighted_mae_passed"
        for scope, values in metrics.items():
            rows.append(dict(model=model, seed=seed, scope=scope, **values))
    table = pd.DataFrame(rows)
    aggregate = {}
    for scope in masks:
        subset = table[(table.model == "mlp") & (table.scope == scope)]
        values = {}
        for metric in ("mae_cp", "rmse_cp", "spearman"):
            available = subset[metric].dropna()
            values[f"{metric}_mean"] = float(available.mean()) if len(available) else None
            values[f"{metric}_std"] = float(available.std(ddof=1)) if len(available) > 1 else None
        linear = table[(table.model == "linear") & (table.scope == scope)].iloc[0].mae_cp
        improvement = None
        if pd.notna(linear) and linear != 0 and values["mae_cp_mean"] is not None:
            improvement = (linear - values["mae_cp_mean"]) / linear * 100
        values["mae_improvement_vs_linear_percent"] = improvement
        aggregate[scope] = values
    payload = {
        "command": "E:/anaconda/python.exe scripts/audit_input_overlap.py",
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "feature_version": feature_meta["feature_version"],
        "definition": "exact equality of all 772 binary features, packed to complete bytes",
        "files_sha256": {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p) for p in consumed},
        "splits": {s: {"rows": len(keys[s]), "unique_inputs": len(set(keys[s])),
                       "games": len(games[s])} for s in keys},
        "pairs": pairs, "checks": checks, "mlp_aggregate": aggregate,
    }
    metric_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(metric_dir / "input_overlap_comparison.csv", index=False, encoding="utf-8")
    (metric_dir / "input_overlap_audit.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    run(parser.parse_args().root.resolve())
