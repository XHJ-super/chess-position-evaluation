"""核查 v1 编码在颜色交换与纵向镜像下的关系。"""

from __future__ import annotations

import argparse
import inspect
import json
import platform
import sys
from pathlib import Path

import chess
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import sha256_file  # noqa: E402
from src.features import FEATURE_VERSION, fen_to_features  # noqa: E402


def check_board(board: chess.Board) -> dict:
    """返回可检查的关系标志，方向始终按 rank 轴转换。"""
    mirrored = board.mirror()
    original = fen_to_features(board.fen(en_passant="fen"))
    transformed = fen_to_features(mirrored.fen(en_passant="fen"))
    return {
        "planes_vertical": bool(np.array_equal(
            original[:768].reshape(12, 8, 8)[:, ::-1, :],
            transformed[:768].reshape(12, 8, 8))),
        "castling_equal": bool(np.array_equal(original[768:], transformed[768:])),
        "double_mirror_restores_fen": board.fen(en_passant="fen") == mirrored.mirror().fen(en_passant="fen"),
        "features_equal": bool(np.array_equal(original, transformed)),
        "different_bits": int(np.count_nonzero(original != transformed)),
    }


def run(root: Path, sample_size: int = 1200, seed: int = 20261107) -> dict:
    if sample_size < 2 or sample_size % 2:
        raise ValueError("sample_size 必须为不小于 2 的偶数")
    feature_dir = root / "data/processed/features"
    meta_path = feature_dir / "train_meta.parquet"
    x_path = feature_dir / "train_X.npy"
    frame = pd.read_parquet(meta_path)
    matrix = np.load(x_path, mmap_mode="r")
    if matrix.shape != (len(frame), 772):
        raise ValueError("保存特征与元数据形状不一致")
    turns = frame.fen.str.split().str[1]
    rng = np.random.default_rng(seed)
    indices = []
    for turn in ("w", "b"):
        candidates = np.flatnonzero(turns.to_numpy() == turn)
        indices.extend(rng.choice(candidates, size=sample_size // 2, replace=False).tolist())
    records, failures, examples = [], [], []
    for index in indices:
        board = chess.Board(frame.iloc[index].fen)
        result = check_board(board)
        result["saved_feature_equal"] = bool(np.array_equal(
            matrix[index], fen_to_features(frame.iloc[index].fen)))
        records.append(result)
        example = {"row_index": index, "fen": board.fen(en_passant="fen"),
                   "mirror_fen": board.mirror().fen(en_passant="fen"), **result}
        if not all(result[field] for field in (
                "planes_vertical", "castling_equal", "double_mirror_restores_fen", "saved_feature_equal")):
            failures.append(example)
        if len(examples) < 5 and not result["features_equal"]:
            examples.append(example)
    bits = np.array([r["different_bits"] for r in records])
    fixed_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    dependencies = [Path(__file__).resolve(), root / "src/features.py", root / "src/data.py",
                    meta_path, x_path, feature_dir / "meta.json", Path(chess.__file__).resolve()]
    files = {}
    for path in dependencies:
        name = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        files[name.replace("\\", "/")] = sha256_file(path)
    payload = {
        "command": f"E:/anaconda/python.exe scripts/audit_feature_symmetry.py --sample-size {sample_size} --seed {seed}",
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "chess": chess.__version__, "feature_version": FEATURE_VERSION,
        "purpose": "feature transformation audit; no prediction accuracy experiment",
        "sampling": {"split": "train", "seed": seed, "n": sample_size,
                     "white": sample_size // 2, "black": sample_size // 2, "row_indices": indices},
        "checks": {field: sum(r[field] for r in records) for field in (
            "planes_vertical", "castling_equal", "double_mirror_restores_fen", "saved_feature_equal")},
        "failure_count": len(failures), "failures": failures,
        "features_equal_count": sum(r["features_equal"] for r in records),
        "features_equal_fraction": sum(r["features_equal"] for r in records) / sample_size,
        "different_bits": {"min": int(bits.min()), "median": float(np.median(bits)),
                           "max": int(bits.max()), "mean": float(bits.mean())},
        "fixed_example": {"fen": fixed_fen, **check_board(chess.Board(fixed_fen))},
        "examples": examples,
        "mirror_implementation": {
            "Board.mirror": inspect.getsource(chess.Board.mirror),
            "Board.apply_mirror": inspect.getsource(chess.Board.apply_mirror),
            "Board.apply_transform": inspect.getsource(chess.Board.apply_transform),
            "BaseBoard.apply_mirror": inspect.getsource(chess.BaseBoard.apply_mirror),
        },
        "files_sha256": files,
    }
    out = root / "results/metrics/feature_symmetry_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in (
        "checks", "failure_count", "features_equal_count", "different_bits", "fixed_example")}, indent=2))
    if failures:
        raise RuntimeError(f"编码关系核查失败 {len(failures)} 例，详见 {out}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--sample-size", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20261107)
    args = parser.parse_args()
    run(args.root.resolve(), args.sample_size, args.seed)
