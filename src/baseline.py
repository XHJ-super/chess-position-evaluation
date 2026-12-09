"""材料计数基线：不学习，只用棋子价值预测行棋方评分。"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pandas as pd

from src.data import sha256_file
from src.features import FEATURE_VERSION
from src.metrics import mae, rmse, spearman

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARQUET = PROJECT_ROOT / "data" / "processed" / "positions_clean.parquet"
DEFAULT_SPLIT = PROJECT_ROOT / "data" / "splits" / "split_seed42.json"
DEFAULT_OUT = PROJECT_ROOT / "results" / "metrics" / "material_baseline.json"

PIECE_VALUES_CP = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 300,
    chess.ROOK: 500,
    chess.QUEEN: 900,
}

LOGGER = logging.getLogger(__name__)


def material_score_cp(fen: str) -> float:
    """行棋方视角材料分，单位厘兵（P=100, N=300, B=300, R=500, Q=900）。"""
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise ValueError(f"非法 FEN：{fen!r}") from exc

    score = 0
    for piece_type, value in PIECE_VALUES_CP.items():
        score += value * (
            len(board.pieces(piece_type, board.turn))
            - len(board.pieces(piece_type, not board.turn))
        )
    return float(score)


def _load_split_assignment(split_path: Path, game_ids: set[str]) -> dict[str, str]:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    for name in ("train", "val", "test"):
        if name not in payload or "game_ids" not in payload[name]:
            raise ValueError(f"split JSON 缺少 {name}.game_ids")

    assignment: dict[str, str] = {}
    for name in ("train", "val", "test"):
        for game_id in payload[name]["game_ids"]:
            if game_id in assignment:
                raise ValueError(f"game_id 重复出现在多个 split：{game_id}")
            assignment[game_id] = name

    missing = game_ids - assignment.keys()
    extra = assignment.keys() - game_ids
    if missing:
        raise ValueError(f"split 缺少 {len(missing)} 个 game_id，例如 {sorted(missing)[:3]}")
    if extra:
        raise ValueError(f"split 多出 {len(extra)} 个 game_id，例如 {sorted(extra)[:3]}")
    return assignment


def _metrics_for(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | int | None]:
    score = spearman(y_true, y_pred)
    return {
        "n": int(y_true.size),
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "spearman": None if not np.isfinite(score) else score,
    }


def run_material_baseline(
    parquet_path: Path,
    split_path: Path,
    out_json: Path,
) -> dict[str, Any]:
    """在 train/val/test 上计算材料基线指标并写 JSON。"""
    started = time.perf_counter()
    frame = pd.read_parquet(parquet_path, columns=["fen", "target_pawn", "game_id"])
    assignment = _load_split_assignment(split_path, set(frame["game_id"].unique()))
    frame["split"] = frame["game_id"].map(assignment)

    fens = frame["fen"].to_numpy()
    predictions = np.empty(len(frame), dtype=np.float64)
    invalid: list[str] = []
    for index, fen in enumerate(fens):
        try:
            predictions[index] = material_score_cp(str(fen))
        except ValueError:
            predictions[index] = np.nan
            invalid.append(str(fen))
        if (index + 1) % 200_000 == 0:
            LOGGER.info("材料分进度：%s / %s", f"{index + 1:,}", f"{len(fens):,}")

    if invalid:
        examples = invalid[:5]
        raise RuntimeError(f"发现 {len(invalid)} 个非法 FEN，已停止；示例：{examples}")

    splits: dict[str, dict[str, float | int | None]] = {}
    for name in ("train", "val", "test"):
        mask = (frame["split"] == name).to_numpy()
        y_true = frame.loc[mask, "target_pawn"].to_numpy(dtype=np.float64) * 100.0
        splits[name] = _metrics_for(y_true, predictions[mask])

    payload: dict[str, Any] = {
        "feature_version": FEATURE_VERSION,
        "baseline": "material",
        "values": {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9},
        "splits": splits,
        "n_invalid_fens": 0,
        "data_sha256": sha256_file(parquet_path),
        "split_sha256": sha256_file(split_path),
        "runtime_sec": round(time.perf_counter() - started, 3),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    LOGGER.info("材料基线已写入：%s", out_json)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="材料计数基线")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    payload = run_material_baseline(args.parquet, args.split, args.out)
    for name in ("train", "val", "test"):
        metrics = payload["splits"][name]
        print(
            f"{name}: n={metrics['n']:,} MAE={metrics['mae']:.2f} cp "
            f"RMSE={metrics['rmse']:.2f} cp Spearman={metrics['spearman']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
