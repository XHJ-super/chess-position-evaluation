"""FEN -> 772 维行棋方视角特征（v1）。

布局：
    [0:384]    己方 6 个棋子平面，顺序 P, N, B, R, Q, K
    [384:768]  对方 6 个棋子平面，顺序同上
    [768:772]  易位权：己方 K、己方 Q、对方 K、对方 Q

每个平面按 rank 8 -> rank 1、file a -> h 展平：
    row = 7 - chess.square_rank(square)
    col = chess.square_file(square)
    index = row * 8 + col
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pandas as pd

from src.data import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIM = 772
FEATURE_VERSION = "v1"
FEATURE_VERSIONS = ("v1", "v2_stm_vertical")


def validate_feature_version(actual: str, expected: str | None = None) -> None:
    if actual not in FEATURE_VERSIONS:
        raise ValueError(f"未知特征版本 {actual!r}")
    if expected is not None and actual != expected:
        raise ValueError(f"特征版本不匹配 {actual!r} vs {expected!r}")

PLANE_SIZE = 8 * 8
OWN_OFFSET = 0
OPPONENT_OFFSET = 6 * PLANE_SIZE
CASTLING_OFFSET = 12 * PLANE_SIZE

PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)

LOGGER = logging.getLogger(__name__)


def _write_planes(
    features: np.ndarray,
    board: chess.Board,
    color: chess.Color,
    base_offset: int,
) -> None:
    """把某一方的 6 个棋子平面写入 features。"""
    for plane, piece_type in enumerate(PIECE_TYPES):
        plane_offset = base_offset + plane * PLANE_SIZE
        for square in board.pieces(piece_type, color):
            row = 7 - chess.square_rank(square)
            column = chess.square_file(square)
            features[plane_offset + row * 8 + column] = 1


def fen_to_features(fen: str, version: str = FEATURE_VERSION) -> np.ndarray:
    """返回 shape=(772,), dtype=uint8 的行棋方视角特征；非法 FEN 抛 ValueError。"""
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise ValueError(f"非法 FEN：{fen!r}") from exc
    if not board.is_valid():
        raise ValueError(f"非法 FEN：{fen!r}（局面不合法）")

    validate_feature_version(version)
    own_color = board.turn
    opponent_color = not own_color
    features = np.zeros(FEATURE_DIM, dtype=np.uint8)

    _write_planes(features, board, own_color, OWN_OFFSET)
    _write_planes(features, board, opponent_color, OPPONENT_OFFSET)

    features[CASTLING_OFFSET] = board.has_kingside_castling_rights(own_color)
    features[CASTLING_OFFSET + 1] = board.has_queenside_castling_rights(own_color)
    features[CASTLING_OFFSET + 2] = board.has_kingside_castling_rights(opponent_color)
    features[CASTLING_OFFSET + 3] = board.has_queenside_castling_rights(opponent_color)
    if version == "v2_stm_vertical" and board.turn == chess.BLACK:
        features[:768] = features[:768].reshape(12, 8, 8)[:, ::-1, :].copy().reshape(-1)
    return features


def build_feature_matrix(fens: Iterable[str], version: str = FEATURE_VERSION) -> np.ndarray:
    """返回 shape=(N, 772), dtype=uint8 的特征矩阵。

    输出矩阵本身必须一次性分配；对已知长度的序列逐行编码，不复制 FEN 列表。
    生成器输入会先物化为列表（无法预知长度）。
    """
    try:
        total = len(fens)  # type: ignore[arg-type]
        iterator: Iterable[str] = fens
    except TypeError:
        rows = list(fens)
        total = len(rows)
        iterator = rows

    matrix = np.zeros((total, FEATURE_DIM), dtype=np.uint8)
    count = 0
    for index, fen in enumerate(iterator):
        if index >= total:
            raise ValueError(f"输入元素数量超过声明的长度 {total}")
        matrix[index] = fen_to_features(fen, version)
        count += 1
    if count != total:
        raise ValueError(f"输入元素数量 {count} 与长度 {total} 不一致")
    return matrix


def _split_assignment(split_path: Path, game_ids: set[str]) -> dict[str, str]:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    assignment: dict[str, str] = {}
    for name in ("train", "val", "test"):
        if name not in payload:
            raise ValueError(f"split JSON 缺少 {name}")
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


def _verify_written(
    out_dir: Path,
    name: str,
    n_rows: int,
    sample_size: int = 334,
    version: str = FEATURE_VERSION,
) -> int:
    """从已写出的 memmap 中抽样，与 fen_to_features 逐行比对。"""
    matrix = np.load(out_dir / f"{name}_X.npy", mmap_mode="r")
    meta = pd.read_parquet(out_dir / f"{name}_meta.parquet", columns=["fen"])
    if matrix.shape != (n_rows, FEATURE_DIM):
        raise RuntimeError(f"{name} 特征形状错误：{matrix.shape}")
    if len(meta) != n_rows:
        raise RuntimeError(f"{name} meta 行数错误：{len(meta)} != {n_rows}")

    rng = np.random.default_rng(0)
    count = min(sample_size, n_rows)
    picks = rng.choice(n_rows, size=count, replace=False)
    for index in picks:
        expected = fen_to_features(str(meta.iloc[int(index)]["fen"]), version)
        if not np.array_equal(matrix[int(index)], expected):
            raise RuntimeError(f"{name} 第 {index} 行特征与 fen_to_features 不一致")
    return count


def write_features(
    parquet_path: Path,
    split_path: Path,
    out_dir: Path,
    chunk_size: int = 20_000,
    version: str = FEATURE_VERSION,
) -> dict[str, Any]:
    """分块构建 train/val/test 特征，用 memmap 写 .npy，返回 meta。"""
    validate_feature_version(version)
    if chunk_size < 1:
        raise ValueError(f"chunk_size 必须为正数：{chunk_size}")

    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        validate_feature_version(previous["feature_version"], version)
    free_bytes = shutil.disk_usage(out_dir).free
    if free_bytes < 2 * 1024**3:
        raise RuntimeError(f"磁盘剩余空间不足 2GB：{free_bytes / 1024**3:.2f}GB")

    frame = pd.read_parquet(parquet_path, columns=["fen", "target_pawn", "game_id"])
    assignment = _split_assignment(split_path, set(frame["game_id"].unique()))
    split_of = frame["game_id"].map(assignment)
    if split_of.isna().any():
        raise RuntimeError("存在未分配 split 的行")

    fens = frame["fen"].to_numpy()
    targets = frame["target_pawn"].to_numpy(dtype=np.float32)
    meta: dict[str, Any] = {
        "feature_version": version,
        "complete": False,
        "code_sha256": sha256_file(Path(__file__)),
        "chunk_size": chunk_size,
        "data_sha256": sha256_file(parquet_path),
        "split_sha256": sha256_file(split_path),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "splits": {},
    }

    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    for name in ("train", "val", "test"):
        indices = np.flatnonzero((split_of == name).to_numpy())
        n_rows = int(indices.size)
        x_path = out_dir / f"{name}_X.npy"
        matrix = np.lib.format.open_memmap(
            x_path, mode="w+", dtype=np.uint8, shape=(n_rows, FEATURE_DIM)
        )
        labels = np.empty(n_rows, dtype=np.float32)
        for start in range(0, n_rows, chunk_size):
            stop = min(start + chunk_size, n_rows)
            chunk_indices = indices[start:stop]
            block = np.empty((chunk_indices.size, FEATURE_DIM), dtype=np.uint8)
            for row, fen in enumerate(fens[chunk_indices]):
                block[row] = fen_to_features(str(fen), version)
            matrix[start:stop] = block
            labels[start:stop] = targets[chunk_indices]
            if stop % 200_000 == 0 or stop == n_rows:
                LOGGER.info("%s 特征构建：%s / %s", name, f"{stop:,}", f"{n_rows:,}")
        matrix.flush()
        del matrix
        np.save(out_dir / f"{name}_y.npy", labels)

        split_meta = frame.iloc[indices][["fen", "game_id", "target_pawn"]].reset_index(drop=True)
        split_meta.to_parquet(out_dir / f"{name}_meta.parquet", index=False)
        meta["splits"][name] = {
            "n": n_rows,
            "shape": [n_rows, FEATURE_DIM],
            "dtype": "uint8",
            "y_dtype": "float32",
        }

    checked = 0
    for name in ("train", "val", "test"):
        checked += _verify_written(out_dir, name, int(meta["splits"][name]["n"]), version=version)
    meta["complete"] = True
    meta["verification"] = {"n_checked": checked, "passed": True}
    meta["elapsed_sec"] = round(time.perf_counter() - started, 3)

    with (out_dir / "meta.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    LOGGER.info("全量特征已写入：%s（耗时 %.1fs）", out_dir, meta["elapsed_sec"])
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="特征构建")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="分块构建全量特征")
    build.add_argument(
        "--parquet",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "positions_clean.parquet",
    )
    build.add_argument(
        "--split",
        type=Path,
        default=PROJECT_ROOT / "data" / "splits" / "split_seed42.json",
    )
    build.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "features",
    )
    build.add_argument("--version", choices=FEATURE_VERSIONS, default=FEATURE_VERSION)
    build.add_argument("--chunk-size", type=int, default=20_000)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.command == "build":
        meta = write_features(args.parquet, args.split, args.out, chunk_size=args.chunk_size, version=args.version)
        for name in ("train", "val", "test"):
            print(f"{name}: n={meta['splits'][name]['n']:,} shape={meta['splits'][name]['shape']}")
        print(f"verified rows: {meta['verification']['n_checked']}")
    else:  # pragma: no cover
        raise ValueError(f"未知子命令：{args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
