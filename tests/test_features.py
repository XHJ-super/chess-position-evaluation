"""772 维行棋方视角特征的单元测试（T02）。"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import pytest

from src.data import sha256_file
from src.features import (
    FEATURE_DIM,
    OPPONENT_OFFSET,
    OWN_OFFSET,
    build_feature_matrix,
    fen_to_features,
    write_features,
)

TESTS_DIR = Path(__file__).resolve().parent

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


def _plane_index(square: int) -> int:
    row = 7 - chess.square_rank(square)
    column = chess.square_file(square)
    return row * 8 + column


def test_initial_position_shape_dtype_and_count() -> None:
    features = fen_to_features(START_FEN)
    assert features.shape == (FEATURE_DIM,)
    assert features.dtype == np.uint8
    assert int(features.sum()) == 36
    assert int(features[OWN_OFFSET : OWN_OFFSET + 384].sum()) == 16
    assert int(features[OPPONENT_OFFSET : OPPONENT_OFFSET + 384].sum()) == 16
    assert features[768:772].tolist() == [1, 1, 1, 1]


def test_after_e4_black_perspective_planes() -> None:
    features = fen_to_features(AFTER_E4)
    e4 = _plane_index(chess.E4)
    e2 = _plane_index(chess.E2)
    e7 = _plane_index(chess.E7)

    # 行棋方是黑方：白兵在“对方兵”平面。
    assert features[OPPONENT_OFFSET + e4] == 1
    assert features[OWN_OFFSET + e4] == 0

    # e2 已经空出：不在己方（黑）兵平面，也不在对方兵平面。
    assert features[OWN_OFFSET + e2] == 0
    assert features[OPPONENT_OFFSET + e2] == 0

    # e7 的黑兵在己方兵平面。
    assert features[OWN_OFFSET + e7] == 1
    assert features[OPPONENT_OFFSET + e7] == 0


def test_castling_rights_are_side_to_move_relative() -> None:
    fen = "4k3/8/8/8/8/8/8/4K2R w K - 0 1"
    features = fen_to_features(fen)
    # 白方行棋：己方有 K 侧易位，没有 Q 侧；对方无易位。
    assert features[768:772].tolist() == [1, 0, 0, 0]


def test_invalid_fen_raises_with_fen_in_message() -> None:
    with pytest.raises(ValueError, match="非法 FEN"):
        fen_to_features("this is not a fen")


def test_feature_encoding_is_deterministic() -> None:
    first = fen_to_features(AFTER_E4)
    second = fen_to_features(AFTER_E4)
    assert np.array_equal(first, second)


def test_v1_mirror_counterexample() -> None:
    from scripts.audit_feature_symmetry import check_board

    result = check_board(chess.Board(AFTER_E4))
    assert not result["features_equal"]
    assert result["different_bits"] == 64
    assert result["planes_vertical"]
    assert result["castling_equal"]


@pytest.mark.parametrize("turn", ["w", "b"])
@pytest.mark.parametrize("castling", ["KQkq", "Kq", "Qk", "K", "q", "-"])
def test_v1_mirror_planes_castling_and_involution(turn, castling) -> None:
    from scripts.audit_feature_symmetry import check_board

    board = chess.Board(f"r3k2r/8/8/8/8/8/8/R3K2R {turn} {castling} - 0 1")
    assert board.is_valid()
    result = check_board(board)
    assert result["planes_vertical"]
    assert result["castling_equal"]
    assert result["double_mirror_restores_fen"]
    np.testing.assert_array_equal(
        fen_to_features(board.fen()), fen_to_features(board.mirror().mirror().fen()))


def test_mirror_en_passant_semantics_and_omission() -> None:
    board = chess.Board()
    for move in ["e2e4", "a7a6", "e4e5", "d7d5"]:
        board.push_uci(move)
    assert board.has_legal_en_passant()
    mirrored = board.mirror()
    assert mirrored.has_legal_en_passant()
    assert mirrored.ep_square == chess.square_mirror(board.ep_square)
    assert mirrored.turn != board.turn
    assert mirrored.piece_at(chess.E4) == chess.Piece(chess.PAWN, chess.BLACK)
    assert mirrored.mirror().fen(en_passant="fen") == board.fen(en_passant="fen")
    without_ep = board.copy()
    without_ep.ep_square = None
    np.testing.assert_array_equal(fen_to_features(board.fen()), fen_to_features(without_ep.fen()))


def test_build_feature_matrix_shape_dtype_and_values() -> None:
    matrix = build_feature_matrix([START_FEN, AFTER_E4])
    assert matrix.shape == (2, FEATURE_DIM)
    assert matrix.dtype == np.uint8
    assert matrix.sum(axis=1).tolist() == [36, 36]
    assert np.array_equal(matrix[0], fen_to_features(START_FEN))
    assert np.array_equal(matrix[1], fen_to_features(AFTER_E4))


def test_write_features_end_to_end() -> None:
    work = TESTS_DIR / f"_features_{uuid.uuid4().hex}"
    parquet_path = work / "positions.parquet"
    split_path = work / "split.json"
    out_dir = work / "features"
    work.mkdir()
    frame = pd.DataFrame(
        {
            "fen": [START_FEN, AFTER_E4] * 15,
            "target_pawn": [0.0, -0.35] * 15,
            "game_id": (["g1"] * 10) + (["g2"] * 10) + (["g3"] * 10),
        }
    )
    split = {
        "train": {"game_ids": ["g1"]},
        "val": {"game_ids": ["g2"]},
        "test": {"game_ids": ["g3"]},
    }
    try:
        frame.to_parquet(parquet_path, index=False)
        split_path.write_text(json.dumps(split), encoding="utf-8")
        meta = write_features(parquet_path, split_path, out_dir, chunk_size=4)

        assert meta["feature_version"] == "v1"
        assert meta["data_sha256"] == sha256_file(parquet_path)
        assert meta["split_sha256"] == sha256_file(split_path)
        assert meta["verification"] == {"n_checked": 30, "passed": True}

        for name in ("train", "val", "test"):
            matrix = np.load(out_dir / f"{name}_X.npy")
            labels = np.load(out_dir / f"{name}_y.npy")
            meta_frame = pd.read_parquet(out_dir / f"{name}_meta.parquet")
            assert matrix.shape == (10, FEATURE_DIM)
            assert matrix.dtype == np.uint8
            assert labels.shape == (10,)
            assert labels.dtype == np.float32
            assert len(meta_frame) == 10

        train_matrix = np.load(out_dir / "train_X.npy")
        train_meta = pd.read_parquet(out_dir / "train_meta.parquet")
        for index in range(len(train_meta)):
            expected = fen_to_features(str(train_meta.iloc[index]["fen"]))
            assert np.array_equal(train_matrix[index], expected)
    finally:
        shutil.rmtree(work, ignore_errors=True)
