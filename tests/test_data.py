"""数据审计与清洗的单元测试（T01）。"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import (
    CLEAN_COLUMNS,
    build_clean_frame,
    check_fens,
    material_table,
    sha256_file,
)

FEN_A = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
FEN_B = "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1"
FEN_C = "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1"
FEN_D = "rnbqkbnr/pppppppp/8/8/1P6/8/P1PPPPPP/RNBQKBNR b KQkq - 0 1"
FEN_E = "rnbqkbnr/pppppppp/8/8/P7/8/1PPPPPPP/RNBQKBNR b KQkq - 0 1"
FEN_F = "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
FEN_G = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"

SOURCE_COLUMNS = [
    "fen",
    "score",
    "depth",
    "game_id",
    "opening",
    "termination",
    "white_elo",
    "black_elo",
    "white_result",
    "black_result",
]


def _make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            [FEN_A, -35, 20, "g1", "King's Pawn", "Normal", 1600.0, 1500.0, "1", "0"],
            [FEN_A, -40, 20, "g2", "King's Pawn", "Normal", 1500.0, 1500.0, "0", "1"],
            [FEN_B, np.nan, 20, "g1", "King's Pawn", "Normal", 1600.0, 1500.0, "1", "0"],
            [FEN_C, 10, 10, "g2", "Queen's Pawn", "Normal", 1400.0, 1400.0, "1/2", "1/2"],
            [FEN_D, 1200, 70, "g1", "Queen's Pawn", "Normal", 1600.0, 1500.0, "1", "0"],
            [FEN_E, 1600, 20, "g1", "Other", "Time forfeit", 1200.0, 1200.0, "1", "0"],
            [FEN_F, 36, 22, "g1", "Other", "Normal", 1700.0, 1650.0, "1/2", "1/2"],
            [FEN_G, 0, 25, "g2", "Other", "Normal", 1300.0, 1350.0, "1", "0"],
        ],
        columns=SOURCE_COLUMNS,
    )


@pytest.fixture()
def raw_csv_text() -> str:
    return _make_frame().to_csv(index=False)


def test_sha256_file_matches_known_digest() -> None:
    path = Path(__file__).resolve()
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha256_file(path) == expected


def test_build_clean_frame_applies_rules_in_order(raw_csv_text: str) -> None:
    stats: dict[str, int] = {}
    frame = build_clean_frame(io.StringIO(raw_csv_text), chunksize=2, stats=stats)

    assert list(frame.columns) == CLEAN_COLUMNS
    assert len(frame) == 3
    assert stats == {
        "raw": 8,
        "score_nonnull": 7,
        "depth_ok": 5,
        "score_range_ok": 4,
        "deduped": 3,
    }
    assert frame["fen"].is_unique
    assert frame["score"].notna().all()
    assert frame["score"].between(-1500, 1500).all()
    assert frame["depth"].between(15, 60).all()
    assert frame["score"].dtype == np.int16
    assert frame["depth"].dtype == np.int16
    assert frame["target_pawn"].dtype == np.float32


def test_target_pawn_is_score_over_100(raw_csv_text: str) -> None:
    frame = build_clean_frame(io.StringIO(raw_csv_text), chunksize=3)
    assert np.allclose(frame["target_pawn"], frame["score"] / 100.0, rtol=0, atol=1e-6)


def test_dedup_keeps_first_occurrence_across_chunks(raw_csv_text: str) -> None:
    frame = build_clean_frame(io.StringIO(raw_csv_text), chunksize=1)
    first = frame.loc[frame["fen"] == FEN_A].iloc[0]
    assert int(first["score"]) == -35
    assert first["game_id"] == "g1"


def test_check_fens_counts_invalid() -> None:
    invalid, examples = check_fens(np.array([FEN_A, FEN_B, "not-a-fen"]))
    assert invalid == 1
    assert len(examples) == 1
    assert examples[0][0] == "not-a-fen"


def test_material_table_is_side_to_move_aware() -> None:
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    after_e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    table = material_table(np.array([start, after_e4]))
    assert table["material_white"].tolist() == [0, 0]
    assert table["material_stm"].tolist() == [0, 0]
    assert table["turn"].tolist() == ["w", "b"]
