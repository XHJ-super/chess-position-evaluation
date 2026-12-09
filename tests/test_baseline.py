"""材料基线的单元测试（T02）。"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pandas as pd
import pytest

from src.baseline import material_score_cp, run_material_baseline

TESTS_DIR = Path(__file__).resolve().parent
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
WHITE_QUEEN_FEN = "4k3/8/8/8/8/8/8/Q3K3 w - - 0 1"


def test_material_score_from_side_to_move_perspective() -> None:
    assert material_score_cp(START_FEN) == pytest.approx(0.0)
    assert material_score_cp(WHITE_QUEEN_FEN) == pytest.approx(900.0)
    black_to_move = WHITE_QUEEN_FEN.replace(" w ", " b ")
    assert material_score_cp(black_to_move) == pytest.approx(-900.0)


def _fixture_paths() -> tuple[Path, Path, Path]:
    token = uuid.uuid4().hex
    return (
        TESTS_DIR / f"_baseline_{token}.parquet",
        TESTS_DIR / f"_baseline_{token}.json",
        TESTS_DIR / f"_baseline_{token}_out.json",
    )


def test_run_material_baseline_writes_metrics() -> None:
    parquet_path, split_path, out_path = _fixture_paths()
    frame = pd.DataFrame(
        {
            "fen": [START_FEN, WHITE_QUEEN_FEN] * 3,
            "target_pawn": [0.0, 9.0] * 3,
            "game_id": ["g1", "g1", "g2", "g2", "g3", "g3"],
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
        payload = run_material_baseline(parquet_path, split_path, out_path)

        assert payload["baseline"] == "material"
        assert payload["feature_version"] == "v1"
        assert payload["n_invalid_fens"] == 0
        for name in ("train", "val", "test"):
            metrics = payload["splits"][name]
            assert metrics["n"] == 2
            assert metrics["mae"] == pytest.approx(0.0)
            assert metrics["rmse"] == pytest.approx(0.0)
            assert metrics["spearman"] == pytest.approx(1.0)

        saved = json.loads(out_path.read_text(encoding="utf-8"))
        assert saved["splits"]["test"]["n"] == 2
    finally:
        for path in (parquet_path, split_path, out_path):
            path.unlink(missing_ok=True)


def test_run_material_baseline_stops_on_invalid_fen() -> None:
    parquet_path, split_path, out_path = _fixture_paths()
    frame = pd.DataFrame(
        {
            "fen": ["not-a-fen"],
            "target_pawn": [0.0],
            "game_id": ["g1"],
        }
    )
    split = {
        "train": {"game_ids": ["g1"]},
        "val": {"game_ids": []},
        "test": {"game_ids": []},
    }
    try:
        frame.to_parquet(parquet_path, index=False)
        split_path.write_text(json.dumps(split), encoding="utf-8")
        with pytest.raises(RuntimeError, match="非法 FEN"):
            run_material_baseline(parquet_path, split_path, out_path)
        assert not out_path.exists()
    finally:
        for path in (parquet_path, split_path, out_path):
            path.unlink(missing_ok=True)
