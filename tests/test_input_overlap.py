"""输入重叠审计与预测对齐的回归测试。"""

import chess
import numpy as np
import pandas as pd
import pytest

from scripts.audit_input_overlap import (
    align_predictions,
    input_keys,
    overlap_counts,
    subset_metrics,
)
from src.features import fen_to_features


def test_counter_difference_has_identical_input():
    first = chess.STARTING_FEN
    second = first.rsplit(" ", 2)[0] + " 4 3"
    assert first != second
    matrix = np.stack([fen_to_features(first), fen_to_features(second)])
    assert input_keys(matrix)[0] == input_keys(matrix)[1]


def test_overlap_counts_distinguish_keys_and_rows():
    result = overlap_counts([b"a", b"a", b"b"], [b"a", b"a", b"c", b"d"])
    assert result["shared_unique"] == 1
    assert result["left_rows"] == result["right_rows"] == 2
    assert result["left_fraction"] == 2 / 3
    assert result["right_fraction"] == 0.5
    assert overlap_counts([], [b"a"])["left_fraction"] is None


def test_input_keys_validate_and_chunk():
    matrix = np.zeros((3, 772), dtype=np.uint8)
    matrix[1, -1] = 1
    assert input_keys(matrix, chunk_size=1) == input_keys(matrix)
    assert input_keys(matrix)[0] != input_keys(matrix)[1]
    matrix[0, 0] = 2
    with pytest.raises(ValueError, match="二值"):
        input_keys(matrix)
    with pytest.raises(ValueError, match="772"):
        input_keys(np.zeros((2, 4)))


def test_subsets_partition_and_weighted_mae():
    true, pred = np.array([1., 2., 5.]), np.array([2., 4., 2.])
    seen = np.array([True, False, False])
    a, b = subset_metrics(true, pred, seen), subset_metrics(true, pred, ~seen)
    full = subset_metrics(true, pred, np.ones(3, dtype=bool))
    assert not (seen & ~seen).any()
    assert a["n"] + b["n"] == full["n"]
    assert (a["n"] * a["mae_cp"] + b["n"] * b["mae_cp"]) / 3 == full["mae_cp"]
    assert a["spearman"] is None
    assert a["status"] == "spearman_undefined"
    empty = subset_metrics(true, pred, np.zeros(3, dtype=bool))
    assert empty["status"] == "empty"
    assert empty["mae_cp"] is None


def test_predictions_reorder_and_reject_misalignment():
    meta = pd.DataFrame(dict(game_id=["g1", "g2"], fen=["f1", "f2"], target_pawn=[1., 2.]))
    pred = pd.DataFrame(dict(game_id=["g2", "g1"], fen=["f2", "f1"],
                             y_true=[200., 100.], y_pred=[190., 90.]))
    assert align_predictions(meta, pred).y_pred.tolist() == [90., 190.]
    bad = pred.copy()
    bad.loc[0, "fen"] = "missing"
    with pytest.raises(ValueError, match="标识不匹配"):
        align_predictions(meta, bad)
    bad = pred.copy()
    bad.loc[0, "y_true"] = 100.
    with pytest.raises(ValueError, match="真实标签"):
        align_predictions(meta, bad)
    with pytest.raises(ValueError, match="不唯一"):
        align_predictions(meta, pd.concat([pred.iloc[:1], pred.iloc[:1]]))
