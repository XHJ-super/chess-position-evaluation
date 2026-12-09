"""回归指标的单元测试（T02）。"""

from __future__ import annotations

import numpy as np
import pytest

from src.metrics import mae, rmse, spearman


def test_mae_and_rmse_on_known_arrays() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 4.0])
    assert mae(y_true, y_pred) == pytest.approx(1.0 / 3.0)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(1.0 / 3.0))


def test_spearman_on_monotonic_relationship() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([10.0, 20.0, 30.0, 40.0])
    assert spearman(y_true, y_pred) == pytest.approx(1.0)


def test_metric_input_validation() -> None:
    with pytest.raises(ValueError, match="长度不一致"):
        mae(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="不能为空"):
        rmse(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="一维"):
        spearman(np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]]))
