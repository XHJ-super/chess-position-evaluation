"""回归指标：MAE / RMSE / Spearman。"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _validate_pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if true.ndim != 1 or pred.ndim != 1:
        raise ValueError(f"输入必须是一维数组：y_true.ndim={true.ndim}, y_pred.ndim={pred.ndim}")
    if true.size == 0:
        raise ValueError("输入不能为空")
    if true.size != pred.size:
        raise ValueError(f"长度不一致：y_true={true.size}, y_pred={pred.size}")
    return true, pred


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """平均绝对误差（输入单位与输出一致，本项目为厘兵）。"""
    true, pred = _validate_pair(y_true, y_pred)
    return float(np.mean(np.abs(pred - true)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """均方根误差。"""
    true, pred = _validate_pair(y_true, y_pred)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman 秩相关系数；序列为常数时返回 nan。"""
    true, pred = _validate_pair(y_true, y_pred)
    return float(stats.spearmanr(true, pred).statistic)
