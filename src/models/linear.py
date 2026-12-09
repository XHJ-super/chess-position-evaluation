"""从零实现的岭回归（闭式解，分块累积正规方程）。"""

from __future__ import annotations

import json
import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from src.features import validate_feature_version

try:  # MKL/OpenBLAS 多线程在部分沙箱环境会卡死；有就限制为单线程。
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - 环境缺少时退回默认 BLAS
    threadpool_limits = None

LOGGER = logging.getLogger(__name__)


def _blas_limit() -> Any:
    if threadpool_limits is None:
        return nullcontext()
    return threadpool_limits(limits=1, user_api="blas")


def linear_gradient(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
) -> tuple[np.ndarray, float]:
    """MSE 损失 L = mean((Xw+b-y)^2) 对 w、b 的解析梯度。"""
    features = np.asarray(X, dtype=np.float64)
    targets = np.asarray(y, dtype=np.float64).reshape(-1)
    weights = np.asarray(w, dtype=np.float64).reshape(-1)
    if features.ndim != 2:
        raise ValueError(f"X 必须是二维：ndim={features.ndim}")
    if targets.size != features.shape[0]:
        raise ValueError(f"y 长度 {targets.size} != X 行数 {features.shape[0]}")
    if weights.size != features.shape[1]:
        raise ValueError(f"w 长度 {weights.size} != X 列数 {features.shape[1]}")

    residual = features @ weights + float(b) - targets
    grad_w = (2.0 / features.shape[0]) * (features.T @ residual)
    grad_b = float((2.0 / features.shape[0]) * residual.sum())
    return grad_w, grad_b


class RidgeRegression:
    """岭回归：L = ||Xw+b-y||^2 + lambda ||w||^2，bias 不惩罚。"""

    MAX_CONDITION = 1e11

    def __init__(self, lam: float, chunk_size: int = 20_000) -> None:
        if lam < 0:
            raise ValueError(f"lambda 不能为负：{lam}")
        if chunk_size < 1:
            raise ValueError(f"chunk_size 必须为正数：{chunk_size}")
        self.lam = float(lam)
        self.chunk_size = int(chunk_size)
        self.w: np.ndarray | None = None
        self.b: float | None = None
        self.n_features: int | None = None
        self.condition_number: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> RidgeRegression:
        """分块累积 A = Xa^T Xa 与 c = Xa^T y，再解正规方程。"""
        if X.ndim != 2:
            raise ValueError(f"X 必须是二维：ndim={X.ndim}")
        targets = np.asarray(y, dtype=np.float64).reshape(-1)
        n_rows, n_features = X.shape
        if targets.size != n_rows:
            raise ValueError(f"y 长度 {targets.size} != X 行数 {n_rows}")

        dimension = n_features + 1
        gram = np.zeros((dimension, dimension), dtype=np.float64)
        rhs = np.zeros(dimension, dtype=np.float64)

        for start in range(0, n_rows, self.chunk_size):
            stop = min(start + self.chunk_size, n_rows)
            block = np.asarray(X[start:stop], dtype=np.float64)
            augmented = np.empty((stop - start, dimension), dtype=np.float64)
            augmented[:, :n_features] = block
            augmented[:, n_features] = 1.0
            gram += augmented.T @ augmented
            rhs += augmented.T @ targets[start:stop]

        # 只惩罚权重，不惩罚 bias。
        gram[np.arange(n_features), np.arange(n_features)] += self.lam
        gram = (gram + gram.T) / 2.0
        with _blas_limit():
            self.condition_number = float(np.linalg.cond(gram))
            if not np.isfinite(self.condition_number) or self.condition_number > self.MAX_CONDITION:
                raise RuntimeError(
                    f"正规方程条件数过大：{self.condition_number:.3e}"
                    f"（阈值 {self.MAX_CONDITION:.0e}）；请增大 lambda"
                )
            theta = np.linalg.solve(gram, rhs)
        self.w = theta[:n_features].copy()
        self.b = float(theta[n_features])
        self.n_features = n_features
        LOGGER.info(
            "ridge 拟合完成：n=%s d=%s lambda=%g cond=%.3e",
            f"{n_rows:,}",
            n_features,
            self.lam,
            self.condition_number,
        )
        return self

    def predict(self, X: np.ndarray, feature_version: str | None = None) -> np.ndarray:
        """分块预测，返回 shape=(N,)，单位与训练目标一致。"""
        if self.w is None or self.b is None or self.n_features is None:
            raise RuntimeError("模型尚未 fit")
        validate_feature_version(getattr(self, "feature_version", "v1"), feature_version)
        if X.ndim != 2:
            raise ValueError(f"X 必须是二维：ndim={X.ndim}")
        if X.shape[1] != self.n_features:
            raise ValueError(f"特征维度 {X.shape[1]} != 模型维度 {self.n_features}")

        predictions = np.empty(X.shape[0], dtype=np.float64)
        with _blas_limit():
            for start in range(0, X.shape[0], self.chunk_size):
                stop = min(start + self.chunk_size, X.shape[0])
                block = np.asarray(X[start:stop], dtype=np.float64)
                predictions[start:stop] = block @ self.w + self.b
        return predictions

    def save(self, model_path: Path, meta_path: Path) -> None:
        """保存 .npz（w, b, lam）与 JSON meta；不使用 pickle。"""
        if self.w is None or self.b is None:
            raise RuntimeError("模型尚未 fit，不能保存")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(model_path, w=self.w, b=np.float64(self.b), lam=np.float64(self.lam))
        meta: dict[str, Any] = {
            "feature_version": getattr(self, "feature_version", "v1"),
            "model": "ridge",
            "lam": self.lam,
            "n_features": int(self.w.size),
            "b": self.b,
            "w_shape": list(self.w.shape),
            "condition_number": self.condition_number,
        }
        with meta_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    @classmethod
    def load(cls, model_path: Path, meta_path: Path, expected_feature_version: str | None = None) -> RidgeRegression:
        """从 .npz + meta.json 读取模型。"""
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        version = meta.get("feature_version", "v1")
        validate_feature_version(version, expected_feature_version)
        model = cls(lam=float(meta["lam"]))
        with np.load(model_path, allow_pickle=False) as data:
            weights = data["w"]
            bias = float(data["b"])
            stored_lam = float(data["lam"])
        if not np.isclose(stored_lam, model.lam):
            raise ValueError(f"meta 与 npz 的 lambda 不一致：{model.lam} vs {stored_lam}")
        if weights.ndim != 1 or weights.size != int(meta["n_features"]):
            raise ValueError(f"权重形状错误：{weights.shape}")
        model.w = weights.astype(np.float64, copy=False)
        model.b = bias
        model.n_features = int(weights.size)
        model.condition_number = meta.get("condition_number")
        model.feature_version = version
        return model
