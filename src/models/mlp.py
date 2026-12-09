"""从零实现的单隐层 BP 网络：772 -> hidden(ReLU) -> 1。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.features import validate_feature_version

LOGGER = logging.getLogger(__name__)


class MLP:
    """单隐层全连接网络，MSE + L2，mini-batch SGD。"""

    def __init__(
        self,
        n_features: int = 772,
        hidden: int = 256,
        learning_rate: float = 0.03,
        l2: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 30,
        patience: int = 3,
        seed: int = 0,
        activation: str = "relu",
    ) -> None:
        if n_features < 1 or hidden < 1 or batch_size < 1:
            raise ValueError("n_features / hidden / batch_size 必须为正数")
        if max_epochs < 1 or patience < 1:
            raise ValueError("max_epochs / patience 必须为正数")
        if activation not in {"relu", "identity"}:
            raise ValueError(f"未知激活函数 {activation!r}")

        self.n_features = int(n_features)
        self.hidden = int(hidden)
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.seed = int(seed)
        self.activation = activation

        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((self.n_features, self.hidden)) * np.sqrt(
            2.0 / self.n_features
        )).astype(np.float32)
        self.b1 = np.zeros(self.hidden, dtype=np.float32)
        self.W2 = (rng.standard_normal((self.hidden, 1)) * np.sqrt(
            2.0 / self.hidden
        )).astype(np.float32)
        self.b2 = np.float32(0.0)

        self.history: list[dict[str, float]] = []
        self.best_epoch = 0
        self.best_val_mae = float("inf")
        self.epochs_trained = 0

    def forward(self, X: np.ndarray, cache: bool = False) -> Any:
        """前向；返回 (N,) 预测，或 (预测, (X, Z1, A1))。"""
        features = np.asarray(X)
        if features.ndim != 2 or features.shape[1] != self.n_features:
            raise ValueError(f"X 形状错误：{features.shape}，期望 (N, {self.n_features})")
        z1 = features @ self.W1 + self.b1
        a1 = np.maximum(z1, 0) if self.activation == "relu" else z1
        output = (a1 @ self.W2 + self.b2).reshape(-1)
        if cache:
            return output, (features, z1, a1)
        return output

    def _l2_penalty(self) -> float:
        return float(0.5 * self.l2 * (np.sum(self.W1.astype(np.float64) ** 2) + np.sum(
            self.W2.astype(np.float64) ** 2
        )))

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """MSE + L2（bias 不惩罚）。"""
        targets = np.asarray(y, dtype=np.float64).reshape(-1)
        predictions = self.forward(X).astype(np.float64)
        if targets.size != predictions.size:
            raise ValueError(f"y 长度 {targets.size} != 预测长度 {predictions.size}")
        return float(np.mean((predictions - targets) ** 2) + self._l2_penalty())

    def _backward_cached(
        self,
        features: np.ndarray,
        z1: np.ndarray,
        a1: np.ndarray,
        predictions: np.ndarray,
        y: np.ndarray,
    ) -> dict[str, Any]:
        targets = np.asarray(y).reshape(-1, 1)
        batch = features.shape[0]
        delta2 = (2.0 / batch) * (predictions.reshape(-1, 1) - targets)

        grad_W2 = a1.T @ delta2 + self.l2 * self.W2
        grad_b2 = delta2.sum(axis=0)
        delta1 = delta2 @ self.W2.T
        if self.activation == "relu":
            delta1 *= z1 > 0
        grad_W1 = features.T @ delta1 + self.l2 * self.W1
        grad_b1 = delta1.sum(axis=0)
        return {
            "W1": grad_W1,
            "b1": grad_b1,
            "W2": grad_W2,
            "b2": grad_b2,
        }

    def backward(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        """返回当前参数下 MSE+L2 对 W1/b1/W2/b2 的解析梯度。"""
        predictions, (features, z1, a1) = self.forward(X, cache=True)
        return self._backward_cached(features, z1, a1, predictions, y)

    def predict(self, X: np.ndarray, chunk_size: int = 8192, feature_version: str | None = None) -> np.ndarray:
        """分块预测，返回 (N,)。"""
        validate_feature_version(getattr(self, "feature_version", "v1"), feature_version)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"X 形状错误：{X.shape}")
        output = np.empty(X.shape[0], dtype=np.float32)
        for start in range(0, X.shape[0], chunk_size):
            stop = min(start + chunk_size, X.shape[0])
            output[start:stop] = self.forward(X[start:stop]).astype(np.float32)
        return output

    def _validation_mae(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        predictions = self.predict(X_val).astype(np.float64)
        targets = np.asarray(y_val, dtype=np.float64).reshape(-1)
        return float(np.mean(np.abs(predictions - targets)) * 100.0)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, Any]:
        """mini-batch SGD + 早停；返回训练历史。"""
        targets = np.asarray(y_train, dtype=np.float32).reshape(-1)
        n_rows = targets.size
        if X_train.shape[0] != n_rows:
            raise ValueError(f"训练集 X/y 行数不一致：{X_train.shape[0]} vs {n_rows}")

        best: dict[str, Any] = {}
        bad_epochs = 0
        self.history = []
        self.best_val_mae = float("inf")
        self.best_epoch = 0
        rng = np.random.default_rng(self.seed)

        for epoch in range(1, self.max_epochs + 1):
            permutation = rng.permutation(n_rows)
            abs_sum = 0.0
            squared_sum = 0.0
            for start in range(0, n_rows, self.batch_size):
                indices = permutation[start : start + self.batch_size]
                batch_x = np.asarray(X_train[indices], dtype=np.float32)
                batch_y = targets[indices]
                predictions, (features, z1, a1) = self.forward(batch_x, cache=True)
                abs_sum += float(np.abs(predictions - batch_y).sum())
                squared_sum += float(((predictions - batch_y) ** 2).sum())
                grads = self._backward_cached(features, z1, a1, predictions, batch_y)

                self.W1 = self.W1 - self.learning_rate * grads["W1"]
                self.b1 = self.b1 - self.learning_rate * grads["b1"]
                self.W2 = self.W2 - self.learning_rate * grads["W2"]
                self.b2 = np.float32(self.b2 - self.learning_rate * float(grads["b2"][0]))

            train_mae = abs_sum / n_rows * 100.0
            train_mse = squared_sum / n_rows
            val_predictions = self.predict(X_val).astype(np.float64)
            val_targets = np.asarray(y_val, dtype=np.float64).reshape(-1)
            val_mae = float(np.mean(np.abs(val_predictions - val_targets)) * 100.0)
            val_mse = float(np.mean((val_predictions - val_targets) ** 2))
            if not np.isfinite(train_mae) or not np.isfinite(val_mae):
                raise RuntimeError(f"训练发散：epoch={epoch}, train_mae={train_mae}, val_mae={val_mae}")

            self.history.append(
                {
                    "epoch": epoch,
                    "train_mae_cp": train_mae,
                    "val_mae_cp": val_mae,
                    "train_mse": train_mse,
                    "val_mse": val_mse,
                }
            )
            self.epochs_trained = epoch
            LOGGER.info(
                "epoch %d/%d train_MAE=%.2f val_MAE=%.2f cp",
                epoch,
                self.max_epochs,
                train_mae,
                val_mae,
            )

            if val_mae < self.best_val_mae - 1e-6:
                self.best_val_mae = val_mae
                self.best_epoch = epoch
                bad_epochs = 0
                best = {
                    "W1": self.W1.copy(),
                    "b1": self.b1.copy(),
                    "W2": self.W2.copy(),
                    "b2": np.float32(self.b2),
                }
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    LOGGER.info("早停：epoch=%d，best_epoch=%d", epoch, self.best_epoch)
                    break

        if best:
            self.W1 = best["W1"]
            self.b1 = best["b1"]
            self.W2 = best["W2"]
            self.b2 = best["b2"]
        return {
            "history": self.history,
            "epochs_trained": self.epochs_trained,
            "best_epoch": self.best_epoch,
            "best_val_mae_cp": self.best_val_mae,
        }

    def save(self, model_path: Path, meta_path: Path) -> None:
        """保存 npz（W1/b1/W2/b2）与 JSON meta。"""
        model_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            model_path,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=np.float64(self.b2),
        )
        meta: dict[str, Any] = {
            "feature_version": getattr(self, "feature_version", "v1"),
            "model": "mlp",
            "activation": self.activation,
            "architecture": [self.n_features, self.hidden, 1],
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "seed": self.seed,
            "epochs_trained": self.epochs_trained,
            "best_epoch": self.best_epoch,
            "best_val_mae_cp": self.best_val_mae,
            "history": self.history,
        }
        with meta_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    @classmethod
    def load(cls, model_path: Path, meta_path: Path, expected_feature_version: str | None = None) -> MLP:
        """从 npz + meta.json 恢复模型。"""
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        version = meta.get("feature_version", "v1")
        validate_feature_version(version, expected_feature_version)
        architecture = meta["architecture"]
        model = cls(
            n_features=int(architecture[0]),
            hidden=int(architecture[1]),
            learning_rate=float(meta["learning_rate"]),
            l2=float(meta["l2"]),
            batch_size=int(meta["batch_size"]),
            max_epochs=int(meta["max_epochs"]),
            patience=int(meta["patience"]),
            seed=int(meta["seed"]),
            activation=meta.get("activation", "relu"),
        )
        with np.load(model_path, allow_pickle=False) as data:
            model.W1 = data["W1"].astype(np.float32, copy=True)
            model.b1 = data["b1"].astype(np.float32, copy=True)
            model.W2 = data["W2"].astype(np.float32, copy=True)
            model.b2 = np.float32(float(data["b2"]))
        model.history = list(meta.get("history", []))
        model.epochs_trained = int(meta.get("epochs_trained", 0))
        model.best_epoch = int(meta.get("best_epoch", 0))
        model.best_val_mae = float(meta.get("best_val_mae_cp", float("inf")))
        model.feature_version = version
        return model
