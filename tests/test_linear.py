"""从零岭回归的单元测试（T03）。"""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pytest

from src.models.linear import RidgeRegression, linear_gradient

TESTS_DIR = Path(__file__).resolve().parent


def _loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    residual = X @ w + b - y
    return float(np.mean(residual**2))


def test_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 6))
    y = rng.normal(size=50)
    w = rng.normal(size=6)
    b = 0.3

    grad_w, grad_b = linear_gradient(X, y, w, b)
    epsilon = 1e-6
    for index in range(w.size):
        plus = w.copy()
        minus = w.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        numeric = (_loss(X, y, plus, b) - _loss(X, y, minus, b)) / (2 * epsilon)
        relative = abs(numeric - grad_w[index]) / max(1.0, abs(numeric) + abs(grad_w[index]))
        assert relative < 1e-5

    numeric_b = (_loss(X, y, w, b + epsilon) - _loss(X, y, w, b - epsilon)) / (2 * epsilon)
    relative_b = abs(numeric_b - grad_b) / max(1.0, abs(numeric_b) + abs(grad_b))
    assert relative_b < 1e-5


def test_closed_form_matches_normal_equation() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 5))
    y = rng.normal(size=80)
    lam = 0.7

    model = RidgeRegression(lam=lam).fit(X, y)
    augmented = np.column_stack([X, np.ones(len(X))])
    gram = augmented.T @ augmented
    gram[np.arange(5), np.arange(5)] += lam
    theta = np.linalg.solve(gram, augmented.T @ y)

    assert np.allclose(model.w, theta[:5], rtol=1e-10, atol=1e-10)
    assert np.isclose(model.b, theta[5], rtol=1e-10, atol=1e-10)


def test_chunked_fit_matches_single_chunk() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(123, 7))
    y = rng.normal(size=123)
    chunked = RidgeRegression(lam=1e-3, chunk_size=11).fit(X, y)
    single = RidgeRegression(lam=1e-3, chunk_size=10_000).fit(X, y)
    assert np.allclose(chunked.w, single.w, rtol=1e-12, atol=1e-12)
    assert np.isclose(chunked.b, single.b, rtol=1e-12, atol=1e-12)


def test_bias_is_not_penalized() -> None:
    X = np.zeros((10, 3))
    y = np.full(10, 2.5)
    model = RidgeRegression(lam=100.0).fit(X, y)
    assert np.allclose(model.w, 0.0)
    assert np.isclose(model.b, 2.5)


def test_positive_ridge_has_unique_solution_with_collinear_features() -> None:
    column = np.arange(8, dtype=np.float64)
    features = np.column_stack([column, column, np.ones(8)])
    targets = 2 * column + 3
    lam = 0.5
    augmented = np.column_stack([features, np.ones(8)])
    gram = augmented.T @ augmented + np.diag([lam, lam, lam, 0])
    assert np.linalg.eigvalsh(gram).min() > 0
    first = RidgeRegression(lam=lam).fit(features, targets)
    second = RidgeRegression(lam=lam).fit(features, targets)
    theta = np.append(first.w, first.b)
    np.testing.assert_allclose(gram @ theta, augmented.T @ targets, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(first.w, second.w)
    assert first.b == second.b


def test_256_samples_can_be_fit_below_10cp() -> None:
    rng = np.random.default_rng(3)
    X = rng.integers(0, 2, size=(256, 772), dtype=np.uint8)
    y = rng.normal(0.0, 3.0, size=256)
    model = RidgeRegression(lam=1e-4, chunk_size=64).fit(X, y)
    train_mae_cp = float(np.mean(np.abs(model.predict(X) - y)) * 100.0)
    assert train_mae_cp < 10.0


def test_save_and_load_round_trip() -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(50, 4))
    y = rng.normal(size=50)
    model = RidgeRegression(lam=1e-2).fit(X, y)

    token = uuid.uuid4().hex
    model_path = TESTS_DIR / f"_linear_{token}.npz"
    meta_path = TESTS_DIR / f"_linear_{token}.json"
    try:
        model.save(model_path, meta_path)
        loaded = RidgeRegression.load(model_path, meta_path)
        assert np.allclose(loaded.w, model.w)
        assert np.isclose(loaded.b, model.b)
        assert np.isclose(loaded.lam, model.lam)
        assert np.allclose(loaded.predict(X), model.predict(X))
    finally:
        model_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)


def test_predict_rejects_wrong_dimension() -> None:
    model = RidgeRegression(lam=1e-3).fit(np.zeros((5, 3)), np.zeros(5))
    with pytest.raises(ValueError, match="特征维度"):
        model.predict(np.zeros((2, 4)))
