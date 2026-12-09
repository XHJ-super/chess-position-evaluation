"""从零 BP 网络的单元测试（T04）。"""

from __future__ import annotations

import uuid
import shutil
from pathlib import Path

import numpy as np
import pytest

from src.models.mlp import MLP

TESTS_DIR = Path(__file__).resolve().parent


@pytest.fixture
def workspace_tmp():
    directory = (TESTS_DIR / f"_mlp_{uuid.uuid4().hex}").resolve()
    assert directory.parent == TESTS_DIR
    directory.mkdir()
    try:
        yield directory
    finally:
        assert directory.parent == TESTS_DIR
        shutil.rmtree(directory)


@pytest.mark.parametrize("activation", ["relu", "identity"])
def test_gradient_matches_finite_difference(activation) -> None:
    rng = np.random.default_rng(0)
    model = MLP(n_features=8, hidden=4, l2=0.01, seed=0, activation=activation)
    model.W1 = rng.normal(0.0, 0.4, size=model.W1.shape)
    model.b1 = rng.normal(0.0, 0.2, size=model.b1.shape)
    model.W2 = rng.normal(0.0, 0.4, size=model.W2.shape)
    model.b2 = np.float64(0.1)

    X = rng.normal(size=(50, 8))
    y = rng.normal(size=50)
    _, (_, z1, _) = model.forward(X, cache=True)
    # 避开 ReLU 折点。
    assert np.min(np.abs(z1)) > 1e-4

    grads = model.backward(X, y)
    epsilon = 1e-6

    def check(name: str, array: np.ndarray, analytic: np.ndarray) -> None:
        flat = array.reshape(-1)
        analytic_flat = np.asarray(analytic).reshape(-1)
        for index in range(flat.size):
            plus = array.copy()
            minus = array.copy()
            plus.reshape(-1)[index] += epsilon
            minus.reshape(-1)[index] -= epsilon
            setattr(model, name, plus)
            loss_plus = model.loss(X, y)
            setattr(model, name, minus)
            loss_minus = model.loss(X, y)
            setattr(model, name, array)
            numeric = (loss_plus - loss_minus) / (2 * epsilon)
            relative = abs(numeric - analytic_flat[index]) / max(
                1.0, abs(numeric) + abs(analytic_flat[index])
            )
            assert relative < 1e-5

    check("W1", model.W1, grads["W1"])
    check("b1", model.b1, grads["b1"])
    check("W2", model.W2, grads["W2"])

    b2 = float(model.b2)
    model.b2 = np.float64(b2 + epsilon)
    loss_plus = model.loss(X, y)
    model.b2 = np.float64(b2 - epsilon)
    loss_minus = model.loss(X, y)
    model.b2 = np.float64(b2)
    numeric = (loss_plus - loss_minus) / (2 * epsilon)
    relative = abs(numeric - float(grads["b2"][0])) / max(
        1.0, abs(numeric) + abs(float(grads["b2"][0]))
    )
    assert relative < 1e-5


def test_256_samples_overfit_below_10cp() -> None:
    rng = np.random.default_rng(1)
    X = rng.integers(0, 2, size=(256, 772), dtype=np.uint8)
    y = rng.normal(0.0, 3.0, size=256).astype(np.float32)
    model = MLP(
        n_features=772,
        hidden=256,
        learning_rate=0.01,
        l2=0.0,
        batch_size=256,
        max_epochs=1000,
        patience=1000,
        seed=0,
    )
    model.fit(X, y, X, y)
    train_mae_cp = float(np.mean(np.abs(model.predict(X) - y)) * 100.0)
    assert train_mae_cp < 10.0


def test_forward_and_predict_shapes() -> None:
    rng = np.random.default_rng(2)
    X = rng.integers(0, 2, size=(100, 772), dtype=np.uint8)
    model = MLP(n_features=772, hidden=8, l2=0.0, seed=0)
    assert model.forward(X[:7]).shape == (7,)
    assert model.predict(X).shape == (100,)


@pytest.mark.parametrize("activation", ["relu", "identity"])
def test_save_and_load_round_trip(activation) -> None:
    rng = np.random.default_rng(3)
    X = rng.integers(0, 2, size=(32, 16), dtype=np.uint8)
    y = rng.normal(size=32).astype(np.float32)
    model = MLP(n_features=16, hidden=8, l2=0.0, batch_size=8, max_epochs=1, seed=0, activation=activation)
    model.fit(X, y, X, y)

    token = uuid.uuid4().hex
    model_path = TESTS_DIR / f"_mlp_{token}.npz"
    meta_path = TESTS_DIR / f"_mlp_{token}.json"
    try:
        model.save(model_path, meta_path)
        loaded = MLP.load(model_path, meta_path)
        assert loaded.activation == activation
        assert np.allclose(loaded.W1, model.W1)
        assert np.allclose(loaded.W2, model.W2)
        assert np.isclose(float(loaded.b2), float(model.b2))
        assert np.allclose(loaded.predict(X), model.predict(X))
    finally:
        model_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)


def test_invalid_feature_shape_raises() -> None:
    model = MLP(n_features=772, hidden=8, seed=0)
    with pytest.raises(ValueError, match="X 形状错误"):
        model.forward(np.zeros((3, 10), dtype=np.uint8))


def test_identity_equals_merged_linear_and_same_initialization():
    relu = MLP(n_features=8, hidden=4, seed=2)
    identity = MLP(n_features=8, hidden=4, seed=2, activation="identity")
    for field in ("W1", "b1", "W2", "b2"):
        np.testing.assert_array_equal(getattr(relu, field), getattr(identity, field))
    x = np.random.default_rng(0).normal(size=(10, 8)).astype(np.float32)
    merged = (x @ (identity.W1 @ identity.W2) + identity.b1 @ identity.W2 + identity.b2).ravel()
    np.testing.assert_allclose(identity.predict(x), merged, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="激活"):
        MLP(activation="unknown")


@pytest.mark.parametrize("activation", ["relu", "identity"])
def test_early_stopping_restores_best_epoch(monkeypatch, activation):
    model = MLP(n_features=8, hidden=4, activation=activation,
                batch_size=8, max_epochs=6, patience=2, seed=1)
    snapshots = []

    def validation_prediction(x):
        snapshots.append(model.W1.copy())
        return np.full(len(x), len(snapshots), dtype=np.float32)

    monkeypatch.setattr(model, "predict", validation_prediction)
    x = np.ones((8, 8), dtype=np.float32)
    y = np.zeros(8, dtype=np.float32)
    model.fit(x, y, x, y)
    assert model.epochs_trained == 3
    assert model.best_epoch == 1
    np.testing.assert_array_equal(model.W1, snapshots[0])


def test_legacy_relu_model_without_activation(workspace_tmp):
    import json

    tmp_path = workspace_tmp

    model = MLP(n_features=8, hidden=4)
    # 历史模型来自已训练状态。
    model.best_val_mae = 1.0
    path, meta = tmp_path / "model.npz", tmp_path / "model.json"
    model.save(path, meta)
    data = json.loads(meta.read_text(encoding="utf-8"))
    data.pop("activation")
    meta.write_text(json.dumps(data), encoding="utf-8")
    loaded = MLP.load(path, meta)
    assert loaded.activation == "relu"
    x = np.ones((3, 8), dtype=np.float32)
    np.testing.assert_array_equal(model.predict(x), loaded.predict(x))


def test_validation_only_normal_entrypoint(workspace_tmp, monkeypatch):
    import json

    import pandas as pd
    import yaml

    from src import train

    tmp_path = workspace_tmp

    rng = np.random.default_rng(7)
    for name in ("train", "val"):
        x = rng.integers(0, 2, size=(16, 8), dtype=np.uint8)
        y = rng.normal(size=16).astype(np.float32)
        np.save(tmp_path / f"{name}_X.npy", x)
        np.save(tmp_path / f"{name}_y.npy", y)
        pd.DataFrame({"game_id": [str(i) for i in range(16)], "fen": [f"f{i}" for i in range(16)],
                      "target_pawn": y}).to_parquet(tmp_path / f"{name}_meta.parquet")
    (tmp_path / "meta.json").write_text(json.dumps({"feature_version": "v1", "splits": {
        s: {"shape": [16, 8]} for s in ("train", "val")}}), encoding="utf-8")
    config = {"model": "mlp", "validation_only": True, "features_dir": str(tmp_path),
              "output_dir": str(tmp_path / "out"), "hidden": 4, "activation": "identity",
              "learning_rate": 0.01, "max_epochs": 2, "batch_size": 8}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    original = train._load_split
    reads = []

    def guarded(features_dir, name):
        assert name in {"train", "val"}
        reads.append(name)
        return original(features_dir, name)

    monkeypatch.setattr(train, "_load_split", guarded)
    result = train.run_training(path)
    assert reads == ["train", "val"]
    assert result["hidden"] == 4 and result["activation"] == "identity"
    assert result["parameter_count"] == 41
    assert set(result["splits"]) == {"train", "val"}
    assert (tmp_path / "out/val_predictions.parquet").exists()
    assert not list((tmp_path / "out").glob("*test*"))
