"""朝向规范化、版本边界与训练入口回归测试。"""

import json

import chess
import numpy as np
import pandas as pd
import pytest
import yaml

from src.features import fen_to_features, write_features
from src.models.linear import RidgeRegression
from src.models.mlp import MLP
from src.train import run_training
from test_mlp import workspace_tmp  # noqa: F401


@pytest.mark.parametrize("turn", ["w", "b"])
@pytest.mark.parametrize("rights", ["KQkq", "Kq", "Qk", "-"])
def test_v2_orientation_and_mirror(turn, rights):
    board = chess.Board(f"r3k2r/8/8/8/8/8/8/R3K2R {turn} {rights} - 0 1")
    first = fen_to_features(board.fen())
    normalized = fen_to_features(board.fen(), "v2_stm_vertical")
    expected = first.copy()
    if turn == "b":
        expected[:768] = first[:768].reshape(12, 8, 8)[:, ::-1, :].reshape(-1)
    np.testing.assert_array_equal(normalized, expected)
    np.testing.assert_array_equal(normalized, fen_to_features(board.mirror().fen(), "v2_stm_vertical"))


def test_v2_legal_en_passant():
    board = chess.Board()
    for move in ["e2e4", "a7a6", "e4e5", "d7d5"]:
        board.push_uci(move)
    assert board.has_legal_en_passant()
    np.testing.assert_array_equal(fen_to_features(board.fen(), "v2_stm_vertical"),
                                  fen_to_features(board.mirror().fen(), "v2_stm_vertical"))


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_versioned_build_train_load(workspace_tmp, monkeypatch, kind):  # noqa: F811
    root = workspace_tmp
    board = chess.Board()
    fens = []
    for move in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]:
        board.push_uci(move)
        fens.append(board.fen())
    frame = pd.DataFrame({"fen": fens, "target_pawn": np.arange(6, dtype=np.float32) / 10,
                          "game_id": ["a", "a", "b", "b", "c", "c"]})
    frame.to_parquet(root / "data.parquet")
    split = {s: {"game_ids": [g]} for s, g in zip(("train", "val", "test"), ("a", "b", "c"))}
    (root / "split.json").write_text(json.dumps(split), encoding="utf-8")
    features = root / "features"
    meta = write_features(root / "data.parquet", root / "split.json", features, version="v2_stm_vertical")
    assert meta["complete"] and meta["verification"]["n_checked"] == 6
    with pytest.raises(ValueError, match="版本不匹配"):
        write_features(root / "data.parquet", root / "split.json", features, version="v1")
    config = {"model": kind, "validation_only": True, "features_dir": str(features),
              "feature_version": "v2_stm_vertical", "output_dir": str(root / "out"),
              "hidden": 4, "learning_rate": 0.01, "regularization": 0.1, "max_epochs": 2}
    (root / "run.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    from src import train
    original = train._load_split

    def guarded(path, name):
        assert name in {"train", "val"}
        return original(path, name)

    monkeypatch.setattr(train, "_load_split", guarded)
    result = run_training(root / "run.yaml")
    assert set(result["splits"]) == {"train", "val"}
    cls = RidgeRegression if kind == "linear" else MLP
    model_path, meta_path = root / "out/model.npz", root / "out/model.meta.json"
    model = cls.load(model_path, meta_path, expected_feature_version="v2_stm_vertical")
    x = np.load(features / "val_X.npy")
    model.predict(x, feature_version="v2_stm_vertical")
    with pytest.raises(ValueError, match="版本不匹配"):
        cls.load(model_path, meta_path, expected_feature_version="v1")
    with pytest.raises(ValueError, match="版本不匹配"):
        model.predict(x, feature_version="v1")
    saved = json.loads(meta_path.read_text(encoding="utf-8"))
    saved.pop("feature_version")
    meta_path.write_text(json.dumps(saved), encoding="utf-8")
    assert cls.load(model_path, meta_path).feature_version == "v1"
    saved["feature_version"] = "unknown"
    meta_path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="未知特征"):
        cls.load(model_path, meta_path)
    feature_meta = json.loads((features / "meta.json").read_text(encoding="utf-8"))
    feature_meta["complete"] = False
    (features / "meta.json").write_text(json.dumps(feature_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="尚未完成"):
        run_training(root / "run.yaml")
    feature_meta["complete"] = True
    (features / "meta.json").write_text(json.dumps(feature_meta), encoding="utf-8")
    config["feature_version"] = "v1"
    (root / "run.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="版本不匹配"):
        run_training(root / "run.yaml")
