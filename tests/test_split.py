"""按对局切分的单元测试（T01）。"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data import assign_split, split_payload


def _clean_frame(n_games: int = 100) -> pd.DataFrame:
    rows = []
    for index in range(n_games):
        game_id = f"g{index:04d}"
        for offset in range(1 + index % 3):
            rows.append(
                {
                    "fen": f"fen-{index}-{offset}",
                    "score": (index % 31) - 15,
                    "game_id": game_id,
                }
            )
    return pd.DataFrame(rows)


def test_assign_split_is_disjoint_and_complete() -> None:
    frame = _clean_frame()
    assignment = assign_split(frame, seed=42)
    all_games = set(frame["game_id"])

    train = set(assignment["train"])
    val = set(assignment["val"])
    test = set(assignment["test"])

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert train | val | test == all_games
    assert (len(train), len(val), len(test)) == (80, 10, 10)


def test_assign_split_is_deterministic() -> None:
    frame = _clean_frame()
    first = assign_split(frame, seed=42)
    second = assign_split(frame, seed=42)
    for name in ("train", "val", "test"):
        assert np.array_equal(first[name], second[name])


def test_assign_split_depends_on_seed() -> None:
    frame = _clean_frame()
    first = assign_split(frame, seed=42)
    second = assign_split(frame, seed=7)
    assert not np.array_equal(first["test"], second["test"])


def test_assign_split_is_row_order_independent() -> None:
    frame = _clean_frame()
    shuffled = frame.sample(frac=1.0, random_state=7).reset_index(drop=True)
    first = assign_split(frame, seed=42)
    second = assign_split(shuffled, seed=42)
    for name in ("train", "val", "test"):
        assert np.array_equal(first[name], second[name])


def test_split_payload_counts_match_dataframe() -> None:
    frame = _clean_frame()
    payload = split_payload(
        frame, seed=42, data_sha256="raw-hash", clean_sha256="clean-hash"
    )

    assert payload["n_games"] == 100
    assert payload["n_rows"] == len(frame)
    assert payload["data_sha256"] == "raw-hash"
    assert payload["clean_sha256"] == "clean-hash"

    sizes = frame.groupby("game_id").size()
    for name in ("train", "val", "test"):
        assert payload[name]["n_games"] == len(payload[name]["game_ids"])
        assert payload[name]["game_ids"] == sorted(payload[name]["game_ids"])
        expected_rows = int(sizes.reindex(payload[name]["game_ids"]).sum())
        assert payload[name]["n_rows"] == expected_rows

    assert (
        payload["train"]["n_rows"] + payload["val"]["n_rows"] + payload["test"]["n_rows"]
        == len(frame)
    )


def test_split_payload_is_json_stable() -> None:
    frame = _clean_frame()
    first = json.dumps(
        split_payload(frame, seed=42, data_sha256="a", clean_sha256="b"),
        ensure_ascii=False,
        indent=2,
    )
    second = json.dumps(
        split_payload(frame, seed=42, data_sha256="a", clean_sha256="b"),
        ensure_ascii=False,
        indent=2,
    )
    assert first == second
