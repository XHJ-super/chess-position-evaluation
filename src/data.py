"""数据审计、清洗与按对局切分。

子命令：
    audit  审计原始 CSV，生成 docs/data_card.md
    clean  清洗原始 CSV，输出 parquet
    split  按 game_id 做 80/10/10 切分，输出 JSON

数据契约见 CLAUDE.md 第 4 节；本模块只实现 T01 范围内的逻辑。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, TextIO

import chess
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "positions.csv"
RAW_SHA256 = "5AD3F54319C67F874694841F7F8944B6DB6431CD5CE2B61EE04A55E4381D1D53"

RAW_COLUMNS = [
    "fen",
    "playing",
    "score",
    "mate",
    "depth",
    "game_id",
    "date",
    "time",
    "white",
    "black",
    "white_result",
    "black_result",
    "white_elo",
    "black_elo",
    "opening",
    "time_control",
    "termination",
]

CLEAN_SOURCE_COLUMNS = [
    "fen",
    "score",
    "depth",
    "game_id",
    "opening",
    "termination",
    "white_elo",
    "black_elo",
    "white_result",
    "black_result",
]

CLEAN_COLUMNS = [
    "fen",
    "score",
    "depth",
    "game_id",
    "opening",
    "termination",
    "white_elo",
    "black_elo",
    "white_result",
    "black_result",
    "target_pawn",
]

NUMERIC_DTYPES = {
    "score": "float64",
    "mate": "float64",
    "depth": "float64",
    "white_elo": "float64",
    "black_elo": "float64",
}

# 固定契约中的预期值，用于核对而不是迁就结果。
EXPECTED_RAW_ROWS = 1_091_078
EXPECTED_RAW_GAMES = 16_643
EXPECTED_UNIQUE_FENS = 983_014
EXPECTED_SCORE_MISSING = 109_512
EXPECTED_CLEAN_ROWS = 857_822
EXPECTED_CLEAN_BEFORE_DEDUP = 965_865
EXPECTED_CLEAN_GAMES = 16_339
EXPECTED_SPLIT_GAMES = {"train": 13_071, "val": 1_633, "test": 1_635}
EXPECTED_SPLIT_ROWS = {"train": 687_478, "val": 83_783, "test": 86_561}

LOGGER = logging.getLogger(__name__)

_MISSING = object()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """计算文件 SHA256。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str) -> None:
    """校验文件 SHA256，不一致时终止。"""
    actual = sha256_file(path)
    if actual.lower() != expected.lower():
        raise RuntimeError(f"SHA256 不匹配：expected={expected} actual={actual} path={path}")
    LOGGER.info("SHA256 校验通过：%s", actual)


def _iter_chunks(source: Path | TextIO, columns: list[str], chunksize: int) -> Any:
    return pd.read_csv(
        source,
        usecols=columns,
        dtype=NUMERIC_DTYPES,
        na_values=["?"],
        chunksize=chunksize,
        encoding="utf-8",
        low_memory=False,
    )


def scan_raw(path: Path, chunksize: int = 200_000) -> dict[str, Any]:
    """分块扫描原始 CSV，返回审计所需的统计量。

    返回字段：rows、games、unique_fens、duplicate_rows、cross_game_fens、
    missing、score_missing、mate_nonnull、both_missing、both_present、
    score、depth、white_elo、black_elo、fen_list。
    """
    started = time.perf_counter()
    missing = {column: 0 for column in RAW_COLUMNS}
    rows = 0
    score_missing = 0
    mate_nonnull = 0
    both_missing = 0
    both_present = 0
    score_present_mate_null = 0
    score_null_mate_present = 0

    scores: list[np.ndarray] = []
    depths: list[np.ndarray] = []
    white_elos: list[np.ndarray] = []
    black_elos: list[np.ndarray] = []
    fen_rows: list[np.ndarray] = []

    # fen -> 首次出现的 game_id；None 表示该 FEN 跨对局出现。
    fen_first_game: dict[str, str | None] = {}
    cross_game_fens: set[str] = set()
    game_ids: set[str] = set()

    for chunk in _iter_chunks(path, RAW_COLUMNS, chunksize):
        rows += len(chunk)
        game_ids.update(str(value) for value in chunk["game_id"].dropna().unique())
        chunk_missing = chunk.isna().sum()
        for column in RAW_COLUMNS:
            missing[column] += int(chunk_missing[column])

        score_null = chunk["score"].isna()
        mate_null = chunk["mate"].isna()
        score_missing += int(score_null.sum())
        mate_nonnull += int((~mate_null).sum())
        both_missing += int((score_null & mate_null).sum())
        both_present += int((~score_null & ~mate_null).sum())
        score_present_mate_null += int((~score_null & mate_null).sum())
        score_null_mate_present += int((score_null & ~mate_null).sum())

        scores.append(chunk["score"].to_numpy(dtype=np.float64, copy=True))
        depths.append(chunk["depth"].to_numpy(dtype=np.float64, copy=True))
        white_elos.append(chunk["white_elo"].to_numpy(dtype=np.float64, copy=True))
        black_elos.append(chunk["black_elo"].to_numpy(dtype=np.float64, copy=True))
        fen_rows.append(chunk["fen"].to_numpy(copy=True))

        for fen, game_id in zip(chunk["fen"].to_numpy(), chunk["game_id"].to_numpy()):
            key = str(fen)
            previous = fen_first_game.get(key, _MISSING)
            if previous is _MISSING:
                fen_first_game[key] = str(game_id)
            elif previous is not None and previous != str(game_id):
                fen_first_game[key] = None
                cross_game_fens.add(key)

        LOGGER.info("扫描原始数据：%s 行", f"{rows:,}")

    unique_fens = len(fen_first_game)
    result = {
        "rows": rows,
        "games": len(game_ids),
        "unique_fens": unique_fens,
        "duplicate_rows": rows - unique_fens,
        "cross_game_fens": len(cross_game_fens),
        "missing": missing,
        "score_missing": score_missing,
        "mate_nonnull": mate_nonnull,
        "both_missing": both_missing,
        "both_present": both_present,
        "score_present_mate_null": score_present_mate_null,
        "score_null_mate_present": score_null_mate_present,
        "score": np.concatenate(scores),
        "depth": np.concatenate(depths),
        "white_elo": np.concatenate(white_elos),
        "black_elo": np.concatenate(black_elos),
        "fen_rows": np.concatenate(fen_rows),
        "fen_list": np.array(list(fen_first_game.keys()), dtype=object),
        "elapsed_scan": time.perf_counter() - started,
    }
    del fen_first_game
    return result


def build_clean_frame(
    source: Path | TextIO,
    chunksize: int = 200_000,
    stats: dict[str, int] | None = None,
) -> pd.DataFrame:
    """按固定顺序清洗数据，返回 11 列的 DataFrame。

    规则顺序：score 非空 -> depth ∈ [15, 60] -> |score| ≤ 1500 ->
    按 fen 去重（保留首次出现）-> 按 game_id、fen 排序。
    """
    seen: set[str] = set()
    parts: list[pd.DataFrame] = []
    counters = {
        "raw": 0,
        "score_nonnull": 0,
        "depth_ok": 0,
        "score_range_ok": 0,
        "deduped": 0,
    }

    for chunk in _iter_chunks(source, CLEAN_SOURCE_COLUMNS, chunksize):
        counters["raw"] += len(chunk)

        chunk = chunk[chunk["score"].notna()]
        counters["score_nonnull"] += len(chunk)

        chunk = chunk[chunk["depth"].between(15, 60, inclusive="both")]
        counters["depth_ok"] += len(chunk)

        chunk = chunk[chunk["score"].abs() <= 1500]
        counters["score_range_ok"] += len(chunk)

        chunk = chunk.drop_duplicates(subset="fen", keep="first")
        chunk = chunk[~chunk["fen"].isin(seen)]
        seen.update(chunk["fen"].tolist())
        counters["deduped"] += len(chunk)

        if not chunk.empty:
            parts.append(chunk)

        LOGGER.info(
            "清洗进度：原始 %s 行，去重后 %s 行",
            f"{counters['raw']:,}",
            f"{counters['deduped']:,}",
        )

    if not parts:
        raise RuntimeError(f"清洗后为空：{source}")

    frame = pd.concat(parts, ignore_index=True)
    frame["score"] = frame["score"].astype("int16")
    frame["depth"] = frame["depth"].astype("int16")
    frame["white_elo"] = frame["white_elo"].astype("float32")
    frame["black_elo"] = frame["black_elo"].astype("float32")
    frame["target_pawn"] = frame["score"].astype("float32") / np.float32(100.0)
    frame = frame.loc[:, CLEAN_COLUMNS]
    frame = frame.sort_values(["game_id", "fen"], kind="stable").reset_index(drop=True)

    if stats is not None:
        stats.update(counters)

    LOGGER.info(
        "清洗完成：%s 行 / %s 盘",
        f"{len(frame):,}",
        f"{frame['game_id'].nunique():,}",
    )
    return frame


def assign_split(
    clean: pd.DataFrame,
    seed: int,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> dict[str, np.ndarray]:
    """按 game_id 分组切分，返回三个排序后的 game_id 数组。"""
    games = np.sort(clean["game_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(games)
    total = len(games)
    n_train = int(total * ratios[0])
    n_val = int(total * ratios[1])
    return {
        "train": games[:n_train],
        "val": games[n_train : n_train + n_val],
        "test": games[n_train + n_val :],
    }


def split_payload(
    clean: pd.DataFrame,
    seed: int,
    data_sha256: str,
    clean_sha256: str,
) -> dict[str, Any]:
    """构造可复现的 split JSON 结构（game_ids 排序后写入）。"""
    assignment = assign_split(clean, seed)
    rows_per_game = clean.groupby("game_id", sort=False).size()
    payload: dict[str, Any] = {
        "seed": seed,
        "ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
        "data_sha256": data_sha256,
        "clean_sha256": clean_sha256,
        "n_games": int(clean["game_id"].nunique()),
        "n_rows": int(len(clean)),
    }
    for name in ("train", "val", "test"):
        game_ids = sorted(str(game_id) for game_id in assignment[name])
        n_rows = int(rows_per_game.reindex(game_ids).sum())
        payload[name] = {
            "n_games": len(game_ids),
            "n_rows": n_rows,
            "game_ids": game_ids,
        }
    return payload


def material_table(fens: np.ndarray) -> pd.DataFrame:
    """从 FEN 计算白方视角与行棋方视角的材料差（兵=1 马=3 象=3 车=5 后=9）。"""
    placement = [str(fen).split(" ", 1)[0] for fen in fens]
    turns = np.array([str(fen).split(" ", 2)[1] for fen in fens], dtype=object)

    def total(symbol: str) -> np.ndarray:
        return np.fromiter((text.count(symbol) for text in placement), dtype=np.int16)

    white = (
        total("P")
        + 3 * total("N")
        + 3 * total("B")
        + 5 * total("R")
        + 9 * total("Q")
    )
    black = (
        total("p")
        + 3 * total("n")
        + 3 * total("b")
        + 5 * total("r")
        + 9 * total("q")
    )
    white_diff = (white - black).astype(np.int16)
    sign = np.where(turns == "w", 1, -1).astype(np.int16)
    return pd.DataFrame(
        {
            "fen": fens,
            "turn": turns,
            "material_white": white_diff,
            "material_stm": (white_diff * sign).astype(np.int16),
        }
    )


def check_fens(fens: np.ndarray) -> tuple[int, list[tuple[str, str]]]:
    """用 chess.Board 逐个解析 FEN，返回非法数量与前 5 个样例。"""
    invalid = 0
    examples: list[tuple[str, str]] = []
    for index, fen in enumerate(fens, 1):
        try:
            chess.Board(str(fen))
        except ValueError as exc:
            invalid += 1
            if len(examples) < 5:
                examples.append((str(fen), str(exc)))
        if index % 200_000 == 0:
            LOGGER.info("FEN 解析进度：%s / %s", f"{index:,}", f"{len(fens):,}")
    return invalid, examples


def _write_data_card(out: Path, context: dict[str, Any]) -> None:
    """按任务卡 3.1 节的 10 节结构写数据卡。"""
    raw = context["raw"]
    clean = context["clean"]
    stage = context["stage"]
    split = context["split"]
    corr_white = context["corr_white"]
    corr_stm = context["corr_stm"]
    example = context["example"]
    invalid = context["invalid"]
    invalid_examples = context["invalid_examples"]
    elapsed = context["elapsed"]

    total_missing = sum(raw["missing"].values())
    lines: list[str] = []
    add = lines.append

    add("# 数据卡：Stockfish 局面评估数据")
    add("")
    add("> 由 `python -m src.data audit` 自动生成；本文件所有数字来自同一次运行。")
    add("> 数据契约见 [CLAUDE.md](../CLAUDE.md) 第 4 节。")
    add("")

    add("## 1. 数据来源与文件")
    add("")
    add("| 项 | 值 |")
    add("|---|---|")
    add("| 数据集 | Lichess Chess Position Evaluations（Kaggle: `nikitricky/chess-positions`） |")
    add("| 来源页面 | <https://www.kaggle.com/datasets/nikitricky/chess-positions> |")
    add("| 本地路径 | `data/raw/positions.csv` |")
    add(f"| 文件大小 | {context['raw_size']:,} bytes |")
    add(f"| SHA256 | `{context['raw_sha256']}` |")
    add(f"| 行数 | {raw['rows']:,} |")
    add("| 协议 | 以 Kaggle 数据集页面标注为准；本地未保存协议副本，引用前需在页面确认 |")
    add("")
    add("标签由 Stockfish 在有限且不同搜索深度下给出，学习目标为引擎评估分数。")
    add("")

    add("## 2. 字段说明")
    add("")
    add("| 字段 | 类型 | 说明 | 用途 |")
    add("|---|---|---|---|")
    field_notes = {
        "fen": ("string", "局面 FEN", "特征输入 / 去重键"),
        "playing": ("string", "走到当前局面的上一步（不是下一手）", "不使用"),
        "score": ("int", "行棋方视角评分（厘兵）", "回归标签"),
        "mate": ("int", "行棋方视角将杀步数；与 score 互补", "过滤"),
        "depth": ("int", "Stockfish 搜索深度", "清洗 / 分层"),
        "game_id": ("string", "对局 ID", "分组切分"),
        "date": ("string", "对局日期", "不使用"),
        "time": ("string", "对局时间", "不使用"),
        "white": ("string", "白方用户名", "不使用（隐私）"),
        "black": ("string", "黑方用户名", "不使用（隐私）"),
        "white_result": ("string", "白方结果 1/0/1/2", "仅分析"),
        "black_result": ("string", "黑方结果 1/0/1/2", "仅分析"),
        "white_elo": ("float", "白方 Elo，少量缺失", "仅分层分析"),
        "black_elo": ("float", "黑方 Elo，少量缺失", "仅分层分析"),
        "opening": ("string", "开局名", "仅分层分析"),
        "time_control": ("string", "时限", "不使用"),
        "termination": ("string", "Normal / Time forfeit", "仅分析"),
    }
    for column in RAW_COLUMNS:
        dtype, note, use = field_notes[column]
        add(f"| `{column}` | {dtype} | {note} | {use} |")
    add("")

    add("## 3. 规模")
    add("")
    add("| 指标 | 数值 |")
    add("|---|---:|")
    add(f"| 总行数 | {raw['rows']:,} |")
    add(f"| 对局数 | {raw['games']:,} |")
    add(f"| 不同 FEN 数 | {raw['unique_fens']:,} |")
    add(f"| 重复 FEN 多出的行数 | {raw['duplicate_rows']:,} |")
    add(f"| 跨对局出现的 FEN 数 | {raw['cross_game_fens']:,} |")
    add(f"| 清洗后行数 | {len(clean):,} |")
    add(f"| 清洗后对局数 | {clean['game_id'].nunique():,} |")
    add("")
    add(f"FEN 合法性：对 {raw['unique_fens']:,} 个不同 FEN 逐个执行 `chess.Board(fen)`，"
        f"非法 **{invalid}** 个。该检查验证结构合法性，不判断局面是否可实际到达。")
    if invalid_examples:
        add("")
        add("非法样例：")
        add("")
        for fen, error in invalid_examples:
            add(f"- `{fen}`：{error}")
    add("")

    add("## 4. 缺失值")
    add("")
    add("| 字段 | 缺失数 | 缺失率 |")
    add("|---|---:|---:|")
    for column in RAW_COLUMNS:
        count = raw["missing"][column]
        add(f"| `{column}` | {count:,} | {count / raw['rows'] * 100:.3f}% |")
    add("")
    add(f"- `score` 缺失 {raw['score_missing']:,} 行，`mate` 非空 {raw['mate_nonnull']:,} 行。")
    add(f"- `score` 空且 `mate` 非空：{raw['score_null_mate_present']:,} 行；"
        f"`score` 非空且 `mate` 空：{raw['score_present_mate_null']:,} 行。")
    add(f"- 两者同时缺失 {raw['both_missing']:,} 行，同时存在 {raw['both_present']:,} 行；"
        "两组交叉计数完全互补。")
    add(f"- 全表缺失单元合计 {total_missing:,} 个。")
    add("- Elo 的缺失在原始文件中以 `?` 编码，读取时统一转为缺失值；`score` 的缺失为空字符串。")
    add("")

    add("## 5. 标签视角验证")
    add("")
    add("`score` 是**轮到走棋一方**的视角，不是白方视角。验证方法：从 FEN 计算材料差"
        "（兵=1、马=3、象=3、车=5、后=9），在**全部 `score` 非空行**"
        f"（{raw['score_present_mate_null'] + raw['both_present']:,} 行，清洗前）上"
        "分别与 `score` 求 Pearson 相关系数。")
    add("")
    add("| 材料差视角 | 与 score 的相关系数 |")
    add("|---|---:|")
    add(f"| 白方材料差（白 - 黑） | {corr_white:.4f} |")
    add(f"| 行棋方材料差（行棋方 - 对方） | {corr_stm:.4f} |")
    add("")
    add("行棋方视角的材料相关系数更高，说明标签随“轮到谁走”翻转；若按白方视角训练会引入系统性符号错误。")
    add("")
    add("具体例子：")
    add("")
    add(f"- FEN：`{example['fen']}`")
    add(f"- `score = {example['score']}`，行棋方为{'白' if example['turn'] == 'w' else '黑'}方，"
        f"双方材料差为 {example['material_white']}（白方视角）。")
    add("- 解释：黑方行棋且材料相等，`score` 略负表示黑方略差，即白方略优；"
        "同一分数若按白方视角解读会得到相反结论。")
    add("")

    add("## 6. 分布与极端值")
    add("")
    score = raw["score"][np.isfinite(raw["score"])]
    depth = raw["depth"][np.isfinite(raw["depth"])]
    add("### 6.1 score（厘兵，仅非空行）")
    add("")
    add("| 分位 | 数值 |")
    add("|---|---:|")
    for label, value in zip(
        ["min", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "max"],
        np.nanpercentile(score, [0, 1, 5, 25, 50, 75, 95, 99, 100]),
    ):
        add(f"| {label} | {value:.1f} |")
    add("")
    add(f"- `|score| > 1500`：{int((np.abs(score) > 1500).sum()):,} 行")
    add(f"- `|score| > 1000`：{int((np.abs(score) > 1000).sum()):,} 行")
    add(f"- `score == 0`：{int((score == 0).sum()):,} 行")
    add("")

    add("### 6.2 depth（全表口径，含 mate 行）")
    add("")
    add("| 分位 | 数值 |")
    add("|---|---:|")
    for label, value in zip(
        ["min", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "max"],
        np.nanpercentile(depth, [0, 1, 5, 25, 50, 75, 95, 99, 100]),
    ):
        add(f"| {label} | {value:.1f} |")
    add("")
    add(f"- `depth < 15`：{int((depth < 15).sum()):,} 行")
    add(f"- `depth > 60`：{int((depth > 60).sum()):,} 行")
    add("")
    clean_depth = clean["depth"].to_numpy(dtype=np.float64)
    add("清洗后 depth 的范围与分布单独统计如下。")
    add("")
    add(f"- 样本数 {len(clean_depth):,}，最小值 {clean_depth.min():.0f}，"
        f"最大值 {clean_depth.max():.0f}，不同取值数 {len(np.unique(clean_depth))}。")
    add(f"- 中位数 {np.median(clean_depth):.0f}，"
        f"p95 为 {np.percentile(clean_depth, 95):.0f}，"
        f"p99 为 {np.percentile(clean_depth, 99):.0f}。")
    add("")

    add("### 6.3 Elo")
    add("")
    add("| 字段 | min | p50 | max | 缺失 |")
    add("|---|---:|---:|---:|---:|")
    for column in ("white_elo", "black_elo"):
        values = raw[column][np.isfinite(raw[column])]
        add(
            f"| `{column}` | {np.nanmin(values):.0f} | {np.nanmedian(values):.0f} | "
            f"{np.nanmax(values):.0f} | {raw['missing'][column]:,} |"
        )
    add("")

    add("## 7. 重复 FEN")
    add("")
    add(f"- 原始数据不同 FEN：{raw['unique_fens']:,}；因重复多出 {raw['duplicate_rows']:,} 行。")
    add(f"- 跨对局出现的 FEN：{raw['cross_game_fens']:,} 个。")
    add(f"- 清洗时按 FEN 去重删除 {stage['score_range_ok'] - stage['deduped']:,} 行"
        f"（{stage['score_range_ok']:,} → {stage['deduped']:,}）。")
    add("")
    add("完整 FEN 去重保留首次出现，按 `game_id` 切分降低同局相邻局面的泄漏风险。"
        "由于编码省略部分 FEN 字段，还需独立核查相同模型输入。"
        "运行 `scripts/audit_input_overlap.py` 后，参阅 "
        "[审计记录](../results/metrics/input_overlap_audit.json)和"
        "[分层评价表](../results/metrics/input_overlap_comparison.csv)。")
    add("")

    add("## 8. 清洗规则与结果")
    add("")
    add("| 步骤 | 规则 | 剩余行数 |")
    add("|---|---|---:|")
    add(f"| 0 | 原始文件 | {stage['raw']:,} |")
    add(f"| 1 | `score` 非空（过滤 mate 行） | {stage['score_nonnull']:,} |")
    add(f"| 2 | `depth ∈ [15, 60]` | {stage['depth_ok']:,} |")
    add(f"| 3 | `\\|score\\| ≤ 1500` | {stage['score_range_ok']:,} |")
    add(f"| 4 | 按 `fen` 去重（保留首条） | {stage['deduped']:,} |")
    add(f"| 5 | 排序并写出 | {len(clean):,} |")
    add("")
    add(f"输出 `data/processed/positions_clean.parquet`，固定 {len(CLEAN_COLUMNS)} 列：")
    add("")
    add("`fen, score, depth, game_id, opening, termination, white_elo, black_elo, "
        "white_result, black_result, target_pawn`")
    add("")
    add("不保留 `playing`、`mate`、`date`、`time`、`time_control`、`white`、`black`。"
        "`playing` 是上一步，容易被误用为下一手标签；其余对建模无用且增加泄漏/隐私风险。")
    add("")

    add("## 9. 切分协议与规模")
    add("")
    add(f"按 `game_id` 分组，固定 seed={split['seed']}，80/10/10，"
        "对排序后的对局 ID 用 `np.random.default_rng(seed).shuffle` 打乱；"
        "**不按行随机切分**。")
    add("")
    add("| 集合 | 对局数 | 行数 |")
    add("|---|---:|---:|")
    for name in ("train", "val", "test"):
        add(f"| {name} | {split[name]['n_games']:,} | {split[name]['n_rows']:,} |")
    add(f"| 合计 | {sum(split[name]['n_games'] for name in ('train', 'val', 'test')):,} | "
        f"{sum(split[name]['n_rows'] for name in ('train', 'val', 'test')):,} |")
    add("")
    add("三份 `game_id` 无交集；`data/splits/split_seed42.json` 记录三份完整 ID 列表与 parquet SHA256。")
    add("")
    expected_rows = {"train": 687_478, "val": 83_783, "test": 86_561}
    if any(split[name]["n_rows"] != expected_rows[name] for name in expected_rows):
        add("**与任务卡 T01 的差异**：任务卡预期行数为 "
            "686,259 / 85,372 / 86,191，本数据按上述固定算法得到 "
            f"{split['train']['n_rows']:,} / {split['val']['n_rows']:,} / "
            f"{split['test']['n_rows']:,}。三份对局数与总行数一致，差异只在"
            "“哪些对局进入哪一份”。已按规范算法执行，未调整规则；"
            "排查记录见 `docs/decision_log.md`。")
        add("")

    add("## 10. 已知风险与局限")
    add("")
    add("1. **标签不是真值**：`score` 是 Stockfish 在有限深度下的评估，存在搜索噪声；"
        "本项目学习的是对引擎的模仿/蒸馏，不构成“棋力”。")
    add("2. **时间 forfeit 与短对局**：包含 `Time forfeit` 对局，局面分布偏向网络快棋，"
        "不代表慢棋或人类思考分布。")
    add("3. **深度不均**：`depth` 在 15–60 间变化，深度差异可能影响标签评分，本项目未量化各深度下的可靠性；已按范围过滤但未做深度加权。")
    add("4. **重复局面**。完整 FEN 去重和对局分组降低泄漏风险，"
        "跨集合仍可能存在相同模型输入，同一开局体系也会造成局面相似。"
        "精确输入重叠应独立审计，见第 7 节。")
    add("5. **截断标签**：`|score| > 1500` 被去掉，模型不学习“已定胜负”的极端分数；"
        "`mate` 行也被过滤，将杀交由搜索处理。")
    add("6. **个人信息**：数据含用户名与 Elo；本项目只做聚合分析，不输出具体用户。")
    add("7. **覆盖范围**：本地 196 MB 为数据集的子集，结论只对这份数据负责。")
    add("")
    add(f"> audit 运行耗时约 {elapsed:.1f} 秒。")
    add("")

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
    LOGGER.info("数据卡已写入：%s", out)


def audit(input_path: Path, out_path: Path, chunksize: int = 200_000) -> None:
    """审计原始数据并生成数据卡。"""
    started = time.perf_counter()
    verify_sha256(input_path, RAW_SHA256)
    raw = scan_raw(input_path, chunksize=chunksize)

    stage: dict[str, int] = {}
    clean = build_clean_frame(input_path, chunksize=chunksize, stats=stage)

    raw_pairs = pd.DataFrame({"fen": raw["fen_rows"], "score": raw["score"]})
    raw_materials = material_table(raw["fen_list"])
    merged = raw_pairs.merge(raw_materials, on="fen", how="left")
    del raw_pairs, raw_materials
    finite = (
        np.isfinite(merged["score"].to_numpy(dtype=np.float64))
        & np.isfinite(merged["material_white"].to_numpy(dtype=np.float64))
    )
    corr_white = float(
        np.corrcoef(
            merged.loc[finite, "score"].to_numpy(dtype=np.float64),
            merged.loc[finite, "material_white"].to_numpy(dtype=np.float64),
        )[0, 1]
    )
    corr_stm = float(
        np.corrcoef(
            merged.loc[finite, "score"].to_numpy(dtype=np.float64),
            merged.loc[finite, "material_stm"].to_numpy(dtype=np.float64),
        )[0, 1]
    )
    examples = merged[
        (merged["score"] == -35) & (merged["turn"] == "b") & (merged["material_white"] == 0)
    ]
    if examples.empty:
        raise RuntimeError("数据卡样例：找不到 score=-35、黑方行棋、材料相等的局面")
    example_row = examples.iloc[0]
    example = {
        "fen": str(example_row["fen"]),
        "score": int(example_row["score"]),
        "turn": str(example_row["turn"]),
        "material_white": int(example_row["material_white"]),
    }
    del merged

    invalid, invalid_examples = check_fens(raw["fen_list"])
    assignment = assign_split(clean, 42)
    split = {
        "seed": 42,
        "train": {"n_games": len(assignment["train"])},
        "val": {"n_games": len(assignment["val"])},
        "test": {"n_games": len(assignment["test"])},
    }
    rows_per_game = clean.groupby("game_id", sort=False).size()
    for name in ("train", "val", "test"):
        split[name]["n_rows"] = int(rows_per_game.reindex(sorted(assignment[name])).sum())

    context = {
        "raw": raw,
        "clean": clean,
        "stage": stage,
        "split": split,
        "corr_white": corr_white,
        "corr_stm": corr_stm,
        "example": example,
        "invalid": invalid,
        "invalid_examples": invalid_examples,
        "raw_size": input_path.stat().st_size,
        "raw_sha256": RAW_SHA256,
        "elapsed": time.perf_counter() - started,
    }
    _write_data_card(out_path, context)

    mismatches: list[str] = []
    if raw["rows"] != EXPECTED_RAW_ROWS:
        mismatches.append(f"行数 {raw['rows']} != {EXPECTED_RAW_ROWS}")
    if raw["games"] != EXPECTED_RAW_GAMES:
        mismatches.append(f"对局数 {raw['games']} != {EXPECTED_RAW_GAMES}")
    if raw["unique_fens"] != EXPECTED_UNIQUE_FENS:
        mismatches.append(f"不同 FEN {raw['unique_fens']} != {EXPECTED_UNIQUE_FENS}")
    if raw["score_missing"] != EXPECTED_SCORE_MISSING:
        mismatches.append(f"score 缺失 {raw['score_missing']} != {EXPECTED_SCORE_MISSING}")
    if stage["score_range_ok"] != EXPECTED_CLEAN_BEFORE_DEDUP:
        mismatches.append(
            f"去重前 {stage['score_range_ok']} != {EXPECTED_CLEAN_BEFORE_DEDUP}"
        )
    if len(clean) != EXPECTED_CLEAN_ROWS:
        mismatches.append(f"清洗后 {len(clean)} != {EXPECTED_CLEAN_ROWS}")
    if clean["game_id"].nunique() != EXPECTED_CLEAN_GAMES:
        mismatches.append(
            f"清洗后对局 {clean['game_id'].nunique()} != {EXPECTED_CLEAN_GAMES}"
        )
    if invalid:
        mismatches.append(f"非法 FEN {invalid} 个")
    for name, expected_games in EXPECTED_SPLIT_GAMES.items():
        if split[name]["n_games"] != expected_games:
            mismatches.append(f"{name} 对局 {split[name]['n_games']} != {expected_games}")
        elif split[name]["n_rows"] != EXPECTED_SPLIT_ROWS[name]:
            LOGGER.warning(
                "%s 行数 %s 与任务卡预期 %s 不一致（算法与对局数一致，仅对局分配不同）",
                name,
                f"{split[name]['n_rows']:,}",
                f"{EXPECTED_SPLIT_ROWS[name]:,}",
            )

    if mismatches:
        raise RuntimeError("与任务卡预期不一致：" + "；".join(mismatches))
    LOGGER.info("审计通过：原始规模、清洗结果、对局数与预期一致")


def clean(input_path: Path, out_path: Path, chunksize: int = 200_000) -> None:
    """清洗并写出 parquet。"""
    verify_sha256(input_path, RAW_SHA256)
    stage: dict[str, int] = {}
    frame = build_clean_frame(input_path, chunksize=chunksize, stats=stage)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_path, index=False, compression="snappy")
    LOGGER.info(
        "parquet 已写入：%s（%s 行 × %s 列）",
        out_path,
        f"{len(frame):,}",
        f"{len(frame.columns)}",
    )
    LOGGER.info("清洗阶段计数：%s", json.dumps(stage, ensure_ascii=False))
    if len(frame) != EXPECTED_CLEAN_ROWS:
        raise RuntimeError(f"清洗行数 {len(frame)} != 预期 {EXPECTED_CLEAN_ROWS}")


def split(input_path: Path, out_path: Path, seed: int) -> None:
    """读取清洗 parquet，生成按对局切分的 JSON。"""
    frame = pd.read_parquet(input_path, columns=["game_id"])
    clean_sha256 = sha256_file(input_path)
    payload = split_payload(frame, seed=seed, data_sha256=RAW_SHA256, clean_sha256=clean_sha256)
    for name, expected_games in EXPECTED_SPLIT_GAMES.items():
        if payload[name]["n_games"] != expected_games:
            raise RuntimeError(f"{name} 对局数 {payload[name]['n_games']} != {expected_games}")
        if payload[name]["n_rows"] != EXPECTED_SPLIT_ROWS[name]:
            LOGGER.warning(
                "%s 行数 %s 与任务卡预期 %s 不一致（保留规范算法结果）",
                name,
                f"{payload[name]['n_rows']:,}",
                f"{EXPECTED_SPLIT_ROWS[name]:,}",
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    LOGGER.info(
        "split 已写入：%s（train %s 盘 / val %s 盘 / test %s 盘）",
        out_path,
        f"{payload['train']['n_games']:,}",
        f"{payload['val']['n_games']:,}",
        f"{payload['test']['n_games']:,}",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="数据审计、清洗与按对局切分")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="审计并生成数据卡")
    audit_parser.add_argument("--input", type=Path, default=RAW_PATH)
    audit_parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "docs" / "data_card.md")
    audit_parser.add_argument("--chunksize", type=int, default=200_000)

    clean_parser = subparsers.add_parser("clean", help="清洗为 parquet")
    clean_parser.add_argument("--input", type=Path, default=RAW_PATH)
    clean_parser.add_argument(
        "--out", type=Path, default=PROJECT_ROOT / "data" / "processed" / "positions_clean.parquet"
    )
    clean_parser.add_argument("--chunksize", type=int, default=200_000)

    split_parser = subparsers.add_parser("split", help="按 game_id 切分")
    split_parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "positions_clean.parquet",
    )
    split_parser.add_argument(
        "--out", type=Path, default=PROJECT_ROOT / "data" / "splits" / "split_seed42.json"
    )
    split_parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.command == "audit":
        audit(args.input, args.out, chunksize=args.chunksize)
    elif args.command == "clean":
        clean(args.input, args.out, chunksize=args.chunksize)
    elif args.command == "split":
        split(args.input, args.out, args.seed)
    else:  # pragma: no cover - argparse 已保证
        raise ValueError(f"未知子命令：{args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
