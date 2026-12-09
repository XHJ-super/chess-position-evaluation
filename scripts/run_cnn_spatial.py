"""空间编码 + 卷积 vs 展平 MLP 的对照实验（附加实验；不改主叙事与已有结论）。

5 格结构（同一数据契约、同一训练协议，只比结构）：

    A  flat-MLP   772 -> 256 -> 1（ReLU）
    B  flat-MLP   输入经 (12, 8, 8) reshape/flatten 往返后再展平（仍是 772 维）
    C  conv3x3    12 -> 32 -> 64 -> 64 + 全局平均池化 + FC128；易位 4 位拼进 FC
    D  ResNet     6 个残差块 × 64 通道 + 全局平均池化 + FC128；易位 4 位拼进 FC
    E  conv3x3    16 通道输入（12 棋子平面 + 4 个易位常数平面）+ GAP + FC128

协议：MSE(y/100)、Adam 1e-3、batch 512、最多 60 epoch、val MAE 连续 5 epoch
不降即停并回滚到最佳权重。第一轮不调学习率、不调结构。

用法（venv）：
    .venv-cnn/Scripts/python.exe scripts/run_cnn_spatial.py --models A B --seeds 0 --gate
    .venv-cnn/Scripts/python.exe scripts/run_cnn_spatial.py --models A B C D E --seeds 0 1 2
    .venv-cnn/Scripts/python.exe scripts/run_cnn_spatial.py --summarize
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = PROJECT_ROOT / "data" / "processed" / "features"
OUT_DIR = PROJECT_ROOT / "results" / "cnn"
AUDIT_JSON = PROJECT_ROOT / "results" / "metrics" / "input_overlap_audit.json"
PIECE_ORDER = "PNBRQK"
CASTLING_ORDER = (("K", 0), ("Q", 1), ("k", 2), ("q", 3))


# --------------------------------------------------------------------------------------
# 结构定义
# --------------------------------------------------------------------------------------
class FlatMLP(nn.Module):
    """772 维展平输入的 MLP；可选把前 768 维做 (12,8,8) 往返以验证 reshape 无损。"""

    def __init__(self, in_dim: int = 772, hidden: int = 256, roundtrip: bool = False) -> None:
        super().__init__()
        self.roundtrip = roundtrip
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        if self.roundtrip:
            board = batch[:, :768].reshape(-1, 12, 8, 8).flatten(1)
            x = torch.cat([board, batch[:, 768:772]], dim=1)
        else:
            x = batch
        return self.net(x.float())


def conv_bn(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class ConvNet(nn.Module):
    """conv3x3 32->64->64 + GAP (+ 易位拼接) + FC128；16 通道版本把易位做成常数平面。"""

    def __init__(self, in_ch: int = 12, widths: tuple[int, int, int] = (32, 64, 64),
                 head: int = 128) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.castling_concat = in_ch == 12
        self.features = nn.Sequential(
            conv_bn(in_ch, widths[0]), conv_bn(widths[0], widths[1]),
            conv_bn(widths[1], widths[2]),
        )
        fc_in = widths[2] + (4 if self.castling_concat else 0)
        self.head = nn.Sequential(nn.Linear(fc_in, head), nn.ReLU(), nn.Linear(head, 1))

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        board = batch[:, :768].reshape(-1, 12, 8, 8).float()
        cast = batch[:, 768:772].float()
        if self.castling_concat:
            h = self.features(board).mean(dim=(2, 3))
            h = torch.cat([h, cast], dim=1)
        else:
            planes = cast.view(-1, 4, 1, 1).expand(-1, 4, 8, 8)
            h = self.features(torch.cat([board, planes], dim=1)).mean(dim=(2, 3))
        return self.head(h)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.body = nn.Sequential(
            conv_bn(channels, channels), conv_bn(channels, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.body(x))


class ResNetReg(nn.Module):
    """主体 64 通道、6 个残差块，GAP 后拼易位 4 位，FC128。"""

    def __init__(self, in_ch: int = 12, width: int = 64, blocks: int = 6,
                 head: int = 128) -> None:
        super().__init__()
        self.stem = conv_bn(in_ch, width)
        self.blocks = nn.Sequential(*[ResidualBlock(width) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Linear(width + 4, head), nn.ReLU(), nn.Linear(head, 1))

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        board = batch[:, :768].reshape(-1, 12, 8, 8).float()
        cast = batch[:, 768:772].float()
        h = self.blocks(self.stem(board)).mean(dim=(2, 3))
        return self.head(torch.cat([h, cast], dim=1))


@dataclass(frozen=True)
class Cell:
    key: str
    name: str
    description: str

    def build(self) -> nn.Module:
        if self.key == "A":
            return FlatMLP()
        if self.key == "B":
            return FlatMLP(roundtrip=True)
        if self.key == "C":
            return ConvNet(in_ch=12)
        if self.key == "D":
            return ResNetReg()
        if self.key == "E":
            return ConvNet(in_ch=16)
        raise ValueError(f"未知格子 {self.key!r}")


CELLS = {
    "A": Cell("A", "flat_mlp_772_256", "展平 772 维 + 256 隐层 MLP"),
    "B": Cell("B", "flat_mlp_reshape_roundtrip", "(12,8,8) 往返后展平 + 256 隐层 MLP"),
    "C": Cell("C", "conv3x3_32_64_64_gap_fc128", "conv3x3 32→64→64 + GAP + FC128（易位拼 FC）"),
    "D": Cell("D", "resnet6x64_gap_fc128", "ResNet 6×64 + GAP + FC128（易位拼 FC）"),
    "E": Cell("E", "conv3x3_16ch_castling_planes", "conv3x3 16 通道（含易位平面）+ GAP + FC128"),
}


# --------------------------------------------------------------------------------------
# 数据与检查
# --------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.load(FEATURE_DIR / f"{name}_X.npy")
    targets = np.load(FEATURE_DIR / f"{name}_y.npy").astype(np.float32)
    if matrix.shape[1] != 772 or targets.shape[0] != matrix.shape[0]:
        raise ValueError(f"{name} 特征/标签形状异常：{matrix.shape}, {targets.shape}")
    if not np.all((matrix == 0) | (matrix == 1)):
        raise ValueError(f"{name} 特征必须为二值")
    return matrix, targets


def packed_keys(matrix: np.ndarray, chunk: int = 50000) -> list[bytes]:
    keys: list[bytes] = []
    for start in range(0, len(matrix), chunk):
        keys.extend(map(bytes, np.packbits(matrix[start:start + chunk], axis=1)))
    return keys


def unseen_mask(test_matrix: np.ndarray, train_matrix: np.ndarray) -> np.ndarray:
    """test 行是否在训练输入中出现过（按 772 位全等），与 audit_input_overlap.py 同定义。"""
    train_keys = set(packed_keys(train_matrix))
    mask = np.array([key not in train_keys for key in packed_keys(test_matrix)], dtype=bool)
    expected = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    seen_expected = expected["pairs"]["train_test"]["input"]["right_rows"]
    seen = int((~mask).sum())
    if seen != seen_expected:
        raise ValueError(f"seen 行数 {seen} 与既有审计 {seen_expected} 不一致")
    return mask


def layout_check(matrix: np.ndarray, fens: list[str], rows: list[int]) -> dict:
    """独立按 FEN 解析棋盘，验证 X[:768].reshape(12,8,8) 与易位 4 位的语义。"""
    checked = 0
    for row, fen in zip(rows, fens, strict=True):
        fields = fen.split()
        board_field, turn, castling = fields[0], fields[1], fields[2]
        own = "w" if turn == "w" else "b"
        own_upper = own == "w"
        expected = np.zeros((12, 8, 8), dtype=np.uint8)
        rank = 8
        file_index = 0
        for char in board_field:
            if char == "/":
                rank -= 1
                file_index = 0
                continue
            if char.isdigit():
                file_index += int(char)
                continue
            is_white = char.isupper()
            base = 0 if is_white == own_upper else 6
            plane = base + PIECE_ORDER.index(char.upper())
            expected[plane, 7 - (rank - 1), file_index] = 1
            file_index += 1
        actual = matrix[row, :768].reshape(12, 8, 8)
        if not np.array_equal(expected, actual):
            raise ValueError(f"第 {row} 行展平布局与 FEN 不一致：{fen}")
        for token, index in CASTLING_ORDER:
            want = int(token in castling)
            got = int(matrix[row, 768 + index])
            if want != got:
                raise ValueError(f"第 {row} 行易位位 {token} 不一致：{fen}")
        checked += 1
    return {"rows_checked": checked, "passed": True}


def roundtrip_check(matrix: np.ndarray) -> dict:
    board = matrix[:, :768]
    rebuilt = board.reshape(-1, 12, 8, 8).reshape(len(board), 768)
    return {"rows_checked": int(len(board)), "lossless": bool(np.array_equal(board, rebuilt))}


# --------------------------------------------------------------------------------------
# 训练 / 评估
# --------------------------------------------------------------------------------------
def set_seed(seed: int, device: torch.device) -> torch.Generator:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


@torch.no_grad()
def predict(model: nn.Module, matrix: torch.Tensor, batch_size: int,
            device: torch.device) -> np.ndarray:
    model.eval()
    out = torch.empty(len(matrix), dtype=torch.float32, device=device)
    for start in range(0, len(matrix), batch_size):
        chunk = matrix[start:start + batch_size]
        out[start:start + len(chunk)] = model(chunk).squeeze(1)
    return out.cpu().numpy()


def regression_metrics(true_cp: np.ndarray, pred_cp: np.ndarray) -> dict:
    error = pred_cp - true_cp
    value = {
        "n": int(len(true_cp)),
        "mae_cp": float(np.mean(np.abs(error))),
        "rmse_cp": float(np.sqrt(np.mean(error ** 2))),
    }
    if len(true_cp) > 1 and np.ptp(true_cp) > 0 and np.ptp(pred_cp) > 0:
        value["spearman"] = float(spearmanr(true_cp, pred_cp).statistic)
    else:
        value["spearman"] = None
    return value


def train_run(cell: Cell, seed: int, data: dict, args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = set_seed(seed, device)
    model = cell.build().to(device)
    params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    x_train, y_train = data["train"]
    x_val, y_val = data["val"]
    x_test, y_test = data["test"]
    test_true = y_test.detach().cpu().numpy().astype(np.float64) * 100.0
    n_train = len(x_train)
    history: list[dict] = []
    best_mae, best_epoch, best_state = float("inf"), -1, None
    stale, epoch_seconds = 0, []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n_train, generator=generator)
        tick = time.perf_counter()
        running = 0.0
        for start in range(0, n_train, args.batch_size):
            index = order[start:start + args.batch_size]
            inputs = x_train[index]
            targets = y_train[index]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs).squeeze(1), targets)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(index)
        train_seconds = time.perf_counter() - tick

        val_pred = predict(model, x_val, args.batch_size, device) * 100.0
        val_true = y_val.detach().cpu().numpy().astype(np.float64) * 100.0
        val_mae = float(np.mean(np.abs(val_pred - val_true)))
        entry = {
            "epoch": epoch,
            "train_mse_pawn2": running / n_train,
            "val_mae_cp": val_mae,
            "seconds": train_seconds,
        }
        if args.track_test:
            epoch_test = predict(model, x_test, args.batch_size, device) * 100.0
            entry["test_mae_cp"] = float(np.mean(np.abs(epoch_test - test_true)))
        history.append(entry)
        epoch_seconds.append(train_seconds)
        print(f"  [{cell.key} seed{seed}] epoch {epoch:2d} "
              f"train_mse={running / n_train:.4f} val_mae={val_mae:.2f} "
              f"({train_seconds:.1f}s)", flush=True)

        if val_mae < best_mae - 1e-6:
            best_mae, best_epoch = val_mae, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= args.patience or epoch == args.epochs:
            break

    total_seconds = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("没有记录到最佳权重")
    model.load_state_dict(best_state)
    test_pred = predict(model, x_test, args.batch_size, device) * 100.0
    mask = data["unseen"]

    result = {
        "experiment": "cnn_spatial_encoding",
        "cell": cell.key,
        "model": cell.name,
        "description": cell.description,
        "seed": seed,
        "params": params,
        "config": {
            "optimizer": "Adam", "lr": args.lr, "batch_size": args.batch_size,
            "loss": "MSE(pawn)", "target_units": "pawn (y 文件已是 cp/100)", "max_epochs": args.epochs, "patience": args.patience,
            "monitor": "val_mae_cp", "weight_decay": 0.0, "early_stop_restore": "best",
        },
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "val_best_mae_cp": best_mae,
        "timing": {
            "epoch_train_sec_mean": float(np.mean(epoch_seconds)),
            "epoch_train_sec_first": float(epoch_seconds[0]),
            "total_sec": total_seconds,
        },
        "test": {
            "all": regression_metrics(test_true, test_pred),
            "unseen_train": regression_metrics(test_true[mask], test_pred[mask]),
            "seen_train": regression_metrics(test_true[~mask], test_pred[~mask]),
        },
        "history": history,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "device": str(device),
            "gpu": (torch.cuda.get_device_name(0) if device.type == "cuda" else None),
        },
        "git_commit": data["git"]["commit"],
        "git_dirty": data["git"]["dirty"],
        "feature_sha256": data["feature_sha256"],
        "unseen_rows": int(mask.sum()),
    }
    print(f"  [{cell.key} seed{seed}] best_epoch={best_epoch} val={best_mae:.2f} "
          f"test_mae={result['test']['all']['mae_cp']:.2f} "
          f"unseen_mae={result['test']['unseen_train']['mae_cp']:.2f}", flush=True)
    return result


# --------------------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------------------
def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return float(array.mean()), std


def summarize(out_dir: Path) -> dict:
    runs = []
    for cell_key in CELLS:
        for path in sorted((out_dir / cell_key).glob("seed*.json")):
            runs.append(json.loads(path.read_text(encoding="utf-8")))
    if not runs:
        raise RuntimeError("results/cnn 下没有可汇总的 run json")

    aggregate: dict[str, dict] = {}
    for cell_key in CELLS:
        cell_runs = [run for run in runs if run["cell"] == cell_key]
        if not cell_runs:
            continue
        entry: dict = {
            "model": cell_runs[0]["model"],
            "description": cell_runs[0]["description"],
            "params": cell_runs[0]["params"],
            "seeds": sorted(run["seed"] for run in cell_runs),
            "epochs": [run["epochs_run"] for run in cell_runs],
        }
        for scope in ("all", "unseen_train", "seen_train"):
            for metric in ("mae_cp", "rmse_cp", "spearman"):
                values = [run["test"][scope][metric] for run in cell_runs
                          if run["test"][scope][metric] is not None]
                if values:
                    mean, std = mean_std(values)
                    entry[f"{scope}_{metric}_mean"] = mean
                    entry[f"{scope}_{metric}_std"] = std
        epoch_mean, epoch_std = mean_std([run["timing"]["epoch_train_sec_mean"]
                                          for run in cell_runs])
        entry["epoch_train_sec_mean"] = epoch_mean
        entry["epoch_train_sec_std"] = epoch_std
        aggregate[cell_key] = entry

    baseline = aggregate["A"]["all_mae_cp_mean"]
    baseline_std = aggregate["A"]["all_mae_cp_std"]
    unseen_baseline = aggregate["A"]["unseen_train_mae_cp_mean"]
    unseen_baseline_std = aggregate["A"]["unseen_train_mae_cp_std"]
    for cell_key, entry in aggregate.items():
        entry["delta_vs_A_cp"] = entry["all_mae_cp_mean"] - baseline
        entry["delta_vs_A_percent"] = entry["delta_vs_A_cp"] / baseline * 100.0
        combined = float(np.hypot(entry["all_mae_cp_std"], baseline_std))
        entry["combined_seed_std_cp"] = combined
        entry["delta_over_seed_std"] = (abs(entry["delta_vs_A_cp"]) / combined
                                        if combined > 0 else None)
        entry["exceeds_seed_noise"] = bool(combined > 0 and abs(entry["delta_vs_A_cp"]) > combined)
        entry["unseen_delta_vs_A_cp"] = entry["unseen_train_mae_cp_mean"] - unseen_baseline
        entry["unseen_delta_vs_A_percent"] = (entry["unseen_delta_vs_A_cp"]
                                              / unseen_baseline * 100.0)
        unseen_combined = float(np.hypot(entry["unseen_train_mae_cp_std"],
                                         unseen_baseline_std))
        entry["unseen_combined_seed_std_cp"] = unseen_combined
        entry["unseen_exceeds_seed_noise"] = bool(
            unseen_combined > 0 and abs(entry["unseen_delta_vs_A_cp"]) > unseen_combined)
        cell_dir = out_dir / cell_key
        cell_dir.mkdir(parents=True, exist_ok=True)
        (cell_dir / "aggregate.json").write_text(
            json.dumps(entry, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")

    payload = {
        "experiment": "cnn_spatial_encoding",
        "definition": ("同一个 772 维输入、同一数据契约与切分；只改输入排布/结构。"
                       "MAE/RMSE 单位 cp；每个数字为 3 seed 均值 ± 样本标准差(ddof=1)。"
                       "unseen_train = test 中 772 位输入未在训练集出现过的行（与 "
                       "scripts/audit_input_overlap.py 同定义）。"),
        "protocol": {
            "loss": "MSE(pawn)", "optimizer": "Adam", "lr": 1e-3, "batch_size": 512,
            "max_epochs": 60, "early_stopping": "val MAE 连续 5 epoch 不降即停，回滚最佳",
            "note": "数据文件 y 已是 cp/100（兵），故 MSE(y/100) 等价于 MSE(兵单位)",
        },
        "runs": sorted(runs, key=lambda run: (run["cell"], run["seed"])),
        "aggregate": aggregate,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")

    lines = [
        "# 空间编码 + 卷积 对照表（test n=86,561；3 seed 均值 ± 标准差）",
        "",
        "| 格 | 结构 | 参数量 | test MAE (cp) | 未见输入 MAE (n=85,843) | "
        "RMSE (cp) | Spearman | 每 epoch 秒 | 相对 A |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell_key in CELLS:
        if cell_key not in aggregate:
            continue
        entry = aggregate[cell_key]
        lines.append(
            f"| {cell_key} | {entry['model']} | {entry['params']:,} | "
            f"{entry['all_mae_cp_mean']:.2f} ± {entry['all_mae_cp_std']:.2f} | "
            f"{entry['unseen_train_mae_cp_mean']:.2f} ± "
            f"{entry['unseen_train_mae_cp_std']:.2f} | "
            f"{entry['all_rmse_cp_mean']:.2f} ± {entry['all_rmse_cp_std']:.2f} | "
            f"{entry['all_spearman_mean']:.4f} ± {entry['all_spearman_std']:.4f} | "
            f"{entry['epoch_train_sec_mean']:.1f} | "
            f"{entry['delta_vs_A_percent']:+.2f}% |"
        )
    lines += [
        "",
        "参数量含 CNN 的 BN 参数；每 epoch 秒为训练前向+反向的均值（不含验证）。",
        "相对 A 为 (MAE − MAE_A)/MAE_A；负值表示优于 A。",
    ]
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return payload


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["A"], choices=list(CELLS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--limit-train", type=int, default=0, help="仅烟雾测试用；>0 会截断训练集")
    parser.add_argument("--gate", action="store_true", help="A/B 单 seed 闸门")
    parser.add_argument("--summarize", action="store_true", help="只汇总已有 run")
    parser.add_argument("--track-test", action="store_true", help="每 epoch 额外记录 test MAE（诊断选点偏差）")
    parser.add_argument("--force", action="store_true", help="覆盖已有 run json")
    return parser.parse_args(argv)


def git_state() -> dict:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                            capture_output=True, text=True, check=False).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                           capture_output=True, text=True, check=False).stdout.strip()
    return {"commit": commit or None, "dirty": bool(dirty)}


def gpu_matrices(paths: dict[str, Path], limit: int) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    matrices = {}
    for name, path in paths.items():
        array = np.load(path)
        if name == "train" and limit:
            array = array[:limit]
        matrices[name] = torch.from_numpy(array).to(device)
        del array
    return matrices


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args.out)
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    train_matrix, train_target = load_split("train")
    test_matrix, test_target = load_split("test")
    mask = unseen_mask(test_matrix, train_matrix)
    test_meta = pd.read_parquet(FEATURE_DIR / "test_meta.parquet")
    check = {
        "layout": layout_check(test_matrix, test_meta.fen.tolist()[:20], list(range(20))),
        "roundtrip": roundtrip_check(test_matrix[:5000]),
        "unseen": {"unseen_rows": int(mask.sum()), "seen_rows": int((~mask).sum()),
                   "unseen_fraction": float(mask.mean())},
    }
    (args.out / "input_check.json").write_text(
        json.dumps(check, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[input] layout={check['layout']} roundtrip_lossless="
          f"{check['roundtrip']['lossless']} unseen={check['unseen']['unseen_rows']}", flush=True)

    np.save(args.out / "test_unseen_train_mask.npy", mask)
    feature_sha = sha256_file(FEATURE_DIR / "train_X.npy")
    del test_meta

    data = {
        "train": (torch.from_numpy(train_matrix).to(device),
                  torch.from_numpy(train_target).to(device)),
        "val": (torch.from_numpy(np.load(FEATURE_DIR / "val_X.npy")).to(device),
                torch.from_numpy(np.load(FEATURE_DIR / "val_y.npy")).to(device)),
        "test": (torch.from_numpy(test_matrix).to(device),
                 torch.from_numpy(test_target).to(device)),
        "unseen": mask,
        "git": git_state(),
        "feature_sha256": feature_sha,
    }
    del train_matrix, train_target, test_matrix, test_target
    if args.limit_train:
        data["train"] = (data["train"][0][:args.limit_train],
                         data["train"][1][:args.limit_train])
    print(f"[data] train={len(data['train'][0])} val={len(data['val'][0])} "
          f"test={len(data['test'][0])} in {time.perf_counter() - t0:.1f}s", flush=True)

    gate_results = {}
    for cell_key in args.models:
        cell = CELLS[cell_key]
        for seed in args.seeds:
            path = args.out / cell_key / f"seed{seed}.json"
            if path.exists() and not args.force:
                print(f"[skip] {path.relative_to(PROJECT_ROOT)} 已存在", flush=True)
                gate_results[(cell_key, seed)] = json.loads(path.read_text(encoding="utf-8"))
                continue
            print(f"[run] {cell_key} seed{seed} {cell.description}", flush=True)
            result = train_run(cell, seed, data, args)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8")
            gate_results[(cell_key, seed)] = result

    if args.gate:
        a = gate_results.get(("A", 0))
        b = gate_results.get(("B", 0))
        if a is None or b is None:
            raise RuntimeError("闸门需要 A 与 B 的 seed0 结果")
        diff = abs(a["test"]["all"]["mae_cp"] - b["test"]["all"]["mae_cp"])
        passed = diff < 2.0
        payload = {
            "gate": "A vs B, seed 0, test MAE 差距 < 2 cp",
            "A_mae_cp": a["test"]["all"]["mae_cp"],
            "B_mae_cp": b["test"]["all"]["mae_cp"],
            "abs_diff_cp": diff, "passed": passed,
        }
        (args.out / "gate.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[gate] A={payload['A_mae_cp']:.2f} B={payload['B_mae_cp']:.2f} "
              f"diff={diff:.2f} passed={passed}", flush=True)
        if not passed:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
