"""生成 T05 最终图表与汇总表格（只读已有 metrics/predictions/models）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
PREDICTIONS_DIR = PROJECT_ROOT / "results" / "predictions"
MODELS_DIR = PROJECT_ROOT / "results" / "models"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _load_json(name: str) -> dict[str, Any]:
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def _save(figure: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES_DIR / name, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {FIGURES_DIR / name}")


def _box(
    axis: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    color: str,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        linewidth=1.0,
        edgecolor="#37474f",
        facecolor=color,
    )
    axis.add_patch(patch)
    axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=10)


def make_pipeline() -> None:
    figure, axis = plt.subplots(figsize=(13.5, 4.2))
    axis.set_xlim(0, 13.5)
    axis.set_ylim(0, 4.2)
    axis.axis("off")

    _box(axis, 0.2, 1.55, 1.9, 1.0, "FEN 局面", "#e3f2fd")
    _box(axis, 2.9, 1.55, 2.1, 1.0, "772 维特征\n行棋方视角", "#e8f5e9")
    for y, text, color in [
        (2.65, "材料计数基线", "#fff8e1"),
        (1.55, "岭回归（闭式解）", "#fff8e1"),
        (0.45, "单隐层 BP 网络", "#fff8e1"),
    ]:
        _box(axis, 6.0, y, 2.4, 0.8, text, color)
    _box(axis, 9.2, 1.45, 1.8, 1.0, "评分\n（cp）", "#f3e5f5")
    _box(axis, 11.5, 1.45, 1.8, 1.0, "MAE / RMSE\nSpearman", "#ede7f6")

    def arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
        axis.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.0,
                color="#546e7a",
            )
        )

    arrow((2.1, 2.05), (2.9, 2.05))
    arrow((5.0, 2.05), (6.0, 3.05))
    arrow((5.0, 2.05), (6.0, 1.95))
    arrow((5.0, 2.05), (6.0, 0.85))
    for y in (3.05, 1.95, 0.85):
        arrow((8.4, y), (9.2, 1.95))
    arrow((11.0, 1.95), (11.5, 1.95))
    axis.set_title("从 FEN 到评估指标的处理流程", fontsize=13)
    _save(figure, "final_pipeline.png")


def make_feature_layout() -> None:
    figure, axis = plt.subplots(figsize=(13, 6.8))
    axis.set_xlim(0, 13)
    axis.set_ylim(0, 7)
    axis.axis("off")

    names = ["P", "N", "B", "R", "Q", "K"]
    axis.text(0.15, 5.65, "己方", fontsize=12, rotation=90, va="center")
    axis.text(0.15, 4.05, "对方", fontsize=12, rotation=90, va="center")
    for index, name in enumerate(names):
        x = 1.0 + index * 1.95
        _box(axis, x, 5.0, 1.65, 1.2, f"己方 {name}\n8×8", "#bbdefb")
        _box(axis, x, 3.4, 1.65, 1.2, f"对方 {name}\n8×8", "#ffcdd2")

    axis.text(0.15, 2.35, "易位", fontsize=12, rotation=90, va="center")
    for index, label in enumerate(["己方 K", "己方 Q", "对方 K", "对方 Q"]):
        _box(axis, 1.0 + index * 2.9, 1.8, 2.2, 0.9, label, "#c8e6c9")

    axis.text(
        6.5,
        0.9,
        "合计：6×64（己方）+ 6×64（对方）+ 4（易位）= 772 维，uint8",
        ha="center",
        fontsize=11,
    )
    axis.set_title("772 维行棋方视角特征布局（平面按 rank 8 → rank 1、file a → h 展平）", fontsize=13)
    _save(figure, "final_features.png")


def make_model_compare() -> None:
    material = _load_json("material_baseline.json")["splits"]["test"]
    linear = _load_json("linear.json")["splits"]["test"]
    mlp = _load_json("mlp.json")
    aggregate = mlp["aggregate"]

    labels = ["材料基线", "岭回归", "MLP（3 seed）"]
    values = [material["mae"], linear["mae"], aggregate["test_mae_mean"]]
    errors = [0.0, 0.0, aggregate["test_mae_std"]]
    colors = ["#90a4ae", "#64b5f6", "#ef8354"]

    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    x = np.arange(len(labels))
    axis.bar(x, values, color=colors, width=0.55)
    axis.errorbar(
        [2],
        [aggregate["test_mae_mean"]],
        yerr=[aggregate["test_mae_std"]],
        fmt="none",
        ecolor="black",
        capsize=6,
    )
    for index, value in enumerate(values):
        axis.text(
            index,
            value + 1.0,
            f"{value:.2f}" if index < 2 else f"{value:.2f} ± {errors[index]:.2f}",
            ha="center",
            fontsize=10,
        )
    axis.set_xticks(x, labels)
    axis.set_ylabel("测试 MAE（cp，越低越好）")
    axis.set_ylim(150, 205)
    axis.set_title("三个模型在测试集上的 MAE（n=86,561；MLP 为 3 seed mean±std）", fontsize=11)
    axis.grid(axis="y", alpha=0.25)
    _save(figure, "final_model_compare.png")


def make_training_curve() -> None:
    meta = json.loads((MODELS_DIR / "mlp_seed0.meta.json").read_text(encoding="utf-8"))
    history = meta["history"]
    epochs = [row["epoch"] for row in history]
    train_mae = [row["train_mae_cp"] for row in history]
    val_mae = [row["val_mae_cp"] for row in history]
    best_epoch = meta["best_epoch"]
    best_val = meta["best_val_mae_cp"]

    figure, axis = plt.subplots(figsize=(7.4, 4.4))
    axis.plot(epochs, train_mae, marker="o", markersize=3, label="训练 MAE", color="#1f77b4")
    axis.plot(epochs, val_mae, marker="s", markersize=3, label="验证 MAE", color="#d62728")
    axis.scatter([best_epoch], [best_val], color="#d62728", zorder=5)
    axis.annotate(
        f"best epoch={best_epoch}\n{best_val:.2f} cp",
        xy=(best_epoch, best_val),
        xytext=(best_epoch + 1.2, best_val + 8),
        arrowprops={"arrowstyle": "->", "color": "#555555"},
        fontsize=9,
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MAE（cp）")
    axis.set_title("MLP（seed 0）训练/验证曲线", fontsize=12)
    axis.legend()
    axis.grid(alpha=0.25)
    _save(figure, "final_training_curve.png")


def make_pred_vs_true() -> None:
    predictions = pd.read_parquet(PREDICTIONS_DIR / "mlp_seed1_test.parquet")
    y_true = predictions["y_true"].to_numpy(dtype=np.float64)
    y_pred = predictions["y_pred"].to_numpy(dtype=np.float64)
    mae_value = float(np.mean(np.abs(y_true - y_pred)))

    figure, axis = plt.subplots(figsize=(6.4, 5.4))
    hexbin = axis.hexbin(
        y_true,
        y_pred,
        gridsize=55,
        extent=(-1500, 1500, -1500, 1500),
        cmap="viridis",
        bins="log",
        mincnt=1,
    )
    axis.plot([-1500, 1500], [-1500, 1500], color="#d62728", linewidth=1.0, linestyle="--")
    axis.set_xlim(-1500, 1500)
    axis.set_ylim(-1500, 1500)
    axis.set_xlabel("真实评分（cp）")
    axis.set_ylabel("预测评分（cp）")
    axis.set_title(f"MLP（seed 1）测试集预测 vs 真实，MAE={mae_value:.2f} cp", fontsize=11)
    colorbar = figure.colorbar(hexbin, ax=axis)
    colorbar.set_label("样本数（对数色标）")
    _save(figure, "final_pred_vs_true.png")


def make_error_buckets() -> None:
    analysis = _load_json("mlp.json")["error_analysis"]
    buckets = analysis["abs_true_buckets"]
    phases = analysis["phases"]

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    bucket_labels = [row["bin"] for row in buckets]
    bucket_values = [row["mae"] for row in buckets]
    axes[0].bar(range(len(buckets)), bucket_values, color="#64b5f6")
    axes[0].set_xticks(range(len(buckets)), bucket_labels, rotation=20, ha="right")
    for index, row in enumerate(buckets):
        axes[0].text(
            index,
            row["mae"] + 6,
            f"{row['mae']:.1f}\nn={row['n']:,}",
            ha="center",
            fontsize=8,
        )
    axes[0].set_ylabel("MAE（cp）")
    axes[0].set_title("按 |真实评分| 分桶", fontsize=11)
    axes[0].grid(axis="y", alpha=0.25)

    phase_labels = [row["phase"] for row in phases]
    phase_zh = {
        "opening(>20)": "开局（>20 子）",
        "middlegame(10-20)": "中局（10–20 子）",
        "endgame(<10)": "残局（<10 子）",
    }
    phase_values = [row["mae"] for row in phases]
    axes[1].bar(range(len(phases)), phase_values, color="#ef8354")
    axes[1].set_xticks(
        range(len(phases)),
        [phase_zh.get(label, label) for label in phase_labels],
        rotation=15,
        ha="right",
    )
    for index, row in enumerate(phases):
        axes[1].text(
            index,
            row["mae"] + 6,
            f"{row['mae']:.1f}\nn={row['n']:,}",
            ha="center",
            fontsize=8,
        )
    axes[1].set_ylabel("MAE（cp）")
    axes[1].set_title("按局面阶段（棋子数）", fontsize=11)
    axes[1].grid(axis="y", alpha=0.25)

    figure.suptitle("MLP（seed 1）误差结构", fontsize=12)
    figure.tight_layout()
    _save(figure, "final_error_buckets.png")


def make_linear_weights() -> None:
    weights = np.load(MODELS_DIR / "linear.npz")["w"]
    planes = weights[:768].reshape(12, 8, 8)
    names = ["P", "N", "B", "R", "Q", "K"]

    figure, axes = plt.subplots(2, 6, figsize=(14, 5.2))
    for row in range(2):
        for column in range(6):
            plane_index = row * 6 + column
            axis = axes[row, column]
            image = axis.imshow(
                planes[plane_index],
                cmap="RdBu_r",
                vmin=-9.0,
                vmax=9.0,
                origin="upper",
            )
            side = "己方" if row == 0 else "对方"
            axis.set_title(f"{side} {names[column]}", fontsize=9)
            axis.set_xticks(range(8), list("abcdefgh"), fontsize=7)
            axis.set_yticks(range(8), ["8", "7", "6", "5", "4", "3", "2", "1"], fontsize=7)
    figure.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="权重（兵）")
    figure.suptitle("岭回归权重：每个“棋子—格子”的独立贡献", fontsize=12)
    _save(figure, "final_linear_weights.png")


def write_tables() -> None:
    material = _load_json("material_baseline.json")["splits"]["test"]
    linear = _load_json("linear.json")["splits"]["test"]
    mlp = _load_json("mlp.json")
    aggregate = mlp["aggregate"]

    comparison = pd.DataFrame(
        [
            {
                "model": "material",
                "test_mae_cp": material["mae"],
                "test_rmse_cp": material["rmse"],
                "test_spearman": material["spearman"],
                "test_mae_std_cp": 0.0,
                "n_test": material["n"],
            },
            {
                "model": "linear",
                "test_mae_cp": linear["mae"],
                "test_rmse_cp": linear["rmse"],
                "test_spearman": linear["spearman"],
                "test_mae_std_cp": 0.0,
                "n_test": linear["n"],
            },
            {
                "model": "mlp",
                "test_mae_cp": aggregate["test_mae_mean"],
                "test_rmse_cp": aggregate["test_rmse_mean"],
                "test_spearman": aggregate["test_spearman_mean"],
                "test_mae_std_cp": aggregate["test_mae_std"],
                "n_test": mlp["per_seed"]["0"]["test"]["n"],
            },
        ]
    )
    comparison.to_csv(METRICS_DIR / "final_model_comparison.csv", index=False)

    seed_rows = []
    for seed in mlp["seeds"]:
        row = mlp["per_seed"][str(seed)]
        seed_rows.append(
            {
                "seed": seed,
                "train_mae_cp": row["train"]["mae"],
                "val_mae_cp": row["val"]["mae"],
                "test_mae_cp": row["test"]["mae"],
                "test_rmse_cp": row["test"]["rmse"],
                "test_spearman": row["test"]["spearman"],
                "epochs": row["epochs"],
                "best_epoch": row["best_epoch"],
                "train_sec": row["train_sec"],
            }
        )
    pd.DataFrame(seed_rows).to_csv(METRICS_DIR / "final_mlp_seeds.csv", index=False)

    analysis = mlp["error_analysis"]
    error_rows = []
    for row in analysis["abs_true_buckets"]:
        error_rows.append({"category": "abs_true", "bin": row["bin"], "n": row["n"], "mae_cp": row["mae"]})
    for row in analysis["phases"]:
        error_rows.append({"category": "phase", "bin": row["phase"], "n": row["n"], "mae_cp": row["mae"]})
    for row in analysis["elo_buckets"]:
        error_rows.append({"category": "elo", "bin": row["elo"], "n": row["n"], "mae_cp": row["mae"]})
    pd.DataFrame(error_rows).to_csv(METRICS_DIR / "final_error_buckets.csv", index=False)

    print(f"wrote {METRICS_DIR / 'final_model_comparison.csv'}")
    print(f"wrote {METRICS_DIR / 'final_mlp_seeds.csv'}")
    print(f"wrote {METRICS_DIR / 'final_error_buckets.csv'}")


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    make_pipeline()
    make_feature_layout()
    make_model_compare()
    make_training_curve()
    make_pred_vs_true()
    make_error_buckets()
    make_linear_weights()
    write_tables()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
