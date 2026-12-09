"""核对最终报告数字：所有值从 JSON/CSV 重算，并生成 final_numbers.md。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PREDICTIONS_DIR = PROJECT_ROOT / "results" / "predictions"
REPORT_PATH = PROJECT_ROOT / "docs" / "final_report.md"


def _load(name: str) -> dict:
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _prediction_mae(path: Path) -> float:
    frame = pd.read_parquet(path, columns=["y_true", "y_pred"])
    return float(np.mean(np.abs(frame["y_true"] - frame["y_pred"])))


def main() -> int:
    material = _load("material_baseline.json")
    linear = _load("linear.json")
    mlp = _load("mlp.json")

    material_test = material["splits"]["test"]
    linear_test = linear["splits"]["test"]
    aggregate = mlp["aggregate"]

    _check(mlp["git_dirty"] is False, "mlp.json git_dirty 不是 false")
    _check(len(mlp["seeds"]) == 3, "MLP seeds 不是 3 个")

    seed_mae = [mlp["per_seed"][str(seed)]["test"]["mae"] for seed in mlp["seeds"]]
    seed_rmse = [mlp["per_seed"][str(seed)]["test"]["rmse"] for seed in mlp["seeds"]]
    seed_spearman = [mlp["per_seed"][str(seed)]["test"]["spearman"] for seed in mlp["seeds"]]
    _check(
        np.isclose(np.mean(seed_mae), aggregate["test_mae_mean"], rtol=0, atol=1e-9),
        "MLP test_mae_mean 与 per-seed 不一致",
    )
    _check(
        np.isclose(np.std(seed_mae, ddof=1), aggregate["test_mae_std"], rtol=0, atol=1e-9),
        "MLP test_mae_std 与 per-seed 不一致",
    )
    _check(
        np.isclose(np.mean(seed_rmse), aggregate["test_rmse_mean"], rtol=0, atol=1e-9),
        "MLP test_rmse_mean 不一致",
    )
    _check(
        np.isclose(np.std(seed_rmse, ddof=1), aggregate["test_rmse_std"], rtol=0, atol=1e-9),
        "MLP test_rmse_std 不一致",
    )
    _check(
        np.isclose(np.mean(seed_spearman), aggregate["test_spearman_mean"], rtol=0, atol=1e-12),
        "MLP test_spearman_mean 不一致",
    )

    linear_pred_mae = _prediction_mae(PREDICTIONS_DIR / "linear_test.parquet")
    _check(
        np.isclose(linear_pred_mae, linear_test["mae"], rtol=0, atol=1e-9),
        f"linear 预测重算 MAE {linear_pred_mae} 与 JSON 不一致",
    )
    for seed in mlp["seeds"]:
        value = _prediction_mae(PREDICTIONS_DIR / f"mlp_seed{seed}_test.parquet")
        expected = mlp["per_seed"][str(seed)]["test"]["mae"]
        _check(np.isclose(value, expected, rtol=0, atol=1e-9), f"MLP seed {seed} 预测 MAE 不一致")

    comparison = pd.read_csv(METRICS_DIR / "final_model_comparison.csv").set_index("model")
    _check(
        np.isclose(comparison.loc["material", "test_mae_cp"], material_test["mae"], atol=1e-9),
        "final_model_comparison 材料 MAE 不一致",
    )
    _check(
        np.isclose(comparison.loc["linear", "test_mae_cp"], linear_test["mae"], atol=1e-9),
        "final_model_comparison 线性 MAE 不一致",
    )
    _check(
        np.isclose(comparison.loc["mlp", "test_mae_cp"], aggregate["test_mae_mean"], atol=1e-9),
        "final_model_comparison MLP MAE 不一致",
    )

    improvement_linear = (linear_test["mae"] - aggregate["test_mae_mean"]) / linear_test["mae"] * 100
    improvement_material = (
        (material_test["mae"] - aggregate["test_mae_mean"]) / material_test["mae"] * 100
    )
    linear_vs_material = (material_test["mae"] - linear_test["mae"]) / material_test["mae"] * 100

    worst = pd.read_csv(METRICS_DIR / "mlp_worst_cases.csv")
    worst_max = float(worst["abs_error"].max())

    cnn_summary_path = PROJECT_ROOT / "results" / "cnn" / "summary.json"
    cnn: dict | None = None
    if cnn_summary_path.exists():
        cnn = json.loads(cnn_summary_path.read_text(encoding="utf-8"))["aggregate"]
        _check(
            np.isclose(cnn["A"]["all_mae_cp_mean"], cnn["B"]["all_mae_cp_mean"], atol=1e-9),
            "CNN A/B 闸门不一致：两个结构应构造恒等",
        )
        _check(
            np.isclose(
                cnn["C"]["delta_vs_A_percent"],
                (cnn["C"]["all_mae_cp_mean"] - cnn["A"]["all_mae_cp_mean"])
                / cnn["A"]["all_mae_cp_mean"]
                * 100.0,
                atol=1e-6,
            ),
            "CNN C 相对 A 的降幅与 MAE 不一致",
        )

    lines: list[str] = []
    add = lines.append
    add("# 最终数字对账表")
    add("")
    add("> 由 `scripts/check_report_numbers.py` 从 JSON/CSV/预测重算生成；报告中的数字以此为准。")
    add("")
    add("## 1. 三模型 test 指标（n=86,561）")
    add("")
    add("| 模型 | MAE (cp) | RMSE (cp) | Spearman | MAE std (cp) |")
    add("|---|---:|---:|---:|---:|")
    add(
        f"| 材料基线 | {material_test['mae']:.4f} | {material_test['rmse']:.4f} | "
        f"{material_test['spearman']:.4f} | — |"
    )
    add(
        f"| 岭回归 | {linear_test['mae']:.4f} | {linear_test['rmse']:.4f} | "
        f"{linear_test['spearman']:.4f} | — |"
    )
    add(
        f"| MLP（3 seed） | {aggregate['test_mae_mean']:.4f} | {aggregate['test_rmse_mean']:.4f} | "
        f"{aggregate['test_spearman_mean']:.4f} | {aggregate['test_mae_std']:.4f} |"
    )
    add("")
    add(f"- 线性相对材料：MAE 降低 {linear_vs_material:.2f}%")
    add(f"- MLP 相对线性：MAE 降低 {improvement_linear:.2f}%")
    add(f"- MLP 相对材料：MAE 降低 {improvement_material:.2f}%")
    add("")

    add("## 2. MLP 3 seed 明细")
    add("")
    add("| seed | test MAE | test RMSE | test Spearman | epochs | best epoch |")
    add("|---:|---:|---:|---:|---:|---:|")
    for seed in mlp["seeds"]:
        row = mlp["per_seed"][str(seed)]
        add(
            f"| {seed} | {row['test']['mae']:.4f} | {row['test']['rmse']:.4f} | "
            f"{row['test']['spearman']:.4f} | {row['epochs']} | {row['best_epoch']} |"
        )
    add("")
    add(
        f"- mean ± std（ddof=1）：MAE {aggregate['test_mae_mean']:.4f} ± "
        f"{aggregate['test_mae_std']:.4f}；RMSE {aggregate['test_rmse_mean']:.4f} ± "
        f"{aggregate['test_rmse_std']:.4f}；Spearman {aggregate['test_spearman_mean']:.4f} ± "
        f"{aggregate['test_spearman_std']:.6f}"
    )
    add("")

    add("## 3. 线性 λ 网格（验证集）")
    add("")
    add("| λ | val MAE (cp) | 状态 |")
    add("|---:|---:|---|")
    for row in linear["lambda_grid"]:
        value = "—" if row["val_mae_cp"] is None else f"{row['val_mae_cp']:.4f}"
        add(f"| {row['lambda']:g} | {value} | {row['status']} |")
    add("")

    add("## 4. MLP 误差分析（seed=1）")
    add("")
    add("### 4.1 |y_true| 分桶")
    add("")
    add("| 桶 | n | MAE (cp) |")
    add("|---|---:|---:|")
    for row in mlp["error_analysis"]["abs_true_buckets"]:
        add(f"| {row['bin']} | {row['n']:,} | {row['mae']:.4f} |")
    add("")
    add("### 4.2 局面阶段")
    add("")
    add("| 阶段 | n | MAE (cp) |")
    add("|---|---:|---:|")
    for row in mlp["error_analysis"]["phases"]:
        add(f"| {row['phase']} | {row['n']:,} | {row['mae']:.4f} |")
    add("")
    add("### 4.3 Elo 分层")
    add("")
    add("| Elo | n | MAE (cp) |")
    add("|---|---:|---:|")
    for row in mlp["error_analysis"]["elo_buckets"]:
        add(f"| {row['elo']} | {row['n']:,} | {row['mae']:.4f} |")
    add("")
    add(f"- 最差 20 例最大绝对误差：**{worst_max:.4f} cp**")
    add("")

    add("## 5. CNN 空间编码对照（附加实验，test n=86,561）")
    add("")
    if cnn is None:
        add("> 未生成：缺少 `results/cnn/summary.json`。")
        add("")
    else:
        add("| 格 | 结构 | 参数量 | test MAE (cp) | 未见输入 MAE (cp) | 相对 A |")
        add("|---|---|---:|---:|---:|---:|")
        for key in ("A", "B", "C", "D", "E"):
            entry = cnn[key]
            delta = "—" if key == "A" else f"{entry['delta_vs_A_percent']:+.2f}%"
            add(
                f"| {key} | {entry['model']} | {entry['params']:,} | "
                f"{entry['all_mae_cp_mean']:.2f} ± {entry['all_mae_cp_std']:.2f} | "
                f"{entry['unseen_train_mae_cp_mean']:.2f} | {delta} |"
            )
        add("")
        add(
            "- 同一 772 维输入、同一对局切分，只改空间排布与结构；torch + Adam 1e-3，"
            "每个数字为 3 seed 均值 ± 样本标准差（ddof=1）。"
        )
        add(
            f"- C 相对 A：MAE {cnn['C']['delta_vs_A_cp']:+.2f} cp"
            f"（{cnn['C']['delta_vs_A_percent']:+.2f}%），参数量 {cnn['C']['params']:,}"
            f"（A 的 {cnn['C']['params'] / cnn['A']['params']:.2f}×）。"
        )
        add(
            "- A/B 为构造恒等（772 = 768 平面 + 4 易位位已按平面序展平），"
            "故 A 与 B 数字逐位相同，仅用于证明 reshape 往返无损。"
        )
        add(
            "- 口径提醒：A 的 "
            f"{cnn['A']['all_mae_cp_mean']:.2f} 与第 1 节手写 MLP 的 "
            f"{aggregate['test_mae_mean']:.2f} 不可直接对比"
            "（torch/Adam 同框架重训 vs numpy/SGD），跨阶段比较请各自引用本阶段基线。"
        )
        add("")

    add("## 6. 对账检查")
    add("")
    add("- 三个主指标与 JSON 一致：通过")
    add("- MLP mean±std 由 per-seed 重算（ddof=1）：通过")
    add("- 线性/MLP 预测 parquet 重算 MAE 与 JSON 一致：通过")
    add("- CSV 汇总与 JSON 一致：通过")
    if cnn is not None:
        add(
            f"- CNN 汇总与 `results/cnn/summary.json` 一致（C {cnn['C']['all_mae_cp_mean']:.2f} cp）：通过"
        )
    add("- `mlp.json` `git_dirty=false`：通过")
    add("")

    out = METRICS_DIR / "final_numbers.md"
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")

    if REPORT_PATH.exists():
        report = REPORT_PATH.read_text(encoding="utf-8")
        required = [
            f"{material_test['mae']:.2f}",
            f"{linear_test['mae']:.2f}",
            f"{aggregate['test_mae_mean']:.2f} ± {aggregate['test_mae_std']:.2f}",
        ]
        for token in required:
            _check(token in report, f"报告缺少关键数字：{token}")

    print(f"wrote {out}")
    print(f"material={material_test['mae']:.4f} linear={linear_test['mae']:.4f} "
          f"mlp={aggregate['test_mae_mean']:.4f}±{aggregate['test_mae_std']:.4f}")
    print(f"linear improvement vs material={linear_vs_material:.2f}%")
    print(f"mlp improvement vs linear={improvement_linear:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
