# -*- coding: utf-8 -*-
"""
pso_main.py — 考試「參數實驗」與報告用圖之主程式
==============================================

【本檔用途】
  執行 Exp1／Exp2／Exp3 三組 PSO，輸出收斂曲線、目標函數 3D／等高線圖，
  並在終端機列印最佳解與 Exp1 多 seed 穩定性統計。

【執行方式】
  python pso_main.py

【輸出目錄】 output/
  convergence_exp123.png — 三組 gBest 收斂曲線（同圖）
  surface3d_best.png     — f(x,y) 曲面 + gBest（預設 Exp2）
  contour_best.png       — 等高線 + gBest

【依賴】
  pso_core.py（run_pso、PSOConfig、objective）

【邊界／軌跡診斷】
  另執行：python pso_diagnostics.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # 註冊 3D 投影

from pso_core import PSOConfig, objective, run_pso

# 與考題／GA 作業相同之搜尋範圍
BOUNDS = ((-1.5, 4.0), (-3.0, 4.0))
MAX_ITERS = 250
SEED = 42
OUT = Path(__file__).resolve().parent / "output"


def experiment_specs() -> list[tuple[str, PSOConfig]]:
    """
    定義考試「四、參數調整實驗」之三組設定。

    回傳
    ----
    list of (實驗名稱, PSOConfig)
        Exp1：N=20, w=0.9 固定, c1=c2=2.0
        Exp2：N=30, w=0.7 固定, c1=c2=1.5
        Exp3：N=50, w 由 0.9 線性遞減至 0.4, c1=c2=2.0
    """
    return [
        ("Exp1", PSOConfig(20, MAX_ITERS, 2.0, 2.0, w_fixed=0.9, seed=SEED)),
        ("Exp2", PSOConfig(30, MAX_ITERS, 1.5, 1.5, w_fixed=0.7, seed=SEED)),
        (
            "Exp3",
            PSOConfig(
                50,
                MAX_ITERS,
                2.0,
                2.0,
                w_schedule="linear_decay",
                w_start=0.9,
                w_end=0.4,
                seed=SEED,
            ),
        ),
    ]


def plot_convergence(results: list[tuple[str, np.ndarray]]) -> None:
    """
    繪製多組實驗之 gBest 收斂曲線（iteration vs best-so-far f）。

    參數
    ----
    results : list of (標籤, history_f)
        history_f 長度為 T+1，含第 0 點（初始）。

    輸出
    ----
    output/convergence_exp123.png
    """
    plt.figure(figsize=(8, 5))
    for name, hist in results:
        it = np.arange(len(hist))
        plt.plot(it, hist, label=name, linewidth=1.5)
    plt.xlabel("Iteration")
    plt.ylabel("Best-so-far gBest fitness")
    plt.title("PSO convergence (three experiments, same seed)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "convergence_exp123.png", dpi=160)
    plt.close()


def plot_surface_and_contour(gbest: np.ndarray) -> None:
    """
    繪製 f(x,y) 之 3D 曲面與等高線，並標示 gBest 位置。

    參數
    ----
    gbest : ndarray, shape (2,)
        用於標記紅色最佳點的 (x, y)；本專案預設取 Exp2 之 gBest。

    輸出
    ----
    output/surface3d_best.png
    output/contour_best.png
    """
    x_lo, x_hi = BOUNDS[0]
    y_lo, y_hi = BOUNDS[1]
    gx = np.linspace(x_lo, x_hi, 160)
    gy = np.linspace(y_lo, y_hi, 160)
    X, Y = np.meshgrid(gx, gy)
    Z = objective(np.stack([X, Y], axis=-1))

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.85, linewidth=0, antialiased=True)
    ax.scatter(
        [gbest[0]],
        [gbest[1]],
        [objective(gbest.reshape(1, 2))[0]],
        color="red",
        s=60,
        depthshade=False,
        label="gBest",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("f")
    ax.set_title("f(x,y) surface + gBest (Exp2)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "surface3d_best.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 6))
    cs = plt.contourf(X, Y, Z, levels=40, cmap="viridis")
    plt.colorbar(cs, label="f")
    plt.contour(X, Y, Z, levels=12, colors="k", linewidths=0.3, alpha=0.4)
    plt.scatter(gbest[0], gbest[1], c="red", s=80, marker="*", edgecolors="w", zorder=5, label="gBest")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Contour + gBest")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "contour_best.png", dpi=160)
    plt.close()


def stability_exp1() -> tuple[float, float]:
    """
    評估 Exp1 參數下之穩定性：固定參數、種子 0～9 各跑一次。

    回傳
    ----
    (mean_f, std_f) : tuple[float, float]
        十次最佳 f 之平均與標準差（越小越好之問題，看 f 分散程度）。
    """
    vals = []
    for s in range(10):
        cfg = PSOConfig(20, MAX_ITERS, 2.0, 2.0, w_fixed=0.9, seed=s)
        r = run_pso(BOUNDS, objective, cfg)
        vals.append(r.gbest_f)
    arr = np.array(vals, dtype=float)
    return float(arr.mean()), float(arr.std())


def main() -> None:
    """
    主流程：跑三組實驗 → 繪圖 → 列印數值結果 → 跑 Exp1 穩定性統計。
    """
    OUT.mkdir(parents=True, exist_ok=True)

    curves: list[tuple[str, np.ndarray]] = []
    rows = []
    best_for_plot = None

    for name, cfg in experiment_specs():
        res = run_pso(BOUNDS, objective, cfg)
        curves.append((name, res.history_f))
        rows.append((name, res.gbest[0], res.gbest[1], res.gbest_f, cfg.n_particles))
        if name == "Exp2":
            best_for_plot = res.gbest.copy()

    if best_for_plot is None:
        best_for_plot = np.array([rows[-1][1], rows[-1][2]], dtype=float)

    plot_convergence(curves)
    plot_surface_and_contour(best_for_plot)

    print("=== PSO 實驗結果（對應考試參數表）===")
    print(f"迭代次數 T = {MAX_ITERS}，種子 = {SEED}，邊界 clipping，vmax = 0.5 × 範圍寬度\n")
    for name, xb, yb, fb, n in rows:
        print(f"{name}: N={n}, gBest x={xb:.6f}, y={yb:.6f}, f_min={fb:.8f}")

    m, sd = stability_exp1()
    print(f"\nExp1 穩定性（seed 0–9 最佳 f）：mean={m:.8f}, std={sd:.8e}")
    print(f"\n圖檔已寫入：{OUT}")


if __name__ == "__main__":
    main()
