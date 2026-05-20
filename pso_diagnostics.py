# -*- coding: utf-8 -*-
"""
pso_diagnostics.py — PSO 邊界／速度／軌跡診斷
==========================================

【本檔用途】
  在與 pso_core 相同之 PSO 動力學下，額外記錄每步：
  出界比例、貼邊比例、速度範數、全粒子位置歷史等，
  供判斷「撞邊是否頻繁」「gBest 已停滯但粒子仍觸邊」等現象。

【執行方式】
  python pso_diagnostics.py

【輸出目錄】 output/
  diagnostics_boundary_velocity.png — 邊界事件 + 速度範數（三子圖）
  diagnostics_gbest_vs_boundary.png — gBest f 與出界／貼邊比例對照
  diagnostics_trajectories_xy.png — 全粒子 xy 軌跡 + gBest 軌跡
  diagnostics_summary.txt — 數值摘要（平均撞邊率等）

【依賴】
  pso_core.py（PSOConfig、objective；邏輯與 run_pso 對齊，本檔為 run_pso_trace）

【與 pso_main 之差異】
  pso_main 只保留收斂曲線與最終解；本檔用於報告「邊界行為」分析章節。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

from pso_core import PSOConfig, compute_pso_coefficients, objective

# 圖表中文標籤（Windows 常用微軟正黑體）
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

Bounds = tuple[tuple[float, float], tuple[float, float]]
DEFAULT_BOUNDS: Bounds = ((-1.5, 4.0), (-3.0, 4.0))


@dataclass
class TraceResult:
    """
    run_pso_trace 之完整軌跡與每步診斷統計。

    欄位
    ----
    pos_history : (T+1, N, 2)
        每步迭代結束後所有粒子之 (x,y)；索引 0 為初始。
    history_f : (T+1,)
        best-so-far gBest 適應值（單調，與 pso_core 一致）。
    gbest_f_current : (T+1,)
        每步結束時「當下」gBest 的 f（用於判斷該步是否有刷新最佳）。
    gbest_xy_history : (T+1, 2)
        每步 gBest 座標軌跡。
    frac_oob_particles : (T,)
        該步 clip 前，至少一維出界之粒子佔比。
    oob_dim_events : (T,)
        該步出界「維度」次數（每粒子每維最多計 1，單步上限 2N）。
    frac_on_boundary : (T,)
        clip 後落在邊界容差內之粒子佔比。
    v_norm_mean, v_norm_p95, v_norm_max : (T,)
        該步速度向量 2-範數之平均、p95、最大值（已過 vmax clip）。
    """

    pos_history: np.ndarray
    history_f: np.ndarray
    gbest_f_current: np.ndarray
    gbest_xy_history: np.ndarray
    frac_oob_particles: np.ndarray
    oob_dim_events: np.ndarray
    frac_on_boundary: np.ndarray
    v_norm_mean: np.ndarray
    v_norm_p95: np.ndarray
    v_norm_max: np.ndarray


def _boundary_tol(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """
    判斷粒子是否「貼邊」之各維容差（與變數範圍成比例）。

    參數
    ----
    low, high : ndarray, shape (2,)
        各維下界、上界。

    回傳
    ----
    ndarray
        各維 |x - L| 或 |x - U| 小於此值則視為貼邊。
    """
    span = high - low
    return np.maximum(1e-9, 1e-6 * span)


def run_pso_trace(
    bounds: Bounds,
    cfg: PSOConfig,
    fitness: Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    tol_scale: float = 1e-6,
) -> TraceResult:
    """
    執行 PSO 並記錄診斷用軌跡（動力學同 pso_core.run_pso：clipping + vmax）。

    與 run_pso 之差異：每步在 clip 前後統計出界／貼邊，並保存全粒子位置歷史。

    參數
    ----
    bounds : Bounds
        搜尋上下界。
    cfg : PSOConfig
        粒子數、w、c1、c2、種子等。
    tol_scale : float
        貼邊判定容差 = tol_scale × 各維範圍寬度。

    回傳
    ----
    TraceResult
        供繪圖與 write_summary 使用。
    """
    if fitness is None:
        fitness = objective
    rng = np.random.default_rng(cfg.seed)
    (x_lo, x_hi), (y_lo, y_hi) = bounds
    low = np.array([x_lo, y_lo], dtype=float)
    high = np.array([x_hi, y_hi], dtype=float)
    span = high - low
    vmax = cfg.vmax_scale * span
    btol = np.maximum(1e-12, tol_scale * span)

    n = cfg.n_particles
    T = cfg.max_iters

    pos = rng.uniform(low, high, size=(n, 2))
    vel = rng.uniform(-1.0, 1.0, size=(n, 2)) * (0.5 * span)

    pbest = pos.copy()
    pbest_f = fitness(pbest)
    gi = int(np.argmin(pbest_f))
    gbest = pbest[gi].copy()
    gbest_f = float(pbest_f[gi])

    pos_history = np.zeros((T + 1, n, 2), dtype=float)
    gbest_xy_history = np.zeros((T + 1, 2), dtype=float)
    history_f = np.zeros(T + 1, dtype=float)
    gbest_f_cur = np.zeros(T + 1, dtype=float)

    frac_oob = np.zeros(T, dtype=float)
    oob_dim_events = np.zeros(T, dtype=int)
    frac_on_b = np.zeros(T, dtype=float)
    v_mean = np.zeros(T, dtype=float)
    v_p95 = np.zeros(T, dtype=float)
    v_max_arr = np.zeros(T, dtype=float)

    pos_history[0] = pos.copy()
    gbest_xy_history[0] = gbest.copy()
    history_f[0] = gbest_f
    gbest_f_cur[0] = gbest_f

    for t in range(T):
        w, c1, c2 = compute_pso_coefficients(cfg, t, pbest_f)

        r1 = rng.random((n, 2))
        r2 = rng.random((n, 2))
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        vel = np.clip(vel, -vmax, vmax)

        vnorm = np.linalg.norm(vel, axis=1)
        v_mean[t] = float(vnorm.mean())
        v_p95[t] = float(np.percentile(vnorm, 95))
        v_max_arr[t] = float(vnorm.max())

        pos_new = pos + vel
        # --- 診斷：clip 前是否出界 ---
        oob_mask = np.any((pos_new < low) | (pos_new > high), axis=1)
        frac_oob[t] = float(np.mean(oob_mask))
        oob_dim_events[t] = int(np.sum((pos_new < low) | (pos_new > high)))

        pos = np.clip(pos_new, low, high)

        # --- 診斷：clip 後是否貼在邊界上 ---
        on_b = np.zeros(n, dtype=bool)
        for d in range(2):
            on_b |= np.abs(pos[:, d] - low[d]) <= btol[d]
            on_b |= np.abs(pos[:, d] - high[d]) <= btol[d]
        frac_on_b[t] = float(np.mean(on_b))

        fit = fitness(pos)
        improved = fit < pbest_f
        pbest[improved] = pos[improved]
        pbest_f[improved] = fit[improved]
        gi = int(np.argmin(pbest_f))
        if float(pbest_f[gi]) < gbest_f:
            gbest_f = float(pbest_f[gi])
            gbest = pbest[gi].copy()

        pos_history[t + 1] = pos.copy()
        gbest_xy_history[t + 1] = gbest.copy()
        history_f[t + 1] = min(history_f[t], gbest_f)
        gbest_f_cur[t + 1] = gbest_f

    return TraceResult(
        pos_history=pos_history,
        history_f=history_f,
        gbest_f_current=gbest_f_cur,
        gbest_xy_history=gbest_xy_history,
        frac_oob_particles=frac_oob,
        oob_dim_events=oob_dim_events,
        frac_on_boundary=frac_on_b,
        v_norm_mean=v_mean,
        v_norm_p95=v_p95,
        v_norm_max=v_max_arr,
    )


def plot_boundary_velocity(tr: TraceResult, out: Path, title: str) -> None:
    """
    三子圖：出界／貼邊比例、出界維度次數、速度範數統計。

    參數
    ----
    tr : TraceResult
    out : Path
        輸出 PNG 路徑。
    title : str
        圖表標題前綴。
    """
    it = np.arange(len(tr.frac_oob_particles))
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    axes[0].plot(it, tr.frac_oob_particles, label="至少一維出界粒子比例（clip 前）", color="C0")
    axes[0].plot(it, tr.frac_on_boundary, label="貼邊粒子比例（clip 後）", color="C1", alpha=0.85)
    axes[0].set_ylabel("比例 [0,1]")
    axes[0].set_title(title + " — 邊界事件")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(-0.05, 1.05)

    axes[1].plot(it, tr.oob_dim_events, color="C2", lw=1.2)
    axes[1].set_ylabel("出界維度次數\n(每迭代)")
    axes[1].set_title("出界「維度」累計（單步最多 2N）")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(it, tr.v_norm_mean, label="||v|| 平均", color="C3")
    axes[2].plot(it, tr.v_norm_p95, label="||v|| p95", color="C4", alpha=0.9)
    axes[2].plot(it, tr.v_norm_max, label="||v|| max", color="C5", alpha=0.6)
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("速度範數")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()


def plot_gbest_vs_boundary(tr: TraceResult, out: Path, title: str) -> None:
    """
    雙 Y 軸：gBest 收斂曲線 vs 出界／貼邊比例（判斷是否「出界多但 f 不動」）。

    參數
    ----
    tr, out, title : 同上。
    """
    it = np.arange(len(tr.frac_oob_particles))
    fig, ax1 = plt.subplots(figsize=(9, 4.5))

    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("gBest f (best-so-far)", color="C0")
    ax1.plot(it + 1, tr.history_f[1:], color="C0", lw=1.4, label="gBest f")
    ax1.tick_params(axis="y", labelcolor="C0")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.set_ylabel("撞邊／出界比例", color="C1")
    ax2.plot(it, tr.frac_oob_particles, color="C1", alpha=0.65, lw=1, label="出界粒子比例")
    ax2.plot(it, tr.frac_on_boundary, color="C2", alpha=0.65, lw=1, label="貼邊比例")
    ax2.tick_params(axis="y", labelcolor="C1")
    ax2.set_ylim(-0.05, 1.05)

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="center right", fontsize=8)

    plt.title(title + " — gBest 與邊界事件對照（判斷是否「出界多但 f 不動」）")
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()


def plot_trajectories_xy(
    tr: TraceResult,
    bounds: Bounds,
    out: Path,
    title: str,
    *,
    max_particles_plot: int | None = None,
) -> None:
    """
    在 xy 平面上繪製各粒子軌跡與 gBest 軌跡，灰虛線為可行域邊界。

    參數
    ----
    max_particles_plot : int | None
        若指定，只畫前 k 條軌跡（粒子很多時可加速）。
    """
    (x_lo, x_hi), (y_lo, y_hi) = bounds

    fig, ax = plt.subplots(figsize=(8, 7))
    H = tr.pos_history.shape[1]
    idx = np.arange(H) if max_particles_plot is None else np.arange(min(H, max_particles_plot))

    try:
        cmap = plt.colormaps["tab20"]
    except AttributeError:
        cmap = plt.cm.get_cmap("tab20")
    for j, i in enumerate(idx):
        c = (j % 20) / 19.0 if len(idx) > 1 else 0.0
        col = cmap(c)
        xs = tr.pos_history[:, i, 0]
        ys = tr.pos_history[:, i, 1]
        ax.plot(xs, ys, "-", color=col, alpha=0.35, lw=0.9)
        ax.scatter(xs[0], ys[0], s=12, color=col, marker="o", zorder=3)
        ax.scatter(xs[-1], ys[-1], s=18, color=col, marker="s", zorder=3)

    gx = tr.gbest_xy_history[:, 0]
    gy = tr.gbest_xy_history[:, 1]
    ax.plot(gx, gy, "k-", lw=1.2, alpha=0.85, label="gBest 軌跡")
    ax.scatter(gx[-1], gy[-1], c="red", s=120, marker="*", zorder=6, edgecolors="w", label="最終 gBest")

    ax.axvline(x_lo, color="gray", ls="--", lw=0.8)
    ax.axvline(x_hi, color="gray", ls="--", lw=0.8)
    ax.axhline(y_lo, color="gray", ls="--", lw=0.8)
    ax.axhline(y_hi, color="gray", ls="--", lw=0.8)
    ax.set_xlim(x_lo - 0.1 * (x_hi - x_lo), x_hi + 0.1 * (x_hi - x_lo))
    ax.set_ylim(y_lo - 0.1 * (y_hi - y_lo), y_hi + 0.1 * (y_hi - y_lo))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title + " — 粒子位置歷史（線=軌跡，圓=起點，方=終點）")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out, dpi=170)
    plt.close()


def write_summary(tr: TraceResult, bounds: Bounds, cfg: PSOConfig, path: Path, title: str) -> None:
    """
    將整次 run 之平均撞邊率、速度統計、gBest 與邊界關係等寫入文字檔。

    參數
    ----
    path : Path
        通常為 output/diagnostics_summary.txt。
    """
    imp = np.maximum(0.0, tr.gbest_f_current[:-1] - tr.gbest_f_current[1:])
    stagnant = (imp < 1e-12).astype(float)
    high_oob = tr.frac_oob_particles > 0.1

    lines = [
        title,
        "",
        f"粒子數 N={cfg.n_particles}, 迭代 T={cfg.max_iters}, seed={cfg.seed}",
        f"邊界: x∈{bounds[0]}, y∈{bounds[1]}, vmax_scale={cfg.vmax_scale}",
        "",
        "【邊界／出界】",
        f"  平均每步「至少一維出界」粒子比例: {tr.frac_oob_particles.mean():.4f}",
        f"  平均每步出界維度事件數: {tr.oob_dim_events.mean():.2f} (單步最大 {2*cfg.n_particles})",
        f"  平均每步貼邊粒子比例 (clip 後): {tr.frac_on_boundary.mean():.4f}",
        f"  最大單步貼邊比例: {tr.frac_on_boundary.max():.4f}",
        "",
        "【速度範數 ||v||（已做 vmax clip 後、用於位移）】",
        f"  全迭代平均之「每步平均」: {tr.v_norm_mean.mean():.6f}",
        f"  全迭代平均之 p95: {tr.v_norm_p95.mean():.6f}",
        f"  全迭代 max 的最大值: {tr.v_norm_max.max():.6f}",
        "",
        "【gBest 改善 vs 高出界】（以每步結束時之 gBest f 與前一步比較）",
        f"  該步 gBest f 未嚴格下降的步數比例: {stagnant.mean():.4f}",
        f"  「高出界(>0.1)且該步 gBest 未下降」佔步數比例: {np.mean(high_oob & (imp < 1e-12)):.4f}",
        "  （後者比例高 → 較像「邊界附近活動多但全域最佳沒再進步」，需搭配圖判讀）",
        "  註：PSO 多數迭代本來就不會更新 gBest，故「未嚴格下降」比例通常很高；",
        "      應與「高出界且無下降」一併解讀，並對照 gBest vs 邊界事件圖。",
        "",
        "【解是否貼邊（最終 gBest）】",
    ]
    gx, gy = tr.gbest_xy_history[-1]
    x_lo, x_hi = bounds[0]
    y_lo, y_hi = bounds[1]
    span = np.array([x_hi - x_lo, y_hi - y_lo])
    tol = np.maximum(1e-9, 1e-4 * span)
    dist = np.array(
        [
            min(gx - x_lo, x_hi - gx),
            min(gy - y_lo, y_hi - gy),
        ]
    )
    lines.append(f"  gBest=({gx:.6f}, {gy:.6f}), 到最近邊界距離 (x維,y維): {dist[0]:.6e}, {dist[1]:.6e}")
    lines.append(f"  若距離 < tol≈{tol[0]:.2e} 則視為貼該邊。")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """
    預設對 Exp1 參數跑 trace，輸出三張診斷圖與 summary.txt。
    若要改實驗，請修改下方 cfg 與 title。
    """
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    bounds = DEFAULT_BOUNDS
    cfg = PSOConfig(20, 250, 2.0, 2.0, w_fixed=0.9, seed=42)
    title = "Exp1 (clipping) 診斷"

    tr = run_pso_trace(bounds, cfg)

    plot_boundary_velocity(tr, out_dir / "diagnostics_boundary_velocity.png", title)
    plot_gbest_vs_boundary(tr, out_dir / "diagnostics_gbest_vs_boundary.png", title)
    plot_trajectories_xy(tr, bounds, out_dir / "diagnostics_trajectories_xy.png", title)

    write_summary(tr, bounds, cfg, out_dir / "diagnostics_summary.txt", title)

    print("診斷完成。輸出：")
    for p in sorted(out_dir.glob("diagnostics_*")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
