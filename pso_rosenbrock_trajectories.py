# -*- coding: utf-8 -*-
"""
Rosenbrock 參數軌跡比較 — 與評分重點 / 分組實驗相同參數

執行：
  python pso_rosenbrock_trajectories.py
  python pso_rosenbrock_trajectories.py --iters 350 --seed 42

輸出：output/experiments/rosenbrock/trajectories/
  trajectories_w_panel.png           — [w-大]/[w-小]/[w-t/T]
  trajectories_c1c2_panel.png        — 分組三條（含平衡）
  trajectories_N_panel.png           — [N-少]/[N-多]
  trajectories_grading_panel.png     — 評分七組 2×4 總覽
  trajectory_<標籤>.png              — 各組等高線 + 粒子 + gBest
  trajectory_gbest_steps_<標籤>.png  — gBest 步進箭頭
  trajectory_metrics.txt
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from benchmarks import get_benchmark
from pso_diagnostics import TraceResult, run_pso_trace
from pso_experiments import (
    BASE_SEED,
    ExperimentSpec,
    build_experiment_suite,
    build_grading_focus_specs,
    format_cfg_legend,
)

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent / "output" / "experiments" / "rosenbrock" / "trajectories"


def rosenbrock_valley_curve(x: np.ndarray) -> np.ndarray:
    """經典 Rosenbrock 谷底參考線：y = x^2。"""
    return x**2


def gbest_path_metrics(gpath: np.ndarray) -> dict[str, float]:
    steps = np.diff(gpath, axis=0)
    path_len = float(np.sum(np.linalg.norm(steps, axis=1)))
    straight = float(np.linalg.norm(gpath[-1] - gpath[0]))
    tort = path_len / straight if straight > 1e-12 else path_len
    x = gpath[:, 0]
    off = np.abs(gpath[:, 1] - rosenbrock_valley_curve(x))
    return {
        "path_length": path_len,
        "straight_dist": straight,
        "tortuosity": tort,
        "mean_valley_offset": float(np.mean(off)),
        "max_valley_offset": float(np.max(off)),
    }


def _contour_background(ax, bench, levels: int = 40) -> None:
    (x_lo, x_hi), (y_lo, y_hi) = bench.bounds
    gx = np.linspace(x_lo, x_hi, 180)
    gy = np.linspace(y_lo, y_hi, 180)
    X, Y = np.meshgrid(gx, gy)
    Z = bench.fitness(np.stack([X, Y], axis=-1))
    ax.contourf(X, Y, Z, levels=levels, cmap="viridis", alpha=0.92)
    ax.contour(X, Y, Z, levels=14, colors="k", linewidths=0.25, alpha=0.35)
    xs = np.linspace(x_lo, x_hi, 200)
    ax.plot(xs, rosenbrock_valley_curve(xs), "w--", lw=1.2, alpha=0.85, label="谷底參考 y=x^2")
    ax.scatter([1.0], [1.0], c="lime", s=50, marker="x", linewidths=2, zorder=8, label="理論最優 (1,1)")


def plot_trajectory_on_contour(
    tr: TraceResult,
    bench,
    title: str,
    out: Path,
    *,
    max_particles: int = 25,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 7))
    _contour_background(ax, bench)

    n = tr.pos_history.shape[1]
    idx = np.arange(min(n, max_particles))
    for i in idx:
        ax.plot(
            tr.pos_history[:, i, 0],
            tr.pos_history[:, i, 1],
            color="white",
            alpha=0.22,
            lw=0.7,
            zorder=2,
        )

    gpath = tr.gbest_xy_history
    T = len(gpath)
    points = gpath.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = Normalize(0, T - 1)
    lc = LineCollection(segments, cmap="plasma", norm=norm, linewidths=2.5, zorder=5)
    lc.set_array(np.arange(T - 1))
    ax.add_collection(lc)
    ax.scatter(gpath[0, 0], gpath[0, 1], c="cyan", s=40, edgecolors="k", zorder=6, label="gBest 起點")
    ax.scatter(gpath[-1, 0], gpath[-1, 1], c="red", s=100, marker="*", edgecolors="w", zorder=7, label="gBest 終點")
    cbar = fig.colorbar(lc, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("gBest 路徑時間 (iteration)")

    (x_lo, x_hi), (y_lo, y_hi) = bench.bounds
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title + "\n白線=粒子軌跡；彩色粗線=gBest（紫→黃=時間）", fontsize=10)
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def plot_gbest_step_arrows(
    tr: TraceResult,
    bench,
    title: str,
    out: Path,
    *,
    arrow_stride: int = 3,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 7))
    _contour_background(ax, bench)

    gpath = tr.gbest_xy_history
    steps = np.diff(gpath, axis=0)
    m = len(steps)
    ix = np.arange(0, m, arrow_stride)
    ax.quiver(
        gpath[ix, 0],
        gpath[ix, 1],
        steps[ix, 0],
        steps[ix, 1],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="red",
        alpha=0.85,
        width=0.004,
        zorder=6,
    )
    ax.plot(gpath[:, 0], gpath[:, 1], "k-", lw=0.8, alpha=0.5, zorder=4)

    (x_lo, x_hi), (y_lo, y_hi) = bench.bounds
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title + f"\n紅箭頭=gBest 每 {arrow_stride} 步位移", fontsize=10)
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def plot_panel(
    traces: list[tuple[str, TraceResult]],
    bench,
    suptitle: str,
    out: Path,
    *,
    ncols: int | None = None,
) -> None:
    n = len(traces)
    ncol = ncols if ncols is not None else n
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 5 * nrow))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat[n:]:
        ax.set_visible(False)

    for ax, (title, tr) in zip(axes_flat, traces):
        _contour_background(ax, bench, levels=30)
        gpath = tr.gbest_xy_history
        ax.plot(gpath[:, 0], gpath[:, 1], "r-", lw=1.8, alpha=0.9, zorder=5)
        ax.scatter(gpath[0, 0], gpath[0, 1], c="cyan", s=25, zorder=6)
        ax.scatter(gpath[-1, 0], gpath[-1, 1], c="red", s=60, marker="*", zorder=6)
        for i in range(min(12, tr.pos_history.shape[1])):
            ax.plot(
                tr.pos_history[:, i, 0],
                tr.pos_history[:, i, 1],
                color="white",
                alpha=0.2,
                lw=0.5,
            )
        (x_lo, x_hi), (y_lo, y_hi) = bench.bounds
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=7)
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def safe_filename(label: str) -> str:
    s = re.sub(r"[^\w\u4e00-\u9fff=-]+", "_", label)
    return s.strip("_")[:80]


def run_trace_for_spec(bench, spec: ExperimentSpec) -> tuple[str, TraceResult, ExperimentSpec]:
    tr = run_pso_trace(bench.bounds, spec.cfg, bench.fitness)
    leg = format_cfg_legend(spec.cfg, spec.label)
    return leg, tr, spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Rosenbrock 軌跡（現行參數）")
    parser.add_argument("--iters", type=int, default=350)
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    args = parser.parse_args()

    bench = get_benchmark("rosenbrock")
    OUT.mkdir(parents=True, exist_ok=True)

    grading_specs = build_grading_focus_specs(args.iters, args.seed)
    suite_specs = build_experiment_suite(args.iters, args.seed)

    metric_lines = [
        "Rosenbrock gBest 軌跡指標（參數與 convergence_all_key / 穩定性相同）",
        f"T={args.iters}, seed={args.seed}, vmax=0.5*range, clipping",
        "tortuosity = 路徑長/直線距離；mean_valley_offset = 平均 |y - x^2|",
        "",
    ]

    grading_traces: dict[str, list[tuple[str, TraceResult]]] = {
        "grading_w": [],
        "grading_c1c2": [],
        "grading_N": [],
    }
    suite_by_group: dict[str, list[tuple[str, TraceResult]]] = {}

    print(f"評分重點 {len(grading_specs)} 組 + 分組軌跡圖 …\n")

    for spec in grading_specs:
        leg, tr, spec = run_trace_for_spec(bench, spec)
        fname = safe_filename(spec.label)
        plot_trajectory_on_contour(tr, bench, leg, OUT / f"trajectory_{fname}.png")
        plot_gbest_step_arrows(tr, bench, leg, OUT / f"trajectory_gbest_steps_{fname}.png")
        m = gbest_path_metrics(tr.gbest_xy_history)
        metric_lines.append(f"{spec.label} | {leg}")
        metric_lines.append(
            f"  tortuosity={m['tortuosity']:.3f}, mean|y-x^2|={m['mean_valley_offset']:.4f}, "
            f"max|y-x^2|={m['max_valley_offset']:.4f}"
        )
        metric_lines.append("")
        grading_traces.setdefault(spec.group, []).append((leg, tr))
        print(f"  {spec.label}")

    # 分組 panel（與 convergence_w / c1c2 / N 三圖一致）
    for spec in suite_specs:
        if spec.group not in ("w", "c1c2", "N"):
            continue
        leg, tr, _ = run_trace_for_spec(bench, spec)
        suite_by_group.setdefault(spec.group, []).append((spec.label + "\n" + leg.split("] ", 1)[-1], tr))

    if grading_traces.get("grading_w"):
        plot_panel(
            grading_traces["grading_w"],
            bench,
            "Rosenbrock — 評分重點 w（[w-大]/[w-小]/[w-t/T]）",
            OUT / "trajectories_w_panel.png",
        )
    if suite_by_group.get("c1c2"):
        plot_panel(
            suite_by_group["c1c2"],
            bench,
            "Rosenbrock — c1/c2 分組（探索 / 利用 / 平衡）",
            OUT / "trajectories_c1c2_panel.png",
        )
    if grading_traces.get("grading_N"):
        plot_panel(
            grading_traces["grading_N"],
            bench,
            "Rosenbrock — 評分重點 N（[N-少]/[N-多]）",
            OUT / "trajectories_N_panel.png",
        )

    all_grading = (
        grading_traces.get("grading_w", [])
        + grading_traces.get("grading_c1c2", [])
        + grading_traces.get("grading_N", [])
    )
    if all_grading:
        plot_panel(
            all_grading,
            bench,
            "Rosenbrock — 評分重點七組 gBest 軌跡總覽",
            OUT / "trajectories_grading_panel.png",
            ncols=4,
        )

    metric_lines.extend(
        [
            "【如何看圖】",
            "1. trajectory_gbest_steps_*.png：箭頭左右交替 → 可能穿越狹谷；沿 y=x^2 → 沿谷前進。",
            "2. 對照 [w-大] vs [w-小]、[c1c2-探索] vs [利用]、[N-少] vs [N-多]。",
        ]
    )
    (OUT / "trajectory_metrics.txt").write_text("\n".join(metric_lines), encoding="utf-8")

    print(f"\n完成。輸出：{OUT}")


if __name__ == "__main__":
    main()
