# -*- coding: utf-8 -*-
"""
PSO 粒子移動 — 動態視覺化（matplotlib 動畫）

執行：
  python pso_animation.py
  python pso_animation.py --mode adaptive --bench rosenbrock
  python pso_animation.py --mode both --save gif

輸出：output/animations/
  <bench>_standard.gif / .mp4
  <bench>_adaptive.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from benchmarks import Benchmark, get_benchmark
from pso_core import PSOConfig, default_adaptive_config, run_pso_with_history

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent / "output" / "animations"


def standard_config(n: int, iters: int, seed: int) -> PSOConfig:
    return PSOConfig(n, iters, 2.0, 2.0, w_fixed=0.7, w_schedule="fixed", seed=seed)


def build_contour(bench: Benchmark, n_grid: int = 120):
    (x_lo, x_hi), (y_lo, y_hi) = bench.bounds
    gx = np.linspace(x_lo, x_hi, n_grid)
    gy = np.linspace(y_lo, y_hi, n_grid)
    X, Y = np.meshgrid(gx, gy)
    Z = bench.fitness(np.stack([X, Y], axis=-1))
    return X, Y, Z, (x_lo, x_hi, y_lo, y_hi)


def make_animation(
    bench: Benchmark,
    cfg: PSOConfig,
    *,
    title: str,
    out_path: Path,
    fps: int = 12,
    frame_step: int = 2,
    save_format: str = "gif",
) -> None:
    """建立並儲存粒子運動動畫。"""
    res, hist = run_pso_with_history(bench.bounds, bench.fitness, cfg)
    X, Y, Z, lims = build_contour(bench)
    x_lo, x_hi, y_lo, y_hi = lims
    gox, goy = bench.global_opt

    frames = list(range(0, len(hist.history_f), frame_step))
    if frames[-1] != len(hist.history_f) - 1:
        frames.append(len(hist.history_f) - 1)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    cf = ax.contourf(X, Y, Z, levels=35, cmap="viridis", alpha=0.9)
    ax.contour(X, Y, Z, levels=12, colors="k", linewidths=0.2, alpha=0.35)
    fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)

    particles = ax.scatter([], [], c="white", s=28, edgecolors="k", linewidths=0.3, zorder=5)
    gbest_pt = ax.scatter([], [], c="red", s=120, marker="*", edgecolors="w", zorder=6)
    gbest_trail, = ax.plot([], [], "r-", lw=1.2, alpha=0.7, zorder=4)
    ax.scatter([gox], [goy], c="lime", s=60, marker="x", linewidths=2, zorder=7)
    status = ax.set_title("", fontsize=10)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    trail_x: list[float] = []
    trail_y: list[float] = []

    def init():
        particles.set_offsets(np.empty((0, 2)))
        gbest_pt.set_offsets(np.empty((0, 2)))
        gbest_trail.set_data([], [])
        status.set_text(title)
        return particles, gbest_pt, gbest_trail, status

    def update(frame_idx: int):
        pos = hist.pos_history[frame_idx]
        gb = hist.gbest_xy_history[frame_idx]
        particles.set_offsets(pos)
        gbest_pt.set_offsets(gb.reshape(1, 2))
        trail_x.append(float(gb[0]))
        trail_y.append(float(gb[1]))
        gbest_trail.set_data(trail_x, trail_y)
        f_val = hist.history_f[frame_idx]
        if frame_idx > 0:
            ti = min(frame_idx - 1, len(hist.w_history) - 1)
            coef = (
                f"  w={hist.w_history[ti]:.3f}, "
                f"c1={hist.c1_history[ti]:.2f}, c2={hist.c2_history[ti]:.2f}"
            )
        elif cfg.w_schedule == "fixed":
            coef = f"  w={cfg.w_fixed}, c1={cfg.c1}, c2={cfg.c2}"
        else:
            coef = ""
        status.set_text(
            f"{title}\niter {frame_idx}/{cfg.max_iters}  f={f_val:.4e}{coef}"
        )
        return particles, gbest_pt, gbest_trail, status

    anim = FuncAnimation(
        fig,
        update,
        frames=frames,
        init_func=init,
        blit=False,
        interval=1000 // fps,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if save_format == "gif":
        anim.save(out_path.with_suffix(".gif"), writer=PillowWriter(fps=fps))
    else:
        try:
            anim.save(out_path.with_suffix(".mp4"), writer="ffmpeg", fps=fps)
        except Exception:
            anim.save(out_path.with_suffix(".gif"), writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"  已儲存: {out_path.with_suffix('.gif' if save_format == 'gif' else '.mp4')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PSO 粒子動態視覺化")
    parser.add_argument("--bench", default="rosenbrock")
    parser.add_argument("--mode", choices=("standard", "adaptive", "both"), default="both")
    parser.add_argument("--iters", type=int, default=200, help="動畫迭代數（可小於實驗 350 以縮短檔案）")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--step", type=int, default=2, help="每隔幾代取一幀")
    parser.add_argument("--save", choices=("gif", "mp4"), default="gif")
    args = parser.parse_args()

    bench = get_benchmark(args.bench)
    OUT.mkdir(parents=True, exist_ok=True)

    if args.mode in ("standard", "both"):
        make_animation(
            bench,
            standard_config(args.n, args.iters, args.seed),
            title=f"{bench.name} — 標準 PSO",
            out_path=OUT / f"{bench.id}_standard",
            fps=args.fps,
            frame_step=args.step,
            save_format=args.save,
        )

    if args.mode in ("adaptive", "both"):
        make_animation(
            bench,
            default_adaptive_config(args.n, args.iters, args.seed),
            title=f"{bench.name} — 自適應 PSO",
            out_path=OUT / f"{bench.id}_adaptive",
            fps=args.fps,
            frame_step=args.step,
            save_format=args.save,
        )

    print(f"\n完成。目錄: {OUT}")


if __name__ == "__main__":
    main()
