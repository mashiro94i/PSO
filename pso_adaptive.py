# -*- coding: utf-8 -*-
"""
自適應 PSO（APSO）示範 — 與標準 PSO 對照

【自適應機制】（見 pso_core.compute_pso_coefficients）
  1. 慣性權重 w：依族群 pBest 適應值之 min/avg/max 自動調整
     - 分散 → w 大（探索）；聚集 → w 小（利用）
  2. 學習因子：c1 由 2.5 線性降至 0.5；c2 由 0.5 升至 2.5

執行：
  python pso_adaptive.py
  python pso_adaptive.py --bench rosenbrock --iters 350

輸出：output/adaptive/
  convergence_compare.png
  coefficients_apso.png  — w(t)、c1(t)、c2(t) 曲線
  adaptive_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmarks import get_benchmark
from pso_core import PSOConfig, default_adaptive_config, run_pso, run_pso_with_history

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent / "output" / "adaptive"


def standard_config(n: int, iters: int, seed: int) -> PSOConfig:
    """對照組：固定 w=0.7、c1=c2=2。"""
    return PSOConfig(n, iters, 2.0, 2.0, w_fixed=0.7, w_schedule="fixed", seed=seed)


def plot_convergence_compare(
    bench_name: str,
    hist_std: np.ndarray,
    hist_apso: np.ndarray,
    out: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hist_std, label="標準 PSO (w=0.7 固定)", lw=1.8)
    ax.plot(hist_apso, label="自適應 PSO (w+c1/c2 自調)", lw=1.8)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best-so-far gBest f")
    ax.set_yscale("log")
    ax.set_title(f"{bench_name} — 標準 vs 自適應 PSO")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_coefficient_history(w: np.ndarray, c1: np.ndarray, c2: np.ndarray, out: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    it = np.arange(len(w))
    axes[0].plot(it, w, color="#1f77b4")
    axes[0].set_ylabel("w (慣性)")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(it, c1, color="#ff7f0e")
    axes[1].set_ylabel("c1 (認知)")
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(it, c2, color="#2ca02c")
    axes[2].set_ylabel("c2 (社會)")
    axes[2].set_xlabel("Iteration")
    axes[2].grid(True, alpha=0.3)
    fig.suptitle("自適應 PSO — 係數隨迭代變化", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="自適應 PSO 示範")
    parser.add_argument("--bench", default="rosenbrock")
    parser.add_argument("--iters", type=int, default=350)
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    bench = get_benchmark(args.bench)
    OUT.mkdir(parents=True, exist_ok=True)

    cfg_std = standard_config(args.n, args.iters, args.seed)
    cfg_apso = default_adaptive_config(args.n, args.iters, args.seed)

    res_std = run_pso(bench.bounds, bench.fitness, cfg_std)
    res_apso, hist = run_pso_with_history(bench.bounds, bench.fitness, cfg_apso)

    plot_convergence_compare(
        bench.name,
        res_std.history_f,
        res_apso.history_f,
        OUT / "convergence_compare.png",
    )
    plot_coefficient_history(
        hist.w_history,
        hist.c1_history,
        hist.c2_history,
        OUT / "coefficients_apso.png",
    )

    lines = [
        f"=== {bench.name} — 標準 PSO vs 自適應 PSO ===",
        f"T={args.iters}, N={args.n}, seed={args.seed}",
        "",
        "【標準 PSO】w=0.7 固定, c1=c2=2",
        f"  gBest f={res_std.gbest_f:.8e}, x={res_std.gbest[0]:.6f}, y={res_std.gbest[1]:.6f}",
        "",
        "【自適應 PSO】",
        "  w: 依 (f_avg-f_min)/(f_max-f_min) 映射至 [0.4, 0.9]",
        "  c1: 2.5 -> 0.5,  c2: 0.5 -> 2.5 (線性)",
        f"  gBest f={res_apso.gbest_f:.8e}, x={res_apso.gbest[0]:.6f}, y={res_apso.gbest[1]:.6f}",
        f"  w 範圍: [{hist.w_history.min():.3f}, {hist.w_history.max():.3f}]",
        "",
        "【機制說明（可貼報告）】",
        "  探索期：族群適應值分散 → w 較大，粒子慣性強、搜尋範圍廣。",
        "  利用期：族群趨同 → w 縮小，並提高 c2、降低 c1，加速靠向 gBest。",
    ]
    (OUT / "adaptive_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"標準 PSO: f={res_std.gbest_f:.6e}")
    print(f"自適應 PSO: f={res_apso.gbest_f:.6e}")
    print(f"輸出: {OUT}")


if __name__ == "__main__":
    main()
