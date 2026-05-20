# -*- coding: utf-8 -*-
"""
Rosenbrock — 評分重點七組 · 多 seed 穩定性

圖表版面與先前相同（七組合一）；橫軸／圖例僅顯示「變動參數」。

執行：
  python pso_rosenbrock_stability.py

輸出：output/experiments/rosenbrock/stability/
  stability_boxplot_f.png
  stability_boxplot_iters.png
  stability_convergence_band.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmarks import get_benchmark
from pso_core import PSOConfig
from pso_experiments import (
    BASE_SEED,
    ExperimentSpec,
    build_grading_focus_specs,
    format_cfg_legend,
    iters_to_threshold,
    run_one,
    varying_param_label,
)

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent / "output" / "experiments" / "rosenbrock" / "stability"
THRESH = 0.01


def run_multi_seed(
    bench,
    spec: ExperimentSpec,
    seeds: list[int],
    iters: int,
) -> tuple[list[dict], list[np.ndarray], str]:
    rows = []
    histories: list[np.ndarray] = []
    plot_label = varying_param_label(spec)
    full_cfg = format_cfg_legend(spec.cfg)
    for s in seeds:
        cfg = clone_cfg(spec.cfg, s)
        res = run_one(bench, ExperimentSpec(spec.label, spec.group, cfg))
        histories.append(res.history_f)
        hit = iters_to_threshold(res.history_f, THRESH)
        dist_opt = float(np.linalg.norm(res.gbest - np.array(bench.global_opt)))
        rows.append(
            {
                "plot_label": plot_label,
                "config_full": full_cfg,
                "tag": spec.label,
                "group": spec.group,
                "seed": s,
                "gbest_f": res.gbest_f,
                "gbest_x": res.gbest[0],
                "gbest_y": res.gbest[1],
                "dist_to_opt": dist_opt,
                "iters_to_thresh": hit if hit is not None else iters,
                "hit_thresh": hit is not None,
            }
        )
    return rows, histories, plot_label


def summarize(rows: list[dict], key: str) -> dict:
    arr = np.array([r[key] for r in rows], dtype=float)
    return {
        "n": len(arr),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
    }


def plot_boxplots(by_label: dict[str, list[dict]], label_order: list[str], out_dir: Path) -> None:
    """七組合一箱型圖；橫軸僅顯示變動參數。"""
    labels = label_order
    colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))

    for metric, fname, ylabel in [
        ("gbest_f", "stability_boxplot_f.png", "Final gBest f"),
        ("iters_to_thresh", "stability_boxplot_iters.png", f"Iters to f <= {THRESH}"),
    ]:
        data = [[r[metric] for r in by_label[lb]] for lb in labels]
        fig, ax = plt.subplots(figsize=(12, 5))
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.6)
        ax.set_ylabel(ylabel)
        ax.set_title("Rosenbrock — 評分重點七組 · 穩定性 (multi-seed)")
        ax.grid(True, axis="y", alpha=0.3)
        if metric == "gbest_f":
            ax.set_yscale("log")
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=160)
        plt.close(fig)


def plot_convergence_band(
    items: list[tuple[ExperimentSpec, list[np.ndarray]]],
    out_dir: Path,
) -> None:
    """七組合一收斂帶；圖例僅顯示變動參數。"""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(items)))

    for (spec, hists), color in zip(items, colors):
        H = np.array(hists)
        mean = H.mean(axis=0)
        std = H.std(axis=0)
        it = np.arange(len(mean))
        ax.plot(it, mean, color=color, lw=1.8, label=varying_param_label(spec))
        ax.fill_between(it, mean - std, mean + std, color=color, alpha=0.18)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best-so-far gBest f")
    ax.set_title("Rosenbrock — 評分重點七組 · 收斂帶 (mean +/- 1 std, multi-seed)")
    ax.set_yscale("log")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "stability_convergence_band.png", dpi=160)
    plt.close(fig)


def clone_cfg(cfg: PSOConfig, seed: int) -> PSOConfig:
    return PSOConfig(
        cfg.n_particles,
        cfg.max_iters,
        cfg.c1,
        cfg.c2,
        w_fixed=cfg.w_fixed,
        w_start=cfg.w_start,
        w_end=cfg.w_end,
        w_schedule=cfg.w_schedule,
        seed=seed,
        vmax_scale=cfg.vmax_scale,
    )


def write_report(summaries: list[dict], out: Path) -> None:
    lines = [
        "Rosenbrock — 穩定性報告（圖表橫軸/圖例=變動參數；完整設定見 config_full）",
        f"達標門檻 f <= {THRESH}",
        "",
    ]
    for s in summaries:
        lines.append(f"【{s['tag']}】{s['plot_label']}")
        lines.append(f"  完整: {s['config_full']}")
        lines.append(
            f"  f: mean={s['f_mean']:.6e}, std={s['f_std']:.6e}; "
            f"達標代: mean={s['it_mean']:.1f}, std={s['it_std']:.1f}"
        )
        lines.append("")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=25)
    parser.add_argument("--iters", type=int, default=350)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()

    bench = get_benchmark("rosenbrock")
    OUT.mkdir(parents=True, exist_ok=True)
    seed_list = list(range(args.offset, args.offset + args.seeds))
    specs = build_grading_focus_specs(args.iters, BASE_SEED)

    all_rows: list[dict] = []
    by_label: dict[str, list[dict]] = {}
    label_order: list[str] = []
    band_items: list[tuple[ExperimentSpec, list[np.ndarray]]] = []
    summaries: list[dict] = []

    print(f"Rosenbrock 穩定性：{len(specs)} 組 x {len(seed_list)} seeds\n")

    for spec in specs:
        rows, hists, plot_label = run_multi_seed(bench, spec, seed_list, args.iters)
        by_label[plot_label] = rows
        label_order.append(plot_label)
        band_items.append((spec, hists))
        all_rows.extend(rows)

        fs = summarize(rows, "gbest_f")
        its = summarize(rows, "iters_to_thresh")
        hit_n = sum(1 for r in rows if r["hit_thresh"])
        summaries.append(
            {
                "tag": spec.label,
                "plot_label": plot_label,
                "config_full": rows[0]["config_full"],
                "n": len(rows),
                "f_mean": fs["mean"],
                "f_std": fs["std"],
                "it_mean": its["mean"],
                "it_std": its["std"],
                "hit_rate": hit_n / len(rows),
                "hit_n": hit_n,
            }
        )
        print(f"{plot_label}: iters mean={its['mean']:.1f} std={its['std']:.1f}")

    if all_rows:
        with (OUT / "runs_all_seeds.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        with (OUT / "stability_summary_key.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            w.writeheader()
            w.writerows(summaries)

    plot_boxplots(by_label, label_order, OUT)
    plot_convergence_band(band_items, OUT)
    write_report(summaries, OUT / "stability_report.txt")

    for split in (
        "stability_boxplot_w.png",
        "stability_boxplot_c1c2.png",
        "stability_boxplot_N.png",
        "stability_convergence_w.png",
        "stability_convergence_c1c2.png",
        "stability_convergence_N.png",
    ):
        p = OUT / split
        if p.exists():
            p.unlink()

    print(f"\n圖表：{OUT}")
    print("  stability_boxplot_f.png, stability_boxplot_iters.png, stability_convergence_band.png")


if __name__ == "__main__":
    main()
