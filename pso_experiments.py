# -*- coding: utf-8 -*-
"""
pso_experiments.py — 系統化參數實驗（考試「四、參數調整」+ 分析重點）
================================================================

【執行】
  python pso_experiments.py
  python pso_experiments.py --bench rastrigin ackley
  python pso_experiments.py --iters 400 --seeds 15

【輸出】 output/experiments/<benchmark_id>/
  convergence_w.png          — w 大 / w 小 / w(t/T) 三條收斂曲線
  convergence_c1c2.png        — c1>c2 / c2>c1 / 平衡 三條
  convergence_N.png             — N=15/40/80 三條
  convergence_all_key.png       — 評分重點七組（w大/小/tT、c1c2探索/利用、N15/80）
  surface3d_best.png / contour_best.png — 該函數 3D + 最佳點
  results_table.csv             — 所有實驗最佳解
  stability_summary.csv         — 多 seed 穩定性
  analysis_report.txt           — 依實測數據撰寫之分析草稿（可貼報告）

【實驗設計】
  • 必含一組 w 隨 t/T 線性遞減（linear_decay）
  • 其餘掃描 w 固定大小、c1/c2 平衡、粒子數 N
  • 預設主分析函數：rastrigin（多峰）；另跑 homework 對照
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from benchmarks import Benchmark, get_benchmark
from pso_core import PSOConfig, PSOResult, run_pso

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MAX_ITERS_DEFAULT = 350
BASE_SEED = 42
STABILITY_SEEDS_DEFAULT = 25
OUT_ROOT = Path(__file__).resolve().parent / "output" / "experiments"


@dataclass
class ExperimentSpec:
    """單一實驗之標籤、分組與 PSO 設定。"""

    label: str
    group: str  # "w" | "c1c2" | "N" | "extra"
    cfg: PSOConfig


def _base_cfg(
    n: int = 40,
    c1: float = 2.0,
    c2: float = 2.0,
    *,
    w_fixed: float | None = 0.7,
    w_schedule: str = "fixed",
    w_start: float | None = None,
    w_end: float | None = None,
    seed: int = BASE_SEED,
    iters: int = MAX_ITERS_DEFAULT,
) -> PSOConfig:
    """建立 PSOConfig 之輔助函式。"""
    return PSOConfig(
        n,
        iters,
        c1,
        c2,
        w_fixed=w_fixed,
        w_schedule=w_schedule,  # type: ignore[arg-type]
        w_start=w_start,
        w_end=w_end,
        seed=seed,
        vmax_scale=0.5,
    )


def build_experiment_suite(iters: int, seed: int) -> list[ExperimentSpec]:
    """
    建立完整實驗清單（不限三組；分三類各至少三組 + 含 t/T 遞減 w）。

    固定中間參數：掃某一類時，其餘兩類取常用中間值（N=40, c1=c2=2, w=0.7 或 decay）。
    """
    specs: list[ExperimentSpec] = []

    # --- A. 慣性權重 w（含 t/T）---
    specs.extend(
        [
            ExperimentSpec("w=0.95 大慣性", "w", _base_cfg(w_fixed=0.95, seed=seed, iters=iters)),
            ExperimentSpec("w=0.40 小慣性", "w", _base_cfg(w_fixed=0.40, seed=seed, iters=iters)),
            ExperimentSpec(
                "w=0.9→0.4 (t/T)",
                "w",
                _base_cfg(
                    w_schedule="linear_decay",
                    w_start=0.9,
                    w_end=0.4,
                    w_fixed=None,
                    seed=seed,
                    iters=iters,
                ),
            ),
        ]
    )

    # --- B. c1 / c2 平衡（固定 w=0.7）---
    specs.extend(
        [
            ExperimentSpec(
                "c1=2.5 c2=0.5 偏探索",
                "c1c2",
                _base_cfg(c1=2.5, c2=0.5, w_fixed=0.7, seed=seed, iters=iters),
            ),
            ExperimentSpec(
                "c1=0.5 c2=2.5 偏利用",
                "c1c2",
                _base_cfg(c1=0.5, c2=2.5, w_fixed=0.7, seed=seed, iters=iters),
            ),
            ExperimentSpec(
                "c1=2.0 c2=2.0 平衡",
                "c1c2",
                _base_cfg(c1=2.0, c2=2.0, w_fixed=0.7, seed=seed, iters=iters),
            ),
        ]
    )

    # --- C. 粒子數 N ---
    specs.extend(
        [
            ExperimentSpec("N=15", "N", _base_cfg(n=15, w_fixed=0.7, seed=seed, iters=iters)),
            ExperimentSpec("N=40", "N", _base_cfg(n=40, w_fixed=0.7, seed=seed, iters=iters)),
            ExperimentSpec("N=80", "N", _base_cfg(n=80, w_fixed=0.7, seed=seed, iters=iters)),
        ]
    )

    return specs


def build_grading_focus_specs(iters: int, seed: int) -> list[ExperimentSpec]:
    """
    考試評分重點：同一張 all_key 圖 + 多 seed 穩定性皆用此七組（控制變數、兩端對照）。

    1–3) w 過大 / 過小 / w(t/T)
    4–5) c1>c2 探索 / c2>c1 利用
    6–7) N 少 / N 多
    """
    return [
        ExperimentSpec("[w-大] w=0.95", "grading_w", _base_cfg(w_fixed=0.95, seed=seed, iters=iters)),
        ExperimentSpec("[w-小] w=0.40", "grading_w", _base_cfg(w_fixed=0.40, seed=seed, iters=iters)),
        ExperimentSpec(
            "[w-t/T] w=0.9→0.4",
            "grading_w",
            _base_cfg(
                w_schedule="linear_decay",
                w_start=0.9,
                w_end=0.4,
                w_fixed=None,
                seed=seed,
                iters=iters,
            ),
        ),
        ExperimentSpec(
            "[c1c2-探索] c1=2.5 c2=0.5",
            "grading_c1c2",
            _base_cfg(c1=2.5, c2=0.5, w_fixed=0.7, seed=seed, iters=iters),
        ),
        ExperimentSpec(
            "[c1c2-利用] c1=0.5 c2=2.5",
            "grading_c1c2",
            _base_cfg(c1=0.5, c2=2.5, w_fixed=0.7, seed=seed, iters=iters),
        ),
        ExperimentSpec("[N-少] N=15", "grading_N", _base_cfg(n=15, w_fixed=0.7, seed=seed, iters=iters)),
        ExperimentSpec("[N-多] N=80", "grading_N", _base_cfg(n=80, w_fixed=0.7, seed=seed, iters=iters)),
    ]


def run_one(bench: Benchmark, spec: ExperimentSpec) -> PSOResult:
    """對指定基準函數執行單次 PSO。"""
    return run_pso(bench.bounds, bench.fitness, spec.cfg)


def iters_to_threshold(history_f: np.ndarray, thresh: float) -> int | None:
    """
    收斂速度指標：第一次使 gBest f <= thresh 的迭代次數。
    若全程未達標則回傳 None（報告可寫「>T」）。
    """
    for i, f in enumerate(history_f):
        if f <= thresh:
            return int(i)
    return None


def format_cfg_legend(cfg: PSOConfig, tag: str = "") -> str:
    """
    圖例用完整參數字串：N, w（含 t/T）, c1, c2。
    tag 可為簡短分組標記，例如「[慣性-大w]」。
    """
    if cfg.w_schedule == "linear_decay":
        w_part = f"w={cfg.w_start}->{cfg.w_end}(t/T)"
    else:
        w_part = f"w={cfg.w_fixed}"
    head = f"{tag} " if tag else ""
    return f"{head}N={cfg.n_particles}, {w_part}, c1={cfg.c1}, c2={cfg.c2}"


FIXED_BASELINE_NOTE: dict[str, str] = {
    "grading_w": "其餘固定: N=40, c1=c2=2",
    "grading_c1c2": "其餘固定: N=40, w=0.7",
    "grading_N": "其餘固定: w=0.7, c1=c2=2",
}


def varying_param_label(spec: ExperimentSpec) -> str:
    """穩定性圖表用：僅顯示該組實驗變動之參數。"""
    cfg = spec.cfg
    if spec.group == "grading_w":
        if cfg.w_schedule == "linear_decay":
            return f"w: {cfg.w_start}->{cfg.w_end} (t/T)"
        return f"w={cfg.w_fixed}"
    if spec.group == "grading_c1c2":
        return f"c1={cfg.c1}, c2={cfg.c2}"
    if spec.group == "grading_N":
        return f"N={cfg.n_particles}"
    return spec.label


def plot_convergence_group(
    curves: list[tuple[str, np.ndarray]],
    title: str,
    out_path: Path,
    *,
    subtitle: str = "",
    figsize: tuple[float, float] = (10.0, 6.0),
) -> None:
    """繪製一組實驗之收斂曲線並存檔；圖例為完整參數。"""
    fig, ax = plt.subplots(figsize=figsize)
    for label, hist in curves:
        ax.plot(np.arange(len(hist)), hist, label=label, lw=1.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best-so-far gBest fitness")
    ax.set_title(title + (f"\n{subtitle}" if subtitle else ""), fontsize=11)
    ax.legend(fontsize=7, loc="best", framealpha=0.92)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def build_key_curves_from_runs(
    grading_runs: list[tuple[ExperimentSpec, PSOResult]],
) -> list[tuple[str, np.ndarray]]:
    """convergence_all_key：評分重點七組收斂曲線。"""
    return [
        (format_cfg_legend(spec.cfg, spec.label), res.history_f)
        for spec, res in grading_runs
    ]


def plot_surface_contour(bench: Benchmark, gbest: np.ndarray, out_dir: Path) -> None:
    """繪製 3D 曲面與等高線，標示 gBest。"""
    (x_lo, x_hi), (y_lo, y_hi) = bench.bounds
    gx = np.linspace(x_lo, x_hi, 140)
    gy = np.linspace(y_lo, y_hi, 140)
    X, Y = np.meshgrid(gx, gy)
    Z = bench.fitness(np.stack([X, Y], axis=-1))

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.88, linewidth=0, antialiased=True)
    zbest = float(bench.fitness(gbest.reshape(1, 2))[0])
    ax.scatter([gbest[0]], [gbest[1]], [zbest], color="red", s=70, label="gBest")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("f")
    ax.set_title(f"{bench.name} — 3D + gBest")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "surface3d_best.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 6))
    cs = plt.contourf(X, Y, Z, levels=45, cmap="viridis")
    plt.colorbar(cs, label="f")
    plt.contour(X, Y, Z, levels=14, colors="k", linewidths=0.25, alpha=0.35)
    plt.scatter(gbest[0], gbest[1], c="red", s=90, marker="*", edgecolors="w", zorder=5, label="gBest")
    gox, goy = bench.global_opt
    plt.scatter(gox, goy, c="lime", s=60, marker="x", linewidths=2, zorder=5, label="理論全局(參考)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"{bench.name} — 等高線 + gBest")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "contour_best.png", dpi=160)
    plt.close()


def run_stability(
    bench: Benchmark,
    spec: ExperimentSpec,
    n_seeds: int,
    thresh: float,
) -> dict[str, float | int | str]:
    """多 seed 重跑，回傳最終 f 與達標迭代之統計。"""
    f_vals: list[float] = []
    it_vals: list[int] = []
    for s in range(n_seeds):
        cfg = PSOConfig(
            spec.cfg.n_particles,
            spec.cfg.max_iters,
            spec.cfg.c1,
            spec.cfg.c2,
            w_fixed=spec.cfg.w_fixed,
            w_start=spec.cfg.w_start,
            w_end=spec.cfg.w_end,
            w_schedule=spec.cfg.w_schedule,
            seed=s,
            vmax_scale=spec.cfg.vmax_scale,
        )
        res = run_pso(bench.bounds, bench.fitness, cfg)
        f_vals.append(res.gbest_f)
        hit = iters_to_threshold(res.history_f, thresh)
        it_vals.append(hit if hit is not None else spec.cfg.max_iters)
    f_arr = np.array(f_vals, dtype=float)
    it_arr = np.array(it_vals, dtype=float)
    return {
        "label": spec.label,
        "group": spec.group,
        "mean_f": float(f_arr.mean()),
        "std_f": float(f_arr.std()),
        "min_f": float(f_arr.min()),
        "max_f": float(f_arr.max()),
        "mean_iters": float(it_arr.mean()),
        "std_iters": float(it_arr.std()),
        "min_iters": int(it_arr.min()),
        "max_iters_hit": int(it_arr.max()),
    }


def write_results_csv(rows: list[dict], path: Path) -> None:
    """寫入實驗結果 CSV。"""
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _stab_by_prefix(stab_rows: list[dict], prefix: str) -> list[dict]:
    return [s for s in stab_rows if s["label"].startswith(prefix)]


def write_analysis_report(
    bench: Benchmark,
    rows: list[dict],
    grading_rows: list[dict],
    stab_rows: list[dict],
    path: Path,
) -> None:
    """
    依實測結果產生分析草稿（含評分重點七組之單次 + 多 seed 對照）。
    """
    def pick(group: str) -> list[dict]:
        return [r for r in rows if r["group"] == group]

    def pick_grading(group: str) -> list[dict]:
        return [r for r in grading_rows if r["group"] == group]

    w_rows = pick("w")
    c_rows = pick("c1c2")
    n_rows = pick("N")
    thresh = rows[0]["thresh_used"] if rows else 0.01

    def fmt_w(r: dict) -> str:
        if r["w_schedule"] == "linear_decay":
            return f"w: {r['w_start']}→{r['w_end']} (t/T)"
        return f"w={r['w_fixed']}"

    lines = [
        f"=== {bench.name} — 參數實驗分析草稿 ===",
        f"迭代 T={rows[0]['max_iters']}, 主 seed={rows[0]['seed']}, 理論最佳 f≈{bench.global_opt_f}",
        f"達標門檻 f <= {thresh:.2e}",
        "",
        "【一、分組實驗（convergence_w / c1c2 / N 各三條）】",
    ]
    for r in rows:
        lines.append(
            f"  {r['label']}: f={r['gbest_f']:.6f}, 達標≈第 {r['iters_to_thresh']} 代, "
            f"N={r['n_particles']}, {fmt_w(r)}, c1={r['c1']}, c2={r['c2']}"
        )

    lines.extend(
        [
            "",
            "【二、評分重點七組（convergence_all_key.png + stability_summary.csv）】",
        ]
    )
    for r in grading_rows:
        lines.append(
            f"  {r['label']}: f={r['gbest_f']:.6f}, 達標≈第 {r['iters_to_thresh']} 代, "
            f"N={r['n_particles']}, {fmt_w(r)}, c1={r['c1']}, c2={r['c2']}"
        )

    lines.extend(["", "【三、收斂速度比較（主 seed=42）】"])
    for g, title in [("w", "慣性 w"), ("c1c2", "c1/c2"), ("N", "粒子數 N")]:
        sub = pick(g)
        if not sub:
            continue
        fastest = min(sub, key=lambda r: r["iters_to_thresh"])
        lines.append(
            f"  {title}：最快達標 —「{fastest['label']}」(第 {fastest['iters_to_thresh']} 代)"
        )

    lines.extend(["", "【四、多 seed 穩定性（評分重點七組，各 25 次）】"])
    for s in stab_rows:
        lines.append(
            f"  {s['label']}: f mean={s['mean_f']:.6e} std={s['std_f']:.6e}; "
            f"達標代 mean={s['mean_iters']:.1f} std={s['std_iters']:.1f} "
            f"(min={s['min_iters']}, max={s['max_iters_hit']})"
        )

    # --- 評分重點論述（依本次數據自動填寫）---
    gw = pick_grading("grading_w")
    gc = pick_grading("grading_c1c2")
    gn = pick_grading("grading_N")
    sw = _stab_by_prefix(stab_rows, "[w-")
    sc = _stab_by_prefix(stab_rows, "[c1c2-")
    sn = _stab_by_prefix(stab_rows, "[N-")

    lines.extend(["", "【五、評分重點 — 可直接貼報告（數據來自本次實驗）】", ""])

    if len(gw) >= 2 and len(sw) >= 2:
        w_big = next(r for r in gw if "大" in r["label"])
        w_small = next(r for r in gw if "小" in r["label"])
        s_big = next(s for s in sw if "大" in s["label"])
        s_small = next(s for s in sw if "小" in s["label"])
        lines.extend(
            [
                "1) w 過大 vs 過小",
                f"   • 主 seed：w=0.95 第 {w_big['iters_to_thresh']} 代達標；w=0.40 第 {w_small['iters_to_thresh']} 代達標。",
                f"   • 25 seeds：w=0.95 平均 {s_big['mean_iters']:.1f} 代 (std={s_big['std_iters']:.1f})；"
                f"w=0.40 平均 {s_small['mean_iters']:.1f} 代 (std={s_small['std_iters']:.1f})。",
                f"   • 最終 f：w=0.95 mean={s_big['mean_f']:.4e} std={s_big['std_f']:.4e}；"
                f"w=0.40 mean={s_small['mean_f']:.4e} std={s_small['std_f']:.4e}。",
                "   • 結論：w 過大 → 慣性強、沿狹谷收斂較慢且多次實驗波動大；w 過小 → 較快靠向 gBest、達標較快。",
                "     w(t/T) 遞減可兼顧前期探索與後期收斂（見 all_key 第三條）。",
                "",
            ]
        )

    if len(gc) >= 2 and len(sc) >= 2:
        c_exp = next(r for r in gc if "探索" in r["label"])
        c_use = next(r for r in gc if "利用" in r["label"])
        s_exp = next(s for s in sc if "探索" in s["label"])
        s_use = next(s for s in sc if "利用" in s["label"])
        faster_single = "探索" if c_exp["iters_to_thresh"] < c_use["iters_to_thresh"] else "利用"
        faster_multi = "探索" if s_exp["mean_iters"] < s_use["mean_iters"] else "利用"
        lines.extend(
            [
                "2) c1 與 c2 平衡（探索 vs 利用）",
                f"   • 主 seed：探索第 {c_exp['iters_to_thresh']} 代；利用第 {c_use['iters_to_thresh']} 代"
                f"（單次較快：{faster_single}）。",
                f"   • 25 seeds：探索 mean={s_exp['mean_iters']:.1f}±{s_exp['std_iters']:.1f}；"
                f"利用 mean={s_use['mean_iters']:.1f}±{s_use['std_iters']:.1f}（平均較快：{faster_multi}）；"
                f"最終 f std 探索={s_exp['std_f']:.2e}、利用={s_use['std_f']:.2e}。",
                "   • 結論：c1 大→跟 pBest（探索、維持多樣性）；c2 大→跟 gBest（利用、族群聚集）。",
                "     狹谷地形下單次與多次平均可能不同，宜同時看 convergence_c1c2.png 與 stability 箱型圖。",
                "",
            ]
        )

    if len(gn) >= 2 and len(sn) >= 2:
        n_lo = next(r for r in gn if "少" in r["label"])
        n_hi = next(r for r in gn if "多" in r["label"])
        s_lo = next(s for s in sn if "少" in s["label"])
        s_hi = next(s for s in sn if "多" in s["label"])
        lines.extend(
            [
                "3) 粒子數 N",
                f"   • 主 seed：N=15 第 {n_lo['iters_to_thresh']} 代；N=80 第 {n_hi['iters_to_thresh']} 代。",
                f"   • 25 seeds：N=15 mean={s_lo['mean_iters']:.1f}±{s_lo['std_iters']:.1f}；"
                f"N=80 mean={s_hi['mean_iters']:.1f}±{s_hi['std_iters']:.1f}。",
                "   • 結論：N 過少覆蓋不足、較慢且波動較大；增大 N 可縮短達標迭代（成本亦增）。",
                "",
            ]
        )

    lines.append(f"【函數特性】{bench.note}")
    lines.append("【圖表】convergence_w/c1c2/N（分組三條）；convergence_all_key（評分七條）；stability_summary.csv")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark_suite(
    bench: Benchmark,
    specs: list[ExperimentSpec],
    grading_specs: list[ExperimentSpec],
    out_dir: Path,
    n_stability_seeds: int,
) -> None:
    """對單一基準函數跑完整實驗、評分重點七組、繪圖、CSV 與分析稿。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    grading_results: list[dict] = []
    histories: dict[str, list[tuple[str, np.ndarray]]] = {"w": [], "c1c2": [], "N": []}
    grading_runs: list[tuple[ExperimentSpec, PSOResult]] = []

    best_overall: PSOResult | None = None
    best_label = ""
    # 達標閾值：依函數尺度（多峰/課題函數用不同門檻）
    if bench.id == "homework":
        thresh = bench.global_opt_f + 1e-4
    else:
        thresh = max(1e-2, abs(bench.global_opt_f) + 1e-2)

    common_note = (
        f"T={specs[0].cfg.max_iters}, seed={specs[0].cfg.seed}, "
        f"vmax=0.5*range, clipping"
    )

    def row_from_run(spec: ExperimentSpec, res: PSOResult) -> dict:
        it_hit = iters_to_threshold(res.history_f, thresh)
        return {
            "benchmark": bench.id,
            "label": spec.label,
            "group": spec.group,
            "gbest_x": res.gbest[0],
            "gbest_y": res.gbest[1],
            "gbest_f": res.gbest_f,
            "iters_to_thresh": it_hit if it_hit is not None else spec.cfg.max_iters,
            "thresh_used": thresh,
            "n_particles": spec.cfg.n_particles,
            "c1": spec.cfg.c1,
            "c2": spec.cfg.c2,
            "w_schedule": spec.cfg.w_schedule,
            "w_fixed": spec.cfg.w_fixed if spec.cfg.w_fixed is not None else "",
            "w_start": spec.cfg.w_start if spec.cfg.w_start is not None else "",
            "w_end": spec.cfg.w_end if spec.cfg.w_end is not None else "",
            "max_iters": spec.cfg.max_iters,
            "seed": spec.cfg.seed,
        }

    for spec in specs:
        res = run_one(bench, spec)
        leg = format_cfg_legend(spec.cfg)
        histories[spec.group].append((leg, res.history_f))
        results.append(row_from_run(spec, res))
        if best_overall is None or res.gbest_f < best_overall.gbest_f:
            best_overall = res
            best_label = spec.label

    for spec in grading_specs:
        res = run_one(bench, spec)
        grading_runs.append((spec, res))
        grading_results.append(row_from_run(spec, res))

    write_results_csv(results, out_dir / "results_table.csv")
    write_results_csv(grading_results, out_dir / "grading_focus_table.csv")

    for group, fname in [
        ("w", "convergence_w.png"),
        ("c1c2", "convergence_c1c2.png"),
        ("N", "convergence_N.png"),
    ]:
        if histories[group]:
            plot_convergence_group(
                histories[group],
                f"{bench.name} — {group} 參數收斂比較",
                out_dir / fname,
                subtitle=common_note,
            )

    key_curves = build_key_curves_from_runs(grading_runs)
    plot_convergence_group(
        key_curves,
        f"{bench.name} — 評分重點收斂總覽（w大/小/tT、c1c2探索/利用、N15/80）",
        out_dir / "convergence_all_key.png",
        subtitle=common_note + "；七組對照見 grading_focus_table.csv",
        figsize=(11.5, 6.5),
    )

    if best_overall is not None:
        plot_surface_contour(bench, best_overall.gbest, out_dir)
        print(f"  [{bench.id}] 全組最佳: {best_label}, f={best_overall.gbest_f:.6f}")

    # 穩定性：評分重點七組全部做多 seed
    stab_rows: list[dict] = []
    for spec in grading_specs:
        stab_rows.append(run_stability(bench, spec, n_stability_seeds, thresh))
    write_results_csv(stab_rows, out_dir / "stability_summary.csv")
    write_analysis_report(bench, results, grading_results, stab_rows, out_dir / "analysis_report.txt")


def main() -> None:
    """命令列入口：可選基準函數、迭代次數、穩定性 seed 數。"""
    parser = argparse.ArgumentParser(description="PSO 系統化參數實驗")
    parser.add_argument(
        "--bench",
        nargs="+",
        default=["rosenbrock"],
        help="基準 id: homework rastrigin ackley rosenbrock sphere",
    )
    parser.add_argument("--iters", type=int, default=MAX_ITERS_DEFAULT)
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument("--seeds", type=int, default=STABILITY_SEEDS_DEFAULT, help="穩定性重跑次數")
    args = parser.parse_args()

    specs = build_experiment_suite(args.iters, args.seed)
    grading_specs = build_grading_focus_specs(args.iters, args.seed)
    print(
        f"分組實驗 {len(specs)} 組 + 評分重點 {len(grading_specs)} 組 / "
        f"基準: {args.bench} / T={args.iters} / 穩定性 seeds={args.seeds}\n"
    )

    for bid in args.bench:
        bench = get_benchmark(bid)
        out_dir = OUT_ROOT / bench.id
        print(f"=== {bench.id}: {bench.name} ===")
        run_benchmark_suite(bench, specs, grading_specs, out_dir, args.seeds)
        print(f"  輸出: {out_dir}\n")

    print(f"全部完成。根目錄: {OUT_ROOT}")


if __name__ == "__main__":
    main()
