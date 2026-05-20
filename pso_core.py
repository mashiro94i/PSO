# -*- coding: utf-8 -*-
"""
pso_core.py — 粒子群最佳化（PSO）核心模組
==========================================

【本檔用途】
  實作考試要求之「自行撰寫核心 PSO」，不依賴 PySwarm / MATLAB Toolbox。
  其他腳本（pso_main、pso_diagnostics）皆由此匯入設定類別與 run_pso。

【專案內其他檔案】
  pso_main.py         — 原始三組作業實驗（python pso_main.py）
  pso_experiments.py  — 多基準函數、多組參數掃描與分析輸出（python pso_experiments.py）
  benchmarks.py       — 目標函數庫（含 CEC 風格多峰函數）
  pso_diagnostics.py — 邊界／速度／軌跡診斷圖與文字摘要（python pso_diagnostics.py）
  requirements.txt  — numpy、matplotlib 相依套件
  output/           — 執行後產生的 .png、diagnostics_summary.txt

【演算法對應（00_02 考試）】
  • 速度：v ← w·v + c1·r1⊙(pBest−x) + c2·r2⊙(gBest−x)
  • 位置：x ← x + v
  • 初始化：可行域內均勻隨機；邊界 clipping；vmax = vmax_scale × 各維範圍寬度
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

# 搜尋上下界：((x_lo, x_hi), (y_lo, y_hi))
Bounds = tuple[tuple[float, float], tuple[float, float]]


def objective(xy: np.ndarray) -> np.ndarray:
    """
    目標函數 f(x, y)（最小化）。

    公式：f = (x − y)² − x + 2y + sin(x + y) + 1
    與基因演算法作業為同一題。

    參數
    ----
    xy : ndarray, shape (2,) 或 (N, 2)
        粒子位置；最後一維為 (x, y)。

    回傳
    ----
    ndarray
        與 xy 廣播相容的 f 值；shape 為 ()、(N,) 等。
    """
    x = xy[..., 0]
    y = xy[..., 1]
    return (x - y) ** 2 - x + 2 * y + np.sin(x + y) + 1


@dataclass
class PSOConfig:
    """
  PSO 超參數與執行設定（由呼叫端指定，非自動學習）。

  欄位
  ----
  n_particles : int
      粒子數 N。
  max_iters : int
      迭代次數 T（主迴圈執行 T 次速度／位置更新）。
  c1, c2 : float
      個體／社會學習因子（朝 pBest、gBest 拉的強度）。
  w_fixed : float | None
      固定慣性權重；w_schedule='fixed' 時使用。
  w_start, w_end : float | None
      線性遞減慣性之起訖值；w_schedule='linear_decay' 時使用。
  w_schedule : 'fixed' | 'linear_decay' | 'adaptive'
      'fixed'：w 不變；'linear_decay'：w 由 w_start 線性降至 w_end（隨 t/T）；
      'adaptive'：依族群適應值分散度自動調整 w（見 compute_pso_coefficients）。
  adaptive_w_min, adaptive_w_max : float
      自適應慣性權重上下界（預設 0.4、0.9）。
  c_schedule : 'fixed' | 'adaptive'
      'adaptive'：c1 線性降、c2 線性升（自適應 PSO 常見設定）。
  c1_start, c1_end, c2_start, c2_end : float | None
      c_schedule='adaptive' 時之起訖值；未設則用 2.5→0.5、0.5→2.5。
  seed : int
      亂數種子（位置、速度、r1、r2 可重現）。
  vmax_scale : float
      各維速度上限 = vmax_scale × (上界 − 下界)，用於限制單步步長。
    """

    n_particles: int
    max_iters: int
    c1: float
    c2: float
    w_fixed: float | None = None
    w_start: float | None = None
    w_end: float | None = None
    w_schedule: Literal["fixed", "linear_decay", "adaptive"] = "fixed"
    adaptive_w_min: float = 0.4
    adaptive_w_max: float = 0.9
    c_schedule: Literal["fixed", "adaptive"] = "fixed"
    c1_start: float | None = None
    c1_end: float | None = None
    c2_start: float | None = None
    c2_end: float | None = None
    seed: int = 0
    vmax_scale: float = 0.5


@dataclass
class PSOHistory:
    """動態視覺化用：每步粒子位置與 gBest 軌跡。"""

    pos_history: np.ndarray  # (T+1, N, 2)
    gbest_xy_history: np.ndarray  # (T+1, 2)
    history_f: np.ndarray  # (T+1,)
    w_history: np.ndarray  # (T,)
    c1_history: np.ndarray  # (T,)
    c2_history: np.ndarray  # (T,)


@dataclass
class PSOResult:
    """
  一次 run_pso 的輸出結果。

  欄位
  ----
  gbest : ndarray, shape (2,)
      全域最佳位置 (x, y)。
  gbest_f : float
      對應之 f(gbest)。
  history_f : ndarray, shape (T+1,)
      每步結束後之 best-so-far 適應值（單調不升，供收斂曲線繪圖）。
  pbest : ndarray, shape (N, 2)
      各粒子最終個體最佳位置。
  pbest_f : ndarray, shape (N,)
      各粒子最終個體最佳適應值。
    """

    gbest: np.ndarray
    gbest_f: float
    history_f: np.ndarray
    pbest: np.ndarray
    pbest_f: np.ndarray


def compute_pso_coefficients(
    cfg: PSOConfig,
    t: int,
    swarm_fitness: np.ndarray,
) -> tuple[float, float, float]:
    """
    計算第 t 步之 w、c1、c2。

    自適應慣性（w_schedule='adaptive'）：
      族群越分散 (f_avg 遠離 f_min) → w 越大（探索）；
      越聚集 → w 越小（利用）。
      w = w_max - (w_max - w_min) * (f_avg - f_min) / (f_max - f_min)

    自適應學習因子（c_schedule='adaptive'）：
      c1 由 c1_start 線性降至 c1_end；c2 由 c2_start 升至 c2_end。
    """
    f_min = float(np.min(swarm_fitness))
    f_max = float(np.max(swarm_fitness))
    f_avg = float(np.mean(swarm_fitness))

    if cfg.w_schedule == "fixed":
        w = float(cfg.w_fixed)
    elif cfg.w_schedule == "linear_decay":
        if cfg.w_start is None or cfg.w_end is None:
            raise ValueError("linear_decay 需要 w_start / w_end")
        w = cfg.w_start + (cfg.w_end - cfg.w_start) * (t / max(cfg.max_iters - 1, 1))
    elif cfg.w_schedule == "adaptive":
        span = f_max - f_min
        if span < 1e-15:
            w = cfg.adaptive_w_min
        else:
            w = cfg.adaptive_w_max - (cfg.adaptive_w_max - cfg.adaptive_w_min) * (
                (f_avg - f_min) / span
            )
        w = float(np.clip(w, cfg.adaptive_w_min, cfg.adaptive_w_max))
    else:
        raise ValueError(f"未知 w_schedule: {cfg.w_schedule}")

    if cfg.c_schedule == "fixed":
        c1, c2 = float(cfg.c1), float(cfg.c2)
    elif cfg.c_schedule == "adaptive":
        ratio = t / max(cfg.max_iters - 1, 1)
        c1s = 2.5 if cfg.c1_start is None else cfg.c1_start
        c1e = 0.5 if cfg.c1_end is None else cfg.c1_end
        c2s = 0.5 if cfg.c2_start is None else cfg.c2_start
        c2e = 2.5 if cfg.c2_end is None else cfg.c2_end
        c1 = c1s + (c1e - c1s) * ratio
        c2 = c2s + (c2e - c2s) * ratio
    else:
        raise ValueError(f"未知 c_schedule: {cfg.c_schedule}")

    return w, c1, c2


def default_adaptive_config(
    n_particles: int = 40,
    max_iters: int = 350,
    seed: int = 42,
) -> PSOConfig:
    """自適應 PSO（APSO）預設：w 依適應值、 c1↓ c2↑。"""
    return PSOConfig(
        n_particles,
        max_iters,
        c1=2.0,
        c2=2.0,
        w_schedule="adaptive",
        adaptive_w_min=0.4,
        adaptive_w_max=0.9,
        c_schedule="adaptive",
        c1_start=2.5,
        c1_end=0.5,
        c2_start=0.5,
        c2_end=2.5,
        seed=seed,
        vmax_scale=0.5,
    )


def _pso_init(
    bounds: Bounds,
    cfg: PSOConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    (x_lo, x_hi), (y_lo, y_hi) = bounds
    low = np.array([x_lo, y_lo], dtype=float)
    high = np.array([x_hi, y_hi], dtype=float)
    span = high - low
    vmax = cfg.vmax_scale * span

    pos = rng.uniform(low, high, size=(cfg.n_particles, 2))
    vel = rng.uniform(-1.0, 1.0, size=(cfg.n_particles, 2)) * (0.5 * span)

    pbest = pos.copy()
    pbest_f = np.zeros(cfg.n_particles)  # placeholder, filled by caller
    gbest = pbest[0].copy()
    gbest_f = float("inf")
    return pos, vel, pbest, pbest_f, gbest_f, gbest, low, high, vmax


def run_pso(
    bounds: Bounds,
    fitness: Callable[[np.ndarray], np.ndarray],
    cfg: PSOConfig,
) -> PSOResult:
    """
    執行標準 PSO 主迴圈（最小化 fitness）。

    流程概要
    --------
    1. 在 bounds 內均勻隨機初始化位置與速度。
    2. 初始化 pBest、gBest。
    3. 重複 max_iters 次：
       - 依 w_schedule 決定當步 w
       - 抽 r1, r2 ~ U(0,1)，更新速度並 clip 至 ±vmax
       - 更新位置並以 clipping 限制在可行域
       - 更新 pBest、gBest，記錄 history_f

    參數
    ----
    bounds : Bounds
        變數上下界。
    fitness : callable
        接受 (N,2) 位置，回傳 (N,) 適應值；越小越好。
    cfg : PSOConfig
        粒子數、係數、種子等。

    回傳
    ----
    PSOResult
        含 gBest、收斂歷史與最終 pBest 等。
    """
    result, _ = _pso_loop(bounds, fitness, cfg, record_history=False)
    return result


def run_pso_with_history(
    bounds: Bounds,
    fitness: Callable[[np.ndarray], np.ndarray],
    cfg: PSOConfig,
) -> tuple[PSOResult, PSOHistory]:
    """執行 PSO 並回傳每步位置歷史（供動畫）。"""
    return _pso_loop(bounds, fitness, cfg, record_history=True)


def _pso_loop(
    bounds: Bounds,
    fitness: Callable[[np.ndarray], np.ndarray],
    cfg: PSOConfig,
    *,
    record_history: bool,
) -> tuple[PSOResult, PSOHistory | None]:
    rng = np.random.default_rng(cfg.seed)
    pos, vel, pbest, _, gbest_f, gbest, low, high, vmax = _pso_init(bounds, cfg, rng)

    pbest_f = fitness(pbest)
    g_idx = int(np.argmin(pbest_f))
    gbest = pbest[g_idx].copy()
    gbest_f = float(pbest_f[g_idx])

    T = cfg.max_iters
    history: list[float] = [gbest_f]

    hist_obj: PSOHistory | None = None
    if record_history:
        hist_obj = PSOHistory(
            pos_history=np.zeros((T + 1, cfg.n_particles, 2)),
            gbest_xy_history=np.zeros((T + 1, 2)),
            history_f=np.zeros(T + 1),
            w_history=np.zeros(T),
            c1_history=np.zeros(T),
            c2_history=np.zeros(T),
        )
        hist_obj.pos_history[0] = pos.copy()
        hist_obj.gbest_xy_history[0] = gbest.copy()
        hist_obj.history_f[0] = gbest_f

    for t in range(T):
        w, c1, c2 = compute_pso_coefficients(cfg, t, pbest_f)
        if hist_obj is not None:
            hist_obj.w_history[t] = w
            hist_obj.c1_history[t] = c1
            hist_obj.c2_history[t] = c2

        r1 = rng.random((cfg.n_particles, 2))
        r2 = rng.random((cfg.n_particles, 2))
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        vel = np.clip(vel, -vmax, vmax)

        pos = pos + vel
        pos = np.clip(pos, low, high)

        fit = fitness(pos)
        improved = fit < pbest_f
        pbest[improved] = pos[improved]
        pbest_f[improved] = fit[improved]
        gi = int(np.argmin(pbest_f))
        if float(pbest_f[gi]) < gbest_f:
            gbest_f = float(pbest_f[gi])
            gbest = pbest[gi].copy()
        history.append(min(history[-1], gbest_f))

        if hist_obj is not None:
            hist_obj.pos_history[t + 1] = pos.copy()
            hist_obj.gbest_xy_history[t + 1] = gbest.copy()
            hist_obj.history_f[t + 1] = history[-1]

    hist = np.array(history, dtype=float)
    result = PSOResult(
        gbest=gbest,
        gbest_f=float(hist[-1]),
        history_f=hist,
        pbest=pbest,
        pbest_f=pbest_f,
    )
    return result, hist_obj
