# -*- coding: utf-8 -*-
"""
benchmarks.py — 2D 測試函數庫（含 CEC 常見風格基準）
================================================

【用途】
  供 pso_experiments.py 切換不同目標函數，使 w / c1,c2 / N 的差異較易觀察。
  皆為最小化、僅 numpy 實作。

【函數說明】
  homework   — 課程 GA 作業同一題（較平滑，參數差異可能較小）
  rastrigin  — 多峰（CEC 系列常見風格），適合看探索 vs 利用
  ackley     — 外圍平、中心深谷，全局在 (0,0)
  rosenbrock — 狹長山谷，考驗沿谷收斂
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from pso_core import Bounds, objective as homework_objective


@dataclass(frozen=True)
class Benchmark:
    """單一基準函數之元資料與評估函式。"""

    id: str
    name: str
    fitness: Callable[[np.ndarray], np.ndarray]
    bounds: Bounds
    global_opt: tuple[float, float]
    global_opt_f: float
    note: str


def _rastrigin(xy: np.ndarray) -> np.ndarray:
    """Rastrigin（2D）；全域最佳 (0,0), f=0。多局部極小，經典多峰測試。"""
    x = xy[..., 0]
    y = xy[..., 1]
    n = 2.0
    return 10.0 * n + (x**2 - 10.0 * np.cos(2.0 * np.pi * x)) + (y**2 - 10.0 * np.cos(2.0 * np.pi * y))


def _ackley(xy: np.ndarray) -> np.ndarray:
    """Ackley（2D）；全域最佳 (0,0), f≈0。"""
    x = xy[..., 0]
    y = xy[..., 1]
    a, b, c = 20.0, 0.2, 2.0 * np.pi
    t1 = -a * np.exp(-b * np.sqrt(0.5 * (x**2 + y**2)))
    t2 = -np.exp(0.5 * (np.cos(c * x) + np.cos(c * y)))
    return t1 + t2 + a + np.e


def _rosenbrock(xy: np.ndarray) -> np.ndarray:
    """Rosenbrock（2D）；全域最佳 (1,1), f=0。狹谷型。"""
    x = xy[..., 0]
    y = xy[..., 1]
    return (1.0 - x) ** 2 + 100.0 * (y - x**2) ** 2


def _sphere(xy: np.ndarray) -> np.ndarray:
    """Sphere；全域 (0,0), f=0。單峰、易收斂（對照用）。"""
    return np.sum(xy**2, axis=-1)


BENCHMARKS: dict[str, Benchmark] = {
    "homework": Benchmark(
        id="homework",
        name="課程函數 (x-y)^2-x+2y+sin(x+y)+1",
        fitness=homework_objective,
        bounds=((-1.5, 4.0), (-3.0, 4.0)),
        global_opt=(-0.6722, -1.4222),  # 參考值（GA 報告）
        global_opt_f=-1.47572,
        note="與 GA 作業相同；曲面較平滑，參數敏感度可能較低。",
    ),
    "rastrigin": Benchmark(
        id="rastrigin",
        name="Rastrigin 2D（CEC 風格多峰）",
        fitness=_rastrigin,
        bounds=((-5.12, 5.12), (-5.12, 5.12)),
        global_opt=(0.0, 0.0),
        global_opt_f=0.0,
        note="多局部極小；w、c1/c2、N 差異通常較明顯，建議作為主要分析函數。",
    ),
    "ackley": Benchmark(
        id="ackley",
        name="Ackley 2D",
        fitness=_ackley,
        bounds=((-32.768, 32.768), (-32.768, 32.768)),
        global_opt=(0.0, 0.0),
        global_opt_f=0.0,
        note="外圍平坦、中心深谷；大 w 有助跨平面，小 w 利於谷底細修。",
    ),
    "rosenbrock": Benchmark(
        id="rosenbrock",
        name="Rosenbrock 2D",
        fitness=_rosenbrock,
        bounds=((-2.0, 2.0), (-1.0, 3.0)),
        global_opt=(1.0, 1.0),
        global_opt_f=0.0,
        note="狹長山谷；c2 過大時易沿谷震盪或早熟。",
    ),
    "sphere": Benchmark(
        id="sphere",
        name="Sphere 2D",
        fitness=_sphere,
        bounds=((-5.0, 5.0), (-5.0, 5.0)),
        global_opt=(0.0, 0.0),
        global_opt_f=0.0,
        note="單峰對照；幾乎所有合理參數都能快速收斂。",
    ),
}


def get_benchmark(bench_id: str) -> Benchmark:
    """依 id 取得 Benchmark；不存在則 KeyError。"""
    if bench_id not in BENCHMARKS:
        raise KeyError(f"未知 benchmark: {bench_id}，可選: {list(BENCHMARKS)}")
    return BENCHMARKS[bench_id]
