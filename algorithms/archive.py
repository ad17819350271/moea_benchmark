# -*- coding: utf-8 -*-
"""
algorithms/archive.py
=====================
MOALO / MSSA 共用的非支配解外部存档（自适应网格密度）。

Mirjalili 系列多目标算法（MOALO、MSSA、MOGWO 等）都靠一个"外部存档"保存迄今
找到的非支配解，并从中挑选引导个体（antlion / food source）。原论文用自适应
网格维护多样性：

  1. 以存档自身的极值把目标空间切成 n_grid^m 个格子；
  2. 解的密度 = 与它同格子的解数；
  3. 存档溢出时，从最拥挤的格子里**随机**删除一个解（而非按拥挤距离精确删，
     保留一定随机性以避免早熟）；
  4. 挑选引导解时按密度的**倒数**做轮盘赌，偏好稀疏区域的解。

维护约定
--------
* 存档**只保存非支配解**，且目标向量相同的解只保留一个。首代种群同样要过非支配
  筛选 —— 若对首次 update 直接落库，被支配个体会混进存档并污染网格密度。
* 去重必须在非支配排序**之前**、对"存档 ∪ 新解"整体做。只对新解相对存档去重是
  不够的：种群塌缩时（MSSA 的链式平均、蚁狮收敛）一代之内就能产生几十个几乎重合
  的解，它们彼此非支配，会把存档填满同一个点、挤掉早先的多样解。
* 网格用**相对**坐标 (F − lo) / (hi − lo)，因此各目标量纲不同（ZDT 的 f2 可到 10、
  DTLZ1 的 f 可到 1e3）不会让网格偏向某一维。

本模块同时提供 `nds_truncate()`：非支配排序 + 拥挤距离的截断器，供 MOALO
更新 antlion 集合时复用。
"""

from __future__ import annotations

import numpy as np

from pymoo.operators.survival.rank_and_crowding.metrics import calc_crowding_distance
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

__all__ = ["NonDominatedArchive", "nds_truncate"]

#: 判定两个目标向量"相同"的相对容差。取 1e-12 是因为它远小于任何有意义的目标值
#: 差异，又能吸收链式平均、浮点累积造成的同点抖动。
DUP_TOL = 1e-12


def nds_truncate(F: np.ndarray, n_survive: int) -> np.ndarray:
    """非支配排序 + 拥挤距离截断，返回被保留个体的索引（升序）。"""
    F = np.atleast_2d(np.asarray(F, dtype=float))
    n = len(F)
    if n == 0 or n_survive <= 0:
        return np.empty(0, dtype=int)
    if n <= n_survive:
        return np.arange(n)

    fronts = NonDominatedSorting().do(F, only_non_dominated_front=False)
    chosen: list[int] = []
    for front in fronts:
        front = np.asarray(front, dtype=int)
        room = n_survive - len(chosen)
        if room <= 0:
            break
        if front.size <= room:
            chosen.extend(front.tolist())
        else:
            dist = calc_crowding_distance(F[front])
            order = np.argsort(-dist, kind="stable")[:room]
            chosen.extend(front[order].tolist())
            break
    return np.sort(np.asarray(chosen, dtype=int))


class NonDominatedArchive:
    """带自适应网格密度的非支配解存档。

    Parameters
    ----------
    max_size : int
        存档容量上限，超出时从最拥挤的网格中随机剔除。
    n_grid : int
        每个目标维度的网格划分数（原论文取 10）。
    """

    def __init__(self, max_size: int = 100, n_grid: int = 10):
        if max_size < 1:
            raise ValueError(f"max_size 必须 ≥ 1，收到 {max_size}")
        if n_grid < 1:
            raise ValueError(f"n_grid 必须 ≥ 1，收到 {n_grid}")
        self.max_size = int(max_size)
        self.n_grid = int(n_grid)
        self.F = np.empty((0, 0), dtype=float)
        self.X = np.empty((0, 0), dtype=float)

    def __len__(self) -> int:
        return len(self.F)

    def clear(self) -> None:
        """清空存档。算法实例被重复使用（多次 setup）时必须调用。"""
        self.F = np.empty((0, 0), dtype=float)
        self.X = np.empty((0, 0), dtype=float)

    # ------------------------------------------------------------------
    def update(self, F: np.ndarray, X: np.ndarray, feasible: np.ndarray | None = None,
               rng: np.random.Generator | None = None) -> None:
        """用新解集更新存档：去重 → 非支配筛选 → 超容剔除。

        Parameters
        ----------
        F, X : ndarray
            新解的原始目标向量与决策变量，形状分别为 (n, m)、(n, d)。
        feasible : ndarray of bool, optional
            可行性掩码；只接收 True 的解。缺省表示全部可行。
        rng : numpy Generator, optional
            剔除时用的随机源。**必须**传算法的 random_state，否则结果不可复现。
        """
        F = np.atleast_2d(np.asarray(F, dtype=float))
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if F.size == 0 or len(F) == 0:
            return

        if feasible is not None:
            keep = np.asarray(feasible, dtype=bool).ravel()
            if keep.size != len(F):
                raise ValueError(f"feasible 长度 {keep.size} 与解个数 {len(F)} 不一致")
            F, X = F[keep], X[keep]
            if len(F) == 0:
                return

        if len(self.F) == 0:
            all_F, all_X = F, X
        else:
            all_F = np.vstack([self.F, F])
            all_X = np.vstack([self.X, X])

        # 1) 去重（目标向量相同即视为同一解）。必须排在 NDS 之前：重复解彼此非支配，
        #    若先排序会全部保留，把存档灌满同一个点并让密度估计失真。
        uniq = self._unique_rows(all_F)
        all_F, all_X = all_F[uniq], all_X[uniq]

        # 2) 非支配筛选（首代同样执行，存档只放非支配解）
        nd = np.asarray(NonDominatedSorting().do(all_F, only_non_dominated_front=True), dtype=int)
        self.F, self.X = all_F[nd], all_X[nd]

        # 3) 超容剔除
        self._prune(rng)

    # ------------------------------------------------------------------
    def _prune(self, rng: np.random.Generator | None = None) -> None:
        """从最拥挤的网格中逐个随机剔除，直到不超过 max_size。

        每剔除一个解就重建一次网格：删掉极值点会改变 lo/hi，网格必须跟着自适应，
        否则"密度"会停留在过期的划分上。
        """
        if len(self.F) <= self.max_size:
            return
        rng = np.random.default_rng() if rng is None else rng
        while len(self.F) > self.max_size:
            density = self._density()
            crowded = np.flatnonzero(density >= density.max())
            drop = int(crowded[int(rng.integers(len(crowded)))])
            self.F = np.delete(self.F, drop, axis=0)
            self.X = np.delete(self.X, drop, axis=0)

    def _density(self) -> np.ndarray:
        """返回每个解所在网格的密度（同格解数）。网格随存档极值自适应重建。"""
        lo = self.F.min(axis=0)
        hi = self.F.max(axis=0)
        span = np.where(hi - lo > DUP_TOL, hi - lo, 1.0)
        idx = np.floor((self.F - lo) / span * (self.n_grid - 1e-9)).astype(np.int64)
        np.clip(idx, 0, self.n_grid - 1, out=idx)

        # 把 m 维网格坐标压成一维编码，避免逐行构造 Python 元组的开销
        code = np.zeros(len(idx), dtype=np.int64)
        for j in range(idx.shape[1]):
            code = code * self.n_grid + idx[:, j]
        _, inverse, counts = np.unique(code, return_inverse=True, return_counts=True)
        return counts[inverse].astype(float)

    def roulette(self, rng: np.random.Generator, size: int = 1) -> np.ndarray:
        """按网格密度的倒数做轮盘赌，返回选中的存档索引。"""
        if len(self.F) == 0:
            raise ValueError("存档为空，无法按密度轮盘赌选解")
        density = self._density()
        weights = 1.0 / density
        return rng.choice(len(weights), size=size, replace=True, p=weights / weights.sum())

    # ------------------------------------------------------------------
    @staticmethod
    def _unique_rows(F: np.ndarray, tol: float = DUP_TOL) -> np.ndarray:
        """按目标向量去重，返回保留行的下标（保留首次出现，结果升序）。

        以各维的量级做相对量化后 lexsort 分组，复杂度 O(n log n)，避免 O(n²) 的
        两两比较 —— 存档容量 100、种群 100 时，逐代两两比较会占掉可观的时间。
        """
        n = len(F)
        if n <= 1:
            return np.arange(n)
        scale = np.maximum(np.abs(F).max(axis=0), 1.0)
        q = np.round(F / (scale * tol)).astype(np.int64)
        order = np.lexsort(tuple(q[:, j] for j in range(q.shape[1] - 1, -1, -1)))
        qs = q[order]
        first = np.empty(n, dtype=bool)
        first[0] = True
        np.any(qs[1:] != qs[:-1], axis=1, out=first[1:])
        return np.sort(order[first])
