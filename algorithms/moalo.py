# -*- coding: utf-8 -*-
"""
algorithms/moalo.py
===================
多目标蚁狮优化算法（MOALO, Mirjalili et al., 2016）的 pymoo 实现。

算法流程
--------
蚁群（ants）在蚁狮（antlions）布下的陷阱周围随机游走，每代：

  1. 每只蚂蚁从外部存档中按网格密度轮盘赌选一头蚁狮（陷阱），
     再随机选一个精英解（存档中的非支配解）；
  2. 分别围绕蚁狮与精英做随机游走，取两者中点作为蚂蚁的新位置；
  3. 游走半径随迭代收缩：I = 10^w · t/T，
     w 随进度从 1 递增到 6（0.1/0.5/0.75/0.9/0.95 五个阈值），
     前期大步探索、后期小步开发；
  4. 评估后，把"蚂蚁 ∪ 蚁狮"按非支配排序 + 拥挤距离截断回 N 头蚁狮；
  5. 非支配蚂蚁并入外部存档。

与原始论文的差异（均在 30 变量基准上实测过，见括注）
------------------------------------------------------
* 随机游走长度固定为 `walk_len`（默认 50）步，而非随迭代数增长。原实现每代生成
  t 步游走，总代价 O(T²)，400 代规模下不可接受；游走终点只依赖归一化后的累积和，
  固定步长不改变分布形态。
* **游走半径不采用 I = 10^w·t/T 的硬性收缩**，而取"蚁狮与其配对精英之间距离的一半"。
  原收缩式在 10% 预算内就把半径压到 1e-3 量级，30 变量问题上会提前停滞
  （ZDT1 的 IGD：0.43 → 0.03）。新半径随存档收敛自动收缩，保留了"陷阱随搜索
  收窄"的语义。
* 蚂蚁位置取**围绕蚁狮的单次游走终点**，不再与"围绕精英的游走"取中点。取中点会把
  蚂蚁拉向两个可能相距很远的存档解的中点，破坏局部收敛（DTLZ2 的 IGD：0.50 → 0.07）。
* 外部存档只接收可行解（本项目基准问题无约束，该分支仅保证通用性）。

预算
----
每代恰好评估 `pop_size` 个新蚂蚁，与 NSGA-II 等算法在相同代数下总评估数一致。
"""

from __future__ import annotations

import numpy as np

from pymoo.core.algorithm import Algorithm
from pymoo.core.population import Population
from pymoo.operators.sampling.rnd import FloatRandomSampling

from algorithms.archive import NonDominatedArchive, nds_truncate

__all__ = ["MOALO"]


class MOALO(Algorithm):
    """多目标蚁狮优化算法。

    Parameters
    ----------
    pop_size : int
        蚁群与蚁狮的规模 N。
    archive_size : int
        外部存档容量上限。
    n_grid : int
        自适应网格划分数。
    walk_len : int
        随机游走步数。
    """

    def __init__(
        self,
        pop_size: int = 100,
        archive_size: int = 100,
        n_grid: int = 10,
        walk_len: int = 50,
        sampling=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pop_size = int(pop_size)
        self.walk_len = int(walk_len)
        self.sampling = sampling if sampling is not None else FloatRandomSampling()
        self.nd_archive = NonDominatedArchive(archive_size, n_grid)
        self.antlions: Population | None = None

    # ------------------------------------------------------------------
    def _initialize_infill(self) -> Population:
        return self.sampling(self.problem, self.pop_size, random_state=self.random_state)

    def _initialize_advance(self, infills=None, **kwargs) -> None:
        self.pop = infills
        self.antlions = infills
        self.nd_archive.update(
            np.atleast_2d(infills.get("F")), np.atleast_2d(infills.get("X")), rng=self.random_state
        )

    def _infill(self) -> Population:
        centers = np.atleast_2d(self.antlions.get("X")).astype(float)
        new_X = self._move_ants(centers)
        return Population.new(X=new_X)

    def _advance(self, infills=None, **kwargs) -> None:
        if infills is None:
            return
        merged = Population.merge(self.antlions, infills)
        F = np.atleast_2d(merged.get("F")).astype(float)
        keep = nds_truncate(F, self.pop_size)
        self.antlions = merged[keep]

        self.nd_archive.update(
            np.atleast_2d(infills.get("F")), np.atleast_2d(infills.get("X")), rng=self.random_state
        )
        self.pop = infills

    def _set_optimum(self) -> None:
        """输出外部存档中的非支配解；存档为空时退化为当前蚁群的非支配解。"""
        if len(self.nd_archive):
            self.opt = Population.new(X=self.nd_archive.X.copy(), F=self.nd_archive.F.copy())
            return
        if self.pop is None or len(self.pop) == 0:
            self.opt = None
            return
        F = np.atleast_2d(self.pop.get("F")).astype(float)
        keep = nds_truncate(F, len(F))
        self.opt = self.pop[keep]

    # ------------------------------------------------------------------
    def _move_ants(self, centers: np.ndarray) -> np.ndarray:
        n, d = centers.shape
        m = len(self.nd_archive)
        if m == 0:
            trap, radius = centers, 0.5 * (self.problem.xu - self.problem.xl)
        else:
            trap_idx = self.nd_archive.roulette(self.random_state, n)
            trap = self.nd_archive.X[trap_idx]
            if m >= 2:
                # 配对精英必须与陷阱不同：索引偏移保证 elite ≠ trap。若两者重合，
                # 半径恒为 0，蚂蚁原地不动，存档再也不会增长 —— 一旦存档退化到 1 个
                # 解就会永久死锁（ZDT2 上实测 190/250 代被浪费）。
                elite_idx = (trap_idx + 1 + self.random_state.integers(0, m - 1, n)) % m
                radius = np.abs(self.nd_archive.X[elite_idx] - trap) / 2.0
            else:
                # 存档只剩 1 个解时没有间距可用，退化为按决策空间尺度探索
                radius = np.full((n, d), 0.25) * (self.problem.xu - self.problem.xl)

        new_X = self._random_walk(trap, radius)
        return np.clip(new_X, self.problem.xl, self.problem.xu)

    def _random_walk(self, centers: np.ndarray, radius: np.ndarray) -> np.ndarray:
        """围绕每个中心做随机游走，返回终点（尚未裁剪到决策空间）。

        游走为 ±1 步的累积和，按自身极差归一到 [0,1] 后映射到 [center−r, center+r]。
        """
        k, d = centers.shape
        steps = self.random_state.random((k, self.walk_len, d)) > 0.5
        walk = np.cumsum(2.0 * steps - 1.0, axis=1)

        low = walk.min(axis=1, keepdims=True)
        high = walk.max(axis=1, keepdims=True)
        span = np.where(high - low > 1e-12, high - low, 1.0)
        unit = (walk - low) / span  # 归一到 [0,1]

        positions = centers[:, None, :] + (unit - 0.5) * 2.0 * radius[:, None, :]
        return positions[:, -1, :]
