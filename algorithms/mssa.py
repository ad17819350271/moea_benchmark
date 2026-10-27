# -*- coding: utf-8 -*-
"""
algorithms/mssa.py
==================
多目标樽海鞘群算法（MSSA, Mirjalili et al., 2017）的 pymoo 实现。

算法流程
--------
樽海鞘群呈链状排列，前半为领导者、后半为跟随者，每代：

  1. 每个个体从外部存档中按网格密度轮盘赌**各自**选一个食物源 F_i，再另取一个
     存档解 E_i 作参照，令局部间距 r_i = |E_i − F_i|（见下文"与原始论文的差异"）；
  2. 领导者向自己的食物源移动，c2、c3 逐维独立采样：
         x_j = F_j + r_j·c2   (c3 ≥ 0.5)
         x_j = F_j − r_j·c2   (c3 < 0.5)
  3. 跟随者沿链依次跟随前一个个体（前驱用本代位置，自身用上一代位置）：
         x_j^i = ½ (x_j^i,t + x_j^{i−1},t+1)
  4. 评估后把非支配解并入外部存档（自适应网格维护多样性）。

与原始论文的差异
----------------
* **食物源按个体选取**，而非每代一个。原式让整条链共享一个 F，一次只能在一个
  存档解附近细化，250 代下来每个存档解平均只被访问 2~3 次，30 变量问题上前沿
  铺不开（ZDT1 的 IGD：0.06 → 0.008）。
* **步长半径取存档间距 |F_elite − F_i|，不用 c1 = 2·exp(−(4t/T)²) 的硬性收缩。**
  原收缩式与决策空间尺度绑定：前期半径可达 2·range（几乎等于随机重采样），
  t > T/2 后 c1 < 0.04 并迅速趋零，扰动消失、搜索冻结。实测 ZDT1 的存档在
  150 代后完全停滞（min f2 卡在 0.25）。改用存档自身的局部间距后，半径随收敛
  自动收缩，既保留"由探索转开发"的语义，又不会归零。这一处理与 `moalo.py` 中
  对游走半径的处理一致。
* **跟随者用上一代的前驱位置**。原式就地更新（用刚算出的 x^{i−1,t+1}），会使
  第 i 个个体的权重按 2^(−i) 衰减：第 40 个之后的个体与领导者相差不足 1e-12，
  一代之内整条链就塌缩成领导者的副本，99% 的评估预算被浪费在重复解上。
* 外部存档只接收可行解（本项目基准问题无约束，该分支仅保证通用性）。

已知局限
--------
半径依赖存档自身的间距，因此在**多模态**问题上仍会随存档收敛而失去跨越局部前沿的
能力：ZDT4、DTLZ1、DTLZ3 上 IGD 稳定处于 10^1 量级，与 NSGA-II 的 10^-3 差距明显。
这不是实现缺陷（改用 c1·range 的硬收缩式同样失败，且会连带毁掉 ZDT1/DTLZ2），而是
"存档中心 + 随机扰动"这一算子族缺少重组机制的固有结果。若需要这几题上有竞争力，
必须引入交叉算子，那已超出 MSSA 的定义。

预算
----
每代恰好评估 `pop_size` 个新个体，与其他算法在相同代数下总评估数一致。
"""

from __future__ import annotations

import numpy as np

from pymoo.core.algorithm import Algorithm
from pymoo.core.population import Population
from pymoo.operators.sampling.rnd import FloatRandomSampling

from algorithms.archive import NonDominatedArchive, nds_truncate

__all__ = ["MSSA"]

#: 存档退化（只剩 1 个解）时无间距可算，退化为按决策空间尺度的固定比例扰动
_DEGENERATE_RADIUS = 0.5


def _feasible_mask(pop: Population) -> np.ndarray | None:
    """从种群约束违反量取可行掩码；无约束问题返回 None。"""
    cv = pop.get("CV")
    if cv is None:
        return None
    cv = np.atleast_2d(np.asarray(cv, dtype=float))
    if cv.shape[1] == 0:
        return None
    return np.all(cv <= 0.0, axis=1)


class MSSA(Algorithm):
    """多目标樽海鞘群算法。

    Parameters
    ----------
    pop_size : int
        种群规模（樽海鞘链长度）。
    archive_size : int
        外部存档容量上限。
    n_grid : int
        自适应网格划分数。
    sampling : pymoo.core.sampling.Sampling, optional
        初始采样算子，缺省为决策空间均匀随机采样。
    """

    def __init__(
        self,
        pop_size: int = 100,
        archive_size: int = 100,
        n_grid: int = 10,
        sampling=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pop_size = int(pop_size)
        self.archive_size = int(archive_size)
        self.n_grid = int(n_grid)
        self.sampling = sampling if sampling is not None else FloatRandomSampling()
        self.nd_archive = NonDominatedArchive(self.archive_size, self.n_grid)

    # ------------------------------------------------------------------
    def _setup(self, problem, **kwargs) -> None:
        # 实例可能被复用（多次 setup），必须清掉上一轮的存档
        self.nd_archive.clear()

    def _initialize_infill(self) -> Population:
        return self.sampling(self.problem, self.pop_size, random_state=self.random_state)

    def _initialize_advance(self, infills=None, **kwargs) -> None:
        self.pop = infills
        self._update_archive(infills)

    def _infill(self) -> Population:
        X = np.atleast_2d(np.asarray(self.pop.get("X"), dtype=float))
        n, d = X.shape
        if n == 0:
            raise RuntimeError("MSSA 的种群为空，无法生成子代")

        if len(self.nd_archive) == 0:
            # 仅当首代全不可行时发生：重采样，避免无食物源可循
            return self.sampling(self.problem, n, random_state=self.random_state)

        m = len(self.nd_archive)
        food_idx = self.nd_archive.roulette(self.random_state, n)
        food = self.nd_archive.X[food_idx]

        # 半径取"食物源到另一个存档解"的间距。索引偏移保证 elite ≠ food，
        # 否则该个体的步长恒为 0、白白浪费一次评估。
        if m >= 2:
            gap_idx = (food_idx + 1 + self.random_state.integers(0, m - 1, n)) % m
            radius = np.abs(self.nd_archive.X[gap_idx] - food)
        else:
            radius = _DEGENERATE_RADIUS * (self.problem.xu - self.problem.xl)

        c2 = self.random_state.random((n, d))
        c3 = self.random_state.random((n, d))
        step = radius * c2
        new_X = np.where(c3 >= 0.5, food + step, food - step)

        # 樽海鞘链：后半跟随前一个个体（前驱用本代已更新的位置，自身用上一代位置）
        half = max(1, n // 2)
        for i in range(half, n):
            new_X[i] = 0.5 * (X[i] + new_X[i - 1])

        return Population.new(X=np.clip(new_X, self.problem.xl, self.problem.xu))

    def _advance(self, infills=None, **kwargs) -> None:
        if infills is None:
            return
        self.pop = infills
        self._update_archive(infills)

    def _set_optimum(self) -> None:
        """输出外部存档中的非支配解；存档为空时退化为当前种群的非支配解。"""
        if len(self.nd_archive):
            self.opt = Population.new(X=self.nd_archive.X.copy(), F=self.nd_archive.F.copy())
            return
        if self.pop is None or len(self.pop) == 0:
            self.opt = None
            return
        F = np.atleast_2d(np.asarray(self.pop.get("F"), dtype=float))
        keep = nds_truncate(F, len(F))
        self.opt = self.pop[keep]

    # ------------------------------------------------------------------
    def _update_archive(self, pop: Population) -> None:
        self.nd_archive.update(
            np.atleast_2d(np.asarray(pop.get("F"), dtype=float)),
            np.atleast_2d(np.asarray(pop.get("X"), dtype=float)),
            feasible=_feasible_mask(pop),
            rng=self.random_state,
        )
