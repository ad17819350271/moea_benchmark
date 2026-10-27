# -*- coding: utf-8 -*-
"""
algorithms/my_moea.py
=====================

自定义多目标进化算法接入 pymoo 的参考实现（MyMOEA）。

本文件实现 **SPEA2**（Strength Pareto Evolutionary Algorithm 2，
Zitzler, Laumanns & Thiele, IEEE TEC 2001），并按"算子"拆分：
每一代是四个步骤，每一步都是一个独立的、可替换的对象。

算子划分
--------
    步骤                      实现
    ------------------------  --------------------------------
    1 适应度赋值              ``Spea2Fitness.do()``
    2 环境选择（档案截断）    ``Spea2EnvironmentalSelection``
    3 重组 / 变异             pymoo 的 ``SBX`` / ``PM``
    4 交配选择（二元锦标赛）  ``Spea2MatingSelection``

``MyMOEA`` 类本身只是把这四步串起来的骨架（约 50 行），不含任何算法逻辑。
想替换其中某一步，构造一个同名接口的对象传给 ``MyMOEA`` 即可，其余代码不用动：

    MyMOEA(pop_size=100, seed=1, survival=MySurvival())

SPEA2 适应度
------------
对合并集合（父代 ∪ 子代）中的个体 i：

    S(i) = |{j : i ≺ j}|                    强度：i 支配的个体数
    R(i) = Σ_{j ≺ i} S(j)                   原始适应度：支配 i 的个体的强度之和
    D(i) = 1 / (σ_i^k + 2)                  密度：第 k 近邻距离的倒数
    Fit(i) = R(i) + D(i)                    总适应度，越小越好

``Fit(i) < 1`` 等价于 ``R(i) = 0``（因为 ``D ≤ 1/2``），即 i 非支配 —— 环境选择
直接用它判定前沿，不必再做一次非支配排序。

两个实现选择
------------
* **距离在归一化目标空间里算**（按当前合并集合逐维 min-max）。原文用原始欧氏
  距离，但 ZDT1 的 f2 可到 10 而 f1 只在 [0,1]，不归一化会让密度项被大量纲目标
  独占，最后一层截断几乎只看 f2。``Spea2Fitness(normalize=False)`` 可关掉。
* **k 取 ⌊√n⌋**（n 为合并集合规模）。原文 k = ⌊√(N+N̄)⌋，本实现 N̄ = N，两者一致。

约束处理
--------
采用可行性优先规则，且**只在适应度赋值这一步处理**：不可行解的适应度被抬到
``INFEASIBLE_OFFSET + CV``，于是
  - ``Fit < 1`` 自动只圈住可行非支配解，环境选择不必写约束分支；
  - 可行解全部被支配光时，按适应度升序补人自然优先选 CV 小的。
benchmark 中的 ZDT/DTLZ 均无约束，该分支不生效。

接入 pymoo 的生命周期
---------------------
pymoo 的 ``Algorithm`` 采用 infill/advance 两段式：

    _initialize_infill()      -> Population   初始种群（只给 X，评估由框架完成）
    _initialize_advance(...)  -> None         登记初始种群并算好适应度
    _infill()                 -> Population   产生子代（只给 X）
    _advance(infills=...)     -> None         用已评估的子代更新 self.pop
    _set_optimum()            -> None         提取最终解集写入 self.opt

框架在 ``Algorithm._post_advance()`` 中依次调用 ``_set_optimum()`` →
``termination.update()`` → ``callback(algorithm)``，因此回调里读到的
``algorithm.opt`` 已是本代最新解集。
"""

from __future__ import annotations

import math

import numpy as np

from pymoo.core.algorithm import Algorithm
from pymoo.core.operator import Operator
from pymoo.core.population import Population
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.util.dominator import Dominator
from pymoo.util.misc import vectorized_cdist
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

__all__ = [
    "MyMOEA",
    "Spea2Fitness",
    "Spea2EnvironmentalSelection",
    "Spea2MatingSelection",
]

#: 约束违反度容差
FEAS_TOL = 1e-12
#: 不可行解的适应度偏移，保证其永远排在所有可行解之后
INFEASIBLE_OFFSET = 10 ** 6


# ----------------------------------------------------------------------------
# 步骤 1：适应度赋值
# ----------------------------------------------------------------------------
class Spea2Fitness(Operator):
    """SPEA2 适应度赋值。

    Parameters
    ----------
    normalize : bool
        是否在算距离前把目标空间逐维 min-max 归一化到 [0,1]^m。
    k : int, optional
        近邻阶数；缺省取 ⌊√n⌋（n = 参与赋值的集合规模）。

    Notes
    -----
    ``do()`` 返回一个 dict，键为 ``strength`` / ``raw`` / ``density`` /
    ``fitness`` / ``dist``。其中 ``dist`` 是两两距离矩阵，环境选择的截断要用，
    在这里一并返回可以避免重算。
    """

    def __init__(self, normalize: bool = True, k: int | None = None):
        super().__init__()
        self.normalize = bool(normalize)
        self.k = k

    def do(self, problem, F, cv=None, random_state=None, **kwargs) -> dict:
        F = np.atleast_2d(np.asarray(F, dtype=float))

        # 支配关系只在原始目标空间判断（与归一化等价，但不受数值缩放影响）
        M = Dominator().calc_domination_matrix(F)
        strength = (M == 1).sum(axis=1)            # S(i)：i 支配了几个
        raw = ((M == -1) * strength).sum(axis=1)   # R(i)：支配 i 的个体强度之和

        density, dist = self._density(F)
        fitness = raw + density

        if cv is not None:
            cv = np.asarray(cv, dtype=float).ravel()
            infeasible = cv > FEAS_TOL
            if infeasible.any():
                # 抬高不可行解的适应度：Fit < 1 的前沿判定与补人顺序都自动正确
                fitness = np.where(infeasible, INFEASIBLE_OFFSET + cv, fitness)

        return {
            "strength": strength,
            "raw": raw,
            "density": density,
            "fitness": fitness,
            "dist": dist,
        }

    # ------------------------------------------------------------------
    def _density(self, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (密度 D, 两两距离矩阵)。"""
        n = F.shape[0]
        if n <= 1:
            return np.zeros(n), np.zeros((n, n))

        Fn = self._normalize(F) if self.normalize else F
        dist = vectorized_cdist(Fn, Fn, fill_diag_with_inf=True)

        k = int(np.floor(np.sqrt(n))) if self.k is None else int(self.k)
        k = max(1, min(k, n - 1))
        sigma = np.sort(dist, axis=1)[:, k - 1]
        return 1.0 / (sigma + 2.0), dist

    @staticmethod
    def _normalize(F: np.ndarray) -> np.ndarray:
        lo = F.min(axis=0)
        hi = F.max(axis=0)
        span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
        return (F - lo) / span


# ----------------------------------------------------------------------------
# 步骤 2：环境选择（档案更新）
# ----------------------------------------------------------------------------
class Spea2EnvironmentalSelection(Operator):
    """SPEA2 环境选择：从合并集合里挑出 n_survive 个个体组成下一代档案。

    1. ``Fit < 1`` 的个体（可行非支配解）全部保留；
    2. 超过 n_survive → 逐个删除"最近邻距离最小"的个体；
    3. 不足 n_survive → 按适应度升序补入被支配个体。
    """

    def __init__(self, fitness: Spea2Fitness | None = None):
        super().__init__()
        self.fitness = fitness if fitness is not None else Spea2Fitness()

    def do(self, problem, pop, n_survive=None, cv=None, random_state=None, **kwargs) -> Population:
        n_survive = len(pop) if n_survive is None else int(n_survive)
        F = np.atleast_2d(np.asarray(pop.get("F"), dtype=float))

        values = self.fitness.do(problem, F, cv=cv)
        fitness, dist = values["fitness"], values["dist"]

        # 挂到个体上，交配选择直接复用，省掉每代一次 O(n²) 距离计算
        pop.set("SPEA2_F", fitness)

        survivors = np.flatnonzero(fitness < 1.0).tolist()   # R = 0 → 非支配

        if len(survivors) > n_survive:
            while len(survivors) > n_survive:
                survivors.pop(self._truncate_index(dist, survivors))
        elif len(survivors) < n_survive:
            rest = np.setdiff1d(np.arange(len(pop)), np.asarray(survivors, dtype=int))
            order = np.argsort(fitness[rest], kind="stable")
            survivors.extend(rest[order[: n_survive - len(survivors)]].tolist())

        return pop[np.asarray(survivors, dtype=int)]

    @staticmethod
    def _truncate_index(dist: np.ndarray, survivors: list[int]) -> int:
        """返回应被删除的个体在 ``survivors`` 中的局部下标。

        SPEA2 的截断规则：删除"到最近邻距离最小"的个体；平手时比较次近邻，
        再平手比较第三近邻……等价于对排好序的距离向量做字典序比较。

        只在非支配解**超额**时被调用。参数固定为：``dist`` 是合并集合的两两距离
        矩阵 (n, n)，``survivors`` 是当前存活的**全局**下标列表。
        """
        D = np.sort(dist[np.ix_(survivors, survivors)], axis=1)
        # lexsort 的最后一个键是主键：主键取"最近邻距离"，其后依次是次近邻…
        return int(np.lexsort(D.T[::-1])[0])


# ----------------------------------------------------------------------------
# 步骤 4：交配选择
# ----------------------------------------------------------------------------
class Spea2MatingSelection(Operator):
    """SPEA2 交配选择：二元锦标赛，适应度小者胜，完全平手时随机。"""

    def __init__(self, fitness: Spea2Fitness | None = None, pressure: int = 2):
        super().__init__()
        self.fitness = fitness if fitness is not None else Spea2Fitness()
        self.pressure = int(pressure)

    def do(self, problem, pop, n_select, n_parents=2, random_state=None, **kwargs) -> np.ndarray:
        n = len(pop)
        fit = pop.get("SPEA2_F")
        if fit is None:  # 尚未赋值（例如外部直接调用本算子）→ 现算
            fit = self.fitness.do(problem, pop.get("F"))["fitness"]
        key = np.asarray(fit, dtype=float)

        cand = random_state.integers(0, n, size=(n_select, n_parents, self.pressure))
        winners = np.empty((n_select, n_parents), dtype=int)
        for slot in range(n_parents):
            pick = cand[:, slot, 0]
            for j in range(1, self.pressure):
                challenger = cand[:, slot, j]
                better = key[challenger] < key[pick]
                tie = key[challenger] == key[pick]
                coin = random_state.random(n_select) < 0.5
                pick = np.where(better | (tie & coin), challenger, pick)
            winners[:, slot] = pick
        return winners


# ----------------------------------------------------------------------------
# 骨架：把上面四个算子串成一代
# ----------------------------------------------------------------------------
class MyMOEA(Algorithm):
    """SPEA2 的 pymoo 接入层。

    Parameters
    ----------
    pop_size : int
        种群（档案）规模 μ；每代产生同规模子代，合并后截断回 μ。
    sampling, crossover, mutation : pymoo Operator, optional
        采样 / 重组 / 变异算子，缺省 FloatRandomSampling / SBX(0.9, 15) / PM(20)。
    fitness, survival, mating : Operator, optional
        三个 SPEA2 算子。传入自己的子类实例即可替换对应步骤，其余代码不用改。
    **kwargs
        透传给 pymoo Algorithm（seed / callback / display / save_history 等）。

    Notes
    -----
    传入的 ``survival`` / ``mating`` 若带 ``fitness`` 属性，会被统一成本骨架自己的
    适应度算子，避免出现两套参数不同的 ``Spea2Fitness``（那样 ``SPEA2_F`` 的语义会
    不一致，交配选择会读到错的适应度）。
    """

    def __init__(
        self,
        pop_size: int = 100,
        sampling=None,
        crossover=None,
        mutation=None,
        fitness=None,
        survival=None,
        mating=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pop_size = int(pop_size)
        self.sampling = sampling if sampling is not None else FloatRandomSampling()
        self.crossover = crossover if crossover is not None else SBX(prob=0.9, eta=15)
        self.mutation = mutation if mutation is not None else PM(eta=20)

        self.fitness = fitness if fitness is not None else Spea2Fitness()
        self.survival = (
            survival if survival is not None else Spea2EnvironmentalSelection(self.fitness)
        )
        self.mating = (
            mating if mating is not None else Spea2MatingSelection(self.fitness)
        )
        # 统一适应度算子：保证"选择时写进去的 SPEA2_F"与"交配时读出来的"同源
        for operator in (self.survival, self.mating):
            if hasattr(operator, "fitness"):
                operator.fitness = self.fitness

    # ------------------------------------------------------------------
    # 生命周期钩子
    # ------------------------------------------------------------------
    def _initialize_infill(self) -> Population:
        # 必须显式注入 random_state：pymoo 的 Operator 在未传入时会新建
        # default_rng(None)，即每次调用取系统熵，导致结果不可复现。
        return self.sampling(self.problem, self.pop_size, random_state=self.random_state)

    def _initialize_advance(self, infills=None, **kwargs) -> None:
        self.pop = infills
        # 初始种群没有经过环境选择，这里补一次适应度，供第一代锦标赛使用
        self.pop.set("SPEA2_F", self._fitness_of(infills))

    def _infill(self) -> Population:
        # SBX 一次交配产生 2 个子代，故只需 ceil(pop_size/2) 组父代
        n_matings = math.ceil(self.pop_size / self.crossover.n_offsprings)
        parents = self.mating.do(
            self.problem,
            self.pop,
            n_select=n_matings,
            n_parents=self.crossover.n_parents,
            random_state=self.random_state,
        )
        offspring = self.crossover(
            self.problem, self.pop, parents=parents, random_state=self.random_state
        )
        offspring = self.mutation(self.problem, offspring, random_state=self.random_state)
        # 奇数种群时多出 1 个子代，截断以保持每代评估次数恒为 pop_size
        return offspring[: self.pop_size]

    def _advance(self, infills=None, **kwargs) -> None:
        if infills is None:  # 理论上不会发生，防御性处理
            return
        merged = Population.merge(self.pop, infills)
        self.pop = self.survival.do(
            self.problem,
            merged,
            n_survive=self.pop_size,
            cv=self._constraint_violation(merged),
            random_state=self.random_state,
        )

    def _set_optimum(self) -> None:
        """输出档案中的可行非支配解。"""
        if self.pop is None or len(self.pop) == 0:
            self.opt = None
            return

        fit = self.pop.get("SPEA2_F")
        if fit is not None:
            fit = np.asarray(fit, dtype=float)
            nd = np.flatnonzero(fit < 1.0)      # R = 0 → 非支配
            if nd.size:
                self.opt = self.pop[nd]
            else:
                # 无可行解：退化为"适应度最好（CV 最小）"的单个解
                self.opt = self.pop[[int(np.argmin(fit))]]
            return

        # 兜底：个体上没有适应度属性时，退回非支配排序
        F = self.pop.get("F")
        if F is None:
            self.opt = None
            return
        F = np.atleast_2d(np.asarray(F, dtype=float))
        cv = self._constraint_violation(self.pop)
        feasible = np.flatnonzero(cv <= FEAS_TOL)
        if feasible.size == 0:
            self.opt = self.pop[[int(np.argmin(cv))]]
            return
        nd = NonDominatedSorting().do(F[feasible], only_non_dominated_front=True)
        self.opt = self.pop[feasible[np.asarray(nd, dtype=int)]]

    # ------------------------------------------------------------------
    # 小工具
    # ------------------------------------------------------------------
    def _fitness_of(self, pop: Population) -> np.ndarray:
        values = self.fitness.do(
            self.problem,
            pop.get("F"),
            cv=self._constraint_violation(pop),
            random_state=self.random_state,
        )
        return values["fitness"]

    @staticmethod
    def _constraint_violation(pop: Population) -> np.ndarray | None:
        """返回总约束违反度 CV；无约束问题返回 None（下游按纯 SPEA2 处理）。"""
        cv = pop.get("CV")
        if cv is None:
            return None
        cv = np.asarray(cv, dtype=float)
        if cv.ndim == 1:
            cv = cv.reshape(len(pop), -1)
        if cv.shape[1] == 0:
            return None
        return np.nansum(cv, axis=1)
