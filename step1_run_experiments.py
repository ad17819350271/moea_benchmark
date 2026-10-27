#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
step1_run_experiments.py
========================
MOEA 基准实验第一阶段：多核并行执行 N 次独立重复实验，落盘原始解集与收敛历史。

技术栈
------
pymoo（基准问题 / 算子 / 算法） + joblib（多核并行） + numpy（数据落盘）

设计要点
--------
1. 独立重复：默认 31 次（对应中位数第 16 名）。随机种子由
   SeedSequence([base_seed, problem_idx, run]) 派生，只与（问题, 重复号）有关，
   因此同一问题上各算法共享同一初始种群（common random numbers），
   可降低配对检验的方差。
2. 公平预算：同一目标维度下所有算法使用相同 pop_size 与 n_gen，
   每代评估次数恒为 pop_size，总评估次数严格相等。
   pop_size 与 das-dennis 参考方向数必须精确匹配，否则 pymoo 会静默调整
   种群规模，破坏公平性 —— 本脚本对此做了硬校验。
3. 归一化：以参考前沿（Pareto front）的包围盒 ideal/nadir 做目标空间归一化，
   归一化常数写入 results/meta/，供 step2/step3 复用，保证全流程一致。
4. 收敛历史：每代记录 IGD / HV / 非支配解个数，供 step3 画收敛曲线。
5. 断点续跑：默认跳过已存在的 .npz；--force 覆盖。

输出结构
--------
    results/meta/experiment.json              实验配置与预算
    results/meta/algorithms.json              算法清单
    results/meta/problems/<name>.json         问题元信息与归一化常数
    results/meta/problems/<name>_pf.npy       参考前沿（原始目标空间）
    results/raw/<problem>/<algo>/run_XX.npz   F, X, 收敛历史, seed, 耗时
    results/manifest.csv                      全部运行的状态清单

用法
----
    python step1_run_experiments.py --preset quick     # 冒烟测试，约 1 分钟
    python step1_run_experiments.py                    # 标准实验：10 问题 × 6 算法 × 31 次
    python step1_run_experiments.py --n-jobs 12
    python step1_run_experiments.py --problems zdt1,dtlz2 --runs 5
    python step1_run_experiments.py --force            # 覆盖重跑
"""

from __future__ import annotations

import os

# 单线程 BLAS：避免 joblib 多进程与 BLAS 内部线程池叠加造成 CPU 超订
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "1")

import argparse
import json
import math
import platform
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pymoo
from joblib import Parallel, delayed
from joblib.externals.loky.process_executor import TerminatedWorkerError

from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.rvea import RVEA
from pymoo.algorithms.moo.spea2 import SPEA2
from pymoo.core.callback import Callback
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from pymoo.termination import get_termination
from pymoo.util.ref_dirs import get_reference_directions

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from algorithms.moalo import MOALO  # noqa: E402
from algorithms.mssa import MSSA  # noqa: E402
from algorithms.my_moea import MyMOEA  # noqa: E402

# ----------------------------------------------------------------------------
# 实验配置
# ----------------------------------------------------------------------------
RESULTS_DIR = ROOT / "results"

#: 参考前沿采样点数上限（DTLZ7 原始前沿有 9409 点，必须降采样）
REF_PF_POINTS = 500
#: HV 参考点：归一化目标空间中各维取 1.1（即比参考前沿的 nadir 多留 10% 余量）。
#: 注意不要写成 1.0 + factor，否则参考点会退到 2.1，HV 失去区分度。
HV_REF_POINT = 1.1
#: 偏好区域（ROI）参考点：归一化目标空间正中；ROI 取离它最近的前 rho 比例前沿点。
ROI_REF_POINT = 0.5
ROI_RHO = 0.1

ZDT = ["zdt1", "zdt2", "zdt3", "zdt4", "zdt6"]
DTLZ = ["dtlz1", "dtlz2", "dtlz3", "dtlz4", "dtlz7"]
#: 种子索引的**固定基准**。种子必须只依赖（问题, 重复号），与本次跑了哪些问题无关；
#: 若用 ``enumerate(problems)``，``--problems zdt1,dtlz2`` 会让 dtlz2 的索引从 7 变成 1，
#: 种子随之改变，与全量实验不可比。
ALL_PROBLEMS = ZDT + DTLZ

PRESETS: dict[str, dict] = {
    "quick": {
        "n_runs": 5,
        "pop_2obj": 50,
        "gen_2obj": 60,
        "pop_3obj": 45,
        "gen_3obj": 80,
        "problems": ["zdt1", "zdt2", "dtlz1", "dtlz2"],
    },
    "standard": {
        "n_runs": 31,
        "pop_2obj": 100,
        "gen_2obj": 250,
        "pop_3obj": 91,
        "gen_3obj": 400,
        "problems": ZDT + DTLZ,
    },
    "full": {
        "n_runs": 51,
        "pop_2obj": 100,
        "gen_2obj": 500,
        "pop_3obj": 91,
        "gen_3obj": 800,
        "problems": ZDT + DTLZ,
    },
}

#: 算法集合；第一个是"本文算法"，step2 以它为显著性检验的参照
ALGORITHMS = ["MyMOEA", "NSGA2", "NSGA3", "MOEAD", "RVEA", "SPEA2", "MSSA", "MOALO"]

ALGORITHM_DESC = {
    "MyMOEA": "SPEA2 with pluggable selection operators (this work)",
    "NSGA2": "Non-dominated sorting genetic algorithm II",
    "NSGA3": "Non-dominated sorting genetic algorithm III (reference-point based)",
    "MOEAD": "Multi-objective evolutionary algorithm based on decomposition",
    "RVEA": "Reference vector guided evolutionary algorithm",
    "SPEA2": "Strength Pareto evolutionary algorithm 2",
    "MSSA": "Multi-objective salp swarm algorithm (external archive)",
    "MOALO": "Multi-objective ant lion optimizer (external archive)",
}


# ----------------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------------
def das_dennis_size(n_obj: int, n_partitions: int) -> int:
    """das-dennis 参考方向个数 C(p + m - 1, m - 1)。"""
    return math.comb(n_partitions + n_obj - 1, n_obj - 1)


def ref_dirs_for(n_obj: int, pop_size: int) -> np.ndarray:
    """构造与 pop_size 精确匹配的 das-dennis 参考方向。

    NSGA-III / MOEAD / RVEA 的种群规模由参考方向数决定。若两者不匹配，
    pymoo 会静默改写 pop_size，导致不同算法的评估预算不一致。此处硬校验。
    """
    for p in range(1, 200):
        n = das_dennis_size(n_obj, p)
        if n == pop_size:
            return get_reference_directions("das-dennis", n_obj, n_partitions=p)
        if n > pop_size:
            break
    valid = [das_dennis_size(n_obj, p) for p in range(1, 20)]
    raise ValueError(
        f"pop_size={pop_size} 不是 {n_obj} 目标下合法的 das-dennis 方向数；"
        f"请改用其中之一：{valid}"
    )


def reference_front(problem, n_max: int = REF_PF_POINTS) -> np.ndarray:
    """获取参考 Pareto 前沿。

    pymoo 0.6.x 中各问题 _calc_pareto_front 的签名不一致
    （ZDT1/6 用 n_pareto_points，ZDT3/DTLZ7 用 n_points，DTLZ1-4 用 ref_dirs），
    因此按 TypeError 依次回退，最后再按需降采样。
    """
    n_obj = problem.n_obj
    candidates = [
        {"ref_dirs": get_reference_directions("das-dennis", n_obj, n_partitions=25 if n_obj == 3 else 99)},
        {"n_pareto_points": n_max},
        {"n_points": n_max},
        {},
    ]
    pf = None
    for kwargs in candidates:
        try:
            pf = problem.pareto_front(**kwargs)
            break
        except TypeError:
            continue
    if pf is None:
        raise RuntimeError(f"无法为问题 {problem} 生成参考前沿")

    pf = np.asarray(pf, dtype=float)
    if pf.ndim == 1:
        pf = pf[None, :]

    # DTLZ7 的 n_points 参数被忽略（返回 9409 点网格），此处统一降采样
    if len(pf) > n_max:
        idx = np.unique(np.linspace(0, len(pf) - 1, n_max).round().astype(int))
        pf = pf[idx]
    return pf


def build_algorithm(name: str, pop_size: int, n_obj: int, seed: int):
    """按名称构造算法实例。所有算法共享 pop_size / seed 以保证公平与可复现。"""
    if name == "MyMOEA":
        return MyMOEA(pop_size=pop_size, seed=seed)
    if name == "NSGA2":
        return NSGA2(pop_size=pop_size, seed=seed)
    if name == "SPEA2":
        return SPEA2(pop_size=pop_size, seed=seed)
    if name == "MSSA":
        return MSSA(pop_size=pop_size, seed=seed)
    if name == "MOALO":
        return MOALO(pop_size=pop_size, seed=seed)

    # 以下三种算法依赖参考方向，种群规模必须与方向数精确匹配
    ref_dirs = ref_dirs_for(n_obj, pop_size)
    if name == "NSGA3":
        return NSGA3(pop_size=pop_size, ref_dirs=ref_dirs, seed=seed)
    if name == "MOEAD":
        return MOEAD(
            ref_dirs=ref_dirs,
            n_neighbors=min(20, len(ref_dirs) - 1),
            prob_neighbor_mating=0.9,
            seed=seed,
        )
    if name == "RVEA":
        return RVEA(ref_dirs=ref_dirs, seed=seed)
    raise ValueError(f"未知算法：{name}")


class ConvergenceRecorder(Callback):
    """每代记录归一化空间下的 IGD / HV / 非支配解个数。"""

    def __init__(self, pf_norm: np.ndarray, ideal: np.ndarray, span: np.ndarray, hv_ref: np.ndarray):
        super().__init__()
        self._igd = IGD(pf_norm)
        self._hv = HV(ref_point=hv_ref)
        self._ideal = ideal
        self._span = span
        self.gens: list[int] = []
        self.igd: list[float] = []
        self.hv: list[float] = []
        self.n_nd: list[int] = []

    def notify(self, algorithm) -> None:
        opt = algorithm.opt
        F = None if opt is None or len(opt) == 0 else opt.get("F")
        self.gens.append(int(algorithm.n_gen))

        # 空解集时 pymoo 的 IGD 会返回 0.0（看似完美），必须显式拦截
        if F is None or len(F) == 0:
            self.igd.append(float("inf"))
            self.hv.append(0.0)
            self.n_nd.append(0)
            return

        Fn = (np.atleast_2d(np.asarray(F, dtype=float)) - self._ideal) / self._span
        self.igd.append(float(self._igd(Fn)))
        self.hv.append(float(self._hv(Fn)))
        self.n_nd.append(int(len(F)))


def scan_existing(tasks: list[dict]) -> list[dict]:
    """为已存在的 .npz 回填清单行。

    续跑时若不回填，manifest 只会记录本次新跑的任务，已完成的部分会从清单里消失。
    """
    rows = []
    for task in tasks:
        path = Path(task["path"])
        if not path.exists():
            continue
        row = {
            "problem": task["problem"],
            "algorithm": task["algorithm"],
            "run": task["run"],
            "seed": task["seed"],
            "ok": False,
            "path": str(path),
            "exec_time": np.nan,
            "n_evals": -1,
            "wall": np.nan,
            "error": "",
        }
        try:
            with np.load(path) as data:
                row["exec_time"] = float(data["exec_time"])
                row["n_evals"] = int(data["n_evals"])
                row["seed"] = int(data["seed"])
                row["ok"] = True
        except Exception:  # noqa: BLE001 - 损坏文件按失败记录，交由 --force 重跑
            row["error"] = "已存在的 npz 无法读取"
        rows.append(row)
    return rows


def run_tasks_resilient(pending: list[dict], n_jobs: int, chunk_size: int = 64) -> list[dict]:
    """分块并行执行，并在 worker 被系统回收时自动降级重试。

    joblib 的 loky 执行器只要有一个 worker 被杀（内存压力、驱动问题等），
    整个 Parallel 调用就会抛 TerminatedWorkerError，已排队但未执行的任务全部作废。
    对动辄几十分钟的基准实验来说这是不可接受的，因此：
      - 按 chunk_size 分块提交，已完成的结果随 .npz 落盘；
      - 某块崩溃时只重跑该块中尚未落盘的任务，并把块大小减半；
      - 缩到单任务仍崩溃，则判定该任务不可执行，记录失败后跳过，不阻塞整体。
    """
    records: list[dict] = []
    queue = list(pending)
    size = max(1, chunk_size)
    crashes = 0

    while queue:
        chunk = queue[:size]
        try:
            out = Parallel(n_jobs=min(n_jobs, len(chunk)), backend="loky", verbose=5,
                           batch_size=1)(delayed(run_single)(t) for t in chunk)
            records.extend(out)
            queue = queue[len(chunk):]
            size = min(chunk_size, size * 2)  # 成功后逐步恢复到正常批量
        except TerminatedWorkerError:
            crashes += 1
            finished = [t for t in chunk if Path(t["path"]).exists()]
            rest = [t for t in chunk if not Path(t["path"]).exists()]
            records.extend(scan_existing(finished))
            queue = rest + queue[len(chunk):]

            if not rest:
                continue
            if len(rest) == len(chunk):
                if size == 1:
                    task = queue.pop(0)
                    records.append(
                        {
                            "problem": task["problem"],
                            "algorithm": task["algorithm"],
                            "run": task["run"],
                            "seed": task["seed"],
                            "ok": False,
                            "path": str(task["path"]),
                            "exec_time": np.nan,
                            "n_evals": -1,
                            "wall": np.nan,
                            "error": "worker 进程被系统终止（已降到单任务仍复现）",
                        }
                    )
                    print(f"[跳过] {task['problem']}/{task['algorithm']}/run{task['run']:02d} "
                          f"反复导致 worker 终止")
                else:
                    size = max(1, size // 2)
                    print(f"[降级] worker 终止（累计 {crashes} 次），块大小降为 {size}")
            else:
                size = max(1, min(size, len(rest)))
                print(f"[重试] worker 终止（累计 {crashes} 次），本块已完成 "
                      f"{len(finished)}/{len(chunk)}，重跑剩余 {len(rest)}")

    return records


def run_single(task: dict) -> dict:
    """执行一次独立实验并落盘。必须定义在模块级以便 joblib/loky 序列化。"""
    t0 = time.time()
    out = {
        "problem": task["problem"],
        "algorithm": task["algorithm"],
        "run": task["run"],
        "seed": task["seed"],
        "ok": False,
        "path": str(task["path"]),
        "exec_time": np.nan,
        "n_evals": -1,
        "wall": np.nan,
        "error": "",
    }

    try:
        np.random.seed(task["seed"])  # 兜底：部分算子会退回全局 RNG
        problem = get_problem(task["problem"])
        algorithm = build_algorithm(task["algorithm"], task["pop_size"], problem.n_obj, task["seed"])
        recorder = ConvergenceRecorder(task["pf_norm"], task["ideal"], task["span"], task["hv_ref"])

        res = minimize(
            problem,
            algorithm,
            get_termination("n_gen", task["n_gen"]),
            seed=task["seed"],
            verbose=False,
            callback=recorder,
        )

        F = res.F if res.F is not None else np.empty((0, problem.n_obj))
        X = res.X if res.X is not None else np.empty((0, problem.n_var))
        F = np.atleast_2d(np.asarray(F, dtype=float))
        X = np.atleast_2d(np.asarray(X, dtype=float))
        n_evals = int(getattr(res.algorithm.evaluator, "n_eval", -1))

        path = Path(task["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            F=F,
            X=X,
            gen=np.asarray(recorder.gens, dtype=int),
            igd_hist=np.asarray(recorder.igd, dtype=float),
            hv_hist=np.asarray(recorder.hv, dtype=float),
            n_nd_hist=np.asarray(recorder.n_nd, dtype=int),
            seed=np.asarray(task["seed"], dtype=np.int64),
            exec_time=np.asarray(res.exec_time, dtype=float),
            n_evals=np.asarray(n_evals, dtype=np.int64),
            pop_size=np.asarray(task["pop_size"], dtype=np.int64),
            n_gen=np.asarray(task["n_gen"], dtype=np.int64),
        )

        out.update(ok=True, exec_time=float(res.exec_time), n_evals=n_evals)

    except Exception:  # noqa: BLE001 - 单次失败不应中断整个实验
        out["error"] = traceback.format_exc(limit=6)

    out["wall"] = time.time() - t0
    return out


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="MOEA 基准实验：并行执行多次独立重复实验",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--preset", choices=sorted(PRESETS), default="standard", help="实验规模预设")
    ap.add_argument("--problems", type=str, default=None, help="逗号分隔的问题名，覆盖预设")
    ap.add_argument("--algorithms", type=str, default=None, help="逗号分隔的算法名，覆盖默认集合")
    ap.add_argument("--runs", type=int, default=None, help="独立重复次数，覆盖预设")
    ap.add_argument(
        "--n-jobs",
        type=int,
        default=min(os.cpu_count() or 1, 8),
        help="并行进程数（-1 表示用满所有核）",
    )
    ap.add_argument("--seed", type=int, default=2026, help="全局基础种子")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的运行结果（默认跳过）")
    ap.add_argument("--chunk-size", type=int, default=64, help="分块提交的任务数，崩溃时自动减半")
    ap.add_argument("--dry-run", action="store_true", help="只打印任务清单，不执行")
    return ap.parse_args(argv)


def prepare_meta(problems: list[str], algorithms: list[str], preset_cfg: dict,
                 n_runs: int, base_seed: int) -> dict:
    """生成 meta 目录：参考前沿、归一化常数、实验配置。"""
    meta_dir = RESULTS_DIR / "meta"
    prob_dir = meta_dir / "problems"
    prob_dir.mkdir(parents=True, exist_ok=True)

    problems_meta = {}
    for name in problems:
        problem = get_problem(name)
        pf = reference_front(problem)

        ideal = pf.min(axis=0)
        nadir = pf.max(axis=0)
        span = np.where(nadir - ideal > 1e-12, nadir - ideal, 1.0)

        np.save(prob_dir / f"{name}_pf.npy", pf)

        budget = (
            {"pop_size": preset_cfg["pop_2obj"], "n_gen": preset_cfg["gen_2obj"]}
            if problem.n_obj == 2
            else {"pop_size": preset_cfg["pop_3obj"], "n_gen": preset_cfg["gen_3obj"]}
        )
        # 提前校验参考方向数，避免 pymoo 静默改写种群规模
        ref_dirs_for(problem.n_obj, budget["pop_size"])

        info = {
            "name": name,
            "n_var": int(problem.n_var),
            "n_obj": int(problem.n_obj),
            "n_ieq_constr": int(problem.n_ieq_constr),
            "n_eq_constr": int(problem.n_eq_constr),
            "xl": np.asarray(problem.xl, dtype=float).tolist(),
            "xu": np.asarray(problem.xu, dtype=float).tolist(),
            "ideal": ideal.tolist(),
            "nadir": nadir.tolist(),
            "span": span.tolist(),
            "pf_size": int(len(pf)),
            "pop_size": int(budget["pop_size"]),
            "n_gen": int(budget["n_gen"]),
        }
        problems_meta[name] = info
        with open(prob_dir / f"{name}.json", "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2, ensure_ascii=False)

    experiment = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "preset": preset_cfg.get("_name", ""),
        "n_runs": int(n_runs),
        "base_seed": int(base_seed),
        "ref_pf_points": REF_PF_POINTS,
        "hv_ref_point": HV_REF_POINT,
        # 偏好区域（ROI）定义，供 step2 计算 R-IGD / R-HV
        "roi_ref_point": ROI_REF_POINT,
        "roi_rho": ROI_RHO,
        "problems": problems,
        "algorithms": list(algorithms),
        "pymoo_version": pymoo.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    with open(meta_dir / "experiment.json", "w", encoding="utf-8") as fh:
        json.dump(experiment, fh, indent=2, ensure_ascii=False)
    with open(meta_dir / "algorithms.json", "w", encoding="utf-8") as fh:
        json.dump(
            {name: ALGORITHM_DESC.get(name, "") for name in algorithms}, fh, indent=2, ensure_ascii=False
        )

    return {"problems": problems_meta, "experiment": experiment}


def build_tasks(problems_meta: dict, problems: list[str], algorithms: list[str], n_runs: int,
                base_seed: int):
    """构造任务列表。种子只依赖 (base_seed, problem_idx, run)，各算法共享初始种群。"""
    tasks = []
    for pname in problems:
        pi = ALL_PROBLEMS.index(pname) if pname in ALL_PROBLEMS else problems.index(pname)
        info = problems_meta[pname]
        prob_dir = RESULTS_DIR / "meta" / "problems"
        pf = np.load(prob_dir / f"{pname}_pf.npy")
        ideal = np.asarray(info["ideal"], dtype=float)
        span = np.asarray(info["span"], dtype=float)
        pf_norm = (pf - ideal) / span
        hv_ref = np.full(info["n_obj"], HV_REF_POINT)

        for aname in algorithms:
            for run in range(n_runs):
                seed = int(
                    np.random.SeedSequence([base_seed, pi, run]).generate_state(1)[0] % (2**31 - 1)
                )
                tasks.append(
                    {
                        "problem": pname,
                        "algorithm": aname,
                        "run": run,
                        "seed": seed,
                        "pop_size": info["pop_size"],
                        "n_gen": info["n_gen"],
                        "pf_norm": pf_norm,
                        "ideal": ideal,
                        "span": span,
                        "hv_ref": hv_ref,
                        "path": RESULTS_DIR / "raw" / pname / aname / f"run_{run:02d}.npz",
                    }
                )
    return tasks


def main(argv=None) -> int:
    args = parse_args(argv)

    preset_cfg = dict(PRESETS[args.preset])
    preset_cfg["_name"] = args.preset
    problems = args.problems.split(",") if args.problems else list(preset_cfg["problems"])
    problems = [p.strip().lower() for p in problems if p.strip()]
    algorithms = args.algorithms.split(",") if args.algorithms else list(ALGORITHMS)
    algorithms = [a.strip() for a in algorithms if a.strip()]
    n_runs = int(args.runs if args.runs is not None else preset_cfg["n_runs"])

    unknown = [a for a in algorithms if a not in ALGORITHMS]
    if unknown:
        print(f"[错误] 未知算法：{unknown}，可选：{ALGORITHMS}")
        return 2

    print("=" * 78)
    print("MOEA 基准实验 · step1")
    print("=" * 78)
    print(f"pymoo {pymoo.__version__} | numpy {np.__version__} | python {platform.python_version()}")
    print(f"预设      : {args.preset}  (独立重复 {n_runs} 次)")
    print(f"问题      : {len(problems)} 个 -> {', '.join(problems)}")
    print(f"算法      : {len(algorithms)} 个 -> {', '.join(algorithms)}")
    print(f"并行进程  : {args.n_jobs}")
    print(f"基础种子  : {args.seed}")

    # 若已有旧配置，提示可能混入不一致的结果
    old_meta = RESULTS_DIR / "meta" / "experiment.json"
    if old_meta.exists():
        try:
            old = json.loads(old_meta.read_text(encoding="utf-8"))
            if old.get("n_runs") != n_runs or old.get("preset") != args.preset:
                print(
                    f"[警告] 已有实验配置 preset={old.get('preset')} n_runs={old.get('n_runs')}，"
                    f"与本次不一致；旧结果将被复用（除非 --force）。"
                )
        except (json.JSONDecodeError, OSError):
            pass

    meta = prepare_meta(problems, algorithms, preset_cfg, n_runs, args.seed)
    tasks = build_tasks(meta["problems"], problems, algorithms, n_runs, args.seed)

    # 断点续跑：默认跳过已完成
    pending = tasks
    if not args.force:
        pending = [t for t in tasks if not Path(t["path"]).exists()]
    skipped = len(tasks) - len(pending)

    print(f"总任务    : {len(tasks)}  (待执行 {len(pending)}，跳过 {skipped})")
    print("预算      :", end=" ")
    for pname in problems:
        info = meta["problems"][pname]
        print(f"{pname.upper()}({info['n_obj']}obj,pop={info['pop_size']},gen={info['n_gen']})", end=" ")
    print("\n" + "-" * 78)

    if args.dry_run:
        for t in pending[:20]:
            print(f"  {t['problem']:6s} {t['algorithm']:7s} run={t['run']:02d} seed={t['seed']}")
        if len(pending) > 20:
            print(f"  ... 其余 {len(pending) - 20} 条")
        return 0

    if not pending:
        print("没有待执行的任务。使用 --force 可覆盖重跑。")
        return 0

    t_start = time.time()
    done = run_tasks_resilient(pending, args.n_jobs, chunk_size=args.chunk_size)
    wall = time.time() - t_start

    # 回填已完成任务（续跑场景），保证清单完整
    records = ([] if args.force else scan_existing(tasks)) + done

    manifest_path = RESULTS_DIR / "manifest.csv"
    new_df = pd.DataFrame(records)
    if manifest_path.exists():
        try:
            old_df = pd.read_csv(manifest_path)
            new_df = pd.concat([old_df, new_df], ignore_index=True)
        except (pd.errors.EmptyDataError, KeyError):
            pass
    new_df = new_df.drop_duplicates(subset=["problem", "algorithm", "run"], keep="last")
    new_df = new_df.sort_values(["problem", "algorithm", "run"]).reset_index(drop=True)
    new_df.to_csv(manifest_path, index=False)

    ok = int(new_df["ok"].sum())
    bad = int((~new_df["ok"].astype(bool)).sum())
    print("-" * 78)
    print(f"完成：成功 {ok} / {len(new_df)}，失败 {bad}，本次墙钟 {wall / 60:.1f} min")

    if "exec_time" in new_df and ok:
        stat = (
            new_df[new_df["ok"]]
            .groupby("algorithm")["exec_time"]
            .agg(["count", "mean", "max"])
            .sort_values("mean", ascending=False)
        )
        print("\n单次求解耗时（秒）：")
        for name, row in stat.iterrows():
            print(f"  {name:8s} n={int(row['count']):4d}  mean={row['mean']:7.2f}  max={row['max']:7.2f}")

    if bad:
        print("\n失败样例：")
        for _, row in new_df[~new_df["ok"].astype(bool)].head(3).iterrows():
            print(f"  [{row['problem']}/{row['algorithm']}/run{row['run']}]")
            print("  " + str(row["error"]).replace("\n", "\n  ")[:1500])

    print(f"\n原始数据：{RESULTS_DIR / 'raw'}")
    print(f"任务清单：{manifest_path}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
