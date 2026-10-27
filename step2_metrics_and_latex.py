#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
step2_metrics_and_latex.py
==========================
MOEA 基准实验第二阶段：归一化目标空间、计算 IGD/IGD+/GD/HV、
Wilcoxon 符号秩检验（Holm 校正）、Friedman 检验，并一键导出 LaTeX 表格。

技术栈
------
numpy + scipy（指标与统计检验） + pandas（数据整理与 LaTeX 导出） + pymoo（IGD/HV 官方实现）

方法学约定
----------
1. 归一化：以参考前沿的包围盒把目标空间映射到 [0,1]^m
       F' = (F - ideal) / (nadir - ideal),  ideal/nadir 取自参考前沿本身
   这样 IGD/HV 在不同问题之间才可比；归一化常数由 step1 写入 meta 并在此复用。
   HV 参考点取归一化空间中的 (1+0.1) 单位点。
2. 配对检验：同一重复号下的 31 次结果构成配对样本，对每个
   （问题, 指标, 基线算法）做双侧 Wilcoxon 符号秩检验，α=0.05。
   同一（问题, 指标）下对多个基线做 Holm–Bonferroni 校正，控制族错误率。
3. 效应量：同时报告 Cliff's delta（>0 表示本文算法更优），避免只依赖 p 值。
4. 全局检验：对每个指标，以"问题"为区组做 Friedman 检验，
   并给出各算法的平均秩（rank 1 = 最优）。

输出
----
    results/metrics/runs.csv          每次运行的原始指标（长表）
    results/metrics/summary.csv       按（问题, 算法, 指标）聚合的
                                      mean/std/var/median/iqr/min/max/range/cv
    results/metrics/wilcoxon.csv      配对检验明细（含 p、p_holm、Cliff's delta、结论）
    results/metrics/friedman.csv      各指标的 Friedman 检验结果
    results/tables/table_<metric>.tex            论文用表格片段（table* 环境）
    results/tables/table_<metric>_standalone.tex 可直接编译的独立文档
    results/tables/table_wilcoxon_<metric>.tex   p 值明细表
    results/tables/appendix_summary.tex          全量长表：均值/标准差/方差/中位数/IQR/极差

用法
----
    python step2_metrics_and_latex.py
    python step2_metrics_and_latex.py --ours MyMOEA --alpha 0.05
    python step2_metrics_and_latex.py --metrics igd,hv,igd_plus
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
META_DIR = RESULTS_DIR / "meta"
RAW_DIR = RESULTS_DIR / "raw"
METRIC_DIR = RESULTS_DIR / "metrics"
TABLE_DIR = RESULTS_DIR / "tables"

#: 指标定义：label 用于表格，better 指定优劣方向，kind 决定数值格式
METRIC_SPECS = {
    "igd": {"label": "IGD", "better": "min", "kind": "sci"},
    "igd_plus": {"label": "IGD$^{+}$", "better": "min", "kind": "sci"},
    "gd": {"label": "GD", "better": "min", "kind": "sci"},
    "hv": {"label": "HV", "better": "max", "kind": "fix"},
    "r_igd": {"label": "R-IGD", "better": "min", "kind": "sci"},
    "r_hv": {"label": "R-HV", "better": "max", "kind": "fix"},
}

#: 偏好区域（ROI）的参考点：归一化目标空间正中。
#: 注意不能写成"目标空间的一个立方盒"——3 目标问题的前沿是单纯形 sum f = 1，
#: (0.5,0.5,0.5) 到单纯形的距离是 0.29，盒内几乎没有前沿点（DTLZ7 实测 0 个）。
#: 因此 ROI 定义为"离参考点最近的 ρ 比例前沿点"，永远非空且与前沿形状无关。
ROI_REF_POINT = 0.5
ROI_RHO = 0.1


#: 论文中算法名的排版形式
DISPLAY_NAME = {
    "MyMOEA": "MyMOEA",
    # 消融对照：同一套算子、纯 SPEA2 截断（w = 0），用于隔离 d2 加权的作用
    "NSGA2": "NSGA-II",
    "NSGA3": "NSGA-III",
    "MOEAD": "MOEA/D",
    "RVEA": "RVEA",
    "SPEA2": "SPEA2",
    "MSSA": "MSSA",
    "MOALO": "MOALO",
}

#: 显著性标记。必须用空组 {}^{...} 起头：直接接在 10^{-3} 之后会构成
#: 双上标（Double superscript），LaTeX 会直接报错。
VERDICT_MARK = {"better": "{}^{+}", "worse": "{}^{-}", "similar": "{}^{\\approx}"}


# ----------------------------------------------------------------------------
# 指标计算
# ----------------------------------------------------------------------------
def _nearest_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A 中每个点到集合 B 的最近欧氏距离。"""
    diff = A[:, None, :] - B[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2)).min(axis=1)


def igd_plus(F: np.ndarray, pf: np.ndarray) -> float:
    """IGD+：只惩罚"未达到"参考前沿的部分，对已超越参考前沿的解不再计罚。"""
    if F.shape[0] == 0:
        return float("inf")
    diff = pf[:, None, :] - F[None, :, :]  # (|PF|, n, m)
    dist = np.sqrt((np.maximum(diff, 0.0) ** 2).sum(axis=2))
    return float(dist.min(axis=1).mean())


def gd(F: np.ndarray, pf: np.ndarray) -> float:
    """GD：解集到参考前沿的平均最近距离（衡量收敛性）。"""
    if F.shape[0] == 0:
        return float("inf")
    return float(_nearest_dist(F, pf).mean())


# ----------------------------------------------------------------------------
# 局部（偏好区域）指标 R-IGD / R-HV
# ----------------------------------------------------------------------------
def build_roi(pf_norm: np.ndarray, rho: float = ROI_RHO,
              ref: float = ROI_REF_POINT) -> dict:
    """构造偏好区域：离参考点 z 最近的 ⌈ρ·|PF|⌉ 个前沿点。

    返回 dict，含 ROI 前沿点 ``pf`` 及其包围盒 ``lo`` / ``hi``（R-HV 的参考点取 ``hi``）。
    """
    z = np.full(pf_norm.shape[1], ref, dtype=float)
    dist = np.linalg.norm(pf_norm - z, axis=1)
    k = max(1, int(np.ceil(rho * len(pf_norm))))
    sub = pf_norm[np.argsort(dist, kind="stable")[:k]]
    return {"pf": sub, "lo": sub.min(axis=0), "hi": sub.max(axis=0)}


def r_igd(F: np.ndarray, roi: dict) -> float:
    """R-IGD：只用 ROI 内的前沿点算 IGD（衡量偏好区内的收敛与密度）。"""
    sub = roi["pf"]
    if sub.shape[0] == 0:
        return float("nan")
    if F.shape[0] == 0:
        return float("inf")
    return float(_nearest_dist(sub, F).mean())


def r_hv(F: np.ndarray, roi: dict) -> float:
    """R-HV：把解裁剪进 ROI 包围盒后，以 ROI 最差角为参考点算 HV。

    劣于 ROI 最差角的解不贡献任何体积，先剔除；优于 ROI 最优角的解裁剪到盒边界，
    避免"远在偏好区之外的好解"把 R-HV 虚高。
    """
    if F.shape[0] == 0:
        return 0.0
    keep = np.all(F <= roi["hi"], axis=1)
    if not keep.any():
        return 0.0
    S = np.clip(F[keep], roi["lo"], roi["hi"])
    return float(HV(ref_point=roi["hi"])(S))


def compute_metrics(Fn: np.ndarray, pf_norm: np.ndarray, igd_ind: IGD, hv_ind: HV,
                    roi: dict | None = None) -> dict:
    """在归一化空间计算全部指标。空解集返回最差值而非 0。"""
    if Fn.shape[0] == 0:
        return {
            "igd": float("inf"), "igd_plus": float("inf"), "gd": float("inf"), "hv": 0.0,
            "r_igd": float("inf"), "r_hv": 0.0,
        }
    out = {
        "igd": float(igd_ind(Fn)),
        "igd_plus": igd_plus(Fn, pf_norm),
        "gd": gd(Fn, pf_norm),
        "hv": float(hv_ind(Fn)),
    }
    if roi is not None:
        out["r_igd"] = r_igd(Fn, roi)
        out["r_hv"] = r_hv(Fn, roi)
    else:
        out["r_igd"] = float("nan")
        out["r_hv"] = float("nan")
    return out


# ----------------------------------------------------------------------------
# 数据装载
# ----------------------------------------------------------------------------
def load_meta() -> dict:
    exp_path = META_DIR / "experiment.json"
    if not exp_path.exists():
        raise SystemExit(f"未找到 {exp_path}，请先运行 step1_run_experiments.py")
    experiment = json.loads(exp_path.read_text(encoding="utf-8"))

    problems = {}
    for name in experiment["problems"]:
        info = json.loads((META_DIR / "problems" / f"{name}.json").read_text(encoding="utf-8"))
        info["pf"] = np.load(META_DIR / "problems" / f"{name}_pf.npy")
        problems[name] = info
    return {"experiment": experiment, "problems": problems}


def collect_runs(meta: dict) -> pd.DataFrame:
    """遍历 results/raw，计算每次运行的指标。"""
    experiment = meta["experiment"]
    hv_ref_point = float(experiment.get("hv_ref_point", 1.1))

    rows = []
    for pname in experiment["problems"]:
        info = meta["problems"][pname]
        ideal = np.asarray(info["ideal"], dtype=float)
        span = np.asarray(info["span"], dtype=float)
        pf_norm = (info["pf"] - ideal) / span

        igd_ind = IGD(pf_norm)
        hv_ind = HV(ref_point=np.full(info["n_obj"], hv_ref_point))
        roi = build_roi(pf_norm, rho=float(experiment.get("roi_rho", ROI_RHO)),
                        ref=float(experiment.get("roi_ref_point", ROI_REF_POINT)))

        for aname in experiment["algorithms"]:
            run_dir = RAW_DIR / pname / aname
            if not run_dir.exists():
                print(f"[跳过] 缺少 {pname}/{aname}")
                continue
            for npz_path in sorted(run_dir.glob("run_*.npz")):
                with np.load(npz_path) as data:
                    F = np.atleast_2d(np.asarray(data["F"], dtype=float))
                    Fn = (F - ideal) / span if F.shape[0] else F
                    metrics = compute_metrics(Fn, pf_norm, igd_ind, hv_ind, roi)
                    rows.append(
                        {
                            "problem": pname,
                            "n_obj": info["n_obj"],
                            "algorithm": aname,
                            "run": int(npz_path.stem.split("_")[1]),
                            "seed": int(data["seed"]),
                            "n_gen": int(data["n_gen"]),
                            "n_evals": int(data["n_evals"]),
                            "n_solutions": int(F.shape[0]),
                            "exec_time": float(data["exec_time"]),
                            **metrics,
                        }
                    )
    if not rows:
        raise SystemExit("results/raw 下没有可用的运行结果，请先运行 step1_run_experiments.py")
    return pd.DataFrame(rows).sort_values(["problem", "algorithm", "run"]).reset_index(drop=True)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """按（问题, 算法, 指标）聚合为长表。

    包含集中趋势与全部离散度统计：
        mean / std / var      均值、样本标准差、样本方差（均取 ddof=1）
        median / iqr          中位数、四分位距（Q3−Q1，抗离群）
        min / max / range     最小值、最大值、极差（max−min）
        cv                    变异系数 std/|mean|（跨问题可比的无量纲离散度）
    """
    records = []
    for (pname, n_obj, aname), grp in runs.groupby(["problem", "n_obj", "algorithm"], sort=False):
        for metric in METRIC_SPECS:
            values = grp[metric].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size:
                mean = float(finite.mean())
                std = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
                q1, q3 = np.percentile(finite, [25.0, 75.0])
                vmin, vmax = float(finite.min()), float(finite.max())
                stats = {
                    "mean": mean,
                    "std": std,
                    "var": float(finite.var(ddof=1)) if finite.size > 1 else 0.0,
                    "median": float(np.median(finite)),
                    "min": vmin,
                    "max": vmax,
                    "range": vmax - vmin,
                    "iqr": float(q3 - q1),
                    "cv": std / abs(mean) if mean != 0 else float("nan"),
                }
            else:
                stats = {
                    k: float("nan")
                    for k in ("mean", "std", "var", "median", "min", "max", "range", "iqr", "cv")
                }
            records.append(
                {
                    "problem": pname,
                    "n_obj": int(n_obj),
                    "algorithm": aname,
                    "metric": metric,
                    "n": int(finite.size),
                    "n_runs": int(values.size),
                    **stats,
                }
            )
    return pd.DataFrame(records)


# ----------------------------------------------------------------------------
# 统计检验
# ----------------------------------------------------------------------------
def cliffs_delta(x: np.ndarray, y: np.ndarray, better: str) -> float:
    """Cliff's delta，正值表示 x 优于 y（考虑指标方向）。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size * y.size
    if n == 0:
        return 0.0
    if better == "min":
        n_better = int((x[:, None] < y[None, :]).sum())
        n_worse = int((x[:, None] > y[None, :]).sum())
    else:
        n_better = int((x[:, None] > y[None, :]).sum())
        n_worse = int((x[:, None] < y[None, :]).sum())
    return (n_better - n_worse) / n


def holm_correction(pvals: np.ndarray) -> np.ndarray:
    """Holm–Bonferroni 逐步校正，返回与输入同序的校正 p 值。"""
    pvals = np.asarray(pvals, dtype=float)
    n = pvals.size
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    adjusted = np.empty(n, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = (n - rank) * pvals[idx]
        running = max(running, value)
        adjusted[idx] = min(running, 1.0)
    return adjusted


def pairwise_wilcoxon(df: pd.DataFrame, meta: dict, ours: str, alpha: float) -> pd.DataFrame:
    """逐（问题, 指标, 基线）做配对 Wilcoxon 检验，并在同族内做 Holm 校正。"""
    experiment = meta["experiment"]
    algorithms = [a for a in experiment["algorithms"] if a != ours]
    records = []

    for pname in experiment["problems"]:
        for metric, spec in METRIC_SPECS.items():
            base = df[(df["problem"] == pname) & (df["algorithm"] == ours)][["run", metric]]
            base = base.set_index("run")[metric]

            family = []
            for aname in algorithms:
                other = df[(df["problem"] == pname) & (df["algorithm"] == aname)][["run", metric]]
                other = other.set_index("run")[metric]
                common = base.index.intersection(other.index)
                x = base.loc[common].to_numpy(dtype=float)
                y = other.loc[common].to_numpy(dtype=float)

                # 全为常数或完全相同的样本，wilcoxon 会抛错，直接判为无差异
                if x.size < 2 or np.allclose(x, y, equal_nan=True):
                    stat, p_value = np.nan, 1.0
                else:
                    try:
                        stat, p_value = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
                    except ValueError:
                        stat, p_value = np.nan, 1.0
                    if not np.isfinite(p_value):
                        p_value = 1.0

                delta = cliffs_delta(x, y, spec["better"])
                family.append(
                    {
                        "problem": pname,
                        "n_obj": int(meta["problems"][pname]["n_obj"]),
                        "metric": metric,
                        "ours": ours,
                        "baseline": aname,
                        "n_pairs": int(common.size),
                        "statistic": float(stat) if np.isfinite(stat) else np.nan,
                        "p_value": float(p_value),
                        "cliff_delta": float(delta),
                    }
                )

            p_holm = holm_correction(np.array([f["p_value"] for f in family]))
            for rec, p_adj in zip(family, p_holm):
                rec["p_holm"] = float(p_adj)
                if p_adj < alpha and rec["cliff_delta"] != 0:
                    rec["verdict"] = "better" if rec["cliff_delta"] > 0 else "worse"
                else:
                    rec["verdict"] = "similar"
                records.append(rec)

    return pd.DataFrame(records)


def friedman_tests(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """以问题为区组的 Friedman 检验 + 平均秩。"""
    experiment = meta["experiment"]
    algorithms = experiment["algorithms"]
    rows = []

    for metric, spec in METRIC_SPECS.items():
        pivot = df.pivot_table(index="problem", columns="algorithm", values=metric, aggfunc="mean")
        pivot = pivot.reindex(columns=algorithms).dropna()
        if pivot.shape[0] < 3 or pivot.shape[1] < 3:
            continue

        values = pivot.to_numpy(dtype=float)
        chi2, p_value = friedmanchisquare(*[values[:, j] for j in range(values.shape[1])])

        # rankdata 按升序排名；HV 越大越好，需取负
        ranks = np.array([rankdata(-row if spec["better"] == "max" else row) for row in values])
        for j, aname in enumerate(pivot.columns):
            rows.append(
                {
                    "metric": metric,
                    "algorithm": aname,
                    "mean_rank": float(ranks[:, j].mean()),
                    "friedman_chi2": float(chi2),
                    "friedman_p": float(p_value),
                    "dof": int(values.shape[1] - 1),
                    "n_blocks": int(values.shape[0]),
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# LaTeX 生成
# ----------------------------------------------------------------------------
def _num(value: float, bold: bool, digits: int = 2) -> str:
    text = f"{value:.{digits}f}"
    return f"\\mathbf{{{text}}}" if bold else text


def fmt_math(mean: float, std: float, kind: str, bold: bool = False) -> str | None:
    """返回数学模式内部内容（不含 $），按量级自动切换定点/科学计数法。

    bold 只作用于数字本身（\\mathbf），运算符保持常规字重。
    """
    if not np.isfinite(mean):
        return None
    ref = abs(mean) if mean != 0 else abs(std)
    if ref == 0:
        return "0"

    exponent = int(np.floor(np.log10(ref)))
    if kind == "fix" or -2 <= exponent <= 2:
        return f"{_num(mean, bold, 4)} \\pm {_num(std, bold, 4)}"

    scale = 10.0 ** exponent
    return (
        f"{_num(mean / scale, bold, 2)} \\pm {_num(std / scale, bold, 2)}"
        f"{{\\times}}10^{{{exponent}}}"
    )


def fmt_p(p: float) -> str:
    """返回数学模式内部内容（不含 $）。"""
    if not np.isfinite(p) or p >= 0.9995:
        return "1.0000"
    if p < 1e-4:
        exponent = int(np.floor(np.log10(p)))
        return f"{p / 10.0 ** exponent:.1f}{{\\times}}10^{{{exponent}}}"
    return f"{p:.4f}"


def build_main_table(
    summary: pd.DataFrame,
    sig: dict,
    meta: dict,
    metric: str,
    ours: str,
    alpha: float,
) -> str:
    experiment = meta["experiment"]
    algorithms = experiment["algorithms"]
    problems = experiment["problems"]
    spec = METRIC_SPECS[metric]
    better_min = spec["better"] == "min"
    n_runs = int(experiment["n_runs"])
    n_cols = 1 + len(algorithms)

    # 只保留当前指标的记录：summary 是长表，混入其他指标会把均值算错
    data = summary[summary["metric"] == metric]

    # 每个问题的平均秩
    pivot = data.pivot_table(index="problem", columns="algorithm", values="mean", aggfunc="mean")
    pivot = pivot.reindex(index=problems, columns=algorithms)

    rank_rows = []
    for pname in problems:
        row = pivot.loc[pname].to_numpy(dtype=float)
        if np.all(np.isnan(row)):
            continue
        rank_rows.append(rankdata(-row if not better_min else row))
    mean_rank = np.nanmean(np.array(rank_rows), axis=0) if rank_rows else np.full(len(algorithms), np.nan)

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Comparison of %s on %d benchmark problems over %d independent runs "
        "(mean $\\pm$ standard deviation in the normalized objective space). "
        "The best mean value in each row is shown in bold. "
        "Superscripts report a two-sided Wilcoxon signed-rank test of each baseline against %s "
        "at $\\alpha=%.2f$ with Holm correction: $^{+}$ the baseline is significantly worse, "
        "$^{-}$ significantly better, and $^{\\approx}$ no significant difference.}"
        % (spec["label"], len(problems), n_runs, DISPLAY_NAME.get(ours, ours), alpha),
        "\\label{tab:%s}" % metric,
        "\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{l%s}" % ("c" * len(algorithms)),
        "\\toprule",
        "\\textbf{Problem} & " + " & ".join("\\textbf{%s}" % DISPLAY_NAME.get(a, a) for a in algorithms) + " \\\\",
        "\\midrule",
    ]

    for n_obj, group_label in ((2, "2-objective"), (3, "3-objective")):
        group = [p for p in problems if int(meta["problems"][p]["n_obj"]) == n_obj]
        if not group:
            continue
        lines.append("\\multicolumn{%d}{l}{\\emph{%s}} \\\\" % (n_cols, group_label))
        for pname in group:
            values = pivot.loc[pname]
            finite = values.dropna()
            if finite.empty:
                best = np.nan
            else:
                best = finite.min() if better_min else finite.max()

            cells = []
            for aname in algorithms:
                row = data[(data["problem"] == pname) & (data["algorithm"] == aname)]
                if row.empty:
                    cells.append("---")
                    continue
                mean = float(row["mean"].iloc[0])
                std = float(row["std"].iloc[0])
                is_best = np.isfinite(best) and np.isclose(mean, best, rtol=1e-9, atol=0.0)
                inner = fmt_math(mean, std, spec["kind"], bold=is_best)
                if inner is None:
                    cells.append("---")
                    continue
                mark = "" if aname == ours else VERDICT_MARK.get(
                    sig.get((pname, metric, aname), "similar"), ""
                )
                cells.append(f"${inner}{mark}$")
            lines.append("%s & %s \\\\" % (pname.upper(), " & ".join(cells)))
        lines.append("\\midrule")

    best_rank = np.nanmin(mean_rank) if np.any(np.isfinite(mean_rank)) else np.nan
    rank_cells = []
    for value in mean_rank:
        if not np.isfinite(value):
            rank_cells.append("---")
        elif np.isclose(value, best_rank, rtol=1e-9, atol=0.0):
            rank_cells.append(f"\\textbf{{{value:.2f}}}")
        else:
            rank_cells.append(f"{value:.2f}")
    lines.append("Average rank & " + " & ".join(rank_cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")
    return "\n".join(lines)


def build_wilcoxon_table(wilcox: pd.DataFrame, meta: dict, metric: str, ours: str) -> str:
    experiment = meta["experiment"]
    baselines = [a for a in experiment["algorithms"] if a != ours]
    problems = experiment["problems"]
    spec = METRIC_SPECS[metric]

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Pairwise Wilcoxon signed-rank $p$-values for %s (%s is better). "
        "Values are Holm-corrected within each problem; symbols follow the convention of "
        "Table~\\ref{tab:%s}.}" % (spec["label"], "lower" if spec["better"] == "min" else "higher", metric),
        "\\label{tab:wilcoxon-%s}" % metric,
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{l%s}" % ("c" * len(baselines)),
        "\\toprule",
        "\\textbf{Problem} & " + " & ".join("\\textbf{%s}" % DISPLAY_NAME.get(a, a) for a in baselines) + " \\\\",
        "\\midrule",
    ]
    for pname in problems:
        cells = []
        for aname in baselines:
            row = wilcox[
                (wilcox["problem"] == pname) & (wilcox["metric"] == metric) & (wilcox["baseline"] == aname)
            ]
            if row.empty:
                cells.append("---")
                continue
            cells.append(f"${fmt_p(float(row['p_holm'].iloc[0]))}{VERDICT_MARK[row['verdict'].iloc[0]]}$")
        lines.append("%s & %s \\\\" % (pname.upper(), " & ".join(cells)))
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def check_latex_balance(text: str) -> list[str]:
    """轻量语法自检：花括号配平与 table/tabular 环境闭合。

    本机若无 pdflatex，这一步是唯一的自动校验手段，可拦住绝大多数拼装错误。
    """
    issues = []
    if text.count("{") != text.count("}"):
        issues.append(f"花括号不配平：{{×{text.count('{')} vs }}×{text.count('}')}")
    for env in ("table", "table*", "tabular", "longtable"):
        begin, end = text.count(f"\\begin{{{env}}}"), text.count(f"\\end{{{env}}}")
        if begin != end:
            issues.append(f"环境 {env} 未闭合：begin×{begin} vs end×{end}")
    if "$" in text and text.count("$") % 2 != 0:
        issues.append(f"数学定界符 $ 个数为奇数：{text.count('$')}")
    # 双上标是 LaTeX 硬错误（Double superscript），必须在生成阶段拦住
    if re.search(r"\^\{[^{}]*\}\^", text):
        issues.append("检测到双上标（如 10^{-3}^{-}），请用 {}^{...} 断开基座")
    return issues


def wrap_standalone(fragment: str, caption_hint: str = "") -> str:
    """把表格片段包成可直接编译的独立文档，便于快速预览/校验。"""
    body = fragment.replace("\\begin{table*}", "\\begin{table}[h]").replace("\\end{table*}", "\\end{table}")
    return "\n".join(
        [
            "% 由 step2_metrics_and_latex.py 自动生成，可直接 pdflatex 编译",
            "\\documentclass[10pt]{article}",
            "\\usepackage[margin=1in]{geometry}",
            "\\usepackage{booktabs}",
            "\\usepackage{amsmath,amssymb}",
            "\\usepackage{longtable}",
            "\\begin{document}",
            caption_hint,
            body,
            "\\end{document}",
            "",
        ]
    )


def _escape_latex(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def _manual_longtable(table: pd.DataFrame, caption: str, label: str, column_format: str) -> str:
    """不依赖 jinja2 的 longtable 生成器（pandas 3.x 的 to_latex 走 Styler，需要 jinja2）。"""
    header = " & ".join("\\textbf{%s}" % _escape_latex(c) for c in table.columns) + " \\\\"
    rows = [
        " & ".join(_escape_latex(v) for v in row) + " \\\\"
        for row in table.itertuples(index=False)
    ]
    return "\n".join(
        [
            "\\begin{longtable}{%s}" % column_format,
            "\\caption{%s}\\label{%s} \\\\" % (_escape_latex(caption), label),
            "\\toprule",
            header,
            "\\midrule",
            "\\endfirsthead",
            "\\toprule",
            header,
            "\\midrule",
            "\\endhead",
            "\\bottomrule",
            "\\endfoot",
            "\n".join(rows),
            "\\end{longtable}",
        ]
    )


def build_appendix(summary: pd.DataFrame) -> str:
    """导出一份全量长表（附录用），含方差/四分位距/极差等离散度统计。

    优先走 pandas 原生 to_latex，缺少 jinja2 时自动降级到内置 longtable 生成器。
    """
    table = summary.copy()
    table = table.rename(
        columns={
            "problem": "Problem",
            "algorithm": "Algorithm",
            "metric": "Metric",
            "mean": "Mean",
            "std": "Std",
            "var": "Var",
            "median": "Median",
            "iqr": "IQR",
            "range": "Range",
            "min": "Min",
            "max": "Max",
            "n": "N",
        }
    )
    columns = ["Problem", "Algorithm", "Metric", "N", "Mean", "Std", "Var", "Median", "IQR", "Range"]
    table = table[columns]
    for col in ("Mean", "Std", "Var", "Median", "IQR", "Range"):
        table[col] = table[col].map(lambda v: f"{v:.4e}" if np.isfinite(v) else "---")

    column_format = "lllrrrrrrr"  # 3 个左对齐文本列 + 7 个右对齐数值列
    caption = (
        "Full metric summary: mean, standard deviation, variance, median, "
        "interquartile range and range over all independent runs."
    )
    label = "tab:appendix-summary"

    try:
        body = table.to_latex(
            index=False,
            longtable=True,
            escape=True,
            column_format=column_format,
            caption=caption,
            label=label,
        )
        note = "% 由 pandas.DataFrame.to_latex 自动生成"
    except ImportError:
        # pandas >= 3.0 的 to_latex 经由 Styler 实现，需要 jinja2；此处回退到内置生成器
        body = _manual_longtable(table, caption, label, column_format)
        note = "% pandas 3.x 的 to_latex 依赖 jinja2（当前环境未安装），已回退到内置 longtable 生成器"

    return "\n".join(
        [
            note,
            "\\documentclass[10pt]{article}",
            "\\usepackage[margin=1in]{geometry}",
            "\\usepackage{booktabs}",
            "\\usepackage{longtable}",
            "\\begin{document}",
            body,
            "\\end{document}",
            "",
        ]
    )


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="计算 MOEA 基准指标、统计检验并导出 LaTeX 表格",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--ours", default="MyMOEA", help="作为显著性检验参照的算法")
    ap.add_argument("--alpha", type=float, default=0.05, help="显著性水平")
    ap.add_argument("--metrics", default="igd,hv,r_igd,r_hv", help="需要导出表格的指标，逗号分隔")
    ap.add_argument("--no-appendix", action="store_true", help="不导出附录长表")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    meta = load_meta()
    experiment = meta["experiment"]
    if args.ours not in experiment["algorithms"]:
        print(f"[错误] --ours={args.ours} 不在实验算法列表中：{experiment['algorithms']}")
        return 2

    print("=" * 78)
    print("MOEA 基准实验 · step2 指标与统计检验")
    print("=" * 78)
    print(f"实验配置  : preset={experiment.get('preset')}  runs={experiment['n_runs']}  "
          f"pymoo={experiment.get('pymoo_version')}")
    print(f"参照算法  : {args.ours}   显著性水平: {args.alpha}")

    # 1) 逐次运行的指标
    runs = collect_runs(meta)
    runs.to_csv(METRIC_DIR / "runs.csv", index=False)
    print(f"运行记录  : {len(runs)} 条 -> {METRIC_DIR / 'runs.csv'}")

    # 2) 聚合
    summary = summarise(runs)
    summary.to_csv(METRIC_DIR / "summary.csv", index=False)
    print(f"聚合结果  : {len(summary)} 行 -> {METRIC_DIR / 'summary.csv'}")

    # 空解集会使均值基于少于 n_runs 次重复，而表格标题仍写 n_runs，必须提示
    partial = summary[summary["n"] < summary["n_runs"]]
    if not partial.empty:
        print(f"[警告] {len(partial)} 组指标存在无效样本（运行结束时无可行解），"
              f"其均值仅基于有效重复：")
        for _, row in partial.head(5).iterrows():
            print(f"        {row['problem']}/{row['algorithm']}/{row['metric']}: "
                  f"n={int(row['n'])}/{int(row['n_runs'])}")

    # 3) 配对检验
    wilcox = pairwise_wilcoxon(runs, meta, args.ours, args.alpha)
    wilcox.to_csv(METRIC_DIR / "wilcoxon.csv", index=False)
    n_sig = int((wilcox["verdict"] != "similar").sum())
    print(f"Wilcoxon  : {len(wilcox)} 组比较，其中 {n_sig} 组显著 -> {METRIC_DIR / 'wilcoxon.csv'}")

    # 4) Friedman
    friedman = friedman_tests(runs, meta)
    friedman.to_csv(METRIC_DIR / "friedman.csv", index=False)
    for metric in METRIC_SPECS:
        sub = friedman[friedman["metric"] == metric]
        if not sub.empty:
            chi2 = sub["friedman_chi2"].iloc[0]
            p_value = sub["friedman_p"].iloc[0]
            best = sub.sort_values("mean_rank").iloc[0]
            print(f"Friedman  : {METRIC_SPECS[metric]['label']:6s} chi2={chi2:8.3f} "
                  f"p={p_value:.3e}  最优平均秩={best['algorithm']}({best['mean_rank']:.2f})")

    # 5) LaTeX
    sig = {
        (r["problem"], r["metric"], r["baseline"]): r["verdict"] for _, r in wilcox.iterrows()
    }
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip() in METRIC_SPECS]
    if not metrics:
        print("[错误] --metrics 中没有合法指标")
        return 2

    for metric in metrics:
        fragment = build_main_table(summary, sig, meta, metric, args.ours, args.alpha)
        standalone = wrap_standalone(fragment)
        (TABLE_DIR / f"table_{metric}.tex").write_text(fragment, encoding="utf-8")
        (TABLE_DIR / f"table_{metric}_standalone.tex").write_text(standalone, encoding="utf-8")

        wt = build_wilcoxon_table(wilcox, meta, metric, args.ours)
        (TABLE_DIR / f"table_wilcoxon_{metric}.tex").write_text(wt, encoding="utf-8")
        (TABLE_DIR / f"table_wilcoxon_{metric}_standalone.tex").write_text(
            wrap_standalone(wt), encoding="utf-8"
        )

        for name, content in ((f"table_{metric}", standalone), (f"table_wilcoxon_{metric}", wt)):
            issues = check_latex_balance(content)
            if issues:
                print(f"[警告] {name}.tex 语法自检未通过：{'; '.join(issues)}")

        print(f"LaTeX     : table_{metric}(_standalone).tex / table_wilcoxon_{metric}(_standalone).tex")

    if not args.no_appendix:
        (TABLE_DIR / "appendix_summary.tex").write_text(build_appendix(summary), encoding="utf-8")
        print(f"LaTeX     : appendix_summary.tex（pandas to_latex 长表）")

    # 6) 控制台速览：集中趋势 + 离散度
    def _print_pivot(metric: str, column: str, fmt: str, title: str) -> None:
        sub = summary[summary["metric"] == metric]
        pivot = sub.pivot_table(index="problem", columns="algorithm", values=column, aggfunc="mean")
        pivot = pivot.reindex(index=experiment["problems"], columns=experiment["algorithms"])
        print(f"\n{title}")
        print("-" * 90)
        print(f"{'Problem':9s}" + "".join(f"{DISPLAY_NAME.get(a, a):>13s}" for a in experiment["algorithms"]))
        print("-" * 90)
        for pname, row in pivot.iterrows():
            cells = "".join(
                (fmt % v) if np.isfinite(v) else f"{'---':>13s}" for v in row.to_numpy()
            )
            print(f"{pname.upper():9s}{cells}")

    _print_pivot("igd", "mean", "%13.3e", "IGD 均值（越小越好）")
    _print_pivot("hv", "mean", "%13.4f", "HV 均值（越大越好）")
    _print_pivot("igd", "range", "%13.3e", "IGD 极差 max−min（越小说明重复实验越稳定）")
    _print_pivot("hv", "range", "%13.4f", "HV 极差 max−min")
    print("\n" + "-" * 90)
    print("std / var / median / IQR / range / cv 全部指标见 results/metrics/summary.csv")
    print("逐次运行原始值见 results/metrics/runs.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
