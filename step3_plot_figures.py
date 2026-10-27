#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
step3_plot_figures.py
=====================
MOEA 基准实验第三阶段：为每个问题自动提取"第 16 名（中位数）"运行，
绘制论文级 Pareto 前沿图、平行坐标图与收敛曲线，全部输出矢量 PDF。

技术栈
------
matplotlib（300 dpi PNG + 矢量 PDF） + pandas（读取指标表） + numpy

"中位数运行"的选取
------------------
对每个（问题, 算法），按最终 IGD 升序排名，取第 (n_runs + 1) // 2 名。
31 次重复时即第 16 名，恰好是中位数样本 —— 这样展示的是"典型表现"
而不是"最好的一次"，避免图表美化结论。

图形说明
--------
1. 前沿图：真实 Pareto 前沿（灰点）+ 各算法中位数运行的非支配解集。
   2 目标用二维散点，3 目标用三维散点。
2. 平行坐标图：中位数运行解集的决策变量（按问题上下界归一化到 [0,1]，
   否则 ZDT4 这类变量跨度量级的问题无法同轴比较）。
3. 收敛曲线：实线为中位数运行的 IGD 轨迹，阴影为全部重复的 25%–75% 分位带，
   用于同时呈现典型轨迹与运行间波动。

排版约定
--------
Times New Roman + STIX 数学字体，PDF 内嵌 TrueType（pdf.fonttype=42，
满足多数期刊的字体嵌入要求）；颜色采用 Okabe–Ito 色盲友好配色。

用法
----
    python step3_plot_figures.py
    python step3_plot_figures.py --problems zdt1,dtlz2 --formats pdf
    python step3_plot_figures.py --no-summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
META_DIR = RESULTS_DIR / "meta"
RAW_DIR = RESULTS_DIR / "raw"
METRIC_DIR = RESULTS_DIR / "metrics"
FIG_DIR = RESULTS_DIR / "figures"

DISPLAY_NAME = {
    "MyMOEA": "MyMOEA",
    "NSGA2": "NSGA-II",
    "NSGA3": "NSGA-III",
    "MOEAD": "MOEA/D",
    "RVEA": "RVEA",
    "SPEA2": "SPEA2",
    "MSSA": "MSSA",
    "MOALO": "MOALO",
}

#: Okabe–Ito 色盲友好配色；本文算法用朱红以突出显示
STYLE = {
    "MyMOEA": {"color": "#D55E00", "marker": "o", "ls": "-", "zorder": 9},
    "NSGA2": {"color": "#0072B2", "marker": "s", "ls": "--", "zorder": 6},
    "NSGA3": {"color": "#009E73", "marker": "^", "ls": "-.", "zorder": 5},
    "MOEAD": {"color": "#CC79A7", "marker": "D", "ls": ":", "zorder": 4},
    "RVEA": {"color": "#7F7F7F", "marker": "v", "ls": (0, (3, 1, 1, 1)), "zorder": 3},
    "SPEA2": {"color": "#000000", "marker": "P", "ls": "--", "zorder": 2},
    "MSSA": {"color": "#E69F00", "marker": "X", "ls": ":", "zorder": 4},
    "MOALO": {"color": "#56B4E9", "marker": "*", "ls": "-.", "zorder": 5},
}


def apply_style() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    serif = ["Times New Roman", "DejaVu Serif"] if "Times New Roman" in available else ["DejaVu Serif"]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": serif,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 6.8,
            "legend.frameon": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "grid.linewidth": 0.4,
            "grid.alpha": 0.25,
            "figure.dpi": 120,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def save_figure(fig, stem: Path, formats: tuple[str, ...]) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=300 if ext == "png" else 300)
    plt.close(fig)


def load_npz(problem: str, algorithm: str, run: int) -> dict:
    path = RAW_DIR / problem / algorithm / f"run_{run:02d}.npz"
    with np.load(path) as data:
        return {
            "F": np.atleast_2d(np.asarray(data["F"], dtype=float)),
            "X": np.atleast_2d(np.asarray(data["X"], dtype=float)),
            "igd_hist": np.asarray(data["igd_hist"], dtype=float),
            "hv_hist": np.asarray(data["hv_hist"], dtype=float),
        }


def median_run(metrics: pd.DataFrame, problem: str, algorithm: str) -> int:
    """按最终 IGD 升序取中位数名次（31 次即第 16 名）。"""
    sub = metrics[(metrics["problem"] == problem) & (metrics["algorithm"] == algorithm)]
    sub = sub.sort_values("igd")
    rank = (len(sub) + 1) // 2
    return int(sub.iloc[rank - 1]["run"])


# ----------------------------------------------------------------------------
# 三类图形
# ----------------------------------------------------------------------------
def _robust_limits(fronts: list[np.ndarray], pf: np.ndarray, factor: float = 1.5,
                   pad: float = 0.04) -> tuple[np.ndarray, np.ndarray]:
    """稳健坐标范围。

    未收敛的运行可能产生远高于参考前沿的解（DTLZ1 上 f2 可达 250 量级），
    若按全量数据定坐标轴，前沿区域会被压缩到角落里无法辨读。
    这里把范围限制在「参考前沿包围盒向外扩张 factor 倍」以内，
    并以 1%/99% 分位数收口，保证视野集中在有意义的前沿区域。
    """
    pts = np.vstack([pf] + [a for a in fronts if a.size])
    pf_lo = pf.min(axis=0)
    pf_hi = pf.max(axis=0)
    span = np.where(pf_hi - pf_lo > 1e-12, pf_hi - pf_lo, 1.0)

    lo = np.maximum(np.percentile(pts, 1.0, axis=0), pf_lo - factor * span)
    hi = np.minimum(np.percentile(pts, 99.0, axis=0), pf_hi + factor * span)
    # 参考前沿必须完整可见
    lo = np.minimum(lo, pf_lo)
    hi = np.maximum(hi, pf_hi)

    pad_abs = pad * np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return lo - pad_abs, hi + pad_abs


def plot_front(problem: str, info: dict, fronts: dict, pf: np.ndarray, stem: Path, algos: list[str],
               formats: tuple[str, ...]) -> None:
    n_obj = int(info["n_obj"])
    lo, hi = _robust_limits([fronts[a] for a in algos], pf)

    # 三维散点不会按坐标轴裁剪（会画到立方体外面），因此先按显示范围过滤
    visible, out_of_view = {}, {}
    for name in algos:
        F = fronts[name]
        inside = ((F >= lo) & (F <= hi)).all(axis=1)
        visible[name] = F[inside]
        out_of_view[name] = int((~inside).sum())
    clipped = {k: v for k, v in out_of_view.items() if v}
    if clipped:
        print(f"  [提示] {problem.upper()} 部分解超出显示范围（已裁剪坐标轴）：{clipped}")

    if n_obj == 2:
        fig, ax = plt.subplots(figsize=(3.4, 2.9))
        ax.scatter(pf[:, 0], pf[:, 1], s=5, c="#BFBFBF", marker=".", lw=0, alpha=0.7,
                   label="True PF", zorder=1)
        for name in algos:
            F = visible[name]
            st = STYLE[name]
            ax.scatter(F[:, 0], F[:, 1], s=13, marker=st["marker"], c=st["color"],
                       lw=0, alpha=0.78, label=DISPLAY_NAME[name], zorder=st["zorder"])
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_xlabel("$f_1$")
        ax.set_ylabel("$f_2$")
        ax.legend(loc="upper right", ncol=2, fontsize=5.8, handletextpad=0.3,
                  columnspacing=0.7, borderaxespad=0.25, labelspacing=0.22)
        ax.grid(True)
    else:
        fig = plt.figure(figsize=(4.0, 3.4))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_proj_type("ortho")
        ax.scatter(pf[:, 0], pf[:, 1], pf[:, 2], s=3, c="#BFBFBF", marker=".", alpha=0.55,
                   depthshade=False, label="True PF", zorder=1)
        for name in algos:
            F = visible[name]
            st = STYLE[name]
            # 即使全部解被裁掉也保留图例项，避免读者误以为该算法未参与比较
            ax.scatter(F[:, 0], F[:, 1], F[:, 2], s=10, marker=st["marker"], c=st["color"],
                       alpha=0.8, depthshade=False, label=DISPLAY_NAME[name], zorder=st["zorder"])
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        ax.set_xlabel("$f_1$", labelpad=0)
        ax.set_ylabel("$f_2$", labelpad=0)
        ax.set_zlabel("$f_3$", labelpad=0)
        ax.view_init(elev=22, azim=-58)
        ax.set_box_aspect((1.0, 1.0, 0.85))
        ax.tick_params(pad=1)
        ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.02), ncol=2, fontsize=5.8,
                   handletextpad=0.3, columnspacing=0.7, borderaxespad=0.0, labelspacing=0.22)
        ax.grid(True)

    fig.tight_layout()
    save_figure(fig, stem, formats)


def plot_pcp(problem: str, info: dict, solutions: dict, stem: Path, algos: list[str],
             formats: tuple[str, ...]) -> None:
    n_var = int(info["n_var"])
    xl = np.asarray(info["xl"], dtype=float)
    xu = np.asarray(info["xu"], dtype=float)
    span = np.where(xu - xl > 1e-12, xu - xl, 1.0)

    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    for i in range(n_var):
        ax.axvline(i, color="#D0D0D0", lw=0.5, zorder=0)

    handles = []
    for name in algos:
        X = solutions[name]
        Xn = (X - xl) / span
        st = STYLE[name]
        for row in Xn:
            ax.plot(np.arange(n_var), row, color=st["color"], lw=0.45, alpha=0.30,
                    zorder=st["zorder"])
        handles.append(Line2D([0], [0], color=st["color"], lw=1.4, label=DISPLAY_NAME[name]))

    step = max(1, n_var // 10)
    ticks = list(range(0, n_var, step))
    if ticks[-1] != n_var - 1:
        ticks.append(n_var - 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t + 1) for t in ticks])
    ax.set_xlim(-0.4, n_var - 0.6)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel("Decision variable index")
    ax.set_ylabel("Normalized value")
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.20),
              ncol=4, handlelength=1.5, columnspacing=1.2, fontsize=6.5)
    fig.tight_layout()
    save_figure(fig, stem, formats)


def plot_convergence(problem: str, histories: dict, typical: dict, stem: Path, algos: list[str],
                     formats: tuple[str, ...]) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for name in algos:
        st = STYLE[name]
        stack = np.vstack(histories[name]).astype(float)
        stack[~np.isfinite(stack)] = np.nan
        gen = np.arange(1, stack.shape[1] + 1)

        with np.errstate(all="ignore"):
            q25, q75 = np.nanpercentile(stack, [25, 75], axis=0)
        ax.fill_between(gen, q25, q75, color=st["color"], alpha=0.14, lw=0, zorder=st["zorder"] - 1)
        ax.plot(gen, typical[name], color=st["color"], lw=1.0, ls=st["ls"],
                label=DISPLAY_NAME[name], zorder=st["zorder"])

    ax.set_yscale("log")
    ax.set_xlabel("Generation")
    ax.set_ylabel("IGD")
    ax.grid(True, which="major")
    ax.legend(loc="upper right", ncol=2, handlelength=1.6, columnspacing=0.8,
              labelspacing=0.22, fontsize=6.0)
    fig.tight_layout()
    save_figure(fig, stem, formats)


def plot_summary(metrics: pd.DataFrame, experiment: dict, stem: Path, formats: tuple[str, ...],
                 metric: str = "igd") -> None:
    """跨问题汇总：各算法在某指标上的均值（分组柱状图）。

    metric 取 "igd" 时用对数坐标（IGD 跨问题差两个数量级）；
    "hv" 用线性坐标（HV 均在 0.5–1.2 区间）。
    """
    algos = experiment["algorithms"]
    problems = experiment["problems"]
    sub = metrics[metrics["metric"] == metric]
    is_igd = metric == "igd"

    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x = np.arange(len(problems))
    width = 0.8 / len(algos)
    for j, name in enumerate(algos):
        means = []
        for pname in problems:
            row = sub[(sub["problem"] == pname) & (sub["algorithm"] == name)]
            means.append(float(row["mean"].iloc[0]) if not row.empty else np.nan)
        ax.bar(x + (j - (len(algos) - 1) / 2) * width, means, width * 0.92,
               color=STYLE[name]["color"], label=DISPLAY_NAME[name], zorder=3)

    if is_igd:
        ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([p.upper() for p in problems], rotation=0)
    ax.set_ylabel("Mean IGD" if is_igd else "Mean HV")
    ax.grid(True, axis="y", zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=4,
              handlelength=1.1, columnspacing=1.0, fontsize=6.5)
    fig.tight_layout()
    save_figure(fig, stem, formats)


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="绘制 MOEA 基准实验的前沿图、平行坐标图与收敛曲线",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--problems", default=None, help="逗号分隔的问题名，默认全部")
    ap.add_argument("--algorithms", default=None, help="逗号分隔的算法名，默认全部")
    ap.add_argument("--formats", default="pdf,png", help="输出格式，逗号分隔")
    ap.add_argument("--no-summary", action="store_true", help="不生成跨问题汇总柱状图")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    apply_style()

    exp_path = META_DIR / "experiment.json"
    runs_path = METRIC_DIR / "runs.csv"
    if not exp_path.exists():
        raise SystemExit(f"未找到 {exp_path}，请先运行 step1_run_experiments.py")
    if not runs_path.exists():
        raise SystemExit(f"未找到 {runs_path}，请先运行 step2_metrics_and_latex.py")

    experiment = json.loads(exp_path.read_text(encoding="utf-8"))
    metrics = pd.read_csv(runs_path)

    problems = args.problems.split(",") if args.problems else experiment["problems"]
    problems = [p.strip().lower() for p in problems if p.strip()]
    algos = args.algorithms.split(",") if args.algorithms else experiment["algorithms"]
    algos = [a.strip() for a in algos if a.strip()]
    formats = tuple(f.strip().lstrip(".") for f in args.formats.split(",") if f.strip())

    print("=" * 78)
    print("MOEA 基准实验 · step3 绘图")
    print("=" * 78)
    print(f"问题 {len(problems)} 个 | 算法 {len(algos)} 个 | 重复 {experiment['n_runs']} 次 | "
          f"输出 {', '.join(formats)}")
    print(f"输出目录：{FIG_DIR}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for pname in problems:
        info = json.loads((META_DIR / "problems" / f"{pname}.json").read_text(encoding="utf-8"))
        pf = np.load(META_DIR / "problems" / f"{pname}_pf.npy")

        fronts, solutions, histories, typical, chosen = {}, {}, {}, {}, {}
        for aname in algos:
            run = median_run(metrics, pname, aname)
            chosen[aname] = run
            data = load_npz(pname, aname, run)
            fronts[aname] = data["F"]
            solutions[aname] = data["X"]
            typical[aname] = data["igd_hist"]

            all_hist = []
            for run_idx in sorted(
                int(p.stem.split("_")[1]) for p in (RAW_DIR / pname / aname).glob("run_*.npz")
            ):
                all_hist.append(load_npz(pname, aname, run_idx)["igd_hist"])
            histories[aname] = all_hist
            summary_rows.append(
                {
                    "problem": pname,
                    "algorithm": aname,
                    "median_run": run,
                    "n_solutions": int(data["F"].shape[0]),
                    "n_runs_used": len(all_hist),
                }
            )

        plot_front(pname, info, fronts, pf, FIG_DIR / f"front_{pname}", algos, formats)
        plot_pcp(pname, info, solutions, FIG_DIR / f"pcp_{pname}", algos, formats)
        plot_convergence(pname, histories, typical, FIG_DIR / f"conv_{pname}", algos, formats)

        picks = " ".join(f"{DISPLAY_NAME.get(a, a)}#{chosen[a]:02d}" for a in algos)
        print(f"  {pname.upper():6s} 中位数运行：{picks}")

    if not args.no_summary:
        summary_metric = pd.read_csv(METRIC_DIR / "summary.csv")
        plot_summary(summary_metric, experiment, FIG_DIR / "summary_igd", formats, metric="igd")
        plot_summary(summary_metric, experiment, FIG_DIR / "summary_hv", formats, metric="hv")
        print("  summary_igd / summary_hv  跨问题指标汇总")

    pd.DataFrame(summary_rows).to_csv(METRIC_DIR / "median_runs.csv", index=False)
    print(f"\n完成：{len(problems)} 个问题 × 3 类图 -> {FIG_DIR}")
    print(f"中位数运行索引 -> {METRIC_DIR / 'median_runs.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
