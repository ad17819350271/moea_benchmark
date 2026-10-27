# MOEA Benchmark

多目标进化算法（MOEA）基准测试框架：在统一的评估预算下，对自研算法与经典算法做可复现的对比实验，输出 IGD / HV 指标、统计显著性检验与论文级图表。

## 特性

- **公平预算**：同一目标维度下所有算法使用相同的 `pop_size` 与 `n_gen`，总评估次数严格相等；`pop_size` 与 das-dennis 参考方向数做硬校验，避免 pymoo 静默调整种群规模。
- **公共随机数**：随机种子由 `SeedSequence([base_seed, problem_idx, run])` 派生，只与（问题, 重复号）有关，同一问题上各算法共享同一初始种群，降低配对检验方差。
- **可复现**：归一化常数写入 `results/meta/`，供下游步骤复用；原始解集与收敛历史全量落盘。
- **断点续跑**：默认跳过已存在的 `.npz`，`--force` 覆盖重跑。

## 环境

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

实测环境：Python 3.13.1 / Windows x64。

## 三阶段流程

```bash
# 1) 跑实验：多核并行执行 N 次独立重复，落盘原始解集与收敛历史
python step1_run_experiments.py                    # 标准：10 问题 × 8 算法 × 31 次
python step1_run_experiments.py --preset quick     # 冒烟测试，约 1 分钟
python step1_run_experiments.py --n-jobs 12        # 指定并行度
python step1_run_experiments.py --problems zdt1,dtlz2 --runs 5

# 2) 算指标：归一化 IGD/HV、Wilcoxon 检验、一键生成 LaTeX 表格
python step2_metrics_and_latex.py

# 3) 画图：提取第 16 名（中位数）画前沿图、平行坐标图与收敛曲线
python step3_plot_figures.py
```

## 一键提交推送

`tools/quick_push.py` 把「add → commit → push」合成一步，提交信息不填时自动生成（按新增/修改/删除分类列出文件）。无改动时直接退出，不会产生空提交。

```bash
python tools/quick_push.py                  # 自动生成信息，提交并推送
python tools/quick_push.py 修复预算校验      # 用指定信息
python tools/quick_push.py --no-push        # 只提交，不推送
python tools/quick_push.py --status         # 只看有哪些改动
python tools/quick_push.py --dry-run        # 预览将执行的操作
```

已在 PyCharm 中注册为外部工具：右键项目 → **External Tools** → **一键提交推送**。快捷键可在 Settings → Keymap → External Tools 里自行绑定。

## 目录结构

```
moea_benchmark/
├── algorithms/
│   ├── my_moea.py            # 自研算法（SPEA2 + 可插拔选择算子）
│   ├── mssa.py               # 多目标麻雀搜索算法
│   ├── moalo.py              # 多目标蚁狮优化算法
│   └── archive.py            # 外部存档（非支配解维护）
├── tools/quick_push.py       # 一键提交推送脚本
├── step1_run_experiments.py  # 并行实验 + 数据落盘
├── step2_metrics_and_latex.py# IGD/HV + Wilcoxon 检验 + LaTeX 表格
├── step3_plot_figures.py     # 前沿图 / 平行坐标图 / 收敛曲线
└── results/                  # 脚本自动生成（已在 .gitignore 中忽略）
    ├── meta/                 # 实验配置、归一化常数、参考前沿
    ├── raw/<problem>/<algo>/ # run_XX.npz：F, X, 收敛历史, seed, 耗时
    ├── metrics/              # IGD / HV 指标表
    ├── tables/               # LaTeX 源码
    └── figures/              # PDF 矢量图
```

## 对比算法

| 算法 | 说明 |
|---|---|
| **MyMOEA** | SPEA2 + 可插拔选择算子（本文方法） |
| NSGA-II | 快速非支配排序遗传算法 |
| NSGA-III | 基于参考点的非支配排序遗传算法 |
| MOEA/D | 基于分解的多目标进化算法 |
| RVEA | 参考向量引导进化算法 |
| SPEA2 | 强度 Pareto 进化算法 |
| MSSA | 多目标麻雀搜索算法 |
| MOALO | 多目标蚁狮优化算法 |

测试问题：ZDT 系列（2 目标）与 DTLZ 系列（3 目标）。

## 说明

`results/` 目录由脚本生成（约 60 MB），不纳入版本管理。克隆后运行 step1~3 即可完整重建。若需归档某次实验结果，可临时移除 `.gitignore` 中的 `results/` 一行。
