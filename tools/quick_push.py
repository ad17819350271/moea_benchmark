#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
quick_push.py
=============
一键提交并推送：把「git add -A → commit → push」三步合成一次调用。

设计要点
--------
1. 仓库根由脚本自身位置推断（tools/ 的上一级），因此在任何工作目录下调用
   都能定位到正确的仓库，不依赖 PyCharm 的 $ProjectFileDir$。
2. 提交信息不填时自动生成：首行是改动文件数，正文按「新增/修改/删除」
   分类列出文件名，省去每次手打。
3. 无改动时直接退出，不会产生空提交。
4. 首次推送自动补 -u 建立跟踪；后续推送失败会打印 git 原始报错，不吞信息。
5. 尊重 .gitignore，results/ 等生成物不会被误提交。

用法
----
    python tools/quick_push.py                  自动生成提交信息，提交并推送
    python tools/quick_push.py 修复预算校验      用指定信息提交并推送
    python tools/quick_push.py --no-push        只提交，不推送
    python tools/quick_push.py --status         只看当前状态，不做任何改动
    python tools/quick_push.py --dry-run        预览将要执行的操作
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# 脚本位于 <repo>/tools/quick_push.py，上一级即仓库根
REPO_ROOT = Path(__file__).resolve().parent.parent


def _ensure_utf8_stdout() -> None:
    """Windows 控制台默认 GBK，中文输出会乱码，强制切到 UTF-8。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            pass


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """在仓库根执行 git 命令。"""
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def parse_status(raw: str) -> list[tuple[str, str]]:
    """解析 `git status --porcelain` 输出为 [(两字符状态, 路径)]。"""
    items: list[tuple[str, str]] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        code, path = line[:2], line[3:].strip()
        if " -> " in path:  # 重命名取新名
            path = path.split(" -> ", 1)[1]
        items.append((code, path))
    return items


def build_message(items: list[tuple[str, str]]) -> str:
    """按改动类型生成提交信息：首行摘要 + 正文分类清单。"""
    added = [p for c, p in items if c.strip() in ("A", "??")]
    modified = [p for c, p in items if "M" in c]
    deleted = [p for c, p in items if "D" in c]

    n = len(items)
    head = f"update {n} file{'s' if n > 1 else ''}"

    body = [f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}"]
    for label, group in (("新增", added), ("修改", modified), ("删除", deleted)):
        if group:
            shown = group[:8]
            more = f" 等 {len(group)} 个" if len(group) > len(shown) else ""
            body.append(f"{label}: {', '.join(shown)}{more}")

    return head + "\n\n" + "\n".join(body)


def current_branch() -> str:
    r = git("rev-parse", "--abbrev-ref", "HEAD")
    return r.stdout.strip() or "main"


def has_upstream(branch: str) -> bool:
    r = git("rev-parse", "--abbrev-ref", f"{branch}@{{upstream}}", check=False)
    return r.returncode == 0


def main() -> int:
    _ensure_utf8_stdout()

    ap = argparse.ArgumentParser(
        description="一键提交并推送当前仓库",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("message", nargs="*", help="提交信息，留空则自动生成")
    ap.add_argument("--no-push", action="store_true", help="只提交，不推送")
    ap.add_argument("--status", action="store_true", help="只看状态，不做改动")
    ap.add_argument("--dry-run", action="store_true", help="预览将要执行的操作")
    args = ap.parse_args()

    if not (REPO_ROOT / ".git").exists():
        print(f"[!] 未找到 git 仓库: {REPO_ROOT}")
        return 1

    branch = current_branch()

    # ---------- 状态 ----------
    status = git("status", "--porcelain").stdout
    items = parse_status(status)

    if args.status or args.dry_run:
        print(f"仓库: {REPO_ROOT}")
        print(f"分支: {branch}")
        if not items:
            print("工作区干净，没有需要提交的改动。")
            return 0
        print(f"改动 {len(items)} 个文件:")
        for code, path in items:
            print(f"  [{code}] {path}")
        if args.dry_run:
            print("\n将执行: git add -A -> git commit -> " + ("(跳过 push)" if args.no_push else "git push"))
        return 0

    if not items:
        print("工作区干净，没有需要提交的改动。")
        return 0

    # ---------- 提交信息 ----------
    user_msg = " ".join(args.message).strip()
    message = user_msg or build_message(items)

    # ---------- add ----------
    r = git("add", "-A")
    if r.returncode != 0:
        print("[!] git add 失败:")
        print(r.stderr.strip())
        return 1
    print(f"[1/3] 已暂存 {len(items)} 个文件")

    # ---------- commit ----------
    r = git("commit", "-m", message)
    if r.returncode != 0:
        print("[!] git commit 失败:")
        print((r.stderr or r.stdout).strip())
        return 1
    print("[2/3] 提交完成")
    print("      " + message.splitlines()[0])

    if args.no_push:
        print("[3/3] 已跳过推送（--no-push）")
        return 0

    # ---------- push ----------
    push_args = ["push", "origin", branch]
    if not has_upstream(branch):
        push_args.insert(1, "-u")
        print(f"      首次推送，建立跟踪 origin/{branch}")

    r = git(*push_args)
    if r.returncode != 0:
        err = (r.stderr or r.stdout).strip()
        print("[!] 推送失败，改动已保存在本地提交中，可稍后重试:")
        print(err)
        if "rejected" in err or "non-fast-forward" in err:
            print("\n提示: 远端有新提交，先执行 git pull --rebase 再推送。")
        return 1

    print(f"[3/3] 已推送到 origin/{branch}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
