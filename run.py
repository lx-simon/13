#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
项目13统一启动脚本：替代 uv run / pip install 后的入口命令
支持直接以 python run.py [mode] [args] 的方式启动所有组件

用法:
  python run.py              启动 kama-core 守护进程（默认）
  python run.py core         启动 kama-core 守护进程
  python run.py tui          启动 kama-tui 终端界面
  python run.py repl         启动 Claude Code 风格 REPL
  python run.py cli ping     发送 ping 到守护进程
  python run.py cli chat     启动多轮对话
  python run.py cli run --goal "xxx"  执行单次 agent 任务
  python run.py --help       显示帮助

原理:
  将 src/ 加入 sys.path 使 Python 能找到 kama_claude 包，
  然后直接调用对应模块的入口函数，无需 pip install 或 uv run。
"""
import argparse
import sys
from pathlib import Path

# 将 src 加入模块搜索路径，确保能找到 kama_claude 包
# 注：此脚本位于项目根目录，与 src 同级
project_root = Path(__file__).parent.resolve()
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))


def run_core() -> None:
    """启动 kama-core 守护进程。"""
    from kama_claude.core.app import run

    run()


def run_tui() -> None:
    """启动 kama-tui 终端界面。"""
    from kama_claude.tui.__main__ import main

    main()


def run_repl() -> None:
    """启动 Claude Code 风格 REPL。"""
    from kama_claude.cli.commands.repl import cmd_repl
    from kama_claude.core.config import get_config
    from kama_claude.core.logging_setup import setup_logging

    config = get_config()
    setup_logging(config)
    cmd_repl(config)


def run_cli(args: list[str]) -> None:
    """转发到 kama CLI 主入口。"""
    from kama_claude.cli.main import main

    # 将剩余参数注入 sys.argv，让 CLI 的 argparse 正常解析
    sys.argv = ["kama"] + args
    main()


def main() -> None:
    # 顶层解析器：模式选择
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="KamaClaude 统一启动脚本 — 无需 uv/pip install",
    )
    parser.add_argument(
        "mode",
        nargs="?",
        default="core",
        choices=["core", "tui", "repl", "cli"],
        help="启动模式：core(守护进程)|tui(终端界面)|repl(REPL)|cli(命令行工具)，默认 core",
    )

    # 解析 mode，剩余参数留给子系统
    parsed, remaining = parser.parse_known_args()

    if parsed.mode == "core":
        # 清理 sys.argv，防止子模块的 argparse 误解析 run.py 的参数
        sys.argv = [sys.argv[0]]
        run_core()
    elif parsed.mode == "tui":
        # 清理 sys.argv，去掉 "tui" 参数，防止 TUI 的 argparse 报错
        sys.argv = [sys.argv[0]]
        run_tui()
    elif parsed.mode == "repl":
        # 清理 sys.argv
        sys.argv = [sys.argv[0]]
        run_repl()
    elif parsed.mode == "cli":
        run_cli(remaining)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
