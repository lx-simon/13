# 【新增】Claude Code 风格 CLI REPL 模式（rich 增强版，复刻 TUI 体验）
# 核心特性：
#   • 可折叠工具调用（默认折叠，/e 展开，错误自动展开）
#   • Step 分隔线标识 thinking 阶段
#   • Context 进度条、Run 状态、Subagent 层级、Skill、Log 等着色显示
#   • 权限审批内联（y/a/n/d）
#   • 自动重连、Ctrl+C 取消当前 run
from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from kama_claude.core.config import KamaConfig
from kama_claude.core.transport.socket_client import IpcError, SocketClient

# ── ANSI 颜色常量（用于高频 llm.token，避免 rich markup 解析开销）──
_C: dict[str, str] = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "dim": "\033[2m",
    "cyan": "\033[36m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "red": "\033[31m",
    "magenta": "\033[35m",
    "blue": "\033[34m",
}

# 权限审批快捷键映射
_DECISION_MAP: dict[str, str] = {
    "y": "allow_once",
    "a": "always_allow",
    "n": "deny_once",
    "d": "always_deny",
}

# 命令处理函数类型
_CommandHandler = Callable[["ReplApp", str], Awaitable[bool]]


# ── 可折叠工具调用块 ────────────────────────────────────────────────

@dataclass
class ToolFoldable:
    """可折叠的工具调用块，支持 /e 命令展开查看完整详情。"""

    tool_name: str
    params: dict[str, Any] = field(default_factory=dict)
    output: str = ""
    elapsed_ms: int = 0
    is_error: bool = False
    finished: bool = False
    expanded: bool = False
    id: int = 0

    # 生成折叠状态的 ANSI 摘要文本（直接用于 print，非 rich markup）
    def summary(self) -> str:
        return f"{self.tool_name}  {self.elapsed_ms}ms"

    # 生成展开状态的 rich Panel
    def detail_panel(self) -> Panel:
        text = Text()
        text.append(f"● {self.tool_name}\n", style="bold cyan")
        text.append("Input:\n", style="dim")
        param_str = json.dumps(self.params, indent=2, ensure_ascii=False)
        if len(param_str) > 800:
            param_str = param_str[:800] + "\n... (truncated)"
        text.append(param_str, style="cyan")
        if self.finished:
            text.append("\n\n", style="")
            icon = "✗" if self.is_error else "✓"
            color = "red" if self.is_error else "green"
            text.append(f"{icon} {self.elapsed_ms}ms\n", style=f"bold {color}")
            text.append("Output:\n", style="dim")
            out = self.output[:2000]
            if len(self.output) > 2000:
                out += "\n... (truncated)"
            text.append(out, style=color)
        return Panel(text, border_style="red" if self.is_error else "green", padding=(0, 1))


# ── 命令注册表 ──────────────────────────────────────────────────────

class CommandRegistry:
    """REPL 命令注册表：管理所有 / 前缀命令及其别名。"""

    def __init__(self) -> None:
        self._commands: dict[str, _CommandHandler] = {}
        self._help: dict[str, str] = {}

    # 注册一个命令及其帮助文本和别名
    def register(
        self,
        name: str,
        handler: _CommandHandler,
        help_text: str,
        aliases: list[str] | None = None,
    ) -> None:
        self._commands[name] = handler
        self._help[name] = help_text
        for alias in aliases or []:
            self._commands[alias] = handler

    # 根据命令名获取处理函数
    def get(self, name: str) -> _CommandHandler | None:
        return self._commands.get(name)

    # 返回所有主命令的帮助信息（不含别名）
    def help_text(self) -> str:
        lines: list[str] = []
        for name, text in sorted(self._help.items()):
            lines.append(f"  /{name:<12} {text}")
        return "\n".join(lines)


# ── REPL 应用 ───────────────────────────────────────────────────────

class ReplApp:
    """REPL 主应用：事件处理、键盘输入、渲染、自动重连。"""

    def __init__(self, config: KamaConfig) -> None:
        self.config = config
        self.console = Console(highlight=False)
        self.client = SocketClient(config.host, config.port)

        self.session_id: str = ""
        self._running = True
        self._busy = False
        self._pending_permission_id: str | None = None

        # 输出状态
        self._in_token_stream = False
        self._token_count = 0
        self._run_start_time = float = 0.0

        # 工具调用
        self._pending_tools: dict[str, ToolFoldable] = {}
        self._foldables: list[ToolFoldable] = []

        # 子 agent
        self._subagent_descriptions: dict[str, str] = {}

        # 命令注册表
        self._registry = CommandRegistry()
        self._register_commands()

    # 注册所有 / 命令
    def _register_commands(self) -> None:
        r = self._registry
        r.register("help", self._cmd_help, "Show available commands", ["h", "?"])
        r.register("clear", self._cmd_clear, "Clear the screen", ["cls"])
        r.register("history", self._cmd_history, "Show conversation history")
        r.register("stats", self._cmd_stats, "Show session statistics", ["cost"])
        r.register("cancel", self._cmd_cancel, "Cancel current agent run", ["c"])
        r.register("compact", self._cmd_compact, "Compact conversation context")
        r.register("exit", self._cmd_exit, "Exit REPL", ["quit", "q"])
        r.register("model", self._cmd_model, "Show current LLM model")
        r.register("e", self._cmd_expand, "Expand tool call detail", ["expand"])

    # ── 事件处理 ────────────────────────────────────────────────────

    async def _handle_event(self, event: dict[str, Any]) -> None:
        t = event.get("type", "")

        if t == "llm.token":
            token = event.get("token", "")
            print(token, end="", flush=True)
            self._in_token_stream = True
            self._token_count += 1
            return

        # 非 token 事件前，确保 LLM 流已换行
        self._ensure_newline()

        if t == "step.started":
            step = event.get("step", 0)
            print(f"  {_C['dim']}── step {step} ──{_C['reset']}")

        elif t == "tool.call_started":
            tool_use_id = str(event.get("tool_use_id", ""))
            tool_name = str(event.get("tool_name", ""))
            params = event.get("params") or {}
            self._pending_tools[tool_use_id] = ToolFoldable(
                tool_name=tool_name, params=params
            )

        elif t == "tool.call_finished":
            tool_use_id = str(event.get("tool_use_id", ""))
            elapsed_ms = event.get("elapsed_ms", 0)
            output = event.get("output", "")
            if tool_use_id in self._pending_tools:
                foldable = self._pending_tools.pop(tool_use_id)
                foldable.elapsed_ms = elapsed_ms
                foldable.output = output
                foldable.is_error = False  # 最终成功，重置错误标记
                foldable.finished = True
                foldable.id = len(self._foldables) + 1
                self._foldables.append(foldable)
                # 成功时默认折叠，显示绿色摘要行
                print(
                    f"  {_C['cyan']}●{_C['reset']} {foldable.summary()}"
                    f"  {_C['green']}done{_C['reset']}"
                    f"  {_C['dim']}[#{foldable.id}] /e {foldable.id}{_C['reset']}"
                )

        elif t == "tool.call_failed":
            tool_use_id = str(event.get("tool_use_id", ""))
            elapsed_ms = event.get("elapsed_ms", 0)
            error_msg = event.get("error_message", "")
            output = event.get("output", "")
            attempt = event.get("attempt", 1)
            is_final = event.get("final", False)
            if tool_use_id in self._pending_tools:
                foldable = self._pending_tools[tool_use_id]
                foldable.elapsed_ms = elapsed_ms
                foldable.output = output or error_msg
                foldable.is_error = True
                if not is_final:
                    # 中间重试：只显示简短提示，不 pop，等最终 tool.call_finished
                    print(
                        f"  {_C['yellow']}⚠ {foldable.tool_name}"
                        f" failed (attempt {attempt}), retrying...{_C['reset']}"
                    )
                else:
                    # 最终失败：pop 并展开显示
                    self._pending_tools.pop(tool_use_id)
                    foldable.finished = True
                    foldable.id = len(self._foldables) + 1
                    self._foldables.append(foldable)
                    print(
                        f"  {_C['red']}●{_C['reset']} {foldable.summary()}"
                        f"  {_C['red']}failed{_C['reset']}"
                    )
                    self.console.print(foldable.detail_panel())

        elif t == "permission.requested":
            tool_name = str(event.get("tool_name", ""))
            preview = str(event.get("param_preview", ""))
            self._pending_permission_id = str(event.get("tool_use_id", ""))

            panel_text = Text()
            panel_text.append("⚠ Permission Required\n", style="bold yellow")
            panel_text.append(f"Tool: ", style="dim")
            panel_text.append(f"{tool_name}\n", style="yellow")
            if preview:
                panel_text.append(f"Preview: ", style="dim")
                panel_text.append(f"{preview}\n", style="yellow")
            panel_text.append(
                "\n[y] allow once  [a] always  [n] deny once  [d] always deny",
                style="dim",
            )
            self.console.print(Panel(panel_text, border_style="yellow", padding=(0, 1)))

        elif t == "permission.granted":
            decision = event.get("decision", "")
            icon = "✓" if "allow" in decision else "✗"
            color = "green" if "allow" in decision else "red"
            print(f"  {_C[color]}{icon} {decision}{_C['reset']}")

        elif t == "permission.denied":
            decision = event.get("decision", "")
            print(f"  {_C['red']}✗ {decision}{_C['reset']}")

        elif t == "run.started":
            run_id = event.get("run_id", "")
            goal = event.get("goal", "")
            self._run_start_time = time.time()
            self._token_count = 0
            short_goal = goal[:80] + "..." if len(goal) > 80 else goal
            print(
                f"\n  {_C['dim']}run {_C['cyan']}{run_id}{_C['dim']}  {short_goal}{_C['reset']}"
            )

        elif t == "run.finished":
            status = event.get("status", "")
            steps = event.get("steps", 0)
            reason = event.get("reason", "")
            if status == "success":
                print(
                    f"  {_C['green']}✓ completed{_C['reset']}"
                    f"  {_C['dim']}{steps} steps{_C['reset']}"
                )
            else:
                detail = f"  {reason}" if reason else ""
                print(
                    f"  {_C['red']}✗ failed{detail}{_C['reset']}"
                    f"  {_C['dim']}{steps} steps{_C['reset']}"
                )

        elif t == "llm.usage":
            inp = event.get("input_tokens", 0)
            out = event.get("output_tokens", 0)
            ctx = event.get("context_pct", 0.0)
            self._print_ctx_bar(ctx)
            print(f"  {_C['dim']}tokens  in={inp}  out={out}{_C['reset']}")

        elif t == "llm.model_selected":
            model = event.get("model", "")
            print(f"  {_C['dim']}model: {model}{_C['reset']}")

        elif t == "context.compacted":
            orig = event.get("original_tokens", 0)
            summary = event.get("summary_tokens", 0)
            print(
                f"  {_C['cyan']}⚡ Context compacted{_C['reset']}"
                f"  {_C['dim']}original≈{orig} → summary={summary}{_C['reset']}"
            )

        elif t == "subagent.started":
            run_id = event.get("run_id", "")
            description = event.get("description", "")
            self._subagent_descriptions[run_id] = description
            short_id = run_id[:8] if len(run_id) >= 8 else run_id
            desc = description[:60] + "..." if len(description) > 60 else description
            print(
                f"  {_C['dim']}┌─ {_C['cyan']}{desc}{_C['dim']}  {short_id}{_C['reset']}"
            )

        elif t == "subagent.finished":
            run_id = event.get("run_id", "")
            status = event.get("status", "")
            description = self._subagent_descriptions.pop(run_id, "")
            desc = description[:60] + "..." if len(description) > 60 else description
            if status == "success":
                print(f"  {_C['dim']}└─ {_C['green']}✓{_C['reset']} {desc}")
            else:
                print(f"  {_C['dim']}└─ {_C['red']}✗{_C['reset']} {desc}")

        elif t == "skill.invoked":
            skill_name = event.get("skill_name", "")
            arguments = event.get("arguments", "")
            args_preview = arguments[:60] if arguments else ""
            print(
                f"  {_C['cyan']}/{skill_name}{_C['reset']}"
                f"  {_C['dim']}{args_preview}{_C['reset']}"
            )

        elif t == "log.line":
            level = event.get("level", "INFO")
            source = event.get("source", "")
            message = event.get("message", "")
            if level == "ERROR":
                level_color = _C['bold'] + _C['red']
            elif level == "WARNING":
                level_color = _C['yellow']
            else:
                level_color = _C['dim']
            print(
                f"  {level_color}{level}{_C['reset']}"
                f"  {_C['dim']}{source}{_C['reset']}  {message}"
            )

        elif t == "session.waiting_for_input":
            elapsed = (
                time.time() - self._run_start_time
                if self._run_start_time
                else 0
            )
            if elapsed > 0.1 and self._token_count > 0:
                print(
                    f"  {_C['dim']}({elapsed:.1f}s, {self._token_count} tokens){_C['reset']}"
                )
            self._pending_permission_id = None
            self._busy = False

        elif t == "session.closed":
            sid = event.get("session_id", "")
            print(f"  {_C['yellow']}session closed  {sid}{_C['reset']}")
            self._busy = False

    # 若当前正在输出 LLM token，补一个换行
    def _ensure_newline(self) -> None:
        if self._in_token_stream:
            print()
            self._in_token_stream = False

    # 生成 context 占用率的彩色进度条
    def _print_ctx_bar(self, pct: float) -> None:
        filled = int(pct * 20)
        bar = "█" * filled + "░" * (20 - filled)
        label = f"ctx:{pct * 100:.1f}%"
        if pct >= 0.85:
            color = _C["bold"] + _C["red"]
        elif pct >= 0.70:
            color = _C["yellow"]
        else:
            color = _C["dim"]
        print(f"  {color}{label} {bar}{_C['reset']}")

    # 打印欢迎消息
    def _print_welcome(self) -> None:
        text = Text()
        text.append("KamaClaude REPL\n", style="bold cyan")
        text.append("Type your message and press Enter to chat\n", style="dim")
        text.append("Type /help for commands  ·  Ctrl+C to cancel\n", style="dim")
        self.console.print(Panel(text, border_style="blue", padding=(0, 2)))

    # ── 命令实现 ────────────────────────────────────────────────────

    async def _cmd_help(self, args: str) -> bool:
        text = Text()
        text.append("KamaClaude REPL Commands\n", style="bold cyan underline")
        text.append(self._registry.help_text())
        text.append("\n\n")
        text.append("Tips:\n", style="bold")
        text.append("  • Type freely to chat with the AI\n", style="dim")
        text.append("  • Use Ctrl+C to cancel the current run\n", style="dim")
        text.append("  • When permission prompt appears: y/a/n/d\n", style="dim")
        text.append("  • Use /e to expand the latest tool call detail\n", style="dim")
        self.console.print(Panel(text, border_style="blue", padding=(0, 1)))
        return True

    async def _cmd_clear(self, args: str) -> bool:
        self.console.clear()
        return True

    async def _cmd_history(self, args: str) -> bool:
        if not self._foldables:
            self.console.print("  (no tool calls yet)", style="dim")
            return True
        text = Text()
        text.append(f"Tool call history ({len(self._foldables)} total)\n", style="bold")
        for block in self._foldables:
            status = "failed" if block.is_error else "done"
            color = "red" if block.is_error else "green"
            text.append(
                f"  #{block.id}  {block.tool_name}  ", style="dim"
            )
            text.append(f"{status}", style=color)
            text.append(f"  {block.elapsed_ms}ms\n", style="dim")
        self.console.print(Panel(text, border_style="blue", padding=(0, 1)))
        return True

    async def _cmd_stats(self, args: str) -> bool:
        text = Text()
        text.append("Session Statistics\n", style="bold")
        text.append(f"  Session ID: {self.session_id}\n", style="dim")
        text.append(f"  Tool calls: {len(self._foldables)}\n", style="dim")
        text.append(f"  Core:       {self.config.host}:{self.config.port}\n", style="dim")
        text.append(f"  Provider:   {self.config.llm.provider}\n", style="dim")
        text.append(f"  Model:      {self.config.llm.default_model}\n", style="dim")
        self.console.print(Panel(text, border_style="blue", padding=(0, 1)))
        return True

    async def _cmd_cancel(self, args: str) -> bool:
        if not self.session_id:
            self.console.print("  No active session", style="yellow")
            return True
        try:
            result = await self.client.send_command(
                "session.cancel_run", {"session_id": self.session_id}
            )
            msg = result.get("message", "cancelled")
            self.console.print(f"  ⚡ {msg}", style="yellow")
        except IpcError as e:
            self.console.print(f"  ✗ cancel failed: {e}", style="red")
        return True

    async def _cmd_compact(self, args: str) -> bool:
        if not self.session_id:
            self.console.print("  No active session", style="yellow")
            return True
        try:
            result = await self.client.send_command(
                "session.compact",
                {"session_id": self.session_id, "focus": args},
            )
            saved = result.get("saved_tokens", 0)
            self.console.print(f"  ⚡ compacted (~{saved} tokens saved)", style="green")
        except IpcError as e:
            self.console.print(f"  ✗ compact failed: {e}", style="red")
        return True

    async def _cmd_exit(self, args: str) -> bool:
        self.console.print("  Goodbye!", style="dim")
        self._running = False
        return False

    async def _cmd_model(self, args: str) -> bool:
        text = Text()
        text.append("LLM Configuration\n", style="bold")
        text.append(f"  Provider: {self.config.llm.provider}\n", style="dim")
        text.append(f"  Model:    {self.config.llm.default_model}\n", style="dim")
        text.append(f"  Base URL: {self.config.llm.base_url or 'default'}\n", style="dim")
        self.console.print(Panel(text, border_style="blue", padding=(0, 1)))
        return True

    async def _cmd_expand(self, args: str) -> bool:
        """展开工具调用详情：/e 展开最近一个，/e N 展开第 N 个。"""
        if not self._foldables:
            self.console.print("  No tool calls to expand", style="dim")
            return True
        if args.strip():
            try:
                idx = int(args.strip()) - 1
                block = self._foldables[idx]
            except (ValueError, IndexError):
                self.console.print(f"  Invalid block ID: {args}", style="yellow")
                return True
        else:
            block = self._foldables[-1]
        self.console.print(block.detail_panel())
        return True

    # ── 主循环 ──────────────────────────────────────────────────────

    async def run(self) -> int:
        # 【新增】自动重连循环
        while self._running:
            try:
                await self.client.connect()
            except (ConnectionRefusedError, OSError):
                self.console.print(
                    f"[red]core not running ({self.config.host}:{self.config.port}), "
                    f"retrying in 2s...[/]"
                )
                await asyncio.sleep(2)
                continue

            self.client.on_event(self._handle_event)
            loop_task = asyncio.create_task(self.client.run_event_loop())

            try:
                await self.client.send_command(
                    "event.subscribe",
                    {
                        "topics": [
                            "session.*",
                            "run.*",
                            "step.*",
                            "tool.*",
                            "llm.*",
                            "permission.*",
                            "context.*",
                            "subagent.*",
                            "skill.*",
                            "log.*",
                        ],
                        "scope": "global",
                    },
                )
                created = await self.client.send_command(
                    "session.create", {"mode": "chat"}
                )
                self.session_id = str(created["session_id"])
                self._print_welcome()

                # 输入循环
                while self._running:
                    try:
                        line = await _readline("> ")
                    except (EOFError, KeyboardInterrupt):
                        # 【新增】Ctrl+C 发送 cancel_run 而不是退出
                        if self.session_id and self._busy:
                            try:
                                await self.client.send_command(
                                    "session.cancel_run",
                                    {"session_id": self.session_id},
                                )
                                self.console.print(
                                    "  ⚡ run cancelled", style="yellow"
                                )
                            except IpcError:
                                pass
                            continue
                        break

                    content = line.strip()
                    if not content:
                        continue

                    # 权限审批优先处理
                    if self._pending_permission_id:
                        decision = _DECISION_MAP.get(content.lower())
                        if decision is None:
                            print(
                                f"  {_C['yellow']}"
                                f"enter y (allow), a (always), n (deny), d (always deny)"
                                f"{_C['reset']}"
                            )
                            continue
                        tid = self._pending_permission_id
                        self._pending_permission_id = None
                        await self.client.send_command(
                            "permission.respond",
                            {"tool_use_id": tid, "decision": decision},
                        )
                        continue

                    # / 命令处理
                    if content.startswith("/"):
                        parts = content[1:].split(maxsplit=1)
                        cmd_name = parts[0].lower()
                        cmd_args = parts[1] if len(parts) > 1 else ""
                        handler = self._registry.get(cmd_name)
                        if handler:
                            try:
                                should_continue = await handler(cmd_args)
                                if not should_continue:
                                    break
                            except Exception as e:
                                self.console.print(
                                    f"  ✗ command error: {e}", style="red"
                                )
                            continue
                        else:
                            self.console.print(
                                f"  [red]Unknown command: /{cmd_name}.[/red] "
                                f"Type /help for list."
                            )
                            continue

                    # 普通聊天消息
                    self.console.print(f"\n[bold blue]You:[/bold blue] {content}\n")
                    self._run_start_time = time.time()
                    self._token_count = 0
                    self._busy = True
                    try:
                        await self.client.send_command(
                            "session.send_message",
                            {"session_id": self.session_id, "content": content},
                        )
                    except IpcError as e:
                        self.console.print(f"  [red]✗ send error: {e}[/red]")
                        self._busy = False

                # 关闭会话
                if self.session_id:
                    try:
                        await self.client.send_command(
                            "session.close", {"session_id": self.session_id}
                        )
                    except IpcError:
                        pass

            except IpcError as e:
                self.console.print(f"[red]IPC error: {e}[/red]")
            finally:
                loop_task.cancel()
                try:
                    await loop_task
                except asyncio.CancelledError:
                    pass
                await self.client.close()

            if self._running:
                self.console.print("[yellow]Disconnected. Reconnecting in 2s...[/]")
                await asyncio.sleep(2)

        self.console.print("\n[dim]Session ended.[/dim]")
        return 0


# 在线程池中读取 stdin，避免阻塞 socket event loop
async def _readline(prompt: str) -> str:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, input, prompt)


def cmd_repl(config: KamaConfig) -> None:
    """启动 Claude Code 风格 REPL。"""
    app = ReplApp(config)
    try:
        exit_code = asyncio.run(app.run())
    except KeyboardInterrupt:
        print(f"\n{_C['dim']}Interrupted.{_C['reset']}")
        sys.exit(130)
    sys.exit(exit_code)
