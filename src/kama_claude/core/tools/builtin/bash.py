from __future__ import annotations

import asyncio
import os
import sys

from pydantic import BaseModel, ConfigDict, Field

from kama_claude.core.tools.base import BaseTool, ToolResult

_MAX_OUTPUT_BYTES = 64 * 1024  # 64 KB
_DEFAULT_TIMEOUT = 60


# 【新增】返回当前平台默认的 shell 执行方式
# Windows 优先用 PowerShell（支持 ls/cat/grep 等 Unix 别名）
# 可通过 KAMA_SHELL 环境变量覆盖（如 cmd、bash、pwsh）
def _get_shell() -> str:
    explicit = os.environ.get("KAMA_SHELL")
    if explicit:
        return explicit
    if sys.platform == "win32":
        return "powershell"
    return "bash"


# 【新增】包装命令为适合当前 shell 的格式
def _wrap_command(command: str) -> list[str] | str:
    shell = _get_shell()
    if shell == "powershell":
        # PowerShell: 用 -Command 执行，支持 ls/cat/grep 等别名
        # 【修复】PowerShell Error stream 不走 OS stderr，追加 2>&1 将其重定向到 stdout
        # 这样 Python asyncio 的 PIPE 才能捕获到错误输出
        return ["powershell", "-NoProfile", "-Command", f"{command} 2>&1"]
    if shell == "cmd":
        # cmd: 直接传字符串（create_subprocess_shell 会调用 cmd /c）
        return command
    # bash / sh / zsh 等: 直接传字符串
    return command


# 【新增】判断是否需要 create_subprocess_exec（传列表）而非 shell（传字符串）
def _use_exec() -> bool:
    return _get_shell() == "powershell"


class BashParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    command: str
    timeout: int = Field(default=_DEFAULT_TIMEOUT, ge=1, le=120)


class BashTool(BaseTool):
    params_model = BashParams
    name = "bash"
    description = (
        "Execute a shell command and return its output (stdout + stderr combined). "
        "Non-interactive only — commands requiring user input will hang and time out. "
        "Prefer short, focused commands. Output is truncated at 64 KB. "
        "IMPORTANT: The current environment is Windows with PowerShell. "
        "DO NOT use Unix commands like 'find', 'wc', 'grep', 'ls -R'. "
        "Use PowerShell equivalents instead: Get-ChildItem (gci), Measure-Object, Select-String. "
        "Use 'python' (NOT 'python3') to invoke Python on Windows. "
        "The ls/cat/grep PowerShell aliases are available but not all Unix tools are."
    )
    input_schema: dict[str, object] = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "Shell command to execute.",
            },
            "timeout": {
                "type": "integer",
                "description": f"Maximum seconds to wait (default {_DEFAULT_TIMEOUT}, max 120).",
            },
        },
        "required": ["command"],
    }

    # 在子进程中执行 shell 命令，合并 stdout/stderr，超时或非零退出码时返回错误
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        p = BashParams.model_validate(params)
        command = p.command
        timeout = p.timeout

        try:
            wrapped = _wrap_command(command)
            if _use_exec():
                # 【新增】PowerShell 等需要 exec（参数列表）
                proc = await asyncio.create_subprocess_exec(
                    *wrapped,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                )
            else:
                # bash / cmd: 用 shell 字符串
                proc = await asyncio.create_subprocess_shell(
                    wrapped,  # type: ignore[arg-type]
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                )
            try:
                stdout_bytes, _ = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout
                )
            except TimeoutError:
                proc.kill()
                await proc.communicate()
                return ToolResult(
                    content=f"[timeout after {timeout}s]",
                    is_error=True,
                    error_type="timeout",
                )
        except Exception as exc:
            return ToolResult(content=str(exc), is_error=True, error_type="runtime_error")

        # 先尝试 UTF-8，失败则尝试系统默认编码（Windows 通常是 GBK）
        try:
            output = stdout_bytes.decode("utf-8")
        except UnicodeDecodeError:
            import locale
            output = stdout_bytes.decode(locale.getencoding(), errors="replace")
        truncated = len(stdout_bytes) > _MAX_OUTPUT_BYTES
        if truncated:
            output = output[:_MAX_OUTPUT_BYTES] + "\n[truncated]"

        returncode = proc.returncode or 0
        if returncode != 0:
            return ToolResult(
                content=f"[exit {returncode}]\n{output}",
                is_error=True,
                error_type="runtime_error",
            )
        return ToolResult(content=output or "[no output]")
