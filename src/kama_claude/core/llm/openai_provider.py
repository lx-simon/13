# 【新增】OpenAI 兼容格式的 LLM Provider，支持任何兼容 OpenAI API 的服务
# 参考：KamaAgenticRAG/backend/src/flowpay/core/llm/chat/openai_chat.py 的流式处理逻辑
from __future__ import annotations

import asyncio
import json
import logging
import os
# 【兼容 Python 3.11】datetime.UTC 在 3.11 不存在，用 timezone.utc 替代
from datetime import datetime, timezone
UTC = timezone.utc
from typing import Any

import httpx

from kama_claude.core.bus.events import LlmModelSelectedEvent, LlmTokenEvent, LlmUsageEvent
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.base import LLMProvider
from kama_claude.core.llm.types import LlmResponse, ToolCallBlock, UsageStats

_MAX_STREAM_RETRIES = 3
_RETRY_BACKOFF_S = (1.0, 2.0, 4.0)

# 常见 OpenAI 兼容模型的 context window（用于计算 context_pct）
_MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4-turbo": 128_000,
    "gpt-4": 8_192,
    "gpt-3.5-turbo": 16_384,
    "deepseek-chat": 64_000,
    "kimi-k2.6": 256_000,
}

log = logging.getLogger(__name__)


# 返回指定模型的最大 context window token 数
def _context_window(model: str) -> int:
    return _MODEL_CONTEXT_WINDOWS.get(model, 128_000)


# 返回当前 UTC 时间的 ISO 8601 字符串
def _now() -> str:
    return datetime.now(UTC).isoformat()


class OpenAIProvider(LLMProvider):
    """基于 httpx 的 OpenAI 兼容 API 流式调用适配器。

    支持任何提供 /chat/completions 流式接口的服务（OpenAI、DeepSeek、OpenRouter 等）。
    参考 KamaAgenticRAG 的 ChatStreamAccumulator 思想，手动聚合 SSE 流式响应。
    """

    # 初始化 OpenAI 兼容客户端；api_key 和 base_url 从 config 传入
    def __init__(
        self,
        model: str,
        api_key: str = "",
        base_url: str = "",
        client: Any = None,
    ) -> None:
        if client is not None:
            self._client: Any = client
            self._api_key = api_key
            self._base_url = base_url
        else:
            # 优先使用传入的 api_key，否则读环境变量 LLM_API_KEY / OPENAI_API_KEY
            self._api_key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
            if not self._api_key:
                raise SystemExit("LLM_API_KEY or OPENAI_API_KEY not set (required for OpenAI provider)")
            self._base_url = base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
            self._client = None
        self._model = model

    # 流式调用 OpenAI 兼容 API，逐 token 发布事件并返回 LlmResponse
    async def chat(
        self,
        messages: list[dict[str, object]],
        tool_schemas: list[dict[str, object]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        await bus.publish(
            LlmModelSelectedEvent(run_id=run_id, model=self._model, strategy="static", ts=_now())
        )

        # 构造 OpenAI 格式请求体
        openai_messages = self._convert_messages(messages, system)
        body: dict[str, Any] = {
            "model": self._model,
            "messages": openai_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tool_schemas:
            # 将 Anthropic 格式工具 schema 转换为 OpenAI 格式
            body["tools"] = self._convert_tools(tool_schemas)

        text_parts: list[str] = []
        final_message: dict[str, Any] = {}
        usage: dict[str, int] = {}

        for attempt in range(1, _MAX_STREAM_RETRIES + 1):
            text_parts = []
            final_message = {}
            usage = {}
            try:
                async with self._stream_request(body) as response:
                    # 记录 SSE 流的前几行原始内容（debug 级别）
                    line_count = 0
                    async for line in response.aiter_lines():
                        line_count += 1
                        if line_count <= 5:
                            log.debug("openai raw line[%d]: %r", line_count, line)
                        # 兼容：有些代理返回纯 JSON 行（无 data: 前缀）
                        stripped = line.strip()
                        if not stripped:
                            continue
                        if stripped.startswith("data:"):
                            data = stripped[5:].strip()
                        elif stripped.startswith("{"):
                            data = stripped
                        else:
                            continue
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue

                        log.debug("openai chunk: %s", chunk)

                        # 聚合 usage（可能在最后一个 chunk）
                        if chunk.get("usage"):
                            usage = chunk["usage"]

                        # 某些兼容 API 在 choices 为空时只发 usage
                        choices = chunk.get("choices", [])
                        if not choices:
                            continue

                        for choice in choices:
                            delta = choice.get("delta", {})
                            # 处理文本 token（content 可能为 null 或空字符串，用 is not None 判断）
                            content = delta.get("content")
                            if content is not None:
                                if attempt == 1:
                                    await bus.publish(LlmTokenEvent(run_id=run_id, token=content, ts=_now()))
                                text_parts.append(content)

                            # 聚合工具调用
                            if "tool_calls" in delta:
                                for tc_delta in delta["tool_calls"]:
                                    idx = tc_delta.get("index", 0)
                                    tc_key = f"tc_{idx}"
                                    if tc_key not in final_message:
                                        final_message[tc_key] = {
                                            "id": "",
                                            "type": "function",
                                            "function": {"name": "", "arguments": ""},
                                        }
                                    tc = final_message[tc_key]
                                    if tc_delta.get("id"):
                                        tc["id"] = tc_delta["id"]
                                    func_delta = tc_delta.get("function", {})
                                    if func_delta.get("name"):
                                        tc["function"]["name"] += func_delta["name"]
                                    if func_delta.get("arguments"):
                                        tc["function"]["arguments"] += func_delta["arguments"]

                            # 记录 finish_reason
                            if choice.get("finish_reason"):
                                final_message["_finish_reason"] = choice["finish_reason"]
                break  # success
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError) as exc:
                if attempt == _MAX_STREAM_RETRIES:
                    log.error(
                        "stream failed after %d attempts run_id=%s step=%d: %s",
                        _MAX_STREAM_RETRIES, run_id, step, exc,
                    )
                    raise
                delay = _RETRY_BACKOFF_S[attempt - 1]
                log.warning(
                    "stream dropped (attempt %d/%d) run_id=%s step=%d: %s — retrying in %.0fs",
                    attempt, _MAX_STREAM_RETRIES, run_id, step, exc, delay,
                )
                await asyncio.sleep(delay)

        # 解析工具调用
        tool_calls: list[ToolCallBlock] = []
        for key in sorted(final_message.keys()):
            if key.startswith("tc_"):
                tc = final_message[key]
                try:
                    args = json.loads(tc["function"]["arguments"]) if tc["function"]["arguments"] else {}
                except json.JSONDecodeError:
                    args = {}
                tool_calls.append(
                    ToolCallBlock(
                        id=tc.get("id", ""),
                        name=tc["function"]["name"],
                        input=args,
                    )
                )

        # 确定 stop_reason
        finish_reason = final_message.get("_finish_reason", "stop")
        stop_reason = "tool_use" if tool_calls else ("end_turn" if finish_reason == "stop" else finish_reason)

        # usage 处理（计算 context_pct = input_tokens / model_context_window）
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        context_pct = input_tokens / _context_window(self._model)

        await bus.publish(
            LlmUsageEvent(
                run_id=run_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                context_pct=context_pct,
                ts=_now(),
            )
        )

        return LlmResponse(
            stop_reason=stop_reason,
            tool_calls=tool_calls,
            text="".join(text_parts),
            thinking_blocks=[],
            usage=UsageStats(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                context_pct=context_pct,
            ),
        )

    # 将内部消息格式转换为 OpenAI 消息格式
    def _convert_messages(
        self, messages: list[dict[str, object]], system: str | None
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        if system:
            result.append({"role": "system", "content": system})
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content")
            if role == "assistant" and isinstance(content, list):
                # 将 Anthropic content blocks 转换为 OpenAI 格式
                openai_content = ""
                tool_calls: list[dict[str, Any]] = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            openai_content += block.get("text", "")
                        elif block.get("type") == "tool_use":
                            tool_calls.append({
                                "id": block.get("id", ""),
                                "type": "function",
                                "function": {
                                    "name": block.get("name", ""),
                                    "arguments": json.dumps(block.get("input", {})),
                                },
                            })
                        elif block.get("type") == "thinking":
                            # thinking blocks 转为文本备注
                            openai_content += f"\n[thinking: {block.get('thinking', '')}]\n"
                assistant_msg: dict[str, Any] = {"role": "assistant"}
                if openai_content:
                    assistant_msg["content"] = openai_content
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                result.append(assistant_msg)
            elif role == "user" and isinstance(content, list):
                # tool_result blocks 转为 tool 消息
                tool_results: list[dict[str, Any]] = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        tool_results.append({
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": block.get("content", ""),
                        })
                result.extend(tool_results)
            else:
                # 普通文本消息
                result.append({"role": role, "content": str(content) if content is not None else ""})
        return result

    # 将 Anthropic 格式工具 schema 转换为 OpenAI 格式
    def _convert_tools(self, tool_schemas: list[dict[str, object]]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for schema in tool_schemas:
            name = schema.get("name", "")
            description = schema.get("description", "")
            input_schema = schema.get("input_schema", schema.get("parameters", {}))
            result.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": input_schema,
                },
            })
        return result

    # 【修复】返回异步上下文管理器实例（非协程），由 async with 驱动请求发送与连接关闭
    def _stream_request(self, body: dict[str, Any]) -> Any:
        return _StreamContext(self._api_key, self._base_url, body)


# 【新增】httpx 流式响应的异步上下文管理器，在 __aenter__ 中发送请求、__aexit__ 中关闭连接
class _StreamContext:
    """延迟发送请求的异步上下文管理器；进入时发起 POST、退出时关闭 client + response。"""

    def __init__(self, api_key: str, base_url: str, body: dict[str, Any]) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._body = body
        self._client: Any = None
        self._response: Any = None

    async def __aenter__(self) -> Any:
        import httpx
        # 【修复】trust_env=False 防止 CC-SWITCH 等工具设置的环境代理干扰请求
        self._client = httpx.AsyncClient(timeout=120.0, trust_env=False)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        base = self._base_url.rstrip("/")
        # 【修复】若 base_url 不含 /v1 则自动补上，避免请求到 HTML 首页
        if not base.endswith("/v1"):
            base = base + "/v1"
        url = base + "/chat/completions"
        self._response = await self._client.post(url, headers=headers, json=self._body)
        self._response.raise_for_status()
        # 记录响应 content-type，确认 API 是否按 SSE 格式返回
        log.debug("openai response content-type=%s status=%s url=%s", self._response.headers.get("content-type"), self._response.status_code, url)
        return self._response

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._response is not None:
            await self._response.aclose()
        if self._client is not None:
            await self._client.aclose()
