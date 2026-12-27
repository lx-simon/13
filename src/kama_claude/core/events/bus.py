from __future__ import annotations

from collections.abc import Awaitable, Callable

from pydantic import BaseModel

# 【兼容 Python 3.11】PEP 695 type 语法在 3.11 不支持，改用普通赋值
EventHandler = Callable[[BaseModel], Awaitable[None]]


class EventBus:
    def __init__(self) -> None:
        self._subscribers: list[EventHandler] = []

    # 注册一个事件处理函数
    def subscribe(self, handler: EventHandler) -> None:
        self._subscribers.append(handler)

    # 按注册顺序依次调用所有订阅者
    async def publish(self, event: BaseModel) -> None:
        for handler in self._subscribers:
            await handler(event)
