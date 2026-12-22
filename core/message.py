from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from openai.types.chat import (
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionMessageFunctionToolCallParam,
)

from common.exception import ModelError


# ==================== 消息角色 ====================

# 限定 ZeroAgent 当前支持的消息角色
Role = Literal["system", "user", "assistant", "tool"]


# ==================== 工具调用结构 ====================

@dataclass(frozen=True)
class ToolCall:
    """模型生成的一次工具调用请求。"""

    # 工具调用唯一标识
    id: str

    # 工具名称，例如 calculator、search、todo
    name: str

    # 工具调用参数，保留模型返回的原始 JSON 字符串
    # 后续由 ToolRegistry 负责解析及校验
    arguments: str

    def to_param(self) -> ChatCompletionMessageFunctionToolCallParam:
        """将内部工具调用对象转换为 SDK 请求参数。"""

        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            },
        }


# ==================== 统一消息结构 ====================

@dataclass(frozen=True)
class Message:
    """ZeroAgent 统一消息对象。

    支持以下四种角色：
        system：系统提示词
        user：用户输入
        assistant：模型回复或工具调用请求
        tool：工具执行结果
    """

    # 消息角色
    role: Role

    # 消息正文
    # 模型请求调用工具时允许为空
    content: str | None = None

    # 模型请求调用的工具列表
    # 使用不可变元组保存多个工具调用
    tool_calls: tuple[ToolCall, ...] = ()

    # 工具执行结果关联的调用 ID
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        """消息对象初始化后进行合法性校验。"""

        # 校验消息角色
        if self.role not in ("system", "user", "assistant", "tool"):
            raise ValueError("未知的消息角色")

        # 只有 assistant 消息可以请求调用工具
        if self.tool_calls and self.role != "assistant":
            raise ValueError("只有 assistant 可以请求工具")

        # 工具执行结果必须关联对应的工具调用 ID
        if self.role == "tool":
            if not self.tool_call_id or not self.tool_call_id.strip():
                raise ValueError("工具结果缺少 tool_call_id")

        # 其他角色不能携带 tool_call_id
        elif self.tool_call_id is not None:
            raise ValueError("只有 tool 消息可以携带 tool_call_id")

        # 没有工具调用时，消息正文不能为空
        if not self.tool_calls and not (self.content or "").strip():
            raise ValueError("没有工具调用时，消息正文不能为空")

    @classmethod
    def from_sdk(cls, reply: ChatCompletionMessage) -> Message:
        """将 OpenAI SDK 返回的助手消息转换为内部消息对象。"""

        # 保存模型请求调用的工具
        calls = []

        # 记录工具调用 ID，防止同一批次出现重复 ID
        seen_ids = set()

        # 遍历模型返回的所有工具调用
        for item in reply.tool_calls or []:

            # 当前只支持 function 类型工具
            if item.type != "function":
                raise ModelError("当前只支持 function 类型的工具")

            # 校验工具调用 ID
            if not item.id or item.id in seen_ids:
                raise ModelError("工具调用 ID 缺失或重复")

            seen_ids.add(item.id)

            # 将 SDK 工具调用转换为内部 ToolCall 对象
            calls.append(
                ToolCall(
                    id=item.id,
                    name=item.function.name,
                    arguments=item.function.arguments,
                )
            )

        # 构建 assistant 消息对象
        return cls(
            role="assistant",
            content=reply.content,
            tool_calls=tuple(calls),
        )

    def to_param(self) -> ChatCompletionMessageParam:
        """将内部消息转换为 SDK 接收的请求字典。"""

        # ==================== Assistant 消息 ====================

        if self.role == "assistant":

            # 模型请求调用工具
            if self.tool_calls:
                return {
                    "role": "assistant",
                    "content": self.content,
                    "tool_calls": [
                        call.to_param()
                        for call in self.tool_calls
                    ],
                }

            # 模型直接回复文本
            return {
                "role": "assistant",
                "content": self.content,
            }

        # 其他角色的 content 已在 __post_init__ 中完成校验
        assert self.content is not None

        # ==================== Tool 消息 ====================

        if self.role == "tool":

            # tool_call_id 已在 __post_init__ 中完成校验
            assert self.tool_call_id is not None

            return {
                "role": "tool",
                "content": self.content,
                "tool_call_id": self.tool_call_id,
            }

        # ==================== System 消息 ====================

        if self.role == "system":
            return {
                "role": "system",
                "content": self.content,
            }

        # ==================== User 消息 ====================

        return {
            "role": "user",
            "content": self.content,
        }