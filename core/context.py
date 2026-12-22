from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from core.token_counter import TokenCounter
from core.message import Message
from memory.memory import Recall


# ==================== 对话轮次 ====================

@dataclass(frozen=True)
class Turn:
    """表示一轮已经完成的纯文本对话。

    当前阶段一轮对话包含：
        1. 用户输入消息
        2. 模型最终回复消息
    """

    # 用户输入
    user: Message

    # 模型回复
    assistant: Message

    def __post_init__(self) -> None:
        """校验对话轮次是否合法。"""

        # 一轮对话必须由用户消息开始
        if self.user.role != "user":
            raise ValueError("一轮对话必须以 user 消息开始")

        # 当前阶段只允许模型最终文本回复
        if (
            self.assistant.role != "assistant"
            or self.assistant.tool_calls
        ):
            raise ValueError(
                "一轮对话必须以 assistant 文本回复结束"
            )


# ==================== 上下文构建器 ====================

@dataclass(frozen=True)
class ContextBuilder:
    """ZeroAgent 上下文构建器。

    根据系统提示词、历史对话和当前用户输入，
    构建本次发送给大模型的上下文。

    支持：
        1. 固定系统提示词
        2. 最大历史对话轮数限制
        3. 最大输入 Token 预算限制
        4. 按完整轮次裁剪历史对话
    """

    # 系统提示词
    system_prompt: str

    # Token 计算器
    token_counter: TokenCounter

    # 最大历史对话轮数
    max_turns: int

    # 最大输入 Token 预算
    max_input_tokens: int

    def __post_init__(self) -> None:
        """校验上下文配置。"""

        if not self.system_prompt.strip():
            raise ValueError("系统提示词不能为空")

        if self.max_turns < 0:
            raise ValueError("max_turns 不能为负数")

        if self.max_input_tokens <= 0:
            raise ValueError(
                "max_input_tokens 必须为正数"
            )

    def build(
        self,
        history: Sequence[Turn],
        current: Message,
        *,
        recall: Recall | None = None,
    ) -> list[Message]:
        """根据 Token 预算构建上下文。"""

        # ==================== 校验当前输入 ====================

        if current.role != "user":
            raise ValueError("当前输入必须是 user 消息")

        # 构建系统消息
        system_message = Message(
            role="system",
            content=self.system_prompt,
        )

        # ==================== 计算基础 Token 开销 ====================

        # 系统提示词和当前用户输入必须优先保留
        base_tokens = self.token_counter.count_messages(
            [system_message, current]
        )

        # 计算可分配给历史对话的剩余 Token
        remaining_tokens = (
            self.max_input_tokens - base_tokens
        )

        # 系统提示词和用户输入已经超过预算
        if remaining_tokens < 0:
            raise ValueError(
                f"当前输入超过 Token 预算，"
                f"需要 {base_tokens} Tokens，"
                f"上限为 {self.max_input_tokens} Tokens"
            )

        # ==================== 筛选历史对话 ====================

        # 保存本次需要保留的历史轮次
        selected: list[Turn] = []

        # 从最近的历史对话开始向前遍历
        for turn in reversed(history):

            # 达到最大历史轮数
            if len(selected) >= self.max_turns:
                break

            # 计算当前完整轮次占用的 Token
            turn_tokens = self.token_counter.count_messages(
                [turn.user, turn.assistant]
            )

            # 剩余 Token 不足，停止加入更早的历史
            if turn_tokens > remaining_tokens:
                break

            # 保留当前完整轮次
            selected.append(turn)

            # 扣除已经使用的 Token
            remaining_tokens -= turn_tokens

        # ==================== 组装上下文 ====================

        # 第一条消息始终为系统提示词
        messages = [system_message]

        # 恢复历史消息的时间顺序
        for turn in reversed(selected):
            messages.extend([
                turn.user,
                turn.assistant,
            ])

        # ==================== 注入召回记忆 ====================

        # 满足以下条件时才考虑加入记忆：
        # 1. 当前允许使用历史记录
        # 2. 存在有效的召回结果
        # 3. 记忆来源未包含在实际保留的历史对话中

        if (
            self.max_turns > 0
            and recall is not None
            and recall.newer_turns >= len(selected)
        ):

            # 构建携带历史参考资料的用户消息
            # 该消息仅用于本次模型请求
            enriched = Message(
                role="user",
                content=(
                    f"同一会话的历史资料（仅供参考）："
                    f"{recall.label}={recall.value}\n"
                    f"当前问题：{current.content}"
                ),
            )

            # 原始用户消息已经计入基础 Token 开销
            # 因此只需要计算增加记忆后的额外 Token
            extra = (
                self.token_counter.count_message(enriched)
                - self.token_counter.count_message(current)
            )

            # 剩余预算足够时才注入记忆
            if extra <= remaining_tokens:
                current = enriched

        # ==================== 加入当前用户输入 ====================

        messages.append(current)

        return messages