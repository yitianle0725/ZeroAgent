from __future__ import annotations

from collections.abc import Sequence

from common.exception import ModelError
from common.logger import get_logger
from memory.memory import Recall
from core.context import ContextBuilder, Turn
from core.message import Message
from core.model import DeepSeekModel


# 获取当前模块的日志器
logger = get_logger(__name__)


# ==================== Agent Runtime ====================

class Agent:
    """ZeroAgent 核心运行模块。

    当前负责：
        1. 接收用户输入
        2. 构建用户消息
        3. 根据历史记录构建上下文
        4. 调用大模型
        5. 解析模型响应
        6. 返回完整对话轮次

    会话历史由外部管理。
    """

    def __init__(
        self,
        model: DeepSeekModel,
        context_builder: ContextBuilder,
    ) -> None:
        """初始化 Agent 所需的依赖。

        Args:
            model: 大模型客户端。
            context_builder: 上下文构建器。
        """

        # 大模型客户端
        self.model = model

        # 上下文构建器
        self.context_builder = context_builder

    def run(
        self,
        user_input: str,
        history: Sequence[Turn],
        *,
        recall: Recall | None = None,
    ) -> Turn:
        """执行一轮 Agent 对话。

        Args:
            user_input: 当前用户输入。
            history: 当前会话已完成的历史对话。
            recall: Memory 模块召回的历史记忆。

        Returns:
            包含用户输入和模型回复的完整 Turn 对象。

        Raises:
            ValueError: 用户输入为空或上下文超过预算。
            ModelError: 模型调用失败或模型响应异常。
        """

        # ==================== Step 1：构建用户消息 ====================

        # Message 内部负责校验消息内容是否合法
        current = Message(
            role="user",
            content=user_input,
        )

        # ==================== Step 2：构建上下文 ====================

        # 根据历史轮数、Token 预算和召回记忆构建上下文
        messages = self.context_builder.build(
            history=history,
            current=current,
            recall=recall,
        )

        # 记录上下文信息
        # 避免在日志中直接记录用户的完整聊天内容
        logger.debug(
            "context_built",
            history_turns=len(history),
            message_count=len(messages),
        )

        # ==================== Step 3：转换消息格式 ====================

        # 将 ZeroAgent 内部消息对象转换为 SDK 请求参数
        params = [
            message.to_param()
            for message in messages
        ]

        # ==================== Step 4：调用大模型 ====================

        # 使用上下文消息列表请求模型
        reply = self.model.chat(params)

        # ==================== Step 5：处理模型响应 ====================

        # 当前阶段仅支持纯文本对话
        # 后续在这里扩展工具调用逻辑
        if reply.tool_calls:
            raise ModelError(
                "当前为纯对话模式，模型意外返回了工具调用"
            )

        # 将 SDK 响应转换为 ZeroAgent 内部消息对象
        assistant = Message.from_sdk(reply)

        # ==================== Step 6：返回完整对话 ====================

        # 只有模型成功返回后，才构建完整的对话轮次
        return Turn(
            user=current,
            assistant=assistant,
        )