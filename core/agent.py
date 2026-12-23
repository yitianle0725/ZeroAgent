from __future__ import annotations

import json

from collections.abc import Sequence
from dataclasses import replace

from common.exception import ModelError
from common.logger import get_logger

from core.context import ContextBuilder, Turn
from core.message import Message
from core.model import DeepSeekModel

from memory.memory import Recall

from tools.registry import ToolRegistry


# 获取当前模块的日志器
logger = get_logger(__name__)


# ==================== Agent Runtime ====================

class Agent:
    """ZeroAgent 核心运行模块。

    负责：
        1. 接收当前用户输入。
        2. 构建模型上下文。
        3. 向模型提供可用工具 Schema。
        4. 解析模型回复及工具调用请求。
        5. 执行工具并追加结果消息。
        6. 根据模型决策继续循环或结束任务。
        7. 限制最大执行步数及输入 Token 预算。
        8. 返回完整对话轮次。

    一次 run 对应一次用户请求，
    内部允许进行多次模型调用。

    Session 历史及 Memory 由外部管理。
    """

    def __init__(
        self,
        model: DeepSeekModel,
        context_builder: ContextBuilder,
        *,
        registry: ToolRegistry | None = None,
        max_steps: int = 8,
    ) -> None:
        """初始化 Agent 所需的依赖。

        Args:
            model: 大模型客户端。
            context_builder: 上下文构建器。
            registry: 工具注册管理器。
            max_steps: 单次用户请求允许的最大模型调用次数。

        Raises:
            ValueError: 最大执行步数不合法。
        """

        # 校验最大执行步数
        if max_steps < 1:
            raise ValueError(
                "max_steps 必须为正数"
            )

        # 大模型客户端
        self.model = model

        # 上下文构建器
        self.context_builder = context_builder

        # 工具注册管理器
        # 允许不传入工具，以兼容纯文本对话模式
        self.registry = registry

        # 最大模型调用次数
        self.max_steps = max_steps

    # ==================== 工具 Token 估算 ====================

    def _json_tokens(
        self,
        value: object,
    ) -> int:
        """估算工具 Schema 或工具消息占用的 Token。

        工具调用消息除了 content 之外，
        还包含工具名称、参数、调用 ID 等结构化信息。

        因此需要对完整序列化结构进行 Token 估算。

        Args:
            value: 可以序列化为 JSON 的对象。

        Returns:
            估算的 Token 数量。
        """

        # 使用紧凑 JSON 格式，减少无意义的空白字符
        text = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        # 复用项目已有的 TokenCounter
        return self.context_builder.token_counter.count_text(
            text
        )

    # ==================== Agent 核心执行入口 ====================

    def run(
        self,
        user_input: str,
        history: Sequence[Turn],
        *,
        session_id: str | None = None,
        recall: Recall | None = None,
    ) -> Turn:
        """执行一次完整的 Agent 任务。

        Args:
            user_input: 当前用户输入。
            history: 当前会话已经完成的历史对话。
            session_id: 当前会话 ID。
            recall: Memory 模块召回的历史记忆。

        Returns:
            包含用户原始输入及模型最终回复的 Turn。

        Raises:
            ValueError: 输入、会话或 Token 预算不合法。
            ModelError: 模型调用失败或达到最大执行步数。
        """

        # ==================== Step 1：构建原始用户消息 ====================

        # 保留用户原始输入
        # 避免将召回记忆及工具消息写入用户输入字段
        current = Message(
            role="user",
            content=user_input,
        )

        # ==================== Step 2：加载可用工具 ====================

        registry = self.registry

        # 每次用户请求开始时获取一次工具 Schema
        # 本次 Agent Loop 内复用同一份工具定义
        schemas = (
            registry.schemas()
            if registry is not None
            else []
        )

        # 获取当前会话 ID
        sid = (session_id or "").strip()

        # 开启工具调用时必须提供有效会话 ID
        # 避免不同用户或窗口错误共享工具数据
        if schemas and not sid:
            raise ValueError(
                "启用工具时必须传入当前 session_id"
            )

        # ==================== Step 3：初始化运行状态 ====================

        # 仅保存当前 Run 内部产生的临时消息
        # 包括 assistant 工具调用请求及 role=tool 的执行结果
        pending: list[Message] = []

        # 保存本轮已经处理过的工具调用 ID
        # 防止模型重复返回同一个调用 ID
        seen_ids: set[str] = set()

        # 为工具 Schema 预留输入 Token 预算
        reserved = (
            self._json_tokens(schemas)
            if schemas
            else 0
        )

        # ==================== Step 4：进入 Agent Loop ====================

        for step in range(
            1,
            self.max_steps + 1,
        ):

            # ==================== 4.1 计算当前可用预算 ====================

            # 扣除工具 Schema 及本轮已有工具消息的 Token 开销
            budget = (
                self.context_builder.max_input_tokens
                - reserved
            )

            # 工具相关内容已经耗尽输入预算
            if budget <= 0:
                raise ValueError(
                    "工具定义和调用记录已耗尽输入 Token 预算"
                )

            # ==================== 4.2 构建当前上下文 ====================

            # 创建一份具有当前剩余预算的 ContextBuilder
            # 保留原有 ContextBuilder 的配置不变
            builder = replace(
                self.context_builder,
                max_input_tokens=budget,
            )

            # 按照剩余 Token 预算重新筛选完整历史对话
            messages = builder.build(
                history=history,
                current=current,
                recall=recall,
            )

            # 追加当前 Run 已经产生的完整工具调用消息
            messages.extend(pending)

            # ==================== 4.3 转换 SDK 消息格式 ====================

            params = [
                message.to_param()
                for message in messages
            ]

            # 记录当前 Agent Step 的基本信息
            # 不记录原始用户输入及工具返回内容
            logger.debug(
                "agent_step",
                step=step,
                message_count=len(params),
                reserved_tokens=reserved,
            )

            # ==================== 4.4 请求大模型 ====================

            if schemas:

                # 提供当前可用工具描述
                # 由模型自主决定直接回答还是调用工具
                reply = self.model.chat(
                    params,
                    tools=schemas,
                )

            else:

                # 未注册工具时兼容原有纯文本对话模式
                reply = self.model.chat(
                    params
                )

            # ==================== 4.5 解析模型响应 ====================

            # 将 SDK 回复转换为 ZeroAgent 内部消息结构
            assistant = Message.from_sdk(
                reply
            )

            # 当前模型请求调用的全部工具
            calls = assistant.tool_calls

            # ==================== 4.6 判断是否结束任务 ====================

            # 模型没有请求调用工具
            # 当前回复即为最终回答
            if not calls:

                return Turn(
                    user=current,
                    assistant=assistant,
                )

            # ==================== 4.7 工具执行前检查 ====================

            # 防止纯对话模式下出现意外工具调用
            if not schemas or registry is None:
                raise ModelError(
                    "当前未启用工具，模型却请求了工具调用"
                )

            # 已经达到最大允许的模型调用次数
            # 此时即使继续执行工具，也没有剩余模型调用机会
            # 因此不再执行新的工具，避免产生额外副作用
            if step == self.max_steps:
                raise ModelError(
                    "已达到模型调用上限，最后一批工具未执行"
                )

            # 检查本轮是否重复出现相同的工具调用 ID
            # 同一批次内部的重复 ID 已由 Message.from_sdk 校验
            if any(
                not call.id.strip()
                or call.id in seen_ids
                for call in calls
            ):
                raise ModelError(
                    "工具调用 ID 为空或在本轮中重复"
                )

            # ==================== 4.8 保存模型工具调用请求 ====================

            # 必须保留完整的 assistant 工具调用消息
            # 后续 tool 消息需要通过调用 ID 与它关联
            batch = [assistant]

            # ==================== 4.9 执行本批次全部工具 ====================

            # 第一版采用同步顺序执行
            # 模型一次可能请求多个工具
            for call in calls:

                # 记录已经处理的工具调用 ID
                seen_ids.add(call.id)

                # 通过 Registry 完成参数校验、工具执行、
                # 异常保护及调用记录持久化
                result = registry.execute(
                    call,
                    session_id=sid,
                )

                # 将工具执行结果转换为 tool 消息
                # 执行失败的结果也需要反馈给模型
                tool_message = Message(
                    role="tool",
                    tool_call_id=call.id,
                    content=result.to_content(),
                )

                # 保留当前工具对应的执行结果
                batch.append(tool_message)

            # ==================== 4.10 更新本轮消息列表 ====================

            # 保留完整的 assistant + tool 消息组合
            pending.extend(batch)

            # 累计当前批次工具消息的 Token 开销
            reserved += self._json_tokens(
                [
                    message.to_param()
                    for message in batch
                ]
            )

            # 当前 Step 结束
            # 进入下一次循环，由模型根据工具结果继续决策

        # 理论上的循环终止保护
        raise ModelError(
            "Agent 未能在限制内返回最终答案"
        )