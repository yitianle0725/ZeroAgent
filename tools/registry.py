from __future__ import annotations

import re
import sqlite3

from contextlib import closing
from pathlib import Path
from time import perf_counter
from typing import Any

from openai.types.chat import ChatCompletionToolParam
from pydantic import ValidationError

from common.logger import get_logger
from core.message import ToolCall
from tools.base import BaseTool, ToolArgs, ToolResult


# 获取当前模块的日志器
logger = get_logger(__name__)


# ==================== 工具注册管理器 ====================

class ToolRegistry:
    """ZeroAgent 工具注册管理器。

    负责工具注册、工具查找、Schema 导出、
    参数解析与校验、工具执行及调用日志记录。
    """

    def __init__(
        self,
        db_path: Path | None = None,
    ) -> None:
        """初始化工具注册管理器。

        Args:
            db_path: SQLite 数据库路径。
                未提供时仅保留控制台执行日志。
        """

        # 保存调用记录数据库路径
        # 允许单元测试及临时工具调用不使用数据库
        self._db_path = db_path

        # 使用工具名称作为唯一索引
        self._tools: dict[str, BaseTool[Any]] = {}


    # ==================== 工具注册 ====================

    def register(
        self,
        tool: BaseTool[Any],
    ) -> None:
        """注册工具实例。

        在程序初始化阶段完成工具定义校验，
        避免非法工具或重复工具进入运行流程。

        Args:
            tool: 需要注册的工具实例。

        Raises:
            ValueError: 工具名称、描述不合法或工具重复注册。
            TypeError: 工具参数模型不合法。
        """

        # 获取工具基本信息
        # 使用 getattr 避免具体工具遗漏属性时直接触发 AttributeError
        name = getattr(tool, "name", None)
        description = getattr(tool, "description", None)
        model = getattr(tool, "args_model", None)

        # 校验工具名称
        # 统一限制为英文字母、数字、下划线和连字符
        # 长度限制为 1~64 个字符
        if (
            not isinstance(name, str)
            or not re.fullmatch(
                r"[a-zA-Z0-9_-]{1,64}",
                name,
            )
        ):
            raise ValueError("工具名称缺失或格式不合法")

        # 禁止重复注册同名工具
        # 避免后注册的工具覆盖已有工具
        if name in self._tools:
            raise ValueError(
                f"工具重复注册：{name}"
            )

        # 校验工具描述
        if (
            not isinstance(description, str)
            or not description.strip()
        ):
            raise ValueError(
                f"工具缺少描述：{name}"
            )

        # 校验参数模型必须是 ToolArgs 的子类
        if (
            not isinstance(model, type)
            or not issubclass(model, ToolArgs)
        ):
            raise TypeError(
                f"{name} 的 args_model 必须是 ToolArgs 的子类"
            )

        # 保存工具实例
        self._tools[name] = tool

    # ==================== 工具描述导出 ====================

    def schemas(self) -> list[ChatCompletionToolParam]:
        """获取所有已注册工具的 Schema。

        Returns:
            可以直接传递给 Model.chat() 的工具描述列表。
        """

        return [
            tool.to_schema()
            for tool in self._tools.values()
        ]

    # ==================== 工具执行入口 ====================

    def execute(
        self,
        call: ToolCall,
        *,
        session_id: str,
    ) -> ToolResult:
        """根据模型生成的工具调用请求执行工具。

        负责工具查找、异常处理和执行日志记录。

        Args:
            call: 从模型响应中解析出的工具调用请求。
            session_id: 当前会话 ID，由 Runtime 负责传入。

        Returns:
            工具执行结果。
        """

        # 校验 Runtime 提供的会话 ID
        if not session_id.strip():
            raise ValueError("会话 ID 不能为空")

        # 记录工具调用开始时间
        start = perf_counter()

        # 根据工具名称查找已注册工具
        tool = self._tools.get(call.name)

        # 为本次工具调用绑定日志上下文
        # 未知工具不直接记录模型提供的任意名称
        log = logger.bind(
            tool_name=tool.name if tool else "unknown",
            tool_call_id=call.id,
        )

        try:
            # 模型请求了不存在的工具
            if tool is None:
                result = ToolResult(
                    ok=False,
                    content="未知工具，请选择已声明的工具",
                )

            else:
                # 解析并校验参数，执行具体工具
                result = self._invoke(
                    tool=tool,
                    raw=call.arguments,
                    session_id=session_id,
                )

        except Exception as exc:
            # 捕获工具执行过程中未预期的异常
            # 仅记录异常类型，避免泄露数据库信息、密钥等敏感内容
            log.error(
                "tool_exception",
                error_type=type(exc).__name__,
            )

            # 工具可能已经产生部分副作用
            # 不能简单地将执行异常视为操作完全没有发生
            result = ToolResult(
                ok=False,
                content="工具执行异常，执行状态未知，请勿自动重试",
            )

        # ==================== 记录工具执行日志 ====================

        # 计算实际工具调用耗时
        # 不将后续数据库日志写入时间计入工具执行时间
        duration_ms = round(
            (perf_counter() - start) * 1000
        )

        # 保留控制台结构化日志
        log.info(
            "tool_completed",
            ok=result.ok,
            duration_ms=duration_ms,
        )

        # ==================== 持久化工具调用记录 ====================

        # 仅保存工具调用元数据
        # 不保存工具参数、工具返回内容及 API Key
        if self._db_path is not None:

            try:
                # 使用独立的短连接记录工具执行信息
                with closing(
                    sqlite3.connect(
                        self._db_path,
                        timeout=1,
                    )
                ) as db:

                    # 初始化工具调用记录表
                    db.execute(
                        """
                        CREATE TABLE IF NOT EXISTS tool_calls (
                            id INTEGER PRIMARY KEY,
                            session_id TEXT NOT NULL,
                            call_id TEXT NOT NULL,
                            tool_name TEXT NOT NULL,
                            ok INTEGER NOT NULL,
                            duration_ms INTEGER NOT NULL,
                            created_at TEXT DEFAULT CURRENT_TIMESTAMP
                        )
                        """
                    )

                    # 保存本次工具调用记录
                    db.execute(
                        """
                        INSERT INTO tool_calls (
                            session_id,
                            call_id,
                            tool_name,
                            ok,
                            duration_ms
                        )
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            session_id,
                            call.id,
                            tool.name if tool else "unknown",
                            result.ok,
                            duration_ms,
                        ),
                    )

                    # 提交事务
                    db.commit()

            except sqlite3.Error:
                # 调用记录属于辅助功能
                # 写入失败不应改变已经完成的工具业务结果
                log.warning(
                    "tool_trace_write_failed"
                )

        return result

    # ==================== 参数校验与工具调用 ====================

    @staticmethod
    def _invoke(
        tool: BaseTool[Any],
        raw: str,
        session_id: str,
    ) -> ToolResult:
        """解析模型生成的参数并调用具体工具。

        Args:
            tool: 已注册的工具实例。
            raw: 模型生成的原始 JSON 参数字符串。
            session_id: 当前会话 ID。

        Returns:
            工具执行结果。
        """

        try:
            # 使用 Pydantic 解析 JSON 并校验参数
            # 校验成功后获得对应的参数模型实例
            arguments = tool.args_model.model_validate_json(
                raw
            )

        except ValidationError as exc:
            # 获取首个参数校验错误
            # 不回显原始输入和异常上下文
            error = exc.errors(
                include_input=False,
                include_context=False,
            )[0]

            # 模型生成的 JSON 格式不合法
            if error["type"] == "json_invalid":
                return ToolResult(
                    ok=False,
                    content="参数不是合法 JSON，请重新生成 JSON 对象",
                )

            # 获取参数错误的位置
            # 兼容嵌套字段以及根节点错误
            field = ".".join(
                map(str, error["loc"])
            ) or "arguments"

            # 将参数校验错误反馈给模型
            return ToolResult(
                ok=False,
                content=(
                    f"参数 {field} 校验失败"
                    f"（{error['type']}）"
                ),
            )

        # 参数校验通过，执行具体工具
        # session_id 由 Runtime 独立传入
        result = tool.execute(
            arguments,
            session_id=session_id,
        )

        # 保护统一的工具返回值契约
        if not isinstance(result, ToolResult):
            raise TypeError(
                "工具必须返回 ToolResult"
            )

        return result