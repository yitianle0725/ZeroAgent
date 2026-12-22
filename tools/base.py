from __future__ import annotations

import json

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Generic, TypeVar

from openai.types.chat import ChatCompletionToolParam
from pydantic import BaseModel, ConfigDict


# ==================== 工具执行结果 ====================

@dataclass(frozen=True)
class ToolResult:
    """统一的工具执行结果。

    用于描述一次工具调用的执行状态及返回内容。

    工具执行成功或发生可预期的业务错误时，
    均可以通过 ToolResult 返回结果，
    供 Agent 决定后续处理流程。
    """

    # 工具是否执行成功
    ok: bool

    # 工具返回的结果内容或错误说明
    content: str

    def __post_init__(self) -> None:
        """初始化后校验工具执行结果。"""

        # 工具返回内容不能为空
        # 即使没有查询到数据，也应返回明确的说明
        if (
            not isinstance(self.content, str)
            or not self.content.strip()
        ):
            raise ValueError("工具结果不能为空")

    def to_content(self) -> str:
        """将工具执行结果转换为 JSON 字符串。

        用于构建 role 为 tool 的消息正文。

        Returns:
            包含执行状态和返回内容的 JSON 字符串。
        """

        return json.dumps(
            {
                "ok": self.ok,
                "content": self.content,
            },
            # 保留中文字符，避免转换为 Unicode 转义序列
            ensure_ascii=False,
        )


# ==================== 工具参数基类 ====================

class ToolArgs(BaseModel):
    """所有工具参数模型的统一基类。

    通过 Pydantic 实现参数解析、类型校验、
    字段约束及 JSON Schema 自动生成。
    """

    # 设置所有工具参数模型共用的校验规则
    model_config = ConfigDict(

        # 禁止传入未声明的额外参数
        # 同时避免模型自行传入 session_id 等运行时信息
        extra="forbid",

        # 启用严格类型校验
        # 例如整数参数不接受字符串 "123"
        strict=True,

        # 自动去除字符串首尾的空白字符
        str_strip_whitespace=True,
    )


# ==================== 工具参数泛型 ====================

# 定义工具参数类型变量
# 限制参数模型必须为 ToolArgs 或其子类
ArgsT = TypeVar(
    "ArgsT",
    bound=ToolArgs,
)


# ==================== 工具抽象基类 ====================

class BaseTool(ABC, Generic[ArgsT]):
    """ZeroAgent 工具抽象基类。

    所有具体工具均应继承该类，
    并声明工具名称、工具描述及参数模型，
    实现统一的工具执行接口。
    """

    # ==================== 工具基本信息 ====================

    # 工具唯一名称
    # 例如 calculator、search、todo
    name: ClassVar[str]

    # 工具功能描述
    # 用于帮助模型判断何时应该使用该工具
    description: ClassVar[str]

    # 工具参数模型类
    # 例如 CalculatorArgs、SearchArgs、TodoArgs
    args_model: type[ArgsT]

    # ==================== 工具描述生成 ====================

    def to_schema(self) -> ChatCompletionToolParam:
        """生成 OpenAI 兼容的工具描述。

        根据 Pydantic 参数模型自动生成 JSON Schema，
        避免重复维护参数定义和参数校验逻辑。

        Returns:
            符合 Chat Completions 接口规范的工具描述。
        """

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,

                # 根据参数模型自动生成 JSON Schema
                "parameters": self.args_model.model_json_schema(),
            },
        }

    # ==================== 工具执行接口 ====================

    @abstractmethod
    def execute(
        self,
        arguments: ArgsT,
        *,
        session_id: str,
    ) -> ToolResult:
        """执行具体工具逻辑。

        所有具体工具必须实现该方法。

        Args:
            arguments: 经过 Pydantic 校验的工具参数对象。
            session_id: 当前会话 ID，由 Runtime 负责传入。

        Returns:
            ToolResult 对象，包含执行状态及结果内容。
        """

        raise NotImplementedError