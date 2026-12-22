from __future__ import annotations

from time import perf_counter

from openai import APIError, APIStatusError, OpenAI, omit
from openai.types.chat import (
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)

from common.config import Settings
from common.exception import ModelError
from common.logger import get_logger


# 获取当前模块的日志器
logger = get_logger(__name__)


class DeepSeekModel:
    """DeepSeek 大模型客户端。

    负责初始化模型客户端、发送消息、
    接收模型响应以及处理模型调用异常。
    """

    def __init__(self, settings: Settings) -> None:
        """初始化 DeepSeek 模型客户端。"""

        # 模型名称
        self.model = settings.deepseek_chat_model

        # 初始化 OpenAI 兼容客户端
        self.client = OpenAI(
            # 获取并校验 API Key
            api_key=settings.require_api_key(),

            # DeepSeek API 基础地址
            base_url=settings.deepseek_base_url,

            # 请求超时时间，单位为秒
            timeout=60.0,

            # 暂时关闭 SDK 自动重试
            # 后续由 Runtime 统一设计重试策略
            max_retries=0,
        )

    def chat(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionToolParam] | None = None,
    ) -> ChatCompletionMessage:
        """调用大模型进行对话。

        Args:
            messages: 本次请求携带的消息列表。
            tools: 可供模型调用的工具描述列表。

        Returns:
            模型返回的助手消息，可能包含文本或工具调用请求。

        Raises:
            ModelError: 模型调用失败或返回结果异常。
        """

        # 校验输入消息
        if not messages:
            raise ModelError("消息列表不能为空")

        # 记录模型调用开始时间
        start = perf_counter()

        try:
            # 调用 Chat Completions API
            response = self.client.chat.completions.create(
                # 指定模型
                model=self.model,

                # 传入当前上下文消息
                messages=messages,

                # 传入工具列表，没有工具时省略该参数
                tools=tools or omit,

                # 暂时关闭流式输出
                stream=False,

                # 暂时关闭 DeepSeek 思考模式
                extra_body={
                    "thinking": {
                        "type": "disabled",
                    }
                },
            )

        except APIStatusError as exc:
            # 处理 HTTP 状态码异常
            # 例如 401、429、500 等
            raise ModelError(
                f"模型接口返回 HTTP {exc.status_code}"
            ) from exc

        except APIError as exc:
            # 处理连接失败、请求超时等 SDK 异常
            raise ModelError(
                "模型请求失败，请检查连接或响应格式"
            ) from exc

        # 校验模型是否返回候选结果
        if not response.choices:
            raise ModelError("模型没有返回候选回复")

        # 获取第一个候选结果
        choice = response.choices[0]

        # 校验模型生成结束的原因
        if choice.finish_reason not in ("stop", "tool_calls"):
            raise ModelError(
                f"模型未正常完成回复：{choice.finish_reason}"
            )

        # 获取模型返回的助手消息
        message = choice.message

        # 校验模型是否返回有效内容
        # 调用工具时，content 可能为空
        if not message.tool_calls and not (message.content or "").strip():
            raise ModelError("模型返回了空回复")

        # 记录模型调用日志
        logger.info(
            "model_completed",
            model=self.model,
            duration_ms=round((perf_counter() - start) * 1000),
            tool_count=len(message.tool_calls or []),
            prompt_tokens=response.usage.prompt_tokens if response.usage else None,
            completion_tokens=response.usage.completion_tokens if response.usage else None,
            total_tokens=response.usage.total_tokens if response.usage else None,
        )

        return message

    def close(self) -> None:
        """关闭模型客户端，释放 HTTP 连接资源。"""

        self.client.close()