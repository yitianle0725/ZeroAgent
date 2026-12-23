# 配置管理
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

from common.exception import ConfigError


# ==================== 项目路径配置 ====================

# 获取项目根目录 ZeroAgent
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 指定 .env 配置文件路径
ENV_FILE = PROJECT_ROOT / ".env"


# ==================== 配置对象 ====================

@dataclass(frozen=True)
class Settings:
    """ZeroAgent 全局配置对象。

    使用 frozen=True 创建只读配置对象，
    防止程序运行过程中意外修改配置。
    """

    # 日志级别
    logging_level: str

    # DeepSeek API 基础地址
    deepseek_base_url: str

    # DeepSeek 对话模型名称
    deepseek_chat_model: str

    # DeepSeek API Key
    # repr=False 避免直接打印配置对象时泄露密钥
    deepseek_api_key: str = field(repr=False)

    # ==================== 上下文配置 ====================

    # 最大保留历史对话轮数
    context_max_turns: int = 6

    # 单次模型调用的最大输入 Token 预算
    context_max_input_tokens: int = 8192

    # ==================== Agent Runtime 配置 ====================

    # 单次用户请求允许的最大模型调用次数
    # 防止模型持续调用工具而无法正常结束
    agent_max_steps: int = 8


    # ==================== Tavily 搜索配置 ====================

    # Tavily Search API Key
    # 搜索工具属于可选功能，允许不配置
    # repr=False 避免打印配置对象时泄露密钥
    tavily_api_key: str = field(
        default="",
        repr=False,
    )



    def require_api_key(self) -> str:
        """获取并校验 DeepSeek API Key。

        在实际初始化模型客户端时调用，
        允许没有 API Key 的情况下进行离线开发和测试。
        """

        if not self.deepseek_api_key:
            raise ConfigError(
                "缺少 DEEPSEEK_API_KEY，请在 .env 文件中配置。"
            )

        return self.deepseek_api_key


def _get_int(
    values: dict[str, str | None],
    key: str,
    default: int,
    minimum: int = 0,
) -> int:
    """读取并校验整数类型配置。

    Args:
        values: 合并后的环境变量配置。
        key: 配置项名称。
        default: 默认值。
        minimum: 允许的最小值。

    Returns:
        校验后的整数配置。

    Raises:
        ConfigError: 配置值无法转换为整数或超出范围。
    """

    # 获取原始配置值
    raw_value = values.get(key)

    # 未配置时使用默认值
    if raw_value is None:
        return default

    # 将字符串转换为整数
    try:
        value = int(raw_value.strip())

    except ValueError as exc:
        raise ConfigError(
            f"{key} 必须是有效的整数"
        ) from exc

    # 校验配置值的最小范围
    if value < minimum:
        raise ConfigError(
            f"{key} 不能小于 {minimum}"
        )

    return value


# ==================== 配置加载 ====================

def load_settings() -> Settings:
    """加载并校验项目配置。

    配置优先级：
        系统环境变量 > .env 文件 > 默认值
    """

    # 读取 .env 文件
    try:
        env_values = dotenv_values(
            ENV_FILE,
            encoding="utf-8-sig",
            interpolate=False,
        )

    except (OSError, UnicodeError) as exc:
        raise ConfigError(
            "读取 .env 配置文件失败，请检查文件权限及编码格式。"
        ) from exc

    # 合并配置文件与系统环境变量
    # 系统环境变量优先级高于 .env 文件
    values = {
        **env_values,
        **os.environ,
    }

    # ==================== 日志配置 ====================

    # 获取日志级别，默认使用 INFO
    logging_level = (
        values.get("LOGGING_LEVEL") or "INFO"
    ).strip().upper()

    # 校验日志级别是否合法
    if logging_level not in logging.getLevelNamesMapping():
        raise ConfigError(
            f"无效的 LOGGING_LEVEL 配置：{logging_level}"
        )

    # ==================== 模型配置 ====================

    # 获取 DeepSeek API Key
    deepseek_api_key = (
        values.get("DEEPSEEK_API_KEY") or ""
    ).strip()

    # 获取 DeepSeek API 基础地址
    # 去除首尾空格以及末尾多余的斜杠
    deepseek_base_url = (
        values.get("DEEPSEEK_BASE_URL") or ""
    ).strip().rstrip("/")

    # 校验 API 基础地址
    if not deepseek_base_url:
        raise ConfigError("缺少 DEEPSEEK_BASE_URL 配置。")

    try:
        url = urlsplit(deepseek_base_url)

        # 访问 port 属性时会校验端口是否合法
        _ = url.port

    except ValueError as exc:
        raise ConfigError(
            "DEEPSEEK_BASE_URL 地址格式错误。"
        ) from exc

    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or any(char.isspace() for char in deepseek_base_url)
    ):
        raise ConfigError(
            "DEEPSEEK_BASE_URL 必须是有效的 HTTPS 基础地址。"
        )

    # 获取 DeepSeek 对话模型名称
    deepseek_chat_model = (
        values.get("DEEPSEEK_CHAT_MODEL") or ""
    ).strip()

    # 校验模型名称
    if not deepseek_chat_model:
        raise ConfigError("缺少 DEEPSEEK_CHAT_MODEL 配置。")

    # ==================== 上下文配置 ====================

    # 最大历史对话轮数
    # 允许为 0，表示关闭历史消息
    context_max_turns = _get_int(
        values=values,
        key="CONTEXT_MAX_TURNS",
        default=6,
        minimum=0,
    )

    # 最大输入 Token 预算
    context_max_input_tokens = _get_int(
        values=values,
        key="CONTEXT_MAX_INPUT_TOKENS",
        default=8192,
        minimum=1,
    )

    # ==================== Agent Runtime 配置 ====================

    # 最大模型调用次数
    # 至少允许一次模型调用
    agent_max_steps = _get_int(
        values=values,
        key="AGENT_MAX_STEPS",
        default=8,
        minimum=1,
    )


    # ==================== Tavily 搜索配置 ====================

    # 获取 Tavily API Key
    # 未配置时返回空字符串，不影响其他模块的正常运行
    tavily_api_key = (
        values.get("TAVILY_API_KEY") or ""
    ).strip()


    # ==================== 返回配置对象 ====================

    return Settings(
        logging_level=logging_level,

        # 模型配置
        deepseek_api_key=deepseek_api_key,
        deepseek_base_url=deepseek_base_url,
        deepseek_chat_model=deepseek_chat_model,

        # 上下文配置
        context_max_turns=context_max_turns,
        context_max_input_tokens=context_max_input_tokens,

        # Agent Runtime 配置
        agent_max_steps=agent_max_steps,

        # Tavily 搜索配置
        tavily_api_key=tavily_api_key,
    )