from __future__ import annotations


class ZeroAgentError(Exception):
    """ZeroAgent 项目自定义异常基类。

    所有 ZeroAgent 内部定义的业务异常都应继承该类，
    方便在程序入口统一捕获和处理。
    """


class ConfigError(ZeroAgentError):
    """配置异常。

    当环境变量缺失、配置格式错误或配置值不合法时抛出。
    """


class ModelError(ZeroAgentError):
    """模型调用异常。

    当模型请求失败、响应格式异常、
    模型返回空结果时抛出。
    """


class SessionError(ZeroAgentError):
    """会话管理异常。

    当会话标识不合法、会话状态冲突、
    历史记录操作失败时抛出。
    """