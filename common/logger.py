from __future__ import annotations

import logging
import sys

import structlog


def configure_logging(level: str = "INFO") -> None:
    """配置彩色控制台日志，程序启动时调用。"""

    log_level = _log_level(level)

    # 配置 Python 标准 logging
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # 只复用本项目的 Handler，避免重复初始化
    # 同时保留其他模块已注册的 Handler
    console_handler = logging.getHandlerByName("zeroagent.console")

    if console_handler is None:
        # 日志输出到 stderr，stdout 留给 Agent 的正常回答
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.set_name("zeroagent.console")

    console_handler.setLevel(log_level)

    # 配置 structlog
    # 标准 logging 和 structlog 共用的日志处理器
    shared_processors = [
        # 合并 request_id、conversation_id 等上下文变量
        structlog.contextvars.merge_contextvars,

        # 添加 Logger 名称
        structlog.stdlib.add_logger_name,

        # 添加日志级别
        structlog.stdlib.add_log_level,

        # 添加时间
        structlog.processors.TimeStamper(
            fmt="%Y-%m-%d %H:%M:%S",
            utc=False,
        ),
    ]

    # 配置日志格式化器
    formatter = structlog.stdlib.ProcessorFormatter(
        # 为标准 logging 产生的日志补齐相同的字段
        foreign_pre_chain=shared_processors,

        processors=[
            # 移除 ProcessorFormatter 内部使用的字段
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,

            # 彩色控制台渲染
            structlog.dev.ConsoleRenderer(
                # 仅在终端环境下启用彩色输出
                colors=sys.stderr.isatty(),

                # 统一渲染异常堆栈，避免重复打印
                exception_formatter=structlog.dev.plain_traceback,
            ),
        ],
    )

    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # 配置 structlog 日志处理流程
    structlog.configure(
        processors=[
            # 提前过滤低于当前日志级别的事件
            # 避免不必要的日志格式化和渲染开销
            structlog.stdlib.filter_by_level,

            # 使用公共日志处理器
            *shared_processors,

            # 允许添加占位符参数
            structlog.stdlib.PositionalArgumentsFormatter(),

            # 渲染 stack_info=True
            structlog.processors.StackInfoRenderer(),

            # 将结构化日志交给标准 logging 的 Formatter 统一渲染
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],

        # 使用兼容标准 logging 的 BoundLogger
        wrapper_class=structlog.stdlib.BoundLogger,

        # 使用标准 logging 的 Logger 工厂
        logger_factory=structlog.stdlib.LoggerFactory(),

        # 首次使用后缓存 Logger，提高性能
        cache_logger_on_first_use=True,
    )

    # 控制第三方库日志数量
    logging.getLogger("sqlalchemy.engine").setLevel(
        logging.INFO
        if log_level == logging.DEBUG
        else logging.WARNING
    )

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """获取 structlog 日志器。"""

    return structlog.stdlib.get_logger(name)


def _log_level(level: str) -> int:
    """将字符串日志级别转换为 logging 常量。"""

    # 获取 Python 标准 logging 支持的日志级别映射
    levels = logging.getLevelNamesMapping()

    # 去除首尾空格，并统一转换为大写
    name = level.strip().upper()

    # 防止日志级别配置错误
    if name not in levels:
        raise ValueError(
            f"无效的日志级别 {level!r}，"
            f"可选值为 {', '.join(levels)}"
        )

    return levels[name]