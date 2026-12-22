import logging

import structlog

from common.logger import configure_logging, get_logger


def main() -> None:
    # 初始化日志
    configure_logging("DEBUG")

    # 重复初始化，测试是否出现重复日志
    configure_logging("DEBUG")

    # 获取当前模块的日志器
    logger = get_logger(__name__)

    # 测试不同日志级别
    logger.debug("这是一条 DEBUG 日志")
    logger.info("这是一条 INFO 日志")
    logger.warning("这是一条 WARNING 日志")
    logger.error("这是一条 ERROR 日志")

    # 测试结构化日志
    logger.info(
        "tool_execution",
        tool_name="calculator",
        duration_ms=15,
        success=True,
    )

    # 测试占位符参数
    logger.info("调用工具：%s", "calculator")

    # 测试上下文变量绑定
    structlog.contextvars.bind_contextvars(
        session_id="session_001",
        request_id="request_001",
    )

    try:
        logger.info("agent_started")

        logger.info(
            "tool_started",
            tool_name="calculator",
            step=1,
        )

        # 测试异常堆栈
        try:
            result = 1 / 0
        except ZeroDivisionError:
            logger.exception("tool_execution_failed")

    finally:
        # 清理上下文变量，防止影响下一次请求
        structlog.contextvars.clear_contextvars()

    # 验证上下文变量是否清理成功
    logger.info("context_cleared")

    # 测试标准 logging 日志格式
    standard_logger = logging.getLogger("standard_logger")
    standard_logger.warning("这是一条标准 logging 日志")


if __name__ == "__main__":
    main()