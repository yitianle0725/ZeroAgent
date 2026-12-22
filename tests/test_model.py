from common.config import load_settings
from common.exception import ZeroAgentError
from common.logger import configure_logging, get_logger

from core.model import DeepSeekModel


def main() -> None:
    """测试 DeepSeek 模型调用。"""

    # ==================== 初始化配置 ====================

    settings = load_settings()

    # 初始化日志
    configure_logging(settings.logging_level)

    logger = get_logger(__name__)

    # 初始化模型客户端
    model = DeepSeekModel(settings)

    try:
        # ==================== 构建消息 ====================

        messages = [
            {
                "role": "system",
                "content": "你是一个名叫 ZeroAgent 的智能助手。",
            },
            {
                "role": "user",
                "content": "你好，请用一句话介绍一下自己。",
            },
        ]

        logger.info("model_test_started")

        # ==================== 调用模型 ====================

        message = model.chat(messages)

        # ==================== 查看响应 ====================

        # 打印完整的助手消息结构
        print("\n========== 完整消息结构 ==========")

        print(
            message.model_dump_json(indent=4)
        )

        # 打印消息角色
        print("\n========== 消息角色 ==========")

        print(message.role)

        # 打印模型回答
        print("\n========== 模型回答 ==========")

        print(message.content)

        # 打印工具调用信息
        print("\n========== 工具调用 ==========")

        print(message.tool_calls)

    finally:
        # 释放客户端资源
        model.close()


if __name__ == "__main__":
    try:
        main()

    except ZeroAgentError as exc:
        print(f"测试失败：{exc}")
        raise SystemExit(1)