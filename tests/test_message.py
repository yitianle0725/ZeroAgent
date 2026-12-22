import unittest

from openai.types.chat import ChatCompletionMessage

from core.message import Message, ToolCall


class TestMessage(unittest.TestCase):
    """测试 ZeroAgent 消息模块。"""

    def test_system_message(self):
        """测试系统消息。"""

        message = Message(
            role="system",
            content="你是 ZeroAgent。",
        )

        self.assertEqual(
            message.to_param(),
            {
                "role": "system",
                "content": "你是 ZeroAgent。",
            },
        )

    def test_user_message(self):
        """测试用户消息。"""

        message = Message(
            role="user",
            content="你好",
        )

        self.assertEqual(message.role, "user")
        self.assertEqual(message.content, "你好")

    def test_assistant_message(self):
        """测试模型直接回复。"""

        reply = ChatCompletionMessage(
            role="assistant",
            content="你好，我是 ZeroAgent。",
        )

        message = Message.from_sdk(reply)

        self.assertEqual(message.role, "assistant")
        self.assertEqual(message.content, "你好，我是 ZeroAgent。")
        self.assertEqual(message.tool_calls, ())

    def test_tool_call(self):
        """测试工具调用结构转换。"""

        call = ToolCall(
            id="call_001",
            name="calculator",
            arguments='{"expression":"128 * 36"}',
        )

        message = Message(
            role="assistant",
            tool_calls=(call,),
        )

        params = message.to_param()

        self.assertEqual(
            params["tool_calls"][0]["id"],
            "call_001",
        )

        self.assertEqual(
            params["tool_calls"][0]["function"]["name"],
            "calculator",
        )

    def test_tool_result(self):
        """测试工具执行结果。"""

        message = Message(
            role="tool",
            content="4608",
            tool_call_id="call_001",
        )

        self.assertEqual(
            message.to_param(),
            {
                "role": "tool",
                "content": "4608",
                "tool_call_id": "call_001",
            },
        )

    def test_missing_tool_call_id(self):
        """测试工具消息缺少调用 ID。"""

        with self.assertRaises(ValueError):
            Message(
                role="tool",
                content="4608",
            )

    def test_empty_message(self):
        """测试空消息。"""

        with self.assertRaises(ValueError):
            Message(
                role="user",
                content="",
            )

    def test_sdk_tool_call_conversion(self):
        """模拟 SDK 返回工具调用请求，并测试双向转换。"""

        # 模拟模型返回的数据
        data = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_001",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression":"128 * 36"}',
                    },
                }
            ],
        }

        # 将模拟数据转换为 SDK 返回对象
        reply = ChatCompletionMessage.model_validate(data)

        # SDK 对象转换为内部消息
        message = Message.from_sdk(reply)

        self.assertEqual(len(message.tool_calls), 1)
        self.assertEqual(message.tool_calls[0].name, "calculator")

        # 内部消息重新转换为 API 参数
        # 验证转换前后的关键信息一致
        self.assertEqual(message.to_param(), data)


if __name__ == "__main__":
    unittest.main()