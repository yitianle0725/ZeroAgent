import unittest
from unittest.mock import Mock

from openai.types.chat import ChatCompletionMessage

from common.exception import ModelError

from core.agent import Agent
from core.context import ContextBuilder
from core.model import DeepSeekModel
from core.token_counter import TokenCounter


class TestAgent(unittest.TestCase):
    """测试 Agent 核心运行逻辑。"""

    @classmethod
    def setUpClass(cls) -> None:
        """初始化测试共用的上下文构建器。"""

        cls.builder = ContextBuilder(
            system_prompt="你是 ZeroAgent。",
            token_counter=TokenCounter(),
            max_turns=1,
            max_input_tokens=8192,
        )

    def setUp(self) -> None:
        """为每个测试创建独立的模拟模型。"""

        # 模拟 DeepSeekModel
        self.model = Mock(spec=DeepSeekModel)

        # 创建 Agent
        self.agent = Agent(
            model=self.model,
            context_builder=self.builder,
        )

        # 设置模拟模型的默认回复
        self.model.chat.return_value = ChatCompletionMessage(
            role="assistant",
            content="你好，小明。",
        )

    def test_follow_up(self):
        """测试多轮对话和历史消息传递。"""

        # 初始化空历史
        history = []

        # 第一轮对话
        first = self.agent.run(
            user_input="我叫小明。",
            history=history,
        )

        # Agent 自身不会修改外部历史
        self.assertEqual(history, [])

        # 由调用方保存完整对话
        history.append(first)

        # 第二轮对话
        self.agent.run(
            user_input="我叫什么？",
            history=history,
        )

        # 验证第二次模型调用时实际收到的消息列表
        self.model.chat.assert_called_with([
            {
                "role": "system",
                "content": "你是 ZeroAgent。",
            },
            {
                "role": "user",
                "content": "我叫小明。",
            },
            {
                "role": "assistant",
                "content": "你好，小明。",
            },
            {
                "role": "user",
                "content": "我叫什么？",
            },
        ])

    def test_model_failure(self):
        """测试模型调用失败时的历史记录完整性。"""

        # 创建一轮成功对话
        first = self.agent.run(
            user_input="我叫小明。",
            history=[],
        )

        history = [first]

        # 模拟模型请求超时
        self.model.chat.side_effect = ModelError(
            "模拟模型请求超时"
        )

        # 验证异常正常向上传递
        with self.assertRaises(ModelError):
            self.agent.run(
                user_input="继续",
                history=history,
            )

        # 验证失败的对话没有写入历史
        self.assertEqual(history, [first])

    def test_blank_input(self):
        """测试用户输入为空白内容的情况。"""

        with self.assertRaises(ValueError):
            self.agent.run(
                user_input="   ",
                history=[],
            )

        # 非法输入应在模型调用前被拦截
        self.model.chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()