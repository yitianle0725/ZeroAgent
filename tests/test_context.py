import unittest
from core.token_counter import TokenCounter
from core.context import ContextBuilder, Turn
from core.message import Message


class TestContext(unittest.TestCase):
    """测试 ZeroAgent 上下文构建模块。"""

    def setUp(self) -> None:
        """初始化测试数据。"""

        # 第一轮历史对话
        self.first = Turn(
            user=Message("user", "A"),
            assistant=Message("assistant", "B"),
        )

        # 第二轮历史对话
        self.last = Turn(
            user=Message("user", "C"),
            assistant=Message("assistant", "D"),
        )

        # 完整历史记录
        self.history = [
            self.first,
            self.last,
        ]

        # 当前用户输入
        self.current = Message("user", "E")

    def test_first_call(self):
        """测试首次对话，没有任何历史记录。"""

        builder = self.create_builder()

        messages = builder.build(
            history=[],
            current=self.current,
        )

        self.assertEqual(
            messages,
            [
                Message("system", "S"),
                self.current,
            ],
        )

    def test_recent_turn(self):
        """测试最大历史轮数限制。"""

        builder = self.create_builder(
            max_turns=1,
        )

        messages = builder.build(
            history=self.history,
            current=self.current,
        )

        # 只保留最近一轮完整对话
        self.assertEqual(
            [message.content for message in messages],
            ["S", "C", "D", "E"],
        )

        # 验证原始历史记录没有被修改
        self.assertEqual(
            self.history,
            [self.first, self.last],
        )

    def test_token_budget(self):
        """测试不同 Token 预算下的上下文裁剪。"""

        # 计算系统消息和当前输入的基础开销
        base_tokens = self.token_counter.count_messages([
            Message("system", "S"),
            self.current,
        ])

        # 计算最近一轮历史的 Token 开销
        last_tokens = self.token_counter.count_messages([
            self.last.user,
            self.last.assistant,
        ])

        # 计算第一轮历史的 Token 开销
        first_tokens = self.token_counter.count_messages([
            self.first.user,
            self.first.assistant,
        ])

        # 可以容纳所有消息的预算
        full_budget = (
            base_tokens
            + last_tokens
            + first_tokens
        )

        # 最多容纳最近一轮的预算
        recent_budget = base_tokens + last_tokens

        test_cases = [
            (full_budget, "SABCDE"),
            (full_budget - 1, "SCDE"),
            (recent_budget, "SCDE"),
            (recent_budget - 1, "SE"),
        ]

        for budget, expected in test_cases:

            with self.subTest(budget=budget):

                builder = self.create_builder(
                    max_input_tokens=budget,
                )

                messages = builder.build(
                    history=self.history,
                    current=self.current,
                )

                # 验证裁剪后的消息内容
                self.assertEqual(
                    [message.content for message in messages],
                    list(expected),
                )

                # 验证最终消息没有超过 Token 预算
                self.assertLessEqual(
                    self.token_counter.count_messages(messages),
                    budget,
                )

    def test_no_history(self):
        """测试最大历史轮数为 0。"""

        builder = self.create_builder(
            max_turns=0,
        )

        messages = builder.build(
            history=self.history,
            current=self.current,
        )

        # 只保留系统提示词和当前输入
        self.assertEqual(
            [message.role for message in messages],
            ["system", "user"],
        )

    def test_input_too_long(self):
        """测试当前输入超过最大 Token 预算。"""

        builder = self.create_builder(
            max_input_tokens=1,
        )

        with self.assertRaises(ValueError):
            builder.build(
                history=[],
                current=self.current,
            )

    @classmethod
    def setUpClass(cls) -> None:
        """整个测试类只加载一次分词器。"""

        cls.token_counter = TokenCounter()

    def create_builder(
        self,
        max_turns: int = 6,
        max_input_tokens: int = 8192,
    ) -> ContextBuilder:
        """创建测试用上下文构建器。"""

        return ContextBuilder(
            system_prompt="S",
            token_counter=self.token_counter,
            max_turns=max_turns,
            max_input_tokens=max_input_tokens,
        )


if __name__ == "__main__":
    unittest.main()