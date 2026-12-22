import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from openai.types.chat import ChatCompletionMessage

from core.agent import Agent
from core.context import ContextBuilder, Turn
from core.message import Message
from core.token_counter import TokenCounter

from memory.memory import Memory
from memory.storage import MemoryStore

from session.manager import SessionManager


class TestMemory(unittest.TestCase):
    """测试 Memory 模块。"""

    @classmethod
    def setUpClass(cls):
        """初始化共用的分词器。"""

        cls.counter = TokenCounter()

    def setUp(self):
        """为每个测试创建独立数据库。"""

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        self.path = Path(temp.name) / "test.sqlite3"

        # 初始化 Session 和 Memory
        self.sessions = SessionManager(self.path)
        self.memory = Memory(MemoryStore(self.path))

        # 限制只保留最近一轮历史
        self.builder = ContextBuilder(
            system_prompt="测试助手",
            token_counter=self.counter,
            max_turns=1,
            max_input_tokens=1024,
        )

    def save(self, name, text):
        """向指定会话写入一轮测试对话。"""

        session = self.sessions.load(name, 1)

        turn = Turn(
            user=Message("user", text),
            assistant=Message("assistant", "收到"),
        )

        self.sessions.save_turn(session, turn)

    def test_recall_and_history(self):
        """测试超出上下文窗口后的记忆召回。"""

        # 第一轮声明姓名
        self.save("A", "我叫小明。")

        # 第二轮讨论其他内容
        self.save("A", "今天聊 Python。")

        # 当前只加载最近一轮
        session = self.sessions.load("A", 1)

        query = "我叫什么名字？"

        # 召回已经被移出上下文的姓名信息
        recall = self.memory.recall(
            "A",
            session.version,
            query,
        )

        # 模拟模型回复
        model = Mock()

        model.chat.return_value = ChatCompletionMessage(
            role="assistant",
            content="小明",
        )

        agent = Agent(model, self.builder)

        turn = agent.run(
            query,
            session.history,
            recall=recall,
        )

        # 获取实际发送给模型的消息列表
        params = model.chat.call_args.args[0]

        # 验证记忆被正确注入
        self.assertIn(
            "姓名=小明",
            params[-1]["content"],
        )

        # 验证原始用户问题没有被记忆污染
        self.assertEqual(
            turn.user.content,
            query,
        )

    def test_isolation_and_update(self):
        """测试会话隔离、记忆更新和版本控制。"""

        self.save("A", "我叫小明")
        self.save("B", "我叫小王")

        # 用户更新自己的姓名
        self.save("A", "我现在叫小林")

        # 用户提问不能覆盖之前的姓名声明
        self.save("A", "我叫什么")

        test_cases = [
            ("A", 1, "小明"),
            ("B", 1, "小王"),
            ("A", 3, "小林"),
        ]

        for name, version, expected in test_cases:

            result = self.memory.recall(
                name,
                version,
                "我叫什么？",
            )

            self.assertIsNotNone(result)
            self.assertEqual(result.value, expected)

    def test_recent_and_budget(self):
        """测试记忆去重和 Token 预算限制。"""

        self.save("A", "我的项目叫 ZeroAgent")

        query = Message(
            "user",
            "我的项目叫什么？",
        )

        recall = self.memory.recall(
            "A",
            1,
            query.content,
        )

        self.assertIsNotNone(recall)
        self.assertEqual(recall.value, "ZeroAgent")

        # 原始声明仍然存在于近期历史中
        session = self.sessions.load("A", 1)

        messages = self.builder.build(
            session.history,
            query,
            recall=recall,
        )

        # 此时不应重复注入记忆
        self.assertEqual(messages[-1], query)

        # 只分配系统提示词和当前输入所需的 Token
        budget = self.counter.count_messages([
            Message("system", "测试助手"),
            query,
        ])

        small = ContextBuilder(
            system_prompt="测试助手",
            token_counter=self.counter,
            max_turns=1,
            max_input_tokens=budget,
        )

        messages = small.build(
            [],
            query,
            recall=recall,
        )

        # Token 预算不足时跳过额外记忆
        self.assertEqual(messages[-1], query)


if __name__ == "__main__":
    unittest.main()