import unittest
from unittest.mock import Mock,patch
import json

from tools.calculator import CalculatorTool
from tools.registry import ToolRegistry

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

    # ==================== 工具循环测试辅助方法 ====================

    def _tool_agent(self, max_steps: int = 3) -> Agent:
        """创建一个启用计算器工具的测试 Agent。

        只模拟模型，工具注册、参数校验及计算过程
        均使用项目中的真实实现。
        """

        # 创建独立的工具注册管理器
        self.registry = ToolRegistry()

        # 注册真实计算器工具
        self.registry.register(CalculatorTool())

        # 创建支持工具调用的 Agent
        return Agent(
            model=self.model,
            context_builder=self.builder,
            registry=self.registry,
            max_steps=max_steps,
        )

    @staticmethod
    def _calls(
        *items: tuple[str, str],
    ) -> ChatCompletionMessage:
        """构造模拟模型返回的工具调用消息。

        每组参数分别表示工具调用 ID 和数学表达式。

        例如：
            ("c1", "128 * 36")
            ("c2", "4608 / 12")
        """

        return ChatCompletionMessage.model_validate({
            "role": "assistant",
            "tool_calls": [
                {
                    "id": cid,
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": json.dumps({
                            "expression": expr,
                        }),
                    },
                }
                for cid, expr in items
            ],
        })

    # ==================== Agent Loop 专项测试 ====================

    def test_tool_loop(self) -> None:
        """测试连续工具调用及完整消息回传。

        Step 1：计算 128 * 36
        Step 2：计算 4608 / 12
        Step 3：返回最终答案 384
        """

        agent = self._tool_agent()

        # 按顺序模拟三次模型回复
        self.model.chat.side_effect = [
            self._calls(("c1", "128 * 36")),
            self._calls(("c2", "4608 / 12")),
            ChatCompletionMessage(
                role="assistant",
                content="384",
            ),
        ]

        # 执行完整 Agent Loop
        turn = agent.run(
            "先算乘法，再除以 12",
            [],
            session_id="A",
        )

        # 验证最终回答及模型调用次数
        self.assertEqual(
            turn.assistant.content,
            "384",
        )

        self.assertEqual(
            self.model.chat.call_count,
            3,
        )

        # 获取每次模型调用时收到的参数
        requests = self.model.chat.call_args_list

        # 验证模型正确收到了工具 Schema
        self.assertEqual(
            requests[0].kwargs["tools"],
            self.registry.schemas(),
        )

        # 获取第三次模型调用时的完整消息
        messages = requests[2].args[0]

        # 第二次请求中的消息应该完整保留
        self.assertEqual(
            requests[1].args[0],
            messages[:4],
        )

        # 验证消息顺序及角色完整性
        self.assertEqual(
            [m["role"] for m in messages],
            [
                "system",
                "user",
                "assistant",
                "tool",
                "assistant",
                "tool",
            ],
        )

        # 验证每条工具调用与执行结果正确关联
        for i, cid, value in [
            (2, "c1", "4608"),
            (4, "c2", "384"),
        ]:

            # assistant 请求中的工具调用 ID
            self.assertEqual(
                messages[i]["tool_calls"][0]["id"],
                cid,
            )

            # 对应的工具返回消息
            result = messages[i + 1]

            self.assertEqual(
                result["tool_call_id"],
                cid,
            )

            # 验证真实计算器的执行结果
            self.assertEqual(
                json.loads(result["content"]),
                {
                    "ok": True,
                    "content": value,
                },
            )


    def test_batch_with_failure(self) -> None:
        """测试同一批工具调用中部分执行失败的情况。

        某个工具执行失败时，仍应执行其他工具，
        并将全部执行结果反馈给模型。
        """

        agent = self._tool_agent()

        # 第一次模型回复同时请求两个工具调用
        self.model.chat.side_effect = [
            self._calls(
                ("bad", "100 / 0"),
                ("good", "2 + 3"),
            ),
            ChatCompletionMessage(
                role="assistant",
                content="第一项失败，第二项为 5。",
            ),
        ]

        agent.run(
            "分别计算两个算式",
            [],
            session_id="A",
        )

        # 获取最后一次模型请求中的两条工具结果
        results = self.model.chat.call_args.args[0][-2:]

        # 验证工具调用 ID 及返回顺序
        self.assertEqual(
            [m["tool_call_id"] for m in results],
            ["bad", "good"],
        )

        # 解析工具返回的 JSON 数据
        error, success = [
            json.loads(m["content"])
            for m in results
        ]

        # 第一个工具应正确反馈除零错误
        self.assertFalse(error["ok"])

        self.assertIn(
            "除数不能为零",
            error["content"],
        )

        # 第二个工具应正常完成计算
        self.assertEqual(
            success,
            {
                "ok": True,
                "content": "5",
            },
        )


    def test_duplicate_call_id(self) -> None:
        """测试同一次 Run 中跨 Step 的重复调用 ID。

        相同工具调用 ID 不应被重复执行，
        避免产生重复的业务副作用。
        """

        agent = self._tool_agent()

        # 模拟模型每次都返回相同的工具调用 ID
        self.model.chat.return_value = self._calls(
            ("c1", "2 + 3"),
        )

        # 保留真实工具执行行为，同时统计调用次数
        with patch.object(
            self.registry,
            "execute",
            wraps=self.registry.execute,
        ) as execute:

            # 第二次出现相同 ID 时应抛出异常
            with self.assertRaisesRegex(
                ModelError,
                "重复",
            ):
                agent.run(
                    "计算",
                    [],
                    session_id="A",
                )

            # 模型一共调用两次
            self.assertEqual(
                self.model.chat.call_count,
                2,
            )

            # 工具只能执行一次
            execute.assert_called_once()


    def test_last_step_skips_tools(self) -> None:
        """测试模型调用次数达到上限时的工具执行保护。

        最后一步已经没有剩余的模型调用机会，
        因此不能继续执行新的工具请求。
        """

        # 只允许调用一次模型
        agent = self._tool_agent(
            max_steps=1,
        )

        # 模拟最后一步模型仍然要求调用工具
        self.model.chat.return_value = self._calls(
            ("c1", "2 + 3"),
        )

        # 监控工具执行入口
        with patch.object(
            self.registry,
            "execute",
        ) as execute:

            # 达到最大执行步数后应主动终止
            with self.assertRaisesRegex(
                ModelError,
                "上限",
            ):
                agent.run(
                    "计算",
                    [],
                    session_id="A",
                )

            # 最后一批工具不能被执行
            execute.assert_not_called()

if __name__ == "__main__":
    unittest.main()