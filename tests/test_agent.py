from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import Mock, patch

from openai.types.chat import ChatCompletionMessage

from core.agent import Agent
from core.context import ContextBuilder, Turn
from core.message import Message
from core.model import DeepSeekModel
from core.token_counter import TokenCounter
from common.exception import ModelError
from session.manager import SessionManager
from tools.base import ToolResult
from tools.calculator import CalculatorTool
from tools.registry import ToolRegistry
from tools.search import MAX_RESULT_TOKENS, SearchTool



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

    # ==================== Context 与工具联动测试 ====================

    def test_tool_follow_up_after_reload(self) -> None:
        """测试重新加载会话后的工具追问。

        第一轮：
            用户要求计算 6 × 7，得到 42。

        第二轮：
            重新加载 Session，继续追问再除以 2。

        验证：
            1. 上一轮最终问答能够正确恢复。
            2. 上一轮临时工具消息不会进入新一轮。
            3. 新一轮工具结果能够正确回传。
        """

        agent = self._tool_agent()

        # 模拟两轮对话，共四次模型调用
        self.model.chat.side_effect = [
            self._calls(("c1", "6 * 7")),
            ChatCompletionMessage(
                role="assistant",
                content="42",
            ),
            self._calls(("c2", "42 / 2")),
            ChatCompletionMessage(
                role="assistant",
                content="21",
            ),
        ]

        # 使用临时数据库，避免影响实际会话数据
        with TemporaryDirectory() as tmp:

            path = Path(tmp) / "test.sqlite3"

            store = SessionManager(path)

            # ==================== 第一轮对话 ====================

            session = store.load("A", 1)

            first = agent.run(
                "算 6 × 7",
                session.history,
                session_id="A",
            )

            # 保存已经完成的完整对话
            store.save_turn(session, first)

            # ==================== 第二轮对话 ====================

            # 重新创建 SessionManager，模拟重新加载会话
            history = SessionManager(path).load(
                "A",
                1,
            ).history

            agent.run(
                "再除以 2",
                history,
                session_id="A",
            )

        # 获取全部模型请求记录
        requests = self.model.chat.call_args_list

        # 第二轮第一次请求应只包含上一轮完整问答
        # 不应该包含上一轮临时的工具调用消息
        self.assertEqual(
            requests[2].args[0],
            [
                {
                    "role": "system",
                    "content": self.builder.system_prompt,
                },
                {
                    "role": "user",
                    "content": "算 6 × 7",
                },
                {
                    "role": "assistant",
                    "content": "42",
                },
                {
                    "role": "user",
                    "content": "再除以 2",
                },
            ],
        )

        # 验证第二轮工具调用结果
        result = requests[3].args[0][-1]

        self.assertEqual(
            result["tool_call_id"],
            "c2",
        )

        self.assertEqual(
            json.loads(result["content"])["content"],
            "21",
        )

    def test_tool_token_boundaries(self) -> None:
        """测试 Agent Loop 中的 Token 预算边界。

        验证：
            1. 工具 Schema 正确占用输入预算。
            2. 工具调用结果正确占用输入预算。
            3. 预算不足时停止后续模型请求。
            4. 工具消息增加后优先裁剪历史对话。
            5. 当前工具调用与执行结果保持完整。
        """

        agent = self._tool_agent()

        query = "算 2 + 3"

        # 模拟一次工具调用请求
        reply = self._calls(("c1", "2 + 3"))

        # 构造一轮可以被裁剪的历史对话
        old = Turn(
            Message("user", "旧问题"),
            Message("assistant", "旧回答"),
        )

        # ==================== 计算基础预算 ====================

        # 系统消息和当前用户输入的 Token 开销
        base = self.builder.token_counter.count_messages([
            Message(
                "system",
                self.builder.system_prompt,
            ),
            Message(
                "user",
                query,
            ),
        ])

        # 加入工具 Schema 的 Token 开销
        base += agent._json_tokens(
            self.registry.schemas()
        )

        # ==================== 计算工具消息预算 ====================

        # 构造与真实执行流程一致的工具返回结果
        tool_result = ToolResult(
            True,
            "5",
        )

        # 计算完整 assistant + tool 消息组合的开销
        batch = agent._json_tokens([
            Message.from_sdk(reply).to_param(),
            Message(
                "tool",
                tool_result.to_content(),
                tool_call_id="c1",
            ).to_param(),
        ])

        # ==================== 测试预算不足 ====================

        test_cases = [
            # 首次模型请求就差一个 Token
            (base - 1, 0),

            # 工具执行完毕后，回传结果时差一个 Token
            (base + batch - 1, 1),
        ]

        for budget, calls in test_cases:

            with self.subTest(budget=budget):

                # 清除上一个子测试的调用记录
                self.model.chat.reset_mock()

                self.model.chat.return_value = reply

                # 创建具有指定 Token 预算的上下文构建器
                builder = replace(
                    self.builder,
                    max_input_tokens=budget,
                )

                limited = Agent(
                    self.model,
                    builder,
                    registry=self.registry,
                )

                # 超出预算时应主动停止执行
                with self.assertRaisesRegex(
                    ValueError,
                    "Token",
                ):
                    limited.run(
                        query,
                        [old],
                        session_id="A",
                    )

                # 验证没有产生额外的模型请求
                self.assertEqual(
                    self.model.chat.call_count,
                    calls,
                )

        # ==================== 测试预算刚好足够 ====================

        self.model.chat.reset_mock()

        self.model.chat.side_effect = [
            reply,
            ChatCompletionMessage(
                role="assistant",
                content="5",
            ),
        ]

        # 预算刚好能够容纳当前输入和工具消息
        builder = replace(
            self.builder,
            max_input_tokens=base + batch,
        )

        Agent(
            self.model,
            builder,
            registry=self.registry,
        ).run(
            query,
            [old],
            session_id="A",
        )

        # 获取工具执行前后的两次模型请求
        first, second = self.model.chat.call_args_list

        # 第一次请求预算充足，应保留旧历史
        self.assertEqual(
            first.args[0][1:3],
            [
                old.user.to_param(),
                old.assistant.to_param(),
            ],
        )

        # 第二次请求需要为工具消息腾出空间
        messages = second.args[0]

        # 旧历史应该被完整裁剪
        self.assertEqual(
            [m["role"] for m in messages],
            [
                "system",
                "user",
                "assistant",
                "tool",
            ],
        )

        # 当前用户问题仍然保留
        self.assertEqual(
            messages[1]["content"],
            query,
        )

        # 工具调用与工具结果必须正确配对
        self.assertEqual(
            messages[2]["tool_calls"][0]["id"],
            "c1",
        )

        self.assertEqual(
            messages[3]["tool_call_id"],
            "c1",
        )

    @patch("tools.search.httpx.post")
    def test_search_in_loop(self, post: Mock) -> None:
        """测试 Search 工具与 Agent Loop 的联动。

        使用模拟 HTTP 响应，实际执行：
            1. 工具参数校验。
            2. 搜索请求构造。
            3. 搜索结果解析。
            4. 超长内容降级。
            5. Token 预算控制。
            6. 工具结果回传模型。
        """

        agent = self._tool_agent()

        # 注册真实的 SearchTool
        # HTTP 请求已经被 Mock，不需要真实 API Key
        self.registry.register(
            SearchTool(
                "offline",
                self.builder.token_counter,
            )
        )

        url = "https://example.org/guide"

        # ==================== 模拟 Tavily 响应 ====================

        post.return_value.status_code = 200

        # 构造一条超过搜索工具 Token 上限的结果
        post.return_value.content = json.dumps({
            "results": [
                {
                    "title": "测试指南",
                    "url": url,
                    "content": "超长片段" * 2000,
                }
            ],
        }).encode()

        # ==================== 模拟模型决策 ====================

        self.model.chat.side_effect = [
            ChatCompletionMessage.model_validate({
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "s1",
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": '{"query":"指南"}',
                        },
                    }
                ],
            }),
            ChatCompletionMessage(
                role="assistant",
                content="找到指南。",
            ),
        ]

        # 执行 Agent Loop
        agent.run(
            "搜索指南",
            [],
            session_id="A",
        )

        # ==================== 验证搜索请求 ====================

        # 搜索接口只能调用一次
        post.assert_called_once()

        # 验证模型生成的查询参数正确传递
        self.assertEqual(
            post.call_args.kwargs["json"]["query"],
            "指南",
        )

        # ==================== 验证工具返回结果 ====================

        # 获取模型最后一次请求中的工具消息
        result = self.model.chat.call_args.args[0][-1]

        self.assertEqual(
            result["tool_call_id"],
            "s1",
        )

        data = json.loads(result["content"])

        # 搜索执行成功
        self.assertTrue(data["ok"])

        # 超长内容降级后仍应保留来源链接和标题
        self.assertIn(
            url,
            data["content"],
        )

        self.assertIn(
            "测试指南",
            data["content"],
        )

        # 超出预算的正文片段应被移除
        self.assertNotIn(
            "超长片段",
            data["content"],
        )

        # 最终返回给模型的内容不能超过工具限制
        self.assertLessEqual(
            self.builder.token_counter.count_text(
                result["content"]
            ),
            MAX_RESULT_TOKENS,
        )

if __name__ == "__main__":
    unittest.main()