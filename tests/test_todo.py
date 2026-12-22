import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from core.message import ToolCall
from tools.registry import ToolRegistry
from tools.todo import TodoTool
from tools.todo_store import TodoStore


class TestTodo(unittest.TestCase):
    """测试 Todo 工具及其持久化逻辑。"""

    def setUp(self):
        """为每个测试用例创建独立的临时数据库。"""

        # 使用临时目录，避免影响真实待办及会话数据
        temp = TemporaryDirectory()

        # 测试完成后自动清理临时目录
        self.addCleanup(temp.cleanup)

        self.path = (
            Path(temp.name)
            / "sessions.sqlite3"
        )

        # 初始化工具注册管理器
        self.registry = ToolRegistry(
            db_path=self.path,
        )

        # 注册 Todo 工具
        self.registry.register(
            TodoTool(
                TodoStore(self.path)
            )
        )

    def call(
        self,
        sid,
        action,
        **params,
    ):
        """模拟模型生成的工具调用请求。"""

        call = ToolCall(
            id=uuid4().hex,
            name="todo",
            arguments=json.dumps(
                {
                    "action": action,
                    **params,
                }
            ),
        )

        return self.registry.execute(
            call,
            session_id=sid,
        )

    # ==================== 测试完整生命周期 ====================

    def test_lifecycle(self):
        """测试新增、查询、修改、完成及删除待办。"""

        # 添加待办
        result = self.call(
            "A",
            "add",
            title="写周报",
        )

        self.assertTrue(result.ok)

        # 重新创建存储对象，验证数据库持久化
        store = TodoStore(self.path)

        item_id = store.list_items(
            "A",
            0,
        )[0][0]

        # 修改待办
        result = self.call(
            "A",
            "update",
            id=item_id,
            title="提交周报",
        )

        self.assertTrue(result.ok)

        # 验证修改结果
        self.assertIn(
            "提交周报",
            self.call("A", "list").content,
        )

        # 完成待办
        result = self.call(
            "A",
            "complete",
            id=item_id,
        )

        self.assertTrue(result.ok)

        # 查询完成状态
        self.assertIn(
            "已完成",
            self.call("A", "list").content,
        )

        # 删除待办
        result = self.call(
            "A",
            "delete",
            id=item_id,
        )

        self.assertTrue(result.ok)

        # 验证待办已删除
        self.assertEqual(
            store.list_items("A", 0),
            [],
        )

    # ==================== 测试 Session 隔离 ====================

    def test_isolation(self):
        """测试不同会话中的待办数据相互隔离。"""

        # Session A 创建一条待办
        self.call(
            "A",
            "add",
            title="写周报",
        )

        # 获取 Session A 的待办 ID
        item_id = TodoStore(
            self.path
        ).list_items("A", 0)[0][0]

        # Session B 无法查询 Session A 的待办
        self.assertNotIn(
            "写周报",
            self.call("B", "list").content,
        )

        # Session B 即使知道 ID，也无法操作 Session A 的数据
        for action in (
            "complete",
            "delete",
            "update",
        ):

            params = (
                {"title": "改名"}
                if action == "update"
                else {}
            )

            result = self.call(
                "B",
                action,
                id=item_id,
                **params,
            )

            self.assertFalse(result.ok)

        # 验证 Session A 中的待办仍然存在且未完成
        self.assertIn(
            "待完成",
            self.call("A", "list").content,
        )

    # ==================== 测试重复添加及参数校验 ====================

    def test_duplicate_and_invalid_input(self):
        """测试重复添加、非法参数及会话 ID 注入。"""

        # 重复添加同名待办
        for _ in range(2):

            result = self.call(
                "A",
                "add",
                title="带伞",
            )

            self.assertTrue(result.ok)

        # 验证只存在一条同名待办
        self.assertEqual(
            self.call(
                "A",
                "list",
            ).content.count("带伞"),
            1,
        )

        # 删除操作缺少待办 ID
        self.assertFalse(
            self.call(
                "A",
                "delete",
            ).ok
        )

        # 标题不能为空白字符串
        self.assertFalse(
            self.call(
                "A",
                "add",
                title="  ",
            ).ok
        )

        # 模型不能通过参数注入其他 session_id
        self.assertFalse(
            self.call(
                "A",
                "list",
                session_id="B",
            ).ok
        )


if __name__ == "__main__":
    unittest.main()