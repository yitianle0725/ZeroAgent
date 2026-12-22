import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from common.exception import SessionError

from core.context import Turn
from core.message import Message

from session.manager import SessionManager


class TestSession(unittest.TestCase):
    """测试 Session 会话管理模块。"""

    def setUp(self) -> None:
        """为每个测试创建独立的临时数据库。"""

        # 创建临时目录
        temp = TemporaryDirectory()

        # 测试结束后自动清理
        self.addCleanup(temp.cleanup)

        # 临时数据库路径
        self.path = Path(temp.name) / "test.sqlite3"

        # 初始化会话管理器
        self.manager = SessionManager(self.path)

        # 构建测试对话
        self.turn = Turn(
            user=Message("user", "我叫小明"),
            assistant=Message("assistant", "你好，小明"),
        )

    def test_isolation_and_restart(self):
        """测试会话隔离以及重启恢复。"""

        # 创建并保存会话 A
        session_a = self.manager.load("A", 6)

        self.manager.save_turn(
            session_a,
            self.turn,
        )

        # 重新创建管理器，模拟程序重启
        reopened = SessionManager(self.path)

        # 会话 B 应保持为空
        self.assertEqual(
            reopened.load("B", 6).history,
            (),
        )

        # 会话 A 应恢复之前的历史
        self.assertEqual(
            reopened.load("A", 6).history,
            (self.turn,),
        )

    def test_zero_history(self):
        """测试关闭历史输入时仍能正确保存对话。"""

        # 保存第一轮
        self.manager.save_turn(
            self.manager.load("A", 0),
            self.turn,
        )

        # 加载会话，但不携带历史
        snapshot = self.manager.load("A", 0)

        # 返回的历史为空
        self.assertEqual(snapshot.history, ())

        # 版本号仍然正确
        self.assertEqual(snapshot.version, 1)

        # 保存第二轮
        self.manager.save_turn(
            snapshot,
            self.turn,
        )

        # 数据库中应存在两轮完整历史
        self.assertEqual(
            len(self.manager.load("A", 6).history),
            2,
        )

    def test_stale_write(self):
        """测试两个窗口同时写入同一个会话。"""

        # 模拟窗口 A
        session_a = self.manager.load("A", 6)

        # 模拟窗口 B
        other = SessionManager(self.path)
        stale = other.load("A", 6)

        # 窗口 A 先提交对话
        self.manager.save_turn(
            session_a,
            self.turn,
        )

        # 窗口 B 使用旧版本提交，应触发冲突
        with self.assertRaises(SessionError):
            other.save_turn(
                stale,
                self.turn,
            )

        # 确认数据库仍然只有一轮记录
        self.assertEqual(
            other.load("A", 6).version,
            1,
        )


if __name__ == "__main__":
    unittest.main()