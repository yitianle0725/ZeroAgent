from __future__ import annotations

import re
import sqlite3

from contextlib import closing
from pathlib import Path


# ==================== 记忆数据存储 ====================

class MemoryStore:
    """ZeroAgent 记忆数据访问模块。

    当前复用 SessionManager 创建的 turns 表，
    从已经成功保存的历史对话中查询相关事实。
    """

    def __init__(self, db_path: Path) -> None:
        """初始化记忆存储。

        Args:
            db_path: SQLite 数据库路径。
        """

        self.db_path = db_path

    def find_latest(
        self,
        session_id: str,
        version: int,
        pattern: re.Pattern[str],
    ) -> tuple[int, str] | None:
        """查找当前会话中最近一次匹配的用户声明。

        Args:
            session_id: 当前会话的唯一标识。
            version: 当前会话快照的版本号。
            pattern: 用于提取记忆内容的正则表达式。

        Returns:
            匹配成功时返回 (对话轮次, 记忆内容)。
            没有找到相关记忆时返回 None。
        """

        # 创建数据库连接
        with closing(sqlite3.connect(self.db_path)) as db:

            # 按时间倒序读取当前会话的用户输入
            # 使用版本号限制查询范围，保证与 Session 快照一致
            rows = db.execute(
                """
                SELECT
                    turn_no,
                    user_text
                FROM turns
                WHERE session_id = ?
                  AND turn_no <= ?
                ORDER BY turn_no DESC
                """,
                (
                    session_id,
                    version,
                ),
            )

            # 逐条匹配历史消息
            # 找到最近一次有效声明后立即返回
            for turn_no, text in rows:

                match = pattern.match(text.strip())

                if match:
                    return turn_no, match["value"]

        # 没有找到匹配的历史记忆
        return None