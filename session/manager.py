from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from common.exception import SessionError

from core.context import Turn
from core.message import Message

from session.session import Session


# ==================== 会话管理器 ====================

class SessionManager:
    """ZeroAgent 会话管理器。

    负责：
        1. 初始化 SQLite 数据库
        2. 加载会话历史
        3. 保存完整对话轮次
        4. 查询已有会话
        5. 检测并发写入冲突
    """

    def __init__(self, db_path: Path) -> None:
        """初始化会话数据库。

        Args:
            db_path: SQLite 数据库文件路径。
        """

        # 保存数据库路径
        self.db_path = db_path

        # 确保数据库所在目录存在
        db_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # 创建数据库连接并初始化数据表
        with closing(sqlite3.connect(db_path)) as db:

            db.execute(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    session_id TEXT NOT NULL,
                    turn_no INTEGER NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    PRIMARY KEY (session_id, turn_no)
                )
                """
            )

    # ==================== 加载会话 ====================

    def load(
        self,
        session_id: str,
        max_turns: int,
    ) -> Session:
        """加载指定会话的历史记录。

        Args:
            session_id: 会话唯一标识。
            max_turns: 最大加载历史轮数。

        Returns:
            当前会话快照。

        Raises:
            SessionError: 会话参数不合法。
        """

        # 去除会话名称首尾空格
        session_id = session_id.strip()

        # 校验会话名称
        if not session_id:
            raise SessionError("会话名不能为空")

        # 校验历史轮数限制
        if max_turns < 0:
            raise SessionError("历史轮数不能为负数")

        # 查询当前会话最近的历史对话
        # 即使 max_turns 为 0，也需要获取最新的版本号
        with closing(sqlite3.connect(self.db_path)) as db:

            rows = db.execute(
                """
                SELECT
                    turn_no,
                    user_text,
                    assistant_text
                FROM turns
                WHERE session_id = ?
                ORDER BY turn_no DESC
                LIMIT ?
                """,
                (
                    session_id,
                    max(1, max_turns),
                ),
            ).fetchall()

        # 最新轮次编号作为当前会话版本号
        # 首次创建的会话版本号为 0
        version = rows[0][0] if rows else 0

        # 数据库按轮次倒序查询
        # 此处恢复为正常的时间顺序
        history = tuple(
            Turn(
                user=Message(
                    role="user",
                    content=user_text,
                ),
                assistant=Message(
                    role="assistant",
                    content=assistant_text,
                ),
            )
            for _, user_text, assistant_text
            in reversed(rows[:max_turns])
        )

        # 返回当前会话快照
        return Session(
            session_id=session_id,
            version=version,
            history=history,
        )

    # ==================== 保存对话 ====================

    def save_turn(
        self,
        session: Session,
        turn: Turn,
    ) -> None:
        """保存一轮完整对话。

        使用会话版本号检测并发写入冲突。

        Args:
            session: 本轮模型调用前读取的会话快照。
            turn: Agent 成功执行后返回的完整对话。

        Raises:
            SessionError: 当前会话已被其他窗口更新。
        """

        try:
            # closing 负责关闭数据库连接
            # db 上下文管理器负责事务提交与回滚
            with closing(sqlite3.connect(self.db_path)) as db, db:

                db.execute(
                    """
                    INSERT INTO turns (
                        session_id,
                        turn_no,
                        user_text,
                        assistant_text
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        session.session_id,
                        session.version + 1,
                        turn.user.content,
                        turn.assistant.content,
                    ),
                )

        except sqlite3.IntegrityError as exc:

            # 联合主键冲突说明该版本已经被其他请求写入
            if (
                exc.sqlite_errorcode
                == sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY
            ):
                raise SessionError(
                    "该会话已在其他窗口更新，"
                    "本轮未保存，请重新提问"
                ) from exc

            # 其他数据库完整性异常继续向上抛出
            raise

    # ==================== 查询会话列表 ====================

    def list_sessions(self) -> list[str]:
        """查询已有对话记录的会话名称。"""

        with closing(sqlite3.connect(self.db_path)) as db:

            rows = db.execute(
                """
                SELECT DISTINCT session_id
                FROM turns
                ORDER BY session_id
                """
            )

            return [
                row[0]
                for row in rows
            ]