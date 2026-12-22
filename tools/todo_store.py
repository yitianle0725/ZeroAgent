import sqlite3

from contextlib import closing
from pathlib import Path


# ==================== Todo 数据存储 ====================

class TodoStore:
    """待办事项数据持久化管理。

    负责 SQLite 数据表初始化及待办事项增删改查。

    与 Session、工具调用记录共用 SQLite 数据库，
    通过 session_id 实现不同会话之间的数据隔离。
    """

    def __init__(
        self,
        db_path: Path,
    ) -> None:
        """初始化待办事项数据存储。

        Args:
            db_path: SQLite 数据库文件路径。
        """

        # 保存数据库路径
        self.db_path = db_path

        # 确保数据库目录存在
        db_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # 初始化待办数据表及索引
        # closing 负责关闭连接
        # db 上下文管理器负责事务提交与回滚
        with closing(
            sqlite3.connect(db_path)
        ) as db, db:

            # ==================== 创建待办数据表 ====================

            db.execute(
                """
                CREATE TABLE IF NOT EXISTS todos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    completed_at TEXT
                )
                """
            )

            # ==================== 创建部分唯一索引 ====================

            # 限制同一个会话中不能存在重复的未完成待办
            # 已完成的待办允许再次创建
            db.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS todos_pending_title
                ON todos(session_id, title)
                WHERE completed_at IS NULL
                """
            )

            # ==================== 创建会话查询索引 ====================

            # 优化根据 session_id 和 id 进行分页查询的效率
            db.execute(
                """
                CREATE INDEX IF NOT EXISTS todos_session_id
                ON todos(session_id, id)
                """
            )

    # ==================== 添加待办事项 ====================

    def add(
        self,
        sid: str,
        title: str,
    ) -> tuple[int, bool]:
        """添加一条待办事项。

        同一个会话中如果已经存在同名未完成待办，
        则返回已有记录，不重复创建。

        Args:
            sid: 当前会话 ID。
            title: 待办事项标题。

        Returns:
            第一个值为待办事项 ID。
            第二个值表示是否为本次新建的记录。
        """

        with closing(
            sqlite3.connect(self.db_path)
        ) as db, db:

            # 尝试插入新的待办事项
            # 同名未完成待办发生唯一索引冲突时跳过插入
            cursor = db.execute(
                """
                INSERT INTO todos (
                    session_id,
                    title
                )
                VALUES (?, ?)
                ON CONFLICT(session_id, title)
                WHERE completed_at IS NULL
                DO NOTHING
                """,
                (
                    sid,
                    title,
                ),
            )

            # 在同一个事务中获取实际待办 ID
            # 同时兼容新建成功及已有同名待办两种情况
            row = db.execute(
                """
                SELECT id
                FROM todos
                WHERE session_id = ?
                AND title = ?
                AND completed_at IS NULL
                """,
                (
                    sid,
                    title,
                ),
            ).fetchone()

            # rowcount 为 1 表示成功插入新记录
            return row[0], cursor.rowcount == 1

    # ==================== 查询待办事项 ====================

    def list_items(
        self,
        sid: str,
        after_id: int,
    ) -> list[tuple[int, str, bool]]:
        """分页查询当前会话的待办事项。

        按照待办 ID 升序查询，每次最多获取 11 条。
        第 11 条用于判断是否存在下一页。

        Args:
            sid: 当前会话 ID。
            after_id: 查询该 ID 之后的待办事项。

        Returns:
            每条记录包含待办 ID、标题及完成状态。
        """

        with closing(
            sqlite3.connect(self.db_path)
        ) as db:

            rows = db.execute(
                """
                SELECT
                    id,
                    title,
                    completed_at IS NOT NULL
                FROM todos
                WHERE session_id = ?
                AND id > ?
                ORDER BY id
                LIMIT 11
                """,
                (
                    sid,
                    after_id,
                ),
            ).fetchall()

            # SQLite 布尔表达式返回 0 或 1
            # 转换为 Python bool 后返回
            return [
                (
                    item_id,
                    title,
                    bool(done),
                )
                for item_id, title, done in rows
            ]

    # ==================== 修改待办事项 ====================

    def update(
        self,
        sid: str,
        item_id: int,
        title: str,
    ) -> bool:
        """修改当前会话中指定待办事项的标题。

        Args:
            sid: 当前会话 ID。
            item_id: 待办事项 ID。
            title: 新的待办标题。

        Returns:
            是否找到并更新了对应记录。
        """

        with closing(
            sqlite3.connect(self.db_path)
        ) as db, db:

            cursor = db.execute(
                """
                UPDATE todos
                SET title = ?
                WHERE session_id = ?
                AND id = ?
                """,
                (
                    title,
                    sid,
                    item_id,
                ),
            )

            return cursor.rowcount == 1

    # ==================== 完成待办事项 ====================

    def complete(
        self,
        sid: str,
        item_id: int,
    ) -> bool:
        """将当前会话中的指定待办标记为已完成。

        重复执行时保留首次完成时间。

        Args:
            sid: 当前会话 ID。
            item_id: 待办事项 ID。

        Returns:
            是否找到对应的待办事项。
        """

        with closing(
            sqlite3.connect(self.db_path)
        ) as db, db:

            cursor = db.execute(
                """
                UPDATE todos
                SET completed_at = COALESCE(
                    completed_at,
                    CURRENT_TIMESTAMP
                )
                WHERE session_id = ?
                AND id = ?
                """,
                (
                    sid,
                    item_id,
                ),
            )

            return cursor.rowcount == 1

    # ==================== 删除待办事项 ====================

    def delete(
        self,
        sid: str,
        item_id: int,
    ) -> bool:
        """删除当前会话中的指定待办事项。

        Args:
            sid: 当前会话 ID。
            item_id: 待办事项 ID。

        Returns:
            是否成功删除对应记录。
        """

        with closing(
            sqlite3.connect(self.db_path)
        ) as db, db:

            # 必须同时匹配 session_id 和待办 ID
            # 防止误删其他会话的数据
            cursor = db.execute(
                """
                DELETE FROM todos
                WHERE session_id = ?
                AND id = ?
                """,
                (
                    sid,
                    item_id,
                ),
            )

            return cursor.rowcount == 1