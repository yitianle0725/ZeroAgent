import sqlite3

from typing import Literal

from pydantic import Field

from tools.base import BaseTool, ToolArgs, ToolResult
from tools.todo_store import TodoStore


# ==================== Todo 参数模型 ====================

class TodoArgs(ToolArgs):
    """待办事项工具的输入参数。

    session_id 由 Runtime 统一注入，
    不允许模型自行指定所属会话。
    """

    # 待办事项操作类型
    action: Literal[
        "add",
        "list",
        "update",
        "complete",
        "delete",
    ]

    # 待办事项标题
    # 新增和修改操作需要提供
    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=120,
        description="新增或修改时必填，一句话描述待办事项。",
    )

    # 待办事项唯一 ID
    # 限制在 SQLite 有符号 64 位整数范围内
    id: int | None = Field(
        default=None,
        ge=1,
        le=2**63 - 1,
        description=(
            "修改、完成、删除时必填，"
            "使用工具返回的真实待办 ID。"
        ),
    )

    # 分页查询起始位置
    after_id: int = Field(
        default=0,
        ge=0,
        le=2**63 - 1,
        description=(
            "仅用于 list 翻页，"
            "填写上一页最后一条待办的 ID。"
        ),
    )


# ==================== Todo 工具 ====================

class TodoTool(BaseTool[TodoArgs]):
    """待办事项管理工具。

    支持新增、查询、修改、完成和删除操作。
    所有待办事项按照当前 Session 隔离并持久化。
    """

    # 工具唯一名称
    name = "todo"

    # 工具功能描述
    description = (
        "管理当前会话的待办事项。"
        "add 需要 title，"
        "list 查看当前会话全部状态的待办，"
        "update 需要 id 和新 title，"
        "complete、delete 需要 id。"
        "不确定 ID 时先使用 list 查询，"
        "禁止将列表序号直接当作待办 ID。"
        "只有用户明确要求删除且目标明确时才使用 delete。"
    )

    # 绑定工具参数模型
    args_model = TodoArgs

    # ==================== 初始化工具 ====================

    def __init__(
        self,
        store: TodoStore,
    ) -> None:
        """初始化待办工具。

        Args:
            store: 待办事项持久化管理对象。
        """

        # 通过依赖注入获取数据库存储对象
        self.store = store

    # ==================== 工具执行入口 ====================

    def execute(
        self,
        arguments: TodoArgs,
        *,
        session_id: str,
    ) -> ToolResult:
        """根据 action 执行对应的待办操作。

        Args:
            arguments: 已经过 Pydantic 校验的工具参数。
            session_id: 当前会话 ID，由 Runtime 提供。

        Returns:
            待办操作结果或错误说明。
        """

        # 获取本次操作参数
        action = arguments.action
        item_id = arguments.id
        title = arguments.title

        # ==================== Step 1：参数组合校验 ====================

        # after_id 仅允许在分页查询中使用
        if action != "list" and arguments.after_id:
            return ToolResult(
                ok=False,
                content="只有 list 支持 after_id",
            )

        # 新增和查询操作不需要指定待办 ID
        if (
            action in ("add", "list")
            and item_id is not None
        ):
            return ToolResult(
                ok=False,
                content=f"{action} 不接受 id",
            )

        # 只有新增和修改操作允许提供标题
        if (
            action not in ("add", "update")
            and title is not None
        ):
            return ToolResult(
                ok=False,
                content=f"{action} 不接受 title",
            )

        # 规范化标题中的连续空白字符
        # 避免因多余空格而产生重复记录
        if title is not None:
            title = " ".join(title.split())

        # ==================== Step 2：查询待办事项 ====================

        if action == "list":

            # 查询当前会话的待办列表
            rows = self.store.list_items(
                session_id,
                arguments.after_id,
            )

            # 处理空列表及分页结束
            if not rows:
                return ToolResult(
                    ok=True,
                    content=(
                        "没有更多待办"
                        if arguments.after_id
                        else "当前会话暂无待办"
                    ),
                )

            # 每次最多向模型展示 10 条待办
            lines = [
                (
                    f"#{todo_id} "
                    f"[{'已完成' if done else '待完成'}] "
                    f"{text}"
                )
                for todo_id, text, done in rows[:10]
            ]

            # 第 11 条记录用于判断是否存在下一页
            if len(rows) > 10:

                last_id = rows[9][0]

                lines.append(
                    f"还有下一页，请用 after_id={last_id} 继续查询"
                )

            return ToolResult(
                ok=True,
                content="\n".join(lines),
            )

        # ==================== Step 3：添加待办事项 ====================

        if action == "add":

            # 新增待办必须提供标题
            if not title:
                return ToolResult(
                    ok=False,
                    content="add 需要 title",
                )

            # 调用持久化模块添加待办
            new_id, created = self.store.add(
                session_id,
                title,
            )

            # 区分新增成功与已有同名待办
            status = (
                "已添加"
                if created
                else "已有同名未完成待办"
            )

            return ToolResult(
                ok=True,
                content=f"{status} #{new_id} {title}",
            )

        # ==================== Step 4：校验待办 ID ====================

        # 修改、完成及删除操作必须明确指定待办 ID
        if item_id is None:
            return ToolResult(
                ok=False,
                content=(
                    f"{action} 需要 id，"
                    "请先 list 确认目标"
                ),
            )

        # ==================== Step 5：修改待办事项 ====================

        if action == "update":

            # 修改操作必须提供新的标题
            if not title:
                return ToolResult(
                    ok=False,
                    content="update 需要新的 title",
                )

            try:
                found = self.store.update(
                    session_id,
                    item_id,
                    title,
                )

            except sqlite3.IntegrityError as exc:

                # 修改后的标题与其他未完成待办重复
                if (
                    exc.sqlite_errorcode
                    == sqlite3.SQLITE_CONSTRAINT_UNIQUE
                ):
                    return ToolResult(
                        ok=False,
                        content="已有同名未完成待办，请换一个标题",
                    )

                # 其他数据库完整性异常交给 Registry 统一处理
                raise

            message = f"已更新 #{item_id} {title}"

        # ==================== Step 6：完成待办事项 ====================

        elif action == "complete":

            found = self.store.complete(
                session_id,
                item_id,
            )

            message = f"已完成 #{item_id}"

        # ==================== Step 7：删除待办事项 ====================

        elif action == "delete":

            found = self.store.delete(
                session_id,
                item_id,
            )

            message = f"已删除 #{item_id}"

        # ==================== 未知操作保护 ====================

        else:
            return ToolResult(
                ok=False,
                content="不支持的待办操作",
            )

        # ==================== Step 8：处理记录不存在 ====================

        # 当前会话中不存在对应待办
        # 不向模型泄露该 ID 是否属于其他会话
        if not found:
            return ToolResult(
                ok=False,
                content="当前会话找不到该待办，请重新 list 确认",
            )

        # 返回最终执行结果
        return ToolResult(
            ok=True,
            content=message,
        )