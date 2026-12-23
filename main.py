from __future__ import annotations

import argparse
import sqlite3
import sys

from contextlib import closing
from uuid import uuid4

from structlog.contextvars import bound_contextvars

from common.config import PROJECT_ROOT, load_settings
from common.exception import ZeroAgentError
from common.logger import configure_logging

from core.agent import Agent
from core.context import ContextBuilder
from core.model import DeepSeekModel
from core.prompt import SYSTEM_PROMPT
from core.token_counter import TokenCounter

from session.manager import SessionManager

from memory.memory import Memory
from memory.storage import MemoryStore

from tools.calculator import CalculatorTool
from tools.registry import ToolRegistry
from tools.search import SearchTool
from tools.todo import TodoTool
from tools.todo_store import TodoStore
from tools.weather import WeatherTool


def main() -> None:
    """ZeroAgent 程序入口。"""

    # ==================== 解析命令行参数 ====================

    parser = argparse.ArgumentParser(
        description="ZeroAgent",
    )

    # 支持通过命令行指定会话名称
    parser.add_argument(
        "--session",
        help="新建或恢复指定会话",
    )

    args = parser.parse_args()

    # 未指定会话名称时生成随机会话 ID
    session_id = (
        args.session.strip()
        if args.session
        else uuid4().hex[:12]
    )

    if not session_id:
        parser.error("会话名不能为空")

    # ==================== 初始化配置 ====================

    settings = load_settings()

    configure_logging(settings.logging_level)

    # ==================== 初始化会话管理器 ====================

    # SQLite 数据库路径
    db_path = (
        PROJECT_ROOT
        / ".zeroagent"
        / "sessions.sqlite3"
    )

    sessions = SessionManager(db_path)

    # ==================== 初始化记忆模块 ====================

    # 与 Session 共用 SQLite 数据库
    memory_store = MemoryStore(db_path)

    # 初始化记忆管理器
    memory = Memory(memory_store)

    # ==================== 初始化上下文构建器 ====================

    token_counter = TokenCounter()

    # ==================== 初始化工具注册管理器 ====================

    # 使用现有 SQLite 数据库保存工具调用记录
    registry = ToolRegistry(
        db_path=db_path,
    )

    # 注册数学计算工具
    registry.register(
        CalculatorTool()
    )

    # 注册天气查询工具
    registry.register(
        WeatherTool()
    )

    # 注册待办事项工具
    # 与 Session 共用数据库，通过 session_id 隔离数据
    registry.register(
        TodoTool(
            TodoStore(db_path)
        )
    )

    # Tavily 属于可选功能
    # 仅在配置了 API Key 时注册联网搜索工具
    if settings.tavily_api_key:

        registry.register(
            SearchTool(
                api_key=settings.tavily_api_key,
                counter=token_counter,
            )
        )    

    # ==================== 初始化上下文构建器 ====================

    builder = ContextBuilder(

        # 加载 Agent 静态系统提示词
        system_prompt=SYSTEM_PROMPT,

        # 复用项目统一的 Token 计算器
        token_counter=token_counter,

        # 最大保留历史对话轮数
        max_turns=settings.context_max_turns,

        # 单次模型请求的最大输入 Token 预算
        max_input_tokens=settings.context_max_input_tokens,
    )

    # ==================== 初始化模型与 Agent ====================

    with closing(DeepSeekModel(settings)) as model:

        agent = Agent(
            model=model,
            context_builder=builder,

            # 注入工具注册管理器
            registry=registry,

            # 限制单次用户请求的最大模型调用次数
            max_steps=settings.agent_max_steps,
        )

        print("ZeroAgent 已启动。")
        print("/use 会话名  切换或创建会话")
        print("/sessions    查看已有会话")
        print("/exit        退出程序")

        # ==================== 用户交互循环 ====================

        while True:

            # 显示当前会话名称
            text = input(
                f"[{session_id}] 你 > "
            ).strip()

            # 忽略空输入
            if not text:
                continue

            # 退出程序
            if text == "/exit":
                break

            try:
                # ==================== 查看会话列表 ====================

                if text == "/sessions":

                    print(
                        "已保存的会话：",
                        sessions.list_sessions(),
                    )

                    continue

                # ==================== 切换会话 ====================

                if text == "/use" or text.startswith("/use "):

                    name = text[4:].strip()

                    if name:
                        session_id = name
                    else:
                        print("用法：/use 会话名")

                    continue

                # ==================== 执行 Agent ====================

                # 为当前请求的所有日志绑定会话 ID
                # 退出 with 作用域后自动恢复之前的日志上下文
                # 为本次执行绑定会话日志上下文
                with bound_contextvars(
                    session_id=session_id,
                ):

                    # ==================== Step 1：加载会话 ====================

                    session = sessions.load(
                        session_id=session_id,
                        max_turns=builder.max_turns,
                    )

                    # ==================== Step 2：召回历史记忆 ====================

                    # 默认没有召回结果
                    recall = None

                    # 存在历史记录且允许使用历史时尝试召回
                    if builder.max_turns > 0 and session.version:

                        recall = memory.recall(
                            session_id=session.session_id,
                            version=session.version,
                            query=text,
                        )

                    # ==================== Step 3：执行 Agent Loop ====================

                    turn = agent.run(
                        user_input=text,
                        history=session.history,

                        # 将可信的会话 ID 传入 Runtime
                        session_id=session.session_id,

                        # 注入当前会话召回记忆
                        recall=recall,
                    )

                    # ==================== Step 4：保存完整对话 ====================

                    sessions.save_turn(
                        session=session,
                        turn=turn,
                    )

                # Step 5：输出已经成功保存的回复
                print("ZeroAgent >", turn.assistant.content)

            except (
                ValueError,
                ZeroAgentError,
                sqlite3.Error,
            ) as exc:

                # 本轮执行失败，允许用户继续输入
                print(
                    f"本轮失败：{exc}",
                    file=sys.stderr,
                )


if __name__ == "__main__":

    try:
        main()

    except (EOFError, KeyboardInterrupt):
        print()

    except (
        ValueError,
        ZeroAgentError,
        OSError,
        sqlite3.Error,
    ) as exc:

        print(
            f"启动失败：{exc}",
            file=sys.stderr,
        )

        sys.exit(1)